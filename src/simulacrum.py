import dataclasses
import os
import re
import textwrap
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from . import notifications
from .book_reader import BookReader
from .config import Config
from .conversation import Conversation
from .generator import Generation, Generator, feedback_prompt
from .instruction_preset import InstructionPreset
from .message import Message
from .store import State, Store
from .telemetry import Telemetry
from .transcriber import transcribe
from .turn_stats import TurnStats, format_stats
from .utilities import parse_value

type Record = Callable[[Conversation, Generation], None]


@dataclass
class PendingInstruction:
    content: str
    preset_key: str | None = None


@dataclass
class Snapshot:
    """The state, the current conversation and the config, as read from the files."""

    state: State
    conversation: Conversation
    config: Config


class Simulacrum:
    """A character's commands. Each reads the files fresh and saves what it changes.

    A turn generates from a snapshot taken when it starts. When it finishes, its
    cost is charged, and its result is recorded only if the conversation still
    holds what the turn was generated from."""

    def __init__(self, path: str, telemetry: Telemetry | None = None) -> None:
        self._store = Store(path)
        telemetry = (telemetry or Telemetry()).scoped(character=self._store.name)
        self._generator = Generator(telemetry)
        self._pending_instruction: PendingInstruction | None = None
        self.last_turn: TurnStats | None = None

    @property
    def images_dir(self) -> str:
        return self._store.images_dir

    @property
    def last_message_cost(self) -> float | None:
        """Cost of the last turn across every request of every stage."""
        if not self.last_turn or not self.last_turn.requests:
            return None
        return self.last_turn.cost

    def current_conversation(self) -> Conversation:
        state = self._store.load_state()
        return self._store.load_conversation(state.conversation_file)

    def stats(self) -> str:
        """Return the /stats message for the current conversation and last turn."""
        state = self._store.load_state()
        conversation = self._store.load_conversation(state.conversation_file)
        return format_stats(
            self.last_turn,
            self._store.parse(state.conversation_file).id,
            len(conversation.messages),
            conversation.cost,
            conversation.plan_cost,
        )

    def models(self) -> tuple[str | None, list[str]]:
        """Return the selected model's key and every available key."""
        config = self._load().config
        return config.model_key, config.model_keys

    async def chat(
        self, user_input: str | None, image: str | None, documents: list[str] | None
    ) -> str:
        self._ensure_idle()
        with self._edit() as snapshot:
            user_input, metadata, overrides = self._parse_user_input(
                user_input, snapshot
            )
            if documents:
                user_input = self._process_documents(user_input, documents)
            if user_input or image:
                snapshot.conversation.add_message("user", user_input, image, metadata)
        snapshot = self._load()
        if overrides:
            config = snapshot.config.with_overrides(overrides)
            snapshot = dataclasses.replace(snapshot, config=config)
        return await self._reply(snapshot, "chat")

    async def transcribe(self, audio: bytes) -> str:
        """Transcribe a voice message, charging its cost to the conversation."""
        self._ensure_idle()
        text, cost = await transcribe(audio)
        with self._edit() as snapshot:
            _charge(snapshot.state, snapshot.conversation, cost)
        return text

    def new_conversation(self) -> None:
        with self._edit() as snapshot:
            self._switch(snapshot, self._store.new_conversation_file())

    def compact_conversation(self) -> tuple[int, int]:
        """Start a conversation remembering this one, returning both sizes."""
        with self._edit() as snapshot:
            old = snapshot.conversation
            old_size = sum(len(m.content or "") for m in old.messages)
            memory = old.format_as_memory(snapshot.config.character_name)
            name = self._store.parse(snapshot.state.conversation_file).name
            self._switch(snapshot, self._store.new_conversation_file(name))
            snapshot.conversation.memories = [*old.memories, memory]
        return old_size, len(memory)

    def reset_conversation(self) -> None:
        with self._edit() as snapshot:
            snapshot.conversation.reset()

    async def continue_conversation(self, instruction: str | None = None) -> str:
        self._ensure_idle()
        if instruction:
            with self._edit() as snapshot:
                _set_inline_instruction(snapshot.conversation, instruction)
        return await self._reply(self._load(), "continue")

    async def scene(self, user_input: str | None = None) -> str:
        self._ensure_idle()
        return await self._narrate(self._load(), user_input)

    async def btw(self, question: str) -> str:
        """Answer a question about the conversation without adding to it."""
        self._ensure_idle()
        snapshot = self._load()
        if not snapshot.config.btw_prompt:
            raise ValueError("No btw prompt configured")
        prompt = f"<instruct>\n{snapshot.config.btw_prompt}\n</instruct>\n{question}"
        messages = [*snapshot.conversation.messages, Message("user", prompt)]
        return await self._turn(snapshot, "btw", messages, None, raw=True)

    async def retry(self, note: str | None = None) -> str:
        """Regenerate the last response or scene, keeping the old one to undo to."""
        self._ensure_idle()
        if note:
            with self._edit() as snapshot:
                snapshot.conversation.set_feedback(note)
        snapshot = self._load()
        messages = snapshot.conversation.messages
        last = messages[-1] if messages else None
        replaced = last if last and last.generated else None
        if replaced and replaced.metadata.get("scene"):
            scene_input = replaced.metadata.get("scene_input")
            return await self._narrate(snapshot, scene_input, replaced)
        return await self._reply(snapshot, "retry", replaced)

    def undo(self) -> None:
        with self._edit() as snapshot:
            messages = snapshot.conversation.messages
            if not messages:
                raise ValueError("No messages to undo")
            undone = messages.pop()
            if undone.role == "assistant" and messages and messages[-1].role == "user":
                messages.pop()

    def undo_retry(self) -> None:
        self._ensure_idle()
        with self._edit() as snapshot:
            snapshot.conversation.restore_replaced()

    def set_feedback(self, note: str) -> None:
        self._ensure_idle()
        with self._edit() as snapshot:
            snapshot.conversation.set_feedback(note)

    def cancel_pending_request(self) -> bool:
        return self._generator.cancel()

    def set_conversation_var(self, key: str, value: str) -> None:
        with self._edit() as snapshot:
            snapshot.conversation.set_var(key, parse_value(value))

    def apply_preset(self, key: str) -> str | None:
        """Queue a named preset, returning its display name, or None if unknown."""
        preset = self._load().config.instruction_presets.get(key)
        if not preset:
            return None
        self._pending_instruction = PendingInstruction(preset.content, key)
        return preset.name or key

    def apply_instruction(self, text: str) -> None:
        self._pending_instruction = PendingInstruction(text)

    def sync_book(self, query: str) -> tuple[str, float]:
        with self._edit() as snapshot:
            config, conversation = snapshot.config, snapshot.conversation
            if not config.book_path:
                raise ValueError("No book path set.")
            book = BookReader(config.book_path)
            start_idx = _last_book_position(conversation) or 0
            book_chunk, end_idx = book.next_chunk(query, start_idx=start_idx)
            message_content = f"<book_content>\n{book_chunk}\n</book_content>"
            if postscript := config.book_postscript:
                message_content += f"\n\n{postscript}"
            conversation.add_message(
                "user", message_content, metadata={"end_idx": end_idx}
            )
            progress = end_idx / book.length if book.length else 0.0
        return book_chunk, progress

    def switch_conversation(self, identifier: str) -> tuple[int, str | None]:
        with self._edit() as snapshot:
            found = self._store.find_conversation(identifier)
            self._switch(snapshot, found.filename)
        return found.id, found.name

    def set_model(self, key: str) -> None:
        self._ensure_idle()
        with self._edit() as snapshot:
            if key not in snapshot.config.model_keys:
                raise ValueError(f"Unknown model: {key}")
            snapshot.state.model = key

    def name_conversation(self, name: str) -> str:
        with self._edit() as snapshot:
            filename, sanitized = self._store.rename_conversation(
                snapshot.state.conversation_file, name
            )
            self._switch(snapshot, filename)
        return sanitized

    def _load(self) -> Snapshot:
        state = self._store.load_state()
        conversation = self._store.load_conversation(state.conversation_file)
        config = Config(
            self._store.path,
            model=state.model,
            memories=conversation.memories,
            vars=conversation.vars,
        )
        return Snapshot(state, conversation, config)

    @contextmanager
    def _edit(self) -> Iterator[Snapshot]:
        """Read the files, and save them once the block has changed them."""
        snapshot = self._load()
        yield snapshot
        self._store.save(snapshot.state, snapshot.conversation, snapshot.config)

    def _switch(self, snapshot: Snapshot, filename: str) -> None:
        snapshot.state.conversation_file = filename
        snapshot.conversation = self._store.load_conversation(filename)

    def _ensure_idle(self) -> None:
        if self._generator.busy:
            raise ValueError("Still responding")

    async def _reply(
        self, snapshot: Snapshot, action: str, replaced: Message | None = None
    ) -> str:
        messages = snapshot.conversation.messages
        attempts = replaced.attempts if replaced else []
        config = snapshot.config
        return await self._turn(
            snapshot,
            action,
            messages[:-1] if replaced else messages,
            self._recorder("assistant", replacing=bool(replaced)),
            feedback=feedback_prompt(attempts, config.feedback_prompt),
            editor_feedback=feedback_prompt(
                attempts, config.post_process_feedback_prompt
            ),
        )

    async def _narrate(
        self,
        snapshot: Snapshot,
        user_input: str | None,
        replaced: Message | None = None,
    ) -> str:
        config = snapshot.config
        if not config.scene_prompt:
            raise ValueError("No scene instructions configured")
        prompt = f"<instruct>\n{config.scene_prompt}\n</instruct>"
        if user_input:
            prompt += f"\n{user_input}"
        attempts = replaced.attempts if replaced else []
        if feedback := feedback_prompt(attempts, config.feedback_prompt):
            prompt += f"\n\n{feedback}"
        messages = snapshot.conversation.messages
        history = messages[:-1] if replaced else messages
        metadata = {"scene": True, "scene_input": user_input}
        return await self._turn(
            snapshot,
            "scene",
            [*history, Message("user", prompt)],
            self._recorder("user", metadata, replacing=bool(replaced)),
            raw=True,
        )

    async def _turn(
        self,
        snapshot: Snapshot,
        action: str,
        messages: list[Message],
        record: Record | None,
        **options: Any,
    ) -> str:
        """Generate from the snapshot, then charge the cost and record the result.

        Returns the display text, or "" if the result was dropped because the
        conversation changed while it was generated."""
        self.last_turn = stats = TurnStats(action)
        filename = snapshot.state.conversation_file
        generation = None
        try:
            generation = await self._generator.generate(
                snapshot.config,
                messages,
                stats,
                session_id=os.path.splitext(filename)[0],
                conversation=self._store.parse(filename).id,
                **options,
            )
        finally:
            recorded = self._finish(snapshot, stats, generation, record)
        return generation.display if recorded or not record else ""

    def _finish(
        self,
        snapshot: Snapshot,
        stats: TurnStats,
        generation: Generation | None,
        record: Record | None,
    ) -> bool:
        """Charge the turn's requests, then record its result if the conversation
        is still current and unchanged, returning whether it was."""
        conversation_id = self._store.parse(snapshot.state.conversation_file).id
        filename = (
            self._store.conversation_file(conversation_id)
            or snapshot.state.conversation_file
        )
        state = self._store.load_state()
        conversation = self._store.load_conversation(filename)
        for request in stats.requests:
            _charge(state, conversation, request["cost"], request["plan_cost"])
        unchanged = self._store.parse(
            state.conversation_file
        ).id == conversation_id and conversation.same_history(snapshot.conversation)
        if generation and record and unchanged:
            record(conversation, generation)
        self._store.save(state, conversation, snapshot.config)
        return unchanged

    def _recorder(
        self, role: str, metadata: dict[str, Any] | None = None, replacing: bool = False
    ) -> Record:
        """Return a recorder that adds the generation as a message, in place of the
        last message if `replacing`, keeping its trial and the models it used."""

        def record(conversation: Conversation, generation: Generation) -> None:
            replaced = conversation.messages.pop() if replacing else None
            markers = conversation.record_models(generation.models)
            trial_id = None
            if generation.trial:
                trial_id = self._store.add_trial(conversation, generation.trial)
            conversation.add_message(
                role,
                generation.content,
                metadata={
                    **(metadata or {}),
                    **({"models": markers} if markers else {}),
                    **generation.metadata,
                    **({"trial": trial_id} if trial_id else {}),
                },
                replacing=replaced,
            )

        return record

    def _parse_user_input(
        self, text: str | None, snapshot: Snapshot
    ) -> tuple[str | None, dict[str, str], dict[str, Any] | None]:
        """Apply any pending or triggered preset and extract an inline instruction,
        returning the text, its metadata, and the preset's config overrides."""
        metadata: dict[str, str] = {}
        if not text:
            return text, metadata, None
        text, preset_key = self._apply_pending_preset(text, snapshot)
        text, instruction = _extract_inline_instruction(text)
        overrides = None
        if preset_key:
            metadata["triggered_preset"] = preset_key
            preset = snapshot.config.instruction_presets.get(preset_key)
            overrides = preset.overrides if preset else None
        if instruction:
            metadata["inline_instruction"] = instruction
        return text, metadata, overrides

    def _apply_pending_preset(
        self, text: str, snapshot: Snapshot
    ) -> tuple[str, str | None]:
        instruction: str | None = None
        preset_key: str | None = None

        if self._pending_instruction:
            instruction = self._pending_instruction.content
            preset_key = self._pending_instruction.preset_key
            self._pending_instruction = None
        else:
            triggered = [
                msg.metadata["triggered_preset"]
                for msg in snapshot.conversation.messages
                if "triggered_preset" in msg.metadata
            ]
            match = InstructionPreset.find_match(
                snapshot.config.instruction_presets, text, triggered
            )
            if match:
                preset_key, preset = match
                instruction = preset.content
                notifications.send(f"Preset '{preset.name or preset_key}' triggered")

        if instruction:
            text = f"{text}\n\n<instruct>\n{instruction}\n</instruct>"

        return text, preset_key

    def _process_documents(self, text: str | None, documents: list[str]) -> str | None:
        for document in documents:
            tokens = len(document) // 4
            notifications.send(f"Document added: {tokens:,} tokens")
            text = _append_document(text, document)
        return text


def _charge(
    state: State, conversation: Conversation, cost: float, plan_cost: float = 0.0
) -> None:
    state.total_cost += cost
    conversation.increment_cost(cost, plan_cost)


def _set_inline_instruction(conversation: Conversation, instruction: str) -> None:
    messages = conversation.messages
    if messages and messages[-1].role == "user":
        messages[-1].metadata["inline_instruction"] = instruction
    else:
        conversation.add_message(
            "user", None, metadata={"inline_instruction": instruction}
        )


def _extract_inline_instruction(text: str) -> tuple[str, str | None]:
    match = re.search(r"\s*\[([^\]]+)\]$", text)
    if not match:
        return text, None
    return text[: match.start()], match.group(1)


def _last_book_position(conversation: Conversation) -> int | None:
    for message in reversed(conversation.messages):
        if "end_idx" in message.metadata:
            return message.metadata["end_idx"]
    return None


def _append_document(text: str | None, document: str) -> str | None:
    if not document:
        return text
    content = f"<document>\n{document}\n</document>"
    if text:
        content += f"\n\n---\n\n{text}"
    return textwrap.dedent(content)
