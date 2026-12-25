import copy
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .conversation import Conversation
from .conversation_files import ConversationFile, ConversationFiles
from .instruction_preset import InstructionPreset
from .response_transform import Pattern
from .template_resolver import TemplateResolver
from .utilities import atomic_write, merge_dicts
from .yaml_config import yaml


class Session:
    def __init__(self, check_superseded: Callable[[], bool]):
        self._check_superseded = check_superseded

    @property
    def superseded(self) -> bool:
        return self._check_superseded()


class Context:
    def __init__(
        self,
        path: str,
        overrides: dict | None = None,
        ephemeral: bool = False,
        conversation: Conversation | None = None,
    ) -> None:
        if os.path.isdir(path):
            dirname = os.path.basename(os.path.normpath(path))
            path = os.path.join(path, f"{dirname}.yml")
        self._filepath = path
        self._overrides = overrides or {}
        self._session_version = 0
        self._active_sessions = 0
        self._is_ephemeral = ephemeral
        if ephemeral:
            self._conversation = conversation or Conversation()
        self.load()

    @contextmanager
    def session(self) -> Iterator[Session]:
        self._session_version += 1
        version = self._session_version
        self.load()
        self._active_sessions += 1
        try:
            yield Session(lambda: self._session_version != version)
        finally:
            self._active_sessions -= 1
            if self._session_version == version:
                self.save()
            else:
                self.refresh()

    def refresh(self) -> None:
        """Reload from disk, unless a session is still using the loaded state."""
        if not self._active_sessions:
            self.load()

    def load(self) -> None:
        self._extend_dirs: list[str] = []
        with open(self._filepath) as file:
            data = self._extend_data(yaml.load(file), self.dir)
        self._models = _load_models(data.pop("models", None))
        self._file_data = data
        self._runtime_overrides: dict[str, Any] = {}
        self._state_data = self._load_state()
        if not self._is_ephemeral:
            self._load_conversation()
        self._apply_model()

    def with_overrides(self, overrides: dict[str, Any]) -> Context:
        """Return a copy with extra overrides applied. The copy shares the
        conversation and state, so its costs are added to this context."""
        clone = copy.copy(self)
        clone._runtime_overrides = merge_dicts(self._runtime_overrides, overrides)
        clone._rebuild()
        return clone

    def save(self) -> None:
        if self._is_ephemeral:
            return
        state = {
            "conversation_file": self._state_data["conversation_file"],
            "transcript_file": f"file://./transcripts/{self._transcript_filename}",
            **self._state_data,
        }
        with atomic_write(self._state_filepath) as f:
            yaml.dump(state, f)
        self._conversation.save()
        self._write_transcript()

    def new_conversation(self, name: str | None = None) -> None:
        mgr = self._conversation_files
        filename = mgr.generate_filename(mgr.next_id(), name)
        self._set_conversation_file(filename)

    def compact_conversation(self) -> tuple[int, int]:
        old_size = sum(len(m.content or "") for m in self._conversation.messages)
        memory = self._conversation.format_as_memory(self.character_name)
        memories = [*self._conversation.memories, memory]
        current_name = self.conversation_name
        self.new_conversation(current_name)
        self._conversation.memories = memories
        return old_size, len(memory)

    def switch_conversation(self, identifier: str) -> tuple[int, str | None]:
        conv = self._conversation_files.find(identifier)
        self._set_conversation_file(conv.filename)
        return (conv.id, conv.name)

    def name_conversation(self, name: str) -> str:
        new_filename, sanitized = self._conversation_files.rename(
            self._conversation_filename, name
        )
        self._set_conversation_file(new_filename)
        return sanitized

    def increment_cost(self, cost: float, plan_cost: float = 0.0) -> None:
        current = float(self._state_data.get("total_cost", 0))
        self._state_data["total_cost"] = current + cost
        self._conversation.increment_cost(cost, plan_cost)

    def set_model(self, key: str) -> None:
        if key not in self._models["models"]:
            raise ValueError(f"Unknown model: {key}")
        self._state_data["model"] = key
        self._apply_model()

    def apply_preset_overrides(self, key: str) -> None:
        preset = self.instruction_presets.get(key)
        if preset and preset.overrides:
            self._runtime_overrides = merge_dicts(
                self._runtime_overrides, preset.overrides
            )
            self._rebuild()

    # Public properties

    @property
    def conversation(self) -> Conversation:
        return self._conversation

    @property
    def dir(self) -> str:
        return os.path.dirname(self._filepath)

    @property
    def conversations_dir(self) -> str:
        return f"{self.dir}/conversations"

    @property
    def images_dir(self) -> str:
        return f"{self.dir}/images"

    @property
    def is_ephemeral(self) -> bool:
        return self._is_ephemeral

    @property
    def context_name(self) -> str:
        return os.path.splitext(os.path.basename(self._filepath))[0]

    @property
    def trials_dir(self) -> str:
        return f"{self.dir}/trials"

    @property
    def transcripts_dir(self) -> str:
        return f"{self.dir}/transcripts"

    @property
    def character_name(self) -> str:
        return self._data["character_name"]

    @property
    def model(self) -> str:
        return _require_model(self.api_params, "api_params")

    @property
    def model_key(self) -> str | None:
        """The selected key in the models file, or its default."""
        return self._state_data.get("model") or self._models.get("default")

    @property
    def model_keys(self) -> list[str]:
        return list(self._models["models"])

    @property
    def conversation_file(self) -> str:
        return self._state_data["conversation_file"]

    @property
    def conversation_id(self) -> int:
        conv = self._current_conversation_file
        if conv:
            return conv.id
        raise ValueError(
            f"Invalid conversation file format: {self._conversation_filename}"
        )

    @property
    def conversation_name(self) -> str | None:
        conv = self._current_conversation_file
        return conv.name if conv else None

    @property
    def session_id(self) -> str:
        """Return the conversation filename stem."""
        return os.path.splitext(self._conversation_filename)[0]

    @property
    def book_path(self) -> str | None:
        path = self._data.get("book_path")
        if path:
            return os.path.join(self.dir, path)
        return None

    @property
    def book_postscript(self) -> str | None:
        return self._data.get("book_postscript")

    @property
    def last_book_position(self) -> int | None:
        for message in reversed(self._conversation.messages):
            if "end_idx" in message.metadata:
                return message.metadata["end_idx"]
        return None

    @property
    def response_patterns(self) -> list[Pattern]:
        raw = self._data.get("transform_patterns", [])
        return [
            Pattern(p["pattern"], p.get("replacement"), p.get("notify")) for p in raw
        ]

    @property
    def required_response_tags(self) -> set[str]:
        return set(self._data.get("require_tags", []))

    @property
    def scene_prompt(self) -> str | None:
        return self._data.get("scene_prompt")

    @property
    def btw_prompt(self) -> str | None:
        return self._data.get("btw_prompt")

    @property
    def feedback_prompt(self) -> str | None:
        return self._data.get("feedback_prompt")

    @property
    def post_process_prompt(self) -> str | None:
        return self._post_process.get("prompt")

    @property
    def post_process_feedback_prompt(self) -> str | None:
        return self._post_process.get("feedback_prompt")

    @property
    def post_process_drafts(self) -> int:
        """Drafts the editor will see, or one when no editor is configured."""
        if not self.post_process_prompt:
            return 1
        return max(1, int(self._post_process.get("drafts", 1)))

    @property
    def post_process_params(self) -> dict[str, Any]:
        return self._post_process.get("api_params") or {}

    @property
    def post_process_model(self) -> str:
        return _require_model(self.post_process_params, "post_process.api_params")

    @property
    def post_process_supports_images(self) -> bool:
        return bool(self._post_process.get("supports_images", True))

    @property
    def instruction_presets(self) -> dict[str, InstructionPreset]:
        return InstructionPreset.from_dict(self._data.get("instruction_presets", {}))

    @property
    def triggered_preset_keys(self) -> list[str]:
        return [
            msg.metadata["triggered_preset"]
            for msg in self._conversation.messages
            if "triggered_preset" in msg.metadata
        ]

    @property
    def api_params(self) -> dict[str, Any]:
        return self._data.get("api_params") or {}

    @property
    def alt_api_params(self) -> dict[str, Any]:
        """Return the api_params with the reasoning effort set to alt_effort, if any."""
        params = self.api_params
        effort = self._data.get("alt_effort")
        if not effort:
            return params
        reasoning = {**params.get("reasoning", {}), "effort": effort}
        return {**params, "reasoning": reasoning}

    def candidates(self, scope: str | None = None) -> list[dict[str, Any]]:
        """Return the candidates under `scope` or the root, resolving model keys."""
        block = (self._data.get(scope) or {}) if scope else self._data
        return [
            self._model_profile(candidate) if isinstance(candidate, str) else candidate
            for candidate in block.get("candidates") or []
        ]

    @property
    def resolved_data(self) -> dict[str, Any]:
        return self._data

    def _load_state(self) -> dict[str, Any]:
        if os.path.exists(self._state_filepath):
            with open(self._state_filepath) as f:
                state = yaml.load(f) or {}
            state.pop("transcript_file", None)
            return state
        return {}

    def _load_conversation(self) -> None:
        os.makedirs(self.conversations_dir, exist_ok=True)
        if "conversation_file" not in self._state_data:
            mgr = self._conversation_files
            self._set_conversation_path(mgr.generate_filename(mgr.next_id()))
        full_path = os.path.join(self.conversations_dir, self._conversation_filename)
        self._conversation = Conversation(full_path)

    def _set_conversation_path(self, filename: str) -> None:
        self._state_data["conversation_file"] = f"file://./conversations/{filename}"

    def _set_conversation_file(self, filename: str) -> None:
        self._set_conversation_path(filename)
        self._load_conversation()

    def _write_transcript(self) -> None:
        user_name = self._data.get("user_name", "User")
        transcript = self._conversation.format_as_transcript(
            self.character_name, user_name
        )
        os.makedirs(self.transcripts_dir, exist_ok=True)
        path = os.path.join(self.transcripts_dir, self._transcript_filename)
        with atomic_write(path) as f:
            f.write(transcript)

    @property
    def _transcript_filename(self) -> str:
        return f"{self.context_name}_{self.conversation_id}.md"

    def _extend_data(self, data: dict[str, Any], base_dir: str) -> dict[str, Any]:
        if isinstance(data.get("models"), str):
            data["models"] = os.path.join(base_dir, data["models"])
        extends = data.pop("extends", None)
        if not extends:
            return data
        path = os.path.join(base_dir, extends)
        self._extend_dirs.append(os.path.dirname(path))
        with open(path) as f:
            base_data = self._extend_data(yaml.load(f), os.path.dirname(path))
        return merge_dicts(base_data, data)

    def _apply_model(self) -> None:
        """Layer the selected model's settings and the overrides onto the files."""
        key = self.model_key
        profile = self._model_profile(key) if key else {}
        data = merge_dicts(self._file_data, profile)
        self._unresolved_data = merge_dicts(data, self._overrides)
        self._rebuild()

    def _model_profile(self, key: str) -> dict[str, Any]:
        if key not in self._models["models"]:
            raise ValueError(f"Unknown model: {key}")
        return self._models["models"][key] or {}

    def _rebuild(self) -> None:
        """Layer runtime overrides onto the base data and resolve templates."""
        data = merge_dicts(self._unresolved_data, self._runtime_overrides)
        resolver = TemplateResolver(self.dir, self._search_dirs(data))
        extra_vars = {
            **self._state_data,
            "memories": self._conversation.memories,
            "vars": self._conversation.vars,
        }
        self._data = resolver.resolve(data, extra_vars)

    def _search_dirs(self, data: dict[str, Any]) -> list[str]:
        dirs = [os.path.join(d, "content") for d in [self.dir, *self._extend_dirs]]
        shared_dir = data.get("shared_dir")
        if shared_dir:
            dirs.append(os.path.join(self.dir, shared_dir))
        return dirs

    # Private properties

    @property
    def _post_process(self) -> dict[str, Any]:
        return self._data.get("post_process", {})

    @property
    def _state_filepath(self) -> str:
        base, _ = os.path.splitext(self._filepath)
        return f"{base}.state.yml"

    @property
    def _conversation_files(self) -> ConversationFiles:
        return ConversationFiles(self.conversations_dir, self.context_name)

    @property
    def _conversation_filename(self) -> str:
        return os.path.basename(self.conversation_file)

    @property
    def _current_conversation_file(self) -> ConversationFile | None:
        return self._conversation_files.parse_filename(self._conversation_filename)


def _load_models(path: str | None) -> dict[str, Any]:
    if not path:
        return {"models": {}}
    with open(path) as f:
        data = yaml.load(f) or {}
    defaults = data.pop("defaults", None) or {}
    data["models"] = {
        key: merge_dicts(defaults, profile or {})
        for key, profile in (data.get("models") or {}).items()
    }
    if data.get("default") and data["default"] not in data["models"]:
        raise ValueError(f"Default model is not in {path}: {data['default']}")
    return data


def _require_model(params: dict[str, Any], key: str) -> str:
    if not params.get("model"):
        raise ValueError(f"{key}.model is not set")
    return params["model"]
