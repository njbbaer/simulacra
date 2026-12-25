import os
from dataclasses import dataclass
from typing import Any

from .config import Config, character_file
from .conversation import Conversation
from .conversation_files import ConversationFile, ConversationFiles
from .utilities import atomic_write
from .yaml_config import load_fast, yaml

LINK_PREFIX = "file://./"


@dataclass
class State:
    """The character's current conversation, selected model and total spending."""

    conversation_file: str
    model: str | None = None
    total_cost: float = 0.0


class Store:
    """A character's state file, conversations, transcripts and trial records."""

    def __init__(self, path: str) -> None:
        self.path = character_file(path)
        self.dir = os.path.dirname(self.path)
        self.name = os.path.splitext(os.path.basename(self.path))[0]
        self._conversations = ConversationFiles(
            self._subdir("conversations"), self.name
        )

    @property
    def images_dir(self) -> str:
        return self._subdir("images")

    def load_state(self) -> State:
        """Return the saved state, or one pointing at a new conversation."""
        if not os.path.exists(self._state_path):
            return State(self.new_conversation_file())
        with open(self._state_path) as file:
            data = load_fast(file) or {}
        return State(
            os.path.basename(data["conversation_file"]),
            data.get("model"),
            float(data.get("total_cost", 0.0)),
        )

    def load_conversation(self, filename: str) -> Conversation:
        return Conversation(os.path.join(self._subdir("conversations"), filename))

    def save(self, state: State, conversation: Conversation, config: Config) -> None:
        """Write the state, then the conversation and its transcript."""
        current = self.parse(state.conversation_file).id
        data: dict[str, Any] = {
            "conversation_file": _link("conversations", state.conversation_file),
            "transcript_file": _link("transcripts", self._transcript_name(current)),
            "total_cost": state.total_cost,
            **({"model": state.model} if state.model else {}),
        }
        os.makedirs(self._subdir("conversations"), exist_ok=True)
        with atomic_write(self._state_path) as file:
            yaml.dump(data, file)
        conversation.save()
        self._write_transcript(conversation, config)

    def parse(self, filename: str) -> ConversationFile:
        """Return the conversation file's id and name."""
        parsed = self._conversations.parse_filename(filename)
        if not parsed:
            raise ValueError(f"Invalid conversation file format: {filename}")
        return parsed

    def conversation_file(self, conversation_id: int) -> str | None:
        """Return the filename of the conversation with the id, if it still exists."""
        try:
            return self._conversations.find(str(conversation_id)).filename
        except ValueError:
            return None

    def find_conversation(self, identifier: str) -> ConversationFile:
        return self._conversations.find(identifier)

    def new_conversation_file(self, name: str | None = None) -> str:
        files = self._conversations
        return files.generate_filename(files.next_id(), name)

    def rename_conversation(self, filename: str, name: str) -> tuple[str, str]:
        """Rename the conversation file, returning its new filename and the name."""
        return self._conversations.rename(filename, name)

    def add_trial(self, conversation: Conversation, record: dict[str, Any]) -> int:
        """Append the trial to the conversation's trial file and return its id."""
        conversation_id = self._id_of(conversation)
        path = os.path.join(
            self._subdir("trials"), f"{self.name}_{conversation_id}.yml"
        )
        trials: list[dict[str, Any]] = []
        if os.path.exists(path):
            with open(path) as file:
                trials = load_fast(file) or []
        trial_id = max((trial["id"] for trial in trials), default=0) + 1
        trials.append({"id": trial_id, **record})
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with atomic_write(path) as file:
            yaml.dump(trials, file)
        return trial_id

    def _write_transcript(self, conversation: Conversation, config: Config) -> None:
        conversation_id = self._id_of(conversation)
        transcript = conversation.format_as_transcript(
            config.character_name, config.user_name
        )
        os.makedirs(self._subdir("transcripts"), exist_ok=True)
        path = os.path.join(
            self._subdir("transcripts"), self._transcript_name(conversation_id)
        )
        with atomic_write(path) as file:
            file.write(transcript)

    def _id_of(self, conversation: Conversation) -> int:
        if conversation.path is None:
            raise ValueError("An in-memory conversation has no id")
        return self.parse(os.path.basename(conversation.path)).id

    def _transcript_name(self, conversation_id: int) -> str:
        return f"{self.name}_{conversation_id}.md"

    def _subdir(self, name: str) -> str:
        return os.path.join(self.dir, name)

    @property
    def _state_path(self) -> str:
        base, _ = os.path.splitext(self.path)
        return f"{base}.state.yml"


def _link(folder: str, filename: str) -> str:
    return f"{LINK_PREFIX}{folder}/{filename}"
