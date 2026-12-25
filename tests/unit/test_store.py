import pytest

from src.config import Config
from src.store import State, Store
from src.yaml_config import yaml


@pytest.fixture
def store(fs) -> Store:
    fs.create_dir("/test/conversations")
    with open("/test/alice.yml", "w") as f:
        yaml.dump({"character_name": "Alice", "api_params": {"model": "m"}}, f)
    return Store("/test/alice.yml")


@pytest.fixture
def config(store: Store) -> Config:
    return Config(store.path)


class TestState:
    def test_points_at_a_new_conversation_without_a_state_file(self, store, fs):
        fs.create_file("/test/conversations/alice_4.yml")
        assert store.load_state() == State("alice_5.yml")

    def test_round_trips_through_the_file(self, store, config):
        state = State("alice_3.yml", "opus", 1.5)
        store.save(state, store.load_conversation("alice_3.yml"), config)
        assert store.load_state() == state

    def test_links_the_conversation_and_transcript(self, store, config):
        store.save(State("alice_3.yml"), store.load_conversation("alice_3.yml"), config)
        with open("/test/alice.state.yml") as f:
            saved = yaml.load(f)
        assert saved["conversation_file"] == "file://./conversations/alice_3.yml"
        assert saved["transcript_file"] == "file://./transcripts/alice_3.md"

    def test_names_files_after_the_character_file(self, fs):
        fs.create_file("/test/agatha.yml")
        assert Store("/test/agatha.yml").new_conversation_file() == "agatha_1.yml"


class TestSave:
    def test_writes_the_transcript(self, store, config):
        conversation = store.load_conversation("alice_3.yml")
        conversation.add_message("assistant", "Hi.")
        store.save(State("alice_3.yml"), conversation, config)
        with open("/test/transcripts/alice_3.md") as f:
            assert f.read() == "ALICE\n\nHi.\n"

    def test_leaves_the_character_file_unchanged(self, store, config):
        with open("/test/alice.yml") as f:
            original = f.read()
        store.save(
            State("alice_1.yml", total_cost=10.0),
            store.load_conversation("alice_1.yml"),
            config,
        )
        with open("/test/alice.yml") as f:
            assert f.read() == original


class TestConversationFiles:
    def test_parses_the_id_and_name(self, store):
        parsed = store.parse("alice_42_chat.yml")
        assert (parsed.id, parsed.name) == (42, "chat")

    def test_rejects_an_invalid_filename(self, store):
        with pytest.raises(ValueError, match="Invalid conversation file format"):
            store.parse("invalid.yml")

    def test_finds_a_renamed_conversation_by_id(self, store, fs):
        fs.create_file("/test/conversations/alice_2.yml")
        store.rename_conversation("alice_2.yml", "Quest")
        assert store.conversation_file(2) == "alice_2_quest.yml"
        assert store.conversation_file(3) is None


class TestTrials:
    def test_numbers_each_trial_in_the_conversation(self, store):
        conversation = store.load_conversation("alice_7.yml")
        assert store.add_trial(conversation, {"response": {"selected": "A"}}) == 1
        assert store.add_trial(conversation, {"response": {"selected": "B"}}) == 2
        with open("/test/trials/alice_7.yml") as f:
            assert yaml.load(f) == [
                {"id": 1, "response": {"selected": "A"}},
                {"id": 2, "response": {"selected": "B"}},
            ]
