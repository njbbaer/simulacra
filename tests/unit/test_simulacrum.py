import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src import simulacrum as simulacrum_module
from src.generator import Generation
from src.simulacrum import Simulacrum
from src.yaml_config import yaml

BOOK_TEXT = "Page one begins.\nThe hero sets out.\nThe quest is complete.\n"


@pytest.fixture
def book_sim(sim):
    with open("book.txt", "w") as f:
        f.write(BOOK_TEXT)
    update_config(book_path="book.txt")
    return sim


def update_config(**values: Any) -> None:
    with open("context.yml") as f:
        data = yaml.load(f)
    data.update(values)
    with open("context.yml", "w") as f:
        yaml.dump(data, f)


@contextmanager
def generating(sim: Simulacrum, *results: Any) -> Iterator[AsyncMock]:
    """Have the generator return each result in turn, or raise it if an error.

    Strings become generations, and functions are called in the generator's place."""
    queue = iter(results)

    async def generate(*args: Any, **kwargs: Any) -> Generation:
        result = next(queue)
        if isinstance(result, str):
            return Generation(result, result)
        if isinstance(result, BaseException):
            raise result
        return await result(*args, **kwargs)

    with patch.object(sim._generator, "generate", new_callable=AsyncMock) as mock:
        mock.side_effect = generate
        yield mock


def contents(sim: Simulacrum) -> list[str | None]:
    return [m.content for m in sim.current_conversation().messages]


def add_message(sim: Simulacrum, role: str, content: str | None) -> None:
    with sim._edit() as snapshot:
        snapshot.conversation.add_message(role, content)


def blocked() -> tuple[asyncio.Event, Any]:
    """Return an event and a generation that waits for it, then replies "New"."""
    release = asyncio.Event()

    async def generate(*_args: Any, **_kwargs: Any) -> Generation:
        await release.wait()
        return Generation("New", "New")

    return release, generate


class TestTranscribe:
    @pytest.mark.asyncio
    async def test_charges_cost_to_conversation(self, sim):
        with patch(
            "src.simulacrum.transcribe",
            new_callable=AsyncMock,
            return_value=("Hello there.", 0.25),
        ):
            assert await sim.transcribe(b"voice") == "Hello there."
        assert sim.current_conversation().cost == pytest.approx(0.25)


class TestExtractInlineInstruction:
    def test_with_instruction(self):
        text, instruction = simulacrum_module._extract_inline_instruction(
            "Hello [be concise]"
        )
        assert text == "Hello"
        assert instruction == "be concise"

    def test_preserves_brackets_mid_text(self):
        text, instruction = simulacrum_module._extract_inline_instruction("a [b] c [d]")
        assert text == "a [b] c"
        assert instruction == "d"


class TestAppendDocument:
    def test_with_text(self):
        result = simulacrum_module._append_document("my message", "doc content")
        assert result is not None
        assert "<document>\ndoc content\n</document>" in result
        assert "my message" in result

    def test_without_text(self):
        result = simulacrum_module._append_document(None, "doc content")
        assert result is not None
        assert "<document>\ndoc content\n</document>" in result


class TestUndo:
    def test_removes_user_and_assistant_pair(self, sim):
        sim.undo()
        assert contents(sim) == []

    def test_removes_only_user_when_last_message_is_user(self, sim):
        add_message(sim, "user", "another")
        sim.undo()
        assert contents(sim) == ["Hi", "Hello"]

    def test_removes_only_last_assistant_when_consecutive(self, sim):
        add_message(sim, "assistant", "continued")
        sim.undo()
        assert contents(sim) == ["Hi", "Hello"]

    def test_raises_when_no_messages(self, sim):
        sim.undo()
        with pytest.raises(ValueError, match="No messages to undo"):
            sim.undo()

    @pytest.mark.asyncio
    async def test_undo_retry_restores_previous_message(self, sim):
        with generating(sim, "retried"):
            await sim.retry()
        sim.undo_retry()
        assert contents(sim) == ["Hi", "Hello"]

    def test_undo_retry_without_a_retry(self, sim):
        with pytest.raises(ValueError, match="No retry to undo"):
            sim.undo_retry()


class TestRetry:
    @pytest.mark.asyncio
    async def test_a_read_during_a_retry_keeps_one_reply(self, sim):
        release, generate = blocked()
        with generating(sim, generate):
            retry = asyncio.create_task(sim.retry())
            await asyncio.sleep(0)
            sim.current_conversation()
            release.set()
            await retry
        assert contents(sim) == ["Hi", "New"]

    @pytest.mark.asyncio
    async def test_failed_retry_keeps_the_original(self, sim):
        with (
            generating(sim, RuntimeError("Response was empty")),
            pytest.raises(RuntimeError),
        ):
            await sim.retry()
        assert contents(sim) == ["Hi", "Hello"]

    @pytest.mark.asyncio
    async def test_a_failed_retry_leaves_its_note_for_the_next(self, sim):
        with generating(sim, RuntimeError("Response was empty"), "Two") as mock:
            with pytest.raises(RuntimeError):
                await sim.retry("too stiff")
            await sim.retry()
        assert "too stiff" in mock.call_args.kwargs["feedback"]

    @pytest.mark.asyncio
    async def test_shows_every_earlier_attempt_with_feedback(self, sim):
        with generating(sim, "Two", "Three", "Four") as mock:
            await sim.retry("too stiff")
            await sim.retry()
            await sim.retry("cheesy")

        calls = mock.call_args_list
        second, third = (call.kwargs["feedback"] for call in calls[1:])
        assert "too stiff" in second
        assert "Two" not in third
        shown = ["Hello", "too stiff", "Three", "cheesy"]
        order = [third.index(text) for text in shown]
        assert order == sorted(order)


class TestChangesDuringATurn:
    @pytest.mark.asyncio
    async def test_an_undo_drops_the_reply(self, sim):
        release, generate = blocked()
        with generating(sim, generate):
            chat = asyncio.create_task(sim.chat("Again", None, None))
            await asyncio.sleep(0)
            sim.undo()
            release.set()
            assert await chat == ""
        assert contents(sim) == ["Hi", "Hello"]

    @pytest.mark.asyncio
    async def test_a_new_conversation_drops_the_reply(self, sim):
        release, generate = blocked()
        with generating(sim, generate):
            chat = asyncio.create_task(sim.chat("Again", None, None))
            await asyncio.sleep(0)
            sim.new_conversation()
            release.set()
            assert await chat == ""
        assert contents(sim) == []
        sim.switch_conversation("0")
        assert contents(sim) == ["Hi", "Hello", "Again"]

    @pytest.mark.asyncio
    async def test_a_rename_keeps_the_reply(self, sim):
        release, generate = blocked()
        with generating(sim, generate):
            chat = asyncio.create_task(sim.chat("Again", None, None))
            await asyncio.sleep(0)
            sim.name_conversation("quest")
            release.set()
            assert await chat == "New"
        assert contents(sim) == ["Hi", "Hello", "Again", "New"]

    @pytest.mark.asyncio
    async def test_a_dropped_or_failed_turn_is_still_charged(self, sim):
        def spending(error: BaseException | None) -> Any:
            async def generate(_config, _messages, stats, **_kwargs) -> Generation:
                stats.requests.append({"cost": 0.25, "plan_cost": 0.0})
                if error:
                    raise error
                sim.undo()
                return Generation("New", "New")

            return generate

        with generating(sim, spending(None), spending(RuntimeError())):
            assert await sim.chat("Again", None, None) == ""
            with pytest.raises(RuntimeError):
                await sim.chat("Again", None, None)
        assert sim.current_conversation().cost == pytest.approx(0.5)


class TestConversations:
    def test_new_conversation_takes_the_next_id(self, sim):
        sim.new_conversation()
        assert sim.current_conversation().path == "conversations/context_1.yml"

    def test_compact_remembers_the_conversation_under_its_name(self, sim):
        sim.name_conversation("adventure")
        sim.compact_conversation()
        conversation = sim.current_conversation()
        assert conversation.path == "conversations/context_1_adventure.yml"
        assert conversation.messages == []
        assert conversation.memories == ["---\n\nHi\n\nTEST:\n\nHello"]

    def test_switches_by_id_or_name(self, sim, fs):
        fs.create_file("conversations/context_3_quest.yml", contents="messages: []\n")
        assert sim.switch_conversation("quest") == (3, "quest")
        assert sim.switch_conversation("0") == (0, None)
        assert contents(sim) == ["Hi", "Hello"]

    def test_names_the_conversation(self, sim):
        assert sim.name_conversation("My Adventure") == "my_adventure"
        assert contents(sim) == ["Hi", "Hello"]


class TestModels:
    @pytest.fixture
    def models_sim(self, sim):
        with open("models.yml", "w") as f:
            yaml.dump(
                {
                    "default": "one",
                    "models": {
                        "one": {"api_params": {"model": "a/one"}},
                        "two": {"api_params": {"model": "a/two"}},
                    },
                },
                f,
            )
        update_config(models="models.yml")
        return sim

    def test_selection_persists_across_conversations(self, models_sim):
        models_sim.set_model("two")
        models_sim.new_conversation()
        assert models_sim.models() == ("two", ["one", "two"])

    def test_rejects_an_unknown_model(self, models_sim):
        with pytest.raises(ValueError, match="Unknown model: nope"):
            models_sim.set_model("nope")
        assert models_sim.models()[0] == "one"


class TestApplyPreset:
    def test_known_preset(self, sim):
        result = sim.apply_preset("formal")
        assert result == "Formal Tone"
        assert sim._pending_instruction is not None
        assert sim._pending_instruction.content == "Be formal."
        assert sim._pending_instruction.preset_key == "formal"

    def test_unknown_preset_queues_nothing(self, sim):
        result = sim.apply_preset("nope")
        assert result is None
        assert sim._pending_instruction is None


class TestApplyInstruction:
    def test_queues_freeform_text(self, sim):
        sim.apply_instruction("be very creative")
        assert sim._pending_instruction is not None
        assert sim._pending_instruction.content == "be very creative"
        assert sim._pending_instruction.preset_key is None


class TestContinue:
    @pytest.mark.asyncio
    async def test_instruction_goes_on_the_last_user_message(self, sim):
        sim.undo()
        add_message(sim, "user", "Hi")
        with generating(sim, "Reply"):
            await sim.continue_conversation("do something")
        message = sim.current_conversation().messages[0]
        assert message.metadata["inline_instruction"] == "do something"

    @pytest.mark.asyncio
    async def test_instruction_gets_its_own_message_after_a_reply(self, sim):
        with generating(sim, "Reply"):
            await sim.continue_conversation("do something")
        messages = sim.current_conversation().messages
        assert messages[-2].content is None
        assert messages[-2].metadata["inline_instruction"] == "do something"
        assert messages[-1].content == "Reply"


class TestPresets:
    @pytest.mark.asyncio
    async def test_queued_preset_wraps_the_next_message(self, sim):
        sim.apply_preset("formal")
        with generating(sim, "Reply"):
            await sim.chat("Hello", None, None)
        message = sim.current_conversation().messages[-2]
        assert message.content == "Hello\n\n<instruct>\nBe formal.\n</instruct>"
        assert message.metadata["triggered_preset"] == "formal"
        assert sim._pending_instruction is None

    @pytest.mark.asyncio
    async def test_triggers_once_per_conversation(self, sim):
        with generating(sim, "Reply", "Reply"):
            await sim.chat("Please be formal about it", None, None)
            await sim.chat("Please be formal again", None, None)
        first, _, second, _ = sim.current_conversation().messages[2:]
        assert "<instruct>" in (first.content or "")
        assert second.content == "Please be formal again"

    @pytest.mark.asyncio
    async def test_overrides_apply_to_the_turn(self, sim):
        terse = {"content": "Be terse.", "overrides": {"api_params": {"top_p": 1}}}
        update_config(instruction_presets={"terse": terse})
        sim.apply_preset("terse")
        with generating(sim, "Reply") as mock:
            await sim.chat("Hello", None, None)
        assert mock.call_args.args[0].api_params == {"model": "test/model", "top_p": 1}


class TestChat:
    @pytest.mark.asyncio
    async def test_rejects_message_while_generating(self, sim):
        with patch.object(sim._generator, "_task", object()):
            with pytest.raises(ValueError, match="Still responding"):
                await sim.chat("second", None, None)
            with pytest.raises(ValueError, match="Still responding"):
                await sim.retry()
            with pytest.raises(ValueError, match="Still responding"):
                sim.undo_retry()

        assert contents(sim)[-1] != "second"

    @pytest.mark.asyncio
    async def test_documents_are_attached(self, sim):
        with generating(sim, "response content"):
            await sim.chat("hello", None, ["doc1", "doc2"])

        user_msg = sim.current_conversation().messages[-2]
        assert "<document>\ndoc1\n</document>" in (user_msg.content or "")
        assert "<document>\ndoc2\n</document>" in (user_msg.content or "")


class TestSyncBook:
    def test_appends_book_content_with_bookmark(self, book_sim):
        chunk, progress = book_sim.sync_book("hero sets out")
        msg = book_sim.current_conversation().messages[-1]
        assert msg.role == "user"
        assert "<book_content>" in msg.content
        assert "The hero sets out." in msg.content
        assert chunk == msg.content[len("<book_content>\n") : -len("\n</book_content>")]
        assert msg.metadata["end_idx"] == BOOK_TEXT.index("\n", BOOK_TEXT.index("hero"))
        assert 0 < progress < 1

    def test_appends_postscript_from_config(self, book_sim):
        update_config(book_postscript="Stay in character.")
        book_sim.sync_book("hero sets out")
        msg = book_sim.current_conversation().messages[-1]
        assert msg.content.endswith("</book_content>\n\nStay in character.")

    def test_omits_postscript_when_unset(self, book_sim):
        book_sim.sync_book("hero sets out")
        msg = book_sim.current_conversation().messages[-1]
        assert msg.content.endswith("</book_content>")

    def test_raises_without_book_path(self, sim):
        with pytest.raises(ValueError, match="No book path set"):
            sim.sync_book("anything")
