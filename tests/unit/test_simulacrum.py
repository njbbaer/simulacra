import asyncio
import os
from unittest.mock import AsyncMock, patch

import pytest

from src.message import Message
from src.simulacrum import Generation, Simulacrum
from src.yaml_config import yaml

BOOK_TEXT = "Page one begins.\nThe hero sets out.\nThe quest is complete.\n"


@pytest.fixture
def book_sim(sim):
    with open("book.txt", "w") as f:
        f.write(BOOK_TEXT)
    with open("context.yml") as f:
        data = yaml.load(f)
    data["book_path"] = "book.txt"
    with open("context.yml", "w") as f:
        yaml.dump(data, f)
    sim.context.load()
    return sim


class TestTranscribe:
    @pytest.mark.asyncio
    async def test_charges_cost_to_conversation(self, sim):
        before = sim.get_conversation_cost()
        with patch(
            "src.simulacrum.transcribe",
            new_callable=AsyncMock,
            return_value=("Hello there.", 0.25),
        ):
            assert await sim.transcribe(b"voice") == "Hello there."
        assert sim.get_conversation_cost() == pytest.approx(before + 0.25)


class TestExtractInlineInstruction:
    def test_with_instruction(self):
        text, instruction = Simulacrum._extract_inline_instruction("Hello [be concise]")
        assert text == "Hello"
        assert instruction == "be concise"

    def test_preserves_brackets_mid_text(self):
        text, instruction = Simulacrum._extract_inline_instruction("a [b] c [d]")
        assert text == "a [b] c"
        assert instruction == "d"


class TestAppendDocument:
    def test_with_text(self):
        result = Simulacrum._append_document("my message", "doc content")
        assert result is not None
        assert "<document>\ndoc content\n</document>" in result
        assert "my message" in result

    def test_without_text(self):
        result = Simulacrum._append_document(None, "doc content")
        assert result is not None
        assert "<document>\ndoc content\n</document>" in result


class TestUndoRetry:
    def test_undo_removes_user_and_assistant_pair(self, sim):
        sim.undo()
        assert len(sim.context.conversation.messages) == 0

    def test_undo_removes_only_user_when_last_message_is_user(self, sim):
        sim.context.load()
        with sim.context.session():
            sim.context.conversation.messages.append(Message("user", "another"))
        sim.undo()
        msgs = sim.context.conversation.messages
        assert len(msgs) == 2
        assert msgs[0].role == "user" and msgs[0].content == "Hi"
        assert msgs[1].role == "assistant" and msgs[1].content == "Hello"

    def test_undo_removes_only_last_assistant_when_consecutive(self, sim):
        sim.context.load()
        with sim.context.session():
            sim.context.conversation.messages.append(Message("assistant", "continued"))
        sim.undo()
        msgs = sim.context.conversation.messages
        assert len(msgs) == 2
        assert msgs[0].role == "user" and msgs[0].content == "Hi"
        assert msgs[1].role == "assistant" and msgs[1].content == "Hello"

    def test_undo_raises_when_no_messages(self, sim):
        sim.context.load()
        with sim.context.session():
            sim.context.conversation.messages.clear()
        with pytest.raises(ValueError, match="No messages to undo"):
            sim.undo()

    @pytest.mark.asyncio
    async def test_undo_retry_restores_previous_message(self, sim):
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = Generation("retried", "retried")
            await sim.retry()

        sim.undo_retry()

        sim.context.load()
        assert [m.content for m in sim.context.conversation.messages] == ["Hi", "Hello"]

    def test_undo_retry_without_a_retry(self, sim):
        with pytest.raises(ValueError, match="No retry to undo"):
            sim.undo_retry()


class TestRetry:
    @pytest.mark.asyncio
    async def test_a_read_during_a_retry_keeps_one_reply(self, sim):
        release = asyncio.Event()

        async def slow(*_args, **_kwargs):
            await release.wait()
            return Generation("New", "New")

        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = slow
            retry = asyncio.create_task(sim.retry())
            await asyncio.sleep(0)
            sim.load_last_message()
            release.set()
            await retry

        sim.context.load()
        assert [m.content for m in sim.context.conversation.messages] == ["Hi", "New"]

    @pytest.mark.asyncio
    async def test_failed_retry_keeps_the_original(self, sim):
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = RuntimeError("Response was empty")
            with pytest.raises(RuntimeError):
                await sim.retry()

        sim.context.load()
        assert [m.content for m in sim.context.conversation.messages] == ["Hi", "Hello"]

    @pytest.mark.asyncio
    async def test_a_failed_retry_leaves_its_note_for_the_next(self, sim):
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = [
                RuntimeError("Response was empty"),
                Generation("Two", "Two"),
            ]
            with pytest.raises(RuntimeError):
                await sim.retry("too stiff")
            await sim.retry()

        assert "too stiff" in mock_gen.call_args.kwargs["feedback"]

    @pytest.mark.asyncio
    async def test_shows_every_earlier_attempt_with_feedback(self, sim):
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = [
                Generation(content, content) for content in ["Two", "Three", "Four"]
            ]
            await sim.retry("too stiff")
            await sim.retry()
            await sim.retry("cheesy")

        calls = mock_gen.call_args_list
        second, third = (call.kwargs["feedback"] for call in calls[1:])
        assert "too stiff" in second
        assert "Two" not in third
        shown = ["Hello", "too stiff", "Three", "cheesy"]
        order = [third.index(text) for text in shown]
        assert order == sorted(order)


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


class TestSetInlineInstruction:
    def test_on_existing_user_message(self, sim):
        sim.context.load()
        sim.context.conversation.messages.pop()  # remove assistant
        sim.context.save()

        sim._set_inline_instruction("do something")
        msgs = sim.context.conversation.messages
        assert msgs[-1].role == "user"
        assert msgs[-1].content == "Hi"
        assert msgs[-1].metadata["inline_instruction"] == "do something"

    def test_creates_synthetic_when_no_user_message(self, sim):
        sim.context.load()
        sim.context.conversation.messages.clear()
        sim.context.conversation.add_message("assistant", "Hi")
        sim.context.save()

        sim._set_inline_instruction("do something")
        msgs = sim.context.conversation.messages
        synthetic = [m for m in msgs if m.metadata.get("inline_instruction")]
        assert len(synthetic) == 1
        assert synthetic[0].role == "user"
        assert synthetic[0].content is None

    def test_creates_synthetic_when_last_message_is_assistant(self, sim):
        sim._set_inline_instruction("do something")
        msgs = sim.context.conversation.messages
        assert msgs[-1].role == "user"
        assert msgs[-1].content is None
        assert msgs[-1].metadata["inline_instruction"] == "do something"

    def test_replaces_instruction_on_existing_synthetic(self, sim):
        sim._set_inline_instruction("first")
        msg_count = len(sim.context.conversation.messages)
        sim._set_inline_instruction("second")
        msgs = sim.context.conversation.messages
        assert len(msgs) == msg_count
        assert msgs[-1].metadata["inline_instruction"] == "second"


class TestApplyPendingPreset:
    def test_wraps_text(self, sim):
        sim.apply_preset("formal")
        text, key = sim._apply_pending_preset("Hello")
        assert "<instruct>\nBe formal.\n</instruct>" in text
        assert "Hello" in text
        assert key == "formal"
        assert sim._pending_instruction is None

    def test_auto_triggers(self, sim):
        sim.context.load()
        text, key = sim._apply_pending_preset("Please be formal about it")
        assert "<instruct>\nBe formal.\n</instruct>" in text
        assert key == "formal"

    def test_no_match(self, sim):
        sim.context.load()
        text, key = sim._apply_pending_preset("Just a normal message")
        assert text == "Just a normal message"
        assert key is None

    def test_does_not_retrigger(self, sim):
        """A preset already triggered should not trigger again."""
        sim.context.load()
        sim.context.conversation.add_message(
            "user",
            "be formal",
            metadata={"triggered_preset": "formal"},
        )
        sim.context.save()
        sim.context.load()

        text, key = sim._apply_pending_preset("Please be formal again")
        assert key is None
        assert "<instruct>" not in text


class TestEphemeral:
    @pytest.fixture
    def ephemeral_sim(self, fs, context_data):  # noqa: ARG002
        with open("context.yml", "w") as f:
            yaml.dump(context_data, f)
        os.makedirs("conversations", exist_ok=True)
        conv_data = {
            "cost": 0.5,
            "messages": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "old reply"},
            ],
        }
        with open("conversations/context_0.yml", "w") as f:
            yaml.dump(conv_data, f)
        return Simulacrum("context.yml", ephemeral=True)

    @pytest.mark.asyncio
    async def test_starts_with_empty_conversation(self, ephemeral_sim):
        sim = ephemeral_sim
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = Generation("response", "response")
            await sim.chat("hello", None, None)

        msgs = sim.context.conversation.messages
        assert len(msgs) == 2
        assert msgs[0].role == "user" and msgs[0].content == "hello"
        assert msgs[1].role == "assistant" and msgs[1].content == "response"

    @pytest.mark.asyncio
    async def test_does_not_persist_changes(self, ephemeral_sim):
        sim = ephemeral_sim
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = Generation("response", "response")
            await sim.chat("hello", None, None)

        with open("conversations/context_0.yml") as f:  # noqa: ASYNC230
            saved_conv = yaml.load(f)
        assert saved_conv["cost"] == 0.5
        assert len(saved_conv["messages"]) == 2

        with open("context.yml") as f:  # noqa: ASYNC230
            saved_ctx = yaml.load(f)
        assert saved_ctx["total_cost"] == 0.0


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

        assert sim.context.conversation.messages[-1].content != "second"

    @pytest.mark.asyncio
    async def test_documents_are_attached(self, sim):
        with patch.object(sim, "_generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = Generation("response content", "response content")
            await sim.chat("hello", None, ["doc1", "doc2"])

        msgs = sim.context.conversation.messages
        user_msg = next(
            m
            for m in msgs
            if m.role == "user" and m.content and "<document>" in m.content
        )
        assert "<document>\ndoc1\n</document>" in user_msg.content
        assert "<document>\ndoc2\n</document>" in user_msg.content


class TestSyncBook:
    def test_appends_book_content_with_bookmark(self, book_sim):
        chunk, progress = book_sim.sync_book("hero sets out")
        msg = book_sim.context.conversation.messages[-1]
        assert msg.role == "user"
        assert "<book_content>" in msg.content
        assert "The hero sets out." in msg.content
        assert chunk == msg.content[len("<book_content>\n") : -len("\n</book_content>")]
        assert msg.metadata["end_idx"] == BOOK_TEXT.index("\n", BOOK_TEXT.index("hero"))
        assert 0 < progress < 1

    def test_appends_postscript_from_context(self, book_sim):
        with open("context.yml") as f:
            data = yaml.load(f)
        data["book_postscript"] = "Stay in character."
        with open("context.yml", "w") as f:
            yaml.dump(data, f)
        book_sim.sync_book("hero sets out")
        msg = book_sim.context.conversation.messages[-1]
        assert msg.content.endswith("</book_content>\n\nStay in character.")

    def test_omits_postscript_when_unset(self, book_sim):
        book_sim.sync_book("hero sets out")
        msg = book_sim.context.conversation.messages[-1]
        assert msg.content.endswith("</book_content>")

    def test_raises_without_book_path(self, sim):
        with pytest.raises(ValueError, match="No book path set"):
            sim.sync_book("anything")
