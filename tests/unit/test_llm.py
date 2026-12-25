import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from src.llm import _inject_inline_instructions, _strip_images, send
from src.message import Message

COMPLETION = {
    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.001},
}


class TestSend:
    @pytest.mark.asyncio
    async def test_agent_sdk_model_skips_openrouter(self):
        with (
            patch(
                "src.llm.fetch_agent_sdk_completion",
                new=AsyncMock(return_value=COMPLETION),
            ) as fetch_sdk,
            patch("src.llm.fetch_completion") as fetch,
        ):
            await send({"model": "agent-sdk/claude-opus-5-5"}, on_retry=lambda: None)
        fetch_sdk.assert_awaited_once()
        fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_agent_sdk_timeout_reports_request_timed_out(self, monkeypatch):
        async def hang(*_):
            await asyncio.sleep(1)

        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "token")
        body = {
            "model": "agent-sdk/claude-opus-5-5",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        with (
            patch("src.agent_sdk_client.TIMEOUT_SECONDS", 0.01),
            patch("src.agent_sdk_client.run_query", hang),
            pytest.raises(RuntimeError, match=r"^Request timed out$"),
        ):
            await send(body)


class TestInjectInlineInstructions:
    def test_no_assistant_injects_instruction(self):
        messages = [
            Message("user", "Hello", metadata={"inline_instruction": "be friendly"})
        ]
        result = _inject_inline_instructions(messages)
        assert result[0].content == "Hello [be friendly]"

    def test_instruction_before_assistant_not_injected(self):
        messages = [
            Message("user", "Hello", metadata={"inline_instruction": "be friendly"}),
            Message("assistant", "Hi there!"),
        ]
        result = _inject_inline_instructions(messages)
        assert result[0].content == "Hello"
        assert result[1].content == "Hi there!"

    def test_instruction_after_last_assistant_injected(self):
        messages = [
            Message("user", "Old", metadata={"inline_instruction": "instruction"}),
            Message("assistant", "Response"),
            Message("user", "New", metadata={"inline_instruction": "instruction"}),
        ]
        result = _inject_inline_instructions(messages)
        assert result[0].content == "Old"
        assert result[2].content == "New [instruction]"

    def test_does_not_mutate_originals(self):
        messages = [
            Message("user", "Hello", metadata={"inline_instruction": "instruction"}),
        ]
        _inject_inline_instructions(messages)
        assert messages[0].content == "Hello"

    def test_none_content_unchanged(self):
        messages = [
            Message("user", None, image="img.png"),
            Message("assistant", "Response"),
        ]
        result = _inject_inline_instructions(messages)
        assert result[0].content is None

    def test_no_metadata_unchanged(self):
        messages = [
            Message("user", "Hello"),
        ]
        result = _inject_inline_instructions(messages)
        assert result[0].content == "Hello"

    def test_brackets_in_content_without_instruction_unchanged(self):
        messages = [
            Message("user", "<document>text [footnote 1]</document>"),
            Message("assistant", "Response"),
        ]
        result = _inject_inline_instructions(messages)
        assert result[0].content == "<document>text [footnote 1]</document>"

    def test_synthetic_message_injects_instruction_only(self):
        messages = [
            Message("user", None, metadata={"inline_instruction": "be creative"}),
        ]
        result = _inject_inline_instructions(messages)
        assert len(result) == 1
        assert result[0].content == "[be creative]"

    def test_synthetic_message_dropped_after_response(self):
        messages = [
            Message("user", None, metadata={"inline_instruction": "be creative"}),
            Message("assistant", "Response"),
        ]
        result = _inject_inline_instructions(messages)
        assert len(result) == 1
        assert result[0].content == "Response"


class TestStripImages:
    def test_removes_image_from_message(self):
        messages = [Message("user", "Look", image="img.png")]
        result = _strip_images(messages)
        assert result[0].image is None
        assert result[0].content == "Look"

    def test_image_only_message_gets_placeholder(self):
        messages = [
            Message("user", None, image="img.png"),
            Message("assistant", "Response"),
        ]
        result = _strip_images(messages)
        assert len(result) == 2
        assert result[0].content == "[image]"
        assert result[0].image is None

    def test_does_not_mutate_originals(self):
        messages = [Message("user", "Look", image="img.png")]
        _strip_images(messages)
        assert messages[0].image == "img.png"
