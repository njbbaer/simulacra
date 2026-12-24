from collections.abc import Callable
from typing import Any

import httpx

from ..agent_sdk_client import fetch_agent_sdk_completion, is_agent_sdk_model
from ..api_client import fetch_completion
from ..chat_completion import ChatCompletion
from ..context import Context
from ..message import Message
from ..request_recorder import RequestRecorder
from ..utilities import make_base64_loader

CACHE_CONTROL = {"type": "ephemeral", "ttl": "1h"}
CACHED_TAIL = 3


class ChatExecutor:
    def __init__(
        self,
        context: Context,
        *,
        request_key: str,
        skip_injected_prompt: bool = False,
        feedback: str | None = None,
        extra_messages: list[Message] | None = None,
        include_images: bool = True,
        record: bool = True,
    ) -> None:
        self.context = context
        self.request_key = request_key
        self._skip_injected_prompt = skip_injected_prompt
        self._feedback = feedback
        self._extra_messages = extra_messages or []
        self._include_images = include_images
        self._record = record

    async def execute(
        self,
        params: dict[str, Any] | None = None,
        on_retry: Callable[[], None] | None = None,
    ) -> ChatCompletion:
        body = {
            "messages": self._build_messages(),
            "session_id": self.context.session_id,
            **(self.context.api_params if params is None else params),
        }
        if is_agent_sdk_model(body["model"]):
            fetch = fetch_agent_sdk_completion
        else:
            fetch = fetch_completion
            if on_retry:
                fetch = fetch.retry_with(before_sleep=lambda _: on_retry())  # type: ignore[attr-defined]
        try:
            data = await fetch(body)
        except (httpx.ReadTimeout, TimeoutError) as err:
            raise RuntimeError("Request timed out") from err

        if self._record:
            RequestRecorder().record(body, data, self.request_key)
        completion = ChatCompletion(data)
        self.context.increment_cost(completion.cost, completion.plan_cost)
        return completion

    def _build_messages(self) -> list[dict[str, Any]]:
        data = self.context.resolved_data
        messages = [*self.context.conversation.messages, *self._extra_messages]
        messages = self._inject_inline_instructions(messages)
        if not self._include_images:
            messages = self._strip_images(messages)
        cache = "claude" in self.context.model
        load_base64 = make_base64_loader(self.context.images_dir)

        built = [_turn("system", [_text_part(data["system_prompt"], cache)])]
        for i, msg in enumerate(messages):
            content: list[dict[str, Any]] = []
            if msg.image:
                url = f"data:image/jpeg;base64,{load_base64(msg.image)}"
                content.append(
                    {"type": "image_url", "image_url": {"url": url, "detail": "low"}}
                )
            if msg.content:
                in_tail = len(messages) - i <= CACHED_TAIL
                content.append(_text_part(msg.content, cache and in_tail))
            built.append(_turn(msg.role, content))

        if not self._skip_injected_prompt and (
            injected := self._build_injected_prompt(
                messages,
                data.get("reinforcement_prompt"),
                data.get("continue_prompt"),
                self._feedback,
            )
        ):
            built.append(_turn("system", [_text_part(injected, False)]))
        return built

    @staticmethod
    def _build_injected_prompt(
        messages: list,
        reinforcement_prompt: str | None,
        continue_prompt: str | None,
        feedback: str | None,
    ) -> str | None:
        parts = []
        if reinforcement_prompt:
            parts.append(reinforcement_prompt)
        if continue_prompt and (not messages or messages[-1].role == "assistant"):
            parts.append(f"<instruct>{continue_prompt}</instruct>")
        if feedback:
            parts.append(feedback)
        return "\n\n".join(parts) if parts else None

    @staticmethod
    def _strip_images(messages: list) -> list:
        """Replace image attachments with a text placeholder."""
        return [
            Message(msg.role, msg.content or "[image]", None, msg.metadata)
            if msg.image
            else msg
            for msg in messages
        ]

    @staticmethod
    def _inject_inline_instructions(messages: list) -> list:
        """Inject inline instructions from metadata into unresponded user messages."""
        last_assistant_idx = -1
        for i, msg in enumerate(messages):
            if msg.role == "assistant":
                last_assistant_idx = i

        result = []
        for i, msg in enumerate(messages):
            instruction = msg.metadata.get("inline_instruction")
            if instruction and i > last_assistant_idx:
                content = f"{msg.content or ''} [{instruction}]".strip()
                result.append(Message(msg.role, content, msg.image, msg.metadata))
            elif msg.content or msg.image:
                result.append(msg)
        return result


def _turn(role: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    return {"role": role, "content": content}


def _text_part(text: str, cache: bool) -> dict[str, Any]:
    """Return a text part with line breaks normalized and trailing ones removed."""
    text = "\n".join(text.splitlines()).rstrip("\n")
    part: dict[str, Any] = {"type": "text", "text": text}
    if cache:
        part["cache_control"] = dict(CACHE_CONTROL)
    return part
