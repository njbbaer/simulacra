from collections.abc import Callable
from typing import Any

import httpx

from .agent_sdk_client import fetch_agent_sdk_completion, is_agent_sdk_model
from .api_client import fetch_completion
from .chat_completion import ChatCompletion
from .config import Config
from .message import Message
from .utilities import make_base64_loader

CACHE_CONTROL = {"type": "ephemeral", "ttl": "1h"}
CACHED_TAIL = 3


def build_body(
    config: Config,
    messages: list[Message],
    *,
    session_id: str,
    params: dict[str, Any] | None = None,
    injected_prompt: bool = True,
    feedback: str | None = None,
    include_images: bool = True,
) -> dict[str, Any]:
    """Return the chat request for the messages under the config's prompts."""
    return {
        "messages": _build_messages(
            config,
            messages,
            injected_prompt=injected_prompt,
            feedback=feedback,
            include_images=include_images,
        ),
        "session_id": session_id,
        **(config.api_params if params is None else params),
    }


def _build_messages(
    config: Config,
    messages: list[Message],
    *,
    injected_prompt: bool = True,
    feedback: str | None = None,
    include_images: bool = True,
) -> list[dict[str, Any]]:
    messages = _inject_inline_instructions(messages)
    if not include_images:
        messages = _strip_images(messages)
    cache = "claude" in config.model
    load_base64 = make_base64_loader(config.images_dir)

    built = [_turn("system", [_text_part(config.system_prompt, cache)])]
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

    if injected_prompt and (injected := _injected_prompt(config, messages, feedback)):
        built.append(_turn("system", [_text_part(injected, False)]))
    return built


async def send(
    body: dict[str, Any], on_retry: Callable[[], None] | None = None
) -> ChatCompletion:
    """Send the request to the Agent SDK or OpenRouter, by its model."""
    if is_agent_sdk_model(body["model"]):
        fetch = fetch_agent_sdk_completion
    else:
        fetch = fetch_completion
        if on_retry:
            fetch = fetch.retry_with(before_sleep=lambda _: on_retry())  # type: ignore[attr-defined]
    try:
        return ChatCompletion(await fetch(body))
    except (httpx.ReadTimeout, TimeoutError) as err:
        raise RuntimeError("Request timed out") from err


def _injected_prompt(
    config: Config, messages: list[Message], feedback: str | None
) -> str | None:
    parts = []
    if config.reinforcement_prompt:
        parts.append(config.reinforcement_prompt)
    continue_prompt = config.continue_prompt
    if continue_prompt and (not messages or messages[-1].role == "assistant"):
        parts.append(f"<instruct>{continue_prompt}</instruct>")
    if feedback:
        parts.append(feedback)
    return "\n\n".join(parts) if parts else None


def _strip_images(messages: list[Message]) -> list[Message]:
    """Replace image attachments with a text placeholder."""
    return [
        Message(msg.role, msg.content or "[image]", None, msg.metadata)
        if msg.image
        else msg
        for msg in messages
    ]


def _inject_inline_instructions(messages: list[Message]) -> list[Message]:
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
