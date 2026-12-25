import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from src import agent_sdk_client

LAST_USER = "LAST-USER-MARKER."
MESSAGE = {"id": "msg", "type": "message", "role": "assistant", "model": "fake"}
TEXT_BLOCK = {"type": "text", "text": ""}
TEXT_DELTA = {"type": "text_delta", "text": "ok"}
EVENTS: list[dict[str, Any]] = [
    {
        "type": "message_start",
        "message": {**MESSAGE, "content": [], "usage": {"input_tokens": 1}},
    },
    {"type": "content_block_start", "index": 0, "content_block": TEXT_BLOCK},
    {"type": "content_block_delta", "index": 0, "delta": TEXT_DELTA},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 1},
    },
    {"type": "message_stop"},
]
STREAM = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in EVENTS)


@pytest.fixture
def isolated(monkeypatch, tmp_path) -> None:
    """Give the CLI its own home, work, config and temp directories, and drop any
    Claude or Anthropic settings inherited from the shell running the tests."""
    home, work, config, temp = (
        tmp_path / name for name in ("home", "work", "config", "tmp")
    )
    for path in (home, work, config, temp):
        path.mkdir()
    for key in list(os.environ):
        if key.startswith(("CLAUDE", "ANTHROPIC")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(agent_sdk_client.TOKEN_VAR, "fake-token")
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setitem(agent_sdk_client.CLI_ENV, "CLAUDE_CONFIG_DIR", str(config))
    monkeypatch.setitem(agent_sdk_client.CLI_ENV, "TMPDIR", str(temp))
    monkeypatch.setattr(agent_sdk_client, "WORK_DIR", str(work))
    monkeypatch.setattr(agent_sdk_client, "CONFIG_DIR", str(config))
    monkeypatch.setattr(agent_sdk_client, "SEEDS_PATH", str(config / "seeds.json"))


@pytest.fixture
def requests(isolated, monkeypatch):  # noqa: ARG001
    """Point the CLI at a local Messages API that streams "ok" to every call,
    yielding the body of each request it receives."""
    sent: list[dict[str, Any]] = []

    class FakeApi(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            sent.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(STREAM.encode())

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setitem(agent_sdk_client.CLI_ENV, "ANTHROPIC_BASE_URL", url)
    yield sent
    server.shutdown()


async def send(turns: list[dict[str, str]]) -> None:
    await agent_sdk_client.fetch_agent_sdk_completion(
        {
            "model": "agent-sdk/claude-opus-5-5",
            "messages": [
                {"role": "system", "content": "System."},
                *turns,
                {"role": "user", "content": LAST_USER},
            ],
        }
    )


async def last_text_sent(requests: list[dict[str, Any]]) -> str:
    await send(
        [
            {"role": "user", "content": "User one."},
            {"role": "assistant", "content": "Assistant one."},
        ]
    )
    content = requests[-1]["messages"][-1]["content"]
    return content if isinstance(content, str) else content[-1]["text"]


@pytest.mark.asyncio
async def test_learned_seeds_keep_the_cli_context_off_the_end(requests):
    """Fails when an SDK upgrade changes the context the bundled CLI adds."""
    assert await last_text_sent(requests) != LAST_USER, "the CLI added no context"
    assert await last_text_sent(requests) == LAST_USER


@pytest.mark.asyncio
async def test_the_cli_never_summarizes_a_long_history(requests, monkeypatch):
    """Fails when an SDK upgrade lets the CLI summarize despite DISABLE_COMPACT."""
    text = "The harbour was quiet and the lamps were lit along the pier. " * 350
    turns = [
        {"role": role, "content": f"{role} {i} {text}"}
        for i in range(30)
        for role in ("user", "assistant")
    ]
    window = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
    monkeypatch.setitem(agent_sdk_client.CLI_ENV, window, "100000")

    def answered_with_every_turn() -> bool:
        final = json.dumps(requests[-1]["messages"])
        return "user 0 The" in final and "assistant 29 The" in final

    with monkeypatch.context() as unprotected:
        unprotected.delitem(agent_sdk_client.CLI_ENV, "DISABLE_COMPACT")
        await send(turns)
    assert not answered_with_every_turn(), "the CLI no longer summarizes at all"

    await send(turns)
    assert answered_with_every_turn()
