import json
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
def requests(monkeypatch, tmp_path):
    """Run the CLI against a local Messages API that streams "ok" to every call."""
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
    monkeypatch.setenv(agent_sdk_client.TOKEN_VAR, "fake-token")
    monkeypatch.setitem(agent_sdk_client.CLI_ENV, "ANTHROPIC_BASE_URL", url)
    monkeypatch.setitem(agent_sdk_client.CLI_ENV, "CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(agent_sdk_client, "CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(agent_sdk_client, "SEEDS_PATH", str(tmp_path / "seeds.json"))
    yield sent
    server.shutdown()


async def last_text_sent(requests: list[dict[str, Any]]) -> str:
    await agent_sdk_client.fetch_agent_sdk_completion(
        {
            "model": "agent-sdk/claude-opus-5-5",
            "messages": [
                {"role": "system", "content": "System."},
                {"role": "user", "content": "User one."},
                {"role": "assistant", "content": "Assistant one."},
                {"role": "user", "content": LAST_USER},
            ],
        }
    )
    content = requests[-1]["messages"][-1]["content"]
    return content if isinstance(content, str) else content[-1]["text"]


@pytest.mark.asyncio
async def test_learned_seeds_keep_the_cli_context_off_the_end(requests):
    """Fails when an SDK upgrade changes the context the bundled CLI adds."""
    assert await last_text_sent(requests) != LAST_USER, "the CLI added no context"
    assert await last_text_sent(requests) == LAST_USER
