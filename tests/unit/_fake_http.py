"""A real HTTP/1.1 server on a loopback port, run on its own thread: the far end the brain's outbound
clients dial in the warm-path tests (``brain-voice-warm-path``).

It counts the TCP connections it accepts, which is the fact those tests are about, and records
each request it serves. It speaks just enough of three dialects:

- an OpenAI-compatible provider: ``GET .../models``, and ``POST .../chat/completions`` streamed as
  SSE from a script of replies (text, or tool calls);
- squoot_be's profile route, ``GET /v1/auth/me``, and any other ``json_routes`` it is given;
- anything else: 404.

``idle_close_after`` closes a connection that has been idle that long, the way a provider or proxy
with a shorter idle timeout than the brain's does. ``stall_models`` never answers the model list,
the way a hung provider would not; ``drop_models`` hangs up on it without an answer.

Its own thread and loop, not the test's: the client under test must dial a socket, not a
transport double, and a server on the test's loop could not answer while a synchronous test
blocks on its client.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

TEXT_REPLY = "Hello there."


def text_reply(text: str = TEXT_REPLY) -> dict[str, Any]:
    return {"content": text}


def tool_call_reply(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"tool_calls": [{"id": call_id, "name": name, "args": args}]}


@dataclass
class Recorded:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body or b"null")


@dataclass
class FakeHttpServer:
    idle_close_after: float | None = None
    stall_models: bool = False
    drop_models: bool = False
    replies: list[dict[str, Any]] = field(default_factory=list)
    profile: dict[str, Any] = field(
        default_factory=lambda: {"first_name": "Ann", "timezone": "Australia/Brisbane"}
    )
    json_routes: dict[str, Any] = field(default_factory=dict)
    connections: int = 0
    requests: list[Recorded] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # --- lifecycle ---------------------------------------------------------------------------

    def start(self) -> Self:
        server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        server.daemon_threads = True
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopping.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    @property
    def url(self) -> str:
        assert self._server is not None, "start the server first"
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def chat_requests(self) -> list[Recorded]:
        return [r for r in self.requests if r.path.endswith("/chat/completions")]

    # --- serving -----------------------------------------------------------------------------

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # A socket timeout on the connection: idle this long between requests, it is closed.
            timeout = fake.idle_close_after

            def setup(self) -> None:
                super().setup()
                with fake._lock:
                    fake.connections += 1

            def log_message(self, *_args: Any) -> None:
                pass

            def _record(self) -> Recorded:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                recorded = Recorded(
                    self.command,
                    self.path,
                    {k.lower(): v for k, v in self.headers.items()},
                    body,
                )
                with fake._lock:
                    fake.requests.append(recorded)
                return recorded

            def _send(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._record()
                if self.path.endswith("/models"):
                    if fake.stall_models:
                        fake._stopping.wait()
                        return
                    if fake.drop_models:
                        self.close_connection = True
                        return
                    listing = {"object": "list", "data": [_model_entry("m")]}
                    self._send(200, json.dumps(listing).encode(), "application/json")
                elif self.path.startswith("/v1/auth/me"):
                    self._send(200, json.dumps(fake.profile).encode(), "application/json")
                elif (route := self.path.split("?", 1)[0]) in fake.json_routes:
                    body = json.dumps(fake.json_routes[route]).encode()
                    self._send(200, body, "application/json")
                else:
                    self._send(404, b'{"error":"not found"}', "application/json")

            def do_POST(self) -> None:
                self._record()
                if not self.path.endswith("/chat/completions"):
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
                with fake._lock:
                    reply = fake.replies.pop(0) if fake.replies else text_reply()
                # Chunked, one event per chunk, as a provider streams it: the body ends with a
                # terminal chunk after `[DONE]`, which is what a client must read to reuse the
                # connection.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for event in _sse(reply):
                    self.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")

        return Handler


def _model_entry(model_id: str) -> dict[str, Any]:
    return {"id": model_id, "object": "model", "created": 0, "owned_by": "fake"}


def _sse(reply: dict[str, Any]) -> list[bytes]:
    """One scripted reply as Chat Completions stream events: its delta, a finish, then ``[DONE]``."""

    def chunk(delta: dict[str, Any], finish: str | None) -> bytes:
        body = {
            "id": "chatcmpl-fake",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return f"data: {json.dumps(body)}\n\n".encode()

    if "tool_calls" in reply:
        delta: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "index": i,
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["args"])},
                }
                for i, call in enumerate(reply["tool_calls"])
            ],
        }
        finish = "tool_calls"
    else:
        delta = {"role": "assistant", "content": reply["content"]}
        finish = "stop"
    return [chunk(delta, None), chunk({}, finish), b"data: [DONE]\n\n"]
