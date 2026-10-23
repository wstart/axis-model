"""测试公共设施。

服务端模块按裸名互相 import（import splash_backend），所以把 mlx_server
加进 sys.path。推理在 splash 子进程里，这里用一个假的 splash 顶替：它按
splash 的协议应答，记下收到了什么、对端何时断开。转发层的行为因此不需要
模型和 GPU 就能测。真 splash 的端到端测试见 test_splash_live.py。
"""

from __future__ import annotations

import http.client
import json
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mlx_server"))

import backend  # noqa: E402
import server  # noqa: E402

MESSAGES_SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message",'
    b'"role":"assistant","content":[],"model":"axis_model","usage":{"input_tokens":10,'
    b'"cache_read_input_tokens":90,"output_tokens":0}}}\n\n'
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"text","text":""}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"Hel"}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"lo"}}\n\n'
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    b'"usage":{"output_tokens":5}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)
MESSAGES_JSON = {"id": "m", "type": "message", "role": "assistant", "model": "axis_model",
                 "content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn",
                 "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}}
CHAT_JSON = {"object": "chat.completion", "model": "axis_model",
             "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"},
                          "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 100, "completion_tokens": 5,
                       "prompt_tokens_details": {"cached_tokens": 90}}}
CHAT_SSE = (
    b'data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"}}]}\n\n'
    b'data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"lo"},'
    b'"finish_reason":"stop"}]}\n\n'
    b'data: {"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":100,'
    b'"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":90}}}\n\n'
    b'data: [DONE]\n\n'
)


class FakeSplash:
    """假的 splash 服务。mode：
    ok    正常应答
    slow  不应答，一直等到对端断开（流式时每 0.2 秒发一次保活，像 splash 那样）
    die   流式发出一段后直接断开连接，模拟 splash 崩溃
    """

    def __init__(self):
        self.mode = "ok"
        self.requests: list[tuple[str, dict]] = []
        self.disconnected = threading.Event()
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                stream = bool(body.get("stream"))
                if fake.mode == "slow" and not stream:
                    # 非流式：生成完才有响应，期间只能等对端断开
                    r, _, _ = select.select([self.connection], [], [], 10)
                    if r and not self.connection.recv(1, socket.MSG_PEEK):
                        fake.disconnected.set()
                    self.close_connection = True
                    return
                if not stream:
                    data = json.dumps(MESSAGES_JSON if self.path.startswith("/v1/messages")
                                      else CHAT_JSON).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                payload = MESSAGES_SSE if self.path.startswith("/v1/messages") else CHAT_SSE
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def chunk(b: bytes):
                    self.wfile.write(b"%X\r\n%s\r\n" % (len(b), b))
                    self.wfile.flush()

                if fake.mode == "die":
                    chunk(payload[:200])
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if fake.mode == "slow":
                    try:
                        for _ in range(100):
                            chunk(b"event: ping\ndata: {}\n\n")
                            time.sleep(0.2)
                    except OSError:
                        fake.disconnected.set()
                    self.close_connection = True
                    return
                chunk(payload)
                self.wfile.write(b"0\r\n\r\n")

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class _Alive:
    """顶替 splash 子进程：永远活着。"""

    def poll(self):
        return None


@pytest.fixture
def fake_splash():
    f = FakeSplash()
    yield f
    f.close()


def make_backend(port: int, ready: bool = True, ctx_dir: Path | None = None) -> backend.Backend:
    b = backend.Backend("", "local", ctx_dir, port=port)
    if ready:
        b.model_path, b.model_id, b._load_error = "/fake/model", "fake", None
        b.splash.proc = _Alive()
    return b


@pytest.fixture
def serve(monkeypatch):
    """serve(backend) 在随机端口起一个 HTTP 服务，后端用给定的 backend，返回端口。"""
    servers = []

    def start(backend) -> int:
        monkeypatch.setattr(server, "ENGINE", backend)
        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv.server_address[1]

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def proxy(fake_splash, serve, tmp_path):
    """接在假 splash 上的服务，返回对外端口。"""
    return serve(make_backend(fake_splash.port, ctx_dir=tmp_path))


def request(port: int, method: str, path: str, body: dict | None = None,
            timeout: float = 120) -> tuple[int, bytes]:
    """发一个请求，读完整个响应体（含 chunked 流）。"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    c.request(method, path, body=data, headers=headers)
    r = c.getresponse()
    out = r.read()
    c.close()
    return r.status, out
