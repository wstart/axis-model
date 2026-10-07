"""测试公共设施。

服务端模块按裸名互相 import（from cache_manager import ...），所以把 mlx_server
加进 sys.path。需要真模型的测试用 Qwen3.5-0.8B：它和线上的 Qwen3.6-35B-A3B 同为
混合注意力（ArraysCache + KVCache），走的是同一条快照/恢复路径，加载只要一秒。
用 AXIS_TEST_MODEL 可指定别的模型目录；找不到就跳过这些测试。
"""

from __future__ import annotations

import glob
import http.client
import json
import os
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "mlx_server"))

import server  # noqa: E402


def _small_model() -> str:
    env = os.environ.get("AXIS_TEST_MODEL")
    if env:
        return env
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-0.8B-bf16/snapshots/*/"))
    return hits[0] if hits else ""


@pytest.fixture(scope="session")
def engine():
    path = _small_model()
    if not path or not Path(path).is_dir():
        pytest.skip("没有可用的小模型（设 AXIS_TEST_MODEL 指定）")
    e = server.Engine(path, "local", None)
    if not e.ready:
        pytest.skip(f"模型加载失败：{e._load_error}")
    return e


@pytest.fixture
def serve(monkeypatch):
    """serve(engine) 在随机端口起一个 HTTP 服务，后端用给定的 engine，返回端口。"""
    servers = []

    def start(engine_obj) -> int:
        monkeypatch.setattr(server, "ENGINE", engine_obj)
        srv = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv.server_address[1]

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def live_server(engine, serve):
    engine.pool.clear()
    return serve(engine)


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
