"""真 splash 的端到端测试：转发层依赖的 splash 行为在这里核实。

需要真模型：AXIS_SPLASH_MODEL 指向一个 splash 支持的 MLX 模型目录（配套草稿模型
放在同一父目录下），否则整个文件跳过。加载约 20 秒，内存占用与模型体积相当。

  AXIS_SPLASH_MODEL=~/Desktop/model/Qwen3.6-35B-A3B-8bit python3 -m pytest tests/test_splash_live.py
"""

from __future__ import annotations

import http.client
import inspect
import json
import os
import socket
import time

import pytest

from backend import Backend
import server
import splash_backend
from conftest import request

MODEL = os.path.expanduser(os.environ.get("AXIS_SPLASH_MODEL", ""))
pytestmark = pytest.mark.skipif(not MODEL or not splash_backend.installed(),
                                reason="设 AXIS_SPLASH_MODEL 并安装 splash 后才跑")

WEATHER_TOOL = {"name": "get_weather", "description": "Get the current weather of a city.",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                                 "required": ["city"]}}


@pytest.fixture(scope="module")
def backend():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    b = Backend(MODEL, "live", None, port=port)
    assert b.ready, b._load_error
    yield b
    b.splash.stop()


@pytest.fixture
def port(backend, serve):
    return serve(backend)


def _ask(port: int, path: str, body: dict) -> dict:
    code, out = request(port, "POST", path, body)
    assert code == 200, out
    return json.loads(out)


def test_any_model_name_and_no_thinking_by_default(port):
    r = _ask(port, "/v1/messages", {
        "model": "claude-haiku-4-5", "max_tokens": 200,
        # 客户端要求思考，面板默认关：以面板为准
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "Reply with exactly one word: pong"}]})
    assert [b["type"] for b in r["content"]] == ["text"]
    assert "pong" in r["content"][0]["text"].lower()


def test_tool_call_round_trip(port):
    msgs = [{"role": "user", "content": "What's the weather in Paris? Use the tool."}]
    r = _ask(port, "/v1/messages", {"max_tokens": 300, "tools": [WEATHER_TOOL], "messages": msgs})
    assert r["stop_reason"] == "tool_use"
    call = next(b for b in r["content"] if b["type"] == "tool_use")
    assert call["name"] == "get_weather" and "paris" in call["input"]["city"].lower()

    msgs += [{"role": "assistant", "content": r["content"]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"],
                                           "content": "Sunny, 21°C"}]}]
    r = _ask(port, "/v1/messages", {"max_tokens": 300, "tools": [WEATHER_TOOL], "messages": msgs})
    assert r["stop_reason"] == "end_turn" and "21" in r["content"][-1]["text"]


def test_dsh_chat_completions_without_thinking(port):
    """dsh 走 /chat/completions；OpenAI 协议下 Qwen 模板默认思考，要靠面板开关关掉。"""
    r = _ask(port, "/chat/completions", {
        "thinking": {"type": "enabled"}, "max_tokens": 50,
        "messages": [{"role": "user", "content": "Reply with exactly one word: pong"}]})
    msg = r["choices"][0]["message"]
    assert not msg.get("reasoning_content")
    assert "pong" in (msg.get("content") or "").lower()


def test_same_prefix_hits_cache(port):
    system = inspect.getsource(server)[:30_000]
    for q in ("What does prepare_body do?", "What does the Tap class do?"):
        _ask(port, "/v1/messages", {"max_tokens": 16, "system": system,
                                    "messages": [{"role": "user", "content": q}]})
    _, ctx = request(port, "GET", "/contexts")
    last = json.loads(ctx)["contexts"][-1]
    assert last["cached_tokens"] > last["input_tokens"] * 0.9


def test_nonstream_client_timeout_cancels_generation(port, backend):
    """客户端超时放弃后，splash 应停止生成，后面的请求不必排队。"""
    before = backend.splash.status()["requests"]["cancelled"]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
    c.request("POST", "/v1/messages", body=json.dumps({
        "max_tokens": 4000, "messages": [{"role": "user", "content":
            "Write every integer from 1 to 3000 in ascending order, separated by commas."}]}),
        headers={"Content-Type": "application/json"})
    with pytest.raises(TimeoutError):
        c.getresponse()
    c.close()
    time.sleep(2)
    assert backend.splash.status()["requests"]["cancelled"] > before
