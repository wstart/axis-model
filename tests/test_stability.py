"""稳定性问题的复现测试。每条对应一个已确认的问题，修复前应当失败。"""

from __future__ import annotations

import http.client
import inspect
import json
import socket
import time

import pytest

import server
from conftest import request
from stats import Stats

# 小模型对这个提示会一直写到 max_tokens：3000 token 约 16 秒
LONG_GEN = "Write every integer from 1 to 1500 in ascending order, separated by commas, without skipping any."


def _long_system(chars: int) -> str:
    import argparse, collections, http.server, json.decoder, email.message, logging
    src = "\n\n".join(inspect.getsource(m) for m in
                      (argparse, collections, http.server, json.decoder, email.message, logging))
    return src[:chars]


def _open_stream(port: int, body: dict) -> socket.socket:
    """裸套接字发一个流式请求，方便模拟客户端中途断开（Claude Code 里按 Esc）。"""
    s = socket.create_connection(("127.0.0.1", port))
    data = json.dumps(dict(body, stream=True)).encode()
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(data), data))
    return s


def _quick(port: int) -> float:
    """断开后紧接着的一个小请求，返回它的耗时。"""
    t = time.time()
    code, _ = request(port, "POST", "/v1/messages", {
        "max_tokens": 4, "temperature": 0,
        "messages": [{"role": "user", "content": "Say hi."}]})
    assert code == 200
    return time.time() - t


# ---------- 客户端断开后应停止生成 ----------

def test_disconnect_during_generation_frees_worker(live_server):
    """断开后服务若继续生成到 max_tokens，后面的请求要排队等十几秒。"""
    s = _open_stream(live_server, {"max_tokens": 3000, "temperature": 0,
                                   "messages": [{"role": "user", "content": LONG_GEN}]})
    buf = b""
    while b"content_block_delta" not in buf:
        chunk = s.recv(65536)
        assert chunk, "流提前结束"
        buf += chunk
    s.close()
    assert _quick(live_server) < 5.0


def test_disconnect_during_prefill_frees_worker(live_server):
    """预填阶段没有任何输出可写，必须主动探测断开，否则要等整段预填做完。"""
    s = _open_stream(live_server, {"max_tokens": 4, "temperature": 0,
                                   "system": _long_system(160_000),
                                   "messages": [{"role": "user", "content": "hi"}]})
    time.sleep(1.0)
    s.close()
    assert _quick(live_server) < 4.0


@pytest.mark.parametrize("path", ["/v1/messages", "/chat/completions"])
def test_nonstream_client_timeout_frees_worker(live_server, path):
    """非流式请求没有输出可写，客户端超时放弃后服务若不知道，会一直生成到 max_tokens，
    后面的请求全得排队；客户端再重试，同一个活就叠着做好几遍。"""
    c = http.client.HTTPConnection("127.0.0.1", live_server, timeout=1.5)
    c.request("POST", path, body=json.dumps({
        "max_tokens": 3000, "temperature": 0,
        "messages": [{"role": "user", "content": LONG_GEN}]}),
        headers={"Content-Type": "application/json"})
    with pytest.raises(TimeoutError):
        c.getresponse()
    c.close()
    assert _quick(live_server) < 5.0


def test_retry_after_disconnect_reuses_cache_and_matches(live_server, engine):
    """断开后重试同一请求：缓存要接得上，输出要和干净状态下一致。"""
    body = {"max_tokens": 12, "temperature": 0, "system": _long_system(30_000),
            "messages": [{"role": "user", "content": "What is the first class defined above?"}]}
    s = _open_stream(live_server, dict(body, max_tokens=3000,
                                       messages=[{"role": "user", "content": LONG_GEN}]))
    buf = b""
    while b"content_block_delta" not in buf:
        buf += s.recv(65536)
    s.close()

    code, out = request(live_server, "POST", "/v1/messages", body)
    assert code == 200
    r = json.loads(out)
    assert r["usage"]["cache_read_input_tokens"] > 0

    engine.pool.clear()
    _, clean = request(live_server, "POST", "/v1/messages", body)
    assert r["content"] == json.loads(clean)["content"]


def test_retry_after_prefill_disconnect_resumes_and_matches(live_server, engine):
    """预填中途断开：已算完的部分应保留，重试接着算，结果与干净状态一致。"""
    body = {"max_tokens": 12, "temperature": 0, "system": _long_system(160_000),
            "messages": [{"role": "user", "content": "What is the first class defined above?"}]}
    s = _open_stream(live_server, body)
    time.sleep(1.5)
    s.close()

    code, out = request(live_server, "POST", "/v1/messages", body)
    assert code == 200
    r = json.loads(out)
    assert r["usage"]["cache_read_input_tokens"] > 0

    engine.pool.clear()
    _, clean = request(live_server, "POST", "/v1/messages", body)
    assert r["content"] == json.loads(clean)["content"]


# ---------- 中途出错不能让缓存槽与实际状态脱节 ----------

def test_failed_prefill_does_not_claim_uncomputed_tokens(engine, monkeypatch):
    """prepare() 先把整段 prompt 记进槽里，预填中途出错时槽会声称缓存了
    根本没算过的 token；之后若有 prompt 以它为前缀，就会接在残缺的状态上生成。"""
    engine.pool.clear()
    real = engine.model
    calls = {"n": 0}

    class Exploding:
        def __getattr__(self, k):
            return getattr(real, k)

        def __call__(self, *a, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom")
            return real(*a, **kw)

    monkeypatch.setattr(engine, "model", Exploding())
    with pytest.raises(RuntimeError):
        engine.submit({"max_tokens": 4, "temperature": 0, "system": _long_system(30_000),
                       "messages": [{"role": "user", "content": "hi"}]})
    monkeypatch.setattr(engine, "model", real)

    # 只有第一块（2048 token）真正进了 cache
    for m in engine.pool.slots.values():
        assert len(m.tokens) <= 2048


# ---------- 出错时的响应格式 ----------

class FailingEngine:
    """先吐一段正文再抛错，模拟生成中途出错。"""
    ready = True
    model_id = "fake"

    def submit(self, body):
        emit = body.get("_emit")
        if emit:
            emit("partial ")
        raise RuntimeError("boom")


def test_messages_stream_error_is_sse_event(serve):
    """响应头发出后再出错，不能往流里再写一个 HTTP 500，要发 SSE error 事件并正常收尾。"""
    port = serve(FailingEngine())
    code, out = request(port, "POST", "/v1/messages", {
        "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert code == 200
    assert b"event: error" in out and b"boom" in out


def test_openai_stream_error_is_reported(serve):
    port = serve(FailingEngine())
    code, out = request(port, "POST", "/chat/completions", {
        "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert code == 200
    assert b'"error"' in out and b"boom" in out


def test_openai_nonstream_error_returns_500(serve):
    """非流式出错时不能一声不吭地断开连接。"""
    port = serve(FailingEngine())
    code, out = request(port, "POST", "/chat/completions", {
        "messages": [{"role": "user", "content": "x"}]})
    assert code == 500
    assert json.loads(out)["error"]["message"] == "boom"


# ---------- 待命模式 ----------

@pytest.fixture(scope="module")
def standby_engine():
    e = server.Engine("", "local", None)
    assert not e.ready
    return e


def test_standby_stats(serve, standby_engine):
    port = serve(standby_engine)
    code, out = request(port, "GET", "/stats")
    assert code == 200
    assert "rpm" in json.loads(out)


def test_standby_cache_clear(serve, standby_engine):
    port = serve(standby_engine)
    code, out = request(port, "POST", "/cache/clear", {})
    assert code == 200


# ---------- 上下文留存 ----------

def test_context_dir_is_bounded(tmp_path):
    """每个请求落一个含完整 prompt 的 JSON，不清理会无限增长。"""
    st = Stats(context_dir=tmp_path)
    for i in range(st.keep_files + 30):
        st.record_context({"id": f"{i:08x}", "time": 1_700_000_000 + i, "rendered_prompt": "x"})
    files = sorted(tmp_path.glob("req-*.json"))
    assert len(files) == st.keep_files
    # 留下的是最新的那些
    assert json.loads(files[-1].read_text())["id"] == f"{st.keep_files + 29:08x}"
