"""转发层的行为测试。每条对应一个已确认的问题或约束，后端是 conftest 里的假 splash。"""

from __future__ import annotations

import http.client
import json
import socket
import struct
import time
from types import SimpleNamespace

import pytest

import backend
import proxy
from conftest import CHAT_SSE, MESSAGES_SSE, make_backend, request
from stats import Stats


# ---------- 请求改写 ----------

def test_any_model_name_is_accepted():
    """splash 对不认识的模型名回 404，而 Claude Code 的后台任务会用 haiku 之类的名字。"""
    b = proxy.prepare_body({"model": "claude-haiku-4-5", "messages": []},
                            backend.Config(), "/v1/messages")
    assert b["model"] == backend.MODEL_ALIAS


def test_panel_defaults_fill_only_missing_fields():
    cfg = backend.Config()
    b = proxy.prepare_body({"messages": [], "temperature": 0}, cfg, "/v1/messages")
    assert b["temperature"] == 0                # 0 是有效值，不能当成没给
    assert b["top_p"] == cfg.top_p and b["top_k"] == cfg.top_k
    assert b["max_tokens"] == cfg.max_tokens
    assert "min_p" not in b                     # Anthropic 协议没有 min_p

    b = proxy.prepare_body({"messages": [], "max_completion_tokens": 50}, cfg,
                            "/chat/completions")
    assert "max_tokens" not in b                # 客户端用新字段给了上限
    assert b["min_p"] == cfg.min_p


def test_thinking_follows_panel_unless_request_sets_template_switch():
    """Qwen 模板默认思考；Anthropic 的 thinking 字段压不过模板开关，只能靠 kwargs 关。"""
    cfg = backend.Config()
    b = proxy.prepare_body({"messages": [], "thinking": {"type": "enabled", "budget_tokens": 2048}},
                            cfg, "/v1/messages")
    assert b["chat_template_kwargs"]["enable_thinking"] is False

    b = proxy.prepare_body({"messages": [], "chat_template_kwargs": {"enable_thinking": True}},
                            cfg, "/chat/completions")
    assert b["chat_template_kwargs"]["enable_thinking"] is True

    # 顶层 enable_thinking 布尔值沿用给 kwargs，免得 splash 校验两者不一致而报 400
    b = proxy.prepare_body({"messages": [], "enable_thinking": True}, cfg, "/chat/completions")
    assert b["chat_template_kwargs"]["enable_thinking"] is True

    # Qwen4 用 chat_template_kwargs.reasoning_effort 控档位，不能硬塞冲突的 enable_thinking
    b = proxy.prepare_body({"messages": [], "chat_template_kwargs": {"reasoning_effort": "high"}},
                            cfg, "/v1/messages")
    assert b["chat_template_kwargs"] == {"reasoning_effort": "high", "preserve_thinking": True}


# ---------- 转发与统计 ----------

def test_messages_stream_passes_through_and_counts_cache(proxy, fake_splash):
    code, out = request(proxy, "POST", "/v1/messages", {
        "model": "whatever", "stream": True,
        "messages": [{"role": "user", "content": "hi"}]})
    assert code == 200
    assert out == MESSAGES_SSE                  # 逐字节原样转发
    path, body = fake_splash.requests[-1]
    assert path == "/v1/messages" and body["model"] == backend.MODEL_ALIAS

    _, st = request(proxy, "GET", "/stats")
    st = json.loads(st)
    # Anthropic 的 input_tokens 不含缓存命中部分：总输入 = 10 + 90
    assert st["total_in"] == 100 and st["total_cached"] == 90 and st["total_out"] == 5
    assert st["cache_hit_rate"] == 90.0


def test_dsh_path_is_mapped(proxy, fake_splash):
    """dsh 请求 /chat/completions，splash 只认 /v1/chat/completions。"""
    code, out = request(proxy, "POST", "/chat/completions", {
        "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "hi"}]})
    assert code == 200 and out == CHAT_SSE
    assert fake_splash.requests[-1][0] == "/v1/chat/completions"

    _, ctx = request(proxy, "GET", "/contexts")
    c = json.loads(ctx)["contexts"][-1]
    assert (c["input_tokens"], c["cached_tokens"], c["output_tokens"]) == (100, 90, 5)
    assert c["preview"] == "hi"


@pytest.mark.parametrize("path", ["/v1/messages", "/chat/completions"])
def test_nonstream_is_recorded(proxy, path):
    code, out = request(proxy, "POST", path, {"messages": [{"role": "user", "content": "hi"}]})
    assert code == 200
    _, ctx = request(proxy, "GET", "/contexts")
    c = json.loads(ctx)["contexts"][-1]
    assert (c["input_tokens"], c["cached_tokens"]) == (100, 90)
    _, full = request(proxy, "GET", f"/contexts/{c['id']}")
    assert json.loads(full)["raw_output"] == "Hello"


def test_reasoning_effort_request_records_context_without_enable_thinking(proxy):
    """客户端只传 chat_template_kwargs.reasoning_effort 时，记录上下文不能假设一定有 enable_thinking。"""
    for effort, want in (("high", True), ("none", False)):
        code, _ = request(proxy, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"reasoning_effort": effort},
        })
        assert code == 200
        _, ctx = request(proxy, "GET", "/contexts")
        cid = json.loads(ctx)["contexts"][-1]["id"]
        _, full = request(proxy, "GET", f"/contexts/{cid}")
        assert json.loads(full)["enable_thinking"] is want


# ---------- 客户端断开后 splash 应停止生成 ----------

@pytest.mark.parametrize("path", ["/v1/messages", "/chat/completions"])
def test_nonstream_client_timeout_cancels_upstream(proxy, fake_splash, path):
    """非流式请求没有输出可写，客户端超时放弃后若不掐断上游，splash 会一直生成到
    max_tokens，后面的请求全得排队；客户端再重试，同一个活就叠着做好几遍。"""
    fake_splash.mode = "slow"
    c = http.client.HTTPConnection("127.0.0.1", proxy, timeout=1.5)
    c.request("POST", path, body=json.dumps({"messages": [{"role": "user", "content": "x"}]}),
              headers={"Content-Type": "application/json"})
    with pytest.raises(TimeoutError):
        c.getresponse()
    c.close()
    assert fake_splash.disconnected.wait(3)


def test_stream_client_disconnect_cancels_upstream(proxy, fake_splash):
    """Claude Code 里按 Esc：转发不停的话 splash 白白生成到 max_tokens。"""
    fake_splash.mode = "slow"
    s = socket.create_connection(("127.0.0.1", proxy))
    data = json.dumps({"stream": True, "messages": [{"role": "user", "content": "x"}]}).encode()
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(data), data))
    buf = b""
    while b"ping" not in buf:
        chunk = s.recv(65536)
        assert chunk, "流提前结束"
        buf += chunk
    s.close()
    assert fake_splash.disconnected.wait(3)


# ---------- 出错时的响应格式 ----------

def test_messages_stream_error_is_sse_event(proxy, fake_splash):
    """响应头发出后 splash 断了，不能往流里再写一个 HTTP 500，要发 SSE error 事件并正常收尾。"""
    fake_splash.mode = "die"
    code, out = request(proxy, "POST", "/v1/messages", {
        "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert code == 200
    assert b"event: error" in out and "推理引擎中途断开".encode() in out
    # 失败的请求不计入统计，否则一串 in=0 会把 TPM 和命中率拉低
    _, st = request(proxy, "GET", "/stats")
    assert json.loads(st)["total_requests"] == 0


def test_openai_stream_error_is_reported(proxy, fake_splash):
    fake_splash.mode = "die"
    code, out = request(proxy, "POST", "/chat/completions", {
        "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert code == 200
    assert b'data: {"error"' in out


@pytest.mark.parametrize("path,key", [("/v1/messages", "type"), ("/chat/completions", "error")])
def test_unreachable_engine_returns_503(serve, path, key):
    """splash 刚崩溃或正在重启时，按各自协议回 503，不能一声不吭地断开连接。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]       # 拿到一个没人监听的端口
    port = serve(make_backend(dead))
    code, out = request(port, "POST", path, {"messages": [{"role": "user", "content": "x"}]})
    assert code == 503 and key in json.loads(out)


# ---------- 待命模式 ----------

def test_standby_stats(serve, fake_splash):
    port = serve(make_backend(fake_splash.port, ready=False))
    code, out = request(port, "GET", "/stats")
    assert code == 200
    assert "rpm" in json.loads(out)


@pytest.mark.parametrize("path", ["/v1/messages", "/chat/completions"])
def test_standby_inference_returns_503(serve, fake_splash, path):
    port = serve(make_backend(fake_splash.port, ready=False))
    code, _ = request(port, "POST", path, {"messages": [{"role": "user", "content": "x"}]})
    assert code == 503
    assert not fake_splash.requests


# ---------- 模型目录 ----------

def test_drafts_are_not_listed_as_models(tmp_path):
    """草稿模型只给主模型配对用，单独加载必然失败，不该出现在切换列表里。"""
    for name, cfg in (("Qwen3.6-35B-A3B-8bit", {"model_type": "qwen3_5_moe"}),
                      ("Qwen3.6-35B-A3B-DFlash2", {"model_type": "qwen3",
                                                   "dflash_config": {"block_size": 8}})):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "model.safetensors").write_bytes(b"x")
    assert [m["id"] for m in backend.discover_models([str(tmp_path)])] == ["Qwen3.6-35B-A3B-8bit"]


# ---------- 上下文留存 ----------

def test_context_dir_is_bounded(tmp_path):
    """每个请求落一个含完整 prompt 的 JSON，不清理会无限增长。"""
    st = Stats(context_dir=tmp_path)
    for i in range(st.keep_files + 30):
        st.record_context({"id": f"{i:08x}", "time": 1_700_000_000 + i, "preview": "x"})
    files = sorted(tmp_path.glob("req-*.json"))
    assert len(files) == st.keep_files
    # 留下的是最新的那些
    assert json.loads(files[-1].read_text())["id"] == f"{st.keep_files + 29:08x}"


# ---------- 日志 ----------

def test_client_reset_after_response_is_not_logged(proxy, capsys):
    """客户端拿到想要的部分就直接断开（Claude Code 里按 Esc），keep-alive 连接上
    等下一个请求时会读到 RST。这不是错误，不该往日志里打一整段 traceback。"""
    s = socket.create_connection(("127.0.0.1", proxy))
    data = json.dumps({"messages": [{"role": "user", "content": "x"}]}).encode()
    s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              b"Content-Length: %d\r\n\r\n%s" % (len(data), data))
    assert s.recv(65536)
    # SO_LINGER 为 0 时 close 直接发 RST
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    s.close()
    time.sleep(0.5)
    assert "ConnectionResetError" not in capsys.readouterr().err


# ---------- 草稿模型 ----------

class FakeDownloader:
    """start() 后保持 running，直到测试把它标成 done 并放好文件。"""

    def __init__(self):
        self.started: list[str] = []
        self.state = {"status": "idle"}

    def start(self, repo, total_gb=0.0, subdir=""):
        self.started.append(repo)
        self.state = {"status": "running", "repo": repo}
        return {"ok": True}

    def status(self):
        return dict(self.state)


def test_missing_draft_is_downloaded_then_loaded(tmp_path, monkeypatch):
    """每个新家族的模型第一次用都缺草稿：应自动开始下载，下完自动加载，
    而不是让用户自己去查该配哪个草稿。"""
    model = tmp_path / "Qwen3.8-27B-4bit"
    model.mkdir()
    (model / "config.json").write_text("{}")
    dl = FakeDownloader()
    monkeypatch.setattr(backend, "DOWNLOADER", dl)
    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(tmp_path)])
    monkeypatch.setattr(backend, "start_download", lambda repo, subdir="": dl.start(repo))
    # 只换掉 backend 模块里的 time：轮询下载状态不必真等 5 秒，测试自己的 sleep 照常
    monkeypatch.setattr(backend, "time", SimpleNamespace(time=time.time, sleep=lambda s: None))
    monkeypatch.setattr(backend.splash_backend, "installed", lambda: True)
    monkeypatch.setattr(backend.splash_backend, "family", lambda p: "Qwen3.8-27B")
    monkeypatch.setattr(backend.splash_backend, "draft_repo", lambda f: "incoai/Qwen3.8-27B-DFlash2")
    loaded = []
    monkeypatch.setattr(backend.splash_backend, "prepare", lambda p, d: (loaded.append(d.name), p)[1])
    monkeypatch.setattr(backend.splash_backend.Splash, "start", lambda self, p, mid: 1.0)
    monkeypatch.setattr(backend.splash_backend.Splash, "alive", property(lambda self: bool(loaded)))

    b = backend.Backend("", "local", None, port=1)
    msg = b.load(str(model))
    assert "失败" in msg and "已开始下载" in msg
    assert dl.started == ["incoai/Qwen3.8-27B-DFlash2"]
    assert not b.ready

    # 下载完成：草稿落盘，状态变 done，后台线程随即加载
    draft = tmp_path / "Qwen3.8-27B-DFlash2"
    draft.mkdir()
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors").write_bytes(b"x")
    dl.state["status"] = "done"
    for _ in range(100):
        if b.ready:
            break
        time.sleep(0.05)
    assert b.ready and loaded == ["Qwen3.8-27B-DFlash2"]


def test_switch_to_model_without_draft_keeps_current_one(tmp_path, monkeypatch):
    """切到缺草稿的模型时要先下草稿（27B 的 3.85 GB 实测 31 分钟），这期间正在用的
    模型不能先被停掉，否则服务整段时间都在待命；下完再自动切过去。"""
    target = tmp_path / "Qwen3.8-27B-4bit"
    target.mkdir()
    (target / "config.json").write_text("{}")
    dl = FakeDownloader()
    monkeypatch.setattr(backend, "DOWNLOADER", dl)
    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(tmp_path)])
    monkeypatch.setattr(backend, "start_download", lambda repo, subdir="": dl.start(repo))
    monkeypatch.setattr(backend, "time", SimpleNamespace(time=time.time, sleep=lambda s: None))
    monkeypatch.setattr(backend.splash_backend, "installed", lambda: True)
    monkeypatch.setattr(backend.splash_backend, "family", lambda p: "Qwen3.8-27B")
    monkeypatch.setattr(backend.splash_backend, "draft_repo", lambda f: "incoai/Qwen3.8-27B-DFlash2")
    monkeypatch.setattr(backend.splash_backend, "prepare", lambda p, d: p)
    stops: list[int] = []
    monkeypatch.setattr(backend.splash_backend.Splash, "stop", lambda self: stops.append(1))
    monkeypatch.setattr(backend.splash_backend.Splash, "start", lambda self, p, mid: 1.0)
    monkeypatch.setattr(backend.splash_backend.Splash, "alive", property(lambda self: True))

    b = backend.Backend("", "local", None, port=1)
    b.model_path, b.model_id = "/models/Qwen3.6-35B-A3B-8bit", "Qwen3.6-35B-A3B-8bit"
    msg = b.load(str(target))
    assert "已开始下载" in msg and "当前模型继续可用" in msg
    assert not stops and b.ready and b.model_id == "Qwen3.6-35B-A3B-8bit"

    draft = tmp_path / "Qwen3.8-27B-DFlash2"
    draft.mkdir()
    (draft / "config.json").write_text("{}")
    (draft / "model.safetensors").write_bytes(b"x")
    dl.state["status"] = "done"
    for _ in range(100):
        if b.model_id == "Qwen3.8-27B-4bit":
            break
        time.sleep(0.05)
    assert b.model_id == "Qwen3.8-27B-4bit" and stops == [1]


def test_extra_splash_args_from_env(monkeypatch, tmp_path):
    """基准要传 --verify-rows all 让输出可复现，测试实例要传 --max-memory 免得挤占线上服务。"""
    seen = {}

    class _Proc:
        stdout = iter(())

        def poll(self):
            return None

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        return _Proc()

    monkeypatch.setenv("AXIS_SPLASH_ARGS", "--verify-rows all --max-memory 30G")
    monkeypatch.setattr(backend.splash_backend.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(backend.splash_backend.Splash, "_get", lambda self, path: {"status": "ready"})
    backend.splash_backend.Splash(1, None, "axis_model").start(tmp_path, "m")
    assert seen["cmd"][-4:] == ["--verify-rows", "all", "--max-memory", "30G"]
