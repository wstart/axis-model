"""转发层第二轮的行为测试：访问限制、同源页面、Responses、思考保留、纯文本模型的
图片、统计与上下文、工具段预热。后端是 conftest 里的假 splash。"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time

import pytest

import backend
import proxy
from conftest import MESSAGES_JSON, MESSAGES_SSE, make_backend, request

# Responses 的应答，形状照 splash 1.4 的 api_shapes.py / server.py：
# input_tokens 含命中缓存的部分；推理项的 summary 与 content 是同一段文字
RESPONSES_USAGE = {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 90,
                                                                  "cache_write_tokens": 10},
                   "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 1},
                   "total_tokens": 105}
RESPONSES_JSON = {
    "id": "resp_abc", "object": "response", "status": "completed", "model": "axis_model",
    "incomplete_details": None, "error": None, "usage": RESPONSES_USAGE,
    "output": [
        {"id": "rs_abc_0", "type": "reasoning", "status": "completed",
         "summary": [{"type": "summary_text", "text": "hmm"}],
         "content": [{"type": "reasoning_text", "text": "hmm"}], "encrypted_content": None},
        {"id": "msg_abc_1", "type": "message", "status": "completed", "role": "assistant",
         "content": [{"type": "output_text", "text": "Hello", "annotations": []}]},
    ],
}


def _event(name: str, **payload) -> bytes:
    return b"event: %s\ndata: %s\n\n" % (name.encode(), json.dumps({"type": name, **payload}).encode())


_CALL = {"id": "fc_abc_1", "type": "function_call", "status": "in_progress", "call_id": "c1",
         "name": "Bash", "arguments": ""}
RESPONSES_SSE = b"".join([
    _event("response.created", response={"id": "resp_abc", "object": "response",
                                         "status": "in_progress", "output": [], "usage": None}),
    _event("response.in_progress", response={"id": "resp_abc", "object": "response",
                                             "status": "in_progress", "output": [], "usage": None}),
    _event("response.output_item.added", output_index=0, item={
        "id": "msg_abc_0", "type": "message", "status": "in_progress", "role": "assistant",
        "content": []}),
    _event("response.output_text.delta", item_id="msg_abc_0", output_index=0, delta="Hel"),
    _event("response.output_text.delta", item_id="msg_abc_0", output_index=0, delta="lo"),
    _event("response.output_item.done", output_index=0, item={
        "id": "msg_abc_0", "type": "message", "status": "completed", "role": "assistant",
        "content": [{"type": "output_text", "text": "Hello", "annotations": []}]}),
    _event("response.output_item.added", output_index=1, item=_CALL),
    _event("response.function_call_arguments.delta", item_id="fc_abc_1", output_index=1,
           delta='{"command": "ls"}'),
    _event("response.output_item.done", output_index=1,
           item=dict(_CALL, status="completed", arguments='{"command": "ls"}')),
    _event("response.completed", response={"id": "resp_abc", "object": "response",
                                           "status": "completed", "output": [],
                                           "usage": RESPONSES_USAGE}),
])


# splash /status 的片段，字段名照 splash 1.4（engine/Status.cpp）与线上实际返回
STATUS = {
    "maximum_context_tokens": 262144, "memory_pressure": "warning", "thermal_state": "fair",
    "memory_actual": {"allocated_bytes": 2**34, "current_bytes": 2**34, "peak_bytes": 2**34 + 2**31},
    "active_requests": [{"id": 7, "phase": "prefill", "priority": "normal", "prompt_tokens": 4096,
                         "prompt_processed": 2048, "generated_tokens": 0, "max_new_tokens": 256,
                         "age_ms": 1500.5}],
}


@pytest.fixture
def splash(fake_splash):
    """conftest 的假 splash 再加上 GET/DELETE 路由（/status、已存的 Responses）、
    Responses 应答，以及几种 mode：paced 时流式 Messages 先发 message_start，0.3 秒后才出
    正文，再过 0.2 秒结束，用来量首字与解码耗时；warmfail 时预热请求（max_tokens 为 1）
    回 503；warmhold 时预热请求等 fake.hold 置位才应答。各测试里与 proxy 夹具用的是
    同一个实例。"""
    fake = fake_splash
    fake.gets = []
    fake.stored = {"resp_abc": RESPONSES_JSON}
    fake.status = STATUS
    fake.hold = threading.Event()
    base = fake.srv.RequestHandlerClass

    class H(base):
        def _send(self, code: int, ctype: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            fake.gets.append(self.path)
            rid = self.path.removeprefix("/v1/responses/")
            if self.path == "/status":
                self._send(200, "application/json", json.dumps(fake.status).encode())
            elif rid in fake.stored:
                self._send(200, "application/json", json.dumps(fake.stored[rid]).encode())
            else:
                self._send(404, "application/json", b'{"error": {"message": "not found"}}')

        def do_DELETE(self):
            rid = self.path.removeprefix("/v1/responses/")
            if fake.stored.pop(rid, None):
                self._send(200, "application/json",
                           json.dumps({"id": rid, "object": "response", "deleted": True}).encode())
            else:
                self._send(404, "application/json", b'{"error": {"message": "not found"}}')

        def _paced(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            head, rest = MESSAGES_SSE.split(b"\n\n", 1)     # message_start 之后才是正文
            body_part, tail = rest.rsplit(b"event: message_delta", 1)
            for part, pause in ((head + b"\n\n", 0.3), (body_part, 0.2),
                                (b"event: message_delta" + tail, 0)):
                self.wfile.write(b"%X\r\n%s\r\n" % (len(part), part))
                self.wfile.flush()
                time.sleep(pause)
            self.wfile.write(b"0\r\n\r\n")

        def do_POST(self):
            if fake.mode in ("paced", "warmfail", "warmhold") and self.path == "/v1/messages":
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                warmup = body.get("max_tokens") == 1
                if fake.mode == "warmfail" and warmup:
                    self._send(503, "application/json", b'{"type": "error", "error": '
                               b'{"type": "overloaded_error", "message": "busy"}}')
                    return
                if fake.mode == "warmhold" and warmup:
                    fake.hold.wait(5)
                if body.get("stream"):
                    self._paced()
                else:
                    self._send(200, "application/json", json.dumps(MESSAGES_JSON).encode())
                return
            if self.path != "/v1/responses":
                return super().do_POST()
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.requests.append((self.path, body))
            if not body.get("stream"):
                self._send(200, "application/json", json.dumps(RESPONSES_JSON).encode())
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = RESPONSES_SSE[:300] if fake.mode == "die" else RESPONSES_SSE
            self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))
            if fake.mode == "die":          # 发出一段后直接断开，模拟 splash 崩溃
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            self.wfile.write(b"0\r\n\r\n")

    fake.srv.RequestHandlerClass = H
    return fake


@pytest.fixture(autouse=True)
def _fresh_warmups(monkeypatch):
    """预热登记是模块级的，每个测试从空白开始。"""
    monkeypatch.setattr(proxy, "_warmed", set())
    monkeypatch.setattr(proxy, "_warmed_gen", None)


def call(port: int, method: str, path: str, body=None,
         headers: dict | None = None) -> tuple[int, bytes]:
    """带自定义请求头发一个请求。headers 里给了 Host 就不再自动加。"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    h = {"Content-Type": "application/json"} if data is not None else {}
    h.update(headers or {})
    c.request(method, path, body=data, headers={k: v for k, v in h.items() if v is not None})
    r = c.getresponse()
    out = r.read()
    c.close()
    return r.status, out


def temperature(port: int) -> float:
    return json.loads(request(port, "GET", "/config")[1])["temperature"]


# ---------- 访问限制 ----------

@pytest.mark.parametrize("host", ["evil.example", "evil.example:{port}", "127.0.0.1:1",
                                  "localhost.evil.example:{port}", "192.168.1.5:{port}"])
def test_foreign_host_is_refused(proxy, host):
    """DNS 重绑定：网页把自己的域名解析到 127.0.0.1 后，浏览器发来的 Host 仍是那个域名。
    不挡的话，网页就能读到 /contexts 里的完整对话。"""
    code, out = call(proxy, "GET", "/contexts", headers={"Host": host.format(port=proxy)})
    assert code == 403
    assert "Host" in json.loads(out)["error"]["message"]


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "[::1]:{port}",
                                  "127.0.0.1", "localhost", "LocalHost:{port}"])
def test_local_hosts_are_accepted(proxy, host):
    """Claude Code、dsh、curl 与菜单栏应用（URLSession 带 Host 127.0.0.1:1234）都在其中。"""
    code, _ = call(proxy, "GET", "/stats", headers={"Host": host.format(port=proxy)})
    assert code == 200


def test_missing_host_is_refused(proxy):
    with socket.create_connection(("127.0.0.1", proxy)) as s:
        s.sendall(b"GET /contexts HTTP/1.0\r\n\r\n")
        assert s.recv(65536).startswith(b"HTTP/1.1 403")


def test_refusal_uses_protocol_error_shape(proxy):
    code, out = call(proxy, "POST", "/v1/messages", {"messages": []},
                     headers={"Host": "evil.example"})
    assert code == 403 and json.loads(out)["type"] == "error"


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://127.0.0.1:1",
                                    "https://127.0.0.1:{port}"])
def test_cross_site_page_cannot_change_settings(proxy, origin):
    """别的网页（含沙箱 iframe 的 null、本机其他端口的页面）跨站发请求都带着自己的
    Origin，不能借用户的浏览器改配置、切模型、触发下载。"""
    before = temperature(proxy)
    code, _ = call(proxy, "POST", "/config", {"temperature": before + 0.1},
                   headers={"Origin": origin.format(port=proxy)})
    assert code == 403
    assert temperature(proxy) == before


def test_own_page_origin_is_accepted(proxy):
    """网页界面经本服务提供，与接口同源，它发的 POST 带的是本服务自己的 Origin。"""
    for origin in (f"http://127.0.0.1:{proxy}", f"http://localhost:{proxy}"):
        code, _ = call(proxy, "POST", "/config", {"top_k": 20}, headers={"Origin": origin})
        assert code == 200


@pytest.mark.parametrize("ctype", ["text/plain", "application/x-www-form-urlencoded",
                                   "multipart/form-data; boundary=x", None])
def test_post_requires_json_content_type(proxy, ctype):
    """网页不经预检就能跨站发出的 POST 只能是这几种类型（或不带类型）。"""
    before = temperature(proxy)
    code, out = call(proxy, "POST", "/config", json.dumps({"temperature": 0.05}).encode(),
                     headers={"Content-Type": ctype})
    assert code == 415 and "application/json" in json.loads(out)["error"]["message"]
    assert temperature(proxy) == before


@pytest.mark.parametrize("ctype", ["application/json; charset=utf-8", "Application/JSON"])
def test_json_content_type_variants_are_accepted(proxy, ctype):
    code, _ = call(proxy, "POST", "/config", {"top_k": 20}, headers={"Content-Type": ctype})
    assert code == 200


def test_connection_stays_usable_after_refusal(proxy):
    """拒绝前已读完请求体：同一条 keep-alive 连接上的下一个请求照常处理。"""
    c = http.client.HTTPConnection("127.0.0.1", proxy, timeout=10)
    c.request("POST", "/config", body=b'{"top_k": 20}', headers={"Content-Type": "text/plain"})
    r = c.getresponse()
    r.read()
    assert r.status == 415
    c.request("GET", "/config")
    r = c.getresponse()
    assert r.status == 200 and json.loads(r.read())["top_k"] == 20
    c.close()


# ---------- 同源页面 ----------

@pytest.mark.parametrize("path", ["/", "/status", "/ready", "/chat-assets/x.js",
                                  "/chat-assets/../status", "/index.html"])
def test_splash_endpoints_are_not_exposed(proxy, splash, path):
    """模型接口以外的路径都归网页界面（这里没有启用，回 503），一个也不转给 splash：
    它的 /status 等管理接口不对外，自带的网页聊天也已由网页界面取代。"""
    code, _ = request(proxy, "GET", path)
    assert code == 503 and not splash.gets


def test_web_chat_goes_through_proxy(proxy, splash):
    """页面同源发出的对话请求走本服务的转发：面板的采样默认值、思考开关与统计都生效。"""
    code, _ = call(proxy, "POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}], "stream": True,
        "stream_options": {"include_usage": True}, "reasoning_effort": "high"},
        headers={"Origin": f"http://127.0.0.1:{proxy}"})
    assert code == 200
    path, body = splash.requests[-1]
    assert path == "/v1/chat/completions" and body["model"] == "axis_model"
    assert body["temperature"] == 0.7 and body["chat_template_kwargs"]["enable_thinking"] is False
    _, ctx = request(proxy, "GET", "/contexts")
    assert json.loads(ctx)["contexts"][-1]["preview"] == "hi"


def test_models_report_input_modalities(serve, fake_splash):
    """客户端读 /v1/models 的 input_modalities 决定给不给上传图片。"""
    b = make_backend(fake_splash.port)
    b.vision = True
    port = serve(b)
    first = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]
    assert first["id"] == "axis_model" and "image" in first["input_modalities"]
    b.vision = False
    first = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]
    assert first["input_modalities"] == ["text"] and first["vision"] is False


# ---------- Responses（Codex） ----------

def test_responses_request_is_rewritten():
    """模型名换成别名、补采样默认值；上限补在 max_output_tokens 上（splash 不认 Responses
    里的 max_tokens）；思考仍以面板为准，压过 Codex 总会带上的 reasoning.effort。"""
    cfg = backend.Config()
    b = proxy.prepare_body({"model": "gpt-5-codex", "input": "hi",
                            "reasoning": {"effort": "high"}}, cfg, "/v1/responses")
    assert b["model"] == "axis_model" and b["max_output_tokens"] == cfg.max_tokens
    assert "max_tokens" not in b and b["min_p"] == cfg.min_p and b["top_k"] == cfg.top_k
    assert b["chat_template_kwargs"]["enable_thinking"] is False

    b = proxy.prepare_body({"input": "hi", "max_output_tokens": 77}, cfg, "/v1/responses")
    assert b["max_output_tokens"] == 77


def test_responses_stream_passes_through_and_counts(proxy, splash):
    code, out = request(proxy, "POST", "/v1/responses", {
        "model": "gpt-5-codex", "stream": True, "instructions": "be brief",
        "input": [{"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "hi"}]}]})
    assert code == 200 and out == RESPONSES_SSE
    assert splash.requests[-1][0] == "/v1/responses"

    st = json.loads(request(proxy, "GET", "/stats")[1])
    assert (st["total_in"], st["total_cached"], st["total_out"]) == (100, 90, 5)
    c = json.loads(request(proxy, "GET", "/contexts")[1])["contexts"][-1]
    assert (c["input_tokens"], c["cached_tokens"], c["output_tokens"]) == (100, 90, 5)
    assert c["preview"] == "hi" and c["stop_reason"] == "completed"
    full = json.loads(request(proxy, "GET", f"/contexts/{c['id']}")[1])
    assert full["raw_output"] == 'Hello[tool_call Bash] {"command": "ls"}'
    assert full["system"] == "be brief"


def test_responses_nonstream_is_recorded(proxy, splash):
    code, out = request(proxy, "POST", "/v1/responses", {"input": "hi"})
    assert code == 200 and json.loads(out)["id"] == "resp_abc"
    c = json.loads(request(proxy, "GET", "/contexts")[1])["contexts"][-1]
    assert (c["input_tokens"], c["cached_tokens"], c["preview"]) == (100, 90, "hi")
    full = json.loads(request(proxy, "GET", f"/contexts/{c['id']}")[1])
    assert full["raw_output"] == "hmmHello"      # 推理的 summary 与 content 只取一份


def test_stored_response_get_and_delete_pass_through(proxy, splash):
    """Codex 拿 previous_response_id 接着聊；取、删 splash 存下的结果原样透传。"""
    code, out = request(proxy, "GET", "/v1/responses/resp_abc")
    assert code == 200 and json.loads(out)["id"] == "resp_abc"
    code, out = request(proxy, "DELETE", "/v1/responses/resp_abc")
    assert code == 200 and json.loads(out)["deleted"] is True
    code, _ = request(proxy, "GET", "/v1/responses/resp_abc")
    assert code == 404


def test_responses_stream_error_is_response_failed(proxy, splash):
    """Responses 的流里出错要发 response.failed，Codex 认这个事件。"""
    splash.mode = "die"
    code, out = request(proxy, "POST", "/v1/responses", {"input": "hi", "stream": True})
    assert code == 200
    assert b"event: response.failed" in out and "推理引擎中途断开".encode() in out
    assert json.loads(request(proxy, "GET", "/stats")[1])["total_requests"] == 0


# ---------- 历史轮的思考 ----------

def test_preserve_thinking_on_by_default():
    """Qwen3.6 的模板只给最后一条用户消息之后的助手轮渲染 <think> 段，用户一追问，
    上一段工具循环就换了写法，前缀缓存从循环起点失效。Messages 的顶层字段 splash
    不读，三种协议都经 chat_template_kwargs 传。"""
    cfg = backend.Config()
    for path, body in (("/v1/messages", {"messages": []}),
                       ("/chat/completions", {"messages": []}),
                       ("/v1/responses", {"input": "hi"})):
        b = proxy.prepare_body(body, cfg, path)
        assert b["chat_template_kwargs"]["preserve_thinking"] is True, path


@pytest.mark.parametrize("path,body", [
    ("/chat/completions", {"messages": [], "chat_template_kwargs": {"preserve_thinking": False}}),
    ("/chat/completions", {"messages": [], "preserve_thinking": False}),
    ("/v1/responses", {"input": "hi", "preserve_thinking": False}),
    # Anthropic 的清理策略：只留最近一轮的思考
    ("/v1/messages", {"messages": [], "context_management": {"edits": [
        {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 1}}]}}),
])
def test_client_choice_on_thinking_history_wins(path, body):
    b = proxy.prepare_body(body, backend.Config(), path)
    assert b["chat_template_kwargs"].get("preserve_thinking") in (None, False)
    assert b.get("preserve_thinking") in (None, False)


# ---------- dsh 首轮的固定说明挪到前面 ----------

def _dsh_turn(prompt: str) -> list:
    """dsh 新会话第一轮：用户的话、运行环境说明、技能清单、取样时间各一条用户消息。"""
    return [
        {"role": "user", "content": prompt},
        {"role": "user", "content": "Current runtime context. This snapshot supersedes ...\n\ncwd"},
        {"role": "user", "content": "<system-reminder>\nA skill is a reusable set ...</system-reminder>"},
        {"role": "user", "content": [{"type": "text", "text": "Time sampled while preparing turn 1",
                                      "cache_control": {"type": "ephemeral"}}]},
    ]


def test_dsh_context_moves_before_the_prompt():
    """splash 只在请求分叉处留还原点：用户的话排在固定说明前面，新会话每次都要重算后面
    几千 token。挪到前面后，同一工作区的新会话共用这段前缀；取样时间每轮都变，留在后面。"""
    turn = _dsh_turn("你好")
    want = [turn[1]["content"], turn[2]["content"], "你好", "time"]
    b = proxy.prepare_body({"messages": turn}, backend.Config(), "/v1/messages")
    assert [m["content"] if isinstance(m["content"], str) else "time"
            for m in b["messages"]] == want


def test_dsh_reorder_is_stable_across_turns():
    """会话后面的轮次带着整段历史，按同一规则改：前缀与上一轮改过的一致，会话内缓存照用。"""
    first = proxy.prepare_body({"messages": _dsh_turn("你好")}, backend.Config(),
                               "/v1/messages")["messages"]
    later = _dsh_turn("你好") + [{"role": "assistant", "content": "在"},
                                {"role": "user", "content": "继续"}]
    b = proxy.prepare_body({"messages": later}, backend.Config(), "/v1/messages")
    assert b["messages"][:4] == first and b["messages"][4:] == later[4:]
    again = proxy.prepare_body({"messages": b["messages"]}, backend.Config(), "/v1/messages")
    assert again["messages"] == b["messages"]


def test_dsh_reorder_in_chat_completions_after_system():
    """dsh 命令行走 /chat/completions：system 消息在最前，之后同样处理。"""
    turn = [{"role": "system", "content": "sys"}] + _dsh_turn("你好")
    b = proxy.prepare_body({"messages": turn}, backend.Config(), "/chat/completions")
    assert b["messages"][0] == turn[0] and b["messages"][3]["content"] == "你好"


def test_other_clients_messages_are_untouched():
    """没有 dsh 的运行环境说明就不动：Claude Code 的提醒和话在同一条消息里，也可能
    几条用户消息连着。"""
    cc = [{"role": "user", "content": [{"type": "text", "text": "<system-reminder>x</system-reminder>"},
                                       {"type": "text", "text": "改一下 bug"}]}]
    two = [{"role": "user", "content": "先说这个"},
           {"role": "user", "content": "<system-reminder>y</system-reminder>"}]
    for msgs in (cc, two):
        b = proxy.prepare_body({"messages": json.loads(json.dumps(msgs))}, backend.Config(),
                               "/v1/messages")
        assert b["messages"] == msgs


def test_count_tokens_is_left_alone():
    b = proxy.prepare_body({"model": "x", "messages": []}, backend.Config(),
                           "/v1/messages/count_tokens")
    assert b == {"model": "axis_model", "messages": []}


# ---------- 纯文本模型收到图片 ----------

PNG = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
PDF = {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}


def _messages_with_media() -> list:
    """一段带截图、Read 读图的工具结果与 PDF 的 Claude Code 历史。"""
    return [
        {"role": "user", "content": [{"type": "text", "text": "看这张图"},
                                     {"type": "image", "source": PNG}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read",
                                           "input": {"file_path": "a.png"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "image", "source": PNG}]}]},
        {"role": "user", "content": [{"type": "document", "source": PDF},
                                     {"type": "text", "text": "还有这个"}]},
    ]


def test_text_only_model_gets_placeholders_for_media():
    """splash 对纯文本模型收到的图片回 400，客户端每轮都带着整段历史，一张截图会让
    这个会话之后每轮都失败。历史消息与 tool_result 里的都要换。"""
    msgs = _messages_with_media()
    b = proxy.prepare_body({"messages": msgs}, backend.Config(), "/v1/messages", vision=False)
    m = b["messages"]
    assert m[0]["content"][1] == {"type": "text", "text": proxy.IMAGE_NOTE}
    assert m[2]["content"][0]["content"][0] == {"type": "text", "text": proxy.IMAGE_NOTE}
    assert m[3]["content"][0] == {"type": "text", "text": proxy.DOC_NOTE}
    assert m[0]["content"][0]["text"] == "看这张图" and m[1]["content"][0]["name"] == "Read"

    chat = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0="}}]}]
    b = proxy.prepare_body({"messages": chat}, backend.Config(), "/chat/completions", vision=False)
    assert [p["text"] for p in b["messages"][0]["content"]] == [
        proxy.IMAGE_NOTE, proxy.IMAGE_NOTE, proxy.DOC_NOTE]

    inp = [{"type": "message", "role": "user", "content": [
               {"type": "input_text", "text": "hi"},
               {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}]},
           {"type": "function_call_output", "call_id": "c1", "output": [
               {"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}]}]
    b = proxy.prepare_body({"input": inp}, backend.Config(), "/v1/responses", vision=False)
    assert b["input"][0]["content"][1] == {"type": "input_text", "text": proxy.IMAGE_NOTE}
    assert b["input"][1]["output"][0] == {"type": "input_text", "text": proxy.DOC_NOTE}


def test_vision_model_keeps_media():
    msgs = _messages_with_media()
    b = proxy.prepare_body({"messages": msgs}, backend.Config(), "/v1/messages")
    assert b["messages"] == _messages_with_media()


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_text_only_backend_forwards_placeholders(serve, fake_splash, path):
    b = make_backend(fake_splash.port)
    b.vision = False
    port = serve(b)
    code, _ = request(port, "POST", path, {"messages": _messages_with_media()})
    assert code == 200
    sent = json.dumps(fake_splash.requests[-1][1], ensure_ascii=False)
    assert '"image"' not in sent and '"document"' not in sent and proxy.IMAGE_NOTE in sent


# ---------- 统计与上下文 ----------

def test_stats_reads_engine_state(proxy, splash):
    """内存（GiB）、上下文上限、正在跑的请求、热状态与内存压力都取自 splash 的 /status。"""
    st = json.loads(request(proxy, "GET", "/stats")[1])
    assert (st["mlx_active_gb"], st["mlx_peak_gb"]) == (16.0, 18.0)
    phys = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert st["system_total_gb"] == round(phys / 2**30, 1)        # M3 Max 上是 128.0
    assert st["context_limit"] == 262144
    assert st["active"] == [{"phase": "prefill", "prompt_tokens": 4096,
                             "prompt_processed": 2048, "generated": 0, "age_s": 1.5}]
    assert (st["thermal_state"], st["memory_pressure"]) == ("fair", "warning")
    for k in ("rpm", "tpm_in", "tpm_out", "tpm_total", "window_requests", "window_seconds",
              "cache_hit_rate", "total_requests", "total_in", "total_out", "total_cached",
              "uptime", "model"):
        assert k in st                                          # 原有键都还在

    # 兼容 splash 只在 capabilities.max_context_tokens 返回上下文上限的情况
    splash.status = {"capabilities": {"max_context_tokens": 1048576}}
    st2 = json.loads(request(proxy, "GET", "/stats")[1])
    assert st2["context_limit"] == 1048576


def test_engine_probe_bypasses_proxy(proxy, splash, monkeypatch):
    """系统或环境里设了 HTTP 代理（Clash 之类）时，查本机 splash 不能走代理：代理例外里
    常常只有 localhost 没有 127.0.0.1，/status、/ready 全被送进代理，换模型时永远等不到就绪。"""
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    st = json.loads(request(proxy, "GET", "/stats")[1])
    assert st["context_limit"] == 262144


@pytest.mark.parametrize("ready", [True, False])
def test_stats_without_engine(serve, ready):
    """splash 崩溃或待命时新键为空值，接口照常返回。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]
    code, out = request(serve(make_backend(dead, ready=ready)), "GET", "/stats")
    st = json.loads(out)
    assert code == 200
    assert (st["context_limit"], st["active"], st["thermal_state"],
            st["memory_pressure"]) == (None, [], None, None)
    assert st["recent"] == {"requests": 0, "ttft_p50": None, "decode_tps": None,
                            "prefill_tps": None}
    assert st["cache_hit_rate_total"] == 0.0


def test_stream_timing_is_measured(proxy, splash):
    """首字按首个内容事件到达计时（message_start、保活不算），解码速度只算首字之后。"""
    splash.mode = "paced"
    msg = [{"role": "user", "content": "hi"}]
    request(proxy, "POST", "/v1/messages", {"stream": True, "messages": msg})
    request(proxy, "POST", "/v1/messages", {"messages": msg})
    stream, plain = json.loads(request(proxy, "GET", "/contexts")[1])["contexts"][-2:]
    assert 0.25 <= stream["ttft"] < 1.0
    assert 5 < stream["decode_tps"] <= 5 / 0.15                 # 5 个 token，约 0.2 秒
    assert plain["ttft"] is None and plain["decode_tps"] is None

    st = json.loads(request(proxy, "GET", "/stats")[1])
    assert st["cache_hit_rate_total"] == 90.0                   # 两次都是 100 进、90 命中
    r = st["recent"]
    assert r["requests"] == 2 and r["ttft_p50"] == stream["ttft"]
    assert r["decode_tps"] == stream["decode_tps"]              # 非流式量不到，不参与
    assert r["prefill_tps"] == round(10 / stream["ttft"], 1)    # 未命中的 10 token / 首字耗时


def test_first_content_event_marks_ttft():
    """splash 在排队、预填时就发 message_start、角色块、response.created 与保活，不算首字。"""
    cases = [
        ([{"type": "message_start", "message": {"usage": {}}}, {"type": "ping"}],
         {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ([{"choices": [{"delta": {"role": "assistant", "content": ""}}]},
          {"choices": [{"delta": {}}], "prompt_progress": {"total": 9}}],
         {"choices": [{"delta": {"reasoning_content": "嗯"}}]}),
        ([{"type": "response.created", "response": {}},
          {"type": "response.in_progress", "response": {}}],
         {"type": "response.output_item.added", "item": {"type": "message", "content": []}}),
    ]
    for before, first in cases:
        tap = proxy.Tap()
        for ev in before:
            tap.event(ev)
        assert tap.first == 0.0
        tap.event(first)
        assert tap.first > 0


def test_preview_skips_reminders_and_names_tool_results():
    rem = "<system-reminder>\nCLAUDE.md 的内容\n</system-reminder>\n"
    # Claude Code：提醒与用户的话混在同一条消息里
    assert proxy.preview({"messages": [{"role": "user", "content": [
        {"type": "text", "text": rem}, {"type": "text", "text": rem + "修一下登录"}]}]}) == "修一下登录"
    # 工具循环里的一轮：只有工具结果（外加提醒）
    msgs = [{"role": "user", "content": "看看目录"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                {"type": "tool_use", "id": "t3", "name": "Read", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "a"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "b"},
                {"type": "tool_result", "tool_use_id": "t3", "content": "c"},
                {"type": "text", "text": rem}]}]
    assert proxy.preview({"messages": msgs}) == "工具结果: Bash, Read"
    # dsh（OpenAI）：工具结果是排在末尾的 tool 消息
    msgs = [{"role": "user", "content": "看看目录"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}]
    assert proxy.preview({"messages": msgs}) == "工具结果: ls"
    # Codex（Responses）
    inp = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "跑测试"}]},
           {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{}"},
           {"type": "function_call_output", "call_id": "c1", "output": "ok"}]
    assert proxy.preview({"input": inp}) == "工具结果: shell"
    assert proxy.preview({"input": inp[:1]}) == "跑测试"
    assert proxy.preview({"input": "hi"}) == "hi"


def test_preview_of_dsh_web_turns_is_the_users_words():
    """dsh 网页界面每轮在用户的话后面另加一条取样时间（第一轮还有运行环境说明、技能清单），
    「最近请求」里要显示用户说的话，而不是「Time sampled while preparing ...」。"""
    first = _dsh_turn("帮我写个脚本")
    assert proxy.preview({"messages": first}) == "帮我写个脚本"
    moved = proxy.prepare_body({"messages": _dsh_turn("帮我写个脚本")}, backend.Config(),
                               "/v1/messages")
    assert proxy.preview(moved) == "帮我写个脚本"
    later = first + [{"role": "assistant", "content": "好"},
                     {"role": "user", "content": "再加个参数"},
                     {"role": "user", "content": [{"type": "text",
                                                   "text": "Time sampled while preparing turn 2"}]}]
    assert proxy.preview({"messages": later}) == "再加个参数"


# ---------- 工具段预热 ----------

TOOLS = [{"name": "Read", "description": "Read a file.", "input_schema": {
    "type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}]


def _ask(port: int, **extra) -> tuple[int, bytes]:
    """一个带工具的 Claude Code 式请求：system 里是随项目变的工作目录。"""
    body = {"system": "cwd: /a", "tools": TOOLS,
            "messages": [{"role": "user", "content": "hi"}], **extra}
    return request(port, "POST", "/v1/messages", body)


def _warmups(fake) -> list[dict]:
    return [b for _, b in fake.requests if 1 in (b.get("max_tokens"), b.get("max_output_tokens"))]


def test_first_use_of_tools_is_warmed_up_once(proxy, fake_splash):
    """工具段第一次出现时另发一个极短请求：同样的工具与模板参数、不带 system、只问 "."、
    生成 1 个 token、非流式，比真实请求先到。之后同一组工具（换了项目也一样）不再预热。"""
    assert _ask(proxy)[0] == 200
    (wpath, warm), (rpath, real) = fake_splash.requests
    assert wpath == rpath == "/v1/messages"
    assert warm == {"model": "axis_model", "tools": TOOLS, "stream": False,
                    "chat_template_kwargs": real["chat_template_kwargs"],
                    "messages": [{"role": "user", "content": "."}], "max_tokens": 1}
    assert real["system"] == "cwd: /a" and real["max_tokens"] == backend.Config().max_tokens

    assert _ask(proxy, system="cwd: /b")[0] == 200
    assert len(fake_splash.requests) == 3 and len(_warmups(fake_splash)) == 1


def test_warmup_again_for_new_tools_template_args_or_model(serve, fake_splash):
    b = make_backend(fake_splash.port)
    port = serve(b)
    _ask(port)
    _ask(port, tools=TOOLS + [dict(TOOLS[0], name="Write")])           # 换了一组工具
    _ask(port, chat_template_kwargs={"enable_thinking": True})          # 模板参数变了
    b.generation = 1                                                    # 换了模型
    _ask(port)
    assert len(_warmups(fake_splash)) == 4 and len(fake_splash.requests) == 8


@pytest.mark.parametrize("path,upath", [("/chat/completions", "/v1/chat/completions"),
                                        ("/v1/responses", "/v1/responses")])
def test_warmup_body_per_protocol(proxy, splash, path, upath):
    tools = [{"type": "function", "function": {"name": "ls", "parameters": {"type": "object"}}}]
    body = {"tools": tools, "cache_salt": "s1"}     # 不同 salt 互不共享缓存，预热得带上
    if path == "/v1/responses":
        body.update(input="hi", instructions="cwd: /a")
    else:
        body["messages"] = [{"role": "system", "content": "cwd: /a"},
                            {"role": "user", "content": "hi"}]
    assert request(proxy, "POST", path, body)[0] == 200
    (wpath, warm), (rpath, _) = splash.requests
    assert wpath == rpath == upath and warm["cache_salt"] == "s1" and warm["tools"] == tools
    if path == "/v1/responses":
        assert (warm["input"], warm["max_output_tokens"], warm["store"]) == (".", 1, False)
        assert "instructions" not in warm
    else:
        assert warm["messages"] == [{"role": "user", "content": "."}] and warm["max_tokens"] == 1


def test_no_warmup_without_tools_or_for_count_tokens(proxy, fake_splash):
    msg = [{"role": "user", "content": "hi"}]
    request(proxy, "POST", "/v1/messages", {"messages": msg})
    request(proxy, "POST", "/v1/messages/count_tokens", {"tools": TOOLS, "messages": msg})
    assert len(fake_splash.requests) == 2 and not _warmups(fake_splash)


def test_failed_warmup_does_not_block_request_and_is_retried(proxy, splash):
    import proxy as module          # 参数 proxy 是夹具给的端口
    splash.mode = "warmfail"
    assert _ask(proxy)[0] == 200
    for _ in range(100):            # 预热在后台线程里，等它把失败记下（撤销登记）
        if not module._warmed:
            break
        time.sleep(0.02)
    splash.mode = "ok"
    assert _ask(proxy)[0] == 200
    assert len(_warmups(splash)) == 2 and len(splash.requests) == 4


def test_real_request_does_not_wait_for_warmup(proxy, splash):
    """预热与真实请求同时进 splash，由 splash 在两者的分叉处安排状态：先等预热做完，
    预热自己的复用点约四分之一的概率落在工具段末尾之后，真实请求反而更慢。"""
    splash.mode = "warmhold"
    t = time.time()
    assert _ask(proxy)[0] == 200
    assert time.time() - t < 2                      # 预热还卡着，真实请求已经答完
    assert not splash.hold.is_set()
    assert [b["max_tokens"] for _, b in splash.requests] == [1, backend.Config().max_tokens]
    splash.hold.set()


def test_warmup_prefill_counts_toward_prefill_speed(proxy, splash):
    """首字耗时里含着预热的预填，预热算的 token 不计入的话，预填速度被拉低。"""
    splash.mode = "paced"
    assert _ask(proxy, stream=True)[0] == 200
    c = json.loads(request(proxy, "GET", "/contexts")[1])["contexts"][-1]
    assert (c["input_tokens"], c["cached_tokens"]) == (100, 90)        # 只记真实请求
    r = json.loads(request(proxy, "GET", "/stats")[1])["recent"]
    assert r["prefill_tps"] == round((10 + 10) / c["ttft"], 1)        # 预热与真实请求各未命中 10


# ---------- 模型目录扫描卡住 ----------

def test_stuck_model_scan_does_not_pile_up(proxy, monkeypatch):
    """模型目录在桌面时，macOS 的授权没决定前读目录会一直卡着。同一时间只扫一份：后来的
    请求等一会儿就回 503，而不是每次轮询都多卡住一个线程、占一个连接，直到文件描述符用光。"""
    import server
    gate = threading.Event()
    monkeypatch.setattr(server, "MODEL_SCAN_WAIT", 0.3)
    monkeypatch.setattr(backend, "discover_models", lambda roots: (gate.wait(10), [])[1])
    first: list = []
    t = threading.Thread(target=lambda: first.append(request(proxy, "GET", "/models/available")))
    t.start()
    time.sleep(0.2)
    started = time.time()
    code, out = request(proxy, "GET", "/models/available")
    assert code == 503 and "还没完成" in json.loads(out)["error"] and time.time() - started < 3
    gate.set()
    t.join(5)
    assert first[0][0] == 200 and json.loads(first[0][1])["models"] == []
    assert request(proxy, "GET", "/models/available")[0] == 200       # 扫完就能再扫
