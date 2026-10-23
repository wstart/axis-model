"""转发层第二轮的行为测试：访问限制、网页聊天、Responses、思考保留、纯文本模型的
图片、统计与上下文、工具段预热。后端是 conftest 里的假 splash。"""

from __future__ import annotations

import http.client
import json
import socket

import pytest

from conftest import make_backend, request

# 假 splash 额外应答的 GET：网页聊天页及其引用的资源
PAGES = {
    "/": ("text/html; charset=utf-8", b"<!doctype html><title>Splash</title>"),
    "/favicon.ico": ("image/svg+xml", b"<svg/>"),
    "/chat-assets/markdown-it-15.0.2.min.js": ("text/javascript; charset=utf-8", b"var md;"),
    "/chat-assets/github-11.12.0.min.css": ("text/css; charset=utf-8", b".hljs{}"),
}


@pytest.fixture
def splash(fake_splash):
    """conftest 的假 splash 再加上 GET 路由。各测试里与 proxy 夹具用的是同一个实例。"""
    fake = fake_splash
    fake.gets = []
    base = fake.srv.RequestHandlerClass

    class H(base):
        def do_GET(self):
            fake.gets.append(self.path)
            ctype, data = PAGES.get(self.path, ("application/json", b'{"error": "not found"}'))
            self.send_response(200 if self.path in PAGES else 404)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    fake.srv.RequestHandlerClass = H
    return fake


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
    """网页聊天并入本服务后与接口同源，它发的 POST 带的是本服务自己的 Origin。"""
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


# ---------- 网页聊天并入 ----------

def test_chat_page_and_assets_pass_through(proxy, splash):
    """页面、图标与静态资源原样取自 splash，Content-Type 照搬，浏览器才认得 css/js。"""
    for path, (ctype, data) in PAGES.items():
        c = http.client.HTTPConnection("127.0.0.1", proxy, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        assert (r.status, r.getheader("Content-Type"), r.read()) == (200, ctype, data)
        c.close()


@pytest.mark.parametrize("path", ["/chat-assets/../status", "/chat-assets/%2e%2e%2fstatus",
                                  "/chat-assets/", "/index.html"])
def test_only_chat_page_paths_pass_through(proxy, splash, path):
    """splash 会把 ../ 与 %2e%2e 规范化，透传任意路径就等于把它的其他接口也暴露出去。"""
    code, _ = request(proxy, "GET", path)
    assert code == 404 and not splash.gets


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
    """网页聊天读 /v1/models 的 input_modalities 决定给不给上传图片。"""
    b = make_backend(fake_splash.port)
    port = serve(b)
    first = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]
    assert first["id"] == "axis_model" and "image" in first["input_modalities"]
    b.vision = False
    first = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]
    assert first["input_modalities"] == ["text"] and first["vision"] is False


def test_chat_page_when_engine_is_down(serve):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = s.getsockname()[1]
    port = serve(make_backend(dead))
    code, out = request(port, "GET", "/")
    assert code == 503 and "推理引擎不可用" in json.loads(out)["error"]["message"]
