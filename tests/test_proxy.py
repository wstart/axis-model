"""转发层第二轮的行为测试：访问限制、网页聊天、Responses、思考保留、纯文本模型的
图片、统计与上下文、工具段预热。后端是 conftest 里的假 splash。"""

from __future__ import annotations

import http.client
import json
import socket

import pytest

from conftest import request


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
