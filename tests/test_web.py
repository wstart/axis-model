"""网页界面（dsh）：子进程的启动、登录网址与看门狗，以及 :1234 上模型接口以外请求的转发。

dsh 由一个假的顶替：runtime 里的 node 指向当前 Python，bin.js 是一段 Python 脚本，
按 dsh web 的样子打印登录网址、要求令牌换 Cookie，并把收到的请求原样回显。
真 dsh 的端到端验收见 README 的「网页界面」一节。
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import dsh_backend
import server
from conftest import make_backend, request

FAKE_DSH = r'''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args, home = sys.argv[1:], os.environ["DSH_HOME"]
with open(os.path.join(home, "calls.jsonl"), "a") as f:
    f.write(json.dumps({"argv": args, "key": os.environ.get("AXIS_API_KEY"),
                        "model_url": os.environ.get("AXIS_MODEL_URL"),
                        "telemetry": os.environ.get("DSH_TELEMETRY_DISABLED")}) + "\n")
if "--from-default-profile" in args:
    prof = os.path.join(home, "profiles", args[args.index("--profile") + 1])
    os.makedirs(prof, exist_ok=True)
    open(os.path.join(prof, "package.json"), "w").write("{}")
    open(os.path.join(prof, "cordis.patch.yml"), "w").write("[]\n")
    sys.exit(0)
mode_file = os.path.join(home, "mode")
mode = open(mode_file).read().strip() if os.path.exists(mode_file) else "ok"
print("Loading profile...", flush=True)
if mode == "crash":
    print("error: boom", flush=True)
    sys.exit(3)
if mode == "silent":
    time.sleep(600)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, data, ctype="application/json", extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _echo(self, body=b""):
        self._send(200, json.dumps({
            "method": self.command, "path": self.path, "host": self.headers.get("Host"),
            "cookie": self.headers.get("Cookie"), "ctype": self.headers.get("Content-Type"),
            "enc": self.headers.get("Accept-Encoding"), "body": body.decode()}).encode())

    def do_GET(self):
        while os.path.exists(os.path.join(home, "stall")):
            time.sleep(0.05)
        if self.headers.get("Upgrade", "").lower() == "websocket":
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.end_headers()
            while True:                     # 握手之后回显收到的字节
                data = self.connection.recv(65536)
                if not data:
                    break
                self.connection.sendall(data)
            self.close_connection = True
        elif self.path == "/?token=tok":
            self._send(303, b"", "text/plain", [("Location", "./"), ("Set-Cookie", "a=1; HttpOnly"),
                                                ("Set-Cookie", "b=2; HttpOnly")])
        elif "a=1" not in (self.headers.get("Cookie") or ""):
            self._send(401, b"dsh web authentication required", "text/plain")
        elif self.path == "/":
            enc = self.headers.get("Accept-Encoding") or "none"
            self._send(200, ("<!doctype html><title>DeepSeek Harness</title><p>" + enc).encode(),
                       "text/html")
        elif self.path == "/hang":
            time.sleep(30)                  # 收了请求一直不回（像卡在 macOS 授权上那样）
        elif self.path in ("/stream", "/slowstream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for part in (b"one ", b"two ", b"three"):
                self.wfile.write(b"%X\r\n%s\r\n" % (len(part), part))
                self.wfile.flush()
                time.sleep(0.05 if self.path == "/stream" else 1)
            self.wfile.write(b"0\r\n\r\n")
        else:
            self._echo()

    def do_POST(self):
        self._echo(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

    do_DELETE = do_HEAD = do_GET


port = int(args[args.index("--port") + 1])
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
print("dsh web: " + args[args.index("--public-url") + 1] + "?token=tok", flush=True)
srv.serve_forever()
'''


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_runtime(root: Path) -> Path:
    """装着假 dsh 的 runtime 目录（布局与 install-dsh.sh 装的一致）。"""
    node = root / "node" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.symlink_to(sys.executable)
    script = root / "pkg" / "lib" / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"
    script.parent.mkdir(parents=True)
    script.write_text(FAKE_DSH)
    return root


def calls(d: dsh_backend.Dsh) -> list[dict]:
    f = d.home / "calls.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []


def wait_state(d: dsh_backend.Dsh, want: str, timeout: float = 15) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline and d.state != want:
        time.sleep(0.05)
    assert d.state == want, (d.state, d.error)


@pytest.fixture
def make_dsh(tmp_path):
    """make_dsh(public_port, mode=...) 建一个接假 dsh 的 Dsh（尚未启动），测试结束时停掉。"""
    made = []

    def make(public_port: int, mode: str = "ok", sessions: bool = True) -> dsh_backend.Dsh:
        root = tmp_path / f"rt{len(made)}"
        d = dsh_backend.Dsh(make_runtime(root), free_port(), public_port,
                            tmp_path / "axis_log" / "dsh-sessions" if sessions else None,
                            tmp_path / f"login-{len(made)}.url")
        d.home.mkdir(parents=True)
        (d.home / "mode").write_text(mode)
        made.append(d)
        return d

    yield make
    for d in made:
        d.stop()


@pytest.fixture
def web(serve, fake_splash, make_dsh, monkeypatch):
    """接着假 dsh 的服务，返回 (对外端口, Dsh)；dsh 已就绪。"""
    port = serve(make_backend(fake_splash.port))
    d = make_dsh(port)
    d.start()
    wait_state(d, "running")
    monkeypatch.setattr(server, "WEB", d)
    return port, d


def call(port: int, method: str, path: str, body: bytes | None = None,
         headers: dict | None = None) -> tuple[int, http.client.HTTPResponse, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    out = r.read()
    c.close()
    return r.status, r, out


# ---------- 子进程 ----------

def test_start_builds_profile_and_writes_login_file(make_dsh, capsys):
    """首次启动用 dsh 的 web 模板建 profile；模型配置在锁定补丁里，排在最后一层，地址经
    AXIS_MODEL_URL 指向本服务。就绪后登录网址只进仅本用户可读的文件，不进日志。"""
    d = make_dsh(4321)
    d.start()
    wait_state(d, "running")
    assert d.login_file.read_text().strip() == "http://127.0.0.1:4321/?token=tok"
    assert stat.S_IMODE(d.login_file.stat().st_mode) == 0o600
    overlay = (d.home / dsh_backend.OVERLAY).read_text()
    assert json.dumps(str(d.sessions)) in overlay and d.sessions.is_dir()
    build, run = calls(d)
    assert "--from-default-profile" in build["argv"]
    argv = run["argv"]
    patches = [argv[i + 1] for i, a in enumerate(argv) if a == "--patch"]
    assert patches == [str(d.home / dsh_backend.OVERLAY),
                       str(d.home / dsh_backend.BUNDLE_COPY / "lock.patch.yml")]
    assert argv[argv.index("--port") + 1] == str(d.port) and "--no-open" in argv
    assert argv[argv.index("--public-url") + 1] == "http://127.0.0.1:4321/"
    assert "127.0.0.1:4321" in argv and "localhost:4321" in argv
    assert (run["key"], run["model_url"], run["telemetry"]) == (
        "local", "http://127.0.0.1:4321", "1")
    out = capsys.readouterr().out
    assert "token=tok" not in out and "网页界面就绪" in out


def test_existing_profile_is_left_alone(make_dsh):
    """网页上的设置存在 profile 的 cordis.patch.yml 里，重启时不覆盖。"""
    d = make_dsh(4321, sessions=False)
    prof = d.home / "profiles" / "axis"
    prof.mkdir(parents=True)
    (prof / "package.json").write_text("{}")
    (prof / "cordis.patch.yml").write_text("# user edit\n")
    d.start()
    wait_state(d, "running")
    assert (prof / "cordis.patch.yml").read_text() == "# user edit\n"
    (run,) = calls(d)
    assert "--from-default-profile" not in run["argv"]
    assert [a for a in run["argv"] if a.endswith(".yml")] == [
        str(d.home / dsh_backend.BUNDLE_COPY / "lock.patch.yml")]


def test_bundle_is_linked_into_profile(make_dsh):
    """Axis 组合包每次启动都核对：已有 profile 补上链接、link: 依赖与组合包列表，用户自己
    装的插件原样保留，不重复添加；旧版指向仓库的链接改指 DSH_HOME 下的副本。"""
    d = make_dsh(4321, sessions=False)
    prof = d.home / "profiles" / "axis"
    (prof / "node_modules" / "@axis-model").mkdir(parents=True)
    link = prof / "node_modules" / dsh_backend.BUNDLE_NAME
    link.symlink_to("/old/checkout/mlx_server/dsh-axis")
    (prof / "package.json").write_text(json.dumps({
        "name": "dsh-profile-axis", "dependencies": {"user-plugin": "^1.0.0"},
        "dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app",
                                        "user-plugin"]}}}))
    for _ in range(2):
        d.start()
        wait_state(d, "running")
        d.stop()
        copy = d.home / dsh_backend.BUNDLE_COPY
        assert os.readlink(link) == str(copy)
        manifest = json.loads((prof / "package.json").read_text())
        assert manifest["dependencies"] == {"user-plugin": "^1.0.0",
                                            dsh_backend.BUNDLE_NAME: f"link:{copy}"}
        assert manifest["dsh"]["profile"]["bundles"] == [
            "@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app", "user-plugin",
            dsh_backend.BUNDLE_NAME]


def test_bundle_copy_follows_the_repo(make_dsh):
    """dsh 读的是 DSH_HOME 下的副本（仓库在桌面时，运行时读桌面会卡在 macOS 授权上）：
    副本过期（改过、多出旧文件）时整份换成仓库里的。"""
    d = make_dsh(4321, sessions=False)
    copy = d.home / dsh_backend.BUNDLE_COPY
    (copy / "lib").mkdir(parents=True)
    (copy / "lib" / "client.js").write_text("old")
    (copy / "stale.txt").write_text("old")
    d.start()
    wait_state(d, "running")
    assert dsh_backend._same_tree(dsh_backend.BUNDLE, copy)
    assert not (copy / "stale.txt").exists()


def test_new_profile_gets_bundle(make_dsh):
    """新建的 profile（dsh 模板写出的 package.json）同样链上组合包。"""
    d = make_dsh(4321, sessions=False)
    d.start()
    wait_state(d, "running")
    prof = d.home / "profiles" / "axis"
    assert (prof / "node_modules" / dsh_backend.BUNDLE_NAME).resolve() == (
        d.home / dsh_backend.BUNDLE_COPY).resolve()
    assert json.loads((prof / "package.json").read_text())["dsh"]["profile"]["bundles"] == [
        dsh_backend.BUNDLE_NAME]


def test_profile_copies_of_dsh_packages_are_removed(make_dsh, capsys):
    """profile 里另装了一份 dsh 安装自带的包（插件页或智能体用 pnpm 装 MCP 客户端时会把 cordis、
    dsh-tools、dsh-scope 等一起带进来）：dsh 先加载 profile 里的那份，同一模块两份实例，从第二个
    会话起新建就报 tool "subagent" is already registered。启动前把这些副本连同依赖声明删掉；
    安装里没有的包（插件市场装的插件、它们的依赖）和 Axis 组合包都不动。"""
    d = make_dsh(4321, sessions=False)
    provided = d.script.parent.parent / "node_modules" / "@deepseek-ai"
    for name in ("dsh-tools", "dsh-scope", "cosmokit"):
        (provided / name).mkdir(parents=True)
        (provided / name / "package.json").write_text("{}")
    prof = d.home / "profiles" / "axis"
    modules = prof / "node_modules"
    for name in ("@deepseek-ai/dsh-tools", "@deepseek-ai/dsh-scope", "@deepseek-ai/cosmokit",
                 "@deepseek-ai/dsh-market-plugin", "user-plugin", "zod"):
        (modules / name).mkdir(parents=True)
        (modules / name / "package.json").write_text("{}")
    (prof / "package.json").write_text(json.dumps({
        "name": "dsh-profile-axis",
        "dependencies": {"@deepseek-ai/dsh-tools": "0.2.1-rc.5", "@deepseek-ai/dsh-scope": "0.2.1-rc.5",
                         "@deepseek-ai/dsh-market-plugin": "^1.0.0", "user-plugin": "^1.0.0"},
        "dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app"]}}}))
    d.start()
    wait_state(d, "running")
    assert json.loads((prof / "package.json").read_text())["dependencies"] == {
        "@deepseek-ai/dsh-market-plugin": "^1.0.0", "user-plugin": "^1.0.0",
        dsh_backend.BUNDLE_NAME: f"link:{d.home / dsh_backend.BUNDLE_COPY}"}
    for name in ("dsh-tools", "dsh-scope", "cosmokit"):
        assert not (modules / "@deepseek-ai" / name).exists(), name
    for name in ("@deepseek-ai/dsh-market-plugin", "user-plugin", "zod"):
        assert (modules / name / "package.json").exists(), name
    assert (modules / dsh_backend.BUNDLE_NAME).is_symlink()
    out = capsys.readouterr().out
    assert "@deepseek-ai/dsh-tools" in out and "@deepseek-ai/cosmokit" in out


def test_stop_kills_process_and_removes_login_file(make_dsh):
    d = make_dsh(4321)
    d.start()
    wait_state(d, "running")
    p = d.proc
    d.stop()
    assert p.poll() is not None and not d.login_file.exists() and d.state == "stopped"


def test_missing_install_is_reported(tmp_path):
    d = dsh_backend.Dsh(tmp_path / "nothing", free_port(), 4321, None, tmp_path / "login.url")
    d.start()
    assert (d.state, d.error) == ("missing", dsh_backend.INSTALL_HINT)


def test_crash_is_restarted_then_given_up(make_dsh):
    """起不来就重启，RESTART_WINDOW 内第 RESTART_LIMIT 次仍失败就停，原因带上 dsh 的报错。"""
    d = make_dsh(4321, mode="crash")
    d.start()
    for _ in range(dsh_backend.RESTART_LIMIT):
        d.proc.wait(10)
        time.sleep(0.2)                 # 等输出读完
        d.check()
    assert d.state == "failed" and "已停止自动重启" in d.error and "boom" in d.error
    assert len(calls(d)) == 1 + dsh_backend.RESTART_LIMIT     # 建 profile + 每次启动
    d.check()
    assert len(calls(d)) == 1 + dsh_backend.RESTART_LIMIT     # 放弃后不再重启


def test_start_timeout_restarts(make_dsh, monkeypatch):
    monkeypatch.setattr(dsh_backend, "START_TIMEOUT", 0.5)
    d = make_dsh(4321, mode="silent")
    d.start()
    first = d.proc
    time.sleep(0.6)
    d.check()
    assert first.poll() is not None and d.proc is not first and d.state == "starting"


def test_stuck_dsh_is_reported_and_recovers(make_dsh, serve, fake_splash, monkeypatch):
    """进程还在却不响应（比如卡在 macOS 的授权上）：连续几次探测没响应就报「无响应」，
    网页请求立刻回说明页，不用每个都等上限；恢复响应后自动回到 running。"""
    monkeypatch.setattr(dsh_backend, "PROBE_TIMEOUT", 0.3)
    port = serve(make_backend(fake_splash.port))
    d = make_dsh(port)
    monkeypatch.setattr(server, "WEB", d)
    d.start()
    wait_state(d, "running")
    d.check()
    assert d.state == "running"
    (d.home / "stall").write_text("")
    for _ in range(dsh_backend.STUCK_AFTER):
        d.check()
    assert d.state == "stuck" and "没有响应" in d.error
    assert json.loads(request(port, "GET", "/health")[1])["web"]["status"] == "stuck"
    t = time.time()
    code, _, out = call(port, "GET", "/", headers={"Cookie": "a=1", "Accept": "text/html"})
    assert code == 503 and "没有响应" in out.decode() and time.time() - t < 1
    (d.home / "stall").unlink()
    d.check()
    assert (d.state, d.error) == ("running", "")
    assert len(calls(d)) == 2                       # 建 profile + 启动，没有重启


# ---------- 转发 ----------

def test_login_and_pages_go_to_dsh(web):
    """Host 原样转过去（dsh 按它校验来源、给 Cookie 记归属），多个 Set-Cookie 都留着。"""
    port, _ = web
    code, r, _ = call(port, "GET", "/?token=tok")
    assert code == 303 and r.getheader("Location") == "./"
    assert [v for k, v in r.getheaders() if k.lower() == "set-cookie"] == [
        "a=1; HttpOnly", "b=2; HttpOnly"]
    code, _, out = call(port, "GET", "/assets/x.js?v=1", headers={"Cookie": "a=1; b=2"})
    echo = json.loads(out)
    assert code == 200 and echo["path"] == "/assets/x.js?v=1"
    assert echo["host"] == f"127.0.0.1:{port}" and echo["cookie"] == "a=1; b=2"


def test_model_api_stays_here(web):
    """模型与管理接口仍由本服务应答；/v1/ 下没有的路径回接口格式的 404，不交给网页界面。"""
    port, d = web
    code, out = request(port, "GET", "/v1/nothing")
    assert code == 404 and "未知路径" in json.loads(out)["error"]
    for path in ("/v1/models", "/api/v0/models", "/stats", "/config", "/contexts"):
        assert request(port, "GET", path)[0] == 200, path
    health = json.loads(request(port, "GET", "/health")[1])
    assert health["web"] == {"status": "running", "error": "", "url": f"http://127.0.0.1:{port}/"}
    assert len(calls(d)) == 2                                   # 建 profile + 启动，没有别的


def test_post_to_dsh_is_not_held_to_json_rule(web):
    """转给网页界面的 POST 不要求 application/json（上传不是 JSON），请求体原样转过去。"""
    port, _ = web
    code, _, out = call(port, "POST", "/api/files/upload", b"raw-bytes",
                        {"Cookie": "a=1", "Content-Type": "application/octet-stream"})
    echo = json.loads(out)
    assert code == 200 and (echo["body"], echo["ctype"]) == ("raw-bytes", "application/octet-stream")


@pytest.mark.parametrize("headers", [{"Origin": "http://evil.example"}, {"Host": "evil.example"}])
def test_foreign_pages_cannot_reach_dsh(web, headers):
    """别的网页、DNS 重绑定照样挡在本服务这里：dsh 能在这台机器上执行命令。"""
    port, _ = web
    code, _, _ = call(port, "POST", "/api/agent/run", b"{}",
                      {"Cookie": "a=1", "Content-Type": "text/plain", **headers})
    assert code == 403


def test_streamed_response_passes_through(web):
    port, _ = web
    code, _, out = call(port, "GET", "/stream", headers={"Cookie": "a=1"})
    assert code == 200 and out == b"one two three"


def test_page_title_is_axis(web):
    """首页标题换成 Axis Model；为此页面请求不让 dsh 压缩，别的请求照常带 Accept-Encoding。"""
    port, _ = web
    code, r, out = call(port, "GET", "/", headers={"Cookie": "a=1", "Accept": "text/html",
                                                    "Accept-Encoding": "gzip, br"})
    assert code == 200 and out == b"<!doctype html><title>Axis Model</title><p>none"
    assert int(r.getheader("Content-Length")) == len(out)
    code, _, out = call(port, "GET", "/assets/x.js", headers={"Cookie": "a=1",
                                                               "Accept-Encoding": "gzip"})
    assert code == 200 and json.loads(out)["enc"] == "gzip"


def test_brand_files_are_axis(serve, fake_splash):
    """标签图标与 manifest 由本服务给 Axis 的，网页界面没起来时也一样。"""
    port = serve(make_backend(fake_splash.port))
    for path, (_, ctype) in server.BRAND_FILES.items():
        code, r, out = call(port, "GET", path)
        assert code == 200 and r.getheader("Content-Type") == ctype, path
        assert out == (dsh_backend.BUNDLE / "public" / path[1:]).read_bytes()
    assert json.loads(call(port, "GET", "/manifest.webmanifest")[2])["name"] == "Axis Model"


def test_stuck_dsh_gets_a_page_instead_of_spinning_forever(web, monkeypatch):
    """dsh 收了请求不回时，等响应头有上限：浏览器拿到说明页，转发线程不一直挂着。"""
    port, _ = web
    monkeypatch.setattr(server, "WEB_HEADER_TIMEOUT", 0.5)
    t = time.time()
    code, _, out = call(port, "GET", "/hang", headers={"Cookie": "a=1", "Accept": "text/html"})
    assert code == 503 and "没有响应" in out.decode() and time.time() - t < 5


def test_slow_stream_is_not_cut_by_the_header_timeout(web, monkeypatch):
    """上限只管等响应头：响应开始以后（dsh 的事件流），两段之间隔多久都照样转。"""
    port, _ = web
    monkeypatch.setattr(server, "WEB_HEADER_TIMEOUT", 0.5)
    code, _, out = call(port, "GET", "/slowstream", headers={"Cookie": "a=1"})
    assert code == 200 and out == b"one two three"


def test_head_and_delete_go_to_dsh(web):
    port, _ = web
    code, r, out = call(port, "HEAD", "/assets/x.js", headers={"Cookie": "a=1"})
    assert code == 200 and out == b"" and int(r.getheader("Content-Length")) > 0
    code, _, out = call(port, "DELETE", "/api/thing", headers={"Cookie": "a=1"})
    assert code == 200 and json.loads(out)["method"] == "DELETE"


def test_websocket_is_tunneled(web):
    """握手原样转过去，101 之后两头直接对接字节。"""
    port, _ = web
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(f"GET /api/remote.mux HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                  f"Origin: http://127.0.0.1:{port}\r\nCookie: a=1\r\nUpgrade: websocket\r\n"
                  "Connection: Upgrade\r\nSec-WebSocket-Key: x\r\n"
                  "Sec-WebSocket-Version: 13\r\n\r\n".encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += s.recv(4096)
        assert head.startswith(b"HTTP/1.1 101")
        s.sendall(b"\x81\x05hello")
        assert s.recv(4096) == b"\x81\x05hello"


def test_browser_without_cookie_gets_login_hint(web):
    """dsh 的 401 让人「重新打开 dsh web 打印的网址」，用户看不到那个网址：浏览器换成
    说明页，指向菜单栏的「网页」按钮。不是浏览器的请求照原样。"""
    port, _ = web
    code, r, out = call(port, "GET", "/", headers={"Accept": "text/html,*/*"})
    assert code == 401 and "text/html" in r.getheader("Content-Type")
    assert "菜单栏" in out.decode() and "token" not in out.decode()
    code, _, out = call(port, "GET", "/api/x")
    assert code == 401 and out == b"dsh web authentication required"


def test_pages_when_dsh_is_not_running(serve, fake_splash, make_dsh, monkeypatch):
    port = serve(make_backend(fake_splash.port))
    code, _, out = call(port, "GET", "/", headers={"Accept": "text/html"})
    assert code == 503 and "install.sh" in out.decode()            # 没启用
    d = make_dsh(port, mode="silent")
    monkeypatch.setattr(server, "WEB", d)
    d.start()
    code, _, out = call(port, "GET", "/", headers={"Accept": "text/html"})
    assert code == 503 and "正在启动" in out.decode()
    code, _, out = call(port, "GET", "/api/x")
    assert code == 503 and "网页界面没有在运行" in json.loads(out)["error"]["message"]


# ---------- 真 dsh ----------

REAL_RUNTIME = Path.home() / "Library" / "Application Support" / "AxisModel" / "dsh"
# 模拟在网页上加了一个外部 API，又把 DeepSeek 官方 API 打开：这些都存在 profile 里
OUTSIDE = """\
- id: llm-pi-ai
  config:
    providers:
      outside:
        displayName: 外部
        api: openai-completions
        baseURL: https://api.example.com/v1
        apiKeyEnv: OUTSIDE_KEY
        models:
          - id: gpt-x
            name: 外部模型
            contextWindow: 8000
            maxTokens: 1000
            input: [text]
- id: llm-deepseek
  disabled: false
"""


@pytest.mark.skipif(not (REAL_RUNTIME / "pkg").is_dir(), reason="没装 dsh（./install.sh 会装）")
def test_lock_holds_with_real_dsh(tmp_path):
    """用装好的真 dsh 合成配置（只打印，不起服务，home 在临时目录）：锁定补丁每一行都命中、
    都关掉；profile 里加的外部 API、重新打开的官方 API 都盖不过它；官方品牌换成 Axis 的。"""
    d = dsh_backend.Dsh(REAL_RUNTIME, free_port(), 4321, None, tmp_path / "login.url")
    d.home = tmp_path / "home"
    cmd = d._prepare()
    (d.home / "profiles" / "axis" / "cordis.patch.yml").write_text(OUTSIDE)
    r = subprocess.run(cmd[:cmd.index("--no-open")] + ["--dump-config"], env=d._env(),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "not found" not in r.stderr, r.stderr          # 补丁里的 id 在 dsh 里都存在
    rows = {b.split("\n", 1)[0]: b for b in re.split(r"(?m)^- id: ", r.stdout)[1:]}
    locked = re.findall(r"(?m)^- id: (\S+)\n  disabled: true", dsh_backend.LOCK.read_text())
    assert len(locked) == 19
    for rid in [*locked, "ui-brand-official"]:
        assert "\n  disabled: true" in rows[rid], rid
    assert "outside" not in rows["llm-pi-ai"] and "process.env.AXIS_MODEL_URL" in rows["llm-pi-ai"]
    assert "provider: axis" in rows["agent-default-model"]
    assert "'@axis-model/dsh-axis'" in rows["ui-brand-axis"]
    # MCP 服务器管理：网页「设置 → MCP 服务器」读写这一条
    assert "'@axis-model/dsh-axis/mcp'" in rows["axis-mcp"]
    # 系统提示词不再自称 DeepSeek Harness（Axis 的身份由组合包的宿主半边加）
    assert "includeHarnessIdentity: false" in rows["system-prompt"]


@pytest.mark.skipif(not (REAL_RUNTIME / "pkg").is_dir(), reason="没装 dsh（./install.sh 会装）")
def test_bundle_peers_match_installed_dsh():
    """组合包的宿主半边 import dsh 安装里的包：dsh 只给 profile 里的包解析它声明过的 peer，
    版本要求还要满足，否则整个组合包（品牌、MCP 页面）都不加载。要求照抄 dsh 自己对这些包的
    （dsh 没有锁版本，写死某个小版本的话，别的机器晚些装可能装到更新的）；升级 dsh 时一起改。"""
    peers = json.loads((dsh_backend.BUNDLE / "package.json").read_text())["peerDependencies"]
    dsh = REAL_RUNTIME / "pkg" / "lib" / "node_modules" / "@deepseek-ai" / "dsh"
    deps = json.loads((dsh / "package.json").read_text())["dependencies"]
    assert peers == {name: deps[name] for name in peers}


# 最小的 MCP stdio 服务器：一行一个 JSON-RPC 消息，只有一个 echo 工具
ECHO_MCP = r'''
import { createInterface } from "node:readline";
const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\n");
createInterface({ input: process.stdin }).on("line", (line) => {
  const m = JSON.parse(line);
  if (m.method === "initialize") {
    send({ jsonrpc: "2.0", id: m.id, result: { protocolVersion: m.params.protocolVersion,
      capabilities: { tools: {} }, serverInfo: { name: "echo", version: "1.0.0" } } });
  } else if (m.method === "tools/list") {
    send({ jsonrpc: "2.0", id: m.id, result: { tools: [{ name: "echo", description: "Echo the text back.",
      inputSchema: { type: "object", properties: { text: { type: "string" } } } }] } });
  } else if (m.id !== undefined) {
    send({ jsonrpc: "2.0", id: m.id, result: {} });
  }
});
'''


class McpHttp(BaseHTTPRequestHandler):
    """最小的 MCP streamable-http 服务器：POST 一问一答回 JSON，只有一个 ping 工具。
    收到的 Authorization 头记在 seen 里。"""
    protocol_version = "HTTP/1.1"
    seen: list[str] = []

    def log_message(self, *a):
        pass

    def _reply(self, code: int, data: bytes = b""):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):                   # 不提供服务器推送的 SSE 流
        self._reply(405)

    def do_POST(self):
        m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append(self.headers.get("Authorization", ""))
        if "id" not in m:
            self._reply(202)
            return
        result = {}
        if m["method"] == "initialize":
            result = {"protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}},
                      "serverInfo": {"name": "web", "version": "1.0.0"}}
        elif m["method"] == "tools/list":
            result = {"tools": [{"name": "ping", "description": "Reply pong.",
                                 "inputSchema": {"type": "object", "properties": {}}}]}
        self._reply(200, json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}).encode())


@pytest.mark.skipif(not (REAL_RUNTIME / "pkg").is_dir(), reason="没装 dsh（./install.sh 会装）")
def test_mcp_servers_with_real_dsh(tmp_path, serve, fake_splash, monkeypatch):
    """装好的真 dsh 起网页界面（home 在临时目录），profile 里配三个 MCP 服务器：本地命令和 HTTP
    的都显示已连接和工具数（HTTP 的请求头带到了服务器），命令不存在的显示连接失败和原因。
    看状态要先登录，同设置页的其他读写。"""
    script = tmp_path / "echo.mjs"
    script.write_text(ECHO_MCP)
    web = ThreadingHTTPServer(("127.0.0.1", 0), McpHttp)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    port = serve(make_backend(fake_splash.port))
    d = dsh_backend.Dsh(REAL_RUNTIME, free_port(), port, None, tmp_path / "login.url")
    d.home = tmp_path / "home"
    d._prepare()                        # 先建好 profile，再把 MCP 配置写进去
    (d.home / "profiles" / "axis" / "cordis.patch.yml").write_text(
        "- id: axis-mcp\n  config:\n    servers:\n"
        f"      - name: echo\n        command: {json.dumps(str(d.node))}\n"
        f"        args: [{json.dumps(str(script))}]\n"
        "      - name: web\n        transport: streamable-http\n"
        f"        url: http://127.0.0.1:{web.server_address[1]}/mcp\n"
        "        headers: {Authorization: Bearer t0ken}\n"
        "      - name: missing\n        command: /nonexistent/mcp-server\n")
    monkeypatch.setattr(server, "WEB", d)
    try:
        d.start()
        wait_state(d, "running", timeout=90)
        assert call(port, "GET", "/api/axis-mcp/status")[0] == 401
        login = d.login_file.read_text().strip()
        code, r, _ = call(port, "GET", login[login.index("/?"):])
        assert code == 303
        cookie = "; ".join(v.split(";")[0] for k, v in r.getheaders() if k.lower() == "set-cookie")
        deadline = time.time() + 30
        while True:
            code, _, out = call(port, "GET", "/api/axis-mcp/status", headers={"Cookie": cookie})
            servers = {s["name"]: s for s in json.loads(out)["servers"]}
            states = [servers[n]["state"] for n in ("echo", "web", "missing")]
            if states == ["connected", "connected", "failed"] or time.time() > deadline:
                break
            time.sleep(0.5)
        assert servers["echo"] == {"name": "echo", "state": "connected", "tools": 1}
        assert servers["web"] == {"name": "web", "state": "connected", "tools": 1}
        assert "Bearer t0ken" in McpHttp.seen
        assert servers["missing"]["state"] == "failed" and "ENOENT" in servers["missing"]["error"]
    finally:
        d.stop()
        web.shutdown()
        web.server_close()
