"""网页上的「重新安装」：POST /install 在后台跑 install.sh，GET /install 看进度。

install.sh 由一段假脚本顶替；真跑一遍（含服务被它重启）见 README 的「网页界面」。
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import time

import pytest

import installer
import server
from conftest import make_backend, request


@pytest.fixture
def fake_install(tmp_path, monkeypatch):
    """把 install.sh、日志与 PID 文件都换到临时目录。返回假脚本写下自己 PID 的文件。"""
    marker = tmp_path / "ran.pid"
    script = tmp_path / "install.sh"
    script.write_text("#!/bin/bash\n"
                      f"echo $$ > '{marker}'\n"
                      "printf '\\033[1m▸ 检查运行环境\\033[0m\\n'\n"
                      "sleep \"${FAKE_INSTALL_SECONDS:-0.6}\"\n"
                      "echo 安装完成\n")
    script.chmod(0o755)
    monkeypatch.setattr(installer, "SCRIPT", script)
    monkeypatch.setattr(installer, "LOG", tmp_path / "axis_log" / "install.log")
    monkeypatch.setattr(installer, "PID", tmp_path / "state" / "install.pid")
    monkeypatch.setattr(installer, "_proc", None)
    yield marker
    if installer._proc and installer._proc.poll() is None:
        installer._proc.kill()
        installer._proc.wait()


@pytest.fixture
def port(serve, fake_splash):
    return serve(make_backend(fake_splash.port))


def post_install(port: int, headers: dict | None = None) -> tuple[int, dict]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/install", body=b"{}",
              headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    out = json.loads(r.read())
    c.close()
    return r.status, out


def wait_done(port: int, timeout: float = 10) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = json.loads(request(port, "GET", "/install")[1])
        if not st["running"]:
            return st
        time.sleep(0.1)
    raise AssertionError("install.sh 没有结束")


def test_install_runs_detached_and_reports_progress(port, fake_install):
    """另开会话跑：launchd 停服务时清理的是服务的进程组，install.sh 得活过它重启服务。"""
    code, out = post_install(port)
    assert (code, out) == (200, {"ok": True})
    deadline = time.time() + 5
    while not fake_install.exists() and time.time() < deadline:
        time.sleep(0.05)
    pid = int(fake_install.read_text())
    assert os.getsid(pid) == pid != os.getsid(0)          # 自己当会话首进程，不在服务的组里
    assert installer.PID.read_text() == str(pid)
    st = json.loads(request(port, "GET", "/install")[1])
    assert st["running"] and "▸ 检查运行环境" in st["log"] and "\x1b" not in st["log"]
    st = wait_done(port)
    assert st["log"].endswith("安装完成")


def test_second_click_while_running_is_refused(port, fake_install, monkeypatch):
    monkeypatch.setenv("FAKE_INSTALL_SECONDS", "3")
    assert post_install(port)[0] == 200
    code, out = post_install(port)
    assert code == 409 and "已经在运行" in out["error"]


def test_running_install_is_seen_after_service_restart(fake_install):
    """服务被 install.sh 重启后不再是它的父进程，靠 PID 文件判断它还在跑。"""
    p = subprocess.Popen(["sleep", "5"])
    try:
        installer.PID.parent.mkdir(parents=True)
        installer.PID.write_text(str(p.pid))
        assert installer.running()
    finally:
        p.kill()
        p.wait()
    assert not installer.running()


@pytest.mark.parametrize("headers,want", [({"Origin": "http://evil.example"}, 403),
                                          ({"Host": "evil.example"}, 403),
                                          ({"Content-Type": "text/plain"}, 415)])
def test_other_pages_cannot_trigger_install(port, fake_install, headers, want):
    """和切换模型一样：外站网页、DNS 重绑定、不经预检的简单请求都挡住。"""
    assert post_install(port, headers)[0] == want
    assert not fake_install.exists()


def test_missing_script(port, fake_install, monkeypatch, tmp_path):
    monkeypatch.setattr(installer, "SCRIPT", tmp_path / "nothing.sh")
    code, out = post_install(port)
    assert code == 409 and "找不到" in out["error"]


def test_not_running_page_offers_install(port, monkeypatch):
    """网页界面没启用、没装好、起不来时说明页上有按钮；正在启动时没有，等一下就好。"""
    def page() -> str:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/", headers={"Accept": "text/html"})
        r = c.getresponse()
        out = r.read().decode()
        c.close()
        assert r.status == 503
        return out

    assert "/install" in page()                                  # 没启用（WEB 为 None）

    class Web:
        port, error = 1, ""

        def __init__(self, state):
            self.state = state

    for state, offered in (("missing", True), ("failed", True), ("starting", False)):
        monkeypatch.setattr(server, "WEB", Web(state))
        assert ("/install" in page()) is offered, state
