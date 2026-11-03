"""update.sh 的前几步：认不认得出仓库、比对与拉取 origin/main、进度文件。

origin 是本地的裸仓库。仓库已是最新时脚本比对完就退出；落后时拉取后换用刚拉下来的脚本跑
剩下的步骤，这里把拉下来的那份换成只记下参数的桩，所以不会去装 splash、编译、重启服务。
HOME 指到临时目录，不碰真实的日志与偏好设置；失败时弹通知的 osascript 也换成空操作。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def origin(tmp_path) -> Path:
    """装着当前 update.sh 的 origin（裸仓库），以及它的一个普通克隆 main。"""
    bare = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare))
    work = tmp_path / "main"
    git(tmp_path, "clone", "-q", str(bare), str(work))
    shutil.copy2(ROOT / "update.sh", work / "update.sh")
    (work / "README.md").write_text("v1\n")
    git(work, "add", "update.sh", "README.md")
    git(work, "commit", "-q", "-m", "init")
    git(work, "push", "-q", "origin", "HEAD:main")
    return work


@pytest.fixture
def behind(origin, tmp_path) -> Path:
    """落后 origin/main 一个提交的克隆。新提交里的 update.sh 是只记下参数的桩。"""
    client = tmp_path / "client"
    git(tmp_path, "clone", "-q", str(tmp_path / "origin.git"), str(client))
    (origin / "update.sh").write_text('#!/bin/bash\necho "$@" > "$HOME/continued.txt"\n')
    git(origin, "commit", "-q", "-am", "new update.sh")
    git(origin, "push", "-q", "origin", "HEAD:main")
    return client


def run_update(repo: Path, home: Path) -> subprocess.CompletedProcess:
    stub = home / "stub-bin"
    stub.mkdir(exist_ok=True)
    (stub / "osascript").write_text("#!/bin/sh\nexit 0\n")
    (stub / "osascript").chmod(0o755)
    env = dict(os.environ, HOME=str(home), PATH=f"{stub}:{os.environ['PATH']}")
    env.pop("AXIS_UPDATE_COPY", None)
    return subprocess.run(["/bin/bash", str(repo / "update.sh")], capture_output=True,
                          text=True, env=env, timeout=60, cwd="/")


def progress(home: Path) -> dict[str, str]:
    """应用读的进度文件：一行一个 key=value。"""
    text = (home / ".axis_log" / "update-status").read_text()
    return dict(line.split("=", 1) for line in text.splitlines())


def test_up_to_date_clone(origin, tmp_path):
    r = run_update(origin, tmp_path)
    assert r.returncode == 0 and "已是最新" in r.stdout, r.stdout + r.stderr
    p = progress(tmp_path)
    assert (p["state"], p["step"], p["total"]) == ("done", "1", "5")
    assert p["message"].startswith("已是最新")


def test_worktree_is_a_repo(origin, tmp_path):
    """git worktree（以及子模块）里 .git 是个文件而不是目录：应用认它是仓库、亮出「更新」，
    脚本却报「不是 git 仓库」，更新永远失败。"""
    wt = tmp_path / "wt"
    git(origin, "worktree", "add", "-q", "-b", "wt", str(wt), "origin/main")
    assert (wt / ".git").is_file()
    r = run_update(wt, tmp_path)
    assert r.returncode == 0 and "已是最新" in r.stdout, r.stdout + r.stderr


def test_plain_directory_is_refused(tmp_path):
    d = tmp_path / "copy"
    d.mkdir()
    shutil.copy2(ROOT / "update.sh", d / "update.sh")
    r = run_update(d, tmp_path)
    assert r.returncode == 1 and "不是 git 仓库" in r.stdout
    p = progress(tmp_path)
    assert p["state"] == "failed" and "不是 git 仓库" in p["message"]


def test_fetch_failure_is_reported(origin, tmp_path):
    git(origin, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
    r = run_update(origin, tmp_path)
    p = progress(tmp_path)
    assert r.returncode == 1
    assert (p["state"], p["step"], p["title"]) == ("failed", "1", "检查更新")
    assert "git fetch 失败" in p["message"]


def test_local_changes_block_update(behind, tmp_path):
    (behind / "README.md").write_text("改过\n")
    r = run_update(behind, tmp_path)
    assert r.returncode == 1 and "未提交的本地改动" in progress(tmp_path)["message"]
    assert not (tmp_path / "continued.txt").exists()


def test_pulled_script_runs_the_rest(behind, tmp_path):
    """拉取之后换用刚拉下来的 update.sh 跑剩下的步骤：更新流程本身的修改当次就生效。"""
    before = git(behind, "rev-parse", "--short", "HEAD").strip()
    r = run_update(behind, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    after = git(behind, "rev-parse", "--short", "HEAD").strip()
    assert after != before
    args = (tmp_path / "continued.txt").read_text().split()
    assert args == [str(behind), "--continue", before, after, "1"]
    p = progress(tmp_path)
    assert (p["state"], p["step"], p["title"]) == ("running", "1", "检查更新")
    assert int(p["pid"]) > 0


# ---------- 拉取之后的步骤 ----------

STUBS = {
    "osascript": "exit 0",
    "pkill": "exit 0",
    "pgrep": "exit 1",
    "open": "exit 0",
    "sysctl": "echo 'Apple M3 Max'",
    "sw_vers": "echo 26.4",
    "defaults": "echo 1234",
    "curl": """echo '{"status":"ok"}'""",
    # 只记下 kickstart：list 什么都不打印，脚本就不等旧进程退出
    "launchctl": '[ "$1" = kickstart ] && echo "$@" >> "$HOME/kickstart.txt"; exit 0',
}


@pytest.fixture
def pulled(tmp_path) -> tuple[Path, Path, list[str]]:
    """已拉到最新的仓库（真 update.sh，dsh 安装与编译换成空脚本），以及三个提交：
    初始、只改 README、改服务端代码。HOME 指到临时目录，里面有带 --dsh 的服务配置。"""
    repo = tmp_path / "repo"
    (repo / "QwenToggle").mkdir(parents=True)
    (repo / "mlx_server").mkdir()
    shutil.copy2(ROOT / "update.sh", repo / "update.sh")
    for f in ("install-dsh.sh", "QwenToggle/build.sh"):
        (repo / f).write_text("#!/bin/sh\nexit 0\n")
        (repo / f).chmod(0o755)
    (repo / "README.md").write_text("v1\n")
    (repo / "mlx_server" / "server.py").write_text("v1\n")
    git(tmp_path, "init", "-q", "-b", "main", str(repo))
    revs = []
    for change in (None, "README.md", "mlx_server/server.py"):
        if change:
            (repo / change).write_text("v2\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", change or "init")
        revs.append(git(repo, "rev-parse", "--short", "HEAD").strip())
    home = tmp_path / "home"
    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True)
    (agents / "com.local.mlxserver.plist").write_text("<string>--dsh</string>\n")
    stub = home / "stub-bin"
    stub.mkdir()
    for name, body in STUBS.items():
        (stub / name).write_text(f"#!/bin/sh\n{body}\n")
        (stub / name).chmod(0o755)
    return repo, home, revs


def run_continue(repo: Path, home: Path, before: str, after: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, HOME=str(home), PATH=f"{home / 'stub-bin'}:{os.environ['PATH']}",
               AXIS_APP_DEST=str(home))
    env.pop("AXIS_UPDATE_COPY", None)
    return subprocess.run(["/bin/bash", str(repo / "update.sh"), "--continue", before, after, "1"],
                          capture_output=True, text=True, env=env, timeout=120, cwd="/")


needs_splash = pytest.mark.skipif(not Path("/opt/homebrew/opt/splash/libexec/engine/splash").exists(),
                                  reason="第 2 步要真的 splash（brew install incoai/tap/splash）")


@needs_splash
def test_update_without_server_changes_keeps_service_running(pulled):
    """这次只改了文档、菜单栏应用之类：不重启推理服务，正在生成的请求不被打断。"""
    repo, home, (c1, c2, _) = pulled
    r = run_continue(repo, home, c1, c2)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (home / "kickstart.txt").exists()
    p = progress(home)
    assert (p["state"], p["step"], p["total"]) == ("done", "5", "5")
    assert "服务不重启" in p["message"]


@needs_splash
def test_update_with_server_changes_restarts_service(pulled):
    repo, home, (_, c2, c3) = pulled
    r = run_continue(repo, home, c2, c3)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "com.local.mlxserver" in (home / "kickstart.txt").read_text()
    assert "服务已就绪" in progress(home)["message"]
