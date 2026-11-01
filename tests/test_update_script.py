"""update.sh 的前几步：认不认得出仓库、比对 origin/main。

origin 是本地的裸仓库，仓库已是最新时脚本在比对完就退出，不会去装 splash、编译、
重启服务；HOME 指到临时目录，不碰真实的日志与偏好设置。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def origin(tmp_path) -> Path:
    """装着当前 update.sh 的 origin（裸仓库），以及它的一个普通克隆 main。"""
    bare = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare))
    work = tmp_path / "main"
    git(tmp_path, "clone", "-q", str(bare), str(work))
    shutil.copy2(ROOT / "update.sh", work / "update.sh")
    git(work, "add", "update.sh")
    git(work, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    git(work, "push", "-q", "origin", "HEAD:main")
    return work


def run_update(repo: Path, home: Path) -> subprocess.CompletedProcess:
    # 失败时脚本用 osascript 弹系统通知，测试里换成什么都不做的
    stub = home / "stub-bin"
    stub.mkdir(exist_ok=True)
    (stub / "osascript").write_text("#!/bin/sh\nexit 0\n")
    (stub / "osascript").chmod(0o755)
    env = dict(os.environ, HOME=str(home), PATH=f"{stub}:{os.environ['PATH']}")
    env.pop("AXIS_UPDATE_COPY", None)
    return subprocess.run(["/bin/bash", str(repo / "update.sh")], capture_output=True,
                          text=True, env=env, timeout=60, cwd="/")


def test_up_to_date_clone(origin, tmp_path):
    r = run_update(origin, tmp_path)
    assert r.returncode == 0 and "已是最新" in r.stdout, r.stdout + r.stderr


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
