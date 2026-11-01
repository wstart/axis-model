"""网页上的「重新安装」：在服务里跑仓库的 install.sh。

网页界面没起来时（服务配置是旧版、dsh 没装好、反复起不来），说明页上给一个按钮，点了
就跑 install.sh，不用开终端。install.sh 会停掉再重启本服务，所以它得跟本服务脱离：另开
一个会话（进程组）跑，launchd 停服务时清理的是本服务的进程组，碰不到它。本服务重启后
不再是它的父进程，靠 PID 文件知道它还在不在跑。
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve().parent.parent / "install.sh"
# 与 install.sh 的 LOG_DIR、本服务的 STATE_DIR 同一处
LOG = Path("~/.axis_log/install.log").expanduser()
PID = Path("~/Library/Application Support/AxisModel/install.pid").expanduser()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")       # install.sh 输出里的颜色

_proc: subprocess.Popen | None = None


def running() -> bool:
    """是本服务起的就问子进程（退出后要收尸，否则僵尸进程看着还活着）；
    本服务重启过就看 PID 文件里的进程在不在。"""
    if _proc is not None:
        return _proc.poll() is None
    try:
        os.kill(int(PID.read_text()), 0)
    except (OSError, ValueError):
        return False
    return True


def start() -> dict[str, Any]:
    global _proc
    if running():
        return {"ok": False, "error": "install.sh 已经在运行"}
    if not os.access(SCRIPT, os.X_OK):
        return {"ok": False, "error": f"找不到可执行的 {SCRIPT}"}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    PID.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w") as log:                  # 只留最近一次的输出
        _proc = subprocess.Popen(["/bin/bash", str(SCRIPT)], cwd=str(SCRIPT.parent),
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    PID.write_text(str(_proc.pid))
    print(f"[安装] 网页上点了重新安装，install.sh 已在后台运行（PID {_proc.pid}，输出见 {LOG}）",
          flush=True)
    return {"ok": True}


def status() -> dict[str, Any]:
    try:
        lines = LOG.read_text(errors="replace").splitlines()[-40:]
    except OSError:
        lines = []
    return {"running": running(), "log": _ANSI.sub("", "\n".join(lines))}
