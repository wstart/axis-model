"""splash 推理引擎：识别模型、准备目录、管理子进程。

splash（github.com/incoai/splash）是 Apple Silicon 上的推理引擎，靠 DFlash2 草稿
模型做推测解码。同一个 Qwen3.6-35B-A3B-8bit，M3 Max 上解码从 mlx-lm 的 58 tok/s
提到约 190 tok/s；同一段系统提示换个问题，首 token 从 6 秒降到 0.1 秒以内。

两个前提决定了这里的写法：
  - splash 只加载它自己准备过的目录：prepare_local_model 把模型和草稿链接成一个
    目录，再交给它的服务进程。这些步骤都用 splash 自带的 Python 跑，本服务自己
    不需要装任何推理依赖。
  - 每个模型家族要配一个专门训练的草稿模型（1–4 GB），家族由 splash 引擎按
    config.json 判定，与目录名无关。
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

# Homebrew 在 Apple Silicon 上固定装在 /opt/homebrew；splash 只支持 arm64
ROOT = Path(os.environ.get("SPLASH_ROOT", "/opt/homebrew/opt/splash/libexec"))
PYTHON = ROOT / "python" / "bin" / "python3"
BINARY = ROOT / "engine" / "splash"

INSTALL_HINT = ("未安装 splash 推理引擎（需要 M3 及以上芯片、macOS 26.4+）："
                "brew install incoai/tap/splash，或在仓库目录重新运行 ./install.sh")


class SplashError(RuntimeError):
    """模型不受支持、准备失败、进程起不来等，消息直接给用户看。"""


def installed() -> bool:
    return PYTHON.exists() and BINARY.exists()


def _env() -> dict[str, str]:
    return dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")


def _python(code: str, *args: str, timeout: float) -> subprocess.CompletedProcess:
    # -P：不把当前目录放进 sys.path，免得本目录的 server.py 顶掉 splash 的 server 包
    return subprocess.run([str(PYTHON), "-P", "-c", code, *args], capture_output=True,
                          text=True, timeout=timeout, env=_env())


def family(model_dir: Path) -> str:
    """splash 引擎判定的模型家族，如 Qwen3.6-35B-A3B；不支持时抛出它给的原因。"""
    r = subprocess.run([str(BINARY), "model-check", "mlx-affine", "none",
                        str(model_dir / "config.json")],
                       capture_output=True, text=True, timeout=30)
    try:
        return json.loads(r.stdout)["family"]
    except (ValueError, KeyError):
        reason = (r.stderr or r.stdout).strip().removeprefix("error: ")
        raise SplashError(f"splash 不支持这个模型：{reason or f'退出码 {r.returncode}'}")


_DRAFT_REPOS: dict[str, str | None] | None = None


def draft_repo(fam: str) -> str | None:
    """家族对应的草稿模型仓库，以所装 splash 版本的登记为准。"""
    global _DRAFT_REPOS
    if _DRAFT_REPOS is None:
        r = _python("import json\nfrom install import families\n"
                    "print(json.dumps({f.name: f.draft_repo for f in families.FAMILIES}))",
                    timeout=30)
        try:
            _DRAFT_REPOS = json.loads(r.stdout)
        except ValueError:
            raise SplashError(f"读取草稿模型列表失败：{r.stderr.strip()[-300:]}")
    return _DRAFT_REPOS.get(fam)


def find_draft(repo: str, roots: list[str]) -> Path | None:
    """在各模型目录里找已下载完整的草稿模型（hfgrab 按仓库名落盘）。"""
    name = repo.split("/")[-1]
    for root in roots:
        d = Path(root).expanduser() / name
        if ((d / "config.json").exists() and any(d.glob("*.safetensors"))
                and not any(d.glob("*.aria2"))):
            return d
    return None


def prepare(model_dir: Path, draft_dir: Path) -> Path:
    """让 splash 校验模型与草稿并链接成它能加载的目录，返回该目录。

    首次准备会把每个文件完整读一遍算摘要（35 GB 约 20 秒），之后只看元数据。
    """
    # 没带视觉处理器配置的 MLX 转换版（mlx-community 的多数如此）只能按纯文本加载
    language_only = not any((model_dir / f).exists()
                            for f in ("preprocessor_config.json", "processor_config.json"))
    r = _python("import sys\n"
                "from install.local import ModelError, prepare_local_model\n"
                "try:\n"
                "    print(prepare_local_model(sys.argv[1], draft=sys.argv[2],"
                " language_only=sys.argv[3] == '1'))\n"
                "except ModelError as e:\n"
                "    sys.exit(str(e))",
                str(model_dir), str(draft_dir), "1" if language_only else "0", timeout=1800)
    out = r.stdout.strip().splitlines()
    if r.returncode or not out:
        raise SplashError(f"splash 准备模型失败：{r.stderr.strip()[-300:]}")
    return Path(out[-1])


class Splash:
    """一个 splash 服务子进程。启动时阻塞到就绪或失败；停止时给它时间把持久缓存写完。

    子进程和本服务同属一个进程组：launchd 停服务或本服务崩溃时会连它一起清掉，
    不会留下占着端口和几十 GB 内存的孤儿进程。
    """

    def __init__(self, port: int, cache_dir: Path | None, alias: str):
        self.port = port
        self.cache_dir = cache_dir
        self.alias = alias
        self.proc: subprocess.Popen | None = None
        self._tail: deque[str] = deque(maxlen=20)

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, prepared: Path, model_id: str, timeout: float = 900) -> float:
        """启动并等到 /ready，返回耗时。失败时抛出带日志末尾的 SplashError。"""
        self.stop()
        cmd = [str(PYTHON), "-P", "-u", "-m", "server.server", str(prepared),
               # --model 只是 splash 内部的标识，要求 OWNER/REPO 形式
               "--model", "local/" + re.sub(r"[^\w.-]", "-", model_id),
               "--binary", str(BINARY), "--port", str(self.port),
               "--served-model-name", self.alias, "--announce-served-name",
               # 默认空闲 10 分钟就释放权重，下次请求要重新加载几十 GB；常驻
               "--idle-release", "off"]
        if self.cache_dir:
            # 前缀缓存落盘，重启后直接接上
            cmd += ["--persistent-cache", "--cache-dir", str(self.cache_dir)]
        # 额外参数：基准用 --verify-rows all 让输出可复现，测试实例用 --max-memory 让出内存
        cmd += shlex.split(os.environ.get("AXIS_SPLASH_ARGS", ""))
        t0 = time.time()
        self._tail.clear()
        self.proc = subprocess.Popen(cmd, env=_env(), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

        while time.time() - t0 < timeout:
            if not self.alive:
                raise SplashError("splash 启动失败：" + " | ".join(self._tail))
            if self._get("/ready") is not None:
                return time.time() - t0
            time.sleep(0.5)
        self.stop()
        raise SplashError(f"splash 启动超时（{timeout:.0f}s）：" + " | ".join(self._tail))

    def _pump(self, proc: subprocess.Popen):
        """splash 的日志并进本服务的日志（launchd 写到 server.log）。"""
        assert proc.stdout
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                self._tail.append(line)
                print(f"[splash] {line}", flush=True)

    def stop(self, timeout: float = 30):
        """SIGTERM 让 splash 正常退出：它会先把等待落盘的缓存写完（最多约 6 秒）。"""
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

    def _get(self, path: str) -> dict[str, Any] | None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=2) as r:
                return json.loads(r.read() or b"{}")
        except (OSError, ValueError):
            return None

    def status(self) -> dict[str, Any] | None:
        return self._get("/status") if self.alive else None
