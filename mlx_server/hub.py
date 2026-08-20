"""HuggingFace 模型搜索与下载。

分工是实测定下来的：
- 搜索走 huggingface.co 的 API。hf-mirror 对 /api/* 只会 308 重定向回官方
  （实测 location 指向 huggingface.co），镜像不了；好在查询返回的是 JSON，
  体量小，直连够快。
- 下载走 hf-mirror.com + aria2c 多线程。这才是镜像真正承载的部分，
  也是直连最容易被限速卡死的地方（之前实测卡在 8.4 GB 不动、连接归零）。
"""

from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

HF_API = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"


# ---------------- 搜索 ----------------

def search(query: str, limit: int = 20, mlx_only: bool = True) -> list[dict[str, Any]]:
    """按关键词搜模型。mlx_only 时只看 mlx-community（本服务只能跑 MLX 格式）。"""
    params = {"search": query, "limit": str(limit), "sort": "downloads", "direction": "-1"}
    if mlx_only:
        params["author"] = "mlx-community"
    url = f"{HF_API}/api/models?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "mlx-server/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            data = json.loads(r.read())
    except Exception as e:
        return [{"error": str(e)}]

    out = []
    for m in data:
        mid = m.get("modelId") or m.get("id", "")
        out.append({
            "id": mid,
            "downloads": m.get("downloads", 0),
            "likes": m.get("likes", 0),
            "updated": (m.get("lastModified") or "")[:10],
        })
    return out


def repo_info(repo_id: str) -> dict[str, Any]:
    """取仓库体积与文件清单，用于下载前确认大小。"""
    url = f"{HF_API}/api/models/{repo_id}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "mlx-server/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            d = json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}
    sib = d.get("siblings", [])
    total = sum(f.get("size") or 0 for f in sib)
    return {
        "id": repo_id,
        "size_gb": round(total / 1e9, 2),
        "files": len(sib),
        "downloads": d.get("downloads", 0),
        # 有 config.json + safetensors 才是本服务能直接加载的 MLX 模型
        "mlx_ready": any(f.get("rfilename") == "config.json" for f in sib)
                     and any(str(f.get("rfilename", "")).endswith(".safetensors") for f in sib),
    }


# ---------------- 下载 ----------------

class Downloader:
    """一次只跑一个下载任务，进度由目录体积推算。

    用 hfd.sh + aria2c 走 hf-mirror：aria2c 多线程分片，
    比单连接的 hf CLI 稳得多——之前直连那次就是连接掉光后进程僵死不重试。
    """

    def __init__(self, hfd_path: str, dest_root: str):
        self.hfd = hfd_path
        self.dest_root = Path(dest_root).expanduser()
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.state: dict[str, Any] = {"status": "idle"}
        self._log_path: Path | None = None

    def available(self) -> bool:
        return Path(self.hfd).exists() and shutil.which("aria2c") is not None

    def start(self, repo_id: str, total_gb: float = 0.0) -> dict[str, Any]:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return {"ok": False, "error": f"已有下载在进行：{self.state.get('repo')}"}
            if not self.available():
                return {"ok": False, "error": "缺少 hfd.sh 或 aria2c"}

            name = repo_id.split("/")[-1]
            dest = self.dest_root / name
            dest.mkdir(parents=True, exist_ok=True)
            self._log_path = dest.parent / f".dl-{name}.log"

            env = dict(os.environ)
            env["HF_ENDPOINT"] = HF_MIRROR          # 下载走镜像
            cmd = ["bash", self.hfd, repo_id,
                   "--local-dir", str(dest),
                   "--tool", "aria2c", "-x", "8", "-j", "5"]
            log = open(self._log_path, "wb")
            self.proc = subprocess.Popen(cmd, cwd=str(self.dest_root), env=env,
                                         stdout=log, stderr=log, stdin=subprocess.DEVNULL)
            self.state = {"status": "running", "repo": repo_id, "dest": str(dest),
                          "total_gb": total_gb, "started": time.time(),
                          "last_size": 0, "last_change": time.time()}
            return {"ok": True, "repo": repo_id, "dest": str(dest)}

    def _dir_gb(self, p: str) -> float:
        try:
            out = subprocess.run(["du", "-sm", p], capture_output=True, text=True, timeout=20)
            return round(int(out.stdout.split()[0]) / 1024, 2)
        except Exception:
            return 0.0

    def status(self) -> dict[str, Any]:
        with self.lock:
            st = dict(self.state)
            if st.get("status") != "running":
                return st

            size = self._dir_gb(st["dest"])
            now = time.time()
            # 体积有增长才算活着——之前踩过进程还在但一个字节都不下的坑，
            # 只看进程存活会把卡死误报成正常。
            if size > st.get("last_size", 0):
                self.state["last_size"] = size
                self.state["last_change"] = now
            stalled = now - self.state.get("last_change", now)

            alive = self.proc is not None and self.proc.poll() is None
            if not alive:
                # du 给的是 GiB，HF API 的 total_gb 是十进制 GB，
                # 直接比会把完整下载误判成中断（34.3 GiB vs 36.85 GB）。
                total_gib = (st.get("total_gb") or 0) * 1e9 / (1024 ** 3)
                self.state["status"] = ("done" if total_gib and size >= total_gib * 0.97
                                        else "stopped")
                st = dict(self.state)
                st["size_gb"] = size
                return st

            elapsed = max(1.0, now - st["started"])
            st.update({
                "size_gb": size,
                "percent": round(size / ((st["total_gb"] * 1e9) / (1024 ** 3)) * 100, 1)
                           if st.get("total_gb") else None,
                "speed_mbps": round(size * 1024 / elapsed, 1),
                "elapsed_s": round(elapsed),
                "stalled_s": round(stalled),
                "warning": "疑似卡死（超过 5 分钟无进展）" if stalled > 300 else None,
            })
            return st

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
                self.state["status"] = "stopped"
                return {"ok": True, "message": "已停止（断点保留，可重新开始续传）"}
            return {"ok": False, "error": "当前没有下载任务"}

    def tail_log(self, n: int = 12) -> str:
        if not self._log_path or not self._log_path.exists():
            return ""
        try:
            raw = self._log_path.read_bytes()[-4000:].decode("utf-8", "ignore")
            lines = [l for l in raw.replace("\r", "\n").split("\n") if l.strip()]
            return "\n".join(lines[-n:])
        except Exception:
            return ""
