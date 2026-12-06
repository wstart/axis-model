"""HuggingFace 模型搜索与下载，一律先走 hf-mirror。

下载：aria2c 多线程。大文件优先走 ModelScope 国内 CDN（sha256 与 HuggingFace
核对一致才用）：HuggingFace 已改用 Xet 存储，hf-mirror 对这类文件只转发到
美国 CDN，并不承载。其余文件走镜像。直连在这里最容易被限速卡死
（实测卡在 8.4 GB 不动、连接归零、进程还活着却一个字节不下）。

搜索：镜像目前对 /api/* 只回 308 重定向到官方（实测 location 指向
huggingface.co），所以跟随重定向后终点仍是官方。仍然先请求镜像——
将来镜像若开始承载 API，无需改代码即可受益；镜像不可达时再回退直连。

这一层只做「服务端封装」：API 请求、仓库标识解析、体积统计都直接复用
同目录的 hfgrab（源自 github.com/wstart/hfgrab，以本仓库的版本为准），
下载本身以子进程方式跑 hfgrab，方便随时终止。
"""

from __future__ import annotations
import os
import re
import shutil
import sys
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import hfgrab

HF_MIRROR = hfgrab.MIRROR
parse_repo_id = hfgrab.parse_repo_id


def system_proxy() -> dict[str, str]:
    """读 macOS 的系统代理设置，转成命令行程序认的环境变量。

    图形程序（URLSession）会自动读系统代理，命令行程序不会——urllib 和
    aria2c 只认 http_proxy / https_proxy。用户在终端里能跑是因为 shell
    配置里 export 过，而 launchd 起的服务什么都没有，于是同一台机器上
    「命令行能下、界面下不了」。这里把系统设置补回子进程环境。
    """
    try:
        out = subprocess.run(["scutil", "--proxy"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:
        return {}

    def field(k: str) -> str:
        m = re.search(rf"^\s*{k}\s*:\s*(\S+)\s*$", out, re.M)
        return m.group(1) if m else ""

    env: dict[str, str] = {}
    for scheme, en, host, port in (("http", "HTTPEnable", "HTTPProxy", "HTTPPort"),
                                   ("https", "HTTPSEnable", "HTTPSProxy", "HTTPSPort")):
        if field(en) == "1" and field(host) and field(port):
            env[f"{scheme}_proxy"] = f"http://{field(host)}:{field(port)}"
    if field("SOCKSEnable") == "1" and field("SOCKSProxy") and field("SOCKSPort"):
        env["all_proxy"] = f"socks5://{field('SOCKSProxy')}:{field('SOCKSPort')}"
    if env:
        # 本机地址别绕代理，否则回环请求会被打到代理上
        env["no_proxy"] = "localhost,127.0.0.1,::1"
    return env


def _log(msg: str) -> None:
    """下载流程此前全程静默，出问题时服务端日志里一行线索都没有。"""
    print(f"[下载] {msg}", flush=True)


def parse_repo_ref(text: str) -> tuple[str, str]:
    """解析成 (仓库ID, 子目录)。

    有些仓库把多个量化版本放在子目录里（8-bit/ 4-bit/ …），整仓下载会
    多拉几倍体积。支持这些写法只取其一：
      orcarouter/Qwen3.8-27B-Uncensored-MLX/8-bit
      https://hf-mirror.com/orcarouter/Qwen3.8-27B-Uncensored-MLX/tree/main/8-bit
    """
    t = (text or "").strip().strip('"\'')
    if not t:
        return "", ""
    t = re.sub(r"^https?://", "", t)
    if re.match(r"^(www\.)?modelscope\.cn/", t):
        # ModelScope 页面链接（…/models/owner/name/files 之类）只取仓库，不支持子目录
        return hfgrab.parse_repo_id(t), ""
    t = re.sub(r"^(hf-mirror\.com|huggingface\.co|hf\.co)/", "", t)
    t = re.split(r"[?#]", t)[0].strip("/")

    # 页面链接形态：owner/repo/tree/<分支>/<仓库内路径>
    m = re.match(r"^([^/]+/[^/]+)/(?:tree|blob|resolve)/[^/]+/(.+)$", t)
    if m:
        return m.group(1), m.group(2).strip("/")

    t = re.sub(r"/(tree|blob|resolve|commits?|discussions|settings)(/.*)?$", "", t)
    parts = [p for p in t.strip("/").split("/") if p]
    if len(parts) > 2:
        return f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    if len(parts) == 2:
        return f"{parts[0]}/{parts[1]}", ""
    return t, ""


# ---------------- 搜索 ----------------

def search(query: str, limit: int = 20, mlx_only: bool = True) -> list[dict[str, Any]]:
    """按关键词搜模型。mlx_only 时只看 mlx-community（本服务只能跑 MLX 格式）。"""
    params = {"search": query, "limit": str(limit), "sort": "downloads", "direction": "-1"}
    if mlx_only:
        params["author"] = "mlx-community"
    try:
        data = hfgrab.api_get("/api/models?" + urllib.parse.urlencode(params))
    except Exception as e:  # noqa: BLE001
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


# 整模型未量化的 GGUF 版本：splash 只加载量化的 GGUF（BF16/F16 只用于其中个别张量）
FULL_PRECISION = re.compile(r"(^|-)(BF16|F16|F32)$", re.I)


def repo_info(repo_id: str, subdir: str = "", variant: str = "") -> dict[str, Any]:
    """取仓库体积与文件清单，用于下载前确认大小。

    subdir 非空时只统计该子目录：有些仓库把 2/4/6/8-bit 多个量化版本放在
    各自目录里，整仓体积是实际所需的好几倍，拿整仓数字当分母会让进度条
    永远走不满。GGUF 仓库同理，列出各个版本（variants）供选择；variant
    非空时体积只算该版本加视觉投影，与下载的内容一致。
    """
    try:
        info = hfgrab.repo_info(repo_id)
    except Exception as e:  # noqa: BLE001
        # 没代理时 HuggingFace 接口查不到；ModelScope 上有同名仓库就用它的清单，
        # 下载时 hfgrab 也会这样退回
        ms = hfgrab.modelscope_files(repo_id)
        if not ms:
            return {"error": str(e)}
        info = {"files": [{"path": p, "size": m["size"]} for p, m in ms.items()], "downloads": 0}
    all_names = [f["path"] for f in info["files"]]
    files = info["files"]
    if subdir:
        pre = subdir.strip("/") + "/"
        files = [dict(f, path=f["path"][len(pre):]) for f in files if f["path"].startswith(pre)]
    names = [f["path"] for f in files]
    # 只看根目录：子目录里的 safetensors 是另一个独立版本（可用「仓库/子目录」单独下），
    # 不能因为它把整个 GGUF 仓库当成 MLX——那样界面不给选版本，一点就是整仓下载
    variants = ({} if any(n.endswith(".safetensors") and "/" not in n for n in names)
                else hfgrab.gguf_variants(files))
    projector = hfgrab.gguf_mmproj(files) if variants else None
    if variant:
        files = variants.get(variant, []) + ([projector] if projector else [])
    total = sum(f["size"] for f in files)
    out: dict[str, Any] = {
        "id": repo_id + (f"/{subdir}" if subdir else ""),
        "size_gb": round(total / 1e9, 2),
        "files": len(files),
        "downloads": info["downloads"],
        # 顶层还有哪些子目录，供界面提示「这个仓库分了多个版本」
        "subdirs": sorted({n.split("/")[0] for n in all_names if "/" in n})
                   if not subdir else [],
        # 有 config.json + safetensors 才是本服务能直接加载的 MLX 模型
        "mlx_ready": "config.json" in names
                     and any(n.endswith(".safetensors") for n in names),
        "format": "gguf" if variants else "mlx",
    }
    if variants:
        out["variants"] = sorted((_variant(name, fs) for name, fs in variants.items()),
                                 key=lambda v: v["size_gb"])
        out["mmproj"] = projector["path"] if projector else None
    return out


def _variant(name: str, files: list[dict]) -> dict[str, Any]:
    full = FULL_PRECISION.search(name)
    return {"name": name, "files": [f["path"] for f in files],
            "size_gb": round(sum(f["size"] for f in files) / 1e9, 2),
            "supported": not full,
            "reason": f"整模型 {full.group(2).upper()}（未量化），splash 只加载量化的 GGUF"
                      if full else ""}


# ---------------- 下载 ----------------

class Downloader:
    """一次只跑一个下载任务。

    改用内嵌的 hfgrab 而非外部 hfd.sh：后者没有卡死检测，
    实测遇到过进程还活着、连接却归零、一个字节不再落盘的情况，
    只看进程存活会把卡死当成正常，白等几小时。
    hfgrab 按目录体积增长判断存活，停滞超阈值自动重启续传。
    """

    def __init__(self, dest_root: str):
        self.dest_root = Path(dest_root).expanduser()
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.state: dict[str, Any] = {"status": "idle"}
        self._log_path: Path | None = None
        self._script = str(Path(__file__).parent / "hfgrab.py")

    def available(self) -> bool:
        return Path(self._script).exists() and shutil.which("aria2c") is not None

    def start(self, repo_id: str, total_gb: float = 0.0, subdir: str = "",
              variant: str = "") -> dict[str, Any]:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                _log(f"拒绝 {repo_id}：已有下载在进行（{self.state.get('repo')}）")
                return {"ok": False, "error": f"已有下载在进行：{self.state.get('repo')}"}
            if not self.available():
                _log(f"拒绝 {repo_id}：缺少 aria2c")
                return {"ok": False, "error": "缺少 aria2c（brew install aria2）"}

            # 落盘目录名带上子目录或 GGUF 版本，避免同一仓库的不同量化互相覆盖
            # （与 hfgrab 的命名一致）
            name = repo_id.split("/")[-1]
            if subdir:
                name += "-" + subdir.strip("/").replace("/", "-")
            if variant:
                name += "-" + variant
            dest = self.dest_root / name
            self.dest_root.mkdir(parents=True, exist_ok=True)
            self._log_path = self.dest_root / f".dl-{name}.log"

            env = dict(os.environ)
            env.setdefault("HF_ENDPOINT", HF_MIRROR)
            env["PYTHONUNBUFFERED"] = "1"
            # 已经显式设过的不覆盖，用户的选择优先
            proxies = {k: v for k, v in system_proxy().items() if k not in env}
            env.update(proxies)
            cmd = [sys.executable, self._script, repo_id,
                   "-o", str(self.dest_root), "-x", "8", "-j", "5",
                   "--stall", "120", "--max-restarts", "10"]
            if subdir:
                cmd += ["--subdir", subdir]
            if variant:
                cmd += ["--variant", variant]
            log = open(self._log_path, "wb")
            self.proc = subprocess.Popen(cmd, cwd=str(self.dest_root), env=env,
                                         stdout=log, stderr=log,
                                         stdin=subprocess.DEVNULL)
            self.state = {"status": "running", "repo": repo_id, "variant": variant,
                          "dest": str(dest), "total_gb": total_gb, "started": time.time(),
                          "last_size": 0, "last_change": time.time()}
            _log(f"启动 {repo_id}{'/' + subdir if subdir else ''}"
                 f"{':' + variant if variant else ''} → {dest}")
            _log(f"  镜像 {env['HF_ENDPOINT']} · pid {self.proc.pid} · 明细 {self._log_path}")
            _log(f"  代理 {proxies.get('https_proxy') or proxies.get('all_proxy') or '直连'}")
            return {"ok": True, "repo": repo_id, "dest": str(dest)}

    def _dir_gb(self, p: str) -> float:
        """已下载体积（十进制 GB，与 HF API 的 total_gb 同单位）。

        复用 hfgrab.dir_size：下载中的文件读 aria2 控制文件，不数实占块，
        也不看表观大小——两者在多段并发写入时都会虚高。
        """
        try:
            return round(hfgrab.dir_size(Path(p)) / 1e9, 2)
        except Exception:
            return 0.0

    def status(self) -> dict[str, Any]:
        with self.lock:
            st = dict(self.state)
            if st.get("status") != "running":
                return st

            size = self._dir_gb(st["dest"])
            now = time.time()
            # 体积有增长才算活着——只看进程存活会把卡死误报成正常
            if size > st.get("last_size", 0):
                self.state["last_size"] = size
                self.state["last_change"] = now
            stalled = now - self.state.get("last_change", now)

            alive = self.proc is not None and self.proc.poll() is None
            if not alive:
                total = st.get("total_gb") or 0
                rc = self.proc.returncode if self.proc else "?"
                dest_dir = Path(st["dest"])
                has_aria2 = dest_dir.is_dir() and any(dest_dir.rglob("*.aria2"))
                self.state["status"] = ("done" if rc == 0 and not has_aria2 else "stopped")
                # 轮询每 2 秒一次，只在跃迁那一下打日志
                took = int(time.time() - st.get("started", time.time()))
                if self.state["status"] == "done":
                    _log(f"完成 {st.get('repo')} · {size} GB · 耗时 {took}s")
                else:
                    _log(f"中断 {st.get('repo')} · 已下 {size} GB"
                         f"（预期 {total:.2f} GB）· 退出码 {rc} · 耗时 {took}s")
                    _log(f"  末尾日志: {self.tail_log(3).strip()[:300]}")
                st = dict(self.state)
                st["size_gb"] = size
                return st

            elapsed = max(1.0, now - st["started"])
            total = st.get("total_gb") or 0
            st.update({
                "size_gb": size,
                # 体积查询拿不到时 total 可能偏小，夹住
                "percent": min(100.0, round(size / total * 100, 1)) if total else None,
                "speed_mbps": round(size * 1000 / elapsed, 1),
                "elapsed_s": round(elapsed),
                "stalled_s": round(stalled),
                # hfgrab 自己会重启续传，这里只在长时间无果时提示
                "warning": "长时间无进展，hfgrab 正在重试" if stalled > 300 else None,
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
                # hfgrab 会拉起 aria2c 子进程，一并清掉
                subprocess.run(["pkill", "-f", "aria2c --input-file"],
                               capture_output=True)
                self.state["status"] = "stopped"
                _log(f"手动停止 {self.state.get('repo')}")
                return {"ok": True, "message": "已停止（断点保留，可重新开始续传）"}
            return {"ok": False, "error": "当前没有下载任务"}

    def tail_log(self, n: int = 40) -> str:   # 界面要展开看，给足行数
        if not self._log_path or not self._log_path.exists():
            return ""
        try:
            raw = self._log_path.read_bytes()[-4000:].decode("utf-8", "ignore")
            lines = [l for l in raw.replace("\r", "\n").split("\n") if l.strip()]
            return "\n".join(lines[-n:])
        except Exception:
            return ""
