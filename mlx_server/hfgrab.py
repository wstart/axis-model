#!/usr/bin/env python3
"""hfgrab —— 从 HuggingFace 镜像下载模型，带卡死检测与断点续传。

写这个是因为官方 hf CLI 和 hfd.sh 都有同一个盲点：下载卡住时进程还活着、
CPU 也有占用，但连接已经归零、一个字节都不再落盘。只看进程存活会把卡死
当成正常，眼睁睁等几小时。

这里以「目录体积是否增长」判断存活，停滞超过阈值就自动重启续传。

大文件优先从 ModelScope 下：HuggingFace 已把文件迁到 Xet 存储，hf-mirror 对
这类文件只转发到美国的 CDN、并不缓存，国内直连不通、走代理也很慢。ModelScope
有国内 CDN，同名仓库的文件只要 sha256 与 HuggingFace 一致就从那里下，其余
（小文件、ModelScope 上没有或对不上的）照旧走镜像。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

__version__ = "1.0.0"

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
OFFICIAL = "https://huggingface.co"
MODELSCOPE = "https://modelscope.cn"

C = {"r": "\033[0;31m", "g": "\033[0;32m", "y": "\033[1;33m",
     "b": "\033[0;34m", "d": "\033[2m", "B": "\033[1m", "_": "\033[0m"}
if not sys.stdout.isatty():
    C = dict.fromkeys(C, "")


def say(msg: str) -> None:  print(f"{C['B']}▸ {msg}{C['_']}")
def ok(msg: str) -> None:   print(f"  {C['g']}✓{C['_']} {msg}")
def warn(msg: str) -> None: print(f"  {C['y']}!{C['_']} {msg}")
def dim(msg: str) -> None:  print(f"  {C['d']}{msg}{C['_']}")
def die(msg: str) -> None:  print(f"  {C['r']}✗ {msg}{C['_']}"); sys.exit(1)


# ---------------- 仓库标识 ----------------

def parse_repo_id(text: str) -> str:
    """从粘贴的内容里提取 owner/name。

    支持从镜像站或官网复制的各种形态：完整 URL、带 /tree/main 的页面地址、
    带查询串的链接，以及裸的 owner/name。
    """
    t = (text or "").strip().strip('"\'')
    if not t:
        return ""
    t = re.sub(r"^https?://", "", t)
    t = re.sub(r"^(hf-mirror\.com|huggingface\.co|hf\.co|(www\.)?modelscope\.cn)/", "", t)
    t = re.split(r"[?#]", t)[0]
    t = re.sub(r"^(models|datasets)/", "", t)
    t = re.sub(r"/(tree|blob|resolve|commits?|discussions|settings)(/.*)?$", "", t)
    parts = [p for p in t.strip("/").split("/") if p]
    return f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else (parts[0] if parts else "")


def api_get(path: str, timeout: int = 25) -> Any:
    """依次尝试镜像与官方。镜像对 /api/* 多半只做 308 重定向，
    urlopen 会自动跟随；镜像不可达时回退官方。"""
    last: Exception | None = None
    for host in (MIRROR, OFFICIAL):
        try:
            req = urllib.request.Request(
                host + path, headers={"User-Agent": f"hfgrab/{__version__}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            last = e
    raise last or RuntimeError("无法访问 HuggingFace API")


def repo_info(repo: str, is_dataset: bool = False) -> dict[str, Any]:
    kind = "datasets" if is_dataset else "models"
    d = api_get(f"/api/{kind}/{urllib.parse.quote(repo)}?blobs=true")
    files = [
        # sha256 只有 LFS 大文件才有，用来核对 ModelScope 上的副本
        {"path": s["rfilename"], "size": s.get("size") or 0,
         "sha256": (s.get("lfs") or {}).get("sha256")}
        for s in d.get("siblings", [])
        if not s["rfilename"].endswith("/")
    ]
    return {
        "id": repo,
        "files": files,
        "total": sum(f["size"] for f in files),
        "downloads": d.get("downloads", 0),
        "sha": d.get("sha", "main"),
    }


def modelscope_files(repo: str) -> dict[str, dict[str, Any]] | None:
    """ModelScope 上同名仓库的文件清单 {路径: {size, sha256}}。

    没有这个仓库时为空 dict；网络出错重试 3 次仍失败时为 None。偶发失败若直接
    当作「没有」，整仓会静默退回镜像，大模型要多下几个小时。
    """
    url = (f"{MODELSCOPE}/api/v1/models/{urllib.parse.quote(repo)}/repo/files"
           f"?Revision=master&Recursive=true")
    req = urllib.request.Request(url, headers={"User-Agent": f"hfgrab/{__version__}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                d = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:                       # 仓库不存在，确定的答案
                return {}
        except Exception:  # noqa: BLE001
            pass
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    else:
        return None
    if d.get("Code") != 200:
        return {}
    return {f["Path"]: {"size": f.get("Size") or 0, "sha256": f.get("Sha256")}
            for f in (d.get("Data") or {}).get("Files") or [] if f.get("Type") == "blob"}


# ---------------- GGUF 仓库 ----------------

# 分片 GGUF：NAME-00001-of-00003.gguf
SPLIT_GGUF = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def gguf_variants(files: list[dict]) -> dict[str, list[dict]]:
    """GGUF 仓库的各个量化版本 → 该版本的文件（分片按序）。

    GGUF 仓库通常一个版本一份完整模型（unsloth 的 27B 有 30 个版本、整仓 472 GB），
    只能下其中一个。根目录的每个 .gguf 是一个版本，版本名是去掉所有版本共有的
    模型名之后的部分（Qwen3.8-27B-UD-Q4_K_XL.gguf → UD-Q4_K_XL，与 splash 的
    OWNER/REPO:VARIANT 写法一致）；子目录里的分片（BF16/…-00001-of-00002.gguf）
    合成一个版本，以目录名为名。视觉投影（mmproj）、imatrix 校准数据、LoRA 适配器、
    MTP/ 下的推测解码头都不是版本。
    """
    root: dict[str, list[dict]] = {}
    out: dict[str, list[dict]] = {}
    for f in files:
        p = f["path"]
        name = p.rsplit("/", 1)[-1]
        if not name.endswith(".gguf"):
            continue
        stem = name[:-5].lower()
        if ("mmproj" in stem or stem.startswith(("imatrix", "mtp-"))
                or stem.endswith((".imatrix", "-imatrix", ".lora", "-lora"))):
            continue
        if "/" not in p:
            root.setdefault(SPLIT_GGUF.sub("", name).removesuffix(".gguf"), []).append(f)
        elif (p.count("/") == 1 and SPLIT_GGUF.search(name)
              and p.split("/")[0].lower() not in ("mtp", "lora")):
            out.setdefault(p.split("/")[0], []).append(f)
    if root:
        words = [stem.split("-") for stem in root]
        # 只有一个版本时公共部分就是整个名字，至少留最后一节当版本名
        shared = min(len(os.path.commonprefix(words)), min(map(len, words)) - 1)
        for stem, fs in root.items():
            out["-".join(stem.split("-")[shared:])] = fs
    return {k: sorted(v, key=lambda f: f["path"]) for k, v in out.items()}


def gguf_mmproj(files: list[dict]) -> dict | None:
    """根目录的视觉投影：按 BF16、F32、F16 顺序挑。splash 只认这类不量化的投影。"""
    for want in ("BF16", "F32", "F16"):
        for f in files:
            p = f["path"]
            if ("/" not in p and p.endswith(".gguf") and "mmproj" in p.lower()
                    and want in p.removesuffix(".gguf").upper().split("-")):
                return f
    return None


def modelscope_url(repo: str, path: str) -> str:
    return f"{MODELSCOPE}/models/{repo}/resolve/master/{urllib.parse.quote(path)}"


def use_modelscope(repo: str, files: list[dict], ms: dict[str, dict] | None) -> int:
    """sha256 与大小都和 HuggingFace 一致的文件改从 ModelScope 下，返回改了几个。
    没有 sha256 的小文件无从核对，不换源。"""
    n = 0
    for f in files:
        m = (ms or {}).get(f["path"])
        if m and f.get("sha256") and m["sha256"] == f["sha256"] and m["size"] == f["size"]:
            f["url"] = modelscope_url(repo, f["path"])
            n += 1
    return n


# ---------------- 下载 ----------------

def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def aria2_done(ctrl: Path) -> int | None:
    """aria2 控制文件（.aria2）里记录的已下载字节数，读不懂时为 None。

    格式见 aria2 文档「Control File」，版本 1 为大端序：已完成的 piece 记在
    位图里，下到一半的 piece 各自另有块位图（每块 16 KiB）。
    """
    try:
        b = ctrl.read_bytes()
        order = "big" if int.from_bytes(b[:2], "big") == 1 else sys.byteorder

        def u(o: int, n: int) -> int:
            return int.from_bytes(b[o:o + n], order)

        o = 10 + u(6, 4)                          # 版本、扩展位、info hash
        plen, total = u(o, 4), u(o + 4, 8)
        o += 20                                   # piece 长度、总长、上传量
        blen = u(o, 4)
        bits = b[o + 4:o + 4 + blen]
        o += 4 + blen
        n = (total + plen - 1) // plen
        done = sum(bin(x).count("1") for x in bits) * plen
        if n and bits[(n - 1) >> 3] & (0x80 >> ((n - 1) & 7)):
            done -= n * plen - total              # 最后一片不足一个 piece
        for _ in range(u(o, 4)):                  # 下到一半的 piece
            length, pblen = u(o + 8, 4), u(o + 12, 4)
            done += min(length, sum(bin(x).count("1") for x in b[o + 16:o + 16 + pblen]) * 16384)
            o += 12 + pblen
        return min(done, total) if plen and len(bits) * 8 >= n else None
    except (OSError, IndexError):
        return None


def dir_size(p: Path) -> int:
    """已真实下载的字节数，进度与卡住检测都靠它。

    下载中的文件以 aria2 控制文件的记录为准，下完（控制文件被删）后按文件大小算。
    不能数实占块：多段并发写入时 APFS 会给每个写入流预留空间，开头几秒就虚报
    上百 MB、大文件可达数 GB，之后真实下载在继续它却不涨，卡住检测会把健康的
    下载掐掉重启。也不能用下载中文件的表观大小：多段写入让它立刻接近满值。
    """
    total = 0
    for f in p.rglob("*"):
        try:
            if not f.is_file() or f.suffix == ".aria2":
                continue
            ctrl = f.with_name(f.name + ".aria2")
            if not ctrl.exists():
                total += f.stat().st_size
                continue
            done = aria2_done(ctrl)
            total += done if done is not None else f.stat().st_blocks * 512
        except OSError:
            pass
    return total


def build_aria_input(repo: str, files: list[dict], dest: Path,
                     revision: str, is_dataset: bool, token: str | None) -> Path:
    """生成 aria2c 输入清单：每个文件一行 URL + 存放位置。"""
    kind = "datasets/" if is_dataset else ""
    lines: list[str] = []
    for f in files:
        rel = f["path"]
        # local 是剥掉子目录前缀后的落盘路径：仓库把多个量化版本放在
        # 8-bit/ 4-bit/ 这样的子目录里，只取其一时要摊平成标准模型目录，
        # 否则 mlx 找不到 config.json。
        out = dest / f.get("local", rel)
        ctrl = out.with_name(out.name + ".aria2")
        if out.exists() and not ctrl.exists() and f["size"] and out.stat().st_size == f["size"]:
            continue                                   # 已完整，跳过
        url = f.get("url") or f"{MIRROR}/{kind}{repo}/resolve/{revision}/{urllib.parse.quote(rel)}"
        lines.append(url)
        lines.append(f"  dir={out.parent}")
        lines.append(f"  out={out.name}")
        if token:
            lines.append(f"  header=Authorization: Bearer {token}")
    listing = dest / ".hfgrab.aria2.txt"
    listing.write_text("\n".join(lines) + "\n")
    return listing


def run_aria(listing: Path, dest: Path, threads: int, jobs: int) -> subprocess.Popen:
    cmd = [
        "aria2c", "--input-file", str(listing),
        f"--max-connection-per-server={threads}",
        f"--max-concurrent-downloads={jobs}",
        "--split=8", "--min-split-size=20M",
        "--continue=true", "--auto-file-renaming=false",
        "--allow-overwrite=true",
        # 不预分配：大文件不必一开始就占满磁盘
        "--file-allocation=none",
        # 进度与卡住检测读控制文件（见 dir_size），默认 60 秒才存一次太滞后
        "--auto-save-interval=2",
        "--console-log-level=warn", "--summary-interval=0",
        # 连接层面的自愈；卡死检测在外层按体积增长兜底
        "--max-tries=5", "--retry-wait=3",
        "--connect-timeout=20", "--timeout=60",
        "--lowest-speed-limit=1K",
        # aria2c 默认用自带的异步 DNS（c-ares），绕过系统解析器。代理开
        # fake-IP 模式时域名被映射到 198.18.0.0/15 的假地址，c-ares 拿不到
        # 这个映射，于是所有文件都以退出码 19（域名解析失败）告终——而同
        # 一时刻 curl 却能正常下载。交回系统解析器就好了。
        "--async-dns=false",
    ]
    log = open(dest / ".hfgrab.log", "ab")
    return subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL)


def download(repo: str, dest_root: Path, *, threads: int, jobs: int,
             is_dataset: bool, token: str | None, stall_limit: int,
             max_restarts: int, subdir: str = "", variant: str = "") -> int:
    say(f"查询 {repo}")
    ms = None if is_dataset else modelscope_files(repo)
    checked = True                  # ModelScope 的文件是否与 HuggingFace 核对过
    try:
        info = repo_info(repo, is_dataset)
    except Exception as e:  # noqa: BLE001
        if not ms:
            die(f"查询失败：{e}")
            return 1
        # HuggingFace 元数据要经官方站点（镜像对 /api 只做跳转），没代理时查不到。
        # ModelScope 上有同名仓库就整仓从那里下，只是没法交叉核对了
        warn(f"HuggingFace 查询失败（{e}），改用 ModelScope 的文件清单")
        checked = False
        info = {"id": repo, "downloads": 0, "sha": "master",
                "files": [{"path": p, "size": m["size"], "sha256": m["sha256"],
                           "url": modelscope_url(repo, p)} for p, m in ms.items()]}
        info["total"] = sum(f["size"] for f in info["files"])

    if not info["files"]:
        die("仓库里没有文件")

    # 在这里筛文件清单：此时 info 不论来自 HuggingFace 还是退回的 ModelScope 整仓清单，
    # 筛一次两种情况都覆盖到
    note = ""
    if variant:
        variants = gguf_variants(info["files"])
        sel = variants.get(variant)
        if not sel:
            die(f"仓库里没有 GGUF 版本 {variant}"
                + (f"，可选：{', '.join(variants)}" if variants else ""))
            return 1
        projector = gguf_mmproj(info["files"])
        sel = sel + ([projector] if projector else [])
        for f in sel:
            f["local"] = f["path"].rsplit("/", 1)[-1]   # 子目录里的分片也摊平到模型目录
        info["files"] = sel
        info["total"] = sum(f["size"] for f in sel)
        note = f"（仅 {variant} 版本" + (f"与视觉投影 {projector['path']}" if projector else "") + "）"
    elif subdir:
        pre = subdir.strip("/") + "/"
        sel = [f for f in info["files"] if f["path"].startswith(pre)]
        if not sel:
            tops = sorted({f["path"].split("/")[0] for f in info["files"] if "/" in f["path"]})
            die(f"仓库里没有 {pre} 目录" + (f"，可选：{', '.join(tops)}" if tops else ""))
            return 1
        for f in sel:
            f["local"] = f["path"][len(pre):]
        info["files"] = sel
        info["total"] = sum(f["size"] for f in sel)
        note = f"（仅 {subdir}/）"
    elif not any(f["path"].endswith(".safetensors") and "/" not in f["path"]
                 for f in info["files"]) \
            and (variants := gguf_variants(info["files"])):     # 子目录的 safetensors 不算
        die(f"这是 GGUF 仓库，每个量化版本都是一份完整模型（整仓 {human(info['total'])}），"
            f"用 --variant 选一个：{', '.join(variants)}")
        return 1

    ok(f"{len(info['files'])} 个文件，共 {human(info['total'])}"
       + (f"，下载量 {info['downloads']:,}" if info["downloads"] else "") + note)
    use_modelscope(repo, info["files"], ms)
    if ms is None and not is_dataset:
        warn("ModelScope 查询失败（已重试 3 次），本次全部走镜像")
    via_ms = [f for f in info["files"] if f.get("url")]
    if via_ms:
        ok(f"其中 {len(via_ms)} 个文件（{human(sum(f['size'] for f in via_ms))}）走 ModelScope 国内 CDN"
           + ("，sha256 与 HuggingFace 一致" if checked else "（未与 HuggingFace 核对）"))

    name = repo.split("/")[-1] + (f"-{subdir.strip('/').replace('/', '-')}" if subdir else "")
    name += f"-{variant}" if variant else ""      # 同一仓库的不同版本各占一个模型目录
    dest = dest_root / name

    # 目标目录里已经有一份完整模型、而远端文件大小对不上时，说明那是**另一个
    # 来源**的同名模型（例如本地 mlx_lm.convert 量化出来的，分片布局与 HF 仓库
    # 不同）。此时按大小不符去「续传」，等于拿远端数据往本地分片上覆盖，
    # 结果是两边都不成立——一个能用的模型就这么没了。宁可停下来让人决定。
    if dest.is_dir() and (dest / "config.json").exists() \
            and not any(dest.rglob("*.aria2")):          # 有 .aria2 说明是我们自己下了一半
        local = {f.name: f.stat().st_size for f in dest.iterdir() if f.is_file()}
        conflict = [f["local"] if "local" in f else f["path"]
                    for f in info["files"]
                    if Path(f.get("local", f["path"])).name in local
                    and local[Path(f.get("local", f["path"])).name] != f["size"]]
        if conflict and any(c.endswith(".safetensors") for c in conflict):
            die(f"{dest} 里已有一份完整模型，但 {len(conflict)} 个文件与远端大小不符，"
                f"多半来自别的构建（如本地量化）。继续下载会覆盖它。\n"
                f"    要替换请先删除该目录，要并存请用 -o 指定别的位置。")
            return 1

    dest.mkdir(parents=True, exist_ok=True)

    free = shutil.disk_usage(dest).free
    if free < info["total"] * 1.05:
        warn(f"磁盘可用 {human(free)}，可能不足（需 {human(info['total'])}）")

    say(f"下载到 {dest}")
    dim(f"镜像 {MIRROR} · aria2c {threads} 线程 × {jobs} 并发")

    restarts = 0
    start = time.time()
    last_print = [0.0]
    last_size = dir_size(dest)
    if last_size:
        dim(f"发现已有 {human(last_size)}，断点续传")

    while True:
        listing = build_aria_input(repo, info["files"], dest,
                                   info["sha"], is_dataset, token)
        if not listing.read_text().strip():
            break                                       # 全部已完整
        proc = run_aria(listing, dest, threads, jobs)

        stalled_since = time.time()
        while proc.poll() is None:
            time.sleep(5)
            size = dir_size(dest)
            now = time.time()
            if size > last_size:
                delta = size - last_size
                last_size = size
                stalled_since = now
                pct = size / info["total"] * 100 if info["total"] else 0
                inst = delta / 5.0          # 本轮 5 秒的瞬时速度，比平均值更能反映当下
                line = (f"  {C['b']}{pct:5.1f}%{C['_']} "
                        f"{human(size)}/{human(info['total'])}  {human(inst)}/s")
                if sys.stdout.isatty():
                    sys.stdout.write("\r" + line + "      ")
                    sys.stdout.flush()
                elif now - last_print[0] > 5:    # 非终端时每 5 秒打一行：界面要靠它显示明细
                    print(line, flush=True)
                    last_print[0] = now
            elif now - stalled_since > stall_limit:
                # 这是关键：进程还活着不代表在下载
                print()
                warn(f"{stall_limit} 秒无进展，重启续传"
                     f"（第 {restarts + 1}/{max_restarts} 次）")
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                restarts += 1
                if restarts > max_restarts:
                    print()
                    die(f"重启 {max_restarts} 次仍无进展，请检查网络")
                break

        if proc.poll() is not None:
            code = proc.returncode
            size = dir_size(dest)
            if (not any(dest.rglob("*.aria2"))
                    and info["total"] and size >= info["total"] * 0.995):
                break
            if code == 0:
                break
            print()
            restarts += 1
            if restarts > max_restarts:
                die(f"aria2c 退出码 {code}，重试次数已用尽")
            warn(f"aria2c 退出码 {code}，续传重试（{restarts}/{max_restarts}）")
            time.sleep(3)

    print()
    listing.unlink(missing_ok=True)
    final = dir_size(dest)
    elapsed = time.time() - start
    ok(f"完成：{human(final)}，耗时 {elapsed / 60:.1f} 分钟"
       f"，均速 {human(final / max(1, elapsed))}/s")
    dim(str(dest))
    return 0


# ---------------- CLI ----------------

def main() -> int:
    ap = argparse.ArgumentParser(
        prog="hfgrab",
        description="从 HuggingFace 镜像下载模型/数据集，带卡死检测与断点续传",
        epilog="示例：\n"
               "  hfgrab mlx-community/Qwen3.6-35B-A3B-8bit\n"
               "  hfgrab https://hf-mirror.com/Qwen/Qwen3.6-35B-A3B -o ~/models\n"
               "  hfgrab unsloth/Qwen3.8-27B-GGUF --variant UD-Q4_K_XL\n"
               "  hfgrab openai/gsm8k --dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", help="仓库 ID，或直接粘贴模型页链接")
    ap.add_argument("-o", "--output", default=".", help="下载目录（默认当前目录）")
    ap.add_argument("-x", "--threads", type=int, default=8, help="每服务器连接数（默认 8）")
    ap.add_argument("-j", "--jobs", type=int, default=5, help="并发文件数（默认 5）")
    ap.add_argument("--dataset", action="store_true", help="下载数据集而非模型")
    ap.add_argument("--subdir", default="",
                    help="只下仓库里的某个子目录（如 8-bit），落盘时摊平成标准模型目录")
    ap.add_argument("--variant", default="",
                    help="GGUF 仓库只下一个量化版本（如 UD-Q4_K_XL）及视觉投影，"
                         "落盘到 <仓库名>-<版本>/")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                    help="HF token（私有仓库或提速，也可用 $HF_TOKEN）")
    ap.add_argument("--stall", type=int, default=120,
                    help="判定卡死的无进展秒数（默认 120）")
    ap.add_argument("--max-restarts", type=int, default=10,
                    help="卡死后最多重启次数（默认 10）")
    ap.add_argument("-V", "--version", action="version", version=f"hfgrab {__version__}")
    a = ap.parse_args()

    if not shutil.which("aria2c"):
        die("需要 aria2c：brew install aria2（或 apt install aria2）")

    repo = parse_repo_id(a.repo)
    if "/" not in repo:
        die(f"无法识别仓库：{a.repo}\n     需要 owner/name 形式，或粘贴模型页链接")

    try:
        return download(repo, Path(a.output).expanduser().resolve(),
                        threads=a.threads, jobs=a.jobs, is_dataset=a.dataset,
                        token=a.token, stall_limit=a.stall, subdir=a.subdir,
                        variant=a.variant, max_restarts=a.max_restarts)
    except KeyboardInterrupt:
        print()
        warn("已中断，断点保留，重新运行即可续传")
        return 130


if __name__ == "__main__":
    sys.exit(main())
