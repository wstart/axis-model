"""splash 推理引擎：识别模型、准备目录、管理子进程。

splash（github.com/incoai/splash）是 Apple Silicon 上的推理引擎，靠 DFlash2 草稿
模型做推测解码。同一个 Qwen3.6-35B-A3B-8bit，M3 Max 上解码从 mlx-lm 的 58 tok/s
提到约 190 tok/s；同一段系统提示换个问题，首 token 从 6 秒降到 0.1 秒以内。

两个前提决定了这里的写法：
  - splash 只加载它自己准备过的目录：prepare_local_model 把模型和草稿链接成一个
    目录，再交给它的服务进程。这些步骤都用 splash 自带的 Python 跑，本服务自己
    不需要装任何推理依赖。
  - 每个模型家族要配一个专门训练的草稿模型（1–4 GB），家族由 splash 引擎按
    config.json 判定，与目录名无关。GGUF 没有 config.json，先从文件头推出同样
    的配置再交给引擎判定。

模型目录有两种：MLX（config.json + safetensors）与 GGUF（一个 .gguf 目标，
或一组完整分片，旁边可放视觉投影 mmproj）。
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import signal
import socket
import struct
import subprocess
import tempfile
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
# 查本机 splash 不走代理：urllib 默认读系统与环境的代理设置，而代理例外里常常只有
# localhost 没有 127.0.0.1，探活请求全被送进代理
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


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


# ---------------- 模型目录 ----------------

# 分片 GGUF 的文件名：NAME-00001-of-00003.gguf
SPLIT_GGUF = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
# 所装 splash 能加载的 GGUF 文本架构 → 它从文件头推出的 config 里的 model_type
# （1.4.0 的 install/gguf.py ARCHITECTURES）。splash 新增架构时这里要跟着加。
GGUF_ARCHS = {"qwen35": "qwen3_5_text", "qwen35moe": "qwen3_5_moe_text",
              "qwen4exp": "qwen4_exp_text"}
# general.file_type 里的整模型未量化类型（llama.cpp 的 ALL_F32 / MOSTLY_F16 / MOSTLY_BF16）
FULL_PRECISION = {0: "F32", 1: "F16", 32: "BF16"}
# MLX 模型能看图要两样：图像预处理配置，以及权重里的视觉塔
PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
VISION_TOWER = ("vision_tower.", "model.visual.")


def _gguf_target(f: Path) -> bool:
    """是不是模型本体：视觉投影（mmproj）与 imatrix 校准数据也是 .gguf，但不是模型。"""
    name = f.name.lower()
    return "mmproj" not in name and not name.startswith("imatrix")


def model_format(model_dir: Path) -> str:
    """目录里放的是哪种模型："mlx"、"gguf"，都不是时为空串。
    与 splash 一致：根目录有 safetensors 就按 MLX，否则看有没有 GGUF 目标。"""
    if any(model_dir.glob("*.safetensors")):
        return "mlx"
    if any(_gguf_target(f) for f in model_dir.glob("*.gguf")):
        return "gguf"
    return "mlx" if (model_dir / "config.json").exists() else ""


def gguf_files(model_dir: Path) -> tuple[list[Path], Path | None]:
    """目录里的 GGUF 目标（单个文件，或按序排好的整组分片）与视觉投影。
    不是 GGUF 模型时目标为空；一个目录放了几个模型、分片不全时抛出原因。"""
    if any(model_dir.glob("*.safetensors")):
        return [], None
    ggufs = sorted(model_dir.glob("*.gguf"))
    projectors = [f for f in ggufs if "mmproj" in f.name.lower()]
    parts = [f for f in ggufs if _gguf_target(f)]
    if not parts:
        return [], None
    models = {SPLIT_GGUF.sub(".gguf", f.name) for f in parts}
    if len(models) > 1:
        raise SplashError(f"目录里有 {len(models)} 个 GGUF 模型（{', '.join(sorted(models))}），"
                          "一个目录只能放一个")
    split = [SPLIT_GGUF.search(f.name) for f in parts]
    if split[0] and sorted(int(m.group(1)) for m in split if m) != list(
            range(1, int(split[0].group(2)) + 1)):
        raise SplashError(f"GGUF 分片不全：目录里只有 {len(parts)} 片，"
                          f"应有 {int(split[0].group(2))} 片")
    # splash 认 BF16、F32、F16 精度的投影，按这个顺序挑
    rank = {"BF16": 0, "F32": 1, "F16": 2}
    projector = min(projectors, default=None, key=lambda f: min(
        [rank[w] for w in f.stem.upper().split("-") if w in rank] or [3]))
    return parts, projector


def gguf_header(path: Path) -> tuple[dict[str, Any], dict[str, int]]:
    """GGUF 文件头里的元数据：标量与字符串照原样，数组（词表、merges 等）只记长度。
    只读文件头（27B 约 11 MB、0.1 秒），不碰权重。"""
    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
               10: "Q", 11: "q", 12: "d"}
    with path.open("rb", buffering=1 << 20) as f:
        def take(fmt: str) -> Any:
            n = struct.calcsize("<" + fmt)
            b = f.read(n)
            if len(b) != n:
                raise SplashError(f"{path.name} 的文件头不完整")
            return struct.unpack("<" + fmt, b)[0]

        def text() -> str:
            return f.read(take("Q")).decode("utf-8", "replace")

        if f.read(4) != b"GGUF" or take("I") != 3:
            raise SplashError(f"{path.name} 不是 GGUF v3 文件")
        take("Q")                                   # 张量个数
        meta: dict[str, Any] = {}
        arrays: dict[str, int] = {}
        for _ in range(take("Q")):
            key, kind = text(), take("I")
            if kind == 8:
                meta[key] = text()
            elif kind == 9:
                item, n = take("I"), take("Q")
                if item == 8:
                    for _ in range(n):
                        f.seek(take("Q"), 1)
                elif item in scalars:
                    f.seek(struct.calcsize("<" + scalars[item]) * n, 1)
                else:
                    raise SplashError(f"{path.name} 的文件头有不认识的数组类型 {item}")
                arrays[key] = n
            elif kind in scalars:
                meta[key] = take(scalars[kind])
            else:
                raise SplashError(f"{path.name} 的文件头有不认识的类型 {kind}")
    return meta, arrays


def _gguf_family(target: Path) -> str:
    """GGUF 的家族：按 splash 安装器的做法（install/gguf.py 的 model_config 与
    scalar_metadata）从文件头推出 config 与元数据，交给引擎同一个 model-check。
    安装器那几个函数不是公开接口，这里用标准库照做，引擎检查本身仍是 splash 的。"""
    meta, arrays = gguf_header(target)
    arch = meta.get("general.architecture")
    if arch not in GGUF_ARCHS:
        raise SplashError(f"splash 不支持这个模型：GGUF 架构 {arch}"
                          f"（支持 {', '.join(GGUF_ARCHS)}）")
    if meta.get("general.file_type") in FULL_PRECISION:
        raise SplashError(f"这是整模型 {FULL_PRECISION[meta['general.file_type']]} 的 GGUF（未量化），"
                          "splash 只加载量化的 GGUF，请换一个量化版本")
    a = arch + "."
    try:
        text = {"hidden_size": meta[a + "embedding_length"],
                "max_position_embeddings": meta[a + "context_length"],
                "num_attention_heads": meta[a + "attention.head_count"],
                "num_key_value_heads": meta[a + "attention.head_count_kv"],
                "head_dim": meta[a + "attention.key_length"],
                # MTP 层不加载，不算在层数里
                "num_hidden_layers": meta[a + "block_count"] - meta.get(a + "nextn_predict_layers", 0),
                "model_type": GGUF_ARCHS[arch],
                "vocab_size": arrays["tokenizer.ggml.tokens"]}
    except KeyError as e:
        raise SplashError(f"splash 不支持这个模型：GGUF 缺少元数据 {e.args[0]}")
    config = {"model_type": GGUF_ARCHS[arch].removesuffix("_text"), "text_config": text}
    # 引擎要区分整数、浮点、字符串：整数（含布尔）一律按无符号 64 位
    typed: dict[str, dict[str, Any]] = {"unsigned": {}, "float": {}, "string": {}}
    for k, v in meta.items():
        if isinstance(v, int):
            typed["unsigned"][k] = v % (1 << 64)
        elif isinstance(v, float) and math.isfinite(v):
            typed["float"][k] = v
        elif isinstance(v, str):
            typed["string"][k] = v
    with tempfile.TemporaryDirectory(prefix="axis-gguf-") as tmp:
        cfg, md = Path(tmp) / "config.json", Path(tmp) / "gguf-metadata.json"
        cfg.write_text(json.dumps(config))
        md.write_text(json.dumps(typed))
        return _model_check("gguf", "none", str(cfg), str(md))


def _model_check(*args: str) -> str:
    """引擎的 model-check：返回它判定的家族，不支持时抛出它给的原因。"""
    r = subprocess.run([str(BINARY), "model-check", *args],
                       capture_output=True, text=True, timeout=30)
    try:
        return json.loads(r.stdout)["family"]
    except (ValueError, KeyError):
        reason = (r.stderr or r.stdout).strip().removeprefix("error: ")
        raise SplashError(f"splash 不支持这个模型：{reason or f'退出码 {r.returncode}'}")


def family(model_dir: Path) -> str:
    """splash 引擎判定的模型家族，如 Qwen3.6-35B-A3B；不支持时抛出它给的原因。"""
    parts, _ = gguf_files(model_dir)
    if parts:
        return _gguf_family(parts[0])
    return _model_check("mlx-affine", "none", str(model_dir / "config.json"))


def _weight_map(model_dir: Path) -> tuple[set[str], set[str]]:
    """MLX 权重里的张量名与分片文件名：有索引读索引，没有就读各分片的头部。"""
    index = model_dir / "model.safetensors.index.json"
    try:
        if index.exists():
            wm = json.loads(index.read_text()).get("weight_map") or {}
            return set(wm), set(wm.values())
        names: set[str] = set()
        for f in model_dir.glob("*.safetensors"):
            with f.open("rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                names |= set(json.loads(fh.read(n))) - {"__metadata__"}
        return names, set()
    except (OSError, ValueError, struct.error):
        return set(), set()     # 读不懂就不下结论，交给 splash 准备时检查


def model_files(model_dir: Path) -> tuple[Path, Path | None, bool]:
    """交给 prepare_local_model 的目标与视觉投影，以及模型能否看图。

    GGUF 的目标是文件（分片给第一片，其余在旁边），同目录有 mmproj 就带上；
    MLX 的目标是目录，有视觉塔才按多模态加载。splash 准备时查不出、要到加载
    权重才失败的情况在这里先拦下：MTP 头（能过 model-check，单独加载必失败）、
    缺分片。
    """
    parts, projector = gguf_files(model_dir)
    if parts:
        return parts[0], projector, projector is not None
    try:
        cfg = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    if str(cfg.get("model_type", "")).endswith("_mtp"):
        raise SplashError("这是 MTP 头（多 token 预测模块，给别的推理框架做推测解码用），"
                          "不是完整模型，不能单独加载")
    names, shards = _weight_map(model_dir)
    missing = sorted(shards - {f.name for f in model_dir.glob("*.safetensors")})
    if missing:
        raise SplashError(f"缺少 {len(missing)} 个权重分片（如 {missing[0]}），下载不完整")
    # 只有预处理配置、权重里却没有视觉塔的，按视觉加载必失败
    vision = (any((model_dir / f).exists() for f in PROCESSOR_FILES)
              and any(n.startswith(VISION_TOWER) for n in names))
    return model_dir, None, vision


_DRAFT_REPOS: dict[str, str | None] | None = None
# 读不到所装 splash 的登记时用这张表（1.4.0 的 install/families.py）。那个模块不是
# splash 的公开接口，升级后可能改名；读不到就不能找草稿，整个服务都加载不了模型。
KNOWN_DRAFTS = {"Qwen3.8-27B": "incoai/Qwen3.8-27B-DFlash2",
                "Qwen3.6-35B-A3B": "incoai/Qwen3.6-35B-A3B-DFlash2",
                "Qwen3.8-Flash-Next": "incoai/Qwen3.8-Flash-Next-DFlash2"}


def draft_repo(fam: str) -> str | None:
    """家族对应的草稿模型仓库，以所装 splash 版本的登记为准。"""
    global _DRAFT_REPOS
    if _DRAFT_REPOS is None:
        try:
            r = _python("import json\nfrom install import families\n"
                        "print(json.dumps({f.name: f.draft_repo for f in families.FAMILIES}))",
                        timeout=30)
            out, err = r.stdout, r.stderr
        except (OSError, subprocess.SubprocessError) as e:
            out, err = "", str(e)
        try:
            _DRAFT_REPOS = json.loads(out)
        except ValueError:
            print(f"[splash] 读不到所装版本登记的草稿模型，改用内置表：{err.strip()[-200:]}",
                  flush=True)
            _DRAFT_REPOS = dict(KNOWN_DRAFTS)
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
    # 没有视觉塔的（mlx-community 的 MLX 转换版多数如此、没带 mmproj 的 GGUF）只能按纯文本加载
    target, projector, vision = model_files(model_dir)
    r = _python("import sys\n"
                "from install.local import ModelError, prepare_local_model\n"
                "try:\n"
                "    print(prepare_local_model(sys.argv[1], draft=sys.argv[2],"
                " mmproj=sys.argv[3] or None, language_only=sys.argv[4] == '1'))\n"
                "except ModelError as e:\n"
                "    sys.exit(str(e))",
                str(target), str(draft_dir), str(projector or ""), "0" if vision else "1",
                timeout=1800)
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
        # 端口上已有别的进程（上次残留的 splash、另一个服务实例）时，下面等 /ready
        # 会把对方的就绪当成自己的，换上来的其实是别人的模型
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
        except OSError:
            pass
        else:
            raise SplashError(f"端口 {self.port} 已被其他进程占用，splash 无法启动"
                              f"（lsof -nP -iTCP:{self.port} -sTCP:LISTEN 可查是谁）")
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
                raise SplashError("splash 启动失败：" + self._why())
            if self._get("/ready") is not None:
                return time.time() - t0
            time.sleep(0.5)
        self.stop()
        raise SplashError(f"splash 启动超时（{timeout:.0f}s）：" + self._why())

    def _why(self) -> str:
        """起不来的原因。这段话会显示在菜单栏里：日志末尾多是 transformers 的
        无关告警，有 error 行就只给 error 行。"""
        errors = [line for line in self._tail if "error" in line.lower()]
        return " | ".join(errors or self._tail)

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
            with _LOCAL.open(f"http://127.0.0.1:{self.port}{path}", timeout=2) as r:
                return json.loads(r.read() or b"{}")
        except (OSError, ValueError):
            return None

    def status(self) -> dict[str, Any] | None:
        return self._get("/status") if self.alive else None
