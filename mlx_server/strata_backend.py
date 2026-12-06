"""Strata 推理引擎：识别模型、生成运行配置与管理子进程。

Strata（github.com/Niko1221/Strata）在 Apple Silicon 上通过 Metal 引擎运行
Qwen3.8-Flash-Next（qwen4exp）量化模型，并在模型非 PLE 权重超出本机统一内存常驻预算时，
自动切换为从 SSD 流式加载专家权重（128 GB Mac 上运行 UD-Q5_K_XL / UD-Q6_K_XL 等大规格）。

核心职责与 splash_backend.py 对称：
  - 环境发现：`installed()` / `version()` 检查 strata CLI 与 macos-arm64-metal 组件；
  - 目录检查：`check_model_dir()` 复用 splash_backend 的 GGUF 解析逻辑并结合 mac_fit 规则判定；
  - 启动准备：`prepare()` 隔离重写已有 strata-*.json，或调用 Strata 自带 Python 完成
    repack + iq_pack 并生成适配当前 Mac 内存的运行配置；
  - 进程管理：`Strata` 类以 `--quiet` 启动 `strata serve` 并把 `/metrics` 映射为 `/status` 结构。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import splash_backend
    from splash_backend import SPLIT_GGUF, SplashError
except ModuleNotFoundError:  # pragma: no cover - 兼容包形式导入
    from . import splash_backend
    from .splash_backend import SPLIT_GGUF, SplashError

INSTALL_HINT = (
    "未安装 Strata 推理引擎或 macOS Metal 引擎组件（需要 Apple Silicon）："
    "请先运行 curl -fsSL --connect-timeout 15 --max-time 120 "
    "https://github.com/Niko1221/Strata/releases/latest/download/install.sh "
    "-o install.sh && sh install.sh 安装 Strata，再执行 strata update 下载 Metal 引擎组件"
)

# 查本机 strata 不走代理（原因同 splash_backend._LOCAL）
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# ---------------------------------------------------------------------------
# mac_fit 内存预算与 Metal 默认规则（与 strata_control/mac_fit.py 保持一致）
# ---------------------------------------------------------------------------
GIB_GB = 1.073741824
OVERHEAD_GB = 12.0 * GIB_GB
GPU_SHARE = 0.75
RESIDENT_LEAVE_SHARE = 0.30
BIG_MAC_GB = 64.0
STREAM_MTP_FROM_GB = 96.0
STREAM_SPEC = 3
SPEC3_MODELS = frozenset({"IQ3_S", "Q2_0", "CODER"})
SPEC3_MIN_P = "0.5"

# macOS < 26 缺少 MetalPerformancePrimitives，必须回退窗口式 prompt 读取（mac_fit.PRE26_METAL_ENV）
MPP_MACOS = (26, 0)
PRE26_METAL_ENV: tuple[tuple[str, str], ...] = (
    ("STRATA_METAL_PROMPT", "window"),
    ("STRATA_METAL_PROMPT_GEMM", "0"),
    ("COOP_K4", "0"),
)

# GGUF 张量数据类型及块几何 (block_elements, bytes_per_block)，源自 tools/gguf_reader.py
_GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 31: "Q4_0_4_4", 32: "Q4_0_4_8", 33: "Q4_0_8_8",
    34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q4_0_8_8",
    42: "Q2_0", 43: "F8_E4M3",
    143: "PTQ1_0", 144: "TQ2_T", 145: "TQK6", 146: "TQK7",
    147: "TQP5", 148: "TQP6", 149: "TQP7",
}
_BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "F64": (1, 8), "F8_E4M3": (1, 1),
    "I8": (1, 1), "I16": (1, 2), "I32": (1, 4), "I64": (1, 8),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110),
    "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56),
    "Q2_0": (64, 18), "MXFP4": (32, 17), "NVFP4": (64, 36),
    "TQ2_T": (128, 34), "TQK6": (128, 26), "TQK7": (128, 30), "PTQ1_0": (128, 28),
    "TQP5": (128, 42), "TQP6": (128, 50), "TQP7": (128, 58),
}
_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FLOAT_TYPE_IDS = {0: "F32", 1: "F16", 30: "BF16"}
_NON_QUANT_TYPE_IDS = frozenset({0, 1, 24, 25, 26, 27, 28, 30})
_PLE_TENSOR_NAME = "per_layer_token_embd.weight"


class StrataError(RuntimeError):
    """模型不受支持、准备失败、进程起不来等，消息直接给用户看。"""


@dataclass(frozen=True)
class _EnginePkg:
    version: str
    root: Path
    exe: Path


# ---------------------------------------------------------------------------
# 安装检测与版本路径定位
# ---------------------------------------------------------------------------

def _version_key(value: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.\-+]", value))


def _strata_home() -> Path:
    explicit = os.environ.get("STRATA_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "strata"


def _components_dir() -> Path:
    explicit = os.environ.get("STRATA_COMPONENTS_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return _strata_home() / "components"


def _strata_bin() -> Path | None:
    """定位 `strata` CLI；设置 STRATA_BIN / STRATA_HOME 时严格限定范围不越界回退。"""
    explicit_bin = os.environ.get("STRATA_BIN", "").strip()
    if explicit_bin:
        p = Path(explicit_bin).expanduser()
        return p if p.is_file() else None

    explicit_home = os.environ.get("STRATA_HOME", "").strip()
    if explicit_home:
        home = Path(explicit_home).expanduser()
        for rel in ("terminal/current/bin/strata", "bin/strata"):
            p = home / rel
            if p.is_file():
                return p
        return None

    candidates: list[Path] = [
        Path.home() / ".local" / "bin" / "strata",
        _strata_home() / "terminal" / "current" / "bin" / "strata",
    ]
    which = shutil.which("strata")
    if which:
        candidates.append(Path(which))
    for p in candidates:
        if p.is_file():
            return p
    return None


def _terminal_root(strata_bin: Path | None = None) -> Path | None:
    bin_path = strata_bin or _strata_bin()
    if bin_path is None:
        return None
    try:
        resolved = bin_path.resolve()
        if len(resolved.parents) >= 2:
            root = resolved.parents[1]
            if (root / "tools" / "iq_pack.py").is_file() or (root / "VERSION").is_file():
                return root
    except OSError:
        pass
    home_cur = _strata_home() / "terminal" / "current"
    if home_cur.is_dir():
        return home_cur
    return None


def _find_engine_in(engine_root: Path, component_id: str = "strata-engine",
                    pinned_name: str | None = None) -> _EnginePkg | None:
    if not engine_root.is_dir():
        return None
    found: list[tuple[bool, tuple[int, ...], _EnginePkg]] = []
    for folder in sorted(engine_root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        manifest_path = folder / "engine-component.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("id") != component_id:
                continue
            if data.get("platform") != "macos-arm64" or data.get("backend") != "metal":
                continue
            entry = data.get("entrypoint")
            if not isinstance(entry, str) or not entry:
                continue
            exe = folder / entry
            if not exe.is_file():
                continue
            ver = str(data.get("version") or folder.name.split("-", 1)[0])
            found.append((folder.name == pinned_name, _version_key(ver), _EnginePkg(ver, folder, exe)))
        elif component_id == "strata-engine" and folder.name.endswith("-macos-arm64-metal"):
            exe = folder / "strata"
            if exe.is_file():
                ver = folder.name.removesuffix("-macos-arm64-metal")
                found.append((folder.name == pinned_name, _version_key(ver), _EnginePkg(ver, folder, exe)))
    if not found:
        return None
    found.sort(key=lambda item: (item[0], item[1], item[2].root.name))
    return found[-1][2]


def _pinned_engine_folder(comp_dir: Path) -> str | None:
    try:
        state = json.loads((comp_dir / ".updates" / "state.json").read_text(encoding="utf-8-sig"))
        pinned = state.get("engine", {}).get("pinned")
        return pinned if isinstance(pinned, str) and pinned else None
    except (OSError, ValueError, AttributeError):
        return None


def _find_metal_engine() -> _EnginePkg | None:
    comp = _components_dir()
    return _find_engine_in(comp / "engine", "strata-engine", _pinned_engine_folder(comp))


def _find_shape_engine(shape: str) -> _EnginePkg | None:
    comp = _components_dir()
    cid = "strata-" + shape.replace("_", "-")
    return _find_engine_in(comp / "shapes" / shape / "engine", cid)


def installed() -> bool:
    """本机是否已安装 strata CLI 及可用的 macos-arm64-metal 引擎组件。"""
    return _strata_bin() is not None and _find_metal_engine() is not None


def version() -> str:
    """已安装的 Strata 版本字符串（未安装返回空串）。"""
    if not installed():
        return ""
    bin_path = _strata_bin()
    if bin_path is not None:
        try:
            r = subprocess.run([str(bin_path), "--version"],
                               capture_output=True, text=True, timeout=5)
            first = (r.stdout or "").strip().splitlines()[0] if r.stdout else ""
            if r.returncode == 0 and first:
                m = re.match(r"strata\s+([^\s(]+)", first)
                return m.group(1) if m else first
        except (OSError, subprocess.SubprocessError):
            pass
    root = _terminal_root(bin_path)
    if root is not None:
        try:
            v = (root / "VERSION").read_text(encoding="utf-8").strip()
            if v:
                return v
        except OSError:
            pass
    eng = _find_metal_engine()
    return eng.version if eng else ""


# ---------------------------------------------------------------------------
# 配置检查、GGUF 张量解析与 mac_fit 内存判定
# ---------------------------------------------------------------------------

def _read_run_config_dict(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    exe = data.get("exe")
    tok = data.get("tokenizer")
    if not isinstance(exe, str) or not exe.strip() or not isinstance(tok, str) or not tok.strip():
        return None
    args = data.get("args")
    if args is not None and (not isinstance(args, list) or not all(isinstance(a, str) for a in args)):
        return None
    return data


def has_run_config(model_dir: Path) -> Path | None:
    """检查 model_dir 根目录是否已有 Strata 运行配置（strata-*.json），有则返回路径。"""
    if not model_dir.is_dir():
        return None
    for p in sorted(model_dir.glob("strata-*.json")):
        if not p.is_file() or p.name.endswith((".shared-settings.json", "-shared-settings.json")):
            continue
        if _read_run_config_dict(p) is not None:
            return p
    return None


def _system_ram_gb() -> float:
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1 << 30)
    except (OSError, ValueError, AttributeError):
        return 0.0


def gpu_budget_gb(ram_gb: float) -> float:
    """mac_fit 规则下 Metal 单进程可常驻的最大内存预算（decimal GB）。"""
    phys = float(ram_gb) * GIB_GB
    leave = max(7.0, 0.15 * phys)
    if ram_gb >= BIG_MAC_GB:
        leave = max(leave, RESIDENT_LEAVE_SHARE * phys)
    return min(phys * GPU_SHARE, phys - leave)


def _tensor_bytes(type_id: int, shape: tuple[int, ...]) -> int | None:
    tname = _GGML_TYPES.get(type_id)
    geom = _BLOCK_GEOMETRY.get(tname) if tname else None
    if geom is None:
        return None
    elements = 1
    for dim in shape:
        elements *= dim
    block_elems, block_bytes = geom
    if block_elems <= 0 or elements % block_elems:
        return None
    return (elements // block_elems) * block_bytes


def _gguf_tensors(path: Path) -> list[tuple[str, int, tuple[int, ...]]]:
    """轻量读取 GGUF v3 张量表头（不读张量体）：返回 [(name, type_id, shape), ...]。"""
    with path.open("rb", buffering=1 << 20) as f:
        def take(fmt: str) -> Any:
            n = struct.calcsize("<" + fmt)
            b = f.read(n)
            if len(b) != n:
                raise StrataError(f"{path.name} 的文件头不完整")
            return struct.unpack("<" + fmt, b)[0]

        def skip_str() -> None:
            f.seek(take("Q"), 1)

        def text() -> str:
            return f.read(take("Q")).decode("utf-8", "replace")

        if f.read(4) != b"GGUF" or take("I") != 3:
            raise StrataError(f"{path.name} 不是 GGUF v3 文件")
        n_tensors = take("Q")
        n_kv = take("Q")
        for _ in range(n_kv):
            skip_str()
            kind = take("I")
            if kind == 8:
                skip_str()
            elif kind == 9:
                item, count = take("I"), take("Q")
                if item == 8:
                    for _ in range(count):
                        skip_str()
                elif item in _SCALAR_BYTES:
                    f.seek(_SCALAR_BYTES[item] * count, 1)
                else:
                    raise StrataError(f"{path.name} 的文件头有不认识的数组类型 {item}")
            elif kind in _SCALAR_BYTES:
                f.seek(_SCALAR_BYTES[kind], 1)
            else:
                raise StrataError(f"{path.name} 的文件头有不认识的类型 {kind}")

        if n_tensors == 0:
            return []

        tensors: list[tuple[str, int, tuple[int, ...]]] = []
        for _ in range(n_tensors):
            name = text()
            n_dims = take("I")
            raw_dims = f.read(8 * n_dims)
            if len(raw_dims) != 8 * n_dims:
                raise StrataError(f"{path.name} 的张量表头不完整")
            shape = struct.unpack(f"<{n_dims}Q", raw_dims)
            raw_tail = f.read(12)
            if len(raw_tail) != 12:
                raise StrataError(f"{path.name} 的张量表头不完整")
            type_id, _offset = struct.unpack("<IQ", raw_tail)
            tensors.append((name, type_id, shape))
        return tensors


def _safe_gguf_tensors(path: Path) -> list[tuple[str, int, tuple[int, ...]]]:
    try:
        return _gguf_tensors(path)
    except (OSError, StrataError, struct.error):
        return []


def _non_ple_bytes(model_dir: Path) -> int:
    """估算模型（扣除 PLE 表后）的权重字节数。"""
    run_cfg = has_run_config(model_dir)
    if run_cfg is not None:
        cfg = _read_run_config_dict(run_cfg) or {}
        args = [str(a) for a in (cfg.get("args") or [])]
        if "--native" in args[:-1]:
            native = Path(args[args.index("--native") + 1])
            if not native.is_absolute():
                cwd = cfg.get("cwd")
                native = Path(cwd, native) if cwd else (model_dir / native)
            if native.is_file():
                total = native.stat().st_size
                for name, tid, shape in _safe_gguf_tensors(native):
                    if name == _PLE_TENSOR_NAME:
                        ple_b = _tensor_bytes(tid, shape) or 0
                        return max(0, total - ple_b) if total >= ple_b else total
                return total

    try:
        parts, _ = splash_backend.gguf_files(model_dir)
    except SplashError:
        parts = []
    if not parts:
        return 0

    total = sum(p.stat().st_size for p in parts)
    ple_b = 0
    for p in parts:
        for name, tid, shape in _safe_gguf_tensors(p):
            if name == _PLE_TENSOR_NAME:
                ple_b += _tensor_bytes(tid, shape) or 0
    if ple_b > 0:
        return max(0, total - ple_b) if total >= ple_b else total
    if len(parts) == 2:
        # 2 分片标准布局（ISTA-DASLab / 破甲等）：shard 1 为主体，shard 2 为 PLE 表
        return parts[0].stat().st_size
    return total


def needs_streaming(model_dir: Path, ram_gb: float | None = None) -> bool:
    """按 mac_fit 规则估算非 PLE 权重 + 12 GiB 开销是否超过本机 Metal 常驻预算。"""
    ram = float(ram_gb) if ram_gb is not None else _system_ram_gb()
    if ram <= 0:
        return False
    non_ple = _non_ple_bytes(model_dir)
    if non_ple <= 0:
        run_cfg = has_run_config(model_dir)
        if run_cfg is not None:
            cfg = _read_run_config_dict(run_cfg) or {}
            env = cfg.get("env") or {}
            if isinstance(env, dict):
                return str(env.get("STRATA_METAL_STREAM", "0")) == "1"
        return False
    need_gb = (non_ple / 1e9) + OVERHEAD_GB
    return need_gb > gpu_budget_gb(ram)


def _unquantized_precision(parts: list[Path], meta: dict[str, Any]) -> str | None:
    """若模型本体为整模型未量化 BF16/F16/F32，返回精度名；否则返回 None。"""
    all_tensors = [t for p in parts for t in _safe_gguf_tensors(p)]
    if all_tensors:
        exp_tensors = [t for t in all_tensors if "_exps." in t[0]]
        target = exp_tensors if exp_tensors else all_tensors
        has_quant = any(t[1] not in _NON_QUANT_TYPE_IDS for t in target)
        if not has_quant:
            for _, tid, _ in target:
                if tid in _FLOAT_TYPE_IDS:
                    return _FLOAT_TYPE_IDS[tid]
            return "BF16/F16/F32"
        return None
    ft = meta.get("general.file_type")
    if ft in splash_backend.FULL_PRECISION:
        return splash_backend.FULL_PRECISION[ft]
    return None


def _classify_qwen4exp(meta: dict[str, Any]) -> tuple[bool, str | None, str]:
    """区分 Qwen3.8-Flash-Next（512 专家 / >=4096 维度）与 Qwen4-35B-A3B（256 专家 / 2048 维度）。"""
    experts = meta.get("qwen4exp.expert_count")
    embd = meta.get("qwen4exp.embedding_length")
    if experts == 512 or (isinstance(embd, int) and embd >= 4096):
        return True, "Qwen3.8-Flash-Next", ""
    if experts == 256 and (embd is None or embd == 2048):
        if _find_shape_engine("q4_lite") is not None:
            return True, "Qwen4-35B-A3B", ""
        return (
            False,
            "Qwen4-35B-A3B",
            "Qwen4-35B-A3B（256 专家 / 2048 维度）需要专用 shapes/q4_lite 引擎，当前本机仅装有面向 Qwen3.8-Flash-Next 的主引擎",
        )
    detail = f"experts={experts if experts is not None else '未知'}, embedding_length={embd if embd is not None else '未知'}"
    return (
        False,
        None,
        f"Strata Mac 引擎仅支持 Qwen3.8-Flash-Next（512 专家或 embedding_length >= 4096），当前模型维度不匹配（{detail}）",
    )


def check_model_dir(model_dir: Path, ram_gb: float | None = None) -> dict[str, Any]:
    """判定 Strata Mac 引擎能否加载指定模型目录。"""
    def fail(reason: str, *, fmt: str = "", family: str | None = None,
             vision: bool = False) -> dict[str, Any]:
        return {
            "format": fmt,
            "family": family,
            "vision": vision,
            "supported": False,
            "streaming": False,
            "reason": reason,
        }

    if not installed():
        return fail(INSTALL_HINT)
    if not model_dir.is_dir():
        return fail(f"模型目录不存在：{model_dir}")
    if any(model_dir.glob("*.aria2")) or any(model_dir.glob("*.incomplete")):
        return fail("下载未完成")

    run_cfg = has_run_config(model_dir)
    if run_cfg is not None:
        cfg = _read_run_config_dict(run_cfg) or {}
        args = cfg.get("args") or []
        vision = bool(cfg.get("vision")) or ("--vision" in args)
        family = cfg.get("family") or cfg.get("model_name") or model_dir.name
        return {
            "format": "strata",
            "family": str(family),
            "vision": vision,
            "supported": True,
            "streaming": needs_streaming(model_dir, ram_gb),
            "reason": "",
        }

    if any(model_dir.glob("*.safetensors")) or (
        not any(model_dir.glob("*.gguf")) and (model_dir / "config.json").is_file()
    ):
        return fail("Strata 不支持 MLX 格式，请使用 GGUF 模型")

    try:
        parts, projector = splash_backend.gguf_files(model_dir)
    except SplashError as e:
        return fail(str(e), fmt="gguf")
    if not parts:
        return fail("目录中没有可用的 GGUF 模型文件")

    try:
        meta, _ = splash_backend.gguf_header(parts[0])
    except SplashError as e:
        return fail(str(e), fmt="gguf")

    arch = meta.get("general.architecture")
    if arch != "qwen4exp":
        return fail(
            f"Strata Mac 引擎不支持架构 {arch or '未知'}，目前仅支持 Qwen3.8-Flash-Next（qwen4exp）",
            fmt="gguf",
        )

    ok, family, arch_reason = _classify_qwen4exp(meta)
    if not ok:
        return fail(arch_reason, fmt="gguf", family=family, vision=projector is not None)

    prec = _unquantized_precision(parts, meta)
    if prec is not None:
        return fail(
            f"这是整模型未量化的 {prec} GGUF，Strata 仅支持量化模型，请换用量化版本",
            fmt="gguf",
            family=family,
            vision=projector is not None,
        )

    return {
        "format": "gguf",
        "family": family,
        "vision": projector is not None,
        "supported": True,
        "streaming": needs_streaming(model_dir, ram_gb),
        "reason": "",
    }


# ---------------------------------------------------------------------------
# prepare()：配置隔离或 GGUF repack / iq_pack
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _macos_ver_tuple() -> tuple[int, int]:
    ver = platform.mac_ver()[0] or ""
    parts = ver.split(".")[:2]
    try:
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
        if parts and parts[0]:
            return int(parts[0]), 0
    except ValueError:
        pass
    return (0, 0)


def _apply_pre26_env(env: dict[str, str]) -> None:
    mt = _macos_ver_tuple()
    if mt != (0, 0) and mt < MPP_MACOS:
        for k, v in PRE26_METAL_ENV:
            env.setdefault(k, v)


def _strata_python(term_root: Path | None) -> str:
    if term_root is not None:
        py = term_root / "python" / "bin" / "python3"
        if py.is_file():
            return str(py)
    raise StrataError("未找到 Strata 自带的 Python 运行时，无法执行模型转换")


def _tool_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_tool(cmd: list[str], label: str) -> None:
    r = subprocess.run(cmd, env=_tool_env(), capture_output=True, text=True)
    if r.returncode != 0:
        detail = ((r.stderr or r.stdout or "").strip().splitlines() or [f"退出码 {r.returncode}"])[-5:]
        raise StrataError(f"Strata {label} 失败：{' | '.join(detail)}")


def _pick_2shard_roles(parts: list[Path]) -> tuple[list[Path], list[str]]:
    t0 = _safe_gguf_tensors(parts[0])
    t1 = _safe_gguf_tensors(parts[1])
    names0 = {t[0] for t in t0}
    names1 = {t[0] for t in t1}

    if _PLE_TENSOR_NAME in names1:
        main, ple = parts[0], parts[1]
        dense_tensors = t0
    elif _PLE_TENSOR_NAME in names0:
        if "token_embd.weight" in names0:
            main, ple = parts[0], parts[0]
        else:
            main, ple = parts[1], parts[0]
        dense_tensors = t0 if main == parts[0] else t1
    else:
        main, ple = parts[0], parts[1]
        dense_tensors = t0

    # ISTA-DASLab 原版非专家密态权重为 BF16/F32/F16；破甲版或社区混合量化需 --compat-bf16
    need_compat = any(
        "_exps." not in name and name != _PLE_TENSOR_NAME and tid not in _NON_QUANT_TYPE_IDS
        and name.endswith(".weight") and any(
            k in name for k in ("hc_", "ple_", "ssm_alpha", "ssm_beta", "indexer.")
        )
        for name, tid, _ in dense_tensors
    )
    return [main, ple], (["--compat-bf16"] if need_compat else [])


def _find_ple_shard(parts: list[Path]) -> Path:
    for p in parts:
        if any(t[0] == _PLE_TENSOR_NAME for t in _safe_gguf_tensors(p)):
            return p
    return parts[-1]


def _model_quant_hint(parts: list[Path], model_dir: Path) -> str:
    text = f"{parts[0].name} {model_dir.name}".upper()
    for name in ("IQ3_S", "Q2_0", "CODER"):
        if name in text:
            return name
    return ""


def _spec_args(model_hint: str, stream: bool, use_mtp: bool) -> list[str]:
    if stream and use_mtp:
        return ["--spec", str(STREAM_SPEC)]
    if use_mtp and not stream and model_hint.upper() in SPEC3_MODELS:
        return ["--spec", "3", "--spec-min-p", SPEC3_MIN_P]
    return ["--spec", "2"]


def _local_mtp_gguf() -> Path | None:
    p = _strata_home() / "Strata-data" / "mtp" / "mtp-q2_0.gguf"
    return p if p.is_file() else None


def _repack_ready(path: Path) -> bool:
    part = path.with_name(path.name + ".part")
    lock = path.with_name(path.name + ".repack.lock")
    return path.is_file() and path.stat().st_size > 0 and not part.exists() and not lock.exists()


def _pack_ready(pack_dir: Path) -> bool:
    return (pack_dir / "native_experts.txt").is_file() and (pack_dir / "tokenizer" / "vocab.json").is_file()


def _expert_profile_path(term_root: Path | None, engine: _EnginePkg) -> Path:
    candidates = []
    if term_root is not None:
        candidates.append(term_root / "data" / "expert-profile.bin")
    candidates.append(engine.root / "metal" / "data" / "expert-profile.bin")
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def prepare(model_dir: Path, *, alias: str, port: int,
            cache_dir: Path | None = None, ram_gb: float | None = None) -> Path:
    """准备可供 `strata serve --profile <path>` 启动的运行配置 JSON 并返回其路径。"""
    if not installed():
        raise StrataError(INSTALL_HINT)
    model_dir = Path(model_dir).expanduser()
    if not model_dir.is_dir():
        raise StrataError(f"模型目录不存在：{model_dir}")
    if any(model_dir.glob("*.aria2")) or any(model_dir.glob("*.incomplete")):
        raise StrataError("下载未完成")

    base_cache = Path(cache_dir).expanduser() if cache_dir is not None else Path.home() / "Library" / "Caches" / "AxisModel"
    cfg_dir = base_cache / "strata-configs"
    cfg_hash = hashlib.sha256(f"{model_dir.resolve()}|{alias}".encode("utf-8")).hexdigest()[:12]
    out_path = cfg_dir / f"strata-{cfg_hash}.json"

    # 模式 A：目录已有 strata-*.json，拷贝并覆写本机接入参数以免污染原配置
    existing = has_run_config(model_dir)
    if existing is not None:
        raw = _read_run_config_dict(existing)
        if raw is None:
            raise StrataError(f"无效的 Strata 配置文件：{existing}")
        cfg = json.loads(json.dumps(raw))
        cfg["host"] = "127.0.0.1"
        cfg["port"] = int(port)
        cfg["model_name"] = alias
        cfg["aliases"] = [alias]
        cfg["open_browser"] = False
        cfg["api_key"] = ""
        cfg.setdefault("cwd", str(model_dir))
        cfg["log"] = str(cfg_dir / f"strata-{cfg_hash}.log")
        if "args" not in cfg or not isinstance(cfg["args"], list):
            cfg["args"] = []
        _atomic_write_json(out_path, cfg)
        return out_path

    # 模式 B：原始 GGUF 目录
    info = check_model_dir(model_dir, ram_gb=ram_gb)
    if not info["supported"]:
        raise StrataError(info["reason"] or f"Strata 不支持该模型：{model_dir.name}")

    try:
        parts, mmproj = splash_backend.gguf_files(model_dir)
    except SplashError as e:
        raise StrataError(str(e)) from e
    if not parts:
        raise StrataError(f"目录中没有可用的 GGUF 模型文件：{model_dir}")

    engine = _find_metal_engine()
    term_root = _terminal_root()
    if engine is None or term_root is None:
        raise StrataError(INSTALL_HINT)

    work_hash = hashlib.sha256(str(model_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    work_dir = base_cache / "strata-cache" / work_hash
    work_dir.mkdir(parents=True, exist_ok=True)
    strata_py = _strata_python(term_root)

    if len(parts) == 1:
        shards = [parts[0], parts[0]]
        pack_args = ["--compat-bf16"]
    elif len(parts) == 2:
        shards, pack_args = _pick_2shard_roles(parts)
    else:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", SPLIT_GGUF.sub("", parts[0].name).strip("-_")) or model_dir.name
        repack_path = work_dir / f"{slug.lower()}-metal.gguf"
        if not _repack_ready(repack_path):
            repack_tool = term_root / "metal" / "tools" / "metal_repack.py"
            _run_tool(
                [strata_py, str(repack_tool), "--shard1", str(parts[0]), "--out", str(repack_path), "--verify"],
                "metal_repack",
            )
        shards = [repack_path, _find_ple_shard(parts)]
        pack_args = ["--compat-bf16"]

    pack_dir = work_dir / "pack"
    if not _pack_ready(pack_dir):
        iq_pack_tool = term_root / "tools" / "iq_pack.py"
        _run_tool(
            [strata_py, str(iq_pack_tool), "--gguf", str(shards[0]), "--out", str(pack_dir), *pack_args],
            "iq_pack",
        )

    ram = float(ram_gb) if ram_gb is not None else _system_ram_gb()
    stream = needs_streaming(model_dir, ram_gb=ram)
    ctx = 32768 if ram < 96 else 65536
    stream_mtp_ok = (not stream) or (ram >= STREAM_MTP_FROM_GB)
    mtp_gguf = _local_mtp_gguf() if stream_mtp_ok else None
    use_mtp = mtp_gguf is not None
    rt_dir: Path | None = None
    if use_mtp and mtp_gguf is not None:
        rt_dir = mtp_gguf.parent / "rt"
        rt_dir.mkdir(parents=True, exist_ok=True)

    profile_path = _expert_profile_path(term_root, engine)
    model_hint = _model_quant_hint(parts, model_dir)
    args: list[str] = ["--pack", str(pack_dir), "--native", str(shards[0]), "--ple-gguf", str(shards[1])]
    if shards[0].name.endswith("-metal.gguf"):
        args += ["--native-dense-gguf", str(shards[0])]
    args += [
        "--expert-profile", str(profile_path),
        "--expert-cache", "64",
        "--prefill", "auto",
        *_spec_args(model_hint, stream, use_mtp),
    ]
    if stream:
        args += ["--suffix-draft", "0"]
    if use_mtp and rt_dir is not None:
        args += ["--mtp", str(rt_dir)]
    args += ["--max-context", str(ctx), "--kv", "int8", "--mmap-experts"]

    vision_cfg: dict[str, Any] | None = None
    vision_exe = engine.root / "strata-vision"
    if mmproj is not None and vision_exe.is_file():
        args.append("--vision")
        vision_cfg = {
            "exe": str(vision_exe),
            "cpu_exe": str(vision_exe),
            "mmproj": str(mmproj),
            "model": str(parts[0]),
            "gpu": True,
            "max_tokens": 1024,
        }

    env_cfg = {"STRATA_METAL_STREAM": "1" if stream else "0"}
    _apply_pre26_env(env_cfg)

    cfg: dict[str, Any] = {
        "exe": str(engine.exe),
        "args": args,
        "cwd": str(term_root),
        "tokenizer": str(pack_dir / "tokenizer"),
        "model_name": alias,
        "aliases": [alias],
        "host": "127.0.0.1",
        "port": int(port),
        "open_browser": False,
        "api_key": "",
        "backend": "metal",
        "arch": "qwen4exp",
        "env": env_cfg,
        "log": str(cfg_dir / f"strata-{cfg_hash}.log"),
        "lib_dirs": [],
    }
    if not use_mtp:
        cfg["mtp"] = False
        cfg["drafting"] = "off"
    if vision_cfg is not None:
        cfg["vision"] = vision_cfg

    _atomic_write_json(out_path, cfg)
    return out_path


# ---------------------------------------------------------------------------
# 子进程管理（与 splash_backend.Splash 对称）
# ---------------------------------------------------------------------------

class Strata:
    """Strata 推理服务子进程，接口与 splash_backend.Splash 对称。"""

    def __init__(self, port: int, cache_dir: Path | None, alias: str):
        self.port = port
        self.cache_dir = cache_dir
        self.alias = alias
        self.proc: subprocess.Popen | None = None
        self._tail: deque[str] = deque(maxlen=20)
        self._peak_bytes: int = 0

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, prepared: Path, model_id: str, timeout: float = 900) -> float:
        """检查端口未被占用后启动 `strata serve`，轮询 `/health` 直到就绪并返回耗时。"""
        self.stop()
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
        except OSError:
            pass
        else:
            raise StrataError(
                f"端口 {self.port} 已被其他进程占用，Strata 无法启动"
                f"（lsof -nP -iTCP:{self.port} -sTCP:LISTEN 可查是谁）"
            )

        strata_bin = _strata_bin()
        if strata_bin is None:
            raise StrataError(INSTALL_HINT)

        cmd = [
            str(strata_bin), "serve",
            "--profile", str(prepared),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--shutdown-timeout", "15",
            "--quiet",
            *shlex.split(os.environ.get("AXIS_STRATA_ARGS", "")),
        ]
        t0 = time.time()
        self._tail.clear()
        self._peak_bytes = 0
        self.proc = subprocess.Popen(
            cmd,
            env=dict(os.environ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

        while time.time() - t0 < timeout:
            if not self.alive:
                raise StrataError("Strata 启动失败：" + self._why())
            health = self._get("/health")
            if isinstance(health, dict) and health.get("status") == "ok" and health.get("loaded") is True:
                return time.time() - t0
            time.sleep(0.25)

        self.stop()
        raise StrataError(f"Strata 启动超时（{timeout:.0f}s）：" + self._why())

    def _why(self) -> str:
        errors = [line for line in self._tail if "error" in line.lower()]
        return " | ".join(errors or self._tail)

    def _pump(self, proc: subprocess.Popen) -> None:
        assert proc.stdout
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                self._tail.append(line)
                print(f"[strata] {line}", flush=True)

    def stop(self, timeout: float = 30) -> None:
        """优雅终止 strata 子进程：先发 SIGTERM 等待排空，超时再强制 kill。"""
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
        """拉取 Strata 的 `GET /metrics`（与 `/health` 兜底），转换为与 `Splash.status()` 同构的状态字典。"""
        if not self.alive:
            return None
        metrics = self._get("/metrics")
        health = self._get("/health") if metrics is None else None
        if metrics is None and health is None:
            return None

        engine = (metrics or {}).get("engine") or {}
        live = (metrics or {}).get("live") or {}
        hardware = (metrics or {}).get("hardware") or {}

        max_ctx = engine.get("max_context")
        if max_ctx is None and health is not None:
            max_ctx = health.get("max_context")

        raw_mem = hardware.get("gpu_mem_used")
        if raw_mem is None or raw_mem == 0:
            ram_used = hardware.get("ram_used")
            if ram_used is not None:
                raw_mem = ram_used
        current_bytes = int(raw_mem) if raw_mem is not None else 0
        if current_bytes > self._peak_bytes:
            self._peak_bytes = current_bytes

        active_requests: list[dict[str, Any]] = []
        state = live.get("state")
        has_request_fields = any(
            live.get(k) is not None for k in ("phase", "prompt_total", "prompt_tokens", "generated")
        )
        if state not in (None, "idle", "unloaded") and has_request_fields:
            active_requests.append({
                "phase": live.get("phase"),
                "prompt_tokens": live.get("prompt_total") or live.get("prompt_tokens"),
                "prompt_processed": live.get("prompt_read"),
                "generated_tokens": live.get("generated"),
            })

        return {
            "maximum_context_tokens": max_ctx,
            "memory_actual": {
                "current_bytes": current_bytes,
                "peak_bytes": self._peak_bytes,
            },
            "active_requests": active_requests,
            "thermal_state": None,
            "memory_pressure": None,
        }
