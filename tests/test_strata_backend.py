"""strata_backend 单元测试与真机 --engine mock 集成测试。"""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
from pathlib import Path
from typing import Any

import pytest

import strata_backend
from strata_backend import INSTALL_HINT, Strata, StrataError


# ---------- 测试夹具与 GGUF 构造工具 ----------

def _write_gguf(
    path: Path,
    meta: dict[str, Any],
    strings: dict[str, list[str]] | None = None,
    ints: dict[str, list[int]] | None = None,
    tensors: list[tuple[str, int, tuple[int, ...]]] | None = None,
    total_size: int | None = None,
) -> Path:
    """写一个 GGUF v3 文件（标量元数据、数组与可选张量表头），可选稀疏扩展到 total_size。"""
    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv = b""
    for k, v in meta.items():
        if isinstance(v, str):
            kv += s(k) + struct.pack("<I", 8) + s(v)
        elif isinstance(v, bool):
            kv += s(k) + struct.pack("<I?", 7, v)
        elif isinstance(v, float):
            kv += s(k) + struct.pack("<If", 6, v)
        else:
            kv += s(k) + struct.pack("<II", 4, int(v))
    for k, items in (strings or {}).items():
        kv += s(k) + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(s(i) for i in items)
    for k, items in (ints or {}).items():
        kv += s(k) + struct.pack("<IIQ", 9, 4, len(items)) + struct.pack(f"<{len(items)}I", *items)
    ts = b""
    for name, kind, extents in (tensors or []):
        ts += (
            s(name)
            + struct.pack("<I", len(extents))
            + struct.pack(f"<{len(extents)}Q", *extents)
            + struct.pack("<IQ", kind, 0)
        )
    n_kv = len(meta) + len(strings or {}) + len(ints or {})
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors or []), n_kv) + kv + ts
    with path.open("wb") as f:
        f.write(header)
        if total_size is not None and total_size > len(header):
            f.truncate(total_size)
    return path


FLASH_NEXT_META = {
    "general.architecture": "qwen4exp",
    "general.name": "Qwen3.8-Flash-Next",
    "general.file_type": 18,
    "qwen4exp.block_count": 48,
    "qwen4exp.embedding_length": 2560,
    "qwen4exp.expert_count": 512,
    "qwen4exp.expert_used_count": 8,
}

QWEN4_35B_META = {
    "general.architecture": "qwen4exp",
    "general.name": "Qwen4-35B-A3B",
    "general.file_type": 17,
    "qwen4exp.block_count": 41,
    "qwen4exp.embedding_length": 2048,
    "qwen4exp.expert_count": 256,
    "qwen4exp.expert_used_count": 8,
}


def _make_fake_strata_env(
    root: Path,
    monkeypatch,
    *,
    with_cli: bool = True,
    with_engine: bool = True,
    with_vision: bool = True,
    engine_ver: str = "0.1.73",
    cli_version: str = "0.2.28",
) -> dict[str, Path]:
    """在 tmp_path 里搭一套可隔离测试的 Strata 环境并通过环境变量注入。"""
    home = root / "strata_home"
    term = home / "terminal" / "current"
    (term / "bin").mkdir(parents=True)
    (term / "python" / "bin").mkdir(parents=True)
    (term / "tools").mkdir(parents=True)
    (term / "metal" / "tools").mkdir(parents=True)
    (term / "data").mkdir(parents=True)

    (term / "VERSION").write_text("0.1.75.2\n", encoding="utf-8")
    (term / "tools" / "iq_pack.py").write_text("# mock iq_pack\n", encoding="utf-8")
    (term / "metal" / "tools" / "metal_repack.py").write_text("# mock repack\n", encoding="utf-8")
    (term / "data" / "expert-profile.bin").write_bytes(b"STRP")

    py = term / "python" / "bin" / "python3"
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)

    cli = term / "bin" / "strata"
    if with_cli:
        cli.write_text(f"#!/bin/sh\necho 'strata {cli_version} (build 0.1.75.2)'\n", encoding="utf-8")
        cli.chmod(0o755)
        monkeypatch.setenv("STRATA_BIN", str(cli))
    else:
        monkeypatch.setenv("STRATA_BIN", str(root / "missing_strata_bin"))

    comp = home / "components"
    eng_dir = comp / "engine" / f"{engine_ver}-macos-arm64-metal"
    if with_engine:
        eng_dir.mkdir(parents=True)
        exe = eng_dir / "strata"
        exe.write_bytes(b"#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        (eng_dir / "engine-component.json").write_text(json.dumps({
            "schema_version": 2,
            "id": "strata-engine",
            "name": "strata-engine",
            "version": engine_ver,
            "platform": "macos-arm64",
            "backend": "metal",
            "entrypoint": "strata",
            "archs": ["metal"],
            "build_id": "test",
            "files": [{"path": "strata", "sha256": "0" * 64, "bytes": 1}],
        }), encoding="utf-8")
        if with_vision:
            vis = eng_dir / "strata-vision"
            vis.write_bytes(b"")
            vis.chmod(0o755)
    else:
        comp.mkdir(parents=True)

    monkeypatch.setenv("STRATA_HOME", str(home))
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(comp))
    return {"home": home, "term": term, "cli": cli, "comp": comp, "eng": eng_dir, "py": py}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http(port: int, method: str, path: str, body: dict[str, Any] | None = None,
          timeout: float = 30) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    try:
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
    finally:
        conn.close()


# ---------- 1. 安装检测与版本 ----------

def test_installed_and_version_env_overrides(tmp_path, monkeypatch):
    env = _make_fake_strata_env(tmp_path, monkeypatch, cli_version="0.2.28")
    assert strata_backend.installed() is True
    assert strata_backend.version() == "0.2.28"

    # 缺少 CLI
    monkeypatch.setenv("STRATA_BIN", str(tmp_path / "nonexistent-strata"))
    assert strata_backend.installed() is False
    assert strata_backend.version() == ""

    # CLI 存在但缺少 macos-arm64-metal 组件
    monkeypatch.setenv("STRATA_BIN", str(env["cli"]))
    empty_comp = tmp_path / "empty_comp"
    empty_comp.mkdir()
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(empty_comp))
    assert strata_backend.installed() is False
    assert strata_backend.version() == ""

    # 仅装有 linux-x86_64-cuda 组件也不算可用 Mac Metal 引擎
    cuda_dir = empty_comp / "engine" / "0.1.73-linux-x86_64-cuda"
    cuda_dir.mkdir(parents=True)
    (cuda_dir / "strata").write_bytes(b"")
    (cuda_dir / "engine-component.json").write_text(json.dumps({
        "id": "strata-engine",
        "version": "0.1.73",
        "platform": "linux-x86_64",
        "backend": "cuda",
        "entrypoint": "strata",
    }))
    assert strata_backend.installed() is False

    # STRATA_HOME 指向空目录（且未设 STRATA_BIN/STRATA_COMPONENTS_DIR）应不越界回退到全局安装
    monkeypatch.delenv("STRATA_BIN", raising=False)
    monkeypatch.delenv("STRATA_COMPONENTS_DIR", raising=False)
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("STRATA_HOME", str(empty_home))
    assert strata_backend.installed() is False
    assert strata_backend.version() == ""


# ---------- 2. has_run_config ----------

def test_has_run_config(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    assert strata_backend.has_run_config(tmp_path / "missing") is None
    assert strata_backend.has_run_config(d) is None

    # 忽略 shared-settings 与缺字段的不合法 json
    (d / "strata-model.shared-settings.json").write_text(json.dumps({"exe": "/x", "tokenizer": "/t"}))
    (d / "strata-shared-settings.json").write_text(json.dumps({"exe": "/x", "tokenizer": "/t"}))
    (d / "strata-bad1.json").write_text("{broken json")
    (d / "strata-bad2.json").write_text(json.dumps({"exe": "/x"}))  # 缺 tokenizer
    (d / "strata-bad3.json").write_text(json.dumps({"exe": "/x", "tokenizer": "/t", "args": "bad"}))
    assert strata_backend.has_run_config(d) is None

    valid = d / "strata-qwen3.8-flash-next-iq3_s.json"
    valid.write_text(json.dumps({
        "exe": "component:strata-engine",
        "tokenizer": "/tmp/pack/tokenizer",
        "args": ["--pack", "/tmp/pack"],
    }))
    assert strata_backend.has_run_config(d) == valid


# ---------- 3. needs_streaming ----------

def test_needs_streaming_128gb_rules(tmp_path):
    # 128 GB Mac 上：IQ3_S 约 55 GB（+ 28.8 GB PLE 在 shard 2）不流式
    d_iq3 = tmp_path / "IQ3_S"
    d_iq3.mkdir()
    _write_gguf(d_iq3 / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                FLASH_NEXT_META, total_size=55 * 10**9)
    _write_gguf(d_iq3 / "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
                tensors=[("per_layer_token_embd.weight", 20, (51200, 1024000))],
                total_size=28_800_000_000)
    assert strata_backend.needs_streaming(d_iq3, ram_gb=128.0) is False
    # 同样的 55 GB 在 64 GB Mac 上超出预算，应流式
    assert strata_backend.needs_streaming(d_iq3, ram_gb=64.0) is True

    # 128 GB Mac 上：UD-Q4_K_XL 非 PLE 82.6 GB 仍可常驻（82.6 + 12.885 = 95.485 <= 96.207）
    d_q4 = tmp_path / "UD-Q4_K_XL"
    d_q4.mkdir()
    _write_gguf(d_q4 / "Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf",
                FLASH_NEXT_META, total_size=82_600_000_000)
    assert strata_backend.needs_streaming(d_q4, ram_gb=128.0) is False

    # 128 GB Mac 上：UD-Q5_K_XL 非 PLE 104 GB 超出 96.2 GB 预算 -> 需要流式
    d_q5 = tmp_path / "UD-Q5_K_XL"
    d_q5.mkdir()
    # 6 分片布局：总大小 158.3 GB，其中 shard 3 含 Q8_0 PLE 张量（约 54.4 GB），非 PLE 约 103.9 GB
    # 51,200,000,000 个元素 * 34 / 32 = 54,400,000,000 bytes
    _write_gguf(d_q5 / "M-00001-of-00006.gguf", FLASH_NEXT_META, total_size=10_946_618)
    _write_gguf(d_q5 / "M-00002-of-00006.gguf", {}, total_size=682_434_912)
    _write_gguf(d_q5 / "M-00003-of-00006.gguf", {},
                tensors=[("per_layer_token_embd.weight", 8, (1280, 40_000_000))],
                total_size=54_400_261_312)
    _write_gguf(d_q5 / "M-00004-of-00006.gguf", {}, total_size=49_990_245_824)
    _write_gguf(d_q5 / "M-00005-of-00006.gguf", {}, total_size=49_882_416_192)
    _write_gguf(d_q5 / "M-00006-of-00006.gguf", {}, total_size=3_320_101_792)
    assert strata_backend.needs_streaming(d_q5, ram_gb=128.0) is True

    # 单文件 Gyro-S：总大小 58.5 GB，内嵌 IQ4_NL PLE（28.8 GB = 51,200,000,000 * 18 / 32），非 PLE 仅 29.7 GB
    d_gyro = tmp_path / "Gyro-S"
    d_gyro.mkdir()
    _write_gguf(d_gyro / "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf",
                FLASH_NEXT_META,
                tensors=[("per_layer_token_embd.weight", 20, (1280, 40_000_000))],
                total_size=58_500_000_000)
    assert strata_backend.needs_streaming(d_gyro, ram_gb=128.0) is False
    assert strata_backend.needs_streaming(d_gyro, ram_gb=32.0) is True


# ---------- 4. check_model_dir ----------

def test_check_model_dir_rules(tmp_path, monkeypatch):
    # 1. 未安装 Strata 时返回 INSTALL_HINT
    monkeypatch.setenv("STRATA_BIN", str(tmp_path / "no-strata"))
    monkeypatch.setenv("STRATA_COMPONENTS_DIR", str(tmp_path / "no-comp"))
    d = tmp_path / "flash-next"
    d.mkdir()
    _write_gguf(d / "Flash-Next-IQ3_S.gguf", FLASH_NEXT_META)
    res = strata_backend.check_model_dir(d, ram_gb=128.0)
    assert res["supported"] is False
    assert res["reason"] == INSTALL_HINT

    # 搭好完整环境继续后续规则测试
    env = _make_fake_strata_env(tmp_path, monkeypatch)

    # 2. 未完成下载 (.aria2 / .incomplete)
    d_dl = tmp_path / "downloading"
    d_dl.mkdir()
    _write_gguf(d_dl / "m.gguf", FLASH_NEXT_META)
    (d_dl / "m.gguf.aria2").write_bytes(b"")
    r_dl = strata_backend.check_model_dir(d_dl)
    assert r_dl["supported"] is False and r_dl["reason"] == "下载未完成"

    d_inc = tmp_path / "incomplete"
    d_inc.mkdir()
    (d_inc / "weights.gguf.incomplete").write_bytes(b"")
    r_inc = strata_backend.check_model_dir(d_inc)
    assert r_inc["supported"] is False and r_inc["reason"] == "下载未完成"

    # 3. 已有合法 strata-*.json（含 vision 与 streaming 检查）
    d_cfg = tmp_path / "preconfigured"
    d_cfg.mkdir()
    native_stream = tmp_path / "stream-metal.gguf"
    _write_gguf(native_stream, FLASH_NEXT_META, total_size=104 * 10**9)
    (d_cfg / "strata-custom.json").write_text(json.dumps({
        "exe": str(env["eng"] / "strata"),
        "tokenizer": str(tmp_path),
        "family": "Qwen3.8-Flash-Next",
        "vision": {"exe": "strata-vision"},
        "args": ["--native", str(native_stream)],
    }))
    r_cfg = strata_backend.check_model_dir(d_cfg, ram_gb=128.0)
    assert r_cfg == {
        "format": "strata",
        "family": "Qwen3.8-Flash-Next",
        "vision": True,
        "supported": True,
        "streaming": True,
        "reason": "",
    }

    # 4. MLX (safetensors) 拒绝
    d_mlx = tmp_path / "mlx-model"
    d_mlx.mkdir()
    (d_mlx / "config.json").write_text("{}")
    (d_mlx / "model.safetensors").write_bytes(b"x")
    r_mlx = strata_backend.check_model_dir(d_mlx)
    assert r_mlx["supported"] is False and "MLX" in r_mlx["reason"]

    # 5a. Qwen3.8-Flash-Next (512 专家 + mmproj) 通过
    d_fn = tmp_path / "Flash-Next-IQ3_S"
    d_fn.mkdir()
    _write_gguf(d_fn / "Flash-Next-IQ3_S-00001-of-00002.gguf", FLASH_NEXT_META,
                tensors=[("blk.0.ffn_gate_exps.weight", 21, (256, 256))],
                total_size=54_800_000_000)
    _write_gguf(d_fn / "Flash-Next-IQ3_S-00002-of-00002.gguf", FLASH_NEXT_META,
                tensors=[("per_layer_token_embd.weight", 20, (1280, 40_000_000))],
                total_size=28_800_000_000)
    (d_fn / "mmproj-BF16.gguf").write_bytes(b"GGUF")
    (d_fn / "Flash-Next-LoRA.gguf").write_bytes(b"ignored")
    r_fn = strata_backend.check_model_dir(d_fn, ram_gb=128.0)
    assert r_fn == {
        "format": "gguf",
        "family": "Qwen3.8-Flash-Next",
        "vision": True,
        "supported": True,
        "streaming": False,
        "reason": "",
    }

    # 5b. embedding_length >= 4096 的 qwen4exp 也识别为 Flash-Next
    d_4096 = tmp_path / "Flash-Next-4096"
    d_4096.mkdir()
    _write_gguf(d_4096 / "m.gguf", {
        "general.architecture": "qwen4exp",
        "general.file_type": 18,
        "qwen4exp.embedding_length": 4096,
    })
    r_4096 = strata_backend.check_model_dir(d_4096, ram_gb=128.0)
    assert r_4096["supported"] is True and r_4096["family"] == "Qwen3.8-Flash-Next"

    # 5c. Qwen4-35B-A3B（256 专家 / 2048 维度）在未装 shapes/q4_lite 时必须拒绝
    d_q4_35b = tmp_path / "Qwen4-35B-A3B"
    d_q4_35b.mkdir()
    _write_gguf(d_q4_35b / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf", QWEN4_35B_META)
    r_q4 = strata_backend.check_model_dir(d_q4_35b, ram_gb=128.0)
    assert r_q4["supported"] is False
    assert "q4_lite" in r_q4["reason"] or "256" in r_q4["reason"]

    # 若后续装了 shapes/q4_lite Metal 引擎组件，再扩展放行
    q4_shape_dir = env["comp"] / "shapes" / "q4_lite" / "engine" / "0.1.74-macos-arm64-metal"
    q4_shape_dir.mkdir(parents=True)
    (q4_shape_dir / "strata").write_bytes(b"")
    (q4_shape_dir / "engine-component.json").write_text(json.dumps({
        "id": "strata-q4-lite",
        "version": "0.1.74",
        "platform": "macos-arm64",
        "backend": "metal",
        "shape": "q4_lite",
        "entrypoint": "strata",
    }))
    r_q4_ext = strata_backend.check_model_dir(d_q4_35b, ram_gb=128.0)
    assert r_q4_ext["supported"] is True and r_q4_ext["family"] == "Qwen4-35B-A3B"

    # 5d. 非 qwen4exp 架构拒绝
    d_other = tmp_path / "qwen35-dir"
    d_other.mkdir()
    _write_gguf(d_other / "qwen35.gguf", {"general.architecture": "qwen35", "general.file_type": 15})
    r_other = strata_backend.check_model_dir(d_other)
    assert r_other["supported"] is False and "qwen35" in r_other["reason"]

    # 5e. 整模型未量化 BF16 / F16 / F32 拒绝（包括 header file_type 或纯 BF16 张量）
    d_bf16 = tmp_path / "bf16-file-type"
    d_bf16.mkdir()
    _write_gguf(d_bf16 / "m.gguf", dict(FLASH_NEXT_META, **{"general.file_type": 32}))
    r_bf16 = strata_backend.check_model_dir(d_bf16)
    assert r_bf16["supported"] is False and "BF16" in r_bf16["reason"]

    d_f16_tensors = tmp_path / "f16-tensors"
    d_f16_tensors.mkdir()
    _write_gguf(d_f16_tensors / "m.gguf", FLASH_NEXT_META,
                tensors=[("blk.0.ffn_gate_exps.weight", 1, (64, 64))])
    r_f16 = strata_backend.check_model_dir(d_f16_tensors)
    assert r_f16["supported"] is False and "F16" in r_f16["reason"]

    # 5f. 分片缺失与多模型混放应优雅返回 supported=False，不向外抛异常
    d_split_missing = tmp_path / "missing-shard"
    d_split_missing.mkdir()
    _write_gguf(d_split_missing / "M-00001-of-00003.gguf", FLASH_NEXT_META)
    r_miss = strata_backend.check_model_dir(d_split_missing)
    assert r_miss["supported"] is False and "分片不全" in r_miss["reason"]

    d_multi = tmp_path / "multi-gguf"
    d_multi.mkdir()
    _write_gguf(d_multi / "A.gguf", FLASH_NEXT_META)
    _write_gguf(d_multi / "B.gguf", FLASH_NEXT_META)
    r_multi = strata_backend.check_model_dir(d_multi)
    assert r_multi["supported"] is False and "2 个 GGUF" in r_multi["reason"]


# ---------- 5. prepare() ----------

def test_prepare_mode_a_existing_config_isolation(tmp_path, monkeypatch):
    _make_fake_strata_env(tmp_path, monkeypatch)
    d = tmp_path / "ready-model"
    d.mkdir()
    orig = {
        "exe": "/opt/strata/strata",
        "tokenizer": "/opt/strata/tok",
        "args": ["--pack", "/opt/strata/pack"],
        "host": "0.0.0.0",
        "port": 8080,
        "model_name": "original-name",
        "aliases": ["old1", "old2"],
        "open_browser": True,
        "api_key": "secret-key",
        "extra_keep": "preserved",
    }
    src_path = d / "strata-qwen3.8-flash-next.json"
    src_path.write_text(json.dumps(orig))

    cache = tmp_path / "axis-cache"
    out = strata_backend.prepare(d, alias="axis_model", port=12345, cache_dir=cache)
    assert out.parent == cache / "strata-configs"
    assert out.name.startswith("strata-") and out.suffix == ".json"

    # 原配置不能被污染
    assert json.loads(src_path.read_text()) == orig

    # 隔离配置覆写必需字段并保留其余参数
    cfg = json.loads(out.read_text())
    assert cfg["host"] == "127.0.0.1"
    assert cfg["port"] == 12345
    assert cfg["model_name"] == "axis_model"
    assert cfg["aliases"] == ["axis_model"]
    assert cfg["open_browser"] is False
    assert cfg["api_key"] == ""
    assert cfg["extra_keep"] == "preserved"
    assert cfg["args"] == ["--pack", "/opt/strata/pack"]


def test_prepare_mode_b_sharding_mtp_vision_and_reuse(tmp_path, monkeypatch):
    env = _make_fake_strata_env(tmp_path, monkeypatch, with_vision=True)
    calls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        script = Path(cmd[1]).name
        if script == "metal_repack.py":
            out_file = Path(cmd[cmd.index("--out") + 1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            _write_gguf(out_file, FLASH_NEXT_META, total_size=1024)
        elif script == "iq_pack.py":
            pack_dir = Path(cmd[cmd.index("--out") + 1])
            (pack_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
            (pack_dir / "native_experts.txt").write_text("ok\n")
            (pack_dir / "tokenizer" / "vocab.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(strata_backend.subprocess, "run", fake_run)
    # 模拟 macOS 26.x：不加 PRE26_METAL_ENV
    monkeypatch.setattr(strata_backend.platform, "mac_ver", lambda: ("26.6.2", ("", "", ""), ""))

    # Case 1: 单文件 Gyro + mmproj + 无本地 MTP
    d_gyro = tmp_path / "Gyro-S"
    d_gyro.mkdir()
    gyro_file = _write_gguf(d_gyro / "Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf", FLASH_NEXT_META,
                            tensors=[("blk.0.ffn_gate_exps.weight", 145, (128, 128))])
    mmproj = d_gyro / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"GGUF")

    cache = tmp_path / "cache1"
    cfg_path = strata_backend.prepare(d_gyro, alias="axis_model", port=22334, cache_dir=cache, ram_gb=128.0)
    assert len(calls) == 1
    assert Path(calls[0][1]).name == "iq_pack.py"
    assert "--compat-bf16" in calls[0]
    cfg = json.loads(cfg_path.read_text())
    args = cfg["args"]
    assert args[args.index("--native") + 1] == str(gyro_file)
    assert args[args.index("--ple-gguf") + 1] == str(gyro_file)
    assert "--native-dense-gguf" not in args
    assert "--kv" in args and args[args.index("--kv") + 1] == "int8"
    assert "--expert-cache" in args and args[args.index("--expert-cache") + 1] == "64"
    assert "--prefill" in args and args[args.index("--prefill") + 1] == "auto"
    assert "--max-context" in args and args[args.index("--max-context") + 1] == "65536"
    assert "--mmap-experts" in args
    assert "--mtp" not in args  # 未下载 5 GB MTP，绝不自动下载也不加 --mtp
    assert "--vision" in args
    assert cfg["vision"]["exe"] == str(env["eng"] / "strata-vision")
    assert cfg["vision"]["mmproj"] == str(mmproj)
    assert cfg["env"] == {"STRATA_METAL_STREAM": "0"}

    # Case 2: 2 分片（故意将 PLE 放在第 1 片、主体放在第 2 片以验证张量识别）+ 本地 MTP + IQ3_S + macOS 15.x
    calls.clear()
    mtp_file = env["home"] / "Strata-data" / "mtp" / "mtp-q2_0.gguf"
    mtp_file.parent.mkdir(parents=True)
    mtp_file.write_bytes(b"GGUF")
    monkeypatch.setattr(strata_backend.platform, "mac_ver", lambda: ("15.4", ("", "", ""), ""))

    d_2sh = tmp_path / "IQ3_S-2shard"
    d_2sh.mkdir()
    p1 = _write_gguf(d_2sh / "M-IQ3_S-00001-of-00002.gguf", FLASH_NEXT_META,
                     tensors=[("per_layer_token_embd.weight", 20, (32, 32))])
    p2 = _write_gguf(d_2sh / "M-IQ3_S-00002-of-00002.gguf", FLASH_NEXT_META,
                     tensors=[("blk.0.ffn_gate_exps.weight", 21, (256, 256))])
    cfg2 = json.loads(
        strata_backend.prepare(d_2sh, alias="axis_model", port=22335, cache_dir=cache, ram_gb=128.0).read_text()
    )
    assert "--compat-bf16" not in calls[0]
    a2 = cfg2["args"]
    assert a2[a2.index("--native") + 1] == str(p2)
    assert a2[a2.index("--ple-gguf") + 1] == str(p1)
    assert a2[a2.index("--mtp") + 1] == str(mtp_file.parent / "rt")
    assert "--spec" in a2 and a2[a2.index("--spec") + 1] == "3"
    assert "--spec-min-p" in a2 and a2[a2.index("--spec-min-p") + 1] == "0.5"
    assert cfg2["env"]["STRATA_METAL_PROMPT"] == "window"
    assert cfg2["env"]["STRATA_METAL_PROMPT_GEMM"] == "0"
    assert cfg2["env"]["COOP_K4"] == "0"
    assert "--vision" not in a2 and "vision" not in cfg2

    # Case 2b: 2 分片破甲版/混合量化密态层（hc_attn_down 为 Q8_0=8）应自动补 --compat-bf16
    calls.clear()
    d_2sh_compat = tmp_path / "Pojia-2shard"
    d_2sh_compat.mkdir()
    _write_gguf(d_2sh_compat / "M-00001-of-00002.gguf", FLASH_NEXT_META,
                tensors=[("blk.0.hc_attn_down.weight", 8, (64, 64)),
                         ("blk.0.ffn_gate_exps.weight", 21, (256, 256))])
    _write_gguf(d_2sh_compat / "M-00002-of-00002.gguf", FLASH_NEXT_META,
                tensors=[("per_layer_token_embd.weight", 20, (32, 32))])
    strata_backend.prepare(d_2sh_compat, alias="axis_model", port=22339, cache_dir=cache, ram_gb=128.0)
    assert "--compat-bf16" in calls[0]

    # Case 3: >2 分片 Unsloth（触发 repack + iq_pack；二次调用完全复用不重复执行）+ 流式
    calls.clear()
    d_unsloth = tmp_path / "Unsloth-UD-Q5_K_XL"
    d_unsloth.mkdir()
    u1 = _write_gguf(d_unsloth / "Flash-UD-Q5_K_XL-00001-of-00004.gguf", FLASH_NEXT_META, total_size=10**7)
    _write_gguf(d_unsloth / "Flash-UD-Q5_K_XL-00002-of-00004.gguf", {}, total_size=50 * 10**9)
    u3 = _write_gguf(d_unsloth / "Flash-UD-Q5_K_XL-00003-of-00004.gguf", {},
                     tensors=[("per_layer_token_embd.weight", 8, (1280, 40_000_000))],
                     total_size=54_400_000_000)
    _write_gguf(d_unsloth / "Flash-UD-Q5_K_XL-00004-of-00004.gguf", {}, total_size=54 * 10**9)

    cfg3_path = strata_backend.prepare(d_unsloth, alias="axis_model", port=22336, cache_dir=cache, ram_gb=128.0)
    assert len(calls) == 2
    assert Path(calls[0][1]).name == "metal_repack.py"
    assert calls[0][calls[0].index("--shard1") + 1] == str(u1)
    assert "--verify" in calls[0]
    assert Path(calls[1][1]).name == "iq_pack.py"
    assert "--compat-bf16" in calls[1]
    cfg3 = json.loads(cfg3_path.read_text())
    a3 = cfg3["args"]
    repack_out = a3[a3.index("--native") + 1]
    assert repack_out.endswith("-metal.gguf")
    assert a3[a3.index("--native-dense-gguf") + 1] == repack_out
    assert a3[a3.index("--ple-gguf") + 1] == str(u3)
    assert cfg3["env"]["STRATA_METAL_STREAM"] == "1"
    assert "--suffix-draft" in a3 and a3[a3.index("--suffix-draft") + 1] == "0"
    assert "--spec" in a3 and a3[a3.index("--spec") + 1] == "3"  # 128 GB >= STREAM_MTP_FROM_GB 允许流式带 MTP

    # 再次 prepare：repack 与 pack 均已就绪，应跳过子进程工具调用
    calls.clear()
    strata_backend.prepare(d_unsloth, alias="axis_model", port=22337, cache_dir=cache, ram_gb=64.0)
    assert calls == []
    # 64 GB 下 stream_mtp=False 且 context=32768
    cfg3_64 = json.loads(cfg3_path.read_text())
    assert "--mtp" not in cfg3_64["args"]
    assert cfg3_64["args"][cfg3_64["args"].index("--max-context") + 1] == "32768"


def test_prepare_without_vision_binary_omits_vision_block(tmp_path, monkeypatch):
    _make_fake_strata_env(tmp_path, monkeypatch, with_vision=False)
    monkeypatch.setattr(
        strata_backend.subprocess,
        "run",
        lambda cmd, *a, **kw: (
            (Path(cmd[cmd.index("--out") + 1]) / "tokenizer").mkdir(parents=True, exist_ok=True),
            (Path(cmd[cmd.index("--out") + 1]) / "native_experts.txt").write_text("ok"),
            (Path(cmd[cmd.index("--out") + 1]) / "tokenizer" / "vocab.json").write_text("{}"),
            subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
        )[-1],
    )
    d = tmp_path / "fn-no-vis-bin"
    d.mkdir()
    _write_gguf(d / "Flash-Next.gguf", FLASH_NEXT_META)
    (d / "mmproj-BF16.gguf").write_bytes(b"GGUF")
    cfg = json.loads(strata_backend.prepare(d, alias="a", port=22338, cache_dir=tmp_path / "c", ram_gb=128.0).read_text())
    assert "--vision" not in cfg["args"]
    assert "vision" not in cfg


# ---------- 6. Strata 进程控制与 /metrics -> status() 映射 ----------

class _FakeAliveProc:
    def poll(self):
        return None


def test_strata_status_mapping_and_peak_tracking(monkeypatch):
    s = Strata(port=19999, cache_dir=None, alias="axis_model")
    assert s.status() is None

    s.proc = _FakeAliveProc()  # type: ignore[assignment]
    samples = [
        # 1. 空闲态，带 GPU 内存计数
        {
            "engine": {"model": "axis_model", "max_context": 65536},
            "live": {"state": "idle", "phase": None, "prompt_tokens": None,
                     "prompt_read": None, "prompt_total": None, "generated": None},
            "hardware": {"gpu_mem_used": 48_000_000_000, "ram_used": 60_000_000_000},
        },
        # 2. reading 活跃态，内存升高（gpu_mem_used=None 时兜底取 ram_used）
        {
            "engine": {"model": "axis_model", "max_context": 65536},
            "live": {"state": "reading", "phase": "prefill", "prompt_tokens": 2000,
                     "prompt_total": 4096, "prompt_read": 1024, "generated": 0},
            "hardware": {"gpu_mem_used": None, "ram_used": 72_000_000_000},
        },
        # 3. 回落后 peak_bytes 应保持历史峰值 72 GB
        {
            "engine": {"model": "axis_model", "max_context": 65536},
            "live": {"state": "generating", "phase": "decode", "prompt_tokens": 4096,
                     "prompt_total": None, "prompt_read": 4096, "generated": 88},
            "hardware": {"gpu_mem_used": 50_000_000_000, "ram_used": 55_000_000_000},
        },
    ]
    monkeypatch.setattr(s, "_get", lambda path: samples.pop(0) if path == "/metrics" else None)

    st1 = s.status()
    assert st1 == {
        "maximum_context_tokens": 65536,
        "memory_actual": {"current_bytes": 48_000_000_000, "peak_bytes": 48_000_000_000},
        "active_requests": [],
        "thermal_state": None,
        "memory_pressure": None,
    }

    st2 = s.status()
    assert st2 == {
        "maximum_context_tokens": 65536,
        "memory_actual": {"current_bytes": 72_000_000_000, "peak_bytes": 72_000_000_000},
        "active_requests": [{
            "phase": "prefill",
            "prompt_tokens": 4096,
            "prompt_processed": 1024,
            "generated_tokens": 0,
        }],
        "thermal_state": None,
        "memory_pressure": None,
    }

    st3 = s.status()
    assert st3["memory_actual"] == {"current_bytes": 50_000_000_000, "peak_bytes": 72_000_000_000}
    assert st3["active_requests"] == [{
        "phase": "decode",
        "prompt_tokens": 4096,
        "prompt_processed": 4096,
        "generated_tokens": 88,
    }]

    # /metrics 暂不可用时由 /health 兜底上下文上限
    monkeypatch.setattr(s, "_get", lambda path: {"status": "ok", "max_context": 32768} if path == "/health" else None)
    st_fb = s.status()
    assert st_fb is not None and st_fb["maximum_context_tokens"] == 32768


def test_strata_refuses_occupied_port(monkeypatch):
    popen_called = []
    monkeypatch.setattr(strata_backend.subprocess, "Popen", lambda *a, **k: popen_called.append(1))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        with pytest.raises(StrataError, match="已被其他进程占用"):
            Strata(port, None, "axis_model").start(Path("/tmp/p.json"), "m")
    assert not popen_called


def test_strata_start_early_exit_reports_error_tail(tmp_path, monkeypatch):
    fake_cli = tmp_path / "fake-strata"
    fake_cli.write_text("#!/bin/sh\necho 'warn: startup'\necho 'error: model load failed' >&2\nexit 2\n")
    fake_cli.chmod(0o755)
    monkeypatch.setenv("STRATA_BIN", str(fake_cli))
    s = Strata(_free_port(), None, "axis_model")
    with pytest.raises(StrataError, match="error: model load failed"):
        s.start(tmp_path / "cfg.json", "m", timeout=5)
    assert s.alive is False


def test_prepare_default_cache_dir_uses_library_caches(tmp_path, monkeypatch):
    _make_fake_strata_env(tmp_path, monkeypatch)
    fake_home = tmp_path / "user_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    d = tmp_path / "cfg-model"
    d.mkdir()
    (d / "strata-m.json").write_text(json.dumps({"exe": "/x", "tokenizer": "/t", "args": []}))
    out = strata_backend.prepare(d, alias="axis_model", port=22340, cache_dir=None)
    assert out.parent == fake_home / "Library" / "Caches" / "AxisModel" / "strata-configs"
    assert out.is_file()


# ---------- 7. 真机 --engine mock 集成测试 ----------

def _write_minimal_tokenizer(tok_dir: Path) -> None:
    """为真机 --engine mock 测试写一套合法的 GPT-2 字节级词表目录。"""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_chars = [chr(c) for _, c in sorted(zip(bs, cs))]
    tokens = byte_chars + ["hi", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    types = [1] * (len(byte_chars) + 1) + [3, 3, 3]
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (tok_dir / "merges.txt").write_text("h i", encoding="utf-8")
    (tok_dir / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (tok_dir / "tokenizer.json").write_text(json.dumps({
        "model": "gpt2",
        "pre": "qwen35",
        "vocab_size": len(tokens),
        "n_merges": 1,
        "special_ids": {"eot": 257, "im_start": 258, "im_end": 259},
    }), encoding="utf-8")


def test_strata_live_mock_serve_roundtrip(tmp_path, monkeypatch):
    """利用本机真实 strata CLI + `--engine mock` 起停服务并验证核心 HTTP 路由。"""
    if not strata_backend.installed():
        pytest.skip("本机未安装 strata 与 macos-arm64-metal 组件，跳过真机 mock 集成测试")

    monkeypatch.setenv("AXIS_STRATA_ARGS", "--engine mock")

    # 通过 prepare() 生成标准运行配置（mock iq_pack 产出可被 serve 加载的最小词表与 pack 骨架）
    model_dir = tmp_path / "Flash-Next-IQ3_S"
    model_dir.mkdir()
    _write_gguf(model_dir / "Flash-Next-IQ3_S-00001-of-00002.gguf", FLASH_NEXT_META)
    _write_gguf(model_dir / "Flash-Next-IQ3_S-00002-of-00002.gguf", FLASH_NEXT_META)

    real_run = subprocess.run

    def _mock_tools_run(cmd, *a, **kw):
        if len(cmd) > 1 and Path(cmd[1]).name == "iq_pack.py":
            pack_dir = Path(cmd[cmd.index("--out") + 1])
            pack_dir.mkdir(parents=True, exist_ok=True)
            (pack_dir / "native_experts.txt").write_text("ok\n")
            _write_minimal_tokenizer(pack_dir / "tokenizer")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(strata_backend.subprocess, "run", _mock_tools_run)

    port = _free_port()
    cache = tmp_path / "cache"
    prepared = strata_backend.prepare(model_dir, alias="axis_model", port=port, cache_dir=cache, ram_gb=128.0)

    runner = Strata(port=port, cache_dir=cache, alias="axis_model")
    try:
        elapsed = runner.start(prepared, "live-mock", timeout=30)
        assert elapsed >= 0
        assert runner.alive is True

        st = runner.status()
        assert st is not None
        assert st["maximum_context_tokens"] == 32768  # --engine mock 的固定上下文
        assert st["memory_actual"]["current_bytes"] >= 0
        assert st["memory_actual"]["peak_bytes"] >= st["memory_actual"]["current_bytes"]
        assert st["active_requests"] == []
        assert st["thermal_state"] is None and st["memory_pressure"] is None

        # OpenAI /v1/chat/completions
        code, chat = _http(port, "POST", "/v1/chat/completions", {
            "model": "axis_model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
            "stream": False,
        })
        assert code == 200
        assert chat.get("choices") and chat["choices"][0]["message"]["content"]

        # Anthropic /v1/messages
        code, msg = _http(port, "POST", "/v1/messages", {
            "model": "axis_model",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert code == 200
        blocks = msg.get("content") or []
        assert any(b.get("type") == "text" and b.get("text") for b in blocks)

        # Anthropic /v1/messages/count_tokens
        code, cnt = _http(port, "POST", "/v1/messages/count_tokens", {
            "model": "axis_model",
            "messages": [{"role": "user", "content": "hello world"}],
        })
        assert code == 200
        assert isinstance(cnt.get("input_tokens"), int) and cnt["input_tokens"] > 0
    finally:
        runner.stop(timeout=15)

    assert runner.alive is False
    # 确认端口已释放
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", port)) != 0
