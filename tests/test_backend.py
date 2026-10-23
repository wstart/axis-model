"""模型管理的行为测试：下载、识别、加载与切换模型，以及 splash 子进程的生命周期。

splash 的模型检查、准备与子进程用假的顶替（fake_engine），GGUF 文件头用标准库现写。
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend
import hfgrab
import hub
import server
import splash_backend
from conftest import request
from splash_backend import SplashError


# ---------- 公共设施 ----------

def make_model(root: Path, name: str, config: dict | None = None) -> Path:
    """一个看起来像 MLX 模型的目录（config.json + 一个权重文件）。"""
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config or {}))
    (d / "model.safetensors").write_bytes(b"x")
    return d


def write_gguf(path: Path, meta: dict, strings: dict | None = None, ints: dict | None = None):
    """写一个只有文件头的 GGUF v3：标量元数据、字符串数组、uint32 数组。"""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    kv = b""
    for k, v in meta.items():
        if isinstance(v, str):
            kv += s(k) + struct.pack("<I", 8) + s(v)
        elif isinstance(v, float):
            kv += s(k) + struct.pack("<If", 6, v)
        else:
            kv += s(k) + struct.pack("<II", 4, v)
    for k, items in (strings or {}).items():
        kv += s(k) + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(s(i) for i in items)
    for k, items in (ints or {}).items():
        kv += s(k) + struct.pack("<IIQ", 9, 4, len(items)) + struct.pack(f"<{len(items)}I", *items)
    n = len(meta) + len(strings or {}) + len(ints or {})
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, n) + kv)


QWEN35 = {"general.architecture": "qwen35", "general.basename": "Qwen3.8-27B",
          "general.file_type": 15, "qwen35.block_count": 65, "qwen35.nextn_predict_layers": 1,
          "qwen35.context_length": 262144, "qwen35.embedding_length": 5120,
          "qwen35.attention.head_count": 24, "qwen35.attention.head_count_kv": 4,
          "qwen35.attention.key_length": 256, "qwen35.rope.freq_base": 1e7}


def make_gguf_model(root: Path, name: str, meta: dict | None = None,
                    files: tuple[str, ...] = ("Qwen3.8-27B-UD-Q4_K_XL.gguf",)) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for f in files:
        write_gguf(d / f, QWEN35 if meta is None else meta,
                   strings={"tokenizer.ggml.tokens": ["a", "b", "c"]},
                   ints={"tokenizer.ggml.token_type": [1, 1, 3]})
    return d


class FakeProc:
    """顶替 splash 子进程：kill() 之后 poll() 返回退出码。"""

    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = -9


@pytest.fixture
def fake_engine(monkeypatch, tmp_path):
    """splash 的模型检查、准备、子进程都换成假的，记下发生了什么。

    家族看目录名：带 27B 的是 Qwen3.8-27B，带 35B 的是 Qwen3.6-35B-A3B；草稿都已就位。
    fail 里放准备目录名，start 到它时失败；status 是假 splash 的 /status。
    """
    eng = SimpleNamespace(starts=[], stops=0, fail=set(), status={"transport": {}},
                          family_calls=[], root=tmp_path / "models")
    eng.root.mkdir()
    drafts = tmp_path / "drafts"
    for repo in splash_backend.KNOWN_DRAFTS.values():
        make_model(drafts, repo.split("/")[-1], {"dflash_config": {}})

    def family(p):
        eng.family_calls.append(p.name)
        if "27B" in p.name:
            return "Qwen3.8-27B"
        if "35B" in p.name:
            return "Qwen3.6-35B-A3B"
        raise SplashError("splash 不支持这个模型：测试")

    def start(self, prepared, model_id, timeout=900):
        if prepared.name in eng.fail:
            self.proc = FakeProc()
            self.proc.returncode = 1
            raise SplashError(f"splash 启动失败：{prepared.name} 起不来")
        self.proc = FakeProc()
        eng.starts.append(prepared.name)
        return 1.0

    def stop(self, timeout=30):
        eng.stops += 1
        self.proc = None

    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(eng.root), str(drafts)])
    monkeypatch.setattr(splash_backend, "installed", lambda: True)
    monkeypatch.setattr(splash_backend, "family", family)
    monkeypatch.setattr(splash_backend, "draft_repo", lambda fam: splash_backend.KNOWN_DRAFTS.get(fam))
    monkeypatch.setattr(splash_backend, "prepare", lambda p, d: tmp_path / "prepared" / p.name)
    monkeypatch.setattr(splash_backend.Splash, "start", start)
    monkeypatch.setattr(splash_backend.Splash, "stop", stop)
    monkeypatch.setattr(splash_backend.Splash, "status",
                        lambda self: eng.status if self.alive else None)
    return eng


# ---------- GGUF 仓库：版本列表与只下一个版本 ----------

# unsloth/Qwen3.8-27B-GGUF 的文件清单（节选，大小为真实值）
UNSLOTH_27B = [
    ("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", 49_990_000_000),
    ("BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf", 4_670_000_000),
    ("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1_370_000_000),
    ("Qwen3.8-27B-Q4_0.gguf", 16_060_000_000),
    ("Qwen3.8-27B-Q8_0.gguf", 29_050_000_000),
    ("Qwen3.8-27B-UD-IQ1_M.gguf", 6_730_000_000),
    ("Qwen3.8-27B-UD-Q4_K_XL.gguf", 17_559_178_144),
    ("README.md", 9_000),
    ("config.json", 100),
    ("imatrix_unsloth.gguf", 10_000_000),
    ("mmproj-BF16.gguf", 931_146_432),
    ("mmproj-F16.gguf", 931_000_000),
]


def unsloth_files() -> list[dict]:
    return [{"path": p, "size": n, "sha256": f"{i:064x}"} for i, (p, n) in enumerate(UNSLOTH_27B)]


def test_gguf_variants_are_named_like_splash():
    """版本名去掉公共的模型名（与 splash 的 :VARIANT 一致）；子目录分片合成一个版本；
    mmproj、imatrix、MTP/ 都不是版本。"""
    v = hfgrab.gguf_variants(unsloth_files())
    assert sorted(v) == ["BF16", "Q4_0", "Q8_0", "UD-IQ1_M", "UD-Q4_K_XL"]
    assert [f["path"] for f in v["BF16"]] == ["BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
                                              "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]
    assert hfgrab.gguf_mmproj(unsloth_files())["path"] == "mmproj-BF16.gguf"
    no_bf16 = [f for f in unsloth_files() if f["path"] != "mmproj-BF16.gguf"]
    assert hfgrab.gguf_mmproj(no_bf16)["path"] == "mmproj-F16.gguf"
    # 只有一个版本的仓库：公共部分就是整个名字，留最后一节
    assert list(hfgrab.gguf_variants([{"path": "Foo-7B-Q4_K_M.gguf", "size": 1}])) == ["Q4_K_M"]


def test_resolve_lists_gguf_variants(monkeypatch):
    monkeypatch.setattr(hfgrab, "repo_info", lambda repo: {"files": unsloth_files(), "downloads": 5})
    info = hub.repo_info("unsloth/Qwen3.8-27B-GGUF")
    assert info["format"] == "gguf" and info["mmproj"] == "mmproj-BF16.gguf"
    by_name = {v["name"]: v for v in info["variants"]}
    assert by_name["UD-Q4_K_XL"] == {"name": "UD-Q4_K_XL", "files": ["Qwen3.8-27B-UD-Q4_K_XL.gguf"],
                                     "size_gb": 17.56, "supported": True, "reason": ""}
    # splash 拒绝整模型全精度
    assert not by_name["BF16"]["supported"] and "BF16" in by_name["BF16"]["reason"]
    assert [v["size_gb"] for v in info["variants"]] == sorted(v["size_gb"] for v in info["variants"])
    # 选定版本后体积 = 该版本 + 视觉投影，与实际下载一致
    assert hub.repo_info("unsloth/Qwen3.8-27B-GGUF", variant="UD-Q4_K_XL")["size_gb"] == 18.49

    monkeypatch.setattr(hfgrab, "repo_info", lambda repo: {"files": [
        {"path": "config.json", "size": 1}, {"path": "model.safetensors", "size": 2}], "downloads": 0})
    assert hub.repo_info("mlx-community/x")["format"] == "mlx"
    assert "variants" not in hub.repo_info("mlx-community/x")


@pytest.fixture
def fake_aria(monkeypatch):
    """不真下载：记下交给 aria2c 的文件，清单写空，下载循环当场结束。"""
    got: dict = {}

    def build(repo, files, dest, revision, is_dataset, token):
        got["files"], got["dest"] = [(f["path"], f.get("local"), f.get("url")) for f in files], dest
        listing = dest / ".hfgrab.aria2.txt"
        listing.write_text("")
        return listing

    monkeypatch.setattr(hfgrab, "build_aria_input", build)
    return got


def test_variant_download_filters_the_modelscope_fallback_too(tmp_path, monkeypatch, fake_aria):
    """HuggingFace 元数据查不到时 hfgrab 退回 ModelScope 的整仓清单（这个仓库 472 GB），
    版本过滤必须照样生效。"""
    def hf_down(repo, is_dataset=False):
        raise OSError("HuggingFace 不可达")

    monkeypatch.setattr(hfgrab, "repo_info", hf_down)
    monkeypatch.setattr(hfgrab, "modelscope_files", lambda repo: {
        f["path"]: {"size": f["size"], "sha256": f["sha256"]} for f in unsloth_files()})
    rc = hfgrab.download("unsloth/Qwen3.8-27B-GGUF", tmp_path, threads=1, jobs=1,
                         is_dataset=False, token=None, stall_limit=10, max_restarts=0,
                         variant="UD-Q4_K_XL")
    assert rc == 0
    assert fake_aria["dest"] == tmp_path / "Qwen3.8-27B-GGUF-UD-Q4_K_XL"
    assert [(p, local) for p, local, _ in fake_aria["files"]] == [
        ("Qwen3.8-27B-UD-Q4_K_XL.gguf", "Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        ("mmproj-BF16.gguf", "mmproj-BF16.gguf")]
    assert all(url and url.startswith(hfgrab.MODELSCOPE) for _, _, url in fake_aria["files"])


def test_split_variant_is_flattened(tmp_path, monkeypatch, fake_aria):
    monkeypatch.setattr(hfgrab, "repo_info",
                        lambda repo, is_dataset=False: {"files": unsloth_files(), "downloads": 0,
                                                        "sha": "main", "total": 1})
    monkeypatch.setattr(hfgrab, "modelscope_files", lambda repo: {})
    hfgrab.download("unsloth/Qwen3.8-27B-GGUF", tmp_path, threads=1, jobs=1, is_dataset=False,
                    token=None, stall_limit=10, max_restarts=0, variant="BF16")
    assert [local for _, local, _ in fake_aria["files"]] == [
        "Qwen3.8-27B-BF16-00001-of-00002.gguf", "Qwen3.8-27B-BF16-00002-of-00002.gguf",
        "mmproj-BF16.gguf"]


def test_whole_gguf_repo_is_never_downloaded(tmp_path, monkeypatch, fake_aria):
    """没选版本就下 GGUF 仓库等于把几十个版本全下下来，必须拒绝并列出可选版本。"""
    monkeypatch.setattr(hfgrab, "repo_info",
                        lambda repo, is_dataset=False: {"files": unsloth_files(), "downloads": 0,
                                                        "sha": "main", "total": 1})
    monkeypatch.setattr(hfgrab, "modelscope_files", lambda repo: {})
    with pytest.raises(SystemExit):
        hfgrab.download("unsloth/Qwen3.8-27B-GGUF", tmp_path, threads=1, jobs=1,
                        is_dataset=False, token=None, stall_limit=10, max_restarts=0)
    assert "files" not in fake_aria
    with pytest.raises(SystemExit):
        hfgrab.download("unsloth/Qwen3.8-27B-GGUF", tmp_path, threads=1, jobs=1,
                        is_dataset=False, token=None, stall_limit=10, max_restarts=0,
                        variant="Q5_K_M")           # 仓库里没有的版本
    assert "files" not in fake_aria


def test_downloader_passes_variant(tmp_path, monkeypatch):
    seen = {}

    class _P:
        pid = 1

        def poll(self):
            return None

    def popen(cmd, **kw):
        seen["cmd"] = cmd
        return _P()

    monkeypatch.setattr(hub.subprocess, "Popen", popen)
    monkeypatch.setattr(hub, "system_proxy", lambda: {})
    dl = hub.Downloader(str(tmp_path))
    monkeypatch.setattr(dl, "available", lambda: True)
    r = dl.start("unsloth/Qwen3.8-27B-GGUF", variant="UD-Q4_K_XL")
    assert r["dest"] == str(tmp_path / "Qwen3.8-27B-GGUF-UD-Q4_K_XL")
    assert seen["cmd"][-2:] == ["--variant", "UD-Q4_K_XL"]
    assert dl.status()["variant"] == "UD-Q4_K_XL"


# ---------- 本地 GGUF：识别、家族、准备 ----------

def test_gguf_dir_detection(tmp_path):
    d = make_gguf_model(tmp_path, "single", files=("Qwen3.8-27B-UD-Q4_K_XL.gguf",
                                                   "mmproj-F16.gguf", "mmproj-BF16.gguf",
                                                   "imatrix_unsloth.gguf"))
    assert splash_backend.model_format(d) == "gguf"
    assert splash_backend.gguf_files(d) == ([d / "Qwen3.8-27B-UD-Q4_K_XL.gguf"], d / "mmproj-BF16.gguf")

    d = make_gguf_model(tmp_path, "split", files=("M-BF16-00002-of-00002.gguf", "M-BF16-00001-of-00002.gguf"))
    assert [f.name for f in splash_backend.gguf_files(d)[0]] == [
        "M-BF16-00001-of-00002.gguf", "M-BF16-00002-of-00002.gguf"]

    d = make_gguf_model(tmp_path, "partial", files=("M-00001-of-00003.gguf", "M-00003-of-00003.gguf"))
    with pytest.raises(SplashError, match="分片不全"):
        splash_backend.gguf_files(d)

    d = make_gguf_model(tmp_path, "two", files=("A-Q4_K_M.gguf", "A-Q8_0.gguf"))
    with pytest.raises(SplashError, match="2 个 GGUF 模型"):
        splash_backend.gguf_files(d)

    d = make_gguf_model(tmp_path, "proj-only", files=("mmproj-BF16.gguf",))
    assert splash_backend.model_format(d) == ""


def test_gguf_family_goes_through_engine_check(tmp_path, monkeypatch):
    """GGUF 没有 config.json：按 splash 安装器的做法从文件头推出 config 与元数据，
    交给引擎的 model-check 判定家族。"""
    seen = {}

    def check(*args):
        seen["args"] = args
        seen["config"] = json.loads(Path(args[2]).read_text())
        seen["meta"] = json.loads(Path(args[3]).read_text())
        return "Qwen3.8-27B"

    monkeypatch.setattr(splash_backend, "_model_check", check)
    d = make_gguf_model(tmp_path, "g")
    assert splash_backend.family(d) == "Qwen3.8-27B"
    assert seen["args"][:2] == ("gguf", "none")
    assert seen["config"] == {"model_type": "qwen3_5", "text_config": {
        "hidden_size": 5120, "max_position_embeddings": 262144, "num_attention_heads": 24,
        "num_key_value_heads": 4, "head_dim": 256, "num_hidden_layers": 64,   # 不算 MTP 层
        "model_type": "qwen3_5_text", "vocab_size": 3}}
    assert seen["meta"]["unsigned"]["qwen35.block_count"] == 65
    assert seen["meta"]["string"]["general.architecture"] == "qwen35"
    assert "tokenizer.ggml.tokens" not in seen["meta"]["string"]     # 数组不进标量元数据

    d = make_gguf_model(tmp_path, "bf16", meta=dict(QWEN35, **{"general.file_type": 32}))
    with pytest.raises(SplashError, match="BF16"):
        splash_backend.family(d)
    d = make_gguf_model(tmp_path, "llama", meta={"general.architecture": "llama"})
    with pytest.raises(SplashError, match="llama"):
        splash_backend.family(d)


def test_prepare_passes_target_file_and_projector(tmp_path, monkeypatch):
    calls = []

    def fake_python(code, *args, timeout):
        calls.append(args)
        return subprocess.CompletedProcess([], 0, stdout="/prepared/x\n", stderr="")

    monkeypatch.setattr(splash_backend, "_python", fake_python)
    g = make_gguf_model(tmp_path, "g", files=("Qwen3.8-27B-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf"))
    assert splash_backend.prepare(g, tmp_path / "draft") == Path("/prepared/x")
    assert calls[-1] == (str(g / "Qwen3.8-27B-UD-Q4_K_XL.gguf"), str(tmp_path / "draft"),
                         str(g / "mmproj-BF16.gguf"), "0")
    # 有预处理配置、权重里却没有视觉塔的 MLX 模型按纯文本加载，否则 splash 拒绝
    m = make_model(tmp_path, "mlx")
    (m / "preprocessor_config.json").write_text("{}")
    splash_backend.prepare(m, tmp_path / "draft")
    assert calls[-1] == (str(m), str(tmp_path / "draft"), "", "1")


def test_mtp_head_and_missing_shards_are_refused_before_loading(tmp_path):
    """MTP 头能过 model-check，单独加载才失败；分片不全也是加载权重时才炸。"""
    mtp = make_model(tmp_path, "Qwen3.8-27B-MTP-8bit", {"model_type": "qwen3_5_mtp"})
    with pytest.raises(SplashError, match="MTP"):
        splash_backend.model_files(mtp)
    part = make_model(tmp_path, "partial")
    (part / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    with pytest.raises(SplashError, match="缺少 2 个权重分片"):
        splash_backend.model_files(part)


# ---------- 模型列表 ----------

def test_models_available_marks_unsupported_with_reason(fake_engine):
    root = fake_engine.root
    make_gguf_model(root, "Qwen3.8-27B-GGUF-UD-Q4_K_XL",
                    files=("Qwen3.8-27B-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf"))
    make_model(root, "Qwen3.6-35B-A3B-8bit")
    make_model(root, "Qwen3.8-27B-MTP-8bit", {"model_type": "qwen3_5_mtp"})
    make_model(root, "Qwen3-0.6B-4bit")
    (make_model(root, "Qwen3.6-35B-A3B-4bit") / "model.safetensors.aria2").write_bytes(b"")
    (root / "no-weights").mkdir()
    (root / "no-weights" / "config.json").write_text("{}")
    make_model(root, "Qwen3.6-35B-A3B-DFlash2", {"dflash_config": {}})    # 草稿：不列
    (root / "Qwen3.6-35B-A3B-GGUF" / ".hfd").mkdir(parents=True)        # 不是模型：不列

    ms = {m["id"]: m for m in backend.discover_models([str(root)])}
    assert list(ms)[:2] == ["Qwen3.6-35B-A3B-8bit", "Qwen3.8-27B-GGUF-UD-Q4_K_XL"]  # 能用的排前
    assert set(ms) == {"Qwen3.6-35B-A3B-8bit", "Qwen3.8-27B-GGUF-UD-Q4_K_XL", "Qwen3.8-27B-MTP-8bit",
                       "Qwen3-0.6B-4bit", "Qwen3.6-35B-A3B-4bit", "no-weights"}
    g = ms["Qwen3.8-27B-GGUF-UD-Q4_K_XL"]
    assert {k: g[k] for k in ("format", "family", "supported", "reason", "draft_ready", "vision")} == {
        "format": "gguf", "family": "Qwen3.8-27B", "supported": True, "reason": "",
        "draft_ready": True, "vision": True}
    assert ms["Qwen3.6-35B-A3B-8bit"]["format"] == "mlx" and not ms["Qwen3.6-35B-A3B-8bit"]["vision"]
    assert "MTP" in ms["Qwen3.8-27B-MTP-8bit"]["reason"]
    assert "不支持" in ms["Qwen3-0.6B-4bit"]["reason"]
    assert ms["Qwen3.6-35B-A3B-4bit"]["reason"] == "下载未完成"
    assert "没有权重" in ms["no-weights"]["reason"]
    assert all(not m["supported"] for k, m in ms.items() if k not in list(ms)[:2])


def test_models_available_is_cached_by_dir_mtime(fake_engine):
    """应用每 2 秒轮询一次列表，不能每次都起 model-check 子进程。"""
    d = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    for _ in range(3):
        backend.discover_models([str(fake_engine.root)])
    assert fake_engine.family_calls == ["Qwen3.6-35B-A3B-8bit"]
    (d / "extra.json").write_text("{}")          # 目录里增删文件 → 重查
    os.utime(d, ns=(time.time_ns(), time.time_ns() + 10**9))
    backend.discover_models([str(fake_engine.root)])
    assert len(fake_engine.family_calls) == 2


# ---------- 其他 ----------

def test_config_has_no_repetition_settings():
    """splash 不支持重复惩罚，面板上的这两项设了也不生效，删掉。"""
    assert not any(k.startswith("repetition") for k in backend.Config().as_dict())


def test_draft_repo_falls_back_when_registry_unreadable(monkeypatch):
    """install.families 不是 splash 的公开接口，升级后读不到时用内置表。"""
    monkeypatch.setattr(splash_backend, "_DRAFT_REPOS", None)
    monkeypatch.setattr(splash_backend, "_python", lambda *a, **k: subprocess.CompletedProcess(
        [], 1, stdout="", stderr="ModuleNotFoundError: No module named 'install.families'"))
    assert splash_backend.draft_repo("Qwen3.8-27B") == "incoai/Qwen3.8-27B-DFlash2"
    assert splash_backend.draft_repo("Qwen3.8-Flash-Next") == "incoai/Qwen3.8-Flash-Next-DFlash2"
