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


def write_gguf(path: Path, meta: dict, strings: dict | None = None, ints: dict | None = None,
               tensors: list[tuple[str, int, tuple[int, ...]]] | None = None):
    """写一个只有文件头的 GGUF v3：标量元数据、字符串数组、uint32 数组与可选张量表头。"""
    def s(x: str) -> bytes:
        b = x.encode()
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
            kv += s(k) + struct.pack("<II", 4, v)
    for k, items in (strings or {}).items():
        kv += s(k) + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(s(i) for i in items)
    for k, items in (ints or {}).items():
        kv += s(k) + struct.pack("<IIQ", 9, 4, len(items)) + struct.pack(f"<{len(items)}I", *items)
    ts = b""
    for name, kind, extents in (tensors or []):
        ts += (s(name) + struct.pack("<I", len(extents))
               + struct.pack(f"<{len(extents)}Q", *extents) + struct.pack("<IQ", kind, 0))
    n = len(meta) + len(strings or {}) + len(ints or {})
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors or []), n) + kv + ts)


QWEN35 = {"general.architecture": "qwen35", "general.basename": "Qwen3.8-27B",
          "general.file_type": 15, "qwen35.block_count": 65, "qwen35.nextn_predict_layers": 1,
          "qwen35.context_length": 262144, "qwen35.embedding_length": 5120,
          "qwen35.attention.head_count": 24, "qwen35.attention.head_count_kv": 4,
          "qwen35.attention.key_length": 256, "qwen35.rope.freq_base": 1e7}

QWEN4EXP = {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B-Uncensored",
            "general.file_type": 17, "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
            "qwen4exp.context_length": 1048576, "qwen4exp.embedding_length": 2048,
            "qwen4exp.attention.head_count": 16, "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256, "qwen4exp.expert_count": 256,
            "qwen4exp.expert_used_count": 8}


def make_gguf_model(root: Path, name: str, meta: dict | None = None,
                    files: tuple[str, ...] = ("Qwen3.8-27B-UD-Q4_K_XL.gguf",),
                    tensors: list[tuple[str, int, tuple[int, ...]]] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for f in files:
        write_gguf(d / f, QWEN35 if meta is None else meta,
                   strings={"tokenizer.ggml.tokens": ["a", "b", "c"]},
                   ints={"tokenizer.ggml.token_type": [1, 1, 3]},
                   tensors=tensors)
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
    mmproj、imatrix、LoRA、MTP/ 都不是版本。"""
    extra = unsloth_files() + [
        {"path": "Qwen3.8-27B-Uncensored-LoRA.gguf", "size": 107_000_000, "sha256": "a" * 64},
        {"path": "Qwen3.8-27B.lora.gguf", "size": 50_000_000, "sha256": "b" * 64},
        {"path": "Qwen3.8-27B-imatrix.gguf", "size": 10_000_000, "sha256": "c" * 64},
        {"path": "LoRA/Qwen3.8-27B-LoRA-00001-of-00002.gguf", "size": 50_000_000, "sha256": "d" * 64},
    ]
    v = hfgrab.gguf_variants(extra)
    assert sorted(v) == ["BF16", "Q4_0", "Q8_0", "UD-IQ1_M", "UD-Q4_K_XL"]
    assert [f["path"] for f in v["BF16"]] == ["BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
                                              "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"]
    assert hfgrab.gguf_mmproj(unsloth_files())["path"] == "mmproj-BF16.gguf"
    no_bf16 = [f for f in unsloth_files() if f["path"] != "mmproj-BF16.gguf"]
    assert hfgrab.gguf_mmproj(no_bf16)["path"] == "mmproj-F16.gguf"
    assert hfgrab.gguf_mmproj([{"path": "mmproj-Qwen4-35B-A3B-BF16.gguf", "size": 1}])["path"] == (
        "mmproj-Qwen4-35B-A3B-BF16.gguf")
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

    # Qwen4 仓库里附带的独立 LoRA GGUF 不能出现在变体列表里
    qwen4_files = [
        {"path": "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf", "size": 37_000_000_000},
        {"path": "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf", "size": 24_000_000_000},
        {"path": "Qwen4-35B-A3B-Uncensored-LoRA.gguf", "size": 107_000_000},
        {"path": "mmproj-Qwen4-35B-A3B-BF16.gguf", "size": 900_000_000},
    ]
    monkeypatch.setattr(hfgrab, "repo_info", lambda repo: {"files": qwen4_files, "downloads": 10})
    q4_info = hub.repo_info("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF")
    assert [v["name"] for v in q4_info["variants"]] == ["Q4_K_M", "AD-Q5_K_M"]
    assert q4_info["mmproj"] == "mmproj-Qwen4-35B-A3B-BF16.gguf"
    assert hub.repo_info("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", variant="AD-Q5_K_M")["size_gb"] == 37.9

    monkeypatch.setattr(hfgrab, "repo_info", lambda repo: {"files": [
        {"path": "config.json", "size": 1}, {"path": "model.safetensors", "size": 2}], "downloads": 0})
    assert hub.repo_info("mlx-community/x")["format"] == "mlx"
    assert "variants" not in hub.repo_info("mlx-community/x")



def mixed_files():
    """根目录是各个 GGUF 版本，子目录里另放一份 safetensors 量化（如 0bserverx 的 RVN 仓库）。"""
    return unsloth_files() + [{"path": "GSQ-3bit/config.json", "size": 1},
                              {"path": "GSQ-3bit/model-00001-of-00002.safetensors", "size": 9 * 10**9},
                              {"path": "GSQ-3bit/model-00002-of-00002.safetensors", "size": 9 * 10**9}]


def test_mixed_repo_is_still_gguf(monkeypatch):
    """子目录里的 safetensors 是另一个独立版本，不能让整个 GGUF 仓库被当成 MLX：
    那样界面不给选版本，一点下载就是整仓（RVN 那个仓库 1645 GB）。"""
    monkeypatch.setattr(hfgrab, "repo_info", lambda repo: {"files": mixed_files(), "downloads": 5})
    info = hub.repo_info("0bserverx/mixed")
    assert info["format"] == "gguf"
    assert "UD-Q4_K_XL" in {v["name"] for v in info["variants"]}
    # 指定那个子目录时，它本身就是一个 safetensors 模型
    assert hub.repo_info("0bserverx/mixed", subdir="GSQ-3bit")["format"] == "mlx"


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



def test_mixed_repo_is_never_downloaded_whole(tmp_path, monkeypatch, fake_aria):
    monkeypatch.setattr(hfgrab, "repo_info",
                        lambda repo, is_dataset=False: {"files": mixed_files(), "downloads": 0,
                                                        "sha": "main", "total": 1})
    monkeypatch.setattr(hfgrab, "modelscope_files", lambda repo: {})
    with pytest.raises(SystemExit):
        hfgrab.download("0bserverx/mixed", tmp_path, threads=1, jobs=1,
                        is_dataset=False, token=None, stall_limit=10, max_restarts=0)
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
                                                   "mmproj-Q8_0.gguf", "imatrix_unsloth.gguf",
                                                   "Qwen3.8-27B-imatrix.gguf",
                                                   "mtp-Qwen3.8-27B.gguf",
                                                   "Qwen3.8-27B-Uncensored-LoRA.gguf",
                                                   "Qwen3.8-27B.lora.gguf"))
    assert splash_backend.model_format(d) == "gguf"
    assert splash_backend.gguf_files(d) == ([d / "Qwen3.8-27B-UD-Q4_K_XL.gguf"], d / "mmproj-BF16.gguf")

    d_q8 = make_gguf_model(tmp_path, "inkling-q8", files=("Inkling-2-Mini-Q4_K_M.gguf",
                                                          "mmproj-Q8_0.gguf"))
    assert splash_backend.gguf_files(d_q8) == ([d_q8 / "Inkling-2-Mini-Q4_K_M.gguf"],
                                               d_q8 / "mmproj-Q8_0.gguf")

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

    d_lora = make_gguf_model(tmp_path, "lora-only", files=("Qwen4-35B-A3B-Uncensored-LoRA.gguf",))
    assert splash_backend.model_format(d_lora) == ""


def test_gguf_family_passes_config_and_headers_dir_to_engine_check(tmp_path, monkeypatch):
    """splash 1.7.7 的 GGUF model-check 契约：第 3 个参数是 config.json，第 4 个参数是放有全部分片软链的目录。"""
    seen = {}

    def fake_python(code, *args, timeout):
        seen["py_args"] = args
        return subprocess.CompletedProcess([], 0, stdout=json.dumps({"model_type": "qwen4_exp"}), stderr="")

    def check(*args):
        seen["args"] = args
        seen["config"] = json.loads(Path(args[2]).read_text())
        seen["links"] = {p.name: p.resolve() for p in sorted(Path(args[3]).iterdir())}
        return "Qwen4-35B-A3B"

    monkeypatch.setattr(splash_backend, "PYTHON", Path(__file__))   # exists() 为真
    monkeypatch.setattr(splash_backend, "_python", fake_python)
    monkeypatch.setattr(splash_backend, "_model_check", check)
    d = make_gguf_model(tmp_path, "q4split", meta=QWEN4EXP,
                        files=("M-Q4-00001-of-00002.gguf", "M-Q4-00002-of-00002.gguf"))
    assert splash_backend.family(d) == "Qwen4-35B-A3B"
    assert seen["py_args"] == (str(d / "M-Q4-00001-of-00002.gguf"), str(d / "M-Q4-00002-of-00002.gguf"))
    assert seen["args"][:2] == ("gguf", "none")
    assert Path(seen["args"][3]).name == "target"
    assert seen["config"] == {"model_type": "qwen4_exp"}
    assert seen["links"] == {
        "M-Q4-00001-of-00002.gguf": (d / "M-Q4-00001-of-00002.gguf").resolve(),
        "M-Q4-00002-of-00002.gguf": (d / "M-Q4-00002-of-00002.gguf").resolve(),
    }


def test_gguf_family_goes_through_engine_check(tmp_path, monkeypatch):
    """GGUF 没有 config.json：通过 splash 1.7.7 的 install.gguf 从文件头推出配置并校验量化，
    再把配置与软链目录交给引擎的 model-check 判定家族。"""
    if not splash_backend.installed():
        pytest.skip("需要已安装的 splash 才能验证 install.gguf 推导")
    seen = {}

    def check(*args):
        seen["args"] = args
        seen["config"] = json.loads(Path(args[2]).read_text())
        seen["headers"] = sorted(p.name for p in Path(args[3]).iterdir())
        return "Qwen3.8-27B"

    monkeypatch.setattr(splash_backend, "_model_check", check)
    d = make_gguf_model(tmp_path, "g")
    assert splash_backend.family(d) == "Qwen3.8-27B"
    assert seen["args"][:2] == ("gguf", "none")
    assert seen["headers"] == ["Qwen3.8-27B-UD-Q4_K_XL.gguf"]
    assert seen["config"] == {"model_type": "qwen3_5", "text_config": {
        "hidden_size": 5120, "max_position_embeddings": 262144, "num_attention_heads": 24,
        "num_key_value_heads": 4, "head_dim": 256, "num_hidden_layers": 64,   # 不算 MTP 层
        "model_type": "qwen3_5_text", "vocab_size": 3}}

    # Qwen4-35B-A3B（qwen4exp 架构）必须带出 num_experts，且目录里有 LoRA 时会被忽略
    q4 = make_gguf_model(tmp_path, "q4", meta=QWEN4EXP,
                         files=("Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf",
                                "Qwen4-35B-A3B-Uncensored-LoRA.gguf"),
                         tensors=[("blk.0.attn_q.weight", 12, (64, 64))])
    monkeypatch.setattr(splash_backend, "_model_check",
                        lambda *args: (seen.update(q4_cfg=json.loads(Path(args[2]).read_text()),
                                                   q4_headers=sorted(p.name for p in Path(args[3]).iterdir())),
                                       "Qwen4-35B-A3B")[1])
    assert splash_backend.family(q4) == "Qwen4-35B-A3B"
    assert seen["q4_headers"] == ["Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf"]
    assert seen["q4_cfg"] == {"model_type": "qwen4_exp", "text_config": {
        "hidden_size": 2048, "max_position_embeddings": 1048576, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256,
        "num_hidden_layers": 40, "model_type": "qwen4_exp_text", "vocab_size": 3}}

    d = make_gguf_model(tmp_path, "bf16", meta=dict(QWEN35, **{"general.file_type": 32}))
    with pytest.raises(SplashError, match="BF16"):
        splash_backend.family(d)
    # 即使 file_type 标成量化，张量本身大部分是 BF16（type=30）也要被 require_quantized 拦下
    d_bf16_tensors = make_gguf_model(tmp_path, "bf16-tensors", meta=QWEN35,
                                     tensors=[("blk.0.attn_q.weight", 30, (64, 64))])
    with pytest.raises(SplashError, match="BF16"):
        splash_backend.family(d_bf16_tensors)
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


# ---------- 切换：失败回滚 ----------

def test_failed_switch_restores_previous_model(fake_engine, serve):
    """新模型的 splash 起不来时，原模型已经被停掉了：要用它的准备目录把它恢复回来，
    而不是让服务进入待命。"""
    a = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    b = make_model(fake_engine.root, "Qwen3.8-27B-oQ4")
    eng = backend.Backend("", "", None, port=1)
    assert "已加载" in eng.load(str(a))
    gen = eng.generation
    fake_engine.fail.add("Qwen3.8-27B-oQ4")

    port = serve(eng)
    code, out = request(port, "POST", "/model/switch", {"path": str(b), "model_id": "Qwen3.8-27B-oQ4"})
    r = json.loads(out)
    assert code == 200 and r["ok"] is False and r["pending"] is False
    assert r["model"] == "Qwen3.6-35B-A3B-8bit" and "已恢复原模型" in r["message"]
    assert "起不来" in r["message"]
    assert eng.ready and eng.model_path == str(a) and eng.generation == gen + 1
    assert fake_engine.starts == ["Qwen3.6-35B-A3B-8bit", "Qwen3.6-35B-A3B-8bit"]
    _, h = request(port, "GET", "/health")
    h = json.loads(h)
    assert h["status"] == "ok" and h["model"] == "Qwen3.6-35B-A3B-8bit" and "起不来" in h["error"]

    fake_engine.fail.clear()
    code, out = request(port, "POST", "/model/switch", {"id": "Qwen3.8-27B-oQ4"})
    r = json.loads(out)
    assert r["ok"] is True and r["model"] == "Qwen3.8-27B-oQ4"
    _, h = request(port, "GET", "/health")
    assert json.loads(h)["error"] == ""


def test_unsupported_model_is_refused_without_stopping_current(fake_engine):
    a = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    mtp = make_model(fake_engine.root, "Qwen3.8-27B-MTP-8bit", {"model_type": "qwen3_5_mtp"})
    eng = backend.Backend("", "", None, port=1)
    eng.load(str(a))
    stops = fake_engine.stops
    msg = eng.load(str(mtp))
    assert "失败" in msg and "MTP" in msg
    assert fake_engine.stops == stops and eng.ready and eng.model_path == str(a)


# ---------- 等草稿时重复点同一个模型 ----------

class FakeDownloader:
    def __init__(self):
        self.started: list[str] = []
        self.state = {"status": "idle"}

    def start(self, repo, total_gb=0.0, subdir="", variant=""):
        if self.state.get("status") == "running":
            return {"ok": False, "error": f"已有下载在进行：{self.state['repo']}"}
        self.started.append(repo)
        self.state = {"status": "running", "repo": repo}
        return {"ok": True}

    def status(self):
        return dict(self.state)


def test_repeated_click_while_draft_downloads_keeps_auto_switch(fake_engine, monkeypatch, tmp_path):
    """草稿下载期间再点一次同一个模型：原先会清掉 pending、再发起下载又因同一仓库在下载
    而被拒，下完就不自动切换了。"""
    dl = FakeDownloader()
    monkeypatch.setattr(backend, "DOWNLOADER", dl)
    monkeypatch.setattr(backend, "start_download", lambda repo, subdir="", variant="": dl.start(repo))
    monkeypatch.setattr(backend, "time", SimpleNamespace(time=time.time, sleep=lambda s: None))
    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(fake_engine.root)])   # 草稿不在
    a = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    make_model(fake_engine.root, "Qwen3.6-35B-A3B-DFlash2")
    b = make_model(fake_engine.root, "Qwen3.8-27B-oQ4")
    eng = backend.Backend("", "", None, port=1)
    eng.load(str(a))

    first = eng.load(str(b))
    second = eng.load(str(b))
    assert "已开始下载" in first and "正在下载" in second and "当前模型继续可用" in second
    assert dl.started == ["incoai/Qwen3.8-27B-DFlash2"]
    assert eng.pending == {"model": "Qwen3.8-27B-oQ4", "path": str(b),
                           "draft_repo": "incoai/Qwen3.8-27B-DFlash2"}
    assert eng.model_path == str(a)

    make_model(fake_engine.root, "Qwen3.8-27B-DFlash2")
    dl.state["status"] = "done"
    for _ in range(100):
        if eng.model_path == str(b):
            break
        time.sleep(0.05)
    assert eng.model_path == str(b) and eng.pending is None
    assert fake_engine.starts.count("Qwen3.8-27B-oQ4") == 1


def test_choosing_another_model_cancels_pending_switch(fake_engine, monkeypatch):
    dl = FakeDownloader()
    monkeypatch.setattr(backend, "DOWNLOADER", dl)
    monkeypatch.setattr(backend, "start_download", lambda repo, subdir="", variant="": dl.start(repo))
    monkeypatch.setattr(backend, "time", SimpleNamespace(time=time.time, sleep=lambda s: time.sleep(0.01)))
    monkeypatch.setattr(backend, "MODEL_ROOTS", [str(fake_engine.root)])
    make_model(fake_engine.root, "Qwen3.6-35B-A3B-DFlash2")
    a = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    b = make_model(fake_engine.root, "Qwen3.8-27B-oQ4")
    eng = backend.Backend("", "", None, port=1)
    eng.load(str(b))
    assert eng.pending
    assert "已加载" in eng.load(str(a))
    assert eng.pending is None
    # 草稿下完后也不再切过去
    make_model(fake_engine.root, "Qwen3.8-27B-DFlash2")
    waiter = eng._waiter
    dl.state["status"] = "done"
    waiter.join(5)
    assert not waiter.is_alive() and eng.model_path == str(a)


# ---------- 看门狗 ----------

def loaded_backend(fake_engine) -> backend.Backend:
    d = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    eng = backend.Backend("", "", None, port=1)
    assert "已加载" in eng.load(str(d))
    return eng


def test_watchdog_reloads_after_splash_exits(fake_engine):
    eng = loaded_backend(fake_engine)
    gen = eng.generation
    eng.check_engine()
    assert fake_engine.starts == ["Qwen3.6-35B-A3B-8bit"]     # 活着时什么都不做
    eng.splash.proc.kill()
    assert not eng.ready
    eng.check_engine()
    assert eng.ready and eng.generation == gen + 1
    assert fake_engine.starts == ["Qwen3.6-35B-A3B-8bit"] * 2


def test_watchdog_reloads_when_engine_stopped_restarting(fake_engine):
    """splash 引擎 60 秒内连崩 3 次就不再重启：进程还在，请求全回 500。"""
    eng = loaded_backend(fake_engine)
    fake_engine.status = {"transport": {"stopped": True, "error": "engine failed"}}
    eng.check_engine()
    assert len(fake_engine.starts) == 2 and eng.ready


def test_watchdog_ignores_unanswered_status(fake_engine, monkeypatch):
    """/status 一时没回（splash 正忙）不等于死了；也不看 /ready（内存紧张时它也回 503）。"""
    eng = loaded_backend(fake_engine)
    monkeypatch.setattr(splash_backend.Splash, "status", lambda self: None)
    eng.check_engine()
    assert len(fake_engine.starts) == 1


def test_watchdog_skips_while_loading(fake_engine):
    eng = loaded_backend(fake_engine)
    eng.splash.proc.kill()
    with eng._lock:
        eng.check_engine()
    assert len(fake_engine.starts) == 1


def test_watchdog_gives_up_after_repeated_failures(fake_engine, serve):
    eng = loaded_backend(fake_engine)
    fake_engine.fail.add("Qwen3.6-35B-A3B-8bit")
    for _ in range(backend.RECOVER_LIMIT):
        eng.splash.proc.kill()
        eng.check_engine()
        assert not eng.ready
    eng.check_engine()
    assert "停止自动恢复" in str(eng._load_error)
    port = serve(eng)
    h = json.loads(request(port, "GET", "/health")[1])
    assert h["status"] == "standby" and "停止自动恢复" in h["error"]
    # 停手之后不再尝试
    fake_engine.fail.clear()
    eng.check_engine()
    assert not eng.ready and fake_engine.starts == ["Qwen3.6-35B-A3B-8bit"]


def test_recovery_keeps_pending_switch(fake_engine, monkeypatch):
    """看门狗重载当前模型不算用户换了模型，等草稿的自动切换不能被它取消。"""
    eng = loaded_backend(fake_engine)
    eng.pending = {"model": "x", "path": "/models/x", "draft_repo": "incoai/x"}
    eng.splash.proc.kill()
    eng.check_engine()
    assert eng.ready and eng.pending


# ---------- 记住模型、显示真实模型名 ----------

def test_model_id_defaults_to_dir_name(fake_engine):
    d = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    eng = backend.Backend("", "", None, port=1)
    eng.load(str(d), "local")
    assert eng.model_id == "Qwen3.6-35B-A3B-8bit"
    eng.load(str(d), "custom")
    assert eng.model_id == "custom"


def test_switched_model_survives_restart(fake_engine, tmp_path):
    """用户在应用里换过模型，服务重启后应接着用换上的那个，而不是退回 plist 里写的。"""
    a = make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")
    b = make_model(fake_engine.root, "Qwen3.8-27B-oQ4")
    c = make_model(fake_engine.root, "Qwen3.8-27B-GGUF")
    state = tmp_path / "state" / "state-1234.json"
    eng = backend.Backend("", "", None, port=1)
    eng.startup(str(a), "local", state)
    eng.load(str(b))
    assert json.loads(state.read_text()) == {"model_arg": str(a), "path": str(b), "engine": "splash"}

    # 重启，--model 没变：接着用换上的那个（--model-id 是给 a 起的名字，不套到 b 上）
    eng = backend.Backend("", "", None, port=1)
    eng.startup(str(a), "my-name", state)
    assert eng.model_path == str(b) and eng.model_id == "Qwen3.8-27B-oQ4"

    # install.sh 改了 plist 里的 --model：以 plist 为准
    eng = backend.Backend("", "", None, port=1)
    eng.startup(str(c), "local", state)
    assert eng.model_path == str(c)
    assert json.loads(state.read_text()) == {"model_arg": str(c), "path": str(c), "engine": "splash"}


def test_backend_built_outside_main_does_not_touch_state(fake_engine, monkeypatch, tmp_path):
    """测试、基准里直接构造的后端不写状态文件，免得覆盖线上服务记下的模型。"""
    monkeypatch.setattr(backend, "STATE_DIR", tmp_path / "state")
    eng = backend.Backend("", "", None, port=1)
    eng.load(str(make_model(fake_engine.root, "Qwen3.6-35B-A3B-8bit")))
    assert not (tmp_path / "state").exists()


# ---------- /health 与失败原因 ----------

def test_start_failure_reason_is_the_error_line():
    """splash 起不来时日志末尾多是 transformers 的告警，原因只给 error 行（会显示在菜单栏）。
    日志取自真实的一次失败：切到 MTP 头。"""
    s = splash_backend.Splash(1, None, "axis_model")
    s._tail.extend(["[transformers] PyTorch was not found. Models won't be available",
                    "00:54:05 Chat template · patched to render later system messages",
                    "error: runtime bootstrap failed [resource_assembly/model_loading]: "
                    "missing source tensor: language_model.model.layers.0.input_layernorm.weight",
                    "00:54:05 Error · native protocol reached EOF"])
    assert s._why() == ("error: runtime bootstrap failed [resource_assembly/model_loading]: "
                        "missing source tensor: language_model.model.layers.0.input_layernorm."
                        "weight | 00:54:05 Error · native protocol reached EOF")
    s._tail.clear()
    s._tail.extend(["Loading · local/x", "Stopping"])
    assert s._why() == "Loading · local/x | Stopping"


def test_health_while_loading(fake_engine, serve):
    eng = backend.Backend("", "", None, port=1)
    eng.loading = {"model": "Qwen3.8-27B-GGUF-UD-Q4_K_XL", "reason": "startup", "since": 1}
    port = serve(eng)
    h = json.loads(request(port, "GET", "/health")[1])
    assert h == {"status": "loading", "model": "Qwen3.8-27B-GGUF-UD-Q4_K_XL", "model_path": "",
                 "format": "", "vision": False, "engine": None, "error": "",
                 "loading": {"model": "Qwen3.8-27B-GGUF-UD-Q4_K_XL", "reason": "startup", "since": 1},
                 "pending": None, "web": {"status": "off", "error": "", "url": ""}}


def test_health_reports_gguf_model(fake_engine, serve, tmp_path):
    g = make_gguf_model(fake_engine.root, "Qwen3.8-27B-GGUF-UD-Q4_K_XL",
                        files=("Qwen3.8-27B-UD-Q4_K_XL.gguf", "mmproj-BF16.gguf"))
    eng = backend.Backend("", "", None, port=1)
    port = serve(eng)
    eng.startup(str(g), "local", tmp_path / "state.json")
    h = json.loads(request(port, "GET", "/health")[1])
    assert (h["status"], h["model"], h["format"], h["vision"]) == (
        "ok", "Qwen3.8-27B-GGUF-UD-Q4_K_XL", "gguf", True)
    assert (eng.format, eng.family, eng.vision, eng.generation) == ("gguf", "Qwen3.8-27B", True, 1)


# ---------- 端口冲突 ----------

def test_main_exits_at_once_when_port_is_taken(monkeypatch, capsys):
    """端口被占时应立刻退出并说清楚，而不是先花几十秒加载模型。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        monkeypatch.setattr(server, "ENGINE", None)
        monkeypatch.setattr("sys.argv", ["server.py", "--model", "/nonexistent",
                                         "--port", str(s.getsockname()[1])])
        with pytest.raises(SystemExit) as e:
            server.main()
    assert e.value.code == 1
    assert server.ENGINE is None
    assert "无法监听" in capsys.readouterr().out


def test_splash_refuses_port_held_by_another_process(monkeypatch):
    """别的进程占着 splash 端口时，不能把它的 /ready 当成自己的模型就绪。"""
    popen = []
    monkeypatch.setattr(splash_backend.subprocess, "Popen", lambda *a, **k: popen.append(1))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(SplashError, match="已被其他进程占用"):
            splash_backend.Splash(s.getsockname()[1], None, "axis_model").start(Path("/p"), "m")
    assert not popen


# ---------- 其他 ----------

def test_config_has_no_repetition_settings():
    """splash 不支持重复惩罚，面板上的这两项设了也不生效，删掉。"""
    assert not any(k.startswith("repetition") for k in backend.Config().as_dict())


def test_inkling2_defaulted_vision_processor_and_inspect_fields(tmp_path, monkeypatch):
    """Inkling-2-Mini MLX 转换版常不写 preprocessor_config.json，有 model.vision_tower. 就算支持看图；
    inspect_model_dir 能识别 Qwen4 GGUF 的 general.name 及 Inkling2 MLX 的 n_routed_experts/model_max_length。"""
    inc = tmp_path / "Inkling-2-Mini-4bit"
    inc.mkdir()
    (inc / "config.json").write_text(json.dumps({
        "model_type": "inkling2",
        "quantization": {"bits": 4},
        "text_config": {"n_routed_experts": 128, "num_experts_per_tok": 4, "model_max_length": 131072},
        "vision_config": {"model_type": "inkling2_vision"},
    }))
    (inc / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"model.vision_tower.patch_embed.weight": "model.safetensors"}
    }))
    (inc / "model.safetensors").write_bytes(b"x")
    assert splash_backend.model_files(inc) == (inc, None, True)

    monkeypatch.setattr(splash_backend, "installed", lambda: True)
    monkeypatch.setattr(splash_backend, "family", lambda p: "Inkling-2-Mini" if p == inc else "Qwen4-35B-A3B")
    info_inc = backend.inspect_model_dir(str(inc))
    assert info_inc["ok"] and info_inc["vision"] is True
    assert info_inc["moe"] == "128专家/激活4" and info_inc["context"] == 131072

    q4 = make_gguf_model(tmp_path, "Qwen4-35B-A3B-Uncensored-GGUF-AD-Q5_K_M", meta=QWEN4EXP,
                         files=("Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf",
                                "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
                                "mmproj-Qwen4-35B-A3B-BF16.gguf"))
    info_q4 = backend.inspect_model_dir(str(q4))
    assert info_q4["ok"] and info_q4["family"] == "Qwen4-35B-A3B" and info_q4["vision"] is True
    assert info_q4["quant"] == "AD-Q5_K_M"
    assert info_q4["moe"] == "256专家/激活8" and info_q4["context"] == 1048576


def test_draft_repo_falls_back_when_registry_unreadable(monkeypatch):
    """install.families 不是 splash 的公开接口，升级后读不到时用内置表。"""
    monkeypatch.setattr(splash_backend, "_DRAFT_REPOS", None)
    monkeypatch.setattr(splash_backend, "_python", lambda *a, **k: subprocess.CompletedProcess(
        [], 1, stdout="", stderr="ModuleNotFoundError: No module named 'install.families'"))
    expected = {
        "Qwen3.8-27B": "incoai/Qwen3.8-27B-DFlash2",
        "Qwen3.6-35B-A3B": "incoai/Qwen3.6-35B-A3B-DFlash2",
        "Qwen3.5-122B-A10B": "incoai/Ornith-1.5-122B-DFlash2",
        "Qwen3.8-Flash-Next": "incoai/Qwen3.8-Flash-Next-DFlash2",
        "Qwen4-35B-A3B": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "Flint": "incoai/Flint-DFlash2",
        "Inkling-2-Mini": "incoai/Inkling-2-Mini-DFlash2",
    }
    for fam, repo in expected.items():
        assert splash_backend.draft_repo(fam) == repo


def test_draft_repo_reads_splash_177_families(monkeypatch):
    """所装 splash 1.7.7 的 install.families 里所有家族（含 Qwen4-35B-A3B）能动态读出并与内置表一致。"""
    if not splash_backend.installed():
        pytest.skip("需要已安装的 splash")
    monkeypatch.setattr(splash_backend, "_DRAFT_REPOS", None)
    for fam, repo in splash_backend.KNOWN_DRAFTS.items():
        assert splash_backend.draft_repo(fam) == repo


# ---------- 真模型（设 AXIS_GGUF_MODEL 才跑）----------
#
#   AXIS_GGUF_MODEL=~/Desktop/model/Qwen3.8-27B-GGUF-UD-Q4_K_XL \
#   AXIS_MTP_MODEL=~/Desktop/model/Qwen3.8-27B-MTP-8bit \
#   AXIS_SPLASH_ARGS="--max-memory 24G" python3 -m pytest tests/test_backend.py -k live -s
#
# splash 用 1301 端口（并行开发约定的测试端口段 1300–1309）。加载约 20 秒，
# 内存占用与模型相当。

GGUF = os.path.expanduser(os.environ.get("AXIS_GGUF_MODEL", ""))
live = pytest.mark.skipif(not GGUF or not splash_backend.installed(),
                          reason="设 AXIS_GGUF_MODEL 并安装 splash 后才跑")


@pytest.fixture(scope="module")
def live_engine(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("live")
    eng = backend.Backend("", "", tmp / "ctx", tmp / "cache", port=1301)
    eng.startup(GGUF, "local", tmp / "state.json")
    assert eng.ready, eng._load_error
    yield eng
    with eng._lock:
        eng._serving = None         # 免得看门狗把停掉的 splash 又拉起来
        eng.splash.stop()


def red_png(n: int = 32) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    rows = b"".join(b"\x00" + b"\xff\x00\x00" * n for _ in range(n))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def ask(port: int, body: dict) -> dict:
    code, out = request(port, "POST", "/v1/messages", body)
    assert code == 200, out
    return json.loads(out)


@live
def test_live_gguf_family_and_listing():
    d = Path(GGUF)
    assert splash_backend.family(d) == "Qwen3.8-27B"
    m = next(m for m in backend.discover_models([str(d.parent)]) if m["path"] == str(d))
    assert m["supported"] and m["format"] == "gguf" and m["draft_ready"], m


@live
def test_live_gguf_sees_image(live_engine, serve):
    assert live_engine.format == "gguf" and live_engine.vision
    port = serve(live_engine)
    r = ask(port, {"max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": red_png()}},
        {"type": "text", "text": "What color is this image? Answer with one word."}]}]})
    text = "".join(b.get("text", "") for b in r["content"])
    print("颜色回答:", text)
    assert "red" in text.lower()


@live
def test_live_tool_call(live_engine, serve):
    port = serve(live_engine)
    tool = {"name": "Read", "description": "Read a file from the local filesystem.",
            "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}},
                             "required": ["file_path"]}}
    r = ask(port, {"max_tokens": 300, "tools": [tool],
                   "system": "You are Claude Code, an interactive CLI tool. Use tools to act.",
                   "messages": [{"role": "user", "content": "Read /work/app/main.py"}]})
    call = next(b for b in r["content"] if b["type"] == "tool_use")
    print("工具调用:", call)
    assert r["stop_reason"] == "tool_use" and call["input"]["file_path"] == "/work/app/main.py"


@live
@pytest.mark.skipif(not os.environ.get("AXIS_MTP_MODEL"), reason="设 AXIS_MTP_MODEL 才跑")
def test_live_failed_switch_rolls_back(live_engine, serve, monkeypatch, tmp_path):
    mtp = os.path.expanduser(os.environ["AXIS_MTP_MODEL"])
    port = serve(live_engine)
    # 正常路径：MTP 头在准备之前就被拦下，原模型不停
    gen = live_engine.generation
    r = json.loads(request(port, "POST", "/model/switch", {"path": mtp})[1])
    print("切到 MTP:", r)
    assert r["ok"] is False and "MTP" in r["message"] and live_engine.generation == gen
    # 绕过这道检查让 splash 真去加载它（prepare_local_model 是收的），起不来时要用原模型
    # 的准备目录把它恢复回来。准备目录放临时目录，不往 splash 自己的模型库里添东西
    draft = splash_backend.find_draft("incoai/Qwen3.8-27B-DFlash2", [str(Path(mtp).parent)])
    r = splash_backend._python(
        "import sys\nfrom install.local import prepare_local_model\n"
        "print(prepare_local_model(sys.argv[1], draft=sys.argv[2], language_only=True,"
        " models_dir=sys.argv[3]))", mtp, str(draft), str(tmp_path), timeout=600)
    prepared = Path(r.stdout.strip().splitlines()[-1])
    real = splash_backend.prepare
    monkeypatch.setattr(splash_backend, "prepare",
                        lambda d, dr: prepared if str(d) == mtp else real(d, dr))
    monkeypatch.setitem(backend._CHECKED, mtp, (Path(mtp).stat().st_mtime_ns, {
        "format": "mlx", "family": "Qwen3.8-27B", "vision": False, "supported": True, "reason": ""}))
    t = time.time()
    r = json.loads(request(port, "POST", "/model/switch", {"path": mtp})[1])
    print(f"强制加载 MTP 后回滚（{time.time() - t:.1f}s）:", r)
    assert r["ok"] is False and "已恢复原模型" in r["message"]
    assert live_engine.ready and live_engine.model_path == GGUF
    assert live_engine.generation == gen + 1
    assert "pong" in ask(port, {"max_tokens": 20, "messages": [
        {"role": "user", "content": "Reply with exactly one word: pong"}]})["content"][-1]["text"].lower()


@live
def test_live_watchdog_recovers_killed_splash(live_engine, serve):
    port = serve(live_engine)
    gen = live_engine.generation
    threading.Thread(target=live_engine.watch, daemon=True).start()
    t = time.time()
    live_engine.splash.proc.kill()            # 相当于 kill -9
    while time.time() - t < 90 and not (live_engine.ready and live_engine.generation > gen):
        time.sleep(0.5)
    took = time.time() - t
    print(f"kill -9 后 {took:.1f}s 恢复")
    assert live_engine.ready and took < 40
    assert "pong" in ask(port, {"max_tokens": 20, "messages": [
        {"role": "user", "content": "Reply with exactly one word: pong"}]})["content"][-1]["text"].lower()
