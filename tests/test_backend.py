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


# ---------- 其他 ----------

def test_config_has_no_repetition_settings():
    """splash 不支持重复惩罚，面板上的这两项设了也不生效，删掉。"""
    assert not any(k.startswith("repetition") for k in backend.Config().as_dict())
