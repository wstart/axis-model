"""下载换源：只有 sha256 与大小都和 HuggingFace 一致的文件才改从 ModelScope 下。"""

from __future__ import annotations

import hfgrab
import hub

SHA = "392e8d466d56" + "0" * 52


def _files():
    return [
        {"path": "model.safetensors", "size": 335450584, "sha256": SHA},
        {"path": "config.json", "size": 937, "sha256": None},      # 非 LFS 小文件，没有 sha256
    ]


def test_matching_sha_goes_to_modelscope():
    files = _files()
    ms = {"model.safetensors": {"size": 335450584, "sha256": SHA},
          "config.json": {"size": 937, "sha256": "x" * 64}}
    assert hfgrab.use_modelscope("mlx-community/Qwen3-0.6B-4bit", files, ms) == 1
    assert files[0]["url"] == ("https://modelscope.cn/models/mlx-community/Qwen3-0.6B-4bit"
                               "/resolve/master/model.safetensors")
    # 小文件无从核对，留在镜像
    assert "url" not in files[1]


def test_mismatch_stays_on_mirror():
    for m in ({"size": 335450584, "sha256": "f" * 64},      # 内容不同
              {"size": 1, "sha256": SHA}):                   # 大小不同
        files = _files()
        assert hfgrab.use_modelscope("o/r", files, {"model.safetensors": m}) == 0
        assert "url" not in files[0]


def test_missing_on_modelscope_stays_on_mirror():
    files = _files()
    assert hfgrab.use_modelscope("o/r", files, None) == 0
    assert hfgrab.use_modelscope("o/r", files, {}) == 0


def test_subdir_paths_are_matched_in_full():
    files = [{"path": "8-bit/model.safetensors", "size": 5, "sha256": SHA, "local": "model.safetensors"}]
    hfgrab.use_modelscope("o/r", files, {"8-bit/model.safetensors": {"size": 5, "sha256": SHA}})
    assert files[0]["url"].endswith("/resolve/master/8-bit/model.safetensors")


def test_modelscope_links_are_recognized():
    for link in ("https://modelscope.cn/models/mlx-community/Qwen3-0.6B-4bit",
                 "https://www.modelscope.cn/models/mlx-community/Qwen3-0.6B-4bit/files",
                 "modelscope.cn/models/mlx-community/Qwen3-0.6B-4bit/summary"):
        assert hub.parse_repo_ref(link) == ("mlx-community/Qwen3-0.6B-4bit", "")
        assert hfgrab.parse_repo_id(link) == "mlx-community/Qwen3-0.6B-4bit"
    # 原有的镜像链接与子目录写法不受影响
    assert hub.parse_repo_ref("https://hf-mirror.com/o/r/tree/main/8-bit") == ("o/r", "8-bit")
