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


# ---------- 下载进度必须反映真实下载量 ----------

import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SIZE = 256 << 20            # 虚拟文件 256 MiB，内容按偏移现算，不占磁盘


class _Throttled(BaseHTTPRequestHandler):
    """支持 Range 的限速文件服务，记录实际发出的字节数。"""
    protocol_version = "HTTP/1.1"
    sent = 0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _range(self):
        r = self.headers.get("Range")
        if not r:
            return 0, SIZE - 1
        a, _, b = r.split("=", 1)[1].partition("-")
        return int(a), (int(b) if b else SIZE - 1)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(SIZE))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        a, b = self._range()
        self.send_response(206 if self.headers.get("Range") else 200)
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Content-Range", f"bytes {a}-{b}/{SIZE}")
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        chunk = bytes(range(256)) * 256                 # 64 KiB，非零，避免被当成空洞
        pos = a
        try:
            while pos <= b:
                n = min(len(chunk), b - pos + 1)
                self.wfile.write(chunk[:n])
                with _Throttled.lock:
                    _Throttled.sent += n
                pos += n
                time.sleep(0.05)                        # 每连接约 1.3 MB/s
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.mark.skipif(not shutil.which("aria2c"), reason="需要 aria2c")
def test_progress_matches_bytes_actually_downloaded(tmp_path):
    """多段并发写入时 APFS 会给每个写入流预留空间，按实占块统计会把进度虚报
    上百 MB（大文件可达数 GB），之后又长时间不涨，被误判为卡死而反复重启。"""
    _Throttled.sent = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Throttled)
    srv.daemon_threads = True
    srv.handle_error = lambda *a: None          # aria2c 被终止时的连接重置不算错误
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    # 3 个分片同时下，每个 8 段：与 hfgrab 下大模型时的写入方式一致
    files = [{"path": f"model-{i}.safetensors", "size": SIZE, "url": f"{base}/model-{i}.safetensors"}
             for i in range(3)]
    listing = hfgrab.build_aria_input("o/r", files, tmp_path, "main", False, None)
    proc = hfgrab.run_aria(listing, tmp_path, threads=8, jobs=5)
    try:
        time.sleep(5)
        measured, sent = hfgrab.dir_size(tmp_path), _Throttled.sent
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        srv.shutdown()
    assert sent > 0
    # 不能多报，也不能因为统计滞后而几乎不涨
    assert measured <= sent + (2 << 20), f"进度 {measured >> 20} MiB，实际只收到 {sent >> 20} MiB"
    assert measured >= sent * 0.4, f"进度 {measured >> 20} MiB 远低于实际 {sent >> 20} MiB"


# ---------- ModelScope 查询要扛住网络抖动 ----------

import io
import json
import urllib.error


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _listing():
    return _Resp(json.dumps({"Code": 200, "Data": {"Files": [
        {"Path": "model.safetensors", "Size": 5, "Sha256": SHA, "Type": "blob"}]}}).encode())


def test_modelscope_query_retries_transient_errors(monkeypatch):
    """查询偶发失败时原先直接当作「没有」，整仓静默退回镜像，大模型要多下几个小时。"""
    calls = []

    def flaky(req, timeout=0):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError("timed out")
        return _listing()

    monkeypatch.setattr(hfgrab.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(hfgrab.time, "sleep", lambda s: None)
    assert hfgrab.modelscope_files("o/r") == {"model.safetensors": {"size": 5, "sha256": SHA}}


def test_modelscope_missing_repo_is_not_an_error(monkeypatch):
    """仓库不存在（404）是确定的答案，不必重试，也和查询失败区分开。"""
    calls = []

    def not_found(req, timeout=0):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(hfgrab.urllib.request, "urlopen", not_found)
    monkeypatch.setattr(hfgrab.time, "sleep", lambda s: None)
    assert hfgrab.modelscope_files("o/r") == {}
    assert len(calls) == 1


def test_modelscope_unreachable_returns_none(monkeypatch):
    def down(req, timeout=0):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(hfgrab.urllib.request, "urlopen", down)
    monkeypatch.setattr(hfgrab.time, "sleep", lambda s: None)
    assert hfgrab.modelscope_files("o/r") is None


# ---------- 断点续传不能把未下完的文件当成已完成 ----------

def test_build_aria_input_does_not_skip_file_with_aria2_control(tmp_path):
    """多段写到末尾分片时稀疏文件 st_size 会提前等于 f['size']，只要旁边还有 .aria2 控制文件就必须续传。"""
    partial = tmp_path / "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf"
    partial.write_bytes(b"\x00" * 1024)
    partial.with_name(partial.name + ".aria2").write_bytes(b"ctrl")

    sub = tmp_path / "tokenizer-compat"
    sub.mkdir()
    sub_partial = sub / "tokenizer.json"
    sub_partial.write_bytes(b"{}")
    sub_partial.with_name(sub_partial.name + ".aria2").write_bytes(b"ctrl")

    done = tmp_path / "mmproj-Qwen4-35B-A3B-BF16.gguf"
    done.write_bytes(b"x" * 512)

    files = [
        {"path": partial.name, "size": 1024},
        {"path": "tokenizer-compat/tokenizer.json", "size": 2},
        {"path": done.name, "size": 512},
    ]
    listing = hfgrab.build_aria_input("o/r", files, tmp_path, "main", False, None).read_text()
    assert f"out={partial.name}" in listing
    assert "out=tokenizer.json" in listing
    assert f"out={done.name}" not in listing


def test_download_retries_when_aria2_remains_above_995_percent(tmp_path, monkeypatch):
    """哪怕已下超过 99.5%，只要目录里仍有 .aria2 且 aria2c 非零退出（如 Xet 签名过期 403/码 22），必须重试。"""
    dest = tmp_path / "Qwen4-model"
    dest.mkdir()
    weight = dest / "model.safetensors"
    weight.write_bytes(b"\x00" * 1000)
    ctrl = dest / "model.safetensors.aria2"
    ctrl.write_bytes(b"ctrl")

    monkeypatch.setattr(hfgrab, "modelscope_files", lambda repo: {})
    monkeypatch.setattr(hfgrab, "repo_info", lambda repo, is_dataset=False: {
        "id": repo, "downloads": 0, "sha": "main",
        "files": [{"path": "model.safetensors", "size": 1000, "sha256": None}],
        "total": 1000,
    })
    monkeypatch.setattr(hfgrab.time, "sleep", lambda s: None)
    monkeypatch.setattr(hfgrab, "dir_size", lambda p: 996 if ctrl.exists() else 1000)

    runs = []

    class _Proc:
        def __init__(self, rc):
            self.returncode = rc

        def poll(self):
            return self.returncode

    def fake_run_aria(listing, d, threads, jobs):
        runs.append(listing.read_text())
        if len(runs) == 1:
            return _Proc(22)        # 首次模拟 HTTP 403，.aria2 仍在
        ctrl.unlink()               # 重试后下完并清掉 .aria2
        return _Proc(0)

    monkeypatch.setattr(hfgrab, "run_aria", fake_run_aria)
    rc = hfgrab.download("o/Qwen4-model", tmp_path, threads=1, jobs=1,
                         is_dataset=False, token=None, stall_limit=10, max_restarts=2)
    assert rc == 0
    assert len(runs) == 2
    assert "out=model.safetensors" in runs[0] and "out=model.safetensors" in runs[1]


def test_hub_downloader_status_rejects_non_zero_or_leftover_aria2(tmp_path, monkeypatch):
    """哪怕进度已达 98%，只要 hfgrab 非零退出或 .aria2 还在，Downloader 不能标为 done。"""
    dest = tmp_path / "Qwen4-model"
    dest.mkdir()
    ctrl = dest / "weight.gguf.aria2"
    ctrl.write_bytes(b"ctrl")

    dl = hub.Downloader(str(tmp_path))
    monkeypatch.setattr(dl, "_dir_gb", lambda p: 43.0)

    class _Proc:
        def __init__(self, rc):
            self.returncode = rc

        def poll(self):
            return self.returncode

    dl.proc = _Proc(1)
    dl.state = {"status": "running", "repo": "o/Qwen4-model", "dest": str(dest),
                "total_gb": 43.65, "started": time.time() - 10,
                "last_size": 0, "last_change": time.time()}
    assert dl.status()["status"] == "stopped"

    # 即使返回码 0，只要残留 .aria2 也不算 done
    dl.proc = _Proc(0)
    dl.state["status"] = "running"
    assert dl.status()["status"] == "stopped"

    # 清掉 .aria2 且返回码 0 才算 done（即使 total_gb 尚未回填为 0）
    ctrl.unlink()
    dl.state["status"] = "running"
    dl.state["total_gb"] = 0.0
    assert dl.status()["status"] == "done"
