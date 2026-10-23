#!/usr/bin/env python3
"""Axis Model 服务：对外固定端口与模型名，推理交给 splash 子进程。

splash 负责推理本身（DFlash2 推测解码、前缀缓存、Anthropic / OpenAI 协议），
这里负责它不管的部分：模型下载与切换、采样默认值与思考开关、TPM 统计与
请求上下文留存。客户端配置因此永远不必改：端口、axis_model 别名、dsh 用的
/chat/completions 路径都和以前一样。

  python3 server.py --model /path/to/mlx-model --port 1234

运行时接口：
  POST /v1/messages        Anthropic 协议（支持 stream），转发给 splash
  POST /chat/completions   OpenAI/DeepSeek 协议（dsh 用），转发给 splash
  GET  /v1/models          模型列表
  GET  /stats              TPM / RPM / 缓存命中率 / 内存
  GET  /contexts           最近请求摘要
  GET  /contexts/<id>      某次请求的完整上下文
  GET  /config             当前采样参数
  POST /config             修改采样参数
  GET  /health             存活探测
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import select
import signal
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# 下载子进程（hfgrab）继承这个环境变量，一律走镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import backend
import hub
import proxy


# ---------------- 内存统计 ----------------

def memory_stats() -> dict[str, Any]:
    """splash 的 Metal 分配不计入系统 wired，只能读它 /status 里的计数。
    键名沿用 mlx_*，菜单栏应用按这些名字解析。

    - active：splash 当前持有的 Metal 内存（模型权重 + 草稿 + KV cache）
    - peak  ：历史峰值，用来判断是否接近内存上限
    """
    out: dict[str, Any] = {}
    st = ENGINE.splash.status() if ENGINE else None
    m = (st or {}).get("memory_actual") or {}
    if m:
        out["mlx_active_gb"] = round(m.get("current_bytes", 0) / 1e9, 2)
        out["mlx_peak_gb"] = round(m.get("peak_bytes", 0) / 1e9, 2)
    try:
        out["system_total_gb"] = round(os.sysconf("SC_PAGE_SIZE")
                                       * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:
        pass
    return out



# ---------------- HTTP ----------------

ENGINE: backend.Backend | None = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle(self):
        # 客户端拿到想要的部分就直接断开（Claude Code 里按 Esc），keep-alive 连接上
        # 等下一个请求时会读到 RST。这不是错误，别往日志里打一整段 traceback
        try:
            super().handle()
        except ConnectionResetError:
            pass

    # -- 工具 --

    def _json(self, obj: Any, code: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, path: str, code: int, kind: str, message: str):
        """按路径所属协议的格式回错误。"""
        if path.startswith("/v1/messages"):
            self._json({"type": "error", "error": {"type": kind, "message": message}}, code)
        else:
            self._json({"error": {"message": message, "type": kind}}, code)

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", 0))
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n))
        except Exception:
            return {}

    def _chunk(self, data: bytes):
        self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _client_gone(self) -> bool:
        """客户端是否已断开。响应写完之前客户端不会再发数据，
        所以连接变得可读只可能是对端关闭（读到 EOF 或被重置）。"""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return bool(r) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    # -- 路由 --

    def do_GET(self):
        assert ENGINE
        path = self.path.split("?")[0]
        if path == "/health":
            # 端口一启动就监听，模型在后台加载：这期间是 loading，不是 ok
            ready, loading = ENGINE.ready, ENGINE.loading
            self._json({"status": "ok" if ready else "loading" if loading else "standby",
                        "model": ENGINE.model_id if ready else (loading or {}).get("model", ""),
                        "model_path": ENGINE.model_path if ready else "",
                        "format": ENGINE.format if ready else "",
                        "vision": ENGINE.vision if ready else False,
                        "error": str(ENGINE._load_error) if ENGINE._load_error else "",
                        "loading": loading, "pending": ENGINE.pending})
        elif path in ("/v1/models", "/api/v0/models", "/models"):
            self._json({"object": "list", "data": [
                {"id": backend.MODEL_ALIAS, "object": "model", "type": "llm",
                 "state": "loaded", "owned_by": "splash",
                 "backing_model": ENGINE.model_id},
                {"id": ENGINE.model_id, "object": "model", "type": "llm",
                 "state": "loaded", "owned_by": "splash"},
            ]})
        elif path == "/stats":
            s = ENGINE.stats.snapshot()
            s["model"] = ENGINE.model_id
            s.update(memory_stats())
            self._json(s)
        elif path == "/hub/search":
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            kw = (q.get("q") or [""])[0]
            mlx_only = (q.get("mlx") or ["1"])[0] != "0"
            if not kw:
                self._json({"error": "缺少查询词 q"}, 400)
            else:
                self._json({"query": kw,
                            "results": hub.search(kw, mlx_only=mlx_only)})
        elif path.startswith("/hub/info/"):
            repo = path[len("/hub/info/"):]
            self._json(hub.repo_info(repo))
        elif path == "/hub/status":
            st = backend.DOWNLOADER.status() if backend.DOWNLOADER else {"status": "unavailable"}
            st["log"] = backend.DOWNLOADER.tail_log() if backend.DOWNLOADER else ""
            self._json(st)
        elif path == "/models/available":
            self._json({"current": ENGINE.model_id if ENGINE.ready else "",
                        "current_path": ENGINE.model_path if ENGINE.ready else "",
                        "models": backend.discover_models(backend.MODEL_ROOTS)})
        elif path == "/config":
            self._json(ENGINE.cfg.as_dict())
        elif path == "/contexts":
            self._json({"contexts": ENGINE.stats.recent_contexts()})
        elif path.startswith("/contexts/"):
            cid = path.split("/contexts/", 1)[1]
            c = ENGINE.stats.context_by_id(cid)
            self._json(c or {"error": "not found"}, 200 if c else 404)
        else:
            self._json({"error": f"未知路径 {path}"}, 404)

    def do_POST(self):
        assert ENGINE
        path = self.path.split("?")[0]
        body = self._body()

        if path in proxy.FORWARD:
            # 待命模式下推理接口一律 503，管理接口（下载、切换模型）照常
            if not ENGINE.ready:
                self._error(path, 503, "model_not_loaded",
                            "当前没有加载模型。请在应用的「模型库」下载一个，"
                            "或用「指定目录」加载已有模型。"
                            + (f"（{ENGINE._load_error}）" if ENGINE._load_error else ""))
                return
            try:
                self._proxy(path, body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        if path == "/config":
            changed = ENGINE.cfg.update(body)
            for c in changed:
                print(f"[配置] {c}", flush=True)
            self._json({"ok": True, "changed": changed, "config": ENGINE.cfg.as_dict()})
            return

        if path == "/hub/download":
            if not backend.DOWNLOADER:
                self._json({"ok": False, "error": "下载器不可用"}, 400)
                return
            # 支持直接粘贴 hf-mirror / huggingface 的完整链接，
            # 以及 owner/repo/子目录（仓库把多个量化版本分目录放时只取其一）
            repo, subdir = hub.parse_repo_ref(body.get("repo") or "")
            subdir = body.get("subdir") or subdir
            # GGUF 仓库一个量化版本一份完整模型（27B 的整仓 472 GB），只下选中的那个
            variant = body.get("variant") or ""
            if not repo or "/" not in repo:
                self._json({"ok": False,
                            "error": "需要 owner/name 形式，或直接粘贴模型页链接"}, 400)
                return
            if "/" in variant or variant.startswith("."):
                self._json({"ok": False, "error": f"版本名不对：{variant}"}, 400)
                return
            self._json(backend.start_download(repo, subdir, variant))
            return

        if path == "/hub/resolve":
            repo, subdir = hub.parse_repo_ref(body.get("repo") or "")
            subdir = body.get("subdir") or subdir
            if not repo or "/" not in repo:
                self._json({"ok": False, "error": "无法识别，请粘贴模型页链接或 owner/name"}, 400)
                return
            info = hub.repo_info(repo, subdir=subdir)
            info["repo"] = repo + (f"/{subdir}" if subdir else "")
            info["ok"] = "error" not in info
            self._json(info)
            return

        if path == "/hub/stop":
            self._json(backend.DOWNLOADER.stop() if backend.DOWNLOADER else {"ok": False})
            return

        if path == "/model/inspect":
            self._json(backend.inspect_model_dir(body.get("path") or ""))
            return

        if path == "/model/switch":
            target = body.get("path") or ""
            mid = body.get("model_id") or ""
            if not target:
                # 只给 id 时在已发现的模型里查
                want = body.get("id") or ""
                for m in backend.discover_models(backend.MODEL_ROOTS):
                    if m["id"] == want:
                        target, mid = m["path"], want
                        break
            if not target:
                self._json({"ok": False, "pending": False, "error": "需要 path 或已知的 id",
                            "message": "需要 path 或已知的 id",
                            "model": ENGINE.model_id if ENGINE.ready else ""}, 400)
                return
            msg = ENGINE.load(target, mid)
            # 看结果状态而不是看消息措辞：失败时原模型保持（回滚），ok 为 False；
            # 草稿在下载、下完自动切换时 pending 为 True
            want = str(Path(target).expanduser())
            self._json({"ok": ENGINE.ready and ENGINE.model_path == want,
                        "pending": bool(ENGINE.pending and ENGINE.pending["path"] == want),
                        "message": msg, "model": ENGINE.model_id if ENGINE.ready else ""})
            return

        self._json({"error": f"未知路径 {path}"}, 404)

    # -- 转发 --

    def _upstream(self, path: str, body: dict[str, Any]
                  ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        """把请求发给 splash，等到响应头。

        非流式请求要等整段生成完才有响应头。等待期间探测客户端是否断开：
        客户端超时放弃后若不掐断，splash 会一直生成到 max_tokens，后面的
        请求全得排队，客户端重试时同一个活还会叠着做。
        """
        assert ENGINE
        conn = http.client.HTTPConnection("127.0.0.1", ENGINE.splash.port)
        holder: dict[str, Any] = {}

        def _run():
            try:
                conn.request("POST", proxy.FORWARD[path], json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
                holder["r"] = conn.getresponse()
            except Exception as e:      # noqa: BLE001
                holder["e"] = e

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        while th.is_alive():
            th.join(0.5)
            if th.is_alive() and self._client_gone():
                # 掐断到 splash 的连接，它随即取消这个请求
                if conn.sock:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                # 连接已死，别再在上面读下一个请求（否则日志里多一段 ConnectionResetError）
                self.close_connection = True
                print("[请求] 客户端已断开，已取消", flush=True)
                raise BrokenPipeError
        if "e" in holder:
            raise holder["e"]
        return conn, holder["r"]

    def _proxy(self, path: str, body: dict[str, Any]):
        assert ENGINE
        t0 = time.time()
        proxy.prepare_body(body, ENGINE.cfg, path)
        try:
            conn, resp = self._upstream(path, body)
        except BrokenPipeError:
            raise
        except (OSError, http.client.HTTPException) as e:
            # splash 刚崩溃或正在重启
            self._error(path, 503, "overloaded_error", f"推理引擎不可用：{e}")
            return

        tap = proxy.Tap()
        anthropic = path.startswith("/v1/messages")
        broken = False
        try:
            self.send_response(resp.status)
            for h in ("Content-Type", "Retry-After"):
                if resp.getheader(h):
                    self.send_header(h, resp.getheader(h))
            if not (resp.getheader("Content-Type") or "").startswith("text/event-stream"):
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                if resp.status == 200:
                    try:
                        tap.event(json.loads(data))
                    except ValueError:
                        pass
            else:
                # 原样转发；splash 每 2 秒发一次保活，客户端断开时写入会失败，
                # 由外层掐断上游连接
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    try:
                        chunk = resp.read1(65536)
                    except (OSError, http.client.HTTPException) as e:
                        # 响应头早已发出，不能再回 HTTP 500，按协议发 error 事件收尾
                        msg = f"推理引擎中途断开：{e}"
                        print(f"[流式] {msg}", flush=True)
                        if anthropic:
                            event = "event: error\ndata: " + json.dumps(
                                {"type": "error", "error": {"type": "api_error", "message": msg}},
                                ensure_ascii=False)
                        else:
                            event = "data: " + json.dumps(
                                {"error": {"message": msg, "type": "server_error"}},
                                ensure_ascii=False)
                        self._chunk((event + "\n\n").encode())
                        broken = True
                        break
                    if not chunk:
                        break
                    tap.feed(chunk)
                    self._chunk(chunk)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            print(f"[流式] 客户端已断开（已收 {tap.out_tok} token）", flush=True)
            raise
        finally:
            conn.close()

        if resp.status != 200 or broken or path.endswith("/count_tokens"):
            return
        elapsed = time.time() - t0
        ENGINE.stats.record(tap.in_tok, tap.out_tok, tap.cached)
        last_user = next((m for m in reversed(body.get("messages") or [])
                          if m.get("role") == "user"), {})
        content = last_user.get("content")
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if isinstance(b, dict))
        ENGINE.stats.record_context({
            "id": uuid.uuid4().hex,
            "time": t0,
            "model": ENGINE.model_id,
            "messages": body.get("messages"),
            "system": body.get("system"),
            "tools": body.get("tools"),
            "preview": content or "",
            "raw_output": "".join(tap.text),
            "input_tokens": tap.in_tok,
            "output_tokens": tap.out_tok,
            "cached_tokens": tap.cached,
            "duration": round(elapsed, 2),
            "tps": round(tap.out_tok / elapsed, 1) if elapsed > 0 else 0,
            "stream": bool(body.get("stream")),
            "stop_reason": tap.stop,
            "sampling": {k: body.get(k) for k in ("temperature", "top_p", "top_k")},
            "enable_thinking": body["chat_template_kwargs"]["enable_thinking"],
        })
        print(f"[请求] in={tap.in_tok} (缓存{tap.cached}) out={tap.out_tok} "
              f"{elapsed:.1f}s {tap.out_tok / elapsed if elapsed else 0:.1f}tok/s "
              f"stop={tap.stop}", flush=True)


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型目录（MLX 或 GGUF）")
    ap.add_argument("--model-id", default="local", help="对外显示的模型名，留空或 local 时用目录名")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--context-dir", default="", help="完整上下文落盘目录，留空则只存内存")
    ap.add_argument("--cache-dir", default="", help="前缀缓存存盘目录，留空则不持久化")
    ap.add_argument("--model-root", action="append", default=[],
                    help="扫描可切换模型的目录，可重复")
    args = ap.parse_args()

    # 先占住端口再加载模型。端口被占（另一个实例还在跑）时立刻退出并说清楚，
    # 而不是先花几十秒把模型加载进内存才发现；加载期间管理接口就已可用
    try:
        srv = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        print(f"[启动] 无法监听 {args.host}:{args.port}（{e.strerror or e}），多半已有一个服务"
              f"在运行：lsof -nP -iTCP:{args.port} -sTCP:LISTEN 查看。本进程退出，不加载模型",
              flush=True)
        raise SystemExit(1)

    if args.model_root:
        backend.MODEL_ROOTS[:] = args.model_root
    ctx_dir = Path(args.context_dir).expanduser() if args.context_dir else None
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    backend.DOWNLOADER = hub.Downloader(dest_root=backend.MODEL_ROOTS[0])
    # splash 只在本机回环上监听，端口紧挨着对外端口
    ENGINE = backend.Backend("", "", ctx_dir, cache_dir, port=args.port + 1)
    # 状态文件按端口分开：基准、测试实例也是命令行起的，共用一份会把线上服务记的模型覆盖掉
    state = backend.STATE_DIR / f"state-{args.port}.json"
    threading.Thread(target=ENGINE.startup, args=(args.model, args.model_id, state),
                     daemon=True).start()
    threading.Thread(target=ENGINE.watch, daemon=True).start()

    # launchd 停服务发的是 SIGTERM：先让 splash 把前缀缓存写盘再退出，下次启动直接接上
    def _on_term(signum, frame):
        if ENGINE:
            print("[退出] 停止推理引擎（缓存先写盘）…", flush=True)
            ENGINE.splash.stop()
        print("[退出] 完成", flush=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    print(f"[就绪] 管理接口 http://{args.host}:{args.port}，模型在后台加载", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[退出]", flush=True)


if __name__ == "__main__":
    main()
