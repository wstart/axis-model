#!/usr/bin/env python3
"""Axis Model 服务：对外固定端口与模型名，推理交给 splash 或 strata 子进程。

splash / strata 负责推理本身（推测解码、前缀缓存、Anthropic / OpenAI 协议），
这里负责它们不管的部分：模型下载与双引擎调度切换、采样默认值与思考开关、
TPM 统计与请求上下文留存。客户端配置因此永远不必改：端口、axis_model 别名、dsh 用的
/chat/completions 路径都和以前一样。

  python3 server.py --model /path/to/mlx-model --port 1234

运行时接口：
  POST /v1/messages        Anthropic 协议（支持 stream），转发给 splash
  POST /chat/completions   OpenAI/DeepSeek 协议（dsh 用），转发给 splash
  POST /v1/responses       OpenAI Responses 协议（Codex 用），转发给 splash；
                           GET/DELETE /v1/responses/<id> 取、删 splash 存下的结果
  GET  /v1/models          模型列表
  GET  /stats              TPM / RPM / 缓存命中率 / 内存
  GET  /contexts           最近请求摘要
  GET  /contexts/<id>      某次请求的完整上下文
  GET  /config             当前采样参数
  POST /config             修改采样参数
  GET  /health             存活探测
  POST /install            在后台跑仓库的 install.sh（见 installer.py）；GET /install 看进度
  GET  /favicon.svg 等     网页界面的标签图标与 manifest：Axis 的，不转给 dsh
  其他路径                  网页界面（dsh，见 dsh_backend.py）：页面、/api 与 WebSocket
                           原样转给它
"""

from __future__ import annotations

import argparse
import html
import http.client
import json
import os
import re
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
import dsh_backend
import hub
import installer
import proxy


# ---------------- 内存统计 ----------------

def memory_stats(st: dict[str, Any] | None) -> dict[str, Any]:
    """splash 的 Metal 分配不计入系统 wired，只能读它 /status 里的计数。
    键名沿用 mlx_*，菜单栏应用按这些名字解析。单位 GiB（2^30 字节），与
    「128 GB 内存」的标称、活动监视器的读数一致。

    - active：splash 当前持有的 Metal 内存（模型权重 + 草稿 + KV cache）
    - peak  ：历史峰值，用来判断是否接近内存上限
    """
    out: dict[str, Any] = {}
    m = (st or {}).get("memory_actual") or {}
    if m:
        out["mlx_active_gb"] = round(m.get("current_bytes", 0) / 2**30, 2)
        out["mlx_peak_gb"] = round(m.get("peak_bytes", 0) / 2**30, 2)
    try:
        out["system_total_gb"] = round(os.sysconf("SC_PAGE_SIZE")
                                       * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        pass
    return out


def engine_stats(st: dict[str, Any] | None) -> dict[str, Any]:
    """splash 当前在忙什么、能接多长的上下文、机器热不热。splash 不可用时为空值。"""
    st = st or {}
    return {
        "context_limit": st.get("maximum_context_tokens") or (
            st.get("capabilities") or {}).get("max_context_tokens"),
        "active": [{"phase": r.get("phase"),
                    "prompt_tokens": r.get("prompt_tokens"),
                    "prompt_processed": r.get("prompt_processed"),
                    "generated": r.get("generated_tokens"),
                    "age_s": round((r.get("age_ms") or 0) / 1000, 1)}
                   for r in st.get("active_requests") or []],
        "thermal_state": st.get("thermal_state"),
        "memory_pressure": st.get("memory_pressure"),
    }



# ---------------- HTTP ----------------

ENGINE: backend.Backend | None = None
WEB: dsh_backend.Dsh | None = None
# 只服务本机：Host 必须是这几个名字之一（端口为本服务端口或省略）
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")
# splash 存下的 Responses 结果（previous_response_id 接着用的那些）
RESPONSE_ID = re.compile(r"/v1/responses/[\w-]+")
# 网页界面的标签图标与 manifest 由本服务给 Axis 的版本（dsh-axis/public/），dsh 的是 DeepSeek 的。
# 启动时读进内存：仓库常在桌面，运行时再去读可能卡在 macOS 的隐私授权上
BRAND_FILES = {path: ((dsh_backend.BUNDLE / "public" / path[1:]).read_bytes(), ctype)
               for path, ctype in (("/favicon.svg", "image/svg+xml"),
                                   ("/favicon-dark.svg", "image/svg+xml"),
                                   ("/manifest.webmanifest", "application/manifest+json"))}
# 本服务自己的路径；其余都是网页界面（dsh）的。/v1/ 下没有的路径仍回接口格式的 404
OWN_PATHS = ("/health", "/models", "/api/v0/models", "/stats", "/models/available",
             "/config", "/contexts", "/chat/completions", "/install", *BRAND_FILES)
OWN_PREFIXES = ("/v1/", "/hub/", "/contexts/", "/model/")
# 扫描模型目录同一时间只跑一份。目录在桌面时，macOS 的隐私授权没决定前（比如锁屏时）读目录
# 会一直卡着；菜单栏每次轮询都来一个请求，每个都卡住一个线程、占一个连接，几小时就把文件
# 描述符用光，整个服务连不上。后来的请求等 MODEL_SCAN_WAIT 秒拿不到就回 503
MODEL_SCAN = threading.Lock()
MODEL_SCAN_WAIT = 10
# 转给网页界面的请求等响应头最多这么久：dsh 卡住时（比如读文件卡在 macOS 的授权上）浏览器
# 拿到说明页，转发线程也不一直挂着。正常请求一两秒内就有响应头
WEB_HEADER_TIMEOUT = 120
# 逐跳的头：只管本服务与对端这一段连接，不转给另一头
HOP_HEADERS = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te",
               "trailer", "upgrade", "proxy-authorization", "proxy-authenticate"}


def own(path: str) -> bool:
    return path in OWN_PATHS or path.startswith(OWN_PREFIXES)


# 说明页（要登录、网页界面没在运行）的样子：Axis 的标志与配色，深色模式跟随系统
AXIS_MARK = ("<svg width=22 height=22 viewBox='0 0 24 24' fill=none stroke=currentColor "
             "stroke-width=1.8 stroke-linecap=round stroke-linejoin=round aria-hidden=true>"
             "<rect x=5 y=5 width=14 height=14 rx=3 />"
             "<path d='M9 2.5V5M15 2.5V5M9 19v2.5M15 19v2.5M2.5 9H5M2.5 15H5M19 9h2.5M19 15h2.5'/>"
             "<path d='M9.6 15.5 12 8.5l2.4 7M10.4 13.2h3.2'/></svg>")
PAGE_STYLE = """<style>
:root { --bg: #f5f6f8; --card: #fff; --line: #e3e5e9; --ink: #1f2328; --muted: #656d76;
        --btn: #1f2328; --btn-ink: #fff; color-scheme: light dark; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #111317; --card: #1b1e24; --line: #2c3038; --ink: #e6e8eb; --muted: #9aa1ab;
          --btn: #e6e8eb; --btn-ink: #111317; }
}
body { margin: 0; min-height: 100vh; background: var(--bg); color: var(--ink);
       font: 15px/1.7 -apple-system, "PingFang SC", sans-serif; }
main { box-sizing: border-box; max-width: 460px; margin: 14vh auto 0; padding: 28px 30px;
       background: var(--card); border: 1px solid var(--line); border-radius: 14px; }
@media (max-width: 500px) { main { margin: 8vh 16px 0; } }
header { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 14px; }
h1 { margin: 18px 0 6px; font-size: 19px; font-weight: 600; }
p { margin: 0 0 12px; color: var(--muted); }
button { font: inherit; font-size: 14px; padding: 6px 16px; border: 0; border-radius: 8px;
         background: var(--btn); color: var(--btn-ink); cursor: pointer; }
button:disabled { opacity: .45; cursor: default; }
pre { white-space: pre-wrap; max-height: 40vh; overflow: auto; margin: 0;
      font: 12px/1.5 ui-monospace, monospace; background: var(--bg); color: var(--ink);
      border: 1px solid var(--line); padding: 10px; border-radius: 8px; }
</style>"""

# 网页界面没在运行的说明页上的「重新安装」：点了 POST /install，之后轮询 GET /install 显示
# 输出。install.sh 中途会重启本服务，这期间请求失败是正常的，接着轮询；装完、网页界面
# 起来后提示从菜单栏进入（登录令牌只给菜单栏，见 dsh_backend.py）
INSTALL_PANEL = """
<p><button id=ib>运行 ./install.sh 重新安装</button>
<span id=is style='margin-left:10px'></span></p>
<pre id=il style='display:none'></pre>
<script>
const ib = document.getElementById('ib'), is = document.getElementById('is'),
      il = document.getElementById('il');
async function poll() {
  try {
    const st = await (await fetch('/install')).json();
    il.style.display = 'block';
    il.textContent = st.log;
    il.scrollTop = il.scrollHeight;
    if (!st.running) {
      const web = (await (await fetch('/health')).json()).web || {};
      if (web.status === 'running') {
        is.textContent = '完成：点菜单栏 Axis Model 的「网页」按钮进入';
        return;
      }
      if (web.status !== 'starting') {
        is.textContent = 'install.sh 已结束，网页界面仍没有运行，原因见下方输出';
        ib.disabled = false;
        return;
      }
    }
    is.textContent = '安装中，期间服务会重启一次，约 3–5 分钟…';
  } catch (e) {
    is.textContent = '服务重启中…';
  }
  setTimeout(poll, 2000);
}
ib.onclick = async () => {
  ib.disabled = true;
  is.textContent = '启动中…';
  const r = await fetch('/install', {method: 'POST', body: '{}',
                                     headers: {'Content-Type': 'application/json'}});
  const j = await r.json();
  if (!j.ok && r.status !== 409) {
    is.textContent = j.error;
    ib.disabled = false;
    return;
  }
  poll();
};
// 别的标签页里已经点过、正在装：接着显示进度
fetch('/install').then(r => r.json()).then(st => { if (st.running) { ib.disabled = true; poll(); } });
</script>"""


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

    def _refused(self, path: str, json_post: bool = True) -> bool:
        """拒绝本机程序以外的访问，已回错误时返回 True。本服务没有鉴权，防的是网页：

        - Host 必须是本机名：网页把自己的域名重绑到 127.0.0.1（DNS 重绑定）后，
          浏览器发来的 Host 仍是那个域名，靠这一条挡住它读 /contexts 等
        - 带 Origin 的只认本服务自己的页面（网页界面）：别的网页跨站发请求，
          浏览器都会带上它的 Origin
        - POST 必须是 application/json：网页不经预检就能跨站发出的 POST 只能是
          text/plain、表单这几种类型，挡住它切模型、触发下载。转给网页界面的请求
          不查这一条（json_post 为假）：它自己有令牌与 Cookie 认证，上传文件也不是 JSON
        """
        port = self.server.server_address[1]
        hosts = self.headers.get_all("Host") or []
        host = hosts[0].strip().lower() if len(hosts) == 1 else ""
        name, sep, p = host.rpartition(":")
        if not (host in LOCAL_HOSTS or (sep and name in LOCAL_HOSTS and p == str(port))):
            self._error(path, 403, "permission_error",
                        f"拒绝访问：Host「{', '.join(hosts) or '缺失'}」不是本机地址，"
                        f"本服务只接受 127.0.0.1、localhost 或 [::1]（端口 {port}）")
            return True
        origins = self.headers.get_all("Origin") or []
        if origins and (len(origins) > 1 or origins[0].strip().lower() not in (
                f"http://127.0.0.1:{port}", f"http://localhost:{port}")):
            self._error(path, 403, "permission_error",
                        f"拒绝访问：不接受来自 {', '.join(origins)} 的网页请求，"
                        f"只接受本服务自己的页面（http://127.0.0.1:{port}）")
            return True
        ctype = (self.headers.get("Content-Type") or "").strip()
        if json_post and self.command == "POST" and not ctype.lower().startswith("application/json"):
            self._error(path, 415, "invalid_request_error",
                        f"POST 请求的 Content-Type 必须是 application/json（收到：{ctype or '无'}）")
            return True
        return False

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
        if self._refused(path):
            return
        if not own(path):
            self._web()
        elif path == "/health":
            # 端口一启动就监听，模型在后台加载：这期间是 loading，不是 ok
            ready, loading = ENGINE.ready, ENGINE.loading
            self._json({"status": "ok" if ready else "loading" if loading else "standby",
                        "model": ENGINE.model_id if ready else (loading or {}).get("model", ""),
                        "model_path": ENGINE.model_path if ready else "",
                        "format": ENGINE.format if ready else "",
                        "vision": ENGINE.vision if ready else False,
                        "engine": getattr(ENGINE, "engine", "") or None,
                        "error": str(ENGINE._load_error) if ENGINE._load_error else "",
                        "loading": loading, "pending": ENGINE.pending,
                        "web": WEB.status() if WEB else {"status": "off", "error": "", "url": ""}})
        elif path in ("/v1/models", "/api/v0/models", "/models"):
            # 客户端按 input_modalities 决定给不给上传图片
            vision = getattr(ENGINE, "vision", True)
            owner = getattr(ENGINE, "engine", "") or "splash"
            modal = {"vision": vision,
                     "input_modalities": ["text", "image", "pdf"] if vision else ["text"]}
            self._json({"object": "list", "data": [
                {"id": backend.MODEL_ALIAS, "object": "model", "type": "llm",
                 "state": "loaded", "owned_by": owner,
                 "backing_model": ENGINE.model_id, **modal},
                {"id": ENGINE.model_id, "object": "model", "type": "llm",
                 "state": "loaded", "owned_by": owner, **modal},
            ]})
        elif RESPONSE_ID.fullmatch(path):
            self._passthrough("GET", path)
        elif path == "/stats":
            st = getattr(ENGINE, "active_engine", ENGINE.splash).status()     # 内存与运行状态取自同一次 /status
            s = ENGINE.stats.snapshot()
            s["model"] = ENGINE.model_id
            s["engine"] = getattr(ENGINE, "engine", "") or None
            s.update(memory_stats(st))
            s.update(engine_stats(st))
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
            if not MODEL_SCAN.acquire(timeout=MODEL_SCAN_WAIT):
                self._json({"error": "上一次扫描模型目录还没完成（读目录卡住了？），稍后再试"}, 503)
                return
            try:
                models = backend.discover_models(backend.MODEL_ROOTS)
            finally:
                MODEL_SCAN.release()
            self._json({"current": ENGINE.model_id if ENGINE.ready else "",
                        "current_path": ENGINE.model_path if ENGINE.ready else "",
                        "models": models})
        elif path == "/config":
            self._json(ENGINE.cfg.as_dict())
        elif path == "/install":
            self._json(installer.status())
        elif path in BRAND_FILES:
            data, ctype = BRAND_FILES[path]
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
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
        if not own(path):
            # 请求体原样转给网页界面，不在这里读；拒绝时没读的字节还在连接上，这条连接不再用
            if self._refused(path, json_post=False):
                self.close_connection = True
            else:
                self._web()
            return
        # 先把请求体读完再检查：拒绝后连接还要接着用，不能把没读的字节留在上面
        body = self._body()
        if self._refused(path):
            return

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

        if path == "/install":
            r = installer.start()
            self._json(r, 200 if r["ok"] else 409)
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
            req_engine = body.get("engine") or "auto"
            if not isinstance(req_engine, str) or req_engine not in ("auto", "splash", "strata"):
                self._json({"ok": False, "pending": False,
                            "error": f"不支持的引擎：{req_engine}",
                            "message": f"不支持的引擎：{req_engine}",
                            "model": ENGINE.model_id if ENGINE.ready else "",
                            "engine": getattr(ENGINE, "engine", "") or None}, 400)
                return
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
                            "model": ENGINE.model_id if ENGINE.ready else "",
                            "engine": getattr(ENGINE, "engine", "") or None}, 400)
                return
            msg = ENGINE.load(target, mid, engine=req_engine)
            # 看结果状态而不是看消息措辞：失败时原模型保持（回滚），ok 为 False；
            # 草稿在下载、下完自动切换时 pending 为 True
            want = str(Path(target).expanduser())
            cur_engine = getattr(ENGINE, "engine", "") or None
            ok = (ENGINE.ready and ENGINE.model_path == want
                  and not msg.startswith("加载失败")
                  and (req_engine == "auto" or cur_engine == req_engine))
            self._json({"ok": ok,
                        "pending": bool(ENGINE.pending and ENGINE.pending["path"] == want),
                        "message": msg, "model": ENGINE.model_id if ENGINE.ready else "",
                        "engine": cur_engine})
            return

        self._json({"error": f"未知路径 {path}"}, 404)

    def do_DELETE(self):
        assert ENGINE
        path = self.path.split("?")[0]
        if self._refused(path):
            return
        if RESPONSE_ID.fullmatch(path):
            self._passthrough("DELETE", path)
        elif not own(path):
            self._web()
        else:
            self._json({"error": f"未知路径 {path}"}, 404)

    def do_HEAD(self):
        """网页界面的页面与静态资源会用到 HEAD；本服务自己的接口不提供。"""
        path = self.path.split("?")[0]
        if self._refused(path):
            return
        if own(path):
            self.send_error(405)
        else:
            self._web()

    # -- 网页界面 --

    def _page(self, code: int, title: str, text: str, extra: str = ""):
        """给浏览器看的一页说明（网页界面没起来、要登录时）。extra 是附在后面的 HTML。"""
        data = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
                f"<title>{html.escape(title)} · Axis Model</title>"
                "<link rel=icon href='/favicon.svg'>" + PAGE_STYLE +
                f"<main><header>{AXIS_MARK} Axis Model</header>"
                f"<h1>{html.escape(title)}</h1><p>{html.escape(text)}</p>{extra}</main>").encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _web_down(self, why: str, offer_install: bool = False):
        """offer_install：重跑 install.sh 能修好的情况（没启用、没装好、起不来），页上给个按钮。"""
        self.close_connection = True        # 请求体（若有）没读
        if "text/html" in (self.headers.get("Accept") or ""):
            self._page(503, "网页界面没有在运行", why + "。模型接口不受影响。",
                       INSTALL_PANEL if offer_install else "")
        else:
            self._json({"error": {"message": f"网页界面没有在运行：{why}",
                                  "type": "overloaded_error"}}, 503)

    def _web(self):
        """模型接口以外的请求交给网页界面（dsh）。请求原样转过去，Host 也不改：dsh 按它
        校验来源、给 Cookie 记归属；响应边收边回。WebSocket 升级后两头直接对接字节。"""
        if WEB is None:
            self._web_down("服务启动时没有启用网页界面，重新运行一次 ./install.sh 即可",
                           offer_install=True)
            return
        if WEB.state != "running":
            self._web_down(WEB.error or {"starting": "正在启动，几秒后刷新本页"}.get(
                WEB.state, "已停止"), offer_install=WEB.state in ("missing", "failed"))
            return
        if (self.headers.get("Upgrade") or "").lower() == "websocket":
            self._web_tunnel()
            return
        # 页面要换标题（见下），不让 dsh 压缩：首页不到 1 KB，资源与接口照常压缩
        page = "text/html" in (self.headers.get("Accept") or "")
        conn = http.client.HTTPConnection("127.0.0.1", WEB.port, timeout=WEB_HEADER_TIMEOUT)
        try:
            conn.putrequest(self.command, self.path, skip_host=True, skip_accept_encoding=True)
            for k, v in self.headers.items():
                if k.lower() not in HOP_HEADERS and not (page and k.lower() == "accept-encoding"):
                    conn.putheader(k, v)
            conn.endheaders()
            sock = conn.sock
            left = int(self.headers.get("Content-Length") or 0)
            while left > 0:
                chunk = self.rfile.read(min(left, 65536))
                if not chunk:
                    raise ConnectionResetError("浏览器在请求体发完前断开")
                conn.send(chunk)
                left -= len(chunk)
            resp = conn.getresponse()
            # 上限只管等响应头：之后的流式响应（dsh 的事件流）两段之间隔多久都正常
            sock.settimeout(None)
        except TimeoutError:
            conn.close()
            self._web_down(f"{WEB_HEADER_TIMEOUT} 秒没有响应，稍后刷新本页")
            return
        except (OSError, http.client.HTTPException) as e:
            conn.close()
            self._web_down(f"连不上：{e}")
            return
        try:
            if (resp.status == 401 and self.command == "GET"
                    and "text/html" in (self.headers.get("Accept") or "")):
                # dsh 自己的提示是「重新打开 dsh web 打印的网址」，用户看不到那个网址
                resp.read()
                self._page(401, "需要登录", "点菜单栏 Axis Model 的「网页」按钮，它会带着登录"
                           "令牌打开本页。每个浏览器登录一次，30 天内有效。")
                return
            html_page = None
            if (self.command == "GET" and resp.status == 200 and not resp.getheader("Content-Encoding")
                    and (resp.getheader("Content-Type") or "").startswith("text/html")):
                # 首页标题 dsh 写的是 DeepSeek Harness。页面加载后 Axis 的插件也会改，这里先改好，
                # 免得标签上先闪一下
                html_page = resp.read().replace(b"<title>DeepSeek Harness</title>",
                                                b"<title>Axis Model</title>")
            # 状态行之后的头全部照搬 dsh 的（含 Date），这里不再加自己的
            self.send_response_only(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_HEADERS and not (
                        html_page is not None and k.lower() == "content-length"):
                    self.send_header(k, v)
            if html_page is not None:
                self.send_header("Content-Length", str(len(html_page)))
                self.end_headers()
                self.wfile.write(html_page)
                return
            has_body = self.command != "HEAD" and resp.status not in (204, 304)
            chunked = has_body and resp.getheader("Content-Length") is None
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while has_body:
                data = resp.read1(65536)
                if not data:
                    break
                if chunked:
                    self._chunk(data)
                else:
                    self.wfile.write(data)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
        except (OSError, http.client.HTTPException):
            self.close_connection = True        # 浏览器中途走了，或 dsh 中途断开（重启时）
        finally:
            conn.close()

    def _web_tunnel(self):
        """WebSocket：握手原样转过去，之后两头直接对接字节，直到一方关闭。浏览器收到
        101 之前不会发帧，所以读请求头时缓冲里不会多读进别的字节。"""
        assert WEB
        self.close_connection = True
        try:
            up = socket.create_connection(("127.0.0.1", WEB.port), timeout=5)
        except OSError as e:
            self._web_down(f"连不上：{e}")
            return
        up.settimeout(None)
        head = self.requestline + "\r\n" + "".join(
            f"{k}: {v}\r\n" for k, v in self.headers.items()) + "\r\n"
        peer = {self.connection: up, up: self.connection}
        try:
            up.sendall(head.encode("latin-1"))      # 头按 latin-1 解析的，原样编回去
            while True:
                readable, _, _ = select.select(list(peer), [], [])
                for s in readable:
                    data = s.recv(65536)
                    if not data:
                        return
                    peer[s].sendall(data)
        except OSError:
            pass
        finally:
            up.close()

    # -- 转发 --

    def _passthrough(self, method: str, path: str):
        """原样取自活跃推理引擎，状态码与 Content-Type 照搬（splash 存下的 Responses 结果）。"""
        assert ENGINE
        port = getattr(ENGINE, "active_engine", ENGINE.splash).port
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request(method, path)
            resp = conn.getresponse()
            data = resp.read()
        except (OSError, http.client.HTTPException) as e:
            self._error(path, 503, "overloaded_error", f"推理引擎不可用：{e}")
            return
        finally:
            conn.close()
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.getheader("Content-Type") or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _upstream(self, upath: str, body: dict[str, Any]
                  ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        """把请求发给 splash 的 upath，等到响应头。

        非流式请求要等整段生成完才有响应头。等待期间探测客户端是否断开：
        客户端超时放弃后若不掐断，splash 会一直生成到 max_tokens，后面的
        请求全得排队，客户端重试时同一个活还会叠着做。
        """
        assert ENGINE
        port = getattr(ENGINE, "active_engine", ENGINE.splash).port
        conn = http.client.HTTPConnection("127.0.0.1", port)
        holder: dict[str, Any] = {}

        def _run():
            try:
                conn.request("POST", upath, json.dumps(body).encode(),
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

    def _warmup(self, upath: str, body: dict[str, Any]) -> dict[str, int]:
        """工具段预热。返回的字典在预热做完后记下它实际预填的 token 数（算预填速度用）。

        Qwen 模板先渲染 tools（同一个客户端的工具跨项目相同），再接 system（里面有随
        项目、会话变的路径）。splash 只在「生成提示之前最后一个完整 32 token 页」、只留
        最后一个的滚动检查点（每 4096 token）和并发请求的分叉处存可复用的状态，新项目的
        首个请求在 system 里与已缓存的会话分叉时，分叉点之前往往没有状态可接，只能从头
        预填（27B 上 1.4 万 token 实测 48 秒）。

        这组工具在当前模型下第一次出现时，另发一个只带工具的极短请求，与真实请求同时进
        splash：两者正好在工具段末尾分叉，splash 在那里存下状态，此后每个新项目的首个
        请求都从工具段末尾接着算（实测 48 → 19 秒）。不先等预热做完：那样预热自己的复用点
        约有四分之一的概率落在工具段末尾之后，真实请求只能从更早的滚动检查点接着算，
        这一次反而慢 20%–30%；同时发出时 splash 按两者共享的前缀安排状态，没有这个问题。
        客户端中途断开只取消真实请求，预热照常做完，留给下一次。

        代价：splash 不在离已有状态不足 2048 token 处再存状态，所以第三个起的新项目也从
        工具段末尾算，而不是从前两个项目在 system 里的分叉处（27B 上多算几百 token，
        约 2.5 秒）。
        """
        done: dict[str, int] = {}
        key = proxy.claim_warmup(upath, body, getattr(ENGINE, "generation", 0))
        if not key:
            return done
        wbody = proxy.warmup_body(upath, body)
        port = getattr(ENGINE, "active_engine", ENGINE.splash).port

        def run():
            t = time.time()
            conn = http.client.HTTPConnection("127.0.0.1", port)
            try:
                conn.request("POST", upath, json.dumps(wbody).encode(),
                             {"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read()
            except (OSError, http.client.HTTPException) as e:
                proxy.release_warmup(key)       # 没做成，下次同一组工具再试
                print(f"[预热] 失败：{e}", flush=True)
                return
            finally:
                conn.close()
            if resp.status != 200:
                proxy.release_warmup(key)
                print(f"[预热] 失败：HTTP {resp.status} {data[:300]!r}", flush=True)
                return
            tap = proxy.Tap()
            try:
                tap.event(json.loads(data))
            except ValueError:
                pass
            done["prefilled"] = tap.in_tok - tap.cached
            print(f"[预热] {len(wbody['tools'])} 个工具：in={tap.in_tok} (缓存{tap.cached}) "
                  f"{time.time() - t:.1f}s", flush=True)

        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.05)        # 让预热先进 splash，真实请求随后到，接它在分叉处留下的状态
        return done

    def _proxy(self, path: str, body: dict[str, Any]):
        assert ENGINE
        t0 = time.time()
        proxy.prepare_body(body, ENGINE.cfg, path, vision=getattr(ENGINE, "vision", True),
                           engine=getattr(ENGINE, "engine", "") or "splash")
        upath = proxy.FORWARD[path]
        warm = self._warmup(upath, body)
        try:
            conn, resp = self._upstream(upath, body)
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
                        elif path == "/v1/responses":
                            event = "event: response.failed\ndata: " + json.dumps(
                                {"type": "response.failed", "response": {
                                    "status": "failed",
                                    "error": {"code": "server_error", "message": msg}}},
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
        # 首字耗时只有流式量得到；解码速度按首字之后的时间算，不掺预填与排队
        stream = bool(body.get("stream"))
        ttft = round(tap.first - t0, 2) if stream and tap.first else None
        decode_s = t0 + elapsed - tap.first if ttft is not None and tap.out_tok > 1 else 0.0
        decode_tps = round(tap.out_tok / decode_s, 1) if decode_s > 0 else None
        # 首字耗时里含着预热的预填（真实请求等它算完工具段），预热算的 token 也要计入，
        # 否则预填速度被拉低
        ENGINE.stats.record(tap.in_tok, tap.out_tok, tap.cached, ttft=ttft,
                            decode_s=decode_s or None,
                            prefilled=tap.in_tok - tap.cached + warm.get("prefilled", 0))
        # Responses 的对话在 input（可以只是一句话），系统提示在 instructions
        inp = body.get("input")
        messages = body["messages"] if "messages" in body else (
            inp if isinstance(inp, list) else [{"role": "user", "content": inp}])
        ENGINE.stats.record_context({
            "id": uuid.uuid4().hex,
            "time": t0,
            "model": ENGINE.model_id,
            "messages": messages,
            "system": body.get("system", body.get("instructions")),
            "tools": body.get("tools"),
            "preview": proxy.preview(body),
            "raw_output": "".join(tap.text),
            "input_tokens": tap.in_tok,
            "output_tokens": tap.out_tok,
            "cached_tokens": tap.cached,
            "duration": round(elapsed, 2),
            "tps": round(tap.out_tok / elapsed, 1) if elapsed > 0 else 0,
            "ttft": ttft,
            "decode_tps": decode_tps,
            "stream": stream,
            "stop_reason": tap.stop,
            "sampling": {k: body.get(k) for k in ("temperature", "top_p", "top_k")},
            "enable_thinking": (body.get("chat_template_kwargs") or {}).get(
                "enable_thinking",
                (body.get("chat_template_kwargs") or {}).get("reasoning_effort") not in (
                    None, "none", "off")),
        })
        print(f"[请求] in={tap.in_tok} (缓存{tap.cached}) out={tap.out_tok} "
              f"{elapsed:.1f}s {tap.out_tok / elapsed if elapsed else 0:.1f}tok/s "
              + (f"首字{ttft:.2f}s 解码{decode_tps}tok/s " if ttft is not None else "")
              + f"stop={tap.stop}", flush=True)


def main():
    global ENGINE, WEB
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型目录（MLX 或 GGUF）")
    ap.add_argument("--model-id", default="local", help="对外显示的模型名，留空或 local 时用目录名")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--context-dir", default="", help="完整上下文落盘目录，留空则只存内存")
    ap.add_argument("--cache-dir", default="", help="前缀缓存存盘目录，留空则不持久化")
    ap.add_argument("--model-root", action="append", default=[],
                    help="扫描可切换模型的目录，可重复")
    ap.add_argument("--dsh", default="", help="网页界面 dsh 的私有安装目录（install-dsh.sh 装的），"
                                              "留空则不起网页界面")
    ap.add_argument("--dsh-sessions", default="", help="dsh 对话记录目录，留空则放在 dsh 自己的目录里")
    ap.add_argument("--engine", choices=("auto", "splash", "strata"), default="auto",
                    help="推理引擎：auto（默认，splash 优先）| splash | strata")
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
    threading.Thread(target=ENGINE.startup, args=(args.model, args.model_id, state, args.engine),
                     daemon=True).start()
    threading.Thread(target=ENGINE.watch, daemon=True).start()
    if args.dsh:
        # dsh 监听对外端口 +2（+1 是 splash）；登录网址与状态文件一样按端口分开
        WEB = dsh_backend.Dsh(Path(args.dsh).expanduser(), args.port + 2, args.port,
                              Path(args.dsh_sessions).expanduser() if args.dsh_sessions else None,
                              backend.STATE_DIR / f"dsh-login-{args.port}.url")
        threading.Thread(target=WEB.run, daemon=True).start()

    # launchd 停服务发的是 SIGTERM：先让推理引擎把前缀缓存写盘再退出，下次启动直接接上
    def _on_term(signum, frame):
        if WEB:
            print("[退出] 停止网页界面…", flush=True)
            WEB.stop()
        if ENGINE:
            print("[退出] 停止推理引擎（缓存先写盘）…", flush=True)
            if hasattr(ENGINE, "stop"):
                ENGINE.stop()
            else:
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
