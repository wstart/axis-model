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
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# 下载子进程（hfgrab）继承这个环境变量，一律走镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import hub
import splash_backend
from splash_backend import SplashError
from stats import Stats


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


def inspect_model_dir(path: str) -> dict[str, Any]:
    """检查一个目录能否作为模型由 splash 加载，并读出关键信息。"""
    p = Path(path).expanduser()
    if not p.exists():
        return {"ok": False, "error": "路径不存在"}
    if not p.is_dir():
        return {"ok": False, "error": "不是目录"}
    if not (p / "config.json").exists():
        return {"ok": False, "error": "缺少 config.json（不是 MLX/HF 格式模型）"}
    shards = list(p.glob("*.safetensors"))
    if not shards:
        return {"ok": False, "error": "没有 .safetensors 权重文件（GGUF 格式不支持）"}
    if list(p.glob("*.aria2")) or list(p.glob("*.incomplete")):
        return {"ok": False, "error": "存在未完成的下载分片"}
    if not splash_backend.installed():
        return {"ok": False, "error": splash_backend.INSTALL_HINT}
    try:
        fam = splash_backend.family(p)
    except SplashError as e:
        return {"ok": False, "error": str(e)}

    info: dict[str, Any] = {
        "ok": True, "path": str(p), "id": p.name, "family": fam,
        "size_gb": round(sum(f.stat().st_size for f in shards) / 1e9, 2),
        "shards": len(shards),
    }
    try:
        cfg = json.loads((p / "config.json").read_text())
        t = cfg.get("text_config", cfg)
        info["arch"] = (cfg.get("architectures") or ["?"])[0]
        info["model_type"] = cfg.get("model_type")
        q = cfg.get("quantization") or {}
        info["quant"] = f"{q.get('bits')}bit" if q.get("bits") else "未量化(bf16/fp16)"
        ne = t.get("num_experts") or t.get("num_local_experts")
        info["moe"] = f"{ne}专家/激活{t.get('num_experts_per_tok')}" if ne else "dense"
        info["context"] = t.get("max_position_embeddings")
    except Exception as e:  # noqa: BLE001
        info["warning"] = f"config.json 解析失败：{e}"
    return info


def discover_models(roots: list[str]) -> list[dict[str, Any]]:
    """扫描目录，找出可用的 MLX 模型（有 config.json + safetensors 即算）。"""
    found: list[dict[str, Any]] = []
    for root in roots:
        rp = Path(root).expanduser()
        if not rp.is_dir():
            continue
        for d in sorted(rp.iterdir()):
            if not d.is_dir():
                continue
            if not (d / "config.json").exists():
                continue
            shards = list(d.glob("*.safetensors"))
            if not shards:
                continue
            # 还在下载的跳过
            if list(d.glob("*.aria2")) or list(d.glob("*.incomplete")):
                continue
            # splash 的草稿模型只给主模型配对用，不能单独加载，别列出来让人误选
            if "dflash_config" in (d / "config.json").read_text(errors="ignore"):
                continue
            size = sum(f.stat().st_size for f in shards)
            found.append({"id": d.name, "path": str(d),
                          "size_gb": round(size / 1e9, 1)})
    return found


def start_download(repo: str, subdir: str = "") -> dict[str, Any]:
    """开始下载，体积在后台补查。

    不在这里同步查 repo_info：那是一次网络往返，大仓库（如 73 个文件、
    159 GB）会拖到客户端超时，而 hfgrab 启动后自己就会查元数据。
    体积拿不到也不影响下载，只是进度条少个分母。
    """
    r = DOWNLOADER.start(repo, 0.0, subdir=subdir)
    if r.get("ok"):
        def _fill_size(rp: str = repo, sd: str = subdir):
            try:
                gb = hub.repo_info(rp, subdir=sd).get("size_gb", 0.0)
                if gb and DOWNLOADER.state.get("repo") == rp:
                    DOWNLOADER.state["total_gb"] = gb
                    print(f"[下载] 体积已确认 {rp}: {gb} GB", flush=True)
            except Exception as e:
                # 拿不到只是进度条少个分母，下载本身不受影响
                print(f"[下载] 体积查询失败 {rp}: {e}", flush=True)
        threading.Thread(target=_fill_size, daemon=True).start()
    return r


# ---------------- 可调参数 ----------------

class Config:
    """采样默认值，客户端没给时补上。Qwen 官方推荐：思考模式 temp=0.6/top_p=0.95/top_k=20。"""

    def __init__(self):
        self.temperature = 0.7
        self.top_p = 0.8
        self.top_k = 20
        self.min_p = 0.0
        self.repetition_penalty = 1.05
        self.repetition_context_size = 20
        self.max_tokens = 4096          # 客户端没给时的默认上限
        # 默认关闭思考：实测同样问题 47tok/2.8s → 2tok/0.4s，答案一致，
        # 工具调用正确性也不受影响。复杂推理任务可随时打开。
        self.enable_thinking = False

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    def update(self, data: dict[str, Any]) -> list[str]:
        changed = []
        for k, v in data.items():
            if not hasattr(self, k):
                continue
            old = getattr(self, k)
            try:
                if isinstance(old, bool):
                    v = bool(v)
                elif isinstance(old, int) and not isinstance(old, bool):
                    v = int(v)
                elif isinstance(old, float):
                    v = float(v)
            except (TypeError, ValueError):
                continue
            if v != old:
                setattr(self, k, v)
                changed.append(f"{k}: {old} → {v}")
        return changed


# ---------------- 转发 ----------------

# 对外路径 → splash 路径。dsh 不带 /v1 前缀，splash 只认带前缀的
FORWARD = {
    "/v1/messages": "/v1/messages",
    "/v1/messages/count_tokens": "/v1/messages/count_tokens",
    "/chat/completions": "/v1/chat/completions",
    "/v1/chat/completions": "/v1/chat/completions",
}


def prepare_body(body: dict[str, Any], cfg: Config, path: str) -> dict[str, Any]:
    """转发前改写请求体。

    - model 统一换成别名：客户端各报各的模型名（Claude Code 的后台任务会用
      haiku），splash 对不认识的名字一律回 404，而本服务同时只加载一个模型，
      没有按名路由的必要
    - 客户端没给的采样参数用面板上的设置补上
    - 思考开关以面板为准，除非请求自己在 chat_template_kwargs 里指定了：
      Qwen 模板默认思考，Anthropic 的 thinking 字段又压不过模板开关
    """
    body["model"] = MODEL_ALIAS
    if path.endswith("/count_tokens"):
        return body
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is None:
            body[k] = getattr(cfg, k)
    if not path.startswith("/v1/messages") and body.get("min_p") is None:
        body["min_p"] = cfg.min_p           # Anthropic 协议没有 min_p
    if body.get("max_tokens") is None and body.get("max_completion_tokens") is None:
        body["max_tokens"] = cfg.max_tokens
    kwargs = dict(body.get("chat_template_kwargs") or {})
    kwargs.setdefault("enable_thinking", cfg.enable_thinking)
    body["chat_template_kwargs"] = kwargs
    return body


class Tap:
    """从 splash 的响应里抠出 usage、正文和结束原因，用于统计与上下文留存。
    流式响应边转发边喂进来，两种协议、流式与否都在这里统一。"""

    def __init__(self):
        self.in_tok = 0         # 整段 prompt，含命中缓存的部分
        self.cached = 0
        self.out_tok = 0
        self.stop = ""
        self.text: list[str] = []
        self._buf = b""

    def feed(self, chunk: bytes):
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.strip()
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                try:
                    self.event(json.loads(line[5:]))
                except ValueError:
                    pass

    def event(self, ev: dict[str, Any]):
        t = ev.get("type")
        if t == "message":                              # Anthropic 非流式
            self._usage(ev.get("usage"))
            self.stop = ev.get("stop_reason") or ""
            for b in ev.get("content") or []:
                self._block(b)
        elif t == "message_start":
            self._usage((ev.get("message") or {}).get("usage"))
        elif t == "content_block_start":
            self._block(ev.get("content_block") or {})
        elif t == "content_block_delta":
            d = ev.get("delta") or {}
            self.text.append(d.get("text") or d.get("thinking") or d.get("partial_json") or "")
        elif t == "message_delta":
            self._usage(ev.get("usage"))
            self.stop = (ev.get("delta") or {}).get("stop_reason") or self.stop
        elif "choices" in ev:                           # OpenAI，流式与否
            for c in ev["choices"]:
                m = c.get("delta") or c.get("message") or {}
                self.text.append((m.get("reasoning_content") or "") + (m.get("content") or ""))
                for tc in m.get("tool_calls") or []:
                    f = tc.get("function") or {}
                    self.text.append(f"[tool_call {f['name']}] " if f.get("name") else "")
                    self.text.append(f.get("arguments") or "")
                self.stop = c.get("finish_reason") or self.stop
            self._usage(ev.get("usage"))

    def _block(self, b: dict[str, Any]):
        if b.get("type") == "tool_use":
            self.text.append(f"[tool_use {b.get('name')}] ")
            if b.get("input"):
                self.text.append(json.dumps(b["input"], ensure_ascii=False))
        else:
            self.text.append(b.get("text") or b.get("thinking") or "")

    def _usage(self, u: dict[str, Any] | None):
        if not u:
            return
        if "prompt_tokens" in u:                        # OpenAI：prompt_tokens 含缓存部分
            self.in_tok = u["prompt_tokens"]
            self.cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            self.out_tok = u.get("completion_tokens") or 0
            return
        # Anthropic：input_tokens 不含命中缓存的部分
        cached = u.get("cache_read_input_tokens") or 0
        total = (u.get("input_tokens") or 0) + cached + (u.get("cache_creation_input_tokens") or 0)
        if total:
            self.in_tok, self.cached = total, cached
        if u.get("output_tokens"):
            self.out_tok = u["output_tokens"]


# ---------------- 后端 ----------------

class Backend:
    """当前加载的模型。推理全在 splash 子进程里，这里只管加载、切换与运行状态。"""

    def __init__(self, model_path: str, model_id: str, ctx_dir: Path | None,
                 cache_dir: Path | None = None, port: int = 1235):
        self.model_path = ""
        self.model_id = model_id
        self.cfg = Config()
        self.stats = Stats(context_dir=ctx_dir)
        self.splash = splash_backend.Splash(port, cache_dir, MODEL_ALIAS)
        self._load_error: Exception | None = None
        self._lock = threading.Lock()
        self._pending: tuple[str, str] | None = None    # 等草稿下完再切过去的模型

        # 没有模型也要把服务起起来：下载模型的接口本身就跑在这个服务里，
        # 没模型就退出的话，新机器上用户永远没法通过应用下载第一个模型。
        if not splash_backend.installed():
            self._load_error = SplashError(splash_backend.INSTALL_HINT)
            print(f"[启动] {splash_backend.INSTALL_HINT}；进入待命模式", flush=True)
        elif not model_path or not (Path(model_path).expanduser() / "config.json").exists():
            print(f"[启动] 无可用模型（{model_path or '未指定'}），进入待命模式："
                  "管理接口可用，推理接口返回 503", flush=True)
        else:
            print(f"[启动] {self.load(model_path, model_id)}", flush=True)

    @property
    def ready(self) -> bool:
        """模型是否真的可用（待命模式下为 False）。"""
        return bool(self.model_path) and self.splash.alive

    def load(self, path: str, model_id: str = "") -> str:
        """加载或切换模型，返回给用户看的结果（失败时含「失败」二字）。

        旧模型还在服务时，先把检查和准备都做完（家族、草稿、准备目录）：缺草稿要
        下载几十分钟，这期间不能让服务待命。都通过了才停旧的起新的——两份
        几十 GB 的权重同时在内存里放不下。
        """
        p = Path(path).expanduser()
        with self._lock:
            t = time.time()
            self._pending = None        # 又选了别的模型，之前等草稿的那个不再自动切
            try:
                if not splash_backend.installed():
                    raise SplashError(splash_backend.INSTALL_HINT)
                if not (p / "config.json").exists():
                    raise SplashError(f"路径不存在或不是模型目录：{p}")
                draft = self._draft(splash_backend.family(p), p, model_id)
                prepared = splash_backend.prepare(p, draft)
            except (SplashError, OSError, subprocess.SubprocessError) as e:
                if self.ready:
                    print(f"[加载] 失败，当前模型不变：{e}", flush=True)
                else:
                    self._load_error = e
                    print(f"[加载] 失败，进入待命模式：{e}", flush=True)
                return f"加载失败：{e}"

            old = self.model_id if self.model_path else ""
            self.model_path = ""
            self.splash.stop()
            try:
                print(f"[加载] {p.name}（草稿 {draft.name}）", flush=True)
                self.splash.start(prepared, model_id or p.name)
            except (SplashError, OSError, subprocess.SubprocessError) as e:
                self._load_error = e
                print(f"[加载] 失败，进入待命模式：{e}", flush=True)
                return f"加载失败：{e}"
            self.model_path = str(p)
            self.model_id = model_id or p.name
            self._load_error = None      # 换上来的模型能用了，别再挂着之前的错误
            self.stats = Stats(context_dir=self.stats.context_dir)
            took = time.time() - t
            if old:
                print(f"[切换] {old} → {self.model_id}，耗时 {took:.1f}s", flush=True)
                return f"已切换到 {self.model_id}（{took:.1f}s）"
            return f"已加载 {self.model_id}（{took:.1f}s）"

    def _draft(self, fam: str, model_dir: Path, model_id: str) -> Path:
        """模型家族配套的草稿模型目录。没下载过就自动下，下完自动加载：
        每个新家族的模型第一次用都会碰到，不该让用户自己去查该配哪个。"""
        repo = splash_backend.draft_repo(fam)
        if not repo:
            raise SplashError(f"splash 还没有发布 {fam} 的草稿模型")
        # 草稿通常和模型放在同一个目录下
        draft = splash_backend.find_draft(repo, [str(model_dir.parent)] + MODEL_ROOTS)
        if draft:
            return draft
        r = start_download(repo) if DOWNLOADER else {"ok": False, "error": "下载器不可用"}
        if not r.get("ok"):
            raise SplashError(f"缺少配套的草稿模型 {repo}（1–4 GB），"
                              f"请在「模型库」下载：{r.get('error')}")
        self._pending = (str(model_dir), model_id)
        threading.Thread(target=self._load_after_download, args=(repo,), daemon=True).start()
        raise SplashError(f"缺少配套的草稿模型 {repo}（1–4 GB），已开始下载，下完自动"
                          + ("切换，当前模型继续可用" if self.ready else "加载"))

    def _load_after_download(self, repo: str):
        while DOWNLOADER.status().get("status") == "running":
            time.sleep(5)
        # 期间用户若又选了别的模型，_pending 已被清掉，就不去打扰
        pending = self._pending
        if pending and splash_backend.find_draft(repo, MODEL_ROOTS):
            print(f"[加载] {self.load(*pending)}", flush=True)


# ---------------- HTTP ----------------

ENGINE: Backend | None = None
MODEL_ROOTS: list[str] = ["~/Desktop/model"]
# 对外固定别名：客户端永远用这个名字，换模型不必改任何配置。
# 请求里带什么 model 值都照单接收（本服务同时只加载一个模型，
# 没有按名路由的必要），响应里回填这个别名以保持一致。
MODEL_ALIAS = "axis_model"
DOWNLOADER: "hub.Downloader | None" = None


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
            self._json({"status": "ok" if ENGINE.ready else "standby",
                        "model": ENGINE.model_id if ENGINE.ready else "",
                        "error": str(ENGINE._load_error) if ENGINE._load_error else ""})
        elif path in ("/v1/models", "/api/v0/models", "/models"):
            self._json({"object": "list", "data": [
                {"id": MODEL_ALIAS, "object": "model", "type": "llm",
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
            st = DOWNLOADER.status() if DOWNLOADER else {"status": "unavailable"}
            st["log"] = DOWNLOADER.tail_log() if DOWNLOADER else ""
            self._json(st)
        elif path == "/models/available":
            cur = ENGINE.model_id
            self._json({"current": cur, "current_path": ENGINE.model_path,
                        "models": discover_models(MODEL_ROOTS)})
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

        if path in FORWARD:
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
            if not DOWNLOADER:
                self._json({"ok": False, "error": "下载器不可用"}, 400)
                return
            # 支持直接粘贴 hf-mirror / huggingface 的完整链接，
            # 以及 owner/repo/子目录（仓库把多个量化版本分目录放时只取其一）
            repo, subdir = hub.parse_repo_ref(body.get("repo") or "")
            subdir = body.get("subdir") or subdir
            if not repo or "/" not in repo:
                self._json({"ok": False,
                            "error": "需要 owner/name 形式，或直接粘贴模型页链接"}, 400)
                return
            self._json(start_download(repo, subdir))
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
            self._json(DOWNLOADER.stop() if DOWNLOADER else {"ok": False})
            return

        if path == "/model/inspect":
            self._json(inspect_model_dir(body.get("path") or ""))
            return

        if path == "/model/switch":
            target = body.get("path") or ""
            mid = body.get("model_id") or ""
            if not target:
                # 只给 id 时在已发现的模型里查
                want = body.get("id") or ""
                for m in discover_models(MODEL_ROOTS):
                    if m["id"] == want:
                        target, mid = m["path"], want
                        break
            if not target:
                self._json({"ok": False, "error": "需要 path 或已知的 id"}, 400)
                return
            msg = ENGINE.load(target, mid)
            self._json({"ok": "失败" not in msg and "超时" not in msg,
                        "message": msg, "model": ENGINE.model_id})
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
                conn.request("POST", FORWARD[path], json.dumps(body).encode(),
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
        prepare_body(body, ENGINE.cfg, path)
        try:
            conn, resp = self._upstream(path, body)
        except BrokenPipeError:
            raise
        except (OSError, http.client.HTTPException) as e:
            # splash 刚崩溃或正在重启
            self._error(path, 503, "overloaded_error", f"推理引擎不可用：{e}")
            return

        tap = Tap()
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
    ap.add_argument("--model", required=True, help="模型目录")
    ap.add_argument("--model-id", default="local", help="对外暴露的模型名")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--context-dir", default="", help="完整上下文落盘目录，留空则只存内存")
    ap.add_argument("--cache-dir", default="", help="前缀缓存存盘目录，留空则不持久化")
    ap.add_argument("--model-root", action="append", default=[],
                    help="扫描可切换模型的目录，可重复")
    args = ap.parse_args()

    if args.model_root:
        MODEL_ROOTS[:] = args.model_root
    ctx_dir = Path(args.context_dir).expanduser() if args.context_dir else None
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    global DOWNLOADER
    DOWNLOADER = hub.Downloader(dest_root=MODEL_ROOTS[0])
    # splash 只在本机回环上监听，端口紧挨着对外端口
    ENGINE = Backend(args.model, args.model_id, ctx_dir, cache_dir, port=args.port + 1)

    # launchd 停服务发的是 SIGTERM：先让 splash 把前缀缓存写盘再退出，下次启动直接接上
    def _on_term(signum, frame):
        if ENGINE:
            print("[退出] 停止推理引擎（缓存先写盘）…", flush=True)
            ENGINE.splash.stop()
        print("[退出] 完成", flush=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[就绪] http://{args.host}:{args.port}  模型名={args.model_id}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[退出]", flush=True)


if __name__ == "__main__":
    main()
