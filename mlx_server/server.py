#!/usr/bin/env python3
"""MLX 推理服务：直接用 mlx-lm 跑本地模型，对外提供 Anthropic Messages API。

相比走 LM Studio，这里能拿到每个请求的完整上下文、精确 token 数，
并且所有采样参数都可以实时调整。

  python3 server.py --model /path/to/model --port 1234

运行时接口：
  POST /v1/messages        Anthropic 协议（支持 stream）
  GET  /v1/models          模型列表
  GET  /stats              TPM / RPM / 缓存命中率
  GET  /contexts           最近请求摘要
  GET  /contexts/<id>      某次请求的完整上下文
  GET  /config             当前采样参数
  POST /config             修改采样参数
  GET  /health             存活探测
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# 必须在 import mlx_lm 之前设：huggingface_hub 在导入时就读取 HF_ENDPOINT，
# 之后再改环境变量对已初始化的客户端无效。
# 这样连 mlx_lm.load() 传 repo id 时的自动下载也会走镜像。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler

from cache_manager import PromptCacheManager, common_prefix_len
from cache_pool import CachePool
from reply_memory import ReplyMemory
import openai_compat
import hub
from protocol import (
    to_chat_messages, to_template_tools, build_content_blocks,
    split_thinking, parse_tool_calls, strip_tool_calls,
    StreamSplitter,
)
from stats import Stats


# ---------------- 内存统计 ----------------

def memory_stats() -> dict[str, Any]:
    """MLX 的统一内存分配不计入系统 wired，必须在进程内部读它自己的计数。

    - active：MLX 当前持有的张量（模型权重 + KV cache）
    - cache ：MLX 内部的分配器缓存，可被回收
    - peak  ：历史峰值，用来判断是否接近内存上限
    - rss   ：进程常驻集，含 Python 运行时本身
    """
    out: dict[str, Any] = {}
    try:
        get_active = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
        get_cache = getattr(mx, "get_cache_memory", None) or mx.metal.get_cache_memory
        get_peak = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        out["mlx_active_gb"] = round(get_active() / 1e9, 2)
        out["mlx_cache_gb"] = round(get_cache() / 1e9, 2)
        out["mlx_peak_gb"] = round(get_peak() / 1e9, 2)
    except Exception:
        pass
    try:
        import resource
        # macOS 上 ru_maxrss 的单位是字节（Linux 是 KB）
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["process_rss_gb"] = round(rss / (1e9 if sys.platform == "darwin" else 1e6), 2)
    except Exception:
        pass
    try:
        out["system_total_gb"] = round(os.sysconf("SC_PAGE_SIZE")
                                       * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:
        pass
    return out


def inspect_model_dir(path: str) -> dict[str, Any]:
    """检查一个目录能否作为 MLX 模型加载，并读出关键信息。"""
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

    info: dict[str, Any] = {
        "ok": True, "path": str(p), "id": p.name,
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
            size = sum(f.stat().st_size for f in shards)
            found.append({"id": d.name, "path": str(d),
                          "size_gb": round(size / 1e9, 1)})
    return found


def reuse_detokenizer(tokenizer: Any) -> None:
    """stream_generate 每次都新建 detokenizer，BPE 版要把整个词表读两遍
    （0.8B 上每请求约 0.1 秒）。改为只建一次、每次取用时 reset。
    只有工作线程会用它，没有并发问题。"""
    detok = tokenizer.detokenizer

    def _get(_tok):
        detok.reset()
        return detok
    tokenizer._detokenizer_class = _get


# ---------------- 可调参数 ----------------

class Config:
    """采样参数。Qwen 官方推荐：思考模式 temp=0.6/top_p=0.95/top_k=20。"""

    def __init__(self):
        self.temperature = 0.7
        self.top_p = 0.8
        self.top_k = 20
        self.min_p = 0.0
        self.repetition_penalty = 1.05
        self.repetition_context_size = 20
        self.max_tokens = 4096          # 客户端没给时的默认上限
        self.include_thinking = False   # 是否把 <think> 作为 thinking block 返回
        # 默认关闭思考：实测同样问题 47tok/2.8s → 2tok/0.4s，答案一致，
        # 工具调用正确性也不受影响。复杂推理任务可随时打开。
        self.enable_thinking = False
        self.speculative = True   # 有草稿模型时启用推测解码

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


# ---------------- 推理引擎 ----------------

class ModelNotLoaded(RuntimeError):
    """待命模式下调推理接口。用独立类型，Handler 才能回 503 而不是 500。"""


class Cancelled(RuntimeError):
    """客户端已断开，推理提前停下。"""


class Engine:
    """MLX 的 GPU stream 是线程本地的，模型加载和所有推理必须在同一个线程里做，
    否则换线程会报 "There is no Stream(gpu, N) in current thread"。
    这里用一个专用工作线程 + 任务队列来保证这一点（顺带也实现了串行）。"""

    def __init__(self, model_path: str, model_id: str, ctx_dir: Path | None,
                 cache_dir: Path | None = None, draft_path: str = ""):
        self.draft_path = draft_path
        self.draft_model = None
        self.cache_dir = cache_dir
        self.model_path = model_path
        self.model_id = model_id
        self.cfg = Config()
        self.stats = Stats(context_dir=ctx_dir)
        self.loaded_at: float | None = None
        self.model = None
        self.tokenizer = None
        self.pool: CachePool | None = None
        self._warmup_state: dict[str, Any] | None = None
        self.memory = ReplyMemory()
        self._segments: tuple | None = None     # _encode 的分段缓存，随 tokenizer 走

        self._queue: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._ready = threading.Event()
        self._load_error: Exception | None = None
        self._worker = threading.Thread(target=self._run, name="mlx-worker", daemon=True)
        self._worker.start()
        self._ready.wait()
        # 这里刻意不抛：抛出会让进程退出，launchd 每 15 秒重拉一次，
        # 用户只看到「服务未运行」。待命着让他在界面里换个模型更有用。

    # 工作线程：加载 + 消费任务
    def _run(self):
        try:
            # 没有模型也要把服务起起来：下载模型的接口本身就跑在这个服务里，
            # 没模型就退出的话，新机器上用户永远没法通过应用下载第一个模型。
            if not self.model_path or not Path(self.model_path).expanduser().is_dir():
                print(f"[启动] 无可用模型（{self.model_path or '未指定'}），进入待命模式："
                      "管理接口可用，推理接口返回 503", flush=True)
                self.model_path = ""
            else:
                print(f"[启动] 加载模型 {self.model_path}", flush=True)
                t = time.time()
                self.model, self.tokenizer = load(self.model_path)
                reuse_detokenizer(self.tokenizer)
                self.pool = CachePool(self.model, max_slots=16)
                self.loaded_at = time.time()
                print(f"[启动] 加载完成，耗时 {self.loaded_at - t:.1f}s", flush=True)
                # MTP 草稿模型：推测解码，用小头预测多个 token 再由主模型一次校验，
                # 命中的部分直接跳过，等效于提高生成速度。
                if self.draft_path:
                    try:
                        td = time.time()
                        self.draft_model, _ = load(self.draft_path)
                        print(f"[启动] 草稿模型就绪（推测解码），耗时 {time.time()-td:.1f}s",
                              flush=True)
                    except Exception as e:
                        print(f"[警告] 草稿模型加载失败，退回普通解码：{e}", flush=True)
                        self.draft_model = None
                # 恢复上次存盘的前缀缓存，省掉重启后的冷启动
                if self.cache_dir:
                    for m in self.pool.load_all(self.cache_dir):
                        print(f"[缓存] 恢复 {m}", flush=True)
                    # 恢复完成后排一个预热任务：把各槽的公共前缀做成 base，
                    # 新项目首次请求就能接上，不必从零 prefill。
                    # 用后台线程投递，避免在工作线程里自己等自己。
                    threading.Thread(
                        target=lambda: print(f"[缓存] {self.warmup_base()}", flush=True),
                        daemon=True).start()
        except Exception as e:
            self._load_error = e
            print(f"[启动] 模型加载失败，进入待命模式：{e}", flush=True)
        finally:
            self._ready.set()

        while True:
            task = self._queue.get()
            try:
                kind = task.get("kind", "generate")
                if not self.ready and kind in ("save_cache", "warmup_base", "generate"):
                    # 待命时这些都无从谈起，直接给结果，别让 None 往下走
                    task["result"] = [] if kind == "save_cache" else "无模型，跳过"
                elif kind == "save_cache":
                    # MLX 的 stream 绑在本线程，存盘也必须在这里做，
                    # 否则会报 "There is no Stream(gpu, N) in current thread"
                    task["result"] = self.pool.save_all(task["dir"])
                elif kind == "warmup_base":
                    task["result"] = self._warmup_base_sync()
                elif kind == "switch_model":
                    task["result"] = self._switch_model_sync(task["path"], task["id"])
                else:
                    task["result"] = self._generate_sync(task["body"])
            except Cancelled as e:
                task["error"] = e
            except Exception as e:
                import traceback
                traceback.print_exc()
                task["error"] = e
            finally:
                task["done"].set()

    @property
    def ready(self) -> bool:
        """模型是否真的可用（待命模式下为 False）。"""
        return self.model is not None

    def submit(self, body: dict[str, Any]) -> dict[str, Any]:
        """外部入口：把请求丢进队列，等工作线程处理完。"""
        if not self.ready:
            raise ModelNotLoaded(
                f"当前没有加载模型{'：' + str(self._load_error) if self._load_error else ''}。"
                "请在应用的「模型库」下载，或用「指定目录」加载已有模型。")
        task: dict[str, Any] = {"body": body, "done": threading.Event()}
        self._queue.put(task)
        task["done"].wait()
        if task.get("error"):
            raise task["error"]
        return task["result"]

    def _switch_model_sync(self, path: str, model_id: str) -> str:
        """在工作线程里换模型。

        必须在这里做：MLX 的 stream 绑定线程，模型对象也一样。
        换模型意味着旧的 KV 缓存全部作废（不同权重算出的 KV 不通用），
        所以连同缓存池一起重建。
        """
        import gc
        p = Path(path).expanduser()
        if not p.exists():
            return f"路径不存在：{p}"

        old_id = self.model_id
        t = time.time()
        # 先放掉旧模型，避免两份权重同时占内存
        self.model = None
        self.tokenizer = None
        self.pool = None
        self._warmup_state = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass

        try:
            self.model, self.tokenizer = load(str(p))
            reuse_detokenizer(self.tokenizer)
        except Exception as e:
            return f"加载失败：{e}"

        self.model_path = str(p)
        self.model_id = model_id or p.name
        self._load_error = None      # 换上来的模型能用了，别再挂着启动时的旧错误
        self.pool = CachePool(self.model, max_slots=16)
        self.memory = ReplyMemory()
        self._segments = None
        self.stats = Stats(context_dir=self.stats.context_dir)
        print(f"[切换] {old_id} → {self.model_id}，耗时 {time.time() - t:.1f}s", flush=True)
        return f"已切换到 {self.model_id}（{time.time() - t:.1f}s）；缓存已清空，首次请求需重建"

    def switch_model(self, path: str, model_id: str, timeout: float = 600) -> str:
        task: dict[str, Any] = {"kind": "switch_model", "path": path,
                                "id": model_id, "done": threading.Event()}
        self._queue.put(task)
        if not task["done"].wait(timeout):
            return "切换超时"
        if task.get("error"):
            return f"切换失败：{task['error']}"
        return task["result"]

    def _warmup_base_sync(self) -> str:
        """预热公共前缀基线。只在工作线程调用。

        不同项目的系统提示前 80%+ 相同（差异从 memory 路径、CLAUDE.md 起），
        把这段公共部分单独 prefill 成 base 槽，新项目首次请求就能接上它，
        只需处理剩余差异，而不是从零 prefill 三万 token。
        """
        from mlx_lm.models.cache import make_prompt_cache

        # 预热很慢（几万 token，数分钟）。若一口气跑完，工作线程被占满，
        # 连 /health 都无法响应——刚启动反而最卡。
        # 所以分片执行：每片之间检查队列，一有真实请求就保存进度让路，
        # 请求处理完再由后台线程续上。
        st = self._warmup_state
        if st is None:
            groups = self.pool.all_common_prefixes()
            if not groups:
                return "现有缓存不足两份或公共前缀太短，跳过"
            existing = self.pool.base_keys()
            if len(existing) >= len(groups) and self.pool.base_total() > 0:
                return (f"已有 {len(existing)} 个 base"
                        f"（合计 {self.pool.base_total()} token），无需重建")
            st = {"groups": groups, "gi": 0, "off": 0,
                  "cache": None, "done": [], "t0": time.time()}
            self._warmup_state = st

        step = 512      # 分片要小，让路才够及时
        while st["gi"] < len(st["groups"]):
            tokens = st["groups"][st["gi"]]
            if st["cache"] is None:
                st["cache"] = make_prompt_cache(self.model)
                st["t_group"] = time.time()

            while st["off"] < len(tokens):
                if not self._queue.empty():          # 有真实请求在等 → 让路
                    return "__YIELD__"
                chunk = tokens[st["off"]: st["off"] + step]
                self.model(mx.array(chunk)[None], cache=st["cache"])
                mx.eval([c.state for c in st["cache"]])
                st["off"] += step

            mgr = PromptCacheManager(self.model)
            mgr.can_trim = self.pool._probe.can_trim
            mgr.cache = st["cache"]
            self.pool.install_base(tokens, mgr, st["gi"])
            st["done"].append(f"#{st['gi']}={len(tokens)}tok/"
                              f"{time.time() - st.get('t_group', time.time()):.0f}s")
            st["gi"] += 1
            st["off"] = 0
            st["cache"] = None

        msg = "base 预热完成：" + ", ".join(st["done"]) + \
              f"（总计 {time.time() - st['t0']:.0f}s，含让路等待）"
        self._warmup_state = None
        return msg

    def warmup_base(self, timeout: float = 3600) -> str:
        """分片预热。遇到真实请求会让路，这里负责把剩下的部分接着做完。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            task: dict[str, Any] = {"kind": "warmup_base", "done": threading.Event()}
            self._queue.put(task)
            if not task["done"].wait(max(1.0, deadline - time.time())):
                return "预热超时"
            if task.get("error"):
                self._warmup_state = None
                return f"预热失败：{task['error']}"
            if task["result"] != "__YIELD__":
                return task["result"]
            # 让位给真实请求，稍等再续
            time.sleep(2.0)
        return "预热超时"

    def save_cache(self, directory: Path, timeout: float = 120) -> list[str]:
        """把存盘任务交给工作线程执行。"""
        if not directory or not self.pool:
            return ["未配置缓存目录"]
        task: dict[str, Any] = {"kind": "save_cache", "dir": directory,
                                "done": threading.Event()}
        self._queue.put(task)
        if not task["done"].wait(timeout):
            return ["保存超时"]
        if task.get("error"):
            return [f"保存失败：{task['error']}"]
        return task["result"]

    # ---- prompt 构造 ----

    def _template(self, msgs: list[dict[str, str]], **kwargs: Any) -> list[int]:
        return self._encode(self.tokenizer.apply_chat_template(msgs, tokenize=False, **kwargs))

    def _encode(self, text: str) -> list[int]:
        """按特殊 token 切段分别编码，并缓存每段的结果。

        特殊 token 是分词的硬边界：HF 先把它们切出来，其余各段独立分词，
        所以分段编码与整段编码结果相同。系统提示、工具定义、历史消息每次都一样，
        缓存后每个请求只需编码新增的几段（3 万 token 整段编码约 20ms，每请求两次）。
        特殊 token 带吞空白之类标志时这个前提不成立，退回整段编码。
        """
        if self._segments is None:
            added = getattr(self.tokenizer, "added_tokens_decoder", None) or {}
            plain = added and all(not (t.lstrip or t.rstrip or t.single_word or t.normalized)
                                  for t in added.values())
            rx = re.compile("(" + "|".join(re.escape(t.content) for t in sorted(
                added.values(), key=lambda t: -len(t.content))) + ")") if plain else None
            self._segments = (rx, {t.content: i for i, t in added.items()}, {})
        rx, special, cache = self._segments
        if rx is None:
            return list(self.tokenizer.encode(text, add_special_tokens=False))
        out: list[int] = []
        for i, piece in enumerate(rx.split(text)):
            if i % 2:                       # split 的捕获组：特殊 token 本身
                out.append(special[piece])
            elif piece:
                ids = cache.get(piece)
                if ids is None:
                    if len(cache) >= 4096:
                        cache.clear()
                    ids = cache[piece] = self.tokenizer.encode(piece, add_special_tokens=False)
                out.extend(ids)
        return out

    def render(self, body: dict[str, Any]) -> tuple[str, list[int]]:
        msgs = to_chat_messages(body, self.memory)
        tools = to_template_tools(body.get("tools"))
        kwargs: dict[str, Any] = {"add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if not self.cfg.enable_thinking:
            # Qwen3 系列模板认这个开关，关掉后不再生成 <think> 段
            kwargs["enable_thinking"] = False
        try:
            ids = self._template(msgs, **kwargs)
        except Exception as e:
            # 模板不接受 tools / enable_thinking 时逐级退化
            print(f"[警告] 模板渲染失败({e})，回退简化模式", flush=True)
            try:
                ids = self._template(
                    msgs, add_generation_prompt=True, **({"tools": tools} if tools else {}))
            except Exception:
                ids = self._template(msgs, add_generation_prompt=True)
        text = self.tokenizer.decode(ids)

        # 算出「稳定前缀」的长度：去掉最后一条 user 消息之后的部分。
        # 缓存必须停在这里，否则会把本轮的提问也缓存进去——
        # 下一轮换个问题，末尾几十个 token 对不上，而多出的部分又裁不掉，
        # 结果就是明明只差一点点却要整段重新 prefill。
        # 不能靠「删掉最后一条 user 消息再渲染」来定位——Qwen 模板会直接抛
        # "No user query found in messages."。改用占位符：把最后一条 user 的内容
        # 换成一个独特串重新渲染，两者的分歧点就是本轮提问的起始位置。
        stable = 0
        last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
        if last_user >= 0:
            try:
                probe = list(msgs)
                probe[last_user] = {"role": "user", "content": "PROBE"}
                alt = self._template(probe, **kwargs)
                stable = common_prefix_len(ids, alt)
            except Exception:
                stable = 0
        return text, ids, stable

    def sampler(self, body: dict[str, Any]):
        c = self.cfg
        temp = body.get("temperature", c.temperature)
        top_p = body.get("top_p", c.top_p)
        top_k = body.get("top_k", c.top_k)
        return make_sampler(
            temp=float(temp),
            top_p=float(top_p),
            top_k=int(top_k),
            min_p=float(c.min_p),
        )

    # ---- 生成 ----

    def _generate_sync(self, body: dict[str, Any]) -> dict[str, Any]:
        """只在工作线程里调用。"""
        req_id = uuid.uuid4().hex
        rendered, ids, stable = self.render(body)
        max_tokens = int(body.get("max_tokens") or self.cfg.max_tokens)

        t0 = time.time()
        session = body.get("_session") or "default"
        # HTTP 线程发现客户端断开（Claude Code 里按 Esc）时置位。不停下的话
        # 会白白生成到 max_tokens，后面的请求全得排队等着。
        cancel = body.get("_cancel")
        if cancel is not None and cancel.is_set():
            raise Cancelled("客户端已断开")
        slot = self.pool.get(session, ids)
        cache, feed_ids, cached_n = slot.prepare(ids)

        # 快照必须拍在「稳定前缀」处：系统提示 + 历史对话，不含本轮提问。
        # 若把本轮提问也留在缓存里，下一轮换个问题末尾就对不上，
        # 而多出的部分又裁不掉，只能整段重新 prefill——
        # 这正是「同一目录、槽没满却依然很慢」的原因。
        step = 2048                                    # 分块，避免 prefill 内存峰值
        snapped_len = max(cached_n, stable) if stable else len(ids) - 1
        snapped_len = max(0, min(snapped_len, len(ids) - 1))
        fed = cached_n          # cache 实际已算到的位置
        snap = None
        # 冷构建的槽沿途存检查点，之后的新会话 / 新项目可从这里分叉
        cold = cached_n == 0
        every = slot.CHECKPOINT_EVERY

        def _prefill(seq: list[int]):
            nonlocal fed
            for i in range(0, len(seq), step):
                if cancel is not None and cancel.is_set():
                    raise Cancelled("客户端已断开")
                chunk = seq[i:i + step]
                self.model(mx.array(chunk)[None], cache=cache)
                mx.eval([c.state for c in cache])
                fed += len(chunk)
                if cold and fed % every == 0:
                    slot.checkpoint(fed, cache)

        pieces: list[str] = []
        produced: list[int] = []
        finish = "end_turn"

        try:
            # 第一段：喂到快照点（这部分将被保留复用）
            if snapped_len > cached_n:
                _prefill(ids[cached_n:snapped_len])
            snap = slot.capture(cache)
            if cold:
                slot.checkpoint(snapped_len, cache)     # 系统提示结尾：同目录新会话从这里分叉

            # 第二段：喂完本轮提问，留最后一个 token 启动生成
            tail = ids[snapped_len:-1]
            if tail:
                _prefill(tail)
            start_ids = ids[-1:]

            sampler = self.sampler(body)
            gen_kwargs: dict[str, Any] = {
                "prompt": mx.array(start_ids),
                "max_tokens": max_tokens,
                "sampler": sampler,
                "prompt_cache": cache,
            }
            # 开启推测解码需要主模型与草稿模型共用同一份 cache 结构，
            # mlx-lm 内部会自行管理；这里只在草稿可用且配置打开时启用。
            if self.draft_model is not None and self.cfg.speculative:
                gen_kwargs["draft_model"] = self.draft_model

            # 流式下发：HTTP 线程传进来一个回调，这里边生成边把可安全下发的
            # 正文交出去。切分交给 StreamSplitter——半截 <tool_call> 不能当正文发。
            emit = body.get("_emit")
            splitter = StreamSplitter(in_think=self.cfg.enable_thinking) if emit else None

            for resp in stream_generate(
                self.model, self.tokenizer, **gen_kwargs
            ):
                if cancel is not None and cancel.is_set():
                    break
                pieces.append(resp.text)
                if resp.token is not None:
                    produced.append(resp.token)
                if resp.finish_reason == "length":
                    finish = "max_tokens"
                if splitter is not None:
                    d = splitter.feed(resp.text)
                    if d:
                        emit(d)
            if cancel is not None and cancel.is_set():
                raise Cancelled("客户端已断开")
            if splitter is not None:
                d = splitter.flush()
                if d:
                    emit(d)
                # 告诉 HTTP 线程正文已流完，剩下的块（thinking / tool_use）走结尾
                emit(None)
        except Cancelled:
            # 停在一个与 token 序列一致的位置，重试时能接着用：
            # 拍过快照就退回快照点，否则停在预填已算完的地方
            if snap is not None:
                slot.commit_prompt_only(ids[:snapped_len], snap)
            else:
                slot.commit_prompt_only(ids[:fed], None)
            print(f"[取消] {session[:8]} 客户端已断开，停止推理"
                  f"（预填 {fed}/{len(ids)}，已生成 {len(produced)}）", flush=True)
            raise
        except Exception:
            # prepare() 已把整段 prompt 记进槽里，而 cache 只算了一部分；
            # 留着它，后续以此为前缀的请求会接在残缺的状态上生成
            slot.invalidate()
            raise

        raw = "".join(pieces)
        # 退回快照点，并记录与之对应的 token 序列（不含本轮提问与回复），
        # 下一轮只要系统提示和历史不变，就能直接接上。
        slot.commit_prompt_only(ids[:snapped_len], snap)
        elapsed = time.time() - t0

        blocks, stop = build_content_blocks(raw, self.cfg.include_thinking)
        self.memory.remember(blocks, raw)
        if finish == "max_tokens" and stop != "tool_use":
            stop = "max_tokens"

        in_tok, out_tok = len(ids), len(produced)
        self.stats.record(in_tok, out_tok, cached_n)
        self.stats.record_context({
            "id": req_id,
            "time": t0,
            "model": body.get("model", self.model_id),
            "messages": body.get("messages"),
            "system": body.get("system"),
            "tools": body.get("tools"),
            "rendered_prompt": rendered,
            "raw_output": raw,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached_n,
            "duration": round(elapsed, 2),
            "tps": round(out_tok / elapsed, 1) if elapsed > 0 else 0,
            "stream": bool(body.get("stream")),
            "streamed_text": bool(emit),
            "stop_reason": stop,
            "sampling": {
                "temperature": body.get("temperature", self.cfg.temperature),
                "top_p": body.get("top_p", self.cfg.top_p),
                "top_k": body.get("top_k", self.cfg.top_k),
            },
        })
        print(f"[请求] {session[:8]} in={in_tok} (缓存{cached_n}) out={out_tok} "
              f"{elapsed:.1f}s {out_tok/elapsed if elapsed else 0:.1f}tok/s stop={stop}",
              flush=True)

        return {
            "id": "msg_" + req_id[:24],
            "type": "message",
            "role": "assistant",
            "content": blocks,
            "model": MODEL_ALIAS,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_read_input_tokens": cached_n,
            },
            "_raw": raw,
        }


# ---------------- HTTP ----------------

ENGINE: Engine | None = None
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

    # -- 工具 --

    def _json(self, obj: Any, code: int = 200):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _session_key(self) -> str:
        """取会话标识，优先用 Claude Code 的专用头。"""
        h = self.headers.get("x-claude-code-session-id")
        if h:
            return h
        # 退路：metadata.user_id 里也带 session_id
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = 0
        for k in ("x-session-id", "x-request-id"):
            v = self.headers.get(k)
            if v:
                return v
        return "default"

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", 0))
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n))
        except Exception:
            return {}

    def _sse(self, event: str, data: dict[str, Any]):
        payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        chunk = payload.encode()
        self.wfile.write(b"%X\r\n%s\r\n" % (len(chunk), chunk))
        self.wfile.flush()

    def _client_gone(self) -> bool:
        """客户端是否已断开。响应写完之前客户端不会再发数据，
        所以连接变得可读只可能是对端关闭（读到 EOF 或被重置）。"""
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return bool(r) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _submit_watching(self, body: dict[str, Any]) -> dict[str, Any]:
        """非流式请求：边等结果边探测断开。客户端超时放弃后若照常生成到
        max_tokens，后面的请求全得排队，客户端重试时同一个活还会叠着做。"""
        holder: dict[str, Any] = {}
        cancel = threading.Event()
        body["_cancel"] = cancel

        def _run():
            try:
                holder["r"] = ENGINE.submit(body)
            except Exception as e:      # noqa: BLE001
                holder["e"] = e

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        while th.is_alive():
            th.join(0.5)
            if th.is_alive() and self._client_gone():
                cancel.set()
                # 连接已死，别再在上面读下一个请求（否则日志里多一段 ConnectionResetError）
                self.close_connection = True
                print("[非流式] 客户端已断开", flush=True)
                raise BrokenPipeError
        if "e" in holder:
            raise holder["e"]
        return holder["r"]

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
                 "state": "loaded", "owned_by": "local-mlx",
                 "backing_model": ENGINE.model_id},
                {"id": ENGINE.model_id, "object": "model", "type": "llm",
                 "state": "loaded", "owned_by": "local-mlx"},
            ]})
        elif path == "/stats":
            s = ENGINE.stats.snapshot()
            if ENGINE.pool:         # 待命时没有缓存池
                ps = ENGINE.pool.stats()
                s["cached_tokens_in_cache"] = ps["cached_tokens_total"]
                s["cache_hits"] = ps["hits"]
                s["cache_misses"] = ps["misses"]
                s["cache_slots"] = ps["slots"]
                s["cache_max_slots"] = ps["max_slots"]
                s["cache_base_tokens"] = ENGINE.pool.base_total()
                s["cache_bases"] = len(ENGINE.pool.base_keys())
                s["cache_evictions"] = ps["evictions"]
                s["sessions"] = ps["sessions"]
            s["speculative"] = bool(ENGINE.draft_model and ENGINE.cfg.speculative)
            s.update(ENGINE.memory.stats())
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

        # 待命模式下推理接口一律 503，管理接口（下载、切换模型）照常。
        # 在分发处统一拦截，四个推理调用点就不必各自判断。
        if not ENGINE.ready and path in ("/v1/messages", "/chat/completions",
                                         "/v1/chat/completions"):
            self._json({"type": "error",
                        "error": {"type": "model_not_loaded",
                                  "message": "当前没有加载模型。请在应用的「模型库」"
                                             "下载一个，或用「指定目录」加载已有模型。"}}, 503)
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
            # 不在这里查 repo_info：那是一次网络往返，大仓库（如 73 个文件、
            # 159 GB）会拖到客户端超时，而 hfgrab 启动后自己就会查元数据。
            # 体积改为后台补，拿不到也不影响下载，只是进度条少个分母。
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
            self._json(r)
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
            msg = ENGINE.switch_model(target, mid)
            self._json({"ok": "失败" not in msg and "超时" not in msg,
                        "message": msg, "model": ENGINE.model_id})
            return

        if path == "/cache/warmup":
            self._json({"ok": True, "message": ENGINE.warmup_base()})
            return

        if path == "/cache/save":
            if not ENGINE.cache_dir:
                self._json({"ok": False, "error": "未指定 --cache-dir"}, 400)
                return
            msgs = ENGINE.save_cache(ENGINE.cache_dir)
            for m in msgs:
                print(f"[缓存] 保存 {m}", flush=True)
            self._json({"ok": True, "saved": msgs})
            return

        if path == "/cache/clear":
            if ENGINE.pool:
                ENGINE.pool.clear()
            print("[缓存] 已清空", flush=True)
            self._json({"ok": True})
            return

        # dsh(DeepSeek Harness) 走 OpenAI 协议：POST {base}/chat/completions
        if path in ("/chat/completions", "/v1/chat/completions"):
            try:
                self._openai(body)
            except BrokenPipeError:
                pass
            except Exception as e:
                import traceback
                traceback.print_exc()
                try:
                    self._json({"error": {"message": str(e), "type": "server_error"}}, 500)
                except Exception:
                    pass
            return

        if path != "/v1/messages":
            self._json({"error": f"未知路径 {path}"}, 404)
            return

        # Claude Code 会为主会话和 sdk 子会话分别开 session，
        # 各自 prompt 不同，必须分槽缓存，否则互相冲掉。
        body["_session"] = self._session_key()

        try:
            if body.get("stream"):
                self._stream(body)
            else:
                self._json(self._strip(self._submit_watching(body)))
        except BrokenPipeError:
            pass
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                self._json({"type": "error",
                            "error": {"type": "server_error", "message": str(e)}}, 500)
            except Exception:
                pass

    def _openai(self, body: dict[str, Any]):
        """OpenAI / DeepSeek 协议入口，翻译后复用同一条推理与缓存路径。"""
        assert ENGINE
        model = MODEL_ALIAS          # 回填固定别名，客户端看到的名字始终不变
        internal = openai_compat.to_internal(body)
        internal["_session"] = self._session_key()

        want_stream = bool(body.get("stream"))
        if not want_stream:
            result = self._submit_watching(internal)
            self._json(openai_compat.to_completion(result, model))
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def sse_raw(payload: str):
            chunk = payload.encode()
            self.wfile.write(b"%X\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()

        def sse_json(obj: dict[str, Any]):
            sse_raw("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")

        # 与 /v1/messages 同一套机制：推理线程通过 _emit 把 StreamSplitter 判定
        # 安全的正文增量丢进队列，这里边取边发；prefill 期间没有增量，空闲时发
        # 注释行保活，避免首次建缓存那几分钟被客户端判定超时。
        chunker = openai_compat.StreamChunker(model)
        holder: dict[str, Any] = {}
        deltas: "queue.Queue[str | None]" = queue.Queue()
        internal["_emit"] = deltas.put
        cancel = threading.Event()
        internal["_cancel"] = cancel

        def _run():
            try:
                holder["r"] = ENGINE.submit(internal)
            except Exception as e:      # noqa: BLE001
                holder["e"] = e
            finally:
                deltas.put(None)        # 兜底：异常时也要放行下面的循环

        th = threading.Thread(target=_run, daemon=True)
        th.start()

        text_sent = False
        streamed = 0
        idle = 0.0
        try:
            sse_json(chunker.head())
            while True:
                try:
                    d = deltas.get(timeout=0.5)
                except queue.Empty:
                    if not th.is_alive():
                        break
                    # 预填阶段没有输出可写，断开只能靠主动探测
                    if self._client_gone():
                        raise BrokenPipeError
                    idle += 0.5
                    if idle >= 5.0:
                        idle = 0.0
                        sse_raw(": keep-alive\n\n")
                    continue
                if d is None:
                    break
                sse_json(chunker.delta(d))
                text_sent = True
                streamed += len(d)
        except (BrokenPipeError, OSError):
            cancel.set()
            print(f"[流式] 客户端已断开（已发 {streamed} 字）", flush=True)
            return

        th.join()
        if holder.get("e"):
            # 响应头早已发出，不能再回 HTTP 500，在流里报错并正常收尾
            print(f"[流式] 推理出错：{holder['e']}", flush=True)
            sse_json({"error": {"message": str(holder["e"]), "type": "server_error"}})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return

        for c in chunker.tail(holder["r"], text_sent):
            sse_json(c)
        sse_raw("data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    @staticmethod
    def _strip(result: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in result.items() if not k.startswith("_")}

    # -- 流式 --

    def _stream(self, body: dict[str, Any]):
        assert ENGINE
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        msg_id = "msg_" + uuid.uuid4().hex[:24]
        model = body.get("model", ENGINE.model_id)

        self._sse("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id, "type": "message", "role": "assistant",
                "content": [], "model": model,
                "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        })

        # 正文边生成边下发：工作线程通过 _emit 把 StreamSplitter 判定为安全的
        # 增量丢进队列，这里取出来发。半截 <tool_call> 不会被当正文发出去。
        #
        # 首次建缓存要几分钟，这期间一个 token 都没有，客户端会判定超时断开
        # （日志里的 ConnectionResetError 就是这么来的），所以空闲时发 ping 保活。
        holder: dict[str, Any] = {}
        deltas: "queue.Queue[str | None]" = queue.Queue()
        body["_emit"] = deltas.put
        cancel = threading.Event()
        body["_cancel"] = cancel

        def _run():
            try:
                holder["result"] = ENGINE.submit(body)
            except Exception as e:      # noqa: BLE001
                holder["error"] = e
            finally:
                deltas.put(None)        # 兜底：异常时也要放行下面的循环

        th = threading.Thread(target=_run, daemon=True)
        th.start()

        text_idx = 0            # 正文块固定占 index 0
        text_open = False
        streamed = 0
        waited = 0.0
        try:
            while True:
                try:
                    d = deltas.get(timeout=0.5)
                except queue.Empty:
                    if not th.is_alive():
                        break
                    # 预填阶段没有输出可写，断开只能靠主动探测
                    if self._client_gone():
                        raise BrokenPipeError
                    waited += 0.5
                    if waited >= 5.0:
                        waited = 0.0
                        self._sse("ping", {"type": "ping"})
                    continue
                if d is None:
                    break
                if not text_open:
                    self._sse("content_block_start", {
                        "type": "content_block_start", "index": text_idx,
                        "content_block": {"type": "text", "text": ""},
                    })
                    text_open = True
                self._sse("content_block_delta", {
                    "type": "content_block_delta", "index": text_idx,
                    "delta": {"type": "text_delta", "text": d},
                })
                streamed += len(d)
        except (BrokenPipeError, OSError):
            cancel.set()
            print(f"[流式] 客户端已断开（已发 {streamed} 字）", flush=True)
            return

        th.join()
        if holder.get("error"):
            # 响应头早已发出，不能再回 HTTP 500，按协议发 error 事件收尾
            print(f"[流式] 推理出错：{holder['error']}", flush=True)
            self._sse("error", {"type": "error",
                                "error": {"type": "api_error", "message": str(holder["error"])}})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        result = holder["result"]
        blocks = result["content"]

        if text_open:
            self._sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})

        idx = 1 if text_open else 0
        for b in blocks:
            if b["type"] == "text":
                # 正文已经流完了，这里跳过，避免重复下发
                if text_open:
                    continue
                self._sse("content_block_start", {
                    "type": "content_block_start", "index": idx,
                    "content_block": {"type": "text", "text": ""},
                })
                self._sse("content_block_delta", {
                    "type": "content_block_delta", "index": idx,
                    "delta": {"type": "text_delta", "text": b["text"]},
                })
                self._sse("content_block_stop", {"type": "content_block_stop", "index": idx})
            elif b["type"] == "thinking":
                self._sse("content_block_start", {
                    "type": "content_block_start", "index": idx,
                    "content_block": {"type": "thinking", "thinking": ""},
                })
                self._sse("content_block_delta", {
                    "type": "content_block_delta", "index": idx,
                    "delta": {"type": "thinking_delta", "thinking": b["thinking"]},
                })
                self._sse("content_block_stop", {"type": "content_block_stop", "index": idx})
            elif b["type"] == "tool_use":
                self._sse("content_block_start", {
                    "type": "content_block_start", "index": idx,
                    "content_block": {"type": "tool_use", "id": b["id"],
                                      "name": b["name"], "input": {}},
                })
                self._sse("content_block_delta", {
                    "type": "content_block_delta", "index": idx,
                    "delta": {"type": "input_json_delta",
                              "partial_json": json.dumps(b["input"], ensure_ascii=False)},
                })
                self._sse("content_block_stop", {"type": "content_block_stop", "index": idx})
            idx += 1

        self._sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": result["stop_reason"], "stop_sequence": None},
            "usage": {"output_tokens": result["usage"]["output_tokens"]},
        })
        self._sse("message_stop", {"type": "message_stop"})
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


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
    ap.add_argument("--draft-model", default="",
                    help="MTP 草稿模型目录，用于推测解码加速")
    args = ap.parse_args()

    if args.model_root:
        MODEL_ROOTS[:] = args.model_root
    ctx_dir = Path(args.context_dir).expanduser() if args.context_dir else None
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir else None
    global DOWNLOADER
    DOWNLOADER = hub.Downloader(dest_root=MODEL_ROOTS[0])
    ENGINE = Engine(args.model, args.model_id, ctx_dir, cache_dir,
                    draft_path=str(Path(args.draft_model).expanduser()) if args.draft_model else '')

    # launchd 停服务发的是 SIGTERM，借机把缓存存盘，下次启动直接接上
    def _on_term(signum, frame):
        if cache_dir and ENGINE and ENGINE.pool:
            print("[退出] 保存前缀缓存…", flush=True)
            for m in ENGINE.save_cache(cache_dir, timeout=80):
                print(f"[缓存] {m}", flush=True)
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
