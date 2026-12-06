"""转发：把客户端请求改写后交给 splash 或 strata，并从响应里抠出统计用的数字。"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any

from backend import MODEL_ALIAS, Config


# ---------------- 转发 ----------------

# 对外路径 → splash 路径。dsh 不带 /v1 前缀，splash 只认带前缀的
FORWARD = {
    "/v1/messages": "/v1/messages",
    "/v1/messages/count_tokens": "/v1/messages/count_tokens",
    "/chat/completions": "/v1/chat/completions",
    "/v1/chat/completions": "/v1/chat/completions",
    "/v1/responses": "/v1/responses",                   # Codex 用
}


# 纯文本模型收到的图片、文档换成这两句话
IMAGE_NOTE = "[图片已省略：当前模型不支持图片]"
DOC_NOTE = "[文档已省略：当前模型不支持 PDF]"
_IMAGES = ("image", "image_url", "input_image")         # Messages、Chat、Responses 的写法
_DOCS = ("document", "file", "input_file")


def drop_media(items: list[Any], text_type: str) -> int:
    """把消息列表里的图片与文档就地换成文字占位，连 tool_result、function_call_output
    里嵌套的一起换，返回换掉的个数。"""
    n = 0
    for i, b in enumerate(items):
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t in _IMAGES or t in _DOCS:
            items[i] = {"type": text_type, "text": IMAGE_NOTE if t in _IMAGES else DOC_NOTE}
            n += 1
            continue
        for k in ("content", "output"):
            if isinstance(b.get(k), list):
                n += drop_media(b[k], text_type)
    return n


# dsh 每个会话第一轮的固定说明：运行环境（工作目录、权限）一条，技能清单等提醒各一条
_DSH_RUNTIME = "Current runtime context."
_DSH_CONTEXT = (_DSH_RUNTIME, "<system-reminder>")
# dsh 每轮在用户的话后面另加一条取样时间
_DSH_META = (_DSH_RUNTIME, "Time sampled while preparing")


def _lead_text(m: Any) -> str:
    """消息开头的文字（content 是字符串，或第一块是文字）。"""
    c = m.get("content") if isinstance(m, dict) else None
    if isinstance(c, list) and c and isinstance(c[0], dict):
        c = c[0].get("text")
    return c if isinstance(c, str) else ""


def dsh_context_first(messages: list[Any]) -> None:
    """dsh 把第一轮的固定说明作为单独的用户消息排在用户的话后面。splash 只在请求的分叉处
    留还原点（Qwen3.x 线性注意力的状态退不回任意位置），用户的话一变，后面几千 token 的
    说明每个新会话都要重算，27B 上要十几秒。这里把开头连续的用户消息里 dsh 的说明挪到前面
    （各自保持原来的先后），同一工作区的新会话从第三个起首字约 1 秒。每轮按同一规则改，
    前后轮的前缀一致；没有 dsh 的运行环境说明就不动，别的客户端不受影响。"""
    i = 0
    while i < len(messages) and isinstance(messages[i], dict) \
            and messages[i].get("role") in ("system", "developer"):
        i += 1
    j = i
    while j < len(messages) and isinstance(messages[j], dict) and messages[j].get("role") == "user":
        j += 1
    head = messages[i:j]
    if not any(_lead_text(m).startswith(_DSH_RUNTIME) for m in head):
        return
    ctx = [m for m in head if _lead_text(m).startswith(_DSH_CONTEXT)]
    messages[i:j] = ctx + [m for m in head if not _lead_text(m).startswith(_DSH_CONTEXT)]


def _sync_strata_thinking(body: dict[str, Any], path: str, kwargs: dict[str, Any]) -> None:
    """Strata 的 /v1/messages 与 /v1/responses 不读 chat_template_kwargs，只认各自协议的
    thinking / output_config / reasoning.effort；这里把面板和请求协商好的开关同步过去，
    让 Strata 与 splash 遵守同一套思考开关。"""
    en = kwargs.get("enable_thinking")
    eff = kwargs.get("reasoning_effort")
    if path == "/v1/messages":
        if en is False:
            body["thinking"] = {"type": "disabled"}
        elif en is True:
            t = body.get("thinking")
            if isinstance(t, dict) and t.get("type") == "disabled":
                body["thinking"] = {"type": "enabled"}
            if not body.get("output_config") and not (isinstance(body.get("thinking"), dict)
                                                      and body["thinking"].get("budget_tokens")):
                body["output_config"] = {"effort": "high"}
        elif eff and not body.get("output_config"):
            body["output_config"] = {"effort": eff}
    elif path == "/v1/responses":
        r = dict(body.get("reasoning")) if isinstance(body.get("reasoning"), dict) else {}
        if en is False:
            r["effort"] = "none"
            body["reasoning"] = r
        elif en is True:
            if r.get("effort") in (None, "", "none", "off", "disabled", "false", "minimal"):
                r["effort"] = "high"
            body["reasoning"] = r
        elif eff:
            r.setdefault("effort", eff)
            body["reasoning"] = r
    else:
        # OpenAI /chat/completions：Strata 读 chat_template_kwargs，但顶层 reasoning_effort=none
        # 在非 ling32 模型上会先置关闭；面板强制开思考时清掉顶层关闭词
        if en is True and str(body.get("reasoning_effort") or "").strip().lower() in (
                "none", "off", "disabled", "false", "minimal"):
            body.pop("reasoning_effort", None)


def prepare_body(body: dict[str, Any], cfg: Config, path: str,
                 vision: bool = True, engine: str = "splash") -> dict[str, Any]:
    """转发前改写请求体。

    - model 统一换成别名：客户端各报各的模型名（Claude Code 的后台任务会用
      haiku），splash 对不认识的名字一律回 404，而本服务同时只加载一个模型，
      没有按名路由的必要
    - 当前模型不支持图片时（vision 为假），图片与文档换成文字占位：splash 对它们
      回 400，而客户端每轮都带着整段历史，一张截图会让这个会话之后每轮都失败
    - dsh 第一轮的固定说明挪到用户的话前面，新会话共用前缀缓存（见 dsh_context_first）
    - 客户端没给的采样参数用面板上的设置补上
    - 思考开关以面板为准，除非请求自己在 chat_template_kwargs 里指定了：
      Qwen 模板默认思考，Anthropic 的 thinking 字段又压不过模板开关。
      splash 里 kwargs 的 enable_thinking 也压过 Chat 的 reasoning_effort 与
      Responses 的 reasoning.effort，三种协议同一个开关；engine="strata" 时同步
      写入 Strata 对应协议字段（thinking / output_config / reasoning.effort）
    - 默认保留历史轮的思考（preserve_thinking）。Qwen3.6 的模板只给最后一条真实
      用户消息之后的助手轮渲染 <think> 段：用户一追问，上一段工具循环里的助手轮
      就换了写法，前缀缓存从循环起点失效、整段重算。Qwen3.8、Qwen4 的模板本来就保留。
      Messages 只能经 chat_template_kwargs 传（顶层字段 splash 不读），三种协议
      都走这里；客户端自己设了（顶层 preserve_thinking、kwargs，或 Messages 用
      context_management 的 clear_thinking 指定了怎么清）就不动；若客户端在
      chat_template_kwargs 里直接指定了 reasoning_effort（Qwen4 用它控制思考档位），
      不硬补 enable_thinking 以免触发 Qwen4 模板的冲突检查
    """
    body["model"] = MODEL_ALIAS
    items = body.get("messages", body.get("input"))
    if not vision and isinstance(items, list):
        n = drop_media(items, "input_text" if path == "/v1/responses" else "text")
        if n:
            print(f"[请求] 当前模型不支持图片，{n} 个图片/文档已换成文字占位", flush=True)
    if path.endswith("/count_tokens"):
        return body
    if isinstance(body.get("messages"), list):
        dsh_context_first(body["messages"])
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is None:
            body[k] = getattr(cfg, k)
    if not path.startswith("/v1/messages") and body.get("min_p") is None:
        body["min_p"] = cfg.min_p           # Anthropic 协议没有 min_p
    # Responses 的上限叫 max_output_tokens，splash 不认它的 max_tokens
    limits = (("max_output_tokens",) if path == "/v1/responses"
              else ("max_tokens", "max_completion_tokens"))
    if all(body.get(k) is None for k in limits):
        body[limits[0]] = cfg.max_tokens
    kwargs = dict(body.get("chat_template_kwargs") or {})
    if kwargs.get("enable_thinking") is None and kwargs.get("reasoning_effort") is None:
        top_level = body.get("enable_thinking")
        kwargs["enable_thinking"] = (top_level if isinstance(top_level, bool)
                                     else cfg.enable_thinking)
    cm = body.get("context_management")
    edits = cm.get("edits") if isinstance(cm, dict) else None
    clears = isinstance(edits, list) and any(
        isinstance(e, dict) and e.get("type") == "clear_thinking_20251015" for e in edits)
    if body.get("preserve_thinking") is None and not clears:
        kwargs.setdefault("preserve_thinking", True)
    body["chat_template_kwargs"] = kwargs
    if engine == "strata":
        _sync_strata_thinking(body, path, kwargs)
    return body


# ---------------- 工具段预热 ----------------

# 当前模型下已预热（或正在预热）的工具段摘要；换了模型（generation 变了）就清空
_warmed: set[str] = set()
_warmed_gen: int | None = None
_warm_lock = threading.Lock()


def claim_warmup(upath: str, body: dict[str, Any], generation: int) -> str | None:
    """这组工具（连同模板参数，按协议分开：两种协议的工具渲染出来不一样）在当前
    模型下第一次出现时登记下来并返回摘要，调用方据此去预热；已预热过或正在预热的
    返回 None，并发的第二个请求不会再发一遍。"""
    global _warmed_gen
    if not body.get("tools") or upath.endswith("/count_tokens"):
        return None
    key = hashlib.sha256(json.dumps([upath, body["tools"], body.get("chat_template_kwargs")],
                                    ensure_ascii=False).encode()).hexdigest()
    with _warm_lock:
        if generation != _warmed_gen:
            _warmed.clear()
            _warmed_gen = generation
        if key in _warmed:
            return None
        _warmed.add(key)
    return key


def release_warmup(key: str):
    """预热没做成（splash 出错或不可用），下次同一组工具再试。"""
    with _warm_lock:
        _warmed.discard(key)


def warmup_body(upath: str, body: dict[str, Any]) -> dict[str, Any]:
    """预热用的极短请求：同样的工具与模板参数，不带 system，用户消息只有一个 "."，
    生成 1 个 token，非流式。"""
    w: dict[str, Any] = {"model": body["model"], "tools": body["tools"], "stream": False,
                         "chat_template_kwargs": body.get("chat_template_kwargs")}
    if body.get("cache_salt") is not None:      # 不同 salt 的请求之间不共享缓存
        w["cache_salt"] = body["cache_salt"]
    if upath == "/v1/responses":
        w.update(input=".", max_output_tokens=1, store=False)
    else:
        w.update(messages=[{"role": "user", "content": "."}], max_tokens=1)
    return w


# Responses 流式里带正文增量的事件（splash 的推理走 summary 那个）
RESPONSES_DELTAS = ("response.output_text.delta", "response.reasoning_summary_text.delta",
                    "response.reasoning_text.delta", "response.function_call_arguments.delta")


class Tap:
    """从 splash 的响应里抠出 usage、正文和结束原因，用于统计与上下文留存。
    流式响应边转发边喂进来，三种协议、流式与否都在这里统一。"""

    def __init__(self):
        self.in_tok = 0         # 整段 prompt，含命中缓存的部分
        self.cached = 0
        self.out_tok = 0
        self.stop = ""
        self.text: list[str] = []
        # 首个内容事件到达的时刻，流式请求据此算首字耗时。splash 在排队、预填时就会
        # 先发 message_start、角色块、response.created 与保活，这些都不算
        self.first = 0.0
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
            self._mark()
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
                if m.get("content") or m.get("reasoning_content") or m.get("tool_calls"):
                    self._mark()
                self.text.append((m.get("reasoning_content") or "") + (m.get("content") or ""))
                for tc in m.get("tool_calls") or []:
                    f = tc.get("function") or {}
                    self.text.append(f"[tool_call {f['name']}] " if f.get("name") else "")
                    self.text.append(f.get("arguments") or "")
                self.stop = c.get("finish_reason") or self.stop
            self._usage(ev.get("usage"))
        elif ev.get("object") == "response":            # Responses 非流式
            self._response(ev)
            for item in ev.get("output") or []:
                self._item(item)
        elif t == "response.output_item.added":         # Responses 流式：正文随后由增量补上
            self._mark()
            self._item(ev.get("item") or {})
        elif t in RESPONSES_DELTAS:
            self.text.append(ev.get("delta") or "")
        elif t in ("response.completed", "response.incomplete", "response.failed"):
            self._response(ev.get("response") or {})

    def _mark(self):
        if not self.first:
            self.first = time.time()

    def _item(self, item: dict[str, Any]):
        if item.get("type") == "function_call":
            self.text.append(f"[tool_call {item.get('name')}] " + (item.get("arguments") or ""))
        # 推理项的 summary 与 content 是同一段文字，取一份
        for part in item.get("content") or item.get("summary") or []:
            self.text.append(part.get("text") or "")

    def _response(self, r: dict[str, Any]):
        self._usage(r.get("usage"))
        self.stop = (r.get("incomplete_details") or {}).get("reason") or r.get("status") or self.stop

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
        if "input_tokens_details" in u:                 # Responses：input_tokens 也含缓存部分
            self.in_tok = u.get("input_tokens") or 0
            self.cached = (u["input_tokens_details"] or {}).get("cached_tokens") or 0
            self.out_tok = u.get("output_tokens") or 0
            return
        # Anthropic：input_tokens 不含命中缓存的部分
        cached = u.get("cache_read_input_tokens") or 0
        total = (u.get("input_tokens") or 0) + cached + (u.get("cache_creation_input_tokens") or 0)
        if total:
            self.in_tok, self.cached = total, cached
        if u.get("output_tokens"):
            self.out_tok = u["output_tokens"]


# ---------------- 上下文摘要 ----------------

# Claude Code 塞进用户消息的提醒（CLAUDE.md、环境信息等），不是用户写的话
_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)


def preview(body: dict[str, Any]) -> str:
    """这一轮用户说了什么，给 /contexts 列表看。跳过 <system-reminder>；只有工具结果时
    写「工具结果: <工具名>」，否则工具循环里每一轮都显示成同一句开头的提问或空白。"""
    items = body.get("messages", body.get("input"))
    if isinstance(items, str):                          # Responses 的 input 可以只是一句话
        items = [{"role": "user", "content": items}]
    items = [m for m in items if isinstance(m, dict)] if isinstance(items, list) else []
    names: dict[Any, Any] = {}                          # 工具调用 id → 工具名
    for m in items:
        if m.get("type") == "function_call":            # Responses
            names[m.get("call_id")] = m.get("name")
        for c in m.get("tool_calls") or []:             # OpenAI
            names[c.get("id")] = (c.get("function") or {}).get("name")
        for b in m["content"] if isinstance(m.get("content"), list) else []:
            if isinstance(b, dict) and b.get("type") == "tool_use":     # Anthropic
                names[b.get("id")] = b.get("name")
    # OpenAI 的 tool 消息、Responses 的 function_call_output 各自成条，排在对话末尾
    tail: list[dict[str, Any]] = []
    for m in reversed(items):
        if m.get("role") != "tool" and m.get("type") != "function_call_output":
            break
        tail.insert(0, m)
    if tail:
        used = [names.get(m.get("tool_call_id") or m.get("call_id")) for m in tail]
    else:
        # 从这一轮的末尾往前找用户的话：dsh 在它后面另加的取样时间、运行环境说明，以及只有
        # 提醒的消息（dsh 的技能清单）都跳过；碰到工具结果或上一条助手消息就停
        used = []
        for m in reversed(items):
            if m.get("role") == "assistant":
                break
            if m.get("role") != "user" or _lead_text(m).startswith(_DSH_META):
                continue
            content = m.get("content")
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
            text = " ".join(b.get("text") or "" for b in blocks
                            if b.get("type") in ("text", "input_text"))
            text = _REMINDER.sub("", text).strip()
            if text:
                return text
            used = [names.get(b.get("tool_use_id")) for b in blocks if b.get("type") == "tool_result"]
            if used:
                break
    used = list(dict.fromkeys(n or "?" for n in used))  # 同一个工具连调几次只写一次
    return "工具结果: " + ", ".join(used) if used else ""


