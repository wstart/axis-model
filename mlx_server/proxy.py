"""转发：把客户端请求改写后交给 splash，并从响应里抠出统计用的数字。"""

from __future__ import annotations

import json
from typing import Any

from backend import MODEL_ALIAS, Config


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


