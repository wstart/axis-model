"""OpenAI / DeepSeek 兼容层：POST /chat/completions。

dsh（DeepSeek Harness）走的是这个协议，不是 Anthropic 的 /v1/messages：
  - 请求恒为 stream: true，配 stream_options.include_usage
  - 工具调用用 tool_calls（function.arguments 是 JSON 字符串）
  - 工具结果以 role: "tool" + tool_call_id 回传
  - thinking 开关在顶层：{"type": "enabled"|"disabled"}

这里把它翻译成内部统一的 Anthropic 风格请求，复用同一套缓存与推理路径。
"""

from __future__ import annotations
import json
import time
import uuid
from typing import Any


def to_internal(body: dict[str, Any]) -> dict[str, Any]:
    """OpenAI 请求 → 内部（Anthropic 风格）请求。"""
    system_parts: list[str] = []
    messages: list[dict[str, Any]] = []

    for m in body.get("messages", []):
        role = m.get("role")
        content = m.get("content")

        if role == "system":
            if isinstance(content, str) and content.strip():
                system_parts.append(content)
            continue

        if role == "tool":
            # 工具结果：并进 user，用 tool_result 块表达
            messages.append({"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id", ""),
                "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
            }]})
            continue

        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content.strip():
                blocks.append({"type": "text", "text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"_raw": args}
                blocks.append({"type": "tool_use", "id": tc.get("id", ""),
                               "name": fn.get("name", ""), "input": args or {}})
            messages.append({"role": "assistant", "content": blocks or ""})
            continue

        if role == "user":
            messages.append({"role": "user",
                             "content": content if isinstance(content, str)
                             else json.dumps(content, ensure_ascii=False)})

    internal: dict[str, Any] = {
        "model": body.get("model", "local"),
        "messages": messages,
        "max_tokens": body.get("max_tokens") or 4096,
    }
    if system_parts:
        internal["system"] = [{"type": "text", "text": "\n\n".join(system_parts)}]
    if body.get("temperature") is not None:
        internal["temperature"] = body["temperature"]

    # OpenAI 风格 tools → Anthropic 风格
    tools = []
    for t in body.get("tools") or []:
        fn = t.get("function") or t
        tools.append({
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    if tools:
        internal["tools"] = tools

    # thinking 开关：dsh 放在顶层
    th = body.get("thinking")
    if isinstance(th, dict) and th.get("type") in ("enabled", "disabled"):
        internal["_thinking"] = th["type"] == "enabled"

    return internal


def to_completion(result: dict[str, Any], model: str) -> dict[str, Any]:
    """内部结果 → OpenAI 非流式响应。"""
    text_parts, tool_calls = [], []
    for b in result.get("content", []):
        if b.get("type") == "text":
            text_parts.append(b.get("text", ""))
        elif b.get("type") == "tool_use":
            tool_calls.append({
                "id": b.get("id"),
                "type": "function",
                "function": {"name": b.get("name"),
                             "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)},
            })

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        msg["tool_calls"] = tool_calls

    u = result.get("usage", {})
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": "tool_calls" if tool_calls
            else ("length" if result.get("stop_reason") == "max_tokens" else "stop"),
        }],
        "usage": {
            "prompt_tokens": u.get("input_tokens", 0),
            "completion_tokens": u.get("output_tokens", 0),
            "total_tokens": u.get("input_tokens", 0) + u.get("output_tokens", 0),
            "prompt_cache_hit_tokens": u.get("cache_read_input_tokens", 0),
        },
    }


class StreamChunker:
    """内部结果 → OpenAI SSE 分片。

    正文由推理线程边生成边通过 delta() 下发，结束后 tail() 补工具调用、
    finish_reason 与 usage。之前是等全部生成完再切片一次性推出，客户端看到的
    是"憋几十秒然后一口气吐完"，不是流式。
    """

    def __init__(self, model: str):
        self.model = model
        self.cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())

    def _base(self, delta: dict[str, Any], finish: Any = None) -> dict[str, Any]:
        return {"id": self.cid, "object": "chat.completion.chunk", "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    def head(self) -> dict[str, Any]:
        return self._base({"role": "assistant", "content": ""})

    def delta(self, text: str) -> dict[str, Any]:
        return self._base({"content": text})

    def tail(self, result: dict[str, Any], text_sent: bool) -> list[dict[str, Any]]:
        """text_sent 为真表示正文已经流过了，这里不再重复下发。"""
        out: list[dict[str, Any]] = []
        if not text_sent:
            text = "".join(b.get("text", "") for b in result.get("content", [])
                           if b.get("type") == "text")
            if text:
                out.append(self.delta(text))

        tool_calls = [b for b in result.get("content", []) if b.get("type") == "tool_use"]
        for idx, b in enumerate(tool_calls):
            out.append(self._base({"tool_calls": [{
                "index": idx, "id": b.get("id"), "type": "function",
                "function": {"name": b.get("name"),
                             "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)},
            }]}))

        out.append(self._base({}, "tool_calls" if tool_calls
                              else ("length" if result.get("stop_reason") == "max_tokens" else "stop")))

        u = result.get("usage", {})
        final = self._base({})
        final["choices"] = []
        final["usage"] = {
            "prompt_tokens": u.get("input_tokens", 0),
            "completion_tokens": u.get("output_tokens", 0),
            "total_tokens": u.get("input_tokens", 0) + u.get("output_tokens", 0),
            "prompt_cache_hit_tokens": u.get("cache_read_input_tokens", 0),
        }
        out.append(final)
        return out
