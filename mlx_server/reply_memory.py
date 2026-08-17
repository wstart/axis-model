"""记住模型每次生成的原始文本，用于多轮对话的缓存复用。

问题：返回给客户端的 assistant 内容是经过加工的——剥离了 <think>、
把 <tool_call> XML 解析成了结构化 tool_use。下一轮客户端把这些发回来，
再转成文本时和当初生成的 token 已经对不上，历史就在这里断开，
后面的部分只能重新 prefill。对话越长，重算越多。

办法是把原始输出存下来，下轮识别出「这条 assistant 就是我上次生成的」，
直接用原文还原，token 自然一致。

识别依据优先用 tool_use 的 id（客户端必须原样带回来才能匹配 tool_result），
没有工具调用时退回文本指纹。
"""

from __future__ import annotations
import hashlib
import threading
from collections import OrderedDict
from typing import Any


class ReplyMemory:
    def __init__(self, capacity: int = 300):
        self.capacity = capacity
        self.lock = threading.Lock()
        self.by_tool: "OrderedDict[str, str]" = OrderedDict()
        self.by_text: "OrderedDict[str, str]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _fp(text: str) -> str:
        return hashlib.sha1(text.strip().encode("utf-8", "ignore")).hexdigest()

    def _trim(self, d: "OrderedDict[str, str]"):
        while len(d) > self.capacity:
            d.popitem(last=False)

    def remember(self, blocks: list[dict[str, Any]], raw: str):
        """生成结束后调用，把这次输出的原文记下来。"""
        if not raw.strip():
            return
        with self.lock:
            for b in blocks:
                if b.get("type") == "tool_use" and b.get("id"):
                    self.by_tool[b["id"]] = raw
            self._trim(self.by_tool)

            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            if text.strip():
                self.by_text[self._fp(text)] = raw
                self._trim(self.by_text)

    def recall(self, content: Any) -> str | None:
        """下一轮渲染 assistant 消息时调用，取回当初的原文。"""
        if not isinstance(content, list):
            if isinstance(content, str) and content.strip():
                with self.lock:
                    hit = self.by_text.get(self._fp(content))
                if hit:
                    self.hits += 1
                    return hit
            self.misses += 1
            return None

        with self.lock:
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    hit = self.by_tool.get(b.get("id", ""))
                    if hit:
                        self.hits += 1
                        return hit
            text = "".join(b.get("text", "") for b in content
                           if isinstance(b, dict) and b.get("type") == "text")
            if text.strip():
                hit = self.by_text.get(self._fp(text))
                if hit:
                    self.hits += 1
                    return hit
        self.misses += 1
        return None

    def stats(self) -> dict[str, int]:
        with self.lock:
            return {"reply_memory_tool": len(self.by_tool),
                    "reply_memory_text": len(self.by_text),
                    "reply_memory_hits": self.hits,
                    "reply_memory_misses": self.misses}
