"""按会话分槽的缓存池。

只有一个全局缓存时，多个会话会互相冲掉对方的前缀——Claude Code 一次调用
就会开出主会话和 sdk 子会话（生成标题等），两者 prompt 不同，
交替请求导致每次都要重新 prefill 整个系统提示。

这里按 session id 各给一个槽，LRU 淘汰。
Qwen3.8 是混合注意力，3 万 token 的 KV 只占约 1.3 GB，开几个槽代价很小。
"""

from __future__ import annotations
import threading
from collections import OrderedDict
from typing import Any

from cache_manager import PromptCacheManager


class CachePool:
    def __init__(self, model: Any, max_slots: int = 4):
        self.model = model
        self.max_slots = max_slots
        self.lock = threading.Lock()
        self.slots: "OrderedDict[str, PromptCacheManager]" = OrderedDict()
        self.evictions = 0
        # 探测一次即可，所有槽共享结论
        self._probe = PromptCacheManager(model)

    def get(self, key: str) -> PromptCacheManager:
        key = key or "default"
        with self.lock:
            if key in self.slots:
                self.slots.move_to_end(key)
                return self.slots[key]

            mgr = PromptCacheManager(self.model)
            mgr.can_trim = self._probe.can_trim   # 复用探测结果，别再跑一遍
            self.slots[key] = mgr

            while len(self.slots) > self.max_slots:
                old_key, _ = self.slots.popitem(last=False)
                self.evictions += 1
                print(f"[缓存] 淘汰会话槽 {old_key[:8]}（超出 {self.max_slots} 个）", flush=True)
            return mgr

    def clear(self):
        with self.lock:
            self.slots.clear()

    def stats(self) -> dict[str, Any]:
        with self.lock:
            return {
                "slots": len(self.slots),
                "max_slots": self.max_slots,
                "evictions": self.evictions,
                "hits": sum(m.hits for m in self.slots.values()),
                "misses": sum(m.misses for m in self.slots.values()),
                "cached_tokens_total": sum(m.cached_tokens for m in self.slots.values()),
                "sessions": [
                    {"key": k[:8], "tokens": m.cached_tokens,
                     "hits": m.hits, "misses": m.misses}
                    for k, m in self.slots.items()
                ],
            }
