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
from pathlib import Path
from typing import Any

from cache_manager import PromptCacheManager


class CachePool:
    def __init__(self, model: Any, max_slots: int = 4):
        self.model = model
        self.max_slots = max_slots
        self.lock = threading.Lock()
        self.slots: "OrderedDict[str, PromptCacheManager]" = OrderedDict()
        self.evictions = 0
        self.min_prefix = 256   # 太短的前缀不值得复用
        # 探测一次即可，所有槽共享结论
        self._probe = PromptCacheManager(model)

    @staticmethod
    def _common_len(a: list[int], b: list[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def get(self, key: str, prompt_tokens: list[int] | None = None) -> PromptCacheManager:
        """按内容挑槽，不按会话 id。

        claude -p 每次都是新进程、新 session id，若按 id 分槽则永远命不中。
        真正决定能否复用的是 prompt 前缀，所以这里遍历所有槽找重合最长的那个；
        重合太少才开新槽。session id 只用来给槽起个好认的名字。
        """
        key = key or "default"
        with self.lock:
            if prompt_tokens:
                # 本模型的 ArraysCache 不可裁剪，槽里多出来的部分丢不掉，
                # 所以只有「槽内容恰好是新 prompt 的前缀」才真能复用；
                # 否则即便公共前缀很长，拿到手也只能整个重建，等于白选。
                best, best_len = None, 0
                longest_common = 0          # 仅用于诊断
                src, fork_at = None, 0      # 接不上时的分叉来源
                for k, m in self.slots.items():
                    n = self._common_len(m.tokens, prompt_tokens)
                    longest_common = max(longest_common, n)
                    if n == len(m.tokens) and n > best_len and n >= self.min_prefix:
                        best, best_len = k, n
                    p = m.fork_point(min(n, len(prompt_tokens) - 1))
                    if p > fork_at:
                        src, fork_at = k, p

                if best is not None:
                    print(f"[缓存] 复用 {best[:8]}：接上 {best_len}/{len(prompt_tokens)} token",
                          flush=True)
                    self.slots.move_to_end(best)
                    return self.slots[best]

                # 没有槽能直接接上，但某槽在公共前缀内存过检查点：从那里分叉，
                # 同一系统提示的新会话、共用大段前缀的新项目都不必从零预填
                if src is not None and fork_at >= self.min_prefix:
                    mgr = self.slots[src].fork(fork_at)
                    print(f"[缓存] 从 {src[:8]} 分叉：接上 {fork_at}/{len(prompt_tokens)} token",
                          flush=True)
                    self.slots[key] = mgr
                    self.slots.move_to_end(key)
                    while len(self.slots) > self.max_slots:
                        self._evict()
                    return mgr

                if self.slots:
                    print(f"[缓存] 新建槽：最长公共前缀 {longest_common}/{len(prompt_tokens)}"
                          f"，但槽内容不是它的前缀（多出的部分无法裁剪）", flush=True)

            if key in self.slots:
                self.slots.move_to_end(key)
                return self.slots[key]

            mgr = PromptCacheManager(self.model)
            mgr.can_trim = self._probe.can_trim   # 复用探测结果，别再跑一遍
            self.slots[key] = mgr

            while len(self.slots) > self.max_slots:
                self._evict()
            return mgr

    def _evict(self):
        """淘汰时优先踢掉「从没命中过」的槽。

        纯 LRU 在这里有个坑：Claude Code 的 sdk 子会话负责生成标题，
        prompt 每次都不同、永远命不中，却每次都要新建槽。若按 LRU 踢队首，
        很可能把主会话那个正在稳定复用的大槽挤掉，表现就是
        「第二次很快、第三次又要重新 prefill」。

        排序键：(命中次数, 缓存 token 数, 插入顺序) —— 越小越先被淘汰。
        """
        order = {k: i for i, k in enumerate(self.slots)}
        victim = min(self.slots.items(),
                     key=lambda kv: (kv[1].hits, kv[1].cached_tokens, order[kv[0]]))[0]
        m = self.slots.pop(victim)
        self.evictions += 1
        print(f"[缓存] 淘汰槽 {victim[:8]}"
              f"（{m.cached_tokens} token, 命中{m.hits}次；超出 {self.max_slots} 个）",
              flush=True)

    def clear(self):
        with self.lock:
            self.slots.clear()

    # ---------- 公共前缀基线 ----------
    # 不同项目的系统提示前 80%+ 是相同的（差异从 memory 路径、CLAUDE.md 才开始）。
    # 把这段公共部分单独预热成一个 base 槽，新项目第一次请求就能接上它，
    # 只需处理剩下的差异部分，而不是从零 prefill 三万 token。

    # Claude Code 有两类会话，系统提示差着约 8000 token（主会话约 30K，
    # sdk 子会话约 38K）。单个 base 只能覆盖一类——长 base 不可能是短
    # prompt 的前缀，短的那类就永远命不中。所以按组各建一个。
    BASE_KEY = "__base__"
    BASE_PREFIX = "__base"

    def base_keys(self) -> list[str]:
        with self.lock:
            return [k for k in self.slots if k.startswith(self.BASE_PREFIX)]

    def common_prefix_of_slots(self, min_len: int = 4000) -> list[int]:
        """算出「同源」槽共有的最长前缀，作为 base 的候选内容。

        不能直接取所有槽的交集：只要混进一个来源不同的槽（比如一次性的测试
        prompt），交集立刻被压到几乎为零，base 就永远建不起来。
        所以先按相似度分组——以最长的槽为基准，把与它重合超过阈值的归为一组，
        只在组内求交集，离群的忽略掉。
        """
        with self.lock:
            seqs = [list(m.tokens) for k, m in self.slots.items()
                    if k != self.BASE_KEY and len(m.tokens) > min_len]
        if len(seqs) < 2:
            return []

        groups = self._group_prefixes(seqs, min_len)
        return groups[0] if groups else []

    def all_common_prefixes(self, min_len: int = 4000) -> list[list[int]]:
        """按同源分组，每组给出一条公共前缀。

        Claude Code 的主会话与 sdk 子会话系统提示相差约 8000 token，
        必须各建一个 base，否则短的那类永远匹配不上长 base。
        """
        with self.lock:
            seqs = [list(m.tokens) for k, m in self.slots.items()
                    if not k.startswith(self.BASE_PREFIX) and len(m.tokens) > min_len]
        return self._group_prefixes(seqs, min_len)

    def _group_prefixes(self, seqs: list[list[int]], min_len: int) -> list[list[int]]:
        if len(seqs) < 2:
            return []
        seqs.sort(key=len, reverse=True)
        used: set[int] = set()
        out: list[list[int]] = []
        for i, anchor in enumerate(seqs):
            if i in used:
                continue
            idx = [j for j, s in enumerate(seqs)
                   if j not in used and self._common_len(anchor, s) >= min_len]
            if len(idx) < 2:
                continue
            common = seqs[idx[0]]
            for j in idx[1:]:
                common = common[: self._common_len(common, seqs[j])]
                if len(common) < min_len:
                    break
            if len(common) >= min_len:
                out.append(list(common))
                used.update(idx)
        # 长的先建，避免短 base 抢占匹配
        out.sort(key=len, reverse=True)
        return out

    def has_base(self) -> bool:
        with self.lock:
            return self.BASE_KEY in self.slots

    def base_len(self) -> int:
        with self.lock:
            m = self.slots.get(self.BASE_KEY)
            return len(m.tokens) if m else 0

    def install_base(self, tokens: list[int], mgr: PromptCacheManager, idx: int = 0):
        """装入预热好的 base 槽。它不参与淘汰。"""
        key = f"{self.BASE_PREFIX}{idx}__"
        with self.lock:
            mgr.tokens = list(tokens)
            mgr.hits = 10 ** 6          # 排序键最大，_evict 永远轮不到它
            self.slots[key] = mgr
            self.slots.move_to_end(key, last=False)
        print(f"[缓存] base#{idx} 就绪：{len(tokens)} token，同类新项目可直接接上", flush=True)

    def base_total(self) -> int:
        with self.lock:
            return sum(len(m.tokens) for k, m in self.slots.items()
                       if k.startswith(self.BASE_PREFIX))

    # ---------- 持久化 ----------
    # 首次建缓存要几分钟（claude -p 会开两个会话，合计约 370 秒）。
    # 存盘后重启直接接上，省掉这一次。

    def save_all(self, directory: Path) -> list[str]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        msgs: list[str] = []
        with self.lock:
            # 先清掉上次的残留，避免加载到过期的槽
            for old in directory.glob("slot-*.safetensors"):
                try:
                    old.unlink()
                except OSError:
                    pass
            for i, (k, m) in enumerate(self.slots.items()):
                ok, msg = m.save(directory / f"slot-{i}.safetensors")
                msgs.append(f"{k[:8]}: {msg}")
        return msgs

    def load_all(self, directory: Path) -> list[str]:
        directory = Path(directory)
        msgs: list[str] = []
        if not directory.exists():
            return ["无缓存目录，跳过"]
        files = sorted(directory.glob("slot-*.safetensors"))
        for f in files[: self.max_slots]:
            mgr = PromptCacheManager(self.model)
            mgr.can_trim = self._probe.can_trim
            ok, msg = mgr.load(f)
            if ok:
                key = f"restored-{f.stem}"
                with self.lock:
                    self.slots[key] = mgr
                msgs.append(f"{f.name}: {msg}")
            else:
                msgs.append(f"{f.name}: {msg}")
        return msgs or ["没有可恢复的缓存"]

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
