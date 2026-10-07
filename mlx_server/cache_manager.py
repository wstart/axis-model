"""Prompt cache 前缀复用。

mlx-lm 的 prompt_cache 只是一个 KV 容器，不会自动判断新 prompt 与已缓存内容的
重合部分。必须自己维护「已缓存的 token 序列」，新请求来时算最长公共前缀，
把多出来的部分 trim 掉，然后只对新增 token 做 prefill。

没有这一层，每轮对话都要重新处理整个系统提示（3 万 token ≈ 3.5 分钟）。
"""

from __future__ import annotations
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from mlx_lm.models.cache import (
    make_prompt_cache, trim_prompt_cache,
    save_prompt_cache, load_prompt_cache,
)


def common_prefix_len(a: list[int], b: list[int]) -> int:
    """最长公共前缀长度。先按块做切片比较（在 C 层完成），只在出现分歧的那一块里
    逐个找。3 万 token 逐个比较要几毫秒，而每个请求要对每个槽各比一遍。"""
    n = min(len(a), len(b))
    i, step = 0, 1024
    while i < n and a[i:i + step] == b[i:i + step]:
        i += step
    while i < n and a[i] == b[i]:
        i += 1
    return min(i, n)


class PromptCacheManager:
    """单模型的前缀缓存。推理本身是串行的，这里同样用一把锁保护。"""

    # 冷构建时每隔这么多 token 存一份检查点，新项目可从不超过公共前缀的最近一处分叉
    CHECKPOINT_EVERY = 4096

    def __init__(self, model: Any, min_reuse: int = 16):
        self.model = model
        self.min_reuse = min_reuse          # 少于这个数量的复用不值得，直接重建
        self.lock = threading.Lock()
        self.cache: list | None = None
        self.tokens: list[int] = []         # cache 当前对应的 token 序列
        # 位置 → 该处的快照。槽随对话往后走之后，新会话 / 新项目仍可从这些位置分叉
        self.checkpoints: dict[int, list] = {}
        self.hits = 0
        self.misses = 0
        self.appends = 0                    # 纯追加复用次数
        # Qwen3.5/3.8 是混合注意力，部分层用 ArraysCache（递推状态），
        # 这类状态无法裁剪到任意位置。能不能 trim 决定了复用策略。
        self.can_trim = self._probe_trim()

    def _probe_trim(self) -> bool:
        try:
            c = make_prompt_cache(self.model)
            kinds = {type(x).__name__ for x in c}
            trimmable = all(hasattr(x, "offset") for x in c)
            print(f"[缓存] cache 层类型: {sorted(kinds)}", flush=True)
            print(f"[缓存] 可裁剪: {trimmable}"
                  f"{'' if trimmable else ' → 仅支持纯追加式复用'}", flush=True)
            return trimmable
        except Exception as e:
            print(f"[缓存] 探测失败({e})，按不可裁剪处理", flush=True)
            return False

    def reset(self):
        self.cache = make_prompt_cache(self.model)
        self.tokens = []
        self.checkpoints = {}

    @staticmethod
    def _common_prefix(a: list[int], b: list[int]) -> int:
        return common_prefix_len(a, b)

    def prepare(self, prompt_tokens: list[int]) -> tuple[list, list[int], int]:
        """为这次请求准备好 cache。

        返回 (cache, 需要送进模型的 token, 命中的 token 数)。

        注意最后一个 token 永远要重新算：generate 需要至少一个 token 来启动，
        全部命中时会退回一个位置。
        """
        if self.cache is None:
            self.reset()

        common = self._common_prefix(self.tokens, prompt_tokens)

        # 全部命中时退一格，保证至少有一个 token 进入生成
        if common >= len(prompt_tokens):
            common = len(prompt_tokens) - 1

        if common < self.min_reuse:
            # 重合太少，重建更省事
            return self._rebuild(prompt_tokens)

        extra = len(self.tokens) - common

        if extra == 0:
            # 纯追加：新 prompt 完整包含已缓存内容，直接接着算增量。
            # 这是 Claude Code 的常态（对话只增不减），也是不可裁剪模型
            # 唯一能复用的路径。
            self.hits += 1
            self.appends += 1
            self.tokens = list(prompt_tokens)
            return self.cache, list(prompt_tokens[common:]), common

        if not self.can_trim:
            # 有分歧且无法裁剪 → 只能重建
            return self._rebuild(prompt_tokens)

        trimmed = trim_prompt_cache(self.cache, extra)
        if trimmed != extra:
            return self._rebuild(prompt_tokens)
        self.checkpoints = {p: s for p, s in self.checkpoints.items() if p <= common}

        self.hits += 1
        self.tokens = list(prompt_tokens)
        return self.cache, list(prompt_tokens[common:]), common

    def _rebuild(self, prompt_tokens: list[int]) -> tuple[list, list[int], int]:
        self.reset()
        self.misses += 1
        self.tokens = list(prompt_tokens)
        return self.cache, list(prompt_tokens), 0

    # ---------- 状态快照 ----------
    # ArraysCache 不可裁剪（线性注意力的递推状态无法回退到任意位置），
    # 但它的 state 可读可写。于是改用「快照 + 恢复」：
    # prefill 完成时拍一张快照，生成结束后恢复，
    # 让 cache 永远停在「纯 prompt」位置，不被生成内容污染。
    # 这样无论是持续对话（追加）还是全新会话（相同 prompt），都能复用。

    @staticmethod
    def capture(cache: list) -> list:
        import mlx.core as mx
        snap = []
        for x in cache:
            if hasattr(x, "offset"):
                # KVCache：数据在预分配数组里，回退 offset 即可
                snap.append(("offset", x.offset))
            else:
                s = x.state
                if s is None:
                    snap.append(("state", None))
                elif isinstance(s, (list, tuple)):
                    snap.append(("state", [None if v is None else mx.array(v) for v in s]))
                else:
                    snap.append(("state", mx.array(s)))
        return snap

    @staticmethod
    def restore(cache: list, snap: list):
        for x, (kind, val) in zip(cache, snap):
            if kind == "offset":
                x.offset = val
            else:
                x.state = val

    def commit_prompt_only(self, prompt_tokens: list[int], snap: list | None):
        """生成结束后把 cache 退回 prompt 结尾，并记下对应的 token 序列。"""
        if snap is not None and self.cache is not None:
            self.restore(self.cache, snap)
        self.tokens = list(prompt_tokens)
        # 超出已提交位置的检查点对应的是被丢弃的内容
        self.checkpoints = {p: s for p, s in self.checkpoints.items() if p <= len(self.tokens)}

    # ---------- 分叉 ----------
    # 混合注意力的递推状态回不到任意位置，槽一旦随对话往后走，
    # 同一系统提示的新会话、共用大段前缀的新项目就只能从零预填。
    # 在若干位置存下快照：KV 部分按 offset 切片即可取回，递推状态用快照里的。

    def checkpoint(self, pos: int, cache: list):
        if all(type(x).__name__ in ("KVCache", "ArraysCache") for x in cache):
            self.checkpoints[pos] = self.capture(cache)

    def fork_point(self, limit: int) -> int:
        """不超过 limit 的最近检查点，没有则 0。"""
        return max((p for p in self.checkpoints if p <= limit), default=0)

    def fork(self, pos: int) -> "PromptCacheManager":
        """从 pos 处的检查点分出一个新槽。新槽有自己的数组，不会和原槽互相写坏。"""
        new = PromptCacheManager(self.model, self.min_reuse)
        new.can_trim = self.can_trim
        new.cache = make_prompt_cache(self.model)
        for dst, src, (kind, val) in zip(new.cache, self.cache, self.checkpoints[pos]):
            if kind == "offset":
                dst.keys = src.keys[..., :pos, :]
                dst.values = src.values[..., :pos, :]
                dst.offset = pos
            else:
                dst.state = list(val) if isinstance(val, list) else val
        new.tokens = self.tokens[:pos]
        new.checkpoints = {p: s for p, s in self.checkpoints.items() if p <= pos}
        return new

    def commit(self, generated: list[int]):
        """（保留旧接口）把生成的 token 也算进缓存序列。"""
        self.tokens.extend(generated)

    def invalidate(self):
        self.cache = None
        self.tokens = []
        self.checkpoints = {}

    # ---------- 持久化 ----------
    # 大 prompt 的首次 prefill 要几分钟（3 万 token ≈ 160 秒）。
    # 把 KV 存盘后，重启服务能直接接上，省掉这一次。

    def save(self, path: Path) -> tuple[bool, str]:
        if self.cache is None or len(self.tokens) < 500:
            return False, "缓存内容太少，不值得保存"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            t = time.time()
            meta = {"tokens": json.dumps(self.tokens), "saved_at": str(time.time())}
            save_prompt_cache(str(path), self.cache, meta)
            size = path.stat().st_size / 1e9 if path.exists() else 0
            return True, f"已保存 {len(self.tokens)} token（{size:.2f} GB，耗时 {time.time()-t:.1f}s）"
        except Exception as e:
            return False, f"保存失败：{e}"

    def load(self, path: Path) -> tuple[bool, str]:
        if not path.exists():
            return False, "没有缓存文件"
        try:
            t = time.time()
            cache, meta = load_prompt_cache(str(path), return_metadata=True)
            toks = json.loads(meta.get("tokens", "[]"))
            if not toks:
                return False, "缓存文件缺少 token 序列"
            self.cache = cache
            self.tokens = list(toks)
            return True, f"已载入 {len(toks)} token（耗时 {time.time()-t:.1f}s）"
        except Exception as e:
            self.cache = None
            self.tokens = []
            return False, f"载入失败：{e}"

    @property
    def cached_tokens(self) -> int:
        return len(self.tokens)
