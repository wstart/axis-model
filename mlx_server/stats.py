"""请求统计：TPM / RPM，以及完整上下文留存。"""

from __future__ import annotations
import json
import statistics
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any


class Stats:
    def __init__(self, window: int = 60, keep_contexts: int = 40,
                 context_dir: Path | None = None, keep_files: int = 200):
        self.window = window                 # 滑动窗口秒数
        self.lock = threading.Lock()
        # 每个元素: (时间戳, 输入token, 输出token, 缓存命中token)
        self.events: deque[tuple[float, int, int, int]] = deque()
        self.total_requests = 0
        self.total_in = 0
        self.total_out = 0
        self.total_cached = 0
        self.started = time.time()
        # 最近成功请求的速度：(首字耗时, 解码耗时, 输出token, 首字前实际预填的token)，
        # 非流式请求没有前两项
        self.recent: deque[tuple[float | None, float | None, int, int]] = deque(maxlen=20)

        # 最近若干次请求的完整上下文
        self.keep_contexts = keep_contexts
        self.contexts: deque[dict[str, Any]] = deque(maxlen=keep_contexts)
        self.context_dir = context_dir
        self.keep_files = keep_files         # 落盘的上下文文件最多留这么多个
        if context_dir:
            context_dir.mkdir(parents=True, exist_ok=True)

    def _trim(self, now: float):
        cutoff = now - self.window
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def record(self, in_tok: int, out_tok: int, cached: int,
               ttft: float | None = None, decode_s: float | None = None,
               prefilled: int | None = None):
        """prefilled：首字之前实际预填的 token，默认即未命中缓存的输入。"""
        now = time.time()
        with self.lock:
            self.events.append((now, in_tok, out_tok, cached))
            self._trim(now)
            self.total_requests += 1
            self.total_in += in_tok
            self.total_out += out_tok
            self.total_cached += cached
            self.recent.append((ttft, decode_s, out_tok,
                                in_tok - cached if prefilled is None else prefilled))

    def _speeds(self) -> dict[str, Any]:
        """最近成功请求的首字耗时中位数，以及按 token 加权的解码、预填速度：
        几十 token 的追问和几万 token 的冷启动混在一起，取比值的中位数没有意义。"""
        ttfts = [r[0] for r in self.recent if r[0] is not None]
        dec = [(r[2], r[1]) for r in self.recent if r[1]]
        pre = [(r[3], r[0]) for r in self.recent if r[0]]
        return {
            "requests": len(self.recent),
            "ttft_p50": round(statistics.median(ttfts), 2) if ttfts else None,
            "decode_tps": round(sum(n for n, _ in dec) / sum(s for _, s in dec), 1) if dec else None,
            "prefill_tps": round(sum(n for n, _ in pre) / sum(s for _, s in pre), 1) if pre else None,
        }

    def record_context(self, payload: dict[str, Any]):
        """留存一次请求的完整上下文（渲染后的 prompt + 原始 messages）。"""
        with self.lock:
            self.contexts.append(payload)
        if self.context_dir:
            try:
                ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(payload.get("time", time.time())))
                f = self.context_dir / f"req-{ts}-{payload.get('id','x')[:8]}.json"
                f.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
                # 每个文件都含完整 prompt（Claude Code 一次就几百 KB），不清理会一直涨。
                # 文件名以时间戳开头，按名字排序即按时间排序。
                for old in sorted(self.context_dir.glob("req-*.json"))[:-self.keep_files]:
                    old.unlink(missing_ok=True)
            except Exception:
                pass

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            self._trim(now)
            n = len(self.events)
            win_in = sum(e[1] for e in self.events)
            win_out = sum(e[2] for e in self.events)
            win_cached = sum(e[3] for e in self.events)
            # 窗口不足 window 秒时按实际时长折算，避免刚启动时数字虚低
            elapsed = min(self.window, max(1.0, now - self.started))
            scale = 60.0 / elapsed
            return {
                "rpm": round(n * scale, 1),
                "tpm_in": round(win_in * scale),
                "tpm_out": round(win_out * scale),
                "tpm_total": round((win_in + win_out) * scale),
                "window_requests": n,
                "window_seconds": round(elapsed, 1),
                "cache_hit_rate": round(win_cached / win_in * 100, 1) if win_in else 0.0,
                # 启动或切换模型以来（切换时整个 Stats 重建）
                "cache_hit_rate_total": (round(self.total_cached / self.total_in * 100, 1)
                                         if self.total_in else 0.0),
                "total_requests": self.total_requests,
                "total_in": self.total_in,
                "total_out": self.total_out,
                "total_cached": self.total_cached,
                "uptime": round(now - self.started, 1),
                "recent": self._speeds(),
            }

    def recent_contexts(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            items = list(self.contexts)[-limit:]
        # 返回摘要，完整内容按需单独取
        return [
            {
                "id": c.get("id"),
                "time": c.get("time"),
                "model": c.get("model"),
                "input_tokens": c.get("input_tokens"),
                "output_tokens": c.get("output_tokens"),
                "cached_tokens": c.get("cached_tokens"),
                "duration": c.get("duration"),
                "tps": c.get("tps"),
                "ttft": c.get("ttft"),
                "decode_tps": c.get("decode_tps"),
                "n_messages": len(c.get("messages") or []),
                "n_tools": len(c.get("tools") or []),
                "stream": c.get("stream"),
                "stop_reason": c.get("stop_reason"),
                "preview": (c.get("preview") or "")[:200],
            }
            for c in items
        ]

    def context_by_id(self, cid: str) -> dict[str, Any] | None:
        with self.lock:
            for c in reversed(self.contexts):
                if c.get("id") == cid:
                    return c
        return None
