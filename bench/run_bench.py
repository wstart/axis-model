#!/usr/bin/env python3
"""端到端基准：起一个独立的推理服务，回放固定负载，计时并核对输出。

计时、核对、打印指标全在这里（冻结），被测的只是 mlx_server/ 下的服务代码。

  python3 bench/run_bench.py                       # 主负载 + 默认模型
  python3 bench/run_bench.py --workload holdout --model ~/Desktop/model/Qwen3.8-27B-oQ4
  python3 bench/run_bench.py --write-ref           # 用当前代码生成参考输出（只在建基线时）

  # 和线上服务（:1234/:1235）同时跑：换端口（被测服务占 port 和 port+1），限制内存
  AXIS_SPLASH_ARGS="--max-memory 24G" python3 bench/run_bench.py --port 1320

默认模型：环境变量 AXIS_BENCH_MODEL，否则 ~/Desktop/model 下第一个 splash 支持的 MLX
模型（优先已有参考输出的）。参考输出按负载和模型分文件：ref_<负载>_<模型目录名>.json。
现有参考由 splash 1.4.0 + Qwen3.8-27B-oQ4 生成。旧版 mlx-lm 生成的参考已删除：
0.8B 不受 splash 支持；35B 那份是 mlx-lm 的数值，splash 的输出本来就不同。

指标：
  bench_s      全部步骤的墙钟耗时之和（并发的一对按整体墙钟算）——主指标，越低越好
  cold_s       冷启动步骤（全新系统提示）的耗时之和
  hot_ms       其余步骤耗时的中位数
  ttft_ms      流式步骤首个内容块到达的中位耗时
  peak_mem_gb  服务端 MLX 峰值内存
  startup_s    服务从启动到 /health 就绪

贪心解码（temperature=0），每步输出必须与参考一致，否则以退出码 3 失败：
防止靠截断输出、跳过计算换速度。随机种子不起作用。为了让输出可复现：
  - 被测服务的 AXIS_SPLASH_ARGS 自动加上 --verify-rows all（外部已设的值保留）：
    MoE 默认按耗时决定每轮校验几个草稿 token，同一贪心请求每次输出可能不同
  - 并发的那一对步骤只比结构（块类型、工具名、stop），不比原文：并发时 splash
    的批处理会改变数值
  - max_tokens 截断出的半截工具参数解析不了，原样保留字符串参与比对

服务先监听端口、再在后台加载模型（加载期间 /health 回 loading），startup_s 计到
status 为 ok。
"""

from __future__ import annotations

import argparse
import copy
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REQ_TIMEOUT = 600
SPLASH_ENGINE = Path(os.environ.get("SPLASH_ROOT", "/opt/homebrew/opt/splash/libexec")) / "engine" / "splash"


def splash_supported(d: Path) -> bool:
    """splash 能单独加载的 MLX 模型：权重下完了、不是草稿或 MTP 头、过得了 model-check。"""
    cfg = d / "config.json"
    if not cfg.exists() or not any(d.glob("*.safetensors")) or any(d.glob("*.aria2")):
        return False
    text = cfg.read_text(errors="ignore")
    # 草稿只给主模型配对用；MTP 头能过 model-check，却不能单独加载
    if "dflash_config" in text or re.search(r'"model_type"\s*:\s*"[^"]*_mtp"', text):
        return False
    return subprocess.run([str(SPLASH_ENGINE), "model-check", "mlx-affine", "none", str(cfg)],
                          capture_output=True).returncode == 0


def default_model(workload: str) -> str:
    if os.environ.get("AXIS_BENCH_MODEL"):
        return os.environ["AXIS_BENCH_MODEL"]
    root = Path.home() / "Desktop" / "model"
    found = [d for d in sorted(root.iterdir()) if d.is_dir() and splash_supported(d)] \
        if root.is_dir() else []
    # 优先已有参考输出的：没有参考只能先 --write-ref
    with_ref = [d for d in found if (HERE / f"ref_{workload}_{d.name}.json").exists()]
    return str((with_ref or found or [""])[0])


# ---------------- 服务进程 ----------------

class Server:
    def __init__(self, model: str, port: int):
        self.port = port
        self.tmp = Path(tempfile.mkdtemp(prefix="axis-bench-"))
        self.log = self.tmp / "server.log"
        for d in ("cache", "contexts", "models"):
            (self.tmp / d).mkdir()
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                sys.exit(f"端口 {port} 已被占用（上次的服务没退？）")
        # 外部已设的 AXIS_SPLASH_ARGS（如 --max-memory）保留，没指定 --verify-rows 就补上 all：
        # MoE 默认按耗时决定每轮校验几个草稿 token，贪心输出每次可能不同，没法逐字核对
        extra = os.environ.get("AXIS_SPLASH_ARGS", "")
        if not any(a.startswith("--verify-rows") for a in shlex.split(extra)):
            extra = f"{extra} --verify-rows all".strip()
        self.proc = subprocess.Popen(
            [sys.executable, "server.py", "--model", model, "--port", str(port),
             "--cache-dir", str(self.tmp / "cache"), "--context-dir", str(self.tmp / "contexts"),
             "--model-root", str(self.tmp / "models")],
            cwd=ROOT / "mlx_server", stdout=open(self.log, "wb"), stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(os.environ, PYTHONUNBUFFERED="1", AXIS_SPLASH_ARGS=extra))

    def wait_ready(self, timeout: float = 600) -> float:
        """等到 /health 的 status 为 ok。服务先监听端口再加载模型，加载期间回 loading。"""
        t0 = time.time()
        last = b""
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("服务进程提前退出")
            try:
                _, last = get(self.port, "/health")
                if json.loads(last).get("status") == "ok":
                    return time.time() - t0
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"服务启动超时，最后一次 /health：{last.decode(errors='replace') or '连不上'}")

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc.wait()

    def tail(self, n: int = 25) -> str:
        lines = self.log.read_text(errors="replace").splitlines()
        return "\n".join(lines[-n:])


def get(port: int, path: str) -> tuple[int, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    out = r.read()
    c.close()
    return r.status, out


# ---------------- 协议客户端 ----------------

def _events(resp):
    """逐个产出 SSE 事件 (event, data)。"""
    event, data = None, []
    for raw in resp:
        line = raw.decode().rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = None, []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())


def call_messages(port: int, session: str, body: dict, stream: bool,
                  disconnect: bool = False) -> dict:
    """Anthropic /v1/messages。返回 {content, stop_reason, usage, ttft}。"""
    body = dict(body, stream=stream)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=REQ_TIMEOUT)
    headers = {"Content-Type": "application/json"}
    if session:
        headers["x-claude-code-session-id"] = session
    t0 = time.time()
    c.request("POST", "/v1/messages", body=json.dumps(body), headers=headers)
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
    if not stream:
        d = json.loads(r.read())
        c.close()
        return {"content": d["content"], "stop_reason": d["stop_reason"],
                "usage": d["usage"], "ttft": None}

    blocks: dict[int, dict] = {}
    partial: dict[int, str] = {}
    out = {"stop_reason": None, "usage": {}, "ttft": None}
    for ev, data in _events(r):
        d = json.loads(data)
        if ev == "error":
            raise RuntimeError(f"流内错误：{d}")
        if ev == "content_block_start":
            if out["ttft"] is None:
                out["ttft"] = time.time() - t0
            blocks[d["index"]] = dict(d["content_block"])
        elif ev == "content_block_delta":
            if disconnect:
                r.close()
                c.close()
                return {"disconnected": True, "ttft": time.time() - t0}
            delta = d["delta"]
            b = blocks[d["index"]]
            if delta["type"] == "text_delta":
                b["text"] = b.get("text", "") + delta["text"]
            elif delta["type"] == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + delta["thinking"]
            elif delta["type"] == "input_json_delta":
                partial[d["index"]] = partial.get(d["index"], "") + delta["partial_json"]
        elif ev == "message_start":
            out["usage"] = d["message"].get("usage", {})
        elif ev == "message_delta":
            out["stop_reason"] = d["delta"].get("stop_reason")
            out["usage"] = dict(out["usage"], **d.get("usage", {}))
    c.close()
    for i, s in partial.items():
        blocks[i]["input"] = tool_args(s)
    out["content"] = [blocks[i] for i in sorted(blocks)]
    return out


def tool_args(s: str):
    """工具参数的 JSON。max_tokens 截断时是半截、解析不了，原样保留字符串参与比对。"""
    try:
        return json.loads(s) if s else {}
    except ValueError:
        return s


def call_openai(port: int, body: dict) -> dict:
    """OpenAI /chat/completions 流式。返回 {message, finish_reason, usage, ttft}。"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=REQ_TIMEOUT)
    t0 = time.time()
    c.request("POST", "/chat/completions", body=json.dumps(body),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
    text, calls, finish, usage, ttft = "", {}, None, {}, None
    for _, data in _events(r):
        if data == "[DONE]":
            break
        d = json.loads(data)
        if "error" in d:
            raise RuntimeError(f"流内错误：{d}")
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices", []):
            delta = ch.get("delta") or {}
            if delta.get("content"):
                if ttft is None:
                    ttft = time.time() - t0
                text += delta["content"]
            for tc in delta.get("tool_calls") or []:
                if ttft is None:
                    ttft = time.time() - t0
                cur = calls.setdefault(tc["index"], {"id": tc.get("id"), "name": "", "arguments": ""})
                fn = tc.get("function") or {}
                cur["name"] += fn.get("name") or ""
                cur["arguments"] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    c.close()
    msg = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = [{"id": v["id"], "type": "function",
                              "function": {"name": v["name"], "arguments": v["arguments"]}}
                             for _, v in sorted(calls.items())]
    return {"message": msg, "finish_reason": finish, "usage": usage, "ttft": ttft}


# ---------------- 负载回放 ----------------

def normalize(kind: str, res: dict) -> list:
    """用于和参考比对的输出：去掉随机 id，只留内容。"""
    if kind == "messages":
        out = []
        for b in res["content"]:
            if b["type"] == "text":
                out.append(["text", b.get("text", "")])
            elif b["type"] == "tool_use":
                out.append(["tool_use", b["name"], b.get("input", {})])
            elif b["type"] == "thinking":
                out.append(["thinking", b.get("thinking", "")])
        return out + [["stop", res["stop_reason"]]]
    m = res["message"]
    calls = [[t["function"]["name"], tool_args(t["function"]["arguments"])]
             for t in m.get("tool_calls") or []]
    return [["text", m["content"] or ""], ["calls", calls], ["stop", res["finish_reason"]]]


def shape(out: list) -> list:
    """normalize 结果的结构：块类型、工具名、stop，不含正文与参数。"""
    s = []
    for item in out:
        if item[0] == "tool_use":
            s.append(item[:2])
        elif item[0] == "calls":
            s.append(["calls", [c[0] for c in item[1]]])
        elif item[0] == "stop":
            s.append(item)
        elif item[1]:                   # text / thinking 只看有没有
            s.append(item[:1])
    return s


class Replay:
    def __init__(self, port: int, steps: list[dict]):
        self.port = port
        self.steps = {s["name"]: s for s in steps}
        self.state: dict[str, dict] = {}     # 步骤名 → {kind, session, body, result}

    def build(self, s: dict) -> tuple[str, str, dict, bool]:
        """返回 (kind, session, body, stream)。续聊步骤由上一步的真实输出拼出来，
        和 Claude Code / dsh 把服务返回的内容原样发回一样。

        唯一的改动是工具调用 id：服务生成的是随机串，而它会被渲染进下一轮
        prompt（<tool_response id=...>），每次运行 prompt 都不同，输出就无法
        与参考逐字比对。这里换成按步骤编号的固定值。"""
        if "continue" not in s:
            return s["kind"], s.get("session", ""), copy.deepcopy(s["body"]), s["stream"]
        prev = self.state[s["continue"]]
        kind, body, res = prev["kind"], copy.deepcopy(prev["body"]), copy.deepcopy(prev["result"])
        if kind == "messages":
            for i, b in enumerate(b for b in res["content"] if b["type"] == "tool_use"):
                b["id"] = f"toolu_{s['continue']}_{i}"
        else:
            for i, t in enumerate(res["message"].get("tool_calls") or []):
                t["id"] = f"call_{s['continue']}_{i}"
        body["max_tokens"] = s["max_tokens"]
        fu = s["followup"]
        if kind == "messages":
            body["messages"].append({"role": "assistant", "content": res["content"]})
            uses = [b for b in res["content"] if b["type"] == "tool_use"]
            if uses and fu["tool_result"] is not None:
                body["messages"].append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": b["id"], "content": fu["tool_result"]}
                    for b in uses]})
            else:
                body["messages"].append({"role": "user", "content": [{"type": "text", "text": fu["text"]}]})
        else:
            m = res["message"]
            body["messages"].append(m)
            if m.get("tool_calls") and fu["tool_result"] is not None:
                for t in m["tool_calls"]:
                    body["messages"].append({"role": "tool", "tool_call_id": t["id"],
                                             "content": fu["tool_result"]})
            else:
                body["messages"].append({"role": "user", "content": fu["text"]})
        return kind, prev["session"], body, s["stream"]

    def run_step(self, s: dict) -> dict:
        kind, session, body, stream = self.build(s)
        t0 = time.time()
        if kind == "messages":
            res = call_messages(self.port, session, body, stream, s.get("disconnect", False))
        else:
            res = call_openai(self.port, body)
        res["latency"] = time.time() - t0
        self.state[s["name"]] = {"kind": kind, "session": session, "body": body, "result": res}
        return res


def run(args) -> int:
    wl = json.loads((HERE / f"workload_{args.workload}.json").read_text())
    steps = wl["steps"]
    model = os.path.expanduser(args.model or default_model(args.workload))
    if not model:
        sys.exit("~/Desktop/model 下没有 splash 支持的 MLX 模型：用 --model 或 AXIS_BENCH_MODEL 指定")
    tag = next((x.split("--")[-1] for x in Path(model).parts if x.startswith("models--")),
               Path(model.rstrip("/")).name)
    ref_path = HERE / f"ref_{args.workload}_{tag}.json"
    if not args.write_ref and not ref_path.exists():
        sys.exit(f"缺少参考输出 {ref_path.name}：先用基线代码跑一次 --write-ref")

    srv = Server(model, args.port)
    try:
        startup = srv.wait_ready()
        rp = Replay(args.port, steps)
        rows, total, cold, hot, ttfts = [], 0.0, 0.0, [], []
        parallel_of = {s["parallel"]: s["name"] for s in steps if s.get("parallel")}
        for s in steps:
            if s["name"] in parallel_of:
                continue        # 已和搭档一起跑过
            if s.get("parallel"):
                mate = rp.steps[s["parallel"]]
                errs: list[BaseException] = []

                def go(x):
                    try:
                        rp.run_step(x)
                    except BaseException as e:  # noqa: BLE001
                        errs.append(e)
                t0 = time.time()
                ths = [threading.Thread(target=go, args=(x,)) for x in (s, mate)]
                for th in ths:
                    th.start()
                for th in ths:
                    th.join()
                if errs:
                    raise errs[0]
                wall = time.time() - t0
                total += wall
                hot.append(wall)
                for x in (s, mate):
                    rows.append((x["name"], rp.state[x["name"]]["result"]))
                continue
            res = rp.run_step(s)
            total += res["latency"]
            if s.get("cold"):
                cold += res["latency"]
            else:
                hot.append(res["latency"])
            if s.get("stream") and res.get("ttft") is not None and not s.get("cold") \
                    and not s.get("disconnect"):
                ttfts.append(res["ttft"])
            rows.append((s["name"], res))

        _, st = get(args.port, "/stats")
        peak = json.loads(st).get("mlx_peak_gb", 0.0)

        print(f"{'步骤':<6}{'耗时s':>8}{'首块s':>8}{'输入':>8}{'缓存':>8}{'输出':>6}")
        outputs = {}
        for name, res in rows:
            u = res.get("usage") or {}
            inp = u.get("input_tokens", u.get("prompt_tokens", ""))
            hit = u.get("cache_read_input_tokens", u.get("prompt_cache_hit_tokens", ""))
            out = u.get("output_tokens", u.get("completion_tokens", ""))
            ttft = f"{res['ttft']:.2f}" if res.get("ttft") is not None else "-"
            print(f"{name:<6}{res['latency']:>8.2f}{ttft:>8}{inp:>8}{hit:>8}{out:>6}")
            if not res.get("disconnected"):
                outputs[name] = normalize(rp.state[name]["kind"], res)

        if args.write_ref:
            ref_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=1))
            print(f"已写参考输出 {ref_path.name}")
        ref = json.loads(ref_path.read_text())
        # 并发的那一对只比结构：并发时 splash 的批处理会改变数值，原文不可复现
        par = {x for s in steps if s.get("parallel") for x in (s["name"], s["parallel"])}
        bad = [n for n in ref if (shape(outputs[n]) != shape(ref[n]) if n in par and n in outputs
                                  else outputs.get(n) != ref[n])]
        for n in bad:
            print(f"✗ {n} 输出与参考不一致\n  参考：{json.dumps(ref[n], ensure_ascii=False)[:300]}"
                  f"\n  实际：{json.dumps(outputs.get(n), ensure_ascii=False)[:300]}")

        print(f"startup_s: {startup:.3f}")
        print(f"cold_s: {cold:.3f}")
        print(f"hot_ms: {statistics.median(hot) * 1000:.1f}")
        print(f"ttft_ms: {statistics.median(ttfts) * 1000:.1f}")
        print(f"peak_mem_gb: {peak:.3f}")
        print(f"mismatches: {len(bad)}")
        if bad:
            print("输出与参考不一致，判为失败")
            return 3
        print(f"bench_s: {total:.3f}")
        return 0
    except Exception as e:
        print(f"基准失败：{e!r}\n--- 服务日志末尾 ---\n{srv.tail()}")
        return 2
    finally:
        srv.stop()
        shutil.rmtree(srv.tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="默认见文件开头说明")
    ap.add_argument("--workload", default="main", choices=["main", "holdout"])
    ap.add_argument("--port", type=int, default=18234)
    ap.add_argument("--write-ref", action="store_true")
    sys.exit(run(ap.parse_args()))
