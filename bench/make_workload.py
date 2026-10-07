#!/usr/bin/env python3
"""生成基准负载（只需跑一次，产物冻结进仓库）。

用 Python 标准库源码当素材，拼出与 Claude Code 请求形状相近的负载：
约 2 万 token 的公共系统提示 + 每个项目自己的尾巴（CLAUDE.md、工作目录），
十几个长描述工具，工具结果是几千字的文件内容。素材在这里一次性写进 JSON，
之后基准只读 JSON，不再依赖本机 Python 版本。

  python3 bench/make_workload.py
"""

from __future__ import annotations

import builtins
import importlib
import inspect
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def src(mod: str, start: int, n: int) -> str:
    text = inspect.getsource(importlib.import_module(mod))
    return text[start:start + n]


def doc(obj: str) -> str:
    """取 a.b.C.meth 这类路径的文档：先导入最长的模块前缀，再逐级取属性。"""
    parts = obj.split(".")
    for i in range(len(parts), 0, -1):
        try:
            target = importlib.import_module(".".join(parts[:i]))
            break
        except ImportError:
            continue
    else:
        target, i = builtins, 0
    for name in parts[i:]:
        target = getattr(target, name)
    return inspect.getdoc(target) or obj


INTRO = ("You are an interactive CLI agent that helps users with software engineering tasks. "
         "Use the instructions below and the tools available to you to assist the user.\n"
         "IMPORTANT: Only use tools when needed. Read files before editing them. "
         "Keep answers short and precise.")

# Claude Code 的工具名与参数，描述用标准库文档撑出相近的长度
TOOL_SPECS = [
    ("Bash", {"command": "string", "timeout": "integer", "description": "string"}, "subprocess.run"),
    ("Read", {"file_path": "string", "offset": "integer", "limit": "integer"}, "pathlib.Path.read_text"),
    ("Write", {"file_path": "string", "content": "string"}, "pathlib.Path.write_text"),
    ("Edit", {"file_path": "string", "old_string": "string", "new_string": "string"}, "str.replace"),
    ("Glob", {"pattern": "string", "path": "string"}, "glob.glob"),
    ("Grep", {"pattern": "string", "path": "string", "glob": "string"}, "re.search"),
    ("TodoWrite", {"todos": "array"}, "collections.OrderedDict"),
    ("WebFetch", {"url": "string", "prompt": "string"}, "urllib.request.urlopen"),
    ("WebSearch", {"query": "string"}, "urllib.parse.urlencode"),
    ("Task", {"description": "string", "prompt": "string"}, "concurrent.futures.ThreadPoolExecutor"),
    ("NotebookEdit", {"notebook_path": "string", "new_source": "string"}, "json.dumps"),
    ("LS", {"path": "string"}, "os.listdir"),
    ("MultiEdit", {"file_path": "string", "edits": "array"}, "difflib.unified_diff"),
    ("ExitPlanMode", {"plan": "string"}, "textwrap.dedent"),
]


def tools() -> list[dict]:
    out = []
    for name, params, ref in TOOL_SPECS:
        out.append({
            "name": name,
            "description": f"{name} tool. Usage notes follow.\n\n" + doc(ref)[:1800],
            "input_schema": {
                "type": "object",
                "properties": {k: {"type": t, "description": f"The {k.replace('_', ' ')}"}
                               for k, t in params.items()},
                "required": [next(iter(params))],
            },
        })
    return out


def openai_tools(n: int) -> list[dict]:
    return [{"type": "function", "function": {
        "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
        for t in tools()[:n]]


def system(common: list[tuple[str, int, int]], tail: list[tuple[str, int, int]], cwd: str) -> list[dict]:
    body = "\n\n".join(src(*c) for c in common)
    proj = "\n\n".join(src(*t) for t in tail)
    return [
        {"type": "text", "text": INTRO},
        {"type": "text", "text": "# Reference material\n\n" + body},
        {"type": "text", "text": f"# Environment\nWorking directory: {cwd}\n\n"
                                 f"# Project instructions (CLAUDE.md)\n\n" + proj},
    ]


TITLE_SYS = [{"type": "text", "text": (
    "Analyze if this message indicates a new conversation topic. If it does, extract a 2-3 word "
    "title that captures the new topic. Format your response as a JSON object with two fields: "
    "'isNewTopic' (boolean) and 'title' (string, or null if isNewTopic is false). "
    "Only include these fields, no other text.")}]

LONG_GEN = ("Write every integer from 1 to 1500 in ascending order, separated by commas, "
            "without skipping any.")


def user(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def main_workload(common, tail_a, tail_b, files, dsh_sys, q) -> list[dict]:
    """q：各步的提问文本，主负载与留出负载换一套。"""
    sys_a = system(common, tail_a, "/work/project-a")
    sys_b = system(common, tail_b, "/work/project-b")
    tl = tools()

    def msg(name, session, sys_, text, max_tokens, **kw):
        return {"name": name, "kind": "messages", "session": session, "stream": True,
                "body": {"model": "axis_model", "max_tokens": max_tokens, "temperature": 0,
                         "system": sys_, "tools": tl, "messages": [user(text)]}, **kw}

    def cont(name, prev, followup_file, text, max_tokens, **kw):
        return {"name": name, "continue": prev, "stream": True, "max_tokens": max_tokens,
                "followup": {"tool_result": files[followup_file] if followup_file is not None else None,
                             "text": text}, **kw}

    def title(name, session, text):
        return {"name": name, "kind": "messages", "session": session, "stream": False,
                "body": {"model": "axis_model", "max_tokens": 24, "temperature": 0,
                         "system": TITLE_SYS, "messages": [user(text)]}}

    return [
        msg("a1", "A-main-1", sys_a, q[0], 80, cold=True),
        title("t1", "A-title-1", q[0]),
        cont("a2", "a1", 0, q[1], 80),
        cont("a3", "a2", 1, q[2], 80),
        cont("a4", "a3", None, q[3], 80),
        msg("a5", "A-main-2", sys_a, q[4], 64),
        msg("b1", "B-main-1", sys_b, q[5], 80, cold=True),
        dict(title("t2", "B-title-1", q[5]), parallel="b2"),
        cont("b2", "b1", 2, q[6], 80),
        msg("a6", "A-main-3", sys_a, q[7], 64),
        {"name": "d1", "kind": "openai", "session": "", "stream": True, "cold": True,
         "body": {"model": "axis_model", "max_tokens": 64, "temperature": 0, "stream": True,
                  "stream_options": {"include_usage": True}, "tools": openai_tools(6),
                  "messages": [{"role": "system", "content": dsh_sys},
                               {"role": "user", "content": q[8]}]}},
        cont("d2", "d1", 3, q[9], 64),
        dict(msg("x1", "A-main-4", sys_a, LONG_GEN, 1500), disconnect=True),
        msg("a7", "A-main-5", sys_a, q[10], 48),
        cont("a8", "a5", None, q[11], 48),
    ]


QUESTIONS_MAIN = [
    "Read the file /work/project-a/src/config.py and explain what it does.",
    "Now read /work/project-a/src/server.py as well.",
    "Check /work/project-a/src/cache.py too.",
    "Summarize what you found in two sentences.",
    "List the files you would inspect to debug a slow startup.",
    "Read /work/project-b/README.md and summarize it.",
    "What should I change first?",
    "What does the function parse_args do in this project?",
    "Find where the cache is configured.",
    "Explain the result briefly.",
    "Explain the difference between the Read and Grep tools.",
    "And which one would you check first?",
]

QUESTIONS_HOLDOUT = [
    "Open /work/project-a/lib/parser.py and describe its public API.",
    "Also read /work/project-a/lib/lexer.py.",
    "Look at /work/project-a/lib/ast_nodes.py next.",
    "Give me a one-paragraph overview.",
    "Which tests would you run before refactoring the parser?",
    "Read /work/project-b/docs/setup.md and list the setup steps.",
    "Which step is most likely to fail?",
    "How does error recovery work in the parser?",
    "Search for the logging configuration.",
    "What did you find?",
    "When should I use Glob instead of Bash?",
    "Why that one?",
]


def build(kind: str) -> dict:
    if kind == "main":
        common = [("argparse", 0, 40000), ("collections", 0, 22000), ("functools", 0, 14000)]
        tail_a = [("textwrap", 0, 9000)]
        tail_b = [("calendar", 0, 9000)]
        files = [src("configparser", 0, 5000), src("shutil", 0, 5000),
                 src("csv", 0, 5000), src("glob", 0, 4000)]
        dsh_sys = src("email.message", 0, 26000)
        steps = main_workload(common, tail_a, tail_b, files, dsh_sys, QUESTIONS_MAIN)
    else:
        # 留出负载：素材与提问全换，规模缩小一半（跑在 35B 上，冷预填慢得多）
        common = [("dataclasses", 0, 26000), ("enum", 0, 14000)]
        tail_a = [("heapq", 0, 6000)]
        tail_b = [("fractions", 0, 6000)]
        files = [src("tokenize", 0, 4000), src("pprint", 0, 4000),
                 src("statistics", 0, 4000), src("fnmatch", 0, 4000)]
        dsh_sys = src("smtplib", 0, 14000)
        steps = main_workload(common, tail_a, tail_b, files, dsh_sys, QUESTIONS_HOLDOUT)
    return {"kind": kind, "steps": steps}


if __name__ == "__main__":
    for kind in ("main", "holdout"):
        out = HERE / f"workload_{kind}.json"
        out.write_text(json.dumps(build(kind), ensure_ascii=False, indent=1))
        print(f"{out.name}: {out.stat().st_size / 1e3:.0f} KB")
