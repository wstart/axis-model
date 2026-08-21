"""Anthropic Messages API 与 Qwen chat template 之间的互转。

两处要点：
1. Claude Code 会在 messages 里塞 role=system 的提醒；Qwen 模板只认 messages[0]
   位置的 system，所以非首位的要并进相邻 user（合并到末尾，不能挪到开头，
   否则会把 tool_result 挤离首位）。
2. 工具调用：把 Anthropic 的 tools 交给 tokenizer 的模板渲染，回来时要把
   Qwen 输出的 <tool_call><function=...> XML 解析成 tool_use block。
"""

from __future__ import annotations
import json
import re
import uuid
from typing import Any


# ---------- 请求方向：Anthropic -> chat messages ----------

def _text_of(content: Any) -> str:
    """把 Anthropic 的 content（字符串或 block 数组）压成纯文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for b in content:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            inner = b.get("content")
            body = inner if isinstance(inner, str) else _text_of(inner)
            tag = b.get("tool_use_id", "")
            err = " (error)" if b.get("is_error") else ""
            parts.append(f"<tool_response id=\"{tag}\"{err}>\n{body}\n</tool_response>")
        elif t == "tool_use":
            parts.append(
                f"<tool_call>\n<function={b.get('name')}>\n"
                + "".join(
                    f"<parameter={k}>\n{v}\n</parameter>\n"
                    for k, v in (b.get("input") or {}).items()
                )
                + "</function>\n</tool_call>"
            )
        elif t == "image":
            parts.append("[图片]")
    return "\n".join(p for p in parts if p)


def to_chat_messages(body: dict[str, Any], memory: Any = None) -> list[dict[str, str]]:
    """构造出可交给 tokenizer.apply_chat_template 的 messages。

    memory 是 ReplyMemory：遇到本服务上一轮生成的 assistant 消息时，
    用当初的原始输出还原，保证 token 与生成时一致、历史缓存能接上。
    """
    msgs: list[dict[str, str]] = []

    sys_text = _text_of(body.get("system"))
    if sys_text.strip():
        msgs.append({"role": "system", "content": sys_text})

    carry: list[str] = []   # 待并入下一条 user 的中间 system 内容

    for m in body.get("messages", []):
        role = m.get("role")
        text = _text_of(m.get("content"))

        if role == "system":
            # 非首位 system：留到下一条 user 一起发
            if text.strip():
                carry.append(text)
            continue

        if role == "user":
            if carry:
                text = (text + "\n\n" + "\n\n".join(carry)).strip()
                carry = []
            msgs.append({"role": "user", "content": text})
        elif role == "assistant":
            # 优先还原成当初生成的原文，否则由结构化内容拼回来的文本
            # 会和生成时的 token 对不上，历史缓存就在这里断掉。
            original = memory.recall(m.get("content")) if memory else None
            msgs.append({"role": "assistant", "content": original or text})

    if carry:
        # 末尾还剩，附到最后一条 user；没有就单独成一条
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i]["role"] == "user":
                msgs[i]["content"] = (msgs[i]["content"] + "\n\n" + "\n\n".join(carry)).strip()
                break
        else:
            msgs.append({"role": "user", "content": "\n\n".join(carry)})

    return msgs


def to_template_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Anthropic tools -> chat template 期望的 OpenAI 风格 function 定义。"""
    if not tools:
        return None
    out = []
    for t in tools:
        out.append({
            "type": "function",
            "function": {
                "name": t.get("name"),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        })
    return out


# ---------- 响应方向：模型输出 -> Anthropic content blocks ----------

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_TOOLCALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FUNC_RE = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.S)


def split_thinking(text: str) -> tuple[str, str]:
    """拆出思考内容与正文。

    要处理三种形态：
    1. 完整配对 <think>…</think>
    2. 只有 </think>：chat template 已经在 prompt 末尾放了 <think>，
       模型接着往下写，所以输出里只有闭合标签 —— 之前它前面的全是思考
    3. 只有 <think> 没闭合：被 max_tokens 截断，其后全是思考
    """
    # 形态 2 优先判断：有闭合、没开启
    if "</think>" in text and "<think>" not in text:
        thinking, _, body = text.partition("</think>")
        return thinking.strip(), body.strip()

    thinking_parts = _THINK_RE.findall(text)
    body = _THINK_RE.sub("", text)

    # 形态 3
    if "<think>" in body:
        head, _, tail = body.partition("<think>")
        thinking_parts.append(tail)
        body = head

    # 兜底：仍有残留的闭合标签
    if "</think>" in body:
        pre, _, post = body.partition("</think>")
        thinking_parts.append(pre)
        body = post

    return "\n".join(t.strip() for t in thinking_parts if t.strip()), body.strip()


def _coerce(value: str) -> Any:
    """参数值尽量还原成 JSON 类型，失败就保留字符串。"""
    v = value.strip()
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v in ("null", "None"):
        return None
    if re.fullmatch(r"-?\d+", v):
        try:
            return int(v)
        except ValueError:
            pass
    if re.fullmatch(r"-?\d*\.\d+", v):
        try:
            return float(v)
        except ValueError:
            pass
    if (v.startswith("{") and v.endswith("}")) or (v.startswith("[") and v.endswith("]")):
        try:
            return json.loads(v)
        except Exception:
            pass
    return value.strip()


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """解析 Qwen 的 <tool_call><function=名><parameter=k>v</parameter></function>。"""
    calls: list[dict[str, Any]] = []
    for block in _TOOLCALL_RE.findall(text):
        for name, inner in _FUNC_RE.findall(block):
            args = {k.strip(): _coerce(v) for k, v in _PARAM_RE.findall(inner)}
            if not args:
                # 也兼容直接给 JSON 的写法
                try:
                    maybe = json.loads(inner.strip())
                    if isinstance(maybe, dict):
                        args = maybe
                except Exception:
                    pass
            calls.append({
                "type": "tool_use",
                "id": "toolu_" + uuid.uuid4().hex[:20],
                "name": name.strip(),
                "input": args,
            })
    return calls


def strip_tool_calls(text: str) -> str:
    return _TOOLCALL_RE.sub("", text).strip()


def build_content_blocks(raw: str, include_thinking: bool) -> tuple[list[dict[str, Any]], str]:
    """把模型原始输出转成 Anthropic content 数组，并给出 stop_reason。"""
    thinking, body = split_thinking(raw)
    tool_calls = parse_tool_calls(body)
    body = strip_tool_calls(body)

    blocks: list[dict[str, Any]] = []
    if include_thinking and thinking:
        blocks.append({"type": "thinking", "thinking": thinking, "signature": ""})
    if body:
        blocks.append({"type": "text", "text": body})
    blocks.extend(tool_calls)
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    return blocks, ("tool_use" if tool_calls else "end_turn")


class StreamSplitter:
    """把生成中的 token 流切成可以安全下发的正文增量。

    模型原始输出里混着 <think>…</think> 和 <tool_call>…</tool_call>，
    它们必须完整解析才能变成对应的 block。此前的做法是整段生成完再切块
    下发——正确但完全没有流式体验。

    这里改成：正文照常逐字下发，只在缓冲区末尾**可能**是某个标签的开头时
    按住不发，等下一批 token 到了再判断。一旦出现 <tool_call>，其后不再
    下发任何正文（剩下的全是工具 XML，由最终结果里的 tool_use block 承载）。

    thinking 段落默认不下发：cfg.include_thinking 决定它是否作为
    thinking block 出现在最终结果里，流式阶段一律不混进正文。
    """

    _SENTINELS = ("<think>", "</think>", "<tool_call>")

    def __init__(self, in_think: bool = False):
        # 思考模式下 chat template 会在 prompt 末尾放 <think>，
        # 于是生成一开始就处在思考中，只会等到 </think> 才出正文。
        self.in_think = in_think
        self.sealed = False        # 已遇到 <tool_call>，正文到此为止
        self.buf = ""

    @classmethod
    def _held(cls, s: str) -> int:
        """末尾有多少字符可能是某个标签的开头，必须按住不发。"""
        for n in range(min(len(s), max(len(x) for x in cls._SENTINELS) - 1), 0, -1):
            tail = s[-n:]
            if any(x.startswith(tail) for x in cls._SENTINELS):
                return n
        return 0

    def feed(self, text: str) -> str:
        """喂入新生成的片段，返回此刻可以安全下发的正文。"""
        if self.sealed or not text:
            return ""
        self.buf += text
        out: list[str] = []

        while True:
            if self.in_think:
                i = self.buf.find("</think>")
                if i < 0:
                    # 思考内容整体丢弃，但末尾要留够，免得 </think> 被切成两半
                    keep = self._held(self.buf)
                    self.buf = self.buf[-keep:] if keep else ""
                    break
                self.buf = self.buf[i + len("</think>"):]
                self.in_think = False
                continue

            i = self.buf.find("<tool_call>")
            if i >= 0:
                out.append(self.buf[:i])
                self.buf = ""
                self.sealed = True
                break

            i = self.buf.find("<think>")
            if i >= 0:
                out.append(self.buf[:i])
                self.buf = self.buf[i + len("<think>"):]
                self.in_think = True
                continue

            keep = self._held(self.buf)
            if keep:
                out.append(self.buf[:-keep])
                self.buf = self.buf[-keep:]
            else:
                out.append(self.buf)
                self.buf = ""
            break

        return "".join(out)

    def flush(self) -> str:
        """生成结束，把按住的尾巴放出来（此时它已确定不是标签）。"""
        if self.sealed or self.in_think:
            return ""
        tail, self.buf = self.buf, ""
        return tail
