"""Read-only helpers over an agent request body, for both OpenAI and Anthropic messages.

Stages use these to see the task (first user message), the latest instruction, tool results and
how far the agent has got, without caring which protocol the agent speaks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ERROR_HINT = re.compile(
    r"(traceback \(most recent call last\)|\berror\b[:\[]|\bfailed\b|\bexception\b|"
    r"exit code [1-9]|exited with code [1-9]|command not found|no such file|"
    r"\bFAIL\b|✗|AssertionError|TypeError|SyntaxError)", re.IGNORECASE)


def text_of(content: Any) -> str:
    """Plain text of a message/tool content: a string or a list of text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text") and isinstance(
                    p.get("text"), str):
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return ""


def only_text_parts(content: Any) -> bool:
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") == "text" for p in content)


@dataclass
class ToolResult:
    """One tool output inside the request. `path` locates it for in-place replacement."""

    call_id: str
    tool_name: str | None
    text: str
    is_error: bool
    path: tuple[int, ...]  # (message index,) for OpenAI; (message index, block index) Anthropic


class Conversation:
    def __init__(self, protocol: str, body: dict[str, Any]) -> None:
        self.protocol = protocol
        self.body = body
        msgs = body.get("messages")
        self.messages: list[dict[str, Any]] = [m for m in msgs if isinstance(m, dict)] \
            if isinstance(msgs, list) else []

    # -- basics --------------------------------------------------------------------------

    @property
    def tools(self) -> list[str]:
        names = []
        for t in self.body.get("tools") or []:
            if not isinstance(t, dict):
                continue
            name = (t.get("function") or {}).get("name") if "function" in t else t.get("name")
            if isinstance(name, str):
                names.append(name)
        return names

    def system_text(self) -> str:
        if self.protocol == "anthropic":
            return text_of(self.body.get("system"))
        return "\n".join(text_of(m.get("content")) for m in self.messages
                         if m.get("role") in ("system", "developer"))

    def _user_texts(self) -> list[str]:
        """User-authored text (tool results excluded), in order."""
        out = []
        for m in self.messages:
            if m.get("role") != "user":
                continue
            content = m.get("content")
            if isinstance(content, list):
                content = [p for p in content
                           if not (isinstance(p, dict) and p.get("type") == "tool_result")]
            text = text_of(content).strip()
            if text:
                out.append(text)
        return out

    def goal(self) -> str:
        texts = self._user_texts()
        return texts[0] if texts else ""

    def latest_user(self) -> str:
        texts = self._user_texts()
        return texts[-1] if texts else ""

    def assistant_turns(self) -> int:
        return sum(1 for m in self.messages if m.get("role") == "assistant")

    def last_assistant_text(self) -> str:
        for m in reversed(self.messages):
            if m.get("role") == "assistant":
                content = m.get("content")
                if isinstance(content, list):
                    content = [p for p in content if isinstance(p, dict) and p.get("type") == "text"]
                return text_of(content)
        return ""

    # -- tool results --------------------------------------------------------------------

    def _tool_names(self) -> dict[str, str]:
        names: dict[str, str] = {}
        for m in self.messages:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:  # OpenAI
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    fn = (tc.get("function") or {}).get("name")
                    if isinstance(fn, str):
                        names[tc["id"]] = fn
            content = m.get("content")
            if isinstance(content, list):  # Anthropic
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(
                            b.get("id"), str) and isinstance(b.get("name"), str):
                        names[b["id"]] = b["name"]
        return names

    def tool_results(self) -> list[ToolResult]:
        names = self._tool_names()
        out: list[ToolResult] = []
        for i, m in enumerate(self.messages):
            if self.protocol == "openai":
                if m.get("role") == "tool" and only_text_parts(m.get("content")):
                    cid = str(m.get("tool_call_id") or "")
                    out.append(ToolResult(cid, names.get(cid), text_of(m.get("content")),
                                          False, (i,)))
                continue
            content = m.get("content")
            if m.get("role") != "user" or not isinstance(content, list):
                continue
            for j, b in enumerate(content):
                if isinstance(b, dict) and b.get("type") == "tool_result" and only_text_parts(
                        b.get("content", "")):
                    cid = str(b.get("tool_use_id") or "")
                    out.append(ToolResult(cid, names.get(cid), text_of(b.get("content", "")),
                                          bool(b.get("is_error")), (i, j)))
        return out

    def last_message_is_tool_result(self) -> bool:
        if not self.messages:
            return False
        m = self.messages[-1]
        if m.get("role") == "tool":
            return True
        content = m.get("content")
        return m.get("role") == "user" and isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content)

    def replace_tool_text(self, result: ToolResult, new_text: str) -> None:
        """Replace one tool output's text in self.body (mutates the parsed body)."""
        if self.protocol == "openai":
            self.messages[result.path[0]]["content"] = new_text
        else:
            i, j = result.path
            self.messages[i]["content"][j]["content"] = new_text


def looks_like_error(text: str) -> bool:
    return bool(ERROR_HINT.search(text[-3000:]))
