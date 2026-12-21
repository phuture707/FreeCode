"""Two-tier memory management: context compaction/token budgeting and persistent MEMORY.md."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Config, GLOBAL_DIR

if TYPE_CHECKING:
    from .model_manager import ModelManager


def estimate_tokens(text: str) -> int:
    """Conservative local token estimator (~3.0 chars per token for code/JSON/prose)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.0))


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    total = 8  # role + chat-template framing overhead
    content = msg.get("content") or ""
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    total += estimate_tokens(str(part.get("text") or ""))
                elif part.get("type") == "image_url":
                    total += 512
    if msg.get("tool_calls"):
        total += estimate_tokens(json.dumps(msg["tool_calls"]))
    return total


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    total = sum(estimate_message_tokens(m) for m in messages)
    if tools:
        total += estimate_tokens(json.dumps(tools))
    return total


def truncate_tool_output(text: str, max_chars: int = 12000) -> str:
    """Keep head and tail of oversized tool output so context doesn't blow up."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head
    omitted = len(text) - max_chars
    return (
        f"{text[:head]}\n\n"
        f"... [truncated {omitted} characters to protect context window; "
        f"read smaller line ranges if needed] ...\n\n"
        f"{text[-tail:]}"
    )


class PersistentMemory:
    """Cross-session persistent memory stored in global and project MEMORY.md files."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.global_path = GLOBAL_DIR / "MEMORY.md"
        self.project_path = workspace / ".localcode" / "MEMORY.md"

    def _path_for(self, scope: str) -> Path:
        if scope == "global":
            return self.global_path
        return self.project_path

    def read(self, scope: str = "all") -> str:
        if scope in ("global", "project"):
            p = self._path_for(scope)
            return p.read_text(encoding="utf-8") if p.is_file() else ""

        parts: list[str] = []
        if self.global_path.is_file():
            g = self.global_path.read_text(encoding="utf-8").strip()
            if g:
                parts.append(f"## Global Memory ({self.global_path})\n{g}")
        if self.project_path.is_file():
            p = self.project_path.read_text(encoding="utf-8").strip()
            if p:
                parts.append(f"## Project Memory ({self.project_path})\n{p}")
        return "\n\n".join(parts)

    def append(self, note: str, scope: str = "project") -> Path:
        p = self._path_for(scope)
        p.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        entry = f"- [{stamp}] {note.strip()}\n"
        existing = p.read_text(encoding="utf-8") if p.is_file() else f"# {scope.title()} Memory\n\n"
        if existing and not existing.endswith("\n"):
            existing += "\n"
        p.write_text(existing + entry, encoding="utf-8")
        return p

    def write(self, content: str, scope: str = "project") -> Path:
        p = self._path_for(scope)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def clear(self, scope: str = "project") -> None:
        p = self._path_for(scope)
        if p.is_file():
            p.unlink()

    def format_for_system_prompt(self, max_chars: int = 4000) -> str:
        raw = self.read("all").strip()
        if not raw:
            return ""
        if len(raw) > max_chars:
            raw = raw[:max_chars] + "\n... [memory truncated; use memory_read for full content]"
        return f"\n\n# Persistent Memory\n{raw}"


@dataclass
class CompactionResult:
    compacted: bool
    before_tokens: int
    after_tokens: int
    summarized_messages: int
    summary_preview: str = ""


class ContextManager:
    """Manages active conversation history, token budget, and automatic/manual compaction."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.last_reported_prompt_tokens: int = 0
        self.compaction_count: int = 0

    def usage_stats(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        est = estimate_messages_tokens(messages, tools=tools)
        ctx = max(512, self.config.ctx_size)
        prompt_budget = max(512, ctx - min(self.config.max_tokens, ctx // 3))
        ratio = min(1.0, est / ctx)
        return {
            "estimated_tokens": est,
            "last_prompt_tokens": self.last_reported_prompt_tokens,
            "ctx_size": ctx,
            "usage_pct": round(ratio * 100, 1),
            "compact_at_tokens": int(prompt_budget * self.config.compact_threshold),
            "message_count": len(messages),
            "compaction_count": self.compaction_count,
        }

    def _trim_old_tool_outputs(
        self,
        messages: list[dict[str, Any]],
        keep_last_tools: int = 2,
    ) -> int:
        """Trim older tool outputs in-place when a single turn has many large tool calls."""
        tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        if len(tool_indices) <= keep_last_tools:
            return 0
        trimmed = 0
        for idx in tool_indices[:-keep_last_tools]:
            content = messages[idx].get("content") or ""
            if len(content) > 400:
                name = messages[idx].get("name", "tool")
                messages[idx]["content"] = (
                    f"[Earlier {name} output trimmed to fit context window; "
                    f"originally {len(content)} chars]\n{content[:250]}..."
                )
                trimmed += 1
        return trimmed

    def _find_safe_split_index(self, messages: list[dict[str, Any]]) -> int:
        """Keep system prompt (index 0) and the last `keep_recent_turns` user turns intact."""
        if len(messages) <= 2:
            return 1

        user_indices = [i for i, m in enumerate(messages) if i > 0 and m.get("role") == "user"]
        keep_turns = max(1, self.config.keep_recent_turns)
        if len(user_indices) <= keep_turns:
            return 1

        split_idx = user_indices[-keep_turns]
        while split_idx > 1 and messages[split_idx].get("role") == "tool":
            split_idx -= 1
        return split_idx

    def _deterministic_fallback_summary(self, old_msgs: list[dict[str, Any]]) -> str:
        lines: list[str] = ["[Compacted conversation summary]"]
        for m in old_msgs:
            role = m.get("role", "unknown")
            content = (m.get("content") or "").strip().replace("\n", " ")
            if role == "user":
                lines.append(f"- User asked: {content[:180]}")
            elif role == "assistant":
                if m.get("tool_calls"):
                    names = [tc.get("function", {}).get("name", "?") for tc in m["tool_calls"]]
                    lines.append(f"- Assistant called tools: {', '.join(names)}")
                if content:
                    lines.append(f"- Assistant: {content[:180]}")
            elif role == "tool":
                lines.append(f"- Tool output ({m.get('name', 'tool')}): {content[:120]}")
        return "\n".join(lines[-25:])

    def emergency_shrink(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        target_ratio: float = 0.72,
    ) -> CompactionResult:
        """Aggressively shrink messages deterministically after exceed_context_size_error."""
        before = estimate_messages_tokens(messages, tools=tools)
        target_tokens = int(max(512, self.config.ctx_size) * target_ratio)
        trimmed = 0

        # 1. Trim older tool outputs down aggressively
        trimmed += self._trim_old_tool_outputs(messages, keep_last_tools=1)

        # 2. Compact older turns deterministically (no LLM call — prompt is already over budget)
        split_idx = self._find_safe_split_index(messages)
        if split_idx > 1:
            old_msgs = messages[1:split_idx]
            summary = self._deterministic_fallback_summary(old_msgs)
            messages[1:split_idx] = [{"role": "user", "content": summary}]
            trimmed += len(old_msgs)

        # 3. If still large, truncate even the newest tool output(s) down progressively
        for cap in (12000, 6000, 2500, 1000):
            if estimate_messages_tokens(messages, tools=tools) <= target_tokens:
                break
            for m in messages:
                if m.get("role") == "tool":
                    c = m.get("content") or ""
                    if isinstance(c, str) and len(c) > cap:
                        m["content"] = truncate_tool_output(c, max_chars=cap)
                        trimmed += 1

        # 4. Last resort: drop oldest non-system messages before the latest user/tool tail
        while len(messages) > 3 and estimate_messages_tokens(messages, tools=tools) > target_tokens:
            dropped = messages.pop(1)
            if dropped.get("role") == "assistant" and messages[1].get("role") == "tool":
                while len(messages) > 2 and messages[1].get("role") == "tool":
                    messages.pop(1)
            trimmed += 1

        after = estimate_messages_tokens(messages, tools=tools)
        self.last_reported_prompt_tokens = 0
        self.compaction_count += 1
        return CompactionResult(trimmed > 0, before, after, trimmed, "Emergency context shrink")

    def maybe_compact(
        self,
        messages: list[dict[str, Any]],
        model_manager: "ModelManager | None" = None,
        force: bool = False,
        tools: list[dict[str, Any]] | None = None,
    ) -> CompactionResult:
        before = estimate_messages_tokens(messages, tools=tools)
        prompt_budget = max(512, self.config.ctx_size - min(self.config.max_tokens, self.config.ctx_size // 3))
        threshold = int(prompt_budget * self.config.compact_threshold)

        if not force and before < threshold:
            return CompactionResult(False, before, before, 0)

        # First, trim older bulky tool outputs (also helps within a single long turn)
        keep_tools = 5 if self.config.ctx_size > 2000 else 2
        trimmed_tools = self._trim_old_tool_outputs(messages, keep_last_tools=keep_tools)
        after_trim = estimate_messages_tokens(messages, tools=tools)
        if not force and after_trim < threshold and trimmed_tools > 0:
            self.compaction_count += 1
            return CompactionResult(True, before, after_trim, trimmed_tools, "Trimmed older tool outputs")

        split_idx = self._find_safe_split_index(messages)
        if split_idx <= 1:
            if trimmed_tools > 0:
                self.compaction_count += 1
                return CompactionResult(True, before, after_trim, trimmed_tools, "Trimmed older tool outputs")
            return CompactionResult(False, before, before, 0)

        old_msgs = messages[1:split_idx]
        if not old_msgs:
            return CompactionResult(False, before, before, 0)

        summary_text = ""
        if model_manager and model_manager.is_connected() and after_trim < self.config.ctx_size:
            transcript_lines: list[str] = []
            for m in old_msgs:
                role = m.get("role", "")
                c = (m.get("content") or "").strip()
                if len(c) > 500:
                    c = c[:500] + "..."
                transcript_lines.append(f"{role.upper()}: {c}")
            transcript = "\n".join(transcript_lines)
            prompt_msgs = [
                {
                    "role": "system",
                    "content": (
                        "Summarize the earlier conversation concisely for continuing work. "
                        "Preserve: user goals, files read/edited, key decisions, errors, and next steps."
                    ),
                },
                {"role": "user", "content": transcript[:8000]},
            ]
            try:
                resp = model_manager.chat_completion(prompt_msgs, tools=None)
                summary_text = resp.content.strip()
            except Exception:
                summary_text = ""

        if not summary_text:
            summary_text = self._deterministic_fallback_summary(old_msgs)

        summary_msg = {
            "role": "user",
            "content": f"<compacted_context>\n{summary_text}\n</compacted_context>",
        }
        messages[1:split_idx] = [summary_msg]
        after = estimate_messages_tokens(messages, tools=tools)
        self.compaction_count += 1
        return CompactionResult(
            compacted=True,
            before_tokens=before,
            after_tokens=after,
            summarized_messages=len(old_msgs),
            summary_preview=summary_text[:200],
        )
