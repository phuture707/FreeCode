"""Core agent loop connecting the local model, context manager, and local file tools."""

from __future__ import annotations

import json
import platform
import re
import threading
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from .config import Config
from .memory import ContextManager, PersistentMemory
from .model_manager import GenerationCancelled, ModelManager
from .repomap import get_or_refresh_project_brief
from .tools import TOOL_SCHEMAS, ToolExecutor


def _looks_like_tool_failure(result: str) -> bool:
    if not result:
        return False
    stripped = result.lstrip()
    if stripped.startswith(("Error", "Invalid ", "Unknown tool", "Loop guard:")):
        return True
    low = stripped.lower()
    if "(timed out" in low or "command timed out" in low:
        return True
    if re.search(r"exit code:\s*[1-9]\d*", low):
        return True
    return False


def build_system_prompt(workspace: Path, memory: PersistentMemory, project_brief: str = "") -> str:
    mem_block = memory.format_for_system_prompt()
    brief_block = (
        f"\n\n<project_brief>\n{project_brief}\n</project_brief>"
        if project_brief
        else ""
    )
    return (
        "You are FreeCode, a local-first AI assistant for coding and general local file tasks.\n"
        f"Workspace: {workspace}\n"
        f"OS: {platform.system()} {platform.release()}"
        f"{brief_block}\n\n"
        "Surgical Mode Guidelines (follow strictly):\n"
        "- Use <project_brief> above to jump straight to the right file without re-listing the whole repo.\n"
        "- Make minimal, surgical edits: change ONLY the lines required for the task.\n"
        "- Always `read_file` before editing. Copy `old_text` VERBATIM (exact text, WITHOUT the `N: ` line-number prefixes) — 3 to 8 lines is ideal.\n"
        "- If `edit_file` fails once, STOP guessing: use the closest-match lines from the error (or `read_file` a narrow line range) and fix it cleanly.\n"
        "- Work one step at a time: make 1 targeted edit → verify with `run_command` if needed → move to the next change.\n"
        "- Keep each `write_file` / `edit_file` call concise (under ~100 lines); for larger new files, write part 1 and use `write_file(..., append=true)`.\n"
        "- Use `grep_search`, `find_files`, and `list_dir` to locate code instead of guessing paths.\n"
        "- Use `memory_write` to save important project conventions across sessions.\n"
        "- Be concise, accurate, and report only file paths, symbols, and outputs you actually observed."
        f"{mem_block}"
    )


class LocalAgent:
    """Stateful conversational coding & file agent."""

    def __init__(
        self,
        workspace: Path,
        config: Config,
        model_manager: ModelManager,
        console: Console,
        confirm_fn: Callable[[str, str], bool] | None = None,
        on_token_cb: Callable[[str], None] | None = None,
        on_reasoning_cb: Callable[[str], None] | None = None,
        on_tool_cb: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result_cb: Callable[[str, dict[str, Any], str], None] | None = None,
        on_status_cb: Callable[[str], None] | None = None,
        on_terminal_cb: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.config = config
        self.model_manager = model_manager
        self.console = console
        self.on_token_cb = on_token_cb
        self.on_reasoning_cb = on_reasoning_cb
        self.on_tool_cb = on_tool_cb
        self.on_tool_result_cb = on_tool_result_cb
        self.on_status_cb = on_status_cb
        self.cancel_event = threading.Event()
        self._interrupt_event = threading.Event()
        self._steer_lock = threading.Lock()
        self._steer_queue: list[str] = []
        self._interrupt_queue: list[str] = []
        self.memory = PersistentMemory(self.workspace)
        self.project_brief = get_or_refresh_project_brief(self.workspace)
        self.context = ContextManager(config)
        self.tools = ToolExecutor(
            workspace=self.workspace,
            config=config,
            memory=self.memory,
            confirm_fn=confirm_fn or self._confirm_action,
            cancel_event=self.cancel_event,
            terminal_cb=on_terminal_cb,
        )
        self.messages: list[dict[str, Any]] = []
        self.reset_conversation()

    def request_stop(self) -> None:
        self._interrupt_event.clear()
        self.cancel_event.set()

    def inject_user_note(self, note: str) -> None:
        n = note.strip()
        if n:
            with self._steer_lock:
                self._steer_queue.append(n)

    def interrupt_with_note(self, note: str) -> None:
        n = note.strip() or (
            "You are looping. STOP repeating the previous approach, reassess what failed, "
            "and take a different surgical step."
        )
        with self._steer_lock:
            self._interrupt_queue.append(n)
            self._interrupt_event.set()
        self.cancel_event.set()

    def _drain_steer_notes(self) -> list[str]:
        with self._steer_lock:
            notes = list(self._steer_queue)
            self._steer_queue.clear()
        return notes

    def _drain_interrupt_notes(self) -> list[str]:
        with self._steer_lock:
            notes = list(self._interrupt_queue)
            self._interrupt_queue.clear()
            self._interrupt_event.clear()
        self.cancel_event.clear()
        return notes

    def reset_conversation(self) -> None:
        self.messages = [
            {
                "role": "system",
                "content": build_system_prompt(self.workspace, self.memory, self.project_brief),
            }
        ]

    def refresh_system_prompt(self) -> None:
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = build_system_prompt(
                self.workspace, self.memory, self.project_brief
            )

    def refresh_project_brief(self, force: bool = True) -> str:
        self.project_brief = get_or_refresh_project_brief(self.workspace, force=force)
        self.refresh_system_prompt()
        return self.project_brief

    def _confirm_action(self, title: str, preview: str) -> bool:
        self.console.print()
        if preview.startswith("---") or preview.startswith("+++"):
            renderable = Syntax(preview, "diff", theme="monokai", word_wrap=True)
        else:
            renderable = preview
        self.console.print(Panel(renderable, title=f"[yellow]{title}[/yellow]", border_style="yellow"))
        while True:
            ans = self.console.input("[bold yellow]Allow? [y]es / [n]o / [a]lways: [/bold yellow]").strip().lower()
            if ans in ("y", "yes", ""):
                return True
            if ans in ("n", "no"):
                return False
            if ans in ("a", "always"):
                self.config.auto_approve = True
                self.console.print("[dim]Auto-approve enabled for this session (/auto to toggle).[/dim]")
                return True

    def run_turn(self, user_input: str | list[dict[str, Any]]) -> str:
        self.cancel_event.clear()
        self._drain_interrupt_notes()
        self._drain_steer_notes()
        self.refresh_system_prompt()
        self.messages.append({"role": "user", "content": user_input})

        final_text = ""
        tool_parse_retries = 0
        ctx_retries = 0
        empty_retries = 0
        fail_nudges = 0
        last_step_failed = False
        ran_tool_this_turn = False
        last_tool_sig = ""
        repeat_count = 0
        recent_sigs: list[str] = []
        cycle_hits = 0
        fail_streaks: dict[str, int] = {}
        def _handle_interrupt() -> None:
            nonlocal last_tool_sig, repeat_count, cycle_hits, last_step_failed, empty_retries, fail_nudges
            notes = self._drain_interrupt_notes()
            for inote in notes:
                self.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[URGENT USER INTERRUPT — STOP your previous approach immediately "
                            f"and follow this instruction:]\n{inote}"
                        ),
                    }
                )
            last_tool_sig = ""
            repeat_count = 0
            recent_sigs.clear()
            cycle_hits = 0
            fail_streaks.clear()
            last_step_failed = False
            empty_retries = 0
            fail_nudges = 0
            if self.on_status_cb:
                self.on_status_cb("Interrupted — following your new instruction...")
            self.console.print("\n[yellow]Interrupted — switching to your new instruction...[/yellow]")

        for step in range(self.config.max_agent_steps):
            if self.cancel_event.is_set():
                if self._interrupt_event.is_set():
                    _handle_interrupt()
                else:
                    return final_text or "Stopped by user."
            for note in self._drain_steer_notes():
                self.messages.append({"role": "user", "content": f"[User update]: {note}"})
            comp = self.context.maybe_compact(
                self.messages, self.model_manager, force=False, tools=TOOL_SCHEMAS
            )
            if comp.compacted:
                self.console.print(
                    f"[dim]Compacted {comp.summarized_messages} older items "
                    f"({comp.before_tokens} -> {comp.after_tokens} est. tokens)[/dim]"
                )

            self.console.print()
            self.console.print("[dim]Generating response...[/dim]", end="\r")
            if self.on_status_cb:
                self.on_status_cb("Waiting for model (prompt processing)...")
            streamed_any = False
            started_reasoning = False

            def on_reasoning(rtok: str) -> None:
                nonlocal started_reasoning
                if not started_reasoning:
                    started_reasoning = True
                    self.console.print("[dim]thinking: ", end="")
                    if self.on_status_cb:
                        self.on_status_cb("Thinking...")
                self.console.print(rtok, end="", style="dim", markup=False, highlight=False)
                if self.on_reasoning_cb:
                    self.on_reasoning_cb(rtok)

            def on_tok(tok: str) -> None:
                nonlocal streamed_any
                if not streamed_any:
                    streamed_any = True
                    if started_reasoning:
                        self.console.print()
                    self.console.print("[bold cyan]FreeCode>[/bold cyan] ", end="")
                    if self.on_status_cb:
                        self.on_status_cb("Streaming response...")
                self.console.print(tok, end="", markup=False, highlight=False)
                if self.on_token_cb:
                    self.on_token_cb(tok)

            try:
                resp = self.model_manager.chat_completion(
                    self.messages,
                    tools=TOOL_SCHEMAS,
                    on_token=on_tok,
                    on_reasoning=on_reasoning,
                    cancel_event=self.cancel_event,
                )
            except GenerationCancelled:
                if self._interrupt_event.is_set():
                    _handle_interrupt()
                    continue
                return final_text or "Stopped by user."
            except RuntimeError as e:
                err_str = str(e)
                if "exceed_context_size_error" in err_str and ctx_retries < 2:
                    ctx_retries += 1
                    ratio = 0.70 if ctx_retries == 1 else 0.48
                    if self.on_status_cb:
                        self.on_status_cb(f"Context limit reached; shrinking history & retrying ({ctx_retries}/2)...")
                    self.console.print(
                        f"\n[yellow]Context limit reached; shrinking history and retrying ({ctx_retries}/2)...[/yellow]"
                    )
                    self.context.emergency_shrink(
                        self.messages, tools=TOOL_SCHEMAS, target_ratio=ratio
                    )
                    continue
                elif "Failed to parse tool call arguments as JSON" in err_str and tool_parse_retries < 4:
                    tool_parse_retries += 1
                    if self.on_status_cb:
                        self.on_status_cb(f"Tool-call JSON truncated; retrying smaller ({tool_parse_retries}/4)...")
                    self.console.print(
                        "\n[yellow]Model tool-call JSON was truncated or malformed; retrying with smaller chunks...[/yellow]"
                    )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "CRITICAL: Your previous `write_file` tool call was truncated mid-JSON and crashed the server. "
                                "Do NOT write the whole file in one call! Write ONLY the first ~80 lines with `write_file`, "
                                "then use `write_file` with `append=true` (or `edit_file`) to add the rest in small chunks."
                            ),
                        }
                    )
                    continue
                else:
                    raise
            if streamed_any or started_reasoning:
                self.console.print()
            if not streamed_any and resp.content:
                self.console.print("[bold cyan]FreeCode>[/bold cyan] ", end="")
                self.console.print(resp.content, markup=False)

            if resp.prompt_tokens:
                self.context.last_reported_prompt_tokens = resp.prompt_tokens

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            self.messages.append(assistant_msg)
            final_text = resp.content

            if not resp.tool_calls:
                content_stripped = (resp.content or "").strip()
                if (
                    ran_tool_this_turn
                    and not content_stripped
                    and empty_retries < 2
                    and not self.cancel_event.is_set()
                ):
                    empty_retries += 1
                    if self.on_status_cb:
                        self.on_status_cb(
                            f"Model returned empty after tool call; nudging to continue ({empty_retries}/2)..."
                        )
                    self.console.print(
                        f"[yellow]Model returned empty after tool call; nudging to continue ({empty_retries}/2)...[/yellow]"
                    )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Continue from the previous tool result — either call the next tool "
                                "to complete the task, or summarize what you found."
                            ),
                        }
                    )
                    continue
                if (
                    last_step_failed
                    and fail_nudges < 1
                    and not self.cancel_event.is_set()
                    and len(content_stripped) < 350
                    and "?" not in content_stripped
                ):
                    fail_nudges += 1
                    if self.on_status_cb:
                        self.on_status_cb("Tool call failed; nudging model to recover (1/1)...")
                    self.console.print(
                        "[yellow]Tool call failed and model stopped; nudging it to retry...[/yellow]"
                    )
                    self.messages.append(
                        {
                            "role": "user",
                            "content": (
                                "The previous tool call failed. Do not stop here — inspect the error "
                                "and try a different approach or corrected arguments to keep making progress."
                            ),
                        }
                    )
                    continue
                break

            empty_retries = 0
            ran_tool_this_turn = True
            last_step_failed = False
            for tc in resp.tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                parse_err: str | None = None
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError as e:
                    args = {}
                    parse_err = str(e)
                else:
                    if not isinstance(args, dict):
                        parse_err = f"expected JSON object, got {type(args).__name__}"
                        args = {}

                if parse_err is not None:
                    self.console.print(f"[yellow]  -> tool: {name} (invalid JSON args: {parse_err})[/yellow]")
                    if self.on_status_cb:
                        self.on_status_cb(f"Invalid JSON args for {name}; asking model to retry...")
                    if self.on_tool_cb:
                        self.on_tool_cb(name, {"_invalid_json": str(raw_args)[:200]})
                    result = (
                        f"Error: invalid JSON arguments for `{name}` ({parse_err}). "
                        "Reissue the tool call with valid JSON matching the schema. "
                        "For large `write_file` contents, write ~80 lines first then use `append=true`."
                    )
                    last_step_failed = True
                    if self.on_tool_result_cb:
                        self.on_tool_result_cb(name, args, result)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_0"),
                            "name": name,
                            "content": result,
                        }
                    )
                    continue

                self.console.print(f"[dim]  -> tool: {name}({json.dumps(args)[:120]})[/dim]")
                if self.on_status_cb:
                    detail = args.get("command") or args.get("path") or args.get("pattern") or ""
                    detail_str = f": {str(detail)[:80]}" if detail else ""
                    self.on_status_cb(f"Running {name}{detail_str}...")
                if self.on_tool_cb:
                    self.on_tool_cb(name, args)

                sig = f"{name}:{json.dumps(args, sort_keys=True)}"
                recent_sigs.append(sig)
                if len(recent_sigs) > 12:
                    del recent_sigs[:-12]

                if sig == last_tool_sig:
                    repeat_count += 1
                else:
                    last_tool_sig = sig
                    repeat_count = 1

                is_cycle = False
                for period in (2, 3):
                    if len(recent_sigs) >= period * 2:
                        if recent_sigs[-period:] == recent_sigs[-period * 2 : -period]:
                            is_cycle = True
                            break
                if is_cycle:
                    cycle_hits += 1
                else:
                    cycle_hits = 0

                if repeat_count >= 4:
                    return (
                        f"Stopped: model repeated `{name}({json.dumps(args)[:120]})` {repeat_count} times in a row. "
                        "Try giving it a hint or switching to a more capable model."
                    )
                if cycle_hits >= 3:
                    return (
                        f"Stopped: model got stuck in a repeating tool-call loop ending with `{name}({json.dumps(args)[:120]})`. "
                        "Try giving it a hint, increasing `ctx_size` / `max_tool_output_chars`, or switching to a larger quant."
                    )
                if repeat_count >= 3 or cycle_hits >= 2:
                    result = (
                        f"Loop guard: you are repeating `{name}` with the same arguments in a loop. "
                        "Do NOT repeat this call — try a different approach or stop and summarize what you found."
                    )
                else:
                    result = self.tools.execute(name, args)
                if _looks_like_tool_failure(result):
                    last_step_failed = True
                    target = str(args.get("path") or args.get("command") or "")[:120]
                    streak_key = f"{name}:{target}"
                    streak = fail_streaks.get(streak_key, 0) + 1
                    fail_streaks[streak_key] = streak
                    if streak >= 4:
                        return (
                            f"Stopped: `{name}` failed {streak} times on `{target}` without progress. "
                            "Last error:\n" + result[:400]
                        )
                    if streak >= 2:
                        result += (
                            f"\n\n[Loop guard: `{name}` has failed {streak} times on `{target}`. "
                            "Do NOT guess the same approach again — `read_file` the exact target lines first, "
                            "or change strategy.]"
                        )
                else:
                    target = str(args.get("path") or args.get("command") or "")[:120]
                    fail_streaks.pop(f"{name}:{target}", None)
                if self.on_tool_result_cb:
                    self.on_tool_result_cb(name, args, result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", "call_0"),
                        "name": name,
                        "content": result,
                    }
                )
        else:
            msg = (
                f"Stopped: reached max agent steps ({self.config.max_agent_steps}) before finishing. "
                "Type `continue` to keep going, or raise `max_agent_steps` in your config."
            )
            self.console.print(f"[yellow]{msg}[/yellow]")
            return f"{final_text}\n\n{msg}".strip() if final_text else msg

        return final_text
