"""Local file, search, shell, and persistent memory tools for the agent."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .memory import PersistentMemory, truncate_tool_output


IGNORE_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "target",
    ".next",
    ".cache",
}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a local text file with line numbers. Use start_line and end_line for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute file path."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line inclusive (default 500)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file, overwrite an existing file, or append to it (set append=true for large files in chunks).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute file path."},
                    "content": {"type": "string", "description": "File content to write (keep under ~120 lines per call)."},
                    "append": {"type": "boolean", "description": "If true, append content to the end of the file instead of overwriting."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit an existing file by replacing an exact unique text block with new text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute file path."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace (must match uniquely)."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default '.')."},
                    "max_depth": {"type": "integer", "description": "Maximum depth to traverse (default 2)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": "Find files matching a glob pattern (e.g. '*.py', '**/*.ts').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Filename or glob pattern."},
                    "path": {"type": "string", "description": "Root directory to search (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a text or regex pattern inside local files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or substring to search for."},
                    "path": {"type": "string", "description": "File or directory to search (default '.')."},
                    "case_sensitive": {"type": "boolean", "description": "Case-sensitive match (default false)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the local workspace (e.g., tests, git, cargo, python).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "cwd": {"type": "string", "description": "Working directory (default workspace root)."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_read",
            "description": "Read persistent cross-session memory (project and/or global notes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["all", "project", "global"],
                        "description": "Which memory store to read (default 'all').",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": "Save a concise persistent note (user preference, project convention, or key fact) across sessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "Concise note to remember."},
                    "scope": {
                        "type": "string",
                        "enum": ["project", "global"],
                        "description": "Save to project memory or global user memory (default 'project').",
                    },
                },
                "required": ["note"],
            },
        },
    },
]


class ToolExecutor:
    """Executes local file, search, shell, and memory tools with optional user confirmation."""

    def __init__(
        self,
        workspace: Path,
        config: Config,
        memory: PersistentMemory,
        confirm_fn: Callable[[str, str], bool] | None = None,
        cancel_event: threading.Event | None = None,
        terminal_cb: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.config = config
        self.memory = memory
        self.confirm_fn = confirm_fn
        self.cancel_event = cancel_event
        self.terminal_cb = terminal_cb

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = self.workspace / p
        return p.resolve()

    def _confirm(self, action_title: str, preview: str) -> bool:
        if self.config.auto_approve or self.confirm_fn is None:
            return True
        return self.confirm_fn(action_title, preview)

    def execute(self, name: str, args: dict[str, Any]) -> str:
        try:
            handler = getattr(self, f"_tool_{name}", None)
            if handler is None:
                return f"Error: unknown tool '{name}'."
            result = handler(args)
            return truncate_tool_output(str(result), self.config.max_tool_output_chars)
        except Exception as e:
            return f"Error executing {name}: {e}"

    def _tool_read_file(self, args: dict[str, Any]) -> str:
        p = self.resolve_path(args["path"])
        if not p.is_file():
            return f"Error: file not found: {p}"
        start = max(1, int(args.get("start_line") or 1))
        end = max(start, int(args.get("end_line") or (start + 499)))
        raw = p.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        total = len(lines)
        slice_lines = lines[start - 1 : end]
        numbered = [f"{i}: {line}" for i, line in enumerate(slice_lines, start=start)]
        header = f"File: {p} (lines {start}-{min(end, total)} of {total})\n"
        return header + "\n".join(numbered)

    def _tool_write_file(self, args: dict[str, Any]) -> str:
        p = self.resolve_path(args["path"])
        content = args["content"]
        append = bool(args.get("append", False))
        old = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        new_full = (old + content) if append else content
        diff = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new_full.splitlines(keepends=True),
                fromfile=f"a/{p.name}",
                tofile=f"b/{p.name}",
            )
        )
        action = "Append to" if append else "Write"
        preview = diff[:3000] if diff else f"({action} {p}, {len(content)} chars)"
        if not self._confirm(f"{action} file: {p}", preview):
            return "Cancelled by user."
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(new_full, encoding="utf-8")
        return f"{'Appended' if append else 'Wrote'} {len(content)} characters to {p}."

    def _tool_edit_file(self, args: dict[str, Any]) -> str:
        p = self.resolve_path(args["path"])
        if not p.is_file():
            return f"Error: file not found: {p}"
        old_text = args["old_text"]
        new_text = args["new_text"]
        current = p.read_text(encoding="utf-8", errors="replace")
        count = current.count(old_text)
        if count == 0:
            return f"Error: old_text not found in {p}. Read the file first to match exact text."
        if count > 1:
            return f"Error: old_text matched {count} times in {p}. Provide more surrounding lines so it is unique."

        updated = current.replace(old_text, new_text, 1)
        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{p.name}",
                tofile=f"b/{p.name}",
            )
        )
        if not self._confirm(f"Edit file: {p}", diff[:3000]):
            return "Cancelled by user."
        p.write_text(updated, encoding="utf-8")
        return f"Edited {p} successfully."

    def _tool_list_dir(self, args: dict[str, Any]) -> str:
        root = self.resolve_path(args.get("path") or ".")
        if not root.is_dir():
            return f"Error: directory not found: {root}"
        max_depth = max(1, int(args.get("max_depth") or 2))
        lines: list[str] = [f"Directory: {root}"]

        def walk(curr: Path, depth: int, prefix: str) -> None:
            if depth > max_depth or len(lines) >= 500:
                return
            try:
                entries = sorted(curr.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError:
                return
            for entry in entries:
                if entry.name in IGNORE_DIRS:
                    continue
                tag = "/" if entry.is_dir() else f" ({entry.stat().st_size} B)"
                lines.append(f"{prefix}{entry.name}{tag}")
                if entry.is_dir() and depth < max_depth:
                    walk(entry, depth + 1, prefix + "  ")

        walk(root, 1, "  ")
        return "\n".join(lines)

    def _tool_find_files(self, args: dict[str, Any]) -> str:
        root = self.resolve_path(args.get("path") or ".")
        pattern = args["pattern"]
        if not root.is_dir():
            return f"Error: directory not found: {root}"
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
            for fn in filenames:
                full = Path(dirpath) / fn
                rel = str(full.relative_to(root))
                if fnmatch.fnmatch(fn, pattern) or fnmatch.fnmatch(rel, pattern):
                    matches.append(rel)
                    if len(matches) >= 200:
                        break
            if len(matches) >= 200:
                break
        return "\n".join(matches) if matches else f"No files matched '{pattern}' in {root}."

    def _tool_grep_search(self, args: dict[str, Any]) -> str:
        target = self.resolve_path(args.get("path") or ".")
        pattern = args["pattern"]
        flags = 0 if args.get("case_sensitive") else re.IGNORECASE
        try:
            regex = re.compile(pattern, flags)
        except re.error as e:
            return f"Invalid regex '{pattern}': {e}"

        results: list[str] = []
        files: list[Path] = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
                for fn in filenames:
                    files.append(Path(dirpath) / fn)
        else:
            return f"Error: path not found: {target}"

        for f in files:
            try:
                if f.stat().st_size > 1_000_000:
                    continue
                text = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    try:
                        disp = str(f.relative_to(self.workspace))
                    except ValueError:
                        disp = str(f)
                    results.append(f"{disp}:{idx}: {line[:200]}")
                    if len(results) >= 100:
                        return "\n".join(results) + "\n... (stopped at 100 matches)"
        return "\n".join(results) if results else f"No matches for '{pattern}'."

    def _kill_tree(self, proc: subprocess.Popen) -> None:
        """Kill a process and all of its children (e.g. powershell -> cargo -> rustc)."""
        try:
            import psutil

            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except Exception:
            pass
        try:
            proc.kill()
        except OSError:
            pass

    def _emit_term(self, event: str, payload: dict[str, Any]) -> None:
        if self.terminal_cb is not None:
            try:
                self.terminal_cb(event, payload)
            except Exception:
                pass

    def _tool_run_command(self, args: dict[str, Any]) -> str:
        cmd = args["command"]
        cwd = self.resolve_path(args.get("cwd") or ".")
        timeout = max(5, min(600, int(args.get("timeout") or 120)))
        if not self._confirm(f"Run command in {cwd}", cmd):
            return "Cancelled by user."

        if os.name == "nt":
            shell_cmd = ["powershell", "-NoProfile", "-Command", cmd]
        else:
            shell_cmd = ["bash", "-lc", cmd]

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        started = time.time()
        self._emit_term("start", {"cmd": cmd, "cwd": str(cwd), "timeout": timeout})
        proc = subprocess.Popen(
            shell_cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )

        out_lines: list[str] = []
        err_lines: list[str] = []

        def pump(stream: Any, sink: list[str], kind: str) -> None:
            # Always drain both pipes while the process runs; otherwise a command with
            # more than ~64 KB of output blocks on write and never finishes.
            try:
                for line in iter(stream.readline, ""):
                    sink.append(line)
                    self._emit_term(kind, {"text": line})
            except (ValueError, OSError):
                pass

        readers = [
            threading.Thread(target=pump, args=(proc.stdout, out_lines, "out"), daemon=True),
            threading.Thread(target=pump, args=(proc.stderr, err_lines, "err"), daemon=True),
        ]
        for t in readers:
            t.start()

        status = "done"
        deadline = started + timeout
        while proc.poll() is None:
            if self.cancel_event is not None and self.cancel_event.is_set():
                self._kill_tree(proc)
                status = "cancelled"
                break
            if time.time() >= deadline:
                self._kill_tree(proc)
                status = "timeout"
                break
            time.sleep(0.1)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
        for t in readers:
            t.join(timeout=2)

        elapsed = time.time() - started
        code = proc.returncode
        self._emit_term("end", {"code": code, "seconds": elapsed, "status": status})

        out = "".join(out_lines).strip()
        err = "".join(err_lines).strip()
        if status == "cancelled":
            head = "Command cancelled by user."
        elif status == "timeout":
            head = (
                f"Command timed out after {timeout}s and was killed (partial output below). "
                "Retry with a larger `timeout` (max 600) or run it in smaller steps."
            )
        else:
            head = f"Exit code: {code}"
        parts = [head]
        if out:
            parts.append(f"STDOUT:\n{out}")
        if err:
            parts.append(f"STDERR:\n{err}")
        return "\n\n".join(parts)

    def _tool_memory_read(self, args: dict[str, Any]) -> str:
        scope = args.get("scope") or "all"
        content = self.memory.read(scope)
        return content if content else f"No persistent memory stored for scope '{scope}'."

    def _tool_memory_write(self, args: dict[str, Any]) -> str:
        note = args["note"]
        scope = args.get("scope") or "project"
        path = self.memory.append(note, scope=scope)
        return f"Saved to {scope} memory ({path})."
