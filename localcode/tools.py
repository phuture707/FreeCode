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

    def _find_closest_block(self, lines: list[str], needle_lines: list[str]) -> tuple[int, int, float]:
        """Return (1-based start, 1-based end, similarity) of the closest line window in lines."""
        n = len(needle_lines)
        if not lines or n == 0:
            return (1, 0, 0.0)
        needle_norm = "\n".join(l.strip() for l in needle_lines)
        if not needle_norm.strip():
            return (1, 0, 0.0)
        win = min(n, len(lines))
        best_ratio = 0.0
        best_start = 0
        for i in range(0, len(lines) - win + 1):
            cand_norm = "\n".join(l.strip() for l in lines[i : i + win])
            r = difflib.SequenceMatcher(None, needle_norm, cand_norm).ratio()
            if r > best_ratio:
                best_ratio = r
                best_start = i
        return (best_start + 1, best_start + win, best_ratio)

    def _strip_line_number_prefixes(self, text: str) -> str | None:
        raw_lines = text.splitlines()
        non_empty = [l for l in raw_lines if l.strip()]
        if not non_empty:
            return None
        pat = re.compile(r"^\s*\d+:\s?")
        if not all(pat.match(l) for l in non_empty):
            return None
        return "\n".join(pat.sub("", l, count=1) for l in raw_lines)

    def _match_and_replace(self, current: str, old_text: str, new_text: str) -> tuple[str | None, str]:
        """Try exact, line-ending/trailing-ws normalized, and indent-flexible replacement.
        Returns (updated_text_or_None, note_or_error).
        """
        # Tier 1: exact match
        count = current.count(old_text)
        if count == 1:
            return current.replace(old_text, new_text, 1), ""
        if count > 1:
            return None, f"old_text matched {count} times. Provide more surrounding lines so it is unique."

        # Detect dominant line ending
        eol = "\r\n" if "\r\n" in current else "\n"
        cur_lf = current.replace("\r\n", "\n")
        old_lf = old_text.replace("\r\n", "\n")
        new_lf = new_text.replace("\r\n", "\n")

        # Tier 2: LF-normalized exact match
        if old_lf != old_text:
            c2 = cur_lf.count(old_lf)
            if c2 == 1:
                return cur_lf.replace(old_lf, new_lf, 1).replace("\n", eol), " (normalized line endings)"
            if c2 > 1:
                return None, f"old_text matched {c2} times. Provide more surrounding lines so it is unique."

        # Tier 3: trailing-whitespace-insensitive line-block match
        cur_lines = cur_lf.splitlines()
        old_lines = old_lf.splitlines()
        new_lines = new_lf.splitlines()
        if old_lines:
            old_r = [l.rstrip() for l in old_lines]
            hits: list[int] = []
            for i in range(0, len(cur_lines) - len(old_r) + 1):
                if [l.rstrip() for l in cur_lines[i : i + len(old_r)]] == old_r:
                    hits.append(i)
            if len(hits) == 1:
                i = hits[0]
                out_lines = cur_lines[:i] + new_lines + cur_lines[i + len(old_r) :]
                trailing_nl = "\n" if cur_lf.endswith("\n") else ""
                return ("\n".join(out_lines) + trailing_nl).replace("\n", eol), " (normalized trailing whitespace)"
            if len(hits) > 1:
                return None, f"old_text matched {len(hits)} times (ignoring trailing spaces). Add surrounding lines."

        # Tier 4: indent-flexible line-block match (preserves file's base indentation)
        if old_lines:
            def strip_common_indent(ls: list[str]) -> tuple[list[str], int]:
                indents = [len(l) - len(l.lstrip(" \t")) for l in ls if l.strip()]
                min_ind = min(indents) if indents else 0
                return [l[min_ind:].rstrip() if len(l) >= min_ind else l.rstrip() for l in ls], min_ind

            old_ded, old_ind = strip_common_indent(old_lines)
            non_empty_old = [l for l in old_ded if l]
            if len(non_empty_old) >= 2 or (len(old_ded) == 1 and len(old_ded[0]) >= 12):
                ihits: list[tuple[int, str]] = []
                for i in range(0, len(cur_lines) - len(old_ded) + 1):
                    win = cur_lines[i : i + len(old_ded)]
                    win_ded, win_ind = strip_common_indent(win)
                    if win_ded == old_ded:
                        # Capture actual leading whitespace prefix from first non-empty line in window
                        prefix = ""
                        for wl in win:
                            if wl.strip():
                                prefix = wl[:win_ind]
                                break
                        ihits.append((i, prefix))
                if len(ihits) == 1:
                    i, base_prefix = ihits[0]
                    new_ded, _ = strip_common_indent(new_lines)
                    reindented = [(base_prefix + l if l.strip() else "") for l in new_ded]
                    out_lines = cur_lines[:i] + reindented + cur_lines[i + len(old_ded) :]
                    trailing_nl = "\n" if cur_lf.endswith("\n") else ""
                    return ("\n".join(out_lines) + trailing_nl).replace("\n", eol), " (matched with adjusted indentation)"
                if len(ihits) > 1:
                    return None, f"old_text matched {len(ihits)} times (ignoring indentation). Add surrounding lines."

        return None, ""

    def _tool_edit_file(self, args: dict[str, Any]) -> str:
        p = self.resolve_path(args["path"])
        if not p.is_file():
            return f"Error: file not found: {p}"
        old_text = args["old_text"]
        new_text = args["new_text"]
        current = p.read_text(encoding="utf-8", errors="replace")

        updated, note = self._match_and_replace(current, old_text, new_text)

        # Retry if the model accidentally copied `42: ` line-number prefixes from read_file
        if updated is None and not note:
            stripped_old = self._strip_line_number_prefixes(old_text)
            if stripped_old is not None:
                stripped_new = self._strip_line_number_prefixes(new_text)
                cand_new = stripped_new if stripped_new is not None else new_text
                updated, note2 = self._match_and_replace(current, stripped_old, cand_new)
                if updated is not None:
                    note = " (stripped line-number prefixes)" + note2

        if updated is None:
            if note:
                return f"Error: {note} File: {p}"
            cur_lines = current.splitlines()
            old_lines = old_text.splitlines()
            s, e, ratio = self._find_closest_block(cur_lines, old_lines)
            if e >= s and ratio >= 0.45:
                pad_s = max(1, s - 2)
                pad_e = min(len(cur_lines), e + 2)
                snippet = "\n".join(f"{ln}: {cur_lines[ln - 1]}" for ln in range(pad_s, pad_e + 1))
                return (
                    f"Error: old_text not found in {p}. "
                    f"Closest match is lines {s}-{e} ({int(ratio * 100)}% similar). "
                    f"Copy the exact text below (WITHOUT the `N: ` line numbers) and retry `edit_file`:\n{snippet}"
                )
            return (
                f"Error: old_text not found in {p}. "
                f"Use `read_file` (with `start_line`/`end_line`) to inspect the exact text before calling `edit_file`."
            )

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
        return f"Edited {p} successfully{note}."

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
