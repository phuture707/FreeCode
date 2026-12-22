"""Lightweight auto-generated project brief & repo map for local models."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .tools import IGNORE_DIRS

_BRIEF_CACHE_NAME = "project_brief.md"
_EXTRA_IGNORE = {".localcode", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".idea", ".vscode"}
_CODE_EXTS = {
    ".py",
    ".rs",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".gd",
    ".cs",
    ".go",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
}
_INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md", ".localcode/brief.md")

_PY_SYM_RE = re.compile(r"^(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
_RS_SYM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait|mod)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_JS_SYM_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_GD_SYM_RE = re.compile(r"^(?:class_name|func)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
_GO_SYM_RE = re.compile(r"^(?:func|type)\s+(?:\([^)]+\)\s+)?([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
_CS_SYM_RE = re.compile(r"^\s*(?:public|private|protected|internal)\s+(?:static\s+)?(?:partial\s+)?(class|struct|interface|enum)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)


def _iter_workspace_files(workspace: Path, max_files: int = 250) -> tuple[list[Path], str]:
    skip = IGNORE_DIRS | _EXTRA_IGNORE
    files: list[Path] = []
    max_mtime_ns = 0
    for dirpath, dirnames, filenames in os.walk(workspace):
        dirnames[:] = sorted(d for d in dirnames if d not in skip and not d.startswith(".git"))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime_ns > max_mtime_ns:
                max_mtime_ns = st.st_mtime_ns
            files.append(p)
            if len(files) >= max_files:
                return files, f"{len(files)}+:{max_mtime_ns}"
    return files, f"{len(files)}:{max_mtime_ns}"


def _extract_symbols(path: Path, max_symbols: int = 8) -> list[str]:
    ext = path.suffix.lower()
    if ext not in _CODE_EXTS:
        return []
    try:
        if path.stat().st_size > 256 * 1024:
            return []
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []

    found: list[str] = []
    if ext == ".py":
        for m in _PY_SYM_RE.finditer(text):
            found.append(f"{m.group(1)} {m.group(2)}")
    elif ext == ".rs":
        for m in _RS_SYM_RE.finditer(text):
            found.append(f"{m.group(1)} {m.group(2)}")
    elif ext in {".js", ".jsx", ".ts", ".tsx"}:
        for m in _JS_SYM_RE.finditer(text):
            found.append(f"{m.group(1)} {m.group(2)}")
    elif ext == ".gd":
        for m in _GD_SYM_RE.finditer(text):
            found.append(m.group(1))
    elif ext == ".go":
        for m in _GO_SYM_RE.finditer(text):
            found.append(m.group(1))
    elif ext == ".cs":
        for m in _CS_SYM_RE.finditer(text):
            found.append(f"{m.group(1)} {m.group(2)}")

    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for s in found:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
        if len(uniq) >= max_symbols:
            break
    return uniq


def _detect_stack(workspace: Path) -> list[str]:
    notes: list[str] = []

    cargo = workspace / "Cargo.toml"
    if cargo.is_file():
        try:
            txt = cargo.read_text(encoding="utf-8", errors="ignore")
            name_m = re.search(r'^\s*name\s*=\s*"([^"]+)"', txt, re.MULTILINE)
            deps_sec = re.search(r"\[dependencies\](.*?)(?:\n\[|\Z)", txt, re.DOTALL)
            deps: list[str] = []
            if deps_sec:
                for line in deps_sec.group(1).splitlines():
                    dm = re.match(r'\s*([A-Za-z0-9_-]+)\s*=\s*(?:"([^"]+)"|\{[^}]*version\s*=\s*"([^"]+)")', line)
                    if dm:
                        ver = dm.group(2) or dm.group(3) or ""
                        deps.append(f"{dm.group(1)} {ver}".strip())
                    if len(deps) >= 6:
                        break
            label = f"Rust/Cargo ({name_m.group(1)})" if name_m else "Rust/Cargo"
            if deps:
                label += f" — deps: {', '.join(deps)}"
            notes.append(label)
        except OSError:
            notes.append("Rust/Cargo")

    pyproj = workspace / "pyproject.toml"
    if pyproj.is_file():
        try:
            txt = pyproj.read_text(encoding="utf-8", errors="ignore")
            name_m = re.search(r'^\s*name\s*=\s*"([^"]+)"', txt, re.MULTILINE)
            notes.append(f"Python ({name_m.group(1)})" if name_m else "Python/pyproject")
        except OSError:
            notes.append("Python/pyproject")

    pkg = workspace / "package.json"
    if pkg.is_file():
        try:
            data = json.loads(pkg.read_text(encoding="utf-8", errors="ignore"))
            name = data.get("name", "")
            deps = list((data.get("dependencies") or {}).keys())[:6]
            label = f"Node/JS ({name})" if name else "Node/JS"
            if deps:
                label += f" — deps: {', '.join(deps)}"
            notes.append(label)
        except Exception:
            notes.append("Node/JS")

    if (workspace / "project.godot").is_file():
        notes.append("Godot project")
    if (workspace / "go.mod").is_file():
        notes.append("Go module")
    if any(workspace.glob("*.sln")) or any(workspace.glob("*.csproj")):
        notes.append(".NET / C# project")
    if (workspace / "CMakeLists.txt").is_file():
        notes.append("CMake / C++ project")

    return notes


def _load_instruction_excerpt(workspace: Path) -> str:
    for rel in _INSTRUCTION_FILES:
        p = workspace / rel
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore").strip()
                if txt:
                    excerpt = txt[:600]
                    if len(txt) > 600:
                        excerpt += "\n..."
                    return f"From `{rel}`:\n{excerpt}"
            except OSError:
                continue

    readme = workspace / "README.md"
    if readme.is_file():
        try:
            txt = readme.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                excerpt = txt[:400]
                if len(txt) > 400:
                    excerpt += "\n..."
                return f"From `README.md`:\n{excerpt}"
        except OSError:
            pass
    return ""


def _cache_path(workspace: Path) -> Path:
    return workspace / ".localcode" / _BRIEF_CACHE_NAME


def get_or_refresh_project_brief(workspace: Path, force: bool = False, max_chars: int = 3500) -> str:
    """Return a compact project brief (cached in .localcode/project_brief.md, auto-refreshed on change)."""
    ws = workspace.resolve()
    if not ws.is_dir():
        return ""

    files, fp = _iter_workspace_files(ws)
    cache_file = _cache_path(ws)

    if not force and cache_file.is_file():
        try:
            cached = cache_file.read_text(encoding="utf-8", errors="ignore")
            first_line, _, body = cached.partition("\n")
            if first_line.strip() == f"<!-- fp:{fp} -->" and body.strip():
                return body.strip()[:max_chars]
        except OSError:
            pass

    lines: list[str] = [f"Project: {ws.name} ({len(files)} files indexed)"]
    stack = _detect_stack(ws)
    if stack:
        lines.append("Stack: " + "; ".join(stack))

    instr = _load_instruction_excerpt(ws)
    if instr:
        lines.append("")
        lines.append(instr)

    lines.append("")
    lines.append("File Map (key symbols):")
    total_len = sum(len(x) + 1 for x in lines)
    omitted = 0
    for p in files:
        try:
            rel = p.relative_to(ws).as_posix()
        except ValueError:
            continue
        syms = _extract_symbols(p)
        entry = f"- {rel}" + (f": {', '.join(syms)}" if syms else "")
        if total_len + len(entry) + 1 > max_chars:
            omitted += 1
            continue
        lines.append(entry)
        total_len += len(entry) + 1

    if omitted > 0:
        lines.append(f"- ... ({omitted} more files omitted)")

    body = "\n".join(lines).strip()
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(f"<!-- fp:{fp} -->\n{body}\n", encoding="utf-8")
    except OSError:
        pass
    return body


def brief_summary_line(brief: str) -> str:
    """Return a concise 1-line summary suitable for chat status logging."""
    if not brief:
        return "Project brief unavailable."
    first = brief.splitlines()[0].strip()
    stack_line = next((ln.strip() for ln in brief.splitlines() if ln.startswith("Stack:")), "")
    return f"{first} | {stack_line}" if stack_line else first
