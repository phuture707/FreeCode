"""Desktop GUI for localcode: setup/dependencies, per-model config, model runner, and chat."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import tkinter as tk
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

import psutil
from rich.console import Console

from . import __version__
from .agent import LocalAgent
from .config import GLOBAL_DIR, MODEL_OVERRIDABLE_FIELDS, Config, canonical_model_key, get_central_models_dir
from .model_manager import CLOUD_PRESETS, ModelManager, find_gguf_files, list_ollama_models, probe_openai_models
from .repomap import brief_summary_line
from .tools import IGNORE_DIRS, TOOL_SCHEMAS
from .updater import UpdateInfo, apply_update, check_for_updates, spawn_restart

RECOMMENDED_MODELS = [
    (
        "Qwen3.8-27B (UD-IQ4_XS, 13.4 GB — Best for 16GB+ VRAM)",
        "Qwen3.8-27B-UD-IQ4_XS.gguf",
        "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ4_XS.gguf",
    ),
    (
        "Qwen3-14B (Q4_K_M, 8.4 GB — Fast for 10–12GB+ VRAM)",
        "Qwen3-14B-Q4_K_M.gguf",
        "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
    ),
    (
        "Qwen2.5-Coder-7B (Q4_K_M, 4.7 GB — Lightweight 6–8GB VRAM)",
        "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    ),
]


def _no_window_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def detect_gpu_info() -> tuple[str, str]:
    """Return (gpu_name, cuda_version) using nvidia-smi if available."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return ("No NVIDIA GPU detected", "")
    flags = _no_window_flags()
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            creationflags=flags,
        ).strip()
        full = subprocess.check_output(
            [smi], stderr=subprocess.DEVNULL, text=True, timeout=3, creationflags=flags
        )
        cuda_ver = ""
        for line in full.splitlines():
            if "CUDA" in line and "Version:" in line:
                cuda_ver = line.split("Version:")[-1].strip().split()[0]
                break
        return (out.splitlines()[0] if out else "NVIDIA GPU", cuda_ver)
    except Exception:
        return ("NVIDIA GPU (nvidia-smi error)", "")


def detect_system_specs() -> tuple[str, float, str, float]:
    """Return (gpu_name, vram_gb, cuda_version, ram_gb)."""
    ram_gb = psutil.virtual_memory().total / (1024**3)
    gpu_name, cuda_ver = detect_gpu_info()
    vram_gb = 0.0
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            mem_mib = subprocess.check_output(
                [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
                creationflags=_no_window_flags(),
            ).strip().splitlines()[0]
            vram_gb = float(mem_mib) / 1024.0
        except Exception:
            pass
    return (gpu_name, vram_gb, cuda_ver, ram_gb)


def _gguf_total_gb(path: Path) -> float:
    """Return total size in GB for a GGUF file (summing all shards if split)."""
    try:
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path.name, re.I)
        if m:
            total_parts = int(m.group(2))
            total_bytes = 0
            for idx in range(1, total_parts + 1):
                part = path.with_name(
                    re.sub(r"-(\d{5})-of-(\d{5}\.gguf)$", f"-{idx:05d}-of-\\2", path.name, flags=re.I)
                )
                if part.is_file():
                    total_bytes += part.stat().st_size
            if total_bytes > 0:
                return total_bytes / (1024**3)
        return path.stat().st_size / (1024**3)
    except OSError:
        return 0.0


def detect_vram_usage() -> tuple[float, float, int] | None:
    """Return (used_gb, total_gb, gpu_util_pct) via nvidia-smi, or None."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        line = subprocess.check_output(
            [smi, "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
            creationflags=_no_window_flags(),
        ).strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            used_gb = float(parts[0]) / 1024.0
            total_gb = float(parts[1]) / 1024.0
            util = int(float(parts[2]))
            return (used_gb, total_gb, util)
    except Exception:
        pass
    return None


def classify_gguf_fit(size_gb: float, vram_gb: float, ram_gb: float) -> str:
    """Rate how well a GGUF file size fits the user's GPU VRAM + System RAM."""
    if vram_gb >= 4.0:
        if size_gb <= vram_gb - 1.5:
            return "FAST (100% VRAM)"
        if size_gb <= vram_gb + min(4.0, ram_gb * 0.15):
            return "GOOD (Light RAM spill)"
    if size_gb <= ram_gb * 0.75:
        return "SLOW (Mostly CPU/RAM)"
    return "TOO BIG"


def fetch_hf_gguf_repos(query: str, limit: int = 20) -> list[dict[str, Any]]:
    """Query free public Hugging Face Hub API for GGUF repositories."""
    q = urllib.parse.quote(query.strip() or "gguf")
    url = f"https://huggingface.co/api/models?search={q}&filter=gguf&sort=downloads&direction=-1&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": "localcode-gui/1.0"})
    with urllib.request.urlopen(req, timeout=12) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [
        {
            "id": item.get("id", ""),
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
        }
        for item in data
        if item.get("id")
    ]


def fetch_hf_repo_ggufs(repo_id: str) -> list[dict[str, Any]]:
    """Return list of {label, size_gb, parts: [(filename, url), ...]} grouping split GGUFs together."""
    url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo_id, safe='/')}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "localcode-gui/1.0"})
    with urllib.request.urlopen(req, timeout=12) as r:
        data = json.loads(r.read().decode("utf-8"))

    groups: dict[str, dict[str, Any]] = {}
    for sib in data.get("siblings", []):
        fn = sib.get("rfilename", "")
        sz = int(sib.get("size") or 0)
        if not fn.lower().endswith(".gguf"):
            continue
        low = fn.lower()
        if "mmproj" in low or "imatrix" in low or "/bf16/" in low or low.startswith("bf16/"):
            continue
        dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(fn, safe='/')}"
        m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", fn, re.I)
        if m_split:
            group_key = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", fn, flags=re.I)
            entry = groups.setdefault(
                group_key,
                {
                    "label": f"{Path(group_key).name} ({int(m_split.group(2))}-part split)",
                    "size_gb": 0.0,
                    "parts": [],
                },
            )
            entry["size_gb"] += sz / (1024**3)
            entry["parts"].append((fn, dl_url))
        else:
            groups[fn] = {
                "label": Path(fn).name,
                "size_gb": sz / (1024**3),
                "parts": [(fn, dl_url)],
            }

    for entry in groups.values():
        entry["parts"].sort(key=lambda p: p[0])
    return sorted(groups.values(), key=lambda x: x["size_gb"])


def find_llama_server_path() -> str | None:
    cuda_bin = GLOBAL_DIR / "llama-cuda" / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if cuda_bin.is_file():
        return str(cuda_bin)
    return shutil.which("llama-server")


class LocalCodeGUI:
    def __init__(self, root: tk.Tk, workspace: Path) -> None:
        self.root = root
        self.workspace = workspace.resolve()
        self.config = Config.load(self.workspace)
        self.model_manager = ModelManager(self.config, self.workspace)
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.console = Console(quiet=True)
        self._busy = False
        self._loading_model = False
        self._busy_started_at = 0.0
        self._activity_text = "Idle"
        self._stream_started = False
        self._think_started = False
        self._prompt_history: list[str] = []
        self._history_idx: int = -1
        self._attachments: list[Path] = []
        self._last_reply: str = ""
        self.agent = self._make_agent()
        self._setting_vars: dict[str, tk.StringVar] = {}
        self._setting_sources: dict[str, tk.Label] = {}
        self._model_choices: list[tuple[str, str]] = []  # (display, key_or_path)

        self.root.title(f"FreeCode v{__version__} — Local AI Coding Assistant")
        self.root.geometry("1080x740")
        self.root.minsize(880, 600)

        self._apply_theme()
        self._build_ui()
        self.root.after(100, self._poll_queue)
        self.root.after(50, self._refresh_env_and_models_async)
        self.root.after(150, self._refresh_ws_files_async)
        self.root.after(1500, self._poll_vram_async)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_theme(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        bg = "#14171d"
        fg = "#e6edf3"
        panel = "#1c2128"
        accent = "#2f81f7"
        self.root.configure(bg=bg)
        style.configure(".", background=bg, foreground=fg, fieldbackground=panel)
        style.configure("TFrame", background=bg)
        style.configure("TLabelframe", background=bg, foreground=fg)
        style.configure("TLabelframe.Label", background=bg, foreground="#58a6ff", font=("Segoe UI", 10, "bold"))
        style.configure("TLabel", background=bg, foreground=fg, font=("Segoe UI", 9))
        style.configure("TButton", background="#282e37", foreground=fg, padding=(10, 5))
        style.map("TButton", background=[("active", "#363e4a")])
        style.configure("Accent.TButton", background=accent, foreground="#ffffff", font=("Segoe UI", 9, "bold"))
        style.map("Accent.TButton", background=[("active", "#4590ff")])
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure("TNotebook.Tab", background=panel, foreground=fg, padding=(14, 7))
        style.map("TNotebook.Tab", background=[("selected", "#282e37")], foreground=[("selected", "#ffffff")])
        style.configure("TEntry", fieldbackground=panel, foreground=fg, insertcolor=fg)
        style.configure("TCombobox", fieldbackground=panel, foreground=fg)
        style.configure("TCheckbutton", background=bg, foreground=fg)

    def _build_ui(self) -> None:
        # Top status bar
        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Model: not loaded")
        ttk.Label(top, textvariable=self.status_var, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        self.update_btn = ttk.Button(top, text="Check for Updates", command=self._check_updates_async)
        self.update_btn.pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(top, text="Unload / Free VRAM", command=self._unload_model).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(top, text="Load Active Model", style="Accent.TButton", command=self._load_active_model).pack(
            side=tk.RIGHT, padx=(6, 0)
        )

        vram_bar = ttk.Frame(self.root, padding=(10, 0, 10, 4))
        vram_bar.pack(fill=tk.X)
        self.vram_var = tk.StringVar(value="VRAM: checking...")
        self.vram_label = tk.Label(
            vram_bar,
            textvariable=self.vram_var,
            bg="#14171d",
            fg="#8b949e",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.vram_label.pack(fill=tk.X)

        # Notebook tabs
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.tab_chat = ttk.Frame(self.nb, padding=10)
        self.tab_models = ttk.Frame(self.nb, padding=10)
        self.tab_browser = ttk.Frame(self.nb, padding=10)
        self.tab_cloud = ttk.Frame(self.nb, padding=10)
        self.tab_setup = ttk.Frame(self.nb, padding=10)

        self.nb.add(self.tab_chat, text="Chat & Workspace")
        self.nb.add(self.tab_models, text="Models & Per-Model Config")
        self.nb.add(self.tab_browser, text="Online Model Browser")
        self.nb.add(self.tab_cloud, text="Cloud API")
        self.nb.add(self.tab_setup, text="Setup & Dependencies")

        self._build_chat_tab()
        self._build_models_tab()
        self._build_browser_tab()
        self._build_cloud_tab()
        self._build_setup_tab()

    def _build_chat_tab(self) -> None:
        ws_bar = ttk.Frame(self.tab_chat)
        ws_bar.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(ws_bar, text="Workspace:").pack(side=tk.LEFT)
        self.ws_var = tk.StringVar(value=str(self.workspace))
        ws_values = list(dict.fromkeys([str(self.workspace), *self.config.recent_workspaces]))
        self.ws_combo = ttk.Combobox(ws_bar, textvariable=self.ws_var, values=ws_values, state="readonly")
        self.ws_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.ws_combo.bind("<<ComboboxSelected>>", lambda _e: self._switch_workspace(Path(self.ws_var.get())))
        ttk.Button(ws_bar, text="Browse...", command=self._choose_workspace).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ws_bar, text="New...", command=self._new_workspace_dialog).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ws_bar, text="Brief", command=self._open_brief_dialog).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ws_bar, text="Memory", command=self._open_memory_dialog).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(ws_bar, text="Compact", command=self._compact_now).pack(side=tk.LEFT, padx=(0, 8))
        self.auto_var = tk.BooleanVar(value=self.config.auto_approve)
        ttk.Checkbutton(
            ws_bar, text="Auto-approve", variable=self.auto_var, command=self._toggle_auto
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._side_visible = bool(self.config.ui_side_visible)
        self.toggle_panel_btn = ttk.Button(
            ws_bar,
            text="Hide Panel" if self._side_visible else "Show Panel",
            command=self._toggle_side_panel,
        )
        self.toggle_panel_btn.pack(side=tk.LEFT)

        self.chat_paned = ttk.PanedWindow(self.tab_chat, orient=tk.HORIZONTAL)
        self.chat_paned.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        # Left/main pane: Chat conversation
        chat_main = ttk.Frame(self.chat_paned)
        self.chat_paned.add(chat_main, weight=3)

        self.chat_log = scrolledtext.ScrolledText(
            chat_main,
            wrap=tk.WORD,
            bg="#0d1117",
            fg="#e6edf3",
            insertbackground="#e6edf3",
            font=("Consolas", 10),
            padx=10,
            pady=8,
            relief=tk.FLAT,
            borderwidth=0,
            state=tk.DISABLED,
        )
        self.chat_log.pack(fill=tk.BOTH, expand=True)
        self.chat_log.tag_configure("user", foreground="#7ee787", font=("Consolas", 10, "bold"))
        self.chat_log.tag_configure("assistant", foreground="#79c0ff")
        self.chat_log.tag_configure("think", foreground="#8b949e", font=("Consolas", 9, "italic"))
        self.chat_log.tag_configure("sys", foreground="#8b949e")
        self.chat_log.tag_configure("err", foreground="#ff7b72")

        # Right pane: Collapsible Side Panel (Terminal / Files / Activity)
        self.side_panel = ttk.Frame(self.chat_paned)
        self.side_nb = ttk.Notebook(self.side_panel)
        self.side_nb.pack(fill=tk.BOTH, expand=True)

        # Side Tab 1: Terminal output
        self.side_tab_terminal = ttk.Frame(self.side_nb, padding=6)
        self.side_nb.add(self.side_tab_terminal, text="Terminal")
        term_bar = ttk.Frame(self.side_tab_terminal)
        term_bar.pack(fill=tk.X, pady=(0, 4))
        self.auto_open_term_var = tk.BooleanVar(value=bool(self.config.ui_auto_open_terminal))
        ttk.Checkbutton(
            term_bar,
            text="Auto-open on command",
            variable=self.auto_open_term_var,
            command=self._toggle_auto_open_term,
        ).pack(side=tk.LEFT)
        ttk.Button(term_bar, text="Clear", command=self._clear_terminal).pack(side=tk.RIGHT)
        self.term_log = scrolledtext.ScrolledText(
            self.side_tab_terminal,
            wrap=tk.WORD,
            bg="#090c10",
            fg="#c9d1d9",
            insertbackground="#c9d1d9",
            font=("Consolas", 9),
            padx=8,
            pady=6,
            relief=tk.FLAT,
            borderwidth=0,
            state=tk.DISABLED,
        )
        self.term_log.pack(fill=tk.BOTH, expand=True)
        self.term_log.tag_configure("cmd", foreground="#58a6ff", font=("Consolas", 9, "bold"))
        self.term_log.tag_configure("out", foreground="#c9d1d9")
        self.term_log.tag_configure("err", foreground="#ff7b72")
        self.term_log.tag_configure("ok", foreground="#7ee787", font=("Consolas", 9, "bold"))
        self.term_log.tag_configure("warn", foreground="#d29922", font=("Consolas", 9, "bold"))

        # Side Tab 2: Files (Project Folder Explorer)
        self.side_tab_files = ttk.Frame(self.side_nb, padding=6)
        self.side_nb.add(self.side_tab_files, text="Files")
        self._ws_all_files: list[Path] = []
        self.ws_filter_var = tk.StringVar()
        self.ws_filter_var.trace_add("write", lambda *_a: self._filter_ws_files())
        filter_row = ttk.Frame(self.side_tab_files)
        filter_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(filter_row, text="Filter:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(filter_row, textvariable=self.ws_filter_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.ws_file_list = tk.Listbox(
            self.side_tab_files,
            bg="#090c10",
            fg="#e6edf3",
            selectbackground="#2f81f7",
            font=("Consolas", 9),
            relief=tk.FLAT,
            borderwidth=0,
            exportselection=False,
        )
        self.ws_file_list.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        self.ws_file_list.bind("<Double-Button-1>", lambda _e: self._attach_ws_selected())
        ws_btns = ttk.Frame(self.side_tab_files)
        ws_btns.pack(fill=tk.X)
        ttk.Button(ws_btns, text="+ Attach", command=self._attach_ws_selected).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(ws_btns, text="Refresh", command=self._refresh_ws_files_async).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(ws_btns, text="Open Folder", command=self._open_workspace_folder).pack(side=tk.LEFT, padx=(4, 0))

        # Side Tab 3: Activity Feed
        self.side_tab_activity = ttk.Frame(self.side_nb, padding=6)
        self.side_nb.add(self.side_tab_activity, text="Activity")
        act_bar = ttk.Frame(self.side_tab_activity)
        act_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(act_bar, text="Tool calls & results", foreground="#8b949e").pack(side=tk.LEFT)
        ttk.Button(act_bar, text="Clear", command=self._clear_activity).pack(side=tk.RIGHT)
        self.act_log = scrolledtext.ScrolledText(
            self.side_tab_activity,
            wrap=tk.WORD,
            bg="#090c10",
            fg="#c9d1d9",
            font=("Consolas", 9),
            padx=8,
            pady=6,
            relief=tk.FLAT,
            borderwidth=0,
            state=tk.DISABLED,
        )
        self.act_log.pack(fill=tk.BOTH, expand=True)
        self.act_log.tag_configure("time", foreground="#6e7681")
        self.act_log.tag_configure("tool", foreground="#79c0ff", font=("Consolas", 9, "bold"))
        self.act_log.tag_configure("ok", foreground="#7ee787")
        self.act_log.tag_configure("err", foreground="#ff7b72")

        self._side_tab_map = {
            "terminal": self.side_tab_terminal,
            "files": self.side_tab_files,
            "activity": self.side_tab_activity,
        }
        initial_tab = self._side_tab_map.get(self.config.ui_side_tab, self.side_tab_terminal)
        self.side_nb.select(initial_tab)
        self.side_nb.bind("<<NotebookTabChanged>>", self._on_side_tab_changed)

        if self._side_visible:
            self.chat_paned.add(self.side_panel, weight=2)

        self.activity_var = tk.StringVar(value="Idle")
        ttk.Label(
            self.tab_chat,
            textvariable=self.activity_var,
            foreground="#d29922",
            font=("Segoe UI", 9, "bold"),
        ).pack(fill=tk.X, pady=(0, 4))

        attach_bar = ttk.Frame(self.tab_chat)
        attach_bar.pack(fill=tk.X, pady=(0, 4))
        self.attach_var = tk.StringVar(value="")
        self.attach_label = ttk.Label(attach_bar, textvariable=self.attach_var, foreground="#7ee787")
        self.attach_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.clear_attach_btn = ttk.Button(attach_bar, text="Clear Attachments", command=self._clear_attachments)

        inp_row = ttk.Frame(self.tab_chat)
        inp_row.pack(fill=tk.X)
        ttk.Button(inp_row, text="+", width=3, command=self._attach_files).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(inp_row, text="Paste Img", command=self._paste_clipboard_image).pack(side=tk.LEFT, padx=(0, 6))
        self.prompt_entry = ttk.Entry(inp_row, font=("Segoe UI", 10))
        self.prompt_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.prompt_entry.bind("<Return>", lambda _e: self._send_prompt())
        self.prompt_entry.bind("<Up>", self._history_up)
        self.prompt_entry.bind("<Down>", self._history_down)
        self.prompt_entry.bind("<Control-v>", self._on_ctrl_v)
        self.send_btn = ttk.Button(inp_row, text="Send", style="Accent.TButton", command=self._send_prompt)
        self.send_btn.pack(side=tk.LEFT)
        self.interrupt_btn = ttk.Button(
            inp_row, text="Interrupt", command=self._interrupt_generation, state=tk.DISABLED
        )
        self.interrupt_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.stop_btn = ttk.Button(inp_row, text="Stop", command=self._stop_generation, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(inp_row, text="Copy Last", command=self._copy_last_reply).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(inp_row, text="Clear Chat", command=self._clear_chat).pack(side=tk.LEFT, padx=(6, 0))
        self._try_enable_dnd()

        self._append_chat(
            "Ready. Go to 'Setup & Dependencies' if you haven't installed llama-server/models yet, "
            "or click 'Load Active Model' above and start chatting.\n",
            "sys",
        )
        if self.agent.project_brief:
            self._append_chat(f"Auto-brief: {brief_summary_line(self.agent.project_brief)}\n", "sys")

    def _build_models_tab(self) -> None:
        paned = ttk.PanedWindow(self.tab_models, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # Left: model picker
        left = ttk.Labelframe(paned, text="Available Models", padding=8)
        paned.add(left, weight=1)

        self.model_listbox = tk.Listbox(
            left, bg="#0d1117", fg="#e6edf3", selectbackground="#2f81f7", font=("Segoe UI", 9), exportselection=False
        )
        self.model_listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.model_listbox.bind("<<ListboxSelect>>", self._on_model_select)

        btn_col = ttk.Frame(left)
        btn_col.pack(fill=tk.X)
        ttk.Button(btn_col, text="Use & Load Selected", style="Accent.TButton", command=self._use_selected_model).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(btn_col, text="Set as Default Model", command=self._set_selected_default).pack(fill=tk.X, pady=2)
        ttk.Button(btn_col, text="Browse .gguf File...", command=self._browse_gguf).pack(fill=tk.X, pady=2)
        ttk.Button(btn_col, text="Delete Selected Model", command=self._delete_selected_model).pack(fill=tk.X, pady=2)
        ttk.Button(btn_col, text="Refresh List", command=self._refresh_model_list).pack(fill=tk.X, pady=2)

        # Right: per-model settings editor
        right = ttk.Labelframe(paned, text="Per-Model Settings", padding=10)
        paned.add(right, weight=2)

        self.editing_model_var = tk.StringVar(value="")
        hdr = ttk.Frame(right)
        hdr.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(hdr, text="Editing config for:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Label(hdr, textvariable=self.editing_model_var, foreground="#79c0ff", font=("Segoe UI", 9, "bold")).pack(
            side=tk.LEFT, padx=6
        )

        grid = ttk.Frame(right)
        grid.pack(fill=tk.BOTH, expand=True)
        for row_idx, (field_name, field_type) in enumerate(MODEL_OVERRIDABLE_FIELDS.items()):
            ttk.Label(grid, text=f"{field_name} ({field_type.__name__}):").grid(
                row=row_idx, column=0, sticky="w", padx=(0, 10), pady=3
            )
            var = tk.StringVar()
            self._setting_vars[field_name] = var
            ttk.Entry(grid, textvariable=var, width=30).grid(row=row_idx, column=1, sticky="ew", pady=3)
            src_lbl = tk.Label(grid, text="default", bg="#14171d", fg="#8b949e", font=("Segoe UI", 8), width=10)
            src_lbl.grid(row=row_idx, column=2, padx=(8, 0), sticky="w")
            self._setting_sources[field_name] = src_lbl
        grid.columnconfigure(1, weight=1)

        actions = ttk.Frame(right)
        actions.pack(fill=tk.X, pady=(10, 8))
        ttk.Button(actions, text="Save for This Model", style="Accent.TButton", command=self._save_model_form).pack(
            side=tk.LEFT
        )
        ttk.Button(actions, text="Reset Model Overrides", command=self._reset_model_form).pack(side=tk.LEFT, padx=8)

        tips = ttk.Labelframe(right, text="Tuning Tips (What to Tweak if You Hit Issues)", padding=8)
        tips.pack(fill=tk.X, pady=(4, 0))
        tips_text = (
            "• ctx_size (default 32768, multiples of 512/1024): Larger keeps more context; lower if VRAM spills to RAM.\n"
            "• kv_cache_type (default q8_0): Quantized KV cache. 'q8_0' cuts context VRAM in half; 'q4_0' saves even more; 'f16' full precision.\n"
            "• max_tokens (default 8192): Max tokens per reply/tool call. Raise (12288–16384) if big file writes get cut off.\n"
            "• max_tool_output_chars (default 40000): Max chars kept per read_file/command. Raise if file reads/logs truncate.\n"
            "• max_agent_steps (default 50): Max tool steps per turn before stopping. Raise (e.g. 80–100) for big multi-file tasks.\n"
            "• compact_threshold: When history compacts (default 0.82 = 82%). Raise (0.85–0.90) if earlier reads trim too soon;\n"
            "  lower (0.65–0.75) if you hit context-overflow errors.\n"
            "• gpu_layers: -1 puts all layers on GPU; set lower (e.g. 25) to split across GPU + RAM if a model won't fit.\n"
            "  (Source badge: 'custom' = saved override for this model, 'default' = global default.)"
        )
        ttk.Label(tips, text=tips_text, foreground="#8b949e", justify=tk.LEFT, font=("Segoe UI", 8)).pack(anchor="w")

    def _build_cloud_tab(self) -> None:
        note = ttk.Labelframe(self.tab_cloud, text="Connect a Frontier Model via API Key", padding=12)
        note.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            note,
            text=(
                "Use a pay-as-you-go (or free-tier) API key from OpenAI, Google Gemini, Anthropic (Claude), "
                "OpenRouter, DeepSeek, Groq, or any OpenAI-compatible URL.\n"
                "Note: Consumer web subscriptions (ChatGPT Plus, Claude Pro, Gemini web) generally do NOT include API keys."
            ),
            foreground="#8b949e",
            justify=tk.LEFT,
            wraplength=920,
        ).pack(anchor="w")

        form = ttk.Labelframe(self.tab_cloud, text="Provider Settings", padding=12)
        form.pack(fill=tk.X, pady=(0, 10))
        form.columnconfigure(1, weight=1)

        preset_names = [*CLOUD_PRESETS.keys(), "Custom OpenAI-Compatible"]
        initial_provider = "OpenAI"
        for pname, pcfg in CLOUD_PRESETS.items():
            if self.config.base_url.rstrip("/") == pcfg["base_url"].rstrip("/"):
                initial_provider = pname
                break

        self.cloud_provider_var = tk.StringVar(value=initial_provider)
        self.cloud_url_var = tk.StringVar(
            value=self.config.base_url if self.config.base_url.startswith("http") else CLOUD_PRESETS["OpenAI"]["base_url"]
        )
        self.cloud_key_var = tk.StringVar(
            value="" if self.config.api_key == "local" else self.config.api_key
        )
        self.cloud_model_var = tk.StringVar(
            value=self.config.model or CLOUD_PRESETS[initial_provider]["model"] if initial_provider in CLOUD_PRESETS else (self.config.model or "")
        )
        self.cloud_show_key = tk.BooleanVar(value=False)
        self.cloud_status_var = tk.StringVar(value="Enter an API key, pick a model, and click Save & Connect.")

        ttk.Label(form, text="Provider:").grid(row=0, column=0, sticky="w", pady=5, padx=(0, 10))
        cb = ttk.Combobox(form, textvariable=self.cloud_provider_var, values=preset_names, state="readonly")
        cb.grid(row=0, column=1, sticky="ew", pady=5)
        cb.bind("<<ComboboxSelected>>", self._on_cloud_preset_change)

        ttk.Label(form, text="Base URL:").grid(row=1, column=0, sticky="w", pady=5, padx=(0, 10))
        ttk.Entry(form, textvariable=self.cloud_url_var).grid(row=1, column=1, sticky="ew", pady=5)

        ttk.Label(form, text="API Key:").grid(row=2, column=0, sticky="w", pady=5, padx=(0, 10))
        key_row = ttk.Frame(form)
        key_row.grid(row=2, column=1, sticky="ew", pady=5)
        self.cloud_key_entry = ttk.Entry(key_row, textvariable=self.cloud_key_var, show="*")
        self.cloud_key_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Checkbutton(
            key_row,
            text="Show",
            variable=self.cloud_show_key,
            command=lambda: self.cloud_key_entry.configure(show="" if self.cloud_show_key.get() else "*"),
        ).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(form, text="Model Name:").grid(row=3, column=0, sticky="w", pady=5, padx=(0, 10))
        model_row = ttk.Frame(form)
        model_row.grid(row=3, column=1, sticky="ew", pady=5)
        self.cloud_model_combo = ttk.Combobox(model_row, textvariable=self.cloud_model_var)
        self.cloud_model_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(model_row, text="Fetch Models", command=self._fetch_cloud_models).pack(side=tk.LEFT, padx=(8, 0))

        btn_row = ttk.Frame(self.tab_cloud)
        btn_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(
            btn_row,
            text="Save & Connect",
            style="Accent.TButton",
            command=self._connect_cloud_api,
        ).pack(side=tk.LEFT)
        ttk.Button(
            btn_row,
            text="Switch Back to Local GGUF",
            command=self._switch_back_to_local,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(btn_row, textvariable=self.cloud_status_var, foreground="#8b949e").pack(side=tk.LEFT, padx=12)

    def _on_cloud_preset_change(self, _evt: Any = None) -> None:
        pname = self.cloud_provider_var.get()
        if pname in CLOUD_PRESETS:
            pcfg = CLOUD_PRESETS[pname]
            self.cloud_url_var.set(pcfg["base_url"])
            self.cloud_model_var.set(pcfg["model"])
            self.cloud_status_var.set(f"Preset loaded: {pname} ({pcfg['backend']})")

    def _fetch_cloud_models(self) -> None:
        pname = self.cloud_provider_var.get()
        url = self.cloud_url_var.get().strip()
        key = self.cloud_key_var.get().strip()
        if pname == "Anthropic (Claude)":
            defaults = [
                "claude-sonnet-4-20250514",
                "claude-opus-4-20250514",
                "claude-3-7-sonnet-20250219",
                "claude-3-5-haiku-20241022",
            ]
            self.cloud_model_combo.configure(values=defaults)
            self.cloud_status_var.set("Loaded common Claude model IDs.")
            return
        self.cloud_status_var.set("Fetching models from provider...")

        def worker() -> None:
            models = probe_openai_models(url, key)
            self.ui_queue.put(("cloud_models_ready", models))

        threading.Thread(target=worker, daemon=True).start()

    def _connect_cloud_api(self) -> None:
        pname = self.cloud_provider_var.get()
        url = self.cloud_url_var.get().strip()
        key = self.cloud_key_var.get().strip()
        model = self.cloud_model_var.get().strip()
        if not url:
            messagebox.showwarning("Missing Base URL", "Enter the provider API base URL.", parent=self.root)
            return
        if not key:
            messagebox.showwarning("Missing API Key", "Enter your API key first.", parent=self.root)
            return
        if not model:
            messagebox.showwarning("Missing Model", "Enter or select a model name.", parent=self.root)
            return

        backend = CLOUD_PRESETS[pname]["backend"] if pname in CLOUD_PRESETS else "openai"
        self.cloud_status_var.set(f"Connecting to {pname} ({model})...")
        self.nb.select(self.tab_chat)
        self._append_chat(f"Connecting to cloud provider {pname} (`{model}`)...\n", "sys")

        def worker() -> None:
            if backend == "anthropic":
                ok, msg = self.model_manager.connect_anthropic(url, model, api_key=key)
            else:
                ok, msg = self.model_manager.connect_openai(url, model, api_key=key)
            if ok:
                self.config.save_global()
            self.ui_queue.put(("model_loaded", (ok, msg)))
            self.ui_queue.put(("cloud_status", msg if ok else f"Failed: {msg}"))

        threading.Thread(target=worker, daemon=True).start()

    def _switch_back_to_local(self) -> None:
        self.config.backend = "llama_server"
        self.config.save_global()
        self.cloud_status_var.set("Switched backend back to local llama_server.")
        self._update_status_bar()
        self.nb.select(self.tab_models)

    def _build_setup_tab(self) -> None:
        env_box = ttk.Labelframe(self.tab_setup, text="Environment & Dependencies Check", padding=10)
        env_box.pack(fill=tk.X, pady=(0, 10))

        self.env_labels: dict[str, tk.StringVar] = {}
        for idx, (key, label) in enumerate(
            [
                ("gpu", "GPU / CUDA:"),
                ("llama", "llama-server:"),
                ("ollama", "Ollama (optional):"),
                ("models", "Local GGUF models:"),
            ]
        ):
            ttk.Label(env_box, text=label, width=20).grid(row=idx, column=0, sticky="w", pady=2)
            v = tk.StringVar(value="Checking...")
            self.env_labels[key] = v
            ttk.Label(env_box, textvariable=v).grid(row=idx, column=1, sticky="w", pady=2)

        dep_btns = ttk.Frame(env_box)
        dep_btns.grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Button(dep_btns, text="Re-check", command=self._refresh_env_status).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(
            dep_btns,
            text="Install / Update CUDA llama-server",
            style="Accent.TButton",
            command=self._install_cuda_llama_server,
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(dep_btns, text="Install Ollama (winget)", command=self._install_ollama).pack(side=tk.LEFT)

        dl_box = ttk.Labelframe(self.tab_setup, text="Quick Model Downloader (Recommended GGUFs)", padding=10)
        dl_box.pack(fill=tk.X, pady=(0, 10))

        self.dl_choice_var = tk.StringVar(value=RECOMMENDED_MODELS[0][0])
        cb = ttk.Combobox(
            dl_box,
            textvariable=self.dl_choice_var,
            values=[m[0] for m in RECOMMENDED_MODELS],
            state="readonly",
            width=64,
        )
        cb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Button(dl_box, text="Download", command=lambda: self._download_selected(set_default=False)).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(
            dl_box,
            text="Download & Set Default",
            style="Accent.TButton",
            command=lambda: self._download_selected(set_default=True),
        ).pack(side=tk.LEFT)

        self.setup_log = scrolledtext.ScrolledText(
            self.tab_setup,
            height=14,
            wrap=tk.WORD,
            bg="#0d1117",
            fg="#e6edf3",
            font=("Consolas", 9),
            state=tk.DISABLED,
        )
        self.setup_log.pack(fill=tk.BOTH, expand=True)

    def _build_browser_tab(self) -> None:
        self._hf_repos: list[dict[str, Any]] = []
        self._hf_files: list[tuple[str, float, str]] = []
        self._sys_vram_gb = 0.0
        self._sys_ram_gb = psutil.virtual_memory().total / (1024**3)
        self.spec_var = tk.StringVar(
            value=f"Detecting GPU... | System RAM: {self._sys_ram_gb:.1f} GB"
        )
        spec_bar = ttk.Labelframe(self.tab_browser, text="Your Hardware & Recommendation", padding=8)
        spec_bar.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(
            spec_bar,
            textvariable=self.spec_var,
            foreground="#7ee787",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        search_row = ttk.Frame(self.tab_browser)
        search_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(search_row, text="Search free Hugging Face GGUFs:").pack(side=tk.LEFT)
        self.hf_query_var = tk.StringVar(value="Qwen3.8")
        q_entry = ttk.Entry(search_row, textvariable=self.hf_query_var, width=32)
        q_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        q_entry.bind("<Return>", lambda _e: self._search_hf_models())
        ttk.Button(search_row, text="Search", style="Accent.TButton", command=self._search_hf_models).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(
            search_row,
            text="Coding Picks",
            command=lambda: (self.hf_query_var.set("Qwen3 coder"), self._search_hf_models()),
        ).pack(side=tk.LEFT)

        paned = ttk.PanedWindow(self.tab_browser, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        left = ttk.Labelframe(paned, text="Repositories", padding=6)
        paned.add(left, weight=1)
        self.hf_repo_list = tk.Listbox(
            left, bg="#0d1117", fg="#e6edf3", selectbackground="#2f81f7", font=("Segoe UI", 9), exportselection=False
        )
        self.hf_repo_list.pack(fill=tk.BOTH, expand=True)
        self.hf_repo_list.bind("<<ListboxSelect>>", self._on_hf_repo_select)

        right = ttk.Labelframe(paned, text="GGUF Files (with Hardware Fit)", padding=6)
        paned.add(right, weight=2)
        self.hf_file_list = tk.Listbox(
            right, bg="#0d1117", fg="#e6edf3", selectbackground="#2f81f7", font=("Consolas", 9), exportselection=False
        )
        self.hf_file_list.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        dl_row = ttk.Frame(right)
        dl_row.pack(fill=tk.X)
        ttk.Button(
            dl_row, text="Download", command=lambda: self._download_hf_selected(set_default=False)
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(
            dl_row,
            text="Download & Set as Default",
            style="Accent.TButton",
            command=lambda: self._download_hf_selected(set_default=True),
        ).pack(side=tk.LEFT)
        self.hf_status_var = tk.StringVar(value="Click Search or Coding Picks to browse free GGUF models.")
        ttk.Label(dl_row, textvariable=self.hf_status_var, foreground="#8b949e").pack(side=tk.LEFT, padx=10)

    def _search_hf_models(self) -> None:
        query = self.hf_query_var.get().strip()
        self.hf_status_var.set(f"Searching Hugging Face for '{query}'...")

        def worker() -> None:
            try:
                repos = fetch_hf_gguf_repos(query)
                self.ui_queue.put(("hf_repos", (True, repos)))
            except Exception as e:
                self.ui_queue.put(("hf_repos", (False, str(e))))

        threading.Thread(target=worker, daemon=True).start()

    def _on_hf_repo_select(self, _evt: Any) -> None:
        sel = self.hf_repo_list.curselection()
        if not sel:
            return
        repo_id = self._hf_repos[sel[0]]["id"]
        self.hf_status_var.set(f"Loading files in {repo_id}...")

        def worker() -> None:
            try:
                files = fetch_hf_repo_ggufs(repo_id)
                self.ui_queue.put(("hf_files", (True, (repo_id, files))))
            except Exception as e:
                self.ui_queue.put(("hf_files", (False, str(e))))

        threading.Thread(target=worker, daemon=True).start()

    def _download_hf_selected(self, set_default: bool = True) -> None:
        sel = self.hf_file_list.curselection()
        if not sel:
            messagebox.showwarning("Select File", "Select a GGUF file on the right first.")
            return
        item = self._hf_files[sel[0]]
        label = item["label"]
        size_gb = item["size_gb"]
        parts = item["parts"]
        fit = classify_gguf_fit(size_gb, self._sys_vram_gb, self._sys_ram_gb)
        if fit == "TOO BIG" and not messagebox.askyesno(
            "Model Larger Than RAM/VRAM",
            f"{label} ({size_gb:.1f} GB) is rated '{fit}' for your system. Download anyway?",
        ):
            return
        models_dir = get_central_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        first_path = models_dir / Path(parts[0][0]).name
        self.hf_status_var.set(f"Downloading {label} ({size_gb:.1f} GB)...")

        def worker() -> None:
            try:
                for idx, (part_fn, part_url) in enumerate(parts, 1):
                    out_path = models_dir / Path(part_fn).name
                    req = urllib.request.Request(part_url, headers={"User-Agent": "localcode-gui/1.0"})
                    with urllib.request.urlopen(req, timeout=600) as r, open(out_path, "wb") as f:
                        total = int(r.headers.get("Content-Length") or 0)
                        done = 0
                        last_pct = -1
                        while True:
                            chunk = r.read(1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            done += len(chunk)
                            if total > 0:
                                pct = int(done * 100 / total)
                                if pct >= last_pct + 2:
                                    last_pct = pct
                                    self.ui_queue.put(
                                        (
                                            "hf_status",
                                            f"Part {idx}/{len(parts)} ({out_path.name}): {pct}% ({done // (1024*1024)} MB)",
                                        )
                                    )
                if set_default:
                    self.config.gguf_path = str(first_path)
                    self.config.backend = "llama_server"
                    self.config.save_global()
                    self.ui_queue.put(("hf_status", f"Ready! Saved default: {first_path.name}"))
                else:
                    self.ui_queue.put(("hf_status", f"Downloaded: {first_path.name} (default unchanged)"))
                self.ui_queue.put(("refresh_env", None))
            except Exception as e:
                self.ui_queue.put(("hf_status", f"Download failed: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- Helpers ----------------

    @staticmethod
    def _merge_text_chunks(chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
        merged: list[tuple[str, str]] = []
        for text, tag in chunks:
            if not text:
                continue
            if merged and merged[-1][1] == tag:
                merged[-1] = (merged[-1][0] + text, tag)
            else:
                merged.append((text, tag))
        return merged

    @staticmethod
    def _trim_text_lines(widget: tk.Text, max_lines: int) -> None:
        try:
            line_count = int(widget.index("end-1c").split(".")[0])
            if line_count > max_lines:
                drop_to = line_count - max_lines + 1
                widget.delete("1.0", f"{drop_to}.0")
        except Exception:
            pass

    def _append_chat(self, text: str, tag: str = "assistant") -> None:
        self._append_chat_batch([(text, tag)])

    def _append_chat_batch(self, chunks: list[tuple[str, str]]) -> None:
        merged = self._merge_text_chunks(chunks)
        if not merged:
            return
        self.chat_log.configure(state=tk.NORMAL)
        for text, tag in merged:
            self.chat_log.insert(tk.END, text, tag)
        self.chat_log.see(tk.END)
        self.chat_log.configure(state=tk.DISABLED)

    def _append_setup_log(self, text: str) -> None:
        self.setup_log.configure(state=tk.NORMAL)
        self.setup_log.insert(tk.END, text + "\n")
        self.setup_log.see(tk.END)
        self.setup_log.configure(state=tk.DISABLED)

    def _update_status_bar(self) -> None:
        st = self.model_manager.status_summary()
        ctx_stats = self.agent.context.usage_stats(self.agent.messages, tools=TOOL_SCHEMAS)
        self.status_var.set(
            f"Backend: {st['backend']}  |  Model: {st['model']}  |  "
            f"ctx: {ctx_stats['estimated_tokens']}/{st['ctx_size']} ({ctx_stats['usage_pct']}%)  |  RAM={st['ram_mb']} MB"
        )

    def _poll_vram_async(self) -> None:
        def worker() -> None:
            res = detect_vram_usage()
            self.ui_queue.put(("vram_update", res))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(3000, self._poll_vram_async)

    def _refresh_env_and_models_async(self) -> None:
        self._load_config_form(self.config.active_model_key())
        self._update_status_bar()

        def worker() -> None:
            # 1) Populate local GGUF list immediately (~10ms) without waiting on nvidia-smi or Ollama timeout
            ggufs_raw = find_gguf_files(self.config.extra_model_dirs, self.workspace)
            ggufs = [(g, _gguf_total_gb(g)) for g in ggufs_raw]
            self.ui_queue.put(("ggufs_ready", ggufs))

            # 2) Then probe GPU specs, llama-server, and Ollama in the background
            gpu_name, vram_gb, cuda_ver, ram_gb = detect_system_specs()
            llama = find_llama_server_path()
            ollama_bin = shutil.which("ollama")
            ollamas = list_ollama_models() if ollama_bin else []
            self.ui_queue.put(
                (
                    "env_and_models_ready",
                    (gpu_name, vram_gb, cuda_ver, ram_gb, llama, ollama_bin, ollamas, ggufs),
                )
            )

        threading.Thread(target=worker, daemon=True).start()

    def _populate_model_listbox(self, ggufs: list[tuple[Path, float]], ollamas: list[dict[str, Any]]) -> None:
        self.model_listbox.delete(0, tk.END)
        self._model_choices.clear()
        for g, sz_gb in ggufs:
            label = f"[GGUF] {g.name} ({sz_gb:.1f} GB)" if sz_gb > 0 else f"[GGUF] {g.name}"
            self._model_choices.append((label, str(g)))
            self.model_listbox.insert(tk.END, label)
        for m in ollamas:
            name = m.get("name", "")
            if name:
                sz_gb = (m.get("size") or 0) / (1024**3)
                label = f"[Ollama] {name} ({sz_gb:.1f} GB)" if sz_gb > 0 else f"[Ollama] {name}"
                self._model_choices.append((label, name))
                self.model_listbox.insert(tk.END, label)

    def _delete_selected_model(self) -> None:
        choice = self._selected_choice()
        if not choice:
            messagebox.showwarning("Select Model", "Select a local GGUF model in the list first.", parent=self.root)
            return
        if not choice.lower().endswith(".gguf"):
            messagebox.showinfo(
                "Ollama Model",
                f"'{choice}' is managed by Ollama.\nDelete it with:  ollama rm {choice}",
                parent=self.root,
            )
            return
        path = Path(choice)
        if not path.is_file():
            messagebox.showwarning("File Missing", f"File not found:\n{path}", parent=self.root)
            self._refresh_model_list()
            return

        # Group split shards if deleting part 1 of N
        to_delete = [path]
        m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path.name, flags=re.I)
        if m_split:
            total = int(m_split.group(2))
            for i in range(1, total + 1):
                shard = path.with_name(
                    re.sub(r"-(\d{5})-of-(\d{5}\.gguf)$", rf"-{i:05d}-of-\2", path.name, flags=re.I)
                )
                if shard.is_file() and shard not in to_delete:
                    to_delete.append(shard)

        total_gb = sum(p.stat().st_size for p in to_delete if p.is_file()) / (1024**3)
        names = "\n".join(f"• {p.name}" for p in to_delete)
        if not messagebox.askyesno(
            "Delete Model from Disk",
            f"Permanently delete {len(to_delete)} file(s) ({total_gb:.2f} GB)?\n\n{names}",
            parent=self.root,
        ):
            return

        # Unload if this model is currently running
        try:
            if self.config.gguf_path and Path(self.config.gguf_path).resolve() == path.resolve():
                self.model_manager.unload()
                self.config.gguf_path = ""
                self.config.save_global()
        except Exception:
            pass

        errors: list[str] = []
        for p in to_delete:
            try:
                p.unlink()
            except OSError as exc:
                errors.append(f"{p.name}: {exc}")

        key = canonical_model_key(str(path))
        if key in self.config.model_configs:
            self.config.model_configs.pop(key, None)
            self.config.save_global()

        if errors:
            messagebox.showerror("Delete Error", "\n".join(errors), parent=self.root)
        else:
            self._append_chat(f"Deleted model from disk: {path.name} ({total_gb:.2f} GB freed)\n", "sys")
        self._refresh_model_list()

    def _refresh_env_status(self) -> None:
        self._refresh_env_and_models_async()

    def _refresh_model_list(self) -> None:
        self._refresh_env_and_models_async()

    def _apply_env_and_models(
        self,
        gpu_name: str,
        vram_gb: float,
        cuda_ver: str,
        ram_gb: float,
        llama: str | None,
        ollama_bin: str | None,
        ollamas: list[dict[str, Any]],
        ggufs: list[tuple[Path, float]],
    ) -> None:
        self._sys_vram_gb = vram_gb
        self._sys_ram_gb = ram_gb
        rec_max = f"up to {max(2.0, vram_gb - 1.5):.1f} GB (100% VRAM)" if vram_gb >= 4.0 else f"up to {ram_gb * 0.6:.1f} GB (CPU/RAM)"
        self.spec_var.set(
            f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)  |  System RAM: {ram_gb:.1f} GB  →  Recommended GGUF size: {rec_max}"
        )
        self.env_labels["gpu"].set(f"{gpu_name}" + (f" (CUDA {cuda_ver})" if cuda_ver else ""))
        self.env_labels["llama"].set(llama or "NOT FOUND — click 'Install / Update CUDA llama-server'")
        self.env_labels["ollama"].set(
            f"{ollama_bin} ({len(ollamas)} models)" if ollama_bin else "Not installed"
        )
        self.env_labels["models"].set(f"{len(ggufs)} .gguf file(s) found" if ggufs else "None found yet")
        self._update_status_bar()
        self._populate_model_listbox(ggufs, ollamas)

    def _load_config_form(self, model_id: str) -> None:
        key = canonical_model_key(model_id) or "default"
        self.editing_model_var.set(key)
        effective = self.config.get_effective_model_settings(key if key != "default" else None)
        for k, (val, src) in effective.items():
            if k in self._setting_vars:
                self._setting_vars[k].set(str(val))
                lbl = self._setting_sources[k]
                lbl.configure(
                    text="custom" if src == "model" else src,
                    fg="#7ee787" if src == "model" else ("#d29922" if src == "cli" else "#8b949e"),
                )

    def _selected_choice(self) -> str | None:
        sel = self.model_listbox.curselection()
        if not sel:
            return None
        return self._model_choices[sel[0]][1]

    def _on_model_select(self, _evt: Any) -> None:
        choice = self._selected_choice()
        if choice:
            self._load_config_form(choice)

    def _save_model_form(self) -> None:
        mkey = self.editing_model_var.get().strip()
        if not mkey or mkey == "default":
            messagebox.showwarning("No Model", "Select a model first (or load a model).")
            return
        from .config import _parse_typed_value

        prev_effective = {k: v for k, (v, _s) in self.config.get_effective_model_settings(mkey).items()}
        changed_server = False
        for k, var in self._setting_vars.items():
            typ = MODEL_OVERRIDABLE_FIELDS[k]
            try:
                parsed = _parse_typed_value(var.get(), typ)
            except ValueError as e:
                messagebox.showerror("Invalid Setting", f"{k}: {e}")
                return
            base_val = self.config._base_defaults.get(k, getattr(self.config, k))
            if parsed == base_val:
                if k in self.config.model_configs.get(mkey, {}):
                    self.config.reset_model_settings(mkey, k)
            else:
                ok, msg = self.config.set_model_setting(mkey, k, var.get())
                if not ok:
                    messagebox.showerror("Invalid Setting", msg)
                    return
            if k in {"ctx_size", "gpu_layers", "threads", "llama_server_port"} and parsed != prev_effective.get(k):
                changed_server = True
        self._load_config_form(mkey)
        self._update_status_bar()
        if (
            changed_server
            and mkey == self.config.active_model_key()
            and self.model_manager.active_backend == "llama_server"
            and self.config.gguf_path
        ):
            if messagebox.askyesno("Reload Model?", "Server settings changed. Reload llama-server now to apply?"):
                self._load_gguf_async(Path(self.config.gguf_path))
        else:
            messagebox.showinfo("Saved", f"Saved per-model config for `{mkey}`.")

    def _reset_model_form(self) -> None:
        mkey = self.editing_model_var.get().strip()
        if not mkey or mkey == "default":
            return
        ok, msg = self.config.reset_model_settings(mkey)
        self._load_config_form(mkey)
        self._update_status_bar()
        messagebox.showinfo("Reset", msg if ok else "No overrides were set for this model.")

    def _use_selected_model(self) -> None:
        choice = self._selected_choice()
        if not choice:
            messagebox.showwarning("Select Model", "Select a model from the list first.")
            return
        if choice.lower().endswith(".gguf"):
            self.config.gguf_path = choice
            self.config.backend = "llama_server"
            self.config.save_global()
            self._load_gguf_async(Path(choice))
        else:
            self._connect_ollama_async(choice)

    def _set_selected_default(self) -> None:
        choice = self._selected_choice()
        if not choice:
            return
        if choice.lower().endswith(".gguf"):
            self.config.gguf_path = choice
            self.config.backend = "llama_server"
        else:
            self.config.model = choice
            self.config.gguf_path = ""
            self.config.backend = "ollama"
        self.config.save_global()
        self._load_config_form(choice)
        messagebox.showinfo("Default Updated", f"Default model set to `{canonical_model_key(choice)}`.")

    def _browse_gguf(self) -> None:
        path = filedialog.askopenfilename(title="Select GGUF Model", filetypes=[("GGUF files", "*.gguf"), ("All files", "*.*")])
        if path:
            self.config.gguf_path = path
            self.config.backend = "llama_server"
            self.config.save_global()
            self._refresh_model_list()
            self._load_config_form(path)
            self._load_gguf_async(Path(path))

    def _make_agent(self) -> LocalAgent:
        return LocalAgent(
            self.workspace,
            self.config,
            self.model_manager,
            self.console,
            confirm_fn=self._gui_confirm,
            on_token_cb=lambda tok: self.ui_queue.put(("chat_token", tok)),
            on_reasoning_cb=lambda rtok: self.ui_queue.put(("chat_think", rtok)),
            on_tool_cb=lambda name, args: self.ui_queue.put(("chat_tool", (name, args))),
            on_tool_result_cb=lambda name, args, res: self.ui_queue.put(("chat_tool_result", (name, args, res))),
            on_status_cb=lambda st: self.ui_queue.put(("chat_status", st)),
            on_terminal_cb=lambda evt, payload: self.ui_queue.put(("term_event", (evt, payload))),
        )

    def _toggle_side_panel(self) -> None:
        self._side_visible = not self._side_visible
        if self._side_visible:
            self.chat_paned.add(self.side_panel, weight=2)
            self.toggle_panel_btn.configure(text="Hide Panel")
        else:
            try:
                self.chat_paned.forget(self.side_panel)
            except tk.TclError:
                pass
            self.toggle_panel_btn.configure(text="Show Panel")
        self.config.ui_side_visible = self._side_visible
        self.config.save_global()

    def _show_side_tab(self, tab_name: str) -> None:
        if not self._side_visible:
            self._toggle_side_panel()
        widget = self._side_tab_map.get(tab_name)
        if widget is not None:
            self.side_nb.select(widget)

    def _toggle_auto_open_term(self) -> None:
        self.config.ui_auto_open_terminal = self.auto_open_term_var.get()
        self.config.save_global()

    def _on_side_tab_changed(self, _evt: Any) -> None:
        selected = self.side_nb.select()
        for name, widget in self._side_tab_map.items():
            if str(widget) == str(selected):
                if self.config.ui_side_tab != name:
                    self.config.ui_side_tab = name
                    self.config.save_global()
                break

    def _append_term(self, text: str, tag: str = "out") -> None:
        self._append_term_batch([(text, tag)])

    def _append_term_batch(self, chunks: list[tuple[str, str]]) -> None:
        merged = self._merge_text_chunks(chunks)
        if not merged:
            return
        self.term_log.configure(state=tk.NORMAL)
        for text, tag in merged:
            self.term_log.insert(tk.END, text, tag)
        self._trim_text_lines(self.term_log, 5000)
        self.term_log.see(tk.END)
        self.term_log.configure(state=tk.DISABLED)

    def _clear_terminal(self) -> None:
        self.term_log.configure(state=tk.NORMAL)
        self.term_log.delete("1.0", tk.END)
        self.term_log.configure(state=tk.DISABLED)

    def _append_activity(self, text: str, tag: str = "ok") -> None:
        self._append_activity_batch([(text, tag)])

    def _append_activity_batch(self, chunks: list[tuple[str, str]]) -> None:
        merged = self._merge_text_chunks(chunks)
        if not merged:
            return
        self.act_log.configure(state=tk.NORMAL)
        for text, tag in merged:
            self.act_log.insert(tk.END, text, tag)
        self._trim_text_lines(self.act_log, 2000)
        self.act_log.see(tk.END)
        self.act_log.configure(state=tk.DISABLED)

    def _clear_activity(self) -> None:
        self.act_log.configure(state=tk.NORMAL)
        self.act_log.delete("1.0", tk.END)
        self.act_log.configure(state=tk.DISABLED)

    def _gui_confirm(self, title: str, preview: str) -> bool:
        ev = threading.Event()
        result = {"ok": False}
        self.ui_queue.put(("confirm_action", (title, preview, result, ev)))
        ev.wait()
        return result["ok"]

    def _switch_workspace(self, target: Path) -> None:
        resolved = target.expanduser().resolve()
        if not resolved.is_dir():
            messagebox.showwarning("Workspace Missing", f"Folder not found: {resolved}")
            return
        self.workspace = resolved
        self.ws_var.set(str(self.workspace))
        self.config.record_workspace(self.workspace)
        self.ws_combo.configure(values=list(dict.fromkeys([str(self.workspace), *self.config.recent_workspaces])))
        self.model_manager.workspace = self.workspace
        self.agent = self._make_agent()
        self.chat_log.configure(state=tk.NORMAL)
        self.chat_log.delete("1.0", tk.END)
        self.chat_log.configure(state=tk.DISABLED)
        self._append_chat(f"Workspace switched to {self.workspace} (new conversation started).\n", "sys")
        if self.agent.project_brief:
            self._append_chat(f"Auto-brief: {brief_summary_line(self.agent.project_brief)}\n", "sys")
        self._update_status_bar()
        self._refresh_ws_files_async()

    def _open_brief_dialog(self) -> None:
        win = tk.Toplevel(self.root)
        win.title(f"Project Brief — {self.workspace.name}")
        win.geometry("760x500")
        win.configure(bg="#0f1115")

        top = ttk.Frame(win, padding=(10, 8))
        top.pack(fill=tk.X)
        ttk.Label(
            top,
            text="Auto-generated & cached at .localcode/project_brief.md (auto-refreshes when files change):",
        ).pack(side=tk.LEFT)

        txt = scrolledtext.ScrolledText(
            win, wrap=tk.WORD, bg="#0d1117", fg="#e6edf3", font=("Consolas", 9), padx=10, pady=8
        )
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        def load_brief(force: bool) -> None:
            brief = self.agent.refresh_project_brief(force=force)
            txt.configure(state=tk.NORMAL)
            txt.delete("1.0", tk.END)
            txt.insert(tk.END, brief or "(empty workspace)")
            txt.configure(state=tk.DISABLED)

        ttk.Button(top, text="Refresh Now", style="Accent.TButton", command=lambda: load_brief(True)).pack(
            side=tk.RIGHT
        )
        load_brief(False)

    def _choose_workspace(self) -> None:
        d = filedialog.askdirectory(title="Select Workspace Folder", initialdir=str(self.workspace))
        if d:
            self._switch_workspace(Path(d))

    def _new_workspace_dialog(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("New Workspace")
        win.geometry("520x210")
        win.configure(bg="#0f1115")
        win.transient(self.root)
        win.grab_set()

        frame = ttk.Frame(win, padding=14)
        frame.pack(fill=tk.BOTH, expand=True)
        frame.columnconfigure(1, weight=1)

        default_parent = self.workspace.parent if self.workspace.parent.is_dir() else self.workspace
        parent_var = tk.StringVar(value=str(default_parent))
        name_var = tk.StringVar(value="")
        init_git_var = tk.BooleanVar(value=True)

        ttk.Label(frame, text="Parent Folder:").grid(row=0, column=0, sticky="w", pady=6, padx=(0, 8))
        p_row = ttk.Frame(frame)
        p_row.grid(row=0, column=1, sticky="ew", pady=6)
        ttk.Entry(p_row, textvariable=parent_var).pack(side=tk.LEFT, fill=tk.X, expand=True)

        def pick_parent() -> None:
            d = filedialog.askdirectory(title="Select Parent Folder", initialdir=parent_var.get() or str(self.workspace), parent=win)
            if d:
                parent_var.set(d)

        ttk.Button(p_row, text="Browse...", command=pick_parent).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(frame, text="Project Name:").grid(row=1, column=0, sticky="w", pady=6, padx=(0, 8))
        name_entry = ttk.Entry(frame, textvariable=name_var)
        name_entry.grid(row=1, column=1, sticky="ew", pady=6)
        name_entry.focus_set()

        ttk.Checkbutton(frame, text="Initialize Git repository (git init)", variable=init_git_var).grid(
            row=2, column=1, sticky="w", pady=(4, 10)
        )

        def create_and_open(_evt: Any = None) -> None:
            parent_str = parent_var.get().strip()
            name = name_var.get().strip()
            if not parent_str:
                messagebox.showwarning("Missing Folder", "Select or enter a parent folder.", parent=win)
                return
            if not name or any(ch in name for ch in r'<>:"/\|?*'):
                messagebox.showwarning(
                    "Invalid Name",
                    "Enter a valid folder name (without <>:\"/\\|?*).",
                    parent=win,
                )
                return
            target = (Path(parent_str).expanduser() / name).resolve()
            if target.exists():
                if target.is_dir():
                    if not messagebox.askyesno(
                        "Folder Exists",
                        f"'{target}' already exists.\nOpen it as the active workspace?",
                        parent=win,
                    ):
                        return
                else:
                    messagebox.showerror("Name Conflict", f"A file already exists at:\n{target}", parent=win)
                    return
            else:
                try:
                    target.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    messagebox.showerror("Create Failed", str(exc), parent=win)
                    return

            git_note = ""
            if init_git_var.get() and not (target / ".git").exists():
                try:
                    res = subprocess.run(
                        ["git", "init"],
                        cwd=str(target),
                        capture_output=True,
                        text=True,
                        timeout=15,
                        creationflags=_no_window_flags(),
                    )
                    if res.returncode == 0:
                        git_note = " (git initialized)"
                except Exception:
                    pass

            win.destroy()
            self._switch_workspace(target)
            if git_note:
                self._append_chat(f"Created new workspace: {target}{git_note}\n", "sys")

        name_entry.bind("<Return>", create_and_open)

        btns = ttk.Frame(frame)
        btns.grid(row=3, column=0, columnspan=2, sticky="e", pady=(6, 0))
        ttk.Button(btns, text="Cancel", command=win.destroy).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text="Create & Open", style="Accent.TButton", command=create_and_open).pack(side=tk.LEFT)

    def _open_workspace_folder(self) -> None:
        try:
            if os.name == "nt":
                os.startfile(str(self.workspace))  # type: ignore[attr-defined]
        except Exception as e:
            messagebox.showerror("Open Folder", str(e))

    def _refresh_ws_files_async(self) -> None:
        ws = self.workspace

        def worker() -> None:
            found: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(ws):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
                for fn in sorted(filenames):
                    found.append(Path(dirpath) / fn)
                    if len(found) >= 400:
                        break
                if len(found) >= 400:
                    break
            self.ui_queue.put(("ws_files_ready", found))

        threading.Thread(target=worker, daemon=True).start()

    def _filter_ws_files(self) -> None:
        q = self.ws_filter_var.get().strip().lower()
        self.ws_file_list.delete(0, tk.END)
        self._ws_filtered_files: list[Path] = []
        for p in getattr(self, "_ws_all_files", []):
            try:
                rel = str(p.relative_to(self.workspace))
            except ValueError:
                rel = str(p)
            if not q or q in rel.lower():
                self._ws_filtered_files.append(p)
                self.ws_file_list.insert(tk.END, rel)

    def _attach_ws_selected(self) -> None:
        sel = self.ws_file_list.curselection()
        if not sel:
            return
        path = self._ws_filtered_files[sel[0]]
        if path.is_file() and path not in self._attachments:
            self._attachments.append(path)
            self._refresh_attachments_bar()

    def _compact_now(self) -> None:
        if self._busy:
            return
        res = self.agent.context.maybe_compact(
            self.agent.messages, self.model_manager, force=True, tools=TOOL_SCHEMAS
        )
        self._update_status_bar()
        if res.compacted:
            self._append_chat(
                f"Compacted {res.summarized_messages} items: {res.before_tokens} -> {res.after_tokens} est. tokens.\n",
                "sys",
            )
        else:
            self._append_chat("Nothing to compact yet.\n", "sys")

    def _open_memory_dialog(self) -> None:
        win = tk.Toplevel(self.root)
        win.title(f"Persistent Memory — {self.workspace.name}")
        win.geometry("620x420")
        win.configure(bg="#14171d")
        txt = scrolledtext.ScrolledText(win, wrap=tk.WORD, bg="#0d1117", fg="#e6edf3", font=("Consolas", 9))
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))
        txt.insert("1.0", self.agent.memory.read("all") or "(empty)")
        txt.configure(state=tk.DISABLED)

        row = ttk.Frame(win, padding=(10, 0, 10, 10))
        row.pack(fill=tk.X)
        note_var = tk.StringVar()
        ttk.Entry(row, textvariable=note_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        def add_note() -> None:
            n = note_var.get().strip()
            if not n:
                return
            self.agent.memory.append(n, scope="project")
            self.agent.refresh_system_prompt()
            note_var.set("")
            txt.configure(state=tk.NORMAL)
            txt.delete("1.0", tk.END)
            txt.insert("1.0", self.agent.memory.read("all") or "(empty)")
            txt.configure(state=tk.DISABLED)

        def clear_proj() -> None:
            self.agent.memory.clear("project")
            self.agent.refresh_system_prompt()
            txt.configure(state=tk.NORMAL)
            txt.delete("1.0", tk.END)
            txt.insert("1.0", self.agent.memory.read("all") or "(empty)")
            txt.configure(state=tk.DISABLED)

        ttk.Button(row, text="Add Project Note", style="Accent.TButton", command=add_note).pack(side=tk.LEFT)
        ttk.Button(row, text="Clear Project", command=clear_proj).pack(side=tk.LEFT, padx=(6, 0))

    def _toggle_auto(self) -> None:
        self.config.auto_approve = self.auto_var.get()

    def _clear_chat(self) -> None:
        self.agent.reset_conversation()
        self.chat_log.configure(state=tk.NORMAL)
        self.chat_log.delete("1.0", tk.END)
        self.chat_log.configure(state=tk.DISABLED)

    def _check_updates_async(self) -> None:
        self.update_btn.configure(state=tk.DISABLED, text="Checking...")

        def worker() -> None:
            info = check_for_updates()
            self.ui_queue.put(("update_checked", info))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_update_async(self) -> None:
        self.update_btn.configure(state=tk.DISABLED, text="Updating...")
        self._append_chat("Downloading update from GitHub...\n", "sys")
        self.nb.select(self.tab_chat)

        def worker() -> None:
            ok, msg = apply_update()
            self.ui_queue.put(("update_applied", (ok, msg)))

        threading.Thread(target=worker, daemon=True).start()

    def _load_active_model(self) -> None:
        self.nb.select(self.tab_chat)
        if self.config.gguf_path:
            self._load_gguf_async(Path(self.config.gguf_path))
        else:
            def worker() -> None:
                ok, msg = self.model_manager.auto_connect()
                self.ui_queue.put(("model_loaded", (ok, msg)))

            self._append_chat("Connecting to local model...\n", "sys")
            threading.Thread(target=worker, daemon=True).start()

    def _load_gguf_async(self, path: Path) -> None:
        self.nb.select(self.tab_chat)
        if self._loading_model:
            self._append_chat("A model load is already in progress...\n", "sys")
            return
        self._loading_model = True
        self._append_chat(f"Loading `{path.name}` via llama-server...\n", "sys")

        def worker() -> None:
            ok, msg = self.model_manager.load_gguf(path)
            self.ui_queue.put(("model_loaded", (ok, msg)))

        threading.Thread(target=worker, daemon=True).start()

    def _connect_ollama_async(self, model_name: str) -> None:
        self.nb.select(self.tab_chat)

        def worker() -> None:
            ok, msg = self.model_manager.connect_ollama(model_name)
            self.ui_queue.put(("model_loaded", (ok, msg)))

        threading.Thread(target=worker, daemon=True).start()

    def _unload_model(self) -> None:
        msg = self.model_manager.unload()
        self._update_status_bar()
        self._append_chat(msg + "\n", "sys")

    def _attach_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Attach Files, Images, or Screenshots",
            initialdir=str(self.workspace),
            filetypes=[
                ("All supported", "*.png *.jpg *.jpeg *.webp *.gif *.bmp *.py *.js *.ts *.tsx *.json *.md *.txt *.log *.gd *.cs *.cpp *.h *.rs *.html *.css *.yaml *.yml *.toml"),
                ("Images & Screenshots", "*.png *.jpg *.jpeg *.webp *.gif *.bmp"),
                ("All files", "*.*"),
            ],
        )
        for p in paths:
            path = Path(p)
            if path.is_file() and path not in self._attachments:
                self._attachments.append(path)
        self._refresh_attachments_bar()

    def _refresh_attachments_bar(self) -> None:
        if not self._attachments:
            self.attach_var.set("")
            self.clear_attach_btn.pack_forget()
        else:
            names = ", ".join(p.name for p in self._attachments)
            self.attach_var.set(f"Attached ({len(self._attachments)}): {names}")
            self.clear_attach_btn.pack(side=tk.RIGHT)

    def _clear_attachments(self) -> None:
        self._attachments.clear()
        self._refresh_attachments_bar()

    def _save_clipboard_image_if_any(self) -> Path | None:
        if os.name != "nt":
            return None
        attach_dir = GLOBAL_DIR / "attachments"
        attach_dir.mkdir(parents=True, exist_ok=True)
        out = attach_dir / f"clipboard_{int(time.time() * 1000)}.png"
        ps_out = str(out).replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
            "$img=[System.Windows.Forms.Clipboard]::GetImage(); "
            f"if($img){{$img.Save('{ps_out}',[System.Drawing.Imaging.ImageFormat]::Png); 'OK'}}"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=4,
                creationflags=_no_window_flags(),
            )
            if "OK" in (res.stdout or "") and out.is_file():
                return out
        except Exception:
            pass
        return None

    def _paste_clipboard_image(self) -> None:
        img_path = self._save_clipboard_image_if_any()
        if img_path:
            self._attachments.append(img_path)
            self._refresh_attachments_bar()
        else:
            messagebox.showinfo("No Image in Clipboard", "Clipboard does not contain an image/screenshot.")

    def _on_ctrl_v(self, _evt: Any) -> str | None:
        try:
            self.root.clipboard_get()
            return None  # clipboard has text; let default Entry paste handle it
        except tk.TclError:
            img_path = self._save_clipboard_image_if_any()
            if img_path:
                self._attachments.append(img_path)
                self._refresh_attachments_bar()
                return "break"
        return None

    def _try_enable_dnd(self) -> None:
        try:
            from tkinterdnd2 import DND_FILES  # type: ignore

            for widget in (self.chat_log, self.prompt_entry):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_drop_files)
        except Exception:
            pass

    def _on_drop_files(self, evt: Any) -> None:
        raw = getattr(evt, "data", "") or ""
        for p in self.root.tk.splitlist(raw):
            path = Path(p)
            if path.is_file() and path not in self._attachments:
                self._attachments.append(path)
        self._refresh_attachments_bar()

    def _history_up(self, _evt: Any) -> str:
        if not self._prompt_history:
            return "break"
        if self._history_idx == -1:
            self._history_idx = len(self._prompt_history) - 1
        elif self._history_idx > 0:
            self._history_idx -= 1
        self.prompt_entry.delete(0, tk.END)
        self.prompt_entry.insert(0, self._prompt_history[self._history_idx])
        return "break"

    def _history_down(self, _evt: Any) -> str:
        if not self._prompt_history or self._history_idx == -1:
            return "break"
        if self._history_idx < len(self._prompt_history) - 1:
            self._history_idx += 1
            self.prompt_entry.delete(0, tk.END)
            self.prompt_entry.insert(0, self._prompt_history[self._history_idx])
        else:
            self._history_idx = -1
            self.prompt_entry.delete(0, tk.END)
        return "break"

    def _copy_last_reply(self) -> None:
        if not self._last_reply:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._last_reply)
        self.activity_var.set("Copied last reply to clipboard.")

    def _build_user_payload(self, text: str) -> str | list[dict[str, Any]]:
        if not self._attachments:
            return text
        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
        text_blocks: list[str] = [text] if text else []
        image_parts: list[dict[str, Any]] = []
        for path in self._attachments:
            if path.suffix.lower() in image_exts:
                mime, _ = mimetypes.guess_type(path.name)
                mime = mime or "image/png"
                b64 = base64.b64encode(path.read_bytes()).decode("ascii")
                image_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                text_blocks.append(f"[Attached image: {path}]")
            else:
                try:
                    raw = path.read_text(encoding="utf-8", errors="replace")
                    if len(raw) > 24000:
                        raw = raw[:24000] + "\n... [truncated]"
                    text_blocks.append(f"\n--- Attached file: {path} ---\n{raw}\n--- End of {path.name} ---")
                except OSError as e:
                    text_blocks.append(f"[Could not read attached file {path}: {e}]")
        combined_text = "\n".join(text_blocks).strip() or "Please inspect the attached item(s)."
        if image_parts:
            return [{"type": "text", "text": combined_text}, *image_parts]
        return combined_text

    def _stop_generation(self) -> None:
        if not self._busy:
            return
        self.agent.request_stop()
        self._activity_text = "Stopping..."
        self.interrupt_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.DISABLED)

    def _interrupt_generation(self) -> None:
        if not self._busy:
            return
        text = self.prompt_entry.get().strip()
        if text:
            self._prompt_history.append(text)
            self._history_idx = -1
            self.prompt_entry.delete(0, tk.END)
        shown = text or "You are looping — stop repeating and try a different surgical step."
        self._stream_started = False
        self._think_started = False
        self.agent.interrupt_with_note(text)
        self._append_chat(f"\nyou (INTERRUPT)> {shown}\n", "err")
        self._activity_text = "Interrupting & redirecting..."

    def _send_prompt(self) -> None:
        text = self.prompt_entry.get().strip()
        if self._busy:
            if not text:
                return
            self._prompt_history.append(text)
            self._history_idx = -1
            self.prompt_entry.delete(0, tk.END)
            self.agent.inject_user_note(text)
            self._append_chat(f"\nyou (update)> {text}\n", "user")
            self._activity_text = "Queued update for next step..."
            return
        if not text and not self._attachments:
            return
        if not self.model_manager.is_connected():
            messagebox.showwarning("No Model Loaded", "Click 'Load Active Model' or select a model first.")
            return
        if text:
            self._prompt_history.append(text)
        self._history_idx = -1
        payload = self._build_user_payload(text)
        att_names = [p.name for p in self._attachments]
        self._clear_attachments()

        self.prompt_entry.delete(0, tk.END)
        shown = text + (f"  [+{len(att_names)} attached: {', '.join(att_names)}]" if att_names else "")
        self._append_chat(f"\nyou> {shown}\n", "user")
        self._busy = True
        self._busy_started_at = time.time()
        self._activity_text = "Sending to model..."
        self.activity_var.set("Working (0s) — Sending to model...")
        self._stream_started = False
        self._think_started = False
        self.send_btn.configure(text="Update")
        self.interrupt_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.NORMAL)

        def worker() -> None:
            try:
                reply = self.agent.run_turn(payload)
                self.ui_queue.put(("chat_done", (True, reply)))
            except Exception as e:
                self.ui_queue.put(("chat_done", (False, str(e))))

        threading.Thread(target=worker, daemon=True).start()

    def _install_cuda_llama_server(self) -> None:
        self._append_setup_log("Installing CUDA 13.5 llama-server (b13494) into ~/.localcode/llama-cuda ...")

        def worker() -> None:
            try:
                import io

                dest = GLOBAL_DIR / "llama-cuda"
                dest.mkdir(parents=True, exist_ok=True)
                urls = [
                    "https://github.com/ggml-org/llama.cpp/releases/download/b13494/llama-b13494-bin-win-cuda-13.5-x64.zip",
                    "https://github.com/ggml-org/llama.cpp/releases/download/b13494/cudart-llama-bin-win-cuda-13.5-x64.zip",
                ]
                for url in urls:
                    name = url.rsplit("/", 1)[-1]
                    self.ui_queue.put(("setup_log", f"Downloading {name}..."))
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=300) as r:
                        data = r.read()
                    self.ui_queue.put(("setup_log", f"Extracting {name}..."))
                    with zipfile.ZipFile(io.BytesIO(data)) as zf:
                        zf.extractall(dest)
                self.ui_queue.put(("setup_log", "Done! CUDA llama-server installed."))
                self.ui_queue.put(("refresh_env", None))
            except Exception as e:
                self.ui_queue.put(("setup_log", f"Install failed: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _install_ollama(self) -> None:
        self._append_setup_log("Running: winget install Ollama.Ollama ...")

        def worker() -> None:
            try:
                res = subprocess.run(
                    [
                        "winget",
                        "install",
                        "Ollama.Ollama",
                        "--accept-package-agreements",
                        "--accept-source-agreements",
                    ],
                    capture_output=True,
                    text=True,
                    creationflags=_no_window_flags(),
                )
                self.ui_queue.put(("setup_log", res.stdout or res.stderr or f"Exited {res.returncode}"))
                self.ui_queue.put(("refresh_env", None))
            except Exception as e:
                self.ui_queue.put(("setup_log", f"winget error: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _download_selected(self, set_default: bool = True) -> None:
        label = self.dl_choice_var.get()
        match = next((m for m in RECOMMENDED_MODELS if m[0] == label), None)
        if not match:
            return
        _, filename, url = match
        models_dir = get_central_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        out_path = models_dir / filename
        self._append_setup_log(f"Downloading {filename} -> {out_path} ...")

        def worker() -> None:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=600) as r, open(out_path, "wb") as f:
                    total = int(r.headers.get("Content-Length") or 0)
                    done = 0
                    last_pct = -1
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total > 0:
                            pct = int(done * 100 / total)
                            if pct >= last_pct + 10:
                                last_pct = pct
                                self.ui_queue.put(("setup_log", f"  {filename}: {pct}% ({done // (1024*1024)} MB)"))
                if set_default:
                    self.config.gguf_path = str(out_path)
                    self.config.backend = "llama_server"
                    self.config.save_global()
                    self.ui_queue.put(("setup_log", f"Downloaded & set as default: {out_path}"))
                else:
                    self.ui_queue.put(("setup_log", f"Downloaded (default unchanged): {out_path}"))
                self.ui_queue.put(("refresh_env", None))
            except Exception as e:
                self.ui_queue.put(("setup_log", f"Download error: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self) -> None:
        chat_batch: list[tuple[str, str]] = []
        term_batch: list[tuple[str, str]] = []
        act_batch: list[tuple[str, str]] = []

        def flush_batches() -> None:
            if chat_batch:
                self._append_chat_batch(chat_batch)
                chat_batch.clear()
            if term_batch:
                self._append_term_batch(term_batch)
                term_batch.clear()
            if act_batch:
                self._append_activity_batch(act_batch)
                act_batch.clear()

        deadline = time.monotonic() + 0.025
        processed = 0
        hit_limit = False
        try:
            while processed < 400 and time.monotonic() < deadline:
                try:
                    kind, payload = self.ui_queue.get_nowait()
                except queue.Empty:
                    break
                processed += 1
                try:
                    if kind == "model_loaded":
                        flush_batches()
                        ok, msg = payload
                        self._loading_model = False
                        self._update_status_bar()
                        self._load_config_form(self.config.active_model_key())
                        self._append_chat(msg + "\n", "sys" if ok else "err")
                        if not ok:
                            messagebox.showerror("Model Load Failed", msg, parent=self.root)
                    elif kind == "chat_status":
                        self._activity_text = payload
                    elif kind == "chat_think":
                        if not self._think_started:
                            self._think_started = True
                            chat_batch.append(("thinking: ", "think"))
                        chat_batch.append((payload, "think"))
                    elif kind == "chat_token":
                        if self._think_started:
                            chat_batch.append(("\n", "think"))
                            self._think_started = False
                        if not self._stream_started:
                            self._stream_started = True
                            chat_batch.append(("FreeCode> ", "assistant"))
                        chat_batch.append((payload, "assistant"))
                    elif kind == "chat_tool":
                        name, args = payload
                        if self._think_started:
                            chat_batch.append(("\n", "think"))
                            self._think_started = False
                        if self._stream_started:
                            chat_batch.append(("\n", "assistant"))
                            self._stream_started = False
                        chat_batch.append((f"  -> tool: {name}({json.dumps(args)[:240]})\n", "sys"))
                        ts = time.strftime("%H:%M:%S")
                        act_batch.append((f"[{ts}] ", "time"))
                        act_batch.append((f"{name}", "tool"))
                        act_batch.append((f" {json.dumps(args)[:180]}\n", "ok"))
                    elif kind == "chat_tool_result":
                        name, _args, res = payload
                        first_line = (res or "").splitlines()[0][:160] if res else "(empty)"
                        is_err = (
                            first_line.startswith("Error")
                            or "cancelled" in first_line.lower()
                            or "timed out" in first_line.lower()
                        )
                        act_batch.append((f"    -> {first_line}\n", "err" if is_err else "ok"))
                    elif kind == "term_event":
                        evt, data = payload
                        if evt == "start":
                            if self.config.ui_auto_open_terminal:
                                self._show_side_tab("terminal")
                            ts = time.strftime("%H:%M:%S")
                            term_batch.append((f"\n[{ts}] {data.get('cwd', '')}\n$ {data.get('cmd', '')}\n", "cmd"))
                        elif evt == "out":
                            term_batch.append((data.get("text", ""), "out"))
                        elif evt == "err":
                            term_batch.append((data.get("text", ""), "err"))
                        elif evt == "end":
                            st = data.get("status", "done")
                            secs = data.get("seconds", 0.0)
                            code = data.get("code")
                            if st == "done" and code == 0:
                                term_batch.append((f"[exit 0 in {secs:.1f}s]\n", "ok"))
                            elif st == "cancelled":
                                term_batch.append((f"[cancelled after {secs:.1f}s]\n", "warn"))
                            elif st == "timeout":
                                term_batch.append((f"[timed out after {secs:.1f}s]\n", "err"))
                            else:
                                term_batch.append((f"[exit {code} in {secs:.1f}s]\n", "err"))
                    elif kind == "confirm_action":
                        flush_batches()
                        title, preview, result, ev = payload
                        self._activity_text = f"Waiting for approval: {title}"
                        snippet = preview if len(preview) <= 800 else preview[:800] + "\n..."
                        result["ok"] = messagebox.askyesno(
                            title,
                            f"{snippet}\n\nAllow this action?",
                            parent=self.root,
                        )
                        ev.set()
                    elif kind == "ws_files_ready":
                        self._ws_all_files = payload
                        self._filter_ws_files()
                    elif kind == "chat_done":
                        flush_batches()
                        ok, body = payload
                        self._busy = False
                        self._activity_text = "Idle"
                        self.activity_var.set("Idle")
                        self.send_btn.configure(text="Send", state=tk.NORMAL)
                        self.interrupt_btn.configure(state=tk.DISABLED)
                        self.stop_btn.configure(state=tk.DISABLED)
                        self._update_status_bar()
                        if self._think_started:
                            chat_batch.append(("\n", "think"))
                            self._think_started = False
                        if ok:
                            self._last_reply = body or ""
                            if self._stream_started:
                                chat_batch.append(("\n", "assistant"))
                            elif body:
                                chat_batch.append((f"FreeCode> {body}\n", "assistant"))
                        else:
                            chat_batch.append((f"\nError: {body}\n", "err"))
                        self._stream_started = False
                        flush_batches()
                    elif kind == "setup_log":
                        self._append_setup_log(payload)
                    elif kind == "hf_status":
                        self.hf_status_var.set(payload)
                    elif kind == "hf_repos":
                        ok, data = payload
                        self.hf_repo_list.delete(0, tk.END)
                        if ok:
                            self._hf_repos = data
                            for r in data:
                                self.hf_repo_list.insert(tk.END, f"{r['id']}  (↓ {r['downloads']:,})")
                            self.hf_status_var.set(f"Found {len(data)} GGUF repositories.")
                        else:
                            self.hf_status_var.set(f"Search error: {data}")
                    elif kind == "hf_files":
                        ok, data = payload
                        self.hf_file_list.delete(0, tk.END)
                        if ok:
                            repo_id, files = data
                            self._hf_files = files
                            for item in files:
                                sz_gb = item["size_gb"]
                                fit = classify_gguf_fit(sz_gb, self._sys_vram_gb, self._sys_ram_gb)
                                self.hf_file_list.insert(tk.END, f"[{fit}]  {sz_gb:5.2f} GB  {item['label']}")
                            self.hf_status_var.set(f"{repo_id}: {len(files)} GGUF option(s).")
                        else:
                            self.hf_status_var.set(f"Repo error: {data}")
                    elif kind == "cloud_models_ready":
                        models = payload
                        if models:
                            self.cloud_model_combo.configure(values=models)
                            if not self.cloud_model_var.get().strip():
                                self.cloud_model_var.set(models[0])
                            self.cloud_status_var.set(f"Fetched {len(models)} model(s).")
                        else:
                            self.cloud_status_var.set("Could not fetch models (check URL/API key, or type model name).")
                    elif kind == "cloud_status":
                        self.cloud_status_var.set(payload)
                    elif kind == "ggufs_ready":
                        self.env_labels["models"].set(
                            f"{len(payload)} .gguf file(s) found" if payload else "None found yet"
                        )
                        self._populate_model_listbox(payload, [])
                    elif kind == "env_and_models_ready":
                        self._apply_env_and_models(*payload)
                    elif kind == "vram_update":
                        if payload is None:
                            self.vram_var.set("VRAM: no NVIDIA GPU detected")
                            self.vram_label.configure(fg="#8b949e")
                        else:
                            used_gb, total_gb, util = payload
                            pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
                            spilling = pct >= 92.0 or (self._busy and pct >= 88.0 and util <= 20)
                            if spilling:
                                self.vram_var.set(
                                    f"WARNING: VRAM {used_gb:.1f} / {total_gb:.1f} GB ({pct:.0f}%) | GPU {util}% — "
                                    "possible RAM spillover / slowdown! Lower ctx_size or use a smaller quant."
                                )
                                self.vram_label.configure(fg="#ff7b72")
                            elif pct >= 80.0:
                                self.vram_var.set(f"VRAM: {used_gb:.1f} / {total_gb:.1f} GB ({pct:.0f}%) | GPU: {util}%")
                                self.vram_label.configure(fg="#d29922")
                            else:
                                self.vram_var.set(f"VRAM: {used_gb:.1f} / {total_gb:.1f} GB ({pct:.0f}%) | GPU: {util}%")
                                self.vram_label.configure(fg="#7ee787")
                    elif kind == "update_checked":
                        info: UpdateInfo = payload
                        self.update_btn.configure(state=tk.NORMAL, text="Check for Updates")
                        if info.error:
                            messagebox.showerror("Update Check Failed", info.error, parent=self.root)
                        elif not info.available:
                            sha_note = f" ({info.local_sha})" if info.local_sha else ""
                            messagebox.showinfo(
                                "Up to Date",
                                f"FreeCode v{__version__}{sha_note} is up to date.",
                                parent=self.root,
                            )
                        else:
                            details = info.summary or f"{info.local_sha} -> {info.remote_sha}"
                            if info.is_git_repo:
                                if messagebox.askyesno(
                                    "Update Available",
                                    f"{info.behind_count} new update(s) available:\n\n{details}\n\n"
                                    "Download update and restart FreeCode now?",
                                    parent=self.root,
                                ):
                                    self._apply_update_async()
                            else:
                                messagebox.showinfo(
                                    "Update Available",
                                    f"New update available:\n\n{details}\n\n"
                                    "Download the latest version from GitHub (non-git install).",
                                    parent=self.root,
                                )
                    elif kind == "update_applied":
                        ok, msg = payload
                        self.update_btn.configure(state=tk.NORMAL, text="Check for Updates")
                        if ok:
                            self._append_chat(f"Update complete:\n{msg}\nRestarting FreeCode...\n", "sys")
                            try:
                                spawn_restart(self.workspace)
                                self._on_close()
                            except Exception as exc:
                                messagebox.showinfo(
                                    "Update Complete",
                                    f"Update installed:\n{msg}\n\nPlease restart FreeCode manually ({exc}).",
                                    parent=self.root,
                                )
                        else:
                            self._append_chat(f"\n{msg}\n", "err")
                            messagebox.showerror("Update Failed", msg, parent=self.root)
                    elif kind == "refresh_env":
                        self._refresh_env_and_models_async()
                except Exception as exc:
                    chat_batch.append((f"\n[UI error handling '{kind}': {exc}]\n", "err"))
            else:
                hit_limit = not self.ui_queue.empty()
        finally:
            try:
                flush_batches()
            except Exception:
                pass
            if self._busy:
                elapsed = int(time.time() - self._busy_started_at)
                self.activity_var.set(f"Working ({elapsed}s) — {self._activity_text}")
            try:
                if self.root.winfo_exists():
                    self.root.after(16 if hit_limit else 50, self._poll_queue)
            except tk.TclError:
                pass

    def _on_close(self) -> None:
        if self.config.auto_unload_on_exit:
            self.model_manager.unload()
        self.root.destroy()


def main(workspace: Path | None = None) -> int:
    import sys as _sys

    ws = workspace
    if ws is None and len(_sys.argv) > 1:
        cand = Path(_sys.argv[1])
        if cand.exists():
            ws = cand
    root = tk.Tk()
    LocalCodeGUI(root, ws or Path.cwd())
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
