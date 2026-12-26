"""Model discovery, llama-server/Ollama lifecycle, VRAM unloading, and OpenAI-compatible chat client."""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import psutil

from .config import Config, GLOBAL_DIR, get_central_models_dir


DEFAULT_GGUF_DIRS = [
    get_central_models_dir(),
    Path.home() / ".lmstudio" / "models",
    Path.home() / ".cache" / "huggingface",
    Path.home() / "models",
    Path.home() / "Downloads",
]


class GenerationCancelled(RuntimeError):
    """Raised when the user cancels an active model generation."""


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def find_gguf_files(extra_dirs: list[str] | None = None, workspace: Path | None = None) -> list[Path]:
    """Scan common local directories for .gguf model files (excluding mmproj)."""
    search_dirs: list[Path] = list(DEFAULT_GGUF_DIRS)
    if workspace:
        search_dirs.append(workspace / "models")
    for d in extra_dirs or []:
        search_dirs.append(Path(d).expanduser())

    found: list[Path] = []
    seen: set[Path] = set()
    for root in search_dirs:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob("*.gguf"):
                low = p.name.lower()
                if "mmproj" in low:
                    continue
                # Skip secondary split shards (e.g. -00002-of-00002.gguf) when part 1 exists
                m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", low)
                if m_split and m_split.group(1) != "00001":
                    part1 = p.with_name(re.sub(r"-(\d{5})-of-(\d{5}\.gguf)$", r"-00001-of-\2", p.name, flags=re.I))
                    if part1.is_file():
                        continue
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
        except OSError:
            continue
    return sorted(found, key=lambda p: p.name.lower())


def list_ollama_models(base_url: str = "http://127.0.0.1:11434") -> list[dict[str, Any]]:
    """Query local Ollama daemon for installed models."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=0.6)
        if resp.status_code == 200:
            return resp.json().get("models", [])
    except Exception:
        pass
    return []


CLOUD_PRESETS: dict[str, dict[str, str]] = {
    "OpenAI": {
        "backend": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1",
    },
    "Google Gemini": {
        "backend": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-pro",
    },
    "Anthropic (Claude)": {
        "backend": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-4-20250514",
    },
    "OpenRouter": {
        "backend": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "anthropic/claude-sonnet-4",
    },
    "DeepSeek": {
        "backend": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
    },
    "Groq": {
        "backend": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
}


def probe_openai_models(base_url: str, api_key: str = "local") -> list[str]:
    """Probe an OpenAI-compatible /v1/models endpoint."""
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        timeout = 6.0 if base_url.lower().startswith("https://") else 2.0
        resp = httpx.get(f"{base_url.rstrip('/')}/models", headers=headers, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            return [m.get("id", "") for m in data if m.get("id")]
    except Exception:
        pass
    return []


def parse_fallback_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract <tool_call>{...}</tool_call> or ```tool_call ...``` blocks if a local model
    emits text-based tool calls instead of native OpenAI tool_calls."""
    calls: list[dict[str, Any]] = []
    cleaned = text

    patterns = [
        re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL),
        re.compile(r"```(?:tool_call|json)\s*(\{\s*\"name\"\s*:.*?\})\s*```", re.DOTALL),
    ]
    for pat in patterns:
        for idx, match in enumerate(pat.finditer(cleaned)):
            raw_json = match.group(1)
            try:
                obj = json.loads(raw_json)
                name = obj.get("name")
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, dict):
                    args_str = json.dumps(args)
                else:
                    args_str = str(args)
                if name:
                    calls.append(
                        {
                            "id": f"call_fallback_{len(calls) + idx}",
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
            except json.JSONDecodeError:
                continue
        if calls:
            cleaned = pat.sub("", cleaned).strip()
            break

    return cleaned, calls


class ModelManager:
    """Manages local model loading, VRAM lifecycle, and chat completion requests."""

    def __init__(self, config: Config, workspace: Path) -> None:
        self.config = config
        self.workspace = workspace
        self.active_backend: str = ""
        self.active_model: str = ""
        self.active_base_url: str = ""
        self._native_tools_disabled: bool = False
        self._llama_proc: Optional[subprocess.Popen[bytes]] = None
        self._atexit_registered = False

    def _register_cleanup(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.cleanup_on_exit)
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    signal.signal(sig, lambda *_: self.cleanup_on_exit())
                except Exception:
                    pass
            if os.name == "nt":
                try:
                    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)
                    def _ctrl_handler(ctrl_type: int) -> bool:
                        if ctrl_type in (0, 1, 2, 5, 6):  # CTRL_C, CTRL_BREAK, CLOSE, LOGOFF, SHUTDOWN
                            self.cleanup_on_exit()
                        return False
                    self._win_ctrl_handler = _ctrl_handler
                    ctypes.windll.kernel32.SetConsoleCtrlHandler(_ctrl_handler, True)
                except Exception:
                    pass
            self._atexit_registered = True

    def _cleanup_stale_pidfile(self) -> None:
        pid_file = GLOBAL_DIR / "llama_server.pid"
        if not pid_file.is_file():
            return
        try:
            old_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if psutil.pid_exists(old_pid):
                p = psutil.Process(old_pid)
                if "llama-server" in p.name().lower():
                    p.terminate()
                    p.wait(timeout=4)
        except Exception:
            pass
        try:
            pid_file.unlink(missing_ok=True)
        except Exception:
            pass

    def _write_pidfile(self, pid: int) -> None:
        try:
            GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
            (GLOBAL_DIR / "llama_server.pid").write_text(str(pid), encoding="utf-8")
        except Exception:
            pass

    def cleanup_on_exit(self) -> None:
        if self.config.auto_unload_on_exit:
            self.unload()

    def is_connected(self) -> bool:
        return bool(self.active_base_url and self.active_model)

    def status_summary(self) -> dict[str, Any]:
        proc_mem_mb = 0.0
        if self._llama_proc and self._llama_proc.poll() is None:
            try:
                p = psutil.Process(self._llama_proc.pid)
                proc_mem_mb = p.memory_info().rss / (1024 * 1024)
            except Exception:
                pass
        return {
            "backend": self.active_backend or "none",
            "model": self.active_model or "none",
            "base_url": self.active_base_url or "none",
            "ctx_size": self.config.ctx_size,
            "gpu_layers": self.config.gpu_layers,
            "managed_pid": self._llama_proc.pid if (self._llama_proc and self._llama_proc.poll() is None) else None,
            "ram_mb": round(proc_mem_mb, 1),
        }

    def auto_connect(self) -> tuple[bool, str]:
        """Connect to the best available local model backend based on config."""
        backend = self.config.backend.lower()

        if backend == "llama_server" or self.config.gguf_path:
            if not self.config.gguf_path:
                ggufs = find_gguf_files(self.config.extra_model_dirs, self.workspace)
                if ggufs:
                    return self.load_gguf(ggufs[0])
                return False, "No .gguf file specified or found."
            return self.load_gguf(Path(self.config.gguf_path))

        if backend == "ollama":
            return self.connect_ollama(self.config.model or None)

        if backend == "openai":
            return self.connect_openai(self.config.base_url, self.config.model or None)

        if backend == "anthropic":
            return self.connect_anthropic(
                self.config.base_url or CLOUD_PRESETS["Anthropic (Claude)"]["base_url"],
                self.config.model or CLOUD_PRESETS["Anthropic (Claude)"]["model"],
            )

        # Auto-detection order:
        # 1. Existing OpenAI-compatible server on configured base_url (e.g., 8080/8089)
        for url in (self.config.base_url, f"http://127.0.0.1:{self.config.llama_server_port}/v1", "http://127.0.0.1:1234/v1"):
            models = probe_openai_models(url, self.config.api_key)
            if models:
                chosen = self.config.model if (self.config.model in models) else models[0]
                self.active_backend = "openai"
                self.active_base_url = url.rstrip("/")
                self.active_model = chosen
                return True, f"Connected to local server at {self.active_base_url} ({chosen})"

        # 2. Ollama daemon
        ollama_models = list_ollama_models()
        if ollama_models:
            return self.connect_ollama(self.config.model or ollama_models[0]["name"])

        # 3. Local GGUF + llama-server
        ggufs = find_gguf_files(self.config.extra_model_dirs, self.workspace)
        if ggufs and shutil.which("llama-server"):
            return self.load_gguf(ggufs[0])

        return False, (
            "No running model server or local .gguf model found. "
            "Use `/model <path-to.gguf>` or `/model <ollama-model>` to load one."
        )

    def connect_ollama(self, model_name: str | None = None) -> tuple[bool, str]:
        models = list_ollama_models()
        names = [m["name"] for m in models]
        if not names:
            return False, "Ollama is not running or has no pulled models. Try `ollama pull qwen2.5-coder:7b`."
        chosen = model_name if (model_name and model_name in names) else (model_name or names[0])
        self.unload()
        self.config.apply_model_settings(chosen)
        self.config.model = chosen
        self.config.gguf_path = ""
        self.active_backend = "ollama"
        self.active_base_url = "http://127.0.0.1:11434/v1"
        self.active_model = chosen
        self._native_tools_disabled = False
        self._register_cleanup()
        return True, f"Connected to Ollama model `{chosen}` (ctx={self.config.ctx_size})."

    def connect_openai(
        self, base_url: str, model_name: str | None = None, api_key: str | None = None
    ) -> tuple[bool, str]:
        url = base_url.rstrip("/")
        key = api_key if api_key is not None else self.config.api_key
        models = probe_openai_models(url, key)
        if not models and not model_name:
            return False, f"No models responded at {url}/models. Check the URL, API key, or enter a model name manually."
        chosen = model_name or models[0]
        self.unload()
        self.config.apply_model_settings(chosen)
        self.config.model = chosen
        self.config.base_url = url
        self.config.backend = "openai"
        if api_key is not None:
            self.config.api_key = key
        self.config.gguf_path = ""
        self.active_backend = "openai"
        self.active_base_url = url
        self.active_model = chosen
        self._native_tools_disabled = False
        return True, f"Connected to {url} using `{chosen}`."

    def connect_anthropic(
        self, base_url: str, model_name: str, api_key: str | None = None
    ) -> tuple[bool, str]:
        url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        key = (api_key if api_key is not None else self.config.api_key).strip()
        if not key or key == "local":
            return False, "Anthropic requires a valid API key (starts with sk-ant-)."
        chosen = (model_name or "claude-sonnet-4-20250514").strip()
        self.unload()
        self.config.apply_model_settings(chosen)
        self.config.model = chosen
        self.config.base_url = url
        self.config.backend = "anthropic"
        self.config.api_key = key
        self.config.gguf_path = ""
        self.active_backend = "anthropic"
        self.active_base_url = url
        self.active_model = chosen
        self._native_tools_disabled = False
        return True, f"Connected to Anthropic ({url}) using `{chosen}`."

    def load_gguf(self, gguf_path: Path) -> tuple[bool, str]:
        """Launch llama-server with the specified GGUF model and wait until healthy."""
        gguf_path = gguf_path.expanduser().resolve()
        if not gguf_path.is_file():
            return False, f"GGUF file not found: {gguf_path}"

        m_split = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", gguf_path.name, re.I)
        if m_split and m_split.group(1) != "00001":
            part1 = gguf_path.with_name(
                re.sub(r"-(\d{5})-of-(\d{5}\.gguf)$", r"-00001-of-\2", gguf_path.name, flags=re.I)
            )
            if part1.is_file():
                gguf_path = part1
            else:
                return (
                    False,
                    f"`{gguf_path.name}` is split part {int(m_split.group(1))} of {int(m_split.group(2))}. "
                    f"Missing part 1 (`{part1.name}`): all split files must be in the same folder and loaded from part 1.",
                )

        cuda_bin = GLOBAL_DIR / "llama-cuda" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        llama_bin = str(cuda_bin) if cuda_bin.is_file() else shutil.which("llama-server")
        if not llama_bin:
            return False, "llama-server executable not found on PATH."

        self.unload()
        self._cleanup_stale_pidfile()
        self.config.apply_model_settings(gguf_path.name)
        port = self.config.llama_server_port
        # Kill any orphaned llama-server still holding this port
        for p in psutil.process_iter(["pid", "name"]):
            try:
                if "llama-server" in (p.info.get("name") or "").lower():
                    for conn in p.net_connections(kind="inet"):
                        if conn.laddr and conn.laddr.port == port:
                            p.terminate()
                            p.wait(timeout=4)
                            break
            except (psutil.Error, OSError):
                pass
        cmd = [
            llama_bin,
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx-size", str(self.config.ctx_size),
            "--n-gpu-layers", str(self.config.gpu_layers),
            "-fa", "on",
            "--jinja",
            "--min-p", "0.05",
            "--dry-multiplier", "0.4",
            "--dry-base", "1.75",
            "--dry-allowed-length", "6",
            "--dry-penalty-last-n", "512",
        ]
        kv_type = (getattr(self.config, "kv_cache_type", "") or "").strip().lower()
        if kv_type and kv_type != "f16":
            cmd.extend(["--cache-type-k", kv_type, "--cache-type-v", kv_type])
        if "qwen4" in gguf_path.name.lower():
            cmd.extend(["-ot", "per_layer_token_embd=CPU"])
        if self.config.threads > 0:
            cmd.extend(["--threads", str(self.config.threads)])

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW

        # Send server logs to a file. A PIPE that nobody drains fills up (~64 KB) and
        # silently freezes llama-server after a request or two.
        GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
        log_path = GLOBAL_DIR / "llama_server.log"
        log_fh = open(log_path, "wb")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        finally:
            log_fh.close()
        self._llama_proc = proc
        self._write_pidfile(proc.pid)
        self._register_cleanup()

        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.time() + 120.0
        while time.time() < deadline:
            if self._llama_proc is not proc:
                return False, "Model load cancelled (superseded by another load or unload)."
            if proc.poll() is not None:
                err = ""
                try:
                    err = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                except OSError:
                    pass
                if self._llama_proc is proc:
                    self._llama_proc = None
                return False, f"llama-server exited unexpectedly (full log: {log_path}):\n{err}"
            try:
                r = httpx.get(health_url, timeout=1.5)
                if r.status_code == 200:
                    self.active_backend = "llama_server"
                    self.active_base_url = f"http://127.0.0.1:{port}/v1"
                    self.active_model = gguf_path.name
                    self._native_tools_disabled = False
                    self.config.gguf_path = str(gguf_path)
                    return True, (
                        f"Loaded `{gguf_path.name}` via llama-server "
                        f"(port={port}, ctx={self.config.ctx_size}, ngl={self.config.gpu_layers})."
                    )
            except Exception:
                pass
            time.sleep(0.5)

        self.unload()
        return False, "Timed out waiting for llama-server /health to become ready."

    def unload(self) -> str:
        """Unload active model and free VRAM/RAM."""
        msg = "No active managed model to unload."
        if self._llama_proc is not None:
            pid = self._llama_proc.pid
            try:
                if self._llama_proc.poll() is None:
                    self._llama_proc.terminate()
                    try:
                        self._llama_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._llama_proc.kill()
                msg = f"Stopped managed llama-server (PID {pid}) and freed VRAM."
            except Exception as e:
                msg = f"Error stopping llama-server: {e}"
            finally:
                self._llama_proc = None
                try:
                    (GLOBAL_DIR / "llama_server.pid").unlink(missing_ok=True)
                except Exception:
                    pass

        elif self.active_backend == "ollama" and self.active_model:
            try:
                httpx.post(
                    "http://127.0.0.1:11434/api/generate",
                    json={"model": self.active_model, "keep_alive": 0},
                    timeout=3.0,
                )
                msg = f"Requested Ollama to unload `{self.active_model}` from VRAM."
            except Exception as e:
                msg = f"Could not unload Ollama model: {e}"

        self.active_backend = ""
        self.active_model = ""
        self.active_base_url = ""
        return msg

    @staticmethod
    def _prepare_messages(
        messages: list[dict[str, Any]],
        fallback_tools: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Normalize messages for strict Jinja templates (merge consecutive user turns; optionally inline tools)."""
        prepared: list[dict[str, Any]] = []
        for idx, m in enumerate(messages):
            role = m.get("role", "user")
            content = m.get("content")
            if fallback_tools is not None:
                if role == "tool":
                    role = "user"
                    tname = m.get("name", "tool")
                    content = f"[Tool result from {tname}]:\n{content or ''}"
                elif role == "assistant" and m.get("tool_calls"):
                    calls_txt = "\n".join(
                        f"<tool_call>{json.dumps({'name': tc.get('function', {}).get('name', ''), 'arguments': json.loads(tc.get('function', {}).get('arguments', '{}')) if isinstance(tc.get('function', {}).get('arguments'), str) else tc.get('function', {}).get('arguments', {})})}</tool_call>"
                        for tc in m["tool_calls"]
                    )
                    content = f"{content or ''}\n{calls_txt}".strip()

            msg: dict[str, Any] = {"role": role, "content": content if content is not None else ""}
            if fallback_tools is None and m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
            if fallback_tools is None and m.get("tool_call_id"):
                msg["tool_call_id"] = m["tool_call_id"]
            if fallback_tools is None and m.get("name"):
                msg["name"] = m["name"]

            if idx == 0 and role == "system" and fallback_tools:
                tool_lines = [
                    f"- {t['function']['name']}: {t['function'].get('description', '')} "
                    f"params={json.dumps(t['function'].get('parameters', {}).get('required', []))}"
                    for t in fallback_tools
                    if "function" in t
                ]
                msg["content"] = (
                    f"{msg['content']}\n\n"
                    "To call a tool, output:\n"
                    "<tool_call>{\"name\": \"tool_name\", \"arguments\": {...}}</tool_call>\n"
                    "Available tools:\n" + "\n".join(tool_lines)
                )

            # Strict Jinja templates (e.g. Mistral/Devstral) forbid `tool` followed directly by `user`
            if prepared and prepared[-1]["role"] == "tool" and msg["role"] == "user":
                prepared.append({"role": "assistant", "content": "Acknowledged. Waiting for your instruction."})

            # Merge consecutive user messages (including mixed str + multimodal list) so strict templates accept them
            if prepared and prepared[-1]["role"] == "user" and msg["role"] == "user":
                prev_c = prepared[-1]["content"]
                new_c = msg["content"]
                if isinstance(prev_c, str) and isinstance(new_c, str):
                    prepared[-1]["content"] = f"{prev_c}\n\n{new_c}" if prev_c else new_c
                else:
                    prev_list = (
                        list(prev_c)
                        if isinstance(prev_c, list)
                        else ([{"type": "text", "text": str(prev_c)}] if prev_c else [])
                    )
                    new_list = (
                        list(new_c)
                        if isinstance(new_c, list)
                        else ([{"type": "text", "text": str(new_c)}] if new_c else [])
                    )
                    prepared[-1]["content"] = prev_list + new_list
            else:
                prepared.append(msg)
        return prepared

    def _anthropic_chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ChatResponse:
        """Send a streaming chat completion to Anthropic's native /v1/messages endpoint."""
        system_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []

        for m in messages:
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "system":
                if isinstance(content, str) and content.strip():
                    system_parts.append(content)
                continue
            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", "call_0"),
                    "content": content if isinstance(content, str) else json.dumps(content),
                }
                if anth_msgs and anth_msgs[-1]["role"] == "user" and isinstance(anth_msgs[-1]["content"], list):
                    anth_msgs[-1]["content"].append(block)
                else:
                    anth_msgs.append({"role": "user", "content": [block]})
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if isinstance(content, str) and content:
                    blocks.append({"type": "text", "text": content})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except json.JSONDecodeError:
                        parsed_args = {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.get("id", "call_0"),
                            "name": fn.get("name", ""),
                            "input": parsed_args if isinstance(parsed_args, dict) else {},
                        }
                    )
                if blocks:
                    anth_msgs.append({"role": "assistant", "content": blocks})
                continue
            # user message (text or multimodal content list)
            if isinstance(content, list):
                user_blocks: list[dict[str, Any]] = []
                for part in content:
                    if part.get("type") == "text":
                        user_blocks.append({"type": "text", "text": part.get("text", "")})
                    elif part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url", "")
                        if url.startswith("data:") and ";base64," in url:
                            header, b64 = url.split(";base64,", 1)
                            media_type = header[5:] or "image/png"
                            user_blocks.append(
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": media_type, "data": b64},
                                }
                            )
                anth_msgs.append({"role": "user", "content": user_blocks or ""})
            else:
                if anth_msgs and anth_msgs[-1]["role"] == "user" and isinstance(anth_msgs[-1]["content"], str):
                    anth_msgs[-1]["content"] += "\n\n" + str(content)
                else:
                    anth_msgs.append({"role": "user", "content": str(content)})

        payload: dict[str, Any] = {
            "model": self.active_model,
            "max_tokens": min(int(self.config.max_tokens or 4096), 8192),
            "messages": anth_msgs,
            "stream": True,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
                if t.get("type") == "function" and "function" in t
            ]

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
        }
        url = f"{self.active_base_url.rstrip('/')}/messages"
        content_parts: list[str] = []
        tool_blocks: dict[int, dict[str, Any]] = {}
        prompt_tokens = 0
        completion_tokens = 0

        with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
            with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Anthropic API error {resp.status_code}: {body[:500]}")

                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise GenerationCancelled("Stopped by user.")
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    etype = evt.get("type")
                    if etype == "message_start":
                        u = (evt.get("message") or {}).get("usage") or {}
                        prompt_tokens = int(u.get("input_tokens") or 0)
                    elif etype == "content_block_start":
                        idx = int(evt.get("index", 0))
                        cb = evt.get("content_block") or {}
                        if cb.get("type") == "tool_use":
                            tool_blocks[idx] = {
                                "id": cb.get("id", f"call_{idx}"),
                                "name": cb.get("name", ""),
                                "args_parts": [],
                            }
                    elif etype == "content_block_delta":
                        idx = int(evt.get("index", 0))
                        delta = evt.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            txt = delta.get("text", "")
                            if txt:
                                content_parts.append(txt)
                                if on_token:
                                    on_token(txt)
                        elif delta.get("type") == "input_json_delta" and idx in tool_blocks:
                            tool_blocks[idx]["args_parts"].append(delta.get("partial_json", ""))
                    elif etype == "message_delta":
                        u = evt.get("usage") or {}
                        completion_tokens = int(u.get("output_tokens") or completion_tokens)

        tool_calls = [
            {
                "id": tb["id"],
                "type": "function",
                "function": {
                    "name": tb["name"],
                    "arguments": "".join(tb["args_parts"]) or "{}",
                },
            }
            for _, tb in sorted(tool_blocks.items())
        ]
        return ChatResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ChatResponse:
        """Send a streaming chat completion request to the active model."""
        if not self.is_connected():
            raise RuntimeError("No model connected. Run /model to load or select a model.")

        if self.active_backend == "anthropic":
            return self._anthropic_chat_completion(
                messages, tools=tools, on_token=on_token, cancel_event=cancel_event
            )

        use_native_tools = bool(tools) and not self._native_tools_disabled
        req_messages = self._prepare_messages(
            messages,
            fallback_tools=tools if (tools and not use_native_tools) else None,
        )

        payload: dict[str, Any] = {
            "model": self.active_model,
            "messages": req_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }
        if use_native_tools and tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        if self.active_backend == "ollama":
            payload["options"] = {"num_ctx": self.config.ctx_size}

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        url = f"{self.active_base_url}/chat/completions"
        content_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, Any]] = {}
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
            with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    if (
                        use_native_tools
                        and resp.status_code in (400, 500)
                        and (
                            "Unable to generate parser for this template" in body
                            or "Automatic parser generation failed" in body
                            or "Jinja Exception" in body
                            or "roles must alternate" in body
                        )
                    ):
                        self._native_tools_disabled = True
                        return self.chat_completion(
                            messages,
                            tools=tools,
                            on_token=on_token,
                            on_reasoning=on_reasoning,
                            cancel_event=cancel_event,
                        )
                    raise RuntimeError(f"Model server error {resp.status_code}: {body[:500]}")

                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise GenerationCancelled("Stopped by user.")
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
                        total_tokens = usage.get("total_tokens", total_tokens)

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    if delta.get("reasoning_content"):
                        rtok = delta["reasoning_content"]
                        if on_reasoning:
                            on_reasoning(rtok)

                    if delta.get("content"):
                        tok = delta["content"]
                        content_parts.append(tok)
                        if on_token:
                            on_token(tok)

                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        entry = tool_call_acc.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

        full_content = "".join(content_parts)
        tool_calls = [tool_call_acc[k] for k in sorted(tool_call_acc.keys())]

        if not tool_calls and full_content:
            cleaned, fallback_calls = parse_fallback_tool_calls(full_content)
            if fallback_calls:
                full_content = cleaned
                tool_calls = fallback_calls

        return ChatResponse(
            content=full_content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
