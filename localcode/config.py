"""Configuration management for localcode."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


GLOBAL_DIR = Path.home() / ".localcode"
GLOBAL_CONFIG_PATH = GLOBAL_DIR / "config.json"


def get_central_models_dir() -> Path:
    """Return the single shared FreeCode models directory (install_dir/models or ~/.localcode/models)."""
    pkg_models = Path(__file__).resolve().parent.parent / "models"
    if pkg_models.is_dir() or (pkg_models.parent / "pyproject.toml").is_file():
        return pkg_models
    return GLOBAL_DIR / "models"

MODEL_OVERRIDABLE_FIELDS: dict[str, type] = {
    "ctx_size": int,
    "kv_cache_type": str,
    "gpu_layers": int,
    "threads": int,
    "temperature": float,
    "max_tokens": int,
    "compact_threshold": float,
    "keep_recent_turns": int,
    "max_tool_output_chars": int,
    "max_agent_steps": int,
    "llama_server_port": int,
    "backend": str,
    "base_url": str,
}


def canonical_model_key(model_id: str) -> str:
    """Normalize a GGUF path or model name into a stable per-model config key."""
    s = (model_id or "").strip().strip('"').strip("'")
    if not s:
        return ""
    if s.lower().endswith(".gguf") or "\\" in s or "/" in s:
        # Preserve Ollama-style "owner/model" if not a filesystem path
        if not s.lower().endswith(".gguf") and not Path(s).drive and not s.startswith(("/", ".", "~")):
            return s
        return Path(s).name
    return s


def _parse_typed_value(raw: str, target_type: type) -> Any:
    if target_type is bool:
        v = raw.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Expected boolean (true/false/on/off), got {raw!r}")
    if target_type is int:
        return int(raw.strip())
    if target_type is float:
        return float(raw.strip())
    return raw.strip()


@dataclass
class Config:
    # Backend: "auto" | "llama_server" | "ollama" | "openai"
    backend: str = "auto"
    model: str = ""
    gguf_path: str = ""
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local"

    # llama-server / model resource settings
    llama_server_port: int = 8089
    ctx_size: int = 32768
    kv_cache_type: str = "q8_0"  # "q8_0" (half VRAM) | "f16" | "q4_0"
    gpu_layers: int = -1  # -1 = offload all layers to GPU
    threads: int = 0      # 0 = auto
    temperature: float = 0.2
    max_tokens: int = 8192

    # Memory management
    compact_threshold: float = 0.82  # trigger compaction at 82% of available prompt budget
    keep_recent_turns: int = 3       # keep last N user/assistant turns uncompacted
    max_tool_output_chars: int = 40000
    auto_unload_on_exit: bool = True

    # Safety & UX
    auto_approve: bool = False
    max_agent_steps: int = 50
    extra_model_dirs: list[str] = field(default_factory=list)

    # Per-model overrides: { "<model_key>": { "ctx_size": 16384, ... } }
    model_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    recent_workspaces: list[str] = field(default_factory=list)

    # GUI layout preferences
    ui_side_visible: bool = True        # show the right-hand side panel (Files / Terminal / Activity)
    ui_side_tab: str = "terminal"       # which tab is active: "files" | "terminal" | "activity"
    ui_auto_open_terminal: bool = False  # pop the panel open when the model runs a command

    def __post_init__(self) -> None:
        self._base_defaults: dict[str, Any] = {
            k: getattr(self, k) for k in MODEL_OVERRIDABLE_FIELDS
        }
        self._cli_overrides: dict[str, Any] = {}

    @classmethod
    def load(cls, workspace: Path) -> "Config":
        """Load global config, then overlay project-local .localcode/config.json."""
        data: dict[str, Any] = {}
        merged_model_configs: dict[str, dict[str, Any]] = {}
        for path in (GLOBAL_CONFIG_PATH, workspace / ".localcode" / "config.json"):
            if path.is_file():
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        mc = loaded.get("model_configs")
                        if isinstance(mc, dict):
                            for mk, mv in mc.items():
                                if isinstance(mv, dict):
                                    merged_model_configs.setdefault(mk, {}).update(mv)
                        data.update(loaded)
                except (OSError, json.JSONDecodeError):
                    pass

        if merged_model_configs:
            data["model_configs"] = merged_model_configs

        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg._base_defaults = {k: getattr(cfg, k) for k in MODEL_OVERRIDABLE_FIELDS}
        return cfg

    def active_model_key(self) -> str:
        return canonical_model_key(self.gguf_path or self.model)

    def resolve_model_key(self, query: str) -> str:
        """Resolve a model name, path, or partial substring to a canonical key."""
        q = (query or "").strip().strip('"').strip("'")
        if not q:
            return self.active_model_key()
        exact = canonical_model_key(q)
        if exact in self.model_configs:
            return exact
        ql = q.lower()
        for k in self.model_configs:
            if ql in k.lower():
                return k
        return exact

    def get_effective_model_settings(self, model_id: str | None = None) -> dict[str, tuple[Any, str]]:
        """Return { field: (value, source) } for the given or active model."""
        key = canonical_model_key(model_id) if model_id else self.active_model_key()
        overrides = self.model_configs.get(key, {})
        result: dict[str, tuple[Any, str]] = {}
        for k in MODEL_OVERRIDABLE_FIELDS:
            if k in self._cli_overrides:
                result[k] = (self._cli_overrides[k], "cli")
            elif k in overrides:
                result[k] = (overrides[k], "model")
            else:
                result[k] = (self._base_defaults.get(k, getattr(self, k)), "default")
        return result

    def apply_model_settings(self, model_id: str) -> None:
        """Apply base defaults -> per-model overrides -> CLI overrides onto this Config."""
        key = canonical_model_key(model_id)
        overrides = self.model_configs.get(key, {})
        for k, typ in MODEL_OVERRIDABLE_FIELDS.items():
            val = self._base_defaults.get(k, getattr(self, k))
            if k in overrides:
                try:
                    val = typ(overrides[k])
                except (TypeError, ValueError):
                    pass
            if k in self._cli_overrides:
                val = self._cli_overrides[k]
            setattr(self, k, val)

    def set_model_setting(self, model_id: str, key: str, raw_value: str) -> tuple[bool, str]:
        """Set and persist a per-model setting in global config.json."""
        k = key.strip()
        if k not in MODEL_OVERRIDABLE_FIELDS:
            allowed = ", ".join(sorted(MODEL_OVERRIDABLE_FIELDS))
            return False, f"Unknown model setting `{k}`. Available: {allowed}"
        mkey = canonical_model_key(model_id)
        if not mkey:
            return False, "No model specified or active."
        try:
            val = _parse_typed_value(raw_value, MODEL_OVERRIDABLE_FIELDS[k])
        except ValueError as e:
            return False, str(e)

        self.model_configs.setdefault(mkey, {})[k] = val
        if mkey == self.active_model_key():
            self._cli_overrides.pop(k, None)
            setattr(self, k, val)
        self.save_global()
        return True, f"Saved `{k} = {val}` for `{mkey}`."

    def reset_model_settings(self, model_id: str, key: str | None = None) -> tuple[bool, str]:
        """Remove one or all per-model overrides and persist."""
        mkey = canonical_model_key(model_id)
        if mkey not in self.model_configs:
            return False, f"No saved overrides for `{mkey}`."
        if key:
            k = key.strip()
            if k not in self.model_configs[mkey]:
                return False, f"`{mkey}` has no override for `{k}`."
            del self.model_configs[mkey][k]
            if not self.model_configs[mkey]:
                del self.model_configs[mkey]
            if mkey == self.active_model_key():
                self.apply_model_settings(mkey)
            self.save_global()
            return True, f"Reset `{k}` for `{mkey}` to default."

        del self.model_configs[mkey]
        if mkey == self.active_model_key():
            self.apply_model_settings(mkey)
        self.save_global()
        return True, f"Cleared all saved overrides for `{mkey}`."

    def record_workspace(self, workspace: Path) -> None:
        """Add workspace to recent_workspaces (MRU, max 12) and persist."""
        ws_str = str(workspace.resolve())
        updated = [ws_str] + [w for w in self.recent_workspaces if w.lower() != ws_str.lower()]
        self.recent_workspaces = updated[:12]
        self.save_global()

    def _serialize_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for k, base_val in self._base_defaults.items():
            payload[k] = base_val
        return payload

    def save_global(self) -> None:
        GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
        GLOBAL_CONFIG_PATH.write_text(
            json.dumps(self._serialize_dict(), indent=2), encoding="utf-8"
        )

    def save_project(self, workspace: Path) -> None:
        proj_dir = workspace / ".localcode"
        proj_dir.mkdir(parents=True, exist_ok=True)
        (proj_dir / "config.json").write_text(
            json.dumps(self._serialize_dict(), indent=2), encoding="utf-8"
        )
