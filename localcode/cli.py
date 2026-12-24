"""Interactive CLI / REPL and one-shot runner for FreeCode."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .agent import LocalAgent
from .config import MODEL_OVERRIDABLE_FIELDS, Config, canonical_model_key
from .model_manager import ModelManager, find_gguf_files, list_ollama_models
from .tools import TOOL_SCHEMAS


HELP_TEXT = """
[bold]Commands:[/bold]
  /help                           Show this help
  /model                          List available local GGUF & Ollama models
  /model <name|path>              Load a .gguf via llama-server or switch Ollama/OpenAI model
  /config                         View settings for active model & saved per-model configs
  /config <model>                 View settings for a specific model
  /config set [model] <key> <val> Save a setting for the active or named model
  /config reset [model] [key]     Reset one or all saved overrides for a model
  /unload                         Unload current model / stop llama-server to free VRAM
  /context                        Show token budget & compaction stats
  /compact                        Force context compaction now
  /memory                         View persistent project & global memory
  /memory add <note>              Save a note to project memory
  /memory global <note>           Save a note to global user memory
  /memory clear                   Clear project memory
  /auto                           Toggle auto-approve for file writes & shell commands
  /clear                          Clear current conversation (keeps persistent memory)
  /exit                           Unload managed model (if configured) and quit
"""


def print_status_banner(console: Console, agent: LocalAgent) -> None:
    st = agent.model_manager.status_summary()
    ctx_stats = agent.context.usage_stats(agent.messages, tools=TOOL_SCHEMAS)
    info = (
        f"[bold]Workspace:[/bold] {agent.workspace}\n"
        f"[bold]Backend:[/bold]   {st['backend']}  |  [bold]Model:[/bold] {st['model']}\n"
        f"[bold]Context:[/bold]   {ctx_stats['estimated_tokens']} / {st['ctx_size']} tokens "
        f"(compact @ {ctx_stats['compact_at_tokens']})  |  [bold]GPU layers:[/bold] {st['gpu_layers']}\n"
        f"[bold]Auto-approve:[/bold] {'ON' if agent.config.auto_approve else 'OFF'}  |  "
        f"Type [cyan]/help[/cyan] for commands"
    )
    console.print(Panel(info, title=f"[bold green]FreeCode v{__version__}[/bold green]", border_style="green"))


def _print_model_config(console: Console, config: Config, model_key: str) -> None:
    effective = config.get_effective_model_settings(model_key)
    table = Table(title=f"Config for `{model_key or 'default'}`")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="white")
    table.add_column("Source", style="dim")
    for k, (val, src) in effective.items():
        src_style = "[green]model[/green]" if src == "model" else ("[yellow]cli[/yellow]" if src == "cli" else "default")
        table.add_row(k, str(val), src_style)
    console.print(table)
    if config.model_configs:
        saved = ", ".join(sorted(config.model_configs.keys()))
        console.print(f"[dim]Models with saved overrides: {saved}[/dim]")


def _maybe_reload_active_gguf(console: Console, agent: LocalAgent, changed_key: str | None) -> None:
    server_keys = {"ctx_size", "gpu_layers", "threads", "llama_server_port"}
    if agent.model_manager.active_backend != "llama_server":
        return
    if changed_key is not None and changed_key not in server_keys:
        return
    if not agent.config.gguf_path:
        return
    console.print("[dim]Reloading llama-server to apply updated server settings...[/dim]")
    ok, msg = agent.model_manager.load_gguf(Path(agent.config.gguf_path))
    style = "green" if ok else "red"
    console.print(f"[{style}]{msg}[/{style}]")


def _handle_config_command(rest: str, agent: LocalAgent, console: Console) -> None:
    tokens = rest.split()
    cfg = agent.config
    if not tokens:
        _print_model_config(console, cfg, cfg.active_model_key())
        return

    sub = tokens[0].lower()
    if sub == "set":
        if len(tokens) == 3:
            target = cfg.active_model_key()
            key, val = tokens[1], tokens[2]
        elif len(tokens) >= 4:
            target = cfg.resolve_model_key(tokens[1])
            key, val = tokens[2], " ".join(tokens[3:])
        else:
            console.print("[yellow]Usage: /config set [model] <key> <value>[/yellow]")
            return
        ok, msg = cfg.set_model_setting(target, key, val)
        console.print(f"[{'green' if ok else 'red'}]{msg}[/{'green' if ok else 'red'}]")
        if ok and canonical_model_key(target) == cfg.active_model_key():
            _maybe_reload_active_gguf(console, agent, key)
        return

    if sub == "reset":
        if len(tokens) == 1:
            target = cfg.active_model_key()
            key = None
        elif len(tokens) == 2:
            if tokens[1] in MODEL_OVERRIDABLE_FIELDS:
                target = cfg.active_model_key()
                key = tokens[1]
            else:
                target = cfg.resolve_model_key(tokens[1])
                key = None
        else:
            target = cfg.resolve_model_key(tokens[1])
            key = tokens[2]
        ok, msg = cfg.reset_model_settings(target, key)
        console.print(f"[{'green' if ok else 'red'}]{msg}[/{'green' if ok else 'red'}]")
        if ok and canonical_model_key(target) == cfg.active_model_key():
            _maybe_reload_active_gguf(console, agent, key)
        return

    # `/config <model>` — view settings for a specific model
    target = cfg.resolve_model_key(rest)
    _print_model_config(console, cfg, target)


def handle_slash_command(line: str, agent: LocalAgent, console: Console) -> bool:
    """Handle /slash commands. Returns False if user wants to exit."""
    parts = line.strip().split(maxsplit=2)
    cmd = parts[0].lower()
    arg1 = parts[1] if len(parts) > 1 else ""
    rest = line.strip()[len(cmd):].strip()

    if cmd in ("/exit", "/quit", "/q"):
        msg = agent.model_manager.unload() if agent.config.auto_unload_on_exit else "Exiting."
        console.print(f"[dim]{msg}[/dim]")
        return False

    if cmd == "/help":
        console.print(HELP_TEXT)
        return True

    if cmd == "/clear":
        agent.reset_conversation()
        console.print("[green]Conversation cleared (persistent memory preserved).[/green]")
        return True

    if cmd == "/auto":
        agent.config.auto_approve = not agent.config.auto_approve
        state = "ON" if agent.config.auto_approve else "OFF"
        console.print(f"[yellow]Auto-approve is now {state}.[/yellow]")
        return True

    if cmd == "/unload":
        msg = agent.model_manager.unload()
        console.print(f"[green]{msg}[/green]")
        return True

    if cmd == "/context":
        s = agent.context.usage_stats(agent.messages, tools=TOOL_SCHEMAS)
        table = Table(title="Context & Memory Budget")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        table.add_row("Estimated tokens", str(s["estimated_tokens"]))
        table.add_row("Last server prompt_tokens", str(s["last_prompt_tokens"]))
        table.add_row("Context window (ctx_size)", str(s["ctx_size"]))
        table.add_row("Usage", f"{s['usage_pct']}%")
        table.add_row("Auto-compact threshold", f"{s['compact_at_tokens']} tokens")
        table.add_row("Messages in history", str(s["message_count"]))
        table.add_row("Compactions performed", str(s["compaction_count"]))
        console.print(table)
        return True

    if cmd == "/compact":
        res = agent.context.maybe_compact(
            agent.messages, agent.model_manager, force=True, tools=TOOL_SCHEMAS
        )
        if res.compacted:
            console.print(
                f"[green]Compacted {res.summarized_messages} messages: "
                f"{res.before_tokens} -> {res.after_tokens} est. tokens.[/green]"
            )
        else:
            console.print("[dim]Nothing to compact yet.[/dim]")
        return True

    if cmd == "/memory":
        if not arg1:
            content = agent.memory.read("all")
            console.print(Panel(content or "(empty)", title="Persistent Memory", border_style="blue"))
        elif arg1 == "add" and len(parts) > 2:
            p = agent.memory.append(parts[2], scope="project")
            agent.refresh_system_prompt()
            console.print(f"[green]Saved to project memory: {p}[/green]")
        elif arg1 == "global" and len(parts) > 2:
            p = agent.memory.append(parts[2], scope="global")
            agent.refresh_system_prompt()
            console.print(f"[green]Saved to global memory: {p}[/green]")
        elif arg1 == "clear":
            agent.memory.clear("project")
            agent.refresh_system_prompt()
            console.print("[yellow]Cleared project memory.[/yellow]")
        else:
            console.print("[yellow]Usage: /memory | /memory add <note> | /memory global <note> | /memory clear[/yellow]")
        return True

    if cmd == "/config":
        _handle_config_command(rest, agent, console)
        return True

    if cmd == "/model":
        if not rest:
            ggufs = find_gguf_files(agent.config.extra_model_dirs, agent.workspace)
            ollamas = list_ollama_models()
            st = agent.model_manager.status_summary()
            console.print(f"[bold]Active:[/bold] {st['backend']} -> {st['model']} (RAM: {st['ram_mb']} MB)")
            if ollamas:
                console.print("\n[bold cyan]Ollama models:[/bold cyan]")
                for m in ollamas:
                    console.print(f"  - {m['name']}")
            if ggufs:
                console.print("\n[bold cyan]Local .gguf files:[/bold cyan]")
                for g in ggufs[:20]:
                    console.print(f"  - {g}")
            if not ollamas and not ggufs:
                console.print("[dim]No Ollama models or .gguf files found in default paths.[/dim]")
                console.print("[dim]Pass a path: /model C:\\path\\to\\model.gguf[/dim]")
            return True

        agent.config._cli_overrides.clear()
        candidate = Path(rest.strip('"').strip("'")).expanduser()
        if candidate.is_file() or rest.lower().endswith(".gguf"):
            console.print(f"[dim]Loading GGUF via llama-server: {candidate}...[/dim]")
            ok, msg = agent.model_manager.load_gguf(candidate)
        else:
            ok, msg = agent.model_manager.connect_ollama(rest)
        style = "green" if ok else "red"
        console.print(f"[{style}]{msg}[/{style}]")
        return True

    console.print(f"[yellow]Unknown command '{cmd}'. Type /help for commands.[/yellow]")
    return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="freecode", description="FreeCode — local-first coding & file assistant")
    p.add_argument("-C", "--workspace", default=".", help="Workspace directory (default: current directory)")
    p.add_argument("-m", "--model", default="", help="Model name (Ollama/OpenAI) or path to .gguf")
    p.add_argument("-b", "--backend", default="", choices=["", "auto", "llama_server", "ollama", "openai"], help="Model backend")
    p.add_argument("--base-url", default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:1234/v1)")
    p.add_argument("--ctx", type=int, default=0, help="Context window size (default 8192)")
    p.add_argument("--ngl", type=int, default=None, help="GPU layers for llama-server (-1 = all)")
    p.add_argument("--auto", action="store_true", help="Auto-approve file edits and shell commands")
    p.add_argument("--gui", action="store_true", help="Launch the desktop GUI")
    p.add_argument("-p", "--prompt", default="", help="Run a single prompt non-interactively and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = Path(args.workspace).expanduser().resolve()
    if args.gui:
        from .gui import main as gui_main

        return gui_main(workspace)
    config = Config.load(workspace)

    if args.backend:
        config.backend = args.backend
        config._cli_overrides["backend"] = args.backend
    if args.base_url:
        config.base_url = args.base_url
        config._cli_overrides["base_url"] = args.base_url
    if args.ctx > 0:
        config.ctx_size = args.ctx
        config._cli_overrides["ctx_size"] = args.ctx
    if args.ngl is not None:
        config.gpu_layers = args.ngl
        config._cli_overrides["gpu_layers"] = args.ngl
    if args.auto:
        config.auto_approve = True
    if args.model:
        if args.model.lower().endswith(".gguf") or Path(args.model).is_file():
            config.gguf_path = args.model
            config.backend = "llama_server"
        else:
            config.model = args.model

    console = Console()
    console.print("[dim]Initializing local model...[/dim]")
    mm = ModelManager(config, workspace)
    ok, conn_msg = mm.auto_connect()

    agent = LocalAgent(workspace, config, mm, console)

    if args.prompt:
        if not ok:
            console.print(f"[red]{conn_msg}[/red]")
            return 1
        agent.run_turn(args.prompt)
        if config.auto_unload_on_exit:
            mm.unload()
        return 0

    print_status_banner(console, agent)
    style = "dim" if ok else "yellow"
    console.print(f"[{style}]{conn_msg}[/{style}]")

    try:
        while True:
            try:
                user_input = console.input("\n[bold green]you>[/bold green] ").strip()
            except EOFError:
                break
            if not user_input:
                continue
            if user_input.startswith("/"):
                if not handle_slash_command(user_input, agent, console):
                    break
                continue
            if not mm.is_connected():
                console.print("[red]No model loaded. Use `/model <name_or_gguf>` first.[/red]")
                continue
            try:
                agent.run_turn(user_input)
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted.[/yellow]")
            except Exception as e:
                console.print(f"\n[red]Error: {e}[/red]")
    except KeyboardInterrupt:
        console.print("\n[dim]Exiting...[/dim]")
    finally:
        if config.auto_unload_on_exit:
            mm.unload()

    return 0


if __name__ == "__main__":
    sys.exit(main())
