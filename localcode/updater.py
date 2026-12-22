"""Self-update checker and applier for FreeCode."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_SLUG = "phuture707/FreeCode"
DEFAULT_BRANCH = "main"
GITHUB_COMMIT_API = f"https://api.github.com/repos/{REPO_SLUG}/commits/{DEFAULT_BRANCH}"

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


@dataclass
class UpdateInfo:
    available: bool
    local_sha: str
    remote_sha: str
    behind_count: int
    summary: str
    is_git_repo: bool
    error: str = ""


def _run_git(repo_dir: Path, args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=_CREATE_NO_WINDOW,
    )


def get_app_repo_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def check_for_updates(repo_dir: Path | None = None) -> UpdateInfo:
    root = (repo_dir or get_app_repo_dir()).resolve()
    is_git = (root / ".git").exists()
    local_sha = ""
    if is_git:
        try:
            res = _run_git(root, ["rev-parse", "--short", "HEAD"], timeout=10)
            if res.returncode == 0:
                local_sha = res.stdout.strip()
        except Exception:
            is_git = False

    if is_git:
        try:
            fetch = _run_git(root, ["fetch", "--quiet", "origin", DEFAULT_BRANCH], timeout=30)
            if fetch.returncode != 0:
                err = (fetch.stderr or fetch.stdout or "git fetch failed").strip()
                return UpdateInfo(False, local_sha, "", 0, "", True, error=err)

            remote_res = _run_git(root, ["rev-parse", "--short", f"origin/{DEFAULT_BRANCH}"], timeout=10)
            remote_sha = remote_res.stdout.strip() if remote_res.returncode == 0 else ""

            cnt_res = _run_git(root, ["rev-list", "--count", f"HEAD..origin/{DEFAULT_BRANCH}"], timeout=10)
            behind = int(cnt_res.stdout.strip()) if cnt_res.returncode == 0 and cnt_res.stdout.strip().isdigit() else 0

            summary = ""
            if behind > 0:
                log_res = _run_git(
                    root,
                    ["log", "--oneline", "-n", "5", f"HEAD..origin/{DEFAULT_BRANCH}"],
                    timeout=10,
                )
                summary = (log_res.stdout or "").strip()

            return UpdateInfo(
                available=behind > 0,
                local_sha=local_sha,
                remote_sha=remote_sha,
                behind_count=behind,
                summary=summary,
                is_git_repo=True,
            )
        except Exception as exc:
            return UpdateInfo(False, local_sha, "", 0, "", True, error=str(exc))

    # Fallback: check GitHub API directly when installed without .git
    try:
        req = urllib.request.Request(
            GITHUB_COMMIT_API,
            headers={"User-Agent": "FreeCode-Updater/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        remote_sha = str(data.get("sha", ""))[:7]
        msg = str((data.get("commit") or {}).get("message", "")).splitlines()[0][:120]
        return UpdateInfo(
            available=bool(remote_sha and remote_sha != local_sha),
            local_sha=local_sha or "unknown",
            remote_sha=remote_sha,
            behind_count=1 if (remote_sha and remote_sha != local_sha) else 0,
            summary=f"{remote_sha} {msg}".strip(),
            is_git_repo=False,
        )
    except Exception as exc:
        return UpdateInfo(False, local_sha, "", 0, "", False, error=str(exc))


def apply_update(repo_dir: Path | None = None) -> tuple[bool, str]:
    root = (repo_dir or get_app_repo_dir()).resolve()
    if not (root / ".git").exists():
        return False, f"This install is not a git repo ({root}). Download the latest release from https://github.com/{REPO_SLUG}."

    try:
        pull = _run_git(root, ["pull", "--ff-only", "origin", DEFAULT_BRANCH], timeout=120)
        if pull.returncode != 0:
            detail = (pull.stderr or pull.stdout or "git pull failed").strip()
            return False, f"Update failed:\n{detail}"
        out = (pull.stdout or "").strip() or "Updated successfully."
        return True, out
    except Exception as exc:
        return False, f"Update error: {exc}"


def spawn_restart(workspace: Path | None = None) -> None:
    """Spawn a fresh FreeCode GUI process detached from the current one."""
    exe = sys.executable
    if sys.platform == "win32" and exe.lower().endswith("python.exe"):
        candidate = Path(exe).with_name("pythonw.exe")
        if candidate.exists():
            exe = str(candidate)

    cmd = [exe, "-m", "localcode.gui"]
    if workspace is not None:
        cmd.append(str(workspace))

    kwargs: dict[str, object] = {
        "cwd": str(get_app_repo_dir()),
        "close_fds": True,
        "env": os.environ.copy(),
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    subprocess.Popen(cmd, **kwargs)  # type: ignore[arg-type]
