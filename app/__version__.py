"""Application version and Git build metadata resolution.

Resolution priority:
1. Bundled ``resources/build_info.json`` written at Nuitka build time.
2. Live Git metadata when running from a source checkout (exact semver tag on
   HEAD if present, otherwise ``__version__``, plus short commit hash).
3. Canonical fallback ``__version__`` with no commit hash.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess

from app.utils.resource_path import get_resource_path

# Canonical fallback semver when no exact Git release tag or build_info.json exists
__version__ = "0.9.0"

_SEMVER_TAG_RE = re.compile(r"^v?(\d+\.\d+\.\d+(?:\.\d+)?)$")
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_git(*args: str) -> str:
    """Run a read-only git command in the repository root and return stdout or empty string."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def _read_bundled_build_info() -> tuple[str, str] | None:
    """Read version and commit stamped into resources/build_info.json during packaging."""
    info_path = Path(get_resource_path("resources/build_info.json"))
    if not info_path.is_file():
        return None
    try:
        payload = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    version = str(payload.get("version") or "").strip().lstrip("v")
    git_commit = str(payload.get("git_commit") or "").strip()
    if not version:
        return None
    return version, git_commit


def _read_git_build_info() -> tuple[str, str]:
    """Resolve semver from an exact release tag on HEAD (or __version__) plus short commit hash."""
    version = __version__
    exact_tag = _run_git("describe", "--tags", "--exact-match", "HEAD")
    if exact_tag:
        match = _SEMVER_TAG_RE.match(exact_tag)
        if match:
            version = match.group(1)

    git_commit = _run_git("rev-parse", "--short", "HEAD")
    return version, git_commit


@lru_cache(maxsize=1)
def get_build_info() -> tuple[str, str]:
    """Return ``(semver, short_git_commit)`` for the running app."""
    bundled = _read_bundled_build_info()
    if bundled is not None:
        return bundled
    return _read_git_build_info()


def get_app_version() -> str:
    """Return the active semver string without leading ``v``."""
    return get_build_info()[0]


def get_git_commit_short() -> str:
    """Return the short Git commit hash, or empty string if unavailable."""
    return get_build_info()[1]


def get_version_display() -> str:
    """Return a concise UI version string such as ``Version 0.3.0 (9ef79b7)``."""
    version, git_commit = get_build_info()
    if git_commit:
        return f"Version {version} ({git_commit})"
    return f"Version {version}"
