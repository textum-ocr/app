"""Lightweight GitHub Releases update checker using Python stdlib only."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import sys
import urllib.error
import urllib.request

GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/textum-ocr/app/releases/latest"
HUGGINGFACE_RELEASES_URL = "https://huggingface.co/datasets/textum-org/releases"
GITHUB_RELEASES_URL = "https://github.com/textum-ocr/app/releases"
_ALLOWED_RELEASE_URL_PREFIX = "https://github.com/textum-ocr/app/"
AUTO_CHECK_COOLDOWN_SECONDS = 3600
DISABLE_ENV_VAR = "TEXTUM_DISABLE_UPDATE_CHECK"
SIMULATE_VERSION_ENV_VAR = "TEXTUM_SIMULATE_VERSION"

_SEMVER_RE = re.compile(r"^v?(\d+(?:\.\d+)+)")


def sanitize_release_url(url: object) -> str:
    """Allow only HTTPS Textum GitHub repository URLs, falling back to the releases page."""
    candidate = str(url or "").strip()
    if candidate.startswith(_ALLOWED_RELEASE_URL_PREFIX):
        return candidate
    return GITHUB_RELEASES_URL


@dataclass(frozen=True)
class ReleaseInfo:
    version: str
    tag_name: str
    html_url: str
    published_at: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "version": self.version,
            "tag_name": self.tag_name,
            "html_url": self.html_url,
            "published_at": self.published_at,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> ReleaseInfo | None:
        if not isinstance(data, dict):
            return None
        version = str(data.get("version") or "").strip()
        tag_name = str(data.get("tag_name") or "").strip()
        html_url = sanitize_release_url(data.get("html_url"))
        published_at = str(data.get("published_at") or "").strip()
        if not version or parse_semver(version) is None:
            return None
        return cls(
            version=version,
            tag_name=tag_name or f"v{version}",
            html_url=html_url,
            published_at=published_at,
        )


@dataclass(frozen=True)
class UpdateCheckResult:
    release: ReleaseInfo | None
    error_detail: str | None = None


def parse_semver(version: str) -> tuple[int, ...] | None:
    """Parse a version string such as '0.4.0' or 'v0.10.1' into a comparable int tuple."""
    if not isinstance(version, str):
        return None
    match = _SEMVER_RE.match(version.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def is_newer_version(current: str, candidate: str) -> bool:
    """Return True if *candidate* represents a strictly newer version than *current*."""
    cur_tuple = parse_semver(current)
    cand_tuple = parse_semver(candidate)
    if cur_tuple is None or cand_tuple is None:
        return False
    max_len = max(len(cur_tuple), len(cand_tuple))
    cur_padded = cur_tuple + (0,) * (max_len - len(cur_tuple))
    cand_padded = cand_tuple + (0,) * (max_len - len(cand_tuple))
    return cand_padded > cur_padded


def is_update_check_disabled_by_env() -> bool:
    raw = os.environ.get(DISABLE_ENV_VAR, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_effective_app_version() -> str:
    """Return the simulated version override if set, otherwise the resolved app version."""
    simulated = os.environ.get(SIMULATE_VERSION_ENV_VAR, "").strip().lstrip("v")
    if simulated:
        return simulated
    from app.__version__ import get_build_info

    return get_build_info()[0]


def detect_install_kind() -> str:
    """Classify the running Textum installation for platform-specific update instructions."""
    if os.environ.get("APPIMAGE"):
        return "linux_appimage"
    is_frozen = bool(getattr(sys, "frozen", False)) or ("__compiled__" in globals())
    if sys.platform == "win32":
        return "windows" if is_frozen else "source"
    if sys.platform.startswith("linux"):
        return "linux_tar" if is_frozen else "source"
    return "source"


def fetch_latest_release(
    current_version: str,
    *,
    timeout: float = 5.0,
    url: str = GITHUB_LATEST_RELEASE_URL,
) -> UpdateCheckResult:
    """Fetch the latest published GitHub release without raising on network or payload errors."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": f"Textum/{current_version or '0.0.0'}",
    }
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        rate_remaining = err.headers.get("X-RateLimit-Remaining") if err.headers else None
        rate_note = f", X-RateLimit-Remaining={rate_remaining}" if rate_remaining is not None else ""
        try:
            body_snippet = err.read().decode("utf-8", errors="replace").strip().replace("\n", " ")[:200]
        except Exception:
            body_snippet = ""
        detail = f"HTTP {err.code} {err.reason} from {url}{rate_note}"
        if body_snippet:
            detail = f"{detail} (body: {body_snippet})"
        return UpdateCheckResult(release=None, error_detail=detail)
    except urllib.error.URLError as err:
        return UpdateCheckResult(
            release=None,
            error_detail=f"URLError contacting {url}: {err.reason}",
        )
    except TimeoutError as err:
        return UpdateCheckResult(
            release=None,
            error_detail=f"Timed out after {timeout:.1f}s contacting {url}: {err}",
        )
    except OSError as err:
        return UpdateCheckResult(
            release=None,
            error_detail=f"OSError ({type(err).__name__}) contacting {url}: {err}",
        )

    try:
        payload = json.loads(raw)
    except ValueError as err:
        return UpdateCheckResult(
            release=None,
            error_detail=f"Invalid JSON from {url}: {err}",
        )

    if not isinstance(payload, dict):
        return UpdateCheckResult(
            release=None,
            error_detail=f"Unexpected JSON type ({type(payload).__name__}) from {url}",
        )
    if payload.get("draft") or payload.get("prerelease"):
        return UpdateCheckResult(
            release=None,
            error_detail=f"Latest GitHub release response from {url} was marked draft or prerelease",
        )

    tag_name = str(payload.get("tag_name") or "").strip()
    parsed = parse_semver(tag_name)
    if parsed is None:
        return UpdateCheckResult(
            release=None,
            error_detail=f"Unparseable tag_name {tag_name!r} in response from {url}",
        )

    version = tag_name.lstrip("v")
    html_url = sanitize_release_url(payload.get("html_url"))
    published_at = str(payload.get("published_at") or "").strip()
    return UpdateCheckResult(
        release=ReleaseInfo(
            version=version,
            tag_name=tag_name,
            html_url=html_url,
            published_at=published_at,
        ),
        error_detail=None,
    )
