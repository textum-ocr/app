#!/usr/bin/env python3
"""Validate that a target Textum release version does not overwrite or trail published releases.

Checks Hugging Face dataset files per platform (windows, linux, or both) and optionally
verifies that the matching GitHub Release tag is not already published.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from huggingface_hub import HfApi

from release_card import _ALLOWED_EXTENSIONS, _ARCHIVE_PATH, release_snapshot


class ReleaseVersionConflictError(RuntimeError):
    """Raised when a target release version would overwrite or trail an existing release."""


def parse_version_tuple(version: str) -> tuple[int, ...]:
    cleaned = version.strip().lstrip("v")
    parts = cleaned.split(".")
    if not cleaned or not all(part.isdigit() for part in parts):
        raise ValueError(f"Invalid release version: {version!r}")
    return tuple(int(part) for part in parts)


def published_versions_for_platform(files: dict[str, int | None], platform: str) -> dict[str, list[str]]:
    """Map published version strings to matching archive paths for *platform*."""
    versions: dict[str, list[str]] = {}
    for path in sorted(files):
        match = _ARCHIVE_PATH.fullmatch(path)
        if not match:
            continue
        file_platform, file_version, extension = match.groups()
        if file_platform == platform and extension in _ALLOWED_EXTENSIONS[platform]:
            versions.setdefault(file_version, []).append(path)
    return versions


def validate_release_version(
    *,
    version: str,
    platform: str,
    files: dict[str, int | None],
    remote_archive: str | None = None,
    published_github_tags: set[str] | None = None,
) -> None:
    """Ensure *version* is safe to publish for *platform*.

    When *remote_archive* is omitted (preflight mode), any existing archive for
    ``(platform, version)`` is rejected. When *remote_archive* is provided
    (per-file upload mode), only an exact file overwrite is rejected so a single
    Linux release can upload both its AppImage and portable tarball in sequence.
    Older versions than the latest published release for *platform* are always
    rejected (backports are not supported).
    """
    cleaned = version.strip().lstrip("v")
    target_tuple = parse_version_tuple(cleaned)

    if published_github_tags is not None and f"v{cleaned}" in published_github_tags:
        raise ReleaseVersionConflictError(
            f"GitHub Release v{cleaned} is already published (not a draft). "
            "Bump app/__version__.py before publishing a new release."
        )

    platform_versions = published_versions_for_platform(files, platform)
    if not platform_versions:
        return

    if remote_archive is not None:
        if remote_archive in files:
            raise ReleaseVersionConflictError(
                f"Release archive {remote_archive} already exists in Hugging Face. "
                "Bump app/__version__.py instead of overwriting an existing release."
            )
    else:
        for existing_ver, paths in platform_versions.items():
            if parse_version_tuple(existing_ver) == target_tuple:
                joined = ", ".join(paths)
                raise ReleaseVersionConflictError(
                    f"Version {cleaned} already exists for {platform} in Hugging Face ({joined}). "
                    "Bump app/__version__.py before publishing a new release."
                )

    latest_ver = max(platform_versions, key=parse_version_tuple)
    if target_tuple < parse_version_tuple(latest_ver):
        raise ReleaseVersionConflictError(
            f"Target version {cleaned} is older than the latest published {platform} release "
            f"({latest_ver}) in Hugging Face. Backports are not supported, bump "
            f"app/__version__.py above {latest_ver}."
        )


def is_github_release_published(repo: str, version: str, token: str = "", api_base: str = "https://api.github.com") -> bool:
    """Return True if tag v<version> already exists as a published (non-draft) GitHub Release."""
    cleaned = version.strip().lstrip("v")
    url = f"{api_base}/repos/{repo}/releases/tags/v{cleaned}"
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "textum-ci-version-guard",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return isinstance(data, dict) and not bool(data.get("draft", False))
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return False
        print(f"Warning: could not verify GitHub Release tag v{cleaned} (HTTP {err.code})", file=sys.stderr)
        return False
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
        print(f"Warning: could not verify GitHub Release tag v{cleaned}: {err}", file=sys.stderr)
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify target release version is safe to publish")
    parser.add_argument("--repo-id", required=True, help="Hugging Face dataset repo (e.g. textum-org/releases)")
    parser.add_argument("--platform", required=True, choices=("windows", "linux", "both"), help="Target platform(s)")
    parser.add_argument("--version", required=True, help="Target semver without leading v")
    parser.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="Optional GitHub owner/repo")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cleaned = args.version.strip().lstrip("v")
    platforms = ("windows", "linux") if args.platform == "both" else (args.platform,)

    api = HfApi(token=os.environ.get("HF_TOKEN", "").strip() or False)
    _sha, files = release_snapshot(api, args.repo_id)

    published_tags: set[str] | None = None
    if args.github_repo:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if is_github_release_published(args.github_repo, cleaned, token=token):
            published_tags = {f"v{cleaned}"}
        else:
            published_tags = set()

    try:
        for plat in platforms:
            validate_release_version(
                version=cleaned,
                platform=plat,
                files=files,
                published_github_tags=published_tags,
            )
    except (ReleaseVersionConflictError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    print(f"Release version {cleaned} passed preflight guard for {', '.join(platforms)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
