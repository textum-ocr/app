#!/usr/bin/env python3
"""Create or update a Draft GitHub Release with Hugging Face download links.

Never publishes a release automatically. If a draft release already exists for
the target tag, author-written release notes outside the platform marker block
are preserved while the download link and checksum are updated in place.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request


def _github_request(
    method: str,
    url: str,
    token: str,
    payload: dict | None = None,
) -> tuple[int, dict | list | None]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "textum-ci-release-script",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API {method} {url} failed ({err.code}): {body}") from err


def _build_platform_block(
    *,
    platform: str,
    archive_name: str,
    size_gib: str,
    sha256: str,
    download_url: str,
    sha_url: str,
    commit_sha: str,
    run_url: str,
    primary_label: str = "",
    secondary_archive_name: str = "",
    secondary_size_gib: str = "",
    secondary_sha256: str = "",
    secondary_download_url: str = "",
    secondary_sha_url: str = "",
    secondary_label: str = "",
) -> str:
    start_marker = f"<!-- textum-release-asset:{platform}:start -->"
    end_marker = f"<!-- textum-release-asset:{platform}:end -->"
    title = "Windows" if platform == "windows" else "Linux"
    download_prefix = f"**{primary_label}:**" if primary_label else "**Download:**"
    lines = [
        start_marker,
        f"### {title}",
        "",
        f"- {download_prefix} [{archive_name}]({download_url}) ({size_gib} GiB)",
        f"- **SHA-256:** `{sha256}` ([checksum file]({sha_url}))",
    ]
    if secondary_archive_name and secondary_download_url:
        sec_prefix = f"**{secondary_label}:**" if secondary_label else "**Alternative download:**"
        size_part = f" ({secondary_size_gib} GiB)" if secondary_size_gib else ""
        lines.append(f"- {sec_prefix} [{secondary_archive_name}]({secondary_download_url}){size_part}")
        if secondary_sha256 and secondary_sha_url:
            lines.append(f"- **SHA-256:** `{secondary_sha256}` ([checksum file]({secondary_sha_url}))")
    if commit_sha:
        lines.append(f"- **Commit:** `{commit_sha}`")
    if run_url:
        lines.append(f"- **Build run:** {run_url}")
    lines.append(end_marker)
    return "\n".join(lines)


def merge_release_body(existing_body: str | None, platform: str, platform_block: str, version: str) -> str:
    """Insert or replace the platform download block while preserving author prose."""
    start_marker = f"<!-- textum-release-asset:{platform}:start -->"
    end_marker = f"<!-- textum-release-asset:{platform}:end -->"

    if not existing_body or not existing_body.strip():
        return (
            f"## Textum v{version}\n\n"
            "<!-- Add release notes here before publishing -->\n\n"
            "## Downloads (Hosted on Hugging Face)\n\n"
            f"{platform_block}\n"
        )

    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker),
        re.DOTALL,
    )
    if pattern.search(existing_body):
        return pattern.sub(lambda _m: platform_block, existing_body, count=1)

    return existing_body.rstrip() + "\n\n" + platform_block + "\n"


def upsert_draft_release(
    *,
    repo: str,
    tag: str,
    version: str,
    platform: str,
    archive_name: str,
    size_gib: str,
    sha256: str,
    download_url: str,
    sha_url: str,
    commit_sha: str,
    run_url: str,
    token: str,
    api_base: str = "https://api.github.com",
    summary_file: str = "",
    primary_label: str = "",
    secondary_archive_name: str = "",
    secondary_size_gib: str = "",
    secondary_sha256: str = "",
    secondary_download_url: str = "",
    secondary_sha_url: str = "",
    secondary_label: str = "",
) -> str:
    releases_url = f"{api_base}/repos/{repo}/releases?per_page=100"
    _status, releases = _github_request("GET", releases_url, token)
    if not isinstance(releases, list):
        raise RuntimeError(f"Unexpected GitHub releases list response for {repo}")

    existing = next((r for r in releases if r.get("tag_name") == tag), None)
    platform_block = _build_platform_block(
        platform=platform,
        archive_name=archive_name,
        size_gib=size_gib,
        sha256=sha256,
        download_url=download_url,
        sha_url=sha_url,
        commit_sha=commit_sha,
        run_url=run_url,
        primary_label=primary_label,
        secondary_archive_name=secondary_archive_name,
        secondary_size_gib=secondary_size_gib,
        secondary_sha256=secondary_sha256,
        secondary_download_url=secondary_download_url,
        secondary_sha_url=secondary_sha_url,
        secondary_label=secondary_label,
    )

    if existing is not None:
        if not existing.get("draft", False):
            raise RuntimeError(
                f"Release {tag} in {repo} is already published (not a draft). "
                "Bump app/__version__.py before creating a new release."
            )
        updated_body = merge_release_body(existing.get("body"), platform, platform_block, version)
        patch_url = f"{api_base}/repos/{repo}/releases/{existing['id']}"
        payload = {
            "body": updated_body,
            "draft": True,
        }
        if commit_sha:
            payload["target_commitish"] = commit_sha
        _status, updated = _github_request("PATCH", patch_url, token, payload)
        html_url = str((updated or {}).get("html_url") or existing.get("html_url") or "")
        print(f"Updated existing draft release {tag}: {html_url}")
    else:
        body = merge_release_body(None, platform, platform_block, version)
        create_url = f"{api_base}/repos/{repo}/releases"
        payload = {
            "tag_name": tag,
            "name": f"Textum v{version}",
            "body": body,
            "draft": True,
            "prerelease": False,
        }
        if commit_sha:
            payload["target_commitish"] = commit_sha
        _status, created = _github_request("POST", create_url, token, payload)
        html_url = str((created or {}).get("html_url") or "")
        print(f"Created draft release {tag}: {html_url}")

    if summary_file and html_url:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(f"\n- Draft GitHub Release: [{tag}]({html_url})\n")

    return html_url


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create or update a draft GitHub Release with HF links")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="GitHub owner/repo")
    parser.add_argument("--version", required=True, help="Release semver without leading v (e.g. 0.3.0)")
    parser.add_argument("--platform", required=True, choices=("windows", "linux"), help="Platform section")
    parser.add_argument("--archive-name", required=True, help="Archive filename")
    parser.add_argument("--size-gib", required=True, help="Archive size in GiB")
    parser.add_argument("--sha256", required=True, help="Archive SHA-256 hex digest")
    parser.add_argument("--download-url", required=True, help="Direct Hugging Face download URL")
    parser.add_argument("--sha-url", required=True, help="Direct Hugging Face checksum URL")
    parser.add_argument("--commit-sha", default=os.environ.get("GITHUB_SHA", ""), help="Target commit SHA")
    parser.add_argument("--run-url", default="", help="CI workflow run URL")
    parser.add_argument("--summary-file", default=os.environ.get("GITHUB_STEP_SUMMARY", ""), help="Step summary path")
    parser.add_argument("--primary-label", default="", help="Optional label for the primary download")
    parser.add_argument("--secondary-archive-name", default="", help="Optional secondary archive filename")
    parser.add_argument("--secondary-size-gib", default="", help="Optional secondary archive size in GiB")
    parser.add_argument("--secondary-sha256", default="", help="Optional secondary archive SHA-256 hex digest")
    parser.add_argument("--secondary-download-url", default="", help="Optional secondary direct download URL")
    parser.add_argument("--secondary-sha-url", default="", help="Optional secondary checksum URL")
    parser.add_argument("--secondary-label", default="", help="Optional label for the secondary download")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        print("error: GITHUB_TOKEN is required to create or update a draft GitHub Release", file=sys.stderr)
        return 1
    if not args.repo:
        print("error: --repo (or GITHUB_REPOSITORY) is required", file=sys.stderr)
        return 1

    version = args.version.strip().lstrip("v")
    tag = f"v{version}"
    upsert_draft_release(
        repo=args.repo,
        tag=tag,
        version=version,
        platform=args.platform,
        archive_name=args.archive_name,
        size_gib=args.size_gib,
        sha256=args.sha256,
        download_url=args.download_url,
        sha_url=args.sha_url,
        commit_sha=args.commit_sha,
        run_url=args.run_url,
        token=token,
        api_base=os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        summary_file=args.summary_file,
        primary_label=args.primary_label,
        secondary_archive_name=args.secondary_archive_name,
        secondary_size_gib=args.secondary_size_gib,
        secondary_sha256=args.secondary_sha256,
        secondary_download_url=args.secondary_download_url,
        secondary_sha_url=args.secondary_sha_url,
        secondary_label=args.secondary_label,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
