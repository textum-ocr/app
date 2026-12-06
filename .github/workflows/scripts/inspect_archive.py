#!/usr/bin/env python3
"""Inspect a built Textum release archive, export CI outputs, and write job summary.

Works identically on Windows (.zip) and Linux (.tar.gz) using Python stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fallback_version_and_commit(repo_root: Path) -> tuple[str, str]:
    version = ""
    version_file = repo_root / "app" / "__version__.py"
    if version_file.is_file():
        match = re.search(r'(?m)^\s*__version__\s*=\s*["\']([^"\']+)["\']', version_file.read_text(encoding="utf-8"))
        if match:
            version = match.group(1).strip()

    commit = ""
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            commit = res.stdout.strip()
    except OSError:
        pass
    return version, commit


def inspect_archive(
    *,
    repo_root: Path,
    platform: str,
    github_output: str = "",
    summary_file: str = "",
) -> dict[str, str]:
    dist_dir = repo_root / "dist"
    pattern = "textum-dist-windows-*.zip" if platform == "windows" else "textum-dist-linux*.tar.gz"
    archives = sorted(
        (p for p in dist_dir.glob(pattern) if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not archives:
        raise FileNotFoundError(f"No {platform} distribution archive matching {pattern} found under {dist_dir}")

    appimages: list[Path] = []
    if platform == "linux":
        appimages = sorted(
            (p for p in dist_dir.glob("textum-dist-linux*.AppImage") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    version, git_commit = _fallback_version_and_commit(repo_root)
    build_info_path = dist_dir / "textum.dist" / "resources" / "build_info.json"
    if build_info_path.is_file():
        try:
            info = json.loads(build_info_path.read_text(encoding="utf-8"))
            if isinstance(info, dict):
                if info.get("version"):
                    version = str(info["version"]).strip()
                if info.get("git_commit"):
                    git_commit = str(info["git_commit"]).strip()
        except (OSError, ValueError) as err:
            print(f"Warning: could not parse {build_info_path}: {err}", file=sys.stderr)

    title = "Windows" if platform == "windows" else "Linux"
    summary_lines = [
        f"## {title} Build Summary",
        "",
        "| Archive | Size | SHA-256 |",
        "| :--- | ---: | :--- |",
    ]

    primary_meta: dict[str, str] = {}
    for idx, archive in enumerate(archives):
        size_gib = f"{archive.stat().st_size / (1024**3):.2f}"
        sha256_hex = _sha256_file(archive)
        print(f"Archive: {archive.name} ({size_gib} GiB)")
        print(f"SHA256:  {sha256_hex}")
        summary_lines.append(f"| `{archive.name}` | {size_gib} GiB | `{sha256_hex}` |")
        if idx == 0:
            primary_meta = {
                "archive-path": str(archive.resolve()),
                "archive-name": archive.name,
                "sha256": sha256_hex,
                "size-gib": size_gib,
                "version": version,
                "git-commit": git_commit,
            }

    for idx, appimage in enumerate(appimages):
        size_gib = f"{appimage.stat().st_size / (1024**3):.2f}"
        sha256_hex = _sha256_file(appimage)
        print(f"AppImage: {appimage.name} ({size_gib} GiB)")
        print(f"SHA256:   {sha256_hex}")
        summary_lines.append(f"| `{appimage.name}` | {size_gib} GiB | `{sha256_hex}` |")
        if idx == 0:
            primary_meta.update(
                {
                    "appimage-path": str(appimage.resolve()),
                    "appimage-name": appimage.name,
                    "appimage-sha256": sha256_hex,
                    "appimage-size-gib": size_gib,
                }
            )

    options = [
        f"`jobs={os.environ.get('INPUT_JOBS', '')}`",
        f"`low_memory={os.environ.get('INPUT_LOW_MEMORY', '')}`",
        f"`no_lto={os.environ.get('INPUT_NO_LTO', '')}`",
    ]
    if platform == "windows":
        options.append(f"`fast_zip={os.environ.get('INPUT_FAST_ZIP', '')}`")

    summary_lines.extend([
        "",
        f"- Version: `{version}` (commit `{git_commit}`)",
        f"- Options: {', '.join(options)}",
        "",
    ])

    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            for key, value in primary_meta.items():
                handle.write(f"{key}={value}\n")

    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write("\n".join(summary_lines))

    return primary_meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect built Textum archive and export CI outputs")
    parser.add_argument("--platform", required=True, choices=("windows", "linux"), help="Target platform")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="Repository root path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    inspect_archive(
        repo_root=args.repo_root,
        platform=args.platform,
        github_output=os.environ.get("GITHUB_OUTPUT", "").strip(),
        summary_file=os.environ.get("GITHUB_STEP_SUMMARY", "").strip(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
