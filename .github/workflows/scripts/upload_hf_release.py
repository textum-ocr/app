#!/usr/bin/env python3
"""Upload a Textum archive, its SHA-256 checksum, and the Hugging Face release card.

Designed to be invoked via ``uv run --no-project --with huggingface-hub --with hf-xet``
from Windows or Linux CI workflows, splitting uploads into ``windows/`` and ``linux/``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError

from check_release_version import validate_release_version
from release_card import _ARCHIVE_PATH, release_snapshot, render_release_card


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_release(
    *,
    repo_id: str,
    platform: str,
    archive_path: Path,
    token: str,
    commit_sha: str = "",
    run_url: str = "",
    summary_file: str = "",
) -> tuple[str, str]:
    if not archive_path.is_file():
        raise FileNotFoundError(f"Release archive not found: {archive_path}")

    sha256_hex = _sha256_file(archive_path)
    filename = archive_path.name
    sha_filename = f"{filename}.sha256"
    remote_archive = f"{platform}/{filename}"
    remote_sha = f"{platform}/{sha_filename}"
    archive_size = archive_path.stat().st_size
    checksum = f"{sha256_hex}  {filename}\n".encode("utf-8")

    commit_lines = [f"Upload {platform} release archive {filename}"]
    if commit_sha:
        commit_lines.append(f"Source commit: {commit_sha}")
    if run_url:
        commit_lines.append(f"CI run: {run_url}")
    commit_lines.append(f"SHA-256: {sha256_hex}")
    commit_message = "\n".join(commit_lines)

    api = HfApi(token=token)
    print(f"Uploading {filename} ({archive_size / 1024**3:.2f} GiB) to dataset {repo_id}/{platform}/...")
    for attempt in range(3):
        parent_commit, files = release_snapshot(api, repo_id)
        archive_match = _ARCHIVE_PATH.fullmatch(remote_archive)
        if archive_match:
            _plat, archive_version, _ext = archive_match.groups()
            validate_release_version(
                version=archive_version,
                platform=platform,
                files=files,
                remote_archive=remote_archive,
            )
        files.update({remote_archive: archive_size, remote_sha: len(checksum)})
        card = render_release_card(repo_id, files).encode("utf-8")
        operations = [
            CommitOperationAdd(path_in_repo=remote_archive, path_or_fileobj=str(archive_path)),
            CommitOperationAdd(path_in_repo=remote_sha, path_or_fileobj=checksum),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card),
        ]
        try:
            commit_info = api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                revision="main",
                parent_commit=parent_commit,
                operations=operations,
                commit_message=commit_message,
            )
        except HfHubHTTPError as error:
            if error.response.status_code != 412 or attempt == 2:
                raise
            print("Release dataset changed during upload. Refreshing the card and retrying.")
        else:
            break

    download_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_archive}"
    sha_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_sha}"
    print(f"Published archive: {download_url}")
    print(f"Published SHA-256: {sha_url}")
    if getattr(commit_info, "commit_url", None):
        print(f"HF commit: {commit_info.commit_url}")

    github_output = os.environ.get("GITHUB_OUTPUT", "").strip()
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            handle.write(f"download-url={download_url}\n")
            handle.write(f"sha-url={sha_url}\n")
            handle.write(f"sha256={sha256_hex}\n")

    if summary_file:
        summary_lines = [
            "",
            "### Hugging Face Release Upload",
            "",
            f"- Dataset repo: [{repo_id}](https://huggingface.co/datasets/{repo_id})",
            f"- Archive: [{remote_archive}]({download_url})",
            f"- Checksum: [{remote_sha}]({sha_url})",
            "",
        ]
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write("\n".join(summary_lines))

    return download_url, sha_url


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload Textum release archive to Hugging Face")
    parser.add_argument("--repo-id", required=True, help="Target HF dataset repo (e.g. textum-org/releases)")
    parser.add_argument("--platform", required=True, choices=("windows", "linux"), help="Platform subfolder in repo")
    parser.add_argument("--file", required=True, type=Path, help="Path to built release archive")
    parser.add_argument("--commit-sha", default=os.environ.get("GITHUB_SHA", ""), help="Source git commit SHA")
    parser.add_argument("--run-url", default="", help="CI workflow run URL")
    parser.add_argument("--summary-file", default=os.environ.get("GITHUB_STEP_SUMMARY", ""), help="GitHub step summary file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print(
            "error: HF_TOKEN secret is not set. Add a fine-grained Hugging Face write token for "
            f"datasets/{args.repo_id} as repository secret HF_TOKEN.",
            file=sys.stderr,
        )
        return 1

    upload_release(
        repo_id=args.repo_id,
        platform=args.platform,
        archive_path=args.file,
        token=token,
        commit_sha=args.commit_sha,
        run_url=args.run_url,
        summary_file=args.summary_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
