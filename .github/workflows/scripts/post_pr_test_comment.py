#!/usr/bin/env python3
"""Post or update a sticky PR test-suite comment and clear the trigger label."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

COMMENT_MARKER = "<!-- textum-pr-tests-comment -->"
_SUMMARY_RE = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+s)\s*$", re.MULTILINE)
_STATUS_RE = re.compile(r"^(OK|FAILED(?:\s*\([^)]+\))?)\s*$", re.MULTILINE)
_MAX_FAILURE_CHARS = 6000


def parse_test_log(log_text: str) -> tuple[str, str, str]:
    """Extract (summary_line, status_line, failure_excerpt) from unittest output."""
    summary_matches = _SUMMARY_RE.findall(log_text)
    if summary_matches:
        count, elapsed = summary_matches[-1]
        summary_line = f"Ran {count} test{'s' if count != '1' else ''} in {elapsed}"
    else:
        summary_line = "Test summary unavailable (check workflow logs)"

    status_matches = _STATUS_RE.findall(log_text)
    status_line = status_matches[-1] if status_matches else ""

    failure_excerpt = ""
    sep = "=" * 70
    if sep in log_text:
        idx = log_text.find(sep)
        excerpt = log_text[idx:].strip()
        if len(excerpt) > _MAX_FAILURE_CHARS:
            excerpt = excerpt[:_MAX_FAILURE_CHARS].rstrip() + "\n... (truncated, see full workflow logs)"
        failure_excerpt = excerpt

    return summary_line, status_line, failure_excerpt


def render_pr_comment(
    *,
    outcome: str,
    commit_sha: str,
    run_url: str,
    log_text: str,
    trigger_label: str = "run-tests",
) -> str:
    """Build the markdown body for the sticky PR test results comment."""
    passed = outcome == "success"
    short_sha = commit_sha[:7] if commit_sha else "unknown"
    summary_line, status_line, failure_excerpt = parse_test_log(log_text)

    heading = "✅ PR Test Suite Passed" if passed else "❌ PR Test Suite Failed"
    status_detail = f" (`{status_line}`)" if status_line else ""
    lines = [
        COMMENT_MARKER,
        f"### {heading}",
        "",
        f"- **Commit:** `{short_sha}`",
        f"- **Result:** {summary_line}{status_detail}",
    ]
    if run_url:
        lines.append(f"- **Workflow run:** [View full logs]({run_url})")

    if not passed and failure_excerpt:
        lines.extend(
            [
                "",
                "<details>",
                "<summary>Failure details</summary>",
                "",
                "```text",
                failure_excerpt,
                "```",
                "</details>",
            ]
        )

    lines.extend(
        [
            "",
            f"_Re-add the `{trigger_label}` label anytime to run the full test suite again._",
        ]
    )
    return "\n".join(lines) + "\n"


def _github_request(
    method: str,
    url: str,
    token: str,
    payload: dict | None = None,
) -> tuple[int, object]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "textum-pr-tests",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, (json.loads(raw) if raw.strip() else None)


def upsert_pr_comment(
    *,
    repo: str,
    pr_number: int,
    body: str,
    token: str,
    api_base: str = "https://api.github.com",
) -> None:
    """Update the existing sticky test comment on *pr_number*, or create a new one."""
    list_url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments?per_page=100"
    _status, comments = _github_request("GET", list_url, token)
    existing_id = None
    if isinstance(comments, list):
        for comment in comments:
            if isinstance(comment, dict) and COMMENT_MARKER in str(comment.get("body") or ""):
                existing_id = comment.get("id")
                break

    if existing_id is not None:
        patch_url = f"{api_base}/repos/{repo}/issues/comments/{existing_id}"
        _github_request("PATCH", patch_url, token, {"body": body})
    else:
        post_url = f"{api_base}/repos/{repo}/issues/{pr_number}/comments"
        _github_request("POST", post_url, token, {"body": body})


def remove_trigger_label(
    *,
    repo: str,
    pr_number: int,
    label: str,
    token: str,
    api_base: str = "https://api.github.com",
) -> None:
    """Remove *label* from *pr_number* so it can be clicked again later, ignoring 404."""
    encoded = urllib.parse.quote(label, safe="")
    url = f"{api_base}/repos/{repo}/issues/{pr_number}/labels/{encoded}"
    try:
        _github_request("DELETE", url, token)
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise


def main() -> int:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    pr_raw = os.environ.get("PR_NUMBER", "").strip()
    commit_sha = os.environ.get("COMMIT_SHA", "").strip()
    run_url = os.environ.get("RUN_URL", "").strip()
    outcome = os.environ.get("TEST_OUTCOME", "failure").strip().lower()
    trigger_label = os.environ.get("TRIGGER_LABEL", "run-tests").strip() or "run-tests"
    log_path = Path(os.environ.get("TEST_LOG_PATH", "test-output.log"))
    api_base = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    body = render_pr_comment(
        outcome=outcome,
        commit_sha=commit_sha,
        run_url=run_url,
        log_text=log_text,
        trigger_label=trigger_label,
    )

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as handle:
            handle.write(body)

    if not token or not repo or not pr_raw.isdigit():
        print("Skipping PR comment/label update (missing GitHub context).", file=sys.stderr)
        return 0

    pr_number = int(pr_raw)
    upsert_pr_comment(repo=repo, pr_number=pr_number, body=body, token=token, api_base=api_base)
    remove_trigger_label(repo=repo, pr_number=pr_number, label=trigger_label, token=token, api_base=api_base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
