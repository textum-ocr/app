"""Offline, metadata-only truncation-log audit; reset only explicitly selected IDs.

Reads existing SQLite rows and rotated logs, NEVER OCR JSON/sidecars/images.
Log evidence is heuristic and limited to retained, identifiable job attempts.
No files are deleted: the normal worker discards old results on the NEXT run.
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_broken_jobs import COLUMNS, connect, default_data_root, redirected

HEADER = re.compile(r"^\[[^\]\r\n]+\] (?:\[(?P<scope>[^\]\r\n]+)\] )?(?P<logger>Kosmos|JobController) (?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL): (?P<message>.*)$")
PATH_ID = re.compile(r"(?:^|[\\/])processed_images[\\/](?P<id>[^\\/]+)[\\/]")
LEGACY_START = re.compile(r"^run_kosmos_(pdf|image_folder): running ocr on image (\d+)/\d+: (.+)$")
LEGACY_DONE = re.compile(r"^run_kosmos_(pdf|image_folder): completed image (\d+),")
LEGACY_JOB = re.compile(r"^\[JobWorker\] (?:Starting job|Job) (?P<id>\S+) (?P<rest>.*)$")


def log_snapshot(root):
    """Only this app's rotation names; oldest first, including boundary-spanning pages."""
    paths = [p for p in root.iterdir() if re.fullmatch(r"log\.txt(?:\.[1-9]\d*)?", p.name)]
    if not paths:
        raise ValueError("No retained log.txt/log.txt.N files")
    snapshot = []
    for path in sorted(paths, key=lambda p: int(p.name.rsplit('.', 1)[1]) if p.name != "log.txt" else 0, reverse=True):
        if redirected(path) or not path.is_file():
            raise ValueError("Refusing linked/non-regular log file")
        stat = path.stat()
        snapshot.append((path.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(snapshot)


def collect(root, rows):
    """Count completed marked pages in the latest identifiable attempt per job.

    Scoped logs require a unique DB ID prefix plus a matching full ID on page
    start. Legacy unscoped logs require exactly one active full-ID job and a
    matching start/done pair. Overlap invalidates the unscoped page cursor.
    Missing attempt starts (rotation), ambiguous prefixes and review-only OCR
    are deliberately not reset candidates. No raw messages are returned.
    """
    snapshot = log_snapshot(root)
    ids = {row["id"] for row in rows}
    if any(not isinstance(job_id, str) or not job_id for job_id in ids):
        raise ValueError("Invalid DB job ID; cannot resolve log scope")
    prefixes = defaultdict(list)
    for job_id in ids:
        prefixes[job_id[:8]].append(job_id)
    active, pages, completed = set(), {}, defaultdict(dict)
    ignored = 0
    legacy = None

    def resolve(scope):
        matches = prefixes.get(scope, [])
        return matches[0] if len(matches) == 1 else None

    def finish(key):
        page = pages.pop(key, None)
        if page is not None:
            completed[key[0]][key[1]] = page

    for name, *_ in snapshot:
        with (root / name).open(encoding="utf-8", errors="replace") as stream:
            for raw in stream:
                match = HEADER.match(raw.rstrip("\r\n"))
                if not match:
                    continue
                scope, logger, level, message = match.group("scope", "logger", "level", "message")
                if logger == "JobController":
                    old = LEGACY_JOB.match(message) if scope is None else None
                    # Even a deleted/unknown legacy job makes unscoped overlap
                    # ambiguous; do not let its warnings attach to a known job.
                    job_id = old["id"] if old else resolve(scope)
                    text = old["rest"] if old else message
                    start = (old and message.startswith("[JobWorker] Starting job ")) or text.startswith("starting job (type:")
                    end = (text.startswith("job completed successfully.") or text.startswith("job failed:")
                           or text.startswith("job cancelled;") or text.startswith("job was cancelled")
                           or (old and (text.startswith("completed successfully.") or text.startswith("failed:")
                                        or text.startswith("was cancelled"))))
                    if start and job_id:
                        active.add(job_id)
                        completed.pop(job_id, None)  # A later clean rerun supersedes historical warnings.
                        pages = {key: value for key, value in pages.items() if key[0] != job_id}
                        if legacy is not None:
                            pages.pop(legacy, None)
                            legacy = None
                    elif end and job_id:
                        active.discard(job_id)
                        pages = {key: value for key, value in pages.items() if key[0] != job_id}
                        if legacy and legacy[0] == job_id:
                            legacy = None
                    continue
                key = None
                if scope and "_page_" in scope:
                    prefix, page_id = scope.split("_page_", 1)
                    job_id = resolve(prefix)
                    if job_id in active:
                        key = (job_id, page_id)
                    if message.startswith("page OCR started:"):
                        path = PATH_ID.search(message[len("page OCR started:"):].strip())
                        if key and path and path["id"] == job_id:
                            pages[key] = [False, False]  # truncated, fallback
                            completed[job_id].pop(page_id, None)
                        else:
                            ignored += 1
                            if key:
                                pages.pop(key, None)
                        continue
                    if message.startswith("page OCR finished ("):
                        finish(key)
                        continue
                elif scope is None:
                    start, done = LEGACY_START.match(message), LEGACY_DONE.match(message)
                    if start:
                        if legacy:
                            pages.pop(legacy, None)
                        legacy = None
                        path = PATH_ID.search(start[3])
                        job_id = path["id"] if path else None
                        if job_id in ids and job_id in active and len(active) == 1:
                            legacy = (job_id, (start[1], start[2]))
                            pages[legacy] = [False, False]
                            completed[job_id].pop(legacy[1], None)
                        else:
                            ignored += 1
                        continue
                    if done:
                        if legacy and legacy[1] == (done[1], done[2]):
                            finish(legacy)
                        elif legacy:
                            pages.pop(legacy, None)
                        legacy = None
                        continue
                    key = legacy if len(active) == 1 else None
                page = pages.get(key)
                if level == "WARNING":
                    truncated = message.startswith("Kosmos <md> output truncated") or message.startswith("Kosmos Markdown fallback: [TRUNCATED SUMMARY:")
                    fallback = (message.startswith("Kosmos truncation persisted after tiling attempts; attempting <md> fallback")
                                or message.startswith("Kosmos Markdown fallback: [SUMMARY:") or truncated)
                    if truncated or fallback:
                        if page is not None:
                            page[0] |= truncated
                            page[1] |= fallback
                        else:
                            ignored += 1
    if snapshot != log_snapshot(root):
        raise ValueError("Logs changed during scan; close Textum and retry")
    counts = {job_id: {"md_trunc_warn_pages": sum(p[0] for p in result.values()),
                       "md_fallback_pages": sum(p[1] for p in result.values())}
              for job_id, result in completed.items() if any(any(p) for p in result.values())}
    return counts, ignored, snapshot


def reset(root, selected, rows, snapshot):
    connection = connect(root, writable=True)
    try:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone():
            raise ValueError("A job is still marked running; nothing reset")
        if log_snapshot(root) != snapshot:
            raise ValueError("Logs changed after scan; nothing reset")
        expected = {row["id"]: row for row in rows}
        if {row[0] for row in connection.execute("SELECT id FROM jobs")} != set(expected):
            raise ValueError("DB IDs changed after prefix resolution; nothing reset")
        for job_id in sorted(selected):
            current = connection.execute(f"SELECT {COLUMNS} FROM jobs WHERE id=?", (job_id,)).fetchone()
            if current is None or dict(current) != expected[job_id]:
                raise ValueError("Selected DB row changed after scan; nothing reset")
            connection.execute("UPDATE jobs SET status='pending',start_time=NULL,end_time=NULL,error_message=NULL,json_path=NULL WHERE id=?", (job_id,))
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Metadata-only truncation-log audit. Default is read-only; logs are heuristic, not proof of current result contents.")
    parser.add_argument("--data-root", type=Path, help="Existing data directory; otherwise read existing platform settings")
    parser.add_argument("--job-id", action="append", default=[], help="Full exact job ID (repeatable); required for apply")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Read-only preview (default)")
    mode.add_argument("--apply", action="store_true", help="Reset explicitly selected flagged jobs to pending")
    parser.add_argument("--app-closed", action="store_true", help="Acknowledge Textum is closed; required for apply")
    parser.add_argument("--include-md-fallback", action=argparse.BooleanOptionalAction,
                        default=os.environ.get("TEXTUM_RESET_INCLUDE_MD_FALLBACK", "0").strip().lower() in {"1", "true", "yes", "on"},
                        help="Also flag nontruncated summaries; default off unless TEXTUM_RESET_INCLUDE_MD_FALLBACK is true")
    args = parser.parse_args(argv)
    if args.apply and (not args.app_closed or not args.job_id):
        parser.error("--apply requires --app-closed and explicit --job-id selections")
    try:
        root = (args.data_root or default_data_root()).expanduser().resolve(strict=True)
        connection = connect(root)
        try:
            rows = [dict(row) for row in connection.execute(f"SELECT {COLUMNS} FROM jobs")]
        finally:
            connection.close()
        counts, ignored, snapshot = collect(root, rows)
        flagged = {job_id for job_id, value in counts.items()
                   if value["md_trunc_warn_pages"] or (args.include_md_fallback and value["md_fallback_pages"])}
        selected = set(args.job_id)
        if selected - {row["id"] for row in rows}:
            raise ValueError("Unknown full job ID; no changes")
        print(f"jobs_flagged {len(flagged)}\ninclude_md_fallback {args.include_md_fallback}\nignored_unattributed_events {ignored}")
        for job_id in sorted(flagged & selected if selected else flagged):
            print(f"{job_id!r} {counts[job_id]}")
        if args.apply:
            if not selected <= flagged:
                raise ValueError("Every selected ID must be a current log finding; nothing reset")
            reset(root, selected, rows, snapshot)
            print(f"jobs_reset {len(selected)}. No files touched. The next worker run discards previous results/edits.")
        else:
            print("Dry run: no changes. Retained log evidence is heuristic; review before applying with Textum closed.")
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Log audit failed: {str(error)!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
