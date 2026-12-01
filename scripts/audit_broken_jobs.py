"""Read-only OCR audit; explicit offline maintenance for selected findings.

Never creates a database/settings file. File moves and SQLite updates are not
one atomic transaction: stop Textum first; rollback is best-effort if external
processes interfere. Purge first stages artifacts, commits DB changes, then
deletes staging. Failed deletion leaves recoverable quarantine and exits 1.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.models.job_result import normalize_v2_job_payload, validate_job

ERROR_SIGNATURE_PATTERNS = [re.compile(pattern, re.I) for pattern in (
    r"processing error\s*:", r"cuda error\s*:", r"device-side assert triggered",
    r"torch_use_cuda_dsa", r"could not extract text\.",
)]
COLUMNS = "id,name,status,json_path,input_path,start_time,end_time,error_message"


def default_data_root():
    """Read existing settings without invoking Settings' mkdir/write behavior."""
    if sys.platform == "win32":
        base = Path(os.environ["LOCALAPPDATA"]) / "textum-data" if os.environ.get("LOCALAPPDATA") else Path.home() / ".textum-data"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "textum-data"
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        if xdg and Path(xdg).expanduser().is_absolute():
            base = Path(xdg).expanduser() / "textum-data"
        else:
            base = Path.home() / ".local" / "share" / "textum-data"
    settings = base / "settings.json"
    if settings.exists():
        data = json.loads(settings.read_text(encoding="utf-8"))
        value = data.get("working_directory")
        if not isinstance(value, str) or not value:
            raise ValueError("Existing settings has no valid working_directory")
        return Path(value).expanduser()
    return base


def connect(root, *, writable=False):
    path = root / "jobs.db"
    if redirected(path) or not path.is_file():
        raise ValueError("Expected an existing regular jobs.db, not a link")
    connection = sqlite3.connect(path.as_uri() + f"?mode={'rw' if writable else 'ro'}", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        actual = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
        if not set(COLUMNS.split(",")) <= actual:
            raise ValueError("jobs.db does not have the current jobs table; no migration performed")
        if writable and connection.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name='jobs'").fetchone():
            raise ValueError("Refusing maintenance on a jobs table with unexpected triggers")
        return connection
    except Exception:
        connection.close()
        raise


def redirected(path):
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def targets(root, row):
    job_id = row["id"]
    if (not isinstance(job_id, str) or not job_id or job_id in {".", ".."}
        or job_id.endswith((".", " "))
        or any(c in '/\\:<>"|?*' or ord(c) < 32 for c in job_id)
        or job_id.split(".", 1)[0].upper() in {"CON", "PRN", "AUX", "NUL",
            *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}):
        raise ValueError("Unsafe job ID")
    jobs, images = root / "jobs", root / "processed_images"
    for parent in (jobs, images):
        if redirected(parent) or (parent.exists() and not parent.is_dir()):
            raise ValueError("Unsafe generated-output parent")
    paths = (jobs / f"{job_id}.json", jobs / f"{job_id}.integrity.json", images / job_id)
    recorded = Path(row["json_path"])
    if not recorded.is_absolute():
        recorded = root / recorded
    if recorded.absolute() != paths[0]:
        raise ValueError("DB json_path is not the canonical jobs/<ID>.json path")
    source = Path(row["input_path"]).expanduser().resolve() if row["input_path"] else None
    for index, path in enumerate(paths):
        if redirected(path) or path.resolve() != path:
            raise ValueError("Unsafe linked/redirected artifact")
        if path.exists() and (not path.is_file() if index < 2 else not path.is_dir()):
            raise ValueError("Unexpected artifact type")
        if source is not None and (source == path or source in path.parents or path in source.parents):
            raise ValueError("Artifact overlaps source input")
    return paths


def fingerprint(paths):
    """No symlink traversal; detect ordinary changes between audit and apply."""
    result = []
    def visit(path):
        stat = path.lstat()
        result.append((str(path), stat.st_dev, stat.st_ino, stat.st_mode,
                       stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        if path.is_dir() and not redirected(path):
            for child in sorted(path.iterdir()):
                if hasattr(child, "is_junction") and child.is_junction():
                    raise ValueError("Refusing nested directory junction")
                visit(child)
    for path in paths:
        if path.exists() or path.is_symlink():
            visit(path)
    if paths[0].is_file():
        result.append(("json_sha256", sha256(paths[0].read_bytes()).hexdigest()))
    if paths[1].is_file():
        result.append(("sidecar_sha256", sha256(paths[1].read_bytes()).hexdigest()))
    return tuple(result)


def detect(data):
    if isinstance(data, dict) and data.get("_version") == 2:
        try:
            normalized = validate_job(normalize_v2_job_payload(data))
        except (ValueError, TypeError, KeyError) as error:
            return "invalid_v2", str(error), -1, -1, ""
        pages = normalized["pages"]
        for index, page in enumerate(pages):
            if (page.get("ocr_diagnostics") or {}).get("status") == "error":
                return "active_error", "Page diagnostics contain an active OCR error", index, -1, ""
        key = "lines"
    elif isinstance(data, list) or (isinstance(data, dict) and "_version" not in data and "text" in data):
        pages, key = data if isinstance(data, list) else [data], "text"
    else:
        return "unsupported_payload", "Not a v2 job or recognized legacy audit input", -1, -1, ""
    for pi, page in enumerate(pages):
        lines = page.get(key, []) if isinstance(page, dict) else [page]
        if not isinstance(lines, list):
            lines = [lines]
        for li, text in enumerate(lines):
            for pattern in ERROR_SIGNATURE_PATTERNS:
                if pattern.search(str(text)):
                    preview = str(text).strip().replace("\n", " ")
                    return "heuristic_text_match", f"Possible error text; may be legitimate content: {pattern.pattern}", pi, li, preview[:220]
    return None


def scan(root, connection, job_ids=None):
    findings, skipped = [], 0
    selection = " WHERE id IN (" + ",".join("?" for _ in job_ids) + ")" if job_ids else ""
    for record in connection.execute(f"SELECT {COLUMNS} FROM jobs{selection} ORDER BY id", job_ids or []):
        row = dict(record)
        if not row["json_path"]:
            skipped += 1
            continue
        item = dict(job_id=row["id"], job_name=row["name"], status=row["status"],
                    json_path=row["json_path"], row=row, snapshot=None)
        try:
            paths = targets(root, row)
            if not paths[0].exists():
                skipped += 1  # Source does not detect missing results.
                continue
            before = fingerprint(paths)
            try:
                data = json.loads(paths[0].read_text(encoding="utf-8"))
            except (ValueError, UnicodeError) as error:
                finding = ("unreadable_json", f"Unreadable JSON: {error}", -1, -1, "")
            else:
                finding = detect(data)
            if before != fingerprint(paths):
                raise ValueError("Artifacts changed during scan; rescan with Textum closed")
            if not finding:
                continue
            item["snapshot"] = before
        except (OSError, ValueError, TypeError) as error:
            finding = ("unsafe_or_unreadable_path", str(error), -1, -1, "")
        item.update(zip(("kind", "reason", "page_index", "line_index", "line_preview"), finding))
        findings.append(item)
    return findings, skipped


def apply_actions(root, findings, *, purge=False, requeue=False):
    """Preflight the entire selection; quarantine first, never overwrite backups."""
    if not findings:
        raise ValueError("No selected audit findings to apply")
    connection = connect(root, writable=True)
    moved = []
    committed = False
    try:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT 1 FROM jobs WHERE status='running'").fetchone():
            raise ValueError("Running jobs exist; stop Textum before maintenance")
        plans = []
        sources = [Path(row[0]).expanduser().resolve() for row in
                   connection.execute("SELECT input_path FROM jobs WHERE input_path IS NOT NULL AND input_path != ''")]
        for item in findings:
            current = connection.execute(f"SELECT {COLUMNS} FROM jobs WHERE id=?", (item["job_id"],)).fetchone()
            if current is None or dict(current) != item["row"] or item["snapshot"] is None:
                raise ValueError("Selected job changed or is unsafe; rescan before applying")
            paths = targets(root, dict(current))
            if any(source == path or source in path.parents or path in source.parents
                   for path in paths for source in sources):
                raise ValueError("Selected artifact overlaps a recorded job input; nothing applied")
            if fingerprint(paths) != item["snapshot"]:
                raise ValueError("Selected artifacts changed; rescan before applying")
            plans.append((item, paths))
        parent = root / "quarantine_corrupt_jobs"
        if redirected(parent) or (parent.exists() and not parent.is_dir()):
            raise ValueError("Unsafe quarantine parent")
        parent.mkdir(exist_ok=True)
        run = parent / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex)
        run.mkdir(mode=0o700)
        for item, paths in plans:
            if fingerprint(paths) != item["snapshot"]:
                raise ValueError("Selected artifacts changed before staging; rescan before applying")
            destination = run / item["job_id"]
            destination.mkdir()
            for path in paths:
                if path.exists():
                    target = destination / path.name
                    if target.exists():
                        raise ValueError("Quarantine collision; nothing will be overwritten")
                    os.rename(path, target)  # Refuse cross-device moves rather than copy/delete.
                    moved.append((path, target))
            connection.execute("UPDATE jobs SET status=?,json_path=NULL,error_message=?,start_time=?,end_time=? WHERE id=?",
                ("pending" if requeue else "error", None if requeue else f"OCR audit: {item['reason']}",
                 None if requeue else item["row"]["start_time"],
                 None if requeue else datetime.now().isoformat(), item["job_id"]))
        connection.commit()
        committed = True
        if purge:
            for _, target in moved:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
        return run
    except Exception as error:
        if committed:
            raise RuntimeError(f"Database changes committed; purge incomplete. Remaining staging artifacts: {run}") from error
        if not committed:
            connection.rollback()
            for original, backup in reversed(moved):
                if original.exists() or original.is_symlink():
                    raise RuntimeError(f"Rollback blocked; recover artifacts from {backup.parent}")
                os.rename(backup, original)
        raise
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline OCR audit. Read-only unless --apply/--report is explicit; text matches are heuristics.")
    parser.add_argument("--data-root", type=Path, help="Data directory containing existing jobs.db; otherwise read existing settings")
    parser.add_argument("--job-id", action="append", default=[], help="Limit audit; required explicit IDs for apply (repeatable)")
    parser.add_argument("--apply", action="store_true", help="Quarantine selected findings and mark error")
    parser.add_argument("--app-closed", action="store_true", help="Acknowledge Textum is closed; required for apply")
    parser.add_argument("--purge", action="store_true", help="With --apply, permanently delete artifacts after staging/DB commit")
    parser.add_argument("--requeue", action="store_true", help="With --apply, set selected jobs pending; never starts OCR")
    parser.add_argument("--report", type=Path, help="Explicit NEW JSON report; contains OCR previews; never overwrites")
    args = parser.parse_args(argv)
    if (args.purge or args.requeue) and not args.apply:
        parser.error("--purge/--requeue require --apply")
    if args.apply and (not args.app_closed or not args.job_id):
        parser.error("--apply requires --app-closed and explicit --job-id selections")
    try:
        root = (args.data_root or default_data_root()).expanduser().resolve(strict=True)
        with_connection = connect(root)
        try:
            findings, skipped = scan(root, with_connection, job_ids=args.job_id)
        finally:
            with_connection.close()
        print(f"Data root: {str(root)!r}\nFindings: {len(findings)}; missing/unrecorded results skipped: {skipped}")
        for item in findings:
            print(f"{item['job_id']!r} | {item['kind']} | {item['reason']!r}\n  preview: {item['line_preview']!r}")
        if args.report:
            requested = args.report.expanduser().absolute()
            if redirected(requested):
                raise ValueError("Report must not be a symlink/junction")
            report = requested.resolve()
            if report.name in {"jobs.db", "jobs.db-wal", "jobs.db-shm", "jobs.db-journal", "settings.json"} and report.parent == root:
                raise ValueError("Report must not target database/settings files")
            if any(parent in report.parents for parent in (root / "jobs", root / "processed_images", root / "quarantine_corrupt_jobs")):
                raise ValueError("Report must not target the database or generated-output directories")
            with report.open("x", encoding="utf-8") as stream:
                json.dump([{k: v for k, v in item.items() if k not in {"row", "snapshot"}} for item in findings], stream, indent=2, ensure_ascii=False)
        if args.apply:
            if set(args.job_id) != {item["job_id"] for item in findings}:
                raise ValueError("Every selected ID must be a current audit finding; nothing applied")
            run = apply_actions(root, findings, purge=args.purge, requeue=args.requeue)
            print(f"{'Purged' if args.purge else 'Quarantined'} {len(findings)} job(s); staging: {run}")
        else:
            print("Audit only: no job/artifact changes. Close Textum and review heuristic findings before applying.")
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Audit failed: {str(error)!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
