#!/usr/bin/env python3
"""
Migrate Textum job JSON files from v1 to v2 schema.

Usage examples
--------------
# dry-run on the default jobs directory
python scripts/migrate_job_schema_v1_to_v2.py --dry-run

# migrate with backups to a custom directory
python scripts/migrate_job_schema_v1_to_v2.py \\
    --jobs-dir ~/.cache/textum-data/jobs \\
    --backup-dir /tmp/textum-job-backups \\
    --verbose
"""

import argparse
import difflib
import glob
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path

# allow running from project root without installing as a package
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models.job_result import save_job

logger = logging.getLogger("migrate_v1_to_v2")


def _default_jobs_dir() -> str:
    """Try to find the jobs directory via app settings, fall back to a sensible default."""
    try:
        from app.models.settings import Settings
        return os.path.join(Settings().working_directory, "jobs")
    except Exception:
        from app.utils.app_paths import get_app_data_dir
        return str(get_app_data_dir() / "jobs")


def _is_v1(data: object) -> bool:
    """Return True if *data* looks like a v1 job payload (not already v2)."""
    if isinstance(data, list):
        return True
    if isinstance(data, dict):
        return "_version" not in data
    return False


def _strip_markers(text: str) -> str:
    return re.sub(r"==([^=]+)==", r"\1", text)


def _normalize_for_alignment(text: str) -> str:
    return " ".join(_strip_markers(text).split()).lower()


def _infer_v1_line_map(lines: list[str], original_annotated: list[dict]) -> list[int | None]:
    if not original_annotated:
        return [None] * len(lines)
    if not lines:
        return []

    norm_lines = [_normalize_for_alignment(line) for line in lines]
    norm_ocr = [_normalize_for_alignment(entry.get("text", "")) for entry in original_annotated]
    line_ids = [entry["line_id"] for entry in original_annotated]

    result: list[int | None] = [None] * len(lines)
    matcher = difflib.SequenceMatcher(None, norm_lines, norm_ocr, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                result[i1 + offset] = line_ids[j1 + offset]
        elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
            ratio = difflib.SequenceMatcher(None, norm_lines[i1], norm_ocr[j1]).ratio()
            if ratio >= 0.6:
                result[i1] = line_ids[j1]
    return result


def _normalize_v1_page(page: object, index: int) -> dict:
    if not isinstance(page, dict):
        raise ValueError(f"v1 page at index {index} is not an object")

    raw_original = page.get("with_regions") or []
    if not isinstance(raw_original, list):
        raise ValueError(f"v1 page {index}: 'with_regions' must be a list")

    original_annotated = []
    for line_id, entry in enumerate(raw_original):
        if not isinstance(entry, dict):
            continue
        original_annotated.append({
            "line_id": line_id,
            "text": _strip_markers(str(entry.get("text") or "")),
            "bbox": list(entry.get("bbox") or []),
        })

    raw_lines = page.get("text") or []
    if isinstance(raw_lines, list):
        lines = [str(value) for value in raw_lines]
    else:
        lines = [str(raw_lines)] if raw_lines is not None else []

    return {
        "page_id": str(page.get("page_id") or str(index + 1)),
        "image_path": str(page.get("image_path") or ""),
        "done": bool(page.get("done")),
        "lines": lines,
        "line_map": _infer_v1_line_map(lines, original_annotated),
        "original_annotated": original_annotated,
    }


def _convert_v1_payload(raw: object) -> dict:
    if isinstance(raw, list):
        pages = [_normalize_v1_page(page, index) for index, page in enumerate(raw)]
    elif isinstance(raw, dict) and "_version" not in raw:
        pages = [_normalize_v1_page(raw, 0)]
    else:
        raise ValueError("payload is not v1")
    return {"_version": 2, "pages": pages}


def migrate_file(
    json_path: str,
    backup_dir: str,
    dry_run: bool = False,
    verbose: bool = False,
) -> str:
    """Migrate a single job file.

    Returns one of: 'migrated', 'skipped_v2', 'error'.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        logger.error("parse error %s: %s", json_path, e)
        return "error"

    if not _is_v1(raw):
        if verbose:
            logger.info("already v2: %s", json_path)
        return "skipped_v2"

    if verbose:
        logger.info("migrating:  %s", json_path)

    if dry_run:
        try:
            _convert_v1_payload(raw)
        except Exception as e:
            logger.error("would fail: %s — %s", json_path, e)
            return "error"
        logger.info("[dry-run] would migrate: %s", json_path)
        return "migrated"

    # backup first — never migrate without a successful backup
    os.makedirs(backup_dir, exist_ok=True)
    backup_path = os.path.join(backup_dir, os.path.basename(json_path))
    # avoid silently clobbering an existing backup
    if os.path.exists(backup_path):
        stem, ext = os.path.splitext(os.path.basename(json_path))
        counter = 1
        while os.path.exists(backup_path):
            backup_path = os.path.join(backup_dir, f"{stem}.{counter}{ext}")
            counter += 1
    try:
        shutil.copy2(json_path, backup_path)
    except Exception as e:
        logger.error("backup failed for %s: %s — skipping migration", json_path, e)
        return "error"

    # convert v1 to v2 and save back
    try:
        job = _convert_v1_payload(raw)
        save_job(json_path, job)
    except Exception as e:
        logger.error("migration failed for %s: %s — original backup at %s", json_path, e, backup_path)
        return "error"

    if verbose:
        logger.info("  backed up to: %s", backup_path)
    return "migrated"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate Textum job files from v1 to v2 JSON schema."
    )
    parser.add_argument(
        "--jobs-dir",
        default=None,
        help="Directory containing *.json job files.  Defaults to the path from app settings.",
    )
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Directory to store backups of v1 files before migration.  "
             "Defaults to <jobs-dir>/backup_v1/.",
    )
    parser.add_argument(
        "--glob",
        default="*.json",
        help="Glob pattern for matching job files (default: '*.json').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate files without writing any changes.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file status messages.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    jobs_dir = args.jobs_dir or _default_jobs_dir()
    if not os.path.isdir(jobs_dir):
        logger.error("jobs directory not found: %s", jobs_dir)
        sys.exit(1)

    backup_dir = args.backup_dir or os.path.join(jobs_dir, "backup_v1")

    pattern = os.path.join(jobs_dir, args.glob)
    files = sorted(glob.glob(pattern))
    if not files:
        logger.info("No files matched %s", pattern)
        return

    counts = {"migrated": 0, "skipped_v2": 0, "error": 0}
    for json_path in files:
        result = migrate_file(
            json_path,
            backup_dir=backup_dir,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        counts[result] = counts.get(result, 0) + 1

    prefix = "[dry-run] " if args.dry_run else ""
    print(
        f"\n{prefix}Migration summary: "
        f"{counts['migrated']} migrated, "
        f"{counts['skipped_v2']} already v2, "
        f"{counts['error']} errors"
    )
    if counts["error"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
