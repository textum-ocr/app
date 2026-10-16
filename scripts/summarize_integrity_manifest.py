"""Read-only sidecar summary: never open/stat/hash OCR result JSON or images.

Sidecar metadata can be stale. This is NOT result-digest verification or a
guarantee of complete transcription. Exit 0: summary, 2: no matching valid
records (source convention), 1: operational/safety failure.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.audit_broken_jobs import connect, default_data_root, redirected
from scripts.reset_jobs_with_final_truncation import collect

SOURCE_FLAGS = ("any_error", "any_md_fallback", "any_md_truncated", "any_tiling_recovery")
EXTRA_FLAGS = ("duplicate_page_ids", "fewer_generated_than_input")
TOTALS = ("jobs_total", "jobs_full_ok", "jobs_pages_mismatch",
          *(f"jobs_{flag}" for flag in SOURCE_FLAGS + EXTRA_FLAGS))


def valid_record(record, job_id):
    """Validate consumed fields, not result provenance; accept source sidecars too."""
    if not isinstance(record, dict) or record.get("job_id") != job_id:
        return False
    version = record.get("_version")
    if "_version" in record and (type(version) is not int or version != 1):
        return False
    flags = record.get("flags")
    if not isinstance(flags, dict) or any(type(flags.get(key)) is not bool for key in SOURCE_FLAGS):
        return False
    for key in EXTRA_FLAGS:
        if (version == 1 or key in flags) and type(flags.get(key)) is not bool:
            return False
    if "pages_match_expected" not in record:
        return False
    match = record["pages_match_expected"]
    if match is not None and type(match) is not bool:
        return False
    if "expected_pages" not in record:
        return False
    result, expected = record.get("result_pages"), record["expected_pages"]
    if type(result) is not int or result < 0:
        return False
    if expected is not None and (type(expected) is not int or expected < 0):
        return False
    # Source treats expected_pages=0 as unknown; current v1 distinguishes zero.
    wanted = (expected == result if expected is not None else None) if version == 1 else (expected == result if expected else None)
    return match is wanted


def full_ok(record):
    """Preserve source metric: matched page count, no error/summary/truncation."""
    return record["pages_match_expected"] is True and not any(
        record["flags"][key] for key in SOURCE_FLAGS[:3])


def read_records(root, flagged=None):
    directory = root / "jobs"
    if redirected(directory) or (directory.exists() and not directory.is_dir()):
        raise ValueError("Expected an unlinked jobs directory")
    records, invalid = [], []
    for path in sorted(directory.glob("*.integrity.json")):
        job_id = path.name[:-len(".integrity.json")]
        if flagged is not None and job_id not in flagged:
            continue
        if redirected(path) or not path.is_file():
            raise ValueError("Refusing linked/non-regular integrity sidecar")
        before = path.stat()
        try:
            with path.open(encoding="utf-8") as stream:
                record = json.load(stream)
        except (ValueError, UnicodeError):
            record = None
        if before != path.stat():
            raise ValueError("Sidecar changed during read; retry with Textum closed")
        if not job_id or not valid_record(record, job_id):
            invalid.append(job_id)
        else:
            records.append(record)
    return records, invalid


def main(argv=None):
    parser = argparse.ArgumentParser(description="Metadata-only integrity sidecar summary; does not verify current OCR results. Never writes files or DB rows.")
    parser.add_argument("--data-root", type=Path, help="Existing data root; otherwise read existing platform settings")
    parser.add_argument("--flagged-only", action="store_true", help="Only jobs with completed Markdown truncation log markers; uses this same data root and R-17b scoping")
    args = parser.parse_args(argv)
    try:
        root = (args.data_root or default_data_root()).expanduser().resolve(strict=True)
        flagged, ignored = None, 0
        if args.flagged_only:
            connection = connect(root)
            try:
                rows = [dict(row) for row in connection.execute("SELECT id FROM jobs")]
            finally:
                connection.close()
            counts, ignored, _ = collect(root, rows)
            # Unlike reset's optional env default, source flagged-only is ALWAYS
            # final truncation, never just a nontruncated Markdown summary.
            flagged = {job_id for job_id, value in counts.items() if value["md_trunc_warn_pages"]}
        records, invalid = read_records(root, flagged)
        print("metadata_only_unverified True")
        print(f"flagged_only {args.flagged_only}")
        if args.flagged_only:
            print(f"ignored_unattributed_events {ignored}")
        print(f"sidecars_invalid {len(invalid)}")
        for job_id in invalid[:50]:
            print(f"invalid_job_id {job_id!r}")
        if len(invalid) > 50:
            print(" ...")
        if not records:
            print("No integrity records found (valid records matching selection).")
            return 2
        totals = Counter(jobs_total=len(records))
        for record in records:
            totals["jobs_full_ok"] += full_ok(record)
            totals["jobs_pages_mismatch"] += record["pages_match_expected"] is False
            for flag in SOURCE_FLAGS + EXTRA_FLAGS:
                totals[f"jobs_{flag}"] += record["flags"].get(flag, False)
        for key in TOTALS:
            print(key, totals[key])
        not_ok = [record["job_id"] for record in records if not full_ok(record)]
        if not_ok:
            print("jobs_not_full_ok", len(not_ok))
            for job_id in not_ok[:50]:
                print(f"  {job_id!r}")
            if len(not_ok) > 50:
                print(" ...")
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Integrity summary failed: {str(error)!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
