"""Metadata-only OCR integrity summaries; result/sidecar writes are not a transaction."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re

from app.utils.file_io import atomic_write_json


def count_input_pages(input_type, input_path):
    try:
        if input_type == "single_image":
            return 1 if Path(input_path).is_file() else None
        if input_type == "folder":
            from app.modules.preprocessing import _list_image_files
            return len(_list_image_files(input_path))
        if input_type == "pdf":
            from fitz import open as open_pdf
            with open_pdf(input_path) as document:
                return document.page_count
    except Exception:
        pass
    return None


def count_generated_pages(directory):
    try:
        return sum(path.is_file() and bool(re.fullmatch(r"PAGE\d+(?:\.\d+)?\.jpg", path.name, re.I))
                   for path in Path(directory).iterdir())
    except OSError:
        return None


def result_signature(path):
    stat = Path(path).stat()
    return (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _result_digest(path):
    digest = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_integrity_summary(job_id, job):
    """Counts/flags only: never serialize lines, paths, annotations or error text."""
    pages = job["pages"]
    metadata = job.get("ocr_diagnostics") or {}
    diagnostics = [page.get("ocr_diagnostics") or {} for page in pages]
    events = [event for diagnostic in diagnostics for event in diagnostic.get("recovery_events", [])]
    skips = [diagnostic for diagnostic in diagnostics if diagnostic.get("status") == "skipped"]
    expected = metadata.get("expected_pages")
    ids = [page["page_id"] for page in pages]
    return {
        "_version": 1, "job_id": str(job_id), "job_type": metadata.get("job_type"),
        "input_type": metadata.get("input_type"), "input_pages": metadata.get("input_pages"),
        "expected_pages": expected, "result_pages": len(pages),
        "pages_match_expected": expected == len(pages) if expected is not None else None,
        "flags": {"any_error": any(d.get("status") == "error" for d in diagnostics),
            "any_md_fallback": any(d.get("output_kind") == "summary" for d in diagnostics) or any(e["kind"] == "markdown_fallback" for e in events),
            "any_md_truncated": any(d.get("truncated", False) for d in diagnostics),
            "any_tiling_recovery": any(e["kind"] == "tiling" for e in events),
            "fewer_generated_than_input": (expected is not None and metadata.get("input_pages") is not None
                                           and expected < metadata["input_pages"]),
            "duplicate_page_ids": len(set(ids)) != len(ids)},
        "counts": {"cpu_fallback_events": len(metadata.get("cpu_fallbacks", [])),
            "cpu_retry_events": sum(e["kind"] == "cpu_retry" for e in events),
            "tiling_recovery_events": sum(e["kind"] == "tiling" for e in events),
            "markdown_fallback_events": sum(e["kind"] == "markdown_fallback" for e in events),
            "text_line_counts": [len(page["lines"]) for page in pages],
            "region_counts": [len(page["original_annotated"]) for page in pages],
            "skipped_pages": len(skips), "processed_pages": len(pages) - len(skips),
            "override_reprocessed_pages": sum(bool(d.get("manual_override")) for d in diagnostics),
            "skip_reason_counts": dict(Counter((d.get("skip_details") or {}).get("reason_code") or d.get("skip_reason") or "unknown" for d in skips))},
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def write_integrity(result_path, job):
    path = Path(result_path)
    summary = build_integrity_summary(path.stem, job)
    before = result_signature(path)
    digest = _result_digest(path)
    # save_job writes canonical indent=4 JSON. Do not bind counts from this
    # in-memory job to a different result replaced before signature capture.
    expected_digest = sha256(json.dumps(job, indent=4).encode("utf-8")).hexdigest()
    if digest != expected_digest:
        raise RuntimeError("Result does not match the job used for integrity summary")
    if before != result_signature(path):
        raise RuntimeError("Result changed while building integrity summary")
    summary["result_sha256"] = digest
    summary["result_signature"] = list(before)
    atomic_write_json(path.with_suffix(".integrity.json"), summary)


def read_integrity(result_path, *, verify_digest=True):
    """Reject legacy/mismatched/corrupt sidecars; never trust stale skip counts."""
    try:
        path = Path(result_path)
        with open(path.with_suffix(".integrity.json"), encoding="utf-8") as stream:
            summary = json.load(stream)
        before = result_signature(path)
        if (summary.get("_version") != 1 or summary.get("job_id") != path.stem
            or summary.get("result_signature") != list(before)
            or not re.fullmatch(r"[0-9a-f]{64}", str(summary.get("result_sha256", "")))
            or verify_digest and summary["result_sha256"] != _result_digest(path)
            or before != result_signature(path)):
            return None
        # Shape/count validation before presenting data from an untrusted file.
        count = summary["result_pages"]
        counts = summary["counts"]
        if type(count) is not int or count < 0:
            return None
        for field in ("skipped_pages", "processed_pages", "override_reprocessed_pages",
                      "cpu_fallback_events", "cpu_retry_events", "tiling_recovery_events", "markdown_fallback_events"):
            if type(counts[field]) is not int or counts[field] < 0:
                return None
        if counts["skipped_pages"] + counts["processed_pages"] != count:
            return None
        expected = summary["expected_pages"]
        if expected is not None and (type(expected) is not int or expected < 0):
            return None
        if summary["pages_match_expected"] is not (expected == count if expected is not None else None):
            return None
        physical = summary["input_pages"]
        if physical is not None and (type(physical) is not int or physical < 0):
            return None
        if (not isinstance(summary["flags"], dict) or set(summary["flags"]) != {
            "any_error", "any_md_fallback", "any_md_truncated", "any_tiling_recovery",
            "duplicate_page_ids", "fewer_generated_than_input"}
            or any(type(value) is not bool for value in summary["flags"].values())):
            return None
        reasons = counts["skip_reason_counts"]
        if (not isinstance(reasons, dict) or any(not isinstance(k, str) or not k
            or type(v) is not int or v < 0 for k, v in reasons.items())
            or sum(reasons.values()) != counts["skipped_pages"]):
            return None
        for field in ("text_line_counts", "region_counts"):
            if len(counts[field]) != count or any(type(v) is not int or v < 0 for v in counts[field]):
                return None
        return summary
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
