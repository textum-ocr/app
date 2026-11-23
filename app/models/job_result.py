"""Canonical v2 job JSON model.

The application only supports wrapped v2 job files. Users must run the
migration script before opening older job results.
"""

from typing import TypedDict, Literal, get_args, get_origin, get_type_hints, is_typeddict
from types import UnionType
from math import isfinite
from difflib import SequenceMatcher
import logging

from app.utils.file_io import atomic_write_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TypedDicts
# ---------------------------------------------------------------------------

class OriginalAnnotatedEntry(TypedDict):
    line_id: int
    text: str        # raw OCR text, NO ==markers==
    bbox: list       # [x0, y0, x1, y1]


class CPUFallback(TypedDict):
    model: Literal["trocr", "kosmos-2.5", "yolo", "churro3b"]
    reason: str


class TileStrategy(TypedDict):
    axis: Literal["horizontal", "vertical"]
    tiles: int
    overlap_ratio: float
    prompt: str


class AdaptiveTileStrategy(TileStrategy, total=False):
    adaptive_attempts: bool


class RecoveryEvent(TypedDict):
    kind: Literal["cpu_retry", "tiling", "markdown_fallback"]
    reason: str


class OCRRecoveryEvent(RecoveryEvent, total=False):
    device: Literal["cpu", "cuda"]
    succeeded: bool
    strategy: AdaptiveTileStrategy


class ScreeningRegion(TypedDict):
    bbox: list[float]
    confidence: float
    label: str
    area_ratio: float
    valid: bool


class ScreeningDetails(TypedDict, total=False):
    should_skip: bool
    reason_code: str
    message: str
    region_count: int
    valid_region_count: int
    small_region_count: int
    avg_confidence: float | None
    max_region_area_ratio: float
    total_region_area_ratio: float
    regions: list[ScreeningRegion]


class OCRDiagnosticIdentity(TypedDict):
    engine: Literal["trocr", "kosmos-2.5", "churro3b"]
    status: Literal["processed", "skipped", "error"]


class OCRDiagnostics(OCRDiagnosticIdentity, total=False):
    error: str
    skip_reason: str
    skip_details: ScreeningDetails
    manual_override: bool
    recovery_events: list[OCRRecoveryEvent]
    tile_strategy: AdaptiveTileStrategy
    output_kind: Literal["full_transcription", "summary", "partial"]
    truncated: bool


class JobOCRDiagnostics(TypedDict, total=False):
    # Job-wide observations, not claims about the device used by every page.
    cpu_fallbacks: list[CPUFallback]
    input_pages: int | None
    expected_pages: int | None
    job_type: Literal["printed", "handwritten"]
    input_type: Literal["single_image", "folder", "pdf"]


class PageResultFields(TypedDict):
    page_id: str
    image_path: str
    done: bool
    lines: list              # list[str] – user-editable, may contain ==markers==
    line_map: list           # list[int | None] – parallel to lines
    original_annotated: list # list[OriginalAnnotatedEntry]


class PageResultV2(PageResultFields, total=False):
    ocr_diagnostics: OCRDiagnostics


class JobResultFields(TypedDict):
    _version: int
    pages: list              # list[PageResultV2]


class JobResultV2(JobResultFields, total=False):
    ocr_diagnostics: JobOCRDiagnostics


def _typed_diagnostic(value, expected, path):
    """Validate/copy only explicitly declared diagnostics, never opaque payloads."""
    if is_typeddict(expected):
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        fields = get_type_hints(expected)
        if set(value) - fields.keys() or expected.__required_keys__ - value.keys():
            raise ValueError(f"{path} has unknown or missing required fields")
        return {key: _typed_diagnostic(item, fields[key], f"{path}.{key}") for key, item in value.items()}
    origin, args = get_origin(expected), get_args(expected)
    if origin is Literal:
        if type(value) is not str or value not in args:
            raise ValueError(f"{path} must be one of {args}")
    elif origin is list:
        if not isinstance(value, list):
            raise ValueError(f"{path} must be a list")
        result = [_typed_diagnostic(item, args[0], f"{path}[{i}]") for i, item in enumerate(value)]
        if path.endswith(".bbox") and len(result) != 4:
            raise ValueError(f"{path} must contain four coordinates")
        return result
    elif origin is UnionType:
        if value is None and type(None) in args:
            return None
        return _typed_diagnostic(value, next(arg for arg in args if arg is not type(None)), path)
    elif expected is float:
        try:
            valid = type(value) in (int, float) and isfinite(value) and value >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{path} must be a finite nonnegative number")
        if (path.endswith("overlap_ratio") and value >= 1) or (path.endswith(("confidence", "max_region_area_ratio")) and value > 1):
            raise ValueError(f"{path} is outside its valid range")
        return float(value)
    elif type(value) is not expected:
        raise ValueError(f"{path} must be {expected.__name__}")
    if expected is int and (value < 0 or (path.endswith(".tiles") and value < 1)):
        raise ValueError(f"{path} is outside its valid range")
    if expected is str and not value.strip():
        raise ValueError(f"{path} must not be empty")
    return value


def normalize_ocr_diagnostics(value: object) -> OCRDiagnostics:
    result = _typed_diagnostic(value, OCRDiagnostics, "ocr_diagnostics")
    if result["status"] == "error":
        if not result.get("error"):
            raise ValueError("error diagnostics require an active error")
    elif "error" in result:
        raise ValueError("processed/skipped diagnostics cannot contain an active error; use recovery_events")
    if result["status"] == "skipped" and not result.get("skip_reason"):
        raise ValueError("skipped diagnostics require a skip_reason")
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_job(path: str) -> JobResultV2:
    """Load a wrapped v2 job file.

    Older schemas are intentionally rejected. Users must run
    ``scripts/migrate_job_schema_v1_to_v2.py`` first.
    """
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return normalize_v2_job_payload(data)


def save_job(path: str, job: JobResultV2) -> str | None:
    """Validate *job* and write it atomically to *path*.

    Validation and result write errors propagate. Once the result is committed,
    return an optional warning if its integrity metadata could not be refreshed.
    """
    job = validate_job(job)
    atomic_write_json(path, job)
    if "expected_pages" in (job.get("ocr_diagnostics") or {}):
        from app.utils.ocr_integrity import write_integrity
        try:
            write_integrity(path, job)
        except (OSError, RuntimeError) as error:
            warning = f"The result was saved, but integrity metadata could not be updated: {error}"
            logger.warning("%s (result: %s)", warning, path)
            return warning
    return None


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalize_v2_job_payload(data: object) -> JobResultV2:
    """Normalize a wrapped v2 payload and reject older schemas."""
    if not isinstance(data, dict):
        raise ValueError(
            "Unsupported job schema. Expected a wrapped v2 object; run "
            "scripts/migrate_job_schema_v1_to_v2.py first."
        )
    if data.get("_version") != 2:
        raise ValueError(
            f"Unsupported job schema version {data.get('_version')!r}. "
            "Run scripts/migrate_job_schema_v1_to_v2.py first."
        )
    pages = data.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Invalid v2 job: 'pages' must be a list")
    result = {"_version": 2, "pages": [_normalize_v2_page(page) for page in pages]}
    if "ocr_diagnostics" in data:
        result["ocr_diagnostics"] = _typed_diagnostic(data["ocr_diagnostics"], JobOCRDiagnostics, "job.ocr_diagnostics")
    return result


def _normalize_v2_page(page: object) -> PageResultV2:
    if not isinstance(page, dict):
        raise ValueError("Invalid v2 job: each page must be an object")

    raw_lines = page.get("lines")
    if not isinstance(raw_lines, list):
        raise ValueError("Invalid v2 job: page 'lines' must be a list")
    lines = [str(x) for x in raw_lines]

    raw_line_map = page.get("line_map")
    if not isinstance(raw_line_map, list):
        raise ValueError("Invalid v2 job: page 'line_map' must be a list")
    if len(raw_line_map) != len(lines):
        raise ValueError("Invalid v2 job: len(lines) must equal len(line_map)")
    line_map = [int(x) if isinstance(x, int) else None for x in raw_line_map]

    raw_original = page.get("original_annotated")
    if not isinstance(raw_original, list):
        raise ValueError("Invalid v2 job: page 'original_annotated' must be a list")
    original_annotated = []
    for i, entry in enumerate(raw_original):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid v2 job: original_annotated[{i}] must be an object")
        line_id = entry.get("line_id")
        if not isinstance(line_id, int):
            raise ValueError(f"Invalid v2 job: original_annotated[{i}].line_id must be an int")
        original_annotated.append({
            "line_id": line_id,
            "text": str(entry.get("text") or ""),
            "bbox": list(entry.get("bbox") or []),
        })

    result = {
        "page_id": str(page.get("page_id") or "1"),
        "image_path": str(page.get("image_path") or ""),
        "done": bool(page.get("done")),
        "lines": lines,
        "line_map": line_map,
        "original_annotated": original_annotated,
    }
    if "ocr_diagnostics" in page:
        result["ocr_diagnostics"] = normalize_ocr_diagnostics(page["ocr_diagnostics"])
    return result


def _identity_line_map(original_annotated: list) -> "list[int | None]":
    """One-to-one map for freshly OCR'd pages with no user edits."""
    return [e["line_id"] for e in original_annotated]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def validate_job(job: JobResultV2) -> JobResultV2:
    """Validate structure and invariants.  Returns the job if valid.

    Raises ValueError describing the first problem found.
    """
    if not isinstance(job, dict):
        raise ValueError("job must be a dict")
    if job.get("_version") != 2:
        raise ValueError(f"expected _version=2, got {job.get('_version')!r}")
    pages = job.get("pages")
    if not isinstance(pages, list):
        raise ValueError("job['pages'] must be a list")
    if "ocr_diagnostics" in job:
        _typed_diagnostic(job["ocr_diagnostics"], JobOCRDiagnostics, "job.ocr_diagnostics")
    for i, page in enumerate(pages):
        if not isinstance(page, dict):
            raise ValueError(f"pages[{i}] is not a dict")
        if "ocr_diagnostics" in page:
            normalize_ocr_diagnostics(page["ocr_diagnostics"])
        lines   = page.get("lines",   [])
        lm      = page.get("line_map", [])
        oa      = page.get("original_annotated", [])
        if not isinstance(lines, list):
            raise ValueError(f"pages[{i}]['lines'] must be a list")
        if not isinstance(lm, list):
            raise ValueError(f"pages[{i}]['line_map'] must be a list")
        if len(lines) != len(lm):
            raise ValueError(
                f"pages[{i}]: len(lines)={len(lines)} != len(line_map)={len(lm)}"
            )
        valid_ids = {e["line_id"] for e in oa if isinstance(e, dict) and "line_id" in e}
        for j, lid in enumerate(lm):
            if lid is not None and lid not in valid_ids:
                raise ValueError(
                    f"pages[{i}]: line_map[{j}]={lid} references unknown line_id"
                )
        # fill done default
        if "done" not in page:
            page["done"] = False
    return job


def transform_line_map(
    old_lines: "list[str]",
    old_map: "list[int | None]",
    new_lines: "list[str]",
) -> "list[int | None]":
    """Produce a flattened line_map after the user edits the editor document.

    This is the persisted view of the richer live line-group tracking model.
    Merged lines collapse to None because a flat line_map cannot represent more
    than one original source line per editor line.
    """
    return line_groups_to_line_map(
        transform_line_groups(old_lines, line_map_to_line_groups(old_map), new_lines)
    )


def sync_live_line_map(
    previous_live_lines: "list[str]",
    current_line_map: "list[int | None]",
    new_lines: "list[str]",
    force_realign: bool = False,
) -> "tuple[list[int | None], list[str]]":
    """Update the live editor line map for the current document state.

    Same-line-count edits preserve the existing mapping because bbox ownership
    should not change when only text content changes. Structural edits, or an
    explicit realign request, rebuild the mapping via transform_line_map.
    """
    line_groups, live_lines = sync_live_line_groups(
        previous_live_lines,
        line_map_to_line_groups(current_line_map),
        new_lines,
        force_realign=force_realign,
    )
    return line_groups_to_line_map(line_groups), live_lines


def line_map_to_line_groups(line_map: "list[int | None]") -> "list[list[int | None]]":
    """Convert persisted one-to-one mappings to live line groups."""
    if not isinstance(line_map, list):
        return []
    groups = []
    for line_id in line_map:
        groups.append([line_id] if isinstance(line_id, int) else [None])
    return groups


def line_groups_to_line_map(line_groups: "list[list[int | None]]") -> "list[int | None]":
    """Collapse live line groups to the persisted flat line_map format."""
    result = []
    for group in _normalize_line_groups(line_groups, len(line_groups)):
        if len(group) == 1 and isinstance(group[0], int):
            result.append(group[0])
        else:
            result.append(None)
    return result


def transform_line_groups(
    old_lines: "list[str]",
    old_line_groups: "list[list[int | None]]",
    new_lines: "list[str]",
) -> "list[list[int | None]]":
    """Transform live line groups after editor edits.

    Unlike the flat line_map, live groups preserve merged source-line ownership
    so that a later split can restore the original mapping.
    """
    if not old_lines and not new_lines:
        return []
    if not old_lines:
        return [[None] for _ in new_lines]
    if not new_lines:
        return []

    old_line_groups = _normalize_line_groups(old_line_groups, len(old_lines))
    result = [[None] for _ in new_lines]
    matcher = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                result[j1 + offset] = list(old_line_groups[i1 + offset])
        elif tag == "replace":
            # Replace spans are where split/merge semantics happen.
            redistributed = _redistribute_line_groups(old_line_groups[i1:i2], j2 - j1)
            for offset, group in enumerate(redistributed):
                result[j1 + offset] = group
        elif tag == "insert":
            for offset in range(j2 - j1):
                result[j1 + offset] = [None]
        # delete drops the removed groups entirely
    return result


def sync_live_line_groups(
    previous_live_lines: "list[str]",
    current_line_groups: "list[list[int | None]]",
    new_lines: "list[str]",
    force_realign: bool = False,
) -> "tuple[list[list[int | None]], list[str]]":
    """Update live line groups for the current editor state."""
    normalized_groups = _normalize_line_groups(current_line_groups, len(previous_live_lines))
    if new_lines == previous_live_lines:
        return [list(group) for group in normalized_groups], list(previous_live_lines)

    needs_realign = (
        force_realign
        or len(new_lines) != len(previous_live_lines)
        or len(normalized_groups) != len(previous_live_lines)
    )
    if not needs_realign:
        return [list(group) for group in normalized_groups], list(new_lines)

    return transform_line_groups(previous_live_lines, normalized_groups, new_lines), list(new_lines)


def _normalize_line_groups(
    line_groups: "list[list[int | None]]",
    expected_length: int,
) -> "list[list[int | None]]":
    normalized: list[list[int | None]] = []
    if isinstance(line_groups, list):
        for group in line_groups[:expected_length]:
            normalized.append(_normalize_line_group(group))
    while len(normalized) < expected_length:
        normalized.append([None])
    return normalized


def _normalize_line_group(group: object) -> "list[int | None]":
    if not isinstance(group, list) or not group:
        return [None]
    normalized = []
    for token in group:
        normalized.append(token if isinstance(token, int) else None)
    return normalized or [None]


def _redistribute_line_groups(
    old_line_groups: "list[list[int | None]]",
    new_count: int,
) -> "list[list[int | None]]":
    if new_count <= 0:
        return []
    old_count = len(old_line_groups)
    if old_count == 0:
        return [[None] for _ in range(new_count)]
    if old_count == new_count:
        return [list(_normalize_line_group(group)) for group in old_line_groups]
    if old_count == 1:
        # One old line became many editor lines (split).
        return _split_line_group(old_line_groups[0], new_count)
    if new_count == 1:
        # Many old lines became one editor line (merge).
        return [_merge_line_groups(old_line_groups)]
    # Many to many replacements are underdetermined; preserve ordering by merging
    # then spreading tokens across the new span.
    return _split_line_group(_merge_line_groups(old_line_groups), new_count)


def _merge_line_groups(old_line_groups: "list[list[int | None]]") -> "list[int | None]":
    merged: list[int | None] = []
    for group in old_line_groups:
        merged.extend(_normalize_line_group(group))
    return merged or [None]


def _split_line_group(group: "list[int | None]", new_count: int) -> "list[list[int | None]]":
    if new_count <= 0:
        return []
    tokens = _normalize_line_group(group)
    positions = _spread_token_positions(len(tokens), new_count)
    result = [[] for _ in range(new_count)]
    for token, position in zip(tokens, positions):
        result[position].append(token)
    return [item if item else [None] for item in result]


def _spread_token_positions(token_count: int, line_count: int) -> "list[int]":
    if token_count <= 0 or line_count <= 0:
        return []
    if token_count == 1:
        return [0]
    # Evenly distribute token ownership from first to last target line.
    # This keeps split/un-split behavior stable and deterministic.
    return [round(index * (line_count - 1) / (token_count - 1)) for index in range(token_count)]


def build_fresh_page_result(
    page_id: str,
    image_path: str,
    lines: list,
    original_annotated: list,
) -> PageResultV2:
    """Build a PageResultV2 for freshly OCR'd output with no prior edits.

    line_map is set to one-to-one with original_annotated because OCR output
    has not been edited yet.
    """
    oa_map = _identity_line_map(original_annotated)
    # Pad with None for any lines that have no original_annotated entry
    # (e.g. error-message lines produced when OCR fails on a page).
    if len(oa_map) < len(lines):
        oa_map = oa_map + [None] * (len(lines) - len(oa_map))
    return {
        "page_id":            page_id,
        "image_path":         image_path,
        "done":               False,
        "lines":              lines,
        "line_map":           oa_map,
        "original_annotated": original_annotated,
    }
