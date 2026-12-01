#!/usr/bin/env python3
"""Seed a Textum jobs.db with synthetic jobs for UI development and testing.

Matches the current JobDB schema, valid job statuses (pending, running,
complete, cancelled, error), and optional canonical v2 result JSON plus
integrity sidecar generation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import uuid

# Ensure project root is on sys.path so 'app' imports work when run directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.models.job_db import Job, JobDB
from app.models.job_result import build_fresh_page_result, save_job
from app.models.settings import Settings
from app.utils.ocr_integrity import write_integrity

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
JOB_TYPES = ("printed", "handwritten")
LANGUAGES = ("German", "English", "Dutch", "Unset")
ROTATIONS = (0, 90, 180, 270)
STATUSES = ("pending", "pending", "pending", "complete", "error", "cancelled", "running")
ERROR_MESSAGES = (
    "failed to load image",
    "ocr timeout",
    "gpu out of memory",
    "required model weights are not installed",
)


def _discover_samples(samples_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Collect image files, PDF files, and folders for matching input_type values."""
    images: list[Path] = []
    pdfs: list[Path] = []
    folders: list[Path] = []

    if samples_dir.is_dir():
        folders.append(samples_dir)
        for entry in sorted(samples_dir.iterdir()):
            if entry.is_file():
                suffix = entry.suffix.lower()
                if suffix in IMAGE_EXTENSIONS:
                    images.append(entry)
                elif suffix == ".pdf":
                    pdfs.append(entry)
            elif entry.is_dir() and not entry.name.startswith("."):
                folders.append(entry)

    # Fall back to tracked branding assets if local test-inputs/ is absent
    fallback_image = PROJECT_ROOT / "resources" / "branding" / "textum-T-icon.png"
    if not images and fallback_image.is_file():
        images.append(fallback_image)
    if not folders and fallback_image.parent.is_dir():
        folders.append(fallback_image.parent)

    return images, pdfs, folders


def _pick_input(
    rng: random.Random,
    images: list[Path],
    pdfs: list[Path],
    folders: list[Path],
) -> tuple[str, str]:
    choices: list[tuple[str, list[Path]]] = []
    if images:
        choices.append(("single_image", images))
    if pdfs:
        choices.append(("pdf", pdfs))
    if folders:
        choices.append(("folder", folders))
    if not choices:
        return "single_image", str(PROJECT_ROOT / "resources" / "branding" / "textum-T-icon.png")

    input_type, pool = rng.choice(choices)
    return input_type, str(rng.choice(pool))


def _write_v2_stub_result(
    jobs_dir: Path,
    job_id: str,
    job_type: str,
    input_type: str,
    preview_image: str,
) -> Path:
    """Write a minimal valid v2 job result JSON and its integrity sidecar."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    result_path = jobs_dir / f"{job_id}.json"

    sample_lines = [
        f"Seeded sample line 1 for {job_id[:8]}",
        "Second transcribed line for review UI testing.",
    ]
    original_annotated = [
        {"line_id": 0, "text": sample_lines[0], "bbox": [20, 20, 420, 56]},
        {"line_id": 1, "text": sample_lines[1], "bbox": [20, 68, 460, 104]},
    ]
    page = build_fresh_page_result(
        page_id="PAGE0001.jpg",
        image_path=preview_image,
        lines=sample_lines,
        original_annotated=original_annotated,
    )
    page["ocr_diagnostics"] = {
        "status": "processed",
        "engine": "churro3b" if job_type == "handwritten" else "kosmos-2.5",
        "output_kind": "full_transcription",
        "truncated": False,
        "recovery_events": [],
    }

    payload = {
        "_version": 2,
        "pages": [page],
        "ocr_diagnostics": {
            "job_type": job_type,
            "input_type": input_type,
            "input_pages": 1,
            "expected_pages": 1,
            "cpu_fallbacks": [],
        },
    }
    save_job(str(result_path), payload)
    write_integrity(result_path, payload)
    return result_path


def generate_jobs(
    count: int = 200,
    *,
    working_dir: Path | None = None,
    samples_dir: Path | None = None,
    clear: bool = False,
    write_results: bool = False,
    seed: int | None = None,
) -> Path:
    if working_dir is not None:
        working_dir.mkdir(parents=True, exist_ok=True)
        settings = SimpleNamespace(working_directory=str(working_dir))
    else:
        settings = Settings()

    db = JobDB(settings)
    if clear:
        print("Clearing existing jobs...")
        db.clear_all_jobs()
        print("Database cleared.")

    resolved_samples = samples_dir if samples_dir is not None else (PROJECT_ROOT / "test-inputs" / "BA_TEST")
    images, pdfs, folders = _discover_samples(resolved_samples)
    preview_fallback = str(images[0]) if images else str(PROJECT_ROOT / "resources" / "branding" / "textum-T-icon.png")

    rng = random.Random(seed)
    now = datetime.now()
    jobs_dir = Path(settings.working_directory) / "jobs"

    for i in range(count):
        job_id = str(uuid.uuid4())
        name = f"Job {i + 1:03d}"
        job_type = rng.choice(JOB_TYPES)
        input_type, input_path = _pick_input(rng, images, pdfs, folders)

        # Space seeded jobs one day apart at 12:00 so sorting/grouping is predictable
        added_time_dt = now.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=i)
        added_time = added_time_dt.isoformat()
        status = rng.choice(STATUSES)

        start_time = None
        end_time = None
        if status in {"running", "complete", "error", "cancelled"}:
            start_dt = added_time_dt + timedelta(minutes=rng.randint(0, 120))
            start_time = start_dt.isoformat()
            if status in {"complete", "error", "cancelled"}:
                end_time = (start_dt + timedelta(minutes=rng.randint(1, 90))).isoformat()

        error_message = rng.choice(ERROR_MESSAGES) if status == "error" else None

        json_path = None
        if status == "complete" and write_results:
            preview_image = input_path if input_type == "single_image" else preview_fallback
            json_path = str(_write_v2_stub_result(jobs_dir, job_id, job_type, input_type, preview_image))

        job = Job(
            id=job_id,
            name=name,
            job_type=job_type,
            input_type=input_type,
            input_path=input_path,
            added_time=added_time,
            status=status,
            start_time=start_time,
            end_time=end_time,
            error_message=error_message,
            json_path=json_path,
            main_language=rng.choice(LANGUAGES),
            double_pages=bool(rng.randint(0, 1)),
            selected_rotation=rng.choice(ROTATIONS),
        )
        db.add_job(job)

    db_path = Path(settings.working_directory) / "jobs.db"
    print(f"Inserted {count} jobs into {db_path}")
    return db_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed Textum jobs.db with synthetic development jobs")
    parser.add_argument("-n", "--count", type=int, default=200, help="Number of jobs to insert (default: 200)")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing rows in jobs.db before inserting seeded jobs",
    )
    parser.add_argument(
        "--working-dir",
        type=Path,
        default=None,
        help="Target working directory containing jobs.db (defaults to Settings.working_directory)",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=None,
        help="Directory of sample images/PDFs (defaults to test-inputs/BA_TEST)",
    )
    parser.add_argument(
        "--write-results",
        action="store_true",
        help="Also write canonical v2 JSON results and .integrity.json sidecars for complete jobs",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible jobs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.count < 0:
        raise SystemExit("--count must be non-negative")
    generate_jobs(
        count=args.count,
        working_dir=args.working_dir,
        samples_dir=args.samples_dir,
        clear=args.clear,
        write_results=args.write_results,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
