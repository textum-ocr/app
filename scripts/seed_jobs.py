import os
import sys
from pathlib import Path
import random
import uuid
from datetime import datetime, timedelta

# ensure project root is on sys.path so 'app' imports work when run directly
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.models.job_db import JobDB, Job
from app.models.settings import Settings


from typing import Sequence, TypeVar
T = TypeVar("T")

def random_choice(seq: Sequence[T]) -> T:
    return seq[random.randint(0, len(seq) - 1)]


def generate_jobs(n: int = 200) -> None:
    settings = Settings()
    db = JobDB(settings)

    # Clear existing jobs before seeding
    print("Clearing existing jobs...")
    db.clear_all_jobs()
    print("Database cleared.")

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    samples_dir = os.path.join(repo_root, "BA_TEST")

    sample_files = [
        os.path.join(samples_dir, "TEST.png"),
        os.path.join(samples_dir, "smile.jpg"),
        os.path.join(samples_dir, "flowers.webp"),
        os.path.join(samples_dir, "mann.tif"),
        os.path.join(samples_dir, "BA_test_pdf.pdf"),
    ]

    job_types = ["printed", "handwritten"]
    input_types = ["single_image", "pdf", "folder"]
    languages = ["German", "English", "Dutch", "Unset"]
    rotations = [0, 90, 180, 270]
    statuses = ["queued", "queued", "queued", "complete", "error", "cancelled", "running"]

    now = datetime.now()

    for i in range(n):
        job_id = str(uuid.uuid4())
        name = f"Job {i + 1:03d}"
        job_type = random_choice(job_types)
        input_type = random_choice(input_types)
        input_path = random_choice(sample_files)

        # Create jobs with specific times - each job added a day apart at 12:00
        # Job 001: today at 12:00 (most recent, appears first)
        # Job 002: yesterday at 12:00 (appears second)
        # Job 003: day before yesterday at 12:00 (appears third)
        # etc.
        days_ago = i  # Job 001: 0 days ago, Job 002: 1 day ago, etc.
        added_time_dt = now.replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=days_ago)
        added_time = added_time_dt.isoformat()

        status = random_choice(statuses)

        start_time = None
        end_time = None
        if status in {"running", "complete", "error", "cancelled"}:
            start_dt = added_time_dt + timedelta(minutes=random.randint(0, 120))
            start_time = start_dt.isoformat()
            if status in {"complete", "error", "cancelled"}:
                end_time = (start_dt + timedelta(minutes=random.randint(1, 90))).isoformat()

        error_message = None
        if status == "error":
            error_message = random_choice([
                "failed to load image",
                "ocr timeout",
                "gpu out of memory",
                "index out of range in self",
            ])

        json_path = None
        if status == "complete":
            json_path = os.path.join(settings.working_directory, "jobs", f"{job_id}.json")

        main_language = random_choice(languages)
        double_pages = bool(random.randint(0, 1))
        selected_rotation = random_choice(rotations)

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
            main_language=main_language,
            double_pages=double_pages,
            selected_rotation=selected_rotation,
        )

        db.add_job(job)

    print(f"inserted {n} jobs into {os.path.join(settings.working_directory, 'jobs.db')}")


if __name__ == "__main__":
    random.seed()
    generate_jobs(200)


