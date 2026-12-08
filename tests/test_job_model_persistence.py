"""Tests for per-job model persistence, SQLite migration, restart fidelity, and job card labels."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication, QListView, QStyleOptionViewItem

from app.controller.job import JobController
from app.models.job_db import Job, JobDB, JobSummary
from app.views.job_card_delegate import JobCardDelegate


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class JobModelPersistenceTests(unittest.TestCase):
    def test_existing_jobs_db_without_model_id_column_migrates_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                CREATE TABLE jobs (
                    id VARCHAR PRIMARY KEY,
                    name VARCHAR NOT NULL,
                    job_type VARCHAR,
                    input_type VARCHAR,
                    input_path VARCHAR,
                    added_time VARCHAR,
                    status VARCHAR,
                    start_time VARCHAR,
                    end_time VARCHAR,
                    error_message VARCHAR,
                    json_path VARCHAR,
                    main_language VARCHAR,
                    double_pages BOOLEAN,
                    selected_rotation INTEGER
                )
                """
            )
            conn.execute(
                """
                INSERT INTO jobs (id, name, job_type, input_type, input_path, added_time, status, main_language)
                VALUES ('legacy-1', 'Old Job', 'handwritten', 'single_image', 'page.jpg', '2026-12-01T10:00:00', 'error', 'Dutch')
                """
            )
            conn.commit()
            conn.close()

            job_db = JobDB(SimpleNamespace(working_directory=tmp))
            migrated = job_db.get_job("legacy-1")
            self.assertIsNotNone(migrated)
            self.assertEqual(migrated.name, "Old Job")
            self.assertIsNone(migrated.model_id)

            summaries = job_db.list_job_summaries()
            self.assertEqual(len(summaries), 1)
            self.assertIsNone(summaries[0].model_id)

    def test_restart_uses_original_job_model_even_after_home_selection_changes(self):
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "page.jpg"
            input_file.write_bytes(b"img")

            settings = SimpleNamespace(
                working_directory=tmp,
                max_concurrent_jobs=3,
                auto_start_jobs=False,
                enable_notification_sound=False,
                selected_handwritten_model="trocr",
                selected_printed_model="kosmos-2.5",
                reload=MagicMock(),
                get_selected_model=lambda jt: "trocr" if jt == "handwritten" else "kosmos-2.5",
            )
            job_db = JobDB(settings)
            job_db.add_job(
                Job(
                    id="churro-job-1",
                    name="churro testrun",
                    job_type="handwritten",
                    input_type="single_image",
                    input_path=str(input_file),
                    added_time="2026-12-07T16:37:50",
                    status="error",
                    error_message="No module named 'transformers.models.audioflamingo3'",
                    main_language="Dutch",
                    double_pages=False,
                    selected_rotation=0,
                    model_id="churro3b",
                )
            )

            created_workers = []

            class FakeWorker:
                def __init__(self, *args, **kwargs):
                    self.job_id = args[0]
                    self.model_id = kwargs.get("model_id")
                    self.completed = MagicMock()
                    self.failed = MagicMock()
                    self.cpu_fallback = MagicMock()
                    self.cuda_fault = MagicMock()
                    self.finished = MagicMock()
                    created_workers.append(self)

                def start(self):
                    pass

            with (
                patch("app.controller.job.validate_job_models", return_value=(True, None, None)) as mock_validate,
                patch("app.controller.job.JobWorker", side_effect=FakeWorker),
                patch("app.controller.job.cuda_is_available", return_value=False),
            ):
                controller = JobController(settings)
                restarted = controller.restart_job("churro-job-1")

            self.assertTrue(restarted)
            self.assertEqual(len(created_workers), 1)
            self.assertEqual(created_workers[0].model_id, "churro3b")
            mock_validate.assert_called_once_with("handwritten", "churro3b")

    def test_legacy_job_without_model_id_uses_selected_model_and_persists_it(self):
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            input_file = Path(tmp) / "page.jpg"
            input_file.write_bytes(b"img")

            settings = SimpleNamespace(
                working_directory=tmp,
                max_concurrent_jobs=3,
                auto_start_jobs=False,
                enable_notification_sound=False,
                reload=MagicMock(),
                get_selected_model=lambda jt: "trocr" if jt == "handwritten" else "kosmos-2.5",
            )
            job_db = JobDB(settings)
            job_db.add_job(
                Job(
                    id="legacy-job-1",
                    name="legacy",
                    job_type="handwritten",
                    input_type="single_image",
                    input_path=str(input_file),
                    added_time="2026-12-07T16:00:00",
                    status="pending",
                    main_language="Unset",
                    double_pages=False,
                    selected_rotation=0,
                    model_id=None,
                )
            )

            created_workers = []

            class FakeWorker:
                def __init__(self, *args, **kwargs):
                    self.job_id = args[0]
                    self.model_id = kwargs.get("model_id")
                    self.completed = MagicMock()
                    self.failed = MagicMock()
                    self.cpu_fallback = MagicMock()
                    self.cuda_fault = MagicMock()
                    self.finished = MagicMock()
                    created_workers.append(self)

                def start(self):
                    pass

            with (
                patch("app.controller.job.validate_job_models", return_value=(True, None, None)),
                patch("app.controller.job.JobWorker", side_effect=FakeWorker),
                patch("app.controller.job.cuda_is_available", return_value=False),
            ):
                controller = JobController(settings)
                self.assertTrue(controller.start_job("legacy-job-1"))

            self.assertEqual(created_workers[0].model_id, "trocr")
            self.assertEqual(job_db.get_job("legacy-job-1").model_id, "trocr")

    def test_job_card_delegate_displays_model_next_to_language(self):
        _ensure_qapp()
        view = QListView()
        self.addCleanup(view.deleteLater)
        delegate = JobCardDelegate(view)
        option = QStyleOptionViewItem()
        option.rect = QRect(0, 0, 800, 200)

        cases = [
            ("handwritten", "churro3b", "Model: Churro3B"),
            ("handwritten", "trocr", "Model: TrOCR"),
            ("printed", "kosmos-2.5", "Model: Kosmos-2.5"),
            ("printed", None, "Model: Kosmos-2.5"),
            ("handwritten", None, "Model: N/A"),
        ]
        for job_type, model_id, expected_label in cases:
            with self.subTest(job_type=job_type, model_id=model_id):
                job = JobSummary(
                    id="j1",
                    name="Test Job",
                    job_type=job_type,
                    input_type="single_image",
                    input_path="page.jpg",
                    added_time="2026-12-07T16:37:50",
                    status="complete",
                    start_time=None,
                    end_time=None,
                    error_message=None,
                    json_path=None,
                    main_language="Dutch",
                    double_pages=False,
                    selected_rotation=0,
                    model_id=model_id,
                )
                entries, _height = delegate._content_layout(option, job, [], 800)
                meta_line = entries[1][0].text()
                self.assertIn(f"Language: Dutch  |  {expected_label}", meta_line)


if __name__ == "__main__":
    unittest.main()
