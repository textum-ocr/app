"""Integrity counts/provenance with temporary jobs, no model assets or user data."""

import os
import sys
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.models.job_result import build_fresh_page_result, load_job, save_job
from app.utils.file_io import atomic_write_json
from app.utils import ocr_integrity as integrity


class OCRIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-integrity-"))
        self.path = Path(self.directory) / "jobs" / "job.json"
        page = build_fresh_page_result("1", "private-path", ["SENSITIVE OCR TEXT"],
            [{"line_id": 0, "text": "SENSITIVE RAW TEXT", "bbox": [1, 2, 3, 4]}])
        page["ocr_diagnostics"] = {"engine": "kosmos-2.5", "status": "processed", "output_kind": "summary",
            "manual_override": True, "recovery_events": [
                {"kind": kind, "reason": "PRIVATE RECOVERY REASON", "succeeded": True}
                for kind in ("cpu_retry", "tiling", "markdown_fallback")]}
        skipped = build_fresh_page_result("2", "private-path", [], [])
        skipped["ocr_diagnostics"] = {"engine": "kosmos-2.5", "status": "skipped", "skip_reason": "no_valid_text_sections",
            "skip_details": {"reason_code": "no_regions_detected"}}
        self.job = {"_version": 2, "pages": [page, skipped], "ocr_diagnostics": {
            "input_pages": 1, "expected_pages": 2, "job_type": "printed", "input_type": "single_image",
            "cpu_fallbacks": [{"model": "kosmos-2.5", "reason": "PRIVATE CPU REASON"}]}}

    def test_counts_flags_and_metadata_only_output(self):
        save_job(self.path, self.job)
        summary = integrity.read_integrity(self.path)
        self.assertEqual(summary["input_pages"], 1)
        self.assertEqual(summary["expected_pages"], 2)
        self.assertTrue(summary["pages_match_expected"])
        self.assertEqual(summary["counts"]["skipped_pages"], 1)
        self.assertEqual(summary["counts"]["processed_pages"], 1)
        self.assertEqual(summary["counts"]["text_line_counts"], [1, 0])
        self.assertEqual(summary["counts"]["region_counts"], [1, 0])
        for key in ("cpu_fallback_events", "cpu_retry_events", "tiling_recovery_events", "markdown_fallback_events", "override_reprocessed_pages"):
            self.assertEqual(summary["counts"][key], 1)
        self.assertTrue(summary["flags"]["any_md_fallback"])
        serialized = json.dumps(summary)
        for secret in ("SENSITIVE", "PRIVATE", "private-path", "bbox"):
            self.assertNotIn(secret, serialized)

    def test_independent_expected_count_unknown_zero_and_duplicate_ids(self):
        self.job["ocr_diagnostics"]["expected_pages"] = 3
        self.assertFalse(integrity.build_integrity_summary("job", self.job)["pages_match_expected"])
        self.job["ocr_diagnostics"]["input_pages"] = 4
        self.assertTrue(integrity.build_integrity_summary("job", self.job)["flags"]["fewer_generated_than_input"])
        self.job["ocr_diagnostics"]["expected_pages"] = None
        self.assertIsNone(integrity.build_integrity_summary("job", self.job)["pages_match_expected"])
        self.job["pages"][1]["page_id"] = "1"
        self.assertTrue(integrity.build_integrity_summary("job", self.job)["flags"]["duplicate_page_ids"])
        self.job["pages"] = []
        self.job["ocr_diagnostics"]["expected_pages"] = 0
        self.assertTrue(integrity.build_integrity_summary("job", self.job)["pages_match_expected"])

    def test_input_counts_match_current_folder_extensions_and_pdf_pages(self):
        image = Path(self.directory) / "image.png"
        with Image.new("RGB", (2, 2)) as pixels:
            pixels.save(image)
        self.assertEqual(integrity.count_input_pages("single_image", image), 1)
        self.assertEqual(integrity.count_input_pages("folder", self.directory), 1)
        self.assertIsNone(integrity.count_input_pages("folder", image))
        import pypdfium2 as pdfium
        pdf = Path(self.directory) / "generated.pdf"
        document = pdfium.PdfDocument.new()
        try:
            document.new_page(200, 200).close()
            document.new_page(200, 200).close()
            document.save(str(pdf))
        finally:
            document.close()
        self.assertEqual(integrity.count_input_pages("pdf", pdf), 2)
        # PDFium is a strict PDF parser and rejects non-PDF image files.
        self.assertIsNone(integrity.count_input_pages("pdf", image))
        self.assertIsNone(integrity.count_input_pages("pdf", image.with_suffix(".missing")))

    def test_generated_split_count_excludes_debug_or_unrelated_images(self):
        with Image.new("RGB", (2, 2)) as pixels:
            for name in ("PAGE1.1.jpg", "PAGE1.2.jpg", "PAGE2.jpg", "line1.jpg", "other.jpg"):
                pixels.save(Path(self.directory) / name)
        self.assertEqual(integrity.count_generated_pages(self.directory), 3)
        self.assertIsNone(integrity.count_generated_pages(Path(self.directory) / "missing"))

    def test_changed_result_rejects_stale_sidecar(self):
        save_job(self.path, self.job)
        self.job["pages"][0]["lines"] = ["changed"]
        atomic_write_json(self.path, self.job)
        self.assertIsNone(integrity.read_integrity(self.path))

    def test_review_style_save_preserves_counts_events_and_refreshes_digest(self):
        save_job(self.path, self.job)
        previous = integrity.read_integrity(self.path)
        loaded = load_job(self.path)
        loaded["pages"][0]["lines"] = ["edited", "more"]
        loaded["pages"][0]["line_map"] = [0, None]
        loaded["pages"][0]["done"] = True
        save_job(self.path, loaded)
        refreshed = integrity.read_integrity(self.path)
        self.assertEqual(refreshed["expected_pages"], previous["expected_pages"])
        self.assertEqual(refreshed["input_pages"], previous["input_pages"])
        self.assertEqual(refreshed["counts"]["markdown_fallback_events"], 1)
        self.assertEqual(refreshed["counts"]["text_line_counts"], [2, 0])
        self.assertNotEqual(refreshed["result_sha256"], previous["result_sha256"])
        self.assertEqual(load_job(self.path)["pages"][0]["ocr_diagnostics"], self.job["pages"][0]["ocr_diagnostics"])

    def test_sidecar_write_failure_leaves_atomic_result_but_no_trusted_stale_counts(self):
        save_job(self.path, self.job)
        self.job["pages"][0]["lines"] = ["new"]
        with patch.object(integrity, "atomic_write_json", side_effect=OSError("sidecar write failed")):
            warning = save_job(self.path, self.job)
        self.assertIn("sidecar write failed", warning)
        self.assertEqual(load_job(self.path)["pages"][0]["lines"], ["new"])
        self.assertIsNone(integrity.read_integrity(self.path))

    def test_wrong_job_digest_malformed_counts_and_legacy_sidecars_are_untrusted(self):
        save_job(self.path, self.job)
        summary = integrity.read_integrity(self.path)
        sidecar = self.path.with_suffix(".integrity.json")
        for modified in ({**summary, "job_id": "other"}, {**summary, "result_sha256": "bad"},
                         {**summary, "counts": {**summary["counts"], "skipped_pages": -1}},
                         {**summary, "pages_match_expected": False}, {"expected_pages": 2}):
            atomic_write_json(sidecar, modified)
            self.assertIsNone(integrity.read_integrity(self.path))

    def test_replaced_result_cannot_be_bound_to_different_in_memory_job(self):
        save_job(self.path, self.job)
        different = load_job(self.path)
        different["pages"][0]["lines"] = ["replacement"]
        atomic_write_json(self.path, different)
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            integrity.write_integrity(self.path, self.job)

    def test_invalid_counts_rejected_and_old_jobs_do_not_invent_expected_metadata(self):
        for value in (-1, True, "2"):
            self.job["ocr_diagnostics"]["expected_pages"] = value
            with self.assertRaises(ValueError):
                save_job(self.path, self.job)
        self.job.pop("ocr_diagnostics")
        save_job(self.path, self.job)
        self.assertFalse(self.path.with_suffix(".integrity.json").exists())

    def test_job_list_uses_valid_counts_and_cache_not_disk_reads_during_paint(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        from app.views.job_list_model import JobListModel
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            app = QApplication.instance() or QApplication([])
        save_job(self.path, self.job)
        row = SimpleNamespace(id="job", status="complete", json_path=str(self.path), name="Job", job_type="printed", input_type="single_image", added_time=None)
        model = JobListModel()
        with patch("app.views.job_list_model.read_integrity", wraps=integrity.read_integrity) as read:
            with patch.object(integrity, "_result_digest", side_effect=AssertionError("UI must not read OCR result bytes")):
                model.set_jobs([row])
            self.assertIn("Page Stats: 1 skipped / 2 total", model.data(model.index(0), model.COMPLETENESS_ROLE))
            self.assertIn("summary/partial", model.data(model.index(0), Qt.AccessibleTextRole))
            for _ in range(5):
                model.data(model.index(0), Qt.ToolTipRole)
            model.set_jobs([row])
            self.assertEqual(read.call_count, 1)
            self.job["pages"][0]["lines"] = ["changed"]
            atomic_write_json(self.path, self.job)
            model.set_jobs([row])
            self.assertIn("stale", model.data(model.index(0), model.COMPLETENESS_ROLE))
            self.assertEqual(read.call_count, 2)


    def test_all_six_real_worker_routes_record_independent_counts_and_sidecars(self):
        import importlib
        from PySide6.QtWidgets import QApplication
        import pypdfium2 as pdfium
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory, "HF_HUB_OFFLINE": "1"}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        inputs = Path(self.directory) / "inputs"
        inputs.mkdir()
        with Image.new("RGB", (4, 4)) as image:
            for name in ("first.png", "second.png"):
                image.save(inputs / name)
        pdf = inputs / "generated.pdf"
        document = pdfium.PdfDocument.new()
        try:
            document.new_page(200, 200).close()
            document.new_page(200, 200).close()
            document.save(str(pdf))
        finally:
            document.close()
        for job_type, prefix in (("printed", "kosmos"), ("handwritten", "trocr")):
            for input_type, suffix, input_path, input_count in (
                ("single_image", "single_image", inputs / "first.png", 1),
                ("folder", "image_folder", inputs, 2), ("pdf", "pdf", pdf, 2)):
                job_id = f"{job_type}-{input_type}"
                out = Path(self.directory) / "processed_images" / job_id
                def recognize(*args, **kwargs):
                    with Image.new("RGB", (4, 4)) as pixels:
                        for name in ("PAGE1.1.jpg", "PAGE1.2.jpg"):
                            pixels.save(out / name)
                    return [build_fresh_page_result(str(index), str(out / "PAGE1.1.jpg"), ["text"], []) for index in (1, 2)]
                worker = jobs.JobWorker(job_id, input_type, str(input_path), str(Path(self.directory) / "jobs"), str(out), job_type=job_type, use_churro3b=False)
                failures = []
                worker.failed.connect(lambda *args: failures.append(args))
                with patch.object(jobs, f"run_{prefix}_{suffix}", side_effect=recognize):
                    worker.run()
                self.assertEqual(failures, [])
                summary = integrity.read_integrity(Path(self.directory) / "jobs" / f"{job_id}.json")
                self.assertEqual(summary["input_pages"], input_count)
                self.assertEqual(summary["expected_pages"], 2)
                self.assertEqual(summary["result_pages"], 2)
                self.assertTrue(summary["pages_match_expected"])

    def test_delegate_displays_counts_without_replacing_status_or_cpu_role(self):
        from PySide6.QtWidgets import QApplication, QStyleOptionViewItem, QListView
        from PySide6.QtGui import QPixmap, QPainter
        from PySide6.QtCore import QRect, Qt
        from app.models.job_db import JobSummary
        from app.views.job_list_model import JobListModel
        from app.views.job_card_delegate import JobCardDelegate
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            app = QApplication.instance() or QApplication([])
        save_job(self.path, self.job)
        values = {key: None for key in JobSummary.__annotations__}
        values.update(id="job", name="Job", status="complete", json_path=str(self.path), job_type="printed", input_type="single_image")
        row = JobSummary(**values)
        model = JobListModel()
        model.set_jobs([row])
        self.assertEqual(model.data(model.index(0), model.CPU_FALLBACK_ROLE), "")
        self.assertEqual(model.data(model.index(0), Qt.UserRole).status, "complete")
        view = QListView()
        view.setModel(model)
        delegate = JobCardDelegate(view)
        option = QStyleOptionViewItem()
        option.rect = QRect(0, 0, 600, 400)
        option.widget = view
        pixmap = QPixmap(600, 400)
        painter = QPainter(pixmap)
        try:
            index = model.index(0)
            entries, _ = delegate._content_layout(option, index.data(Qt.UserRole),
                delegate._notices(index), option.rect.width())
            self.assertTrue(any("Page Stats: 1 skipped / 2 total" in layout.text() for layout, _, _ in entries))
            delegate.paint(painter, option, index)
        finally:
            painter.end()


if __name__ == "__main__":
    unittest.main()
