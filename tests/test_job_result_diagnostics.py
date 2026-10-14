"""Typed v2 diagnostics through real worker, review, storage and text export."""

import copy
import importlib
import os
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.models.job_result import (
    build_fresh_page_result, load_job, save_job, normalize_v2_job_payload,
    normalize_ocr_diagnostics,
)
from app.utils import gpu_resource_manager as resources


def states():
    base = {"engine": "kosmos-2.5", "status": "processed", "output_kind": "full_transcription"}
    strategy = {"axis": "horizontal", "tiles": 4, "overlap_ratio": 0.12, "prompt": "<ocr>", "adaptive_attempts": True}
    return [
        base,
        {**base, "status": "skipped", "skip_reason": "no_valid_text_sections", "skip_details": {
            "should_skip": True, "reason_code": "regions_below_min_area", "message": "No valid regions",
            "region_count": 1, "valid_region_count": 0, "small_region_count": 1,
            "avg_confidence": 0.7, "max_region_area_ratio": 0.001, "total_region_area_ratio": 0.001,
            "regions": [{"bbox": [1, 2, 3, 4], "confidence": 0.7, "label": "text", "area_ratio": 0.001, "valid": False}]}, "manual_override": False},
        {**base, "status": "error", "error": "unrecovered failure"},
        {**base, "recovery_events": [{"kind": "cpu_retry", "reason": "CUDA out of memory", "device": "cpu", "succeeded": True}]},
        {**base, "tile_strategy": strategy, "recovery_events": [{"kind": "tiling", "reason": "context exhausted", "strategy": strategy, "succeeded": True}]},
        {**base, "output_kind": "summary", "truncated": False, "recovery_events": [{"kind": "markdown_fallback", "reason": "tiling exhausted", "succeeded": True}]},
        {**base, "output_kind": "partial", "truncated": True, "manual_override": True},
    ]


class DiagnosticSchemaTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-diagnostics-"))
        self.path = os.path.join(self.directory, "job.json")
        self.page = build_fresh_page_result("1.2", "generated.png", ["==editable=="],
                                          [{"line_id": 0, "text": "raw", "bbox": [1, 2, 10, 12]}])
        self.job = {"_version": 2, "pages": [self.page]}

    def test_existing_v2_remains_valid_without_diagnostics(self):
        save_job(self.path, self.job)
        self.assertEqual(load_job(self.path), self.job)
        self.assertNotIn("ocr_diagnostics", load_job(self.path))

    def test_all_states_round_trip_without_mutating_annotations(self):
        for diagnostics in states():
            self.page["ocr_diagnostics"] = diagnostics
            before = copy.deepcopy(self.job)
            save_job(self.path, self.job)
            loaded = load_job(self.path)
            self.assertEqual(loaded, before)
            self.assertEqual(self.job, before)
            loaded["pages"][0]["lines"] = ["edited"]
            loaded["pages"][0]["done"] = True
            save_job(self.path, loaded)
            again = load_job(self.path)["pages"][0]
            self.assertEqual(again["ocr_diagnostics"], diagnostics)
            self.assertEqual(again["original_annotated"], self.page["original_annotated"])
            self.assertEqual(again["line_map"], [0])

    def test_nested_diagnostics_are_independent_copies(self):
        original = states()[1]
        normalized = normalize_ocr_diagnostics(original)
        normalized["skip_details"]["regions"][0]["bbox"][0] = 99
        self.assertEqual(original["skip_details"]["regions"][0]["bbox"][0], 1)

    def test_job_fallbacks_round_trip_separately_from_page_recovery(self):
        self.job["ocr_diagnostics"] = {"cpu_fallbacks": [{"model": "yolo", "reason": "Insufficient GPU memory"}]}
        save_job(self.path, self.job)
        loaded = load_job(self.path)
        self.assertEqual(loaded, self.job)
        self.assertNotIn("ocr_diagnostics", loaded["pages"][0])
        loaded["ocr_diagnostics"]["cpu_fallbacks"][0]["reason"] = "changed"
        self.assertEqual(self.job["ocr_diagnostics"]["cpu_fallbacks"][0]["reason"], "Insufficient GPU memory")

    def test_unknown_diagnostic_keys_are_rejected_not_whitelisted(self):
        for diagnostics in ({**states()[0], "opaque": {"anything": True}},
                            {**states()[0], "recovery_events": [{"kind": "cpu_retry", "reason": "OOM", "opaque": 1}]}):
            with self.assertRaises(ValueError):
                normalize_ocr_diagnostics(diagnostics)
        self.job["ocr_diagnostics"] = {"arbitrary": True}
        with self.assertRaises(ValueError):
            normalize_v2_job_payload(self.job)

    def test_missing_identity_and_wrong_scalar_types_are_rejected(self):
        for invalid in (None, [], {}, {"engine": "trocr"}, {"engine": "unknown", "status": "processed"},
                        {"engine": "trocr", "status": "unknown"}, {**states()[0], "manual_override": 1},
                        {**states()[0], "truncated": "false"}, {**states()[0], "recovery_events": "events"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_ocr_diagnostics(invalid)

    def test_error_and_skipped_states_require_explanations(self):
        for invalid in ({"engine": "trocr", "status": "error"}, {**states()[0], "error": "old error"},
                        {"engine": "trocr", "status": "skipped"}, {**states()[0], "skip_reason": " "}):
            with self.assertRaises(ValueError):
                normalize_ocr_diagnostics(invalid)

    def test_invalid_nested_details_and_nonfinite_numbers_are_rejected(self):
        for value in (float("nan"), float("inf"), -1, True, "0.1", 10**1000):
            diagnostics = copy.deepcopy(states()[1])
            diagnostics["skip_details"]["max_region_area_ratio"] = value
            with self.assertRaises(ValueError):
                normalize_ocr_diagnostics(diagnostics)
        for key, value in (("tiles", 0), ("tiles", True), ("axis", "diagonal"), ("overlap_ratio", 1)):
            diagnostics = copy.deepcopy(states()[4])
            diagnostics["tile_strategy"][key] = value
            with self.assertRaises(ValueError):
                normalize_ocr_diagnostics(diagnostics)
        diagnostics = copy.deepcopy(states()[1])
        diagnostics["skip_details"]["regions"][0]["bbox"] = [0, 1]
        with self.assertRaises(ValueError):
            normalize_ocr_diagnostics(diagnostics)

    def test_invalid_save_leaves_previous_result_untouched(self):
        save_job(self.path, self.job)
        self.page["ocr_diagnostics"] = {"engine": "trocr", "status": "error"}
        with self.assertRaises(ValueError):
            save_job(self.path, self.job)
        self.assertNotIn("ocr_diagnostics", load_job(self.path)["pages"][0])

    def test_legacy_schemas_stay_rejected_and_unknown_page_fields_stay_dropped(self):
        for invalid in ([self.page], {"_version": 1, "pages": [self.page]}):
            with self.assertRaises(ValueError):
                normalize_v2_job_payload(invalid)
        self.page["legacy_flag"] = True
        self.assertNotIn("legacy_flag", normalize_v2_job_payload(self.job)["pages"][0])

    def test_summary_without_annotations_keeps_unmapped_lines(self):
        page = build_fresh_page_result("2", "", ["summary", "more summary"], [])
        page["ocr_diagnostics"] = states()[5]
        save_job(self.path, {"_version": 2, "pages": [page]})
        loaded = load_job(self.path)["pages"][0]
        self.assertEqual(loaded["line_map"], [None, None])
        self.assertEqual(loaded["original_annotated"], [])


class DiagnosticConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        directory = TemporaryDirectory(prefix="textum-diagnostic-import-")
        cls.addClassCleanup(directory.cleanup)
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": directory.name,
                                     "YOLO_OFFLINE": "true", "HF_HUB_OFFLINE": "1"}):
            cls.app = QApplication.instance() or QApplication([])
            cls.jobs = importlib.import_module("app.controller.job")
            cls.review = importlib.import_module("app.views.review")
            cls.export = importlib.import_module("app.controller.export")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-diagnostic-consumer-"))
        self.image = os.path.join(self.directory, "generated.png")
        Image.new("RGB", (16, 16), "white").save(self.image)
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.enterContext(patch.object(resources.torch.cuda, "is_available", return_value=False))

    def page(self, diagnostics=None):
        page = build_fresh_page_result("1.2", self.image, ["==editable=="],
                                      [{"line_id": 0, "text": "raw", "bbox": [1, 2, 10, 12]}])
        if diagnostics is not None:
            page["ocr_diagnostics"] = diagnostics
        return page

    def worker(self, engine="printed", input_type="single_image"):
        return self.jobs.JobWorker("job", input_type, self.image, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", "job"), job_type=engine, use_churro3b=False)

    def test_all_six_worker_routes_persist_engine_and_job_fallbacks(self):
        for engine, prefix in (("printed", "kosmos"), ("handwritten", "trocr")):
            for input_type, suffix in (("single_image", "single_image"), ("folder", "image_folder"), ("pdf", "pdf")):
                model = "trocr" if engine == "handwritten" else "kosmos-2.5"
                def recognize(*args, **kwargs):
                    resources.select_model_device(model)
                    resources.select_model_device(model)
                    return [self.page()]
                worker = self.worker(engine, input_type)
                failures = []
                worker.failed.connect(lambda *args: failures.append(args))
                with patch.object(self.jobs, f"run_{prefix}_{suffix}", new=recognize):
                    worker.run()
                self.assertEqual(failures, [])
                job = load_job(os.path.join(self.directory, "jobs", "job.json"))
                self.assertEqual(job["pages"][0]["ocr_diagnostics"]["engine"], model)
                self.assertEqual(job["ocr_diagnostics"]["cpu_fallbacks"], [{"model": model, "reason": "No CUDA available"}])
                self.assertNotIn("recovery_events", job["pages"][0]["ocr_diagnostics"])

    def test_worker_preserves_native_states_but_rejects_active_failure(self):
        for diagnostics in states():
            worker = self.worker()
            failures = []
            worker.failed.connect(lambda *args: failures.append(args))
            with patch.object(self.jobs, "run_kosmos_single_image", return_value=[self.page(diagnostics)]), \
                 patch.object(self.jobs, "save_job", wraps=save_job) as save:
                worker.run()
            if diagnostics["status"] == "error":
                self.assertEqual(len(failures), 1)
                save.assert_not_called()
            else:
                self.assertEqual(failures, [])
                self.assertEqual(load_job(os.path.join(self.directory, "jobs", "job.json"))["pages"][0]["ocr_diagnostics"], diagnostics)

    def test_worker_cancel_and_legacy_page_error_do_not_save(self):
        for result, cancelled in ((None, True), ([{**self.page(), "error": "failed"}], False)):
            worker = self.worker()
            failures = []
            worker.failed.connect(lambda *args: failures.append(args))
            with patch.object(self.jobs, "run_kosmos_single_image", return_value=result), patch.object(self.jobs, "save_job") as save:
                worker.run()
            self.assertEqual(len(failures), 0 if cancelled else 1)
            save.assert_not_called()

    def test_review_edit_done_reload_and_text_export_preserve_every_state(self):
        if sys.platform == "darwin":
            from qframelesswindow.mac import MacFramelessWindowBase
            # Offscreen winId is not an NSView. Only native decoration is
            # stubbed; widgets and all review/persistence methods remain real.
            self.enterContext(patch.object(MacFramelessWindowBase, "updateFrameless"))
            self.enterContext(patch.object(MacFramelessWindowBase, "setSystemTitleBarButtonVisible"))
        path = os.path.join(self.directory, "job.json")
        settings = SimpleNamespace(working_directory=self.directory, editor_font_size=12, show_review_help_dialog=False)
        for diagnostics in states():
            page = self.page(diagnostics)
            job = {"_version": 2, "pages": [page], "ocr_diagnostics": {"cpu_fallbacks": [{"model": "yolo", "reason": "No CUDA"}]}}
            save_job(path, job)
            with patch.object(self.review, "Settings", return_value=settings):
                view = self.review.JobReviewWindow(path)
                try:
                    view.load_json_fast(path)
                    view._populate_pages_selector()
                    view._apply_page(0)
                    self.assertEqual(view._pages[0]["ocr_diagnostics"], diagnostics)
                    view.text_edit.setPlainText("==edited==")
                    view._save_current_page()
                    view._toggle_done_current_page()
                    loaded = load_job(path)
                    self.assertEqual(loaded["pages"][0]["lines"], ["==edited=="])
                    self.assertTrue(loaded["pages"][0]["done"])
                    self.assertEqual(loaded["pages"][0]["ocr_diagnostics"], diagnostics)
                    self.assertEqual(loaded["ocr_diagnostics"], job["ocr_diagnostics"])
                    self.assertEqual(loaded["pages"][0]["original_annotated"], page["original_annotated"])
                    self.assertEqual(loaded["pages"][0]["line_map"], [0])
                    view.load_json_fast(path)
                    view._apply_page(0)
                    exported = self.export.load_and_parse_json_export_data(path)
                    output = os.path.join(self.directory, "export.txt")
                    success, message = self.export.export_pages_data(exported, output, "txt")
                    self.assertTrue(success, message)
                    with open(output, encoding="utf-8") as stream:
                        self.assertEqual(stream.read().strip(), "===== Page 1 =====\nedited")
                finally:
                    with patch.object(view, "_is_current_page_modified", return_value=False):
                        view.close()


    def test_review_summary_partial_notice_persists_after_edits_and_clears_on_normal_page(self):
        if sys.platform == "darwin":
            from qframelesswindow.mac import MacFramelessWindowBase
            self.enterContext(patch.object(MacFramelessWindowBase, "updateFrameless"))
            self.enterContext(patch.object(MacFramelessWindowBase, "setSystemTitleBarButtonVisible"))
        path = os.path.join(self.directory, "summary.json")
        pages = []
        for kind in ("summary", "partial", "full_transcription"):
            page = build_fresh_page_result(str(len(pages) + 1), self.image, ["summary text"], [])
            page["ocr_diagnostics"] = {"engine": "kosmos-2.5", "status": "processed", "output_kind": kind,
                "truncated": kind == "partial"}
            pages.append(page)
        save_job(path, {"_version": 2, "pages": pages, "ocr_diagnostics": {
            "input_pages": 1, "expected_pages": 7, "job_type": "printed", "input_type": "single_image"}})
        settings = SimpleNamespace(working_directory=self.directory, editor_font_size=12, show_review_help_dialog=False)
        with patch.object(self.review, "Settings", return_value=settings):
            view = self.review.JobReviewWindow(path)
            try:
                view.load_json_fast(path)
                for index, expected in ((0, "Summary output"), (1, "Truncated partial output")):
                    view._apply_page(index)
                    self.assertFalse(view.ocr_output_notice.isHidden())
                    self.assertIn(expected, view.ocr_output_notice.text())
                    self.assertIn("No bounding boxes", view.ocr_output_notice.text())
                    self.assertEqual(view.with_regions, [])
                    view.text_edit.setPlainText("edited text without label")
                    view._save_current_page()
                    self.assertIn(expected, view.ocr_output_notice.text())
                    self.assertEqual(load_job(path)["pages"][index]["ocr_diagnostics"], pages[index]["ocr_diagnostics"])
                    from app.utils.ocr_integrity import read_integrity
                    summary = read_integrity(path)
                    self.assertEqual(summary["expected_pages"], 7)
                    self.assertEqual(summary["input_pages"], 1)
                    self.assertFalse(summary["pages_match_expected"])
                view._apply_page(2)
                self.assertTrue(view.ocr_output_notice.isHidden())
                self.assertEqual(view.ocr_output_notice.text(), "")
                view.load_json_fast(path)
                view._apply_page(1)
                self.assertIn("Truncated partial output", view.ocr_output_notice.text())
            finally:
                with patch.object(view, "_is_current_page_modified", return_value=False):
                    view.close()


    def test_review_skipped_page_notice_and_empty_export_preserve_page_identity(self):
        if sys.platform == "darwin":
            from qframelesswindow.mac import MacFramelessWindowBase
            self.enterContext(patch.object(MacFramelessWindowBase, "updateFrameless"))
            self.enterContext(patch.object(MacFramelessWindowBase, "setSystemTitleBarButtonVisible"))
        path = os.path.join(self.directory, "skipped.json")
        page = build_fresh_page_result("1.2", self.image, [], [])
        diagnostics = {"engine": "kosmos-2.5", "status": "skipped", "skip_reason": "no_valid_text_sections",
            "skip_details": {"should_skip": True, "reason_code": "no_regions_detected", "message": "No text blocks were detected."}}
        page["ocr_diagnostics"] = diagnostics
        normal = self.page({"engine": "kosmos-2.5", "status": "processed", "output_kind": "full_transcription"})
        save_job(path, {"_version": 2, "pages": [page, normal]})
        settings = SimpleNamespace(working_directory=self.directory, editor_font_size=12, show_review_help_dialog=False)
        with patch.object(self.review, "Settings", return_value=settings):
            view = self.review.JobReviewWindow(path)
            try:
                view.load_json_fast(path)
                view._apply_page(0)
                self.assertIn("OCR skipped", view.ocr_output_notice.text())
                self.assertIn("No text blocks", view.ocr_output_notice.text())
                self.assertFalse(view.ocr_output_notice.isHidden())
                self.assertEqual(view.text_edit.toPlainText(), "")
                self.assertEqual(view.with_regions, [])
                view._save_current_page()
                self.assertEqual(load_job(path)["pages"][0]["ocr_diagnostics"], diagnostics)
                view._apply_page(1)
                self.assertTrue(view.ocr_output_notice.isHidden())
                output = os.path.join(self.directory, "skipped.txt")
                success, message = self.export.export_pages_data(self.export.load_and_parse_json_export_data(path), output, "txt")
                self.assertTrue(success, message)
                with open(output, encoding="utf-8") as stream:
                    text = stream.read()
                self.assertIn("===== Page 1 =====", text)
                self.assertIn("===== Page 2 =====", text)
            finally:
                with patch.object(view, "_is_current_page_modified", return_value=False):
                    view.close()


if __name__ == "__main__":
    unittest.main()
