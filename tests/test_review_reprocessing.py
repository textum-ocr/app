"""R-15 processed-page OCR and actual asynchronous review/persistence contracts."""

import copy
import importlib
import os
import sys
import time
import unittest
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from PySide6.QtCore import QRect, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.models.job_result import build_fresh_page_result, load_job, save_job
from app.utils import gpu_resource_manager as resources, log_context
from app.utils.ocr_integrity import read_integrity


class ReviewReprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = TemporaryDirectory(prefix="textum-reprocess-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": config.name,
                                     "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true"}):
            cls.app = QApplication.instance() or QApplication([])
            cls.review = importlib.import_module("app.views.review")
            cls.kosmos = importlib.import_module("app.modules.kosmos")
            cls.jobs = importlib.import_module("app.controller.job")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-reprocess-"))
        self.image = os.path.join(self.directory, "PAGE3.2.jpg")
        Image.new("RGB", (24, 20), "white").save(self.image)
        self.path = os.path.join(self.directory, "job.json")
        skipped = build_fresh_page_result("3.2", self.image, [], [])
        skipped["done"] = True
        skipped["ocr_diagnostics"] = {"engine": "kosmos-2.5", "status": "skipped",
            "manual_override": False, "skip_reason": "no_valid_text_sections",
            "skip_details": {"message": "Only tiny regions", "valid_region_count": 0},
            "recovery_events": [{"kind": "cpu_retry", "reason": "earlier OOM", "device": "cpu", "succeeded": True}]}
        other = build_fresh_page_result("4", self.image, ["prior edits", ""],
                                       [{"line_id": 0, "text": "original", "bbox": [1, 2, 20, 15]}])
        self.job = {"_version": 2, "pages": [skipped, other], "ocr_diagnostics": {
            "input_pages": 3, "expected_pages": 6, "job_type": "printed", "input_type": "pdf",
            "cpu_fallbacks": [{"model": "yolo", "reason": "prior CPU"}]}}
        save_job(self.path, self.job)
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        if sys.platform == "darwin":
            from qframelesswindow.mac import MacFramelessWindowBase
            self.enterContext(patch.object(MacFramelessWindowBase, "updateFrameless"))
            self.enterContext(patch.object(MacFramelessWindowBase, "setSystemTitleBarButtonVisible"))
        settings = SimpleNamespace(working_directory=self.directory, editor_font_size=12, show_review_help_dialog=False)
        self.enterContext(patch.object(self.review, "Settings", return_value=settings))
        self.enterContext(patch.object(self.review, "validate_engine_ready", return_value=(True, None, None)))
        self.dialog = self.enterContext(patch.object(self.review, "MessageBox"))
        self.dialog.return_value.exec.return_value = True
        self.view = self.review.JobReviewWindow(self.path, main_language="German", job_type="printed")
        self.view.load_json_fast(self.path)
        self.view._populate_pages_selector()
        self.view._apply_page(0)
        self.errors = []
        self.enterContext(patch.object(self.view, "_show_reprocess_error", side_effect=self.errors.append))
        self.release = Event()
        self.addCleanup(self.cleanup_view)

    def cleanup_view(self):
        self.release.set()
        if self.view._reprocess_worker is not None:
            self.view._cancel_page_reprocessing()
            self.pump(lambda: self.view._reprocess_worker is None)
        with patch.object(self.view, "_is_current_page_modified", return_value=False):
            self.view.close()

    def pump(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.002)
        self.app.processEvents()
        self.assertTrue(predicate(), "Timed out waiting for queued worker/UI signals")

    def result(self, kind="full_transcription"):
        return {"page_id": "3.2", "image_path": self.image, "lines": ["==recognized=="],
            "original_annotated": [{"line_id": 0, "text": "recognized", "bbox": [1, 2, 20, 15]}],
            "ocr_diagnostics": {"engine": "kosmos-2.5", "status": "processed", "output_kind": kind,
                "manual_override": True, "recovery_events": [{"kind": "tiling", "reason": "new tiling", "succeeded": True}]}}

    def run_ui(self, result=None, error=None):
        with patch.object(self.kosmos, "run_kosmos_processed_page", return_value=result or self.result(), side_effect=error):
            self.view._treat_current_page_as_text()
            self.pump(lambda: self.view._reprocess_worker is None)

    def test_success_preserves_identity_unrelated_edits_counts_and_history(self):
        self.assertEqual(self.view.treat_as_text_btn.text(), "Re-run OCR")
        tooltip = self.view.treat_as_text_btn.toolTip()
        for explanation in ("selected page", "text screening", "confirm", "manual edits",
                            "bounding boxes", "Done state", "cancel"):
            self.assertIn(explanation, tooltip)
        self.run_ui()
        self.assertEqual(self.view.treat_as_text_btn.text(), "Re-run OCR")
        self.assertEqual(self.errors, [])
        saved = load_job(self.path)
        page = saved["pages"][0]
        self.assertEqual(page["page_id"], "3.2")
        self.assertEqual(page["image_path"], self.image)
        self.assertEqual(page["lines"], ["==recognized=="])
        self.assertEqual(page["line_map"], [0])
        self.assertFalse(page["done"])
        self.assertEqual(saved["pages"][1], self.job["pages"][1])
        self.assertEqual(saved["ocr_diagnostics"], self.job["ocr_diagnostics"])
        diagnostics = page["ocr_diagnostics"]
        self.assertTrue(diagnostics["manual_override"])
        self.assertEqual(diagnostics["skip_details"], self.job["pages"][0]["ocr_diagnostics"]["skip_details"])
        self.assertEqual([e["reason"] for e in diagnostics["recovery_events"]], ["earlier OOM", "new tiling"])
        summary = read_integrity(self.path)
        self.assertEqual(summary["expected_pages"], 6)
        self.assertEqual(summary["input_pages"], 3)
        self.assertEqual(summary["counts"]["skipped_pages"], 0)
        self.assertEqual(summary["counts"]["override_reprocessed_pages"], 1)
        self.assertFalse(summary["pages_match_expected"])
        self.assertFalse(self.view.text_edit.isReadOnly())
        self.assertFalse(self.view.treat_as_text_btn.isHidden())
        self.view.load_json_fast(self.path)
        self.view._apply_page(0)
        self.assertEqual(self.view._pages[0]["ocr_diagnostics"], diagnostics)

    def test_confirm_decline_and_missing_image_do_not_start(self):
        self.dialog.return_value.exec.return_value = False
        with patch.object(self.review._PageReprocessWorker, "start") as start:
            self.view._treat_current_page_as_text()
            start.assert_not_called()
        self.view._pages[0]["path"] = os.path.join(self.directory, "missing.jpg")
        self.view._treat_current_page_as_text()
        self.assertIn("could not be found", self.errors[0])
        self.assertEqual(load_job(self.path), self.job)

    def test_processed_printed_page_can_be_replaced_after_confirmation(self):
        self.view._apply_page(1)
        self.assertFalse(self.view.treat_as_text_btn.isHidden())
        self.assertTrue(self.view.treat_as_text_btn.isEnabled())
        self.dialog.return_value.exec.return_value = False
        with patch.object(self.kosmos, "run_kosmos_processed_page") as recognize:
            self.view.treat_as_text_btn.click()
            self.dialog.return_value.exec.assert_called_once()
            recognize.assert_not_called()
            self.assertEqual(load_job(self.path), self.job)
        self.dialog.return_value.exec.return_value = True
        self.run_ui(result=dict(self.result(), page_id="4"))
        title, message, _parent = self.dialog.call_args.args
        self.assertEqual(title, "Re-run OCR on this page?")
        self.assertIn("manual edits", message)
        self.assertIn("clear the page's Done state", message)
        self.assertIn("locked until the run finishes", message)
        self.assertIn("review and edit other pages", message)
        self.assertIn("bypass automatic text screening", message)
        saved = load_job(self.path)
        self.assertEqual(saved["pages"][0], self.job["pages"][0])
        self.assertEqual(saved["pages"][1]["lines"], ["==recognized=="])

    def test_handwritten_page_reuses_recorded_engine(self):
        for engine, module_name, attempt in (
            ("trocr", "trocr", "_run_trocr_page"),
            ("churro3b", "churro3b", "_run_churro_page"),
        ):
            with self.subTest(engine=engine):
                self.job["ocr_diagnostics"]["job_type"] = "handwritten"
                page = self.job["pages"][1]
                page["ocr_diagnostics"] = {"engine": engine, "status": "processed"}
                page["done"] = True
                save_job(self.path, self.job)
                self.view._job_type = "handwritten"
                self.view.load_json_fast(self.path)
                self.view._apply_page(1)
                self.assertFalse(self.view.treat_as_text_btn.isHidden())
                result = dict(self.result(), page_id="4", ocr_diagnostics={
                    "engine": engine, "status": "processed", "output_kind": "full_transcription"})
                module = importlib.import_module(f"app.modules.{module_name}")
                with patch.object(module, attempt, return_value=result) as recognize:
                    self.view.treat_as_text_btn.click()
                    self.pump(lambda: self.view._reprocess_worker is None)
                self.assertNotIn("screening", self.dialog.call_args.args[1])
                recognize.assert_called_once()
                self.assertEqual(recognize.call_args.args[0], {"image_path": self.image, "page_id": "4"})
                saved = load_job(self.path)["pages"][1]
                self.assertEqual(saved["lines"], ["==recognized=="])
                self.assertFalse(saved["done"])
                self.assertEqual(saved["ocr_diagnostics"]["engine"], engine)

    def test_skipped_notice_uses_a_compact_row_and_human_readable_reason(self):
        self.view._pages[0]["ocr_diagnostics"].pop("skip_details")
        self.view._apply_page(0)
        notice = self.view.ocr_output_notice
        self.assertIn("Automatic screening found no text regions", notice.text())
        self.assertNotIn("no_valid_text_sections", notice.text())
        layout = notice.parentWidget().layout()
        layout.setGeometry(QRect(0, 0, 1400, 900))
        self.assertLess(notice.height(), 80)
        self.assertGreater(self.view.splitter.height(), 700)

    def test_ocr_controls_fit_the_ribbon_at_minimum_window_width(self):
        ribbon = self.view.ribbon
        layout = ribbon.layout()
        rerun = self.view.treat_as_text_btn
        cancel = self.view.cancel_reprocess_btn

        def assert_control_fits(button, hidden_button):
            layout.setGeometry(QRect(0, 0, self.view.minimumWidth(), ribbon.height()))
            self.assertFalse(button.isHidden())
            self.assertTrue(hidden_button.isHidden())
            self.assertEqual(button.height(), self.view.save_btn.height())
            self.assertGreaterEqual(button.width(), button.sizeHint().width())
            self.assertLess(self.view.show_boxes_switch.geometry().right(), layout.geometry().right())

        assert_control_fits(rerun, cancel)
        with patch.object(self.kosmos, "run_kosmos_processed_page",
                          side_effect=lambda *args, **kwargs: self.release.wait(5)):
            self.view._treat_current_page_as_text()
            self.assertIn("Reprocessing Page 3 (Right)…", self.view.reprocess_notice.text())
            self.assertIn("editor is locked until the run finishes", self.view.reprocess_notice.text())
            self.assertIn("review and edit other pages", self.view.reprocess_notice.text())
            self.view._show_reprocess_wait(True)
            assert_control_fits(cancel, rerun)
            self.view._cancel_page_reprocessing()
            assert_control_fits(cancel, rerun)
            self.assertIn("Cancelling OCR for Page 3 (Right)…", self.view.reprocess_notice.text())
            self.release.set()
            self.pump(lambda: self.view._reprocess_worker is None)
        assert_control_fits(rerun, cancel)
        self.assertTrue(self.view.reprocess_notice.isHidden())

    def test_worker_exception_preserves_page_and_sidecar(self):
        before = read_integrity(self.path)
        self.run_ui(error=RuntimeError("CPU retry failed"))
        self.assertEqual(self.errors, ["CPU retry failed"])
        self.assertEqual(load_job(self.path), self.job)
        self.assertEqual(read_integrity(self.path), before)
        self.assertFalse(self.view.text_edit.isReadOnly())

    def test_async_responsiveness_navigation_saved_and_unsaved_other_edits(self):
        entered = Event()
        thread_ids = []
        def recognize(*args, **kwargs):
            thread_ids.append(get_ident())
            entered.set()
            self.release.wait(5)
            return self.result()
        with patch.object(self.kosmos, "run_kosmos_processed_page", side_effect=recognize) as ocr:
            self.view._treat_current_page_as_text()
            self.pump(entered.is_set)
            refresh_icon = self.review.FluentIcon.SYNC.icon().pixmap(20, 20).toImage()
            self.assertEqual(self.view.page_selector.itemIcon(0).pixmap(20, 20).toImage(), refresh_icon)
            self.assertIn("Reprocessing Page 3 (Right)…", self.view.reprocess_notice.text())
            self.assertNotEqual(thread_ids, [get_ident()])
            self.assertTrue(self.view.text_edit.isReadOnly())
            self.assertFalse(self.view.save_btn.isEnabled())
            self.view._treat_current_page_as_text()  # duplicate click must not start
            self.assertEqual(ocr.call_count, 1)
            self.assertEqual(ocr.call_args.args[2], "German")
            ticks = []
            QTimer.singleShot(0, lambda: ticks.append(True))
            self.pump(lambda: bool(ticks))
            self.view._on_page_changed(1)
            self.assertIn("Reprocessing Page 3 (Right)…", self.view.reprocess_notice.text())
            self.assertEqual(self.view.page_selector.itemIcon(0).pixmap(20, 20).toImage(), refresh_icon)
            self.view.text_edit.setPlainText("saved other edit")
            self.view._save_current_page()
            self.view.text_edit.setPlainText("unsaved other edit\n")
            self.release.set()
            self.pump(lambda: self.view._reprocess_worker is None)
        self.assertEqual(self.view._current_page_index, 1)
        self.assertTrue(self.view.page_selector.itemIcon(0).isNull())
        self.assertEqual(self.view.text_edit.toPlainText(), "unsaved other edit\n")
        self.assertEqual(load_job(self.path)["pages"][1]["lines"], ["saved other edit"])
        self.view._save_current_page()
        self.assertEqual(load_job(self.path)["pages"][1]["lines"], ["unsaved other edit", ""])

    def test_cancellation_and_close_wait_without_destroying_running_thread(self):
        for close in (False, True):
            with self.subTest(close=close):
                self.release.clear()
                entered = Event()
                def recognize(*args, **kwargs):
                    entered.set()
                    self.release.wait(5)
                    return self.result()
                with patch.object(self.kosmos, "run_kosmos_processed_page", side_effect=recognize):
                    self.view._treat_current_page_as_text()
                    self.pump(entered.is_set)
                    if close:
                        event = QCloseEvent()
                        self.view.closeEvent(event)
                        self.assertFalse(event.isAccepted())
                    else:
                        self.view._cancel_page_reprocessing()
                        self.assertIn("Page 3 (Right)", self.view.reprocess_notice.text())
                    self.assertTrue(self.view._reprocess_worker.isRunning())
                    self.release.set()
                    self.pump(lambda: self.view._reprocess_worker is None)
                    if not close:
                        done_icon = self.review.FluentIcon.ACCEPT_MEDIUM.icon().pixmap(20, 20).toImage()
                        self.assertEqual(self.view.page_selector.itemIcon(0).pixmap(20, 20).toImage(), done_icon)
                self.assertEqual(load_job(self.path), self.job)
                self.assertEqual(self.errors, [])

    def test_conflicting_target_or_duplicate_identity_rejected(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                latest = copy.deepcopy(self.job)
                if duplicate:
                    latest["pages"].append(copy.deepcopy(latest["pages"][0]))
                else:
                    latest["pages"][0]["lines"] = ["external edit"]
                    latest["pages"][0]["line_map"] = [None]
                save_job(self.path, latest)
                self.view._treat_current_page_as_text()
                self.assertIsNone(self.view._reprocess_worker)
                self.assertEqual(load_job(self.path), latest)
                self.assertIn("on disk", self.errors[-1])

    def test_disk_target_conflict_during_inference_rejected_but_other_edits_kept(self):
        entered = Event()
        def recognize(*args, **kwargs):
            entered.set()
            self.release.wait(5)
            return self.result()
        with patch.object(self.kosmos, "run_kosmos_processed_page", side_effect=recognize):
            self.view._treat_current_page_as_text()
            self.pump(entered.is_set)
            latest = load_job(self.path)
            latest["pages"][0]["done"] = False
            latest["pages"][1]["lines"] = ["external", "edit"]
            save_job(self.path, latest)
            self.release.set()
            self.pump(lambda: self.view._reprocess_worker is None)
        self.assertEqual(load_job(self.path), latest)
        self.assertIn("changed while OCR", self.errors[-1])

    def test_summary_stays_labeled_and_new_cpu_notices_are_preserved(self):
        def recognize(*args, **kwargs):
            resources.select_model_device("kosmos-2.5")
            return self.result("summary")
        with patch.object(resources, "_preflight_model_device", return_value=("cpu", "new CPU fallback")), \
             patch.object(self.kosmos, "run_kosmos_processed_page", side_effect=recognize):
            self.view._treat_current_page_as_text()
            self.pump(lambda: self.view._reprocess_worker is None)
        self.assertIn("not a full transcription", self.view.ocr_output_notice.text())
        self.assertEqual(load_job(self.path)["ocr_diagnostics"]["cpu_fallbacks"][-1]["reason"], "new CPU fallback")

    def test_invalid_results_never_replace_page(self):
        for change in ({"page_id": "wrong"}, {"error": "unrecovered"},
                       {"ocr_diagnostics": {"engine": "kosmos-2.5", "status": "skipped", "skip_reason": "still blank"}}):
            self.run_ui({**self.result(), **change})
            self.assertEqual(load_job(self.path), self.job)
            self.assertTrue(self.errors)

    def test_save_failure_is_visible_and_does_not_update_view(self):
        with patch.object(self.review, "save_job", side_effect=OSError("write denied")):
            self.run_ui()
        self.assertIn("write denied", self.errors[0])
        self.assertEqual(load_job(self.path), self.job)
        self.assertEqual(self.view._pages[0]["ocr_diagnostics"]["status"], "skipped")

    def test_native_mixed_maps_and_manual_text_survive_failure_until_success(self):
        self.view.text_edit.setPlainText("manual skipped-page edit")
        self.run_ui(error=RuntimeError("failed"))
        self.assertEqual(load_job(self.path)["pages"][0]["lines"], ["manual skipped-page edit"])
        result = self.result()
        result["lines"] = ["regionless", "boxed"]
        result["line_map"] = [None, 0]
        self.run_ui(result)
        self.assertEqual(load_job(self.path)["pages"][0]["line_map"], [None, 0])

    def test_external_other_page_edit_survives_manual_target_save_and_success(self):
        latest = load_job(self.path)
        latest["pages"][1]["lines"] = ["external other edit", ""]
        save_job(self.path, latest)
        self.view.text_edit.setPlainText("local target edit")
        self.run_ui()
        self.assertEqual(self.errors, [])
        self.assertEqual(load_job(self.path)["pages"][1], latest["pages"][1])

    def test_reordered_results_during_inference_are_rejected(self):
        entered = Event()
        def recognize(*args, **kwargs):
            entered.set()
            self.release.wait(5)
            return self.result()
        with patch.object(self.kosmos, "run_kosmos_processed_page", side_effect=recognize):
            self.view._treat_current_page_as_text()
            self.pump(entered.is_set)
            latest = load_job(self.path)
            latest["pages"].reverse()
            save_job(self.path, latest)
            self.release.set()
            self.pump(lambda: self.view._reprocess_worker is None)
        self.assertEqual(load_job(self.path), latest)
        self.assertIn("page order changed", self.errors[-1])

    def test_missing_recorded_path_resolves_split_page_by_identity(self):
        latest = load_job(self.path)
        latest["pages"][0]["image_path"] = ""
        save_job(self.path, latest)
        self.view._images_dir = self.directory
        self.view.load_json_fast(self.path)
        self.view._apply_page(0)
        self.assertEqual(self.view._pages[0]["path"], self.image)
        self.run_ui()
        self.assertEqual(load_job(self.path)["pages"][0]["image_path"], self.image)

    def test_sidecar_failure_reports_partial_save_and_rejects_stale_summary(self):
        from app.utils import ocr_integrity
        with patch.object(ocr_integrity, "atomic_write_json", side_effect=OSError("sidecar denied")), \
             patch.object(self.view, "_show_integrity_save_warning") as warn:
            self.run_ui()
        self.assertEqual(load_job(self.path)["pages"][0]["lines"], ["==recognized=="])
        self.assertIsNone(read_integrity(self.path))
        self.assertIn("sidecar denied", warn.call_args.args[0])
        self.assertEqual(self.errors, [])
        self.assertEqual(self.view._pages[0]["lines"], ["==recognized=="])

    def test_worker_fault_notice_and_scoped_context_reach_ui_without_gpu_ops(self):
        scopes = []
        def recognize(*args, **kwargs):
            scopes.append(log_context._job_id_var.get())
            resources.report_cuda_fault("CUDA error: illegal memory access")
            resources.select_model_device("kosmos-2.5", force_cpu=True)
            return self.result()
        with patch.object(self.kosmos, "run_kosmos_processed_page", side_effect=recognize), \
             patch.object(resources.torch.cuda, "is_available", side_effect=AssertionError("post-fault CUDA query")):
            self.view._treat_current_page_as_text()
            self.pump(lambda: self.view._reprocess_worker is None)
        self.assertEqual(scopes, ["job"])
        self.assertEqual(log_context._job_id_var.get(), "-")
        self.assertIn("restart the app", self.view.cuda_restart_notice.text())
        self.assertIn("until app restart", load_job(self.path)["ocr_diagnostics"]["cpu_fallbacks"][-1]["reason"])

    def test_review_waits_for_real_job_worker_slot_without_loading_models(self):
        jobs = self.jobs
        normal_entered = Event()
        owner = Mock()
        owner.stopped.return_value = False
        owner.load.return_value = True
        owner.page.return_value = self.result()
        worker = jobs.JobWorker("other", "single_image", self.image, self.directory, self.directory)
        def normal_run():
            normal_entered.set()
            self.release.wait(5)
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
             patch.object(worker, "_run", side_effect=normal_run), \
             patch.object(self.kosmos, "_KosmosJobModel", return_value=owner):
            worker.start()
            try:
                self.pump(normal_entered.is_set)
                self.view._treat_current_page_as_text()
                self.pump(lambda: "Waiting for GPU to reprocess Page 3 (Right)…" in self.view.reprocess_notice.text())
                owner.load.assert_not_called()
                self.assertTrue(self.view.text_edit.isReadOnly())
                self.release.set()
                self.pump(lambda: self.view._reprocess_worker is None and not worker.isRunning())
                owner.load.assert_called_once()
                self.assertEqual(self.errors, [])
                self.assertEqual(load_job(self.path)["pages"][0]["lines"], ["==recognized=="])
            finally:
                self.release.set()
                worker.wait(5000)

    def test_cancel_gpu_wait_does_not_load_or_write_or_release_other_owner(self):
        jobs = self.jobs
        normal_entered = Event()
        owner = Mock()
        worker = jobs.JobWorker("other", "single_image", self.image, self.directory, self.directory)
        def normal_run():
            normal_entered.set()
            self.release.wait(5)
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
             patch.object(worker, "_run", side_effect=normal_run), \
             patch.object(self.kosmos, "_KosmosJobModel", return_value=owner):
            worker.start()
            try:
                self.pump(normal_entered.is_set)
                self.view._treat_current_page_as_text()
                self.pump(lambda: "Waiting for GPU to reprocess Page 3 (Right)…" in self.view.reprocess_notice.text())
                self.view._cancel_page_reprocessing()
                self.pump(lambda: self.view._reprocess_worker is None)
                owner.load.assert_not_called()
                self.assertEqual(load_job(self.path), self.job)
                self.assertTrue(worker.isRunning())
            finally:
                self.release.set()
                worker.wait(5000)

    def test_normal_job_waits_for_review_through_model_cleanup(self):
        jobs = self.jobs
        cleanup_entered, normal_entered = Event(), Event()
        owner = Mock()
        owner.stopped.return_value = False
        owner.load.return_value = True
        owner.page.return_value = self.result()
        def cleanup():
            cleanup_entered.set()
            self.release.wait(5)
        owner.close.side_effect = cleanup
        worker = jobs.JobWorker("other", "single_image", self.image, self.directory, self.directory)
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
             patch.object(worker, "_run", side_effect=normal_entered.set), \
             patch.object(self.kosmos, "_KosmosJobModel", return_value=owner):
            self.view._treat_current_page_as_text()
            self.pump(cleanup_entered.is_set)
            worker.start()
            try:
                self.app.processEvents()
                self.assertFalse(normal_entered.is_set())
                self.release.set()
                self.pump(lambda: self.view._reprocess_worker is None and normal_entered.is_set())
                self.assertEqual(self.errors, [])
            finally:
                self.release.set()
                worker.wait(5000)

    def test_cancel_normal_job_wait_does_not_enter_processing_or_clear_outputs(self):
        worker = self.jobs.JobWorker("other", "single_image", self.image, self.directory, self.directory)
        completions = []
        worker.completed.connect(completions.append)
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
             patch.object(worker, "_run") as run, \
             patch.object(self.jobs, "_clear_job_outputs") as clear:
            with resources.ocr_execution_slot():
                worker.start()
                try:
                    self.pump(lambda: bool(resources._ocr_slot_waiters))
                    worker.stop()
                    self.pump(lambda: not worker.isRunning())
                    run.assert_not_called()
                    clear.assert_not_called()
                    self.assertEqual(completions, ["other"])
                    self.assertIsNotNone(resources._ocr_slot_active)
                finally:
                    worker.stop()
                    worker.wait(5000)

    def test_normal_worker_exception_releases_slot_for_review(self):
        worker = self.jobs.JobWorker("other", "single_image", self.image, self.directory, self.directory)
        failures = []
        worker.failed.connect(lambda job_id, message: failures.append(message))
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
             patch.object(worker, "_run", side_effect=ValueError("normal processing failed")):
            worker.start()
            self.pump(lambda: not worker.isRunning() and bool(failures))
            self.assertIsNone(resources._ocr_slot_active)
            self.run_ui()
            self.assertEqual(self.errors, [])
        self.assertEqual(failures, ["normal processing failed"])

    def test_processed_entry_bypasses_preprocessing_screening_and_preserves_language(self):
        owner = Mock()
        owner.stopped.return_value = False
        owner.load.return_value = True
        owner.page.return_value = self.result()
        with patch.object(self.kosmos, "_KosmosJobModel", return_value=owner), \
             patch.object(self.kosmos, "preprocess_single_image") as preprocessing, \
             patch.object(self.kosmos, "_screen_preprocessed_pages_for_text") as screening:
            result = self.kosmos.run_kosmos_processed_page(self.image, "3.2", "German")
        owner.page.assert_called_once_with({"image_path": self.image, "page_id": "3.2"}, "German", 1, 1)
        preprocessing.assert_not_called()
        screening.assert_not_called()
        owner.close.assert_called_once()
        self.assertTrue(result["ocr_diagnostics"]["manual_override"])

    def test_real_page_pipeline_runs_recovery_cpu_retry_and_cleans_up(self):
        loader = Mock(side_effect=[(Mock(), Mock(), "cuda", self.kosmos.float16),
                                   (Mock(), Mock(), "cpu", self.kosmos.float32)])
        attempts = [RuntimeError("CUDA out of memory"), RuntimeError("Kosmos generation likely truncated before completion: max_new_tokens")]
        def infer(*args):
            raise attempts.pop(0)
        with patch.object(self.kosmos, "_load_kosmos_model_and_processor", loader), \
             patch.object(self.kosmos, "_run_ocr_on_image_path", side_effect=infer), \
             patch.object(self.kosmos, "_run_ocr_on_image_path_with_truncation_recovery", return_value=self.result()) as recovery, \
             patch.object(self.kosmos, "safe_cuda_cleanup"), \
             patch.object(self.kosmos, "cleanup_kosmos_model") as cleanup:
            result = self.kosmos.run_kosmos_processed_page(self.image, "3.2", "German")
        self.assertEqual(loader.call_args.kwargs["force_cpu"], True)
        self.assertEqual(recovery.call_count, 1)
        self.assertEqual(result["ocr_diagnostics"]["recovery_events"][0]["kind"], "cpu_retry")
        self.assertIsNone(log_context._page_id_var.get())
        cleanup.assert_called_once()

    def test_processed_entry_cancellation_and_errors_always_release_owner(self):
        for stage in ("before", "load", "after", "error"):
            owner = Mock()
            owner.load.return_value = stage != "load"
            owner.stopped.side_effect = [True] if stage == "before" else ([False, False, True] if stage == "after" else None)
            if stage != "before" and stage != "after":
                owner.stopped.return_value = False
            owner.page.return_value = self.result()
            if stage == "error":
                owner.page.side_effect = OSError("recognition failed")
            with patch.object(self.kosmos, "_KosmosJobModel", return_value=owner):
                if stage == "error":
                    with self.assertRaisesRegex(OSError, "recognition failed"):
                        self.kosmos.run_kosmos_processed_page(self.image, "3.2")
                else:
                    self.assertIsNone(self.kosmos.run_kosmos_processed_page(self.image, "3.2"))
            owner.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
