"""CPU notice routing, lifecycle, accessibility and offscreen widget checks."""

import importlib
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QEventLoop, QRect, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.models.job_db import JobSummary
from app.utils import gpu_resource_manager as resources
from app.views.job_list_model import JobListModel
from test_job_scheduling import ControlledWorker, MemoryJobDB


def summary(job_id="a", status="running"):
    return JobSummary(id=job_id, name=job_id, job_type="printed", input_type="single_image",
                      input_path="unused.png", added_time=None, status=status, start_time=None,
                      end_time=None, error_message=None, json_path=None, main_language="Unset",
                      double_pages=False, selected_rotation=0)


class JobNoticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = TemporaryDirectory(prefix="textum-notice-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": config.name,
                                     "YOLO_OFFLINE": "true", "HF_HUB_OFFLINE": "1"}):
            cls.app = QApplication.instance() or QApplication([])
            cls.jobs = importlib.import_module("app.controller.job")
            cls.views = importlib.import_module("app.views.job_control_view")
        cls.real_worker_class = cls.jobs.JobWorker

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-notice-tests-"))
        self.settings = SimpleNamespace(working_directory=self.directory, max_concurrent_jobs=3,
                                        auto_start_jobs=False, enable_notification_sound=False,
                                        reload=Mock())
        self.db = MemoryJobDB()
        self.enterContext(patch.object(self.jobs, "JobDB", return_value=self.db))
        self.enterContext(patch.object(self.jobs, "validate_job_models", return_value=(True, None, None)))
        self.enterContext(patch.object(self.jobs, "JobWorker", side_effect=ControlledWorker))
        self.enterContext(patch.object(self.jobs, "cuda_is_available", return_value=False))
        self.controller = self.jobs.JobController(self.settings)
        self.events = []
        self.controller.cpu_fallback_changed.connect(lambda jid, data: self.events.append((jid, data)))
        self.enterContext(patch.object(resources.torch.cuda, "is_available", return_value=False))

    def start(self, job_id="a"):
        self.db.jobs[job_id] = SimpleNamespace(id=job_id, status="pending", input_type="single_image",
                                               input_path="unused.png", name=job_id)
        self.assertTrue(self.controller.start_job(job_id))
        return self.controller.workers[job_id]

    def make_view(self):
        self.enterContext(patch.object(self.views, "Settings", return_value=self.settings))
        self.enterContext(patch.object(self.views, "JobDB", return_value=self.db))
        self.toast = self.enterContext(patch.object(self.views.InfoBar, "info"))
        view = self.views.JobControlView(self.controller)
        self.addCleanup(view.close)
        return view

    def test_concurrent_scopes_route_only_to_their_own_callbacks(self):
        barrier = Barrier(2)
        callbacks = [Mock(), Mock()]

        def run(name, callback):
            with resources.cpu_fallback_notifications(callback):
                barrier.wait(timeout=5)
                resources.select_model_device(name)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, name, callback)
                       for name, callback in zip(("trocr", "yolo"), callbacks)]
            for future in futures:
                future.result(timeout=10)
        callbacks[0].assert_called_once_with("trocr", "No CUDA available")
        callbacks[1].assert_called_once_with("yolo", "No CUDA available")

    def test_scoped_callback_restores_after_exception_and_explicit_override(self):
        outer, inner, explicit = Mock(), Mock(), Mock()
        with resources.cpu_fallback_notifications(outer):
            try:
                with resources.cpu_fallback_notifications(inner):
                    resources.select_model_device("trocr", explicit)
                    raise RuntimeError("test scope exit")
            except RuntimeError:
                pass
            resources.select_model_device("yolo")
        resources.select_model_device("trocr")
        explicit.assert_called_once_with("trocr", "No CUDA available")
        inner.assert_not_called()
        outer.assert_called_once_with("yolo", "No CUDA available")

    def test_worker_routes_all_six_input_modes_and_resets_scope(self):
        # Import original class because scheduling workers are controlled doubles.
        real_class = self.real_worker_class
        for engine, prefix in (("printed", "kosmos"), ("handwritten", "trocr")):
            for input_type, suffix in (("single_image", "single_image"),
                                       ("folder", "image_folder"), ("pdf", "pdf")):
                with self.subTest(engine=engine, input=input_type):
                    worker = real_class("job-id", input_type, "unused", os.path.join(self.directory, "jobs"),
                                        os.path.join(self.directory, "processed_images", "job-id"), job_type=engine, use_churro3b=False)
                    events = []
                    worker.cpu_fallback.connect(lambda *args: events.append(args))

                    def recognize(*args, **kwargs):
                        resources.select_model_device("kosmos-2.5" if engine == "printed" else "trocr")
                        if engine == "handwritten":
                            resources.select_model_device("yolo")
                        return []

                    with patch.object(self.jobs, f"run_{prefix}_{suffix}", side_effect=recognize), \
                         patch.object(self.jobs, "save_job"):
                        worker.run()
                    self.assertEqual(len(events), 1 if engine == "printed" else 2)
                    self.assertTrue(all(event[0] == "job-id" for event in events))
                    resources.select_model_device("yolo")
                    self.assertEqual(len(events), 1 if engine == "printed" else 2)

    def test_controller_isolates_jobs_and_deduplicates_models(self):
        a, b = self.start("a"), self.start("b")
        a.cpu_fallback.emit("a", "trocr", "low VRAM")
        b.cpu_fallback.emit("b", "yolo", "unsupported GPU")
        a.cpu_fallback.emit("a", "trocr", "low VRAM")
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.controller.cpu_fallback_notices(), {
            "a": (("trocr", "low VRAM"),), "b": (("yolo", "unsupported GPU"),)})

    def test_real_qthread_delivers_scoped_notice_to_controller_and_clears_on_exit(self):
        gate = Event()

        class HeldWorker(self.real_worker_class):
            def _run(thread):
                resources.select_model_device("trocr")
                gate.wait(timeout=5)
                thread.completed.emit(thread.job_id)

        def pump_until(predicate):
            loop = QEventLoop()
            timer = QTimer()
            timer.timeout.connect(lambda: loop.quit() if predicate() else None)
            timer.start(5)
            QTimer.singleShot(2000, loop.quit)
            loop.exec()
            timer.stop()
            self.assertTrue(predicate())

        with patch.object(self.jobs, "JobWorker", side_effect=HeldWorker):
            worker = self.start("thread-job")
        try:
            pump_until(lambda: "thread-job" in self.controller.cpu_fallback_notices())
            self.assertEqual(self.events, [("thread-job", (("trocr", "No CUDA available"),))])
            gate.set()
            pump_until(lambda: "thread-job" not in self.controller.workers)
            self.assertEqual(self.events[-1], ("thread-job", ()))
            self.assertEqual(self.db.jobs["thread-job"].status, "complete")
        finally:
            gate.set()
            try:
                worker.wait(5000)
            except RuntimeError:  # Controller may have already scheduled deletion.
                pass

    def test_actual_loaders_inherit_worker_scope_without_explicit_callbacks(self):
        worker = self.real_worker_class("loaders", "single_image", "unused", self.directory,
                                        self.directory)
        events = []
        worker.cpu_fallback.connect(lambda *args: events.append(args))
        kosmos = importlib.import_module("app.modules.kosmos")
        trocr = importlib.import_module("app.modules.trocr")
        yolo = importlib.import_module("app.modules.yolo_segmentation")

        def load_all():
            kosmos._load_kosmos_model_and_processor()
            trocr._load_trocr_model_and_processor()
            yolo._load_yolo_model("yolov9-regions.pt")
            yolo._load_yolo_model("yolov9-lines.pt")

        with patch.object(worker, "_run", side_effect=load_all), \
             patch.object(kosmos.Kosmos2_5ForConditionalGeneration, "from_pretrained"), \
             patch.object(kosmos.AutoProcessor, "from_pretrained"), \
             patch.object(trocr.VisionEncoderDecoderModel, "from_pretrained"), \
             patch.object(trocr.TrOCRProcessor, "from_pretrained"), \
             patch.object(yolo, "exists", return_value=True), patch.object(yolo, "YOLO"):
            worker.run()
        self.assertEqual(events, [("loaders", name, "No CUDA available")
                                  for name in ("kosmos-2.5", "trocr", "yolo", "yolo")])
        resources.select_model_device("trocr")
        self.assertEqual(len(events), 4)

    def test_wrong_job_and_stale_worker_events_are_ignored(self):
        a, b = self.start("a"), self.start("b")
        a.cpu_fallback.emit("b", "trocr", "wrong job")
        self.controller.workers["a"] = ControlledWorker("a")
        a.cpu_fallback.emit("a", "trocr", "stale worker")
        self.assertEqual(self.events, [])

    def test_notice_clear_on_cancel_success_and_failure(self):
        for action in ("cancel", "success", "failure"):
            with self.subTest(action=action):
                worker = self.start(action)
                worker.cpu_fallback.emit(action, "trocr", "low VRAM")
                if action == "cancel":
                    self.controller.stop_job(action)
                elif action == "success":
                    worker.completed.emit(action)
                else:
                    worker.failed.emit(action, "CPU retry failed")
                self.assertNotIn(action, self.controller.cpu_fallback_notices())
                worker.cpu_fallback.emit(action, "yolo", "late event")
                self.assertNotIn(action, self.controller.cpu_fallback_notices())
                self.assertEqual(self.events[-1], (action, ()))

    def test_model_role_tooltip_and_accessible_text_are_job_specific(self):
        model = JobListModel()
        model.set_jobs([summary("a"), summary("b")])
        model.set_cpu_fallback_notices("a", (("trocr", "low VRAM"),))
        index = model.index(0)
        self.assertIn("low VRAM", index.data(model.CPU_FALLBACK_ROLE))
        self.assertIn("low VRAM", index.data(Qt.AccessibleTextRole))
        self.assertEqual(index.data(Qt.ToolTipRole), index.data(model.CPU_FALLBACK_ROLE))
        self.assertEqual(model.index(1).data(model.CPU_FALLBACK_ROLE), "")
        model.set_jobs([summary("a", "complete")])
        self.assertEqual(model.index(0).data(model.CPU_FALLBACK_ROLE), "")

    def test_notices_survive_pagination_and_late_view_attachment(self):
        worker = self.start()
        worker.cpu_fallback.emit("a", "trocr", "low VRAM")
        view = self.make_view()
        view._apply_jobs_snapshot([summary("b")], 2)
        view._apply_jobs_snapshot([summary("a"), summary("b")], 2)
        self.assertIn("low VRAM", view.job_model.index(0).data(JobListModel.CPU_FALLBACK_ROLE))
        self.assertIn("1 running", view.cpu_fallback_note_label.text())
        self.assertEqual(self.toast.call_count, 1)

    def test_cpu_only_status_stays_quiet_and_cuda_retry_is_called_out(self):
        worker = self.start()
        view = self.make_view()
        view._apply_jobs_snapshot([summary()], 1)
        worker.cpu_fallback.emit("a", "trocr", resources.NO_CUDA_REASON)
        self.assertEqual(view.cpu_fallback_note_label.text(),
                         "Processing 1 running job on CPU. CUDA is unavailable.")
        self.toast.assert_not_called()
        worker.cpu_fallback.emit("a", "trocr", resources.CPU_RETRY_REASON)
        self.assertIn("switched to CPU after a CUDA error", view.cpu_fallback_note_label.text())
        self.assertIn("CUDA error", self.toast.call_args.kwargs["content"])
        self.controller.stop_job("a")
        self.assertTrue(view.cpu_fallback_note_label.isHidden())

    def test_notice_update_does_not_reset_model_or_request_db_refresh(self):
        worker = self.start()
        view = self.make_view()
        view._apply_jobs_snapshot([summary()], 1)
        reset = Mock()
        view.job_model.modelReset.connect(reset)
        refresh = Mock()
        self.controller.refresh_requested.connect(refresh)
        worker.cpu_fallback.emit("a", "trocr", "low VRAM")
        worker.cpu_fallback.emit("a", "yolo", "low VRAM")
        reset.assert_not_called()
        refresh.assert_not_called()
        self.assertEqual(self.toast.call_count, 1)
        self.assertIn("trocr", view.job_model.index(0).data(JobListModel.CPU_FALLBACK_ROLE))
        self.assertIn("yolo", view.job_model.index(0).data(JobListModel.CPU_FALLBACK_ROLE))
        self.controller.stop_job("a")
        self.assertEqual(view.job_model.index(0).data(JobListModel.CPU_FALLBACK_ROLE), "")
        self.assertTrue(view.cpu_fallback_note_label.isHidden())

    def test_delegate_renders_notice_and_keeps_error_content(self):
        view = self.make_view()
        view._apply_jobs_snapshot([replace(summary(), error_message="existing error")], 1)
        index = view.job_model.index(0)
        option = QStyleOptionViewItem()
        option.initFrom(view.jobs_list)
        option.rect = QRect(0, 0, 850, 264)
        before = view.job_delegate.sizeHint(option, index).height()
        view._on_cpu_fallback_changed("a", (("trocr", "low VRAM"),))
        height = view.job_delegate.sizeHint(option, index).height()
        self.assertGreater(height, before)
        option.rect = QRect(0, 0, 850, height)
        image = QImage(850, height, QImage.Format.Format_ARGB32)
        image.fill(Qt.white)
        painter = QPainter(image)
        try:
            entries, _ = view.job_delegate._content_layout(option, index.data(Qt.UserRole),
                view.job_delegate._notices(index), option.rect.width())
            texts = [layout.text() for layout, _, _ in entries]
            self.assertTrue(any("low VRAM" in text for text in texts))
            self.assertTrue(any("existing error" in text for text in texts))
            view.job_delegate.paint(painter, option, index)
        finally:
            painter.end()

    def test_long_card_text_wraps_without_overlapping_actions(self):
        view = self.make_view()
        long_path = "/test/" + "long-name-" * 70
        error = "OCR failed: " + "failure-detail " * 100
        view._apply_jobs_snapshot([replace(summary(), name="Long title " * 35,
                                           input_path=long_path, error_message=error)], 1)
        index = view.job_model.index(0)
        option = QStyleOptionViewItem()
        option.initFrom(view.jobs_list)
        heights = []
        for width in (500, 850):
            option.rect = QRect(0, 0, width, 200)
            height = view.job_delegate.sizeHint(option, index).height()
            option.rect.setHeight(height)
            entries, _ = view.job_delegate._content_layout(option, index.data(Qt.UserRole),
                view.job_delegate._notices(index), width)
            self.assertEqual(entries[-1][0].text(), "Error: " + error.strip())
            self.assertGreater(entries[-1][0].lineCount(), 2)
            for layout, pos, _ in entries:
                last = layout.lineAt(layout.lineCount() - 1)
                self.assertLessEqual(pos.y() + last.y() + last.height(),
                                     view.job_delegate._actions_top(view.job_delegate._card_rect(option.rect),
                                                                    index.data(Qt.UserRole)) - 8)
            heights.append(height)
        self.assertGreater(heights[0], heights[1])

    def test_restart_notice_survives_outcome_refresh_and_late_view_attachment(self):
        with patch.object(resources, "_cuda_fault_reason", None):
            worker = self.start()
            view = self.make_view()
            self.assertTrue(view.cuda_restart_note_label.isHidden())
            resources.report_cuda_fault("CUDA error: device-side assert triggered")
            worker.cuda_fault.emit("a", resources.cuda_fault_reason())
            self.assertIn("Restart Textum", view.cuda_restart_note_label.text())
            self.assertFalse(view.cuda_restart_note_label.isHidden())
            worker.failed.emit("a", resources.cuda_fault_reason())
            view._apply_jobs_snapshot([summary("a", "error")], 1)
            self.assertFalse(view.cuda_restart_note_label.isHidden())
            worker.exit_thread()
            late_view = self.make_view()
            self.assertEqual(late_view.cuda_restart_note_label.text(), view.cuda_restart_note_label.text())
            self.assertFalse(late_view.cuda_restart_note_label.isHidden())

    def test_fault_notice_is_deduplicated_and_cannot_be_reset_by_new_controller(self):
        with patch.object(resources, "_cuda_fault_reason", None):
            worker = self.start()
            notice = Mock()
            self.controller.cuda_fault_changed.connect(notice)
            resources.report_cuda_fault("CUDA error: illegal memory access")
            worker.cuda_fault.emit("a", resources.cuda_fault_reason())
            worker.cuda_fault.emit("a", resources.cuda_fault_reason())
            notice.assert_called_once_with(resources.cuda_fault_reason())
            worker.completed.emit("a")
            later = self.jobs.JobController(self.settings)
            self.assertEqual(later.cuda_fault_reason(), resources.cuda_fault_reason())

    def test_worker_inference_fault_reaches_controller_without_writing_success(self):
        with patch.object(resources, "_cuda_fault_reason", None), \
             patch.object(self.jobs, "JobWorker", side_effect=self.real_worker_class):
            # Avoid native start here: run actual worker on this thread to probe
            # the production outcome path without downloading a model.
            with patch.object(self.real_worker_class, "start"):
                worker = self.start()
            with patch.object(self.jobs, "run_kosmos_single_image",
                              side_effect=RuntimeError("CUDA error: device-side assert triggered")), \
                 patch.object(self.jobs, "save_job") as save, self.assertLogs(self.jobs.logger, level="ERROR"):
                worker.run()
            self.assertEqual(self.db.jobs["a"].status, "error")
            self.assertIn("device-side", self.db.jobs["a"].error_message)
            self.assertIsNotNone(self.controller.cuda_fault_reason())
            save.assert_not_called()

    def test_worker_native_thread_reports_fault_before_exit_and_future_cpu_jobs_can_start(self):
        gate = Event()

        class FaultingWorker(self.real_worker_class):
            def _run(thread):
                resources.report_cuda_fault("CUDA error: illegal memory access")
                gate.wait(timeout=5)
                thread.failed.emit(thread.job_id, resources.cuda_fault_reason())

        with patch.object(resources, "_cuda_fault_reason", None), \
             patch.object(self.jobs, "JobWorker", side_effect=FaultingWorker):
            worker = self.start("fault")
            try:
                loop = QEventLoop()
                self.controller.cuda_fault_changed.connect(loop.quit)
                QTimer.singleShot(2000, loop.quit)
                loop.exec()
                self.assertIsNotNone(self.controller.cuda_fault_reason())
                self.assertIsNotNone(self.controller._published_cuda_fault)
                with patch.object(self.jobs, "JobWorker", side_effect=ControlledWorker), \
                     patch.object(self.jobs, "cuda_is_available") as available:
                    self.start("cpu-next")
                    available.assert_not_called()
            finally:
                gate.set()
                worker.wait(5000)
                self.app.processEvents()

if __name__ == "__main__":
    unittest.main()
