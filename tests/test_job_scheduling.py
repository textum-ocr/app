"""Exercise actual controller scheduling with isolated DB and worker doubles."""

import importlib
import os
import sys
import unittest
from threading import Event
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QCoreApplication, QEventLoop, QObject, QTimer, Signal

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


class MemoryJobDB:
    def __init__(self):
        self.jobs = {}

    def list_jobs(self):
        return list(reversed(list(self.jobs.values())))

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def update_job(self, job_id, changes):
        for key, value in changes.items():
            setattr(self.jobs[job_id], key, value)


class ControlledWorker(QObject):
    completed = Signal(str)
    failed = Signal(str, str)
    cpu_fallback = Signal(str, str, str)
    cuda_fault = Signal(str, str)
    finished = Signal()  # Actual QThread exit, distinct from OCR outcome.

    def __init__(self, job_id, *args, **kwargs):
        super().__init__()
        self.job_id = job_id
        self.running = False
        self.stopped = False

    def start(self):
        self.running = True

    def stop(self):
        self.stopped = True

    def exit_thread(self):
        self.running = False
        self.finished.emit()


class JobSchedulingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = TemporaryDirectory(prefix="textum-scheduling-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": config.name,
                                     "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true"}):
            cls.jobs_module = importlib.import_module("app.controller.job")
        cls.real_worker_class = cls.jobs_module.JobWorker
        cls.qt_app = QCoreApplication.instance() or QCoreApplication([])

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(prefix="textum-scheduling-tests-"))
        self.settings = SimpleNamespace(working_directory=directory, max_concurrent_jobs=3,
                                        auto_start_jobs=False, enable_notification_sound=False,
                                        reload=Mock())
        self.db = MemoryJobDB()
        self.enterContext(patch.object(self.jobs_module, "JobDB", return_value=self.db))
        self.enterContext(patch.object(self.jobs_module, "validate_job_models", return_value=(True, None, None)))
        self.construct = self.enterContext(patch.object(self.jobs_module, "JobWorker",
                                                        side_effect=ControlledWorker))
        self.cuda = self.enterContext(patch.object(self.jobs_module, "cuda_is_available",
                                                   return_value=True))
        self.controller = self.jobs_module.JobController(self.settings)

    def add(self, name, status="pending"):
        self.db.jobs[name] = SimpleNamespace(id=name, status=status, input_type="single_image",
                                             input_path="not-read.png", name=name)
        return self.db.jobs[name]

    def test_cuda_manual_start_caps_at_one_without_changing_setting(self):
        self.add("a")
        self.add("b")
        self.assertTrue(self.controller.start_job("a"))
        self.assertFalse(self.controller.start_job("b"))
        self.assertEqual(self.db.jobs["b"].status, "pending")
        self.assertEqual(self.settings.max_concurrent_jobs, 3)
        self.construct.assert_called_once()

    def test_shutdown_cancels_active_work_without_starting_the_queue(self):
        active = self.add("active")
        pending = self.add("pending")
        self.assertTrue(self.controller.start_job(active.id))
        worker = self.controller.workers[active.id]
        self.settings.auto_start_jobs = True
        self.controller.begin_shutdown()
        self.assertTrue(worker.stopped)
        self.assertEqual(active.status, "cancelled")
        worker.exit_thread()
        self.assertEqual(pending.status, "pending")
        self.assertFalse(self.controller.start_job(pending.id))
        self.construct.assert_called_once()

    def test_cpu_manual_start_uses_configured_limit(self):
        self.cuda.return_value = False
        for name in ("a", "b", "c", "d"):
            self.add(name)
        self.assertEqual([self.controller.start_job(name) for name in ("a", "b", "c", "d")],
                         [True, True, True, False])

    def test_cuda_auto_start_preserves_oldest_first_and_one_slot(self):
        for name in ("old", "middle", "new"):
            self.add(name)
        self.settings.auto_start_jobs = True
        self.assertEqual(self.controller.try_start_pending_jobs(), 1)
        self.assertEqual(list(self.controller.workers), ["old"])
        self.assertEqual(self.controller.try_start_pending_jobs(), 0)

    def test_cpu_auto_start_fills_only_free_slots(self):
        self.cuda.return_value = False
        self.settings.max_concurrent_jobs = 2
        for name in ("old", "middle", "new"):
            self.add(name)
        self.settings.auto_start_jobs = True
        self.assertEqual(self.controller.try_start_pending_jobs(), 2)
        self.assertEqual(list(self.controller.workers), ["old", "middle"])

    def test_auto_start_disabled_does_not_disable_manual_start(self):
        self.add("a")
        self.assertEqual(self.controller.try_start_pending_jobs(), 0)
        self.assertTrue(self.controller.start_job("a"))

    def test_same_job_cannot_replace_its_worker_even_with_free_cpu_slots(self):
        self.cuda.return_value = False
        self.add("a")
        self.assertTrue(self.controller.start_job("a"))
        worker = self.controller.workers["a"]
        self.assertFalse(self.controller.start_job("a"))
        self.assertIs(self.controller.workers["a"], worker)
        self.construct.assert_called_once()

    def test_cancelled_live_worker_keeps_slot_until_thread_exit(self):
        self.add("a")
        self.add("b")
        self.controller.start_job("a")
        worker = self.controller.workers["a"]
        self.controller.stop_job("a")
        self.settings.auto_start_jobs = True
        self.assertEqual(self.db.jobs["a"].status, "cancelled")
        self.assertTrue(worker.stopped)
        self.assertEqual(self.controller.try_start_pending_jobs(), 0)
        self.assertFalse(self.controller.start_job("b"))
        self.assertFalse(self.controller.start_job("a"))
        worker.completed.emit("a")
        self.assertIn("a", self.controller.workers)
        self.assertEqual(self.db.jobs["a"].status, "cancelled")
        worker.exit_thread()
        self.assertNotIn("a", self.controller.workers)
        self.assertIn("b", self.controller.workers)

    def test_success_outcome_keeps_slot_until_thread_exit(self):
        self.add("a")
        self.add("b")
        self.controller.start_job("a")
        worker = self.controller.workers["a"]
        self.settings.auto_start_jobs = True
        worker.completed.emit("a")
        self.assertEqual(self.db.jobs["a"].status, "complete")
        self.assertFalse(self.controller.start_job("b"))
        worker.exit_thread()
        self.assertIn("b", self.controller.workers)

    def test_failure_outcome_keeps_slot_until_thread_exit(self):
        self.add("a")
        self.add("b")
        self.controller.start_job("a")
        worker = self.controller.workers["a"]
        self.settings.auto_start_jobs = True
        worker.failed.emit("a", "bad image")
        self.assertEqual(self.db.jobs["a"].status, "error")
        self.assertIn("a", self.controller.workers)
        self.assertNotIn("b", self.controller.workers)
        worker.exit_thread()
        self.assertIn("b", self.controller.workers)

    def test_failure_after_cancellation_preserves_cancelled_status(self):
        self.add("a")
        self.controller.start_job("a")
        worker = self.controller.workers["a"]
        self.controller.stop_job("a")
        worker.failed.emit("a", "late failure")
        self.assertEqual(self.db.jobs["a"].status, "cancelled")
        self.assertIn("a", self.controller.workers)
        worker.exit_thread()
        self.assertNotIn("a", self.controller.workers)

    def test_running_database_rows_and_worker_ids_are_counted_once(self):
        self.cuda.return_value = False
        self.settings.max_concurrent_jobs = 2
        self.add("a")
        self.add("b")
        self.add("c")
        self.controller.start_job("a")
        self.assertTrue(self.controller.start_job("b"))
        self.assertFalse(self.controller.start_job("c"))

    def test_running_row_without_worker_still_reserves_capacity(self):
        self.add("external", "running")
        self.add("a")
        self.assertFalse(self.controller.start_job("a"))

    def test_stop_queued_job_does_not_start_it(self):
        self.add("a")
        self.add("b")
        self.controller.start_job("a")
        self.controller.stop_job("b")
        self.assertEqual(self.db.jobs["b"].status, "cancelled")
        self.assertNotIn("b", self.controller.workers)

    def test_runtime_setting_reload_affects_cpu_limit(self):
        self.cuda.return_value = False
        self.add("a")
        self.add("b")
        self.controller.start_job("a")
        self.settings.reload.side_effect = lambda: setattr(self.settings, "max_concurrent_jobs", 1)
        self.assertFalse(self.controller.start_job("b"))
        self.assertEqual(self.settings.max_concurrent_jobs, 1)

    def test_missing_job_is_not_started(self):
        self.assertFalse(self.controller.start_job("missing"))
        self.construct.assert_not_called()

    def test_poisoned_process_uses_configured_cpu_limit_without_availability_query(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "_cuda_fault_reason", "CUDA error: device-side assert triggered"):
            for name in ("a", "b", "c", "d"):
                self.add(name)
            self.assertEqual([self.controller.start_job(name) for name in ("a", "b", "c", "d")],
                             [True, True, True, False])
            self.cuda.assert_not_called()
            self.assertEqual(self.settings.max_concurrent_jobs, 3)

    def test_fault_event_fills_cpu_slots_but_keeps_faulting_live_worker_reserved(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "_cuda_fault_reason", None):
            for name in ("old", "middle", "new", "extra"):
                self.add(name)
            self.controller.start_job("old")
            worker = self.controller.workers["old"]
            self.cuda.reset_mock()
            self.settings.auto_start_jobs = True
            resources.report_cuda_fault("CUDA error: device-side assert triggered")
            worker.cuda_fault.emit("old", resources.cuda_fault_reason())
            self.assertEqual(list(self.controller.workers), ["old", "middle", "new"])
            self.assertFalse(self.controller.start_job("old"))
            self.assertFalse(self.controller.start_job("extra"))
            self.controller.stop_job("old")
            self.assertNotIn("extra", self.controller.workers)
            worker.exit_thread()
            self.assertIn("extra", self.controller.workers)
            self.cuda.assert_not_called()

    def test_context_fault_in_availability_query_switches_limit_but_generic_query_error_does_not(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "_cuda_fault_reason", None):
            self.cuda.side_effect = RuntimeError("CUDA error: illegal memory access")
            self.assertEqual(self.jobs_module._effective_max_concurrent_jobs(3), 3)
            self.assertIsNotNone(resources.cuda_fault_reason())
            self.cuda.reset_mock()
            self.assertEqual(self.jobs_module._effective_max_concurrent_jobs(2), 2)
            self.cuda.assert_not_called()

    def test_cuda_query_failure_conservatively_serializes(self):
        self.cuda.side_effect = RuntimeError("driver query failed")
        self.add("a")
        self.add("b")
        with self.assertLogs(self.jobs_module.logger, level="WARNING"):
            self.assertTrue(self.controller.start_job("a"))
            self.assertFalse(self.controller.start_job("b"))
        self.assertEqual(self.settings.max_concurrent_jobs, 3)

    def test_running_db_job_cannot_be_started_again_with_free_cpu_slots(self):
        self.cuda.return_value = False
        self.add("a", "running")
        self.assertFalse(self.controller.start_job("a"))
        self.construct.assert_not_called()

    def test_startup_recovers_orphans_before_using_cuda_cap(self):
        self.add("old", "running")
        self.add("new")
        self.settings.auto_start_jobs = True
        controller = self.jobs_module.JobController(self.settings)
        self.assertEqual(self.db.jobs["old"].status, "running")
        self.assertEqual(self.db.jobs["new"].status, "pending")
        self.assertEqual(list(controller.workers), ["old"])

    def test_real_qthread_outcome_does_not_release_slot_before_native_exit(self):
        gate = Event()

        class HeldThread(self.real_worker_class):
            def _run(thread):
                thread.completed.emit(thread.job_id)
                gate.wait(timeout=5)

        def construct(job_id, *args, **kwargs):
            return HeldThread(job_id, *args, **kwargs) if job_id == "a" else ControlledWorker(job_id, *args, **kwargs)

        self.enterContext(patch.object(self.jobs_module, "JobWorker", side_effect=construct))
        self.add("a")
        self.add("b")
        self.assertTrue(self.controller.start_job("a"))
        worker = self.controller.workers["a"]
        self.settings.auto_start_jobs = True
        try:
            self.pump_until(lambda: self.db.jobs["a"].status == "complete")
            self.assertTrue(worker.isRunning())
            self.assertIn("a", self.controller.workers)
            self.assertFalse(self.controller.start_job("b"))
            gate.set()
            self.pump_until(lambda: "b" in self.controller.workers)
            self.assertNotIn("a", self.controller.workers)
        finally:
            gate.set()
            try:
                worker.wait(5000)
            except RuntimeError:
                pass  # deleteLater already disposed the finished QThread.

    def pump_until(self, predicate):
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(5)
        timer.timeout.connect(lambda: loop.quit() if predicate() else None)
        deadline = QTimer()
        deadline.setSingleShot(True)
        deadline.timeout.connect(loop.quit)
        timer.start()
        deadline.start(2000)
        loop.exec()
        timer.stop()
        deadline.stop()
        self.assertTrue(predicate(), "Qt event processing exceeded test deadline")


if __name__ == "__main__":
    unittest.main()
