"""Scoped discard-before-retry checks; never touch installed jobs or source assets."""

import importlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from test_job_scheduling import ControlledWorker, MemoryJobDB


class JobRestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = TemporaryDirectory(prefix="textum-restart-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": config.name, "HF_HUB_OFFLINE": "1", "QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
            cls.jobs = importlib.import_module("app.controller.job")
            cls.views = importlib.import_module("app.views.job_control_view")
        cls.original_worker = cls.jobs.JobWorker

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="textum-restart-")))
        self.source = self.root / "source.txt"
        self.source.write_text("original input")
        self.settings = SimpleNamespace(working_directory=str(self.root), auto_start_jobs=False,
                                        max_concurrent_jobs=1, enable_notification_sound=False, reload=Mock())
        self.db = MemoryJobDB()
        self.enterContext(patch.object(self.jobs, "JobDB", return_value=self.db))
        self.enterContext(patch.object(self.jobs, "validate_job_models", return_value=(True, None, None)))
        self.enterContext(patch.object(self.jobs, "cuda_is_available", return_value=False))
        self.controller = self.jobs.JobController(self.settings)
        self.job = SimpleNamespace(id="selected", status="error", input_path=str(self.source),
                                   input_type="single_image", name="selected", json_path=str(self.source), error_message="old error")
        self.db.jobs["selected"] = self.job
        self.construct = self.enterContext(patch.object(self.jobs, "JobWorker", side_effect=ControlledWorker))
        self.result, self.sidecar, self.images = self.seed("selected")
        self.other = self.seed("unrelated")

    def seed(self, job_id):
        result = self.root / "jobs" / f"{job_id}.json"
        sidecar = self.root / "jobs" / f"{job_id}.integrity.json"
        images = self.root / "processed_images" / job_id
        result.parent.mkdir(exist_ok=True)
        images.mkdir(parents=True, exist_ok=True)
        result.write_text("previous result and edits")
        sidecar.write_text("previous diagnostics")
        (images / "stale.jpg").write_text("generated image")
        return result, sidecar, images

    def assert_scoped(self):
        self.assertEqual(self.source.read_text(), "original input")
        for path in self.other:
            self.assertTrue(path.exists())

    def test_restart_discards_only_canonical_outputs_not_db_json_path(self):
        self.assertTrue(self.controller.restart_job("selected"))
        self.assertEqual(self.job.status, "running")
        self.assertIsNone(self.job.json_path)
        for path in (self.result, self.sidecar, self.images):
            self.assertFalse(path.exists())
        self.assert_scoped()
        self.construct.assert_called_once()

    def test_queued_restart_discards_now_and_remains_pending(self):
        self.controller.workers["busy"] = ControlledWorker("busy")
        self.assertTrue(self.controller.restart_job("selected"))
        self.assertEqual(self.job.status, "pending")
        self.assertFalse(self.result.exists())
        self.assertFalse(self.images.exists())
        self.construct.assert_not_called()
        self.assert_scoped()

    def test_retained_cancelled_worker_blocks_cleanup_until_native_exit(self):
        self.job.status = "cancelled"
        worker = ControlledWorker("selected")
        self.controller.workers["selected"] = worker
        worker.finished.connect(self.controller._on_worker_thread_finished)
        self.assertFalse(self.controller.restart_job("selected"))
        self.assertTrue(self.result.exists())
        self.assertTrue(self.images.exists())
        worker.exit_thread()
        self.assertTrue(self.controller.restart_job("selected"))
        self.assertFalse(self.result.exists())

    def test_non_restartable_or_missing_jobs_are_not_touched(self):
        for status in ("running", "pending", "complete"):
            self.job.status = status
            self.assertFalse(self.controller.restart_job("selected"))
        self.assertFalse(self.controller.restart_job("missing"))
        self.assertTrue(self.result.exists())
        self.construct.assert_not_called()

    def test_cleanup_failure_is_visible_and_never_starts(self):
        with patch.object(self.jobs.shutil, "rmtree", side_effect=PermissionError("locked images")):
            self.assertFalse(self.controller.restart_job("selected"))
        self.assertEqual(self.job.status, "error")
        self.assertIn("locked images", self.job.error_message)
        self.assertIsNone(self.job.json_path)
        self.assertFalse(self.result.exists())  # Partial discard cannot resurrect edits.
        self.assertTrue(self.images.exists())
        self.construct.assert_not_called()
        self.assert_scoped()

    def test_silent_incomplete_deletion_is_rejected(self):
        with patch.object(self.jobs.shutil, "rmtree"):
            self.assertFalse(self.controller.restart_job("selected"))
        self.assertIn("outputs remain", self.job.error_message)
        self.construct.assert_not_called()
        self.assertTrue(self.images.exists())

    def test_invalid_job_ids_cannot_escape_targets(self):
        for job_id in ("", ".", "..", "../source", "/tmp", "a/b", "a\\b", "C:drive", "bad\x00id", "selected.", "selected ", "CON", "nul.json", "LPT1", "a*"):
            with self.subTest(job_id=job_id), self.assertRaises(ValueError):
                self.jobs._clear_job_outputs(self.root, job_id, self.source)
        self.assertTrue(self.result.exists())
        self.assert_scoped()

    def test_parent_or_output_symlinks_are_rejected_before_any_discard(self):
        external = self.root / "external"
        external.mkdir()
        for target in (self.root / "jobs", self.root / "processed_images", self.result, self.sidecar, self.images):
            backup = target.with_name(target.name + ".saved")
            target.rename(backup)
            target.symlink_to(external, target_is_directory=True)
            try:
                with self.assertRaisesRegex(ValueError, "symlink|Unsafe"):
                    self.jobs._clear_job_outputs(self.root, "selected", self.source)
            finally:
                target.unlink()
                backup.rename(target)
            self.assertTrue(self.result.exists())
        self.assert_scoped()

    def test_input_overlap_is_rejected_before_any_discard(self):
        for source in (self.result, self.sidecar, self.images / "stale.jpg", self.root, self.images):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "overlaps source"):
                self.jobs._clear_job_outputs(self.root, "selected", source)
            self.assertTrue(self.result.exists())
        self.assert_scoped()

    def test_unexpected_output_types_are_rejected_before_discard(self):
        self.sidecar.unlink()
        self.sidecar.mkdir()
        with self.assertRaisesRegex(ValueError, "result file"):
            self.jobs._clear_job_outputs(self.root, "selected", self.source)
        self.assertTrue(self.result.exists())

    def real_worker(self):
        # The constructor patch applies to controller scheduling only.
        return self.original_worker("selected", "single_image", str(self.source),
                                 str(self.root / "jobs"), str(self.images))

    def test_worker_cleans_again_at_run_time_before_engine_and_recreates_images(self):
        worker = self.real_worker()
        def recognize(*args, **kwargs):
            self.assertFalse(self.result.exists())
            self.assertFalse(self.sidecar.exists())
            self.assertEqual(list(self.images.iterdir()), [])
            self.assert_scoped()
            return []
        completed, failed = [], []
        worker.completed.connect(lambda *args: completed.append(args))
        worker.failed.connect(lambda *args: failed.append(args))
        with patch.object(self.jobs, "run_kosmos_single_image", side_effect=recognize):
            worker.run()
        self.assertEqual(failed, [])
        self.assertEqual(completed, [("selected",)])

    def test_worker_failed_retry_does_not_restore_previous_results(self):
        worker = self.real_worker()
        with patch.object(self.jobs, "run_kosmos_single_image", side_effect=RuntimeError("OCR failed")):
            worker.run()
        self.assertFalse(self.result.exists())
        self.assertFalse(self.sidecar.exists())
        self.assertEqual(list(self.images.iterdir()), [])
        self.assert_scoped()

    def test_worker_cleanup_or_recreation_failure_skips_engine_and_emits_failure(self):
        for operation in ("rmtree", "mkdir"):
            worker = self.real_worker()
            failures = []
            worker.failed.connect(lambda *args: failures.append(args))
            target = self.jobs.shutil if operation == "rmtree" else Path
            with patch.object(target, operation, side_effect=PermissionError("cleanup denied")), \
                 patch.object(self.jobs, "run_kosmos_single_image") as engine:
                worker.run()
            self.assertEqual(len(failures), 1)
            self.assertIn("cleanup denied", failures[0][1])
            engine.assert_not_called()
        self.assert_scoped()

    def test_worker_cancelled_before_start_preserves_outputs(self):
        worker = self.real_worker()
        worker.stop()
        with patch.object(self.jobs, "run_kosmos_single_image") as engine:
            worker.run()
        engine.assert_not_called()
        self.assertTrue(self.result.exists())

    def test_cancellation_during_cleanup_does_not_enter_engine(self):
        worker = self.real_worker()
        clear = self.jobs._clear_job_outputs
        def cancel_after_cleanup(*args, **kwargs):
            clear(*args, **kwargs)
            worker.stop()
        with patch.object(self.jobs, "_clear_job_outputs", side_effect=cancel_after_cleanup), \
             patch.object(self.jobs, "run_kosmos_single_image") as engine:
            worker.run()
        engine.assert_not_called()

    def test_nested_symlink_is_unlinked_without_deleting_its_target(self):
        external = self.root / "external"
        external.mkdir()
        marker = external / "keep.txt"
        marker.write_text("keep")
        (self.images / "linked").symlink_to(external, target_is_directory=True)
        self.jobs._clear_job_outputs(self.root, "selected", self.source)
        self.assertEqual(marker.read_text(), "keep")

    def test_worker_rejects_noncanonical_or_shared_input_directory(self):
        worker = self.original_worker("selected", "single_image", str(self.source), str(self.root), str(self.root))
        failed = []
        worker.failed.connect(lambda *args: failed.append(args))
        with patch.object(self.jobs, "run_kosmos_single_image") as engine:
            worker.run()
        engine.assert_not_called()
        self.assertEqual(len(failed), 1)
        self.assert_scoped()

    def test_view_delegates_restart_and_explains_discard_without_arbitrary_trash(self):
        view = SimpleNamespace(job_db=self.db, job_controller=self.controller,
                               force_immediate_refresh=Mock())
        with patch.object(self.views, "move_to_trash") as trash, \
             patch.object(self.views.InfoBar, "success") as notice:
            self.views.JobControlView.restart_job(view, "selected")
        trash.assert_not_called()
        self.assertIn("discarded", notice.call_args.kwargs["content"])
        view.force_immediate_refresh.assert_called_once()
        self.assert_scoped()

    def test_view_retained_worker_notice_preserves_outputs(self):
        self.controller.workers["selected"] = ControlledWorker("selected")
        view = SimpleNamespace(job_db=self.db, job_controller=self.controller,
                               force_immediate_refresh=Mock())
        with patch.object(self.views.InfoBar, "error") as notice:
            self.views.JobControlView.restart_job(view, "selected")
        self.assertIn("previous worker", notice.call_args.kwargs["content"])
        self.assertTrue(self.result.exists())

    def add_bulk_job(self, job_id, status="cancelled"):
        self.db.jobs[job_id] = SimpleNamespace(id=job_id, status=status, input_path=str(self.source),
                                             input_type="single_image", name=job_id, error_message=None)
        return self.seed(job_id)

    def finish_bulk(self, *, request=True):
        results = []
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        def done(summary):
            results.append(summary)
            loop.quit()
        self.controller.bulk_restart_finished.connect(done)
        try:
            if request:
                self.assertTrue(self.controller.restart_failed_and_cancelled_jobs())
            timer.start(2000)
            loop.exec()
        finally:
            timer.stop()
            self.controller.bulk_restart_finished.disconnect(done)
        self.assertEqual(len(results), 1, "Bulk restart did not finish")
        self.assertFalse(self.controller.bulk_restart_active())
        return results[0]

    def test_bulk_includes_both_states_and_ignores_other_statuses(self):
        cancelled = self.add_bulk_job("cancelled")
        failed = self.add_bulk_job("failed", "error")
        healthy = [self.add_bulk_job(name, name) for name in ("pending", "running", "complete")]
        result = self.finish_bulk()
        self.assertEqual((result["total"], result["requeued"]), (3, 3))
        for path in (self.result, self.sidecar, self.images, *cancelled, *failed):
            self.assertFalse(path.exists())
        for outputs in healthy:
            self.assertTrue(all(path.exists() for path in outputs))
        self.assert_scoped()

    def test_bulk_manual_action_respects_cpu_slots_without_enabling_auto_start(self):
        self.settings.max_concurrent_jobs = 2
        self.add_bulk_job("second")
        self.add_bulk_job("third", "error")
        result = self.finish_bulk()
        self.assertEqual((result["started"], result["pending"]), (2, 1))
        self.assertEqual(list(self.controller.workers), ["selected", "second"])
        self.assertEqual(self.db.jobs["third"].status, "pending")
        self.assertFalse(self.settings.auto_start_jobs)

    def test_bulk_cuda_starts_one_despite_larger_saved_limit(self):
        self.settings.max_concurrent_jobs = 3
        self.add_bulk_job("second")
        self.add_bulk_job("third")
        with patch.object(self.jobs, "cuda_is_available", return_value=True):
            result = self.finish_bulk()
        self.assertEqual((result["started"], result["pending"]), (1, 2))
        self.assertEqual(self.settings.max_concurrent_jobs, 3)

    def test_bulk_after_poison_uses_cpu_slots_without_cuda_queries(self):
        from app.utils import gpu_resource_manager as resources
        self.settings.max_concurrent_jobs = 3
        self.add_bulk_job("second")
        self.add_bulk_job("third")
        with patch.object(resources, "_cuda_fault_reason", "CUDA error: illegal memory access"), \
             patch.object(self.jobs, "cuda_is_available") as available:
            result = self.finish_bulk()
        self.assertEqual(result["started"], 3)
        available.assert_not_called()

    def test_bulk_exiting_workers_block_cleanup_and_reserve_capacity(self):
        outputs = self.add_bulk_job("exiting")
        self.controller.workers["exiting"] = ControlledWorker("exiting")
        result = self.finish_bulk()
        self.assertEqual((result["blocked"], result["requeued"], result["pending"]), (1, 1, 1))
        self.assertTrue(all(path.exists() for path in outputs))
        self.assertEqual(self.db.jobs["exiting"].status, "cancelled")
        self.construct.assert_not_called()

    def test_bulk_cleanup_error_is_reported_and_other_jobs_continue(self):
        self.add_bulk_job("second")
        clear = self.jobs._clear_job_outputs
        def fail_one(root, job_id, source, **kwargs):
            if job_id == "selected":
                raise PermissionError("locked selected output")
            return clear(root, job_id, source, **kwargs)
        with patch.object(self.jobs, "_clear_job_outputs", side_effect=fail_one):
            result = self.finish_bulk()
        self.assertEqual((result["failed"], result["requeued"]), (1, 1))
        self.assertIn("locked selected", self.job.error_message)
        self.assertTrue(self.result.exists())
        self.assertEqual(list(self.controller.workers), ["second"])

    def test_bulk_duplicate_click_and_empty_batch_do_not_repeat_cleanup(self):
        self.assertTrue(self.controller.restart_failed_and_cancelled_jobs())
        self.assertFalse(self.controller.restart_failed_and_cancelled_jobs())
        result = self.finish_bulk(request=False)
        self.assertEqual(result["requeued"], 1)
        self.assertEqual(self.finish_bulk()["total"], 0)
        self.construct.assert_called_once()

    def test_bulk_revalidates_changed_and_deleted_jobs_before_cleanup(self):
        outputs = self.add_bulk_job("removed")
        self.assertTrue(self.controller.restart_failed_and_cancelled_jobs())
        self.job.status = "complete"
        del self.db.jobs["removed"]
        result = self.finish_bulk(request=False)
        self.assertEqual((result["requeued"], result["skipped"]), (0, 2))
        self.assertTrue(self.result.exists())
        self.assertTrue(all(path.exists() for path in outputs))
        self.construct.assert_not_called()

    def test_bulk_snapshot_does_not_restart_jobs_added_mid_batch(self):
        self.assertTrue(self.controller.restart_failed_and_cancelled_jobs())
        outputs = self.add_bulk_job("late")
        result = self.finish_bulk(request=False)
        self.assertEqual(result["total"], 1)
        self.assertTrue(all(path.exists() for path in outputs))
        self.assertEqual(self.db.jobs["late"].status, "cancelled")

    def test_bulk_yields_to_other_events_between_jobs(self):
        self.add_bulk_job("second")
        self.add_bulk_job("third")
        events = []
        restart = self.controller.restart_job
        def observe(job_id):
            events.append(job_id)
            return restart(job_id)
        with patch.object(self.controller, "restart_job", side_effect=observe):
            self.assertTrue(self.controller.restart_failed_and_cancelled_jobs())
            QTimer.singleShot(0, lambda: events.append("UI event"))
            self.finish_bulk(request=False)
        self.assertLess(events.index("UI event"), events.index("third"))

    def test_bulk_unexpected_db_error_does_not_abort_batch(self):
        self.add_bulk_job("second")
        get = self.db.get_job
        def broken(job_id):
            if job_id == "selected":
                raise OSError("DB lookup failed")
            return get(job_id)
        with patch.object(self.db, "get_job", side_effect=broken):
            result = self.finish_bulk()
        self.assertEqual((result["failed"], result["requeued"]), (1, 1))
        self.assertEqual(self.job.status, "error")
        self.assertIn("DB lookup failed", self.job.error_message)

    def test_bulk_pending_jobs_refill_only_after_thread_exit_and_when_auto_enabled(self):
        self.add_bulk_job("second")
        result = self.finish_bulk()
        self.assertEqual(result["pending"], 1)
        worker = self.controller.workers["selected"]
        worker.completed.emit("selected")
        self.assertEqual(self.db.jobs["second"].status, "pending")
        self.settings.auto_start_jobs = True
        worker.exit_thread()
        self.assertEqual(self.db.jobs["second"].status, "running")

    def test_bulk_view_button_signal_counts_and_pagination_scroll_are_preserved(self):
        from test_job_notices import summary
        with patch.object(self.views, "Settings", return_value=self.settings), \
             patch.object(self.views, "JobDB", return_value=self.db), \
             patch.object(self.views.JobControlView, "force_immediate_refresh") as refresh, \
             patch.object(self.views.JobControlView, "refresh_jobs"), \
             patch.object(self.views.InfoBar, "success") as toast:
            view = self.views.JobControlView(self.controller)
            try:
                view._has_loaded_once = True
                view._displayed_job_count = 70
                view.resize(900, 600)
                view._apply_jobs_snapshot([summary(str(i), "error") for i in range(60)], 120)
                view.show()
                self.app.processEvents()
                bar = view.jobs_list.verticalScrollBar()
                bar.setValue(min(100, bar.maximum()))
                previous = bar.value()
                self.assertGreater(previous, 0)
                resets = []
                view.job_model.modelReset.connect(lambda: resets.append(True))
                view.restart_all_btn.click()
                self.assertFalse(view.restart_all_btn.isEnabled())
                late_view = self.views.JobControlView(self.controller)
                try:
                    self.assertFalse(late_view.restart_all_btn.isEnabled())
                    self.finish_bulk(request=False)
                    self.assertTrue(view.restart_all_btn.isEnabled())
                    self.assertTrue(late_view.restart_all_btn.isEnabled())
                finally:
                    late_view.close()
                self.assertEqual(view._displayed_job_count, 70)
                self.assertEqual(view.job_model.rowCount(), 60)
                self.assertEqual(bar.value(), previous)
                self.assertEqual(resets, [])
                self.assertTrue(all(call.kwargs.get("reset_pagination", False) is False for call in refresh.call_args_list))
                self.assertIn("Requeued 1", toast.call_args.kwargs["content"])
                self.assertIn("discarded", view.restart_all_btn.toolTip())
            finally:
                view.close()

    def test_bulk_empty_or_partial_view_notice_is_not_false_success(self):
        view = SimpleNamespace(force_immediate_refresh=Mock())
        base = dict(total=0, requeued=0, started=0, pending=0, failed=0, blocked=0, skipped=0)
        with patch.object(self.views.InfoBar, "info") as empty:
            self.views.JobControlView._on_bulk_restart_finished(view, base)
        self.assertIn("no cancelled", empty.call_args.kwargs["content"])
        with patch.object(self.views.InfoBar, "warning") as warning:
            self.views.JobControlView._on_bulk_restart_finished(view, {**base, "total": 2, "blocked": 1, "failed": 1})
        self.assertIn("1 failed", warning.call_args.kwargs["content"])


if __name__ == "__main__":
    unittest.main()
