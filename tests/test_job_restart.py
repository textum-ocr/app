"""Scoped discard-before-retry checks; never touch installed jobs or source assets."""

import importlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_job_scheduling import ControlledWorker, MemoryJobDB


class JobRestartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = TemporaryDirectory(prefix="textum-restart-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": config.name, "HF_HUB_OFFLINE": "1", "QT_QPA_PLATFORM": "offscreen"}):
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


if __name__ == "__main__":
    unittest.main()
