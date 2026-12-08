"""Tests for GPU-slot concurrency, job card device display, and Churro max_pixels clamp."""
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QListView, QStyleOptionViewItem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.job_db import Job, JobDB, JobSummary
from app.utils import gpu_resource_manager as resources
from app.views.job_card_delegate import JobCardDelegate


class _FakeWorker(QObject):
    completed = Signal(str)
    failed = Signal(str, str)
    cpu_fallback = Signal(str, str, str)
    cuda_fault = Signal(str, str)
    finished = Signal()

    def __init__(self, job_id, *args, model_id=None, **kwargs):
        super().__init__()
        self.job_id = job_id
        self.model_id = model_id
        self.uses_gpu = False
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def exit_thread(self):
        self.finished.emit()


class GpuSlotAndDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.jobs_module = importlib.import_module("app.controller.job")
        cls.churro_module = importlib.import_module("app.modules.churro3b")

    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory(prefix="textum-gpu-slot-"))
        self.settings = SimpleNamespace(
            working_directory=self.tmp,
            max_concurrent_jobs=3,
            auto_start_jobs=False,
            enable_notification_sound=False,
            reload=lambda: None,
            get_selected_model=lambda jt: "churro3b" if jt == "handwritten" else "kosmos-2.5",
        )
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.enterContext(patch.object(self.jobs_module, "validate_job_models", return_value=(True, None, None)))
        self.enterContext(patch.object(self.jobs_module, "JobWorker", side_effect=_FakeWorker))
        self.controller = self.jobs_module.JobController(self.settings)

    def _add_job(self, job_id: str, job_type: str, model_id: str) -> Job:
        job = Job(
            id=job_id,
            name=f"Job {job_id}",
            job_type=job_type,
            input_type="single_image",
            input_path=str(Path(self.tmp) / f"{job_id}.png"),
            added_time=f"2026-12-08T12:00:0{len(self.controller.job_db.list_jobs())}",
            status="pending",
            main_language="Unset",
            double_pages=False,
            selected_rotation=0,
            model_id=model_id,
        )
        self.controller.job_db.add_job(job)
        return job

    def test_cpu_churro_does_not_block_gpu_kosmos_on_8gb_card_while_gpu_jobs_serialize(self):
        eight_gb = int(8.0 * 1024**3)
        with patch.object(self.jobs_module, "cuda_is_available", return_value=True), \
                patch.object(resources.torch.cuda, "is_available", return_value=True), \
                patch.object(resources.torch.cuda, "get_device_capability", return_value=(6, 1)), \
                patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_61", "sm_75"]), \
                patch.object(resources.torch.cuda, "mem_get_info", return_value=(int(7.2 * 1024**3), eight_gb)):
            self._add_job("churro-1", "handwritten", "churro3b")
            self._add_job("kosmos-1", "printed", "kosmos-2.5")
            self._add_job("trocr-1", "handwritten", "trocr")
            self._add_job("churro-2", "handwritten", "churro3b")

            # Churro3B needs >8 GiB so it runs on CPU and does not hold the GPU slot.
            self.assertTrue(self.controller.start_job("churro-1"))
            self.assertEqual(self.controller.job_db.get_job("churro-1").device, "cpu")
            self.assertFalse(self.controller.workers["churro-1"].uses_gpu)

            # Kosmos-2.5 fits on 8 GiB and can run on GPU alongside CPU Churro3B.
            self.assertTrue(self.controller.start_job("kosmos-1"))
            self.assertEqual(self.controller.job_db.get_job("kosmos-1").device, "cuda")
            self.assertTrue(self.controller.workers["kosmos-1"].uses_gpu)

            # TrOCR also wants the GPU slot, so it is blocked while Kosmos-2.5 holds it.
            self.assertFalse(self.controller.start_job("trocr-1"))
            self.assertEqual(self.controller.last_start_failure_reason[0], "gpu_concurrency_limit")

            # A second CPU Churro3B job can still use the 3rd total slot.
            self.assertTrue(self.controller.start_job("churro-2"))
            self.assertEqual(self.controller.job_db.get_job("churro-2").device, "cpu")

            # Total concurrency limit (3/3) now blocks any 4th job.
            self._add_job("churro-3", "handwritten", "churro3b")
            self.assertFalse(self.controller.start_job("churro-3"))
            self.assertEqual(self.controller.last_start_failure_reason[0], "concurrency_limit")

    def test_ocr_execution_slot_bypasses_gpu_lock_for_oversized_model(self):
        eight_gb = int(8.0 * 1024**3)
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
                patch.object(resources.torch.cuda, "get_device_capability", return_value=(6, 1)), \
                patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_61"]), \
                patch.object(resources.torch.cuda, "mem_get_info", return_value=(int(7.2 * 1024**3), eight_gb)):
            # Hold the GPU slot with Kosmos-2.5.
            with resources.ocr_execution_slot(model_name="kosmos-2.5") as gpu_admitted:
                self.assertTrue(gpu_admitted)
                # Churro3B cannot fit on 8 GiB, so it bypasses the GPU slot without blocking.
                with resources.ocr_execution_slot(model_name="churro3b") as cpu_admitted:
                    self.assertTrue(cpu_admitted)

    def test_cpu_fallback_updates_recorded_job_device_and_card_renders_device(self):
        self._add_job("k1", "printed", "kosmos-2.5")
        with patch.object(self.jobs_module, "cuda_is_available", return_value=True):
            self.assertTrue(self.controller.start_job("k1"))
        self.assertEqual(self.controller.job_db.get_job("k1").device, "cuda")

        worker = self.controller.workers["k1"]
        worker.cpu_fallback.emit("k1", "kosmos-2.5", "Insufficient GPU memory")
        self.assertEqual(self.controller.job_db.get_job("k1").device, "cpu")

        view = QListView()
        self.addCleanup(view.deleteLater)
        delegate = JobCardDelegate(view)
        option = QStyleOptionViewItem()
        for device, expected in (("cuda", "Device: GPU (CUDA)"), ("cpu", "Device: CPU"), (None, None)):
            summary = JobSummary(
                id="s1",
                name="Sample",
                job_type="printed",
                input_type="single_image",
                input_path="/tmp/a.png",
                added_time="2026-12-08T12:00:00",
                status="complete",
                start_time="2026-12-08T12:00:01",
                end_time="2026-12-08T12:00:05",
                error_message=None,
                json_path="/tmp/s1.json",
                main_language="Unset",
                double_pages=False,
                selected_rotation=0,
                model_id="kosmos-2.5",
                device=device,
            )
            entries, _ = delegate._content_layout(option, summary, [], 800)
            rendered = "\n".join(layout.text() for layout, _, _ in entries)
            if expected is not None:
                self.assertIn(expected, rendered)
            else:
                self.assertNotIn("Device:", rendered)

    def test_legacy_jobs_db_migrates_device_column_safely(self):
        with tempfile.TemporaryDirectory(prefix="textum-device-mig-") as legacy_dir:
            db_path = Path(legacy_dir) / "jobs.db"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE jobs (id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, job_type VARCHAR, "
                "input_type VARCHAR, input_path VARCHAR, added_time VARCHAR, status VARCHAR, "
                "start_time VARCHAR, end_time VARCHAR, error_message VARCHAR, json_path VARCHAR, "
                "main_language VARCHAR, double_pages BOOLEAN, selected_rotation INTEGER, model_id VARCHAR)"
            )
            conn.execute(
                "INSERT INTO jobs (id, name, job_type, input_type, input_path, added_time, status, model_id) "
                "VALUES ('old', 'Legacy', 'printed', 'single_image', '/tmp/p.png', '2026-01-01', 'complete', 'kosmos-2.5')"
            )
            conn.commit()
            conn.close()

            settings = SimpleNamespace(working_directory=legacy_dir)
            db = JobDB(settings)
            row = db.get_job("old")
            self.assertIsNotNone(row)
            self.assertIsNone(row.device)

    def test_churro_processor_clamps_longest_edge_even_if_from_pretrained_ignores_max_pixels(self):
        fake_image_processor = SimpleNamespace(
            size={"longest_edge": 4014080, "shortest_edge": 401408},
            max_pixels=4014080,
        )
        fake_tokenizer = Mock()
        fake_processor = SimpleNamespace(image_processor=fake_image_processor, tokenizer=fake_tokenizer)

        with patch("transformers.models.qwen2_5_vl.Qwen2_5_VLProcessor.get_processor_dict", return_value=({}, {})), \
                patch("transformers.models.qwen2_vl.Qwen2VLImageProcessorPil.from_pretrained", return_value=fake_image_processor), \
                patch("transformers.models.qwen2.Qwen2Tokenizer.from_pretrained", return_value=fake_tokenizer), \
                patch("transformers.models.qwen2_5_vl.Qwen2_5_VLProcessor.from_args_and_dict", return_value=fake_processor):
            loaded = self.churro_module._load_churro3b_processor("/fake/repo", max_pixels=2048 * 28 * 28)

        self.assertEqual(loaded.image_processor.size["longest_edge"], 2048 * 28 * 28)
        self.assertEqual(loaded.image_processor.max_pixels, 2048 * 28 * 28)


if __name__ == "__main__":
    unittest.main()
