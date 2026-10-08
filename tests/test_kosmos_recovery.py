"""Kosmos failure contracts using generated images and offline model doubles."""

import importlib
import os
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.utils import gpu_resource_manager as resources, log_context


class KosmosErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory(prefix="textum-kosmos-import-")
        cls.addClassCleanup(directory.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": directory.name, "HF_HUB_OFFLINE": "1"}):
            cls.kosmos = importlib.import_module("app.modules.kosmos")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-kosmos-errors-"))
        self.path = os.path.join(self.directory, "generated.png")
        Image.new("RGB", (12, 8), "white").save(self.path)
        self.pages = [{"image_path": self.path, "page_id": "1.1"},
                      {"image_path": self.path, "page_id": "1.2"}]
        self.model, self.processor = Mock(), Mock()
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.available = self.enterContext(patch.object(self.kosmos, "cuda_is_available", return_value=False))
        self.cache = self.enterContext(patch.object(self.kosmos, "cuda_empty_cache"))
        self.loader = self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(self.model, self.processor, "cpu", self.kosmos.float32)))
        self.enterContext(patch.object(self.kosmos, "add_page_identifiers", return_value=self.pages))
        for name in ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file"):
            self.enterContext(patch.object(self.kosmos, name, return_value=[self.path, self.path]))
        self.real_inference = self.kosmos._run_ocr_on_pil_image
        self.ocr = self.enterContext(patch.object(self.kosmos, "_run_ocr_on_pil_image", side_effect=lambda *args: self.success()))

    def success(self):
        return {"lines": ["raw"], "original_annotated": [{"text": "raw", "bbox": [1, 2, 10, 7], "line_id": 0}], "line_map": [0], "error": None}

    def modes(self):
        return (self.kosmos.run_kosmos_single_image, self.kosmos.run_kosmos_image_folder, self.kosmos.run_kosmos_pdf)

    def test_all_modes_fail_with_context_and_original_cause(self):
        for entry in self.modes():
            with self.subTest(entry=entry.__name__):
                error = ValueError("generation failed")
                self.ocr.reset_mock()
                self.ocr.side_effect = error
                with self.assertRaisesRegex(RuntimeError, "page 1/2 page_id=1.1.*generation failed") as caught:
                    entry(self.path, self.directory)
                self.assertIs(caught.exception.__cause__, error)
                self.assertIn(self.path, str(caught.exception))
                self.assertEqual(self.ocr.call_count, 1)
                self.assertIsNone(log_context._page_id_var.get())

    def test_second_page_failure_does_not_return_successful_prefix(self):
        for entry in self.modes():
            self.ocr.side_effect = [self.success(), OSError("second failed")]
            with self.assertRaisesRegex(RuntimeError, "page 2/2 page_id=1.2.*second failed"):
                entry(self.path, self.directory)
            self.assertIsNone(log_context._page_id_var.get())

    def test_structured_errors_rejected_but_error_like_text_allowed(self):
        for entry in self.modes():
            self.ocr.side_effect = lambda *args: {"lines": ["Could not extract text"], "error": "structured failure"}
            with self.assertRaisesRegex(RuntimeError, "structured failure"):
                entry(self.path, self.directory)
            self.ocr.side_effect = lambda *args: {**self.success(), "lines": ["Could not extract text: quoted in document"]}
            self.assertEqual(entry(self.path, self.directory)[0]["lines"], ["Could not extract text: quoted in document"])

    def test_success_preserves_annotations_order_and_language(self):
        for entry in self.modes():
            result = entry(self.path, self.directory, language="German", double_pages=True, selected_rotation=90)
            self.assertEqual([page["page_id"] for page in result], ["1.1", "1.2"])
            self.assertEqual(result[0]["original_annotated"], self.success()["original_annotated"])
            self.assertEqual(result[0]["line_map"], [0])
            self.assertEqual(self.ocr.call_args.args[-1], "German")

    def test_cancellation_before_and_between_pages_is_not_failure(self):
        for entry in self.modes():
            self.assertEqual(entry(self.path, self.directory, should_stop_check=lambda: True), [])
            self.ocr.reset_mock()
            result = entry(self.path, self.directory, should_stop_check=lambda: self.ocr.call_count > 0)
            self.assertEqual(len(result), 1)
            self.assertIsNone(result[0]["error"])
        self.loader.return_value = None
        self.assertIsNone(self.kosmos.run_kosmos_pdf(self.path, self.directory))

    def test_preprocessing_errors_propagate_with_cleanup(self):
        for entry, preprocessing in zip(self.modes(), ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file")):
            with patch.object(self.kosmos, preprocessing, side_effect=OSError("preprocessing failed")), \
                 patch.object(self.kosmos, "cleanup_kosmos_model") as cleanup:
                with self.assertRaisesRegex(OSError, "preprocessing failed"):
                    entry(self.path, self.directory)
                cleanup.assert_called_once_with(self.model, self.processor)

    def test_empty_pages_are_not_errors(self):
        with patch.object(self.kosmos, "add_page_identifiers", return_value=[]):
            for entry in self.modes():
                self.assertEqual(entry(self.path, self.directory), [])
        self.ocr.assert_not_called()

    def test_image_is_closed_on_success_and_failure(self):
        captured = []
        def recognize(image, *args):
            captured.append(image)
            return self.success()
        self.ocr.side_effect = recognize
        self.kosmos._run_ocr_on_image_path(self.path, self.model, self.processor, "cpu", None)
        with self.assertRaises(ValueError):
            captured[0].getpixel((0, 0))
        def fail(image, *args):
            captured.append(image)
            raise OSError("image failed")
        self.ocr.side_effect = fail
        with self.assertRaisesRegex(OSError, "image failed"):
            self.kosmos._run_ocr_on_image_path(self.path, self.model, self.processor, "cpu", None)
        with self.assertRaises(ValueError):
            captured[1].getpixel((0, 0))

    def test_cleanup_failure_does_not_replace_original_error(self):
        self.available.return_value = True
        self.model.to.side_effect = OSError("cleanup transfer failed")
        self.cache.side_effect = OSError("cache cleanup failed")
        self.ocr.side_effect = ValueError("original OCR failed")
        with self.assertRaisesRegex(RuntimeError, "original OCR failed") as caught:
            self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_cuda_fault_and_oom_remain_distinct_without_retry(self):
        for message, poison in (("CUDA out of memory", False), ("CUDA error: illegal memory access", True)):
            with patch.object(resources, "_cuda_fault_reason", None):
                self.ocr.reset_mock()
                self.available.reset_mock()
                self.cache.reset_mock()
                self.ocr.side_effect = RuntimeError(message)
                with self.assertRaisesRegex(RuntimeError, message) as caught:
                    self.kosmos.run_kosmos_pdf(self.path, self.directory)
                self.assertTrue(resources.is_cuda_error(caught.exception))
                self.assertEqual(resources.cuda_fault_reason() is not None, poison)
                self.assertEqual(self.ocr.call_count, 1)
                if poison:
                    self.available.assert_not_called()
                    self.cache.assert_not_called()

    def test_actual_inference_stages_raise_instead_of_returning_error_text(self):
        with patch.object(self.kosmos, "_run_ocr_on_pil_image", new=self.real_inference):
            for stage in ("encode", "transfer", "generate", "decode", "postprocess", "language"):
                error = ValueError(f"{stage} failed")
                def step(name, result):
                    if name == stage:
                        raise error
                    return result
                tensor = SimpleNamespace(shape=(1, 2), to=lambda *args: step("transfer", tensor))
                processor = Mock(side_effect=lambda **kwargs: step("encode", {"height": 8, "width": 12, "input_ids": tensor, "flattened_patches": tensor}))
                processor.batch_decode.side_effect = lambda *args, **kwargs: step("decode", ["text"])
                embedding = SimpleNamespace(padding_idx=0, weights=SimpleNamespace(size=lambda axis: 10000))
                model = SimpleNamespace(text_model=SimpleNamespace(model=SimpleNamespace(embed_positions=embedding)), generate=lambda **kwargs: step("generate", "tokens"))
                with patch.object(self.kosmos, "post_process_kosmos", side_effect=lambda *args: step("postprocess", self.success())), \
                     patch.object(self.kosmos, "apply_language_processing", side_effect=lambda *args: step("language", self.success())):
                    with self.assertRaises(ValueError) as caught:
                        self.kosmos._run_ocr_on_pil_image(Image.new("RGB", (12, 8)), model, processor, "cpu", None)
                self.assertIs(caught.exception, error)

    def test_real_worker_controller_marks_all_printed_modes_failed_without_save(self):
        from PySide6.QtWidgets import QApplication
        from test_job_scheduling import MemoryJobDB
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory,
                                     "HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true"}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        db = MemoryJobDB()
        settings = SimpleNamespace(working_directory=self.directory, auto_start_jobs=False)
        with patch.object(jobs, "JobDB", return_value=db):
            controller = jobs.JobController(settings)
        for input_type in ("single_image", "folder", "pdf"):
            db.jobs["failed"] = SimpleNamespace(id="failed", status="running")
            worker = jobs.JobWorker("failed", input_type, self.path, self.directory, self.directory)
            failed, completed = [], []
            worker.failed.connect(controller._on_job_failed)
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(lambda *args: completed.append(args))
            self.ocr.side_effect = ValueError("OCR failed")
            with patch.object(jobs, "save_job") as save:
                worker.run()
            self.assertEqual(len(failed), 1)
            self.assertIn("page_id=1.1", failed[0][1])
            self.assertEqual(db.jobs["failed"].status, "error")
            self.assertEqual(completed, [])
            save.assert_not_called()
            self.assertFalse(os.path.exists(os.path.join(self.directory, "failed.json")))


if __name__ == "__main__":
    unittest.main()
