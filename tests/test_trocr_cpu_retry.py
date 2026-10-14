"""TrOCR page lifetime contracts; no model weights or committed image fixtures."""

import importlib
import gc
import os
import sys
import unittest
import weakref
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.utils import gpu_resource_manager as resources
from app.utils import log_context, model_lock


class Model:
    def eval(self):
        return self


class TrOCRPageLifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory(prefix="textum-trocr-import-")
        cls.addClassCleanup(directory.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": directory.name, "HF_HUB_OFFLINE": "1"}):
            cls.trocr = importlib.import_module("app.modules.trocr")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-trocr-test-"))
        self.path = os.path.join(self.directory, "generated.png")
        self.crop = np.full((8, 12, 3), 180, dtype=np.uint8)
        Image.fromarray(self.crop).save(self.path)
        self.lines = [{"line_image": self.crop, "bbox": (1, 2, 10, 7), "line_number": i} for i in range(2)]
        self.pages = [{"image_path": self.path, "page_id": "1.1"},
                      {"image_path": self.path, "page_id": "1.2"}]
        self.refs = []
        self.events = []
        self.device = "cpu"
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.enterContext(patch.object(self.trocr, "select_model_device", side_effect=lambda *a, **kw: ("cpu" if kw.get("force_cpu") else self.device, None)))
        self.construct = self.enterContext(patch.object(self.trocr.VisionEncoderDecoderModel, "from_pretrained", side_effect=self.make_model))
        self.processor = self.enterContext(patch.object(self.trocr.TrOCRProcessor, "from_pretrained", side_effect=self.make_processor))
        self.segment = self.enterContext(patch.object(self.trocr, "segment_lines_from_path_yolo", side_effect=self.segment_page))
        self.original_line_runner = self.trocr._run_trocr_on_line
        # Plain functions avoid Mock call histories retaining models and processors.
        self.enterContext(patch.object(self.trocr, "_run_trocr_on_line", new=self.recognize))
        self.cache = self.enterContext(patch.object(self.trocr, "cuda_empty_cache", side_effect=self.clean_cache))
        self.available = self.enterContext(patch.object(self.trocr, "cuda_is_available", return_value=True))

    def assert_released(self):
        self.assertTrue(all(ref() is None for ref in self.refs))

    def make_model(self, *args, **kwargs):
        self.assert_released()
        self.events.append("load")
        model = Model()
        model.cycle = model  # Exercise collection, not only reference counting.
        self.refs.append(weakref.ref(model))
        return model

    def make_processor(self, *args, **kwargs):
        processor = Model()
        self.refs.append(weakref.ref(processor))
        return processor

    def segment_page(self, **kwargs):
        self.assert_released()
        self.events.append("segment")
        return self.lines

    def recognize(self, line, model, processor, device, dtype, *options):
        self.assertIs(self.refs[-2](), model)
        self.assertIs(self.refs[-1](), processor)
        self.events.append("line")
        return {"text": "raw text", "bbox": list(line["bbox"])}

    def clean_cache(self):
        self.assert_released()
        self.events.append("cache")

    def process(self, **kwargs):
        return self.trocr._process_page_info(self.pages, "Unset", "none", **kwargs)

    def test_all_public_input_modes_load_after_segmentation_per_page(self):
        for entry, preprocessing in (("run_trocr_single_image", "preprocess_single_image"),
                                     ("run_trocr_image_folder", "preprocess_image_folder"),
                                     ("run_trocr_pdf", "preprocess_pdf_file")):
            with self.subTest(entry=entry):
                self.events.clear()
                with patch.object(self.trocr, preprocessing, return_value=[self.path, self.path]), \
                     patch.object(self.trocr, "add_page_identifiers", return_value=self.pages):
                    result = getattr(self.trocr, entry)(self.path, self.directory, double_pages=True)
                self.assertEqual([page["page_id"] for page in result], ["1.1", "1.2"])
                self.assertEqual(self.events, ["segment", "load", "line", "line"] * 2)
                self.assert_released()
        self.assertEqual(self.construct.call_count, 6)
        self.cache.assert_not_called()

    def test_cuda_references_released_before_cache_and_next_page(self):
        self.device = "cuda"
        self.process()
        self.assertEqual(self.events, ["segment", "load", "line", "line", "cache"] * 2)
        self.assertEqual(self.cache.call_count, 2)

    def test_language_processing_preserves_raw_annotations_boxes_and_maps(self):
        def postprocess(result, language):
            self.assertEqual(language, "German")
            result["lines"] = ["edited"] * len(result["lines"])
            return result
        with patch.object(self.trocr, "apply_language_processing", new=postprocess):
            result = self.trocr._run_trocr_on_lines(self.lines, "German", "none")
        self.assertEqual(result["lines"], ["edited", "edited"])
        self.assertEqual(result["line_map"], [0, 1])
        self.assertEqual(result["original_annotated"], [
            {"text": "raw text", "bbox": [1, 2, 10, 7], "line_id": i} for i in range(2)])
        self.assert_released()

    def test_cancel_before_page_does_not_segment_or_load(self):
        self.assertEqual(self.process(should_stop_check=lambda: True), [])
        self.segment.assert_not_called()
        self.construct.assert_not_called()

    def test_cancel_after_segmentation_does_not_load(self):
        self.assertIsNone(self.process(should_stop_check=lambda: "segment" in self.events))
        self.construct.assert_not_called()
        self.assertIsNone(log_context._page_id_var.get())

    def test_cancel_immediately_after_load_releases_model(self):
        self.assertIsNone(self.trocr._run_trocr_on_lines(self.lines, should_stop_check=lambda: "load" in self.events))
        self.assertEqual(self.events, ["load"])
        self.assert_released()

    def test_mid_line_cancellation_retains_partial_annotations_without_next_page(self):
        result = self.process(should_stop_check=lambda: "line" in self.events)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["line_map"], [0])
        self.assertEqual(self.construct.call_count, 1)
        self.assert_released()

    def test_held_load_lock_wait_can_be_cancelled(self):
        checks = 0
        def stop():
            nonlocal checks
            checks += 1
            return checks >= 3
        self.trocr._model_load_lock.acquire()
        try:
            with patch.object(model_lock, "_MODEL_LOAD_LOCK_POLL_INTERVAL", 0.001):
                self.assertIsNone(self.process(should_stop_check=stop))
            self.assertTrue(self.trocr._model_load_lock.locked())
            self.construct.assert_not_called()
            self.assertIsNone(log_context._page_id_var.get())
        finally:
            self.trocr._model_load_lock.release()

    def test_empty_inputs_do_not_load_models(self):
        self.assertEqual(self.trocr._process_page_info([], "Unset", "none"), [])
        with patch.object(self.trocr, "preprocess_pdf_file", return_value=[]):
            self.assertEqual(self.trocr.run_trocr_pdf("empty.pdf", self.directory), [])
        self.construct.assert_not_called()

    def test_preprocessing_failure_does_not_load_models(self):
        with patch.object(self.trocr, "preprocess_image_folder", side_effect=RuntimeError("preprocessing failed")):
            with self.assertRaisesRegex(RuntimeError, "preprocessing failed"):
                self.trocr.run_trocr_image_folder("input", self.directory)
        self.construct.assert_not_called()

    def test_full_image_fallback_and_debug_options_reach_line_recognizer(self):
        self.segment.side_effect = None
        self.segment.return_value = []
        def recognize(line, model, processor, device, dtype, *options):
            self.assertEqual(line["bbox"], (0, 0, 12, 8))
            np.testing.assert_array_equal(line["line_image"], self.crop)
            self.assertEqual(options, ("Unset", "clahe", True, self.directory, 0))
            return {"text": "whole page", "bbox": list(line["bbox"])}
        with patch.object(self.trocr, "_run_trocr_on_line", new=recognize):
            result = self.trocr._process_page_info(self.pages[:1], "Unset", "clahe", save_line_images=True, output_dir=self.directory)
        self.assertEqual(result[0]["original_annotated"][0]["bbox"], [0, 0, 12, 8])
        self.assert_released()

    def test_partial_load_failure_releases_model_and_lock(self):
        self.device = "cuda"
        self.processor.side_effect = RuntimeError("processor failed")
        with self.assertRaisesRegex(RuntimeError, "processor failed"):
            self.trocr._load_trocr_model_and_processor()
        self.assert_released()
        self.cache.assert_called_once()
        self.assertFalse(self.trocr._model_load_lock.locked())

    def test_actual_line_runner_preserves_contrast_and_debug_image_output(self):
        with patch.object(self.trocr, "_run_trocr_on_line", new=self.original_line_runner), \
             patch.object(self.trocr, "enhance_contrast_for_ocr", side_effect=lambda image, method: image) as enhance, \
             patch.object(self.trocr, "_run_trocr_on_image", new=lambda *args: "recognized"):
            result = self.trocr._run_trocr_on_lines(self.lines, enhance_contrast="clahe", save_line_images=True, output_dir=self.directory)
        self.assertEqual(enhance.call_count, 2)
        self.assertTrue(all(call.kwargs["method"] == "clahe" for call in enhance.call_args_list))
        for i in range(2):
            with Image.open(os.path.join(self.directory, "trocr_line_inputs", f"line_{i:04d}.jpg")) as image:
                self.assertEqual(image.size, (12, 8))
        self.assertEqual(result["lines"], ["recognized"] * 2)
        self.assert_released()

    def test_page_processing_error_releases_models(self):
        with patch.object(self.trocr, "apply_language_processing", side_effect=RuntimeError("postprocess failed")):
            with self.assertRaisesRegex(RuntimeError, "page 1/2 page_id=1.1.*postprocess failed"):
                self.process()
        gc.collect()
        self.assert_released()
        self.assertEqual(self.construct.call_count, 1)

    def test_image_processing_stage_errors_preserve_original_exception(self):
        for stage in ("encode", "transfer", "generate", "decode"):
            with self.subTest(stage=stage):
                error = ValueError(f"{stage} failed")
                def perform(name, result):
                    if stage == name:
                        raise error
                    return result
                class Processor:
                    def __call__(self, *args, **kwargs):
                        return perform("encode", SimpleNamespace(pixel_values=SimpleNamespace(
                            to=lambda device: perform("transfer", "pixels"))))
                    def batch_decode(self, *args, **kwargs):
                        return perform("decode", ["text"])
                model = SimpleNamespace(generate=lambda pixels: perform("generate", "tokens"))
                with self.assertRaises(ValueError) as caught:
                    self.trocr._run_trocr_on_image(Image.fromarray(self.crop), model, Processor(), "cpu", None)
                self.assertIs(caught.exception, error)
                self.assertIsNone(resources.cuda_fault_reason())

    def test_invalid_crop_is_a_line_failure_not_ocr_text(self):
        with self.assertRaisesRegex(RuntimeError, "line 3.*unexpected line_image type") as caught:
            self.original_line_runner({"line_image": object(), "bbox": (0, 0, 1, 1)}, None, None, "cpu", None, line_index=3)
        self.assertIsInstance(caught.exception.__cause__, TypeError)

    def test_contrast_and_debug_write_failures_propagate(self):
        for stage in ("contrast", "debug"):
            with self.subTest(stage=stage):
                target = "enhance_contrast_for_ocr" if stage == "contrast" else None
                context = patch.object(self.trocr, target, side_effect=OSError(f"{stage} failed")) if target else patch.object(Image.Image, "save", side_effect=OSError("debug failed"))
                with context:
                    with self.assertRaisesRegex(RuntimeError, f"line 0.*{stage} failed") as caught:
                        self.original_line_runner(self.lines[0], None, None, "cpu", None,
                                                  enhance_contrast="auto" if target else "none",
                                                  save_line_images=True, output_dir=self.directory)
                self.assertIsInstance(caught.exception.__cause__, OSError)

    def test_line_failure_keeps_cause_page_identity_and_stops_later_pages(self):
        failure = ValueError("decoder failed")
        def fail(*args):
            raise failure
        with patch.object(self.trocr, "_run_trocr_on_line", new=self.original_line_runner), \
             patch.object(self.trocr, "_run_trocr_on_image", new=fail):
            with self.assertRaisesRegex(RuntimeError, "page 1/2 page_id=1.1.*line 0.*decoder failed") as caught:
                self.process()
        self.assertIn(self.path, str(caught.exception))
        self.assertIs(caught.exception.__cause__.__cause__, failure)
        self.assertEqual(self.segment.call_count, 1)
        self.assertIsNone(log_context._page_id_var.get())

    def test_structured_page_error_cannot_be_success(self):
        with patch.object(self.trocr, "_run_trocr_on_lines", return_value={"lines": ["incorrect success"], "error": "page failed"}):
            with self.assertRaisesRegex(RuntimeError, "page_id=1.1.*page failed"):
                self.process()
        self.assertEqual(self.segment.call_count, 1)

    def test_second_page_failure_does_not_return_successful_prefix(self):
        calls = 0
        def segment(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("second page failed")
            return self.lines
        self.segment.side_effect = segment
        with self.assertRaisesRegex(RuntimeError, "page 2/2 page_id=1.2.*second page failed"):
            self.process()
        self.assertEqual(self.construct.call_count, 1)
        self.assert_released()

    def test_load_failure_has_page_context_and_stops_processing(self):
        self.construct.side_effect = OSError("missing weights")
        with self.assertRaisesRegex(RuntimeError, "page 1/2.*missing weights") as caught:
            self.process()
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertFalse(self.trocr._model_load_lock.locked())
        self.assertEqual(self.segment.call_count, 1)

    def test_all_public_modes_propagate_preprocessing_and_page_errors(self):
        for entry, preprocessing in (("run_trocr_single_image", "preprocess_single_image"),
                                     ("run_trocr_image_folder", "preprocess_image_folder"),
                                     ("run_trocr_pdf", "preprocess_pdf_file")):
            with self.subTest(entry=entry):
                with patch.object(self.trocr, preprocessing, side_effect=OSError("input failed")):
                    with self.assertRaisesRegex(OSError, "input failed"):
                        getattr(self.trocr, entry)(self.path, self.directory)
                with patch.object(self.trocr, preprocessing, return_value=[self.path]), \
                     patch.object(self.trocr, "add_page_identifiers", return_value=self.pages), \
                     patch.object(self.trocr, "_process_page_info", side_effect=RuntimeError("page failed")):
                    with self.assertRaisesRegex(RuntimeError, "page failed"):
                        getattr(self.trocr, entry)(self.path, self.directory)

    def test_wrapped_cuda_oom_failed_cpu_retry_propagates_without_poisoning(self):
        def fail(*args):
            raise RuntimeError("CUDA out of memory")
        with patch.object(self.trocr, "_run_trocr_on_line", new=self.original_line_runner), \
             patch.object(self.trocr, "_run_trocr_on_image", new=fail):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory") as caught:
                self.process()
        self.assertTrue(resources.is_cuda_error(caught.exception))
        self.assertIsNone(resources.cuda_fault_reason())
        self.assertEqual(self.construct.call_count, 2)

    def test_recognized_error_like_text_is_not_rejected(self):
        with patch.object(self.trocr, "_run_trocr_on_line", new=self.original_line_runner), \
             patch.object(self.trocr, "_run_trocr_on_image", new=lambda *args: "recognition error: quoted in document"):
            result = self.process()
        self.assertEqual(result[0]["lines"][0], "recognition error: quoted in document")
        self.assertIsNone(result[0]["error"])

    def test_actual_worker_fails_all_handwritten_input_modes_without_writing_results(self):
        from PySide6.QtWidgets import QApplication
        from test_job_scheduling import MemoryJobDB
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        settings = SimpleNamespace(working_directory=self.directory, auto_start_jobs=False,
                                   max_concurrent_jobs=1, enable_notification_sound=False)
        db = MemoryJobDB()
        with patch.object(jobs, "JobDB", return_value=db):
            controller = jobs.JobController(settings)
        for input_type, preprocessing in (("single_image", "preprocess_single_image"),
                                          ("folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
            with self.subTest(input_type=input_type):
                worker = jobs.JobWorker("failed-job", input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", "failed-job"), job_type="handwritten", use_churro3b=False)
                failed, completed = [], []
                db.jobs["failed-job"] = SimpleNamespace(id="failed-job", status="running")
                worker.failed.connect(controller._on_job_failed)
                worker.failed.connect(lambda *args: failed.append(args))
                worker.completed.connect(lambda *args: completed.append(args))
                with patch.object(self.trocr, preprocessing, return_value=[self.path]), \
                     patch.object(self.trocr, "add_page_identifiers", return_value=self.pages), \
                     patch.object(self.trocr, "_run_trocr_on_line", new=self.original_line_runner), \
                     patch.object(self.trocr, "_run_trocr_on_image", side_effect=ValueError("inference failed")), \
                     patch.object(jobs, "save_job") as save:
                    worker.run()
                self.assertEqual(len(failed), 1)
                self.assertEqual(failed[0][0], "failed-job")
                self.assertIn("page_id=1.1", failed[0][1])
                self.assertIn("line 0", failed[0][1])
                self.assertEqual(completed, [])
                self.assertEqual(db.jobs["failed-job"].status, "error")
                self.assertIn("inference failed", db.jobs["failed-job"].error_message)
                save.assert_not_called()
                self.assertFalse(os.path.exists(os.path.join(self.directory, "jobs", "failed-job.json")))
                gc.collect()

    def test_segmentation_cuda_retry_restarts_full_page_and_keeps_later_pages_cpu(self):
        attempts = []
        def segment(**kwargs):
            attempts.append(kwargs["force_cpu"])
            if not kwargs["force_cpu"]:
                raise RuntimeError("CUDA out of memory")
            return self.lines
        self.segment.side_effect = segment
        result = self.process()
        self.assertEqual(attempts, [False, True, True])
        self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2"])
        self.assertEqual(result[0]["line_map"], [0, 1])
        event = result[0]["ocr_diagnostics"]["recovery_events"][0]
        self.assertEqual(event, {"kind": "cpu_retry", "reason": "CUDA out of memory", "device": "cpu", "succeeded": True})
        self.assertNotIn("recovery_events", result[1]["ocr_diagnostics"])
        self.assertIsNone(result[0]["error"])
        self.assertIsNone(resources.cuda_fault_reason())

    def test_empty_native_oom_message_still_has_valid_recovery_reason(self):
        self.segment.side_effect = [resources.torch.OutOfMemoryError(), self.lines, self.lines]
        result = self.process()
        from app.models.job_result import normalize_ocr_diagnostics
        diagnostics = normalize_ocr_diagnostics(result[0]["ocr_diagnostics"])
        self.assertEqual(diagnostics["recovery_events"][0]["reason"], "OutOfMemoryError")

    def test_mid_line_cuda_failure_discards_attempt_and_releases_before_cpu_retry(self):
        self.device = "cuda"
        seen = []
        def recognize(line, model, processor, device, dtype, *options):
            seen.append((device, options[-1]))
            if device == "cuda" and options[-1] == 1:
                raise RuntimeError("CUDA error: device-side assert triggered")
            return {"text": device, "bbox": list(line["bbox"])}
        with patch.object(self.trocr, "_run_trocr_on_line", new=recognize):
            result = self.process()
        self.assertEqual(seen, [("cuda", 0), ("cuda", 1), ("cpu", 0), ("cpu", 1), ("cpu", 0), ("cpu", 1)])
        self.assertEqual(result[0]["lines"], ["cpu", "cpu"])
        self.assertEqual(result[0]["line_map"], [0, 1])
        self.assertEqual(result[0]["original_annotated"][1]["bbox"], [1, 2, 10, 7])
        self.assertEqual(self.segment.call_count, 3)
        self.assertEqual(self.construct.call_count, 3)
        self.assert_released()
        self.cache.assert_not_called()
        self.available.assert_not_called()

    def test_partial_cuda_load_failure_reloads_cpu_and_lock_is_released(self):
        self.device = "cuda"
        calls = 0
        def processor(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("CUDA error: illegal memory access")
            return self.make_processor()
        self.processor.side_effect = processor
        result = self.process()
        self.assertEqual(self.construct.call_count, 3)
        self.assertTrue(result[0]["ocr_diagnostics"]["recovery_events"][0]["succeeded"])
        self.assertFalse(self.trocr._model_load_lock.locked())
        self.assert_released()
        self.cache.assert_not_called()

    def test_cancel_after_fault_does_not_start_cpu_attempt(self):
        faulted = False
        def segment(**kwargs):
            nonlocal faulted
            faulted = True
            raise RuntimeError("CUDA out of memory")
        self.segment.side_effect = segment
        self.assertIsNone(self.process(should_stop_check=lambda: faulted))
        self.assertEqual(self.segment.call_count, 1)
        self.construct.assert_not_called()
        self.assertIsNone(log_context._page_id_var.get())

    def test_cancel_during_cpu_segmentation_does_not_load_recognizer(self):
        cancelled = False
        def segment(**kwargs):
            nonlocal cancelled
            if not kwargs["force_cpu"]:
                raise RuntimeError("CUDA out of memory")
            cancelled = True
            return self.lines
        self.segment.side_effect = segment
        self.assertIsNone(self.process(should_stop_check=lambda: cancelled))
        self.assertEqual(self.segment.call_count, 2)
        self.construct.assert_not_called()

    def test_failed_cpu_retry_keeps_both_reasons_and_stops_later_pages(self):
        self.segment.side_effect = [RuntimeError("CUDA out of memory"), OSError("CPU detector failed")]
        with self.assertRaisesRegex(RuntimeError, "page 1/2.*CPU retry failed.*CUDA out of memory.*CPU detector failed") as caught:
            self.process()
        self.assertIsInstance(caught.exception.__cause__.__cause__, OSError)
        self.assertEqual(self.segment.call_count, 2)
        self.construct.assert_not_called()

    def test_already_poisoned_process_is_cpu_only_without_another_retry(self):
        resources.report_cuda_fault("CUDA error: illegal memory access")
        result = self.process()
        self.assertTrue(all(call.kwargs["force_cpu"] for call in self.segment.call_args_list))
        self.assertTrue(all(call.kwargs["device_map"] == "cpu" for call in self.construct.call_args_list))
        self.assertNotIn("recovery_events", result[0]["ocr_diagnostics"])
        self.segment.reset_mock()
        self.segment.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            self.process()
        self.assertEqual(self.segment.call_count, 1)

    def test_oom_cpu_preference_is_job_local(self):
        self.segment.side_effect = [RuntimeError("CUDA out of memory"), self.lines, self.lines]
        self.process()
        self.segment.reset_mock()
        self.segment.side_effect = self.segment_page
        self.process()
        self.assertTrue(all(not call.kwargs["force_cpu"] for call in self.segment.call_args_list))
        self.assertIsNone(resources.cuda_fault_reason())

    def test_force_cpu_loader_bypasses_queries_and_routes_scoped_reason(self):
        callbacks = []
        with patch.object(self.trocr, "select_model_device", new=resources.select_model_device), \
             patch.object(resources.torch.cuda, "is_available") as query, \
             resources.cpu_fallback_notifications(lambda *args: callbacks.append(args)):
            self.trocr._run_trocr_on_lines(self.lines, force_cpu=True)
        query.assert_not_called()
        self.assertEqual(callbacks, [("trocr", "Forced CPU mode for retry")])
        self.assertEqual(self.construct.call_args.kwargs["device_map"], "cpu")
        self.assertEqual(self.construct.call_args.kwargs["dtype"], self.trocr.float32)
        self.cache.assert_not_called()

    def test_all_public_modes_and_worker_persist_recovery_diagnostics(self):
        from PySide6.QtWidgets import QApplication
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory, "HF_HUB_OFFLINE": "1"}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        from app.models.job_result import load_job
        for input_type, preprocessing in (("single_image", "preprocess_single_image"), ("folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
            self.segment.side_effect = [RuntimeError("CUDA out of memory"), self.lines, self.lines]
            worker = jobs.JobWorker("retry", input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", "retry"), job_type="handwritten", use_churro3b=False)
            failures, completed = [], []
            worker.failed.connect(lambda *args: failures.append(args))
            worker.completed.connect(lambda *args: completed.append(args))
            with patch.object(self.trocr, preprocessing, return_value=[self.path, self.path]), \
                 patch.object(self.trocr, "add_page_identifiers", return_value=self.pages):
                worker.run()
            self.assertEqual(failures, [])
            self.assertEqual(completed, [("retry",)])
            result = load_job(os.path.join(self.directory, "jobs", "retry.json"))["pages"]
            self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2"])
            self.assertEqual(result[0]["ocr_diagnostics"]["recovery_events"][0]["device"], "cpu")
            self.assertEqual(result[0]["original_annotated"][0]["text"], "raw text")

    def test_actual_yolo_both_detector_faults_reload_full_cpu_pipeline(self):
        from test_yolo_cpu_retry import detection
        yolo = importlib.import_module("app.modules.yolo_segmentation")
        for failing_detector in ("regions", "lines"):
            loaded = []
            class Detector:
                device = "cpu"
                def __init__(self, path):
                    self.name = "regions" if "regions" in path else "lines"
                def float(self):
                    return self
                def to(self, device):
                    self.device = device
                    loaded.append((self.name, device))
                    return self
                def __call__(self, *args, **kwargs):
                    if self.device == "cuda" and self.name == failing_detector:
                        raise RuntimeError("CUDA out of memory")
                    return detection((0, 0, 12, 8) if self.name == "regions" else (1, 2, 10, 7))
            with patch.object(self.trocr, "segment_lines_from_path_yolo", new=yolo.segment_lines_from_path_yolo), \
                 patch.object(yolo, "YOLO", new=Detector), patch.object(yolo, "exists", return_value=True), \
                 patch.object(resources.torch.cuda, "is_available", return_value=True), \
                 patch.object(resources.torch.cuda, "get_device_capability", return_value=(8, 6)), \
                 patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_86"]), \
                 patch.object(resources.torch.cuda, "mem_get_info", return_value=(10 * 1024**3, 20 * 1024**3)), \
                 patch.object(resources.torch.cuda, "empty_cache"):
                result = self.process()
            self.assertEqual(loaded, [("regions", "cuda"), ("lines", "cuda"),
                                      ("regions", "cpu"), ("lines", "cpu"),
                                      ("regions", "cpu"), ("lines", "cpu")])
            self.assertEqual(result[0]["line_map"], [0])
            self.assertEqual(result[0]["ocr_diagnostics"]["recovery_events"][0]["kind"], "cpu_retry")

    def test_cpu_retry_lock_wait_is_cancellable_without_loading(self):
        locked_checks = 0
        def stop():
            nonlocal locked_checks
            if self.trocr._model_load_lock.locked():
                locked_checks += 1
            return locked_checks >= 3
        def segment(**kwargs):
            if not kwargs["force_cpu"]:
                raise RuntimeError("CUDA out of memory")
            self.trocr._model_load_lock.acquire()
            return self.lines
        self.segment.side_effect = segment
        try:
            with patch.object(model_lock, "_MODEL_LOAD_LOCK_POLL_INTERVAL", 0.001):
                self.assertIsNone(self.process(should_stop_check=stop))
            self.assertGreaterEqual(locked_checks, 3)
            self.construct.assert_not_called()
            self.assertIsNone(log_context._page_id_var.get())
        finally:
            if self.trocr._model_load_lock.locked():
                self.trocr._model_load_lock.release()

    def test_cpu_retry_full_image_fallback_preserves_debug_images(self):
        self.segment.side_effect = [RuntimeError("CUDA out of memory"), [], []]
        with patch.object(self.trocr, "_run_trocr_on_line", new=self.original_line_runner), \
             patch.object(self.trocr, "_run_trocr_on_image", new=lambda *args: "CPU recovered"):
            result = self.process(save_line_images=True, output_dir=self.directory)
        self.assertEqual(result[0]["original_annotated"][0]["bbox"], [0, 0, 12, 8])
        self.assertEqual(result[0]["lines"], ["CPU recovered"])
        self.assertEqual(result[0]["line_map"], [0])
        with Image.open(os.path.join(self.directory, "trocr_line_inputs", "line_0000.jpg")) as image:
            self.assertEqual(image.size, (12, 8))

    def test_context_fault_skips_cache_and_propagates(self):
        self.device = "cuda"
        def fail(*args):
            raise RuntimeError("CUDA error: device-side assert triggered")
        with patch.object(self.trocr, "_run_trocr_on_line", new=fail):
            with self.assertRaisesRegex(RuntimeError, "device-side assert"):
                self.process()
        # Exception tracebacks temporarily own inference arguments; collect the
        # deliberately cyclic fake model only after the traceback is released.
        gc.collect()
        self.assert_released()
        self.cache.assert_not_called()
        self.available.assert_not_called()
        self.assertIsNotNone(resources.cuda_fault_reason())


if __name__ == "__main__":
    unittest.main()
