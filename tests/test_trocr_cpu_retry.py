"""TrOCR page lifetime contracts; no model weights or committed image fixtures."""

import importlib
import gc
import os
import sys
import unittest
import weakref
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
        self.enterContext(patch.object(self.trocr, "select_model_device", side_effect=lambda *a: (self.device, None)))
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
            self.assertEqual(self.trocr.run_trocr_image_folder("input", self.directory), [])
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
            result = self.process()
        self.assertEqual([page["error"] for page in result], ["postprocess failed"] * 2)
        self.assert_released()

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
