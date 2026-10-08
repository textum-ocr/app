"""YOLO retry controls and detector contracts, using generated images and CPU tensors."""

import importlib
import os
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils import gpu_resource_manager as resources


def detection(box, label="text", polygon=None):
    masks = None if polygon is None else SimpleNamespace(
        xy=[np.asarray(polygon)], data=torch.ones((1, 4, 4)))
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor([box], dtype=torch.float32),
               conf=torch.tensor([0.9]), cls=torch.tensor([1])), names={1: label}, masks=masks)]


class YOLOCPUControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = TemporaryDirectory(prefix="textum-yolo-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": config.name, "YOLO_OFFLINE": "true", "HF_HUB_OFFLINE": "1"}):
            cls.yolo = importlib.import_module("app.modules.yolo_segmentation")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-yolo-tests-"))
        self.path = os.path.join(self.directory, "generated.png")
        self.rgb = np.full((20, 30, 3), (210, 80, 20), dtype=np.uint8)
        Image.fromarray(self.rgb).save(self.path)
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.available = self.enterContext(patch.object(torch.cuda, "is_available", return_value=True))
        self.enterContext(patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)))
        self.enterContext(patch.object(torch.cuda, "get_arch_list", return_value=["sm_86"]))
        self.memory = self.enterContext(patch.object(torch.cuda, "mem_get_info", return_value=(10 * 1024**3, 20 * 1024**3)))
        self.cache = self.enterContext(patch.object(torch.cuda, "empty_cache"))
        self.enterContext(patch.object(self.yolo, "exists", return_value=True))
        self.models = []
        self.construct = self.enterContext(patch.object(self.yolo, "YOLO", side_effect=self.make_model))

    def make_model(self, path):
        model = Mock(device="cpu", names={1: "text"})
        model.to.side_effect = lambda device: setattr(model, "device", device) or model
        model.return_value = detection((2, 3, 20, 15)) if "regions" in path else detection((2, 2, 12, 6), "line")
        self.models.append(model)
        return model

    def segment(self, **kwargs):
        return self.yolo.segment_lines_from_path_yolo(self.path, apply_stroke_enhancement=False, **kwargs)

    def test_both_loaders_force_cpu_full_precision_and_bypass_preflight(self):
        callback = Mock()
        for filename in ("yolov9-regions.pt", "yolov9-lines.pt"):
            model, device = self.yolo._load_yolo_model(filename, force_cpu=True, fallback_callback=callback)
            self.assertEqual(device, "cpu")
            model.float.assert_called_once()
            model.to.assert_called_once_with("cpu")
        self.available.assert_not_called()
        self.memory.assert_not_called()
        self.assertEqual(callback.call_count, 2)
        self.assertTrue(all(call.args == ("yolo", "Forced CPU mode for retry") for call in callback.call_args_list))

    def test_cuda_loads_also_use_float32_and_explicit_prediction_precision(self):
        result = self.segment()
        self.assertEqual(len(result), 1)
        for model in self.models:
            model.float.assert_called_once()
            model.to.assert_called_once_with("cuda")
            self.assertEqual(model.call_args.kwargs["device"], "cuda")
            self.assertIs(model.call_args.kwargs["half"], False)
        self.cache.assert_called_once()

    def test_rgb_to_bgr_only_at_detector_boundary_crops_stay_rgb(self):
        result = self.segment(force_cpu=True)
        region_input = self.models[0].call_args.args[0]
        line_input = self.models[1].call_args.args[0]
        np.testing.assert_array_equal(region_input, self.rgb[..., ::-1])
        np.testing.assert_array_equal(line_input, self.rgb[3:15, 2:20, ::-1])
        self.assertTrue(region_input.flags.c_contiguous)
        self.assertTrue(line_input.flags.c_contiguous)
        # Region-relative bbox becomes absolute, then existing 5px padding is applied.
        self.assertEqual(result[0]["bbox"], (0, 0, 19, 14))
        np.testing.assert_array_equal(result[0]["line_image"], self.rgb[:14, :19])
        self.assertEqual(result[0]["label"], "line")
        self.available.assert_not_called()
        self.cache.assert_not_called()

    def test_actual_ultralytics_preprocessing_receives_original_rgb_and_float32(self):
        from ultralytics.engine.predictor import BasePredictor
        predictor = object.__new__(BasePredictor)
        predictor.device = torch.device("cpu")
        predictor.model = SimpleNamespace(fp16=False)
        predictor.pre_transform = lambda images: images
        self.segment(force_cpu=True)
        bgr = self.models[0].call_args.args[0]
        tensor = predictor.preprocess([bgr])
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tensor.device.type, "cpu")
        expected = torch.from_numpy(self.rgb).permute(2, 0, 1).float() / 255
        torch.testing.assert_close(tensor[0], expected)

    def test_class_names_use_result_then_model_with_numeric_fallback(self):
        model = self.make_model("regions")
        for names, expected in (({1: "result-text"}, "result-text"), (["zero", "text"], "text"),
                                (("zero", "text"), "text"), ({}, "model-text")):
            result = detection((2, 3, 20, 15))
            result[0].names = names
            model.names = {1: "model-text"}
            model.return_value = result
            self.assertEqual(self.yolo._detect_regions(self.rgb, model)[0]["label"], expected)
        self.assertEqual(self.yolo._get_result_label({}, 9, "line"), "line_9")
        self.assertEqual(self.yolo._get_result_label({}, "invalid", "line"), "line_unknown")
        self.assertEqual(self.yolo._get_result_label([], -1, "region"), "region_-1")

    def test_line_polygon_offset_and_masks_are_preserved(self):
        model = self.make_model("lines")
        model.return_value = detection((2, 2, 12, 6), "handwriting", [(2, 2), (12, 2), (12, 6), (2, 6)])
        region = {"x1": 2, "y1": 3, "x2": 20, "y2": 15, "region_id": 7}
        line = self.yolo._detect_lines_in_region(self.rgb, region, model, 0.15)[0]
        self.assertEqual(line["bbox"], (4, 5, 14, 9))
        self.assertEqual(line["polygon"], [[4, 5], [14, 5], [14, 9], [4, 9]])
        self.assertEqual(line["region_id"], 7)
        self.assertEqual(line["line_number"], 1)
        np.testing.assert_array_equal(line["mask"], np.ones((4, 4), dtype=np.uint8))

    def test_enhanced_detector_input_does_not_replace_original_crops(self):
        enhanced = np.full_like(self.rgb, (30, 100, 200))
        with patch.object(self.yolo, "enhance_weak_strokes_for_yolo", return_value=enhanced):
            result = self.yolo.segment_lines_from_path_yolo(self.path, force_cpu=True, include_enhanced_crops=True)
        np.testing.assert_array_equal(self.models[0].call_args.args[0], enhanced[..., ::-1])
        np.testing.assert_array_equal(result[0]["line_image"], self.rgb[:14, :19])
        np.testing.assert_array_equal(result[0]["enhanced_line_image"], enhanced[:14, :19])

    def test_empty_region_does_not_invoke_line_detector(self):
        model = self.make_model("lines")
        result = self.yolo._detect_lines_in_region(self.rgb, {"x1": 5, "y1": 4, "x2": 5, "y2": 10}, model, 0.5)
        self.assertEqual(result, [])
        model.assert_not_called()

    def test_no_regions_preserves_full_image_fallback(self):
        original_make = self.make_model
        def construct(path):
            model = original_make(path)
            if "regions" in path:
                model.return_value = []
            return model
        self.construct.side_effect = construct
        self.assertEqual(len(self.segment(force_cpu=True)), 1)
        self.assertEqual(self.models[1].call_args.args[0].shape, self.rgb.shape)

    def test_cuda_errors_propagate_from_both_detectors_and_generic_errors_stay_nonfatal(self):
        region = {"x1": 2, "y1": 3, "x2": 20, "y2": 15}
        for function, args in ((self.yolo._detect_regions, ()), (self.yolo._detect_lines_in_region, (region,))):
            for message in ("CUDA out of memory", "CUDA error: no kernel image is available", "CUBLAS_STATUS_ALLOC_FAILED"):
                model = Mock(device="cuda", side_effect=RuntimeError(message))
                with self.subTest(function=function.__name__, message=message), self.assertRaisesRegex(RuntimeError, message):
                    function(self.rgb, *args, model, 0.5)
                self.assertIsNone(resources.cuda_fault_reason())
            model = Mock(device="cpu", side_effect=ValueError("ordinary segmentation failure"))
            self.assertEqual(function(self.rgb, *args, model, 0.5), [])

    def test_native_oom_and_wrapped_errors_classify_without_poisoning(self):
        oom = torch.OutOfMemoryError("not enough memory")
        wrapped = RuntimeError("segmentation failed")
        wrapped.__cause__ = oom
        for error in (oom, wrapped):
            self.assertTrue(resources.is_cuda_error(error))
            self.assertFalse(resources.report_cuda_fault(error))
        loop = RuntimeError("ordinary failure")
        loop.__context__ = loop
        self.assertFalse(resources.is_cuda_error(loop))

    def test_public_cuda_failure_then_explicit_cpu_retry_succeeds_without_reusing_models(self):
        first = True
        original_make = self.make_model
        def construct(path):
            nonlocal first
            model = original_make(path)
            if first:
                model.side_effect = RuntimeError("CUDA out of memory")
                first = False
            return model
        self.construct.side_effect = construct
        with self.assertRaisesRegex(RuntimeError, "CUDA segmentation failure") as failed:
            self.segment()
        self.assertIn("out of memory", str(failed.exception.__cause__))
        self.assertIsNone(resources.cuda_fault_reason())
        self.available.reset_mock()
        self.memory.reset_mock()
        result = self.segment(force_cpu=True)
        self.assertEqual(len(result), 1)
        self.assertEqual([model.device for model in self.models], ["cuda", "cuda", "cpu", "cpu"])
        self.available.assert_not_called()
        self.memory.assert_not_called()

    def test_poison_fault_then_cpu_retry_skips_queries_and_gpu_cleanup(self):
        original_make = self.make_model
        first = True
        def construct(path):
            nonlocal first
            model = original_make(path)
            if first:
                model.side_effect = RuntimeError("CUDA error: device-side assert triggered")
                first = False
            return model
        self.construct.side_effect = construct
        with self.assertRaisesRegex(RuntimeError, "device-side"):
            self.segment()
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.cache.assert_not_called()
        self.available.reset_mock()
        self.memory.reset_mock()
        self.assertEqual(len(self.segment(force_cpu=True)), 1)
        self.available.assert_not_called()
        self.memory.assert_not_called()
        self.cache.assert_not_called()

    def test_failed_cpu_retry_propagates_cuda_error_without_internal_retry_loop(self):
        original_make = self.make_model
        def construct(path):
            model = original_make(path)
            model.side_effect = RuntimeError("CUDA out of memory")
            return model
        self.construct.side_effect = construct
        with self.assertRaisesRegex(RuntimeError, "CUDA segmentation failure"):
            self.segment(force_cpu=True)
        self.assertEqual(self.construct.call_count, 2)
        self.assertIsNone(resources.cuda_fault_reason())

    def test_line_detector_cuda_failure_then_explicit_cpu_retry_keeps_geometry(self):
        original_make = self.make_model
        failed = False
        def construct(path):
            nonlocal failed
            model = original_make(path)
            if "lines" in path and not failed:
                model.side_effect = RuntimeError("CUDA out of memory")
                failed = True
            return model
        self.construct.side_effect = construct
        with self.assertRaisesRegex(RuntimeError, "CUDA segmentation failure"):
            self.segment()
        callback = Mock()
        result = self.segment(force_cpu=True, fallback_callback=callback)
        self.assertEqual(result[0]["bbox"], (0, 0, 19, 14))
        np.testing.assert_array_equal(result[0]["line_image"], self.rgb[:14, :19])
        self.assertEqual([model.device for model in self.models], ["cuda", "cuda", "cpu", "cpu"])
        for model in self.models:
            model.to.assert_called_once()  # Reload, never move failed GPU models to CPU.
        self.assertEqual(callback.call_count, 2)
        self.assertIsNone(resources.cuda_fault_reason())

    def test_partial_model_load_context_fault_skips_poisoned_cleanup_and_allows_cpu_reload(self):
        original_make = self.make_model
        failed = False
        def construct(path):
            nonlocal failed
            model = original_make(path)
            if "lines" in path and not failed:
                model.to.side_effect = RuntimeError("CUDA error: illegal memory access")
                failed = True
            return model
        self.construct.side_effect = construct
        with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
            self.segment()
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.cache.assert_not_called()
        self.available.reset_mock()
        self.memory.reset_mock()
        self.assertEqual(len(self.segment(force_cpu=True)), 1)
        self.available.assert_not_called()
        self.memory.assert_not_called()
        self.cache.assert_not_called()

    def test_missing_resource_is_non_cuda_and_does_not_query_or_construct(self):
        with patch.object(self.yolo, "exists", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "model file not found"):
                self.yolo._load_yolo_model("missing.pt", force_cpu=True)
        self.available.assert_not_called()
        self.construct.assert_not_called()

    def test_cleanup_failure_never_replaces_original_segmentation_error(self):
        original_make = self.make_model
        def construct(path):
            model = original_make(path)
            model.side_effect = RuntimeError("CUDA out of memory")
            return model
        self.construct.side_effect = construct
        self.cache.side_effect = RuntimeError("CUDA error: device-side assert triggered")
        with self.assertRaisesRegex(RuntimeError, "CUDA segmentation failure: CUDA out of memory"):
            self.segment()
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.cache.assert_called_once()

    def test_non_cuda_public_failure_keeps_existing_empty_list_contract(self):
        with patch.object(self.yolo, "_segment_text_with_yolo", side_effect=ValueError("invalid image")):
            self.assertEqual(self.segment(force_cpu=True), [])
        self.cache.assert_not_called()

    def test_scoped_and_explicit_callbacks_keep_the_correct_owner(self):
        scoped, explicit = Mock(), Mock()
        with resources.cpu_fallback_notifications(scoped):
            self.segment(force_cpu=True, fallback_callback=explicit)
        self.assertEqual(explicit.call_count, 2)
        scoped.assert_not_called()
        with resources.cpu_fallback_notifications(scoped):
            self.segment(force_cpu=True)
        self.assertEqual(scoped.call_count, 2)

    def test_images_close_on_success_and_both_detector_failure_paths(self):
        original_open = self.yolo.PIL_Image.open
        for stage in ("success", "region", "line"):
            with self.subTest(stage=stage):
                source = original_open(self.path)
                converted = source.convert("RGB")
                source.convert = Mock(return_value=converted)
                with patch.object(self.yolo.PIL_Image, "open", return_value=source), \
                     patch.object(converted, "close", wraps=converted.close) as close_converted:
                    if stage == "success":
                        self.segment(force_cpu=True)
                    else:
                        function = "_detect_regions" if stage == "region" else "_detect_lines_in_region"
                        with patch.object(self.yolo, function, side_effect=RuntimeError("CUDA out of memory")):
                            with self.assertRaisesRegex(RuntimeError, "CUDA segmentation failure"):
                                self.segment(force_cpu=True)
                    self.assertIsNone(source.fp)  # Image context manager closed the file handle.
                    close_converted.assert_called_once()

    def test_grayscale_input_is_converted_to_three_channels(self):
        Image.new("L", (30, 20), 80).save(self.path)
        self.segment(force_cpu=True)
        array = self.models[0].call_args.args[0]
        self.assertEqual(array.shape, (20, 30, 3))
        self.assertTrue(np.all(array == 80))


if __name__ == "__main__":
    unittest.main()
