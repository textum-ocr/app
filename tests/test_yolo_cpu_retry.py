"""YOLO ONNX detector contracts and pre/postprocessing unit tests."""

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


def detection(box, label="text", polygon=None, mask=None):
    from app.modules.yolo_segmentation import OnnxDetectionResult

    polygons = None if polygon is None else [np.asarray(polygon, dtype=np.float32)]
    masks = None
    if mask is not None:
        masks = [np.asarray(mask, dtype=np.uint8)]
    elif polygon is not None:
        masks = [np.ones((4, 4), dtype=np.uint8)]
    return OnnxDetectionResult(
        boxes=np.asarray([box], dtype=np.float32),
        confidences=np.asarray([0.9], dtype=np.float32),
        class_ids=np.asarray([1], dtype=np.int64),
        names={1: label},
        polygons=polygons,
        masks=masks,
    )


def empty_detection(label="text"):
    from app.modules.yolo_segmentation import OnnxDetectionResult

    return OnnxDetectionResult(
        boxes=np.zeros((0, 4), dtype=np.float32),
        confidences=np.zeros((0,), dtype=np.float32),
        class_ids=np.zeros((0,), dtype=np.int64),
        names={1: label},
        polygons=None,
        masks=None,
    )


class YOLOCPUControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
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
        self.construct = self.enterContext(patch.object(self.yolo, "YoloOnnxDetector", side_effect=self.make_model))

    def make_model(self, path):
        model = Mock(device="cpu", names={1: "text"})
        model.return_value = detection((2, 3, 20, 15)) if "regions" in path else detection((2, 2, 12, 6), "line")
        self.models.append(model)
        return model

    def segment(self, **kwargs):
        return self.yolo.segment_lines_from_path_yolo(self.path, apply_stroke_enhancement=False, **kwargs)

    def test_both_loaders_run_on_cpu_without_cuda_queries_or_fallback_notices(self):
        callback = Mock()
        for filename in ("yolov9-regions.onnx", "yolov9-lines.onnx"):
            model, device = self.yolo._load_yolo_model(filename, force_cpu=True, fallback_callback=callback)
            self.assertEqual(device, "cpu")
            self.assertEqual(model.device, "cpu")
        self.available.assert_not_called()
        self.memory.assert_not_called()
        self.cache.assert_not_called()
        callback.assert_not_called()

    def test_rgb_passed_directly_to_onnx_detector_and_crops_stay_rgb(self):
        result = self.segment()
        region_input = self.models[0].call_args.args[0]
        line_input = self.models[1].call_args.args[0]
        np.testing.assert_array_equal(region_input, self.rgb)
        np.testing.assert_array_equal(line_input, self.rgb[3:15, 2:20])
        self.assertTrue(region_input.flags.c_contiguous)
        self.assertTrue(line_input.flags.c_contiguous)
        # Region-relative bbox becomes absolute, then existing 5px padding is applied.
        self.assertEqual(result[0]["bbox"], (0, 0, 19, 14))
        np.testing.assert_array_equal(result[0]["line_image"], self.rgb[:14, :19])
        self.assertEqual(result[0]["label"], "line")
        self.available.assert_not_called()
        self.cache.assert_not_called()

    def test_class_names_use_result_then_model_with_numeric_fallback(self):
        model = self.make_model("regions")
        for names, expected in (
            ({1: "result-text"}, "result-text"),
            (["zero", "text"], "text"),
            (("zero", "text"), "text"),
            ({}, "model-text"),
        ):
            result = detection((2, 3, 20, 15))
            result.names = names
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
        np.testing.assert_array_equal(self.models[0].call_args.args[0], enhanced)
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
                model.return_value = empty_detection()
            return model

        self.construct.side_effect = construct
        self.assertEqual(len(self.segment(force_cpu=True)), 1)
        self.assertEqual(self.models[1].call_args.args[0].shape, self.rgb.shape)

    def test_detector_errors_stay_nonfatal_by_default_and_raise_when_requested(self):
        region = {"x1": 2, "y1": 3, "x2": 20, "y2": 15}
        model = Mock(device="cpu", side_effect=ValueError("ordinary segmentation failure"))
        self.assertEqual(self.yolo._detect_regions(self.rgb, model, 0.5), [])
        self.assertEqual(self.yolo._detect_lines_in_region(self.rgb, region, model, 0.5), [])
        with self.assertRaisesRegex(ValueError, "ordinary segmentation failure"):
            self.yolo._detect_regions(self.rgb, model, 0.5, raise_on_error=True)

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

    def test_missing_resource_is_non_cuda_and_does_not_query_or_construct(self):
        with patch.object(self.yolo, "exists", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "model file not found"):
                self.yolo._load_yolo_model("missing.onnx", force_cpu=True)
        self.available.assert_not_called()
        self.construct.assert_not_called()

    def test_public_failure_keeps_existing_empty_list_contract(self):
        with patch.object(self.yolo, "_segment_text_with_yolo", side_effect=ValueError("invalid image")):
            self.assertEqual(self.segment(force_cpu=True), [])
        self.cache.assert_not_called()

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
                        with patch.object(self.yolo, function, side_effect=RuntimeError("inference failed")):
                            self.assertEqual(self.segment(force_cpu=True), [])
                    self.assertIsNone(source.fp)
                    close_converted.assert_called_once()

    def test_grayscale_input_is_converted_to_three_channels(self):
        Image.new("L", (30, 20), 80).save(self.path)
        self.segment(force_cpu=True)
        array = self.models[0].call_args.args[0]
        self.assertEqual(array.shape, (20, 30, 3))
        self.assertTrue(np.all(array == 80))


class YoloOnnxHelpersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yolo = importlib.import_module("app.modules.yolo_segmentation")

    def test_parse_onnx_metadata_valid_and_fallback_defaults(self):
        names, stride, imgsz = self.yolo._parse_onnx_metadata({
            "names": "{0: 'textregion'}",
            "stride": "32",
            "imgsz": "[640, 640]",
        })
        self.assertEqual(names, {0: "textregion"})
        self.assertEqual(stride, 32)
        self.assertEqual(imgsz, (640, 640))

        names2, stride2, imgsz2 = self.yolo._parse_onnx_metadata({
            "names": "['textline']",
            "stride": "16",
            "imgsz": "320",
        })
        self.assertEqual(names2, ["textline"])
        self.assertEqual(stride2, 16)
        self.assertEqual(imgsz2, (320, 320))

        names3, stride3, imgsz3 = self.yolo._parse_onnx_metadata({
            "names": "not-valid-python(",
            "stride": "-4",
            "imgsz": "[0, -1]",
        })
        self.assertEqual(names3, {})
        self.assertEqual(stride3, 32)
        self.assertEqual(imgsz3, (640, 640))

    def test_letterbox_dynamic_and_fixed_geometry_and_empty_error(self):
        image = np.full((1000, 500, 3), 42, dtype=np.uint8)

        padded_dyn, ratio_dyn, pad_dyn = self.yolo._letterbox(image, new_shape=(640, 640), stride=32, auto=True)
        self.assertAlmostEqual(ratio_dyn, 0.64)
        self.assertEqual(padded_dyn.shape, (640, 320, 3))
        self.assertEqual(pad_dyn, (0, 0))

        padded_fix, ratio_fix, pad_fix = self.yolo._letterbox(image, new_shape=(640, 640), stride=32, auto=False)
        self.assertAlmostEqual(ratio_fix, 0.64)
        self.assertEqual(padded_fix.shape, (640, 640, 3))
        self.assertEqual(pad_fix, (160, 0))
        self.assertTrue(np.all(padded_fix[:, :160] == 114))
        self.assertTrue(np.all(padded_fix[:, 160:480] == 42))

        with self.assertRaises(ValueError):
            self.yolo._letterbox(np.zeros((0, 10, 3), dtype=np.uint8))

    def test_nms_boxes_suppresses_overlaps_respects_max_det_and_handles_empty(self):
        empty = self.yolo._nms_boxes(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
        self.assertEqual(empty.tolist(), [])

        boxes = np.array([
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 11.0, 49.0, 49.0],
            [100.0, 100.0, 140.0, 140.0],
            [200.0, 200.0, 240.0, 240.0],
        ], dtype=np.float32)
        scores = np.array([0.6, 0.9, 0.8, 0.7], dtype=np.float32)
        keep = self.yolo._nms_boxes(boxes, scores, iou_threshold=0.7, max_det=10)
        self.assertEqual(keep.tolist(), [1, 2, 3])

        capped = self.yolo._nms_boxes(boxes, scores, iou_threshold=0.7, max_det=2)
        self.assertEqual(capped.tolist(), [1, 2])

    def test_scale_boxes_and_coords_invert_letterbox_and_clip(self):
        orig_shape = (1000, 500)
        input_shape = (640, 640)
        boxes_in = np.array([[160.0, 0.0, 480.0, 640.0], [100.0, -10.0, 700.0, 700.0]], dtype=np.float32)
        scaled_boxes = self.yolo._scale_boxes(input_shape, boxes_in, orig_shape)
        np.testing.assert_allclose(scaled_boxes[0], [0.0, 0.0, 500.0, 1000.0], atol=1e-4)
        np.testing.assert_allclose(scaled_boxes[1], [0.0, 0.0, 500.0, 1000.0], atol=1e-4)

        coords_in = np.array([[320.0, 320.0], [160.0, 0.0]], dtype=np.float32)
        scaled_coords = self.yolo._scale_coords(input_shape, coords_in, orig_shape)
        np.testing.assert_allclose(scaled_coords, [[250.0, 500.0], [0.0, 0.0]], atol=1e-4)

        self.assertEqual(self.yolo._scale_boxes(input_shape, np.zeros((0, 4)), orig_shape).shape, (0, 4))
        self.assertEqual(self.yolo._scale_coords(input_shape, np.zeros((0, 2)), orig_shape).shape, (0, 2))

    def test_merge_multi_segment_connects_disjoint_contours(self):
        single = [np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]], dtype=np.float32)]
        np.testing.assert_array_equal(self.yolo._merge_multi_segment(single), single[0])

        left = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]], dtype=np.float32)
        right = np.array([[20.0, 0.0], [30.0, 0.0], [30.0, 5.0], [20.0, 5.0]], dtype=np.float32)
        merged = self.yolo._merge_multi_segment([left, right])
        self.assertEqual(merged.shape, (10, 2))
        self.assertEqual(float(merged[:, 0].min()), 0.0)
        self.assertEqual(float(merged[:, 0].max()), 30.0)

    def test_decode_onnx_outputs_segmentation_detection_and_validation(self):
        # Segmentation output with 1 class and 2 prototype channels on a 64x64 input.
        # Anchor 0: high-confidence box centered at (32, 32) size 32x32 with positive proto 0.
        # Anchor 1: overlapping lower-confidence duplicate (should be suppressed by NMS).
        # Anchor 2: below confidence threshold.
        pred = np.zeros((1, 4 + 1 + 2, 3), dtype=np.float32)
        pred[0, :, 0] = [32.0, 32.0, 32.0, 32.0, 0.92, 1.0, 0.0]
        pred[0, :, 1] = [32.0, 32.0, 31.0, 31.0, 0.65, 1.0, 0.0]
        pred[0, :, 2] = [10.0, 10.0, 8.0, 8.0, 0.10, 1.0, 0.0]

        protos = np.zeros((1, 2, 16, 16), dtype=np.float32)
        protos[0, 0, :, :] = 2.0

        result = self.yolo._decode_onnx_outputs(
            outputs=[pred, protos],
            orig_shape=(128, 128),
            input_shape=(64, 64),
            names={0: "textline"},
            conf_threshold=0.5,
        )
        self.assertEqual(len(result.boxes), 1)
        np.testing.assert_allclose(result.boxes[0], [32.0, 32.0, 96.0, 96.0], atol=1e-3)
        self.assertAlmostEqual(float(result.confidences[0]), 0.92, places=5)
        self.assertEqual(int(result.class_ids[0]), 0)
        self.assertIsNotNone(result.masks)
        self.assertEqual(result.masks[0].shape, (64, 64))
        self.assertGreater(int(result.masks[0].sum()), 0)
        self.assertIsNotNone(result.polygons)
        self.assertGreaterEqual(len(result.polygons[0]), 4)
        self.assertGreaterEqual(float(result.polygons[0][:, 0].min()), 20.0)
        self.assertLessEqual(float(result.polygons[0][:, 0].max()), 108.0)

        # Detection-only output (no prototype tensor) with two classes keeps both overlapping boxes.
        det_pred = np.zeros((1, 4 + 2, 2), dtype=np.float32)
        det_pred[0, :, 0] = [32.0, 32.0, 20.0, 20.0, 0.9, 0.1]
        det_pred[0, :, 1] = [32.0, 32.0, 20.0, 20.0, 0.1, 0.85]
        det_result = self.yolo._decode_onnx_outputs(
            outputs=[det_pred],
            orig_shape=(64, 64),
            input_shape=(64, 64),
            names={0: "a", 1: "b"},
            conf_threshold=0.5,
        )
        self.assertEqual(len(det_result.boxes), 2)
        self.assertEqual(set(det_result.class_ids.tolist()), {0, 1})
        self.assertIsNone(det_result.masks)
        self.assertIsNone(det_result.polygons)

        # Empty outputs and malformed tensors.
        empty = self.yolo._decode_onnx_outputs([], (64, 64), (64, 64), {}, 0.5)
        self.assertEqual(len(empty.boxes), 0)
        with self.assertRaises(ValueError):
            self.yolo._decode_onnx_outputs([np.zeros((2, 2), dtype=np.float32)], (64, 64), (64, 64), {}, 0.5)

    def test_detector_normalizes_rgb_float32_and_selects_dynamic_vs_fixed_shape(self):
        rgb = np.full((32, 64, 3), (255, 128, 0), dtype=np.uint8)
        for shape, expected_dynamic, expected_blob_hw in (
            (["batch", 3, "height", "width"], True, (32, 64)),
            ([1, 3, 64, 64], False, (64, 64)),
        ):
            with self.subTest(shape=shape):
                fake_session = Mock()
                fake_session.get_inputs.return_value = [SimpleNamespace(name="images", shape=shape)]
                fake_session.get_modelmeta.return_value = SimpleNamespace(
                    custom_metadata_map={"names": "{0: 'textregion'}", "stride": "32", "imgsz": "[64, 64]"}
                )
                fake_session.run.return_value = [np.zeros((1, 5, 1), dtype=np.float32)]
                with patch.object(self.yolo.ort, "InferenceSession", return_value=fake_session):
                    detector = self.yolo.YoloOnnxDetector("model.onnx")
                    self.assertEqual(detector.dynamic_hw, expected_dynamic)
                    detector(rgb, conf=0.5)
                blob = fake_session.run.call_args.args[1]["images"]
                self.assertEqual(blob.dtype, np.float32)
                self.assertEqual(blob.shape, (1, 3, *expected_blob_hw))
                # Verify RGB channel ordering and [0, 1] normalization on the unpadded center pixel.
                cy, cx = expected_blob_hw[0] // 2, expected_blob_hw[1] // 2
                np.testing.assert_allclose(blob[0, :, cy, cx], [1.0, 128.0 / 255.0, 0.0], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
