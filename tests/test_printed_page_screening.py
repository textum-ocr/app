"""Printed screening contracts with temporary images and offline CPU detectors."""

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

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.utils import gpu_resource_manager as resources
from app.models.job_result import normalize_ocr_diagnostics, load_job


def detection(boxes):
    return [SimpleNamespace(boxes=SimpleNamespace(xyxy=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        conf=torch.full((len(boxes),), 0.9), cls=torch.ones(len(boxes))), names={1: "text"}, masks=None)]


class PrintedScreeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory(prefix="textum-screening-import-")
        cls.addClassCleanup(directory.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": directory.name, "HF_HUB_OFFLINE": "1"}):
            cls.yolo = importlib.import_module("app.modules.yolo_segmentation")
            cls.preprocessing = importlib.import_module("app.modules.preprocessing")
            cls.kosmos = importlib.import_module("app.modules.kosmos")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-screening-"))
        self.path = os.path.join(self.directory, "generated.png")
        with Image.new("RGB", (480, 480), (12, 34, 56)) as image:
            image.save(self.path)
        self.enterContext(patch.dict(os.environ, {"TEXTUM_PRINTED_TEXT_SCREENING": "1", "TEXTUM_PRINTED_TEXT_PREFLIGHT": "1"}))
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.available = self.enterContext(patch.object(torch.cuda, "is_available"))
        self.memory = self.enterContext(patch.object(torch.cuda, "mem_get_info"))
        self.cache = self.enterContext(patch.object(torch.cuda, "empty_cache"))
        self.enterContext(patch.object(self.yolo, "exists", return_value=True))
        self.model = Mock(device="cpu", names={1: "text"})
        self.model.to.side_effect = lambda device: setattr(self.model, "device", device) or self.model
        self.model.return_value = detection([[1, 2, 25, 26]])
        self.constructor = self.enterContext(patch.object(self.yolo, "YOLO", return_value=self.model))

    def screen(self, **kwargs):
        return self.yolo.detect_text_regions_from_path_yolo(self.path, **kwargs)

    def test_inclusive_source_thresholds_default_cpu_and_no_fallback_notice(self):
        callback = Mock()
        with resources.cpu_fallback_notifications(callback):
            details = self.screen(apply_stroke_enhancement=False)
        self.assertFalse(details["should_skip"])
        self.assertEqual(details["valid_region_count"], 1)
        self.assertEqual(details["max_region_area_ratio"], 0.0025)
        self.assertEqual(details["regions"][0]["label"], "text")
        self.assertEqual(self.model.call_args.kwargs["conf"], 0.5)
        self.assertEqual(self.model.call_args.kwargs["device"], "cpu")
        self.assertIs(self.model.call_args.kwargs["half"], False)
        self.model.float.assert_called_once()
        self.model.to.assert_called_once_with("cpu")
        np.testing.assert_array_equal(self.model.call_args.args[0][0, 0], [56, 34, 12])
        callback.assert_not_called()
        for operation in (self.available, self.memory, self.cache):
            operation.assert_not_called()
        normalize_ocr_diagnostics({"engine": "kosmos-2.5", "status": "processed", "skip_details": details})

    def test_short_side_and_area_are_independent_thresholds(self):
        for box, skip in (([0, 0, 23, 100], True), ([0, 0, 24, 24], False), ([0, 0, 24, 23], True)):
            self.model.return_value = detection([box])
            self.assertEqual(self.screen()["should_skip"], skip)
        self.assertTrue(self.screen(min_region_area_ratio=0.02)["should_skip"])

    def test_no_regions_and_only_small_regions_have_distinct_reasons(self):
        for boxes, reason in (([], "no_regions_detected"), ([[1, 2, 8, 9]], "regions_below_min_area")):
            self.model.return_value = detection(boxes)
            details = self.screen()
            self.assertTrue(details["should_skip"])
            self.assertEqual(details["reason_code"], reason)
            self.assertEqual(details["region_count"], len(boxes))
            self.assertEqual(details["small_region_count"], len(boxes))
            self.assertEqual(details["valid_region_count"], 0)

    def test_multiple_regions_confidence_counts_and_sums(self):
        self.model.return_value = detection([[0, 0, 24, 24], [30, 0, 36, 6], [50, 0, 74, 24]])
        details = self.screen()
        self.assertFalse(details["should_skip"])
        self.assertEqual((details["region_count"], details["valid_region_count"], details["small_region_count"]), (3, 2, 1))
        self.assertAlmostEqual(details["avg_confidence"], 0.9)
        self.assertAlmostEqual(details["total_region_area_ratio"], (576 + 36 + 576) / (480 * 480))

    def test_detector_failure_is_not_misclassified_as_blank(self):
        for error in (ValueError("prediction failed"), RuntimeError("CUDA error: device-side assert triggered")):
            self.model.side_effect = error
            details = self.screen()
            self.assertFalse(details["should_skip"])
            self.assertEqual(details["reason_code"], "screening_failed")
            self.assertIn(str(error), details["message"])
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.cache.assert_not_called()

    def test_missing_weights_unreadable_image_invalid_geometry_allow_ocr(self):
        with patch.object(self.yolo, "exists", return_value=False):
            self.assertEqual(self.screen()["reason_code"], "screening_failed")
        self.assertFalse(self.yolo.detect_text_regions_from_path_yolo(self.path + ".missing")["should_skip"])
        for box in ([0, 0, float("nan"), 24], [-1, 0, 24, 24], [0, 0, 600, 24]):
            self.model.return_value = detection([box])
            self.assertFalse(self.screen()["should_skip"])
            self.assertEqual(self.screen()["reason_code"], "screening_failed")

    def test_weak_stroke_enhancement_is_used_without_claiming_faint_text_accuracy(self):
        with patch.object(self.yolo, "enhance_weak_strokes_for_yolo", side_effect=lambda pixels: pixels) as enhance:
            self.screen()
            self.assertEqual(enhance.call_count, 1)
            self.screen(apply_stroke_enhancement=False)
            self.assertEqual(enhance.call_count, 1)

    def test_image_closure_on_detection_success_and_failure(self):
        images = []
        original = self.yolo.PIL_Image.Image.convert
        def convert(image, *args, **kwargs):
            result = original(image, *args, **kwargs)
            images.append(result)
            return result
        with patch.object(self.yolo.PIL_Image.Image, "convert", new=convert):
            self.screen()
            self.model.side_effect = OSError("prediction failed")
            self.screen()
        for image in images:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_preprocessing_hook_copies_identity_screens_once_and_cancels(self):
        pages = [{"page_id": "1.1", "image_path": self.path}, {"page_id": "1.2", "image_path": self.path}]
        detector = Mock(side_effect=[{"should_skip": True, "reason_code": "no_regions_detected"}, OSError("screen failed")])
        with patch.object(self.yolo, "detect_text_regions_from_path_yolo", new=detector):
            result = self.preprocessing._screen_preprocessed_pages_for_text(pages)
        self.assertEqual([page["page_id"] for page in result], ["1.1", "1.2"])
        self.assertTrue(result[0]["should_skip"])
        self.assertFalse(result[1]["should_skip"])
        self.assertNotIn("should_skip", pages[0])
        self.assertTrue(all(call.kwargs["force_cpu"] for call in detector.call_args_list))
        detector.reset_mock()
        detector.side_effect = None
        detector.return_value = {"should_skip": False}
        with patch.object(self.yolo, "detect_text_regions_from_path_yolo", new=detector):
            self.assertIsNone(self.preprocessing._screen_preprocessed_pages_for_text(pages, lambda: detector.call_count >= 1))
        self.assertEqual(detector.call_count, 1)

    def test_screening_flag_bypasses_detector_and_preflight_flag_bypasses_skip(self):
        pages = [{"page_id": "1", "image_path": self.path}]
        with patch.dict(os.environ, {"TEXTUM_PRINTED_TEXT_SCREENING": "0"}), \
             patch.object(self.yolo, "detect_text_regions_from_path_yolo") as detect:
            result = self.preprocessing._screen_preprocessed_pages_for_text(pages)
            self.assertFalse(result[0]["should_skip"])
            detect.assert_not_called()
        info = {**pages[0], "should_skip": True, "skip_details": {"should_skip": True, "reason_code": "no_regions_detected"}}
        with patch.object(self.kosmos, "_run_ocr_on_image_path", return_value={"lines": ["real"], "original_annotated": []}) as ocr:
            result = self.kosmos._run_kosmos_page(info, Mock(), Mock(), "cpu", torch.float32, "Unset", 1, 1)
            self.assertEqual(result["ocr_diagnostics"]["status"], "skipped")
            ocr.assert_not_called()
            with patch.dict(os.environ, {"TEXTUM_PRINTED_TEXT_PREFLIGHT": "0"}):
                result = self.kosmos._run_kosmos_page(info, Mock(), Mock(), "cpu", torch.float32, "Unset", 1, 1)
            self.assertEqual(result["lines"], ["real"])
            self.assertEqual(result["ocr_diagnostics"]["status"], "processed")

    def test_all_printed_workers_skip_and_persist_reasons_without_inference(self):
        from PySide6.QtWidgets import QApplication
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        self.model.return_value = detection([])
        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(Mock(), Mock(), "cpu", torch.float32)))
        self.enterContext(patch.object(self.kosmos, "add_page_identifiers", return_value=[{"page_id": "1.2", "image_path": self.path}]))
        for name in ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file"):
            self.enterContext(patch.object(self.kosmos, name, return_value=[self.path]))
        for input_type in ("single_image", "folder", "pdf"):
            worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
            failed, completed, notices = [], [], []
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(lambda *args: completed.append(args))
            worker.cpu_fallback.connect(lambda *args: notices.append(args))
            with patch.object(self.kosmos, "_run_ocr_on_image_path") as ocr:
                worker.run()
                ocr.assert_not_called()
            self.assertEqual(failed, [])
            self.assertEqual(len(completed), 1)
            self.assertEqual(notices, [])
            page = load_job(os.path.join(self.directory, "jobs", f"{input_type}.json"))["pages"][0]
            self.assertEqual(page["page_id"], "1.2")
            self.assertEqual(page["lines"], [])
            self.assertEqual(page["original_annotated"], [])
            self.assertEqual(page["ocr_diagnostics"]["status"], "skipped")
            self.assertEqual(page["ocr_diagnostics"]["skip_details"]["reason_code"], "no_regions_detected")


    def test_defaults_and_detector_import_failure(self):
        import builtins
        pages = [{"page_id": "1", "image_path": self.path}]
        self.model.return_value = detection([])
        with patch.dict(os.environ):
            os.environ.pop("TEXTUM_PRINTED_TEXT_SCREENING", None)
            os.environ.pop("TEXTUM_PRINTED_TEXT_PREFLIGHT", None)
            result = self.preprocessing._screen_preprocessed_pages_for_text(pages)
            self.assertTrue(result[0]["should_skip"])
        original = builtins.__import__
        def imports(name, *args, **kwargs):
            if name == "yolo_segmentation":
                raise ImportError("missing detector library")
            return original(name, *args, **kwargs)
        with patch.object(builtins, "__import__", new=imports):
            result = self.preprocessing._screen_preprocessed_pages_for_text(pages)
        self.assertFalse(result[0]["should_skip"])
        self.assertIn("missing detector", result[0]["skip_details"]["message"])

    def test_empty_pixels_and_invalid_thresholds(self):
        with patch.object(self.yolo.np, "array", return_value=np.zeros((0, 0, 3))):
            self.assertEqual(self.screen()["reason_code"], "empty_image")
        self.constructor.assert_not_called()
        for kwargs in ({"region_confidence": float("nan")}, {"min_region_area_ratio": -1}, {"min_region_short_side_px": 0}):
            self.assertFalse(self.screen(**kwargs)["should_skip"])
            self.assertEqual(self.screen(**kwargs)["reason_code"], "screening_failed")

    def test_all_modes_detection_failure_allows_ocr_after_preprocessing(self):
        self.model.side_effect = OSError("prediction failed")
        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(Mock(), Mock(), "cpu", torch.float32)))
        for entry, name in ((self.kosmos.run_kosmos_single_image, "preprocess_single_image"),
                            (self.kosmos.run_kosmos_image_folder, "preprocess_image_folder"),
                            (self.kosmos.run_kosmos_pdf, "preprocess_pdf_file")):
            trace = []
            def preprocess(*args, **kwargs):
                trace.append("preprocess")
                return [self.path]
            def identify(*args, **kwargs):
                trace.append("identify")
                return [{"page_id": "1.2", "image_path": self.path}]
            def predict(*args, **kwargs):
                trace.append("screen")
                raise OSError("prediction failed")
            def ocr(*args, **kwargs):
                trace.append("ocr")
                return {"lines": ["real text"], "original_annotated": []}
            self.model.side_effect = predict
            with patch.object(self.kosmos, name, side_effect=preprocess), \
                 patch.object(self.kosmos, "add_page_identifiers", side_effect=identify), \
                 patch.object(self.kosmos, "_run_ocr_on_image_path", side_effect=ocr):
                page = entry(self.path, self.directory)[0]
            self.assertEqual(trace, ["preprocess", "identify", "screen", "ocr"])
            self.assertEqual(page["lines"], ["real text"])
            self.assertEqual(page["ocr_diagnostics"]["skip_details"]["reason_code"], "screening_failed")

    def test_handwritten_entry_points_do_not_screen(self):
        trocr = importlib.import_module("app.modules.trocr")
        for entry, name in ((trocr.run_trocr_single_image, "preprocess_single_image"),
                            (trocr.run_trocr_image_folder, "preprocess_image_folder"),
                            (trocr.run_trocr_pdf, "preprocess_pdf_file")):
            with patch.object(trocr, name, return_value=[self.path]), \
                 patch.object(trocr, "_process_page_info", return_value=[]) as process, \
                 patch.object(self.yolo, "detect_text_regions_from_path_yolo") as screen:
                self.assertEqual(entry(self.path, self.directory), [])
                process.assert_called_once()
                screen.assert_not_called()

    def test_cancellation_during_screening_never_saves_or_calls_ocr(self):
        from PySide6.QtWidgets import QApplication
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(Mock(), Mock(), "cpu", torch.float32)))
        self.enterContext(patch.object(self.kosmos, "add_page_identifiers", return_value=[{"page_id": "1", "image_path": self.path}]))
        for name in ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file"):
            self.enterContext(patch.object(self.kosmos, name, return_value=[self.path]))
        for input_type in ("single_image", "folder", "pdf"):
            worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
            failed = []
            worker.failed.connect(lambda *args: failed.append(args))
            def screen(*args, **kwargs):
                worker.stop()
                return {"should_skip": True, "reason_code": "no_regions_detected"}
            with patch.object(self.yolo, "detect_text_regions_from_path_yolo", side_effect=screen), \
                 patch.object(self.kosmos, "_run_ocr_on_image_path") as ocr, patch.object(jobs, "save_job") as save:
                worker.run()
                save.assert_not_called()
                ocr.assert_not_called()
            self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
