"""Resource-policy and real-loader wiring tests; no model downloads or GPU needed."""

import importlib
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils import gpu_resource_manager as resources


class GPUResourcePolicyTests(unittest.TestCase):
    def test_preserves_richards_estimates_and_margins(self):
        self.assertEqual(resources.MODEL_MEMORY_ESTIMATES, {
            "kosmos-2.5": 5.2 * 1024**3,
            "trocr": 0.7 * 1024**3,
            "yolo": 0.3 * 1024**3,
        })
        self.assertEqual(resources.ACTIVATION_BUFFER_RATIO, 0.3)
        self.assertEqual(resources.SAFETY_MARGIN_BYTES, 1024**3)
        for name, estimate in resources.MODEL_MEMORY_ESTIMATES.items():
            with self.subTest(model=name):
                self.assertAlmostEqual(
                    resources.required_memory_bytes(name),
                    estimate * 1.3 + 1024**3, delta=1,
                )

    @patch.object(resources.torch.cuda, "mem_get_info")
    @patch.object(resources.torch.cuda, "is_available", return_value=False)
    def test_cpu_host_never_queries_cuda_memory(self, available, memory):
        callback = Mock()
        self.assertEqual(resources.select_model_device("trocr", callback),
                         ("cpu", "No CUDA available"))
        memory.assert_not_called()
        callback.assert_called_once_with("trocr", "No CUDA available")

    @patch.object(resources.torch.cuda, "is_available", return_value=True)
    def test_fit_boundary_for_each_model(self, available):
        for name in resources.MODEL_MEMORY_ESTIMATES:
            needed = resources.required_memory_bytes(name)
            for free in (needed - 1, needed, needed + 1):
                with self.subTest(model=name, free=free):
                    callback = Mock()
                    with patch.object(resources.torch.cuda, "mem_get_info",
                                      return_value=(free, needed * 2)) as memory:
                        device, reason = resources.select_model_device(name, callback)
                    memory.assert_called_once_with()
                    if free >= needed:
                        self.assertEqual((device, reason), ("cuda", None))
                        callback.assert_not_called()
                    else:
                        self.assertEqual(device, "cpu")
                        self.assertIn("Insufficient GPU memory", reason)
                        self.assertIn(name, reason)
                        callback.assert_called_once_with(name, reason)

    @patch.object(resources.torch.cuda, "is_available", return_value=True)
    def test_memory_is_queried_afresh_for_each_load(self, available):
        needed = resources.required_memory_bytes("trocr")
        with patch.object(resources.torch.cuda, "mem_get_info",
                          side_effect=[(needed, needed * 2), (0, needed * 2)]) as memory:
            self.assertEqual(resources.select_model_device("trocr"), ("cuda", None))
            device, reason = resources.select_model_device("trocr")
        self.assertEqual(device, "cpu")
        self.assertIn("Insufficient GPU memory", reason)
        self.assertEqual(memory.call_count, 2)

    @patch.object(resources.torch.cuda, "is_available", return_value=True)
    @patch.object(resources.torch.cuda, "mem_get_info", side_effect=RuntimeError("query failed"))
    def test_query_failure_falls_back_with_reason(self, memory, available):
        device, reason = resources.select_model_device("kosmos-2.5")
        self.assertEqual(device, "cpu")
        self.assertIn("query failed", reason)

    @patch.object(resources.torch.cuda, "mem_get_info")
    @patch.object(resources.torch.cuda, "is_available", side_effect=RuntimeError("driver failed"))
    def test_availability_failure_does_not_query_memory(self, available, memory):
        device, reason = resources.select_model_device("trocr")
        self.assertEqual(device, "cpu")
        self.assertIn("driver failed", reason)
        memory.assert_not_called()

    @patch.object(resources.torch.cuda, "mem_get_info")
    def test_unknown_model_is_not_sent_to_cuda(self, memory):
        device, reason = resources.select_model_device("typo")
        self.assertEqual(device, "cpu")
        self.assertIn("Unknown model", reason)
        memory.assert_not_called()

    @patch.object(resources.torch.cuda, "is_available", return_value=True)
    def test_invalid_memory_snapshot_falls_back(self, available):
        for snapshot in ((-1, 20), (20, 10), (1, 0), (float("nan"), 20),
                         (float("inf"), float("inf")), (None, 20)):
            with self.subTest(snapshot=snapshot), patch.object(
                    resources.torch.cuda, "mem_get_info", return_value=snapshot):
                device, reason = resources.select_model_device("yolo")
                self.assertEqual(device, "cpu")
                self.assertIn("Cannot query GPU memory", reason)

    @patch.object(resources.torch.cuda, "is_available", return_value=True)
    def test_concurrent_callbacks_belong_to_their_callers(self, available):
        barrier = Barrier(2)
        callbacks = [Mock(), Mock()]

        def memory_snapshot():
            barrier.wait(timeout=5)
            return 0, 1024**3

        with patch.object(resources.torch.cuda, "mem_get_info", side_effect=memory_snapshot):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(resources.select_model_device, name, callback)
                           for name, callback in zip(("trocr", "yolo"), callbacks)]
                results = [future.result(timeout=10) for future in futures]
        for name, callback, (device, reason) in zip(("trocr", "yolo"), callbacks, results):
            self.assertEqual(device, "cpu")
            callback.assert_called_once_with(name, reason)

    @patch.object(resources.torch.cuda, "is_available", return_value=False)
    def test_notification_failure_does_not_prevent_cpu_loading(self, available):
        callback = Mock(side_effect=RuntimeError("notification failed"))
        with self.assertLogs(resources.logger, level="ERROR"):
            self.assertEqual(resources.select_model_device("trocr", callback),
                             ("cpu", "No CUDA available"))


class OCRLoaderPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import the actual loaders; only model construction and CUDA are mocked.
        # All resources remain local/offline and no input images are written.
        config_dir = TemporaryDirectory(prefix="textum-preflight-tests-")
        cls.addClassCleanup(config_dir.cleanup)
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "YOLO_OFFLINE": "true",
                                     "HF_HUB_DISABLE_TELEMETRY": "1",
                                     "YOLO_CONFIG_DIR": config_dir.name}):
            cls.kosmos = importlib.import_module("app.modules.kosmos")
            cls.trocr = importlib.import_module("app.modules.trocr")
            cls.yolo = importlib.import_module("app.modules.yolo_segmentation")

    def test_transformer_loaders_use_policy_device_and_dtype(self):
        cases = (
            (self.kosmos, "kosmos-2.5", "Kosmos2_5ForConditionalGeneration", "AutoProcessor",
             "_load_kosmos_model_and_processor"),
            (self.trocr, "trocr", "VisionEncoderDecoderModel", "TrOCRProcessor",
             "_load_trocr_model_and_processor"),
        )
        for module, name, model_class, processor_class, loader_name in cases:
            needed = resources.required_memory_bytes(name)
            for free, expected_device in ((0, "cpu"), (needed, "cuda")):
                with self.subTest(model=name, device=expected_device):
                    callback = Mock()
                    with patch.object(resources.torch.cuda, "is_available", return_value=True), \
                         patch.object(resources.torch.cuda, "mem_get_info", return_value=(free, needed * 2)), \
                         patch.object(getattr(module, model_class), "from_pretrained") as load_model, \
                         patch.object(getattr(module, processor_class), "from_pretrained") as load_processor:
                        result = getattr(module, loader_name)(fallback_callback=callback)
                    dtype = module.float16 if expected_device == "cuda" else module.float32
                    self.assertEqual(result, (load_model.return_value, load_processor.return_value,
                                              expected_device, dtype))
                    self.assertEqual(load_model.call_args.kwargs["device_map"], expected_device)
                    self.assertEqual(load_model.call_args.kwargs["dtype"], dtype)
                    self.assertTrue(load_model.call_args.kwargs["local_files_only"])
                    load_model.return_value.eval.assert_called_once_with()
                    self.assertFalse(module._model_load_lock.locked())
                    if expected_device == "cpu":
                        self.assertEqual(callback.call_args.args[0], name)
                        self.assertIn("Insufficient GPU memory", callback.call_args.args[1])
                    else:
                        callback.assert_not_called()

    def test_cancelled_lock_wait_does_not_run_preflight_or_load(self):
        for module, loader_name, model_class in (
            (self.kosmos, "_load_kosmos_model_and_processor", "Kosmos2_5ForConditionalGeneration"),
            (self.trocr, "_load_trocr_model_and_processor", "VisionEncoderDecoderModel"),
        ):
            # Main's stop check runs while waiting on a held lock, not when a
            # free lock is acquired immediately. Preserve that existing policy.
            module._model_load_lock.acquire()
            try:
                with self.subTest(loader=loader_name), \
                     patch.object(module, "select_model_device") as select, \
                     patch.object(getattr(module, model_class), "from_pretrained") as load:
                    self.assertIsNone(getattr(module, loader_name)(should_stop_check=lambda: True))
                    select.assert_not_called()
                    load.assert_not_called()
                    self.assertTrue(module._model_load_lock.locked())
            finally:
                module._model_load_lock.release()

    def test_model_load_error_still_releases_lock(self):
        for module, loader_name, model_class in (
            (self.kosmos, "_load_kosmos_model_and_processor", "Kosmos2_5ForConditionalGeneration"),
            (self.trocr, "_load_trocr_model_and_processor", "VisionEncoderDecoderModel"),
        ):
            with self.subTest(loader=loader_name), \
                 patch.object(module, "select_model_device", return_value=("cpu", None)), \
                 patch.object(getattr(module, model_class), "from_pretrained",
                              side_effect=RuntimeError("load failed")):
                with self.assertRaisesRegex(RuntimeError, "load failed"):
                    getattr(module, loader_name)()
                self.assertFalse(module._model_load_lock.locked())

    def test_transformer_preflight_runs_inside_acquired_load_lock(self):
        for module, loader_name, model_class, processor_class in (
            (self.kosmos, "_load_kosmos_model_and_processor",
             "Kosmos2_5ForConditionalGeneration", "AutoProcessor"),
            (self.trocr, "_load_trocr_model_and_processor",
             "VisionEncoderDecoderModel", "TrOCRProcessor"),
        ):
            def select_after_lock(*args):
                self.assertTrue(module._model_load_lock.locked())
                return "cpu", None

            with self.subTest(loader=loader_name), \
                 patch.object(module, "select_model_device", side_effect=select_after_lock), \
                 patch.object(getattr(module, model_class), "from_pretrained"), \
                 patch.object(getattr(module, processor_class), "from_pretrained"):
                getattr(module, loader_name)()
                self.assertFalse(module._model_load_lock.locked())

    def test_both_yolo_loaders_select_before_constructing_model(self):
        for filename in ("yolov9-regions.pt", "yolov9-lines.pt"):
            for free, expected_device in ((0, "cpu"), (10 * 1024**3, "cuda")):
                with self.subTest(model=filename, device=expected_device):
                    callback = Mock()
                    with patch.object(self.yolo, "exists", return_value=True), \
                         patch.object(resources.torch.cuda, "is_available", return_value=True), \
                         patch.object(resources.torch.cuda, "mem_get_info", return_value=(free, 20 * 1024**3)), \
                         patch.object(self.yolo, "YOLO") as construct:
                        construct.side_effect = lambda path: self._assert_selection_then_model(
                            callback, expected_device, construct.return_value)
                        model, device = self.yolo._load_yolo_model(filename, fallback_callback=callback)
                    self.assertIs(model, construct.return_value)
                    self.assertEqual(device, expected_device)
                    model.to.assert_called_once_with(expected_device)

    def _assert_selection_then_model(self, callback, device, model):
        if device == "cpu":
            callback.assert_called_once()
            self.assertEqual(callback.call_args.args[0], "yolo")
        else:
            callback.assert_not_called()
        return model

    def test_missing_yolo_resource_does_not_query_cuda(self):
        with patch.object(self.yolo, "exists", return_value=False), \
             patch.object(self.yolo, "select_model_device") as select:
            with self.assertRaises(FileNotFoundError):
                self.yolo._load_yolo_model("missing.pt")
            select.assert_not_called()


if __name__ == "__main__":
    unittest.main()
