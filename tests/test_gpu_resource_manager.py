"""Resource-policy and real-loader wiring tests; no model downloads or GPU needed."""

import importlib
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils import gpu_resource_manager as resources


class GPUResourcePolicyTests(unittest.TestCase):
    def setUp(self):
        # Existing R-01 memory cases assume a supported GPU. Patch the new
        # capability gate independently so they still exercise memory policy.
        capability = patch.object(resources.torch.cuda, "get_device_capability", return_value=(8, 6))
        architectures = patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_86"])
        self.capability = capability.start()
        self.architectures = architectures.start()
        self.addCleanup(capability.stop)
        self.addCleanup(architectures.stop)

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
        self.capability.assert_not_called()
        self.architectures.assert_not_called()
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
    def setUp(self):
        capability = patch.object(resources.torch.cuda, "get_device_capability", return_value=(8, 6))
        architectures = patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_86"])
        capability.start()
        architectures.start()
        self.addCleanup(capability.stop)
        self.addCleanup(architectures.stop)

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

    def test_unsupported_gpu_uses_cpu_in_all_real_loaders(self):
        with patch.object(resources.torch.cuda, "is_available", return_value=True), \
             patch.object(resources.torch.cuda, "get_device_capability", return_value=(7, 5)), \
             patch.object(resources.torch.cuda, "mem_get_info") as memory:
            for module, loader_name, model_class, processor_class in (
                (self.kosmos, "_load_kosmos_model_and_processor",
                 "Kosmos2_5ForConditionalGeneration", "AutoProcessor"),
                (self.trocr, "_load_trocr_model_and_processor",
                 "VisionEncoderDecoderModel", "TrOCRProcessor"),
            ):
                with self.subTest(loader=loader_name), \
                     patch.object(getattr(module, model_class), "from_pretrained") as load_model, \
                     patch.object(getattr(module, processor_class), "from_pretrained"):
                    callback = Mock()
                    result = getattr(module, loader_name)(fallback_callback=callback)
                    self.assertEqual(result[2:], ("cpu", module.float32))
                    self.assertEqual(load_model.call_args.kwargs["device_map"], "cpu")
                    self.assertIn("sm_75", callback.call_args.args[1])
            for filename in ("yolov9-regions.pt", "yolov9-lines.pt"):
                with self.subTest(model=filename), \
                     patch.object(self.yolo, "exists", return_value=True), \
                     patch.object(self.yolo, "YOLO") as construct:
                    model, device = self.yolo._load_yolo_model(filename)
                    self.assertEqual(device, "cpu")
                    model.to.assert_called_once_with("cpu")
            memory.assert_not_called()


class CUDACapabilityPolicyTests(unittest.TestCase):
    def setUp(self):
        self.available = self.enterContext(patch.object(
            resources.torch.cuda, "is_available", return_value=True))
        self.capability = self.enterContext(patch.object(
            resources.torch.cuda, "get_device_capability", return_value=(8, 6)))
        self.architectures = self.enterContext(patch.object(
            resources.torch.cuda, "get_arch_list", return_value=["sm_80", "sm_86", "compute_90"]))
        self.memory = self.enterContext(patch.object(
            resources.torch.cuda, "mem_get_info", return_value=(10 * 1024**3, 20 * 1024**3)))

    def test_cpu_only_host_skips_all_capability_and_memory_queries(self):
        self.available.return_value = False
        self.assertEqual(resources.select_model_device("trocr"), ("cpu", "No CUDA available"))
        self.capability.assert_not_called()
        self.architectures.assert_not_called()
        self.memory.assert_not_called()

    def test_matching_compiled_architecture_allows_memory_check(self):
        self.assertEqual(resources.select_model_device("trocr"), ("cuda", None))
        self.capability.assert_called_once_with()
        self.architectures.assert_called_once_with()
        self.memory.assert_called_once_with()

    def test_unsupported_architecture_falls_back_before_memory_query(self):
        self.capability.return_value = (7, 5)
        callback = Mock()
        device, reason = resources.select_model_device("kosmos-2.5", callback)
        self.assertEqual(device, "cpu")
        self.assertIn("sm_75", reason)
        self.assertIn("PyTorch", reason)
        callback.assert_called_once_with("kosmos-2.5", reason)
        self.memory.assert_not_called()

    def test_empty_architecture_list_selects_cpu(self):
        self.architectures.return_value = []
        device, reason = resources.select_model_device("yolo")
        self.assertEqual(device, "cpu")
        self.assertIn("sm_86", reason)
        self.memory.assert_not_called()

    def test_capability_query_failure_is_reported_and_skips_memory(self):
        self.capability.side_effect = RuntimeError("device lookup failed")
        callback = Mock()
        device, reason = resources.select_model_device("trocr", callback)
        self.assertEqual(device, "cpu")
        self.assertIn("Cannot query CUDA capability", reason)
        self.assertIn("device lookup failed", reason)
        callback.assert_called_once_with("trocr", reason)
        self.architectures.assert_not_called()
        self.memory.assert_not_called()

    def test_architecture_list_query_failure_selects_cpu(self):
        self.architectures.side_effect = RuntimeError("architecture list failed")
        device, reason = resources.select_model_device("trocr")
        self.assertEqual(device, "cpu")
        self.assertIn("Cannot query CUDA capability", reason)
        self.assertIn("architecture list failed", reason)
        self.memory.assert_not_called()

    def test_device_capability_is_requeried_for_each_current_device(self):
        self.capability.side_effect = [(8, 6), (7, 5)]
        self.assertEqual(resources.select_model_device("trocr"), ("cuda", None))
        self.assertEqual(resources.select_model_device("trocr")[0], "cpu")
        self.assertEqual(self.capability.call_args_list, [call(), call()])
        self.memory.assert_called_once_with()

    def test_source_exact_membership_policy_does_not_accept_ptx_or_near_match(self):
        # Preserve Wilhelm's policy, not a universal CUDA compatibility claim.
        for architectures in (["compute_86"], ["sm_80"], ["sm_860"], ["sm_86a"]):
            with self.subTest(architectures=architectures):
                self.architectures.return_value = architectures
                device, reason = resources.select_model_device("trocr")
                self.assertEqual(device, "cpu")
                self.assertIn("sm_86", reason)
        self.memory.assert_not_called()

    def test_supported_architecture_still_requires_enough_memory(self):
        self.memory.return_value = (0, 20 * 1024**3)
        device, reason = resources.select_model_device("yolo")
        self.assertEqual(device, "cpu")
        self.assertIn("Insufficient GPU memory", reason)

    def test_capability_and_memory_checks_follow_availability(self):
        events = []
        self.available.side_effect = lambda: events.append("available") or True
        self.capability.side_effect = lambda: events.append("capability") or (8, 6)
        self.architectures.side_effect = lambda: events.append("architectures") or ["sm_86"]
        self.memory.side_effect = lambda: events.append("memory") or (10 * 1024**3, 20 * 1024**3)
        self.assertEqual(resources.select_model_device("trocr"), ("cuda", None))
        self.assertEqual(events, ["available", "capability", "architectures", "memory"])


if __name__ == "__main__":
    unittest.main()
