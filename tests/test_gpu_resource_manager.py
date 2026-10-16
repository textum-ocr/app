"""Resource-policy and real-loader wiring tests; no model downloads or GPU needed."""

import importlib
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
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
            "churro3b": 8 * 1024**3,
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
            def select_after_lock(*args, **kwargs):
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


    def test_loader_allocation_faults_latch_before_unwinding_and_release_locks(self):
        for module, loader, model_class in (
            (self.kosmos, "_load_kosmos_model_and_processor", "Kosmos2_5ForConditionalGeneration"),
            (self.trocr, "_load_trocr_model_and_processor", "VisionEncoderDecoderModel"),
        ):
            with self.subTest(loader=loader), patch.object(resources, "_cuda_fault_reason", None), \
                 patch.object(resources.torch.cuda, "is_available", return_value=False), \
                 patch.object(getattr(module, model_class), "from_pretrained",
                              side_effect=RuntimeError("CUDA error: device-side assert triggered")):
                with self.assertRaisesRegex(RuntimeError, "device-side"):
                    getattr(module, loader)()
                self.assertIsNotNone(resources.cuda_fault_reason())
                self.assertFalse(module._model_load_lock.locked())
        with patch.object(resources, "_cuda_fault_reason", None), \
             patch.object(resources.torch.cuda, "is_available", return_value=False), \
             patch.object(self.yolo, "exists", return_value=True), \
             patch.object(self.yolo, "YOLO", side_effect=RuntimeError("CUDA error: illegal memory access")):
            with self.assertRaisesRegex(RuntimeError, "illegal memory"):
                self.yolo._load_yolo_model("yolov9-lines.pt")
            self.assertIsNotNone(resources.cuda_fault_reason())

    def test_inference_faults_are_reported_before_cleanup_or_error_conversion(self):
        from PIL import Image
        import numpy as np
        with Image.new("RGB", (4, 4)) as image:
            for module, run in ((self.kosmos, self.kosmos._run_ocr_on_pil_image),
                                (self.trocr, self.trocr._run_trocr_on_image)):
                processor = Mock(side_effect=RuntimeError("CUDA error: device-side assert triggered"))
                with self.subTest(module=module.__name__), patch.object(resources, "_cuda_fault_reason", None), \
                     patch.object(module, "cuda_is_available") as available, \
                     patch.object(module, "cuda_empty_cache") as cleanup:
                    with self.assertRaisesRegex(RuntimeError, "device-side"):
                        run(image, Mock(), processor, "cuda", module.float16)
                    self.assertIsNotNone(resources.cuda_fault_reason())
                    available.assert_not_called()
                    cleanup.assert_not_called()
        region = {"x1": 0, "y1": 0, "x2": 4, "y2": 4}
        for run, args in ((self.yolo._detect_regions, ()), (self.yolo._detect_lines_in_region, (region,))):
            with patch.object(resources, "_cuda_fault_reason", None):
                model = Mock(device="cuda", side_effect=RuntimeError("CUDA error: illegal memory access"))
                with self.assertRaisesRegex(RuntimeError, "illegal memory"):
                    run(np.zeros((4, 4, 3)), *args, model, 0.5)
                self.assertIsNotNone(resources.cuda_fault_reason())

    def test_poisoned_loaded_models_are_fenced_and_cleanup_does_not_touch_cuda(self):
        import numpy as np
        with patch.object(resources, "_cuda_fault_reason", "CUDA error: device-side assert triggered"):
            for module, run in ((self.kosmos, self.kosmos._run_ocr_on_pil_image),
                                (self.trocr, self.trocr._run_trocr_on_image)):
                processor, model = Mock(), Mock()
                with self.assertRaisesRegex(RuntimeError, "disabled"):
                    run(Mock(), model, processor, "cuda", module.float16)
                processor.assert_not_called()
                model.generate.assert_not_called()
            model = Mock(device="cuda:0")
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                self.yolo._detect_regions(np.zeros((4, 4, 3)), model)
            model.assert_not_called()
            with patch.object(self.kosmos, "cuda_is_available") as available, \
                 patch.object(self.kosmos, "cuda_empty_cache") as cache:
                self.kosmos.cleanup_kosmos_model(model, Mock())
                available.assert_not_called()
                cache.assert_not_called()
                model.to.assert_not_called()

    def test_future_loads_force_cpu_in_all_four_actual_loaders_without_cuda_queries(self):
        with patch.object(resources, "_cuda_fault_reason", "CUDA error: illegal memory access"), \
             patch.object(resources.torch.cuda, "is_available") as available, \
             patch.object(resources.torch.cuda, "get_device_capability") as capability, \
             patch.object(resources.torch.cuda, "get_arch_list") as architectures, \
             patch.object(resources.torch.cuda, "mem_get_info") as memory:
            for module, loader, model_class, processor_class in (
                (self.kosmos, "_load_kosmos_model_and_processor", "Kosmos2_5ForConditionalGeneration", "AutoProcessor"),
                (self.trocr, "_load_trocr_model_and_processor", "VisionEncoderDecoderModel", "TrOCRProcessor"),
            ):
                with patch.object(getattr(module, model_class), "from_pretrained") as load, \
                     patch.object(getattr(module, processor_class), "from_pretrained"):
                    result = getattr(module, loader)()
                    self.assertEqual(result[2], "cpu")
                    self.assertEqual(load.call_args.kwargs["dtype"], module.float32)
            for filename in ("yolov9-regions.pt", "yolov9-lines.pt"):
                with patch.object(self.yolo, "exists", return_value=True), patch.object(self.yolo, "YOLO") as load:
                    model, device = self.yolo._load_yolo_model(filename)
                    self.assertEqual(device, "cpu")
                    model.to.assert_called_once_with("cpu")
            for query in (available, capability, architectures, memory):
                query.assert_not_called()


    def test_context_fault_in_all_six_pipelines_escapes_before_gpu_cleanup(self):
        cases = ((self.kosmos, "kosmos", "_load_kosmos_model_and_processor", "_run_ocr_on_image_path"),
                 (self.trocr, "trocr", "_load_trocr_model_and_processor", "segment_lines_from_path_yolo"))
        for module, prefix, loader, failing_call in cases:
            for suffix, preprocessing in (("single_image", "preprocess_single_image"),
                                           ("image_folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
                with self.subTest(engine=prefix, input=suffix), patch.object(resources, "_cuda_fault_reason", None), \
                     patch.object(module, loader, return_value=(Mock(), Mock(), "cuda", module.float16)), \
                     patch.object(module, preprocessing, return_value=["unused.png"]), \
                     patch.object(module, "add_page_identifiers", return_value=[{"page_id": "1", "image_path": "unused.png"}]), \
                     patch.object(module, failing_call, side_effect=RuntimeError("CUDA error: device-side assert triggered")), \
                     patch.object(module, "cuda_is_available") as available, \
                     patch.object(module, "cuda_empty_cache") as cache:
                    with self.assertRaisesRegex(RuntimeError, "device-side"):
                        getattr(module, f"run_{prefix}_{suffix}")("unused", "unused")
                    self.assertIsNotNone(resources.cuda_fault_reason())
                    available.assert_not_called()
                    cache.assert_not_called()

    def test_ultralytics_cpu_backend_may_check_availability_but_keeps_execution_on_cpu(self):
        from ultralytics.nn.autobackend import AutoBackend
        torch = resources.torch

        class CPUModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.stride = torch.tensor([32])
                self.names = {0: "text"}
                self.yaml = {"channels": 3}

            def forward(self, image, **kwargs):
                return image

        with patch.object(resources, "_cuda_fault_reason", "CUDA error: illegal memory access"), \
             patch.object(torch.cuda, "is_available", return_value=True) as available, \
             patch.object(torch.cuda, "mem_get_info") as memory, \
             patch.object(torch.cuda, "synchronize") as synchronize, \
             patch.object(torch.cuda, "empty_cache") as cache, \
             patch.object(torch.nn.Module, "cuda") as move:
            backend = AutoBackend(model=CPUModel(), device=torch.device("cpu"), fuse=False, verbose=False)
            output = backend(torch.zeros(1, 3, 4, 4))
            self.assertEqual(backend.device.type, "cpu")
            self.assertEqual(output.device.type, "cpu")
            # Allowed by user policy; this check is made inside AutoBackend.
            available.assert_called()
            for operation in (memory, synchronize, cache, move):
                operation.assert_not_called()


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


class CUDAFaultPolicyTests(unittest.TestCase):
    def setUp(self):
        # Production has no reset API; isolate process state only in tests.
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))

    def test_classifier_distinguishes_poison_from_oom_and_hardware_errors(self):
        for message in ("CUDA error: device-side assert triggered", "CUDA error: an illegal memory access was encountered",
                        "CUDA error: unspecified launch failure", "CUDA context has been destroyed", "cudaErrorIllegalAddress"):
            with self.subTest(message=message):
                self.assertTrue(resources.is_cuda_context_fault(RuntimeError(message)))
        for message in ("CUDA out of memory", "CUDA error: out of memory", "torch.AcceleratorError: CUDA out of memory",
                        "CUDA error: no kernel image is available", "CUDA error: invalid device ordinal",
                        "CUDA error: unknown error", "torch.AcceleratorError", "index out of range in self", "bad image"):
            with self.subTest(message=message):
                self.assertFalse(resources.report_cuda_fault(RuntimeError(message)))
                self.assertIsNone(resources.cuda_fault_reason())

    def test_cuda_oom_word_order_and_typed_oom_are_retryable_not_poison(self):
        for error in (RuntimeError("out of memory on CUDA device"),
                      RuntimeError("CUDA allocation failed: out of memory"),
                      resources.torch.OutOfMemoryError("allocation failed")):
            self.assertTrue(resources.is_cuda_error(error))
            self.assertFalse(resources.report_cuda_fault(error))
        self.assertFalse(resources.is_cuda_error(RuntimeError("CPU allocator out of memory")))

    def test_classifier_preserves_wrapped_cause_and_handles_cycles(self):
        outer = RuntimeError("page failed")
        outer.__cause__ = RuntimeError("CUDA error: device-side assert triggered")
        self.assertTrue(resources.report_cuda_fault(outer))
        loop = RuntimeError("unrelated")
        loop.__cause__ = loop
        self.assertFalse(resources.is_cuda_context_fault(loop))
        with self.assertRaises(resources.CUDAContextDisabledError) as disabled:
            resources.ensure_device_usable("cuda:0")
        # A wrapped first reason can lack a CUDA signature. The typed fence must
        # still propagate rather than become successful OCR error text.
        self.assertTrue(resources.is_cuda_context_fault(disabled.exception))

    def test_first_fault_is_sticky_and_notification_failure_cannot_clear_it(self):
        callback = Mock(side_effect=RuntimeError("view gone"))
        with resources.cpu_fallback_notifications(Mock(), callback), self.assertLogs(resources.logger, level="ERROR"):
            self.assertTrue(resources.report_cuda_fault("CUDA error: device-side assert triggered"))
            self.assertTrue(resources.report_cuda_fault("CUDA error: illegal memory access"))
        callback.assert_called_once_with("CUDA error: device-side assert triggered")
        self.assertEqual(resources.cuda_fault_reason(), "CUDA error: device-side assert triggered")

    def test_parallel_reports_latch_one_reason_and_notify_only_first_owner(self):
        barrier = Barrier(2)
        callbacks = [Mock(), Mock()]
        def report(index):
            with resources.cpu_fallback_notifications(Mock(), callbacks[index]):
                barrier.wait(timeout=5)
                resources.report_cuda_fault(f"CUDA error: device-side assert triggered ({index})")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(report, (0, 1)))
        self.assertEqual(sum(callback.call_count for callback in callbacks), 1)
        notified = next(callback for callback in callbacks if callback.called)
        self.assertEqual(notified.call_args.args[0], resources.cuda_fault_reason())

    def test_poison_bypasses_every_preflight_query_and_cuda_cleanup(self):
        resources.report_cuda_fault("CUDA error: illegal memory access")
        with patch.object(resources.torch.cuda, "is_available") as available, \
             patch.object(resources.torch.cuda, "get_device_capability") as capability, \
             patch.object(resources.torch.cuda, "get_arch_list") as architectures, \
             patch.object(resources.torch.cuda, "mem_get_info") as memory:
            for model in resources.MODEL_MEMORY_ESTIMATES:
                callback = Mock()
                device, reason = resources.select_model_device(model, callback)
                self.assertEqual(device, "cpu")
                self.assertIn("restart", reason)
                callback.assert_called_once_with(model, reason)
            action = Mock()
            self.assertFalse(resources.safe_cuda_cleanup(action))
            for query in (available, capability, architectures, memory, action):
                query.assert_not_called()
        resources.ensure_device_usable("cpu")
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            resources.ensure_device_usable("cuda:0")

    def test_faults_in_each_query_latch_and_next_load_never_queries_cuda(self):
        for failing_query in ("is_available", "get_device_capability", "get_arch_list", "mem_get_info"):
            with self.subTest(query=failing_query), patch.object(resources, "_cuda_fault_reason", None), \
                 patch.object(resources.torch.cuda, "is_available", return_value=True) as available, \
                 patch.object(resources.torch.cuda, "get_device_capability", return_value=(8, 6)) as capability, \
                 patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_86"]) as architectures, \
                 patch.object(resources.torch.cuda, "mem_get_info", return_value=(10 * 1024**3, 20 * 1024**3)) as memory:
                getattr(resources.torch.cuda, failing_query).side_effect = RuntimeError("CUDA error: device-side assert triggered")
                self.assertEqual(resources.select_model_device("trocr")[0], "cpu")
                self.assertIsNotNone(resources.cuda_fault_reason())
                counts = [query.call_count for query in (available, capability, architectures, memory)]
                self.assertEqual(resources.select_model_device("yolo")[0], "cpu")
                self.assertEqual(counts, [query.call_count for query in (available, capability, architectures, memory)])

    def test_cleanup_fault_latches_before_later_cleanup_and_never_masks_exception(self):
        available = Mock(return_value=True)
        action = Mock(side_effect=RuntimeError("CUDA error: illegal memory access"))
        self.assertFalse(resources.safe_cuda_cleanup(action, available))
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.assertFalse(resources.safe_cuda_cleanup(action, available))
        action.assert_called_once()
        available.assert_called_once()

    def test_restart_means_new_process_not_controller_reset(self):
        from subprocess import run
        resources.report_cuda_fault("CUDA error: device-side assert triggered")
        result = run([sys.executable, "-B", "-c",
                      "from app.utils.gpu_resource_manager import cuda_fault_reason; assert cuda_fault_reason() is None"],
                     cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(resources.cuda_fault_reason())


class OCRExecutionSlotTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.available = self.enterContext(patch.object(resources.torch.cuda, "is_available", return_value=True))

    def test_gpu_admission_is_fifo_and_covers_entire_context(self):
        entered = [Event() for _ in range(3)]
        release = [Event() for _ in range(3)]
        waiting = [Event() for _ in range(3)]
        order = []
        def work(i):
            with resources.ocr_execution_slot(waiting_callback=lambda value: waiting[i].set() if value else None) as admitted:
                self.assertTrue(admitted)
                order.append(i)
                entered[i].set()
                self.assertTrue(release[i].wait(5))
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = []
            try:
                futures.append(pool.submit(work, 0))
                self.assertTrue(entered[0].wait(3))
                futures.append(pool.submit(work, 1))
                self.assertTrue(waiting[1].wait(3))
                futures.append(pool.submit(work, 2))
                self.assertTrue(waiting[2].wait(3))
                self.assertFalse(entered[1].is_set())
                self.assertFalse(entered[2].is_set())
                release[0].set()
                self.assertTrue(entered[1].wait(3))
                self.assertFalse(entered[2].is_set())
                release[1].set()
                self.assertTrue(entered[2].wait(3))
            finally:
                for event in release:
                    event.set()
                for future in futures:
                    future.result(timeout=5)
        self.assertEqual(order, [0, 1, 2])
        self.assertIsNone(resources._ocr_slot_active)
        self.assertEqual(len(resources._ocr_slot_waiters), 0)

    def test_cancel_waiter_retains_active_owner_and_removes_ticket(self):
        waiting, stop = Event(), Event()
        def wait():
            with resources.ocr_execution_slot(stop.is_set, lambda value: waiting.set() if value else None) as admitted:
                return admitted
        with resources.ocr_execution_slot() as admitted, ThreadPoolExecutor(max_workers=1) as pool:
            self.assertTrue(admitted)
            active = resources._ocr_slot_active
            future = pool.submit(wait)
            self.assertTrue(waiting.wait(3))
            stop.set()
            self.assertFalse(future.result(timeout=3))
            self.assertIs(resources._ocr_slot_active, active)
            self.assertEqual(len(resources._ocr_slot_waiters), 0)

    def test_cpu_only_contexts_can_overlap(self):
        self.available.return_value = False
        barrier = Barrier(2)
        def work():
            with resources.ocr_execution_slot() as admitted:
                self.assertTrue(admitted)
                barrier.wait(timeout=3)
                self.assertIsNone(resources._ocr_slot_active)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(work) for _ in range(2)]
            for future in futures:
                future.result(timeout=5)

    def test_fault_while_waiting_releases_cpu_work_without_new_cuda_queries(self):
        waiting = Event()
        def wait():
            with resources.ocr_execution_slot(waiting_callback=lambda value: waiting.set() if value else None) as admitted:
                return admitted
        with resources.ocr_execution_slot(), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(wait)
            self.assertTrue(waiting.wait(3))
            self.available.reset_mock()
            resources.report_cuda_fault("CUDA error: illegal memory access")
            self.assertTrue(future.result(timeout=3))
            with resources.ocr_execution_slot() as admitted:
                self.assertTrue(admitted)
            self.available.assert_not_called()

    def test_unknown_availability_serializes_but_poisoning_bypasses_gate(self):
        self.available.side_effect = OSError("driver unavailable")
        with resources.ocr_execution_slot() as admitted:
            self.assertTrue(admitted)
            self.assertIsNotNone(resources._ocr_slot_active)
        self.available.side_effect = RuntimeError("CUDA error: device-side assert triggered")
        with resources.ocr_execution_slot() as admitted:
            self.assertTrue(admitted)
            self.assertIsNone(resources._ocr_slot_active)
            self.assertIsNotNone(resources.cuda_fault_reason())

    def test_exception_cancellation_and_callback_failure_do_not_leak_slots(self):
        with self.assertRaisesRegex(ValueError, "failed"):
            with resources.ocr_execution_slot():
                raise ValueError("failed")
        with resources.ocr_execution_slot(lambda: True) as admitted:
            self.assertFalse(admitted)
        def broken(value):
            raise ValueError("callback failed")
        def wait():
            with resources.ocr_execution_slot(waiting_callback=broken):
                self.fail("A failed wait callback must not start OCR")
        with resources.ocr_execution_slot(), ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(ValueError, "callback failed"):
                pool.submit(wait).result(timeout=3)
            self.assertEqual(len(resources._ocr_slot_waiters), 0)
        with resources.ocr_execution_slot() as admitted:
            self.assertTrue(admitted)
        self.assertIsNone(resources._ocr_slot_active)


if __name__ == "__main__":
    unittest.main()
