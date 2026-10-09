"""Kosmos failure contracts using generated images and offline model doubles."""

import importlib
import os
import sys
import unittest
import weakref
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.utils import gpu_resource_manager as resources, log_context, model_lock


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
        # Recovery tests isolate inference; R-14 owns detector-to-worker checks.
        self.enterContext(patch.object(self.kosmos, "_screen_preprocessed_pages_for_text", side_effect=lambda pages, stop=None: pages))
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.available = self.enterContext(patch.object(self.kosmos, "cuda_is_available", return_value=False))
        self.cache = self.enterContext(patch.object(self.kosmos, "cuda_empty_cache"))
        self.real_loader = self.kosmos._load_kosmos_model_and_processor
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
                cleanup.assert_called_once_with(self.model, self.processor, device="cpu")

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
        self.loader.return_value = (self.model, self.processor, "cuda", self.kosmos.float16)
        self.available.return_value = True
        self.model.to.side_effect = OSError("cleanup transfer failed")
        self.cache.side_effect = OSError("cache cleanup failed")
        self.ocr.side_effect = ValueError("original OCR failed")
        with self.assertRaisesRegex(RuntimeError, "original OCR failed") as caught:
            self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_already_cpu_failure_is_not_retried_and_fault_classification_is_retained(self):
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
                model = SimpleNamespace(text_model=SimpleNamespace(model=SimpleNamespace(embed_positions=embedding)), generate=lambda **kwargs: step("generate", resources.torch.tensor([[1, 1, 2]])))
                with patch.object(self.kosmos, "post_process_kosmos", side_effect=lambda *args: step("postprocess", self.success())), \
                     patch.object(self.kosmos, "apply_language_processing", side_effect=lambda *args: step("language", self.success())):
                    with self.assertRaises(ValueError) as caught:
                        self.kosmos._run_ocr_on_pil_image(Image.new("RGB", (12, 8)), model, processor, "cpu", None)
                self.assertIs(caught.exception, error)
        self.available.assert_not_called()
        self.cache.assert_not_called()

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
            worker = jobs.JobWorker("failed", input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", "failed"))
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
            self.assertFalse(os.path.exists(os.path.join(self.directory, "jobs", "failed.json")))

    def install_retry_doubles(self):
        """Use the actual cancellable loader, without retaining GPU objects in mocks."""
        self.refs, self.loads, self.attempts, self.model_cache_devices = [], [], [], []
        self.transfers = []
        self.failure_page = "1.1"
        self.failure_message = "CUDA out of memory"
        self.cancelled = False
        self.cpu_error = None

        class Model:
            def eval(model):
                return model

            def to(model, device):
                self.transfers.append((model.device, device))
                self.assertEqual(device, "cpu")
                return model

            def clear_cache(model):
                self.assertIs(model, self.refs[-2]())
                self.model_cache_devices.append(model.device)

        def make_model(*args, **kwargs):
            if kwargs["device_map"] == "cpu" and self.loads and self.loads[-1][0] == "cuda":
                self.assertTrue(all(ref() is None for ref in self.refs[-2:]))
            self.loads.append((kwargs["device_map"], kwargs["dtype"]))
            model = Model()
            model.device = kwargs["device_map"]
            model.past_key_values = None
            model.cycle = model
            self.refs.append(weakref.ref(model))
            return model

        def make_processor(*args, **kwargs):
            processor = Model()
            self.refs.append(weakref.ref(processor))
            return processor

        def choose(name, callback=None, *, force_cpu=False):
            if force_cpu or resources.cuda_fault_reason():
                return resources.select_model_device(name, callback, force_cpu=force_cpu)
            return "cuda", None

        def recognize(image, model, processor, device, dtype, language):
            page_id = log_context._page_id_var.get()
            self.attempts.append((page_id, device, dtype, language))
            if device == "cuda" and page_id == self.failure_page:
                raise RuntimeError(self.failure_message)
            if device == "cpu" and self.cpu_error:
                raise self.cpu_error
            return self.success()

        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", new=self.real_loader))
        self.enterContext(patch.object(self.kosmos, "select_model_device", new=choose))
        self.constructor = self.enterContext(patch.object(self.kosmos.Kosmos2_5ForConditionalGeneration, "from_pretrained", side_effect=make_model))
        self.enterContext(patch.object(self.kosmos.AutoProcessor, "from_pretrained", side_effect=make_processor))
        self.recognize = recognize
        self.enterContext(patch.object(self.kosmos, "_run_ocr_on_pil_image", new=recognize))

    def test_retry_all_modes_preserves_identity_language_boxes_and_diagnostics(self):
        self.install_retry_doubles()
        for entry in self.modes():
            self.loads.clear()
            self.attempts.clear()
            result = entry(self.path, self.directory, language="German", double_pages=True, selected_rotation=90)
            self.assertEqual(self.loads, [("cuda", self.kosmos.float16), ("cpu", self.kosmos.float32)])
            self.assertEqual([(p, d) for p, d, _, _ in self.attempts], [("1.1", "cuda"), ("1.1", "cpu"), ("1.2", "cpu")])
            self.assertTrue(all(language == "German" for _, _, _, language in self.attempts))
            self.assertEqual([page["page_id"] for page in result], ["1.1", "1.2"])
            self.assertEqual(result[0]["original_annotated"], self.success()["original_annotated"])
            self.assertEqual(result[0]["line_map"], [0])
            self.assertIsNone(result[0]["error"])
            event = result[0]["ocr_diagnostics"]["recovery_events"][0]
            self.assertEqual(event["kind"], "cpu_retry")
            self.assertIn("CUDA out of memory", event["reason"])
            self.assertEqual((event["device"], event["succeeded"]), ("cpu", True))
            self.assertNotIn("ocr_diagnostics", result[1])
            self.assertIsNone(log_context._page_id_var.get())

    def test_page_n_retry_preserves_prior_pages_and_periodic_cleanup_uses_cpu_model(self):
        self.install_retry_doubles()
        self.failure_page = "1.2"
        self.pages[:] = [{"page_id": f"1.{i}", "image_path": self.path} for i in range(1, 7)]
        for entry in self.modes():
            self.attempts.clear()
            self.model_cache_devices.clear()
            result = entry(self.path, self.directory)
            self.assertEqual([page["page_id"] for page in result], [f"1.{i}" for i in range(1, 7)])
            self.assertEqual([device for _, device, _, _ in self.attempts], ["cuda", "cuda"] + ["cpu"] * 5)
            self.assertNotIn("ocr_diagnostics", result[0])
            self.assertEqual(result[1]["ocr_diagnostics"]["status"], "processed")
            self.assertNotIn("ocr_diagnostics", result[-1])
            if entry != self.kosmos.run_kosmos_single_image:
                self.assertIn("cpu", self.model_cache_devices)

    def test_failed_cpu_retry_has_both_reasons_and_no_third_attempt(self):
        self.install_retry_doubles()
        self.cpu_error = ValueError("CPU generation failed")
        for entry in self.modes():
            self.attempts.clear()
            with self.assertRaisesRegex(RuntimeError, "page 1/2 page_id=1.1.*CUDA out of memory.*CPU retry failed.*CPU generation failed") as caught:
                entry(self.path, self.directory)
            self.assertIs(caught.exception.__cause__.__cause__, self.cpu_error)
            self.assertEqual(len(self.attempts), 2)
            self.assertIsNone(resources.cuda_fault_reason())

    def test_oom_is_job_local_but_context_poison_keeps_future_jobs_on_cpu(self):
        self.install_retry_doubles()
        self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertIsNone(resources.cuda_fault_reason())
        self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertEqual([device for device, _ in self.loads], ["cuda", "cpu", "cuda", "cpu"])
        self.failure_message = "CUDA error: illegal memory access"
        self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.available.reset_mock()
        self.cache.reset_mock()
        self.attempts.clear()
        self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertEqual([device for _, device, _, _ in self.attempts], ["cpu", "cpu"])
        self.available.assert_not_called()
        self.cache.assert_not_called()
        self.assertEqual(self.transfers, [])

    def test_poisoned_retry_never_queries_transfers_or_cleans_cuda(self):
        self.install_retry_doubles()
        self.failure_message = "CUDA error: device-side assert triggered"
        self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.available.assert_not_called()
        self.cache.assert_not_called()

    def test_retry_cancellation_before_reload(self):
        self.install_retry_doubles()
        def cancel_on_failure(*args):
            self.cancelled = True
            return self.recognize(*args)
        with patch.object(self.kosmos, "_run_ocr_on_pil_image", new=cancel_on_failure):
            self.assertIsNone(self.kosmos.run_kosmos_pdf(self.path, self.directory, should_stop_check=lambda: self.cancelled))
        self.assertEqual(len(self.loads), 1)

    def test_forced_cpu_loader_bypasses_preflight_cuda_queries_and_retains_scoped_notice(self):
        self.install_retry_doubles()
        notices = []
        with resources.cpu_fallback_notifications(lambda *args: notices.append(args)), \
             patch.object(resources.torch.cuda, "is_available") as available, \
             patch.object(resources.torch.cuda, "mem_get_info") as memory, \
             patch.object(resources.torch.cuda, "get_device_capability") as capability, \
             patch.object(resources.torch.cuda, "get_arch_list") as architectures:
            model, processor, device, dtype = self.real_loader(force_cpu=True)
        self.assertEqual((device, dtype), ("cpu", self.kosmos.float32))
        self.assertEqual(notices[0][0], "kosmos-2.5")
        self.assertIn("Forced CPU", notices[0][1])
        for query in (available, memory, capability, architectures):
            query.assert_not_called()

    def test_later_cpu_page_failure_is_not_retried_again(self):
        self.install_retry_doubles()
        def fail_later(*args):
            if args[3] == "cpu" and log_context._page_id_var.get() == "1.2":
                raise RuntimeError("CUDA out of memory from CPU backend")
            return self.recognize(*args)
        with patch.object(self.kosmos, "_run_ocr_on_pil_image", new=fail_later):
            with self.assertRaisesRegex(RuntimeError, "page 2/2 page_id=1.2.*CPU backend"):
                self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertEqual([device for device, _ in self.loads], ["cuda", "cpu"])

    def test_retry_lock_wait_can_be_cancelled(self):
        self.install_retry_doubles()
        checks = 0
        def stop():
            nonlocal checks
            if self.kosmos._model_load_lock.locked():
                checks += 1
            return checks >= 3
        def fail_and_hold(*args):
            self.kosmos._model_load_lock.acquire()
            return self.recognize(*args)
        try:
            with patch.object(self.kosmos, "_run_ocr_on_pil_image", new=fail_and_hold), \
                 patch.object(model_lock, "_MODEL_LOAD_LOCK_POLL_INTERVAL", 0.001):
                self.assertIsNone(self.kosmos.run_kosmos_pdf(self.path, self.directory, should_stop_check=stop))
        finally:
            if self.kosmos._model_load_lock.locked():
                self.kosmos._model_load_lock.release()
        self.assertEqual(len(self.loads), 1)
        self.assertGreaterEqual(checks, 3)

    def test_retry_cancellation_after_cpu_load_and_during_cpu_generation(self):
        self.install_retry_doubles()
        self.assertIsNone(self.kosmos.run_kosmos_pdf(self.path, self.directory, should_stop_check=lambda: len(self.loads) >= 2))
        self.assertEqual(len(self.attempts), 1)
        self.loads.clear()
        self.attempts.clear()
        def cancel_on_cpu(*args):
            if args[3] == "cpu":
                self.cancelled = True
            return self.recognize(*args)
        with patch.object(self.kosmos, "_run_ocr_on_pil_image", new=cancel_on_cpu):
            self.assertIsNone(self.kosmos.run_kosmos_pdf(self.path, self.directory, should_stop_check=lambda: self.cancelled))
        self.assertEqual(len(self.attempts), 2)

    def test_initial_load_failure_remains_fail_fast_and_unlocks(self):
        self.install_retry_doubles()
        self.constructor.side_effect = RuntimeError("CUDA out of memory during initial load")
        with self.assertRaisesRegex(RuntimeError, "initial load"):
            self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertEqual(self.constructor.call_count, 1)
        self.assertFalse(self.kosmos._model_load_lock.locked())
        self.assertEqual(self.attempts, [])

    def test_cpu_reload_failure_is_contextual_and_unlocks(self):
        self.install_retry_doubles()
        construct = self.constructor.side_effect
        def fail_cpu(*args, **kwargs):
            if kwargs["device_map"] == "cpu":
                raise OSError("CPU weights failed to load")
            return construct(*args, **kwargs)
        self.constructor.side_effect = fail_cpu
        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory.*CPU retry failed.*CPU weights failed"):
            self.kosmos.run_kosmos_pdf(self.path, self.directory)
        self.assertFalse(self.kosmos._model_load_lock.locked())

    def test_real_worker_saves_recovery_event_and_scoped_cpu_notice(self):
        self.install_retry_doubles()
        from PySide6.QtWidgets import QApplication
        from app.models.job_result import load_job
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        for input_type in ("single_image", "folder", "pdf"):
            worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
            failed, completed, notices = [], [], []
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(lambda *args: completed.append(args))
            worker.cpu_fallback.connect(lambda *args: notices.append(args))
            worker.run()
            self.assertEqual(failed, [])
            self.assertEqual(len(completed), 1)
            self.assertTrue(notices)
            saved = load_job(os.path.join(self.directory, "jobs", f"{input_type}.json"))
            self.assertEqual(saved["pages"][0]["ocr_diagnostics"]["recovery_events"][0]["kind"], "cpu_retry")
            self.assertNotIn("recovery_events", saved["pages"][1]["ocr_diagnostics"])
            self.assertEqual(saved["pages"][0]["line_map"], [0])
            self.assertEqual(saved["ocr_diagnostics"]["cpu_fallbacks"][0]["model"], "kosmos-2.5")

    def test_real_worker_failed_retry_never_saves_partial_pages(self):
        self.install_retry_doubles()
        self.failure_page = "1.2"
        self.cpu_error = ValueError("CPU retry failed")
        from PySide6.QtWidgets import QApplication
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        for input_type in ("single_image", "folder", "pdf"):
            worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
            failed, completed = [], []
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(lambda *args: completed.append(args))
            with patch.object(jobs, "save_job") as save:
                worker.run()
            self.assertEqual(len(failed), 1)
            self.assertEqual(completed, [])
            self.assertIn("page_id=1.2", failed[0][1])
            save.assert_not_called()

    def generation_fixture(self, *, context=8, input_len=2, last_token=2, at_cap=True, eos=2):
        """Actual CPU tensors through encoding/transfer/generation/decode boundaries."""
        torch = resources.torch
        self.input_ids = torch.ones((1, input_len), dtype=torch.int64)
        self.generation_inputs = {
            "height": 8, "width": 12, "input_ids": self.input_ids,
            "flattened_patches": torch.ones((1, 2, 3), dtype=torch.float32),
            "extra_float": torch.ones((1, 2), dtype=torch.float64),
            "bfloat_pixels": torch.ones((1, 2), dtype=torch.bfloat16),
            "attention_mask": torch.ones((1, input_len), dtype=torch.int64),
            "optional": None,
        }
        self.native_processor = Mock(side_effect=lambda **kwargs: dict(self.generation_inputs))
        self.native_processor.batch_decode.return_value = ["recognized"]
        self.embedding = SimpleNamespace(padding_idx=0, offset=2, embedding_dim=4,
                                         weights=SimpleNamespace(size=lambda axis: 10000), make_weights=Mock())
        def generate(**kwargs):
            count = kwargs["max_new_tokens"] if at_cap else max(0, kwargs["max_new_tokens"] - 1)
            result = torch.ones((1, input_len + count), dtype=torch.int64)
            result[0, -1] = last_token
            return result
        self.native_model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=context, eos_token_id=eos)),
                                             generation_config=SimpleNamespace(eos_token_id=eos),
                                             text_model=SimpleNamespace(model=SimpleNamespace(embed_positions=self.embedding)),
                                             generate=Mock(side_effect=generate))
        self.post = self.enterContext(patch.object(self.kosmos, "post_process_kosmos", return_value=self.success()))
        self.language = self.enterContext(patch.object(self.kosmos, "apply_language_processing", side_effect=lambda result, language: result))
        self.loader.return_value = (self.native_model, self.native_processor, "cpu", self.kosmos.float32)
        self.enterContext(patch.object(self.kosmos, "_run_ocr_on_pil_image", new=self.real_inference))

    def native_page(self, dtype=None):
        with Image.new("RGB", (12, 8)) as image:
            return self.real_inference(image, self.native_model, self.native_processor, "cpu", dtype or self.kosmos.float32, "German")

    def test_generation_budget_uses_actual_nested_context_and_one_token_headroom(self):
        self.generation_fixture(context=8, input_len=2)
        self.native_page()
        self.assertEqual(self.native_model.generate.call_args.kwargs["max_new_tokens"], 5)
        self.assertEqual(self.language.call_args.args[1], "German")

    def test_config_context_variants_and_fallback(self):
        tokens = resources.torch.ones((1, 2), dtype=resources.torch.int64)
        cases = [(None, 4096), ({}, 4096), ({"max_position_embeddings": 20}, 20),
                 ({"text_config": {"max_position_embeddings": 10}, "max_position_embeddings": 20}, 10),
                 (SimpleNamespace(text_config=SimpleNamespace(), max_position_embeddings=12), 12)]
        for config, limit in cases:
            model = SimpleNamespace(config=config)
            self.assertEqual(self.kosmos._kosmos_generation_budget(model, tokens), (2, limit, limit - 3))
        from transformers import Kosmos2_5Config
        self.assertEqual(self.kosmos._kosmos_generation_budget(SimpleNamespace(config=Kosmos2_5Config()), tokens), (2, 4096, 4093))

    def test_invalid_context_limits_fail_instead_of_inventing_a_budget(self):
        self.generation_fixture()
        for limit in (0, -1, True, 8.5, "8", float("inf")):
            self.native_model.config.text_config.max_position_embeddings = limit
            with self.assertRaisesRegex(ValueError, "positive integer"):
                self.native_page()
        self.native_model.generate.assert_not_called()

    def test_exhausted_context_does_not_generate_or_decode(self):
        self.generation_fixture(context=3, input_len=2)
        with self.assertRaisesRegex(RuntimeError, "Input sequence too long.*input_len=2.*max_positions=3"):
            self.native_page()
        self.native_model.generate.assert_not_called()
        self.native_processor.batch_decode.assert_not_called()
        for dtype in (resources.torch.float32, resources.torch.complex64, resources.torch.bool):
            self.generation_inputs["input_ids"] = resources.torch.ones((1, 2), dtype=dtype)
            with self.assertRaisesRegex(ValueError, "integer tokens"):
                self.native_page()

    def test_single_remaining_generation_token_keeps_source_exhaustion_guard(self):
        self.generation_fixture(context=4, input_len=2)
        with self.assertRaisesRegex(RuntimeError, "Input sequence too long"):
            self.native_page()
        self.native_model.generate.assert_not_called()

    def test_terminal_eos_at_cap_is_complete(self):
        self.generation_fixture(last_token=2)
        self.assertEqual(self.native_page()["original_annotated"], self.success()["original_annotated"])
        self.native_processor.batch_decode.assert_called_once()

    def test_hit_cap_without_eos_fails_before_decode_or_postprocessing(self):
        self.generation_fixture(last_token=9)
        with self.assertRaisesRegex(RuntimeError, "likely truncated.*generated_new_tokens=5.*max_new_tokens=5.*input_len=2.*max_positions=8"):
            self.native_page()
        self.native_processor.batch_decode.assert_not_called()
        self.post.assert_not_called()
        self.language.assert_not_called()
        self.assertIsNone(resources.cuda_fault_reason())

    def test_unknown_eos_at_cap_is_not_silently_accepted(self):
        self.generation_fixture(eos=None)
        with self.assertRaisesRegex(RuntimeError, "eos_ids=unknown"):
            self.native_page()

    def test_below_cap_keeps_source_nontruncation_policy(self):
        self.generation_fixture(eos=None, last_token=9, at_cap=False)
        self.native_page()
        self.native_processor.batch_decode.assert_called_once()

    def test_effective_generation_eos_overrides_model_eos_and_supports_multiple_ids(self):
        self.generation_fixture(last_token=3, eos=3)
        self.native_model.generation_config.eos_token_id = [2, 4]
        with self.assertRaisesRegex(RuntimeError, "likely truncated"):
            self.native_page()
        self.native_model.generation_config.eos_token_id = [2, 3]
        self.native_page()
        self.native_model.generation_config = None
        self.assertEqual(self.kosmos._get_eos_token_ids(self.native_model), {3})
        self.native_model.config = {"eos_token_id": 7}
        self.assertEqual(self.kosmos._get_eos_token_ids(self.native_model), {7})
        self.native_model.generation_config = {"eos_token_id": [True, -1, "3", 2.5]}
        self.assertEqual(self.kosmos._get_eos_token_ids(self.native_model), set())

    def test_dtype_conversion_preserves_integer_tokens_masks_and_casts_all_floats(self):
        self.generation_fixture()
        self.native_page(dtype=self.kosmos.float16)
        inputs = self.native_model.generate.call_args.kwargs
        self.assertEqual(inputs["input_ids"].dtype, resources.torch.int64)
        self.assertEqual(inputs["attention_mask"].dtype, resources.torch.int64)
        self.assertEqual(inputs["flattened_patches"].dtype, self.kosmos.float16)
        self.assertEqual(inputs["extra_float"].dtype, self.kosmos.float16)
        self.assertEqual(inputs["bfloat_pixels"].dtype, self.kosmos.float16)
        self.assertIsNone(inputs["optional"])
        self.available.assert_not_called()
        self.cache.assert_not_called()

    def test_position_embedding_workaround_uses_bounded_budget(self):
        self.generation_fixture(context=10)
        self.embedding.weights.size = lambda axis: 3
        self.native_page()
        self.embedding.make_weights.assert_called_once_with(12, 4, 0)

    def test_structured_generation_outputs_are_checked_and_decoded(self):
        self.generation_fixture()
        self.native_model.generate.side_effect = None
        sequences = resources.torch.tensor([[1, 1, 3, 2]])
        self.native_model.generate.return_value = SimpleNamespace(sequences=sequences)
        self.native_page()
        self.assertIs(self.native_processor.batch_decode.call_args.args[0], sequences)

    def test_malformed_generated_tokens_cannot_bypass_truncation_checks(self):
        self.generation_fixture()
        self.native_model.generate.side_effect = None
        for tokens in (resources.torch.ones(3, dtype=resources.torch.int64),
                       resources.torch.ones((1, 1), dtype=resources.torch.int64),
                       resources.torch.ones((1, 7), dtype=resources.torch.float32),
                       resources.torch.ones((1, 4), dtype=resources.torch.bool),
                       resources.torch.ones((1, 4), dtype=resources.torch.complex64)):
            self.native_model.generate.return_value = tokens
            with self.assertRaises(ValueError):
                self.native_page()
        self.native_processor.batch_decode.assert_not_called()

    def test_truncation_all_modes_fails_current_page_without_cpu_retry(self):
        self.enterContext(patch.dict(os.environ, {"TEXTUM_KOSMOS_TRUNCATION_RECOVERY": "0"}))
        self.generation_fixture(last_token=9)
        for entry in self.modes():
            self.loader.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "page 1/2 page_id=1.1.*likely truncated"):
                entry(self.path, self.directory)
            self.loader.assert_called_once()  # Truncation is not CUDA failure.

    def test_truncated_second_page_actual_workers_fail_without_partial_save(self):
        self.enterContext(patch.dict(os.environ, {"TEXTUM_KOSMOS_TRUNCATION_RECOVERY": "0"}))
        self.generation_fixture()
        generate = self.native_model.generate.side_effect
        def fail_second(**kwargs):
            output = generate(**kwargs)
            if log_context._page_id_var.get() == "1.2":
                output[0, -1] = 9
            return output
        self.native_model.generate.side_effect = fail_second
        from PySide6.QtWidgets import QApplication
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        for input_type in ("single_image", "folder", "pdf"):
            worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
            failed, complete = [], []
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(lambda *args: complete.append(args))
            with patch.object(jobs, "save_job") as save:
                worker.run()
            self.assertEqual(len(failed), 1)
            self.assertIn("page 2/2 page_id=1.2", failed[0][1])
            self.assertEqual(complete, [])
            save.assert_not_called()

    def test_actual_tensor_generation_recovers_full_page_cap_with_crops(self):
        self.enterContext(patch.dict(os.environ, {"TEXTUM_KOSMOS_TRUNCATION_RECOVERY": "1",
            "TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK": "0", "TEXTUM_REQUIRE_FULL_RESULTS": "1"}))
        self.generation_fixture()
        generate = self.native_model.generate.side_effect
        def recognize(**kwargs):
            output = generate(**kwargs)
            if self.native_model.generate.call_count == 1:
                output[0, -1] = 9
            return output
        self.native_model.generate.side_effect = recognize
        self.post.return_value = {"lines": ["raw"], "original_annotated": [
            {"line_id": 0, "text": "raw", "bbox": [0, 0, 12, 3]}]}
        for entry in self.modes():
            self.native_model.generate.reset_mock()
            result = entry(self.path, self.directory, language="German")
            self.assertEqual(self.native_model.generate.call_count, 4)
            self.assertEqual(result[0]["lines"], ["raw", "raw"])
            self.assertEqual(result[0]["original_annotated"][1]["bbox"], [0, 4, 12, 7])
            self.assertEqual(result[0]["ocr_diagnostics"]["tile_strategy"]["tiles"], 2)
            self.assertNotIn("ocr_diagnostics", result[1])
            self.assertEqual(self.language.call_args.args[1], "German")


    def test_actual_markdown_generation_cap_is_flagged_and_bypasses_region_parser(self):
        self.generation_fixture()
        self.native_processor.batch_decode.return_value = ["<md>\nsummary text\n\nsecond line"]
        generate = self.native_model.generate.side_effect
        for truncated in (False, True):
            def recognize(**kwargs):
                output = generate(**kwargs)
                if truncated:
                    output[0, -1] = 9
                return output
            self.native_model.generate.side_effect = recognize
            with Image.new("RGB", (12, 8)) as image:
                result = self.real_inference(image, self.native_model, self.native_processor, "cpu", self.kosmos.float32,
                    "German", prompt=self.kosmos._KOSMOS_MD_PROMPT)
            self.assertEqual(result["lines"], ["summary text", "second line"])
            self.assertEqual(result["original_annotated"], [])
            self.assertEqual(result["line_map"], [None, None])
            self.assertEqual(result["ocr_diagnostics"]["truncated"], truncated)
            self.assertEqual(result["ocr_diagnostics"]["output_kind"], "partial" if truncated else "summary")
            self.assertEqual(self.native_processor.call_args.kwargs["text"], self.kosmos._KOSMOS_MD_PROMPT)
            self.assertEqual(self.language.call_args.args[1], "German")
        self.post.assert_not_called()


class KosmosTilingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kosmos = importlib.import_module("app.modules.kosmos")

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-kosmos-tiles-"))
        self.path = os.path.join(self.directory, "generated.png")
        with Image.new("RGB", (120, 120), "white") as image:
            image.save(self.path)
        self.model, self.processor = Mock(), Mock()
        self.enterContext(patch.object(self.kosmos, "_screen_preprocessed_pages_for_text", side_effect=lambda pages, stop=None: pages))
        self.enterContext(patch.dict(os.environ, {"TEXTUM_KOSMOS_TRUNCATION_RECOVERY": "1",
            "TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK": "0", "TEXTUM_REQUIRE_FULL_RESULTS": "1"}))
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.ocr = self.enterContext(patch.object(self.kosmos, "_run_ocr_on_pil_image", return_value=self.regional()))

    def truncation(self):
        return RuntimeError("Kosmos generation likely truncated before completion: cap hit")

    def regional(self, text="raw", bbox=None):
        return {"lines": [f"=={text}=="], "original_annotated": [
            {"text": text, "bbox": bbox or [1, 2, 10, 7], "line_id": 0}]}

    def recover(self, stop=None):
        return self.kosmos._run_ocr_on_image_path_with_truncation_recovery(
            self.path, self.model, self.processor, "cpu", self.kosmos.float32,
            "German", str(self.truncation()), stop)

    def page(self, stop=None):
        return self.kosmos._run_kosmos_page({"image_path": self.path, "page_id": "1.1"},
            self.model, self.processor, "cpu", self.kosmos.float32, "German", 1, 1, stop)

    def test_every_source_strategy_order_and_early_success(self):
        strategies = [(axis, count) for axis in ("horizontal", "vertical") for count in (2, 4, 8, 12)]
        for successful in range(len(strategies)):
            attempts = []
            def attempt(*args, **kwargs):
                attempts.append((kwargs["tile_axis"], kwargs["tile_count"]))
                if len(attempts) <= successful:
                    raise self.truncation()
                return self.regional()
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=attempt):
                result = self.recover()
            self.assertEqual(attempts, strategies[:successful + 1])
            diagnostics = result["ocr_diagnostics"]
            self.assertEqual((diagnostics["tile_strategy"]["axis"], diagnostics["tile_strategy"]["tiles"]), strategies[successful])
            self.assertTrue(diagnostics["tile_strategy"]["adaptive_attempts"])
            self.assertEqual(diagnostics["recovery_events"][0]["kind"], "tiling")
            self.assertNotIn("error", diagnostics)

    def test_real_crops_dimensions_offsets_and_language_for_all_strategies(self):
        for axis in ("horizontal", "vertical"):
            for count in (2, 4, 8, 12):
                captured = []
                def recognize(image, *args):
                    captured.append((image, image.size))
                    self.assertEqual(args[-1], "German")
                    return self.regional()
                self.ocr.side_effect = recognize
                result = self.kosmos._run_ocr_on_image_path_with_tiling(
                    self.path, self.model, self.processor, "cpu", None, "German", tile_axis=axis, tile_count=count)
                self.assertEqual(len(captured), count)
                self.assertEqual(len(result["lines"]), count)
                self.assertEqual(result["line_map"], list(range(count)))
                span = 120 // count
                for index, annotation in enumerate(result["original_annotated"]):
                    start = max(0, index * span - (3 if index else 0))
                    expected = [1, start + 2, 10, start + 7] if axis == "horizontal" else [start + 1, 2, start + 10, 7]
                    self.assertEqual(annotation["bbox"], expected)
                    self.assertEqual(annotation["text"], "raw")
                    self.assertTrue(all(0 <= coordinate <= 120 for coordinate in annotation["bbox"]))
                for image, size in captured:
                    with self.assertRaises(ValueError):
                        image.getpixel((0, 0))

    def test_overlap_dedupe_preserves_columns_same_tile_repeats_and_regionless_text(self):
        first = {"lines": ["==same==", "same again"], "original_annotated": [
            {"line_id": 0, "text": "same", "bbox": [1, 48, 20, 55]},
            {"line_id": 1, "text": "same", "bbox": [60, 48, 80, 55]}]}
        second = self.regional("same", [1, 1, 20, 8])
        raw = {"lines": ["unlocalized", "unlocalized"], "original_annotated": []}
        result = self.kosmos._merge_kosmos_tile_results([(first, (0, 0)), (second, (0, 47)), (raw, (0, 80))])
        self.assertEqual(result["lines"], ["==same==", "same again", "unlocalized", "unlocalized"])
        self.assertEqual(result["line_map"], [0, 1, None, None])
        self.assertEqual(len(result["original_annotated"]), 2)
        self.assertEqual(first["original_annotated"][1]["line_id"], 1)
        result = self.kosmos._merge_kosmos_tile_results([(self.regional(), (0, 50)), (raw, (0, 0))])
        self.assertEqual(result["line_map"], [None, None, 0])
        self.assertEqual(result["lines"], ["unlocalized", "unlocalized", "==raw=="])

    def test_no_text_only_or_same_y_dedupe(self):
        result = self.kosmos._merge_kosmos_tile_results([
            (self.regional("repeat"), (0, 0)), (self.regional("repeat"), (40, 0)),
            (self.regional("repeat"), (0, 20))])
        self.assertEqual(len(result["lines"]), 3)

    def test_default_enabled_and_disable_flags_fail_before_crops(self):
        self.ocr.side_effect = self.truncation()
        for flag in ("0", "false", "off"):
            with patch.dict(os.environ, {"TEXTUM_KOSMOS_TRUNCATION_RECOVERY": flag}), \
                 patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling") as tiles:
                with self.assertRaisesRegex(RuntimeError, "page_id=1.1.*likely truncated"):
                    self.page()
                tiles.assert_not_called()
        with patch.dict(os.environ):
            os.environ.pop("TEXTUM_KOSMOS_TRUNCATION_RECOVERY", None)
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", return_value=self.regional()) as tiles:
                self.assertEqual(self.page()["ocr_diagnostics"]["tile_strategy"]["tiles"], 2)
                tiles.assert_called_once()

    def test_only_generation_guard_errors_trigger_recovery(self):
        for error in (ValueError("likely truncated"), RuntimeError("decoder failed"),
                      RuntimeError("CUDA out of memory"), RuntimeError("unrelated likely truncated")):
            self.ocr.side_effect = error
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling") as tiles:
                with self.assertRaises(RuntimeError):
                    self.page()
                tiles.assert_not_called()
        self.ocr.side_effect = RuntimeError("Input sequence too long for Kosmos context window: exhausted")
        with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", return_value=self.regional()):
            self.assertEqual(self.page()["ocr_diagnostics"]["recovery_events"][0]["kind"], "tiling")

    def test_unrelated_crop_failure_stops_without_other_strategies(self):
        for error in (OSError("decode failed"), RuntimeError("CUDA out of memory"), ValueError("bad box")):
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=error) as tiles:
                with self.assertRaises(type(error)) as caught:
                    self.recover()
                self.assertIs(caught.exception, error)
                self.assertEqual(tiles.call_count, 1)

    def test_persistent_truncation_exhausts_strategies_and_raises_last_error(self):
        error = self.truncation()
        with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=error) as tiles:
            with self.assertRaises(RuntimeError) as caught:
                self.recover()
            self.assertIs(caught.exception, error)
            self.assertEqual(tiles.call_count, 8)

    def test_cancel_before_between_and_after_last_crop_discards_attempt(self):
        for after in (0, 1, 2):
            self.ocr.reset_mock()
            self.ocr.side_effect = [self.truncation(), self.regional(), self.regional()]
            result = self.page(lambda: self.ocr.call_count >= after + 1)
            self.assertIsNone(result)
            self.assertEqual(self.ocr.call_count, after + 1)
            self.assertIsNone(log_context._page_id_var.get())
        with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling") as tiles:
            with self.assertRaises(self.kosmos._KosmosCancelled):
                self.recover(lambda: True)
            tiles.assert_not_called()

    def test_invalid_strategy_box_and_mapping_fail_not_silently_drop_text(self):
        for kwargs in ({"tile_axis": "diagonal"}, {"tile_count": True}, {"tile_count": 1},
                       {"tile_count": 121}, {"overlap_ratio": float("nan")}):
            with self.assertRaises(ValueError):
                self.kosmos._run_ocr_on_image_path_with_tiling(self.path, self.model, self.processor, "cpu", None, **kwargs)
        self.ocr.return_value = self.regional(bbox=[1, 2, 200, 7])
        with self.assertRaisesRegex(ValueError, "outside"):
            self.recover()
        with self.assertRaisesRegex(ValueError, "line_map"):
            self.kosmos._merge_kosmos_tile_results([({**self.regional(), "line_map": [8]}, (0, 0))])

    def test_tiny_images_skip_impossible_strategies_and_cover_axis(self):
        with Image.new("RGB", (3, 3)) as image:
            image.save(self.path)
        self.ocr.return_value = {"lines": ["text"], "original_annotated": []}
        result = self.recover()
        self.assertEqual(result["lines"], ["text", "text"])
        self.assertEqual(result["line_map"], [None, None])
        self.ocr.side_effect = self.truncation()
        with self.assertRaises(RuntimeError):
            self.recover()
        # Two valid axes, each stopping at its first truncated crop.
        self.assertEqual(self.ocr.call_count, 4)

    def test_real_workers_persist_mixed_maps_and_strategy_all_modes(self):
        from PySide6.QtWidgets import QApplication
        from app.models.job_result import load_job
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(self.model, self.processor, "cpu", self.kosmos.float32)))
        self.enterContext(patch.object(self.kosmos, "add_page_identifiers", return_value=[{"page_id": "1", "image_path": self.path}]))
        for name in ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file"):
            self.enterContext(patch.object(self.kosmos, name, return_value=[self.path]))
        for input_type in ("single_image", "folder", "pdf"):
            self.ocr.side_effect = [self.truncation(), {"lines": ["unlocalized"], "original_annotated": []}, self.regional()]
            worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
            failed, completed = [], []
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(lambda *args: completed.append(args))
            worker.run()
            self.assertEqual(failed, [])
            self.assertEqual(len(completed), 1)
            page = load_job(os.path.join(self.directory, "jobs", f"{input_type}.json"))["pages"][0]
            self.assertEqual(page["line_map"], [None, 0])
            self.assertEqual(page["lines"], ["unlocalized", "==raw=="])
            self.assertEqual(page["original_annotated"][0]["bbox"], [1, 59, 10, 64])
            self.assertEqual(page["ocr_diagnostics"]["tile_strategy"]["tiles"], 2)

    def test_cpu_retry_and_tiling_keep_both_events(self):
        owner = self.kosmos._KosmosJobModel(None)
        owner.model, owner.processor, owner.device, owner.dtype = self.model, self.processor, "cuda", self.kosmos.float16
        def load(*, force_cpu=False):
            self.assertTrue(force_cpu)
            owner.model, owner.processor, owner.device, owner.dtype = self.model, self.processor, "cpu", self.kosmos.float32
            return True
        self.ocr.side_effect = [RuntimeError("CUDA out of memory"), self.truncation(), self.regional(), self.regional()]
        with patch.object(owner, "load", side_effect=load), patch.object(self.kosmos, "safe_cuda_cleanup"):
            result = owner.page({"page_id": "1", "image_path": self.path}, "German", 1, 1)
        diagnostics = result["ocr_diagnostics"]
        self.assertEqual([event["kind"] for event in diagnostics["recovery_events"]], ["cpu_retry", "tiling"])
        self.assertEqual(diagnostics["tile_strategy"]["tiles"], 2)
        self.assertTrue(all(event["device"] == "cpu" for event in diagnostics["recovery_events"]))

    def test_fault_in_gpu_crop_restarts_full_page_on_cpu(self):
        owner = self.kosmos._KosmosJobModel(None)
        owner.model, owner.processor, owner.device, owner.dtype = self.model, self.processor, "cuda", self.kosmos.float16
        def load(*, force_cpu=False):
            owner.model, owner.processor, owner.device, owner.dtype = self.model, self.processor, "cpu", self.kosmos.float32
            return True
        captured = []
        outputs = iter([self.truncation(), RuntimeError("CUDA out of memory"), self.regional()])
        def recognize(image, *args):
            captured.append((args[2], image.size))
            result = next(outputs)
            if isinstance(result, Exception):
                raise result
            return result
        self.ocr.side_effect = recognize
        with patch.object(owner, "load", side_effect=load), patch.object(self.kosmos, "safe_cuda_cleanup"):
            result = owner.page({"page_id": "1", "image_path": self.path}, "Unset", 1, 1)
        self.assertEqual(captured, [("cuda", (120, 120)), ("cuda", (120, 63)), ("cpu", (120, 120))])
        self.assertEqual([event["kind"] for event in result["ocr_diagnostics"]["recovery_events"]], ["cpu_retry"])

    def test_uneven_tiny_crop_boundaries_preserve_every_pixel(self):
        for axis in ("horizontal", "vertical"):
            image = Image.new("RGB", (13, 13))
            for x in range(13):
                for y in range(13):
                    image.putpixel((x, y), (x if axis == "vertical" else y, 0, 0))
            image.save(self.path)
            image.close()
            for count in (2, 4, 8, 12):
                pixels = []
                def recognize(crop, *args):
                    pixels.extend(pixel[0] for pixel in crop.getdata())
                    return {"lines": ["raw"], "original_annotated": []}
                self.ocr.side_effect = recognize
                self.kosmos._run_ocr_on_image_path_with_tiling(self.path, self.model, self.processor, "cpu", None,
                    tile_axis=axis, tile_count=count, overlap_ratio=0)
                self.assertEqual(set(pixels), set(range(13)))
                self.assertEqual(len(pixels), 13 * 13)

    def test_failed_crop_is_closed_and_no_partial_merge(self):
        images = []
        def recognize(crop, *args):
            images.append(crop)
            if len(images) == 2:
                raise OSError("second crop failed")
            return self.regional()
        self.ocr.side_effect = recognize
        with patch.object(self.kosmos, "_merge_kosmos_tile_results") as merge:
            with self.assertRaisesRegex(OSError, "second crop failed"):
                self.recover()
            merge.assert_not_called()
        self.assertEqual(len(images), 2)
        for image in images:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_enabled_recovery_workers_never_save_failed_or_cancelled_attempts(self):
        from PySide6.QtWidgets import QApplication
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(self.model, self.processor, "cpu", self.kosmos.float32)))
        self.enterContext(patch.object(self.kosmos, "add_page_identifiers", return_value=[{"page_id": "1", "image_path": self.path}]))
        for name in ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file"):
            self.enterContext(patch.object(self.kosmos, name, return_value=[self.path]))
        for input_type in ("single_image", "folder", "pdf"):
            for outcome in ("exhausted", "cancelled"):
                worker = jobs.JobWorker(input_type, input_type, self.path, os.path.join(self.directory, "jobs"), os.path.join(self.directory, "processed_images", input_type))
                failed, completed, captured = [], [], []
                worker.failed.connect(lambda *args: failed.append(args))
                worker.completed.connect(lambda *args: completed.append(args))
                def recognize(image, *args):
                    captured.append(image)
                    if outcome == "exhausted" or len(captured) == 1:
                        raise self.truncation()
                    worker.stop()
                    return self.regional()
                self.ocr.side_effect = recognize
                with patch.object(jobs, "save_job") as save:
                    worker.run()
                    save.assert_not_called()
                # Existing worker lifecycle emits completed on cancellation;
                # controller preserves cancelled status and no result is saved.
                self.assertEqual(len(completed), 0 if outcome == "exhausted" else 1)
                self.assertEqual(len(failed), 1 if outcome == "exhausted" else 0)
                self.assertEqual(len(captured), 9 if outcome == "exhausted" else 2)
                self.assertFalse(os.path.exists(os.path.join(self.directory, "jobs", f"{input_type}.json")))


class KosmosMarkdownTests(unittest.TestCase):
    setUpClass = KosmosTilingTests.__dict__["setUpClass"]
    regional = KosmosTilingTests.regional
    truncation = KosmosTilingTests.truncation
    page = KosmosTilingTests.page

    def setUp(self):
        KosmosTilingTests.setUp(self)
        self.enterContext(patch.dict(os.environ, {
            "TEXTUM_KOSMOS_TRUNCATION_RECOVERY": "1", "TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK": "1",
            "TEXTUM_REQUIRE_FULL_RESULTS": "0"}))

    def summary(self, truncated=False):
        return {"lines": ["summary text"], "original_annotated": [], "line_map": [None],
                "ocr_diagnostics": {"engine": "kosmos-2.5", "status": "processed",
                    "output_kind": "partial" if truncated else "summary", "truncated": truncated}}

    def md(self, stop=None):
        return self.kosmos._run_md_fallback_on_image_path(self.path, self.model, self.processor,
            "cpu", self.kosmos.float32, "German", str(self.truncation()), stop)

    def test_flag_matrix_defaults_and_full_result_requirement(self):
        for recovery in ("0", "1"):
            for md in ("0", "1"):
                for full in ("0", "1"):
                    def recognize(*args, **kwargs):
                        if "prompt" in kwargs:
                            return self.summary()
                        raise self.truncation()
                    self.ocr.side_effect = recognize
                    with patch.dict(os.environ, {"TEXTUM_KOSMOS_TRUNCATION_RECOVERY": recovery,
                        "TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK": md, "TEXTUM_REQUIRE_FULL_RESULTS": full}), \
                        patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=self.truncation()) as tiles:
                        if recovery == md == "1" and full == "0":
                            result = self.page()
                            self.assertEqual(result["ocr_diagnostics"]["output_kind"], "summary")
                            self.assertIn("SUMMARY", result["lines"][0])
                            self.assertEqual(result["original_annotated"], [])
                        else:
                            with self.assertRaisesRegex(RuntimeError, "page_id=1.1"):
                                self.page()
                        self.assertEqual(tiles.call_count, 8 if recovery == "1" else 0)
        with patch.dict(os.environ):
            for flag in ("TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK", "TEXTUM_REQUIRE_FULL_RESULTS"):
                os.environ.pop(flag, None)
            self.assertFalse(self.kosmos._kosmos_flag("TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK", "0"))
            with self.assertRaisesRegex(RuntimeError, "full-result requirement"):
                self.kosmos._require_full_kosmos_result(self.summary())

    def test_exact_prompt_and_no_summary_when_regular_ocr_succeeds(self):
        self.assertEqual(self.kosmos._KOSMOS_MD_PROMPT, "<md> Summarize the visible text content concisely. Do not transcribe all text.")
        self.ocr.return_value = self.regional()
        with patch.object(self.kosmos, "_run_md_fallback_on_image_path") as md:
            result = self.page()
            md.assert_not_called()
            self.assertEqual(result["lines"], ["==raw=="])

    def test_every_markdown_strategy_order_and_early_success(self):
        strategies = [("horizontal", count) for count in (2, 3, 4, 6, 8)] + [("vertical", count) for count in (2, 3, 4, 6)]
        for successful in range(len(strategies)):
            attempts = []
            self.ocr.return_value = self.summary(True)
            def attempt(*args, **kwargs):
                self.assertEqual(kwargs["prompt"], self.kosmos._KOSMOS_MD_PROMPT)
                attempts.append((kwargs["tile_axis"], kwargs["tile_count"]))
                if len(attempts) <= successful:
                    raise self.truncation()
                return {"lines": ["crop summary"], "original_annotated": [], "line_map": [None]}
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=attempt):
                result = self.md()
            self.assertEqual(attempts, strategies[:successful + 1])
            self.assertEqual(result["ocr_diagnostics"]["output_kind"], "summary")
            self.assertFalse(result["ocr_diagnostics"]["truncated"])
            self.assertEqual([event["kind"] for event in result["ocr_diagnostics"]["recovery_events"]], ["tiling", "markdown_fallback"])

    def test_capped_markdown_flag_reaches_real_crop_recovery_and_closes_images(self):
        captured = []
        def recognize(image, *args, **kwargs):
            captured.append(image)
            self.assertEqual(kwargs["prompt"], self.kosmos._KOSMOS_MD_PROMPT)
            self.assertEqual(args[-1], "German")
            return self.summary(len(captured) == 1)
        self.ocr.side_effect = recognize
        result = self.md()
        self.assertEqual(len(captured), 3)
        self.assertEqual(result["lines"][1:], ["summary text", "summary text"])
        self.assertEqual(result["line_map"], [None, None, None])
        self.assertEqual(result["original_annotated"], [])
        self.assertEqual(result["ocr_diagnostics"]["tile_strategy"]["tiles"], 2)
        for image in captured:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_exhausted_markdown_crops_retain_labeled_full_page_partial_not_crop_prefix(self):
        self.ocr.return_value = self.summary(True)
        result = self.md()
        self.assertEqual(self.ocr.call_count, 10)  # full page + first capped crop of nine strategies
        self.assertEqual(result["lines"][1:], ["summary text"])
        self.assertIn("TRUNCATED SUMMARY", result["lines"][0])
        self.assertEqual(result["ocr_diagnostics"]["output_kind"], "partial")
        self.assertTrue(result["ocr_diagnostics"]["truncated"])
        self.assertNotIn("tile_strategy", result["ocr_diagnostics"])
        with patch.dict(os.environ, {"TEXTUM_REQUIRE_FULL_RESULTS": "1"}):
            with self.assertRaisesRegex(RuntimeError, "full-result requirement"):
                self.kosmos._require_full_kosmos_result(result)

    def test_context_guard_without_partial_text_retries_crops_or_fails(self):
        self.ocr.side_effect = RuntimeError("Input sequence too long for Kosmos context window: no budget")
        with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", return_value=self.summary()) as tiles:
            self.assertEqual(self.md()["ocr_diagnostics"]["output_kind"], "summary")
            self.assertEqual(tiles.call_count, 1)
        with self.assertRaisesRegex(RuntimeError, "Input sequence too long"):
            self.md()

    def test_unrelated_errors_stop_markdown_recovery_not_return_partial(self):
        for error in (OSError("decode failed"), RuntimeError("CUDA out of memory"), ValueError("bad token")):
            self.ocr.side_effect = error
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling") as tiles:
                with self.assertRaises(type(error)) as caught:
                    self.md()
                self.assertIs(caught.exception, error)
                tiles.assert_not_called()
            self.ocr.side_effect = None
            self.ocr.return_value = self.summary(True)
            with patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=error) as tiles:
                with self.assertRaises(type(error)) as caught:
                    self.md()
                self.assertIs(caught.exception, error)
                self.assertEqual(tiles.call_count, 1)

    def test_cancel_before_summary_after_summary_and_between_crops(self):
        for after in (0, 1, 2):
            self.ocr.reset_mock()
            self.ocr.return_value = self.summary(True)
            with self.assertRaises(self.kosmos._KosmosCancelled):
                self.md(lambda: self.ocr.call_count >= after)
            self.assertEqual(self.ocr.call_count, after)

    def test_cpu_retry_preserves_summary_and_tile_history(self):
        owner = self.kosmos._KosmosJobModel(None)
        owner.model, owner.processor, owner.device, owner.dtype = self.model, self.processor, "cuda", self.kosmos.float16
        def load(*, force_cpu=False):
            owner.model, owner.processor, owner.device, owner.dtype = self.model, self.processor, "cpu", self.kosmos.float32
            return True
        self.ocr.side_effect = [RuntimeError("CUDA out of memory"), self.truncation(), self.summary(True)]
        def tiles(*args, **kwargs):
            if "prompt" in kwargs:
                return {"lines": ["crop summary"], "original_annotated": [], "line_map": [None]}
            raise self.truncation()
        with patch.object(owner, "load", side_effect=load), patch.object(self.kosmos, "safe_cuda_cleanup"), \
             patch.object(self.kosmos, "_run_ocr_on_image_path_with_tiling", side_effect=tiles):
            result = owner.page({"page_id": "1", "image_path": self.path}, "German", 1, 1)
        self.assertEqual([event["kind"] for event in result["ocr_diagnostics"]["recovery_events"]], ["cpu_retry", "tiling", "markdown_fallback"])
        self.assertEqual(result["ocr_diagnostics"]["output_kind"], "summary")


    def test_real_workers_gate_and_persist_summary_partial_all_modes(self):
        from PySide6.QtWidgets import QApplication
        from app.models.job_result import load_job
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": self.directory}):
            app = QApplication.instance() or QApplication([])
            jobs = importlib.import_module("app.controller.job")
        self.enterContext(patch.object(self.kosmos, "_load_kosmos_model_and_processor", return_value=(self.model, self.processor, "cpu", self.kosmos.float32)))
        self.enterContext(patch.object(self.kosmos, "add_page_identifiers", return_value=[{"page_id": "1", "image_path": self.path}]))
        for name in ("preprocess_single_image", "preprocess_image_folder", "preprocess_pdf_file"):
            self.enterContext(patch.object(self.kosmos, name, return_value=[self.path]))
        for input_type in ("single_image", "folder", "pdf"):
            for truncated in (False, True):
                for full in ("0", "1"):
                    job_id = f"{input_type}-{truncated}-{full}"
                    def recognize(*args, **kwargs):
                        if "prompt" in kwargs:
                            return self.summary(truncated)
                        raise self.truncation()
                    self.ocr.side_effect = recognize
                    worker = jobs.JobWorker(job_id, input_type, self.path, os.path.join(self.directory, "jobs"),
                        os.path.join(self.directory, "processed_images", job_id))
                    failed, completed = [], []
                    worker.failed.connect(lambda *args: failed.append(args))
                    worker.completed.connect(lambda *args: completed.append(args))
                    with patch.dict(os.environ, {"TEXTUM_REQUIRE_FULL_RESULTS": full}):
                        worker.run()
                    output = os.path.join(self.directory, "jobs", f"{job_id}.json")
                    if full == "1":
                        self.assertEqual(len(failed), 1)
                        self.assertIn("full-result requirement", failed[0][1])
                        self.assertEqual(completed, [])
                        self.assertFalse(os.path.exists(output))
                    else:
                        self.assertEqual(failed, [])
                        self.assertEqual(len(completed), 1)
                        page = load_job(output)["pages"][0]
                        self.assertEqual(page["ocr_diagnostics"]["truncated"], truncated)
                        self.assertEqual(page["ocr_diagnostics"]["output_kind"], "partial" if truncated else "summary")
                        self.assertEqual(page["original_annotated"], [])
                        self.assertEqual(page["line_map"], [None] * len(page["lines"]))
                        self.assertIn("SUMMARY", page["lines"][0])


if __name__ == "__main__":
    unittest.main()
