"""W-04 Churro contracts with generated images and offline inference doubles."""
import copy
import gc
import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, patch

from PIL import Image
from PySide6.QtWidgets import QApplication
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.job_result import load_job, save_job
from app.modules import postprocessing
from app.utils import gpu_resource_manager as resources, log_context
from app.utils.ocr_integrity import read_integrity


class Inputs(dict):
    def to(self, device):
        self.device = device
        return self


class ChurroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = tempfile.TemporaryDirectory(prefix="textum-churro-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"YOLO_CONFIG_DIR": config.name, "YOLO_OFFLINE": "true",
                                     "HF_HUB_OFFLINE": "1", "QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
            cls.churro = importlib.import_module("app.modules.churro3b")
            cls.jobs = importlib.import_module("app.controller.job")
            cls.real_model_load = cls.churro.AutoModelForImageTextToText.from_pretrained
            cls.real_processor_load = staticmethod(cls.churro._load_churro3b_processor)

    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix="textum-churro-"))
        self.path = str(Path(self.directory) / "PAGE1.png")
        Image.new("L", (24, 16), 180).save(self.path)
        self.pages = [{"page_id": "1.1", "image_path": self.path},
                      {"page_id": "1.2", "image_path": self.path}]
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.enterContext(patch.object(self.churro, "get_model_dir", return_value=Path(self.directory)))
        self.policy = self.enterContext(patch.object(self.churro, "select_model_device", return_value=("cpu", None)))
        self.model = Mock()
        self.model.generate.return_value = torch.tensor([[9, 8, 1, 2]])
        self.images = []
        self.inputs = Inputs(input_ids=torch.tensor([[9, 8]]), pixel_values=torch.ones((1, 3)))
        self.prediction = "<output>raw alpha\nraw beta\nextra</output>"
        self.processor = Mock()
        self.processor.tokenizer.eos_token_id = 2
        self.processor.tokenizer.pad_token_id = 0
        self.processor.apply_chat_template.return_value = "formatted prompt"
        self.processor.side_effect = self.process_image
        self.processor.batch_decode.side_effect = lambda *a, **kw: [self.prediction]
        self.construct = self.enterContext(patch.object(self.churro.AutoModelForImageTextToText,
                                                      "from_pretrained", return_value=self.model))
        self.processor_load = self.enterContext(patch.object(self.churro,
                                                           "_load_churro3b_processor", return_value=self.processor))
        self.segment = self.enterContext(patch.object(self.churro, "segment_lines_from_path_yolo",
                                                     return_value=[{"bbox": (1, 2, 20, 7)}, {"bbox": (1, 8, 20, 15)}]))
        self.cuda_query = self.enterContext(patch.object(self.churro, "cuda_is_available", return_value=True))
        self.cache = self.enterContext(patch.object(self.churro, "cuda_empty_cache"))

    def process_image(self, **kwargs):
        self.assertEqual(kwargs["text"], "formatted prompt")
        self.assertEqual(kwargs["images"].mode, "RGB")
        self.images.append(kwargs["images"])
        return self.inputs

    def run_pages(self, **kwargs):
        return self.churro._run_preprocessed([self.path, self.path], True, "Unset", kwargs.get("stop"))

    def test_prompt_matches_source_chat_roles_and_full_page_instruction(self):
        self.churro.build_prompt(self.processor)
        messages = self.processor.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[0], {"role": "system", "content": self.churro.SYSTEM_PROMPT})
        self.assertEqual(messages[1]["content"], [
            {"type": "image"}, {"type": "text", "text": self.churro.USER_PROMPT}])
        self.assertIn("Do not modernize or standardize", self.churro.USER_PROMPT)
        self.assertIn("without translation", self.churro.USER_PROMPT)
        self.assertEqual(self.processor.apply_chat_template.call_args.kwargs,
                         {"tokenize": False, "add_generation_prompt": True})

    def test_parser_retains_source_tag_and_whitespace_behavior(self):
        cases = [
            (" <output>  ſ а  \n A   B </output> ", "ſ а\nA B"),
            ("&lt;output&gt;A &amp; B&lt;/output&gt;", "A & B"),
            ("[output]\nA\n[/output]", "A"),
            ("<output><Line>A</Line>\n<div>B</div><figure>C</figure></output>", "A\nBC"),
            ("<output><Line>A</Line> <Line>B</Line></output>", "A\nB"),
            ('<Initial type="simple">P</Initial><Emphasis type="underline">n</Emphasis>', "Pn"),
            ('A<Deletion>x</Deletion><Addition place="above">s</Addition><Illegible n="1"/><Gap n="2"/>', "As"),
            ("A<description>ignore\nthis</description><explanation>ignore</explanation>B", "AB"),
            ("recognition error: words in the document", "recognition error: words in the document"),
            ("", ""),
        ]
        for prediction, expected in cases:
            with self.subTest(prediction=prediction):
                self.assertEqual(self.churro.extract_lines_from_churro_output(prediction), expected)

    def test_loader_is_local_native_bfloat16_with_source_pixel_budget(self):
        loaded = self.churro._load_churro3b_model_and_processor()
        self.assertEqual(loaded, (self.model, self.processor, "cpu", torch.bfloat16))
        self.policy.assert_called_once_with("churro3b", force_cpu=False)
        self.construct.assert_called_once_with(self.directory, dtype=torch.bfloat16,
            device_map="cpu", local_files_only=True, trust_remote_code=False)
        self.processor_load.assert_called_once_with(self.directory, local_files_only=True,
            trust_remote_code=False, max_pixels=2048 * 28 * 28)
        self.assertEqual(self.processor.tokenizer.padding_side, "right")
        self.model.eval.assert_called_once()
        self.cuda_query.assert_not_called()
        self.cache.assert_not_called()

    def test_generation_uses_tuned_defaults_and_decodes_only_new_tokens(self):
        raw = self.churro._run_churro3b_on_image(self.path, self.model, self.processor,
                                               "formatted prompt", "cpu", torch.bfloat16)
        self.assertEqual(raw, ["raw alpha", "raw beta", "extra"])
        kwargs = self.model.generate.call_args.kwargs
        self.assertEqual({key: kwargs[key] for key in ("max_new_tokens", "do_sample", "num_beams",
            "repetition_penalty", "no_repeat_ngram_size", "eos_token_id", "pad_token_id")},
            dict(max_new_tokens=1024, do_sample=False, num_beams=2, repetition_penalty=1.05,
                 no_repeat_ngram_size=16, eos_token_id=2, pad_token_id=0))
        self.assertEqual(self.processor.batch_decode.call_args.args[0].tolist(), [[1, 2]])
        self.assertEqual(self.inputs.device, "cpu")
        with self.assertRaises(ValueError):
            self.images[0].getpixel((0, 0))

    def test_generation_rejects_capped_output_without_eos(self):
        self.model.generate.return_value = torch.tensor([[9, 8] + [1] * 1024])
        with self.assertRaisesRegex(ValueError, "1024-token output limit"):
            self.churro._run_churro3b_on_image(
                self.path, self.model, self.processor, "formatted prompt", "cpu", torch.bfloat16)
        self.processor.batch_decode.assert_not_called()

        self.model.generate.return_value[0, -1] = 2
        self.assertTrue(self.churro._run_churro3b_on_image(
            self.path, self.model, self.processor, "formatted prompt", "cpu", torch.bfloat16))

    def test_empty_generation_requires_explicit_blank_output(self):
        self.prediction = ""
        with self.assertRaisesRegex(ValueError, "no readable transcription"):
            self.churro._run_churro3b_on_image(
                self.path, self.model, self.processor, "formatted prompt", "cpu", torch.bfloat16)
        self.prediction = "<output>\n</output>"
        self.assertEqual(self.churro._run_churro3b_on_image(
            self.path, self.model, self.processor, "formatted prompt", "cpu", torch.bfloat16), [])

    def test_page_boxes_extra_lines_and_language_marking_keep_raw_annotations(self):
        with patch.object(self.churro, "add_page_identifiers", return_value=self.pages), \
             patch.object(postprocessing, "load_language_corpus", return_value={"raw", "alpha", "beta"}):
            result = self.churro._run_preprocessed([self.path] * 2, True, "German", None)
        self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2"])
        self.assertEqual(result[0]["lines"], ["raw alpha", "raw beta", "==extra=="])
        self.assertEqual(result[0]["original_annotated"], [
            {"line_id": 0, "text": "raw alpha", "bbox": [1, 2, 20, 7]},
            {"line_id": 1, "text": "raw beta", "bbox": [1, 8, 20, 15]},
            {"line_id": 2, "text": "extra", "bbox": []}])
        self.assertEqual(result[0]["line_map"], [0, 1, None])
        self.assertEqual(result[0]["ocr_diagnostics"]["engine"], "churro3b")
        # W-05: a fresh recognition load for each processed page.
        self.assertEqual(self.construct.call_count, 2)
        self.assertEqual(self.model.generate.call_count, 2)

    def test_no_detected_lines_uses_one_real_full_page_box_not_fabricated_extra_boxes(self):
        self.segment.return_value = []
        result = self.churro._process_page_info(self.pages[:1], "Unset")
        self.assertEqual(result[0]["original_annotated"][0]["bbox"], [0, 0, 24, 16])
        self.assertEqual(result[0]["line_map"], [0, None, None])

    def test_all_public_modes_share_preprocessing_rotation_split_and_v2_results(self):
        for entry, prep in (("run_churro3b_single_image", "preprocess_single_image"),
                            ("run_churro3b_image_folder", "preprocess_image_folder"),
                            ("run_churro3b_pdf", "preprocess_pdf_file")):
            with self.subTest(entry=entry), patch.object(self.churro, prep, return_value=[self.path] * 2) as preprocess, \
                 patch.object(self.churro, "add_page_identifiers", return_value=self.pages):
                result = getattr(self.churro, entry)(self.path, self.directory, language="Unset",
                                                     double_pages=True, selected_rotation=90)
                self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2"])
                self.assertEqual(result[0]["lines"], ["raw alpha", "raw beta", "extra"])
                if entry.endswith("pdf"):
                    self.assertEqual(preprocess.call_args.kwargs, {"double_pages": True, "selected_rotation": 90})
                else:
                    self.assertEqual(preprocess.call_args.args[-2:], (True, 90))

    def test_empty_input_does_not_load_model(self):
        self.assertEqual(self.churro._run_preprocessed([], False, "Unset", None), [])
        self.construct.assert_not_called()

    def test_missing_model_resources_fail_clearly_without_download_or_silent_trocr_switch(self):
        with patch.object(self.churro, "get_model_dir", return_value=Path(self.directory) / "missing"):
            with self.assertRaisesRegex(FileNotFoundError, "Model Hub"):
                self.churro._load_churro3b_model_and_processor()
        self.construct.assert_not_called()
        self.assertTrue(self.churro._model_load_lock.acquire(blocking=False))
        self.churro._model_load_lock.release()

    def test_loader_error_releases_lock_and_propagates(self):
        self.processor_load.side_effect = ValueError("processor corrupt")
        with self.assertRaisesRegex(ValueError, "processor corrupt"):
            self.churro._load_churro3b_model_and_processor()
        self.assertTrue(self.churro._model_load_lock.acquire(blocking=False))
        self.churro._model_load_lock.release()

    def test_loader_cancellation_uses_cancellable_lock(self):
        self.churro._model_load_lock.acquire()
        try:
            self.assertIsNone(self.churro._load_churro3b_model_and_processor(Mock(side_effect=[False, True])))
        finally:
            self.churro._model_load_lock.release()
        self.construct.assert_not_called()

    def test_cancellation_after_partial_load_avoids_processor_and_gpu_cleanup_on_cpu(self):
        self.assertIsNone(self.churro._load_churro3b_model_and_processor(lambda: self.construct.called))
        self.processor_load.assert_not_called()
        self.cache.assert_not_called()

    def test_cancel_before_public_entry_avoids_preprocessing_and_loading(self):
        for entry, prep in (("run_churro3b_single_image", "preprocess_single_image"),
                            ("run_churro3b_image_folder", "preprocess_image_folder"),
                            ("run_churro3b_pdf", "preprocess_pdf_file")):
            with patch.object(self.churro, prep) as preprocess:
                self.assertIsNone(getattr(self.churro, entry)(self.path, self.directory, should_stop_check=lambda: True))
                preprocess.assert_not_called()
        self.construct.assert_not_called()

    def test_cancel_after_segmentation_or_generation_returns_no_partial_job(self):
        for stop in (lambda: self.segment.called, lambda: self.model.generate.called):
            self.segment.reset_mock()
            self.model.generate.reset_mock()
            self.assertIsNone(self.churro._process_page_info(self.pages, "Unset", stop))

    def test_non_cuda_page_failure_aborts_and_restores_log_context(self):
        self.model.generate.side_effect = [torch.tensor([[9, 8, 1, 2]]), ValueError("decode failed")]
        token = log_context.set_page_id("outer")
        try:
            with self.assertRaisesRegex(RuntimeError, "page 2/2 page_id=1.2.*decode failed") as error:
                self.churro._process_page_info(self.pages, "Unset")
            self.assertIsInstance(error.exception.__cause__, ValueError)
            self.assertEqual(log_context._page_id_var.get(), "outer")
        finally:
            log_context.reset_page_id(token)

    def test_poison_fault_latches_before_cleanup_and_failed_cpu_retry_stays_error(self):
        self.policy.side_effect = lambda *a, **kw: ("cpu" if kw.get("force_cpu") else "cuda", None)
        self.model.generate.side_effect = RuntimeError("CUDA error: device-side assert triggered")
        with patch.object(self.churro, "add_page_identifiers", return_value=self.pages):
            with self.assertRaisesRegex(RuntimeError, "page_id=1.1"):
                self.run_pages()
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.assertEqual(self.construct.call_count, 2)
        self.cache.assert_not_called()
        self.cuda_query.assert_not_called()

    def test_preprocessing_failure_propagates_in_all_modes(self):
        for entry, prep in (("run_churro3b_single_image", "preprocess_single_image"),
                            ("run_churro3b_image_folder", "preprocess_image_folder"),
                            ("run_churro3b_pdf", "preprocess_pdf_file")):
            with patch.object(self.churro, prep, side_effect=ValueError("bad input")):
                with self.assertRaisesRegex(ValueError, "bad input"):
                    getattr(self.churro, entry)(self.path, self.directory)
        self.construct.assert_not_called()

    def test_actual_workers_all_modes_save_churro_diagnostics_and_integrity(self):
        for input_type, prep in (("single_image", "preprocess_single_image"),
                                  ("folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
            with self.subTest(input_type=input_type):
                worker = self.jobs.JobWorker("job", input_type, self.path,
                    str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/job"),
                    job_type="handwritten")
                completed, failed = [], []
                worker.completed.connect(completed.append)
                worker.failed.connect(lambda *a: failed.append(a))
                def preprocess(*args, **kwargs):
                    output = Path(worker.images_out_dir) / "PAGE1.jpg"
                    Image.new("RGB", (24, 16)).save(output)
                    return [str(output)]
                with patch.object(self.churro, prep, side_effect=preprocess):
                    worker.run()
                self.assertEqual(failed, [])
                self.assertEqual(completed, ["job"])
                result_path = str(Path(self.directory) / "jobs/job.json")
                saved = load_job(result_path)
                self.assertEqual(saved["pages"][0]["ocr_diagnostics"]["engine"], "churro3b")
                self.assertEqual(saved["pages"][0]["line_map"], [0, 1, None])
                self.assertEqual(read_integrity(result_path)["result_pages"], 1)
                original = copy.deepcopy(saved["pages"][0]["original_annotated"])
                saved["pages"][0]["lines"][0] = "edited"
                saved["pages"][0]["done"] = True
                save_job(result_path, saved)
                self.assertEqual(load_job(result_path)["pages"][0]["original_annotated"], original)

    def test_actual_workers_fail_without_saving_partial_results_all_modes(self):
        self.model.generate.side_effect = ValueError("model failed")
        for input_type, prep in (("single_image", "preprocess_single_image"),
                                  ("folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
            worker = self.jobs.JobWorker("failed", input_type, self.path,
                str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/failed"),
                job_type="handwritten")
            completed, failed = [], []
            worker.completed.connect(completed.append)
            worker.failed.connect(lambda *a: failed.append(a))
            with patch.object(self.churro, prep, return_value=[self.path]), \
                 patch.object(self.jobs, "save_job") as save:
                worker.run()
            self.assertEqual(completed, [])
            self.assertEqual(len(failed), 1)
            self.assertIn("page_id=1", failed[0][1])
            save.assert_not_called()

    def test_actual_review_edits_done_reload_and_export_preserve_churro_raw_boxes(self):
        review = importlib.import_module("app.views.review")
        export = importlib.import_module("app.controller.export")
        if sys.platform == "darwin":
            from qframelesswindow.mac import MacFramelessWindowBase
            self.enterContext(patch.object(MacFramelessWindowBase, "updateFrameless"))
            self.enterContext(patch.object(MacFramelessWindowBase, "setSystemTitleBarButtonVisible"))
        page = self.churro._process_page_info(self.pages[:1], "Unset")[0]
        page.pop("error")
        page["done"] = False
        path = str(Path(self.directory) / "review.json")
        save_job(path, {"_version": 2, "pages": [page]})
        original = copy.deepcopy(page["original_annotated"])
        settings = SimpleNamespace(working_directory=self.directory, editor_font_size=12,
                                   show_review_help_dialog=False)
        with patch.object(review, "Settings", return_value=settings):
            view = review.JobReviewWindow(path, job_type="handwritten")
            try:
                view.load_json_fast(path)
                view._populate_pages_selector()
                view._apply_page(0)
                view.text_edit.setPlainText("==edited==\nraw beta\nextra")
                view._save_current_page()
                view._toggle_done_current_page()
                loaded = load_job(path)["pages"][0]
                self.assertTrue(loaded["done"])
                self.assertEqual(loaded["original_annotated"], original)
                self.assertEqual(loaded["line_map"], [0, 1, None])
                self.assertEqual(loaded["ocr_diagnostics"]["engine"], "churro3b")
                view.load_json_fast(path)
                view._apply_page(0)
                output = str(Path(self.directory) / "export.txt")
                success, message = export.export_pages_data(export.load_and_parse_json_export_data(path), output, "txt")
                self.assertTrue(success, message)
                self.assertIn("edited\nraw beta\nextra", Path(output).read_text())
                self.assertNotIn("==edited==", Path(output).read_text())
            finally:
                with patch.object(view, "_is_current_page_modified", return_value=False):
                    view.close()
                view.deleteLater()

    def test_churro_cpu_preflight_notice_is_job_scoped_and_persisted(self):
        worker = self.jobs.JobWorker("cpu", "single_image", self.path,
            str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/cpu"),
            job_type="handwritten")
        events, failed = [], []
        worker.cpu_fallback.connect(lambda *args: events.append(args))
        worker.failed.connect(lambda *args: failed.append(args))
        with patch.object(self.churro, "preprocess_single_image", return_value=[self.path]), \
             patch.object(self.churro, "select_model_device", new=resources.select_model_device), \
             patch.object(resources.torch.cuda, "is_available", return_value=False):
            worker.run()
        self.assertEqual(failed, [])
        self.assertEqual(events, [("cpu", "churro3b", "No CUDA available")])
        saved = load_job(str(Path(self.directory) / "jobs/cpu.json"))
        self.assertEqual(saved["ocr_diagnostics"]["cpu_fallbacks"],
                         [{"model": "churro3b", "reason": "No CUDA available"}])

    @unittest.skipUnless(importlib.import_module("transformers").__version__.startswith("5."),
                         "Real tiny Qwen probe requires the W-02 candidate dependency stack")
    def test_actual_tiny_qwen_bfloat16_cpu_and_local_processor_generation(self):
        import transformers
        from transformers import (Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
                                  Qwen2Tokenizer, Qwen2_5_VLProcessor)
        from transformers.models.qwen2_vl import Qwen2VLImageProcessorPil
        from transformers.video_processing_utils import BaseVideoProcessor
        if getattr(transformers, "BaseVideoProcessor", None) is not BaseVideoProcessor:
            setattr(transformers, "BaseVideoProcessor", BaseVideoProcessor)
        config = Qwen2_5_VLConfig(
            image_token_id=4, video_token_id=5, vision_start_token_id=6, vision_end_token_id=7,
            text_config=dict(vocab_size=12, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]}),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                out_hidden_size=16, patch_size=14, temporal_patch_size=2, spatial_merge_size=2,
                fullatt_block_indexes=[0], window_size=112),
        )
        with torch.random.fork_rng():
            torch.manual_seed(7)
            model = Qwen2_5_VLForConditionalGeneration(config).to(dtype=torch.bfloat16).eval()
        vocab = {"<|endoftext|>": 0, "<bos>": 1, "<eos>": 2, "a": 3, "<|image_pad|>": 4,
                 "<|video_pad|>": 5, "<|vision_start|>": 6, "<|vision_end|>": 7}
        tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[], eos_token="<eos>")
        tokenizer.add_special_tokens({"additional_special_tokens": list(vocab)[4:]})
        processor = Qwen2_5_VLProcessor(tokenizer=tokenizer,
            image_processor=Qwen2VLImageProcessorPil(size={"shortest_edge": 784, "longest_edge": 3136}),
            video_processor=BaseVideoProcessor(),
            chat_template="<|vision_start|><|image_pad|><|vision_end|>a")
        checkpoint = Path(self.directory) / "tiny-model"
        model.save_pretrained(checkpoint)
        processor.save_pretrained(checkpoint)
        # Replace setUp mocks with original Auto methods; exercise the real app loader.
        with patch.object(self.churro.AutoModelForImageTextToText, "from_pretrained", new=self.real_model_load), \
             patch.object(self.churro, "_load_churro3b_processor", new=self.real_processor_load), \
             patch.object(self.churro, "get_model_dir", return_value=checkpoint):
            restored_model, restored_processor, device, dtype = self.churro._load_churro3b_model_and_processor()
        self.assertEqual((device, dtype), ("cpu", torch.bfloat16))
        self.assertEqual(restored_processor.image_processor.size["longest_edge"], 2048 * 28 * 28)
        generate = restored_model.generate
        # Run native inference with a deterministic nonempty vocabulary token.
        def generate_probe(**kw):
            input_length = kw["input_ids"].shape[1]
            return generate(**{**kw, "max_new_tokens": 2, "num_beams": 1},
                            prefix_allowed_tokens_fn=lambda _, ids: [3 if len(ids) == input_length else 2])

        with patch.object(restored_model, "generate", side_effect=generate_probe):
            lines = self.churro._run_churro3b_on_image(self.path, restored_model, restored_processor,
                self.churro.build_prompt(restored_processor), "cpu", torch.bfloat16)
        self.assertEqual(lines, ["a"])
        self.assertEqual(next(restored_model.parameters()).dtype, torch.bfloat16)


class ChurroPageLifetimeTests(unittest.TestCase):
    """Plain factories avoid Mock histories retaining inference objects."""
    setUpClass = ChurroTests.__dict__["setUpClass"]
    process_image = ChurroTests.process_image

    def setUp(self):
        ChurroTests.setUp(self)
        self.refs = []
        self.events = []
        self.device = "cpu"
        self.stop_after = None
        self.failure = None
        self.fail_once = False
        owner = self

        class Model:
            def __init__(self):
                self.cycle = self

            def eval(self):
                return self

            def generate(self, **kwargs):
                owner.events.append("generate")
                if owner.failure:
                    error = owner.failure
                    if owner.fail_once:
                        owner.failure = None
                    raise error
                value = torch.tensor([[9, 8, 1, 2]])
                owner.refs.append(weakref.ref(value))
                return value

        class Processor:
            def __init__(self):
                self.cycle = self
                self.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0)

            def apply_chat_template(self, *args, **kwargs):
                owner.events.append("prompt")
                return "formatted prompt"

            def __call__(self, **kwargs):
                owner.events.append("inputs")
                value = Inputs(input_ids=torch.tensor([[9, 8]]))
                owner.refs.append(weakref.ref(value))
                return value

            def batch_decode(self, value, **kwargs):
                owner.events.append("decode")
                owner.refs.append(weakref.ref(value))
                return ["<output>raw alpha\nextra</output>"]

        def make_model(*args, **kwargs):
            self.assert_released()
            self.events.append("load")
            item = Model()
            self.refs.append(weakref.ref(item))
            return item

        def make_processor(*args, **kwargs):
            self.events.append("processor")
            item = Processor()
            self.refs.append(weakref.ref(item))
            return item

        def segment(**kwargs):
            self.assert_released()
            self.events.append("segment")
            crop = torch.ones((2, 3))
            self.refs.append(weakref.ref(crop))
            return [{"bbox": [1, 2, 20, 7], "line_image": crop}]

        def cleanup():
            self.assert_released()
            self.events.append("cache")

        self.enterContext(patch.object(self.churro.AutoModelForImageTextToText, "from_pretrained", new=make_model))
        self.enterContext(patch.object(self.churro, "_load_churro3b_processor", new=make_processor))
        self.enterContext(patch.object(self.churro, "segment_lines_from_path_yolo", new=segment))
        self.enterContext(patch.object(self.churro, "cuda_empty_cache", new=cleanup))
        self.enterContext(patch.object(self.churro, "select_model_device", new=lambda *a, **kw:
            ("cpu" if kw.get("force_cpu") or resources.cuda_fault_reason() else self.device, None)))

    def assert_released(self):
        self.assertTrue(all(ref() is None for ref in self.refs), "Previous page/crop/tensor still retained")

    def process(self, stop=None):
        return self.churro._process_page_info(self.pages, "Unset", stop)

    def test_all_modes_segment_then_load_release_each_page(self):
        for entry, prep in (("run_churro3b_single_image", "preprocess_single_image"),
                            ("run_churro3b_image_folder", "preprocess_image_folder"),
                            ("run_churro3b_pdf", "preprocess_pdf_file")):
            self.events.clear()
            with patch.object(self.churro, prep, return_value=[self.path] * 2), \
                 patch.object(self.churro, "add_page_identifiers", return_value=self.pages):
                result = getattr(self.churro, entry)(self.path, self.directory, double_pages=True)
            self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2"])
            self.assertEqual(self.events, ["segment", "load", "processor", "prompt", "inputs", "generate", "decode"] * 2)
            self.assert_released()
        self.cuda_query.assert_not_called()

    def test_cuda_releases_models_and_tensors_before_cache_and_next_segmentation(self):
        self.device = "cuda"
        result = self.process()
        self.assertEqual(len(result), 2)
        self.assertEqual(self.events, ["segment", "load", "processor", "prompt", "inputs", "generate", "decode", "cache"] * 2)
        self.assert_released()

    def test_cancel_after_load_prompt_inputs_generation_decode_releases_and_stops(self):
        for boundary in ("load", "prompt", "inputs", "generate", "decode"):
            self.events.clear()
            result = self.process(lambda: boundary in self.events)
            self.assertIsNone(result)
            self.assertEqual(self.events.count("segment"), 1)
            self.assert_released()

    def test_non_cuda_error_releases_after_unwind_without_partial_success(self):
        self.failure = ValueError("generation failed")
        try:
            self.process()
        except RuntimeError as error:
            self.assertIn("page_id=1.1", str(error))
        else:
            self.fail("Expected page failure")
        self.failure = None  # Do not retain the deliberately reused exception.
        gc.collect()
        self.assert_released()
        self.assertEqual(self.events.count("load"), 1)

    def test_poison_skips_cuda_cleanup_and_queries(self):
        self.device = "cuda"
        self.failure = RuntimeError("CUDA error: illegal memory access")
        self.fail_once = True
        result = self.process()
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["ocr_diagnostics"]["recovery_events"][0]["device"], "cpu")
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.assertNotIn("cache", self.events)
        self.cuda_query.assert_not_called()
        self.failure = None
        gc.collect()
        self.assert_released()

    def test_no_global_stream_mutation(self):
        stdout, stderr = sys.stdout, sys.stderr
        self.process()
        self.assertIs(sys.stdout, stdout)
        self.assertIs(sys.stderr, stderr)

    def test_cancel_after_segmentation_prevents_loading(self):
        self.assertIsNone(self.process(lambda: "segment" in self.events))
        self.assertEqual(self.events, ["segment"])
        self.assert_released()

    def test_cancelled_lock_wait_does_not_construct_or_return_partial_pages(self):
        self.churro._model_load_lock.acquire()
        calls = []
        def stop():
            calls.append(1)
            return len(calls) >= 5
        try:
            self.assertIsNone(self.process(stop))
        finally:
            self.churro._model_load_lock.release()
        self.assertNotIn("load", self.events)
        self.assert_released()

    def test_partial_processor_load_failure_releases_model_after_unwind(self):
        def fail(*args, **kwargs):
            raise ValueError("partial processor load failed")
        with patch.object(self.churro, "_load_churro3b_processor", new=fail):
            with self.assertRaisesRegex(RuntimeError, "partial processor load failed"):
                self.process()
        gc.collect()
        self.assert_released()
        self.assertEqual(self.events.count("load"), 1)
        self.assertTrue(self.churro._model_load_lock.acquire(blocking=False))
        self.churro._model_load_lock.release()

    def test_prompt_failure_still_releases_page_model(self):
        def fail(*args):
            raise ValueError("template failed")
        with patch.object(self.churro, "build_prompt", new=fail):
            with self.assertRaisesRegex(RuntimeError, "template failed"):
                self.process()
        gc.collect()
        self.assert_released()

    def test_cache_failure_does_not_replace_success_or_original_ocr_failure(self):
        self.device = "cuda"
        def fail():
            raise RuntimeError("cache failed")
        with patch.object(self.churro, "cuda_empty_cache", new=fail):
            self.assertEqual(len(self.process()), 2)
            self.failure = ValueError("original OCR failure")
            with self.assertRaisesRegex(RuntimeError, "original OCR failure"):
                self.process()
        self.failure = None
        gc.collect()
        self.assert_released()

    def test_cancel_after_last_page_decode_does_not_return_success(self):
        self.pages = self.pages[:1]
        self.assertIsNone(self.process(lambda: "decode" in self.events))
        self.assert_released()


class ChurroRetryTests(unittest.TestCase):
    setUpClass = ChurroTests.__dict__["setUpClass"]
    process_image = ChurroTests.process_image

    def setUp(self):
        ChurroTests.setUp(self)
        self.policy.side_effect = lambda *a, **kw: ("cpu" if kw.get("force_cpu") else "cuda", None)

    def process(self, stop=None):
        return self.churro._process_page_info(self.pages, "Unset", stop)

    def oom_then_success(self):
        self.model.generate.side_effect = [RuntimeError("CUDA out of memory"),
            torch.tensor([[9, 8, 1, 2]]), torch.tensor([[9, 8, 1, 2]])]

    def test_oom_retries_full_pipeline_once_and_keeps_rest_of_job_cpu(self):
        self.oom_then_success()
        self.segment.side_effect = [[{"bbox": [1, 1, 2, 2]}],
                                    [{"bbox": [2, 3, 20, 15]}], [{"bbox": [3, 4, 21, 16]}]]
        result = self.process()
        self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2"])
        self.assertEqual(result[0]["original_annotated"][0]["bbox"], [2, 3, 20, 15])
        self.assertEqual(result[0]["line_map"], [0, None, None])
        self.assertEqual([c.kwargs["force_cpu"] for c in self.segment.call_args_list], [False, True, True])
        self.assertEqual([c.kwargs["device_map"] for c in self.construct.call_args_list], ["cuda", "cpu", "cpu"])
        self.assertIsNone(resources.cuda_fault_reason())
        self.assertIsNone(result[0]["error"])
        self.assertEqual(result[0]["ocr_diagnostics"]["recovery_events"], [
            {"kind": "cpu_retry", "reason": "CUDA out of memory", "device": "cpu", "succeeded": True}])
        self.assertNotIn("recovery_events", result[1]["ocr_diagnostics"])

    def test_later_job_can_use_gpu_after_oom(self):
        self.oom_then_success()
        self.process()
        self.model.generate.side_effect = None
        self.process()
        self.assertEqual(self.construct.call_args.kwargs["device_map"], "cuda")

    def test_segmentation_cuda_error_retries_with_fresh_cpu_boxes(self):
        self.segment.side_effect = [RuntimeError("CUDA out of memory"), [{"bbox": [1, 2, 20, 15]}], []]
        result = self.process()
        self.assertEqual(result[0]["original_annotated"][0]["bbox"], [1, 2, 20, 15])
        self.assertEqual(self.construct.call_count, 2)
        self.assertEqual([c.kwargs["force_cpu"] for c in self.segment.call_args_list], [False, True, True])

    def test_model_load_cuda_failure_retries_cpu(self):
        self.construct.side_effect = [RuntimeError("CUDA out of memory"), self.model, self.model]
        result = self.process()
        self.assertEqual(result[0]["ocr_diagnostics"]["recovery_events"][0]["kind"], "cpu_retry")
        self.assertEqual(self.construct.call_args_list[1].kwargs["device_map"], "cpu")

    def test_processor_load_cuda_failure_retries_cpu(self):
        self.processor_load.side_effect = [RuntimeError("CUDA error: launch failure"), self.processor, self.processor]
        self.assertEqual(len(self.process()), 2)
        self.assertEqual(self.construct.call_count, 3)

    def test_decode_cuda_failure_retries_cpu(self):
        self.processor.batch_decode.side_effect = [RuntimeError("CUDA out of memory"), [self.prediction], [self.prediction]]
        self.assertEqual(len(self.process()), 2)
        self.assertEqual(self.model.generate.call_count, 3)

    def test_failed_cpu_retry_reports_both_reasons_without_third_attempt(self):
        self.model.generate.side_effect = [RuntimeError("CUDA out of memory"), ValueError("CPU failed")]
        with self.assertRaisesRegex(RuntimeError, "page_id=1.1.*CPU retry failed.*CUDA out of memory.*CPU failed"):
            self.process()
        self.assertEqual(self.construct.call_count, 2)

    def test_preflight_cpu_inference_failure_does_not_retry(self):
        self.policy.side_effect = None
        self.policy.return_value = ("cpu", "No CUDA available")
        self.model.generate.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "page_id=1.1"):
            self.process()
        self.assertEqual(self.construct.call_count, 1)
        self.cuda_query.assert_not_called()

    def test_preflight_cpu_load_failure_does_not_retry(self):
        self.policy.side_effect = None
        self.policy.return_value = ("cpu", "No CUDA available")
        self.construct.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "page_id=1.1"):
            self.process()
        self.assertEqual(self.construct.call_count, 1)

    def test_non_cuda_failure_is_not_retried(self):
        self.model.generate.side_effect = ValueError("bad document")
        with self.assertRaisesRegex(RuntimeError, "bad document"):
            self.process()
        self.assertEqual(self.construct.call_count, 1)

    def test_cancel_before_cpu_retry_does_not_construct_cpu_model(self):
        self.oom_then_success()
        result = self.process(lambda: self.model.generate.called)
        self.assertIsNone(result)
        self.assertEqual(self.construct.call_count, 1)

    def test_cancel_during_cpu_generation_does_not_return_partial_success(self):
        self.oom_then_success()
        self.assertIsNone(self.process(lambda: self.model.generate.call_count >= 2))
        self.assertEqual(self.construct.call_count, 2)

    def test_force_cpu_loader_bypasses_gpu_queries_and_emits_scoped_notice(self):
        events = []
        with resources.cpu_fallback_notifications(lambda *a: events.append(a)), \
             patch.object(self.churro, "select_model_device", new=resources.select_model_device), \
             patch.object(resources.torch.cuda, "is_available", side_effect=AssertionError("GPU query")):
            loaded = self.churro._load_churro3b_model_and_processor(force_cpu=True)
        self.assertEqual(loaded[2:], ("cpu", torch.bfloat16))
        self.assertEqual(events, [("churro3b", "Forced CPU mode for retry")])
        self.cuda_query.assert_not_called()

    def test_actual_workers_all_modes_save_recovery_events_and_boxes(self):
        for input_type, prep in (("single_image", "preprocess_single_image"),
                                  ("folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
            self.oom_then_success()
            worker = self.jobs.JobWorker("retry", input_type, self.path,
                str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/retry"),
                job_type="handwritten")
            failed = []
            worker.failed.connect(lambda *args: failed.append(args))
            with patch.object(self.churro, prep, return_value=[self.path]):
                worker.run()
            self.assertEqual(failed, [])
            path = str(Path(self.directory) / "jobs/retry.json")
            result = load_job(path)
            self.assertEqual(result["pages"][0]["line_map"], [0, 1, None])
            self.assertEqual(result["pages"][0]["ocr_diagnostics"]["recovery_events"][0]["device"], "cpu")
            self.assertEqual(read_integrity(path)["counts"]["cpu_retry_events"], 1)

    def test_poison_retries_then_later_jobs_stay_cpu_without_cleanup_queries(self):
        self.model.generate.side_effect = [RuntimeError("CUDA error: illegal memory access")] + [
            torch.tensor([[9, 8, 1, 2]]) for _ in range(4)]
        self.assertEqual(len(self.process()), 2)
        self.assertEqual(len(self.process()), 2)
        self.assertIsNotNone(resources.cuda_fault_reason())
        self.assertEqual([c.kwargs["device_map"] for c in self.construct.call_args_list],
                         ["cuda", "cpu", "cpu", "cpu", "cpu"])
        self.cuda_query.assert_not_called()
        self.cache.assert_not_called()

    def test_tensor_transfer_cuda_error_retries_cpu(self):
        original = self.inputs.to
        def move(device):
            if device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return original(device)
        with patch.object(self.inputs, "to", new=move):
            self.assertEqual(len(self.process()), 2)
        self.assertEqual(self.model.generate.call_count, 2)

    def test_cancel_while_waiting_for_cpu_reload_lock(self):
        self.oom_then_success()
        original = self.churro.acquire_model_lock_with_cancellation
        waiting = []
        calls = []
        def acquire(lock, stop):
            calls.append(1)
            if len(calls) == 1:
                return original(lock, stop)
            lock.acquire()
            waiting.append(True)
            try:
                return original(lock, stop)
            finally:
                lock.release()
        with patch.object(self.churro, "acquire_model_lock_with_cancellation", new=acquire):
            self.assertIsNone(self.process(lambda: bool(waiting)))
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.construct.call_count, 1)

    def test_later_page_fault_keeps_earlier_result_and_order_without_duplicates(self):
        self.pages.append({"page_id": "1.3", "image_path": self.path})
        self.model.generate.side_effect = [torch.tensor([[9, 8, 1, 2]]),
            RuntimeError("CUDA out of memory"), torch.tensor([[9, 8, 1, 2]]), torch.tensor([[9, 8, 1, 2]])]
        result = self.process()
        self.assertEqual([p["page_id"] for p in result], ["1.1", "1.2", "1.3"])
        self.assertEqual([bool(p["ocr_diagnostics"].get("recovery_events")) for p in result], [False, True, False])
        self.assertEqual([c.kwargs["device_map"] for c in self.construct.call_args_list], ["cuda", "cuda", "cpu", "cpu"])

    def test_source_oom_variants_and_wrapped_causes_recover(self):
        wrapped = RuntimeError("page decoder failed")
        wrapped.__cause__ = RuntimeError("out of memory on CUDA device")
        for error in (RuntimeError("out of memory on CUDA device"),
                      torch.OutOfMemoryError("allocation failed"), wrapped):
            self.model.generate.side_effect = [error, torch.tensor([[9, 8, 1, 2]]), torch.tensor([[9, 8, 1, 2]])]
            result = self.process()
            self.assertEqual(result[0]["ocr_diagnostics"]["recovery_events"][0]["kind"], "cpu_retry")
            self.assertIsNone(resources.cuda_fault_reason())

    def test_loader_leaves_allocator_default_and_explicit_user_setting_untouched(self):
        name = "PYTORCH_CUDA_ALLOC_CONF"
        for value in (None, "max_split_size_mb:64", "expandable_segments:False"):
            with patch.dict(os.environ):
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
                self.churro._load_churro3b_model_and_processor(force_cpu=True)
                self.assertEqual(os.environ.get(name), value)

    def test_actual_workers_failed_cpu_retry_do_not_save_all_modes(self):
        for input_type, prep in (("single_image", "preprocess_single_image"),
                                  ("folder", "preprocess_image_folder"), ("pdf", "preprocess_pdf_file")):
            self.model.generate.side_effect = [RuntimeError("CUDA out of memory"), ValueError("CPU failed")]
            worker = self.jobs.JobWorker("failed-retry", input_type, self.path,
                str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/failed-retry"),
                job_type="handwritten")
            failed, completed = [], []
            worker.failed.connect(lambda *args: failed.append(args))
            worker.completed.connect(completed.append)
            with patch.object(self.churro, prep, return_value=[self.path]), \
                 patch.object(self.jobs, "save_job") as save:
                worker.run()
            self.assertEqual(completed, [])
            self.assertEqual(len(failed), 1)
            self.assertIn("CPU retry failed", failed[0][1])
            save.assert_not_called()

    def test_pil_only_processor_loads_directly_without_torchvision_or_excluded_packages(self):
        import json
        import tempfile
        import transformers
        from PIL import Image
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers.models.auto import tokenization_auto

        with tempfile.TemporaryDirectory(prefix="textum-churro-pil-") as repo_dir:
            repo = Path(repo_dir)
            vocab = {
                "<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2,
                "<|vision_start|>": 3, "<|vision_end|>": 4, "<|image_pad|>": 5,
                "<|video_pad|>": 6, "hello": 7,
            }
            tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel()
            tok.save(str(repo / "tokenizer.json"))
            (repo / "tokenizer_config.json").write_text(json.dumps({
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "additional_special_tokens": [
                    "<|im_start|>", "<|im_end|>", "<|vision_start|>",
                    "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
                ],
            }), encoding="utf-8")
            (repo / "processor_config.json").write_text(json.dumps({
                "processor_class": "Qwen2_5_VLProcessor",
                "image_processor": {
                    "image_processor_type": "Qwen2VLImageProcessor",
                    "patch_size": 14,
                    "merge_size": 2,
                    "temporal_patch_size": 2,
                    "min_pixels": 3136,
                    "max_pixels": 12845056,
                },
                "chat_template": (
                    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
                    "{% if m.content is string %}{{ m.content }}{% else %}"
                    "{% for c in m.content %}{% if c.type == 'image' %}"
                    "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c.text }}{% endif %}"
                    "{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
                    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
                ),
            }), encoding="utf-8")

            class _DummyBaseVideoProcessor:
                pass

            def fail_auto_tokenizer_scan(*_args, **_kwargs):
                raise ModuleNotFoundError("No module named 'transformers.models.audioflamingo3'")

            with patch.object(transformers, "BaseVideoProcessor", _DummyBaseVideoProcessor), \
                 patch.object(tokenization_auto, "tokenizer_class_from_name", side_effect=fail_auto_tokenizer_scan), \
                 patch.object(self.churro, "get_model_dir", return_value=repo), \
                 patch.object(self.churro, "_load_churro3b_processor", new=self.real_processor_load):
                loaded = self.churro._load_churro3b_model_and_processor(force_cpu=True)

            self.assertIsNotNone(loaded)
            _model, processor, _device, _dtype = loaded
            prompt = self.churro.build_prompt(processor)
            self.assertIn("<|image_pad|>", prompt)
            inputs = processor(text=[prompt], images=[Image.new("RGB", (280, 280), "white")], return_tensors="pt")
            self.assertIn("pixel_values", inputs)
            self.assertIn("image_grid_thw", inputs)


if __name__ == "__main__":
    unittest.main()
