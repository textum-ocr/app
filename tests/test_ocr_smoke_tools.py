"""Smoke CLI contracts with generated inputs and fake OCR; NO model inference."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import smoke_kosmos_synth as synth
from scripts import smoke_kosmos_truncation_recovery as recovery
from scripts import check_ocr_resources as diagnostic


class SmokeToolTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-smoke-contract-"))
        self.root = Path(self.directory)

    def page(self, page_id="1", text="Hello World 123"):
        return {"page_id": page_id, "image_path": "generated.png", "lines": [text], "line_map": [0],
                "original_annotated": [{"line_id": 0, "text": text, "bbox": [1, 2, 30, 40]}],
                "ocr_diagnostics": {"engine": "kosmos-2.5", "status": "processed", "output_kind": "full_transcription"}}

    def call(self, module, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return module.main(list(args))

    def engine(self, **kwargs):
        return SimpleNamespace(run_kosmos_pdf=Mock(**kwargs), _is_kosmos_truncation_error=lambda error:
            isinstance(error, RuntimeError) and str(error).startswith("Kosmos generation likely truncated before completion:"))

    def recovered(self):
        result = self.page()
        result["ocr_diagnostics"]["recovery_events"] = [{"kind": "tiling", "reason": "cap", "succeeded": True}]
        return result

    def test_help_never_loads_models(self):
        for module in (synth, recovery):
            with patch.object(module, "load_engine", side_effect=AssertionError("model load")):
                with self.assertRaises(SystemExit) as raised:
                    self.call(module, "--help")
                self.assertEqual(raised.exception.code, 0)

    def test_explicit_model_acknowledgement_required_without_creating_output(self):
        for module in (synth, recovery):
            with self.assertRaises(SystemExit) as raised:
                self.call(module, "--output-dir", str(self.root / "unused"))
            self.assertEqual(raised.exception.code, 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_output_directory_is_new_and_no_existing_files_overwritten(self):
        target = self.root / "run"
        self.assertEqual(synth.output_directory(target, "unused"), target)
        (target / "keep").write_text("keep")
        with self.assertRaises(FileExistsError):
            synth.output_directory(target, "unused")
        self.assertEqual((target / "keep").read_text(), "keep")

    def test_default_output_is_retained_os_temporary_directory(self):
        with patch.object(synth, "mkdtemp", return_value=str(self.root)) as temporary:
            self.assertEqual(synth.output_directory(None, "probe-"), self.root)
        temporary.assert_called_once_with(prefix="probe-")

    def test_generated_image_has_expected_size_and_nonblank_pixels(self):
        from PIL import Image
        target = self.root / "image.png"
        synth.make_image(target)
        with Image.open(target) as image:
            self.assertEqual(image.size, (1400, 900))
            self.assertLess(image.convert("L").getextrema()[0], 255)

    def test_font_fallback_is_readable_sized_not_tiny_default(self):
        from PIL import ImageFont
        original = ImageFont.truetype
        def missing_system_font(name, *args, **kwargs):
            if isinstance(name, str):
                raise OSError("missing")
            return original(name, *args, **kwargs)  # Pillow's bundled fallback uses BytesIO.
        with patch.object(ImageFont, "truetype", side_effect=missing_system_font):
            face = synth.font(40)
        self.assertGreater(face.getbbox("Hello")[2], 50)

    def test_invalid_explicit_font_fails_instead_of_silent_substitution(self):
        with self.assertRaises(OSError):
            synth.font(40, self.root / "missing.ttf")

    def test_generated_dense_pdf_page_count_and_physical_size(self):
        import pypdfium2 as pdfium
        target = self.root / "dense.pdf"
        recovery.make_pdf(target, 2)
        with pdfium.PdfDocument(target) as document:
            self.assertEqual(len(document), 2)
            page = document[0]
            try:
                width, height = page.get_size()
            finally:
                page.close()
            self.assertAlmostEqual(width, 595.2, delta=1)
            self.assertAlmostEqual(height, 841.92, delta=1)
        self.assertTrue((self.root / "dense_page_1.png").is_file())
        self.assertNotEqual(recovery.dense_lines(0), recovery.dense_lines(1))
        self.assertEqual(len(recovery.dense_lines(0)), 180)

    def test_canonical_v2_result_preserves_actual_line_map_and_diagnostics(self):
        page = self.page()
        job = synth.canonical_result([page], 1)
        self.assertEqual(job["_version"], 2)
        self.assertEqual(job["pages"][0]["line_map"], [0])
        self.assertEqual(job["pages"][0]["ocr_diagnostics"], page["ocr_diagnostics"])

    def test_plain_engine_output_uses_same_defaults_as_job_worker(self):
        page = self.page()
        page.pop("ocr_diagnostics")
        page.pop("line_map")
        job = synth.canonical_result([page], 1)
        self.assertEqual(job["pages"][0]["ocr_diagnostics"]["output_kind"], "full_transcription")
        self.assertEqual(job["pages"][0]["line_map"], [0])

    def test_wrong_count_cancelled_empty_and_error_results_rejected(self):
        for results in (None, [], [self.page(), self.page()], [{"error": "failed"}], [self.page(text=" ")]):
            with self.assertRaises((ValueError, KeyError)):
                synth.canonical_result(results, 1)

    def test_skipped_error_summary_partial_and_truncated_rejected_in_strict_mode(self):
        for change in ({"status": "skipped"}, {"status": "error"}, {"output_kind": "summary"},
                       {"output_kind": "partial"}, {"truncated": True}, {"error": "failed"}):
            page = self.page()
            page["ocr_diagnostics"].update(change)
            with self.assertRaises(ValueError):
                synth.canonical_result([page], 1)

    def test_malformed_line_map_and_duplicate_ids_rejected(self):
        page = self.page()
        page["line_map"] = [99]
        with self.assertRaises(ValueError):
            synth.canonical_result([page], 1)
        with self.assertRaises(ValueError):
            synth.canonical_result([self.page(), self.page()], 2)

    def test_explicit_summary_mode_keeps_visible_summary_and_partial_counts(self):
        pages = [self.page(), self.page("2")]
        pages[0]["ocr_diagnostics"]["output_kind"] = "summary"
        pages[1]["ocr_diagnostics"].update(output_kind="partial", truncated=True)
        job = synth.canonical_result(pages, 2, allow_summary=True)
        self.assertEqual(synth.counts(job)["summary_pages"], 1)
        self.assertEqual(synth.counts(job)["partial_pages"], 1)

    def test_environment_flags_genuinely_off_on_and_restored_after_error(self):
        before = dict(os.environ)
        with self.assertRaises(RuntimeError):
            with synth.environment(synth.smoke_environment(False)):
                self.assertEqual(os.environ["TEXTUM_KOSMOS_TRUNCATION_RECOVERY"], "0")
                self.assertEqual(os.environ["TEXTUM_REQUIRE_FULL_RESULTS"], "1")
                raise RuntimeError("failure")
        self.assertEqual(dict(os.environ), before)
        with synth.environment(synth.smoke_environment(True, allow_summary=True)):
            self.assertEqual(os.environ["TEXTUM_KOSMOS_TRUNCATION_RECOVERY"], "1")
            self.assertEqual(os.environ["TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK"], "1")
            self.assertEqual(os.environ["TEXTUM_REQUIRE_FULL_RESULTS"], "0")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TEXTUM_PRINTED_TEXT_SCREENING"], "0")
        self.assertEqual(dict(os.environ), before)

    def test_simple_cli_uses_current_api_and_writes_only_count_summary(self):
        target = self.root / "simple"
        def run(image, output_dir, *, page_num, language, double_pages, selected_rotation):
            self.assertTrue(Path(image).is_file())
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            return [self.page(text="==HELLO World 123==")]
        engine = SimpleNamespace(run_kosmos_single_image=run)
        with patch.object(synth, "load_engine", return_value=engine):
            self.assertEqual(self.call(synth, "--run-model", "--output-dir", str(target)), 0)
        report = (target / "result_summary.json").read_text()
        self.assertTrue(json.loads(report)["ok"])
        self.assertNotIn("HELLO", report)
        self.assertEqual(json.loads((target / "result.json").read_text())["_version"], 2)
        self.assertTrue((target / "result.integrity.json").is_file())

    def test_simple_cli_fails_on_unrecognized_reference_and_does_not_claim_pass(self):
        target = self.root / "bad"
        with patch.object(synth, "load_engine", return_value=SimpleNamespace(run_kosmos_single_image=lambda *a, **k: [self.page(text="gibberish")])):
            self.assertEqual(self.call(synth, "--run-model", "--output-dir", str(target)), 1)
        self.assertFalse((target / "result_summary.json").exists())

    def test_simple_model_failure_returns_nonzero_and_restores_environment(self):
        target = self.root / "loadfail"
        before = dict(os.environ)
        with patch.object(synth, "load_engine", side_effect=RuntimeError("weights missing")):
            self.assertEqual(self.call(synth, "--run-model", "--output-dir", str(target)), 1)
        self.assertEqual(dict(os.environ), before)

    def test_wrapped_truncation_detected_but_arbitrary_error_text_not_classified(self):
        engine = self.engine()
        original = RuntimeError("Kosmos generation likely truncated before completion: cap")
        wrapped = RuntimeError("page failed")
        wrapped.__cause__ = original
        self.assertTrue(recovery.is_truncation(engine, wrapped))
        self.assertFalse(recovery.is_truncation(engine, RuntimeError("CUDA error: out of memory")))
        wrapped.__cause__ = wrapped
        self.assertFalse(recovery.is_truncation(engine, wrapped))

    def test_run_once_actual_flags_and_current_api_signature(self):
        before = dict(os.environ)
        def run(pdf, output_dir, *, language, double_pages, selected_rotation):
            self.assertEqual(os.environ["TEXTUM_KOSMOS_TRUNCATION_RECOVERY"], "0")
            self.assertEqual(os.environ["TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK"], "0")
            return [self.page()]
        engine = self.engine(side_effect=run)
        with patch.object(recovery, "load_engine", return_value=engine):
            result = recovery.run_once(self.root / "dense.pdf", self.root / "off", enabled=False, pages=1, allow_summary=True)
        self.assertTrue(result["ok"])
        self.assertEqual(dict(os.environ), before)

    def test_run_once_catches_ocr_and_validation_errors_separately(self):
        for exception, expected in ((RuntimeError("Kosmos generation likely truncated before completion: cap"), True),
                                    (RuntimeError("weights missing"), False)):
            with patch.object(recovery, "load_engine", return_value=self.engine(side_effect=exception)):
                result = recovery.run_once(self.root / "dense.pdf", self.root / "off", enabled=False, pages=1, allow_summary=False)
                self.assertFalse(result["ok"])
                self.assertEqual(result["truncation"], expected)
        with patch.object(recovery, "load_engine", return_value=self.engine(return_value=[])):
            self.assertFalse(recovery.run_once(self.root / "dense.pdf", self.root / "off", enabled=True, pages=1, allow_summary=False)["ok"])

    def test_comparison_has_meaningful_success_failure_and_inconclusive_codes(self):
        on = {"ok": True, "tiling_pages": 1, "summary_pages": 0, "partial_pages": 0}
        self.assertEqual(recovery.comparison({"ok": False, "truncation": True}, on)[0], 0)
        self.assertEqual(recovery.comparison({"ok": True}, on)[0], 2)
        self.assertEqual(recovery.comparison({"ok": False, "truncation": False}, on)[0], 1)
        self.assertEqual(recovery.comparison({"ok": False, "truncation": True}, {"ok": False})[0], 1)
        on["tiling_pages"] = 0
        self.assertEqual(recovery.comparison({"ok": False, "truncation": True}, on)[0], 1)
        on["summary_pages"] = 1
        self.assertEqual(recovery.comparison({"ok": False, "truncation": True}, on)[0], 0)

    def test_recovery_cli_writes_off_on_summary_without_false_success(self):
        target = self.root / "recovery"
        off_error = RuntimeError("Kosmos generation likely truncated before completion: cap")
        engine = self.engine(side_effect=[off_error, [self.recovered()]])
        with patch.object(recovery, "make_pdf") as make_pdf, patch.object(recovery, "load_engine", return_value=engine):
            self.assertEqual(self.call(recovery, "--run-model", "--pages", "1", "--output-dir", str(target)), 0)
            make_pdf.assert_called_once()
        report = json.loads((target / "summary.json").read_text())
        self.assertEqual(report["exit_code"], 0)
        self.assertTrue(report["recovery_off"]["truncation"])
        self.assertEqual(report["recovery_on"]["tiling_pages"], 1)
        self.assertEqual(json.loads((target / "run_recovery_on" / "result.json").read_text())["_version"], 2)

    def test_recovery_cli_retains_nonzero_report_for_inconclusive_and_failure(self):
        for index, results, code in ((0, [[self.page()], [self.page()]], 2),
                                     (1, [RuntimeError("weights missing"), RuntimeError("weights missing")], 1)):
            target = self.root / f"run{index}"
            with patch.object(recovery, "make_pdf"), patch.object(recovery, "load_engine", return_value=self.engine(side_effect=results)):
                self.assertEqual(self.call(recovery, "--run-model", "--pages", "1", "--output-dir", str(target)), code)
            self.assertEqual(json.loads((target / "summary.json").read_text())["exit_code"], code)

    def test_summary_mode_is_explicit_and_on_only(self):
        states = []
        def run(*args, **kwargs):
            states.append((os.environ["TEXTUM_KOSMOS_TRUNCATION_RECOVERY"],
                           os.environ["TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK"], os.environ["TEXTUM_REQUIRE_FULL_RESULTS"]))
            if len(states) == 1:
                raise RuntimeError("Kosmos generation likely truncated before completion: cap")
            result = self.page()
            result["ocr_diagnostics"]["output_kind"] = "summary"
            return [result]
        with patch.object(recovery, "make_pdf"), patch.object(recovery, "load_engine", return_value=self.engine(side_effect=run)):
            self.assertEqual(self.call(recovery, "--run-model", "--pages", "1", "--allow-md-summary", "--output-dir", str(self.root / "summary")), 0)
        self.assertEqual(states, [("0", "0", "1"), ("1", "1", "0")])

    def test_invalid_pages_argument_rejected_before_generation(self):
        with self.assertRaises(SystemExit) as raised:
            self.call(recovery, "--run-model", "--pages", "0")
        self.assertEqual(raised.exception.code, 2)


class ResourceDiagnosticTests(unittest.TestCase):
    def setUp(self):
        SmokeToolTests.setUp(self)
        config = self.root / "ultralytics-config"
        config.mkdir()
        self.enterContext(patch.dict(os.environ, {"YOLO_CONFIG_DIR": str(config)}))
    page = SmokeToolTests.page
    call = SmokeToolTests.call

    def test_help_does_not_query_hardware_or_load_models(self):
        with patch.object(diagnostic, "policy_report", side_effect=AssertionError("queried")):
            with self.assertRaises(SystemExit) as raised:
                self.call(diagnostic, "--help")
        self.assertEqual(raised.exception.code, 0)

    def test_actual_cpu_policy_all_models_no_memory_queries_or_allocations(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "cuda_fault_reason", return_value=None), patch.object(resources.torch.cuda, "is_available", return_value=False), patch.object(resources.torch.cuda, "mem_get_info") as memory:
            report = diagnostic.policy_report(diagnostic.MODELS)
            self.assertTrue(report["ok"])
            self.assertEqual([row["device"] for row in report["decisions"]], ["cpu"] * 4)
            memory.assert_not_called()
            self.assertFalse(diagnostic.policy_report(["yolo"], require_cuda=True)["ok"])

    def test_source_input_dimensions_and_fp32_formula_without_allocating(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "select_model_device", return_value=("cpu", "No CUDA available")), patch.object(resources, "cuda_fault_reason", return_value=None):
            report = diagnostic.policy_report(diagnostic.MODELS)
        self.assertEqual([row["width"] for row in report["input_tensor_arithmetic"]], [512, 2048, 3500, 4096])
        for row in report["input_tensor_arithmetic"]:
            self.assertEqual(row["rgb_fp32_bytes"], row["width"] * row["height"] * 3 * 4)
        for row in report["decisions"]:
            self.assertEqual(row["required_bytes_heuristic"], resources.required_memory_bytes(row["model"]))

    def test_query_failure_is_not_successful_cpu_diagnostic(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "cuda_fault_reason", return_value=None), patch.object(resources.torch.cuda, "is_available", side_effect=RuntimeError("driver failed")):
            report = diagnostic.policy_report(["yolo"])
        self.assertFalse(report["ok"])
        self.assertIn("Cannot query", report["decisions"][0]["reason"])

    def test_poisoned_context_is_failed_diagnostic_without_more_cuda_queries(self):
        from app.utils import gpu_resource_manager as resources
        with patch.object(resources, "cuda_fault_reason", return_value="context fault"), patch.object(resources.torch.cuda, "is_available") as available:
            self.assertFalse(diagnostic.policy_report(["yolo"])["ok"])
            available.assert_not_called()

    def test_actual_supported_cuda_memory_boundary_and_insufficiency(self):
        from app.utils import gpu_resource_manager as resources
        needed = resources.required_memory_bytes("yolo")
        with patch.object(resources, "cuda_fault_reason", return_value=None), patch.object(resources.torch.cuda, "is_available", return_value=True), patch.object(resources.torch.cuda, "get_device_capability", return_value=(8, 6)), patch.object(resources.torch.cuda, "get_arch_list", return_value=["sm_86"]), patch.object(resources.torch.cuda, "mem_get_info", side_effect=[(needed, needed * 2), (needed - 1, needed * 2)]):
            self.assertTrue(diagnostic.policy_report(["yolo"], require_cuda=True)["ok"])
            report = diagnostic.policy_report(["yolo"])
            self.assertTrue(report["ok"])  # Normal resource-driven CPU fallback.
            self.assertEqual(report["decisions"][0]["device"], "cpu")

    def test_invalid_policy_result_fails_not_just_printed(self):
        from app.utils import gpu_resource_manager as resources
        for decision in (("bad", None), ("cpu", None), ("cuda", "reason")):
            with patch.object(resources, "select_model_device", return_value=decision):
                with self.assertRaises(ValueError):
                    diagnostic.policy_report(["yolo"])

    def test_default_cli_no_model_input_or_artifact_work(self):
        report = {"ok": True, "decisions": [], "input_tensor_arithmetic": []}
        with patch.object(diagnostic, "policy_report", return_value=report), patch.object(diagnostic, "infer", side_effect=AssertionError("model loaded")), patch.object(diagnostic, "output_directory", side_effect=AssertionError("write")):
            self.assertEqual(self.call(diagnostic), 0)

    def test_failed_preflight_blocks_inference_and_artifact_creation(self):
        with patch.object(diagnostic, "policy_report", return_value={"ok": False, "decisions": [], "input_tensor_arithmetic": []}), patch.object(diagnostic, "infer", side_effect=AssertionError("model loaded")):
            self.assertEqual(self.call(diagnostic, "--run-model", "--engine", "trocr", "--output-dir", str(self.root / "unused")), 1)
        self.assertFalse((self.root / "unused").exists())

    def test_argument_pairs_and_unknown_models_rejected_before_policy(self):
        for flags in (("--run-model",), ("--engine", "yolo"), ("--image", "file.png"), ("--output-dir", "unused"), ("--model", "unknown")):
            with patch.object(diagnostic, "policy_report", side_effect=AssertionError("queried")):
                with self.assertRaises(SystemExit) as raised:
                    self.call(diagnostic, *flags)
                self.assertEqual(raised.exception.code, 2)

    def test_real_enhancement_generated_input_and_side_by_side_dimensions(self):
        from PIL import Image
        input_path = self.root / "input.png"
        synth.make_image(input_path)
        before = input_path.read_bytes()
        result = diagnostic.enhancement_comparison(input_path, self.root)
        self.assertFalse(result["improved_detection_verified"])
        self.assertEqual(input_path.read_bytes(), before)
        with Image.open(self.root / "comparison.png") as image:
            self.assertEqual(image.size, (2800, 900))

    def test_enhancement_invalid_output_and_write_failure_propagate(self):
        from app.modules import preprocessing
        from PIL import Image
        source = self.root / "input.png"
        synth.make_image(source)
        with patch.object(preprocessing, "enhance_weak_strokes_for_yolo", return_value=None):
            with self.assertRaises(ValueError):
                diagnostic.enhancement_comparison(source, self.root)
        with patch.object(Image.Image, "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                diagnostic.enhancement_comparison(source, self.root)

    def test_external_input_is_explicit_read_only_and_outputs_are_separate(self):
        source = self.root / "private.png"
        synth.make_image(source)
        before = source.read_bytes()
        output = self.root / "results"
        report = {"ok": True, "decisions": [], "input_tensor_arithmetic": []}
        with patch.object(diagnostic, "policy_report", return_value=report), patch.object(diagnostic, "infer", return_value={"pages": 1}) as infer:
            self.assertEqual(self.call(diagnostic, "--run-model", "--engine", "trocr", "--image", str(source), "--output-dir", str(output)), 0)
            self.assertEqual(infer.call_args.args[1], source.resolve())
        self.assertEqual(source.read_bytes(), before)
        self.assertTrue((output / "resource_summary.json").exists())
        self.assertNotIn("private.png", self.stdout.getvalue())

    def test_missing_external_input_fails_without_output_creation(self):
        report = {"ok": True, "decisions": [], "input_tensor_arithmetic": []}
        output = self.root / "unused"
        with patch.object(diagnostic, "policy_report", return_value=report):
            self.assertEqual(self.call(diagnostic, "--enhancement-comparison", "--image", str(self.root / "missing.png"), "--output-dir", str(output)), 1)
        self.assertFalse(output.exists())

    def test_generated_input_and_offline_flags_restored_when_model_fails(self):
        before = dict(os.environ)
        output = self.root / "failure"
        def fail(engine, image, directory):
            self.assertTrue(image.exists())
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            raise RuntimeError("inference failed")
        with patch.object(diagnostic, "policy_report", return_value={"ok": True, "decisions": [], "input_tensor_arithmetic": []}), patch.object(diagnostic, "infer", side_effect=fail):
            self.assertEqual(self.call(diagnostic, "--run-model", "--engine", "churro3b", "--output-dir", str(output)), 1)
        self.assertEqual(dict(os.environ), before)
        self.assertFalse((output / "resource_summary.json").exists())

    def test_all_three_ocr_engine_routes_persist_current_v2_not_legacy(self):
        from app.modules import kosmos, trocr, churro3b
        for name, module, method in (("kosmos-2.5", kosmos, "run_kosmos_single_image"),
                                     ("trocr", trocr, "run_trocr_single_image"),
                                     ("churro3b", churro3b, "run_churro3b_single_image")):
            page = self.page()
            page["ocr_diagnostics"]["engine"] = name
            directory = self.root / name
            with patch.object(module, method, return_value=[page]) as run:
                result = diagnostic.infer(name, self.root / "input.png", directory)
            self.assertEqual(result["schema_version"], 2)
            self.assertEqual(json.loads((directory / "result.json").read_text())["pages"][0]["ocr_diagnostics"]["engine"], name)
            self.assertTrue((directory / "result.integrity.json").exists())
            self.assertEqual(run.call_args.kwargs["language"], "Unset")

    def test_yolo_requires_nonempty_valid_crops_and_boxes(self):
        import numpy as np
        from app.modules import yolo_segmentation as yolo
        good = {"line_image": np.zeros((2, 4, 3), dtype=np.uint8), "bbox": [0, 0, 4, 2]}
        with patch.object(yolo, "segment_lines_from_path_yolo", return_value=[good]):
            self.assertEqual(diagnostic.infer("yolo", self.root / "input.png", self.root)["detected_lines"], 1)
        for bad in ([], [{"line_image": np.zeros((0, 1)), "bbox": [0, 0, 1, 1]}],
                    [{"line_image": np.zeros((2, 4, 3)), "bbox": [4, 0, 1, 2]}]):
            with patch.object(yolo, "segment_lines_from_path_yolo", return_value=bad):
                with self.assertRaises(ValueError):
                    diagnostic.infer("yolo", self.root / "input.png", self.root)


if __name__ == "__main__":
    unittest.main()
