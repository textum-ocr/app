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
        import fitz
        target = self.root / "dense.pdf"
        recovery.make_pdf(target, 2)
        with fitz.open(target) as document:
            self.assertEqual(document.page_count, 2)
            self.assertAlmostEqual(document[0].rect.width, 595.2, delta=1)
            self.assertAlmostEqual(document[0].rect.height, 841.92, delta=1)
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


if __name__ == "__main__":
    unittest.main()
