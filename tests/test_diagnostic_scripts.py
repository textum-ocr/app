"""Offline audit tests: temporary SQLite/artifacts only, never installed jobs."""
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import audit_broken_jobs as audit
from scripts import reset_jobs_with_final_truncation as truncation
from scripts import summarize_integrity_manifest as summary
from app.utils.ocr_integrity import build_integrity_summary


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory(prefix="textum-audit-"))
        self.root = Path(self.directory).resolve()
        (self.root / "jobs").mkdir()
        (self.root / "processed_images").mkdir()
        self.source = self.root / "source.txt"
        self.source.write_text("source input remains untouched")
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY,name TEXT,status TEXT,json_path TEXT,input_path TEXT,start_time TEXT,end_time TEXT,error_message TEXT)")

    def add(self, job_id="job", *, data=None, raw=None, status="complete", path=None):
        target = self.root / "jobs" / f"{job_id}.json"
        if raw is not None:
            target.write_text(raw)
        else:
            target.write_text(json.dumps(data if data is not None else self.v2()))
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)", (
                job_id, "Example", status, str(path or target), str(self.source), "prior start", "prior end", None))
        return target

    def v2(self, text="normal OCR"):
        return {"_version": 2, "pages": [{"page_id": "1", "image_path": "PAGE1.jpg", "done": False,
            "lines": [text], "line_map": [0], "original_annotated": [{"line_id": 0, "text": text, "bbox": [1, 2, 10, 20]}]}]}

    def scan(self):
        db = audit.connect(self.root)
        try:
            return audit.scan(self.root, db)
        finally:
            db.close()

    def row(self, job_id="job"):
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.row_factory = sqlite3.Row
            return dict(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def cli(self, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return audit.main(["--data-root", str(self.root), *args])

    def test_valid_v2_and_successful_recovery_are_not_flagged(self):
        data = self.v2()
        data["pages"][0]["ocr_diagnostics"] = {"engine": "churro3b", "status": "processed",
            "output_kind": "full_transcription", "recovery_events": [{"kind": "cpu_retry", "reason": "CUDA error: illegal memory access",
            "device": "cpu", "succeeded": True}]}
        self.add(data=data)
        self.assertEqual(self.scan(), ([], 0))

    def test_all_source_error_signatures_are_explicitly_heuristic(self):
        for text in ("processing error: failed", "CUDA error: failed", "device-side assert triggered",
                     "TORCH_USE_CUDA_DSA", "Could not extract text."):
            value = audit.detect(self.v2(text))
            self.assertEqual(value[0], "heuristic_text_match")
            self.assertIn("legitimate content", value[1])
            self.assertEqual(value[2:4], (0, 0))

    def test_legacy_dict_and_list_are_audited_without_migration(self):
        for data in ({"text": ["processing error: failed"]}, [{"text": "CUDA error: failed"}]):
            self.assertEqual(audit.detect(data)[0], "heuristic_text_match")
        self.assertIsNone(audit.detect([{"text": ["legitimate historic text"]}]))

    def test_unreadable_invalid_and_unknown_schema_findings(self):
        self.add("bad-json", raw="{")
        self.add("bad-v2", data={"_version": 2, "pages": [{}]})
        self.add("unknown", data={"_version": 99, "pages": []})
        kinds = {item["kind"] for item in self.scan()[0]}
        self.assertEqual(kinds, {"unreadable_json", "invalid_v2", "unsupported_payload"})

    def test_active_error_is_flagged_without_scanning_recovery_history(self):
        data = self.v2()
        data["pages"][0]["ocr_diagnostics"] = {"engine": "trocr", "status": "error", "error": "failed"}
        self.assertEqual(audit.detect(data)[0], "active_error")

    def test_missing_files_and_unrecorded_paths_are_skipped_not_claimed_as_detected(self):
        self.add().unlink()
        self.assertEqual(self.scan(), ([], 1))
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("UPDATE jobs SET json_path=NULL")
        self.assertEqual(self.scan(), ([], 1))

    def test_default_audit_does_not_write_or_mutate(self):
        self.add(raw="{")
        before = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(self.cli(), 0)
        after = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse((self.root / "quarantine_corrupt_jobs").exists())

    def test_explicit_report_has_bounded_preview_and_never_overwrites(self):
        self.add(data=self.v2("CUDA error: " + "x" * 300))
        report = self.root / "audit.json"
        self.assertEqual(self.cli("--report", str(report)), 0)
        data = json.loads(report.read_text())
        self.assertEqual(len(data[0]["line_preview"]), 220)
        self.assertNotIn("snapshot", data[0])
        self.assertEqual(self.cli("--report", str(report)), 1)
        self.assertEqual(json.loads(report.read_text()), data)

    def test_apply_requires_ids_acknowledgement_and_explicit_destructive_options(self):
        for args in (("--apply",), ("--apply", "--job-id", "job"), ("--purge",), ("--requeue",)):
            with self.assertRaises(SystemExit) as error:
                self.cli(*args)
            self.assertEqual(error.exception.code, 2)

    def artifacts(self):
        sidecar = self.root / "jobs/job.integrity.json"
        sidecar.write_text("sidecar")
        images = self.root / "processed_images/job"
        images.mkdir()
        (images / "PAGE1.jpg").write_text("generated test artifact, not an image fixture")
        return sidecar, images

    def test_apply_quarantines_all_artifacts_and_only_updates_selected_job(self):
        result = self.add(raw="{")
        self.add("other")
        other = self.row("other")
        sidecar, images = self.artifacts()
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 0)
        self.assertFalse(result.exists())
        self.assertFalse(sidecar.exists())
        self.assertFalse(images.exists())
        backups = list((self.root / "quarantine_corrupt_jobs").glob("*/job/job.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(), "{")
        self.assertTrue((backups[0].parent / "job/PAGE1.jpg").exists())
        self.assertEqual(self.row()["status"], "error")
        self.assertIsNone(self.row()["json_path"])
        self.assertEqual(self.row("other"), other)
        self.assertEqual(self.source.read_text(), "source input remains untouched")

    def test_purge_requeue_is_explicit_and_does_not_start_ocr(self):
        self.add(raw="{")
        self.artifacts()
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job", "--purge", "--requeue"), 0)
        self.assertFalse(list((self.root / "quarantine_corrupt_jobs").rglob("job.json")))
        row = self.row()
        self.assertEqual(row["status"], "pending")
        self.assertIsNone(row["start_time"])
        self.assertIsNone(row["end_time"])
        self.assertIsNone(row["error_message"])

    def test_unknown_selected_id_aborts_entire_selection(self):
        result = self.add(raw="{")
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job", "--job-id", "unknown"), 1)
        self.assertTrue(result.exists())
        self.assertEqual(self.row()["status"], "complete")

    def test_running_jobs_prevent_apply_even_when_not_selected(self):
        result = self.add(raw="{")
        self.add("active", status="running")
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 1)
        self.assertTrue(result.exists())

    def test_changed_artifact_and_changed_row_are_rejected(self):
        target = self.add(raw="{")
        findings = self.scan()[0]
        target.write_text("changed")
        with self.assertRaisesRegex(ValueError, "artifacts changed"):
            audit.apply_actions(self.root, findings)
        findings = self.scan()[0]
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("UPDATE jobs SET status='cancelled'")
        with self.assertRaisesRegex(ValueError, "job changed"):
            audit.apply_actions(self.root, findings)

    def test_external_db_path_and_symlink_parents_are_never_followed(self):
        self.add(path=self.source)
        findings = self.scan()[0]
        self.assertEqual(findings[0]["kind"], "unsafe_or_unreadable_path")
        self.assertIsNone(findings[0]["snapshot"])
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 1)
        self.assertEqual(self.source.read_text(), "source input remains untouched")

    def test_linked_artifact_and_source_overlap_are_rejected(self):
        target = self.add(raw="{")
        target.unlink()
        target.symlink_to(self.source)
        self.assertEqual(self.scan()[0][0]["kind"], "unsafe_or_unreadable_path")
        target.unlink()
        target.write_text("{")
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("UPDATE jobs SET input_path=?", (str(target),))
        self.assertEqual(self.scan()[0][0]["kind"], "unsafe_or_unreadable_path")

    def test_failed_move_rolls_back_files_and_database(self):
        target = self.add(raw="{")
        self.artifacts()
        original = audit.os.rename
        calls = []
        def rename(src, dst):
            calls.append(src)
            if len(calls) == 2:
                raise OSError("move failed")
            return original(src, dst)
        with patch.object(audit.os, "rename", side_effect=rename):
            self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 1)
        self.assertTrue(target.exists())
        self.assertEqual(self.row()["status"], "complete")

    def test_failed_purge_retains_quarantine_after_database_commit(self):
        self.add(raw="{")
        self.artifacts()
        with patch.object(audit.shutil, "rmtree", side_effect=OSError("locked directory")):
            self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job", "--purge"), 1)
        self.assertEqual(self.row()["status"], "error")
        self.assertTrue(list((self.root / "quarantine_corrupt_jobs").glob("*/job/job/PAGE1.jpg")))

    def test_no_database_creation_when_root_or_database_missing(self):
        (self.root / "jobs.db").unlink()
        self.assertEqual(self.cli(), 1)
        self.assertFalse((self.root / "jobs.db").exists())

    def test_v2_dangling_line_map_is_reported_invalid(self):
        data = self.v2()
        data["pages"][0]["line_map"] = [99]
        self.assertEqual(audit.detect(data)[0], "invalid_v2")

    def test_default_root_reads_existing_preferences_without_creating_them(self):
        with patch.object(audit.Path, "home", return_value=self.root), patch.object(audit.sys, "platform", "darwin"):
            expected = self.root / "Library" / "Application Support" / "textum-data"
            self.assertEqual(audit.default_data_root(), expected)
            self.assertFalse(expected.exists())
            expected.mkdir(parents=True)
            settings = expected / "settings.json"
            settings.write_text(json.dumps({"working_directory": str(self.root)}))
            before = settings.read_bytes()
            self.assertEqual(audit.default_data_root(), self.root)
            self.assertEqual(settings.read_bytes(), before)

    def test_windows_default_root_uses_localappdata_without_creating_settings(self):
        with patch.object(audit.sys, "platform", "win32"), patch.dict(audit.os.environ, {"LOCALAPPDATA": str(self.root)}):
            self.assertEqual(audit.default_data_root(), self.root / "textum-data")
            self.assertFalse((self.root / "textum-data").exists())

    def test_apply_never_follows_nested_image_symlink_during_purge(self):
        self.add(raw="{")
        _, images = self.artifacts()
        (images / "external-link").symlink_to(self.source)
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job", "--purge"), 0)
        self.assertEqual(self.source.read_text(), "source input remains untouched")

    def test_quarantine_symlink_and_unsafe_ids_are_rejected(self):
        result = self.add(raw="{")
        (self.root / "quarantine_corrupt_jobs").symlink_to(self.root / "jobs", target_is_directory=True)
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 1)
        self.assertTrue(result.exists())
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("UPDATE jobs SET id='../escape'")
        self.assertIsNone(self.scan()[0][0]["snapshot"])

    def test_database_symlink_is_rejected(self):
        database = self.root / "jobs.db"
        moved = self.root / "actual.db"
        database.rename(moved)
        database.symlink_to(moved)
        self.assertEqual(self.cli(), 1)

    def test_report_cannot_redirect_into_artifacts_or_settings(self):
        self.add(raw="{")
        (self.root / "alias").symlink_to(self.root / "jobs", target_is_directory=True)
        self.assertEqual(self.cli("--report", str(self.root / "alias/new.json")), 1)
        self.assertFalse((self.root / "jobs/new.json").exists())
        self.assertEqual(self.cli("--report", str(self.root / "settings.json")), 1)
        self.assertFalse((self.root / "settings.json").exists())

    def test_database_commit_failure_restores_artifacts_and_rows(self):
        self.add(raw="{")
        self.artifacts()
        original = audit.connect
        class Connection:
            def __init__(self, wrapped):
                self.wrapped = wrapped
            def __getattr__(self, name):
                return getattr(self.wrapped, name)
            def commit(self):
                raise OSError("commit failed")
        def connect(root, *, writable=False):
            db = original(root, writable=writable)
            return Connection(db) if writable else db
        with patch.object(audit, "connect", new=connect):
            self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 1)
        self.assertEqual((self.root / "jobs/job.json").read_text(), "{")
        self.assertEqual(self.row()["status"], "complete")
        self.assertTrue((self.root / "processed_images/job/PAGE1.jpg").exists())

    def test_selected_audit_does_not_open_unselected_results(self):
        self.add(raw="{")
        other = self.add("other")
        original = Path.read_text
        def read(path, *args, **kwargs):
            if path == other:
                raise AssertionError("Opened an unselected result")
            return original(path, *args, **kwargs)
        with patch.object(Path, "read_text", new=read):
            self.assertEqual(self.cli("--job-id", "job"), 0)
        self.assertIn("Findings: 1", self.stdout.getvalue())

    def test_artifacts_used_as_another_jobs_input_are_not_removed(self):
        result = self.add(raw="{")
        self.add("dependent")
        _, images = self.artifacts()
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("UPDATE jobs SET input_path=? WHERE id='dependent'", (str(images / "PAGE1.jpg"),))
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", "job"), 1)
        self.assertTrue(result.exists())
        self.assertTrue((images / "PAGE1.jpg").exists())
        self.assertEqual(self.row()["status"], "complete")

    def test_untrusted_ocr_preview_does_not_emit_terminal_control_sequences(self):
        self.add(data=self.v2("CUDA error: \x1b[31mtext\rhidden"))
        self.assertEqual(self.cli(), 0)
        self.assertNotIn("\x1b", self.stdout.getvalue())
        self.assertIn(r"\x1b", self.stdout.getvalue())


class TruncationResetTests(unittest.TestCase):
    setUp = AuditTests.setUp
    add = AuditTests.add
    row = AuditTests.row
    v2 = AuditTests.v2
    job = "12345678-1234-1234-1234-123456789abc"
    other = "87654321-1234-1234-1234-123456789abc"

    def line(self, message, *, scope=None, logger="Kosmos", level="INFO"):
        prefix = f"[{scope}] " if scope is not None else ""
        return f"[2026-10-16 12:00:00,000] {prefix}{logger} {level}: {message}\n"

    def start(self, job=None):
        job = job or self.job
        return self.line("starting job (type: printed) on input path source", scope=job[:8], logger="JobController")

    def page(self, job=None, *, page="1", truncated=True, summary=True, finish=True):
        job = job or self.job
        scope = f"{job[:8]}_page_{page}"
        text = self.line(f"page OCR started: C:\\data\\processed_images\\{job}\\PAGE{page}.jpg", scope=scope)
        if summary:
            label = "TRUNCATED SUMMARY: decoder context limit hit" if truncated else "SUMMARY: not a full transcription"
            text += self.line(f"Kosmos Markdown fallback: [{label}]", scope=scope, level="WARNING")
        if finish:
            text += self.line("page OCR finished (3 line(s))", scope=scope)
        return text

    def log(self, text, name="log.txt"):
        (self.root / name).write_text(text, encoding="utf-8")

    def collect(self):
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.row_factory = sqlite3.Row
            rows = [dict(row) for row in db.execute(f"SELECT {audit.COLUMNS} FROM jobs")]
        return truncation.collect(self.root, rows), rows

    def cli(self, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return truncation.main(["--data-root", str(self.root), *args])

    def prepare(self, **kwargs):
        self.add(self.job)
        self.log(self.start() + self.page(**kwargs))

    def test_current_scoped_completed_truncation_is_flagged(self):
        self.prepare()
        (counts, ignored, _), _ = self.collect()
        self.assertEqual(counts, {self.job: {"md_trunc_warn_pages": 1, "md_fallback_pages": 1}})
        self.assertEqual(ignored, 0)

    def test_default_is_read_only_even_with_findings(self):
        self.prepare()
        before = self.row(self.job)
        snapshot = {p.name: p.read_bytes() for p in self.root.iterdir() if p.is_file()}
        self.assertEqual(self.cli(), 0)
        self.assertIn("jobs_flagged 1", self.stdout.getvalue())
        self.assertEqual(self.row(self.job), before)
        self.assertEqual(snapshot, {p.name: p.read_bytes() for p in self.root.iterdir() if p.is_file()})

    def test_explicit_reset_changes_only_selected_db_metadata(self):
        self.prepare()
        self.add(self.other)
        other = self.row(self.other)
        files = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.name != "jobs.db"}
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", self.job), 0)
        row = self.row(self.job)
        self.assertEqual(row["status"], "pending")
        for name in ("start_time", "end_time", "error_message", "json_path"):
            self.assertIsNone(row[name])
        self.assertEqual(row["input_path"], str(self.source))
        self.assertEqual(self.row(self.other), other)
        self.assertEqual(files, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.name != "jobs.db"})
        self.assertIn("next worker run discards", self.stdout.getvalue())

    def test_no_result_sidecar_or_image_reads(self):
        self.prepare()
        original = Path.open
        def metadata_only(path, *args, **kwargs):
            if path.name not in {"log.txt"}:
                raise AssertionError(f"Unexpected file access: {path.name}")
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", metadata_only):
            self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", self.job), 0)

    def test_summary_opt_in_env_and_explicit_override(self):
        self.prepare(truncated=False)
        with patch.dict("os.environ", {"TEXTUM_RESET_INCLUDE_MD_FALLBACK": "0"}):
            self.assertEqual(self.cli(), 0)
            self.assertIn("jobs_flagged 0", self.stdout.getvalue())
            self.assertEqual(self.cli("--include-md-fallback"), 0)
            self.assertIn("jobs_flagged 1", self.stdout.getvalue())
        with patch.dict("os.environ", {"TEXTUM_RESET_INCLUDE_MD_FALLBACK": "YES"}):
            self.assertEqual(self.cli(), 0)
            self.assertIn("jobs_flagged 1", self.stdout.getvalue())
            self.assertEqual(self.cli("--no-include-md-fallback"), 0)
            self.assertIn("jobs_flagged 0", self.stdout.getvalue())

    def test_incomplete_or_rejected_page_not_counted(self):
        self.prepare(finish=False)
        self.assertEqual(self.collect()[0][0], {})

    def test_review_only_or_missing_attempt_start_not_counted(self):
        self.add(self.job)
        self.log(self.page())
        self.assertEqual(self.collect()[0][0], {})
        self.assertGreater(self.collect()[0][1], 0)

    def test_review_after_job_finish_not_counted(self):
        self.add(self.job)
        self.log(self.start() + self.page(summary=False)
                 + self.line("job completed successfully. Result written to result", scope=self.job[:8], logger="JobController")
                 + self.page())
        self.assertEqual(self.collect()[0][0], {})

    def test_review_after_job_cancel_not_counted(self):
        self.add(self.job)
        self.log(self.start() + self.line("job cancelled; skipping result write.", scope=self.job[:8], logger="JobController")
                 + self.page())
        self.assertEqual(self.collect()[0][0], {})

    def test_later_clean_job_attempt_supersedes_old_warning(self):
        self.prepare()
        self.log(self.start() + self.page() + self.start() + self.page(summary=False))
        self.assertEqual(self.collect()[0][0], {})

    def test_clean_page_retry_supersedes_rejected_summary(self):
        self.prepare()
        self.log(self.start() + self.page(finish=False) + self.page(summary=False))
        self.assertEqual(self.collect()[0][0], {})

    def test_interleaved_scoped_jobs_and_pages_do_not_cross_attribute(self):
        self.add(self.job)
        self.add(self.other)
        self.log(self.start() + self.start(self.other) + self.page(finish=False)
                 + self.page(self.other, summary=False)
                 + self.line("page OCR finished (3 line(s))", scope=self.job[:8] + "_page_1")
                 + self.page(page="2", truncated=False))
        counts = self.collect()[0][0]
        self.assertEqual(counts, {self.job: {"md_trunc_warn_pages": 1, "md_fallback_pages": 2}})

    def test_ambiguous_short_prefix_is_not_resolved_even_with_path(self):
        self.prepare()
        self.add("12345678-9999-1234-1234-123456789abc")
        self.assertEqual(self.collect()[0][0], {})

    def test_mismatching_full_path_id_invalidates_scoped_page(self):
        self.prepare()
        self.log(self.start() + self.page().replace(f"processed_images\\{self.job}", f"processed_images\\{self.other}"))
        self.assertEqual(self.collect()[0][0], {})

    def test_rotation_boundary_and_numeric_order(self):
        self.add(self.job)
        lines = (self.start() + self.page()).splitlines(keepends=True)
        self.log(lines[0], "log.txt.10")
        self.log(lines[1], "log.txt.2")
        self.log(lines[2], "log.txt.1")
        self.log(lines[3])
        self.assertEqual(self.collect()[0][0][self.job]["md_trunc_warn_pages"], 1)

    def legacy(self, *, done="1", extra=""):
        return (self.line(f"[JobWorker] Starting job {self.job} (type: printed)", logger="JobController")
                + self.line(f"run_kosmos_pdf: running ocr on image 1/1: /data/processed_images/{self.job}/PAGE1.jpg (RAM: 123MB)")
                + self.line("Kosmos truncation persisted after tiling attempts; attempting <md> fallback (no regions)", level="WARNING")
                + self.line("Kosmos <md> output truncated; returning partial markdown output", level="WARNING")
                + extra + self.line(f"run_kosmos_pdf: completed image {done}, RAM: 123MB"))

    def test_source_legacy_serial_log_is_supported(self):
        self.add(self.job)
        self.log(self.legacy())
        self.assertEqual(self.collect()[0][0][self.job]["md_trunc_warn_pages"], 1)

    def test_source_legacy_mismatched_done_is_not_counted(self):
        self.add(self.job)
        self.log(self.legacy(done="2"))
        self.assertEqual(self.collect()[0][0], {})

    def test_source_legacy_overlap_is_not_attributed(self):
        self.add(self.job)
        self.add(self.other)
        extra = self.line(f"[JobWorker] Starting job {self.other} (type: printed)", logger="JobController")
        self.log(self.legacy(extra=extra))
        self.assertEqual(self.collect()[0][0], {})

    def test_source_legacy_unknown_job_also_invalidates_unscoped_cursor(self):
        self.add(self.job)
        extra = self.line(f"[JobWorker] Starting job {self.other} (type: printed)", logger="JobController")
        self.log(self.legacy(extra=extra))
        self.assertEqual(self.collect()[0][0], {})

    def test_tracebacks_and_generic_truncation_recovery_are_not_markers(self):
        self.prepare(summary=False)
        self.log(self.start() + self.page(summary=False, finish=False)
                 + "Kosmos <md> output truncated\n"
                 + self.line("Retrying Kosmos page on CPU: Kosmos <md> output truncated", scope=self.job[:8] + "_page_1", level="WARNING")
                 + self.line("Kosmos <md> output truncated", scope=self.job[:8] + "_page_1", logger="Other", level="WARNING")
                 + self.line("page OCR finished (2 line(s))", scope=self.job[:8] + "_page_1"))
        self.assertEqual(self.collect()[0][0], {})

    def test_unknown_or_unflagged_selection_refused_without_partial_update(self):
        self.prepare()
        self.add(self.other)
        for selection in (self.other, "unknown", self.job[:8]):
            self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", self.job, "--job-id", selection), 1)
            self.assertEqual(self.row(self.job)["status"], "complete")

    def test_running_job_anywhere_blocks_apply(self):
        self.prepare()
        self.add(self.other, status="running")
        self.assertEqual(self.cli("--apply", "--app-closed", "--job-id", self.job), 1)
        self.assertEqual(self.row(self.job)["status"], "complete")

    def test_apply_requires_acknowledgement_ids_and_no_dry_run(self):
        for flags in (("--apply",), ("--apply", "--app-closed"), ("--apply", "--job-id", self.job), ("--apply", "--dry-run")):
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
                self.cli(*flags)
            self.assertEqual(raised.exception.code, 2)

    def test_missing_database_or_logs_does_not_create_them(self):
        self.assertEqual(self.cli(), 1)
        self.assertFalse((self.root / "log.txt").exists())
        (self.root / "jobs.db").unlink()
        self.assertEqual(self.cli(), 1)
        self.assertFalse((self.root / "jobs.db").exists())

    def test_invalid_database_id_fails_without_guessing_scope(self):
        self.prepare()
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("INSERT INTO jobs (id) VALUES (NULL)")
        self.assertEqual(self.cli(), 1)
        self.assertIn("Invalid DB job ID", self.stderr.getvalue())

    def test_linked_log_refused(self):
        self.prepare()
        (self.root / "log.txt").rename(self.root / "external-log")
        (self.root / "log.txt").symlink_to(self.root / "external-log")
        self.assertEqual(self.cli(), 1)

    def test_changed_log_after_scan_blocks_apply(self):
        self.prepare()
        (_, _, snapshot), rows = self.collect()
        with (self.root / "log.txt").open("a") as stream:
            stream.write("changed\n")
        with self.assertRaisesRegex(ValueError, "Logs changed"):
            truncation.reset(self.root, {self.job}, rows, snapshot)
        self.assertEqual(self.row(self.job)["status"], "complete")

    def test_changed_log_during_scan_blocks_audit(self):
        self.prepare()
        actual = truncation.log_snapshot(self.root)
        with patch.object(truncation, "log_snapshot", side_effect=[actual, ()]):
            self.assertEqual(self.cli(), 1)

    def test_changed_row_rolls_back_all_selected_updates(self):
        self.prepare()
        self.add(self.other)
        self.log(self.start() + self.page() + self.start(self.other) + self.page(self.other))
        (_, _, snapshot), rows = self.collect()
        with sqlite3.connect(self.root / "jobs.db") as db:
            db.execute("UPDATE jobs SET name='changed' WHERE id=?", (self.other,))
        with self.assertRaisesRegex(ValueError, "row changed"):
            truncation.reset(self.root, {self.job, self.other}, rows, snapshot)
        self.assertEqual(self.row(self.job)["status"], "complete")
        self.assertEqual(self.row(self.other)["status"], "complete")

    def test_added_id_after_prefix_resolution_blocks_apply(self):
        self.prepare()
        (_, _, snapshot), rows = self.collect()
        self.add("12345678-9999-1234-1234-123456789abc")
        with self.assertRaisesRegex(ValueError, "DB IDs changed"):
            truncation.reset(self.root, {self.job}, rows, snapshot)
        self.assertEqual(self.row(self.job)["status"], "complete")

    def test_settings_root_helper_used_without_constructing_settings(self):
        self.prepare()
        with patch.object(truncation, "default_data_root", return_value=self.root) as default:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(truncation.main([]), 0)
            default.assert_called_once_with()


class IntegritySummaryTests(unittest.TestCase):
    setUp = AuditTests.setUp
    add = AuditTests.add
    v2 = AuditTests.v2

    def record(self, job_id="job", *, expected=1, flags=None, legacy=False):
        job = self.v2("PRIVATE OCR TEXT")
        job["ocr_diagnostics"] = {"expected_pages": expected, "input_pages": 1}
        record = build_integrity_summary(job_id, job)
        if flags:
            record["flags"].update(flags)
        if legacy:
            record.pop("_version")
            for key in summary.EXTRA_FLAGS:
                record["flags"].pop(key)
            record["pages_match_expected"] = expected == 1 if expected else None
        return record

    def sidecar(self, job_id="job", *, record=None, raw=None):
        path = self.root / "jobs" / f"{job_id}.integrity.json"
        path.write_text(raw if raw is not None else json.dumps(record if record is not None else self.record(job_id)), encoding="utf-8")
        return path

    def cli(self, *args):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
            return summary.main(["--data-root", str(self.root), *args])

    def test_current_real_builder_metadata_without_result_file(self):
        self.sidecar()
        self.assertEqual(self.cli(), 0)
        self.assertIn("jobs_total 1", self.stdout.getvalue())
        self.assertIn("jobs_full_ok 1", self.stdout.getvalue())
        self.assertIn("metadata_only_unverified True", self.stdout.getvalue())
        self.assertFalse((self.root / "jobs" / "job.json").exists())

    def test_source_legacy_sidecar_supported_without_migration(self):
        self.sidecar(record=self.record(legacy=True))
        before = (self.root / "jobs" / "job.integrity.json").read_bytes()
        self.assertEqual(self.cli(), 0)
        self.assertIn("jobs_full_ok 1", self.stdout.getvalue())
        self.assertEqual((self.root / "jobs" / "job.integrity.json").read_bytes(), before)

    def test_source_counters_and_source_full_ok_metric(self):
        cases = {"clean": {}, "error": {"any_error": True}, "summary": {"any_md_fallback": True},
                 "partial": {"any_md_fallback": True, "any_md_truncated": True}, "tiled": {"any_tiling_recovery": True},
                 "duplicate": {"duplicate_page_ids": True}, "fewer": {"fewer_generated_than_input": True}}
        for job_id, flags in cases.items():
            self.sidecar(job_id, record=self.record(job_id, flags=flags))
        self.sidecar("mismatch", record=self.record("mismatch", expected=2))
        self.sidecar("unknown", record=self.record("unknown", expected=None))
        self.assertEqual(self.cli(), 0)
        output = self.stdout.getvalue()
        for value in ("jobs_total 9", "jobs_full_ok 4", "jobs_pages_mismatch 1", "jobs_any_error 1",
                      "jobs_any_md_fallback 2", "jobs_any_md_truncated 1", "jobs_any_tiling_recovery 1",
                      "jobs_duplicate_page_ids 1", "jobs_fewer_generated_than_input 1", "jobs_not_full_ok 5"):
            self.assertIn(value, output)

    def test_empty_and_missing_jobs_directory_preserve_exit_two(self):
        self.assertEqual(self.cli(), 2)
        (self.root / "jobs").rmdir()
        self.assertEqual(self.cli(), 2)
        self.assertFalse((self.root / "jobs").exists())

    def test_no_database_or_log_required_without_filter(self):
        self.sidecar()
        (self.root / "jobs.db").unlink()
        self.assertEqual(self.cli(), 0)
        self.assertFalse((self.root / "jobs.db").exists())
        self.assertFalse((self.root / "log.txt").exists())

    def test_invalid_sidecars_are_counted_not_silently_certified(self):
        for job_id, raw in (("broken", "{"), ("list", "[]"), ("null", "null"), ("empty", "{}")):
            self.sidecar(job_id, raw=raw)
        self.assertEqual(self.cli(), 2)
        self.assertIn("sidecars_invalid 4", self.stdout.getvalue())
        self.sidecar()
        self.assertEqual(self.cli(), 0)
        self.assertIn("sidecars_invalid 4", self.stdout.getvalue())
        self.assertIn("jobs_total 1", self.stdout.getvalue())

    def test_invalid_consumed_shapes_and_types(self):
        for field, value in (("flags", []), ("flags", {"any_error": False}),
                             ("pages_match_expected", "true"), ("pages_match_expected", 1),
                             ("result_pages", True), ("result_pages", -1), ("expected_pages", "1"),
                             ("expected_pages", False), ("expected_pages", -1), ("_version", 2), ("_version", True)):
            record = self.record()
            record[field] = value
            self.assertFalse(summary.valid_record(record, "job"), (field, value))
        for key in (*summary.SOURCE_FLAGS, *summary.EXTRA_FLAGS):
            record = self.record()
            record["flags"][key] = "false"
            self.assertFalse(summary.valid_record(record, "job"))
        for field in ("job_id", "expected_pages", "result_pages", "pages_match_expected"):
            record = self.record()
            record.pop(field)
            self.assertFalse(summary.valid_record(record, "job"))

    def test_filename_and_embedded_id_must_match(self):
        self.sidecar("one", record=self.record("other"))
        self.assertEqual(self.cli(), 2)
        self.assertIn("invalid_job_id 'one'", self.stdout.getvalue())

    def test_expected_zero_is_known_in_current_and_unknown_in_source(self):
        current = self.record(expected=0)
        self.assertIs(current["pages_match_expected"], False)
        self.assertTrue(summary.valid_record(current, "job"))
        legacy = self.record(expected=0, legacy=True)
        self.assertIsNone(legacy["pages_match_expected"])
        self.assertTrue(summary.valid_record(legacy, "job"))
        current["pages_match_expected"] = True
        self.assertFalse(summary.valid_record(current, "job"))

    def test_unknown_page_count_not_full_ok(self):
        self.sidecar(record=self.record(expected=None))
        self.assertEqual(self.cli(), 0)
        self.assertIn("jobs_full_ok 0", self.stdout.getvalue())
        self.assertIn("jobs_pages_mismatch 0", self.stdout.getvalue())

    def test_only_direct_sidecars_read_and_no_data_written(self):
        self.sidecar()
        (self.root / "jobs" / "unrelated.json").write_text("PRIVATE OCR TEXT")
        nested = self.root / "jobs" / "nested"
        nested.mkdir()
        (nested / "secret.integrity.json").write_text("PRIVATE NESTED TEXT")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        original = Path.open
        def sidecars_only(path, *args, **kwargs):
            self.assertEqual(path, self.root / "jobs" / "job.integrity.json")
            self.assertNotIn("w", args[0] if args else "r")
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", sidecars_only):
            self.assertEqual(self.cli(), 0)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_stale_or_missing_result_not_opened_statted_or_hashed(self):
        record = self.record()
        record["result_sha256"] = "old digest"
        record["result_signature"] = [1, 2, 3, 4]
        self.sidecar(record=record)
        original = Path.stat
        def metadata_stat(path, *args, **kwargs):
            if path.name == "job.json":
                raise AssertionError("Result must never be statted")
            return original(path, *args, **kwargs)
        with patch.object(Path, "stat", metadata_stat):
            self.assertEqual(self.cli(), 0)
        self.assertIn("metadata_only_unverified True", self.stdout.getvalue())

    def test_no_sensitive_values_echoed_even_from_extra_fields(self):
        record = self.record(flags={"any_error": True})
        record.update(input_path="PRIVATE INPUT PATH", lines=["PRIVATE OCR TEXT"], error="PRIVATE ERROR")
        self.sidecar(record=record)
        self.assertEqual(self.cli(), 0)
        self.assertNotIn("PRIVATE", self.stdout.getvalue() + self.stderr.getvalue())

    def test_terminal_control_characters_in_ids_escaped(self):
        job_id = "job\x1b[31m"
        self.sidecar(job_id, record=self.record(job_id, flags={"any_error": True}))
        self.assertEqual(self.cli(), 0)
        self.assertNotIn("\x1b", self.stdout.getvalue())
        self.assertIn(r"\x1b", self.stdout.getvalue())

    def test_not_full_ok_id_output_bounded_to_fifty(self):
        for index in range(52):
            job_id = f"job-{index:02d}"
            self.sidecar(job_id, record=self.record(job_id, flags={"any_error": True}))
        self.assertEqual(self.cli(), 0)
        self.assertIn("jobs_not_full_ok 52", self.stdout.getvalue())
        self.assertIn("'job-49'", self.stdout.getvalue())
        self.assertNotIn("'job-50'", self.stdout.getvalue())
        self.assertIn(" ...", self.stdout.getvalue())

    def test_linked_jobs_directory_or_sidecar_refused(self):
        sidecar = self.sidecar()
        target = self.root / "elsewhere"
        sidecar.rename(target)
        sidecar.symlink_to(target)
        self.assertEqual(self.cli(), 1)
        sidecar.unlink()
        (self.root / "jobs").rmdir()
        (self.root / "jobs").symlink_to(self.root / "processed_images", target_is_directory=True)
        self.assertEqual(self.cli(), 1)

    def test_unreadable_sidecar_is_operational_failure(self):
        self.sidecar()
        with patch.object(Path, "open", side_effect=PermissionError("access denied")):
            self.assertEqual(self.cli(), 1)

    def test_sidecar_changed_during_read_is_operational_failure(self):
        path = self.sidecar()
        original = json.load
        def changing(stream):
            record = original(stream)
            path.write_text("{}")
            return record
        with patch.object(summary.json, "load", side_effect=changing):
            self.assertEqual(self.cli(), 1)
        self.assertIn("changed during read", self.stderr.getvalue())

    def test_flagged_filter_uses_selected_root_and_rotated_logs(self):
        job_id = TruncationResetTests.job
        self.add(job_id)
        self.sidecar(job_id)
        self.sidecar("other")
        helper = TruncationResetTests()
        text = helper.start() + helper.page()
        lines = text.splitlines(keepends=True)
        (self.root / "log.txt.1").write_text("".join(lines[:-1]))
        (self.root / "log.txt").write_text(lines[-1])
        # A default root must never override the explicitly selected root.
        with patch.object(summary, "default_data_root", side_effect=AssertionError("wrong root")):
            self.assertEqual(self.cli("--flagged-only"), 0)
        self.assertIn("jobs_total 1", self.stdout.getvalue())

    def test_flagged_filter_excludes_summary_even_if_reset_env_enables_it(self):
        job_id = TruncationResetTests.job
        self.add(job_id)
        self.sidecar(job_id)
        helper = TruncationResetTests()
        (self.root / "log.txt").write_text(helper.start() + helper.page(truncated=False))
        with patch.dict("os.environ", {"TEXTUM_RESET_INCLUDE_MD_FALLBACK": "1"}):
            self.assertEqual(self.cli("--flagged-only"), 2)

    def test_flagged_filter_missing_log_or_db_fails_not_empty_success(self):
        self.sidecar()
        self.assertEqual(self.cli("--flagged-only"), 1)
        (self.root / "jobs.db").unlink()
        self.assertEqual(self.cli("--flagged-only"), 1)
        self.assertFalse((self.root / "jobs.db").exists())

    def test_flagged_filter_no_matches_preserves_exit_two(self):
        self.sidecar()
        (self.root / "log.txt").write_text("")
        self.assertEqual(self.cli("--flagged-only"), 2)

    def test_flagged_filter_respects_prefix_collisions_with_sidecarless_jobs(self):
        job_id = TruncationResetTests.job
        self.add(job_id)
        self.add("12345678-9999-1234-1234-123456789abc")
        self.sidecar(job_id)
        helper = TruncationResetTests()
        (self.root / "log.txt").write_text(helper.start() + helper.page())
        self.assertEqual(self.cli("--flagged-only"), 2)
        self.assertIn("ignored_unattributed_events", self.stdout.getvalue())

    def test_existing_platform_root_helper_used_without_settings_creation(self):
        self.sidecar()
        with patch.object(summary, "default_data_root", return_value=self.root) as default:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(summary.main([]), 0)
            default.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
