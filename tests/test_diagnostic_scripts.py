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
            expected = self.root / ".cache/textum-data"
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


if __name__ == "__main__":
    unittest.main()
