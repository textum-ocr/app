"""Tests for platform app data paths and mandatory legacy ~/.cache/textum-data migration."""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QKeyEvent
from PySide6.QtWidgets import QApplication, QWidget

from app.utils import app_paths
from app.utils.file_io import atomic_write_json
from app.utils.ocr_integrity import read_integrity, write_integrity
from app.views.migration_dialog import (
    MandatoryMigrationMessageBox,
    _MigrationHostWindow,
    run_legacy_migration_if_needed,
)


class AppPathsAndMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="textum-paths-")))

    def test_platform_data_paths(self):
        with patch.object(app_paths.platform, "system", return_value="Windows"), \
             patch.dict(os.environ, {"LOCALAPPDATA": str(self.tmp)}):
            self.assertEqual(app_paths.get_app_data_dir(), self.tmp / "textum-data")
            self.assertIsNone(app_paths.get_legacy_cache_data_dir())

        with patch.object(app_paths.platform, "system", return_value="Darwin"), \
             patch.object(app_paths.Path, "home", return_value=self.tmp):
            self.assertEqual(
                app_paths.get_app_data_dir(),
                self.tmp / "Library" / "Application Support" / "textum-data",
            )
            self.assertEqual(app_paths.get_legacy_cache_data_dir(), self.tmp / ".cache" / "textum-data")

        with patch.object(app_paths.platform, "system", return_value="Linux"), \
             patch.object(app_paths.Path, "home", return_value=self.tmp), \
             patch.dict(os.environ, {}, clear=False):
            env = dict(os.environ)
            env.pop("XDG_DATA_HOME", None)
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(app_paths.get_app_data_dir(), self.tmp / ".local" / "share" / "textum-data")

            xdg_dir = self.tmp / "custom-xdg"
            with patch.dict(os.environ, {"XDG_DATA_HOME": str(xdg_dir)}):
                self.assertEqual(app_paths.get_app_data_dir(), xdg_dir / "textum-data")

    def test_migration_moves_files_and_rewrites_default_working_dir_db_and_job_jsons(self):
        old_dir = self.tmp / ".cache" / "textum-data"
        new_dir = self.tmp / ".local" / "share" / "textum-data"
        (old_dir / "jobs").mkdir(parents=True)
        (old_dir / "processed_images" / "j1").mkdir(parents=True)
        (old_dir / "processed_images" / "j1" / "PAGE1.jpg").write_bytes(b"img")

        job_payload = {
            "_version": 2,
            "pages": [
                {
                    "page_id": "1",
                    "image_path": str(old_dir / "processed_images" / "j1" / "PAGE1.jpg"),
                    "done": False,
                    "lines": ["hello"],
                    "line_map": [0],
                    "original_annotated": [{"line_id": 0, "text": "hello", "bbox": [0, 0, 10, 10]}],
                    "ocr_diagnostics": {"engine": "kosmos-2.5", "status": "processed"},
                }
            ],
            "ocr_diagnostics": {
                "job_type": "printed",
                "input_type": "single_image",
                "input_pages": 1,
                "expected_pages": 1,
            },
        }
        old_job_json = old_dir / "jobs" / "j1.json"
        atomic_write_json(str(old_job_json), job_payload)
        write_integrity(old_job_json, job_payload)

        (old_dir / "settings.json").write_text(
            json.dumps({"working_directory": str(old_dir), "max_concurrent_jobs": 2}),
            encoding="utf-8",
        )

        db_path = old_dir / "jobs.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, json_path TEXT, input_path TEXT)")
        conn.execute(
            "INSERT INTO jobs (id, json_path, input_path) VALUES (?, ?, ?)",
            ("j1", str(old_dir / "jobs" / "j1.json"), str(old_dir / "seed" / "in.png")),
        )
        conn.execute(
            "INSERT INTO jobs (id, json_path, input_path) VALUES (?, ?, ?)",
            ("j2", "/elsewhere/jobs/j2.json", "/external/doc.pdf"),
        )
        conn.commit()
        conn.close()

        self.assertTrue(app_paths.needs_legacy_data_migration(old_dir, new_dir))
        with self.assertLogs("AppPaths", level="INFO") as logs:
            ok, _msg = app_paths.migrate_legacy_data_dir(old_dir, new_dir)
        self.assertTrue(ok)
        joined_logs = "\n".join(logs.output)
        self.assertIn("Starting legacy data directory migration", joined_logs)
        self.assertIn("Finished legacy data directory migration", joined_logs)
        self.assertFalse(old_dir.exists())

        migrated_json = new_dir / "jobs" / "j1.json"
        self.assertTrue(migrated_json.is_file())
        migrated_data = json.loads(migrated_json.read_text(encoding="utf-8"))
        expected_img_path = str(new_dir / "processed_images" / "j1" / "PAGE1.jpg")
        self.assertEqual(migrated_data["pages"][0]["image_path"], expected_img_path)
        self.assertTrue(Path(expected_img_path).is_file())
        # Integrity sidecar must remain valid after rewriting image_path.
        self.assertIsNotNone(read_integrity(migrated_json, verify_digest=True))

        migrated_settings = json.loads((new_dir / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(migrated_settings["working_directory"], str(new_dir))
        self.assertEqual(migrated_settings["max_concurrent_jobs"], 2)

        conn = sqlite3.connect(str(new_dir / "jobs.db"))
        rows = {row[0]: (row[1], row[2]) for row in conn.execute("SELECT id, json_path, input_path FROM jobs").fetchall()}
        conn.close()
        self.assertEqual(rows["j1"], (str(new_dir / "jobs" / "j1.json"), str(new_dir / "seed" / "in.png")))
        self.assertEqual(rows["j2"], ("/elsewhere/jobs/j2.json", "/external/doc.pdf"))
        self.assertFalse(app_paths.needs_legacy_data_migration(old_dir, new_dir))

    def test_migration_preserves_custom_working_directory(self):
        old_dir = self.tmp / ".cache" / "textum-data"
        new_dir = self.tmp / ".local" / "share" / "textum-data"
        custom_wd = self.tmp / "my-custom-jobs"
        old_dir.mkdir(parents=True)
        (old_dir / "settings.json").write_text(
            json.dumps({"working_directory": str(custom_wd)}),
            encoding="utf-8",
        )

        ok, _ = app_paths.migrate_legacy_data_dir(old_dir, new_dir)
        self.assertTrue(ok)
        migrated_settings = json.loads((new_dir / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(migrated_settings["working_directory"], str(custom_wd))

    def test_migration_skipped_when_new_dir_already_populated(self):
        old_dir = self.tmp / ".cache" / "textum-data"
        new_dir = self.tmp / ".local" / "share" / "textum-data"
        old_dir.mkdir(parents=True)
        new_dir.mkdir(parents=True)
        (old_dir / "settings.json").write_text("{}", encoding="utf-8")
        (new_dir / "settings.json").write_text("{}", encoding="utf-8")
        self.assertFalse(app_paths.needs_legacy_data_migration(old_dir, new_dir))

    def test_mandatory_migration_dialog_has_quit_button_blocks_close_and_uses_inter(self):
        old_dir = self.tmp / ".cache" / "textum-data"
        new_dir = self.tmp / ".local" / "share" / "textum-data"
        host = _MigrationHostWindow()
        dlg = MandatoryMigrationMessageBox(old_dir, new_dir, parent=host)
        try:
            self.assertFalse(bool(host.windowFlags() & Qt.WindowType.WindowCloseButtonHint))
            host_close = QCloseEvent()
            host.closeEvent(host_close)
            self.assertFalse(host_close.isAccepted())

            self.assertFalse(dlg.cancelButton.isHidden())
            self.assertEqual(dlg.cancelButton.text(), "Quit Textum")
            self.assertEqual(dlg.yesButton.text(), "Migrate Data")
            self.assertIs(dlg.buttonLayout.itemAt(0).widget(), dlg.cancelButton)
            self.assertIs(dlg.buttonLayout.itemAt(1).widget(), dlg.yesButton)
            self.assertIn("Inter", dlg.contentLabel.font().families())
            self.assertNotIn("PingFang SC", dlg.contentLabel.font().families())
            self.assertNotIn("Segoe UI", dlg.contentLabel.font().families())

            esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
            dlg.keyPressEvent(esc)
            self.assertFalse(esc.isAccepted())

            dlg_close = QCloseEvent()
            dlg.closeEvent(dlg_close)
            self.assertFalse(dlg_close.isAccepted())

            dlg.reject()
            self.assertTrue(dlg._quit_requested)
            self.assertFalse(dlg._accepted)
        finally:
            dlg.close()
            dlg.deleteLater()
            host.allow_close()
            host.close()
            host.deleteLater()

    def test_quit_textum_button_exits_without_migrating(self):
        old_dir = self.tmp / ".cache" / "textum-data"
        new_dir = self.tmp / ".local" / "share" / "textum-data"
        old_dir.mkdir(parents=True)
        (old_dir / "settings.json").write_text(json.dumps({"working_directory": str(old_dir)}), encoding="utf-8")

        def click_quit(self_dlg):
            self_dlg.cancelButton.click()
            return 0

        host = _MigrationHostWindow()
        try:
            with patch.object(MandatoryMigrationMessageBox, "exec", click_quit), \
                 self.assertLogs("MigrationDialog", level="INFO") as logs:
                ok, err = run_legacy_migration_if_needed(old_dir, new_dir, parent=host)
        finally:
            host.allow_close()
            host.close()
            host.deleteLater()

        self.assertFalse(ok)
        self.assertIsNotNone(err)
        joined = "\n".join(logs.output)
        self.assertIn("Opening legacy data directory migration dialog", joined)
        self.assertIn("User chose to quit Textum instead of migrating", joined)
        self.assertTrue((old_dir / "settings.json").is_file())
        self.assertFalse(new_dir.exists())

    def test_run_legacy_migration_prompts_before_migrating(self):
        old_dir = self.tmp / ".cache" / "textum-data"
        new_dir = self.tmp / ".local" / "share" / "textum-data"
        old_dir.mkdir(parents=True)
        (old_dir / "settings.json").write_text(json.dumps({"working_directory": str(old_dir)}), encoding="utf-8")

        events = []

        def fake_exec(self_dlg):
            # Old dir must NOT have been migrated before dialog is acknowledged.
            events.append(("dialog", old_dir.exists(), new_dir.exists()))
            self_dlg.accept()
            return 1

        host = QWidget()
        try:
            with patch.object(MandatoryMigrationMessageBox, "exec", fake_exec):
                ok, err = run_legacy_migration_if_needed(old_dir, new_dir, parent=host)
        finally:
            host.close()
            host.deleteLater()

        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(events, [("dialog", True, False)])
        self.assertTrue((new_dir / "settings.json").is_file())


if __name__ == "__main__":
    unittest.main()
