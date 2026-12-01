"""Tests for QFluentWidgets StartJobDialog and RenameJobDialog."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import MessageBoxBase

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class FluentDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def _button_order(self, dialog: MessageBoxBase) -> list[str]:
        return [
            dialog.buttonLayout.itemAt(i).widget().text()
            for i in range(dialog.buttonLayout.count())
            if dialog.buttonLayout.itemAt(i).widget() is not None
        ]

    def test_start_job_dialog_uses_fluent_messagebox_base_and_button_order(self) -> None:
        from app.views.home_view import StartJobDialog

        host = QWidget()
        host.resize(1200, 800)
        try:
            dlg = StartJobDialog(host, job_type="handwritten")
            self.assertIsInstance(dlg, MessageBoxBase)
            self.assertIn("Handwritten", dlg.title_label.text())
            self.assertEqual(self._button_order(dlg), ["Cancel", "Start Job"])
            self.assertFalse(dlg.yesButton.isEnabled())
            self.assertFalse(dlg.validate())

            with TemporaryDirectory() as tmp:
                img_path = str(Path(tmp) / "page.png")
                Image.new("RGB", (64, 48), "white").save(img_path)
                with patch(
                    "app.views.home_view.QFileDialog.getOpenFileName",
                    return_value=(img_path, ""),
                ):
                    dlg.select_input_type("single_image")

                self.assertTrue(dlg.yesButton.isEnabled())
                self.assertEqual(dlg.selected_type, "single_image")
                self.assertEqual(dlg.selected_path, img_path)
                dlg.name_edit.setText("Diary 1901")
                self.assertTrue(dlg.validate())
                self.assertEqual(dlg.job_name, "Diary 1901")
            dlg.close()
        finally:
            host.close()
            host.deleteLater()

    def test_rename_job_dialog_uses_fluent_messagebox_base_and_returns_name(self) -> None:
        from app.views.job_control_view import RenameJobDialog

        host = QWidget()
        host.resize(1000, 700)
        try:
            dlg = RenameJobDialog(initial_name="Old Name", parent=host)
            self.assertIsInstance(dlg, MessageBoxBase)
            self.assertEqual(dlg.title_label.text(), "Rename Job")
            self.assertEqual(self._button_order(dlg), ["Cancel", "Use this Name"])
            self.assertEqual(dlg.name_edit.text(), "Old Name")

            dlg.name_edit.setText("New Archive Name")
            self.assertTrue(dlg.validate())
            self.assertEqual(dlg.job_name, "New Archive Name")
            dlg.close()
        finally:
            host.close()
            host.deleteLater()


if __name__ == "__main__":
    unittest.main()
