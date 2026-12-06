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

    def test_preview_widget_paints_checkerboard_and_preserves_alpha(self) -> None:
        from app.views.preview_widget import (
            ImagePreviewWidget,
            _CHECKER_DARK,
            _CHECKER_LIGHT,
            _CHECKER_TILE_SIZE,
        )

        widget = ImagePreviewWidget()
        widget.resize(560, 420)
        try:
            # Empty state paints both checkerboard tile colors behind the preview frame.
            empty_grab = widget.image_label.grab().toImage()
            x_light = _CHECKER_TILE_SIZE * 2 + 3
            y_tile = _CHECKER_TILE_SIZE * 2 + 3
            self.assertEqual(empty_grab.pixelColor(x_light, y_tile), _CHECKER_LIGHT)
            self.assertEqual(
                empty_grab.pixelColor(x_light + _CHECKER_TILE_SIZE, y_tile),
                _CHECKER_DARK,
            )

            # Loading a transparent PNG preserves alpha and lets the checkerboard show through.
            with TemporaryDirectory() as tmp:
                png_path = str(Path(tmp) / "transparent.png")
                rgba = Image.new("RGBA", (120, 80), (0, 0, 0, 0))
                for x in range(10, 40):
                    for y in range(10, 40):
                        rgba.putpixel((x, y), (20, 90, 200, 255))
                rgba.save(png_path)

                widget.set_input("single_image", png_path)
                pixmap = widget.image_label.pixmap()
                self.assertIsNotNone(pixmap)
                self.assertFalse(pixmap.isNull())
                self.assertTrue(pixmap.hasAlphaChannel())

                # Rotating preserves valid pixmap and updates rotation angle.
                widget._rotate_left()
                self.assertEqual(widget.current_rotation, 90)
                rotated = widget.image_label.pixmap()
                self.assertIsNotNone(rotated)
                self.assertFalse(rotated.isNull())
        finally:
            widget.close()
            widget.deleteLater()

    def test_delete_confirmations_place_affirmative_button_on_right(self) -> None:
        from types import SimpleNamespace
        from app.views import job_control_view as jcv_mod
        from app.views import model_hub_view as mh_mod

        captured: list[list[str]] = []

        def capture_exec(box_self):
            captured.append(self._button_order(box_self))
            return False

        host = QWidget()
        host.resize(1000, 700)
        try:
            # JobControlView._confirm_delete
            dummy_jcv = SimpleNamespace(window=lambda: host)
            with patch.object(jcv_mod.MessageBox, "exec", capture_exec):
                result = jcv_mod.JobControlView._confirm_delete(
                    dummy_jcv,
                    SimpleNamespace(name="Test Job"),
                )
            self.assertFalse(result)
            self.assertEqual(captured[-1], ["Cancel", "Delete"])

            # ModelHubView._on_delete_clicked
            dummy_mh = SimpleNamespace(window=lambda: host, controller=SimpleNamespace())
            with patch.object(mh_mod.MessageBox, "exec", capture_exec):
                mh_mod.ModelHubView._on_delete_clicked(dummy_mh, "kosmos-2.5")
            self.assertEqual(captured[-1], ["Cancel", "Delete"])
        finally:
            host.close()
            host.deleteLater()

    def test_export_format_dialog_uses_fluent_messagebox_base_and_button_order(self) -> None:
        from app.views.export_dialog import ExportFormatDialog

        host = QWidget()
        host.resize(1000, 700)
        try:
            dlg = ExportFormatDialog(host)
            self.assertIsInstance(dlg, MessageBoxBase)
            self.assertEqual(dlg.title_label.text(), "Choose export format")
            self.assertEqual(self._button_order(dlg), ["Cancel", "Export"])
            self.assertTrue(dlg.radio_txt.isChecked())
            self.assertFalse(dlg.include_markers_check.isChecked())

            dlg.radio_docx.setChecked(True)
            dlg.include_markers_check.setChecked(True)
            self.assertTrue(dlg.validate())
            self.assertEqual(dlg.chosen_format, "docx")

            with patch.object(ExportFormatDialog, "exec", return_value=True):
                result = dlg.get_format_and_markers()
            self.assertEqual(result, ("docx", True))

            dlg.radio_pdf.setChecked(True)
            dlg.include_markers_check.setChecked(False)
            self.assertTrue(dlg.validate())
            self.assertEqual(dlg.chosen_format, "pdf")
            dlg.close()
        finally:
            host.close()
            host.deleteLater()

    def test_frameless_window_border_overlay_paints_all_four_edges(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QVBoxLayout
        from app.views.card_style import install_frameless_window_border

        host = QWidget()
        host.resize(200, 120)
        # Cover host completely with an opaque white child to confirm border renders on top.
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        child = QWidget(host)
        child.setStyleSheet("background-color: #ffffff;")
        layout.addWidget(child)

        overlay = install_frameless_window_border(host, force=True)
        self.assertIsNotNone(overlay)
        self.assertTrue(overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        try:
            host.show()
            self.app.processEvents()
            img = host.grab().toImage()
            # Interior stays pure white while all 4 outer 1px edges are darkened by the border.
            center = img.pixelColor(100, 60)
            self.assertEqual((center.red(), center.green(), center.blue()), (255, 255, 255))
            for x, y in ((100, 0), (100, 119), (0, 60), (199, 60)):
                edge = img.pixelColor(x, y)
                self.assertLess(edge.red(), 220, f"expected border at ({x}, {y}), got {edge.getRgb()}")
        finally:
            host.close()
            host.deleteLater()


if __name__ == "__main__":
    unittest.main()
