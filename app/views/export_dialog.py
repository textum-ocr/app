"""Fluent modal dialog for choosing OCR export format and options."""

from datetime import datetime
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QFileDialog, QVBoxLayout
from qfluentwidgets import (
    CardWidget,
    CheckBox,
    FluentIcon,
    MessageBoxBase,
    RadioButton,
    SubtitleLabel,
)

from app.views.card_style import (
    create_card_description,
    create_card_title,
    place_primary_button_right,
    style_card,
)


class ExportFormatDialog(MessageBoxBase):
    """Fluent modal dialog for selecting an export format and marker options."""

    def __init__(self, parent=None, title: str = "Choose export format") -> None:
        host = parent.window() if parent is not None else None
        super().__init__(host)
        self.chosen_format: str | None = "txt"

        self.widget.setMinimumWidth(460)
        self.widget.setMaximumWidth(540)

        self.title_label = SubtitleLabel(title, self.widget)
        self.subtitle_label = create_card_description(
            "Select an export format and options before choosing where to save.",
            self.widget,
        )
        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.subtitle_label)

        # Format selection card
        format_card = CardWidget(self.widget)
        style_card(format_card)
        format_layout = QVBoxLayout(format_card)
        format_layout.setContentsMargins(16, 14, 16, 14)
        format_layout.setSpacing(10)
        format_layout.addWidget(create_card_title("Format", format_card))

        self.format_group = QButtonGroup(self)
        self.radio_txt = RadioButton("Plain text (.txt)", format_card)
        self.radio_docx = RadioButton("Word (.docx)", format_card)
        self.radio_pdf = RadioButton("PDF (.pdf)", format_card)
        for radio in (self.radio_txt, self.radio_docx, self.radio_pdf):
            radio.setCursor(Qt.CursorShape.PointingHandCursor)
            self.format_group.addButton(radio)
            format_layout.addWidget(radio)
        self.radio_txt.setChecked(True)
        self.viewLayout.addWidget(format_card)

        # Export options card
        options_card = CardWidget(self.widget)
        style_card(options_card)
        options_layout = QVBoxLayout(options_card)
        options_layout.setContentsMargins(16, 14, 16, 14)
        options_layout.setSpacing(8)
        options_layout.addWidget(create_card_title("Options", options_card))

        self.include_markers_check = CheckBox(
            "Include unknown word markers in export (==UNKNOWN==)",
            options_card,
        )
        self.include_markers_check.setChecked(False)
        self.include_markers_check.setCursor(Qt.CursorShape.PointingHandCursor)
        options_layout.addWidget(self.include_markers_check)
        self.viewLayout.addWidget(options_card)

        # Fluent footer: Cancel on the left, Export on the right.
        self.cancelButton.setText("Cancel")
        self.cancelButton.setCursor(Qt.CursorShape.PointingHandCursor)
        self.yesButton.setText("Export")
        self.yesButton.setIcon(FluentIcon.DOWNLOAD)
        self.yesButton.setCursor(Qt.CursorShape.PointingHandCursor)
        place_primary_button_right(self)

    def _selected_format(self) -> str:
        if self.radio_docx.isChecked():
            return "docx"
        if self.radio_pdf.isChecked():
            return "pdf"
        return "txt"

    def validate(self) -> bool:
        self.chosen_format = self._selected_format()
        return True

    def get_format_and_markers(self) -> tuple[str, bool] | None:
        if self.exec():
            return self.chosen_format or self._selected_format(), self.include_markers_check.isChecked()
        return None


def show_format_dialog(parent=None, title: str = "Choose export format") -> tuple[str, bool] | None:
    dialog = ExportFormatDialog(parent, title)
    return dialog.get_format_and_markers()


def choose_export_path_and_format(
    parent=None,
    scope_label: str = "export",
    title: str = "Choose export format",
) -> tuple[str, str, bool] | None:
    """Show format dialog and file save dialog with marker options.

    Returns a tuple of (path, format, include_markers) or None if cancelled.
    """
    try:
        result = show_format_dialog(parent, title)
        if not result:
            return None
        chosen_fmt, include_markers = result

        base_dir = str(Path.home())
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        suggested_name = f"export_{timestamp}.{chosen_fmt}"
        suggested = os.path.join(base_dir, suggested_name)

        path, _ = QFileDialog.getSaveFileName(
            parent,
            f"Export {scope_label}",
            suggested,
            "All Files (*)",
        )

        if not path:
            return None

        return path, chosen_fmt, include_markers

    except Exception:
        return None
