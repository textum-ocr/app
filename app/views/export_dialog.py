from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QFileDialog
from qfluentwidgets import PrimaryPushButton, CheckBox
from datetime import datetime
from PySide6.QtGui import QIcon
from pathlib import Path
import os
from PySide6.QtCore import Qt
from app.utils.resource_path import get_resource_path


class ExportFormatDialog(QDialog):
    
    def __init__(self, parent=None, title: str = "Choose export format"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
        self.chosen_format: str | None = None
        self.setMinimumWidth(400)
        self.setMinimumHeight(100)
        self.setStyleSheet("#exportFormatDialog { background-color: transparent; }")
        
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        
        # create format buttons using qfluentwidgets as per user preference
        self.btn_txt = PrimaryPushButton("Plain text (.txt)", self)
        self.btn_txt.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_docx = PrimaryPushButton("Word (.docx)", self)
        self.btn_docx.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pdf = PrimaryPushButton("PDF (.pdf)", self)
        self.btn_pdf.setCursor(Qt.CursorShape.PointingHandCursor)
        
        # connect buttons to set format and close dialog
        self.btn_txt.clicked.connect(lambda: self._select_format("txt"))
        self.btn_docx.clicked.connect(lambda: self._select_format("docx"))
        self.btn_pdf.clicked.connect(lambda: self._select_format("pdf"))
        
        row.addWidget(self.btn_txt)
        row.addWidget(self.btn_docx)
        row.addWidget(self.btn_pdf)
        layout.addLayout(row)
    
        # add toggle for unknown word markers
        self.include_markers_check = CheckBox("Include unknown word markers in export (==UNKNOWN==)", self)
        self.include_markers_check.setChecked(False)  # default off
        layout.addWidget(self.include_markers_check)
    
    def _select_format(self, fmt: str):
        self.chosen_format = fmt
        self.accept()
    
    def get_format_and_markers(self) -> tuple[str, bool] | None:
        if self.exec():
            return self.chosen_format, self.include_markers_check.isChecked()
        return None


def show_format_dialog(parent=None, title: str = "Choose export format") -> tuple[str, bool] | None:
    dialog = ExportFormatDialog(parent, title)
    return dialog.get_format_and_markers()


def choose_export_path_and_format(parent=None, scope_label: str = "export", title: str = "Choose export format") -> tuple[str, str, bool] | None:
    """
    show format dialog and file save dialog with marker options
    returns tuple of (path, format, include_markers) or None if cancelled
    """
    try:
        # first choose format and marker option
        result = show_format_dialog(parent, title)
        if not result:
            return None
        chosen_fmt, include_markers = result
        
        # then choose save path
        base_dir = str(Path.home())
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        suggested_name = f"export_{timestamp}.{chosen_fmt}"
        suggested = os.path.join(base_dir, suggested_name)
        
        # use native file dialog for path selection
        path, _ = QFileDialog.getSaveFileName(
            parent, 
            f"Export {scope_label}", 
            suggested, 
            "All Files (*)"
        )
        
        if not path:
            return None
            
        return path, chosen_fmt, include_markers
        
    except Exception:
        return None
