"""Fluent diagnostics dialog displaying detected CUDA, GPU, driver, and runtime details."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    MessageBoxBase,
    PushButton,
    SubtitleLabel,
)

from app.utils.cuda_diagnostics import CudaDiagnosticsReport
from app.views.card_style import (
    create_card_description,
    create_card_meta,
    create_card_title,
    place_primary_button_right,
    style_card,
)

_STATUS_BADGE_STYLES = {
    "working": ("Working", "#0f5132", "#d1e7dd", "#a3cfbb"),
    "unavailable": ("CPU Mode", "#41464b", "#e9ecef", "#ced4da"),
    "incompatible": ("Incompatible", "#664d03", "#fff3cd", "#ffe69c"),
    "poisoned": ("Restart Required", "#842029", "#f8d7da", "#f1aeb5"),
    "error": ("Check Failed", "#842029", "#f8d7da", "#f1aeb5"),
}


class CudaDiagnosticsDialog(MessageBoxBase):
    """Fluent modal dialog presenting CUDA and GPU diagnostic information."""

    def __init__(self, report: CudaDiagnosticsReport, parent=None) -> None:
        host = parent.window() if parent is not None else None
        super().__init__(host)
        self.report = report

        self.widget.setMinimumWidth(560)
        self.widget.setMaximumWidth(660)
        self.viewLayout.setContentsMargins(24, 20, 24, 16)
        self.viewLayout.setSpacing(12)

        self.title_label = SubtitleLabel("NVIDIA CUDA & GPU Diagnostics", self.widget)
        self.viewLayout.addWidget(self.title_label)

        # Status summary card
        status_card = CardWidget(self.widget)
        style_card(status_card)
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(16, 14, 16, 14)
        status_layout.setSpacing(6)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(10)

        badge_text, fg, bg, border = _STATUS_BADGE_STYLES.get(
            report.status,
            _STATUS_BADGE_STYLES["unavailable"],
        )
        self.status_badge = QLabel(badge_text, status_card)
        self.status_badge.setStyleSheet(
            f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            "border-radius: 10px; padding: 2px 10px; font-size: 12px; font-weight: 600; }"
        )
        self.headline_label = create_card_title(report.headline, status_card)
        header_row.addWidget(self.status_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        header_row.addWidget(self.headline_label, 1, Qt.AlignmentFlag.AlignVCenter)
        status_layout.addLayout(header_row)

        self.summary_label = create_card_description(report.summary, status_card)
        status_layout.addWidget(self.summary_label)
        self.viewLayout.addWidget(status_card)

        # Structured key-value details card
        details_card = CardWidget(self.widget)
        style_card(details_card)
        details_layout = QVBoxLayout(details_card)
        details_layout.setContentsMargins(16, 14, 16, 14)
        details_layout.setSpacing(10)
        details_layout.addWidget(create_card_title("Detected Hardware & Runtime", details_card))

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        grid.setColumnMinimumWidth(0, 118)
        grid.setColumnMinimumWidth(1, 340)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        rows = self._build_detail_rows(report)
        for row_idx, (label_text, value_text) in enumerate(rows):
            key_lbl = create_card_meta(label_text, details_card)
            key_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            val_lbl = BodyLabel(value_text, details_card)
            val_lbl.setWordWrap(True)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            val_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            val_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(key_lbl, row_idx, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(val_lbl, row_idx, 1)

        details_layout.addLayout(grid)
        self.viewLayout.addWidget(details_card)

        # Copy Report action inside the dialog body so it never closes the dialog
        copy_row = QHBoxLayout()
        copy_row.setContentsMargins(0, 0, 0, 0)
        self.copy_report_btn = PushButton("Copy Report", self.widget)
        self.copy_report_btn.setIcon(FluentIcon.COPY)
        self.copy_report_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_report_btn.clicked.connect(self._copy_report)
        copy_row.addWidget(self.copy_report_btn, 0, Qt.AlignmentFlag.AlignLeft)
        copy_row.addStretch(1)
        self.viewLayout.addLayout(copy_row)

        self.yesButton.setText("Close")
        self.yesButton.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancelButton.hide()
        place_primary_button_right(self)

    @staticmethod
    def _build_detail_rows(report: CudaDiagnosticsReport) -> list[tuple[str, str]]:
        if report.devices:
            gpu_lines = []
            for dev in report.devices:
                vram = (
                    f"{dev.free_gib:.2f} / {dev.total_gib:.2f} GiB VRAM free"
                    if dev.free_gib is not None and dev.total_gib is not None
                    else "VRAM unknown"
                )
                compat = "" if dev.arch_compatible else " — incompatible build"
                gpu_lines.append(f"GPU {dev.index}: {dev.name} ({dev.compute_capability}, {vram}{compat})")
            gpu_text = "\n".join(gpu_lines)
        else:
            gpu_text = "None detected"

        if report.kernel_test_passed is True:
            kernel_text = "Passed"
        elif report.kernel_test_passed is False:
            kernel_text = f"Failed ({report.kernel_test_error or 'unknown error'})"
        else:
            kernel_text = "Skipped"

        rows = [
            ("GPU(s)", gpu_text),
            ("PyTorch", report.torch_version),
            ("PyTorch CUDA", report.torch_cuda_version or "CPU-only build"),
            ("cuDNN", report.cudnn_version or "Unavailable"),
            ("NVIDIA Driver", report.driver_version or "Not detected"),
            ("Live GPU Test", kernel_text),
            ("ONNX Runtime", ", ".join(report.onnx_providers) if report.onnx_providers else "Unavailable"),
            ("Textum", report.textum_version),
            ("OS", report.platform_info),
        ]
        if report.cuda_fault:
            rows.append(("CUDA Fault", report.cuda_fault))
        return rows

    def _copy_report(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.report.format_report_text())
        InfoBar.success(
            title="Copied",
            content="CUDA diagnostics report copied to clipboard.",
            position=InfoBarPosition.TOP,
            parent=self.window(),
            duration=3000,
        )
