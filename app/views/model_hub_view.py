"""Model Hub view for downloading, verifying, and managing Hugging Face OCR models."""

import shutil
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFontMetrics
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLayout, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    FluentIcon,
    HyperlinkLabel,
    InfoBadge,
    InfoBar,
    InfoBarPosition,
    InfoLevel,
    MessageBox,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    StrongBodyLabel,
    SwitchButton,
    themeColor,
)
from qfluentwidgets.common import font as qfont

from app.controller.model_downloader import ModelHubController
from app.models.model_registry import (
    MODEL_BY_ID,
    ModelSpec,
    format_bytes,
    get_installed_model_size,
    get_total_installed_models_size,
    list_models,
)
from app.models.settings import Settings
from app.views.card_style import (
    CARD_HEADLINE_SPACING,
    create_card_description,
    create_card_meta,
    create_card_title,
    place_primary_button_right,
    style_card,
)


def _format_eta(eta_seconds: float | None) -> str:
    if eta_seconds is None or eta_seconds < 0:
        return ""
    total = int(eta_seconds)
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"~{hours}h {minutes:02d}m remaining"
    if minutes > 0:
        return f"~{minutes}m {seconds:02d}s remaining"
    return f"~{seconds}s remaining"


CHIP_HEIGHT = 24
CHIP_HORIZONTAL_PADDING = 22
CHIP_FONT_PIXEL_SIZE = 13


def _category_chip_color(category: str) -> QColor:
    if category == "required":
        return QColor(16, 150, 110)  # emerald
    if category == "printed":
        return QColor(79, 70, 229)  # indigo
    return QColor(147, 51, 234)  # violet (handwritten)


def _status_chip_config(state: str) -> tuple[str, QColor]:
    if state == "installed":
        return "Installed", QColor(14, 116, 184)  # clean azure blue
    if state == "downloading":
        return "Downloading", QColor(themeColor())
    if state == "verifying":
        return "Verifying checksums", QColor(themeColor())
    if state == "queued":
        return "Queued", QColor(100, 116, 139)  # muted slate
    if state == "incomplete":
        return "Incomplete", QColor(210, 63, 63)
    return "Not installed", QColor(120, 120, 126)  # neutral grey


def _style_job_sized_chip(badge: InfoBadge, text: str, color: QColor) -> None:
    """Size and color an InfoBadge to match JobCardDelegate's 24px status chips."""
    chip_font = qfont.getFont(CHIP_FONT_PIXEL_SIZE)
    badge.setFont(chip_font)
    badge.setText(text)
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    badge.setCustomBackgroundColor(color, color)
    width = QFontMetrics(chip_font).horizontalAdvance(text) + CHIP_HORIZONTAL_PADDING
    badge.setFixedSize(width, CHIP_HEIGHT)


class ModelCardWidget(CardWidget):
    """Card displaying metadata, download progress, and actions for one model."""

    def __init__(self, spec: ModelSpec, controller: ModelHubController, parent=None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.controller = controller
        style_card(self)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        # Header row: Name + Download Size + Category chip + Status chip + action buttons
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(CARD_HEADLINE_SPACING)

        self.name_row = QHBoxLayout()
        self.name_row.setContentsMargins(0, 0, 0, 0)
        self.name_row.setSpacing(8)

        self.name_label = create_card_title(spec.display_name, self)
        self.name_row.addWidget(self.name_label)

        self.size_label = create_card_meta(f"Download Size: {spec.size_label}", self)
        self.size_label.setFont(qfont.getFont(14))
        self.name_row.addWidget(self.size_label)

        self.category_badge = InfoBadge(spec.category_label, self, level=InfoLevel.INFOAMTION)
        _style_job_sized_chip(self.category_badge, spec.category_label, _category_chip_color(spec.category))
        self.name_row.addWidget(self.category_badge)

        self.status_badge = InfoBadge("Not installed", self, level=InfoLevel.INFOAMTION)
        self.name_row.addWidget(self.status_badge)
        self.name_row.addStretch()
        title_col.addLayout(self.name_row)

        self.repo_url = f"https://huggingface.co/{spec.repo_id}"
        self.repo_link = HyperlinkLabel(f"Hugging Face: {spec.repo_id}", self)
        self.repo_link.setFont(qfont.getFont(12))
        self.repo_link.setToolTip(f"Open {self.repo_url} in your browser")
        self.repo_link.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.repo_link.clicked.connect(self._open_repo_in_browser)
        title_col.addWidget(self.repo_link, 0, Qt.AlignmentFlag.AlignLeft)

        header.addLayout(title_col, 1)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.download_btn = PrimaryPushButton("Download", self)
        self.download_btn.setIcon(FluentIcon.DOWNLOAD)
        self.download_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self.cancel_btn = PushButton("Cancel", self)
        self.cancel_btn.setIcon(FluentIcon.CANCEL)
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self.delete_btn = PushButton("Delete", self)
        self.delete_btn.setIcon(FluentIcon.DELETE)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        btn_row.addWidget(self.download_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.delete_btn)
        header.addLayout(btn_row)

        outer.addLayout(header)
        outer.addSpacing(6)

        # Description ("what it is good for")
        self.desc_label = create_card_description(spec.description, self)
        outer.addWidget(self.desc_label)

        # Progress bar + detail caption (visible while active/queued or on error)
        self.progress_bar = ProgressBar(self)
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        outer.addWidget(self.progress_bar)

        self.detail_label = create_card_meta("", self)
        self.detail_label.setWordWrap(True)
        self.detail_label.hide()
        outer.addWidget(self.detail_label)

        self.refresh_state()

    def _open_repo_in_browser(self) -> None:
        parent_view = self.window() if self.window() is not None else self
        if QDesktopServices.openUrl(QUrl(self.repo_url)):
            InfoBar.success(
                title="Hugging Face",
                content=f"Opening {self.spec.repo_id} in your browser...",
                position=InfoBarPosition.TOP,
                parent=parent_view,
                duration=3000,
            )
        else:
            InfoBar.error(
                title="Error",
                content=f"Could not open {self.repo_url}",
                position=InfoBarPosition.TOP,
                parent=parent_view,
                duration=3000,
            )

    def refresh_state(self) -> None:
        """Update badges, buttons, and disk size from ModelHubController."""
        state = self.controller.get_state(self.spec.model_id)
        label_text, color = _status_chip_config(state)
        _style_job_sized_chip(self.status_badge, label_text, color)

        if state == "installed":
            disk_bytes = get_installed_model_size(
                self.spec.model_id,
                models_root=self.controller.get_models_root(),
            )
            size_text = format_bytes(disk_bytes) if disk_bytes > 0 else self.spec.size_label
        else:
            size_text = self.spec.size_label
        self.size_label.setText(f"Download Size: {size_text}")

        self.download_btn.setVisible(state in ("not_installed", "incomplete"))
        self.download_btn.setText("Resume / Repair" if state == "incomplete" else "Download")
        self.download_btn.setEnabled(True)

        self.cancel_btn.setVisible(state in ("queued", "downloading", "verifying"))
        self.cancel_btn.setEnabled(state in ("queued", "downloading"))
        self.cancel_btn.setText("Verifying..." if state == "verifying" else "Cancel")

        self.delete_btn.setVisible(state in ("installed", "incomplete"))
        self.delete_btn.setEnabled(True)

        if state == "queued":
            self.progress_bar.show()
            self.progress_bar.setValue(0)
            self.detail_label.setText("Queued for download...")
            self.detail_label.show()
        elif state in ("downloading", "verifying"):
            self.progress_bar.show()
            self.detail_label.show()
        else:
            self.progress_bar.hide()
            self.progress_bar.setValue(0)
            last_error = self.controller.get_last_error(self.spec.model_id)
            if last_error:
                self.detail_label.setText(f"Last error: {last_error}")
                self.detail_label.show()
            else:
                self.detail_label.hide()

    def update_progress(
        self,
        downloaded_bytes: int,
        total_bytes: int,
        speed_bps: float,
        eta_seconds: float | None,
        phase: str,
        current_file: str,
    ) -> None:
        """Render live byte-level progress, transfer rate, ETA, or verification phase."""
        self.progress_bar.show()
        self.detail_label.show()

        if total_bytes > 0:
            pct = min(1000, max(0, int((downloaded_bytes / total_bytes) * 1000)))
            self.progress_bar.setValue(pct)
            percent_text = f"{(downloaded_bytes / total_bytes) * 100:.1f}%"
        else:
            self.progress_bar.setValue(0)
            percent_text = "0%"

        if phase == "fetching_metadata":
            self.detail_label.setText("Fetching repository metadata from Hugging Face...")
        elif phase == "verifying":
            file_part = f" ({current_file})" if current_file else ""
            self.detail_label.setText(f"Verifying cryptographic checksums{file_part}...")
        elif phase == "completed":
            self.progress_bar.setValue(1000)
            self.detail_label.setText("Download complete and checksums verified.")
        else:
            parts = [f"{format_bytes(downloaded_bytes)} / {format_bytes(total_bytes)} ({percent_text})"]
            if speed_bps > 0:
                parts.append(f"{format_bytes(speed_bps)}/s")
            eta_str = _format_eta(eta_seconds)
            if eta_str:
                parts.append(eta_str)
            if current_file:
                parts.append(current_file)
            self.detail_label.setText(" - ".join(parts))


class ModelHubView(QWidget):
    """Sidebar page for downloading and managing Textum OCR & segmentation models."""

    def __init__(
        self,
        model_hub_controller: ModelHubController | None = None,
        settings: Settings | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("modelHub")
        self.setStyleSheet("#modelHub { background-color: transparent; }")

        self.settings = settings or Settings()
        self.controller = model_hub_controller or ModelHubController(settings=self.settings, parent=self)
        self.cards: dict[str, ModelCardWidget] = {}

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        self.scroll_area = ScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        outer_layout.addWidget(self.scroll_area)

        content = QWidget()
        self.scroll_area.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)

        # Top card: Download notification sound switch
        layout.addWidget(self._create_sound_card())

        # Storage summary + Open Models Folder card
        layout.addWidget(self._create_storage_card())

        # Model cards
        for spec in list_models():
            card = ModelCardWidget(spec, self.controller, self)
            card.download_btn.clicked.connect(lambda _checked=False, mid=spec.model_id: self._on_download_clicked(mid))
            card.cancel_btn.clicked.connect(lambda _checked=False, mid=spec.model_id: self._on_cancel_clicked(mid))
            card.delete_btn.clicked.connect(lambda _checked=False, mid=spec.model_id: self._on_delete_clicked(mid))
            self.cards[spec.model_id] = card
            layout.addWidget(card)

        layout.addStretch()

        # Connect controller signals
        self.controller.model_state_changed.connect(self._on_model_state_changed)
        self.controller.download_progress.connect(self._on_download_progress)
        self.controller.download_finished.connect(self._on_download_finished)
        self.controller.download_failed.connect(self._on_download_failed)
        self.controller.download_cancelled.connect(self._on_download_cancelled)
        self.controller.models_changed.connect(self._refresh_storage_summary)

        self._refresh_storage_summary()

    def _create_sound_card(self) -> CardWidget:
        card = CardWidget(self)
        style_card(card)
        card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(CARD_HEADLINE_SPACING)
        text_col.addWidget(create_card_title("Play notification sound when download finishes", self))
        desc = create_card_description("Uses the same notification chime as job completion.", self)
        text_col.addWidget(desc)

        self.download_sound_switch = SwitchButton(self)
        self.download_sound_switch.setToolTip("Play notification sound when a model download finishes")
        self.download_sound_switch.setChecked(self.settings.enable_download_notification_sound)
        self.download_sound_switch.checkedChanged.connect(self._on_download_sound_changed)

        layout.addLayout(text_col, 1)
        layout.addWidget(self.download_sound_switch, 0, Qt.AlignmentFlag.AlignVCenter)
        return card

    def _create_storage_card(self) -> CardWidget:
        card = CardWidget(self)
        style_card(card)
        card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(CARD_HEADLINE_SPACING)
        text_col.addWidget(create_card_title("Model Storage", self))
        self.storage_summary_label = create_card_description("", self)
        text_col.addWidget(self.storage_summary_label)

        self.open_folder_btn = PushButton("Open Models Folder", self)
        self.open_folder_btn.setIcon(FluentIcon.FOLDER)
        self.open_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_folder_btn.clicked.connect(self._open_models_folder)

        layout.addLayout(text_col, 1)
        layout.addWidget(self.open_folder_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        return card

    def _refresh_storage_summary(self) -> None:
        root = self.controller.get_models_root()
        used = get_total_installed_models_size(models_root=root)
        free_text = ""
        try:
            probe = root if root.exists() else root.parent
            probe.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(probe).free
            free_text = f". Free disk space: {format_bytes(free_bytes)}"
        except OSError:
            pass
        self.storage_summary_label.setText(
            f"Location: {root}\nDownloaded models: {format_bytes(used)}{free_text}"
        )

    def _open_models_folder(self) -> None:
        root = self.controller.get_models_root()
        try:
            root.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))
        except Exception as exc:
            InfoBar.error(
                title="Open Folder Failed",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )

    def _on_download_sound_changed(self, is_checked: bool) -> None:
        self.settings.enable_download_notification_sound = is_checked
        InfoBar.success(
            title="Model Hub",
            content=f"{'Enabled' if is_checked else 'Disabled'} download completion notification sound.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=4000,
        )

    def _on_download_clicked(self, model_id: str) -> None:
        started = self.controller.start_download(model_id)
        if started:
            spec = MODEL_BY_ID.get(model_id)
            name = spec.display_name if spec else model_id
            state = self.controller.get_state(model_id)
            msg = f"Queued '{name}' for download." if state == "queued" else f"Started downloading '{name}'."
            InfoBar.info(
                title="Model Download",
                content=msg,
                position=InfoBarPosition.TOP,
                parent=self,
                duration=4000,
            )

    def _on_cancel_clicked(self, model_id: str) -> None:
        self.controller.cancel_download(model_id)

    def _on_delete_clicked(self, model_id: str) -> None:
        spec = MODEL_BY_ID.get(model_id)
        name = spec.display_name if spec else model_id
        box = MessageBox(
            "Delete Model",
            f"Delete '{name}' from disk?\nYou can re-download it from the Model Hub at any time.",
            self.window(),
        )
        box.yesButton.setText("Delete")
        box.cancelButton.setText("Cancel")
        place_primary_button_right(box)
        if not box.exec():
            return

        ok, message = self.controller.delete_model(model_id)
        if ok:
            InfoBar.success(
                title="Model Deleted",
                content=message,
                position=InfoBarPosition.TOP,
                parent=self,
                duration=4000,
            )
        else:
            InfoBar.warning(
                title="Cannot Delete Model",
                content=message,
                position=InfoBarPosition.TOP,
                parent=self,
                duration=6000,
            )

    def _on_model_state_changed(self, model_id: str) -> None:
        card = self.cards.get(model_id)
        if card is not None:
            card.refresh_state()
        self._refresh_storage_summary()

    def _on_download_progress(
        self,
        model_id: str,
        downloaded_bytes: int,
        total_bytes: int,
        speed_bps: float,
        eta_seconds: float | None,
        phase: str,
        current_file: str,
    ) -> None:
        card = self.cards.get(model_id)
        if card is not None:
            card.update_progress(downloaded_bytes, total_bytes, speed_bps, eta_seconds, phase, current_file)

    def _on_download_finished(self, model_id: str) -> None:
        spec = MODEL_BY_ID.get(model_id)
        name = spec.display_name if spec else model_id
        InfoBar.success(
            title="Download Complete",
            content=f"'{name}' downloaded and checksums verified.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=6000,
        )
        self._refresh_storage_summary()

    def _on_download_failed(self, model_id: str, error: str) -> None:
        spec = MODEL_BY_ID.get(model_id)
        name = spec.display_name if spec else model_id
        InfoBar.error(
            title=f"Download Failed: {name}",
            content=error,
            position=InfoBarPosition.TOP,
            parent=self,
            duration=8000,
        )

    def _on_download_cancelled(self, model_id: str) -> None:
        spec = MODEL_BY_ID.get(model_id)
        name = spec.display_name if spec else model_id
        InfoBar.info(
            title="Download Cancelled",
            content=f"Cancelled download of '{name}'.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=4000,
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        for card in self.cards.values():
            card.refresh_state()
        self._refresh_storage_summary()
