"""User-initiated Fluent dialog explaining how to update Textum safely."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QVBoxLayout
from qfluentwidgets import (
    CardWidget,
    FluentIcon,
    HyperlinkButton,
    MessageBoxBase,
    SubtitleLabel,
)

from app.utils.update_checker import (
    HUGGINGFACE_RELEASES_URL,
    ReleaseInfo,
    detect_install_kind,
    get_effective_app_version,
)
from app.views.card_style import (
    create_card_description,
    create_card_title,
    place_primary_button_right,
    style_card,
)


def build_update_steps_text(release: ReleaseInfo, install_kind: str) -> str:
    """Return platform-appropriate manual update instructions for *release*."""
    version = release.version
    if install_kind == "windows":
        return (
            "1. Close Textum completely.\n"
            f"2. Download textum-dist-windows-{version}.zip from the Hugging Face releases page.\n"
            "3. Delete the old extracted application folder (the one containing textum.exe, not textum-data), extract the new archive into the same location (so any desktop shortcut keeps working), and open textum.exe."
        )
    if install_kind == "linux_appimage":
        return (
            f"1. Download textum-dist-linux-{version}.AppImage from the Hugging Face releases page.\n"
            "2. Mark it executable (chmod +x or via your file manager properties).\n"
            "3. Close Textum and replace your existing AppImage file with the new one."
        )
    if install_kind == "linux_tar":
        return (
            "1. Close Textum completely.\n"
            f"2. Download textum-dist-linux-{version}.tar.gz from the Hugging Face releases page.\n"
            "3. Delete your old textum.dist folder, extract the new archive into the same location, and run ./textum (re-run ./install-desktop.sh only if the folder path changed)."
        )
    return (
        f"1. Pull the latest release ({release.tag_name}) from Git.\n"
        "2. Re-sync Python dependencies if needed with uv pip sync requirements.txt."
    )


class UpdateInfoDialog(MessageBoxBase):
    """Fluent modal dialog showing update instructions and download links when clicked."""

    def __init__(
        self,
        release: ReleaseInfo,
        *,
        current_version: str | None = None,
        install_kind: str | None = None,
        parent=None,
    ) -> None:
        host = parent.window() if parent is not None else None
        super().__init__(host)
        self.release = release
        self.install_kind = install_kind or detect_install_kind()
        resolved_current = current_version if current_version is not None else get_effective_app_version()

        self.widget.setMinimumWidth(520)
        self.widget.setMaximumWidth(620)
        self.viewLayout.setContentsMargins(24, 20, 24, 16)
        self.viewLayout.setSpacing(12)

        self.title_label = SubtitleLabel(f"Update Available — Textum v{release.version}", self.widget)
        self.subtitle_label = create_card_description(
            f"You are running v{resolved_current}. Your jobs, settings, and downloaded models are stored separately and will be kept automatically.",
            self.widget,
        )
        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.subtitle_label)

        steps_card = CardWidget(self.widget)
        style_card(steps_card)
        steps_layout = QVBoxLayout(steps_card)
        steps_layout.setContentsMargins(16, 14, 16, 14)
        steps_layout.setSpacing(8)
        steps_layout.addWidget(create_card_title("How to update", steps_card))
        self.steps_label = create_card_description(
            build_update_steps_text(release, self.install_kind),
            steps_card,
        )
        self.steps_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        steps_layout.addWidget(self.steps_label)
        self.viewLayout.addWidget(steps_card)

        self.release_notes_link = HyperlinkButton(
            release.html_url,
            "View release notes on GitHub",
            self.widget,
            FluentIcon.LINK,
        )
        self.release_notes_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.viewLayout.addWidget(self.release_notes_link, 0, Qt.AlignmentFlag.AlignLeft)

        self.cancelButton.setText("Close")
        self.cancelButton.setCursor(Qt.CursorShape.PointingHandCursor)
        self.yesButton.setText("Open Download Page")
        self.yesButton.setIcon(FluentIcon.DOWNLOAD)
        self.yesButton.setCursor(Qt.CursorShape.PointingHandCursor)
        place_primary_button_right(self)

    def accept(self) -> None:
        QDesktopServices.openUrl(QUrl(HUGGINGFACE_RELEASES_URL))
        super().accept()
