"""Mandatory launch dialog for migrating legacy ~/.cache/textum-data on Linux/macOS."""

import logging
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QWidget
from qfluentwidgets import MessageBox

from app.utils.app_paths import (
    get_app_data_dir,
    get_legacy_cache_data_dir,
    migrate_legacy_data_dir,
    needs_legacy_data_migration,
)
from app.utils.resource_path import get_resource_path
from app.utils.ui_fonts import configure_platform_fonts

logger = logging.getLogger("MigrationDialog")


class _MigrationHostWindow(QWidget):
    """Minimal host window with close controls disabled while migration is pending."""

    def __init__(self) -> None:
        super().__init__()
        self._allow_close = False
        self.setWindowTitle("Textum")
        icon_path = get_resource_path("resources/branding/textum-T-icon.png")
        if Path(icon_path).is_file():
            self.setWindowIcon(QIcon(icon_path))
        self.resize(680, 460)
        # Remove close, minimize, and maximize titlebar buttons.
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
        )

    def allow_close(self) -> None:
        self._allow_close = True

    def closeEvent(self, event) -> None:
        if not self._allow_close:
            event.ignore()
            return
        super().closeEvent(event)


class MandatoryMigrationMessageBox(MessageBox):
    """Native QFluentWidgets MessageBox requiring either 'Migrate Data' or 'Quit Textum'."""

    def __init__(self, old_dir: Path, new_dir: Path, parent: QWidget) -> None:
        title = "Data Directory Migration Required"
        content = (
            "Textum now stores your data, job results, and downloaded models in a permanent "
            "application data folder instead of the system cache directory.\n\n"
            f"From:\n{old_dir}\n\n"
            f"To:\n{new_dir}\n\n"
            "Click 'Migrate Data' to move your existing settings and jobs now, or 'Quit Textum' to exit."
        )
        configure_platform_fonts()
        super().__init__(title, content, parent=parent)
        self._accepted = False
        self._quit_requested = False
        self.yesButton.setText("Migrate Data")
        self.cancelButton.setText("Quit Textum")
        # Place Quit Textum on the left and Migrate Data (primary) on the right.
        self.buttonLayout.removeWidget(self.yesButton)
        self.buttonLayout.removeWidget(self.cancelButton)
        self.buttonLayout.addWidget(self.cancelButton, 1, Qt.AlignmentFlag.AlignVCenter)
        self.buttonLayout.addWidget(self.yesButton, 1, Qt.AlignmentFlag.AlignVCenter)
        if hasattr(self, "setClosableOnMaskClicked"):
            self.setClosableOnMaskClicked(False)

    def accept(self) -> None:
        self._accepted = True
        super().accept()

    def reject(self) -> None:
        self._quit_requested = True
        super().reject()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if not (self._accepted or self._quit_requested):
            event.ignore()
            return
        super().closeEvent(event)


def run_legacy_migration_if_needed(
    old_dir: Path | None = None,
    new_dir: Path | None = None,
    parent: QWidget | None = None,
) -> tuple[bool, str | None]:
    """Prompt the user and migrate legacy ~/.cache/textum-data if detected.

    Returns (ok, error_message). When no migration is needed, returns (True, None).
    If the dialog is somehow dismissed without explicit acceptance, does not
    migrate and returns (False, ...) so the application exits instead of opening
    the main window.
    """
    resolved_old = old_dir if old_dir is not None else get_legacy_cache_data_dir()
    resolved_new = new_dir if new_dir is not None else get_app_data_dir()
    if not needs_legacy_data_migration(resolved_old, resolved_new):
        return True, None

    owns_host = parent is None
    host = parent if parent is not None else _MigrationHostWindow()
    if owns_host:
        host.show()

    try:
        logger.info("Opening legacy data directory migration dialog: %s -> %s", resolved_old, resolved_new)
        dialog = MandatoryMigrationMessageBox(resolved_old, resolved_new, parent=host)
        accepted = bool(dialog.exec()) and dialog._accepted
        if not accepted:
            logger.info("User chose to quit Textum instead of migrating legacy data directory. Exiting without migrating.")
            return False, "Data directory migration was not completed."

        ok, message = migrate_legacy_data_dir(resolved_old, resolved_new)
        if not ok:
            err_box = MessageBox(
                "Migration Failed",
                f"Textum could not migrate your existing data directory:\n\n{message}\n\n"
                "Please check folder permissions or free disk space and restart Textum.",
                parent=host,
            )
            err_box.yesButton.setText("Exit")
            err_box.cancelButton.hide()
            if hasattr(err_box, "setClosableOnMaskClicked"):
                err_box.setClosableOnMaskClicked(False)
            err_box.exec()
            return False, message

        return True, None
    finally:
        if owns_host:
            if hasattr(host, "allow_close"):
                host.allow_close()
            host.close()
            host.deleteLater()
