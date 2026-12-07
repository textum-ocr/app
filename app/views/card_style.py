"""Shared card typography, surface styling, and window/dialog helpers."""

import sys

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget
from qfluentwidgets import BodyLabel, CaptionLabel, CardWidget, isDarkTheme
from qfluentwidgets.common import font as qfont

CARD_TITLE_PIXEL_SIZE = 16
CARD_BODY_PIXEL_SIZE = 14
CARD_HEADLINE_SPACING = 12
CARD_PRIMARY_TEXT_RGB = "rgb(24, 24, 27)"
CARD_SECONDARY_TEXT_RGB = "rgb(92, 92, 98)"


def style_card(card: CardWidget) -> None:
    """Apply the Job Control card surface (crisp translucent white, subtle border, 6px radius)."""
    card.setStyleSheet(
        "CardWidget {"
        "  background-color: rgba(255, 255, 255, 232);"
        "  border: 1px solid rgba(0, 0, 0, 18);"
        "  border-radius: 6px;"
        "}"
    )


def create_card_title(text: str, parent=None) -> BodyLabel:
    """Create a card headline matching JobCardDelegate's title appearance."""
    label = BodyLabel(text, parent)
    label.setFont(qfont.getFont(CARD_TITLE_PIXEL_SIZE, QFont.Weight.Normal))
    label.setStyleSheet(f"color: {CARD_PRIMARY_TEXT_RGB}; background: transparent; border: none;")
    return label


def create_card_description(text: str, parent=None) -> BodyLabel:
    """Create a wrapped secondary body label matching JobCardDelegate's metadata color."""
    label = BodyLabel(text, parent)
    label.setFont(qfont.getFont(CARD_BODY_PIXEL_SIZE, QFont.Weight.Normal))
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {CARD_SECONDARY_TEXT_RGB}; background: transparent; border: none;")
    return label


def create_card_meta(text: str, parent=None) -> CaptionLabel:
    """Create a muted caption/metadata label for cards."""
    label = CaptionLabel(text, parent)
    label.setStyleSheet(f"color: {CARD_SECONDARY_TEXT_RGB}; background: transparent; border: none;")
    return label


def place_primary_button_right(dialog) -> None:
    """Place cancelButton on the left and yesButton (affirmative/primary) on the right."""
    layout = getattr(dialog, "buttonLayout", None)
    yes_btn = getattr(dialog, "yesButton", None)
    cancel_btn = getattr(dialog, "cancelButton", None)
    if layout is None or yes_btn is None or cancel_btn is None:
        return
    try:
        layout.removeWidget(yes_btn)
        layout.removeWidget(cancel_btn)
        layout.addWidget(cancel_btn, 1, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(yes_btn, 1, Qt.AlignmentFlag.AlignVCenter)

        # MessageBox fixes its widget width in __init__ before callers customize button labels.
        # Expand the dialog width when needed so neither equal-stretch button clips its text.
        yes_btn.adjustSize()
        cancel_btn.adjustSize()
        visible_widths = [
            btn.sizeHint().width()
            for btn in (cancel_btn, yes_btn)
            if not btn.isHidden()
        ]
        if visible_widths:
            margins = layout.contentsMargins()
            spacing = max(0, layout.spacing()) if len(visible_widths) > 1 else 0
            per_button = max(visible_widths) + 16
            required_width = (
                margins.left()
                + margins.right()
                + spacing * max(0, len(visible_widths) - 1)
                + per_button * len(visible_widths)
            )
            button_group = getattr(dialog, "buttonGroup", None)
            if button_group is not None and required_width > button_group.minimumWidth():
                button_group.setMinimumWidth(required_width)
    except Exception:
        pass


class _WindowBorderOverlay(QWidget):
    """Event-transparent 1px outer frame overlay for frameless Windows/Linux windows."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._window = window
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        window.installEventFilter(self)
        self._sync_geometry()

    def _sync_geometry(self) -> None:
        hidden = self._window.isMaximized() or self._window.isFullScreen()
        self.setGeometry(self._window.rect())
        self.setVisible(not hidden)
        if not hidden:
            self.raise_()

    def eventFilter(self, obj, event) -> bool:
        if obj is self._window:
            etype = event.type()
            if etype in (
                QEvent.Type.Resize,
                QEvent.Type.Show,
                QEvent.Type.WindowStateChange,
            ):
                self._sync_geometry()
            elif etype == QEvent.Type.ChildAdded and event.child() is not self:
                if self.isVisible():
                    self.raise_()
        return super().eventFilter(obj, event)

    def paintEvent(self, event) -> None:
        if self._window.isMaximized() or self._window.isFullScreen():
            return
        painter = QPainter(self)
        border_color = QColor(255, 255, 255, 45) if isDarkTheme() else QColor(0, 0, 0, 75)
        painter.setPen(QPen(border_color, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        painter.end()


def install_frameless_window_border(window: QWidget, *, force: bool = False) -> _WindowBorderOverlay | None:
    """Attach a crisp 1px outer border to frameless windows on Windows and Linux."""
    if not force and sys.platform not in ("win32", "linux"):
        return None
    overlay = _WindowBorderOverlay(window)
    window._window_border_overlay = overlay
    return overlay
