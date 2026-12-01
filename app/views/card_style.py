"""Shared card typography, surface styling, and dialog button layout helpers."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from qfluentwidgets import BodyLabel, CaptionLabel, CardWidget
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
    except Exception:
        pass
