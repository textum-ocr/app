from datetime import datetime

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QTextLayout, QTextOption
from PySide6.QtWidgets import QStyleOptionViewItem, QToolTip
from qfluentwidgets import FluentIcon, ListItemDelegate, isDarkTheme, themeColor
from qfluentwidgets.common.font import getFont

from app.models.job_db import JobSummary
from app.models.model_registry import MODEL_BY_ID
from app.views.card_style import CARD_BODY_PIXEL_SIZE, CARD_TITLE_PIXEL_SIZE
from app.views.job_list_model import JobListModel

class JobCardDelegate(ListItemDelegate):
    actionTriggered = Signal(str, str)

    _ROW_HEIGHT = 200
    _CARD_MARGIN_X = 8
    _CARD_MARGIN_Y = 8
    _CARD_RADIUS = 6
    _CARD_PADDING = 16
    _ACTION_HEIGHT = 32
    _ACTION_H_PADDING = 12
    _ACTION_ICON_SIZE = 16
    _ACTION_SPACING = 8
    _ACTION_RADIUS = 5
    _RUNNING_RING_SIZE = 50
    _RUNNING_RING_STROKE = 4

    def __init__(self, parent=None) -> None:
        """Initialize the job card delegate state."""
        super().__init__(parent)
        self._running_animation_offset = 0

    def sizeHint(self, option, index) -> QSize:
        """Return the row size for a job card based on its content."""
        job = index.data(Qt.UserRole)
        if not isinstance(job, JobSummary):
            return QSize(option.rect.width(), self._ROW_HEIGHT)
        width = option.rect.width()
        if width <= 0 and self.parent() is not None:
            width = self.parent().viewport().width()
        notice = self._notices(index)
        _, height = self._content_layout(option, job, notice, width)
        return QSize(width, height)

    def _content_layout(self, option, job, notice, width):
        card = self._card_rect(QRect(0, 0, max(width, 100), 200))
        left = card.left() + self._CARD_PADDING
        right = card.right() - self._CARD_PADDING
        title_font = getFont(CARD_TITLE_PIXEL_SIZE, QFont.Weight.Normal)
        meta_font = self._body_font(option.font)
        sized_option = QStyleOptionViewItem(option)
        sized_option.rect = QRect(0, 0, max(width, 100), 200)
        title_width = self._title_rect(sized_option, job).width()
        meta_parts = [
            f"Job Type: {job.job_type or 'N/A'}",
            f"Input: {job.input_type or 'N/A'}",
            f"Language: {job.main_language or 'N/A'}",
            f"Model: {self._format_model(job)}",
        ]
        device_label = self._format_device(job)
        if device_label:
            meta_parts.append(f"Device: {device_label}")
        fields = [
            (job.name or "Unnamed Job", title_font, self._primary_text_color(), max(1, title_width)),
            ("  |  ".join(meta_parts), meta_font, self._secondary_text_color(), right - left),
            ("  |  ".join([f"Added: {self._format_time(job.added_time)}", f"Started: {self._format_time(job.start_time)}",
                           f"Ended: {self._format_time(job.end_time)}"]), meta_font, self._secondary_text_color(), right - left),
            (f"Input Path: {job.input_path or 'N/A'}", meta_font, self._secondary_text_color(), right - left),
        ]
        for item in notice:
            fields.append((item, meta_font, self._secondary_text_color(), right - left))
        if (job.error_message or "").strip():
            fields.append((f"Error: {job.error_message.strip()}", meta_font,
                           QColor(180, 60, 60) if not isDarkTheme() else QColor(255, 146, 146), right - left))
        y = self._CARD_MARGIN_Y + self._CARD_PADDING
        entries = []
        for index, (text, font, color, field_width) in enumerate(fields):
            layout = QTextLayout(text.replace("\n", "\u2028"), font)
            text_option = QTextOption()
            text_option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            layout.setTextOption(text_option)
            layout.beginLayout()
            height = 0.0
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(max(1, field_width))
                line.setPosition(QPointF(0, height))
                height += line.height()
            layout.endLayout()
            entries.append((layout, QPointF(left, y), color))
            y += max(28 if index == 0 else 20, int(height + 0.999)) + (8 if index == 0 else 4)
        height = y + 8 + self._ACTION_HEIGHT + self._CARD_PADDING + self._CARD_MARGIN_Y
        return entries, max(self._ROW_HEIGHT, height)

    def paint(self, painter, option, index) -> None:
        """Paint a single job card with background and content layers."""
        job = index.data(Qt.UserRole)
        if not isinstance(job, JobSummary):
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipping(True)
        painter.setClipRect(option.rect)

        card_rect = self._card_rect(option.rect)
        self._draw_card_background(painter, card_rect)
        self._draw_card_contents(painter, option, card_rect, job, self._notices(index))
        painter.restore()

    @staticmethod
    def _notices(index):
        return [value for role in (JobListModel.CPU_FALLBACK_ROLE, JobListModel.COMPLETENESS_ROLE)
                if (value := index.data(role))]

    def editorEvent(self, event, model, option, index):
        """Handle hover and click interactions on card action buttons."""
        job = index.data(Qt.UserRole)
        if not isinstance(job, JobSummary):
            return False

        # Hover updates cursor affordance only; clicks are handled on release.
        if event.type() in {QEvent.Type.MouseMove, QEvent.Type.HoverMove}:
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            self._update_action_cursor(pos, option, job)
            return False

        if event.type() == QEvent.Type.Leave:
            self._clear_action_cursor()
            QToolTip.hideText()
            return False

        if event.type() != QEvent.Type.MouseButtonRelease:
            return False

        if getattr(event, "button", lambda: Qt.MouseButton.NoButton)() != Qt.MouseButton.LeftButton:
            return False

        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        for action_name, _, rect, _, _ in self._action_layout(option, job):
            if rect.contains(pos):
                self.actionTriggered.emit(action_name, job.id)
                return True

        return False

    def helpEvent(self, event, view, option, index) -> bool:
        """Show contextual tooltips for card title and truncated body lines."""
        job = index.data(Qt.UserRole)
        if not isinstance(job, JobSummary):
            return super().helpEvent(event, view, option, index)

        if self._title_rect(option, job).contains(event.pos()):
            QToolTip.showText(event.globalPos(), f"Internal job id: {job.id}", view)
            return True

        QToolTip.hideText()
        return False

    def _draw_card_background(self, painter: QPainter, card_rect: QRect) -> None:
        """Draw the card shadow, fill, and border."""
        base_color = QColor(255, 255, 255, 232) if not isDarkTheme() else QColor(36, 36, 36, 236)
        border_color = QColor(0, 0, 0, 18) if not isDarkTheme() else QColor(255, 255, 255, 24)
        shadow_color = QColor(0, 0, 0, 12) if not isDarkTheme() else QColor(0, 0, 0, 30)

        shadow_rect = QRectF(card_rect).adjusted(0, 1, 0, 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(shadow_color)
        painter.drawRoundedRect(shadow_rect, self._CARD_RADIUS, self._CARD_RADIUS)

        painter.setBrush(base_color)
        painter.setPen(QPen(border_color, 1.2))
        painter.drawRoundedRect(QRectF(card_rect), self._CARD_RADIUS, self._CARD_RADIUS)

    def _draw_card_contents(self, painter: QPainter, option, card_rect: QRect, job: JobSummary, cpu_notice="") -> None:
        entries, _ = self._content_layout(option, job, cpu_notice, option.rect.width())
        for layout, pos, color in entries:
            painter.setPen(color)
            layout.draw(painter, pos + QPointF(option.rect.topLeft()))
        top = card_rect.top() + self._CARD_PADDING
        right = card_rect.right() - self._CARD_PADDING
        badge = self._status_badge_rect(job, right, top, self._body_font(option.font))
        if not badge.isNull():
            self._draw_status_badge(painter, badge, job.status or "N/A", self._body_font(option.font))
        elif (job.status or "").lower() == "running":
            self._draw_running_spinner(painter, self._running_ring_rect(card_rect))
        for _, label, rect, is_primary, icon in self._action_layout(card_rect, job):
            self._draw_action_button(painter, rect, label, icon, is_primary)

    def _action_layout(self, option_or_rect, job: JobSummary) -> list[tuple[str, str, QRect, bool, FluentIcon]]:
        """Compute action button geometry and metadata for the current job."""
        if isinstance(option_or_rect, QRect):
            card_rect = option_or_rect
        else:
            card_rect = self._card_rect(option_or_rect.rect)

        layout: list[tuple[str, str, QRect, bool, FluentIcon]] = []
        y = card_rect.bottom() - self._CARD_PADDING - self._ACTION_HEIGHT
        right = card_rect.right() - self._CARD_PADDING

        # Place buttons from right to left so trailing actions stay pinned to the edge,
        # then reverse back to keep semantic action order for consumers.
        for action_name, label, is_primary, icon in reversed(self._actions_for_job(job)):
            width = self._action_width(label)
            rect = QRect(right - width, y, width, self._ACTION_HEIGHT)
            layout.append((action_name, label, rect, is_primary, icon))
            right = rect.left() - self._ACTION_SPACING

        layout.reverse()
        return layout

    def _draw_action_button(
        self,
        painter: QPainter,
        rect: QRect,
        label: str,
        icon: FluentIcon,
        is_primary: bool,
    ) -> None:
        """Draw one action button with icon and label."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(themeColor() if is_primary else self._action_fill_color())
        painter.drawRoundedRect(QRectF(rect), self._ACTION_RADIUS, self._ACTION_RADIUS)

        if is_primary:
            text_color = QColor("white")
        else:
            border = QColor(0, 0, 0, 16) if not isDarkTheme() else QColor(255, 255, 255, 24)
            painter.setPen(QPen(border, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(rect), self._ACTION_RADIUS, self._ACTION_RADIUS)
            text_color = self._primary_text_color()

        icon_rect = QRect(
            rect.left() + self._ACTION_H_PADDING,
            rect.top() + (rect.height() - self._ACTION_ICON_SIZE) // 2,
            self._ACTION_ICON_SIZE,
            self._ACTION_ICON_SIZE,
        )
        self._draw_action_icon(painter, icon, icon_rect, is_primary)

        text_rect = QRect(
            icon_rect.right() + 6,
            rect.top(),
            rect.right() - icon_rect.right() - self._ACTION_H_PADDING - 6,
            rect.height(),
        )
        painter.setFont(self._action_font())
        painter.setPen(text_color)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
        painter.restore()

    def _draw_running_spinner(self, painter: QPainter, rect: QRect) -> None:
        """Render the animated running-status spinner ring."""
        track_color = QColor(themeColor())
        track_color.setAlpha(50)

        pen = QPen(track_color, self._RUNNING_RING_STROKE)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        active_pen = QPen(themeColor(), self._RUNNING_RING_STROKE)
        active_pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        arc_rect = QRectF(rect).adjusted(
            self._RUNNING_RING_STROKE / 2,
            self._RUNNING_RING_STROKE / 2,
            -self._RUNNING_RING_STROKE / 2,
            -self._RUNNING_RING_STROKE / 2,
        )

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        painter.drawEllipse(arc_rect)

        start_angle = int((-90 - self._running_animation_offset) * 16)
        span_angle = -220 * 16
        painter.setPen(active_pen)
        painter.drawArc(arc_rect, start_angle, span_angle)

        painter.restore()

    def advance_running_animation(self) -> None:
        """Advance spinner animation state for the next repaint."""
        self._running_animation_offset = (self._running_animation_offset + 18) % 360

    def _status_badge_rect(self, job: JobSummary, right: int, top: int, font: QFont) -> QRect:
        """Return the status badge rectangle for non-running jobs."""
        if (job.status or "").lower() == "running":
            return QRect()
        label = (job.status or "N/A").title()
        metrics = QFontMetrics(font)
        width = metrics.horizontalAdvance(label) + 22
        return QRect(right - width, top + 1, width, 24)

    def _title_rect(self, option, job: JobSummary) -> QRect:
        """Calculate the title drawing area while reserving status space."""
        card_rect = self._card_rect(option.rect)
        left = card_rect.left() + self._CARD_PADDING
        top = card_rect.top() + self._CARD_PADDING
        right = card_rect.right() - self._CARD_PADDING

        meta_font = self._body_font(option.font)
        badge_rect = self._status_badge_rect(job, right, top, meta_font)
        ring_rect = self._running_ring_rect(card_rect) if (job.status or "").lower() == "running" else QRect()
        if not badge_rect.isNull():
            title_right = badge_rect.left() - 12
        elif not ring_rect.isNull():
            title_right = ring_rect.left() - 12
        else:
            title_right = right
        return QRect(left, top, max(80, title_right - left), 28)

    def _running_ring_rect(self, card_rect: QRect) -> QRect:
        """Return the rectangle used to draw the running spinner."""
        return QRect(
            card_rect.right() - self._CARD_PADDING - self._RUNNING_RING_SIZE,
            card_rect.top() + self._CARD_PADDING - 2,
            self._RUNNING_RING_SIZE,
            self._RUNNING_RING_SIZE,
        )

    def _actions_top(self, card_rect: QRect, job: JobSummary) -> int:
        """Return the top y-position of the action-button row."""
        actions = self._action_layout(card_rect, job)
        if actions:
            return actions[0][2].top()
        return card_rect.bottom() - self._CARD_PADDING

    def _draw_status_badge(self, painter: QPainter, rect: QRect, status: str, font: QFont) -> None:
        """Draw the rounded status badge with centered label."""
        status_color = self._status_color(status)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(status_color)
        painter.drawRoundedRect(QRectF(rect), 12, 12)
        painter.setFont(font)
        painter.setPen(QColor("white"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, (status or "N/A").title())
        painter.restore()

    def _actions_for_job(self, job: JobSummary) -> list[tuple[str, str, bool, FluentIcon]]:
        """Build the action list available for the job state."""
        actions: list[tuple[str, str, bool, FluentIcon]] = []
        status = job.status or ""

        if status == "pending":
            actions.append(("start", "Start", False, FluentIcon.PLAY))
        elif status == "running":
            actions.append(("stop", "Stop", False, FluentIcon.CLOSE))
        elif status in {"cancelled", "error"}:
            actions.append(("restart", "Restart", False, FluentIcon.SYNC))

        if status == "complete":
            actions.extend(
                [
                    ("review", "Review", True, FluentIcon.VIEW),
                    ("rename", "Rename", False, FluentIcon.EDIT),
                    ("export", "Export", False, FluentIcon.DOWNLOAD),
                ]
            )

        actions.append(("delete", "Delete", False, FluentIcon.DELETE))
        return actions

    def _card_rect(self, item_rect: QRect) -> QRect:
        """Return the inner card rectangle after applying outer margins."""
        return item_rect.adjusted(self._CARD_MARGIN_X, self._CARD_MARGIN_Y, -self._CARD_MARGIN_X, -self._CARD_MARGIN_Y)

    def _status_color(self, status: str | None) -> QColor:
        """Map a job status value to its badge color."""
        status = (status or "").lower()
        if status == "complete":
            return QColor(46, 160, 67)
        if status == "running":
            return themeColor()
        if status == "pending":
            return QColor(230, 140, 30)
        if status == "cancelled":
            return QColor(120, 120, 120)
        if status == "error":
            return QColor(210, 63, 63)
        return QColor(120, 120, 120)

    def _primary_text_color(self) -> QColor:
        """Return the primary text color for the active theme."""
        return QColor(24, 24, 27) if not isDarkTheme() else QColor(244, 244, 245)

    def _secondary_text_color(self) -> QColor:
        """Return the secondary text color for the active theme."""
        return QColor(92, 92, 98) if not isDarkTheme() else QColor(170, 170, 176)

    def _action_fill_color(self) -> QColor:
        """Return the background color used for non-primary actions."""
        return QColor(245, 245, 247) if not isDarkTheme() else QColor(56, 56, 62)

    def _action_font(self) -> QFont:
        """Return the font used by action buttons."""
        return getFont()

    def _action_width(self, label: str) -> int:
        """Compute the pixel width required for an action button label."""
        metrics = QFontMetrics(self._action_font())
        return max(88, self._ACTION_H_PADDING * 2 + self._ACTION_ICON_SIZE + 6 + metrics.horizontalAdvance(label))

    def _draw_action_icon(self, painter: QPainter, icon: FluentIcon, rect: QRect, is_primary: bool) -> None:
        """Draw the action icon with theme-aware foreground color."""
        icon_color = QColor("white") if is_primary else None
        icon_to_draw = icon.icon(color=icon_color) if icon_color is not None else icon.icon()
        icon_to_draw.paint(painter, rect)

    def _body_font(self, base_font: QFont) -> QFont:
        """Return the pixel-sized font used for card body text across platforms."""
        return getFont(CARD_BODY_PIXEL_SIZE, QFont.Weight.Normal)

    def _update_action_cursor(self, pos, option, job: JobSummary) -> None:
        """Set a pointing cursor while hovering actionable button regions."""
        view = self.parent()
        if view is None or not hasattr(view, "viewport"):
            return

        is_over_action = any(rect.contains(pos) for _, _, rect, _, _ in self._action_layout(option, job))
        if is_over_action:
            view.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            view.viewport().unsetCursor()

    def _clear_action_cursor(self) -> None:
        """Clear any cursor override applied by action hover state."""
        view = self.parent()
        if view is not None and hasattr(view, "viewport"):
            view.viewport().unsetCursor()

    @staticmethod
    def _format_model(job: JobSummary) -> str:
        """Return a human-readable model label for the job card."""
        model_id = getattr(job, "model_id", None)
        if model_id:
            spec = MODEL_BY_ID.get(model_id)
            return spec.display_name if spec is not None else model_id
        if (job.job_type or "").lower() == "printed":
            spec = MODEL_BY_ID.get("kosmos-2.5")
            return spec.display_name if spec is not None else "Kosmos-2.5"
        return "N/A"

    @staticmethod
    def _format_device(job: JobSummary) -> str | None:
        """Return a human-readable execution device label when recorded."""
        device = (getattr(job, "device", None) or "").strip().lower()
        if device == "cuda":
            return "GPU (CUDA)"
        if device == "cpu":
            return "CPU"
        return None

    @staticmethod
    def _format_time(timestamp: str | None) -> str:
        """Format ISO timestamps for display, with safe fallback."""
        if not timestamp:
            return "N/A"
        try:
            return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return timestamp
