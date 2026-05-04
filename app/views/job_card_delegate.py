from datetime import datetime

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QToolTip
from qfluentwidgets import FluentIcon, ListItemDelegate, isDarkTheme, themeColor
from qfluentwidgets.common.font import getFont

from app.models.job_db import JobSummary

# TODO move away from brittle pixel height based layout
# to something dynamic, content based, esp to support
# hidpi displays etc

class JobCardDelegate(ListItemDelegate):
    actionTriggered = Signal(str, str)

    _ROW_HEIGHT = 200
    _COMPLETE_ROW_HEIGHT = 212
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
        super().__init__(parent)
        self._running_animation_offset = 0

    def sizeHint(self, option, index) -> QSize:
        job = index.data(Qt.UserRole)
        row_height = self._ROW_HEIGHT
        if isinstance(job, JobSummary):
            if (job.status or "").lower() == "complete":
                row_height = self._COMPLETE_ROW_HEIGHT
            if (job.error_message or "").strip():
                row_height += 32
        return QSize(option.rect.width(), row_height)

    def paint(self, painter, option, index) -> None:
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
        self._draw_card_contents(painter, option, card_rect, job)
        painter.restore()

    def editorEvent(self, event, model, option, index):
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
        job = index.data(Qt.UserRole)
        if not isinstance(job, JobSummary):
            return super().helpEvent(event, view, option, index)

        if self._title_rect(option, job).contains(event.pos()):
            QToolTip.showText(event.globalPos(), f"Internal job id: {job.id}", view)
            return True

        QToolTip.hideText()
        return False

    def _draw_card_background(self, painter: QPainter, card_rect: QRect) -> None:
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

    def _draw_card_contents(self, painter: QPainter, option, card_rect: QRect, job: JobSummary) -> None:
        left = card_rect.left() + self._CARD_PADDING
        top = card_rect.top() + self._CARD_PADDING
        right = card_rect.right() - self._CARD_PADDING

        title_font = QFont(option.font)
        title_font.setBold(False)
        title_font.setPointSize(title_font.pointSize() + 2)
        meta_font = self._body_font(option.font)

        badge_rect = self._status_badge_rect(job, right, top, meta_font)
        title_rect = self._title_rect(option, job)
        self._draw_text_line(painter, title_rect, job.name or "Unnamed Job", title_font, self._primary_text_color(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        # Badge and spinner share the top-right slot: non-running jobs show badge,
        # running jobs swap that area for the animated ring.
        if not badge_rect.isNull():
            self._draw_status_badge(painter, badge_rect, job.status or "N/A", meta_font)
        elif job.status == "running":
            self._draw_running_spinner(painter, self._running_ring_rect(card_rect))

        line_y = title_rect.bottom() + 8
        line_height = 20
        body_bottom = self._actions_top(card_rect, job) - 8

        meta_line = "  |  ".join(
            [
                f"Job Type: {job.job_type or 'N/A'}",
                f"Input: {job.input_type or 'N/A'}",
                f"Language: {job.main_language or 'N/A'}",
            ]
        )
        line_y = self._draw_body_line(
            painter,
            left,
            line_y,
            right,
            body_bottom,
            line_height,
            meta_line,
            meta_font,
            self._secondary_text_color(),
        )

        time_line = "  |  ".join(
            [
                f"Added: {self._format_time(job.added_time)}",
                f"Started: {self._format_time(job.start_time)}",
                f"Ended: {self._format_time(job.end_time)}",
            ]
        )
        line_y = self._draw_body_line(
            painter,
            left,
            line_y,
            right,
            body_bottom,
            line_height,
            time_line,
            meta_font,
            self._secondary_text_color(),
        )

        path_text = f"Input Path: {job.input_path or 'N/A'}"
        line_y = self._draw_body_line(
            painter,
            left,
            line_y,
            right,
            body_bottom,
            line_height,
            path_text,
            meta_font,
            self._secondary_text_color(),
            spacing=6,
        )

        error_message = (job.error_message or "").strip()
        if error_message:
            error_text = f"Error: {error_message}"
            error_color = QColor(180, 60, 60) if not isDarkTheme() else QColor(255, 146, 146)
            available_height = body_bottom - line_y
            if available_height >= line_height:
                error_rect = QRect(left, line_y, right - left, available_height)
                self._draw_wrapped_text(painter, error_rect, error_text, meta_font, error_color, max_lines=2)

        for action_name, label, rect, is_primary, icon in self._action_layout(card_rect, job):
            self._draw_action_button(painter, rect, label, icon, is_primary)

    def _action_layout(self, option_or_rect, job: JobSummary) -> list[tuple[str, str, QRect, bool, FluentIcon]]:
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

    def _draw_wrapped_text(self, painter: QPainter, rect: QRect, text: str, font: QFont, color: QColor, max_lines: int) -> None:
        painter.save()
        painter.setFont(font)
        painter.setPen(color)
        metrics = QFontMetrics(font)

        line_spacing = metrics.lineSpacing()
        max_width = rect.width()
        words = text.split()
        lines: list[str] = []
        current_line = ""

        # Wrap by words first, then elide the final rendered line to cap height.
        for word in words:
            candidate = word if not current_line else f"{current_line} {word}"
            if metrics.horizontalAdvance(candidate) <= max_width:
                current_line = candidate
                continue

            if current_line:
                lines.append(current_line)
            current_line = word
            if len(lines) == max_lines - 1:
                break

        if current_line:
            if len(lines) >= max_lines:
                lines[-1] = metrics.elidedText(lines[-1], Qt.TextElideMode.ElideRight, max_width)
            else:
                lines.append(current_line)

        if len(lines) > max_lines:
            lines = lines[:max_lines]
        if lines:
            lines[-1] = metrics.elidedText(lines[-1], Qt.TextElideMode.ElideRight, max_width)

        text_rect = QRect(rect)
        text_rect.setHeight(min(rect.height(), line_spacing * max_lines))
        for line in lines:
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, line)
            text_rect.translate(0, line_spacing)

        painter.restore()

    def _draw_running_spinner(self, painter: QPainter, rect: QRect) -> None:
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
        self._running_animation_offset = (self._running_animation_offset + 18) % 360

    def _status_badge_rect(self, job: JobSummary, right: int, top: int, font: QFont) -> QRect:
        if (job.status or "").lower() == "running":
            return QRect()
        label = (job.status or "N/A").title()
        metrics = QFontMetrics(font)
        width = metrics.horizontalAdvance(label) + 22
        return QRect(right - width, top + 1, width, 24)

    def _title_rect(self, option, job: JobSummary) -> QRect:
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
        return QRect(
            card_rect.right() - self._CARD_PADDING - self._RUNNING_RING_SIZE,
            card_rect.top() + self._CARD_PADDING - 2,
            self._RUNNING_RING_SIZE,
            self._RUNNING_RING_SIZE,
        )

    def _actions_top(self, card_rect: QRect, job: JobSummary) -> int:
        actions = self._action_layout(card_rect, job)
        if actions:
            return actions[0][2].top()
        return card_rect.bottom() - self._CARD_PADDING

    def _draw_status_badge(self, painter: QPainter, rect: QRect, status: str, font: QFont) -> None:
        status_color = self._status_color(status)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(status_color)
        painter.drawRoundedRect(QRectF(rect), 12, 12)
        painter.setFont(font)
        painter.setPen(QColor("white"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, (status or "N/A").title())
        painter.restore()

    def _draw_text_line(self, painter: QPainter, rect: QRect, text: str, font: QFont, color: QColor, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter) -> None:
        painter.save()
        painter.setFont(font)
        painter.setPen(color)
        metrics = QFontMetrics(font)
        elided = metrics.elidedText(text, Qt.TextElideMode.ElideRight, rect.width())
        painter.drawText(rect, alignment, elided)
        painter.restore()

    def _draw_body_line(
        self,
        painter: QPainter,
        left: int,
        top: int,
        right: int,
        body_bottom: int,
        line_height: int,
        text: str,
        font: QFont,
        color: QColor,
        spacing: int = 4,
    ) -> int:
        if top + line_height > body_bottom:
            return top

        self._draw_text_line(
            painter,
            QRect(left, top, right - left, line_height),
            text,
            font,
            color,
        )
        return top + line_height + spacing

    def _actions_for_job(self, job: JobSummary) -> list[tuple[str, str, bool, FluentIcon]]:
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
        return item_rect.adjusted(self._CARD_MARGIN_X, self._CARD_MARGIN_Y, -self._CARD_MARGIN_X, -self._CARD_MARGIN_Y)

    def _status_color(self, status: str | None) -> QColor:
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
        return QColor(24, 24, 27) if not isDarkTheme() else QColor(244, 244, 245)

    def _secondary_text_color(self) -> QColor:
        return QColor(92, 92, 98) if not isDarkTheme() else QColor(170, 170, 176)

    def _action_fill_color(self) -> QColor:
        return QColor(245, 245, 247) if not isDarkTheme() else QColor(56, 56, 62)

    def _action_font(self) -> QFont:
        return getFont()

    def _action_width(self, label: str) -> int:
        metrics = QFontMetrics(self._action_font())
        return max(88, self._ACTION_H_PADDING * 2 + self._ACTION_ICON_SIZE + 6 + metrics.horizontalAdvance(label))

    def _draw_action_icon(self, painter: QPainter, icon: FluentIcon, rect: QRect, is_primary: bool) -> None:
        icon_color = QColor("white") if is_primary else None
        icon_to_draw = icon.icon(color=icon_color) if icon_color is not None else icon.icon()
        icon_to_draw.paint(painter, rect)

    def _body_font(self, base_font: QFont) -> QFont:
        font = QFont(base_font)
        font.setPointSize(max(10, font.pointSize() + 1))
        return font

    def _update_action_cursor(self, pos, option, job: JobSummary) -> None:
        view = self.parent()
        if view is None or not hasattr(view, "viewport"):
            return

        is_over_action = any(rect.contains(pos) for _, _, rect, _, _ in self._action_layout(option, job))
        if is_over_action:
            view.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            view.viewport().unsetCursor()

    def _clear_action_cursor(self) -> None:
        view = self.parent()
        if view is not None and hasattr(view, "viewport"):
            view.viewport().unsetCursor()

    @staticmethod
    def _format_time(timestamp: str | None) -> str:
        if not timestamp:
            return "N/A"
        try:
            return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return timestamp