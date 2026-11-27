from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractScrollArea
from qfluentwidgets import ListView


class JobListView(ListView):
    # Tuned to make wheel scrolling not too fast
    _PIXEL_SCROLL_FACTOR = 0.08
    _ANGLE_SCROLL_FACTOR = 0.13

    def __init__(self, parent=None) -> None:
        """Initialize the custom list view and scroll behavior."""
        super().__init__(parent)
        self._disable_fluent_smooth_scroll()

    def _disable_fluent_smooth_scroll(self) -> None:
        """Remove Fluent's smooth-scroll delegate for native wheel control."""
        scroll_delegate = getattr(self, "scrollDelegate", None)
        if scroll_delegate is None:
            return

        self.viewport().removeEventFilter(scroll_delegate)

        # Restore the original policy setters that Fluent replaces.
        self.setVerticalScrollBarPolicy = lambda policy: QAbstractScrollArea.setVerticalScrollBarPolicy(self, policy)
        self.setHorizontalScrollBarPolicy = lambda policy: QAbstractScrollArea.setHorizontalScrollBarPolicy(self, policy)

        scroll_delegate.deleteLater()
        self.scrollDelegate = None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.scheduleDelayedItemsLayout()

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Scale wheel deltas to reduce scroll speed before dispatching."""
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()

        scaled_pixel_delta = pixel_delta
        if not pixel_delta.isNull():
            scaled_pixel_delta = pixel_delta * self._PIXEL_SCROLL_FACTOR

        scaled_angle_delta = angle_delta
        if not angle_delta.isNull():
            scaled_angle_delta = angle_delta * self._ANGLE_SCROLL_FACTOR

        adjusted_event = QWheelEvent(
            event.position(),
            event.globalPosition(),
            scaled_pixel_delta,
            scaled_angle_delta,
            event.buttons(),
            event.modifiers(),
            event.phase(),
            event.inverted(),
            event.source(),
            event.pointingDevice(),
        )
        super().wheelEvent(adjusted_event)
