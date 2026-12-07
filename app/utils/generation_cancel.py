"""Per-token generation cancellation helpers for Hugging Face OCR models."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Optional

StopCheck = Callable[[], bool]

_active_stop_check: ContextVar[Optional[StopCheck]] = ContextVar(
    "textum_active_stop_check",
    default=None,
)


@contextmanager
def active_stop_check_context(should_stop_check: Optional[StopCheck]):
    """Bind a cooperative stop check for nested generation calls on this thread."""
    token = _active_stop_check.set(should_stop_check)
    try:
        yield
    finally:
        _active_stop_check.reset(token)


def current_stop_check() -> Optional[StopCheck]:
    """Return the active thread/context stop check, if any."""
    return _active_stop_check.get()


def is_stop_requested(should_stop_check: Optional[StopCheck] = None) -> bool:
    """Return True if either the explicit or ambient stop check has been triggered."""
    effective = should_stop_check or _active_stop_check.get()
    return bool(effective and effective())


def build_stopping_criteria(should_stop_check: Optional[StopCheck] = None):
    """Build a transformers StoppingCriteriaList for per-token cancellation, or None."""
    effective = should_stop_check or _active_stop_check.get()
    if effective is None:
        return None

    import torch
    from transformers.generation.stopping_criteria import (
        StoppingCriteria,
        StoppingCriteriaList,
    )

    class _StopCheckStoppingCriteria(StoppingCriteria):
        def __init__(self, stop_check: StopCheck):
            super().__init__()
            self._stop_check = stop_check

        def __call__(self, input_ids, scores, **kwargs):
            stopped = bool(self._stop_check())
            if hasattr(input_ids, "shape") and hasattr(input_ids, "device"):
                return torch.full(
                    (input_ids.shape[0],),
                    stopped,
                    device=input_ids.device,
                    dtype=torch.bool,
                )
            return stopped

    return StoppingCriteriaList([_StopCheckStoppingCriteria(effective)])
