"""Per-load GPU memory preflight for OCR models.

Estimates port Richard's resource policy: fp16 model footprint, 30% activation
allowance, and 1 GiB allocator headroom. These are heuristics, not reservations
or guarantees against OOM: memory can change after the snapshot. Wilhelm's
exact compiled-architecture check precedes memory queries. Scheduling and
CUDA-fault recovery belong to separate port items.
"""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil, isfinite
from typing import Callable

import torch

logger = logging.getLogger("GPUResourceManager")

# Bytes, retained from Richard's May implementation; validate on real hardware.
MODEL_MEMORY_ESTIMATES = {
    "kosmos-2.5": 5.2 * 1024**3,
    "trocr": 0.7 * 1024**3,
    "yolo": 0.3 * 1024**3,
}
ACTIVATION_BUFFER_RATIO = 0.3
SAFETY_MARGIN_BYTES = 1024**3
FallbackCallback = Callable[[str, str], None]
_fallback_callback: ContextVar[FallbackCallback | None] = ContextVar("ocr_cpu_fallback", default=None)


@contextmanager
def cpu_fallback_notifications(callback: FallbackCallback):
    """Bind nested model loads to this worker, restoring context on every exit.

    Unlike the source singleton, callbacks are not shared across worker threads.
    Explicit per-load callbacks still take precedence over this scoped default.
    """
    token = _fallback_callback.set(callback)
    try:
        yield
    finally:
        _fallback_callback.reset(token)


def required_memory_bytes(model_name: str) -> int:
    """Model + activation allowance + safety margin, rounded up to bytes."""
    model_bytes = MODEL_MEMORY_ESTIMATES[model_name]
    return ceil(model_bytes * (1 + ACTIVATION_BUFFER_RATIO) + SAFETY_MARGIN_BYTES)


def _preflight_model_device(model_name: str) -> tuple[str, str | None]:
    if model_name not in MODEL_MEMORY_ESTIMATES:
        return "cpu", f"Unknown model '{model_name}'"

    try:
        has_cuda = torch.cuda.is_available()
    except Exception as exc:
        return "cpu", f"Cannot query CUDA availability: {exc}"
    if not has_cuda:
        return "cpu", "No CUDA available"

    # Use the current device, as the loaders do, rather than source GPU 0.
    # Exact sm_* membership preserves Wilhelm's conservative source policy;
    # absence is not proof that no CUDA binary/PTX compatibility exists.
    try:
        major, minor = torch.cuda.get_device_capability()
        capability = f"sm_{major}{minor}"
        supported = torch.cuda.get_arch_list()
    except Exception as exc:
        return "cpu", f"Cannot query CUDA capability: {exc}"
    if capability not in supported:
        return "cpu", (
            f"GPU CUDA capability {capability} is not listed in this PyTorch "
            "build's compiled architectures; using CPU"
        )

    try:
        free, total = torch.cuda.mem_get_info()
        if not (isfinite(free) and isfinite(total) and
                0 <= free <= total and total > 0):
            raise ValueError("invalid free/total memory snapshot")
        required = required_memory_bytes(model_name)
    except Exception as exc:
        return "cpu", f"Cannot query GPU memory: {exc}"
    if free >= required:
        logger.debug("%s fits: %.2f GiB needed, %.2f GiB free",
                     model_name, required / 1024**3, free / 1024**3)
        return "cuda", None
    return "cpu", (
        f"Insufficient GPU memory: {model_name} needs "
        f"{required / 1024**3:.2f} GiB but only {free / 1024**3:.2f} GiB "
        "available (model + 30% activations + 1 GiB safety margin)"
    )


def select_model_device(
    model_name: str, fallback_callback: FallbackCallback | None = None,
) -> tuple[str, str | None]:
    """Choose CUDA when its architecture and free memory pass preflight.

    Query the current CUDA device, matching loaders' ``device_map="cuda"`` /
    ``model.to("cuda")``. Do not cache availability or memory between loads.
    Call this after a cancellable load-lock wait, before allocation. Explicit
    callbacks override the worker-scoped default, which is reset after each job.
    Normal CPU-only operation never queries capability or CUDA memory. Reject
    architectures absent from the build's exact sm_* list before querying memory.
    Query failures choose CPU with a reason instead of preventing model loading.
    """
    device, reason = _preflight_model_device(model_name)
    if device == "cuda":
        return device, reason
    logger.info("Using CPU for %s: %s", model_name, reason)
    if fallback_callback is None:
        fallback_callback = _fallback_callback.get()
    if fallback_callback is not None:
        try:
            fallback_callback(model_name, reason)
        except Exception:
            # A broken notification consumer must not turn a viable CPU run
            # into a failed OCR load. The failure remains visible in the log.
            logger.exception("CPU fallback notification failed for %s", model_name)
    return "cpu", reason
