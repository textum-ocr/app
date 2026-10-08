"""Per-load GPU memory preflight for OCR models.

Estimates port Richard's resource policy: fp16 model footprint, 30% activation
allowance, and 1 GiB allocator headroom. These are heuristics, not reservations
or guarantees against OOM: memory can change after the snapshot. Capability
checks, scheduling, and CUDA-fault recovery belong to separate port items.
"""

import logging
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


def required_memory_bytes(model_name: str) -> int:
    """Model + activation allowance + safety margin, rounded up to bytes."""
    model_bytes = MODEL_MEMORY_ESTIMATES[model_name]
    return ceil(model_bytes * (1 + ACTIVATION_BUFFER_RATIO) + SAFETY_MARGIN_BYTES)


def select_model_device(
    model_name: str, fallback_callback: FallbackCallback | None = None,
) -> tuple[str, str | None]:
    """Choose CUDA only when its current free memory meets the model estimate.

    Query the current CUDA device, matching loaders' ``device_map="cuda"`` /
    ``model.to("cuda")``. Do not cache availability, memory or callbacks between
    loads/jobs. Call this after a cancellable load-lock wait, before allocation.
    A caller may bind its job ID into the callback; nothing is retained globally.
    Normal CPU-only operation never queries CUDA memory. Query failures choose
    CPU with an actionable reason instead of preventing model loading.
    """
    if model_name not in MODEL_MEMORY_ESTIMATES:
        reason = f"Unknown model '{model_name}'"
    else:
        try:
            has_cuda = torch.cuda.is_available()
        except Exception as exc:
            reason = f"Cannot query CUDA availability: {exc}"
        else:
            if not has_cuda:
                reason = "No CUDA available"
            else:
                try:
                    free, total = torch.cuda.mem_get_info()
                    if not (isfinite(free) and isfinite(total) and
                            0 <= free <= total and total > 0):
                        raise ValueError("invalid free/total memory snapshot")
                    required = required_memory_bytes(model_name)
                except Exception as exc:
                    reason = f"Cannot query GPU memory: {exc}"
                else:
                    if free >= required:
                        logger.debug("%s fits: %.2f GiB needed, %.2f GiB free",
                                     model_name, required / 1024**3, free / 1024**3)
                        return "cuda", None
                    reason = (
                        f"Insufficient GPU memory: {model_name} needs "
                        f"{required / 1024**3:.2f} GiB but only {free / 1024**3:.2f} GiB "
                        "available (model + 30% activations + 1 GiB safety margin)"
                    )

    logger.info("Using CPU for %s: %s", model_name, reason)
    if fallback_callback is not None:
        try:
            fallback_callback(model_name, reason)
        except Exception:
            # A broken notification consumer must not turn a viable CPU run
            # into a failed OCR load. The failure remains visible in the log.
            logger.exception("CPU fallback notification failed for %s", model_name)
    return "cpu", reason
