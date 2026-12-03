"""Per-load GPU memory preflight for OCR models.

Estimates port Richard's resource policy: fp16 model footprint, 30% activation
allowance, and 1 GiB allocator headroom. These are heuristics, not reservations
or guarantees against OOM: memory can change after the snapshot. The compiled
CUDA architecture check precedes memory queries. Known context faults
latch process-wide CPU mode; engine-specific page retries are separate items.
"""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from collections import deque
from math import ceil, isfinite
from threading import Lock, Condition
from typing import Callable

import torch

logger = logging.getLogger("GPUResourceManager")
NO_CUDA_REASON = "No CUDA available"
CPU_RETRY_REASON = "Forced CPU mode for retry"

# Bytes, retained from Richard's May implementation; validate on real hardware.
MODEL_MEMORY_ESTIMATES = {
    "kosmos-2.5": 5.2 * 1024**3,
    "trocr": 0.7 * 1024**3,
    "yolo": 0.3 * 1024**3,
    "churro3b": 7 * 1024**3,  # Wilhelm's estimate; not a VRAM reservation.
}
ACTIVATION_BUFFER_RATIO = 0.3
SAFETY_MARGIN_BYTES = 1024**3
FallbackCallback = Callable[[str, str], None]
_fallback_callback: ContextVar[FallbackCallback | None] = ContextVar("ocr_cpu_fallback", default=None)
_fault_callback: ContextVar[Callable[[str], None] | None] = ContextVar("ocr_cuda_fault", default=None)
_cuda_fault_lock = Lock()
_cuda_fault_reason: str | None = None
_ocr_slot_condition = Condition()
_ocr_slot_waiters = deque()
_ocr_slot_active = None


@contextmanager
def ocr_execution_slot(should_stop_check=None, waiting_callback=None):
    """Serialize GPU-capable OCR runs, including review, until cleanup finishes.

    FIFO admission is process-local, not a VRAM reservation. CPU hosts and a
    latched CUDA fault bypass serialization; loaders still choose the device.
    Unknown CUDA availability serializes conservatively, like job scheduling.
    Waiting is cancellable, has no model-load timeout, and never holds models.
    """
    global _ocr_slot_active
    needs_slot = cuda_fault_reason() is None
    if needs_slot:
        try:
            needs_slot = bool(torch.cuda.is_available())
        except Exception as error:
            report_cuda_fault(error)
            needs_slot = cuda_fault_reason() is None
            logger.warning("Cannot query CUDA availability for OCR admission", exc_info=True)
    if not needs_slot:
        yield not (should_stop_check and should_stop_check())
        return

    ticket = object()
    owns_slot = admitted = waiting = False
    with _ocr_slot_condition:
        _ocr_slot_waiters.append(ticket)
        try:
            while True:
                if should_stop_check and should_stop_check():
                    break
                if cuda_fault_reason() is not None:
                    admitted = True  # Sticky CPU policy; never query CUDA here.
                    break
                if _ocr_slot_active is None and _ocr_slot_waiters[0] is ticket:
                    _ocr_slot_waiters.popleft()
                    _ocr_slot_active = ticket
                    owns_slot = admitted = True
                    break
                if not waiting:
                    waiting = True
                    if waiting_callback:
                        waiting_callback(True)
                _ocr_slot_condition.wait(timeout=0.1)
        finally:
            if ticket in _ocr_slot_waiters:
                _ocr_slot_waiters.remove(ticket)
                _ocr_slot_condition.notify_all()
    try:
        if waiting and waiting_callback:
            waiting_callback(False)
        yield admitted
    finally:
        if owns_slot:
            with _ocr_slot_condition:
                _ocr_slot_active = None
                _ocr_slot_condition.notify_all()


class CUDAContextDisabledError(RuntimeError):
    """An already-loaded CUDA device cannot be reused after a context fault."""


def cuda_fault_reason() -> str | None:
    """First process context fault; only restarting the app clears this latch."""
    with _cuda_fault_lock:
        return _cuda_fault_reason


def is_cuda_context_fault(error: Exception | str) -> bool:
    """Recognize context-poisoning signatures, not generic CUDA/OOM errors.

    Exception chains retain context when a higher-level error wraps the fault.
    A bare AcceleratorError or CUDA error is not sufficient evidence of poison.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, CUDAContextDisabledError):
            return True
        message = str(error).lower()
        if ("device-side assert" in message or
                any(signature in message for signature in
                    ("cudaerrorassert", "cudaerrorillegaladdress", "cudaerrorlaunchfailure")) or
                ("cuda" in message and any(signature in message for signature in
                    ("illegal memory access", "unspecified launch failure",
                     "context is destroyed", "context has been destroyed")))):
            return True
        error = (getattr(error, "__cause__", None) or getattr(error, "__context__", None))
    return False


def report_cuda_fault(error: Exception | str) -> bool:
    """Latch before exception unwinding/cleanup and notify the owning worker."""
    if not is_cuda_context_fault(error):
        return False
    global _cuda_fault_reason
    with _cuda_fault_lock:
        first = _cuda_fault_reason is None
        if first:
            _cuda_fault_reason = str(error)
        reason = _cuda_fault_reason
    if first:
        logger.error("CUDA context fault; using CPU until app restart: %s", reason)
        callback = _fault_callback.get()
        if callback is not None:
            try:
                callback(reason)
            except Exception:
                logger.exception("Could not deliver CUDA restart notice")
    return True


def is_cuda_error(error: Exception | str) -> bool:
    """CUDA failures need propagation/retry, but do not all poison the process."""
    if is_cuda_context_fault(error):
        return True
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if (isinstance(error, torch.OutOfMemoryError) or
                isinstance(error, getattr(torch, "AcceleratorError", ()))):
            return True
        message = str(error).lower()
        if ("out of memory" in message and "cuda" in message) or any(signature in message for signature in (
            "cuda error", "cuda runtime error", "cuda out of memory", "torch.acceleratorerror",
            "cublas_status", "cudnn_status",
        )):
            return True
        error = getattr(error, "__cause__", None) or getattr(error, "__context__", None)
    return False


def ensure_device_usable(device) -> None:
    """Fence already-loaded CUDA models/tensors before subsequent operations."""
    reason = cuda_fault_reason()
    if reason is not None and str(device).startswith("cuda"):
        raise CUDAContextDisabledError(f"CUDA context disabled until app restart: {reason}")


def safe_cuda_cleanup(action, availability_query=None) -> bool:
    """Never query/copy/clear a poisoned context; don't mask an OCR exception."""
    if cuda_fault_reason() is not None:
        return False
    try:
        if not (availability_query or torch.cuda.is_available)():
            return False
        if cuda_fault_reason() is not None:
            return False
        action()
        return True
    except Exception as error:
        report_cuda_fault(error)
        logger.warning("CUDA cleanup skipped/failed: %s", error)
        return False


@contextmanager
def cpu_fallback_notifications(callback: FallbackCallback, fault_callback=None):
    """Bind nested model loads to this worker, restoring context on every exit.

    Unlike the source singleton, callbacks are not shared across worker threads.
    Explicit per-load callbacks still take precedence over this scoped default.
    """
    token = _fallback_callback.set(callback)
    fault_token = _fault_callback.set(fault_callback)
    try:
        yield
    finally:
        _fault_callback.reset(fault_token)
        _fallback_callback.reset(token)


def required_memory_bytes(model_name: str) -> int:
    """Model + activation allowance + safety margin, rounded up to bytes."""
    model_bytes = MODEL_MEMORY_ESTIMATES[model_name]
    return ceil(model_bytes * (1 + ACTIVATION_BUFFER_RATIO) + SAFETY_MARGIN_BYTES)


def _preflight_model_device(model_name: str) -> tuple[str, str | None]:
    fault = cuda_fault_reason()
    if fault is not None:
        return "cpu", f"CUDA disabled until app restart: {fault}"
    if model_name not in MODEL_MEMORY_ESTIMATES:
        return "cpu", f"Unknown model '{model_name}'"

    try:
        has_cuda = torch.cuda.is_available()
    except Exception as exc:
        report_cuda_fault(exc)
        return "cpu", f"Cannot query CUDA availability: {exc}"
    if not has_cuda:
        return "cpu", NO_CUDA_REASON

    # Use the current device, as the loaders do, rather than source GPU 0.
    try:
        major, minor = torch.cuda.get_device_capability()
        capability = f"sm_{major}{minor}"
        supported = torch.cuda.get_arch_list()
    except Exception as exc:
        report_cuda_fault(exc)
        return "cpu", f"Cannot query CUDA capability: {exc}"
    # Generic cubins can run on a GPU with the same major and a higher minor
    # compute capability. For example, sm_86 binary code can run on sm_89.
    if not any(f"sm_{major}{compiled_minor}" in supported for compiled_minor in range(minor + 1)):
        return "cpu", (
            f"GPU CUDA capability {capability} has no compatible compiled architecture "
            "in this PyTorch build; using CPU"
        )

    try:
        free, total = torch.cuda.mem_get_info()
        if not (isfinite(free) and isfinite(total) and
                0 <= free <= total and total > 0):
            raise ValueError("invalid free/total memory snapshot")
        required = required_memory_bytes(model_name)
    except Exception as exc:
        report_cuda_fault(exc)
        return "cpu", f"Cannot query GPU memory: {exc}"
    fault = cuda_fault_reason()
    if fault is not None:
        return "cpu", f"CUDA disabled until app restart: {fault}"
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
    *, force_cpu: bool = False,
) -> tuple[str, str | None]:
    """Choose CUDA when its architecture and free memory pass preflight.

    Query the current CUDA device, matching loaders' ``device_map="cuda"`` /
    ``model.to("cuda")``. Do not cache availability or memory between loads.
    Call this after a cancellable load-lock wait, before allocation. Explicit
    callbacks override the worker-scoped default, which is reset after each job.
    Normal CPU-only operation never queries capability or CUDA memory. Reject
    architectures absent from the build's exact sm_* list before querying memory.
    Query failures choose CPU with a reason instead of preventing model loading.
    Explicit CPU retry mode bypasses CUDA preflight and uses the same notice route.
    """
    if force_cpu:
        fault = cuda_fault_reason()
        device = "cpu"
        reason = f"CUDA disabled until app restart: {fault}" if fault else CPU_RETRY_REASON
    else:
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
