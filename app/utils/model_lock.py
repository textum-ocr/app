import logging
from threading import Lock

logger = logging.getLogger("ModelLock")

_MODEL_LOAD_LOCK_POLL_INTERVAL = 0.5   # seconds between acquire attempts
_MODEL_LOAD_LOCK_BUDGET = 180.0        # total seconds before timeout error


def acquire_model_lock_with_cancellation(lock: Lock, should_stop_check=None) -> bool:
    """Acquire a threading Lock with cancellation and timeout support.

    Returns True if the lock was acquired.
    Returns False if should_stop_check() becomes True while waiting.
    Raises RuntimeError if the wait budget is exceeded.
    """
    elapsed = 0.0
    while not lock.acquire(timeout=_MODEL_LOAD_LOCK_POLL_INTERVAL):
        elapsed += _MODEL_LOAD_LOCK_POLL_INTERVAL
        if should_stop_check and should_stop_check():
            logger.info("model load lock wait cancelled by stop request")
            return False
        if elapsed >= _MODEL_LOAD_LOCK_BUDGET:
            raise RuntimeError(
                f"model load lock not acquired after {elapsed:.0f}s; another job may be stuck"
            )
    return True
