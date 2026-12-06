"""Background update checker controller wired to HomeView and SettingsView."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable

from PySide6.QtCore import QObject, Signal

from app.models.settings import Settings
from app.utils.update_checker import (
    AUTO_CHECK_COOLDOWN_SECONDS,
    SIMULATE_VERSION_ENV_VAR,
    ReleaseInfo,
    UpdateCheckResult,
    fetch_latest_release,
    get_effective_app_version,
    is_newer_version,
    is_update_check_disabled_by_env,
)

logger = logging.getLogger("UpdateChecker")


class UpdateController(QObject):
    """Coordinate asynchronous GitHub update checks without blocking the UI."""

    update_available = Signal(object)
    manual_update_available = Signal(object)
    manual_up_to_date = Signal(str)
    manual_check_unavailable = Signal(str)
    manual_check_busy_changed = Signal(bool)
    _result_ready = Signal(object, bool)

    def __init__(
        self,
        settings: Settings,
        *,
        current_version: str | None = None,
        fetcher: Callable[[str], UpdateCheckResult] = fetch_latest_release,
        now_fn: Callable[[], float] = time.time,
        cooldown_seconds: float = AUTO_CHECK_COOLDOWN_SECONDS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.current_version = current_version if current_version is not None else get_effective_app_version()
        self._fetcher = fetcher
        self._now_fn = now_fn
        self._cooldown_seconds = cooldown_seconds
        self._shutting_down = False
        self._latest_release: ReleaseInfo | None = None
        self._auto_in_flight = False
        self._manual_in_flight = False
        self._result_ready.connect(self._on_worker_completed)

    @property
    def latest_release(self) -> ReleaseInfo | None:
        return self._latest_release

    def check_on_startup(self) -> None:
        """Run a quiet background check on startup if enabled."""
        if self._shutting_down or is_update_check_disabled_by_env():
            return
        try:
            self.settings.reload()
        except Exception:
            pass
        if not self.settings.check_for_updates:
            return

        now = self._now_fn()
        elapsed = now - self.settings.last_update_check_ts
        simulated = bool(os.environ.get(SIMULATE_VERSION_ENV_VAR, "").strip())
        if not simulated and self.settings.last_update_check_ts > 0 and 0 <= elapsed < self._cooldown_seconds:
            cached = ReleaseInfo.from_dict(self.settings.cached_latest_release)
            if cached is not None and is_newer_version(self.current_version, cached.version):
                self._latest_release = cached
                self.update_available.emit(cached)
            return

        if self._auto_in_flight:
            return
        self._auto_in_flight = True
        self._spawn_fetch(manual=False)

    def check_now(self) -> None:
        """Run a live on-demand update check triggered from Settings."""
        if self._shutting_down or self._manual_in_flight:
            return
        self._manual_in_flight = True
        self.manual_check_busy_changed.emit(True)
        self._spawn_fetch(manual=True)

    def _spawn_fetch(self, *, manual: bool) -> None:
        version_snapshot = self.current_version

        def _run() -> None:
            try:
                result = self._fetcher(version_snapshot)
            except Exception as exc:
                result = UpdateCheckResult(
                    release=None,
                    error_detail=f"Unexpected {type(exc).__name__} during update check: {exc}",
                )
            if self._shutting_down:
                return
            try:
                self._result_ready.emit(result, manual)
            except RuntimeError:
                pass

        thread = threading.Thread(
            target=_run,
            name="textum-update-check",
            daemon=True,
        )
        thread.start()

    def _on_worker_completed(self, result: UpdateCheckResult, manual: bool) -> None:
        if manual:
            self._manual_in_flight = False
            self.manual_check_busy_changed.emit(False)
        else:
            self._auto_in_flight = False
        if self._shutting_down:
            return

        if result.release is None:
            detail = result.error_detail or "Unknown network or API error"
            if manual:
                logger.warning("Manual update check could not reach GitHub: %s", detail)
                self.manual_check_unavailable.emit(detail)
            else:
                logger.info("Automatic update check skipped (could not reach GitHub): %s", detail)
            return

        release = result.release
        try:
            self.settings.reload()
            self.settings.last_update_check_ts = self._now_fn()
            self.settings.cached_latest_release = release.to_dict()
        except Exception as exc:
            logger.debug("Could not persist update check cache: %s", exc)

        if is_newer_version(self.current_version, release.version):
            self._latest_release = release
            logger.info("Update available: %s (current: %s)", release.version, self.current_version)
            if manual:
                self.manual_update_available.emit(release)
            elif self.settings.check_for_updates:
                self.update_available.emit(release)
        else:
            self._latest_release = None
            logger.debug("Textum is up to date (current=%s, latest=%s)", self.current_version, release.version)
            if manual:
                self.manual_up_to_date.emit(self.current_version)

    def shutdown(self) -> None:
        """Ignore any in-flight update callback during app exit."""
        self._shutting_down = True
