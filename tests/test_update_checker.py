"""Unit and offscreen Qt UI tests for the GitHub update checker and Home notice."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import unittest
import urllib.error
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import InfoBar

from app.controller.update_controller import UpdateController
from app.models.settings import Settings
from app.utils.update_checker import (
    GITHUB_RELEASES_URL,
    HUGGINGFACE_RELEASES_URL,
    ReleaseInfo,
    UpdateCheckResult,
    fetch_latest_release,
    get_effective_app_version,
    is_newer_version,
    parse_semver,
    sanitize_release_url,
)
from app.views.home_view import HomeView
from app.views.settings_view import SettingsView
from app.views.update_dialog import UpdateInfoDialog, build_update_steps_text


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _pump_events(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    QCoreApplication.processEvents()
    return bool(predicate())


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class UpdateCheckerPureTests(unittest.TestCase):
    def test_semver_parsing_and_comparison(self):
        self.assertEqual(parse_semver("0.4.0"), (0, 4, 0))
        self.assertEqual(parse_semver("v0.10.2"), (0, 10, 2))
        self.assertIsNone(parse_semver("not-a-version"))

        self.assertTrue(is_newer_version("0.3.0", "0.4.0"))
        self.assertTrue(is_newer_version("0.9.0", "0.10.0"))
        self.assertFalse(is_newer_version("0.4.0", "0.4.0"))
        self.assertFalse(is_newer_version("0.4.1", "0.4.0"))
        self.assertFalse(is_newer_version("0.4.0", "invalid"))

    def test_fetch_latest_release_parses_valid_github_payload(self):
        payload = json.dumps({
            "tag_name": "v0.4.0",
            "html_url": "https://github.com/textum-ocr/app/releases/tag/v0.4.0",
            "published_at": "2026-12-06T12:00:00Z",
            "draft": False,
            "prerelease": False,
        }).encode("utf-8")

        with patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
            result = fetch_latest_release("0.3.0")

        self.assertIsNone(result.error_detail)
        self.assertIsNotNone(result.release)
        self.assertEqual(result.release.version, "0.4.0")
        self.assertEqual(result.release.tag_name, "v0.4.0")
        self.assertEqual(result.release.html_url, "https://github.com/textum-ocr/app/releases/tag/v0.4.0")

    def test_fetch_latest_release_ignores_drafts_and_returns_detailed_errors_offline(self):
        draft_payload = json.dumps({"tag_name": "v0.5.0", "draft": True}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeResponse(draft_payload)):
            res_draft = fetch_latest_release("0.3.0")
        self.assertIsNone(res_draft.release)
        self.assertIn("draft", res_draft.error_detail or "")

        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("nodename nor servname provided")):
            res_offline = fetch_latest_release("0.3.0")
        self.assertIsNone(res_offline.release)
        self.assertIn("URLError", res_offline.error_detail or "")
        self.assertIn("nodename", res_offline.error_detail or "")

        http_err = urllib.error.HTTPError(
            url="https://api.github.com/repos/textum-ocr/app/releases/latest",
            code=403,
            msg="Forbidden",
            hdrs={"X-RateLimit-Remaining": "0"},
            fp=io.BytesIO(b'{"message": "API rate limit exceeded"}'),
        )
        with patch("urllib.request.urlopen", side_effect=http_err):
            res_http = fetch_latest_release("0.3.0")
        self.assertIsNone(res_http.release)
        self.assertIn("HTTP 403", res_http.error_detail or "")
        self.assertIn("X-RateLimit-Remaining=0", res_http.error_detail or "")
        self.assertIn("API rate limit exceeded", res_http.error_detail or "")

    def test_build_update_steps_text_covers_all_platforms(self):
        rel = ReleaseInfo(version="0.4.0", tag_name="v0.4.0", html_url="https://github.com/textum-ocr/app/releases/tag/v0.4.0")
        self.assertIn("textum-dist-windows-0.4.0.zip", build_update_steps_text(rel, "windows"))
        self.assertIn("textum-dist-linux-0.4.0.AppImage", build_update_steps_text(rel, "linux_appimage"))
        self.assertIn("textum-dist-linux-0.4.0.tar.gz", build_update_steps_text(rel, "linux_tar"))
        self.assertIn("v0.4.0", build_update_steps_text(rel, "source"))

    def test_simulate_version_env_var_overrides_effective_version(self):
        with patch.dict(os.environ, {"TEXTUM_SIMULATE_VERSION": "v0.1.0"}):
            self.assertEqual(get_effective_app_version(), "0.1.0")

    def test_release_url_sanitization_rejects_untrusted_schemes_and_hosts(self):
        valid = "https://github.com/textum-ocr/app/releases/tag/v0.9.0"
        self.assertEqual(sanitize_release_url(valid), valid)
        for bad in (
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://evil.example/textum",
            "http://github.com/textum-ocr/app/releases",
            "",
            None,
        ):
            self.assertEqual(sanitize_release_url(bad), GITHUB_RELEASES_URL)

        cached = ReleaseInfo.from_dict({
            "version": "0.9.0",
            "tag_name": "v0.9.0",
            "html_url": "file:///tmp/evil",
        })
        self.assertIsNotNone(cached)
        self.assertEqual(cached.html_url, GITHUB_RELEASES_URL)


class UpdateCheckerUITests(unittest.TestCase):
    def setUp(self):
        self.app = _ensure_qapp()
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self._patch_data_dir = patch("app.models.settings.get_app_data_dir", return_value=self.data_dir)
        self._patch_app_paths = patch("app.utils.app_paths.get_app_data_dir", return_value=self.data_dir)
        self._patch_data_dir.start()
        self._patch_app_paths.start()
        self.settings = Settings()

    def tearDown(self):
        self._patch_app_paths.stop()
        self._patch_data_dir.stop()
        self._tmp.cleanup()

    def test_settings_default_enables_update_checks(self):
        self.assertTrue(self.settings.check_for_updates)
        self.settings.check_for_updates = False
        reloaded = Settings()
        self.assertFalse(reloaded.check_for_updates)

    def test_startup_check_offline_is_completely_silent_in_ui_and_logs_detail(self):
        def offline_fetcher(_ver: str) -> UpdateCheckResult:
            return UpdateCheckResult(release=None, error_detail="URLError contacting GitHub: offline")

        controller = UpdateController(
            self.settings,
            current_version="0.3.0",
            fetcher=offline_fetcher,
            cooldown_seconds=3600,
        )
        received_updates = []
        received_manual_errors = []
        controller.update_available.connect(received_updates.append)
        controller.manual_check_unavailable.connect(received_manual_errors.append)

        with (
            patch.dict(os.environ, {"TEXTUM_DISABLE_UPDATE_CHECK": ""}),
            self.assertLogs("UpdateChecker", level=logging.INFO) as logs,
        ):
            controller.check_on_startup()
            self.assertTrue(_pump_events(lambda: not controller._auto_in_flight))

        self.assertEqual(received_updates, [])
        self.assertEqual(received_manual_errors, [])
        self.assertTrue(any("URLError contacting GitHub: offline" in line for line in logs.output))
        controller.shutdown()

    def test_startup_check_caches_release_and_re_emits_on_restart_within_cooldown(self):
        release = ReleaseInfo(
            version="0.4.0",
            tag_name="v0.4.0",
            html_url="https://github.com/textum-ocr/app/releases/tag/v0.4.0",
        )
        calls = []

        def fake_fetcher(_ver: str) -> UpdateCheckResult:
            calls.append(1)
            return UpdateCheckResult(release=release)

        now_value = [1000.0]
        controller1 = UpdateController(
            self.settings,
            current_version="0.3.0",
            fetcher=fake_fetcher,
            now_fn=lambda: now_value[0],
            cooldown_seconds=3600,
        )
        seen1 = []
        controller1.update_available.connect(seen1.append)
        with patch.dict(os.environ, {"TEXTUM_DISABLE_UPDATE_CHECK": ""}):
            controller1.check_on_startup()
            self.assertTrue(_pump_events(lambda: len(seen1) == 1))
        self.assertEqual(len(calls), 1)
        controller1.shutdown()

        # Simulate app restart 10 minutes later: should show cached update without hitting network
        now_value[0] = 1600.0
        controller2 = UpdateController(
            Settings(),
            current_version="0.3.0",
            fetcher=fake_fetcher,
            now_fn=lambda: now_value[0],
            cooldown_seconds=3600,
        )
        seen2 = []
        controller2.update_available.connect(seen2.append)
        with patch.dict(os.environ, {"TEXTUM_DISABLE_UPDATE_CHECK": ""}):
            controller2.check_on_startup()
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(seen2), 1)
        self.assertEqual(seen2[0].version, "0.4.0")
        controller2.shutdown()

    def test_manual_check_offline_logs_warning_and_shows_neutral_info_bar(self):
        def offline_fetcher(_ver: str) -> UpdateCheckResult:
            return UpdateCheckResult(release=None, error_detail="URLError contacting GitHub: network unreachable")

        controller = UpdateController(self.settings, current_version="0.3.0", fetcher=offline_fetcher)
        settings_view = SettingsView(update_controller=controller)
        self.addCleanup(settings_view.deleteLater)
        self.addCleanup(controller.shutdown)

        with (
            patch.object(InfoBar, "info") as mock_info,
            patch.object(InfoBar, "error") as mock_error,
            self.assertLogs("UpdateChecker", level=logging.WARNING) as logs,
        ):
            settings_view.check_updates_now_btn.click()
            self.assertTrue(_pump_events(lambda: mock_info.called))

        mock_error.assert_not_called()
        self.assertEqual(mock_info.call_args.kwargs["content"], "Could not reach GitHub right now.")
        self.assertTrue(any("network unreachable" in line for line in logs.output))

    def test_home_view_option_a_notice_dismiss_is_session_only_and_disable_syncs_settings(self):
        release = ReleaseInfo(
            version="0.4.0",
            tag_name="v0.4.0",
            html_url="https://github.com/textum-ocr/app/releases/tag/v0.4.0",
        )
        with patch("app.views.home_view.validate_installation", return_value=(True, "ok")):
            settings_view = SettingsView()
            home_view = HomeView(on_update_checks_disabled=settings_view.sync_update_check_switch)
        self.addCleanup(settings_view.deleteLater)
        self.addCleanup(home_view.deleteLater)

        self.assertTrue(home_view._update_notice_container.isHidden())
        home_view.show_update_notice(release)
        self.assertFalse(home_view._update_notice_container.isHidden())
        self.assertIsNotNone(home_view._update_notice_bar)
        self.assertEqual(home_view._update_notice_bar.titleLabel.text(), "Textum version 0.4.0 is available")
        home_view.resize(960, 700)
        home_view.show()
        self.app.processEvents()
        bar = home_view._update_notice_bar
        centers = [
            w.geometry().y() + w.geometry().height() / 2.0
            for w in (bar.iconWidget, bar.titleLabel, home_view._update_how_to_btn, home_view._update_more_btn, bar.closeButton)
        ]
        self.assertLessEqual(max(centers) - min(centers), 1.5)

        # Clicking X dismisses for this session only (does NOT turn off check_for_updates)
        home_view._update_notice_bar.closeButton.click()
        self.app.processEvents()
        self.assertTrue(home_view._update_notice_container.isHidden())
        self.assertTrue(Settings().check_for_updates)

        # Automatic re-notify in the same session respects the session dismiss
        home_view.show_update_notice(release)
        self.assertTrue(home_view._update_notice_container.isHidden())

        # Forced show (manual check) or a fresh HomeView instance (restart) shows it again
        home_view.show_update_notice(release, force=True)
        self.assertFalse(home_view._update_notice_container.isHidden())

        # Disabling update checks from the notice persists and syncs SettingsView
        with patch.object(InfoBar, "info") as mock_info:
            home_view._disable_update_checks()
        self.assertFalse(Settings().check_for_updates)
        self.assertFalse(settings_view.check_for_updates_switch.isChecked())
        self.assertTrue(home_view._update_notice_container.isHidden())
        mock_info.assert_called_once()

    def test_update_info_dialog_opens_download_page_on_accept(self):
        release = ReleaseInfo(
            version="0.4.0",
            tag_name="v0.4.0",
            html_url="https://github.com/textum-ocr/app/releases/tag/v0.4.0",
        )
        host = QWidget()
        host.resize(1000, 700)
        self.addCleanup(host.deleteLater)
        dialog = UpdateInfoDialog(release, current_version="0.3.0", install_kind="linux_appimage", parent=host)
        self.addCleanup(dialog.deleteLater)
        self.assertIn("v0.4.0", dialog.title_label.text())
        self.assertIn("textum-dist-linux-0.4.0.AppImage", dialog.steps_label.text())

        with patch("app.views.update_dialog.QDesktopServices.openUrl") as mock_open:
            dialog.accept()
        mock_open.assert_called_once()
        self.assertEqual(mock_open.call_args.args[0].toString(), HUGGINGFACE_RELEASES_URL)

    def test_settings_update_toggle_reloads_before_saving_to_preserve_cached_release(self):
        settings_view = SettingsView()
        self.addCleanup(settings_view.deleteLater)

        # Simulate UpdateController writing cache while SettingsView is already open
        external = Settings()
        external.last_update_check_ts = 123456.0
        external.cached_latest_release = {
            "version": "0.9.0",
            "tag_name": "v0.9.0",
            "html_url": "https://github.com/textum-ocr/app/releases/tag/v0.9.0",
            "published_at": "",
        }

        with patch.object(InfoBar, "success"):
            settings_view._on_check_for_updates_changed(False)

        reloaded = Settings()
        self.assertFalse(reloaded.check_for_updates)
        self.assertEqual(reloaded.last_update_check_ts, 123456.0)
        self.assertEqual(reloaded.cached_latest_release["version"], "0.9.0")

    def test_manual_check_emits_only_manual_update_signal_once(self):
        release = ReleaseInfo(
            version="0.9.0",
            tag_name="v0.9.0",
            html_url="https://github.com/textum-ocr/app/releases/tag/v0.9.0",
        )
        controller = UpdateController(
            self.settings,
            current_version="0.3.0",
            fetcher=lambda _ver: UpdateCheckResult(release=release),
        )
        self.addCleanup(controller.shutdown)
        auto_seen = []
        manual_seen = []
        controller.update_available.connect(auto_seen.append)
        controller.manual_update_available.connect(manual_seen.append)

        controller.check_now()
        self.assertTrue(_pump_events(lambda: len(manual_seen) == 1))
        self.assertEqual(auto_seen, [])
        self.assertEqual(len(manual_seen), 1)


if __name__ == "__main__":
    unittest.main()
