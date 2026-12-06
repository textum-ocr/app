# Update Checker & Notification Plan

Status: **Implemented (Option A, session-only dismiss, per-platform CI guard without backports)**  
Target feature: Quiet, non-intrusive update notification on the Home Screen plus a Settings toggle (enabled by default).

## 1. Goals and Constraints

- **Enabled by default** (`check_for_updates = True` in `settings.json`), with a clear toggle in **Settings**.
- **No unsolicited popups:** Never open a modal "New update available" dialog automatically on startup.
- **Quiet Home Screen notice:** Show a compact, native PySide6-Fluent-Widgets (`qfluentwidgets`) notice on `HomeView` only when a newer published release exists.
- **Three clear user actions on the notice without visual clutter:**
  1. Open an **"Update Available / How to Update"** dialog (user-initiated only) with OS-specific replacement steps and download links.
  2. Dismiss the notice with an **`X`** button.
  3. Disable automatic update checks directly from the notice (or in Settings).
- **Offline-friendly & never shows errors:** Runs asynchronously after the main window appears with a short HTTP timeout (5 s). On air-gapped or offline PCs (DNS failure, no network, timeout, HTTP error, or rate limit), automatic checks fail **completely silently** — zero popups, zero error banners, zero warning toasts, only a quiet `DEBUG` log entry. Even if a user manually clicks **Check now** in Settings while offline, show a neutral `InfoBar.info` ("Could not reach GitHub right now") rather than an error dialog or red error banner.
- **Privacy-respecting:** Sends a single read-only HTTPS `GET` to the GitHub Releases API (`https://api.github.com/repos/textum-ocr/app/releases/latest`) with no user identifiers or telemetry. Zero network calls when disabled.
- **Zero new Python dependencies:** Uses Python's standard library (`urllib.request`, `json`) plus existing PySide6 threading primitives.

## 2. Home Screen Notice Mockup Options

All four options use components available in Textum's pinned `PySide6-Fluent-Widgets` package and avoid floating over the Textum logo.

### Option A (Recommended) — Inline Top `InfoBar` + Primary Action + `...` `RoundMenu` + `X`

```text
+-----------------------------------------------------------------------------+
|  (i)  Textum v0.4.0 is available                [How to update]  [...]  [X] |
+-----------------------------------------------------------------------------+
```

- **Widgets:**
  - `InfoBar` with `InfoBarPosition.NONE`, `duration=-1`, `isClosable=True` inserted at the top of `HomeView`'s `QVBoxLayout` (or a styled inline `CardWidget` matching Fluent InfoBar styling for full layout control)
  - `PushButton("How to update")` -> opens `UpdateInfoDialog`
  - `TransparentToolButton(FluentIcon.MORE)` -> opens a `RoundMenu` containing:
    - `Action(FluentIcon.PAUSE, "Turn off update checks")`
    - `Action(FluentIcon.LINK, "View release notes")`
  - Built-in `X` close button -> dismisses notice for `v0.4.0`
- **Why it works well:** Only one labeled button sits on the bar, so it never feels cramped even on narrower windows, while "Turn off update checks" stays one click away on the notice itself.

### Option B — Inline Top `InfoBar` + `SplitPushButton` + `X`

```text
+-----------------------------------------------------------------------------+
|  (i)  Textum v0.4.0 is available              [ How to update | v ]    [X]  |
+-----------------------------------------------------------------------------+
```

- **Widgets:**
  - `InfoBar` (`InfoBarPosition.NONE`, `duration=-1`, `isClosable=True`)
  - `SplitPushButton` (or `PrimarySplitPushButton`) with main click -> `UpdateInfoDialog`, and dropdown `RoundMenu` (`v`) -> `"Turn off update checks"` and `"View release notes"`
  - Built-in `X` close button -> dismisses notice for `v0.4.0`
- **Trade-off:** Even fewer controls on the bar (just two), though the dropdown arrow is slightly less discoverable than `...` for finding "Turn off update checks".

### Option C — Inline Top `InfoBar` + Primary Button + Subtle Text Button + `X`

```text
+-----------------------------------------------------------------------------+
|  (i)  Textum v0.4.0 is available      [How to update]  Turn off checks  [X] |
+-----------------------------------------------------------------------------+
```

- **Widgets:**
  - `InfoBar` (`InfoBarPosition.NONE`, `duration=-1`, `isClosable=True`)
  - `PushButton("How to update")` (outlined/primary)
  - `TransparentPushButton("Turn off checks")` (borderless subtle text button, no menu needed)
  - Built-in `X` close button -> dismisses notice for `v0.4.0`
- **Trade-off:** Zero hidden menus (every action is directly visible in one click), slightly wider text footprint on small windows.

### Option D — Quiet Bottom Footer Pill (Above the `Version` Label)

```text
                   +----------------------------------------------------+
                   | (^) v0.4.0 available  [How to update]  [...]  [X]  |
                   +----------------------------------------------------+
                                    Version 0.3.0 (a1b2c3d)
```

- **Widgets:**
  - Compact centered `CardWidget` placed directly above `self.version_label` at the bottom of `HomeView`
  - Same `PushButton("How to update")`, `TransparentToolButton(FluentIcon.MORE)` + `RoundMenu`, and `TransparentToolButton(FluentIcon.CLOSE)`
- **Trade-off:** Keeps the top of the Home Screen completely untouched, at the cost of being slightly easier to overlook.

## 3. User-Initiated "How to Update" Dialog

Opened **only** when the user clicks **How to update** on the Home Screen notice (or from **Settings**).

- **Widget:** `UpdateInfoDialog(MessageBoxBase)` (matching `StartJobDialog` and `ExportFormatDialog`, using `place_primary_button_right(self)`).
- **Contents:**
  - Title: `Update Available (v0.4.0)`
  - Reassurance note: `You are running v0.3.0. Your jobs, settings, and downloaded models are stored separately and will be preserved.`
  - **OS-specific quick steps** (detected automatically):
    - **Windows (`sys.platform == "win32"`):** Close Textum, download the new `.zip`, replace your extracted `textum.dist` folder in the same location, and run `textum.exe`.
    - **Linux AppImage (`os.environ.get("APPIMAGE")`):** Download the new `.AppImage`, make it executable (`chmod +x`), and replace your existing AppImage file.
    - **Linux portable (`.tar.gz`):** Close Textum, download and extract the new `.tar.gz` in place of your existing `textum.dist` folder, and run `./textum` (re-run `./install-desktop.sh` only if the folder path changed).
    - **Source checkout / macOS dev:** Pull the latest release tag from Git.
  - Link button: `View release notes on GitHub` (`QDesktopServices.openUrl`)
  - Footer buttons: `Close` (left) and `Open Download Page` (right, primary, opens `https://huggingface.co/datasets/textum-org/releases`).

## 4. Dismiss & Disable Behavior

- **Clicking `X` (Dismiss):**
  - Hides the Home Screen notice for the remainder of the current session (until Textum is restarted).
  - Re-checking manually via **Settings > Check now** can show it again immediately in the same session.
- **Clicking "Turn off update checks":**
  - Sets `check_for_updates = False` in `settings.json`, hides the notice, and shows a brief `InfoBar.info` confirming it can be re-enabled in **Settings**.
  - Syncs `SettingsView`'s toggle if the user opens Settings in the same session.
- **Settings View (`app/views/settings_view.py`):**
  - New card in the main settings section (above the Advanced divider):
    - Title: `Check for updates`
    - Description: `Automatically check GitHub Releases on startup and show a quiet notice on the Home screen when a newer version is available.`
    - Controls: `PushButton("Check now")` (manual on-demand check with immediate `InfoBar` feedback or opening `UpdateInfoDialog`) + `SwitchButton` bound to `settings.check_for_updates` (default `True`).
    - Re-enabling the toggle clears `dismissed_update_version` and triggers a fresh check if desired.

## 5. Architecture & Implementation Breakdown

### 5.1 Settings Persistence (`app/models/settings.py`)

Add three properties with safe defaults (no breaking migration needed):

- `check_for_updates: bool` — default `True`
- `last_update_check_ts: float` — default `0.0` (Unix epoch seconds for startup cooldown)
- `cached_latest_release: dict | None` — default `None` (allows restarts within the 1-hour cooldown to re-show a known update without extra GitHub API requests)

### 5.2 Update Checker Service (`app/utils/update_checker.py`)

- Pure stdlib module (`urllib.request`, `json`, `re`, `dataclasses`, `time`):
  - `ReleaseInfo(version: str, tag_name: str, html_url: str, published_at: str)`
  - `parse_semver(version: str) -> tuple[int, ...] | None` — strips leading `v`, parses numeric dot components (`0.10.0 > 0.9.0`).
  - `is_newer_version(current: str, candidate: str) -> bool`
  - `fetch_latest_release(timeout: float = 5.0) -> ReleaseInfo | None`
    - Calls `GET https://api.github.com/repos/textum-ocr/app/releases/latest`
    - Headers: `Accept: application/vnd.github+json`, `User-Agent: Textum/<current_version>`
    - GitHub's `/releases/latest` endpoint automatically excludes drafts and prereleases, so CI draft releases never leak to users before publication.
    - Returns `None` (never raises to UI) on timeout, DNS/offline error, HTTP 403/404/5xx, or malformed JSON, logging cleanly at `DEBUG` / `INFO`.
- Startup cooldown:
  - Automatic startup checks skip the network request if `time.time() - settings.last_update_check_ts < 3600` (1 hour) and reuse `cached_latest_release` if it is still newer than `current_version`, avoiding GitHub unauthenticated rate limits (60 req/hr per IP) while still respecting session-only dismiss across restarts.
  - Manual **Check now** in Settings ignores the cooldown and always performs a live check.
  - On manual failure, log the detailed network/HTTP cause at `WARNING` while showing a neutral `InfoBar.info("Could not reach GitHub right now.")` in the UI.
  - Optional env var kill-switch `TEXTUM_DISABLE_UPDATE_CHECK=1` for tests, CI, and air-gapped deployments.

### 5.3 Background Qt Worker (`app/controller/update_controller.py` or inside `update_checker.py`)

- Thin `QObject` / `QThread` worker emitting:
  - `update_available(ReleaseInfo)`
  - `up_to_date(str)` (used by manual "Check now" in Settings)
  - `check_unavailable()` (ignored completely on automatic startup checks, shows a neutral `InfoBar.info` — never `InfoBar.error` or a popup — only if the user explicitly clicked "Check now" in Settings)
- Triggered from `MainWindow` via `QTimer.singleShot(1500, ...)` after the window is shown so startup time is completely unaffected.
- Clean thread shutdown on `MainWindow.closeEvent` so quitting early never triggers a destroyed-thread crash.

### 5.4 UI Wiring

- `app/views/home_view.py`:
  - Add the chosen update notice container (hidden by default) and `show_update_notice(release: ReleaseInfo)` / `hide_update_notice()` methods.
  - Add `UpdateInfoDialog(MessageBoxBase)` (can live in `app/views/update_dialog.py` to keep `home_view.py` focused).
- `app/views/settings_view.py`:
  - Add the `check_for_updates` card with `SwitchButton` and `Check now` button.
  - Reload toggle state in `showEvent` so disabling from the Home Screen notice is reflected immediately when switching to Settings.
- `textum.py`:
  - Wire `UpdateController` between `MainWindow`, `HomeView`, and `SettingsView`.

## 6. Companion CI Version Guard (Preventing Accidental Overwrites)

To prevent overwriting existing releases on Hugging Face (or wasting a 4-hour build on a stale version):

1. **Preflight check in `.github/workflows/build.yml` (`test` job):**
   - Run only when `inputs.publish_to_hf == true` (test builds with `publish_to_hf == false` stay free to run without bumping `app/__version__.py`).
   - Query `textum-org/releases` file inventory via `release_snapshot(HfApi(token=False), "textum-org/releases")` (public dataset, no token needed in preflight).
   - Check **per target platform**:
     - If `windows` is targeted and `windows/textum-dist-windows-<VERSION>.zip` already exists -> **fail fast with a clear error** telling the maintainer to bump `app/__version__.py`.
     - If `linux` is targeted and `linux/textum-dist-linux-<VERSION>.AppImage` or `.tar.gz` already exists -> **fail fast**.
     - Note: Building `linux` for `v0.4.0` after `windows` `v0.4.0` is already published remains **allowed** because the check is per `(platform, version)`.
   - Also check whether `<VERSION>` is strictly **older** than the highest version currently published for that platform (e.g. building `0.3.0` when `0.4.0` already exists) -> **fail fast** (backports are not supported).
   - Optionally check if GitHub Release tag `v<VERSION>` already exists as a **published** (non-draft) release -> **fail fast** before compiling.
2. **Defense-in-depth in `upload_hf_release.py`:**
   - Re-verify right before `api.create_commit(...)` that `remote_archive` is not already in `files` (closes any 4-hour race window if two workflow runs overlapped).

## 7. Verification Plan

- Unit tests (`tests/test_update_checker.py`):
  - Semver parsing and ordering (`0.10.0 > 0.9.0`, `v0.4.0` tag prefix, invalid strings).
  - GitHub API response parsing, offline/timeout/HTTP-error silent fallback, 12-hour cooldown behavior, and `TEXTUM_DISABLE_UPDATE_CHECK=1`.
  - Dismissing version `0.4.0` suppresses `0.4.0` on next check but displays `0.5.0`.
- Qt offscreen UI tests (`tests/test_ui_dialogs.py` or `tests/test_update_checker.py`):
  - `HomeView` displays notice without opening any modal dialog.
  - Clicking `X` hides the notice and persists `dismissed_update_version`.
  - Clicking "Turn off update checks" hides the notice, sets `check_for_updates = False`, and syncs `SettingsView`.
  - `UpdateInfoDialog` renders platform-appropriate replacement steps (Windows, Linux AppImage, Linux `.tar.gz`).
- CI contract tests (`tests/test_model_delivery.py`):
  - Preflight guard rejects duplicate `(platform, version)` and older versions when publishing, allows second platform of the same version, and allows test builds when `publish_to_hf == false`.
