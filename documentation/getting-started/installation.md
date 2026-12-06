# Installation

## 😀 For Users

### Downloading Textum

Pre-built **Windows** and **Linux** distribution archives are hosted on Hugging Face:

- [Hugging Face Releases (textum-org/releases)](https://huggingface.co/datasets/textum-org/releases)
- Release notes and version tags are also published on [GitHub Releases](https://github.com/textum-ocr/app/releases)

Download the package for your operating system:

- **Windows:** `.zip` archive
- **Linux:** `.AppImage` (recommended) or `.tar.gz` portable archive

Model weights are **not** bundled in the download to keep files smaller. After starting Textum for the first time, open the [Model Hub](../user-guide/model-hub.md) tab to download the models you need. Once downloaded, Textum runs fully offline and sends no document data to external services.

### Windows

Extract the `.zip` archive and run `textum.exe`.

Note that `textum.exe` must stay inside the extracted folder, otherwise it cannot find its application files (`resources/`).

#### Creating a desktop shortcut (Windows)

Creating a desktop shortcut is possible though:

- In the extracted folder, right-click on `textum.exe`
- Select `Send to > Desktop (create shortcut)`
- This will create a desktop shortcut, allowing you to start the application from the desktop
- Notably, starting Textum from the Windows start menu is **not supported**

### Linux (AppImage — Recommended)

The AppImage bundles Textum into a single self-contained executable that you can store anywhere and move freely.

1. Download `textum-dist-linux-<version>.AppImage`
2. Make it executable and launch it:
   ```bash
   chmod +x textum-dist-linux-*.AppImage
   ./textum-dist-linux-*.AppImage
   ```
   (Alternatively, enable **Allow executing file as program** in your file manager's Properties dialog and double-click it.)

#### Ubuntu 22.04 / 24.04 FUSE note

AppImages mount their internal filesystem via FUSE 2 (`libfuse.so.2`), which Ubuntu 22.04 and newer no longer include by default. If launching fails with `dlopen(): error loading libfuse.so.2`, install it once:

- Ubuntu 24.04+: `sudo apt install libfuse2t64`
- Ubuntu 22.04: `sudo apt install libfuse2`

Or launch without FUSE at all by setting `APPIMAGE_EXTRACT_AND_RUN=1 ./textum-dist-linux-*.AppImage`.

#### Application menu & Wayland dock icon (optional)

On X11, running the AppImage shows the Textum icon in your panel automatically. On Wayland (GNOME, KDE, and similar), compositors match running windows to an installed `.desktop` file to display the taskbar/dock icon.

- **Automatic option:** Use an AppImage manager such as [Gear Lever](https://mijorus.it/projects/gearlever/) to add the AppImage to your application menu with one click.
- **Manual option:** Extract the icon once and create `~/.local/share/applications/textum.desktop`:
  ```bash
  ./textum-dist-linux-*.AppImage --appimage-extract textum.png
  mkdir -p ~/.local/share/icons/hicolor/256x256/apps ~/.local/share/applications
  mv squashfs-root/textum.png ~/.local/share/icons/hicolor/256x256/apps/textum.png
  rm -rf squashfs-root
  ```
  Then write `~/.local/share/applications/textum.desktop` (replacing the path in `Exec=` with your AppImage location):
  ```ini
  [Desktop Entry]
  Type=Application
  Name=Textum
  Comment=Desktop OCR and HTR for historical and printed documents
  Exec="/path/to/textum-dist-linux.AppImage"
  Icon=textum
  Terminal=false
  Categories=Office;Graphics;Utility;
  StartupWMClass=textum
  ```

### Linux (Portable `.tar.gz` Archive)

If you prefer an unpacked directory or run a distribution without FUSE, download the `.tar.gz` archive instead.

1. Extract the archive and move `textum.dist` to its permanent location (for example `~/Applications/textum.dist`)
2. Run `./textum` from inside `textum.dist`. Keep the `textum` binary inside `textum.dist`, otherwise it cannot find its application files (`resources/`).

#### Adding Textum to your application menu (`.tar.gz`)

The `.tar.gz` archive includes helper scripts for native desktop integration (no root privileges required):

1. Open a terminal inside your permanent `textum.dist` folder and run:
   ```bash
   cd ~/Applications/textum.dist
   ./install-desktop.sh
   ```
2. Textum will now appear in your application launcher with its icon, show the proper dock/taskbar icon on Wayland and X11, and be launchable via `textum` from a terminal (`~/.local/bin/textum`).

If you move `textum.dist` to a different directory later, re-run `./install-desktop.sh` from the new location. To remove the menu entry, icon, and launcher symlink, run `./uninstall-desktop.sh`.

### Updating Textum

All of your jobs, settings, logs, and downloaded Model Hub weights are stored in your user data directory (`%LOCALAPPDATA%\textum-data` on Windows, `~/.local/share/textum-data` on Linux) — separate from the application folder. Replacing Textum with a newer release keeps all of your data intact:

- **Windows (`.zip`):** Close Textum, delete the old extracted application folder (the one containing `textum.exe`, not `textum-data`), extract the new `.zip` into the same location (so existing desktop shortcuts keep working), and open `textum.exe`.
- **Linux (`.AppImage`):** Download the new `.AppImage`, make it executable, close Textum, and replace your old AppImage file.
- **Linux (`.tar.gz`):** Close Textum, delete your old `textum.dist` folder, and extract the new archive into the same location (re-run `./install-desktop.sh` only if you changed the folder path).

By default, Textum checks GitHub Releases quietly on startup and shows a small inline notice on the Home screen when a newer version is available. If your PC is offline, nothing is shown. You can turn update checks off from the notice's `⋯` menu or in **Settings > Check for updates**.

## ▶️ Next Steps

- Continue to [Quick Start](quick-start.md) to run your first recognition job
- Or have a look at the [User Guide](../user-guide/overview.md) to learn about all the features

## System Requirements

- CUDA-capable GPU (recommended, but not required)
- 8GB RAM should work, but 16GB is better
- ~10–20GB disk space depending on which models you download
- Windows 10/11 or Linux (macOS is not officially distributed)

## 🛠️ For Developers

For local development setup and CI builds, see [Development & Building](../development/building.md).
