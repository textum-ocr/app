#!/usr/bin/env bash
# Remove Textum's user-level Linux desktop entry, icon, and ~/.local/bin launcher
set -euo pipefail

XDG_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$XDG_DATA_DIR/applications"
ICON_DST="$XDG_DATA_DIR/icons/hicolor/256x256/apps/textum.png"
DESKTOP_DST="$APPS_DIR/textum.desktop"
BIN_LINK="$HOME/.local/bin/textum"

rm -f "$DESKTOP_DST" "$ICON_DST"
if [[ -L "$BIN_LINK" ]]; then
  rm -f "$BIN_LINK"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f "$XDG_DATA_DIR/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "Removed Textum desktop entry, icon, and launcher symlink."
