#!/usr/bin/env bash
# Register Textum in the current user's Linux application menu, icon theme, and ~/.local/bin
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -x "$APP_DIR/textum" ]]; then
  APP_BIN="$APP_DIR/textum"
elif [[ -x "$APP_DIR/textum.bin" ]]; then
  APP_BIN="$APP_DIR/textum.bin"
else
  echo "error: Textum executable not found in $APP_DIR" >&2
  exit 1
fi

ICON_SRC="$APP_DIR/resources/branding/textum-T-icon.png"
if [[ ! -f "$ICON_SRC" ]]; then
  echo "error: application icon not found at $ICON_SRC" >&2
  exit 1
fi

TEMPLATE="$APP_DIR/textum.desktop.in"
if [[ ! -f "$TEMPLATE" ]]; then
  echo "error: desktop entry template not found at $TEMPLATE" >&2
  exit 1
fi

XDG_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$XDG_DATA_DIR/applications"
ICONS_DIR="$XDG_DATA_DIR/icons/hicolor/256x256/apps"
BIN_DIR="$HOME/.local/bin"

mkdir -p "$APPS_DIR" "$ICONS_DIR" "$BIN_DIR"

# Install icon into user hicolor theme
cp -f "$ICON_SRC" "$ICONS_DIR/textum.png"

# Escape special characters for Freedesktop Exec= double-quoted argument
escape_desktop_exec() {
  local value="$1"
  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//\$/\\\$}"
  value="${value//\`/\\\`}"
  printf '"%s"' "$value"
}

EXEC_QUOTED="$(escape_desktop_exec "$APP_BIN")"
DESKTOP_DST="$APPS_DIR/textum.desktop"

# Render desktop entry from template without sed delimiter pitfalls
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line//@EXEC_PATH@/$EXEC_QUOTED}"
  line="${line//@APP_DIR@/$APP_DIR}"
  printf '%s\n' "$line"
done < "$TEMPLATE" > "$DESKTOP_DST"
chmod 0644 "$DESKTOP_DST"

# Create convenient CLI launcher symlink in ~/.local/bin
ln -sfn "$APP_BIN" "$BIN_DIR/textum"

# Refresh desktop and icon caches when available
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f "$XDG_DATA_DIR/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "Installed Textum desktop entry:"
echo "  Menu entry: $DESKTOP_DST"
echo "  Icon:       $ICONS_DIR/textum.png"
echo "  Launcher:   $BIN_DIR/textum -> $APP_BIN"
echo "Note: if you move $APP_DIR later, re-run ./install-desktop.sh from the new location."
