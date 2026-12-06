#!/usr/bin/env bash
# Prepare an Ubuntu GitHub Actions runner for Linux standalone Nuitka builds
set -euo pipefail

echo "=== Freeing disk space on root volume ==="
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL || true

ccache_dir="${HOME}/.cache/nuitka-ccache"
mkdir -p "$ccache_dir"
if [[ -n "${GITHUB_ENV:-}" ]]; then
  echo "CCACHE_DIR=$ccache_dir" >> "$GITHUB_ENV"
fi
echo "Configured CCACHE_DIR: $ccache_dir"

if [[ -d /mnt ]]; then
  sudo mkdir -p /mnt/tmp
  sudo chmod 1777 /mnt/tmp
  if [[ -n "${GITHUB_ENV:-}" ]]; then
    echo "TMPDIR=/mnt/tmp" >> "$GITHUB_ENV"
  fi
  echo "Configured TMPDIR on /mnt/tmp"

  # Add an 8 GB swapfile on /mnt ephemeral SSD as OOM safety headroom
  if [[ ! -f /mnt/swapfile ]]; then
    if sudo fallocate -l 8G /mnt/swapfile && sudo chmod 600 /mnt/swapfile && sudo mkswap /mnt/swapfile >/dev/null && sudo swapon /mnt/swapfile; then
      echo "Enabled 8 GB swapfile on /mnt/swapfile"
    else
      echo "warning: could not enable /mnt/swapfile, continuing with default swap"
      sudo rm -f /mnt/swapfile || true
    fi
  fi
fi

echo "=== Installing Nuitka Linux build dependencies ==="
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends \
  patchelf \
  ccache \
  pigz \
  file \
  desktop-file-utils \
  libgl1 \
  libegl1 \
  libxkbcommon0 \
  libdbus-1-3

echo "=== Installing AppImage appimagetool ==="
APPIMAGETOOL_VERSION="1.9.1"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/${APPIMAGETOOL_VERSION}/appimagetool-x86_64.AppImage"
appimagetool_tmp="$(mktemp)"
curl -fsSL "$APPIMAGETOOL_URL" -o "$appimagetool_tmp"
echo "${APPIMAGETOOL_SHA256}  ${appimagetool_tmp}" | sha256sum -c -
sudo install -m 0755 "$appimagetool_tmp" /usr/local/bin/appimagetool
rm -f "$appimagetool_tmp"
APPIMAGE_EXTRACT_AND_RUN=1 /usr/local/bin/appimagetool --version

echo "=== Disk and memory status ==="
df -h / /mnt 2>/dev/null || df -h /
free -h
