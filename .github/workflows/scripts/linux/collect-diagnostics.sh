#!/usr/bin/env bash
# Collect post-build disk, swap, and ccache diagnostics for Linux CI
# Sets GITHUB_OUTPUT save-cache=true|false to skip redundant cache uploads
set -euo pipefail

echo "=== Disk space (post-build) ==="
df -h / /mnt 2>/dev/null || df -h /

echo "=== Memory and swap (post-build) ==="
free -h

echo "=== Nuitka ccache stats ==="
SAVE_CACHE="true"
CCACHE_SUMMARY=""
RESTORED_KEY="${CACHE_MATCHED_KEY:-}"

if command -v ccache >/dev/null 2>&1; then
  CCACHE_SUMMARY="$(ccache -s 2>&1 || true)"
  echo "$CCACHE_SUMMARY"

  if [[ -n "$RESTORED_KEY" ]]; then
    MISSES="$(printf '%s\n' "$CCACHE_SUMMARY" | sed -nE 's/^[[:space:]]*Misses:[[:space:]]+([0-9]+).*/\1/p' | head -n 1)"
    if [[ -n "$MISSES" && "$MISSES" -eq 0 ]]; then
      SAVE_CACHE="false"
      echo "ccache had 0 misses on a restored cache, skipping redundant cache save"
    fi
  fi
else
  echo "ccache not found in PATH"
fi

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  echo "save-cache=$SAVE_CACHE" >> "$GITHUB_OUTPUT"
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo ""
    echo "### Runner Diagnostics"
    echo ""
    echo "- Cache save: \`$SAVE_CACHE\`"
    if [[ -n "$CCACHE_SUMMARY" ]]; then
      echo ""
      echo "<details><summary>Nuitka ccache stats</summary>"
      echo ""
      echo '```text'
      echo "$CCACHE_SUMMARY"
      echo '```'
      echo "</details>"
    fi
  } >> "$GITHUB_STEP_SUMMARY"
fi
