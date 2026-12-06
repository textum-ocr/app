#!/usr/bin/env bash
# CI Linux standalone Nuitka build entrypoint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
# shellcheck source=packaging/linux/common.sh
source "$REPO_ROOT/packaging/linux/common.sh"

# Reset ccache stats before compilation so diagnostics measure only this run
if command -v ccache >/dev/null 2>&1; then
  ccache -z >/dev/null 2>&1 || true
  echo "Reset ccache statistics for this build run"
fi

ci_args=(
  --show-progress
  --clean-build-dir
  --clean-venv-after-build
  --versioned-archive
  --appimage
)

if [[ -n "${INPUT_JOBS:-}" ]]; then
  ci_args+=(--jobs "$INPUT_JOBS")
fi
if [[ "${INPUT_LOW_MEMORY:-false}" == "true" ]]; then
  ci_args+=(--low-memory)
fi
if [[ "${INPUT_NO_LTO:-false}" == "true" ]]; then
  ci_args+=(--no-lto)
fi

run_linux_nuitka_build "${ci_args[@]}" "$@"
