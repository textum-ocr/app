#!/usr/bin/env bash
# CI Linux standalone Nuitka build entrypoint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
# shellcheck source=packaging/linux/common.sh
source "$REPO_ROOT/packaging/linux/common.sh"

ci_args=(
  --show-progress
  --clean-build-dir
)

if [[ -n "${INPUT_VERSION:-}" ]]; then
  ci_args+=(--version "$INPUT_VERSION")
fi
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
