#!/usr/bin/env bash
# Local Linux standalone Nuitka build entrypoint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=packaging/linux/common.sh
source "$SCRIPT_DIR/packaging/linux/common.sh"

run_linux_nuitka_build "$@"
