#!/usr/bin/env bash
# Shared Linux Nuitka build helpers sourced by local and CI entrypoints

textum_repo_root() {
  local helper_dir
  helper_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  cd "$helper_dir/../.." && pwd
}

read_config_lines() {
  local file_path="$1"
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    line="${line%%#*}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    if [[ -n "$line" ]]; then
      printf '%s\n' "$line"
    fi
  done < "$file_path"
}

read_default_version() {
  local root_dir="$1"
  if command -v git >/dev/null 2>&1; then
    local exact_tag
    exact_tag="$(git -C "$root_dir" describe --tags --exact-match HEAD 2>/dev/null || true)"
    if [[ "$exact_tag" =~ ^v?([0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?)$ ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
      return 0
    fi
  fi

  local version_file="$root_dir/app/__version__.py"
  if [[ ! -f "$version_file" ]]; then
    echo "error: version module not found: $version_file" >&2
    return 1
  fi
  local version
  version="$(sed -nE 's/^[[:space:]]*__version__[[:space:]]*=[[:space:]]*["'\'']([^"'\'']+)["'\''].*/\1/p' "$version_file" | head -n 1)"
  if [[ -z "$version" ]]; then
    echo "error: __version__ not found in $version_file" >&2
    return 1
  fi
  printf '%s\n' "$version"
}

read_git_commit_short() {
  local root_dir="$1"
  if command -v git >/dev/null 2>&1; then
    git -C "$root_dir" rev-parse --short HEAD 2>/dev/null || true
  fi
}

resolve_linux_python() {
  local root_dir="$1"
  local venv_python=""
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    venv_python="$PYTHON_BIN"
  elif [[ -x "$root_dir/.venv-linux/bin/python" ]]; then
    venv_python="$root_dir/.venv-linux/bin/python"
  elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    venv_python="$VIRTUAL_ENV/bin/python"
  else
    echo "error: expected Python interpreter at $root_dir/.venv-linux/bin/python (or set PYTHON_BIN or activate a virtualenv)" >&2
    return 1
  fi

  if [[ ! -x "$venv_python" ]]; then
    echo "error: Python interpreter is not executable: $venv_python" >&2
    return 1
  fi

  printf '%s\n' "$venv_python"
}

check_linux_patchelf() {
  # Nuitka 4.x flags patchelf 0.10 and 0.11 because they can break Qt plugins
  if command -v patchelf >/dev/null 2>&1; then
    local patchelf_output patchelf_version
    patchelf_output="$(patchelf --version 2>&1)"
    patchelf_version="${patchelf_output%%$'\n'*}"
    echo "using patchelf: $patchelf_version"
    if [[ "$patchelf_version" =~ (^|[^0-9])0\.(10|11)([^0-9]|$) ]]; then
      echo "error: unsupported patchelf version ($patchelf_version). Nuitka 4.x requires patchelf != 0.10/0.11 (upgrade to >= 0.12)" >&2
      return 1
    fi
  else
    echo "note: patchelf not found in PATH. Nuitka may require or download a compatible version"
  fi
}

find_torch_shm_manager() {
  local venv_python="$1"
  echo "checking for torch_shm_manager..." >&2
  local shm_path
  shm_path="$("$venv_python" -c 'import pathlib, torch; p = pathlib.Path(torch.__file__).resolve().parent / "bin" / "torch_shm_manager"; print(p if p.is_file() else "")')"
  if [[ -z "$shm_path" || ! -f "$shm_path" ]]; then
    echo "error: torch_shm_manager not found for $venv_python" >&2
    return 1
  fi
  if [[ ! -x "$shm_path" ]]; then
    echo "error: torch_shm_manager is not executable: $shm_path" >&2
    return 1
  fi
  printf '%s\n' "$shm_path"
}

deduplicate_linux_nvidia_libs() {
  # Workaround for Nuitka bundling Linux CUDA shared libraries twice: once at the
  # root of textum.dist/ (via ELF dependency scanning of torch/lib/*.so) and again
  # under textum.dist/nvidia/*/lib/ (via Nuitka's built-in nvidia package config).
  # Revisit if this has been fixed upstream in Nuitka.
  local stage_dist="$1"
  if [[ ! -d "$stage_dist/nvidia" ]]; then
    return 0
  fi

  echo "deduplicating Linux NVIDIA shared libraries (revisit if this has been fixed upstream)"
  local dedup_count=0
  local saved_bytes=0
  local lib_path lib_name root_copy lib_size root_size size_diff

  while IFS= read -r -d '' lib_path; do
    if [[ -L "$lib_path" || ! -f "$lib_path" ]]; then
      continue
    fi
    lib_name="$(basename "$lib_path")"
    root_copy="$stage_dist/$lib_name"
    if [[ -L "$root_copy" || ! -f "$root_copy" ]]; then
      continue
    fi

    lib_size="$(wc -c < "$lib_path")"
    root_size="$(wc -c < "$root_copy")"
    if [[ "$lib_size" -ge "$root_size" ]]; then
      size_diff=$((lib_size - root_size))
    else
      size_diff=$((root_size - lib_size))
    fi

    # Allow up to 1 MiB difference for patchelf RPATH header adjustments
    if [[ "$size_diff" -gt 1048576 ]]; then
      echo "skipping $lib_name (size mismatch: nvidia=$lib_size root=$root_size)"
      continue
    fi

    ln -sfn "../../../$lib_name" "$lib_path"
    dedup_count=$((dedup_count + 1))
    saved_bytes=$((saved_bytes + lib_size))
  done < <(find "$stage_dist/nvidia" -mindepth 3 -maxdepth 3 -path "$stage_dist/nvidia/*/lib/*.so*" -type f -print0)

  if [[ "$dedup_count" -gt 0 ]]; then
    local saved_mib=$((saved_bytes / 1048576))
    echo "deduplicated $dedup_count NVIDIA shared library file(s), saved ~${saved_mib} MiB uncompressed (revisit if this has been fixed upstream)"
  else
    echo "no duplicate NVIDIA shared libraries found (workaround can likely be removed if fixed upstream)"
  fi
}

build_linux_appimage() {
  local stage_dist="$1"
  local stage_dir="$2"
  local output_appimage="$3"

  local appimagetool_bin=""
  if [[ -n "${APPIMAGETOOL_BIN:-}" ]]; then
    appimagetool_bin="$APPIMAGETOOL_BIN"
  elif command -v appimagetool >/dev/null 2>&1; then
    appimagetool_bin="$(command -v appimagetool)"
  else
    echo "error: appimagetool not found in PATH (set APPIMAGETOOL_BIN or install appimagetool)" >&2
    return 1
  fi

  if [[ ! -f "$stage_dist/textum.desktop.in" ]]; then
    echo "error: desktop entry template missing in staged dist: $stage_dist/textum.desktop.in" >&2
    return 1
  fi
  if [[ ! -f "$stage_dist/resources/branding/textum-T-icon.png" ]]; then
    echo "error: app icon missing in staged dist: $stage_dist/resources/branding/textum-T-icon.png" >&2
    return 1
  fi

  local appdir="$stage_dir/Textum.AppDir"
  rm -rf "$appdir"
  mkdir -p "$appdir/usr/lib"

  # Move staged dist into AppDir (zero extra disk copy) and restore it after packing
  mv "$stage_dist" "$appdir/usr/lib/textum"
  restore_stage_dist() {
    if [[ -d "$appdir/usr/lib/textum" && ! -d "$stage_dist" ]]; then
      mv "$appdir/usr/lib/textum" "$stage_dist"
    fi
  }

  local app_bin_rel="usr/lib/textum/textum"
  if [[ ! -x "$appdir/$app_bin_rel" && -x "$appdir/usr/lib/textum/textum.bin" ]]; then
    app_bin_rel="usr/lib/textum/textum.bin"
  fi

  cat > "$appdir/AppRun" <<EOF
#!/bin/sh
set -eu
HERE="\$(dirname "\$(readlink -f "\$0")")"
exec "\$HERE/$app_bin_rel" "\$@"
EOF
  chmod 0755 "$appdir/AppRun"

  # Render AppDir desktop file without Path= (AppImage runs from a dynamic mount dir)
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" == Path=* ]]; then
      continue
    fi
    line="${line//@EXEC_PATH@/textum}"
    printf '%s\n' "$line"
  done < "$appdir/usr/lib/textum/textum.desktop.in" > "$appdir/textum.desktop"
  chmod 0644 "$appdir/textum.desktop"

  cp -f "$appdir/usr/lib/textum/resources/branding/textum-T-icon.png" "$appdir/textum.png"
  ln -sfn "textum.png" "$appdir/.DirIcon"

  local appimage_arch="${APPIMAGE_ARCH:-x86_64}"
  echo "building Linux AppImage ($appimage_arch): $output_appimage"
  local rc=0
  ARCH="$appimage_arch" APPIMAGE_EXTRACT_AND_RUN=1 "$appimagetool_bin" --no-appstream "$appdir" "$output_appimage" || rc=$?
  restore_stage_dist
  rm -rf "$appdir"

  if [[ "$rc" -ne 0 ]]; then
    echo "error: appimagetool failed with exit code $rc" >&2
    return "$rc"
  fi
  if [[ ! -f "$output_appimage" ]]; then
    echo "error: expected AppImage output not found at: $output_appimage" >&2
    return 1
  fi
  chmod 0755 "$output_appimage"
  echo "AppImage created successfully: $output_appimage"
}

run_linux_nuitka_build() {
  local root_dir
  root_dir="$(textum_repo_root)"
  cd "$root_dir"

  local jobs=""
  local version=""
  local low_memory=0
  local no_lto=0
  local show_progress=0
  local clean_build_dir=0
  local clean_venv_after_build=0
  local versioned_archive=0
  local build_appimage=0

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --jobs)
        jobs="$2"
        shift 2
        ;;
      --jobs=*)
        jobs="${1#*=}"
        shift
        ;;
      --version)
        version="$2"
        shift 2
        ;;
      --version=*)
        version="${1#*=}"
        shift
        ;;
      --low-memory)
        low_memory=1
        shift
        ;;
      --no-lto)
        no_lto=1
        shift
        ;;
      --show-progress)
        show_progress=1
        shift
        ;;
      --clean-build-dir)
        clean_build_dir=1
        shift
        ;;
      --clean-venv-after-build)
        clean_venv_after_build=1
        shift
        ;;
      --versioned-archive)
        versioned_archive=1
        shift
        ;;
      --appimage)
        build_appimage=1
        shift
        ;;
      *)
        echo "error: unknown option: $1" >&2
        return 1
        ;;
    esac
  done

  if [[ -z "$jobs" ]]; then
    jobs="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
  fi
  if [[ -z "$version" ]]; then
    version="$(read_default_version "$root_dir")"
  fi

  echo "using $jobs core(s)"
  echo "target version: $version"

  local venv_python
  venv_python="$(resolve_linux_python "$root_dir")"
  echo "using Python: $venv_python ($("$venv_python" --version))"

  local nuitka_version_output nuitka_version
  nuitka_version_output="$("$venv_python" -m nuitka --version)"
  nuitka_version="${nuitka_version_output%%$'\n'*}"
  echo "using Nuitka: $nuitka_version"

  check_linux_patchelf

  local torch_shm_manager
  torch_shm_manager="$(find_torch_shm_manager "$venv_python")"
  echo "Found torch_shm_manager at: $torch_shm_manager"

  local common_args_file="$root_dir/packaging/nuitka-common-args.txt"
  local exclusions_file="$root_dir/packaging/nuitka-exclusions.txt"
  local resources_file="$root_dir/packaging/required-resources.txt"

  for cfg_file in "$common_args_file" "$exclusions_file" "$resources_file"; do
    if [[ ! -f "$cfg_file" ]]; then
      echo "error: required packaging config missing: $cfg_file" >&2
      return 1
    fi
  done

  local required_resources=()
  local rel_path
  while IFS= read -r rel_path; do
    required_resources+=("$rel_path")
    if [[ ! -f "$root_dir/$rel_path" ]]; then
      echo "error: required resource missing before build: $rel_path" >&2
      return 1
    fi
  done < <(read_config_lines "$resources_file")

  local dist_dir="$root_dir/dist"
  mkdir -p "$dist_dir"
  STAGE_DIR="$(mktemp -d "$dist_dir/.build-linux.XXXXXX")"
  cleanup_linux_stage() {
    if [[ -n "${STAGE_DIR:-}" && -d "$STAGE_DIR" ]]; then
      rm -rf "$STAGE_DIR"
    fi
  }
  trap cleanup_linux_stage EXIT

  local git_commit
  git_commit="$(read_git_commit_short "$root_dir")"
  local build_info_file="$STAGE_DIR/build_info.json"
  printf '{"version": "%s", "git_commit": "%s"}\n' "$version" "$git_commit" > "$build_info_file"
  echo "stamped build metadata: version=$version git_commit=${git_commit:-none}"

  local nuitka_args=(
    "textum.py"
    "--jobs=$jobs"
    "--output-filename=textum"
    "--linux-icon=resources/branding/textum-T-icon.png"
    "--file-version=$version"
    "--product-version=$version"
    "--output-dir=$STAGE_DIR"
    "--report=nuitka-report.xml"
    "--verbose-output=nuitka-verbose.txt"
    "--include-data-files=${torch_shm_manager}=torch/bin/torch_shm_manager"
    "--include-data-files=${build_info_file}=./resources/build_info.json"
  )

  local common_arg
  while IFS= read -r common_arg; do
    nuitka_args+=("$common_arg")
  done < <(read_config_lines "$common_args_file")

  if [[ "$low_memory" -eq 1 ]]; then
    echo "enabling Nuitka --low-memory mode"
    nuitka_args+=("--low-memory")
  fi
  if [[ "$no_lto" -eq 1 ]]; then
    echo "disabling Nuitka LTO (--lto=no)"
    nuitka_args+=("--lto=no")
  fi
  if [[ "$show_progress" -eq 1 ]]; then
    echo "enabling Nuitka progress logging (--show-progress)"
    nuitka_args+=("--show-progress")
  fi

  local exclusion_count=0
  local module_name
  while IFS= read -r module_name; do
    nuitka_args+=("--nofollow-import-to=$module_name")
    exclusion_count=$((exclusion_count + 1))
  done < <(read_config_lines "$exclusions_file")
  echo "loaded $exclusion_count module exclusions from packaging/nuitka-exclusions.txt"

  time "$venv_python" -m nuitka "${nuitka_args[@]}"

  if [[ "$clean_build_dir" -eq 1 && -d "$STAGE_DIR/textum.build" ]]; then
    echo "removing intermediate Nuitka build directory: $STAGE_DIR/textum.build"
    rm -rf "$STAGE_DIR/textum.build"
  fi
  if [[ "$clean_venv_after_build" -eq 1 && -d "$root_dir/.venv-linux" ]]; then
    echo "removing build venv before archiving: $root_dir/.venv-linux"
    rm -rf "$root_dir/.venv-linux"
  fi

  # verify staged output before creating archive
  local stage_dist="$STAGE_DIR/textum.dist"
  if [[ ! -d "$stage_dist" ]]; then
    echo "error: expected staged dist folder not found at: $stage_dist" >&2
    return 1
  fi

  local built_bin=""
  if [[ -x "$stage_dist/textum.bin" ]]; then
    built_bin="$stage_dist/textum.bin"
  elif [[ -x "$stage_dist/textum" ]]; then
    built_bin="$stage_dist/textum"
  else
    echo "error: compiled Textum executable not found or not executable in $stage_dist" >&2
    return 1
  fi
  echo "verified executable: $built_bin"

  local stage_shm_manager="$stage_dist/torch/bin/torch_shm_manager"
  if [[ ! -f "$stage_shm_manager" ]]; then
    echo "error: torch_shm_manager missing from staged dist: $stage_shm_manager" >&2
    return 1
  fi
  if [[ ! -x "$stage_shm_manager" ]]; then
    echo "warning: torch_shm_manager lost executable bit during packaging, restoring +x" >&2
    chmod +x "$stage_shm_manager"
  fi
  if [[ ! -x "$stage_shm_manager" ]]; then
    echo "error: torch_shm_manager is not executable in staged dist: $stage_shm_manager" >&2
    return 1
  fi

  for rel_path in "${required_resources[@]}"; do
    if [[ ! -f "$stage_dist/$rel_path" ]]; then
      echo "error: required resource missing from staged dist: $stage_dist/$rel_path" >&2
      return 1
    fi
  done
  if [[ ! -f "$stage_dist/resources/build_info.json" ]]; then
    echo "error: build metadata missing from staged dist: $stage_dist/resources/build_info.json" >&2
    return 1
  fi

  deduplicate_linux_nvidia_libs "$stage_dist"

  # Stage Linux desktop integration files (desktop entry template + user install/uninstall helpers)
  local linux_pkg_dir="$root_dir/packaging/linux"
  for desktop_asset in "textum.desktop.in" "install-desktop.sh" "uninstall-desktop.sh"; do
    if [[ ! -f "$linux_pkg_dir/$desktop_asset" ]]; then
      echo "error: required Linux desktop integration file missing: $linux_pkg_dir/$desktop_asset" >&2
      return 1
    fi
    cp -f "$linux_pkg_dir/$desktop_asset" "$stage_dist/$desktop_asset"
  done
  chmod 0644 "$stage_dist/textum.desktop.in"
  chmod 0755 "$stage_dist/install-desktop.sh" "$stage_dist/uninstall-desktop.sh"

  # create tar.gz archive in staging dir and publish only after verification succeeds
  local platform_name="linux"
  local tar_name="textum-dist-$platform_name.tar.gz"
  if [[ "$versioned_archive" -eq 1 ]]; then
    tar_name="textum-dist-$platform_name-$version.tar.gz"
  fi
  local tmp_tar="$STAGE_DIR/$tar_name"
  local final_dist="$dist_dir/textum.dist"
  local final_tar="$dist_dir/$tar_name"

  echo "creating tar.gz archive: $final_tar"
  if command -v pigz >/dev/null 2>&1; then
    echo "using multi-threaded pigz compression"
    tar -C "$STAGE_DIR" --use-compress-program=pigz -cf "$tmp_tar" textum.dist
  else
    tar -C "$STAGE_DIR" -czf "$tmp_tar" textum.dist
  fi

  local shm_tar_mode
  shm_tar_mode="$(tar -tvzf "$tmp_tar" textum.dist/torch/bin/torch_shm_manager | awk 'NR==1 {print $1}')"
  if [[ -z "$shm_tar_mode" || "$shm_tar_mode" != *x* ]]; then
    echo "error: archived torch_shm_manager is missing or not executable (mode: ${shm_tar_mode:-missing})" >&2
    return 1
  fi
  echo "verified archived torch_shm_manager mode: $shm_tar_mode"

  local tmp_appimage=""
  local final_appimage=""
  if [[ "$build_appimage" -eq 1 ]]; then
    local appimage_name="textum-dist-$platform_name.AppImage"
    if [[ "$versioned_archive" -eq 1 ]]; then
      appimage_name="textum-dist-$platform_name-$version.AppImage"
    fi
    tmp_appimage="$STAGE_DIR/$appimage_name"
    final_appimage="$dist_dir/$appimage_name"
    build_linux_appimage "$stage_dist" "$STAGE_DIR" "$tmp_appimage"
  fi

  rm -rf "$final_dist"
  mv "$stage_dist" "$final_dist"
  mv -f "$tmp_tar" "$final_tar"
  echo "tar.gz archive created successfully: $final_tar"
  if [[ -n "$tmp_appimage" ]]; then
    mv -f "$tmp_appimage" "$final_appimage"
    echo "AppImage published successfully: $final_appimage"
  fi
}
