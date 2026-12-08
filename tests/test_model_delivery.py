"""Offline delivery contracts; never download pretrained weights in tests."""

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from huggingface_hub.errors import HfHubHTTPError
from httpx import Request, Response

from app.__version__ import __version__
from scripts import fetch_models


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_QWEN = {"qwen2", "qwen2_vl", "qwen2_5_vl"}
_ISOLATED_GH_ENV = {
    "GITHUB_STEP_SUMMARY": "",
    "GITHUB_OUTPUT": "",
    "GITHUB_ENV": "",
    "GITHUB_PATH": "",
}


class HuggingFaceReleaseCardTests(unittest.TestCase):
    repo_id = "textum-org/releases"

    def setUp(self):
        self.enterContext(patch.dict(os.environ, _ISOLATED_GH_ENV))
        with patch.object(sys, "path", [str(ROOT / ".github/workflows/scripts"), *sys.path]):
            import upload_hf_release
        self.uploader = upload_hf_release

    def test_card_orders_versions_and_uses_only_available_links(self):
        latest = "windows/textum-dist-windows-0.10.0.zip"
        older = "linux/textum-dist-linux-0.9.0.tar.gz"
        rebuild = "windows/textum-dist-windows-0.10.0-20261203-090000.zip"
        other = "windows/readme.zip"
        card = self.uploader.render_release_card(self.repo_id, {
            latest: 3 * 1024**3,
            f"{latest}.sha256": 100,
            older: 4 * 1024**3,
            rebuild: 50,
            other: 50,
        })

        self.assertIn("## Latest release (v0.10.0)", card)
        self.assertNotRegex(card, r"[·;]")
        self.assertIn(f"{latest}?download=true", card)
        self.assertIn(f"{latest}.sha256)", card)
        self.assertIn("3.00 GiB", card)
        self.assertIn("No build for v0.10.0", card)
        self.assertIn(f"{older}?download=true", card.split("## Older releases")[1])
        for absent in (f"{older}.sha256", rebuild, other):
            self.assertNotIn(absent, card)

    def test_upload_rebuilds_card_if_another_platform_commits_first(self):
        archive = Path(self.enterContext(tempfile.TemporaryDirectory())) / "textum-dist-windows-0.9.0.zip"
        archive.write_bytes(b"test archive")
        linux = "linux/textum-dist-linux-0.9.0.tar.gz"
        initial = SimpleNamespace(sha="a" * 40, siblings=[])
        newer = SimpleNamespace(sha="b" * 40, siblings=[SimpleNamespace(rfilename=linux, size=1)])
        api = self.enterContext(patch.object(self.uploader, "HfApi")).return_value
        api.dataset_info.side_effect = [initial, newer]
        api.create_commit.side_effect = [
            HfHubHTTPError("Branch changed", response=Response(
                412, request=Request("POST", "https://huggingface.co/")
            )),
            SimpleNamespace(commit_url=""),
        ]
        with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, {"GITHUB_OUTPUT": ""}):
            self.uploader.upload_release(
                repo_id=self.repo_id, platform="windows", archive_path=archive, token="fixture",
            )

        first, retry = [call.kwargs for call in api.create_commit.call_args_list]
        self.assertEqual((first["parent_commit"], retry["parent_commit"]), (initial.sha, newer.sha))
        additions = {op.path_in_repo: op.path_or_fileobj for op in retry["operations"]}
        windows = f"windows/{archive.name}"
        self.assertEqual(additions[windows], str(archive))
        self.assertIn(archive.name.encode(), additions[f"{windows}.sha256"])
        self.assertIn(f"{windows}?download=true".encode(), additions["README.md"])
        self.assertIn(f"{linux}?download=true".encode(), additions["README.md"])

    def test_ci_uploads_promote_the_newest_version_and_keep_history_in_order(self):
        windows_old = "windows/textum-dist-windows-0.9.0.zip"
        linux_old = "linux/textum-dist-linux-0.9.0.tar.gz"
        published = {
            "windows/textum-dist-windows-0.3.0.zip": 50,
            windows_old: 100,
            linux_old: 100,
        }
        api = self.enterContext(patch.object(self.uploader, "HfApi")).return_value
        api.dataset_info.side_effect = lambda *args, **kwargs: SimpleNamespace(
            sha="a" * 40,
            siblings=[SimpleNamespace(rfilename=path, size=size) for path, size in published.items()],
        )

        def commit(**kwargs):
            for operation in kwargs["operations"]:
                value = operation.path_or_fileobj
                size = len(value) if isinstance(value, bytes) else Path(value).stat().st_size
                published[operation.path_in_repo] = size
                if operation.path_in_repo == "README.md":
                    cards.append(value.decode())
            return SimpleNamespace(commit_url="")

        archive_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cards = []
        api.create_commit.side_effect = commit
        uploads = [
            ("windows", "0.10.0", "zip"),
            ("linux", "0.10.0", "AppImage"),
            ("linux", "0.10.0", "tar.gz"),
        ]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.dict(os.environ, {"HF_TOKEN": "fixture", "GITHUB_OUTPUT": ""}),
        ):
            for platform, version, extension in uploads:
                archive = archive_dir / f"textum-dist-{platform}-{version}.{extension}"
                archive.write_bytes(b"test archive")
                self.assertEqual(self.uploader.main([
                    "--repo-id", self.repo_id, "--platform", platform, "--file", str(archive),
                ]), 0)

        self.assertIn("No build for v0.10.0", cards[0])
        for card in cards:
            self.assertIn("## Latest release (v0.10.0)", card)
            latest, older = card.split("## Older releases")
            self.assertIn("windows/textum-dist-windows-0.10.0.zip?download=true", latest)
            self.assertIn(f"{windows_old}?download=true", older)
            self.assertIn(f"{linux_old}?download=true", older)
            self.assertEqual(re.findall(r"^\| (v[\d.]+) \|", older, re.MULTILINE), ["v0.9.0", "v0.3.0"])
        final_latest = cards[-1].split("## Older releases")[0]
        self.assertIn("linux/textum-dist-linux-0.10.0.AppImage?download=true", final_latest)
        self.assertIn("linux/textum-dist-linux-0.10.0.tar.gz?download=true", final_latest)

    def test_card_prefers_linux_appimage_and_lists_portable_tarball_second(self):
        win_latest = "windows/textum-dist-windows-0.10.0.zip"
        appimage_latest = "linux/textum-dist-linux-0.10.0.AppImage"
        tar_latest = "linux/textum-dist-linux-0.10.0.tar.gz"
        appimage_old = "linux/textum-dist-linux-0.9.0.AppImage"
        tar_old = "linux/textum-dist-linux-0.9.0.tar.gz"
        card = self.uploader.render_release_card(self.repo_id, {
            win_latest: 3 * 1024**3,
            f"{win_latest}.sha256": 100,
            appimage_latest: 4 * 1024**3,
            f"{appimage_latest}.sha256": 100,
            tar_latest: 4 * 1024**3,
            f"{tar_latest}.sha256": 100,
            appimage_old: 4 * 1024**3,
            f"{appimage_old}.sha256": 100,
            tar_old: 4 * 1024**3,
        })

        self.assertNotRegex(card, r"[·;]")
        latest, older = card.split("## Older releases")
        self.assertIn("| Linux (AppImage, recommended) | **[Download (.AppImage, 4.00 GiB)]", latest)
        self.assertIn("| Linux (Portable archive) | [Download (.tar.gz, 4.00 GiB)]", latest)
        self.assertLess(latest.index("Linux (AppImage, recommended)"), latest.index("Linux (Portable archive)"))
        self.assertIn(f"{appimage_latest}?download=true", latest)
        self.assertIn(f"{tar_latest}?download=true", latest)
        self.assertIn(f"{appimage_old}?download=true", older)
        self.assertIn(f"{tar_old}?download=true", older)
        self.assertIn("<br>", older)


class ReleaseWorkflowScriptsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, _ISOLATED_GH_ENV))
        with patch.object(sys, "path", [str(ROOT / ".github/workflows/scripts"), *sys.path]):
            import check_release_version
            import create_draft_release
            import inspect_archive
        self.check_release_version = check_release_version
        self.inspect_archive = inspect_archive
        self.create_draft_release = create_draft_release

    def test_inspect_archive_exports_both_tarball_and_appimage_on_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            (dist / "textum.dist" / "resources").mkdir(parents=True)
            (dist / "textum.dist" / "resources" / "build_info.json").write_text(
                json.dumps({"version": "0.10.0", "git_commit": "abc1234"}),
                encoding="utf-8",
            )
            tar_file = dist / "textum-dist-linux-0.10.0.tar.gz"
            tar_file.write_bytes(b"tarball-bytes")
            appimage_file = dist / "textum-dist-linux-0.10.0.AppImage"
            appimage_file.write_bytes(b"appimage-bytes")

            gh_out = root / "github_output.txt"
            summary = root / "summary.md"
            with contextlib.redirect_stdout(io.StringIO()):
                meta = self.inspect_archive.inspect_archive(
                    repo_root=root,
                    platform="linux",
                    github_output=str(gh_out),
                    summary_file=str(summary),
                )

            self.assertEqual(meta["archive-name"], tar_file.name)
            self.assertEqual(meta["appimage-name"], appimage_file.name)
            self.assertEqual(meta["version"], "0.10.0")
            self.assertEqual(meta["git-commit"], "abc1234")
            self.assertEqual(len(meta["sha256"]), 64)
            self.assertEqual(len(meta["appimage-sha256"]), 64)

            exported = gh_out.read_text(encoding="utf-8")
            self.assertIn(f"archive-name={tar_file.name}\n", exported)
            self.assertIn(f"appimage-name={appimage_file.name}\n", exported)
            self.assertIn(f"appimage-sha256={meta['appimage-sha256']}\n", exported)

            summary_text = summary.read_text(encoding="utf-8")
            self.assertIn(f"`{tar_file.name}`", summary_text)
            self.assertIn(f"`{appimage_file.name}`", summary_text)

    def test_create_draft_release_renders_linux_primary_appimage_and_secondary_tarball(self):
        captured_payloads = []

        def fake_request(method, url, token, payload=None):
            if method == "GET":
                return 200, []
            captured_payloads.append((method, url, payload))
            return 201, {"html_url": "https://github.com/textum-ocr/app/releases/tag/v0.10.0"}

        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(self.create_draft_release, "_github_request", side_effect=fake_request),
            patch.dict(os.environ, {"GITHUB_TOKEN": "fixture", "GITHUB_STEP_SUMMARY": ""}),
        ):
            rc = self.create_draft_release.main([
                "--repo", "textum-ocr/app",
                "--version", "0.10.0",
                "--platform", "linux",
                "--primary-label", "AppImage (Recommended)",
                "--archive-name", "textum-dist-linux-0.10.0.AppImage",
                "--size-gib", "4.10",
                "--sha256", "a" * 64,
                "--download-url", "https://example.invalid/textum.AppImage",
                "--sha-url", "https://example.invalid/textum.AppImage.sha256",
                "--secondary-label", "Portable archive (.tar.gz)",
                "--secondary-archive-name", "textum-dist-linux-0.10.0.tar.gz",
                "--secondary-size-gib", "4.20",
                "--secondary-sha256", "b" * 64,
                "--secondary-download-url", "https://example.invalid/textum.tar.gz",
                "--secondary-sha-url", "https://example.invalid/textum.tar.gz.sha256",
                "--commit-sha", "abc1234",
            ])

        self.assertEqual(rc, 0)
        self.assertEqual(len(captured_payloads), 1)
        method, _url, payload = captured_payloads[0]
        self.assertEqual(method, "POST")
        body = payload["body"]
        self.assertIn("**AppImage (Recommended):** [textum-dist-linux-0.10.0.AppImage](https://example.invalid/textum.AppImage) (4.10 GiB)", body)
        self.assertIn("**Portable archive (.tar.gz):** [textum-dist-linux-0.10.0.tar.gz](https://example.invalid/textum.tar.gz) (4.20 GiB)", body)
        self.assertIn("`" + "a" * 64 + "`", body)
        self.assertIn("`" + "b" * 64 + "`", body)

    def test_linux_runner_prep_pins_and_verifies_appimagetool_sha256(self):
        script = (ROOT / ".github/workflows/scripts/linux/prepare-runner.sh").read_text(encoding="utf-8")
        self.assertIn('APPIMAGETOOL_VERSION="1.9.1"', script)
        self.assertNotIn("/releases/download/continuous/", script)
        self.assertRegex(script, r'APPIMAGETOOL_SHA256="[0-9a-f]{64}"')
        self.assertIn("sha256sum -c -", script)

    def test_release_version_guard_checks_per_platform_and_rejects_duplicates_or_older(self):
        guard = self.check_release_version
        files = {
            "windows/textum-dist-windows-0.10.0.zip": 100,
            "linux/textum-dist-linux-0.9.0.AppImage": 100,
            "linux/textum-dist-linux-0.9.0.tar.gz": 100,
        }

        # Publishing Linux 0.10.0 after Windows 0.10.0 is allowed (per-platform check)
        guard.validate_release_version(version="0.10.0", platform="linux", files=files)
        guard.validate_release_version(version="0.11.0", platform="windows", files=files)

        # Duplicate version for same platform is rejected
        with self.assertRaises(guard.ReleaseVersionConflictError):
            guard.validate_release_version(version="0.10.0", platform="windows", files=files)
        with self.assertRaises(guard.ReleaseVersionConflictError):
            guard.validate_release_version(version="0.9.0", platform="linux", files=files)

        # Older versions (backports) are rejected per platform
        with self.assertRaises(guard.ReleaseVersionConflictError):
            guard.validate_release_version(version="0.9.0", platform="windows", files=files)
        with self.assertRaises(guard.ReleaseVersionConflictError):
            guard.validate_release_version(version="0.8.0", platform="linux", files=files)

        # Already published (non-draft) GitHub Release tag is rejected
        with self.assertRaises(guard.ReleaseVersionConflictError):
            guard.validate_release_version(
                version="0.10.0",
                platform="linux",
                files=files,
                published_github_tags={"v0.10.0"},
            )

        # Per-file mode allows uploading .tar.gz right after .AppImage, but blocks overwriting .AppImage
        after_appimage = {**files, "linux/textum-dist-linux-0.10.0.AppImage": 100}
        guard.validate_release_version(
            version="0.10.0",
            platform="linux",
            files=after_appimage,
            remote_archive="linux/textum-dist-linux-0.10.0.tar.gz",
        )
        with self.assertRaises(guard.ReleaseVersionConflictError):
            guard.validate_release_version(
                version="0.10.0",
                platform="linux",
                files=after_appimage,
                remote_archive="linux/textum-dist-linux-0.10.0.AppImage",
            )

    def test_build_workflow_runs_release_version_guard_when_publishing(self):
        workflow_text = (ROOT / ".github/workflows/build.yml").read_text(encoding="utf-8")
        self.assertIn("check_release_version.py", workflow_text)
        self.assertIn("if: ${{ inputs.publish_to_hf }}", workflow_text)

    def test_build_workflow_supports_feature_branch_test_builds_and_blocks_publishing_non_main(self):
        import yaml

        workflow = yaml.safe_load((ROOT / ".github/workflows/build.yml").read_text(encoding="utf-8"))
        # PyYAML parses unquoted 'on:' as boolean True
        dispatch_inputs = workflow[True]["workflow_dispatch"]["inputs"]
        self.assertIn("ref", dispatch_inputs)
        self.assertEqual(dispatch_inputs["ref"]["default"], "")
        self.assertFalse(dispatch_inputs["publish_to_hf"]["default"])

        for job_name in ("test", "build-windows", "build-linux"):
            checkout_step = workflow["jobs"][job_name]["steps"][0]
            self.assertEqual(checkout_step["with"]["ref"], "${{ inputs.ref || github.ref }}")

        publish_job = workflow["jobs"]["publish"]
        self.assertIn("test", publish_job["needs"])
        self.assertIn("needs.test.outputs.is-release-eligible == 'true'", publish_job["if"])


class ModelDeliveryTests(unittest.TestCase):
    def test_fetch_preserves_existing_models_and_pins_churro(self):
        with tempfile.TemporaryDirectory() as directory:
            resources = Path(directory) / "resources with spaces"
            with patch.object(fetch_models, "snapshot_download") as download:
                with contextlib.redirect_stdout(io.StringIO()):
                    fetch_models.fetch_all(resources)
            expected = [
                ("trocr-diaries-poc", "trocr"),
                ("kosmos2.5", "kosmos-2.5"),
                ("yolo-riksarkivet-onnx", "yolo"),
                ("churro3b", "churro3b"),
            ]
            self.assertEqual(len(download.call_args_list), len(expected))
            for call, (repo, folder) in zip(download.call_args_list, expected):
                self.assertEqual(call.kwargs["repo_id"], f"textum-org/{repo}")
                target = resources / "models" / folder
                self.assertEqual(call.kwargs["local_dir"], str(target))
                self.assertTrue(target.is_dir())
                self.assertEqual(call.kwargs["ignore_patterns"],
                                 ["*.msgpack", "flax_model*", "tf_model*", "rust_model*"])
                if folder == "churro3b":
                    self.assertEqual(call.kwargs["revision"], fetch_models.CHURRO_REVISION)
                    self.assertRegex(fetch_models.CHURRO_REVISION, r"^[0-9a-f]{40}$")
                else:
                    self.assertNotIn("revision", call.kwargs)

    def test_failed_download_is_not_reported_as_success(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(fetch_models, "snapshot_download", side_effect=OSError("offline")):
                with contextlib.redirect_stdout(output), self.assertRaisesRegex(OSError, "offline"):
                    fetch_models.fetch_all(Path(directory))
        self.assertNotIn("All models downloaded successfully", output.getvalue())

    @staticmethod
    def _read_packaging_lines(relative_path: str) -> list[str]:
        lines = []
        for raw_line in (ROOT / relative_path).read_text(encoding="utf-8").splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if line:
                lines.append(line)
        return lines

    def test_builds_include_required_qwen_and_non_model_resources_without_conflicting_exclusions(self):
        common_args = self._read_packaging_lines("packaging/nuitka-common-args.txt")
        common_source = "\n".join(common_args)
        exclusions = set(self._read_packaging_lines("packaging/nuitka-exclusions.txt"))
        required_resources = set(self._read_packaging_lines("packaging/required-resources.txt"))

        included = set(re.findall(r"--include-package=transformers\.models\.(\w+)", common_source))
        excluded_models = {
            match.group(1)
            for item in exclusions
            if (match := re.fullmatch(r"transformers\.models\.(\w+)", item))
        }
        self.assertTrue(REQUIRED_QWEN <= included)
        self.assertFalse(REQUIRED_QWEN & excluded_models)
        # Model weights are downloaded via Model Hub, never bundled in dist archives.
        self.assertNotIn("--include-data-dir=./resources/=./resources/", common_source)
        self.assertNotIn("resources/models", common_source)
        self.assertIn("--include-data-dir=./resources/branding=./resources/branding", common_args)
        self.assertIn("--include-data-dir=./resources/fonts=./resources/fonts", common_args)
        self.assertIn("--include-data-dir=./resources/sfx=./resources/sfx", common_args)
        self.assertIn("--include-data-dir=./resources/words=./resources/words", common_args)
        self.assertIn("--include-data-files=./resources/check.txt=./resources/check.txt", common_args)
        self.assertNotIn("--include-package-data=certifi", common_args)
        self.assertNotIn("--include-package-data=ultralytics", common_args)
        self.assertNotIn("--include-distribution-metadata=matplotlib", common_args)
        self.assertIn("hf_xet", exclusions)
        self.assertIn("qwen3", excluded_models)
        self.assertIn("resources/check.txt", required_resources)
        self.assertIn("resources/fonts/Inter-Regular.ttf", required_resources)
        self.assertIn("resources/fonts/Inter-Bold.ttf", required_resources)

        # Both Linux and Windows shared helpers load exclusions and common flags from packaging/.
        linux_common = (ROOT / "packaging/linux/common.sh").read_text(encoding="utf-8")
        windows_common = (ROOT / "packaging/windows/common.ps1").read_text(encoding="utf-8")
        for helper_name, source in (("packaging/linux/common.sh", linux_common), ("packaging/windows/common.ps1", windows_common)):
            with self.subTest(helper=helper_name):
                self.assertIn("nuitka-common-args.txt", source)
                self.assertIn("nuitka-exclusions.txt", source)
                self.assertIn("required-resources.txt", source)
                self.assertNotIn("resources/models", source)

        # Local and CI entrypoints delegate to the shared helpers without duplicating flags.
        self.assertIn("packaging/linux/common.sh", (ROOT / "build.sh").read_text(encoding="utf-8"))
        self.assertIn("packaging/linux/common.sh", (ROOT / ".github/workflows/scripts/linux/build-ci.sh").read_text(encoding="utf-8"))
        self.assertIn("packaging\\windows\\common.ps1", (ROOT / "build_and_run.ps1").read_text(encoding="utf-8"))
        self.assertIn("packaging\\windows\\common.ps1", (ROOT / ".github/workflows/scripts/windows/build-ci.ps1").read_text(encoding="utf-8"))

    def test_blocklist_retains_unneeded_families_only(self):
        self.assertFalse((ROOT / "scripts/blocklist.conf").exists())
        excluded = set(self._read_packaging_lines("packaging/nuitka-exclusions.txt"))
        self.assertFalse({f"transformers.models.{name}" for name in REQUIRED_QWEN} & excluded)
        self.assertIn("transformers.models.qwen3", excluded)
        self.assertIn("transformers.models.qwen2_5_omni", excluded)

    def test_nuitka_pin_matches_notices_and_build_script_contracts(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        pin = re.search(r"(?m)^Nuitka==([0-9]+(?:\.[0-9]+)+)[ \t]*$", requirements)
        self.assertIsNotNone(pin, "Nuitka must have an exact version in requirements.txt")

        notices = (ROOT / "NOTICES.md").read_text(encoding="utf-8")
        self.assertRegex(notices, rf"(?m)^\|\s*Nuitka\s*\|\s*{re.escape(pin.group(1))}\s*\|")

        common_args_text = (ROOT / "packaging/nuitka-common-args.txt").read_text(encoding="utf-8")
        self.assertIn("--mode=standalone", common_args_text)
        self.assertNotRegex(common_args_text, r"(?<![=\w-])--standalone\b")
        self.assertNotIn("--follow-imports", common_args_text)
        self.assertEqual(common_args_text.count("--assume-yes-for-downloads"), 1)
        self.assertIn("--module-parameter=torch-disable-jit=yes", common_args_text)

        ps1 = (ROOT / "packaging/windows/common.ps1").read_text(encoding="utf-8")
        self.assertIn("-3.12 -m venv", ps1)
        self.assertIn("Assert-Python312", ps1)
        self.assertIn("Assert-UvInstalled", ps1)
        self.assertIn("https://docs.astral.sh/uv/getting-started/installation/", ps1)
        self.assertIn("requirements-cuda.txt", ps1)
        self.assertIn("torch==2.8.0+cu128", ps1)
        self.assertIn("torchvision==0.23.0+cu128", ps1)
        self.assertIn("torch.version.cuda != '12.8'", ps1)
        self.assertIn("Assert-LastExitCode", ps1)
        # Ensure here-string closing delimiter sits at column 0.
        self.assertRegex(ps1, r'(?m)^"@\s*$')

        cuda_reqs = (ROOT / "packaging/windows/requirements-cuda.txt").read_text(encoding="utf-8")
        self.assertIn("torch==2.8.0+cu128", cuda_reqs)
        self.assertIn("torchvision==0.23.0+cu128", cuda_reqs)

        # Ensure app/__version__.py exists and build_and_run.ps1 keeps full flag parity.
        self.assertTrue((ROOT / "app/__version__.py").is_file())
        self.assertFalse((ROOT / "packaging/version.txt").exists())
        local_ps1 = (ROOT / "build_and_run.ps1").read_text(encoding="utf-8")
        for flag in (
            "$Install", "$Build", "$Run", "$Yes", "$Version", "$Python",
            "$Jobs", "$LowMemory", "$NoLto", "$ShowProgress",
            "$CleanBuildDir", "$CleanVenvAfterBuild", "$FastZip",
        ):
            self.assertIn(flag, local_ps1)

    def test_app_version_prefers_bundled_build_info_and_falls_back_to_git(self):
        from app import __version__ as version_mod

        version_mod.get_build_info.cache_clear()
        try:
            # Dev checkout reports semver + short git hash
            dev_version, dev_commit = version_mod.get_build_info()
            self.assertRegex(dev_version, r"^\d+\.\d+\.\d+")
            self.assertRegex(dev_commit, r"^[0-9a-f]{7,}$")
            self.assertEqual(version_mod.get_version_display(), f"Version {dev_version} ({dev_commit})")

            # Bundled build_info.json takes precedence over live git
            with tempfile.TemporaryDirectory() as tmp:
                bundled_file = Path(tmp) / "build_info.json"
                bundled_file.write_text(
                    json.dumps({"version": "1.2.3", "git_commit": "abc1234"}),
                    encoding="utf-8",
                )
                version_mod.get_build_info.cache_clear()
                with patch.object(version_mod, "get_resource_path", return_value=str(bundled_file)):
                    self.assertEqual(version_mod.get_build_info(), ("1.2.3", "abc1234"))
                    self.assertEqual(version_mod.get_version_display(), "Version 1.2.3 (abc1234)")
        finally:
            version_mod.get_build_info.cache_clear()


@unittest.skipIf(sys.platform == "win32", "build.sh tests require a POSIX shell")
class LinuxBuildScriptTests(unittest.TestCase):
    """Exercise build.sh staging, patchelf guard, and failure safety with mocked binaries."""

    def _prepare_workspace(self, root: Path, *, patchelf_version: str = "patchelf 0.18.0",
                           nuitka_exit: int = 0, strip_shm_exec: bool = False) -> tuple[Path, Path]:
        shutil.copy2(ROOT / "build.sh", root / "build.sh")
        shutil.copytree(ROOT / "packaging", root / "packaging")
        (root / "app").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "app/__version__.py", root / "app/__version__.py")
        ci_script_dst = root / ".github" / "workflows" / "scripts" / "linux" / "build-ci.sh"
        ci_script_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / ".github/workflows/scripts/linux/build-ci.sh", ci_script_dst)
        (root / "textum.py").write_text("print('ok')\n", encoding="utf-8")
        for rel in (
            "resources/branding/textum-T-icon.png",
            "resources/check.txt",
            "resources/fonts/Inter-Bold.ttf",
            "resources/fonts/Inter-Medium.ttf",
            "resources/fonts/Inter-Regular.ttf",
            "resources/fonts/Inter-SemiBold.ttf",
            "resources/fonts/LICENSE.txt",
            "resources/sfx/mixkit-positive-notification-951.wav",
            "resources/words/ws_DE.txt",
            "resources/words/ws_EN.txt",
            "resources/words/ws_NL.txt",
        ):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("stub", encoding="utf-8")

        fake_bin = root / "fake-bin"
        fake_bin.mkdir()
        patchelf_path = fake_bin / "patchelf"
        patchelf_path.write_text(
            f"#!/usr/bin/env bash\necho '{patchelf_version}'\n",
            encoding="utf-8",
        )
        patchelf_path.chmod(0o755)

        appimagetool_path = fake_bin / "appimagetool"
        appimagetool_path.write_text(
            """#!/usr/bin/env python3
import os, pathlib, stat, sys

args = sys.argv[1:]
assert os.environ.get("APPIMAGE_EXTRACT_AND_RUN") == "1", "expected APPIMAGE_EXTRACT_AND_RUN=1"
assert os.environ.get("ARCH") == "x86_64", f"unexpected ARCH: {os.environ.get('ARCH')}"
assert "--no-appstream" in args, f"missing --no-appstream in {args}"
positional = [a for a in args if not a.startswith("-")]
assert len(positional) == 2, f"expected appdir and output path, got {args}"
appdir = pathlib.Path(positional[0])
output_file = pathlib.Path(positional[1])

apprun = appdir / "AppRun"
assert apprun.is_file() and bool(apprun.stat().st_mode & stat.S_IXUSR), "AppRun missing or not executable"
assert "usr/lib/textum/textum" in apprun.read_text(encoding="utf-8"), "AppRun must invoke usr/lib/textum/textum"

desktop = appdir / "textum.desktop"
assert desktop.is_file(), "textum.desktop missing from AppDir root"
desktop_text = desktop.read_text(encoding="utf-8")
assert "Exec=textum" in desktop_text, f"unexpected Exec in AppDir desktop file: {desktop_text}"
assert "StartupWMClass=textum" in desktop_text, "missing StartupWMClass in AppDir desktop file"
assert "Icon=textum" in desktop_text, "missing Icon=textum in AppDir desktop file"
assert "Path=" not in desktop_text, "AppDir desktop file must not hardcode Path="

assert (appdir / "textum.png").is_file(), "textum.png missing from AppDir root"
diricon = appdir / ".DirIcon"
assert diricon.is_symlink() and os.readlink(diricon) == "textum.png", ".DirIcon must symlink to textum.png"
bundled_bin = appdir / "usr" / "lib" / "textum" / "textum"
assert bundled_bin.is_file() and bool(bundled_bin.stat().st_mode & stat.S_IXUSR), "bundled binary missing in AppDir"
assert (appdir / "usr" / "lib" / "textum" / "resources" / "build_info.json").is_file(), "build_info.json missing in AppDir"

output_file.write_bytes(b"FAKE-APPIMAGE-BINARY")
output_file.chmod(0o755)
""",
            encoding="utf-8",
        )
        appimagetool_path.chmod(0o755)

        fake_torch_dir = root / "fake-site" / "torch"
        (fake_torch_dir / "bin").mkdir(parents=True)
        shm = fake_torch_dir / "bin" / "torch_shm_manager"
        shm.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        shm.chmod(0o755)

        venv_python = root / ".venv-linux" / "bin" / "python"
        venv_python.parent.mkdir(parents=True)
        venv_python.write_text(
            f"""#!/usr/bin/env python3
import os, pathlib, shutil, sys

args = sys.argv[1:]
if args == ["--version"]:
    print("Python 3.12.10")
    raise SystemExit(0)
if len(args) >= 2 and args[0] == "-c" and "torch_shm_manager" in args[1]:
    print({str(shm)!r})
    raise SystemExit(0)
if args[:3] == ["-m", "nuitka", "--version"]:
    print("4.4.1")
    print("Commercial: None")
    raise SystemExit(0)
if args[:2] == ["-m", "nuitka"]:
    out_dir = None
    out_filename = "textum.bin"
    for a in args:
        if a.startswith("--output-dir="):
            out_dir = pathlib.Path(a.split("=", 1)[1])
        elif a.startswith("--output-filename="):
            out_filename = a.split("=", 1)[1]
    assert out_dir is not None, f"missing --output-dir in {{args}}"
    assert "--mode=standalone" in args, f"missing --mode=standalone in {{args}}"
    assert "--output-filename=textum" in args, f"missing --output-filename=textum in {{args}}"
    assert "--follow-imports" not in args, f"unexpected --follow-imports in {{args}}"
    assert "--include-package=transformers.models.qwen2_5_vl" in args, "missing shared include flag"
    assert "--nofollow-import-to=transformers.models.qwen3" in args, "missing exclusion from packaging/nuitka-exclusions.txt"
    assert "--nofollow-import-to=hf_xet" in args, "missing hf_xet exclusion"
    (pathlib.Path.cwd() / "captured-nuitka-args.txt").write_text("\\n".join(args), encoding="utf-8")
    if {nuitka_exit} != 0:
        raise SystemExit({nuitka_exit})
    dist = out_dir / "textum.dist"
    dist.mkdir(parents=True, exist_ok=True)
    exe = dist / out_filename
    exe.write_text("#!/usr/bin/env bash\\nexit 0\\n", encoding="utf-8")
    exe.chmod(0o755)
    shutil.copytree(pathlib.Path.cwd() / "resources", dist / "resources")
    for a in args:
        if a.startswith("--include-data-files=") and a.endswith("=./resources/build_info.json"):
            src_info = pathlib.Path(a.split("=", 1)[1].rsplit("=", 1)[0])
            shutil.copyfile(src_info, dist / "resources" / "build_info.json")
    dst_shm = dist / "torch" / "bin" / "torch_shm_manager"
    dst_shm.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile({str(shm)!r}, dst_shm)
    dst_shm.chmod(0o644 if {strip_shm_exec} else 0o755)
    raise SystemExit(0)
raise SystemExit(f"unexpected fake python args: {{args}}")
""",
            encoding="utf-8",
        )
        venv_python.chmod(0o755)
        return fake_bin, venv_python

    def _run_build(self, workspace: Path, fake_bin: Path, *, cwd: Path,
                   script_rel: str = "build.sh", extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.pop("PYTHON_BIN", None)
        env.pop("VIRTUAL_ENV", None)
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(workspace / script_rel)],
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_patchelf_0_10_and_0_11_are_rejected(self):
        for bad_version in ("patchelf 0.10", "patchelf 0.11"):
            with self.subTest(bad_version=bad_version), tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp) / "repo"
                workspace.mkdir()
                fake_bin, _ = self._prepare_workspace(workspace, patchelf_version=bad_version)
                result = self._run_build(workspace, fake_bin, cwd=workspace)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("unsupported patchelf version", result.stderr)

    def test_failed_nuitka_build_preserves_existing_dist_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "repo"
            workspace.mkdir()
            fake_bin, _ = self._prepare_workspace(workspace, nuitka_exit=2)
            existing_dist = workspace / "dist" / "textum.dist"
            existing_dist.mkdir(parents=True)
            (existing_dist / "sentinel.txt").write_text("keep-me", encoding="utf-8")
            existing_tar = workspace / "dist" / "textum-dist-linux.tar.gz"
            existing_tar.write_text("previous-archive", encoding="utf-8")

            result = self._run_build(workspace, fake_bin, cwd=workspace)
            self.assertEqual(result.returncode, 2)
            self.assertEqual((existing_dist / "sentinel.txt").read_text(encoding="utf-8"), "keep-me")
            self.assertEqual(existing_tar.read_text(encoding="utf-8"), "previous-archive")
            self.assertEqual(list((workspace / "dist").glob(".build-linux.*")), [])

    def test_successful_build_from_external_cwd_restores_shm_exec_and_publishes_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "repo"
            outside_cwd = Path(tmp) / "elsewhere"
            workspace.mkdir()
            outside_cwd.mkdir()
            fake_bin, _ = self._prepare_workspace(workspace, strip_shm_exec=True)

            result = self._run_build(workspace, fake_bin, cwd=outside_cwd)
            self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
            self.assertEqual(list((workspace / "dist").glob(".build-linux.*")), [])

            final_shm = workspace / "dist" / "textum.dist" / "torch" / "bin" / "torch_shm_manager"
            self.assertTrue(final_shm.is_file())
            self.assertTrue(bool(final_shm.stat().st_mode & stat.S_IXUSR))

            tar_path = workspace / "dist" / "textum-dist-linux.tar.gz"
            self.assertTrue(tar_path.is_file())
            with tarfile.open(tar_path, "r:gz") as archive:
                shm_member = archive.getmember("textum.dist/torch/bin/torch_shm_manager")
                self.assertTrue(bool(shm_member.mode & 0o111))
                self.assertIsNotNone(archive.getmember("textum.dist/textum"))
                self.assertIsNotNone(archive.getmember("textum.dist/resources/branding/textum-T-icon.png"))
                self.assertIsNotNone(archive.getmember("textum.dist/resources/build_info.json"))
                install_member = archive.getmember("textum.dist/install-desktop.sh")
                uninstall_member = archive.getmember("textum.dist/uninstall-desktop.sh")
                self.assertTrue(bool(install_member.mode & 0o111))
                self.assertTrue(bool(uninstall_member.mode & 0o111))
                self.assertIsNotNone(archive.getmember("textum.dist/textum.desktop.in"))

    def test_linux_desktop_install_and_uninstall_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app_dir = tmp_path / "My Apps" / "textum.dist"
            (app_dir / "resources" / "branding").mkdir(parents=True)
            exe = app_dir / "textum"
            exe.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            exe.chmod(0o755)
            (app_dir / "resources" / "branding" / "textum-T-icon.png").write_bytes(b"pngdata")
            for asset in ("textum.desktop.in", "install-desktop.sh", "uninstall-desktop.sh"):
                shutil.copy2(ROOT / "packaging" / "linux" / asset, app_dir / asset)

            fake_home = tmp_path / "home"
            xdg_data = tmp_path / "xdg-data"
            fake_home.mkdir()
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": str(fake_home),
                "XDG_DATA_HOME": str(xdg_data),
            }

            install = subprocess.run(
                ["bash", str(app_dir / "install-desktop.sh")],
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(install.returncode, 0, msg=install.stdout + "\n" + install.stderr)

            desktop_file = xdg_data / "applications" / "textum.desktop"
            icon_file = xdg_data / "icons" / "hicolor" / "256x256" / "apps" / "textum.png"
            bin_link = fake_home / ".local" / "bin" / "textum"

            self.assertTrue(desktop_file.is_file())
            self.assertTrue(icon_file.is_file())
            self.assertTrue(bin_link.is_symlink())
            self.assertEqual(bin_link.resolve(), exe.resolve())

            desktop_text = desktop_file.read_text(encoding="utf-8")
            self.assertIn(f'Exec="{exe}"', desktop_text)
            self.assertIn(f"Path={app_dir}", desktop_text)
            self.assertIn("StartupWMClass=textum", desktop_text)
            self.assertIn("Icon=textum", desktop_text)

            uninstall = subprocess.run(
                ["bash", str(app_dir / "uninstall-desktop.sh")],
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(uninstall.returncode, 0, msg=uninstall.stdout + "\n" + uninstall.stderr)
            self.assertFalse(desktop_file.exists())
            self.assertFalse(icon_file.exists())
            self.assertFalse(bin_link.exists())

    def test_ci_linux_entrypoint_forwards_ci_flags_from_shared_helper(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "repo"
            workspace.mkdir()
            fake_bin, _ = self._prepare_workspace(workspace)

            result = self._run_build(
                workspace,
                fake_bin,
                cwd=workspace,
                script_rel=".github/workflows/scripts/linux/build-ci.sh",
                extra_env={
                    "INPUT_JOBS": "2",
                    "INPUT_LOW_MEMORY": "true",
                    "INPUT_NO_LTO": "true",
                },
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
            captured = (workspace / "captured-nuitka-args.txt").read_text(encoding="utf-8").splitlines()
            self.assertIn("--jobs=2", captured)
            self.assertIn("--low-memory", captured)
            self.assertIn("--lto=no", captured)
            self.assertIn("--show-progress", captured)
            archive_path = workspace / "dist" / f"textum-dist-linux-{__version__}.tar.gz"
            appimage_path = workspace / "dist" / f"textum-dist-linux-{__version__}.AppImage"
            self.assertEqual(list((workspace / "dist").glob("*.tar.gz")), [archive_path])
            self.assertEqual(list((workspace / "dist").glob("*.AppImage")), [appimage_path])
            self.assertTrue(bool(appimage_path.stat().st_mode & stat.S_IXUSR))
            self.assertEqual(appimage_path.read_bytes(), b"FAKE-APPIMAGE-BINARY")
            self.assertTrue((workspace / "dist" / "textum.dist" / "textum").is_file())
            self.assertEqual(list((workspace / "dist").glob(".build-linux.*")), [])
            with tarfile.open(archive_path, "r:gz") as archive:
                with archive.extractfile("textum.dist/resources/build_info.json") as build_info:
                    self.assertEqual(json.load(build_info)["version"], __version__)


class ModelAttributesTests(unittest.TestCase):
    """Exercise Git itself in disposable repos, with no LFS/network dependency."""

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="textum-attributes-"))
        self.repository = Path(directory)
        self.environment = dict(os.environ)
        for key in tuple(self.environment):
            if key.startswith("GIT_"):
                self.environment.pop(key)
        self.environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                                GIT_TERMINAL_PROMPT="0")
        self.git("init", "--quiet")
        for name in (".gitattributes", ".gitignore"):
            (self.repository / name).write_text((ROOT / name).read_text(), encoding="utf-8")

    def git(self, *arguments, input=None, cwd=None):
        return subprocess.run(["git", "-c", f"core.attributesFile={os.devnull}", *arguments],
                              cwd=cwd or self.repository, env=self.environment,
                              input=input, text=True, capture_output=True, check=True).stdout

    def attributes(self, paths):
        fields = self.git("check-attr", "-z", "--stdin", "filter", "diff", "merge", "text",
                          input="\0".join(paths) + "\0").split("\0")[:-1]
        result = {}
        for index in range(0, len(fields), 3):
            path, name, value = fields[index:index + 3]
            result.setdefault(path, {})[name] = value
        return result

    def test_all_eight_source_formats_have_effective_lfs_attributes_at_any_depth(self):
        extensions = ("onnx", "pb", "h5", "safetensors", "pt", "pth", "bin", "ckpt")
        paths = [f"{prefix}weights.{extension}" for prefix in ("", "nested/models/", "path with spaces/")
                 for extension in extensions]
        actual = self.attributes(paths)
        expected = {"filter": "lfs", "diff": "lfs", "merge": "lfs", "text": "unset"}
        self.assertEqual(set(actual), set(paths))
        for path in paths:
            self.assertEqual(actual[path], expected, path)
        rules = {line for line in (ROOT / ".gitattributes").read_text().splitlines()
                 if line.strip() and not line.startswith("#")}
        self.assertEqual(rules, {f"*.{extension} filter=lfs diff=lfs merge=lfs -text" for extension in extensions})

    def test_source_configs_plaintext_code_and_images_are_not_lfs(self):
        paths = ["README.md", "app/module.py", "dictionary.txt", "dictionary.pkl", "config.json",
                 "tokenizer.json", "fixture.jpg", "fixture.png", "weights.bin.json"]
        for path, values in self.attributes(paths).items():
            self.assertEqual(values, {name: "unspecified" for name in ("filter", "diff", "merge", "text")}, path)

    def test_download_destinations_stay_ignored_and_no_model_checkout_is_added(self):
        paths = [f"resources/models/{family}/{filename}"
                 for family in ("kosmos-2.5", "trocr", "yolo", "churro3b")
                 for filename in ("model.safetensors", "weights.pt", "config.json")]
        ignored = self.git("check-ignore", "--no-index", "-z", "--stdin", input="\0".join(paths) + "\0")
        self.assertEqual(set(ignored.split("\0")[:-1]), set(paths))
        # Read-only query of the real index; no adding, filters, hooks or migration.
        self.assertEqual(self.git("ls-files", "-z", "--", "resources/models/", cwd=ROOT), "")


if __name__ == "__main__":
    unittest.main()
