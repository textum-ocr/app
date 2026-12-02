"""Unit tests for Model Hub registry, checksum-verified HTTPS downloader, and controller."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from app.controller import model_downloader as downloader
from app.models import model_registry as registry


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


class _FakeResponse:
    def __init__(self, *, status_code=200, json_data=None, content: bytes = b"", chunk_size=4):
        self.status_code = status_code
        self._json_data = json_data
        self._content = content
        self._chunk_size = chunk_size

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json_data

    def iter_content(self, chunk_size=8192):
        step = min(chunk_size, self._chunk_size) if self._chunk_size else chunk_size
        for i in range(0, len(self._content), step):
            yield self._content[i : i + step]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, tree_entries, file_blobs: dict[str, bytes], *, support_range=True, chunk_size=4):
        self.tree_entries = tree_entries
        self.file_blobs = file_blobs
        self.support_range = support_range
        self.chunk_size = chunk_size
        self.headers = {}
        self.requests = []

    def get(self, url, headers=None, stream=False, timeout=None, verify=None, allow_redirects=True):
        self.requests.append((url, dict(headers or {})))
        if "/api/models/" in url:
            return _FakeResponse(status_code=200, json_data=self.tree_entries)
        for rel_path, blob in self.file_blobs.items():
            if url.endswith("/" + rel_path):
                range_header = (headers or {}).get("Range")
                if range_header and self.support_range and range_header.startswith("bytes="):
                    offset = int(range_header.split("=", 1)[1].rstrip("-"))
                    return _FakeResponse(status_code=206, content=blob[offset:], chunk_size=self.chunk_size)
                return _FakeResponse(status_code=200, content=blob, chunk_size=self.chunk_size)
        return _FakeResponse(status_code=404)

    def close(self):
        pass


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="textum-hub-reg-")))

    def test_catalog_contains_expected_four_models_and_trocr_note(self):
        ids = [spec.model_id for spec in registry.list_models()]
        self.assertEqual(ids, ["yolo", "kosmos-2.5", "churro3b", "trocr"])
        trocr = registry.get_model_spec("trocr")
        self.assertIsNotNone(trocr)
        self.assertIn("Trained on small dataset of german/dutch diaries, does not generalize well", trocr.description)
        self.assertEqual(registry.get_model_spec("churro3b").revision, registry.CHURRO_REVISION)

    def test_install_status_and_validation(self):
        # Nothing installed yet.
        self.assertEqual(registry.get_model_install_status("yolo", models_root=self.tmp), "not_installed")
        ok, title, _msg = registry.validate_job_models("handwritten", None, models_root=self.tmp)
        self.assertFalse(ok)
        self.assertEqual(title, "No Model Selected")

        ok, title, _msg = registry.validate_job_models("handwritten", "trocr", models_root=self.tmp)
        self.assertFalse(ok)
        self.assertEqual(title, "Model Not Found")

        # Install kosmos-2.5 without YOLO -> printed jobs do NOT require YOLO.
        kosmos_dir = self.tmp / "kosmos-2.5"
        kosmos_dir.mkdir(parents=True)
        for rel in registry.get_model_spec("kosmos-2.5").required_files:
            (kosmos_dir / rel).write_bytes(b"ok")
        ok, title, msg = registry.validate_job_models("printed", "kosmos-2.5", models_root=self.tmp)
        self.assertTrue(ok)
        self.assertIsNone(title)
        self.assertIsNone(msg)

        # Install trocr required files only -> handwritten still requires YOLO.
        trocr_dir = self.tmp / "trocr"
        trocr_dir.mkdir(parents=True)
        for rel in registry.get_model_spec("trocr").required_files:
            (trocr_dir / rel).write_bytes(b"ok")
        self.assertTrue(registry.is_model_installed("trocr", models_root=self.tmp))

        ok, title, _msg = registry.validate_job_models("handwritten", "trocr", models_root=self.tmp)
        self.assertFalse(ok)
        self.assertEqual(title, "Required Segmentation Model Missing")

        # Install YOLO -> now ready!
        yolo_dir = self.tmp / "yolo"
        yolo_dir.mkdir(parents=True)
        for rel in registry.get_model_spec("yolo").required_files:
            (yolo_dir / rel).write_bytes(b"pt")
        ok, title, msg = registry.validate_job_models("handwritten", "trocr", models_root=self.tmp)
        self.assertTrue(ok)
        self.assertIsNone(title)
        self.assertIsNone(msg)

        # Leftover .part file invalidates installation -> incomplete.
        (trocr_dir / "model.safetensors.part").write_bytes(b"partial")
        self.assertFalse(registry.is_model_installed("trocr", models_root=self.tmp))
        self.assertEqual(registry.get_model_install_status("trocr", models_root=self.tmp), "incomplete")


class ModelDownloaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="textum-hub-dl-")))
        self.spec = registry.ModelSpec(
            model_id="yolo",
            display_name="YOLO Layout & Line Segmentation",
            repo_id="textum-org/yolo-riksarkivet-onnx",
            revision="main",
            category="required",
            category_label="Required (Segmentation)",
            approx_size_bytes=64,
            size_label="~64 B",
            description="Test spec",
            required_files=("yolov9-regions.onnx", "yolov9-lines.onnx"),
        )

    def _build_manifest_and_blobs(self):
        reg_bytes = b"region-weights-binary-payload"
        line_bytes = b"line-weights-binary-payload"
        readme_bytes = b"# YOLO model card\n"
        blobs = {
            "yolov9-regions.onnx": reg_bytes,
            "yolov9-lines.onnx": line_bytes,
            "README.md": readme_bytes,
        }
        tree = [
            {
                "type": "file",
                "path": "yolov9-regions.onnx",
                "size": len(reg_bytes),
                "lfs": {"oid": hashlib.sha256(reg_bytes).hexdigest(), "size": len(reg_bytes)},
            },
            {
                "type": "file",
                "path": "yolov9-lines.onnx",
                "size": len(line_bytes),
                "lfs": {"oid": hashlib.sha256(line_bytes).hexdigest(), "size": len(line_bytes)},
            },
            {
                "type": "file",
                "path": "README.md",
                "size": len(readme_bytes),
                "oid": _git_blob_sha1(readme_bytes),
            },
            # Ignored pattern must be skipped.
            {
                "type": "file",
                "path": "flax_model.msgpack",
                "size": 999,
                "oid": "0" * 40,
            },
        ]
        return tree, blobs

    def test_download_verifies_lfs_sha256_and_git_sha1_and_writes_marker(self):
        tree, blobs = self._build_manifest_and_blobs()
        session = _FakeSession(tree, blobs)
        progress_events = []

        target = downloader.download_model(
            self.spec,
            models_root=self.tmp,
            session=session,
            progress_callback=lambda *args: progress_events.append(args),
        )

        self.assertEqual(target, self.tmp / "yolo")
        self.assertTrue(registry.is_model_installed("yolo", models_root=self.tmp))
        self.assertFalse((target / "flax_model.msgpack").exists())
        marker = json.loads((target / registry.MODEL_COMPLETION_MARKER).read_text(encoding="utf-8"))
        self.assertEqual(
            marker["files"]["yolov9-regions.onnx"]["sha256"],
            hashlib.sha256(blobs["yolov9-regions.onnx"]).hexdigest(),
        )
        phases = [evt[4] for evt in progress_events]
        self.assertIn("downloading", phases)
        self.assertIn("verifying", phases)
        self.assertEqual(phases[-1], "completed")

    def test_download_rejects_lfs_sha256_mismatch_and_does_not_install(self):
        tree, blobs = self._build_manifest_and_blobs()
        tree[0]["lfs"]["oid"] = "f" * 64  # tamper expected SHA-256
        session = _FakeSession(tree, blobs)

        with self.assertRaises(downloader.ChecksumVerificationError):
            downloader.download_model(self.spec, models_root=self.tmp, session=session)

        self.assertFalse((self.tmp / "yolo").exists())
        self.assertFalse(registry.is_model_installed("yolo", models_root=self.tmp))

    def test_download_rejects_non_lfs_git_sha1_mismatch(self):
        tree, blobs = self._build_manifest_and_blobs()
        tree[2]["oid"] = "a" * 40  # tamper README git blob SHA-1
        session = _FakeSession(tree, blobs)

        with self.assertRaises(downloader.ChecksumVerificationError):
            downloader.download_model(self.spec, models_root=self.tmp, session=session)

        self.assertFalse(registry.is_model_installed("yolo", models_root=self.tmp))

    def test_download_rejects_path_traversal_from_remote_manifest(self):
        tree, blobs = self._build_manifest_and_blobs()
        tree.append({"type": "file", "path": "../escape.txt", "size": 3, "oid": _git_blob_sha1(b"bad")})
        session = _FakeSession(tree, blobs)

        with self.assertRaises(ValueError):
            downloader.download_model(self.spec, models_root=self.tmp, session=session)

    def test_download_resumes_partial_file_with_http_range(self):
        tree, blobs = self._build_manifest_and_blobs()
        staging = registry.get_model_staging_dir("yolo", models_root=self.tmp)
        staging.mkdir(parents=True)
        # Pre-seed first 8 bytes of yolov9-regions.onnx as a partial file.
        (staging / "yolov9-regions.onnx.part").write_bytes(blobs["yolov9-regions.onnx"][:8])

        session = _FakeSession(tree, blobs, support_range=True)
        downloader.download_model(self.spec, models_root=self.tmp, session=session)

        self.assertTrue(registry.is_model_installed("yolo", models_root=self.tmp))
        range_headers = [h.get("Range") for _url, h in session.requests if h.get("Range")]
        self.assertEqual(range_headers, ["bytes=8-"])

    def test_download_cancellation_leaves_model_uninstalled(self):
        tree, blobs = self._build_manifest_and_blobs()
        session = _FakeSession(tree, blobs, chunk_size=2)
        checks = {"count": 0}

        def cancel_after_three():
            checks["count"] += 1
            return checks["count"] > 4

        with self.assertRaises(downloader.DownloadCancelledError):
            downloader.download_model(
                self.spec,
                models_root=self.tmp,
                session=session,
                should_cancel=cancel_after_three,
            )

        self.assertFalse((self.tmp / "yolo").exists())
        self.assertEqual(registry.get_model_install_status("yolo", models_root=self.tmp), "incomplete")

    def test_disk_space_precheck_blocks_when_insufficient(self):
        tree, blobs = self._build_manifest_and_blobs()
        session = _FakeSession(tree, blobs)
        tiny_usage = SimpleNamespace(total=100, used=90, free=10)
        with patch.object(downloader.shutil, "disk_usage", return_value=tiny_usage):
            with self.assertRaisesRegex(RuntimeError, "Insufficient free disk space"):
                downloader.download_model(self.spec, models_root=self.tmp, session=session)

    def test_controller_blocks_deleting_active_model_and_plays_sound_on_complete(self):
        yolo_dir = self.tmp / "yolo"
        yolo_dir.mkdir(parents=True)
        for rel in registry.get_model_spec("yolo").required_files:
            (yolo_dir / rel).write_bytes(b"weights")

        settings = SimpleNamespace(enable_download_notification_sound=True, reload=lambda: None)
        active = {"yolo"}
        controller = downloader.ModelHubController(
            settings=settings,
            models_root=self.tmp,
            active_models_provider=lambda: active,
        )

        ok, msg = controller.delete_model("yolo")
        self.assertFalse(ok)
        self.assertIn("active OCR job", msg)
        self.assertTrue(yolo_dir.exists())

        active.clear()
        ok, _msg = controller.delete_model("yolo")
        self.assertTrue(ok)
        self.assertFalse(yolo_dir.exists())

        # Sound fires when enabled, suppressed when disabled.
        with patch.object(downloader, "play_notification_sound") as play:
            controller._on_worker_completed("yolo")
            play.assert_called_once()
            settings.enable_download_notification_sound = False
            controller._on_worker_completed("yolo")
            play.assert_called_once()


class ModelHubUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="textum-hub-ui-")))
        self.settings_path = self.tmp / "settings.json"
        from app.models.settings import Settings
        self.enterContext(patch.object(Settings, "_get_settings_path", return_value=self.settings_path))

    def test_model_hub_view_renders_sound_switch_and_all_four_model_cards(self):
        from app.models.settings import Settings
        from app.views import model_hub_view

        settings = Settings()
        controller = downloader.ModelHubController(settings=settings, models_root=self.tmp / "models")
        with patch.object(model_hub_view.InfoBar, "success"):
            view = model_hub_view.ModelHubView(model_hub_controller=controller, settings=settings)
            try:
                self.assertEqual(set(view.cards.keys()), {"yolo", "kosmos-2.5", "churro3b", "trocr"})
                self.assertTrue(view.download_sound_switch.isChecked())
                view.download_sound_switch.setChecked(False)
                self.assertFalse(Settings().enable_download_notification_sound)
                self.assertIn(
                    "Trained on small dataset of german/dutch diaries, does not generalize well",
                    view.cards["trocr"].desc_label.text(),
                )
                kosmos_card = view.cards["kosmos-2.5"]
                self.assertEqual(kosmos_card.category_badge.height(), 24)
                self.assertEqual(kosmos_card.status_badge.height(), 24)
                self.assertEqual(kosmos_card.size_label.text(), "Download Size: ~5.1 GB")
                self.assertEqual(kosmos_card.size_label.font().pixelSize(), 14)
                header_widgets = [
                    kosmos_card.name_row.itemAt(i).widget()
                    for i in range(kosmos_card.name_row.count())
                    if kosmos_card.name_row.itemAt(i).widget() is not None
                ]
                self.assertEqual(
                    header_widgets,
                    [
                        kosmos_card.name_label,
                        kosmos_card.size_label,
                        kosmos_card.category_badge,
                        kosmos_card.status_badge,
                    ],
                )
                self.assertEqual(kosmos_card.repo_url, "https://huggingface.co/textum-org/kosmos2.5")
                self.assertNotIn("·", view.storage_summary_label.text())
                self.assertIn(". Free disk space:", view.storage_summary_label.text())
            finally:
                view.close()
                view.deleteLater()

    def test_home_view_warns_when_unselected_or_missing_and_offers_model_hub(self):
        from app.models.settings import Settings
        from app.views import home_view as home_mod

        settings = Settings()
        controller = downloader.ModelHubController(settings=settings, models_root=self.tmp / "models")
        opened = []

        with patch.object(home_mod, "validate_installation", return_value=(True, "ok")):
            view = home_mod.HomeView(
                model_hub_controller=controller,
                open_model_hub=lambda: opened.append(True),
            )
            try:
                # Unselected printed model -> warns and opens Model Hub when confirmed.
                with patch.object(home_mod, "MessageBox") as mock_box, \
                     patch.object(view, "show_start_job_dialog") as mock_dialog:
                    mock_box.return_value.exec.return_value = True
                    view.handle_printed_job()
                    mock_dialog.assert_not_called()
                    self.assertIn("No Model Selected", mock_box.call_args.args[0])
                    self.assertEqual(opened, [True])

                # Select printed model that isn't downloaded -> warns "Model Not Found".
                settings.selected_printed_model = "kosmos-2.5"
                with patch.object(home_mod, "MessageBox") as mock_box, \
                     patch.object(view, "show_start_job_dialog") as mock_dialog:
                    mock_box.return_value.exec.return_value = False
                    view.handle_printed_job()
                    mock_dialog.assert_not_called()
                    self.assertIn("Model Not Found", mock_box.call_args.args[0])

                # Real MessageBox places Close on the left and Open Model Hub on the right.
                captured_order = []

                def inspect_box_exec(box_self):
                    captured_order.append(
                        [
                            box_self.buttonLayout.itemAt(i).widget()
                            for i in range(box_self.buttonLayout.count())
                        ]
                    )
                    self.assertEqual(box_self.cancelButton.text(), "Close")
                    self.assertEqual(box_self.yesButton.text(), "Open Model Hub")
                    return False

                with patch.object(home_mod.MessageBox, "exec", inspect_box_exec):
                    view.handle_printed_job()
                self.assertEqual(len(captured_order), 1)
                self.assertEqual(captured_order[0][0].text(), "Close")
                self.assertEqual(captured_order[0][1].text(), "Open Model Hub")
            finally:
                view.close()
                view.deleteLater()


if __name__ == "__main__":
    unittest.main()
