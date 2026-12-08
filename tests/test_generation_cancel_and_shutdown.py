"""Tests for per-token OCR generation cancellation and bounded app shutdown."""
import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from PySide6.QtCore import QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QWidget
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.utils.generation_cancel import (
    active_stop_check_context,
    build_stopping_criteria,
    current_stop_check,
)


class GenerationCancelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.churro = importlib.import_module("app.modules.churro3b")
        cls.kosmos = importlib.import_module("app.modules.kosmos")
        cls.trocr = importlib.import_module("app.modules.trocr")

    def test_stopping_criteria_returns_batch_bool_tensor_and_respects_context(self):
        self.assertIsNone(build_stopping_criteria())
        self.assertIsNone(current_stop_check())

        flag = {"stop": False}
        with active_stop_check_context(lambda: flag["stop"]):
            criteria = build_stopping_criteria()
            self.assertIsNotNone(criteria)
            input_ids = torch.zeros((2, 4), dtype=torch.long)
            scores = torch.zeros((2, 10))
            result_before = criteria(input_ids, scores)
            self.assertEqual(result_before.tolist(), [False, False])

            flag["stop"] = True
            result_after = criteria(input_ids, scores)
            self.assertEqual(result_after.tolist(), [True, True])

        self.assertIsNone(current_stop_check())

    def test_real_transformers_beam_search_stops_early_on_cancel(self):
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(
            vocab_size=64,
            n_positions=64,
            n_embd=32,
            n_layer=1,
            n_head=2,
            bos_token_id=1,
            eos_token_id=63,
            pad_token_id=0,
        )
        model = GPT2LMHeadModel(config).eval()
        calls = {"count": 0}

        def should_stop():
            calls["count"] += 1
            return calls["count"] >= 2

        criteria = build_stopping_criteria(should_stop)
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                max_new_tokens=20,
                do_sample=False,
                num_beams=2,
                stopping_criteria=criteria,
                pad_token_id=0,
            )

        new_tokens = generated.shape[1] - input_ids.shape[1]
        self.assertLess(new_tokens, 20)
        self.assertGreaterEqual(calls["count"], 2)

    def test_churro_passes_stopping_criteria_and_cancels_mid_generation(self):
        with tempfile.TemporaryDirectory(prefix="textum-churro-cancel-") as tmp:
            image_path = str(Path(tmp) / "PAGE1.png")
            Image.new("RGB", (32, 32), "white").save(image_path)

            flag = {"stop": False}
            model = Mock()

            def fake_generate(**kwargs):
                self.assertIn("stopping_criteria", kwargs)
                criteria = kwargs["stopping_criteria"]
                self.assertEqual(criteria(torch.zeros((2, 3), dtype=torch.long), None).tolist(), [False, False])
                flag["stop"] = True
                self.assertEqual(criteria(torch.zeros((2, 4), dtype=torch.long), None).tolist(), [True, True])
                return torch.tensor([[9, 8, 1]])

            model.generate.side_effect = fake_generate
            inputs = SimpleNamespace(
                to=lambda _device: {"input_ids": torch.tensor([[9, 8]]), "pixel_values": torch.ones((1, 3))}
            )
            processor = Mock(return_value=inputs)
            processor.tokenizer.eos_token_id = 2
            processor.tokenizer.pad_token_id = 0

            result = self.churro._run_churro3b_on_image(
                image_path,
                model,
                processor,
                "prompt",
                "cpu",
                torch.bfloat16,
                should_stop_check=lambda: flag["stop"],
            )
            self.assertIsNone(result)
            processor.batch_decode.assert_not_called()

    def test_kosmos_passes_stopping_criteria_and_cancels_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="textum-kosmos-cancel-") as tmp:
            image_path = str(Path(tmp) / "PAGE1.png")
            Image.new("RGB", (32, 32), "white").save(image_path)

            flag = {"stop": False}
            model = Mock()
            model.config = SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=64, eos_token_id=2))
            model.generation_config = SimpleNamespace(eos_token_id=2)
            model.text_model.model.embed_positions = SimpleNamespace(
                padding_idx=1,
                offset=2,
                embedding_dim=4,
                weights=torch.zeros((100, 4)),
            )

            def fake_generate(**kwargs):
                self.assertIn("stopping_criteria", kwargs)
                flag["stop"] = True
                return torch.tensor([[1, 2, 3]])

            model.generate.side_effect = fake_generate
            processor = Mock(
                return_value={
                    "input_ids": torch.tensor([[1, 2]]),
                    "height": 32,
                    "width": 32,
                }
            )

            result = self.kosmos._run_kosmos_page(
                {"image_path": image_path, "page_id": "1"},
                model,
                processor,
                "cpu",
                torch.float32,
                "Unset",
                1,
                1,
                should_stop_check=lambda: flag["stop"],
            )
            self.assertIsNone(result)
            processor.batch_decode.assert_not_called()

    def test_trocr_passes_stopping_criteria_and_cancels_cleanly(self):
        flag = {"stop": False}
        model = Mock()

        def fake_generate(pixel_values, **kwargs):
            self.assertIn("stopping_criteria", kwargs)
            flag["stop"] = True
            return torch.tensor([[1, 2]])

        model.generate.side_effect = fake_generate
        processor = Mock(return_value=SimpleNamespace(pixel_values=torch.zeros((1, 3, 16, 16))))

        with active_stop_check_context(lambda: flag["stop"]):
            text = self.trocr._run_trocr_on_image(
                Image.new("RGB", (32, 16), "white"),
                model,
                processor,
                "cpu",
                torch.float32,
            )
        self.assertEqual(text, "")
        processor.batch_decode.assert_not_called()


class BoundedShutdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.textum = importlib.import_module("textum")

    def _make_window(self, workers):
        job_controller = Mock()
        job_controller.workers = workers
        MainWindow = self.textum.MainWindow

        # Avoid FluentWindow/Cocoa NSWindow calls under QT_QPA_PLATFORM=offscreen.
        class _TestableMainWindow(QWidget):
            _SHUTDOWN_GRACE_MS = MainWindow._SHUTDOWN_GRACE_MS
            _has_active_ocr = MainWindow._has_active_ocr
            _has_active_downloads = MainWindow._has_active_downloads
            _has_active_background_work = MainWindow._has_active_background_work
            _force_exit_process = MainWindow._force_exit_process
            _finish_shutdown = MainWindow._finish_shutdown
            closeEvent = MainWindow.closeEvent

            def __init__(self):
                super().__init__()
                self.job_controller = job_controller
                self.model_hub_controller = None
                self.update_controller = None
                self.job_control_view = None
                self._shutdown_timer = QTimer(self)
                self._shutdown_timer.setInterval(100)
                self._shutdown_timer.timeout.connect(self._finish_shutdown)
                self._shutdown_requested = False
                self._shutdown_deadline = None

        window = _TestableMainWindow()
        self.addCleanup(window.deleteLater)
        return window, job_controller

    def test_shutdown_forces_process_exit_after_grace_period(self):
        workers = {"job-1": Mock()}
        window, job_controller = self._make_window(workers)
        window._SHUTDOWN_GRACE_MS = 3000

        fake_now = {"t": 100.0}
        with patch.object(self.textum, "MessageBox") as msg_box_cls, \
                patch.object(self.textum, "place_primary_button_right"), \
                patch.object(self.textum.time, "monotonic", side_effect=lambda: fake_now["t"]), \
                patch.object(self.textum.logging, "shutdown") as log_shutdown, \
                patch.object(self.textum.os, "_exit") as os_exit:
            msg_box = msg_box_cls.return_value
            msg_box.exec.return_value = True

            event = QCloseEvent()
            window.closeEvent(event)

            self.assertFalse(event.isAccepted())
            job_controller.begin_shutdown.assert_called_once()
            self.assertFalse(window.isEnabled())
            self.assertEqual(window.windowTitle(), "Textum - Stopping...")
            self.assertTrue(window._shutdown_timer.isActive())
            os_exit.assert_not_called()

            # Before 3s deadline, still waiting cooperatively.
            fake_now["t"] = 102.9
            window._finish_shutdown()
            os_exit.assert_not_called()
            self.assertTrue(window._shutdown_timer.isActive())

            # At 3s deadline, flush logs and force exit.
            fake_now["t"] = 103.0
            window._finish_shutdown()
            self.assertFalse(window._shutdown_timer.isActive())
            log_shutdown.assert_called_once()
            os_exit.assert_called_once_with(0)

    def test_shutdown_closes_cleanly_when_workers_finish_within_grace_period(self):
        workers = {"job-1": Mock()}
        window, _job_controller = self._make_window(workers)
        window._SHUTDOWN_GRACE_MS = 3000

        fake_now = {"t": 200.0}
        with patch.object(self.textum, "MessageBox") as msg_box_cls, \
                patch.object(self.textum, "place_primary_button_right"), \
                patch.object(self.textum.time, "monotonic", side_effect=lambda: fake_now["t"]), \
                patch.object(self.textum.os, "_exit") as os_exit:
            msg_box = msg_box_cls.return_value
            msg_box.exec.return_value = True

            event = QCloseEvent()
            window.closeEvent(event)
            self.assertTrue(window._shutdown_timer.isActive())

            # Worker finishes cleanly before deadline.
            workers.clear()
            fake_now["t"] = 200.4
            with patch.object(window, "close") as close_mock:
                window._finish_shutdown()
                close_mock.assert_called_once()

            self.assertFalse(window._shutdown_timer.isActive())
            os_exit.assert_not_called()

    def test_place_primary_button_right_expands_narrow_message_box_for_button_labels(self):
        from qfluentwidgets import MessageBox
        from app.views.card_style import place_primary_button_right

        host = QWidget()
        host.resize(1000, 700)
        host.show()
        self.addCleanup(host.deleteLater)

        box = MessageBox("Confirm App Exit", "Cancel active OCR and exit?", host)
        self.addCleanup(box.deleteLater)
        box.yesButton.setText("Cancel OCR and exit")
        box.cancelButton.setText("Don't exit")
        place_primary_button_right(box)
        box.show()
        self.app.processEvents()
        box.widget.layout().activate()
        self.app.processEvents()

        self.assertGreaterEqual(box.yesButton.width(), box.yesButton.sizeHint().width())
        self.assertGreaterEqual(box.cancelButton.width(), box.cancelButton.sizeHint().width())
        box.close()

    def test_get_resource_path_resolves_symlinked_executable_when_invoked_from_path(self):
        from app.utils import resource_path

        with tempfile.TemporaryDirectory(prefix="textum-respath-") as tmp:
            dist_dir = Path(tmp) / "textum.dist"
            bin_dir = Path(tmp) / "bin"
            dist_dir.mkdir()
            bin_dir.mkdir()
            real_exe = dist_dir / "textum"
            real_exe.write_text("#!/bin/sh\n", encoding="utf-8")
            link_exe = bin_dir / "textum"
            link_exe.symlink_to(real_exe)

            with patch.object(resource_path.sys, "frozen", True, create=True), \
                    patch.object(resource_path.sys, "argv", ["textum"]), \
                    patch.object(resource_path.sys, "executable", str(link_exe)):
                resolved = resource_path.get_resource_path("resources/check.txt")

            self.assertEqual(Path(resolved), dist_dir.resolve() / "resources" / "check.txt")


if __name__ == "__main__":
    unittest.main()
