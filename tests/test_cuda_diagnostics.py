"""Unit and offscreen Qt UI tests for CUDA & GPU diagnostics."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import InfoBar

from app.utils.cuda_diagnostics import (
    CudaDiagnosticsReport,
    GpuDeviceReport,
    collect_cuda_diagnostics,
)
from app.views.cuda_dialog import CudaDiagnosticsDialog
from app.views.settings_view import SettingsView


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakeTensor:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def __mul__(self, scalar: float) -> _FakeTensor:
        return _FakeTensor([v * scalar for v in self._values])

    def sum(self) -> _FakeTensor:
        return _FakeTensor([sum(self._values)])

    def item(self) -> float:
        return self._values[0]


class CudaDiagnosticsCollectorTests(unittest.TestCase):
    def test_poisoned_context_never_queries_cuda(self):
        with (
            patch("app.utils.cuda_diagnostics.cuda_fault_reason", return_value="CUDA error: illegal memory access"),
            patch("app.utils.cuda_diagnostics._query_nvidia_driver_version", return_value="572.16"),
            patch("app.utils.cuda_diagnostics._query_onnx_providers", return_value=["CPUExecutionProvider"]),
            patch("torch.cuda.is_available") as mock_avail,
        ):
            report = collect_cuda_diagnostics()

        mock_avail.assert_not_called()
        self.assertEqual(report.status, "poisoned")
        self.assertFalse(report.cuda_available)
        self.assertEqual(report.cuda_fault, "CUDA error: illegal memory access")
        text = report.format_report_text()
        self.assertIn("CUDA disabled until app restart", text)
        self.assertIn("illegal memory access", text)

    def test_cuda_unavailable_reports_cpu_mode(self):
        with (
            patch("app.utils.cuda_diagnostics.cuda_fault_reason", return_value=None),
            patch("app.utils.cuda_diagnostics._query_nvidia_driver_version", return_value=None),
            patch("app.utils.cuda_diagnostics._query_onnx_providers", return_value=["CPUExecutionProvider"]),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.get_arch_list", return_value=[]),
        ):
            report = collect_cuda_diagnostics()

        self.assertEqual(report.status, "unavailable")
        self.assertFalse(report.cuda_available)
        self.assertEqual(report.devices, [])
        self.assertIsNone(report.kernel_test_passed)
        self.assertIn("CUDA is not available", report.format_report_text())

    def test_cuda_working_collects_gpu_details_and_passes_kernel_test(self):
        fake_torch_version = SimpleNamespace(cuda="12.8")
        with (
            patch("app.utils.cuda_diagnostics.cuda_fault_reason", return_value=None),
            patch("app.utils.cuda_diagnostics._query_nvidia_driver_version", return_value="572.16"),
            patch(
                "app.utils.cuda_diagnostics._query_onnx_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch("torch.__version__", "2.8.0+cu128"),
            patch("torch.version", fake_torch_version),
            patch("torch.backends.cudnn.version", return_value=91002),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_arch_list", return_value=["sm_75", "sm_86", "sm_89"]),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4070"),
            patch("torch.cuda.get_device_capability", return_value=(8, 9)),
            patch("torch.cuda.mem_get_info", return_value=(10 * 1024**3, 12 * 1024**3)),
            patch("torch.tensor", side_effect=lambda vals, device=None: _FakeTensor(vals)),
        ):
            report = collect_cuda_diagnostics()

        self.assertEqual(report.status, "working")
        self.assertTrue(report.cuda_available)
        self.assertTrue(report.kernel_test_passed)
        self.assertEqual(report.torch_cuda_version, "12.8")
        self.assertEqual(report.cudnn_version, "91002")
        self.assertEqual(report.driver_version, "572.16")
        self.assertEqual(len(report.devices), 1)
        self.assertEqual(report.devices[0].name, "NVIDIA GeForce RTX 4070")
        self.assertEqual(report.devices[0].compute_capability, "sm_89")
        self.assertTrue(report.devices[0].arch_compatible)
        self.assertAlmostEqual(report.devices[0].free_gib, 10.0)
        self.assertAlmostEqual(report.devices[0].total_gib, 12.0)

        text = report.format_report_text()
        self.assertIn("NVIDIA GeForce RTX 4070", text)
        self.assertIn("sm_89", text)
        self.assertIn("Live CUDA kernel test: Passed", text)
        self.assertIn("CUDAExecutionProvider", text)

    def test_empty_compiled_arch_list_reports_incompatible_like_gpu_preflight(self):
        with (
            patch("app.utils.cuda_diagnostics.cuda_fault_reason", return_value=None),
            patch("app.utils.cuda_diagnostics._query_nvidia_driver_version", return_value="572.16"),
            patch("app.utils.cuda_diagnostics._query_onnx_providers", return_value=["CPUExecutionProvider"]),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_arch_list", return_value=[]),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 4070"),
            patch("torch.cuda.get_device_capability", return_value=(8, 9)),
            patch("torch.cuda.mem_get_info", return_value=(10 * 1024**3, 12 * 1024**3)),
        ):
            report = collect_cuda_diagnostics()

        self.assertEqual(report.status, "incompatible")
        self.assertFalse(report.devices[0].arch_compatible)
        self.assertIsNone(report.kernel_test_passed)

    def test_incompatible_gpu_arch_skips_kernel_test(self):
        with (
            patch("app.utils.cuda_diagnostics.cuda_fault_reason", return_value=None),
            patch("app.utils.cuda_diagnostics._query_nvidia_driver_version", return_value="550.00"),
            patch("app.utils.cuda_diagnostics._query_onnx_providers", return_value=["CPUExecutionProvider"]),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_arch_list", return_value=["sm_75", "sm_86"]),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce GTX 1080"),
            patch("torch.cuda.get_device_capability", return_value=(6, 1)),
            patch("torch.cuda.mem_get_info", return_value=(7 * 1024**3, 8 * 1024**3)),
            patch("torch.tensor") as mock_tensor,
        ):
            report = collect_cuda_diagnostics()

        mock_tensor.assert_not_called()
        self.assertEqual(report.status, "incompatible")
        self.assertFalse(report.devices[0].arch_compatible)
        self.assertIsNone(report.kernel_test_passed)


class CudaDiagnosticsUITests(unittest.TestCase):
    def setUp(self):
        self.app = _ensure_qapp()
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self._patch_settings = patch("app.models.settings.get_app_data_dir", return_value=self.data_dir)
        self._patch_paths = patch("app.utils.app_paths.get_app_data_dir", return_value=self.data_dir)
        self._patch_settings.start()
        self._patch_paths.start()

    def tearDown(self):
        self._patch_paths.stop()
        self._patch_settings.stop()
        self._tmp.cleanup()

    def test_cuda_dialog_displays_report_and_copies_to_clipboard(self):
        report = CudaDiagnosticsReport(
            status="working",
            headline="CUDA is available and working",
            summary="Detected NVIDIA GeForce RTX 4070.",
            torch_version="2.8.0+cu128",
            torch_cuda_version="12.8",
            cudnn_version="91002",
            cuda_available=True,
            devices=[
                GpuDeviceReport(
                    index=0,
                    name="NVIDIA GeForce RTX 4070",
                    compute_capability="sm_89",
                    arch_compatible=True,
                    free_gib=10.0,
                    total_gib=12.0,
                )
            ],
            kernel_test_passed=True,
            driver_version="572.16",
            onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            platform_info="Windows-11",
            textum_version="Version 0.9.0 (abc1234)",
        )
        host = QWidget()
        host.resize(1000, 700)
        self.addCleanup(host.deleteLater)

        dialog = CudaDiagnosticsDialog(report, parent=host)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.status_badge.text(), "Working")
        self.assertEqual(dialog.headline_label.text(), "CUDA is available and working")

        with patch.object(InfoBar, "success") as mock_success:
            dialog._copy_report()
        mock_success.assert_called_once()
        self.assertIn("NVIDIA GeForce RTX 4070", QApplication.clipboard().text())

    def test_settings_view_check_cuda_button_opens_diagnostics_dialog(self):
        settings_view = SettingsView()
        self.addCleanup(settings_view.deleteLater)
        self.assertIn("cuda_diagnostics", settings_view.cards)

        fake_report = CudaDiagnosticsReport(
            status="unavailable",
            headline="CUDA is not available (CPU mode)",
            summary="No usable NVIDIA CUDA GPU or driver was detected.",
            torch_version="2.8.0",
            torch_cuda_version=None,
            cudnn_version=None,
            cuda_available=False,
            platform_info="macOS",
            textum_version="Version 0.9.0 (abc1234)",
        )
        fake_dialog = MagicMock()
        with (
            patch("app.views.settings_view.collect_cuda_diagnostics", return_value=fake_report) as mock_collect,
            patch("app.views.settings_view.CudaDiagnosticsDialog", return_value=fake_dialog) as mock_dialog_cls,
        ):
            settings_view.check_cuda_btn.click()

        mock_collect.assert_called_once_with()
        mock_dialog_cls.assert_called_once_with(fake_report, parent=settings_view)
        fake_dialog.exec.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
