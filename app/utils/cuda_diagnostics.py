"""Safe, read-only CUDA and GPU diagnostics for Textum Settings."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import platform
import subprocess
import sys

from app.__version__ import get_version_display
from app.utils.gpu_resource_manager import cuda_fault_reason, report_cuda_fault

logger = logging.getLogger("CudaDiagnostics")


@dataclass(frozen=True)
class GpuDeviceReport:
    index: int
    name: str
    compute_capability: str
    arch_compatible: bool
    free_gib: float | None = None
    total_gib: float | None = None


@dataclass(frozen=True)
class CudaDiagnosticsReport:
    status: str
    headline: str
    summary: str
    torch_version: str
    torch_cuda_version: str | None
    cudnn_version: str | None
    cuda_available: bool
    compiled_arches: list[str] = field(default_factory=list)
    devices: list[GpuDeviceReport] = field(default_factory=list)
    kernel_test_passed: bool | None = None
    kernel_test_error: str | None = None
    driver_version: str | None = None
    onnx_providers: list[str] = field(default_factory=list)
    cuda_fault: str | None = None
    platform_info: str = ""
    textum_version: str = ""

    def format_report_text(self) -> str:
        """Render a plain-text diagnostic report suitable for pasting into bug reports."""
        lines = [
            "Textum NVIDIA CUDA & GPU Diagnostics",
            f"Status: {self.headline}",
            f"Summary: {self.summary}",
            "",
            f"Textum: {self.textum_version}",
            f"OS: {self.platform_info}",
            f"PyTorch: {self.torch_version}",
            f"PyTorch CUDA build: {self.torch_cuda_version or 'CPU-only (none)'}",
            f"cuDNN: {self.cudnn_version or 'Unavailable'}",
            f"NVIDIA driver: {self.driver_version or 'Not detected'}",
            f"CUDA available: {'Yes' if self.cuda_available else 'No'}",
        ]

        if self.compiled_arches:
            lines.append(f"Compiled CUDA architectures: {', '.join(self.compiled_arches)}")

        if self.devices:
            lines.append("")
            lines.append(f"Detected GPU(s): {len(self.devices)}")
            for dev in self.devices:
                vram = (
                    f"{dev.free_gib:.2f} GiB free / {dev.total_gib:.2f} GiB total"
                    if dev.free_gib is not None and dev.total_gib is not None
                    else "VRAM unknown"
                )
                compat = "compatible" if dev.arch_compatible else "incompatible with this PyTorch build"
                lines.append(
                    f"  GPU {dev.index}: {dev.name} ({dev.compute_capability}, {compat}, {vram})"
                )
        else:
            lines.append("Detected GPU(s): None")

        if self.kernel_test_passed is True:
            lines.append("Live CUDA kernel test: Passed")
        elif self.kernel_test_passed is False:
            lines.append(f"Live CUDA kernel test: Failed ({self.kernel_test_error or 'unknown error'})")
        else:
            lines.append("Live CUDA kernel test: Skipped")

        if self.onnx_providers:
            lines.append(f"ONNX Runtime providers: {', '.join(self.onnx_providers)}")
        else:
            lines.append("ONNX Runtime providers: Unavailable")

        if self.cuda_fault:
            lines.append(f"Process CUDA fault latch: {self.cuda_fault}")

        env_keys = (
            "CUDA_VISIBLE_DEVICES",
            "CUDA_LAUNCH_BLOCKING",
            "CUDA_DEVICE_ORDER",
            "PYTORCH_CUDA_ALLOC_CONF",
        )
        env_entries = [f"{k}={os.environ[k]}" for k in env_keys if k in os.environ]
        if env_entries:
            lines.append(f"CUDA env: {', '.join(env_entries)}")

        return "\n".join(lines)


def _is_arch_compatible(major: int, minor: int, supported: list[str]) -> bool:
    if not supported:
        return False
    return any(f"sm_{major}{compiled_minor}" in supported for compiled_minor in range(minor + 1))


def _query_nvidia_driver_version() -> str | None:
    """Best-effort query of NVIDIA driver version via nvidia-smi without flashing a console."""
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "timeout": 2.0,
        "check": False,
    }
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    first_line = next((line.strip() for line in proc.stdout.splitlines() if line.strip()), "")
    return first_line or None


def _query_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        return [str(p) for p in providers] if providers else []
    except Exception:
        return []


def collect_cuda_diagnostics(*, run_kernel_test: bool = True) -> CudaDiagnosticsReport:
    """Inspect PyTorch, CUDA, GPU devices, NVIDIA driver, and ONNX Runtime safely."""
    import torch

    textum_version = get_version_display()
    platform_info = platform.platform()
    torch_version = str(getattr(torch, "__version__", "unknown"))
    torch_cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
    torch_cuda_version = str(torch_cuda_version) if torch_cuda_version else None

    cudnn_version: str | None = None
    try:
        raw_cudnn = torch.backends.cudnn.version()
        if raw_cudnn is not None:
            cudnn_version = str(raw_cudnn)
    except Exception:
        cudnn_version = None

    driver_version = _query_nvidia_driver_version()
    onnx_providers = _query_onnx_providers()

    fault = cuda_fault_reason()
    if fault is not None:
        return CudaDiagnosticsReport(
            status="poisoned",
            headline="CUDA disabled until app restart",
            summary="A previous GPU fault latched Textum into CPU mode for this session. Restart Textum to re-enable CUDA.",
            torch_version=torch_version,
            torch_cuda_version=torch_cuda_version,
            cudnn_version=cudnn_version,
            cuda_available=False,
            driver_version=driver_version,
            onnx_providers=onnx_providers,
            cuda_fault=fault,
            platform_info=platform_info,
            textum_version=textum_version,
        )

    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        report_cuda_fault(exc)
        logger.warning("Failed to query torch.cuda.is_available(): %s", exc)
        return CudaDiagnosticsReport(
            status="error",
            headline="Could not query CUDA",
            summary=f"PyTorch raised an error while checking CUDA availability: {exc}",
            torch_version=torch_version,
            torch_cuda_version=torch_cuda_version,
            cudnn_version=cudnn_version,
            cuda_available=False,
            kernel_test_passed=False,
            kernel_test_error=str(exc),
            driver_version=driver_version,
            onnx_providers=onnx_providers,
            cuda_fault=cuda_fault_reason(),
            platform_info=platform_info,
            textum_version=textum_version,
        )

    compiled_arches: list[str] = []
    try:
        compiled_arches = [str(a) for a in torch.cuda.get_arch_list()]
    except Exception:
        compiled_arches = []

    if not cuda_available:
        if torch_cuda_version is None:
            summary = "This PyTorch installation is a CPU-only build. OCR will run on CPU."
        elif driver_version:
            summary = f"NVIDIA driver {driver_version} was detected, but PyTorch CUDA ({torch_cuda_version}) is unavailable. OCR will run on CPU."
        else:
            summary = "No usable NVIDIA CUDA GPU or driver was detected. OCR will run on CPU."
        return CudaDiagnosticsReport(
            status="unavailable",
            headline="CUDA is not available (CPU mode)",
            summary=summary,
            torch_version=torch_version,
            torch_cuda_version=torch_cuda_version,
            cudnn_version=cudnn_version,
            cuda_available=False,
            compiled_arches=compiled_arches,
            driver_version=driver_version,
            onnx_providers=onnx_providers,
            platform_info=platform_info,
            textum_version=textum_version,
        )

    devices: list[GpuDeviceReport] = []
    try:
        device_count = int(torch.cuda.device_count())
    except Exception:
        device_count = 0

    for idx in range(device_count):
        try:
            name = str(torch.cuda.get_device_name(idx))
        except Exception:
            name = f"CUDA Device {idx}"
        try:
            major, minor = torch.cuda.get_device_capability(idx)
            capability = f"sm_{major}{minor}"
            compatible = _is_arch_compatible(major, minor, compiled_arches)
        except Exception:
            capability = "unknown"
            compatible = False
        free_gib: float | None = None
        total_gib: float | None = None
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            if total_bytes > 0:
                free_gib = free_bytes / (1024**3)
                total_gib = total_bytes / (1024**3)
        except Exception:
            pass
        devices.append(
            GpuDeviceReport(
                index=idx,
                name=name,
                compute_capability=capability,
                arch_compatible=compatible,
                free_gib=free_gib,
                total_gib=total_gib,
            )
        )

    has_compatible_gpu = any(dev.arch_compatible for dev in devices) if devices else True
    if devices and not has_compatible_gpu:
        return CudaDiagnosticsReport(
            status="incompatible",
            headline="GPU architecture is incompatible with this PyTorch build",
            summary="A CUDA GPU was detected, but its compute capability is not supported by the bundled PyTorch CUDA build. OCR will fall back to CPU.",
            torch_version=torch_version,
            torch_cuda_version=torch_cuda_version,
            cudnn_version=cudnn_version,
            cuda_available=True,
            compiled_arches=compiled_arches,
            devices=devices,
            kernel_test_passed=None,
            driver_version=driver_version,
            onnx_providers=onnx_providers,
            platform_info=platform_info,
            textum_version=textum_version,
        )

    kernel_test_passed: bool | None = None
    kernel_test_error: str | None = None
    if run_kernel_test:
        tensor = None
        try:
            tensor = torch.tensor([1.0, 2.0], device="cuda")
            result_val = float((tensor * 2.0).sum().item())
            kernel_test_passed = abs(result_val - 6.0) < 1e-4
            if not kernel_test_passed:
                kernel_test_error = f"Unexpected tensor result: {result_val}"
        except Exception as exc:
            report_cuda_fault(exc)
            kernel_test_passed = False
            kernel_test_error = str(exc)
            logger.warning("Live CUDA kernel smoke test failed: %s", exc)
        finally:
            if tensor is not None:
                del tensor

    if kernel_test_passed is False:
        return CudaDiagnosticsReport(
            status="error",
            headline="CUDA detected, but live GPU test failed",
            summary=f"PyTorch detected a CUDA GPU, but running a test tensor operation failed: {kernel_test_error}",
            torch_version=torch_version,
            torch_cuda_version=torch_cuda_version,
            cudnn_version=cudnn_version,
            cuda_available=True,
            compiled_arches=compiled_arches,
            devices=devices,
            kernel_test_passed=False,
            kernel_test_error=kernel_test_error,
            driver_version=driver_version,
            onnx_providers=onnx_providers,
            cuda_fault=cuda_fault_reason(),
            platform_info=platform_info,
            textum_version=textum_version,
        )

    primary = devices[0] if devices else None
    if primary is not None:
        vram_note = f" ({primary.free_gib:.1f} / {primary.total_gib:.1f} GiB VRAM free)" if primary.free_gib is not None and primary.total_gib is not None else ""
        summary = f"Detected {primary.name}{vram_note}. Textum can accelerate OCR on this GPU."
    else:
        summary = "CUDA is available and passed the live GPU test."

    return CudaDiagnosticsReport(
        status="working",
        headline="CUDA is available and working",
        summary=summary,
        torch_version=torch_version,
        torch_cuda_version=torch_cuda_version,
        cudnn_version=cudnn_version,
        cuda_available=True,
        compiled_arches=compiled_arches,
        devices=devices,
        kernel_test_passed=kernel_test_passed,
        driver_version=driver_version,
        onnx_providers=onnx_providers,
        platform_info=platform_info,
        textum_version=textum_version,
    )
