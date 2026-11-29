"""Report real system facts and run the same strict proof used by NPU inference."""

import json
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import SRException
from .model import MODEL_NAME, validate_model
from .qnn import ensure_qnn, platform_problem
from .utils import load_ort, software_versions

_COMPUTE_ACCELERATOR_CLASS = (
    r"SYSTEM\CurrentControlSet\Control\Class\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}"
)


def _hardware_info_registry() -> dict[str, str]:
    """Read processor name and Hexagon NPU driver directly from Windows Registry (<1 ms)."""
    import winreg

    result: dict[str, str] = {"processor": "unknown", "npu_driver": "unknown"}
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if isinstance(value, str) and value.strip():
                result["processor"] = value.strip()
    except OSError:
        pass
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _COMPUTE_ACCELERATOR_CLASS) as class_key:
            index = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(class_key, index)
                except OSError:
                    break
                index += 1
                try:
                    with winreg.OpenKey(class_key, subkey_name) as subkey:
                        desc, _ = winreg.QueryValueEx(subkey, "DriverDesc")
                        if isinstance(desc, str) and (
                            "hexagon" in desc.lower() or "npu" in desc.lower()
                        ):
                            ver, _ = winreg.QueryValueEx(subkey, "DriverVersion")
                            if isinstance(ver, str) and ver.strip():
                                result["npu_driver"] = ver.strip()
                                break
                except OSError:
                    continue
    except OSError:
        pass
    return result


@lru_cache(maxsize=1)
def hardware_info() -> dict[str, Any]:
    result: dict[str, Any] = {"processor": "unknown", "npu_driver": "unknown"}
    if sys.platform != "win32":
        return result
    result.update(_hardware_info_registry())
    if result["processor"] != "unknown" and result["npu_driver"] != "unknown":
        return result
    command = (
        "$cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
        "$npu=Get-CimInstance Win32_PnPSignedDriver | "
        "Where-Object DeviceName -Match 'Hexagon.*NPU' | Select-Object -First 1; "
        "@{processor=$cpu; npu_driver=$npu.DriverVersion} | ConvertTo-Json -Compress"
    )
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        fallback = json.loads(completed.stdout)
        for key in ("processor", "npu_driver"):
            if result[key] == "unknown" and fallback.get(key):
                result[key] = fallback[key]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return result


def diagnose(
    path: Path,
    verbose: bool = False,
    *,
    video: bool = False,
    ffmpeg: Path | None = None,
    gpu: bool = False,
    npu: bool = True,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "os": platform.system(),
        "architecture": platform.machine(),
        "windows_build": sys.getwindowsversion().build if sys.platform == "win32" else None,
        **hardware_info(),
        "software_versions": software_versions(),
        "model": MODEL_NAME,
        "model_status": "missing",
        "windows_ml": "unavailable",
        "qnn_status": "unavailable",
        "cpu_backend": "unavailable",
        "errors": [],
        "ready": False,
    }
    try:
        ort = load_ort()
        report["ort_version"] = ort.__version__
        report["ort_providers"] = ort.get_available_providers()
        report["cpu_backend"] = (
            "available" if "CPUExecutionProvider" in report["ort_providers"] else "unavailable"
        )
    except SRException as exc:
        report["errors"].append(str(exc))
    try:
        manifest = validate_model(path)
        report["model"] = manifest["name"]
        report["model_status"] = "ready"
    except SRException as exc:
        report["errors"].append(str(exc))
    if not npu:
        report["qnn_status"] = "not requested"
    elif problem := platform_problem():
        report["errors"].append(problem)
    else:
        try:
            ensure_qnn()
            report["windows_ml"] = "available"
            report["qnn_status"] = "registered (inference not yet verified)"
            if report["model_status"] == "ready":
                from .runtime import Runtime

                runtime = Runtime(path, "npu", verbose)
                report["qnn_status"] = "ready (strict inference and ORT profile verified)"
                report["evidence"] = runtime.evidence
                report["startup_ms"] = runtime.startup_ms
                report["ready"] = True
        except SRException as exc:
            report["errors"].append(str(exc))
    from .capabilities import gpu_capability, model_inventory, video_capabilities

    report["models"] = model_inventory()
    if video:
        report["video"] = video_capabilities(ffmpeg)
    if gpu:
        report["gpu"] = (
            gpu_capability(path, verbose)
            if report["model_status"] == "ready"
            else {"status": "not proven", "reason": "model missing or invalid"}
        )
    return report
