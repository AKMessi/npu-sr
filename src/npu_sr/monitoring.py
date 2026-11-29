"""OS process, power-scheme, and native Windows PDH hardware accelerator telemetry."""

import ctypes
import re
import subprocess
import sys

_POWER_SCHEMES = {
    "381b4222-f694-41f0-9685-ff5bb260df2e": "Balanced",
    "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "High performance",
    "a1841308-3541-4fab-bc81-f71556f20b4a": "Power saver",
}


def public_power_scheme(text: str) -> str:
    """Do not serialize a user's custom plan name or GUID into benchmarks."""
    match = re.search(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", text.lower())
    return _POWER_SCHEMES.get(match.group(), "custom") if match else "unknown"


def _active_power_scheme_native() -> str | None:
    """Read active Windows power scheme GUID via powrprof.dll (<2 ms, no subprocess)."""

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    try:
        powrprof = ctypes.WinDLL("powrprof")
        kernel32 = ctypes.WinDLL("kernel32")
        powrprof.PowerGetActiveScheme.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        powrprof.PowerGetActiveScheme.restype = ctypes.c_uint32
        kernel32.LocalFree.argtypes = [ctypes.c_void_p]
        ptr = ctypes.c_void_p()
        if powrprof.PowerGetActiveScheme(None, ctypes.byref(ptr)) != 0 or not ptr.value:
            return None
        try:
            guid = ctypes.cast(ptr, ctypes.POINTER(GUID)).contents
            tail = bytes(guid.Data4)
            text = (
                f"{guid.Data1:08x}-{guid.Data2:04x}-{guid.Data3:04x}-"
                f"{tail[:2].hex()}-{tail[2:].hex()}"
            )
            return _POWER_SCHEMES.get(text, "custom")
        finally:
            kernel32.LocalFree(ptr)
    except OSError:
        return None


def memory_usage(pid: int | None = None) -> dict[str, int | float]:
    """Windows working set and cumulative process peak; not per-model allocation."""
    if sys.platform != "win32":
        return {}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = (
        kernel.OpenProcess(0x1000, False, pid) if pid is not None else kernel.GetCurrentProcess()
    )
    if not handle:
        return {}
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    result = {}
    try:
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            result.update(
                working_set_bytes=counters.WorkingSetSize,
                peak_process_working_set_bytes=counters.PeakWorkingSetSize,
            )
        times = [ctypes.c_ulonglong() for _ in range(4)]
        kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
        if kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            result["cpu_seconds"] = (times[2].value + times[3].value) / 10_000_000
        return result
    finally:
        if pid is not None:
            kernel.CloseHandle(handle)


def power_state() -> dict[str, str | int | None]:
    if sys.platform != "win32":
        return {"ac_line": "unknown", "active_power_scheme": "unknown", "battery_percent": None}

    class Status(ctypes.Structure):
        _fields_ = [
            ("ac", ctypes.c_ubyte),
            ("flags", ctypes.c_ubyte),
            ("percent", ctypes.c_ubyte),
            ("saver", ctypes.c_ubyte),
            ("life", ctypes.c_ulong),
            ("full_life", ctypes.c_ulong),
        ]

    status = Status()
    ac = "unknown"
    known = bool(ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(status)))
    if known:
        ac = {0: "battery", 1: "plugged in"}.get(status.ac, "unknown")
    scheme = _active_power_scheme_native()
    if scheme is None:
        try:
            completed = subprocess.run(
                ["powercfg", "/getactivescheme"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            scheme = public_power_scheme(completed.stdout)
        except (OSError, subprocess.SubprocessError):
            scheme = "unknown"
    return {
        "ac_line": ac,
        "active_power_scheme": scheme,
        "battery_percent": status.percent if known and status.percent != 255 else None,
        "energy_saver": bool(status.saver) if known else None,
    }


class AcceleratorTelemetry:
    """Zero-subprocess Windows PDH hardware utilization sampler (NPU, VideoDecode, VideoEncode).

    Uses native Windows Performance Data Helper (pdh.dll) on `\\GPU Engine(*)\\Utilization
    Percentage` (~0.8 ms per poll). Safely becomes a no-op on non-Windows platforms or if
    counters are unavailable.
    """

    def __init__(self) -> None:
        self._pdh = None
        self._query = None
        self._counter = None
        self._item_type = None
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh")

            class _FmtVal(ctypes.Structure):
                _fields_ = [("CStatus", ctypes.c_uint32), ("doubleValue", ctypes.c_double)]

            class _FmtItem(ctypes.Structure):
                _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _FmtVal)]

            pdh.PdhOpenQueryW.argtypes = [
                ctypes.c_wchar_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            query = ctypes.c_void_p()
            counter = ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
                return
            if (
                pdh.PdhAddEnglishCounterW(
                    query, r"\GPU Engine(*)\Utilization Percentage", 0, ctypes.byref(counter)
                )
                != 0
            ):
                pdh.PdhCloseQuery(query)
                return
            pdh.PdhCollectQueryData(query)
            self._pdh = pdh
            self._query = query
            self._counter = counter
            self._item_type = _FmtItem
        except OSError:
            self.close()

    def sample(
        self,
        python_pid: int | None = None,
        decoder_pid: int | None = None,
        encoder_pid: int | None = None,
    ) -> dict[str, float]:
        """Collect current per-engine utilization percentages for the active pipeline."""
        if self._pdh is None or self._query is None or self._counter is None:
            return {}
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return {}
            buf_size = ctypes.c_uint32(0)
            count = ctypes.c_uint32(0)
            pdh_fmt_double = 0x00000200
            self._pdh.PdhGetFormattedCounterArrayW(
                self._counter, pdh_fmt_double, ctypes.byref(buf_size), ctypes.byref(count), None
            )
            if buf_size.value == 0:
                return {}
            buffer = (ctypes.c_ubyte * buf_size.value)()
            status = self._pdh.PdhGetFormattedCounterArrayW(
                self._counter,
                pdh_fmt_double,
                ctypes.byref(buf_size),
                ctypes.byref(count),
                buffer,
            )
            if status != 0:
                return {}
            items = ctypes.cast(buffer, ctypes.POINTER(self._item_type))
            npu_pid_tag = f"pid_{python_pid}_" if python_pid is not None else None
            dec_pid_tag = f"pid_{decoder_pid}_" if decoder_pid is not None else None
            enc_pid_tag = f"pid_{encoder_pid}_" if encoder_pid is not None else None
            npu = 0.0
            gpu = 0.0
            dec_pid_val = 0.0
            dec_sys_val = 0.0
            enc_pid_val = 0.0
            enc_sys_val = 0.0
            for idx in range(count.value):
                entry = items[idx]
                if entry.FmtValue.CStatus != 0:
                    continue
                val = float(entry.FmtValue.doubleValue)
                if val <= 0.0 or not entry.szName:
                    continue
                name = entry.szName.lower()
                if "engtype_compute" in name:
                    if npu_pid_tag and name.startswith(npu_pid_tag):
                        npu = max(npu, val)
                elif "engtype_3d" in name:
                    if npu_pid_tag and name.startswith(npu_pid_tag):
                        gpu = max(gpu, val)
                elif "engtype_videodecode" in name:
                    dec_sys_val = max(dec_sys_val, val)
                    if dec_pid_tag and name.startswith(dec_pid_tag):
                        dec_pid_val = max(dec_pid_val, val)
                elif "engtype_videoencode" in name:
                    enc_sys_val = max(enc_sys_val, val)
                    if enc_pid_tag and name.startswith(enc_pid_tag):
                        enc_pid_val = max(enc_pid_val, val)
            return {
                "npu_percent": min(round(npu, 1), 100.0),
                "decode_percent": min(round(dec_pid_val or dec_sys_val, 1), 100.0),
                "encode_percent": min(round(enc_pid_val or enc_sys_val, 1), 100.0),
                "gpu_percent": min(round(gpu, 1), 100.0),
            }
        except OSError:
            return {}

    def close(self) -> None:
        if self._pdh is not None and self._query is not None:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except OSError:
                pass
        self._pdh = None
        self._query = None
        self._counter = None
