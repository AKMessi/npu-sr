"""Bounded console progress with measured FPS, ETA, and live hardware telemetry."""

import sys
from time import perf_counter
from typing import TextIO


def _format_eta(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "--"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class VideoProgress:
    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream or sys.stderr
        self.started: float | None = None
        self.last_print: float | None = None
        self.total: int | None = None
        self.fps: float | None = None
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._last_line_len = 0
        self._accelerators: dict[str, float] = {}
        self._rss_mib: float | None = None

    def initialize(self, report: dict) -> None:
        from fractions import Fraction

        self.total = report["source_frames"]
        self.fps = float(Fraction(report["input"]["frame_rate"]))
        self.started = perf_counter()
        self.last_print = self.started
        properties = report["input"]
        w, h = properties["resolution"]
        ow, oh = report["output_resolution"]
        print(
            f"Input: {w} × {h} @ {properties['frame_rate']} FPS, "
            f"{properties['duration_seconds']:.1f} s, {properties['codec']}",
            file=self.stream,
        )
        print(f"Output: {ow} × {oh}, {report['codec'].upper()}", file=self.stream)
        print(f"Enhancement: {report['model']} / {report['backend']}", file=self.stream)
        for kind, evidence in report["codec_evidence"].items():
            print(f"{kind.title()}: {evidence['method']}", file=self.stream)

    def update_telemetry(
        self, accelerators: dict[str, float], rss_bytes: int | None = None
    ) -> None:
        if accelerators:
            self._accelerators = dict(accelerators)
        if rss_bytes is not None and rss_bytes > 0:
            self._rss_mib = rss_bytes / (1024 * 1024)

    def _telemetry_suffix(self) -> str:
        parts: list[str] = []
        if "npu_percent" in self._accelerators:
            parts.append(f"NPU {self._accelerators['npu_percent']:.0f}%")
        if self._accelerators.get("decode_percent", 0) > 0:
            parts.append(f"Dec {self._accelerators['decode_percent']:.0f}%")
        if self._accelerators.get("encode_percent", 0) > 0:
            parts.append(f"Enc {self._accelerators['encode_percent']:.0f}%")
        if self._rss_mib is not None:
            parts.append(f"RAM {self._rss_mib:.0f} MiB")
        return (" | " + " · ".join(parts)) if parts else ""

    def __call__(self, frames: int) -> None:
        now = perf_counter()
        if self.started is None:
            self.started = now
        interval = 0.25 if self._is_tty else 2.0
        is_final = self.total is not None and frames == self.total
        if self.last_print is not None and now - self.last_print < interval and not is_final:
            return
        elapsed = now - self.started
        if elapsed <= 0:
            return
        self.last_print = now
        rate = frames / elapsed
        if self.total:
            pct = frames / self.total
            amount = f"{frames} / {self.total} ({pct:.0%})"
            eta = f", ETA {_format_eta((self.total - frames) / rate)}" if rate > 0 else ""
        else:
            amount, eta = str(frames), ""
        factor = f", {self.fps / rate:.2f}× RT" if self.fps and rate else ""
        line = (
            f"Progress: {amount} frames, {rate:.1f} FPS submitted"
            f"{factor}{eta}{self._telemetry_suffix()}"
        )
        if self._is_tty:
            pad = " " * max(0, self._last_line_len - len(line))
            self._last_line_len = len(line)
            end = "\n" if is_final else ""
            print(f"\r{line}{pad}", end=end, file=self.stream, flush=True)
        else:
            print(line, file=self.stream, flush=True)
