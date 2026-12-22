"""FFmpeg tools, bounded stderr capture, and executed hardware codec checks."""

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

from .errors import SRException


def tool_path(explicit: Path | None = None) -> Path:
    """Prefer an explicit tool, then configured tool, cached native build, PATH."""
    configured = explicit or os.environ.get("NPU_SR_FFMPEG")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise SRException("FFmpeg executable missing. Supply --ffmpeg or NPU_SR_FFMPEG.")
        return path.resolve()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "npu-sr" / "tools"
        cached = sorted(root.glob("ffmpeg-*/extracted/*/bin/ffmpeg.exe"))
        architecture = "arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "x64"
        cached = [
            path
            for path in cached
            if f"ffmpeg-{architecture}-" in str(path.parent.parent.parent.parent.name)
        ]
        for candidate in reversed(cached):
            try:
                ready = json.loads((candidate.parents[3] / "ready.json").read_text())
                with candidate.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if ready["executable"] == candidate.name and ready["sha256"] == digest:
                    return candidate
            except (OSError, ValueError, KeyError, TypeError):
                continue
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    raise SRException("FFmpeg unavailable. See docs/ffmpeg.md or supply --ffmpeg.")


def run_tool(
    arguments: list[str], timeout: float = 60, cwd: Path | None = None
) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            arguments, capture_output=True, timeout=timeout, check=False, cwd=cwd
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SRException(f"Video tool failed: {exc}") from exc
    if result.returncode:
        lines = result.stderr.decode("utf-8", errors="replace").splitlines()
        failures = [
            line
            for line in lines
            if re.search(r"failed|error|invalid|could not", line, re.I)
            and "0 decode errors" not in line
        ]
        raise SRException("Video tool failed: " + "\n".join(failures[-6:] + lines[-2:]))
    return result


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    duration: float
    frames: int | None
    audio: bool
    codec: str
    color_range: str = "unknown"
    color_space: str = "unknown"
    video_start: float = 0.0
    format_start: float = 0.0
    audio_start: float | None = None
    audio_codec: str | None = None
    audio_channels: int | None = None
    color_primaries: str = "unknown"
    color_transfer: str = "unknown"
    sample_aspect_ratio: str = "1:1"
    rotation: int = 0
    audio_streams: int = 0
    subtitle_streams: int = 0
    has_chapters: bool = False
    pix_fmt: str = "unknown"
    is_hdr: bool = False
    is_vfr: bool = False

    @property
    def frame_bytes(self) -> int:
        return self.width * self.height * 3

    def bytes_for(self, pixel_format: str) -> int:
        if pixel_format == "rgb24":
            return self.frame_bytes
        if pixel_format == "nv12":
            return self.width * self.height * 3 // 2
        raise SRException("Frame format must be rgb24 or nv12.")

    def public(self) -> dict:
        return {
            "resolution": [self.width, self.height],
            "frame_rate": str(self.fps),
            "duration_seconds": self.duration,
            "reported_frames": self.frames,
            "audio": self.audio,
            "audio_streams": self.audio_streams,
            "subtitle_streams": self.subtitle_streams,
            "has_chapters": self.has_chapters,
            "codec": self.codec,
            "pix_fmt": self.pix_fmt,
            "color_range": self.color_range,
            "color_space": self.color_space,
            "color_primaries": self.color_primaries,
            "color_transfer": self.color_transfer,
            "sample_aspect_ratio": self.sample_aspect_ratio,
            "rotation": self.rotation,
            "is_hdr": self.is_hdr,
            "is_vfr": self.is_vfr,
            "video_start_seconds": self.video_start,
            "format_start_seconds": self.format_start,
            "audio_start_seconds": self.audio_start,
            "audio_codec": self.audio_codec,
            "audio_channels": self.audio_channels,
        }


_STANDARD_FPS: tuple[Fraction, ...] = (
    Fraction(24000, 1001),
    Fraction(24),
    Fraction(25),
    Fraction(30000, 1001),
    Fraction(30),
    Fraction(48),
    Fraction(50),
    Fraction(60000, 1001),
    Fraction(60),
    Fraction(120000, 1001),
    Fraction(120),
)


def _choose_cfr_fps(avg: Fraction, nominal: Fraction) -> Fraction:
    """Pick a clean CFR target framerate for --allow-vfr (MP4 & Media Foundation safe)."""
    # Prefer nominal rate only when it closely matches avg (e.g. phone VFR 59.75 -> 60000/1001).
    # MPEG-1/2 VCD/DVD streams often report field rate (50/1) as nominal while coded avg is 25/1.
    if (
        0 < nominal <= 240
        and nominal.denominator <= 1001
        and 0.95 <= float(nominal) / float(avg) <= 1.05
    ):
        return nominal
    if 0 < avg <= 240 and avg.denominator <= 1001:
        return avg
    avg_f = float(avg)
    nearest = min(_STANDARD_FPS, key=lambda rate: abs(float(rate) - avg_f))
    if abs(float(nearest) - avg_f) / avg_f <= 0.03:
        return nearest
    return Fraction(max(1, min(240, round(avg_f))), 1)


def _extract_rotation(video: dict) -> int:
    for side in video.get("side_data_list", []):
        if "rotation" in side and side["rotation"]:
            try:
                return int(round(float(side["rotation"]))) % 360
            except (TypeError, ValueError):
                return 90
    raw_tag = video.get("tags", {}).get("rotate", "0")
    if raw_tag and raw_tag != "0":
        try:
            return int(round(float(raw_tag))) % 360
        except (TypeError, ValueError):
            return 90
    return 0


def _parse_tag_duration(value: object) -> float | None:
    """Parse an HH:MM:SS(.frac) Matroska stream DURATION tag into seconds."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(\d+):(\d+):(\d+(?:\.\d+)?)", value.strip())
    if not match:
        return None
    hours, minutes, seconds = int(match.group(1)), int(match.group(2)), float(match.group(3))
    total = hours * 3600 + minutes * 60 + seconds
    return total if math.isfinite(total) and total > 0 else None


def _stream_duration(video: dict, fmt: dict) -> float:
    """Resolve video stream duration without letting a longer MKV audio track mask it."""
    raw = video.get("duration")
    if raw is not None and raw != "N/A":
        return float(raw)
    tags = video.get("tags")
    if isinstance(tags, dict):
        for key, value in tags.items():
            if isinstance(key, str) and key.lower() == "duration":
                if (parsed := _parse_tag_duration(value)) is not None:
                    return parsed
        for key, value in tags.items():
            if isinstance(key, str) and key.lower().startswith("duration-"):
                if (parsed := _parse_tag_duration(value)) is not None:
                    return parsed
    return float(fmt.get("duration", 0))


def probe(
    path: Path,
    ffmpeg: Path,
    count_frames: bool = False,
    *,
    auto_rotate: bool = False,
    preserve_sar: bool = False,
    allow_vfr: bool = False,
    hdr_to_sdr: bool = False,
) -> VideoInfo:
    ffprobe = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if not ffprobe.is_file():
        raise SRException("ffprobe is missing beside FFmpeg.")
    arguments = [
        str(ffprobe),
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-show_chapters",
        "-of",
        "json",
    ]
    if count_frames:
        arguments.append("-count_frames")
    result = run_tool([*arguments, str(path.resolve())], timeout=300)
    try:
        data = json.loads(result.stdout)
        streams = data["streams"]
        video = next(s for s in streams if s["codec_type"] == "video")
        fps = Fraction(video["avg_frame_rate"])
        nominal = Fraction(video["r_frame_rate"])
        duration = _stream_duration(video, data["format"])
        width, height = int(video["width"]), int(video["height"])
        format_start = float(data["format"].get("start_time", 0))
        video_start = float(video.get("start_time", format_start))
        audio_list = [s for s in streams if s["codec_type"] == "audio"]
        audio = audio_list[0] if audio_list else None
        subtitle_count = sum(1 for s in streams if s["codec_type"] == "subtitle")
        has_chapters = bool(data.get("chapters"))
        audio_start = float(audio.get("start_time", format_start)) if audio else None
        channels = int(audio["channels"]) if audio and "channels" in audio else None
        count = video.get("nb_read_frames" if count_frames else "nb_frames")
        frames = int(count) if count and count != "N/A" else None
    except (ValueError, TypeError, KeyError, StopIteration, ZeroDivisionError) as exc:
        raise SRException("Input is not a supported timed video stream.") from exc
    if not all(
        math.isfinite(v)
        for v in [duration, format_start, video_start] + ([audio_start] if audio else [])
    ):
        raise SRException("Video timing metadata must be finite.")
    is_vfr = fps != nominal
    if is_vfr and not allow_vfr:
        raise SRException(
            "Only constant-framerate video (1–240 FPS) is supported by default; "
            "pass --allow-vfr for variable-framerate inputs."
        )
    if not 0 < fps <= 240 or duration <= 0 or (frames is not None and frames <= 0):
        raise SRException("Only constant-framerate video (1–240 FPS) is supported.")
    if allow_vfr and (is_vfr or fps.denominator > 1001):
        fps = _choose_cfr_fps(fps, nominal)
        frames = max(1, round(duration * float(fps)))
    sar = video.get("sample_aspect_ratio", "1:1")
    if sar not in {"1:1", "N/A"} and not preserve_sar:
        raise SRException(
            "Anamorphic video (non-square SAR) requires --preserve-sar "
            "(or convert to square pixels first)."
        )
    rotation = _extract_rotation(video)
    if rotation and not auto_rotate:
        raise SRException("Rotated video requires --auto-rotate (or normalize orientation first).")
    if auto_rotate and rotation in {90, 270}:
        width, height = height, width
    if width <= 0 or height <= 0 or width * height > 16_000_000 or width % 2 or height % 2:
        raise SRException("Video needs positive even dimensions, at most 16 million pixels.")
    color_transfer = video.get("color_transfer", "unknown")
    is_hdr = color_transfer in {"smpte2084", "arib-std-b67"}
    if is_hdr and not hdr_to_sdr:
        raise SRException("HDR video requires --hdr-to-sdr (or convert to SDR explicitly first).")
    return VideoInfo(
        width,
        height,
        fps,
        duration,
        frames,
        audio is not None,
        video.get("codec_name", "unknown"),
        video.get("color_range", "unknown"),
        video.get("color_space", "unknown"),
        video_start,
        format_start,
        audio_start,
        audio.get("codec_name", "unknown") if audio else None,
        channels,
        video.get("color_primaries", "unknown"),
        color_transfer,
        sar if sar != "N/A" else "1:1",
        rotation,
        len(audio_list),
        subtitle_count,
        has_chapters,
        video.get("pix_fmt", "unknown"),
        is_hdr,
        is_vfr,
    )


def check_frame_times(times: Iterable[float], fps: Fraction) -> int:
    """Validate timestamp cadence without storing a video's timestamp list."""
    previous, count = None, 0
    interval = 1 / float(fps)
    for value in times:
        if not math.isfinite(value):
            raise SRException("Frame timestamps must be finite.")
        if previous is not None and abs(value - previous - interval) > max(0.0011, interval * 0.02):
            raise SRException("Variable or reordered frame timestamps are unsupported.")
        previous = value
        count += 1
    if not count:
        raise SRException("Input has no timed frames.")
    return count


def validate_cfr(source: Path, ffmpeg: Path, info: VideoInfo, timeout: float = 300) -> int:
    """Inspect actual input timestamps; average framerate alone cannot prove CFR."""
    ffprobe = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    child = subprocess.Popen(
        [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "default=nw=1:nk=1",
            str(source.resolve()),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    expired = threading.Event()

    def terminate() -> None:
        expired.set()
        if child.poll() is None:
            try:
                child.kill()
            except OSError:
                pass

    timer = threading.Timer(timeout, terminate)
    try:
        timer.start()
        assert child.stdout is not None

        def times():
            for line in iter(lambda: child.stdout.readline(129), b""):
                if len(line) > 128:
                    raise SRException("Frame timestamp exceeded bounded metadata size.")
                if line.strip():
                    yield float(line)

        count = check_frame_times(times(), info.fps)
        if child.wait(timeout=10) or expired.is_set():
            raise SRException("Input timestamp inspection failed.")
        return count
    except ValueError as exc:
        raise SRException("Video contains missing or malformed frame timestamps.") from exc
    finally:
        timer.cancel()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        if child.stdout:
            child.stdout.close()


_RGB_SWS_FLAGS = "lanczos+accurate_rnd+full_chroma_int+full_chroma_inp"

_SWS_MATRIX_MAP = {
    "bt709": "bt709",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
    "bt2020nc": "bt2020",
    "bt2020ncl": "bt2020",
    "fcc": "fcc",
    "smpte240m": "smpte240m",
}


def _swscale_matrix(color_space: str) -> str | None:
    """Map an ffprobe colorspace string to its explicit libswscale matrix option."""
    return _SWS_MATRIX_MAP.get(color_space)


def decode_args(
    source: Path,
    hardware: bool,
    frames: int | None = None,
    pixel_format: str = "rgb24",
    *,
    rotation: int = 0,
    vfr_fps: Fraction | None = None,
    hdr_to_sdr: bool = False,
    color_space: str = "unknown",
    color_range: str = "unknown",
) -> list[str]:
    if pixel_format not in {"rgb24", "nv12"}:
        raise SRException("Frame format must be rgb24 or nv12.")
    args = ["-loglevel", "debug" if hardware else "error", "-noautorotate"]
    if hardware:
        args += ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"]
    args += ["-i", str(source.resolve()), "-map", "0:v:0", "-an", "-sn", "-dn"]
    filters: list[str] = []
    if hardware:
        # A software fallback cannot satisfy hwdownload's hardware-frame input contract.
        filters.append("hwdownload")
        filters.append("format=nv12")
    if rotation == 270:
        filters.append("transpose=1")
    elif rotation == 90:
        filters.append("transpose=2")
    elif rotation == 180:
        filters.append("hflip,vflip")
    if hdr_to_sdr:
        filters.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            f"tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format={pixel_format}"
        )
    elif pixel_format == "rgb24" and (
        color_space not in {"unknown", "reserved", ""} or color_range in {"tv", "pc"}
    ):
        sws_opts: list[str] = []
        if matrix := _swscale_matrix(color_space):
            sws_opts.append(f"in_color_matrix={matrix}")
        in_range = "full" if color_range == "pc" else "tv"
        sws_opts.extend([f"in_range={in_range}", "out_range=full", f"flags={_RGB_SWS_FLAGS}"])
        filters.append("scale=" + ":".join(sws_opts))
        filters.append("format=rgb24")
    elif hardware and pixel_format == "rgb24":
        filters.append("format=rgb24")
    if filters:
        args += ["-vf", ",".join(filters)]
    if frames is not None:
        args += ["-frames:v", str(frames)]
    fps_flags = (
        ["-fps_mode", "cfr", "-r", str(vfr_fps)] if vfr_fps else ["-fps_mode", "passthrough"]
    )
    return args + [*fps_flags, "-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"]


def software_av1_encoder(ffmpeg: Path) -> str:
    """Select a real software implementation included in this FFmpeg build."""
    listing = run_tool([str(ffmpeg), "-hide_banner", "-encoders"]).stdout.decode("utf-8", "replace")
    names = {line.split()[1] for line in listing.splitlines() if len(line.split()) >= 2}
    for name in ("libsvtav1", "libaom-av1"):
        if name in names:
            return name
    raise SRException("This FFmpeg build has neither libsvtav1 nor libaom-av1 for software AV1.")


def resolve_bitrate(
    bitrate: str, width: int, height: int, fps: float | Fraction, codec: str
) -> str:
    """Resolve explicit FFmpeg bitrate or resolution/fps/codec-aware 'auto' target."""
    if codec not in {"h264", "hevc", "av1"}:
        raise SRException(f"Unsupported output codec: {codec}")
    if bitrate.lower() != "auto":
        if not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+)?[kKmM]?", bitrate):
            raise SRException("Bitrate must be 'auto' or a positive FFmpeg rate such as 8M.")
        return bitrate
    if width <= 0 or height <= 0:
        raise SRException("Output dimensions must be positive for auto bitrate selection.")
    bpp_30, lo, hi = {
        "av1": (0.16, 4, 120),
        "hevc": (0.20, 5, 140),
        "h264": (0.28, 6, 160),
    }[codec]
    fps_val = max(float(fps), 1.0)
    fps_factor = min(max((fps_val / 30.0) ** 0.75, 0.5), 3.0)
    mbps = (width * height * 30.0 * fps_factor * bpp_30) / 1_000_000.0
    return f"{max(lo, min(hi, round(mbps)))}M"


def codec_args(
    codec: str,
    hardware: bool,
    bitrate: str,
    quality: int,
    software_av1: str = "libaom-av1",
    *,
    bit_depth: int = 8,
    scenario: str | None = "camera_record",
    encode_preset: str = "fast",
) -> list[str]:
    if codec not in {"h264", "hevc", "av1"}:
        raise SRException(f"Unsupported output codec: {codec}")
    if bit_depth not in {8, 10}:
        raise SRException("Bit depth must be 8 or 10.")
    if encode_preset not in {"fast", "medium", "slow"}:
        raise SRException("Encode preset must be fast, medium, or slow.")
    if not re.fullmatch(r"[1-9][0-9]*(?:\.[0-9]+)?[kKmM]?", bitrate):
        raise SRException("Bitrate must be a positive FFmpeg rate such as 8M.")
    if not 0 <= quality <= 51:
        raise SRException("Quality must be between 0 and 51 (lower is better, software only).")
    if bit_depth == 10:
        if hardware:
            raise SRException(
                "10-bit output requires --encode software with --codec hevc or av1 "
                "(Media Foundation hardware encoders are 8-bit only)."
            )
        if codec == "h264":
            raise SRException("10-bit output requires --codec hevc or av1.")
    if hardware:
        # Default vendor rate control dropped frames at scene cuts in local tests.
        # FFmpeg documents camera_record as CFR; output is still verified afterward.
        # Some QCOM MFT profiles (e.g. HEVC 4K60) reject camera_record while
        # accepting plain u_vbr; hardware_encode_probe selects a proven scenario.
        args = ["-c:v", codec + "_mf", "-hw_encoding", "1", "-rate_control", "u_vbr"]
        if scenario:
            args += ["-scenario", scenario]
        return args + ["-b:v", bitrate, "-pix_fmt", "nv12"]
    encoder = {"h264": "libx264", "hevc": "libx265", "av1": software_av1}[codec]
    if codec != "av1":
        x_preset = {"fast": "veryfast", "medium": "medium", "slow": "slow"}[encode_preset]
        extra = ["-preset", x_preset]
    elif software_av1 == "libsvtav1":
        svt_preset = {"fast": "10", "medium": "6", "slow": "4"}[encode_preset]
        extra = ["-preset", svt_preset]
    else:
        aom_cpu = {"fast": "8", "medium": "6", "slow": "4"}[encode_preset]
        extra = ["-cpu-used", aom_cpu, "-b:v", "0"]
    if bit_depth == 10:
        profile = ["-profile:v", "main10"] if codec == "hevc" else []
        return ["-c:v", encoder, "-crf", str(quality), *extra, *profile, "-pix_fmt", "yuv420p10le"]
    return ["-c:v", encoder, "-crf", str(quality), *extra, "-pix_fmt", "yuv420p"]


_MP4_INCOMPATIBLE_AUDIO = frozenset(
    {
        "pcm_mulaw",
        "pcm_alaw",
        "pcm_u8",
        "pcm_s16le",
        "pcm_s16be",
        "pcm_s24le",
        "pcm_s24be",
        "pcm_s32le",
        "pcm_s32be",
        "pcm_f32le",
        "pcm_f64le",
        "vorbis",
        "flac",
        "opus",
        "mp2",
    }
)

TARGET_RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
    "2160p": (3840, 2160),
}


def _parse_sar_ratio(sar: str | None) -> float:
    """Parse FFmpeg sample_aspect_ratio like '178:163' into a float ratio (default 1.0)."""
    if not sar or sar in {"1:1", "N/A", "unknown"}:
        return 1.0
    parts = sar.replace("/", ":").split(":")
    if len(parts) != 2:
        return 1.0
    try:
        num, den = int(parts[0]), int(parts[1])
        return num / den if num > 0 and den > 0 else 1.0
    except ValueError:
        return 1.0


def resolve_target_dimensions(
    target: str | None,
    base_width: int,
    base_height: int,
    *,
    pillarbox: bool = False,
    sar: str | None = None,
) -> tuple[int, int, tuple[int, int] | None]:
    """Compute aspect-ratio-preserving even target dimensions and optional pad canvas.

    When an anamorphic SAR (e.g. PAL VCD 178:163) is supplied with --target, scales to
    exact square-pixel (1:1 SAR) display proportions so every player renders true aspect ratio.
    """
    if target is None:
        if pillarbox:
            raise SRException("--pillarbox requires --target (e.g. --target 1080p).")
        return base_width, base_height, None
    key = target.strip().lower()
    if key in TARGET_RESOLUTION_PRESETS:
        box_w, box_h = TARGET_RESOLUTION_PRESETS[key]
    else:
        match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", key)
        if not match:
            raise SRException(
                f"Invalid --target '{target}'. Use 720p, 1080p, 1440p, 4k, or WxH (e.g. 1920x1080)."
            )
        box_w, box_h = int(match.group(1)), int(match.group(2))
        if box_w % 2 or box_h % 2 or box_w * box_h > 33_177_600:
            raise SRException("--target WxH dimensions must be even and at most 8K (7680x4320).")
    display_w = base_width * _parse_sar_ratio(sar)
    scale_fit = min(box_w / display_w, box_h / base_height)
    scaled_w = max(2, int(round((display_w * scale_fit) / 2.0)) * 2)
    scaled_h = max(2, int(round((base_height * scale_fit) / 2.0)) * 2)
    scaled_w = min(scaled_w, box_w)
    scaled_h = min(scaled_h, box_h)
    pad_box = (box_w, box_h) if pillarbox and (scaled_w != box_w or scaled_h != box_h) else None
    return scaled_w, scaled_h, pad_box


def resolve_audio_mode(audio: str, output_ext: str, source_codec: str | None) -> str:
    """Resolve user --audio setting to concrete mux mode: copy, all, aac, or none."""
    if audio not in {"copy", "all", "aac", "auto", "none"}:
        raise SRException(f"Unsupported audio mode: {audio}")
    if audio != "auto":
        return audio
    if output_ext.lower() == ".mp4" and source_codec:
        codec_l = source_codec.lower()
        if codec_l in _MP4_INCOMPATIBLE_AUDIO or codec_l.startswith(("pcm_", "adpcm_")):
            return "aac"
    return "copy"


def _color_flags(
    info: VideoInfo, *, hdr_to_sdr: bool = False, color_standard: str = "preserve"
) -> tuple[list[str], list[str]]:
    """Build FFmpeg color metadata flags and matching setparams filter tokens."""
    if color_standard not in {"preserve", "bt709"}:
        raise SRException("Color standard must be 'preserve' or 'bt709'.")
    if hdr_to_sdr or color_standard == "bt709":
        c_range, c_space, c_prim, c_trc = "tv", "bt709", "bt709", "bt709"
    else:
        c_range = info.color_range if info.color_range in {"tv", "pc"} else "tv"
        c_space = info.color_space
        c_prim = info.color_primaries
        c_trc = info.color_transfer
    flags = ["-color_range", c_range]
    setparams = [f"range={c_range}"]
    if c_space not in {"unknown", "reserved", ""}:
        flags += ["-colorspace", c_space]
        setparams.append(f"colorspace={c_space}")
    if c_prim not in {"unknown", "reserved", ""}:
        flags += ["-color_primaries", c_prim]
        setparams.append(f"color_primaries={c_prim}")
    if c_trc not in {"unknown", "reserved", ""}:
        flags += ["-color_trc", c_trc]
        setparams.append(f"color_trc={c_trc}")
    return flags, setparams


def encode_args(
    source: Path,
    output: Path,
    info: VideoInfo,
    scale: int,
    codec: str,
    hardware: bool,
    audio: str,
    bitrate: str,
    quality: int,
    pixel_format: str = "rgb24",
    software_av1: str = "libaom-av1",
    *,
    bit_depth: int = 8,
    subtitles: str = "none",
    keep_metadata: bool = False,
    preserve_sar: bool = False,
    hdr_to_sdr: bool = False,
    scenario: str | None = "camera_record",
    encode_preset: str = "fast",
    target_size: tuple[int, int] | None = None,
    pad_size: tuple[int, int] | None = None,
    color_standard: str = "preserve",
) -> list[str]:
    force_bt709 = hdr_to_sdr or color_standard == "bt709"
    color_flags, setparams_tokens = _color_flags(
        info, hdr_to_sdr=hdr_to_sdr, color_standard=color_standard
    )
    is_yuv_pipe = pixel_format in {"nv12", "yuv420p10le"}
    in_color_flags = (
        _color_flags(info, hdr_to_sdr=hdr_to_sdr, color_standard="preserve")[0]
        if is_yuv_pipe
        else []
    )
    has_known_color = len(setparams_tokens) > 1 or info.color_range == "pc" or force_bt709
    output_colors = color_flags if (is_yuv_pipe or has_known_color) else []
    raw_w, raw_h = info.width * scale, info.height * scale
    args = [
        "-loglevel",
        "verbose",
        "-thread_queue_size",
        "8",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pixel_format,
        "-video_size",
        f"{raw_w}x{raw_h}",
        "-framerate",
        str(info.fps),
        # Raw pipes carry no color metadata. Tag input as well as output to
        # prevent an unintended matrix conversion during filter negotiation.
        *in_color_flags,
        "-i",
        "pipe:0",
    ]
    ext = output.suffix.lower()
    eff_audio = resolve_audio_mode(audio, ext, info.audio_codec)
    has_audio = eff_audio in {"copy", "all", "aac"} and info.audio
    copy_subs = subtitles == "copy" and info.subtitle_streams > 0
    needs_source_input = has_audio or copy_subs or keep_metadata
    if needs_source_input:
        # The raw stream starts at the first decoded video frame, at zero.
        # FFmpeg otherwise subtracts the source container start from copied
        # audio. Compensate so leading audio is trimmed and delayed audio keeps
        # its original offset relative to that first video frame.
        if has_audio:
            args += ["-itsoffset", f"{info.format_start - info.video_start:.9f}"]
        args += ["-i", str(source.resolve()), "-map", "0:v:0"]
        if has_audio:
            if eff_audio == "aac":
                args += ["-map", "1:a:0", "-c:a", "aac", "-ar", "44100", "-b:a", "192k"]
            else:
                args += ["-map", "1:a?" if eff_audio == "all" else "1:a:0", "-c:a", "copy"]
        else:
            args += ["-an"]
        if copy_subs:
            args += ["-map", "1:s?", "-c:s", "copy"]
    else:
        args += ["-map", "0:v:0", "-an"]

    vf_parts: list[str] = []
    needs_resize = target_size is not None and target_size != (raw_w, raw_h)
    if pixel_format in {"rgb24", "rgb48le"}:
        # Raw RGB pipe carries no color metadata; explicitly select the exact target
        # YUV color matrix, range, and full-precision Lanczos chroma conversion before
        # tagging with setparams so libswscale never defaults to BT.601/bilinear.
        target_space = "bt709" if force_bt709 else info.color_space
        target_range = "full" if (not force_bt709 and info.color_range == "pc") else "tv"
        sws_opts: list[str] = []
        if needs_resize and target_size is not None:
            sws_opts.append(f"{target_size[0]}:{target_size[1]}")
        sws_opts.append("in_range=full")
        if matrix := _swscale_matrix(target_space):
            sws_opts.append(f"out_color_matrix={matrix}")
        sws_opts.extend([f"out_range={target_range}", f"flags={_RGB_SWS_FLAGS}"])
        target_fmt = "yuv420p10le" if bit_depth == 10 else ("nv12" if hardware else "yuv420p")
        vf_parts.append("scale=" + ":".join(sws_opts))
        vf_parts.append(f"format={target_fmt}")
    elif needs_resize and target_size is not None:
        vf_parts.append(f"scale={target_size[0]}:{target_size[1]}:flags={_RGB_SWS_FLAGS}")
    if pad_size is not None:
        cur_w, cur_h = target_size if target_size is not None else (raw_w, raw_h)
        pad_x = ((pad_size[0] - cur_w) // 2) & ~1
        pad_y = ((pad_size[1] - cur_h) // 2) & ~1
        vf_parts.append(f"pad={pad_size[0]}:{pad_size[1]}:{pad_x}:{pad_y}:black")
    if has_known_color:
        vf_parts.append("setparams=" + ":".join(setparams_tokens))
    if target_size is not None and info.sample_aspect_ratio not in {"1:1", "N/A", "unknown"}:
        # --target already baked anamorphic SAR into true square pixels; tag 1:1 explicitly.
        vf_parts.append("setsar=1")
    elif preserve_sar and info.sample_aspect_ratio not in {"1:1", "N/A", "unknown"}:
        vf_parts.append(f"setsar={info.sample_aspect_ratio.replace(':', '/')}")
    if vf_parts:
        args += ["-vf", ",".join(vf_parts)]

    metadata_flags = (
        ["-map_metadata", "1", "-map_chapters", "1"]
        if keep_metadata
        else ["-map_metadata", "-1", "-map_chapters", "-1"]
    )
    mov_flags: list[str] = []
    if ext == ".mp4":
        mov_flags = ["-movflags", "+faststart+write_colr" if has_known_color else "+faststart"]
    return (
        args
        + codec_args(
            codec,
            hardware,
            bitrate,
            quality,
            software_av1,
            bit_depth=bit_depth,
            scenario=scenario,
            encode_preset=encode_preset,
        )
        # Media Foundation supplies the AV1 sequence header in-band. Matroska
        # requires codec private data: extract it before muxing, without recoding.
        + (["-bsf:v", "extract_extradata"] if codec == "av1" and hardware and ext == ".mkv" else [])
        + output_colors
        + mov_flags
        + ["-fps_mode", "passthrough", *metadata_flags, str(output.resolve())]
    )


def hardware_decode_probe(ffmpeg: Path, source: Path) -> dict:
    # Capture only a few frames during initialization, never a whole video in RAM.
    result = run_tool([str(ffmpeg), "-hide_banner", "-nostdin", *decode_args(source, True, 3)])
    log = result.stderr.decode("utf-8", errors="replace")
    return decode_evidence(log, bool(result.stdout))


def decode_evidence(log: str, produced_frames: bool) -> dict:
    selected = "Format d3d11 chosen by get_format()" in log
    if not selected or not produced_frames:
        raise SRException("Strict hardware decode has no executed D3D11 frame evidence.")
    return {
        "method": "D3D11VA hardware",
        "hardware_format_selected": "d3d11",
        "explicit_hwdownload": True,
    }


def encode_evidence(log: str) -> dict:
    names = re.findall(r"MFT name: '([^']+)'", log)
    if not names:
        raise SRException(
            "Strict hardware encode did not identify an activated Media Foundation transform."
        )
    return {
        "method": "Media Foundation hardware",
        "forced_hardware_enumeration": True,
        "transform": names[-1],
    }


def hardware_encode_probe(
    ffmpeg: Path,
    info: VideoInfo,
    scale: int,
    codec: str,
    bitrate: str,
    container: str = ".mp4",
    *,
    out_size: tuple[int, int] | None = None,
) -> dict:
    if container not in {".mp4", ".mkv"}:
        raise SRException("Hardware encoder proof requires MP4 or MKV.")
    probe_w, probe_h = (
        out_size if out_size is not None else (info.width * scale, info.height * scale)
    )
    scenarios: tuple[str | None, ...] = (
        ("camera_record", None) if codec in {"hevc", "h264"} else ("camera_record",)
    )
    last_error: SRException | None = None
    with tempfile.TemporaryDirectory(prefix="npu-sr-encoder-proof-") as directory:
        for index, scenario in enumerate(scenarios):
            output = Path(directory) / f"proof_{index}{container}"
            try:
                result = run_tool(
                    [
                        str(ffmpeg),
                        "-hide_banner",
                        "-nostdin",
                        "-loglevel",
                        "verbose",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=size={probe_w}x{probe_h}:rate={info.fps}",
                        "-frames:v",
                        "3",
                        *codec_args(codec, True, bitrate, 20, scenario=scenario),
                        *(
                            ["-bsf:v", "extract_extradata"]
                            if codec == "av1" and container == ".mkv"
                            else []
                        ),
                        str(output),
                    ]
                )
            except SRException as exc:
                last_error = exc
                continue
            evidence = encode_evidence(result.stderr.decode("utf-8", errors="replace"))
            try:
                actual = probe(output, ffmpeg, count_frames=True)
            except SRException as exc:
                raise SRException(
                    "Hardware encoder output failed its format proof. "
                    "Try H.264/HEVC or software encode. " + str(exc)
                ) from exc
            if (
                (actual.width, actual.height) != (probe_w, probe_h)
                or actual.fps != info.fps
                or actual.frames != 3
            ):
                raise SRException(
                    "Hardware encoder changed requested dimensions, cadence or frame count. "
                    "Try H.264/HEVC or software encode."
                )
            return evidence | {
                "encoded_probe": actual.public(),
                "probe_frames": 3,
                "scenario": scenario,
            }
    assert last_error is not None
    raise last_error


class PipeProcess:
    """Drain diagnostics continuously, retaining bounded text and selected evidence."""

    def __init__(self, ffmpeg: Path, arguments: list[str], *, input_pipe: bool = False):
        try:
            self.process = subprocess.Popen(
                [str(ffmpeg), "-hide_banner", "-nostdin", "-nostats", "-y", *arguments],
                stdin=subprocess.PIPE if input_pipe else subprocess.DEVNULL,
                stdout=subprocess.DEVNULL if input_pipe else subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            raise SRException(f"Cannot start FFmpeg: {exc}") from exc
        self.tail: deque[str] = deque(maxlen=16)
        self.selected: deque[str] = deque(maxlen=16)
        self.errors: deque[str] = deque(maxlen=8)
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self) -> None:
        assert self.process.stderr is not None
        for raw in iter(lambda: self.process.stderr.readline(4097), b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            self.tail.append(line[:1000])
            if "MFT name:" in line or "Format d3d11 chosen by get_format()" in line:
                self.selected.append(line[:1000])
            if (
                re.search(r"failed|error|invalid|could not", line, re.I)
                and "0 decode errors" not in line
            ):
                self.errors.append(line[:1000])

    @property
    def failure_log(self) -> str:
        return "\n".join(dict.fromkeys([*self.errors, *self.tail]))

    @property
    def evidence_log(self) -> str:
        return "\n".join(self.selected)

    def finish(self) -> None:
        try:
            code = self.process.wait(timeout=60)
        except subprocess.TimeoutExpired as exc:
            self.close()
            raise SRException("FFmpeg did not finish within 60 seconds.") from exc
        self.thread.join(timeout=5)
        if code:
            raise SRException("FFmpeg process failed: " + self.failure_log)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.thread.join(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream:
                stream.close()


def read_frame(stream: BinaryIO, size: int, buffer: bytearray | None = None) -> bytearray | None:
    """Read exactly one frame even when a pipe returns partial chunks (zero extra copy)."""
    if buffer is None:
        buffer = bytearray(size)
    view = memoryview(buffer)
    offset = 0
    while offset < size:
        count = stream.readinto(view[offset:])
        if not count:
            if offset:
                raise SRException("FFmpeg returned a truncated raw frame.")
            return None
        offset += count
    return buffer


def write_frame(stream: BinaryIO, data: bytes) -> None:
    view = memoryview(data)
    while view:
        count = stream.write(view)
        if not count:
            raise SRException("FFmpeg encoder pipe stopped accepting frames.")
        view = view[count:]
