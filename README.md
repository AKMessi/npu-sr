# npu-sr

> High-throughput, zero-bloat local image and video super-resolution built for Qualcomm Hexagon NPUs.

[![CI](https://github.com/AKMessi/npu-sr/actions/workflows/ci.yml/badge.svg)](https://github.com/AKMessi/npu-sr/actions/workflows/ci.yml)

**2× and 4× image/video super-resolution, anime & real-world restoration, and denoising
on Snapdragon X Windows 11 ARM64 laptops.** Maximizes Qualcomm Hexagon NPU throughput
via resolution-adaptive NHWC `uint8`-IO execution, official AIMET QAT INT8 and FP16
models, heterogeneous CPU/NPU/Media-Engine pipelining, and strict zero-fallback proofs.

## What's New in v2.0 (Measured on Snapdragon X Plus X1P-42-100)

All v2.0 benchmarks below ran locally on Snapdragon X Plus (`X1P-42-100`, 16 GB RAM,
**on battery power, Balanced plan**), with strict single-kernel `QNNExecutionProvider`
proof, D3D11VA hardware decode, and QCOM Media Foundation hardware encode. Full JSON
records and methodology are in [benchmarks/v2.0/summary.md](benchmarks/v2.0/summary.md).

| Workload | v1.0.0 | **v2.0.0** | Improvement |
| --- | ---: | ---: | ---: |
| 540p→1080p `realtime` AV1 (streaming) | 49.9–52.7 FPS | **128.4 FPS** | **2.4–2.6× faster** |
| 540p→1080p `realtime` AV1 (whole-fn 15s) | 29.1 FPS | **103.7 FPS** | **3.6× faster** |
| 540p→1080p `quality` Medium AV1 | 32.8 FPS | **94.7 FPS** | **2.9× faster** |
| 540p→1080p `turbo` **INT8 RGB** AV1 | — (new) | **127.8 FPS** (`1.77 ms` NPU) | Full 3-ch RGB @ encoder limit |
| 540p→1080p `rgb-quality` FP16 RGB AV1 | — (new) | **87.5 FPS** (`10.5 ms` NPU) | Native 3-ch RGB |
| 1080p→4K (3840×2160) HEVC / AV1 | not real-time | **32.9 / 30.4 FPS** | **Real-time 4K30+** |
| 270p→1080p **4×** (`quicksrnet-medium-rgb-x4`) | — (new) | **123.8 FPS** | 4× RGB @ 4× real-time |
| 270p→1080p **4× Anime** (`realesr-animevideov3-x4`) | — (new) | **27.3 FPS** (96% NPU) | Real-ESRGAN Compact v3 |
| 270p→1080p **4× Restore** (`realesr-general-x4v3`) | — (new) | **19.1 FPS** (97% NPU) | Blind denoise + DNI |
| 1080p→4K Single Image (warm enhance) | 370.5 ms | **24.6 ms** (`int8`) / **55.2 ms** (`fp16`) | **6.7–15.1× faster** |
| Warm Startup (NPU session + codec probes) | 2,714 ms | **515–546 ms** (video) / **273 ms** (image) | **5.0× faster** |
| Batch 10× 1080p→4K JPEGs (incl. disk IO) | — (new) | **0.96 s (10.36 4K photos/sec)** | 1 warm NPU session reused |
| 24-Clip Frozen Quality Corpus (vs Bicubic) | +2.00 dB / +5.95 VMAF / +5.78 NEG | **+2.00 dB / +5.55 VMAF / +7.51 NEG** | **+1.73 VMAF-NEG** vs v1.0 |

## Results and Examples

The included MIT test card and actual QNN outputs:

| Input | Bicubic 2× | ESPCN 2×, QNN NPU |
| --- | --- | --- |
| ![Input](examples/input.png) | ![Bicubic](examples/bicubic_2x.png) | ![NPU result](examples/npu_sr_2x.png) |

Measured video crop comparison (reference / input / bicubic / QuickSRNet QNN):

![Measured video comparison](examples/quality-v05.gif)

Source: *Tears of Steel*, Blender Foundation / [mango.blender.org](https://mango.blender.org/),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
[Reproduction and attribution](examples/README.md).

Historical benchmark reports:
[v0.1](benchmarks/snapdragon-x-plus.json) · [v0.2](benchmarks/v0.2/summary.md) ·
[v0.3](benchmarks/v0.3/summary.md) · [v0.4](benchmarks/v0.4/summary.md) ·
[v0.5](benchmarks/v0.5/summary.md) · [v0.6](benchmarks/v0.6/summary.md) ·
[v0.8](benchmarks/v0.8/summary.md) · [v0.9](benchmarks/v0.9/summary.md) ·
[v1.0](benchmarks/v1.0/summary.md) · **[v2.0](benchmarks/v2.0/summary.md)**.

## Hardware and Prerequisites

Target: Snapdragon X Plus / X Elite Windows 11 ARM64 (build 26100 or newer) with
current Qualcomm drivers. Locally verified on Snapdragon X Plus `X1P-42-100` (driver
`30.0.219.1000`, Windows 11 build `26300`, Python 3.12 ARM64, ORT Windows ML `1.25.2`,
`wasdk 2.3.0`, native ARM64 FFmpeg `n9.0.1`). CPU mode also works on Linux/x64.
See the [hardware matrix](docs/hardware-matrix.md) and [installation](docs/installation.md).

## Install and Quickstart

```powershell
git clone https://github.com/AKMessi/npu-sr.git
cd npu-sr
py -3.12-arm64 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
npu-sr setup --download-ffmpeg
npu-sr doctor
```

### Video Upscaling & Presets

```powershell
# Default fastest 2x NV12 video (~128 FPS 540p->1080p, ~33 FPS 1080p->4K)
npu-sr video input.mp4 -o enhanced.mp4

# Blazing-fast native 3-ch RGB AIMET QAT INT8 (128 FPS 1080p, 1.77 ms NPU)
npu-sr video input.mp4 -o enhanced.mp4 --preset turbo

# High-quality native 3-ch RGB FP16 (87.5 FPS 1080p)
npu-sr video input.mp4 -o enhanced.mp4 --preset rgb-quality

# 4x upscaling: clean 4x (~124 FPS), anime (~27 FPS), or noisy/compressed restoration
npu-sr video lowres.mp4 -o hd.mp4 --preset 4x
npu-sr video anime_270p.mp4 -o anime_1080p.mp4 --preset anime
npu-sr video noisy_270p.mp4 -o clean_1080p.mp4 --preset restore --denoise-strength 0.5

# Pro media fidelity: 10-bit HEVC, all audio tracks, subtitles, chapters & metadata
npu-sr video movie.mkv -o out.mkv --codec hevc --bit-depth 10 --encode software --audio all --subtitles copy --keep-metadata

# Real-world opt-in handling: rotated phone video, VFR, anamorphic SAR, or HDR10 -> SDR
npu-sr video phone.mp4 -o fixed.mp4 --auto-rotate --allow-vfr
npu-sr video hdr10.mkv -o sdr.mp4 --hdr-to-sdr

# Crash-safe resumable processing for long videos (re-run same command after interruption)
npu-sr video long_film.mp4 -o film_4k.mp4 --resume --segment-seconds 60
```

### Images & Warm-Session Batch Mode

```powershell
# List all 17 verified models (zero PyTorch dependency; BSD-3-Clause / Apache-2.0 / MIT)
npu-sr models list
npu-sr models download quicksrnet-small-rgb-x2-int8
npu-sr models download realesr-general-x4v3

# Single image: 24.6 ms for 1080p->4K with AIMET QAT INT8 RGB
npu-sr upscale photo.jpg -o photo_4k.png --model quicksrnet-small-rgb-x2-int8 --device npu

# 4x photo restoration with adjustable denoise strength (0.0 to 1.0)
npu-sr upscale noisy.jpg -o restored.png --model realesr-general-x4v3 --denoise-strength 0.5 --device npu

# Batch upscale an entire folder keeping ONE warm NPU session alive (~10.4 4K photos/sec)
npu-sr batch ./photos -o ./photos_4k --recursive --skip-existing --model quicksrnet-small-rgb-x2-int8 --device npu
```

## Architecture & Strict Execution Proofs

```mermaid
flowchart TD
    V[Compressed video] --> D[FFmpeg D3D11VA hardware decode]
    D --> R[Pre-allocated frame ring / depth-2 queue]
    R --> N[Hexagon NPU: NHWC uint8-IO FP16 or AIMET QAT INT8 via ORT IoBinding]
    R --> C[2-thread Oryon CPU: parallel BICUBIC chroma on NV12]
    N --> E[FFmpeg QCOM Media Foundation AV1/HEVC/H.264 or 10-bit software]
    C --> E
    E --> O[Validated atomic output with preserved color, audio, subs & chapters]
```

- **Zero silent fallbacks:** `--device npu` disables ORT CPU fallback
  (`session.disable_cpu_ep_fallback=1`) and verifies exclusively
  `QNNExecutionProvider` executed kernels on every load (including context cache hits).
- **Real-time telemetry:** Native Windows `pdh.dll` counters report live NPU, hardware
  Decode, and Encode percentages alongside FPS, ETA, and working-set RAM in `<1 ms`
  with zero subprocess overhead.
- **Full documentation:** [Architecture](docs/architecture.md) · [Models](docs/models.md) ·
  [QNN](docs/qnn.md) · [Video Pipeline](docs/video-pipeline.md) ·
  [Image Pipeline](docs/image-pipeline.md) · [Hardware Codecs](docs/hardware-codecs.md) ·
  [FFmpeg](docs/ffmpeg.md) · [Benchmarking](docs/benchmarking.md) ·
  [Realtime](docs/realtime.md) · [Quality](docs/quality.md) ·
  [Troubleshooting](docs/troubleshooting.md).

## License & Development

Original code is [MIT](LICENSE). Upstream model weights retain their respective
licenses (Qualcomm AIMET QuickSRNet & Real-ESRGAN Compact v3: **BSD-3-Clause**;
ESPCN/FSRCNN/LapSRN: **Apache-2.0**; KAIR DnCNN: **MIT**). No model weights or vendor
binaries are distributed in this repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
[CONTRIBUTING.md](CONTRIBUTING.md), and [SECURITY.md](SECURITY.md).

```powershell
python -m pip install -e ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pytest -m npu
python -m pytest -m video_hw
python -m build
```
