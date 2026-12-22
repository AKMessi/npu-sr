# npu-sr

> High-throughput, quality-ceiling local image and video super-resolution built for Qualcomm Hexagon NPUs.

[![CI](https://github.com/AKMessi/npu-sr/actions/workflows/ci.yml/badge.svg)](https://github.com/AKMessi/npu-sr/actions/workflows/ci.yml)

**2× and 4× image/video super-resolution, anime & real-world restoration, and denoising
on Snapdragon X Windows 11 ARM64 laptops.** Pushes Qualcomm Hexagon NPUs from 128–222 FPS
real-time video all the way to the **33-model SOTA quality ceiling** (CVPRW 2024 SPAN,
ICCV 2023 SAFMN-L, CVPR 2024 17×17 RealPLKSR-LN, 23-block Real-ESRGAN RRDBNet, and
AIMET QAT INT8 QuickSRNet-Large) with true 10-bit `uint16` NPU output, geometric
self-ensemble (`--ensemble 2|4`), zero-ghosting temporal anti-flicker, zero PyTorch
dependency, and strict zero-fallback proofs.

## Visual Comparisons (Live Qualcomm Hexagon NPU Outputs)

Every neural panel below was executed **100% live on Qualcomm Hexagon NPU** with strict
`QNNExecutionProvider` proof (zero CPU fallback) and zero post-sharpening.

### 4× Super-Resolution Ceiling (`270p → 1080p` — `RealPLKSR-LN` 17×17 PLK + 4× TTA)

![4x Hexagon NPU ceiling comparison: Bicubic vs RealPLKSR-LN 4x TTA vs 1080p Ground Truth](examples/v3-4x-comparison.png)

### Real-World Blind Video Restoration (`270p H.264 CRF26 → 1080p` — 23-Block `Real-ESRGAN x4plus`)

![4x Hexagon NPU blind restoration comparison: Compressed 270p Bicubic vs Real-ESRGAN x4plus vs 1080p Ground Truth](examples/v3-restore-comparison.png)

*Sources: *Tears of Steel* & *Big Buck Bunny*, Blender Foundation ([mango.blender.org](https://mango.blender.org/) / [bigbuckbunny.org](https://www.bigbuckbunny.org/)), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/); UI typography card (MIT). [Reproduction & attribution](examples/README.md).*

## What's New in v3.0 (Measured on Snapdragon X Plus X1P-42-100)

All v3.0 benchmarks ran locally on Snapdragon X Plus (`X1P-42-100`, 16 GB RAM,
**on battery power, Balanced plan**), with strict single-kernel `QNNExecutionProvider`
proof, D3D11VA hardware decode, and QCOM Media Foundation hardware encode (or true
10-bit `rgb48le → yuv420p10le` software AV1). Full JSON records and methodology are in
[benchmarks/v3.0/summary.md](benchmarks/v3.0/summary.md).

| Benchmark | Prior Baseline | **v3.0.0 Measured** | Gain |
| --- | ---: | ---: | ---: |
| 24-Clip Frozen 2× Corpus (`8M` HW AV1, vs Bicubic) | +2.00 dB / 91.16 VMAF (v2.0 `realtime`) | **+2.35 dB / 0.9720 SSIM** (`span-ch52-x2`), **+2.33 dB / 91.31 VMAF / 89.70 NEG** (`quicksrnet-large-rgb-x2`) | **+0.35 dB** PSNR, all-time SSIM/VMAF/NEG highs |
| 24-Clip Fast 3-ch RGB INT8 (`--preset fast-quality`) | 39.35 dB (`quicksrnet-medium-rgb-x2`) | **39.77 dB / 90.96 VMAF / 89.41 NEG** at **58.8 FPS** (`12.1 ms` NPU) | **+0.42 dB** mean (+13.6 dB on `moving-texture`) |
| 2× Archival Ceiling (`540p→1080p`, 4 scenes, 10-bit AV1 CRF14 + 2× TTA) | 37.62 dB / 87.84 VMAF (Bicubic `8M` AV1) | **41.59 dB / 0.9834 SSIM / 97.05 VMAF / 94.96 NEG** (`realplksr-ln-x2 --ensemble 2 --bit-depth 10`) | **+3.96 dB PSNR / +9.21 VMAF / +9.24 NEG** |
| 2× True 10-bit NPU vs 8M 8-bit (`span-ch52-x2`) | 41.11 dB / 95.34 VMAF (8M 8-bit) | **41.41 dB / 96.47 VMAF / 94.71 NEG** (`rgb48le → yuv420p10le`, 4.44 FPS) | **+0.30 dB / +1.14 VMAF** at near-equal FPS |
| 4× SOTA Ladder (`270p→1080p`, `10M` auto AV1, vs v2.0 `4x`) | 34.85 dB / 82.59 VMAF (`quicksrnet-medium-rgb-x4`) | **35.90 dB / 0.9621 SSIM / 88.12 VMAF / 85.47 NEG** (`--preset 4x-ceiling`) | **+1.04 dB / +5.53 VMAF** vs v2.0 (**+3.14 dB / +30.0 VMAF** vs Bicubic) |
| 4× Everyday SOTA (`--preset 4x-quality`, `span-ch52-x4`) | 34.85 dB / 82.59 VMAF (v2.0 `4x`) | **35.40 dB / 85.07 VMAF / 83.10 NEG** at **18.0 FPS** (`48.1 ms` NPU) | **+0.54 dB / +2.48 VMAF** at near-realtime 4× |
| 4K Auto-Bitrate (`1080p→3840×2160`, `--bitrate auto`) | fixed `8M` default | **40M AV1 / 50M HEVC** auto-scaled (`fast-quality` **14.5 FPS**, `ultra` **1.45 FPS**) | Never bitrate-starves 1440p/4K outputs |
| Verified NPU Model Catalog & Presets | 17 models / 8 presets (v2.0) | **33 verified models / 20 presets** (33/33 strict `QNNExecutionProvider`) | +16 SOTA models, +12 ceiling presets |

### Key v3.0 Quality & Runtime Upgrades

- **Precision Pipeline Fixes:** Explicit `BT.709`/`BT.601` + `lanczos+accurate_rnd+full_chroma_int+full_chroma_inp` RGB conversion (fixing FFmpeg's default BT.601/bilinear RGB mismatch for `+23.15 dB` Y roundtrip PSNR), 3-lobe Lanczos chroma upscaling on NV12 & images, and C¹ raised-cosine Hann tile feathering.
- **True 10-Bit End-to-End NPU Precision:** Native opset-21 `uint8 → uint16` HTP graphs feed `rgb48le` / `yuv420p10le` directly from Hexagon HTP into 10-bit AV1/HEVC encoders with zero intermediate 8-bit quantization.
- **NPU Geometric Self-Ensemble (`--ensemble 1|2|4`):** Runs 2× (H-flip) or 4× (H+V flip) passes on the same warm cached-`IoBinding` NPU session with internal 16-bit/10-bit integer accumulation and zero recompilation.
- **Zero-Ghosting Motion-Gated Anti-Flicker (`--temporal-stabilize 0.0..0.5`):** 3×3 max-dilated LR motion mask + HR residual Tukey biweight + instant scene-cut reset damps static SR shimmer while hitting exact `0.0` weight on moving edges and cuts.
- **Smart Resolution/FPS Bitrate & Archival Encoding:** `--bitrate auto` scales hardware AV1/HEVC/H.264 rates cleanly from 720p to 4K60; `--encode-preset fast|medium|slow` unlocks archival software `libx265`/`libsvtav1` efficiency.

## Historical Comparisons & Benchmarks

<details>
<summary>Expand earlier v0.1–v0.5 test card and motion crop previews</summary>

| Input | Bicubic 2× | ESPCN 2×, QNN NPU |
| --- | --- | --- |
| ![Input](examples/input.png) | ![Bicubic](examples/bicubic_2x.png) | ![NPU result](examples/npu_sr_2x.png) |

Measured v0.5 motion crop preview (reference / input / bicubic / QuickSRNet Small Y):

![Measured video comparison](examples/quality-v05.gif)

Source: *Tears of Steel*, Blender Foundation / [mango.blender.org](https://mango.blender.org/),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
[Reproduction and attribution](examples/README.md).

</details>

Historical benchmark reports:
[v0.1](benchmarks/snapdragon-x-plus.json) · [v0.2](benchmarks/v0.2/summary.md) ·
[v0.3](benchmarks/v0.3/summary.md) · [v0.4](benchmarks/v0.4/summary.md) ·
[v0.5](benchmarks/v0.5/summary.md) · [v0.6](benchmarks/v0.6/summary.md) ·
[v0.8](benchmarks/v0.8/summary.md) · [v0.9](benchmarks/v0.9/summary.md) ·
[v1.0](benchmarks/v1.0/summary.md) · [v2.0](benchmarks/v2.0/summary.md) ·
**[v3.0](benchmarks/v3.0/summary.md)**.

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

### Video Upscaling & Quality-Ceiling Presets

```powershell
# Default fastest 2x NV12 video (~128 FPS 540p->1080p, ~33 FPS 1080p->4K)
npu-sr video input.mp4 -o enhanced.mp4

# Fast high-quality 3-ch INT8 RGB (59 FPS 1080p, 14.5 FPS 4K @ auto 40-50M!)
npu-sr video input.mp4 -o enhanced.mp4 --preset fast-quality

# CVPRW 2024 1st-Place SPAN 2x (new 24-clip PSNR/SSIM record!)
npu-sr video input.mp4 -o enhanced.mp4 --preset ultra

# Absolute 2x archival ceiling: RealPLKSR-LN (17x17 PLK) + 2x self-ensemble + true 10-bit AV1
npu-sr video input.mp4 -o master.mkv --preset ceiling --bit-depth 10 --encode software --codec av1 --quality 14 --encode-preset medium

# 4x SOTA ladder (270p->1080p): fast INT8 -> 18 FPS SPAN -> SAFMN-L -> RealPLKSR-LN + 4x TTA
npu-sr video lowres.mp4 -o hd_fast.mp4    --preset 4x-fast
npu-sr video lowres.mp4 -o hd_span.mp4    --preset 4x-quality
npu-sr video lowres.mp4 -o hd_safmn.mp4   --preset 4x-ultra
npu-sr video lowres.mp4 -o hd_ceiling.mp4 --preset 4x-ceiling

# Anime & real-world compression restoration (with optional DNI denoise & zero-ghosting anti-flicker)
npu-sr video anime.mp4 -o anime_2x.mp4 --preset anime-2x
npu-sr video anime.mp4 -o anime_4x.mp4 --preset anime-pro
npu-sr video noisy.mp4 -o clean_2x.mp4 --preset restore-2x --temporal-stabilize 0.25
npu-sr video noisy.mp4 -o clean_4x.mp4 --preset restore-pro --denoise-strength 0.5 --temporal-stabilize 0.25

# Real-world opt-in handling & crash-safe resumable processing
npu-sr video phone.mp4 -o fixed.mp4 --auto-rotate --allow-vfr --bitrate auto
npu-sr video hdr10.mkv -o sdr.mp4 --hdr-to-sdr --preset ultra
npu-sr video long_film.mp4 -o film_4k.mp4 --preset fast-quality --resume --segment-seconds 60
```

### Images & Warm-Session Batch Mode

```powershell
# List all 33 verified models (zero PyTorch dependency; pure-NumPy SHA256-verified exporters)
npu-sr models list
npu-sr models download span-ch52-x4
npu-sr models download realplksr-ln-x4

# Single image at the quality ceiling with 4x geometric self-ensemble (16-bit internal NPU accumulation)
npu-sr upscale photo.png -o photo_4x.png --model realplksr-ln-x4 --ensemble 4 --device npu

# 4x photo restoration with 23-block RRDBNet + adjustable DNI denoise blend (0.0 to 1.0)
npu-sr upscale noisy.jpg -o restored.png --model realesrgan-x4plus --denoise-strength 0.5 --device npu

# Batch upscale a folder keeping warm NPU sessions alive (~10.4 4K photos/sec with INT8)
npu-sr batch ./photos -o ./photos_4k --recursive --skip-existing --model quicksrnet-large-rgb-x2-int8 --device npu
```

## Architecture & Strict Execution Proofs

```mermaid
flowchart TD
    V[Compressed video] --> D[FFmpeg D3D11VA hardware decode + BT.709/Lanczos RGB]
    D --> R[Pre-allocated frame ring / depth-2 queue]
    R --> N[Hexagon NPU: NHWC uint8->uint8/uint16 FP16 or INT8 via cached IoBinding + optional 2x/4x TTA]
    R --> C[2-thread Oryon CPU: parallel Lanczos chroma on NV12]
    N --> S[C1 Hann tile feathering + optional Tukey motion-gated anti-flicker]
    S --> E[FFmpeg QCOM HW AV1/HEVC/H.264 auto-bitrate or true 10-bit rgb48le/yuv420p10le software]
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
licenses (Qualcomm AIMET QuickSRNet & Real-ESRGAN: **BSD-3-Clause**;
SPAN / EDSR-Base / SAFMN-L / ESPCN / FSRCNN / LapSRN: **Apache-2.0**;
RealPLKSR-LN / KAIR DnCNN: **MIT**; 2xNomosUni SPAN: **CC-BY-4.0**). No model weights
or vendor binaries are distributed in this repository. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [CONTRIBUTING.md](CONTRIBUTING.md),
and [SECURITY.md](SECURITY.md).

```powershell
python -m pip install -e ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pytest -m npu
python -m pytest -m video_hw
python -m build
python scripts/check_project.py
```
