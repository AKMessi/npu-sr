# npu-sr

> High-throughput, quality-ceiling local image and video super-resolution, blind restoration, multi-frame VSR, and NPU face restoration built for Qualcomm Hexagon NPUs.

[![CI](https://github.com/AKMessi/npu-sr/actions/workflows/ci.yml/badge.svg)](https://github.com/AKMessi/npu-sr/actions/workflows/ci.yml)

**1× neural cleanup, 2×/4× super-resolution, in-memory multi-stage restoration, motion-compensated multi-frame VSR, dynamic W8A16/W8A8 mixed-precision acceleration, and 100%-NPU face restoration on Snapdragon X Windows 11 ARM64 laptops.** Pushes Qualcomm Hexagon NPUs from **128–222 FPS** real-time video all the way to a **41-model SOTA ceiling** (2025 ClearRealityV1, Nomos2, RealPLKSR-GN 1× DeNoise/DeH264, CVPRW 2024 SPAN, ICCV 2023 SAFMN-L, CVPR 2024 17×17 RealPLKSR-LN, 23-block Real-ESRGAN RRDBNet, plus 100%-NPU YuNet + GFPGANv1.4 face restoration) with zero PyTorch/OpenCV dependencies and strict zero-fallback proofs.

## Visual Comparisons (Live Qualcomm Hexagon NPU Outputs)

Every neural panel below was executed **100% live on Qualcomm Hexagon NPU** with strict
`QNNExecutionProvider` proof (zero CPU fallback) and zero post-sharpening.

### 4× Super-Resolution Ceiling (`270p → 1080p` — `RealPLKSR-LN` 17×17 PLK + 4× TTA)

![4x Hexagon NPU ceiling comparison: Bicubic vs RealPLKSR-LN 4x TTA vs 1080p Ground Truth](examples/v3-4x-comparison.png)

### Real-World Blind Video Restoration (`270p H.264 CRF26 → 1080p` — 23-Block `Real-ESRGAN x4plus`)

![4x Hexagon NPU blind restoration comparison: Compressed 270p Bicubic vs Real-ESRGAN x4plus vs 1080p Ground Truth](examples/v3-restore-comparison.png)

*Sources: *Tears of Steel* & *Big Buck Bunny*, Blender Foundation ([mango.blender.org](https://mango.blender.org/) / [bigbuckbunny.org](https://www.bigbuckbunny.org/)), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/); UI typography card (MIT). [Reproduction & attribution](examples/README.md).*

## What's New in v4.0 (Measured on Snapdragon X Plus X1P-42-100)

All v4.0 benchmarks ran locally on Snapdragon X Plus (`X1P-42-100`, 16 GB RAM, **on battery power, Balanced plan**) with strict `{"QNNExecutionProvider": 1}` proof (zero CPU fallback). Full measurements live in [benchmarks/v4.0/summary.md](benchmarks/v4.0/summary.md) and [benchmarks/v3.0/summary.md](benchmarks/v3.0/summary.md).

### 1. Pure-NumPy QNN HTP Mixed-Precision Acceleration (`--precision w8a16|w8a8`)

Zero PyTorch, zero SymPy, zero external calibration images: `quantize.py` runs deterministic 128×128 natural-spectrum calibration (`~0.5 s` CPU, cached forever) and emits per-channel `INT8` weight / `INT32` bias / `UINT16` (`w8a16`) or `UINT8` (`w8a8`) NHWC graphs directly on Hexagon HTP:

| Model (Resolution, NHWC uint8-IO) | FP16 (HTP) | **W8A16 (`--precision w8a16`)** | **W8A8 (`--precision w8a8`)** |
| --- | ---: | ---: | ---: |
| `span-ch52-x2` (`640×480→1280×960`) | 9.2 FPS (`108.8 ms`) | **14.0 FPS (`1.53×`) — 46.60 dB** (`0.72/255` MAE) | **43.9 FPS (`4.77×`) — 44.69 dB** (`1.09/255` MAE) |
| `clear-reality-x4` (`320×240→1280×960`) | 49.6 FPS (`20.2 ms`) | **69.2 FPS (`1.39×`) — 40.44 dB** (`1.70/255` MAE) | **175.4 FPS (`3.53×`) — 36.10 dB** (`3.00/255` MAE) |
| `realesr-general-x4v3` (`320×240→1280×960`) | 30.7 FPS (`32.6 ms`) | **43.4 FPS (`1.41×`) — 44.65 dB** (`1.00/255` MAE) | **63.0 FPS (`2.05×`) — 41.97 dB** (`1.37/255` MAE) |
| `edsr-base-x2` (`320×240→640×480`) | 43.1 FPS (`23.2 ms`) | **69.9 FPS (`1.62×`) — 59.19 dB** (`0.08/255` MAE) | **167.0 FPS (`3.88×`) — 51.65 dB** (`0.41/255` MAE) |
| `quicksrnet-large-rgb-x2` (`640×480→1280×960`) | 33.9 FPS (`29.5 ms`) | **56.9 FPS (`1.68×`) — 59.31 dB** (`0.08/255` MAE) | **147.6 FPS (`4.36×`) — 53.78 dB** (`0.27/255` MAE) |
| `realplksr-ln-x2` (`320×240→640×480`) | 2.8 FPS (`360.7 ms`) | **59.47 dB** (`0.07/255` MAE) | **6.5 FPS (`2.34×`) — 39.59 dB** (`2.05/255` MAE) |

### 2. Five Major v4.0 Breakthroughs

- **Native In-Memory Chained NPU Pipeline & One-Command Legacy Video Mastery:** `--stage2-model` (plus `--preset restore-cinema`: `realesrgan-x2plus → span-ch52-x2`) passes Stage 1 RGB frames straight into Stage 2 in RAM with zero intermediate disk encode or generation loss. Pairs with `--stage2-precision w8a8` (`4.5 → 6.1 FPS`), `--target 720p|1080p|1440p|4k|WxH`, `--pillarbox`, `--color-standard bt709`, `--audio auto|aac` (`+faststart`), and `.avi`/`.webm` `--resume` support.
- **8 New 2025 Blind Restoration & 1× Cleanup Models (41 Verified Models / 26 Presets):** `clear-reality-x4` (`--preset restore-fast`), `clear-reality-soft-x4` (`restore-soft`), `nomos-span-x4`, `nomos-esrgan-x2`, `nomos2-esrgan-x4` (`restore-filmic`), `nomos-webphoto-plksr-x4`, `denoise-plksr-x1` (`denoise-pro`), and `deh264-plksr-x1` (`deh264`), powered by QNN-native decomposed GroupNorm (`Split/ReduceMean/Sqrt/Div/Concat`, zero `Reshape`).
- **Motion-Compensated 3-Frame Burst VSR (`--multi-frame 0.0..1.0`):** Coarse-to-fine block matching + exact parabolic sub-pixel refinement + anti-ringing Catmull-Rom warping + signed 3×3 patch-coherent Tukey occlusion gating overlaps on the reader thread ahead of all 41 NPU models (**+4.01 dB PSNR gain** on real noisy panning footage, exact zero ghosting on occlusions and scene cuts).
- **100%-Hexagon-NPU Fidelity-Controlled Face Restoration (`--face-restore 0.0..1.0`):** Zero-OpenCV, zero-PyTorch pipeline running strict-NPU `YuNet` (`3.5 ms` / 280+ FPS) + Umeyama 5-point similarity alignment + strict-NPU `GFPGANv1.4` (cached QNN context) + low-frequency exposure/color lock + C¹ cosine-feathered elliptical ROI blending + video landmark smoothing.
- **v3.0 SOTA Foundation Preserved:** True 10-bit `uint16` NPU precision (`41.59 dB / 97.05 VMAF` 2× archival ceiling, `35.90 dB / 88.12 VMAF` 4× ceiling), `--ensemble 2|4` geometric TTA, `--temporal-stabilize`, BT.709/Lanczos RGB fidelity, smart `--bitrate auto`, and C¹ Hann tile feathering.

## Historical Comparisons & Benchmarks

<details>
<summary>Expand earlier v0.1–v3.0 test card, motion crop previews, and v3.0 benchmark table</summary>

| Benchmark (v3.0, Snapdragon X Plus) | Baseline | **Measured** | Gain |
| --- | ---: | ---: | ---: |
| 24-Clip Frozen 2× Corpus (`8M` HW AV1) | +2.00 dB (v2.0 `realtime`) | **+2.35 dB / 0.9720 SSIM** (`span-ch52-x2`), **91.31 VMAF** (`quicksrnet-large-rgb-x2`) | All-time corpus records |
| 2× Archival Ceiling (`realplksr-ln-x2` 2× TTA, 10-bit AV1 CRF14) | 37.62 dB / 87.84 VMAF (Bicubic) | **41.59 dB / 0.9834 SSIM / 97.05 VMAF** | **+3.96 dB / +9.21 VMAF** |
| 4× SOTA Ceiling (`realplksr-ln-x4` 4× TTA, 10M auto AV1) | 34.85 dB / 82.59 VMAF (v2.0 `4x`) | **35.90 dB / 0.9621 SSIM / 88.12 VMAF** | **+1.04 dB / +5.53 VMAF** vs v2.0 |

| Input | Bicubic 2× | ESPCN 2×, QNN NPU |
| --- | --- | --- |
| ![Input](examples/input.png) | ![Bicubic](examples/bicubic_2x.png) | ![NPU result](examples/npu_sr_2x.png) |

Measured v0.5 motion crop preview (reference / input / bicubic / QuickSRNet Small Y):

![Measured video comparison](examples/quality-v05.gif)

Source: *Tears of Steel*, Blender Foundation / [mango.blender.org](https://mango.blender.org/),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
[Reproduction and attribution](examples/README.md).

</details>

Benchmark reports:
[v0.1](benchmarks/snapdragon-x-plus.json) · [v0.5](benchmarks/v0.5/summary.md) ·
[v1.0](benchmarks/v1.0/summary.md) · [v2.0](benchmarks/v2.0/summary.md) ·
[v3.0](benchmarks/v3.0/summary.md) · **[v4.0](benchmarks/v4.0/summary.md)**.

## Hardware and Prerequisites

Target: Snapdragon X Plus / X Elite Windows 11 ARM64 (build 26100 or newer) with
current Qualcomm drivers. Locally verified on Snapdragon X Plus `X1P-42-100` (driver
`30.0.219.1000`, Windows 11 build `26300`, Python 3.12 ARM64, ORT Windows ML `1.25.2`,
`wasdk 2.3.0`, native ARM64 FFmpeg `n9.0.1`). CPU mode also works on Linux/x64.
See the [hardware matrix](docs/hardware-matrix.md) and [installation](docs/installation.md).

## Install and Quickstart

### Windows 1-Click Installer (Recommended — No Python or Git Required)

Download and run **[`npu-sr-setup.exe`](https://github.com/AKMessi/npu-sr/releases/latest/download/npu-sr-setup.exe)** from the [latest release](https://github.com/AKMessi/npu-sr/releases/latest), or run the 1-line PowerShell installer:

```powershell
irm https://raw.githubusercontent.com/AKMessi/npu-sr/main/installer/install.ps1 | iex
```

`npu-sr-setup.exe` checks Microsoft Windows App Runtime 2.x, sets up an isolated native ARM64 (or x64) Python 3.12 runtime inside `%LOCALAPPDATA%\npu-sr\app` (never touching system Python), installs official Windows ML / ONNX Runtime + pinned FFmpeg, exposes only `npu-sr.exe` on your User `PATH`, and registers a clean **Installed Apps** uninstaller. Identical native Hexagon NPU throughput.

### Developer / From Source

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

### Video Upscaling, Blind Restoration & v4.0 Ceiling Commands

> **Not sure which model, preset, or flags fit your file?** See the **[Universal Command & Model Selection Guide](docs/guide.md)** (decision matrix, all 26 presets, precision guardrails, and copy-paste recipes) — or hand **[`llms.txt`](llms.txt)** to any AI assistant (ChatGPT, Claude, Gemini, Cursor, T3 Code) alongside your file details for the exact optimal command.

```powershell
# Default fastest 2x NV12 video (~128 FPS 540p->1080p, ~33 FPS 1080p->4K)
npu-sr video input.mp4 -o enhanced.mp4

# Realtime CVPRW 2024 SPAN 2x via pure-NumPy W8A8 INT8 (4.77x faster @ 44.7 dB!)
npu-sr video input.mp4 -o span_fast.mp4 --preset ultra --precision w8a8

# One-command old 240p/480p family AVI/camcorder -> 1080p cinema restoration (in-RAM 2-stage + BT.709 + AAC)
npu-sr video old_tape.avi -o restored_1080p.mp4 --preset restore-cinema --stage2-precision w8a8 --multi-frame 0.5 --face-restore 0.55 --target 1080p --audio auto --color-standard bt709 --allow-vfr

# Realtime 2025 ClearRealityV1 4x blind restoration (~46 FPS FP16, faster with W8A16/W8A8!)
npu-sr video old_clip.mp4 -o clean_1080p.mp4 --preset restore-fast --precision w8a16 --target 1080p --audio auto

# 2025 filmic restoration, 1x neural denoise, and 1x H.264 deblocking
npu-sr video grainy.mp4 -o filmic_4x.mp4 --preset restore-filmic --multi-frame 0.6 --temporal-stabilize 0.25
npu-sr video noisy.mp4  -o denoised.mp4  --preset denoise-pro --multi-frame 0.5
npu-sr video blocky.mp4 -o deblocked.mp4 --preset deh264

# Absolute 2x archival ceiling: RealPLKSR-LN (17x17 PLK) + 2x self-ensemble + true 10-bit AV1
npu-sr video input.mp4 -o master.mkv --preset ceiling --bit-depth 10 --encode software --codec av1 --quality 14 --encode-preset medium

# Crash-safe resumable processing (supports MP4, MKV, AVI, WebM)
npu-sr video long_film.avi -o film_1080p.mp4 --preset restore-cinema --target 1080p --audio auto --resume --segment-seconds 60
```

### Images, 1× Denoise/Deblock & Warm-Session Batch Mode

```powershell
# List all 41 verified models (zero PyTorch/OpenCV dependency)
npu-sr models list

# Single photo 4x blind restoration + 100%-NPU fidelity-controlled face restoration
npu-sr upscale old_photo.jpg -o restored.png --model clear-reality-x4 --face-restore 0.6 --device npu

# Ultra-fast W8A16 / W8A8 NPU photo upscaling
npu-sr upscale photo.png -o photo_2x.png --model span-ch52-x2 --precision w8a16 --device npu

# 1x neural photo denoising or H.264/compression cleanup
npu-sr denoise grainy.png -o clean.png --model denoise-plksr-x1 --device npu

# Batch folder upscale with warm NPU sessions + optional NPU face restoration
npu-sr batch ./photos -o ./photos_4k --recursive --skip-existing --model clear-reality-x4 --precision w8a16 --face-restore 0.5 --device npu
```

## Architecture & Strict Execution Proofs

```mermaid
flowchart TD
    V[Compressed / legacy video] --> D[FFmpeg D3D11VA HW or SW decode + BT.709/Lanczos RGB]
    D --> MF[Optional 3-frame motion-compensated burst VSR: --multi-frame]
    MF --> R[Pre-allocated frame ring / depth-2 queue]
    R --> N[Hexagon NPU: Single or in-RAM Chained Stage 1->2 FP16/W8A16/W8A8 + optional TTA]
    R --> C[2-thread Oryon CPU: parallel Lanczos chroma on NV12]
    N --> S[C1 Hann tile feathering + Tukey anti-flicker + optional 100%-NPU YuNet/GFPGANv1.4 face restore]
    S --> E[Single-pass FFmpeg --target/--pillarbox/--color-standard bt709/--audio auto or 10-bit software]
    C --> E
    E --> O[Validated atomic output with preserved color, audio, subs & chapters]
```

- **Zero silent fallbacks:** `--device npu` disables ORT CPU fallback
  (`session.disable_cpu_ep_fallback=1`) and verifies exclusively
  `QNNExecutionProvider` executed kernels on every load (including context cache hits
  and face restoration sessions).
- **Real-time telemetry:** Native Windows `pdh.dll` counters report live NPU, hardware
  Decode, and Encode percentages alongside FPS, ETA, and working-set RAM in `<1 ms`.
- **Full documentation:** **[Command & Model Guide](docs/guide.md)** · **[AI Agent Index (`llms.txt`)](llms.txt)** · [Architecture](docs/architecture.md) · [Models](docs/models.md) ·
  [QNN](docs/qnn.md) · [Video Pipeline](docs/video-pipeline.md) ·
  [Image Pipeline](docs/image-pipeline.md) · [Hardware Codecs](docs/hardware-codecs.md) ·
  [FFmpeg](docs/ffmpeg.md) · [Benchmarking](docs/benchmarking.md) ·
  [Realtime](docs/realtime.md) · [Quality](docs/quality.md) ·
  [Troubleshooting](docs/troubleshooting.md).

## License & Development

Original code is [MIT](LICENSE). Upstream model weights retain their respective
licenses (Qualcomm AIMET QuickSRNet & Real-ESRGAN: **BSD-3-Clause**;
SPAN / ClearRealityV1 / EDSR-Base / SAFMN-L / YuNet / GFPGANv1.4 / ESPCN / FSRCNN / LapSRN: **Apache-2.0**;
RealPLKSR-LN / KAIR DnCNN: **MIT**; Nomos / Phhofm RealPLKSR-GN pack: **CC-BY-4.0**). No model weights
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
