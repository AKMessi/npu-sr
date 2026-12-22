# npu-sr v4.0 validation (Mixed-Precision W8A16/W8A8, Multi-Stage Chaining, 2025 Models, Multi-Frame VSR & 100%-NPU Face Restoration)

## Hardware and test environment

- **Machine:** Qualcomm Snapdragon X Plus (`X1P-42-100`), 8-core Qualcomm Oryon CPU (3.24 GHz), Qualcomm Hexagon NPU (45 TOPS), Qualcomm Adreno X1-45 GPU, 16 GB unified memory.
- **OS & Drivers:** Windows 11 ARM64 build `26300`, Qualcomm NPU driver `30.0.219.1000`.
- **Runtime Stack:** Native ARM64 Python `3.12.0`, `numpy 2.5.5`, `Pillow 13.0.0`, `onnx 1.24.0`, `onnxruntime-windowsml 1.25.2.202605110140`, `wasdk-Microsoft.Windows.AI.MachineLearning 2.3.0`, native ARM64 FFmpeg `n9.0.1-11-ge47273f4d9`.
- **Power & Disclosure:** All v4.0 hardware benchmarks were collected **on battery power (Balanced power scheme, Energy Saver off)** with uncontrolled background processes.
- **Strict Execution Proof:** Every single benchmark session — including all 8 new 2025 models, all W8A16/W8A8 QDQ graphs, YuNet face detection, and GFPGANv1.4 face restoration — ran with `session.disable_cpu_ep_fallback=1` and verified exclusively `{"QNNExecutionProvider": 1}` per inference call (zero CPU fallback).
- **Prior Baselines:** [v3.0 validation](../v3.0/summary.md) · [v2.0 validation](../v2.0/summary.md) · [v1.0 validation](../v1.0/summary.md).

---

## 1. Pure-NumPy QNN HTP Mixed-Precision (`--precision w8a16|w8a8`, NHWC uint8-IO)

Deterministic 6-image 128×128 natural-spectrum calibration (`~0.4–1.0 s` on CPU, cached forever, zero PyTorch, zero external calibration files). Measured on live Hexagon NPU (`sustained_high_performance`, HTP opt mode 3, 15 timed runs after 3 warmups) against exact NHWC FP16 output on real photographic content:

| Model (Input → Output) | FP16 Latency (FPS) | **W8A16 Latency (FPS / Speedup / PSNR / MAE)** | **W8A8 Latency (FPS / Speedup / PSNR / MAE)** |
| --- | ---: | ---: | ---: |
| `span-ch52-x2` (`640×480→1280×960`) | 108.83 ms (`9.2 FPS`) | **71.25 ms (`14.0 FPS`, `1.53×`) — 46.60 dB (`0.72/255`)** | **22.80 ms (`43.9 FPS`, `4.77×`) — 44.69 dB (`1.09/255`)** |
| `clear-reality-x4` (`320×240→1280×960`) | 20.15 ms (`49.6 FPS`) | **14.45 ms (`69.2 FPS`, `1.39×`) — 40.44 dB (`1.70/255`)** | **5.70 ms (`175.4 FPS`, `3.53×`) — 36.10 dB (`3.00/255`)** |
| `realesr-general-x4v3` (`320×240→1280×960`) | 32.57 ms (`30.7 FPS`) | **23.02 ms (`43.4 FPS`, `1.41×`) — 44.65 dB (`1.00/255`)** | **15.88 ms (`63.0 FPS`, `2.05×`) — 41.97 dB (`1.37/255`)** |
| `edsr-base-x2` (`320×240→640×480`) | 23.23 ms (`43.1 FPS`) | **14.31 ms (`69.9 FPS`, `1.62×`) — 59.19 dB (`0.08/255`)** | **5.99 ms (`167.0 FPS`, `3.88×`) — 51.65 dB (`0.41/255`)** |
| `quicksrnet-large-rgb-x2` (`640×480→1280×960`) | 29.54 ms (`33.9 FPS`) | **17.59 ms (`56.9 FPS`, `1.68×`) — 59.31 dB (`0.08/255`)** | **6.77 ms (`147.6 FPS`, `4.36×`) — 53.78 dB (`0.27/255`)** |
| `realplksr-ln-x2` (`320×240→640×480`) | 360.67 ms (`2.8 FPS`) | **59.47 dB (`0.07/255`)** | **154.19 ms (`6.5 FPS`, `2.34×`) — 39.59 dB (`2.05/255`)** |

**End-to-end 1080p video throughput (`320×240` MJPEG → `1440×1080` BT.709 H.264 CRF 16 + AAC, software x264 encode):**
- `clear-reality-x4` **FP16**: **45.7 FPS** end-to-end (`19.83 ms` median NPU inference)
- `clear-reality-x4` **W8A16**: **61.9 FPS** end-to-end (`14.23 ms` median NPU inference)
- `clear-reality-x4` **W8A8**: **96.6 FPS** end-to-end (`5.95 ms` median NPU inference)

**Safety guard findings (fail-closed in `quantize.py`):**
- Deep 23-block RRDBNets (345 Convs, e.g. `realesrgan-x2plus` / `realesrgan-x4plus`) accumulate a `+4.8/255` fixed-point brightness offset on QNN HTP (`32.56 dB` vs `48.45 dB` on CPU). `quantize.py` blocks graphs exceeding 150 Conv layers from quantized mode cleanly and directs chained pipelines to `--stage2-precision w8a16|w8a8`.
- `Erf` (`SAFMN-L`) and `Softplus` (`RealPLKSR-GN`) are rejected by QNN EP in quantized mode and fail closed cleanly to FP16.

---

## 2. 8 New 2025 Blind Restoration & 1× Neural Cleanup Models (41 Verified Models Total)

All 8 new models passed strict live Hexagon NPU verification (`executed_kernel_counts == {"QNNExecutionProvider": 1}`, `disable_cpu_ep_fallback=1`):

| Model | Architecture | Scale / Task | License | Live QNN Proof |
| --- | --- | --- | --- | --- |
| `clear-reality-x4` | SPAN (48-ch, Conv3XC fused) | 4× upscale | Apache-2.0 | `PASS {'QNNExecutionProvider': 1}` |
| `clear-reality-soft-x4` | SPAN (48-ch, Conv3XC fused) | 4× upscale | Apache-2.0 | `PASS {'QNNExecutionProvider': 1}` |
| `nomos-span-x4` | SPAN (48-ch, Conv3XC fused) | 4× upscale | CC-BY-4.0 | `PASS {'QNNExecutionProvider': 1}` |
| `nomos-esrgan-x2` | RRDBNet (23-block, PRelu 0.2) | 2× upscale | CC-BY-4.0 | `PASS {'QNNExecutionProvider': 1}` |
| `nomos2-esrgan-x4` | RRDBNet (23-block, PRelu 0.2) | 4× upscale | CC-BY-4.0 | `PASS {'QNNExecutionProvider': 1}` |
| `nomos-webphoto-plksr-x4` | RealPLKSR-GN (decomposed GroupNorm) | 4× upscale | CC-BY-4.0 | `PASS {'QNNExecutionProvider': 1}` |
| `denoise-plksr-x1` | RealPLKSR-GN (decomposed GroupNorm) | 1× denoise | CC-BY-4.0 | `PASS {'QNNExecutionProvider': 1}` |
| `deh264-plksr-x1` | RealPLKSR-GN (decomposed GroupNorm) | 1× deblock | CC-BY-4.0 | `PASS {'QNNExecutionProvider': 1}` |

---

## 3. In-Memory Multi-Stage Chaining, Multi-Frame VSR & 100%-NPU Face Restoration

Measured on real 2009 240p Sony DSC MJPEG footage (`320×240 @ 29.97 fps`, `pcm_mulaw` audio → `1440×1080` BT.709 H.264 CRF 16 + AAC, single command):

- **In-memory chained `restore-cinema` (FP16 → FP16):** `realesrgan-x2plus → span-ch52-x2` in RAM, **4.5 FPS** (`83%` avg / `100%` peak NPU), zero intermediate disk transcode.
- **In-memory chained `restore-cinema --stage2-precision w8a8` (FP16 → W8A8):** **6.1 FPS** (`+36%` full pipeline speedup including 23-block RRDBNet Stage 1 + x264 CRF 16 encode).
- **Motion-compensated 3-frame burst VSR (`--multi-frame 0.7`):** **+4.01 dB PSNR gain** (`30.22 → 34.24 dB`) on real noisy panning frames (`+3, +2 px/frame`, `sigma=8`), exact zero ghosting on hard cuts and fast occlusions, **11.1 FPS** live end-to-end with `clear-reality-x4`.
- **100%-Hexagon-NPU face restoration (`--face-restore 0.55..0.65`):**
  - `YuNet`: `3.55 ms` (**281.8 FPS**), `{"QNNExecutionProvider": 1}`, cached QNN context.
  - `GFPGANv1.4`: `~590–700 ms/face`, `{"QNNExecutionProvider": 1}`, `71.5 s` cold compile (once) → `7.5 s` warm cached load; low-frequency exposure lock preserves exact scene lighting (`RGB mean [49.3, 39.3, 34.1] → [47.0, 37.0, 32.0]`) with seamless C¹ feathered ROI paste-back.
- **All-5-Pillars Combined Stress Proof:** `realesrgan-x2plus (FP16) → span-ch52-x2 (W8A8) + multi-frame 0.5 + YuNet + GFPGANv1.4 (weight 0.55) + temporal-stabilize 0.25 + 1080p bt709 AAC` executed **93/93 frames**, **184/184 neighbors fused**, **93/93 faces restored strictly on Hexagon NPU** at **1.18 FPS** end-to-end with 0 dropped frames.
