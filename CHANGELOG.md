# Changelog

## 4.0.2 — 2026-12-23

### FFmpeg 9.1+ / Git Master Compatibility Fix
- Removed redundant `-thread_queue_size 8` input option before `-i pipe:0` in `src/npu_sr/ffmpeg.py` (`encode_args`). Upstream FFmpeg (9.1+ / git master) changed `-thread_queue_size` from an input option (where `8` was already the default) to an output-only muxer option, causing exit code `-22` (`Invalid argument`) when running `npu-sr video` against newer FFmpeg builds. Added regression test in `tests/test_ffmpeg.py`.

## 4.0.1 — 2026-12-23

### 1-Click Windows `.exe` Installer (No Python or Git Required) & Legacy VCD/DVD Restoration Fixes
- **Native Windows 1-Click Installer (`npu-sr-setup.exe`) & PowerShell 1-Liner (`installer/install.ps1`):**
  - Added pure MIT-licensed C# WinForms GUI + silent CLI installer (`installer/NpuSrSetup.cs`), standalone PowerShell installer (`installer/install.ps1`), and zero-dependency Windows `.NET Framework 4.x csc.exe` builder (`installer/build_installer.ps1`) producing a ~38 KB `npu-sr-setup.exe` release asset with SHA256 verification.
  - Uses `kernel32.dll` `IsWow64Process2` (`0xAA64`) + `HKLM` fallback for 100% accurate native ARM64 detection even when invoked from Windows PowerShell 5.1 ARM64EC/x64 processes.
  - Automatically checks/installs official Microsoft Windows App Runtime 2.x, installs an isolated native ARM64/x64 Python 3.12 runtime strictly inside `%LOCALAPPDATA%\npu-sr\app` via standalone `uv.exe` (`--no-bin`, `UV_PYTHON_PREFERENCE=only-managed`), exposes **only** `npu-sr.exe` on User `PATH`, registers a clean Windows Installed Apps uninstaller (`--uninstall` / `--purge-cache`), and runs `npu-sr setup --download-ffmpeg`.
  - Added `tests/test_installer.py` and Windows CI verification in `.github/workflows/ci.yml`, plus `.exe` guard in `scripts/check_project.py`.
- **Legacy PAL VCD / DVD MPEG-1/2 Restoration Improvements:**
  - Fixed `_choose_cfr_fps` (`src/npu_sr/ffmpeg.py`) to preserve exact coded standard rates (e.g. `25/1` PAL VCD/DVD when `r_frame_rate` reports `50/1` field rate) while still snapping non-standard phone VFR rationals (`2991/100 → 30000/1001`).
  - Added `mp2` to MP4-incompatible audio codecs so `--audio auto` cleanly transcodes VCD MP2 audio to 192k AAC with `+faststart`.
  - Updated `--target` with `--preserve-sar` to bake non-square PAL/NTSC SAR into exact square target pixels (`setsar=1`, e.g., PAL VCD `1442×1080`).
  - Passed `-fflags +genpts+igndts` in `src/npu_sr/resumable.py` when segmenting legacy `.dat`/`.mpg`/`.mpeg`/`.vob`/`.ts`/`.m2ts` streams.

## 4.0.0 — 2026-12-23

### Maximum NPU Quality, Mixed-Precision Acceleration, Multi-Frame VSR & Face Restoration
- **Pure-NumPy QNN HTP Mixed-Precision Quantization (`--precision fp16|w8a16|w8a8`, `--stage2-precision`):**
  - Added `src/npu_sr/quantize.py`: deterministic 6-image 128×128 natural-spectrum calibration
    (`~0.5 s` CPU, cached forever, zero PyTorch, zero external files), per-channel symmetric
    `INT8` Conv weights, `INT32` QDQ biases, and `UINT16` (`w8a16`) or `UINT8` (`w8a8`)
    activations wrapped in zero-copy NHWC uint8→uint8/uint16 I/O, executing 100% strictly on
    Qualcomm Hexagon HTP (`enable_htp_fp16_precision=0`).
  - Live Snapdragon X Plus throughput & fidelity vs FP16:
    - `span-ch52-x2` (`640×480→1280×960`): **W8A16 14.0 FPS (`1.53×`, 46.60 dB)** · **W8A8 43.9 FPS (`4.77×`, 44.69 dB)**
    - `clear-reality-x4` (`320×240→1280×960`): **W8A16 69.2 FPS (`1.39×`, 40.44 dB)** · **W8A8 175.4 FPS (`3.53×`, 36.10 dB)**
    - `realesr-general-x4v3` (`320×240→1280×960`): **W8A16 43.4 FPS (`1.41×`, 44.65 dB)** · **W8A8 63.0 FPS (`2.05×`, 41.97 dB)**
    - `edsr-base-x2` (`320×240→640×480`): **W8A16 69.9 FPS (`1.62×`, 59.19 dB)** · **W8A8 167.0 FPS (`3.88×`, 51.65 dB)**
    - `quicksrnet-large-rgb-x2` (`640×480→1280×960`): **W8A16 56.9 FPS (`1.68×`, 59.31 dB)** · **W8A8 147.6 FPS (`4.36×`, 53.78 dB)**
    - `realplksr-ln-x2` (`320×240→640×480`): **W8A16 59.47 dB** · **W8A8 6.5 FPS (`2.34×`, 39.59 dB)**
  - Fail-closed safety guards reject unsupported ops (`Erf`/`Softplus`) and deep 23-block
    RRDBNets (>150 Convs) cleanly instead of allowing QNN accumulator brightness drift.
- **Native In-Memory Chained NPU Pipeline (`--stage2-model`), Exact Output Sizing & Legacy Media Mastery:**
  - Added `ChainedRGBVideoEnhancer` (`src/npu_sr/planar.py`) passing Stage 1 uint8 RGB directly
    into Stage 2 in RAM with zero intermediate disk transcode/generation loss, plus the new
    `--preset restore-cinema` (`realesrgan-x2plus → span-ch52-x2`).
  - Added `--target 720p|1080p|1440p|4k|WxH`, `--pillarbox`, `--color-standard bt709`,
    `--audio auto|aac` (auto-transcoding legacy PCM/mu-law AVI audio to 192k AAC for MP4 with
    `+faststart`), and Matroska-based `--resume` segmentation for `.avi`/`.webm` sources.
  - Fixed Matroska stream duration parsing when camera audio tracks exceed video duration, and
    added fail-fast packet timeline preflight before cold QNN compilation for heavy models.
- **8 New Verified 2025 Blind Restoration & 1× Neural Cleanup Models (41 Models / 26 Presets Total):**
  - Added `clear-reality-x4` (`--preset restore-fast`), `clear-reality-soft-x4` (`--preset restore-soft`),
    `nomos-span-x4`, `nomos-esrgan-x2`, `nomos2-esrgan-x4` (`--preset restore-filmic`),
    `nomos-webphoto-plksr-x4`, `denoise-plksr-x1` (`--preset denoise-pro`), and `deh264-plksr-x1`
    (`--preset deh264`).
  - Implemented QNN-native spatially agnostic GroupNorm decomposition (`export_realplksr_gn`:
    `Split` + per-group `ReduceMean/Sub/Mul/Sqrt/Div` + `Concat`, zero `Reshape`) and legacy
    ESRGAN safetensors key remapping. All 8 new models verified live with strict
    `{"QNNExecutionProvider": 1}`.
- **Motion-Compensated 3-Frame Burst VSR Pre-Fusion (`--multi-frame 0.0..1.0`):**
  - Added `src/npu_sr/multiframe.py`: 2-level coarse-to-fine block motion estimation with exact
    parabolic sub-pixel refinement, zero-motion flat-area lock, anti-ringing clamped Catmull-Rom
    warping, and noise-immune signed 3×3 patch-coherent Tukey biweight occlusion gating with
    hard scene-cut reset. Works across both RGB24 and NV12 for all 41 models, delivering
    **+4.01 dB PSNR gain** on real noisy panning footage while overlapping on the reader thread.
- **100%-Hexagon-NPU Fidelity-Controlled Face Restoration (`--face-restore 0.0..1.0`):**
  - Added `src/npu_sr/face_restore.py`: zero-OpenCV, zero-PyTorch pipeline combining strict-NPU
    `YuNet` (`640×640`, `3.5 ms` / 280+ FPS) + pure-NumPy Umeyama 5-point similarity alignment +
    strict-NPU `GFPGANv1.4` (`512×512`, cached QNN context) + low-frequency exposure/color lock +
    C¹ cosine-feathered elliptical ROI paste-back + video landmark smoothing across `upscale`,
    `denoise`, `video`, and `batch`.

## 3.0.0 — 2026-12-22

### Quality Ceiling on Qualcomm Hexagon NPU
- **16 New SOTA Models (33 Verified Models Total, Zero PyTorch Dependency):**
  - Added fail-closed pure-NumPy safetensors and allowlisted PyTorch ZIP readers + static ONNX
    exporters in `src/npu_sr/sota_models.py`, `quicksr.py`, and `realesrgan.py` with pinned
    upstream SHA256 verification:
    - **SPAN** (`span-ch52-x2`, `span-ch52-x4`, CVPRW 2024 NTIRE 1st Place) with exact float64
      3-layer `Conv3XC` reparameterization into single 3×3 convolutions (`0.178/255` MAE vs golden
      reference).
    - **2xNomosUni SPAN** (`span-nomos-x2`, CC-BY-4.0) for fast 2× JPEG/compression restoration.
    - **EDSR-Base** (`edsr-base-x2`, `edsr-base-x4`, Apache-2.0).
    - **SAFMN-L** (`safmn-l-x2`, `safmn-l-x4`, ICCV 2023, opset-17 `LayerNormalization` +
      multi-scale `MaxPool` + `tile_multiple=8` VTCM tiling).
    - **RealPLKSR-LN** (`realplksr-ln-x2`, `realplksr-ln-x4`, CVPR 2024 17×17 partial large kernel
      + opset-17 `LayerNormalization` + `Mish`, MIT).
    - **AIMET QAT INT8 QuickSRNet-Large** (`quicksrnet-large-rgb-x2-int8`,
      `quicksrnet-large-rgb-x4-int8`) with calibrated `uint8` QDQ envelopes around the Large anchor
      residual `Add`.
    - **Real-ESRGAN RRDBNet & 2× Anime** (`realesr-animevideo-x2`, `realesrgan-x4-anime-6b`,
      `realesrgan-x2plus`, `realesrnet-x4plus`, `realesrgan-x4plus` with `--denoise-strength` DNI
      interpolation, QNN-native `PRelu(0.2)`, and CRD→DCR `SpaceToDepth`/`DepthToSpace`).
  - All **33/33 models** verified live on Snapdragon X Plus with strict
    `{"QNNExecutionProvider": 1}` and numerical agreement.
- **RGB Color-Matrix Precision, Lanczos Chroma & C¹ Tile Feathering:**
  - Fixed FFmpeg RGB decode/encode `swscale` BT.601/bilinear default with explicit source matrix +
    `lanczos+accurate_rnd+full_chroma_int+full_chroma_inp` (`+23.15 dB` Y roundtrip PSNR).
  - Upgraded NV12 and image chroma upscaling to 3-lobe Lanczos (float32 Lanczos on 10-bit NV12)
    and upgraded tile overlap stitching to C¹ raised-cosine Hann feathering.
- **True End-to-End 10-Bit NPU Precision (`uint8 → uint16`) & Cached `IoBinding`:**
  - Added opset-21 `out_bit_depth` (`8|10|16`) to `fast_graph.py`, feeding native `rgb48le` /
    `yuv420p10le` directly from Hexagon HTP into 10-bit software encoders without intermediate
    8-bit quantization (`+0.30 dB` / `+1.14 VMAF` on `span-ch52-x2` at near-equal FPS).
  - Added 32-entry `(in_ptr, out_ptr)` ORT `IoBinding` cache in `Runtime.run_into()`.
- **NPU Geometric Self-Ensemble (`--ensemble 1|2|4`) & Zero-Ghosting Anti-Flicker (`--temporal-stabilize`):**
  - Added `src/npu_sr/enhance_ops.py` with `NHWCEnsembleRunner` (reusing cached `IoBinding` scratch
    buffers + 16-bit/10-bit internal accumulation and zero-bias integer rounding) and
    `TemporalStabilizer` (Tukey-biweight 3×3 max-dilated LR motion gate + HR residual guard +
    instant scene-cut reset across 8/10/16-bit paths).
- **12 New Quality-Ceiling Presets, Smart `--bitrate auto` & `--encode-preset`:**
  - Added `fast-quality`, `ultra`, `cinema`, `ceiling`, `restore-2x`, `4x-fast`, `4x-quality`,
    `4x-ultra`, `4x-ceiling`, `anime-2x`, `anime-pro`, and `restore-pro` (20 presets total; all 8
    v2.0 presets preserved untouched).
  - Added `resolve_bitrate()` supporting resolution/FPS/codec-aware `--bitrate auto` (`10M` 1080p30
    AV1, `40M` 4K30 AV1, `50M` 4K30 HEVC) and `--encode-preset fast|medium|slow`.
- **Reliability Fix for Heavy SOTA Cold Compilation:**
  - Serialized hardware D3D11VA/MF codec probes after NPU init for heavy models (`halo >= 12`) to
    prevent Windows DXCore/MCDM contention timeouts during multi-ten-second cold QNN HTP graph
    finalization, while preserving 3-way overlapped sub-second startup for lightweight models.
- **Measured v3.0 Highlights (Snapdragon X Plus, see `benchmarks/v3.0/summary.md`):**
  - 24-clip frozen 2× corpus (`8M` HW AV1): `span-ch52-x2` **40.2145 dB** (`+2.35 dB` vs Bicubic,
    `+0.35 dB` vs v2.0, `0.9720` SSIM), `quicksrnet-large-rgb-x2` **40.1911 dB** (`91.31` VMAF /
    `89.70` NEG), `fast-quality` INT8 **39.7674 dB** at **58.8 FPS** (`+13.6 dB` over Medium on
    `moving-texture`).
  - 2× archival ceiling (`realplksr-ln-x2 --ensemble 2 --bit-depth 10` CRF14 AV1): **41.59 dB**
    (`+3.96 dB` vs Bicubic) and **97.05 / 100 VMAF**.
  - 4× SOTA ladder (`270p→1080p`, `10M` auto AV1): `4x-fast` 35.07 dB (42.6 FPS) → `4x-quality`
    SPAN **35.40 dB** (**18.0 FPS**) → `4x-ultra` SAFMN-L **35.65 dB** → `4x-ceiling` RealPLKSR-LN
    4× TTA **35.90 dB / 88.12 VMAF** (**+1.04 dB / +5.53 VMAF** over v2.0 `4x`, **+3.14 dB /
    +30.0 VMAF** over Bicubic).

## 2.0.2 — 2026-11-30

- Update `Pillow` dependency constraint to `>=13.0,<14` to resolve upstream
  Pillow 12.x security advisories reported by `pip-audit` and ensure green
  cross-platform CI on Windows and Linux.

## 2.0.1 — 2026-11-30

- **Fix VFR `.mov` / phone video normalization (`--allow-vfr`):** Pick a clean
  constant framerate (`r_frame_rate` when valid, such as `60000/1001`, or snapped
  standard CFR rate) instead of raw container `avg_frame_rate` rationals like
  `1709500/28609`, preventing MP4 timescale quantization mismatches at final
  output validation and accurate progress frame totals.
- **Fix 4K60 hardware HEVC encoding on Snapdragon X Plus:** QCOM's `hevc_mf`
  encoder rejects `-scenario camera_record` at 4K60; `hardware_encode_probe()`
  now automatically retries with plain `u_vbr` (still proving `MFT name:`,
  dimensions, CFR cadence, and exact frame count), unlocking full hardware
  4K60 HEVC instead of falling back to slow software `libx265`.
- **Actionable validation error messages:** Include exact `(frames, fps, size)`
  expected vs actual values if final output validation ever fails.

## 2.0.0 — 2026-11-30

### Milestone 1 — Sub-Second Startup & Live Hardware Telemetry
- Replace slow PowerShell WMI hardware queries (~2–5.5 s) with native Windows
  Registry lookup (`<1 ms`) and `powercfg.exe` (~100 ms) with `powrprof.dll`
  (`~1.8 ms`).
- Add native `pdh.dll` `AcceleratorTelemetry` (`<1 ms/poll`, zero subprocesses)
  reporting live NPU, hardware Decode, Encode, and GPU utilization in console
  progress (with ETA and RAM MiB) and JSON summaries.
- Parallelize hardware decode/encode codec probes and overlap FFmpeg timeline
  inspection with NPU session startup; defer heavy input/FFmpeg SHA256 hashing
  to `--json` audit runs. Warm startup dropped from **2,714 ms → 515–546 ms**.

### Milestone 2 — Zero-Copy NHWC `uint8`-IO QNN Engine & Heterogeneous Pipelining
- Add `fast_graph.py` to specialize verified static ONNX models into cached
  resolution-adaptive NHWC native `uint8`-I/O graphs with QNN HTP optimization
  mode 3 (full-frame up to 1080p→4K for lightweight models; feathered large tiles
  for heavy 64-channel models), eliminating NCHW layout cliffs and CPU float32
  normalization/quantization.
- Add zero-allocation `Runtime.run_into()` via ORT `IoBinding`, schema-v2
  `ContextCache`, and pre-allocated input/output frame ring buffers.
- Add `FastNV12Enhancer` overlapping Hexagon NPU Y-SR with 2-thread Oryon CPU
  BICUBIC U/V upscaling. On Snapdragon X Plus (battery, Balanced):
  - **540p30→1080p30 `realtime` AV1:** **128.4 FPS** streaming (**103.7 FPS**
    whole-fn) vs v1.0.0's 49.9–52.7 FPS (**2.4–2.6× faster** streaming, **3.6×**
    whole-fn), saturating Hexagon NPU (92% avg) and QCOM AV1 encoder.
  - **540p30→1080p30 `quality` Medium AV1:** **94.7 FPS** streaming (vs 32.8 FPS,
    **2.9× faster**).
  - **1080p30→4K30 HEVC / AV1:** **32.9 FPS / 30.4 FPS** (real-time 4K30+).

### Milestone 3 — Native RGB 2×/4×, AIMET QAT INT8, Real-ESRGAN v3 & Fast Image Pipeline
- Expand verified BSD-3-Clause model catalog from 8 → **17 models** via pure-NumPy
  allowlisted exporters (zero PyTorch dependency, CRD-to-DCR `DepthToSpace`):
  - Native 3-ch RGB QuickSRNet 2×/4× (`small`, `medium`, `large` with anchor skip).
  - Official Qualcomm AIMET QAT W8A8 INT8 RGB (`quicksrnet-small-rgb-x2-int8`,
    `quicksrnet-medium-rgb-x2-int8`) using pinned `.encodings` and analytical
    `[0, 1]` `Hardtanh` `uint8` activations (**127.8 FPS** 1080p video at 1.77 ms
    NPU latency, **24.6 ms** 1080p→4K image — **15.1× faster** than v1.0.0's 370.5 ms).
  - Real-ESRGAN Compact v3 (`realesr-animevideov3-x4` at **27.3 FPS**,
    `realesr-general-x4v3` at **19.1 FPS** with `--denoise-strength` DNI blend).
- Add `FastRGBVideoEnhancer`, feathered tile stitching (`stitch_tile_feathered`),
  and presets `turbo`, `rgb-quality`, `4x`, `anime`, and `restore`.

### Milestone 4 — Reference-Grade Media Fidelity
- Preserve all four color metadata tags (`color_primaries`, `color_trc`,
  `colorspace`, `color_range`) end-to-end across MP4 (`+write_colr`, `setparams`)
  and MKV, eliminating unintended color conversions (+1.73 VMAF-NEG across all
  24 frozen clips vs v1.0.0; +7.51 VMAF-NEG and +2.00 dB PSNR vs bicubic).
- Support full-range (`pc`) SDR NV12 without 16–235 clipping, verified true 10-bit
  `yuv420p10le` software HEVC/AV1 (`--bit-depth 10`), multi-audio (`--audio all`),
  subtitles (`--subtitles copy`), metadata/chapters (`--keep-metadata`), and opt-in
  `--auto-rotate`, `--preserve-sar`, `--allow-vfr`, and `--hdr-to-sdr`.

### Milestone 5 — Crash-Safe Resumable Video & Warm-Session Batch Mode
- Add `--resume` and `--segment-seconds` for keyframe-aligned segmented processing
  with atomic JSON checkpoints and lossless concat + untouched stream muxing.
- Add `npu-sr batch` keeping warm NPU sessions alive across same-resolution photos
  (**10.36 full 4K JPEGs/sec** end-to-end including disk IO; 1 session created for
  10 photos).

## 1.0.0 — 2026-10-05

- Fresh ARM64 installed-wheel validation: three actual 682-second processing
  trials at 52.73/52.77/52.74 FPS; all 108,000 frames and 1,296,000 neural calls,
  strict QNN/hardware codecs, zero application drops, bounded memory/queues.
- Full frozen 24-clip quality recheck remains +2.00 dB PSNR/+0.00912 SSIM/
  +5.95 VMAF versus bicubic; final installed-wheel regression deltas are zero.
  Both temporal diagnostics and limited inspection scope remain disclosed.
- Quality preset selects AV1, matching its measured delivered-quality comparison;
  balanced retains H.264 and explicit codec overrides remain compatible.
- Prevent report/checkpoint writes from replacing models, manifests or generated
  videos, including filesystem aliases; publish complete image files atomically.
- Print version for video commands; clarify quality, timing, hardware and codec
  scopes, installation, model provenance and known unsupported paths.
- Convert the temporary engineering plan to documented development history and
  a concise measurement/decision log. Add a community hardware validation form
  without marking untested devices verified.

## 0.9.0 — 2026-10-05

- Correct copied audio timing relative to the first video frame; retain delayed
  audio, trim leading audio, validate codec/channels/offset.
- Executed encoder startup proof now checks dimensions, cadence, count and the
  requested container. Extract AV1 sequence headers for MKV; reject unsupported
  driver geometry/container paths before processing.
- Bounded whole-run latency histograms and memory-window comparisons support
  ten-minute validation; retain legacy timing windows separately.
- Full decoded audits have bounded timestamp lines and a timeout. FFmpeg failures
  retain bounded actionable errors; custom power-plan identifiers stay private.
- Three ten-minute processing trials: 52.81/53.06/53.05 FPS, all 36,000 frames
  and 432,000 neural calls per trial, strict QNN/hardware codecs, zero drops.
- Rechecked all 24 quality clips: +2.00 dB PSNR/+0.00912 SSIM/+5.95 VMAF.
  Coarse temporal diagnostic worsens 2.17%; native diagnostic improves 8.93%.
- Expanded actual format/audio/portrait checks, disk/cancellation regressions,
  hardware matrix and dependency auditing in Windows/Linux CI.

## 0.8.0 — 2026-10-05

- Packaged `setup` acquires verified models and optional native FFmpeg, then runs
  strict NPU proof and per-codec hardware probes; CPU-only setup remains available.
- Expanded doctor includes model inventory, executed video codec status, optional
  strict GPU proof and JSON output. Diagnostic reports cannot overwrite artifacts.
- One-command Windows ARM64 video selects the validated realtime preset; CPU and
  legacy explicit model usage remain available. Throttle measured progress output.
- Balanced/quality now use Small/Medium NV12 paths; local context reuse is automatic
  for CLI video, and every cache load still requires strict execution proof.
- Atomic hash-checked FFmpeg download rejects interrupted/oversized/unsafe archives.
- UTF-8 redirected CLI output fixes corrupted dimension symbols on Windows.
- Three qualified AC trials: 53.71/54.54/53.75 FPS, 5,400 frames each; normal
  one-command 120-second source completed in 72.73 seconds. Three delivered
  regression outputs remain byte-identical to v0.5. Conditions differ from v0.6.

- Experimental original two-frame residual trained on real licensed sequences;
  fuse spatial and temporal enhancement into one static graph with full halo-7
  context. The published spatial realtime default remains unchanged.
- Bounded previous-frame planes, tested first-frame and scene-cut/black resets,
  direct shared tile submission, and temporal frame/state accounting.
- Reproducible preparation, training and export scripts; original MIT correction
  checkpoints remain outside the package, separate from acquired BSD spatial weights.
- Temporal candidates did not clear development quality gates; retain all paired
  metrics and keep the spatial default. No v0.7 release or temporal quality claim.

## 0.6.0 — 2026-10-04

- Validate every video packet's presentation cadence with bounded reordering;
  compare counts with actual processed frames and container metadata.
- Keep decoded-frame forensic audits behind `--verify-full`; avoid double decode.
- Reduce measured 120-second-source function time from 149–156 seconds to
  76–83 seconds. Default output validation takes about 0.2 seconds.
- Profile chroma, quantization, fusion/finite checks and output copy separately.
  CPU postprocessing remains below 8 ms median with the unchanged v0.5 model.
- Preserve strict QNN, codec proof, every-frame accounting and atomic publication.
  Three delivered-quality regressions have identical PSNR/SSIM/VMAF to v0.5.

## 0.5.0 — 2026-10-04

- Reproducible BSD-licensed QuickSRNet small/medium neutral-Y exports. Realtime
  now selects unblended small after frozen development/holdout validation.
- Predeclared 24-clip development/holdout video corpus, native-Y paired quality
  evaluation, secondary VMAF NEG and complete-pair acceptance summaries.
- Preserve color range/matrix on raw NV12 encoder input as well as output,
  avoiding unintended color conversion when source BT709 metadata is known.
- All 24 declared clips: average +2.00 dB PSNR, +0.00912 SSIM and +5.95 VMAF
  versus bicubic; holdout alone +1.81 dB / +0.00869 / +5.47. Secondary NEG also wins.
- Three 120-second sustained sources: about 52.6 FPS median, strict QNN,
  D3D11VA and QCOM AV1, no application drops, 43,200 neural calls per trial.
- Median postprocessing about 7 ms without the old quality-compromise blend.
  Whole-command time still includes an expensive full-file audit; not yet v1.

## 0.4.0 — 2026-10-04

- Primary 960×540 → 1920×1080 at 30 FPS sustained 34.3 FPS across three 120-second
  sources, with strict QNN and hardware AV1 encoding; post-encode audit is timed separately.

- Persistent native NV12 luminance enhancement with reusable buffers and declared fixed neural/bicubic blending.
- Bounded ordered decoder/enhancer/encoder overlap, with cancellation and output validation preserved.
- Transparent quality/balanced/realtime presets, measured QNN performance modes and mode-aware context caches.
- Three-trial sustained acceptance gates, rolling rates, scoped frame handoff latency and process CPU/memory samples.
- Paired image quality regression gate, delivered preset quality/speed suite and corrected VMAF clock alignment.
- Native software AV1 selection, strict planar hardware/cache/cancellation tests and realtime reproduction docs.
- Retained monthly FFmpeg pin with startup/integrity cache checks; broken September ARM64 builds rejected.
- Actual successful neural tile-call counting and separately timed post-encode safety audits.
- Power, accelerator utilization and temperature are not measured.

## 0.3.0 — 2026-10-04

- In-memory ordered video streaming with one persistent strict enhancement session.
- Native ARM64 FFmpeg acquisition with a pinned archive hash and separate licensing.
- Executed D3D11VA decoding and QCOM Media Foundation H.264/HEVC/AV1 encoding evidence.
- Explicit strict/auto/software codec modes, audio copy, atomic output validation and cancellation cleanup.
- Actual CFR timestamp validation, frame-count/framerate/duration/resolution checks and bounded diagnostics.
- Complete-video trials, aligned delivered-video PSNR/SSIM and a documented temporal residual diagnostic.
- Ordinary CPU video integration and separate Snapdragon video hardware tests.
- Explicit Media Foundation unconstrained VBR / camera_record avoids observed scene-cut frame loss;
  delivered AV1 quality, native VMAF, three-trial video data and image regression are published.
- Battery saver activation is disclosed with individual trials; no energy claims.
- No sustained real-time claim; that remains the v0.4 acceptance gate.

## 0.2.0 — 2026-10-04

- Static model registry, pinned FSRCNN/FSRCNN-small/LapSRN exports and learned DnCNN denoising.
- Strict DirectML GPU execution and CPU/NPU/GPU image comparisons.
- Shape-aware receptive-field tiles, reused contiguous input buffers and cheaper RGB quantization.
- Reusable runtimes, optional integrity-checked QNN contexts, separate proof/startup timings.
- Reproducible BSDS300 SR and author-designated BSD68 denoising subsets, PSNR/SSIM evaluation.
- Multi-resolution, three-trial performance suite with phase timings and JSON checkpointing.
- CPU process time and working-set measurements; power and accelerator utilization not measured.
- Existing v0.1 command syntax and exact baseline export retained. No video implementation yet.
- Published CPU/NPU/DirectML measurements for five resolutions and three trials;
  FSRCNN improves the tested SR subset and DnCNN improves synthetic luminance noise.

## 0.1.0 — 2026-10-04

- Single-image 2× ESPCN super-resolution with a reproducible Apache-2.0 model export.
- Windows ML bootstrap, catalog acquisition and Python ORT QNN library registration.
- Explicit NPU hardware selection, disabled CPU fallback and profiled proof inference.
- CPU/auto modes, diagnostics, warm benchmarks with JSON, and RGB PSNR evaluation.
- Fixed-shape tiles with a receptive-field halo, alpha handling and EXIF orientation.
- CPU unit/integration tests, separate manual NPU test, CI, MIT license and notices.
- Validated locally on Snapdragon X Plus X1P-42-100, Windows build 26200.
