# Architecture (v4.0)

```mermaid
flowchart TD
    source[SDR / opt-in HDR, VFR, rotated, legacy AVI/MJPEG, multi-stream video] --> decode[FFmpeg D3D11VA hardware or software decode + BT.709/Lanczos RGB]
    decode --> mf[Optional 3-frame motion-compensated burst VSR pre-fusion: --multi-frame]
    mf --> ringIn[Zero-copy pre-allocated frame ring / depth-2 queue]
    ringIn --> split{Pipeline mode}
    split -->|Luminance NV12| npuY[Hexagon NPU: NHWC uint8->uint8/uint16 FP16/W8A16/W8A8 Y-SR + optional TTA]
    split -->|Luminance NV12| cpuUV[2-thread Oryon CPU: parallel Lanczos U/V]
    split -->|Single or Chained RGB| npuRGB[Hexagon NPU: Stage 1 -> optional in-RAM Stage 2 FP16/W8A16/W8A8 + optional TTA]
    npuY --> post[C1 Hann tile feathering + optional Tukey anti-flicker]
    cpuUV --> post
    npuRGB --> post
    post --> face[Optional 100%-NPU YuNet + GFPGANv1.4 face restoration with exposure lock: --face-restore]
    face --> encode[Single-pass FFmpeg --target/--pillarbox/--color-standard bt709/--audio auto + faststart]
    encode --> validate[Packet/decoded timeline, color tags, audio/sub/chapter audit]
    validate --> output[Atomic enhanced output]
```

Windows ML installs and registers `QNNExecutionProvider` before ORT session creation;
it does not perform a second inference pass. Decoder and encoder are labeled hardware
only when their executed proofs pass (`Format d3d11 chosen by get_format()` and
`MFT name: 'QCOM Hardware Encoder ...'`).

## Modules

| Responsibility | Module |
|---|---|
| CLI, 26 presets, and errors | `cli.py`, `errors.py`, `progress.py` |
| Setup, fast WinReg/PDH telemetry, diagnostics | `setup.py`, `install_ffmpeg.py`, `capabilities.py`, `diagnostics.py`, `monitoring.py` |
| Model registry, pure-NumPy readers/exporters (41 models) | `model.py`, `acquire.py`, `acquire_models.py`, `quicksr.py`, `realesrgan.py`, `sota_models.py`, `weights.py` |
| NHWC `uint8→uint8/uint16` specialization & QNN context cache | `fast_graph.py`, `cache.py` |
| Pure-NumPy QNN HTP W8A16 / W8A8 mixed-precision engine | `quantize.py` |
| Motion-compensated 3-frame burst VSR pre-fusion | `multiframe.py` |
| 100%-NPU YuNet + GFPGANv1.4 fidelity-controlled face restoration | `face_restore.py` |
| Geometric self-ensemble (TTA) & Tukey anti-flicker | `enhance_ops.py` |
| Windows ML/QNN bootstrap & cached-IoBinding ORT runtime | `qnn.py`, `runtime.py` |
| Fast NHWC image pipeline & C¹ Hann feathered stitching | `image.py` |
| FFmpeg media fidelity, `--target`, `--pillarbox`, `--audio auto`, `bt709` | `ffmpeg.py` |
| Ordered streaming, NV12/RGB & in-memory chained enhancers | `video.py`, `planar.py`, `stream.py` |
| Crash-safe resumable video (MP4/MKV/AVI/WebM) & warm batch | `resumable.py`, `batch.py` |
| Timeline validation & resource statistics | `video_validation.py`, `video_stats.py` |
| Benchmarks and quality evaluation | `benchmark.py`, `suite.py`, `video_benchmark.py`, `video_quality.py`, `quality_gate.py` |
| Experimental temporal research | `temporal.py`, `temporal_model.py` |

## v4.0 Quality & Hardware Ceiling Highlights

- **In-Memory Multi-Stage NPU Chaining (`ChainedRGBVideoEnhancer`):** Runs `--stage2-model`
  directly in RAM from Stage 1's uint8 RGB buffer (e.g., `--preset restore-cinema`:
  `realesrgan-x2plus → span-ch52-x2`), eliminating intermediate disk transcode/generation loss
  and pairing with single-pass `--target 1080p|4k`, `--pillarbox`, `--color-standard bt709`,
  and `--audio auto` (`+faststart`).
- **Pure-NumPy QNN HTP W8A16 / W8A8 Mixed-Precision (`quantize.py`):** Deterministic 128×128
  natural-spectrum calibration (`~0.5 s` CPU, cached), per-channel symmetric `INT8` Conv weights,
  `INT32` QDQ biases, and `UINT16` (`w8a16`) or `UINT8` (`w8a8`) activations wrapped in zero-copy
  NHWC uint8 I/O. Accelerates SPAN, ClearRealityV1, Real-ESRGAN Compact, EDSR, QuickSRNet, and
  RealPLKSR-LN by **1.4×–4.8×** strictly on Hexagon HTP while failing closed on unsafe ops/depths.
- **Motion-Compensated 3-Frame Burst VSR (`multiframe.py`):** Overlaps on the reader thread with
  NPU execution. Uses 2-level coarse-to-fine block matching, exact parabolic sub-pixel refinement,
  zero-motion flat-area locking, anti-ringing clamped Catmull-Rom warping, and noise-immune
  signed 3×3 patch-coherent Tukey biweight gating (**+4.01 dB** real moving-pan PSNR gain, zero
  ghosting on occlusions and scene cuts).
- **100%-Hexagon-NPU Face Restoration (`face_restore.py`):** Pure-NumPy Umeyama 5-point similarity
  alignment + cached strict-NPU YuNet (`3.5 ms` / 280+ FPS) + cached strict-NPU GFPGANv1.4 +
  low-frequency exposure/color lock + C¹ cosine-feathered face-centric elliptical paste-back +
  video landmark smoothing. Zero OpenCV and zero PyTorch.
- **QNN-Native Decomposed GroupNorm (`export_realplksr_gn`):** Decomposes `GroupNorm` into
  spatially agnostic `Split`/`ReduceMean`/`Sub`/`Mul`/`Sqrt`/`Div`/`Concat` (zero `Reshape`),
  unlocking 2025 `RealPLKSR-GN` web-photo 4× restoration, 1× neural denoising, and 1× H.264
  deblocking strictly on Hexagon HTP at any resolution.
- See [models](models.md), [image pipeline](image-pipeline.md),
  [video pipeline](video-pipeline.md), and [hardware codecs](hardware-codecs.md).
