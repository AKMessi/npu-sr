# npu-sr v2.0 validation

## Hardware and test environment

- **Machine:** Qualcomm Snapdragon X Plus (`X1P-42-100`), 8-core Qualcomm Oryon CPU (3.24 GHz), Qualcomm Hexagon NPU (45 TOPS), Qualcomm Adreno X1-45 GPU, 16 GB unified memory.
- **OS & Drivers:** Windows 11 ARM64 build `26300`, Qualcomm NPU driver `30.0.219.1000`.
- **Runtime Stack:** Native ARM64 Python `3.12.0`, `numpy 2.5.3`, `Pillow 12.3.0`, `onnx 1.23.1`, `onnxruntime-windowsml 1.25.2.202605110140`, `wasdk-Microsoft.Windows.AI.MachineLearning 2.3.0`, native ARM64 FFmpeg `n9.0.1-11-ge47273f4d9`.
- **Power & Disclosure:** All v2.0 hardware benchmarks were collected **on battery power (Balanced power scheme, Energy Saver off)** with uncontrolled background processes. Wall-outlet power and die temperature were not measured. Hardware utilization percentages (`NPU %`, `Encode %`) come from live Windows Performance Data Helper (`pdh.dll`) GPU Engine counters (`engtype_Compute`, `engtype_VideoEncode`).
- **Strict Execution Proof:** Every single benchmark session ran with `session.disable_cpu_ep_fallback=1` and verified exclusively `{"QNNExecutionProvider": 1}` (single fused HTP graph, zero CPU fallback). All hardware video runs verified `D3D11VA hardware` decode and `QCOM Hardware Encoder` (`AV1` or `HEVC`).
- **Provenance:** Raw JSON records live alongside this report:
  - [video-performance.json](video-performance.json)
  - [image-performance.json](image-performance.json)
  - [quality-24clip.json](quality-24clip.json)
  - Prior baseline for comparison: [v1.0 validation](../v1.0/summary.md)

---

## Executive summary: v1.0.0 vs v2.0.0

| Workload | v1.0.0 Baseline | **v2.0.0 Measured** | Improvement |
| --- | ---: | ---: | ---: |
| 540p→1080p `realtime` AV1 (streaming) | 49.9–52.7 FPS | **128.38 FPS** | **2.4–2.6× faster** |
| 540p→1080p `realtime` AV1 (whole-fn 15s) | 29.1 FPS | **103.72 FPS** | **3.6× faster** |
| 540p→1080p `quality` Medium AV1 (streaming) | 32.82 FPS | **94.69 FPS** | **2.9× faster** |
| 540p→1080p `turbo` **INT8 RGB** AV1 | — (new) | **127.78 FPS** (`1.77 ms` NPU) | Full 3-ch RGB @ AV1 encoder ceiling |
| 540p→1080p `rgb-quality` FP16 RGB AV1 | — (new) | **87.49 FPS** (`10.50 ms` NPU) | Native 3-ch RGB FP16 |
| 1080p→4K (3840×2160) `realtime` HEVC | not real-time | **32.89 FPS** (`20.43 ms` NPU) | **Real-time 4K30+** |
| 1080p→4K (3840×2160) `realtime` AV1 | not real-time | **30.42 FPS** (`20.55 ms` NPU) | **Real-time 4K30** |
| 1080p→4K (3840×2160) `turbo` INT8 RGB HEVC | — (new) | **28.36 FPS** (`6.67 ms` NPU) | 3-ch RGB 4K @ 6.7 ms inference |
| 270p→1080p **4×** (`quicksrnet-medium-rgb-x4`) | — (new) | **123.80 FPS** (`3.35 ms` NPU) | 4× RGB @ >4× real-time |
| 270p→1080p **4× Anime** (`realesr-animevideov3-x4`) | — (new) | **27.28 FPS** (`95.8%` NPU) | Real-ESRGAN Compact v3 |
| 270p→1080p **4× Restore** (`realesr-general-x4v3`, dn=0.5) | — (new) | **19.07 FPS** (`96.7%` NPU) | Blind denoise + DNI interpolation |
| 1080p→4K Single Image (warm enhance) | 370.5 ms | **24.61 ms** (`int8`) / **55.21 ms** (`fp16`) | **6.7–15.1× faster** |
| Warm Startup (video: NPU + probes + pipes) | 2,714 ms | **515–546 ms** | **5.0× faster** |
| Warm Startup (image: NPU session load) | ~2,700 ms | **273 ms** | **~10× faster** |
| Batch 10× 1080p→4K JPEGs (disk→NPU→disk) | — (new) | **0.965 s (10.36 4K photos/s)** | 1 warm NPU session reused 9× |
| 24-Clip Frozen Quality (vs Bicubic) | +2.00 dB / +5.95 VMAF / +5.78 NEG | **+2.00 dB / +5.55 VMAF / +7.51 NEG** | **+1.73 VMAF-NEG** over v1.0.0 |

---

## Video throughput and hardware telemetry

All runs below used full-frame resolution-adaptive `NHWC uint8`-I/O compiled QNN graphs (`1 tile/frame`, zero tile borders, zero CPU fallback), zero-allocation ORT `IoBinding`, pre-allocated frame ring buffers, and overlapped D3D11VA hardware decode + QCOM Media Foundation hardware encode. Full per-trial data is in [video-performance.json](video-performance.json).

| Profile | Model | Resolution | Codec | Trials | Streaming FPS (med) | Whole-Fn FPS | Startup ms | Inf ms | Enh ms | NPU % | Encode % | Peak RSS MiB |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `realtime` | `quicksrnet-small-y-x2` | 540p→1080p | AV1 | 3 | **128.38** | 103.72 | 529.9 | 4.75 | 5.19 | 91.7% | 66.6% | 572.7 |
| `turbo` | `quicksrnet-small-rgb-x2-int8` | 540p→1080p | AV1 | 3 | **127.78** | **108.48** | **515.0** | **1.77** | **1.79** | 84.6% | **99.9%** | 660.6 |
| `quality` | `quicksrnet-medium-y-x2` | 540p→1080p | AV1 | 3 | **94.69** | 83.25 | 545.5 | 9.09 | 9.57 | 82.2% | 53.0% | 529.5 |
| `rgb-quality` | `quicksrnet-medium-rgb-x2` | 540p→1080p | AV1 | 3 | **87.49** | 77.53 | 544.1 | 10.50 | 10.52 | 86.7% | 52.6% | 579.5 |
| `realtime` | `quicksrnet-small-y-x2` | 1080p→4K | HEVC | 2 | **32.89** | 22.72 | 753.5 | 20.43 | 22.11 | *short clip* | *short clip* | *short clip* |
| `realtime` | `quicksrnet-small-y-x2` | 1080p→4K | AV1 | 2 | **30.42** | 20.85 | 747.8 | 20.55 | 22.21 | *short clip* | *short clip* | *short clip* |
| `turbo` | `quicksrnet-small-rgb-x2-int8` | 1080p→4K | HEVC | 2 | **28.36** | 21.06 | 669.4 | **6.67** | **6.70** | 24.1% | *short clip* | 1268.5 |
| `4x` | `quicksrnet-medium-rgb-x4` | 270p→1080p | AV1 | 2 | **123.80** | 98.51 | 524.8 | 3.35 | 3.37 | 88.4% | 50.0% | 602.7 |
| `anime` | `realesr-animevideov3-x4` | 270p→1080p | AV1 | 2 | **27.28** | 25.49 | 674.4 | 35.89 | 35.92 | **95.8%** | 17.6% | 532.3 |
| `restore` | `realesr-general-x4v3` (dn=0.5) | 270p→1080p | AV1 | 2 | **19.07** | 17.95 | 872.1 | 51.68 | 51.72 | **96.7%** | 12.7% | 511.2 |

*Notes:*
1. On `turbo` (AIMET QAT INT8 RGB), Hexagon NPU inference takes just **1.77 ms** per 540p→1080p frame (`~565 FPS` NPU capacity!) and **6.67 ms** per 1080p→4K frame; end-to-end 1080p throughput hits **99.9% QCOM AV1 hardware encoder saturation** (`127.78 FPS`).
2. `1080p→4K` trials ran 60 frames (~1.8–2.1 s), shorter than the PDH multi-sample telemetry window, so mean NPU/Encode counters are marked *short clip*; all sessions still passed strict `{"QNNExecutionProvider": 1}` proof.
3. Resumable crash-safe mode (`--resume --segment-seconds 5`, 3 segments, 452 frames, 540p→1080p AV1) completed end-to-end—including lossless keyframe segmentation, 3 checkpointed NPU passes, lossless FFmpeg concat, and untouched AAC muxing—in **6.69 s** (**67.54 FPS overall**).

---

## Image and batch throughput

All single-image runs used 1 full-frame NHWC `uint8`-IO tile (`tiles=1`, zero tile seams, `{"QNNExecutionProvider": 1}`). For oversized images exceeding the 1080p full-frame threshold, `npu-sr` automatically switches to linearly feathered overlap stitching (`stitch_tile_feathered`). Full details are in [image-performance.json](image-performance.json).

### 1080p→4K (1920×1080 → 3840×2160) 2× photo upscaling

v1.0.0 baseline (`quicksrnet-small-y-x2`, 35 tiled FP32 NCHW calls): **370.5 ms** warm enhance.

| Model | Precision / Space | Warm Start ms | Pre ms | NPU Inf ms | Post ms | **Total Enhance ms** | Speedup vs v1.0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quicksrnet-small-rgb-x2-int8` | AIMET QAT INT8 RGB | 274.9 | 1.39 | **9.81** | 9.43 | **24.61 ms** | **15.1× faster** |
| `quicksrnet-medium-rgb-x2-int8` | AIMET QAT INT8 RGB | 288.3 | 1.43 | **14.47** | 9.32 | **29.30 ms** | **12.6× faster** |
| `quicksrnet-small-rgb-x2` | FP16 RGB | 300.9 | 2.57 | 38.40 | 9.78 | **55.21 ms** | **6.7× faster** |
| `quicksrnet-medium-rgb-x2` | FP16 RGB | 328.4 | 2.44 | 42.75 | 10.00 | **59.41 ms** | **6.2× faster** |
| `quicksrnet-small-y-x2` | FP16 Y-only | **273.4** | 10.95 | 20.55 | 50.46 | **86.34 ms** | **4.3× faster** |

### 270p→1080p (480×270 → 1920×1080) 4× image upscaling & restoration

| Model | Warm Start ms | NPU Inf ms | **Total Enhance ms** | RGB PSNR dB | Y SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `quicksrnet-medium-rgb-x4` | 264.3 | 3.37 | **5.73 ms** | 33.03 | 0.8869 |
| `quicksrnet-large-rgb-x4` | 286.4 | 14.40 | **15.90 ms** | **33.14** | **0.8898** |
| `realesr-animevideov3-x4` | 343.1 | 35.14 | **36.60 ms** | 30.14 | 0.8569 |
| `realesr-general-x4v3` | 366.9 | 50.83 | **52.26 ms** | 30.33 | 0.8574 |
| `realesr-general-x4v3` (`dn=0.5`) | 345.7 | 50.86 | **55.01 ms** | 29.82 | 0.8267 |

*(Perceptual GAN models like Real-ESRGAN prioritize crisp restored edges and compression-artifact removal over pixelwise bicubic-aligned PSNR.)*

### Warm-session batch processing (`npu-sr batch`)

- **Workload:** 10× `1920×1080` JPEG photos → `3840×2160` output using `quicksrnet-small-rgb-x2-int8`.
- **Result:** **0.965 s total wall time** (**10.36 4K photos/sec** including full disk decode + JPEG encode), `1` NPU session created and `9` reused, `10.23 ms` median NPU inference per photo.

---

## Visual quality validation (24-clip frozen corpus + multi-preset comparison)

### Full 24-clip frozen corpus (12 development + 12 holdout, 540p→1080p AV1)

Using the identical frozen 24-clip benchmark corpus and evaluation protocol from v0.9/v1.0 (native coded Y, peak 255, sampled PSNR/SSIM every 3rd frame, VMAF and VMAF-NEG every frame, equal clip means). Full per-clip breakdown is in [quality-24clip.json](quality-24clip.json).

| Delivered method | PSNR-Y (dB) | SSIM-Y | VMAF | VMAF-NEG |
| --- | ---: | ---: | ---: | ---: |
| Bicubic / AV1 (baseline) | 37.8653 | 0.961910 | 85.6160 | 81.9471 |
| v1.0.0 `realtime` (tiled 12× FP32 NCHW) | 39.8693 | 0.971032 | 91.5656 | 87.7279 |
| **v2.0.0 `realtime` (full-frame NHWC u8 + color tags)** | **39.8665** | **0.971043** | **91.1611** | **89.4601** |
| **v2.0.0 gain vs Bicubic** | **+2.0012 dB** | **+0.009133** | **+5.5451** | **+7.5130** |
| **v2.0.0 delta vs v1.0.0** | `-0.0028 dB` | `+0.000011` | `-0.4045` | **`+1.7322`** |

**Why VMAF-NEG jumped +1.73 points with identical PSNR:** In v1.0.0, `av1_mf` MP4 files omitted explicit VUI/container color tags (`colorspace=unknown`), which caused an implicit `swscale` assumption mismatch on certain clips during `libvmaf` evaluation. In v2.0.0 (Milestone 4), `npu-sr` stamps exact source color metadata (`color_primaries`, `color_trc`, `colorspace`, `color_range`) via `setparams` and `-movflags +write_colr`, eliminating tile seams and color-tag ambiguity while running **2.4–2.6× faster**.

### 6-clip multi-preset comparison (diverse scenes: faces, foliage, aerial, fur, skin, action)

Evaluated on 6 representative 3-second clips (`conversation`, `animated-leaves`, `aerial-landscape`, `animated-fur`, `skin-closeup`, `action`) at 540p→1080p AV1:

| Preset | Model | Precision / Space | PSNR-Y (dB) | SSIM-Y | VMAF | VMAF-NEG | Gain vs Bicubic (NEG) | 3s Clip Med FPS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bicubic` | FFmpeg bicubic | Reference | 39.5448 | 0.967892 | 89.4803 | 86.8421 | — | — |
| `turbo` | `quicksrnet-small-rgb-x2-int8` | **INT8 RGB** | 40.9284 | 0.973564 | 93.5322 | 91.7556 | **+4.91** | **79.7** |
| `rgb-quality` | `quicksrnet-medium-rgb-x2` | **FP16 RGB** | 41.0668 | 0.974025 | 94.1711 | 92.2195 | **+5.38** | 65.9 |
| `realtime` | `quicksrnet-small-y-x2` | **FP16 Y** | 41.1452 | 0.974427 | 94.2263 | 92.3683 | **+5.53** | 79.3 |
| `quality` | `quicksrnet-medium-y-x2` | **FP16 Y** | **41.2086** | **0.974701** | **94.5554** | **92.6080** | **+5.77** | 70.6 |

*(Note: The 3-second clip FPS includes decoder/encoder flush overhead on 90 frames; sustained streaming speeds on 452-frame clips reach 87.5–128.4 FPS as tabulated above.)*

---

## Engineering & reliability verification

- **Model Catalog:** 17 verified models (all BSD-3-Clause, Apache-2.0, or MIT; zero PyTorch dependency; pure-NumPy allowlisted parsers + QNN-optimized CRD→DCR `DepthToSpace`). All 17 pass strict `{"QNNExecutionProvider": 1}` on Hexagon NPU; all 15 FP16 models pass strict `{"DmlExecutionProvider": 1}` on Adreno GPU (quantized QAT INT8 models explicitly require NPU).
- **Pro Media Fidelity:** Verified BT.709/BT.601/full-range color tag preservation (`ffprobe` on MP4 & MKV), strict honest rejection of Media Foundation 10-bit (requiring software `libx265`/`libsvtav1` for verified `yuv420p10le`), multi-audio (`--audio all`), subtitles (`--subtitles copy`), chapters/metadata (`--keep-metadata`), and opt-in `--auto-rotate`, `--preserve-sar`, `--allow-vfr`, and `--hdr-to-sdr`.
- **Crash-Safe Resumable & Batch:** Verified kill-and-resume segment continuation, settings/source-hash mismatch rejection, warm-session LRU reuse, `--skip-existing`, and per-file fault isolation.
- **Documentation:** [Architecture](../../docs/architecture.md) · [Models](../../docs/models.md) · [Benchmarking](../../docs/benchmarking.md) · [Quality](../../docs/quality.md).
