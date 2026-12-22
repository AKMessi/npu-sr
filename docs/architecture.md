# Architecture (v3.0)

```mermaid
flowchart TD
    source[SDR / opt-in HDR, VFR, rotated, multi-stream video] --> decode[FFmpeg D3D11VA hardware decode + BT.709/Lanczos RGB]
    decode --> ringIn[Zero-copy pre-allocated frame ring / depth-2 queue]
    ringIn --> split{Model color space}
    split -->|Luminance NV12| npuY[Hexagon NPU: NHWC uint8->uint8/uint16 Y-SR via cached IoBinding + optional TTA]
    split -->|Luminance NV12| cpuUV[2-thread Oryon CPU: parallel Lanczos U/V]
    split -->|Native RGB 2x/4x| npuRGB[Hexagon NPU: NHWC uint8->uint8/uint16 FP16 or INT8 via cached IoBinding + optional TTA]
    npuY --> ringOut[Pre-allocated output ring / C1 Hann feathered stitch / optional Tukey anti-flicker]
    cpuUV --> ringOut
    npuRGB --> ringOut
    ringOut --> encode[FFmpeg QCOM HW AV1/HEVC/H.264 auto-bitrate or true 10-bit rgb48le/yuv420p10le software]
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
| CLI, 20 presets, and errors | `cli.py`, `errors.py`, `progress.py` |
| Setup, fast WinReg/PDH telemetry, diagnostics | `setup.py`, `install_ffmpeg.py`, `capabilities.py`, `diagnostics.py`, `monitoring.py` |
| Model registry, pure-NumPy readers/exporters (33 models) | `model.py`, `acquire.py`, `acquire_models.py`, `quicksr.py`, `realesrgan.py`, `sota_models.py`, `weights.py` |
| NHWC `uint8→uint8/uint16` specialization & HTP opt-3 | `fast_graph.py`, `cache.py` |
| Geometric self-ensemble (TTA) & Tukey anti-flicker | `enhance_ops.py` |
| Windows ML/QNN bootstrap & cached-IoBinding ORT runtime | `qnn.py`, `runtime.py` |
| Fast NHWC image pipeline & C¹ Hann feathered stitching | `image.py` |
| FFmpeg media fidelity, BT.709/Lanczos RGB, auto-bitrate, 10-bit | `ffmpeg.py` |
| Ordered streaming, NV12/RGB zero-copy enhancers | `video.py`, `planar.py`, `stream.py` |
| Crash-safe resumable video & warm-session batch | `resumable.py`, `batch.py` |
| Timeline validation & resource statistics | `video_validation.py`, `video_stats.py` |
| Benchmarks and quality evaluation | `benchmark.py`, `suite.py`, `video_benchmark.py`, `video_quality.py`, `quality_gate.py` |
| Experimental temporal research | `temporal.py`, `temporal_model.py` |

## Zero-Copy NHWC `uint8 → uint8/uint16` Execution & Quality-Ceiling Ops

On Qualcomm Hexagon HTP, NCHW floating-point tensors incur severe compiler layout
overhead and force CPU float32 normalization/quantization. `fast_graph.py` specializes
any verified static ONNX graph into a cached NHWC graph with
`htp_graph_finalization_optimization_mode=3`:

- **VTCM-aware tiling (`tile_multiple` & `max_full_frame_pixels`):** Full-frame execution
  up to 1080p→4K for lightweight 2× models, and clean 2×2/large VTCM-friendly tiles with
  C¹ raised-cosine Hann overlap feathering (`stitch_tile_feathered`) for deep SOTA models
  (`SAFMN-L`, `RealPLKSR-LN`, `RRDBNet`) so QNN HTP graph finalization never stalls.
- **Native `uint8 → uint16` HTP Precision:** Opset-21 `QuantizeLinear` outputs `uint16`
  (`rgb48le` 16-bit RGB or `yuv420p10le` 10-bit Y) directly from Hexagon HTP both for true
  10-bit archival encoding (`--bit-depth 10`) and for high-precision internal accumulation
  during `--ensemble 2|4` geometric self-ensemble.
- **Cached `IoBinding` & Flip-Average TTA:** `Runtime.run_into()` caches up to 32
  `(in_ptr, out_ptr)` ORT `IoBinding` objects; `NHWCEnsembleRunner` reuses fixed contiguous
  scratch buffers so 2×/4× flip passes hit cached bindings with zero recompilation or heap
  churn and exact zero-bias integer rounding (`65535 == 255 * 257`).
- **Zero-Ghosting Motion-Gated Anti-Flicker (`TemporalStabilizer`):** Computes a 3×3
  max-dilated LR motion mask, an HR residual guard, and a Tukey biweight that reaches exact
  `0.0` at the motion threshold plus instant hard scene-cut reset across 8/10/16-bit paths.
- **Heterogeneous overlap & cold-compile safety:** Lightweight models overlap NPU session
  init with parallel D3D11VA/MF codec probes for ~515 ms warm startup; heavy SOTA models
  (`halo >= 12`) serialize hardware codec probes after NPU init so multi-ten-second cold
  QNN HTP compilation never contends with Windows DXCore/MCDM.
- See [models](models.md), [image pipeline](image-pipeline.md),
  [video pipeline](video-pipeline.md), and [hardware codecs](hardware-codecs.md).
