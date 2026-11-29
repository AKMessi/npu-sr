# Architecture (v2.0)

```mermaid
flowchart TD
    source[SDR / opt-in HDR, VFR, rotated, multi-stream video] --> decode[FFmpeg D3D11VA hardware decode]
    decode --> ringIn[Zero-copy pre-allocated frame ring / depth-2 queue]
    ringIn --> split{Model color space}
    split -->|Luminance NV12| npuY[Hexagon NPU: NHWC uint8-IO Y-SR via ORT IoBinding]
    split -->|Luminance NV12| cpuUV[2-thread Oryon CPU: parallel BICUBIC U/V]
    split -->|Native RGB 2x/4x| npuRGB[Hexagon NPU: NHWC uint8-IO RGB FP16 or AIMET QAT INT8]
    npuY --> ringOut[Pre-allocated output ring / feathered halo stitch]
    cpuUV --> ringOut
    npuRGB --> ringOut
    ringOut --> encode[FFmpeg QCOM Media Foundation AV1/HEVC/H.264 or 10-bit software]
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
| CLI, presets, and errors | `cli.py`, `errors.py`, `progress.py` |
| Setup, fast WinReg/PDH telemetry, diagnostics | `setup.py`, `install_ffmpeg.py`, `capabilities.py`, `diagnostics.py`, `monitoring.py` |
| Model registry, pure-NumPy readers/exporters | `model.py`, `acquire.py`, `acquire_models.py`, `quicksr.py`, `realesrgan.py`, `weights.py` |
| NHWC `uint8`-IO graph specialization & HTP opt-3 | `fast_graph.py`, `cache.py` |
| Windows ML/QNN bootstrap & strict ORT runtime | `qnn.py`, `runtime.py` |
| Fast NHWC image pipeline & feathered stitching | `image.py` |
| FFmpeg media fidelity, 10-bit, color/stream mux | `ffmpeg.py` |
| Ordered streaming, NV12/RGB zero-copy enhancers | `video.py`, `planar.py`, `stream.py` |
| Crash-safe resumable video & warm-session batch | `resumable.py`, `batch.py` |
| Timeline validation & resource statistics | `video_validation.py`, `video_stats.py` |
| Benchmarks and quality evaluation | `benchmark.py`, `suite.py`, `video_benchmark.py`, `video_quality.py`, `quality_gate.py` |
| Experimental temporal research | `temporal.py`, `temporal_model.py` |

## Zero-Copy NHWC `uint8`-IO Execution

On Qualcomm Hexagon HTP, NCHW floating-point tensors incur severe compiler layout
overhead and force CPU float32 normalization/quantization plus 12-tile stitching per
frame. In v2.0, `fast_graph.py` specializes any verified static ONNX graph into a
cached NHWC native `uint8`-I/O graph with `htp_graph_finalization_optimization_mode=3`:

- **Full-frame execution** up to 1080p→4K for lightweight 2× models (1 NPU call per frame
  instead of 12–40 tiles), and up to 540p→4K / 360p→1440p for 4× models.
- **Feathered large-tile NHWC execution** (`stitch_tile_feathered`) for deep 64-channel
  models at high resolution (e.g., 4× Real-ESRGAN 540p→4K), eliminating tile seams.
- **Zero-allocation `Runtime.run_into()`** via ORT `IoBinding` backed by pre-allocated
  frame ring buffers (`pipeline_depth + 4` slots), removing Windows 4K `VirtualAlloc`
  page-fault overhead.
- **Heterogeneous overlap**: For NV12 luminance models (`FastNV12Enhancer`), two Oryon
  CPU threads execute BICUBIC U/V chroma upscaling concurrently while Hexagon NPU
  processes Y. For native RGB models (`FastRGBVideoEnhancer`), FFmpeg's NEON SIMD
  handles NV12↔RGB24 in parallel OS processes while Python passes raw RGB24 bytes
  straight into the NPU with ~0.03 ms host overhead.

## Startup, Telemetry, Reliability, and Contracts

- **Sub-second warm startup**: Registry-based hardware detection (`<1 ms`), native
  `powrprof.dll` power-plan query (`<2 ms`), overlapped NPU session initialization +
  parallel D3D11VA/MF codec probes, and schema-v2 `ContextCache` reuse.
- **Zero-overhead live telemetry**: Native `pdh.dll` `AcceleratorTelemetry` polls
  Windows GPU/NPU/Video Engine utilization counters in `<1 ms` with zero subprocesses.
- **Strict execution proofs**: `--device npu` keeps `session.disable_cpu_ep_fallback=1`
  and ORT kernel profiling verifying exclusively `QNNExecutionProvider` on every load,
  including context cache hits. See [QNN details](qnn.md).
- **Reference-grade media fidelity**: Preserves `color_primaries`, `color_trc`,
  `colorspace`, and `color_range` (`tv` and `pc`) across MP4 (`+write_colr`) and MKV;
  supports true 10-bit `yuv420p10le` software HEVC/AV1, multi-audio (`--audio all`),
  subtitles (`--subtitles copy`), chapters/metadata (`--keep-metadata`), and opt-in
  `--auto-rotate`, `--preserve-sar`, `--allow-vfr`, and `--hdr-to-sdr`.
- **Crash-safe resumable & batch**: `--resume` splits long videos losslessly at IDR
  keyframes with atomic JSON checkpoints and lossless concat + original stream muxing.
  `npu-sr batch` keeps warm NPU sessions alive across same-resolution photos.
- See [models](models.md), [image pipeline](image-pipeline.md),
  [video pipeline](video-pipeline.md), and [hardware codecs](hardware-codecs.md).
