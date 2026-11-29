# Models

`npu-sr models list`, `models info IDENTIFIER`, and `models download IDENTIFIER`
inspect and acquire hash-verified static ONNX graphs constructed purely via NumPy
(no PyTorch or TensorFlow runtime dependency). Every downloaded checkpoint is verified
against its pinned SHA256 digest before allowlisted weight extraction. No model weights
are committed to git or shipped in wheels.

## Model Registry (17 Verified Models)

| Identifier | Task | Scale | Color | Precision | Category | License |
| --- | --- | --- | --- | --- | --- | --- |
| `quicksrnet-small-y-x2` | upscale | 2× | Y (NV12) | FP16 (HTP) | realtime | BSD-3-Clause |
| `quicksrnet-medium-y-x2` | upscale | 2× | Y (NV12) | FP16 (HTP) | quality | BSD-3-Clause |
| `quicksrnet-small-rgb-x2` | upscale | 2× | RGB | FP16 (HTP) | fast | BSD-3-Clause |
| `quicksrnet-small-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **turbo** | BSD-3-Clause |
| `quicksrnet-medium-rgb-x2` | upscale | 2× | RGB | FP16 (HTP) | balanced | BSD-3-Clause |
| `quicksrnet-medium-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **fast** | BSD-3-Clause |
| `quicksrnet-large-rgb-x2` | upscale | 2× | RGB | FP16 (HTP) | quality | BSD-3-Clause |
| `quicksrnet-medium-rgb-x4` | upscale | 4× | RGB | FP16 (HTP) | 4x | BSD-3-Clause |
| `quicksrnet-large-rgb-x4` | upscale | 4× | RGB | FP16 (HTP) | 4x | BSD-3-Clause |
| `realesr-animevideov3-x4` | upscale | 4× | RGB | FP16 (HTP) | **anime** | BSD-3-Clause |
| `realesr-general-x4v3` | upscale | 4× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `dncnn-25` | denoise | 1× | Y | FP16 (HTP) | denoise | MIT |
| `espcn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `espcn-x2-256` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `fsrcnn-small-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `fsrcnn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `lapsrn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |

All 17 models pass strict single-kernel `QNNExecutionProvider` verification on Hexagon
HTP with `session.disable_cpu_ep_fallback=1`. All 15 floating-point models also execute
on `DmlExecutionProvider` (Adreno GPU); the two INT8 QAT models specifically target the
Hexagon NPU's 45 TOPS INT8 HTP tensor engine.

## Choosing a Model / Preset

- **Fastest 2× video (`--preset realtime`, default on Snapdragon X):**
  `quicksrnet-small-y-x2` in native NV12 NHWC `uint8`-IO — saturates QCOM AV1 hardware
  encoding (~125–128 FPS at 540p→1080p, real-time 4K30+ at 1080p→4K) with +2.0 dB PSNR /
  +6.0 VMAF over bicubic.
- **Fastest native 3-channel RGB & 4K photos (`--preset turbo`):**
  `quicksrnet-small-rgb-x2-int8` and `quicksrnet-medium-rgb-x2-int8` — official Qualcomm
  AIMET QAT W8A8 weights + per-channel `.encodings` + analytical `[0, 1]` `Hardtanh`
  `uint8` activations (~1.4–2.0 ms at 540p, ~32–35 ms end-to-end for 1080p→4K images,
  ~46–50 dB fidelity to FP16).
- **Highest-fidelity clean 2× (`--preset quality` / `--preset rgb-quality`):**
  `quicksrnet-medium-y-x2` (NV12, ~95 FPS at 540p→1080p), `quicksrnet-medium-rgb-x2`
  (native RGB, ~70 FPS), or `quicksrnet-large-rgb-x2` (64-channel with anchor residual).
- **Fast 4× clean upscaling (`--preset 4x`):**
  `quicksrnet-medium-rgb-x4` (~119 FPS at 270p→1080p) and `quicksrnet-large-rgb-x4`.
- **Anime & illustration 4× (`--preset anime`):**
  `realesr-animevideov3-x4` (Real-ESRGAN `SRVGGNetCompact`, 16 conv layers, 64 channels,
  ~27 FPS at 270p→1080p on Hexagon NPU).
- **Noisy / compressed real-world photos & footage (`--preset restore`):**
  `realesr-general-x4v3` (32 conv layers, 64 channels) with adjustable
  `--denoise-strength 0.0..1.0` Deep Network Interpolation (DNI) blending cleanly with
  `realesr-general-wdn-x4v3`.

## Provenance and Licensing

Exact upstream URLs, revisions, licenses, and pinned SHA256 digests are recorded in
[`acquire_models.py`](../src/npu_sr/acquire_models.py) and
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). All QuickSRNet and Real-ESRGAN
exports apply an exact CRD-to-DCR `DepthToSpace` channel permutation for native HTP
acceleration without retraining.
