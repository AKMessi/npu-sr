# Models

`npu-sr models list`, `models info IDENTIFIER`, and `models download IDENTIFIER`
inspect and acquire hash-verified static ONNX graphs constructed purely via NumPy
(no PyTorch or TensorFlow runtime dependency). Every downloaded checkpoint is verified
against its pinned SHA256 digest before allowlisted weight extraction. No model weights
are committed to git or shipped in wheels.

## Model Registry (33 Verified Models)

| Identifier | Task | Scale | Color | Precision | Category | License |
| --- | --- | --- | --- | --- | --- | --- |
| `quicksrnet-small-y-x2` | upscale | 2× | Y (NV12) | FP16 (HTP) | realtime | BSD-3-Clause |
| `quicksrnet-medium-y-x2` | upscale | 2× | Y (NV12) | FP16 (HTP) | quality | BSD-3-Clause |
| `quicksrnet-small-rgb-x2` | upscale | 2× | RGB | FP16 (HTP) | fast | BSD-3-Clause |
| `quicksrnet-small-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **turbo** | BSD-3-Clause |
| `quicksrnet-medium-rgb-x2` | upscale | 2× | RGB | FP16 (HTP) | balanced | BSD-3-Clause |
| `quicksrnet-medium-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **fast** | BSD-3-Clause |
| `quicksrnet-large-rgb-x2` | upscale | 2× | RGB | FP16 (HTP) | quality | BSD-3-Clause |
| `quicksrnet-large-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **fast-qual** | BSD-3-Clause |
| `quicksrnet-medium-rgb-x4` | upscale | 4× | RGB | FP16 (HTP) | 4x | BSD-3-Clause |
| `quicksrnet-large-rgb-x4` | upscale | 4× | RGB | FP16 (HTP) | 4x | BSD-3-Clause |
| `quicksrnet-large-rgb-x4-int8` | upscale | 4× | RGB | **INT8 QAT (W8A8)** | **4x-fast** | BSD-3-Clause |
| `span-ch52-x2` | upscale | 2× | RGB | FP16 (HTP) | **ultra** | Apache-2.0 |
| `span-ch52-x4` | upscale | 4× | RGB | FP16 (HTP) | **4x-qual** | Apache-2.0 |
| `span-nomos-x2` | upscale | 2× | RGB | FP16 (HTP) | **restore** | CC-BY-4.0 |
| `edsr-base-x2` | upscale | 2× | RGB | FP16 (HTP) | ultra | Apache-2.0 |
| `edsr-base-x4` | upscale | 4× | RGB | FP16 (HTP) | 4x | Apache-2.0 |
| `safmn-l-x2` | upscale | 2× | RGB | FP16 (HTP, opset-17) | **cinema** | Apache-2.0 |
| `safmn-l-x4` | upscale | 4× | RGB | FP16 (HTP, opset-17) | **4x-ultra** | Apache-2.0 |
| `realplksr-ln-x2` | upscale | 2× | RGB | FP16 (HTP, opset-17) | **ceiling** | MIT |
| `realplksr-ln-x4` | upscale | 4× | RGB | FP16 (HTP, opset-17) | **4x-ceil** | MIT |
| `realesr-animevideo-x2` | upscale | 2× | RGB | FP16 (HTP) | **anime** | BSD-3-Clause |
| `realesr-animevideov3-x4` | upscale | 4× | RGB | FP16 (HTP) | **anime** | BSD-3-Clause |
| `realesr-general-x4v3` | upscale | 4× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `realesrgan-x4-anime-6b` | upscale | 4× | RGB | FP16 (HTP) | **anime** | BSD-3-Clause |
| `realesrgan-x2plus` | upscale | 2× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `realesrnet-x4plus` | upscale | 4× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `realesrgan-x4plus` | upscale | 4× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `dncnn-25` | denoise | 1× | Y | FP16 (HTP) | denoise | MIT |
| `espcn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `espcn-x2-256` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `fsrcnn-small-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `fsrcnn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `lapsrn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |

All **33 models** pass strict single-kernel `QNNExecutionProvider` verification on Hexagon
HTP with `session.disable_cpu_ep_fallback=1`. All 29 floating-point models also support
`DmlExecutionProvider` (Adreno GPU); the 4 AIMET QAT INT8 models specifically target the
Hexagon NPU's 45 TOPS INT8 HTP tensor engine.

## Choosing a Model / Preset (20 Presets)

- **Fastest 2× video (`--preset realtime` / `--preset turbo`):**
  `quicksrnet-small-y-x2` (NV12, ~128 FPS 1080p, 33 FPS 4K) and `quicksrnet-small-rgb-x2-int8`
  (INT8 RGB, 1.77 ms NPU, 24.6 ms 4K photos).
- **Fast high-quality 3-ch RGB (`--preset fast-quality`):**
  `quicksrnet-large-rgb-x2-int8` — official AIMET QAT INT8 with anchor residual skip (~59 FPS
  540p→1080p, ~14.5 FPS 1080p→4K @ auto 40–50M, eliminates Medium RGB's synthetic-texture collapse).
- **SOTA 2× everyday & archival ceiling (`--preset ultra`, `cinema`, `ceiling`):**
  - `ultra`: `span-ch52-x2` (CVPRW 2024 1st Place, 4.7 FPS 1080p; all-time 24-clip PSNR/SSIM
    record; pairs cleanly with `--bit-depth 10 --encode software --codec av1 --quality 14`).
  - `cinema`: `safmn-l-x2` + 2× self-ensemble (ICCV 2023 multi-scale attention).
  - `ceiling`: `realplksr-ln-x2` + 2× self-ensemble (CVPR 2024 17×17 partial large kernel;
    **41.59 dB / 97.05 VMAF** with true 10-bit AV1 CRF14).
- **4× SOTA ladder (`--preset 4x`, `4x-fast`, `4x-quality`, `4x-ultra`, `4x-ceiling`):**
  - `4x-fast`: `quicksrnet-large-rgb-x4-int8` (~43 FPS 270p→1080p, 3.8 ms NPU, `+0.21 dB` over `4x`).
  - `4x-quality`: `span-ch52-x4` (**18.0 FPS** 270p→1080p, 48 ms NPU, `+0.54 dB / +2.48 VMAF` over `4x`).
  - `4x-ultra`: `safmn-l-x4` (3.1 FPS, `+0.80 dB / +3.37 VMAF` over `4x`).
  - `4x-ceiling`: `realplksr-ln-x4` + 4× self-ensemble (**35.90 dB / 88.12 VMAF**, `+1.04 dB / +5.53 VMAF`
    over `4x`, `+3.14 dB / +30.0 VMAF` over bicubic 4×).
- **Anime & blind restoration (`anime-2x`, `anime`, `anime-pro`, `restore-2x`, `restore`, `restore-pro`):**
  - `anime-2x` (`realesr-animevideo-x2`, 10.1 FPS), `anime` (`realesr-animevideov3-x4`, 27.3 FPS),
    `anime-pro` (`realesrgan-x4-anime-6b`, 6-block RRDBNet, 4.7 FPS).
  - `restore-2x` (`span-nomos-x2`, 2× JPEG/compression rescue), `restore` (`realesr-general-x4v3`),
    `restore-pro` (`realesrgan-x4plus`, 23-block RRDBNet, 1.8 FPS). Both `realesr-general-x4v3` and
    `realesrgan-x4plus` support `--denoise-strength 0.0..1.0` DNI blending. Combine with
    `--temporal-stabilize 0.25` to lock static background textures without ghosting.

## Provenance and Licensing

Exact upstream URLs, revisions, licenses, and pinned SHA256 digests are recorded in
[`acquire_models.py`](../src/npu_sr/acquire_models.py) and
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). All exports apply exact QNN-native
structural rewrites (CRD→DCR `DepthToSpace`/`SpaceToDepth`, float64 `Conv3XC` fusion,
`PRelu(0.2)`, opset-17 `LayerNormalization`) without retraining.
