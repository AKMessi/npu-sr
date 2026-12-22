# Models

`npu-sr models list`, `models info IDENTIFIER`, and `models download IDENTIFIER`
inspect and acquire hash-verified static ONNX graphs constructed purely via NumPy
(no PyTorch, OpenCV, or TensorFlow runtime dependency). Every downloaded checkpoint is
verified against its pinned SHA256 digest before allowlisted weight extraction. No model
weights are committed to git or shipped in wheels.

## Model Registry (41 Verified Enhancement Models + 2 On-Demand NPU Face Models)

| Identifier | Task | Scale | Color | Precision | Category | License |
| --- | --- | --- | --- | --- | --- | --- |
| `quicksrnet-small-y-x2` | upscale | 2× | Y (NV12) | FP16 / W8A16 / W8A8 | realtime | BSD-3-Clause |
| `quicksrnet-medium-y-x2` | upscale | 2× | Y (NV12) | FP16 / W8A16 / W8A8 | quality | BSD-3-Clause |
| `quicksrnet-small-rgb-x2` | upscale | 2× | RGB | FP16 / W8A16 / W8A8 | fast | BSD-3-Clause |
| `quicksrnet-small-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **turbo** | BSD-3-Clause |
| `quicksrnet-medium-rgb-x2` | upscale | 2× | RGB | FP16 / W8A16 / W8A8 | balanced | BSD-3-Clause |
| `quicksrnet-medium-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **fast** | BSD-3-Clause |
| `quicksrnet-large-rgb-x2` | upscale | 2× | RGB | FP16 / W8A16 / W8A8 | quality | BSD-3-Clause |
| `quicksrnet-large-rgb-x2-int8` | upscale | 2× | RGB | **INT8 QAT (W8A8)** | **fast-qual** | BSD-3-Clause |
| `quicksrnet-medium-rgb-x4` | upscale | 4× | RGB | FP16 / W8A16 / W8A8 | 4x | BSD-3-Clause |
| `quicksrnet-large-rgb-x4` | upscale | 4× | RGB | FP16 / W8A16 / W8A8 | 4x | BSD-3-Clause |
| `quicksrnet-large-rgb-x4-int8` | upscale | 4× | RGB | **INT8 QAT (W8A8)** | **4x-fast** | BSD-3-Clause |
| `span-ch52-x2` | upscale | 2× | RGB | FP16 / **W8A16** / **W8A8** | **ultra** | Apache-2.0 |
| `span-ch52-x4` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | **4x-qual** | Apache-2.0 |
| `span-nomos-x2` | upscale | 2× | RGB | FP16 / **W8A16** / **W8A8** | **restore** | CC-BY-4.0 |
| `clear-reality-x4` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | **restore** | Apache-2.0 |
| `clear-reality-soft-x4` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | **restore** | Apache-2.0 |
| `nomos-span-x4` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | **restore** | CC-BY-4.0 |
| `edsr-base-x2` | upscale | 2× | RGB | FP16 / **W8A16** / **W8A8** | ultra | Apache-2.0 |
| `edsr-base-x4` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | 4x | Apache-2.0 |
| `safmn-l-x2` | upscale | 2× | RGB | FP16 (HTP, opset-17) | **cinema** | Apache-2.0 |
| `safmn-l-x4` | upscale | 4× | RGB | FP16 (HTP, opset-17) | **4x-ultra** | Apache-2.0 |
| `realplksr-ln-x2` | upscale | 2× | RGB | FP16 / **W8A16** / **W8A8** | **ceiling** | MIT |
| `realplksr-ln-x4` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | **4x-ceil** | MIT |
| `nomos-webphoto-plksr-x4` | upscale | 4× | RGB | FP16 (HTP, opset-18) | **restore** | CC-BY-4.0 |
| `denoise-plksr-x1` | **denoise** | **1×** | RGB | FP16 (HTP, opset-18) | **denoise** | CC-BY-4.0 |
| `deh264-plksr-x1` | **denoise** | **1×** | RGB | FP16 (HTP, opset-18) | **denoise** | CC-BY-4.0 |
| `realesr-animevideo-x2` | upscale | 2× | RGB | FP16 / W8A16 / W8A8 | **anime** | BSD-3-Clause |
| `realesr-animevideov3-x4` | upscale | 4× | RGB | FP16 / W8A16 / W8A8 | **anime** | BSD-3-Clause |
| `realesr-general-x4v3` | upscale | 4× | RGB | FP16 / **W8A16** / **W8A8** | **restore** | BSD-3-Clause |
| `realesrgan-x4-anime-6b` | upscale | 4× | RGB | FP16 (HTP) | **anime** | BSD-3-Clause |
| `realesrgan-x2plus` | upscale | 2× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `nomos-esrgan-x2` | upscale | 2× | RGB | FP16 (HTP) | **restore** | CC-BY-4.0 |
| `realesrnet-x4plus` | upscale | 4× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `realesrgan-x4plus` | upscale | 4× | RGB | FP16 (HTP) | **restore** | BSD-3-Clause |
| `nomos2-esrgan-x4` | upscale | 4× | RGB | FP16 (HTP) | **restore** | CC-BY-4.0 |
| `dncnn-25` | denoise | 1× | Y | FP16 (HTP) | denoise | MIT |
| `espcn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `espcn-x2-256` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `fsrcnn-small-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `fsrcnn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |
| `lapsrn-x2` | upscale | 2× | Y | FP16 (HTP) | legacy | Apache-2.0 |

### On-Demand Auxiliary NPU Face Restoration Models (`--face-restore 0.0..1.0`)

| Asset | Role | Resolution | Hexagon NPU Latency | License |
| --- | --- | --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | Face + 5-landmark detector | 640×640 | **~3.5 ms (280+ FPS)** | Apache-2.0 |
| `GFPGANv1.4.onnx` | Fidelity-controlled face restoration | 512×512 | **~590–700 ms/face** (cached QNN context) | Apache-2.0 |

All **41 enhancement models** plus both auxiliary face models pass strict single-kernel
`QNNExecutionProvider` verification on Hexagon HTP with `session.disable_cpu_ep_fallback=1`.

## Dynamic NPU Mixed-Precision (`--precision fp16|w8a16|w8a8`)

`src/npu_sr/quantize.py` synthesizes a deterministic 6-image 128×128 natural-spectrum
calibration set (`~0.5 s` on CPU, cached forever, zero PyTorch, zero external files) and
builds per-channel `INT8` weight / `INT32` QDQ bias / `UINT16` (`w8a16`) or `UINT8` (`w8a8`)
activation NHWC graphs:

- **`--precision w8a16`:** 1.4×–1.7× faster than FP16 at **40–59.5 dB PSNR** (`0.08–1.7/255` MAE,
  visually indistinguishable; supports true 10-bit/16-bit output).
- **`--precision w8a8`:** 2.0×–4.8× faster than FP16 (**`span-ch52-x2` jumps from 9.2 → 43.9 FPS**
  at **44.69 dB**; `realplksr-ln-x2` jumps `2.34×` at **39.59 dB**; `quicksrnet-large-rgb-x2`
  hits **147.6 FPS** at **53.78 dB**).
- **Fail-closed safety guards:** Deep 23-block RRDBNets (>150 Convs) and `Erf`/`Softplus` ops
  (`SAFMN-L`, `RealPLKSR-GN`) reject quantized mode cleanly instead of suffering silent brightness
  drift or CPU fallback; use `--stage2-precision w8a8` on chained `restore-cinema` pipelines to
  keep Stage 1 RRDBNet in exact FP16 while running Stage 2 SPAN at 4.8× INT8 speed.

## Choosing a Preset (26 Presets)

- **Fastest 2× video:** `realtime` (`quicksrnet-small-y-x2`, ~128 FPS 1080p), `turbo` (INT8 RGB),
  `fast-quality` (`quicksrnet-large-rgb-x2-int8`, 59 FPS 1080p).
- **SOTA 2× everyday & archival ceiling:** `ultra` (`span-ch52-x2`), `cinema` (`safmn-l-x2` + 2× TTA),
  `ceiling` (`realplksr-ln-x2` + 2× TTA, **41.59 dB / 97.05 VMAF** with 10-bit AV1).
- **4× SOTA ladder:** `4x-fast`, `4x-quality` (`span-ch52-x4`), `4x-ultra` (`safmn-l-x4`),
  `4x-ceiling` (`realplksr-ln-x4` + 4× TTA).
- **2025 Blind Restoration & Chained Cinema (`restore-*`):**
  - `restore-fast` (`clear-reality-x4` — **~50 FPS FP16 / 69 FPS W8A16 / 175 FPS W8A8** 4× blind restore!)
  - `restore-soft` (`clear-reality-soft-x4` — gentler organic restoration)
  - `restore-filmic` (`nomos2-esrgan-x4` — 2025 natural filmic micro-texture 4× RRDBNet)
  - `restore-cinema` (`realesrgan-x2plus → span-ch52-x2` chained in RAM with zero intermediate disk encode!)
  - `restore-2x` (`span-nomos-x2`), `restore` (`realesr-general-x4v3`), `restore-pro` (`realesrgan-x4plus`)
- **1× Neural Video/Photo Cleanup:** `denoise-pro` (`denoise-plksr-x1`), `deh264` (`deh264-plksr-x1`).
- **Anime:** `anime-2x`, `anime`, `anime-pro`.

## Provenance and Licensing

Exact upstream URLs, revisions, licenses, and pinned SHA256 digests are recorded in
[`acquire_models.py`](../src/npu_sr/acquire_models.py), [`face_restore.py`](../src/npu_sr/face_restore.py),
and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
