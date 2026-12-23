# NPU-SR Universal Command & Model Selection Guide

> **For both humans and AI agents (Claude, ChatGPT, Gemini, Codex, Cursor, T3 Code):**
> This single document is the complete, code-verified playbook for picking the exact optimal
> `npu-sr` command, preset, model, NPU precision, enhancement knobs, and encoding flags for any
> video, photo, or batch folder on Qualcomm Snapdragon X Hexagon NPUs (and CPU fallback).

---

## 1. Agent Intake Workflow (Run Before Choosing a Command)

Never guess flags for a video file. Inspect the input with `ffprobe` first, then map each field
directly to the required flags below.

```powershell
ffprobe -v error -show_format -show_streams -of json "INPUT_FILE"
```

### Auto-Map `ffprobe` Findings → Required Flags

| `ffprobe` Signal | Required `npu-sr video` Flag(s) | Why |
| --- | --- | --- |
| `r_frame_rate != avg_frame_rate` (non-standard phone VFR like `2991/100` vs `30/1`, or true VFR) | `--allow-vfr` | Normalizes VFR to clean CFR; preserves exact standard coded rates (`25/1` PAL VCD/DVD) without frame doubling. |
| `sample_aspect_ratio` is NOT `1:1` or `N/A` (e.g. `178:163`, `12:11`, `4:3`, `32:27` PAL/NTSC VCD/DVD) | `--preserve-sar` (and add `--target 1080p` to bake exact square `1:1` pixels, e.g. `1442x1080`) | Without `--preserve-sar`, `npu-sr` fails closed on anamorphic inputs. Combining `--preserve-sar --target 1080p` outputs true square pixels (`setsar=1`) that play at the exact aspect ratio on every TV/phone. |
| `rotation` in `side_data_list` or `tags.rotate` is `90`, `180`, or `270` | `--auto-rotate` | Rotates pixels upright before upscaling instead of rejecting rotated smartphone clips. |
| `color_transfer` is `smpte2084` (HDR10) or `arib-std-b67` (HLG) | `--hdr-to-sdr` | Tone-maps HDR10/HLG via Hable → BT.709 SDR before neural enhancement. |
| `color_space` is `unknown`, `bt470bg`, `smpte170m` (old SD AVI/VCD/DVD/camcorder) and target is HD (`720p`/`1080p`/`4k`) | `--color-standard bt709` | Converts legacy SD / full-range MJPEG cleanly to modern BT.709 TV range with explicit `+write_colr` tags. |
| `audio` codec is `mp2`, `pcm_*`, `adpcm_*`, `wmav2`, `vorbis`, `opus`, etc. AND output is `.mp4` | `--audio auto` (or `--audio aac`) | Auto-transcodes MP4-incompatible legacy audio to `192k AAC` (`+faststart`) while stream-copying already compatible AAC/AC-3 audio. |
| Multiple audio tracks or subtitle tracks you want to keep | `--audio all` and/or `--subtitles copy` + `--keep-metadata` (use `.mkv` for PGS/ASS/multi-codec subs) | Default is `--audio copy` (first audio track only) and `--subtitles none`. |
| Source duration > 5 minutes OR heavy model (`restore-cinema`, `restore-filmic`, `restore-pro`, `ceiling`, `4x-ceiling`, `--face-restore`) | `--resume --segment-seconds 60` (or `90`) | Crash-safe keyframe-aligned checkpointing. Re-running the exact same command resumes from the last finished segment. |
| Scratched/corrupt optical disc `.DAT`/`.VOB`/`.MPG` with broken PTS/DTS jumps (causes `-c:v copy` mux errors during `--resume`) | Run 3-second lossless pre-repair first (see [Section 7, Recipe 5](#recipe-5-palntsc-vcd-dat--dvd-vob--scratched-optical-discs--1080p)) | Fixes broken disc timestamps bit-for-bit (`libx264 -crf 0` + `aresample=async=1:first_pts=0`) before NPU restoration. |
| Output wants universal compatibility (WhatsApp, iOS, Smart TVs, Discord, older PCs) | `--encode software --codec h264 --quality 16` (or `--codec h264` HW) | Default preset codec is `av1`, which is best for size/quality on modern devices but won't play on older TVs/WhatsApp without re-encoding. |

### Quick Hardware Readiness Check (First Time on a Machine)

```powershell
npu-sr doctor
```

- If `QNN status: ready` → use `--device npu` (or omit `--device`, NPU is automatic on Snapdragon X).
- If running on x64 Windows or Linux (no Qualcomm NPU) → add `--device cpu --decode software --encode software`.

---

## 2. Master Decision Matrix (Use Case → Exact Best Command Strategy)

Pick the row that matches the **source quality and goal** — NOT just the resolution!

> **Golden Rule of Super-Resolution:**
> - **Clean sources** (clean Bluray/streaming/camera/CG/screenshots) → use **Clean-SR models** (`realtime`, `fast-quality`, `ultra`, `cinema`, `ceiling`, `4x-quality`, `4x-ceiling`).
> - **Degraded / compressed / blurry / noisy / old sources** (240p–480p AVI, VCD, DVD, VHS, blocky YouTube, heavy H.264/JPEG) → **NEVER use Clean-SR models** (they sharpen compression blocks and noise!). Use **Blind Restoration models** (`restore-fast`, `restore-soft`, `restore-filmic`, `restore-cinema`, `restore-pro`, `restore-2x`, `deh264`, `denoise-pro`).

| Use Case / Source Material | Speed vs Quality Tier | Best Preset / Model | Precision | Key Extra Flags | Expected Speed (Snapdragon X Plus)* |
| --- | --- | --- | --- | --- | --- |
| **Clean 540p/720p/1080p → 2×** (fastest real-time) | Fastest (128+ FPS) | `--preset realtime` (`quicksrnet-small-y-x2`) | `fp16` (default) | *(none — default command)* | **~128 FPS** (540p→1080p), **~33 FPS** (1080p→4K) |
| **Clean 540p/720p/1080p → 2×** (fast RGB, high quality) | Fast + Sharp | `--preset fast-quality` (`quicksrnet-large-rgb-x2-int8`) | QAT INT8 | `--bitrate auto` (built-in) | **~59 FPS** (540p→1080p) |
| **Clean 720p/1080p → 2×** (best everyday SOTA balance) | **Sweet Spot** | `--preset ultra` (`span-ch52-x2`) | `--precision w8a8` or `w8a16` | `w8a8` = **4.77× faster** @ 44.7 dB; `w8a16` = 1.53× @ 46.6 dB | **~44 FPS** (`w8a8`, 480p→960p), **~14 FPS** (`w8a16`) |
| **Clean 720p/1080p → 2×** (absolute archival ceiling) | Max Ceiling | `--preset ceiling` (`realplksr-ln-x2`, 2× TTA) | `fp16` | `--bit-depth 10 --encode software --codec av1 --quality 14 --encode-preset medium` | **41.59 dB / 97.05 VMAF** (archival offline) |
| **Clean 270p/360p/480p → 4×** (fast SOTA) | Fast 4× | `--preset 4x-quality` (`span-ch52-x4`) | `--precision w8a16` or `w8a8` | `--target 1080p` if needed | Very fast in `w8a8`/`w8a16` |
| **Clean 270p/360p/480p → 4×** (absolute 4× ceiling) | Max 4× Ceiling | `--preset 4x-ceiling` (`realplksr-ln-x4`, 4× TTA) | `fp16` | `--bit-depth 10 --encode software --codec av1 --quality 14` | **35.90 dB / 88.12 VMAF** (archival offline) |
| **Compressed Web / YouTube / H.264 270p–480p → 1080p** | Fast Blind Restore | `--preset restore-fast` (`clear-reality-x4`) | `--precision w8a16` or `fp16` | `--target 1080p --audio auto` (`w8a8` hits **175 FPS**!) | **~50 FPS** (`fp16`), **~69 FPS** (`w8a16`), **~175 FPS** (`w8a8`) |
| **Compressed Web / Natural / Gentle 4× Restore** | Organic / Soft | `--preset restore-soft` (`clear-reality-soft-x4`) | `--precision w8a16` or `fp16` | `--target 1080p --audio auto` | **~50–69 FPS** (320×240→1280×960) |
| **Compressed 720p/1080p → 2× Restore** (JPEG/H.264 cleanup + 2×) | Fast 2× Restore | `--preset restore-2x` (`span-nomos-x2`) | `--precision w8a16` or `w8a8` | `--temporal-stabilize 0.2` if flickery | Fast SPAN architecture |
| **Old Family `.AVI` / VHS / 240p–480p Camcorder → 1080p** | **Best Quality (Cinema)** | `--preset restore-cinema` (`realesrgan-x2plus → span-ch52-x2` in RAM) | `--stage2-precision w8a8` | `--multi-frame 0.5 --color-standard bt709 --target 1080p --audio auto --allow-vfr --resume` (+ `--face-restore 0.55` for close-up portraits) | **~6.1 FPS** (320×240→1280×960, 2-stage in RAM) |
| **PAL/NTSC VCD `.DAT` / DVD `.VOB` → 1080p** | **Best Quality (Disc)** | `--preset restore-cinema` | `--stage2-precision w8a8` | `--multi-frame 0.6 --preserve-sar --target 1080p --color-standard bt709 --audio auto --decode software --encode software --codec h264 --quality 16 --resume` | ~4–6 FPS; outputs exact `1442×1080` square pixels |
| **Film / Grainy / Severe Compression 4× Restore** | Filmic Texture | `--preset restore-filmic` (`nomos2-esrgan-x4`) | `fp16` ONLY | `--multi-frame 0.5 --temporal-stabilize 0.25 --target 1080p` | 23-block RRDBNet (offline quality) |
| **Heavy Blind Restore (Max Sharpness / Detail Reconstruction)** | Heavy RRDBNet | `--preset restore-pro` (`realesrgan-x4plus`) | `fp16` ONLY | Optional `--denoise-strength 0.3..0.8` (DNI blend) | 23-block RRDBNet (offline quality) |
| **1× Neural Denoising (keep native resolution, remove sensor noise)** | 1× Pro Denoise | `--preset denoise-pro` (`denoise-plksr-x1`) | `fp16` ONLY | `--multi-frame 0.5` for noisy video | 2025 RealPLKSR-GN 1× denoiser |
| **1× H.264 / Macroblock / Banding Cleanup (keep native resolution)** | 1× Pro Deblock | `--preset deh264` (`deh264-plksr-x1`) | `fp16` ONLY | Great as Stage 1 with `--stage2-model span-ch52-x2`! | 2025 RealPLKSR-GN 1× deblocker |
| **Anime / Cartoons 720p/1080p → 2×** | Fast Anime 2× | `--preset anime-2x` (`realesr-animevideo-x2`) | `--precision w8a16` or `fp16` | `--temporal-stabilize 0.2` if line shimmer | Fast compact anime video network |
| **Anime / Cartoons 360p/480p → 4×** | Fast Anime 4× | `--preset anime` (`realesr-animevideov3-x4`) | `--precision w8a16` or `fp16` | `--target 1080p` or `4k` | Fast compact anime 4× network |
| **Anime / Cartoons 360p/480p → 4× (Max Quality)** | Pro Anime 4× | `--preset anime-pro` (`realesrgan-x4-anime-6b`) | `fp16` ONLY | `--target 1080p` or `4k` (do NOT use `--face-restore`) | 6-block RRDBNet dedicated to anime |
| **Old / Blurry Portrait Photo** | Photo Restore + Face | `npu-sr upscale --model clear-reality-x4` or `nomos2-esrgan-x4` | `fp16` | `--face-restore 0.6 --device npu` | Seconds per image |
| **Clean High-Res Photo 2× / 4×** | Photo Ceiling | `npu-sr upscale --model realplksr-ln-x2` (or `-x4`) | `fp16` | `--ensemble 2` (or `4`) `--device npu` | Seconds per image |

*\*Measured on Snapdragon X Plus (`X1P-42-100`) on battery power. Snapdragon X Elite / X2 Elite Extreme achieve ~1.5×–2.5× higher FPS (e.g., 222 FPS on `realtime`).*

---

## 3. Complete 26-Preset Reference (`--preset <name>`)

Every preset below comes verbatim from [`src/npu_sr/video.py`](../src/npu_sr/video.py). Any explicit CLI flag overrides the preset's defaults.

| Preset | Model (`stage2_model`) | Scale | Frames | Ensemble | Temporal Stab | Codec / Bitrate | Best For |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `realtime` *(default on NPU)* | `quicksrnet-small-y-x2` | 2× | `nv12` | 1× | 0.0 | `av1` / `8M` | Fastest 128–222 FPS live/everyday 2× video |
| `balanced` *(default on CPU)* | `quicksrnet-small-y-x2` | 2× | `nv12` | 1× | 0.0 | `h264` / `8M` | Balanced 2× NV12 fallback |
| `quality` | `quicksrnet-medium-y-x2` | 2× | `nv12` | 1× | 0.0 | `av1` / `8M` | Faster than RGB, sharper than `realtime` |
| `turbo` | `quicksrnet-small-rgb-x2-int8` | 2× | `rgb24` | 1× | 0.0 | `av1` / `8M` | Ultra-fast INT8 full-RGB 2× |
| `rgb-quality` | `quicksrnet-medium-rgb-x2` | 2× | `rgb24` | 1× | 0.0 | `av1` / `8M` | Full-RGB medium QuickSRNet 2× |
| `fast-quality` | `quicksrnet-large-rgb-x2-int8` | 2× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Best speed/quality 2× RGB (59 FPS 1080p, 91+ VMAF) |
| `ultra` | `span-ch52-x2` | 2× | `rgb24` | 1× | 0.0 | `av1` / `auto` | CVPRW 2024 NTIRE 1st-place SPAN 2× (pair with `--precision w8a8` for 4.8× speed!) |
| `cinema` | `safmn-l-x2` | 2× | `rgb24` | **2×** | 0.0 | `av1` / `auto` | ICCV 2023 SAFMN-L + 2× TTA 2× quality |
| `ceiling` | `realplksr-ln-x2` | 2× | `rgb24` | **2×** | 0.0 | `av1` / `auto` | **Absolute 2× clean SR ceiling** (17×17 PLK + 2× TTA) |
| `4x` | `quicksrnet-medium-rgb-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `8M` | Fast basic 4× RGB |
| `4x-fast` | `quicksrnet-large-rgb-x4-int8` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Fast AIMET INT8 4× RGB |
| `4x-quality` | `span-ch52-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | SOTA fast 4× clean SR (supports `w8a16`/`w8a8`) |
| `4x-ultra` | `safmn-l-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | ICCV 2023 SAFMN-L 4× clean SR |
| `4x-ceiling` | `realplksr-ln-x4` | 4× | `rgb24` | **4×** | 0.0 | `av1` / `auto` | **Absolute 4× clean SR ceiling** (17×17 PLK + 4× TTA) |
| `restore-2x` | `span-nomos-x2` | 2× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Fast 2× JPEG/H.264 blind restoration |
| `restore` | `realesr-general-x4v3` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Compact 4× blind restore (supports `--denoise-strength`, `w8a16`, `w8a8`) |
| `restore-fast` | `clear-reality-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | **2025 realtime 4× blind restore** (~50 FPS FP16, 69 FPS W8A16, 175 FPS W8A8) |
| `restore-soft` | `clear-reality-soft-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | 2025 gentler, natural-textured 4× blind restore |
| `restore-pro` | `realesrgan-x4plus` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Classic 23-block Real-ESRGAN 4× (supports `--denoise-strength`) |
| `restore-filmic` | `nomos2-esrgan-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | **2025 Nomos2 4× RRDBNet** — natural filmic micro-texture, less waxy than x4plus |
| `restore-cinema` | `realesrgan-x2plus` → `span-ch52-x2` | **4×** (2×→2×) | `rgb24` | 1× | **0.25** | `av1` / `auto` | **Best legacy 240p/480p AVI/VCD/DVD → 1080p pipeline** (in-RAM 2-stage; add `--stage2-precision w8a8`!) |
| `anime-2x` | `realesr-animevideo-x2` | 2× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Fast 2× anime video upscaling |
| `anime` | `realesr-animevideov3-x4` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Fast 4× anime video upscaling |
| `anime-pro` | `realesrgan-x4-anime-6b` | 4× | `rgb24` | 1× | 0.0 | `av1` / `auto` | Highest quality 4× anime (6-block RRDBNet) |
| `denoise-pro` | `denoise-plksr-x1` | **1×** | `rgb24` | 1× | 0.0 | `av1` / `auto` | 2025 1× neural denoising (keeps original resolution) |
| `deh264` | `deh264-plksr-x1` | **1×** | `rgb24` | 1× | 0.0 | `av1` / `auto` | 2025 1× H.264 / MPEG block & mosquito-noise removal |

---

## 4. Precision Compatibility Matrix (`--precision` & `--stage2-precision`)

`npu-sr` enforces fail-closed precision guards in [`src/npu_sr/quantize.py`](../src/npu_sr/quantize.py). **Never recommend an unsupported precision for a model.**

### Quantization Rules by Model Family

| Model Group | Allowed `--precision` | Recommended Precision & Measured Gain |
| --- | --- | --- |
| **`span-ch52-x2`, `span-ch52-x4`, `span-nomos-x2`** | `fp16`, `w8a16`, `w8a8` | **`w8a8`** (**4.77× faster**, 43.9 FPS @ 44.69 dB) or **`w8a16`** (1.53×, 46.60 dB) |
| **`clear-reality-x4`, `clear-reality-soft-x4`, `nomos-span-x4`** | `fp16`, `w8a16`, `w8a8` | **`w8a16`** (1.39×, 69.2 FPS @ 40.44 dB) for quality; **`w8a8`** (3.53×, 175.4 FPS) for max speed |
| **`realesr-general-x4v3`, `realesr-animevideo-x2`, `realesr-animevideov3-x4`** | `fp16`, `w8a16`, `w8a8` | **`w8a16`** (1.41× @ 44.65 dB) or **`w8a8`** (2.05× @ 41.97 dB) |
| **`edsr-base-x2`, `edsr-base-x4`** | `fp16`, `w8a16`, `w8a8` | **`w8a8`** (3.88×, 167 FPS @ 51.65 dB) or **`w8a16`** (1.62× @ 59.19 dB) |
| **`quicksrnet-*-x2` / `*-x4`** (non-`-int8` models) | `fp16`, `w8a16`, `w8a8` | **`w8a8`** (4.36×, 147.6 FPS @ 53.78 dB) or **`w8a16`** (1.68× @ 59.31 dB) |
| **`realplksr-ln-x2`, `realplksr-ln-x4`** | `fp16`, `w8a16`, `w8a8` | **`fp16`** for archival ceiling; **`w8a16`** (59.47 dB, visually lossless); **`w8a8`** (2.34× faster @ 39.59 dB) |
| **AIMET QAT INT8 (`quicksrnet-*-int8`)** | `fp16` (default, runs native QAT INT8) or `w8a8` | **Leave default** (already QAT INT8; rejects `w8a16`) |
| **23-Block RRDBNets (`realesrgan-x2plus`, `realesrgan-x4plus`, `realesrnet-x4plus`, `nomos-esrgan-x2`, `nomos2-esrgan-x4`)** | **`fp16` ONLY** | Rejected >150 Convs to prevent QNN accumulator DC brightness shift. On `restore-cinema`, keep Stage 1 `fp16` and pass **`--stage2-precision w8a8`**! |
| **6-Block RRDBNet (`realesrgan-x4-anime-6b`)** | **`fp16`** (recommended) | Keep `fp16` for crisp cel shading |
| **`safmn-l-x2`, `safmn-l-x4`** (uses `Erf`/GELU) | **`fp16` ONLY** | QNN HTP lacks quantized `Erf` kernel |
| **2025 RealPLKSR-GN (`nomos-webphoto-plksr-x4`, `denoise-plksr-x1`, `deh264-plksr-x1`)** (uses `Softplus`/Mish) | **`fp16` ONLY** | QNN HTP lacks quantized `Softplus` kernel |
| **Legacy Y-only (`espcn-*`, `fsrcnn-*`, `lapsrn-x2`, `dncnn-25`)** | `fp16` | Prefer QuickSRNet / SPAN / RealPLKSR-GN for modern quality |

---

## 5. Tuning Enhancement & Output Knobs

### `--multi-frame 0.0..1.0` (Motion-Compensated 3-Frame Burst VSR)
- **What it does:** Aligns `[t-1, t, t+1]` via coarse-to-fine block matching + parabolic sub-pixel refinement + anti-ringing Catmull-Rom warping + patch-coherent Tukey occlusion gating before feeding frames into any of the 41 NPU models. Overlaps on the reader thread (near-zero overhead on heavy models) and delivers **+4.01 dB PSNR** on noisy panning footage with zero ghosting on scene cuts.
- **When to turn ON:**
  - Old camcorder `.AVI`, VHS, PAL/NTSC VCD `.DAT`, DVD `.VOB`: **`--multi-frame 0.5`** to **`0.6`**
  - Noisy low-light smartphone/camera video: **`--multi-frame 0.5`** to **`0.7`**
  - Compression-noisy web video: **`--multi-frame 0.35`** to **`0.5`**
- **When to keep OFF (`0.0`, default):**
  - Already clean high-bitrate 1080p/4K footage, synthetic screen recordings/UI, anime with 12fps/8fps repeated frames (drawn on twos/threes).

### `--face-restore 0.0..1.0` (100%-Hexagon-NPU YuNet + GFPGANv1.4)
- **What it does:** Detects faces (`~3.5 ms` NPU), aligns 5 landmarks, runs strict-NPU `GFPGANv1.4` (`~600–700 ms/face`), locks low-frequency exposure/skin tone, and blends seamlessly with C¹ elliptical feathering + video landmark smoothing. Automatically switches video frames to `rgb24`.
- **When to turn ON:**
  - Old family videos / wedding clips / low-res vlogs / blurry portraits with recognizable human faces: **`--face-restore 0.5`** to **`0.65`** (preserves identity while restoring eyes/teeth/skin detail).
  - Extremely damaged archival portrait photos: **`--face-restore 0.7`** to **`0.85`**.
- **When to keep OFF (`0.0`, default):**
  - Anime, cartoons, CGI, wildlife, landscapes, screencasts.
  - Long multi-thousand-frame wide-angle crowd videos where speed matters (each detected face adds ~0.6 s per frame!).

### `--temporal-stabilize 0.0..0.5` (Motion-Gated Anti-Flicker)
- **What it does:** Suppresses high-frequency neural frame-to-frame shimmer without ghosting on motion.
- **Sweet spots:** **`0.20`–`0.25`** for heavy blind restoration (`restore-cinema` already sets `0.25`) and shimmering anime; **`0.0`** for clean realtime SR (`realtime`, `fast-quality`, `ultra`). Never exceed `0.35` on fast action.

### `--ensemble 1|2|4` (Geometric Flip Self-Ensemble TTA)
- **What it does:** Runs 2× (horizontal flip) or 4× (H+V flips) passes on the warm NPU session and averages them for +0.2–0.5 dB extra PSNR and cleaner diagonal edges.
- **Trade-off:** Exactly **2× or 4× slower**. Ideal for single photos (`upscale`), short clips, and archival mastering (`ceiling`, `4x-ceiling`). Override with `--ensemble 1` on `cinema`/`ceiling` if you want 2× faster runs.

### `--denoise-strength 0.0..1.0` (Real-ESRGAN DNI Interpolation)
- **Supported ONLY on:** `realesr-general-x4v3` (`--preset restore`) and `realesrgan-x4plus` (`--preset restore-pro`).
- `0.0` = maximum denoising (smoother), `1.0` = maximum sharpness/detail (less denoising). Good balanced value: `0.5`.

### `--stage2-model` & `--stage2-precision` (In-Memory 2-Stage NPU Chaining)
- Chains Stage 1 RGB output directly into Stage 2 in RAM with zero intermediate disk encode or compression loss. Both models must be 3-channel RGB.
- **Top proven chains:**
  1. **Legacy 240p–480p → 1080p cinema (built-in `--preset restore-cinema`):** `realesrgan-x2plus` (FP16) → `span-ch52-x2` (`--stage2-precision w8a8`) = 4× total scale.
  2. **Heavy H.264 720p/1080p → 2× clean:** `--model deh264-plksr-x1 --stage2-model span-ch52-x2 --stage2-precision w8a8` = 2× total scale.
  3. **Noisy 720p/1080p → 2× clean:** `--model denoise-plksr-x1 --stage2-model span-ch52-x2 --stage2-precision w8a16` = 2× total scale.
  4. **Photo/film 240p → 1080p gentle 2-stage:** `--model nomos-esrgan-x2 --stage2-model span-ch52-x2 --stage2-precision w8a16`.

### Encoding, Bit-Depth & Container Rules
- **Fastest hardware encode (Snapdragon Media Foundation):** `--encode hardware --codec av1 --bitrate auto` (default for most v3/v4 presets). Use `--codec hevc` or `--codec h264` if targeting devices without AV1 decoding.
- **Maximum visual fidelity / archival quality:**
  - Universal 8-bit H.264 (plays everywhere: TVs, phones, WhatsApp, Premiere):
    `--encode software --codec h264 --quality 16 --encode-preset medium`
  - True 10-bit archival (zero banding, highest VMAF, `.mkv` container):
    `--bit-depth 10 --encode software --codec av1 --quality 14 --encode-preset medium` (or `--codec hevc --quality 16`)
- **`--quality` (CRF, 0–51) applies ONLY to `--encode software`** (lower = higher quality; `14`–`16` = near-lossless archival, `18`–`20` = high quality everyday).
- **`--bitrate` (`auto`, `12M`, `25M`, etc.) applies ONLY to `--encode hardware`**.
- **Output containers:** Video output must be `.mp4` or `.mkv`. Use `.mkv` whenever copying non-MP4 subtitles (`--subtitles copy`), multi-track legacy audio, or 10-bit archival AV1.

---

## 6. Hard Guardrails — 12 Mistakes Agents Must Never Make

1. **NEVER recommend Clean-SR (`realplksr-ln`, `safmn-l`, `span-ch52`, `quicksrnet`) for blocky/noisy/old 240p–480p video.** Use `restore-cinema`, `restore-fast`, `restore-soft`, or `restore-filmic`.
2. **NEVER pass `--precision w8a16` or `--precision w8a8` on 23-block RRDBNets (`realesrgan-x2plus`, `realesrgan-x4plus`, `realesrnet-x4plus`, `nomos-esrgan-x2`, `nomos2-esrgan-x4`), `safmn-l-*`, or `*-plksr-x*` GN models (`denoise-plksr-x1`, `deh264-plksr-x1`, `nomos-webphoto-plksr-x4`).** On `restore-cinema`, use `--stage2-precision w8a8` instead!
3. **NEVER pass `--precision w8a16` on AIMET `-int8` models** (`quicksrnet-*-int8` are already INT8 QAT).
4. **NEVER pass `--denoise-strength` with models other than `realesr-general-x4v3` or `realesrgan-x4plus`.**
5. **NEVER enable `--face-restore` on anime, cartoons, or 2-hour wide-angle crowd videos without warning about per-face latency (~0.6 s/face).**
6. **NEVER combine `--bit-depth 10` with `--encode hardware` or `--frame-format nv12` on 8-bit-only hardware paths without checking:** for true 10-bit archival mastering, always use `--bit-depth 10 --encode software --codec av1` (or `hevc`).
7. **NEVER omit `--preserve-sar` on anamorphic VCD/DVD/DV sources** (`SAR != 1:1`), and pair it with `--target 1080p` (or `720p`) so square `1:1` pixels are baked cleanly (`setsar=1`).
8. **NEVER omit `--audio auto` when outputting `.mp4` from `.avi`, `.dat`, `.vob`, `.mpg`, `.mkv`, or `.webm`** — default `--audio copy` fails if the source audio is PCM, MP2, ADPCM, or Opus in MP4.
9. **NEVER omit `--resume` on videos longer than ~5 minutes when using heavy restoration or ceiling presets** — one interruption without `--resume` wastes the entire run.
10. **NEVER pass `--pillarbox` without `--target`** (`--pillarbox` requires `--target`).
11. **NEVER use `--quality` expecting it to affect hardware encoding, or `--bitrate` expecting it to affect software encoding.**
12. **When generating Windows `.bat` scripts:** put the entire `npu-sr` command on a **single line** (never use `::` comments with trailing `^`, and never put unescaped `&` or `)` inside `if (...)` blocks).

---

## 7. Production-Ready Copy-Paste Recipes

### Recipe 1: Everyday Clean 720p/1080p → 2× (Fastest Real-Time, 128–222 FPS)
```powershell
npu-sr video input.mp4 -o enhanced_2x.mp4
```

### Recipe 2: Everyday Clean 720p/1080p → 2× (Best SOTA Speed/Quality Sweet Spot)
CVPRW 2024 SPAN 2× running at **4.77× speed** via pure-NumPy W8A8 INT8 (`44.7 dB` fidelity):
```powershell
npu-sr video input.mp4 -o span_2x.mp4 --preset ultra --precision w8a8 --audio auto
```
*(For slightly higher fidelity at ~1.5× speed, switch `--precision w8a8` → `--precision w8a16`.)*

### Recipe 3: Absolute 2× Archival Master (True 10-Bit AV1, 41.59 dB / 97.05 VMAF)
```powershell
npu-sr video master_1080p.mkv -o master_4k_10bit.mkv --preset ceiling --bit-depth 10 --encode software --codec av1 --quality 14 --encode-preset medium --audio all --subtitles copy --keep-metadata --resume
```

### Recipe 4: Old Family Camcorder `.AVI` / 240p–480p Home Video → 1080p Cinema Restoration
In-RAM 2-stage `realesrgan-x2plus` (FP16) → `span-ch52-x2` (W8A8) + 3-frame burst VSR + BT.709 + AAC + crash-safe resume:
```powershell
npu-sr video "old_camcorder.avi" -o "restored_1080p.mp4" --preset restore-cinema --stage2-precision w8a8 --multi-frame 0.5 --target 1080p --color-standard bt709 --audio auto --allow-vfr --encode software --codec h264 --quality 16 --resume --segment-seconds 60
```
*Add `--face-restore 0.55` for short clips featuring close-up human faces; add `--pillarbox` if you specifically want a `1920x1080` canvas with black bars instead of native `1440x1080` 4:3.*

### Recipe 5: PAL/NTSC VCD `.DAT` / DVD `.VOB` / Scratched Optical Discs → 1080p
Handles anamorphic PAL/NTSC SAR (bakes exact square `1442x1080` pixels), preserves exact `25 FPS` coded rate (no 50 FPS duplication), transcodes `mp2` → `192k AAC`, and repairs scratched disc timestamps losslessly if needed:

**Direct run (clean disc image):**
```powershell
npu-sr video "AVSEQ01.DAT" -o "AVSEQ01_1080p.mp4" --preset restore-cinema --stage2-precision w8a8 --multi-frame 0.6 --preserve-sar --target 1080p --color-standard bt709 --audio auto --decode software --encode software --codec h264 --quality 16 --resume --segment-seconds 90
```

**If the disc is physically scratched (timestamp/PTS errors during segmentation):**
```powershell
# Step 1: 3-second bit-exact lossless timestamp & A/V sync repair
ffmpeg -y -fflags +genpts+igndts -err_detect ignore_err -i "AVSEQ01.DAT" -map 0:v:0 -map 0:a:0 -c:v libx264 -crf 0 -preset ultrafast -af "aresample=async=1:first_pts=0" -c:a aac -b:a 192k -vsync cfr "AVSEQ01_repaired.mkv"

# Step 2: Run full NPU restoration on the repaired lossless MKV
npu-sr video "AVSEQ01_repaired.mkv" -o "AVSEQ01_1080p.mp4" --preset restore-cinema --stage2-precision w8a8 --multi-frame 0.6 --preserve-sar --target 1080p --color-standard bt709 --audio auto --decode software --encode software --codec h264 --quality 16 --resume --segment-seconds 90
```

### Recipe 6: Fast 4× Web / YouTube / Compressed Clip → 1080p (~50–175 FPS)
```powershell
npu-sr video compressed_360p.mp4 -o clean_1080p.mp4 --preset restore-fast --precision w8a16 --target 1080p --audio auto
```
*(Use `--preset restore-soft` for gentler skin/organic detail, or `--preset restore-filmic` for filmic 23-block RRDBNet quality.)*

### Recipe 7: Smartphone HDR / Rotated / VFR Clip → Clean 4K SDR
```powershell
npu-sr video phone_clip.mov -o phone_4k.mp4 --preset ultra --precision w8a16 --allow-vfr --auto-rotate --hdr-to-sdr --audio auto --keep-metadata
```

### Recipe 8: Anime / Cartoons (2× Fast, 4× Fast, or 4× Max Quality)
```powershell
# 720p/1080p anime -> 2x fast
npu-sr video ep01_1080p.mkv -o ep01_4k.mkv --preset anime-2x --precision w8a16 --audio all --subtitles copy --keep-metadata

# 480p anime -> 1080p/4K maximum quality (6-block RRDBNet)
npu-sr video ep01_480p.mkv -o ep01_1080p.mkv --preset anime-pro --target 1080p --temporal-stabilize 0.2 --audio all --subtitles copy --keep-metadata --resume
```

### Recipe 9: 1× Neural Cleanup Only (Keep Native Resolution — Denoise or Deblock)
```powershell
# Low-light grainy video -> clean native resolution (3-frame VSR + RealPLKSR-GN 1x denoiser)
npu-sr video night_noisy.mp4 -o night_clean.mp4 --preset denoise-pro --multi-frame 0.6 --audio auto

# Blocky H.264 stream -> deblocked native resolution
npu-sr video blocky_stream.mp4 -o deblocked.mp4 --preset deh264 --audio auto

# Blocky 720p -> deblock + 2x SPAN in RAM (zero intermediate encode)
npu-sr video blocky_720p.mp4 -o clean_1440p.mp4 --model deh264-plksr-x1 --stage2-model span-ch52-x2 --stage2-precision w8a8 --audio auto
```

### Recipe 10: Single Photos (Portraits, Archival Stills, 1× Denoise)
```powershell
# Old/blurry portrait photo -> 4x blind restore + 100%-NPU face restoration
npu-sr upscale old_portrait.jpg -o restored.png --model clear-reality-x4 --face-restore 0.6 --device npu

# Maximum archival detail on a clean photo -> 2x RealPLKSR-LN + 2x TTA
npu-sr upscale clean_photo.png -o sharp_2x.png --model realplksr-ln-x2 --ensemble 2 --device npu

# 1x neural photo denoise (or --model deh264-plksr-x1 for heavy JPEG/H.264 screenshot cleanup)
npu-sr denoise grainy_photo.jpg -o denoised.png --model denoise-plksr-x1 --device npu
```

### Recipe 11: Batch Folder Processing (Keeps Warm NPU Sessions Alive Across Files)
```powershell
# Batch restore an entire folder of family photos recursively with face restore
npu-sr batch ./family_photos -o ./family_photos_restored --recursive --skip-existing --model clear-reality-x4 --precision w8a16 --face-restore 0.55 --device npu

# Batch upscale a folder of videos with crash-safe resume
npu-sr batch ./clips -o ./clips_1080p --type video --skip-existing --preset restore-fast --precision w8a16 --target 1080p --audio auto --resume
```

### Recipe 12: CPU-Only Mode (Linux or Non-Snapdragon x64 Windows)
```bash
npu-sr video input.mp4 -o output.mp4 --preset restore-fast --device cpu --decode software --encode software --codec h264 --quality 18 --audio auto
```

### Safe Windows Drag-and-Drop `.bat` Template
Use single-line `npu-sr` commands, `rem` comments, and no `&`/`()` inside `if` blocks:

```bat
@echo off
setlocal
set "INPUT=%~1"
if "%INPUT%"=="" (
    echo Drag and drop a video file onto this .bat file.
    pause
    exit /b 1
)
set "OUTPUT=%~dpn1_1080p.mp4"
echo Restoring "%INPUT%" to "%OUTPUT%"...
npu-sr video "%INPUT%" -o "%OUTPUT%" --preset restore-cinema --stage2-precision w8a8 --multi-frame 0.5 --preserve-sar --target 1080p --color-standard bt709 --audio auto --allow-vfr --encode software --codec h264 --quality 16 --resume --segment-seconds 60
if errorlevel 1 (
    echo [INTERRUPTED] Re-run this exact .bat file to resume where it left off.
    pause
    exit /b 1
)
echo Done: "%OUTPUT%"
pause
```

---

## 8. CLI Subcommands Quick Reference

| Subcommand | Purpose | Example |
| --- | --- | --- |
| `npu-sr doctor` | Hardware, NPU QNN proof, and FFmpeg HW codec diagnostics (`--image-only`, `--gpu`, `--json`) | `npu-sr doctor` |
| `npu-sr setup` | Acquire starter models, optional pinned FFmpeg (`--download-ffmpeg`), prove hardware | `npu-sr setup --download-ffmpeg` |
| `npu-sr models` | `list`, `info <id>`, or `download <id>` across all 41 verified models | `npu-sr models list` |
| `npu-sr upscale` | 2× or 4× single image super-resolution / blind restoration (`--face-restore`, `--ensemble`, `--precision`) | `npu-sr upscale in.jpg -o out.png --model span-ch52-x2 --precision w8a16` |
| `npu-sr denoise` | 1× neural image denoising / deblocking (`denoise-plksr-x1`, `deh264-plksr-x1`, `dncnn-25`) | `npu-sr denoise in.png -o out.png --model denoise-plksr-x1` |
| `npu-sr video` | Full single- or 2-stage streaming video enhancement with optional `--resume` | `npu-sr video in.mp4 -o out.mp4 --preset ultra --precision w8a8` |
| `npu-sr batch` | Warm-session batch directory processing for images and/or videos | `npu-sr batch ./in -o ./out --recursive --skip-existing --preset restore-fast` |
| `npu-sr evaluate` | Compute PSNR / SSIM / Y-metrics against a high-res reference image | `npu-sr evaluate lr.png hr.png --model realplksr-ln-x2` |
| `npu-sr evaluate-video` | Compute PSNR / SSIM / optional `--vmaf` against an aligned reference video | `npu-sr evaluate-video out.mp4 ref.mp4 --vmaf --json report.json` |
| `npu-sr benchmark` | Warm CPU vs NPU (and optional `--gpu`) single-model image benchmark | `npu-sr benchmark sample.png --model span-ch52-x2` |
| `npu-sr benchmark-video` | Multi-trial complete video pipeline throughput benchmark (`--trials`) | `npu-sr benchmark-video in.mp4 -o ./trials --preset realtime --trials 3` |

---

## Related Documentation

- [Model Registry & Licenses (41 + 2 models)](models.md)
- [1-Click Windows Installer & Manual Setup](installation.md)
- [Troubleshooting & Actionable Errors](troubleshooting.md)
- [FFmpeg & Hardware Codecs](ffmpeg.md)
- [Architecture](architecture.md) · [QNN Runtime Details](qnn.md)
- [v4.0 Benchmark Measurements](../benchmarks/v4.0/summary.md) · [v3.0 Benchmarks](../benchmarks/v3.0/summary.md)
