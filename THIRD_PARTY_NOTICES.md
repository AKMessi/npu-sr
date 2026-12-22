# Third-party notices

NPU-SR's original code, documentation, and generated test card are MIT licensed.
The repository's MIT license does not replace any dependency or model license.

## Temporal research

Training scripts use adjacent frames from Blender Foundation's *Tears of Steel*
and *Big Buck Bunny*, CC BY 3.0; the [training definition](benchmarks/temporal-training-v1.json)
records source URLs, hashes and attribution. Footage, prepared arrays and learned
experimental checkpoints are not distributed. The frozen QuickSRNet teacher is
acquired separately under BSD-3-Clause. Original correction code is MIT;
exported graphs combining its learned arrays with the teacher require
BSD-3-Clause AND MIT. These experiments did not justify replacing the spatial
realtime default; no pretrained temporal model is included in the package.

## ESPCN weights

- Author/upstream: Fanny Monori, [TF-ESPCN](https://github.com/fannymonori/TF-ESPCN).
- Work: pretrained `export/ESPCN_x2.pb`, developed during Google Summer of Code 2019 with OpenCV.
- Revision: `5c628eca82028161a53e1265cc3a5b571ab8625f`.
- License: [Apache License 2.0](licenses/TF-ESPCN-APACHE-2.0.txt), as provided in upstream's LICENSE.
- Original SHA256: `59f77351e1d7c0057bf6fe088b4a8a07e42c468c8c8aebb674a6b4ea1823221d`.
- Acquisition: `scripts/download_model.py` downloads only from that immutable upstream URL.
- Modifications: ONNX opset 13, fixed NCHW shape, HWIO-to-OIHW weight layout,
  Conv bias folding; the pretrained parameters are not retrained.

Weights and derived ONNX files are downloaded/generated locally in ignored `models/`.
The pretrained model retains its Apache 2.0 license. If you redistribute a derived
model, include the upstream license and attribution, and identify your changes.
DIV2K training data and upstream sample images are not distributed here.

## Additional v0.2 models

- FSRCNN and FSRCNN-small: [Saafke/FSRCNN_Tensorflow](https://github.com/Saafke/FSRCNN_Tensorflow),
  revision `6a4812c4ef1c4f5947d79beafa32a05a6eb4a94d`,
  [Apache 2.0](licenses/TF-FSRCNN-APACHE-2.0.txt). The upstream implementation
  uses a subpixel output layer. Exports change layout and fold bias/PRelu expressions.
- LapSRN x2: Fanny Monori's [TF-LapSRN](https://github.com/fannymonori/TF-LapSRN),
  revision `fc51c90af1b5801a357abc919160d7ff4f24b997`,
  [Apache 2.0](licenses/TF-LapSRN-APACHE-2.0.txt). Exports preserve SAME padding
  and express leaky activation using equivalent PRelu slopes for QNN compatibility.
- DnCNN sigma 25: Kai Zhang's [KAIR](https://github.com/cszn/KAIR), release v1.0
  `dncnn_25.pth`, [MIT](licenses/KAIR-MIT.txt). License copy pinned at
  `fc1732f4a4514e42ce15e5b3a1e18c828af47a1e`. The upstream weights already fold
  batch normalization. The ONNX export computes input minus predicted noise.

Exact source SHA256 values and download URLs are in
[`acquire_models.py`](src/npu_sr/acquire_models.py) and the generated manifests.
Parameters are not retrained. Original and exported weights remain ignored;
their model licenses apply independently of this repository's MIT code license.

## QuickSRNet checkpoints and native RGB / INT8 QAT exports

- Qualcomm AIMET Model Zoo / AI Hub Models, QuickSRNet small, medium, and large
  (2x and 4x FP32 checkpoints plus official AIMET QAT INT8 checkpoints and
  per-channel `.encodings`).
- Model license: [BSD 3-Clause](licenses/AIMET-MODEL-ZOO-BSD-3-CLAUSE.txt),
  confirmed by the official AI Hub model manifest. License/source reference:
  AIMET Model Zoo revision `1bd2bf5b17cdda9251437c444009b29e1a25054b`.
- Checkpoints: official `quic/aimet-model-zoo` release
  `phase_2_january_artifacts`; URLs and pinned hashes are in `acquire_models.py`.
- Luminance variants (`quicksrnet-small-y-x2`, `quicksrnet-medium-y-x2`): sum
  the first convolution's RGB input weights to evaluate neutral repeated-Y
  input, retain every Clip, mix clipped RGB output phases with Rec.601 luminance
  coefficients, then pixel shuffle.
- Native RGB variants (`quicksrnet-*-rgb-x2`, `quicksrnet-*-rgb-x4`): export
  exact 3-channel RGB graphs (including the Large anchor residual skip) with
  equivalent CRD-to-DCR `DepthToSpace` channel permutation for Hexagon HTP.
- AIMET QAT INT8 variants (`quicksrnet-small-rgb-x2-int8`,
  `quicksrnet-medium-rgb-x2-int8`, `quicksrnet-large-rgb-x2-int8`,
  `quicksrnet-large-rgb-x4-int8`): reconstruct QDQ W8A8 ONNX graphs from the
  official QAT weights, per-channel `.encodings`, and QuickSRNet's analytical
  `[0, 1]` `Hardtanh` activation range (`uint8`, scale `1/255`, zero-point `0`),
  plus calibrated `uint8` residual/anchor QDQ envelopes around the Large anchor
  residual `Add`.
- No retraining. Checkpoints, exported weights and optimizer metadata are not shipped.
  Acquisition verifies SHA256 before an allowlisted, inert checkpoint reader runs.

## Real-ESRGAN Compact & RRDBNet checkpoints

- Author/upstream: Xintao Wang et al., [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN),
  releases `v0.1.0`, `v0.1.1`, `v0.2.1`, `v0.2.2.4`, `v0.2.3.0`, and `v0.2.5.0`.
- Works:
  - `SRVGGNetCompact`: `RealESRGANv2-animevideo-xsx2.pth` (16-conv 2x anime),
    `realesr-animevideov3.pth` (16-conv 4x anime/video restoration),
    `realesr-general-x4v3.pth` (32-conv 4x general blind restoration), and
    `realesr-general-wdn-x4v3.pth` (optional DNI denoise interpolation partner).
  - `RRDBNet`: `RealESRGAN_x4plus_anime_6B.pth` (6-block 4x anime),
    `RealESRGAN_x2plus.pth` (23-block 2x half-res blind restoration),
    `RealESRNet_x4plus.pth` (23-block 4x PSNR-oriented), and
    `RealESRGAN_x4plus.pth` (23-block 4x blind GAN restoration, supporting
    optional linear DNI blending with `RealESRNet_x4plus` via `--denoise-strength`).
- License: [BSD 3-Clause](licenses/REAL-ESRGAN-BSD-3-CLAUSE.txt).
- Exact URLs and pinned SHA256 digests are in `src/npu_sr/acquire_models.py`.
- Changes: static NCHW ONNX export via allowlisted pure-NumPy checkpoint reader,
  equivalent CRD-to-DCR `DepthToSpace`/`SpaceToDepth` channel permutations,
  QNN-native `PRelu(0.2)` in place of `LeakyReLU(0.2)`, residual scale folding,
  and optional linear DNI weight interpolation (`--denoise-strength`). No
  retraining; weights are never distributed in this repository.

## SOTA NPU super-resolution models (SPAN, EDSR-Base, SAFMN-L, RealPLKSR-LN)

- **SPAN (`span-ch52-x2`, `span-ch52-x4`):** Cheng Wan, Hongyuan Yu et al.,
  [hongyuanyu/SPAN](https://github.com/hongyuanyu/SPAN) (CVPRW 2024 NTIRE ESR
  1st Place), mirrored as safetensors on
  [OpenModelDB/model-hub](https://github.com/OpenModelDB/model-hub/releases/tag/span).
  License: Apache License 2.0. Changes: exact float64 `Conv3XC` 3-layer
  reparameterization into single 3x3 convolutions and DCR `DepthToSpace`
  permutation.
- **2xNomosUni_span_multijpg_ldl (`span-nomos-x2`):** Philip Hofmann,
  [Phips/2xNomosUni_span_multijpg_ldl](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl).
  License: Creative Commons Attribution 4.0 (CC BY 4.0). Changes: exact float64
  `Conv3XC` reparameterization and static ONNX export for QNN HTP.
- **EDSR-Base (`edsr-base-x2`, `edsr-base-x4`):** Bee Lim et al. / Eugene Siow,
  [eugenesiow/edsr-base](https://huggingface.co/eugenesiow/edsr-base)
  (`super-image`). License: Apache License 2.0. Changes: allowlisted pure-NumPy
  checkpoint reader and static ONNX export with DCR `DepthToSpace`.
- **SAFMN-L (`safmn-l-x2`, `safmn-l-x4`):** Long Sun et al.,
  [sunny2109/SAFMN](https://github.com/sunny2109/SAFMN) /
  [Meloo/SAFMN](https://huggingface.co/Meloo/SAFMN) (ICCV 2023).
  License: Apache License 2.0. Changes: static opset-17 ONNX export with
  `LayerNormalization`, multi-scale `MaxPool`/`Resize`, and DCR `DepthToSpace`.
- **RealPLKSR-LayerNorm (`realplksr-ln-x2`, `realplksr-ln-x4`):** Dongheon Lee
  et al. ([dslisleedh/PLKSR](https://github.com/dslisleedh/PLKSR), CVPR 2024) /
  Acly ([Acly/PLKSR](https://huggingface.co/Acly/PLKSR)).
  License: MIT. Changes: static opset-17 ONNX export with FP16-safe
  `LayerNormalization`, 17x17 partial large-kernel convolutions, `Softplus`+`Tanh`
  Mish activation, and DCR `DepthToSpace`.

## 2025 blind restoration, 1x neural cleanup, and NPU face restoration models (v4.0)

- **ClearRealityV1 (`clear-reality-x4`, `clear-reality-soft-x4`):** Kim2091,
  [Kim2091/clear-reality](https://github.com/Kim2091/clear-reality) /
  [OpenModelDB](https://openmodeldb.info/models/4x-ClearRealityV1).
  License: Apache License 2.0. Changes: exact float64 `Conv3XC` 3-layer
  reparameterization and static ONNX export with DCR `DepthToSpace`.
- **Nomos & RealPLKSR-GN Restoration Pack (`nomos-span-x4`, `nomos-esrgan-x2`,
  `nomos2-esrgan-x4`, `nomos-webphoto-plksr-x4`, `denoise-plksr-x1`,
  `deh264-plksr-x1`):** Philip Hofmann ([Phips on Hugging Face](https://huggingface.co/Phips),
  [Phhofm/models](https://github.com/Phhofm/models)).
  License: Creative Commons Attribution 4.0 (CC BY 4.0). Changes: pure-NumPy
  safetensors extraction, legacy ESRGAN key remapping, QNN-native `PRelu(0.2)`,
  and spatially agnostic decomposed GroupNorm (`Split`/`ReduceMean`/`Sqrt`/`Div`/`Concat`,
  zero `Reshape`) for Hexagon HTP execution.
- **YuNet Face Detector (`face_detection_yunet_2023mar.onnx`):** OpenCV Zoo,
  [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
  License: Apache License 2.0. Downloaded on demand only when `--face-restore` is
  enabled and verified against pinned SHA256.
- **GFPGANv1.4 Face Restorer (`GFPGANv1.4.onnx`):** Xintao Wang et al.,
  [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN) (CVPR 2021), ONNX
  mirror [Meeperomi/GFPGANv1.4-onnx](https://huggingface.co/Meeperomi/GFPGANv1.4-onnx).
  License: Apache License 2.0. Downloaded on demand only when `--face-restore` is
  enabled and verified against pinned SHA256.

All upstream checkpoints are downloaded on demand and verified against pinned
SHA256 digests in `src/npu_sr/acquire_models.py` and `src/npu_sr/face_restore.py`;
no weights are committed to this repository.

## Expanded video corpus

The predeclared [corpus manifest](benchmarks/corpus-v1.json) records source hashes,
license links, attribution, time ranges, active image regions and degradation.
Big Buck Bunny, Sintel video and Tears of Steel are Blender Foundation CC BY 3.0
works; benchmark audio is omitted. NASA source use follows its media usage
guidelines for informational benchmarking, with no endorsement implied. NASA's
guidelines include exceptions for third-party content and are not a blanket
public-domain license. Source movies, prepared clips and output movies remain
outside git and are not distributed in the package. Text/UI artwork is original
MIT content; the moving FFmpeg test pattern is explicitly synthetic.

## Image benchmark data

The [BSDS300](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) images
are available for non-commercial research and educational use; copyright remains
with their owners. This project downloads a fixed five-image test subset for
research and does not redistribute the images or their derivatives.
Citation: D. Martin, C. Fowlkes, D. Tal and J. Malik, *A Database of Human Segmented
Natural Images and its Application to Evaluating Segmentation Algorithms and
Measuring Ecological Statistics*, ICCV 2001. Download provenance and hashes are
written beside local data. Committed benchmark JSON contains measurements only.

## Runtime and Python dependencies

| Component | License / terms | Distribution in this repository |
| --- | --- | --- |
| NumPy | BSD 3-Clause; bundled components have additional notices | Package reference only |
| Pillow | HPND / Pillow license; bundled codecs have additional notices | Package reference only |
| ONNX | Apache 2.0 | Package reference only |
| ONNX Runtime open-source code | MIT | Package reference only |
| ONNX Runtime Windows ML wheel, Windows App Runtime, Windows ML bindings | Their published package licenses and Microsoft terms apply | Package reference / official installation only |
| Qualcomm QNN / QAIRT runtime and Hexagon drivers | Qualcomm and vendor package terms; proprietary components | Installed through Windows ML / Windows Update; no binaries shipped |
| pytest | MIT | Development dependency only |
| Ruff | MIT | Development dependency only |
| setuptools, build, wheel, twine | Their published package licenses | Development/build dependencies only |

The minimal protobuf reader implements public protobuf wire-format parsing; it
does not embed TensorFlow code or generated TensorFlow protobuf files.
Review installed packages' own LICENSE/NOTICE files when distributing an application
or environment. No permission to redistribute Microsoft or Qualcomm binaries is
granted by NPU-SR. Vendor names identify compatible hardware; no endorsement is implied.
## FFmpeg and video benchmark sources (v0.3)

FFmpeg is invoked as a separate executable. The optional acquisition script uses
the BtbN GPL shared build linked by FFmpeg's official download page, retaining
its bundled license/notices outside git. No codec binaries or libraries are
redistributed by this repository/package. Microsoft Media Foundation and Qualcomm
driver transforms retain their own installed-system terms.

Tears of Steel benchmark source: Blender Foundation / mango.blender.org,
Creative Commons Attribution 3.0. The pinned source is downloaded from Blender's
official server. Prepared research clips, audio and reference videos remain
outside git. Scripts document retiming, crop, degradation and source hash.
The generated FFmpeg test pattern is a separate synthetic workload.

The small `examples/realtime-comparison.gif` is a redistributed adaptation of
*Tears of Steel*, Blender Foundation / [mango.blender.org](https://mango.blender.org/),
under [Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/).
It retains attribution in the image and adjacent documentation. Changes include
retiming, crop, degradation, neural enhancement, labels and GIF conversion.
Its license is CC BY 3.0; the repository's MIT license does not replace it.

The `examples/v3-4x-comparison.png` and `examples/v3-restore-comparison.png` comparison
sheets include redistributed crop adaptations of *Tears of Steel* and *Big Buck Bunny*,
Blender Foundation ([mango.blender.org](https://mango.blender.org/) /
[bigbuckbunny.org](https://www.bigbuckbunny.org/)), under
[Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/),
alongside original MIT UI typography artwork. Changes include frame extraction,
downscaling/CRF26 degradation, neural super-resolution on Hexagon NPU, 200%
nearest-neighbor pixel crop, metrics labels, and composite PNG layout. Their
Blender-derived panels remain CC BY 3.0 independently of this repository's MIT license.
