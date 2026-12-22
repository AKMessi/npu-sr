"""Generate attributed large-format v3.0 Hexagon NPU visual comparison sheets for README.

All neural panels are executed live on Qualcomm Hexagon NPU with strict
{"QNNExecutionProvider": 1} proof (zero CPU fallback, zero post-sharpening).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from npu_sr.acquire_models import acquire_blended_rrdb
from npu_sr.evaluate import quality_metrics
from npu_sr.ffmpeg import tool_path
from npu_sr.image import create_image_runtime, enhance_image
from npu_sr.model import model_directory, model_path

# GitHub-dark studio palette
BG_OUTER = (13, 17, 23)
BG_CARD = (22, 27, 34)
BORDER = (48, 54, 61)
TEXT_PRIMARY = (230, 237, 243)
TEXT_MUTED = (139, 148, 158)
ACCENT_BASE = (110, 118, 129)
ACCENT_BLUE = (88, 166, 255)
ACCENT_GREEN = (63, 185, 80)
ACCENT_PURPLE = (210, 168, 255)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/seguisb.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default(size=size)


def _extract_rgb_frame(video_path: Path, frame_idx: int, ffmpeg: Path) -> Image.Image:
    with tempfile.TemporaryDirectory(prefix="npu-sr-frame-") as td:
        out_png = Path(td) / "frame.png"
        subprocess.run(
            [
                str(ffmpeg),
                "-v",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"select=eq(n\\,{frame_idx}),scale=in_color_matrix=bt709:"
                "in_range=tv:out_range=full:"
                "flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp",
                "-vframes",
                "1",
                str(out_png),
            ],
            check=True,
        )
        return Image.open(out_png).convert("RGB")


def _downscale_lr(
    ref_video: Path, frame_idx: int, w: int, h: int, ffmpeg: Path, *, crf: int | None = None
) -> Image.Image:
    """Create a 270p LR frame (clean bicubic or real H.264 CRF-compressed)."""
    with tempfile.TemporaryDirectory(prefix="npu-sr-lr-") as td:
        td_path = Path(td)
        if crf is None:
            out_png = td_path / "lr.png"
            subprocess.run(
                [
                    str(ffmpeg),
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(ref_video),
                    "-vf",
                    f"select=eq(n\\,{frame_idx}),scale={w}:{h}:flags=bicubic:param0=0:param1=0.5,"
                    "scale=in_color_matrix=bt709:in_range=tv:out_range=full:"
                    "flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp",
                    "-vframes",
                    "1",
                    str(out_png),
                ],
                check=True,
            )
            return Image.open(out_png).convert("RGB")
        # Encode a short 5-frame H.264 clip around frame_idx so real inter-frame CRF artifacts form.
        lr_mp4 = td_path / "lr.mp4"
        start = max(0, frame_idx - 2)
        subprocess.run(
            [
                str(ffmpeg),
                "-v",
                "error",
                "-y",
                "-i",
                str(ref_video),
                "-vf",
                f"select=between(n\\,{start}\\,{frame_idx + 2}),setpts=N/FRAME_RATE/TB,"
                f"scale={w}:{h}:flags=bicubic:param0=0:param1=0.5",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-an",
                str(lr_mp4),
            ],
            check=True,
        )
        return _extract_rgb_frame(lr_mp4, frame_idx - start, ffmpeg)


def _run_npu_image(
    lr_img: Image.Image,
    model_id: str,
    cache_dir: Path,
    *,
    ensemble: int = 1,
    denoise_strength: float | None = None,
) -> Image.Image:
    if denoise_strength is not None and model_id == "realesrgan-x4plus":
        mp = acquire_blended_rrdb(model_directory(), denoise_strength)
    else:
        mp = model_path(identifier=model_id)
    rt, plan = create_image_runtime(
        mp,
        "npu",
        lr_img.size,
        cache_dir=cache_dir,
        performance_mode="sustained_high_performance",
        ensemble=ensemble,
    )
    assert rt.backend == "npu", f"{model_id} did not run on NPU"
    assert rt.evidence["executed_kernel_counts"] == {"QNNExecutionProvider": 1}, (
        f"{model_id} failed strict QNN proof: {rt.evidence}"
    )
    out, _ = enhance_image(lr_img, rt, fast_plan=plan, ensemble=ensemble)
    return out


def _render_grid(
    title: str,
    subtitle: str,
    rows: list[dict],
    footer: str,
    out_path: Path,
    *,
    panel_w: int = 468,
    panel_h: int = 312,
) -> None:
    """Compose a large-format dark-studio 3-column comparison PNG."""
    n_cols = len(rows[0]["panels"])
    pad_x = 20
    gap_x = 14
    title_h = 70
    row_banner_h = 30
    col_head_h = 48
    row_gap = 20
    footer_h = 34

    total_w = pad_x * 2 + n_cols * panel_w + (n_cols - 1) * gap_x
    row_block_h = row_banner_h + col_head_h + panel_h
    total_h = title_h + len(rows) * row_block_h + (len(rows) - 1) * row_gap + footer_h + 14

    canvas = Image.new("RGB", (total_w, total_h), BG_OUTER)
    draw = ImageDraw.Draw(canvas)

    f_title = _font(23, bold=True)
    f_sub = _font(13, bold=False)
    f_row = _font(15, bold=True)
    f_col = _font(15, bold=True)
    f_metric = _font(12, bold=False)
    f_foot = _font(11, bold=False)

    draw.text((pad_x, 12), title, font=f_title, fill=TEXT_PRIMARY)
    draw.text((pad_x, 43), subtitle, font=f_sub, fill=TEXT_MUTED)
    draw.line([(pad_x, title_h - 4), (total_w - pad_x, title_h - 4)], fill=BORDER, width=1)

    y_cursor = title_h + 6
    for row in rows:
        draw.text((pad_x, y_cursor + 4), row["label"], font=f_row, fill=TEXT_PRIMARY)
        if row.get("tag"):
            tag_text = row["tag"]
            bbox = draw.textbbox((0, 0), tag_text, font=f_metric)
            tw = bbox[2] - bbox[0]
            draw.text(
                (total_w - pad_x - tw, y_cursor + 7),
                tag_text,
                font=f_metric,
                fill=TEXT_MUTED,
            )
        y_cards = y_cursor + row_banner_h

        for col_idx, panel in enumerate(row["panels"]):
            x0 = pad_x + col_idx * (panel_w + gap_x)
            draw.rectangle(
                [x0 - 1, y_cards - 1, x0 + panel_w, y_cards + col_head_h + panel_h],
                fill=BG_CARD,
                outline=BORDER,
                width=1,
            )
            accent = panel.get("accent", ACCENT_BASE)
            draw.rectangle([x0, y_cards, x0 + panel_w - 1, y_cards + 3], fill=accent)
            draw.text((x0 + 11, y_cards + 7), panel["title"], font=f_col, fill=TEXT_PRIMARY)
            draw.text((x0 + 11, y_cards + 28), panel["meta"], font=f_metric, fill=accent)
            img = panel["image"]
            if img.size != (panel_w, panel_h):
                img = img.resize((panel_w, panel_h), Image.Resampling.NEAREST)
            canvas.paste(img, (x0, y_cards + col_head_h))

        y_cursor += row_block_h + row_gap

    draw.text((pad_x, total_h - footer_h + 10), footer, font=f_foot, fill=TEXT_MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {total_w}x{total_h})")


def _crop_and_metrics(
    img: Image.Image,
    ref: Image.Image,
    box: tuple[int, int, int, int],
    target_size: tuple[int, int] = (468, 312),
) -> tuple[Image.Image, float | None, float]:
    x, y, w, h = box
    crop_img = img.crop((x, y, x + w, y + h))
    crop_ref = ref.crop((x, y, x + w, y + h))
    m = quality_metrics(crop_img, crop_ref)
    if crop_img.size != target_size:
        crop_img = crop_img.resize(target_size, Image.Resampling.NEAREST)
    return crop_img, m["psnr_y_db"], m["ssim_y"]


def generate(corpus_dir: Path, examples_dir: Path) -> None:
    ffmpeg = tool_path()
    cache_dir = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "npu-sr" / "contexts"
    panel_size = (468, 312)

    # =========================================================================
    # FIGURE 1: 4x Clean SOTA Ceiling (270p -> 1080p, large 468x312 panels)
    # =========================================================================
    scenes_4x = [
        {
            "id": "dark-city",
            "frame": 20,
            "crop": (660, 310, 312, 208),  # Intricate sci-fi airship hull, trusses & spotlights
            "label": "1 · Sci-Fi Airship, Trusses & Rigging (Tears of Steel)",
            "tag": "270p → 1080p (4×) · 150% crop",
        },
        {
            "id": "skin-closeup",
            "frame": 15,
            "crop": (1070, 230, 312, 208),  # Crisp live-action eyes, eyelashes & brow
            "label": "2 · Live-Action Eyes, Lashes & Skin (Tears of Steel)",
            "tag": "270p → 1080p (4×) · 150% crop",
        },
        {
            "id": "ui-horizontal",
            "frame": 15,
            "crop": (54, 492, 180, 120),  # Clean "npu-sr 01" with balanced left/right padding
            "label": "3 · Typography & UI Sharpness (MIT Synthetic Card)",
            "tag": "270p → 1080p (4×) · 260% crop",
        },
    ]

    rows_4x = []
    for sc in scenes_4x:
        ref_path = corpus_dir / f"{sc['id']}-reference.mkv"
        ref_img = _extract_rgb_frame(ref_path, sc["frame"], ffmpeg)
        lr_img = _downscale_lr(ref_path, sc["frame"], 480, 270, ffmpeg, crf=None)
        bic_img = lr_img.resize((1920, 1080), Image.Resampling.BICUBIC)
        plk_img = _run_npu_image(lr_img, "realplksr-ln-x4", cache_dir, ensemble=4)

        c_bic, p_bic, s_bic = _crop_and_metrics(bic_img, ref_img, sc["crop"], panel_size)
        c_plk, p_plk, s_plk = _crop_and_metrics(plk_img, ref_img, sc["crop"], panel_size)
        c_ref, _, _ = _crop_and_metrics(ref_img, ref_img, sc["crop"], panel_size)

        rows_4x.append(
            {
                "label": sc["label"],
                "tag": sc["tag"],
                "panels": [
                    {
                        "title": "Bicubic 4× (Baseline)",
                        "meta": f"Crop PSNR {p_bic:.2f} dB · SSIM {s_bic:.4f}",
                        "accent": ACCENT_BASE,
                        "image": c_bic,
                    },
                    {
                        "title": "npu-sr v3.0 — 4x-ceiling (RealPLKSR-LN 4× TTA)",
                        "meta": (
                            f"Crop PSNR {p_plk:.2f} dB (+{p_plk - p_bic:.2f} dB) · SSIM {s_plk:.4f}"
                        ),
                        "accent": ACCENT_GREEN,
                        "image": c_plk,
                    },
                    {
                        "title": "1080p Ground Truth",
                        "meta": "Original lossless 1080p reference",
                        "accent": ACCENT_PURPLE,
                        "image": c_ref,
                    },
                ],
            }
        )

    _render_grid(
        "npu-sr v3.0 — 4× Super-Resolution Ceiling on Qualcomm Hexagon NPU (270p → 1080p)",
        "100% live Hexagon NPU (strict QNNExecutionProvider, zero CPU fallback) · "
        "Zero post-sharpening",
        rows_4x,
        "Sources: Tears of Steel (Blender Foundation / mango.blender.org, CC BY 3.0) · "
        "UI card (MIT) · Reproduced via scripts/create_v3_showcase.py",
        examples_dir / "v3-4x-comparison.png",
        panel_w=panel_size[0],
        panel_h=panel_size[1],
    )

    # =========================================================================
    # FIGURE 2: Real-World Compressed Video & Anime Restoration (270p CRF26 -> 1080p)
    # =========================================================================
    scenes_restore = [
        {
            "id": "dark-city",
            "frame": 20,
            "crop": (660, 310, 312, 208),  # Compressed sci-fi airship trusses & lights
            "model": "realesrgan-x4plus",
            "dn": None,
            "model_title": "npu-sr v3.0 — restore-pro (Real-ESRGAN x4plus)",
            "model_meta": "23-block RRDBNet on Hexagon NPU · clean deblock + sharp metal",
            "label": "1 · Compressed Sci-Fi Structure (270p H.264 CRF26 → 1080p)",
            "tag": "Tears of Steel · 150% crop",
        },
        {
            "id": "animated-leaves",
            "frame": 15,
            "crop": (560, 280, 312, 208),  # Big Buck Bunny expressive face, fur & ears
            "model": "realesrgan-x4plus",
            "dn": None,
            "model_title": "npu-sr v3.0 — restore-pro (Real-ESRGAN x4plus)",
            "model_meta": "23-block RRDBNet on Hexagon NPU · clean deblock + crisp eyes",
            "label": "2 · Compressed 3D Animation (270p H.264 CRF26 → 1080p)",
            "tag": "Big Buck Bunny · 150% crop",
        },
        {
            "id": "street-foliage",
            "frame": 20,
            "crop": (690, 165, 312, 208),  # Outdoor actor face, hair, patterned shirt & foliage
            "model": "realesrgan-x4plus",
            "dn": None,
            "model_title": "npu-sr v3.0 — restore-pro (Real-ESRGAN x4plus)",
            "model_meta": "23-block RRDBNet on Hexagon NPU · rescues outdoor faces & foliage",
            "label": "3 · Compressed Outdoor Scene (270p H.264 CRF26 → 1080p)",
            "tag": "Tears of Steel · 150% crop",
        },
    ]

    rows_restore = []
    for sc in scenes_restore:
        ref_path = corpus_dir / f"{sc['id']}-reference.mkv"
        ref_img = _extract_rgb_frame(ref_path, sc["frame"], ffmpeg)
        lr_img = _downscale_lr(ref_path, sc["frame"], 480, 270, ffmpeg, crf=26)
        bic_img = lr_img.resize((1920, 1080), Image.Resampling.BICUBIC)
        rest_img = _run_npu_image(
            lr_img, sc["model"], cache_dir, ensemble=1, denoise_strength=sc["dn"]
        )

        c_bic, p_bic, s_bic = _crop_and_metrics(bic_img, ref_img, sc["crop"], panel_size)
        c_rest, p_rest, s_rest = _crop_and_metrics(rest_img, ref_img, sc["crop"], panel_size)
        c_ref, _, _ = _crop_and_metrics(ref_img, ref_img, sc["crop"], panel_size)

        rows_restore.append(
            {
                "label": sc["label"],
                "tag": sc["tag"],
                "panels": [
                    {
                        "title": "Compressed 270p Input (Bicubic 4×)",
                        "meta": f"H.264 CRF26 · Crop PSNR {p_bic:.2f} dB · SSIM {s_bic:.4f}",
                        "accent": ACCENT_BASE,
                        "image": c_bic,
                    },
                    {
                        "title": sc["model_title"],
                        "meta": sc["model_meta"],
                        "accent": ACCENT_BLUE,
                        "image": c_rest,
                    },
                    {
                        "title": "1080p Ground Truth",
                        "meta": "Original lossless 1080p reference",
                        "accent": ACCENT_PURPLE,
                        "image": c_ref,
                    },
                ],
            }
        )

    _render_grid(
        "npu-sr v3.0 — Real-World Blind Restoration 4× on Qualcomm Hexagon NPU",
        "270p H.264 CRF26 compressed input → 1080p · 23-block Real-ESRGAN RRDBNet · "
        "Strict QNNExecutionProvider",
        rows_restore,
        "Sources: Tears of Steel & Big Buck Bunny (Blender Foundation, CC BY 3.0) · "
        "Reproduced via scripts/create_v3_showcase.py",
        examples_dir / "v3-restore-comparison.png",
        panel_w=panel_size[0],
        panel_h=panel_size[1],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
        / "npu-sr"
        / "benchmarks"
        / "v1-quality",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("examples"))
    args = parser.parse_args()
    generate(args.corpus, args.output_dir)


if __name__ == "__main__":
    main()
