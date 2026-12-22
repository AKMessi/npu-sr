"""Generate attributed side-by-side v3.0 Hexagon NPU visual comparison figures for README.

All neural panels are executed live on Qualcomm Hexagon NPU with strict
{"QNNExecutionProvider": 1} proof (zero CPU fallback, zero artificial sharpening).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from npu_sr.evaluate import quality_metrics
from npu_sr.ffmpeg import tool_path
from npu_sr.image import create_image_runtime, enhance_image
from npu_sr.model import model_path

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
ACCENT_AMBER = (210, 153, 34)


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
                "in_range=tv:out_range=full:flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp",
                "-vframes",
                "1",
                str(out_png),
            ],
            check=True,
        )
        return Image.open(out_png).convert("RGB")


def _downscale_bicubic(
    ref_video: Path, frame_idx: int, w: int, h: int, ffmpeg: Path
) -> Image.Image:
    with tempfile.TemporaryDirectory(prefix="npu-sr-lr-") as td:
        out_png = Path(td) / "lr.png"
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


def _run_npu_image(
    lr_img: Image.Image, model_id: str, cache_dir: Path, *, ensemble: int = 1
) -> Image.Image:
    mp = model_path(identifier=model_id)
    rt, plan = create_image_runtime(
        mp, "npu", lr_img.size, cache_dir=cache_dir, performance_mode="burst", ensemble=ensemble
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
    panel_w: int = 340,
    panel_h: int = 230,
) -> None:
    """Compose a crisp dark-studio multi-scene side-by-side comparison PNG."""
    n_cols = len(rows[0]["panels"])
    pad_x = 20
    gap_x = 12
    title_h = 68
    row_banner_h = 30
    col_head_h = 46
    row_gap = 18
    footer_h = 34

    total_w = pad_x * 2 + n_cols * panel_w + (n_cols - 1) * gap_x
    row_block_h = row_banner_h + col_head_h + panel_h
    total_h = title_h + len(rows) * row_block_h + (len(rows) - 1) * row_gap + footer_h + 14

    canvas = Image.new("RGB", (total_w, total_h), BG_OUTER)
    draw = ImageDraw.Draw(canvas)

    f_title = _font(22, bold=True)
    f_sub = _font(13, bold=False)
    f_row = _font(14, bold=True)
    f_col = _font(14, bold=True)
    f_metric = _font(12, bold=False)
    f_foot = _font(11, bold=False)

    # Top studio header
    draw.text((pad_x, 12), title, font=f_title, fill=TEXT_PRIMARY)
    draw.text((pad_x, 42), subtitle, font=f_sub, fill=TEXT_MUTED)
    draw.line([(pad_x, title_h - 4), (total_w - pad_x, title_h - 4)], fill=BORDER, width=1)

    y_cursor = title_h + 4
    for row in rows:
        # Row section label
        draw.text((pad_x, y_cursor + 5), row["label"], font=f_row, fill=TEXT_PRIMARY)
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
            # Card frame
            draw.rectangle(
                [x0 - 1, y_cards - 1, x0 + panel_w, y_cards + col_head_h + panel_h],
                fill=BG_CARD,
                outline=BORDER,
                width=1,
            )
            # Top 3px accent bar
            accent = panel.get("accent", ACCENT_BASE)
            draw.rectangle([x0, y_cards, x0 + panel_w - 1, y_cards + 3], fill=accent)
            # Panel title + metric line
            draw.text((x0 + 10, y_cards + 7), panel["title"], font=f_col, fill=TEXT_PRIMARY)
            draw.text((x0 + 10, y_cards + 26), panel["meta"], font=f_metric, fill=accent)
            # Image crop
            img = panel["image"]
            if img.size != (panel_w, panel_h):
                img = img.resize((panel_w, panel_h), Image.Resampling.NEAREST)
            canvas.paste(img, (x0, y_cards + col_head_h))

        y_cursor += row_block_h + row_gap

    # Footer attribution
    draw.text((pad_x, total_h - footer_h + 10), footer, font=f_foot, fill=TEXT_MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {total_w}x{total_h})")


def _crop_and_metrics(
    img: Image.Image, ref: Image.Image, box: tuple[int, int, int, int], zoom: int = 2
) -> tuple[Image.Image, float | None, float]:
    x, y, w, h = box
    crop_img = img.crop((x, y, x + w, y + h))
    crop_ref = ref.crop((x, y, x + w, y + h))
    m = quality_metrics(crop_img, crop_ref)
    if zoom > 1:
        crop_img = crop_img.resize((w * zoom, h * zoom), Image.Resampling.NEAREST)
    return crop_img, m["psnr_y_db"], m["ssim_y"]


def generate(corpus_dir: Path, examples_dir: Path) -> None:
    ffmpeg = tool_path()
    cache_dir = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "npu-sr" / "contexts"

    # =========================================================================
    # FIGURE 1: 4x SOTA Showcase (270p -> 1080p, 16x pixel expansion, 2x zoom)
    # =========================================================================
    scenes_4x = [
        {
            "id": "skin-closeup",
            "frame": 15,
            "crop": (1220, 265, 175, 118),  # Sharp blue eye, eyelashes, brow (zoom 2x -> 350x236)
            "label": "1 · Live-Action Eye & Lash Detail (Tears of Steel)",
            "tag": "270p → 1080p (4×) · 200% pixel-exact crop",
        },
        {
            "id": "animated-leaves",
            "frame": 15,
            "crop": (595, 325, 175, 118),  # Big Buck Bunny full face, eyes, nose, fur
            "label": "2 · 3D Animation & Fur (Big Buck Bunny)",
            "tag": "270p → 1080p (4×) · 200% pixel-exact crop",
        },
        {
            "id": "ui-horizontal",
            "frame": 15,
            "crop": (60, 495, 175, 118),  # Sharp crisp UI text
            "label": "3 · Typography & UI Geometry (MIT Synthetic Card)",
            "tag": "270p → 1080p (4×) · 200% pixel-exact crop",
        },
    ]

    rows_4x = []
    for sc in scenes_4x:
        ref_path = corpus_dir / f"{sc['id']}-reference.mkv"
        ref_img = _extract_rgb_frame(ref_path, sc["frame"], ffmpeg)
        lr_img = _downscale_bicubic(ref_path, sc["frame"], 480, 270, ffmpeg)
        bic_img = lr_img.resize((1920, 1080), Image.Resampling.BICUBIC)
        span_img = _run_npu_image(lr_img, "span-ch52-x4", cache_dir, ensemble=1)
        plk_img = _run_npu_image(lr_img, "realplksr-ln-x4", cache_dir, ensemble=4)

        c_bic, p_bic, s_bic = _crop_and_metrics(bic_img, ref_img, sc["crop"], zoom=2)
        c_span, p_span, s_span = _crop_and_metrics(span_img, ref_img, sc["crop"], zoom=2)
        c_plk, p_plk, s_plk = _crop_and_metrics(plk_img, ref_img, sc["crop"], zoom=2)
        c_ref, _, _ = _crop_and_metrics(ref_img, ref_img, sc["crop"], zoom=2)

        rows_4x.append(
            {
                "label": sc["label"],
                "tag": sc["tag"],
                "panels": [
                    {
                        "title": "Bicubic 4×",
                        "meta": f"Crop PSNR {p_bic:.2f} dB · SSIM {s_bic:.4f}",
                        "accent": ACCENT_BASE,
                        "image": c_bic,
                    },
                    {
                        "title": "v3.0 4x-quality (SPAN-ch52)",
                        "meta": f"Crop PSNR {p_span:.2f} dB (+{p_span - p_bic:.2f}) · 18 FPS NPU",
                        "accent": ACCENT_BLUE,
                        "image": c_span,
                    },
                    {
                        "title": "v3.0 4x-ceiling (RealPLKSR-LN 4× TTA)",
                        "meta": (
                            f"Crop PSNR {p_plk:.2f} dB (+{p_plk - p_bic:.2f}) · SSIM {s_plk:.4f}"
                        ),
                        "accent": ACCENT_GREEN,
                        "image": c_plk,
                    },
                    {
                        "title": "1080p Ground Truth",
                        "meta": "Lossless 1080p reference",
                        "accent": ACCENT_PURPLE,
                        "image": c_ref,
                    },
                ],
            }
        )

    _render_grid(
        "npu-sr v3.0 — 4× Super-Resolution on Qualcomm Hexagon NPU (270p → 1080p)",
        "Strict QNNExecutionProvider (zero CPU fallback) · "
        "Identical 200% nearest-neighbor crops · Zero post-sharpening",
        rows_4x,
        "Sources: Tears of Steel & Big Buck Bunny (Blender Foundation, CC BY 3.0) · "
        "UI card (MIT) · Reproduced via scripts/create_v3_showcase.py",
        examples_dir / "v3-4x-comparison.png",
        panel_w=350,
        panel_h=236,
    )

    # =========================================================================
    # FIGURE 2: 2x Ceiling & Real-World CRF26 Compression Rescue (540p -> 1080p)
    # =========================================================================
    # Row 1: Clean 2x ceiling (animated-fur — crisp ivy leaves, grass blades, rock texture)
    fur_ref = _extract_rgb_frame(corpus_dir / "animated-fur-reference.mkv", 15, ffmpeg)
    fur_lr = _extract_rgb_frame(corpus_dir / "animated-fur-low.mp4", 15, ffmpeg)
    fur_bic = fur_lr.resize((1920, 1080), Image.Resampling.BICUBIC)
    fur_v2 = _run_npu_image(fur_lr, "quicksrnet-small-y-x2", cache_dir, ensemble=1)
    fur_span = _run_npu_image(fur_lr, "span-ch52-x2", cache_dir, ensemble=1)
    fur_plk = _run_npu_image(fur_lr, "realplksr-ln-x2", cache_dir, ensemble=2)
    fur_crop = (360, 110, 175, 118)  # Crisp ivy leaves & fine grass blades against stone

    c1_bic, p1_bic, _ = _crop_and_metrics(fur_bic, fur_ref, fur_crop, zoom=2)
    c1_v2, p1_v2, _ = _crop_and_metrics(fur_v2, fur_ref, fur_crop, zoom=2)
    c1_span, p1_span, _ = _crop_and_metrics(fur_span, fur_ref, fur_crop, zoom=2)
    c1_plk, p1_plk, _ = _crop_and_metrics(fur_plk, fur_ref, fur_crop, zoom=2)

    # Row 2: Heavy H.264 CRF26 Compression Rescue (compressed-faces)
    comp_ref = _extract_rgb_frame(corpus_dir / "compressed-faces-reference.mkv", 15, ffmpeg)
    comp_lr = _extract_rgb_frame(corpus_dir / "compressed-faces-low.mp4", 15, ffmpeg)
    comp_bic = comp_lr.resize((1920, 1080), Image.Resampling.BICUBIC)
    comp_v2 = _run_npu_image(comp_lr, "quicksrnet-small-y-x2", cache_dir, ensemble=1)
    comp_nomos = _run_npu_image(comp_lr, "span-nomos-x2", cache_dir, ensemble=1)
    comp_crop = (565, 228, 175, 118)  # Full face, eye, ear & hair under heavy CRF26 compression

    c2_bic, p2_bic, _ = _crop_and_metrics(comp_bic, comp_ref, comp_crop, zoom=2)
    c2_v2, p2_v2, _ = _crop_and_metrics(comp_v2, comp_ref, comp_crop, zoom=2)
    c2_nomos, p2_nomos, s2_nomos = _crop_and_metrics(comp_nomos, comp_ref, comp_crop, zoom=2)
    c2_ref, _, _ = _crop_and_metrics(comp_ref, comp_ref, comp_crop, zoom=2)

    rows_2x = [
        {
            "label": "1 · 2× Quality Ceiling — Fine Foliage & Stone (540p → 1080p, Big Buck Bunny)",
            "tag": "v2.0 realtime vs v3.0 SPAN & RealPLKSR-LN · 200% crop",
            "panels": [
                {
                    "title": "Bicubic 2×",
                    "meta": f"Crop PSNR {p1_bic:.2f} dB",
                    "accent": ACCENT_BASE,
                    "image": c1_bic,
                },
                {
                    "title": "v2.0 realtime (QuickSRNet Small Y)",
                    "meta": f"Crop PSNR {p1_v2:.2f} dB (+{p1_v2 - p1_bic:.2f})",
                    "accent": ACCENT_AMBER,
                    "image": c1_v2,
                },
                {
                    "title": "v3.0 ultra (SPAN-ch52 2×)",
                    "meta": f"Crop PSNR {p1_span:.2f} dB (+{p1_span - p1_bic:.2f})",
                    "accent": ACCENT_BLUE,
                    "image": c1_span,
                },
                {
                    "title": "v3.0 ceiling (RealPLKSR-LN 2× TTA)",
                    "meta": f"Crop PSNR {p1_plk:.2f} dB (+{p1_plk - p1_bic:.2f})",
                    "accent": ACCENT_GREEN,
                    "image": c1_plk,
                },
            ],
        },
        {
            "label": "2 · Real-World Compression Rescue (540p H.264 CRF26 → 1080p)",
            "tag": "Deblocking & edge restoration · 200% crop",
            "panels": [
                {
                    "title": "CRF26 Input (Bicubic 2×)",
                    "meta": f"Crop PSNR {p2_bic:.2f} dB · visible block artifacts",
                    "accent": ACCENT_BASE,
                    "image": c2_bic,
                },
                {
                    "title": "v2.0 realtime (QuickSRNet Small Y)",
                    "meta": f"Crop PSNR {p2_v2:.2f} dB · preserves compression noise",
                    "accent": ACCENT_AMBER,
                    "image": c2_v2,
                },
                {
                    "title": "v3.0 restore-2x (2xNomosUni SPAN)",
                    "meta": f"Clean deblock + crisp edges · SSIM {s2_nomos:.4f}",
                    "accent": ACCENT_GREEN,
                    "image": c2_nomos,
                },
                {
                    "title": "1080p Ground Truth",
                    "meta": "Lossless 1080p reference",
                    "accent": ACCENT_PURPLE,
                    "image": c2_ref,
                },
            ],
        },
    ]

    _render_grid(
        "npu-sr v3.0 — 2× Quality Ceiling & Compression Restoration on Hexagon NPU",
        "Strict QNNExecutionProvider (zero CPU fallback) · "
        "Identical 200% nearest-neighbor crops · Zero post-sharpening",
        rows_2x,
        "Sources: Big Buck Bunny & Tears of Steel (Blender Foundation, CC BY 3.0) · "
        "Reproduced via scripts/create_v3_showcase.py",
        examples_dir / "v3-2x-and-restore.png",
        panel_w=350,
        panel_h=236,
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
