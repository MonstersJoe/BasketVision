#!/usr/bin/env python3
"""Generate crisp minimalist 32-bit RGBA geometric NBA team badges for all 28 missing teams.

Single source of truth for team brand colors: tools/nba_teams.py::NBA_TEAM_COLORS
(synced with src/ui/Theme.cpp::kNbaTeams).

Preserves existing custom badges (`dal.png`, `was.png`) untouched and writes strictly
32-bit 4-channel RGBA PNGs (`mode='RGBA'`, `CV_8UC4`, 96x96) rendered with 4x
supersampling for sharp anti-aliasing across native 96px, 24px header, and 17px
tactical-board minimap scales on dark hardwood (`#1A1714`) surfaces.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure sibling tools/ modules are importable regardless of working directory.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from nba_teams import NBA_CODES, NBA_TEAM_COLORS  # noqa: E402

# Existing raster team logos that must never be overwritten.
PRESERVED_CODES = frozenset({"DAL", "WAS"})

# Dark broadcast UI surface references (src/ui/Theme.cpp::makePalette).
DARK_COURT_FLOOR = (0x1A, 0x17, 0x14)
DARK_PILL_BG = (0x1C, 0x1D, 0x21)
DARK_PANEL_BG = (0x17, 0x18, 0x1B)
DARK_INK = (0x10, 0x11, 0x13)


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Expected #RRGGBB hex color, got {hex_color!r}")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(ch: int) -> float:
        v = ch / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgb[0]) + 0.7152 * _lin(rgb[1]) + 0.0722 * _lin(rgb[2])


def contrast_ratio(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1 = relative_luminance(c1)
    l2 = relative_luminance(c2)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def blend_rgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def darken(rgb: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return blend_rgb(rgb, (8, 10, 14), amount)


def lighten(rgb: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return blend_rgb(rgb, (252, 253, 255), amount)


def load_athletic_font(
    size_px: int, width_axis: int = 80
) -> ImageFont.FreeTypeFont:
    """Load crisp bold condensed athletic sans-serif font matching Theme.cpp."""
    candidates = [
        ("C:/Windows/Fonts/bahnschrift.ttf", True),
        ("C:/Windows/Fonts/arialbd.ttf", False),
        ("C:/Windows/Fonts/segoeuib.ttf", False),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", False),
    ]
    for font_path, is_var in candidates:
        if not os.path.isfile(font_path):
            continue
        font = ImageFont.truetype(font_path, size_px)
        if is_var:
            try:
                font.set_variation_by_axes([700, max(75, min(100, width_axis))])
            except Exception:
                try:
                    font.set_variation_by_name("Bold Condensed")
                except Exception:
                    pass
        return font
    raise RuntimeError(
        "No bold TrueType sans-serif font found to render NBA team monograms."
    )


def fit_monogram_font(
    code: str, max_w: float, max_h: float, base_size: int
) -> tuple[ImageFont.FreeTypeFont, tuple[int, int, int, int]]:
    """Choose consistent bold condensed font size & width axis so 3 letters sit cleanly inside the medallion."""
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    for width_axis in (84, 79, 75):
        size = base_size
        while size >= 24:
            font = load_athletic_font(size, width_axis=width_axis)
            bbox = draw.textbbox((0, 0), code, font=font, stroke_width=0)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            if tw <= max_w and th <= max_h:
                return font, bbox
            size -= 4
    font = load_athletic_font(24, width_axis=75)
    return font, draw.textbbox((0, 0), code, font=font, stroke_width=0)


def choose_badge_tones(
    primary: tuple[int, int, int], secondary: tuple[int, int, int]
) -> dict[str, tuple[int, int, int]]:
    """Derive harmonious high-contrast rim, inner hairline, seam, and monogram tones."""
    p_lum = relative_luminance(primary)
    s_lum = relative_luminance(secondary)
    is_light_primary = p_lum > 0.42

    # Ensure the outer accent rim stays legible against #1A1714 / #1C1D21 dark surfaces
    # while keeping each team's true secondary hue unmistakable.
    rim_color = secondary
    if contrast_ratio(rim_color, DARK_PILL_BG) < 1.85:
        # Lift very dark navy/black/purple rims slightly along their hue so they show crisp depth
        # rather than merging into the dark circular backing.
        rim_color = lighten(secondary, 0.22 if max(secondary) < 55 else 0.16)

    # Inner hairline separates primary core from secondary rim cleanly at both 96px and 17px.
    if is_light_primary:
        hairline = darken(secondary, 0.20) if s_lum < 0.18 else (24, 27, 34)
        outer_bevel = lighten(primary, 0.35)
    else:
        if contrast_ratio(primary, secondary) < 1.85:
            # Close-luminance pairs (DET red/blue, LAC red/blue, PHI blue/red, OKC blue/red, NYK orange/blue)
            # get a crisp bright metallic-white separator ring so both brand colors pop cleanly.
            hairline = (242, 245, 249)
        elif s_lum > 0.45:
            hairline = darken(primary, 0.52)
        else:
            hairline = (232, 237, 244)
        outer_bevel = lighten(rim_color, 0.25) if contrast_ratio(rim_color, DARK_INK) < 3.0 else darken(rim_color, 0.30)

    # Monogram ink & contrast casing (strictly targeting >= 5.5:1 WCAG readability).
    if is_light_primary:
        # Bright gold/silver primaries (LAL, DEN, IND, UTA, BKN, SAS): deep brand-secondary lettering.
        text_fill = secondary
        for step in range(1, 8):
            if contrast_ratio(text_fill, primary) >= 6.2:
                break
            text_fill = darken(secondary, 0.12 * step)
        text_stroke = lighten(primary, 0.48)
        seam_color = darken(primary, 0.26)
        pip_color = text_fill
    else:
        # Deep/vibrant primaries: crisp athletic white monogram + dark contrast casing.
        text_fill = (250, 251, 253)
        text_stroke = darken(secondary if s_lum < 0.20 else primary, 0.68)
        seam_color = darken(primary, 0.38) if p_lum > 0.16 else lighten(primary, 0.24)
        pip_color = secondary if contrast_ratio(secondary, primary) >= 2.2 else (245, 247, 250)

    return {
        "rim": rim_color,
        "hairline": hairline,
        "outer_bevel": outer_bevel,
        "text_fill": text_fill,
        "text_stroke": text_stroke,
        "seam": seam_color,
        "pip": pip_color,
    }


def render_team_badge(
    code: str,
    primary_hex: str,
    secondary_hex: str,
    size: int = 96,
    supersample: int = 4,
) -> Image.Image:
    """Render a minimalist geometric NBA medallion badge as a 32-bit RGBA PIL Image."""
    S = size * supersample
    cx = S * 0.5
    cy = S * 0.5

    primary = hex_to_rgb(primary_hex)
    secondary = hex_to_rgb(secondary_hex)
    tones = choose_badge_tones(primary, secondary)

    # Radii scaled cleanly to S (at size=96, S=384 -> outer R=186 leaves 1.5px final AA margin)
    r_outer = S * 0.484
    r_rim_outer = S * 0.464
    r_rim_inner = S * 0.396
    r_core = S * 0.376

    # 1) Build base pixel coordinate grids for smooth analytic AA shading & crisp circular masks.
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = xx + 0.5 - cx
    dy = yy + 0.5 - cy
    dist = np.sqrt(dx * dx + dy * dy)

    # Smooth analytic coverage for each concentric circle (1.0px AA feather at supersampled scale).
    def circle_mask(radius: float) -> np.ndarray:
        return np.clip(radius - dist + 0.5, 0.0, 1.0)

    m_outer = circle_mask(r_outer)
    m_rim_outer = circle_mask(r_rim_outer)
    m_rim_inner = circle_mask(r_rim_inner)
    m_core = circle_mask(r_core)

    # Subtle vertical studio gradient on the primary medallion core (+9% top sheen, -11% lower depth)
    # and on the secondary rim so it feels crafted rather than flat.
    v_norm = np.clip((dy / r_core) * 0.5 + 0.5, 0.0, 1.0)  # 0 at top, 1 at bottom
    p_top = np.array(lighten(primary, 0.11), dtype=np.float32)
    p_mid = np.array(primary, dtype=np.float32)
    p_bot = np.array(darken(primary, 0.14), dtype=np.float32)
    core_rgb = np.where(
        v_norm[..., None] < 0.5,
        p_top * (1.0 - 2.0 * v_norm[..., None]) + p_mid * (2.0 * v_norm[..., None]),
        p_mid * (2.0 - 2.0 * v_norm[..., None]) + p_bot * (2.0 * v_norm[..., None] - 1.0),
    )

    # Subtle top specular arc highlight inside upper hemisphere
    spec_dy = (dy + r_core * 0.42) / (r_core * 0.78)
    spec_dx = dx / (r_core * 0.92)
    spec_glow = np.clip(1.0 - (spec_dx * spec_dx + spec_dy * spec_dy), 0.0, 1.0) ** 2.2
    core_rgb = np.clip(core_rgb + spec_glow[..., None] * 18.0, 0.0, 255.0)

    r_top = np.array(lighten(tones["rim"], 0.12), dtype=np.float32)
    r_bot = np.array(darken(tones["rim"], 0.16), dtype=np.float32)
    rv_norm = np.clip((dy / r_rim_outer) * 0.5 + 0.5, 0.0, 1.0)
    rim_rgb = r_top * (1.0 - rv_norm[..., None]) + r_bot * rv_norm[..., None]

    # Composite concentric layers (outer dark edge -> accent rim -> inner hairline -> primary core).
    outer_edge_rgb = np.array(DARK_INK, dtype=np.float32)
    bevel_rgb = np.array(tones["outer_bevel"], dtype=np.float32)
    hair_rgb = np.array(tones["hairline"], dtype=np.float32)

    m_bevel = circle_mask(r_outer - S * 0.011)
    rgb = np.zeros((S, S, 3), dtype=np.float32)
    rgb[:] = outer_edge_rgb
    rgb = rgb * (1.0 - m_bevel[..., None]) + bevel_rgb * m_bevel[..., None]
    rgb = rgb * (1.0 - m_rim_outer[..., None]) + rim_rgb * m_rim_outer[..., None]
    rgb = rgb * (1.0 - m_rim_inner[..., None]) + hair_rgb * m_rim_inner[..., None]
    rgb = rgb * (1.0 - m_core[..., None]) + core_rgb * m_core[..., None]

    # 2) Minimalist geometric basketball seams inside the primary core (analytic distance field for perfection).
    seam_w = S * 0.0145  # ~1.4px final
    # Twin curved lateral basketball ribs (circles centered symmetrically left/right outside medallion)
    arc_cx = r_core * 1.18
    arc_r = r_core * 0.86
    d_left = np.abs(np.sqrt((dx + arc_cx) ** 2 + dy * dy) - arc_r)
    d_right = np.abs(np.sqrt((dx - arc_cx) ** 2 + dy * dy) - arc_r)
    # Subtle vertical center rib (interrupted behind the monogram band so letters stay clean)
    d_vert = np.abs(dx)
    mid_band_clear = np.clip((np.abs(dy) - r_core * 0.42) / (r_core * 0.16), 0.0, 1.0)
    seam_left = np.clip(seam_w * 0.5 - d_left + 0.5, 0.0, 1.0)
    seam_right = np.clip(seam_w * 0.5 - d_right + 0.5, 0.0, 1.0)
    seam_vert = np.clip(seam_w * 0.42 - d_vert + 0.5, 0.0, 1.0) * mid_band_clear
    seam_mask = np.maximum(np.maximum(seam_left, seam_right), seam_vert) * m_core * 0.34

    seam_col = np.array(tones["seam"], dtype=np.float32)
    rgb = rgb * (1.0 - seam_mask[..., None]) + seam_col * seam_mask[..., None]

    # Pack into RGBA PIL image (transparent outside r_outer).
    alpha = np.clip(np.round(m_outer * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([np.clip(np.round(rgb), 0, 255).astype(np.uint8), alpha])
    img = Image.fromarray(rgba, mode="RGBA")

    # 3) Subtle athletic crest micro-accents (top & bottom diamond pips inside core poles)
    #    providing clean vertical symmetry without cluttering 17px minimap readability.
    overlay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    pip_d = S * 0.024
    pip_col_rgba = (*tones["pip"], 225)
    for py in (cy - r_core * 0.72, cy + r_core * 0.72):
        odraw.polygon(
            [
                (cx, py - pip_d),
                (cx + pip_d * 1.35, py),
                (cx, py + pip_d),
                (cx - pip_d * 1.35, py),
            ],
            fill=pip_col_rgba,
        )

    # 4) Bold centered 3-letter team monogram with crisp contrast casing & subtle shadow.
    max_text_w = r_core * 1.62
    max_text_h = r_core * 0.80
    font, bbox = fit_monogram_font(
        code, max_w=max_text_w, max_h=max_text_h, base_size=int(round(S * 0.335))
    )
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = cx - tw * 0.5 - bbox[0]
    ty = cy - th * 0.5 - bbox[1]

    p_lum = relative_luminance(primary)
    stroke_w = max(2, int(round(S * (0.014 if p_lum > 0.42 else 0.022))))

    # Soft dark drop-shadow behind dark-primary white monograms for instant figure-ground pop.
    if p_lum <= 0.42:
        shadow_off = max(2, int(round(S * 0.011)))
        odraw.text(
            (tx, ty + shadow_off),
            code,
            font=font,
            fill=(10, 12, 16, 150),
            stroke_width=stroke_w,
            stroke_fill=(10, 12, 16, 150),
        )

    stroke_alpha = 140 if p_lum > 0.42 else 235
    odraw.text(
        (tx, ty),
        code,
        font=font,
        fill=(*tones["text_fill"], 255),
        stroke_width=stroke_w,
        stroke_fill=(*tones["text_stroke"], stroke_alpha),
    )

    # Mask overlay strictly to the circular medallion silhouette so nothing bleeds outside alpha.
    ov_arr = np.array(overlay, dtype=np.float32)
    ov_arr[..., 3] *= m_outer
    overlay_masked = Image.fromarray(np.clip(ov_arr, 0, 255).astype(np.uint8), mode="RGBA")
    img = Image.alpha_composite(img, overlay_masked)

    # 5) Downsample 4x -> native size with Lanczos filter and enforce strict RGBA mode.
    out = img.resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")
    return out


def verify_all_team_badges(teams_dir: Path) -> list[dict[str, object]]:
    """Verify all 30 NBA team PNGs load as CV_8UC4 RGBA with non-empty alpha transparency."""
    results: list[dict[str, object]] = []
    errors: list[str] = []
    for code in NBA_CODES:
        path = teams_dir / f"{code.lower()}.png"
        if not path.is_file():
            errors.append(f"Missing badge: {path}")
            continue
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None:
            errors.append(f"cv2.imread failed: {path}")
            continue
        if im.ndim != 3 or im.shape[2] != 4 or im.dtype != np.uint8:
            errors.append(
                f"Invalid CV_8UC4 format for {path}: shape={im.shape}, dtype={im.dtype}"
            )
            continue
        alpha = im[:, :, 3]
        a_min, a_max = int(alpha.min()), int(alpha.max())
        transparent_frac = float((alpha < 16).mean())
        opaque_frac = float((alpha > 240).mean())
        if a_min > 10 or a_max < 245 or transparent_frac < 0.08 or opaque_frac < 0.40:
            errors.append(
                f"Unexpected alpha distribution for {path}: min={a_min}, max={a_max}, "
                f"trans={transparent_frac:.3f}, opaque={opaque_frac:.3f}"
            )
        with Image.open(path) as pil_im:
            if pil_im.mode != "RGBA":
                errors.append(f"PIL mode != RGBA for {path}: {pil_im.mode}")
        results.append(
            {
                "code": code,
                "path": str(path),
                "shape": tuple(im.shape),
                "dtype": str(im.dtype),
                "alpha_min": a_min,
                "alpha_max": a_max,
                "opaque_frac": round(opaque_frac, 3),
                "transparent_frac": round(transparent_frac, 3),
            }
        )
    if errors:
        raise RuntimeError("Badge verification failed:\n  " + "\n  ".join(errors))
    return results


def render_contact_sheet(teams_dir: Path, out_path: Path) -> None:
    """Build a visual inspection sheet of all 30 NBA badges on dark hardwood (#1A1714) at native + 18px minimap scale."""
    cols = 6
    rows = 5
    cell_w = 190
    cell_h = 152
    margin = 24
    header_h = 56
    W = margin * 2 + cols * cell_w
    H = header_h + margin + rows * cell_h + margin

    sheet = Image.new("RGB", (W, H), DARK_COURT_FLOOR)
    draw = ImageDraw.Draw(sheet)
    title_font = load_athletic_font(24, width_axis=90)
    lbl_font = load_athletic_font(15, width_axis=88)
    sub_font = load_athletic_font(12, width_axis=90)

    draw.text(
        (margin, 14),
        "BasketVision — 30-Team NBA RGBA Badges (Native 96px + Simulated 18px Minimap Dot on #1A1714)",
        font=title_font,
        fill=(236, 238, 240),
    )

    for idx, code in enumerate(NBA_CODES):
        r = idx // cols
        c = idx % cols
        x0 = margin + c * cell_w
        y0 = header_h + r * cell_h

        # Subtle dark card tile
        draw.rounded_rectangle(
            [x0 + 6, y0 + 6, x0 + cell_w - 6, y0 + cell_h - 6],
            radius=8,
            fill=DARK_PANEL_BG,
            outline=(0x2E, 0x31, 0x38),
            width=1,
        )

        badge_path = teams_dir / f"{code.lower()}.png"
        with Image.open(badge_path) as raw_badge:
            badge = raw_badge.convert("RGBA")

        # Left: native 96x96 composite on #1A1714 court swatch
        swatch_x, swatch_y = x0 + 16, y0 + 18
        draw.rounded_rectangle(
            [swatch_x - 4, swatch_y - 4, swatch_x + 100, swatch_y + 100],
            radius=6,
            fill=DARK_COURT_FLOOR,
            outline=(0x24, 0x26, 0x2A),
            width=1,
        )
        bw, bh = badge.size
        bx = swatch_x + (96 - bw) // 2
        by = swatch_y + (96 - bh) // 2
        sheet.paste(badge, (bx, by), badge)

        # Right: simulated minimap badge (exact TacticalCardDraw geometry: r=9, ink halo r+2, pillBg r, logo 17px, team rim)
        pri_rgb = hex_to_rgb(NBA_TEAM_COLORS[code][0])
        mcx, mcy = x0 + 146, y0 + 50
        mr = 9
        draw.ellipse([mcx - mr - 2, mcy - mr - 2, mcx + mr + 2, mcy + mr + 2], fill=DARK_INK)
        draw.ellipse([mcx - mr, mcy - mr, mcx + mr, mcy + mr], fill=DARK_PILL_BG)
        mini_dim = 17
        scale = mini_dim / max(bw, bh)
        mini = badge.resize(
            (max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))),
            Image.Resampling.LANCZOS,
        )
        sheet.paste(mini, (mcx - mini.width // 2, mcy - mini.height // 2), mini)
        draw.ellipse([mcx - mr, mcy - mr, mcx + mr, mcy + mr], outline=pri_rgb, width=1)

        # Simulated 24px header icon below the 18px minimap dot
        hcx, hcy = x0 + 146, y0 + 92
        hdim = 24
        hscale = hdim / max(bw, bh)
        hdr = badge.resize(
            (max(8, int(round(bw * hscale))), max(8, int(round(bh * hscale)))),
            Image.Resampling.LANCZOS,
        )
        sheet.paste(hdr, (hcx - hdr.width // 2, hcy - hdr.height // 2), hdr)

        tag = f"{code} (orig)" if code in PRESERVED_CODES else code
        draw.text((x0 + 16, y0 + 123), tag, font=lbl_font, fill=(236, 238, 240))
        draw.text((x0 + 126, y0 + 124), "18/24", font=sub_font, fill=(135, 139, 148))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 28 missing 32-bit RGBA NBA team badges (preserving dal.png & was.png)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_TOOLS_DIR.parent / "bin" / "data" / "teams",
        help="Target directory for team PNGs (default: bin/data/teams).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=96,
        help="Output square badge resolution in pixels (default: 96).",
    )
    parser.add_argument(
        "--supersample",
        type=int,
        default=4,
        help="Supersampling factor for crisp anti-aliased rendering (default: 4).",
    )
    parser.add_argument(
        "--grid-out",
        type=Path,
        default=None,
        help="Optional output path for a 30-team dark-UI visual contact sheet PNG.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify all 30 existing PNGs without generating files.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    if not args.verify_only:
        for code in NBA_CODES:
            if code in PRESERVED_CODES:
                continue
            primary_hex, secondary_hex = NBA_TEAM_COLORS[code]
            badge = render_team_badge(
                code=code,
                primary_hex=primary_hex,
                secondary_hex=secondary_hex,
                size=args.size,
                supersample=args.supersample,
            )
            dst = out_dir / f"{code.lower()}.png"
            # Strictly write 32-bit 4-channel RGBA PNG (never paletted or RGB-stripped).
            badge.convert("RGBA").save(dst, format="PNG", compress_level=6)
            generated.append(code)

    stats = verify_all_team_badges(out_dir)
    print(
        f"[team-badges] generated={len(generated)} preserved={len(PRESERVED_CODES)} "
        f"verified={len(stats)}/{len(NBA_CODES)} CV_8UC4 RGBA PNGs in {out_dir}"
    )

    if args.grid_out is not None:
        render_contact_sheet(out_dir, args.grid_out)
        print(f"[team-badges] contact sheet -> {args.grid_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
