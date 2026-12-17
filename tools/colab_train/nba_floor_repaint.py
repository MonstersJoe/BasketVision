"""NBA Cup & 2025 Multi-Arena Synthetic Floor Repainting (Phase 1 Round 0).

Authors exact NBA court region polygons DIRECTLY from `bin/data/courts/nba.json`
(28.65m x 15.24m NBA geometry: outer court, paint/key rectangles, inside-3pt arc +
corner straight lines, NBA Cup center runway strip, free-throw/center circles,
apron/sideline area, and white court-line preservation mask).

NEVER reuses `tools/court_draw.py` (which mixes FIBA `r3 = 6.86 m`).

Coordinate system (matches `src/core/CourtSpec.h` & `bin/data/courts/nba.json`):
  - Origin = one baseline corner (0, 0) m
  - X-axis = along sideline in [0, length] = [0, 28.65] m
  - Y-axis = along baseline in [0, width]  = [0, 15.24] m
  - Homography H maps court meters (x, y, 1)^T -> image pixels (u, v, w)^T

Provides:
  1. Fast online NumPy/OpenCV augmentation hook (`NBAFloorRepainter`) callable
     directly inside PyTorch DataLoader workers during `train_court_kp` training.
  2. Offline preview CLI that loads real calibrated frames (`calib.bvbin` +
     `tracks.bvbin`) from a cached ClipBundle and saves a visual sanity grid.

Usage (offline preview):
  python tools/colab_train/nba_floor_repaint.py --clip 2025-01-27-was-vs-dal --out preview.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import threading
from typing import Any

import cv2
import numpy as np

def resolve_default_nba_json() -> Path:
    """Resolve `nba.json` across both repo tree and standalone Colab `code_bundle.zip` layouts."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "nba.json",
        here.parents[1] / "bin" / "data" / "courts" / "nba.json" if len(here.parents) >= 2 else here / "nba.json",
        Path.cwd() / "bin" / "data" / "courts" / "nba.json",
        Path.cwd() / "nba.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[1]


PROJECT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) >= 3 else Path(__file__).resolve().parent
DEFAULT_NBA_JSON = resolve_default_nba_json()

# Canonical 33-keypoint NBA vertices helper constants (matching CourtCalibrator.cpp)
DEFAULT_BASE_KEY = 4.24
DEFAULT_TP_CORNER_X = 8.35
DEFAULT_TP_CENTER_X = 8.84


def load_nba_court_spec(json_path: Path | str = DEFAULT_NBA_JSON) -> dict[str, float]:
    """Load exact NBA court dimensions (meters) directly from `bin/data/courts/nba.json`.

    Inputs:
      json_path: Path to NBA CourtSpec JSON (defaults to `bin/data/courts/nba.json`).
    Returns:
      Dict of float court dimensions in meters (length, width, paintWidth, paintDepth,
      threeRadius, cornerThreeDist, rimToBaseline, centerCircleRadius, restrictedAreaRadius).
    """
    p = Path(json_path)
    if not p.is_file():
        raise FileNotFoundError(f"NBA court spec JSON not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    required = (
        "length",
        "width",
        "paintWidth",
        "paintDepth",
        "threeRadius",
        "cornerThreeDist",
        "rimToBaseline",
        "centerCircleRadius",
    )
    spec: dict[str, float] = {}
    for k in required:
        if k not in raw or raw[k] is None:
            raise ValueError(f"Missing required key '{k}' in {p}")
        spec[k] = float(raw[k])
    spec["restrictedAreaRadius"] = float(raw.get("restrictedAreaRadius", 1.22))
    # Sanity verify this is genuine NBA geometry (not FIBA 28.0 x 15.0 / r3=6.75-6.86)
    if abs(spec["length"] - 28.65) > 0.25 or abs(spec["threeRadius"] - 7.24) > 0.15:
        raise ValueError(
            f"Unexpected court dimensions in {p}: length={spec['length']}, threeRadius={spec['threeRadius']} "
            "(expected NBA 28.65m and threeRadius=7.24m)."
        )
    return spec


def _sample_arc(cx: float, cy: float, r: float, a0: float, a1: float, n_seg: int) -> np.ndarray:
    """Sample `n_seg + 1` points along a circular arc from `a0` to `a1` radians in meters."""
    angles = np.linspace(float(a0), float(a1), max(4, int(n_seg)) + 1, dtype=np.float64)
    xs = cx + r * np.cos(angles)
    ys = cy + r * np.sin(angles)
    return np.column_stack([xs, ys]).astype(np.float32)


def _rot180(pts: np.ndarray, length: float, width: float) -> np.ndarray:
    """Rotate court coordinates 180 degrees around court center: (x, y) -> (L - x, W - y)."""
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = float(length) - pts[:, 0]
    out[:, 1] = float(width) - pts[:, 1]
    return out


def build_nba_court_polygons(
    spec: dict[str, float] | None = None,
    apron_x_m: float = 2.6,
    apron_y_m: float = 2.2,
    arc_segments: int = 48,
) -> dict[str, Any]:
    """Construct exact closed NBA court region polygons and line polylines in meters from `nba.json`.

    Matches `src/core/CourtSpec.cpp::buildCourtLines` geometry verbatim.
    All coordinates are in court meters with origin at (0, 0), X in [0, 28.65], Y in [0, 15.24].

    Returns dict with keys:
      - `spec`: loaded court spec dict
      - `outer_court`: (4, 2) float32 polygon `[0, L] x [0, W]`
      - `apron_outer`: (4, 2) float32 polygon `[-apron_x, L+apron_x] x [-apron_y, W+apron_y]`
      - `paint_left`, `paint_right`: (4, 2) float32 paint/key polygons
      - `inside_3pt_left`, `inside_3pt_right`: (N, 2) float32 closed 3-point interior polygons
      - `center_runway`: (4, 2) float32 NBA Cup full-length center runway strip (`width = paintWidth`)
      - `center_circle`: (M, 2) float32 center circle polygon
      - `ft_circle_left`, `ft_circle_right`: (M, 2) float32 free-throw circles
      - `court_lines`: list of (K, 2) float32 polylines for crisp white court-line preservation
      - `court_verts_33`: (33, 2) float32 canonical keypoint coordinates in meters
    """
    if spec is None:
        spec = load_nba_court_spec(DEFAULT_NBA_JSON)

    L = float(spec["length"])
    W = float(spec["width"])
    cx = 0.5 * L
    cy = 0.5 * W
    paint_w = float(spec["paintWidth"])
    paint_d = float(spec["paintDepth"])
    r3 = float(spec["threeRadius"])
    c3 = float(spec["cornerThreeDist"])
    rim_x = float(spec["rimToBaseline"])
    cc_r = float(spec["centerCircleRadius"])
    ra_r = float(spec.get("restrictedAreaRadius", 1.22))

    y0_paint = cy - 0.5 * paint_w
    y1_paint = cy + 0.5 * paint_w

    outer_court = np.array(
        [[0.0, 0.0], [L, 0.0], [L, W], [0.0, W]],
        dtype=np.float32,
    )
    apron_outer = np.array(
        [
            [-apron_x_m, -apron_y_m],
            [L + apron_x_m, -apron_y_m],
            [L + apron_x_m, W + apron_y_m],
            [-apron_x_m, W + apron_y_m],
        ],
        dtype=np.float32,
    )

    paint_left = np.array(
        [[0.0, y0_paint], [paint_d, y0_paint], [paint_d, y1_paint], [0.0, y1_paint]],
        dtype=np.float32,
    )
    paint_right = _rot180(paint_left, L, W)

    # NBA Cup signature center runway strip running baseline-to-baseline along middle lane width
    center_runway = np.array(
        [[0.0, y0_paint], [L, y0_paint], [L, y1_paint], [0.0, y1_paint]],
        dtype=np.float32,
    )

    # Exact NBA 3-point arc + straight corner lines (matches CourtSpec.cpp:234-250)
    dy = cy - c3
    dx = math.sqrt(max(0.0, r3 * r3 - dy * dy))
    xj = rim_x + dx
    half_sweep = math.atan2(dy, dx)

    arc_left = _sample_arc(rim_x, cy, r3, -half_sweep, half_sweep, arc_segments)
    inside_3pt_left = np.vstack(
        [
            np.array([[0.0, c3], [xj, c3]], dtype=np.float32),
            arc_left[1:-1],
            np.array([[xj, W - c3], [0.0, W - c3]], dtype=np.float32),
        ]
    ).astype(np.float32)
    inside_3pt_right = _rot180(inside_3pt_left, L, W)

    center_circle = _sample_arc(cx, cy, cc_r, 0.0, 2.0 * math.pi, arc_segments)[:-1]
    ft_circle_left = _sample_arc(paint_d, cy, cc_r, 0.0, 2.0 * math.pi, arc_segments)[:-1]
    ft_circle_right = _rot180(ft_circle_left, L, W)

    # Exact court-line polylines (for image-space white court-line preservation)
    ra_left = _sample_arc(rim_x, cy, ra_r, -0.5 * math.pi, 0.5 * math.pi, 20)
    ra_right = _rot180(ra_left, L, W)
    three_line_left = np.vstack(
        [
            np.array([[0.0, c3], [xj, c3]], dtype=np.float32),
            arc_left[1:],
            np.array([[0.0, W - c3]], dtype=np.float32),
        ]
    ).astype(np.float32)
    three_line_right = _rot180(three_line_left, L, W)

    # Subdivide long straight lines so near-plane perspective clipping stays exact on zoomed shots
    def _subdiv_seg(p0: tuple[float, float], p1: tuple[float, float], steps: int = 16) -> np.ndarray:
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
        a = np.array(p0, dtype=np.float32)[None, :]
        b = np.array(p1, dtype=np.float32)[None, :]
        return a + (b - a) * t

    court_lines: list[np.ndarray] = [
        _subdiv_seg((0.0, 0.0), (0.0, W), 12),
        _subdiv_seg((L, 0.0), (L, W), 12),
        _subdiv_seg((0.0, 0.0), (L, 0.0), 24),
        _subdiv_seg((0.0, W), (L, W), 24),
        _subdiv_seg((cx, 0.0), (cx, W), 12),
        _subdiv_seg((0.0, y0_paint), (paint_d, y0_paint), 8),
        _subdiv_seg((paint_d, y0_paint), (paint_d, y1_paint), 8),
        _subdiv_seg((paint_d, y1_paint), (0.0, y1_paint), 8),
        _subdiv_seg((L, y0_paint), (L - paint_d, y0_paint), 8),
        _subdiv_seg((L - paint_d, y0_paint), (L - paint_d, y1_paint), 8),
        _subdiv_seg((L - paint_d, y1_paint), (L, y1_paint), 8),
        np.vstack([ft_circle_left, ft_circle_left[:1]]),
        np.vstack([ft_circle_right, ft_circle_right[:1]]),
        np.vstack([center_circle, center_circle[:1]]),
        ra_left,
        ra_right,
        three_line_left,
        three_line_right,
    ]

    # Canonical 33 vertices in court meters (matches export_colab_datasets.build_court_vertices_33)
    left_v = [
        (0.0, 0.0), (0.0, c3), (0.0, y0_paint), (0.0, y1_paint), (0.0, W - c3), (0.0, W),
        (DEFAULT_BASE_KEY, c3), (rim_x, cy), (DEFAULT_BASE_KEY, W - c3),
        (paint_d, y0_paint), (paint_d, cy), (paint_d, y1_paint),
        (DEFAULT_TP_CENTER_X, cy), (DEFAULT_TP_CORNER_X, 0.0), (DEFAULT_TP_CORNER_X, W),
    ]
    mid_v = [(cx, 0.0), (cx, cy), (cx, W)]
    right_v = [(L - x, W - y) for (x, y) in left_v]
    verts_33 = np.asarray(left_v + mid_v + right_v, dtype=np.float32)

    return {
        "spec": spec,
        "outer_court": outer_court,
        "apron_outer": apron_outer,
        "paint_left": paint_left,
        "paint_right": paint_right,
        "inside_3pt_left": inside_3pt_left,
        "inside_3pt_right": inside_3pt_right,
        "center_runway": center_runway,
        "center_circle": center_circle,
        "ft_circle_left": ft_circle_left,
        "ft_circle_right": ft_circle_right,
        "court_lines": court_lines,
        "court_verts_33": verts_33,
    }


def _homography_w_sign(H: np.ndarray, spec: dict[str, float]) -> float:
    """Determine positive depth sign at court center for behind-camera clipping."""
    cx = 0.5 * float(spec["length"])
    cy = 0.5 * float(spec["width"])
    w_ref = float(H[2, 0] * cx + H[2, 1] * cy + H[2, 2])
    return 1.0 if w_ref >= 0.0 else -1.0


def _clip_polygon_homogeneous(hom_pts: np.ndarray, w_min: float = 1e-4) -> np.ndarray:
    """Clip a closed homogeneous polygon `(N, 3)` against the positive depth plane `w >= w_min`."""
    n = len(hom_pts)
    if n < 3:
        return np.empty((0, 3), dtype=np.float64)
    out: list[np.ndarray] = []
    prev = hom_pts[-1]
    prev_in = float(prev[2]) >= w_min
    for i in range(n):
        cur = hom_pts[i]
        cur_in = float(cur[2]) >= w_min
        if cur_in:
            if not prev_in:
                t = (w_min - float(prev[2])) / max(1e-12, float(cur[2] - prev[2]))
                out.append(prev + t * (cur - prev))
            out.append(cur)
        elif prev_in:
            t = (float(prev[2]) - w_min) / max(1e-12, float(prev[2] - cur[2]))
            out.append(prev + t * (cur - prev))
        prev = cur
        prev_in = cur_in
    if len(out) < 3:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def project_polygon_to_image(
    poly_m: np.ndarray,
    H: np.ndarray,
    w_sign: float = 1.0,
) -> np.ndarray:
    """Project a closed court-meter polygon `(N, 2)` via `H` into image pixel coords `(M, 2)` float32.

    Clips cleanly against the camera near plane before perspective division so extreme
    camera pans/zooms never produce wrap-around polygon artifacts.
    """
    n = len(poly_m)
    if n < 3:
        return np.empty((0, 2), dtype=np.float32)
    H_s = H.astype(np.float64) * float(w_sign)
    hom = np.empty((n, 3), dtype=np.float64)
    hom[:, :2] = poly_m.astype(np.float64)
    hom[:, 2] = 1.0
    proj = hom @ H_s.T
    clipped = _clip_polygon_homogeneous(proj, w_min=1e-4)
    if len(clipped) < 3:
        return np.empty((0, 2), dtype=np.float32)
    pts_2d = clipped[:, :2] / clipped[:, 2:3]
    if not np.all(np.isfinite(pts_2d)):
        return np.empty((0, 2), dtype=np.float32)
    return np.clip(pts_2d, -16384.0, 16384.0).astype(np.float32)


def _rasterize_polygon_mask(poly_m: np.ndarray, H: np.ndarray, w_sign: float, img_w: int, img_h: int) -> np.ndarray:
    """Rasterize a closed court polygon into a uint8 binary mask of shape `(img_h, img_w)`."""
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    pts = project_polygon_to_image(poly_m, H, w_sign)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def _rasterize_court_lines_mask(
    court_lines: list[np.ndarray],
    H: np.ndarray,
    w_sign: float,
    img_w: int,
    img_h: int,
    thickness_px: int = 5,
) -> np.ndarray:
    """Rasterize geometric NBA court line bands into a uint8 mask of shape `(img_h, img_w)`."""
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    H_s = H.astype(np.float64) * float(w_sign)
    w_min = 1e-4
    for line_m in court_lines:
        n = len(line_m)
        if n < 2:
            continue
        hom = np.empty((n, 3), dtype=np.float64)
        hom[:, :2] = line_m.astype(np.float64)
        hom[:, 2] = 1.0
        proj = hom @ H_s.T
        for i in range(n - 1):
            p0, p1 = proj[i], proj[i + 1]
            in0, in1 = float(p0[2]) >= w_min, float(p1[2]) >= w_min
            if not in0 and not in1:
                continue
            if not in0:
                t = (w_min - float(p0[2])) / max(1e-12, float(p1[2] - p0[2]))
                p0 = p0 + t * (p1 - p0)
            elif not in1:
                t = (w_min - float(p1[2])) / max(1e-12, float(p0[2] - p1[2]))
                p1 = p1 + t * (p0 - p1)
            u0, v0 = float(p0[0] / p0[2]), float(p0[1] / p0[2])
            u1, v1 = float(p1[0] / p1[2]), float(p1[1] / p1[2])
            if not (math.isfinite(u0) and math.isfinite(v0) and math.isfinite(u1) and math.isfinite(v1)):
                continue
            # Clip line segment to image bounds cleanly before int cast
            ok, pt0, pt1 = cv2.clipLine(
                (0, 0, img_w, img_h),
                (int(round(np.clip(u0, -16000.0, 16000.0))), int(round(np.clip(v0, -16000.0, 16000.0)))),
                (int(round(np.clip(u1, -16000.0, 16000.0))), int(round(np.clip(v1, -16000.0, 16000.0)))),
            )
            if ok:
                cv2.line(mask, pt0, pt1, 255, thickness=max(2, int(thickness_px)), lineType=cv2.LINE_AA)
    return mask


def estimate_homography_from_kps(
    kps_xy: np.ndarray,
    vis: np.ndarray,
    verts_33: np.ndarray,
) -> np.ndarray | None:
    """Recover court(m) -> image(px) homography from visible canonical 33 keypoints when `H` is absent."""
    mask = np.asarray(vis, dtype=np.float32).reshape(-1) > 0.5
    if int(mask.sum()) < 4:
        return None
    src = verts_33[mask].astype(np.float64)
    dst = np.asarray(kps_xy, dtype=np.float64).reshape(33, 2)[mask]
    # Check non-collinearity via bounding box span
    if np.ptp(src[:, 0]) < 1.0 or np.ptp(src[:, 1]) < 1.0:
        return None
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    return H.astype(np.float64)


# Curated 2024-25 / 2025-26 NBA Cup & 30-arena court palettes (RGB uint8 tuples):
# Each palette dict defines:
#   style: category label
#   main: main floor color (outside 3pt / wood)
#   inside3: optional inside-3pt tint (None -> same as main)
#   runway: optional NBA Cup center runway strip (None -> no runway)
#   paint: key/paint rectangle color
#   apron: sideline/baseline apron color
#   circle: optional center/FT circle accent
NBA_2025_PALETTES: list[dict[str, Any]] = [
    # --- NBA Cup full-painted saturated courts with contrasting center runway ---
    {
        "name": "cup_crimson_charcoal",
        "style": "nba_cup_full",
        "main": (176, 26, 40),
        "inside3": (152, 20, 34),
        "runway": (42, 44, 52),
        "paint": (30, 32, 40),
        "apron": (24, 24, 30),
        "circle": (196, 36, 50),
    },
    {
        "name": "cup_royal_blue_gold",
        "style": "nba_cup_full",
        "main": (24, 68, 168),
        "inside3": (20, 56, 146),
        "runway": (218, 166, 34),
        "paint": (18, 42, 108),
        "apron": (16, 34, 84),
        "circle": (228, 180, 44),
    },
    {
        "name": "cup_emerald_cream",
        "style": "nba_cup_full",
        "main": (18, 114, 66),
        "inside3": (14, 96, 54),
        "runway": (214, 204, 178),
        "paint": (16, 72, 44),
        "apron": (16, 52, 34),
        "circle": (26, 128, 74),
    },
    {
        "name": "cup_purple_gold",
        "style": "nba_cup_full",
        "main": (92, 36, 144),
        "inside3": (76, 28, 124),
        "runway": (232, 178, 36),
        "paint": (54, 20, 92),
        "apron": (32, 18, 56),
        "circle": (240, 190, 46),
    },
    {
        "name": "cup_teal_black",
        "style": "nba_cup_full",
        "main": (18, 128, 134),
        "inside3": (14, 108, 114),
        "runway": (34, 38, 44),
        "paint": (24, 26, 32),
        "apron": (16, 68, 76),
        "circle": (22, 146, 152),
    },
    {
        "name": "cup_navy_red",
        "style": "nba_cup_full",
        "main": (24, 42, 96),
        "inside3": (18, 34, 80),
        "runway": (186, 32, 46),
        "paint": (168, 24, 38),
        "apron": (16, 26, 62),
        "circle": (200, 38, 52),
    },
    {
        "name": "cup_wine_gold",
        "style": "nba_cup_full",
        "main": (122, 24, 48),
        "inside3": (104, 18, 40),
        "runway": (218, 174, 62),
        "paint": (44, 22, 32),
        "apron": (30, 16, 24),
        "circle": (144, 30, 56),
    },
    {
        "name": "cup_orange_navy",
        "style": "nba_cup_full",
        "main": (214, 96, 28),
        "inside3": (194, 82, 22),
        "runway": (26, 46, 104),
        "paint": (20, 36, 86),
        "apron": (24, 34, 66),
        "circle": (232, 112, 36),
    },
    {
        "name": "cup_slate_cyan",
        "style": "nba_cup_full",
        "main": (64, 72, 84),
        "inside3": (52, 60, 72),
        "runway": (24, 152, 198),
        "paint": (28, 34, 44),
        "apron": (26, 30, 38),
        "circle": (34, 168, 214),
    },
    {
        "name": "cup_forest_black",
        "style": "nba_cup_full",
        "main": (24, 82, 52),
        "inside3": (18, 68, 42),
        "runway": (34, 36, 38),
        "paint": (24, 26, 28),
        "apron": (18, 22, 22),
        "circle": (206, 196, 166),
    },
    # --- Two-tone NBA Cup / City Edition courts ---
    {
        "name": "twotone_gold_purple",
        "style": "nba_cup_twotone",
        "main": (228, 178, 48),
        "inside3": (198, 146, 36),
        "runway": (88, 34, 136),
        "paint": (72, 26, 116),
        "apron": (48, 22, 82),
        "circle": (236, 188, 56),
    },
    {
        "name": "twotone_ice_blue_navy",
        "style": "nba_cup_twotone",
        "main": (108, 164, 212),
        "inside3": (76, 134, 194),
        "runway": (24, 46, 98),
        "paint": (20, 38, 84),
        "apron": (18, 30, 68),
        "circle": (132, 184, 226),
    },
    {
        "name": "twotone_coral_teal",
        "style": "nba_cup_twotone",
        "main": (214, 78, 74),
        "inside3": (188, 60, 62),
        "runway": (22, 138, 142),
        "paint": (28, 30, 36),
        "apron": (24, 26, 32),
        "circle": (224, 92, 86),
    },
    # --- Dark / Charcoal / Black paint & apron (Intuit Dome, BKN, SAS, BOS, MIL, SAC) ---
    {
        "name": "dark_intuit_charcoal",
        "style": "dark_paint_arena",
        "main": (202, 174, 136),
        "inside3": (190, 160, 122),
        "runway": None,
        "paint": (34, 38, 46),
        "apron": (24, 28, 36),
        "circle": (186, 36, 48),
    },
    {
        "name": "dark_brooklyn_gray_wood",
        "style": "dark_paint_arena",
        "main": (152, 146, 140),
        "inside3": (138, 132, 128),
        "runway": None,
        "paint": (28, 28, 32),
        "apron": (20, 20, 24),
        "circle": (36, 36, 42),
    },
    {
        "name": "dark_sac_purple_black",
        "style": "dark_paint_arena",
        "main": (196, 164, 124),
        "inside3": (184, 152, 114),
        "runway": None,
        "paint": (58, 30, 96),
        "apron": (26, 24, 34),
        "circle": (74, 38, 118),
    },
    {
        "name": "dark_bos_mil_green",
        "style": "dark_paint_arena",
        "main": (208, 176, 130),
        "inside3": (198, 166, 120),
        "runway": None,
        "paint": (18, 92, 54),
        "apron": (16, 72, 42),
        "circle": (24, 108, 64),
    },
    # --- Warm orange / honey / red-tinted arenas (PHX, ATL, MIA, CLE, LAL) ---
    {
        "name": "warm_phx_orange",
        "style": "warm_high_sat_wood",
        "main": (220, 148, 72),
        "inside3": (206, 128, 56),
        "runway": None,
        "paint": (58, 28, 96),
        "apron": (196, 86, 26),
        "circle": (214, 102, 34),
    },
    {
        "name": "warm_atl_miami_red",
        "style": "warm_high_sat_wood",
        "main": (218, 162, 102),
        "inside3": (206, 144, 86),
        "runway": None,
        "paint": (176, 28, 42),
        "apron": (28, 26, 30),
        "circle": (186, 34, 48),
    },
    {
        "name": "warm_gold_hardwood",
        "style": "warm_high_sat_wood",
        "main": (226, 184, 96),
        "inside3": (214, 170, 82),
        "runway": None,
        "paint": (84, 34, 134),
        "apron": (48, 26, 84),
        "circle": (228, 182, 54),
    },
    # --- Classic varied arenas (cool maple + varied paint/apron) ---
    {
        "name": "classic_cool_maple_blue",
        "style": "color_shift_classic",
        "main": (212, 188, 152),
        "inside3": (202, 178, 142),
        "runway": None,
        "paint": (28, 74, 160),
        "apron": (22, 54, 124),
        "circle": (34, 84, 176),
    },
    {
        "name": "classic_pale_maple_red",
        "style": "color_shift_classic",
        "main": (218, 198, 164),
        "inside3": (210, 188, 154),
        "runway": None,
        "paint": (182, 34, 46),
        "apron": (146, 26, 38),
        "circle": (188, 40, 52),
    },
]


# Curated non-white / colored NBA City Edition & Cup court-line palettes (RGB uint8).
# Covers GSW red stencil lines, LAL/DEN gold lines, DAL/ORL royal blue, CHA/SAS teal, and BKN/LAC charcoal lines.
NBA_COLORED_LINE_PALETTES: dict[str, tuple[int, int, int]] = {
    "crimson_red": (204, 28, 42),
    "gold_yellow": (236, 186, 32),
    "royal_blue": (28, 92, 212),
    "teal_cyan": (18, 168, 174),
    "charcoal_black": (26, 28, 34),
}


def _sample_contrasting_line_color(
    main_col_01: np.ndarray,
    inside3_col_01: np.ndarray,
    rng: random.Random,
    explicit: tuple[int, int, int] | str | None = None,
) -> tuple[np.ndarray, str]:
    """Select a realistic non-white NBA court-line color with strong contrast against the floor."""
    if isinstance(explicit, str):
        key = explicit.strip().lower()
        rgb = NBA_COLORED_LINE_PALETTES.get(key)
        if rgb is None:
            raise ValueError(f"Unknown line_color '{explicit}'; expected one of {sorted(NBA_COLORED_LINE_PALETTES)}")
        return _jitter_palette_rgb(rgb, rng, amp=10), key
    if explicit is not None:
        rgb_t = (int(explicit[0]), int(explicit[1]), int(explicit[2]))
        return np.array(rgb_t, dtype=np.float32) * (1.0 / 255.0), "custom"

    main_255 = main_col_01 * 255.0
    in3_255 = inside3_col_01 * 255.0
    scored: list[tuple[float, str, tuple[int, int, int]]] = []
    for name, rgb in NBA_COLORED_LINE_PALETTES.items():
        c = np.array(rgb, dtype=np.float32)
        d_main = float(np.linalg.norm(c - main_255))
        d_in3 = float(np.linalg.norm(c - in3_255))
        # Also reward luminance contrast so lines pop under broadcast H.264 chroma subsampling
        luma_c = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        luma_m = 0.299 * main_255[0] + 0.587 * main_255[1] + 0.114 * main_255[2]
        contrast = min(d_main, d_in3) + 0.35 * abs(luma_c - luma_m)
        scored.append((contrast, name, rgb))

    viable = [(name, rgb) for (contrast, name, rgb) in scored if contrast >= 105.0]
    if not viable:
        scored.sort(key=lambda t: t[0], reverse=True)
        viable = [(name, rgb) for (_, name, rgb) in scored[:2]]
    name, rgb = rng.choice(viable)
    return _jitter_palette_rgb(rgb, rng, amp=12), name


def _jitter_palette_rgb(rgb: tuple[int, int, int], rng: random.Random, amp: int = 18) -> np.ndarray:
    """Apply bounded per-channel RGB jitter to a palette swatch and return float32 `[0, 1]`."""
    c = np.array(
        [np.clip(rgb[i] + rng.randint(-amp, amp), 6, 250) for i in range(3)],
        dtype=np.float32,
    )
    return c * (1.0 / 255.0)


def _sample_random_palette(rng: random.Random, style_filter: str | None = None) -> dict[str, Any]:
    """Sample a curated or procedurally varied NBA Cup / 2025 arena court palette."""
    pool = NBA_2025_PALETTES if not style_filter else [p for p in NBA_2025_PALETTES if p["style"] == style_filter]
    if not pool:
        pool = NBA_2025_PALETTES

    # 20% chance of procedural vivid NBA Cup hue synthesis (covers unseen future 2025-26 cup colors!)
    if style_filter is None and rng.random() < 0.20:
        h_main = rng.uniform(0.0, 180.0)
        s_main = rng.uniform(135.0, 235.0)
        v_main = rng.uniform(95.0, 205.0)
        h_run = (h_main + rng.uniform(45.0, 135.0)) % 180.0
        s_run = rng.uniform(20.0, 220.0)
        v_run = rng.uniform(38.0, 215.0)
        h_paint = (h_main + rng.choice([0.0, rng.uniform(30.0, 150.0)])) % 180.0
        s_paint = rng.uniform(15.0, 225.0)
        v_paint = rng.uniform(28.0, 165.0)

        def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
            px = np.uint8([[[int(round(h)) % 180, int(round(np.clip(s, 0, 255))), int(round(np.clip(v, 0, 255)))]]])
            out = cv2.cvtColor(px, cv2.COLOR_HSV2RGB)[0, 0]
            return int(out[0]), int(out[1]), int(out[2])

        main_rgb = _hsv_to_rgb(h_main, s_main, v_main)
        in3_rgb = _hsv_to_rgb(h_main, min(255.0, s_main * 1.05), max(30.0, v_main * 0.86))
        run_rgb = _hsv_to_rgb(h_run, s_run, v_run) if rng.random() < 0.78 else None
        paint_rgb = _hsv_to_rgb(h_paint, s_paint, v_paint)
        apron_rgb = _hsv_to_rgb(h_paint, min(255.0, s_paint * 0.9), max(22.0, v_paint * 0.72))
        return {
            "name": "procedural_cup",
            "style": "nba_cup_full",
            "main": main_rgb,
            "inside3": in3_rgb,
            "runway": run_rgb,
            "paint": paint_rgb,
            "apron": apron_rgb,
            "circle": main_rgb,
        }
    return rng.choice(pool)


def _compute_player_fg_alpha(
    rgb: np.ndarray,
    court_mask_u8: np.ndarray,
    player_boxes: list[tuple[float, float, float, float]] | np.ndarray | None,
) -> np.ndarray:
    """Compute a soft `[0, 1]` player/foreground preservation mask so players are not painted over.

    Uses both provided `player_boxes` (from `tracks.bvbin`, when available) and fast Lab color
    deviation from the court floor median so player limbs/jerseys stay sharp without boxy halos.
    """
    h, w = rgb.shape[:2]
    fg = np.zeros((h, w), dtype=np.float32)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    court_bool = court_mask_u8 > 127
    if not np.any(court_bool):
        return fg

    # Estimate dominant floor Lab color from subsampled court pixels (median is robust to players/lines)
    ys_c, xs_c = np.where(court_bool)
    step = max(1, len(ys_c) // 2500)
    sample_lab = lab[ys_c[::step], xs_c[::step]]
    floor_med = np.median(sample_lab, axis=0)  # (3,)
    # Compute Lab distance from dominant floor color
    diff = lab - floor_med.reshape(1, 1, 3)
    # Weight chroma a,b slightly more than L so shadows on the floor don't count as players
    lab_dist = np.sqrt(0.35 * diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)

    if player_boxes is not None and len(player_boxes) > 0:
        for box in player_boxes:
            bx, by, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if bw < 4.0 or bh < 6.0:
                continue
            x0 = max(0, int(math.floor(bx - 0.08 * bw)))
            y0 = max(0, int(math.floor(by - 0.06 * bh)))
            x1 = min(w, int(math.ceil(bx + 1.08 * bw)))
            y1 = min(h, int(math.ceil(by + 1.04 * bh)))
            if x1 <= x0 or y1 <= y0:
                continue

            sub_dist = lab_dist[y0:y1, x0:x1]
            sh, sw = sub_dist.shape
            # Local floor distance inside bbox + elliptical torso/head/leg silhouette prior
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            nx = (xx - 0.5 * sw) / max(1.0, 0.42 * sw)
            ny = (yy - 0.48 * sh) / max(1.0, 0.48 * sh)
            ell = np.clip(1.25 - (nx * nx + ny * ny), 0.0, 1.0)
            color_fg = np.clip((sub_dist - 16.0) / 22.0, 0.0, 1.0)
            # Strong foreground wherever pixel differs from floor OR sits in core torso silhouette
            local_fg = np.maximum(color_fg * np.clip(1.6 - 0.7 * (nx * nx + ny * ny), 0.25, 1.0), ell * 0.85)
            # Dark jersey / skin / shoe protection inside bbox
            sub_l = lab[y0:y1, x0:x1, 0]
            dark_fg = np.clip((95.0 - sub_l) / 40.0, 0.0, 1.0) * np.clip(1.4 - 0.6 * (nx * nx + ny * ny), 0.2, 1.0)
            local_fg = np.maximum(local_fg, dark_fg)
            fg[y0:y1, x0:x1] = np.maximum(fg[y0:y1, x0:x1], local_fg)
    else:
        # Fallback when player boxes are absent (e.g., legacy court_kp_ds):
        # Protect strongly non-floor compact vertical silhouettes (dark jerseys, very bright whites, skin)
        # while avoiding masking paint/center-logo areas completely.
        non_floor = (lab_dist > 34.0) & court_bool
        fg_raw = non_floor.astype(np.float32)
        # Keep only moderate/compact foreground blobs (open horizontally to drop huge paint blocks)
        fg = cv2.GaussianBlur(fg_raw, (5, 5), 0) * 0.65

    if np.any(fg > 0.01):
        fg = cv2.GaussianBlur(fg, (3, 3), 0)
    return np.clip(fg, 0.0, 1.0)


def _compute_white_line_preservation_alpha(
    rgb: np.ndarray,
    line_band_u8: np.ndarray,
) -> np.ndarray:
    """Extract crisp painted court lines (white, dark, AND colored e.g. GSW red) inside the `nba.json` line band.

    Uses morphological top-hat + black-hat (`5x5` ridge extraction) so thin 1-3 px painted lines
    of ANY color (white, crimson/red, gold, blue, teal, charcoal) pop cleanly with zero bleeding
    along paint-to-wood step edges, keeping ground-truth keypoint locations 100% exact.
    """
    h, w = rgb.shape[:2]
    if not np.any(line_band_u8):
        return np.zeros((h, w), dtype=np.float32)

    # 5x5 morphological top-hat & black-hat across RGB:
    # Step edges (paint <-> wood, court <-> apron) give ~0 response; thin 1-3px lines of ANY color give strong peaks!
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tophat = cv2.morphologyEx(rgb, cv2.MORPH_TOPHAT, kern)
    blackhat = cv2.morphologyEx(rgb, cv2.MORPH_BLACKHAT, kern)
    ridge_max = np.maximum(tophat, blackhat).max(axis=-1).astype(np.float32)

    # Bright white-line boost (low saturation + bright top-hat on luminance)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    tophat_luma = tophat.mean(axis=-1).astype(np.float32)

    white_score = (
        np.clip((tophat_luma - 10.0) / 24.0, 0.0, 1.0) * np.clip((125.0 - sat) / 65.0, 0.35, 1.0)
        + 0.30 * np.clip((val - 205.0) / 40.0, 0.0, 1.0) * np.clip((65.0 - sat) / 45.0, 0.0, 1.0)
    )
    # Colored & dark thin court-line ridge score (GSW red lines on maple, charcoal/blue/gold lines, etc.)
    colored_ridge_score = np.clip((ridge_max - 22.0) / 36.0, 0.0, 1.0)

    band_f = line_band_u8.astype(np.float32) * (1.0 / 255.0)
    line_alpha = np.clip(np.maximum(white_score, colored_ridge_score), 0.0, 1.0) * band_f
    return line_alpha.astype(np.float32)


def _add_specular_glare_half(
    rgb_half: np.ndarray,
    court_mask_f: np.ndarray,
    fg_alpha: np.ndarray,
    rng: random.Random,
) -> np.ndarray:
    """Add realistic overhead arena LED specular glare at quarter-res upsampled cleanly (16x faster)."""
    hh, hw = rgb_half.shape[:2]
    qh, qw = max(16, hh // 2), max(16, hw // 2)
    cm_q = cv2.resize(court_mask_f, (qw, qh), interpolation=cv2.INTER_AREA)
    ys, xs = np.where(cm_q > 0.5)
    if len(ys) < 16:
        return rgb_half

    glare_q = np.zeros((qh, qw), dtype=np.float32)
    yy, xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
    for _ in range(rng.randint(1, 2)):
        pick = rng.randrange(len(ys))
        cx, cy = float(xs[pick]), float(ys[pick])
        sx = rng.uniform(0.08 * qw, 0.24 * qw)
        sy = rng.uniform(0.03 * qh, 0.11 * qh)
        amp = rng.uniform(0.08, 0.26)
        ang = math.radians(rng.uniform(-18.0, 18.0))
        ca, sa = math.cos(ang), math.sin(ang)
        dx = xx - cx
        dy = yy - cy
        rx = ca * dx + sa * dy
        ry = -sa * dx + ca * dy
        glare_q = np.maximum(glare_q, amp * np.exp(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2)))

    glare = cv2.resize(glare_q, (hw, hh), interpolation=cv2.INTER_LINEAR)
    glare_mask = glare * court_mask_f * (1.0 - 0.85 * fg_alpha)
    tint = np.array(
        [rng.uniform(0.95, 1.05), rng.uniform(0.96, 1.03), rng.uniform(0.92, 1.06)],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    return np.clip(rgb_half + glare_mask[:, :, None] * tint, 0.0, 1.0)


def compute_letterbox_params(fw: int, fh: int, dst_w: int, dst_h: int) -> tuple[float, int, int, int, int]:
    """Compute exact `CourtCalibrator.cpp::prep` letterbox parameters `(scale, nw, nh, left, top)`.

    Inputs:
      fw, fh: Source video frame width and height in pixels.
      dst_w, dst_h: Destination letterbox canvas width and height in pixels (e.g. 896x512).
    Returns:
      `(r, nw, nh, left, top)` where active content occupies `[top:top+nh, left:left+nw]`.
    """
    r = min(float(dst_w) / float(fw), float(dst_h) / float(fh))
    nw = max(1, int(round(fw * r)))
    nh = max(1, int(round(fh * r)))
    left = int(round((dst_w - nw) / 2.0 - 0.1))
    top = int(round((dst_h - nh) / 2.0 - 0.1))
    return r, nw, nh, left, top


def _detect_letterbox_active_mask(rgb: np.ndarray, pad_val: int = 114) -> np.ndarray:
    """Fallback pixel-based detector returning float32 mask (1 inside active video area, 0 on solid gray-114 bars)."""
    h, w = rgb.shape[:2]
    # Check 32 sampled columns/rows first (fast fallback when orig_wh is unavailable)
    xs_chk = np.linspace(0, w - 1, min(w, 32), dtype=np.int32)
    ys_chk = np.linspace(0, h - 1, min(h, 32), dtype=np.int32)
    sub_r = rgb[:, xs_chk, :].astype(np.int16)
    row_pad = np.all(np.abs(sub_r - pad_val) <= 2, axis=(1, 2))
    sub_c = rgb[ys_chk, :, :].astype(np.int16)
    col_pad = np.all(np.abs(sub_c - pad_val) <= 2, axis=(0, 2))
    active = np.ones((h, w), dtype=np.float32)
    if np.any(row_pad):
        active[row_pad, :] = 0.0
    if np.any(col_pad):
        active[:, col_pad] = 0.0
    return active


def build_letterbox_active_mask(
    dst_w: int,
    dst_h: int,
    orig_wh: tuple[int, int] | list[int] | None = None,
    rgb: np.ndarray | None = None,
    pad_val: int = 114,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Return `(active_mask_f32, lb_rect)` where `active_mask_f32` is 1 inside active video and 0 on letterbox bars.

    When `orig_wh = (orig_w, orig_h)` is known, derives `(left, top, nw, nh)` analytically via
    `compute_letterbox_params()` so Q=85 JPEG DCT ringing near thin pad borders never defeats
    letterbox preservation. Falls back to pixel detection only when `orig_wh` is absent.
    """
    if orig_wh is not None and len(orig_wh) >= 2:
        ow, oh = int(orig_wh[0]), int(orig_wh[1])
        if ow > 0 and oh > 0:
            _, nw, nh, left, top = compute_letterbox_params(ow, oh, dst_w, dst_h)
            x0 = max(0, min(dst_w, left))
            x1 = max(x0, min(dst_w, left + nw))
            y0 = max(0, min(dst_h, top))
            y1 = max(y0, min(dst_h, top + nh))
            active = np.zeros((dst_h, dst_w), dtype=np.float32)
            active[y0:y1, x0:x1] = 1.0
            return active, (left, top, nw, nh)
    if rgb is not None:
        return _detect_letterbox_active_mask(rgb, pad_val=pad_val), None
    return np.ones((dst_h, dst_w), dtype=np.float32), None


def refill_letterbox_bars(
    rgb: np.ndarray,
    orig_wh: tuple[int, int] | list[int] | None = None,
    pad_val: int = 114,
) -> np.ndarray:
    """Explicitly re-fill analytical letterbox pad bars with `pad_val` (114) after augmentation/jitter."""
    if orig_wh is None or len(orig_wh) < 2:
        return rgb
    h, w = rgb.shape[:2]
    active, lb_rect = build_letterbox_active_mask(w, h, orig_wh=orig_wh, pad_val=pad_val)
    if lb_rect is None or not np.any(active < 0.5):
        return rgb
    out = rgb.copy()
    out[active < 0.5] = int(pad_val)
    return out


class NBAFloorRepainter:
    """Fast NBA Cup & 2025 multi-arena synthetic floor repainter built strictly from `nba.json`.

    Uses half-resolution geometric region masks + single-pass LUT photometric compositing +
    optional compact per-image RAM cache (`cache_key`) for ~3-15 ms/image throughput!
    """

    def __init__(
        self,
        nba_json_path: Path | str = DEFAULT_NBA_JSON,
        apron_x_m: float = 2.6,
        apron_y_m: float = 1.8,
        max_cache_items: int = 0,
    ):
        self.spec = load_nba_court_spec(nba_json_path)
        self.geom = build_nba_court_polygons(self.spec, apron_x_m=apron_x_m, apron_y_m=apron_y_m)
        self.verts_33 = self.geom["court_verts_33"]
        self.max_cache_items = int(max_cache_items)
        self._cache: dict[str, dict[str, Any]] = {}
        self._cache_lock = threading.Lock()

    def build_region_masks(
        self,
        H: np.ndarray,
        img_w: int,
        img_h: int,
        line_thickness_px: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Warp exact NBA court region masks from court meters into image pixels `(img_h, img_w)`."""
        w_sign = _homography_w_sign(H, self.spec)
        outer_u8 = _rasterize_polygon_mask(self.geom["outer_court"], H, w_sign, img_w, img_h)
        apron_full_u8 = _rasterize_polygon_mask(self.geom["apron_outer"], H, w_sign, img_w, img_h)
        apron_u8 = cv2.bitwise_and(apron_full_u8, cv2.bitwise_not(outer_u8))

        paint_l = _rasterize_polygon_mask(self.geom["paint_left"], H, w_sign, img_w, img_h)
        paint_r = _rasterize_polygon_mask(self.geom["paint_right"], H, w_sign, img_w, img_h)
        paint_u8 = cv2.bitwise_or(paint_l, paint_r)

        in3_l = _rasterize_polygon_mask(self.geom["inside_3pt_left"], H, w_sign, img_w, img_h)
        in3_r = _rasterize_polygon_mask(self.geom["inside_3pt_right"], H, w_sign, img_w, img_h)
        inside_3pt_u8 = cv2.bitwise_and(cv2.bitwise_or(in3_l, in3_r), outer_u8)

        runway_u8 = cv2.bitwise_and(
            _rasterize_polygon_mask(self.geom["center_runway"], H, w_sign, img_w, img_h),
            outer_u8,
        )

        cc_u8 = cv2.bitwise_and(
            _rasterize_polygon_mask(self.geom["center_circle"], H, w_sign, img_w, img_h),
            outer_u8,
        )
        ft_l = _rasterize_polygon_mask(self.geom["ft_circle_left"], H, w_sign, img_w, img_h)
        ft_r = _rasterize_polygon_mask(self.geom["ft_circle_right"], H, w_sign, img_w, img_h)
        circles_u8 = cv2.bitwise_and(cv2.bitwise_or(cc_u8, cv2.bitwise_or(ft_l, ft_r)), outer_u8)

        if line_thickness_px is None:
            line_thickness_px = max(2, int(round(img_w / 180.0)))
        lines_u8 = _rasterize_court_lines_mask(
            self.geom["court_lines"], H, w_sign, img_w, img_h, thickness_px=line_thickness_px
        )

        return {
            "outer_court": outer_u8,
            "apron": apron_u8,
            "paint": paint_u8,
            "inside_3pt": inside_3pt_u8,
            "center_runway": runway_u8,
            "circles": circles_u8,
            "court_lines": lines_u8,
        }

    def _build_halfres_entry(
        self,
        rgb: np.ndarray,
        H: np.ndarray,
        player_boxes: list[tuple[float, float, float, float]] | np.ndarray | None,
        preserve_letterbox: bool,
        orig_wh: tuple[int, int] | list[int] | None = None,
    ) -> dict[str, Any]:
        """Compute compact half-resolution region masks, foreground/line protection, and floor shading."""
        h, w = rgb.shape[:2]
        scale = 0.5 if w >= 640 else 1.0
        hw = max(32, int(round(w * scale)))
        hh = max(32, int(round(h * scale)))

        if scale < 1.0:
            rgb_s = cv2.resize(rgb, (hw, hh), interpolation=cv2.INTER_AREA)
            S = np.array([[float(hw) / w, 0.0, 0.0], [0.0, float(hh) / h, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_s = S @ H
            sx, sy = float(hw) / w, float(hh) / h
            pboxes_s = (
                [(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in player_boxes]
                if player_boxes is not None and len(player_boxes) > 0
                else None
            )
        else:
            rgb_s = rgb
            H_s = H
            pboxes_s = player_boxes

        masks = self.build_region_masks(H_s, hw, hh)
        outer_u8 = masks["outer_court"]
        court_cov = float(np.mean(outer_u8 > 127))
        if court_cov < 0.04:
            return {"valid": False, "court_coverage": court_cov}

        # Encode disjoint prioritized layer masks into compact uint8 bits (allows toggling runway/circle per palette!)
        # reg_base: 0=bg, 1=apron, 2=main, 3=inside3, 4=paint
        reg_base = np.zeros((hh, hw), dtype=np.uint8)
        reg_base[masks["apron"] > 127] = 1
        reg_base[outer_u8 > 127] = 2
        reg_base[masks["inside_3pt"] > 127] = 3
        reg_base[masks["paint"] > 127] = 4

        runway_b = (masks["center_runway"] > 127) & (masks["paint"] <= 127)
        circle_b = masks["circles"] > 127
        outer_soft = cv2.GaussianBlur(outer_u8.astype(np.float32) * (1.0 / 255.0), (3, 3), 0)
        apron_union = cv2.bitwise_or(outer_u8, masks["apron"])
        any_soft = cv2.GaussianBlur(apron_union.astype(np.float32) * (1.0 / 255.0), (3, 3), 0)

        fg_alpha = _compute_player_fg_alpha(rgb_s, outer_u8, pboxes_s)
        line_alpha = _compute_white_line_preservation_alpha(rgb_s, masks["court_lines"])
        lb_rect: tuple[int, int, int, int] | None = None
        if preserve_letterbox:
            act_full, lb_rect = build_letterbox_active_mask(w, h, orig_wh=orig_wh, rgb=rgb)
            active_s = (
                cv2.resize(act_full, (hw, hh), interpolation=cv2.INTER_AREA)
                if (hw != w or hh != h)
                else act_full
            )
            active_s = (active_s >= 0.5).astype(np.float32)
            has_letterbox = bool(np.any(act_full < 0.5))
        else:
            active_s = np.ones((hh, hw), dtype=np.float32)
            has_letterbox = False

        luma = (
            0.299 * rgb_s[:, :, 0].astype(np.float32)
            + 0.587 * rgb_s[:, :, 1].astype(np.float32)
            + 0.114 * rgb_s[:, :, 2].astype(np.float32)
        ) * (1.0 / 255.0)
        court_luma_vals = luma[outer_u8 > 127]
        med_luma = max(0.20, min(0.92, float(np.median(court_luma_vals)) if len(court_luma_vals) > 0 else 0.60))
        luma_blur = cv2.GaussianBlur(luma, (7, 7), 0)
        rel_shade = np.clip(luma_blur / med_luma, 0.42, 1.55)
        grain_hp = np.clip(luma - luma_blur, -0.14, 0.14)

        return {
            "valid": True,
            "court_coverage": court_cov,
            "hw": hw,
            "hh": hh,
            "reg_base": reg_base,
            "runway_b": runway_b,
            "circle_b": circle_b,
            "outer_soft_u8": np.round(outer_soft * 255.0).astype(np.uint8),
            "any_soft_u8": np.round(any_soft * 255.0).astype(np.uint8),
            "fg_u8": np.round(fg_alpha * 255.0).astype(np.uint8),
            "line_u8": np.round(line_alpha * 255.0).astype(np.uint8),
            "active_u8": np.round(active_s * 255.0).astype(np.uint8),
            "has_letterbox": has_letterbox,
            "lb_rect": lb_rect,
            "orig_wh": tuple(int(v) for v in orig_wh[:2]) if (orig_wh is not None and len(orig_wh) >= 2) else None,
            "shade_u8": np.round(np.clip((rel_shade - 0.40) / 1.20, 0.0, 1.0) * 255.0).astype(np.uint8),
            "grain_i8": np.round(grain_hp * 400.0).astype(np.int8),
        }

    def repaint(
        self,
        rgb: np.ndarray,
        H: np.ndarray | None = None,
        kps_xy: np.ndarray | None = None,
        vis: np.ndarray | None = None,
        player_boxes: list[tuple[float, float, float, float]] | np.ndarray | None = None,
        palette: dict[str, Any] | None = None,
        style: str | None = None,
        rng: random.Random | None = None,
        add_glare: bool | None = None,
        preserve_letterbox: bool = True,
        cache_key: str | None = None,
        line_recolor_p: float = 0.25,
        line_color: tuple[int, int, int] | str | None = None,
        orig_wh: tuple[int, int] | list[int] | None = None,
        pad_val: int = 114,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Photometrically repaint an NBA broadcast frame into an NBA Cup / 2025 arena palette.

        Fast single-pass half-resolution LUT compositing with optional RAM mask caching (`cache_key`).
        When `preserve_letterbox=True` and `orig_wh` is supplied, derives `(left, top, nw, nh)`
        analytically via `compute_letterbox_params()` and explicitly re-fills pad bars with `pad_val`
        (114) so Q=85 JPEG DCT ringing never bleeds repainting into letterbox bars.
        """
        r = rng if rng is not None else random
        h, w = rgb.shape[:2]

        entry = None
        if cache_key is not None and self.max_cache_items > 0:
            with self._cache_lock:
                entry = self._cache.get(cache_key)
        if entry is None:
            if H is None:
                if kps_xy is not None and vis is not None:
                    H = estimate_homography_from_kps(kps_xy, vis, self.verts_33)
            if H is None:
                return rgb, {"applied": False, "reason": "no_homography"}
            H = np.asarray(H, dtype=np.float64).reshape(3, 3)
            if not np.all(np.isfinite(H)):
                return rgb, {"applied": False, "reason": "nonfinite_H"}

            entry = self._build_halfres_entry(rgb, H, player_boxes, preserve_letterbox, orig_wh=orig_wh)
            if cache_key is not None and self.max_cache_items > 0:
                with self._cache_lock:
                    if len(self._cache) < self.max_cache_items:
                        self._cache[cache_key] = entry

        if not entry.get("valid", False):
            return rgb, {"applied": False, "reason": "tiny_court", "court_coverage": entry.get("court_coverage", 0.0)}

        pal = palette if palette is not None else _sample_random_palette(r, style_filter=style)
        pal_style = str(pal.get("style", "nba_cup_full"))
        hh, hw = int(entry["hh"]), int(entry["hw"])

        # Compose region label map (0=bg, 1=apron, 2=main, 3=inside3, 4=paint, 5=runway, 6=circle)
        reg = entry["reg_base"].copy()
        use_runway = pal.get("runway") is not None
        use_circle = (pal.get("circle") is not None) and (r.random() < 0.65)
        if use_runway:
            reg[entry["runway_b"]] = 5
        if use_circle:
            reg[entry["circle_b"]] = 6

        base_opacity = r.uniform(0.76, 0.94) if pal_style.startswith("nba_cup") else r.uniform(0.62, 0.88)
        main_col = _jitter_palette_rgb(pal["main"], r, amp=18) if pal.get("main") is not None else np.array([0.8, 0.7, 0.55], dtype=np.float32)
        apron_col = _jitter_palette_rgb(pal["apron"], r, amp=16) if pal.get("apron") is not None else main_col
        in3_col = _jitter_palette_rgb(pal["inside3"], r, amp=16) if pal.get("inside3") is not None else main_col
        paint_col = _jitter_palette_rgb(pal["paint"], r, amp=15) if pal.get("paint") is not None else main_col
        run_col = _jitter_palette_rgb(pal["runway"], r, amp=16) if use_runway else main_col
        circ_col = _jitter_palette_rgb(pal["circle"], r, amp=15) if use_circle else main_col

        pal_lut = np.stack(
            [np.zeros(3, dtype=np.float32), apron_col, main_col, in3_col, paint_col, run_col, circ_col],
            axis=0,
        )  # (7, 3)
        op_lut = np.array(
            [
                0.0,
                r.uniform(0.55, 0.85) if pal.get("apron") is not None else 0.0,
                base_opacity if pal.get("main") is not None else 0.0,
                min(0.95, base_opacity + 0.04) if pal.get("inside3") is not None else base_opacity,
                r.uniform(0.82, 0.96) if pal.get("paint") is not None else base_opacity,
                r.uniform(0.80, 0.96) if use_runway else 0.0,
                r.uniform(0.55, 0.85) if use_circle else 0.0,
            ],
            dtype=np.float32,
        )

        # Single-pass photometric recoloring at half-res (448x256)
        rel_shade = entry["shade_u8"].astype(np.float32) * (1.20 / 255.0) + 0.40
        grain_hp = entry["grain_i8"].astype(np.float32) * (1.0 / 400.0)
        luma_gain = r.uniform(0.84, 1.18)
        lum_scale = (0.34 + 0.66 * rel_shade) * luma_gain

        colored_s = np.clip(pal_lut[reg] * lum_scale[:, :, None] + (0.45 * grain_hp)[:, :, None], 0.0, 1.0)
        fg_s = entry["fg_u8"].astype(np.float32) * (1.0 / 255.0)
        line_s = entry["line_u8"].astype(np.float32) * (1.0 / 255.0)
        active_s = entry["active_u8"].astype(np.float32) * (1.0 / 255.0)
        any_soft = entry["any_soft_u8"].astype(np.float32) * (1.0 / 255.0)

        protect_s = np.maximum(fg_s, line_s)
        alpha_s = op_lut[reg] * any_soft * active_s * (1.0 - protect_s)

        # Optional non-white / colored court-line augmentation (25% default: crimson/red, gold, blue, teal, charcoal)
        # Preserves crisp white lines 75% of the time and NEVER paints over player foregrounds (`fg_s`).
        do_line_recolor = (line_color is not None) or (line_recolor_p > 0.0 and r.random() < line_recolor_p)
        line_color_name = "white_preserved"
        if do_line_recolor and np.any(line_s > 0.08):
            line_col_01, line_color_name = _sample_contrasting_line_color(main_col, in3_col, r, explicit=line_color)
            line_opacity = r.uniform(0.80, 0.96) if line_color is None else 0.94
            line_shade = np.clip((0.52 + 0.48 * rel_shade) * min(1.12, max(0.88, luma_gain)), 0.45, 1.25)
            line_rgb_s = np.clip(line_col_01.reshape(1, 1, 3) * line_shade[:, :, None], 0.0, 1.0)
            line_w = np.clip(line_s * 1.25, 0.0, 1.0) * (1.0 - fg_s) * active_s * line_opacity
            total_alpha = np.clip(alpha_s + line_w, 0.0, 1.0)
            w_line_rel = line_w / np.maximum(total_alpha, 1e-5)
            colored_s = colored_s * (1.0 - w_line_rel[:, :, None]) + line_rgb_s * w_line_rel[:, :, None]
            alpha_s = total_alpha

        do_glare = (r.random() < 0.45) if add_glare is None else bool(add_glare)
        if do_glare:
            outer_soft = entry["outer_soft_u8"].astype(np.float32) * (1.0 / 255.0)
            colored_s = _add_specular_glare_half(colored_s, outer_soft * active_s, fg_s, r)

        # Upsample compact half-res color & alpha maps cleanly to full-res and blend ONCE onto original RGB!
        if hw != w or hh != h:
            col_full = cv2.resize(np.round(colored_s * 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            alp_full = cv2.resize(alpha_s, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            col_full = colored_s * 255.0
            alp_full = alpha_s

        act_full: np.ndarray | None = None
        if preserve_letterbox:
            eff_orig_wh = orig_wh if orig_wh is not None else entry.get("orig_wh")
            if eff_orig_wh is not None or entry.get("has_letterbox", True):
                act_full, _ = build_letterbox_active_mask(w, h, orig_wh=eff_orig_wh, rgb=rgb, pad_val=pad_val)
                alp_full = alp_full * act_full

        out_f = rgb.astype(np.float32)
        col_full -= out_f
        col_full *= alp_full[:, :, None]
        out_f += col_full
        np.clip(out_f, 0.0, 255.0, out=out_f)
        out_u8 = np.rint(out_f).astype(np.uint8)
        if preserve_letterbox and act_full is not None and np.any(act_full < 0.5):
            # Explicitly restore exact pad_val (114) on letterbox bars so Q=85 JPEG DCT ringing never bleeds!
            out_u8[act_full < 0.5] = int(pad_val)
        return out_u8, {
            "applied": True,
            "palette_name": str(pal.get("name", "custom")),
            "style": pal_style,
            "court_coverage": round(float(entry["court_coverage"]), 4),
            "line_recolored": bool(do_line_recolor and line_color_name != "white_preserved"),
            "line_color_name": line_color_name,
        }

    def __call__(
        self,
        rgb: np.ndarray,
        H: np.ndarray | None = None,
        kps_xy: np.ndarray | None = None,
        vis: np.ndarray | None = None,
        player_boxes: list[tuple[float, float, float, float]] | np.ndarray | None = None,
        prob: float = 0.60,
        rng: random.Random | None = None,
        cache_key: str | None = None,
        line_recolor_p: float = 0.25,
        line_color: tuple[int, int, int] | str | None = None,
        orig_wh: tuple[int, int] | list[int] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Online augmentation hook for `CourtKeypointDataset`."""
        r = rng if rng is not None else random
        if r.random() >= prob:
            return rgb, {"applied": False, "reason": "skipped_prob"}
        return self.repaint(
            rgb,
            H=H,
            kps_xy=kps_xy,
            vis=vis,
            player_boxes=player_boxes,
            rng=r,
            cache_key=cache_key,
            line_recolor_p=line_recolor_p,
            line_color=line_color,
            orig_wh=orig_wh,
        )


def make_preview_grid(
    clip_name: str,
    out_path: Path,
    frame_idx: int | None = None,
    seed: int = 42,
) -> Path:
    """Offline preview mode: load a real calibrated frame and save a 2x3 NBA Cup repaint sanity grid."""
    import sys

    colab_dir = str(Path(__file__).resolve().parent)
    if colab_dir not in sys.path:
        sys.path.insert(0, colab_dir)
    from export_colab_datasets import (  # noqa: E402
        CACHE_ROOT,
        ClipFrameReader,
        load_calib_bvbin,
        load_tracks_bvbin_boxes,
    )

    cache_dir = CACHE_ROOT / clip_name
    reader = ClipFrameReader(cache_dir)
    try:
        trusted_h, _, _ = load_calib_bvbin(cache_dir / "calib.bvbin")
        pboxes = load_tracks_bvbin_boxes(cache_dir / "tracks.bvbin")
        if frame_idx is None:
            # Pick a representative well-calibrated frame with visible players
            cands = [
                fi for fi, (_, rms) in sorted(trusted_h.items())
                if rms < 3.0 and len(pboxes.get(fi, ())) >= 6 and reader.is_keyframe(fi)
            ]
            if not cands:
                cands = sorted(trusted_h.keys())
            frame_idx = cands[len(cands) // 3]
        H, rms = trusted_h[frame_idx]
        rgb = reader.read_rgb(frame_idx)
        boxes = [(bx, by, bw, bh) for (bx, by, bw, bh, _, _) in pboxes.get(frame_idx, ())]
    finally:
        reader.close()

    repainter = NBAFloorRepainter()
    rng = random.Random(seed)
    chosen_styles = [
        ("ORIGINAL", None),
        ("cup_crimson_charcoal", NBA_2025_PALETTES[0]),
        ("cup_royal_blue_gold", NBA_2025_PALETTES[1]),
        ("cup_emerald_cream", NBA_2025_PALETTES[2]),
        ("cup_purple_gold", NBA_2025_PALETTES[3]),
        ("dark_intuit_charcoal", NBA_2025_PALETTES[13]),
    ]

    tiles: list[np.ndarray] = []
    tw, th = 640, 360
    for label, pal in chosen_styles:
        if pal is None:
            im = rgb.copy()
        else:
            im, _ = repainter.repaint(
                rgb, H=H, player_boxes=boxes, palette=pal, rng=rng, add_glare=True, preserve_letterbox=False
            )
        tile = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (310, 30), (16, 16, 20), -1)
        cv2.putText(
            tile,
            f"{label} (f={frame_idx}, rms={rms:.2f}px)",
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    row0 = np.hstack(tiles[0:3])
    row1 = np.hstack(tiles[3:6])
    grid = np.vstack([row0, row1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Failed to encode preview grid to {out_path}")
    out_path.write_bytes(enc.tobytes())
    return out_path


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NBA Cup & 2025 synthetic floor repaint preview (pure nba.json geometry).")
    ap.add_argument("--clip", default="2025-01-27-was-vs-dal", help="Cached ClipBundle name under bin/data/cache/")
    ap.add_argument("--frame", type=int, default=None, help="Optional frame index (auto-selected if omitted)")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG path for 2x3 visual sanity grid")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    out = make_preview_grid(args.clip, args.out, frame_idx=args.frame, seed=args.seed)
    print(f"[nba_floor_repaint] Saved preview grid -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
