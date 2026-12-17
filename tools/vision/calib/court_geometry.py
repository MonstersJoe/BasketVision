"""Court geometry constants, coordinate projections, and C++ parity homography checks."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[3]
CUDA12_DIR = PROJECT / "obj" / "minimap_vision" / "cuda12"
if CUDA12_DIR.is_dir() and str(CUDA12_DIR) not in sys.path:
    sys.path.insert(0, str(CUDA12_DIR))

STRIDE_HM = 4
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

DEFAULT_COURT_L = 28.65
DEFAULT_COURT_W = 15.24


def load_court_dims(manifest: dict[str, Any]) -> tuple[float, float]:
    """Load court length and width (meters) from the clip manifest's courtSpec JSON (NBA fallback)."""
    spec_rel = str(manifest.get("courtSpec", "courts/nba.json"))
    for cand in (PROJECT / "bin" / "data" / spec_rel, PROJECT / spec_rel, Path(spec_rel)):
        if cand.is_file():
            try:
                d = json.loads(cand.read_text(encoding="utf-8"))
                return float(d.get("length", DEFAULT_COURT_L)), float(d.get("width", DEFAULT_COURT_W))
            except (OSError, ValueError, TypeError):
                pass
    return DEFAULT_COURT_L, DEFAULT_COURT_W


def visible_image_grid(fw: int, fh: int) -> np.ndarray:
    """Nine well-distributed screen points (pixels, shape (9, 2), float32) spanning the visible broadcast floor."""
    xs = (0.10 * fw, 0.50 * fw, 0.90 * fw)
    ys = (0.28 * fh, 0.55 * fh, 0.82 * fh)
    return np.array([[x, y] for y in ys for x in xs], dtype=np.float32)


def interior_sanity_grid(fw: int, fh: int) -> np.ndarray:
    """Four interior screen points (pixels, shape (4, 2), float32) for orientation and convexity validation."""
    return np.array([
        [0.25 * fw, 0.38 * fh],
        [0.75 * fw, 0.38 * fh],
        [0.75 * fw, 0.68 * fh],
        [0.25 * fw, 0.68 * fh],
    ], dtype=np.float32)


def emit_progress(progress_path: Path | None, pct: float, detail: str, clip_id: str) -> None:
    """Atomically write stage progress JSON for the UI progress bar (no-op if progress_path is None)."""
    if progress_path is None:
        return
    try:
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps({
            "stage": "CALIB",
            "percent": round(float(pct), 2),
            "detail": detail,
            "clipId": clip_id,
            "done": False,
            "ok": True,
            "error": "",
        }, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, progress_path)
    except OSError:
        pass


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write compact UTF-8 JSON to disk via temp file + os.replace."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def nba_court_vertices(court_l: float = DEFAULT_COURT_L, court_w: float = DEFAULT_COURT_W) -> np.ndarray:
    """Return the 33 canonical NBA court keypoint coordinates in court meters (shape (33, 2), float32)."""
    L, WD = float(court_l), float(court_w)
    paint_w, ft_line, base_off, base_key, basket = 4.88, 5.79, 0.91, 4.24, 1.60
    tp_corner_x, tp_center_x = 8.35, 8.84
    PL, PR, c = (WD - paint_w) * 0.5, WD - (WD - paint_w) * 0.5, WD * 0.5
    left = [
        (0.0, 0.0), (0.0, base_off), (0.0, PL), (0.0, PR), (0.0, WD - base_off), (0.0, WD),
        (base_key, base_off), (basket, c), (base_key, WD - base_off),
        (ft_line, PL), (ft_line, c), (ft_line, PR),
        (tp_center_x, c), (tp_corner_x, 0.0), (tp_corner_x, WD),
    ]
    mid = [(L * 0.5, 0.0), (L * 0.5, c), (L * 0.5, WD)]
    right = [(L - x, WD - y) for (x, y) in left]
    return np.asarray(left + mid + right, dtype=np.float32)


COURT_VERTS = nba_court_vertices()


def project_pts(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Project 2D points (N, 2) through 3x3 homography H; returns NaN array if any homogeneous w is singular."""
    hom = np.concatenate([pts.astype(np.float64), np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    p = hom @ H.T
    w = p[:, 2:3]
    if np.any(~np.isfinite(w)) or np.any(np.abs(w) < 1e-9):
        return np.full((len(pts), 2), np.nan, dtype=np.float64)
    return p[:, :2] / w


def implied_focal_px(H: np.ndarray, fw: int, fh: int) -> float | None:
    """Estimate implied pinhole focal length (pixels) from orthogonal floor homography columns."""
    center = np.array([fw * 0.5, fh * 0.5], dtype=np.float64)
    axes = H[:2, :2] - center[:, None] * H[2, :2]
    z = H[2, :2]
    div = float(z[0] ** 2 - z[1] ** 2)
    if abs(div) < 1e-10:
        return None
    f2 = float((np.sum(axes[:, 1] ** 2) - np.sum(axes[:, 0] ** 2)) / div)
    if not np.isfinite(f2) or f2 <= 0.0:
        return None
    f = math.sqrt(f2)
    if 0.35 * fw <= f <= 5.5 * fw:
        return f
    return None


def cpp_check_calib_h(
    H: np.ndarray,
    fw: int,
    fh: int,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
    max_scale_mult: float = 7.5,
) -> bool:
    """Exact parity check with C++ CourtReferences.cpp::checkCalibH & setCourtToImage (with 7.5x safety margin).

    Args:
        H: 3x3 court-to-image homography mapping court meters (x in [0, court_l], y in [0, court_w]) to pixels.
        fw, fh: Video frame width and height in pixels.
        court_l, court_w: Court dimensions in meters.
        max_scale_mult: Upper bound multiplier on projected court bbox width/height vs frame (C++ allows 8.0).
    """
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    h = H.astype(np.float64).reshape(9)
    c00 = h[4] * h[8] - h[5] * h[7]
    c01 = -(h[3] * h[8] - h[5] * h[6])
    c02 = h[3] * h[7] - h[4] * h[6]
    det = h[0] * c00 + h[1] * c01 + h[2] * c02
    if not np.isfinite(det) or abs(det) < 1e-12:
        return False

    cx = (0.0, float(court_l), float(court_l), 0.0)
    cy = (0.0, 0.0, float(court_w), float(court_w))
    ws: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    for k in range(4):
        w = h[6] * cx[k] + h[7] * cy[k] + h[8]
        if not np.isfinite(w) or abs(w) < 1e-12:
            return False
        px = np.float32((h[0] * cx[k] + h[1] * cy[k] + h[2]) / w)
        py = np.float32((h[3] * cx[k] + h[4] * cy[k] + h[5]) / w)
        if not np.isfinite(px) or not np.isfinite(py):
            return False
        ws.append(float(w))
        xs.append(float(px))
        ys.append(float(py))

    # All 4 court corners must lie on the same side of the camera principal plane (no projective wrap-around)
    if min(ws) * max(ws) <= 0.0:
        return False

    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    ox0, oy0 = max(0.0, x0), max(0.0, y0)
    ox1, oy1 = min(float(fw), x1), min(float(fh), y1)
    if ox1 <= ox0 or oy1 <= oy0:
        return False
    overlap = (ox1 - ox0) * (oy1 - oy0)
    if overlap < 0.0505 * float(fw) * float(fh):
        return False
    w_span = x1 - x0
    h_span = y1 - y0
    if w_span < 0.15 * fw or h_span < 0.10 * fh:
        return False
    if w_span > max_scale_mult * fw or h_span > max_scale_mult * fh:
        return False
    return True


_SANITY_GRIDS_CACHE: dict[tuple[int, int], tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]] = {}


def _get_cached_sanity_grids(fw: int, fh: int) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    key = (fw, fh)
    hit = _SANITY_GRIDS_CACHE.get(key)
    if hit is not None:
        return hit
    q4 = (
        (0.25 * fw, 0.38 * fh),
        (0.75 * fw, 0.38 * fh),
        (0.75 * fw, 0.68 * fh),
        (0.25 * fw, 0.68 * fh),
    )
    xs = (0.10 * fw, 0.50 * fw, 0.90 * fw)
    ys = (0.28 * fh, 0.55 * fh, 0.82 * fh)
    g9 = tuple((x, y) for y in ys for x in xs)
    val = (q4, g9)
    _SANITY_GRIDS_CACHE[key] = val
    return val


def sanity_check_h(
    H: np.ndarray,
    fw: int,
    fh: int,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> bool:
    """Validate court-to-image homography H (meters -> pixels) for both C++ parity and floor geometry."""
    if H is None or H.shape != (3, 3):
        return False
    h00 = float(H[0, 0]); h01 = float(H[0, 1]); h02 = float(H[0, 2])
    h10 = float(H[1, 0]); h11 = float(H[1, 1]); h12 = float(H[1, 2])
    h20 = float(H[2, 0]); h21 = float(H[2, 1]); h22 = float(H[2, 2])
    if not (
        math.isfinite(h00) and math.isfinite(h01) and math.isfinite(h02)
        and math.isfinite(h10) and math.isfinite(h11) and math.isfinite(h12)
        and math.isfinite(h20) and math.isfinite(h21) and math.isfinite(h22)
    ):
        return False

    c00 = h11 * h22 - h12 * h21
    c01 = -(h10 * h22 - h12 * h20)
    c02 = h10 * h21 - h11 * h20
    det = h00 * c00 + h01 * c01 + h02 * c02
    if not math.isfinite(det) or abs(det) < 1e-12:
        return False

    cl = float(court_l)
    cw = float(court_w)
    w0 = h22
    w1 = h20 * cl + h22
    w2 = h20 * cl + h21 * cw + h22
    w3 = h21 * cw + h22
    if (
        abs(w0) < 1e-12 or abs(w1) < 1e-12 or abs(w2) < 1e-12 or abs(w3) < 1e-12
        or min(w0, w1, w2, w3) * max(w0, w1, w2, w3) <= 0.0
    ):
        return False

    px0 = float(np.float32(h02 / w0))
    py0 = float(np.float32(h12 / w0))
    px1 = float(np.float32((h00 * cl + h02) / w1))
    py1 = float(np.float32((h10 * cl + h12) / w1))
    px2 = float(np.float32((h00 * cl + h01 * cw + h02) / w2))
    py2 = float(np.float32((h10 * cl + h11 * cw + h12) / w2))
    px3 = float(np.float32((h01 * cw + h02) / w3))
    py3 = float(np.float32((h11 * cw + h12) / w3))
    if not (
        math.isfinite(px0) and math.isfinite(py0)
        and math.isfinite(px1) and math.isfinite(py1)
        and math.isfinite(px2) and math.isfinite(py2)
        and math.isfinite(px3) and math.isfinite(py3)
    ):
        return False

    x0 = min(px0, px1, px2, px3)
    x1 = max(px0, px1, px2, px3)
    y0 = min(py0, py1, py2, py3)
    y1 = max(py0, py1, py2, py3)
    fw_f = float(fw)
    fh_f = float(fh)
    ox0 = 0.0 if x0 < 0.0 else x0
    oy0 = 0.0 if y0 < 0.0 else y0
    ox1 = fw_f if x1 > fw_f else x1
    oy1 = fh_f if y1 > fh_f else y1
    if ox1 <= ox0 or oy1 <= oy0:
        return False
    if (ox1 - ox0) * (oy1 - oy0) < 0.0505 * fw_f * fh_f:
        return False
    w_span = x1 - x0
    h_span = y1 - y0
    if w_span < 0.15 * fw_f or h_span < 0.10 * fh_f or w_span > 7.5 * fw_f or h_span > 7.5 * fh_f:
        return False

    inv_det = 1.0 / det
    i00 = c00 * inv_det
    i01 = (h02 * h21 - h01 * h22) * inv_det
    i02 = (h01 * h12 - h02 * h11) * inv_det
    i10 = c01 * inv_det
    i11 = (h00 * h22 - h02 * h20) * inv_det
    i12 = (h02 * h10 - h00 * h12) * inv_det
    i20 = c02 * inv_det
    i21 = (h01 * h20 - h00 * h21) * inv_det
    i22 = (h00 * h11 - h01 * h10) * inv_det
    if not (
        math.isfinite(i00) and math.isfinite(i01) and math.isfinite(i02)
        and math.isfinite(i10) and math.isfinite(i11) and math.isfinite(i12)
        and math.isfinite(i20) and math.isfinite(i21) and math.isfinite(i22)
    ):
        return False

    q4, g9 = _get_cached_sanity_grids(fw, fh)
    qx: list[float] = [0.0, 0.0, 0.0, 0.0]
    qy: list[float] = [0.0, 0.0, 0.0, 0.0]
    for k in range(4):
        sx, sy = q4[k]
        w = i20 * sx + i21 * sy + i22
        if not math.isfinite(w) or abs(w) < 1e-9:
            return False
        iw = 1.0 / w
        ux = (i00 * sx + i01 * sy + i02) * iw
        uy = (i10 * sx + i11 * sy + i12) * iw
        if not (math.isfinite(ux) and math.isfinite(uy)):
            return False
        qx[k] = ux
        qy[k] = uy

    dx_top = qx[1] - qx[0]
    dx_bot = qx[2] - qx[3]
    dy_l = qy[3] - qy[0]
    dy_r = qy[2] - qy[1]
    if dx_top < 1.2 or dx_bot < 1.2 or dy_l < 1.0 or dy_r < 1.0:
        return False
    if dx_top > 38.0 or dx_bot > 38.0 or dy_l > 26.0 or dy_r > 26.0:
        return False
    cx_mid = 0.25 * (qx[0] + qx[1] + qx[2] + qx[3])
    cy_mid = 0.25 * (qy[0] + qy[1] + qy[2] + qy[3])
    if not (-6.5 <= cx_mid <= cl + 6.5 and -5.5 <= cy_mid <= cw + 5.5):
        return False

    area = 0.5 * abs(
        (qx[0] * qy[1] - qx[1] * qy[0])
        + (qx[1] * qy[2] - qx[2] * qy[1])
        + (qx[2] * qy[3] - qx[3] * qy[2])
        + (qx[3] * qy[0] - qx[0] * qy[3])
    )
    if area < 5.0 or area > 600.0:
        return False
    z0 = (qx[1] - qx[0]) * (qy[2] - qy[1]) - (qy[1] - qy[0]) * (qx[2] - qx[1])
    z1 = (qx[2] - qx[1]) * (qy[3] - qy[2]) - (qy[2] - qy[1]) * (qx[3] - qx[2])
    z2 = (qx[3] - qx[2]) * (qy[0] - qy[3]) - (qy[3] - qy[2]) * (qx[0] - qx[3])
    z3 = (qx[0] - qx[3]) * (qy[1] - qy[0]) - (qy[0] - qy[3]) * (qx[1] - qx[0])
    if not ((z0 > 0.0 and z1 > 0.0 and z2 > 0.0 and z3 > 0.0) or (z0 < 0.0 and z1 < 0.0 and z2 < 0.0 and z3 < 0.0)):
        return False

    w_min = 1e300
    w_max = -1e300
    c9x0 = c9y0 = c9x2 = c9y2 = c9x6 = c9y6 = c9x8 = c9y8 = 0.0
    for k in range(9):
        sx, sy = g9[k]
        w = i20 * sx + i21 * sy + i22
        if not math.isfinite(w) or abs(w) < 1e-9:
            return False
        if w < w_min:
            w_min = w
        if w > w_max:
            w_max = w
        iw = 1.0 / w
        ux = (i00 * sx + i01 * sy + i02) * iw
        uy = (i10 * sx + i11 * sy + i12) * iw
        if not (math.isfinite(ux) and math.isfinite(uy)):
            return False
        if k == 0:
            c9x0, c9y0 = ux, uy
        elif k == 2:
            c9x2, c9y2 = ux, uy
        elif k == 6:
            c9x6, c9y6 = ux, uy
        elif k == 8:
            c9x8, c9y8 = ux, uy

    if w_min * w_max <= 0.0:
        return False
    if (c9x2 - c9x0) < 1.5 or (c9x8 - c9x6) < 1.5:
        return False
    if (c9y6 - c9y0) < 1.5 or (c9y8 - c9y2) < 1.5:
        return False
    return True
