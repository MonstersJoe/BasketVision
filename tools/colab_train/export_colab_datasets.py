"""Export Google-Drive-ready Colab T4 training datasets from local BasketVision ClipBundles.

Builds three zero-manual-label datasets cleanly split by game/shot (zero frame/game leakage):
  1. `ball_temporal_ds/`: 3-frame RGB triplets (f-step, f, f+step) at 512x288 for WASB-3F temporal
     basketball heatmap training:
       - Verified non-estimated high-confidence ball observations from `replay/wasdal_seg.json` +
         `ball_source_pixels.json` and v2 ClipBundle `entities.bvbin` (filtered by pan-invariant
         world-stationary FP guard so static stands/rim locks never poison positives).
       - Hard-negative triplets: cutaway frames (`neg_cutaway`), no-ball broadcast frames
         (`neg_noball`), and static rim/crowd false-positive locations (`neg_hard_fp`) plus per-frame
         `hard_neg_xy` distractor coordinates (rejected raw candidates + non-ball visible 3D rims).
       - Deduplicated 512x288 JPEG frames to keep Google Drive ZIP uploads compact (~100-200 MB).
  2. `court_kp_ds/`: 896x512 letterboxed RGB frames (exact `CourtCalibrator.cpp` / `fullgame_calib_v2.py`
     letterbox geometry, gray 114 padding) with verified 33-keypoint coordinates + visibility in exact
     canonical `COURT_VERTS` order, projected from trusted `calib.bvbin` / `wasdal_midcourt.json`
     homographies, PLUS explicit cutaway negative frames (`is_broadcast=0`, all 33 vis=0).
  3. `jersey_reader_ds/`: 96x96 RGB multi-view torso tracklets for calibrated Jersey Reader v4:
       - Real E-BARD multi-view NBA broadcast torso crops from `obj/minimap_vision/ebard_pose_partial.zip`
         (strictly excluding game `0022400657` / `wasdal_seg` for zero evaluation leakage).
       - High-confidence broadcast positive torso crops from cached ClipBundles (`crop_shards`,
         strictly excluding `wasdal_seg`), quality-ranked to reject wood-floor & occluded frames.
       - Abundant real broadcast hard negatives (`label=""`): unlabeled/blurry/side-view tracks,
         occluded/small crops, off-court/referee/bench crops, and pure hardwood floor patches so
         the legibility & blank calibration head learns genuine broadcast failure modes.

Usage:
  python tools/colab_train/export_colab_datasets.py --task all --dry-run
  python tools/colab_train/export_colab_datasets.py --task jersey --dry-run
  python tools/colab_train/export_colab_datasets.py --clips wasdal_seg --task both --dry-run
  python tools/colab_train/export_colab_datasets.py --task all --out-dir obj/colab_datasets --zip
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import shutil
import struct
import subprocess
import sys
import time
import zipfile

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
CACHE_ROOT = PROJECT / "bin" / "data" / "cache"
CLIP_WORK_ROOT = PROJECT / "obj" / "clip_work"
DEFAULT_EBARD_ZIP = PROJECT / "obj" / "minimap_vision" / "ebard_pose_partial.zip"
DEFAULT_CLIPS = ("2025-01-27-was-vs-dal", "nba_20241212_q02_wide01")

# Target resolutions matching Colab T4 / local RTX 5060 training & ONNX inference contracts
BALL_W, BALL_H = 512, 288
KP_W, KP_H = 896, 512
HM_W, HM_H = 224, 128
HM_STRIDE = 4
PAD_VALUE = 114

# Jersey Reader v4 contract constants (identical to tools/jersey_v3_model.py)
JERSEY_SIZE = 96
JERSEY_LABELS = ["", "00", *map(str, range(100))]
JERSEY_LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(JERSEY_LABELS)}
EXCLUDED_EBARD_GAMES = {"0022400657"}
# CRITICAL ZERO-LEAK GUARD: wasdal_seg is the sacred evaluation clip and MUST be excluded from ALL 3 datasets!
EXCLUDED_CLIPS = {"wasdal_seg"}
EXCLUDED_JERSEY_CLIPS = EXCLUDED_CLIPS
# P0-2: wasdal_seg (3,623 frames) is extracted from 2025-01-27-was-vs-dal frames [134840..138462].
# Mask the padded window [134500..138800] across ALL dataset builders so zero benchmark frames leak.
WASDAL_SEG_PARENT_CLIP = "2025-01-27-was-vs-dal"
WASDAL_SEG_EXCLUDED_WINDOW = (134500, 138800)

# P0-3: Unseen held-out test arenas loaded dynamically from manifest.json (split == "test")
DEFAULT_FORBIDDEN_TEST_ARENAS: frozenset[str] = frozenset({"DET", "PHX", "MEM", "SAC"})


def load_forbidden_test_arenas(manifest_path: Path | None = None) -> frozenset[str]:
    """Load held-out unseen `test` arena IDs from `Dataset/nba_2025_multi/manifest.json` with fallback."""
    candidates: list[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    candidates.extend([
        PROJECT / "Dataset" / "nba_2025_multi" / "manifest.json",
        Path("Dataset/nba_2025_multi/manifest.json"),
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                doc = json.loads(cand.read_text(encoding="utf-8"))
                arenas: set[str] = set()
                for c in doc.get("clips", []):
                    if str(c.get("split", "")).strip().lower() == "test":
                        a = str(c.get("arena_id", "")).strip().upper()
                        if a:
                            arenas.add(a)
                for a in doc.get("splits", {}).get("test_arenas", []):
                    s = str(a).strip().upper()
                    if s:
                        arenas.add(s)
                if arenas:
                    return frozenset(arenas)
            except Exception:
                pass
    return DEFAULT_FORBIDDEN_TEST_ARENAS


FORBIDDEN_TEST_ARENAS: frozenset[str] = load_forbidden_test_arenas()

# Known workspace clips -> home NBA arena code (3-letter / venue tag)
KNOWN_CLIP_ARENAS: dict[str, str] = {
    "2025-01-27-was-vs-dal": "DAL",
    "2025-01-27-was-vs-dal_18m": "DAL",
    "nba_20241212_q02_wide01": "BOS",
    "2025-12-16-sas-vs-nyk-cup": "LV_CUP",
    "2026-12-04-phi-vs-atl-cup": "ATL",
}
NBA_TEAM_CODES: frozenset[str] = frozenset({
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
})


def is_excluded_clip(clip_name: str) -> bool:
    """Return True if `clip_name` is a protected evaluation clip excluded from training exports."""
    low = str(clip_name).strip().lower()
    return (low in EXCLUDED_CLIPS) or ("wasdal_seg" in low)


def is_forbidden_test_arena(arena_id: str) -> bool:
    """Return True if `arena_id` belongs to held-out unseen test arenas (`FORBIDDEN_TEST_ARENAS`)."""
    return str(arena_id).strip().upper() in FORBIDDEN_TEST_ARENAS


def is_excluded_frame(clip_name: str, frame_idx: int) -> bool:
    """Return True if `(clip_name, frame_idx)` falls in an excluded clip or `WASDAL_SEG_EXCLUDED_WINDOW`."""
    if is_excluded_clip(clip_name):
        return True
    low = str(clip_name).strip().lower()
    if low == WASDAL_SEG_PARENT_CLIP.lower():
        w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW
        if w0 <= int(frame_idx) <= w1:
            return True
    return False


def _exclude_window_from_intervals(intervals: list[tuple[int, int]], w0: int, w1: int) -> list[tuple[int, int]]:
    """Trim/split inclusive `[s, e]` intervals so zero frames inside `[w0, w1]` remain."""
    out: list[tuple[int, int]] = []
    for s, e in intervals:
        if e < w0 or s > w1:
            out.append((s, e))
        else:
            if s < w0:
                out.append((s, w0 - 1))
            if e > w1:
                out.append((w1 + 1, e))
    return out


def infer_arena_id(
    clip_name: str,
    manifest: dict | None = None,
    arena_map: dict[str, str] | None = None,
) -> str:
    """Infer a canonical arena identifier (e.g. 'DAL', 'BOS', 'SAC') for arena-disjoint splitting."""
    if arena_map and clip_name in arena_map:
        return str(arena_map[clip_name]).strip().upper()
    manifest = manifest or {}
    for k in ("arena_id", "arenaId", "homeTeam", "home_team"):
        v = str(manifest.get(k, "")).strip().upper()
        if v and v not in ("HOME", "AWAY", "UNK", "UNKNOWN"):
            return v
    if clip_name in KNOWN_CLIP_ARENAS:
        return KNOWN_CLIP_ARENAS[clip_name]
    # Check clip filename patterns like `2024-12-03-hou-at-sac` or `2025-01-27-was-vs-dal`
    m = re.search(r"[-_]([a-zA-Z]{3})[-_](?:at|vs)[-_]([a-zA-Z]{3})\b", clip_name)
    if m is not None:
        home_cand = m.group(2).upper()
        if home_cand in NBA_TEAM_CODES:
            return home_cand
    # NBA convention in match.json: teamB is typically the home arena if valid 3-letter team code
    tb = str(manifest.get("teamB", "")).strip().upper()
    if tb in NBA_TEAM_CODES:
        return tb
    ta = str(manifest.get("teamA", "")).strip().upper()
    if ta in NBA_TEAM_CODES:
        return ta
    return str(clip_name).strip()

# Default NBA court geometry in meters (matches tools/fullgame_calib_v2.py & CourtCalibrator.cpp)
DEFAULT_COURT_L = 28.65
DEFAULT_COURT_W = 15.24
RIM_Z_M = 3.05

# Exact involution permutation of the 33 canonical COURT_VERTS under horizontal image flip
# (court x -> L - x, court y -> y). Verified against nba_court_vertices().
HFLIP_PERM_33 = [
    23, 22, 21, 20, 19, 18, 26, 25, 24, 29, 28, 27, 30, 32, 31,
    15, 16, 17,
    5, 4, 3, 2, 1, 0, 8, 7, 6, 11, 10, 9, 12, 14, 13,
]


def load_court_spec(spec_rel: str = "courts/nba.json") -> dict[str, float]:
    """Load court dimensions (meters) from a courtSpec JSON, falling back to NBA constants.

    Returns:
        Dict with keys length, width, paintWidth, paintDepth, cornerThreeDist, rimToBaseline,
        baseKey, tpCornerX, tpCenterX (all in meters).
    """
    spec = {
        "length": DEFAULT_COURT_L,
        "width": DEFAULT_COURT_W,
        "paintWidth": 4.88,
        "paintDepth": 5.79,
        "cornerThreeDist": 0.91,
        "rimToBaseline": 1.60,
        "baseKey": 4.24,
        "tpCornerX": 8.35,
        "tpCenterX": 8.84,
    }
    for cand in (PROJECT / "bin" / "data" / spec_rel, PROJECT / spec_rel, Path(spec_rel)):
        if cand.is_file():
            try:
                d = json.loads(cand.read_text(encoding="utf-8"))
                for k in (
                    "length", "width", "paintWidth", "paintDepth",
                    "cornerThreeDist", "rimToBaseline", "baseKey",
                    "tpCornerX", "tpCenterX",
                ):
                    if k in d and d[k] is not None:
                        spec[k] = float(d[k])
                if "tp_corner_x" in d:
                    spec["tpCornerX"] = float(d["tp_corner_x"])
                if "tp_center_x" in d:
                    spec["tpCenterX"] = float(d["tp_center_x"])
                break
            except (OSError, ValueError, TypeError):
                pass
    return spec


def build_court_vertices_33(spec: dict[str, float]) -> np.ndarray:
    """Return the 33 canonical court keypoints in court meters (shape (33, 2), float32).

    Order matches `tools/fullgame_calib_v2.py::nba_court_vertices` and
    `src/vision/CourtCalibrator.cpp::buildGeo` verbatim:
      0..14  left half (15 vertices)
      15..17 midcourt line (3 vertices)
      18..32 right half (15 vertices, 180-deg symmetric: (L - x, WD - y))
    """
    L = float(spec["length"])
    WD = float(spec["width"])
    paint_w = float(spec["paintWidth"])
    ft_line = float(spec["paintDepth"])
    base_off = float(spec["cornerThreeDist"])
    basket = float(spec["rimToBaseline"])
    base_key = float(spec.get("baseKey", 4.24))
    tp_corner_x = float(spec.get("tpCornerX", 8.35))
    tp_center_x = float(spec.get("tpCenterX", 8.84))
    PL = (WD - paint_w) * 0.5
    PR = WD - PL
    c = WD * 0.5
    left = [
        (0.0, 0.0), (0.0, base_off), (0.0, PL), (0.0, PR), (0.0, WD - base_off), (0.0, WD),
        (base_key, base_off), (basket, c), (base_key, WD - base_off),
        (ft_line, PL), (ft_line, c), (ft_line, PR),
        (tp_center_x, c), (tp_corner_x, 0.0), (tp_corner_x, WD),
    ]
    mid = [(L * 0.5, 0.0), (L * 0.5, c), (L * 0.5, WD)]
    right = [(L - x, WD - y) for (x, y) in left]
    verts = np.asarray(left + mid + right, dtype=np.float32)
    # Sanity-verify HFLIP_PERM_33 matches x -> L - x, y -> y
    expected = np.column_stack([L - verts[:, 0], verts[:, 1]])
    assert np.allclose(verts[HFLIP_PERM_33], expected, atol=1e-4), "HFLIP_PERM_33 mismatch"
    return verts


def compute_letterbox_params(fw: int, fh: int, dst_w: int = KP_W, dst_h: int = KP_H) -> tuple[float, int, int, int, int]:
    """Compute exact `CourtCalibrator.cpp::prep` / `fullgame_calib_v2.py::prep_kp` letterbox params.

    Args:
        fw, fh: Source video frame width and height in pixels.
        dst_w, dst_h: Destination canvas width and height in pixels (default 896x512).
    Returns:
        (scale r, nw, nh, left, top) where u_dst = u_src * r + left, v_dst = v_src * r + top.
    """
    r = min(float(dst_w) / float(fw), float(dst_h) / float(fh))
    nw = max(1, int(round(fw * r)))
    nh = max(1, int(round(fh * r)))
    left = int(round((dst_w - nw) / 2.0 - 0.1))
    top = int(round((dst_h - nh) / 2.0 - 0.1))
    return r, nw, nh, left, top


def letterbox_rgb(rgb: np.ndarray, dst_w: int = KP_W, dst_h: int = KP_H) -> tuple[np.ndarray, float, int, int, int, int]:
    """Letterbox an RGB uint8 frame to (dst_h, dst_w, 3) with centered gray-114 padding."""
    fh, fw = rgb.shape[:2]
    r, nw, nh, left, top = compute_letterbox_params(fw, fh, dst_w, dst_h)
    res = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((dst_h, dst_w, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = res
    return canvas, r, nw, nh, left, top


def cpp_check_calib_h(
    H: np.ndarray,
    fw: int,
    fh: int,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
    max_scale_mult: float = 7.5,
) -> bool:
    """Exact parity check with C++ CourtReferences::checkCalibH & fullgame_calib_v2.cpp_check_calib_h."""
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
    ws, xs, ys = [], [], []
    for k in range(4):
        w = h[6] * cx[k] + h[7] * cy[k] + h[8]
        if not np.isfinite(w) or abs(w) < 1e-12:
            return False
        px = float(np.float32((h[0] * cx[k] + h[1] * cy[k] + h[2]) / w))
        py = float(np.float32((h[3] * cx[k] + h[4] * cy[k] + h[5]) / w))
        if not np.isfinite(px) or not np.isfinite(py):
            return False
        ws.append(float(w))
        xs.append(px)
        ys.append(py)
    if min(ws) * max(ws) <= 0.0:
        return False
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    ox0, oy0 = max(0.0, x0), max(0.0, y0)
    ox1, oy1 = min(float(fw), x1), min(float(fh), y1)
    if ox1 <= ox0 or oy1 <= oy0:
        return False
    if (ox1 - ox0) * (oy1 - oy0) < 0.0505 * float(fw) * float(fh):
        return False
    w_span, h_span = x1 - x0, y1 - y0
    if w_span < 0.15 * fw or h_span < 0.10 * fh:
        return False
    if w_span > max_scale_mult * fw or h_span > max_scale_mult * fh:
        return False
    return True


def project_court_verts_to_letterbox(
    H: np.ndarray,
    verts: np.ndarray,
    fw: int,
    fh: int,
    dst_w: int = KP_W,
    dst_h: int = KP_H,
    margin_px: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 33 court keypoints (meters) through H (court->image) into 896x512 letterbox pixels.

    Returns:
        kps_xy: (33, 2) float32 coordinates in [0, dst_w) x [0, dst_h) (zeroed when invisible)
        vis:    (33,) uint8 mask (1 if strictly in front of camera and inside active video box)
    """
    r, nw, nh, left, top = compute_letterbox_params(fw, fh, dst_w, dst_h)
    hom = np.concatenate([verts.astype(np.float64), np.ones((len(verts), 1), dtype=np.float64)], axis=1)
    p = hom @ H.astype(np.float64).T
    w = p[:, 2]
    # Reference sign at court center so behind-camera points are never falsely kept
    c_mid = np.mean(verts, axis=0)
    w_ref = float(H[2, 0] * c_mid[0] + H[2, 1] * c_mid[1] + H[2, 2])
    sign = 1.0 if w_ref >= 0.0 else -1.0
    valid_w = np.isfinite(w) & ((w * sign) > 1e-6)
    safe_w = np.where(valid_w, w, 1.0)
    ix = p[:, 0] / safe_w
    iy = p[:, 1] / safe_w

    u = ix * r + left
    v = iy * r + top
    u_lo, u_hi = left + margin_px, left + nw - margin_px
    v_lo, v_hi = top + margin_px, top + nh - margin_px
    inside = (
        valid_w
        & np.isfinite(u)
        & np.isfinite(v)
        & (u >= u_lo)
        & (u <= u_hi)
        & (v >= v_lo)
        & (v <= v_hi)
    )
    kps_xy = np.zeros((len(verts), 2), dtype=np.float32)
    kps_xy[inside, 0] = u[inside].astype(np.float32)
    kps_xy[inside, 1] = v[inside].astype(np.float32)
    return kps_xy, inside.astype(np.uint8)


def project_3d_rims_px(H: np.ndarray, fw: int, fh: int, spec: dict[str, float]) -> list[tuple[float, float]]:
    """Project the two 3D NBA/FIBA rims (z = 3.05 m) into source video pixels (ix, iy).

    Uses focal decomposition from court-to-image homography H; returns only rims strictly inside
    the visible frame with positive depth.
    """
    center = np.array([fw * 0.5, fh * 0.5], dtype=np.float64)
    axes = H[:2, :2] - center[:, None] * H[2, :2]
    z = H[2, :2]
    div = float(z[0] ** 2 - z[1] ** 2)
    f_px = 1.35 * fw
    if abs(div) >= 1e-10:
        f2 = float((np.sum(axes[:, 1] ** 2) - np.sum(axes[:, 0] ** 2)) / div)
        if np.isfinite(f2) and f2 > 0.0:
            f_cand = math.sqrt(f2)
            if 0.55 * fw <= f_cand <= 3.5 * fw:
                f_px = f_cand
    K = np.array([[f_px, 0.0, center[0]], [0.0, f_px, center[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        plane = np.linalg.solve(K, H.astype(np.float64))
    except np.linalg.LinAlgError:
        return []
    scale = 0.5 * (float(np.linalg.norm(plane[:, 0])) + float(np.linalg.norm(plane[:, 1])))
    vert = np.cross(plane[:, 0], plane[:, 1])
    vnorm = float(np.linalg.norm(vert))
    if vnorm < 1e-12 or scale < 1e-12:
        return []
    vert = vert * (float(np.sign(-vert @ plane[:, 2])) / vnorm)
    up = K @ (scale * vert)

    L, WD, basket = float(spec["length"]), float(spec["width"]), float(spec["rimToBaseline"])
    # Ensure +Z moves upward in image coordinates (smaller iy)
    p0 = H @ np.array([L * 0.5, WD * 0.5, 1.0], dtype=np.float64)
    p1 = p0 + up
    if abs(p0[2]) > 1e-9 and abs(p1[2]) > 1e-9 and (p1[1] / p1[2]) > (p0[1] / p0[2]):
        up = -up

    out: list[tuple[float, float]] = []
    for rx in (basket, L - basket):
        proj = H @ np.array([rx, WD * 0.5, 1.0], dtype=np.float64) + RIM_Z_M * up
        if abs(proj[2]) < 1e-9 or not np.all(np.isfinite(proj)):
            continue
        ix, iy = float(proj[0] / proj[2]), float(proj[1] / proj[2])
        if 8.0 <= ix <= fw - 8.0 and 8.0 <= iy <= fh - 8.0:
            out.append((ix, iy))
    return out


class ClipFrameReader:
    """Unified RGB frame reader for v1 (`frames.bin`), v2 (`frames.mjpg` + `frames.idx`),
    and FrameCache v3 (`frames.mp4` + optional `frames.vidx`, `h264_mp4`).

    FrameCache v3 decoding uses `cv2.VideoCapture(..., CAP_FFMPEG)` with sequential cursor
    tracking (zero seek overhead for sorted frame reads) plus an automatic FFmpeg subprocess
    fallback via `tools/repack_cache_h264.py::resolve_ffmpeg_exe()`.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing meta.json in {self.cache_dir}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.version = int(self.meta.get("version", 1))
        default_mode = "h264_mp4" if self.version >= 3 else ("jpeg_pack" if self.version == 2 else "raw_rgb")
        self.mode = str(self.meta.get("mode", default_mode))
        self.w = int(self.meta["w"])
        self.h = int(self.meta["h"])
        self.fps = float(self.meta.get("fps", 30.0))
        self.frame_count = int(self.meta["frames"])

        self._mm: np.memmap | None = None
        self._mjpg_fp = None
        self._idx_offsets: np.ndarray | None = None
        self._idx_sizes: np.ndarray | None = None
        self._idx_flags: np.ndarray | None = None

        # FrameCache v3 (`h264_mp4`) state
        self._mp4_path: Path | None = None
        self._vidx: np.ndarray | None = None
        self._video_frames: int = int(self.meta.get("videoFrames", self.frame_count))
        self._cap: cv2.VideoCapture | None = None
        self._next_vframe: int = 0
        self._last_vframe: int = -1
        self._last_rgb: np.ndarray | None = None
        self._ffmpeg_exe: Path | None = None

        if self.mode == "h264_mp4" or (self.cache_dir / "frames.mp4").is_file():
            self.mode = "h264_mp4"
            mp4_path = self.cache_dir / "frames.mp4"
            if not mp4_path.is_file():
                raise FileNotFoundError(f"Missing frames.mp4 in {self.cache_dir}")
            self._mp4_path = mp4_path
            vidx_path = self.cache_dir / "frames.vidx"
            if vidx_path.is_file():
                raw_vidx = vidx_path.read_bytes()
                n_vidx = len(raw_vidx) // 4
                self.frame_count = min(self.frame_count, n_vidx)
                self._vidx = np.frombuffer(raw_vidx[: self.frame_count * 4], dtype="<i4").copy()
                if self.frame_count > 0:
                    self._video_frames = max(self._video_frames, int(self._vidx[-1]) + 1)
            cap = cv2.VideoCapture(str(mp4_path), cv2.CAP_FFMPEG)
            if cap.isOpened():
                self._cap = cap
                self._next_vframe = 0
            else:
                cap.release()
                self._cap = None
                # Ensure ffmpeg fallback is available if OpenCV failed to open MP4
                self._ensure_ffmpeg()
        elif self.mode == "jpeg_pack" or (self.cache_dir / "frames.mjpg").is_file():
            self.mode = "jpeg_pack"
            idx_path = self.cache_dir / "frames.idx"
            mjpg_path = self.cache_dir / "frames.mjpg"
            if not idx_path.is_file() or not mjpg_path.is_file():
                raise FileNotFoundError(f"Incomplete jpeg_pack in {self.cache_dir}")
            raw_idx = idx_path.read_bytes()
            n_idx = len(raw_idx) // 16
            self.frame_count = min(self.frame_count, n_idx)
            arr = np.frombuffer(raw_idx[: self.frame_count * 16], dtype=np.dtype([
                ("off", "<u8"), ("sz", "<u4"), ("flag", "<u4")
            ]))
            self._idx_offsets = arr["off"]
            self._idx_sizes = arr["sz"]
            self._idx_flags = arr["flag"]
            self._mjpg_fp = open(mjpg_path, "rb")
        else:
            fbin = self.cache_dir / "frames.bin"
            if not fbin.is_file():
                raise FileNotFoundError(f"Missing frames.bin in {self.cache_dir}")
            self._mm = np.memmap(
                fbin, dtype=np.uint8, mode="r",
                shape=(self.frame_count, self.h, self.w, 3),
            )

    def __enter__(self) -> "ClipFrameReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_ffmpeg(self) -> Path:
        if self._ffmpeg_exe is not None:
            return self._ffmpeg_exe
        tools_dir = str(PROJECT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from repack_cache_h264 import resolve_ffmpeg_exe  # noqa: E402

        self._ffmpeg_exe = resolve_ffmpeg_exe()
        return self._ffmpeg_exe

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._mjpg_fp is not None:
            self._mjpg_fp.close()
            self._mjpg_fp = None
        self._mm = None
        self._last_rgb = None
        self._last_vframe = -1

    def is_keyframe(self, fi: int) -> bool:
        """Return True if logical frame `fi` stores its own unique image data."""
        if fi < 0 or fi >= self.frame_count:
            return False
        if self.mode == "h264_mp4":
            if self._vidx is None:
                return True
            return bool(fi == 0 or int(self._vidx[fi]) != int(self._vidx[fi - 1]))
        if self._idx_flags is None:
            return True
        return bool(self._idx_flags[fi] == 1)

    def frame_offset_id(self, fi: int) -> int:
        """Unique storage identity for frame `fi` (prevents duplicate-frame triplets in v2/v3 hybrid caches)."""
        if self.mode == "h264_mp4":
            if self._vidx is None:
                return int(fi)
            return int(self._vidx[fi])
        if self._idx_offsets is None:
            return int(fi)
        return int(self._idx_offsets[fi])

    def _read_v3_ffmpeg(self, vf: int) -> np.ndarray:
        """Exact single-frame RGB24 decode fallback via verified FFmpeg binary."""
        assert self._mp4_path is not None
        ff = self._ensure_ffmpeg()
        cmd = [
            str(ff),
            "-hide_banner",
            "-loglevel", "error",
            "-i", str(self._mp4_path),
            "-vf", f"select=eq(n\\,{int(vf)})",
            "-fps_mode", "passthrough",
            "-vframes", "1",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=60)
        expected_bytes = self.w * self.h * 3
        if res.returncode != 0 or len(res.stdout) != expected_bytes:
            err = (res.stderr or b"").decode("utf-8", errors="ignore").strip()
            raise RuntimeError(
                f"FFmpeg fallback failed for video frame {vf} in {self.cache_dir} "
                f"(got {len(res.stdout)}/{expected_bytes} bytes): {err}"
            )
        return np.frombuffer(res.stdout, dtype=np.uint8).reshape((self.h, self.w, 3)).copy()

    def _read_v3_rgb(self, vf: int) -> np.ndarray:
        """Decode video stream frame `vf` from `frames.mp4` as contiguous RGB uint8 `(H, W, 3)`."""
        if vf < 0 or (self._video_frames > 0 and vf >= self._video_frames):
            raise IndexError(f"Video frame {vf} out of range [0, {self._video_frames}) in {self.cache_dir}")
        if vf == self._last_vframe and self._last_rgb is not None:
            return self._last_rgb.copy()

        bgr = None
        if self._cap is not None:
            if vf == self._next_vframe:
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    bgr = frame
                    self._next_vframe = vf + 1
            elif self._next_vframe < vf <= self._next_vframe + 16:
                grab_ok = True
                while self._next_vframe < vf:
                    if not self._cap.grab():
                        grab_ok = False
                        break
                    self._next_vframe += 1
                if grab_ok:
                    ok, frame = self._cap.read()
                    if ok and frame is not None:
                        bgr = frame
                        self._next_vframe = vf + 1
            if bgr is None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(vf))
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    bgr = frame
                    self._next_vframe = vf + 1
                else:
                    self._next_vframe = -1

        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != self.w or rgb.shape[0] != self.h:
                rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        else:
            rgb = self._read_v3_ffmpeg(vf)

        self._last_vframe = vf
        self._last_rgb = rgb
        return rgb.copy()

    def resolve_triplet(self, fi: int, step: int, shot_lo: int, shot_hi: int, max_search: int = 5) -> tuple[int, int, int] | None:
        """Find 3 strictly distinct frame indices (f_prev, fi, f_next) inside [shot_lo, shot_hi].

        For v1 raw RGB and v3 full60 caches, returns (fi - step, fi, fi + step) when in bounds.
        For v2 jpeg_pack and v3 hybrid (`frames.vidx`) caches, ensures all 3 frames point to
        distinct stored frames so the temporal encoder always observes genuine motion.
        """
        if fi < shot_lo or fi > shot_hi or fi < 0 or fi >= self.frame_count:
            return None
        c_off = self.frame_offset_id(fi)

        f_prev = None
        for d in range(step, step + max_search + 1):
            cand = fi - d
            if cand < max(0, shot_lo):
                break
            if self.frame_offset_id(cand) != c_off:
                f_prev = cand
                break

        f_next = None
        for d in range(step, step + max_search + 1):
            cand = fi + d
            if cand > min(self.frame_count - 1, shot_hi):
                break
            if self.frame_offset_id(cand) != c_off:
                f_next = cand
                break

        if f_prev is None or f_next is None:
            return None
        if self.frame_offset_id(f_prev) == self.frame_offset_id(f_next):
            return None
        return (int(f_prev), int(fi), int(f_next))

    def read_rgb(self, fi: int) -> np.ndarray:
        """Read logical frame `fi` as contiguous uint8 RGB array of shape (H, W, 3)."""
        if fi < 0 or fi >= self.frame_count:
            raise IndexError(f"Frame {fi} out of range [0, {self.frame_count})")
        if self.mode == "h264_mp4":
            vf = int(self._vidx[fi]) if self._vidx is not None else int(fi)
            return self._read_v3_rgb(vf)
        if self._mm is not None:
            return np.array(self._mm[fi], dtype=np.uint8, copy=True)
        assert self._mjpg_fp is not None and self._idx_offsets is not None and self._idx_sizes is not None
        off = int(self._idx_offsets[fi])
        sz = int(self._idx_sizes[fi])
        self._mjpg_fp.seek(off)
        buf = np.frombuffer(self._mjpg_fp.read(sz), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode JPEG frame {fi} in {self.cache_dir}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_calib_bvbin(calib_path: Path) -> tuple[dict[int, tuple[np.ndarray, float]], np.ndarray, int]:
    """Load `calib.bvbin` (BVCAL001).

    Returns:
        trusted_h: {frame_idx: (H_3x3_float64, rms_px)}
        trusted_mask: bool array of shape (frame_count,)
        frame_count: int
    """
    raw = calib_path.read_bytes()
    magic, frame_count, entry_count, _, _ = struct.unpack_from("<8sIIII", raw, 0)
    if magic != b"BVCAL001":
        raise ValueError(f"Unexpected calib magic {magic!r} in {calib_path}")
    rec_s = struct.Struct("<I9dfBBBx")
    trusted_h: dict[int, tuple[np.ndarray, float]] = {}
    trusted_mask = np.zeros(frame_count, dtype=np.bool_)
    pos = 24
    for _ in range(entry_count):
        v = rec_s.unpack_from(raw, pos)
        pos += 84
        fi = int(v[0])
        if 0 <= fi < frame_count and v[11] and v[12] and v[13] == 0:
            H = np.array(v[1:10], dtype=np.float64).reshape(3, 3)
            if np.all(np.isfinite(H)):
                trusted_h[fi] = (H, float(v[10]))
                trusted_mask[fi] = True
    return trusted_h, trusted_mask, int(frame_count)


def load_entities_bvbin(ent_path: Path) -> list[tuple[int, float, float, float, float, float, int]]:
    """Load ball records from `entities.bvbin` (BVENT001).

    Returns list of (frame_idx, cx_m, cy_m, ix_px, iy_px, conf, is_estimated).
    """
    raw = ent_path.read_bytes()
    magic, _, nid, nball, _ = struct.unpack_from("<8sIIII", raw, 0)
    if magic != b"BVENT001":
        raise ValueError(f"Unexpected entities magic {magic!r} in {ent_path}")
    bpos = 24 + nid * 24
    rec_s = struct.Struct("<IfffffB3x")
    out = []
    for i in range(nball):
        fi, cx, cy, ix, iy, cf, est = rec_s.unpack_from(raw, bpos + i * 28)
        out.append((int(fi), float(cx), float(cy), float(ix), float(iy), float(cf), int(est)))
    return out


def load_entities_identities(ent_path: Path) -> list[tuple[int, int, int, int, str]]:
    """Load jersey identity intervals from `entities.bvbin` (BVENT001).

    Returns list of `(tid, first_frame, last_frame, team_id, jersey_str)`.
    Supports multiple non-overlapping intervals per `tid` natively.
    """
    if not ent_path.is_file():
        return []
    raw = ent_path.read_bytes()
    if len(raw) < 24:
        return []
    magic, _, nid, _, _ = struct.unpack_from("<8sIIII", raw, 0)
    if magic != b"BVENT001":
        raise ValueError(f"Unexpected entities magic {magic!r} in {ent_path}")
    rec_s = struct.Struct("<iiiB3x8s")
    out: list[tuple[int, int, int, int, str]] = []
    for i in range(nid):
        off = 24 + i * 24
        if off + 24 > len(raw):
            break
        tid, f0, f1, team, jraw = rec_s.unpack_from(raw, off)
        jstr = jraw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
        out.append((int(tid), int(f0), int(f1), int(team), jstr))
    return out


def load_tracks_bvbin_full(tracks_path: Path) -> dict[int, list[tuple[int, float, float, float, float, float, float, int]]]:
    """Load per-frame on-court tracks `(tid, bx, by, bw, bh, cx, cy, team)` from `tracks.bvbin` (BVTRK001)."""
    if not tracks_path.is_file():
        return {}
    raw = tracks_path.read_bytes()
    file_hdr_s = struct.Struct("<8sIIIIfB3x8s8sI")
    if len(raw) < file_hdr_s.size:
        return {}
    magic, _, entry_count, _, _, _, _, _, _, _ = file_hdr_s.unpack_from(raw, 0)
    if magic != b"BVTRK001":
        return {}
    hdr_s = struct.Struct("<IfHHBBHffI")
    trk_s = struct.Struct("<i9fBB2x")
    pos = file_hdr_s.size
    out: dict[int, list[tuple[int, float, float, float, float, float, float, int]]] = {}
    for _ in range(entry_count):
        if pos + hdr_s.size > len(raw):
            break
        fi, _, n_trks, *_ = hdr_s.unpack_from(raw, pos)
        pos += hdr_s.size
        rows = []
        for _ in range(n_trks):
            if pos + trk_s.size > len(raw):
                break
            tid, bx, by, bw, bh, _, _, cx, cy, _, team, fl = trk_s.unpack_from(raw, pos)
            pos += trk_s.size
            if fl & 2:
                rows.append((int(tid), float(bx), float(by), float(bw), float(bh), float(cx), float(cy), int(team)))
        if rows:
            out[int(fi)] = rows
    return out


def load_tracks_bvbin_boxes(tracks_path: Path) -> dict[int, list[tuple[float, float, float, float, float, float]]]:
    """Load per-frame on-court player boxes `(bx, by, bw, bh, cx, cy)` from `tracks.bvbin` (BVTRK001)."""
    full = load_tracks_bvbin_full(tracks_path)
    return {
        fi: [(bx, by, bw, bh, cx, cy) for (_, bx, by, bw, bh, cx, cy, _) in rows]
        for fi, rows in full.items()
    }


def find_contiguous_runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Find inclusive [start, end] intervals where boolean `mask` is True."""
    n = len(mask)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if (j - i + 1) >= min_len:
            runs.append((int(i), int(j)))
        i = j + 1
    return runs


def filter_stationary_world_fps(
    obs_list: list[dict],
    trusted_h: dict[int, tuple[np.ndarray, float]],
    player_boxes: dict[int, list[tuple[float, float, float, float, float, float]]],
    fps: float,
    spec: dict[str, float],
) -> tuple[list[dict], list[dict]]:
    """Separate clean moving/carried ball observations from static world-stationary stands/rim FPs.

    For any observation that does NOT overlap an on-court player, computes floor ray
    `inv(H_fi) @ [ix, iy, 1]`. If the same floor point repeats within `0.40 m` across >= 5 frames
    spanning >= 0.45 s (physically impossible for an uncarried basketball under gravity), routes
    it to `rejected_fps` so it becomes a hard-negative example rather than a corrupted positive!
    """
    if not obs_list:
        return [], []
    L, WD = float(spec["length"]), float(spec["width"])
    inv_h_cache: dict[int, np.ndarray] = {}

    enriched = []
    for rec in obs_list:
        fi = rec["fi"]
        ix, iy = rec["ix"], rec["iy"]
        overlaps_player = False
        for bx, by, bw, bh, cx, cy in player_boxes.get(fi, ()):
            if -0.5 <= cx <= L + 0.5 and -0.5 <= cy <= WD + 0.5:
                if (bx - 0.35 * bw) <= ix <= (bx + 1.35 * bw) and (by - 0.16 * bh) <= iy <= (by + bh + 20.0):
                    overlaps_player = True
                    break
        floor_xy = None
        if fi in trusted_h:
            inv_h = inv_h_cache.get(fi)
            if inv_h is None:
                try:
                    inv_h = np.linalg.inv(trusted_h[fi][0])
                    inv_h_cache[fi] = inv_h
                except np.linalg.LinAlgError:
                    inv_h = None
            if inv_h is not None:
                v = inv_h @ np.array([ix, iy, 1.0], dtype=np.float64)
                if abs(v[2]) > 1e-9 and np.all(np.isfinite(v)):
                    floor_xy = v[:2] / v[2]
        enriched.append((rec, overlaps_player, floor_xy))

    win_f = max(12, int(round(1.0 * fps)))
    min_span_f = max(8, int(round(0.45 * fps)))
    clean: list[dict] = []
    rejected: list[dict] = []

    for idx, (rec, overlaps_p, fxy) in enumerate(enriched):
        if overlaps_p or fxy is None:
            clean.append(rec)
            continue
        fi = rec["fi"]
        fx, fy = float(fxy[0]), float(fxy[1])
        eff_r = 0.40 + min(0.28, 0.025 * max(0.0, -fy - 2.0))
        r2 = eff_r * eff_r
        hits = 0
        f_min, f_max = fi, fi
        # Scan neighbors inside +-win_f
        j = idx - 1
        while j >= 0 and (fi - enriched[j][0]["fi"]) <= win_f:
            nfxy = enriched[j][2]
            if nfxy is not None:
                dx, dy = float(nfxy[0]) - fx, float(nfxy[1]) - fy
                if dx * dx + dy * dy <= r2:
                    hits += 1
                    f_min = min(f_min, enriched[j][0]["fi"])
            j -= 1
        j = idx + 1
        while j < len(enriched) and (enriched[j][0]["fi"] - fi) <= win_f:
            nfxy = enriched[j][2]
            if nfxy is not None:
                dx, dy = float(nfxy[0]) - fx, float(nfxy[1]) - fy
                if dx * dx + dy * dy <= r2:
                    hits += 1
                    f_max = max(f_max, enriched[j][0]["fi"])
            j += 1
        if hits >= 4 and (f_max - f_min) >= min_span_f:
            rejected.append(rec)
        else:
            clean.append(rec)
    return clean, rejected


def load_clip_bundle(
    clip_name: str,
    args: argparse.Namespace,
    arena_map: dict[str, str] | None = None,
) -> dict | None:
    """Inspect and load all available calibration, shot, and ball metadata for a cached ClipBundle.

    Strictly refuses protected evaluation clips (`EXCLUDED_CLIPS`, e.g. `wasdal_seg`) to prevent
    train/val leakage across ALL three exported datasets (`court_kp_ds`, `ball_temporal_ds`,
    `jersey_reader_ds`).
    """
    if is_excluded_clip(clip_name):
        print(f"  [EXCLUDED] Clip '{clip_name}' is protected (EXCLUDED_CLIPS) and excluded from training datasets.", flush=True)
        return None
    cache_dir = CACHE_ROOT / clip_name
    if not cache_dir.is_dir() or not (cache_dir / "meta.json").is_file():
        print(f"  [SKIP] Clip '{clip_name}' not found under {CACHE_ROOT}", flush=True)
        return None

    reader = ClipFrameReader(cache_dir)
    match_path = cache_dir / "match.json"
    manifest = json.loads(match_path.read_text(encoding="utf-8")) if match_path.is_file() else {}
    arena_id = infer_arena_id(clip_name, manifest, arena_map=arena_map)
    if is_forbidden_test_arena(arena_id):
        print(
            f"  [EXCLUDED] Clip '{clip_name}' arena '{arena_id}' is in FORBIDDEN_TEST_ARENAS "
            f"({sorted(FORBIDDEN_TEST_ARENAS)}) and excluded from training datasets.",
            flush=True,
        )
        reader.close()
        return None
    court_style = str(manifest.get("courtStyle", manifest.get("court_style", ""))).strip().lower()
    if not court_style:
        court_style = "nba_cup" if ("-cup" in clip_name.lower() or "_cup" in clip_name.lower()) else "regular"
    spec = load_court_spec(str(manifest.get("courtSpec", "courts/nba.json")))
    verts = build_court_vertices_33(spec)

    trusted_h: dict[int, tuple[np.ndarray, float]] = {}
    trusted_mask = np.zeros(reader.frame_count, dtype=np.bool_)
    shots: list[tuple[int, int]] = []
    ball_pos_obs: list[dict] = []
    ball_raw_fp_by_frame: dict[int, list[tuple[float, float]]] = defaultdict(list)
    known_ball_frames: set[int] = set()
    player_boxes: dict[int, list[tuple[float, float, float, float, float, float]]] = {}
    source_kind = f"{reader.mode}_bundle"

    calib_path = cache_dir / "calib.bvbin"
    ent_path = cache_dir / "entities.bvbin"

    if calib_path.is_file():
        trusted_h_raw, trusted_mask, _ = load_calib_bvbin(calib_path)
        for fi, (H, rms) in trusted_h_raw.items():
            if rms <= args.max_calib_rms and cpp_check_calib_h(H, reader.w, reader.h, spec["length"], spec["width"]):
                trusted_h[fi] = (H, rms)
        if manifest.get("shots"):
            shots = [(int(s), int(e)) for s, e in manifest["shots"] if int(e) >= int(s)]
        else:
            shots = find_contiguous_runs(trusted_mask, min_len=max(10, int(round(reader.fps * 0.5))))
        player_boxes = load_tracks_bvbin_boxes(cache_dir / "tracks.bvbin")

        if ent_path.is_file():
            balls = load_entities_bvbin(ent_path)
            other_ball_frames: set[int] = set()
            for fi, cx, cy, ix, iy, cf, est in balls:
                known_ball_frames.add(fi)
                if est != 0:
                    other_ball_frames.add(fi)
                    continue
                if cf < args.min_ball_conf:
                    other_ball_frames.add(fi)
                    continue
                if fi not in trusted_h:
                    other_ball_frames.add(fi)
                    continue
                if not (4.0 <= ix <= reader.w - 4.0 and 4.0 <= iy <= reader.h - 4.0):
                    other_ball_frames.add(fi)
                    continue
                # Guard against wildly off-court coordinates
                if not (-1.5 <= cx <= spec["length"] + 1.5 and -1.5 <= cy <= spec["width"] + 1.5):
                    other_ball_frames.add(fi)
                    continue
                ball_pos_obs.append({
                    "fi": fi, "ix": ix, "iy": iy, "cx": cx, "cy": cy, "conf": cf,
                })
            ball_pos_obs.sort(key=lambda r: r["fi"])
            ball_pos_obs, static_fps = filter_stationary_world_fps(
                ball_pos_obs, trusted_h, player_boxes, reader.fps, spec
            )
            non_static_ball_frames = {obs["fi"] for obs in ball_pos_obs} | other_ball_frames
            for fp in static_fps:
                fp_fi = fp["fi"]
                ball_raw_fp_by_frame[fp_fi].append((fp["ix"], fp["iy"]))
                # P1-15: Exclude unshared static FP frames from known_ball_frames so hard-negative mining is active!
                if fp_fi not in non_static_ball_frames:
                    known_ball_frames.discard(fp_fi)
    else:
        print(f"  [SKIP] Clip '{clip_name}' has no calib.bvbin", flush=True)
        reader.close()
        return None

    # Build explicit cutaway intervals (strictly separated from trusted broadcast frames by safety margin)
    margin_f = max(12, int(round(0.35 * reader.fps)))
    dilated_live = trusted_mask.copy()
    for s, e in shots:
        lo = max(0, s - margin_f)
        hi = min(reader.frame_count - 1, e + margin_f)
        dilated_live[lo:hi + 1] = True
    cutaway_runs = find_contiguous_runs(~dilated_live, min_len=max(8, int(round(0.4 * reader.fps))))

    # P0-2: Mask out sacred wasdal_seg parent frame window [134500..138800] from 2025-01-27-was-vs-dal
    if clip_name.strip().lower() == WASDAL_SEG_PARENT_CLIP.lower():
        w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW
        if w0 < len(trusted_mask):
            trusted_mask[max(0, w0): min(len(trusted_mask), w1 + 1)] = False
        trusted_h = {fi: v for fi, v in trusted_h.items() if not (w0 <= fi <= w1)}
        shots = _exclude_window_from_intervals(shots, w0, w1)
        cutaway_runs = _exclude_window_from_intervals(cutaway_runs, w0, w1)
        ball_pos_obs = [r for r in ball_pos_obs if not (w0 <= int(r["fi"]) <= w1)]
        for fp_fi in list(ball_raw_fp_by_frame.keys()):
            if w0 <= fp_fi <= w1:
                del ball_raw_fp_by_frame[fp_fi]
        player_boxes = {fi: v for fi, v in player_boxes.items() if not (w0 <= fi <= w1)}

    return {
        "clip": clip_name,
        "arena_id": arena_id,
        "court_style": court_style,
        "source_kind": source_kind,
        "reader": reader,
        "spec": spec,
        "verts": verts,
        "trusted_h": trusted_h,
        "trusted_mask": trusted_mask,
        "shots": shots,
        "cutaway_runs": cutaway_runs,
        "player_boxes": player_boxes,
        "ball_pos_obs": ball_pos_obs,
        "ball_raw_fp_by_frame": ball_raw_fp_by_frame,
        "known_ball_frames": known_ball_frames,
    }


def assign_shot_splits(
    shot_weights: dict[str, int],
    val_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Deterministically split shot IDs into 'train' and 'val' with zero shot overlap.

    Stratifies per (clip, kind) where kind is 'shot' (broadcast) vs 'cut' (cutaway), so every
    multi-shot clip contributes both broadcast and cutaway shots to both train and val.
    """
    rng = random.Random(seed)
    by_group: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for sid, w in shot_weights.items():
        if w <= 0:
            continue
        clip, rest = sid.split(":", 1)
        kind = rest.split("_", 1)[0]
        by_group[(clip, kind)].append((sid, int(w)))

    split_map: dict[str, str] = {}
    for grp in sorted(by_group.keys()):
        items = sorted(by_group[grp], key=lambda x: x[0])
        if len(items) == 1:
            split_map[items[0][0]] = "train"
            continue
        rng.shuffle(items)
        total_w = sum(w for _, w in items)
        target_val = max(1, int(round(total_w * val_ratio)))
        val_w = 0
        val_sids: set[str] = set()
        for sid, w in items:
            if len(val_sids) >= len(items) - 1:
                break
            if val_w == 0 and w <= int(0.65 * total_w):
                val_sids.add(sid)
                val_w += w
            elif val_w < target_val and (val_w + w) <= max(target_val + int(0.10 * total_w), int(0.45 * total_w)):
                val_sids.add(sid)
                val_w += w
        if not val_sids:
            smallest = min(items, key=lambda x: x[1])[0]
            val_sids.add(smallest)
        for sid, _ in items:
            split_map[sid] = "val" if sid in val_sids else "train"
    return split_map


def assign_arena_splits(
    arena_weights: dict[str, int],
    val_ratio: float,
    seed: int,
    explicit_val_arenas: list[str] | set[str] | None = None,
) -> dict[str, str]:
    """Deterministically split `arena_id`s so `train_arenas ∩ val_arenas = ∅`."""
    arenas = sorted(a for a, w in arena_weights.items() if w > 0)
    if len(arenas) <= 1:
        return {a: "train" for a in arenas}

    val_set: set[str] = set()
    if explicit_val_arenas:
        wanted = {str(a).strip().upper() for a in explicit_val_arenas if str(a).strip()}
        for a in arenas:
            if a.upper() in wanted:
                val_set.add(a)
        # Never put every arena in val
        if len(val_set) >= len(arenas):
            val_set.remove(sorted(val_set)[-1])

    if not val_set:
        rng = random.Random(seed)
        items = [(a, int(arena_weights[a])) for a in arenas]
        rng.shuffle(items)
        total_w = sum(w for _, w in items)
        target_val = max(1, int(round(total_w * val_ratio)))
        val_w = 0
        for a, w in items:
            if len(val_set) >= len(items) - 1:
                break
            if val_w == 0 and w <= int(0.65 * total_w):
                val_set.add(a)
                val_w += w
            elif val_w < target_val and (val_w + w) <= max(target_val + int(0.12 * total_w), int(0.45 * total_w)):
                val_set.add(a)
                val_w += w
        if not val_set:
            val_set.add(min(items, key=lambda x: x[1])[0])

    return {a: ("val" if a in val_set else "train") for a in arenas}


def _apply_dataset_splits(
    records: list[dict],
    args: argparse.Namespace,
    seed_offset: int,
) -> str:
    """Assign `'train'`/`'val'` splits using arena-disjoint mode when >=3 arenas (or explicit), else shot-disjoint."""
    unique_arenas = sorted({r["arena_id"] for r in records})
    split_mode = getattr(args, "split_mode", "auto")
    explicit_val = getattr(args, "val_arenas", None) or []

    use_arena_split = False
    if split_mode == "arena":
        use_arena_split = len(unique_arenas) >= 2
    elif split_mode == "auto":
        use_arena_split = bool(explicit_val) or (len(unique_arenas) >= 3)

    if use_arena_split:
        arena_weights: dict[str, int] = defaultdict(int)
        for rec in records:
            arena_weights[rec["arena_id"]] += 1
        amap = assign_arena_splits(arena_weights, args.val_ratio, args.seed + seed_offset, explicit_val)
        for rec in records:
            rec["split"] = amap[rec["arena_id"]]
        return "arena"

    shot_weights: dict[str, int] = defaultdict(int)
    for rec in records:
        shot_weights[rec["shot_id"]] += 1
    smap = assign_shot_splits(shot_weights, args.val_ratio, args.seed + seed_offset)
    for rec in records:
        rec["split"] = smap[rec["shot_id"]]
    return "shot"


def _collect_broadcast_distractors_px(
    fi: int,
    bundle: dict,
    exclude_xy: tuple[float, float] | None = None,
    max_points: int = 8,
) -> list[tuple[float, float]]:
    """Collect real hard-negative distractor pixel coordinates (rejected FPs, 3D rims, player heads/shoes)."""
    reader: ClipFrameReader = bundle["reader"]
    trusted_h = bundle["trusted_h"]
    spec = bundle["spec"]
    pboxes = bundle.get("player_boxes", {}).get(fi, ())

    pts: list[tuple[float, float]] = []
    # 1. Rejected static/raw FPs
    for fx, fy in bundle["ball_raw_fp_by_frame"].get(fi, ()):
        if exclude_xy is not None and math.hypot(fx - exclude_xy[0], fy - exclude_xy[1]) < 24.0:
            continue
        pts.append((float(fx), float(fy)))

    # 2. Visible 3D rims
    if fi in trusted_h:
        for rx, ry in project_3d_rims_px(trusted_h[fi][0], reader.w, reader.h, spec):
            if exclude_xy is not None and math.hypot(rx - exclude_xy[0], ry - exclude_xy[1]) < 55.0:
                continue
            pts.append((float(rx), float(ry)))

    # 3. Player heads (bald/skin highlights) & shoes (bright orange/red sneakers)
    # Deterministic subset so every frame gets representative human distractors without crowding rims
    head_shoe: list[tuple[float, float]] = []
    for bx, by, bw, bh, _, _ in pboxes:
        if bh < 26.0 or bw < 10.0:
            continue
        hx = bx + 0.5 * bw
        hy = by + 0.11 * bh
        sx_p = bx + 0.5 * bw
        sy_p = by + 0.94 * bh
        for cx_p, cy_p in ((hx, hy), (sx_p, sy_p)):
            if not (4.0 <= cx_p <= reader.w - 4.0 and 4.0 <= cy_p <= reader.h - 4.0):
                continue
            if exclude_xy is not None and math.hypot(cx_p - exclude_xy[0], cy_p - exclude_xy[1]) < 36.0:
                continue
            head_shoe.append((float(cx_p), float(cy_p)))
    if head_shoe:
        step_hs = max(1, len(head_shoe) // max(1, max_points - len(pts)))
        pts.extend(head_shoe[::step_hs])
    return pts[:max_points]


def _resolve_multistep_triplets(
    reader: ClipFrameReader,
    fi: int,
    primary_step: int,
    extra_steps: list[int],
    lo: int,
    hi: int,
) -> tuple[tuple[int, int, int], dict[str, tuple[int, int, int]]] | None:
    """Resolve primary temporal triplet plus optional multi-fps stride triplets (e.g. step in {2, 3} on 60fps)."""
    primary = reader.resolve_triplet(fi, primary_step, lo, hi)
    if primary is None:
        return None
    by_step: dict[str, tuple[int, int, int]] = {str(primary_step): primary}
    for st in extra_steps:
        if st == primary_step:
            continue
        tr = reader.resolve_triplet(fi, st, lo, hi)
        if tr is not None:
            by_step[str(st)] = tr
    return primary, by_step


def locate_shot_for_frame(fi: int, intervals: list[tuple[int, int]]) -> int:
    """Return index of interval containing `fi`, or -1 if none."""
    for idx, (s, e) in enumerate(intervals):
        if s <= fi <= e:
            return idx
    return -1


def save_resized_rgb_jpeg(rgb: np.ndarray, dst_path: Path, dst_w: int, dst_h: int, quality: int, letterbox: bool) -> None:
    """Save an RGB frame to JPEG at target resolution (either direct resize or 896x512 letterbox)."""
    if dst_path.is_file():
        return
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if letterbox:
        canvas, *_ = letterbox_rgb(rgb, dst_w, dst_h)
        bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    else:
        res = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA if rgb.shape[1] > dst_w else cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for {dst_path}")
    dst_path.write_bytes(enc.tobytes())


def plan_ball_dataset(bundles: list[dict], args: argparse.Namespace) -> tuple[list[dict], dict]:
    """Plan 3-frame basketball temporal samples (positives + mined hard negatives + multi-fps steps).

    Enforces:
      - Zero leakage of `EXCLUDED_CLIPS` (`wasdal_seg`).
      - Arena-balanced global frame budget (`--max-total-ball-frames` / `--max-zip-gib`).
      - Multi-fps neighbor triplets (`step in {2, 3}` on >=45fps sources) covering 24/25/30/50/60fps.
      - Substantial `neg_noball` + `neg_hard_fp` mining (fixing 4-frame starvation).
      - Arena-disjoint train/val splitting when >=3 arenas (or `--val-arenas` / `--split-mode arena`).
    """
    rng = random.Random(args.seed + 101)
    records: list[dict] = []

    valid_bundles = [
        b for b in bundles
        if not is_excluded_clip(b["clip"])
        and not is_forbidden_test_arena(b.get("arena_id") or infer_arena_id(b["clip"]))
    ]
    n_clips = max(1, len(valid_bundles))

    # Global budget cap so 10-30 arena exports stay <= 1.5-2.0 GiB at Q=85 (~45 KiB / 0.044 MiB per 512x288 JPEG)
    max_total_frames = int(getattr(args, "max_total_ball_frames", 45000))
    max_zip_gib = float(getattr(args, "max_zip_gib", 1.8))
    mib_per_ball_frame = 0.044 if int(args.jpeg_quality) <= 86 else 0.058
    zip_frame_cap = int((max_zip_gib * 1024.0) / mib_per_ball_frame)
    effective_total_frames = min(max_total_frames, max(4000, zip_frame_cap))
    # Each positive sample (+ ~0.44x negatives) uses ~3.5-4.5 unique frames with step={2,3}
    est_frames_per_pos = 5.2
    budget_pos_per_clip = max(200, int(effective_total_frames / max(1.0, n_clips * est_frames_per_pos)))
    eff_max_pos_per_clip = min(int(args.max_ball_pos_per_clip), budget_pos_per_clip)
    export_contig = bool(getattr(args, "contiguous_neighbors", False))

    for b in valid_bundles:
        clip = b["clip"]
        arena_id = b.get("arena_id") or infer_arena_id(clip)
        reader: ClipFrameReader = b["reader"]
        fps = reader.fps
        if args.frame_step == "auto":
            primary_step = 2 if fps >= 45.0 else 1
            extra_steps = ([3, 1] if export_contig else [3]) if fps >= 45.0 else ([2] if export_contig else [])
        else:
            primary_step = int(args.frame_step)
            extra_steps = [3] if (fps >= 45.0 and primary_step == 2) else []

        sx = float(BALL_W) / float(reader.w)
        sy = float(BALL_H) / float(reader.h)
        shots = b["shots"]
        cutaways = b["cutaway_runs"]
        trusted_h = b["trusted_h"]
        known_balls = b["known_ball_frames"]

        def _make_record(
            shot_id: str,
            fi: int,
            primary_trip: tuple[int, int, int],
            by_step: dict[str, tuple[int, int, int]],
            has_ball: int,
            ball_xy: list[float] | None,
            conf: float,
            stype: str,
            hard_negs_scaled: list[list[float]],
        ) -> dict:
            all_idx = sorted({int(t) for tr in by_step.values() for t in tr})
            return {
                "clip": clip,
                "arena_id": arena_id,
                "shot_id": shot_id,
                "frame_idx": int(fi),
                "fps": round(float(fps), 3),
                "triplet": list(primary_trip),
                "all_frame_indices": all_idx,
                "frames": [f"frames/{clip}/f{t:06d}.jpg" for t in primary_trip],
                "triplets_by_step": {
                    st: [f"frames/{clip}/f{t:06d}.jpg" for t in tr]
                    for st, tr in sorted(by_step.items(), key=lambda kv: int(kv[0]))
                },
                "has_ball": int(has_ball),
                "ball_xy": ball_xy,
                "orig_wh": [reader.w, reader.h],
                "conf": round(float(conf), 4),
                "sample_type": stype,
                "hard_neg_xy": hard_negs_scaled[:8],
            }

        def _triplets_in_excluded_window(by_step: dict[str, tuple[int, int, int]]) -> bool:
            return any(is_excluded_frame(clip, t) for tr in by_step.values() for t in tr)

        # 1. Verified positive ball triplets (stride-subsampled & capped per clip)
        pos_stride = args.ball_pos_stride if args.ball_pos_stride > 0 else (4 if fps >= 45.0 else 2)
        pos_cands = []
        last_f = -10**9
        for obs in b["ball_pos_obs"]:
            fi = obs["fi"]
            if is_excluded_frame(clip, fi):
                continue
            if fi - last_f < pos_stride:
                continue
            s_idx = locate_shot_for_frame(fi, shots)
            if s_idx < 0:
                continue
            s_lo, s_hi = shots[s_idx]
            resolved = _resolve_multistep_triplets(reader, fi, primary_step, extra_steps, s_lo, s_hi)
            if resolved is None or _triplets_in_excluded_window(resolved[1]):
                continue
            last_f = fi
            pos_cands.append((obs, s_idx, resolved[0], resolved[1]))

        if len(pos_cands) > eff_max_pos_per_clip:
            pick_idx = np.linspace(0, len(pos_cands) - 1, eff_max_pos_per_clip, dtype=np.int64)
            pos_cands = [pos_cands[int(i)] for i in pick_idx]

        n_pos = 0
        for obs, s_idx, trip, by_step in pos_cands:
            fi = obs["fi"]
            bx, by = obs["ix"] * sx, obs["iy"] * sy
            raw_hn = _collect_broadcast_distractors_px(fi, b, exclude_xy=(obs["ix"], obs["iy"]), max_points=8)
            hard_negs = [[round(hx * sx, 2), round(hy * sy, 2)] for hx, hy in raw_hn]
            records.append(
                _make_record(
                    shot_id=f"{clip}:shot_{s_idx:03d}",
                    fi=fi,
                    primary_trip=trip,
                    by_step=by_step,
                    has_ball=1,
                    ball_xy=[round(float(bx), 2), round(float(by), 2)],
                    conf=obs["conf"],
                    stype="pos",
                    hard_negs_scaled=hard_negs,
                )
            )
            n_pos += 1

        used_neg_frames: set[int] = set()

        # 2. Hard-negative triplets with explicit false-positive locations (static world FPs / rejected raw dets)
        target_hard_fp = max(45, int(round(n_pos * 0.16))) if n_pos > 0 else 0
        fp_cands = []
        for fi, fps_xy in sorted(b["ball_raw_fp_by_frame"].items()):
            if fi in known_balls or not fps_xy or is_excluded_frame(clip, fi):
                continue
            s_idx = locate_shot_for_frame(fi, shots)
            if s_idx < 0:
                continue
            s_lo, s_hi = shots[s_idx]
            resolved = _resolve_multistep_triplets(reader, fi, primary_step, extra_steps, s_lo, s_hi)
            if resolved is None or _triplets_in_excluded_window(resolved[1]):
                continue
            fp_cands.append((fi, s_idx, resolved[0], resolved[1], fps_xy))
        if len(fp_cands) > target_hard_fp:
            rng.shuffle(fp_cands)
            fp_cands = sorted(fp_cands[:target_hard_fp], key=lambda x: x[0])
        n_hard_fp = 0
        for fi, s_idx, trip, by_step, fps_xy in fp_cands:
            used_neg_frames.add(fi)
            extra_hn = _collect_broadcast_distractors_px(fi, b, exclude_xy=None, max_points=6)
            merged_hn = list(fps_xy[:4]) + [pt for pt in extra_hn if pt not in fps_xy][:4]
            hxy = [[round(fx * sx, 2), round(fy * sy, 2)] for fx, fy in merged_hn[:8]]
            records.append(
                _make_record(
                    shot_id=f"{clip}:shot_{s_idx:03d}",
                    fi=fi,
                    primary_trip=trip,
                    by_step=by_step,
                    has_ball=0,
                    ball_xy=None,
                    conf=0.0,
                    stype="neg_hard_fp",
                    hard_negs_scaled=hxy,
                )
            )
            n_hard_fp += 1

        # 3. No-ball broadcast frames (strictly away from any known ball observation)
        #    Fixes historical 4-frame starvation by:
        #      (a) NOT overwriting neg_noball -> neg_hard_fp just because a 3D rim is visible
        #      (b) Using denser 0.25s candidate stride with adaptive guard (0.45s -> 0.28s fallback)
        #      (c) Top-up neg_hard_fp with disjoint rim/head/shoe-rich no-ball frames when raw FPs are sparse
        target_noball = max(50, int(round(n_pos * 0.18))) if n_pos > 0 else 0
        need_extra_hfp = max(0, target_hard_fp - n_hard_fp)
        total_nb_want = target_noball + need_extra_hfp

        if total_nb_want > 0:
            nb_cands = []
            for guard_sec in (0.45, 0.28):
                guard_f = max(6, int(round(guard_sec * fps)))
                ball_near = np.zeros(reader.frame_count, dtype=np.bool_)
                for bf in known_balls:
                    if 0 <= bf < reader.frame_count:
                        ball_near[max(0, bf - guard_f): min(reader.frame_count, bf + guard_f + 1)] = True
                nb_stride = max(4, int(round(0.10 * fps)))
                cand_pass = []
                for s_idx, (s_lo, s_hi) in enumerate(shots):
                    for fi in range(s_lo + primary_step, s_hi - primary_step + 1, nb_stride):
                        if fi >= reader.frame_count or fi in used_neg_frames or ball_near[fi] or fi not in trusted_h or is_excluded_frame(clip, fi):
                            continue
                        resolved = _resolve_multistep_triplets(reader, fi, primary_step, extra_steps, s_lo, s_hi)
                        if resolved is None or _triplets_in_excluded_window(resolved[1]):
                            continue
                        cand_pass.append((fi, s_idx, resolved[0], resolved[1]))
                nb_cands = cand_pass
                if len(nb_cands) >= int(0.80 * total_nb_want):
                    break

            if len(nb_cands) > total_nb_want:
                pick_idx = np.linspace(0, len(nb_cands) - 1, total_nb_want, dtype=np.int64)
                nb_cands = [nb_cands[int(i)] for i in pick_idx]

            # Partition cleanly: keep genuine neg_noball substantial (>= target_noball share)
            # and route surplus rim/distractor-rich frames to neg_hard_fp if raw FPs were sparse.
            for idx_nb, (fi, s_idx, trip, by_step) in enumerate(nb_cands):
                used_neg_frames.add(fi)
                raw_hn = _collect_broadcast_distractors_px(fi, b, exclude_xy=None, max_points=8)
                hxy = [[round(hx * sx, 2), round(hy * sy, 2)] for hx, hy in raw_hn]
                if need_extra_hfp > 0 and hxy and (idx_nb % 2 == 1):
                    stype = "neg_hard_fp"
                    need_extra_hfp -= 1
                else:
                    stype = "neg_noball"
                records.append(
                    _make_record(
                        shot_id=f"{clip}:shot_{s_idx:03d}",
                        fi=fi,
                        primary_trip=trip,
                        by_step=by_step,
                        has_ball=0,
                        ball_xy=None,
                        conf=0.0,
                        stype=stype,
                        hard_negs_scaled=hxy,
                    )
                )

        # 4. Cutaway negative triplets (distinct cutaway keyframes, non-broadcast views)
        target_cut = max(35, int(round(max(n_pos, 100) * 0.14)))
        cut_cands = []
        for c_idx, (c_lo, c_hi) in enumerate(cutaways):
            hi_clamped = min(c_hi, reader.frame_count - 1)
            kfs = [f for f in range(c_lo, hi_clamped + 1) if reader.is_keyframe(f)]
            if len(kfs) < 3:
                continue
            # Dense caches (v1 raw RGB or v3 full60 without vidx) vs sparse cutaways (v2 jpeg_pack or v3 hybrid vidx)
            is_sparse_cut = (reader.mode == "jpeg_pack") or (reader.mode == "h264_mp4" and reader._vidx is not None)
            if not is_sparse_cut:
                c_step = max(10, int(round(0.5 * fps)))
                for fi in range(c_lo + primary_step, hi_clamped - primary_step + 1, c_step):
                    trip = reader.resolve_triplet(fi, primary_step, c_lo, hi_clamped)
                    if trip is not None and not any(is_excluded_frame(clip, t) for t in trip):
                        cut_cands.append((fi, c_idx, trip))
            else:
                for ki in range(1, len(kfs) - 1):
                    f_prev, fi, f_next = kfs[ki - 1], kfs[ki], kfs[ki + 1]
                    if (
                        not any(is_excluded_frame(clip, t) for t in (f_prev, fi, f_next))
                        and reader.frame_offset_id(f_prev) != reader.frame_offset_id(fi)
                        and reader.frame_offset_id(fi) != reader.frame_offset_id(f_next)
                        and reader.frame_offset_id(f_prev) != reader.frame_offset_id(f_next)
                    ):
                        cut_cands.append((fi, c_idx, (int(f_prev), int(fi), int(f_next))))
        if len(cut_cands) > target_cut:
            pick_idx = np.linspace(0, len(cut_cands) - 1, target_cut, dtype=np.int64)
            cut_cands = [cut_cands[int(i)] for i in pick_idx]
        for fi, c_idx, trip in cut_cands:
            records.append(
                _make_record(
                    shot_id=f"{clip}:cut_{c_idx:03d}",
                    fi=fi,
                    primary_trip=trip,
                    by_step={str(primary_step): trip},
                    has_ball=0,
                    ball_xy=None,
                    conf=0.0,
                    stype="neg_cutaway",
                    hard_negs_scaled=[],
                )
            )

    if not records:
        return [], {"total_samples": 0, "excluded_clips": sorted(EXCLUDED_CLIPS)}

    split_mode_used = _apply_dataset_splits(records, args, seed_offset=11)

    # Strict zero-leakage assertions (excluded clips, wasdal_seg parent window, test arenas, arenas/shots, AND all multi-step frame indices!)
    assert all(not is_excluded_clip(r["clip"]) for r in records), "Data leakage: excluded clip present in ball_temporal_ds!"
    assert all(not is_forbidden_test_arena(r["arena_id"]) for r in records), "Data leakage: forbidden test arena present in ball_temporal_ds!"
    assert all(
        not is_excluded_frame(r["clip"], f) for r in records for f in r["all_frame_indices"]
    ), f"Data leakage: {WASDAL_SEG_PARENT_CLIP} frame inside {WASDAL_SEG_EXCLUDED_WINDOW} present in ball_temporal_ds!"
    tr_shots = {r["shot_id"] for r in records if r["split"] == "train"}
    va_shots = {r["shot_id"] for r in records if r["split"] == "val"}
    assert tr_shots.isdisjoint(va_shots), "Shot leakage detected in ball_temporal_ds!"
    tr_arenas = {r["arena_id"] for r in records if r["split"] == "train"}
    va_arenas = {r["arena_id"] for r in records if r["split"] == "val"}
    if split_mode_used == "arena":
        assert tr_arenas.isdisjoint(va_arenas), f"Arena leakage detected in ball_temporal_ds: {tr_arenas & va_arenas}"
    tr_frames = {(r["clip"], f) for r in records if r["split"] == "train" for f in r["all_frame_indices"]}
    va_frames = {(r["clip"], f) for r in records if r["split"] == "val" for f in r["all_frame_indices"]}
    assert tr_frames.isdisjoint(va_frames), "Frame leakage detected in ball_temporal_ds!"

    unique_frames = tr_frames | va_frames
    summary = {
        "frame_w": BALL_W,
        "frame_h": BALL_H,
        "temporal_frames": 3,
        "jpeg_quality": int(args.jpeg_quality),
        "split_mode": split_mode_used,
        "excluded_clips": sorted(EXCLUDED_CLIPS),
        "wasdal_seg_excluded_window": list(WASDAL_SEG_EXCLUDED_WINDOW),
        "forbidden_test_arenas": sorted(FORBIDDEN_TEST_ARENAS),
        "train_arenas": sorted(tr_arenas),
        "val_arenas": sorted(va_arenas),
        "total_samples": len(records),
        "unique_jpeg_frames": len(unique_frames),
        "train_samples": sum(1 for r in records if r["split"] == "train"),
        "val_samples": sum(1 for r in records if r["split"] == "val"),
        "train_shots": len(tr_shots),
        "val_shots": len(va_shots),
        "by_type": {
            t: {
                "train": sum(1 for r in records if r["split"] == "train" and r["sample_type"] == t),
                "val": sum(1 for r in records if r["split"] == "val" and r["sample_type"] == t),
            }
            for t in ("pos", "neg_hard_fp", "neg_noball", "neg_cutaway")
        },
        "by_arena": {
            a: {
                "train": sum(1 for r in records if r["split"] == "train" and r["arena_id"] == a),
                "val": sum(1 for r in records if r["split"] == "val" and r["arena_id"] == a),
            }
            for a in sorted({r["arena_id"] for r in records})
        },
        "by_clip": {
            c: {
                "train": sum(1 for r in records if r["split"] == "train" and r["clip"] == c),
                "val": sum(1 for r in records if r["split"] == "val" and r["clip"] == c),
            }
            for c in sorted({r["clip"] for r in records})
        },
        "est_zip_mb": round(len(unique_frames) * mib_per_ball_frame, 1),
    }
    return records, summary


def plan_court_dataset(bundles: list[dict], args: argparse.Namespace) -> tuple[list[dict], dict]:
    """Plan 896x512 multi-arena court keypoint + broadcast/cutaway samples with arena metadata & budget caps."""
    records: list[dict] = []
    ref_verts = build_court_vertices_33(load_court_spec("courts/nba.json"))

    valid_bundles = [
        b for b in bundles
        if not is_excluded_clip(b["clip"])
        and not is_forbidden_test_arena(b.get("arena_id") or infer_arena_id(b["clip"]))
    ]
    n_clips = max(1, len(valid_bundles))

    # Global frame budget cap so 10-30 arena exports stay <= 1.5-2.0 GiB at Q=85 (~108 KiB / 0.105 MiB per 896x512 JPEG)
    max_total_frames = int(getattr(args, "max_total_court_frames", 16000))
    max_zip_gib = float(getattr(args, "max_zip_gib", 1.8))
    mib_per_court_frame = 0.105 if int(args.jpeg_quality) <= 86 else 0.140
    zip_frame_cap = int((max_zip_gib * 1024.0) / mib_per_court_frame)
    effective_total_frames = min(max_total_frames, max(2000, zip_frame_cap))
    # Account for ~30% cutaway frames in total frame budget
    budget_pos_per_clip = max(150, int(effective_total_frames / max(1.0, n_clips * 1.32)))
    eff_max_pos_per_clip = min(int(args.max_court_pos_per_clip), budget_pos_per_clip)

    for b in valid_bundles:
        clip = b["clip"]
        arena_id = b.get("arena_id") or infer_arena_id(clip)
        court_style = str(b.get("court_style", "regular"))
        reader: ClipFrameReader = b["reader"]
        fps = reader.fps
        shots = b["shots"]
        cutaways = b["cutaway_runs"]
        trusted_h = b["trusted_h"]
        verts = b["verts"]
        pboxes = b.get("player_boxes", {})
        r_lb, nw_lb, nh_lb, left_lb, top_lb = compute_letterbox_params(reader.w, reader.h, KP_W, KP_H)
        A_lb = np.array(
            [[r_lb, 0.0, float(left_lb)], [0.0, r_lb, float(top_lb)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        # 1. Trusted broadcast frames with verified 33-keypoint projections
        pos_stride = args.court_pos_stride if args.court_pos_stride > 0 else max(10, int(round(0.40 * fps)))
        pos_cands = []
        for s_idx, (s_lo, s_hi) in enumerate(shots):
            last_f = -10**9
            for fi in range(s_lo, min(s_hi + 1, reader.frame_count)):
                if is_excluded_frame(clip, fi):
                    continue
                if fi - last_f < pos_stride:
                    continue
                if fi not in trusted_h or not reader.is_keyframe(fi):
                    continue
                H, rms = trusted_h[fi]
                kps_xy, vis = project_court_verts_to_letterbox(H, verts, reader.w, reader.h, KP_W, KP_H)
                if int(vis.sum()) < 5:
                    continue
                last_f = fi
                pos_cands.append((fi, s_idx, H, kps_xy, vis, rms))

        if len(pos_cands) > eff_max_pos_per_clip:
            pick_idx = np.linspace(0, len(pos_cands) - 1, eff_max_pos_per_clip, dtype=np.int64)
            pos_cands = [pos_cands[int(i)] for i in pick_idx]

        for fi, s_idx, H, kps_xy, vis, rms in pos_cands:
            H_896 = (A_lb @ H.astype(np.float64)).reshape(-1)
            # Normalize scale so JSON representation stays compact and numerically well-conditioned
            if abs(float(H_896[8])) > 1e-9:
                H_896 = H_896 / float(H_896[8])
            boxes_896 = [
                [
                    round(float(bx * r_lb + left_lb), 1),
                    round(float(by * r_lb + top_lb), 1),
                    round(float(bw * r_lb), 1),
                    round(float(bh * r_lb), 1),
                ]
                for (bx, by, bw, bh, _, _) in pboxes.get(fi, ())
                if bw > 2.0 and bh > 4.0
            ]
            records.append({
                "clip": clip,
                "arena_id": arena_id,
                "court_style": court_style,
                "shot_id": f"{clip}:shot_{s_idx:03d}",
                "frame_idx": int(fi),
                "image": f"images/{clip}/f{fi:06d}.jpg",
                "is_broadcast": 1,
                "kps_896": [[round(float(kps_xy[k, 0]), 2), round(float(kps_xy[k, 1]), 2)] for k in range(33)],
                "vis": [int(v) for v in vis.tolist()],
                "n_vis": int(vis.sum()),
                "calib_rms_px": round(float(rms), 3),
                "H_896": [round(float(v), 6) for v in H_896.tolist()],
                "player_boxes_896": boxes_896,
                "orig_wh": [reader.w, reader.h],
            })

        # 2. Explicit cutaway negative frames (is_broadcast = 0, all 33 vis = 0)
        target_cut = max(30, int(round(max(len(pos_cands), 80) * 0.30)))
        cut_cands = []
        cut_stride = max(12, int(round(0.65 * fps)))
        for c_idx, (c_lo, c_hi) in enumerate(cutaways):
            last_f = -10**9
            for fi in range(c_lo, min(c_hi + 1, reader.frame_count)):
                if is_excluded_frame(clip, fi):
                    continue
                if fi - last_f < cut_stride:
                    continue
                if not reader.is_keyframe(fi):
                    continue
                last_f = fi
                cut_cands.append((fi, c_idx))
        if len(cut_cands) > target_cut:
            pick_idx = np.linspace(0, len(cut_cands) - 1, target_cut, dtype=np.int64)
            cut_cands = [cut_cands[int(i)] for i in pick_idx]

        zeros_kps = [[0.0, 0.0]] * 33
        zeros_vis = [0] * 33
        for fi, c_idx in cut_cands:
            records.append({
                "clip": clip,
                "arena_id": arena_id,
                "court_style": court_style,
                "shot_id": f"{clip}:cut_{c_idx:03d}",
                "frame_idx": int(fi),
                "image": f"images/{clip}/f{fi:06d}.jpg",
                "is_broadcast": 0,
                "kps_896": zeros_kps,
                "vis": zeros_vis,
                "n_vis": 0,
                "calib_rms_px": -1.0,
                "H_896": None,
                "player_boxes_896": [],
                "orig_wh": [reader.w, reader.h],
            })

    if not records:
        return [], {"total_samples": 0, "excluded_clips": sorted(EXCLUDED_CLIPS)}

    split_mode_used = _apply_dataset_splits(records, args, seed_offset=29)

    assert all(not is_excluded_clip(r["clip"]) for r in records), "Data leakage: excluded clip present in court_kp_ds!"
    assert all(not is_forbidden_test_arena(r["arena_id"]) for r in records), "Data leakage: forbidden test arena present in court_kp_ds!"
    assert all(
        not is_excluded_frame(r["clip"], r["frame_idx"]) for r in records
    ), f"Data leakage: {WASDAL_SEG_PARENT_CLIP} frame inside {WASDAL_SEG_EXCLUDED_WINDOW} present in court_kp_ds!"
    tr_shots = {r["shot_id"] for r in records if r["split"] == "train"}
    va_shots = {r["shot_id"] for r in records if r["split"] == "val"}
    assert tr_shots.isdisjoint(va_shots), "Shot leakage detected in court_kp_ds!"
    tr_arenas = {r["arena_id"] for r in records if r["split"] == "train"}
    va_arenas = {r["arena_id"] for r in records if r["split"] == "val"}
    if split_mode_used == "arena":
        assert tr_arenas.isdisjoint(va_arenas), f"Arena leakage detected in court_kp_ds: {tr_arenas & va_arenas}"
    tr_imgs = {(r["clip"], r["frame_idx"]) for r in records if r["split"] == "train"}
    va_imgs = {(r["clip"], r["frame_idx"]) for r in records if r["split"] == "val"}
    assert tr_imgs.isdisjoint(va_imgs), "Frame leakage detected in court_kp_ds!"

    summary = {
        "kp_w": KP_W,
        "kp_h": KP_H,
        "hm_w": HM_W,
        "hm_h": HM_H,
        "hm_stride": HM_STRIDE,
        "num_keypoints": 33,
        "pad_value": PAD_VALUE,
        "jpeg_quality": int(args.jpeg_quality),
        "split_mode": split_mode_used,
        "excluded_clips": sorted(EXCLUDED_CLIPS),
        "wasdal_seg_excluded_window": list(WASDAL_SEG_EXCLUDED_WINDOW),
        "forbidden_test_arenas": sorted(FORBIDDEN_TEST_ARENAS),
        "train_arenas": sorted(tr_arenas),
        "val_arenas": sorted(va_arenas),
        "hflip_perm_33": HFLIP_PERM_33,
        "court_verts_nba_m": [[round(float(x), 4), round(float(y), 4)] for x, y in ref_verts],
        "total_samples": len(records),
        "train_samples": sum(1 for r in records if r["split"] == "train"),
        "val_samples": sum(1 for r in records if r["split"] == "val"),
        "train_shots": len(tr_shots),
        "val_shots": len(va_shots),
        "broadcast": {
            "train": sum(1 for r in records if r["split"] == "train" and r["is_broadcast"] == 1),
            "val": sum(1 for r in records if r["split"] == "val" and r["is_broadcast"] == 1),
        },
        "cutaway": {
            "train": sum(1 for r in records if r["split"] == "train" and r["is_broadcast"] == 0),
            "val": sum(1 for r in records if r["split"] == "val" and r["is_broadcast"] == 0),
        },
        "by_arena": {
            a: {
                "train": sum(1 for r in records if r["split"] == "train" and r["arena_id"] == a),
                "val": sum(1 for r in records if r["split"] == "val" and r["arena_id"] == a),
            }
            for a in sorted({r["arena_id"] for r in records})
        },
        "by_clip": {
            c: {
                "train": sum(1 for r in records if r["split"] == "train" and r["clip"] == c),
                "val": sum(1 for r in records if r["split"] == "val" and r["clip"] == c),
            }
            for c in sorted({r["clip"] for r in records})
        },
        "est_zip_mb": round(len(records) * mib_per_court_frame, 1),
    }
    return records, summary


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write a list of JSON dicts to UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def zip_directory(src_dir: Path, zip_path: Path) -> float:
    """Zip `src_dir` cleanly into `zip_path` (STORED for already-compressed JPEGs, DEFLATED for JSON)."""
    tmp = zip_path.with_suffix(".zip.tmp")
    if tmp.exists():
        tmp.unlink()
    with zipfile.ZipFile(tmp, "w") as zf:
        for fp in sorted(src_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(src_dir.parent)
            comp = zipfile.ZIP_STORED if fp.suffix.lower() in (".jpg", ".jpeg") else zipfile.ZIP_DEFLATED
            zf.write(fp, arcname=str(rel).replace("\\", "/"), compress_type=comp)
    os.replace(tmp, zip_path)
    return zip_path.stat().st_size / (1024.0 * 1024.0)


def materialize_ball_dataset(
    records: list[dict],
    summary: dict,
    bundles_by_clip: dict[str, dict],
    out_root: Path,
    jpeg_quality: int,
    make_zip: bool,
) -> None:
    """Write `ball_temporal_ds/` (deduplicated 512x288 JPEGs + train/val JSONL + meta.json + ZIP)."""
    ds_dir = out_root / "ball_temporal_ds"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate frame reads across all multi-step triplets and sort sequentially per clip for fast v3 decoding
    needed: dict[str, set[int]] = defaultdict(set)
    for rec in records:
        f_indices = rec.get("all_frame_indices") or rec["triplet"]
        for fi in f_indices:
            needed[rec["clip"]].add(int(fi))

    t0 = time.perf_counter()
    written = 0
    total_f = sum(len(v) for v in needed.values())
    for clip, fset in needed.items():
        reader: ClipFrameReader = bundles_by_clip[clip]["reader"]
        for fi in sorted(fset):
            rgb = reader.read_rgb(fi)
            dst = ds_dir / "frames" / clip / f"f{fi:06d}.jpg"
            save_resized_rgb_jpeg(rgb, dst, BALL_W, BALL_H, jpeg_quality, letterbox=False)
            written += 1
            if written % 1000 == 0 or written == total_f:
                print(
                    f"  [ball_temporal_ds] encoded {written}/{total_f} unique 512x288 frames "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    drop_keys = ("split", "triplet", "all_frame_indices")
    train_rows = [
        {k: v for k, v in r.items() if k not in drop_keys}
        for r in records if r["split"] == "train"
    ]
    val_rows = [
        {k: v for k, v in r.items() if k not in drop_keys}
        for r in records if r["split"] == "val"
    ]
    write_jsonl(ds_dir / "train.jsonl", train_rows)
    write_jsonl(ds_dir / "val.jsonl", val_rows)
    (ds_dir / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_zip:
        zp = out_root / "ball_temporal_ds.zip"
        mb = zip_directory(ds_dir, zp)
        print(f"  [ball_temporal_ds] packaged {zp} ({mb:.1f} MiB)", flush=True)


def materialize_court_dataset(
    records: list[dict],
    summary: dict,
    bundles_by_clip: dict[str, dict],
    out_root: Path,
    jpeg_quality: int,
    make_zip: bool,
) -> None:
    """Write `court_kp_ds/` (896x512 letterboxed JPEGs + train/val JSONL + meta.json + ZIP)."""
    ds_dir = out_root / "court_kp_ds"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)

    by_clip: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        by_clip[rec["clip"]].append(int(rec["frame_idx"]))

    t0 = time.perf_counter()
    written = 0
    total_f = len(records)
    for clip, flist in by_clip.items():
        reader: ClipFrameReader = bundles_by_clip[clip]["reader"]
        for fi in sorted(set(flist)):
            rgb = reader.read_rgb(fi)
            dst = ds_dir / "images" / clip / f"f{fi:06d}.jpg"
            save_resized_rgb_jpeg(rgb, dst, KP_W, KP_H, jpeg_quality, letterbox=True)
            written += 1
            if written % 500 == 0 or written == total_f:
                print(
                    f"  [court_kp_ds] encoded {written}/{total_f} letterboxed 896x512 frames "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    train_rows = [{k: v for k, v in r.items() if k != "split"} for r in records if r["split"] == "train"]
    val_rows = [{k: v for k, v in r.items() if k != "split"} for r in records if r["split"] == "val"]
    write_jsonl(ds_dir / "train.jsonl", train_rows)
    write_jsonl(ds_dir / "val.jsonl", val_rows)
    (ds_dir / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_zip:
        zp = out_root / "court_kp_ds.zip"
        mb = zip_directory(ds_dir, zp)
        print(f"  [court_kp_ds] packaged {zp} ({mb:.1f} MiB)", flush=True)


def box_iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two `(x, y, w, h)` boxes in image pixels."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return float(inter / max(union, 1e-6))


def estimate_clip_floor_palette_lab(
    reader: ClipFrameReader,
    trusted_h: dict[int, tuple[np.ndarray, float]],
    player_boxes: dict[int, list[tuple[float, float, float, float, float, float]]],
    spec: dict[str, float],
    n_samples: int = 10,
    n_clusters: int = 3,
    seed: int = 42,
) -> np.ndarray | None:
    """Estimate a per-clip multi-modal court floor palette `(K, 3)` in OpenCV `uint8` Lab space.

    Handles both classic maple courts and 2025 NBA Cup multi-colored courts (main floor +
    contrasting center runway + colored/dark paint), excluding on-court player bboxes and
    bright white court lines.
    """
    if not trusted_h:
        return None
    fkeys = sorted(fi for fi in trusted_h.keys() if reader.is_keyframe(fi))
    if not fkeys:
        fkeys = sorted(trusted_h.keys())
    pick_idx = np.linspace(0, len(fkeys) - 1, min(len(fkeys), max(2, int(n_samples))), dtype=np.int64)
    chosen = [fkeys[int(i)] for i in pick_idx]

    L, W = float(spec["length"]), float(spec["width"])
    inner_poly = np.array(
        [[0.04 * L, 0.04 * W], [0.96 * L, 0.04 * W], [0.96 * L, 0.96 * W], [0.04 * L, 0.96 * W]],
        dtype=np.float64,
    )
    samples_lab: list[np.ndarray] = []
    rng = np.random.default_rng(seed)

    for fi in chosen:
        H = trusted_h[fi][0]
        try:
            rgb = reader.read_rgb(fi)
        except Exception:
            continue
        fh, fw = rgb.shape[:2]
        # Project inner court polygon into image pixels
        hom = np.column_stack([inner_poly, np.ones(4, dtype=np.float64)])
        p = hom @ H.T
        c_w = float(H[2, 0] * (0.5 * L) + H[2, 1] * (0.5 * W) + H[2, 2])
        sgn = 1.0 if c_w >= 0.0 else -1.0
        if np.any(p[:, 2] * sgn <= 1e-4):
            continue
        pts = np.round(np.clip(p[:, :2] / p[:, 2:3], -4096.0, 4096.0)).astype(np.int32)
        mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        for bx, by, bw, bh, _, _ in player_boxes.get(fi, ()):
            x0 = max(0, int(math.floor(bx - 0.10 * bw)))
            y0 = max(0, int(math.floor(by - 0.08 * bh)))
            x1 = min(fw, int(math.ceil(bx + 1.10 * bw)))
            y1 = min(fh, int(math.ceil(by + 1.05 * bh)))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
        ys, xs = np.where(mask > 127)
        if len(ys) < 64:
            continue
        take = min(600, len(ys))
        sel = rng.choice(len(ys), size=take, replace=False)
        px_rgb = rgb[ys[sel], xs[sel]].reshape(1, take, 3)
        px_lab = cv2.cvtColor(px_rgb, cv2.COLOR_RGB2LAB).reshape(take, 3).astype(np.float32)
        # Exclude pure white court lines (very high L and near-neutral a,b around 128)
        chroma = np.hypot(px_lab[:, 1] - 128.0, px_lab[:, 2] - 128.0)
        not_white_line = ~((px_lab[:, 0] > 218.0) & (chroma < 14.0))
        if np.any(not_white_line):
            samples_lab.append(px_lab[not_white_line])

    if not samples_lab:
        return None
    pts_all = np.vstack(samples_lab).astype(np.float32)
    k = max(1, min(int(n_clusters), len(pts_all) // 32))
    if k <= 1:
        return np.median(pts_all, axis=0, keepdims=True).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, centers = cv2.kmeans(pts_all, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    # Keep clusters accounting for at least 6% of floor area
    counts = np.bincount(labels.reshape(-1), minlength=k)
    keep = counts >= max(8, int(0.06 * len(pts_all)))
    valid_centers = centers[keep] if np.any(keep) else centers
    return valid_centers.astype(np.float32)


def score_torso_crop_quality(
    rgb_96: np.ndarray,
    floor_palette_lab: np.ndarray | None = None,
    lab_dist_thr: float = 26.0,
) -> tuple[float, float]:
    """Compute `(sharpness_score, floor_frac)` for a 96x96 RGB torso crop.

    When `floor_palette_lab` `(K, 3)` is provided (estimated per clip via multi-modal Lab
    clustering), computes `floor_frac` against ANY 2025/NBA Cup court floor palette (red,
    blue, green, purple, charcoal, warm orange, or classic maple) instead of relying on a
    hardcoded maple HSV mask. Falls back to maple HSV only when `floor_palette_lab` is None.

    Returns:
        sharpness_score: combined center Laplacian variance + Sobel gradient energy (higher = sharper).
        floor_frac: fraction of pixels matching the clip's court floor palette in [0, 1].
    """
    if rgb_96.shape[0] != JERSEY_SIZE or rgb_96.shape[1] != JERSEY_SIZE:
        interp = cv2.INTER_AREA if (rgb_96.shape[0] >= JERSEY_SIZE and rgb_96.shape[1] >= JERSEY_SIZE) else cv2.INTER_LINEAR
        rgb_96 = cv2.resize(rgb_96, (JERSEY_SIZE, JERSEY_SIZE), interpolation=interp)
    patch = rgb_96[14:80, 14:82]
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = float(np.mean(np.sqrt(gx * gx + gy * gy)))
    sharpness = 0.35 * min(lap_var, 1200.0) + 1.8 * grad_mag

    if floor_palette_lab is not None and len(floor_palette_lab) > 0:
        pal = np.asarray(floor_palette_lab, dtype=np.float32).reshape(-1, 3)
        patch_lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)  # (H, W, 3)
        # Euclidean distance in OpenCV uint8 Lab space to closest floor cluster centroid
        diff = patch_lab[:, :, None, :] - pal[None, None, :, :]
        min_dist = np.sqrt(np.sum(diff * diff, axis=-1)).min(axis=-1)
        floor_frac = float(np.mean(min_dist < float(lab_dist_thr)))
        return sharpness, floor_frac

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    floor_mask = (h_ch >= 8) & (h_ch <= 28) & (s_ch >= 35) & (s_ch <= 165) & (v_ch >= 110) & (v_ch <= 235)
    floor_frac = float(np.mean(floor_mask))
    return sharpness, floor_frac


def assign_jersey_group_splits(
    group_weights: dict[str, int],
    val_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Deterministically split jersey `group_id`s into train/val with zero game or shot overlap.

    Stratifies per domain:
      - `ebard:<game>` split across NBA games (zero game leakage)
      - `clip:<clip>:shot_<idx>` / `clip:<clip>:off_<bucket>` split across shots within each clip.
    """
    rng = random.Random(seed)
    by_domain: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for gid, w in group_weights.items():
        if w <= 0:
            continue
        if gid.startswith("ebard:"):
            dom = "ebard"
        else:
            parts = gid.split(":")
            dom = f"{parts[0]}:{parts[1]}" if len(parts) >= 2 else parts[0]
        by_domain[dom].append((gid, int(w)))

    split_map: dict[str, str] = {}
    for dom in sorted(by_domain.keys()):
        items = sorted(by_domain[dom], key=lambda x: x[0])
        if len(items) == 1:
            split_map[items[0][0]] = "train"
            continue
        rng.shuffle(items)
        total_w = sum(w for _, w in items)
        target_val = max(1, int(round(total_w * val_ratio)))
        val_w = 0
        val_gids: set[str] = set()
        for gid, w in items:
            if len(val_gids) >= len(items) - 1:
                break
            if val_w == 0 and w <= int(0.65 * total_w):
                val_gids.add(gid)
                val_w += w
            elif val_w < target_val and (val_w + w) <= max(target_val + int(0.10 * total_w), int(0.45 * total_w)):
                val_gids.add(gid)
                val_w += w
        if not val_gids:
            val_gids.add(min(items, key=lambda x: x[1])[0])
        for gid, _ in items:
            split_map[gid] = "val" if gid in val_gids else "train"
    return split_map


def _load_clip_pass_c_conf(work_dir: Path) -> tuple[dict[int, np.ndarray], dict[int, dict[str, list[float]]]]:
    """Load optional Pass C confidence signals (v3 or v4 cache) to guard positive jersey harvesting."""
    probs_by_tid: dict[int, np.ndarray] = {}
    ocr_by_tid: dict[int, dict[str, list[float]]] = {}
    for fname in ("pass_c_feats_ckpt.pkl",):
        p = work_dir / fname
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    ck = pickle.load(f)
                if isinstance(ck, dict):
                    probs_by_tid = ck.get("probs_by_track", {}) or {}
                    ocr_by_tid = ck.get("ocr_by_track", {}) or {}
            except Exception:
                pass
    return probs_by_tid, ocr_by_tid


def _nearest_shot_group(clip: str, fi: int, shots: list[tuple[int, int]], fps: float) -> str:
    """Map frame `fi` to a strictly disjoint shot/offshot group ID."""
    s_idx = locate_shot_for_frame(fi, shots)
    if s_idx >= 0:
        return f"clip:{clip}:shot_{s_idx:03d}"
    bucket = int(fi // max(1, int(round(fps * 15.0))))
    return f"clip:{clip}:off_{bucket:03d}"


def plan_jersey_dataset(bundles: list[dict], args: argparse.Namespace) -> tuple[list[dict], dict]:
    """Plan calibrated multi-view jersey dataset (`jersey_reader_ds`) with ZERO manual labeling & ZERO leakage.

    Combines:
      1. Real E-BARD torso tracklets from `obj/minimap_vision/ebard_pose_partial.zip`, strictly excluding
         game `0022400657` (`wasdal_seg`).
      2. High-confidence positive torso tracklets from local cached ClipBundles (`crop_shards`, excluding
         `wasdal_seg`).
      3. Abundant real broadcast hard negatives (`label=""`): unlabeled/blurry/side-view tracks,
         occluded/non-pose/small crops, off-court/referee/bench crops, and pure wood-floor patches.
    """
    rng = random.Random(args.seed + 307)
    records: list[dict] = []
    max_views = max(4, int(args.jersey_views_per_tracklet))
    neg_bag_k = min(8, max_views)

    # ------------------------------------------------------------------
    # Source 1: Real E-BARD torso tracklets (strictly excluding 0022400657)
    # ------------------------------------------------------------------
    ebard_zip = args.ebard_zip if args.ebard_zip.is_absolute() else (PROJECT / args.ebard_zip)
    ebard_skipped_excluded = 0
    ebard_games: set[str] = set()
    if ebard_zip.is_file():
        with zipfile.ZipFile(ebard_zip, "r") as zf:
            members = set(zf.namelist())
            row_idx = 0
            for part in ("train", "val", "test"):
                mname = f"{part}_cropped_frames_multi_image.json"
                if mname not in members:
                    continue
                rows = json.loads(zf.read(mname))
                for row in rows:
                    imgs_raw = row.get("image") or []
                    if not imgs_raw:
                        continue
                    first_img = str(imgs_raw[0])
                    m = re.search(r"-(\d{10})_", first_img)
                    if m is None:
                        continue
                    game = m.group(1)
                    if game in EXCLUDED_EBARD_GAMES or "wasdal" in first_img.lower():
                        ebard_skipped_excluded += 1
                        continue
                    lbl_raw = str(row["conversations"][-1]["value"]).strip().lower()
                    if lbl_raw == "nan":
                        lbl = ""
                    else:
                        lbl = lbl_raw
                    if lbl not in JERSEY_LABEL_TO_IDX:
                        continue
                    valid_members = []
                    for loc in imgs_raw:
                        member = "annotated_crop/" + str(loc).split("annotated_crop/", 1)[-1]
                        if member in members:
                            valid_members.append(member)
                    if len(valid_members) < 4:
                        continue
                    if len(valid_members) > max_views:
                        idxs = np.linspace(0, len(valid_members) - 1, max_views).round().astype(int)
                        valid_members = [valid_members[int(i)] for i in idxs]
                    ebard_games.add(game)
                    tid_tag = f"eb_{game}_{row_idx:05d}"
                    row_idx += 1
                    is_blank = (lbl == "")
                    records.append({
                        "tracklet_id": tid_tag,
                        "source": "ebard",
                        "clip": f"ebard_{game}",
                        "arena_id": f"ebard_{game}",
                        "game": game,
                        "group_id": f"ebard:{game}",
                        "label": lbl,
                        "label_idx": int(JERSEY_LABEL_TO_IDX[lbl]),
                        "sample_type": "ebard_blank" if is_blank else "ebard_pos",
                        "n_views_planned": len(valid_members),
                        "view_paths": [f"crops/ebard/{game}/{tid_tag}/v{vi:02d}.jpg" for vi in range(len(valid_members))],
                        "view_legibility": [0.0 if is_blank else 1.0] * len(valid_members),
                        "_ebard_members": valid_members,
                        "_frames": [],
                    })
    else:
        print(f"  [WARN] E-BARD archive not found at {ebard_zip}; exporting cached-clip jersey data only.", flush=True)

    # ------------------------------------------------------------------
    # Source 2: Cached ClipBundles (positives + real broadcast hard negatives)
    # ------------------------------------------------------------------
    clips_skipped_excluded: list[str] = []
    for b in bundles:
        clip = b["clip"]
        arena_id = b.get("arena_id") or infer_arena_id(clip)
        if is_excluded_clip(clip) or is_forbidden_test_arena(arena_id):
            clips_skipped_excluded.append(clip)
            continue
        cache_dir = CACHE_ROOT / clip
        work_dir = CLIP_WORK_ROOT / clip
        shard_dir = work_dir / "crop_shards"
        pass_a_path = work_dir / "pass_a_ckpt.pkl"
        tracks_path = cache_dir / "tracks.bvbin"
        ent_path = cache_dir / "entities.bvbin"
        if not (shard_dir.is_dir() and pass_a_path.is_file() and tracks_path.is_file() and ent_path.is_file()):
            print(f"  [SKIP jersey clip] '{clip}': missing crop_shards / pass_a_ckpt / tracks / entities", flush=True)
            continue

        reader: ClipFrameReader = b["reader"]
        fps = reader.fps
        shots = b["shots"]
        trks_full = load_tracks_bvbin_full(tracks_path)
        identities = load_entities_identities(ent_path)
        probs_by_tid, ocr_by_tid = _load_clip_pass_c_conf(work_dir)
        with open(pass_a_path, "rb") as f:
            ck_a = pickle.load(f)
        det_by_frame = ck_a.get("det_by_frame", {})

        # Map tid -> list of (f0, f1, team, jersey_str)
        id_intervals_by_tid: dict[int, list[tuple[int, int, int, str]]] = defaultdict(list)
        for tid, f0, f1, team, jstr in identities:
            if jstr in JERSEY_LABEL_TO_IDX and jstr != "":
                id_intervals_by_tid[tid].append((f0, f1, team, jstr))

        pos_buckets: dict[tuple[int, int, int, int, str], list[dict]] = defaultdict(list)
        unlabeled_by_group: dict[str, list[dict]] = defaultdict(list)
        occluded_by_group: dict[str, list[dict]] = defaultdict(list)
        offcourt_by_group: dict[str, list[dict]] = defaultdict(list)

        for fi, plist in det_by_frame.items():
            fi_int = int(fi)
            if is_excluded_frame(clip, fi_int):
                continue
            trows = trks_full.get(fi_int, ())
            n_det = len(plist)
            boxes = [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in plist]
            gid = _nearest_shot_group(clip, fi_int, shots, fps)

            for di, rec in enumerate(plist):
                crop_ref = rec[8] if len(rec) > 8 else None
                if crop_ref is None:
                    continue
                sh_id, idx_in, is_pose = int(crop_ref[0]), int(crop_ref[1]), int(crop_ref[2])
                box = boxes[di]
                bh = float(box[3])

                max_other_iou = 0.0
                for dj in range(n_det):
                    if dj != di:
                        iou = box_iou_xywh(box, boxes[dj])
                        if iou > max_other_iou:
                            max_other_iou = iou

                best_tid = None
                best_iou = 0.0
                for tid, tbx, tby, tbw, tbh, _, _, _ in trows:
                    iou = box_iou_xywh(box, (tbx, tby, tbw, tbh))
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = tid

                item = {
                    "fi": fi_int,
                    "sh_id": sh_id,
                    "idx_in": idx_in,
                    "is_pose": is_pose,
                    "bh": bh,
                    "max_other_iou": max_other_iou,
                }

                if best_tid is None or best_iou < 0.45:
                    offcourt_by_group[gid].append(item)
                    continue

                matched_iv = None
                for iv in id_intervals_by_tid.get(best_tid, ()):
                    if iv[0] <= fi_int <= iv[1]:
                        matched_iv = iv
                        break

                if matched_iv is None:
                    unlabeled_by_group[gid].append(item)
                else:
                    # Occluded, non-pose, or very small crops from even labeled tracks are real hard negatives!
                    if max_other_iou >= 0.22 or bh < 42.0 or (is_pose == 0 and bh < 56.0):
                        occluded_by_group[gid].append(item)
                    else:
                        key = (best_tid, matched_iv[0], matched_iv[1], matched_iv[2], matched_iv[3])
                        pos_buckets[key].append(item)

        # 2a. Filter & select high-confidence positive tracklets
        clip_pos_cands: list[tuple[tuple[int, int, int, int, str], list[dict], float]] = []
        for key, items in sorted(pos_buckets.items()):
            tid, f0, f1, team, jstr = key
            if len(items) < 4:
                continue
            li = JERSEY_LABEL_TO_IDX[jstr]
            cnn_p = float(probs_by_tid[tid][li]) if (tid in probs_by_tid and li < len(probs_by_tid[tid])) else None
            ocr_hits = ocr_by_tid.get(tid, {}).get(jstr, [])
            ocr_max = max(ocr_hits) if ocr_hits else 0.0
            n_pose = sum(1 for it in items if it["is_pose"] == 1)
            med_bh = float(np.median([it["bh"] for it in items]))
            dur_s = float(f1 - f0 + 1) / max(fps, 1.0)

            high_conf = False
            conf_score = 0.0
            if cnn_p is not None:
                if cnn_p >= args.min_jersey_conf or (ocr_max >= 0.72 and cnn_p >= 0.35) or (len(ocr_hits) >= 2 and ocr_max >= 0.75):
                    high_conf = True
                    conf_score = max(cnn_p, ocr_max)
            else:
                # Fallback when v4 segment cache replaces legacy v3 cache: require strong clean duration & pose views
                if dur_s >= 1.5 and n_pose >= 6 and med_bh >= 50.0:
                    high_conf = True
                    conf_score = 0.75
            if not high_conf:
                continue

            # Rank candidate views by pose + low occlusion + large bbox height; keep up to 24 for visual rerank
            ranked = sorted(
                items,
                key=lambda it: (it["is_pose"], -it["max_other_iou"], it["bh"]),
                reverse=True,
            )[: min(24, max(max_views, 16))]
            clip_pos_cands.append((key, ranked, conf_score))

        if len(clip_pos_cands) > args.max_jersey_clip_pos:
            clip_pos_cands.sort(key=lambda x: (x[2], len(x[1])), reverse=True)
            clip_pos_cands = clip_pos_cands[: args.max_jersey_clip_pos]

        for idx_p, (key, cand_items, conf_score) in enumerate(clip_pos_cands):
            tid, f0, f1, team, jstr = key
            mid_f = (f0 + f1) // 2
            gid = _nearest_shot_group(clip, mid_f, shots, fps)
            same_gid_items = [it for it in cand_items if _nearest_shot_group(clip, it["fi"], shots, fps) == gid]
            if len(same_gid_items) < 4:
                continue
            cand_items = same_gid_items
            tid_tag = f"cp_{clip}_t{tid:04d}_{f0:06d}_{idx_p:03d}"
            n_plan = min(max_views, len(cand_items))
            pos_frames = sorted({it["fi"] for it in cand_items})
            records.append({
                "tracklet_id": tid_tag,
                "source": "clip_pos",
                "clip": clip,
                "arena_id": arena_id,
                "game": clip,
                "team": int(team),
                "tid": int(tid),
                "conf": round(float(conf_score), 4),
                "group_id": gid,
                "shot_id": gid,
                "label": jstr,
                "label_idx": int(JERSEY_LABEL_TO_IDX[jstr]),
                "sample_type": "clip_pos",
                "n_views_planned": n_plan,
                "view_paths": [f"crops/{clip}/pos/{tid_tag}/v{vi:02d}.jpg" for vi in range(n_plan)],
                "view_legibility": [0.9] * n_plan,
                "frame_indices": pos_frames,
                "_shard_items": cand_items,
                "_frames": pos_frames,
            })

        # 2b. Abundant REAL broadcast hard negatives (bags of `neg_bag_k` views within each shot!)
        def _pack_neg_bags(by_group: dict[str, list[dict]], stype: str, cap: int) -> list[dict]:
            bags: list[dict] = []
            for gid in sorted(by_group.keys()):
                pool = list(by_group[gid])
                if len(pool) < 4:
                    continue
                rng.shuffle(pool)
                for bi in range(0, len(pool) - 3, neg_bag_k):
                    chunk = pool[bi: bi + neg_bag_k]
                    if len(chunk) < 4:
                        continue
                    tag = f"cn_{clip}_{stype}_{len(bags):04d}"
                    chunk_frames = sorted({it["fi"] for it in chunk})
                    bags.append({
                        "tracklet_id": tag,
                        "source": "clip_hard_neg",
                        "clip": clip,
                        "arena_id": arena_id,
                        "game": clip,
                        "group_id": gid,
                        "shot_id": gid,
                        "label": "",
                        "label_idx": 0,
                        "sample_type": stype,
                        "n_views_planned": len(chunk),
                        "view_paths": [f"crops/{clip}/{stype}/{tag}/v{vi:02d}.jpg" for vi in range(len(chunk))],
                        "view_legibility": [0.0] * len(chunk),
                        "frame_indices": chunk_frames,
                        "_shard_items": chunk,
                        "_frames": chunk_frames,
                    })
            if len(bags) > cap:
                rng.shuffle(bags)
                bags = bags[:cap]
            return bags

        cap_unlab = max(20, int(round(args.max_jersey_hard_neg * 0.40)))
        cap_occl = max(20, int(round(args.max_jersey_hard_neg * 0.25)))
        cap_offc = max(15, int(round(args.max_jersey_hard_neg * 0.20)))
        cap_floor = max(15, int(round(args.max_jersey_hard_neg * 0.15)))

        records.extend(_pack_neg_bags(unlabeled_by_group, "neg_unlabeled", cap_unlab))
        records.extend(_pack_neg_bags(occluded_by_group, "neg_occluded_small", cap_occl))
        records.extend(_pack_neg_bags(offcourt_by_group, "neg_offcourt", cap_offc))

        # 2c. Pure hardwood wood-floor / background negative bags sampled directly from broadcast shots
        floor_bags: list[dict] = []
        for s_idx, (s_lo, s_hi) in enumerate(shots):
            gid = f"clip:{clip}:shot_{s_idx:03d}"
            # Pick 2-4 well-spaced keyframes per shot for pure floor/sideline 96x96 patches
            kfs = [
                f for f in range(s_lo, min(s_hi + 1, reader.frame_count), max(8, int(round(fps * 1.5))))
                if reader.is_keyframe(f) and not is_excluded_frame(clip, f)
            ]
            if not kfs:
                continue
            pick_kfs = kfs if len(kfs) <= 4 else [kfs[int(i)] for i in np.linspace(0, len(kfs) - 1, 4).round().astype(int)]
            for fi_f in pick_kfs:
                tag = f"cf_{clip}_s{s_idx:03d}_f{fi_f:06d}"
                floor_bags.append({
                    "tracklet_id": tag,
                    "source": "clip_floor_neg",
                    "clip": clip,
                    "arena_id": arena_id,
                    "game": clip,
                    "group_id": gid,
                    "shot_id": gid,
                    "label": "",
                    "label_idx": 0,
                    "sample_type": "neg_wood_floor",
                    "n_views_planned": neg_bag_k,
                    "view_paths": [f"crops/{clip}/neg_wood_floor/{tag}/v{vi:02d}.jpg" for vi in range(neg_bag_k)],
                    "view_legibility": [0.0] * neg_bag_k,
                    "frame_indices": [int(fi_f)],
                    "_floor_frame": int(fi_f),
                    "_floor_boxes": [(tbx, tby, tbw, tbh) for (_, tbx, tby, tbw, tbh, _, _, _) in trks_full.get(int(fi_f), ())],
                    "_frames": [int(fi_f)],
                })
        if len(floor_bags) > cap_floor:
            rng.shuffle(floor_bags)
            floor_bags = floor_bags[:cap_floor]
        records.extend(floor_bags)

    if not records:
        return [], {"total_tracklets": 0}

    # Strict game/arena/shot-level train/val split (zero game leakage, zero arena/shot/frame leakage!)
    ebard_rows = [r for r in records if r["source"] == "ebard"]
    clip_rows = [r for r in records if r["source"] != "ebard"]

    if ebard_rows:
        eb_weights: dict[str, int] = defaultdict(int)
        for rec in ebard_rows:
            eb_weights[rec["group_id"]] += 1
        eb_split_map = assign_jersey_group_splits(eb_weights, args.val_ratio, args.seed + 53)
        for rec in ebard_rows:
            rec["split"] = eb_split_map[rec["group_id"]]

    clip_split_mode = "shot"
    if clip_rows:
        req_split_mode = getattr(args, "split_mode", "auto")
        req_val_arenas = getattr(args, "val_arenas", None) or []
        clip_arenas = sorted({r["arena_id"] for r in clip_rows})
        want_arena_split = (
            (req_split_mode == "arena" and len(clip_arenas) >= 2)
            or (bool(req_val_arenas) and len(clip_arenas) >= 2)
            or (req_split_mode == "auto" and len(clip_arenas) >= 3)
        )
        if want_arena_split:
            # P1-18: Route cached-clip jersey rows through _apply_dataset_splits() for strict arena-disjoint splitting!
            clip_split_mode = _apply_dataset_splits(clip_rows, args, seed_offset=53)
        else:
            clip_weights: dict[str, int] = defaultdict(int)
            for rec in clip_rows:
                clip_weights[rec["group_id"]] += 1
            clip_split_map = assign_jersey_group_splits(clip_weights, args.val_ratio, args.seed + 53)
            for rec in clip_rows:
                rec["split"] = clip_split_map[rec["group_id"]]
            clip_split_mode = "shot"

    # STRICT ZERO-LEAKAGE ASSERTIONS
    assert all(r["game"] not in EXCLUDED_EBARD_GAMES for r in records), "Data leakage: excluded E-BARD game present!"
    assert all(not is_excluded_clip(r["clip"]) for r in records), "Data leakage: excluded clip wasdal_seg present!"
    assert all(not is_forbidden_test_arena(r.get("arena_id", "")) for r in records), "Data leakage: forbidden test arena present in jersey_reader_ds!"
    assert all(
        not is_excluded_frame(r["clip"], f) for r in clip_rows for f in r["_frames"]
    ), f"Data leakage: {WASDAL_SEG_PARENT_CLIP} frame inside {WASDAL_SEG_EXCLUDED_WINDOW} present in jersey_reader_ds!"
    tr_groups = {r["group_id"] for r in records if r["split"] == "train"}
    va_groups = {r["group_id"] for r in records if r["split"] == "val"}
    assert tr_groups.isdisjoint(va_groups), "Group/game/shot leakage detected in jersey_reader_ds!"
    tr_ebard_games = {r["game"] for r in records if r["split"] == "train" and r["source"] == "ebard"}
    va_ebard_games = {r["game"] for r in records if r["split"] == "val" and r["source"] == "ebard"}
    assert tr_ebard_games.isdisjoint(va_ebard_games), "E-BARD game leakage detected in jersey_reader_ds!"
    tr_clip_arenas = {r["arena_id"] for r in clip_rows if r["split"] == "train"}
    va_clip_arenas = {r["arena_id"] for r in clip_rows if r["split"] == "val"}
    if clip_split_mode == "arena":
        assert tr_clip_arenas.isdisjoint(va_clip_arenas), f"Arena leakage detected in jersey_reader_ds: {tr_clip_arenas & va_clip_arenas}"
    tr_clip_frames = {(r["clip"], f) for r in records if r["split"] == "train" and r["source"] != "ebard" for f in r["_frames"]}
    va_clip_frames = {(r["clip"], f) for r in records if r["split"] == "val" and r["source"] != "ebard" for f in r["_frames"]}
    assert tr_clip_frames.isdisjoint(va_clip_frames), "Clip frame leakage detected in jersey_reader_ds!"

    total_views = sum(int(r["n_views_planned"]) for r in records)
    sample_types = ("ebard_pos", "ebard_blank", "clip_pos", "neg_unlabeled", "neg_occluded_small", "neg_offcourt", "neg_wood_floor")
    summary = {
        "jersey_size": JERSEY_SIZE,
        "num_classes": len(JERSEY_LABELS),
        "labels": JERSEY_LABELS,
        "split_mode": clip_split_mode,
        "excluded_ebard_games": sorted(EXCLUDED_EBARD_GAMES),
        "excluded_clips": sorted(EXCLUDED_JERSEY_CLIPS),
        "wasdal_seg_excluded_window": list(WASDAL_SEG_EXCLUDED_WINDOW),
        "forbidden_test_arenas": sorted(FORBIDDEN_TEST_ARENAS),
        "train_arenas": sorted(tr_clip_arenas),
        "val_arenas": sorted(va_clip_arenas),
        "ebard_rows_skipped_excluded": int(ebard_skipped_excluded),
        "clips_skipped_excluded": sorted(set(clips_skipped_excluded)),
        "ebard_games_total": len(ebard_games),
        "ebard_games_train": len(tr_ebard_games),
        "ebard_games_val": len(va_ebard_games),
        "total_tracklets": len(records),
        "total_views_planned": total_views,
        "train_tracklets": sum(1 for r in records if r["split"] == "train"),
        "val_tracklets": sum(1 for r in records if r["split"] == "val"),
        "train_groups": len(tr_groups),
        "val_groups": len(va_groups),
        "positive_tracklets": sum(1 for r in records if r["label_idx"] != 0),
        "blank_hard_neg_tracklets": sum(1 for r in records if r["label_idx"] == 0),
        "unique_positive_labels": len({r["label"] for r in records if r["label"] != ""}),
        "by_type": {
            st: {
                "train": sum(1 for r in records if r["split"] == "train" and r["sample_type"] == st),
                "val": sum(1 for r in records if r["split"] == "val" and r["sample_type"] == st),
            }
            for st in sample_types
        },
        "by_clip": {
            c: {
                "train": sum(1 for r in records if r["split"] == "train" and r["clip"] == c),
                "val": sum(1 for r in records if r["split"] == "val" and r["clip"] == c),
            }
            for c in sorted({r["clip"] for r in records if r["source"] != "ebard"})
        },
        "est_zip_mb": round(total_views * 0.0033, 1),
    }
    return records, summary


def _save_rgb_96_jpeg(rgb: np.ndarray, dst: Path, quality: int) -> None:
    """Resize RGB uint8 crop to 96x96 and encode as JPEG."""
    if rgb.shape[0] != JERSEY_SIZE or rgb.shape[1] != JERSEY_SIZE:
        interp = cv2.INTER_AREA if (rgb.shape[0] >= JERSEY_SIZE and rgb.shape[1] >= JERSEY_SIZE) else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (JERSEY_SIZE, JERSEY_SIZE), interpolation=interp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for {dst}")
    dst.write_bytes(enc.tobytes())


def materialize_jersey_dataset(
    records: list[dict],
    summary: dict,
    bundles_by_clip: dict[str, dict],
    args: argparse.Namespace,
    out_root: Path,
) -> None:
    """Write `jersey_reader_ds/` (96x96 RGB JPEGs + train/val JSONL + meta.json + ZIP)."""
    ds_dir = out_root / "jersey_reader_ds"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    max_views = max(4, int(args.jersey_views_per_tracklet))
    quality = int(args.jpeg_quality)
    final_rows: list[dict] = []

    # 1. Materialize E-BARD RGB torso crops
    ebard_recs = [r for r in records if r["source"] == "ebard"]
    ebard_zip = args.ebard_zip if args.ebard_zip.is_absolute() else (PROJECT / args.ebard_zip)
    if ebard_recs and ebard_zip.is_file():
        n_eb_imgs = 0
        with zipfile.ZipFile(ebard_zip, "r") as zf:
            for ri, rec in enumerate(ebard_recs):
                saved_paths = []
                saved_legs = []
                is_blank = (rec["label_idx"] == 0)
                for vi, member in enumerate(rec["_ebard_members"]):
                    raw = np.frombuffer(zf.read(member), dtype=np.uint8)
                    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rel = f"crops/ebard/{rec['game']}/{rec['tracklet_id']}/v{len(saved_paths):02d}.jpg"
                    _save_rgb_96_jpeg(rgb, ds_dir / rel, quality)
                    saved_paths.append(rel)
                    saved_legs.append(0.0 if is_blank else 1.0)
                    n_eb_imgs += 1
                if len(saved_paths) >= 4:
                    row = {k: v for k, v in rec.items() if not k.startswith("_")}
                    row["view_paths"] = saved_paths
                    row["view_legibility"] = saved_legs
                    row["n_views"] = len(saved_paths)
                    final_rows.append(row)
                if (ri + 1) % 200 == 0 or (ri + 1) == len(ebard_recs):
                    print(
                        f"  [jersey_reader_ds] E-BARD {ri + 1}/{len(ebard_recs)} tracklets ({n_eb_imgs} RGB crops, "
                        f"{time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

    # 2. Materialize cached-clip shard crops sequentially per (clip, sh_id)
    shard_recs = [r for r in records if r["source"] in ("clip_pos", "clip_hard_neg")]
    recs_by_clip: dict[str, list[dict]] = defaultdict(list)
    for r in shard_recs:
        recs_by_clip[r["clip"]].append(r)

    extra_blur_floor_by_group: dict[tuple[str, str, str, str], list[np.ndarray]] = defaultdict(list)
    for clip, crecs in recs_by_clip.items():
        shard_dir = CLIP_WORK_ROOT / clip / "crop_shards"
        b_clip = bundles_by_clip.get(clip)
        clip_arena = b_clip.get("arena_id", infer_arena_id(clip)) if b_clip else infer_arena_id(clip)
        floor_palette_lab = None
        if b_clip is not None:
            floor_palette_lab = estimate_clip_floor_palette_lab(
                b_clip["reader"], b_clip["trusted_h"], b_clip.get("player_boxes", {}), b_clip["spec"], seed=args.seed
            )
        # Gather all needed (sh_id, idx_in) once per shard
        needed_by_shard: dict[int, set[int]] = defaultdict(set)
        for rec in crecs:
            for it in rec["_shard_items"]:
                needed_by_shard[int(it["sh_id"])].add(int(it["idx_in"]))

        decoded: dict[tuple[int, int], np.ndarray] = {}
        for sh_id in sorted(needed_by_shard.keys()):
            sp = shard_dir / f"shard_{sh_id:04d}.pkl"
            if not sp.is_file():
                continue
            with open(sp, "rb") as sf:
                sd = pickle.load(sf)
            torsos = sd.get("torsos", [])
            for idx_in in sorted(needed_by_shard[sh_id]):
                if 0 <= idx_in < len(torsos):
                    bgr = cv2.imdecode(np.frombuffer(torsos[idx_in], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        decoded[(sh_id, idx_in)] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        n_clip_imgs = 0
        for rec in crecs:
            is_pos = (rec["source"] == "clip_pos")
            scored = []
            for it in rec["_shard_items"]:
                rgb = decoded.get((int(it["sh_id"]), int(it["idx_in"])))
                if rgb is None:
                    continue
                sharp, ffrac = score_torso_crop_quality(rgb, floor_palette_lab=floor_palette_lab)
                if is_pos:
                    if ffrac >= 0.45 or sharp < 12.0:
                        # Harvest rejected floor/ultra-blurry crops as real hard negatives in SAME split!
                        extra_blur_floor_by_group[(clip, clip_arena, rec["group_id"], rec["split"])].append(rgb)
                        continue
                    q_val = sharp * (1.0 - 0.8 * ffrac) * (1.15 if it["is_pose"] == 1 else 0.85)
                    leg_est = float(np.clip(0.65 + 0.35 * min(sharp / 180.0, 1.0) * (1.0 - ffrac), 0.65, 1.0))
                    scored.append((q_val, leg_est, rgb))
                else:
                    scored.append((0.0, 0.0, rgb))
            if is_pos:
                scored.sort(key=lambda x: x[0], reverse=True)
                scored = scored[:max_views]
            if len(scored) < 4:
                continue
            sub_dir = "pos" if is_pos else rec["sample_type"]
            saved_paths, saved_legs = [], []
            for vi, (_, leg_est, rgb) in enumerate(scored):
                rel = f"crops/{clip}/{sub_dir}/{rec['tracklet_id']}/v{vi:02d}.jpg"
                _save_rgb_96_jpeg(rgb, ds_dir / rel, quality)
                saved_paths.append(rel)
                saved_legs.append(round(float(leg_est), 3))
                n_clip_imgs += 1
            row = {k: v for k, v in rec.items() if not k.startswith("_")}
            row["view_paths"] = saved_paths
            row["view_legibility"] = saved_legs
            row["n_views"] = len(saved_paths)
            final_rows.append(row)
        print(f"  [jersey_reader_ds] Clip '{clip}': encoded {n_clip_imgs} shard torso crops ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Pack visually rejected floor/blurry positive crops into extra hard-negative bags (same split/group!)
    neg_bag_k = min(8, max_views)
    n_extra_blur = 0
    for (clip, clip_arena, gid, split), imgs in sorted(extra_blur_floor_by_group.items()):
        for bi in range(0, len(imgs) - 3, neg_bag_k):
            chunk = imgs[bi: bi + neg_bag_k]
            if len(chunk) < 4:
                continue
            tag = f"cb_{clip}_blurfloor_{n_extra_blur:04d}"
            n_extra_blur += 1
            saved_paths = []
            for vi, rgb in enumerate(chunk):
                rel = f"crops/{clip}/neg_blur_floor/{tag}/v{vi:02d}.jpg"
                _save_rgb_96_jpeg(rgb, ds_dir / rel, quality)
                saved_paths.append(rel)
            final_rows.append({
                "tracklet_id": tag,
                "source": "clip_hard_neg",
                "clip": clip,
                "arena_id": clip_arena,
                "game": clip,
                "group_id": gid,
                "label": "",
                "label_idx": 0,
                "sample_type": "neg_blur_floor",
                "n_views": len(saved_paths),
                "view_paths": saved_paths,
                "view_legibility": [0.0] * len(saved_paths),
                "split": split,
            })

    # 3. Materialize pure hardwood floor / background patches from broadcast frames
    floor_recs = [r for r in records if r["source"] == "clip_floor_neg"]
    rng_fl = random.Random(args.seed + 909)
    for rec in floor_recs:
        clip = rec["clip"]
        if clip not in bundles_by_clip:
            continue
        reader: ClipFrameReader = bundles_by_clip[clip]["reader"]
        rgb_frame = reader.read_rgb(int(rec["_floor_frame"]))
        fh, fw = rgb_frame.shape[:2]
        pboxes = rec["_floor_boxes"]
        saved_paths = []
        tries = 0
        while len(saved_paths) < int(rec["n_views_planned"]) and tries < 80:
            tries += 1
            side = rng_fl.randint(56, 128)
            x0 = rng_fl.randint(0, max(0, fw - side))
            y0 = rng_fl.randint(int(0.18 * fh), max(int(0.18 * fh), fh - side))
            cand_box = (float(x0), float(y0), float(side), float(side))
            if any(box_iou_xywh(cand_box, pb) > 0.02 for pb in pboxes):
                continue
            patch = rgb_frame[y0:y0 + side, x0:x0 + side]
            rel = f"crops/{clip}/neg_wood_floor/{rec['tracklet_id']}/v{len(saved_paths):02d}.jpg"
            _save_rgb_96_jpeg(patch, ds_dir / rel, quality)
            saved_paths.append(rel)
        if len(saved_paths) >= 4:
            row = {k: v for k, v in rec.items() if not k.startswith("_")}
            row["view_paths"] = saved_paths
            row["view_legibility"] = [0.0] * len(saved_paths)
            row["n_views"] = len(saved_paths)
            final_rows.append(row)

    # Final strict zero-leakage assertion on materialized rows
    tr_g = {r["group_id"] for r in final_rows if r["split"] == "train"}
    va_g = {r["group_id"] for r in final_rows if r["split"] == "val"}
    assert tr_g.isdisjoint(va_g), "Group leakage after jersey materialization!"
    if summary.get("split_mode") == "arena":
        tr_ca = {r["arena_id"] for r in final_rows if r["split"] == "train" and r["source"] != "ebard"}
        va_ca = {r["arena_id"] for r in final_rows if r["split"] == "val" and r["source"] != "ebard"}
        assert tr_ca.isdisjoint(va_ca), f"Arena leakage after jersey materialization: {tr_ca & va_ca}"
    tr_p = {p for r in final_rows if r["split"] == "train" for p in r["view_paths"]}
    va_p = {p for r in final_rows if r["split"] == "val" for p in r["view_paths"]}
    assert tr_p.isdisjoint(va_p), "Crop path leakage after jersey materialization!"

    train_rows = [{k: v for k, v in r.items() if k not in ("split", "n_views_planned")} for r in final_rows if r["split"] == "train"]
    val_rows = [{k: v for k, v in r.items() if k not in ("split", "n_views_planned")} for r in final_rows if r["split"] == "val"]
    write_jsonl(ds_dir / "train.jsonl", train_rows)
    write_jsonl(ds_dir / "val.jsonl", val_rows)

    mat_summary = dict(summary)
    mat_summary["materialized_train_tracklets"] = len(train_rows)
    mat_summary["materialized_val_tracklets"] = len(val_rows)
    mat_summary["materialized_total_views"] = sum(int(r["n_views"]) for r in final_rows)
    mat_summary["materialized_extra_blur_floor_bags"] = n_extra_blur
    (ds_dir / "meta.json").write_text(json.dumps(mat_summary, indent=2), encoding="utf-8")
    print(
        f"  [jersey_reader_ds] Wrote {len(train_rows)} train + {len(val_rows)} val tracklets "
        f"({mat_summary['materialized_total_views']} total 96x96 RGB crops) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    if args.make_zip:
        zp = out_root / "jersey_reader_ds.zip"
        mb = zip_directory(ds_dir, zp)
        print(f"  [jersey_reader_ds] packaged {zp} ({mb:.1f} MiB)", flush=True)


def run_dry_run_spot_checks(
    bundles: list[dict],
    ball_recs: list[dict],
    court_recs: list[dict],
    jersey_recs: list[dict] | None = None,
    ebard_zip: Path | None = None,
) -> None:
    """Read-only spot check: decode real frames/crops and verify resize, letterbox, quality, and labels."""
    by_clip = {b["clip"]: b for b in bundles}
    for clip, b in by_clip.items():
        reader: ClipFrameReader = b["reader"]
        sample_ball = next((r for r in ball_recs if r["clip"] == clip and r["has_ball"] == 1), None)
        if sample_ball is not None:
            for t in sample_ball["triplet"]:
                rgb = reader.read_rgb(t)
                assert rgb.shape == (reader.h, reader.w, 3) and rgb.dtype == np.uint8
                res = cv2.resize(rgb, (BALL_W, BALL_H), interpolation=cv2.INTER_AREA)
                assert res.shape == (BALL_H, BALL_W, 3)
            bx, by = sample_ball["ball_xy"]
            assert 0.0 <= bx <= BALL_W and 0.0 <= by <= BALL_H
        sample_court = next((r for r in court_recs if r["clip"] == clip and r["is_broadcast"] == 1), None)
        if sample_court is not None:
            rgb = reader.read_rgb(sample_court["frame_idx"])
            canvas, *_ = letterbox_rgb(rgb, KP_W, KP_H)
            assert canvas.shape == (KP_H, KP_W, 3)
            assert sum(sample_court["vis"]) >= 5
            assert len(sample_court["kps_896"]) == 33 and len(sample_court["vis"]) == 33
        print(
            f"  [DRY-RUN SPOT-CHECK OK] {clip}: mode={reader.mode} {reader.w}x{reader.h}@{reader.fps:.2f}fps "
            f"ball_sample={'yes' if sample_ball else 'no'} court_sample={'yes' if sample_court else 'no'}",
            flush=True,
        )

    if jersey_recs:
        # Spot-check E-BARD RGB crop decode
        eb_sample = next((r for r in jersey_recs if r["source"] == "ebard" and r["label_idx"] != 0), None)
        if eb_sample is not None and ebard_zip is not None and ebard_zip.is_file():
            with zipfile.ZipFile(ebard_zip, "r") as zf:
                raw = np.frombuffer(zf.read(eb_sample["_ebard_members"][0]), dtype=np.uint8)
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                assert bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3
                rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (JERSEY_SIZE, JERSEY_SIZE))
                sharp, ffrac = score_torso_crop_quality(rgb)
                print(
                    f"  [DRY-RUN JERSEY E-BARD OK] game={eb_sample['game']} label='{eb_sample['label']}' "
                    f"raw_shape={bgr.shape} sharp={sharp:.1f} floor_frac={ffrac:.2f}",
                    flush=True,
                )
        # Spot-check one clip_pos shard crop and one clip_hard_neg shard crop
        for stype in ("clip_pos", "neg_unlabeled", "neg_offcourt"):
            cs = next((r for r in jersey_recs if r["sample_type"] == stype and r.get("_shard_items")), None)
            if cs is None:
                continue
            it = cs["_shard_items"][0]
            sp = CLIP_WORK_ROOT / cs["clip"] / "crop_shards" / f"shard_{int(it['sh_id']):04d}.pkl"
            with open(sp, "rb") as sf:
                sd = pickle.load(sf)
            bgr = cv2.imdecode(np.frombuffer(sd["torsos"][int(it["idx_in"])], dtype=np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None and bgr.shape == (JERSEY_SIZE, JERSEY_SIZE, 3)
            sharp, ffrac = score_torso_crop_quality(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            print(
                f"  [DRY-RUN JERSEY SHARD OK] clip={cs['clip']} type={stype} label='{cs['label']}' "
                f"shape={bgr.shape} sharp={sharp:.1f} floor_frac={ffrac:.2f}",
                flush=True,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export BasketVision training datasets from cached ClipBundles (v1/v2/v3).")
    ap.add_argument(
        "--clips", nargs="*", default=None,
        help=f"ClipBundle names under bin/data/cache/ (default: present subset of {list(DEFAULT_CLIPS)}; wasdal_seg always excluded)",
    )
    ap.add_argument("--all-clips", action="store_true", help="Auto-discover all non-selftest, non-excluded cached ClipBundles")
    ap.add_argument(
        "--task",
        choices=("all", "both", "ball", "court", "jersey"),
        default="all",
        help="Which dataset(s) to export ('all'=ball+court+jersey, 'both'=ball+court)",
    )
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "obj" / "colab_datasets", help="Output root directory")
    ap.add_argument("--val-ratio", type=float, default=0.18, help="Held-out arena/game/shot validation fraction (default: 0.18)")
    ap.add_argument(
        "--split-mode",
        choices=("auto", "arena", "shot"),
        default="auto",
        help="Train/val split strategy: 'auto' uses strict arena-disjoint when >=3 arenas (or --val-arenas), else shot-disjoint",
    )
    ap.add_argument("--val-arenas", nargs="*", default=None, help="Explicit arena IDs to hold out for validation (enforces arena-disjoint split)")
    ap.add_argument("--arena-map", type=Path, default=None, help="Optional JSON file mapping clip_name -> arena_id")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for arena/game/shot splitting")
    ap.add_argument("--frame-step", default="auto", choices=("auto", "1", "2", "3"), help="Temporal triplet frame step ('auto' exports step in {2,3} on 60fps)")
    ap.add_argument("--contiguous-neighbors", action="store_true", help="Also export step=1 adjacent neighbors (t-3..t+3) on 60fps ball samples")
    ap.add_argument("--min-ball-conf", type=float, default=0.42, help="Min detector confidence for positive ball labels")
    ap.add_argument("--ball-pos-stride", type=int, default=0, help="Frame stride between ball positives (0 = auto ~15Hz)")
    ap.add_argument("--max-ball-pos-per-clip", type=int, default=2400, help="Max positive ball triplets per clip (further scaled by global budget)")
    ap.add_argument("--max-total-ball-frames", type=int, default=45000, help="Global cap on unique 512x288 ball JPEG frames across all clips")
    ap.add_argument("--court-pos-stride", type=int, default=0, help="Frame stride between court samples (0 = auto ~2.5Hz)")
    ap.add_argument("--max-court-pos-per-clip", type=int, default=1600, help="Max broadcast court samples per clip (further scaled by global budget)")
    ap.add_argument("--max-total-court-frames", type=int, default=16000, help="Global cap on 896x512 court JPEG frames across all clips")
    ap.add_argument("--max-zip-gib", type=float, default=1.8, help="Target upper bound on per-dataset ZIP size in GiB (default: 1.8)")
    ap.add_argument("--max-calib-rms", type=float, default=6.0, help="Max calib.bvbin RMS (px) for court supervision")
    ap.add_argument("--ebard-zip", type=Path, default=DEFAULT_EBARD_ZIP, help="Path to E-BARD torso archive ZIP")
    ap.add_argument("--jersey-views-per-tracklet", type=int, default=16, help="Max views saved per jersey tracklet (default: 16)")
    ap.add_argument("--max-jersey-clip-pos", type=int, default=400, help="Max positive clip jersey tracklets per clip")
    ap.add_argument("--max-jersey-hard-neg", type=int, default=500, help="Max real broadcast hard-negative bags per clip")
    ap.add_argument("--min-jersey-conf", type=float, default=0.62, help="Min Pass C confidence for clip positive jersey tracklets")
    ap.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality for exported frames/crops (default: 85 for compact multi-arena ZIPs)")
    ap.add_argument("--zip", dest="make_zip", action="store_true", default=True, help="Create Google-Drive-ready ZIPs")
    ap.add_argument("--no-zip", dest="make_zip", action="store_false", help="Skip ZIP archive creation")
    ap.add_argument("--dry-run", action="store_true", help="Read-only plan, leakage assertions, and spot-check only")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    do_ball = args.task in ("all", "both", "ball")
    do_court = args.task in ("all", "both", "court")
    do_jersey = args.task in ("all", "jersey")

    arena_map: dict[str, str] = {}
    if args.arena_map is not None and args.arena_map.is_file():
        arena_map = json.loads(args.arena_map.read_text(encoding="utf-8-sig"))

    if args.all_clips:
        clip_names = sorted(
            d.name for d in CACHE_ROOT.iterdir()
            if d.is_dir() and not d.name.startswith("_selftest") and not is_excluded_clip(d.name) and (d / "meta.json").is_file()
        )
    elif args.clips:
        clip_names = list(args.clips)
    else:
        clip_names = [c for c in DEFAULT_CLIPS if (CACHE_ROOT / c / "meta.json").is_file()]
        if not clip_names and (CACHE_ROOT / "2025-01-27-was-vs-dal_18m" / "meta.json").is_file():
            clip_names = ["2025-01-27-was-vs-dal_18m"]

    if not clip_names and not do_jersey:
        print(f"[ERROR] No cached ClipBundles found under {CACHE_ROOT}", file=sys.stderr)
        return 1

    print(f"[Colab Export] Scanning clips: {clip_names} (task={args.task}, dry_run={args.dry_run}, Q={args.jpeg_quality})", flush=True)
    bundles = []
    for name in clip_names:
        b = load_clip_bundle(name, args, arena_map=arena_map)
        if b is not None:
            print(
                f"  [CLIP] {name} [arena={b['arena_id']}, {b['source_kind']}]: frames={b['reader'].frame_count} "
                f"trusted_H={len(b['trusted_h'])} shots={len(b['shots'])} cutaways={len(b['cutaway_runs'])} "
                f"verified_ball_obs={len(b['ball_pos_obs'])}",
                flush=True,
            )
            bundles.append(b)

    if not bundles and not do_jersey:
        print("[ERROR] No usable ClipBundles loaded.", file=sys.stderr)
        return 1

    bundles_by_clip = {b["clip"]: b for b in bundles}
    ball_recs, ball_summary = ([], {})
    court_recs, court_summary = ([], {})
    jersey_recs, jersey_summary = ([], {})
    ebard_zip = args.ebard_zip if args.ebard_zip.is_absolute() else (PROJECT / args.ebard_zip)

    try:
        if do_ball and bundles:
            ball_recs, ball_summary = plan_ball_dataset(bundles, args)
            print("\n=== Basketball 3-Frame Temporal Dataset (ball_temporal_ds) ===", flush=True)
            print(json.dumps(ball_summary, indent=2), flush=True)

        if do_court and bundles:
            court_recs, court_summary = plan_court_dataset(bundles, args)
            print("\n=== Multi-Arena Court Keypoint Dataset (court_kp_ds) ===", flush=True)
            print(json.dumps(court_summary, indent=2), flush=True)

        if do_jersey:
            jersey_recs, jersey_summary = plan_jersey_dataset(bundles, args)
            print("\n=== Calibrated Jersey Reader v4 Dataset (jersey_reader_ds) ===", flush=True)
            printable = {k: v for k, v in jersey_summary.items() if k != "labels"}
            print(json.dumps(printable, indent=2), flush=True)

        if args.dry_run:
            print("\n=== Running Read-Only Frame & Crop Spot-Checks ===", flush=True)
            run_dry_run_spot_checks(bundles, ball_recs, court_recs, jersey_recs, ebard_zip=ebard_zip)
            print(f"\n[DRY-RUN COMPLETE] Zero files written. Elapsed: {time.perf_counter() - t_start:.2f}s", flush=True)
            return 0

        out_root = args.out_dir if args.out_dir.is_absolute() else (PROJECT / args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        if do_ball and ball_recs:
            print(f"\n[Export] Materializing ball_temporal_ds -> {out_root / 'ball_temporal_ds'}", flush=True)
            materialize_ball_dataset(ball_recs, ball_summary, bundles_by_clip, out_root, args.jpeg_quality, args.make_zip)

        if do_court and court_recs:
            print(f"\n[Export] Materializing court_kp_ds -> {out_root / 'court_kp_ds'}", flush=True)
            materialize_court_dataset(court_recs, court_summary, bundles_by_clip, out_root, args.jpeg_quality, args.make_zip)

        if do_jersey and jersey_recs:
            print(f"\n[Export] Materializing jersey_reader_ds -> {out_root / 'jersey_reader_ds'}", flush=True)
            materialize_jersey_dataset(jersey_recs, jersey_summary, bundles_by_clip, args, out_root)

        print(f"\n[DONE] Colab datasets ready in {out_root} ({time.perf_counter() - t_start:.1f}s)", flush=True)
        return 0
    finally:
        for b in bundles:
            b["reader"].close()


if __name__ == "__main__":
    raise SystemExit(main())
