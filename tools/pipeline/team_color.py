"""Court floor Lab palette estimation, garment Lab extraction, 2-means clustering, and polarity alignment."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import pickle
import re
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from .config import (
    COURT_L,
    COURT_W,
    DARK_VS_DARK_LAB_WEIGHTS,
    LAB_CLUSTER_WEIGHTS,
    NBA_BRAND_HEX,
    _get_soft_roster_prior_compat,
    _nba_teams_mod,
    normalize_team_code,
)
from .frame_io import MjpgFrameReader
from jersey_v3_model import LABELS  # noqa: E402
from vision.jersey import (  # noqa: E402
    DARK_TEAM_L_THRESHOLD,
    build_v4_onnx_tensor,
    estimate_court_floor_lab,
    fit_multimodal_floor_palette,
    normalize_floor_palette,
)


def _filter_floor_palette_for_garment(
    lab_pixels: np.ndarray,
    centers: np.ndarray,
    tols: np.ndarray,
    min_dark_frac: float = 0.30,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Exclude truly dark-neutral floor clusters (`L < 65, chroma < 18`) when true-black cloth (`L < 50`) occupies `>= min_dark_frac`.

    Prevents Black City Edition jerseys or shorts (even with >=55% bright chest graphics) from
    having their black fabric stripped away by a black NBA Cup paint/apron floor cluster, without
    misfiring on light/medium jerseys that carry 20-30% shadowed or dark-navy lettering (`L in [50..85]`).
    """
    if len(lab_pixels) == 0 or len(centers) == 0:
        return None
    c_chroma = np.hypot(centers[:, 1] - 128.0, centers[:, 2] - 128.0)
    dark_floor_mask = (centers[:, 0] < 65.0) & (c_chroma < 18.0)
    if np.any(dark_floor_mask):
        p_chroma = np.hypot(lab_pixels[:, 1] - 128.0, lab_pixels[:, 2] - 128.0)
        dark_pix_frac = float(np.mean((lab_pixels[:, 0] < 50.0) & (p_chroma < 18.0)))
        if dark_pix_frac >= float(min_dark_frac):
            keep_c = ~dark_floor_mask
            if not np.any(keep_c):
                return None
            return centers[keep_c], tols[keep_c]
    return centers, tols


def _subtract_floor_lab_pixels(
    lab_pixels: np.ndarray,
    floor_palette: np.ndarray | None,
    floor_tols: float | np.ndarray = 20.0,
    min_keep_frac: float = 0.25,
) -> np.ndarray:
    """Subtract multi-modal OpenCV uint8 Lab court-floor pixels from an `(N, 3)` Lab pixel array.

    Inputs:
      lab_pixels: `(N, 3)` float32 pixels in OpenCV uint8 Lab (`L,a,b in [0..255]`).
      floor_palette: optional `(3,)` or `(K, 3)` floor Lab centroids.
      floor_tols: scalar or `(K,)` per-cluster Euclidean Lab tolerances.
      min_keep_frac: minimum fraction of farthest-from-floor pixels to retain if jersey matches floor.
    Returns:
      Filtered `(M, 3)` float32 Lab pixels (`M >= 1` when `N >= 1`).
    """
    n = len(lab_pixels)
    if n == 0 or floor_palette is None:
        return lab_pixels
    pal = normalize_floor_palette(floor_palette, floor_tols)
    if pal is None:
        return lab_pixels
    filtered_pal = _filter_floor_palette_for_garment(lab_pixels, pal[0], pal[1], min_dark_frac=0.30)
    if filtered_pal is None:
        return lab_pixels
    centers, tols = filtered_pal
    dists = np.linalg.norm(lab_pixels[:, None, :] - centers[None, :, :], axis=-1)  # (N, K)
    best_k = np.argmin(dists, axis=1)
    d_min = dists[np.arange(n), best_k]
    keep = d_min > tols[best_k]
    min_n = max(14, int(round(min_keep_frac * n)))
    if int(keep.sum()) >= min_n:
        return lab_pixels[keep]
    # Safety floor: if a jersey color is close to one NBA Cup floor mode, keep farthest pixels
    order = np.argsort(d_min)
    return lab_pixels[order[-min(n, max(min_n, int(0.30 * n))):]]


def sample_court_projected_floor_labs(
    frames_rgb_and_h: list[tuple[np.ndarray, np.ndarray]],
    player_boxes_by_idx: list[list[tuple[Any, ...]]] | None = None,
    max_samples: int = 6000,
) -> np.ndarray:
    """Sample OpenCV uint8 Lab court-floor pixels projected via homography `H` across the court.

    Projects a dense grid over `[0.8..COURT_L-0.8] x [0.6..COURT_W-0.6]` (capturing primary floor,
    NBA Cup center runway, and painted keys), masking out player bounding boxes and white court lines.

    Inputs:
      frames_rgb_and_h: list of `(rgb_uint8 [H, W, 3], H_court_to_img [3, 3])` pairs.
      player_boxes_by_idx: optional aligned list of `[(bx, by, bw, bh, ...), ...]` pixel boxes to mask out.
      max_samples: cap on returned floor Lab pixel samples.
    Returns:
      `(N, 3)` float32 array in OpenCV uint8 Lab (`L,a,b in [0..255]`).
    """
    if not frames_rgb_and_h:
        return np.zeros((0, 3), dtype=np.float32)

    xs = np.linspace(0.8, COURT_L - 0.8, 36, dtype=np.float64)
    ys = np.linspace(0.6, COURT_W - 0.6, 20, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    grid_h = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size, dtype=np.float64)], axis=1)  # (G, 3)

    collected: list[np.ndarray] = []
    for idx_f, (rgb, H) in enumerate(frames_rgb_and_h):
        if rgb is None or H is None or rgb.ndim != 3:
            continue
        fh, fw = rgb.shape[:2]
        H64 = np.asarray(H, dtype=np.float64).reshape(3, 3)
        proj = grid_h @ H64.T
        valid_w = np.abs(proj[:, 2]) > 1e-6
        if not np.any(valid_w):
            continue
        uv = proj[valid_w, :2] / proj[valid_w, 2:3]
        ix = np.round(uv[:, 0]).astype(np.int64)
        iy = np.round(uv[:, 1]).astype(np.int64)
        in_b = (ix >= 8) & (ix < fw - 8) & (iy >= 8) & (iy < fh - 8)
        ix, iy = ix[in_b], iy[in_b]
        if len(ix) == 0:
            continue

        # Mask out detected player boxes (expanded slightly so legs/shoes never enter floor palette)
        boxes = player_boxes_by_idx[idx_f] if (player_boxes_by_idx and idx_f < len(player_boxes_by_idx)) else ()
        if boxes:
            keep_pt = np.ones(len(ix), dtype=np.bool_)
            for b in boxes:
                bx, by, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                pad_x = 0.12 * bw
                pad_y = 0.08 * bh
                hit = (
                    (ix >= bx - pad_x) & (ix <= bx + bw + pad_x)
                    & (iy >= by - pad_y) & (iy <= by + bh + pad_y)
                )
                keep_pt &= ~hit
            ix, iy = ix[keep_pt], iy[keep_pt]
        if len(ix) == 0:
            continue

        rgb_pts = rgb[iy, ix]  # (M, 3)
        lab_pts = cv2.cvtColor(rgb_pts.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
        # Exclude pure bright white painted court markings so lines don't consume a floor cluster
        chroma = np.hypot(lab_pts[:, 1] - 128.0, lab_pts[:, 2] - 128.0)
        not_white_line = ~((lab_pts[:, 0] > 224.0) & (chroma < 12.0))
        lab_pts = lab_pts[not_white_line]
        if len(lab_pts) > 0:
            collected.append(lab_pts)

    if not collected:
        return np.zeros((0, 3), dtype=np.float32)
    out = np.vstack(collected)
    if len(out) > max_samples:
        sel = np.linspace(0, len(out) - 1, max_samples).round().astype(int)
        out = out[sel]
    return out.astype(np.float32)


def sample_frame_floor_labs_uncalibrated(
    rgb: np.ndarray,
    player_boxes: list[Sequence[float]] | None = None,
) -> np.ndarray:
    """Quickly sample OpenCV uint8 Lab floor pixels near player feet on an uncalibrated frame (Pass A)."""
    if rgb is None or rgb.ndim != 3:
        return np.zeros((0, 3), dtype=np.float32)
    fh, fw = rgb.shape[:2]
    pts: list[np.ndarray] = []
    if player_boxes:
        for b in player_boxes:
            bx, by, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            if bh < 24.0:
                continue
            y0 = max(0, min(fh - 2, int(round(by + 0.88 * bh))))
            y1 = max(y0 + 1, min(fh, int(round(by + 1.04 * bh))))
            for x0_raw, x1_raw in (
                (int(round(bx - 0.28 * bw)), int(round(bx - 0.04 * bw))),
                (int(round(bx + 1.04 * bw)), int(round(bx + 1.28 * bw))),
            ):
                x0 = max(0, min(fw - 1, x0_raw))
                x1 = max(x0 + 1, min(fw, x1_raw))
                if x1 - x0 >= 3 and y1 - y0 >= 3:
                    patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
                    lab = cv2.cvtColor(patch.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
                    med = np.median(lab, axis=0)
                    if not (float(med[0]) > 224.0 and math.hypot(float(med[1]) - 128.0, float(med[2]) - 128.0) < 12.0):
                        pts.append(med)
    return np.stack(pts, axis=0).astype(np.float32) if pts else np.zeros((0, 3), dtype=np.float32)


def estimate_game_floor_palette(
    cache_dir: Path | None,
    video_path: Path | None,
    shard_dir: Path | None,
    fwd_h_map: dict[int, np.ndarray],
    raw_dets: dict[int, list[Any]] | None,
    frame_count: int,
    fw: int,
    fh: int,
    max_clusters: int = 3,
    n_sample_frames: int = 12,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate a 1-3 cluster multi-modal OpenCV uint8 Lab court floor palette for the clip.

    Combines court-projected homography floor pixels from ~`n_sample_frames` evenly spaced trusted
    frames (masking out detected players) with body-crop shard corners so NBA Cup primary floors,
    colored center runways, and painted keys are all cleanly captured.

    Returns:
      `(centers [K, 3] float32, tols [K,] float32)` in OpenCV uint8 Lab, or None.
    """
    proj_labs: np.ndarray | None = None
    trusted_fs = sorted(int(fi) for fi in fwd_h_map.keys()) if fwd_h_map else []
    if trusted_fs:
        pick_idx = np.linspace(0, len(trusted_fs) - 1, min(n_sample_frames, len(trusted_fs))).round().astype(int)
        target_fs = sorted({trusted_fs[int(i)] for i in pick_idx})
        frames_and_h: list[tuple[np.ndarray, np.ndarray]] = []
        boxes_per_f: list[list[tuple[Any, ...]]] = []

        reader = MjpgFrameReader.try_open(cache_dir)
        if reader is not None:
            try:
                for fi in target_fs:
                    bgr = reader.read_bgr(fi)
                    if bgr is not None and bgr.shape[1] == fw and bgr.shape[0] == fh:
                        frames_and_h.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), fwd_h_map[fi]))
                        boxes_per_f.append(raw_dets.get(fi, []) if raw_dets else [])
            finally:
                reader.close()

        if len(frames_and_h) < 3 and video_path is not None and Path(video_path).is_file():
            cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
            if cap.isOpened():
                try:
                    for fi in target_fs:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(fi))
                        ok, bgr = cap.read()
                        if ok and bgr is not None and bgr.shape[1] == fw and bgr.shape[0] == fh:
                            frames_and_h.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), fwd_h_map[fi]))
                            boxes_per_f.append(raw_dets.get(fi, []) if raw_dets else [])
                finally:
                    cap.release()

        if frames_and_h:
            proj_labs = sample_court_projected_floor_labs(frames_and_h, player_boxes_by_idx=boxes_per_f)

    # Fuse court-projected floor pixels with body-crop shard corners via multi-modal k-means
    if proj_labs is not None and len(proj_labs) >= 40:
        pal = fit_multimodal_floor_palette(proj_labs, max_clusters=max_clusters)
        if pal is not None:
            return pal
    return estimate_court_floor_lab(shard_dir, max_clusters=max_clusters, extra_floor_labs=proj_labs)


def _summarize_garment_lab(pts: np.ndarray, l_pct: float = 30.0) -> np.ndarray:
    """Summarize garment OpenCV uint8 Lab pixels robustly across light and dark-trim jerseys.

    For light/medium garments (`p_l(L) >= 105`), returns `[p_l(L), median(a), median(b)]`.
    For dark garments (`p_l(L) < 105`, e.g. DET royal blue with large bright-red chest numbers
    vs MIA dark crimson), restricts chroma estimation to the darker 60% of cloth pixels and uses
    lower-tail `p20(b)` so bright chest numbers and warm skin/wood bleed cannot collapse blue
    cloth into crimson.
    """
    l_val = float(np.percentile(pts[:, 0], l_pct))
    if l_val < 105.0 and len(pts) >= 24:
        l_cut = float(np.percentile(pts[:, 0], 60.0))
        dark_pts = pts[pts[:, 0] <= l_cut]
        if len(dark_pts) >= 14:
            return np.array([
                l_val,
                float(np.median(dark_pts[:, 1])),
                float(np.percentile(dark_pts[:, 2], 20.0)),
            ], dtype=np.float32)
    return np.array([
        l_val,
        float(np.median(pts[:, 1])),
        float(np.median(pts[:, 2])),
    ], dtype=np.float32)


def extract_lab_from_rgb_patch(
    roi: np.ndarray | None,
    l_pct: float = 35.0,
    floor_palette: np.ndarray | None = None,
    floor_tols: float | np.ndarray = 20.0,
) -> np.ndarray | None:
    """Extract universal OpenCV uint8 CIE Lab from cloth patch (dark-cloth chroma-tail aware).

    When `floor_palette` (1..3 cluster multi-modal OpenCV Lab palette) is provided, subtracts
    pixels matching ANY floor cluster instead of applying a hardcoded maple HSV mask.
    """
    if roi is None or roi.size == 0:
        return None
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)
    if floor_palette is not None:
        pts = _subtract_floor_lab_pixels(
            lab.reshape(-1, 3).astype(np.float32),
            floor_palette=floor_palette,
            floor_tols=floor_tols,
            min_keep_frac=0.25,
        )
    else:
        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        wood_skin = (h >= 9) & (h <= 22) & (s >= 35) & (s <= 148) & (v >= 85) & (v <= 228)
        valid = ~wood_skin
        if int(np.sum(valid)) >= 14:
            pts = lab[valid].astype(np.float32)
        else:
            pts = lab.reshape(-1, 3).astype(np.float32)
    if len(pts) == 0:
        return None
    return _summarize_garment_lab(pts, l_pct=l_pct)


def extract_uniform_lab(
    torso_96: np.ndarray | None,
    body_196: np.ndarray | None = None,
    floor_palette: np.ndarray | None = None,
    floor_tols: float | np.ndarray = 20.0,
    is_pose: bool = True,
) -> np.ndarray | None:
    """Extract clean jersey CIE Lab strictly separating warped torso from shorts.

    Pass A already perspective-warps `torso_96` to shoulders/hips (without storing RTMPose keypoints
    in `pass_a_ckpt.pkl`). Sampling ONLY the warped `torso_96` interior core (with multi-modal
    court floor subtraction and dark-cloth `p20(b)` chroma preservation) prevents raw-bbox
    `body_196` shorts from leaking colored NBA Cup floor pixels and prevents bright chest numbers
    on dark-vs-dark uniforms (e.g. DET royal blue with red numbers vs MIA crimson) from collapsing
    jersey Lab clustering. Raw `body_196` shorts are used ONLY as a floor-subtracted fallback
    when `torso_96` is unavailable.

    Inputs:
      torso_96: 96x96 uint8 RGB warped torso crop (or None).
      body_196: optional 196x98 uint8 RGB full-body crop (used only as fallback when `torso_96` is None).
      floor_palette, floor_tols: optional multi-modal OpenCV uint8 Lab court floor palette.
      is_pose: True if `torso_96` was RTMPose perspective-warped.
    Returns:
      `np.ndarray([L, a, b], dtype=float32)` in OpenCV uint8 Lab (`L,a,b in [0..255]`), or None.
    """
    if torso_96 is not None and torso_96.shape[0] >= 80 and torso_96.shape[1] >= 72:
        core = torso_96[16:76, 22:74] if is_pose else torso_96[18:74, 24:72]
        pts = cv2.cvtColor(core, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        if floor_palette is not None and len(pts) > 0:
            pal = normalize_floor_palette(floor_palette, floor_tols)
            if pal is not None:
                filtered_pal = _filter_floor_palette_for_garment(pts, pal[0], pal[1], min_dark_frac=0.30)
                if filtered_pal is not None:
                    centers, tols = filtered_pal
                    dists = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
                    best_k = np.argmin(dists, axis=1)
                    d_min = dists[np.arange(len(pts)), best_k]
                    keep = d_min > tols[best_k]
                    # Only strip edge floor bleed when a clear majority of the interior chest core
                    # is distinct from the floor; if >= 45% of a warped torso core matches a floor
                    # mode, the jersey cloth itself matches that cluster -> preserve full core intact!
                    min_keep = 0.55 if is_pose else 0.45
                    if float(keep.mean()) >= min_keep and int(keep.sum()) >= 14:
                        pts = pts[keep]
        if len(pts) > 0:
            return _summarize_garment_lab(pts, l_pct=30.0)

    if body_196 is not None and body_196.shape[0] >= 130 and body_196.shape[1] >= 70:
        shorts = body_196[88:122, 32:66]
        pts = cv2.cvtColor(shorts, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
        if floor_palette is not None:
            pts = _subtract_floor_lab_pixels(pts, floor_palette=floor_palette, floor_tols=floor_tols, min_keep_frac=0.25)
        if len(pts) > 0:
            return _summarize_garment_lab(pts, l_pct=30.0)
    return None


def extract_torso_lab(
    rgb: np.ndarray,
    box: Sequence[float],
    torso_96: np.ndarray | None = None,
    body_196: np.ndarray | None = None,
    floor_palette: np.ndarray | None = None,
    floor_tols: float | np.ndarray = 20.0,
    is_pose: bool = True,
) -> np.ndarray | None:
    """Extract universal jersey CIE Lab from pose-warped torso core (preferred) or tight inner bbox."""
    if torso_96 is not None or body_196 is not None:
        lv = extract_uniform_lab(
            torso_96, body_196, floor_palette=floor_palette, floor_tols=floor_tols, is_pose=is_pose
        )
        if lv is not None:
            return lv
    fh, fw = rgb.shape[:2]
    bx, by, bw, bh = box
    x0, x1 = max(0, int(bx + bw * 0.30)), min(fw, int(bx + bw * 0.70))
    y0, y1 = max(0, int(by + bh * 0.22)), min(fh, int(by + bh * 0.54))
    if x1 - x0 < 4 or y1 - y0 < 6:
        return None
    return extract_lab_from_rgb_patch(
        rgb[y0:y1, x0:x1], l_pct=35.0, floor_palette=floor_palette, floor_tols=floor_tols
    )


def _effective_lab_cluster_weights(cA: np.ndarray, cB: np.ndarray) -> np.ndarray:
    """Return chroma-boosted Lab weights `[0.50, 1.50, 1.50]` for dark-vs-dark uniform matchups.

    When both teams wear dark uniforms of similar lightness (`|cA.L - cB.L| < 45` and both `L < 95`,
    e.g. MIA crimson vs DET royal blue), downweighting `L` prevents court lighting/shadow variation
    from dominating hue separation (`a, b`). Light-vs-dark games retain standard `LAB_CLUSTER_WEIGHTS`.
    """
    lA, lB = float(cA[0]), float(cB[0])
    if abs(lA - lB) < 45.0 and max(lA, lB) < 95.0:
        return DARK_VS_DARK_LAB_WEIGHTS
    return LAB_CLUSTER_WEIGHTS


def _run_weighted_lab_2means(X: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic 8-restart k-means++ 2-means in weighted OpenCV uint8 Lab space."""
    Xw = np.ascontiguousarray(X * weights[None, :], dtype=np.float32)
    Xw_norm2 = np.einsum("ij,ij->i", Xw, Xw)
    n_pts = len(Xw)
    rng = np.random.default_rng(42)
    best_inertia = float("inf")
    best_mask: np.ndarray | None = None
    for _ in range(8):
        i0 = int(rng.integers(0, n_pts))
        c0 = Xw[i0].copy()
        d2 = np.maximum(0.0, Xw_norm2 + float(c0 @ c0) - 2.0 * (Xw @ c0))
        d2_sum = float(d2.sum())
        probs = d2 / (d2_sum if d2_sum > 1e-8 else 1e-8)
        i1 = int(rng.choice(n_pts, p=probs))
        c1 = Xw[i1].copy()
        for _ in range(25):
            diff = c1 - c0
            thresh = 0.5 * (float(c1 @ c1) - float(c0 @ c0))
            m0 = (Xw @ diff) <= thresh
            n0 = int(np.count_nonzero(m0))
            if n0 == 0 or n0 == n_pts:
                break
            s0 = Xw[m0].sum(axis=0)
            nc0 = s0 * (1.0 / n0)
            nc1 = (Xw.sum(axis=0) - s0) * (1.0 / (n_pts - n0))
            dc0 = nc0 - c0
            dc1 = nc1 - c1
            c0, c1 = nc0, nc1
            if math.sqrt(float(dc0 @ dc0)) + math.sqrt(float(dc1 @ dc1)) < 1e-3:
                break
        diff = c1 - c0
        thresh = 0.5 * (float(c1 @ c1) - float(c0 @ c0))
        m0 = (Xw @ diff) <= thresh
        da = np.maximum(0.0, Xw_norm2 + float(c0 @ c0) - 2.0 * (Xw @ c0))
        db = np.maximum(0.0, Xw_norm2 + float(c1 @ c1) - 2.0 * (Xw @ c1))
        inertia = float(np.where(m0, da, db).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_mask = m0
    assert best_mask is not None
    return np.median(X[best_mask], axis=0).astype(np.float32), np.median(X[~best_mask], axis=0).astype(np.float32)


def cluster_team_labs_2means(lab_samples: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised weighted CIE Lab 3D 2-means clustering across all interior NBA players.

    Automatically detects dark-vs-dark matchups (`|c0.L - c1.L| < 45` and both `L < 95`) and
    re-clusters with chroma-boosted weights `[0.50, 1.50, 1.50]` so illumination variance cannot
    collapse one dark team into the other.

    Returns `(cA, cB)` where `cA` has higher lightness `L` (conventional lighter jersey = Team 1).
    """
    if len(lab_samples) < 20:
        # Safe light/dark fallback
        return np.array([205.0, 128.0, 128.0], dtype=np.float32), np.array([50.0, 128.0, 128.0], dtype=np.float32)

    X = np.stack(lab_samples, axis=0).astype(np.float32)
    if len(X) > 12000:
        idx = np.linspace(0, len(X) - 1, 12000).round().astype(int)
        X = X[idx]

    c0, c1 = _run_weighted_lab_2means(X, LAB_CLUSTER_WEIGHTS)
    if abs(float(c0[0]) - float(c1[0])) < 45.0 and max(float(c0[0]), float(c1[0])) < 95.0:
        c0, c1 = _run_weighted_lab_2means(X, DARK_VS_DARK_LAB_WEIGHTS)
        # Enforce NBA 5v5 equal-prior symmetry along the chroma-weighted discriminant axis so
        # asymmetric dark-trim variance (e.g. DET royal blue + red chest numbers vs tight MIA crimson)
        # cannot drag one centroid into shadows and collapse 73% of players into the tighter cluster.
        axis = (c0 - c1) * DARK_VS_DARK_LAB_WEIGHTS
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm > 1e-4:
            proj = (X * DARK_VS_DARK_LAB_WEIGHTS[None, :]) @ (axis / axis_norm)
            med_p = float(np.median(proj))
            m0 = proj >= med_p
            if np.any(m0) and not np.all(m0):
                c0 = X[m0].mean(axis=0).astype(np.float32)
                c1 = X[~m0].mean(axis=0).astype(np.float32)

    # Deterministic canonical ordering: lighter jersey -> Team A (1), darker/richer jersey -> Team B (2)
    if float(c0[0]) >= float(c1[0]):
        return c0.astype(np.float32), c1.astype(np.float32)
    return c1.astype(np.float32), c0.astype(np.float32)


def team_margin_score(lab: np.ndarray | None, cA: np.ndarray, cB: np.ndarray) -> float:
    """Normalized signed distance in weighted CIE Lab space: >0 leans Team A, <0 leans Team B."""
    if lab is None:
        return 0.0
    l0, l1, l2 = float(lab[0]), float(lab[1]), float(lab[2])
    a0, a1, a2 = float(cA[0]), float(cA[1]), float(cA[2])
    b0, b1, b2 = float(cB[0]), float(cB[1]), float(cB[2])
    if abs(a0 - b0) < 45.0 and (a0 if a0 > b0 else b0) < 95.0:
        w0, w1, w2 = 0.50, 1.50, 1.50
    else:
        w0, w1, w2 = 1.00, 1.15, 1.15
    dA = math.sqrt(((l0 - a0) * w0) ** 2 + ((l1 - a1) * w1) ** 2 + ((l2 - a2) * w2) ** 2)
    dB = math.sqrt(((l0 - b0) * w0) ** 2 + ((l1 - b1) * w1) ** 2 + ((l2 - b2) * w2) ** 2)
    dAB = math.sqrt(((a0 - b0) * w0) ** 2 + ((a1 - b1) * w1) ** 2 + ((a2 - b2) * w2) ** 2)
    if dAB < 14.0:
        dAB = 14.0
    val = (dB - dA) / dAB
    if val < -1.5:
        return -1.5
    if val > 1.5:
        return 1.5
    return val


def _hex_to_opencv_lab(hex_color: str) -> np.ndarray | None:
    """Convert `#RRGGBB` hex string to OpenCV uint8 Lab vector `(3,)` float32 (`L,a,b in [0..255]`)."""
    h = (hex_color or "").strip().lstrip("#")
    if len(h) != 6:
        return None
    try:
        rgb = np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8)
    except ValueError:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def _brand_lab_distance(cluster_lab: np.ndarray, team_code: str) -> float | None:
    """Return weighted OpenCV Lab distance from `cluster_lab` to `team_code`'s primary/secondary brand colors."""
    code = normalize_team_code(team_code or "")
    table = getattr(_nba_teams_mod, "NBA_TEAM_COLORS", NBA_BRAND_HEX)
    pair = table.get(code) if isinstance(table, dict) else None
    if not pair:
        pair = NBA_BRAND_HEX.get(code)
    if not pair:
        return None
    c_arr = np.asarray(cluster_lab, dtype=np.float32)
    # Emphasize chromaticity (a, b) slightly over lightness so dark/washed lighting variants match hue cleanly
    w_brand = np.array([0.65, 1.35, 1.35], dtype=np.float32)
    best_d = None
    for idx_b, hx in enumerate(pair):
        blab = _hex_to_opencv_lab(hx)
        if blab is None:
            continue
        # Slight 4.0-unit preference for primary over secondary brand color
        d = float(np.linalg.norm((c_arr - blab) * w_brand)) + (4.0 if idx_b > 0 else 0.0)
        if best_d is None or d < best_d:
            best_d = d
    return best_d


def _decide_polarity_by_brand_color(
    c0: np.ndarray,
    c1: np.ndarray,
    team_a_code: str,
    team_b_code: str,
    min_margin: float = 12.0,
) -> tuple[bool, float]:
    """Secondary polarity fallback using official NBA brand colors when roster OCR has no decisive margin.

    Smartly handles white-vs-colored matchups (scoring ONLY the colored cluster against Team A vs
    Team B brand colors, since every NBA team wears a white Association kit) as well as colored-vs-colored.

    Returns:
      `(should_swap, signed_margin_lab)` where positive `signed_margin_lab` favors swapping `(c0->B, c1->A)`.
    """
    c0_a = np.asarray(c0, dtype=np.float32)
    c1_a = np.asarray(c1, dtype=np.float32)
    d0A = _brand_lab_distance(c0_a, team_a_code)
    d0B = _brand_lab_distance(c0_a, team_b_code)
    d1A = _brand_lab_distance(c1_a, team_a_code)
    d1B = _brand_lab_distance(c1_a, team_b_code)
    if d0A is None or d0B is None or d1A is None or d1B is None:
        return False, 0.0

    def _is_white_neutral(lab_v: np.ndarray) -> bool:
        return float(lab_v[0]) >= 182.0 and math.hypot(float(lab_v[1]) - 128.0, float(lab_v[2]) - 128.0) < 18.0

    def _is_dark_neutral(lab_v: np.ndarray) -> bool:
        return float(lab_v[0]) < 85.0 and math.hypot(float(lab_v[1]) - 128.0, float(lab_v[2]) - 128.0) < 14.0

    w0, w1 = _is_white_neutral(c0_a), _is_white_neutral(c1_a)
    n0, n1 = _is_dark_neutral(c0_a), _is_dark_neutral(c1_a)
    neutral0 = w0 or n0
    neutral1 = w1 or n1

    if neutral0 and (not neutral1):
        # Cluster 0 is white or dark-neutral (e.g. Black City), Cluster 1 is colored -> score ONLY colored Cluster 1
        # Normal: c1 -> B (cost d1B); Swapped: c1 -> A (cost d1A); margin = normal_cost - swapped_cost
        margin = float(d1B - d1A)
    elif neutral1 and (not neutral0):
        # Cluster 1 is white or dark-neutral (e.g. Black City), Cluster 0 is colored -> score ONLY colored Cluster 0
        margin = float(d0A - d0B)
    elif (not neutral0) and (not neutral1):
        # Both are non-neutral colored kits: compare total brand Lab distance normal vs swapped
        margin = float((d0A + d1B) - (d0B + d1A))
    else:
        return False, 0.0

    if abs(margin) < float(min_margin):
        return False, margin
    return (margin > 0.0), margin


def decide_team_polarity_swap(
    c0: np.ndarray,
    c1: np.ndarray,
    cluster0_reads: list[tuple[str, float]] | dict[str, list[float]] | None,
    cluster1_reads: list[tuple[str, float]] | dict[str, list[float]] | None,
    prior_a: set[str] | None,
    prior_b: set[str] | None,
    team_a_code: str = "",
    team_b_code: str = "",
    min_conf: float = 0.55,
) -> dict[str, Any]:
    """Decide whether 2-means clusters `(c0, c1)` should be swapped to align with `(teamA, teamB)`.

    Fixes the ~50% Nike-era home/away polarity inversion caused by binding lighter jersey -> Team A.
    Primary signal: Bayesian log-likelihood ratio & exclusive hit-rate of high-confidence jersey OCR
    readings per cluster against `(prior_a, prior_b)` (naturally discounting shared numbers).
    Secondary fallback (only when roster OCR is unavailable/inconclusive): official NBA team brand
    color Lab distance. Preserves lightness order ONLY when completely ambiguous.

    Inputs:
      c0, c1: `(3,)` float32 OpenCV uint8 Lab centroids from `cluster_team_labs_2means`.
      cluster0_reads, cluster1_reads: jersey readings as `[(jersey_str, conf), ...]` or `{jersey: [confs]}`.
      prior_a, prior_b: optional soft roster prior jersey sets for Team A and Team B.
      team_a_code, team_b_code: canonical NBA team codes (for brand-color fallback).
      min_conf: minimum reading confidence in `[0, 1]` to admit into polarity scoring.
    Returns:
      dict with keys `should_swap`, `method`, `score_normal`, `score_swapped`, `margin`,
      `hits_normal`, `hits_swapped`, `disc_hits`, `hit_rate_normal`, `hit_rate_swapped`, `brand_margin`.
    """
    def _group_reads(raw: list[tuple[str, float]] | dict[str, list[float]] | None) -> dict[str, list[float]]:
        grouped: dict[str, list[float]] = defaultdict(list)
        if not raw:
            return grouped
        if isinstance(raw, dict):
            for num, vals in raw.items():
                s = str(num).strip()
                if not s:
                    continue
                for cf in (vals if isinstance(vals, (list, tuple)) else [vals]):
                    cf_f = float(cf)
                    if cf_f >= min_conf:
                        grouped[s].append(cf_f)
        else:
            for item in raw:
                if len(item) < 2:
                    continue
                s = str(item[0]).strip()
                cf_f = float(item[1])
                if s and cf_f >= min_conf:
                    grouped[s].append(cf_f)
        return grouped

    g0 = _group_reads(cluster0_reads)
    g1 = _group_reads(cluster1_reads)

    pa = set(prior_a) if prior_a else set()
    pb = set(prior_b) if prior_b else set()

    score_normal = 0.0
    score_swapped = 0.0
    hits_normal = 0
    hits_swapped = 0
    disc_hits = 0
    n_unique_tot = len(g0) + len(g1)

    if pa and pb and (g0 or g1):
        vocab_n = 101.0

        def _cluster_team_ll(reads_map: dict[str, list[float]], own_prior: set[str], opp_prior: set[str]) -> tuple[float, int, int]:
            m_own = float(np.clip(len(own_prior), 5, 45))
            llr_hit = math.log((0.85 / m_own) / (0.15 / max(1.0, vocab_n - m_own)))
            ll = 0.0
            hits = 0
            excl = 0
            for num, confs in reads_map.items():
                # Sublinear per-number cap so one frequent player cannot drown out 3+ distinct teammates
                w = min(2.2, max(confs) * (1.0 + 0.40 * math.log1p(max(0, len(confs) - 1))))
                in_own = num in own_prior
                in_opp = num in opp_prior
                if in_own:
                    ll += w * llr_hit
                    hits += 1
                    if not in_opp:
                        excl += 1
                elif in_opp:
                    ll -= 0.35 * w * llr_hit
            return ll, hits, excl

        ll_0a, h_0a, e_0a = _cluster_team_ll(g0, pa, pb)
        ll_1b, h_1b, e_1b = _cluster_team_ll(g1, pb, pa)
        ll_0b, h_0b, e_0b = _cluster_team_ll(g0, pb, pa)
        ll_1a, h_1a, e_1a = _cluster_team_ll(g1, pa, pb)

        score_normal = ll_0a + ll_1b
        score_swapped = ll_0b + ll_1a
        hits_normal = h_0a + h_1b
        hits_swapped = h_0b + h_1a
        disc_hits = e_0a + e_1b + e_0b + e_1a
        margin = score_swapped - score_normal
        hr_norm = hits_normal / float(max(1, n_unique_tot))
        hr_swap = hits_swapped / float(max(1, n_unique_tot))

        if (disc_hits >= 2 and abs(margin) >= 2.0) or (disc_hits >= 1 and abs(margin) >= 3.0):
            return {
                "should_swap": bool(margin > 0.0),
                "method": "ocr_roster",
                "score_normal": float(score_normal),
                "score_swapped": float(score_swapped),
                "margin": float(margin),
                "hits_normal": int(hits_normal),
                "hits_swapped": int(hits_swapped),
                "disc_hits": int(disc_hits),
                "hit_rate_normal": float(hr_norm),
                "hit_rate_swapped": float(hr_swap),
                "brand_margin": 0.0,
            }

    # Secondary fallback: official NBA brand color Lab distance
    brand_swap, brand_margin = _decide_polarity_by_brand_color(c0, c1, team_a_code, team_b_code)
    if abs(brand_margin) >= 12.0:
        return {
            "should_swap": bool(brand_swap),
            "method": "brand_color",
            "score_normal": float(score_normal),
            "score_swapped": float(score_swapped),
            "margin": float(score_swapped - score_normal),
            "hits_normal": int(hits_normal),
            "hits_swapped": int(hits_swapped),
            "disc_hits": int(disc_hits),
            "hit_rate_normal": float(hits_normal / max(1, n_unique_tot)),
            "hit_rate_swapped": float(hits_swapped / max(1, n_unique_tot)),
            "brand_margin": float(brand_margin),
        }

    return {
        "should_swap": False,
        "method": "lightness_fallback",
        "score_normal": float(score_normal),
        "score_swapped": float(score_swapped),
        "margin": float(score_swapped - score_normal),
        "hits_normal": int(hits_normal),
        "hits_swapped": int(hits_swapped),
        "disc_hits": int(disc_hits),
        "hit_rate_normal": float(hits_normal / max(1, n_unique_tot)),
        "hit_rate_swapped": float(hits_swapped / max(1, n_unique_tot)),
        "brand_margin": float(brand_margin),
    }


def _sample_cluster_ocr_reads(
    proj_raw: dict[int, list[Any]],
    c0: np.ndarray,
    c1: np.ndarray,
    shard_dir: Path,
    jersey_v4_onnx: Path | None,
    ocr_onnx: Path | None,
    max_per_cluster: int = 48,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Run a fast (<0.5s) jersey OCR probe on representative high-margin crops from clusters 0 and 1.

    Uses `jersey_reader_v4_t4.onnx` (with dual-polarity dark TTA when `L < 138.0`) when present,
    falling back to `ch_PP-OCRv3_rec_infer.onnx` when v4 ONNX is absent.
    """
    if not shard_dir.is_dir():
        return [], []

    cands: dict[int, list[tuple[int, int, int, float, int]]] = {0: [], 1: []}
    for fi in sorted(proj_raw.keys()):
        klist = proj_raw[fi]
        for rec in klist:
            _bx, _by, _bw, bh, _fx, _fy, _cx, cy, cf, lab_eff, crop_ref = rec
            if crop_ref is None or lab_eff is None or bh < 48.0 or cf < 0.45:
                continue
            if not (0.8 <= cy <= 14.4):
                continue
            ts = team_margin_score(lab_eff, c0, c1)
            if abs(ts) < 0.30:
                continue
            cid = 0 if ts >= 0.0 else 1
            sh_id, idx_in, is_pose = int(crop_ref[0]), int(crop_ref[1]), int(crop_ref[2])
            cands[cid].append((fi, sh_id, idx_in, float(bh) * (1.4 if is_pose else 0.8), is_pose))

    chosen_by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for cid in (0, 1):
        pool = [x for x in cands[cid] if x[4] == 1]
        if len(pool) < 12:
            pool = cands[cid]
        if not pool:
            continue
        pool.sort(key=lambda x: x[0])
        if len(pool) > max_per_cluster:
            idxs = np.linspace(0, len(pool) - 1, max_per_cluster).round().astype(int)
            pool = [pool[int(i)] for i in idxs]
        for _fi, sh_id, idx_in, _sc, _ip in pool:
            chosen_by_shard[sh_id].append((idx_in, cid))

    crops_by_cluster: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for sh_id in sorted(chosen_by_shard.keys()):
        sp = shard_dir / f"shard_{sh_id:04d}.pkl"
        if not sp.is_file():
            continue
        try:
            with open(sp, "rb") as sf:
                sd = pickle.load(sf)
            t_arr = sd.get("torsos", [])
        except Exception as exc:
            print(f"[P4 Polarity] WARNING: failed to read crop shard {sp.name} ({exc}); skipping.", flush=True)
            continue
        for idx_in, cid in chosen_by_shard[sh_id]:
            if 0 <= idx_in < len(t_arr):
                bgr = cv2.imdecode(np.frombuffer(t_arr[idx_in], np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None and bgr.shape[0] >= 48 and bgr.shape[1] >= 48:
                    crops_by_cluster[cid].append(bgr[:, :, ::-1].copy())

    if not crops_by_cluster[0] and not crops_by_cluster[1]:
        return [], []

    reads: dict[int, list[tuple[str, float]]] = {0: [], 1: []}
    import onnxruntime as ort

    if jersey_v4_onnx is not None and Path(jersey_v4_onnx).is_file():
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(
            str(jersey_v4_onnx),
            sess_options=opts,
            providers=[
                ("CUDAExecutionProvider", {"gpu_mem_limit": int(2.0 * 1024**3), "cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ],
        )
        try:
            inp_name = sess.get_inputs()[0].name
            out_names = [o.name for o in sess.get_outputs()]
            for cid, cent in ((0, c0), (1, c1)):
                clist = crops_by_cluster[cid]
                if not clist:
                    continue
                is_dark = float(cent[0]) < DARK_TEAM_L_THRESHOLD
                inv_modes = (False, True) if is_dark else (False,)
                p_acc = np.zeros((len(clist), len(LABELS)), dtype=np.float64)
                for inv in inv_modes:
                    for st in range(0, len(clist), 24):
                        grp = clist[st:st + 24]
                        # Build [B, 1, 6, 96, 96] single-view bags for fast polarity probe
                        x_in = np.stack([build_v4_onnx_tensor([im], invert_luma=inv) for im in grp], axis=0)
                        outs = sess.run(out_names, {inp_name: np.ascontiguousarray(x_in, dtype=np.float32)})
                        out_map = dict(zip(out_names, outs))
                        p_b = np.asarray(out_map.get("probs", outs[0]), dtype=np.float64).reshape(len(grp), -1)
                        p_acc[st:st + len(grp)] += p_b / float(len(inv_modes))
                for row in p_acc:
                    p_blank = float(row[0])
                    if p_blank > 0.35:
                        continue
                    bi = 1 + int(np.argmax(row[1:]))
                    bp = float(row[bi])
                    if bp >= 0.62:
                        reads[cid].append((LABELS[bi], bp))
        finally:
            del sess
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return reads[0], reads[1]

    if ocr_onnx is not None and Path(ocr_onnx).is_file():
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        sess = ort.InferenceSession(
            str(ocr_onnx),
            sess_options=opts,
            providers=[("CUDAExecutionProvider", {"gpu_mem_limit": int(1.5 * 1024**3)}), "CPUExecutionProvider"],
        )
        try:
            vocab = ["", *sess.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]
            inp_name = sess.get_inputs()[0].name
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            for cid, cent in ((0, c0), (1, c1)):
                clist = crops_by_cluster[cid]
                if not clist:
                    continue
                is_dark = float(cent[0]) < DARK_TEAM_L_THRESHOLD
                for st in range(0, len(clist), 32):
                    grp = clist[st:st + 32]
                    width = round(48 * 76 / 58)
                    tens = np.zeros((len(grp), 48, max(128, width), 3), dtype=np.float32)
                    for bi, crop in enumerate(grp):
                        patch = crop[16:74, 10:86]
                        g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                        if is_dark:
                            g = 255 - g
                        g = clahe.apply(g)
                        bgr_p = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                        tens[bi, :, :width] = (
                            cv2.resize(bgr_p, (width, 48), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                            * (1.0 / 127.5)
                            - 1.0
                        )
                    logits = sess.run(None, {inp_name: np.ascontiguousarray(tens.transpose(0, 3, 1, 2))})[0]
                    for prob in logits:
                        ids = prob.argmax(axis=-1)
                        sel = (ids != 0) & (ids != np.r_[0, ids[:-1]])
                        txt = "".join(vocab[c] for c in ids[sel]).strip()
                        if not re.fullmatch(r"00|[1-9][0-9]|[0-9]", txt):
                            continue
                        cf = float(prob.max(axis=-1)[sel].min())
                        if cf >= 0.72:
                            reads[cid].append((txt, cf))
        finally:
            del sess
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return reads[0], reads[1]


def align_cluster_polarity_pre_pass_b(
    c0: np.ndarray,
    c1: np.ndarray,
    proj_raw: dict[int, list[Any]],
    shard_dir: Path,
    team_a_code: str,
    team_b_code: str,
    roster_prior_mode: str = "auto",
    game_date: str | None = None,
    jersey_v4_onnx: Path | None = None,
    ocr_onnx: Path | None = None,
    project_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Align 2-means clusters `(c0, c1)` to `(teamA, teamB)` BEFORE Pass B / `tracks.bvbin` / Pass C.

    Returns:
      `(cA, cB, decision_info)` where `(cA, cB)` are properly ordered for `(teamA, teamB)`.
    """
    prior_a = _get_soft_roster_prior_compat(
        team_code=team_a_code, mode=roster_prior_mode, project_root=project_root, game_date=game_date
    )
    prior_b = _get_soft_roster_prior_compat(
        team_code=team_b_code, mode=roster_prior_mode, project_root=project_root, game_date=game_date
    )

    reads_c0: list[tuple[str, float]] = []
    reads_c1: list[tuple[str, float]] = []
    if prior_a and prior_b:
        try:
            reads_c0, reads_c1 = _sample_cluster_ocr_reads(
                proj_raw=proj_raw,
                c0=c0,
                c1=c1,
                shard_dir=shard_dir,
                jersey_v4_onnx=jersey_v4_onnx,
                ocr_onnx=ocr_onnx,
            )
        except Exception as exc:
            print(f"[P4 Polarity] OCR probe failed ({exc}); falling back to brand-color check.", flush=True)

    info = decide_team_polarity_swap(
        c0=c0,
        c1=c1,
        cluster0_reads=reads_c0,
        cluster1_reads=reads_c1,
        prior_a=prior_a,
        prior_b=prior_b,
        team_a_code=team_a_code,
        team_b_code=team_b_code,
    )
    info["n_reads_c0"] = len(reads_c0)
    info["n_reads_c1"] = len(reads_c1)
    if info["should_swap"]:
        return c1.astype(np.float32), c0.astype(np.float32), info
    return c0.astype(np.float32), c1.astype(np.float32), info
