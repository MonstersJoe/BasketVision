"""Static-floor optical flow (PyrLK + SIFT), 4-DOF spherical rotation+zoom fitting, and visual cut detection."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .court_geometry import project_pts
from .ptz_ba import kabsch_so3


def compute_frame_hist_and_thumb(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute L1-normalized 32x8 HS histogram and 160x90 float32 grayscale thumbnail for cut detection."""
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    thumb = cv2.cvtColor(cv2.resize(small, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return hist.astype(np.float32), thumb


def _gray_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation between two grayscale thumbnails."""
    da = a.ravel() - float(np.mean(a))
    db = b.ravel() - float(np.mean(b))
    denom = float(np.linalg.norm(da) * np.linalg.norm(db))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(da, db) / denom)


def build_static_mask(fh: int, fw: int, dets: list[Any]) -> np.ndarray:
    """Build half-res static-floor binary mask excluding players, bottom scorebug/crowd, and top stands."""
    sh, sw = fh // 2, fw // 2
    mask = np.zeros((sh, sw), dtype=np.uint8)
    mask[int(sh * 0.18):int(sh * 0.78), int(sw * 0.03):int(sw * 0.97)] = 255
    mask[int(sh * 0.72):, :] = 0
    if dets:
        for d in dets:
            bx, by, bw, bh = d[0] * 0.5, d[1] * 0.5, d[2] * 0.5, d[3] * 0.5
            x0 = max(0, int(bx - 10))
            y0 = max(0, int(by - 10))
            x1 = min(sw, int(bx + bw + 10))
            y1 = min(sh, int(by + bh + 10))
            mask[y0:y1, x0:x1] = 0
    return mask


def _fit_rotational_dh(
    p0: np.ndarray,
    p1: np.ndarray,
    fw: int,
    fh: int,
    f_est: float,
    max_shift: float = 120.0,
    fast_check: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Fit exact 4-DOF spherical rotation + zoom flow dH = K(s*f_est) @ R @ inv(K(f_est)) via Kabsch MSAC RANSAC.

    Args:
        p0, p1: Matched static-floor image correspondences (N, 2) in full-resolution pixels.
        fw, fh: Video frame width and height in pixels.
        f_est: Estimated camera focal length in pixels (positive).
        max_shift: Maximum permitted frame-center pixel displacement per flow step.
        fast_check: If True, skips 1D golden-section refinement (for quick LK/SIFT gating during scan).

    Returns:
        (dH (3x3 float64), shift_px (float)) or (None, 0.0) if estimation fails.
    """
    n = len(p0)
    if n < 12:
        return None, 0.0
    cx, cy = fw * 0.5, fh * 0.5
    f0 = float(np.clip(f_est, 0.5 * fw, 5.5 * fw))
    inv_f0 = 1.0 / f0

    p0_64 = p0.astype(np.float64)
    p1_64 = p1.astype(np.float64)
    u0 = np.column_stack([(p0_64[:, 0] - cx) * inv_f0, (p0_64[:, 1] - cy) * inv_f0])
    u1 = np.column_stack([(p1_64[:, 0] - cx) * inv_f0, (p1_64[:, 1] - cy) * inv_f0])
    ones = np.ones((n, 1), dtype=np.float64)

    r0 = np.hstack([u0, ones])
    r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
    r1_base = np.hstack([u1, ones])
    r1_base /= np.linalg.norm(r1_base, axis=1, keepdims=True)

    thr = 2.2
    thr2 = thr * thr
    best_cost = float("inf")
    best_inl: np.ndarray | None = None
    best_s = 1.0
    best_n_inl = 0

    def _try_subset(idx_arr: np.ndarray) -> None:
        nonlocal best_cost, best_inl, best_s, best_n_inl
        R0 = kabsch_so3(r0[idx_arr], r1_base[idx_arr])
        q_sub = r0[idx_arr] @ R0.T
        if np.any(q_sub[:, 2] <= 0.1):
            return
        u0_rot = q_sub[:, :2] / q_sub[:, 2:3]
        denom = float(np.sum(u0_rot * u0_rot))
        s = float(np.clip(np.sum(u0_rot * u1[idx_arr]) / denom, 0.95, 1.05)) if denom > 1e-6 else 1.0
        r1_s_sub = np.column_stack([u1[idx_arr] / s, np.ones(len(idx_arr), dtype=np.float64)])
        r1_s_sub /= np.linalg.norm(r1_s_sub, axis=1, keepdims=True)
        R = kabsch_so3(r0[idx_arr], r1_s_sub)
        q_all = r0 @ R.T
        if np.any(q_all[:, 2] <= 0.1):
            return
        sf = s * f0
        px = cx + sf * (q_all[:, 0] / q_all[:, 2])
        py = cy + sf * (q_all[:, 1] / q_all[:, 2])
        err2 = (px - p1_64[:, 0]) ** 2 + (py - p1_64[:, 1]) ** 2
        cost = float(np.sum(np.minimum(err2, thr2)))
        if cost < best_cost:
            best_cost = cost
            best_inl = err2 <= thr2
            best_n_inl = int(np.sum(best_inl))
            best_s = s

    # Fast path: try all-point Kabsch first (on clean static-floor LK, hits >85% inliers immediately!)
    _try_subset(np.arange(n))
    early_target = int(0.84 * n)
    if best_n_inl < early_target:
        rng = np.random.default_rng(1337 + n)
        n_iters = 28 if fast_check else 44
        samples = rng.integers(0, n, size=(n_iters, 3))
        for k_it in range(n_iters):
            a, b, c = int(samples[k_it, 0]), int(samples[k_it, 1]), int(samples[k_it, 2])
            if a == b or b == c or a == c:
                continue
            _try_subset(np.array([a, b, c], dtype=np.intp))
            if best_n_inl >= early_target and k_it >= 5:
                break

    if best_inl is None or best_n_inl < 12:
        return None, 0.0
    if n >= 32 and best_n_inl < int(0.22 * n):
        return None, 0.0

    # Exact 1D golden-section zoom optimization coupled with closed-form Kabsch on inliers
    r0_in = r0[best_inl]
    u1_in = u1[best_inl]
    p1_in = p1_64[best_inl]
    ones_in = np.ones((len(r0_in), 1), dtype=np.float64)

    def eval_zoom(s_val: float) -> tuple[float, np.ndarray]:
        r1_s = np.hstack([u1_in / s_val, ones_in])
        r1_s /= np.linalg.norm(r1_s, axis=1, keepdims=True)
        R_s = kabsch_so3(r0_in, r1_s)
        q = r0_in @ R_s.T
        if np.any(q[:, 2] <= 0.1):
            return 1e12, R_s
        sf = s_val * f0
        dx = (cx + sf * (q[:, 0] / q[:, 2])) - p1_in[:, 0]
        dy = (cy + sf * (q[:, 1] / q[:, 2])) - p1_in[:, 1]
        return float(np.sum(dx * dx + dy * dy)), R_s

    if fast_check:
        s_opt = best_s
        _, R_opt = eval_zoom(s_opt)
    else:
        lo = max(0.95, best_s - 0.03)
        hi = min(1.05, best_s + 0.03)
        phi = 0.6180339887498949
        c_pt = hi - phi * (hi - lo)
        d_pt = lo + phi * (hi - lo)
        fc, _ = eval_zoom(c_pt)
        fd, _ = eval_zoom(d_pt)
        for _ in range(9):
            if fc < fd:
                hi = d_pt
                d_pt, fd = c_pt, fc
                c_pt = hi - phi * (hi - lo)
                fc, _ = eval_zoom(c_pt)
            else:
                lo = c_pt
                c_pt, fc = d_pt, fd
                d_pt = lo + phi * (hi - lo)
                fd, _ = eval_zoom(d_pt)
        s_opt = 0.5 * (lo + hi)
        _, R_opt = eval_zoom(s_opt)

    # Final inlier re-check & refit with tighter 2.0 px threshold
    q_all = r0 @ R_opt.T
    if np.any(q_all[:, 2] <= 0.1):
        return None, 0.0
    sf = s_opt * f0
    err_all = np.hypot(cx + sf * (q_all[:, 0] / q_all[:, 2]) - p1_64[:, 0],
                       cy + sf * (q_all[:, 1] / q_all[:, 2]) - p1_64[:, 1])
    final_inl = err_all <= 2.0
    if int(np.sum(final_inl)) < 12:
        final_inl = best_inl
    if not fast_check:
        r1_fin = np.hstack([u1[final_inl] / s_opt, np.ones((int(np.sum(final_inl)), 1), dtype=np.float64)])
        r1_fin /= np.linalg.norm(r1_fin, axis=1, keepdims=True)
        R_opt = kabsch_so3(r0[final_inl], r1_fin)

    # Reject physically impossible single-step rotation (> 15 deg per 30 Hz step)
    cos_ang = np.clip(0.5 * (float(np.trace(R_opt)) - 1.0), -1.0, 1.0)
    if math.acos(cos_ang) > 0.26:
        return None, 0.0

    K0_inv = np.array([
        [inv_f0, 0.0, -cx * inv_f0],
        [0.0, inv_f0, -cy * inv_f0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    K1 = np.array([
        [s_opt * f0, 0.0, cx],
        [0.0, s_opt * f0, cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    dH = K1 @ R_opt @ K0_inv
    if not np.all(np.isfinite(dH)) or abs(dH[2, 2]) < 1e-9:
        return None, 0.0
    dH = dH / dH[2, 2]

    c0 = np.array([[cx, cy]], dtype=np.float64)
    c1 = project_pts(c0, dH)
    if not np.all(np.isfinite(c1)):
        return None, 0.0
    shift_px = float(np.linalg.norm(c1[0] - c0[0]))
    if shift_px > max_shift:
        return None, 0.0
    return dH, shift_px


def match_static_floor_correspondences(
    g0: np.ndarray,
    g1: np.ndarray,
    mask0: np.ndarray,
    mask1: np.ndarray,
    fw: int,
    fh: int,
    f_init: float,
    sift_obj: Any = None,
    bf_matcher: Any = None,
) -> tuple[np.ndarray | None, np.ndarray | None, bool, bool]:
    """Extract static-floor correspondences (full-res pixels) via bidirectional PyrLK + SIFT fallback.

    Returns:
        (p0_f32, p1_f32, used_sift, flow_ok) where p0/p1 are None if both LK and SIFT fail rotational validation.
    """
    pts0 = cv2.goodFeaturesToTrack(g0, maxCorners=280, qualityLevel=0.012, minDistance=9, mask=mask0)
    if pts0 is not None and len(pts0) >= 14:
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, winSize=(21, 21), maxLevel=3)
        pts0_back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, pts1, None, winSize=(21, 21), maxLevel=3)
        fb_err = np.linalg.norm(pts0 - pts0_back, axis=2).ravel()
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err <= 0.85)
        if int(np.sum(ok)) >= 14:
            p0 = (pts0[ok, 0, :] * 2.0).astype(np.float32)
            p1 = (pts1[ok, 0, :] * 2.0).astype(np.float32)
            dH, _ = _fit_rotational_dh(p0, p1, fw, fh, f_init, max_shift=120.0, fast_check=True)
            if dH is not None:
                return p0, p1, False, True

    if sift_obj is not None and bf_matcher is not None:
        k0, d0 = sift_obj.detectAndCompute(g0, mask0)
        k1, d1 = sift_obj.detectAndCompute(g1, mask1)
        if d0 is not None and d1 is not None and len(k0) >= 16 and len(k1) >= 16:
            knn = bf_matcher.knnMatch(d0, d1, k=2)
            good = [m for pair in knn if len(pair) == 2 for m, n in (pair,) if m.distance < 0.73 * n.distance]
            if len(good) >= 14:
                p0 = (np.asarray([k0[m.queryIdx].pt for m in good], dtype=np.float32) * 2.0)
                p1 = (np.asarray([k1[m.trainIdx].pt for m in good], dtype=np.float32) * 2.0)
                dH, _ = _fit_rotational_dh(p0, p1, fw, fh, f_init, max_shift=180.0, fast_check=True)
                if dH is not None:
                    return p0, p1, True, True
    return None, None, False, False


def split_shot_on_visual_cuts(
    flow_frames: list[int],
    hists: list[np.ndarray],
    thumbs: list[np.ndarray],
    flow_ok: list[bool],
    fps: float,
) -> list[tuple[int, int]]:
    """Split a shot's flow indices into visual sub-shots at hard cuts and cross-dissolves (flash-immune).

    Returns:
        List of inclusive index ranges (k_start, k_end) into `flow_frames`.
    """
    n = len(flow_frames)
    if n < 2:
        return [(0, n - 1)] if n == 1 else []

    flow_hz = fps / max(1.0, float(np.median(np.diff(flow_frames))))
    cuts: set[int] = set()

    # 1. Hard visual cuts: 32x8 HSV Bhattacharyya > 0.34 + flash persistence check + (LK/SIFT fail or low corr)
    for k in range(1, n):
        d_adj = float(cv2.compareHist(hists[k - 1], hists[k], cv2.HISTCMP_BHATTACHARYYA))
        if d_adj <= 0.30:
            continue
        # Guard against 1-frame camera flashes (compare k-1 or k-2 against k+1..k+3)
        ref_pre = hists[max(0, k - 2)]
        post_dists = [
            float(cv2.compareHist(ref_pre, hists[min(n - 1, k + j)], cv2.HISTCMP_BHATTACHARYYA))
            for j in range(1, min(4, n - k))
        ]
        d_persist = min(post_dists) if post_dists else d_adj
        if d_persist <= 0.27:
            continue
        corr_adj = _gray_corr(thumbs[k - 1], thumbs[k])
        if (d_adj > 0.34 and (not flow_ok[k] or corr_adj < 0.68)) or (d_adj > 0.30 and not flow_ok[k]):
            cuts.add(k)

    # 2. Cross-dissolves / wipes: compare histograms & thumbs across ±0.35s (~10 flow steps)
    W = max(4, int(round(0.35 * flow_hz)))
    if n > 2 * W + 2:
        d_span = np.zeros(n, dtype=np.float64)
        c_span = np.ones(n, dtype=np.float64)
        for k in range(W, n - W):
            d_span[k] = float(cv2.compareHist(hists[k - W], hists[k + W], cv2.HISTCMP_BHATTACHARYYA))
            c_span[k] = _gray_corr(thumbs[k - W], thumbs[k + W])
        for k in range(W, n - W):
            if d_span[k] > 0.42 and c_span[k] < 0.48:
                lo_p, hi_p = max(W, k - W), min(n - W, k + W + 1)
                if d_span[k] >= float(np.max(d_span[lo_p:hi_p])) - 1e-6:
                    # Skip if a hard cut is already recorded nearby
                    if any(abs(c - k) <= W for c in cuts):
                        continue
                    has_flow_fail = any(not flow_ok[j] for j in range(max(1, k - W // 2), min(n, k + W // 2 + 1)))
                    if has_flow_fail or d_span[k] > 0.48:
                        cuts.add(k)

    cut_list = sorted(cuts)
    ranges: list[tuple[int, int]] = []
    cur = 0
    for c in cut_list:
        if c > cur:
            ranges.append((cur, c - 1))
        cur = c
    if cur <= n - 1:
        ranges.append((cur, n - 1))
    return ranges
