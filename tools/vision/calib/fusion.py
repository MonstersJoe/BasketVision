"""Shot anchor filtering, flow-anchor fusion, PCHIP+C2 smoothing, PTZ trimming, and FrameCache step estimation."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

from .court_geometry import (
    DEFAULT_COURT_L,
    DEFAULT_COURT_W,
    implied_focal_px,
    sanity_check_h,
    visible_image_grid,
)


def filter_shot_anchors_by_focal(anchors: dict[int, Any], fw: int, fh: int) -> dict[int, Any]:
    """Reject degenerate anchors whose implied focal length deviates >38% from shot median."""
    if len(anchors) < 4:
        return anchors
    f_map: dict[int, float] = {}
    for fi, val in anchors.items():
        H = val[0]
        f_est = val[3] if len(val) >= 4 and val[3] is not None else implied_focal_px(H, fw, fh)
        if f_est is not None and 0.45 * fw <= f_est <= 5.5 * fw:
            f_map[fi] = float(f_est)
    if len(f_map) < 4:
        return anchors
    f_med = float(np.median(list(f_map.values())))
    kept: dict[int, Any] = {}
    for fi, val in anchors.items():
        fe = f_map.get(fi)
        if fe is None or (0.62 * f_med <= fe <= 1.38 * f_med):
            kept[fi] = val
    return kept if len(kept) >= 2 else anchors


def _cosine_smooth_1d(arr: np.ndarray, half_w: int) -> np.ndarray:
    """Zero-phase raised-cosine C2 smoother with linear-reflection padding (zero boundary curvature kink)."""
    if half_w <= 0 or len(arr) < 2 * half_w + 3:
        return arr
    k = np.arange(-half_w, half_w + 1, dtype=np.float64)
    w = 0.5 * (1.0 + np.cos(math.pi * k / float(half_w + 1)))
    w /= w.sum()
    left_pad = 2.0 * arr[0] - arr[half_w:0:-1]
    right_pad = 2.0 * arr[-1] - arr[-2 : -half_w - 2 : -1]
    return np.convolve(np.concatenate([left_pad, arr, right_pad]), w, mode="valid")


def smooth_dense_shot_homographies(
    s0: int,
    e0: int,
    sample_frames: np.ndarray,
    sample_court: np.ndarray,
    sample_rms: np.ndarray,
    fw: int,
    fh: int,
    fps: float,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> dict[int, tuple[np.ndarray, float]]:
    """Upsample 30 Hz 9-pt court-meter tracks to 60 Hz via PCHIP + light C2 smoothing + 9-pt DLT.

    Enforces `sanity_check_h` (including C++ `checkCalibH` parity) on every returned frame.
    """
    img_grid = visible_image_grid(fw, fh)
    n_pts = len(img_grid)
    dim = n_pts * 2
    n = len(sample_frames)
    if n < 1:
        return {}
    flat = sample_court.reshape(n, dim).astype(np.float64).copy()

    # 1. Suppress isolated single-sample spikes (> 0.65 m deviation from neighbor midpoint)
    if n >= 5:
        for k in range(1, n - 1):
            mid = 0.5 * (flat[k - 1] + flat[k + 1])
            if float(np.max(np.abs(flat[k] - mid))) > 0.65:
                flat[k] = mid

    # 2. Sample-rate SavGol (~0.30s window, poly=2 preserves linear + quadratic pans with zero lag)
    flow_hz = fps / max(1.0, float(np.median(np.diff(sample_frames)))) if n >= 2 else 30.0
    win = max(7, int(round(0.30 * flow_hz)))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    if win >= 5:
        for c in range(dim):
            flat[:, c] = savgol_filter(flat[:, c], window_length=win, polyorder=2)

    # 3. Upsample to every integer frame via shape-preserving PCHIP
    f_first, f_last = int(sample_frames[0]), int(sample_frames[-1])
    dense_f = np.arange(f_first, f_last + 1, dtype=np.int64)
    m = len(dense_f)
    dense_flat = np.empty((m, dim), dtype=np.float64)
    if n >= 4:
        for c in range(dim):
            dense_flat[:, c] = PchipInterpolator(sample_frames, flat[:, c])(dense_f)
        dense_rms = np.interp(dense_f, sample_frames, sample_rms)
    elif n >= 2:
        for c in range(dim):
            dense_flat[:, c] = np.interp(dense_f, sample_frames, flat[:, c])
        dense_rms = np.interp(dense_f, sample_frames, sample_rms)
    else:
        dense_flat[:] = flat[0]
        dense_rms = np.full(m, float(sample_rms[0]), dtype=np.float64)

    # 4. Dense SavGol (~0.45s, poly=2 zero-lag pan/accel preservation) + linear-padded raised-cosine C2 finish (~0.13s)
    win_d = max(9, int(round(0.45 * fps)))
    if win_d % 2 == 0:
        win_d += 1
    win_d = min(win_d, m if m % 2 == 1 else m - 1)
    if win_d >= 5:
        for c in range(dim):
            dense_flat[:, c] = savgol_filter(dense_flat[:, c], window_length=win_d, polyorder=2)
    hw_c = max(4, int(round(0.13 * fps)))
    if m >= 2 * hw_c + 3:
        for c in range(dim):
            dense_flat[:, c] = _cosine_smooth_1d(dense_flat[:, c], hw_c)

    dense_court = dense_flat.reshape(m, n_pts, 2)
    result: dict[int, tuple[np.ndarray, float]] = {}
    last_good: tuple[np.ndarray, float] | None = None
    for idx, fi in enumerate(dense_f):
        Hf, _ = cv2.findHomography(dense_court[idx].astype(np.float32), img_grid, 0)
        if Hf is not None and sanity_check_h(Hf, fw, fh, court_l=court_l, court_w=court_w):
            last_good = (Hf / Hf[2, 2], float(dense_rms[idx]))
            result[int(fi)] = last_good
        elif last_good is not None:
            result[int(fi)] = last_good

    if result:
        first_ok = min(result.keys())
        last_ok = max(result.keys())
        for fi in range(s0, first_ok):
            result[fi] = result[first_ok]
        for fi in range(last_ok + 1, e0 + 1):
            result[fi] = result[last_ok]
    return result


def fuse_shot_flow_and_anchors(
    s0: int,
    e0: int,
    flow_frames: list[int],
    flow_dhs: list[np.ndarray | None],
    flow_shifts: list[float],
    anchors: dict[int, Any],
    fw: int,
    fh: int,
    fps: float,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
    max_fallback_span_s: float = 2.0,
) -> dict[int, tuple[np.ndarray, float]]:
    """Fuse 4-DOF spherical rotational+zoom flow with 10 Hz anchors on the wide 9-pt visible floor grid.

    Uses local incremental dH chaining over a sharp ±0.65s window (`decay_s = 0.28s`) with MAD-gated
    weighted consensus in court meters, then 60 Hz PCHIP + light C2 smoothing + 9-pt DLT reconstruction.
    """
    n = len(flow_frames)
    if n < 2:
        return {}

    img_grid = visible_image_grid(fw, fh)
    n_pts = len(img_grid)
    anchors = filter_shot_anchors_by_focal(anchors, fw, fh)
    anc_by_k: dict[int, tuple[np.ndarray, float, float]] = {}
    for k, fi in enumerate(flow_frames):
        if fi in anchors:
            H_j = anchors[fi][0]
            try:
                inv_j = np.linalg.inv(H_j)
                if np.all(np.isfinite(inv_j)):
                    anc_by_k[k] = (inv_j, float(anchors[fi][1]), float(anchors[fi][2]))
            except np.linalg.LinAlgError:
                pass
    if not anc_by_k:
        return {}

    # Pre-compute inverse of each single-step dH for fast local backward chaining
    flow_dh_invs: list[np.ndarray | None] = [None] * n
    for k in range(1, n):
        dH = flow_dhs[k]
        if dH is not None:
            try:
                inv_d = np.linalg.inv(dH)
                if np.all(np.isfinite(inv_d)):
                    flow_dh_invs[k] = inv_d
            except np.linalg.LinAlgError:
                pass

    fused_court = np.full((n, n_pts, 2), np.nan, dtype=np.float64)
    fused_rms = np.full(n, 2.5, dtype=np.float64)

    def _check_warped_grid(cpts: np.ndarray) -> bool:
        if not np.all(np.isfinite(cpts)):
            return False
        if (float(cpts[:, 0].min()) < -45.0 or float(cpts[:, 0].max()) > court_l + 45.0
                or float(cpts[:, 1].min()) < -75.0 or float(cpts[:, 1].max()) > court_w + 35.0):
            return False
        # Top & bottom rows left->right; left & right cols top->bottom
        if float(cpts[2, 0] - cpts[0, 0]) < 1.5 or float(cpts[8, 0] - cpts[6, 0]) < 1.5:
            return False
        if float(cpts[6, 1] - cpts[0, 1]) < 1.5 or float(cpts[8, 1] - cpts[2, 1]) < 1.5:
            return False
        return True

    def collect_warped(
        k: int,
        max_span_f: int,
        decay_s: float,
    ) -> tuple[list[np.ndarray], list[float], list[float]]:
        fi_k = flow_frames[k]
        warped_c: list[np.ndarray] = []
        weights: list[float] = []
        rmss: list[float] = []

        def add_anchor(j: int, W_k_to_j: np.ndarray) -> None:
            inv_j, rms_j, qual_j = anc_by_k[j]
            inv_H_at_k = inv_j @ W_k_to_j
            hom = np.concatenate([img_grid.astype(np.float64), np.ones((n_pts, 1), dtype=np.float64)], axis=1)
            p = hom @ inv_H_at_k.T
            w = p[:, 2]
            if not np.all(np.isfinite(p)) or np.any(np.abs(w) < 1e-9) or float(np.min(w) * np.max(w)) <= 0.0:
                return
            cpts = p[:, :2] / w[:, None]
            if _check_warped_grid(cpts):
                dt_s = abs(flow_frames[j] - fi_k) / max(fps, 1.0)
                wt = qual_j * math.exp(-dt_s / decay_s)
                warped_c.append(cpts)
                weights.append(max(1e-4, wt))
                rmss.append(rms_j)

        if k in anc_by_k:
            add_anchor(k, np.eye(3, dtype=np.float64))

        # Walk backward j = k-1, k-2, ... (B maps image k -> image j)
        B = np.eye(3, dtype=np.float64)
        for j in range(k - 1, -1, -1):
            if fi_k - flow_frames[j] > max_span_f:
                break
            dinv = flow_dh_invs[j + 1]
            if dinv is None:
                break
            B = dinv @ B
            if not np.all(np.isfinite(B)) or abs(B[2, 2]) < 1e-9:
                break
            B /= B[2, 2]
            if j in anc_by_k:
                add_anchor(j, B)

        # Walk forward j = k+1, k+2, ... (F maps image k -> image j)
        F = np.eye(3, dtype=np.float64)
        for j in range(k + 1, n):
            if flow_frames[j] - fi_k > max_span_f:
                break
            dH = flow_dhs[j]
            if dH is None:
                break
            F = dH @ F
            if not np.all(np.isfinite(F)) or abs(F[2, 2]) < 1e-9:
                break
            F /= F[2, 2]
            if j in anc_by_k:
                add_anchor(j, F)

        return warped_c, weights, rmss

    span_move_f = max(12, int(round(0.65 * fps)))
    span_stat_f = max(16, int(round(0.85 * fps)))
    span_fallback_f = max(36, int(round(max(2.0, float(max_fallback_span_s)) * fps)))

    for k in range(n):
        local_shift = flow_shifts[k] if k < len(flow_shifts) else 2.0
        is_static = local_shift < 0.55
        span_f = span_stat_f if is_static else span_move_f
        decay_s = 0.34 if is_static else 0.28

        warped_c, weights, rmss = collect_warped(k, span_f, decay_s)
        if not warped_c:
            warped_c, weights, rmss = collect_warped(k, span_fallback_f, 0.45)
        if not warped_c:
            continue

        C_arr = np.stack(warped_c, axis=0)  # (M, 9, 2) in court meters
        wt = np.array(weights, dtype=np.float64)
        med = np.median(C_arr, axis=0)
        if len(warped_c) >= 3:
            dists = np.median(np.linalg.norm(C_arr - med[None], axis=2), axis=1)
            mad = float(np.median(dists))
            inlier_thr = max(0.18, 2.5 * mad)
            in_m = dists <= inlier_thr
            if np.any(in_m):
                w_in = wt[in_m]
                fused_court[k] = np.sum(C_arr[in_m] * w_in[:, None, None], axis=0) / np.sum(w_in)
                fused_rms[k] = float(np.median(np.array(rmss)[in_m]))
            else:
                fused_court[k] = med
                fused_rms[k] = float(np.median(rmss))
        else:
            fused_court[k] = np.sum(C_arr * wt[:, None, None], axis=0) / np.sum(wt)
            fused_rms[k] = float(np.median(rmss))

    dim = n_pts * 2
    valid_k = np.where(np.all(np.isfinite(fused_court.reshape(n, dim)), axis=1))[0]
    if len(valid_k) < 1:
        return {}
    flat = fused_court.reshape(n, dim)
    for c in range(dim):
        flat[:, c] = np.interp(np.arange(n), valid_k, flat[valid_k, c])
    fused_rms = np.interp(np.arange(n), valid_k, fused_rms[valid_k])

    return smooth_dense_shot_homographies(
        s0, e0, np.array(flow_frames, dtype=np.int64), flat.reshape(n, n_pts, 2), fused_rms,
        fw, fh, fps, court_l=court_l, court_w=court_w,
    )


def _trim_and_split_by_ptz(
    flow_frames: list[int],
    kp_eval: dict[int, dict[str, Any]],
    fps: float,
    seed_frames: set[int] | None = None,
) -> list[tuple[int, int]]:
    """Split a visual sub-shot ONLY on sustained high-error non-broadcast runs (>=1.4s, err>40px) and trim bad edges.

    Never splits visually-continuous broadcast shots on brief player occlusions (<4 KPs or transient ~18px frames).

    Args:
        flow_frames: Sorted frame indices in this visual sub-shot.
        kp_eval: Dict mapping frame_idx -> dict with 'is_valid_main', 'all_med_err', 'has_kps'.
        fps: Video frame rate.

    Returns:
        List of cleaned inclusive index ranges (k_start, k_end) into `flow_frames`.
    """
    n = len(flow_frames)
    if n < 2:
        return []
    kp_k_list = [k for k, fi in enumerate(flow_frames) if fi in kp_eval]
    if not kp_k_list:
        return []

    min_shot_f = int(round(0.50 * fps))
    if seed_frames:
        has_valid_seed = any(
            (fi in seed_frames) and kp_eval.get(fi, {}).get("is_valid_main", False)
            for fi in flow_frames
        )
        if has_valid_seed:
            # Visual continuity across `flow_frames` was already established by
            # `split_shot_on_visual_cuts`; exempt seed-rescued shots from destructive
            # raw-KP `all_med_err > 40px` splitting/edge-trimming so optical-flow
            # propagation around the manual seed anchor is never dropped.
            if (flow_frames[-1] - flow_frames[0]) >= min_shot_f:
                return [(0, n - 1)]
            return []

    def _is_hard_non_broadcast(k_idx: int) -> bool:
        ev = kp_eval[flow_frames[k_idx]]
        return bool((not ev["is_valid_main"]) and ev.get("has_kps", False) and ev["all_med_err"] > 40.0)

    # Split interior ONLY on sustained high-error non-broadcast runs (>= 1.4s with >= 5 high-error KP frames)
    bad_run_min_f = int(round(1.40 * fps))
    splits: list[tuple[int, int]] = []
    cur_start_k = 0
    i = 0
    while i < len(kp_k_list):
        if _is_hard_non_broadcast(kp_k_list[i]):
            j = i
            hard_cnt = 1
            while j + 1 < len(kp_k_list):
                ev_n = kp_eval[flow_frames[kp_k_list[j + 1]]]
                if ev_n["is_valid_main"] or (ev_n.get("has_kps", False) and ev_n["all_med_err"] <= 28.0):
                    break
                if _is_hard_non_broadcast(kp_k_list[j + 1]):
                    hard_cnt += 1
                j += 1
            bad_span_f = flow_frames[kp_k_list[j]] - flow_frames[kp_k_list[i]]
            if bad_span_f >= bad_run_min_f and hard_cnt >= 5:
                prev_end_k = kp_k_list[i - 1] if i > 0 else -1
                if prev_end_k >= cur_start_k:
                    splits.append((cur_start_k, prev_end_k))
                cur_start_k = kp_k_list[j + 1] if (j + 1 < len(kp_k_list)) else n
            i = j + 1
        else:
            i += 1
    if cur_start_k <= n - 1:
        splits.append((cur_start_k, n - 1))

    # Trim leading/trailing non-broadcast/occluded fringes that contain high-error (>30px) KP detections
    cleaned: list[tuple[int, int]] = []
    for a_k, b_k in splits:
        sub_kps = [k for k in kp_k_list if a_k <= k <= b_k]
        good_ks = [k for k in sub_kps if kp_eval[flow_frames[k]]["is_valid_main"]]
        has_seed = bool(seed_frames) and any(flow_frames[k] in seed_frames for k in range(a_k, b_k + 1))
        if len(good_ks) < (1 if has_seed else 2):
            continue

        # Trim leading edge if high-error (>35px) frames appear in the opening 2.5s (e.g., dissolve/banner tail)
        k_lo = a_k
        edge_win_f = int(round(2.50 * fps))
        open_bad_idxs = [
            idx_s for idx_s, ks in enumerate(sub_kps)
            if (flow_frames[ks] - flow_frames[a_k]) <= edge_win_f
            and (not kp_eval[flow_frames[ks]]["is_valid_main"])
            and kp_eval[flow_frames[ks]].get("has_kps", False)
            and kp_eval[flow_frames[ks]]["all_med_err"] > 35.0
        ]
        if len(open_bad_idxs) >= 2:
            after_last_bad = open_bad_idxs[-1] + 1
            for idx_s in range(after_last_bad, len(sub_kps)):
                if kp_eval[flow_frames[sub_kps[idx_s]]]["is_valid_main"]:
                    k_lo = sub_kps[idx_s]
                    break
        elif open_bad_idxs and open_bad_idxs[0] == 0:
            for idx_s in range(open_bad_idxs[-1] + 1, len(sub_kps)):
                if kp_eval[flow_frames[sub_kps[idx_s]]]["is_valid_main"]:
                    k_lo = sub_kps[idx_s]
                    break

        # Trim trailing edge if high-error (>35px) frames appear in the closing 2.5s
        k_hi = b_k
        close_bad_idxs = [
            idx_s for idx_s, ks in enumerate(sub_kps)
            if (flow_frames[b_k] - flow_frames[ks]) <= edge_win_f
            and (not kp_eval[flow_frames[ks]]["is_valid_main"])
            and kp_eval[flow_frames[ks]].get("has_kps", False)
            and kp_eval[flow_frames[ks]]["all_med_err"] > 35.0
        ]
        if len(close_bad_idxs) >= 2:
            before_first_bad = close_bad_idxs[0] - 1
            for idx_s in range(before_first_bad, -1, -1):
                if kp_eval[flow_frames[sub_kps[idx_s]]]["is_valid_main"]:
                    k_hi = sub_kps[idx_s]
                    break
        elif close_bad_idxs and close_bad_idxs[-1] == len(sub_kps) - 1:
            for idx_s in range(close_bad_idxs[0] - 1, -1, -1):
                if kp_eval[flow_frames[sub_kps[idx_s]]]["is_valid_main"]:
                    k_hi = sub_kps[idx_s]
                    break

        if k_hi > k_lo and (flow_frames[k_hi] - flow_frames[k_lo]) >= min_shot_f:
            cleaned.append((k_lo, k_hi))
    return cleaned


def estimate_mjpg_live_step(
    idx_bytes: bytes,
    shots: list[Any],
    max_shots: int = 8,
) -> float | None:
    """Estimate the median unique-frame step (in frames) inside `frames.idx` across the first shots.

    Inputs:
      idx_bytes: raw `frames.idx` bytes (`<QII` = 16 bytes/frame: byte_offset, byte_size, flags).
      shots: list of `[start_frame, end_frame]` inclusive live-play shot ranges (0-based frame indices).
      max_shots: maximum number of shots to inspect.

    Returns:
      Median frame step between consecutive distinct `(offset, size)` JPEG entries across sampled
      live shots (units: video frames), or `None` if no multi-frame shot intervals are available.
    """
    if not idx_bytes or (len(idx_bytes) % 16) != 0:
        return None
    idx_dtype = np.dtype([("offset", "<u8"), ("size", "<u4"), ("flags", "<u4")])
    idx_arr = np.frombuffer(idx_bytes, dtype=idx_dtype)
    n_idx = int(len(idx_arr))
    if n_idx < 2:
        return None

    steps: list[float] = []
    for s0_raw, e0_raw in shots[:max(1, int(max_shots))]:
        s0 = max(0, int(s0_raw))
        e0 = min(n_idx - 1, int(e0_raw))
        if e0 <= s0:
            continue
        sub = idx_arr[s0:e0 + 1]
        diffs = (sub["offset"][1:] != sub["offset"][:-1]) | (sub["size"][1:] != sub["size"][:-1])
        change_idx = np.flatnonzero(diffs) + 1
        if len(change_idx) == 0:
            steps.append(float(len(sub)))
            continue
        anchors = np.concatenate(([0], change_idx))
        if len(anchors) >= 2:
            steps.extend(np.diff(anchors).astype(np.float64).tolist())

    if not steps:
        return None
    return float(np.median(np.asarray(steps, dtype=np.float64)))
