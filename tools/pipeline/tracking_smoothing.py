"""Crowd filtering, anisotropic kinematic smoothing, Hermite occlusion bridging, and track selection."""

from __future__ import annotations

from bisect import bisect_left
import math
from typing import Any, Sequence

import numpy as np
from scipy.signal import medfilt, savgol_filter

from .config import box_iou, project_pt


_COS_KERNEL_CACHE: dict[int, np.ndarray] = {}


def ppm_at(H: np.ndarray, cx: float, cy: float) -> float:
    """Compute local pixels-per-meter scale at court coordinates `(cx, cy)` via homography `H`."""
    p0 = project_pt(H, cx - 0.5, cy)
    p1 = project_pt(H, cx + 0.5, cy)
    if p0 is None or p1 is None:
        return 45.0
    return max(1.0, math.hypot(p1[0] - p0[0], p1[1] - p0[1]))


def filter_crowd_detections(
    fi: int,
    dets: list[tuple[Any, ...]],
    fwd_h_map: dict[int, np.ndarray],
) -> list[tuple[Any, ...]]:
    """Tuned perspective height + sideline shield that kills seated fans without dropping crouched players."""
    H = fwd_h_map.get(fi)
    if H is None or not dets:
        return []
    h00, h01, h02 = float(H[0, 0]), float(H[0, 1]), float(H[0, 2])
    h10, h11, h12 = float(H[1, 0]), float(H[1, 1]), float(H[1, 2])
    h20, h21, h22 = float(H[2, 0]), float(H[2, 1]), float(H[2, 2])
    norms: list[float] = []
    int_norms: list[float] = []
    hi_norms: list[float] = []
    for d in dets:
        cx_d, cy_d = float(d[6]), float(d[7])
        x0 = cx_d - 0.5
        x1 = cx_d + 0.5
        w0 = h20 * x0 + h21 * cy_d + h22
        w1 = h20 * x1 + h21 * cy_d + h22
        if abs(w0) < 1e-9 or abs(w1) < 1e-9:
            ppm = 45.0
        else:
            iw0 = 1.0 / w0
            iw1 = 1.0 / w1
            dx = (h00 * x1 + h01 * cy_d + h02) * iw1 - (h00 * x0 + h01 * cy_d + h02) * iw0
            dy = (h10 * x1 + h11 * cy_d + h12) * iw1 - (h10 * x0 + h11 * cy_d + h12) * iw0
            ppm = math.hypot(dx, dy)
            if ppm < 1.0:
                ppm = 1.0
        nr = float(d[3]) / ppm
        norms.append(nr)
        if 1.0 <= cy_d <= 13.5 and d[8] >= 0.55:
            int_norms.append(nr)
        if 0.3 <= cy_d <= 14.5 and d[8] >= 0.45:
            hi_norms.append(nr)
    if len(int_norms) >= 3:
        int_norms.sort()
        mid = len(int_norms) >> 1
        med_r = int_norms[mid] if (len(int_norms) & 1) else 0.5 * (int_norms[mid - 1] + int_norms[mid])
    elif hi_norms:
        hi_norms.sort()
        mid = len(hi_norms) >> 1
        med_r = hi_norms[mid] if (len(hi_norms) & 1) else 0.5 * (hi_norms[mid - 1] + hi_norms[mid])
    else:
        med_r = 2.2

    kept: list[tuple[Any, ...]] = []
    for d, nr in zip(dets, norms):
        bx, by, bw, bh, fx, fy, cx, cy, cf, ts, lab, cref = d
        rel_h = nr / max(0.8, med_r)
        ar = bh / max(1.0, bw)
        if cy > 15.22 or cy < -0.18 or cx < -0.25 or cx > 28.90:
            continue
        # Tuned floor: inside paint/interior (1.2..13.0m) allow crouched/rebounding players down to 0.42;
        # near perimeter keep stricter 0.48 to block foreground fan heads (~0.34)
        min_rel_h = 0.42 if (1.20 <= cy <= 13.00 and 1.00 <= cx <= 27.65) else 0.48
        if rel_h < min_rel_h:
            continue
        if cy >= 13.40:
            if rel_h < 0.64:
                continue
            if cy >= 14.35 and (rel_h < 0.72 or cf < 0.40):
                continue
            if cy >= 14.70 and (ar < 1.30 or cf < 0.55 or abs(ts) < 0.18 or rel_h < 0.78):
                continue
            if abs(ts) < 0.16 and cf < 0.50:
                continue
        if cy <= 0.30:
            if cf < 0.50 or abs(ts) < 0.18 or rel_h < 0.70:
                continue
        if cx <= 0.20 or cx >= 28.45:
            if cf < 0.45 or rel_h < 0.68:
                continue
        kept.append(d)
    return kept


def _cosine_zero_phase(arr: np.ndarray, half_w: int) -> np.ndarray:
    """Zero-phase raised-cosine smoothing (preserves endpoints and eliminates C0 kinks)."""
    n = len(arr)
    if half_w <= 0 or n < 3:
        return arr
    w = _COS_KERNEL_CACHE.get(half_w)
    if w is None:
        k = np.arange(-half_w, half_w + 1, dtype=np.float64)
        w = 0.5 * (1.0 + np.cos(math.pi * k / float(half_w + 1)))
        w /= w.sum()
        _COS_KERNEL_CACHE[half_w] = w
    padded = np.pad(arr, (half_w, half_w), mode="edge")
    return np.convolve(padded, w, mode="valid")


def _smooth_contiguous_segment(seg: list[tuple[Any, ...]], fps: float) -> list[tuple[Any, ...]]:
    """Anisotropic zero-phase kinematics on a contiguous (df == 1) segment:
    spike clamp -> short median -> X/Y SavGol -> velocity guard -> 2-pass C2 raised-cosine finish."""
    n = len(seg)
    if n < 3:
        return seg
    arr_cx = np.array([r[7] for r in seg], dtype=np.float64)
    arr_cy = np.array([r[8] for r in seg], dtype=np.float64)
    arr_fx = np.array([r[5] for r in seg], dtype=np.float64)
    arr_fy = np.array([r[6] for r in seg], dtype=np.float64)
    dt1 = 1.0 / max(fps, 1.0)

    spike_thr = 10.5 * dt1 + 0.14
    d_adj = np.hypot(np.diff(arr_cx), np.diff(arr_cy))
    if np.any((d_adj[:-1] > spike_thr) & (d_adj[1:] > spike_thr)):
        for i in range(1, n - 1):
            dp = math.hypot(arr_cx[i] - arr_cx[i - 1], arr_cy[i] - arr_cy[i - 1])
            dn = math.hypot(arr_cx[i + 1] - arr_cx[i], arr_cy[i + 1] - arr_cy[i])
            if dp > spike_thr and dn > spike_thr:
                arr_cx[i] = 0.5 * (arr_cx[i - 1] + arr_cx[i + 1])
                arr_cy[i] = 0.5 * (arr_cy[i - 1] + arr_cy[i + 1])
                arr_fx[i] = 0.5 * (arr_fx[i - 1] + arr_fx[i + 1])
                arr_fy[i] = 0.5 * (arr_fy[i - 1] + arr_fy[i + 1])

    # 2. Short median filter (~0.08s) kills 1-3 frame vertical foot swaps before polynomial fitting
    k_med = max(3, int(round(0.08 * fps)))
    if k_med % 2 == 0:
        k_med += 1
    if n >= k_med + 2:
        arr_cx = medfilt(arr_cx, kernel_size=k_med)
        arr_cy = medfilt(arr_cy, kernel_size=k_med)

    # 3. Anisotropic zero-phase SavGol: crisp lateral X (~0.20s), full-stride perspective Y (~0.44s)
    win_x = max(5, int(round(0.20 * fps)))
    win_y = max(7, int(round(0.44 * fps)))
    if win_x % 2 == 0:
        win_x += 1
    if win_y % 2 == 0:
        win_y += 1
    wx_use = min(win_x, n if n % 2 == 1 else n - 1)
    wy_use = min(win_y, n if n % 2 == 1 else n - 1)
    if wx_use >= 5:
        stacked_x = savgol_filter(np.vstack((arr_cx, arr_fx, arr_fy)), window_length=wx_use, polyorder=2, axis=1)
        arr_cx, arr_fx, arr_fy = stacked_x[0], stacked_x[1], stacked_x[2]
    if wy_use >= 5:
        arr_cy = savgol_filter(arr_cy, window_length=wy_use, polyorder=2)

    max_step = 10.8 * dt1
    if np.any(np.hypot(np.diff(arr_cx), np.diff(arr_cy)) > max_step):
        for i in range(1, n):
            dx = arr_cx[i] - arr_cx[i - 1]
            dy = arr_cy[i] - arr_cy[i - 1]
            d = math.hypot(dx, dy)
            if d > max_step and d > 1e-6:
                s = max_step / d
                arr_cx[i] = arr_cx[i - 1] + dx * s
                arr_cy[i] = arr_cy[i - 1] + dy * s

    # 5. Two-pass zero-phase raised-cosine C2 finish (matches wasdal_seg +/-0.24s Y kernel, kills 30Hz ripples)
    hx = max(3, int(round(0.16 * fps)))
    hy = max(4, int(round(0.24 * fps)))
    if n >= 2 * hx + 3:
        arr_cx = _cosine_zero_phase(_cosine_zero_phase(arr_cx, hx), max(3, int(round(0.11 * fps))))
    if n >= 2 * hy + 3:
        arr_cy = _cosine_zero_phase(_cosine_zero_phase(arr_cy, hy), max(4, int(round(0.15 * fps))))

    max_step_f = 11.2 * dt1
    if np.any(np.hypot(np.diff(arr_cx), np.diff(arr_cy)) > max_step_f):
        for i in range(1, n):
            dx = arr_cx[i] - arr_cx[i - 1]
            dy = arr_cy[i] - arr_cy[i - 1]
            d = math.hypot(dx, dy)
            if d > max_step_f and d > 1e-6:
                s = max_step_f / d
                arr_cx[i] = arr_cx[i - 1] + dx * s
                arr_cy[i] = arr_cy[i - 1] + dy * s

    cx_l = arr_cx.tolist()
    cy_l = arr_cy.tolist()
    fx_l = arr_fx.tolist()
    fy_l = arr_fy.tolist()
    return [
        (r[0], r[1], r[2], r[3], r[4], fx_l[i], fy_l[i], cx_l[i], cy_l[i], r[9], r[10], *r[11:])
        for i, r in enumerate(seg)
    ]


def smooth_track_series(frames_list: list[tuple[Any, ...]], fps: float) -> list[tuple[Any, ...]]:
    """Split into contiguous (df == 1) segments so filters never bleed across unbridged gaps."""
    if len(frames_list) < 3:
        return frames_list
    segs: list[list[tuple[Any, ...]]] = [[frames_list[0]]]
    for r in frames_list[1:]:
        if r[0] == segs[-1][-1][0] + 1:
            segs[-1].append(r)
        else:
            segs.append([r])
    out: list[tuple[Any, ...]] = []
    for seg in segs:
        out.extend(_smooth_contiguous_segment(seg, fps))
    return out


def _bridge_distance_cap_m(dt_s: float) -> float:
    """Maximum allowed court displacement (meters) for an occlusion bridge of duration dt_s (seconds).

    Aligned with Tier-1 (<=0.75 s) and Tier-2 (0.75..1.35 s) reconnect gates with SavGol headroom.
    """
    if dt_s <= 0.75:
        return min(3.95, 1.35 + 4.2 * dt_s)
    return min(3.20, 1.15 + 2.0 * dt_s)


def _obs_window_velocity(
    obs: list[tuple[Any, ...]],
    idx: int,
    fps: float,
    backward: bool = True,
    win_s: float = 0.20,
    max_step_f: int | None = None,
) -> tuple[float, float] | None:
    """Estimate court velocity (vx, vy) in m/s at obs[idx] over a ~0.20 s window.

    Inputs:
      obs: time-sorted list of (fi, bx, by, bw, bh, fx, fy, cx, cy, conf) tuples, (cx, cy) in meters.
      idx: anchor observation index in obs.
      fps: frame rate in Hz.
      backward: True to look backward (entry velocity), False to look forward (exit velocity).
      win_s: target lookback/lookahead duration in seconds.
      max_step_f: max allowed frame gap between consecutive observations inside the window.
    Returns:
      (vx_ms, vy_ms) in court m/s, or None when no valid neighbor exists within max_step_f.
    """
    n = len(obs)
    if n < 2 or idx < 0 or idx >= n:
        return None
    fps_eff = max(float(fps), 1.0)
    target_f = max(2, int(round(win_s * fps_eff)))
    max_win_f = max(target_f + 2, int(round(max(win_s * 1.6, 0.32) * fps_eff)))
    step_lim = max_step_f if max_step_f is not None else max(4, int(round(0.20 * fps_eff)))
    f_anchor = int(obs[idx][0])
    step_dir = -1 if backward else 1
    best_j: int | None = None
    prev_f = f_anchor
    k = idx + step_dir
    while 0 <= k < n:
        fk = int(obs[k][0])
        df_step = abs(fk - prev_f)
        df_tot = abs(fk - f_anchor)
        if df_step > step_lim or df_tot > max_win_f:
            break
        best_j = k
        prev_f = fk
        if df_tot >= target_f:
            break
        k += step_dir
    if best_j is None:
        return None
    dt = abs(int(obs[idx][0]) - int(obs[best_j][0])) / fps_eff
    if dt <= 1e-6:
        return None
    if backward:
        return (
            float(obs[idx][7] - obs[best_j][7]) / dt,
            float(obs[idx][8] - obs[best_j][8]) / dt,
        )
    return (
        float(obs[best_j][7] - obs[idx][7]) / dt,
        float(obs[best_j][8] - obs[idx][8]) / dt,
    )


def _damp_monotone_tangent(v_raw_ms: float, v_chord_ms: float, max_speed_ms: float = 10.5) -> float:
    """PCHIP-style monotone tangent damping (m/s) toward chord velocity to guarantee zero Hermite overshoot."""
    if v_raw_ms * v_chord_ms <= 0.0:
        return 0.0
    cap = min(max_speed_ms, 1.35 * abs(v_chord_ms) + 0.04)
    return math.copysign(min(abs(v_raw_ms), cap), v_chord_ms)


def _compute_bridge_tangents_f(
    obs_left: list[tuple[Any, ...]],
    idx_left: int,
    obs_right: list[tuple[Any, ...]],
    idx_right: int,
    est_thr: int,
    fps: float,
) -> tuple[float, float, float, float, tuple[float, float] | None]:
    """Compute damped monotone Hermite tangents (vx0, vy0, vx1, vy1) in m/frame plus raw entry v0 (m/s)."""
    o0 = obs_left[idx_left]
    o1 = obs_right[idx_right]
    gap = max(1, int(o1[0] - o0[0]))
    fps_eff = max(float(fps), 1.0)
    dt = gap / fps_eff
    vx_c_ms = float(o1[7] - o0[7]) / dt
    vy_c_ms = float(o1[8] - o0[8]) / dt
    step_lim = max(est_thr, int(round(0.20 * fps_eff)))
    v0_raw = _obs_window_velocity(obs_left, idx_left, fps_eff, backward=True, win_s=0.20, max_step_f=step_lim)
    v1_raw = _obs_window_velocity(obs_right, idx_right, fps_eff, backward=False, win_s=0.20, max_step_f=step_lim)
    vx0_ms = _damp_monotone_tangent(v0_raw[0], vx_c_ms) if v0_raw is not None else float(np.clip(vx_c_ms, -10.5, 10.5))
    vy0_ms = _damp_monotone_tangent(v0_raw[1], vy_c_ms) if v0_raw is not None else float(np.clip(vy_c_ms, -10.5, 10.5))
    vx1_ms = _damp_monotone_tangent(v1_raw[0], vx_c_ms) if v1_raw is not None else float(np.clip(vx_c_ms, -10.5, 10.5))
    vy1_ms = _damp_monotone_tangent(v1_raw[1], vy_c_ms) if v1_raw is not None else float(np.clip(vy_c_ms, -10.5, 10.5))
    return vx0_ms / fps_eff, vy0_ms / fps_eff, vx1_ms / fps_eff, vy1_ms / fps_eff, v0_raw


def _has_endpoint_occluder(
    o_ep: Sequence[Any],
    own_obs_by_f: dict[int, Sequence[Any]],
    filtered_dets_by_frame: dict[int, list[tuple[Any, ...]]],
    half_win: int = 4,
    dist_m: float = 1.65,
    min_iou: float = 0.12,
) -> bool:
    """Check if another crowd-filtered player exists within +/-half_win frames of endpoint o_ep.

    Inputs:
      o_ep: endpoint observation (fi, bx, by, bw, bh, fx, fy, cx, cy, conf); bbox in px, court in m.
      own_obs_by_f: {fi: obs_tuple} for the owning track so its own box is excluded.
      filtered_dets_by_frame: {fi: list[filtered_det]} from filter_crowd_detections.
    Returns:
      True iff another player lies within dist_m (meters) or box_iou >= min_iou within +/-half_win frames.
    """
    if not filtered_dets_by_frame:
        return False
    f_ep = int(o_ep[0])
    ep_box = o_ep[1:5]
    ep_cx, ep_cy = float(o_ep[7]), float(o_ep[8])
    for f_q in range(f_ep - half_win, f_ep + half_win + 1):
        dets_q = filtered_dets_by_frame.get(f_q)
        if not dets_q:
            continue
        own_q = own_obs_by_f.get(f_q)
        for d in dets_q:
            if own_q is not None:
                if (
                    abs(d[0] - own_q[1]) < 0.05
                    and abs(d[1] - own_q[2]) < 0.05
                    and abs(d[2] - own_q[3]) < 0.05
                    and abs(d[3] - own_q[4]) < 0.05
                ) or box_iou(d[:4], own_q[1:5]) >= 0.92:
                    continue
            if math.hypot(d[6] - ep_cx, d[7] - ep_cy) <= dist_m or box_iou(d[:4], ep_box) >= min_iou:
                return True
    return False


def _is_open_air_bridge(
    o0: Sequence[Any],
    o1: Sequence[Any],
    vx0_f: float,
    vy0_f: float,
    vx1_f: float,
    vy1_f: float,
    filtered_dets_by_frame: dict[int, list[tuple[Any, ...]]] | None,
    fps: float,
    fw: int = 1280,
    prox_m: float = 1.55,
    edge_px: float = 90.0,
    max_open_frac: float = 0.50,
) -> bool:
    """Stride-aware crowd-filtered open-air corridor check for medium/long moving bridges.

    Only applies when dt > 0.50 s AND court displacement >= 1.80 m. Samples ONLY frames present
    in filtered_dets_by_frame (handling stride=2 cleanly), skips frames near screen edges
    (x_ctr < edge_px or > fw - edge_px), and checks pure court proximity (<= prox_m meters).
    Returns True (reject bridge) when >= max_open_frac of checked interior frames have no nearby player.
    """
    if not filtered_dets_by_frame:
        return False
    f0, f1 = int(o0[0]), int(o1[0])
    gap = f1 - f0
    if gap <= 1:
        return False
    dt = gap / max(float(fps), 1.0)
    dist = math.hypot(o1[7] - o0[7], o1[8] - o0[8])
    if dt <= 0.50 or dist < 1.80:
        return False
    n_checked = 0
    n_open = 0
    for fm in range(f0 + 1, f1):
        if fm not in filtered_dets_by_frame:
            continue
        u = (fm - f0) / float(gap)
        bx = o0[1] + u * (o1[1] - o0[1])
        bw = o0[3] + u * (o1[3] - o0[3])
        x_ctr = bx + 0.5 * bw
        if x_ctr < edge_px or x_ctr > (fw - edge_px):
            continue
        u2 = u * u
        u3 = u2 * u
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        cx = h00 * o0[7] + h10 * gap * vx0_f + h01 * o1[7] + h11 * gap * vx1_f
        cy = h00 * o0[8] + h10 * gap * vy0_f + h01 * o1[8] + h11 * gap * vy1_f
        n_checked += 1
        dets_fm = filtered_dets_by_frame[fm]
        if not any(math.hypot(d[6] - cx, d[7] - cy) <= prox_m for d in dets_fm):
            n_open += 1
    return n_checked > 0 and (n_open / float(n_checked)) >= max_open_frac


def _should_accept_bridge(
    obs: list[tuple[Any, ...]],
    idx: int,
    bridge_gap: int,
    est_thr: int,
    fps: float,
    filtered_dets_by_frame: dict[int, list[tuple[Any, ...]]] | None = None,
    fw: int = 1280,
) -> tuple[bool, float, float, float, float]:
    """Validate whether gap obs[idx] -> obs[idx+1] should be bridged and return damped tangents (m/frame)."""
    o0 = obs[idx]
    o1 = obs[idx + 1]
    gap = int(o1[0] - o0[0])
    if gap <= 1:
        return True, 0.0, 0.0, 0.0, 0.0
    fps_eff = max(float(fps), 1.0)
    vx0_f, vy0_f, vx1_f, vy1_f, v0_raw = _compute_bridge_tangents_f(obs, idx, obs, idx + 1, est_thr, fps_eff)
    if gap <= est_thr:
        return True, vx0_f, vy0_f, vx1_f, vy1_f
    if gap > bridge_gap:
        return False, 0.0, 0.0, 0.0, 0.0
    dt = gap / fps_eff
    dist = math.hypot(o1[7] - o0[7], o1[8] - o0[8])
    # Preserve brief/stationary same-spot player blinks (e.g. jump or partial leg occlusion where
    # pixel bbox strongly overlaps despite perspective footpoint shift) while still capping <= 3.95 m.
    if box_iou(o0[1:5], o1[1:5]) >= 0.25 and dist <= 3.95:
        return True, vx0_f, vy0_f, vx1_f, vy1_f
    if dist > _bridge_distance_cap_m(dt):
        return False, 0.0, 0.0, 0.0, 0.0
    if dt > 0.35:
        if (dist / dt) > 7.8:
            return False, 0.0, 0.0, 0.0, 0.0
        if v0_raw is not None and dist > 2.0:
            spd0 = math.hypot(v0_raw[0], v0_raw[1])
            vb_x = float(o1[7] - o0[7]) / dt
            vb_y = float(o1[8] - o0[8]) / dt
            spd_b = math.hypot(vb_x, vb_y)
            if spd0 >= 2.2 and spd_b > 1e-6:
                cos_th = (v0_raw[0] * vb_x + v0_raw[1] * vb_y) / (spd0 * spd_b)
                if cos_th < -0.35:
                    return False, 0.0, 0.0, 0.0, 0.0
    if _is_open_air_bridge(o0, o1, vx0_f, vy0_f, vx1_f, vy1_f, filtered_dets_by_frame, fps_eff, fw=fw):
        return False, 0.0, 0.0, 0.0, 0.0
    return True, vx0_f, vy0_f, vx1_f, vy1_f


def _bridge_hermite(
    obs: list[tuple[Any, ...]],
    bridge_gap: int,
    est_thr: int,
    fps: float = 30.0,
    filtered_dets_by_frame: dict[int, list[tuple[Any, ...]]] | None = None,
    fw: int = 1280,
) -> list[tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]]:
    """Expand observation sequence into split-on-reject dense per-frame segments using damped monotone Hermite.

    Whenever any gap > est_thr is rejected (exceeds bridge_gap, court distance cap, kinematics, or open-air
    corridor guard), obs is cleanly split into separate independent segments so ZERO internal df > 1 holes
    ever occur inside any returned segment.

    Inputs:
      obs: time-sorted list of (fi, bx, by, bw, bh, fx, fy, cx, cy, conf) tuples (px & court meters).
      bridge_gap: max frame gap allowed for occlusion bridging.
      est_thr: frame gap threshold above which interpolated frames carry est_fl=1.
      fps: frame rate in Hz.
      filtered_dets_by_frame: optional crowd-filtered per-frame detections for open-air guard.
      fw: frame width in pixels.
    Returns:
      List of (sub_obs, dense_frames) pairs where every dense_frames element is a 12-tuple
      (fm, bx, by, bw, bh, fx, fy, cx, cy, cf, est_fl, bridge_dur_s) with strict df == 1 continuity.
    """
    if not obs:
        return []
    # Deduplicate same-frame obs defensively (keep highest confidence)
    dedup: list[tuple[Any, ...]] = []
    for o in obs:
        if dedup and int(o[0]) == int(dedup[-1][0]):
            if float(o[9]) > float(dedup[-1][9]):
                dedup[-1] = o
        else:
            dedup.append(o)

    fps_eff = max(float(fps), 1.0)
    # 1. Split obs wherever a gap > est_thr is rejected
    sub_obs_groups: list[list[tuple[Any, ...]]] = [[dedup[0]]]
    for idx in range(len(dedup) - 1):
        ok, *_ = _should_accept_bridge(
            dedup, idx, bridge_gap, est_thr, fps_eff, filtered_dets_by_frame=filtered_dets_by_frame, fw=fw
        )
        if ok:
            sub_obs_groups[-1].append(dedup[idx + 1])
        else:
            sub_obs_groups.append([dedup[idx + 1]])

    # 2. Build dense df == 1 series per split segment using tangents computed strictly inside each segment
    results: list[tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]] = []
    for sub_obs in sub_obs_groups:
        dense: list[tuple[Any, ...]] = []
        n = len(sub_obs)
        for idx, o0 in enumerate(sub_obs):
            dense.append((*o0, 0, 0.0))
            if idx + 1 >= n:
                continue
            o1 = sub_obs[idx + 1]
            gap = int(o1[0] - o0[0])
            if gap <= 1:
                continue
            vx0_f, vy0_f, vx1_f, vy1_f, _ = _compute_bridge_tangents_f(sub_obs, idx, sub_obs, idx + 1, est_thr, fps_eff)
            is_est = 1 if gap > est_thr else 0
            bridge_dur_s = (gap / fps_eff) if is_est else 0.0
            cf_est = min(float(o0[9]), float(o1[9])) * 0.65
            for fm in range(int(o0[0]) + 1, int(o1[0])):
                u = (fm - o0[0]) / float(gap)
                u2 = u * u
                u3 = u2 * u
                h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                h10 = u3 - 2.0 * u2 + u
                h01 = -2.0 * u3 + 3.0 * u2
                h11 = u3 - u2
                cx = h00 * o0[7] + h10 * gap * vx0_f + h01 * o1[7] + h11 * gap * vx1_f
                cy = h00 * o0[8] + h10 * gap * vy0_f + h01 * o1[8] + h11 * gap * vy1_f
                cf_fm = cf_est if is_est else (o0[9] + u * (o1[9] - o0[9]))
                dense.append((
                    fm,
                    o0[1] + u * (o1[1] - o0[1]),
                    o0[2] + u * (o1[2] - o0[2]),
                    o0[3] + u * (o1[3] - o0[3]),
                    o0[4] + u * (o1[4] - o0[4]),
                    o0[5] + u * (o1[5] - o0[5]),
                    o0[6] + u * (o1[6] - o0[6]),
                    cx, cy,
                    cf_fm,
                    is_est,
                    bridge_dur_s,
                ))
        results.append((sub_obs, dense))
    return results


def _absorb_clone_tracks(
    merged_tracks: list[dict[str, Any]],
    fps: float,
    same_iou: float = 0.45,
    same_dist_m: float = 0.65,
    same_frac: float = 0.38,
    cross_iou: float = 0.55,
    cross_dist_m: float = 0.35,
    cross_frac: float = 0.45,
) -> list[dict[str, Any]]:
    """Absorb duplicate ByteTrack twin-clone tracks into their longer parent before bridging.

    Eliminates overlapping duplicate tracks spawned during brief occlusions or shadow team-score
    flips (including cross-team high-IoU / near-identical-foot clones with `med_iou >= 0.55` and
    `med_court_dist <= 0.35 m`) that otherwise create duplicate 6th-man tracks and musical-chairs
    churn. Non-colliding observations of absorbed clones are folded back into the parent track;
    `crop_ref_entries` are merged ONLY for same-team clones to keep Pass C pure.

    Inputs:
      merged_tracks: list of track dicts containing time-sortable `obs` (px & court m) and `team`.
      fps: frame rate in Hz.
    Returns:
      Deduplicated list of track dicts.
    """
    tracks = sorted(
        merged_tracks,
        key=lambda t: (len(t["obs"]), float(np.median([o[9] for o in t["obs"]])) if t["obs"] else 0.0),
        reverse=True,
    )
    fps_eff = max(float(fps), 1.0)
    max_interp_gap_f = max(12, int(round(1.35 * fps_eff)))
    min_cross_ov_obs = max(4, int(round(0.25 * fps_eff / 2.0)))

    def _interp_obs_at(
        obs_sorted: list[tuple[Any, ...]],
        fis: list[int],
        fi: int,
    ) -> tuple[float, float, float, float, float, float] | None:
        pos = bisect_left(fis, fi)
        if pos < len(fis) and fis[pos] == fi:
            o = obs_sorted[pos]
            return o[1], o[2], o[3], o[4], o[7], o[8]
        if 0 < pos < len(fis):
            o0, o1 = obs_sorted[pos - 1], obs_sorted[pos]
            g = int(o1[0] - o0[0])
            if 0 < g <= max_interp_gap_f:
                u = (fi - o0[0]) / float(g)
                return (
                    o0[1] + u * (o1[1] - o0[1]),
                    o0[2] + u * (o1[2] - o0[2]),
                    o0[3] + u * (o1[3] - o0[3]),
                    o0[4] + u * (o1[4] - o0[4]),
                    o0[7] + u * (o1[7] - o0[7]),
                    o0[8] + u * (o1[8] - o0[8]),
                )
        return None

    kept: list[dict[str, Any]] = []
    kept_index: list[tuple[list[tuple[Any, ...]], np.ndarray, np.ndarray, set[int]]] = []

    def _pack_obs(obs_s: list[tuple[Any, ...]]) -> tuple[np.ndarray, np.ndarray, set[int]]:
        fis_a = np.array([int(o[0]) for o in obs_s], dtype=np.int64)
        geom_a = np.array([[o[1], o[2], o[3], o[4], o[7], o[8]] for o in obs_s], dtype=np.float64)
        return fis_a, geom_a, {int(o[0]) for o in obs_s}

    def _interp_vec(
        p_fis: np.ndarray,
        p_geom: np.ndarray,
        q_fis: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized piecewise-linear interpolation of parent geom at query frames q_fis."""
        n_p = len(p_fis)
        pos = np.searchsorted(p_fis, q_fis, side="left")
        exact = (pos < n_p) & (p_fis[np.minimum(pos, n_p - 1)] == q_fis)
        between = (~exact) & (pos > 0) & (pos < n_p)
        p_lo = np.maximum(0, pos - 1)
        p_hi = np.minimum(n_p - 1, pos)
        g_span = p_fis[p_hi] - p_fis[p_lo]
        valid_bet = between & (g_span > 0) & (g_span <= max_interp_gap_f)
        valid = exact | valid_bet
        res = np.empty((len(q_fis), 6), dtype=np.float64)
        if np.any(exact):
            res[exact] = p_geom[pos[exact]]
        if np.any(valid_bet):
            u = ((q_fis[valid_bet] - p_fis[p_lo[valid_bet]]).astype(np.float64) / g_span[valid_bet].astype(np.float64))[:, None]
            g0 = p_geom[p_lo[valid_bet]]
            g1 = p_geom[p_hi[valid_bet]]
            res[valid_bet] = g0 + u * (g1 - g0)
        return valid, res

    for tr in tracks:
        obs_b = sorted(tr["obs"], key=lambda o: o[0])
        if not obs_b:
            continue
        b_fis, b_geom, b_fset = _pack_obs(obs_b)
        fb0, fb1 = int(b_fis[0]), int(b_fis[-1])
        n_b = len(obs_b)
        best_pi: int | None = None
        best_frac = 0.0
        best_same = False
        for pi, parent in enumerate(kept):
            p_obs, p_fis, p_geom, _ = kept_index[pi]
            if fb1 < int(p_fis[0]) or fb0 > int(p_fis[-1]):
                continue
            same_tm = (parent["team"] == tr["team"])
            valid, pg = _interp_vec(p_fis, p_geom, b_fis)
            n_ov = int(np.count_nonzero(valid))
            if n_ov == 0:
                continue
            bg_v = b_geom[valid]
            pg_v = pg[valid]
            ix0 = np.maximum(bg_v[:, 0], pg_v[:, 0])
            iy0 = np.maximum(bg_v[:, 1], pg_v[:, 1])
            ix1 = np.minimum(bg_v[:, 0] + bg_v[:, 2], pg_v[:, 0] + pg_v[:, 2])
            iy1 = np.minimum(bg_v[:, 1] + bg_v[:, 3], pg_v[:, 1] + pg_v[:, 3])
            inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
            union = bg_v[:, 2] * bg_v[:, 3] + pg_v[:, 2] * pg_v[:, 3] - inter
            ious = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)
            dists = np.hypot(bg_v[:, 4] - pg_v[:, 4], bg_v[:, 5] - pg_v[:, 5])
            if same_tm:
                n_match = int(np.count_nonzero((ious >= same_iou) | (dists <= same_dist_m)))
                frac = n_match / float(n_b)
                if frac >= same_frac and frac > best_frac:
                    best_frac = frac
                    best_pi = pi
                    best_same = True
            else:
                n_match = int(np.count_nonzero((ious >= cross_iou) & (dists <= cross_dist_m)))
                frac = n_match / float(n_b)
                ov_frac = n_ov / float(n_b)
                cross_med_dup = (
                    n_ov >= min_cross_ov_obs
                    and ov_frac >= cross_frac
                    and float(np.median(ious)) >= cross_iou
                    and float(np.median(dists)) <= cross_dist_m
                )
                cross_strict_dup = (n_b <= 0.70 * len(p_obs)) and (frac >= cross_frac)
                if (cross_med_dup or cross_strict_dup) and max(frac, ov_frac) > best_frac:
                    best_frac = max(frac, ov_frac)
                    best_pi = pi
                    best_same = False

        if best_pi is not None:
            parent = kept[best_pi]
            p_obs, p_fis, p_geom, p_fset = kept_index[best_pi]
            added_fs: set[int] = set()
            valid, pg = _interp_vec(p_fis, p_geom, b_fis)
            for idx_ob in np.flatnonzero(valid):
                ob = obs_b[int(idx_ob)]
                fi_b = int(b_fis[int(idx_ob)])
                if fi_b in p_fset:
                    continue
                pbx, pby, pbw, pbh, pcx, pcy = pg[int(idx_ob)]
                iou_v = box_iou(ob[1:5], (float(pbx), float(pby), float(pbw), float(pbh)))
                dm_v = math.hypot(ob[7] - float(pcx), ob[8] - float(pcy))
                if best_same:
                    ok_add = (iou_v >= 0.25 or dm_v <= 1.10)
                else:
                    ok_add = (iou_v >= 0.55 and dm_v <= 0.55)
                if ok_add:
                    parent["obs"].append(ob)
                    added_fs.add(fi_b)
            if added_fs:
                if best_same:
                    for fi_r, ref_r in tr.get("crop_ref_entries", ()):
                        if int(fi_r) in added_fs:
                            parent["crop_ref_entries"].append((fi_r, ref_r))
                            parent["crop_refs"].append(ref_r)
                parent["obs"].sort(key=lambda o: o[0])
                p_obs2 = parent["obs"]
                pf2, pg2, ps2 = _pack_obs(p_obs2)
                kept_index[best_pi] = (p_obs2, pf2, pg2, ps2)
            continue

        tr["obs"] = obs_b
        kept.append(tr)
        kept_index.append((obs_b, b_fis, b_geom, b_fset))
    return kept


def suppress_cross_team_duplicate_tracks(
    frame_tracks: dict[int, list[tuple[Any, ...]]],
    track_meta: dict[int, dict[str, Any]],
    fps: float,
    med_iou_thr: float = 0.55,
    med_dist_m: float = 0.35,
    min_overlap_s: float = 0.25,
    min_overlap_frac: float = 0.45,
) -> set[int]:
    """Suppress dense cross-team duplicate tracks occupying the same physical body before `select_on_court_indices`.

    Detects pairs of opposite-team tracks overlapping on `>= max(6, round(min_overlap_s * fps))` frames
    with `median(IoU) >= med_iou_thr` (default `0.55`) AND `median(court_dist) <= med_dist_m` (default `0.35 m`),
    where the overlap covers `>= min_overlap_frac` of the shorter track (e.g. DET `seg=157` vs `seg=159`).
    Removes the weaker/shorter duplicate track completely from BOTH `frame_tracks` and `track_meta`
    (guaranteeing zero internal `df > 1` holes in all surviving tracks).

    Inputs:
      frame_tracks: `{frame_idx: list[track_tuple]}` (mutated in-place).
      track_meta: `{tid: meta_dict}` (mutated in-place).
      fps: video frame rate in Hz.
      med_iou_thr: minimum median bounding-box IoU over overlapping frames (default `0.55`).
      med_dist_m: maximum median court foot distance in meters over overlapping frames (default `0.35`).
      min_overlap_s: minimum temporal overlap duration in seconds (default `0.25`).
      min_overlap_frac: minimum fraction of the shorter track covered by the overlap (default `0.45`).
    Returns:
      Set of suppressed track IDs removed from `frame_tracks` and `track_meta`.
    """
    fps_eff = max(float(fps), 1.0)
    min_ov_f = max(6, int(round(float(min_overlap_s) * fps_eff)))

    # Collect per-track dense frame arrays for vectorized overlap IoU & distance evaluation
    rows_by_tid: dict[int, list[tuple[int, float, float, float, float, float, float]]] = {}
    team_of: dict[int, int] = {}
    confs_of: dict[int, list[float]] = {}
    tlen_of: dict[int, int] = {}
    for fi in sorted(frame_tracks.keys()):
        fi_i = int(fi)
        for rec in frame_tracks[fi]:
            tid_v = int(rec[0])
            lst = rows_by_tid.get(tid_v)
            if lst is None:
                rows_by_tid[tid_v] = [(fi_i, float(rec[1]), float(rec[2]), float(rec[3]), float(rec[4]), float(rec[7]), float(rec[8]))]
                confs_of[tid_v] = [float(rec[9])]
                tlen_of[tid_v] = int(rec[11])
            else:
                lst.append((fi_i, float(rec[1]), float(rec[2]), float(rec[3]), float(rec[4]), float(rec[7]), float(rec[8])))
                confs_of[tid_v].append(float(rec[9]))
                if int(rec[11]) > tlen_of[tid_v]:
                    tlen_of[tid_v] = int(rec[11])
            team_of[tid_v] = int(rec[10])

    packed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    bounds: dict[int, tuple[int, int]] = {}
    for t, rlist in rows_by_tid.items():
        fis_t = np.array([r[0] for r in rlist], dtype=np.int64)
        geom_t = np.array([r[1:] for r in rlist], dtype=np.float64)
        packed[t] = (fis_t, geom_t)
        bounds[t] = (int(fis_t[0]), int(fis_t[-1]))

    ranked_tids = sorted(
        rows_by_tid.keys(),
        key=lambda t: (tlen_of.get(t, 0), len(rows_by_tid[t]), float(np.median(confs_of[t])) if confs_of[t] else 0.0),
        reverse=True,
    )

    suppressed: set[int] = set()
    for i, tid_a in enumerate(ranked_tids):
        if tid_a in suppressed:
            continue
        tm_a = team_of[tid_a]
        lo_a, hi_a = bounds[tid_a]
        fis_a, ga = packed[tid_a]
        len_a = len(fis_a)
        for tid_b in ranked_tids[i + 1:]:
            if tid_b in suppressed or team_of[tid_b] == tm_a:
                continue
            lo_b, hi_b = bounds[tid_b]
            if hi_b < lo_a or hi_a < lo_b:
                continue
            fis_b, gb = packed[tid_b]
            len_b = len(fis_b)
            if (min(hi_a, hi_b) - max(lo_a, lo_b) + 1) < min_ov_f:
                continue
            _, ia, ib = np.intersect1d(fis_a, fis_b, assume_unique=True, return_indices=True)
            n_sh = len(ia)
            if n_sh < min_ov_f:
                continue
            ov_frac = n_sh / float(max(1, min(len_a, len_b)))
            if ov_frac < float(min_overlap_frac):
                continue
            a_sub = ga[ia]
            b_sub = gb[ib]
            ix0 = np.maximum(a_sub[:, 0], b_sub[:, 0])
            iy0 = np.maximum(a_sub[:, 1], b_sub[:, 1])
            ix1 = np.minimum(a_sub[:, 0] + a_sub[:, 2], b_sub[:, 0] + b_sub[:, 2])
            iy1 = np.minimum(a_sub[:, 1] + a_sub[:, 3], b_sub[:, 1] + b_sub[:, 3])
            inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
            union = a_sub[:, 2] * a_sub[:, 3] + b_sub[:, 2] * b_sub[:, 3] - inter
            ious = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)
            dists = np.hypot(a_sub[:, 4] - b_sub[:, 4], a_sub[:, 5] - b_sub[:, 5])
            if float(np.median(ious)) >= float(med_iou_thr) and float(np.median(dists)) <= float(med_dist_m):
                suppressed.add(tid_b)

    if suppressed:
        for fi in list(frame_tracks.keys()):
            kept_fi = [rec for rec in frame_tracks[fi] if int(rec[0]) not in suppressed]
            if kept_fi:
                frame_tracks[fi] = kept_fi
            else:
                frame_tracks.pop(fi, None)
        for tid_s in suppressed:
            track_meta.pop(tid_s, None)

    return suppressed


def select_on_court_indices(
    tlist: list[tuple[Any, ...]],
    prev_on_tids: set[int],
) -> tuple[list[int], list[int], set[int]]:
    """Rank per-frame tracks by team and select up to 5 on-court players per team.

    Real detected interior players strictly outrank any medium/long estimated bridge (>0.30 s),
    while brief <=0.30 s blink bridges preserve Schmitt-trigger incumbent hysteresis.

    Inputs:
      tlist: list of per-frame track tuples
             (tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, tlen, est_fl[, bridge_dur_s]),
             with (cx, cy) in court meters and bridge_dur_s in seconds.
      prev_on_tids: set of track IDs occupying on-court slots on the previous frame.
    Returns:
      (tA, tB, on_set) where tA/tB are descending-rank index lists for teams 1/2 and on_set = set(tA[:5]) | set(tB[:5]).
    """
    def rank_key(i: int) -> tuple[int, int, int, int, float]:
        t = tlist[i]
        was_on = int(t[0]) in prev_on_tids
        est_fl_i = int(t[12])
        bridge_dur_i = float(t[13]) if len(t) > 13 else (1.0 if est_fl_i else 0.0)
        is_long_est = (est_fl_i == 1) and (bridge_dur_i > 0.30)
        not_long_est = 0 if is_long_est else 1
        if was_on:
            is_int = 1 if (-0.18 <= t[8] <= 15.22 and -0.25 <= t[7] <= 28.90) else 0
        else:
            is_int = 1 if (0.35 <= t[8] <= 14.55 and 0.30 <= t[7] <= 28.35) else 0
        return (is_int, not_long_est, 1 if was_on else 0, t[11], t[9])

    tA = sorted([i for i, t in enumerate(tlist) if t[10] == 1], key=rank_key, reverse=True)
    tB = sorted([i for i, t in enumerate(tlist) if t[10] == 2], key=rank_key, reverse=True)
    on_set = set(tA[:5]) | set(tB[:5])
    return tA, tB, on_set


def encode_track_flags(est_fl: int, bridge_dur_s: float, on_court: bool, occluded: bool) -> int:
    """Encode BVTRK001 per-record flags byte.

    Bits:
      bit0 (1):  visible (1 on real frames & brief <=0.30 s blink bridges; 0 on >0.30 s bridges)
      bit1 (2):  onCourt
      bit2 (4):  occluded
      bit3 (8):  positionEstimated (left 0 on BVTRK001 binary records)
      bit4 (16): replayEstimated (1 on any est_fl==1 bridge frame)
    """
    is_est = bool(est_fl)
    is_long_est = is_est and (float(bridge_dur_s) > 0.30)
    vis_bit = 0 if is_long_est else 1
    return vis_bit | (2 if on_court else 0) | (4 if occluded else 0) | (16 if is_est else 0)
