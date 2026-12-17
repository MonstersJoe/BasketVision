"""Multi-hypothesis tracklet linking and global 1D Viterbi DP ball trajectory selection."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .filters import (
    _overlaps_on_court_player,
    filter_playing_volume,
    reject_world_stationary_fps,
)
from .types import (
    DEFAULT_BALL_Z_M,
    MAX_STATIONARY_CARRIED_GAP_S,
    RIM_Z_M,
    STATIONARY_CARRIER_MAX_DISP_M,
    BallCamera,
    BallObs,
    _Cand,
)


def _dedup_frame_cands(cands: list[_Cand], radius_px: float = 22.0) -> list[_Cand]:
    """Suppress near-duplicate detections of the same ball on one frame (e.g. Pass A + rescan)."""
    if len(cands) <= 1:
        return cands
    ranked = sorted(
        cands,
        key=lambda c: (1 if c.is_carried else 0, c.obs.confidence + 0.18 * c.obs.warmth),
        reverse=True,
    )
    kept: list[_Cand] = []
    r2 = radius_px * radius_px
    for c in ranked:
        cx, cy = float(c.obs.pixels[0]), float(c.obs.pixels[1])
        if any(
            (cx - float(k.obs.pixels[0])) ** 2 + (cy - float(k.obs.pixels[1])) ** 2 <= r2
            for k in kept
        ):
            continue
        kept.append(c)
    return kept


def _world_pair_dist(a: _Cand, b: _Cand, dt: float = 0.05) -> float:
    """Parallax-aware 3D horizontal court distance (meters) between two candidates."""
    ac = a.court_xy
    bc = b.court_xy
    if ac is None or bc is None:
        return 0.0
    ax, ay = float(ac[0]), float(ac[1])
    bx, by = float(bc[0]), float(bc[1])
    d_direct = math.hypot(ax - bx, ay - by)
    af, ash = a.floor_xy, a.shift_xy
    bf, bsh = b.floor_xy, b.shift_xy
    if a.is_carried and b.is_carried:
        if a.carrier_tid is not None and a.carrier_tid == b.carrier_tid:
            return d_direct
        if af is not None and ash is not None and bf is not None and bsh is not None:
            df0 = float(af[0]) - float(bf[0])
            df1 = float(af[1]) - float(bf[1])
            ds0 = float(ash[0]) - float(bsh[0])
            ds1 = float(ash[1]) - float(bsh[1])
            denom = ds0 * ds0 + ds1 * ds1
            if denom > 1e-9:
                z_opt = -(df0 * ds0 + df1 * ds1) / denom
                if z_opt < 0.15:
                    z_opt = 0.15
                elif z_opt > 2.40:
                    z_opt = 2.40
            else:
                z_opt = 0.5 * (a.z_est + b.z_est)
            d_ray = math.hypot(df0 + ds0 * z_opt, df1 + ds1 * z_opt)
            return d_ray if d_ray < d_direct else d_direct
        return d_direct
    dz_max = 0.60 + 11.5 * (dt if dt > 0.0 else 0.0)
    if a.is_carried and bf is not None and bsh is not None:
        z0 = b.z_lo if b.z_lo > (a.z_est - dz_max) else (a.z_est - dz_max)
        z1 = b.z_hi if b.z_hi < (a.z_est + dz_max) else (a.z_est + dz_max)
        if z0 > z1:
            z0, z1 = b.z_lo, b.z_hi
        bs0, bs1 = float(bsh[0]), float(bsh[1])
        bf0, bf1 = float(bf[0]), float(bf[1])
        ss = bs0 * bs0 + bs1 * bs1 + 1e-9
        zb = ((ax - bf0) * bs0 + (ay - bf1) * bs1) / ss
        if zb < z0:
            zb = z0
        elif zb > z1:
            zb = z1
        d_p = math.hypot(ax - (bf0 + bs0 * zb), ay - (bf1 + bs1 * zb))
        return d_p if d_p < d_direct else d_direct
    if b.is_carried and af is not None and ash is not None:
        z0 = a.z_lo if a.z_lo > (b.z_est - dz_max) else (b.z_est - dz_max)
        z1 = a.z_hi if a.z_hi < (b.z_est + dz_max) else (b.z_est + dz_max)
        if z0 > z1:
            z0, z1 = a.z_lo, a.z_hi
        as0, as1 = float(ash[0]), float(ash[1])
        af0, af1 = float(af[0]), float(af[1])
        ss = as0 * as0 + as1 * as1 + 1e-9
        za = ((bx - af0) * as0 + (by - af1) * as1) / ss
        if za < z0:
            za = z0
        elif za > z1:
            za = z1
        d_p = math.hypot((af0 + as0 * za) - bx, (af1 + as1 * za) - by)
        return d_p if d_p < d_direct else d_direct
    if af is not None and ash is not None and bf is not None and bsh is not None:
        zlo = a.z_lo if a.z_lo > b.z_lo else b.z_lo
        zhi = a.z_hi if a.z_hi < b.z_hi else b.z_hi
        if zlo <= zhi:
            df0 = float(af[0]) - float(bf[0])
            df1 = float(af[1]) - float(bf[1])
            ds0 = float(ash[0]) - float(bsh[0])
            ds1 = float(ash[1]) - float(bsh[1])
            denom = ds0 * ds0 + ds1 * ds1
            if denom > 1e-9:
                z_opt = -(df0 * ds0 + df1 * ds1) / denom
                if z_opt < zlo:
                    z_opt = zlo
                elif z_opt > zhi:
                    z_opt = zhi
            else:
                z_opt = 0.5 * (zlo + zhi)
            d_opt = math.hypot(df0 + ds0 * z_opt, df1 + ds1 * z_opt)
            return d_opt if d_opt < d_direct else d_direct
    return d_direct


def _build_tracklets(
    cands_by_frame: dict[int, list[_Cand]],
    fps: float,
    fh: int,
) -> list[list[_Cand]]:
    """Build parallel continuous multi-hypothesis tracklets linked in pixel + 3D space."""
    if not cands_by_frame:
        return []

    frames_sorted = sorted(cands_by_frame.keys())
    fps_scale = 60.0 / max(fps, 1.0)
    max_link_gap_f = max(4, int(round(0.25 * fps)))

    active: list[list[_Cand]] = []
    finished: list[list[_Cand]] = []

    for fi in frames_sorted:
        # Retire stale active tracklets
        still_active: list[list[_Cand]] = []
        for trk in active:
            if fi - trk[-1].fi > max_link_gap_f:
                finished.append(trk)
            else:
                still_active.append(trk)
        active = still_active

        cands = _dedup_frame_cands(cands_by_frame[fi])
        c_pxs = [(float(c.obs.pixels[0]), float(c.obs.pixels[1])) for c in cands]
        # Pairwise compatibility edges (cost, tracklet_idx, cand_idx)
        edges: list[tuple[float, int, int]] = []
        inv_fps = 1.0 / max(fps, 1.0)
        for ti, trk in enumerate(active):
            prev = trk[-1]
            df = fi - prev.fi
            if df <= 0 or df > max_link_gap_f:
                continue
            dt = df * inv_fps
            allowed_px = 22.0 + df * 15.0 * fps_scale
            inv_allowed_px = 1.0 / (allowed_px if allowed_px > 1.0 else 1.0)
            ppx0, ppy0 = float(prev.obs.pixels[0]), float(prev.obs.pixels[1])

            # Constant-velocity pixel prediction when >= 2 recent points exist
            has_pred = False
            pred_x = 0.0
            pred_y = 0.0
            if len(trk) >= 2:
                prev2 = trk[-2]
                df_p = prev.fi - prev2.fi
                if 0 < df_p <= max_link_gap_f:
                    scale_v = df / float(df_p)
                    pred_x = ppx0 + (ppx0 - float(prev2.obs.pixels[0])) * scale_v
                    pred_y = ppy0 + (ppy0 - float(prev2.obs.pixels[1])) * scale_v
                    has_pred = True

            prev_cxy = prev.court_xy
            prev_car = prev.is_carried
            prev_tid = prev.carrier_tid
            for ci, cand in enumerate(cands):
                cpx0, cpy0 = c_pxs[ci]
                d_px = math.hypot(cpx0 - ppx0, cpy0 - ppy0)
                eff_px = d_px
                if has_pred:
                    d_pred = math.hypot(cpx0 - pred_x, cpy0 - pred_y)
                    if d_pred < eff_px and d_px <= 1.40 * allowed_px:
                        eff_px = d_pred
                if eff_px > allowed_px:
                    continue

                world_ratio = 0.0
                if cand.court_xy is not None and prev_cxy is not None:
                    d_m = _world_pair_dist(prev, cand, dt)
                    both_carried = cand.is_carried and prev_car
                    margin_m = 1.35 if both_carried else 2.50
                    allowed_m = margin_m + 21.0 * dt
                    if d_m > allowed_m:
                        continue
                    world_ratio = d_m / (allowed_m if allowed_m > 1.0 else 1.0)

                same_carrier = (
                    cand.carrier_tid is not None
                    and prev_tid is not None
                    and cand.carrier_tid == prev_tid
                )
                cost = (eff_px * inv_allowed_px) + 0.50 * world_ratio - (0.35 if same_carrier else 0.0)
                edges.append((cost, ti, ci))

        edges.sort(key=lambda e: e[0])
        used_t: set[int] = set()
        used_c: set[int] = set()
        for _, ti, ci in edges:
            if ti in used_t or ci in used_c:
                continue
            active[ti].append(cands[ci])
            used_t.add(ti)
            used_c.add(ci)

        for ci, cand in enumerate(cands):
            if ci not in used_c:
                active.append([cand])

    finished.extend(active)

    # Tag genuine moving rim/high-shot arc candidates inside each tracklet
    high_y_thr = 0.36 * float(fh)
    for trk in finished:
        if len(trk) >= 2:
            pts = np.array([c.obs.pixels for c in trk], dtype=np.float64)
            px_span = float(np.hypot(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
        else:
            px_span = 0.0
        for c in trk:
            if not c.is_carried:
                near_rim_moving = (c.rim_dist_px <= 95.0 and px_span >= 18.0 and len(trk) >= 3)
                high_flight = (float(c.obs.pixels[1]) < high_y_thr and px_span >= 28.0 and len(trk) >= 4)
                c.is_rim_arc = bool(near_rim_moving or high_flight)

    return finished


def select_ball_viterbi(
    cands_by_frame: dict[int, list[_Cand]],
    fps: float,
    fh: int = 720,
) -> list[tuple[int, BallObs]]:
    """Build multi-hypothesis tracklets and solve globally optimal sequence via 1D Viterbi DP.

    Tracklet reward:
      `+2.5 * carrier_hits + 1.8 * rim_arc_hits + 0.8 * sum_conf + 0.25 * len`
    Transition physics across gap `dt`:
      - Short gap (`dt <= 0.15s`): requires pixel/3D continuity (`<= 19 m/s`)
      - Medium gap (`0.15s < dt <= 4.0s`): requires physical court speed (`<= 19 m/s`)
      - Penalizes large uncarried jumps; rewards same-carrier continuity across gaps.

    Inputs:
      cands_by_frame: filtered {frame_idx: list[_Cand]} for a single shot
      fps: video frame rate (Hz)
      fh: video frame height (pixels)
    Returns:
      Sorted list of `(frame_idx, BallObs)` for the globally optimal trajectory.
    """
    tracklets = _build_tracklets(cands_by_frame, fps, fh)
    if not tracklets:
        return []

    # Prune isolated 1-frame low-confidence noise blips (zero neighbors in ±0.25s)
    pruned: list[list[_Cand]] = []
    for trk in tracklets:
        if len(trk) == 1:
            c0 = trk[0]
            if (not c0.is_carried) and c0.obs.confidence < 0.55:
                continue
            if c0.is_carried and c0.obs.confidence < 0.30:
                continue
        pruned.append(trk)

    if not pruned:
        return []

    pruned.sort(key=lambda t: (t[0].fi, t[-1].fi))
    m = len(pruned)

    # Precompute tracklet summary stats & node scores
    starts = [t[0].fi for t in pruned]
    ends = [t[-1].fi for t in pruned]
    first_c = [t[0] for t in pruned]
    last_c = [t[-1] for t in pruned]
    node_scores = np.zeros(m, dtype=np.float64)
    car_counts = [0] * m
    arc_counts = [0] * m

    def _cand_sc(c: _Cand) -> float:
        w_cf = c.obs.confidence * (0.70 if (not c.is_carried and c.obs.warmth < 0.05) else 1.0)
        return (2.5 if c.is_carried else 0.0) + (1.8 if c.is_rim_arc else 0.0) + 0.8 * w_cf + 0.25

    cand_sc_lists: list[list[float]] = []
    for i, trk in enumerate(pruned):
        scs = [_cand_sc(c) for c in trk]
        cand_sc_lists.append(scs)
        c_hits = sum(1 for c in trk if c.is_carried)
        r_hits = sum(1 for c in trk if c.is_rim_arc)
        n_len = len(trk)
        max_cf = max(c.obs.confidence for c in trk)
        sc = sum(scs)

        # Penalize tiny standalone uncarried noise blips so they don't beat a clean gap
        if c_hits == 0 and r_hits == 0:
            if n_len < 3 and max_cf < 0.55:
                sc -= 2.4
            elif n_len < 4 and max_cf < 0.42:
                sc -= 1.4
        node_scores[i] = sc
        car_counts[i] = c_hits
        arc_counts[i] = r_hits

    fps_safe = max(fps, 1.0)
    fps_scale = 60.0 / fps_safe
    # Keep 0.12s overlap cap for airborne/uncarried tracklets; allow up to 0.55s overlap
    # (with >= 0.22s non-overlapping extension) ONLY when both tracklets are strongly carried
    # (car >= 8 and car/len >= 0.55), deducting trimmed frame scores and reconstructing via a
    # single monotonic cut frame (zero double-counting, zero ping-pong).
    base_ov_f = max(4, int(round(0.12 * fps_safe)))
    ext_ov_f = max(4, int(round(0.55 * fps_safe)))
    min_ext_f = max(4, int(round(0.22 * fps_safe)))
    dp = node_scores.copy()
    prev_idx = [-1] * m
    cut_fi = [-1] * m

    starts_arr = np.array(starts, dtype=np.int64)
    ends_arr = np.array(ends, dtype=np.int64)
    strong_car_arr = np.array(
        [car_counts[k] >= 8 and car_counts[k] >= 0.55 * len(pruned[k]) for k in range(m)],
        dtype=np.bool_,
    )
    last_px = np.array([[float(c.obs.pixels[0]), float(c.obs.pixels[1])] for c in last_c], dtype=np.float64)
    last_has_w = np.array([c.court_xy is not None for c in last_c], dtype=np.bool_)
    last_cxy = np.array(
        [[float(c.court_xy[0]), float(c.court_xy[1])] if c.court_xy is not None else [0.0, 0.0] for c in last_c],
        dtype=np.float64,
    )
    last_has_ray = np.array([(c.floor_xy is not None and c.shift_xy is not None) for c in last_c], dtype=np.bool_)
    last_fl = np.array(
        [[float(c.floor_xy[0]), float(c.floor_xy[1])] if c.floor_xy is not None else [0.0, 0.0] for c in last_c],
        dtype=np.float64,
    )
    last_sh = np.array(
        [[float(c.shift_xy[0]), float(c.shift_xy[1])] if c.shift_xy is not None else [0.0, 0.0] for c in last_c],
        dtype=np.float64,
    )
    last_ss = last_sh[:, 0] ** 2 + last_sh[:, 1] ** 2 + 1e-9
    last_z = np.array([float(c.z_est) for c in last_c], dtype=np.float64)
    last_zlo = np.array([float(c.z_lo) for c in last_c], dtype=np.float64)
    last_zhi = np.array([float(c.z_hi) for c in last_c], dtype=np.float64)
    last_car = np.array([bool(c.is_carried) for c in last_c], dtype=np.bool_)
    last_tid = np.array([int(c.carrier_tid) if c.carrier_tid is not None else -1 for c in last_c], dtype=np.int64)

    trk_fis: list[list[int]] = [[c.fi for c in trk] for trk in pruned]
    trk_sc_pref: list[list[float]] = []
    for scs in cand_sc_lists:
        pref = [0.0]
        acc_s = 0.0
        for v in scs:
            acc_s += v
            pref.append(acc_s)
        trk_sc_pref.append(pref)

    use_full_mat = 1 < m <= 1600
    trans_mat: np.ndarray | None = None
    if use_full_mat:
        first_px = np.array([[float(c.obs.pixels[0]), float(c.obs.pixels[1])] for c in first_c], dtype=np.float64)
        first_has_w = np.array([c.court_xy is not None for c in first_c], dtype=np.bool_)
        first_cxy = np.array(
            [[float(c.court_xy[0]), float(c.court_xy[1])] if c.court_xy is not None else [0.0, 0.0] for c in first_c],
            dtype=np.float64,
        )
        first_has_ray = np.array([(c.floor_xy is not None and c.shift_xy is not None) for c in first_c], dtype=np.bool_)
        first_fl = np.array(
            [[float(c.floor_xy[0]), float(c.floor_xy[1])] if c.floor_xy is not None else [0.0, 0.0] for c in first_c],
            dtype=np.float64,
        )
        first_sh = np.array(
            [[float(c.shift_xy[0]), float(c.shift_xy[1])] if c.shift_xy is not None else [0.0, 0.0] for c in first_c],
            dtype=np.float64,
        )
        first_ss = first_sh[:, 0] ** 2 + first_sh[:, 1] ** 2 + 1e-9
        first_z = np.array([float(c.z_est) for c in first_c], dtype=np.float64)
        first_zlo = np.array([float(c.z_lo) for c in first_c], dtype=np.float64)
        first_zhi = np.array([float(c.z_hi) for c in first_c], dtype=np.float64)
        first_car = np.array([bool(c.is_carried) for c in first_c], dtype=np.bool_)
        first_tid = np.array([int(c.carrier_tid) if c.carrier_tid is not None else -1 for c in first_c], dtype=np.int64)
        uncar_only_arr = np.array([car_counts[k] == 0 and arc_counts[k] == 0 for k in range(m)], dtype=np.bool_)

        # Pairs (i, j) with j < i and ends[j] < starts[i]
        df_m = (starts_arr[:, None] - ends_arr[None, :]).astype(np.float64)
        valid_pair = np.tril(df_m > 0.0, k=-1)
        dt_m = np.where(valid_pair, df_m / fps_safe, 0.0)
        has_w_m = first_has_w[:, None] & last_has_w[None, :]
        both_car_m = first_car[:, None] & last_car[None, :]

        need_px = valid_pair & (~has_w_m)
        d_px_m = np.zeros((m, m), dtype=np.float64)
        if np.any(need_px):
            d_px_m = np.hypot(first_px[:, 0:1] - last_px[None, :, 0], first_px[:, 1:2] - last_px[None, :, 1])

        # Compute exact parallax-aware 3D world distance matrix
        d_m_m = np.zeros((m, m), dtype=np.float64)
        wm_mask = valid_pair & has_w_m
        if np.any(wm_mask):
            d_m_m = np.hypot(first_cxy[:, 0:1] - last_cxy[None, :, 0], first_cxy[:, 1:2] - last_cxy[None, :, 1])
            dz_m = 0.60 + 11.5 * dt_m
            both_ray = first_has_ray[:, None] & last_has_ray[None, :]
            same_tid_raw = (first_tid[:, None] >= 0) & (first_tid[:, None] == last_tid[None, :])

            m1 = wm_mask & both_car_m & (~same_tid_raw) & both_ray
            if np.any(m1):
                ii, jj = np.nonzero(m1)
                df0 = last_fl[jj, 0] - first_fl[ii, 0]
                df1 = last_fl[jj, 1] - first_fl[ii, 1]
                ds0 = last_sh[jj, 0] - first_sh[ii, 0]
                ds1 = last_sh[jj, 1] - first_sh[ii, 1]
                den = ds0 * ds0 + ds1 * ds1
                z_opt = np.where(
                    den > 1e-9,
                    np.clip(-(df0 * ds0 + df1 * ds1) / np.where(den > 1e-9, den, 1.0), 0.15, 2.40),
                    0.5 * (last_z[jj] + first_z[ii]),
                )
                d_m_m[ii, jj] = np.minimum(d_m_m[ii, jj], np.hypot(df0 + ds0 * z_opt, df1 + ds1 * z_opt))

            m2 = wm_mask & last_car[None, :] & (~first_car[:, None]) & first_has_ray[:, None]
            if np.any(m2):
                ii, jj = np.nonzero(m2)
                z0 = np.maximum(first_zlo[ii], last_z[jj] - dz_m[ii, jj])
                z1 = np.minimum(first_zhi[ii], last_z[jj] + dz_m[ii, jj])
                bad = z0 > z1
                z0 = np.where(bad, first_zlo[ii], z0)
                z1 = np.where(bad, first_zhi[ii], z1)
                zb = np.clip(
                    ((last_cxy[jj, 0] - first_fl[ii, 0]) * first_sh[ii, 0] + (last_cxy[jj, 1] - first_fl[ii, 1]) * first_sh[ii, 1])
                    / first_ss[ii],
                    z0,
                    z1,
                )
                d_m_m[ii, jj] = np.minimum(
                    d_m_m[ii, jj],
                    np.hypot(last_cxy[jj, 0] - (first_fl[ii, 0] + first_sh[ii, 0] * zb), last_cxy[jj, 1] - (first_fl[ii, 1] + first_sh[ii, 1] * zb)),
                )

            m3 = wm_mask & (~last_car[None, :]) & first_car[:, None] & last_has_ray[None, :]
            if np.any(m3):
                ii, jj = np.nonzero(m3)
                z0 = np.maximum(last_zlo[jj], first_z[ii] - dz_m[ii, jj])
                z1 = np.minimum(last_zhi[jj], first_z[ii] + dz_m[ii, jj])
                bad = z0 > z1
                z0 = np.where(bad, last_zlo[jj], z0)
                z1 = np.where(bad, last_zhi[jj], z1)
                za = np.clip(
                    ((first_cxy[ii, 0] - last_fl[jj, 0]) * last_sh[jj, 0] + (first_cxy[ii, 1] - last_fl[jj, 1]) * last_sh[jj, 1])
                    / last_ss[jj],
                    z0,
                    z1,
                )
                d_m_m[ii, jj] = np.minimum(
                    d_m_m[ii, jj],
                    np.hypot((last_fl[jj, 0] + last_sh[jj, 0] * za) - first_cxy[ii, 0], (last_fl[jj, 1] + last_sh[jj, 1] * za) - first_cxy[ii, 1]),
                )

            m4 = wm_mask & (~last_car[None, :]) & (~first_car[:, None]) & both_ray
            if np.any(m4):
                ii, jj = np.nonzero(m4)
                zlo = np.maximum(last_zlo[jj], first_zlo[ii])
                zhi = np.minimum(last_zhi[jj], first_zhi[ii])
                ok_z = zlo <= zhi
                if np.any(ok_z):
                    ii, jj, zlo, zhi = ii[ok_z], jj[ok_z], zlo[ok_z], zhi[ok_z]
                    df0 = last_fl[jj, 0] - first_fl[ii, 0]
                    df1 = last_fl[jj, 1] - first_fl[ii, 1]
                    ds0 = last_sh[jj, 0] - first_sh[ii, 0]
                    ds1 = last_sh[jj, 1] - first_sh[ii, 1]
                    den = ds0 * ds0 + ds1 * ds1
                    z_opt = np.where(
                        den > 1e-9,
                        np.clip(-(df0 * ds0 + df1 * ds1) / np.where(den > 1e-9, den, 1.0), zlo, zhi),
                        0.5 * (zlo + zhi),
                    )
                    d_m_m[ii, jj] = np.minimum(d_m_m[ii, jj], np.hypot(df0 + ds0 * z_opt, df1 + ds1 * z_opt))

        short_m = dt_m <= 0.15
        med_m = (~short_m) & (dt_m <= 4.0)
        margin_s = np.where(both_car_m, 1.60, 2.60)
        ok_sw = (d_m_m <= margin_s + 19.0 * dt_m) & (~((d_m_m > 3.50) & (dt_m <= 0.12) & both_car_m))
        ok_sp = d_px_m <= (28.0 + df_m * 16.0 * fps_scale)
        ok_mw = d_m_m <= (1.80 + 19.0 * dt_m)
        ok_mp = d_px_m <= (65.0 + 440.0 * dt_m)
        reach_m = valid_pair & np.where(short_m, np.where(has_w_m, ok_sw, ok_sp), np.where(med_m, np.where(has_w_m, ok_mw, ok_mp), True))

        same_tid_m = (
            reach_m
            & (first_tid[:, None] >= 0)
            & (first_tid[:, None] == last_tid[None, :])
            & (
                (dt_m <= 1.60)
                | ((dt_m <= MAX_STATIONARY_CARRIED_GAP_S) & has_w_m & (d_m_m <= STATIONARY_CARRIER_MAX_DISP_M))
            )
        )
        trans_mat = np.full((m, m), -1e18, dtype=np.float64)
        trans_mat[reach_m] = 0.0
        if np.any(same_tid_m):
            trans_mat[same_tid_m] = np.where(dt_m[same_tid_m] > 1.60, 2.20, 1.50)
        wp_m = reach_m & (~same_tid_m) & has_w_m
        if np.any(wp_m):
            dt_wp = dt_m[wp_m]
            dm_wp = d_m_m[wp_m]
            bc_wp = both_car_m[wp_m]
            unc_i_wp = np.broadcast_to(uncar_only_arr[:, None], (m, m))[wp_m]
            v_req = np.maximum(0.0, dm_wp - 0.85) / np.maximum(dt_wp, 0.05)
            pen = np.where(v_req > 8.5, -0.25 * (v_req - 8.5), 0.0)
            m_unc = (~bc_wp) & (dm_wp > 3.0) & (dt_wp <= 1.20)
            pen = np.where(m_unc, pen - 1.25 * (dm_wp - 3.0) / np.maximum(dt_wp, 0.25), pen)
            pen = np.where(unc_i_wp & (dm_wp > 3.5) & (dt_wp <= 1.50), pen - 3.20, pen)
            trans_mat[wp_m] = pen
        pp_m = reach_m & (~same_tid_m) & (~has_w_m)
        if np.any(pp_m):
            v_px = np.maximum(0.0, d_px_m[pp_m] - 24.0) / np.maximum(dt_m[pp_m], 0.05)
            trans_mat[pp_m] = np.where(v_px > 260.0, -0.006 * (v_px - 260.0), 0.0)

    dp_pos_mask = np.zeros(m, dtype=np.bool_)
    for i in range(m):
        ci_start_orig = first_c[i]
        fi_s_orig = starts[i]
        i_uncarried_only = (car_counts[i] == 0 and arc_counts[i] == 0)
        i_strong_carried = bool(strong_car_arr[i])
        ns_i = float(node_scores[i])

        best_val = float(dp[i])
        best_j = -1
        best_cut = fi_s_orig

        if i > 0:
            dp_prev = dp[:i]
            ends_prev = ends_arr[:i]
            pos_dp = dp_pos_mask[:i]

            if trans_mat is not None:
                row_t = trans_mat[i, :i]
                cand_row = np.where(pos_dp & (row_t > -1e17), dp_prev + row_t + ns_i, -1e18)
                b_loc = int(np.argmax(cand_row))
                b_val = float(cand_row[b_loc])
                if b_val > best_val:
                    best_val = b_val
                    best_j = b_loc
                    best_cut = fi_s_orig
            else:
                nonov_idx = np.flatnonzero(pos_dp & (ends_prev < fi_s_orig))
                if len(nonov_idx) > 0:
                    df_v = (fi_s_orig - ends_prev[nonov_idx]).astype(np.float64)
                    dt_v = df_v / fps_safe
                    ci_px0, ci_px1 = float(ci_start_orig.obs.pixels[0]), float(ci_start_orig.obs.pixels[1])
                    d_px_v = np.hypot(ci_px0 - last_px[nonov_idx, 0], ci_px1 - last_px[nonov_idx, 1])
                    ci_has_w = ci_start_orig.court_xy is not None
                    has_w_v = last_has_w[nonov_idx] if ci_has_w else np.zeros(len(nonov_idx), dtype=np.bool_)
                    j_car = last_car[nonov_idx]
                    i_car = bool(ci_start_orig.is_carried)
                    j_tid = last_tid[nonov_idx]
                    i_tid = int(ci_start_orig.carrier_tid) if ci_start_orig.carrier_tid is not None else -1
                    d_m_v = np.zeros(len(nonov_idx), dtype=np.float64)
                    if ci_has_w and np.any(has_w_v):
                        for kk_loc, j_loc in enumerate(nonov_idx):
                            if has_w_v[kk_loc]:
                                d_m_v[kk_loc] = _world_pair_dist(last_c[int(j_loc)], ci_start_orig, float(dt_v[kk_loc]))
                    both_car = j_car & i_car
                    short_dt = dt_v <= 0.15
                    med_dt = (~short_dt) & (dt_v <= 4.0)
                    margin_s = np.where(both_car, 1.60, 2.60)
                    ok_short = np.where(
                        has_w_v,
                        (d_m_v <= margin_s + 19.0 * dt_v) & (~((d_m_v > 3.50) & (dt_v <= 0.12) & both_car)),
                        d_px_v <= (28.0 + df_v * 16.0 * fps_scale),
                    )
                    ok_med = np.where(has_w_v, d_m_v <= (1.80 + 19.0 * dt_v), d_px_v <= (65.0 + 440.0 * dt_v))
                    r_pos = np.flatnonzero(np.where(short_dt, ok_short, np.where(med_dt, ok_med, True)))
                    if len(r_pos) > 0:
                        r_j = nonov_idx[r_pos]
                        dt_r = dt_v[r_pos]
                        d_m_r = d_m_v[r_pos]
                        d_px_r = d_px_v[r_pos]
                        hw_r = has_w_v[r_pos]
                        bc_r = both_car[r_pos]
                        same_tid_r = (
                            (i_tid >= 0)
                            & (j_tid[r_pos] == i_tid)
                            & (
                                (dt_r <= 1.60)
                                | ((dt_r <= MAX_STATIONARY_CARRIED_GAP_S) & hw_r & (d_m_r <= STATIONARY_CARRIER_MAX_DISP_M))
                            )
                        )
                        trans = np.where(same_tid_r, np.where(dt_r > 1.60, 2.20, 1.50), 0.0)
                        m_wp = (~same_tid_r) & hw_r
                        if np.any(m_wp):
                            dt_wp, dm_wp = dt_r[m_wp], d_m_r[m_wp]
                            v_req = np.maximum(0.0, dm_wp - 0.85) / np.maximum(dt_wp, 0.05)
                            pen = np.where(v_req > 8.5, -0.25 * (v_req - 8.5), 0.0)
                            pen = np.where((~bc_r[m_wp]) & (dm_wp > 3.0) & (dt_wp <= 1.20), pen - 1.25 * (dm_wp - 3.0) / np.maximum(dt_wp, 0.25), pen)
                            if i_uncarried_only:
                                pen = np.where((dm_wp > 3.5) & (dt_wp <= 1.50), pen - 3.20, pen)
                            trans[m_wp] = pen
                        m_pp = (~same_tid_r) & (~hw_r)
                        if np.any(m_pp):
                            v_px = np.maximum(0.0, d_px_r[m_pp] - 24.0) / np.maximum(dt_r[m_pp], 0.05)
                            trans[m_pp] = np.where(v_px > 260.0, -0.006 * (v_px - 260.0), 0.0)
                        cand_vals = dp_prev[r_j] + trans + ns_i
                        b_loc = int(np.argmax(cand_vals))
                        b_val = float(cand_vals[b_loc])
                        if b_val > best_val:
                            best_val = b_val
                            best_j = int(r_j[b_loc])
                            best_cut = fi_s_orig

            max_ov_i = ext_ov_f if i_strong_carried else base_ov_f
            ov_idx = np.flatnonzero(
                pos_dp
                & (ends_prev >= fi_s_orig)
                & (starts_arr[:i] < fi_s_orig)
                & (ends_prev < ends[i])
                & ((ends_prev - fi_s_orig) <= max_ov_i)
            )
            for j_np in ov_idx:
                j = int(j_np)
                fj_e = ends[j]
                ov_span = fj_e - fi_s_orig
                lim_ov = ext_ov_f if (i_strong_carried and bool(strong_car_arr[j])) else base_ov_f
                if ov_span > lim_ov:
                    continue
                if ov_span > base_ov_f and (ends[i] - fj_e) < min_ext_f:
                    continue

                fis_j = trk_fis[j]
                pos_j = bisect_left(fis_j, fi_s_orig)
                lost_j = trk_sc_pref[j][-1] - trk_sc_pref[j][pos_j]
                fis_i = trk_fis[i]
                pos_i = bisect_right(fis_i, fj_e)
                lost_i = trk_sc_pref[i][pos_i]

                if lost_j <= lost_i:
                    if pos_j == 0:
                        continue
                    cj_end = pruned[j][pos_j - 1]
                    fj_ref = cj_end.fi
                    ci_start = ci_start_orig
                    fi_s = fi_s_orig
                    overlap_pen = lost_j + 2.0
                    t_cut = fi_s_orig
                else:
                    if pos_i >= len(fis_i):
                        continue
                    ci_after = pruned[i][pos_i]
                    cj_end = last_c[j]
                    fj_ref = fj_e
                    ci_start = ci_after
                    fi_s = ci_after.fi
                    overlap_pen = lost_i + 2.0
                    t_cut = fj_e + 1

                df = fi_s - fj_ref
                dt = df / fps_safe
                d_px = math.hypot(
                    float(ci_start.obs.pixels[0]) - float(cj_end.obs.pixels[0]),
                    float(ci_start.obs.pixels[1]) - float(cj_end.obs.pixels[1]),
                )
                has_world = (ci_start.court_xy is not None) and (cj_end.court_xy is not None)
                d_m = _world_pair_dist(cj_end, ci_start, dt) if has_world else 0.0

                if dt <= 0.15:
                    if has_world:
                        margin_m = 1.60 if (cj_end.is_carried and ci_start.is_carried) else 2.60
                        if d_m > margin_m + 19.0 * dt:
                            continue
                        if d_m > 3.50 and dt <= 0.12 and (cj_end.is_carried and ci_start.is_carried):
                            continue
                    else:
                        allowed_px = 28.0 + df * 16.0 * fps_scale
                        if d_px > allowed_px:
                            continue
                elif dt <= 4.0:
                    if has_world:
                        if d_m > 1.80 + 19.0 * dt:
                            continue
                    else:
                        if d_px > 65.0 + 440.0 * dt:
                            continue

                trans_s = -overlap_pen
                if (
                    cj_end.carrier_tid is not None
                    and ci_start.carrier_tid is not None
                    and cj_end.carrier_tid == ci_start.carrier_tid
                    and (dt <= 1.60 or (dt <= MAX_STATIONARY_CARRIED_GAP_S and has_world and d_m <= STATIONARY_CARRIER_MAX_DISP_M))
                ):
                    trans_s += 2.20 if dt > 1.60 else 1.50
                elif has_world:
                    v_req = max(0.0, d_m - 0.85) / max(dt, 0.05)
                    if v_req > 8.5:
                        trans_s -= 0.25 * (v_req - 8.5)
                    if (not cj_end.is_carried or not ci_start.is_carried) and d_m > 3.0 and dt <= 1.20:
                        trans_s -= 1.25 * (d_m - 3.0) / max(dt, 0.25)
                    if i_uncarried_only and d_m > 3.5 and dt <= 1.50:
                        trans_s -= 3.20
                else:
                    v_px = max(0.0, d_px - 24.0) / max(dt, 0.05)
                    if v_px > 260.0:
                        trans_s -= 0.006 * (v_px - 260.0)

                cand_val = float(dp[j]) + trans_s + ns_i
                if cand_val > best_val or (cand_val == best_val and best_j != -1 and j < best_j):
                    best_val = cand_val
                    best_j = j
                    best_cut = t_cut

        dp[i] = best_val
        dp_pos_mask[i] = best_val > 0.0
        prev_idx[i] = best_j
        cut_fi[i] = best_cut

    best_end = int(np.argmax(dp))
    if dp[best_end] <= 0.0:
        return []

    seq: list[int] = []
    cur = best_end
    while cur >= 0:
        seq.append(cur)
        cur = prev_idx[cur]
    seq.reverse()

    chosen_map: dict[int, _Cand] = {}
    for pos_i, idx in enumerate(seq):
        lo_keep = cut_fi[idx] if pos_i > 0 else -10**9
        hi_keep = (cut_fi[seq[pos_i + 1]] - 1) if (pos_i + 1 < len(seq)) else 10**9
        for c in pruned[idx]:
            if lo_keep <= c.fi <= hi_keep:
                chosen_map[c.fi] = c
    return [(fi, chosen_map[fi].obs) for fi in sorted(chosen_map.keys())]


def choose_ball_in_shot(
    ball_raw: Mapping[int, Sequence[tuple[Any, ...]]],
    lo: int,
    hi: int,
    fps: float,
    trusted_frames: set[int],
    fwd_h_map: Mapping[int, np.ndarray] | None = None,
    all_frame_tracks: Mapping[int, Sequence[Any]] | None = None,
    fw: int = 1280,
    fh: int = 720,
    court_l: float = 28.65,
    court_w: float = 15.24,
    rim_to_baseline: float = 1.60,
    cameras: dict[int, BallCamera] | None = None,
) -> list[tuple[int, BallObs]]:
    """Select the globally optimal basketball trajectory inside one broadcast shot [lo, hi].

    When `fwd_h_map` (or precomputed `cameras`) is provided, executes the full v4 3D
    court-aware pipeline:
      1. Carrier-first matching via `BallCamera.match_carrier`
      2. World-space pan-invariant stationary-FP rejection (`reject_world_stationary_fps`)
      3. 3D NBA rim dwell exclusion + 3D playing-volume prism mask (`filter_playing_volume`)
      4. Multi-hypothesis tracklet linking + global 1D Viterbi DP (`select_ball_viterbi`)

    When called with only the legacy 5 positional arguments (`fwd_h_map=None`), gracefully
    falls back to pixel-space stationary-FP rejection + multi-hypothesis Viterbi DP.

    Inputs:
      ball_raw: {frame_idx: list[(bx, by, bw, bh, cf[, warmth])]} in image pixels
      lo, hi: inclusive shot frame bounds
      fps: video frame rate (Hz)
      trusted_frames: set of calibrated frame indices
      fwd_h_map: optional {frame_idx: 3x3 court-to-image homography}
      all_frame_tracks: optional {frame_idx: list[on-court player tuples]}
      fw, fh: video resolution (pixels)
      court_l, court_w, rim_to_baseline: NBA court dimensions (meters)
      cameras: optional prebuilt {frame_idx: BallCamera} cache
    Returns:
      Sorted list of `(frame_idx, BallObs)` in image pixels.
    """
    raw_by_frame: dict[int, list[BallObs]] = {}
    for fi in range(lo, hi + 1):
        if fi not in trusted_frames or fi not in ball_raw:
            continue
        obs: list[BallObs] = []
        for item in ball_raw[fi]:
            if len(item) >= 6:
                bx, by, bw, bh, cf, wrm = item[:6]
            else:
                bx, by, bw, bh, cf = item[:5]
                wrm = 0.5
            if cf >= 0.45 or (cf >= 0.16 and wrm >= 0.20):
                obs.append(
                    BallObs(
                        np.array([float(bx), float(by)], dtype=np.float64),
                        float(min(bw, bh)),
                        float(cf),
                        float(wrm),
                    )
                )
        if obs:
            raw_by_frame[fi] = obs

    if not raw_by_frame:
        return []

    # Build or reuse calibrated 3D BallCameras for frames with detections
    cam_map: dict[int, BallCamera] = {}
    if cameras is not None:
        cam_map = cameras
    elif fwd_h_map is not None:
        center = np.array([fw * 0.5, fh * 0.5], dtype=np.float64)
        shot_hs = [fwd_h_map[fi] for fi in range(lo, hi + 1) if fi in fwd_h_map]
        if len(shot_hs) >= 4:
            focal = BallCamera.focal_per_shot(shot_hs, center, fw)
            for fi in raw_by_frame:
                H = fwd_h_map.get(fi)
                if H is not None:
                    cam_map[fi] = BallCamera(H, focal, center)

    rims_3d = [
        np.array([rim_to_baseline, court_w * 0.5, RIM_Z_M], dtype=np.float64),
        np.array([court_l - rim_to_baseline, court_w * 0.5, RIM_Z_M], dtype=np.float64),
    ]
    size = np.array([court_l, court_w], dtype=np.float64)
    tracks_map = all_frame_tracks if all_frame_tracks is not None else {}

    # Enrich every candidate with 3D ray, carrier-first classification, and 3D rim projections
    cands_by_frame: dict[int, list[_Cand]] = {}
    for fi, obs_list in raw_by_frame.items():
        cam = cam_map.get(fi)
        players = tracks_map.get(fi, ())
        rim_projs = [cam.project_3d(*r) for r in rims_3d] if cam is not None else None
        enriched: list[_Cand] = []
        for ball in obs_list:
            px, py = float(ball.pixels[0]), float(ball.pixels[1])
            overlaps_p = _overlaps_on_court_player(px, py, players, court_l, court_w) if players else False
            if cam is not None:
                assert rim_projs is not None
                floor, shift = cam.floor_ray(ball)
                xy, z, tid = cam.match_carrier(ball, players) if players else (None, None, None)
                if xy is not None and not (np.all(xy >= -0.45) and np.all(xy <= size + 0.45)):
                    xy, z, tid = None, None, None
                is_carried = xy is not None
                court_xy = np.clip(xy, 0.0, size) if is_carried else None
                z_est = float(z) if (is_carried and z is not None) else DEFAULT_BALL_Z_M

                d0 = math.hypot(px - float(rim_projs[0][0]), py - float(rim_projs[0][1]))
                d1 = math.hypot(px - float(rim_projs[1][0]), py - float(rim_projs[1][1]))
                if d0 <= d1:
                    r_idx, r_dist, r_rel = 0, d0, ball.pixels - rim_projs[0]
                else:
                    r_idx, r_dist, r_rel = 1, d1, ball.pixels - rim_projs[1]

                enriched.append(
                    _Cand(
                        fi=fi,
                        obs=ball,
                        floor_xy=floor,
                        shift_xy=shift,
                        court_xy=court_xy,
                        z_est=z_est,
                        z_lo=0.10,
                        z_hi=6.50,
                        is_carried=is_carried,
                        carrier_tid=tid,
                        overlaps_player=overlaps_p,
                        rim_idx=r_idx,
                        rim_dist_px=r_dist,
                        rim_rel_px=r_rel,
                    )
                )
            else:
                enriched.append(
                    _Cand(
                        fi=fi,
                        obs=ball,
                        floor_xy=None,
                        shift_xy=None,
                        court_xy=None,
                        z_est=DEFAULT_BALL_Z_M,
                        z_lo=0.10,
                        z_hi=6.50,
                        is_carried=False,
                        carrier_tid=None,
                        overlaps_player=overlaps_p,
                        rim_idx=-1,
                        rim_dist_px=1e9,
                        rim_rel_px=None,
                    )
                )
        if enriched:
            cands_by_frame[fi] = enriched

    # Stage 1: Pan-invariant world-space stationary-FP rejection (carrier-exempt)
    cands_by_frame = reject_world_stationary_fps(cands_by_frame, fps, court_l=court_l, court_w=court_w)
    if not cands_by_frame:
        return []

    # Stage 2: 3D rim dwell exclusion + hard 3D playing-volume prism mask
    if cam_map:
        cands_by_frame = filter_playing_volume(
            cands_by_frame, all_frame_tracks, fh=fh, fps=fps, court_l=court_l, court_w=court_w
        )
        if not cands_by_frame:
            return []

    # Stage 3: Multi-hypothesis continuous tracklets + global 1D Viterbi DP
    return select_ball_viterbi(cands_by_frame, fps=fps, fh=fh)
