"""3D court playing-volume prism mask and world-space stationary false-positive filters."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .types import DEFAULT_BALL_Z_M, RIM_Z_M, _Cand


def _ray_intersects_prism(
    floor: np.ndarray,
    shift: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float = 0.10,
    z_max: float = 6.50,
) -> tuple[bool, float, float]:
    """Exact 3D slab test for ray P(z) = (floor + shift * z, z) against an axis-aligned box (meters)."""
    zlo, zhi = float(z_min), float(z_max)
    for f0, s, lo, hi in (
        (float(floor[0]), float(shift[0]), x_min, x_max),
        (float(floor[1]), float(shift[1]), y_min, y_max),
    ):
        if abs(s) < 1e-9:
            if f0 < lo or f0 > hi:
                return False, 0.0, 0.0
        else:
            t1 = (lo - f0) / s
            t2 = (hi - f0) / s
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > zlo:
                zlo = t1
            if t2 < zhi:
                zhi = t2
            if zlo > zhi:
                return False, 0.0, 0.0
    return True, zlo, zhi


def _overlaps_on_court_player(
    px: float,
    py: float,
    players: Sequence[tuple[Any, ...]],
    court_l: float,
    court_w: float,
) -> bool:
    """True when pixel (px, py) lies inside/adjacent to an on-court player's bounding box."""
    for q in players:
        bx, by, bw, bh, cx, cy = q[1], q[2], q[3], q[4], q[7], q[8]
        if not (-0.45 <= cx <= court_l + 0.45 and -0.45 <= cy <= court_w + 0.45):
            continue
        if (bx - 0.30 * bw) <= px <= (bx + 1.30 * bw) and (by - 0.14 * bh) <= py <= (by + bh + 18.0):
            return True
    return False


def reject_world_stationary_fps(
    cands_by_frame: dict[int, list[_Cand]],
    fps: float,
    radius_m: float = 0.40,
    win_s: float = 1.0,
    min_frac: float = 0.40,
    court_l: float = 28.65,
    court_w: float = 15.24,
) -> dict[int, list[_Cand]]:
    """Pan-invariant world-space stationary false-positive filter.

    For a stationary PTZ broadcast camera, the 3D ray from the camera center through ANY
    physically stationary scene point (spectator head, stands logo, rim bracket, floor ad,
    regardless of elevation Z) intersects the court floor z=0 at a constant world point
    inv(H_fi) @ [ix, iy, 1], even while the camera pans or zooms.

    Rejects any candidate whose world floor position stays within `radius_m` across
    >= `min_frac` of neighboring sampled frames in ±`win_s` (or, outside the court floor,
    persists within `radius_m` over >= 0.36s with >= 5 hits), UNLESS >= 55% of the
    stationary cluster is 3D-matched to an on-court carrier (preserving free-throw setup
    & triple-threat holds while killing crowd heads briefly passed by a player).

    Inputs:
      cands_by_frame: {frame_idx: list[_Cand]} with `floor_xy` in court meters (or None for pixel fallback)
      fps: video frame rate (Hz)
      radius_m: world floor radius threshold (meters, default 0.40 m)
      win_s: half-window duration (seconds, default 1.0 s)
      min_frac: minimum fraction of neighboring sampled frames in ±win_s (default 0.40)
      court_l, court_w: NBA court dimensions (meters)
    Returns:
      Filtered {frame_idx: list[_Cand]} preserving non-empty frames.
    """
    if not cands_by_frame:
        return {}

    frames_sorted = sorted(cands_by_frame.keys())
    n_frames = len(frames_sorted)
    frames_arr = np.array(frames_sorted, dtype=np.int64)
    step_f = max(1, int(round(fps / 30.0)))
    win_half = max(6, int(round(win_s * fps)))
    min_hits = max(4, int(round(0.22 * fps / max(1, step_f))))
    min_span_f = max(4, int(round(0.30 * fps)))
    oncourt_span_f = max(8, int(round(0.65 * fps)))
    persist_span_f = max(6, int(round(0.36 * fps)))
    persist_hits = max(5, int(round(0.22 * fps / max(1, step_f))))
    pix_r = 2.4
    pix_r2 = pix_r * pix_r

    lo_arr = np.searchsorted(frames_arr, frames_arr - win_half, side="left")
    hi_arr = np.searchsorted(frames_arr, frames_arr + win_half, side="right")
    n_win_all_f = (hi_arr - lo_arr) - 1
    idx_f_arr = np.arange(n_frames, dtype=np.int64)
    n_win_left_f = idx_f_arr - lo_arr
    n_win_right_f = (hi_arr - 1) - idx_f_arr

    flat_cands: list[_Cand] = []
    flat_fidx: list[int] = []
    flat_fi: list[int] = []
    w_indices: list[int] = []
    p_indices: list[int] = []
    for idx_f, fi in enumerate(frames_sorted):
        for cand in cands_by_frame[fi]:
            gi = len(flat_cands)
            flat_cands.append(cand)
            flat_fidx.append(idx_f)
            flat_fi.append(fi)
            if cand.floor_xy is not None:
                w_indices.append(gi)
            else:
                p_indices.append(gi)

    total_cands = len(flat_cands)
    keep_mask = np.ones(total_cands, dtype=np.bool_)

    def _eval_group(
        query_idx: list[int],
        pool_idx: list[int],
        is_world: bool,
        query_mask: np.ndarray | None = None,
    ) -> None:
        m = len(pool_idx)
        if not query_idx or m <= 1:
            return
        g_fi = np.array([flat_fi[i] for i in pool_idx], dtype=np.int64)
        g_fidx = np.array([flat_fidx[i] for i in pool_idx], dtype=np.int64)
        if is_world:
            g_fx = np.array([float(flat_cands[i].floor_xy[0]) for i in pool_idx], dtype=np.float64)  # type: ignore[index]
            g_fy = np.array([float(flat_cands[i].floor_xy[1]) for i in pool_idx], dtype=np.float64)  # type: ignore[index]
            in_court = (g_fx >= -0.25) & (g_fx <= court_l + 0.25) & (g_fy >= -0.25) & (g_fy <= court_w + 0.25)
            eff_r = radius_m + np.minimum(0.28, 0.025 * np.maximum(0.0, -g_fy - 2.0))
            g_r2 = eff_r * eff_r
            r_max = float(eff_r.max())
            g_car_self = np.array(
                [flat_cands[i].is_carried and flat_cands[i].carrier_tid is not None for i in pool_idx],
                dtype=np.bool_,
            )
            g_car_nbr = g_car_self
        else:
            g_fx = np.array([float(flat_cands[i].obs.pixels[0]) for i in pool_idx], dtype=np.float64)
            g_fy = np.array([float(flat_cands[i].obs.pixels[1]) for i in pool_idx], dtype=np.float64)
            in_court = np.zeros(m, dtype=np.bool_)
            g_r2 = np.full(m, pix_r2, dtype=np.float64)
            r_max = pix_r
            g_car_self = np.array(
                [flat_cands[i].is_carried and flat_cands[i].carrier_tid is not None for i in pool_idx],
                dtype=np.bool_,
            )
            g_car_nbr = np.array(
                [flat_cands[i].is_carried or flat_cands[i].overlaps_player for i in pool_idx],
                dtype=np.bool_,
            )

        g_conf = np.array([float(flat_cands[i].obs.confidence) for i in pool_idx], dtype=np.float64)

        # For tight stationary clusters (bounding box diameter <= min(r2) in cell), EVERY point in
        inv_r = 1.0 / max(r_max, 1e-6)
        ix_arr = np.floor(g_fx * inv_r).astype(np.int64)
        iy_arr = np.floor(g_fy * inv_r).astype(np.int64)
        cells: dict[tuple[int, int], list[int]] = {}
        for loc_k in range(m):
            key = (int(ix_arr[loc_k]), int(iy_arr[loc_k]))
            lst = cells.get(key)
            if lst is None:
                cells[key] = [loc_k]
            else:
                lst.append(loc_k)
        cell_arrs: dict[tuple[int, int], np.ndarray] = {
            k: np.array(v, dtype=np.int64) for k, v in cells.items()
        }

        hits_all = np.zeros(m, dtype=np.int64)
        hits_left = np.zeros(m, dtype=np.int64)
        hits_right = np.zeros(m, dtype=np.int64)
        car_hits = g_car_self.astype(np.int64)
        f_min = g_fi.copy()
        f_max = g_fi.copy()

        for (cx_i, cy_i), c_all_idx in cell_arrs.items():
            if query_mask is not None:
                c_idx = c_all_idx[query_mask[c_all_idx]]
                if len(c_idx) == 0:
                    continue
            else:
                c_idx = c_all_idx
            nbr_parts: list[np.ndarray] = []
            for dx_c in (-1, 0, 1):
                for dy_c in (-1, 0, 1):
                    arr_n = cell_arrs.get((cx_i + dx_c, cy_i + dy_c))
                    if arr_n is not None:
                        nbr_parts.append(arr_n)
            if len(nbr_parts) == 1:
                n_idx = nbr_parts[0]
            else:
                n_idx = np.sort(np.concatenate(nbr_parts))
            if len(n_idx) <= 1:
                continue

            nx = g_fx[n_idx]
            ny = g_fy[n_idx]
            cx_v = g_fx[c_idx]
            cy_v = g_fy[c_idx]
            c_min_x, c_max_x = float(cx_v.min()), float(cx_v.max())
            c_min_y, c_max_y = float(cy_v.min()), float(cy_v.max())
            c_mid_x = 0.5 * (c_min_x + c_max_x)
            c_mid_y = 0.5 * (c_min_y + c_max_y)
            c_rad = 0.5 * math.hypot(c_max_x - c_min_x, c_max_y - c_min_y)
            c_r_min = math.sqrt(float(g_r2[c_idx].min()))
            c_r_max = math.sqrt(float(g_r2[c_idx].max()))

            # (c_r_min - c_rad < d <= c_r_max + c_rad). Handles stationary FPs even when random
            d_from_mid = np.hypot(nx - c_mid_x, ny - c_mid_y)
            r_inner = c_r_min - c_rad - 1e-9
            r_outer = c_r_max + c_rad + 1e-9
            if r_inner >= 0.0 and not np.any((d_from_mid > r_inner) & (d_from_mid <= r_outer)):
                in_idx = n_idx[d_from_mid <= r_inner]
                if len(in_idx) <= 1:
                    continue
                n_fi = g_fi[in_idx]
                first_n = np.empty(len(in_idx), dtype=np.bool_)
                first_n[0] = True
                first_n[1:] = n_fi[1:] != n_fi[:-1]
                u_fi = n_fi[first_n]
                u_car = g_car_nbr[in_idx[first_n]].astype(np.int64)
                pref_car = np.empty(len(u_car) + 1, dtype=np.int64)
                pref_car[0] = 0
                np.cumsum(u_car, out=pref_car[1:])

                c_fi = g_fi[c_idx]
                lo = np.searchsorted(u_fi, c_fi - win_half, side="left")
                hi = np.searchsorted(u_fi, c_fi + win_half, side="right")
                pos = np.searchsorted(u_fi, c_fi, side="left")
                h_all = (hi - lo) - 1
                h_left = pos - lo
                h_right = (hi - 1) - pos
                c_add = (pref_car[hi] - pref_car[lo]) - u_car[pos]

                hits_all[c_idx] = h_all
                hits_left[c_idx] = h_left
                hits_right[c_idx] = h_right
                car_hits[c_idx] += c_add
                f_min[c_idx] = u_fi[lo]
                f_max[c_idx] = u_fi[hi - 1]
                continue

            cand_mask = d_from_mid <= r_outer
            if not np.any(cand_mask):
                continue
            n_idx_f = n_idx[cand_mask]
            if len(n_idx_f) <= 1:
                continue
            nx_f = nx[cand_mask]
            ny_f = ny[cand_mask]
            n_fi = g_fi[n_idx_f]
            n_car = g_car_nbr[n_idx_f]
            c_fi = g_fi[c_idx]
            c_r2 = g_r2[c_idx]
            lo_a = np.searchsorted(n_fi, c_fi - win_half, side="left")
            hi_a = np.searchsorted(n_fi, c_fi + win_half, side="right")
            n_c_loc = len(c_idx)
            if n_c_loc >= 16:
                chunk = 64
                for st_c in range(0, n_c_loc, chunk):
                    ed_c = min(n_c_loc, st_c + chunk)
                    l_blk = int(lo_a[st_c])
                    h_blk = int(hi_a[ed_c - 1])
                    if h_blk - l_blk <= 1:
                        continue
                    sub_fi = n_fi[l_blk:h_blk]
                    sub_x = nx_f[l_blk:h_blk]
                    sub_y = ny_f[l_blk:h_blk]
                    sub_car = n_car[l_blk:h_blk]
                    b_fi = c_fi[st_c:ed_c]
                    b_x = cx_v[st_c:ed_c]
                    b_y = cy_v[st_c:ed_c]
                    b_r2 = c_r2[st_c:ed_c]
                    df_blk = np.abs(sub_fi[None, :] - b_fi[:, None])
                    dx_blk = sub_x[None, :] - b_x[:, None]
                    dy_blk = sub_y[None, :] - b_y[:, None]
                    hit_mat = (df_blk > 0) & (df_blk <= win_half) & ((dx_blk * dx_blk + dy_blk * dy_blk) <= b_r2[:, None])
                    has_any = np.any(hit_mat, axis=1)
                    if not np.any(has_any):
                        continue
                    all_unique_f = len(sub_fi) <= 1 or bool(np.all(sub_fi[1:] != sub_fi[:-1]))
                    if all_unique_f:
                        h_t = np.count_nonzero(hit_mat, axis=1)
                        h_l = np.count_nonzero(hit_mat & (sub_fi[None, :] < b_fi[:, None]), axis=1)
                        c_a = np.count_nonzero(hit_mat & sub_car[None, :], axis=1)
                        first_j = np.argmax(hit_mat, axis=1)
                        last_j = (len(sub_fi) - 1) - np.argmax(hit_mat[:, ::-1], axis=1)
                        for r_i in np.flatnonzero(has_any):
                            gi_k = int(c_idx[st_c + int(r_i)])
                            hits_all[gi_k] = int(h_t[r_i])
                            hits_left[gi_k] = int(h_l[r_i])
                            hits_right[gi_k] = int(h_t[r_i] - h_l[r_i])
                            car_hits[gi_k] += int(c_a[r_i])
                            f0_m = int(sub_fi[int(first_j[r_i])])
                            f1_m = int(sub_fi[int(last_j[r_i])])
                            fk_i = int(b_fi[r_i])
                            if f0_m < fk_i:
                                f_min[gi_k] = f0_m
                            if f1_m > fk_i:
                                f_max[gi_k] = f1_m
                    else:
                        for r_i in np.flatnonzero(has_any):
                            m_row = hit_mat[r_i]
                            m_fi = sub_fi[m_row]
                            m_car = sub_car[m_row]
                            if len(m_fi) > 1:
                                first_m = np.empty(len(m_fi), dtype=np.bool_)
                                first_m[0] = True
                                first_m[1:] = m_fi[1:] != m_fi[:-1]
                                m_fi = m_fi[first_m]
                                m_car = m_car[first_m]
                            gi_k = int(c_idx[st_c + int(r_i)])
                            fk_i = int(b_fi[r_i])
                            h_t_i = len(m_fi)
                            h_l_i = int(np.searchsorted(m_fi, fk_i, side="left"))
                            hits_all[gi_k] = h_t_i
                            hits_left[gi_k] = h_l_i
                            hits_right[gi_k] = h_t_i - h_l_i
                            car_hits[gi_k] += int(np.count_nonzero(m_car))
                            if int(m_fi[0]) < fk_i:
                                f_min[gi_k] = int(m_fi[0])
                            if int(m_fi[-1]) > fk_i:
                                f_max[gi_k] = int(m_fi[-1])
            else:
                for k_loc in range(n_c_loc):
                    l_k = int(lo_a[k_loc])
                    h_k = int(hi_a[k_loc])
                    if h_k - l_k <= 1:
                        continue
                    fk = int(c_fi[k_loc])
                    sub_fi = n_fi[l_k:h_k]
                    dx = nx_f[l_k:h_k] - cx_v[k_loc]
                    dy = ny_f[l_k:h_k] - cy_v[k_loc]
                    m_hit = (sub_fi != fk) & ((dx * dx + dy * dy) <= c_r2[k_loc])
                    if not np.any(m_hit):
                        continue
                    m_fi = sub_fi[m_hit]
                    m_car = n_car[l_k:h_k][m_hit]
                    if len(m_fi) > 1:
                        first_m = np.empty(len(m_fi), dtype=np.bool_)
                        first_m[0] = True
                        first_m[1:] = m_fi[1:] != m_fi[:-1]
                        m_fi = m_fi[first_m]
                        m_car = m_car[first_m]
                    gi_k = int(c_idx[k_loc])
                    h_t = len(m_fi)
                    h_l = int(np.searchsorted(m_fi, fk, side="left"))
                    hits_all[gi_k] = h_t
                    hits_left[gi_k] = h_l
                    hits_right[gi_k] = h_t - h_l
                    car_hits[gi_k] += int(np.count_nonzero(m_car))
                    if int(m_fi[0]) < fk:
                        f_min[gi_k] = int(m_fi[0])
                    if int(m_fi[-1]) > fk:
                        f_max[gi_k] = int(m_fi[-1])

        span_f = f_max - f_min
        req_span = np.where(in_court & (g_conf >= 0.55), oncourt_span_f, min_span_f)
        nw_all = n_win_all_f[g_fidx]
        nw_left = n_win_left_f[g_fidx]
        nw_right = n_win_right_f[g_fidx]
        side_thr = max(min_frac, 0.45)

        cond_base = (hits_all >= min_hits) & (span_f >= req_span)
        c_all = (nw_all > 0) & ((hits_all / np.maximum(nw_all, 1).astype(np.float64)) >= min_frac)
        c_left = (nw_left >= min_hits) & ((hits_left / np.maximum(nw_left, 1).astype(np.float64)) >= side_thr)
        c_right = (nw_right >= min_hits) & ((hits_right / np.maximum(nw_right, 1).astype(np.float64)) >= side_thr)
        is_stat = cond_base & (c_all | c_left | c_right)
        if is_world:
            is_stat |= (~in_court) & (hits_all >= persist_hits) & (span_f >= persist_span_f)

        drop_local = is_stat & ((car_hits.astype(np.float64) / (hits_all.astype(np.float64) + 1.0)) < 0.55)
        if query_mask is not None:
            drop_local &= query_mask
        if np.any(drop_local):
            for loc_i in np.flatnonzero(drop_local):
                keep_mask[pool_idx[int(loc_i)]] = False

    _eval_group(w_indices, w_indices, is_world=True)
    if p_indices:
        p_mask = np.zeros(total_cands, dtype=np.bool_)
        p_mask[p_indices] = True
        _eval_group(p_indices, list(range(total_cands)), is_world=False, query_mask=p_mask)

    out: dict[int, list[_Cand]] = {}
    pos = 0
    for fi in frames_sorted:
        c_list = cands_by_frame[fi]
        n_c = len(c_list)
        kept = [c_list[k] for k in range(n_c) if keep_mask[pos + k]]
        pos += n_c
        if kept:
            out[fi] = kept
    return out


def filter_playing_volume(
    cands_by_frame: dict[int, list[_Cand]],
    all_frame_tracks: Mapping[int, Sequence[Any]] | None,
    fh: int,
    fps: float,
    court_l: float = 28.65,
    court_w: float = 15.24,
) -> dict[int, list[_Cand]]:
    """Apply 3D rim dwell exclusion and hard 3D NBA court playing-volume prism mask.

    Rules applied:
      1. 3D rim exclusion: reject uncarried detections dwelling within 18 px of either
         projected 3D NBA rim for > 0.35s without moving relative to the rim.
      2. Carrier-first preservation: candidates with `is_carried == True` (already matched
         by `BallCamera.match_carrier` inside court bounds) bypass airborne prism rejection.
      3. Airborne 3D prism mask: require viewing ray `floor + shift * z` to intersect
         `x in [-0.5, court_l + 0.5], y in [0.15, court_w - 0.14], z in [0.10, 6.50]` m.
      4. Low airborne hard gate (`iy > 0.36 * fh`): require `floor_y >= -0.90 m`,
         `point_at_height(1.15)` inside `y in [0.40, court_w - 0.40]`, AND within `4.8 m`
         of at least one on-court player (or within `110 px` of a 3D rim).

    Inputs:
      cands_by_frame: {frame_idx: list[_Cand]} with 3D ray, carrier, and rim info populated
      all_frame_tracks: {frame_idx: list[track_tuple]} or None
      fh: video frame height (pixels)
      fps: frame rate (Hz)
      court_l, court_w: NBA court dimensions (meters)
    Returns:
      Filtered {frame_idx: list[_Cand]}.
    """
    if not cands_by_frame:
        return {}

    frames_sorted = sorted(cands_by_frame.keys())
    step_f = max(1, int(round(fps / 30.0)))
    rim_dwell_win_f = max(8, int(round(0.80 * fps)))
    rim_dwell_span_f = max(5, int(round(0.35 * fps)))
    rim_dwell_min_hits = max(3, int(round(0.18 * fps / max(1, step_f))))
    rim_radius_px = 18.0
    rim_move_r2 = 7.5 * 7.5
    low_iy_thr = 0.36 * float(fh)
    tracks_map = all_frame_tracks if all_frame_tracks is not None else {}

    # Pass 1: Identify uncarried detections dwelling motionless within 18 px of a 3D rim for > 0.35s
    rim_dwell_reject: set[tuple[int, int]] = set()
    rim_cands_by_rid: dict[int, list[tuple[int, int, float, float, float]]] = {0: [], 1: []}
    for fi in frames_sorted:
        for c_idx, cand in enumerate(cands_by_frame[fi]):
            if (not cand.is_carried) and cand.rim_rel_px is not None and cand.rim_dist_px <= rim_radius_px + 4.0:
                if cand.rim_idx in rim_cands_by_rid:
                    rim_cands_by_rid[cand.rim_idx].append(
                        (fi, c_idx, float(cand.rim_rel_px[0]), float(cand.rim_rel_px[1]), float(cand.rim_dist_px))
                    )

    for _r_id, rlist in rim_cands_by_rid.items():
        nr = len(rlist)
        if nr <= 1:
            continue
        r_fi = np.array([x[0] for x in rlist], dtype=np.int64)
        r_rx = np.array([x[2] for x in rlist], dtype=np.float64)
        r_ry = np.array([x[3] for x in rlist], dtype=np.float64)
        r_dist = np.array([x[4] for x in rlist], dtype=np.float64)
        for k in range(nr):
            if r_dist[k] > rim_radius_px:
                continue
            fk = int(r_fi[k])
            lo_r = int(np.searchsorted(r_fi, fk - rim_dwell_win_f, side="left"))
            hi_r = int(np.searchsorted(r_fi, fk + rim_dwell_win_f, side="right"))
            if hi_r - lo_r <= 1:
                continue
            sub_fi = r_fi[lo_r:hi_r]
            drx = r_rx[lo_r:hi_r] - r_rx[k]
            dry = r_ry[lo_r:hi_r] - r_ry[k]
            m = (sub_fi != fk) & ((drx * drx + dry * dry) <= rim_move_r2)
            if np.any(m):
                m_fi = sub_fi[m]
                n_uniq = 1 + int(np.count_nonzero(m_fi[1:] != m_fi[:-1]))
                if n_uniq >= rim_dwell_min_hits:
                    fmin = min(fk, int(m_fi[0]))
                    fmax = max(fk, int(m_fi[-1]))
                    if (fmax - fmin) > rim_dwell_span_f:
                        rim_dwell_reject.add((fk, rlist[k][1]))

    # Pass 2: Hard 3D playing-volume prism mask + low airborne gate + high-stands motion gate
    out: dict[int, list[_Cand]] = {}
    size = np.array([court_l, court_w], dtype=np.float64)
    high_mot_win_f = max(4, int(round(0.25 * fps)))
    for idx_f, fi in enumerate(frames_sorted):
        players = tracks_map.get(fi, ())
        lo_m = bisect_left(frames_sorted, fi - high_mot_win_f)
        hi_m = bisect_right(frames_sorted, fi + high_mot_win_f)
        kept: list[_Cand] = []
        for c_idx, cand in enumerate(cands_by_frame[fi]):
            if (fi, c_idx) in rim_dwell_reject:
                continue

            # Gold-tier carried ball already verified on court by match_carrier
            if cand.is_carried:
                kept.append(cand)
                continue

            # If no camera homography was supplied (legacy 5-arg fallback), keep candidate
            if cand.floor_xy is None or cand.shift_xy is None:
                kept.append(cand)
                continue

            # 3D ray vs NBA playing-volume prism intersection
            hit, zlo, zhi = _ray_intersects_prism(
                cand.floor_xy,
                cand.shift_xy,
                x_min=-0.50,
                x_max=court_l + 0.50,
                y_min=0.15,
                y_max=court_w - 0.14,
                z_min=0.10,
                z_max=6.50,
            )
            if not hit:
                continue

            iy = float(cand.obs.pixels[1])
            floor_y = float(cand.floor_xy[1])
            p115 = cand.floor_xy + cand.shift_xy * DEFAULT_BALL_Z_M
            cand.z_lo = float(zlo)
            cand.z_hi = float(zhi)

            if iy > low_iy_thr:
                # Low airborne candidate (not high shot arc): hard anti-stands gates.
                # Note: near-sideline floor bounces (z~0.15m, floor_y>8m) have floor_y inside
                # the court while p115 overshoots court_w; test in-bounds ray at z in [0.10, 1.35].
                z_low_ok = zlo <= 1.35 and zhi >= 0.10
                y_at_z = float(p115[1])
                z_use = DEFAULT_BALL_Z_M
                if y_at_z > court_w - 0.40 and floor_y <= court_w - 0.40 and float(cand.shift_xy[1]) > 1e-6:
                    # Clamp height downward for a low bounce near the near sideline
                    z_cap = (court_w - 0.40 - floor_y) / float(cand.shift_xy[1])
                    z_use = float(np.clip(z_cap, max(0.12, zlo), DEFAULT_BALL_Z_M))
                p_use = cand.floor_xy + cand.shift_xy * z_use

                # Compute nearest on-court player distance once
                min_pdist = (
                    min(
                        math.hypot(float(p_use[0]) - float(q[7]), float(p_use[1]) - float(q[8]))
                        for q in players
                    )
                    if players
                    else 0.0
                )

                # Hard floor_y >= -0.90 m anti-stands gate; allow only high-confidence moving
                # passes deep inside the court (p115_y >= 1.8m) close to an on-court player (<=3.2m)
                deep_court_pass = (
                    cand.obs.confidence >= 0.55
                    and 0.40 <= float(p_use[0]) <= court_l - 0.40
                    and 1.80 <= float(p_use[1]) <= court_w - 0.80
                    and (not players or min_pdist <= 3.2)
                )
                if floor_y < -0.90 and not deep_court_pass:
                    continue
                if not z_low_ok:
                    continue
                if not (-0.50 <= float(p_use[0]) <= court_l + 0.50 and 0.40 <= float(p_use[1]) <= court_w - 0.40):
                    continue
                if players and min_pdist > 4.8 and cand.rim_dist_px > 110.0:
                    continue
                cand.z_est = z_use
                cand.court_xy = np.clip(p_use, 0.0, size)
            else:
                # High airborne candidate (iy <= 0.36 * fh): if floor ray projects deep into far stands
                # (floor_y < -2.0 m), require genuine physical motion across ±0.25s neighbors
                # (>= 12 px 2D displacement AND >= 0.45 m world floor displacement, or moving rim arc)
                # so stationary/panning upper-stands spectator heads are rejected.
                if floor_y < -2.0:
                    cx_px, cy_px = float(cand.obs.pixels[0]), float(cand.obs.pixels[1])
                    fx0, fy0 = float(cand.floor_xy[0]), float(cand.floor_xy[1])
                    has_moving_neighbor = False
                    for j in range(lo_m, hi_m):
                        fj = frames_sorted[j]
                        if fj == fi:
                            continue
                        df_m = abs(fj - fi)
                        max_px_link = 24.0 + df_m * 16.0 * (60.0 / max(fps, 1.0))
                        for q in cands_by_frame[fj]:
                            d_px = math.hypot(float(q.obs.pixels[0]) - cx_px, float(q.obs.pixels[1]) - cy_px)
                            if d_px > max_px_link:
                                continue
                            if q.is_carried:
                                has_moving_neighbor = True
                                break
                            if q.floor_xy is not None:
                                d_w = math.hypot(float(q.floor_xy[0]) - fx0, float(q.floor_xy[1]) - fy0)
                                if d_px >= 12.0 and d_w >= 0.45:
                                    has_moving_neighbor = True
                                    break
                        if has_moving_neighbor:
                            break
                    if not has_moving_neighbor:
                        continue

                # High airborne candidate (shot/lob arc): place initial 3D proxy inside valid prism interval
                z_proxy = float(np.clip(DEFAULT_BALL_Z_M, zlo, min(zhi, 4.6)))
                if cand.rim_dist_px <= 95.0 and zlo <= RIM_Z_M <= zhi:
                    z_proxy = RIM_Z_M
                cand.z_est = z_proxy
                cand.court_xy = np.clip(cand.floor_xy + cand.shift_xy * z_proxy, 0.0, size)

            kept.append(cand)

        if kept:
            out[fi] = kept

    return out
