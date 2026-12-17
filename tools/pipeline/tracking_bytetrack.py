"""Adaptive-FPS two-stage ByteTrack with shadow-resilient team guard and intra-shot reconnect."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import heapq
import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import LAB_CLUSTER_WEIGHTS, box_iou
from .team_color import _effective_lab_cluster_weights, team_margin_score
from .tracking_smoothing import (
    _absorb_clone_tracks,
    _bridge_distance_cap_m,
    _bridge_hermite,
    _compute_bridge_tangents_f,
    _has_endpoint_occluder,
    _is_open_air_bridge,
    filter_crowd_detections,
    smooth_track_series,
    suppress_cross_team_duplicate_tracks,
)


def _weighted_median_lab(entries: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Compute per-channel weighted median CIE Lab [L, a, b] from (lab_vec3, weight) pairs.

    Inputs:
      entries: non-empty list of (np.ndarray(3,) in OpenCV 8-bit Lab [0..255], positive weight).
    Returns:
      np.ndarray(3,) float32 weighted median CIE Lab vector.
    """
    labs = np.stack([e[0] for e in entries], axis=0).astype(np.float32)
    ws = np.array([max(1e-4, float(e[1])) for e in entries], dtype=np.float64)
    out = np.zeros(3, dtype=np.float32)
    half = 0.5 * float(ws.sum())
    for c in range(3):
        order = np.argsort(labs[:, c])
        cs = np.cumsum(ws[order])
        idx = min(int(np.searchsorted(cs, half)), len(order) - 1)
        out[c] = labs[order[idx], c]
    return out


def _lab_vote_weight(
    bx: float,
    bw: float,
    cf: float,
    ts: float,
    lab: np.ndarray | None,
    is_pose: bool,
    fw: int,
    has_shard: bool = False,
) -> float:
    """Compute shadow- and edge-guarded reliability weight for a detection's CIE Lab team vote.

    Inputs:
      bx, bw: detection bbox left x and width in image pixels.
      cf: detector confidence in [0, 1].
      ts: normalized signed team Lab margin score in [-1.5, 1.5].
      lab: CIE Lab [L, a, b] in [0..255] or None.
      is_pose: True when Lab comes from pose-warped torso+shorts cloth.
      fw: full video frame width in pixels.
      has_shard: True when Lab was freshly extracted from high-res shard crops.
    Returns:
      Positive scalar vote weight; downweights extreme edges (x < 0.08*fw or x > 0.92*fw) and
      ambiguous strong-shadow frames (L < 95 at edges or low margin) symmetrically without biasing
      genuinely dark-jersey teams toward the lighter cluster.
    """
    w = float(np.clip(cf, 0.20, 1.0))
    if has_shard:
        w *= 2.0
    if is_pose:
        w *= 1.40
    x_ctr = bx + 0.5 * bw
    in_edge = (x_ctr < 0.08 * fw) or (x_ctr > 0.92 * fw)
    if in_edge:
        w *= 0.30
    if lab is not None and float(lab[0]) < 95.0 and (in_edge or abs(ts) < 0.25):
        w *= 0.45
    w *= (0.65 + 0.70 * min(1.0, abs(ts)))
    return float(w)


def _running_medians(vals: Sequence[float]) -> list[float]:
    """Exact O(N log N) running median of prefixes vals[:k] for k = 1..N (dual heaps)."""
    lo: list[float] = []  # max-heap (negated)
    hi: list[float] = []  # min-heap
    out: list[float] = []
    heappush = heapq.heappush
    heappop = heapq.heappop
    heappushpop = heapq.heappushpop
    for x in vals:
        if len(lo) == len(hi):
            heappush(lo, -heappushpop(hi, x))
            out.append(-lo[0])
        else:
            heappush(hi, -heappushpop(lo, -x))
            out.append(0.5 * (-lo[0] + hi[0]))
    return out


def _split_cross_team_track(tr: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    """Split a finished ByteTrack trajectory if its clean Lab margin flips teams mid-track.

    Inputs:
      tr: candidate finished track dict containing `obs`, `obs_ts`, `votes_w`, `clean_ts`,
          `lab_entries`, and `crop_ref_entries` with frame indices.
      fps: video frame rate in Hz.
    Returns:
      List of 1 or more temporally disjoint pure-team track dicts.
    """
    seq = tr.get("clean_ts", [])
    if len(seq) < 12:
        return [tr]
    seq_s = sorted(seq, key=lambda x: x[0])
    n = len(seq_s)
    min_side = 6
    min_dur_f = int(round(0.45 * fps))
    tss_list = [float(x[1]) for x in seq_s]
    fis_list = [int(x[0]) for x in seq_s]

    left_meds = _running_medians(tss_list)
    right_meds_rev = _running_medians(tss_list[::-1])
    pos_pref = [0] * (n + 1)
    neg_pref = [0] * (n + 1)
    p_acc = 0
    n_acc = 0
    for idx_v, v in enumerate(tss_list):
        if v > 0.0:
            p_acc += 1
        elif v < 0.0:
            n_acc += 1
        pos_pref[idx_v + 1] = p_acc
        neg_pref[idx_v + 1] = n_acc
    tot_pos = p_acc
    tot_neg = n_acc
    f0 = fis_list[0]
    f_last = fis_list[-1]

    best_k: int | None = None
    best_gain = 0.0
    best_fi: int | None = None
    for k in range(min_side, n - min_side + 1):
        if (fis_list[k - 1] - f0) < min_dur_f or (f_last - fis_list[k]) < min_dur_f:
            continue
        ml = left_meds[k - 1]
        mr = right_meds_rev[n - k - 1]
        if ml * mr >= 0.0 or abs(ml) < 0.32 or abs(mr) < 0.32:
            continue
        lp = (pos_pref[k] if ml > 0.0 else neg_pref[k]) / float(k)
        rk = n - k
        rp = ((tot_pos - pos_pref[k]) if mr > 0.0 else (tot_neg - neg_pref[k])) / float(rk)
        if lp < 0.72 or rp < 0.72:
            continue
        gain = abs(ml - mr) * (lp if lp < rp else rp) * (k if k < rk else rk)
        if gain > best_gain:
            best_gain = gain
            best_k = k
            best_fi = (fis_list[k - 1] + fis_list[k]) // 2
    if best_k is None or best_fi is None:
        return [tr]

    def _slice(lo_f: int, hi_f: int) -> dict[str, Any]:
        sub_obs = [o for o in tr["obs"] if lo_f <= o[0] <= hi_f]
        sub_obs_ts = [(fi_v, ts_v) for fi_v, ts_v in tr["obs_ts"] if lo_f <= fi_v <= hi_f]
        sub_votes_w = [(fi_v, ts_v, w_v) for fi_v, ts_v, w_v in tr["votes_w"] if lo_f <= fi_v <= hi_f]
        sub_lab_e = [(fi_v, lab_v, w_v, ip_v) for fi_v, lab_v, w_v, ip_v in tr["lab_entries"] if lo_f <= fi_v <= hi_f]
        sub_ref_e = [(fi_v, ref_v) for fi_v, ref_v in tr["crop_ref_entries"] if lo_f <= fi_v <= hi_f]
        sub_clean = [x for x in tr["clean_ts"] if lo_f <= x[0] <= hi_f]
        return {
            "id": tr["id"],
            "obs": sub_obs,
            "obs_ts": sub_obs_ts,
            "all_ts": [ts_v for _, ts_v in sub_obs_ts],
            "votes_w": sub_votes_w,
            "lab_entries": sub_lab_e,
            "crop_ref_entries": sub_ref_e,
            "crop_refs": [ref_v for _, ref_v in sub_ref_e],
            "labs": [lab_v for _, lab_v, _, _ in sub_lab_e],
            "clean_ts": sub_clean,
        }

    out: list[dict[str, Any]] = []
    for part in (_slice(-1, best_fi), _slice(best_fi + 1, 10**9)):
        if part["obs"]:
            out.extend(_split_cross_team_track(part, fps))
    return out


def track_shot_bytetrack(
    shot_frames: list[int],
    det_by_frame: dict[int, list[tuple[Any, ...]]],
    next_tid: int,
    team_centroids: tuple[np.ndarray, np.ndarray] | None,
    fwd_h_map: dict[int, np.ndarray],
    fps: float,
    stride: int,
    shard_torso_lab: dict[tuple[int, int], np.ndarray] | None = None,
    fw: int = 1280,
) -> tuple[dict[int, list[tuple[Any, ...]]], dict[int, dict[str, Any]], int, int, list[float]]:
    """Adaptive-FPS two-stage ByteTrack + shadow-resilient team guard + intra-shot reconnect."""
    active: dict[int, dict[str, Any]] = {}
    finished: list[dict[str, Any]] = []
    tid = next_tid
    max_gap = max(16, int(round(1.20 * fps)))
    bridge_gap = max(12, int(round(1.35 * fps)))
    est_thr = max(4, int(round(0.15 * fps)))
    min_obs = max(3, int(round(0.15 * fps / max(1, stride))))
    filtered_dets_by_frame: dict[int, list[tuple[Any, ...]]] = {}

    def predict_state(
        tr: dict[str, Any],
        fi: int,
    ) -> tuple[tuple[float, float, float, float], tuple[float, float], float]:
        dt = max(1, fi - tr["last_f"]) / max(fps, 1.0)
        dt_c = min(dt, 0.35)
        pcx = tr["court"][0] + tr["vc"][0] * dt_c
        pcy = tr["court"][1] + tr["vc"][1] * dt_c
        bx, by, bw, bh = tr["box"]
        pb = (bx + tr["vb"][0] * dt_c, by + tr["vb"][1] * dt_c, bw, bh)
        return pb, (pcx, pcy), dt

    def assign_stage(
        act_ids: list[int],
        det_idxs: list[int],
        dets: list[tuple[Any, ...]],
        det_overlapped: list[bool],
        fi: int,
        cost_thr: float,
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        n_a = len(act_ids)
        n_d = len(det_idxs)
        if n_a == 0 or n_d == 0:
            return [], set(), set()

        inv_fps_l = 1.0 / max(fps, 1.0)
        p_bx0 = np.empty(n_a, dtype=np.float64)
        p_by0 = np.empty(n_a, dtype=np.float64)
        p_bx1 = np.empty(n_a, dtype=np.float64)
        p_by1 = np.empty(n_a, dtype=np.float64)
        p_area = np.empty(n_a, dtype=np.float64)
        p_cx = np.empty(n_a, dtype=np.float64)
        p_cy = np.empty(n_a, dtype=np.float64)
        max_dist_a = np.empty(n_a, dtype=np.float64)
        tr_ts_a = np.empty(n_a, dtype=np.float64)
        tr_conf_a = np.empty(n_a, dtype=np.bool_)
        for ti, k in enumerate(act_ids):
            tr = active[k]
            dt = (fi - tr["last_f"]) * inv_fps_l
            if dt < inv_fps_l:
                dt = inv_fps_l
            dt_c = dt if dt < 0.35 else 0.35
            bx, by, bw, bh = tr["box"]
            pbx = bx + tr["vb"][0] * dt_c
            pby = by + tr["vb"][1] * dt_c
            p_bx0[ti] = pbx
            p_by0[ti] = pby
            p_bx1[ti] = pbx + bw
            p_by1[ti] = pby + bh
            p_area[ti] = bw * bh
            p_cx[ti] = tr["court"][0] + tr["vc"][0] * dt_c
            p_cy[ti] = tr["court"][1] + tr["vc"][1] * dt_c
            md = 1.35 + 4.8 * dt
            max_dist_a[ti] = 3.0 if md > 3.0 else md
            ema = tr["ema_ts"]
            tr_ts_a[ti] = ema
            tr_conf_a[ti] = (tr["n_clean_votes"] >= 4) and (abs(ema) >= 0.30)

        d_bx0 = np.empty(n_d, dtype=np.float64)
        d_by0 = np.empty(n_d, dtype=np.float64)
        d_bx1 = np.empty(n_d, dtype=np.float64)
        d_by1 = np.empty(n_d, dtype=np.float64)
        d_area = np.empty(n_d, dtype=np.float64)
        d_cx = np.empty(n_d, dtype=np.float64)
        d_cy = np.empty(n_d, dtype=np.float64)
        d_ts = np.empty(n_d, dtype=np.float64)
        d_ov = np.empty(n_d, dtype=np.bool_)
        d_edge = np.empty(n_d, dtype=np.bool_)
        d_strong_or_ref = np.empty(n_d, dtype=np.bool_)
        edge_lo = 0.08 * fw
        edge_hi = 0.92 * fw
        for dj, di in enumerate(det_idxs):
            d = dets[di]
            bx, by, bw, bh = d[0], d[1], d[2], d[3]
            d_bx0[dj] = bx
            d_by0[dj] = by
            d_bx1[dj] = bx + bw
            d_by1[dj] = by + bh
            d_area[dj] = bw * bh
            d_cx[dj] = d[6]
            d_cy[dj] = d[7]
            dt_s = d[9]
            d_ts[dj] = dt_s
            d_ov[dj] = det_overlapped[di]
            xc = bx + 0.5 * bw
            d_edge[dj] = (xc < edge_lo) or (xc > edge_hi)
            d_strong_or_ref[dj] = (d[11] is not None) or (abs(dt_s) >= 0.55)

        # Vectorized (A, D) IoU and court-distance matrices
        ix0 = np.maximum(p_bx0[:, None], d_bx0[None, :])
        iy0 = np.maximum(p_by0[:, None], d_by0[None, :])
        ix1 = np.minimum(p_bx1[:, None], d_bx1[None, :])
        iy1 = np.minimum(p_by1[:, None], d_by1[None, :])
        inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
        union = p_area[:, None] + d_area[None, :] - inter
        iou_mat = np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)
        dist_mat = np.hypot(d_cx[None, :] - p_cx[:, None], d_cy[None, :] - p_cy[:, None])

        is_near = (dist_mat <= 2.4) | (iou_mat >= 0.08)
        near_cnt = np.sum(is_near, axis=0)
        has_rival = (near_cnt[None, :] - is_near.astype(np.int64)) > 0

        valid = (iou_mat >= 0.10) | (dist_mat <= max_dist_a[:, None])
        base_c = 0.52 * (1.0 - iou_mat) + 0.48 * np.minimum(dist_mat / 2.6, 1.0)

        abs_d_ts = np.abs(d_ts)[None, :]
        opp_sign = (tr_ts_a[:, None] * d_ts[None, :]) < 0.0
        cond_a = tr_conf_a[:, None] & (abs_d_ts >= 0.35) & opp_sign
        cond_a_hard = (
            cond_a
            & (has_rival | (iou_mat < 0.35))
            & (~d_ov[None, :])
            & (~d_edge[None, :])
            & d_strong_or_ref[None, :]
        )
        cond_a_med = cond_a & (~cond_a_hard) & has_rival
        cond_a_soft = cond_a & (~cond_a_hard) & (~has_rival)
        cond_b = (~cond_a) & has_rival & (np.abs(tr_ts_a)[:, None] >= 0.25) & (abs_d_ts >= 0.25) & opp_sign

        base_c = np.where(
            cond_a_hard,
            base_c + 1.25,
            np.where(cond_a_med | cond_b, base_c + 0.55, np.where(cond_a_soft, base_c + 0.20, base_c)),
        )
        cost = np.where(valid, base_c, 1e6)

        rows, cols = linear_sum_assignment(cost)
        pairs: list[tuple[int, int]] = []
        mt: set[int] = set()
        md: set[int] = set()
        for r, c in zip(rows, cols):
            if cost[r, c] < cost_thr:
                pairs.append((act_ids[r], det_idxs[c]))
                mt.add(act_ids[r])
                md.add(det_idxs[c])
        return pairs, mt, md

    def update_tr(tr: dict[str, Any], fi: int, d: tuple[Any, ...], overlapped: bool) -> None:
        dt = max(1, fi - tr["last_f"]) / max(fps, 1.0)
        if dt <= 0.40:
            inv_dt = 1.0 / dt
            vx = (d[6] - tr["court"][0]) * inv_dt
            vx = -11.0 if vx < -11.0 else (11.0 if vx > 11.0 else vx)
            vy = (d[7] - tr["court"][1]) * inv_dt
            vy = -11.0 if vy < -11.0 else (11.0 if vy > 11.0 else vy)
            vbx = (d[0] - tr["box"][0]) * inv_dt
            vbx = -1200.0 if vbx < -1200.0 else (1200.0 if vbx > 1200.0 else vbx)
            vby = (d[1] - tr["box"][1]) * inv_dt
            vby = -900.0 if vby < -900.0 else (900.0 if vby > 900.0 else vby)
            tr["vc"] = (0.55 * tr["vc"][0] + 0.45 * vx, 0.55 * tr["vc"][1] + 0.45 * vy)
            tr["vb"] = (0.55 * tr["vb"][0] + 0.45 * vbx, 0.55 * tr["vb"][1] + 0.45 * vby)
        tr["last_f"] = fi
        tr["box"] = d[:4]
        tr["foot"] = (d[4], d[5])
        tr["court"] = (d[6], d[7])
        tr["obs"].append((fi, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8]))
        tr["obs_ts"].append((fi, d[9]))
        tr["all_ts"].append(d[9])
        if not overlapped:
            has_sh = (d[11] is not None and shard_torso_lab is not None and (d[11][0], d[11][1]) in shard_torso_lab)
            is_p = (d[11] is not None and d[11][2] == 1)
            w_v = _lab_vote_weight(d[0], d[2], d[8], d[9], d[10], is_p, fw, has_shard=has_sh)
            x_ctr = d[0] + 0.5 * d[2]
            in_edge = (x_ctr < 0.08 * fw) or (x_ctr > 0.92 * fw)
            if abs(d[9]) > 0.08:
                tr["votes_w"].append((fi, d[9], w_v))
                if not in_edge:
                    tr["ts_num"] = 0.97 * tr["ts_num"] + w_v * d[9]
                    tr["ts_den"] = 0.97 * tr["ts_den"] + w_v
                    tr["ema_ts"] = tr["ts_num"] / max(tr["ts_den"], 1e-6)
                    tr["n_clean_votes"] += 1
                    tr["clean_ts"].append((fi, d[9], w_v))
                    if has_sh:
                        tr["clean_ts_shard"].append((fi, d[9], w_v))
            if d[10] is not None:
                tr["labs"].append(d[10])
                tr["lab_entries"].append((fi, d[10], w_v, is_p))
            if d[11] is not None:
                tr["crop_refs"].append(d[11])
                tr["crop_ref_entries"].append((fi, d[11]))

    for fi in shot_frames:
        dets = filter_crowd_detections(fi, det_by_frame.get(fi, []), fwd_h_map)
        filtered_dets_by_frame[fi] = dets
        for k in [k for k, tr in active.items() if fi - tr["last_f"] > max_gap]:
            finished.append(active.pop(k))
        n_dets = len(dets)
        if n_dets <= 1:
            det_overlapped = [False] * n_dets
        else:
            bx0 = np.array([d[0] for d in dets], dtype=np.float64)
            by0 = np.array([d[1] for d in dets], dtype=np.float64)
            bw0 = np.array([d[2] for d in dets], dtype=np.float64)
            bh0 = np.array([d[3] for d in dets], dtype=np.float64)
            bx1 = bx0 + bw0
            by1 = by0 + bh0
            area0 = bw0 * bh0
            ix0 = np.maximum(bx0[:, None], bx0[None, :])
            iy0 = np.maximum(by0[:, None], by0[None, :])
            ix1 = np.minimum(bx1[:, None], bx1[None, :])
            iy1 = np.minimum(by1[:, None], by1[None, :])
            inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
            union = area0[:, None] + area0[None, :] - inter
            ov_mat = (union > 0.0) & (inter >= 0.30 * union)
            np.fill_diagonal(ov_mat, False)
            det_overlapped = np.any(ov_mat, axis=1).tolist()
        hi_idxs = [i for i, d in enumerate(dets) if d[8] >= 0.35]
        lo_idxs = [i for i, d in enumerate(dets) if 0.16 <= d[8] < 0.35]

        act_ids = list(active.keys())
        p1, mt1, md1 = assign_stage(act_ids, hi_idxs, dets, det_overlapped, fi, 0.90)
        for k, di in p1:
            update_tr(active[k], fi, dets[di], det_overlapped[di])

        rem_act = [k for k in act_ids if k not in mt1]
        p2, _, md2 = assign_stage(rem_act, lo_idxs, dets, det_overlapped, fi, 0.82)
        for k, di in p2:
            update_tr(active[k], fi, dets[di], det_overlapped[di])

        for di in hi_idxs:
            if di in md1:
                continue
            d = dets[di]
            if any(box_iou(active[k]["box"], d[:4]) >= 0.55 for k in mt1):
                continue
            ov = det_overlapped[di]
            has_sh = (d[11] is not None and shard_torso_lab is not None and (d[11][0], d[11][1]) in shard_torso_lab)
            is_p = (d[11] is not None and d[11][2] == 1)
            w_v = _lab_vote_weight(d[0], d[2], d[8], d[9], d[10], is_p, fw, has_shard=has_sh)
            x_ctr = d[0] + 0.5 * d[2]
            in_edge = (x_ctr < 0.08 * fw) or (x_ctr > 0.92 * fw)
            init_clean = (not ov) and (not in_edge) and (abs(d[9]) > 0.08)
            active[tid] = {
                "id": tid, "last_f": fi, "box": d[:4], "foot": (d[4], d[5]), "court": (d[6], d[7]),
                "vc": (0.0, 0.0), "vb": (0.0, 0.0),
                "ts_num": (w_v * d[9]) if init_clean else 0.0,
                "ts_den": w_v if init_clean else 0.0,
                "ema_ts": float(d[9]) if init_clean else 0.0,
                "n_clean_votes": 1 if init_clean else 0,
                "obs": [(fi, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8])],
                "obs_ts": [(fi, d[9])],
                "all_ts": [d[9]],
                "votes_w": [(fi, d[9], w_v)] if (not ov and abs(d[9]) > 0.08) else [],
                "clean_ts": [(fi, d[9], w_v)] if init_clean else [],
                "clean_ts_shard": [(fi, d[9], w_v)] if (init_clean and has_sh) else [],
                "labs": [d[10]] if (not ov and d[10] is not None) else [],
                "lab_entries": [(fi, d[10], w_v, is_p)] if (not ov and d[10] is not None) else [],
                "crop_refs": [d[11]] if (not ov and d[11] is not None) else [],
                "crop_ref_entries": [(fi, d[11])] if (not ov and d[11] is not None) else [],
            }
            tid += 1

    finished.extend(active.values())

    # Safety net: split any residual cross-team ByteTrack swap at its Lab changepoint
    is_dvd_game = (
        team_centroids is not None
        and abs(float(team_centroids[0][0]) - float(team_centroids[1][0])) < 45.0
        and max(float(team_centroids[0][0]), float(team_centroids[1][0])) < 95.0
    )
    split_finished: list[dict[str, Any]] = []
    for tr in finished:
        if len(tr.get("clean_ts_shard", [])) >= 12:
            tr["clean_ts"] = tr["clean_ts_shard"]
        elif is_dvd_game and shard_torso_lab:
            # On dark-vs-dark games, avoid splitting on noisy non-shard bbox Lab margins
            split_finished.append(tr)
            continue
        parts = _split_cross_team_track(tr, fps)
        if len(parts) > 1:
            for pi, p in enumerate(parts):
                if pi > 0:
                    p["id"] = tid
                    tid += 1
                split_finished.append(p)
        else:
            split_finished.append(tr)

    # First pass: crowd rejection + shadow-resilient track-lifetime weighted median Lab team vote
    clean_tracks: list[dict[str, Any]] = []
    dropped_crowd_tr = 0
    for tr in split_finished:
        obs = tr["obs"]
        if len(obs) < min_obs:
            continue
        cxs = np.array([o[7] for o in obs], dtype=np.float32)
        cys = np.array([o[8] for o in obs], dtype=np.float32)
        cfs = np.array([o[9] for o in obs], dtype=np.float32)
        disp = math.hypot(float(cxs.max() - cxs.min()), float(cys.max() - cys.min()))
        near_frac = float(np.mean(cys >= 14.55))
        far_frac = float(np.mean(cys <= 0.35))
        perim_frac = float(np.mean((cys >= 14.55) | (cys <= 0.35) | (cxs <= 0.30) | (cxs >= 28.35)))
        med_cf = float(np.median(cfs))
        mean_abs_ts = float(np.mean(np.abs(tr["all_ts"]))) if tr["all_ts"] else 0.0

        if perim_frac >= 0.85 and disp < 2.2:
            dropped_crowd_tr += 1
            continue
        if (near_frac >= 0.80 or far_frac >= 0.80) and (med_cf < 0.62 or mean_abs_ts < 0.25):
            dropped_crowd_tr += 1
            continue
        if mean_abs_ts < 0.10 and med_cf < 0.48:
            dropped_crowd_tr += 1
            continue

        pose_entries: list[tuple[np.ndarray, float]] = []
        any_entries: list[tuple[np.ndarray, float]] = []
        if shard_torso_lab and tr["crop_ref_entries"]:
            obs_by_f = {o[0]: o for o in obs}
            for fi_r, r in tr["crop_ref_entries"]:
                lv = shard_torso_lab.get((r[0], r[1]))
                if lv is None:
                    continue
                o = obs_by_f.get(fi_r)
                bx_r, bw_r, cf_r = (o[1], o[3], o[9]) if o is not None else (fw * 0.5, 50.0, 0.70)
                ts_r = team_margin_score(lv, team_centroids[0], team_centroids[1]) if team_centroids is not None else 0.0
                w_r = _lab_vote_weight(bx_r, bw_r, cf_r, ts_r, lv, r[2] == 1, fw, has_shard=True)
                any_entries.append((lv, w_r))
                if r[2] == 1:
                    pose_entries.append((lv, w_r))
        chosen_entries = (
            pose_entries
            if len(pose_entries) >= 3
            else (any_entries if any_entries else [(lab_v, w_v) for _, lab_v, w_v, _ in tr["lab_entries"]])
        )

        m_lab = None
        w_lab_eff = _effective_lab_cluster_weights(team_centroids[0], team_centroids[1]) if team_centroids is not None else LAB_CLUSTER_WEIGHTS
        if chosen_entries and team_centroids is not None:
            m_lab = _weighted_median_lab(chosen_entries)
            d1 = float(np.linalg.norm((m_lab - team_centroids[0]) * w_lab_eff))
            d2 = float(np.linalg.norm((m_lab - team_centroids[1]) * w_lab_eff))
            team = 1 if d1 <= d2 else 2
        elif tr["votes_w"]:
            team = 1 if sum(ts_v * w_v for _, ts_v, w_v in tr["votes_w"]) >= 0.0 else 2
        else:
            continue

        tr["team"] = team
        tr["m_lab"] = m_lab
        clean_tracks.append(tr)

    # Two-tier intra-shot same-team occlusion-gated global best-first 1-to-1 reconnect:
    #   Tier 1 (<= 0.75s): general occlusion reconnect with speed, height, Lab & velocity-reversal guards
    #   Tier 2 (0.75s..1.35s): strictly interior paint/screen occlusions with +/-4f endpoint occluder
    #   Both tiers enforce the stride-aware crowd-filtered open-air corridor guard on dt>0.50s & dist>=1.80m.
    clean_tracks.sort(key=lambda x: x["obs"][0][0])
    tier1_reconn_f = max(8, int(round(0.75 * fps)))
    tier2_reconn_f = bridge_gap
    shot_f0 = shot_frames[0] if shot_frames else 0
    shot_f1 = shot_frames[-1] if shot_frames else 0

    def _is_interior_obs(o: Sequence[Any]) -> bool:
        # obs = (fi, bx, by, bw, bh, fx, fy, cx, cy, conf)
        return (0.60 <= o[7] <= 28.05 and 0.60 <= o[8] <= 14.60)

    fps_eff = max(float(fps), 1.0)
    obs_by_f_list = [{int(o[0]): o for o in tr["obs"]} for tr in clean_tracks]
    cand_edges: list[tuple[float, int, int]] = []
    n_clean = len(clean_tracks)
    clean_starts = [int(tr["obs"][0][0]) for tr in clean_tracks]
    w_lab_r = _effective_lab_cluster_weights(team_centroids[0], team_centroids[1]) if team_centroids is not None else LAB_CLUSTER_WEIGHTS
    for i in range(n_clean):
        cand = clean_tracks[i]
        o_e = cand["obs"][-1]
        f_end = int(o_e[0])
        e_int = _is_interior_obs(o_e)
        bh_e = max(1.0, float(o_e[4]))
        j_lo = bisect_right(clean_starts, f_end)
        j_hi = bisect_right(clean_starts, f_end + tier2_reconn_f)
        for j in range(j_lo, j_hi):
            if i == j:
                continue
            tr = clean_tracks[j]
            if cand["team"] != tr["team"]:
                continue
            o_s = tr["obs"][0]
            f_start = int(o_s[0])
            gap = f_start - f_end
            if gap <= 0 or gap > tier2_reconn_f:
                continue
            dt = gap / fps_eff
            dist = math.hypot(o_s[7] - o_e[7], o_s[8] - o_e[8])
            if dist > _bridge_distance_cap_m(dt):
                continue
            h_ratio = float(o_s[4]) / bh_e
            lab_dist = None
            if cand["m_lab"] is not None and tr["m_lab"] is not None:
                lab_dist = float(np.linalg.norm((cand["m_lab"] - tr["m_lab"]) * w_lab_r))

            vx0_f, vy0_f, vx1_f, vy1_f, v0_raw = _compute_bridge_tangents_f(
                cand["obs"], len(cand["obs"]) - 1, tr["obs"], 0, est_thr, fps_eff
            )
            if gap <= tier1_reconn_f:
                if dt > 0.35 and (dist / dt) > 7.8:
                    continue
                if lab_dist is not None and lab_dist > 28.0:
                    continue
                if not (0.70 <= h_ratio <= 1.42):
                    continue
                if dt > 0.35 and dist > 2.0 and v0_raw is not None:
                    spd0 = math.hypot(v0_raw[0], v0_raw[1])
                    vb_x = float(o_s[7] - o_e[7]) / dt
                    vb_y = float(o_s[8] - o_e[8]) / dt
                    spd_b = math.hypot(vb_x, vb_y)
                    if spd0 >= 2.2 and spd_b > 1e-6:
                        cos_th = (v0_raw[0] * vb_x + v0_raw[1] * vb_y) / (spd0 * spd_b)
                        if cos_th < -0.35:
                            continue
            else:
                if not (e_int and _is_interior_obs(o_s)):
                    continue
                if lab_dist is not None and lab_dist > 22.0:
                    continue
                if not (0.75 <= h_ratio <= 1.33):
                    continue
                has_occ_e = _has_endpoint_occluder(
                    o_e, obs_by_f_list[i], filtered_dets_by_frame, half_win=4, dist_m=1.65, min_iou=0.12
                )
                has_occ_s = _has_endpoint_occluder(
                    o_s, obs_by_f_list[j], filtered_dets_by_frame, half_win=4, dist_m=1.65, min_iou=0.12
                )
                if not (has_occ_e or has_occ_s):
                    continue

            if _is_open_air_bridge(
                o_e, o_s, vx0_f, vy0_f, vx1_f, vy1_f, filtered_dets_by_frame, fps_eff, fw=fw
            ):
                continue

            sc = dist + 0.55 * dt
            cand_edges.append((sc, i, j))

    cand_edges.sort(key=lambda e: (e[0], e[1], e[2]))
    used_tail: set[int] = set()
    used_head: set[int] = set()
    next_of: dict[int, int] = {}
    for _, i, j in cand_edges:
        if i in used_tail or j in used_head:
            continue
        used_tail.add(i)
        used_head.add(j)
        next_of[i] = j

    merged_tracks: list[dict[str, Any]] = []
    for i in range(n_clean):
        if i in used_head:
            continue
        base = clean_tracks[i]
        cur = i
        while cur in next_of:
            nxt = next_of[cur]
            tr_n = clean_tracks[nxt]
            base["obs"].extend(tr_n["obs"])
            base["crop_refs"].extend(tr_n["crop_refs"])
            base["crop_ref_entries"].extend(tr_n["crop_ref_entries"])
            base["labs"].extend(tr_n["labs"])
            cur = nxt
        merged_tracks.append(base)

    merged_tracks = _absorb_clone_tracks(merged_tracks, fps_eff)

    # Expand with damped monotone Hermite & MANDATORY Split-On-Reject so ZERO internal df>1 holes remain
    split_candidates: list[dict[str, Any]] = []
    for tr in merged_tracks:
        obs = sorted(tr["obs"], key=lambda o: o[0])
        team = tr["team"]
        ref_entries = tr.get("crop_ref_entries", [])
        segs = _bridge_hermite(
            obs, bridge_gap, est_thr, fps=fps_eff, filtered_dets_by_frame=filtered_dets_by_frame, fw=fw
        )
        if len(segs) == 1:
            sub_obs, dense = segs[0]
            split_candidates.append({
                "id": tr["id"],
                "team": team,
                "obs": sub_obs,
                "dense": dense,
                "crop_refs": list(tr["crop_refs"]),
                "was_split": False,
            })
        else:
            first_kept = True
            for sub_obs, dense in segs:
                if len(sub_obs) < min_obs:
                    continue
                if first_kept:
                    seg_tid = tr["id"]
                    first_kept = False
                else:
                    seg_tid = tid
                    tid += 1
                f_lo, f_hi = int(sub_obs[0][0]), int(sub_obs[-1][0])
                sub_crop_refs = [ref_v for fi_v, ref_v in ref_entries if f_lo <= int(fi_v) <= f_hi]
                split_candidates.append({
                    "id": seg_tid,
                    "team": team,
                    "obs": sub_obs,
                    "dense": dense,
                    "crop_refs": sub_crop_refs,
                    "was_split": True,
                })

    # Drop fleeting mid-shot ghost/bench fragments (<0.75s not touching shot edges) that only add flicker churn
    edge_margin_f = int(round(0.55 * fps))
    min_mid_span_f = int(round(0.75 * fps))
    min_int_span_f = int(round(0.50 * fps))
    filtered_merged: list[dict[str, Any]] = []
    for tr in split_candidates:
        obs = tr["obs"]
        span_f = int(obs[-1][0] - obs[0][0]) + 1
        near_edge = (obs[0][0] - shot_f0 <= edge_margin_f) or (shot_f1 - obs[-1][0] <= edge_margin_f)
        if span_f < min_mid_span_f and not near_edge:
            cxs_m = np.array([o[7] for o in obs], dtype=np.float32)
            cys_m = np.array([o[8] for o in obs], dtype=np.float32)
            cfs_m = np.array([o[9] for o in obs], dtype=np.float32)
            perim_m = float(np.mean((cys_m >= 14.20) | (cys_m <= 0.55) | (cxs_m <= 0.45) | (cxs_m >= 28.20)))
            med_cf_m = float(np.median(cfs_m))
            if span_f < min_int_span_f or perim_m >= 0.25 or med_cf_m < 0.70:
                dropped_crowd_tr += 1
                continue
        filtered_merged.append(tr)

    frame_tracks: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
    track_meta: dict[int, dict[str, Any]] = {}
    speed_samples: list[float] = []
    for tr in filtered_merged:
        obs = tr["obs"]
        team = tr["team"]
        smoothed = smooth_track_series(tr["dense"], fps)

        step = max(1, int(round(fps / 15.0)))
        for k in range(step, len(smoothed), step):
            df = smoothed[k][0] - smoothed[k - step][0]
            if df == step:
                spd = math.hypot(smoothed[k][7] - smoothed[k - step][7], smoothed[k][8] - smoothed[k - step][8]) / (df / fps)
                speed_samples.append(spd)

        tlen = len(obs)
        track_meta[tr["id"]] = {
            "id": tr["id"], "team": team,
            "first": smoothed[0][0], "last": smoothed[-1][0],
            "obs_first": smoothed[0], "obs_last": smoothed[-1],
            "crop_refs": tr["crop_refs"],
            "n_obs": tlen,
        }
        for s_rec in smoothed:
            fm, bx, by, bw, bh, fx, fy, cx, cy, cf, est_fl, bridge_dur_s = s_rec
            frame_tracks[fm].append((tr["id"], bx, by, bw, bh, fx, fy, cx, cy, cf, team, tlen, est_fl, bridge_dur_s))

    suppress_cross_team_duplicate_tracks(frame_tracks, track_meta, fps)
    return frame_tracks, track_meta, tid, dropped_crowd_tr, speed_samples
