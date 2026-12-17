"""Post-Stage-1 gap-only Stage 3 possession gap filler and live-play kinematic gates."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .types import (
    DEFAULT_BALL_Z_M,
    MAX_STATIONARY_CARRIED_GAP_S,
    BallCamera,
)


def _is_player_anchored(
    fi: int,
    xy: np.ndarray,
    carrier: int | None,
    all_frame_tracks: Mapping[int, Sequence[Any]],
    dist_thr: float = 1.20,
) -> bool:
    """True when the ball is carried or within `dist_thr` meters of an on-court player."""
    if carrier is not None:
        return True
    plist = all_frame_tracks.get(fi, ())
    if not plist:
        return False
    bx, by = float(xy[0]), float(xy[1])
    thr2 = dist_thr * dist_thr
    for q in plist:
        dx = bx - float(q[7])
        dy = by - float(q[8])
        if dx * dx + dy * dy <= thr2:
            return True
    return False


def _gap_mean_player_speed_mps(
    fa: int,
    fb: int,
    all_frame_tracks: Mapping[int, Sequence[Any]],
    fps: float,
) -> float:
    """Compute mean on-court player speed (m/s) across [fa, fb] for live-play gating.

    Inputs:
      fa, fb: inclusive bracket frame indices
      all_frame_tracks: {frame_idx: list[on-court player tuples]} with court meters at q[7], q[8]
      fps: video frame rate (Hz)
    Returns:
      Mean speed in meters/second across tracked player steps (0.0 if insufficient samples).
    """
    fps_safe = max(fps, 1.0)
    max_dt_f = max(1, int(round(0.25 * fps_safe)))
    track_frames = [f for f in range(fa, fb + 1) if all_frame_tracks.get(f)]
    if len(track_frames) < 2:
        return 0.0
    speeds: list[float] = []
    prev_f = track_frames[0]
    prev_pos = {int(q[0]): (float(q[7]), float(q[8])) for q in all_frame_tracks[prev_f]}
    for f in track_frames[1:]:
        df = f - prev_f
        cur_pos = {int(q[0]): (float(q[7]), float(q[8])) for q in all_frame_tracks[f]}
        if 0 < df <= max_dt_f:
            dt = df / fps_safe
            for tid, (x1, y1) in cur_pos.items():
                p0 = prev_pos.get(tid)
                if p0 is None:
                    continue
                sp = math.hypot(x1 - p0[0], y1 - p0[1]) / dt
                # Clamp out rare track-ID jump spikes so they cannot spoof live play
                if sp <= 12.0:
                    speeds.append(sp)
        prev_f = f
        prev_pos = cur_pos
    if len(speeds) < 4:
        return 0.0
    return float(sum(speeds) / len(speeds))


def _resolve_endpoint_team(
    fi: int,
    xy: np.ndarray,
    carrier_tid: int | None,
    all_frame_tracks: Mapping[int, Sequence[Any]],
    max_dist_m: float = 1.35,
) -> tuple[int | None, int | None]:
    """Identify the team ID (1 or 2) owning the ball at a solved bracket endpoint.

    Inputs:
      fi: frame index
      xy: court position (X, Y) in meters
      carrier_tid: optional confirmed carrier track ID
      all_frame_tracks: {frame_idx: list[on-court player tuples]} with team ID at q[10]
      max_dist_m: max court distance (meters) when resolving via nearest player
    Returns:
      (tid, team_id) where team_id in {1, 2}, or (None, None) if unknown/ambiguous.
    """
    plist = all_frame_tracks.get(fi, ())
    if not plist:
        return None, None
    if carrier_tid is not None:
        for q in plist:
            if int(q[0]) == int(carrier_tid):
                tm = int(q[10]) if len(q) > 10 else 0
                if tm in (1, 2):
                    return int(carrier_tid), tm
                return None, None
    bx, by = float(xy[0]), float(xy[1])
    cands: list[tuple[float, int, int]] = []
    for q in plist:
        tm = int(q[10]) if len(q) > 10 else 0
        d = math.hypot(bx - float(q[7]), by - float(q[8]))
        cands.append((d, int(q[0]), tm))
    cands.sort(key=lambda item: item[0])
    d0, tid0, tm0 = cands[0]
    if d0 > max_dist_m or tm0 not in (1, 2):
        return None, None
    # Reject ambiguous team ownership when an opposing player is almost equally close
    for d_k, _, tm_k in cands[1:]:
        if tm_k in (1, 2) and tm_k != tm0 and (d_k - d0) < 0.30:
            return None, None
    return tid0, tm0


def _fill_post_stage1_possession_gaps(
    shot_points: dict[int, tuple[np.ndarray, bool, float, float, float]],
    ballistic_frames: set[int],
    carrier_by_frame: dict[int, int | None],
    z_by_frame: Mapping[int, float],
    all_frame_tracks: Mapping[int, Sequence[Any]],
    carrier_probs_by_frame: Mapping[int, Mapping[int, float]],
    get_cam: Callable[[int], BallCamera | None],
    fw: int,
    fh: int,
    fps: float,
    size: np.ndarray,
    prob_thr: float = 0.50,
    min_gap_s: float = 0.25,
    max_gap_s: float = MAX_STATIONARY_CARRIED_GAP_S,
    min_live_speed_mps: float = 1.50,
    max_step_speed_mps: float = 14.0,
) -> int:
    """Strictly post-Stage-1 gap-only Stage 3 possession gap filler (est=1 only).

    Guarantees:
      - Never enters `select_ball_viterbi` and never modifies/overrides any existing frame in
        `shot_points` (all `est=0` visual frames and solved ballistic arcs remain immutable).
      - Only fills missing mid-shot interior frames strictly bracketed by BOTH a valid non-ballistic
        entry (`fa`) and exit (`fb`) with `min_gap_s <= (fb - fa)/fps <= max_gap_s` (`0.25..3.60 s`).
      - Enforces live-play kinematic gate: `mean_player_speed >= 1.50 m/s` across `[fa, fb]`, with a
        strict same-carrier slow-set exemption (`>= 1.15 m/s`) ONLY when `epA_tid == epB_tid == single_tid`
        across the entire gap and `min(P) >= 0.70`.
      - Enforces same-team consistency: `entry_team == exit_team == argmax_team` on every filled frame.
      - Requires temporally smoothed `P(carrier) >= prob_thr` (default `0.50`) on every interior frame,
        endpoint ball-to-carrier offset `<= 1.35 m` (aligned with `_resolve_endpoint_team`), and smooth
        court-space velocity continuity (`<= 14.0 m/s` on all steps & endpoint seams).

    Inputs:
      shot_points: {fi: (xy_m, est_bool, ix_px, iy_px, conf)} mutated ONLY by inserting new missing keys
      ballistic_frames: set of frame indices belonging to solved 3D ballistic arcs
      carrier_by_frame: {fi: tid | None} updated with inferred carrier tids for newly filled frames
      z_by_frame: {fi: z_m} endpoint height reference in meters
      all_frame_tracks: {fi: list[on-court player tuples]} (court meters q[7..8], team q[10])
      carrier_probs_by_frame: {fi: {tid: calibrated_prob}} from Stage 3 ball-handler model
      get_cam: callable(fi) -> BallCamera | None for pan-compensated pixel projection
      fw, fh: video resolution (pixels); fps: frame rate (Hz); size: [court_l, court_w] (meters)
      prob_thr: smoothed carrier probability threshold (default 0.50)
      min_gap_s, max_gap_s: inclusive bracketed gap duration limits (seconds)
      min_live_speed_mps: minimum mean player speed across gap (m/s, default 1.50)
      max_step_speed_mps: maximum 1-frame ball speed across filled gap & seams (m/s, default 14.0)
    Returns:
      Number of interior frames filled (`est=True`).
    """
    if not shot_points or not carrier_probs_by_frame:
        return 0

    fps_safe = max(fps, 1.0)
    smooth_win_f = max(2, int(round(0.15 * fps_safe)))
    max_uncov_f = max(2, int(round(0.15 * fps_safe)))
    ordered = sorted(shot_points.keys())
    filled_count = 0

    def _endpoint_residuals(
        fa: int,
        pa: np.ndarray,
        px_a: np.ndarray,
        za: float,
        fb: int,
        pb: np.ndarray,
        px_b: np.ndarray,
        zb: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        ca, cb = get_cam(fa), get_cam(fb)
        if ca is None or cb is None:
            return None, None
        ra = px_a - ca.project_3d(float(pa[0]), float(pa[1]), za)
        rb = px_b - cb.project_3d(float(pb[0]), float(pb[1]), zb)
        if float(np.linalg.norm(ra)) <= 45.0 and float(np.linalg.norm(rb)) <= 45.0:
            return ra, rb
        return None, None

    def _project_pixel(
        fj: int,
        p_m: np.ndarray,
        a: float,
        za: float,
        zb: float,
        px_a: np.ndarray,
        px_b: np.ndarray,
        res_a: np.ndarray | None,
        res_b: np.ndarray | None,
    ) -> tuple[float, float]:
        if res_a is not None and res_b is not None:
            cam_j = get_cam(fj)
            if cam_j is not None:
                z_j = (1.0 - a) * za + a * zb
                uv = cam_j.project_3d(float(p_m[0]), float(p_m[1]), z_j) + (1.0 - a) * res_a + a * res_b
                if -60.0 <= uv[0] <= fw + 60.0 and -60.0 <= uv[1] <= fh + 60.0:
                    return float(uv[0]), float(uv[1])
        return (
            float(px_a[0] + a * (px_b[0] - px_a[0])),
            float(px_a[1] + a * (px_b[1] - px_a[1])),
        )

    for idx in range(len(ordered) - 1):
        fa, fb = ordered[idx], ordered[idx + 1]
        if fb - fa <= 1:
            continue
        dt_s = (fb - fa) / fps_safe
        if dt_s < min_gap_s or dt_s > max_gap_s:
            continue
        # Never bridge gaps attached to solved ballistic shot/lob arcs
        if fa in ballistic_frames or fb in ballistic_frames:
            continue

        pa, _, ixa, iya, cfa = shot_points[fa]
        pb, _, ixb, iyb, cfb = shot_points[fb]

        # 1. Same-team consistency on both visual brackets (blocks turnovers, rebounds & unanchored shots)
        ep_a_tid, entry_team = _resolve_endpoint_team(fa, pa, carrier_by_frame.get(fa), all_frame_tracks)
        ep_b_tid, exit_team = _resolve_endpoint_team(fb, pb, carrier_by_frame.get(fb), all_frame_tracks)
        if entry_team is None or exit_team is None or entry_team != exit_team:
            continue

        # 2. Live-play kinematic gate (blocks dead-ball huddles / free-throw stoppages such as S00)
        # Allow slow half-court sets (1.15..1.50 m/s) ONLY for locked same-carrier endpoints verified below.
        gap_mean_spd = _gap_mean_player_speed_mps(fa, fb, all_frame_tracks, fps_safe)
        slow_same_carrier_mode = False
        if gap_mean_spd < min_live_speed_mps:
            if gap_mean_spd >= 1.15 and ep_a_tid is not None and ep_a_tid == ep_b_tid:
                slow_same_carrier_mode = True
            else:
                continue

        # 3. Verify probability predictions cover the gap densely enough (handles 60Hz and stride-2 30Hz)
        prob_frames = [f for f in range(fa, fb + 1) if f in carrier_probs_by_frame]
        if not prob_frames:
            continue
        if (prob_frames[0] - fa) > max_uncov_f or (fb - prob_frames[-1]) > max_uncov_f:
            continue
        if any((f2 - f1) > max_uncov_f for f1, f2 in zip(prob_frames, prob_frames[1:])):
            continue

        # 4. Decode per-frame temporally smoothed argmax carrier strictly inside (fa, fb)
        chosen_tids: list[int] = []
        chosen_probs: list[float] = []
        raw_positions: list[np.ndarray] = []
        gap_valid = True

        for fj in range(fa + 1, fb):
            plist_j = all_frame_tracks.get(fj, ())
            if not plist_j:
                gap_valid = False
                break
            players_j = {
                int(q[0]): (
                    np.array([float(q[7]), float(q[8])], dtype=np.float64),
                    int(q[10]) if len(q) > 10 else 0,
                )
                for q in plist_j
            }
            lo_w = max(fa, fj - smooth_win_f)
            hi_w = min(fb, fj + smooth_win_f)
            best_tid: int | None = None
            best_p = -1.0
            # Smooth P(tid) over frames in [lo_w, hi_w] where tid is present in carrier_probs_by_frame,
            # preserving sharp probability across track-ID switches while damping single-frame flicker.
            for tid_j in players_j:
                p_sum = 0.0
                p_cnt = 0
                for fk in range(lo_w, hi_w + 1):
                    pfk = carrier_probs_by_frame.get(fk)
                    if pfk is not None and tid_j in pfk:
                        p_sum += float(pfk[tid_j])
                        p_cnt += 1
                if p_cnt > 0:
                    p_avg = p_sum / float(p_cnt)
                    if p_avg > best_p:
                        best_p = p_avg
                        best_tid = tid_j
            if best_tid is None or best_p < prob_thr:
                gap_valid = False
                break
            pos_j, tm_j = players_j[best_tid]
            if tm_j != entry_team:
                gap_valid = False
                break
            chosen_tids.append(best_tid)
            chosen_probs.append(best_p)
            raw_positions.append(pos_j)

        if not gap_valid or not raw_positions:
            continue
        if slow_same_carrier_mode:
            if len(set(chosen_tids)) != 1 or chosen_tids[0] != ep_a_tid or min(chosen_probs) < 0.70:
                continue

        # 5. Anchor smooth ball-to-player endpoint offsets and enforce <= 14.0 m/s continuity everywhere
        first_tid = chosen_tids[0]
        last_tid = chosen_tids[-1]
        pa_player = next(
            (np.array([float(q[7]), float(q[8])], dtype=np.float64)
             for q in all_frame_tracks.get(fa, ()) if int(q[0]) == first_tid),
            raw_positions[0],
        )
        pb_player = next(
            (np.array([float(q[7]), float(q[8])], dtype=np.float64)
             for q in all_frame_tracks.get(fb, ()) if int(q[0]) == last_tid),
            raw_positions[-1],
        )
        off_a = pa - pa_player
        off_b = pb - pb_player
        if float(np.linalg.norm(off_a)) > 1.35 or float(np.linalg.norm(off_b)) > 1.35:
            continue

        span = float(fb - fa)
        blended_pts: list[np.ndarray] = []
        for step_k, raw_p in enumerate(raw_positions, 1):
            a = step_k / span
            p_b = raw_p + (1.0 - a) * off_a + a * off_b
            if not (np.all(p_b >= -0.20) and np.all(p_b <= size + 0.20)):
                gap_valid = False
                break
            blended_pts.append(np.clip(p_b, 0.0, size))
        if not gap_valid:
            continue

        # Check every 1-frame step speed (both raw carrier continuity and blended chain including seams)
        for u_r, v_r in zip(raw_positions, raw_positions[1:]):
            if float(np.linalg.norm(v_r - u_r)) * fps_safe > max_step_speed_mps:
                gap_valid = False
                break
        if not gap_valid:
            continue
        full_chain = [pa, *blended_pts, pb]
        for u_c, v_c in zip(full_chain, full_chain[1:]):
            if float(np.linalg.norm(v_c - u_c)) * fps_safe > max_step_speed_mps:
                gap_valid = False
                break
        if not gap_valid:
            continue

        # 6. Commit strictly missing interior frames as est=True (1)
        za = z_by_frame.get(fa, DEFAULT_BALL_Z_M)
        zb = z_by_frame.get(fb, DEFAULT_BALL_Z_M)
        px_a = np.array([ixa, iya], dtype=np.float64)
        px_b = np.array([ixb, iyb], dtype=np.float64)
        ra, rb = _endpoint_residuals(fa, pa, px_a, za, fb, pb, px_b, zb)
        for step_k, (p_c, tid_k, prob_k) in enumerate(zip(blended_pts, chosen_tids, chosen_probs), 1):
            fj = fa + step_k
            if fj in shot_points:
                continue
            a = step_k / span
            ix, iy = _project_pixel(fj, p_c, a, za, zb, px_a, px_b, ra, rb)
            cf_out = float(np.clip(min(cfa, cfb, prob_k), 0.0, 1.0))
            shot_points[fj] = (p_c, True, ix, iy, cf_out)
            carrier_by_frame[fj] = tid_k
            filled_count += 1

    return filled_count
