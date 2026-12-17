"""Top-level 3D basketball clip solver orchestrating Viterbi selection, ballistics, and gap filling."""

from __future__ import annotations

from bisect import bisect_left
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .ballistics import (
    _resolve_carried_pair_tid,
    carried_ball_gap,
    fit_ballistic_leg,
    is_ballistic_air_run,
    smooth_non_ballistic_series,
    split_air_run,
)
from .filters import _ray_intersects_prism
from .possession_gaps import (
    _fill_post_stage1_possession_gaps,
    _is_player_anchored,
)
from .types import (
    DEFAULT_BALL_Z_M,
    MAX_BALL_GAP_S,
    MAX_HANDOFF_GAP_S,
    MAX_STATIONARY_CARRIED_GAP_S,
    RIM_Z_M,
    BallCamera,
    BallObs,
)
from .viterbi import choose_ball_in_shot


def solve_clip_balls(
    shots: Sequence[tuple[int, int] | list[int]],
    ball_raw: Mapping[int, Sequence[tuple[Any, ...]]],
    fwd_h_map: Mapping[int, np.ndarray],
    all_frame_tracks: Mapping[int, Sequence[Any]],
    fw: int,
    fh: int,
    fps: float,
    court_l: float = 28.65,
    court_w: float = 15.24,
    rim_to_baseline: float = 1.60,
    carrier_probs_by_frame: dict[int, dict[int, float]] | None = None,
    carrier_prob_thr: float = 0.50,
) -> tuple[list[tuple[int, float, float, float, float, float, int]], dict[str, int]]:
    """Solve 3D parallax-free basketball trajectories across all broadcast shots.

    Inputs:
      shots: list of [start_frame, end_frame] inclusive shot intervals
      ball_raw: {frame_idx: list[(bx, by, bw, bh, cf[, warmth])]} in image pixels
      fwd_h_map: {frame_idx: 3x3 court-to-image floor homography}
      all_frame_tracks: {frame_idx: list[on-court player tuples]}
      fw, fh: video frame dimensions (pixels)
      fps: frame rate (Hz)
      court_l, court_w, rim_to_baseline: NBA court geometry (meters)
      carrier_probs_by_frame: optional Stage 3 {frame_idx: {track_id: prob}} used strictly
        post-Stage-1 on remaining bracketed live-play missing gaps (default None)
      carrier_prob_thr: smoothed carrier probability threshold for Stage 3 gap fill (default 0.50)
    Returns:
      balls_out: sorted list of (fi, cx, cy, ix, iy, conf, est_flag) for BVENT001
                 where (cx, cy) are court meters and (ix, iy) are image pixels
      stats: dict with diagnostic counts (carried, ballistic, air_interp, bridged, stage3_bridged)
    """
    size = np.array([court_l, court_w], dtype=np.float64)
    center = np.array([fw * 0.5, fh * 0.5], dtype=np.float64)
    rims_3d = [
        np.array([rim_to_baseline, court_w * 0.5, RIM_Z_M], dtype=np.float64),
        np.array([court_l - rim_to_baseline, court_w * 0.5, RIM_Z_M], dtype=np.float64),
    ]
    trusted_set = set(fwd_h_map.keys())
    air_gap_f = max(6, int(round(0.24 * fps)))

    balls_out: list[tuple[int, float, float, float, float, float, int]] = []
    stats: dict[str, int] = {
        "carried": 0,
        "ballistic": 0,
        "air_interp": 0,
        "bridged": 0,
        "stage3_bridged": 0,
    }

    for s0, e0 in shots:
        shot_hs = [fwd_h_map[fi] for fi in range(s0, e0 + 1) if fi in fwd_h_map]
        if len(shot_hs) < 4:
            continue
        focal = BallCamera.focal_per_shot(shot_hs, center, fw)

        # Build calibrated cameras once for every frame with raw candidates in this shot
        shot_cameras: dict[int, BallCamera] = {}
        for fi in range(s0, e0 + 1):
            if fi in fwd_h_map and fi in ball_raw:
                shot_cameras[fi] = BallCamera(fwd_h_map[fi], focal, center)

        def get_cam(fi_q: int) -> BallCamera | None:
            cam_q = shot_cameras.get(fi_q)
            if cam_q is None:
                H_q = fwd_h_map.get(fi_q)
                if H_q is not None:
                    cam_q = BallCamera(H_q, focal, center)
                    shot_cameras[fi_q] = cam_q
            return cam_q

        chosen = choose_ball_in_shot(
            ball_raw,
            s0,
            e0,
            fps,
            trusted_set,
            fwd_h_map=fwd_h_map,
            all_frame_tracks=all_frame_tracks,
            fw=fw,
            fh=fh,
            court_l=court_l,
            court_w=court_w,
            rim_to_baseline=rim_to_baseline,
            cameras=shot_cameras,
        )
        if not chosen:
            continue

        cameras: dict[int, BallCamera] = {}
        for fi, _ in chosen:
            cam_c = get_cam(fi)
            if cam_c is not None:
                cameras[fi] = cam_c

        # 1. Classify every observation as carried (player-anchored Z) or airborne
        #    Pass recent carried (xy, tid) to prevent 2D player-crossing depth-swaps!
        classified: list[tuple[int, BallObs, np.ndarray | None, float | None, int | None]] = []
        z_by_frame: dict[int, float] = {}
        last_car_fi = -9999
        last_car_xy: np.ndarray | None = None
        last_car_tid: int | None = None
        for fi, ball in chosen:
            cam_fi = cameras.get(fi)
            if cam_fi is None:
                continue
            players = all_frame_tracks.get(fi, ())
            dt_prev = (fi - last_car_fi) / max(fps, 1.0)
            use_prev = dt_prev <= 0.35
            xy, z, carrier = cam_fi.match_carrier(
                ball,
                players,
                prev_xy=last_car_xy if use_prev else None,
                prev_tid=last_car_tid if use_prev else None,
            )
            if xy is not None and not (np.all(xy >= -0.45) and np.all(xy <= size + 0.45)):
                xy, z, carrier = None, None, None
            # Two-tier depth-swap carrier guard: demote rising shots crossing a far-side bystander
            # back to airborne so they don't poison prev_carry for 6-DOF parabola fitting.
            if (
                xy is not None
                and last_car_xy is not None
                and dt_prev <= 0.35
                and (carrier is None or carrier != last_car_tid)
            ):
                xy_c = np.clip(xy, 0.0, size)
                d_jump = float(np.linalg.norm(xy_c - last_car_xy))
                lim_j = (1.80 + 18.0 * dt_prev) if dt_prev <= 0.18 else (2.20 + 24.0 * dt_prev)
                if d_jump > lim_j:
                    xy, z, carrier = None, None, None
            classified.append((fi, ball, xy, z, carrier))
            if xy is not None:
                last_car_fi = fi
                last_car_xy = np.clip(xy, 0.0, size)
                last_car_tid = carrier
                if z is not None:
                    z_by_frame[fi] = float(z)

        carried_list: list[tuple[int, np.ndarray, float | None, int | None]] = [
            (fi, np.clip(xy, 0.0, size), z, carrier)
            for fi, _, xy, z, carrier in classified
            if xy is not None
        ]
        stats["carried"] += len(carried_list)

        # 2. Partition into contiguous CARRY and AIR runs
        runs: list[tuple[bool, list[tuple[int, BallObs, np.ndarray | None, float | None, int | None]]]] = []
        for item in classified:
            is_air = item[2] is None
            if not runs or (item[0] - runs[-1][1][-1][0]) > air_gap_f or is_air != runs[-1][0]:
                runs.append((is_air, [item]))
            else:
                runs[-1][1].append(item)

        # 3. Solve ballistic AIR runs with 6-DOF gravity parabola; interpolate low AIR runs with height Z
        ballistic_points: dict[int, tuple[np.ndarray, bool, float, float, float]] = {}
        ballistic_frames: set[int] = set()
        unanchored_trailing_frames: set[int] = set()
        non_ballistic_obs: list[tuple[int, np.ndarray, BallObs, int | None]] = []
        fallback_z165_frames: set[int] = set()
        evicted_poison_frames: set[int] = set()

        for is_air, items in runs:
            if not is_air:
                for fi, ball, xy, z, carrier in items:
                    assert xy is not None
                    non_ballistic_obs.append((fi, np.clip(xy, 0.0, size), ball, carrier))
                continue

            f0, f1 = items[0][0], items[-1][0]
            prev_c = max((c for c in carried_list if c[0] < f0), key=lambda c: c[0], default=None)
            next_c = min((c for c in carried_list if c[0] > f1), key=lambda c: c[0], default=None)
            near_prev = prev_c is not None and (f0 - prev_c[0]) / fps <= 0.28
            near_next = next_c is not None and (next_c[0] - f1) / fps <= 0.28
            if len(items) <= 2 and not (near_prev or near_next):
                continue

            air_run = [(fi, ball) for fi, ball, _, _, _ in items]
            solved_any = False
            if is_ballistic_air_run(air_run, fps, fh):
                legs = split_air_run(air_run, cameras, rims_3d, fps)
                prev_leg_end_info: tuple[np.ndarray, float] | None = None
                for leg_idx, leg in enumerate(legs):
                    p_anc = prev_c if leg_idx == 0 else None
                    n_anc = next_c if leg_idx == len(legs) - 1 else None
                    # Ensure cameras exist on interior frames of the ballistic leg for accurate projection
                    for fk in range(leg[0][0], leg[-1][0] + 1):
                        if fk not in cameras:
                            c_fk = get_cam(fk)
                            if c_fk is not None:
                                cameras[fk] = c_fk
                    evict_side: set[str] = set()
                    leg_z_map: dict[int, float] = {}
                    leg_fit_info: dict[str, Any] = {}
                    used_unanchored_retry = False
                    leg_dur_s = (leg[-1][0] - leg[0][0]) / fps
                    fitted = fit_ballistic_leg(
                        leg,
                        cameras,
                        rims_3d,
                        p_anc,
                        n_anc,
                        all_frame_tracks,
                        fps,
                        size,
                        prev_leg_end=prev_leg_end_info if leg_idx > 0 else None,
                        evict_out=evict_side,
                        z_out=leg_z_map,
                        fit_info=leg_fit_info,
                    )
                    # Unanchored trailing/leading high shot-arc rescue: when a clean high arc fails
                    # solely because of a noisy prev_carry anchor, retry unanchored (prev_carry=None)
                    # and keep only clean low-error (med_err <= 3.5 px) parabolas.
                    if (
                        fitted is None
                        and p_anc is not None
                        and n_anc is None
                        and len(leg) >= 8
                        and leg_dur_s >= 0.45
                    ):
                        evict_side_u: set[str] = set()
                        leg_z_map_u: dict[int, float] = {}
                        fit_info_u: dict[str, Any] = {}
                        fitted_u = fit_ballistic_leg(
                            leg,
                            cameras,
                            rims_3d,
                            None,
                            None,
                            all_frame_tracks,
                            fps,
                            size,
                            prev_leg_end=None,
                            evict_out=evict_side_u,
                            z_out=leg_z_map_u,
                            fit_info=fit_info_u,
                        )
                        if fitted_u is not None and float(fit_info_u.get("med_err", 999.0)) <= 3.5:
                            fitted = fitted_u
                            evict_side = evict_side_u
                            leg_z_map = leg_z_map_u
                            leg_fit_info = fit_info_u
                            used_unanchored_retry = True
                    if fitted is not None:
                        # Guard shared kink frame between consecutive legs from split_air_run:
                        # if two legs disagree by > 2.2 m at their shared frame, reject the new leg
                        kink_ok = True
                        for fk_shared in (leg[0][0], leg[-1][0]):
                            if fk_shared in ballistic_points:
                                d_kink = float(np.linalg.norm(fitted[fk_shared][0] - ballistic_points[fk_shared][0]))
                                if d_kink > 2.2:
                                    kink_ok = False
                                    break
                        if kink_ok:
                            solved_any = True
                            last_fk = leg[-1][0]
                            prev_leg_end_info = (fitted[last_fk][0].copy(), leg_z_map[last_fk])
                            for fk, val in fitted.items():
                                ballistic_points[fk] = val
                                ballistic_frames.add(fk)
                            if (
                                n_anc is None
                                and (used_unanchored_retry or p_anc is None)
                                and len(leg) >= 8
                                and leg_dur_s >= 0.45
                                and float(leg_fit_info.get("med_err", 999.0)) <= 3.5
                            ):
                                unanchored_trailing_frames.update(fitted.keys())
                            stats["ballistic"] += len(fitted)
                            # B1 eviction: remove contradicted depth-hijacked boundary carry frames
                            # before Step 4 / 4b so they cannot poison seam checks or create teleports.
                            if "prev" in evict_side and p_anc is not None:
                                p0_b = fitted[leg[0][0]][0]
                                for cf_i, cxy_i, _, _ in carried_list:
                                    if 0 < (leg[0][0] - cf_i) / fps <= 0.18 and float(np.linalg.norm(cxy_i - p0_b)) > 2.5:
                                        evicted_poison_frames.add(cf_i)
                            if "next" in evict_side and n_anc is not None:
                                p1_b = fitted[leg[-1][0]][0]
                                for cf_i, cxy_i, _, ctid_i in carried_list:
                                    dt_c = (cf_i - leg[-1][0]) / fps
                                    if 0 < dt_c <= 0.18 and ctid_i is None and float(np.linalg.norm(cxy_i - p1_b)) > 2.5:
                                        evicted_poison_frames.add(cf_i)
                            elif (
                                n_anc is not None
                                and n_anc[3] is None
                                and 0 < (n_anc[0] - leg[-1][0]) / fps <= 0.15
                                and float(np.linalg.norm(n_anc[1] - fitted[leg[-1][0]][0])) > 3.35
                            ):
                                p1_b = fitted[leg[-1][0]][0]
                                for cf_i, cxy_i, _, ctid_i in carried_list:
                                    dt_c = (cf_i - leg[-1][0]) / fps
                                    if 0 < dt_c <= 0.15 and ctid_i is None and float(np.linalg.norm(cxy_i - p1_b)) > 3.35:
                                        evicted_poison_frames.add(cf_i)
                        else:
                            fitted = None
                            prev_leg_end_info = None
                    else:
                        prev_leg_end_info = None
                    if fitted is None:
                        # Do not project high unfitted shot apex frames (iy < 0.28*fh) at z=1.65m
                        # when they would suffer huge floor parallax error
                        for fk, bk in leg:
                            if float(bk.pixels[1]) < 0.28 * fh:
                                continue
                            pt = cameras[fk].point_at_height(bk, 1.65)
                            if np.all(pt >= -0.35) and np.all(pt <= size + 0.35):
                                non_ballistic_obs.append((fk, np.clip(pt, 0.0, size), bk, None))
                                z_by_frame[fk] = 1.65
                                fallback_z165_frames.add(fk)
                                stats["air_interp"] += 1

            if not solved_any:
                for fi, ball, _, _, _ in items:
                    # High shot-apex detections (iy < 0.28*fh) without a valid 6-DOF parabola fit
                    # suffer 5-12 m floor parallax if projected at low z_est; skip cleanly.
                    if float(ball.pixels[1]) < 0.28 * fh:
                        continue
                    pc = max(
                        (c for c in carried_list if c[0] < fi and (fi - c[0]) / fps <= 1.25),
                        key=lambda c: c[0],
                        default=None,
                    )
                    nc = min(
                        (c for c in carried_list if c[0] > fi and (c[0] - fi) / fps <= 1.25),
                        key=lambda c: c[0],
                        default=None,
                    )
                    if pc is not None and nc is not None and pc[2] is not None and nc[2] is not None:
                        a = (fi - pc[0]) / float(max(1, nc[0] - pc[0]))
                        z_est = float(np.clip((1.0 - a) * pc[2] + a * nc[2], 0.20, 2.15))
                    elif pc is not None and pc[2] is not None:
                        dt = (fi - pc[0]) / fps
                        dec = math.exp(-2.5 * dt)
                        z_est = float(np.clip(dec * pc[2] + (1.0 - dec) * DEFAULT_BALL_Z_M, 0.20, 2.15))
                    elif nc is not None and nc[2] is not None:
                        dt = (nc[0] - fi) / fps
                        dec = math.exp(-2.5 * dt)
                        z_est = float(np.clip(dec * nc[2] + (1.0 - dec) * DEFAULT_BALL_Z_M, 0.20, 2.15))
                    else:
                        z_est = DEFAULT_BALL_Z_M
                    pt = cameras[fi].point_at_height(ball, z_est)
                    if not (np.all(pt >= -0.35) and np.all(pt <= size + 0.35)):
                        # Near-sideline bounce pass: clamp Z down toward floor if floor ray is in-bounds
                        fl_b, sh_b = cameras[fi].floor_ray(ball)
                        hit_b, zlo_b, zhi_b = _ray_intersects_prism(
                            fl_b, sh_b, -0.35, court_l + 0.35, -0.35, court_w + 0.35, 0.10, 2.40
                        )
                        if hit_b:
                            z_est = float(np.clip(z_est, zlo_b, zhi_b))
                            pt = fl_b + sh_b * z_est
                    if np.all(pt >= -0.35) and np.all(pt <= size + 0.35):
                        non_ballistic_obs.append((fi, np.clip(pt, 0.0, size), ball, None))
                        z_by_frame[fi] = z_est
                        stats["air_interp"] += 1

        # 4. Evict poisoned depth-hijack boundary carries & reject isolated single-frame court outliers
        if evicted_poison_frames:
            non_ballistic_obs = [r for r in non_ballistic_obs if r[0] not in evicted_poison_frames]
        non_ballistic_obs.sort(key=lambda r: r[0])
        clean: list[tuple[int, np.ndarray, BallObs, int | None]] = []
        out_gap = max(6, int(round(0.18 * fps)))
        for k, row in enumerate(non_ballistic_obs):
            fi, m = row[:2]
            if 0 < k < len(non_ballistic_obs) - 1:
                fa, prev_m = non_ballistic_obs[k - 1][:2]
                fb, next_m = non_ballistic_obs[k + 1][:2]
                if (
                    (fb - fa) <= out_gap
                    and float(np.linalg.norm(next_m - prev_m)) < 1.45
                    and float(np.linalg.norm(m - 0.5 * (prev_m + next_m))) > 1.25
                ):
                    continue
            clean.append(row)

        # 4b. Validate ballistic legs against non-fallback observations & adjacent ballistic legs
        if ballistic_frames:
            # Step 4b isolation: never let failed-leg z=1.65m fallbacks nuke adjacent FIT_OK legs
            ref_rows = [r for r in clean if r[0] not in fallback_z165_frames]
            clean_fs = [r[0] for r in ref_rows]
            clean_xy = {r[0]: r[1] for r in ref_rows}
            b_sorted = sorted(ballistic_frames)
            b_legs: list[list[int]] = []
            for fb in b_sorted:
                if not b_legs or fb > b_legs[-1][-1] + 1:
                    b_legs.append([fb])
                else:
                    b_legs[-1].append(fb)
            dropped_legs: set[int] = set()
            seam_detach_clean_fs: set[int] = set()
            all_clean_xy = {r[0]: r[1] for r in clean}
            for li, bleg in enumerate(b_legs):
                b0, b1 = bleg[0], bleg[-1]
                prev_nb = max((f for f in clean_fs if f < b0 and (b0 - f) / fps <= 0.45), default=None)
                next_nb = min((f for f in clean_fs if f > b1 and (f - b1) / fps <= 0.45), default=None)
                is_clean_unanchored_trailing = (
                    next_nb is None
                    and bool(bleg)
                    and all(fb in unanchored_trailing_frames for fb in bleg)
                )
                bad_leg = False
                if prev_nb is not None:
                    dt_p = (b0 - prev_nb) / fps
                    if float(np.linalg.norm(ballistic_points[b0][0] - clean_xy[prev_nb])) > 2.65 + 16.0 * dt_p:
                        if is_clean_unanchored_trailing:
                            # Exempt clean low-error (<=3.5px) unanchored trailing shot arcs from re-eviction
                            # by a noisy prior carry; detach cleanly across any 1-2f seam so 0 teleports occur.
                            trim_n = 0
                            while len(bleg) > 6 and trim_n < 3:
                                cur_b0 = bleg[0]
                                has_close_conflict = any(
                                    0 < (cur_b0 - fc) <= 2
                                    and float(np.linalg.norm(ballistic_points[cur_b0][0] - fxy)) > 2.65 + 16.0 * ((cur_b0 - fc) / fps)
                                    for fc, fxy in all_clean_xy.items()
                                )
                                if not has_close_conflict:
                                    break
                                popped_f = bleg.pop(0)
                                ballistic_points.pop(popped_f, None)
                                ballistic_frames.discard(popped_f)
                                unanchored_trailing_frames.discard(popped_f)
                                trim_n += 1
                            cur_b0 = bleg[0]
                            for fc, fxy in all_clean_xy.items():
                                if 0 < (cur_b0 - fc) <= 2:
                                    if float(np.linalg.norm(ballistic_points[cur_b0][0] - fxy)) > 2.65 + 16.0 * ((cur_b0 - fc) / fps):
                                        seam_detach_clean_fs.add(fc)
                        else:
                            bad_leg = True
                if next_nb is not None:
                    dt_n = (next_nb - b1) / fps
                    if float(np.linalg.norm(ballistic_points[b1][0] - clean_xy[next_nb])) > 2.65 + 16.0 * dt_n:
                        bad_leg = True
                if bad_leg:
                    dropped_legs.add(li)
            if seam_detach_clean_fs:
                clean = [r for r in clean if r[0] not in seam_detach_clean_fs]
            # Also check incompatible seams between adjacent ballistic legs
            kept_legs = [li for li in range(len(b_legs)) if li not in dropped_legs]
            for a_idx, b_idx in zip(kept_legs, kept_legs[1:]):
                if a_idx in dropped_legs or b_idx in dropped_legs:
                    continue
                la, lb = b_legs[a_idx], b_legs[b_idx]
                dt_ab = (lb[0] - la[-1]) / fps
                if dt_ab <= 0.35:
                    d_ab = float(np.linalg.norm(ballistic_points[lb[0]][0] - ballistic_points[la[-1]][0]))
                    if d_ab > 2.2 + 16.0 * dt_ab:
                        drop_k = a_idx if len(la) < len(lb) else b_idx
                        dropped_legs.add(drop_k)
            for li in dropped_legs:
                for fb in b_legs[li]:
                    ballistic_points.pop(fb, None)
                    ballistic_frames.discard(fb)

            # Discard failed-leg z=1.65 fallback frames that wildly contradict a kept ballistic leg
            if fallback_z165_frames and ballistic_frames:
                b_ord = sorted(ballistic_frames)
                win_fb = int(0.25 * fps)
                filtered_clean: list[tuple[int, np.ndarray, BallObs, int | None]] = []
                for row in clean:
                    fi_r, xy_r = row[0], row[1]
                    if fi_r in fallback_z165_frames:
                        pos_b = bisect_left(b_ord, fi_r)
                        nb_f = None
                        best_df = win_fb + 1
                        if pos_b < len(b_ord) and abs(b_ord[pos_b] - fi_r) < best_df:
                            best_df = abs(b_ord[pos_b] - fi_r)
                            nb_f = b_ord[pos_b]
                        if pos_b > 0 and abs(b_ord[pos_b - 1] - fi_r) < best_df:
                            nb_f = b_ord[pos_b - 1]
                        if nb_f is not None:
                            dt_b = abs(nb_f - fi_r) / fps
                            if float(np.linalg.norm(xy_r - ballistic_points[nb_f][0])) > 2.5 + 16.0 * dt_b:
                                continue
                    filtered_clean.append(row)
                clean = filtered_clean

        # Helper to compute pan-compensated image pixel (ix, iy) for a bridged court point
        def bridge_pixel(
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

        def endpoint_residuals(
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

        # 5. Merge ballistic + non-ballistic with TIERED bridging:
        #    Tier 1: same-carrier hidden dribble curved path (<= 1.40s)
        #    Tier 2: carrier / near-player (<= 1.2m) handoff or short pass (<= 0.85s, <= 0.55 + 20.5*dt)
        #    Tier 3: strict uncarried blind gap (<= 0.50s, <= 0.50 + 16.5*dt)
        shot_points = dict(ballistic_points)
        carrier_by_frame: dict[int, int | None] = {}
        prior: tuple[int, np.ndarray, BallObs, int | None] | None = None
        for row in clean:
            fi, m, ball, carrier = row
            carrier_by_frame[fi] = carrier
            if fi in ballistic_frames:
                prior = row
                continue
            if prior is not None:
                fa, past_m, past_b, past_carrier = prior
                dt_s = (fi - fa) / fps
                dist_m = float(np.linalg.norm(m - past_m))
                if not any(f in ballistic_frames for f in range(fa + 1, fi)):
                    za = z_by_frame.get(fa, DEFAULT_BALL_Z_M)
                    zb = z_by_frame.get(fi, DEFAULT_BALL_Z_M)
                    bridged_curved = False

                    # Tier 1: Same-carrier curved hidden-dribble (<= 1.40s) or stationary hold (<= 3.60s),
                    # including Stage 1b boundary-tid fallback when one or both ends have tid=None.
                    if dt_s <= MAX_STATIONARY_CARRIED_GAP_S and (fi - fa) > 1:
                        resolved_car = _resolve_carried_pair_tid(
                            fa, past_m, past_carrier, fi, m, carrier, all_frame_tracks
                        )
                        if resolved_car is not None:
                            gap_pts = carried_ball_gap(prior, row, all_frame_tracks, fps)
                            if gap_pts:
                                span = float(max(1, fi - fa))
                                ra, rb = endpoint_residuals(fa, past_m, past_b.pixels, za, fi, m, ball.pixels, zb)
                                for j, p in enumerate(gap_pts, 1):
                                    fj = fa + j
                                    if np.all(p >= -0.2) and np.all(p <= size + 0.2):
                                        p_c = np.clip(p, 0.0, size)
                                        a = j / span
                                        ix, iy = bridge_pixel(fj, p_c, a, za, zb, past_b.pixels, ball.pixels, ra, rb)
                                        shot_points[fj] = (p_c, True, ix, iy, min(past_b.confidence, ball.confidence))
                                        carrier_by_frame[fj] = resolved_car
                                        stats["bridged"] += 1
                                bridged_curved = True

                    if not bridged_curved and (fi - fa) > 1:
                        both_anchored = (
                            _is_player_anchored(fa, past_m, past_carrier, all_frame_tracks, 1.20)
                            and _is_player_anchored(fi, m, carrier, all_frame_tracks, 1.20)
                        )
                        if both_anchored:
                            max_gap_s = MAX_HANDOFF_GAP_S
                            max_dist_m = 0.55 + 20.5 * dt_s
                        else:
                            max_gap_s = MAX_BALL_GAP_S
                            max_dist_m = 0.50 + 16.5 * dt_s

                        if dt_s <= max_gap_s and dist_m <= max_dist_m:
                            span = float(max(1, fi - fa))
                            ra, rb = endpoint_residuals(fa, past_m, past_b.pixels, za, fi, m, ball.pixels, zb)
                            for fj in range(fa + 1, fi):
                                a = (fj - fa) / span
                                p_c = np.clip(past_m + a * (m - past_m), 0.0, size)
                                ix, iy = bridge_pixel(fj, p_c, a, za, zb, past_b.pixels, ball.pixels, ra, rb)
                                shot_points[fj] = (p_c, True, ix, iy, min(past_b.confidence, ball.confidence))
                                stats["bridged"] += 1

            shot_points[fi] = (m, False, float(ball.pixels[0]), float(ball.pixels[1]), float(ball.confidence))
            prior = row

        # 6. Zero-phase Gaussian smoothing on non-ballistic segments
        smooth_non_ballistic_series(shot_points, ballistic_frames, size, fps)

        # 7. Bridge remaining plausible same-shot run gaps (carry<->ballistic & tiered handoffs)
        ordered = sorted(shot_points.keys())
        seam_centers: list[int] = []
        for idx in range(len(ordered) - 1):
            fa, fb = ordered[idx], ordered[idx + 1]
            if fb - fa <= 1:
                continue
            dt_s = (fb - fa) / fps
            pa, _, ixa, iya, cfa = shot_points[fa]
            pb, _, ixb, iyb, cfb = shot_points[fb]
            dist_m = float(np.linalg.norm(pb - pa))

            # Tier 1 fallback in Step 7 (including Stage 1b boundary-tid fallback)
            car_a = carrier_by_frame.get(fa)
            car_b = carrier_by_frame.get(fb)
            if (
                dt_s <= MAX_STATIONARY_CARRIED_GAP_S
                and (fa not in ballistic_frames)
                and (fb not in ballistic_frames)
            ):
                resolved_car = _resolve_carried_pair_tid(
                    fa, pa, car_a, fb, pb, car_b, all_frame_tracks
                )
                if resolved_car is not None:
                    gap_pts = carried_ball_gap((fa, pa, None, car_a), (fb, pb, None, car_b), all_frame_tracks, fps)
                    if gap_pts:
                        span = float(fb - fa)
                        za = z_by_frame.get(fa, DEFAULT_BALL_Z_M)
                        zb = z_by_frame.get(fb, DEFAULT_BALL_Z_M)
                        px_a = np.array([ixa, iya], dtype=np.float64)
                        px_b = np.array([ixb, iyb], dtype=np.float64)
                        ra, rb = endpoint_residuals(fa, pa, px_a, za, fb, pb, px_b, zb)
                        for j, p in enumerate(gap_pts, 1):
                            fj = fa + j
                            if np.all(p >= -0.2) and np.all(p <= size + 0.2):
                                p_c = np.clip(p, 0.0, size)
                                a = j / span
                                ix, iy = bridge_pixel(fj, p_c, a, za, zb, px_a, px_b, ra, rb)
                                shot_points[fj] = (p_c, True, ix, iy, min(cfa, cfb))
                                carrier_by_frame[fj] = resolved_car
                                stats["bridged"] += 1
                        seam_centers.extend((fa, fb))
                        continue

            if (fa in ballistic_frames) != (fb in ballistic_frames):
                max_gap_bridge = 0.65
                max_dist_bridge = 0.55 + 18.5 * dt_s
            else:
                both_anc = (
                    _is_player_anchored(fa, pa, carrier_by_frame.get(fa), all_frame_tracks, 1.20)
                    and _is_player_anchored(fb, pb, carrier_by_frame.get(fb), all_frame_tracks, 1.20)
                )
                if both_anc:
                    max_gap_bridge = MAX_HANDOFF_GAP_S
                    max_dist_bridge = 0.55 + 20.5 * dt_s
                else:
                    max_gap_bridge = MAX_BALL_GAP_S
                    max_dist_bridge = 0.50 + 16.5 * dt_s

            if dt_s <= max_gap_bridge and dist_m <= max_dist_bridge:
                span = float(fb - fa)
                za = z_by_frame.get(fa, DEFAULT_BALL_Z_M)
                zb = z_by_frame.get(fb, DEFAULT_BALL_Z_M)
                px_a = np.array([ixa, iya], dtype=np.float64)
                px_b = np.array([ixb, iyb], dtype=np.float64)
                ra, rb = endpoint_residuals(fa, pa, px_a, za, fb, pb, px_b, zb)
                for fj in range(fa + 1, fb):
                    a = (fj - fa) / span
                    p_c = np.clip(pa + a * (pb - pa), 0.0, size)
                    ix, iy = bridge_pixel(fj, p_c, a, za, zb, px_a, px_b, ra, rb)
                    shot_points[fj] = (p_c, True, ix, iy, min(cfa, cfb))
                    stats["bridged"] += 1
                seam_centers.extend((fa, fb))

        # 7b. Smooth local +/-5 frame windows around stitched seams so 1-frame velocity stays <= 22 m/s
        if seam_centers:
            rad_s = max(2, int(round(0.08 * fps)))
            sig_s = max(1.2, 0.04 * fps)
            raw_copy = {f: shot_points[f][0].copy() for f in shot_points}
            affected: set[int] = set()
            for fc_s in seam_centers:
                for df in range(-rad_s, rad_s + 1):
                    if (fc_s + df) in shot_points:
                        affected.add(fc_s + df)
            for f in sorted(affected):
                w_sum, acc = 0.0, np.zeros(2, dtype=np.float64)
                for df in range(-rad_s, rad_s + 1):
                    fj = f + df
                    if fj in raw_copy:
                        w = float(np.exp(-0.5 * (df / sig_s) ** 2))
                        acc += w * raw_copy[fj]
                        w_sum += w
                if w_sum > 0.0:
                    _, est, ix, iy, cf = shot_points[f]
                    shot_points[f] = (np.clip(acc / w_sum, 0.0, size), est, ix, iy, cf)

        # 8. Prune short outlier islands that cause >3.2m fast teleports inside the shot
        short_run_f = max(6, int(0.30 * fps))
        med_run_f = max(9, int(0.45 * fps))
        long_run_f = max(20, int(round(0.42 * fps)))
        for _ in range(4):
            ord_f = sorted(shot_points.keys())
            if not ord_f:
                break
            c_runs: list[list[int]] = [[ord_f[0]]]
            for f in ord_f[1:]:
                if f == c_runs[-1][-1] + 1:
                    c_runs[-1].append(f)
                else:
                    c_runs.append([f])
            dropped_any = False
            for r_i, run in enumerate(c_runs):
                if len(run) >= med_run_f:
                    continue
                is_bad_island = False
                if r_i > 0 and c_runs[r_i - 1][-1] in shot_points:
                    prev_r = c_runs[r_i - 1]
                    dt_p = (run[0] - prev_r[-1]) / fps
                    dp = float(np.linalg.norm(shot_points[run[0]][0] - shot_points[prev_r[-1]][0]))
                    spd_p = dp / max(dt_p, 1e-3)
                    if (
                        dt_p <= 2.0
                        and dp > 3.2
                        and len(prev_r) >= long_run_f
                        and ((len(run) < short_run_f and spd_p > 15.0) or (dt_p <= 0.50 and spd_p > 23.0))
                    ):
                        is_bad_island = True
                if r_i + 1 < len(c_runs) and c_runs[r_i + 1][0] in shot_points:
                    next_r = c_runs[r_i + 1]
                    dt_n = (next_r[0] - run[-1]) / fps
                    dn = float(np.linalg.norm(shot_points[next_r[0]][0] - shot_points[run[-1]][0]))
                    spd_n = dn / max(dt_n, 1e-3)
                    if (
                        dt_n <= 2.0
                        and dn > 3.2
                        and len(next_r) >= long_run_f
                        and ((len(run) < short_run_f and spd_n > 15.0) or (dt_n <= 0.50 and spd_n > 23.0))
                    ):
                        is_bad_island = True
                if is_bad_island:
                    for f in run:
                        shot_points.pop(f, None)
                    dropped_any = True
            if not dropped_any:
                break

        # 8b. Trim 1-3 local glitch boundary frames on non-physical short gaps ONLY when it reduces the jump
        max_seam_gap_f = max(4, int(round(0.35 * fps)))
        for _ in range(8):
            ord_f = sorted(shot_points.keys())
            if len(ord_f) < 4:
                break
            fixed_any = False
            for k in range(len(ord_f) - 1):
                fa, fb = ord_f[k], ord_f[k + 1]
                df = fb - fa
                if df <= 1 or df > max_seam_gap_f:
                    continue
                pa = shot_points[fa][0]
                pb = shot_points[fb][0]
                dist = float(np.linalg.norm(pb - pa))
                dt_g = df / fps
                if dist > 3.45 and dist / max(dt_g, 1e-3) > 23.5:
                    # Only trim fa or fb if stepping inward meaningfully shrinks the spatial jump
                    d_drop_a = float(np.linalg.norm(pb - shot_points[ord_f[k - 1]][0])) if k > 0 else 999.0
                    d_drop_b = float(np.linalg.norm(shot_points[ord_f[k + 2]][0] - pa)) if (k + 2) < len(ord_f) else 999.0
                    if min(d_drop_a, d_drop_b) < dist - 0.35:
                        shot_points.pop(fa if d_drop_a <= d_drop_b else fb, None)
                        fixed_any = True
                        break
            if not fixed_any:
                break

        # 9. Final 1-frame seam/spike sanitizer: guarantee zero 1-frame teleports > 23 m/s
        for _ in range(8):
            ord_f = sorted(shot_points.keys())
            bad_seams: list[tuple[int, int, float]] = []
            for fa, fb in zip(ord_f, ord_f[1:]):
                if fb - fa == 1:
                    sp = float(np.linalg.norm(shot_points[fb][0] - shot_points[fa][0]) * fps)
                    if sp > 23.0:
                        bad_seams.append((fa, fb, sp))
            if not bad_seams:
                break
            for fa, fb, sp in bad_seams:
                if fa not in shot_points or fb not in shot_points:
                    continue
                d = float(np.linalg.norm(shot_points[fb][0] - shot_points[fa][0]))
                if d <= 1.2 and sp <= 32.0:
                    # Mild local kink -> blend neighborhood smoothly
                    win = [f for f in range(fa - 4, fb + 5) if f in shot_points]
                    raw_w = {f: shot_points[f][0].copy() for f in win}
                    for f in win:
                        w_sum, acc = 0.0, np.zeros(2, dtype=np.float64)
                        for fj in win:
                            w = float(np.exp(-0.5 * ((fj - f) / 2.4) ** 2))
                            acc += w * raw_w[fj]
                            w_sum += w
                        _, est, ix, iy, cf = shot_points[f]
                        shot_points[f] = (np.clip(acc / w_sum, 0.0, size), est, ix, iy, cf)
                else:
                    # Hard incompatible seam -> detach cleanly (prefer dropping estimated side)
                    if shot_points[fa][1]:
                        shot_points.pop(fa, None)
                    elif shot_points[fb][1]:
                        shot_points.pop(fb, None)
                    else:
                        shot_points.pop(fb, None)

        # 10. Optional strictly post-Stage-1 gap-only Stage 3 possession fill (est=1 only)
        if carrier_probs_by_frame:
            n_s3 = _fill_post_stage1_possession_gaps(
                shot_points=shot_points,
                ballistic_frames=ballistic_frames,
                carrier_by_frame=carrier_by_frame,
                z_by_frame=z_by_frame,
                all_frame_tracks=all_frame_tracks,
                carrier_probs_by_frame=carrier_probs_by_frame,
                get_cam=get_cam,
                fw=fw,
                fh=fh,
                fps=fps,
                size=size,
                prob_thr=carrier_prob_thr,
            )
            stats["stage3_bridged"] += n_s3
            stats["bridged"] += n_s3

        for fi in sorted(shot_points.keys()):
            pt, est, ix, iy, cf = shot_points[fi]
            balls_out.append((int(fi), float(pt[0]), float(pt[1]), float(ix), float(iy), float(cf), 1 if est else 0))

    balls_out.sort(key=lambda r: r[0])
    return balls_out, stats
