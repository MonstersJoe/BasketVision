"""6-DOF gravity-constrained 3D parabola solver, carried-gap bridging, and trajectory smoothing."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .types import (
    GRAVITY_MPS2,
    MAX_BALL_Z_M,
    MAX_CARRIED_GAP_S,
    MAX_STATIONARY_CARRIED_GAP_S,
    STATIONARY_CARRIER_MAX_DISP_M,
    BallCamera,
    BallObs,
)


def _resolve_boundary_tid(
    fi: int,
    xy: np.ndarray,
    other_tid: int | None,
    players_by_frame: Mapping[int, Sequence[Any]],
    max_dist_m: float = 0.85,
    min_margin_m: float = 0.50,
) -> int | None:
    """Resolve an unconfirmed (`tid=None`) carried boundary point to a unique nearest player.

    Inputs:
      fi: frame index
      xy: court position (X, Y) in meters
      other_tid: confirmed track ID from the opposite gap boundary (or None)
      players_by_frame: {frame_idx: list[on-court player tuples]}
      max_dist_m: max Euclidean court distance to nearest player (meters, default 0.85 m)
      min_margin_m: min clearance to 2nd-nearest player unless matching `other_tid` (default 0.50 m)
    Returns:
      Resolved integer track ID, or None if ambiguous / out of range.
    """
    plist = players_by_frame.get(fi, ())
    if not plist:
        return None
    bx, by = float(xy[0]), float(xy[1])
    dists = sorted(
        (math.hypot(bx - float(q[7]), by - float(q[8])), int(q[0]))
        for q in plist
    )
    best_d, best_tid = dists[0]
    if best_d > max_dist_m:
        return None
    second_d = dists[1][0] if len(dists) >= 2 else 1e9
    if (second_d - best_d) >= min_margin_m or (other_tid is not None and best_tid == int(other_tid)):
        return best_tid
    return None


def _resolve_carried_pair_tid(
    fa: int,
    pa: np.ndarray,
    car_a: int | None,
    fb: int,
    pb: np.ndarray,
    car_b: int | None,
    players_by_frame: Mapping[int, Sequence[Any]],
    max_dist_m: float = 0.85,
    min_margin_m: float = 0.50,
) -> int | None:
    """Resolve a shared carrier track ID across two gap boundaries (Stage 1b fallback).

    When both `car_a` and `car_b` are confirmed, requires exact equality.
    When one or both ends have `tid=None`, resolves to a unique nearest on-court player within
    `max_dist_m` (requiring `min_margin_m` clearance or matching the other end's confirmed `tid`).
    """
    if car_a is not None and car_b is not None:
        return int(car_a) if int(car_a) == int(car_b) else None
    if car_a is not None and car_b is None:
        rb = _resolve_boundary_tid(fb, pb, car_a, players_by_frame, max_dist_m, min_margin_m)
        return int(car_a) if rb == int(car_a) else None
    if car_a is None and car_b is not None:
        ra = _resolve_boundary_tid(fa, pa, car_b, players_by_frame, max_dist_m, min_margin_m)
        return int(car_b) if ra == int(car_b) else None
    # Both ends have tid=None: require at least one end to have strict margin >= min_margin_m,
    # and the opposite end to uniquely match that same track ID within max_dist_m.
    ra = _resolve_boundary_tid(fa, pa, None, players_by_frame, max_dist_m, min_margin_m)
    if ra is not None:
        rb = _resolve_boundary_tid(fb, pb, ra, players_by_frame, max_dist_m, min_margin_m)
        if rb == ra:
            return ra
    rb = _resolve_boundary_tid(fb, pb, None, players_by_frame, max_dist_m, min_margin_m)
    if rb is not None:
        ra = _resolve_boundary_tid(fa, pa, rb, players_by_frame, max_dist_m, min_margin_m)
        if ra == rb:
            return rb
    return None


def carried_ball_gap(
    first: tuple[int, np.ndarray, Any, int | None],
    last: tuple[int, np.ndarray, Any, int | None],
    players_by_frame: Mapping[int, Sequence[Any]],
    fps: float,
) -> list[np.ndarray] | tuple[()]:
    """Fill a hidden dribble or stationary back-to-camera hold bracketed by the same ball-handler.

    Limits:
      - Moving dribble: up to `MAX_CARRIED_GAP_S` (1.40 s)
      - Stationary hold (same carrier continuously visible on every frame with zero track
        jumps and max displacement from start <= `STATIONARY_CARRIER_MAX_DISP_M` = 2.40 m):
        up to `MAX_STATIONARY_CARRIED_GAP_S` (3.60 s)
      - Stage 1b fallback: when one or both boundaries have `tid=None`, resolves to a unique
        nearest on-court player within <= 0.85 m (margin >= 0.50 m or matching the other end).

    Inputs:
      first, last: tuples (frame_idx, xy_court_m, BallObs, carrier_tid)
      players_by_frame: {frame_idx: list[on-court player tuples]}
      fps: frame rate (Hz)
    Returns:
      List of interpolated court (X, Y) meters along carrier's curved trajectory (interior frames),
      or empty tuple if invalid.
    """
    a, start, _, carrier = first
    b, finish, _, receiver = last
    dt_s = (b - a) / max(fps, 1.0)
    if dt_s <= 0.0 or dt_s > MAX_STATIONARY_CARRIED_GAP_S:
        return ()
    resolved_tid = _resolve_carried_pair_tid(a, start, carrier, b, finish, receiver, players_by_frame)
    if resolved_tid is None:
        return ()
    path: list[np.ndarray] = []
    for fi in range(a, b + 1):
        plist = players_by_frame.get(fi, ())
        player = next((q for q in plist if int(q[0]) == resolved_tid), None)
        if player is None:
            return ()
        p = np.array([float(player[7]), float(player[8])], dtype=np.float64)
        if path and float(np.linalg.norm(p - path[-1])) > 0.45 + 10.0 / max(fps, 1.0):
            return ()
        path.append(p)
    if dt_s > MAX_CARRIED_GAP_S:
        # Beyond 1.40s, strictly require a slow/stationary same-carrier hold (max_disp <= 2.40 m)
        p0 = path[0]
        if max(float(np.linalg.norm(p - p0)) for p in path) > STATIONARY_CARRIER_MAX_DISP_M:
            return ()
    offsets = (start - path[0], finish - path[-1])
    if max(float(np.linalg.norm(d)) for d in offsets) > 0.95:
        return ()
    span = float(max(1, b - a))
    return [p + offsets[0] + (j / span) * (offsets[1] - offsets[0]) for j, p in enumerate(path)][1:-1]


def is_ballistic_air_run(run: list[tuple[int, BallObs]], fps: float, fh: int) -> bool:
    """True when an airborne run has clear shot/lob elevation or parabolic downward curvature."""
    if len(run) < max(5, int(round(0.10 * fps))):
        return False
    ys = np.array([b.pixels[1] for _, b in run], dtype=np.float64)
    if float(np.min(ys)) < 0.375 * fh:
        return True
    if float(np.max(ys) - np.min(ys)) < 0.048 * fh:
        return False
    ts = np.array([(f - run[0][0]) / fps for f, _ in run], dtype=np.float64)
    if ts[-1] < 0.15:
        return False
    coeffs = np.polyfit(ts, ys, 2)
    return float(2.0 * coeffs[0]) > 110.0


def split_air_run(
    run: list[tuple[int, BallObs]],
    cameras: Mapping[int, BallCamera],
    rims_3d: Sequence[np.ndarray],
    fps: float,
) -> list[list[tuple[int, BallObs]]]:
    """Split a ballistic airborne run at 2D velocity-reversal or rim-bounce kinks."""
    n = len(run)
    if n < 8:
        return [run]
    kinks: list[tuple[float, int]] = []
    for k in range(2, n - 2):
        f_k, b_k = run[k]
        f_b, b_b = run[max(0, k - 2)]
        f_a, b_a = run[min(n - 1, k + 2)]
        dt_b = max(1e-3, (f_k - f_b) / fps)
        dt_a = max(1e-3, (f_a - f_k) / fps)
        v_b = (b_k.pixels - b_b.pixels) / dt_b
        v_a = (b_a.pixels - b_k.pixels) / dt_a
        sp_b, sp_a = float(np.linalg.norm(v_b)), float(np.linalg.norm(v_a))
        cam = cameras[f_k]
        d_rim = min(float(np.linalg.norm(b_k.pixels - cam.project_3d(*rim))) for rim in rims_3d)
        horiz_flip = (v_b[0] * v_a[0] < 0.0) and abs(v_b[0]) >= 50.0 and abs(v_a[0]) >= 50.0
        rim_bounce = d_rim <= 55.0 and v_b[1] > 60.0 and v_a[1] < -30.0
        sharp_turn = False
        turn_deg = 0.0
        if sp_b >= 100.0 and sp_a >= 100.0:
            cos_a = float(np.clip(np.dot(v_b, v_a) / (sp_b * sp_a), -1.0, 1.0))
            turn_deg = float(np.degrees(np.arccos(cos_a)))
            sharp_turn = turn_deg >= 65.0
        if horiz_flip or rim_bounce or sharp_turn:
            score = (1000.0 - d_rim) if d_rim <= 55.0 else turn_deg
            kinks.append((score, k))
    if not kinks:
        return [run]
    _, split_k = max(kinks, key=lambda item: item[0])
    left, right = run[:split_k + 1], run[split_k:]
    if len(left) < 4 or len(right) < 4:
        return [run]
    return split_air_run(left, cameras, rims_3d, fps) + split_air_run(right, cameras, rims_3d, fps)


def fit_ballistic_leg(
    leg: list[tuple[int, BallObs]],
    cameras: Mapping[int, BallCamera],
    rims_3d: Sequence[np.ndarray],
    prev_carry: tuple[int, np.ndarray, float | None, int | None] | None,
    next_carry: tuple[int, np.ndarray, float | None, int | None] | None,
    players_by_frame: Mapping[int, Sequence[Any]],
    fps: float,
    size: np.ndarray,
    prev_leg_end: tuple[np.ndarray, float] | None = None,
    evict_out: set[str] | None = None,
    z_out: dict[int, float] | None = None,
    fit_info: dict[str, Any] | None = None,
) -> dict[int, tuple[np.ndarray, bool, float, float, float]] | None:
    """Fit a 6-DOF gravity-constrained 3D parabola (g=9.81 m/s^2) with soft 3D endpoint anchors.

    Inputs:
      leg: list of (frame_idx, BallObs) for a single airborne ballistic leg
      cameras: {frame_idx: BallCamera}
      rims_3d: list of 3D NBA rim centers (X, Y, Z) in meters
      prev_carry, next_carry: optional (frame_idx, xy_m, z_m, tid) bracketing carries
      players_by_frame: {frame_idx: list[on-court player tuples]}
      fps: video frame rate (Hz)
      size: np.ndarray [court_l, court_w] in meters
      prev_leg_end: optional (end_xy_m, end_z_m) from previous solved bounce leg (B4 chaining)
      evict_out: optional set populated with "prev"/"next" when clean parabola rescues over
                 a depth-hijacked boundary carry frame (B1 rescue)
      z_out: optional dict populated with solved 3D height Z (meters) per frame in leg
      fit_info: optional dict populated with fit diagnostics (`med_err`, `inliers`, `dur`, `anchored`)
    Returns:
      {frame_idx: (xy_court_m, est_bool, ix_px, iy_px, conf)} or None if rejected.
    """
    f_start, f_end = leg[0][0], leg[-1][0]
    ts = np.array([(f - f_start) / fps for f, _ in leg], dtype=np.float64)
    uvs = np.array([b.pixels for _, b in leg], dtype=np.float64)
    leg_cams = [cameras[f] for f, _ in leg]
    dur = float(ts[-1])
    if dur < 0.08:
        return None

    anchors: list[tuple[float, np.ndarray, float | None, float, float]] = []
    d_sr = [(float(np.linalg.norm(uvs[0] - leg_cams[0].project_3d(*rim))), rim) for rim in rims_3d]
    best_sr_d, best_sr = min(d_sr, key=lambda item: item[0])
    has_start = False
    # B3: Confirmed prev_carry (tid != None, dt <= 0.18s, > 2.2m away from rim) takes priority
    # over 2D SR_RIM proximity (<= 48 px) so near-basket shots aren't pulled onto the rim at t=0.
    prev_near_and_away_from_rim = (
        prev_carry is not None
        and prev_carry[3] is not None
        and 0 < (f_start - prev_carry[0]) / fps <= 0.18
        and float(np.linalg.norm(prev_carry[1] - best_sr[:2])) > 2.2
    )
    if best_sr_d <= 48.0 and not prev_near_and_away_from_rim:
        anchors.append((0.0, best_sr[:2], float(best_sr[2]), 25.0, 25.0))
        has_start = True
    elif prev_carry is not None and 0 < (f_start - prev_carry[0]) / fps <= 0.55:
        t_prev = (prev_carry[0] - f_start) / fps
        z_p = float(np.clip(prev_carry[2], 1.6, 2.5)) if prev_carry[2] is not None else 2.2
        anchors.append((t_prev, prev_carry[1], z_p, 10.0, 6.0))
        has_start = True
    elif prev_leg_end is not None:
        # B4_chain: Softly anchor multi-bounce leg_idx > 0 to previous solved leg endpoint (xy, z)
        anchors.append((0.0, prev_leg_end[0], prev_leg_end[1], 10.0, 6.0))
        has_start = True

    d_er = [(float(np.linalg.norm(uvs[-1] - leg_cams[-1].project_3d(*rim))), rim) for rim in rims_3d]
    best_er_d, best_er = min(d_er, key=lambda item: item[0])
    if best_er_d <= 48.0:
        anchors.append((dur, best_er[:2], float(best_er[2]), 25.0, 25.0))
    elif next_carry is not None and 0 < (next_carry[0] - f_end) / fps <= 0.55:
        t_next = (next_carry[0] - f_start) / fps
        anchors.append((t_next, next_carry[1], 2.0, 10.0, 6.0))
    elif len(leg) >= 6:
        cu = np.polyfit(ts, uvs[:, 0], 1)
        cv = np.polyfit(ts, uvs[:, 1], 2)
        if float(2.0 * cv[0]) > 80.0:
            rim_proj_end = [(leg_cams[-1].project_3d(*rim), rim) for rim in rims_3d]
            best_future: tuple[float, float, np.ndarray] | None = None
            for t_ext in np.arange(dur + 0.02, dur + 0.65, 0.02):
                uv_ext = np.array([np.polyval(cu, t_ext), np.polyval(cv, t_ext)])
                for rp, rim in rim_proj_end:
                    dist_px = float(np.linalg.norm(uv_ext - rp))
                    if best_future is None or dist_px < best_future[0]:
                        best_future = (dist_px, float(t_ext), rim)
            if best_future is not None and best_future[0] <= 55.0:
                anchors.append((best_future[1], best_future[2][:2], float(best_future[2][2]), 18.0, 18.0))
            if not has_start and f_start in players_by_frame:
                best_shooter: tuple[float, float, np.ndarray] | None = None
                for t_back in np.arange(-0.70, -0.02, 0.03):
                    uv_b = np.array([np.polyval(cu, t_back), np.polyval(cv, t_back)])
                    for q in players_by_frame[f_start]:
                        bx, by, bw, bh, cx, cy = q[1], q[2], q[3], q[4], q[7], q[8]
                        if bx - 0.35 * bw <= uv_b[0] <= bx + 1.35 * bw and by - 0.55 * bh <= uv_b[1] <= by + 0.55 * bh:
                            g = np.clip(np.array([float(cx), float(cy)], dtype=np.float64), 0.0, size)
                            dist_head = float(np.hypot(uv_b[0] - (bx + 0.5 * bw), uv_b[1] - by))
                            if best_shooter is None or dist_head < best_shooter[0]:
                                best_shooter = (dist_head, float(t_back), g)
                if best_shooter is not None:
                    anchors.append((best_shooter[1], best_shooter[2], 2.2, 6.0, 4.0))

    p0_xy = np.clip(leg_cams[0].point_at_height(leg[0][1], 2.5), [0.3, 0.3], size - 0.3)
    p1_xy = np.clip(leg_cams[-1].point_at_height(leg[-1][1], 3.05), [0.3, 0.3], size - 0.3)
    z0_init, z1_init = 2.5, 3.05
    if anchors:
        first_a = min(anchors, key=lambda a: a[0])
        last_a = max(anchors, key=lambda a: a[0])
        if first_a[0] <= 0.05:
            p0_xy = np.clip(first_a[1], [0.2, 0.2], size - 0.2)
            if first_a[2] is not None:
                z0_init = float(first_a[2])
        if last_a[0] >= dur - 0.05:
            p1_xy = np.clip(last_a[1], [0.2, 0.2], size - 0.2)
            if last_a[2] is not None:
                z1_init = float(last_a[2])

    span_t = max(0.12, dur)
    vx_init = float(np.clip((p1_xy[0] - p0_xy[0]) / span_t, -16.0, 16.0))
    vy_init = float(np.clip((p1_xy[1] - p0_xy[1]) / span_t, -16.0, 16.0))
    vz_init = float(np.clip((z1_init - z0_init + 0.5 * GRAVITY_MPS2 * span_t * span_t) / span_t, -10.0, 13.0))
    lo_b = np.array([0.0, 0.0, 0.1, -18.0, -18.0, -12.0], dtype=np.float64)
    hi_b = np.array([size[0], size[1], MAX_BALL_Z_M, 18.0, 18.0, 15.0], dtype=np.float64)
    init = np.clip(
        np.array([p0_xy[0], p0_xy[1], float(np.clip(z0_init, 0.3, 6.0)), vx_init, vy_init, vz_init], dtype=np.float64),
        lo_b + 1e-3,
        hi_b - 1e-3,
    )

    H_all = np.stack([c.h for c in leg_cams], axis=0)   # (N, 3, 3)
    up_all = np.stack([c.up for c in leg_cams], axis=0)  # (N, 3)
    n_anc_rows = sum(3 if z_a is not None else 2 for _, _, z_a, _, _ in anchors)

    def _proj_batch(sel: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, z0, vx, vy, vz = params
        t_s = ts[sel]
        x = x0 + vx * t_s
        y = y0 + vy * t_s
        z = z0 + vz * t_s - 0.5 * GRAVITY_MPS2 * (t_s * t_s)
        Hs = H_all[sel]
        ups = up_all[sel]
        p0 = Hs[:, 0, 0] * x + Hs[:, 0, 1] * y + Hs[:, 0, 2] + ups[:, 0] * z
        p1 = Hs[:, 1, 0] * x + Hs[:, 1, 1] * y + Hs[:, 1, 2] + ups[:, 1] * z
        pw = Hs[:, 2, 0] * x + Hs[:, 2, 1] * y + Hs[:, 2, 2] + ups[:, 2] * z
        good = np.abs(pw) >= 1e-9
        inv_w = np.where(good, 1.0 / np.where(good, pw, 1.0), 0.0)
        u = np.where(good, p0 * inv_w, 1e6)
        v = np.where(good, p1 * inv_w, 1e6)
        return np.column_stack([u, v]), pw

    def solve_with_mask(inlier_idx: list[int]) -> Any:
        sel = np.array(inlier_idx, dtype=np.int64)
        k_n = len(sel)
        t_s = ts[sel]
        t_sq = 0.5 * GRAVITY_MPS2 * (t_s * t_s)
        Hs = H_all[sel]
        ups = up_all[sel]
        uv_s = uvs[sel]
        h00, h01, h02 = Hs[:, 0, 0], Hs[:, 0, 1], Hs[:, 0, 2]
        h10, h11, h12 = Hs[:, 1, 0], Hs[:, 1, 1], Hs[:, 1, 2]
        h20, h21, h22 = Hs[:, 2, 0], Hs[:, 2, 1], Hs[:, 2, 2]
        up0, up1, up2 = ups[:, 0], ups[:, 1], ups[:, 2]
        out_len = 2 * k_n + n_anc_rows

        def residuals(params: np.ndarray) -> np.ndarray:
            x0, y0, z0, vx, vy, vz = params
            x = x0 + vx * t_s
            y = y0 + vy * t_s
            z = z0 + vz * t_s - t_sq
            p0 = h00 * x + h01 * y + h02 + up0 * z
            p1 = h10 * x + h11 * y + h12 + up1 * z
            pw = h20 * x + h21 * y + h22 + up2 * z
            good = np.abs(pw) >= 1e-9
            inv_w = np.where(good, 1.0 / np.where(good, pw, 1.0), 0.0)
            res = np.empty(out_len, dtype=np.float64)
            res[0 : 2 * k_n : 2] = np.where(good, p0 * inv_w, 1e6) - uv_s[:, 0]
            res[1 : 2 * k_n : 2] = np.where(good, p1 * inv_w, 1e6) - uv_s[:, 1]
            pos = 2 * k_n
            for t_a, xy_a, z_a, w_xy, w_z in anchors:
                res[pos] = w_xy * ((x0 + vx * t_a) - float(xy_a[0]))
                res[pos + 1] = w_xy * ((y0 + vy * t_a) - float(xy_a[1]))
                pos += 2
                if z_a is not None:
                    res[pos] = w_z * ((z0 + vz * t_a - 0.5 * GRAVITY_MPS2 * t_a * t_a) - z_a)
                    pos += 1
            return res

        def jac(params: np.ndarray) -> np.ndarray:
            x0, y0, z0, vx, vy, vz = params
            x = x0 + vx * t_s
            y = y0 + vy * t_s
            z = z0 + vz * t_s - t_sq
            p0 = h00 * x + h01 * y + h02 + up0 * z
            p1 = h10 * x + h11 * y + h12 + up1 * z
            pw = h20 * x + h21 * y + h22 + up2 * z
            good = np.abs(pw) >= 1e-9
            inv_w = np.where(good, 1.0 / np.where(good, pw, 1.0), 0.0)
            u = p0 * inv_w
            v = p1 * inv_w
            du_dx = (h00 - u * h20) * inv_w
            du_dy = (h01 - u * h21) * inv_w
            du_dz = (up0 - u * up2) * inv_w
            dv_dx = (h10 - v * h20) * inv_w
            dv_dy = (h11 - v * h21) * inv_w
            dv_dz = (up1 - v * up2) * inv_w
            J = np.zeros((out_len, 6), dtype=np.float64)
            J[0 : 2 * k_n : 2, 0] = du_dx
            J[0 : 2 * k_n : 2, 1] = du_dy
            J[0 : 2 * k_n : 2, 2] = du_dz
            J[0 : 2 * k_n : 2, 3] = du_dx * t_s
            J[0 : 2 * k_n : 2, 4] = du_dy * t_s
            J[0 : 2 * k_n : 2, 5] = du_dz * t_s
            J[1 : 2 * k_n : 2, 0] = dv_dx
            J[1 : 2 * k_n : 2, 1] = dv_dy
            J[1 : 2 * k_n : 2, 2] = dv_dz
            J[1 : 2 * k_n : 2, 3] = dv_dx * t_s
            J[1 : 2 * k_n : 2, 4] = dv_dy * t_s
            J[1 : 2 * k_n : 2, 5] = dv_dz * t_s
            pos = 2 * k_n
            for t_a, _xy_a, z_a, w_xy, w_z in anchors:
                J[pos, 0] = w_xy
                J[pos, 3] = w_xy * t_a
                J[pos + 1, 1] = w_xy
                J[pos + 1, 4] = w_xy * t_a
                pos += 2
                if z_a is not None:
                    J[pos, 2] = w_z
                    J[pos, 5] = w_z * t_a
                    pos += 1
            return J

        return least_squares(residuals, init, jac=jac, loss="soft_l1", f_scale=3.0, bounds=(lo_b, hi_b), max_nfev=120)

    all_idx = list(range(len(leg)))
    all_sel = np.arange(len(leg), dtype=np.int64)
    sol = solve_with_mask(all_idx)
    x0, y0, z0, vx, vy, vz = sol.x
    pred_all, _ = _proj_batch(all_sel, sol.x)
    errs = np.hypot(pred_all[:, 0] - uvs[:, 0], pred_all[:, 1] - uvs[:, 1])
    inliers = [k for k in all_idx if errs[k] <= 10.0]
    if 5 <= len(inliers) < len(all_idx):
        sol = solve_with_mask(inliers)
        x0, y0, z0, vx, vy, vz = sol.x
        inl_sel = np.array(inliers, dtype=np.int64)
        pred_inl, _ = _proj_batch(inl_sel, sol.x)
        errs = np.hypot(pred_inl[:, 0] - uvs[inl_sel, 0], pred_inl[:, 1] - uvs[inl_sel, 1])

    med_err = float(np.median(errs)) if len(errs) else 999.0
    horiz_spd = float(np.hypot(vx, vy))
    xs = x0 + vx * ts
    ys = y0 + vy * ts
    zs = z0 + vz * ts - 0.5 * GRAVITY_MPS2 * ts * ts
    if med_err > 6.0 or horiz_spd > 16.5 or float(np.min(zs)) < -0.15 or float(np.max(zs)) > 7.2:
        return None
    # WallGuard: reject parabolas exiting the court envelope (prevents wall-bound y<=0.2m clamps)
    if (
        float(np.min(ys)) < 0.25
        or float(np.max(ys)) > size[1] - 0.25
        or float(np.min(xs)) < -0.4
        or float(np.max(xs)) > size[0] + 0.4
    ):
        return None
    if not anchors and (dur < 0.20 or float(np.max(zs)) < 2.60):
        return None

    def _has_player_near(fi_q: int, xy_q: np.ndarray, rad: float = 2.0) -> bool:
        for q in players_by_frame.get(fi_q, ()):
            if math.hypot(float(xy_q[0]) - float(q[7]), float(xy_q[1]) - float(q[8])) <= rad:
                return True
        return False

    # Reject parabola whose fitted endpoints diverge wildly from bracketing carries,
    # except B1_rescue on clean long gravity parabolas (dur>=0.60s, med_err<=3.2px, inliers>=12)
    # where the fitted endpoint lands directly on an on-court player or rim.
    p_start = np.array([x0, y0], dtype=np.float64)
    p_end = np.array([x0 + vx * dur, y0 + vy * dur], dtype=np.float64)
    if prev_carry is not None and 0 < (f_start - prev_carry[0]) / fps <= 0.45:
        dt_p = (f_start - prev_carry[0]) / fps
        if float(np.linalg.norm(p_start - prev_carry[1])) > 2.2 + 15.0 * dt_p:
            if dur >= 0.60 and med_err <= 3.2 and len(inliers) >= 12 and _has_player_near(f_start, p_start, 2.0):
                if evict_out is not None:
                    evict_out.add("prev")
            else:
                return None
    if next_carry is not None and 0 < (next_carry[0] - f_end) / fps <= 0.45:
        dt_n = (next_carry[0] - f_end) / fps
        if float(np.linalg.norm(p_end - next_carry[1])) > 2.2 + 15.0 * dt_n:
            d_end_rim = min(float(np.linalg.norm(p_end - r[:2])) for r in rims_3d)
            if (
                next_carry[3] is None
                and dur >= 0.60
                and med_err <= 3.2
                and len(inliers) >= 12
                and (d_end_rim <= 2.2 or _has_player_near(f_end, p_end, 2.2))
            ):
                if evict_out is not None:
                    evict_out.add("next")
            else:
                return None

    obs_map = {leg[k][0]: leg[k][1] for k in inliers}
    out: dict[int, tuple[np.ndarray, bool, float, float, float]] = {}
    for f in range(f_start, f_end + 1):
        t = (f - f_start) / fps
        X = float(np.clip(x0 + vx * t, 0.0, size[0]))
        Y = float(np.clip(y0 + vy * t, 0.0, size[1]))
        Z = float(np.clip(z0 + vz * t - 0.5 * GRAVITY_MPS2 * t * t, 0.1, MAX_BALL_Z_M))
        b_obs = obs_map.get(f)
        if b_obs is not None:
            ix, iy, cf = float(b_obs.pixels[0]), float(b_obs.pixels[1]), float(b_obs.confidence)
        else:
            cam_f = cameras.get(f) or leg_cams[0]
            uv_p = cam_f.project_3d(X, Y, Z)
            ix, iy, cf = float(uv_p[0]), float(uv_p[1]), 0.55
        out[f] = (np.array([X, Y], dtype=np.float64), f not in obs_map, ix, iy, cf)
        if z_out is not None:
            z_out[f] = Z
    if fit_info is not None:
        fit_info["med_err"] = med_err
        fit_info["inliers"] = len(inliers)
        fit_info["dur"] = dur
        fit_info["anchored"] = bool(anchors)
    return out


def smooth_non_ballistic_series(
    points_by_frame: dict[int, tuple[np.ndarray, bool, float, float, float]],
    ballistic_frames: set[int],
    size: np.ndarray,
    fps: float,
) -> None:
    """Apply zero-phase Gaussian smoothing and physical speed bounds within non-ballistic runs."""
    frames = sorted(f for f in points_by_frame if f not in ballistic_frames)
    if not frames:
        return
    max_step = max(3, int(round(0.10 * fps)))
    sigma = max(1.2, 2.0 * fps / 60.0)
    radius = max(2, int(round(4.0 * fps / 60.0)))

    runs: list[list[int]] = []
    for f in frames:
        if not runs or f - runs[-1][-1] > max_step:
            runs.append([f])
        else:
            runs[-1].append(f)

    def _gaussian_pass_vec(xy: np.ndarray, f_arr: np.ndarray, sig: float, rad: int) -> np.ndarray:
        n_r = len(f_arr)
        inv_2s2 = -0.5 / (sig * sig)
        max_df = rad * 2
        acc = xy.copy()
        w_sum = np.ones(n_r, dtype=np.float64)
        for d in range(1, min(rad, n_r - 1) + 1):
            df = f_arr[d:] - f_arr[:-d]
            ok = df <= max_df
            if not np.any(ok):
                continue
            w = np.where(ok, np.exp((df * df) * inv_2s2), 0.0)
            w_col = w[:, None]
            acc[:-d] += w_col * xy[d:]
            w_sum[:-d] += w
            acc[d:] += w_col * xy[:-d]
            w_sum[d:] += w
        return np.clip(acc / w_sum[:, None], 0.0, size)

    def _max_run_speed_vec(xy: np.ndarray, f_arr: np.ndarray) -> float:
        df = f_arr[1:] - f_arr[:-1]
        ok = (df > 0) & (df <= max_step)
        if not np.any(ok):
            return 0.0
        d_xy = xy[1:] - xy[:-1]
        sp = np.hypot(d_xy[ok, 0], d_xy[ok, 1]) * (fps / df[ok].astype(np.float64))
        return float(np.max(sp))

    for run in runs:
        if len(run) < 3:
            for f in run:
                points_by_frame.pop(f, None)
            continue
        f_arr = np.array(run, dtype=np.int64)
        xy = np.array([points_by_frame[f][0] for f in run], dtype=np.float64)
        if len(run) <= max(6, int(round(0.14 * fps))) and _max_run_speed_vec(xy, f_arr) > 22.0:
            for f in run:
                points_by_frame.pop(f, None)
            continue
        xy = _gaussian_pass_vec(xy, f_arr, sigma, radius)
        for _ in range(20):
            if _max_run_speed_vec(xy, f_arr) <= 16.5:
                break
            xy = _gaussian_pass_vec(xy, f_arr, sigma * 1.5, radius + 3)
        # Final hard 1-frame speed guard (21.0 m/s) + gentle pass to kill any clamp corner
        df_s = f_arr[1:] - f_arr[:-1]
        d_step = np.hypot(xy[1:, 0] - xy[:-1, 0], xy[1:, 1] - xy[:-1, 1])
        lim_s = (21.0 / fps) * df_s.astype(np.float64)
        clamped = False
        if np.any((df_s > 0) & (df_s <= max_step) & (d_step > lim_s) & (d_step > 1e-6)):
            sx_max, sy_max = float(size[0]), float(size[1])
            for k in range(len(run) - 1):
                df_k = int(df_s[k])
                if 0 < df_k <= max_step:
                    ax, ay = float(xy[k, 0]), float(xy[k, 1])
                    bx, by = float(xy[k + 1, 0]), float(xy[k + 1, 1])
                    d = math.hypot(bx - ax, by - ay)
                    lim = 21.0 * (df_k / fps)
                    if d > lim and d > 1e-6:
                        sc = lim / d
                        nx = ax + (bx - ax) * sc
                        ny = ay + (by - ay) * sc
                        xy[k + 1, 0] = 0.0 if nx < 0.0 else (sx_max if nx > sx_max else nx)
                        xy[k + 1, 1] = 0.0 if ny < 0.0 else (sy_max if ny > sy_max else ny)
                        clamped = True
        if clamped:
            xy = _gaussian_pass_vec(xy, f_arr, max(1.0, sigma * 0.8), max(2, radius - 1))
        for k, f in enumerate(run):
            _, est, ix, iy, cf = points_by_frame[f]
            points_by_frame[f] = (xy[k].copy(), est, ix, iy, cf)
