"""Unit & regression tests for tools/ball_3d_tracker.py (Stage 1 GOLD_FULL + 1b + Stage 3 hook).

Covers:
  - BallCamera 3D pinhole decomposition & ray projection consistency
  - B1: Two-tier depth-swap carrier guard (dt<=0.18s & 0.18<dt<=0.35s) + B1_rescue & boundary eviction
  - B2: Step 4b isolation from failed-leg z=1.65m fallbacks
  - B3: Confirmed prev_carry priority over SR_RIM (<=48 px) when >2.2 m from rim
  - B4: Multi-bounce leg chaining (prev_leg_end), WallGuard court bounds, and hspd<=16.5 preservation
  - B5: Safe carried-only single-cut Viterbi overlap (0.12s uncarried vs 0.55s carried, zero ping-pong)
  - Stage 1b: Boundary-tid fallback in carried_ball_gap (one/both tid=None, margin & distance gates)
  - Anti-stands invariance: reject_world_stationary_fps & filter_playing_volume prism/low-air/rim-dwell
  - Stage 3 Post-Stage-1 gap-only hook: dead-ball rejection, cross-team rejection, airborne-arc
    immutability, est=0 immutability, shot-edge immutability, velocity continuity, and smooth fill.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ball_3d_tracker as b3d  # noqa: E402

COURT_L = 28.65
COURT_W = 15.24
RIM_TO_BASELINE = 1.60
FW = 1280
FH = 720
FPS = 60.0
SIZE = np.array([COURT_L, COURT_W], dtype=np.float64)
RIMS_3D = [
    np.array([RIM_TO_BASELINE, COURT_W * 0.5, b3d.RIM_Z_M], dtype=np.float64),
    np.array([COURT_L - RIM_TO_BASELINE, COURT_W * 0.5, b3d.RIM_Z_M], dtype=np.float64),
]


def make_broadcast_homography(
    cam_pos: tuple[float, float, float] = (14.325, -14.5, 9.5),
    look_at: tuple[float, float, float] = (14.325, 7.62, 0.5),
    focal: float = 1150.0,
    fw: int = FW,
    fh: int = FH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an exact synthetic NBA broadcast pinhole camera and its floor homography H.

    World coordinates: (X, Y, Z) in meters, Z up; camera at negative Y looking toward +Y.
    Image coordinates: (ix, iy) in pixels, origin top-left, +y downward.
    Returns (H_floor_to_image, K, R, t).
    """
    c = np.array(cam_pos, dtype=np.float64)
    target = np.array(look_at, dtype=np.float64)
    z_cam = target - c
    z_cam /= np.linalg.norm(z_cam)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # points downward in image
    R = np.vstack([x_cam, y_cam, z_cam])
    t = -R @ c
    K = np.array(
        [[focal, 0.0, fw * 0.5], [0.0, focal, fh * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H, K, R, t


def make_camera(
    cam_pos: tuple[float, float, float] = (14.325, -14.5, 9.5),
    look_at: tuple[float, float, float] = (14.325, 7.62, 0.5),
    focal: float = 1150.0,
) -> tuple[b3d.BallCamera, np.ndarray]:
    """Create a synthetic calibrated BallCamera and its floor homography H."""
    H, _, _, _ = make_broadcast_homography(cam_pos=cam_pos, look_at=look_at, focal=focal)
    center = np.array([FW * 0.5, FH * 0.5], dtype=np.float64)
    cam = b3d.BallCamera(H, focal, center)
    return cam, H


def make_player_tuple(
    cam: b3d.BallCamera,
    tid: int,
    cx: float,
    cy: float,
    team: int = 1,
    height_m: float = 1.98,
    width_m: float = 0.65,
) -> tuple:
    """Create an on_court_tracks tuple projected through `cam` matching BVTRK001 layout."""
    foot = cam.project_3d(cx, cy, 0.0)
    head = cam.project_3d(cx, cy, height_m)
    bh = max(30.0, float(foot[1] - head[1]))
    bw = max(14.0, bh * (width_m / height_m))
    bx = float(foot[0] - 0.5 * bw)
    by = float(head[1])
    fx, fy = float(foot[0]), float(foot[1])
    return (int(tid), bx, by, bw, bh, fx, fy, float(cx), float(cy), 0.92, int(team), 120, 2)


def make_obs(uv: np.ndarray, conf: float = 0.80, warmth: float = 0.50, size_px: float = 14.0) -> b3d.BallObs:
    return b3d.BallObs(np.array([float(uv[0]), float(uv[1])], dtype=np.float64), size_px, conf, warmth)


def make_cand(
    fi: int,
    cam: b3d.BallCamera,
    uv: np.ndarray,
    *,
    is_carried: bool = False,
    carrier_tid: int | None = None,
    court_xy: np.ndarray | None = None,
    z_est: float = b3d.DEFAULT_BALL_Z_M,
    conf: float = 0.80,
    warmth: float = 0.50,
    overlaps_player: bool = False,
    is_rim_arc: bool = False,
) -> b3d._Cand:
    obs = make_obs(uv, conf=conf, warmth=warmth)
    floor, shift = cam.floor_ray(obs)
    r0 = cam.project_3d(*RIMS_3D[0])
    r1 = cam.project_3d(*RIMS_3D[1])
    d0 = float(np.linalg.norm(obs.pixels - r0))
    d1 = float(np.linalg.norm(obs.pixels - r1))
    if d0 <= d1:
        r_idx, r_dist, r_rel = 0, d0, obs.pixels - r0
    else:
        r_idx, r_dist, r_rel = 1, d1, obs.pixels - r1
    return b3d._Cand(
        fi=fi,
        obs=obs,
        floor_xy=floor,
        shift_xy=shift,
        court_xy=court_xy,
        z_est=z_est,
        z_lo=0.10,
        z_hi=6.50,
        is_carried=is_carried,
        carrier_tid=carrier_tid,
        overlaps_player=overlaps_player,
        rim_idx=r_idx,
        rim_dist_px=r_dist,
        rim_rel_px=r_rel,
        is_rim_arc=is_rim_arc,
    )


class TestBallCameraSanity(unittest.TestCase):
    def test_pinhole_projection_matches_ground_truth(self):
        H, K, R, t = make_broadcast_homography()
        center = np.array([FW * 0.5, FH * 0.5], dtype=np.float64)
        cam = b3d.BallCamera(H, 1150.0, center)
        for pt in [(5.0, 3.0, 0.0), (14.3, 7.6, 3.05), (22.0, 12.0, 4.8), (27.05, 7.62, 3.05)]:
            p3 = np.array(pt, dtype=np.float64)
            gt_h = K @ (R @ p3 + t)
            gt_uv = gt_h[:2] / gt_h[2]
            pred_uv = cam.project_3d(*pt)
            self.assertLess(float(np.linalg.norm(pred_uv - gt_uv)), 1e-3)


class TestStage1BallisticAndDepthGuard(unittest.TestCase):
    def test_b1_two_tier_depth_swap_carrier_guard_demotes_bystander_hijack(self):
        """B1: Rising near-side 3PT shot crossing far-side bystander ray is demoted to airborne."""
        cam, H = make_camera(cam_pos=(14.325, -14.5, 9.5), look_at=(20.0, 7.62, 1.0))
        # Near-side shooter at (19.5, 4.5); bystander stands ~6m behind along the rising shot ray
        shooter_xy = np.array([19.5, 4.5], dtype=np.float64)

        # Clean 3PT parabola from near-side shooter (19.5, 4.5, 2.3) -> right rim (27.05, 7.62, 3.05)
        dur_s = 1.0
        f_rel = 20
        f_end = f_rel + int(round(dur_s * FPS))
        x0, y0, z0 = 19.5, 4.5, 2.3
        x1, y1, z1 = RIMS_3D[1][0], RIMS_3D[1][1], RIMS_3D[1][2]
        vx = (x1 - x0) / dur_s
        vy = (y1 - y0) / dur_s
        vz = (z1 - z0 + 0.5 * b3d.GRAVITY_MPS2 * dur_s * dur_s) / dur_s

        # Put far-side bystander directly on the rising f=24 ray at z=0.6m (~6m behind shooter!)
        t_cross = 4.0 / FPS
        uv_f24 = cam.project_3d(
            x0 + vx * t_cross, y0 + vy * t_cross, z0 + vz * t_cross - 0.5 * b3d.GRAVITY_MPS2 * t_cross**2
        )
        byst_xy = cam.point_at_height(make_obs(uv_f24), 0.60)
        byst_xy = np.clip(byst_xy, [1.0, 1.0], SIZE - 1.0)
        self.assertGreater(float(np.linalg.norm(byst_xy - shooter_xy)), 5.0)

        fwd_h_map = {f: H for f in range(0, f_end + 25)}
        tracks = {}
        ball_raw = {}
        for f in range(0, f_end + 20):
            p_shoot = make_player_tuple(cam, 10, shooter_xy[0], shooter_xy[1], team=1)
            p_byst = make_player_tuple(cam, 20, byst_xy[0], byst_xy[1], team=2)
            tracks[f] = [p_shoot, p_byst]

        for f in range(0, f_rel):
            z_h = 1.2 + 1.0 * (f / float(f_rel))
            uv = cam.project_3d(shooter_xy[0], shooter_xy[1], z_h)
            ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]
        for f in range(f_rel, f_end + 1):
            t = (f - f_rel) / FPS
            uv = cam.project_3d(x0 + vx * t, y0 + vy * t, z0 + vz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]

        # Verify naive match_carrier DOES hijack f=24 onto bystander tid=20!
        hijack_xy, _, hijack_tid = cam.match_carrier(
            make_obs(uv_f24), tracks[f_rel + 4], prev_xy=shooter_xy, prev_tid=10
        )
        self.assertIsNotNone(hijack_xy, "Test setup should trigger naive depth-crossing hijack")
        self.assertEqual(hijack_tid, 20)

        balls_out, stats = b3d.solve_clip_balls(
            shots=[(0, f_end + 15)],
            ball_raw=ball_raw,
            fwd_h_map=fwd_h_map,
            all_frame_tracks=tracks,
            fw=FW,
            fh=FH,
            fps=FPS,
            court_l=COURT_L,
            court_w=COURT_W,
        )
        bmap = {r[0]: (r[1], r[2]) for r in balls_out}
        # Arc should be solved cleanly with zero hijack jump toward bystander!
        self.assertGreaterEqual(stats["ballistic"], 50)
        self.assertIn(f_rel + 4, bmap)
        gt_f24_xy = np.array([x0 + vx * t_cross, y0 + vy * t_cross])
        err_f24 = float(np.linalg.norm(np.array(bmap[f_rel + 4]) - gt_f24_xy))
        self.assertLess(err_f24, 0.8, f"Expected true shot arc near shooter, got err={err_f24:.2f}m")

    def test_b1_tier2_window_preserves_fast_pass_but_blocks_staircase_jump(self):
        """B1 Tier 2 (0.18 < dt <= 0.35s): allows 5.5m fast pass, blocks >8.5m depth-crossing jump."""
        cam, H = make_camera(cam_pos=(14.325, -14.5, 9.5), look_at=(16.0, 7.62, 1.0))
        fwd_h_map = {f: H for f in range(0, 70)}

        # Scenario A: legitimate 5.5m fast pass (10.0 -> 15.5) over dt=0.267s (<= 2.20 + 24*0.267 = 8.60m)
        tracks_pass = {}
        ball_pass = {}
        for f in range(0, 65):
            tracks_pass[f] = [
                make_player_tuple(cam, 10, 10.0, 7.5, team=1),
                make_player_tuple(cam, 11, 15.5, 7.5, team=1),
            ]
        for f in range(0, 16, 2):  # 8 carried obs on passer (last f=14)
            uv = cam.project_3d(10.0, 7.5, 1.15)
            ball_pass[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]
        for f in range(30, 56, 2):  # 13 obs on receiver (dt=16/60=0.267s)
            uv = cam.project_3d(15.5, 7.5, 1.15)
            ball_pass[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]

        out_pass, st_pass = b3d.solve_clip_balls(
            [(0, 60)], ball_pass, fwd_h_map, tracks_pass, FW, FH, FPS, COURT_L, COURT_W
        )
        # All 8 passer + 13 receiver frames must stay carried (not demoted by Tier 2)
        self.assertEqual(st_pass["carried"], 21)
        bmap_p = {r[0]: (r[1], r[2]) for r in out_pass}
        self.assertIn(40, bmap_p)
        self.assertLess(math.hypot(bmap_p[40][0] - 15.5, bmap_p[40][1] - 7.5), 0.25)

        # Scenario B: rising ball from near-side shooter (15.0, 2.5) stays airborne for f=16..28,
        # then at f=30 (dt=16/60=0.267s) its 2D ray crosses a far-side bystander ~10m behind (>8.60m).
        # Viterbi keeps the continuous pixel track, and Tier 2 guard demotes f=30 back to airborne!
        shooter_xy = np.array([15.0, 2.5], dtype=np.float64)
        # Compute continuous rising ray from f=14 (z=2.2m) up to f=30 (z=4.2m)
        uv_f30 = cam.project_3d(15.2, 2.8, 4.2)
        byst_xy = cam.point_at_height(make_obs(uv_f30), 0.70)
        byst_xy = np.clip(byst_xy, [1.0, 1.0], SIZE - 1.0)
        d_byst = float(np.linalg.norm(byst_xy - shooter_xy))
        self.assertGreater(d_byst, 9.0, f"Bystander must exceed Tier-2 limit 8.6m, got {d_byst:.2f}m")

        tracks_jump = {
            f: [
                make_player_tuple(cam, 10, shooter_xy[0], shooter_xy[1], team=1),
                make_player_tuple(cam, 20, byst_xy[0], byst_xy[1], team=2),
            ]
            for f in range(0, 65)
        }
        ball_jump = {}
        for f in range(0, 16, 2):  # 8 carried obs on shooter
            z_h = 1.2 + 0.9 * (f / 14.0)
            uv = cam.project_3d(shooter_xy[0], shooter_xy[1], z_h)
            ball_jump[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]
        for f in range(16, 32, 2):  # smooth rising arc through f=30
            a = (f - 14) / 16.0
            uv = cam.project_3d(15.0 + 0.2 * a, 2.5 + 0.3 * a, 2.55 + 1.65 * a)
            ball_jump[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]

        # Verify naive match_carrier WOULD hijack f=30 onto bystander tid=20 and Viterbi DOES select f=30
        h_xy, _, h_tid = cam.match_carrier(make_obs(uv_f30), tracks_jump[30], prev_xy=shooter_xy, prev_tid=10)
        self.assertIsNotNone(h_xy)
        self.assertEqual(h_tid, 20)
        chosen_j = b3d.choose_ball_in_shot(
            ball_jump, 0, 60, FPS, set(fwd_h_map.keys()), fwd_h_map, tracks_jump, FW, FH, COURT_L, COURT_W
        )
        self.assertIn(30, {f for f, _ in chosen_j}, "Viterbi must keep f=30 so Tier-2 guard is exercised")

        _, st_jump = b3d.solve_clip_balls(
            [(0, 60)], ball_jump, fwd_h_map, tracks_jump, FW, FH, FPS, COURT_L, COURT_W
        )
        self.assertEqual(st_jump["carried"], 8, "Bystander hijack at dt=0.267s must be demoted by Tier-2 guard")

    def test_b1_rescue_and_eviction_on_clean_long_parabola(self):
        """B1_rescue: Clean long parabola (dur>=0.60s, med_err<=3.2px, inliers>=12) rescues over poisoned prev_c."""
        cam, _ = make_camera()
        dur_s = 0.80
        f0 = 100
        n_pts = int(round(dur_s * FPS)) + 1
        x0, y0, z0 = 18.0, 10.5, 2.3
        x1, y1, z1 = RIMS_3D[1][0], RIMS_3D[1][1], RIMS_3D[1][2]
        vx = (x1 - x0) / dur_s
        vy = (y1 - y0) / dur_s
        vz = (z1 - z0 + 0.5 * b3d.GRAVITY_MPS2 * dur_s * dur_s) / dur_s

        leg = []
        cams = {}
        for k in range(0, n_pts, 2):  # 25 observations >= 12 inliers
            f = f0 + k
            t = k / FPS
            uv = cam.project_3d(x0 + vx * t, y0 + vy * t, z0 + vz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            leg.append((f, make_obs(uv)))
            cams[f] = cam
        for f in range(f0, f0 + n_pts):
            cams[f] = cam

        # Poisoned prev_carry 5.5m away (bystander hijack), while real shooter stands at (18.2, 10.3)
        poison_prev = (f0 - 2, np.array([21.5, 4.5], dtype=np.float64), 1.8, 99)
        tracks_with_shooter = {f0: [make_player_tuple(cam, 10, 18.2, 10.3, team=1)]}
        tracks_empty = {f0: []}

        # 1. With real shooter within 2.0m of p_start -> RESCUED & evict_out contains "prev"
        evict = set()
        z_out = {}
        fitted = b3d.fit_ballistic_leg(
            leg, cams, RIMS_3D, poison_prev, None, tracks_with_shooter, FPS, SIZE,
            evict_out=evict, z_out=z_out,
        )
        self.assertIsNotNone(fitted)
        self.assertIn("prev", evict)
        self.assertLess(float(np.linalg.norm(fitted[f0][0] - np.array([x0, y0]))), 1.5)
        self.assertIn(f0, z_out)

        # 2. Without any on-court player near p_start -> MUST REJECT
        evict2 = set()
        fitted_no_player = b3d.fit_ballistic_leg(
            leg, cams, RIMS_3D, poison_prev, None, tracks_empty, FPS, SIZE,
            evict_out=evict2,
        )
        self.assertIsNone(fitted_no_player)
        self.assertEqual(evict2, set())

        # 3. Poisoned next_carry with tid=None landing near rim -> RESCUED & evict_out contains "next"
        f_end = leg[-1][0]
        poison_next_none = (f_end + 2, np.array([21.0, 2.0], dtype=np.float64), 1.5, None)
        evict3 = set()
        fitted_next = b3d.fit_ballistic_leg(
            leg, cams, RIMS_3D, None, poison_next_none, tracks_with_shooter, FPS, SIZE,
            evict_out=evict3,
        )
        self.assertIsNotNone(fitted_next)
        self.assertIn("next", evict3)

        # 4. Contradicted CONFIRMED next_carry (tid != None) -> MUST NOT RESCUE
        poison_next_confirmed = (f_end + 2, np.array([21.0, 2.0], dtype=np.float64), 1.5, 77)
        fitted_next_conf = b3d.fit_ballistic_leg(
            leg, cams, RIMS_3D, None, poison_next_confirmed, tracks_with_shooter, FPS, SIZE,
        )
        self.assertIsNone(fitted_next_conf)

    def test_b3_confirmed_prev_carry_beats_sr_rim_when_away_from_rim(self):
        """B3: Confirmed prev_carry (>2.2m from rim, dt<=0.18s) takes priority over SR_RIM (<=48px)."""
        cam, _ = make_camera(cam_pos=(14.325, -14.5, 9.5), look_at=(24.0, 7.62, 1.5))
        # Find a 3D release point (x0, y0, 2.2) > 3.5m from right rim whose 2D projection lies <= 30px from right rim!
        rim = RIMS_3D[1]
        rim_uv = cam.project_3d(*rim)
        p_start_22 = cam.point_at_height(make_obs(rim_uv + np.array([12.0, 8.0])), 2.2)
        dist_to_rim = float(np.linalg.norm(p_start_22 - rim[:2]))
        self.assertGreater(dist_to_rim, 2.5, "Release ray at z=2.2m should be >2.5m closer to camera than rim")

        dur_s = 0.55
        f0 = 50
        n_pts = int(round(dur_s * FPS)) + 1
        x0, y0, z0 = float(p_start_22[0]), float(p_start_22[1]), 2.2
        x1, y1, z1 = 23.0, 9.0, 2.0
        vx = (x1 - x0) / dur_s
        vy = (y1 - y0) / dur_s
        vz = (z1 - z0 + 0.5 * b3d.GRAVITY_MPS2 * dur_s * dur_s) / dur_s

        leg = []
        cams = {}
        for k in range(0, n_pts, 2):
            f = f0 + k
            t = k / FPS
            uv = cam.project_3d(x0 + vx * t, y0 + vy * t, z0 + vz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            leg.append((f, make_obs(uv)))
            cams[f] = cam
        for f in range(f0, f0 + n_pts):
            cams[f] = cam

        # Verify leg[0] is within 48 px of the right rim in 2D
        d_sr = float(np.linalg.norm(leg[0][1].pixels - rim_uv))
        self.assertLess(d_sr, 48.0)

        prev_carry = (f0 - 2, np.array([x0, y0], dtype=np.float64), 2.1, 42)
        next_carry = (leg[-1][0] + 2, np.array([x1, y1], dtype=np.float64), 2.0, 43)

        fitted = b3d.fit_ballistic_leg(leg, cams, RIMS_3D, prev_carry, next_carry, {}, FPS, SIZE)
        self.assertIsNotNone(fitted, "B3 should let confirmed prev_carry beat SR_RIM and fit cleanly")
        err_start = float(np.linalg.norm(fitted[f0][0] - np.array([x0, y0])))
        self.assertLess(err_start, 0.8, f"Expected start near prev_carry, got err={err_start:.2f}m")

    def test_b4_chain_legs_and_wall_guard_and_hspd_cap(self):
        """B4: Chained multi-bounce anchor, WallGuard rejection, and intact hspd<=16.5 cap."""
        cam, _ = make_camera()
        f0 = 100
        dur_s = 0.45
        n_pts = int(round(dur_s * FPS)) + 1

        # 1. B4_chain: 2nd leg starts at prev_leg_end=(26.0, 8.2, z=3.1) and bounces to (22.5, 9.5, z=1.8)
        x0, y0, z0 = 26.0, 8.2, 3.1
        x1, y1, z1 = 22.5, 9.5, 1.8
        vx, vy = (x1 - x0) / dur_s, (y1 - y0) / dur_s
        vz = (z1 - z0 + 0.5 * b3d.GRAVITY_MPS2 * dur_s * dur_s) / dur_s
        leg = []
        cams = {f: cam for f in range(f0, f0 + n_pts)}
        for k in range(0, n_pts, 2):
            t = k / FPS
            uv = cam.project_3d(x0 + vx * t, y0 + vy * t, z0 + vz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            leg.append((f0 + k, make_obs(uv)))

        z_out = {}
        fitted = b3d.fit_ballistic_leg(
            leg, cams, RIMS_3D, None, None, {}, FPS, SIZE,
            prev_leg_end=(np.array([x0, y0], dtype=np.float64), z0),
            z_out=z_out,
        )
        self.assertIsNotNone(fitted)
        self.assertLess(float(np.linalg.norm(fitted[f0][0] - np.array([x0, y0]))), 0.5)
        self.assertLess(abs(z_out[f0] - z0), 0.5)

        # 2. WallGuard: parabola exiting y < 0.25m (heading into far sideline wall y=0.05m) MUST be rejected
        wx0, wy0, wz0 = 18.0, 1.5, 2.2
        wx1, wy1, wz1 = 18.5, 0.05, 1.8
        wvx, wvy = (wx1 - wx0) / dur_s, (wy1 - wy0) / dur_s
        wvz = (wz1 - wz0 + 0.5 * b3d.GRAVITY_MPS2 * dur_s * dur_s) / dur_s
        wall_leg = []
        for k in range(0, n_pts, 2):
            t = k / FPS
            uv = cam.project_3d(wx0 + wvx * t, wy0 + wvy * t, wz0 + wvz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            wall_leg.append((f0 + k, make_obs(uv)))
        wall_prev = (f0 - 1, np.array([wx0, wy0], dtype=np.float64), 2.2, 10)
        wall_next = (wall_leg[-1][0] + 1, np.array([wx1, wy1], dtype=np.float64), 1.8, 11)
        self.assertIsNone(
            b3d.fit_ballistic_leg(wall_leg, cams, RIMS_3D, wall_prev, wall_next, {}, FPS, SIZE),
            "WallGuard must reject parabolas with min(ys) < 0.25m",
        )

        # 3. hspd <= 16.5 strictly untouched: 19.0 m/s fast horizontal pass must remain rejected
        hx0, hy0, hz0 = 5.0, 7.6, 2.0
        hx1, hy1, hz1 = 5.0 + 19.0 * dur_s, 7.6, 2.0
        hvx = 19.0
        hvz = 0.5 * b3d.GRAVITY_MPS2 * dur_s
        fast_leg = []
        for k in range(0, n_pts, 2):
            t = k / FPS
            uv = cam.project_3d(hx0 + hvx * t, hy0, hz0 + hvz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            fast_leg.append((f0 + k, make_obs(uv)))
        fast_prev = (f0 - 1, np.array([hx0, hy0], dtype=np.float64), 2.0, 10)
        fast_next = (fast_leg[-1][0] + 1, np.array([hx1, hy1], dtype=np.float64), 2.0, 11)
        self.assertIsNone(
            b3d.fit_ballistic_leg(fast_leg, cams, RIMS_3D, fast_prev, fast_next, {}, FPS, SIZE),
            "hspd <= 16.5 cap must remain strictly untouched",
        )

    def test_b2_step4b_isolation_from_failed_leg_z165_fallback(self):
        """B2: Failed trailing leg z=1.65m fallback must NOT nuke an adjacent FIT_OK shot arc."""
        cam, H = make_camera(cam_pos=(14.325, -14.5, 9.5), look_at=(22.0, 7.62, 1.0))
        # Build shot: carry (0..18) -> FIT_OK shot arc (20..76) -> tiny 5-frame fast rim bounce (76..80)
        # that fails hspd>16.5 and falls back to z=1.65m with large parallax offset from the rim!
        f_rel, f_rim = 20, 76
        dur_s = (f_rim - f_rel) / FPS
        x0, y0, z0 = 20.0, 9.5, 2.2
        x1, y1, z1 = RIMS_3D[1][0], RIMS_3D[1][1], RIMS_3D[1][2]
        vx, vy = (x1 - x0) / dur_s, (y1 - y0) / dur_s
        vz = (z1 - z0 + 0.5 * b3d.GRAVITY_MPS2 * dur_s * dur_s) / dur_s

        fwd_h_map = {f: H for f in range(0, 110)}
        tracks = {f: [make_player_tuple(cam, 10, x0, y0, team=1)] for f in range(0, 110)}
        ball_raw = {}

        # Shooter carry frames 0..18
        for f in range(0, f_rel, 2):
            uv = cam.project_3d(x0, y0, 1.3 + 0.9 * (f / float(f_rel)))
            ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]
        # Clean shot arc frames 20..76 (hits right rim at f=76)
        for f in range(f_rel, f_rim + 1, 2):
            t = (f - f_rel) / FPS
            uv = cam.project_3d(x0 + vx * t, y0 + vy * t, z0 + vz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.85, 0.55)]
        # Sharp high-speed bounce off rim (f=78..86) shooting left at 22 m/s (fails hspd>16.5 -> z=1.65 fallback!)
        # Keep iy > 0.28*fh so it enters the z=1.65 fallback!
        for k, f in enumerate(range(f_rim + 2, f_rim + 10, 2), 1):
            t = (f - f_rim) / FPS
            # Physically at z=2.9m moving very fast (-22 m/s X) -> projects at z=1.65m ~4m shifted in Y!
            uv = cam.project_3d(x1 - 22.0 * t, y1 - 3.0 * t, max(1.8, 3.05 - 0.5 * 9.81 * t * t))
            if uv[1] > 0.28 * FH:
                ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.80, 0.50)]

        balls_out, stats = b3d.solve_clip_balls(
            shots=[(0, 105)],
            ball_raw=ball_raw,
            fwd_h_map=fwd_h_map,
            all_frame_tracks=tracks,
            fw=FW,
            fh=FH,
            fps=FPS,
            court_l=COURT_L,
            court_w=COURT_W,
        )
        bmap = {r[0]: r for r in balls_out}
        solved_arc = sum(1 for f in range(f_rel, f_rim + 1) if f in bmap)
        self.assertGreaterEqual(solved_arc, 50, f"FIT_OK ballistic arc was nuked! solved={solved_arc}")
        self.assertGreaterEqual(stats["ballistic"], 50)


class TestStage1ViterbiOverlapAndStage1b(unittest.TestCase):
    def test_b5_carried_only_single_cut_viterbi_overlap(self):
        """B5: Carried tracklets allow <=0.55s single-cut overlap; uncarried stay capped at 0.12s."""
        cam, _ = make_camera()

        # 1. Strongly carried T_j [0..36] (19 carried pts) & T_i [18..64] (24 carried pts):
        #    overlap = 18 frames (0.30s in (0.12s, 0.55s]), ext = 28 frames (0.47s >= 0.22s).
        cands_car: dict[int, list[b3d._Cand]] = {}
        for f in range(0, 37, 2):
            xy_a = np.array([10.0 + 0.02 * f, 7.0], dtype=np.float64)
            uv_a = cam.project_3d(xy_a[0], xy_a[1], 1.2)
            cands_car.setdefault(f, []).append(
                make_cand(f, cam, uv_a, is_carried=True, carrier_tid=1, court_xy=xy_a, z_est=1.2, conf=0.80)
            )
        for f in range(18, 65, 2):
            # Offset by 45 px (~0.9m) so _build_tracklets keeps them as 2 separate tracklets,
            # while remaining physically reachable in Viterbi!
            xy_b = np.array([10.0 + 0.02 * f + 0.9, 7.6], dtype=np.float64)
            uv_b = cam.project_3d(xy_b[0], xy_b[1], 1.2)
            cands_car.setdefault(f, []).append(
                make_cand(f, cam, uv_b, is_carried=True, carrier_tid=2, court_xy=xy_b, z_est=1.2, conf=0.85)
            )

        chosen_car = b3d.select_ball_viterbi(cands_car, fps=FPS, fh=FH)
        chosen_fs = [f for f, _ in chosen_car]
        self.assertIn(0, chosen_fs)
        self.assertIn(64, chosen_fs)
        # Verify single-cut (zero ping-pong): tracklet membership transitions at most ONCE
        sources = []
        for f, obs in chosen_car:
            if 18 <= f <= 36:
                xy_a = np.array([10.0 + 0.02 * f, 7.0])
                xy_b = np.array([10.0 + 0.02 * f + 0.9, 7.6])
                da = float(np.linalg.norm(obs.pixels - cam.project_3d(xy_a[0], xy_a[1], 1.2)))
                db = float(np.linalg.norm(obs.pixels - cam.project_3d(xy_b[0], xy_b[1], 1.2)))
                sources.append(0 if da < db else 1)
        switches = sum(1 for a, b in zip(sources, sources[1:]) if a != b)
        self.assertLessEqual(switches, 1, f"Single-cut reconstruction must never ping-pong: {sources}")

        # 2. Uncarried tracklets with the exact same 0.30s overlap MUST NOT be linked (>0.12s cap!)
        cands_air: dict[int, list[b3d._Cand]] = {}
        for f in range(0, 37, 2):
            xy_a = np.array([10.0 + 0.02 * f, 7.0], dtype=np.float64)
            uv_a = cam.project_3d(xy_a[0], xy_a[1], 1.2)
            cands_air.setdefault(f, []).append(
                make_cand(f, cam, uv_a, is_carried=False, carrier_tid=None, court_xy=xy_a, z_est=1.2, conf=0.80)
            )
        for f in range(18, 65, 2):
            xy_b = np.array([10.0 + 0.02 * f + 0.9, 7.6], dtype=np.float64)
            uv_b = cam.project_3d(xy_b[0], xy_b[1], 1.2)
            cands_air.setdefault(f, []).append(
                make_cand(f, cam, uv_b, is_carried=False, carrier_tid=None, court_xy=xy_b, z_est=1.2, conf=0.85)
            )
        chosen_air = b3d.select_ball_viterbi(cands_air, fps=FPS, fh=FH)
        air_fs = {f for f, _ in chosen_air}
        # Cannot contain BOTH f=0 (only in T_j) AND f=64 (only in T_i) because overlap=0.30s > 0.12s!
        self.assertFalse(0 in air_fs and 64 in air_fs, "Uncarried tracklets must keep 0.12s overlap cap")

    def test_stage1b_boundary_tid_fallback(self):
        """Stage 1b: carried_ball_gap resolves tid=None on one or both ends under strict safety gates."""
        cam, _ = make_camera()
        # Stationary hold: 2.2s (132 frames <= 3.60s, disp = 1.0m <= 2.40m)
        tracks = {}
        for f in range(0, 140):
            x = 12.0 + 1.0 * (f / 132.0)
            y = 7.5
            p_main = make_player_tuple(cam, 42, x, y, team=1)
            p_other = make_player_tuple(cam, 99, x + 2.0, y, team=2)  # margin = 2.0m >= 0.50m
            tracks[f] = [p_main, p_other]

        start_xy = np.array([12.4, 7.7], dtype=np.float64)  # d=0.45m <= 0.85m
        end_xy = np.array([13.3, 7.8], dtype=np.float64)    # d=0.42m <= 0.85m

        # 1. One end tid=None, other end confirmed 42 -> fills 131 interior frames
        pts1 = b3d.carried_ball_gap((0, start_xy, None, 42), (132, end_xy, None, None), tracks, FPS)
        self.assertEqual(len(pts1), 131)

        # 2. Both ends tid=None with clear margin >= 0.50m -> fills 131 interior frames
        pts2 = b3d.carried_ball_gap((0, start_xy, None, None), (132, end_xy, None, None), tracks, FPS)
        self.assertEqual(len(pts2), 131)

        # 3. Both ends tid=None, ambiguous 2nd player within margin < 0.50m on BOTH ends -> REJECTED
        tracks_ambig = {}
        for f in range(0, 140):
            x = 12.0 + 1.0 * (f / 132.0)
            tracks_ambig[f] = [
                make_player_tuple(cam, 42, x, 7.5, team=1),
                make_player_tuple(cam, 99, x + 0.55, 7.5, team=2),
            ]
        # start=(12.2, 7.5) -> d42=0.20, d99=0.35 -> margin=0.15 < 0.50!
        pts_ambig = b3d.carried_ball_gap(
            (0, np.array([12.2, 7.5]), None, None),
            (132, np.array([13.2, 7.5]), None, None),
            tracks_ambig,
            FPS,
        )
        self.assertEqual(len(pts_ambig), 0)

        # 4. Out-of-range (> 0.85m) -> REJECTED
        pts_far = b3d.carried_ball_gap(
            (0, np.array([12.0, 8.5]), None, None),  # d=1.0m > 0.85m
            (132, end_xy, None, 42),
            tracks,
            FPS,
        )
        self.assertEqual(len(pts_far), 0)

        # 5. Moving displacement > 2.40m over > 1.40s -> REJECTED
        tracks_fast = {}
        for f in range(0, 140):
            tracks_fast[f] = [make_player_tuple(cam, 42, 10.0 + 4.0 * (f / 132.0), 7.5, team=1)]
        pts_disp = b3d.carried_ball_gap(
            (0, np.array([10.1, 7.5]), None, None),
            (132, np.array([14.1, 7.5]), None, 42),
            tracks_fast,
            FPS,
        )
        self.assertEqual(len(pts_disp), 0)


class TestAntiStandsInvariance(unittest.TestCase):
    def test_stationary_stands_and_low_air_and_rim_dwell_rejected(self):
        """Strictly untouched anti-stands filters still reject crowd heads, low-stands & rim dwell."""
        cam, _ = make_camera()

        # 1. Stationary spectator head deep in stands (floor_y = -4.0m) over 0.6s -> reject_world_stationary_fps
        uv_crowd = cam.project_3d(14.0, -4.0, 0.0)
        cands_stat = {
            f: [make_cand(f, cam, uv_crowd, is_carried=False, conf=0.80, warmth=0.45)]
            for f in range(0, 40, 2)
        }
        kept_stat = b3d.reject_world_stationary_fps(cands_stat, fps=FPS, court_l=COURT_L, court_w=COURT_W)
        self.assertEqual(len(kept_stat), 0, "Stationary stands spectator must be rejected")

        # 2. Low airborne stands FP (iy > 0.36*fh, floor_y = -2.5m, no nearby player) -> filter_playing_volume
        # Find a low-ish pixel whose floor_y is < -1.5m (e.g. near far baseline outside court)
        cam_low, _ = make_camera(cam_pos=(14.325, -18.0, 5.5), look_at=(14.325, 2.0, 0.0), focal=900.0)
        uv_low_stands = cam_low.project_3d(14.3, -2.5, 0.0)
        self.assertGreater(uv_low_stands[1], 0.36 * FH)
        c_low = make_cand(10, cam_low, uv_low_stands, is_carried=False, conf=0.70)
        kept_low = b3d.filter_playing_volume(
            {10: [c_low]}, {10: [make_player_tuple(cam_low, 1, 14.0, 8.0)]}, fh=FH, fps=FPS,
            court_l=COURT_L, court_w=COURT_W,
        )
        self.assertEqual(len(kept_low), 0, "Low airborne stands FP must be rejected by filter_playing_volume")

        # 3. Motionless rim-bracket FP within 18px of 3D rim for > 0.35s -> filter_playing_volume
        uv_rim = cam.project_3d(*RIMS_3D[1]) + np.array([4.0, -3.0])
        cands_rim = {
            f: [make_cand(f, cam, uv_rim, is_carried=False, conf=0.75)]
            for f in range(0, 36, 2)
        }
        kept_rim = b3d.filter_playing_volume(cands_rim, {}, fh=FH, fps=FPS, court_l=COURT_L, court_w=COURT_W)
        self.assertEqual(len(kept_rim), 0, "Motionless rim dwell FP must be rejected")


class TestPostStage1PossessionGapHook(unittest.TestCase):
    def _build_bracketed_gap_scene(
        self,
        *,
        entry_team: int = 1,
        exit_team: int = 1,
        carrier_team: int = 1,
        player_speed_mps: float = 2.5,
        id_switch: bool = True,
        prob_val: float = 0.80,
        teleport_mid_gap: bool = False,
        attach_ballistic_endpoint: bool = False,
    ):
        """Construct shot_points + tracks + carrier_probs for a 0.80s bracketed mid-shot gap."""
        cam, _ = make_camera()
        fa, fb = 40, 88  # 48 frames = 0.80s in [0.25s, 3.60s]
        mid = 64

        tracks = {}
        carrier_probs = {}
        for f in range(0, 130):
            dx = player_speed_mps * (f / FPS)
            x_c = 10.0 + dx
            y_c = 7.5
            tid_c = 10 if (not id_switch or f < mid) else 11
            if teleport_mid_gap and f >= mid:
                p_main = make_player_tuple(cam, 10, x_c, y_c, team=entry_team)
                p_far = make_player_tuple(cam, 12, x_c + 4.5, y_c, team=entry_team)
                tracks[f] = [p_main, p_far]
                carrier_probs[f] = {10: 0.10, 12: prob_val}
            else:
                # Place carrier and an opponent moving at the same speed so mean_player_speed == player_speed_mps
                p_c = make_player_tuple(cam, tid_c, x_c, y_c, team=carrier_team if fa < f < fb else (entry_team if f <= fa else exit_team))
                p_opp = make_player_tuple(cam, 50, x_c + 2.5, y_c - 2.0, team=2 if entry_team == 1 else 1)
                tracks[f] = [p_c, p_opp]
                carrier_probs[f] = {tid_c: prob_val, 50: max(0.0, 1.0 - prob_val)}

        # Bracket shot_points: visual frames [20..40] and [88..110], with gap (40..88)
        shot_points = {}
        carrier_by_frame = {}
        z_by_frame = {}
        for f in list(range(20, fa + 1)) + list(range(fb, 111)):
            q0 = tracks[f][0]
            pt = np.array([q0[7] + 0.15, q0[8] - 0.10], dtype=np.float64)
            uv = cam.project_3d(pt[0], pt[1], 1.2)
            shot_points[f] = (pt, False, float(uv[0]), float(uv[1]), 0.85)
            carrier_by_frame[f] = int(q0[0])
            z_by_frame[f] = 1.2

        ballistic_frames = {fa} if attach_ballistic_endpoint else set()
        return cam, fa, fb, shot_points, ballistic_frames, carrier_by_frame, z_by_frame, tracks, carrier_probs

    def test_valid_live_gap_fills_smoothly_and_preserves_est0(self):
        cam, fa, fb, shot_points, bal_f, car_f, z_f, tracks, probs = self._build_bracketed_gap_scene(
            entry_team=1, exit_team=1, carrier_team=1, player_speed_mps=2.5, id_switch=True, prob_val=0.80
        )
        orig_est0 = {f: (v[0].copy(), v[1], v[2], v[3], v[4]) for f, v in shot_points.items()}

        n_filled = b3d._fill_post_stage1_possession_gaps(
            shot_points=shot_points,
            ballistic_frames=bal_f,
            carrier_by_frame=car_f,
            z_by_frame=z_f,
            all_frame_tracks=tracks,
            carrier_probs_by_frame=probs,
            get_cam=lambda _f: cam,
            fw=FW,
            fh=FH,
            fps=FPS,
            size=SIZE,
            prob_thr=0.58,
        )
        self.assertEqual(n_filled, fb - fa - 1)
        # All original est=0 frames are 100% immutable
        for f, orig in orig_est0.items():
            cur = shot_points[f]
            self.assertFalse(cur[1])
            self.assertTrue(np.allclose(cur[0], orig[0]))
        # All filled frames have est=True and smooth velocity <= 14.0 m/s including seams
        for f in range(fa + 1, fb):
            self.assertTrue(shot_points[f][1])
        for f in range(fa, fb):
            sp = float(np.linalg.norm(shot_points[f + 1][0] - shot_points[f][0])) * FPS
            self.assertLessEqual(sp, 14.0 + 1e-6)
        # Shot leading/trailing edges remain untouched (no frames < 20 or > 110)
        self.assertEqual(min(shot_points.keys()), 20)
        self.assertEqual(max(shot_points.keys()), 110)

    def test_dead_ball_slow_play_rejected(self):
        """Dead-ball kinematic gate (<1.50 m/s, e.g. S00 0.91 m/s) rejects even with P=0.99."""
        cam, fa, fb, shot_points, bal_f, car_f, z_f, tracks, probs = self._build_bracketed_gap_scene(
            player_speed_mps=0.91, prob_val=0.99
        )
        n_filled = b3d._fill_post_stage1_possession_gaps(
            shot_points, bal_f, car_f, z_f, tracks, probs, lambda _f: cam, FW, FH, FPS, SIZE
        )
        self.assertEqual(n_filled, 0)

    def test_cross_team_and_opposing_argmax_rejected(self):
        """Cross-team turnovers and opposing interior argmax carriers are strictly rejected."""
        # 1. Cross-team bracket (team 1 -> team 2)
        cam, fa, fb, sp1, bal_f, car_f, z_f, tr1, pr1 = self._build_bracketed_gap_scene(
            entry_team=1, exit_team=2, carrier_team=1, player_speed_mps=3.0, prob_val=0.95
        )
        self.assertEqual(
            b3d._fill_post_stage1_possession_gaps(sp1, bal_f, car_f, z_f, tr1, pr1, lambda _f: cam, FW, FH, FPS, SIZE),
            0,
        )
        # 2. Same-team brackets (team 1 -> team 1) but interior argmax is team 2
        cam, fa, fb, sp2, bal_f, car_f, z_f, tr2, pr2 = self._build_bracketed_gap_scene(
            entry_team=1, exit_team=1, carrier_team=2, player_speed_mps=3.0, prob_val=0.95
        )
        self.assertEqual(
            b3d._fill_post_stage1_possession_gaps(sp2, bal_f, car_f, z_f, tr2, pr2, lambda _f: cam, FW, FH, FPS, SIZE),
            0,
        )

    def test_airborne_ballistic_endpoint_and_teleport_and_low_prob_rejected(self):
        # 1. Gap touching a solved ballistic arc -> rejected
        cam, fa, fb, sp_b, bal_f, car_f, z_f, tr_b, pr_b = self._build_bracketed_gap_scene(
            attach_ballistic_endpoint=True, prob_val=0.95
        )
        self.assertEqual(
            b3d._fill_post_stage1_possession_gaps(sp_b, bal_f, car_f, z_f, tr_b, pr_b, lambda _f: cam, FW, FH, FPS, SIZE),
            0,
        )

        # 2. Mid-gap teleport to teammate 4.5m away -> rejected (0 new teleports)
        cam, fa, fb, sp_t, bal_t, car_t, z_t, tr_t, pr_t = self._build_bracketed_gap_scene(
            teleport_mid_gap=True, prob_val=0.95
        )
        self.assertEqual(
            b3d._fill_post_stage1_possession_gaps(sp_t, bal_t, car_t, z_t, tr_t, pr_t, lambda _f: cam, FW, FH, FPS, SIZE),
            0,
        )

        # 3. Probability below threshold (0.52 < 0.58) -> rejected by default, accepted when thr=0.50
        cam, fa, fb, sp_p, bal_p, car_p, z_p, tr_p, pr_p = self._build_bracketed_gap_scene(prob_val=0.52)
        self.assertEqual(
            b3d._fill_post_stage1_possession_gaps(sp_p, bal_p, car_p, z_p, tr_p, pr_p, lambda _f: cam, FW, FH, FPS, SIZE, prob_thr=0.58),
            0,
        )
        self.assertEqual(
            b3d._fill_post_stage1_possession_gaps(sp_p, bal_p, car_p, z_p, tr_p, pr_p, lambda _f: cam, FW, FH, FPS, SIZE, prob_thr=0.50),
            fb - fa - 1,
        )

    def test_solve_clip_balls_stage3_hook_end_to_end_and_backward_compat(self):
        """End-to-end solve_clip_balls with carrier_probs_by_frame=None vs valid ID-switch live gap."""
        cam, H = make_camera()
        # 1.1s gap (66 frames > MAX_HANDOFF_GAP_S=0.85s) with track ID switch 10 -> 11 mid-gap
        # so Stage 1 alone leaves it open, while Stage 3 post-Stage-1 hook fills it cleanly!
        fa, fb = 30, 96
        mid = 63
        fwd_h_map = {f: H for f in range(0, 140)}
        tracks = {}
        probs = {}
        ball_raw = {}
        for f in range(0, 140):
            x = 8.0 + 2.6 * (f / FPS)
            y = 7.6
            tid = 10 if f < mid else 11
            p_c = make_player_tuple(cam, tid, x, y, team=1)
            p_o = make_player_tuple(cam, 50, x + 2.8, y - 2.0, team=2)
            tracks[f] = [p_c, p_o]
            probs[f] = {tid: 0.85, 50: 0.15}
            if 10 <= f <= fa or fb <= f <= 120:
                uv = cam.project_3d(x + 0.10, y, 1.15)
                ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.88, 0.55)]

        # Default (None) vs explicit None are 100% identical
        out_default, st_default = b3d.solve_clip_balls(
            [(0, 139)], ball_raw, fwd_h_map, tracks, FW, FH, FPS, COURT_L, COURT_W
        )
        out_none, st_none = b3d.solve_clip_balls(
            [(0, 139)], ball_raw, fwd_h_map, tracks, FW, FH, FPS, COURT_L, COURT_W,
            carrier_probs_by_frame=None,
        )
        self.assertEqual(out_default, out_none)
        self.assertEqual(st_default["stage3_bridged"], 0)
        default_fs = {r[0] for r in out_default}
        self.assertNotIn(mid, default_fs, "1.1s ID-switched gap should remain open in Stage 1")

        # With carrier_probs_by_frame: gap fills cleanly with est=1, est=0 frames & shot edges untouched
        out_s3, st_s3 = b3d.solve_clip_balls(
            [(0, 139)], ball_raw, fwd_h_map, tracks, FW, FH, FPS, COURT_L, COURT_W,
            carrier_probs_by_frame=probs,
        )
        self.assertGreater(st_s3["stage3_bridged"], 50)
        s3_map = {r[0]: r for r in out_s3}
        self.assertIn(mid, s3_map)
        self.assertEqual(s3_map[mid][6], 1, "Stage 3 filled frames must have est_flag=1")
        # Leading/trailing edges (<10 or >120) must NOT be fabricated
        self.assertNotIn(5, s3_map)
        self.assertNotIn(130, s3_map)
        # All original Stage 1 frames remain bit-for-bit identical
        for rec in out_default:
            self.assertEqual(s3_map[rec[0]], rec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
