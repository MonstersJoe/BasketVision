"""Risk-Hardened Compact Symmetry-Invariant Ball-Handler / Possession Network (Stage 3).

Predicts calibrated per-player ball-carrier probabilities across up to 10 on-court players
using ONLY zero-cost, 100% active-rim & team-permutation invariant kinematic, defensive-
convergence, and broadcast camera-focus features from `tracks.bvbin` + `calib.bvbin`.

Hardening invariants (Track C Stage 3):
  1. F = 21 features, strictly 100% invariant to court X-flip, court Y-flip, team-ID swap
     (1 <-> 2), and equivariant to player-slot permutation.
  2. ZERO visibility-confounded features: excludes `is_occ`, detector `cf`, `visible`,
     `replayEstimated`, and `crop_ref` (eliminates negative occlusion bias).
  3. Zero-leakage self-supervision:
       - Train ONLY on `2025-01-27-was-vs-dal_18m` shots S00..S17 (Clean Tier-2 `match_carrier`
         with B1 depth-swap guard + bracketing-verified same-carrier hidden interiors).
       - Validate & calibrate scalar temperature T ONLY on `was-dal_18m` shots S18..S23.
       - Hold out `nba_20241212_q02_wide01` (`bos-det`) strictly as 100% zero-shot test game.
       - Never reads or touches `wasdal_seg`.
  4. Compact low-capacity architecture (`<= 4K` params, strong dropout + weight decay + Gaussian
     input jitter + online slot-permutation augmentation) exported as a single self-contained
     Opset-17 ONNX graph (`bin/data/models/ball_handler_v1.onnx`) with standardization mean/std
     and calibrated temperature T baked in.

Runtime API (zero PyTorch dependency at inference time; requires only `numpy` + `onnxruntime`):
  - `extract_frame_player_features(tracks_by_frame, calibs_by_frame, court_size=(28.65, 15.24), fps=59.94)`
  - `predict_clip_carrier_probs(tracks_by_frame, calibs_by_frame, model_path, court_size=(28.65, 15.24), fps=59.94, temporal_win_s=1.0)`

CLI entrypoints:
  python tools/ball_handler_net.py --train
  python tools/ball_handler_net.py --eval
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = PROJECT / "bin" / "data" / "cache"
DEFAULT_MODELS_DIR = PROJECT / "bin" / "data" / "models"
DEFAULT_ONNX_PATH = DEFAULT_MODELS_DIR / "ball_handler_v1.onnx"
DEFAULT_V2_ONNX_PATH = DEFAULT_MODELS_DIR / "ball_handler_v2.onnx"


def resolve_ball_handler_onnx(
    model_path: str | Path | None = None,
    models_dir: Path | None = None,
) -> Path:
    """Resolve ball-handler ONNX path, auto-selecting `ball_handler_v2.onnx -> ball_handler_v1.onnx`.

    Inputs:
      model_path: explicit `.onnx` path override, or `None`/`""`/`"auto"` for automatic resolution.
      models_dir: optional model directory override (default: `bin/data/models`).
    Returns:
      Resolved `Path` (newest available model in `models_dir`, or `DEFAULT_ONNX_PATH` if none exist).
    """
    if model_path is not None:
        s = str(model_path).strip()
        if s and s.lower() != "auto":
            p = Path(s)
            return p if p.is_absolute() else (PROJECT / p if not p.exists() else p)
    mdir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    for fname in ("ball_handler_v2.onnx", "ball_handler_v1.onnx"):
        cand = mdir / fname
        if cand.is_file():
            return cand
    return mdir / "ball_handler_v1.onnx"

COURT_LENGTH_M = 28.65
COURT_WIDTH_M = 15.24
RIM_TO_BASELINE_M = 1.60
MAX_PLAYERS = 10
NUM_FEATURES = 21
LIVE_PLAY_MIN_SPEED_MPS = 1.50

# Exact F = 21 active-rim & team-permutation invariant features (zero visibility confounders)
FEATURE_NAMES: tuple[str, ...] = (
    "dist_active_rim",   # 0:  Euclidean distance to active rim (m)
    "signed_x_to_rim",   # 1:  Signed longitudinal distance from active rim toward halfcourt (m)
    "abs_y_rel",         # 2:  Lateral distance from court longitudinal centerline |cy - W/2| (m)
    "speed",             # 3:  Smoothed court speed hypot(vx, vy) (m/s)
    "radial_vel_rim",    # 4:  Velocity component driving toward active rim (m/s)
    "signed_vx_rim",     # 5:  Signed longitudinal velocity relative to active rim (m/s)
    "accel_mag",         # 6:  Smoothed court acceleration magnitude (m/s^2)
    "cam_dist",          # 7:  Euclidean distance to broadcast camera focus inv(H)@[fw/2,fh/2,1] (m)
    "cam_dx_abs",        # 8:  Pitch-invariant horizontal distance to camera pan axis |cx - cam_x| (m)
    "cam_offset_x",      # 9:  Signed active-rim-axis offset from camera focus (m)
    "cam_offset_y_abs",  # 10: Lateral distance from camera focus |cy - cam_y| (m)
    "min_opp_d",         # 11: Distance to nearest opposing-team player (m)
    "n_opp_2m",          # 12: Count of opposing-team players within 2.0 m
    "n_opp_3_5m",        # 13: Count of opposing-team players within 3.5 m
    "in_front_guard",    # 14: Best opponent alignment between player and active rim (exp-weighted cos)
    "guard_closer_rim",  # 15: Best opponent margin closer to active rim within 3.5 m (exp-weighted)
    "closing_vel",       # 16: Closing speed of nearest opponent toward player (m/s)
    "mean_mate_d",       # 17: Mean distance to same-team teammates (m)
    "team_rim_d_diff",   # 18: Team mean rim distance minus opponent mean rim distance (m)
    "bbox_aspect",       # 19: Bounding-box width/height aspect ratio (dimensionless)
    "rel_height",        # 20: Apparent standing height bh / local_ppm_x (m)
)
assert len(FEATURE_NAMES) == NUM_FEATURES


# =============================================================================
# 1. Runtime-Safe Input Adapters & Vectorized Feature Extraction (No PyTorch)
# =============================================================================

def _parse_player_record(rec: Any) -> tuple[int, float, float, float, float, int]:
    """Normalize a track tuple or dict into `(tid, cx, cy, bw, bh, team)`.

    Strictly ignores detector confidence (`cf`), occlusion/visibility flags, and `crop_ref`
    so visibility confounders can never enter the feature pipeline.

    Inputs:
      rec: either a tuple/sequence `(tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, ...)`
           matching `fullgame_upgrade_v2.py` / `BVTRK001`, or a dict with keys
           `tid` (or `id`), `cx`, `cy`, `team`, optional `bw`, `bh`.
    Returns:
      `(tid, cx_m, cy_m, bw_px, bh_px, team_id)` where `cx_m, cy_m` are court meters,
      `bw_px, bh_px` are image bbox dimensions in pixels, and `team_id` is in `{0, 1, 2}`.
    """
    if isinstance(rec, dict):
        tid = int(rec.get("tid", rec.get("id", -1)))
        cx = float(rec["cx"])
        cy = float(rec["cy"])
        bw = float(rec.get("bw", 40.0))
        bh = float(rec.get("bh", 90.0))
        tm = int(rec.get("team", 0))
        return tid, cx, cy, bw, bh, tm
    tid = int(rec[0])
    bw = float(rec[3])
    bh = float(rec[4])
    cx = float(rec[7])
    cy = float(rec[8])
    tm = int(rec[10]) if len(rec) > 10 else 0
    return tid, cx, cy, bw, bh, tm


def _parse_calib_entry(entry: Any, default_fw: int, default_fh: int) -> tuple[np.ndarray | None, int, int]:
    """Normalize a calibration entry into `(H_3x3_float64, fw_px, fh_px)`.

    Inputs:
      entry: 3x3 court-to-image floor homography array/list, or dict with `"H"` and optional
             `"w"`/`"h"` (or `"fw"`/`"fh"`), or `None`.
    Returns:
      `(H, fw, fh)` where `H` maps court meters `(x, y, 1)` to image pixels `(ix, iy, 1)`.
    """
    if entry is None:
        return None, int(default_fw), int(default_fh)
    if isinstance(entry, dict):
        H_raw = entry.get("H", entry.get("fwd_h"))
        fw = int(entry.get("fw", entry.get("w", default_fw)))
        fh = int(entry.get("fh", entry.get("h", default_fh)))
        if H_raw is None:
            return None, fw, fh
        return np.asarray(H_raw, dtype=np.float64).reshape(3, 3), fw, fh
    return np.asarray(entry, dtype=np.float64).reshape(3, 3), int(default_fw), int(default_fh)


def _compute_track_kinematics(
    parsed_by_frame: dict[int, list[tuple[int, float, float, float, float, int]]],
    frames: list[int],
    fps: float,
) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    """Compute FPS-invariant smoothed finite-difference `(vx, vy, ax, ay)` per `(tid, frame_idx)`.

    Inputs:
      parsed_by_frame: mapping `frame_idx -> list[(tid, cx_m, cy_m, bw_px, bh_px, team)]`
      frames: sorted frame indices present in `parsed_by_frame`
      fps: video frame rate in Hz
    Returns:
      `vel_map[(tid, fi)] = (vx_mps, vy_mps, ax_mps2, ay_mps2)` in court meters/sec and m/s^2.
    """
    tid_hist: dict[int, tuple[list[int], list[float], list[float]]] = {}
    for fi in frames:
        for tid, cx, cy, _, _, _ in parsed_by_frame[fi]:
            ent = tid_hist.get(tid)
            if ent is None:
                tid_hist[tid] = ([fi], [cx], [cy])
            else:
                ent[0].append(fi)
                ent[1].append(cx)
                ent[2].append(cy)

    vel_map: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    dt_win = max(1, int(round(0.15 * fps)))
    dt_acc = max(1, int(round(0.20 * fps)))
    max_gap_f = max(4, int(round(0.35 * fps)))

    for tid, (fs_list, xs_list, ys_list) in tid_hist.items():
        n = len(fs_list)
        fs_arr = np.asarray(fs_list, dtype=np.int64)
        xs_arr = np.asarray(xs_list, dtype=np.float64)
        ys_arr = np.asarray(ys_list, dtype=np.float64)

        # Split into continuous segments where consecutive gaps <= max_gap_f
        breaks = np.where(np.diff(fs_arr) > max_gap_f)[0] + 1
        seg_starts = np.concatenate(([0], breaks))
        seg_ends = np.concatenate((breaks, [n]))

        vx_arr = np.zeros(n, dtype=np.float64)
        vy_arr = np.zeros(n, dtype=np.float64)
        ax_arr = np.zeros(n, dtype=np.float64)
        ay_arr = np.zeros(n, dtype=np.float64)

        for s, e in zip(seg_starts, seg_ends):
            if e - s < 2:
                continue
            s_fs = fs_arr[s:e]
            s_xs = xs_arr[s:e]
            s_ys = ys_arr[s:e]

            # Vectorized central-difference window lookup within continuous segment
            li = np.searchsorted(s_fs, s_fs - dt_win, side="left")
            ri = np.searchsorted(s_fs, s_fs + dt_win, side="right") - 1
            df = s_fs[ri] - s_fs[li]
            valid = df > 0
            if np.any(valid):
                dt_s = df[valid] / float(fps)
                vx_seg = np.zeros(e - s, dtype=np.float64)
                vy_seg = np.zeros(e - s, dtype=np.float64)
                vx_seg[valid] = np.clip((s_xs[ri[valid]] - s_xs[li[valid]]) / dt_s, -12.0, 12.0)
                vy_seg[valid] = np.clip((s_ys[ri[valid]] - s_ys[li[valid]]) / dt_s, -12.0, 12.0)
                vx_arr[s:e] = vx_seg
                vy_arr[s:e] = vy_seg

                la = np.searchsorted(s_fs, s_fs - dt_acc, side="left")
                ra = np.searchsorted(s_fs, s_fs + dt_acc, side="right") - 1
                dfa = s_fs[ra] - s_fs[la]
                va = dfa > 0
                if np.any(va):
                    dta = dfa[va] / float(fps)
                    ax_seg = np.zeros(e - s, dtype=np.float64)
                    ay_seg = np.zeros(e - s, dtype=np.float64)
                    ax_seg[va] = np.clip((vx_seg[ra[va]] - vx_seg[la[va]]) / dta, -25.0, 25.0)
                    ay_seg[va] = np.clip((vy_seg[ra[va]] - vy_seg[la[va]]) / dta, -25.0, 25.0)
                    ax_arr[s:e] = ax_seg
                    ay_arr[s:e] = ay_seg

        for i in range(n):
            vel_map[(tid, int(fs_arr[i]))] = (
                float(vx_arr[i]),
                float(vy_arr[i]),
                float(ax_arr[i]),
                float(ay_arr[i]),
            )
    return vel_map


def compute_frame_mean_player_speeds(
    tracks_by_frame: dict[int, list],
    fps: float = 59.94,
) -> dict[int, float]:
    """Compute per-frame mean on-court player speed (m/s) for live-play kinematic gating.

    Inputs:
      tracks_by_frame: mapping `frame_idx -> list[player_record]` (court coords in meters)
      fps: video frame rate in Hz
    Returns:
      mapping `frame_idx -> mean_speed_mps` across on-court players on that frame.
    """
    frames = sorted(fi for fi, pl in tracks_by_frame.items() if pl)
    parsed = {
        fi: [_parse_player_record(p) for p in tracks_by_frame[fi][:MAX_PLAYERS]]
        for fi in frames
    }
    vel_map = _compute_track_kinematics(parsed, frames, fps)
    out: dict[int, float] = {}
    for fi in frames:
        spds = []
        for tid, _, _, _, _, _ in parsed[fi]:
            vx, vy, _, _ = vel_map.get((tid, fi), (0.0, 0.0, 0.0, 0.0))
            spds.append(math.hypot(vx, vy))
        if spds:
            out[fi] = float(np.mean(spds))
    return out


def extract_frame_player_features(
    tracks_by_frame: dict[int, list],
    calibs_by_frame: dict[int, Any],
    court_size: tuple[float, float] = (COURT_LENGTH_M, COURT_WIDTH_M),
    fps: float = 59.94,
    fw: int = 1280,
    fh: int = 720,
    rim_to_baseline: float = RIM_TO_BASELINE_M,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, list[int]]]:
    """Extract F=21 active-rim & team-permutation invariant per-player features per frame.

    Inputs:
      tracks_by_frame: dict `frame_idx -> list[player_record]` (up to 10 on-court players;
                       each record is either a BVTRK001/Pass-B tuple `(tid, bx, by, bw, bh,
                       fx, fy, cx, cy, cf, team, ...)` or dict with `tid, cx, cy, team[, bw, bh]`).
      calibs_by_frame: dict `frame_idx -> 3x3 court-to-image homography H` (or dict with `"H"`).
      court_size: `(court_length_m, court_width_m)` in meters (default NBA `(28.65, 15.24)`).
      fps: frame rate in Hz (used for FPS-invariant velocity/acceleration finite differences).
      fw, fh: image width and height in pixels (used for broadcast `cam_focus = inv(H)@[fw/2,fh/2,1]`).
      rim_to_baseline: distance from baseline to rim center in meters (default NBA `1.60`).

    Returns:
      `(feats_by_frame, masks_by_frame, tids_by_frame)` where for each frame index `fi`:
        - `feats_by_frame[fi]`: `np.ndarray` shape `(10, 21)`, dtype `float32` (zero-padded)
        - `masks_by_frame[fi]`: `np.ndarray` shape `(10,)`, dtype `float32` (`1.0` valid, `0.0` pad)
        - `tids_by_frame[fi]`: `list[int]` of length `m <= 10` giving track IDs for slots `0..m-1`.
    """
    court_l, court_w = float(court_size[0]), float(court_size[1])
    half_l = 0.5 * court_l
    half_w = 0.5 * court_w
    rim_l = (float(rim_to_baseline), half_w)
    rim_r = (court_l - float(rim_to_baseline), half_w)

    frames = sorted(fi for fi, pl in tracks_by_frame.items() if pl)
    parsed: dict[int, list[tuple[int, float, float, float, float, int]]] = {}
    for fi in frames:
        recs = [_parse_player_record(p) for p in tracks_by_frame[fi]]
        if len(recs) > MAX_PLAYERS:
            # Prefer team-assigned players if caller passed >10 records
            tm_recs = [r for r in recs if r[5] in (1, 2)]
            recs = (tm_recs if len(tm_recs) >= MAX_PLAYERS else recs)[:MAX_PLAYERS]
        if recs:
            parsed[fi] = recs

    frames = sorted(parsed.keys())
    vel_map = _compute_track_kinematics(parsed, frames, fps)

    feats_by_frame: dict[int, np.ndarray] = {}
    masks_by_frame: dict[int, np.ndarray] = {}
    tids_by_frame: dict[int, list[int]] = {}

    for fi in frames:
        recs = parsed[fi]
        m = len(recs)
        tids = [r[0] for r in recs]
        cxs = np.array([r[1] for r in recs], dtype=np.float64)
        cys = np.array([r[2] for r in recs], dtype=np.float64)
        bws = np.array([r[3] for r in recs], dtype=np.float64)
        bhs = np.array([r[4] for r in recs], dtype=np.float64)
        tms = np.array([r[5] for r in recs], dtype=np.int64)

        vxs = np.empty(m, dtype=np.float64)
        vys = np.empty(m, dtype=np.float64)
        axs = np.empty(m, dtype=np.float64)
        ays = np.empty(m, dtype=np.float64)
        for i, tid in enumerate(tids):
            vx, vy, ax, ay = vel_map.get((tid, fi), (0.0, 0.0, 0.0, 0.0))
            vxs[i], vys[i], axs[i], ays[i] = vx, vy, ax, ay
        spds = np.hypot(vxs, vys)
        acc_mags = np.hypot(axs, ays)

        # Broadcast camera focus inv(H)@[fw/2, fh/2, 1] and symmetric local horizontal ppm_x
        H64, f_w, f_h = _parse_calib_entry(calibs_by_frame.get(fi), fw, fh)
        cam_x, cam_y = float(np.mean(cxs)), float(np.mean(cys))
        ppm_x = np.full(m, 55.0, dtype=np.float64)
        if H64 is not None:
            try:
                invH = np.linalg.inv(H64)
                cf_p = invH @ np.array([f_w * 0.5, f_h * 0.5, 1.0], dtype=np.float64)
                if abs(cf_p[2]) > 1e-9:
                    fx_w = float(cf_p[0] / cf_p[2])
                    fy_w = float(cf_p[1] / cf_p[2])
                    if (
                        np.isfinite(fx_w)
                        and np.isfinite(fy_w)
                        and -15.0 <= fx_w <= court_l + 15.0
                        and -15.0 <= fy_w <= court_w + 15.0
                    ):
                        cam_x, cam_y = fx_w, fy_w
            except np.linalg.LinAlgError:
                pass
            ones = np.ones(m, dtype=np.float64)
            pts_p = np.stack([cxs + 0.5, cys, ones], axis=1) @ H64.T
            pts_m = np.stack([cxs - 0.5, cys, ones], axis=1) @ H64.T
            valid_p = (np.abs(pts_p[:, 2]) > 1e-6) & (np.abs(pts_m[:, 2]) > 1e-6)
            if np.any(valid_p):
                uv_p = pts_p[valid_p, :2] / pts_p[valid_p, 2:3]
                uv_m = pts_m[valid_p, :2] / pts_m[valid_p, 2:3]
                ppm_x[valid_p] = np.clip(np.hypot(uv_p[:, 0] - uv_m[:, 0], uv_p[:, 1] - uv_m[:, 1]), 5.0, 500.0)

        # Active rim = nearest rim to 10-player centroid (tie-broken by cam_x for exact X-flip symmetry)
        cent_x = float(np.mean(cxs))
        use_left = (cent_x < half_l) if abs(cent_x - half_l) > 1e-9 else (cam_x < half_l)
        if use_left:
            rx, ry, sign_x = rim_l[0], rim_l[1], 1.0
        else:
            rx, ry, sign_x = rim_r[0], rim_r[1], -1.0

        dx_rim = rx - cxs
        dy_rim = ry - cys
        dist_rim = np.hypot(dx_rim, dy_rim)
        signed_x_to_rim = sign_x * (cxs - rx)
        abs_y_rel = np.abs(cys - half_w)
        radial_vel_rim = (vxs * dx_rim + vys * dy_rim) / np.maximum(dist_rim, 0.25)
        signed_vx_rim = sign_x * vxs

        cam_dist = np.hypot(cxs - cam_x, cys - cam_y)
        cam_dx_abs = np.abs(cxs - cam_x)
        cam_offset_x = sign_x * (cxs - cam_x)
        cam_offset_y_abs = np.abs(cys - cam_y)

        # Vectorized pairwise multi-agent defensive convergence & team-spacing cues
        dx_mat = cxs[None, :] - cxs[:, None]  # p_j - p_i
        dy_mat = cys[None, :] - cys[:, None]
        d_mat = np.hypot(dx_mat, dy_mat)
        eye = np.eye(m, dtype=bool)
        valid_tm = (tms == 1) | (tms == 2)
        same_tm = (tms[:, None] == tms[None, :]) & (~eye) & (valid_tm[:, None] & valid_tm[None, :])
        opp_tm = (tms[:, None] != tms[None, :]) & (valid_tm[:, None] & valid_tm[None, :])

        # Mean teammate distance
        mate_cnt = same_tm.sum(axis=1)
        mean_mate_d = np.where(mate_cnt > 0, (d_mat * same_tm).sum(axis=1) / np.maximum(mate_cnt, 1), 8.0)

        # Opposing-team convergence features
        opp_cnt = opp_tm.sum(axis=1)
        has_opp = opp_cnt > 0
        d_opp_only = np.where(opp_tm, d_mat, 1e9)
        nearest_j = np.argmin(d_opp_only, axis=1)
        nearest_d = d_opp_only[np.arange(m), nearest_j]
        min_opp_d = np.where(has_opp, np.minimum(nearest_d, 15.0), 10.0)
        n_opp_2m = (opp_tm & (d_mat <= 2.0)).sum(axis=1).astype(np.float64)
        n_opp_3_5m = (opp_tm & (d_mat <= 3.5)).sum(axis=1).astype(np.float64)

        # Closing velocity of nearest opponent toward player i
        dvx_near = vxs[nearest_j] - vxs
        dvy_near = vys[nearest_j] - vys
        rx_near = -dx_mat[np.arange(m), nearest_j]
        ry_near = -dy_mat[np.arange(m), nearest_j]
        cv_raw = (dvx_near * rx_near + dvy_near * ry_near) / np.maximum(nearest_d, 0.25)
        closing_vel = np.where(has_opp & (nearest_d < 6.0), np.clip(cv_raw, -12.0, 12.0), 0.0)

        # in_front_guard: best defender within 4.0m aligned between player i and active_rim
        r_norm = np.maximum(dist_rim, 0.25)
        rux = (dx_rim / r_norm)[:, None]
        ruy = (dy_rim / r_norm)[:, None]
        cos_mat = (dx_mat * rux + dy_mat * ruy) / np.maximum(d_mat, 0.25)
        ifg_mat = np.exp(-d_mat / 2.2) * cos_mat
        ifg_mask = opp_tm & (d_mat < 4.0)
        ifg_vals = np.where(ifg_mask, ifg_mat, -1e9).max(axis=1)
        in_front_guard = np.where(ifg_mask.any(axis=1), ifg_vals, 0.0)

        # guard_closer_rim: best defender within 3.5m closer to active_rim than player i
        margin_mat = np.clip((dist_rim[:, None] - dist_rim[None, :]) / np.maximum(d_mat, 0.5), -1.0, 1.0)
        gcr_mat = margin_mat * np.exp(-d_mat / 2.5)
        gcr_mask = opp_tm & (d_mat < 3.5)
        gcr_vals = np.where(gcr_mask, gcr_mat, -1e9).max(axis=1)
        guard_closer_rim = np.where(gcr_mask.any(axis=1), gcr_vals, 0.0)

        # team_rim_d_diff: mean(dist_rim of my team incl. self) - mean(dist_rim of opp team)
        my_tm_incl = same_tm | eye
        my_tm_cnt = my_tm_incl.sum(axis=1)
        my_rim_mean = (my_tm_incl * dist_rim[None, :]).sum(axis=1) / np.maximum(my_tm_cnt, 1)
        opp_rim_mean = (opp_tm * dist_rim[None, :]).sum(axis=1) / np.maximum(opp_cnt, 1)
        team_rim_d_diff = np.where(has_opp, my_rim_mean - opp_rim_mean, 0.0)

        bbox_aspect = np.clip(bws / np.maximum(bhs, 1.0), 0.15, 1.50)
        rel_height = np.clip(bhs / np.maximum(ppm_x, 5.0), 0.50, 3.50)

        feat = np.zeros((MAX_PLAYERS, NUM_FEATURES), dtype=np.float32)
        mask = np.zeros(MAX_PLAYERS, dtype=np.float32)
        feat[:m, 0] = dist_rim
        feat[:m, 1] = signed_x_to_rim
        feat[:m, 2] = abs_y_rel
        feat[:m, 3] = spds
        feat[:m, 4] = radial_vel_rim
        feat[:m, 5] = signed_vx_rim
        feat[:m, 6] = acc_mags
        feat[:m, 7] = cam_dist
        feat[:m, 8] = cam_dx_abs
        feat[:m, 9] = cam_offset_x
        feat[:m, 10] = cam_offset_y_abs
        feat[:m, 11] = min_opp_d
        feat[:m, 12] = n_opp_2m
        feat[:m, 13] = n_opp_3_5m
        feat[:m, 14] = in_front_guard
        feat[:m, 15] = guard_closer_rim
        feat[:m, 16] = closing_vel
        feat[:m, 17] = mean_mate_d
        feat[:m, 18] = team_rim_d_diff
        feat[:m, 19] = bbox_aspect
        feat[:m, 20] = rel_height
        mask[:m] = 1.0

        feats_by_frame[fi] = feat
        masks_by_frame[fi] = mask
        tids_by_frame[fi] = tids

    return feats_by_frame, masks_by_frame, tids_by_frame


def _gaussian_smooth_tid_series(
    frames: list[int],
    per_frame_vals: dict[int, dict[int, float]],
    tids_by_frame: dict[int, list[int]],
    fps: float,
    temporal_win_s: float,
    shots: list[tuple[int, int]] | list[list[int]] | None = None,
) -> dict[tuple[int, int], float]:
    """Apply shot-isolated 1D normalized Gaussian smoothing per `(segment, tid)` tracklet.

    Shared core used by both `_smooth_clip_probs_logspace` (zero-mean log-probs) and
    `_smooth_raw_logits_logspace` (zero-mean pre-temperature logits) so calibration and
    runtime temporal smoothing are bit-for-bit aligned.
    """
    if not frames:
        return {}

    seg_of: dict[int, int] = {}
    if shots:
        for si, (s0, e0) in enumerate(shots):
            for fi in range(int(s0), int(e0) + 1):
                seg_of[fi] = si
    else:
        gap_cut = max(4, int(round(0.5 * fps)))
        cur_seg = 0
        prev_fi = frames[0]
        for fi in frames:
            if fi - prev_fi > gap_cut:
                cur_seg += 1
            seg_of[fi] = cur_seg
            prev_fi = fi

    half_f = max(1, int(round(temporal_win_s * fps)))
    sig_f = max(1.0, 0.5 * temporal_win_s * fps)
    k_offsets = np.arange(-half_f, half_f + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k_offsets / sig_f) ** 2)

    tid_series: dict[tuple[int, int], tuple[list[int], list[float]]] = {}
    for fi in frames:
        tids = tids_by_frame.get(fi, [])
        si = seg_of.get(fi, -1)
        val_map = per_frame_vals.get(fi)
        if not tids or si < 0 or val_map is None:
            continue
        for tid in tids:
            ent = tid_series.get((si, tid))
            if ent is None:
                tid_series[(si, tid)] = ([fi], [val_map[tid]])
            else:
                ent[0].append(fi)
                ent[1].append(val_map[tid])

    sm_tid_vals: dict[tuple[int, int], float] = {}
    for (_, tid), (fs_list, lp_list) in tid_series.items():
        if len(fs_list) == 1:
            sm_tid_vals[(fs_list[0], tid)] = lp_list[0]
            continue
        f_min = fs_list[0]
        f_max = fs_list[-1]
        span = f_max - f_min + 1
        fs_arr = np.asarray(fs_list, dtype=np.int64) - f_min
        lp_arr = np.asarray(lp_list, dtype=np.float64)

        val_grid = np.zeros(span, dtype=np.float64)
        wt_grid = np.zeros(span, dtype=np.float64)
        val_grid[fs_arr] = lp_arr
        wt_grid[fs_arr] = 1.0

        num = np.convolve(val_grid, kernel, mode="same")
        den = np.convolve(wt_grid, kernel, mode="same")
        sm_vals = num[fs_arr] / np.maximum(den[fs_arr], 1e-12)
        for fi_orig, v_sm in zip(fs_list, sm_vals):
            sm_tid_vals[(fi_orig, tid)] = float(v_sm)
    return sm_tid_vals


def _smooth_clip_probs_logspace(
    raw_probs_by_frame: dict[int, np.ndarray],
    tids_by_frame: dict[int, list[int]],
    fps: float,
    temporal_win_s: float,
    shots: list[tuple[int, int]] | list[list[int]] | None = None,
) -> dict[int, dict[int, float]]:
    """Temporally smooth per-player probabilities in zero-mean log-prob space over `+/- temporal_win_s`.

    Operates strictly within continuous broadcast segments (either `shots` if provided, or
    auto-segmented at frame gaps `> max(4, round(0.5 * fps))`) so logits never bleed across cuts.

    Inputs:
      raw_probs_by_frame: mapping `frame_idx -> np.ndarray(10,)` float32 ONNX probabilities
      tids_by_frame: mapping `frame_idx -> list[int]` track IDs for valid slots
      fps: frame rate in Hz
      temporal_win_s: half-window radius in seconds (`<= 0` disables smoothing)
      shots: optional list of `[start_frame, end_frame]` inclusive broadcast shot bounds
    Returns:
      `dict[int, dict[int, float]]` mapping `frame_idx -> {tid: calibrated_prob}` summing to 1.0.
    """
    frames = sorted(raw_probs_by_frame.keys())
    if not frames:
        return {}

    if temporal_win_s <= 0.0:
        out_raw: dict[int, dict[int, float]] = {}
        for fi in frames:
            tids = tids_by_frame[fi]
            m = len(tids)
            if m == 0:
                continue
            p = raw_probs_by_frame[fi][:m].astype(np.float64)
            s = float(np.sum(p))
            if s > 1e-12:
                p = p / s
            out_raw[fi] = {tids[k]: float(p[k]) for k in range(m)}
        return out_raw

    # Convert each frame's probabilities to zero-mean log-probs (invariant to softmax normalizer Z(t))
    per_frame_lp: dict[int, dict[int, float]] = {}
    for fi in frames:
        tids = tids_by_frame[fi]
        m = len(tids)
        if m == 0:
            continue
        p = np.clip(raw_probs_by_frame[fi][:m].astype(np.float64), 1e-7, 1.0)
        lp = np.log(p)
        lp = lp - float(np.mean(lp))
        per_frame_lp[fi] = {tids[k]: float(lp[k]) for k in range(m)}

    sm_tid_lp = _gaussian_smooth_tid_series(
        frames, per_frame_lp, tids_by_frame, fps, temporal_win_s, shots=shots
    )

    out_probs: dict[int, dict[int, float]] = {}
    for fi in frames:
        tids = tids_by_frame[fi]
        m = len(tids)
        if m == 0:
            continue
        v = np.array([sm_tid_lp.get((fi, tid), per_frame_lp[fi][tid]) for tid in tids], dtype=np.float64)
        v = v - float(np.max(v))
        ex = np.exp(v)
        pr = ex / max(float(np.sum(ex)), 1e-12)
        out_probs[fi] = {tids[k]: float(pr[k]) for k in range(m)}
    return out_probs


def _smooth_raw_logits_logspace(
    raw_logits_by_frame: dict[int, np.ndarray],
    masks_by_frame: dict[int, np.ndarray],
    tids_by_frame: dict[int, list[int]],
    fps: float,
    temporal_win_s: float,
    shots: list[tuple[int, int]] | list[list[int]] | None = None,
) -> dict[int, np.ndarray]:
    """Compute exact pre-temperature zero-mean Gaussian-smoothed logits matching `_smooth_clip_probs_logspace`.

    Because `log(softmax(z / T)) - mean(log(softmax(z / T))) = (z - mean(z)) / T` is strictly linear
    in `1 / T` and Gaussian temporal smoothing is linear, fitting scalar temperature `T` on the
    output of this function directly calibrates runtime `sm1s` probabilities!

    Inputs:
      raw_logits_by_frame: mapping `frame_idx -> np.ndarray(10,)` raw unscaled scorer logits
      masks_by_frame: mapping `frame_idx -> np.ndarray(10,)` active-slot mask in `{0, 1}`
      tids_by_frame: mapping `frame_idx -> list[int]` track IDs for active slots `0..m-1`
      fps: video frame rate in Hz
      temporal_win_s: half-window radius in seconds (`<= 0` returns zero-mean 1f logits)
      shots: optional list of `[start_frame, end_frame]` inclusive broadcast shot bounds
    Returns:
      mapping `frame_idx -> np.ndarray(10,)` float32 smoothed zero-mean logits (0.0 on padded slots).
    """
    frames = sorted(raw_logits_by_frame.keys())
    if not frames:
        return {}

    per_frame_zm: dict[int, dict[int, float]] = {}
    for fi in frames:
        tids = tids_by_frame.get(fi, [])
        m = len(tids)
        if m == 0:
            continue
        z = raw_logits_by_frame[fi][:m].astype(np.float64)
        zm = z - float(np.mean(z))
        per_frame_zm[fi] = {tids[k]: float(zm[k]) for k in range(m)}

    sm_tid_zm = (
        _gaussian_smooth_tid_series(frames, per_frame_zm, tids_by_frame, fps, temporal_win_s, shots=shots)
        if temporal_win_s > 0.0
        else {}
    )

    out_sm: dict[int, np.ndarray] = {}
    for fi in frames:
        tids = tids_by_frame.get(fi, [])
        m = len(tids)
        row = np.zeros(MAX_PLAYERS, dtype=np.float32)
        if m > 0:
            zm_map = per_frame_zm[fi]
            for k, tid in enumerate(tids):
                row[k] = sm_tid_zm.get((fi, tid), zm_map[tid])
        out_sm[fi] = row
    return out_sm


def predict_clip_carrier_probs(
    tracks_by_frame: dict[int, list],
    calibs_by_frame: dict[int, Any],
    model_path: str | Path | None = None,
    court_size: tuple[float, float] = (COURT_LENGTH_M, COURT_WIDTH_M),
    fps: float = 59.94,
    temporal_win_s: float = 1.0,
    fw: int = 1280,
    fh: int = 720,
    batch_size: int = 256,
    shots: list[tuple[int, int]] | list[list[int]] | None = None,
) -> dict[int, dict[int, float]]:
    """Run batched ONNX inference + optional `+/- temporal_win_s` log-prob smoothing for a clip.

    Zero PyTorch dependency: runs directly via `onnxruntime` CPUExecutionProvider (`< 0.05 ms/f`).

    Inputs:
      tracks_by_frame: dict `frame_idx -> list[player_record]` (meters/pixels per BVTRK001 schema)
      calibs_by_frame: dict `frame_idx -> 3x3 court-to-image floor homography H`
      model_path: path to exported Opset-17 ONNX (None auto-resolves `ball_handler_v2.onnx -> v1.onnx`)
      court_size: `(court_length_m, court_width_m)` in meters (default `(28.65, 15.24)`)
      fps: video frame rate in Hz
      temporal_win_s: temporal log-prob smoothing half-window in seconds (default `1.0`; `0` disables)
      fw, fh: image frame width & height in pixels (default `1280, 720`)
      batch_size: ONNX inference batch size (default `256`)
      shots: optional broadcast shot intervals `[start_frame, end_frame]` to bound smoothing

    Returns:
      `dict[int, dict[int, float]]` mapping `frame_idx -> {tid: calibrated_carrier_prob}`,
      ready to pass directly into `solve_clip_balls(..., carrier_probs_by_frame=...)`.
    """
    import onnxruntime as ort

    mpath = resolve_ball_handler_onnx(model_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Ball-handler ONNX model not found: {mpath}")

    feats_map, masks_map, tids_map = extract_frame_player_features(
        tracks_by_frame=tracks_by_frame,
        calibs_by_frame=calibs_by_frame,
        court_size=court_size,
        fps=fps,
        fw=fw,
        fh=fh,
    )
    frames = sorted(feats_map.keys())
    if not frames:
        return {}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(mpath), sess_options=opts, providers=["CPUExecutionProvider"])

    X = np.stack([feats_map[fi] for fi in frames], axis=0).astype(np.float32)
    M = np.stack([masks_map[fi] for fi in frames], axis=0).astype(np.float32)
    n = X.shape[0]
    bs = max(1, int(batch_size))
    out_probs_arr = np.zeros((n, MAX_PLAYERS), dtype=np.float32)
    for start in range(0, n, bs):
        end = min(n, start + bs)
        pr_b = sess.run(
            ["probs"],
            {"feats": np.ascontiguousarray(X[start:end]), "mask": np.ascontiguousarray(M[start:end])},
        )[0]
        out_probs_arr[start:end] = pr_b

    raw_probs_by_frame = {fi: out_probs_arr[i] for i, fi in enumerate(frames)}
    return _smooth_clip_probs_logspace(
        raw_probs_by_frame=raw_probs_by_frame,
        tids_by_frame=tids_map,
        fps=fps,
        temporal_win_s=temporal_win_s,
        shots=shots,
    )


# =============================================================================
# 2. Binary ClipBundle Loaders & Purified Self-Supervision (Zero `wasdal_seg`)
# =============================================================================

def _guard_clip_dir(clip_dir: Path) -> None:
    """Hard safety guard: never read or touch sacred `wasdal_seg`."""
    if "wasdal_seg" in str(clip_dir).lower():
        raise ValueError(f"Refusing to read forbidden sacred clip directory: {clip_dir}")


def load_clip_bundle_bvbin(clip_dir: Path) -> dict[str, Any]:
    """Read `match.json`, `calib.bvbin`, `tracks.bvbin`, and `entities.bvbin` read-only.

    Inputs:
      clip_dir: path to a cached v2 ClipBundle (e.g., `bin/data/cache/2025-01-27-was-vs-dal_18m`)
    Returns:
      dict with keys `clip_id, shots, w, h, fps, fwd_h, tracks, balls`.
    """
    _guard_clip_dir(clip_dir)
    mj = json.loads((clip_dir / "match.json").read_text(encoding="utf-8"))
    shots = [(int(s[0]), int(s[1])) for s in mj["shots"]]

    # BVCAL001
    cal_raw = (clip_dir / "calib.bvbin").read_bytes()
    cal_hdr = struct.Struct("<8sIIII")
    cal_rec = struct.Struct("<I9dfBBBx")
    magic, fc_c, ec_c, w_c, h_c = cal_hdr.unpack_from(cal_raw, 0)
    if magic != b"BVCAL001":
        raise ValueError(f"Unexpected calib magic {magic!r} in {clip_dir}")
    fwd_h: dict[int, np.ndarray] = {}
    pos = cal_hdr.size
    for _ in range(ec_c):
        vals = cal_rec.unpack_from(cal_raw, pos)
        pos += cal_rec.size
        fi = int(vals[0])
        if fi < fc_c and vals[11] and vals[12] and vals[13] == 0:
            H = np.array(vals[1:10], dtype=np.float64).reshape(3, 3)
            try:
                inv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(inv)):
                fwd_h[fi] = H

    # BVTRK001
    trk_raw = (clip_dir / "tracks.bvbin").read_bytes()
    trk_hdr = struct.Struct("<8sIIIIfB3x8s8sI")
    trk_fh = struct.Struct("<IfHHBBHffI")
    trk_rec = struct.Struct("<i9fBB2x")
    magic_t, fc_t, ec_t, w_t, h_t, fps_t, _, _, _, _ = trk_hdr.unpack_from(trk_raw, 0)
    if magic_t != b"BVTRK001":
        raise ValueError(f"Unexpected tracks magic {magic_t!r} in {clip_dir}")
    pos = trk_hdr.size
    tracks: dict[int, list[tuple]] = {}
    for _ in range(ec_t):
        fi, _, n_tr, _, _, _, _, _, _, _ = trk_fh.unpack_from(trk_raw, pos)
        pos += trk_fh.size
        plist = []
        for _ in range(n_tr):
            tid, bx, by, bw, bh, fx, fy, cx, cy, cf, tm, fl = trk_rec.unpack_from(trk_raw, pos)
            pos += trk_rec.size
            if fl & 2:  # onCourt bit ONLY; visibility/occluded/conf flags are NOT used as features
                plist.append(
                    (
                        int(tid),
                        float(bx),
                        float(by),
                        float(bw),
                        float(bh),
                        float(fx),
                        float(fy),
                        float(cx),
                        float(cy),
                        float(cf),
                        int(tm),
                        int(fl),
                    )
                )
        if plist:
            tracks[int(fi)] = plist

    # BVENT001
    ent_raw = (clip_dir / "entities.bvbin").read_bytes()
    ent_hdr = struct.Struct("<8sIIII")
    ent_b = struct.Struct("<IfffffB3x")
    magic_e, _, n_int, n_ball, _ = ent_hdr.unpack_from(ent_raw, 0)
    if magic_e != b"BVENT001":
        raise ValueError(f"Unexpected entities magic {magic_e!r} in {clip_dir}")
    pos = ent_hdr.size + n_int * 24
    balls: dict[int, tuple[float, float, float, float, float, int]] = {}
    for _ in range(n_ball):
        fi, cx, cy, ix, iy, cf, est = ent_b.unpack_from(ent_raw, pos)
        pos += ent_b.size
        balls[int(fi)] = (float(cx), float(cy), float(ix), float(iy), float(cf), int(est))

    return {
        "clip_id": str(mj.get("clipId", clip_dir.name)),
        "shots": shots,
        "w": int(w_t),
        "h": int(h_t),
        "fps": float(fps_t),
        "fwd_h": fwd_h,
        "tracks": tracks,
        "balls": balls,
    }


def harvest_purified_carrier_labels(
    bundle: dict[str, Any],
) -> tuple[dict[int, tuple[int, int, int, str]], dict[int, tuple[int, int, int, str]]]:
    """Harvest purified zero-leakage carrier labels directly over `est == 0` keys (stride-2 safe).

    Produces two complementary label sets:
      1. `tier2`: Clean Tier-2 `match_carrier` frames (`cf >= 0.55`, `d1 < 0.55 m`, `d2 >= 0.80 m`,
         `d2 - d1 >= 0.60 m`, `>= 80%` team majority in `+/- 0.5 s`), hardened with Pass 1 B1
         two-tier depth-swap carrier guard.
      2. `bracket_hidden`: Bracketing-verified same-carrier hidden interior frames where both
         bounding `est == 0` detections within `<= 3.60 s` lie `< 0.65 m` from the exact same
         `tid` (eliminates P0-3 visibility selection bias).

    Inputs:
      bundle: dict returned by `load_clip_bundle_bvbin`
    Returns:
      `(tier2_labels, bracket_hidden_labels)` mapping `fi -> (tid, team, shot_idx, source_tag)`.
    """
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from ball_3d_tracker import BallCamera, BallObs

    shots = bundle["shots"]
    tracks = bundle["tracks"]
    fwd_h = bundle["fwd_h"]
    balls = bundle["balls"]
    fps = float(bundle["fps"])
    fw, fh = int(bundle["w"]), int(bundle["h"])
    center = np.array([fw * 0.5, fh * 0.5], dtype=np.float64)

    # Iterate directly over est==0 keys (stride-2 safe across 30/60 fps clips)
    est0_keys = sorted(fi for fi, b in balls.items() if b[5] == 0 and fi in tracks and fi in fwd_h)

    shot_of: dict[int, int] = {}
    shot_focal: dict[int, float] = {}
    for si, (s0, e0) in enumerate(shots):
        mats = []
        for fi in range(s0, e0 + 1):
            shot_of[fi] = si
            if fi in fwd_h:
                mats.append(fwd_h[fi])
        shot_focal[si] = BallCamera.focal_per_shot(mats, center, fw) if mats else 1.35 * fw

    # Pass 1 B1-hardened match_carrier over est==0 frames
    raw_mc: dict[int, tuple[int, int, float, float, float, int]] = {}
    for si, (s0, e0) in enumerate(shots):
        f_list = [fi for fi in est0_keys if s0 <= fi <= e0]
        last_xy: np.ndarray | None = None
        last_tid: int | None = None
        last_fi = -10**9
        focal = shot_focal[si]
        for fi in f_list:
            _, _, bix, biy, bcf, _ = balls[fi]
            pl = tracks[fi]
            cam = BallCamera(fwd_h[fi], focal, center)
            obs = BallObs(np.array([bix, biy], dtype=np.float64), 16.0, bcf, 0.5)
            xy, _, tid = cam.match_carrier(obs, pl, prev_xy=last_xy, prev_tid=last_tid)
            if xy is not None and last_xy is not None:
                dt = (fi - last_fi) / fps
                if dt <= 0.35 and (tid is None or tid != last_tid):
                    d_jump = float(np.linalg.norm(xy - last_xy))
                    lim = (1.80 + 18.0 * dt) if dt <= 0.18 else (2.20 + 24.0 * dt)
                    if d_jump > lim:
                        xy, tid = None, None
            if xy is not None:
                last_xy = xy
                last_tid = tid
                last_fi = fi
                if tid is not None:
                    d_tid = None
                    t_tid = None
                    other_ds = []
                    for p in pl:
                        d = math.hypot(p[7] - float(xy[0]), p[8] - float(xy[1]))
                        if p[0] == tid and d_tid is None:
                            d_tid = d
                            t_tid = p[10]
                        else:
                            other_ds.append(d)
                    if d_tid is not None:
                        d2 = min(other_ds) if other_ds else 99.0
                        raw_mc[fi] = (int(tid), int(t_tid), float(d_tid), float(d2), float(bcf), int(si))

    tier2: dict[int, tuple[int, int, int, str]] = {}
    win_f = int(round(0.5 * fps))
    for fi, (tid, tm, d1, d2, bcf, si) in raw_mc.items():
        if bcf < 0.55 or d1 >= 0.55 or d2 < 0.80 or (d2 - d1) < 0.60:
            continue
        same_t = 0
        tot_t = 0
        for fj in range(fi - win_f, fi + win_f + 1):
            rec = raw_mc.get(fj)
            if rec is not None and rec[5] == si:
                tot_t += 1
                if rec[1] == tm:
                    same_t += 1
        if tot_t > 0 and (same_t / tot_t) >= 0.80:
            tier2[fi] = (tid, tm, si, "tier2")

    # Bracketing-verified same-carrier hidden interior frames
    est0_by_shot: dict[int, list[int]] = {}
    for fi in est0_keys:
        si = shot_of.get(fi, -1)
        if si >= 0:
            est0_by_shot.setdefault(si, []).append(fi)

    est0_near: dict[int, tuple[int, int]] = {}
    for fi in est0_keys:
        bcx, bcy, _, _, _, _ = balls[fi]
        best_d = 999.0
        best_tid = -1
        best_tm = 0
        for p in tracks[fi]:
            d = math.hypot(p[7] - bcx, p[8] - bcy)
            if d < best_d:
                best_d = d
                best_tid = int(p[0])
                best_tm = int(p[10])
        if best_d < 0.65 and best_tid >= 0:
            est0_near[fi] = (best_tid, best_tm)

    stride = 2 if fps >= 45.0 else 1
    max_gap_f = int(round(3.60 * fps))
    bracket_hidden: dict[int, tuple[int, int, int, str]] = {}
    for si, flist in est0_by_shot.items():
        for a, b in zip(flist, flist[1:]):
            gap_f = b - a
            if gap_f <= stride + 1 or gap_f > max_gap_f:
                continue
            na = est0_near.get(a)
            nb = est0_near.get(b)
            if na is None or nb is None or na[0] != nb[0]:
                continue
            tid, tm = na
            for fi in range(a + stride, b, stride):
                pl = tracks.get(fi)
                if pl is None or fi not in fwd_h:
                    continue
                if any(p[0] == tid for p in pl):
                    bracket_hidden[fi] = (tid, tm, si, "bracket")

    return tier2, bracket_hidden


def _build_supervised_arrays(
    label_dict: dict[int, tuple[int, int, int, str]],
    feats_map: dict[int, np.ndarray],
    masks_map: dict[int, np.ndarray],
    tids_map: dict[int, list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Pack frame dictionaries into contiguous `(X, M, y, fis, sources)` training/eval arrays."""
    xs, ms, ys, fis, srcs = [], [], [], [], []
    for fi in sorted(label_dict.keys()):
        if fi not in feats_map:
            continue
        tid, _, _, src = label_dict[fi]
        tids = tids_map[fi]
        if tid not in tids:
            continue
        xs.append(feats_map[fi])
        ms.append(masks_map[fi])
        ys.append(tids.index(tid))
        fis.append(fi)
        srcs.append(src)
    if not xs:
        return (
            np.zeros((0, MAX_PLAYERS, NUM_FEATURES), dtype=np.float32),
            np.zeros((0, MAX_PLAYERS), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            [],
        )
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(ms, axis=0).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(fis, dtype=np.int64),
        srcs,
    )


# =============================================================================
# 3. Compact Permutation-Equivariant PyTorch Architecture & Opset-17 ONNX Export
# =============================================================================

def _build_torch_models():
    """Lazily define PyTorch training/export classes so runtime inference never imports PyTorch."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SetResidualScorer(nn.Module):
        """Compact permutation-equivariant Linear-Skip + Set-Context Residual MLP (~1,126 params)."""

        def __init__(self, f_dim: int = NUM_FEATURES, hidden: int = 24, dropout: float = 0.40):
            super().__init__()
            self.lin = nn.Linear(f_dim, 1, bias=False)
            self.fc1 = nn.Linear(f_dim * 2, hidden)
            self.ln1 = nn.LayerNorm(hidden)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(hidden, 1)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # x: [B, 10, F] standardized & zero-masked; mask: [B, 10] in {0, 1}
            lin_out = self.lin(x).squeeze(-1)
            m_exp = mask.unsqueeze(-1)
            denom = m_exp.sum(dim=1, keepdim=True).clamp(min=1.0)
            x_mean = (x * m_exp).sum(dim=1, keepdim=True) / denom
            inp = torch.cat([x, (x - x_mean) * m_exp], dim=-1)
            h = F.silu(self.ln1(self.fc1(inp)))
            h = self.drop(h)
            res = self.fc2(h).squeeze(-1)
            return lin_out + res

    class CompactEnsembleScorer(nn.Module):
        """3-member compact SetResidualScorer ensemble (<= 3.4K params total) for OOD calibration."""

        def __init__(self, members: list[nn.Module]):
            super().__init__()
            self.members = nn.ModuleList(members)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            acc = self.members[0](x, mask)
            for m in self.members[1:]:
                acc = acc + m(x, mask)
            return acc / float(len(self.members))

    class BallHandlerOnnxModule(nn.Module):
        """Self-contained Opset-17 ONNX wrapper with baked standardization mean/std & temperature T."""

        def __init__(
            self,
            scorer: nn.Module,
            feat_mean: np.ndarray,
            feat_std: np.ndarray,
            temperature: float,
        ):
            super().__init__()
            self.scorer = scorer
            self.register_buffer(
                "feat_mean",
                torch.from_numpy(np.asarray(feat_mean, dtype=np.float32).reshape(1, 1, NUM_FEATURES)),
            )
            self.register_buffer(
                "feat_std",
                torch.from_numpy(np.asarray(feat_std, dtype=np.float32).reshape(1, 1, NUM_FEATURES)),
            )
            self.register_buffer(
                "temperature",
                torch.tensor([float(temperature)], dtype=torch.float32),
            )

        def forward(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # feats: [B, 10, 21] float32, mask: [B, 10] float32 -> probs: [B, 10] float32
            m_clean = (mask > 0.5).to(feats.dtype)
            x = ((feats - self.feat_mean) / self.feat_std) * m_clean.unsqueeze(-1)
            logits = self.scorer(x, m_clean) / self.temperature
            neg_inf = torch.full_like(logits, -1e9)
            masked_logits = torch.where(mask > 0.5, logits, neg_inf)
            probs = torch.softmax(masked_logits, dim=-1) * m_clean
            denom = probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            return probs / denom

    return SetResidualScorer, CompactEnsembleScorer, BallHandlerOnnxModule


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over top-1 predicted probabilities.

    Inputs:
      probs: `np.ndarray` shape `(N, 10)` calibrated carrier probabilities
      targets: `np.ndarray` shape `(N,)` ground-truth carrier slot indices
      n_bins: number of uniform confidence bins in `[0, 1]`
    Returns:
      scalar ECE in `[0, 1]`.
    """
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    acc = (pred == targets).astype(np.float64)
    n = max(1, len(targets))
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        sel = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(sel):
            ece += (float(np.sum(sel)) / n) * abs(float(np.mean(acc[sel])) - float(np.mean(conf[sel])))
    return float(ece)


def evaluate_prob_predictions(probs: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    """Compute NLL, Top-1, Top-2, ECE, and precision/coverage at `P >= 0.50, 0.58, 0.65`."""
    p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    pred = np.argmax(probs, axis=-1)
    top1 = float(np.mean(pred == targets))
    order = np.argsort(-probs, axis=-1)
    top2 = float(np.mean((order[:, 0] == targets) | (order[:, 1] == targets)))
    ece = compute_ece(probs, targets)
    conf = np.max(probs, axis=-1)
    correct = pred == targets
    thr_stats: dict[float, dict[str, float | int]] = {}
    for thr in (0.50, 0.58, 0.65):
        sel = conf >= thr
        cnt = int(np.sum(sel))
        thr_stats[thr] = {
            "cov": float(np.mean(sel)),
            "prec": float(np.mean(correct[sel])) if cnt > 0 else float("nan"),
            "n": cnt,
        }
    return {
        "n": int(len(targets)),
        "nll": nll,
        "top1": top1,
        "top2": top2,
        "ece": ece,
        "thr": thr_stats,
    }


def _train_single_member(
    X_tr: np.ndarray,
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    M_va: np.ndarray,
    y_va: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    hidden: int,
    dropout: float,
    weight_decay: float,
    noise_std: float,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int,
):
    """Train one compact SetResidualScorer using pure vectorized tensor batching (Windows-safe)."""
    import torch
    import torch.nn.functional as F

    SetResidualScorer, _, _ = _build_torch_models()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = SetResidualScorer(f_dim=NUM_FEATURES, hidden=hidden, dropout=dropout)
    Xn_tr = torch.from_numpy(((X_tr - mean) / std).astype(np.float32)) * torch.from_numpy(M_tr).unsqueeze(-1)
    Mt_tr = torch.from_numpy(M_tr.astype(np.float32))
    yt_tr = torch.from_numpy(y_tr.astype(np.int64))
    wt_tr = torch.from_numpy(w_tr.astype(np.float32))

    Xn_va = torch.from_numpy(((X_va - mean) / std).astype(np.float32)) * torch.from_numpy(M_va).unsqueeze(-1)
    Mt_va = torch.from_numpy(M_va.astype(np.float32))
    yt_va = torch.from_numpy(y_va.astype(np.int64))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_nll = float("inf")
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_state = None
    n = len(y_tr)
    if n == 0:
        model.eval()
        return model, float("nan")
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = Xn_tr[idx]
            mb = Mt_tr[idx]
            yb = yt_tr[idx]
            wb = wt_tr[idx]
            if noise_std > 0.0:
                xb = (xb + torch.randn_like(xb) * noise_std) * mb.unsqueeze(-1)

            # Online player-slot permutation augmentation (exact permutation equivariance)
            B = xb.shape[0]
            slot_p = torch.argsort(torch.rand(B, MAX_PLAYERS), dim=1)
            xb_p = torch.gather(xb, 1, slot_p.unsqueeze(-1).expand(-1, -1, NUM_FEATURES))
            mb_p = torch.gather(mb, 1, slot_p)
            inv_p = torch.argsort(slot_p, dim=1)
            yb_p = torch.gather(inv_p, 1, yb.unsqueeze(1)).squeeze(1)

            logits = model(xb_p, mb_p)
            logits = torch.where(mb_p > 0.5, logits, torch.full_like(logits, -1e9))
            losses = F.cross_entropy(logits, yb_p, reduction="none")
            loss = (losses * wb).sum() / wb.sum().clamp(min=1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        if len(y_va) > 0:
            with torch.no_grad():
                vl = model(Xn_va, Mt_va)
                vl = torch.where(Mt_va > 0.5, vl, torch.full_like(vl, -1e9))
                vnll = float(F.cross_entropy(vl, yt_va).item())
                if math.isfinite(vnll) and vnll < best_nll:
                    best_nll = vnll
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        print(
            f"[Train WARN] seed={seed}: no finite validation NLL across {epochs} epoch(s); "
            "restoring initial model state.",
            flush=True,
        )
        model.load_state_dict(init_state)
        best_nll = float("nan")
    model.eval()
    return model, best_nll


def _logits_to_probs_np(logits_np: np.ndarray, mask_np: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Apply temperature scaling & masked softmax to `(N, 10)` logits in pure NumPy."""
    t_safe = max(float(temp), 1e-4)
    scaled = np.where(mask_np > 0.5, logits_np.astype(np.float64) / t_safe, -1e9)
    mx = np.max(scaled, axis=-1, keepdims=True)
    ex = np.where(mask_np > 0.5, np.exp(np.clip(scaled - mx, -60.0, 0.0)), 0.0)
    den = np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
    return (ex / den).astype(np.float32)


def _fit_temperature_on_val(
    logits_np: np.ndarray,
    mask_np: np.ndarray,
    y_np: np.ndarray,
    min_temp: float = 0.15,
    max_temp: float = 10.0,
) -> float:
    """Fit post-hoc scalar temperature `T in [min_temp, max_temp]` minimizing validation NLL.

    Supports both sharpening under-confident temporally-smoothed (`sm1s`) logits (`T < 1.0`,
    where `+/- 1 s` log-prob averaging raises Top-1 accuracy by +7-9% without proportionally
    raising peak confidence) and cooling over-confident logits (`T > 1.0`).

    Inputs:
      logits_np: `(N, 10)` float32 validation logits (post-smoothing `sm1s` or raw `1f`).
      mask_np: `(N, 10)` float32 active-player mask in `{0, 1}`.
      y_np: `(N,)` int64 ground-truth carrier slot indices.
      min_temp, max_temp: scalar search bounds for `T`.
    Returns:
      Fitted scalar temperature `T` as float.
    """
    import torch
    import torch.nn.functional as F

    lg = torch.from_numpy(logits_np.astype(np.float32))
    mk = torch.from_numpy(mask_np.astype(np.float32))
    yy = torch.from_numpy(y_np.astype(np.int64))
    neg_inf = torch.full_like(lg, -1e9)

    # Coarse log-grid warm start guarantees global optimum even for sharp/flat basins
    grid = np.geomspace(max(0.05, float(min_temp)), float(max_temp), 33)
    best_t = 1.0
    best_loss = float("inf")
    with torch.no_grad():
        for tv in grid:
            sc = torch.where(mk > 0.5, lg / float(tv), neg_inf)
            lv = float(F.cross_entropy(sc, yy).item())
            if lv < best_loss:
                best_loss = lv
                best_t = float(tv)

    log_t = torch.tensor([math.log(max(best_t, float(min_temp)))], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=60)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(float(min_temp), float(max_temp))
        scaled = torch.where(mk > 0.5, lg / T, neg_inf)
        loss = F.cross_entropy(scaled, yy)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(float(min_temp), float(max_temp)).item())


def fit_sm1s_temperature(
    val_clip_records: list[dict[str, Any]],
    temporal_win_s: float = 1.0,
    min_temp: float = 0.15,
    max_temp: float = 10.0,
) -> tuple[float, dict[str, Any]]:
    """Fit scalar temperature `T` directly on post-smoothing (`sm1s`) validation logits & log 1f + sm1s ECE.

    Inputs:
      val_clip_records: list of per-clip validation dicts, each containing:
        - `raw_logits`: `{fi: np.ndarray(10,)}` raw unscaled logits across ALL clip frames
        - `masks`: `{fi: np.ndarray(10,)}` active-slot mask per frame
        - `tids`: `{fi: list[int]}` track IDs per frame
        - `labels`: `{fi: (tid, ...)}` ground-truth carrier labels on validation frames
        - `fps`: float frame rate (Hz)
        - `shots`: optional list of `[s0, e0]` shot intervals
      temporal_win_s: temporal smoothing half-window in seconds (default `1.0`).
      min_temp, max_temp: temperature bounds (`min_temp=0.15` handles under-confident `sm1s` logits).
    Returns:
      `(T_sm1s, cal_metrics)` where `cal_metrics` records `temperature_sm1s`, `temperature_1f`,
      `val_1f_ece`, `val_sm1s_ece`, `val_1f_nll`, `val_sm1s_nll`, `val_sm1s_ece_uncal`, and
      `val_sm1s_ece_at_t1f`.
    """
    raw_l_rows, sm_l_rows, m_rows, y_rows = [], [], [], []
    for rec in val_clip_records:
        raw_logits = rec["raw_logits"]
        masks_map = rec["masks"]
        tids_map = rec["tids"]
        labels = rec["labels"]
        fps = float(rec.get("fps", 59.94))
        shots = rec.get("shots")

        sm_logits = _smooth_raw_logits_logspace(
            raw_logits_by_frame=raw_logits,
            masks_by_frame=masks_map,
            tids_by_frame=tids_map,
            fps=fps,
            temporal_win_s=temporal_win_s,
            shots=shots,
        )
        for fi in sorted(labels.keys()):
            if fi not in raw_logits or fi not in sm_logits:
                continue
            tid = int(labels[fi][0]) if isinstance(labels[fi], (tuple, list)) else int(labels[fi])
            tids = tids_map.get(fi, [])
            if tid not in tids:
                continue
            raw_l_rows.append(raw_logits[fi])
            sm_l_rows.append(sm_logits[fi])
            m_rows.append(masks_map[fi])
            y_rows.append(tids.index(tid))

    if not y_rows:
        return 1.0, {
            "n_val": 0,
            "temperature_sm1s": 1.0,
            "temperature_1f": 1.0,
            "val_1f_ece": float("nan"),
            "val_sm1s_ece": float("nan"),
            "val_1f_nll": float("nan"),
            "val_sm1s_nll": float("nan"),
            "val_sm1s_ece_uncal": float("nan"),
            "val_sm1s_ece_at_t1f": float("nan"),
        }

    L_1f = np.stack(raw_l_rows, axis=0).astype(np.float32)
    L_sm = np.stack(sm_l_rows, axis=0).astype(np.float32)
    M_va = np.stack(m_rows, axis=0).astype(np.float32)
    y_va = np.asarray(y_rows, dtype=np.int64)

    T_1f = _fit_temperature_on_val(L_1f, M_va, y_va, min_temp=min_temp, max_temp=max_temp)
    T_sm1s = _fit_temperature_on_val(L_sm, M_va, y_va, min_temp=min_temp, max_temp=max_temp)

    ev_1f_at_tsm = evaluate_prob_predictions(_logits_to_probs_np(L_1f, M_va, T_sm1s), y_va)
    ev_sm_at_tsm = evaluate_prob_predictions(_logits_to_probs_np(L_sm, M_va, T_sm1s), y_va)
    ev_sm_uncal = evaluate_prob_predictions(_logits_to_probs_np(L_sm, M_va, 1.0), y_va)
    ev_sm_at_t1f = evaluate_prob_predictions(_logits_to_probs_np(L_sm, M_va, T_1f), y_va)

    return float(T_sm1s), {
        "n_val": int(len(y_va)),
        "temperature_sm1s": float(T_sm1s),
        "temperature_1f": float(T_1f),
        "val_1f_ece": float(ev_1f_at_tsm["ece"]),
        "val_sm1s_ece": float(ev_sm_at_tsm["ece"]),
        "val_1f_nll": float(ev_1f_at_tsm["nll"]),
        "val_sm1s_nll": float(ev_sm_at_tsm["nll"]),
        "val_1f_top1": float(ev_1f_at_tsm["top1"]),
        "val_sm1s_top1": float(ev_sm_at_tsm["top1"]),
        "val_sm1s_ece_uncal": float(ev_sm_uncal["ece"]),
        "val_sm1s_ece_at_t1f": float(ev_sm_at_t1f["ece"]),
    }


def export_onnx_model(
    wrapper_module,
    onnx_path: Path,
    sample_feats: np.ndarray,
    sample_mask: np.ndarray,
) -> dict[str, Any]:
    """Export self-contained Opset-17 ONNX model and verify PyTorch vs ONNX parity & latency.

    Inputs:
      wrapper_module: `BallHandlerOnnxModule` in eval mode
      onnx_path: destination `.onnx` path (single self-contained file, zero external data)
      sample_feats: `(B, 10, 21)` float32 verification input
      sample_mask: `(B, 10)` float32 verification mask
    Returns:
      dict with `size_bytes`, `opset`, `max_abs_diff`, `latency_ms_per_frame`.
    """
    import onnx
    import onnxruntime as ort
    import torch

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper_module.eval().cpu()

    dummy_x = torch.from_numpy(sample_feats[:4].astype(np.float32))
    dummy_m = torch.from_numpy(sample_mask[:4].astype(np.float32))

    import warnings
    # Use deterministic single-file TorchScript Opset-17 export (no external .data sidecar)
    export_kwargs: dict[str, Any] = dict(
        input_names=["feats", "mask"],
        output_names=["probs"],
        dynamic_axes={"feats": {0: "batch"}, "mask": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(wrapper_module, (dummy_x, dummy_m), str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper_module, (dummy_x, dummy_m), str(onnx_path), **export_kwargs)

    # Validate ONNX graph integrity
    m_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(m_onnx)
    opsets = [o.version for o in m_onnx.opset_import]

    # Verify numerical parity against PyTorch across dynamic batch sizes
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    for b_sz in (1, 7, min(256, len(sample_feats))):
        xf = np.ascontiguousarray(sample_feats[:b_sz].astype(np.float32))
        xm = np.ascontiguousarray(sample_mask[:b_sz].astype(np.float32))
        with torch.no_grad():
            pt_out = wrapper_module(torch.from_numpy(xf), torch.from_numpy(xm)).numpy()
        ort_out = sess.run(["probs"], {"feats": xf, "mask": xm})[0]
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_diff = max(max_diff, diff)

    # Benchmark batched CPU ORT latency (B=256)
    bench_x = np.ascontiguousarray(np.resize(sample_feats, (256, MAX_PLAYERS, NUM_FEATURES)).astype(np.float32))
    bench_m = np.ascontiguousarray(np.resize(sample_mask, (256, MAX_PLAYERS)).astype(np.float32))
    for _ in range(10):
        sess.run(["probs"], {"feats": bench_x, "mask": bench_m})
    iters = 80
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(["probs"], {"feats": bench_x, "mask": bench_m})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_frame = elapsed_ms / float(iters * 256)

    return {
        "size_bytes": int(onnx_path.stat().st_size),
        "opset": opsets,
        "max_abs_diff": max_diff,
        "latency_ms_per_frame": ms_per_frame,
    }


# =============================================================================
# 4. Reproducible Zero-Leakage Training & Evaluation Pipeline
# =============================================================================

def _format_eval_line(label: str, ev: dict[str, Any]) -> str:
    p50 = ev["thr"][0.50]
    p58 = ev["thr"][0.58]
    p65 = ev["thr"][0.65]
    return (
        f"  {label:28s} (n={ev['n']:4d}): NLL={ev['nll']:.3f} | "
        f"Top1={100*ev['top1']:5.1f}% Top2={100*ev['top2']:5.1f}% | ECE={ev['ece']:.3f} | "
        f"P>=.50: {100*p50['cov']:4.1f}%/{100*p50['prec']:5.1f}% | "
        f"P>=.58: {100*p58['cov']:4.1f}%/{100*p58['prec']:5.1f}% | "
        f"P>=.65: {100*p65['cov']:4.1f}%/{100*p65['prec']:5.1f}%"
    )


def _parse_clip_list(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Parse comma-separated clip IDs/paths into a clean deduplicated list."""
    if raw is None:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for item in items:
        for tok in str(item).split(","):
            s = tok.strip()
            if s and s not in out:
                out.append(s)
    return out


def _resolve_clip_dir(clip_spec: str, cache_root: Path) -> Path:
    """Resolve a clip ID (under `cache_root`) or direct filesystem path, enforcing `wasdal_seg` guard."""
    p = Path(clip_spec)
    cdir = p if p.is_dir() else (cache_root / clip_spec)
    _guard_clip_dir(cdir)
    if not cdir.is_dir():
        raise FileNotFoundError(f"ClipBundle directory not found: {cdir}")
    return cdir


def _score_clip_raw_logits(
    scorer,
    feats_map: dict[int, np.ndarray],
    masks_map: dict[int, np.ndarray],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    batch_size: int = 512,
) -> dict[int, np.ndarray]:
    """Run PyTorch `scorer` over all frames of a clip to obtain raw unscaled `(10,)` logits."""
    import torch

    frames = sorted(feats_map.keys())
    if not frames:
        return {}
    X = np.stack([feats_map[fi] for fi in frames], axis=0).astype(np.float32)
    M = np.stack([masks_map[fi] for fi in frames], axis=0).astype(np.float32)
    Xn = ((X - feat_mean) / feat_std) * M[:, :, None]
    out: dict[int, np.ndarray] = {}
    scorer.eval()
    with torch.no_grad():
        for st in range(0, len(frames), batch_size):
            ed = min(len(frames), st + batch_size)
            lg = scorer(torch.from_numpy(Xn[st:ed]), torch.from_numpy(M[st:ed])).cpu().numpy().astype(np.float32)
            for bi, fi in enumerate(frames[st:ed]):
                out[fi] = lg[bi]
    return out


def evaluate_onnx_model(
    model_path: Path | str | None = None,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    temporal_win_s: float = 1.0,
    eval_clips: list[str] | None = None,
    metrics_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate exported ONNX model logging BOTH `1f ECE` and `sm1s ECE`.

    When `eval_clips` is None, runs the standard benchmark on held-out `was-dal S18..S23`,
    `S00` dead-ball, and 100% zero-shot `bos-det`. When `eval_clips` is provided, evaluates
    every requested clip in full and reports both `1f` and `sm1s` metrics.
    """
    resolved_model = resolve_ball_handler_onnx(model_path)

    def _score_label_set(probs_by_fi, label_dict, tracks_map):
        p_rows, y_rows = [], []
        for fi in sorted(label_dict.keys()):
            pmap = probs_by_fi.get(fi)
            if not pmap:
                continue
            tid = label_dict[fi][0]
            if tid not in pmap:
                continue
            tids = [int(p[0]) for p in tracks_map[fi][:MAX_PLAYERS] if int(p[0]) in pmap]
            if tid not in tids:
                continue
            row = np.zeros(MAX_PLAYERS, dtype=np.float32)
            for k, t_i in enumerate(tids):
                row[k] = pmap[t_i]
            p_rows.append(row)
            y_rows.append(tids.index(tid))
        if not p_rows:
            return {"n": 0, "nll": float("nan"), "top1": float("nan"), "top2": float("nan"), "ece": float("nan"), "thr": {}}
        return evaluate_prob_predictions(np.stack(p_rows, axis=0), np.asarray(y_rows, dtype=np.int64))

    if eval_clips:
        res: dict[str, Any] = {"model": str(resolved_model), "temporal_win_s": float(temporal_win_s), "clips": {}}
        print(f"\n=== Stage 3 ONNX Multi-Clip Evaluation ({resolved_model.name}, temporal_win_s={temporal_win_s:.1f}s) ===", flush=True)
        for spec in eval_clips:
            cdir = _resolve_clip_dir(spec, cache_root)
            bd = load_clip_bundle_bvbin(cdir)
            p_1f = predict_clip_carrier_probs(
                bd["tracks"], bd["fwd_h"], resolved_model, (COURT_LENGTH_M, COURT_WIDTH_M),
                bd["fps"], temporal_win_s=0.0, fw=bd["w"], fh=bd["h"], shots=bd["shots"],
            )
            p_sm = predict_clip_carrier_probs(
                bd["tracks"], bd["fwd_h"], resolved_model, (COURT_LENGTH_M, COURT_WIDTH_M),
                bd["fps"], temporal_win_s=temporal_win_s, fw=bd["w"], fh=bd["h"], shots=bd["shots"],
            )
            t2, bh = harvest_purified_carrier_labels(bd)
            comb = dict(bh)
            comb.update(t2)
            ev_1f = _score_label_set(p_1f, comb, bd["tracks"])
            ev_sm = _score_label_set(p_sm, comb, bd["tracks"])
            cid = bd["clip_id"]
            res["clips"][cid] = {
                "1f": ev_1f,
                "sm1s": ev_sm,
                "1f_ece": ev_1f["ece"],
                "sm1s_ece": ev_sm["ece"],
            }
            if ev_1f["n"] > 0:
                print(_format_eval_line(f"{cid[:20]} (1f)", ev_1f), flush=True)
                print(_format_eval_line(f"{cid[:20]} (sm1s)", ev_sm), flush=True)
        if metrics_json is not None:
            Path(metrics_json).parent.mkdir(parents=True, exist_ok=True)
            Path(metrics_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    wd_dir = cache_root / "2025-01-27-was-vs-dal_18m"
    bd_dir = cache_root / "nba_20241212_q02_wide01"
    wd = load_clip_bundle_bvbin(wd_dir)
    bd = load_clip_bundle_bvbin(bd_dir)

    t0 = time.perf_counter()
    wd_probs_1f = predict_clip_carrier_probs(
        wd["tracks"], wd["fwd_h"], resolved_model, (COURT_LENGTH_M, COURT_WIDTH_M),
        wd["fps"], temporal_win_s=0.0, fw=wd["w"], fh=wd["h"], shots=wd["shots"],
    )
    wd_probs_sm = predict_clip_carrier_probs(
        wd["tracks"], wd["fwd_h"], resolved_model, (COURT_LENGTH_M, COURT_WIDTH_M),
        wd["fps"], temporal_win_s=temporal_win_s, fw=wd["w"], fh=wd["h"], shots=wd["shots"],
    )
    t_wd = time.perf_counter() - t0

    bd_probs_1f = predict_clip_carrier_probs(
        bd["tracks"], bd["fwd_h"], resolved_model, (COURT_LENGTH_M, COURT_WIDTH_M),
        bd["fps"], temporal_win_s=0.0, fw=bd["w"], fh=bd["h"], shots=bd["shots"],
    )
    bd_probs_sm = predict_clip_carrier_probs(
        bd["tracks"], bd["fwd_h"], resolved_model, (COURT_LENGTH_M, COURT_WIDTH_M),
        bd["fps"], temporal_win_s=temporal_win_s, fw=bd["w"], fh=bd["h"], shots=bd["shots"],
    )

    wd_t2, wd_bh = harvest_purified_carrier_labels(wd)
    wd_comb = dict(wd_bh)
    wd_comb.update(wd_t2)
    va_all = {fi: v for fi, v in wd_comb.items() if v[2] >= 18}
    va_t2 = {fi: v for fi, v in wd_t2.items() if v[2] >= 18}
    va_bh = {fi: v for fi, v in wd_bh.items() if v[2] >= 18}

    bd_t2, bd_bh = harvest_purified_carrier_labels(bd)
    bd_comb = dict(bd_bh)
    bd_comb.update(bd_t2)

    res = {
        "model": str(resolved_model),
        "wasdal_val_1f": _score_label_set(wd_probs_1f, va_all, wd["tracks"]),
        "wasdal_val_sm": _score_label_set(wd_probs_sm, va_all, wd["tracks"]),
        "wasdal_val_sm_t2": _score_label_set(wd_probs_sm, va_t2, wd["tracks"]),
        "wasdal_val_sm_bh": _score_label_set(wd_probs_sm, va_bh, wd["tracks"]),
        "bosdet_zeroshot_1f": _score_label_set(bd_probs_1f, bd_comb, bd["tracks"]),
        "bosdet_zeroshot_sm": _score_label_set(bd_probs_sm, bd_comb, bd["tracks"]),
        "bosdet_zeroshot_sm_t2": _score_label_set(bd_probs_sm, bd_t2, bd["tracks"]),
        "bosdet_zeroshot_sm_bh": _score_label_set(bd_probs_sm, bd_bh, bd["tracks"]) if bd_bh else None,
    }
    res["summary_ece"] = {
        "wasdal_val_1f_ece": res["wasdal_val_1f"]["ece"],
        "wasdal_val_sm1s_ece": res["wasdal_val_sm"]["ece"],
        "bosdet_zeroshot_1f_ece": res["bosdet_zeroshot_1f"]["ece"],
        "bosdet_zeroshot_sm1s_ece": res["bosdet_zeroshot_sm"]["ece"],
    }

    # S00 dead-ball [14763..15539] false-trigger audit with live-play kinematic gate
    wd_spds = compute_frame_mean_player_speeds(wd["tracks"], fps=wd["fps"])
    s00_frames = [fi for fi in range(14763, 15540) if fi in wd_probs_sm]
    s00_gap_mean_spd = float(np.mean([wd_spds.get(fi, 0.0) for fi in s00_frames])) if s00_frames else 0.0
    s00_ungated_58 = sum(1 for fi in s00_frames if max(wd_probs_sm[fi].values()) >= 0.58)
    s00_gated_58 = (
        s00_ungated_58 if s00_gap_mean_spd >= LIVE_PLAY_MIN_SPEED_MPS else 0
    )
    res["s00_dead"] = {
        "frames": len(s00_frames),
        "gap_mean_speed_mps": s00_gap_mean_spd,
        "ungated_p58": s00_ungated_58,
        "gated_p58": s00_gated_58,
    }

    print(f"\n=== Stage 3 ONNX Evaluation ({resolved_model.name}, temporal_win_s={temporal_win_s:.1f}s) ===", flush=True)
    print(f"  Full was-dal_18m (34,714 f) 2x end-to-end feature+ORT+smooth time: {t_wd:.2f}s", flush=True)
    print(_format_eval_line("was-dal S18..23 VAL (1f)", res["wasdal_val_1f"]), flush=True)
    print(_format_eval_line("was-dal S18..23 VAL (sm1s)", res["wasdal_val_sm"]), flush=True)
    print(_format_eval_line("  |- VAL Clean Tier-2 (sm1s)", res["wasdal_val_sm_t2"]), flush=True)
    print(_format_eval_line("  |- VAL Hidden Brack (sm1s)", res["wasdal_val_sm_bh"]), flush=True)
    print(_format_eval_line("bos-det ZERO-SHOT (1f)", res["bosdet_zeroshot_1f"]), flush=True)
    print(_format_eval_line("bos-det ZERO-SHOT (sm1s)", res["bosdet_zeroshot_sm"]), flush=True)
    print(_format_eval_line("  |- bos-det Tier-2 (sm1s)", res["bosdet_zeroshot_sm_t2"]), flush=True)
    if res["bosdet_zeroshot_sm_bh"] is not None:
        print(_format_eval_line("  |- bos-det Hidden (sm1s)", res["bosdet_zeroshot_sm_bh"]), flush=True)
    print(
        f"  S00 Dead-Ball [14763..15539] ({len(s00_frames)} f): gap_mean_speed={s00_gap_mean_spd:.3f} m/s "
        f"(gate >= {LIVE_PLAY_MIN_SPEED_MPS:.2f}) -> gated triggers = {s00_gated_58}/{len(s00_frames)} "
        f"(ungated P>=0.58: {s00_ungated_58}/{len(s00_frames)})",
        flush=True,
    )
    if metrics_json is not None:
        Path(metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def train_and_export(
    cache_root: Path = DEFAULT_CACHE_ROOT,
    onnx_path: Path | None = None,
    hidden: int = 24,
    dropout: float = 0.40,
    weight_decay: float = 0.40,
    noise_std: float = 0.20,
    lr: float = 3e-3,
    epochs: int = 80,
    batch_size: int = 256,
    seeds: tuple[int, ...] = (42, 137, 2025),
    temporal_win_s: float = 1.0,
    train_clips: list[str] | None = None,
    val_clips: list[str] | None = None,
    metrics_json: Path | None = None,
) -> dict[str, Any]:
    """Train on single or multiple arenas, calibrate temperature T on post-smoothing `sm1s` logits, and export Opset-17 ONNX.

    Preserves 21-dim active-rim & team-permutation invariant features, `<= 4K` parameters,
    zero `wasdal_seg` access, and backward compatibility with legacy single-clip S00..S17 / S18..S23 split.
    """
    _, CompactEnsembleScorer, BallHandlerOnnxModule = _build_torch_models()

    tr_specs = _parse_clip_list(train_clips)
    va_specs = _parse_clip_list(val_clips)
    out_onnx = Path(onnx_path) if onnx_path is not None else (DEFAULT_V2_ONNX_PATH if tr_specs else DEFAULT_ONNX_PATH)

    X_tr_list, M_tr_list, y_tr_list, w_tr_list = [], [], [], []
    X_va_list, M_va_list, y_va_list = [], [], []
    val_clip_bundles: list[dict[str, Any]] = []
    tr_summary: list[str] = []
    va_summary: list[str] = []

    if not tr_specs:
        # Backward-compatible legacy single-clip zero-leakage split: was-dal_18m S00..S17 train / S18..S23 val
        wd_dir = cache_root / "2025-01-27-was-vs-dal_18m"
        print(f"[Train] Loading was-dal_18m from {wd_dir} (ZERO bos-det / ZERO wasdal_seg access)...", flush=True)
        wd = load_clip_bundle_bvbin(wd_dir)

        t0 = time.perf_counter()
        feats_map, masks_map, tids_map = extract_frame_player_features(
            wd["tracks"], wd["fwd_h"], (COURT_LENGTH_M, COURT_WIDTH_M), wd["fps"], wd["w"], wd["h"]
        )
        print(f"[Train] Extracted F={NUM_FEATURES} invariant features for {len(feats_map)} frames in {time.perf_counter()-t0:.2f}s", flush=True)

        tier2, bh = harvest_purified_carrier_labels(wd)
        comb = dict(bh)
        comb.update(tier2)

        tr_labels = {fi: v for fi, v in comb.items() if v[2] <= 17}
        va_labels = {fi: v for fi, v in comb.items() if v[2] >= 18}
        X_tr, M_tr, y_tr, _, src_tr = _build_supervised_arrays(tr_labels, feats_map, masks_map, tids_map)
        X_va, M_va, y_va, _, src_va = _build_supervised_arrays(va_labels, feats_map, masks_map, tids_map)

        n_t2 = src_tr.count("tier2")
        n_bh = src_tr.count("bracket")
        if len(y_tr) > 0:
            w_tr = np.array([1.0 if s == "tier2" else (n_t2 / max(1, n_bh)) for s in src_tr], dtype=np.float32)
            X_tr_list.append(X_tr)
            M_tr_list.append(M_tr)
            y_tr_list.append(y_tr)
            w_tr_list.append(w_tr)
            tr_summary.append(f"{wd['clip_id']}:S00..S17({len(y_tr)})")
        if len(y_va) > 0:
            X_va_list.append(X_va)
            M_va_list.append(M_va)
            y_va_list.append(y_va)
            val_clip_bundles.append({
                "clip_id": wd["clip_id"],
                "feats": feats_map,
                "masks": masks_map,
                "tids": tids_map,
                "labels": va_labels,
                "fps": wd["fps"],
                "shots": wd["shots"],
            })
            va_summary.append(f"{wd['clip_id']}:S18..S23({len(y_va)})")
        print(
            f"[Train] Zero-leakage split: S00..S17 train={len(y_tr)} (tier2={n_t2}, bracket_hidden={n_bh}) | "
            f"S18..S23 val={len(y_va)} (tier2={src_va.count('tier2')}, bracket_hidden={src_va.count('bracket')})",
            flush=True,
        )
    else:
        # Multi-clip arena-disjoint training & validation mode (Phase 2C)
        tr_dirs = [_resolve_clip_dir(s, cache_root) for s in tr_specs]
        va_dirs = [_resolve_clip_dir(s, cache_root) for s in va_specs]
        overlap = {p.resolve() for p in tr_dirs} & {p.resolve() for p in va_dirs}
        if overlap:
            raise ValueError(f"Train/Val clip overlap forbidden for zero-leakage multi-clip training: {overlap}")

        print(f"[Train Multi-Clip] train={len(tr_dirs)} clip(s), val={len(va_dirs)} clip(s)", flush=True)
        for cdir in tr_dirs:
            bd = load_clip_bundle_bvbin(cdir)
            feats_map, masks_map, tids_map = extract_frame_player_features(
                bd["tracks"], bd["fwd_h"], (COURT_LENGTH_M, COURT_WIDTH_M), bd["fps"], bd["w"], bd["h"]
            )
            t2, bh = harvest_purified_carrier_labels(bd)
            comb = dict(bh)
            comb.update(t2)
            if not va_dirs and len(bd["shots"]) >= 5:
                # Internal tail-shot holdout ONLY when no explicit --val-clips provided
                cut_si = max(1, int(math.floor(0.80 * len(bd["shots"]))))
                c_tr_lab = {fi: v for fi, v in comb.items() if v[2] < cut_si}
                c_va_lab = {fi: v for fi, v in comb.items() if v[2] >= cut_si}
            else:
                c_tr_lab = comb
                c_va_lab = {}

            if c_tr_lab:
                xc, mc, yc, _, sc = _build_supervised_arrays(c_tr_lab, feats_map, masks_map, tids_map)
                if len(yc) > 0:
                    n_t2 = sc.count("tier2")
                    n_bh = sc.count("bracket")
                    # 50/50 tier2/bracket split (ratio-capped for small counts) + exact sqrt(N_c) clip budget
                    # so multi-arena diversity dominates regardless of tier2:bracket ratio (e.g. ATL vs DAL)
                    if n_t2 > 0 and n_bh > 0:
                        bh_rel = min(max(float(n_t2) / float(n_bh), 1.0 / 8.0), 8.0)
                        raw_wc = np.array([1.0 if s == "tier2" else bh_rel for s in sc], dtype=np.float64)
                    else:
                        raw_wc = np.ones(len(yc), dtype=np.float64)
                    target_clip_w = math.sqrt(max(1.0, float(len(yc))))
                    wc = (raw_wc * (target_clip_w / max(1e-6, float(np.sum(raw_wc))))).astype(np.float32)
                    X_tr_list.append(xc)
                    M_tr_list.append(mc)
                    y_tr_list.append(yc)
                    w_tr_list.append(wc)
                    tr_summary.append(f"{bd['clip_id']}({len(yc)})")
                    print(f"  [Train Clip] {bd['clip_id']}: {len(yc)} frames (tier2={n_t2}, bracket={n_bh})", flush=True)

            if c_va_lab:
                xv, mv, yv, _, _ = _build_supervised_arrays(c_va_lab, feats_map, masks_map, tids_map)
                if len(yv) > 0:
                    X_va_list.append(xv)
                    M_va_list.append(mv)
                    y_va_list.append(yv)
                    val_clip_bundles.append({
                        "clip_id": bd["clip_id"],
                        "feats": feats_map,
                        "masks": masks_map,
                        "tids": tids_map,
                        "labels": c_va_lab,
                        "fps": bd["fps"],
                        "shots": bd["shots"],
                    })
                    va_summary.append(f"{bd['clip_id']}:tail({len(yv)})")

        for cdir in va_dirs:
            bd = load_clip_bundle_bvbin(cdir)
            feats_map, masks_map, tids_map = extract_frame_player_features(
                bd["tracks"], bd["fwd_h"], (COURT_LENGTH_M, COURT_WIDTH_M), bd["fps"], bd["w"], bd["h"]
            )
            t2, bh = harvest_purified_carrier_labels(bd)
            comb = dict(bh)
            comb.update(t2)
            if not comb:
                continue
            xv, mv, yv, _, sv = _build_supervised_arrays(comb, feats_map, masks_map, tids_map)
            if len(yv) == 0:
                continue
            X_va_list.append(xv)
            M_va_list.append(mv)
            y_va_list.append(yv)
            val_clip_bundles.append({
                "clip_id": bd["clip_id"],
                "feats": feats_map,
                "masks": masks_map,
                "tids": tids_map,
                "labels": comb,
                "fps": bd["fps"],
                "shots": bd["shots"],
            })
            va_summary.append(f"{bd['clip_id']}({len(yv)})")
            print(f"  [Val Clip]   {bd['clip_id']}: {len(yv)} frames (tier2={sv.count('tier2')}, bracket={sv.count('bracket')})", flush=True)

    if not X_tr_list or not X_va_list:
        raise RuntimeError(f"Insufficient training ({len(X_tr_list)}) or validation ({len(X_va_list)}) data.")

    X_tr = np.concatenate(X_tr_list, axis=0)
    M_tr = np.concatenate(M_tr_list, axis=0)
    y_tr = np.concatenate(y_tr_list, axis=0)
    w_tr = np.concatenate(w_tr_list, axis=0)
    w_tr = w_tr / max(1e-6, float(np.mean(w_tr)))
    X_va = np.concatenate(X_va_list, axis=0)
    M_va = np.concatenate(M_va_list, axis=0)
    y_va = np.concatenate(y_va_list, axis=0)

    # Compute standardization statistics strictly on TRAIN valid player rows
    valid_pts = X_tr[M_tr > 0.5]
    feat_mean = valid_pts.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(valid_pts.std(axis=0), 1e-4).astype(np.float32)

    members = []
    for sd in seeds:
        m_i, vnll_i = _train_single_member(
            X_tr, M_tr, y_tr, w_tr, X_va, M_va, y_va, feat_mean, feat_std,
            hidden=hidden, dropout=dropout, weight_decay=weight_decay,
            noise_std=noise_std, lr=lr, epochs=epochs, batch_size=batch_size, seed=sd,
        )
        print(f"  Member seed={sd:4d}: best val 1f NLL={vnll_i:.4f}", flush=True)
        members.append(m_i)

    scorer = CompactEnsembleScorer(members) if len(members) > 1 else members[0]
    scorer.eval()
    n_params = sum(p.numel() for p in scorer.parameters())
    assert n_params <= 4000, f"Model exceeded 4K parameter cap: {n_params}"

    # Fit scalar temperature T strictly on POST-SMOOTHING (`sm1s`) validation logits
    val_logit_records = []
    for vb in val_clip_bundles:
        raw_lg = _score_clip_raw_logits(scorer, vb["feats"], vb["masks"], feat_mean, feat_std)
        val_logit_records.append({
            "raw_logits": raw_lg,
            "masks": vb["masks"],
            "tids": vb["tids"],
            "labels": vb["labels"],
            "fps": vb["fps"],
            "shots": vb["shots"],
        })
    T_cal, cal_diag = fit_sm1s_temperature(
        val_clip_records=val_logit_records,
        temporal_win_s=temporal_win_s,
        min_temp=0.15,
        max_temp=10.0,
    )
    print(
        f"[Calib sm1s] params={n_params} (<= 4000) | T_sm1s={T_cal:.4f} (vs T_1f={cal_diag['temperature_1f']:.4f}) | "
        f"val 1f ECE={cal_diag['val_1f_ece']:.4f} | val sm1s ECE={cal_diag['val_sm1s_ece']:.4f} "
        f"(uncal={cal_diag['val_sm1s_ece_uncal']:.4f}, at_T1f={cal_diag['val_sm1s_ece_at_t1f']:.4f})",
        flush=True,
    )

    wrapper = BallHandlerOnnxModule(scorer, feat_mean, feat_std, T_cal)
    export_info = export_onnx_model(wrapper, out_onnx, X_va, M_va)
    print(
        f"[ONNX] Exported {out_onnx} | size={export_info['size_bytes']/1024:.1f} KiB | "
        f"opset={export_info['opset']} | parity max_abs_diff={export_info['max_abs_diff']:.2e} | "
        f"CPU ORT latency={export_info['latency_ms_per_frame']:.4f} ms/frame",
        flush=True,
    )
    assert export_info["max_abs_diff"] < 1e-4, f"ONNX parity exceeded 1e-4: {export_info['max_abs_diff']}"

    eval_res = evaluate_onnx_model(
        model_path=out_onnx,
        cache_root=cache_root,
        temporal_win_s=temporal_win_s,
        eval_clips=va_specs if va_specs else None,
    )
    result = {
        "model": str(out_onnx),
        "params": n_params,
        "train_clips": tr_summary,
        "val_clips": va_summary,
        "temperature": T_cal,
        "calibration": cal_diag,
        "val_1f_ece": cal_diag["val_1f_ece"],
        "val_sm1s_ece": cal_diag["val_sm1s_ece"],
        "export": export_info,
        "eval": eval_res,
    }
    if metrics_json is not None:
        Path(metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[Metrics] Wrote calibration & eval JSON -> {metrics_json}", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3 Risk-Hardened Ball-Handler Network (--train / --eval)")
    ap.add_argument("--train", action="store_true", help="Train, calibrate temperature on post-smoothing sm1s logits, export ONNX, and evaluate")
    ap.add_argument("--eval", action="store_true", help="Evaluate exported ONNX (auto-resolves v2 -> v1 when --onnx omitted)")
    ap.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT, help="Cache root directory (default: bin/data/cache)")
    ap.add_argument("--onnx", type=Path, default=None, help="ONNX output/input path (default: auto v2->v1 for --eval; v2 for --train-clips else v1)")
    ap.add_argument("--train-clips", default="", help="Comma-separated ClipBundle IDs/paths for multi-clip Phase 2C training")
    ap.add_argument("--val-clips", default="", help="Comma-separated arena-disjoint ClipBundle IDs/paths for validation & sm1s temperature calibration")
    ap.add_argument("--eval-clips", default="", help="Optional comma-separated ClipBundle IDs/paths for --eval")
    ap.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON path to record 1f ECE, sm1s ECE, temperature, and eval stats")
    ap.add_argument("--temporal-win-s", type=float, default=1.0, help="Temporal smoothing half-window in seconds (default: 1.0)")
    args = ap.parse_args()

    if not args.train and not args.eval:
        ap.print_help()
        return 0
    tr_list = _parse_clip_list(args.train_clips)
    va_list = _parse_clip_list(args.val_clips)
    ev_list = _parse_clip_list(args.eval_clips)
    if args.train:
        train_and_export(
            cache_root=args.cache_root,
            onnx_path=args.onnx,
            temporal_win_s=args.temporal_win_s,
            train_clips=tr_list or None,
            val_clips=va_list or None,
            metrics_json=args.metrics_json,
        )
    elif args.eval:
        evaluate_onnx_model(
            model_path=args.onnx,
            cache_root=args.cache_root,
            temporal_win_s=args.temporal_win_s,
            eval_clips=ev_list or None,
            metrics_json=args.metrics_json,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
