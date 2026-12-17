"""Basketball leather/floor-contrast gating, ROI cropping, and rescan_v3 job planning/filtering."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .config import (
    COURT_L,
    COURT_W,
    RESCAN_CKPT_VERSION,
    RESCAN_V3_CROP_H,
    RESCAN_V3_CROP_W,
    RESCAN_V3_DEAD_BALL_GAP_S,
    RESCAN_V3_EDGE_MIN_GAP_S,
    RESCAN_V3_EDGE_MIN_SPEED_MPS,
    RESCAN_V3_GATE_HIGH_CF,
    RESCAN_V3_GATE_HIGH_WARMTH,
    RESCAN_V3_GATE_RADIUS_PX,
    RESCAN_V3_GATE_VERY_HIGH_CF,
    RESCAN_V3_LONG_GAP_S,
    RESCAN_V3_MIN_GAP_S,
    RESCAN_V3_MIN_LIVE_SPEED_MPS,
)
from vision.jersey import normalize_floor_palette  # noqa: E402


def _ball_warm_pixel_mask(rgb_pixels: np.ndarray, lab_pixels: np.ndarray | None = None) -> np.ndarray:
    """Return boolean mask of basketball leather warmth pixels via RGB OR cool-lit Lab chroma.

    Combines classic warm orange/brown RGB `(r>=g+9)&(g>=b+2)&(r-b>=24)&(r>=65)` with OpenCV
    uint8 CIE Lab leather chroma warmth `(a>=138)&(b>=132)&(40<=L<=155)` so cool/grey NBA Cup
    basketballs (e.g. SAC `Lab=(84,146,136)`) pass while grey/blue/white/dark/pale-wood non-ball
    pixels stay rejected.
    """
    p16 = rgb_pixels.astype(np.int16)
    r, g, b = p16[..., 0], p16[..., 1], p16[..., 2]
    rgb_warm = (r >= g + 9) & (g >= b + 2) & ((r - b) >= 24) & (r >= 65)
    if lab_pixels is None:
        if rgb_pixels.ndim == 2:
            lab_pixels = cv2.cvtColor(rgb_pixels.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]
        else:
            lab_pixels = cv2.cvtColor(rgb_pixels, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = lab_pixels[..., 0], lab_pixels[..., 1], lab_pixels[..., 2]
    lab_warm = (a_ch >= 138) & (b_ch >= 132) & (l_ch >= 40) & (l_ch <= 155)
    return rgb_warm | lab_warm


def ball_warmth_rgb(rgb: np.ndarray, cx: float, cy: float, bw: float, bh: float) -> float:
    """Compute basketball leather warmth fraction in [0, 1] inside a candidate patch (px)."""
    fh, fw = rgb.shape[:2]
    rx, ry = max(2, int(round(bw * 0.30))), max(2, int(round(bh * 0.30)))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - rx), min(fw, ix + rx + 1)
    y0, y1 = max(0, iy - ry), min(fh, iy + ry + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    patch_u8 = rgb[y0:y1, x0:x1]
    return float(_ball_warm_pixel_mask(patch_u8).mean())


def ball_floor_contrast_score(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    floor_palette: np.ndarray | None = None,
    floor_tols: float | np.ndarray = 20.0,
) -> float:
    """Compute relative local & court floor-contrast gated basketball appearance score in [0, 1].

    Replaces the absolute orange `ball_warmth_rgb()` bypass so warm/orange/red NBA Cup or
    PHX/ATL/MIA floors do not trigger mass false positives, while genuine basketballs on
    standard wood, dark arenas (DET), or cool NBA Cup courts (SAC) still pass cleanly.

    Inputs:
      rgb: uint8 RGB video frame `(H, W, 3)` in image pixel coordinates.
      cx, cy, bw, bh: candidate ball center and box size in image pixels.
      floor_palette: optional 1D `(3,)` or 2D `(K, 3)` multi-modal court floor centroids in
                     OpenCV uint8 Lab (`L,a,b in [0..255]`).
      floor_tols: scalar or `(K,)` per-cluster Lab tolerances.
    Returns:
      Calibrated score in `[0.0, 1.0]` combining warm leather appearance with local annular
      background Lab contrast and multi-modal floor-palette separation.
    """
    fh, fw = rgb.shape[:2]
    rx = max(2, int(round(bw * 0.30)))
    ry = max(2, int(round(bh * 0.30)))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - rx), min(fw, ix + rx + 1)
    y0, y1 = max(0, iy - ry), min(fh, iy + ry + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    core_rgb = rgb[y0:y1, x0:x1]
    core_lab_u8 = cv2.cvtColor(core_rgb, cv2.COLOR_RGB2LAB)
    raw_warmth = float(_ball_warm_pixel_mask(core_rgb, lab_pixels=core_lab_u8).mean())
    if raw_warmth <= 1e-6:
        return 0.0

    core_lab = core_lab_u8.reshape(-1, 3).astype(np.float32)
    lab_core = np.median(core_lab, axis=0)

    # 1. Local annular surround contrast (suppresses uniform orange/red floor patches)
    ox = max(rx + 4, int(round(bw * 1.20)))
    oy = max(ry + 4, int(round(bh * 1.20)))
    ax0, ax1 = max(0, ix - ox), min(fw, ix + ox + 1)
    ay0, ay1 = max(0, iy - oy), min(fh, iy + oy + 1)
    outer_rgb = rgb[ay0:ay1, ax0:ax1]
    ring_mask = np.ones(outer_rgb.shape[:2], dtype=np.bool_)
    in_x0 = max(0, (ix - max(rx + 1, int(round(bw * 0.55)))) - ax0)
    in_x1 = min(outer_rgb.shape[1], (ix + max(rx + 1, int(round(bw * 0.55))) + 1) - ax0)
    in_y0 = max(0, (iy - max(ry + 1, int(round(bh * 0.55)))) - ay0)
    in_y1 = min(outer_rgb.shape[0], (iy + max(ry + 1, int(round(bh * 0.55))) + 1) - ay0)
    if in_x1 > in_x0 and in_y1 > in_y0:
        ring_mask[in_y0:in_y1, in_x0:in_x1] = False

    local_gate = 1.0
    has_ring = False
    d_local = 0.0
    ring_warmth = 0.0
    if int(ring_mask.sum()) >= 12:
        has_ring = True
        ring_pix = outer_rgb[ring_mask]
        ring_lab_u8 = cv2.cvtColor(ring_pix.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0]
        ring_warmth = float(_ball_warm_pixel_mask(ring_pix, lab_pixels=ring_lab_u8).mean())
        ring_lab = ring_lab_u8.astype(np.float32)
        lab_ring = np.median(ring_lab, axis=0)
        d_local = float(np.linalg.norm(lab_core - lab_ring))
        local_gate = float(np.clip((d_local - 10.0) / 16.0, 0.0, 1.0))
        if ring_warmth >= 0.35:
            # Surrounding patch is itself warm/orange (e.g. PHX/NBA Cup floor): require strong Lab separation
            local_gate *= float(np.clip((d_local - 16.0) / 18.0, 0.0, 1.0))
            if raw_warmth <= ring_warmth + 0.12 and d_local < 24.0:
                local_gate = 0.0

    # 2. Multi-modal court floor-palette distance gate (in OpenCV uint8 Lab)
    # Exclude dark floor clusters (L < 105, e.g. DET dark apron Lab=(71,152,136.5)) that collide
    # with genuine leather basketballs while keeping ALL bright wood & warm/orange court clusters
    # (L >= 105, e.g. PHX/MEM maple & NBA Cup orange) active. Bypass only when an isolated dark/mid
    # leather ball (L < 120) sits against a strongly contrasting cool/non-warm surround (d_local>=28,
    # ring_warmth<0.15, e.g. held over a dark blue jersey).
    floor_gate = 1.0
    strong_nonwarm_surround = has_ring and (d_local >= 28.0) and (ring_warmth < 0.15) and (float(lab_core[0]) < 120.0)
    pal = normalize_floor_palette(floor_palette, floor_tols)
    if pal is not None and not strong_nonwarm_surround:
        centers, tols = pal
        warm_floor_mask = centers[:, 0] >= 105.0
        if np.any(warm_floor_mask):
            centers_w = centers[warm_floor_mask]
            tols_w = tols[warm_floor_mask]
            dists = np.linalg.norm(centers_w - lab_core[None, :], axis=1)
            d_floor_min = float(np.min(dists))
            min_ratio = float(np.min(dists / np.maximum(16.0, tols_w)))
            if d_floor_min < 14.0 or min_ratio < 0.85:
                floor_gate = 0.0
            else:
                floor_gate = float(np.clip((d_floor_min - 14.0) / 16.0, 0.0, 1.0))

    return float(np.clip(raw_warmth * local_gate * floor_gate, 0.0, 1.0))


def compute_active_play_rois(
    players: Sequence[Sequence[Any]],
    fw: int,
    fh: int,
    cw: int,
    ch: int,
    wide_span_px: float = 650.0,
) -> list[tuple[int, int]]:
    """Compute 1 or 2 zoomed ROI crop origins (x0, y0) in image pixels around active on-court play.

    Inputs:
      players: list of on_court_tracks tuples (tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, tlen, est_fl),
               where (bx, by, bw, bh) are pixel bbox coords and (cx, cy) are court coords in meters.
      fw, fh: full video frame width and height in pixels.
      cw, ch: zoomed ROI crop width and height in pixels (e.g. 700 x 490).
      wide_span_px: horizontal pixel span threshold above which a 2nd wing crop is added.

    Returns:
      list of 1 or 2 (x0, y0) integer top-left crop origins in image pixels, clamped to [0..fw-cw] x [0..fh-ch].
    """
    max_x0 = max(0, fw - cw)
    max_y0 = max(0, fh - ch)
    if not players:
        return [(
            int(np.clip(round(fw * 0.5 - cw * 0.5), 0, max_x0)),
            int(np.clip(round(fh * 0.48 - ch * 0.5), 0, max_y0)),
        )]

    px_arr = np.array([float(t[1] + 0.5 * t[3]) for t in players], dtype=np.float64)
    # Bias vertical center slightly toward upper torso / hands / release height
    py_arr = np.array([float(t[2] + 0.38 * t[4]) for t in players], dtype=np.float64)
    cx_m = np.array([float(t[7]) for t in players], dtype=np.float64)
    cy_m = np.array([float(t[8]) for t in players], dtype=np.float64)

    # Weight toward the denser offensive half / paint cluster
    dx = (px_arr[:, None] - px_arr[None, :]) / 220.0
    dy = (py_arr[:, None] - py_arr[None, :]) / 140.0
    dens = np.sum(np.exp(-0.5 * (dx * dx + dy * dy)), axis=1)
    in_paint = ((cx_m <= 6.2) | (cx_m >= COURT_L - 6.2)) & (cy_m >= 3.5) & (cy_m <= COURT_W - 3.5)
    in_off_half = (cx_m <= 9.5) | (cx_m >= COURT_L - 9.5)
    zone_w = np.where(in_paint, 1.45, np.where(in_off_half, 1.20, 1.0))
    weights = dens * zone_w
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-9:
        cx1, cy1 = float(np.mean(px_arr)), float(np.mean(py_arr))
    else:
        cx1 = float(np.sum(weights * px_arr) / w_sum)
        cy1 = float(np.sum(weights * py_arr) / w_sum)

    x0_1 = int(np.clip(round(cx1 - cw * 0.5), 0, max_x0))
    y0_1 = int(np.clip(round(cy1 - ch * 0.5), 0, max_y0))

    x_min = float(px_arr.min())
    x_max = float(px_arr.max())
    if (x_max - x_min) <= wide_span_px or max_x0 == 0:
        return [(x0_1, y0_1)]

    margin = 65.0
    left_out = x_min < (x0_1 + margin)
    right_out = x_max > (x0_1 + cw - margin)
    if left_out and right_out:
        x0_left = int(np.clip(round(x_min - margin), 0, max_x0))
        x0_right = int(np.clip(round(x_max + margin - cw), 0, max_x0))
        mid_x = 0.5 * (x_min + x_max)
        l_pts = py_arr[px_arr <= mid_x]
        r_pts = py_arr[px_arr >= mid_x]
        y0_left = int(np.clip(round((float(np.mean(l_pts)) if len(l_pts) else cy1) - ch * 0.5), 0, max_y0))
        y0_right = int(np.clip(round((float(np.mean(r_pts)) if len(r_pts) else cy1) - ch * 0.5), 0, max_y0))
        primary, secondary = ((x0_right, y0_right), (x0_left, y0_left)) if cx1 >= mid_x else ((x0_left, y0_left), (x0_right, y0_right))
        crops = [primary]
        if abs(secondary[0] - primary[0]) >= 100:
            crops.append(secondary)
        return crops

    crops = [(x0_1, y0_1)]
    if left_out:
        x0_2 = int(np.clip(round(x_min - margin), 0, max_x0))
        l_pts = py_arr[px_arr < x0_1 + margin]
        y0_2 = int(np.clip(round((float(np.mean(l_pts)) if len(l_pts) else cy1) - ch * 0.5), 0, max_y0))
        if abs(x0_2 - x0_1) >= 100:
            crops.append((x0_2, y0_2))
    elif right_out:
        x0_2 = int(np.clip(round(x_max + margin - cw), 0, max_x0))
        r_pts = py_arr[px_arr > x0_1 + cw - margin]
        y0_2 = int(np.clip(round((float(np.mean(r_pts)) if len(r_pts) else cy1) - ch * 0.5), 0, max_y0))
        if abs(x0_2 - x0_1) >= 100:
            crops.append((x0_2, y0_2))
    return crops


def compute_file_sha256(path: Path | None) -> str:
    """Compute streaming SHA-256 hex digest of a file, or `'absent'` if missing."""
    if path is None or not Path(path).is_file():
        return "absent"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_pass_b_track_signature(on_court_tracks: dict[int, list[tuple[Any, ...]]]) -> str:
    """Compute a deterministic SHA-256 signature of Pass B `on_court_tracks` spans & teams.

    Inputs:
      on_court_tracks: `{frame_idx: list[track_tuple]}` where `t[0]` is `tid` and `t[10]` is `team`.
    Returns:
      16-char hex digest summarizing frame count, detection count, and sorted per-track spans.
    """
    spans: dict[int, list[int]] = {}
    total_dets = 0
    for fi, tlist in on_court_tracks.items():
        fi_i = int(fi)
        total_dets += len(tlist)
        for rec in tlist:
            tid = int(rec[0])
            tm = int(rec[10]) if len(rec) > 10 else 0
            cur = spans.get(tid)
            if cur is None:
                spans[tid] = [fi_i, fi_i, 1, tm]
            else:
                if fi_i < cur[0]:
                    cur[0] = fi_i
                if fi_i > cur[1]:
                    cur[1] = fi_i
                cur[2] += 1
    h = hashlib.sha256()
    h.update(f"{len(on_court_tracks)}:{total_dets}:{len(spans)}|".encode("ascii"))
    for tid in sorted(spans.keys()):
        f0, f1, cnt, tm = spans[tid]
        h.update(f"{tid},{f0},{f1},{cnt},{tm};".encode("ascii"))
    return h.hexdigest()[:16]


def compute_rescan_v3_cache_key(
    frame_count: int,
    raw_ball_len: int,
    shots: Sequence[Sequence[int]],
    wasb3f_ckpt_path: Path | None,
    on_court_tracks: dict[int, list[tuple[Any, ...]]],
    temporal_enabled: bool = True,
) -> tuple[Any, ...]:
    """Build the cache-invalidation key for `rescan_v3` including `ball_wasb3f_ckpt` hash & Pass B tracks.

    Inputs:
      frame_count: total video frames.
      raw_ball_len: number of frames with Pass A raw ball detections.
      shots: list of `[s0, e0]` broadcast shot intervals.
      wasb3f_ckpt_path: path to `ball_wasb3f_ckpt.pkl` (hashed via SHA-256 when `temporal_enabled`).
      on_court_tracks: Pass B `{frame_idx: list[track_tuple]}`.
      temporal_enabled: whether WASB-3F temporal detector is active.
    Returns:
      Hashable tuple that changes whenever version, shots, Pass A balls, WASB-3F ckpt, or Pass B tracks change.
    """
    wasb_sig = f"wasb:{compute_file_sha256(wasb3f_ckpt_path)}" if temporal_enabled else "wasb:disabled"
    track_sig = compute_pass_b_track_signature(on_court_tracks)
    shots_sig = tuple((int(s0), int(e0)) for s0, e0 in shots)
    return (
        RESCAN_CKPT_VERSION,
        int(frame_count),
        int(raw_ball_len),
        shots_sig,
        wasb_sig,
        track_sig,
        (
            float(RESCAN_V3_DEAD_BALL_GAP_S),
            float(RESCAN_V3_MIN_LIVE_SPEED_MPS),
            float(RESCAN_V3_EDGE_MIN_GAP_S),
            float(RESCAN_V3_EDGE_MIN_SPEED_MPS),
            float(RESCAN_V3_GATE_VERY_HIGH_CF),
        ),
    )


def plan_rescan_v3_jobs(
    shots: Sequence[Sequence[int]],
    pre_balls: Sequence[Sequence[Any]],
    trusted_mask: np.ndarray,
    on_court_tracks: dict[int, list[tuple[Any, ...]]],
    fw: int,
    fh: int,
    fps: float,
    step: int,
    min_gap_s: float = RESCAN_V3_MIN_GAP_S,
    long_gap_s: float = RESCAN_V3_LONG_GAP_S,
    dead_ball_gap_s: float = RESCAN_V3_DEAD_BALL_GAP_S,
    min_live_speed_mps: float = RESCAN_V3_MIN_LIVE_SPEED_MPS,
    edge_min_gap_s: float = RESCAN_V3_EDGE_MIN_GAP_S,
    edge_min_speed_mps: float = RESCAN_V3_EDGE_MIN_SPEED_MPS,
    cw: int = RESCAN_V3_CROP_W,
    ch: int = RESCAN_V3_CROP_H,
) -> tuple[dict[int, list[tuple[int, int]]], int, int]:
    """Plan `1:1` native-resolution (`cw x ch`) gap-focused `rescan_v3` jobs strictly on post-Stage-1 missing spans.

    Never rescans already-solved stationary holds (`est=1` frames present in `pre_balls`) or slow dead-ball
    stoppages (`miss_s > dead_ball_gap_s` with `mean_player_speed < min_live_speed_mps`). Targets:
      1. Mid-shot gaps strictly between two solved frames `(fa, fb)` with `(fb - fa - 1)/fps > min_gap_s`.
      2. Active-play shot leading (`[s0..first_s-1]`), trailing (`[last_s+1..e0]`), or empty-shot spans
         strictly when `dur > edge_min_gap_s` (0.50 s) AND `mean_player_speed >= edge_min_speed_mps` (1.20 m/s),
         excluding slow free-throw / dead-ball leads (`< 1.0 m/s`).

    Inputs:
      shots: list of `[s0, e0]` inclusive shot frame intervals.
      pre_balls: Stage 1 pre-solve output list of `(fi, cx_m, cy_m, ix_px, iy_px, conf, est_flag)`.
      trusted_mask: bool array of length `frame_count` marking calibrated frames.
      on_court_tracks: `{frame_idx: list[track_tuple]}` (bbox px `t[1..4]`, court m `t[7..8]`).
      fw, fh: full video frame dimensions in pixels.
      fps: video frame rate in Hz.
      step: base 30 Hz temporal step (`2` for >=45 fps, `1` for <45 fps), aligned to `frames.mjpg` keyframes.
      min_gap_s: minimum mid-shot missing gap duration in seconds (default `0.35`).
      long_gap_s: threshold above which stride relaxes from `step` (30 Hz) to `2*step` (15 Hz).
      dead_ball_gap_s: duration above which slow dead-ball stoppages are skipped (default `3.60` s).
      min_live_speed_mps: minimum mean player speed (m/s) for mid-shot gaps exceeding `dead_ball_gap_s` (default `1.50`).
      edge_min_gap_s: minimum shot leading/trailing missing span duration in seconds (default `0.50`).
      edge_min_speed_mps: minimum mean player speed (m/s) required to rescan a shot leading/trailing span (default `1.20`).
      cw, ch: native-res ROI crop dimensions in pixels (default `700 x 490`).

    Returns:
      `(rescan_jobs, n_gaps, total_miss_frames)` where `rescan_jobs` maps `frame_idx -> list[(x0, y0)]`
      crop origins in image pixels clamped to `[0..fw-cw] x [0..fh-ch]`.
    """
    cw_eff = min(int(cw), int(fw))
    ch_eff = min(int(ch), int(fh))
    max_x0 = max(0, int(fw) - cw_eff)
    max_y0 = max(0, int(fh) - ch_eff)
    fps_safe = max(float(fps), 1.0)
    base_step = max(1, int(step))
    n_trusted = len(trusted_mask)

    solved_map = {int(b[0]): b for b in pre_balls}
    rescan_jobs: dict[int, list[tuple[int, int]]] = {}
    n_gaps = 0
    total_miss_frames = 0

    def _gap_mean_player_speed(fa_q: int, fb_q: int) -> float:
        spds: list[float] = []
        last_pos: dict[int, tuple[int, float, float]] = {}
        for fi_q in range(fa_q, fb_q + 1):
            for rec in on_court_tracks.get(fi_q, ()):
                tid = int(rec[0])
                cx_q, cy_q = float(rec[7]), float(rec[8])
                prev = last_pos.get(tid)
                if prev is not None:
                    df = fi_q - prev[0]
                    if 1 <= df <= max(4, int(round(0.25 * fps_safe))):
                        sp = math.hypot(cx_q - prev[1], cy_q - prev[2]) * fps_safe / float(df)
                        if sp <= 14.0:
                            spds.append(sp)
                last_pos[tid] = (fi_q, cx_q, cy_q)
        return float(np.mean(spds)) if spds else 0.0

    def _nearest_carrier_tid(fi_q: int, cx_m: float, cy_m: float, max_d_m: float = 1.60) -> int | None:
        best_tid: int | None = None
        best_d = max_d_m
        for rec in on_court_tracks.get(fi_q, ()):
            d = math.hypot(float(rec[7]) - cx_m, float(rec[8]) - cy_m)
            if d <= best_d:
                best_d = d
                best_tid = int(rec[0])
        return best_tid

    def _carrier_px(players_list: list[tuple[Any, ...]], tid_q: int | None) -> tuple[float, float] | None:
        if tid_q is None:
            return None
        for rec in players_list:
            if int(rec[0]) == tid_q:
                return float(rec[1] + 0.5 * rec[3]), float(rec[2] + 0.38 * rec[4])
        return None

    def _schedule_span(
        s0_i: int,
        e0_i: int,
        span_lo: int,
        span_hi_incl: int,
        miss_f: int,
        miss_s: float,
        fa_ref: int | None,
        fb_ref: int | None,
        entry_tid: int | None,
        exit_tid: int | None,
        ba: Sequence[Any] | None,
        bb: Sequence[Any] | None,
    ) -> None:
        nonlocal n_gaps, total_miss_frames
        n_gaps += 1
        total_miss_frames += miss_f
        gap_step = base_step if miss_s <= float(long_gap_s) else (2 * base_step)

        # Align to base_step parity so sampled frames land directly on frames.mjpg unique keyframes
        fi_start = span_lo
        rem = fi_start % base_step
        if rem != 0:
            fi_start += base_step - rem

        for fi in range(fi_start, span_hi_incl + 1, gap_step):
            if fi < 0 or fi >= n_trusted or not trusted_mask[fi]:
                continue
            players_fi = on_court_tracks.get(fi)
            if not players_fi:
                for d_off in range(1, 16):
                    if fi - d_off >= s0_i and on_court_tracks.get(fi - d_off):
                        players_fi = on_court_tracks[fi - d_off]
                        break
                    if fi + d_off <= e0_i and on_court_tracks.get(fi + d_off):
                        players_fi = on_court_tracks[fi + d_off]
                        break
            players_list = list(players_fi) if players_fi else []
            crops_xy = list(compute_active_play_rois(players_list, fw, fh, cw_eff, ch_eff))

            # Ensure last-known / exit carrier (or short-gap interpolated ball pos) is covered at 1:1 native res
            focus_pt: tuple[float, float] | None = None
            if fa_ref is not None and fb_ref is not None:
                frac = (fi - fa_ref) / float(max(1, fb_ref - fa_ref))
                focus_pt = (
                    (_carrier_px(players_list, entry_tid) or _carrier_px(players_list, exit_tid))
                    if frac < 0.5
                    else (_carrier_px(players_list, exit_tid) or _carrier_px(players_list, entry_tid))
                )
                if focus_pt is None and ba is not None and bb is not None and (fb_ref - fa_ref) / fps_safe <= 1.20:
                    focus_pt = (
                        float(ba[3] + frac * (bb[3] - ba[3])),
                        float(ba[4] + frac * (bb[4] - ba[4])),
                    )
            elif entry_tid is not None:
                focus_pt = _carrier_px(players_list, entry_tid)
            elif exit_tid is not None:
                focus_pt = _carrier_px(players_list, exit_tid)

            if focus_pt is not None:
                tx, ty = focus_pt
                already_covered = any(
                    (x0 + 60.0 <= tx <= x0 + cw_eff - 60.0) and (y0 + 50.0 <= ty <= y0 + ch_eff - 50.0)
                    for x0, y0 in crops_xy
                )
                if not already_covered:
                    x0_c = int(np.clip(round(tx - cw_eff * 0.5), 0, max_x0))
                    y0_c = int(np.clip(round(ty - ch_eff * 0.5), 0, max_y0))
                    if all(math.hypot(x0_c - ox, y0_c - oy) >= 80.0 for ox, oy in crops_xy):
                        crops_xy.append((x0_c, y0_c))

            rescan_jobs[fi] = crops_xy

    for s0, e0 in shots:
        s0_i, e0_i = int(s0), int(e0)
        solved_in_shot = sorted(fi for fi in solved_map if s0_i <= fi <= e0_i)
        if not solved_in_shot:
            miss_f = e0_i - s0_i + 1
            miss_s = miss_f / fps_safe
            if miss_f > 0 and miss_s > float(edge_min_gap_s) and _gap_mean_player_speed(s0_i, e0_i) >= float(edge_min_speed_mps):
                _schedule_span(s0_i, e0_i, s0_i, e0_i, miss_f, miss_s, None, None, None, None, None, None)
            continue

        # 1. Active-play shot leading edge [s0_i .. first_s - 1]
        first_s = solved_in_shot[0]
        lead_f = first_s - s0_i
        lead_s = lead_f / fps_safe
        if lead_f > 0 and lead_s > float(edge_min_gap_s) and _gap_mean_player_speed(s0_i, first_s) >= float(edge_min_speed_mps):
            b_first = solved_map[first_s]
            exit_tid_l = _nearest_carrier_tid(first_s, float(b_first[1]), float(b_first[2]))
            _schedule_span(s0_i, e0_i, s0_i, first_s - 1, lead_f, lead_s, None, first_s, None, exit_tid_l, None, b_first)

        # 2. Mid-shot bracketed gaps (fa .. fb)
        for fa, fb in zip(solved_in_shot, solved_in_shot[1:]):
            miss_f = fb - fa - 1
            miss_s = miss_f / fps_safe
            if miss_f <= 0 or miss_s <= float(min_gap_s):
                continue
            if miss_s > float(dead_ball_gap_s) and _gap_mean_player_speed(fa, fb) < float(min_live_speed_mps):
                continue
            ba = solved_map[fa]
            bb = solved_map[fb]
            entry_tid = _nearest_carrier_tid(fa, float(ba[1]), float(ba[2]))
            exit_tid = _nearest_carrier_tid(fb, float(bb[1]), float(bb[2]))
            _schedule_span(s0_i, e0_i, fa + 1, fb - 1, miss_f, miss_s, fa, fb, entry_tid, exit_tid, ba, bb)

        # 3. Active-play shot trailing edge [last_s + 1 .. e0_i]
        last_s = solved_in_shot[-1]
        trail_f = e0_i - last_s
        trail_s = trail_f / fps_safe
        if trail_f > 0 and trail_s > float(edge_min_gap_s) and _gap_mean_player_speed(last_s, e0_i) >= float(edge_min_speed_mps):
            b_last = solved_map[last_s]
            entry_tid_t = _nearest_carrier_tid(last_s, float(b_last[1]), float(b_last[2]))
            _schedule_span(s0_i, e0_i, last_s + 1, e0_i, trail_f, trail_s, last_s, None, entry_tid_t, None, b_last, None)

    return rescan_jobs, n_gaps, total_miss_frames


def infer_rescan_frame_steps(planned_frames: Iterable[int], base_step: int) -> dict[int, int]:
    """Infer per-frame effective sampling step (`base_step` vs `2*base_step`) from planned rescan frame indices.

    Aligns `filter_rescan_v3_temporal_gate` temporal support window `win = 2 * gap_step` on `>2.5 s` gaps
    sampled at `2 * base_step` without changing `plan_rescan_v3_jobs`'s 3-tuple return contract.

    Inputs:
      planned_frames: iterable of integer frame indices scheduled by `plan_rescan_v3_jobs`.
      base_step: base 30 Hz temporal step (`2` for >=45 fps, `1` for <45 fps).
    Returns:
      `{frame_idx: effective_gap_step}` mapping each planned frame to `base_step` or `2 * base_step`.
    """
    b_step = max(1, int(base_step))
    long_step = 2 * b_step
    fs = sorted({int(fi) for fi in planned_frames})
    n = len(fs)
    out: dict[int, int] = {}
    for i, fi in enumerate(fs):
        d_prev = (fi - fs[i - 1]) if i > 0 else 10**9
        d_next = (fs[i + 1] - fi) if (i + 1) < n else 10**9
        min_d = min(d_prev, d_next)
        out[fi] = long_step if min_d == long_step else b_step
    return out


def filter_rescan_v3_temporal_gate(
    rescan_raw: dict[int, list[tuple[Any, ...]]],
    neighbor_dets: dict[int, list[tuple[Any, ...]]],
    step: int,
    radius_px: float = RESCAN_V3_GATE_RADIUS_PX,
    high_cf_thr: float = RESCAN_V3_GATE_HIGH_CF,
    high_warmth_thr: float = RESCAN_V3_GATE_HIGH_WARMTH,
    very_high_cf_thr: float = RESCAN_V3_GATE_VERY_HIGH_CF,
    frame_steps: dict[int, int] | None = None,
) -> tuple[dict[int, list[tuple[Any, ...]]], int, int]:
    """Apply strict temporal anti-FP gating to `rescan_v3` detections before merging into the final solve.

    A `rescan_v3` detection `(gx, gy, bw, bh, cf, warmth)` at frame `fi` is KEPT only if:
      1. It has `>= 2` temporally consistent hits (itself plus >= 1 detection on a DIFFERENT frame `fj != fi`
         within `|fj - fi| <= 2 * gap_step(fi)` and 2D pixel distance `<= radius_px`, searching BOTH `rescan_raw`
         and existing Pass A / WASB-3F `neighbor_dets`), OR
      2. It passes single-frame high-confidence bypass: `cf >= very_high_cf_thr` (default `0.72`, regardless
         of `warmth`) OR (`cf >= high_cf_thr` AND `warmth >= high_warmth_thr`, default `0.65` & `0.25`).

    Inputs:
      rescan_raw: `{frame_idx: [(gx_px, gy_px, bw_px, bh_px, cf, warmth), ...]}`.
      neighbor_dets: `{frame_idx: [(bx_px, by_px, bw_px, bh_px, cf[, warmth]), ...]}` (Pass A + WASB-3F).
      step: base temporal step (`2` for >=45 fps, `1` for <45 fps).
      radius_px: max 2D pixel distance for temporal consistency (default `70.0` px).
      high_cf_thr: single-frame warm-bypass confidence threshold (default `0.65`).
      high_warmth_thr: single-frame warmth threshold paired with `high_cf_thr` (default `0.25`).
      very_high_cf_thr: single-frame unconditional high-confidence bypass threshold (default `0.72`).
      frame_steps: optional `{frame_idx: gap_step}` from `infer_rescan_frame_steps` so `>2.5 s` gaps
                   sampled at `2 * step` receive an aligned `2 * gap_step` temporal window.

    Returns:
      `(kept_map, n_kept_hits, n_rejected_hits)`.
    """
    base_step = max(1, int(step))
    r2 = float(radius_px) * float(radius_px)
    kept_map: dict[int, list[tuple[Any, ...]]] = {}
    n_kept = 0
    n_rejected = 0

    for fi in sorted(rescan_raw.keys()):
        eff_step = max(base_step, int(frame_steps.get(fi, base_step))) if frame_steps is not None else base_step
        win = 2 * eff_step
        kept_fi: list[tuple[Any, ...]] = []
        for det in rescan_raw[fi]:
            gx, gy = float(det[0]), float(det[1])
            cf = float(det[4])
            wrm = float(det[5]) if len(det) > 5 else 0.0

            accept = (cf >= float(very_high_cf_thr)) or (
                (cf >= float(high_cf_thr)) and (wrm >= float(high_warmth_thr))
            )
            if not accept:
                for dt in range(-win, win + 1):
                    if dt == 0:
                        continue
                    fj = fi + dt
                    if any(
                        ((float(nx) - gx) ** 2 + (float(ny) - gy) ** 2) <= r2
                        for nx, ny, *_ in rescan_raw.get(fj, ())
                    ) or any(
                        ((float(nx) - gx) ** 2 + (float(ny) - gy) ** 2) <= r2
                        for nx, ny, *_ in neighbor_dets.get(fj, ())
                    ):
                        accept = True
                        break
            if accept:
                kept_fi.append(det)
                n_kept += 1
            else:
                n_rejected += 1
        if kept_fi:
            kept_map[fi] = kept_fi

    return kept_map, n_kept, n_rejected
