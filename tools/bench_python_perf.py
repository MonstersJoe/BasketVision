"""Reproducible benchmark & numerical-parity harness for BasketVision Python hot paths.

Follows benchmark-checklist discipline:
  - >= 5 timed runs per workload (median, min, max in ms)
  - Deterministic seeded synthetic workloads matching full-game scale (315k frames / 60fps)
  - Exact output checksums / numerical parity verification against saved baseline JSON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def _canonical_hash(obj: Any) -> str:
    """Compute stable SHA-256 digest of a JSON-serializable or numeric Python structure."""
    def _norm(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return [round(float(v), 5) for v in x.ravel().tolist()]
        if isinstance(x, (np.floating, float)):
            if not math.isfinite(float(x)):
                return str(x)
            return round(float(x), 5)
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, dict):
            return {str(k): _norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (list, tuple)):
            return [_norm(v) for v in x]
        return x

    blob = json.dumps(_norm(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _time_runs(
    fn: Callable[[], Any],
    runs: int = 5,
    warmup: int = 1,
) -> tuple[dict[str, Any], Any]:
    """Run fn with warmup and return timing stats (ms) + last result."""
    res = None
    for _ in range(warmup):
        res = fn()
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "runs": runs,
        "median_ms": round(statistics.median(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
        "samples_ms": [round(t, 4) for t in times_ms],
    }, res


def _make_fullgame_stats_dict(n_segments: int = 600, n_players: int = 24, n_matchups: int = 180) -> dict[str, Any]:
    """Build deterministic full-game (315,000-frame) stats_index.json payload."""
    rng = np.random.default_rng(20250418)
    fps = 59.94006
    total_frames = 315000
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    kinds = ["Possession", "Possession", "Possession", "Transition", "SecondChance", "FreeThrow", "DeadBall"]

    players: list[dict[str, Any]] = []
    for sid in range(n_players):
        team = "A" if sid < n_players // 2 else "B"
        tcode = "DAL" if team == "A" else "MEM"
        jersey = str((sid % 12) * 3 + (1 if team == "A" else 2))
        by_q = []
        for qi, qname in enumerate(quarters):
            by_q.append({
                "quarter": qname,
                "half": "H1" if qi < 2 else "H2",
                "activeSec": round(float(rng.uniform(120.0, 680.0)), 2),
                "distanceM": round(float(rng.uniform(400.0, 2100.0)), 2),
                "speedMps": round(float(rng.uniform(2.5, 4.4)), 3),
                "sprintCount": int(rng.integers(2, 22)),
                "ballCarrySec": round(float(rng.uniform(5.0, 120.0)), 2),
                "openLookPct": round(float(rng.uniform(5.0, 45.0)), 2),
            })
        players.append({
            "selectionId": sid,
            "team": team,
            "teamCode": tcode,
            "jersey": jersey,
            "playerName": f"Player {tcode} {jersey}",
            "activeFrames": int(rng.integers(20000, 140000)),
            "activeSec": round(float(rng.uniform(400.0, 2300.0)), 2),
            "distanceM": round(float(rng.uniform(1500.0, 7500.0)), 2),
            "speedMps": round(float(rng.uniform(2.6, 4.3)), 3),
            "maxSpeedMps": round(float(rng.uniform(6.5, 9.2)), 3),
            "sprintCount": int(rng.integers(10, 70)),
            "paintPct": round(float(rng.uniform(5.0, 50.0)), 2),
            "threePct": round(float(rng.uniform(10.0, 55.0)), 2),
            "cornerPct": round(float(rng.uniform(2.0, 25.0)), 2),
            "ballCarrySec": round(float(rng.uniform(15.0, 420.0)), 2),
            "offenseFrames": int(rng.integers(10000, 70000)),
            "openLookFrames": int(rng.integers(500, 15000)),
            "openLookPct": round(float(rng.uniform(5.0, 40.0)), 2),
            "meanNearestDefM": round(float(rng.uniform(1.6, 3.8)), 3),
            "byQuarter": by_q,
        })

    segments: list[dict[str, Any]] = []
    step_f = total_frames // max(1, n_segments)
    for i in range(n_segments):
        sf = i * step_f + 10
        ef = min(total_frames - 1, sf + int(rng.integers(180, max(181, step_f - 15))))
        pf = (sf + ef) // 2
        qi = min(3, (4 * i) // n_segments)
        qname = quarters[qi]
        half = "H1" if qi < 2 else "H2"
        kind = kinds[i % len(kinds)]
        off_t = "A" if (i % 2 == 0) else "B"
        off_c = "DAL" if off_t == "A" else "MEM"
        on_a = sorted(int(x) for x in rng.choice(n_players // 2, size=5, replace=False))
        on_b = sorted(int(x) for x in rng.choice(np.arange(n_players // 2, n_players), size=5, replace=False))
        dur = (ef - sf) / fps
        tf = max(10, int((ef - sf) * 0.85))
        olf = int(rng.integers(0, max(1, tf // 3)))
        segments.append({
            "segId": i,
            "possessionId": i + 1,
            "label": f"S{i + 1:03d}",
            "kind": kind,
            "offenseTeam": off_t,
            "offenseCode": off_c,
            "half": half,
            "quarter": qname,
            "startFrame": sf,
            "endFrame": ef,
            "peakFrame": pf,
            "startSec": round(sf / fps, 3),
            "endSec": round(ef / fps, 3),
            "durationSec": round(dur, 3),
            "trustedFrames": tf,
            "ballCovPct": round(float(rng.uniform(72.0, 99.0)), 2),
            "widthM": round(float(rng.uniform(9.0, 14.5)), 3),
            "depthM": round(float(rng.uniform(6.0, 11.5)), 3),
            "areaM2": round(float(rng.uniform(45.0, 110.0)), 2),
            "spacingM": round(float(rng.uniform(4.2, 6.8)), 3),
            "compactnessM": round(float(rng.uniform(3.2, 5.8)), 3),
            "paintCount": round(float(rng.uniform(0.5, 2.8)), 3),
            "threeCount": round(float(rng.uniform(1.5, 4.2)), 3),
            "openLookFrames": olf,
            "openLookPct": round(100.0 * olf / tf, 2),
            "meanNearestDefM": round(float(rng.uniform(1.7, 3.6)), 3),
            "primaryCarrierSid": on_a[0] if off_t == "A" else on_b[0],
            "primaryCarrierJersey": players[on_a[0] if off_t == "A" else on_b[0]]["jersey"],
            "onCourtA": on_a,
            "onCourtB": on_b,
        })

    matchups: list[dict[str, Any]] = []
    for m_i in range(n_matchups):
        oa = int(m_i % (n_players // 2))
        db = int((n_players // 2) + ((m_i * 7 + 3) % (n_players // 2)))
        if m_i % 2 == 1:
            oa, db = db, oa
        sh_f = int(rng.integers(120, 4500))
        matchups.append({
            "offenseSid": oa,
            "offenseTeam": players[oa]["team"],
            "offenseJersey": players[oa]["jersey"],
            "defenderSid": db,
            "defenderTeam": players[db]["team"],
            "defenderJersey": players[db]["jersey"],
            "sharedFrames": sh_f,
            "sharedSec": round(sh_f / fps, 2),
            "meanDistM": round(float(rng.uniform(1.4, 3.5)), 3),
            "minDistM": round(float(rng.uniform(0.4, 1.3)), 3),
            "openLookFrames": int(rng.integers(0, 600)),
            "openLookPct": round(float(rng.uniform(0.0, 35.0)), 2),
            "screenCloseCount": int(rng.integers(0, 12)),
            "paintEntryCount": int(rng.integers(0, 15)),
            "sampleFrames": [int(rng.integers(100, total_frames - 100)) for _ in range(3)],
        })

    return {
        "schemaVersion": 1,
        "exportedAtUtc": "2026-12-13T00:00:00Z",
        "match": {
            "title": "DAL vs MEM Full Game Bench",
            "video": "dal_mem_fullgame.mp4",
            "gameDate": "2025-04-18",
            "teamA": "DAL",
            "teamB": "MEM",
            "courtSpec": "courts/nba.json",
            "fps": fps,
            "totalFrames": total_frames,
            "durationSec": round(total_frames / fps, 2),
            "q3StartFrame": total_frames // 2,
            "quarters": [
                {"name": "Q1", "startFrame": 0, "endFrame": 78749},
                {"name": "Q2", "startFrame": 78750, "endFrame": 157499},
                {"name": "Q3", "startFrame": 157500, "endFrame": 236249},
                {"name": "Q4", "startFrame": 236250, "endFrame": 314999},
            ],
        },
        "quality": {
            "totalFrames": total_frames,
            "trustedFrames": int(total_frames * 0.91),
            "trustedPct": 91.0,
            "liveFrames": int(total_frames * 0.78),
            "deadBallFrames": int(total_frames * 0.13),
            "rawBallCovPct": 74.5,
            "resolvedBallCovPct": 93.2,
            "deadBallOverlap": 0,
            "untrustedOverlap": 0,
            "jumpsOver35m": 0,
        },
        "teams": {
            "A": {
                "code": "DAL", "liveFrames": 122000, "offenseSegments": 250, "transitionSegments": 40,
                "secondChanceSegments": 25, "freeThrowSegments": 20, "offenseSec": 1820.5,
                "meanWidthM": 11.4, "meanDepthM": 8.6, "meanAreaM2": 72.5, "meanSpacingM": 5.55,
                "meanCompactnessM": 4.22, "meanPaintCount": 1.35, "meanThreeCount": 2.95,
                "openLookFramePct": 19.4, "meanNearestDefM": 2.41,
            },
            "B": {
                "code": "MEM", "liveFrames": 123000, "offenseSegments": 250, "transitionSegments": 42,
                "secondChanceSegments": 22, "freeThrowSegments": 18, "offenseSec": 1810.2,
                "meanWidthM": 11.1, "meanDepthM": 8.2, "meanAreaM2": 69.8, "meanSpacingM": 5.32,
                "meanCompactnessM": 4.35, "meanPaintCount": 1.52, "meanThreeCount": 2.71,
                "openLookFramePct": 17.8, "meanNearestDefM": 2.29,
            },
        },
        "segments": segments,
        "players": players,
        "matchups": matchups,
    }


def _make_synthetic_broadcast_h(pan_rad: float = 0.0, focal: float = 1650.0, fw: int = 1280, fh: int = 720) -> np.ndarray:
    """Construct realistic broadcast court-to-image 3x3 homography (court meters -> image pixels)."""
    import cv2
    C_rh = np.array([14.325, 36.0, -14.5], dtype=np.float64)
    # Look toward court center shifted by pan
    target = np.array([14.325 + 10.0 * math.sin(pan_rad), 7.62, 0.0], dtype=np.float64)
    fwd = target - C_rh
    fwd /= np.linalg.norm(fwd)
    down_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(down_world, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    K = np.array([[focal, 0.0, fw * 0.5], [0.0, focal, fh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = -R @ C_rh
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def bench_stats_engine(runs: int = 5) -> dict[str, Any]:
    from stats.engine import StatsEngine

    data = _make_fullgame_stats_dict(n_segments=600, n_players=24, n_matchups=180)
    cid = "2025-04-18-dal-vs-mem-bench"
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        eng = StatsEngine(repo_root=Path(td))
        # Pre-write JSON once for ingest benchmark
        clip_dir = eng.cache_dir / cid
        clip_dir.mkdir(parents=True, exist_ok=True)
        (clip_dir / "stats_index.json").write_text(
            json.dumps(data, separators=(",", ":")), encoding="utf-8"
        )

        # 1. Full-game SQLite ingest
        def _run_ingest() -> dict[str, Any]:
            return eng.ingest_json_dict(cid, data, write_json=False)

        t_ing, r_ing = _time_runs(_run_ingest, runs=runs, warmup=1)
        results["stats_ingest_fullgame"] = {**t_ing, "hash": _canonical_hash(r_ing)}

        # Ensure ingested once cleanly
        eng.ingest_json_dict(cid, data, write_json=True)

        # 2. Repeated interactive query bundle (Dashboard + Splits + Scrub)
        scrub_frames = [int(f) for f in np.linspace(500, 310000, 20)]

        def _run_query_bundle() -> dict[str, Any]:
            s = eng.get_match_summary(cid)
            t1 = eng.query_team_stats(cid, team="DAL", quarter="Q3")
            p1 = eng.query_player_stats(cid, team="DAL", sort_by="distanceM", limit=10)
            po = eng.query_possessions(cid, offense_team="DAL", sort_by="spacingM", limit=10)
            sp = eng.compare_splits(cid, split_by="player_on_off", filter_a="DAL #1")
            mu = eng.query_matchups(cid, min_sec=3.0, limit=15)
            segs = [eng.get_segment_at_frame(cid, f) for f in scrub_frames]
            return {"s": s, "t1": t1, "p1": p1, "po": po, "sp": sp, "mu": mu, "segs": segs}

        t_qb, r_qb = _time_runs(_run_query_bundle, runs=runs, warmup=1)
        results["stats_query_bundle_warm"] = {**t_qb, "hash": _canonical_hash(r_qb)}

        # 2b. Snapshot-consistent interactive query bundle (zero TTL, single stat per request)
        def _run_query_bundle_snap() -> dict[str, Any]:
            with eng.snapshot_context():
                return _run_query_bundle()

        t_qbs, r_qbs = _time_runs(_run_query_bundle_snap, runs=runs, warmup=1)
        results["stats_query_bundle_snapshot"] = {**t_qbs, "hash": _canonical_hash(r_qbs)}

        # 3. 50-frame timeline scrub (warm standalone + batch API)
        scrub50 = [int(f) for f in np.linspace(200, 314000, 50)]

        def _run_scrub50() -> list[dict[str, Any]]:
            return [eng.get_segment_at_frame(cid, f) for f in scrub50]

        t_sc, r_sc = _time_runs(_run_scrub50, runs=runs, warmup=1)
        results["stats_frame_scrub_50x"] = {**t_sc, "hash": _canonical_hash(r_sc)}

        def _run_scrub50_batch() -> list[dict[str, Any]]:
            return eng.get_segments_at_frames(cid, scrub50)

        t_scb, r_scb = _time_runs(_run_scrub50_batch, runs=runs, warmup=1)
        results["stats_frame_scrub_50x_batch"] = {**t_scb, "hash": _canonical_hash(r_scb)}

        # 4. Cold (cache-invalidated) single-shot analytical query bundle
        def _run_cold() -> dict[str, Any]:
            if hasattr(eng, "clear_query_cache"):
                eng.clear_query_cache()
            s = eng.get_match_summary(cid)
            t1 = eng.query_team_stats(cid, team="DAL", quarter="Q3")
            sp = eng.compare_splits(cid, split_by="player_on_off", filter_a="DAL #1")
            seg = eng.get_segment_at_frame(cid, 158000)
            return {"s": s, "t1": t1, "sp": sp, "seg": seg}

        t_cold, r_cold = _time_runs(_run_cold, runs=runs, warmup=1)
        results["stats_query_bundle_cold"] = {**t_cold, "hash": _canonical_hash(r_cold)}

    return results


def bench_vision_ball(runs: int = 5) -> dict[str, Any]:
    from vision.ball.ballistics import fit_ballistic_leg, smooth_non_ballistic_series
    from vision.ball.filters import filter_playing_volume, reject_world_stationary_fps
    from vision.ball.solver import solve_clip_balls
    from vision.ball.types import DEFAULT_BALL_Z_M, RIM_Z_M, BallCamera, BallObs, _Cand
    from vision.ball.viterbi import select_ball_viterbi

    rng = np.random.default_rng(12345)
    fw, fh, fps = 1280, 720, 60.0
    court_l, court_w = 28.65, 15.24
    size = np.array([court_l, court_w], dtype=np.float64)
    center = np.array([fw * 0.5, fh * 0.5], dtype=np.float64)
    n_frames = 900

    fwd_h_map: dict[int, np.ndarray] = {}
    cameras: dict[int, BallCamera] = {}
    for fi in range(n_frames):
        pan = 0.25 * math.sin(2.0 * math.pi * fi / 450.0)
        H = _make_synthetic_broadcast_h(pan_rad=pan, focal=1650.0, fw=fw, fh=fh)
        fwd_h_map[fi] = H
        cameras[fi] = BallCamera(H, 1650.0, center)

    rims_3d = [
        np.array([1.60, court_w * 0.5, RIM_Z_M], dtype=np.float64),
        np.array([court_l - 1.60, court_w * 0.5, RIM_Z_M], dtype=np.float64),
    ]

    # Build 10 players + ball_raw + enriched cands_by_frame
    all_frame_tracks: dict[int, list[tuple[Any, ...]]] = {}
    ball_raw: dict[int, list[tuple[float, float, float, float, float, float]]] = {}
    cands_by_frame: dict[int, list[_Cand]] = {}

    # Stationary false positives in world floor space
    stat_fps_world = [
        (5.0, -3.5), (12.0, -4.2), (18.0, -2.8), (22.0, 16.5), (14.0, 7.6),
    ]

    for fi in range(n_frames):
        t = fi / fps
        cam = cameras[fi]
        players: list[tuple[Any, ...]] = []
        for pid in range(10):
            cx = float(np.clip(5.0 + 1.8 * pid + 2.5 * math.sin(0.6 * t + pid), 1.0, court_l - 1.0))
            cy = float(np.clip(2.0 + 1.2 * pid + 2.0 * math.cos(0.5 * t + pid), 1.0, court_w - 1.0))
            uv_foot = cam.project_3d(cx, cy, 0.0)
            uv_head = cam.project_3d(cx, cy, 1.95)
            bh = max(30.0, abs(float(uv_foot[1] - uv_head[1])))
            bw = 0.42 * bh
            bx = float(uv_foot[0] - 0.5 * bw)
            by = float(uv_foot[1] - bh)
            players.append((pid + 1, bx, by, bw, bh, float(uv_foot[0]), float(uv_foot[1]), cx, cy, 0.9, 1 if pid < 5 else 2, 900, 0, 0.0))
        all_frame_tracks[fi] = players

        # Real ball: carried by player 1 for most frames, then ballistic shot arc in frames 300..360 and 620..680
        raw_list: list[tuple[float, float, float, float, float, float]] = []
        if 300 <= fi <= 355:
            tau = (fi - 300) / fps
            bx_m = 8.0 + 10.0 * tau
            by_m = 7.62 + 0.5 * tau
            bz_m = 2.2 + 5.2 * tau - 0.5 * 9.81 * tau * tau
            uv_b = cam.project_3d(bx_m, by_m, max(0.2, bz_m))
            raw_list.append((float(uv_b[0]), float(uv_b[1]), 14.0, 14.0, 0.85, 0.72))
        elif 620 <= fi <= 675:
            tau = (fi - 620) / fps
            bx_m = 21.0 - 9.0 * tau
            by_m = 6.0 + 1.5 * tau
            bz_m = 2.3 + 5.1 * tau - 0.5 * 9.81 * tau * tau
            uv_b = cam.project_3d(bx_m, by_m, max(0.2, bz_m))
            raw_list.append((float(uv_b[0]), float(uv_b[1]), 14.0, 14.0, 0.84, 0.70))
        else:
            p0 = players[(fi // 180) % 5]
            uv_b = cam.project_3d(p0[7], p0[8], 1.15)
            raw_list.append((float(uv_b[0]), float(uv_b[1]), 15.0, 15.0, 0.88, 0.75))

        # Add stationary FPs + 1 random noise blip + 1 rim dwell FP
        for sx, sy in stat_fps_world:
            uv_s = cam.project_3d(sx, sy, 0.0)
            if 0 <= uv_s[0] < fw and 0 <= uv_s[1] < fh:
                raw_list.append((float(uv_s[0]), float(uv_s[1]), 12.0, 12.0, 0.55, 0.40))
        rim_uv = cam.project_3d(*rims_3d[0])
        raw_list.append((float(rim_uv[0] + 3.0), float(rim_uv[1] - 2.0), 12.0, 12.0, 0.52, 0.45))
        if fi % 2 == 0:
            raw_list.append((float(rng.uniform(100, 1180)), float(rng.uniform(120, 620)), 12.0, 12.0, 0.58, 0.35))
        ball_raw[fi] = raw_list

        # Build enriched _Cand list matching choose_ball_in_shot
        rim_projs = [cam.project_3d(*r) for r in rims_3d]
        enriched: list[_Cand] = []
        for bx, by, bw, bh, cf, wrm in raw_list:
            ball = BallObs(np.array([bx, by], dtype=np.float64), min(bw, bh), cf, wrm)
            floor, shift = cam.floor_ray(ball)
            xy, z, tid = cam.match_carrier(ball, players)
            if xy is not None and not (np.all(xy >= -0.45) and np.all(xy <= size + 0.45)):
                xy, z, tid = None, None, None
            is_carried = xy is not None
            court_xy = np.clip(xy, 0.0, size) if is_carried else None
            z_est = float(z) if (is_carried and z is not None) else DEFAULT_BALL_Z_M
            d0 = float(np.linalg.norm(ball.pixels - rim_projs[0]))
            d1 = float(np.linalg.norm(ball.pixels - rim_projs[1]))
            if d0 <= d1:
                r_idx, r_dist, r_rel = 0, d0, ball.pixels - rim_projs[0]
            else:
                r_idx, r_dist, r_rel = 1, d1, ball.pixels - rim_projs[1]
            enriched.append(_Cand(
                fi=fi, obs=ball, floor_xy=floor, shift_xy=shift, court_xy=court_xy,
                z_est=z_est, z_lo=0.10, z_hi=6.50, is_carried=is_carried, carrier_tid=tid,
                overlaps_player=is_carried, rim_idx=r_idx, rim_dist_px=r_dist, rim_rel_px=r_rel,
            ))
        cands_by_frame[fi] = enriched

    results: dict[str, Any] = {}

    # 1. reject_world_stationary_fps
    t_st, r_st = _time_runs(lambda: reject_world_stationary_fps(cands_by_frame, fps), runs=runs)
    st_sig = [(fi, len(v), [round(float(c.obs.pixels[0]), 2) for c in v]) for fi, v in sorted(r_st.items())]
    results["ball_reject_stationary_fps"] = {**t_st, "hash": _canonical_hash(st_sig)}

    # 2. filter_playing_volume
    t_pv, r_pv = _time_runs(lambda: filter_playing_volume(r_st, all_frame_tracks, fh=fh, fps=fps), runs=runs)
    pv_sig = [(fi, len(v), [round(float(c.z_est), 3) for c in v]) for fi, v in sorted(r_pv.items())]
    results["ball_filter_playing_volume"] = {**t_pv, "hash": _canonical_hash(pv_sig)}

    # 3. select_ball_viterbi (with extra noisy tracklets to stress O(M^2) DP realistically)
    vit_cands = {fi: list(v) for fi, v in r_pv.items()}
    # Add short multi-frame noise bursts to yield ~450 tracklets
    for b_idx in range(350):
        f0 = int((b_idx * 23) % (n_frames - 4))
        cx_n = float(rng.uniform(2.0, 26.0))
        cy_n = float(rng.uniform(2.0, 13.0))
        for df in range(3):
            fi = f0 + df
            cam = cameras[fi]
            uv = cam.project_3d(cx_n + 0.05 * df, cy_n, 1.15)
            ball = BallObs(np.array([float(uv[0]), float(uv[1])], dtype=np.float64), 12.0, 0.56, 0.45)
            fl, sh = cam.floor_ray(ball)
            vit_cands.setdefault(fi, []).append(_Cand(
                fi=fi, obs=ball, floor_xy=fl, shift_xy=sh,
                court_xy=np.array([cx_n + 0.05 * df, cy_n], dtype=np.float64),
                z_est=1.15, z_lo=0.10, z_hi=6.50, is_carried=False, carrier_tid=None,
                overlaps_player=False, rim_idx=0, rim_dist_px=300.0, rim_rel_px=np.array([300.0, 0.0]),
            ))
    t_vit, r_vit = _time_runs(lambda: select_ball_viterbi(vit_cands, fps=fps, fh=fh), runs=runs)
    vit_sig = [(fi, round(float(b.pixels[0]), 2), round(float(b.pixels[1]), 2)) for fi, b in r_vit]
    results["ball_select_viterbi"] = {**t_vit, "hash": _canonical_hash(vit_sig)}

    # 4. smooth_non_ballistic_series on 3,000 frames
    base_pts: dict[int, tuple[np.ndarray, bool, float, float, float]] = {}
    for fi in range(3000):
        px = 14.0 + 8.0 * math.sin(fi / 80.0) + float(rng.normal(0.0, 0.12))
        py = 7.6 + 4.0 * math.cos(fi / 60.0) + float(rng.normal(0.0, 0.12))
        if fi % 150 == 75:
            px += 1.2
        base_pts[fi] = (np.clip(np.array([px, py], dtype=np.float64), 0.0, size), False, 640.0, 360.0, 0.85)

    def _run_smooth() -> list[tuple[int, float, float]]:
        pts = {k: (v[0].copy(), v[1], v[2], v[3], v[4]) for k, v in base_pts.items()}
        smooth_non_ballistic_series(pts, set(), size, fps)
        return [(k, round(float(pts[k][0][0]), 4), round(float(pts[k][0][1]), 4)) for k in sorted(pts.keys())[::25]]

    t_sm, r_sm = _time_runs(_run_smooth, runs=runs)
    results["ball_smooth_non_ballistic"] = {**t_sm, "hash": _canonical_hash(r_sm)}

    # 5. fit_ballistic_leg (10 legs)
    leg_obs: list[tuple[int, BallObs]] = []
    for fi in range(300, 356):
        tau = (fi - 300) / fps
        bx_m = 8.0 + 10.0 * tau
        by_m = 7.62 + 0.5 * tau
        bz_m = 2.2 + 5.2 * tau - 0.5 * 9.81 * tau * tau
        uv_b = cameras[fi].project_3d(bx_m, by_m, bz_m)
        leg_obs.append((fi, BallObs(uv_b, 14.0, 0.85, 0.72)))
    prev_c = (298, np.array([7.9, 7.6], dtype=np.float64), 2.15, 1)
    next_c = (358, np.array([17.3, 8.1], dtype=np.float64), 2.1, 2)

    def _run_ballistic() -> list[tuple[int, float, float]]:
        out = None
        for _ in range(10):
            out = fit_ballistic_leg(leg_obs, cameras, rims_3d, prev_c, next_c, all_frame_tracks, fps, size)
        assert out is not None
        return [(k, round(float(v[0][0]), 3), round(float(v[0][1]), 3)) for k, v in sorted(out.items())[::5]]

    t_bal, r_bal = _time_runs(_run_ballistic, runs=runs)
    results["ball_fit_ballistic_10x"] = {**t_bal, "hash": _canonical_hash(r_bal)}

    # 6. End-to-end solve_clip_balls
    t_e2e, r_e2e = _time_runs(
        lambda: solve_clip_balls([(0, n_frames - 1)], ball_raw, fwd_h_map, all_frame_tracks, fw, fh, fps),
        runs=runs,
    )
    e2e_sig = (r_e2e[1], [(r[0], round(r[1], 3), round(r[2], 3), r[6]) for r in r_e2e[0][::15]])
    results["ball_solve_clip_e2e"] = {**t_e2e, "hash": _canonical_hash(e2e_sig)}

    return results


def bench_pipeline(runs: int = 5) -> dict[str, Any]:
    from pipeline.team_color import cluster_team_labs_2means, team_margin_score
    from pipeline.tracking_bytetrack import _split_cross_team_track, track_shot_bytetrack
    from pipeline.tracking_smoothing import smooth_track_series, suppress_cross_team_duplicate_tracks

    rng = np.random.default_rng(98765)
    fw, fh, fps = 1280, 720, 60.0
    n_frames = 1200
    cA = np.array([210.0, 128.0, 128.0], dtype=np.float32)
    cB = np.array([62.0, 138.0, 108.0], dtype=np.float32)

    fwd_h_map: dict[int, np.ndarray] = {}
    det_by_frame: dict[int, list[tuple[Any, ...]]] = {}
    shot_frames = list(range(n_frames))

    for fi in shot_frames:
        pan = 0.22 * math.sin(2.0 * math.pi * fi / 600.0)
        H = _make_synthetic_broadcast_h(pan_rad=pan, focal=1650.0, fw=fw, fh=fh)
        fwd_h_map[fi] = H
        dets: list[tuple[Any, ...]] = []
        t = fi / fps
        for pid in range(10):
            # Occasional 10-frame occlusion gap to test reconnect & bridging
            if pid == 3 and 400 <= fi <= 425:
                continue
            cx = float(np.clip(4.0 + 2.0 * pid + 3.0 * math.sin(0.55 * t + pid * 0.7), 1.2, 27.4))
            cy = float(np.clip(2.0 + 1.1 * pid + 2.5 * math.cos(0.45 * t + pid * 0.6), 1.2, 14.0))
            p_hom = H @ np.array([cx, cy, 1.0], dtype=np.float64)
            fx, fy = float(p_hom[0] / p_hom[2]), float(p_hom[1] / p_hom[2])
            bh = 115.0
            bw = 46.0
            bx, by = fx - 0.5 * bw, fy - bh
            lab = (cA if pid < 5 else cB) + rng.normal(0.0, 4.0, size=3).astype(np.float32)
            ts = team_margin_score(lab, cA, cB)
            dets.append((bx, by, bw, bh, fx, fy, cx, cy, 0.88, ts, lab, None))
        # Add 3 crowd/overlap detections
        for ci in range(3):
            cx = 5.0 + 7.0 * ci
            cy = 14.9
            p_hom = H @ np.array([cx, cy, 1.0], dtype=np.float64)
            fx, fy = float(p_hom[0] / p_hom[2]), float(p_hom[1] / p_hom[2])
            dets.append((fx - 15.0, fy - 42.0, 30.0, 42.0, fx, fy, cx, cy, 0.42, 0.05, cA, None))
        det_by_frame[fi] = dets

    results: dict[str, Any] = {}

    # 1. ByteTrack full shot
    t_bt, r_bt = _time_runs(
        lambda: track_shot_bytetrack(shot_frames, det_by_frame, 1, (cA, cB), fwd_h_map, fps, stride=1, fw=fw),
        runs=runs,
    )
    ft, tm, ntid, drop_c, spds = r_bt
    bt_sig = (ntid, drop_c, len(tm), [(k, len(v)) for k, v in sorted(ft.items())[::40]])
    results["pipe_bytetrack_1200f"] = {**t_bt, "hash": _canonical_hash(bt_sig)}

    # 2. _split_cross_team_track on 1200-frame track with mid-track team swap
    obs_sp = [(fi, 100.0, 100.0, 40.0, 100.0, 120.0, 200.0, 10.0, 7.0, 0.9) for fi in range(1200)]
    clean_ts = [(fi, 0.75 if fi < 600 else -0.75, 1.0) for fi in range(1200)]
    tr_swap = {
        "id": 1,
        "obs": obs_sp,
        "obs_ts": [(fi, v) for fi, v, _ in clean_ts],
        "all_ts": [v for _, v, _ in clean_ts],
        "votes_w": clean_ts,
        "lab_entries": [(fi, cA if fi < 600 else cB, 1.0, False) for fi in range(1200)],
        "crop_ref_entries": [],
        "crop_refs": [],
        "labs": [cA if fi < 600 else cB for fi in range(1200)],
        "clean_ts": clean_ts,
    }
    t_sp, r_sp = _time_runs(lambda: _split_cross_team_track(tr_swap, fps), runs=runs)
    sp_sig = [(len(p["obs"]), p["obs"][0][0], p["obs"][-1][0]) for p in r_sp]
    results["pipe_split_cross_team_1200f"] = {**t_sp, "hash": _canonical_hash(sp_sig)}

    # 3. smooth_track_series on 10 tracks x 1200 frames
    raw_series: list[list[tuple[Any, ...]]] = []
    for k in range(10):
        s = []
        for fi in range(1200):
            cx = 10.0 + 4.0 * math.sin(fi / 70.0 + k) + float(rng.normal(0.0, 0.04))
            cy = 7.0 + 3.0 * math.cos(fi / 65.0 + k) + float(rng.normal(0.0, 0.04))
            s.append((fi, 200.0, 200.0, 45.0, 110.0, 222.5, 310.0, cx, cy, 0.85, 0, 0.0))
        raw_series.append(s)
    t_sm, r_sm = _time_runs(lambda: [smooth_track_series(s, fps) for s in raw_series], runs=runs)
    sm_sig = [[(r[0], round(r[7], 4), round(r[8], 4)) for r in s[::60]] for s in r_sm]
    results["pipe_smooth_10x1200f"] = {**t_sm, "hash": _canonical_hash(sm_sig)}

    # 4. suppress_cross_team_duplicate_tracks on 40 tracks (including 6 cross-team clones)
    def _build_dup_inputs() -> tuple[dict[int, list[tuple[Any, ...]]], dict[int, dict[str, Any]]]:
        ft_d: dict[int, list[tuple[Any, ...]]] = {}
        tm_d: dict[int, dict[str, Any]] = {}
        for tid in range(1, 35):
            t_team = 1 if tid <= 17 else 2
            f0 = (tid % 4) * 200
            f1 = f0 + 400
            tm_d[tid] = {"id": tid, "team": t_team}
            for fi in range(f0, f1):
                bx = 100.0 + (tid % 10) * 90.0
                cx = 2.0 + (tid % 10) * 2.2
                ft_d.setdefault(fi, []).append((tid, bx, 200.0, 45.0, 110.0, bx + 22.5, 310.0, cx, 7.0, 0.85, t_team, 400, 0, 0.0))
        # 6 opposite-team clones of tids 1..6
        for cid_i in range(6):
            tid = 100 + cid_i
            tm_d[tid] = {"id": tid, "team": 2}
            base_tid = cid_i + 1
            f0 = (base_tid % 4) * 200 + 20
            f1 = f0 + 260
            bx = 100.0 + (base_tid % 10) * 90.0 + 2.0
            cx = 2.0 + (base_tid % 10) * 2.2 + 0.05
            for fi in range(f0, f1):
                ft_d.setdefault(fi, []).append((tid, bx, 201.0, 45.0, 110.0, bx + 22.5, 311.0, cx, 7.05, 0.72, 2, 260, 0, 0.0))
        return ft_d, tm_d

    def _run_dup() -> list[int]:
        ft_d, tm_d = _build_dup_inputs()
        return sorted(suppress_cross_team_duplicate_tracks(ft_d, tm_d, fps))

    t_dup, r_dup = _time_runs(_run_dup, runs=runs)
    results["pipe_suppress_xteam_dups"] = {**t_dup, "hash": _canonical_hash(r_dup)}

    # 5. cluster_team_labs_2means on 12,000 dark-vs-dark Lab samples
    c_dark1 = np.array([62.0, 152.0, 142.0], dtype=np.float32)
    c_dark2 = np.array([58.0, 124.0, 96.0], dtype=np.float32)
    labs_12k = [
        (c_dark1 if i < 6000 else c_dark2) + rng.normal(0.0, 7.0, size=3).astype(np.float32)
        for i in range(12000)
    ]
    t_cl, r_cl = _time_runs(lambda: cluster_team_labs_2means(labs_12k), runs=runs)
    results["pipe_cluster_2means_12k"] = {**t_cl, "hash": _canonical_hash((r_cl[0], r_cl[1]))}

    return results


def bench_calib_and_jersey(runs: int = 5) -> dict[str, Any]:
    from vision.calib.court_geometry import COURT_VERTS, project_pts, sanity_check_h
    from vision.calib.ptz_ba import decompose_h_pose, estimate_shared_camera_ba, solve_ptz_fixed_c
    from vision.jersey.intervals import trim_and_merge_intervals
    from vision.jersey.ocr_scoring import LABELS, LABEL_TO_IDX
    from vision.jersey.solver import solve_game_identities_and_trim
    from vision.jersey.types import Segment

    rng = np.random.default_rng(54321)
    fw, fh, fps = 1280, 720, 60.0
    results: dict[str, Any] = {}

    # 1. Calib: estimate_shared_camera_ba (60 anchors x 12 kps)
    clean_anchors: list[dict[str, Any]] = []
    C_true = np.array([14.325, 36.0, -14.5], dtype=np.float64)
    for i in range(60):
        pan = -0.30 + 0.60 * (i / 59.0)
        f_true = 1550.0 + 300.0 * math.sin(i / 10.0)
        H = _make_synthetic_broadcast_h(pan_rad=pan, focal=f_true, fw=fw, fh=fh)
        R, C_rh = decompose_h_pose(H, f_true, fw, fh)
        assert R is not None and C_rh is not None
        proj = project_pts(COURT_VERTS, H)
        vis = np.where((proj[:, 0] >= 20) & (proj[:, 0] <= fw - 20) & (proj[:, 1] >= 20) & (proj[:, 1] <= fh - 20))[0]
        sel = vis[:12]
        cpts = COURT_VERTS[sel].astype(np.float64)
        ipts = proj[sel] + rng.normal(0.0, 0.8, size=(len(sel), 2))
        clean_anchors.append({
            "fi": i * 30,
            "cpts": cpts,
            "ipts": ipts,
            "R": R,
            "C_rh": C_rh + rng.normal(0.0, 0.4, size=3),
            "f_est": f_true + float(rng.normal(0.0, 20.0)),
            "H": H,
        })

    t_ba, r_ba = _time_runs(lambda: estimate_shared_camera_ba(clean_anchors, fw, fh, max_ba_anchors=60), runs=runs)
    results["calib_shared_camera_ba_60anc"] = {
        **t_ba,
        "hash": _canonical_hash((np.round(r_ba[0], 2), round(r_ba[1], 2))),
    }

    # 2. Calib: solve_ptz_fixed_c x 20 anchors
    ptz_samples = clean_anchors[:20]
    probs_12 = np.full(12, 0.9, dtype=np.float64)

    def _run_ptz20() -> list[tuple[bool, float]]:
        out = []
        for a in ptz_samples:
            res = solve_ptz_fixed_c(a["cpts"], a["ipts"], probs_12[:len(a["cpts"])], C_true, fw, fh)
            assert res is not None
            out.append((res["is_valid_main"], round(res["f_px"], 1)))
        return out

    t_ptz, r_ptz = _time_runs(_run_ptz20, runs=runs)
    results["calib_solve_ptz_20x"] = {**t_ptz, "hash": _canonical_hash(r_ptz)}

    # 3. Calib: sanity_check_h x 1000
    hs_60 = [a["H"] for a in clean_anchors]

    def _run_sanity() -> int:
        cnt = 0
        for _ in range(17):
            for H in hs_60:
                if sanity_check_h(H, fw, fh):
                    cnt += 1
        return cnt

    t_san, r_san = _time_runs(_run_sanity, runs=runs)
    results["calib_sanity_check_1020x"] = {**t_san, "hash": _canonical_hash(r_san)}

    # 4. Jersey: trim_and_merge_intervals on 2,000 overlapping assignments
    raw_asgn: list[tuple[int, int, int, int, str, float]] = []
    roster_j = ["0", "1", "3", "5", "7", "11", "15", "23", "31", "35"]
    for i in range(2000):
        tm = 1 if i % 2 == 0 else 2
        j = roster_j[(i // 2) % len(roster_j)]
        f0 = (i // 20) * 180 + int(rng.integers(0, 60))
        f1 = f0 + int(rng.integers(40, 260))
        cf = round(float(rng.uniform(0.45, 0.98)), 3)
        raw_asgn.append((i + 1, f0, f1, tm, j, cf))

    t_trim, r_trim = _time_runs(lambda: trim_and_merge_intervals(raw_asgn, fps=fps), runs=runs)
    results["jersey_trim_merge_2000"] = {**t_trim, "hash": _canonical_hash((len(r_trim[0]), r_trim[1], r_trim[0][::50]))}

    # 5. Jersey: solve_game_identities_and_trim on 100 shots x 12 segments = 1200 segments
    shots: list[tuple[int, int]] = [(s * 400, s * 400 + 380) for s in range(100)]
    segments: list[Segment] = []
    probs_by_seg: dict[int, np.ndarray] = {}
    ocr_by_seg: dict[int, dict[str, Any]] = {}
    seg_id = 0
    for si, (s0, e0) in enumerate(shots):
        for tm in (1, 2):
            for k in range(6):
                f0 = s0 + (k % 2) * 10
                f1 = e0 - (k % 3) * 15
                seg = Segment(seg_id=seg_id, tid=seg_id + 1, team=tm, shot_idx=si, first=f0, last=f1, on_court_frac=0.95 if k < 5 else 0.25)
                segments.append(seg)
                p = np.full(len(LABELS), 0.001, dtype=np.float64)
                j_true = roster_j[(k + (si % 2)) % 8]
                li = LABEL_TO_IDX[j_true]
                if k < 4:
                    p[li] = 0.82
                    p[0] = 0.08
                else:
                    p[li] = 0.22
                    p[0] = 0.55
                p /= p.sum()
                probs_by_seg[seg_id] = p
                seg_id += 1

    class _DummySpec:
        def __init__(self, team_roster: list[str]) -> None:
            self.active_roster = list(team_roster)
            self.alias_map: dict[str, str] = {}
            self.soft_prior = set(team_roster)
            self.opp_prior = None

        def predict_probs(self, sid_x: int, _fb: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
            j_hint = roster_j[((sid_x % 6) + ((sid_x // 12) % 2)) % 8]
            pr = {j: (0.52 if j == j_hint else 0.06) for j in self.active_roster}
            rw = {j: (0.38 if j == j_hint else 0.05) for j in self.active_roster}
            return pr, rw

    specialists = {1: _DummySpec(roster_j[:8]), 2: _DummySpec(roster_j[:8])}
    t_js, r_js = _time_runs(
        lambda: solve_game_identities_and_trim(segments, probs_by_seg, ocr_by_seg, specialists, {}, shots, fps),
        runs=runs,
    )
    results["jersey_solve_100shots"] = {**t_js, "hash": _canonical_hash((r_js[1], r_js[0][::30]))}

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="BasketVision Python performance benchmark & parity suite")
    ap.add_argument("--runs", type=int, default=5, help="Timed iterations per benchmark (default 5)")
    ap.add_argument("--save", type=Path, default=None, help="Optional JSON path to save results")
    ap.add_argument("--compare", type=Path, default=None, help="Optional baseline JSON path to compare speedups & hashes")
    ap.add_argument("--suite", choices=["all", "stats", "ball", "pipeline", "calib_jersey"], default="all")
    args = ap.parse_args()

    out: dict[str, Any] = {
        "meta": {
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "runs": args.runs,
        },
        "benchmarks": {},
    }
    if args.suite in ("all", "stats"):
        out["benchmarks"].update(bench_stats_engine(runs=args.runs))
    if args.suite in ("all", "ball"):
        out["benchmarks"].update(bench_vision_ball(runs=args.runs))
    if args.suite in ("all", "pipeline"):
        out["benchmarks"].update(bench_pipeline(runs=args.runs))
    if args.suite in ("all", "calib_jersey"):
        out["benchmarks"].update(bench_calib_and_jersey(runs=args.runs))

    baseline = None
    if args.compare is not None and args.compare.is_file():
        baseline = json.loads(args.compare.read_text(encoding="utf-8")).get("benchmarks", {})

    print(f"{'Benchmark':34s} | {'Med(ms)':>10s} | {'Range(ms)':>19s} | {'Speedup':>9s} | {'Parity'}")
    print("-" * 92)
    for name, rec in out["benchmarks"].items():
        med = rec["median_ms"]
        rng_s = f"{rec['min_ms']:.3f}..{rec['max_ms']:.3f}"
        sp_s = "-"
        par_s = rec["hash"]
        if baseline and name in baseline:
            b_med = baseline[name]["median_ms"]
            sp = b_med / max(med, 1e-6)
            sp_s = f"{sp:7.1f}x"
            b_h = baseline[name]["hash"]
            par_s = "EXACT" if b_h == rec["hash"] else f"DIFF({b_h}->{rec['hash']})"
        print(f"{name:34s} | {med:10.3f} | {rng_s:>19s} | {sp_s:>9s} | {par_s}")

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
