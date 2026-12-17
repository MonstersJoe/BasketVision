"""Regression & parity tests for Python performance optimizations and audit hardening."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from stats.agent.charts import _norm_jersey_local
from stats.engine import StatsEngine
from stats.engine.validators import _canonicalize_jersey
from stats_test_fixtures import _build_temp_repo, _make_dal_mem_stats_index
from vision.ball.filters import reject_world_stationary_fps
from vision.ball.types import BallObs, _Cand


class TestPythonPerfAndHardening(unittest.TestCase):
    """Verify zero-staleness cache invalidation, batch APIs, and bug-auditor hardening fixes."""

    def test_01_stats_engine_snapshot_and_batch_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, eng = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            frames = [0, 50, 250, 900, 1600, 3200]
            single = [eng.get_segment_at_frame(cid, f) for f in frames]
            batch = eng.get_segments_at_frames(cid, frames)
            self.assertEqual(single, batch)

            with eng.snapshot_context():
                s1 = eng.get_match_summary(cid)
                s2 = eng.get_match_summary(cid)
                self.assertEqual(s1, s2)
                # Mutating returned dict must not corrupt internal cache
                s1["match"]["title"] = "MUTATED"
                s3 = eng.get_match_summary(cid)
                self.assertNotEqual(s3["match"]["title"], "MUTATED")

    def test_02_stats_engine_zero_staleness_on_disk_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, eng = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            s0 = eng.get_match_summary(cid)
            self.assertEqual(s0["match"]["title"], "DAL vs MEM Play-In (2025-04-18)")

            # Immediately overwrite stats_index.json on disk (no sleep!) and verify zero stale read
            stats_path = eng.cache_dir / cid / "stats_index.json"
            payload = _make_dal_mem_stats_index()
            payload["match"]["title"] = "DAL vs MEM Play-In UPDATED"
            raw_new = json.dumps(payload, separators=(",", ":")) + "\n"
            stats_path.write_text(raw_new, encoding="utf-8")
            # Ensure mtime advances even on coarse filesystem ticks
            st = stats_path.stat()
            import os
            os.utime(stats_path, (st.st_atime, st.st_mtime + 1.0))

            s1 = eng.get_match_summary(cid)
            self.assertEqual(s1["match"]["title"], "DAL vs MEM Play-In UPDATED")

    def test_03_unicode_digit_and_split_cache_key_hardening(self) -> None:
        # Unicode superscript '²' has str.isdigit() == True but int('²') raises ValueError
        self.assertEqual(_canonicalize_jersey("\u00b2"), "\u00b2")
        self.assertEqual(_norm_jersey_local("\u00b2"), "\u00b2")
        self.assertEqual(_canonicalize_jersey("#07"), "7")
        self.assertEqual(_canonicalize_jersey("00"), "00")

        with tempfile.TemporaryDirectory() as td:
            _, eng = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            res_dict = eng.compare_splits(cid, split_by="player_on_off", filter_a={"jersey": "3"})
            self.assertTrue(res_dict["ok"])
            # String matching JSON-encoded dict must not collide with dict cache key
            with self.assertRaises(ValueError):
                eng.compare_splits(cid, split_by="player_on_off", filter_a='{"jersey": "3"}')

    def test_04_corrupt_frames_idx_size_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StatsEngine(repo_root=root)
            cdir = eng.cache_dir / "bad_idx_clip"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "frames.mjpg").write_bytes(b"\xff\xd8\xff\xd9")
            # Bogus 4 GiB size entry in frames.idx must fail fast before reading
            (cdir / "frames.idx").write_bytes(struct.pack("<QII", 0, 0xFFFF_FFFF, 0))
            with self.assertRaises(RuntimeError):
                eng._encode_jpeg_pack_clip(cdir, 0, 0, 30.0, root / "out.mp4", None)

    def test_05_reject_world_stationary_fps_mixed_calib_parity(self) -> None:
        def _mk_cand(
            fi: int,
            px: tuple[float, float],
            floor_xy: tuple[float, float] | None,
            conf: float = 0.7,
            is_carried: bool = False,
            carrier_tid: int | None = None,
            overlaps_player: bool = False,
        ) -> _Cand:
            return _Cand(
                fi=fi,
                obs=BallObs(pixels=np.array(px, dtype=np.float64), size=14.0, confidence=conf, warmth=0.6),
                floor_xy=(np.array(floor_xy, dtype=np.float64) if floor_xy is not None else None),
                shift_xy=None,
                court_xy=None,
                z_est=1.0,
                z_lo=0.5,
                z_hi=2.0,
                is_carried=is_carried,
                carrier_tid=carrier_tid,
                overlaps_player=overlaps_player,
                rim_idx=-1,
                rim_dist_px=999.0,
                rim_rel_px=None,
            )

        # Exact BUG-25 repro: 39 calibrated frames + 1 uncalibrated dropout frame (fi=20)
        cands_repro: dict[int, list[_Cand]] = {}
        for fi in range(40):
            fxy = None if fi == 20 else (5.0, -4.0)
            cands_repro[fi] = [_mk_cand(fi, (400.0, 120.0), fxy)]
        self.assertEqual(reject_world_stationary_fps(cands_repro, fps=30.0), {})

        # Randomized mixed-calibration parity test against exact naive reference loop
        def _naive_ref(cands_by_frame: dict[int, list[_Cand]], fps: float = 30.0) -> dict[int, list[_Cand]]:
            frames_sorted = sorted(cands_by_frame.keys())
            step_f = max(1, int(round(fps / 30.0)))
            win_half = max(6, int(round(1.0 * fps)))
            min_hits = max(4, int(round(0.22 * fps / max(1, step_f))))
            min_span_f = max(4, int(round(0.30 * fps)))
            oncourt_span_f = max(8, int(round(0.65 * fps)))
            persist_span_f = max(6, int(round(0.36 * fps)))
            persist_hits = max(5, int(round(0.22 * fps / max(1, step_f))))
            pix_r2 = 2.4 * 2.4
            out: dict[int, list[_Cand]] = {}
            for idx_f, fi in enumerate(frames_sorted):
                lo_i = bisect_left(frames_sorted, fi - win_half)
                hi_i = bisect_right(frames_sorted, fi + win_half)
                nw_all = (hi_i - lo_i) - 1
                nw_left = idx_f - lo_i
                nw_right = (hi_i - 1) - idx_f
                kept: list[_Cand] = []
                for cand in cands_by_frame[fi]:
                    use_world = cand.floor_xy is not None
                    if use_world:
                        assert cand.floor_xy is not None
                        fx, fy = float(cand.floor_xy[0]), float(cand.floor_xy[1])
                        in_court = (-0.25 <= fx <= 28.90) and (-0.25 <= fy <= 15.49)
                        eff_r = 0.40 + min(0.28, 0.025 * max(0.0, -fy - 2.0))
                        r2 = eff_r * eff_r
                    else:
                        fx, fy = float(cand.obs.pixels[0]), float(cand.obs.pixels[1])
                        in_court = False
                        r2 = pix_r2
                    hits_all = hits_left = hits_right = 0
                    car_in = 1 if (cand.is_carried and cand.carrier_tid is not None) else 0
                    f_min = f_max = fi
                    for j in range(lo_i, hi_i):
                        fj = frames_sorted[j]
                        if fj == fi:
                            continue
                        matched = False
                        matched_car = False
                        for q in cands_by_frame[fj]:
                            if use_world:
                                if q.floor_xy is None:
                                    continue
                                dx = float(q.floor_xy[0]) - fx
                                dy = float(q.floor_xy[1]) - fy
                                if dx * dx + dy * dy <= r2:
                                    matched = True
                                    if q.is_carried and q.carrier_tid is not None:
                                        matched_car = True
                                    break
                            else:
                                dx = float(q.obs.pixels[0]) - fx
                                dy = float(q.obs.pixels[1]) - fy
                                if dx * dx + dy * dy <= r2:
                                    matched = True
                                    if q.is_carried or q.overlaps_player:
                                        matched_car = True
                                    break
                        if matched:
                            hits_all += 1
                            if fj < fi:
                                hits_left += 1
                            else:
                                hits_right += 1
                            if matched_car:
                                car_in += 1
                            f_min = min(f_min, fj)
                            f_max = max(f_max, fj)
                    span_f = f_max - f_min
                    req_span = oncourt_span_f if (in_court and cand.obs.confidence >= 0.55) else min_span_f
                    is_stat = False
                    if hits_all >= min_hits and span_f >= req_span:
                        if nw_all > 0 and (hits_all / float(nw_all)) >= 0.40:
                            is_stat = True
                        elif nw_left >= min_hits and (hits_left / float(nw_left)) >= 0.45:
                            is_stat = True
                        elif nw_right >= min_hits and (hits_right / float(nw_right)) >= 0.45:
                            is_stat = True
                    if use_world and (not in_court) and hits_all >= persist_hits and span_f >= persist_span_f:
                        is_stat = True
                    if (not is_stat) or ((car_in / float(hits_all + 1)) >= 0.55):
                        kept.append(cand)
                if kept:
                    out[fi] = kept
            return out

        rng = np.random.default_rng(12345)
        mixed: dict[int, list[_Cand]] = {}
        for fi in range(90):
            row: list[_Cand] = []
            # Stationary off-court FP with 30% calib dropout
            fxy_fp = None if rng.random() < 0.30 else (float(5.0 + rng.normal(0, 0.05)), float(-4.0 + rng.normal(0, 0.05)))
            row.append(_mk_cand(fi, (400.0 + float(rng.normal(0, 0.4)), 120.0 + float(rng.normal(0, 0.4))), fxy_fp))
            # Stationary carried on-court hold with 25% calib dropout
            fxy_hold = None if rng.random() < 0.25 else (14.0 + float(rng.normal(0, 0.05)), 7.5 + float(rng.normal(0, 0.05)))
            carried = bool(rng.random() < 0.70)
            row.append(
                _mk_cand(
                    fi,
                    (640.0 + float(rng.normal(0, 0.4)), 360.0 + float(rng.normal(0, 0.4))),
                    fxy_hold,
                    is_carried=carried,
                    carrier_tid=(7 if carried else None),
                    overlaps_player=bool(rng.random() < 0.50),
                )
            )
            # Moving ball + occasional second cand on same pixel
            fxy_mov = None if rng.random() < 0.20 else (3.0 + 0.25 * fi, 4.0 + 0.08 * fi)
            row.append(_mk_cand(fi, (200.0 + 5.0 * fi, 250.0 + 1.5 * fi), fxy_mov))
            mixed[fi] = row

        got = reject_world_stationary_fps(mixed, fps=30.0)
        exp = _naive_ref(mixed, fps=30.0)
        self.assertEqual(sorted(got.keys()), sorted(exp.keys()))
        for fi in exp:
            self.assertEqual([id(c) for c in got[fi]], [id(c) for c in exp[fi]])


if __name__ == "__main__":
    unittest.main()
