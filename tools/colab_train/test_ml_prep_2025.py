"""Unit & Smoke Verification Suite for 2025 Generalization ML Prep (Phase 0 / Phase 1 Round 0 / Phase 2).

Covers:
  1. FrameCache v3 decoding (`frames.mp4 + frames.vidx` hybrid & `full60` without `.vidx`)
     + OpenCV vs FFmpeg fallback frame-index parity on real `bin/data/cache/2025-01-27-was-vs-dal`
     and `bin/data/cache/wasdal_seg`.
  2. CRITICAL ZERO-LEAK RULE: `EXCLUDED_CLIPS = {"wasdal_seg"}` guards ALL 3 datasets
     (`court_kp_ds`, `ball_temporal_ds`, `jersey_reader_ds`).
  3. `export_colab_datasets.py`: `neg_noball` / `neg_hard_fp` mining, multi-fps `step in {2, 3}`
     triplets on 60fps sources, `arena_id` metadata & strict `train_arenas ∩ val_arenas = ∅`,
     global ZIP budget cap at JPEG Q=85, and multi-modal Lab `score_torso_crop_quality`.
  4. `nba_floor_repaint.py`: exact NBA geometry directly from `bin/data/courts/nba.json`
     (`r3=7.24m`, never FIBA `6.86m`, never imports `court_draw`), foreground & white-line
     preservation, letterbox padding bit-exactness, and color gamut repaint on real frames.
  5. `train_court_kp_local.py`: 1-batch CPU smoke run + STRICT 2-output FP32 ONNX export &
     immediate `onnxruntime` shape/dtype/parity validation + protected-model write refusal.
  6. `train_ball_wasb_local.py`: 1-batch CPU smoke run + FP32 ONNX export & ORT check +
     multi-stride `step in {2, 3}` loading & `noball_fpr` metric reporting.
  7. Notebook JSON validity, AST parse of every code cell, zero `vram_gb >= 10` asserts,
     and 8 GB RTX 5060 vs 16 GB T4 auto-batching verification.

Usage:
  python tools/colab_train/test_ml_prep_2025.py
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

COLAB_DIR = Path(__file__).resolve().parent
PROJECT = COLAB_DIR.parents[1]
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import export_colab_datasets as ecd  # noqa: E402
import nba_floor_repaint as nfr  # noqa: E402
import train_ball_wasb_local as tbw  # noqa: E402
import train_court_kp_local as tck  # noqa: E402


class TestMLPrep2025(unittest.TestCase):
    """Fast deterministic tests (CPU-safe, zero GPU VRAM contention)."""

    def test_01_framecache_v3_decoding_and_ffmpeg_parity(self) -> None:
        """Verify FrameCache v3 decoding on hybrid (`frames.vidx`) and full60 (`wasdal_seg`) caches."""
        # 1a. Hybrid v3 cache (`2025-01-27-was-vs-dal`: frames.mp4 + frames.vidx)
        dal_dir = ecd.CACHE_ROOT / "2025-01-27-was-vs-dal"
        self.assertTrue((dal_dir / "frames.mp4").is_file(), f"Missing v3 cache: {dal_dir}")
        self.assertTrue((dal_dir / "frames.vidx").is_file(), f"Missing frames.vidx in {dal_dir}")

        with ecd.ClipFrameReader(dal_dir) as reader:
            self.assertEqual(reader.mode, "h264_mp4")
            self.assertEqual((reader.w, reader.h), (1280, 720))
            self.assertGreater(reader.fps, 59.0)
            self.assertIsNotNone(reader._vidx)

            # Live broadcast frame inside shot 0 ([14400, 18269])
            fi = 15000
            self.assertTrue(reader.is_keyframe(fi))
            rgb_cv = reader.read_rgb(fi)
            self.assertEqual(rgb_cv.shape, (720, 1280, 3))
            self.assertEqual(rgb_cv.dtype, np.uint8)
            self.assertGreater(float(rgb_cv.mean()), 10.0)

            # Verify multi-fps step=2 and step=3 triplets resolve strictly distinct video frames
            trip2 = reader.resolve_triplet(fi, 2, 14400, 18269)
            trip3 = reader.resolve_triplet(fi, 3, 14400, 18269)
            self.assertIsNotNone(trip2)
            self.assertIsNotNone(trip3)
            self.assertEqual(len({reader.frame_offset_id(t) for t in trip2}), 3)
            self.assertEqual(len({reader.frame_offset_id(t) for t in trip3}), 3)
            self.assertEqual(trip2[2] - trip2[1], 2)
            self.assertEqual(trip3[2] - trip3[1], 3)

            # Verify OpenCV CAP_FFMPEG decode matches FFmpeg subprocess fallback at exact video frame index
            # Use an early keyframe (fi=0 -> vf=0) so FFmpeg select=eq(n,0) finishes in <0.5s
            rgb_cv0 = reader.read_rgb(0)
            rgb_ff0 = reader._read_v3_ffmpeg(0)
            self.assertEqual(rgb_cv0.shape, rgb_ff0.shape)
            psnr = float(cv2.PSNR(rgb_cv0, rgb_ff0))
            self.assertGreater(psnr, 38.0, f"OpenCV vs FFmpeg frame-0 PSNR too low: {psnr:.2f} dB")

        # 1b. Full60 v3 cache (`wasdal_seg`: frames.mp4 WITHOUT frames.vidx)
        wasdal_dir = ecd.CACHE_ROOT / "wasdal_seg"
        if (wasdal_dir / "frames.mp4").is_file():
            with ecd.ClipFrameReader(wasdal_dir) as r_wd:
                self.assertEqual(r_wd.mode, "h264_mp4")
                self.assertIsNone(r_wd._vidx)
                self.assertTrue(r_wd.is_keyframe(100))
                self.assertEqual(r_wd.frame_offset_id(100), 100)
                im = r_wd.read_rgb(100)
                self.assertEqual(im.shape, (r_wd.h, r_wd.w, 3))
                self.assertGreater(float(im.mean()), 10.0)

    def test_02_wasdal_seg_excluded_from_all_three_datasets(self) -> None:
        """CRITICAL ZERO-LEAK RULE: wasdal_seg MUST be excluded from court_kp, ball_temporal, AND jersey_reader."""
        self.assertIn("wasdal_seg", ecd.EXCLUDED_CLIPS)
        self.assertTrue(ecd.is_excluded_clip("wasdal_seg"))
        self.assertTrue(ecd.is_excluded_clip("WASDAL_SEG"))

        args = ecd.parse_args(["--clips", "wasdal_seg", "--task", "all", "--dry-run"])
        self.assertIsNone(ecd.load_clip_bundle("wasdal_seg", args))

        # Even if a caller directly injects a mock `wasdal_seg` bundle into any planner, it MUST be filtered out!
        dal_bundle = ecd.load_clip_bundle("2025-01-27-was-vs-dal_18m", args)
        self.assertIsNotNone(dal_bundle)
        try:
            fake_wasdal = dict(dal_bundle)
            fake_wasdal["clip"] = "wasdal_seg"
            fake_wasdal["arena_id"] = "DAL"

            ball_recs, ball_sum = ecd.plan_ball_dataset([fake_wasdal, dal_bundle], args)
            self.assertGreater(len(ball_recs), 0)
            self.assertTrue(all("wasdal_seg" not in r["clip"].lower() for r in ball_recs))
            self.assertIn("wasdal_seg", ball_sum["excluded_clips"])

            court_recs, court_sum = ecd.plan_court_dataset([fake_wasdal, dal_bundle], args)
            self.assertGreater(len(court_recs), 0)
            self.assertTrue(all("wasdal_seg" not in r["clip"].lower() for r in court_recs))
            self.assertIn("wasdal_seg", court_sum["excluded_clips"])

            # Jersey planner with fake_wasdal + nonexistent ebard zip -> must skip wasdal_seg cleanly
            args_no_eb = ecd.parse_args(["--ebard-zip", "nonexistent_ebard_test.zip", "--dry-run"])
            jersey_recs, _ = ecd.plan_jersey_dataset([fake_wasdal], args_no_eb)
            self.assertEqual(len(jersey_recs), 0)
        finally:
            dal_bundle["reader"].close()

    def test_03_export_ball_negatives_multistep_arena_split_and_floor_palette(self) -> None:
        """Verify neg_noball/neg_hard_fp counts, step in {2,3}, arena-disjoint split, budget cap, and Lab floor scoring."""
        args = ecd.parse_args(["--clips", "2025-01-27-was-vs-dal_18m", "--task", "both", "--dry-run"])
        self.assertEqual(args.jpeg_quality, 85)
        bundle = ecd.load_clip_bundle("2025-01-27-was-vs-dal_18m", args)
        self.assertIsNotNone(bundle)
        try:
            self.assertEqual(bundle["arena_id"], "DAL")
            ball_recs, ball_sum = ecd.plan_ball_dataset([bundle], args)
            by_t = ball_sum["by_type"]
            n_noball = by_t["neg_noball"]["train"] + by_t["neg_noball"]["val"]
            n_hfp = by_t["neg_hard_fp"]["train"] + by_t["neg_hard_fp"]["val"]
            n_pos = by_t["pos"]["train"] + by_t["pos"]["val"]
            # Previously neg_noball was starved to 4 frames; must now be substantial!
            self.assertGreaterEqual(n_noball, 40, f"neg_noball still starved: {n_noball}")
            self.assertGreaterEqual(n_hfp, 40, f"neg_hard_fp too small: {n_hfp}")
            neg_ratio = (len(ball_recs) - n_pos) / max(1, len(ball_recs))
            self.assertGreaterEqual(neg_ratio, 0.20, f"Negative ratio too low: {neg_ratio:.3f}")

            # Verify step in {2, 3} exported on 60fps broadcast samples
            pos_sample = next(r for r in ball_recs if r["sample_type"] == "pos")
            self.assertIn("2", pos_sample["triplets_by_step"])
            self.assertIn("3", pos_sample["triplets_by_step"])
            self.assertEqual(pos_sample["arena_id"], "DAL")

            # Verify court_kp_ds includes arena_id, H_896, and player_boxes_896
            court_recs, court_sum = ecd.plan_court_dataset([bundle], args)
            bc_rec = next(r for r in court_recs if r["is_broadcast"] == 1)
            self.assertEqual(bc_rec["arena_id"], "DAL")
            self.assertIsNotNone(bc_rec["H_896"])
            self.assertEqual(len(bc_rec["H_896"]), 9)
            self.assertIsInstance(bc_rec["player_boxes_896"], list)

            # Verify strict arena-disjoint splitting when >=3 arenas exist
            arena_weights = {"DAL": 500, "BOS": 400, "NYK": 350, "CLE": 300, "MIL": 300}
            amap = ecd.assign_arena_splits(arena_weights, val_ratio=0.25, seed=42)
            tr_a = {a for a, sp in amap.items() if sp == "train"}
            va_a = {a for a, sp in amap.items() if sp == "val"}
            self.assertTrue(len(tr_a) >= 2 and len(va_a) >= 1 and tr_a.isdisjoint(va_a))

            # Verify multi-modal Lab floor palette scoring works on NBA Cup crimson/blue floors
            crimson_floor = np.full((96, 96, 3), (176, 26, 40), dtype=np.uint8)
            blue_floor = np.full((96, 96, 3), (24, 68, 168), dtype=np.uint8)
            white_jersey = np.full((96, 96, 3), (240, 240, 242), dtype=np.uint8)
            cv2.putText(white_jersey, "23", (22, 66), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 24), 4)
            pal_rgb = np.array([[[176, 26, 40], [24, 68, 168]]], dtype=np.uint8)
            pal_lab = cv2.cvtColor(pal_rgb, cv2.COLOR_RGB2LAB).reshape(2, 3).astype(np.float32)

            _, f_crim_legacy = ecd.score_torso_crop_quality(crimson_floor, floor_palette_lab=None)
            _, f_crim_lab = ecd.score_torso_crop_quality(crimson_floor, floor_palette_lab=pal_lab)
            _, f_blue_lab = ecd.score_torso_crop_quality(blue_floor, floor_palette_lab=pal_lab)
            _, f_jersey_lab = ecd.score_torso_crop_quality(white_jersey, floor_palette_lab=pal_lab)
            self.assertLess(f_crim_legacy, 0.05)  # legacy maple HSV completely missed NBA Cup crimson!
            self.assertGreater(f_crim_lab, 0.95)
            self.assertGreater(f_blue_lab, 0.95)
            self.assertLess(f_jersey_lab, 0.05)

            # Verify real per-clip Lab palette estimation runs cleanly on v3 cache
            est_pal = ecd.estimate_clip_floor_palette_lab(
                bundle["reader"], bundle["trusted_h"], bundle["player_boxes"], bundle["spec"], n_samples=4
            )
            self.assertIsNotNone(est_pal)
            self.assertEqual(est_pal.ndim, 2)
            self.assertEqual(est_pal.shape[1], 3)
        finally:
            bundle["reader"].close()

    def test_04_nba_floor_repaint_pure_nba_geometry_and_real_frame(self) -> None:
        """Verify nba_floor_repaint uses pure nba.json geometry (NOT FIBA court_draw) & preserves players/lines/letterbox."""
        src_text = (COLAB_DIR / "nba_floor_repaint.py").read_text(encoding="utf-8")
        self.assertNotIn("import court_draw", src_text)
        self.assertNotIn("from court_draw", src_text)

        repainter = nfr.NBAFloorRepainter()
        spec = repainter.spec
        self.assertAlmostEqual(spec["length"], 28.65, places=2)
        self.assertAlmostEqual(spec["width"], 15.24, places=2)
        self.assertAlmostEqual(spec["paintWidth"], 4.88, places=2)
        self.assertAlmostEqual(spec["paintDepth"], 5.79, places=2)
        self.assertAlmostEqual(spec["threeRadius"], 7.24, places=2)
        self.assertAlmostEqual(spec["cornerThreeDist"], 0.91, places=2)
        self.assertAlmostEqual(spec["rimToBaseline"], 1.60, places=2)

        # Verify inside_3pt_left arc points are strictly at radius 7.24m from left hoop (1.60, 7.62), NOT FIBA 6.86m!
        poly3 = repainter.geom["inside_3pt_left"]
        arc_pts = poly3[2:-2]
        dists = np.hypot(arc_pts[:, 0] - 1.60, arc_pts[:, 1] - 7.62)
        self.assertTrue(np.allclose(dists, 7.24, atol=1e-3), f"Non-NBA 3pt radius detected: {dists.min()}..{dists.max()}")

        # Verify NBA Cup center runway spans full length [0, 28.65] with paintWidth 4.88m
        rw = repainter.geom["center_runway"]
        self.assertAlmostEqual(float(rw[:, 0].max() - rw[:, 0].min()), 28.65, places=2)
        self.assertAlmostEqual(float(rw[:, 1].max() - rw[:, 1].min()), 4.88, places=2)

        # Test repainting on a real calibrated v3 frame (896x512 letterboxed)
        dal_dir = ecd.CACHE_ROOT / "2025-01-27-was-vs-dal_18m"
        trusted_h, _, _ = ecd.load_calib_bvbin(dal_dir / "calib.bvbin")
        pboxes = ecd.load_tracks_bvbin_boxes(dal_dir / "tracks.bvbin")
        fi = next(f for f, (_, rms) in sorted(trusted_h.items()) if rms < 3.0 and len(pboxes.get(f, ())) >= 5)
        H, _ = trusted_h[fi]
        with ecd.ClipFrameReader(dal_dir) as reader:
            rgb = reader.read_rgb(fi)

        canvas, r_lb, nw_lb, nh_lb, left_lb, top_lb = ecd.letterbox_rgb(rgb, ecd.KP_W, ecd.KP_H)
        A_lb = np.array([[r_lb, 0.0, float(left_lb)], [0.0, r_lb, float(top_lb)], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_896 = A_lb @ H
        boxes_896 = [(bx * r_lb + left_lb, by * r_lb + top_lb, bw * r_lb, bh * r_lb) for (bx, by, bw, bh, _, _) in pboxes[fi]]

        # Repaint with vivid crimson NBA Cup palette
        crim_pal = nfr.NBA_2025_PALETTES[0]  # cup_crimson_charcoal
        out_crim, info = repainter.repaint(
            canvas, H=H_896, player_boxes=boxes_896, palette=crim_pal, rng=random.Random(7), add_glare=True, preserve_letterbox=True
        )
        self.assertTrue(info["applied"])
        self.assertEqual(out_crim.shape, canvas.shape)
        self.assertEqual(out_crim.dtype, np.uint8)
        # Gray-114 top/bottom letterbox bars must stay 100% bit-exact!
        if top_lb > 0:
            self.assertEqual(int(np.max(np.abs(out_crim[:top_lb].astype(int) - canvas[:top_lb].astype(int)))), 0)
        # Court area must actually change color strongly toward crimson (mean R > mean B significantly)
        masks = repainter.build_region_masks(H_896, ecd.KP_W, ecd.KP_H)
        court_sel = masks["outer_court"] > 127
        self.assertGreater(float(np.mean(np.abs(out_crim[court_sel].astype(float) - canvas[court_sel].astype(float)))), 20.0)
        self.assertGreater(float(out_crim[court_sel, 0].mean()), float(out_crim[court_sel, 2].mean()) + 30.0)

        # Verify keypoint-estimated homography fallback also works when H=None
        verts = ecd.build_court_vertices_33(spec)
        kps_896, vis = ecd.project_court_verts_to_letterbox(H, verts, rgb.shape[1], rgb.shape[0], ecd.KP_W, ecd.KP_H)
        out_fb, info_fb = repainter.repaint(
            canvas, H=None, kps_xy=kps_896, vis=vis, player_boxes=None, palette=nfr.NBA_2025_PALETTES[1], rng=random.Random(9)
        )
        self.assertTrue(info_fb["applied"])
        self.assertGreater(float(out_fb[court_sel, 2].mean()), float(out_fb[court_sel, 0].mean()) + 15.0)

    def test_04b_colored_court_lines_preservation_and_speed(self) -> None:
        """Verify non-white/colored court lines (GSW red, gold, blue, teal, charcoal) are detected, preserved, and fast (<=55ms/img)."""
        # 1. Verify colored-line detection (e.g. GSW City Edition RED lines on maple wood) does NOT under-trigger!
        syn_floor = np.full((256, 448, 3), (208, 178, 136), dtype=np.uint8)
        line_band = np.zeros((256, 448), dtype=np.uint8)
        cv2.line(syn_floor, (40, 128), (408, 128), (196, 26, 38), 3)
        cv2.line(line_band, (40, 128), (408, 128), 255, 7)
        alpha_red = nfr._compute_white_line_preservation_alpha(syn_floor, line_band)
        self.assertGreater(
            float(alpha_red[127:130, 80:360].mean()),
            0.70,
            f"Red GSW-style court line detection under-triggered: {alpha_red[127:130, 80:360].mean():.3f}",
        )

        # 2. Verify synthetic colored-line tinting on a real calibrated frame (all 5 curated colors + 25% default prob + speed)
        repainter = nfr.NBAFloorRepainter()
        dal_dir = ecd.CACHE_ROOT / "2025-01-27-was-vs-dal_18m"
        trusted_h, _, _ = ecd.load_calib_bvbin(dal_dir / "calib.bvbin")
        pboxes = ecd.load_tracks_bvbin_boxes(dal_dir / "tracks.bvbin")
        fi = next(f for f, (_, rms) in sorted(trusted_h.items()) if rms < 3.0 and len(pboxes.get(f, ())) >= 5)
        H, _ = trusted_h[fi]
        with ecd.ClipFrameReader(dal_dir) as reader:
            rgb = reader.read_rgb(fi)
        canvas, r_lb, _, _, left_lb, top_lb = ecd.letterbox_rgb(rgb, ecd.KP_W, ecd.KP_H)
        A_lb = np.array([[r_lb, 0.0, float(left_lb)], [0.0, r_lb, float(top_lb)], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_896 = A_lb @ H
        boxes_896 = [(bx * r_lb + left_lb, by * r_lb + top_lb, bw * r_lb, bh * r_lb) for (bx, by, bw, bh, _, _) in pboxes[fi]]

        # Compare white-line preserved vs explicit crimson_red lines on light hardwood palette
        wood_pal = next(p for p in nfr.NBA_2025_PALETTES if p["name"] == "dark_intuit_charcoal")
        out_white, info_w = repainter.repaint(
            canvas, H=H_896, player_boxes=boxes_896, palette=wood_pal, rng=random.Random(101),
            add_glare=False, preserve_letterbox=True, line_recolor_p=0.0,
        )
        out_red, info_r = repainter.repaint(
            canvas, H=H_896, player_boxes=boxes_896, palette=wood_pal, rng=random.Random(101),
            add_glare=False, preserve_letterbox=True, line_recolor_p=1.0, line_color="crimson_red",
        )
        self.assertFalse(info_w["line_recolored"])
        self.assertTrue(info_r["line_recolored"])
        self.assertEqual(info_r["line_color_name"], "crimson_red")
        if top_lb > 0:
            self.assertEqual(int(np.max(np.abs(out_red[:top_lb].astype(int) - canvas[:top_lb].astype(int)))), 0)

        # Locate actual white line pixels inside warped NBA line band and confirm red tint increased (R - B) sharply
        masks = repainter.build_region_masks(H_896, ecd.KP_W, ecd.KP_H)
        line_alpha_full = nfr._compute_white_line_preservation_alpha(canvas, masks["court_lines"])
        line_sel = line_alpha_full > 0.55
        self.assertGreater(int(line_sel.sum()), 200)
        rb_white = float(out_white[line_sel, 0].mean() - out_white[line_sel, 2].mean())
        rb_red = float(out_red[line_sel, 0].mean() - out_red[line_sel, 2].mean())
        self.assertGreater(rb_red, rb_white + 35.0, f"Crimson lines did not shift R-B enough: white={rb_white:.1f}, red={rb_red:.1f}")

        # Verify all 5 curated colored-line names work & default 25% probability triggers ~25% of draws
        for cname in nfr.NBA_COLORED_LINE_PALETTES:
            _, info_c = repainter.repaint(
                canvas, H=H_896, player_boxes=boxes_896, palette=wood_pal, rng=random.Random(7), line_color=cname
            )
            self.assertTrue(info_c["line_recolored"])
            self.assertEqual(info_c["line_color_name"], cname)

        n_recol = 0
        rng_p = random.Random(2025)
        t0 = time.perf_counter()
        n_bench = 10
        for i in range(40):
            _, inf = repainter.repaint(
                canvas, H=H_896, player_boxes=boxes_896, rng=rng_p, line_recolor_p=0.25,
                cache_key="bench_img" if i >= n_bench else None,
            )
            if i == n_bench - 1:
                cold_ms = (time.perf_counter() - t0) * 1000.0 / n_bench
            if inf.get("line_recolored"):
                n_recol += 1
        self.assertTrue(3 <= n_recol <= 22, f"Unexpected 25% line_recolor_p rate: {n_recol}/40")
        self.assertLessEqual(cold_ms, 55.0, f"Colored-line repaint too slow: {cold_ms:.1f} ms/img > 55 ms/img")

    def test_05_court_kp_local_1batch_smoke_and_strict_2output_fp32_onnx(self) -> None:
        """1-batch CPU smoke run of train_court_kp_local.py + STRICT 2-output FP32 ONNX verification."""
        self.assertEqual(tck.DEFAULT_CFG["teacher_distill"], "off")

        # Verify VRAM auto-adaptation table (RTX 5060 8 GB vs Colab T4 16 GB)
        self.assertEqual(tck.detect_gpu_and_batch_config(tck.torch.device("cpu"))[:2], (2, 1))

        tmp_root = Path(tempfile.mkdtemp(prefix="bv_court_smoke_"))
        try:
            ds_dir = tmp_root / "court_kp_ds"
            (ds_dir / "images" / "test_clip").mkdir(parents=True, exist_ok=True)
            spec = nfr.load_nba_court_spec()
            verts = ecd.build_court_vertices_33(spec)

            # Pull 6 real frames (4 broadcast + 2 cutaway) from v3 cache
            dal_dir = ecd.CACHE_ROOT / "2025-01-27-was-vs-dal_18m"
            trusted_h, _, _ = ecd.load_calib_bvbin(dal_dir / "calib.bvbin")
            pboxes = ecd.load_tracks_bvbin_boxes(dal_dir / "tracks.bvbin")
            bc_frames = [f for f, (_, rms) in sorted(trusted_h.items()) if rms < 3.0][:4]
            cut_frames = [100, 300]

            rows_tr, rows_va = [], []
            with ecd.ClipFrameReader(dal_dir) as reader:
                r_lb, _, _, left_lb, top_lb = ecd.compute_letterbox_params(reader.w, reader.h, ecd.KP_W, ecd.KP_H)
                A_lb = np.array([[r_lb, 0.0, float(left_lb)], [0.0, r_lb, float(top_lb)], [0.0, 0.0, 1.0]], dtype=np.float64)
                for idx, fi in enumerate(bc_frames):
                    rgb = reader.read_rgb(fi)
                    rel = f"images/test_clip/f{fi:06d}.jpg"
                    ecd.save_resized_rgb_jpeg(rgb, ds_dir / rel, ecd.KP_W, ecd.KP_H, 85, letterbox=True)
                    H, rms = trusted_h[fi]
                    kps_xy, vis = ecd.project_court_verts_to_letterbox(H, verts, reader.w, reader.h, ecd.KP_W, ecd.KP_H)
                    H_896 = (A_lb @ H).reshape(-1)
                    H_896 = H_896 / H_896[8]
                    boxes_896 = [[bx * r_lb + left_lb, by * r_lb + top_lb, bw * r_lb, bh * r_lb] for (bx, by, bw, bh, _, _) in pboxes.get(fi, ())]
                    row = {
                        "clip": "test_clip",
                        "arena_id": "DAL" if idx < 3 else "BOS",
                        "court_style": "regular",
                        "shot_id": f"test_clip:shot_{idx:03d}",
                        "frame_idx": fi,
                        "image": rel,
                        "is_broadcast": 1,
                        "kps_896": kps_xy.tolist(),
                        "vis": [int(v) for v in vis.tolist()],
                        "n_vis": int(vis.sum()),
                        "calib_rms_px": float(rms),
                        "H_896": H_896.tolist(),
                        "player_boxes_896": boxes_896,
                        "orig_wh": [reader.w, reader.h],
                    }
                    (rows_tr if idx < 3 else rows_va).append(row)
                for idx, fi in enumerate(cut_frames):
                    rgb = reader.read_rgb(fi)
                    rel = f"images/test_clip/f{fi:06d}.jpg"
                    ecd.save_resized_rgb_jpeg(rgb, ds_dir / rel, ecd.KP_W, ecd.KP_H, 85, letterbox=True)
                    row = {
                        "clip": "test_clip",
                        "arena_id": "DAL" if idx == 0 else "BOS",
                        "court_style": "regular",
                        "shot_id": f"test_clip:cut_{idx:03d}",
                        "frame_idx": fi,
                        "image": rel,
                        "is_broadcast": 0,
                        "kps_896": [[0.0, 0.0]] * 33,
                        "vis": [0] * 33,
                        "n_vis": 0,
                        "calib_rms_px": -1.0,
                        "H_896": None,
                        "player_boxes_896": [],
                        "orig_wh": [reader.w, reader.h],
                    }
                    (rows_tr if idx == 0 else rows_va).append(row)

            ecd.write_jsonl(ds_dir / "train.jsonl", rows_tr)
            ecd.write_jsonl(ds_dir / "val.jsonl", rows_va)
            (ds_dir / "meta.json").write_text(json.dumps({"split_mode": "arena", "hflip_perm_33": tck.HFLIP_PERM_33}), encoding="utf-8")

            out_onnx = tmp_root / "work" / "court_keypoints_v3_r0.onnx"
            cli = [
                "--data-dir", str(ds_dir),
                "--work-dir", str(tmp_root / "work"),
                "--output-onnx", str(out_onnx),
                "--round0-init", "none",
                "--backbone", "resnet34",
                "--fpn-dim", "64",
                "--no-pretrained",
                "--epochs", "1",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--num-workers", "0",
                "--max-steps-per-epoch", "1",
                "--repaint-prob", "1.0",
                "--cpu",
            ]
            payload = tck.train_court_kp(tck.parse_args(cli))
            self.assertTrue(out_onnx.is_file())
            self.assertTrue(payload["strict_2_output_fp32"])
            self.assertEqual(payload["teacher_distill"], "off")
            outs = payload["onnx_verify"]["outputs"]
            self.assertEqual(len(outs), 2)
            self.assertEqual(outs[0][0], "heatmaps")
            self.assertEqual(outs[0][2], "tensor(float)")
            self.assertEqual(outs[0][1][1:], [33, 128, 224])
            self.assertEqual(outs[1][0], "visibility")
            self.assertEqual(outs[1][2], "tensor(float)")
            self.assertEqual(outs[1][1][1:], [33])

            # Verify protected-model write refusal
            with self.assertRaises(RuntimeError):
                core_dummy = tck.CourtKeypointV2Net("resnet34", fpn_dim=64, pretrained=False)
                tck.export_and_verify_court_onnx(
                    core_dummy, tmp_root / "court_keypoints.onnx", tck.torch.zeros(1, 3, 512, 896), tck.DEFAULT_CFG
                )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_06_ball_wasb_local_1batch_smoke_and_fp32_onnx(self) -> None:
        """1-batch CPU smoke run of train_ball_wasb_local.py + multi-step loading + FP32 ONNX verification."""
        tmp_root = Path(tempfile.mkdtemp(prefix="bv_ball_smoke_"))
        try:
            ds_dir = tmp_root / "ball_temporal_ds"
            fdir = ds_dir / "frames" / "test_clip"
            fdir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(123)
            for idx in range(20):
                img = rng.integers(30, 210, size=(288, 512, 3), dtype=np.uint8)
                cv2.imwrite(str(fdir / f"f{idx:06d}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

            def _mk(shot: str, arena: str, center: int, stype: str, hb: int) -> dict:
                return {
                    "clip": "test_clip",
                    "arena_id": arena,
                    "shot_id": shot,
                    "frame_idx": center,
                    "fps": 59.94,
                    "frames": [f"frames/test_clip/f{center - 2:06d}.jpg", f"frames/test_clip/f{center:06d}.jpg", f"frames/test_clip/f{center + 2:06d}.jpg"],
                    "triplets_by_step": {
                        "2": [f"frames/test_clip/f{center - 2:06d}.jpg", f"frames/test_clip/f{center:06d}.jpg", f"frames/test_clip/f{center + 2:06d}.jpg"],
                        "3": [f"frames/test_clip/f{center - 3:06d}.jpg", f"frames/test_clip/f{center:06d}.jpg", f"frames/test_clip/f{center + 3:06d}.jpg"],
                    },
                    "has_ball": hb,
                    "ball_xy": [256.0, 144.0] if hb else None,
                    "orig_wh": [1280, 720],
                    "conf": 0.9 if hb else 0.0,
                    "sample_type": stype,
                    "hard_neg_xy": [[100.0, 80.0]],
                }

            rows_tr = [
                _mk("test_clip:shot_000", "DAL", 3, "pos", 1),
                _mk("test_clip:shot_000", "DAL", 4, "neg_noball", 0),
                _mk("test_clip:shot_001", "NYK", 5, "neg_hard_fp", 0),
                _mk("test_clip:cut_000", "DAL", 6, "neg_cutaway", 0),
            ]
            rows_va = [
                _mk("test_clip:shot_002", "BOS", 13, "pos", 1),
                _mk("test_clip:shot_002", "BOS", 14, "neg_noball", 0),
                _mk("test_clip:shot_002", "BOS", 15, "neg_hard_fp", 0),
            ]
            ecd.write_jsonl(ds_dir / "train.jsonl", rows_tr)
            ecd.write_jsonl(ds_dir / "val.jsonl", rows_va)
            (ds_dir / "meta.json").write_text(json.dumps({"split_mode": "arena"}), encoding="utf-8")

            out_onnx = tmp_root / "work" / "ball_temporal_wasb3f_v2.onnx"
            cli = [
                "--data-dir", str(ds_dir),
                "--work-dir", str(tmp_root / "work"),
                "--output-onnx", str(out_onnx),
                "--init-ckpt", "none",
                "--base-channels", "8",
                "--epochs", "1",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--num-workers", "0",
                "--max-steps-per-epoch", "1",
                "--cpu",
            ]
            payload = tbw.train_ball_wasb(tbw.parse_args(cli))
            self.assertTrue(out_onnx.is_file())
            self.assertIn("noball_fpr", payload["best_metrics"])
            outs = payload["onnx_verify"]["outputs"]
            self.assertEqual(len(outs), 1)
            self.assertEqual(outs[0][0], "heatmap")
            self.assertEqual(outs[0][2], "tensor(float)")
            self.assertEqual(outs[0][1][1:], [1, 288, 512])
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_07_notebooks_valid_no_vram_assert_and_contracts(self) -> None:
        """Verify all 3 .ipynb notebooks, L4/T4/5060 3-tier auto-configs, and exact CLI flag parity."""
        import preflight_colab_check as pcc

        # 3-tier GPU auto-config verification (L4 22.5GB, T4 16GB, RTX 5060 8GB)
        cuda_dev = tck.torch.device("cuda")
        self.assertEqual(tck.detect_gpu_and_batch_config(cuda_dev, vram_gb_override=22.5)[:2], (12, 1))
        self.assertEqual(tck.detect_gpu_and_batch_config(cuda_dev, vram_gb_override=16.0)[:2], (8, 1))
        self.assertEqual(tck.detect_gpu_and_batch_config(cuda_dev, vram_gb_override=8.0)[:2], (4, 2))
        # Auto mode (-1) clamps Linux workers to <=2 for container RAM safety; explicit --num-workers 4 is respected on Linux!
        self.assertEqual(tck.detect_num_workers(cuda_dev, 22.5, -1, is_windows=False), 2)
        self.assertEqual(tck.detect_num_workers(cuda_dev, 22.5, 4, is_windows=False), 4)
        self.assertEqual(tck.detect_num_workers(cuda_dev, 16.0, -1, is_windows=False), 2)
        self.assertEqual(tck.detect_num_workers(cuda_dev, 8.0, -1, is_windows=True), 0)
        self.assertEqual(tck.detect_num_workers(cuda_dev, 8.0, 4, is_windows=True), 0)

        self.assertEqual(tbw.detect_gpu_and_batch_config(cuda_dev, vram_gb_override=22.5)[:2], (24, 1))
        self.assertEqual(tbw.detect_gpu_and_batch_config(cuda_dev, vram_gb_override=16.0)[:2], (16, 1))
        self.assertEqual(tbw.detect_gpu_and_batch_config(cuda_dev, vram_gb_override=8.0)[:2], (8, 2))
        self.assertEqual(tbw.detect_num_workers(cuda_dev, 22.5, -1, is_windows=False), 2)
        self.assertEqual(tbw.detect_num_workers(cuda_dev, 22.5, 4, is_windows=False), 4)
        self.assertEqual(tbw.detect_num_workers(cuda_dev, 16.0, -1, is_windows=False), 2)
        self.assertEqual(tbw.detect_num_workers(cuda_dev, 8.0, -1, is_windows=True), 0)
        self.assertEqual(tbw.detect_num_workers(cuda_dev, 8.0, 4, is_windows=True), 0)

        # Full notebook JSON, AST, Drive/SSD layout, and exact CLI flag parity verification
        nb_summary = pcc.verify_notebooks_and_cli_parity()
        self.assertIn("train_court_kp_t4.ipynb", nb_summary)
        self.assertIn("train_ball_wasb_t4.ipynb", nb_summary)
        self.assertIn("train_jersey_reader_t4.ipynb", nb_summary)
        self.assertIn("--line-recolor-prob", nb_summary["train_court_kp_t4.ipynb"])
        self.assertIn("--teacher-distill", nb_summary["train_court_kp_t4.ipynb"])
        self.assertIn("--copy-outputs-to", nb_summary["train_court_kp_t4.ipynb"])
        self.assertIn("--copy-outputs-to", nb_summary["train_ball_wasb_t4.ipynb"])

    def test_08_p0_2_wasdal_seg_window_exclusion_export_preflight_manifest(self) -> None:
        """P0-2: 2025-01-27-was-vs-dal frames [134500..138800] masked in export, preflight, and verify_manifest."""
        import preflight_colab_check as pcc
        tools_dir = str(PROJECT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import nba_2025_benchmark as bench

        self.assertEqual(ecd.WASDAL_SEG_PARENT_CLIP, "2025-01-27-was-vs-dal")
        self.assertEqual(ecd.WASDAL_SEG_EXCLUDED_WINDOW, (134500, 138800))
        self.assertEqual(pcc.WASDAL_SEG_EXCLUDED_WINDOW, (134500, 138800))
        self.assertEqual(bench.WASDAL_SEG_EXCLUDED_WINDOW, (134500, 138800))

        self.assertTrue(ecd.is_excluded_frame("2025-01-27-was-vs-dal", 134500))
        self.assertTrue(ecd.is_excluded_frame("2025-01-27-was-vs-dal", 136000))
        self.assertTrue(ecd.is_excluded_frame("2025-01-27-was-vs-dal", 138800))
        self.assertFalse(ecd.is_excluded_frame("2025-01-27-was-vs-dal", 134499))
        self.assertFalse(ecd.is_excluded_frame("2025-01-27-was-vs-dal", 138801))

        # Mock parent bundle with frames inside AND outside [134500..138800]
        class _DummyReader:
            w, h, fps, frame_count = 1280, 720, 59.94, 150000
            mode = "raw_rgb"
            _vidx = None

            def is_keyframe(self, fi: int) -> bool:
                return 0 <= fi < self.frame_count

            def frame_offset_id(self, fi: int) -> int:
                return int(fi)

            def resolve_triplet(self, fi: int, step: int, lo: int, hi: int, max_search: int = 5):
                if fi - step < lo or fi + step > hi:
                    return None
                return (fi - step, fi, fi + step)

        spec = ecd.load_court_spec("courts/nba.json")
        verts = ecd.build_court_vertices_33(spec)
        H_ok = np.array([[28.0, -2.0, 180.0], [0.0, 24.0, 160.0], [0.0, -0.005, 1.0]], dtype=np.float64)
        trusted_h = {fi: (H_ok, 1.5) for fi in list(range(1000, 1400)) + list(range(134490, 138810))}
        bundle = {
            "clip": "2025-01-27-was-vs-dal",
            "arena_id": "DAL",
            "court_style": "regular",
            "source_kind": "raw_rgb_bundle",
            "reader": _DummyReader(),
            "spec": spec,
            "verts": verts,
            "trusted_h": trusted_h,
            "trusted_mask": np.ones(150000, dtype=np.bool_),
            "shots": [(1000, 1399), (134490, 138809)],
            "cutaway_runs": [(100, 300), (135000, 135300)],
            "player_boxes": {},
            "ball_pos_obs": [
                {"fi": fi, "ix": 640.0, "iy": 360.0, "cx": 14.0, "cy": 7.6, "conf": 0.9}
                for fi in list(range(1010, 1350, 6)) + list(range(134498, 138805, 6))
            ],
            "ball_raw_fp_by_frame": {136000: [(400.0, 200.0)], 1150: [(400.0, 200.0)]},
            "known_ball_frames": {fi for fi in range(1010, 1350, 6)},
        }
        args = ecd.parse_args(["--task", "both", "--dry-run"])
        court_recs, _ = ecd.plan_court_dataset([bundle], args)
        ball_recs, _ = ecd.plan_ball_dataset([bundle], args)
        self.assertGreater(len(court_recs), 0)
        self.assertGreater(len(ball_recs), 0)
        self.assertTrue(all(not (134500 <= r["frame_idx"] <= 138800) for r in court_recs))
        self.assertTrue(all(not (134500 <= f <= 138800) for r in ball_recs for f in r["all_frame_indices"]))
        # P1-15: Static FP frame 1150 (outside excluded window and unshared with known_ball_frames) MUST be actively mined as neg_hard_fp!
        hfp_frames = {r["frame_idx"] for r in ball_recs if r["sample_type"] == "neg_hard_fp"}
        self.assertIn(1150, hfp_frames, "P1-15: ball_raw_fp_by_frame hard-negative mining did not mine unshared static FP frame 1150!")

        # Verify preflight _audit_zip_and_zero_leak & bench.verify_manifest catch leaks in [134500..138800]
        import zipfile
        tmp = Path(tempfile.mkdtemp(prefix="bv_p02_test_"))
        try:
            leak_zip = tmp / "leak.zip"
            with zipfile.ZipFile(leak_zip, "w") as zf:
                bad_row = {"clip": "2025-01-27-was-vs-dal", "arena_id": "DAL", "frame_idx": 135000, "image": "images/x/f135000.jpg"}
                ok_row = {"clip": "nba_20241212_q02_wide01", "arena_id": "BOS", "frame_idx": 50, "image": "images/y/f000050.jpg"}
                zf.writestr("court_kp_ds/train.jsonl", json.dumps(bad_row) + "\n")
                zf.writestr("court_kp_ds/val.jsonl", json.dumps(ok_row) + "\n")
            with self.assertRaises(AssertionError):
                pcc._audit_zip_and_zero_leak(leak_zip)

            ds_dir = tmp / "ds"
            ds_dir.mkdir()
            (ds_dir / "train.jsonl").write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
            (ds_dir / "val.jsonl").write_text(json.dumps(ok_row) + "\n", encoding="utf-8")
            man_path = tmp / "manifest.json"
            man_path.write_text(json.dumps({
                "splits": {"train_arenas": ["DAL"], "val_arenas": ["BOS"], "test_arenas": ["DET"]},
                "regression_only": [{"clip_id": "wasdal_seg"}],
                "clips": [],
            }), encoding="utf-8")
            rep_bad = bench.verify_manifest(man_path, check_video_probe=False, dataset_dirs=[ds_dir])
            self.assertFalse(rep_bad["ok"])
            self.assertTrue(any("135000" in e for e in rep_bad["errors"]))

            clean_row = {"clip": "2025-01-27-was-vs-dal", "arena_id": "DAL", "frame_idx": 1200, "image": "images/x/f001200.jpg"}
            (ds_dir / "train.jsonl").write_text(json.dumps(clean_row) + "\n", encoding="utf-8")
            rep_ok = bench.verify_manifest(man_path, check_video_probe=False, dataset_dirs=[ds_dir])
            self.assertFalse(any("134500" in e or "wasdal_seg excluded window" in e for e in rep_ok["errors"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_09_p0_3_forbidden_test_arenas_and_unconditional_disjointness(self) -> None:
        """P0-3: FORBIDDEN_TEST_ARENAS enforced in exporter & trainers + unconditional arena disjointness + non-empty filter."""
        for mod in (ecd, tck, tbw):
            self.assertTrue({"DET", "PHX", "MEM", "SAC"}.issubset(set(mod.FORBIDDEN_TEST_ARENAS)))

        # Exporter must exclude forbidden test arenas even when directly injected into planners
        args = ecd.parse_args(["--clips", "2025-01-27-was-vs-dal_18m", "--task", "both", "--dry-run"])
        dal_bundle = ecd.load_clip_bundle("2025-01-27-was-vs-dal_18m", args)
        self.assertIsNotNone(dal_bundle)
        try:
            fake_sac = dict(dal_bundle)
            fake_sac["clip"] = "2024-12-03-hou-vs-sac-cup"
            fake_sac["arena_id"] = "SAC"
            c_recs, _ = ecd.plan_court_dataset([fake_sac, dal_bundle], args)
            b_recs, _ = ecd.plan_ball_dataset([fake_sac, dal_bundle], args)
            self.assertTrue(all(r["arena_id"] != "SAC" for r in c_recs))
            self.assertTrue(all(r["arena_id"] != "SAC" for r in b_recs))
        finally:
            dal_bundle["reader"].close()

        # Local trainers must reject forbidden test arena AND reject arena overlap even when split_mode == "shot"
        tmp = Path(tempfile.mkdtemp(prefix="bv_p03_test_"))
        try:
            ds_c = tmp / "court_bad"
            ds_c.mkdir()
            row_tr = {"clip": "c1", "arena_id": "SAC", "shot_id": "c1:s0", "frame_idx": 1, "image": "a.jpg", "is_broadcast": 0, "kps_896": [[0, 0]] * 33, "vis": [0] * 33}
            row_va = {"clip": "c2", "arena_id": "BOS", "shot_id": "c2:s0", "frame_idx": 2, "image": "b.jpg", "is_broadcast": 0, "kps_896": [[0, 0]] * 33, "vis": [0] * 33}
            ecd.write_jsonl(ds_c / "train.jsonl", [row_tr])
            ecd.write_jsonl(ds_c / "val.jsonl", [row_va])
            (ds_c / "meta.json").write_text(json.dumps({"split_mode": "shot"}), encoding="utf-8")
            with self.assertRaises(AssertionError):
                tck.train_court_kp(tck.parse_args(["--data-dir", str(ds_c), "--work-dir", str(tmp / "w1"), "--round0-init", "none", "--no-pretrained", "--cpu", "--epochs", "1"]))

            # Overlapping arenas (DAL in both train & val while BOS also present -> >=2 total arenas, even with split_mode="shot")
            row_tr2 = dict(row_tr, arena_id="DAL")
            row_tr3 = dict(row_tr, clip="c3", arena_id="BOS", shot_id="c3:s0", image="c.jpg")
            row_va2 = dict(row_va, arena_id="DAL")
            ecd.write_jsonl(ds_c / "train.jsonl", [row_tr2, row_tr3])
            ecd.write_jsonl(ds_c / "val.jsonl", [row_va2])
            with self.assertRaises(AssertionError):
                tck.train_court_kp(tck.parse_args(["--data-dir", str(ds_c), "--work-dir", str(tmp / "w2"), "--round0-init", "none", "--no-pretrained", "--cpu", "--epochs", "1"]))

            # Empty val_rows after --val-arenas filtering must assert
            with self.assertRaises(AssertionError):
                tck.train_court_kp(tck.parse_args(["--data-dir", str(ds_c), "--work-dir", str(tmp / "w3"), "--val-arenas", "NONEXISTENT", "--round0-init", "none", "--no-pretrained", "--cpu", "--epochs", "1"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_10_p1_ball_heatmap_norm_uniform_jitter_and_bvtrk_oncourt_filter(self) -> None:
        """P1-11 heatmap peak==1.0, P1-12 uniform jitter without bxy spotlight, P1-3 BVTRK001 fl&2 filter, P1-15 static FP mining."""
        # P1-11: 100 continuous sub-pixel coordinates MUST all have peak == 1.0 (>= 0.99 for positive focal loss!)
        rng = random.Random(2025)
        loss_fn = tbw.WeightedFocalHeatmapLoss()
        for _ in range(100):
            cx = rng.uniform(10.0, 500.0)
            cy = rng.uniform(10.0, 275.0)
            hm = tbw.render_gaussian_heatmap(288, 512, cx, cy, sigma=2.8)
            self.assertAlmostEqual(float(hm.max()), 1.0, places=6)
            self.assertGreaterEqual(int((hm >= 0.99).sum()), 1)
        # Confirm positive focal loss gradient is active on half-integer sub-pixel coordinate (100.5, 100.5)
        hm_half = tbw.render_gaussian_heatmap(64, 64, 32.5, 32.5, sigma=2.8)
        self.assertGreaterEqual(float(hm_half.max()), 0.9999)
        t_hm = tbw.torch.from_numpy(hm_half[None, None, :, :])
        logits = tbw.torch.full_like(t_hm, -4.5, requires_grad=True)
        loss = loss_fn(logits, t_hm, tbw.torch.ones_like(t_hm))
        loss.backward()
        self.assertLess(float(logits.grad[0, 0, 32, 32]), 0.0)

        # P1-12: apply_consistent_floor_color_jitter MUST NOT depend on bxy (bit-for-bit identical with/without bxy!)
        np_rng = np.random.default_rng(7)
        imgs = [np_rng.integers(50, 220, size=(288, 512, 3), dtype=np.uint8) for _ in range(3)]
        out_with_bxy = tbw.apply_consistent_floor_color_jitter(imgs, bxy=[250.0, 140.0], strong_floor_shift=True, rng=random.Random(99))
        out_no_bxy = tbw.apply_consistent_floor_color_jitter(imgs, bxy=None, strong_floor_shift=True, rng=random.Random(99))
        for a, b in zip(out_with_bxy, out_no_bxy):
            self.assertTrue(np.array_equal(a, b), "GT bxy coordinate leaked into floor color jitter output!")

        # P1-3: load_tracks_bvbin_full MUST filter fl & 2 (onCourt)
        import struct
        tmp = Path(tempfile.mkdtemp(prefix="bv_p1_3_"))
        try:
            tp = tmp / "tracks.bvbin"
            file_hdr = struct.pack("<8sIIIIfB3x8s8sI", b"BVTRK001", 10, 1, 1280, 720, 60.0, 0, b"DAL\x00\x00\x00\x00\x00", b"WAS\x00\x00\x00\x00\x00", 0)
            frame_hdr = struct.pack("<IfHHBBHffI", 5, 0.083, 2, 0, 0, 0, 0, 0.0, 0.0, 0)
            trk_on = struct.pack("<i9fBB2x", 101, 100.0, 100.0, 40.0, 90.0, 120.0, 190.0, 10.0, 7.0, 0.9, 1, 3)   # fl=3 (visible|onCourt)
            trk_off = struct.pack("<i9fBB2x", 202, 50.0, 50.0, 40.0, 90.0, 70.0, 140.0, -2.0, -1.0, 0.8, 2, 1)    # fl=1 (visible only, bench!)
            tp.write_bytes(file_hdr + frame_hdr + trk_on + trk_off)
            loaded = ecd.load_tracks_bvbin_full(tp)
            self.assertIn(5, loaded)
            self.assertEqual([row[0] for row in loaded[5]], [101])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_11_p1_13_14_near_plane_clip_and_jpeg_q85_letterbox(self) -> None:
        """P1-13 near-plane exit clip sign fix & P1-14 analytical letterbox preservation under Q=85 JPEG ringing."""
        # P1-13: Polygon exiting near plane (w = +2.0 -> -1.5) must interpolate cleanly at w == w_min without sign blowup
        poly_hom = np.array([
            [100.0, 200.0, 2.0],
            [300.0, 200.0, 2.0],
            [350.0, 500.0, -1.5],
            [50.0, 500.0, -1.5],
        ], dtype=np.float64)
        clipped = nfr._clip_polygon_homogeneous(poly_hom, w_min=1e-4)
        self.assertEqual(len(clipped), 4)
        self.assertTrue(np.all(np.isfinite(clipped)))
        self.assertTrue(np.all(clipped[:, 2] >= 1e-4 - 1e-12))
        pts_2d = clipped[:, :2] / clipped[:, 2:3]
        self.assertTrue(np.all(np.abs(pts_2d) < 1e7), f"Clipped exit vertex blew up: {pts_2d}")
        # Verify exact exit interpolation: prev=(300,200,2.0), cur=(350,500,-1.5) -> t=(2-1e-4)/3.5
        # Output order from _clip_polygon_homogeneous: [entry(v3->v0), v0, v1, exit(v1->v2)]
        t_exp = (2.0 - 1e-4) / (2.0 - (-1.5))
        exit_exp = poly_hom[1] + t_exp * (poly_hom[2] - poly_hom[1])
        self.assertTrue(np.allclose(clipped[3], exit_exp, atol=1e-6))

        # P1-14: Real Q=85 JPEG letterboxed frame (1280x720 -> 896x512, top=4) MUST keep bars exact 114 after repaint & color jitter!
        repainter = nfr.NBAFloorRepainter()
        raw_1280 = np.full((720, 1280, 3), (210, 175, 130), dtype=np.uint8)
        raw_1280[:40, :, :] = (250, 20, 20)   # High-contrast top edge guarantees JPEG Q=85 DCT ringing into 4px gray bar!
        raw_1280[-40:, :, :] = (20, 250, 20)
        canvas, r_lb, nw_lb, nh_lb, left_lb, top_lb = ecd.letterbox_rgb(raw_1280, 896, 512)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        self.assertTrue(ok)
        jpg_rgb = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        self.assertGreater(int(np.max(np.abs(jpg_rgb[:top_lb].astype(int) - 114))), 2, "Expected Q=85 DCT ringing in bar")

        # Homography that covers whole canvas including top/bottom edges
        H_896 = np.array([[28.0, 0.0, 40.0], [0.0, 30.0, 10.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        out_rep, info = repainter.repaint(
            jpg_rgb, H=H_896, palette=nfr.NBA_2025_PALETTES[0], rng=random.Random(11),
            preserve_letterbox=True, orig_wh=(1280, 720),
        )
        self.assertTrue(info["applied"])
        self.assertTrue(np.all(out_rep[:top_lb] == 114), "Top letterbox bar was not exact 114 after repaint!")
        self.assertTrue(np.all(out_rep[top_lb + nh_lb:] == 114), "Bottom letterbox bar was not exact 114 after repaint!")

        # And refill_letterbox_bars restores exact 114 after color jitter
        jit = tck.randomize_arena_court_colors(out_rep, strong=True, rng=random.Random(3))
        jit_clean = nfr.refill_letterbox_bars(jit, orig_wh=(1280, 720), pad_val=114)
        self.assertTrue(np.all(jit_clean[:top_lb] == 114))
        self.assertTrue(np.all(jit_clean[top_lb + nh_lb:] == 114))

    def test_12_p0_4_p1_16_17_benchmark_v2_idx_possessions_and_incomplete_status(self) -> None:
        """P1-17 <QII frames.idx, P0-4 non-tautological possession gates, P1-16 INCOMPLETE exit & dual 1280/896 PCK."""
        import struct
        tools_dir = str(PROJECT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import nba_2025_benchmark as bench

        # 1. P1-17: FrameCache v2 <QII frames.idx reader
        tmp = Path(tempfile.mkdtemp(prefix="bv_v2_idx_"))
        try:
            colors_bgr = [(20, 30, 220), (20, 220, 30), (220, 30, 20)]
            mjpg_chunks = []
            idx_records = []
            offset = 0
            for col in colors_bgr:
                im = np.full((64, 96, 3), col, dtype=np.uint8)
                ok, enc = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                self.assertTrue(ok)
                b = enc.tobytes()
                mjpg_chunks.append(b)
                idx_records.append(struct.pack("<QII", offset, len(b), 1))
                offset += len(b)
            (tmp / "meta.json").write_text(json.dumps({"version": 2, "mode": "jpeg_pack", "w": 96, "h": 64, "frames": 3}), encoding="utf-8")
            (tmp / "frames.mjpg").write_bytes(b"".join(mjpg_chunks))
            (tmp / "frames.idx").write_bytes(b"".join(idx_records))

            reader = bench.ClipFrameReader(tmp)
            try:
                self.assertEqual(reader.mode, "jpeg_pack")
                for i, col in enumerate(colors_bgr):
                    dec = reader.read_bgr(i)
                    self.assertIsNotNone(dec, f"Failed to decode v2 frame {i}")
                    self.assertEqual(dec.shape, (64, 96, 3))
                    mean_bgr = dec.mean(axis=(0, 1))
                    self.assertEqual(int(np.argmax(mean_bgr)), int(np.argmax(col)))
            finally:
                reader.close()

            # 2. P1-16: eval_suite returns INCOMPLETE + exit code 1 when pending > 0 or evaluated == 0
            man_p = tmp / "manifest.json"
            man_p.write_text(json.dumps({
                "splits": {"train_arenas": [], "val_arenas": [], "test_arenas": ["DET"]},
                "regression_only": [{"clip_id": "wasdal_seg"}],
                "clips": [{"clip_id": "missing_det", "arena_id": "DET", "split": "test", "floor_type": "regular_wood"}],
            }), encoding="utf-8")
            suite_rep = bench.eval_suite(man_p, split="test", cache_root=tmp / "no_cache")
            self.assertEqual(suite_rep["status"], "INCOMPLETE")
            self.assertEqual(bench.main(["eval-suite", "--manifest", str(man_p), "--split", "test", "--cache-root", str(tmp / "no_cache")]), 1)

            # 2b. P1-16 & P2-16: eval_clip filters gt_verified=False, checks gt_live_trusted_rate,
            #     reports both pck_8px & pck_8px_896 + ball_obs_coverage, aligns q3 rule to 2400s,
            #     and returns INCOMPLETE when required GT gates are SKIPped!
            cdir = tmp / "clip_syn"
            cdir.mkdir()
            n_f = 10
            spec = bench.load_court_spec("courts/nba.json")
            verts = bench.nba_court_vertices(spec)
            # Valid court->image H mapping [0..28.65]x[0..15.24] into 1280x720
            H_ok = np.array([[36.0, 0.0, 120.0], [0.0, 34.0, 100.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            (cdir / "meta.json").write_text(json.dumps({"version": 3, "w": 1280, "h": 720, "fps": 30.0, "frames": n_f}), encoding="utf-8")
            # durationSec=2000s (< 2400s FULLGAME_MIN_DURATION_S) with q3StartFrame=-1 MUST PASS halftime_q3_rule!
            (cdir / "match.json").write_text(json.dumps({
                "clipId": "clip_syn", "w": 1280, "h": 720, "fps": 30.0, "totalFrames": n_f,
                "durationSec": 2000.0, "q3StartFrame": -1, "shots": [[0, n_f - 1]],
                "teamA": "DAL", "teamB": "BOS", "courtSpec": "courts/nba.json",
            }), encoding="utf-8")
            # Write calib.bvbin with trusted H on frames 0..4 ONLY (frames 5..9 untrusted -> gt_live_trusted_rate = 0.50!)
            cal_hdr = struct.pack("<8sIIII", b"BVCAL001", n_f, 5, 1280, 720)
            cal_recs = b"".join(struct.pack("<I9dfBBBx", fi, *H_ok.reshape(-1).tolist(), 1.2, 1, 1, 0) for fi in range(5))
            (cdir / "calib.bvbin").write_bytes(cal_hdr + cal_recs)
            # Write minimal tracks.bvbin & entities.bvbin (observed ball on frames 0..2, est on 3..4)
            thdr = struct.pack("<8sIIIIfB3x8s8sI", b"BVTRK001", n_f, 0, 1280, 720, 30.0, 0, b"DAL\x00\x00\x00\x00\x00", b"BOS\x00\x00\x00\x00\x00", 0)
            (cdir / "tracks.bvbin").write_bytes(thdr)
            ehdr = struct.pack("<8sIIII", b"BVENT001", n_f, 0, 5, 0)
            brecs = b"".join(struct.pack("<IfffffB3x", fi, 14.0, 7.6, 624.0, 358.4, 0.9, 0 if fi < 3 else 1) for fi in range(5))
            (cdir / "entities.bvbin").write_bytes(ehdr + brecs)

            # Without GT dir, required GT gates are SKIP -> clip status MUST NOT be PASS
            rep_nogt = bench.eval_clip(cdir)
            self.assertEqual(rep_nogt["gates"]["halftime_q3_rule"]["status"], "PASS")
            self.assertAlmostEqual(rep_nogt["ball"]["ball_obs_coverage"], 0.6, places=4)
            self.assertEqual(rep_nogt["gates"]["gt_live_trusted_rate"]["status"], "SKIP")
            self.assertNotEqual(rep_nogt["summary"]["status"], "PASS")

            # With GT dir: 1 verified trusted frame (err=9px native -> 6.3px at 896!), 1 verified untrusted frame, 1 gt_verified=False frame!
            gt_dir = tmp / "gt"
            gt_dir.mkdir()
            p0 = bench.project_court_to_image(verts[0:1], H_ok)[0]
            gt_doc = {
                "clip_id": "clip_syn",
                "team_polarity_ok": True,
                "frames": [
                    {"frame": 0, "is_broadcast": True, "gt_verified": True, "keypoints": [{"kp_idx": 0, "x_px": float(p0[0] + 9.0), "y_px": float(p0[1])}]},
                    {"frame": 6, "is_broadcast": True, "gt_verified": True, "keypoints": [{"kp_idx": 0, "x_px": float(p0[0]), "y_px": float(p0[1])}]},
                    {"frame": 1, "is_broadcast": True, "gt_verified": False, "keypoints": [{"kp_idx": 0, "x_px": float(p0[0] + 500.0), "y_px": float(p0[1])}]},
                ],
            }
            (gt_dir / "clip_syn.json").write_text(json.dumps(gt_doc), encoding="utf-8")
            rep_gt = bench.eval_clip(cdir, gt_dir=gt_dir)
            # Unverified frame 1 (500px error) ignored; 1/2 verified live frames trusted -> 0.50 (FAILs >=85% gate!)
            self.assertEqual(rep_gt["calibration"]["gt_frames"], 2)
            self.assertAlmostEqual(rep_gt["calibration"]["gt_live_trusted_rate"], 0.5, places=4)
            self.assertEqual(rep_gt["gates"]["gt_live_trusted_rate"]["status"], "FAIL")
            # 9px native error fails 8px native PCK (0.0) while 9*0.7=6.3px passes 8px 896-normalized PCK (1.0)!
            self.assertAlmostEqual(rep_gt["calibration"]["pck_8px"], 0.0, places=4)
            self.assertAlmostEqual(rep_gt["calibration"]["pck_8px_896"], 1.0, places=4)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        # 3. P0-4: Non-tautological two-pass possession gates (poss_mixed, poss_unk, poss_halfcourt_mismatch)
        court_l = 28.65
        fps = 30.0
        # Helper: build track rows with player at (cx, 7.6) for team
        def _trk(tid: int, tm: int, cx: float):
            return (tid, 100.0, 100.0, 30.0, 80.0, 115.0, 180.0, cx, 7.6, 0.9, tm, 3)

        # Shot 0 [0..119] (4s): Team A at x=22.0m (>0.65*L) -> establishes H1 direction lock teamA_attacks_pos_x = True
        # Shot 1 [200..319] (4s): Team B at x=5.0m (<0.35*L) -> agrees with H1 lock
        # Shot 2 [400..519] (4s): Team A visits BOTH x=4.0m (<0.35*L) AND x=23.0m (>0.65*L) -> poss_mixed += 1!
        # Shot 3 [600..719] (4s): Ball at x=21.0m with NO player within 2.2m -> poss_unk += 1! (even though H1 has votes!)
        # Shot 4 [800..919] (4s): Team A exclusively at x=5.0m (wrong half vs H1 lock!) -> poss_halfcourt_mismatch += 1!
        shots = [(0, 119), (200, 319), (400, 519), (600, 719), (800, 919)]
        tracks_frames = {}
        balls = {}
        for fi in range(0, 120):
            tracks_frames[fi] = [_trk(1, bench.TEAM_A_ID, 22.0)]
            balls[fi] = (22.0, 7.6, 800.0, 360.0, 0.9, 0)
        for fi in range(200, 320):
            tracks_frames[fi] = [_trk(2, bench.TEAM_B_ID, 5.0)]
            balls[fi] = (5.0, 7.6, 200.0, 360.0, 0.9, 0)
        for fi in range(400, 520):
            bx = 4.0 if fi < 450 else 23.0  # 50 frames deep-L (<0.35*L) + 70 frames deep-R (>0.65*L), median 23.0 matches H1 lock
            tracks_frames[fi] = [_trk(1, bench.TEAM_A_ID, bx)]
            balls[fi] = (bx, 7.6, 500.0, 360.0, 0.9, 0)
        for fi in range(600, 720):
            tracks_frames[fi] = [_trk(1, bench.TEAM_A_ID, 5.0)]  # 16m away from ball -> 0 team votes in this segment!
            balls[fi] = (21.0, 7.6, 800.0, 360.0, 0.9, 0)
        for fi in range(800, 920):
            tracks_frames[fi] = [_trk(1, bench.TEAM_A_ID, 5.0)]
            balls[fi] = (5.0, 7.6, 200.0, 360.0, 0.9, 0)

        dyn = bench._detect_deadball_and_possessions(shots, tracks_frames, balls, fps=fps, court_l=court_l, q3_start_frame=-1)
        self.assertEqual(dyn["possessions_analyzed"], 5)
        self.assertTrue(dyn["direction_lock"]["H1"]["teamA_attacks_pos_x"])
        self.assertEqual(dyn["poss_mixed"], 1, f"Expected poss_mixed==1, got {dyn}")
        self.assertEqual(dyn["poss_unk"], 1, f"Expected poss_unk==1, got {dyn}")
        self.assertEqual(dyn["poss_halfcourt_mismatch"], 1, f"Expected poss_halfcourt_mismatch==1, got {dyn}")

        # Also test mixed-team alternating segment -> poss_mixed == 1
        shots_mix = [(0, 119)]
        tf_mix = {fi: [_trk(1, bench.TEAM_A_ID if (fi // 3) % 2 == 0 else bench.TEAM_B_ID, 22.0)] for fi in range(120)}
        b_mix = {fi: (22.0, 7.6, 800.0, 360.0, 0.9, 0) for fi in range(120)}
        dyn_mix = bench._detect_deadball_and_possessions(shots_mix, tf_mix, b_mix, fps=30.0, court_l=court_l, q3_start_frame=-1)
        self.assertEqual(dyn_mix["poss_mixed"], 1)

        # Also verify eval_unseen_kp_ablation skips is_broadcast: null consistently
        import eval_unseen_kp_ablation as euka
        self.assertIsNone(euka._resolve_is_broadcast({"is_broadcast": None, "gt_verified": True}))
        self.assertIsNone(euka._resolve_is_broadcast({"is_broadcast": True, "gt_verified": False}))
        self.assertIs(euka._resolve_is_broadcast({"is_broadcast": True, "gt_verified": True}), True)
        self.assertIs(euka._resolve_is_broadcast({"is_broadcast": False, "gt_verified": True}), False)

    def test_13_p2_15_threaded_prefetch_determinism_and_p1_18_jersey_arena_split(self) -> None:
        """P2-15 ThreadedPrefetchLoader bit-for-bit determinism & P1-18 plan_jersey_dataset arena-disjoint split."""
        # 1. P2-15: ThreadedPrefetchLoader determinism across num_threads=1 vs num_threads=4
        tmp = Path(tempfile.mkdtemp(prefix="bv_p215_p118_"))
        try:
            fdir = tmp / "frames"
            fdir.mkdir()
            np_rng = np.random.default_rng(42)
            for idx in range(18):
                im = np_rng.integers(30, 220, size=(288, 512, 3), dtype=np.uint8)
                cv2.imwrite(str(fdir / f"f{idx:06d}.jpg"), im, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            rows = [
                {
                    "clip": "syn", "arena_id": "DAL", "shot_id": f"syn:s{i}", "frame_idx": i + 2, "fps": 60.0,
                    "frames": [f"frames/f{i:06d}.jpg", f"frames/f{i + 2:06d}.jpg", f"frames/f{i + 4:06d}.jpg"],
                    "has_ball": 1 if i % 2 == 0 else 0,
                    "ball_xy": [200.0 + i * 5.0, 120.0] if i % 2 == 0 else None,
                    "sample_type": "pos" if i % 2 == 0 else "neg_noball",
                    "hard_neg_xy": [[80.0, 60.0]],
                }
                for i in range(12)
            ]
            cfg = dict(tbw.DEFAULT_CFG, seed=1337)
            ds1 = tbw.BallTemporalDataset(rows, tmp, cfg, is_train=True)
            ds2 = tbw.BallTemporalDataset(rows, tmp, cfg, is_train=True)
            l1 = tbw.ThreadedPrefetchLoader(ds1, batch_size=3, shuffle=True, num_threads=1, prefetch_batches=2, seed=1337)
            l4 = tbw.ThreadedPrefetchLoader(ds2, batch_size=3, shuffle=True, num_threads=4, prefetch_batches=3, seed=1337)
            b1 = list(l1)
            b4 = list(l4)
            self.assertEqual(len(b1), len(b4))
            for x1, x4 in zip(b1, b4):
                self.assertTrue(tbw.torch.equal(x1["frames"], x4["frames"]), "ThreadedPrefetchLoader non-deterministic across threads!")
                self.assertTrue(tbw.torch.equal(x1["heatmap"], x4["heatmap"]))
            # Early break must exit cleanly via finally: ex.shutdown(wait=False, cancel_futures=True)
            for _ in l4:
                break
            time.sleep(0.15)  # Let any already-started background read finish before removing temp dir

            # 2. P1-18: plan_jersey_dataset routes cached-clip rows through _apply_dataset_splits when --split-mode arena / --val-arenas
            import pickle, struct
            orig_cache_root, orig_work_root = ecd.CACHE_ROOT, ecd.CLIP_WORK_ROOT
            try:
                ecd.CACHE_ROOT = tmp / "cache"
                ecd.CLIP_WORK_ROOT = tmp / "work"
                bundles = []
                for clip_name, arena_id in (("clip_dal", "DAL"), ("clip_mil", "MIL")):
                    cdir = ecd.CACHE_ROOT / clip_name
                    wdir = ecd.CLIP_WORK_ROOT / clip_name
                    (wdir / "crop_shards").mkdir(parents=True, exist_ok=True)
                    cdir.mkdir(parents=True, exist_ok=True)
                    # Minimal valid BVTRK001 & BVENT001 + pass_a_ckpt
                    fhdr = struct.pack("<8sIIIIfB3x8s8sI", b"BVTRK001", 300, 0, 1280, 720, 60.0, 0, b"A\x00\x00\x00\x00\x00\x00\x00", b"B\x00\x00\x00\x00\x00\x00\x00", 0)
                    (cdir / "tracks.bvbin").write_bytes(fhdr)
                    ehdr = struct.pack("<8sIIII", b"BVENT001", 300, 0, 0, 0)
                    (cdir / "entities.bvbin").write_bytes(ehdr)
                    with open(wdir / "pass_a_ckpt.pkl", "wb") as f:
                        pickle.dump({"det_by_frame": {}}, f)

                    class _JR:
                        w, h, fps, frame_count = 1280, 720, 30.0, 300
                        def is_keyframe(self, fi: int) -> bool:
                            return True
                    bundles.append({
                        "clip": clip_name,
                        "arena_id": arena_id,
                        "reader": _JR(),
                        "shots": [(0, 140), (150, 290)],
                    })

                j_args = ecd.parse_args([
                    "--task", "jersey", "--split-mode", "arena", "--val-arenas", "MIL",
                    "--ebard-zip", str(tmp / "no_ebard.zip"), "--dry-run",
                ])
                j_recs, j_sum = ecd.plan_jersey_dataset(bundles, j_args)
                self.assertGreater(len(j_recs), 0)
                self.assertEqual(j_sum["split_mode"], "arena")
                tr_a = {r["arena_id"] for r in j_recs if r["split"] == "train"}
                va_a = {r["arena_id"] for r in j_recs if r["split"] == "val"}
                self.assertEqual(tr_a, {"DAL"})
                self.assertEqual(va_a, {"MIL"})
            finally:
                ecd.CACHE_ROOT, ecd.CLIP_WORK_ROOT = orig_cache_root, orig_work_root
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_14_wasb_v3_cool_wb_gamma_jitter_and_30fps_oversampling(self) -> None:
        """WASB v3: uniform cool-WB/gamma jitter (zero bxy halo) & deterministic --oversample-30fps weighting."""
        # 1. CLI default --oversample-30fps == 2.0 and --out-onnx alias parity
        args_def = tbw.parse_args([])
        self.assertAlmostEqual(args_def.oversample_30fps, 2.0, places=6)
        args_alias = tbw.parse_args(["--out-onnx", "foo.onnx", "--oversample-30fps", "2.5"])
        self.assertEqual(args_alias.output_onnx.name, "foo.onnx")
        self.assertAlmostEqual(args_alias.oversample_30fps, 2.5, places=6)

        # 2. Cool/desaturated white-balance + dark-arena gamma jitter uniformity (zero bxy halo & 3-frame consistency)
        warm_frame = np.full((128, 192, 3), (205, 165, 115), dtype=np.uint8)  # maple wood
        cv2.circle(warm_frame, (96, 64), 8, (215, 110, 45), -1)                # orange basketball
        imgs = [warm_frame.copy(), warm_frame.copy(), warm_frame.copy()]

        for cool_p in (0.0, 1.0):
            for strong_fl in (False, True):
                out_bxy = tbw.apply_consistent_floor_color_jitter(
                    imgs, bxy=[96.0, 64.0], strong_floor_shift=strong_fl, rng=random.Random(123), cool_wb_prob=cool_p
                )
                out_none = tbw.apply_consistent_floor_color_jitter(
                    imgs, bxy=None, strong_floor_shift=strong_fl, rng=random.Random(123), cool_wb_prob=cool_p
                )
                self.assertEqual(len(out_bxy), 3)
                # Bit-for-bit zero bxy leakage
                for a, b in zip(out_bxy, out_none):
                    self.assertTrue(np.array_equal(a, b), f"bxy leaked for cool_p={cool_p}, strong={strong_fl}")
                # Bit-for-bit temporal consistency across identical 3 frames
                self.assertTrue(np.array_equal(out_bxy[0], out_bxy[1]))
                self.assertTrue(np.array_equal(out_bxy[1], out_bxy[2]))

        # Verify cool white-balance damps R-B orange chroma and shifts toward cooler grey/blue cast
        in_rb = float(warm_frame[:, :, 0].mean() - warm_frame[:, :, 2].mean())
        cool_rbs = []
        means = []
        for s in range(40):
            out_cool = tbw.apply_consistent_floor_color_jitter(
                imgs, bxy=None, strong_floor_shift=False, rng=random.Random(1000 + s), cool_wb_prob=1.0
            )[0]
            cool_rbs.append(float(out_cool[:, :, 0].mean() - out_cool[:, :, 2].mean()))
            means.append(float(out_cool.mean()))
        self.assertLess(
            float(np.mean(cool_rbs)),
            in_rb * 0.55,
            f"Cool WB did not damp orange R-B strongly enough: in={in_rb:.1f}, out_mean={np.mean(cool_rbs):.1f}",
        )
        # Verify dark-arena gamma jitter (0.65..1.25) spans dim-arena darkening and bright-arena lift
        in_mean = float(warm_frame.mean())
        self.assertLess(min(means), in_mean * 0.72, f"Dark-arena gamma jitter too weak on warm frame: min={min(means):.1f} vs in={in_mean:.1f}")
        self.assertGreater(max(means), in_mean * 1.02, f"Bright-arena gamma jitter missing: max={max(means):.1f} vs in={in_mean:.1f}")
        mid_frame = np.full((64, 64, 3), (128, 128, 128), dtype=np.uint8)
        mid_means = [
            float(tbw.apply_consistent_floor_color_jitter(
                [mid_frame], bxy=None, strong_floor_shift=False, rng=random.Random(2000 + s), cool_wb_prob=0.0
            )[0].mean())
            for s in range(40)
        ]
        self.assertLess(min(mid_means), 128.0 * 0.60, f"Midtone dark-arena gamma jitter too weak: min={min(mid_means):.1f}")
        self.assertGreater(max(mid_means), 128.0 * 1.20, f"Midtone bright-arena gamma jitter missing: max={max(mid_means):.1f}")

        # 3. 30fps / step==1 row detection & 2.0x oversampling weights + deterministic sampler
        r60 = {"clip": "c60", "arena_id": "DAL", "fps": 59.94, "triplet": [10, 12, 14], "triplets_by_step": {"2": ["a", "b", "c"], "3": ["d", "b", "e"]}}
        r30_fps = {"clip": "c30", "arena_id": "NYK", "fps": 29.97, "triplet": [10, 11, 12], "triplets_by_step": {"1": ["a", "b", "c"]}}
        r30_step = {"clip": "cs1", "arena_id": "BOS", "triplet": [5, 6, 7], "triplets_by_step": {"1": ["a", "b", "c"]}}
        self.assertFalse(tbw.is_30fps_triplet_row(r60))
        self.assertTrue(tbw.is_30fps_triplet_row(r30_fps))
        self.assertTrue(tbw.is_30fps_triplet_row(r30_step))

        # Equal-size arenas (100 rows DAL 60fps vs 100 rows NYK 30fps): 30fps weight MUST be exact 2.0x
        rows_eq = [dict(r60, frame_idx=i) for i in range(100)] + [dict(r30_fps, frame_idx=i) for i in range(100)]
        w_eq = tbw.compute_arena_and_30fps_weights(rows_eq, alpha=0.80, oversample_30fps=2.0)
        self.assertIsNotNone(w_eq)
        self.assertAlmostEqual(w_eq[100] / w_eq[0], 2.0, places=6)

        # Even with alpha=0.0 (no arena balancing), oversample_30fps=2.0 still activates cleanly
        w_noa = tbw.compute_arena_and_30fps_weights(rows_eq, alpha=0.0, oversample_30fps=2.0)
        self.assertIsNotNone(w_noa)
        self.assertAlmostEqual(w_noa[100] / w_noa[0], 2.0, places=6)

        # Deterministic repeatability & empirical ~2:1 draw ratio
        s1 = tbw.build_arena_balanced_sampler(rows_eq, alpha=0.80, oversample_30fps=2.0, seed=42)
        s2 = tbw.build_arena_balanced_sampler(rows_eq, alpha=0.80, oversample_30fps=2.0, seed=42)
        self.assertIsNotNone(s1)
        idx1 = [int(i) for i in s1]
        idx2 = [int(i) for i in s2]
        self.assertEqual(idx1, idx2, "WeightedRandomSampler with fixed seed was non-deterministic!")
        draws_30 = sum(1 for _ in range(10) for i in s1 if i >= 100)
        frac_30 = draws_30 / float(10 * len(rows_eq))
        # Expected 2 / (2 + 1) = 0.6667
        self.assertTrue(0.61 <= frac_30 <= 0.72, f"Unexpected 30fps oversample draw fraction: {frac_30:.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
