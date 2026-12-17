"""Comprehensive unit tests for 2025 NBA Generalization Pass 4 / Jersey Specialist / Ball Handler Net.

Covers:
  1. Model auto-resolution (Phase 0 #3): `court_keypoints_v3 -> v2 -> v1`,
     `ball_temporal_wasb3f_v2 -> v1`, `ball_handler_v2 -> v1`, explicit overrides & `'off'`.
  2. Home/Away team polarity alignment (Phase 3.1 #1):
     - Both Light-A/Dark-B AND Dark-A/Light-B (`WAS` vs `DAL` 2025-01-27 pre-trade & 2025-03 post-trade)
     - Shared jersey numbers discounted vs exclusive roster hits + per-number frequency capping
     - Brand-color fallback (`BOS` green vs `LAL` white) when OCR/roster hits unavailable
     - Lightness-order fallback when completely ambiguous (`HOME` vs `AWAY`)
  3. Multi-modal 3-cluster NBA Cup floor subtraction, clean torso core sampling & `dark_teams` `L<138` (Phase 3.1 #2):
     - 3-color NBA Cup court (blue wood + crimson center runway + gold painted key) -> `K=3` palette
     - All 3 NBA Cup floor colors rejected by `score_torso_crop` while warm-gold jersey is preserved
     - `extract_uniform_lab` separates warped `torso_96` core from raw-bbox `body_196` shorts floor leak
     - `DARK_TEAM_L_THRESHOLD == 138.0` classifies medium-dark uniform (`L=122`) as dark
  4. Relative local & court floor-contrast ball gate (Phase 3.1 #2):
     - Genuine basketball on neutral maple wood passes cleanly
     - Empty orange/red NBA Cup or PHX/ATL/MIA floor patch (where `ball_warmth_rgb == 1.0`) is blocked (`== 0.0`)
     - Genuine darker leather basketball on bright orange floor still passes
  5. Single-source null-hypothesis `q3StartFrame` & compliant NBA OT detection (Phase 3.1 #4):
     - Short 3-min clip, 1-quarter (12m), and 1-half (24m) clips -> `q3StartFrame == -1`
     - Full 4Q (48m live) & condensed 4Q (16m live) -> exact halftime `q3StartFrame`, `[Q1..Q4]`
     - Commercial-heavy 140-min 4Q broadcast (~49m live) -> `[Q1..Q4]`, ZERO false OT trigger
     - 1-OT & 2-OT NBA games (baskets swap ONLY at halftime, NEVER Q4->OT1 or OT1->OT2) -> exact halftime
       `q3StartFrame` and `[Q1..Q4, OT1]` / `[Q1..Q4, OT1, OT2]`
  6. `ball_handler_net.py` multi-clip support & post-smoothing (`sm1s`) temperature calibration (Phase 2C prep):
     - Exact mathematical equivalence between `_smooth_raw_logits_logspace(z)/T` and `_smooth_clip_probs_logspace(softmax(z/T))`
     - Under-confident `sm1s` logits (mimicking real `ball_handler_v1` `ECE=0.155` regime) -> `fit_sm1s_temperature`
       fits `T_sm1s < 1.0` and cuts `sm1s ECE` to `<= 0.06`
     - Over-confident `sm1s` logits -> `fit_sm1s_temperature` fits `T_sm1s > 1.0` and cuts `sm1s ECE` to `<= 0.06`
     - Multi-clip CLI argument parsing, `wasdal_seg` guard, and `<= 4K` parameter cap
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ball_3d_tracker as b3d  # noqa: E402
import ball_handler_net as bhn  # noqa: E402
import fullgame_upgrade_v2 as fgu  # noqa: E402
import jersey_specialist_v4 as jv4  # noqa: E402


def _rgb_to_lab(rgb_tuple: tuple[int, int, int]) -> np.ndarray:
    arr = np.array([[list(rgb_tuple)]], dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def _make_textured_patch(
    rgb_tuple: tuple[int, int, int],
    h: int = 96,
    w: int = 96,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = rgb_tuple
    noise = rng.integers(-5, 6, size=(h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for y in range(10, h, 14):
        img[y, :] = np.clip(img[y, :].astype(np.int16) - 8, 0, 255).astype(np.uint8)
    return img


def _make_jersey_patch(
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int] = (20, 30, 85),
    text: str = "23",
    size: int = 96,
) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = bg_rgb
    cv2.putText(img, text, (16, 68), cv2.FONT_HERSHEY_DUPLEX, 1.8, fg_rgb, 4, cv2.LINE_AA)
    return img


def _build_synthetic_period_tracks(
    period_specs: list[tuple[str, int, int, int]],
    fps: float = 30.0,
    shot_dur_s: float = 30.0,
    intra_gap_s: float = 6.0,
    noise_flip_prob: float = 0.05,
    seed: int = 2025,
) -> tuple[dict[int, list[tuple]], list[list[int]], np.ndarray, int]:
    """Synthesize multi-period basketball tracks + shots + trusted_mask.

    Inputs:
      period_specs: list of `(period_name, live_sec, break_after_sec, polarity)` where
                    `polarity = +1` means Team 1 attacks Left hoop / Team 2 attacks Right hoop,
                    `polarity = -1` means Team 1 attacks Right hoop / Team 2 attacks Left hoop.
      fps: frame rate (Hz).
      shot_dur_s: approximate duration of each continuous broadcast shot (seconds).
      intra_gap_s: dead-ball / FT cutaway gap between shots inside a period (seconds).
    Returns:
      `(on_court_tracks, shots, trusted_mask, total_frames)`.
    """
    rng = np.random.default_rng(seed)
    shots: list[list[int]] = []
    shot_polarities: list[int] = []
    cur_f = int(round(10.0 * fps))

    for _pname, live_s, break_after_s, pol in period_specs:
        rem = float(live_s)
        while rem > 1.0:
            dur = min(rem, shot_dur_s)
            n_f = max(int(round(5.0 * fps)), int(round(dur * fps)))
            shots.append([cur_f, cur_f + n_f - 1])
            shot_polarities.append(pol)
            cur_f += n_f + int(round(intra_gap_s * fps))
            rem -= dur
        cur_f += max(0, int(round((break_after_s - intra_gap_s) * fps)))

    total_frames = cur_f + int(round(10.0 * fps))
    trusted_mask = np.zeros(total_frames, dtype=np.bool_)
    on_court_tracks: dict[int, list[tuple]] = {}

    sample_step = max(1, int(round(fps / 4.0)))
    for si, ((s0, e0), pol) in enumerate(zip(shots, shot_polarities)):
        trusted_mask[s0:e0 + 1] = True
        # Alternate half-court possessions between left hoop and right hoop across shots
        use_left_half = (si % 2 == 0)
        for fi in range(s0, e0 + 1, sample_step):
            eff_pol = -pol if (rng.random() < noise_flip_prob) else pol
            # Determine which team attacks the active half-court hoop
            if use_left_half:
                # Left hoop at x=1.6m: attacking team spaces around 6.0..8.5m, defending team packs 2.2..4.2m
                att_tm = 1 if eff_pol == 1 else 2
                def_tm = 3 - att_tm
                att_xs = [6.2, 7.0, 7.6, 8.2, 6.8]
                def_xs = [2.4, 3.0, 3.5, 4.0, 3.2]
            else:
                # Right hoop at x=27.05m: attacking team spaces around 20.0..22.4m, defending team packs 24.4..26.2m
                att_tm = 2 if eff_pol == 1 else 1
                def_tm = 3 - att_tm
                att_xs = [22.4, 21.6, 21.0, 20.4, 21.8]
                def_xs = [26.2, 25.6, 25.1, 24.6, 25.4]

            recs = []
            ys = [3.2, 5.4, 7.6, 9.8, 12.0]
            for k in range(5):
                recs.append((10 + k, 100.0, 200.0, 40.0, 100.0, 120.0, 300.0, att_xs[k], ys[k], 0.9, att_tm, 100, 0))
                recs.append((20 + k, 200.0, 200.0, 40.0, 100.0, 220.0, 300.0, def_xs[k], ys[k], 0.9, def_tm, 100, 0))
            on_court_tracks[fi] = recs

    return on_court_tracks, shots, trusted_mask, total_frames


class TestPyPass42025(unittest.TestCase):
    """Comprehensive verification suite for Phase 0 #3, Phase 2C prep, and Phase 3.1 #1,2,4."""

    # -------------------------------------------------------------------------
    # 1. Model Auto-Resolution (Phase 0 #3)
    # -------------------------------------------------------------------------
    def test_01_model_auto_resolution_priority_and_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            # Only v1 present initially
            (mdir / "court_keypoints.onnx").write_bytes(b"kp1")
            (mdir / "ball_temporal_wasb3f.onnx").write_bytes(b"wasb1")
            (mdir / "ball_handler_v1.onnx").write_bytes(b"bh1")

            self.assertEqual(fgu.resolve_court_kp_onnx("", models_dir=mdir).name, "court_keypoints.onnx")
            self.assertEqual(fgu.resolve_wasb_temporal_onnx("", models_dir=mdir).name, "ball_temporal_wasb3f.onnx")
            self.assertEqual(fgu.resolve_ball_handler_onnx("", models_dir=mdir).name, "ball_handler_v1.onnx")
            self.assertEqual(bhn.resolve_ball_handler_onnx(None, models_dir=mdir).name, "ball_handler_v1.onnx")

            # Drop v2 weights -> auto-selects v2 immediately
            (mdir / "court_keypoints_v2.onnx").write_bytes(b"kp2")
            (mdir / "ball_temporal_wasb3f_v2.onnx").write_bytes(b"wasb2")
            (mdir / "ball_handler_v2.onnx").write_bytes(b"bh2")

            self.assertEqual(fgu.resolve_court_kp_onnx("", models_dir=mdir).name, "court_keypoints_v2.onnx")
            self.assertEqual(fgu.resolve_wasb_temporal_onnx("", models_dir=mdir).name, "ball_temporal_wasb3f_v2.onnx")
            self.assertEqual(fgu.resolve_ball_handler_onnx("", models_dir=mdir).name, "ball_handler_v2.onnx")
            self.assertEqual(bhn.resolve_ball_handler_onnx(None, models_dir=mdir).name, "ball_handler_v2.onnx")

            # Drop court_keypoints_v3 & ball_temporal_wasb3f_v3 -> auto-selects v3 over v2 & v1
            (mdir / "court_keypoints_v3.onnx").write_bytes(b"kp3")
            (mdir / "ball_temporal_wasb3f_v3.onnx").write_bytes(b"wasb3")
            self.assertEqual(fgu.resolve_court_kp_onnx("", models_dir=mdir).name, "court_keypoints_v3.onnx")
            self.assertEqual(fgu.resolve_wasb_temporal_onnx("", models_dir=mdir).name, "ball_temporal_wasb3f_v3.onnx")

            # P2-8: "auto" token must trigger auto-resolution (not PROJECT/"auto")
            self.assertEqual(fgu.resolve_court_kp_onnx("auto", models_dir=mdir).name, "court_keypoints_v3.onnx")
            self.assertEqual(fgu.resolve_wasb_temporal_onnx("AUTO", models_dir=mdir).name, "ball_temporal_wasb3f_v3.onnx")
            self.assertEqual(fgu.resolve_ball_handler_onnx(" auto ", models_dir=mdir).name, "ball_handler_v2.onnx")

            # Explicit CLI override, CWD-relative existing file, & disable tokens
            custom = mdir / "custom_kp.onnx"
            custom.write_bytes(b"custom")
            self.assertEqual(fgu.resolve_court_kp_onnx(str(custom), models_dir=mdir), custom)
            orig_cwd = Path.cwd()
            try:
                os.chdir(mdir)
                self.assertEqual(fgu.resolve_court_kp_onnx("custom_kp.onnx", models_dir=mdir), custom.resolve())
            finally:
                os.chdir(orig_cwd)
            self.assertIsNone(fgu.resolve_wasb_temporal_onnx("off", models_dir=mdir))
            self.assertIsNone(fgu.resolve_ball_handler_onnx("none", models_dir=mdir))
            self.assertEqual(bhn.resolve_ball_handler_onnx(str(mdir / "ball_handler_v1.onnx"), models_dir=mdir).name, "ball_handler_v1.onnx")

    # -------------------------------------------------------------------------
    # 2. Home/Away Team Polarity Alignment (Phase 3.1 #1)
    # -------------------------------------------------------------------------
    def test_02_team_polarity_both_light_and_dark_orientations(self):
        # 2025-01-27 WAS vs DAL (pre-trade deadline: Luka #77 / Klay #31 / Kyrie #11 / PJ #25 on DAL;
        # Poole #13 / Kuzma #0 / Coulibaly #0 / Valanciunas #17 / Sarr #20 / Carrington #7 / Kispert #24 on WAS)
        prior_was = fgu._get_soft_roster_prior_compat("WAS", mode="auto", game_date="2025-01-27")
        prior_dal = fgu._get_soft_roster_prior_compat("DAL", mode="auto", game_date="2025-01-27")
        self.assertIsNotNone(prior_was)
        self.assertIsNotNone(prior_dal)

        c_light = np.array([218.0, 128.0, 128.0], dtype=np.float32)  # white jersey
        c_dark = np.array([48.0, 132.0, 108.0], dtype=np.float32)    # navy jersey

        # Exclusive WAS reads: 13 (Poole), 17 (Valanciunas), 24 (Kispert), 18 (George) + shared 0
        was_reads = [("13", 0.92), ("13", 0.89), ("17", 0.88), ("24", 0.90), ("18", 0.85), ("0", 0.91)]
        # Exclusive DAL reads: 31 (Klay), 25 (PJ), 11 (Kyrie), 42 (Kleber), 26 (Dinwiddie) + shared 0
        dal_reads = [("31", 0.94), ("25", 0.91), ("11", 0.89), ("42", 0.86), ("26", 0.84), ("0", 0.90)]

        # Case A: Team A (WAS) wears LIGHT, Team B (DAL) wears DARK -> must NOT swap
        res_normal = fgu.decide_team_polarity_swap(
            c0=c_light, c1=c_dark,
            cluster0_reads=was_reads, cluster1_reads=dal_reads,
            prior_a=prior_was, prior_b=prior_dal,
            team_a_code="WAS", team_b_code="DAL",
        )
        self.assertEqual(res_normal["method"], "ocr_roster")
        self.assertFalse(res_normal["should_swap"], f"Light-A/Dark-B wrongly swapped: {res_normal}")
        self.assertGreater(res_normal["score_normal"], res_normal["score_swapped"] + 10.0)

        # Case B: Team A (WAS) wears DARK, Team B (DAL) wears LIGHT -> MUST swap!
        # (2-means always puts lighter jersey in c0 -> c0 has DAL reads, c1 has WAS reads)
        res_swapped = fgu.decide_team_polarity_swap(
            c0=c_light, c1=c_dark,
            cluster0_reads=dal_reads, cluster1_reads=was_reads,
            prior_a=prior_was, prior_b=prior_dal,
            team_a_code="WAS", team_b_code="DAL",
        )
        self.assertEqual(res_swapped["method"], "ocr_roster")
        self.assertTrue(res_swapped["should_swap"], f"Dark-A/Light-B failed to swap: {res_swapped}")
        self.assertGreater(res_swapped["score_swapped"], res_swapped["score_normal"] + 10.0)

        # Case C: Post-trade-deadline date (2025-03-01) LAL vs DAL -> Luka #77 is on LAL, AD #3 on DAL!
        prior_lal_post = fgu._get_soft_roster_prior_compat("LAL", mode="auto", game_date="2025-03-01")
        prior_dal_post = fgu._get_soft_roster_prior_compat("DAL", mode="auto", game_date="2025-03-01")
        res_post = fgu.decide_team_polarity_swap(
            c0=c_light, c1=c_dark,
            cluster0_reads=[("31", 0.91), ("11", 0.90), ("25", 0.89)],  # DAL in light c0
            cluster1_reads=[("77", 0.95), ("23", 0.94), ("15", 0.92)],  # LAL in dark c1
            prior_a=prior_lal_post, prior_b=prior_dal_post,
            team_a_code="LAL", team_b_code="DAL",
        )
        self.assertEqual(res_post["method"], "ocr_roster")
        self.assertTrue(res_post["should_swap"], "Post-deadline LAL (dark) vs DAL (light) must swap")

        # Case D: Brand-color fallback when zero OCR reads available (BOS wearing green vs LAL wearing white)
        c_white = _rgb_to_lab((235, 238, 240))
        c_celtics_green = _rgb_to_lab((10, 128, 70))
        res_brand = fgu.decide_team_polarity_swap(
            c0=c_white, c1=c_celtics_green,
            cluster0_reads=[], cluster1_reads=[],
            prior_a=None, prior_b=None,
            team_a_code="BOS", team_b_code="LAL",
        )
        self.assertEqual(res_brand["method"], "brand_color")
        self.assertTrue(res_brand["should_swap"], f"BOS green in c1 vs LAL white in c0 should swap: {res_brand}")

        # Case E: Unknown HOME vs AWAY with no OCR -> preserves lightness order cleanly
        res_amb = fgu.decide_team_polarity_swap(
            c0=c_light, c1=c_dark,
            cluster0_reads=[], cluster1_reads=[],
            prior_a=None, prior_b=None,
            team_a_code="HOME", team_b_code="AWAY",
        )
        self.assertEqual(res_amb["method"], "lightness_fallback")
        self.assertFalse(res_amb["should_swap"])

        # Case F (P2-10): Single Black City jersey vs colored kit -> score ONLY the colored cluster!
        # LAL gold vs CHI black City (CHI has dark secondary #1B1D20; black cluster must NOT bias polarity)
        c_black_city = _rgb_to_lab((24, 25, 27))
        c_lal_gold = _rgb_to_lab((250, 185, 39))
        # Normal orientation: c0 = LAL gold (Team A=LAL), c1 = CHI black City (Team B=CHI) -> no swap
        sw_norm, m_norm = fgu._decide_polarity_by_brand_color(c_lal_gold, c_black_city, "LAL", "CHI")
        self.assertFalse(sw_norm, f"LAL gold in c0 vs CHI black in c1 wrongly swapped (margin={m_norm})")
        self.assertLess(m_norm, -12.0)
        # Swapped orientation: c0 = CHI black City, c1 = LAL gold (Team A=LAL, Team B=CHI) -> MUST swap
        sw_rev, m_rev = fgu._decide_polarity_by_brand_color(c_black_city, c_lal_gold, "LAL", "CHI")
        self.assertTrue(sw_rev, f"CHI black in c0 vs LAL gold in c1 failed to swap (margin={m_rev})")
        self.assertGreater(m_rev, 12.0)
        # Also verify when Team A wears Black City and Team B wears BOS green (BOS vs MEM where MEM has dark #12173F):
        # c0 = BOS green (belongs to Team B=BOS), c1 = MEM black City (Team A=MEM) -> MUST swap!
        res_black_vs_green = fgu.decide_team_polarity_swap(
            c0=c_celtics_green, c1=c_black_city,
            cluster0_reads=[], cluster1_reads=[],
            prior_a=None, prior_b=None,
            team_a_code="MEM", team_b_code="BOS",
        )
        self.assertEqual(res_black_vs_green["method"], "brand_color")
        self.assertTrue(res_black_vs_green["should_swap"], f"MEM black vs BOS green failed: {res_black_vs_green}")

        # P3-9: NBA_BRAND_HEX deduplicated to NBA_TEAM_COLORS and _infer_game_date rejects invalid calendar dates
        import nba_teams as nt
        self.assertIs(fgu.NBA_BRAND_HEX, nt.NBA_TEAM_COLORS)
        self.assertIsNone(fgu._infer_game_date("2025-02-31"))
        self.assertEqual(fgu._infer_game_date("2025-02-28"), "2025-02-28")

    # -------------------------------------------------------------------------
    # 3. 3-Cluster NBA Cup Floor Subtraction, Clean Torso Core & dark_teams L<138
    # -------------------------------------------------------------------------
    def test_03_multimodal_nba_cup_floor_clean_torso_and_dark_threshold(self):
        # 3-color NBA Cup court: royal blue primary, crimson center runway, bright gold painted key
        rgb_blue_court = (35, 92, 178)
        rgb_red_runway = (188, 36, 48)
        rgb_gold_key = (224, 175, 42)
        lab_blue = _rgb_to_lab(rgb_blue_court)
        lab_red = _rgb_to_lab(rgb_red_runway)
        lab_gold = _rgb_to_lab(rgb_gold_key)

        # Build synthetic court-projected frame with all 3 NBA Cup regions + player boxes masked out
        fw, fh = 640, 360
        frame_rgb = np.zeros((fh, fw, 3), dtype=np.uint8)
        frame_rgb[:, :] = rgb_blue_court
        frame_rgb[:, 250:390] = rgb_red_runway       # center runway
        frame_rgb[120:240, 40:160] = rgb_gold_key    # left painted key
        frame_rgb[120:240, 480:600] = rgb_gold_key   # right painted key
        # Place a bright white player jersey box right on the court that MUST be masked out!
        frame_rgb[140:260, 290:340] = (245, 245, 245)
        player_boxes = [(290.0, 140.0, 50.0, 120.0)]

        # Simple invertible homography mapping court [0..28.65]x[0..15.24] -> [20..620]x[20..340]
        H = np.array([
            [600.0 / fgu.COURT_L, 0.0, 20.0],
            [0.0, 320.0 / fgu.COURT_W, 20.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        proj_labs = fgu.sample_court_projected_floor_labs([(frame_rgb, H)], player_boxes_by_idx=[player_boxes])
        self.assertGreater(len(proj_labs), 150)

        pal = jv4.fit_multimodal_floor_palette(proj_labs, max_clusters=3)
        self.assertIsNotNone(pal)
        centers, tols = pal
        self.assertEqual(centers.shape, (3, 3), f"Expected 3 NBA Cup floor clusters, got shape {centers.shape}")
        # Verify each of the 3 NBA Cup court colors is matched within <= 8 Lab units by one cluster
        for target_lab, cname in ((lab_blue, "blue"), (lab_red, "red"), (lab_gold, "gold")):
            d_min = float(np.min(np.linalg.norm(centers - target_lab[None, :], axis=1)))
            self.assertLess(d_min, 8.0, f"NBA Cup {cname} mode missed by palette: d_min={d_min:.1f}")

        # Verify score_torso_crop rejects blank patches of ALL 3 NBA Cup floor modes
        white_team_lab = _rgb_to_lab((232, 235, 238))
        for rgb_fl, cname in ((rgb_blue_court, "blue"), (rgb_red_runway, "red"), (rgb_gold_key, "gold")):
            fl_patch = _make_textured_patch(rgb_fl)
            sc = jv4.score_torso_crop(
                fl_patch, max_other_iou=0.0, is_pose=1, bh=120.0,
                team_lab=white_team_lab, floor_lab=centers, floor_tol=tols,
            )
            self.assertTrue(sc["rejected"], f"NBA Cup {cname} floor patch was NOT rejected: {sc}")
            self.assertGreaterEqual(sc["wood_frac"], 0.45)

        # Verify warm-tan / gold jersey on a 2-color blue+red NBA Cup court is NOT falsely masked by hardcoded maple HSV!
        pal_blue_red = np.stack([lab_blue, lab_red], axis=0)
        tols_br = np.array([20.0, 20.0], dtype=np.float32)
        warm_gold_jersey = _make_jersey_patch(bg_rgb=(215, 165, 95), fg_rgb=(25, 25, 30), text="30")
        sc_gold = jv4.score_torso_crop(
            warm_gold_jersey, max_other_iou=0.0, is_pose=1, bh=130.0,
            team_lab=_rgb_to_lab((215, 165, 95)), floor_lab=pal_blue_red, floor_tol=tols_br,
        )
        self.assertFalse(sc_gold["rejected"], f"Warm jersey falsely rejected on blue+red NBA Cup court: {sc_gold}")
        self.assertLess(sc_gold["wood_frac"], 0.15)

        # Verify clean torso core separation: warped torso_96 is dark navy; raw body_196 shorts is leaked crimson floor!
        navy_rgb = (24, 42, 92)
        navy_lab = _rgb_to_lab(navy_rgb)
        torso_clean = _make_jersey_patch(bg_rgb=navy_rgb, fg_rgb=(235, 235, 238), text="11", size=96)
        body_leaked = np.zeros((196, 98, 3), dtype=np.uint8)
        body_leaked[:, :] = rgb_red_runway  # 100% crimson NBA Cup floor in raw shorts region!
        body_leaked[20:75, 25:73] = navy_rgb
        lv_clean = fgu.extract_uniform_lab(torso_clean, body_leaked, floor_palette=centers, floor_tols=tols, is_pose=True)
        self.assertIsNotNone(lv_clean)
        # Must stay tightly aligned to dark navy (zero crimson leakage from body_196 shorts!)
        d_navy = float(np.linalg.norm(lv_clean - navy_lab))
        d_red = float(np.linalg.norm(lv_clean - lab_red))
        self.assertLess(d_navy, 18.0, f"Torso Lab leaked shorts/floor color: lv={lv_clean} vs navy={navy_lab}")
        self.assertGreater(d_red, 40.0, f"Torso Lab too close to red floor: lv={lv_clean} vs red={lab_red}")

        # Verify dark_teams threshold L < 138.0 (medium-dark uniform L=122 is dark, L=195 is light)
        self.assertEqual(jv4.DARK_TEAM_L_THRESHOLD, 138.0)
        c_med_dark = np.array([122.0, 145.0, 118.0], dtype=np.float32)  # would have been MISSED under old 108.0!
        c_light = np.array([198.0, 128.0, 128.0], dtype=np.float32)
        sig_dark = jv4._compute_cache_signatures({}, [[0, 10]], None, None, None, c_med_dark, c_light)
        sig_both_light = jv4._compute_cache_signatures({}, [[0, 10]], None, None, None, c_light, c_light)
        self.assertNotEqual(sig_dark["model_sig"], sig_both_light["model_sig"], "Medium-dark L=122 must trigger dark_teams (<138)")

    # -------------------------------------------------------------------------
    # 4. Relative Local & Floor-Contrast Ball Gate (Phase 3.1 #2)
    # -------------------------------------------------------------------------
    def test_04_floor_contrast_ball_gate_orange_cup_vs_wood(self):
        wood_rgb = (197, 157, 112)
        orange_cup_rgb = (206, 94, 42)
        bright_orange_rgb = (232, 138, 52)
        ball_rgb = (162, 78, 36)

        pal_wood = _rgb_to_lab(wood_rgb).reshape(1, 3)
        pal_orange = _rgb_to_lab(orange_cup_rgb).reshape(1, 3)
        pal_bright_orange = _rgb_to_lab(bright_orange_rgb).reshape(1, 3)

        # Case A: Genuine basketball on standard neutral maple wood -> PASSES easily
        img_wood_ball = _make_textured_patch(wood_rgb, h=120, w=120, seed=1)
        cv2.circle(img_wood_ball, (60, 60), 9, ball_rgb, -1)
        sc_wood_ball = fgu.ball_floor_contrast_score(img_wood_ball, 60, 60, 18, 18, floor_palette=pal_wood)
        self.assertGreaterEqual(sc_wood_ball, 0.70, f"Genuine ball on neutral wood failed gate: {sc_wood_ball:.3f}")

        # Case B: Empty orange NBA Cup / PHX floor patch (NO ball!) -> old ball_warmth_rgb==1.0, NEW gate==0.0!
        img_orange_empty = _make_textured_patch(orange_cup_rgb, h=120, w=120, seed=2)
        old_warmth = fgu.ball_warmth_rgb(img_orange_empty, 60, 60, 18, 18)
        sc_orange_fp = fgu.ball_floor_contrast_score(img_orange_empty, 60, 60, 18, 18, floor_palette=pal_orange)
        sc_orange_fp_nopal = fgu.ball_floor_contrast_score(img_orange_empty, 60, 60, 18, 18, floor_palette=None)
        self.assertGreater(old_warmth, 0.90, "Sanity: legacy ball_warmth_rgb fires ~1.0 on orange floor")
        self.assertEqual(sc_orange_fp, 0.0, f"Orange NBA Cup floor FP not suppressed: {sc_orange_fp:.3f}")
        self.assertEqual(sc_orange_fp_nopal, 0.0, f"Local surround contrast failed to suppress orange FP: {sc_orange_fp_nopal:.3f}")

        # Case C: Genuine darker leather basketball on bright orange floor -> STILL passes!
        img_bright_ball = _make_textured_patch(bright_orange_rgb, h=120, w=120, seed=3)
        cv2.circle(img_bright_ball, (60, 60), 9, ball_rgb, -1)
        sc_bright_ball = fgu.ball_floor_contrast_score(img_bright_ball, 60, 60, 18, 18, floor_palette=pal_bright_orange)
        self.assertGreaterEqual(sc_bright_ball, 0.45, f"Real contrasting basketball on bright orange floor dropped: {sc_bright_ball:.3f}")

    # -------------------------------------------------------------------------
    # 5. Null-Hypothesis q3StartFrame & Compliant NBA OT Detection (Phase 3.1 #4)
    # -------------------------------------------------------------------------
    def test_05_q3_changepoint_and_compliant_nba_ot(self):
        fps = 30.0

        # (a) Short 3-min clip -> q3StartFrame == -1
        tr_short, sh_short, tm_short, tf_short = _build_synthetic_period_tracks(
            [("CLIP", 180, 0, +1)], fps=fps
        )
        q3_s, _ = fgu.detect_halftime_q3_start_frame(tr_short, sh_short, tf_short, fps, trusted_mask=tm_short)
        self.assertEqual(q3_s, -1)

        # (b) Single-quarter 12-min clip (no swap) -> q3StartFrame == -1, periods=[Q1]
        tr_1q, sh_1q, tm_1q, tf_1q = _build_synthetic_period_tracks(
            [("Q1", 720, 0, +1)], fps=fps
        )
        q3_1q, d_1q = fgu.detect_halftime_q3_start_frame(tr_1q, sh_1q, tf_1q, fps, trusted_mask=tm_1q)
        self.assertEqual(q3_1q, -1, f"1Q clip false-triggered halftime swap: {d_1q}")
        qs_1q = fgu.detect_quarters_and_ot(tf_1q, fps, sh_1q, trusted_mask=tm_1q, q3_start_frame=q3_1q)
        self.assertEqual([q["name"] for q in qs_1q], ["Q1"])

        # (c) Single-half 24-min clip (Q1+Q2, NO direction swap!) -> q3StartFrame == -1
        tr_half, sh_half, tm_half, tf_half = _build_synthetic_period_tracks(
            [("Q1", 720, 120, +1), ("Q2", 720, 0, +1)], fps=fps
        )
        q3_h, d_h = fgu.detect_halftime_q3_start_frame(tr_half, sh_half, tf_half, fps, trusted_mask=tm_half)
        self.assertEqual(q3_h, -1, f"Single-half clip false-triggered halftime swap: {d_h}")
        qs_h = fgu.detect_quarters_and_ot(tf_half, fps, sh_half, trusted_mask=tm_half, q3_start_frame=q3_h)
        self.assertEqual([q["name"] for q in qs_h], ["Q1", "Q2"])

        # (d) Commercial-heavy 140-minute 4Q broadcast (~49 min live, huge commercials & 15m halftime) -> NO false OT!
        tr_4q, sh_4q, tm_4q, tf_4q = _build_synthetic_period_tracks(
            [
                ("Q1", 720, 180, +1),
                ("Q2", 750, 900, +1),   # 15-min halftime break!
                ("Q3", 720, 180, -1),   # Halftime basket swap (+1 -> -1)
                ("Q4", 780, 0, -1),
            ],
            fps=fps,
            shot_dur_s=28.0,
            intra_gap_s=45.0,  # heavy TV commercials -> ~140 min total video!
        )
        self.assertGreater(tf_4q / fps / 60.0, 110.0, "Sanity: broadcast exceeds 110 min with commercials")
        q3_4q, d_4q = fgu.detect_halftime_q3_start_frame(tr_4q, sh_4q, tf_4q, fps, trusted_mask=tm_4q)
        self.assertGreater(q3_4q, 0, f"Full 4Q game failed to detect halftime: {d_4q}")
        # True Q3 starts right after the 900s halftime gap
        gaps_4q = [(sh_4q[i + 1][0] - sh_4q[i][1], sh_4q[i + 1][0]) for i in range(len(sh_4q) - 1)]
        true_ht_4q = max(gaps_4q, key=lambda x: x[0])[1]
        self.assertEqual(q3_4q, true_ht_4q, f"Halftime frame {q3_4q} != exact Q3 start {true_ht_4q}")
        qs_4q = fgu.detect_quarters_and_ot(tf_4q, fps, sh_4q, trusted_mask=tm_4q, q3_start_frame=q3_4q)
        self.assertEqual([q["name"] for q in qs_4q], ["Q1", "Q2", "Q3", "Q4"], f"Commercial 4Q falsely triggered OT: {qs_4q}")

        # (e) 1-OT NBA game: baskets swap ONLY at halftime (Q3=-1, Q4=-1, OT1=-1 — NEVER swaps at OT!)
        tr_ot1, sh_ot1, tm_ot1, tf_ot1 = _build_synthetic_period_tracks(
            [
                ("Q1", 720, 150, +1),
                ("Q2", 720, 600, +1),
                ("Q3", 720, 150, -1),
                ("Q4", 720, 150, -1),   # Q4 -> OT1 break (150s), NO basket swap!
                ("OT1", 330, 0, -1),    # 5.5 min live OT1, same basket polarity as Q3/Q4!
            ],
            fps=fps,
            shot_dur_s=30.0,
            intra_gap_s=10.0,
        )
        gaps_ot1 = [(sh_ot1[i + 1][0] - sh_ot1[i][1], sh_ot1[i + 1][0]) for i in range(len(sh_ot1) - 1)]
        true_ht_ot1 = max(gaps_ot1, key=lambda x: x[0])[1]
        q3_ot1, d_ot1 = fgu.detect_halftime_q3_start_frame(tr_ot1, sh_ot1, tf_ot1, fps, trusted_mask=tm_ot1)
        self.assertEqual(q3_ot1, true_ht_ot1, f"1-OT game halftime mislocated: got {q3_ot1} vs {true_ht_ot1} ({d_ot1})")
        qs_ot1 = fgu.detect_quarters_and_ot(tf_ot1, fps, sh_ot1, trusted_mask=tm_ot1, q3_start_frame=q3_ot1)
        self.assertEqual([q["name"] for q in qs_ot1], ["Q1", "Q2", "Q3", "Q4", "OT1"], f"Bad 1-OT periods: {qs_ot1}")

        # (f) 2-OT NBA game: Q1..Q4 + OT1 + OT2 (still ONLY 1 basket swap at halftime!)
        tr_ot2, sh_ot2, tm_ot2, tf_ot2 = _build_synthetic_period_tracks(
            [
                ("Q1", 720, 150, +1),
                ("Q2", 720, 600, +1),
                ("Q3", 720, 150, -1),
                ("Q4", 720, 150, -1),
                ("OT1", 320, 130, -1),  # OT1 -> OT2 break (130s), NO basket swap!
                ("OT2", 320, 0, -1),
            ],
            fps=fps,
            shot_dur_s=30.0,
            intra_gap_s=10.0,
        )
        gaps_ot2 = [(sh_ot2[i + 1][0] - sh_ot2[i][1], sh_ot2[i + 1][0]) for i in range(len(sh_ot2) - 1)]
        true_ht_ot2 = max(gaps_ot2, key=lambda x: x[0])[1]
        q3_ot2, d_ot2 = fgu.detect_halftime_q3_start_frame(tr_ot2, sh_ot2, tf_ot2, fps, trusted_mask=tm_ot2)
        self.assertEqual(q3_ot2, true_ht_ot2, f"2-OT game halftime mislocated: got {q3_ot2} vs {true_ht_ot2} ({d_ot2})")
        qs_ot2 = fgu.detect_quarters_and_ot(tf_ot2, fps, sh_ot2, trusted_mask=tm_ot2, q3_start_frame=q3_ot2)
        self.assertEqual([q["name"] for q in qs_ot2], ["Q1", "Q2", "Q3", "Q4", "OT1", "OT2"], f"Bad 2-OT periods: {qs_ot2}")

    # -------------------------------------------------------------------------
    # 6. ball_handler_net.py Post-Smoothing (`sm1s`) Temperature Calibration & Multi-Clip
    # -------------------------------------------------------------------------
    def test_06_ball_handler_sm1s_temperature_calibration_and_multiclip(self):
        rng = np.random.default_rng(2025)
        fps = 30.0
        n_frames = 900  # 30 seconds across 3 shots of 300 frames
        shots = [[0, 299], [300, 599], [600, 899]]
        tids = [100 + i for i in range(10)]

        # Regime A: Under-confident `sm1s` (exact real `ball_handler_v1` regime where 1f is noisy
        # so 1f is calibrated around T~1.0, while +/-1s smoothing cancels noise and jumps Top-1 -> 90%+!)
        raw_logits_u: dict[int, np.ndarray] = {}
        masks_map: dict[int, np.ndarray] = {}
        tids_map: dict[int, list[int]] = {}
        labels_u: dict[int, tuple[int, int, int, str]] = {}

        for fi in range(n_frames):
            si = fi // 300
            # Carrier holds ball in 3-second blocks (90 frames each)
            true_slot = (fi // 90) % 10
            # Modest true signal + high zero-mean frame-to-frame noise -> 1f noisy, sm1s very accurate!
            z = rng.normal(0.0, 1.35, size=10).astype(np.float32)
            z[true_slot] += 1.65
            raw_logits_u[fi] = z
            masks_map[fi] = np.ones(10, dtype=np.float32)
            tids_map[fi] = tids
            labels_u[fi] = (tids[true_slot], 1, si, "tier2")

        # First verify exact linearity / parity between `_smooth_raw_logits_logspace` and `_smooth_clip_probs_logspace`
        T_test = 0.62
        sm_z = bhn._smooth_raw_logits_logspace(raw_logits_u, masks_map, tids_map, fps, temporal_win_s=1.0, shots=shots)
        raw_p_t = {fi: bhn._logits_to_probs_np(raw_logits_u[fi][None, :], masks_map[fi][None, :], T_test)[0] for fi in raw_logits_u}
        sm_p_runtime = bhn._smooth_clip_probs_logspace(raw_p_t, tids_map, fps, temporal_win_s=1.0, shots=shots)
        max_parity_diff = 0.0
        for fi in range(0, n_frames, 15):
            p_from_smz = bhn._logits_to_probs_np(sm_z[fi][None, :], masks_map[fi][None, :], T_test)[0]
            p_rt = np.array([sm_p_runtime[fi][t] for t in tids], dtype=np.float32)
            max_parity_diff = max(max_parity_diff, float(np.max(np.abs(p_from_smz - p_rt))))
        self.assertLess(max_parity_diff, 1e-5, f"sm1s logit/prob linearity mismatch: {max_parity_diff}")

        # Fit T on post-smoothing sm1s logits -> must lower sm1s ECE dramatically!
        T_sm, diag_u = bhn.fit_sm1s_temperature(
            [{"raw_logits": raw_logits_u, "masks": masks_map, "tids": tids_map, "labels": labels_u, "fps": fps, "shots": shots}],
            temporal_win_s=1.0,
        )
        self.assertGreater(diag_u["val_sm1s_ece_at_t1f"], 0.12, f"Synthetic fixture didn't reproduce high sm1s ECE at T_1f: {diag_u}")
        self.assertLess(T_sm, diag_u["temperature_1f"], f"Under-confident sm1s should yield T_sm < T_1f: {diag_u}")
        self.assertLess(diag_u["val_sm1s_ece"], 0.06, f"Post-smoothing T calibration failed to reach sm1s ECE<=0.06: {diag_u}")
        self.assertLess(diag_u["val_sm1s_ece"], diag_u["val_sm1s_ece_at_t1f"] * 0.5)

        # Regime B: Over-confident `sm1s` (sharp wrong spikes) -> T_sm > 1.0 cools down and lowers sm1s ECE!
        raw_logits_o: dict[int, np.ndarray] = {}
        for fi in range(n_frames):
            true_slot = (fi // 90) % 10
            # Persistent miscalibration: logits 3x too sharp on ~70% accurate signal
            block_id = fi // 90
            brng = np.random.default_rng(1000 + block_id)
            wrong = brng.random() < 0.30
            target_s = ((true_slot + 1) % 10) if wrong else true_slot
            z = np.zeros(10, dtype=np.float32)
            z[target_s] = 5.5
            raw_logits_o[fi] = z

        T_cool, diag_o = bhn.fit_sm1s_temperature(
            [{"raw_logits": raw_logits_o, "masks": masks_map, "tids": tids_map, "labels": labels_u, "fps": fps, "shots": shots}],
            temporal_win_s=1.0,
        )
        self.assertGreater(T_cool, 1.5, f"Over-confident sm1s should yield T_cool > 1.5: {diag_o}")
        self.assertGreater(diag_o["val_sm1s_ece_uncal"], 0.15)
        self.assertLess(diag_o["val_sm1s_ece"], 0.06, f"Cooling T failed to calibrate over-confident sm1s: {diag_o}")

        # Verify multi-clip parsing & sacred wasdal_seg rejection & param count <= 4000
        self.assertEqual(bhn._parse_clip_list("clip_a, clip_b , clip_a"), ["clip_a", "clip_b"])
        with self.assertRaises(ValueError):
            bhn._resolve_clip_dir("wasdal_seg", PROJECT / "bin" / "data" / "cache")

        SetResidualScorer, CompactEnsembleScorer, _ = bhn._build_torch_models()
        ens = CompactEnsembleScorer([SetResidualScorer(bhn.NUM_FEATURES, hidden=24, dropout=0.4) for _ in range(3)])
        n_params = sum(p.numel() for p in ens.parameters())
        self.assertLessEqual(n_params, 4000, f"Ensemble param count exceeded 4K cap: {n_params}")

    # -------------------------------------------------------------------------
    # 7. Referee-Suppression False Player Deletion Guard (Phase 2D Audit Fix 1)
    # -------------------------------------------------------------------------
    def test_07_referee_suppression_guard_preserves_dark_city_and_occluded_players(self):
        def _box_pair_with_iou(target_iou: float):
            # Two 100x100 boxes shifted horizontally so exact IoU == target_iou:
            # IoU = (100 - dx) / (100 + dx) -> dx = 100 * (1 - iou) / (1 + iou)
            dx = 100.0 * (1.0 - target_iou) / (1.0 + target_iou)
            return (100.0, 100.0, 100.0, 100.0), (100.0 + dx, 100.0, 100.0, 100.0)

        # (a) Same-box true referee (iou=0.90, p=0.40, r=0.80 -> True)
        pb, rb = _box_pair_with_iou(0.90)
        self.assertAlmostEqual(fgu.box_iou(pb, rb), 0.90, places=3)
        self.assertTrue(fgu.should_suppress_player_as_referee(pb, 0.40, rb, 0.80))

        # (b) Dark City Edition same-box false player drop (iou=0.85, p=0.77, r=0.26 -> False)
        pb, rb = _box_pair_with_iou(0.85)
        self.assertAlmostEqual(fgu.box_iou(pb, rb), 0.85, places=3)
        self.assertFalse(fgu.should_suppress_player_as_referee(pb, 0.77, rb, 0.26))
        # Also test ATL #24 dark City same-box case (iou=0.95, p=0.85, r=0.66 -> False)
        pb95, rb95 = _box_pair_with_iou(0.95)
        self.assertFalse(fgu.should_suppress_player_as_referee(pb95, 0.85, rb95, 0.66))

        # (c) Referee-player occlusion collateral drop (iou=0.52, p=0.85, r=0.80 -> False)
        pb, rb = _box_pair_with_iou(0.52)
        self.assertAlmostEqual(fgu.box_iou(pb, rb), 0.52, places=3)
        self.assertFalse(fgu.should_suppress_player_as_referee(pb, 0.85, rb, 0.80))
        # At iou=0.61 with strong ref r=0.80 and solid player p=0.60 -> False (rf_c < p_c + 0.25)
        pb61, rb61 = _box_pair_with_iou(0.61)
        self.assertFalse(fgu.should_suppress_player_as_referee(pb61, 0.60, rb61, 0.80))
        # P2-11 broadened Clause 2: slightly shifted true referee with overwhelming ref conf (r=0.85 >= p+0.25) -> True
        pb55, rb55 = _box_pair_with_iou(0.55)
        self.assertTrue(fgu.should_suppress_player_as_referee(pb55, 0.45, rb55, 0.85))
        self.assertTrue(fgu.should_suppress_player_as_referee(pb61, 0.51, rb61, 0.90))

        # (d) Low-conf ghost player box on a strong referee (iou=0.50, p=0.30, r=0.65 -> True)
        pb, rb = _box_pair_with_iou(0.50)
        self.assertAlmostEqual(fgu.box_iou(pb, rb), 0.50, places=3)
        self.assertTrue(fgu.should_suppress_player_as_referee(pb, 0.30, rb, 0.65))

        # (e) Below referee confidence floor -> never suppresses even at high IoU
        pb90, rb90 = _box_pair_with_iou(0.90)
        self.assertFalse(fgu.should_suppress_player_as_referee(pb90, 0.25, rb90, 0.20, min_ref_conf=0.24))
        # P2-11 tightened Clause 1: when p_c >= 0.55, NO -0.10 handicap against high-conf dark player!
        self.assertFalse(fgu.should_suppress_player_as_referee(pb90, 0.60, rb90, 0.52))
        self.assertTrue(fgu.should_suppress_player_as_referee(pb90, 0.60, rb90, 0.60))
        # Below p_c < 0.55, slight -0.10 tolerance remains active for true refs
        self.assertTrue(fgu.should_suppress_player_as_referee(pb90, 0.50, rb90, 0.42))

    # -------------------------------------------------------------------------
    # 8. Black City Edition Uniform Lab Preservation on Black-Cluster NBA Cup Court
    # -------------------------------------------------------------------------
    def test_08_black_city_uniform_lab_preserved_with_black_floor_cluster(self):
        # 3-cluster NBA Cup floor with crimson, gold, AND a black paint/apron cluster [34, 137, 135]
        centers = np.array([[94.0, 185.0, 152.0], [190.0, 124.0, 179.0], [34.0, 137.0, 135.0]], dtype=np.float32)
        tols = np.array([23.4, 30.0, 30.0], dtype=np.float32)
        black_jersey = _make_jersey_patch(bg_rgb=(20, 22, 24), fg_rgb=(242, 200, 38), text="1", size=96)
        lv = fgu.extract_uniform_lab(black_jersey, None, floor_palette=centers, floor_tols=tols, is_pose=True)
        self.assertIsNotNone(lv)
        # Must stay truly dark black (L < 60), NOT stripped away to bright yellow digit ink (L > 100)!
        self.assertLess(float(lv[0]), 60.0, f"Black City jersey Lab corrupted by black floor cluster: {lv}")

        # P2-9 regression: Black City torso with >=55% bright chest graphics (~60% bright white/gold + 40% black)
        # Previously keep.mean()=0.60 >= 0.55 stripped ALL black cloth! Now dark-neutral shield keeps L < 60!
        graphic_torso = np.full((96, 96, 3), (20, 22, 24), dtype=np.uint8)
        # Interior core is [16:76, 22:74] (60x52 = 3120 px). Paint top 36 rows (60%) bright graphic!
        graphic_torso[16:52, 22:74] = (242, 242, 245)
        lv_gfx = fgu.extract_uniform_lab(graphic_torso, None, floor_palette=centers, floor_tols=tols, is_pose=True)
        self.assertIsNotNone(lv_gfx)
        self.assertLess(float(lv_gfx[0]), 60.0, f"Black City jersey with 60% bright graphics stripped black cloth: {lv_gfx}")

        # P2-9 fallback paths: body_196 shorts & extract_lab_from_rgb_patch must also shield dark-neutral cloth
        body_black_gfx = np.full((196, 98, 3), (20, 22, 24), dtype=np.uint8)
        body_black_gfx[88:108, 32:66] = (242, 242, 245)  # ~59% bright trim in shorts ROI [88:122, 32:66]
        lv_shorts = fgu.extract_uniform_lab(None, body_black_gfx, floor_palette=centers, floor_tols=tols, is_pose=False)
        self.assertIsNotNone(lv_shorts)
        self.assertLess(float(lv_shorts[0]), 60.0, f"Black City shorts fallback stripped black cloth: {lv_shorts}")

        patch_black_gfx = np.full((40, 40, 3), (20, 22, 24), dtype=np.uint8)
        patch_black_gfx[:24, :] = (242, 242, 245)  # 60% bright graphic, 40% black cloth
        lv_patch = fgu.extract_lab_from_rgb_patch(patch_black_gfx, l_pct=35.0, floor_palette=centers, floor_tols=tols)
        self.assertIsNotNone(lv_patch)
        self.assertLess(float(lv_patch[0]), 60.0, f"RGB patch fallback stripped black cloth: {lv_patch}")

        # Sanity: white jersey with only 10% black floor corner bleed (< 30%) still strips black floor cleanly
        white_with_bleed = np.full((96, 96, 3), (235, 238, 240), dtype=np.uint8)
        white_with_bleed[16:22, 22:74] = (22, 24, 26)  # 10% of core [16:76, 22:74]
        lv_white = fgu.extract_uniform_lab(white_with_bleed, None, floor_palette=centers, floor_tols=tols, is_pose=True)
        self.assertIsNotNone(lv_white)
        self.assertGreater(float(lv_white[0]), 210.0)

        # MEM regression: light/medium jersey (L~145) with ~33% shadowed/medium-dark lettering (L~65)
        # on an arena with a dark paint cluster (L=53) must NOT misfire the true-black (L<50) shield
        # and collapse into the dark opposing team!
        mem_centers = np.array([[190.5, 140.0, 136.0], [135.0, 108.0, 117.0], [53.0, 137.0, 125.0]], dtype=np.float32)
        mem_tols = np.array([16.0, 20.0, 30.0], dtype=np.float32)
        mem_torso = np.full((96, 96, 3), (138, 150, 162), dtype=np.uint8)  # light grey-blue cloth (L~155)
        mem_torso[16:36, 22:74] = (58, 60, 66)  # 33% shadowed dark-navy trim (L~65, not true black <50)
        lv_mem = fgu.extract_uniform_lab(mem_torso, None, floor_palette=mem_centers, floor_tols=mem_tols, is_pose=True)
        self.assertIsNotNone(lv_mem)
        self.assertGreater(float(lv_mem[0]), 110.0, f"Light/medium jersey collapsed via dark-floor shield: {lv_mem}")

    # -------------------------------------------------------------------------
    # 9. P1-5 GLR eff_scale under Commercial Gaps & P1-2 --only-pass-d Bitmask/presentFrames
    # -------------------------------------------------------------------------
    def test_09_glr_eff_scale_commercial_gaps_and_only_pass_d_flags(self):
        # P1-5: 4 Hz votes separated by large broadcast commercial gaps -> eff_scale must reflect
        # distinct-second occupancy (~0.25), NOT be inflated to 1.0 by wall-clock span!
        fps = 30.0
        tr_gap, sh_gap, tm_gap, tf_gap = _build_synthetic_period_tracks(
            [
                ("Q1", 400, 600, +1),   # 10-min commercial gap
                ("Q2", 400, 1200, +1),  # 20-min gap, NO swap!
            ],
            fps=fps,
            shot_dur_s=20.0,
            intra_gap_s=90.0,
            noise_flip_prob=0.10,
        )
        q3_gap, diag_gap = fgu.detect_halftime_q3_start_frame(tr_gap, sh_gap, tf_gap, fps, trusted_mask=tm_gap)
        self.assertEqual(q3_gap, -1, f"Commercial-gap single half false-triggered halftime: {diag_gap}")
        self.assertIn("eff_scale", diag_gap)
        self.assertLessEqual(
            diag_gap["eff_scale"], 0.35,
            f"P1-5 regression: commercial gaps inflated eff_scale to {diag_gap['eff_scale']} (expected ~0.25)",
        )

        # P1-2: load_existing_pass_bc_outputs must use presentFrames (not frameCount) and fl & 16 (not fl & 1)
        with tempfile.TemporaryDirectory() as td:
            cd = Path(td)
            fc = 10
            present = 3  # sparse BVTRK001 where presentFrames < frameCount!
            tA = b"WAS\x00\x00\x00\x00\x00"
            tB = b"DAL\x00\x00\x00\x00\x00"
            buf = bytearray(struct.pack("<8sIIIIfB3x8s8sI", b"BVTRK001", fc, present, 1280, 720, 60.0, 1, tA, tB, 3))
            # Frame 1: real visible on-court player -> fl = 1 | 2 = 3 (est_fl MUST be 0!)
            buf += struct.pack("<IfHHBBHffI", 1, 1 / 60.0, 1, 1, 3, 1, 0, 0.0, 1.0, 0)
            buf += struct.pack("<i9fBB2x", 101, 100.0, 200.0, 40.0, 120.0, 120.0, 320.0, 8.0, 7.0, 0.9, 1, 1 | 2)
            # Frame 2: short estimated bridge -> fl = 1 | 2 | 16 = 19 (est_fl MUST be 1!)
            buf += struct.pack("<IfHHBBHffI", 2, 2 / 60.0, 1, 1, 3, 1, 1, 0.0, 1.0, 0)
            buf += struct.pack("<i9fBB2x", 101, 102.0, 200.0, 40.0, 120.0, 122.0, 320.0, 8.2, 7.0, 0.85, 1, 1 | 2 | 16)
            # Frame 3: long estimated bridge (visible=0) -> fl = 2 | 16 = 18 (est_fl MUST be 1!)
            buf += struct.pack("<IfHHBBHffI", 3, 3 / 60.0, 1, 1, 3, 1, 2, 0.0, 1.0, 0)
            buf += struct.pack("<i9fBB2x", 101, 104.0, 200.0, 40.0, 120.0, 124.0, 320.0, 8.4, 7.0, 0.80, 1, 2 | 16)
            (cd / "tracks.bvbin").write_bytes(buf)

            ebuf = bytearray(struct.pack("<8sIIII", b"BVENT001", fc, 1, 0, 0))
            ebuf += struct.pack("<iiiB3x8s", 101, 1, 3, 1, b"23\x00\x00\x00\x00\x00\x00")
            (cd / "entities.bvbin").write_bytes(ebuf)

            trusted = np.zeros(fc, dtype=np.bool_)
            trusted[[1, 2, 3]] = True
            loaded = fgu.load_existing_pass_bc_outputs(cd, fc, trusted)
            self.assertIsNotNone(loaded, "Sparse presentFrames < frameCount failed to load")
            on_court, intervals, tot_f = loaded
            self.assertEqual(tot_f, 3)
            self.assertEqual(sorted(on_court.keys()), [1, 2, 3])
            # Tuple index 12 is est_fl: bit 4 (16), NOT bit 0 (1)!
            self.assertEqual(on_court[1][0][12], 0, "Real visible track (fl=3) was wrongly marked est_fl=1!")
            self.assertEqual(on_court[2][0][12], 1, "Short bridge track (fl=19) was wrongly marked est_fl=0!")
            self.assertEqual(on_court[3][0][12], 1, "Long bridge track (fl=18) was wrongly marked est_fl=0!")
            self.assertEqual(intervals, [(101, 1, 3, 1, "23")])

    # -------------------------------------------------------------------------
    # 10. DET/SAC Ball Contrast, Dark-vs-Dark Pass B Clustering & Cross-Team Dedup
    # -------------------------------------------------------------------------
    def test_10_det_sac_ball_contrast_and_dark_vs_dark_clustering_and_xdup(self):
        # 10a. DET dark floor Lab collision (floor cluster Lab=(71,152,136.5) vs leather ball Lab~(77,149,148))
        det_pal = np.array([[204.0, 146.0, 146.0], [71.0, 152.0, 136.5]], dtype=np.float32)
        det_tols = np.array([20.0, 20.0], dtype=np.float32)
        det_ball_rgb = (95, 62, 42)
        img_det = _make_textured_patch((205, 168, 128), h=120, w=120, seed=11)
        cv2.circle(img_det, (60, 60), 9, det_ball_rgb, -1)
        sc_det = fgu.ball_floor_contrast_score(img_det, 60, 60, 18, 18, floor_palette=det_pal, floor_tols=det_tols)
        self.assertGreaterEqual(sc_det, 0.45, f"DET dark floor cluster falsely zeroed leather ball: {sc_det:.3f}")

        # 10b. SAC cool/grey NBA Cup basketball (Lab=(84,146,136) -> RGB~(102,67,66), fails legacy g>=b+2!)
        sac_ball_lab = np.array([[[84, 146, 136]]], dtype=np.uint8)
        sac_ball_rgb = tuple(int(c) for c in cv2.cvtColor(sac_ball_lab, cv2.COLOR_LAB2RGB)[0, 0])
        sac_pal = np.array([[146.0, 136.0, 126.0], [176.0, 136.0, 126.0], [49.5, 139.0, 124.0]], dtype=np.float32)
        img_sac = _make_textured_patch((145, 137, 140), h=120, w=120, seed=12)
        cv2.circle(img_sac, (60, 60), 9, sac_ball_rgb, -1)
        wrm_sac = fgu.ball_warmth_rgb(img_sac, 60, 60, 18, 18)
        sc_sac = fgu.ball_floor_contrast_score(img_sac, 60, 60, 18, 18, floor_palette=sac_pal)
        self.assertGreaterEqual(wrm_sac, 0.80, f"SAC cool-lit basketball failed Lab-chroma warmth: {wrm_sac:.3f}")
        self.assertGreaterEqual(sc_sac, 0.50, f"SAC cool-lit basketball failed floor-contrast gate: {sc_sac:.3f}")

        # Neutral grey/blue/white/dark/green non-ball patches MUST remain 0.0!
        for non_ball_rgb in ((128, 128, 128), (145, 137, 140), (35, 92, 178), (240, 240, 240), (20, 22, 24), (10, 128, 70)):
            patch_nb = np.full((64, 64, 3), non_ball_rgb, dtype=np.uint8)
            self.assertEqual(
                fgu.ball_warmth_rgb(patch_nb, 32, 32, 18, 18), 0.0,
                f"Non-ball color {non_ball_rgb} falsely triggered ball_warmth_rgb!",
            )

        # 10c. Strong local annular surround bypasses floor_gate (ball held in front of blue jersey on orange court)
        ball_rgb = (162, 78, 36)
        pal_same_as_ball = _rgb_to_lab(ball_rgb).reshape(1, 3)  # exact ball Lab in floor palette!
        img_on_jersey = _make_textured_patch((25, 52, 122), h=120, w=120, seed=13)
        cv2.circle(img_on_jersey, (60, 60), 9, ball_rgb, -1)
        sc_jersey = fgu.ball_floor_contrast_score(img_on_jersey, 60, 60, 18, 18, floor_palette=pal_same_as_ball)
        self.assertGreaterEqual(sc_jersey, 0.70, f"Isolated ball on cool jersey failed local bypass: {sc_jersey:.3f}")
        # Uniform warm orange floor patch STILL blocked (local_gate == 0.0!)
        img_empty_orange = _make_textured_patch((206, 94, 42), h=120, w=120, seed=14)
        self.assertEqual(
            fgu.ball_floor_contrast_score(img_empty_orange, 60, 60, 18, 18, floor_palette=_rgb_to_lab((206, 94, 42)).reshape(1, 3)),
            0.0,
        )

        # 10d. Pass B dark-vs-dark chroma-tail clustering (MIA crimson vs DET royal blue with bright-red chest numbers)
        mia_torso = _make_jersey_patch(bg_rgb=(88, 22, 28), fg_rgb=(240, 240, 242), text="13", size=96)
        det_torso = _make_jersey_patch(bg_rgb=(22, 46, 118), fg_rgb=(210, 34, 38), text="28", size=96)
        lv_mia = fgu.extract_uniform_lab(mia_torso, None, is_pose=True)
        lv_det = fgu.extract_uniform_lab(det_torso, None, is_pose=True)
        self.assertIsNotNone(lv_mia)
        self.assertIsNotNone(lv_det)
        self.assertGreater(float(lv_mia[2] - lv_det[2]), 18.0, f"Dark-cloth p20(b) failed MIA vs DET separation: {lv_mia} vs {lv_det}")

        # Simulate strong court illumination spread on L (22..78) across dark-vs-dark samples
        rng = np.random.default_rng(77)
        mia_samples = [np.array([float(rng.uniform(25, 78)), float(rng.normal(160, 3)), float(rng.normal(141, 3))], dtype=np.float32) for _ in range(120)]
        det_samples = [np.array([float(rng.uniform(25, 78)), float(rng.normal(152, 3)), float(rng.normal(110, 4))], dtype=np.float32) for _ in range(120)]
        c0, c1 = fgu.cluster_team_labs_2means(mia_samples + det_samples)
        w_eff = fgu._effective_lab_cluster_weights(c0, c1)
        self.assertTrue(np.allclose(w_eff, fgu.DARK_VS_DARK_LAB_WEIGHTS), f"Expected dark-vs-dark weights, got {w_eff}")
        # Verify clustering separates MIA vs DET by chroma (>95% purity) instead of splitting on L!
        scores_mia = [fgu.team_margin_score(x, c0, c1) for x in mia_samples]
        scores_det = [fgu.team_margin_score(x, c0, c1) for x in det_samples]
        acc_norm = (sum(s >= 0 for s in scores_mia) + sum(s < 0 for s in scores_det)) / 240.0
        acc_swap = (sum(s < 0 for s in scores_mia) + sum(s >= 0 for s in scores_det)) / 240.0
        self.assertGreaterEqual(max(acc_norm, acc_swap), 0.95, f"Dark-vs-dark 2-means collapsed on L: acc={max(acc_norm, acc_swap):.3f}")

        # Light-vs-dark must retain standard LAB_CLUSTER_WEIGHTS
        w_std = fgu._effective_lab_cluster_weights(
            np.array([210.0, 128.0, 128.0], dtype=np.float32),
            np.array([45.0, 145.0, 110.0], dtype=np.float32),
        )
        self.assertTrue(np.allclose(w_std, fgu.LAB_CLUSTER_WEIGHTS))

        # 10e. Cross-team duplicate track suppression (DET seg=157/159 pattern: med_iou~0.70, med_dist=0.20m, similar length)
        fps = 60.0
        ft = {}
        for fi in range(100, 200):
            # Team 1 parent (100f) and Team 2 cross-team clone (85f overlapping, IoU~0.72, dist=0.20m) + distinct Team 2 (1.5m away)
            ft[fi] = [
                (159, 400.0, 200.0, 70.0, 160.0, 435.0, 360.0, 10.00, 7.50, 0.88, 1, 50, 0, 0.0),
                (201, 560.0, 200.0, 70.0, 160.0, 595.0, 360.0, 11.50, 7.50, 0.85, 2, 50, 0, 0.0),
            ]
            if fi < 185:
                ft[fi].append((157, 410.0, 202.0, 70.0, 160.0, 445.0, 362.0, 10.20, 7.50, 0.72, 2, 42, 0, 0.0))
        tmeta = {159: {"team": 1}, 157: {"team": 2}, 201: {"team": 2}}
        suppressed = fgu.suppress_cross_team_duplicate_tracks(ft, tmeta, fps=fps)
        self.assertEqual(suppressed, {157}, f"Cross-team duplicate tid=157 not suppressed: {suppressed}")
        self.assertEqual(set(tmeta.keys()), {159, 201})
        self.assertTrue(all(int(r[0]) != 157 for rows in ft.values() for r in rows))

    # -------------------------------------------------------------------------
    # 11. 3D Ball Tracker: Trailing-Arc Unanchored Rescue, 30fps Step 8 & Stage 3
    # -------------------------------------------------------------------------
    def test_11_ball_3d_trailing_arc_rescue_step8_30fps_and_stage3_alignment(self):
        fw, fh = 1280, 720
        size = np.array([fgu.COURT_L, fgu.COURT_W], dtype=np.float64)
        # Build realistic broadcast pinhole camera (exact same geometry as test_ball_3d_tracker)
        C = np.array([14.325, 28.5, 10.5], dtype=np.float64)
        target = np.array([14.325, 7.62, 0.0], dtype=np.float64)
        z_ax = target - C
        z_ax /= np.linalg.norm(z_ax)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_ax = np.cross(z_ax, up)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R = np.vstack([x_ax, y_ax, z_ax])
        K = np.array([[1500.0, 0.0, fw * 0.5], [0.0, 1500.0, fh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        P_mat = K @ np.hstack([R, (-R @ C).reshape(3, 1)])
        H = P_mat[:, [0, 1, 3]]
        H /= H[2, 2]
        cam = b3d.BallCamera(H, 1500.0, np.array([fw * 0.5, fh * 0.5], dtype=np.float64))

        def _player(tid, cx, cy, tm=1):
            foot = cam.project_3d(cx, cy, 0.0)
            head = cam.project_3d(cx, cy, 1.95)
            bh = max(40.0, float(foot[1] - head[1]))
            bw = 0.42 * bh
            return (tid, float(foot[0] - 0.5 * bw), float(foot[1] - bh), bw, bh,
                    float(foot[0]), float(foot[1]), float(cx), float(cy), 0.90, tm, 100, 0)

        # 11a. Unanchored trailing-arc rescue + Step 4b seam detach (0 teleports > 3.5m on df<=2)
        fps60 = 60.0
        fwd_h = {f: H for f in range(0, 110)}
        tracks = {}
        ball_raw = {}
        # Noisy prior carry at frames 10..28 on player at (19.0, 11.0), then clean trailing high jump-shot arc
        # at frames 30..82 (27 sampled frames, dur=0.87s) launched from (8.0, 7.5, 2.2) toward left rim (1.6, 7.62, 3.05)!
        x0, y0, z0 = 8.0, 7.5, 2.2
        dur_arc = 52.0 / fps60
        vx = (1.60 - x0) / dur_arc
        vy = (7.62 - y0) / dur_arc
        vz = (3.05 - z0 + 0.5 * b3d.GRAVITY_MPS2 * dur_arc * dur_arc) / dur_arc
        for f in range(0, 110):
            tracks[f] = [_player(1, 19.0, 11.0, 1), _player(2, 8.0, 7.5, 2)]
        for f in range(10, 29, 2):
            uv = cam.project_3d(19.0, 11.0, 1.15)
            ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.90, 0.70)]
        for f in range(30, 83, 2):
            t = (f - 30) / fps60
            uv = cam.project_3d(x0 + vx * t, y0 + vy * t, z0 + vz * t - 0.5 * b3d.GRAVITY_MPS2 * t * t)
            ball_raw[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.90, 0.70)]
        balls_arc, st_arc = b3d.solve_clip_balls([(0, 109)], ball_raw, fwd_h, tracks, fw, fh, fps60, fgu.COURT_L, fgu.COURT_W)
        arc_fs = {r[0] for r in balls_arc if r[0] >= 35}
        self.assertGreaterEqual(len(arc_fs), 40, f"Trailing high shot arc failed unanchored rescue: got {len(arc_fs)}f, stats={st_arc}")
        # Verify ZERO df <= 2 teleports > 3.5m across the detached seam!
        for r0, r1 in zip(balls_arc, balls_arc[1:]):
            if 1 <= (r1[0] - r0[0]) <= 2:
                jump = math.hypot(r1[1] - r0[1], r1[2] - r0[2])
                self.assertLessEqual(jump, 3.5, f"Teleport across rescued trailing arc seam: f={r0[0]}->{r1[0]} jump={jump:.2f}m")

        # 11b. Step 8 30fps scaling (SAC S11 lead: 15-frame carried lead @ 29.97fps must NOT be over-pruned!)
        fps30 = 29.97
        fwd_h30 = {f: H for f in range(0, 100)}
        tracks30 = {f: [_player(1, 6.0, 7.6, 1), _player(2, 16.0, 7.6, 2)] for f in range(0, 100)}
        ball_raw30 = {}
        for f in range(0, 15):  # 15-frame carried leading run (0.50s >= 0.45s = 13f)
            uv = cam.project_3d(6.0, 7.6, 1.15)
            ball_raw30[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.90, 0.70)]
        for f in range(30, 85):  # 55-frame main run 10m away (dt=0.50s, spd=20 m/s)
            uv = cam.project_3d(16.0, 7.6, 1.15)
            ball_raw30[f] = [(float(uv[0]), float(uv[1]), 14.0, 14.0, 0.90, 0.70)]
        balls30, _ = b3d.solve_clip_balls([(0, 99)], ball_raw30, fwd_h30, tracks30, fw, fh, fps30, fgu.COURT_L, fgu.COURT_W)
        lead30_fs = {r[0] for r in balls30 if r[0] < 15}
        self.assertEqual(len(lead30_fs), 15, f"30fps 15-frame carried lead was over-pruned by Step 8: kept {len(lead30_fs)}/15")

        # 11c. Stage 3 aligned gates: default prob_thr=0.50, Gate 6 off_max=1.35m, slow same-carrier 1.15..1.50 m/s
        def _make_s3_scene(speed_mps=2.2, prob_val=0.80, off_a_m=0.10, same_tid=True, mid_switch=False):
            fa, fb = 20, 70
            sp = {}
            tr = {}
            pr = {}
            car = {}
            zb = {}
            for f in range(fa, fb + 1):
                x = 10.0 + speed_mps * ((f - fa) / fps60)
                y = 7.6
                tid_act = 10 if (not mid_switch or f < 45) else 11
                tr[f] = [_player(tid_act, x, y, 1), _player(20, x + 3.0, y - 2.0, 2)]
                pr[f] = {tid_act: prob_val, 20: 1.0 - prob_val}
            pa = np.array([10.0 + off_a_m, 7.6], dtype=np.float64)
            pb = np.array([10.0 + speed_mps * ((fb - fa) / fps60), 7.6], dtype=np.float64)
            uva = cam.project_3d(pa[0], pa[1], 1.15)
            uvb = cam.project_3d(pb[0], pb[1], 1.15)
            sp[fa] = (pa, False, float(uva[0]), float(uva[1]), 0.85)
            sp[fb] = (pb, False, float(uvb[0]), float(uvb[1]), 0.85)
            car[fa] = 10 if same_tid else None
            car[fb] = (10 if not mid_switch else 11) if same_tid else None
            zb[fa] = zb[fb] = 1.15
            return sp, set(), car, zb, tr, pr, fa, fb

        # Default prob_thr=0.50 accepts P=0.54, rejects P=0.45
        sp1, bal1, car1, zb1, tr1, pr1, fa, fb = _make_s3_scene(prob_val=0.54)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp1, bal1, car1, zb1, tr1, pr1, lambda _f: cam, fw, fh, fps60, size), fb - fa - 1)
        sp2, bal2, car2, zb2, tr2, pr2, _, _ = _make_s3_scene(prob_val=0.45)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp2, bal2, car2, zb2, tr2, pr2, lambda _f: cam, fw, fh, fps60, size), 0)

        # Gate 6 off_max=1.35m accepts 1.24m (MEM S09) and rejects 1.50m
        sp3, bal3, car3, zb3, tr3, pr3, _, _ = _make_s3_scene(off_a_m=1.24, prob_val=0.92)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp3, bal3, car3, zb3, tr3, pr3, lambda _f: cam, fw, fh, fps60, size), fb - fa - 1)
        sp4, bal4, car4, zb4, tr4, pr4, _, _ = _make_s3_scene(off_a_m=1.50, prob_val=0.92)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp4, bal4, car4, zb4, tr4, pr4, lambda _f: cam, fw, fh, fps60, size), 0)

        # Same-carrier slow-set exemption (1.31 m/s): fills ONLY when epA==epB==single_tid & minP>=0.70!
        sp5, bal5, car5, zb5, tr5, pr5, _, _ = _make_s3_scene(speed_mps=1.31, prob_val=0.78, same_tid=True, mid_switch=False)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp5, bal5, car5, zb5, tr5, pr5, lambda _f: cam, fw, fh, fps60, size), fb - fa - 1)
        # Rejects slow-set if minP < 0.70
        sp6, bal6, car6, zb6, tr6, pr6, _, _ = _make_s3_scene(speed_mps=1.31, prob_val=0.62, same_tid=True, mid_switch=False)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp6, bal6, car6, zb6, tr6, pr6, lambda _f: cam, fw, fh, fps60, size), 0)
        # Rejects slow-set if carrier switches mid-gap
        sp7, bal7, car7, zb7, tr7, pr7, _, _ = _make_s3_scene(speed_mps=1.31, prob_val=0.92, same_tid=True, mid_switch=True)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp7, bal7, car7, zb7, tr7, pr7, lambda _f: cam, fw, fh, fps60, size), 0)
        # Rejects dead-ball speed < 1.15 m/s even with same carrier & P=0.99
        sp8, bal8, car8, zb8, tr8, pr8, _, _ = _make_s3_scene(speed_mps=0.91, prob_val=0.99, same_tid=True, mid_switch=False)
        self.assertEqual(b3d._fill_post_stage1_possession_gaps(sp8, bal8, car8, zb8, tr8, pr8, lambda _f: cam, fw, fh, fps60, size), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
