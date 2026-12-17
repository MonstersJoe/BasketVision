"""Synthetic unit tests for Pass C v4 (`tools/nba_rosters.py` & `tools/jersey_specialist_v4.py`).

Covers:
  (a) Crossing ID-switch splitting + long-track (>12 s) chunking + transient-graze immunity
  (b) Wood-floor (maple & per-game empirical), flat-blank, and occlusion crop rejection +
      end-to-end shard quality gating + sharpness uncertainty calibration + v4 ONNX tensor contract
  (c) Within-team shrinkage-whitened DINOv2 + anatomical body parts + 3D pinhole height +
      online Multi-Class Ridge specialist fitting, outlier pruning & 2-round EM recovery
  (d) Non-overlapping same-shot multi-fragment assignment + 4-to-5 & 3-to-5 lineup closure
  (e) Interval trimming (30 s vs 1.5 s overlap -> retains >= 28 s, strictly 0 same-frame dups)
  (f) Soft NBA roster prior `auto` vs `off` (including admitting strong unlisted players)
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import tempfile
import time

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from jersey_v3_model import JERSEY_SIZE, LABELS, LABEL_TO_IDX
from nba_rosters import NBA_ROSTERS_2024_25, canonicalize_jersey, get_soft_roster_prior
from nba_teams import NBA_CODES
import jersey_specialist_v4 as jv4


def _make_prob_vec(num: str | None, top_p: float = 0.90, p_blank: float = 0.03) -> np.ndarray:
    """Create a synthetic calibrated probability vector over jersey_v3_model.LABELS."""
    p = np.full(len(LABELS), 1e-4, dtype=np.float64)
    p[0] = p_blank
    if num is not None and num in LABEL_TO_IDX:
        li = LABEL_TO_IDX[num]
        p[li] = top_p
        rem = max(0.0, 1.0 - p_blank - top_p)
        others = [i for i in range(1, len(LABELS)) if i != li]
        p[others] = rem / max(1, len(others))
    else:
        rem = max(0.0, 1.0 - p_blank)
        p[1:] = rem / (len(LABELS) - 1)
    p /= float(p.sum())
    return p


def _make_sharp_jersey_crop(digit_text: str = "13", bg_rgb=(225, 228, 232), fg_rgb=(20, 35, 95)) -> np.ndarray:
    """Render a crisp 96x96 synthetic RGB jersey torso crop."""
    img = np.zeros((JERSEY_SIZE, JERSEY_SIZE, 3), dtype=np.uint8)
    img[:, :] = bg_rgb
    cv2.putText(img, digit_text, (16, 68), cv2.FONT_HERSHEY_DUPLEX, 1.8, fg_rgb, 4, cv2.LINE_AA)
    return img


def _make_wood_floor_crop(rgb=(197, 157, 112)) -> np.ndarray:
    """Render a synthetic 96x96 court floor patch with faint plank lines."""
    rng = np.random.default_rng(7)
    img = np.zeros((JERSEY_SIZE, JERSEY_SIZE, 3), dtype=np.uint8)
    img[:, :] = rgb
    noise = rng.integers(-6, 7, size=(JERSEY_SIZE, JERSEY_SIZE, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for y in range(12, JERSEY_SIZE, 16):
        img[y, :] = np.clip(img[y, :].astype(np.int16) - 10, 0, 255).astype(np.uint8)
    return img


def _make_synthetic_body_crop(
    shoe_rgb=(235, 40, 140),
    shin_l_rgb=(30, 30, 35),
    shin_r_rgb=(175, 130, 100),
    arm_l_rgb=(235, 235, 240),
    arm_r_rgb=(175, 130, 100),
    headband=False,
    floor_rgb=(197, 157, 112),
) -> np.ndarray:
    """Render a synthetic 196x98 RGB full-body crop with distinct anatomical cues."""
    img = np.zeros((196, 98, 3), dtype=np.uint8)
    img[:, :] = floor_rgb
    # Head [2:28, 28:70]
    img[2:15, 32:66] = (25, 22, 20)
    if headband:
        img[10:15, 30:68] = (235, 235, 238)
    img[15:28, 34:64] = (180, 135, 105)
    # Torso [30:96, 30:68]
    img[30:96, 30:68] = (225, 228, 232)
    # Arms [36:96, 10:30] & [36:96, 68:88]
    img[36:96, 10:30] = arm_l_rgb
    img[36:96, 68:88] = arm_r_rgb
    # Shorts [96:124, 24:74]
    img[96:124, 24:74] = (220, 224, 228)
    # Shins [120:166, 20:49] & [120:166, 49:78]
    img[120:166, 24:46] = shin_l_rgb
    img[120:166, 52:74] = shin_r_rgb
    # Shoes [166:194, 16:82]
    img[170:190, 20:44] = shoe_rgb
    img[170:190, 54:78] = shoe_rgb
    return img


# =============================================================================
# Test (a): Crossing ID-Switch Splitting + Long-Track Splitting
# =============================================================================

def test_crossing_id_switch_splitting():
    fps = 30.0
    frame_tracks = {}
    # Two same-team players (tid=1, tid=2) run f=0..360 and cross around f=176..184 (9 frames)
    # Plus a 3rd same-team long track (tid=3) running 30 s (f=0..900) far away with NO crossing
    # Plus a 4th same-team track (tid=4) that only grazes tid=3 for 1 single frame (must NOT split!)
    for fi in range(0, 901):
        recs = []
        if fi <= 360:
            # tid 1 moves left->right across x=10m at y=7m; tid 2 moves right->left
            t = (fi - 180) / 30.0
            cx1, cy1 = 10.0 + 2.5 * t, 7.0
            cx2, cy2 = 10.0 - 2.5 * t, 7.05
            bx1 = 500.0 + 40.0 * t
            bx2 = 500.0 - 40.0 * t
            recs.append((1, bx1, 200.0, 48.0, 120.0, bx1 + 24.0, 320.0, cx1, cy1, 0.9, 1, 361, 0))
            recs.append((2, bx2, 200.0, 48.0, 120.0, bx2 + 24.0, 320.0, cx2, cy2, 0.9, 1, 361, 0))
        # tid 3 far away on right wing
        recs.append((3, 950.0, 220.0, 46.0, 118.0, 973.0, 338.0, 22.0, 10.0, 0.9, 1, 901, 0))
        # tid 4 only briefly touches tid 3 on a single frame fi==150 (1 sample < min_crossing_samples=2)
        if fi <= 300:
            cx4 = 22.2 if fi == 150 else 25.0
            bx4 = 955.0 if fi == 150 else 1080.0
            recs.append((4, bx4, 220.0, 46.0, 118.0, bx4 + 23.0, 338.0, cx4, 10.0, 0.9, 1, 301, 0))
        frame_tracks[fi] = recs

    all_track_meta = {
        1: {"id": 1, "team": 1, "first": 0, "last": 360, "n_obs": 361,
            "crop_refs": [(0, i, 1, i * 10) for i in range(36)]},
        2: {"id": 2, "team": 1, "first": 0, "last": 360, "n_obs": 361,
            "crop_refs": [(0, 100 + i, 1, i * 10) for i in range(36)]},
        3: {"id": 3, "team": 1, "first": 0, "last": 900, "n_obs": 901,
            "crop_refs": [(0, 200 + i, 1, i * 15) for i in range(60)]},
        4: {"id": 4, "team": 1, "first": 0, "last": 300, "n_obs": 301,
            "crop_refs": [(0, 300 + i, 1, i * 10) for i in range(30)]},
    }
    segs = jv4.split_tracks_into_segments(all_track_meta, frame_tracks, [[0, 900]], fps=fps)

    s1 = [s for s in segs if s.tid == 1]
    s2 = [s for s in segs if s.tid == 2]
    s3 = [s for s in segs if s.tid == 3]
    s4 = [s for s in segs if s.tid == 4]

    assert len(s1) == 2, f"Expected tid=1 split into 2 segments at crossing, got {len(s1)}"
    assert len(s2) == 2, f"Expected tid=2 split into 2 segments at crossing, got {len(s2)}"
    assert 170 <= s1[0].last <= 190 and s1[1].first == s1[0].last + 1, f"Bad tid=1 split bounds: {s1[0].last}, {s1[1].first}"
    assert s1[1].split_reason == "crossing"
    # Verify crops are strictly partitioned without mixing across the crossing
    assert all(r[3] <= s1[0].last for r in s1[0].crop_refs) and len(s1[0].crop_refs) > 10
    assert all(r[3] >= s1[1].first for r in s1[1].crop_refs) and len(s1[1].crop_refs) > 10
    # Verify 30 s long track (tid=3) is subdivided into <= 12 s non-overlapping chunks
    assert len(s3) >= 3, f"Expected 30s track subdivided into >=3 chunks, got {len(s3)}"
    for k in range(len(s3) - 1):
        assert s3[k].last < s3[k + 1].first, "Long-track segments must not overlap"
        assert (s3[k].last - s3[k].first + 1) <= int(12.5 * fps), "Chunk exceeded 12 s cap"
    # Verify 1-frame graze on tid=4 did NOT cause a false crossing split
    assert len(s4) == 1, f"1-frame graze should not split tid=4, got {len(s4)}"
    print("PASS [a] crossing ID-switch & long-track splitting")


# =============================================================================
# Test (b): Wood-Floor / Occlusion Crop Rejection & Uncertainty Calibration
# =============================================================================

def test_crop_quality_gating_and_rejection():
    sharp_crop = _make_sharp_jersey_crop("13")
    blur_crop = cv2.GaussianBlur(sharp_crop, (15, 15), 4.0)
    wood_maple = _make_wood_floor_crop((197, 157, 112))
    wood_dallas = _make_wood_floor_crop((139, 110, 117))
    flat_blank = np.full((JERSEY_SIZE, JERSEY_SIZE, 3), 120, dtype=np.uint8)

    dallas_floor_lab = cv2.cvtColor(np.array([[[139, 110, 117]]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    white_team_lab = np.array([220.0, 128.0, 128.0], dtype=np.float32)
    navy_opp_lab = np.array([45.0, 132.0, 112.0], dtype=np.float32)

    m_sharp = jv4.score_torso_crop(sharp_crop, max_other_iou=0.0, is_pose=1, bh=140.0, team_lab=white_team_lab, opp_lab=navy_opp_lab, floor_lab=dallas_floor_lab)
    m_occ = jv4.score_torso_crop(sharp_crop, max_other_iou=0.42, is_pose=1, bh=140.0, team_lab=white_team_lab, opp_lab=navy_opp_lab, floor_lab=dallas_floor_lab)
    m_maple = jv4.score_torso_crop(wood_maple, max_other_iou=0.0, is_pose=1, bh=140.0, team_lab=white_team_lab)
    m_dallas = jv4.score_torso_crop(wood_dallas, max_other_iou=0.0, is_pose=1, bh=140.0, team_lab=white_team_lab, floor_lab=dallas_floor_lab, floor_tol=20.0)
    m_blank = jv4.score_torso_crop(flat_blank, max_other_iou=0.0, is_pose=1, bh=140.0, team_lab=white_team_lab)
    m_blur = jv4.score_torso_crop(blur_crop, max_other_iou=0.0, is_pose=1, bh=140.0, team_lab=white_team_lab)

    assert not m_sharp["rejected"] and m_sharp["unoccluded"]
    assert m_sharp["score"] > 10.0 * m_occ["score"], f"Occluded crop not heavily penalized: {m_sharp['score']} vs {m_occ['score']}"
    assert m_maple["rejected"] and m_maple["wood_frac"] >= 0.45, f"Maple floor not rejected: {m_maple}"
    assert m_dallas["rejected"] and m_dallas["wood_frac"] >= 0.45, f"Empirical Dallas floor not rejected: {m_dallas}"
    assert m_blank["rejected"], f"Flat blank patch not rejected: {m_blank}"
    assert m_sharp["score"] > m_blur["score"] * 1.4, "Sharp jersey must outrank heavily blurred crop"

    # Sharpness & TTA-inconsistency uncertainty calibration
    p_overconf_sharp = np.stack([_make_prob_vec("13", 0.90, 0.01) for _ in range(3)], axis=0)
    p_cal_sharp, leg_sharp = jv4.calibrate_segment_probs(p_overconf_sharp, [m_sharp, m_sharp, m_sharp])
    # Blurry inconsistent TTA passes should NOT emit fake 0.60+ confidence
    p_inconsistent = np.stack([
        _make_prob_vec("21", 0.65, 0.01),
        _make_prob_vec("25", 0.62, 0.01),
        _make_prob_vec("26", 0.60, 0.01),
    ], axis=0)
    p_cal_blur, leg_blur = jv4.calibrate_segment_probs(p_inconsistent, [m_blur])
    assert p_cal_sharp[LABEL_TO_IDX["13"]] >= 0.80 and leg_sharp >= 0.85
    assert p_cal_blur[0] >= 0.45 and float(np.max(p_cal_blur[1:])) < 0.35 and leg_blur < 0.55, (
        f"Blurry inconsistent crops remained overconfident: p_blank={p_cal_blur[0]:.3f}, max={np.max(p_cal_blur[1:]):.3f}"
    )

    # Verify v4 ONNX input tensor contract [K, 6, 96, 96] float32
    v4_t = jv4.build_v4_onnx_tensor([sharp_crop, blur_crop], invert_luma=True)
    assert v4_t.shape == (2, 6, 96, 96) and v4_t.dtype == np.float32 and np.all(np.isfinite(v4_t))

    # End-to-end shard test for select_quality_crops (evaluates ALL crop_refs, rejects floor)
    with tempfile.TemporaryDirectory() as tmpd:
        sh_dir = Path(tmpd)
        torsos_raw, bodies_raw = [], []
        body_ok = _make_synthetic_body_crop()
        # Put 20 wood-floor crops + 4 crisp crops in the middle + 6 occluded crops
        crop_imgs = [wood_maple] * 10 + [sharp_crop] * 4 + [wood_maple] * 10 + [sharp_crop] * 6
        for im in crop_imgs:
            _, et = cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
            _, eb = cv2.imencode(".jpg", body_ok[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
            torsos_raw.append(et.tobytes())
            bodies_raw.append(eb.tobytes())
        with open(sh_dir / "shard_0000.pkl", "wb") as f:
            pickle.dump({"torsos": torsos_raw, "bodies": bodies_raw}, f)

        seg = jv4.Segment(
            seg_id=0, tid=1, shot_idx=0, team=1, first=0, last=290,
            crop_refs=[(0, i, 1, i * 10) for i in range(len(crop_imgs))],
        )
        frame_tracks = {}
        for i in range(len(crop_imgs)):
            fi = i * 10
            recs = [(1, 300.0, 200.0, 50.0, 140.0, 325.0, 340.0, 10.0, 7.0, 0.9, 1, 30, 0)]
            if i >= 24:
                # Heavy occluder on indices 24..29
                recs.append((2, 305.0, 202.0, 50.0, 140.0, 330.0, 342.0, 10.1, 7.0, 0.9, 2, 30, 0))
            frame_tracks[fi] = recs

        t_map, b_map, m_map, _, _ = jv4.select_quality_crops(
            [seg], sh_dir, frame_tracks, white_team_lab, navy_opp_lab, max_torsos=16, max_bodies=10
        )
        assert len(t_map[0]) == 10, f"Expected all 20 floor crops rejected leaving 10 valid crops, got {len(t_map[0])}"
        assert all(not m["rejected"] for m in m_map[0])
        # Top-4 selected must be the 4 unoccluded sharp crops (indices 10..13 -> frames 100..130)
        top4_frames = {m["fi"] for m in m_map[0][:4]}
        assert top4_frames == {100, 110, 120, 130}, f"Top-4 should be unoccluded sharp crops, got {top4_frames}"
        assert len(b_map[0]) == 4, f"Expected 4 clean unoccluded bodies selected first, got {len(b_map[0])}"
    print("PASS [b] wood-floor/occlusion rejection, calibration & v4 ONNX contract")


# =============================================================================
# Test (c): Whitened DINOv2 + Multi-Cue Ridge Specialist Fitting & EM Recovery
# =============================================================================

def test_whitened_multicue_specialist_and_em():
    rng = np.random.default_rng(1234)
    # 1. Verify anatomical body part descriptors distinguish shoe color & L/R asymmetry
    body_a = _make_synthetic_body_crop(shoe_rgb=(245, 30, 145), shin_l_rgb=(25, 25, 30), shin_r_rgb=(175, 130, 100), headband=True)
    body_b = _make_synthetic_body_crop(shoe_rgb=(25, 25, 30), shin_l_rgb=(175, 130, 100), shin_r_rgb=(240, 240, 245), headband=False)
    pa = jv4.extract_body_part_descriptors(body_a)
    pb = jv4.extract_body_part_descriptors(body_b)
    assert pa["shoe"].shape == (24,) and pa["shin"].shape == (24,) and pa["arm"].shape == (20,) and pa["head"].shape == (8,)
    assert float(np.linalg.norm(pa["shoe"] - pb["shoe"])) > 0.5, "Pink vs black shoes must separate cleanly"
    assert float(np.linalg.norm(pa["shin"] - pb["shin"])) > 0.5, "L/R tights asymmetry must separate cleanly"
    assert pa["head"][5] > pb["head"][5] + 0.5, "White headband feature must fire on headband player"

    # 2. Verify 3D pinhole standing height via BallCamera (1.88 m guard vs 2.12 m center)
    fw, fh = 1280, 720
    focal = 1500.0
    K = np.array([[focal, 0.0, fw * 0.5], [0.0, focal, fh * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera placed at (14.325, -18.0, 10.0) looking toward court center (14.325, 7.62, 0.0)
    cam_pos = np.array([14.325, -18.0, 10.0], dtype=np.float64)
    target = np.array([14.325, 7.62, 0.0], dtype=np.float64)
    z_ax = target - cam_pos
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0]))
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    R = np.vstack([x_ax, y_ax, z_ax])
    t = -R @ cam_pos
    P = K @ np.hstack([R, t[:, None]])
    # Floor homography z=0: columns 0, 1, 3 of P
    H_floor = np.column_stack([P[:, 0], P[:, 1], P[:, 3]])
    fwd_h_map = {fi: H_floor for fi in range(20)}

    def _proj(x, y, z):
        v = P @ np.array([x, y, z, 1.0])
        return v[:2] / v[2]

    for true_h in (1.88, 2.12):
        p_foot = _proj(14.0, 7.5, 0.0)
        p_head = _proj(14.0, 7.5, true_h)
        bh = float(p_foot[1] - p_head[1])
        bw = 0.35 * bh
        bx = float(p_foot[0] - 0.5 * bw)
        by = float(p_head[1])
        obs = [(fi, bx, by, bw, bh, float(p_foot[0]), float(p_foot[1]), 14.0, 7.5, 0.95, 0) for fi in range(10)]
        seg_h = jv4.Segment(seg_id=0, tid=1, shot_idx=0, team=1, first=0, last=9, obs_list=obs)
        boxes_f = {fi: {1: (bx, by, bw, bh)} for fi in range(10)}
        est_h, ok_h = jv4.estimate_segment_height_m(seg_h, fwd_h_map, boxes_f, {0: focal}, fw, fh)
        assert ok_h and abs(est_h - true_h) <= 0.05, f"3D height error too large: est={est_h:.3f} vs true={true_h:.3f}"

    # 3. Simulate 8 players across 6 shots with compressed raw team-centered DINOv2 (~0.16 same-player cosine!)
    roster_true = ["0", "4", "8", "13", "17", "18", "20", "33"]
    n_players = len(roster_true)
    # Shared team uniform background + small per-player identity signal (mimics real 0.14 vs 0.01 DINOv2!)
    shared_bg = rng.normal(0.0, 1.0, size=(6, 64)).astype(np.float32)
    player_dino = {p: rng.normal(0.0, 1.0, size=(6, 64)).astype(np.float32) for p in roster_true}
    player_parts = {
        p: {
            "shoe": rng.normal(0.0, 1.0, size=(24,)).astype(np.float32),
            "shin": rng.normal(0.0, 1.0, size=(24,)).astype(np.float32),
            "arm": rng.normal(0.0, 1.0, size=(20,)).astype(np.float32),
            "head": rng.normal(0.0, 1.0, size=(8,)).astype(np.float32),
        }
        for p in roster_true
    }
    player_heights = {p: 1.86 + 0.04 * i for i, p in enumerate(roster_true)}
    player_torso = {p: rng.normal(0.0, 1.0, size=(64,)).astype(np.float32) for p in roster_true}

    segments = []
    probs_by_seg = {}
    ocr_by_seg = {}
    raw_dino, raw_parts, raw_heights, raw_torso = {}, {}, {}, {}
    true_label_by_seg = {}
    heldout_sids = []

    sid = 0
    for shot_idx in range(6):
        s_start = shot_idx * 1000
        # Pick 5 players per shot in rotating fashion so every player appears in >= 3 shots
        active5 = [roster_true[(shot_idx * 2 + k) % n_players] for k in range(5)]
        for k, num in enumerate(active5):
            seg = jv4.Segment(
                seg_id=sid, tid=100 + sid, shot_idx=shot_idx, team=1,
                first=s_start + 10, last=s_start + 500,
            )
            segments.append(seg)
            true_label_by_seg[sid] = num

            # Compressed DINOv2: strong shared jersey/background + moderate pose noise + small player signal
            vec = (
                2.5 * shared_bg
                + 0.42 * player_dino[num]
                + 0.75 * rng.normal(0.0, 1.0, size=(6, 64)).astype(np.float32)
            )
            vec /= np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-8)
            raw_dino[sid] = vec
            raw_parts[sid] = {
                pk: (player_parts[num][pk] + 0.35 * rng.normal(0.0, 1.0, size=player_parts[num][pk].shape)).astype(np.float32)
                for pk in jv4.PART_KEYS
            }
            raw_heights[sid] = (player_heights[num] + float(rng.normal(0.0, 0.02)), True)
            raw_torso[sid] = (player_torso[num] + 0.35 * rng.normal(0.0, 1.0, size=(64,))).astype(np.float32)

            # First 3 shots provide clean OCR anchors; shots 3..5 are blurry/back-to-camera (held-out!)
            if shot_idx < 3:
                probs_by_seg[sid] = _make_prob_vec(num, top_p=0.88, p_blank=0.04)
            else:
                probs_by_seg[sid] = _make_prob_vec(None, top_p=0.0, p_blank=0.85)
                heldout_sids.append(sid)
            sid += 1

    # Inject 1 corrupted misread anchor (true player #33 mislabeled as #13 in shot 0, non-overlapping)
    bad_sid = sid
    segments.append(jv4.Segment(seg_id=bad_sid, tid=999, shot_idx=0, team=1, first=600, last=850))
    vec_bad = 2.5 * shared_bg + 0.42 * player_dino["33"] + 0.40 * rng.normal(0.0, 1.0, size=(6, 64)).astype(np.float32)
    raw_dino[bad_sid] = vec_bad / np.maximum(np.linalg.norm(vec_bad, axis=-1, keepdims=True), 1e-8)
    raw_parts[bad_sid] = {pk: player_parts["33"][pk].copy() for pk in jv4.PART_KEYS}
    raw_heights[bad_sid] = (player_heights["33"], True)
    raw_torso[bad_sid] = player_torso["33"].copy()
    probs_by_seg[bad_sid] = _make_prob_vec("13", top_p=0.68, p_blank=0.10)  # misread!

    feat_bundle = jv4.whiten_team_features(segments, raw_dino, raw_parts, raw_heights, raw_torso)

    # Confirm shrinkage whitening improves same-vs-diff contrast dramatically over raw centered cosine
    same_raw, diff_raw, same_w, diff_w = [], [], [], []
    eval_sids = list(true_label_by_seg.keys())
    for i in range(len(eval_sids)):
        for j in range(i + 1, len(eval_sids)):
            a, b = eval_sids[i], eval_sids[j]
            sr = float(np.dot(feat_bundle["dino_centered"][a], feat_bundle["dino_centered"][b]))
            sw = float(np.dot(feat_bundle["phi"][a], feat_bundle["phi"][b]))
            if true_label_by_seg[a] == true_label_by_seg[b]:
                same_raw.append(sr)
                same_w.append(sw)
            else:
                diff_raw.append(sr)
                diff_w.append(sw)
    assert np.mean(same_w) - np.mean(diff_w) > np.mean(same_raw) - np.mean(diff_raw), (
        f"Multi-cue whitened separation did not beat raw DINOv2: "
        f"whitened={np.mean(same_w):.3f}-{np.mean(diff_w):.3f} vs raw={np.mean(same_raw):.3f}-{np.mean(diff_raw):.3f}"
    )

    t0 = time.perf_counter()
    spec = jv4.PerGamePlayerSpecialist(team_id=1, team_code="WAS", roster_prior_mode="auto")
    summary = spec.fit_em(segments, probs_by_seg, ocr_by_seg, feat_bundle, n_shots=6, fps=60.0, n_rounds=2)
    fit_s = time.perf_counter() - t0
    assert fit_s < 0.5, f"Specialist fit exceeded 0.5 s budget: {fit_s:.3f}s"
    assert set(summary["roster"]) == set(roster_true), f"Missed roster members: {summary['roster']}"
    assert summary["em_promoted"] >= 8, f"Expected EM to promote blurry segments, got {summary['em_promoted']}"

    hits = 0
    for hsid in heldout_sids:
        pr, _ = spec.predict_probs(hsid, feat_bundle)
        pred = max(pr.items(), key=lambda x: x[1])[0]
        if pred == true_label_by_seg[hsid]:
            hits += 1
    acc = hits / max(1, len(heldout_sids))
    assert acc >= 0.90, f"Held-out blurry recovery accuracy too low: {hits}/{len(heldout_sids)} ({100*acc:.1f}%)"
    print(f"PASS [c] whitened multi-cue Ridge specialist & 2-round EM (held-out acc={hits}/{len(heldout_sids)}, fit={fit_s*1000:.1f}ms)")


# =============================================================================
# Test (d): Non-Overlapping Multi-Fragment Shot Assignment + 4-to-5 & 3-to-5 Closure
# =============================================================================

def test_nonoverlapping_shot_and_lineup_closure():
    rng = np.random.default_rng(77)
    fps = 60.0
    lineup5 = ["0", "8", "13", "20", "33"]
    # Build distinct multi-cue feature prototypes per player
    base_proto = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in lineup5}
    part_proto = {p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
                      for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))} for p in lineup5}

    shots = [[0, 3300], [3600, 4600], [6100, 7100]]  # Shot 0->1 gap 5s, Shot 1->2 gap 25s
    segments = []
    probs_by_seg = {}
    raw_dino, raw_parts, raw_heights, raw_torso = {}, {}, {}, {}

    def _add_seg(tid, si, f0, f1, true_p, ocr_p: float | None, add_feats: bool = True):
        sid = len(segments)
        segments.append(jv4.Segment(seg_id=sid, tid=tid, shot_idx=si, team=1, first=f0, last=f1))
        if ocr_p is not None:
            probs_by_seg[sid] = _make_prob_vec(true_p, top_p=ocr_p, p_blank=max(0.02, 0.95 - ocr_p))
        else:
            probs_by_seg[sid] = _make_prob_vec(None, top_p=0.0, p_blank=0.92)
        if add_feats:
            v = base_proto[true_p] + 0.20 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
            raw_dino[sid] = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
            raw_parts[sid] = {pk: (part_proto[true_p][pk] + 0.15 * rng.normal(0.0, 1.0, size=part_proto[true_p][pk].shape)).astype(np.float32) for pk in jv4.PART_KEYS}
            raw_heights[sid] = (1.92 + 0.04 * lineup5.index(true_p), True)
            raw_torso[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
        return sid

    # Shot 0 (55 s): 4 players span entire shot; player #13 appears as TWO NON-OVERLAPPING segments!
    for k, num in enumerate(["0", "8", "20", "33"]):
        _add_seg(10 + k, 0, 0, 3250, num, 0.90)
    s13_a = _add_seg(20, 0, 0, 1500, "13", 0.88)
    s13_b = _add_seg(21, 0, 1600, 3250, "13", 0.86)

    # Shot 1 (5 s gap): 4 known + 1 unlabeled player (#33) with NO crops/features -> tests 4-to-5 closure!
    for k, num in enumerate(["0", "8", "13", "20"]):
        _add_seg(30 + k, 1, 3600, 4550, num, 0.88)
    s_close45 = _add_seg(39, 1, 3600, 4550, "33", None, add_feats=False)

    # Shot 2 (25 s gap > 15 s Pass-2 continuity, <= 45 s closure): 3 known + 2 unlabeled players (#20, #33)
    # Give them moderately weak specialist predictions (ps ~ 0.34 vs 0.24) below Pass-2 threshold so 3-to-5 closure MUST fire!
    for k, num in enumerate(["0", "8", "13"]):
        _add_seg(40 + k, 2, 6100, 7050, num, 0.88)
    s_c35_a = _add_seg(48, 2, 6100, 7050, "20", None, add_feats=False)
    s_c35_b = _add_seg(49, 2, 6100, 7050, "33", None, add_feats=False)

    feat_bundle = jv4.whiten_team_features(segments, raw_dino, raw_parts, raw_heights, raw_torso)
    spec = jv4.PerGamePlayerSpecialist(team_id=1, team_code="WAS", roster_prior_mode="auto")
    spec.fit_em(segments, probs_by_seg, {}, feat_bundle, n_shots=3, fps=fps, n_rounds=2)

    # Inject mild specialist features for s_c35_a / s_c35_b (below direct Pass-2 threshold 0.42, enough to break 3-to-5 symmetry)
    class _WeakSpecProxy:
        def __init__(self, base_spec):
            self._base = base_spec
            self.active_roster = base_spec.active_roster
            self.soft_prior = base_spec.soft_prior

        def predict_probs(self, sid, fb):
            if sid == s_c35_a:
                return {"0": 0.14, "8": 0.14, "13": 0.14, "20": 0.34, "33": 0.24}, {"0": 0.0, "8": 0.0, "13": 0.0, "20": 0.10, "33": 0.05}
            if sid == s_c35_b:
                return {"0": 0.14, "8": 0.14, "13": 0.14, "20": 0.22, "33": 0.36}, {"0": 0.0, "8": 0.0, "13": 0.0, "20": 0.04, "33": 0.10}
            return self._base.predict_probs(sid, fb)

    intervals, stats = jv4.solve_game_identities_and_trim(
        segments, probs_by_seg, {}, {1: _WeakSpecProxy(spec)}, feat_bundle, shots, fps, {1: spec.soft_prior}
    )
    by_tid = {tid: j for tid, _, _, _, j in intervals}

    assert by_tid.get(20) == "13" and by_tid.get(21) == "13", (
        f"Both non-overlapping #13 fragments must receive '13': tid20={by_tid.get(20)}, tid21={by_tid.get(21)}"
    )
    assert by_tid.get(39) == "33", f"4-to-5 closure failed on tid=39: got {by_tid.get(39)}"
    assert by_tid.get(48) == "20" and by_tid.get(49) == "33", (
        f"3-to-5 closure failed: tid48={by_tid.get(48)}, tid49={by_tid.get(49)}"
    )
    assert stats["closure_added"] >= 3, f"Expected both 4-to-5 (1) and 3-to-5 (2) closures to fire, got {stats['closure_added']}"
    assert stats["same_frame_duplicates"] == 0
    assert jv4.verify_zero_same_frame_duplicates(intervals) == 0
    # Verify priority+eviction solver: a short weak fragment starting earlier MUST NOT block a long p=0.97 segment
    s_weak = jv4.Segment(seg_id=0, tid=10, shot_idx=0, team=2, first=100, last=184)   # 1.4 s, weak
    s_long = jv4.Segment(seg_id=1, tid=11, shot_idx=0, team=2, first=120, last=752)   # 10.5 s, crisp p=0.97
    score_m = np.array([[0.80, 0.70], [4.50, 0.05]], dtype=np.float64)
    accept_m = np.array([[True, True], [True, False]], dtype=bool)
    res_ev = jv4._solve_shot_team_conflict_aware([s_weak, s_long], ["26", "20"], score_m, accept_m, fps=60.0)
    assert res_ev.get(1, ("", 0.0))[0] == "26", f"Long p=0.97 segment must win #26 over weak earlier fragment: {res_ev}"
    assert res_ev.get(0, ("", 0.0))[0] == "20", f"Weak earlier fragment should re-home to #20: {res_ev}"
    print(f"PASS [d] non-overlapping multi-fragment + eviction + 4-to-5 & 3-to-5 closure (closure_added={stats['closure_added']})")


# =============================================================================
# Test (e): Interval Trimming (30 s vs 1.5 s Overlap -> Retains >= 28 s, 0 Dups)
# =============================================================================

def test_interval_trimming_zero_duplicates():
    fps = 60.0
    # 1. Exact subtract_intervals edge cases
    assert jv4.subtract_intervals((100, 200), (250, 300)) == [(100, 200)]
    assert jv4.subtract_intervals((100, 200), (150, 250)) == [(100, 149)]
    assert jv4.subtract_intervals((100, 200), (130, 160)) == [(100, 129), (161, 200)]
    assert jv4.subtract_intervals((100, 200), (90, 210)) == []

    # 2. Audit regression case: tid=6 (30 s = 1800 f, conf 0.96) overlaps tid=18 (16.5 s, conf 0.78) by 1.5 s (90 f)
    raw = [
        (6, 100, 1900, 1, "13", 0.96),
        (18, 1811, 2800, 1, "13", 0.78),
        # Also a 5-frame tiny sliver left over after trim -> must be dropped (< 8 frames)
        (99, 100, 1905, 1, "13", 0.50),
        # Adjacent same-(tid=50, team=2, jersey="11") segments separated by 4 frames -> must merge cleanly
        (50, 100, 500, 2, "11", 0.90),
        (50, 505, 900, 2, "11", 0.88),
    ]
    intervals, st = jv4.trim_and_merge_intervals(raw, fps=fps, min_piece_frames=8)
    assert st["same_frame_duplicates"] == 0
    assert jv4.verify_zero_same_frame_duplicates(intervals) == 0

    t6 = [x for x in intervals if x[0] == 6]
    t18 = [x for x in intervals if x[0] == 18]
    t99 = [x for x in intervals if x[0] == 99]
    t50 = [x for x in intervals if x[0] == 50]

    assert t6 == [(6, 100, 1900, 1, "13")], f"High-conf 30s track should remain intact: {t6}"
    assert t18 == [(18, 1901, 2800, 1, "13")], f"Second track should only lose 90f overlap: {t18}"
    assert t99 == [], f"5-frame remainder (< 8 f) should be dropped: {t99}"
    assert t50 == [(50, 100, 900, 2, "11")], f"Adjacent same-(tid,team,jersey) should merge: {t50}"

    # 3. Verify 30 s track overlapped in the middle by a 1.5 s higher-priority track retains >= 28 s!
    raw_mid = [
        (7, 0, 1800, 1, "26", 0.80),    # 30.0 s (1801 f)
        (8, 800, 889, 1, "26", 0.99),   # 1.5 s (90 f) higher conf? Wait: priority = conf*sqrt(dur)
    ]
    # Even if a 1.5 s slice somehow wins priority (forced via tiny 2-track higher priority), check >= 28 s retained
    raw_mid_force = [
        (7, 0, 1800, 1, "26", 0.15),    # 30.0 s
        (8, 800, 889, 1, "26", 0.99),   # 1.5 s wins priority: 0.99*sqrt(90)=9.39 > 0.15*sqrt(1801)=6.37
    ]
    iv_mid, _ = jv4.trim_and_merge_intervals(raw_mid_force, fps=fps, min_piece_frames=8)
    t7_frames = sum(f1 - f0 + 1 for tid, f0, f1, _, _ in iv_mid if tid == 7)
    assert t7_frames >= int(28.0 * fps), f"Expected >= 28 s retained after 1.5 s mid-overlap, got {t7_frames / fps:.2f}s"
    assert jv4.verify_zero_same_frame_duplicates(iv_mid) == 0

    # 4. Trim-aware recovery pass inside solve_game_identities_and_trim:
    #    t303 [26199..26654] wins #13, partially overlapping t380 [25979..26426] (p=0.89);
    #    t380 MUST recover its free non-overlapping prefix [25979..26198] (incl. f=26060) with 0 dups!
    s_t303 = jv4.Segment(seg_id=0, tid=303, shot_idx=0, team=1, first=26199, last=26654)
    s_t380 = jv4.Segment(seg_id=1, tid=380, shot_idx=0, team=1, first=25979, last=26426)
    p_rec = {
        0: _make_prob_vec("13", top_p=0.92, p_blank=0.03),
        1: _make_prob_vec("13", top_p=0.89, p_blank=0.04),
    }
    sp_rec = jv4.PerGamePlayerSpecialist(team_id=1, team_code="WAS", roster_prior_mode="auto")
    sp_rec.active_roster = {"13"}
    empty_fb = {"phi": {}, "dino_centered": {}, "dino_pair_stats": {1: (0.0, 0.12)}, "parts": {}, "heights": {}, "torso_centered": {}}
    iv_rec, st_rec = jv4.solve_game_identities_and_trim(
        [s_t303, s_t380], p_rec, {}, {1: sp_rec}, empty_fb, [[25900, 26700]], fps=fps, soft_priors={1: sp_rec.soft_prior}
    )
    assert st_rec["same_frame_duplicates"] == 0 and jv4.verify_zero_same_frame_duplicates(iv_rec) == 0
    t380_ivs = [x for x in iv_rec if x[0] == 380]
    assert t380_ivs == [(380, 25979, 26198, 1, "13")], f"Expected t380 free prefix [25979..26198] recovered, got {t380_ivs}"
    assert st_rec["trim_recovered_segs"] >= 1
    print(f"PASS [e] interval trimming & trim-aware recovery (retained {t7_frames / fps:.2f}s / 30.0s, strictly 0 duplicates)")


# =============================================================================
# Test (f): Soft NBA Roster Prior `auto` vs `off` (Including Unlisted Players)
# =============================================================================

def test_soft_roster_prior_auto_vs_off():
    # 1. Dictionary completeness & normalization checks
    assert set(NBA_ROSTERS_2024_25.keys()) == set(NBA_CODES) and len(NBA_ROSTERS_2024_25) == 30
    assert canonicalize_jersey("00") == "00" and canonicalize_jersey("07") == "7" and canonicalize_jersey(13) == "13"
    assert canonicalize_jersey("105") is None and canonicalize_jersey("") is None

    was = get_soft_roster_prior("WAS", mode="auto")
    wsh = get_soft_roster_prior("WSH", mode="auto")
    dal = get_soft_roster_prior("DAL", mode="auto")
    assert was is not None and was == wsh
    assert {"0", "8", "13", "18", "20", "24", "33"}.issubset(was)
    assert not ({"11", "21", "25", "26"} & was), "WAS prior must not contain hallucinated numbers 11/21/25/26"
    assert dal is not None and {"0", "00", "2", "11", "21", "25", "26", "31", "77"}.issubset(dal)
    assert get_soft_roster_prior("WAS", mode="off") is None
    assert get_soft_roster_prior("HOME", mode="auto") is None
    assert get_soft_roster_prior("AWAY", mode="auto") is None
    assert get_soft_roster_prior("UNKNOWN_TEAM", mode="auto") is None

    # 2. Custom override from bin/data/rosters_custom.json
    with tempfile.TemporaryDirectory() as tmpd:
        root = Path(tmpd)
        custom_p = root / "bin" / "data" / "rosters_custom.json"
        custom_p.parent.mkdir(parents=True, exist_ok=True)
        custom_p.write_text(json.dumps({"WAS": ["13", "99"], "EURO": ["00", "42"]}), encoding="utf-8")
        assert get_soft_roster_prior("WAS", mode="auto", project_root=root) == {"13", "99"}
        assert get_soft_roster_prior("EURO", mode="auto", project_root=root) == {"00", "42"}
        assert get_soft_roster_prior("WAS", mode="off", project_root=root) is None

    # 3. Specialist behavior: auto suppresses 1-shot unlisted hallucination "25", STILL admits strong 3-shot unlisted "99"
    segments = []
    probs_by_seg = {}
    sid = 0
    # Listed WAS starters #0, #13 across 4 shots
    for si in range(4):
        for num in ("0", "13"):
            segments.append(jv4.Segment(seg_id=sid, tid=sid + 1, shot_idx=si, team=1, first=si * 500, last=si * 500 + 300))
            probs_by_seg[sid] = _make_prob_vec(num, top_p=0.82, p_blank=0.05)
            sid += 1
    # Unlisted strong new signing #99 clearly seen across 3 shots -> MUST BE ADMITTED in `auto`!
    for si in range(3):
        segments.append(jv4.Segment(seg_id=sid, tid=50 + si, shot_idx=si, team=1, first=si * 500 + 20, last=si * 500 + 320))
        probs_by_seg[sid] = _make_prob_vec("99", top_p=0.86, p_blank=0.04)
        sid += 1
    # Unlisted noisy hallucination #25 seen weakly in 2 shots (top_p=0.58) -> suppressed in `auto`, admitted in `off`
    for si in range(2):
        segments.append(jv4.Segment(seg_id=sid, tid=80 + si, shot_idx=si, team=1, first=si * 500 + 40, last=si * 500 + 260))
        probs_by_seg[sid] = _make_prob_vec("25", top_p=0.58, p_blank=0.25)
        sid += 1

    empty_feats = {"phi": {}, "dino_centered": {}, "dino_pair_stats": {1: (0.0, 0.12)}, "parts": {}, "heights": {}, "torso_centered": {}}
    sp_auto = jv4.PerGamePlayerSpecialist(team_id=1, team_code="WAS", roster_prior_mode="auto")
    r_auto, _ = sp_auto.discover_roster_and_anchors(segments, probs_by_seg, {}, empty_feats, n_shots=6, fps=60.0)
    assert {"0", "13", "99"}.issubset(r_auto), f"Strong 3-shot unlisted #99 must NOT be hard-banned: {r_auto}"
    assert "25" not in r_auto, f"Weak unlisted hallucination #25 should be suppressed in auto mode: {r_auto}"

    sp_off = jv4.PerGamePlayerSpecialist(team_id=1, team_code="WAS", roster_prior_mode="off")
    r_off, _ = sp_off.discover_roster_and_anchors(segments, probs_by_seg, {}, empty_feats, n_shots=6, fps=60.0)
    assert {"0", "13", "99", "25"}.issubset(r_off), f"mode='off' should discover purely visually: {r_off}"
    print("PASS [f] soft NBA roster prior auto vs off (unlisted strong player admitted)")


# =============================================================================
# Test (g): 2-Digit OCR Contradiction Guard, Partial-OCR Discount & Alias Merge
# =============================================================================

def test_alias_pruning_and_partial_ocr_guard():
    rng = np.random.default_rng(2025)
    assert jv4.are_confusable_jerseys("18", "15")
    assert jv4.are_confusable_jerseys("0", "9")
    assert jv4.are_confusable_jerseys("20", "22")
    assert jv4.are_confusable_jerseys("31", "3")
    assert not jv4.are_confusable_jerseys("13", "24")

    # Simulate an 8-shot game with 4 real players: #0, #18, #20, #31
    # Plus phantom aliases:
    #   - #15 (same appearance as #18, half of its segs have 2-digit OCR='18')
    #   - #9  (same appearance as #0, 0 OCR, cooc=0)
    #   - #22 (same appearance as #20, 0 OCR, weak max_p=0.74, cooc=0)
    #   - #3  (clipped 1-digit partial OCR from #31, weak max_p=0.78)
    real_players = ["0", "18", "20", "31"]
    dino_p = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in real_players}
    part_p = {
        p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))}
        for p in real_players
    }

    segments, probs_by_seg, ocr_by_seg = [], {}, {}
    raw_dino, raw_parts, raw_heights, raw_torso = {}, {}, {}, {}

    def _add(si, f0, f1, true_p, pred_num, pred_p, ocr_dict=None):
        sid = len(segments)
        segments.append(jv4.Segment(seg_id=sid, tid=1000 + sid, shot_idx=si, team=1, first=f0, last=f1))
        probs_by_seg[sid] = _make_prob_vec(pred_num, top_p=pred_p, p_blank=0.04)
        if ocr_dict:
            ocr_by_seg[sid] = ocr_dict
        dv = dino_p[true_p] + 0.15 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
        raw_dino[sid] = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        raw_parts[sid] = {
            pk: (part_p[true_p][pk] + 0.12 * rng.normal(0.0, 1.0, size=part_p[true_p][pk].shape)).astype(np.float32)
            for pk in jv4.PART_KEYS
        }
        raw_heights[sid] = (1.95 + 0.04 * real_players.index(true_p), True)
        raw_torso[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    # Real anchors across 8 shots (each real player plays simultaneously in shots 0..7 -> high real cooc)
    for si in range(8):
        base = si * 1000
        _add(si, base, base + 300, "0", "0", 0.94)
        _add(si, base, base + 300, "18", "18", 0.86, {"18": [(0, 0.93), (1, 0.91)]})
        _add(si, base, base + 300, "20", "20", 0.93, {"20": [(0, 0.95), (1, 0.92)]})
        _add(si, base, base + 300, "31", "31", 0.92, {"31": [(0, 0.94), (1, 0.90)]})

    # Phantom #15 segs (non-overlapping with #18, same body as #18, 2 have 2-digit OCR='18' contradiction!)
    for k, si in enumerate((0, 1, 2, 3)):
        base = si * 1000 + 400
        od = {"18": [(0, 0.92), (1, 0.90)]} if k < 2 else {}
        _add(si, base, base + 260, "18", "15", 0.80, od)
    # Phantom #9 segs (non-overlapping with #0, same body as #0, 0 OCR, max_p=0.81 -> tests alias pruning)
    for si in (0, 2, 4, 6):
        base = si * 1000 + 420
        _add(si, base, base + 260, "0", "9", 0.81)
    # Phantom #22 segs (0 OCR, max_p=0.75 on listed bench player -> rejected by zero-OCR long-game floor)
    for si in (1, 3, 5, 7):
        base = si * 1000 + 440
        _add(si, base, base + 260, "20", "22", 0.75)
    # Phantom clipped 1-digit #3 segs (partial OCR='3' clipped from #31, max_p=0.78)
    for si in (0, 2, 4):
        base = si * 1000 + 460
        _add(si, base, base + 260, "31", "3", 0.78, {"3": [(0, 0.90), (1, 0.88)]})

    fb = jv4.whiten_team_features(segments, raw_dino, raw_parts, raw_heights, raw_torso)
    sp = jv4.PerGamePlayerSpecialist(team_id=1, team_code="WAS", roster_prior_mode="auto")
    roster, anchors = sp.discover_roster_and_anchors(segments, probs_by_seg, ocr_by_seg, fb, n_shots=8, fps=60.0)
    assert roster == set(real_players), f"Expected exact 4 real players {real_players}, got {sorted(roster)}"
    # Verify #18 absorbed #15's anchors (8 base + 4 merged = 12)
    assert len(anchors["18"]) >= 10, f"Expected #18 to absorb contradicted/merged #15 anchors, got {len(anchors['18'])}"
    print("PASS [g] 2-digit OCR contradiction guard, partial-OCR discount & multi-cue alias merging")


# =============================================================================
# Test (h): Dark City Single-Digit Starter Preservation & Partial-1D Guard
# =============================================================================

def test_dark_city_single_digit_starter_preservation_and_partial_rejection():
    rng = np.random.default_rng(2026)
    fps = 60.0

    # --- Subtest 1: ATL black City Edition (#1, #7 kept despite strong_2d #17/#21/#24/#25/#77 & ocr_2d==0;
    #                weak noisy partial #2 from #21, weak #4 from #24, and 2d-contradicted #5 from #25 rejected) ---
    real_atl = ["1", "7", "17", "21", "24", "25", "77"]
    dino_atl = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in real_atl}
    part_atl = {
        p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))}
        for p in real_atl
    }

    segs_atl, probs_atl, ocr_atl = [], {}, {}
    rd_atl, rp_atl, rh_atl, rt_atl = {}, {}, {}, {}

    def _add_atl(si, f0, f1, true_p, pred_num, pred_p, ocr_dict=None, extra_prob: tuple[str, float] | None = None):
        sid = len(segs_atl)
        segs_atl.append(jv4.Segment(seg_id=sid, tid=2000 + sid, shot_idx=si, team=2, first=f0, last=f1))
        pv = _make_prob_vec(pred_num, top_p=pred_p, p_blank=0.04)
        if extra_prob is not None:
            enum, ep = extra_prob
            pv[LABEL_TO_IDX[enum]] = ep
            pv /= float(pv.sum())
        probs_atl[sid] = pv
        if ocr_dict:
            ocr_atl[sid] = ocr_dict
        dv = dino_atl[true_p] + 0.14 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
        rd_atl[sid] = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        rp_atl[sid] = {
            pk: (part_atl[true_p][pk] + 0.12 * rng.normal(0.0, 1.0, size=part_atl[true_p][pk].shape)).astype(np.float32)
            for pk in jv4.PART_KEYS
        }
        rh_atl[sid] = (1.96 + 0.03 * real_atl.index(true_p), True)
        rt_atl[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
        return sid

    # 10 shots with 5 strong 2-digit teammates (OCR-verified so all enter strong_2d_nums)
    for si in range(10):
        base = si * 1200
        for num in ("17", "21", "24", "25", "77"):
            _add_atl(si, base, base + 360, num, num, 0.92, {num: [(0, 0.94), (1, 0.91)]})

    # Genuine active dark-City 1-digit starter #1 (Jalen Johnson): 4 shots, 2 hi85, ocr_2d == 0, is_partial_1d (in 17/21)
    for si, p_val in ((0, 0.93), (2, 0.89), (5, 0.78), (7, 0.75)):
        base = si * 1200 + 400
        _add_atl(si, base, base + 360, "1", "1", p_val)  # zero PP-OCRv3 reads!

    # Genuine active dark-City 1-digit starter #7: 4 shots, 3 hi70, 1 hi85, max_p=0.90, ocr_2d == 0, is_partial_1d (in 17/77)
    for si, p_val in ((1, 0.90), (3, 0.74), (6, 0.72), (8, 0.66)):
        base = si * 1200 + 400
        _add_atl(si, base, base + 360, "7", "7", p_val)  # zero PP-OCRv3 reads!

    # Noise A: Weak partial-1d #2 bleeding from #21 with only 2 low-conf crops -> MUST be rejected!
    for si, p_val in ((0, 0.62), (4, 0.58)):
        base = si * 1200 + 820
        _add_atl(si, base, base + 240, "21", "2", p_val)

    # Noise B: Weak partial-1d #4 bleeding from #24 across 3 shots (no hi85, max_p=0.74 < 0.86) -> MUST be rejected!
    for si, p_val in ((1, 0.74), (4, 0.71), (7, 0.68)):
        base = si * 1200 + 820
        _add_atl(si, base, base + 300, "24", "4", p_val)

    # Noise C: Partial-1d #5 contradicted on every segment by 2-digit parent #25 (runner-up p=0.20) -> MUST be rejected!
    for si, p_val in ((2, 0.88), (5, 0.86), (8, 0.76)):
        base = si * 1200 + 820
        _add_atl(si, base, base + 300, "25", "5", p_val, extra_prob=("25", 0.22))

    fb_atl = jv4.whiten_team_features(segs_atl, rd_atl, rp_atl, rh_atl, rt_atl)
    sp_atl = jv4.PerGamePlayerSpecialist(team_id=2, team_code="ATL", roster_prior_mode="auto", game_date="2026-12-04", allow_online=False)
    roster_atl, _ = sp_atl.discover_roster_and_anchors(segs_atl, probs_atl, ocr_atl, fb_atl, n_shots=10, fps=fps)
    assert {"1", "7", "17", "21", "24", "25", "77"}.issubset(roster_atl), (
        f"Dark City ATL starters #1/#7 must be preserved in active_roster: got {sorted(roster_atl)}"
    )
    assert "2" not in roster_atl, f"Weak partial-1d #2 bleeding from #21 must be rejected: {sorted(roster_atl)}"
    assert "4" not in roster_atl, f"Low-conf partial-1d #4 bleeding from #24 must be rejected: {sorted(roster_atl)}"
    assert "5" not in roster_atl, f"2-digit-contradicted partial-1d #5 must be rejected: {sorted(roster_atl)}"

    # --- Subtest 2: NYK black City Edition (#3 Josh Hart, #8 OG Anunoby) with ocr_2d == 0 AND
    #                close DINOv2 similarity + 0 cooc against high-count 2-digit teammates (#23, #25) ---
    # Under the old `is_strong_clone` (`sw["ocr_2d"] <= 2 and ss["n"] >= 2 * sw["n"]`), both #3 and #8 got merged away!
    real_nyk = ["3", "8", "11", "23", "25", "32"]
    shared_wing_dino = rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
    shared_wing_part = {
        pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
        for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))
    }
    dino_nyk = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in real_nyk}
    part_nyk = {
        p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))}
        for p in real_nyk
    }
    # Deliberately make #3/#23 and #8/#25 share high multi-cue similarity (mimicking same-team dark-City wings)
    dino_nyk["3"] = 0.78 * dino_nyk["23"] + 0.22 * shared_wing_dino
    dino_nyk["8"] = 0.78 * dino_nyk["25"] + 0.22 * shared_wing_dino
    for pk in jv4.PART_KEYS:
        part_nyk["3"][pk] = 0.78 * part_nyk["23"][pk] + 0.22 * shared_wing_part[pk]
        part_nyk["8"][pk] = 0.78 * part_nyk["25"][pk] + 0.22 * shared_wing_part[pk]

    segs_nyk, probs_nyk, ocr_nyk = [], {}, {}
    rd_nyk, rp_nyk, rh_nyk, rt_nyk = {}, {}, {}, {}

    def _add_nyk(si, f0, f1, p_key, pred_num, pred_p, ocr_dict=None):
        sid = len(segs_nyk)
        segs_nyk.append(jv4.Segment(seg_id=sid, tid=3000 + sid, shot_idx=si, team=2, first=f0, last=f1))
        probs_nyk[sid] = _make_prob_vec(pred_num, top_p=pred_p, p_blank=0.03)
        if ocr_dict:
            ocr_nyk[sid] = ocr_dict
        dv = dino_nyk[p_key] + 0.08 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
        rd_nyk[sid] = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        rp_nyk[sid] = {
            pk: (part_nyk[p_key][pk] + 0.08 * rng.normal(0.0, 1.0, size=part_nyk[p_key][pk].shape)).astype(np.float32)
            for pk in jv4.PART_KEYS
        }
        rh_nyk[sid] = (1.98, True)
        rt_nyk[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    shots_nyk = [[si * 1200, si * 1200 + 1000] for si in range(10)]
    # 2-digit teammates appear in 2 non-overlapping segments per shot (20 anchors each -> ss["n"] >= 2 * sw["n"])
    for si in range(10):
        base = si * 1200
        for num in ("11", "23", "25", "32"):
            _add_nyk(si, base, base + 240, num, num, 0.93, {num: [(0, 0.94), (1, 0.92)]})
            _add_nyk(si, base + 260, base + 500, num, num, 0.92, {num: [(0, 0.93), (1, 0.90)]})
    # Active 1-digit starters #3 and #8 appear in separate stints (cooc == 0 with #23/#25!), 6 shots, ocr_2d == 0
    for si in range(6):
        base = si * 1200 + 560
        _add_nyk(si, base, base + 360, "3", "3", 0.91)  # zero OCR!
        _add_nyk(si, base, base + 360, "8", "8", 0.90)  # zero OCR!

    fb_nyk = jv4.whiten_team_features(segs_nyk, rd_nyk, rp_nyk, rh_nyk, rt_nyk)
    sp_nyk = jv4.PerGamePlayerSpecialist(team_id=2, team_code="NYK", roster_prior_mode="auto", game_date="2025-12-16", allow_online=False)
    sp_nyk.fit_em(segs_nyk, probs_nyk, ocr_nyk, fb_nyk, n_shots=10, fps=fps, n_rounds=2)
    assert {"3", "8", "11", "23", "25", "32"}.issubset(sp_nyk.active_roster), (
        f"Dark City NYK starters #3/#8 must survive clone-merge with ocr_2d==0: got {sorted(sp_nyk.active_roster)} (alias_map={sp_nyk.alias_map})"
    )

    intervals_nyk, stats_nyk = jv4.solve_game_identities_and_trim(
        segs_nyk, probs_nyk, ocr_nyk, {2: sp_nyk}, fb_nyk, shots_nyk, fps=fps, soft_priors={2: sp_nyk.soft_prior}
    )
    assert stats_nyk["same_frame_duplicates"] == 0 and jv4.verify_zero_same_frame_duplicates(intervals_nyk) == 0
    assigned_nums = {j for _, _, _, tm, j in intervals_nyk if tm == 2}
    assert {"3", "8"}.issubset(assigned_nums), f"Expected #3 and #8 in final NYK intervals: {sorted(assigned_nums)}"

    # --- Subtest 3: Black City Edition jersey crop on black-apron NBA Cup floor palette ---
    # Reproduces ATL/LV_CUP 3-cluster floor palette containing a black cluster [34, 137, 135] (tol=30)
    floor_centers = np.array([[94.0, 185.0, 152.0], [190.0, 124.0, 179.0], [34.0, 137.0, 135.0]], dtype=np.float32)
    floor_tols = np.array([23.4, 30.0, 30.0], dtype=np.float32)
    black_team_lab = cv2.cvtColor(np.array([[[22, 24, 26]]], dtype=np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    black_city_jersey = _make_sharp_jersey_crop("1", bg_rgb=(22, 24, 26), fg_rgb=(242, 200, 38))
    sc_black = jv4.score_torso_crop(
        black_city_jersey, max_other_iou=0.0, is_pose=1, bh=130.0,
        team_lab=black_team_lab, floor_lab=floor_centers, floor_tol=floor_tols,
    )
    assert not sc_black["rejected"] and sc_black["wood_frac"] < 0.15, (
        f"Black City #1 jersey falsely rejected by colliding black NBA Cup floor cluster: {sc_black}"
    )
    # Crimson NBA Cup floor patch and flat blank black patch must STILL be rejected!
    crimson_floor = _make_wood_floor_crop((176, 30, 50))
    sc_crimson = jv4.score_torso_crop(
        crimson_floor, max_other_iou=0.0, is_pose=1, bh=130.0,
        team_lab=black_team_lab, floor_lab=floor_centers, floor_tol=floor_tols,
    )
    assert sc_crimson["rejected"], f"Crimson NBA Cup floor must still be rejected for black team: {sc_crimson}"
    flat_black = np.full((JERSEY_SIZE, JERSEY_SIZE, 3), 22, dtype=np.uint8)
    sc_flat_blk = jv4.score_torso_crop(
        flat_black, max_other_iou=0.0, is_pose=1, bh=130.0,
        team_lab=black_team_lab, floor_lab=floor_centers, floor_tol=floor_tols,
    )
    assert sc_flat_blk["rejected"], f"Featureless flat black patch must still be rejected: {sc_flat_blk}"

    print("PASS [h] dark City single-digit starter preservation, partial-1d guard & black-floor collision shield")


# =============================================================================
# Test (i): Phase 4 Crowder #99 Regression (Agreement Paradox, Unlisted Bypass,
#           Stage 6 Raw-OCR Veto & Post-Merge MAX_ACTIVE_ROSTER=15)
# =============================================================================

def test_crowder_99_agreement_unlisted_veto_and_roster15():
    rng = np.random.default_rng(9910)
    fps = 29.97

    # --- Subtest 1: fuse_ocr_into_probs secondary-noise dilution cap ---
    # Reproduces SAC sid=528: uncertain CNN + 7 crisp '99' hits across 3 crops alongside noisy '49' & '5'
    p_unc = _make_prob_vec("99", top_p=0.14, p_blank=0.68)
    ocr_528 = {
        "99": [(1, 0.928), (9, 0.996), (10, 0.906), (1, 0.983), (1, 0.684), (9, 0.995), (1, 0.952)],
        "5": [(14, 0.801), (14, 0.730), (14, 0.836), (14, 0.741), (14, 0.830)],
        "49": [(10, 0.932), (10, 0.704)],
        "44": [(10, 0.776)],
    }
    fused = jv4.fuse_ocr_into_probs({528: p_unc}, {528: ocr_528})[528]
    bi_f = 1 + int(np.argmax(fused[1:]))
    assert LABELS[bi_f] == "99", f"Expected '99' top-1 after OCR fusion, got {LABELS[bi_f]}"
    assert float(fused[LABEL_TO_IDX["99"]]) >= 0.58, (
        f"Crisp multi-hit 2-digit OCR '99' was diluted below 0.58: {fused[LABEL_TO_IDX['99']]:.3f}"
    )

    # --- Subtest 2: Exact Phase 4 Crowder #99 end-to-end scenario ---
    # n_shots = 10 >= 8, ConvNeXt AGREES with PP-OCRv3 at diluted p99=0.26..0.48, crisp 2-digit OCR,
    # total Crowder anchor duration ~12.5s (< 15s), and #99 EXPLICITLY NOT in SAC prior!
    sac_players = ["0", "5", "10", "11", "13", "99"]
    dino_p = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in sac_players}
    part_p = {
        p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))}
        for p in sac_players
    }
    segs, probs, ocr = [], {}, {}
    rd, rp, rh, rt = {}, {}, {}, {}

    def _add(si, f0, f1, true_p, pv, ocr_d=None):
        sid = len(segs)
        segs.append(jv4.Segment(seg_id=sid, tid=5000 + sid, shot_idx=si, team=2, first=f0, last=f1))
        probs[sid] = pv
        if ocr_d:
            ocr[sid] = ocr_d
        dv = dino_p[true_p] + 0.14 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
        rd[sid] = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        rp[sid] = {
            pk: (part_p[true_p][pk] + 0.12 * rng.normal(0.0, 1.0, size=part_p[true_p][pk].shape)).astype(np.float32)
            for pk in jv4.PART_KEYS
        }
        rh[sid] = (1.96 + 0.03 * sac_players.index(true_p), True)
        rt[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
        return sid

    shots = [[si * 600, si * 600 + 450] for si in range(10)]
    # Shots 0..9: core SAC starters (#0, #5, #11, #13 always on; #10 on in shots 0..3 & 5)
    for si in range(10):
        base = si * 600
        for num in ("0", "5", "11", "13"):
            _add(si, base, base + 220, num, _make_prob_vec(num, 0.90, 0.04), {num: [(0, 0.94), (1, 0.91)]})
        if si in (0, 1, 2, 3, 5):
            _add(si, base, base + 220, "10", _make_prob_vec("10", 0.91, 0.04), {"10": [(0, 0.95), (1, 0.92)]})

    # Shots 4, 6, 7, 8, 9: Crowder #99 plays in place of #10 (exact diluted probs & crisp OCR)
    crowder_sids = []
    # Shot 4 (like sid=231): ConvNeXt agrees with OCR at diluted p99=0.481, p_blank=0.333, dur=90f (3.0s)
    p231 = _make_prob_vec("99", top_p=0.481, p_blank=0.333)
    p231[LABEL_TO_IDX["10"]] = 0.073
    p231 /= float(p231.sum())
    crowder_sids.append(_add(4, 4 * 600, 4 * 600 + 89, "99", p231, {"99": [(0, 0.794), (11, 0.969), (11, 0.952)]}))

    # Shot 6 (like sid=377): blurry/noisy Crowder segment recovered via multi-cue specialist
    p377 = _make_prob_vec("49", top_p=0.348, p_blank=0.200)
    p377[LABEL_TO_IDX["10"]] = 0.013
    p377 /= float(p377.sum())
    crowder_sids.append(_add(6, 6 * 600, 6 * 600 + 164, "99", p377, {"49": [(3, 0.846), (3, 0.669)], "99": [(10, 0.757), (10, 0.672)]}))

    # Shot 7 (like sid=454): diluted p99=0.267, p44=0.269, crisp '99' OCR, dur=62f (2.1s)
    p454 = _make_prob_vec("44", top_p=0.269, p_blank=0.144)
    p454[LABEL_TO_IDX["99"]] = 0.267
    p454[LABEL_TO_IDX["10"]] = 0.026
    p454 /= float(p454.sum())
    crowder_sids.append(_add(7, 7 * 600, 7 * 600 + 61, "99", p454, {"99": [(7, 0.656), (9, 0.955)], "44": [(7, 0.869), (4, 0.759)]}))

    # Shot 8 (like sid=467): ConvNeXt agrees with OCR at diluted p99=0.262, crisp 4-hit '99', dur=86f (2.9s)
    p467 = _make_prob_vec("99", top_p=0.262, p_blank=0.159)
    p467[LABEL_TO_IDX["10"]] = 0.032
    p467 /= float(p467.sum())
    crowder_sids.append(_add(8, 8 * 600, 8 * 600 + 85, "99", p467, {"99": [(14, 0.992), (14, 0.653), (14, 0.990), (14, 0.714)], "44": [(14, 0.898)]}))

    # Shot 9 (like sid=528): ConvNeXt agrees with OCR at diluted p99=0.273, crisp 7-hit '99', dur=139f (4.6s)
    p528 = _make_prob_vec("99", top_p=0.273, p_blank=0.070)
    p528[LABEL_TO_IDX["10"]] = 0.004
    p528 /= float(p528.sum())
    crowder_sids.append(_add(9, 9 * 600, 9 * 600 + 138, "99", p528, ocr_528))

    fb = jv4.whiten_team_features(segs, rd, rp, rh, rt)
    sp = jv4.PerGamePlayerSpecialist(team_id=2, team_code="SAC", roster_prior_mode="auto", game_date="2024-12-03", allow_online=False)
    # Explicitly strip #99 from SAC soft prior to test unlisted late-signing discovery!
    assert sp.soft_prior is not None and "99" in sp.soft_prior and "17" in sp.soft_prior
    sp.soft_prior = set(sp.soft_prior) - {"99"}
    assert "99" not in sp.soft_prior

    sp.fit_em(segs, probs, ocr, fb, n_shots=len(shots), fps=fps, n_rounds=2)
    assert "99" in sp.active_roster, f"Unlisted Crowder #99 failed discovery: roster={sorted(sp.active_roster)}"

    ivs, st = jv4.solve_game_identities_and_trim(segs, probs, ocr, {2: sp}, fb, shots, fps=fps, soft_priors={2: sp.soft_prior})
    assert st["same_frame_duplicates"] == 0 and jv4.verify_zero_same_frame_duplicates(ivs) == 0
    by_tid = {tid: j for tid, _, _, _, j in ivs}
    for csid in crowder_sids:
        ctid = segs[csid].tid
        assert by_tid.get(ctid) == "99", f"Crowder seg {csid} (tid={ctid}) expected '99', got {by_tid.get(ctid)!r}"
        assert by_tid.get(ctid) != "10", f"Crowder seg {csid} was wrongly mapped to #10!"

    # --- Subtest 3: Stage 6 raw-OCR veto when #99 is forced absent from active_roster ---
    # Shot 0..3 establish 5-man lineup {'0','5','10','11','13'}; Shot 4 has 4 known + 1 segment with
    # diluted p99=0.27 / p10=0.03 and crisp raw OCR '99' (0.996). Even with #99 omitted from active_roster,
    # Stage 6 MUST veto #10 (never force-mapping #99 -> #10 during solver or 4-to-5 closure)!
    sp_closed = jv4.PerGamePlayerSpecialist(team_id=2, team_code="SAC", roster_prior_mode="auto", game_date="2024-12-03", allow_online=False)
    sp_closed.active_roster = {"0", "5", "10", "11", "13"}
    segs_c, probs_c, ocr_c = [], {}, {}
    shots_c = [[si * 600, si * 600 + 400] for si in range(6)]
    for si in range(4):
        b = si * 600
        for k, num in enumerate(("0", "5", "10", "11", "13")):
            sid = len(segs_c)
            segs_c.append(jv4.Segment(seg_id=sid, tid=6000 + sid, shot_idx=si, team=2, first=b, last=b + 200))
            probs_c[sid] = _make_prob_vec(num, 0.92, 0.03)
    # Shot 4: 4 known + 1 single-shot unlisted #99 with diluted probs & crisp raw OCR '99' -> must stay unknown, NOT #10!
    b4 = 4 * 600
    for num in ("0", "5", "11", "13"):
        sid = len(segs_c)
        segs_c.append(jv4.Segment(seg_id=sid, tid=6000 + sid, shot_idx=4, team=2, first=b4, last=b4 + 200))
        probs_c[sid] = _make_prob_vec(num, 0.92, 0.03)
    sid_veto = len(segs_c)
    segs_c.append(jv4.Segment(seg_id=sid_veto, tid=6999, shot_idx=4, team=2, first=b4, last=b4 + 200))
    probs_c[sid_veto] = p528.copy()
    ocr_c[sid_veto] = ocr_528
    empty_fb = {"phi": {}, "dino_centered": {}, "dino_pair_stats": {2: (0.0, 0.12)}, "parts": {}, "heights": {}, "torso_centered": {}}
    ivs_v, _ = jv4.solve_game_identities_and_trim(
        segs_c, probs_c, ocr_c, {2: sp_closed}, empty_fb, shots_c, fps=fps, soft_priors={2: sp_closed.soft_prior - {"99"}}
    )
    by_tid_v = {tid: j for tid, _, _, _, j in ivs_v}
    assert by_tid_v.get(6999) != "10", f"Stage 6 raw-OCR veto failed: force-mapped #99 -> #10 ({by_tid_v.get(6999)})"

    # Also test 2-shot dynamic admission when #99 is absent from active_roster -> admitted as '99', never '#10'
    b5 = 5 * 600
    for num in ("0", "5", "11", "13"):
        sid = len(segs_c)
        segs_c.append(jv4.Segment(seg_id=sid, tid=6500 + sid, shot_idx=5, team=2, first=b5, last=b5 + 200))
        probs_c[sid] = _make_prob_vec(num, 0.92, 0.03)
    sid_dyn2 = len(segs_c)
    segs_c.append(jv4.Segment(seg_id=sid_dyn2, tid=6998, shot_idx=5, team=2, first=b5, last=b5 + 200))
    probs_c[sid_dyn2] = p467.copy()
    ocr_c[sid_dyn2] = {"99": [(14, 0.992), (14, 0.990)]}
    ivs_d, _ = jv4.solve_game_identities_and_trim(
        segs_c, probs_c, ocr_c, {2: sp_closed}, empty_fb, shots_c, fps=fps, soft_priors={2: sp_closed.soft_prior - {"99"}}
    )
    by_tid_d = {tid: j for tid, _, _, _, j in ivs_d}
    assert by_tid_d.get(6999) == "99" and by_tid_d.get(6998) == "99", (
        f"Stage 6 2-shot dynamic admission failed: 6999={by_tid_d.get(6999)}, 6998={by_tid_d.get(6998)}"
    )

    # --- Subtest 4: MAX_ACTIVE_ROSTER = 15 truncation AFTER alias/clone pruning ---
    assert jv4.MAX_ACTIVE_ROSTER == 15, f"Expected MAX_ACTIVE_ROSTER==15, got {jv4.MAX_ACTIVE_ROSTER}"
    real15 = ["0", "3", "5", "7", "9", "10", "11", "13", "15", "17", "20", "22", "23", "25", "41"]
    # Add 2 phantom confusable clones ('21' clone of '20', '44' clone of '41') -> 17 pre-merge candidates!
    d15 = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in real15}
    p15 = {
        p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))}
        for p in real15
    }
    segs15, probs15, ocr15 = [], {}, {}
    rd15, rp15, rh15, rt15 = {}, {}, {}, {}

    def _add15(si, f0, f1, true_p, pred_num, pred_p, ocr_d=None):
        sid = len(segs15)
        segs15.append(jv4.Segment(seg_id=sid, tid=7000 + sid, shot_idx=si, team=2, first=f0, last=f1))
        probs15[sid] = _make_prob_vec(pred_num, top_p=pred_p, p_blank=0.03)
        if ocr_d:
            ocr15[sid] = ocr_d
        dv = d15[true_p] + 0.08 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
        rd15[sid] = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        rp15[sid] = {
            pk: (p15[true_p][pk] + 0.08 * rng.normal(0.0, 1.0, size=p15[true_p][pk].shape)).astype(np.float32)
            for pk in jv4.PART_KEYS
        }
        rh15[sid] = (1.92 + 0.015 * real15.index(true_p), True)
        rt15[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)

    # First 13 players appear strongly across 8 shots (each simultaneously in slots);
    # Players 14 ('25') and 15 ('41') appear across 4 shots with crisp 2-digit OCR (ranked 16th & 17th if clones aren't merged first!)
    for si in range(8):
        b = si * 1000
        for num in real15[:13]:
            _add15(si, b, b + 200, num, num, 0.93, {num: [(0, 0.95), (1, 0.93)]})
    for si in (0, 2, 4, 6):
        b = si * 1000 + 250
        for num in real15[13:]:
            _add15(si, b, b + 180, num, num, 0.91, {num: [(0, 0.95), (1, 0.93)]})
    # Two phantom clones (0 cooc with their real parent, identical features, 0 OCR, ranked higher than players 14/15 via 6 shots)
    for si in range(6):
        b = si * 1000 + 500
        _add15(si, b, b + 220, "20", "21", 0.81)  # confusable clone of #20
        _add15(si, b, b + 220, "13", "18", 0.81)  # confusable clone of #13

    fb15 = jv4.whiten_team_features(segs15, rd15, rp15, rh15, rt15)
    sp15 = jv4.PerGamePlayerSpecialist(team_id=2, team_code="SAC", roster_prior_mode="off")
    r15, _ = sp15.discover_roster_and_anchors(segs15, probs15, ocr15, fb15, n_shots=8, fps=30.0)
    assert r15 == set(real15), (
        f"Post-merge MAX_ACTIVE_ROSTER=15 should keep all 15 real players & merge clones: "
        f"missing={sorted(set(real15) - r15)}, extra={sorted(r15 - set(real15))}, alias={sp15.alias_map}"
    )
    print("PASS [i] Crowder #99 agreement/unlisted/Stage-6 raw-OCR veto & post-merge MAX_ACTIVE_ROSTER=15")


# =============================================================================
# Test (j): Cache Signatures (v4.1), Dark-Neutral Floor Shield & Roster Safety
# =============================================================================

def test_cache_signatures_dark_neutral_body_parts_and_rosters():
    from datetime import datetime
    import http.client
    from unittest import mock
    import nba_rosters as ro

    # 1. PASS_C_VERSION bumped to v4.1 and cache sigs bind floor_lab_override + rounded cA/cB
    assert jv4.PASS_C_VERSION == "v4.1", f"Expected PASS_C_VERSION=='v4.1', got {jv4.PASS_C_VERSION}"
    cA1 = np.array([205.0, 128.0, 128.0], dtype=np.float32)
    cA2 = np.array([185.0, 140.0, 118.0], dtype=np.float32)  # both light (>= 138), different Lab!
    cB = np.array([45.0, 132.0, 112.0], dtype=np.float32)
    fl1 = (np.array([[180.0, 134.0, 154.0]], dtype=np.float32), np.array([20.0], dtype=np.float32))
    fl2 = (np.array([[94.0, 185.0, 152.0], [34.0, 137.0, 135.0]], dtype=np.float32), np.array([24.0, 30.0], dtype=np.float32))

    s_base = jv4._compute_cache_signatures({}, [[0, 100]], None, None, None, cA1, cB, floor_lab_override=None)
    s_lab = jv4._compute_cache_signatures({}, [[0, 100]], None, None, None, cA2, cB, floor_lab_override=None)
    s_fl1 = jv4._compute_cache_signatures({}, [[0, 100]], None, None, None, cA1, cB, floor_lab_override=fl1)
    s_fl2 = jv4._compute_cache_signatures({}, [[0, 100]], None, None, None, cA1, cB, floor_lab_override=fl2)
    assert s_base["pass_c_version"] == "v4.1"
    assert s_base["model_sig"] != s_lab["model_sig"], "cA/cB Lab shift must invalidate cache model_sig"
    assert s_base["model_sig"] != s_fl1["model_sig"], "floor_lab_override must invalidate cache model_sig"
    assert s_fl1["model_sig"] != s_fl2["model_sig"], "Different floor_lab_override must produce distinct model_sig"

    # 2. Dark-neutral NBA Cup black floor cluster must NOT erase black shoes/tights in _non_floor_pixels
    cup_centers = np.array([[94.0, 185.0, 152.0], [190.0, 124.0, 179.0], [34.0, 137.0, 135.0]], dtype=np.float32)
    cup_tols = np.array([23.4, 30.0, 30.0], dtype=np.float32)
    body_blk = _make_synthetic_body_crop(
        shoe_rgb=(20, 22, 24),
        shin_l_rgb=(20, 22, 24),
        shin_r_rgb=(20, 22, 24),
        arm_l_rgb=(20, 22, 24),
        arm_r_rgb=(20, 22, 24),
        floor_rgb=(176, 30, 50),  # crimson Cup floor background
    )
    parts_blk = jv4.extract_body_part_descriptors(body_blk, floor_lab=cup_centers, floor_tol=cup_tols)
    # shoe_vec[-2] is dark pixel ratio (L <= 75), shin_vec[3] is left-shin dark_r (L <= 80)
    assert float(parts_blk["shoe"][-2]) >= 0.45, f"Black shoes erased by black Cup floor cluster: {parts_blk['shoe'][-2]:.3f}"
    assert float(parts_blk["shin"][3]) >= 0.55, f"Black tights erased by black Cup floor cluster: {parts_blk['shin'][3]:.3f}"

    # 3. Corrupt pickle resilience in _resolve_crop_ref_frames_from_pass_a & estimate_court_floor_lab
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        (td / "pass_a_ckpt.pkl").write_bytes(b"NOT_A_VALID_PICKLE")
        assert jv4._resolve_crop_ref_frames_from_pass_a(td) == {}
        (td / "shard_0000.pkl").write_bytes(b"CORRUPT_SHARD")
        assert jv4.estimate_court_floor_lab(td) is None

    # 4. nba_rosters P0-1(b) / P1-9 / P3-8 fixes
    assert {"17", "99"}.issubset(ro.NBA_ROSTERS_2024_25_PRE["SAC"])
    assert ro.parse_game_date(datetime(2024, 12, 3, 21, 30, 0)) == "2024-12-03"
    with mock.patch("urllib.request.urlopen", side_effect=http.client.RemoteDisconnected("closed")):
        assert ro._http_get_json("https://example.invalid/test.json", timeout_sec=1.0) is None

    # Opponent disambiguation on back-to-back scoreboard lookup
    fake_sb = {
        "scoreboard": {
            "games": [
                {"gameId": "001", "homeTeam": {"teamTricode": "SAC"}, "awayTeam": {"teamTricode": "SAS"}},
                {"gameId": "002", "homeTeam": {"teamTricode": "SAC"}, "awayTeam": {"teamTricode": "HOU"}},
            ]
        }
    }
    fake_bx_hou = {
        "game": {
            "homeTeam": {"teamTricode": "SAC", "players": [{"jerseyNum": "10"}, {"jerseyNum": "99"}]},
            "awayTeam": {"teamTricode": "HOU", "players": [{"jerseyNum": "4"}, {"jerseyNum": "5"}]},
        }
    }
    def _fake_http(url, timeout_sec, headers=None):
        if "espn.com" in url:
            return None  # Exercise NBA CDN fallback path
        if "scoreboardv3" in url:
            return fake_sb
        if "boxscore_002" in url:
            return fake_bx_hou
        raise AssertionError(f"Should not fetch wrong opponent game URL: {url}")

    with mock.patch.object(ro, "_http_get_json", side_effect=_fake_http):
        rosters_m, src_m = ro._fetch_boxscore_for_date_online("SAC", "2024-12-03", time.monotonic() + 4.0, opponent_code="HOU")
        assert src_m == "nba_cdn" and rosters_m.get("SAC") == {"10", "99"} and "HOU" in rosters_m

    print("PASS [j] v4.1 cache signatures, dark-neutral body-part shield, corrupt pickle & nba_rosters safety")


# =============================================================================
# Test (k): Tier-1 Pass C Accuracy Fixes (Boxscore Played-Only / ESPN-First,
#           Opponent-Leak & 2D-OCR Guards, Dark/1-Shot/#0-vs-#00, DINOv2 Alias,
#           and Targeted Stage 6 Open-Set CNN Veto)
# =============================================================================

def test_tier1_pass_c_boxscore_oppleak_dark_cameo_alias_and_veto():
    import os
    from unittest import mock
    import nba_rosters as ro

    rng = np.random.default_rng(20250418)
    fps = 60.0

    # --- 1. Played-only boxscore extraction (ESPN & NBA CDN), ESPN-first priority,
    #        v2 disk cache schema rejecting stale v1 DNP-tainted online cache, & static backfill ---
    assert "00" in ro.NBA_ROSTERS_2024_25_PRE["PHX"] and "00" in ro.NBA_ROSTERS_2024_25_POST["PHX"]
    assert "12" in ro.NBA_ROSTERS_2024_25_PRE["MIA"] and "12" in ro.NBA_ROSTERS_2024_25_POST["MIA"]
    assert "5" in ro.NBA_ROSTERS_2024_25_PRE["MEM"] and {"5", "8"}.issubset(ro.NBA_ROSTERS_2024_25_POST["MEM"])

    espn_played_payload = {
        "boxscore": {
            "players": [
                {
                    "team": {"abbreviation": "MEM"},
                    "statistics": [{
                        "names": ["MIN", "PTS", "REB"],
                        "athletes": [
                            {"athlete": {"jersey": "1"}, "didNotPlay": False, "stats": ["30", "13", "4"]},
                            {"athlete": {"jersey": "22"}, "didNotPlay": False, "stats": ["33", "22", "5"]},
                            {"athlete": {"jersey": "46"}, "didNotPlay": False, "stats": ["24", "5", "6"]},
                            {"athlete": {"jersey": "10"}, "didNotPlay": True, "stats": []},  # DNP Kennard!
                            {"athlete": {"jersey": "99"}, "didNotPlay": False, "stats": ["0", "0", "0"]},  # 0 MIN!
                        ],
                    }],
                },
                {
                    "team": {"abbreviation": "DAL"},
                    "statistics": [{
                        "names": ["MIN", "PTS"],
                        "athletes": [
                            {"athlete": {"jersey": "3"}, "didNotPlay": False, "stats": ["37", "40"]},
                            {"athlete": {"jersey": "25"}, "didNotPlay": False, "stats": ["34", "11"]},
                            {"athlete": {"jersey": "7"}, "didNotPlay": True, "stats": []},
                        ],
                    }],
                },
            ]
        }
    }
    r_espn, m_espn = ro._extract_jerseys_from_espn_summary_with_meta(espn_played_payload)
    assert r_espn == {"MEM": {"1", "22", "46"}, "DAL": {"3", "25"}}, f"ESPN DNP filter failed: {r_espn}"
    assert m_espn == {"MEM": True, "DAL": True}

    # Pre-game / 0-MIN fallback to full dressed roster with played_only=False
    espn_pregame = {
        "boxscore": {
            "players": [{
                "team": {"abbreviation": "MEM"},
                "statistics": [{
                    "names": ["MIN", "PTS"],
                    "athletes": [
                        {"athlete": {"jersey": "1"}, "didNotPlay": False, "stats": ["0", "0"]},
                        {"athlete": {"jersey": "10"}, "didNotPlay": False, "stats": ["--", "--"]},
                    ],
                }],
            }]
        }
    }
    r_pre, m_pre = ro._extract_jerseys_from_espn_summary_with_meta(espn_pregame)
    assert r_pre == {"MEM": {"1", "10"}} and m_pre == {"MEM": False}

    nba_played_payload = {
        "game": {
            "homeTeam": {
                "teamTricode": "MEM",
                "players": [
                    {"jerseyNum": "1", "played": "1", "statistics": {"minutes": "PT30M12.00S"}},
                    {"jerseyNum": "46", "played": "1", "statistics": {"minutes": "PT24M00.00S"}},
                    {"jerseyNum": "10", "played": "0", "statistics": {"minutes": "PT00M00.00S"}},
                ],
            },
            "awayTeam": {
                "teamTricode": "DAL",
                "players": [
                    {"jerseyNum": "25", "played": "1", "statistics": {"minutes": "PT34M05.00S"}},
                    {"jerseyNum": "7", "played": "0", "statistics": {"minutes": "PT00M00.00S"}},
                ],
            },
        }
    }
    r_nba, m_nba = ro._extract_jerseys_from_nba_boxscore_with_meta(nba_played_payload)
    assert r_nba == {"MEM": {"1", "46"}, "DAL": {"25"}} and m_nba == {"MEM": True, "DAL": True}

    # ESPN queried FIRST (never touches stats.nba.com when ESPN succeeds) + v2 cache invalidates old v1 online cache
    seen_urls: list[str] = []
    espn_sb_ok = {
        "events": [{
            "id": "401766463",
            "competitions": [{"competitors": [{"team": {"abbreviation": "DAL"}}, {"team": {"abbreviation": "MEM"}}]}],
        }]
    }

    def _mock_espn_first(url, timeout_sec, headers=None):
        seen_urls.append(url)
        if "site.api.espn.com" in url:
            return espn_sb_ok
        if "site.web.api.espn.com" in url:
            return espn_played_payload
        raise AssertionError(f"stats.nba.com must NOT be queried before ESPN succeeds: {url}")

    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        cdir = tmp_root / "bin" / "data" / "cache" / "_rosters_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        # Seed stale v1 online cache tainted with DNP #10
        (cdir / "2025-04-18_MEM.json").write_text(
            json.dumps({"date": "2025-04-18", "team": "MEM", "source": "espn", "jerseys": ["1", "10", "22", "46"]}),
            encoding="utf-8",
        )
        with mock.patch.object(ro, "_http_get_json", side_effect=_mock_espn_first):
            got_mem = jv4._get_soft_roster_prior_compat(
                team_code="MEM",
                mode="auto",
                project_root=tmp_root,
                game_date="2025-04-18",
                opponent_code="DAL",
            )
        assert got_mem == {"1", "22", "46"}, f"Expected played-only ESPN fetch ignoring v1 DNP cache, got {got_mem}"
        assert len(seen_urls) == 2 and "espn.com" in seen_urls[0] and "espn.com" in seen_urls[1]
        v2_file = cdir / "2025-04-18_MEM_v2.json"
        assert v2_file.is_file(), "Expected v2 boxscore cache file written"
        v2_data = json.loads(v2_file.read_text(encoding="utf-8"))
        assert v2_data["schema_version"] == ro.BOXSCORE_CACHE_SCHEMA_VERSION and v2_data["played_only"] is True
        # Offline env guard prevents online fetch
        with mock.patch.dict(os.environ, {"BASKETVISION_OFFLINE_ROSTERS": "1"}):
            with mock.patch.object(ro, "_http_get_json", side_effect=AssertionError("Must not call HTTP in offline env")):
                off_phx = jv4._get_soft_roster_prior_compat("PHX", mode="auto", project_root=tmp_root, game_date="2025-01-29")
                assert off_phx is not None and "00" in off_phx

    # --- 2. strong_2d_ocr guard (never overrides in-prior or >=2x-frequent 1d/CNN read) &
    #        opponent-exclusive guard in Stage 5 & Stage 6 (MEM #25, MIA #00/#28 blocked; SAC #99 kept) ---
    segs, probs, ocr = [], {}, {}
    rd, rp, rh, rt = {}, {}, {}, {}
    players_mem = ["1", "12", "13", "14", "22", "46"]
    dino_m = {p: rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32) for p in players_mem}
    part_m = {
        p: {pk: rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            for pk, dim in (("shoe", 24), ("shin", 24), ("arm", 20), ("head", 8))}
        for p in players_mem
    }

    def _add_m(si, f0, f1, true_p, pred_num, pred_p, p_blank=0.04, ocr_d=None, noisy_parts=False):
        sid = len(segs)
        segs.append(jv4.Segment(seg_id=sid, tid=8000 + sid, shot_idx=si, team=2, first=f0, last=f1))
        probs[sid] = _make_prob_vec(pred_num, top_p=pred_p, p_blank=p_blank)
        if ocr_d:
            ocr[sid] = ocr_d
        dv = dino_m[true_p] + 0.12 * rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)
        rd[sid] = dv / np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        if noisy_parts:
            # Dilute c_phi while keeping centered DINOv2 high (mimics real MEM #18/#48 vs #46)
            rp[sid] = {
                pk: rng.normal(0.0, 1.0, size=part_m[true_p][pk].shape).astype(np.float32)
                for pk in jv4.PART_KEYS
            }
        else:
            rp[sid] = {
                pk: (part_m[true_p][pk] + 0.10 * rng.normal(0.0, 1.0, size=part_m[true_p][pk].shape)).astype(np.float32)
                for pk in jv4.PART_KEYS
            }
        rh[sid] = (1.96 + 0.03 * players_mem.index(true_p), True)
        rt[sid] = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
        return sid

    shots_m = [[si * 1200, si * 1200 + 1000] for si in range(10)]
    # Core 2-digit starters #12, #13, #14, #46 across 8 shots (so #12/#13/#14 enter strong_2d_nums -> #1 is partial_1d!)
    for si in range(8):
        b = si * 1200
        for num in ("12", "13", "14"):
            _add_m(si, b, b + 300, num, num, 0.92, ocr_d={num: [(0, 0.95), (1, 0.92)]})
        # On shot 4, #46 gets a noisy unlisted '48' OCR slightly higher conf than '46' -> must NOT override #46!
        o46 = {"48": [(0, 0.90), (1, 0.89), (2, 0.88), (3, 0.87)], "46": [(0, 0.85), (1, 0.84), (2, 0.84), (3, 0.83)]} if si == 4 else {"46": [(0, 0.96), (1, 0.94)]}
        _add_m(si, b, b + 300, "46", "46", 0.35 if si == 4 else 0.90, p_blank=0.10 if si == 4 else 0.04, ocr_d=o46)

    # Fix 3a: MEM #1 (Scotty Pippen Jr., in-prior partial_1d because '1' in '12'/'13'/'14'):
    # 3 shots, dur=22s >= 15s, max_p=0.83 (< 0.86, >= 0.78), 0 OCR -> MUST be recovered!
    _add_m(0, 400, 400 + 498, "1", "1", 0.54, p_blank=0.30)
    _add_m(1, 1600, 1600 + 354, "1", "1", 0.83, p_blank=0.06)
    _add_m(2, 2800, 2800 + 462, "1", "1", 0.68, p_blank=0.20)

    # Fix 3b: MEM #22 (Desmond Bane, dark-jersey in-prior):
    # 2 shots, 3 non-overlapping segs, dur=23.2s >= 18s, max_p=0.64 (< 0.80, >= 0.60), 0 OCR -> MUST be recovered!
    _add_m(5, 6400, 6400 + 444, "22", "22", 0.55, p_blank=0.23)
    _add_m(5, 6860, 6860 + 444, "22", "22", 0.64, p_blank=0.22)
    _add_m(7, 8800, 8800 + 504, "22", "22", 0.56, p_blank=0.30)

    # Fix 1b: Opponent-exclusive DAL #25 leaked into MEM across 4 shots with crisp 2-digit OCR -> MUST BE BLOCKED in Stage 5 & 6!
    opp_leak_sids = []
    for si in (1, 3, 5, 6):
        b = si * 1200 + 750
        opp_leak_sids.append(
            _add_m(si, b, b + 360, "14", "25", 0.85, p_blank=0.08, ocr_d={"25": [(0, 0.96), (1, 0.95), (2, 0.94)]})
        )

    # Fix 4a: Unlisted confusable weak class MEM #18 (same DINOv2 as #46, noisy parts diluting c_phi, cooc==0, WITH OCR hits) ->
    # MUST be merged into #46 via DINOv2-gated alias merger (even though ocr_ag > 0 and c_phi < 0.52)!
    assert jv4.are_confusable_jerseys("46", "18")
    _add_m(8, 10000, 10000 + 220, "46", "18", 0.87, p_blank=0.08, ocr_d={"18": [(0, 0.91), (1, 0.90)]}, noisy_parts=True)
    _add_m(9, 11200, 11200 + 280, "46", "18", 0.75, p_blank=0.08, ocr_d={"18": [(0, 0.95), (1, 0.93)]}, noisy_parts=True)

    fb_m = jv4.whiten_team_features(segs, rd, rp, rh, rt)
    mem_prior = {"1", "5", "7", "8", "12", "13", "14", "22", "30", "35", "45", "46"}
    dal_prior = {"0", "00", "2", "3", "10", "13", "16", "21", "25", "26", "31"}
    sp_mem = jv4.PerGamePlayerSpecialist(
        team_id=2, team_code="MEM", roster_prior_mode="auto",
        soft_prior=mem_prior, opp_prior=dal_prior, allow_online=False,
    )
    sp_mem.fit_em(segs, probs, ocr, fb_m, n_shots=10, fps=fps, n_rounds=2)
    assert {"1", "12", "13", "14", "22", "46"}.issubset(sp_mem.active_roster), (
        f"Expected MEM #1/#22/#46 recovered in active_roster, got {sorted(sp_mem.active_roster)}"
    )
    assert "25" not in sp_mem.active_roster, f"Opponent-exclusive DAL #25 leaked into MEM active_roster: {sp_mem.active_roster}"
    assert "48" not in sp_mem.active_roster, f"Noisy unlisted #48 overrode in-prior #46: {sp_mem.active_roster}"
    assert "18" not in sp_mem.active_roster and sp_mem.alias_map.get("18") == "46", (
        f"Expected unlisted MEM #18 merged into #46 via DINOv2 alias merger: roster={sp_mem.active_roster}, alias={sp_mem.alias_map}"
    )

    ivs_m, st_m = jv4.solve_game_identities_and_trim(
        segs, probs, ocr, {2: sp_mem}, fb_m, shots_m, fps=fps,
        soft_priors={2: mem_prior}, opp_priors={2: dal_prior},
    )
    assert st_m["same_frame_duplicates"] == 0 and jv4.verify_zero_same_frame_duplicates(ivs_m) == 0
    assigned_mem_nums = {j for _, _, _, tm, j in ivs_m if tm == 2}
    assert "25" not in assigned_mem_nums, f"Opponent-exclusive DAL #25 dynamically entered Stage 6 cand_set: {assigned_mem_nums}"

    # --- 3. strong_2d_ocr >=2x-frequency 1-digit protection (MIN #5 vs '15', even in mode='off') ---
    segs_min, probs_min, ocr_min = [], {}, {}
    for si in range(8):
        b = si * 1000
        segs_min.append(jv4.Segment(seg_id=si, tid=9000 + si, shot_idx=si, team=1, first=b, last=b + 480))
        probs_min[si] = _make_prob_vec("5", top_p=0.65, p_blank=0.02)
        if si in (2, 5):
            # 16 hits of '5' vs 3 hits of '15' -> MUST NOT override '5' with '15'!
            ocr_min[si] = {"5": [(k, 0.94) for k in range(16)], "15": [(0, 0.96), (1, 0.95), (2, 0.94)]}
    empty_fb1 = {"phi": {}, "dino_centered": {}, "dino_pair_stats": {1: (0.0, 0.12)}, "parts": {}, "heights": {}, "torso_centered": {}}
    sp_min_off = jv4.PerGamePlayerSpecialist(team_id=1, team_code="MIN", roster_prior_mode="off", allow_online=False)
    r_min_off, _ = sp_min_off.discover_roster_and_anchors(segs_min, probs_min, ocr_min, empty_fb1, n_shots=8, fps=fps)
    assert "5" in r_min_off and "15" not in r_min_off, f"2D OCR '15' overrode >=2x-frequent 1D '5': {r_min_off}"

    # --- 4. #0 vs #00 co-play (PHX) + crisp 1-shot in-prior cameo (PHX #00, MIA #12) ---
    segs_phx, probs_phx, ocr_phx = [], {}, {}
    sid_p = 0
    for si in range(8):
        b = si * 1000
        # #00 strong across 4 shots so it enters strong_2d_nums; #0 plays alongside with OCR '0' and max_p=0.82
        if si < 4:
            segs_phx.append(jv4.Segment(seg_id=sid_p, tid=9100 + sid_p, shot_idx=si, team=2, first=b, last=b + 300))
            probs_phx[sid_p] = _make_prob_vec("00", top_p=0.92, p_blank=0.02)
            ocr_phx[sid_p] = {"00": [(0, 0.94), (1, 0.91)]}
            sid_p += 1
        if si in (0, 2, 4):
            segs_phx.append(jv4.Segment(seg_id=sid_p, tid=9200 + sid_p, shot_idx=si, team=2, first=b + 350, last=b + 650))
            probs_phx[sid_p] = _make_prob_vec("0", top_p=0.82, p_blank=0.04)
            ocr_phx[sid_p] = {"0": [(0, 0.93), (1, 0.91)]}
            sid_p += 1
    # Crisp 1-shot in-prior cameo #21 (5.0s, max_p=0.91, OCR '21' @ 0.88)
    segs_phx.append(jv4.Segment(seg_id=sid_p, tid=9300, shot_idx=7, team=2, first=7500, last=7500 + 300))
    probs_phx[sid_p] = _make_prob_vec("21", top_p=0.91, p_blank=0.04)
    ocr_phx[sid_p] = {"21": [(0, 0.88), (1, 0.87)]}

    phx_prior = {"0", "00", "1", "2", "3", "8", "21", "22", "35"}
    sp_phx = jv4.PerGamePlayerSpecialist(
        team_id=2, team_code="PHX", roster_prior_mode="auto", soft_prior=phx_prior, allow_online=False,
    )
    r_phx, _ = sp_phx.discover_roster_and_anchors(segs_phx, probs_phx, ocr_phx, empty_fb1, n_shots=8, fps=fps)
    assert {"0", "00", "21"}.issubset(r_phx), f"#0/#00 co-play or crisp 1-shot cameo #21 failed: {r_phx}"

    # --- 5. Targeted Stage 6 open-set CNN veto (prevents PHX #00 -> #35 KD when #00 unadmitted) ---
    class _ClosedSpecMock:
        def __init__(self, rs_val: float):
            self.active_roster = {"35", "1"}
            self.soft_prior = phx_prior
            self.opp_prior = None
            self.alias_map = {}
            self._rs = rs_val

        def predict_probs(self, sid, fb):
            return {"35": 0.78, "1": 0.22}, {"35": self._rs, "1": -0.10}

    seg_veto = jv4.Segment(seg_id=0, tid=9400, shot_idx=0, team=2, first=100, last=440)
    p_veto = {0: _make_prob_vec("00", top_p=0.95, p_blank=0.02)}
    # rs=0.34 < 0.52 and po('35') < 0.12 -> MUST VETO assigning PHX #00 to #35 KD!
    ivs_v1, st_v1 = jv4.solve_game_identities_and_trim(
        [seg_veto], p_veto, {}, {2: _ClosedSpecMock(rs_val=0.34)}, empty_fb1,
        [[0, 500], [600, 1100], [1200, 1700], [1800, 2300]], fps=fps, soft_priors={2: phx_prior},
    )
    assert not any(tid == 9400 for tid, _, _, _, _ in ivs_v1), f"Targeted Stage 6 veto failed (misassigned #00 -> {ivs_v1})"
    assert st_v1["same_frame_duplicates"] == 0
    # When rs=0.58 >= 0.52 (extremely strong specialist override), assignment IS permitted
    ivs_v2, _ = jv4.solve_game_identities_and_trim(
        [seg_veto], p_veto, {}, {2: _ClosedSpecMock(rs_val=0.58)}, empty_fb1,
        [[0, 500], [600, 1100], [1200, 1700], [1800, 2300]], fps=fps, soft_priors={2: phx_prior},
    )
    assert any(tid == 9400 and j == "35" for tid, _, _, _, j in ivs_v2), f"High rs>=0.52 should allow override: {ivs_v2}"

    print("PASS [k] Tier-1 Pass C fixes: played-only ESPN-first boxscore, opp-leak/2d-OCR guards, dark/1-shot/#0-vs-#00, DINOv2 alias & Stage 6 veto")


def main():
    tests = [
        test_crossing_id_switch_splitting,
        test_crop_quality_gating_and_rejection,
        test_whitened_multicue_specialist_and_em,
        test_nonoverlapping_shot_and_lineup_closure,
        test_interval_trimming_zero_duplicates,
        test_soft_roster_prior_auto_vs_off,
        test_alias_pruning_and_partial_ocr_guard,
        test_dark_city_single_digit_starter_preservation_and_partial_rejection,
        test_crowder_99_agreement_unlisted_veto_and_roster15,
        test_cache_signatures_dark_neutral_body_parts_and_rosters,
        test_tier1_pass_c_boxscore_oppleak_dark_cameo_alias_and_veto,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        fn()
    print(f"ALL {len(tests)}/{len(tests)} Pass C v4 unit tests PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
