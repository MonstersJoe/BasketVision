"""Unit tests for Safe Hybrid v3 Pass B ghost-bridge guards, damped monotone Hermite,
split-on-reject (holes == 0), stride-aware open-air corridor check, and balanced on-court ranking.
"""
import sys
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fullgame_upgrade_v2 as fgu


def _make_homography_identity_scale(ppm: float = 40.0, ox: float = 100.0, oy: float = 80.0) -> np.ndarray:
    """Simple court(m) -> image(px) homography for synthetic Pass B tests."""
    return np.array(
        [
            [ppm, 0.0, ox],
            [0.0, ppm, oy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_obs(
    fi: int,
    cx: float,
    cy: float,
    conf: float = 0.85,
    bw: float = 70.0,
    bh: float = 160.0,
    ppm: float = 40.0,
    ox: float = 100.0,
    oy: float = 80.0,
) -> tuple:
    """Create a Pass B obs tuple (fi, bx, by, bw, bh, fx, fy, cx, cy, conf) in px & court meters."""
    fx = ox + cx * ppm
    fy = oy + cy * ppm
    bx = fx - 0.5 * bw
    by = fy - bh
    return (int(fi), float(bx), float(by), float(bw), float(bh), float(fx), float(fy), float(cx), float(cy), float(conf))


def _make_det(
    cx: float,
    cy: float,
    conf: float = 0.85,
    ts: float = 0.90,
    lab: np.ndarray | None = None,
    cref=None,
    bw: float = 70.0,
    bh: float = 160.0,
    ppm: float = 40.0,
    ox: float = 100.0,
    oy: float = 80.0,
) -> tuple:
    """Create a projected detection tuple (bx, by, bw, bh, fx, fy, cx, cy, cf, ts, lab, cref)."""
    fx = ox + cx * ppm
    fy = oy + cy * ppm
    bx = fx - 0.5 * bw
    by = fy - bh
    if lab is None:
        lab = np.array([210.0, 128.0, 128.0], dtype=np.float32) if ts >= 0 else np.array([50.0, 128.0, 128.0], dtype=np.float32)
    return (float(bx), float(by), float(bw), float(bh), float(fx), float(fy), float(cx), float(cy), float(conf), float(ts), lab, cref)


def _assert_zero_holes(frame_tracks: dict, track_meta: dict) -> None:
    """Verify ZERO internal df > 1 holes inside every emitted track ID."""
    frames_by_tid: dict[int, list[int]] = {}
    for fi, tlist in frame_tracks.items():
        for rec in tlist:
            frames_by_tid.setdefault(int(rec[0]), []).append(int(fi))
    assert set(frames_by_tid.keys()) == set(track_meta.keys()), (
        f"track_meta keys mismatch: {set(frames_by_tid.keys())} vs {set(track_meta.keys())}"
    )
    for tid, fs in frames_by_tid.items():
        fs.sort()
        for k in range(1, len(fs)):
            assert fs[k] == fs[k - 1] + 1, f"Internal hole in tid={tid}: {fs[k - 1]} -> {fs[k]}"
        assert fs[0] == track_meta[tid]["first"] and fs[-1] == track_meta[tid]["last"]


def test_a_cross_court_gap_rejected_and_split_zero_holes():
    """(a) 2.2 s / 5.4 m cross-court gap (F 19802 tid=164 style) rejected & split with holes == 0."""
    fps = 60.0
    stride = 2
    bridge_gap = max(12, int(round(1.35 * fps)))  # 81 f
    est_thr = max(4, int(round(0.15 * fps)))      # 9 f

    # Segment 1: frames 100..124 (every 2f), moving near (6.5, 7.3)
    obs1 = [_make_obs(fi, 7.0 - 0.02 * (fi - 100), 8.0 - 0.03 * (fi - 100), conf=0.85) for fi in range(100, 126, 2)]
    # 2.2s gap (132 frames) & 5.4m jump -> Segment 2: frames 256..280 near (11.75, 5.90)
    obs2 = [_make_obs(fi, 11.75 - 0.01 * (fi - 256), 5.90, conf=0.88) for fi in range(256, 282, 2)]
    segs = fgu._bridge_hermite(obs1 + obs2, bridge_gap, est_thr, fps=fps, filtered_dets_by_frame={}, fw=1280)
    assert len(segs) == 2, f"Expected 2 split segments, got {len(segs)}"
    for sub_obs, dense in segs:
        assert len(dense) >= len(sub_obs)
        for k in range(1, len(dense)):
            assert dense[k][0] == dense[k - 1][0] + 1, f"Hole inside split dense segment: {dense[k-1][0]}->{dense[k][0]}"
        assert all(rec[10] == 0 for rec in dense), "Expected 0 est_fl==1 ghost frames across rejected 2.2s gap"

    # End-to-end track_shot_bytetrack verification: also verify crop_ref_entries slicing & holes == 0
    H = _make_homography_identity_scale()
    cA = np.array([210.0, 128.0, 128.0], dtype=np.float32)
    cB = np.array([50.0, 128.0, 128.0], dtype=np.float32)
    shot_frames = list(range(100, 290, stride))
    fwd_h_map = {fi: H for fi in shot_frames}
    det_by_frame = {fi: [] for fi in shot_frames}
    # Add 3 stable interior reference players so median height filter has solid median
    for fi in shot_frames:
        det_by_frame[fi].append(_make_det(18.0, 4.0, ts=-0.9))
        det_by_frame[fi].append(_make_det(20.0, 10.0, ts=-0.9))
        det_by_frame[fi].append(_make_det(22.0, 7.0, ts=-0.9))
    for i, fi in enumerate(range(100, 146, stride)):
        det_by_frame[fi].append(_make_det(6.5, 7.3, ts=0.9, cref=(0, i, 1)))
    for i, fi in enumerate(range(278, 290, stride)):  # 2.2s gap (134f), 5.4m away
        det_by_frame[fi].append(_make_det(11.75, 5.90, ts=0.9, cref=(0, 100 + i, 1)))

    frame_tracks, track_meta, _, _, _ = fgu.track_shot_bytetrack(
        shot_frames, det_by_frame, 1, (cA, cB), fwd_h_map, fps=fps, stride=stride, fw=1280
    )
    _assert_zero_holes(frame_tracks, track_meta)
    # No team-1 track should span frame 200 (the empty-floor gap midpoint)
    team1_mid = [r for r in frame_tracks.get(200, []) if r[10] == 1]
    assert len(team1_mid) == 0, f"Ghost team-1 track bridged across empty 2.2s/5.4m gap at f=200: {team1_mid}"


def test_b_noisy_endpoint_blink_preserved_without_overshoot():
    """(b) 0.27 s / 0.50 m noisy-endpoint blink (DAL #25 style) preserved with zero Hermite overshoot."""
    fps = 60.0
    bridge_gap = max(12, int(round(1.35 * fps)))
    est_thr = max(4, int(round(0.15 * fps)))

    # Pre-gap observations moving gently +x, WITH a huge 2-frame footpoint noise spike right before dropout
    # (raw 2-frame diff = +0.40 m / 0.033s = +12 m/s, -0.35 m / 0.033s = -10.5 m/s!)
    obs = [
        _make_obs(100, 1.00, 0.70, conf=0.80),
        _make_obs(102, 1.03, 0.69, conf=0.80),
        _make_obs(104, 1.06, 0.68, conf=0.80),
        _make_obs(106, 1.09, 0.67, conf=0.80),
        _make_obs(108, 1.12, 0.66, conf=0.80),
        _make_obs(110, 0.78, 0.98, conf=0.60),  # sudden 2-frame foot jitter opposite direction
        _make_obs(112, 1.18, 0.63, conf=0.50),  # last obs before 16-frame (0.267 s) blink
        # Gap = 16 frames (0.267 s), displacement ~0.50 m -> (1.65, 0.45)
        _make_obs(128, 1.65, 0.45, conf=0.55),
        _make_obs(130, 1.98, 0.10, conf=0.65),  # sudden 2-frame noise spike right after reappearance
        _make_obs(132, 1.71, 0.44, conf=0.80),
        _make_obs(134, 1.74, 0.43, conf=0.80),
        _make_obs(136, 1.77, 0.42, conf=0.80),
        _make_obs(138, 1.80, 0.41, conf=0.80),
        _make_obs(140, 1.83, 0.40, conf=0.80),
    ]
    segs = fgu._bridge_hermite(obs, bridge_gap, est_thr, fps=fps, filtered_dets_by_frame={}, fw=1280)
    assert len(segs) == 1, f"Expected brief 0.27s blink to remain single bridged track, got {len(segs)} splits"
    _, dense = segs[0]
    bridge_recs = [r for r in dense if 113 <= r[0] <= 127]
    assert len(bridge_recs) == 15
    x0, x1 = 1.18, 1.65
    y0, y1 = 0.63, 0.45
    for rec in bridge_recs:
        fm, _, _, _, _, _, _, cx, cy, cf, is_est, dur_s = rec
        assert is_est == 1
        assert abs(dur_s - (16.0 / fps)) < 1e-6 and dur_s <= 0.30
        assert abs(cf - min(0.50, 0.55) * 0.65) < 1e-6, f"Confidence should decay to min*0.65, got {cf}"
        # Strict monotone bounds: zero Hermite overshoot past endpoint envelope (+ tiny 1cm numerical tolerance)
        assert min(x0, x1) - 0.02 <= cx <= max(x0, x1) + 0.02, f"X overshoot at f={fm}: cx={cx:.3f} outside [{x0},{x1}]"
        assert min(y0, y1) - 0.02 <= cy <= max(y0, y1) + 0.02, f"Y overshoot at f={fm}: cy={cy:.3f} outside [{y1},{y0}]"
        fl = fgu.encode_track_flags(is_est, dur_s, on_court=True, occluded=False)
        assert fl == (1 | 2 | 16), f"Brief <=0.30s blink must have visible=1,onCourt=1,replayEstimated=1 (0x13), got {fl:#x}"


def test_c_paint_occlusion_bridged_hidden_video_smooth_minimap():
    """(c) 0.65 s / 1.1 m paint occlusion bridged with visible=0, onCourt=1, replayEstimated=1 (bit3 unset)."""
    fps = 60.0
    stride = 2
    H = _make_homography_identity_scale()
    cA = np.array([210.0, 128.0, 128.0], dtype=np.float32)
    cB = np.array([50.0, 128.0, 128.0], dtype=np.float32)

    shot_frames = list(range(100, 260, stride))
    fwd_h_map = {fi: H for fi in shot_frames}
    det_by_frame = {fi: [] for fi in shot_frames}

    # Occluder (team 2) standing in the paint at (5.5, 7.6) throughout + 2 extra interior anchors
    for fi in shot_frames:
        det_by_frame[fi].append(_make_det(5.5, 7.6, ts=-0.9))
        det_by_frame[fi].append(_make_det(16.0, 5.0, ts=-0.9))
        det_by_frame[fi].append(_make_det(19.0, 10.0, ts=-0.9))

    # Player (team 1) moves behind occluder: visible 100..140, occluded 0.65s (~39f: 141..179), visible 180..258
    for fi in range(100, 142, stride):
        det_by_frame[fi].append(_make_det(4.9 + 0.005 * (fi - 100), 7.5, ts=0.9))
    for fi in range(180, 260, stride):
        det_by_frame[fi].append(_make_det(6.2 + 0.005 * (fi - 180), 7.7, ts=0.9))

    frame_tracks, track_meta, _, _, _ = fgu.track_shot_bytetrack(
        shot_frames, det_by_frame, 1, (cA, cB), fwd_h_map, fps=fps, stride=stride, fw=1280
    )
    _assert_zero_holes(frame_tracks, track_meta)

    mid_t1 = [r for r in frame_tracks.get(160, []) if r[10] == 1]
    assert len(mid_t1) == 1, f"Expected 0.65s/1.1m paint occlusion to be bridged at f=160, got {mid_t1}"
    rec = mid_t1[0]
    est_fl = int(rec[12])
    dur_s = float(rec[13])
    assert est_fl == 1 and dur_s > 0.30, f"Expected est_fl=1, dur_s>0.30, got est_fl={est_fl}, dur_s={dur_s}"
    fl = fgu.encode_track_flags(est_fl, dur_s, on_court=True, occluded=False)
    assert (fl & 1) == 0, f"Medium/long bridge must have visible=0, got fl={fl:#x}"
    assert (fl & 2) == 2, f"Expected onCourt=1, got fl={fl:#x}"
    assert (fl & 8) == 0, f"bit3 positionEstimated must NOT be set, got fl={fl:#x}"
    assert (fl & 16) == 16, f"Expected replayEstimated=1, got fl={fl:#x}"


def test_d_stride2_open_air_moving_bridge_suppressed():
    """(d) 0.80 s / 2.5 m open-air moving bridge suppressed cleanly on stride=2."""
    fps = 60.0
    stride = 2
    bridge_gap = max(12, int(round(1.35 * fps)))
    est_thr = max(4, int(round(0.15 * fps)))

    # Player obs before/after a 0.80s (48f) / 2.5m gap across empty mid-court (10.0 -> 12.5, y=7.5)
    obs1 = [_make_obs(fi, 10.0, 7.5, conf=0.85) for fi in range(100, 122, stride)]  # ends at f=120
    obs2 = [_make_obs(fi, 12.5, 7.5, conf=0.85) for fi in range(168, 190, stride)]  # starts at f=168 (gap=48f=0.80s, dist=2.5m)

    # Stride=2 filtered_dets_by_frame (EVEN frames only!): distant players at (22.0, 12.0), ZERO players near (10..12.5, 7.5)
    filtered_empty_corridor = {fi: [_make_det(22.0, 12.0, ts=-0.9)] for fi in range(100, 192, stride)}
    segs_open = fgu._bridge_hermite(
        obs1 + obs2, bridge_gap, est_thr, fps=fps, filtered_dets_by_frame=filtered_empty_corridor, fw=1280
    )
    assert len(segs_open) == 2, f"Expected stride=2 0.8s/2.5m open-air bridge to be rejected & split, got {len(segs_open)}"
    for _, dense in segs_open:
        for k in range(1, len(dense)):
            assert dense[k][0] == dense[k - 1][0] + 1

    # Control: put an actual occluder along the corridor (within 1.55m on >=60% of stride=2 frames) -> bridge ALLOWED
    filtered_occluded_corridor = {}
    for fi in range(100, 192, stride):
        u = np.clip((fi - 120) / 48.0, 0.0, 1.0)
        filtered_occluded_corridor[fi] = [_make_det(10.0 + 2.5 * u, 7.8, ts=-0.9)]
    segs_occ = fgu._bridge_hermite(
        obs1 + obs2, bridge_gap, est_thr, fps=fps, filtered_dets_by_frame=filtered_occluded_corridor, fw=1280
    )
    assert len(segs_occ) == 1, f"Expected occluded 0.8s/2.5m bridge to stay bridged, got {len(segs_occ)}"

    # End-to-end track_shot_bytetrack check on stride=2 with empty corridor: reconnect must NOT bridge across open air
    H = _make_homography_identity_scale()
    cA = np.array([210.0, 128.0, 128.0], dtype=np.float32)
    cB = np.array([50.0, 128.0, 128.0], dtype=np.float32)
    shot_frames = list(range(100, 240, stride))
    fwd_h_map = {fi: H for fi in shot_frames}
    det_by_frame = {fi: [_make_det(20.0, 4.0, ts=-0.9), _make_det(22.0, 10.0, ts=-0.9), _make_det(24.0, 7.0, ts=-0.9)] for fi in shot_frames}
    for fi in range(100, 142, stride):
        det_by_frame[fi].append(_make_det(10.0, 7.5, ts=0.9))
    for fi in range(190, 240, stride):  # gap=50f=0.83s, dist=2.5m, open corridor
        det_by_frame[fi].append(_make_det(12.5, 7.5, ts=0.9))
    ft, tm, _, _, _ = fgu.track_shot_bytetrack(shot_frames, det_by_frame, 1, (cA, cB), fwd_h_map, fps=fps, stride=stride, fw=1280)
    _assert_zero_holes(ft, tm)
    assert len([r for r in ft.get(166, []) if r[10] == 1]) == 0, "Open-air 0.83s/2.5m bridge was NOT suppressed in track_shot_bytetrack"


def test_e_rank_key_long_bridge_yields_short_blink_keeps_lock():
    """(e) >0.30 s bridge yields to real interior player (WAS #13 style), while <=0.30 s brief blink keeps incumbent lock."""
    # tuple = (tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, tlen, est_fl, bridge_dur_s)
    # Case 1: 4 real incumbents + 1 long (>0.30s) incumbent ghost (tid=164) vs 1 real non-incumbent interior player (WAS #13, tid=169)
    tlist_long = [
        (161, 840, 237, 77, 160, 871, 394, 9.65, 5.90, 0.91, 1, 200, 0, 0.0),
        (163, 465, 275, 100, 172, 526, 444, 6.40, 9.40, 0.86, 1, 200, 0, 0.0),
        (165, 330, 172, 74, 148, 368, 320, 2.36, 3.63, 0.90, 1, 200, 0, 0.0),
        (171, 477, 360, 76, 180, 516, 538, 7.25, 12.38, 0.51, 1, 200, 0, 0.0),
        (164, 649, 264, 91, 142, 699, 407, 10.95, 10.96, 0.41, 1, 500, 1, 0.65),  # incumbent >0.30s bridge
        (169, 220, 333, 81, 164, 263, 496, 4.35, 12.00, 0.89, 1, 150, 0, 0.0),    # real WAS #13 (not incumbent)
    ]
    prev_on = {161, 163, 165, 171, 164}
    _, _, on_set = fgu.select_on_court_indices(tlist_long, prev_on)
    on_tids = {tlist_long[i][0] for i in on_set}
    assert 169 in on_tids, f"Real interior player WAS #13 (tid=169) must win over >0.30s bridge; on_tids={on_tids}"
    assert 164 not in on_tids, f">0.30s bridge tid=164 must yield to real interior player; on_tids={on_tids}"

    # Case 2: 4 real incumbents + 1 brief <=0.30s incumbent blink (DAL #25, tid=168) vs 1 non-incumbent 6th candidate (tid=199)
    tlist_short = [
        (160, 406, 361, 94, 189, 456, 547, 6.85, 12.99, 0.81, 2, 200, 0, 0.0),
        (166, 1070, 235, 82, 167, 1105, 403, 12.45, 5.62, 0.91, 2, 200, 0, 0.0),
        (167, 518, 331, 81, 173, 559, 503, 7.39, 11.29, 0.87, 2, 200, 0, 0.0),
        (170, 149, 300, 71, 162, 178, 462, 2.88, 10.79, 0.87, 2, 200, 0, 0.0),
        (168, 345, 126, 61, 146, 383, 271, 1.40, 0.54, 0.32, 2, 180, 1, 0.27),   # incumbent <=0.30s blink
        (199, 600, 300, 75, 165, 637, 465, 10.0, 8.00, 0.88, 2, 300, 0, 0.0),    # non-incumbent 6th candidate
    ]
    prev_on_b = {160, 166, 167, 170, 168}
    _, _, on_set_b = fgu.select_on_court_indices(tlist_short, prev_on_b)
    on_tids_b = {tlist_short[i][0] for i in on_set_b}
    assert 168 in on_tids_b, f"Brief <=0.30s blink incumbent tid=168 must keep Schmitt lock; on_tids={on_tids_b}"
    assert 199 not in on_tids_b, f"Non-incumbent tid=199 should not cause churn during <=0.30s blink; on_tids={on_tids_b}"

    # Verify flag encoding for all 3 regimes
    assert fgu.encode_track_flags(0, 0.0, True, False) == (1 | 2)
    assert fgu.encode_track_flags(1, 0.27, True, False) == (1 | 2 | 16)
    assert fgu.encode_track_flags(1, 0.65, True, False) == (2 | 16)
    assert fgu.encode_track_flags(1, 0.65, True, True) == (2 | 4 | 16)


def test_f_clone_absorption_eliminates_duplicate_6th_man():
    """(f) Twin-clone absorption folds same-team duplicate detections into parent and keeps distinct players."""
    fps = 60.0
    # Parent track A (team 2) has a brief gap at frames 120..140 while clone B grabs those exact boxes
    obs_a = (
        [_make_obs(fi, 20.0, 8.0, conf=0.88) for fi in range(100, 120, 2)]
        + [_make_obs(fi, 20.0, 8.0, conf=0.88) for fi in range(142, 200, 2)]
    )
    obs_b = [_make_obs(fi, 20.02, 8.01, conf=0.84) for fi in range(118, 144, 2)]
    # Distinct opponent C standing 1.2m away (must NOT be absorbed)
    obs_c = [_make_obs(fi, 21.2, 8.0, conf=0.86) for fi in range(100, 160, 2)]
    tr_a = {"id": 1, "team": 2, "obs": obs_a, "crop_refs": [(0, 1, 1)], "crop_ref_entries": [(100, (0, 1, 1))]}
    tr_b = {"id": 2, "team": 2, "obs": obs_b, "crop_refs": [(0, 2, 1)], "crop_ref_entries": [(126, (0, 2, 1))]}
    tr_c = {"id": 3, "team": 1, "obs": obs_c, "crop_refs": [], "crop_ref_entries": []}

    dedup = fgu._absorb_clone_tracks([tr_a, tr_b, tr_c], fps=fps)
    tids = {t["id"] for t in dedup}
    assert tids == {1, 3}, f"Expected clone tid=2 absorbed and distinct opponent tid=3 kept, got {tids}"
    parent = next(t for t in dedup if t["id"] == 1)
    p_fs = {int(o[0]) for o in parent["obs"]}
    assert 126 in p_fs and 130 in p_fs, "Absorbed clone observations should fill parent's gap"
    assert (0, 2, 1) in parent["crop_refs"], "Same-team clone crop_ref should fold into parent"


def main():
    tests = [
        ("test_a_cross_court_gap_rejected_and_split_zero_holes", test_a_cross_court_gap_rejected_and_split_zero_holes),
        ("test_b_noisy_endpoint_blink_preserved_without_overshoot", test_b_noisy_endpoint_blink_preserved_without_overshoot),
        ("test_c_paint_occlusion_bridged_hidden_video_smooth_minimap", test_c_paint_occlusion_bridged_hidden_video_smooth_minimap),
        ("test_d_stride2_open_air_moving_bridge_suppressed", test_d_stride2_open_air_moving_bridge_suppressed),
        ("test_e_rank_key_long_bridge_yields_short_blink_keeps_lock", test_e_rank_key_long_bridge_yields_short_blink_keeps_lock),
        ("test_f_clone_absorption_eliminates_duplicate_6th_man", test_f_clone_absorption_eliminates_duplicate_6th_man),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"ALL {len(tests)}/{len(tests)} Pass B ghost-guard tests PASSED.")


if __name__ == "__main__":
    main()
