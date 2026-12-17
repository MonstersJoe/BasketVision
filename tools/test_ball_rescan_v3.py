"""Unit tests for Stage 2 (`rescan_v3`) and Stage 3 wiring in `tools/fullgame_upgrade_v2.py`.

Covers:
  1. `MjpgFrameReader` + `iter_rescan_frames_bgr`: O(1) random-access decode from
     `frames.mjpg` + `frames.idx` (zero VideoCapture), unique-keyframe flag checks,
     malformed-index handling, resolution-mismatch guard, and graceful `VideoCapture`
     fallback when `frames.mjpg` / `frames.idx` is absent.
  2. `filter_rescan_v3_temporal_gate`: rejects isolated low-conf and high-conf/low-warmth
     single-frame FPs, rejects spatially/temporally distant pairs & same-frame-only hits,
     accepts 2-hit tracklets within +/-2*step & <=70 px, accepts Pass A/WASB neighbor
     support, and accepts single-frame high-confidence + high-warmth (`cf>=0.65 & wrm>=0.25`).
  3. `plan_rescan_v3_jobs`: strictly targets remaining >0.35 s mid-shot missing gaps only,
     NEVER rescans already-solved stationary holds (`est=1` in `pre_balls`) or shot edges,
     aligns to `step` parity, relaxes long >2.5 s gaps to `2*step`, and covers last-known
     / exit carrier when outside the main cluster crop at 1:1 native 700x490 resolution.
  4. `compute_rescan_v3_cache_key`: bumps version to `rescan_v3` and invalidates on any
     `ball_wasb3f_ckpt.pkl` change, WASB-3F toggle, or Pass B `on_court_tracks` change.
  5. Stage 3 graceful fallback (`resolve_ball_handler_onnx`, `predict_stage3_carrier_probs_safe`)
     and `load_existing_pass_bc_outputs` binary round-trip.
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fullgame_calib_v2 as fgc
import fullgame_upgrade_v2 as fgu


def _build_synthetic_mjpg_cache(
    cache_dir: Path,
    frames_bgr: list[np.ndarray],
    stride: int = 2,
    set_unique_flag: bool = True,
) -> None:
    """Write a synthetic FrameCache v2 `frames.mjpg` + `frames.idx` (`<QII` 16B/frame)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    offset = 0
    last_offset = 0
    last_size = 0
    idx_buf = bytearray()
    with open(cache_dir / "frames.mjpg", "wb") as f_pack:
        for fi, img in enumerate(frames_bgr):
            if fi == 0 or (fi % stride) == 0:
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                assert ok, f"JPEG encode failed at frame {fi}"
                data = enc.tobytes()
                f_pack.write(data)
                last_offset = offset
                last_size = len(data)
                offset += last_size
                idx_buf += struct.pack("<QII", last_offset, last_size, 1 if set_unique_flag else 0)
            else:
                idx_buf += struct.pack("<QII", last_offset, last_size, 0)
    (cache_dir / "frames.idx").write_bytes(idx_buf)


def _make_colored_frames(n_frames: int, w: int = 320, h: int = 180) -> list[np.ndarray]:
    """Generate distinct solid-BGR synthetic frames indexed by frame number."""
    out = []
    for fi in range(n_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = (fi * 17 + 20) % 240
        img[:, :, 1] = (fi * 31 + 40) % 240
        img[:, :, 2] = (fi * 47 + 60) % 240
        out.append(img)
    return out


def test_mjpg_reader_o1_random_access_and_fallback():
    """Verify O(1) `frames.mjpg` + `frames.idx` decode and graceful `VideoCapture` fallback."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        w, h, n_f = 320, 180, 20
        frames = _make_colored_frames(n_f, w=w, h=h)
        cache_dir = tmp_path / "cache_ok"
        _build_synthetic_mjpg_cache(cache_dir, frames, stride=2)

        # 1. Direct MjpgFrameReader O(1) random-access & uniqueness flags
        with fgu.MjpgFrameReader(cache_dir) as reader:
            assert reader.num_frames == n_f
            assert reader.is_unique(0) is True
            assert reader.is_unique(1) is False
            assert reader.is_unique(18) is True
            assert reader.is_unique(19) is False
            assert reader.read_bgr(-1) is None
            assert reader.read_bgr(n_f) is None

            for fi in (18, 4, 0, 12, 6):
                img = reader.read_bgr(fi)
                assert img is not None and img.shape == (h, w, 3)
                # JPEG lossy tolerance: median BGR within +/-4 of original solid color
                diff = np.abs(np.median(img.reshape(-1, 3), axis=0) - frames[fi][0, 0].astype(np.float64))
                assert float(diff.max()) <= 4.0, f"Color mismatch at fi={fi}: diff={diff}"

            # Odd aliased frame (flags=0) resolves cleanly to previous even keyframe
            img_odd = reader.read_bgr(5)
            assert img_odd is not None
            diff_odd = np.abs(np.median(img_odd.reshape(-1, 3), axis=0) - frames[4][0, 0].astype(np.float64))
            assert float(diff_odd.max()) <= 4.0

        # 2. iter_rescan_frames_bgr uses mjpg with video_path=None (proving ZERO VideoCapture)
        got = list(
            fgu.iter_rescan_frames_bgr(
                target_frames=[16, 2, 10],
                cache_dir=cache_dir,
                video_path=None,
                frame_count=n_f,
                expected_wh=(w, h),
            )
        )
        assert [fi for fi, _, _ in got] == [2, 10, 16]
        assert all(src == "mjpg" for _, _, src in got)

        # 3. Malformed / missing frames.idx returns None cleanly from try_open
        bad_dir = tmp_path / "cache_bad"
        bad_dir.mkdir()
        (bad_dir / "frames.mjpg").write_bytes(b"abc")
        (bad_dir / "frames.idx").write_bytes(b"short")
        assert fgu.MjpgFrameReader.try_open(bad_dir) is None
        assert fgu.MjpgFrameReader.try_open(tmp_path / "nonexistent") is None

        # 4. Graceful VideoCapture fallback when frames.mjpg/frames.idx is absent
        vid_path = tmp_path / "fallback.avi"
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
        assert writer.isOpened(), "Failed to create synthetic MJPG AVI for fallback test"
        for img in frames:
            writer.write(img)
        writer.release()

        empty_cache = tmp_path / "cache_missing_mjpg"
        empty_cache.mkdir()
        got_fb = list(
            fgu.iter_rescan_frames_bgr(
                target_frames=[3, 11, 17],
                cache_dir=empty_cache,
                video_path=vid_path,
                frame_count=n_f,
                expected_wh=(w, h),
            )
        )
        assert [fi for fi, _, _ in got_fb] == [3, 11, 17]
        assert all(src == "videocapture" for _, _, src in got_fb)
        for fi, img, _ in got_fb:
            diff = np.abs(np.median(img.reshape(-1, 3), axis=0) - frames[fi][0, 0].astype(np.float64))
            assert float(diff.max()) <= 6.0, f"Fallback color mismatch at fi={fi}: diff={diff}"

        # 5. Resolution mismatch in frames.mjpg falls back gracefully to VideoCapture
        got_mm = list(
            fgu.iter_rescan_frames_bgr(
                target_frames=[4, 8],
                cache_dir=cache_dir,
                video_path=vid_path,
                frame_count=n_f,
                expected_wh=(w + 16, h),
            )
        )
        assert [fi for fi, _, _ in got_mm] == [4, 8]
        assert all(src == "videocapture" for _, _, src in got_mm)


def test_temporal_anti_fp_gate():
    """Verify strict temporal anti-FP gate rules on `rescan_v3` detections."""
    step = 2  # 60 fps -> +/-2*step = +/-4 frames

    # 1. Rejects isolated low-conf single-frame FP & mid-high-conf/low-warmth FP (<0.72),
    #    accepts unconditional very-high-conf bypass (>=0.72 regardless of warmth) & >=0.65 with warmth>=0.25
    rescan_raw = {
        100: [(500.0, 300.0, 14.0, 14.0, 0.48, 0.32)],  # isolated low cf -> REJECT
        200: [(600.0, 320.0, 14.0, 14.0, 0.68, 0.12)],  # isolated <0.72 cf, low warmth (head FP) -> REJECT
        250: [(610.0, 330.0, 14.0, 14.0, 0.72, 0.00)],  # unconditional very-high-cf (>=0.72, wrm=0) -> ACCEPT
        300: [(620.0, 340.0, 14.0, 14.0, 0.65, 0.25)],  # exact boundary cf>=0.65 & warmth>=0.25 -> ACCEPT
        350: [(630.0, 345.0, 14.0, 14.0, 0.72, 0.30)],  # high cf & warmth -> ACCEPT
        # 2-hit tracklet within +/-4 frames & <=70 px -> BOTH ACCEPT
        400: [(410.0, 260.0, 14.0, 14.0, 0.28, 0.22)],
        404: [(465.0, 290.0, 14.0, 14.0, 0.31, 0.21)],  # dist = hypot(55, 30) = 62.65 px <= 70 -> ACCEPT
        # 2 hits within +/-4 frames but >70 px apart -> BOTH REJECT
        500: [(200.0, 200.0, 14.0, 14.0, 0.40, 0.24)],
        502: [(280.0, 200.0, 14.0, 14.0, 0.40, 0.24)],  # dist = 80 px > 70 -> REJECT
        # 2 hits <=70 px apart but >2*step (6 > 4) frames apart -> BOTH REJECT
        600: [(300.0, 300.0, 14.0, 14.0, 0.42, 0.24)],
        606: [(310.0, 305.0, 14.0, 14.0, 0.42, 0.24)],  # dt = 6 > 4 -> REJECT
        # Single rescan hit supported by Pass A / WASB neighbor within +/-4 & <=70 px -> ACCEPT
        700: [(700.0, 400.0, 14.0, 14.0, 0.30, 0.22)],
        # Single rescan hit with ONLY a same-frame neighbor (fj == fi) -> REJECT (not temporal!)
        800: [(800.0, 400.0, 14.0, 14.0, 0.30, 0.22)],
    }
    neighbor_dets = {
        696: [(740.0, 430.0, 14.0, 14.0, 0.55, 0.28)],  # dt = -4, dist = 50 px <= 70 -> supports 700
        800: [(815.0, 400.0, 14.0, 14.0, 0.50, 0.28)],  # same frame only -> must NOT support 800
    }

    kept, n_kept, n_rej = fgu.filter_rescan_v3_temporal_gate(
        rescan_raw=rescan_raw,
        neighbor_dets=neighbor_dets,
        step=step,
        radius_px=70.0,
        high_cf_thr=0.65,
        high_warmth_thr=0.25,
    )
    assert set(kept.keys()) == {250, 300, 350, 400, 404, 700}, f"Unexpected kept frames: {sorted(kept.keys())}"
    assert n_kept == 6, f"Expected 6 kept hits, got {n_kept}"
    assert n_rej == 7, f"Expected 7 rejected hits, got {n_rej}"

    # Verify >2.5s long-gap alignment via infer_rescan_frame_steps (gap_step=2*step=4 -> win=8)
    long_planned = list(range(1000, 1200, 4))  # 2*step=4 stride on >2.5s gap
    short_planned = list(range(1400, 1460, 2))  # base_step=2 stride on <=2.5s gap
    fsteps = fgu.infer_rescan_frame_steps(long_planned + short_planned, base_step=2)
    assert fsteps[1040] == 4 and fsteps[1048] == 4
    assert fsteps[1420] == 2 and fsteps[1428] == 2
    kept_long, nkl, nrl = fgu.filter_rescan_v3_temporal_gate(
        rescan_raw={
            1040: [(300.0, 300.0, 14.0, 14.0, 0.45, 0.0)],
            1048: [(320.0, 305.0, 14.0, 14.0, 0.45, 0.0)],  # dt=8 <= 2*4 on >2.5s gap -> ACCEPT
            1420: [(300.0, 300.0, 14.0, 14.0, 0.45, 0.0)],
            1428: [(320.0, 305.0, 14.0, 14.0, 0.45, 0.0)],  # dt=8 > 2*2 on <=2.5s gap -> REJECT
        },
        neighbor_dets={},
        step=2,
        frame_steps=fsteps,
    )
    assert set(kept_long.keys()) == {1040, 1048}, f"Long-gap win alignment failed: {sorted(kept_long.keys())}"
    assert nkl == 2 and nrl == 2

    # Verify 30 fps (step=1 -> +/-2 frames) tight window behavior
    kept_30, nk30, nr30 = fgu.filter_rescan_v3_temporal_gate(
        rescan_raw={
            10: [(100.0, 100.0, 12.0, 12.0, 0.35, 0.22)],
            12: [(120.0, 110.0, 12.0, 12.0, 0.35, 0.22)],  # dt=2 <= 2*1 -> ACCEPT
            20: [(100.0, 100.0, 12.0, 12.0, 0.35, 0.22)],
            23: [(105.0, 100.0, 12.0, 12.0, 0.35, 0.22)],  # dt=3 > 2*1 -> REJECT
        },
        neighbor_dets={},
        step=1,
    )
    assert set(kept_30.keys()) == {10, 12}
    assert nk30 == 2 and nr30 == 2


def test_plan_rescan_v3_jobs_skips_holds_and_edges_and_covers_carrier():
    """Verify `plan_rescan_v3_jobs` skips solved holds/edges/short/dead-ball gaps and covers last-known carrier."""
    fps = 60.0
    step = 2
    fw, fh = 1280, 720
    shots = [[0, 900]]
    trusted = np.ones(901, dtype=np.bool_)

    # Build pre_balls:
    # - Leading edge [0..9]: missing -> MUST NOT rescan
    # - Solved stationary hold [10..130] (est=1 inside 20..120): MUST NOT rescan
    # - Short missing gap [131..148] (18 f = 0.30 s <= 0.35 s): MUST NOT rescan
    # - Live missing gap [151..210] (60 f = 1.00 s > 0.35 s): MUST rescan at step=2 parity
    # - Long live gap [215..454] (240 f = 4.00 s > 2.50 s, active speed >= 1.5 m/s): MUST rescan at 2*step=4 parity
    # - Dead-ball stoppage [460..719] (260 f = 4.33 s > 3.60 s, slow 0.3 m/s < 1.5 m/s): MUST NOT rescan
    # - Trailing edge [725..900]: missing -> MUST NOT rescan
    pre_balls = []
    for fi in range(10, 131):
        est = 1 if 20 <= fi <= 120 else 0
        pre_balls.append((fi, 10.0, 7.5, 500.0, 360.0, 0.70, est))
    for fi in (149, 150):
        pre_balls.append((fi, 2.5, 7.5, 110.0, 360.0, 0.80, 0))
    for fi in range(211, 215):
        pre_balls.append((fi, 20.0, 7.5, 950.0, 360.0, 0.80, 0))
    for fi in range(455, 460):
        pre_balls.append((fi, 14.0, 7.5, 640.0, 360.0, 0.80, 0))
    for fi in range(720, 725):
        pre_balls.append((fi, 14.0, 7.5, 640.0, 360.0, 0.80, 0))

    # Place dense cluster of 5 players on the far right (~980 px) and entry carrier tid=1 on far left (~110 px);
    # move players at 2.4 m/s during [214..455] (live play) and 0.3 m/s during [459..720] (dead ball).
    on_court = {}
    for fi in range(0, 901):
        if 214 <= fi <= 455:
            dx_m = 2.4 * ((fi - 214) / fps)
        elif 459 <= fi <= 720:
            dx_m = 0.3 * ((fi - 459) / fps)
        else:
            dx_m = 0.0
        plist = [
            (1, 80.0, 290.0, 60.0, 160.0, 110.0, 450.0, 2.5 + dx_m, 7.5, 0.90, 1, 100, 0),
        ]
        for k in range(5):
            bx = 920.0 + k * 25.0
            plist.append((10 + k, bx, 290.0, 55.0, 155.0, bx + 27.5, 445.0, 22.0 + k * 0.4 - dx_m, 7.5, 0.90, 2, 100, 0))
        on_court[fi] = plist

    jobs, n_gaps, total_miss = fgu.plan_rescan_v3_jobs(
        shots=shots,
        pre_balls=pre_balls,
        trusted_mask=trusted,
        on_court_tracks=on_court,
        fw=fw,
        fh=fh,
        fps=fps,
        step=step,
    )
    assert n_gaps == 2, f"Expected exactly 2 live >0.35s mid-shot gaps, got {n_gaps}"
    assert total_miss == 60 + 240, f"Expected 300 missing frames, got {total_miss}"

    # Zero frames scheduled in leading edge, already-solved stationary hold, short gap, dead-ball stoppage, or trailing edge
    assert all(not (0 <= fi <= 150) for fi in jobs), "Rescanned leading edge, solved hold, or <=0.35s gap!"
    assert all(not (455 <= fi <= 900) for fi in jobs), "Rescanned dead-ball stoppage or trailing edge!"

    # Live gap [151..210]: sampled at step=2 parity (152, 154, ..., 210)
    live_fs = sorted(fi for fi in jobs if 151 <= fi <= 210)
    assert live_fs == list(range(152, 211, 2)), f"Bad live gap sampling: {live_fs[:6]}..{live_fs[-4:]}"
    # Verify entry carrier at x=110 px is covered by a 700x490 crop in the first half of the gap
    crops_152 = jobs[152]
    assert any(x0 <= 110.0 <= x0 + 700 for x0, _y0 in crops_152), (
        f"Last-known carrier at x=110 not covered by crops {crops_152}"
    )

    # Long live gap [215..454]: sampled at 2*step=4 parity
    long_fs = sorted(fi for fi in jobs if 215 <= fi <= 454)
    assert long_fs == list(range(216, 455, 4)), f"Bad long gap sampling: {long_fs[:6]}..{long_fs[-4:]}"


def test_rescan_v3_cache_key_invalidation():
    """Verify `RESCAN_CKPT_VERSION == 'rescan_v3'` and invalidation on WASB-3F / Pass B track changes."""
    assert fgu.RESCAN_CKPT_VERSION == "rescan_v3"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wasb_ckpt = tmp_path / "ball_wasb3f_ckpt.pkl"
        wasb_ckpt.write_bytes(b"wasb-ckpt-v1-payload-A")

        shots = [[100, 500], [600, 900]]
        tracks_a = {
            100: [(1, 100.0, 200.0, 50.0, 140.0, 125.0, 340.0, 5.0, 7.0, 0.9, 1, 10, 0)],
            102: [(1, 104.0, 200.0, 50.0, 140.0, 129.0, 340.0, 5.2, 7.0, 0.9, 1, 10, 0)],
        }
        tracks_b = {
            100: [(1, 100.0, 200.0, 50.0, 140.0, 125.0, 340.0, 5.0, 7.0, 0.9, 1, 10, 0)],
            102: [(2, 104.0, 200.0, 50.0, 140.0, 129.0, 340.0, 5.2, 7.0, 0.9, 2, 10, 0)],
        }

        k1 = fgu.compute_rescan_v3_cache_key(1000, 350, shots, wasb_ckpt, tracks_a, temporal_enabled=True)
        k1_repeat = fgu.compute_rescan_v3_cache_key(1000, 350, shots, wasb_ckpt, tracks_a, temporal_enabled=True)
        assert k1 == k1_repeat, "Cache key must be deterministic"
        assert k1[0] == "rescan_v3"

        # 1. Modify ball_wasb3f_ckpt.pkl by 1 byte -> key MUST change
        wasb_ckpt.write_bytes(b"wasb-ckpt-v1-payload-B")
        k_wasb_changed = fgu.compute_rescan_v3_cache_key(1000, 350, shots, wasb_ckpt, tracks_a, temporal_enabled=True)
        assert k_wasb_changed != k1, "Cache key failed to invalidate on ball_wasb3f_ckpt.pkl change!"

        # 2. Disable WASB-3F -> key MUST change
        k_wasb_off = fgu.compute_rescan_v3_cache_key(1000, 350, shots, wasb_ckpt, tracks_a, temporal_enabled=False)
        assert k_wasb_off != k_wasb_changed

        # 3. Change Pass B tracks -> key MUST change
        k_tracks_changed = fgu.compute_rescan_v3_cache_key(1000, 350, shots, wasb_ckpt, tracks_b, temporal_enabled=True)
        assert k_tracks_changed != k_wasb_changed, "Cache key failed to invalidate on Pass B track change!"


def test_stage3_graceful_fallback_and_pass_bc_loader():
    """Verify Stage 3 helper falls back cleanly when model is absent & BVTRK001/BVENT001 loader works."""
    assert fgu.resolve_ball_handler_onnx("off") is None
    assert fgu.resolve_ball_handler_onnx("none") is None
    assert fgu.resolve_ball_handler_onnx("bin/data/models/does_not_exist_999.onnx") is None

    res = fgu.predict_stage3_carrier_probs_safe(
        on_court_tracks={},
        fwd_h_map={},
        handler_onnx_path=None,
        fw=1280,
        fh=720,
        fps=59.94,
    )
    assert res is None

    res_missing = fgu.predict_stage3_carrier_probs_safe(
        on_court_tracks={},
        fwd_h_map={},
        handler_onnx_path=Path("nonexistent_ball_handler.onnx"),
        fw=1280,
        fh=720,
        fps=59.94,
    )
    assert res_missing is None

    # Synthetic BVTRK001 + BVENT001 round-trip for --only-pass-d
    with tempfile.TemporaryDirectory() as tmp:
        cd = Path(tmp)
        fc = 4
        tA = b"WAS\x00\x00\x00\x00\x00"
        tB = b"DAL\x00\x00\x00\x00\x00"
        buf = bytearray(struct.pack("<8sIIIIfB3x8s8sI", b"BVTRK001", fc, fc, 1280, 720, 60.0, 1, tA, tB, 2))
        for fi in range(fc):
            ntr = 1 if fi in (1, 2) else 0
            buf += struct.pack("<IfHHBBHffI", fi, fi / 60.0, ntr, ntr, 3, ntr, fi, 0.0, 1.0, 0)
            if ntr:
                # fl=2 -> on_court=True, est=False
                buf += struct.pack("<i9fBB2x", 7, 100.0, 200.0, 50.0, 150.0, 125.0, 350.0, 10.0, 7.0, 0.9, 1, 2)
        (cd / "tracks.bvbin").write_bytes(buf)

        ebuf = bytearray(struct.pack("<8sIIII", b"BVENT001", fc, 1, 0, 0))
        ebuf += struct.pack("<iiiB3x8s", 7, 1, 2, 1, b"13\x00\x00\x00\x00\x00\x00")
        (cd / "entities.bvbin").write_bytes(ebuf)

        trusted = np.array([False, True, True, False], dtype=np.bool_)
        loaded = fgu.load_existing_pass_bc_outputs(cd, fc, trusted)
        assert loaded is not None
        on_court, intervals, tot_f = loaded
        assert tot_f == 2
        assert sorted(on_court.keys()) == [1, 2]
        assert on_court[1][0][0] == 7 and on_court[1][0][10] == 1
        assert intervals == [(7, 1, 2, 1, "13")]


def test_sparse_mjpg_auto_fallback_step5():
    """Verify sparse `step=5` `frames.idx` triggers automatic VideoCapture fallback while `step=1/2` uses MJPG."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        w, h, n_f = 320, 180, 40
        frames = _make_colored_frames(n_f, w=w, h=h)

        vid_path = tmp_path / "sparse_fallback.avi"
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (w, h))
        assert writer.isOpened(), "Failed to create synthetic MJPG AVI for sparse fallback test"
        for img in frames:
            writer.write(img)
        writer.release()

        cache_s1 = tmp_path / "cache_step1"
        cache_s2 = tmp_path / "cache_step2"
        cache_s5 = tmp_path / "cache_step5"
        _build_synthetic_mjpg_cache(cache_s1, frames, stride=1, set_unique_flag=True)
        _build_synthetic_mjpg_cache(cache_s2, frames, stride=2, set_unique_flag=True)
        # Match real 87.7m full-game frames.idx: step=5 with flags=0
        _build_synthetic_mjpg_cache(cache_s5, frames, stride=5, set_unique_flag=False)

        shots = [[0, n_f - 1]]
        flow_stride = 2

        # 1. Calib v2 live-step detector: step=1,2 <= flow_stride=2 (MJPG); step=5 > 2 (VideoCapture fallback)
        step_1 = fgc.estimate_mjpg_live_step((cache_s1 / "frames.idx").read_bytes(), shots)
        step_2 = fgc.estimate_mjpg_live_step((cache_s2 / "frames.idx").read_bytes(), shots)
        step_5 = fgc.estimate_mjpg_live_step((cache_s5 / "frames.idx").read_bytes(), shots)
        assert step_1 == 1.0 and step_1 <= flow_stride, f"Expected step=1.0, got {step_1}"
        assert step_2 == 2.0 and step_2 <= flow_stride, f"Expected step=2.0, got {step_2}"
        assert step_5 == 5.0 and step_5 > flow_stride, f"Expected step=5.0 > {flow_stride}, got {step_5}"

        # 2. iter_rescan_frames_bgr with stride=2 targets: step=1 and step=2 stay O(1) MJPG (video_path=None!)
        req_stride2 = list(range(0, n_f, 2))
        for label, cdir in (("step1", cache_s1), ("step2", cache_s2)):
            got = list(
                fgu.iter_rescan_frames_bgr(
                    target_frames=req_stride2,
                    cache_dir=cdir,
                    video_path=None,
                    frame_count=n_f,
                    expected_wh=(w, h),
                )
            )
            assert [fi for fi, _, _ in got] == req_stride2, f"{label}: unexpected frame list"
            assert all(src == "mjpg" for _, _, src in got), f"{label}: expected fast mjpg path"

        # 3. Sparse step=5 with stride=2 targets: >15% shared duplicate (offset,size) -> VideoCapture fallback
        with fgu.MjpgFrameReader(cache_s5) as r5:
            n_sh, n_u, n_v, ratio = r5.duplicate_entry_stats(req_stride2)
            assert n_v == len(req_stride2) and n_u < n_v and ratio > 0.15, (
                f"Expected >15% shared duplicates on step=5, got {n_sh}/{n_v} ({ratio:.2f})"
            )

        got_s5 = list(
            fgu.iter_rescan_frames_bgr(
                target_frames=req_stride2,
                cache_dir=cache_s5,
                video_path=vid_path,
                frame_count=n_f,
                expected_wh=(w, h),
            )
        )
        assert [fi for fi, _, _ in got_s5] == req_stride2
        assert all(src == "videocapture" for _, _, src in got_s5), "Sparse step=5 must fall back to VideoCapture!"
        for fi, img, _ in got_s5:
            diff = np.abs(np.median(img.reshape(-1, 3), axis=0) - frames[fi][0, 0].astype(np.float64))
            assert float(diff.max()) <= 6.0, f"Exact frame color mismatch at fi={fi} (aliased JPEG?): diff={diff}"

        # 4. Sparse step=5 with stride=4 long-gap targets: still >15% shared duplicates -> VideoCapture fallback
        req_stride4 = list(range(0, n_f, 4))
        got_s5_long = list(
            fgu.iter_rescan_frames_bgr(
                target_frames=req_stride4,
                cache_dir=cache_s5,
                video_path=vid_path,
                frame_count=n_f,
                expected_wh=(w, h),
            )
        )
        assert [fi for fi, _, _ in got_s5_long] == req_stride4
        assert all(src == "videocapture" for _, _, src in got_s5_long)


def test_plan_rescan_v3_active_shot_edges_and_deadball_exclusion():
    """Verify `plan_rescan_v3_jobs` rescans active-play (>0.50s, >=1.20 m/s) leading/trailing edges and skips FT/dead-ball leads."""
    fps = 60.0
    step = 2
    fw, fh = 1280, 720
    # Shot 0 [0..299]: active lead [0..59] (1.0s @ 2.2 m/s) + solved [60..179] + active trail [180..299] (2.0s @ 1.8 m/s)
    # Shot 1 [400..699]: slow FT/dead-ball lead [400..519] (2.0s @ 0.5 m/s) + solved [520..679] + short active trail [680..699] (0.33s @ 2.5 m/s)
    shots = [[0, 299], [400, 699]]
    trusted = np.ones(700, dtype=np.bool_)
    pre_balls = (
        [(fi, 12.0, 7.5, 600.0, 360.0, 0.80, 0) for fi in range(60, 180)]
        + [(fi, 12.0, 7.5, 600.0, 360.0, 0.80, 0) for fi in range(520, 680)]
    )
    on_court = {}
    for fi in range(700):
        if 0 <= fi <= 60:
            x = 4.0 + 2.2 * (fi / fps)
        elif 179 <= fi <= 299:
            x = 12.0 + 1.8 * ((fi - 179) / fps)
        elif 400 <= fi <= 520:
            x = 8.0 + 0.5 * ((fi - 400) / fps)  # slow dead-ball / FT (< 1.20 m/s)
        elif 679 <= fi <= 699:
            x = 10.0 + 2.5 * ((fi - 679) / fps)  # fast but <= 0.50 s
        else:
            x = 12.0
        on_court[fi] = [(1, 560.0, 290.0, 60.0, 160.0, 590.0, 450.0, x, 7.5, 0.90, 1, 100, 0)]

    jobs, n_gaps, total_miss = fgu.plan_rescan_v3_jobs(
        shots=shots, pre_balls=pre_balls, trusted_mask=trusted, on_court_tracks=on_court,
        fw=fw, fh=fh, fps=fps, step=step,
    )
    assert n_gaps == 2, f"Expected exactly 2 active shot-edge spans, got {n_gaps}"
    assert total_miss == 60 + 120, f"Expected 180 active edge missing frames, got {total_miss}"
    lead_fs = sorted(fi for fi in jobs if 0 <= fi <= 59)
    trail_fs = sorted(fi for fi in jobs if 180 <= fi <= 299)
    assert lead_fs == list(range(0, 60, 2)), f"Active lead edge sampling wrong: {lead_fs[:5]}..{lead_fs[-3:]}"
    assert trail_fs == list(range(180, 300, 2)), f"Active trail edge sampling wrong: {trail_fs[:5]}..{trail_fs[-3:]}"
    # Dead-ball slow lead [400..519] and <=0.50s short trail [680..699] must be 100% excluded
    assert all(not (400 <= fi <= 699) for fi in jobs), "Slow FT/dead-ball or short <=0.50s edge was wrongly rescanned!"


def main() -> None:
    tests = [
        test_mjpg_reader_o1_random_access_and_fallback,
        test_sparse_mjpg_auto_fallback_step5,
        test_temporal_anti_fp_gate,
        test_plan_rescan_v3_jobs_skips_holds_and_edges_and_covers_carrier,
        test_plan_rescan_v3_active_shot_edges_and_deadball_exclusion,
        test_rescan_v3_cache_key_invalidation,
        test_stage3_graceful_fallback_and_pass_bc_loader,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} test_ball_rescan_v3 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
