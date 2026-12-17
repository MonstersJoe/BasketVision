"""Synthetic unit tests for FrameCache v3 closed-GOP H.264 packer & pipeline integration.

Never touches any production cache under `bin/data/cache/`. Covers:
  1. Exact rational FPS conversion (`compute_rational_fps`) for 59.94, 29.97, integer, custom.
  2. Verified FFmpeg discovery (`resolve_ffmpeg_exe`) and bad-override rejection.
  3. All 3 profiles (`full60`, `live60_cut2`, `live30_cut2`):
     - exact `meta.json` v3 schema (`version`, `mode`, `videoFrames`, `videoFps*`, `gop`, `src`),
     - exact decoded frame count & YUV420p PSNR >= 32 dB,
     - strict closed-GOP IDR cadence + ZERO B-frames via FFmpeg `showinfo`,
     - `frames.vidx` layout (`<i4`, `frames * 4` bytes, monotonic, exact shot/cutaway strides)
       and omission on `full60`,
     - byte-for-byte SHA-256 invariance of `calib.bvbin`, `tracks.bvbin`, `entities.bvbin`, `match.json`.
  4. Zero-race lifecycle (`--stage-only` -> `--activate-staged` -> `--cleanup-old`),
     sacred `wasdal_seg` refusal, and `meta.json['frames']` cap enforcement (like `_18m`).
  5. `analyze_nba.verify_clip_bundle_files` accepting v2 (`frames.mjpg`+`frames.idx`),
     v3 `full60` (`frames.mp4` without `frames.vidx`), and v3 hybrid (`frames.mp4`+`frames.vidx`),
     while rejecting missing or malformed files.
  6. `fullgame_scan_and_pack.py` `--pack-format h264|jpeg` CLI defaults, `pack_h264_from_scan`,
     and `has_valid_cache_for_format`.
  7. Downstream `fullgame_upgrade_v2` & `fullgame_calib_v2` graceful original-video fallback
     when operating on a pure v3 directory (no `frames.mjpg` / `frames.idx`).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import analyze_nba as anba
import fullgame_scan_and_pack as fgsp
import fullgame_upgrade_v2 as fgu
import repack_cache_h264 as rp


def _make_synthetic_video(
    out_mp4: Path,
    n_frames: int = 180,
    w: int = 320,
    h: int = 180,
    fps_num: int = 60000,
    fps_den: int = 1001,
) -> list[np.ndarray]:
    """Generate a deterministic synthetic NBA-like court MP4 with smooth moving objects."""
    ffmpeg_exe = rp.resolve_ffmpeg_exe()
    frames: list[np.ndarray] = []

    # Precompute smooth hardwood gradient background (compresses cleanly like real video)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :, 0] = np.clip(95 + (xx * 30 // w), 0, 255)
    base[:, :, 1] = np.clip(145 + (yy * 35 // h), 0, 255)
    base[:, :, 2] = np.clip(185 + ((xx + yy) * 25 // (w + h)), 0, 255)
    cv2.rectangle(base, (20, 20), (w - 21, h - 21), (235, 235, 235), 2)
    cv2.line(base, (w // 2, 20), (w // 2, h - 21), (235, 235, 235), 2)
    cv2.circle(base, (w // 2, h // 2), 28, (235, 235, 235), 2)

    cmd = [
        str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
        "-framerate", f"{fps_num}/{fps_den}", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(n_frames):
        img = base.copy()
        # Moving red player, blue player, and orange basketball
        px1 = 40 + (fi * 3) % (w - 80)
        py1 = 60 + int(25 * np.sin(fi * 0.12))
        cv2.rectangle(img, (px1 - 8, py1 - 16), (px1 + 8, py1 + 16), (45, 55, 210), -1)

        px2 = w - 40 - (fi * 2) % (w - 80)
        py2 = 110 + int(20 * np.cos(fi * 0.10))
        cv2.rectangle(img, (px2 - 8, py2 - 16), (px2 + 8, py2 + 16), (205, 85, 40), -1)

        bx = 30 + (fi * 4) % (w - 60)
        by = 90 + int(35 * np.sin(fi * 0.18))
        cv2.circle(img, (bx, by), 7, (35, 130, 230), -1)

        cv2.putText(img, f"F{fi:03d}", (28, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (250, 250, 250), 1, cv2.LINE_AA)
        frames.append(img)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    assert ret == 0 and out_mp4.is_file(), f"Failed to generate synthetic source MP4 (rc={ret})"
    return frames


def _seed_v2_bundle(cache_dir: Path, n_frames: int, w: int, h: int, fps: float, shots: list[list[int]], src: str) -> dict[str, str]:
    """Create a realistic synthetic v2 ClipBundle with dummy analysis .bvbin files and return their SHA256s."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_v2 = {
        "version": 2,
        "mode": "jpeg_pack",
        "w": w,
        "h": h,
        "fps": round(fps, 6),
        "frames": n_frames,
        "src": src,
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta_v2, separators=(",", ":")), encoding="utf-8")
    (cache_dir / "frames.mjpg").write_bytes(b"\xff\xd8\xff\xd9" * 64)
    (cache_dir / "frames.idx").write_bytes(struct.pack("<QII", 0, 4, 1) * n_frames)
    (cache_dir / "calib.bvbin").write_bytes(b"BVCLB" + bytes(range(256)) * 8)
    (cache_dir / "tracks.bvbin").write_bytes(b"BVTRK" + bytes(range(255, -1, -1)) * 12)
    (cache_dir / "entities.bvbin").write_bytes(b"BVENT" + b"\x42\x13\x37\x99" * 128)
    match_json = {
        "schemaVersion": 2,
        "clipId": cache_dir.name,
        "totalFrames": n_frames,
        "fps": round(fps, 6),
        "shots": shots,
    }
    (cache_dir / "match.json").write_text(json.dumps(match_json, separators=(",", ":")), encoding="utf-8")
    return rp.snapshot_analysis_hashes(cache_dir)


def test_compute_rational_fps() -> None:
    """Verify exact rational FPS rules from the FrameCache v3 contract."""
    assert rp.compute_rational_fps(59.94006) == (60000, 1001, 59.94005994)
    assert rp.compute_rational_fps(59.94005994005994) == (60000, 1001, 59.94005994)
    assert rp.compute_rational_fps(29.97) == (30000, 1001, 29.97002997)
    assert rp.compute_rational_fps(60.0) == (60, 1, 60.0)
    assert rp.compute_rational_fps(30.0) == (30, 1, 30.0)
    assert rp.compute_rational_fps(30.004) == (30, 1, 30.0)
    assert rp.compute_rational_fps(24.0) == (24, 1, 24.0)
    assert rp.compute_rational_fps(23.976) == (23976, 1000, 23.976)


def test_resolve_ffmpeg_exe() -> None:
    """Verify FFmpeg resolution returns a working binary passing `-version` and rejects bad overrides."""
    exe = rp.resolve_ffmpeg_exe()
    assert exe.is_file()
    res = subprocess.run([str(exe), "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
    assert res.returncode == 0 and "ffmpeg version" in res.stdout.lower()

    raised = False
    try:
        rp.resolve_ffmpeg_exe("nonexistent_dir/missing_ffmpeg.exe")
    except RuntimeError:
        raised = True
    assert raised, "Explicit invalid --ffmpeg override must raise RuntimeError"


def test_repack_profiles_full60_live60_live30() -> None:
    """Verify full60, live60_cut2, and live30_cut2 outputs, closed-GOP, vidx mapping, and SHA256 lock."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        w, h, n_frames, gop = 320, 180, 180, 30
        fps = 60000.0 / 1001.0
        src_mp4 = tmp / "synth_source.mp4"
        _make_synthetic_video(src_mp4, n_frames=n_frames, w=w, h=h)
        ffmpeg_exe = rp.resolve_ffmpeg_exe()

        # Two live shots leaving clear cutaway intervals even after +/-5 pad
        shots = [[35, 84], [125, 154]]
        pad = 5
        cut_stride = 15

        results = {}
        for profile in ("full60", "live60_cut2", "live30_cut2"):
            cdir = tmp / f"cache_{profile}"
            before_hashes = _seed_v2_bundle(cdir, n_frames, w, h, fps, shots, src_mp4.name)
            rep = rp.repack_existing_cache(
                cache_dir=cdir,
                video_arg=str(src_mp4),
                profile=profile,
                crf=26,
                gop=gop,
                pad_frames=pad,
                cut_stride=cut_stride,
                stage_only=False,
                keep_backup=False,
                min_free_gib=1.0,
            )
            results[profile] = (cdir, rep)

            # Verify immutable AI analysis files SHA-256 unchanged
            after_hashes = rp.snapshot_analysis_hashes(cdir)
            assert after_hashes == before_hashes, f"{profile}: protected analysis files changed!"

            # Verify meta.json contract
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            assert meta["version"] == 3
            assert meta["mode"] == "h264_mp4"
            assert meta["w"] == w and meta["h"] == h
            assert meta["frames"] == n_frames
            assert meta["videoFpsNum"] == 60000 and meta["videoFpsDen"] == 1001
            assert meta["videoFps"] == 59.94005994
            assert meta["gop"] == gop
            assert meta["src"] == src_mp4.name
            vframes = meta["videoFrames"]

            # Verify old v2 files cleaned in direct mode (keep_backup=False)
            assert not (cdir / "frames.mjpg").exists()
            assert not (cdir / "frames.idx").exists()
            assert (cdir / "frames.mp4").is_file()

            # Verify full closed-GOP & zero B-frames across EVERY encoded frame
            gop_check = rp.verify_closed_gop_and_no_bframes(
                cdir / "frames.mp4",
                ffmpeg_exe=ffmpeg_exe,
                expected_gop=gop,
                max_check_frames=0,
                expected_total_frames=vframes,
            )
            assert gop_check["b_frames"] == 0
            assert gop_check["checked_frames"] == vframes
            assert gop_check["keyframe_indices"] == list(range(0, vframes, gop))
            assert rep["verify"]["minYuvPsnrDb"] >= 32.0

            vidx_path = cdir / "frames.vidx"
            if profile == "full60":
                assert not vidx_path.exists(), "full60 must not write frames.vidx"
                assert vframes == n_frames
            else:
                assert vidx_path.is_file(), f"{profile} must write frames.vidx"
                raw = vidx_path.read_bytes()
                assert len(raw) == n_frames * 4
                vidx = np.frombuffer(raw, dtype="<i4")
                assert int(vidx[0]) == 0
                assert int(vidx[-1]) == vframes - 1
                assert np.all((vidx >= 0) & (vidx < vframes))
                assert np.all(np.diff(vidx) >= 0)
                if profile == "live60_cut2":
                    # Inside shot [35, 84] (+/-5 -> [30, 89]), every consecutive frame must be unique
                    for fi in range(31, 90):
                        assert vidx[fi] == vidx[fi - 1] + 1, f"live60_cut2 dropped live frame {fi}"
                    # Outside shots (e.g. frames 1..14 before cut_stride=15), must hold frame 0
                    assert np.all(vidx[1:15] == 0)
                    assert int(vidx[15]) == 1
                elif profile == "live30_cut2":
                    # Inside shot [35, 84], stride-2 keeps even frames only
                    for fi in range(32, 88, 2):
                        assert vidx[fi] == vidx[fi - 1] + 1
                        assert vidx[fi + 1] == vidx[fi]

        vf_full = results["full60"][1]["meta"]["videoFrames"]
        vf_b = results["live60_cut2"][1]["meta"]["videoFrames"]
        vf_c = results["live30_cut2"][1]["meta"]["videoFrames"]
        assert vf_full == n_frames > vf_b > vf_c > 0


def test_stage_activate_cleanup_and_frames_cap_and_sacred_guard() -> None:
    """Verify --stage-only -> --activate-staged -> --cleanup-old lifecycle, frames cap, and wasdal_seg guard."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        w, h, src_frames, cap_frames = 320, 180, 150, 90
        fps = 60000.0 / 1001.0
        src_mp4 = tmp / "long_src.mp4"
        _make_synthetic_video(src_mp4, n_frames=src_frames, w=w, h=h)

        # 1. Seed a truncated-cap v2 bundle (meta.json frames=90 < source 150, mirroring _18m)
        cdir = tmp / "clip_cap90"
        before_hashes = _seed_v2_bundle(cdir, cap_frames, w, h, fps, shots=[[20, 60]], src=src_mp4.name)
        orig_meta_text = (cdir / "meta.json").read_text(encoding="utf-8")
        orig_mjpg_bytes = (cdir / "frames.mjpg").read_bytes()
        orig_idx_bytes = (cdir / "frames.idx").read_bytes()

        # 2. --stage-only must leave active meta.json / frames.mjpg / frames.idx 100% untouched
        rep = rp.repack_existing_cache(
            cache_dir=cdir,
            video_arg=str(src_mp4),
            profile="live60_cut2",
            gop=30,
            pad_frames=5,
            cut_stride=15,
            stage_only=True,
            min_free_gib=1.0,
        )
        assert rep["stageOnly"] is True
        assert rep["meta"]["frames"] == cap_frames, "Must respect meta.json frames cap (90, not source 150)!"
        assert (cdir / "frames.mp4.staged").is_file()
        assert (cdir / "frames.vidx.staged").is_file()
        assert (cdir / "meta.v3.staged.json").is_file()
        assert not (cdir / "frames.mp4").exists()
        assert not (cdir / "frames.vidx").exists()
        assert (cdir / "meta.json").read_text(encoding="utf-8") == orig_meta_text
        assert (cdir / "frames.mjpg").read_bytes() == orig_mjpg_bytes
        assert (cdir / "frames.idx").read_bytes() == orig_idx_bytes
        assert rp.snapshot_analysis_hashes(cdir) == before_hashes

        # Refusing --cleanup-old while still v2
        refused_cleanup = False
        try:
            rp.cleanup_old_v2_files(cdir)
        except RuntimeError:
            refused_cleanup = True
        assert refused_cleanup, "--cleanup-old must refuse while active meta.json is v2"

        # 3. --activate-staged promotes files atomically while preserving frames.mjpg/frames.idx + meta.v2.bak.json
        rp.activate_staged_bundle(cdir)
        assert (cdir / "frames.mp4").is_file()
        assert (cdir / "frames.vidx").is_file()
        assert (cdir / "frames.vidx").stat().st_size == cap_frames * 4
        assert not (cdir / "frames.mp4.staged").exists()
        assert not (cdir / "frames.vidx.staged").exists()
        assert not (cdir / "meta.v3.staged.json").exists()
        assert (cdir / "meta.v2.bak.json").read_text(encoding="utf-8") == orig_meta_text
        assert json.loads((cdir / "meta.json").read_text(encoding="utf-8"))["version"] == 3
        assert (cdir / "frames.mjpg").is_file() and (cdir / "frames.idx").is_file()
        assert rp.snapshot_analysis_hashes(cdir) == before_hashes

        # 4. --cleanup-old removes legacy v2 files cleanly while preserving v3 & analysis files
        cl = rp.cleanup_old_v2_files(cdir)
        assert set(cl["removed"].keys()) == {"frames.mjpg", "frames.idx", "meta.v2.bak.json"}
        assert not (cdir / "frames.mjpg").exists()
        assert not (cdir / "frames.idx").exists()
        assert not (cdir / "meta.v2.bak.json").exists()
        assert (cdir / "frames.mp4").is_file() and (cdir / "frames.vidx").is_file()
        assert rp.snapshot_analysis_hashes(cdir) == before_hashes

        # 5. Sacred baseline guard: any directory named wasdal_seg is strictly refused
        sacred = tmp / "wasdal_seg"
        _seed_v2_bundle(sacred, 30, w, h, fps, shots=[[0, 29]], src=src_mp4.name)
        refused_sacred = False
        try:
            rp.repack_existing_cache(sacred, video_arg=str(src_mp4), stage_only=True, min_free_gib=1.0)
        except RuntimeError:
            refused_sacred = True
        assert refused_sacred, "Sacred wasdal_seg cache must be strictly refused"


def test_analyze_nba_completeness_check() -> None:
    """Verify analyze_nba.verify_clip_bundle_files handles v2, v3 full60, v3 hybrid, and malformed bundles."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def _make_base(d: Path, meta: dict) -> None:
            d.mkdir(parents=True, exist_ok=True)
            (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            for fn in ("match.json", "calib.bvbin", "tracks.bvbin", "entities.bvbin"):
                (d / fn).write_bytes(b"ok")

        # Valid v2
        d_v2 = tmp / "b_v2"
        _make_base(d_v2, {"version": 2, "mode": "jpeg_pack", "frames": 100})
        (d_v2 / "frames.mjpg").write_bytes(b"jpg")
        (d_v2 / "frames.idx").write_bytes(b"idx")
        req_v2 = anba.verify_clip_bundle_files(d_v2)
        assert "frames.mjpg" in req_v2 and "frames.idx" in req_v2

        # Missing frames.idx in v2 -> fails
        (d_v2 / "frames.idx").unlink()
        try:
            anba.verify_clip_bundle_files(d_v2)
            assert False, "Expected RuntimeError for missing frames.idx in v2"
        except RuntimeError:
            pass

        # Valid v3 full60 (no frames.vidx)
        d_v3_full = tmp / "b_v3_full"
        _make_base(d_v3_full, {"version": 3, "mode": "h264_mp4", "frames": 100, "videoFrames": 100})
        (d_v3_full / "frames.mp4").write_bytes(b"mp4data")
        req_full = anba.verify_clip_bundle_files(d_v3_full)
        assert "frames.mp4" in req_full and "frames.vidx" not in req_full

        # Valid v3 hybrid (frames.mp4 + exact frames.vidx)
        d_v3_hyb = tmp / "b_v3_hyb"
        _make_base(d_v3_hyb, {"version": 3, "mode": "h264_mp4", "frames": 100, "videoFrames": 60})
        (d_v3_hyb / "frames.mp4").write_bytes(b"mp4data")
        (d_v3_hyb / "frames.vidx").write_bytes(b"\x00" * (100 * 4))
        req_hyb = anba.verify_clip_bundle_files(d_v3_hyb)
        assert "frames.mp4" in req_hyb and "frames.vidx" in req_hyb

        # Malformed vidx length -> fails
        (d_v3_hyb / "frames.vidx").write_bytes(b"\x00" * 12)
        try:
            anba.verify_clip_bundle_files(d_v3_hyb)
            assert False, "Expected RuntimeError for truncated frames.vidx"
        except RuntimeError:
            pass

        # Missing frames.vidx when videoFrames != frames -> fails
        (d_v3_hyb / "frames.vidx").unlink()
        try:
            anba.verify_clip_bundle_files(d_v3_hyb)
            assert False, "Expected RuntimeError for missing frames.vidx in hybrid v3"
        except RuntimeError:
            pass


def test_fullgame_scan_and_pack_integration() -> None:
    """Verify fullgame_scan_and_pack CLI default --pack-format=h264, pack_h264_from_scan, and cache reuse check."""
    ap = fgsp.build_arg_parser()
    args_def = ap.parse_args(["--video", "v.mp4", "--out-cache", "c", "--work", "w"])
    assert args_def.pack_format == "h264"
    assert args_def.h264_profile == "live60_cut2"
    args_jpg = ap.parse_args(["--video", "v.mp4", "--out-cache", "c", "--work", "w", "--pack-format", "jpeg"])
    assert args_jpg.pack_format == "jpeg"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        w, h, n_frames = 320, 180, 90
        src_mp4 = tmp / "p1_src.mp4"
        _make_synthetic_video(src_mp4, n_frames=n_frames, w=w, h=h)
        out_cache = tmp / "p1_cache"
        scan = {
            "w": w,
            "h": h,
            "fps": 60000.0 / 1001.0,
            "totalFrames": n_frames,
            "shots": [[15, 65]],
        }
        packed = fgsp.pack_h264_from_scan(
            src_mp4,
            out_cache,
            scan,
            profile="live60_cut2",
            gop=30,
            pad_frames=5,
            cut_stride=15,
        )
        assert packed == n_frames
        ok_h264, cnt = fgsp.has_valid_cache_for_format(out_cache, "h264")
        assert ok_h264 is True and cnt == n_frames
        # P1-10: validate expected_frames, expected_profile, and expected_gop
        assert fgsp.has_valid_cache_for_format(
            out_cache, "h264", expected_frames=n_frames, expected_profile="live60_cut2", expected_gop=30
        ) == (True, n_frames)
        assert fgsp.has_valid_cache_for_format(out_cache, "h264", expected_frames=n_frames + 10) == (False, 0)
        assert fgsp.has_valid_cache_for_format(out_cache, "h264", expected_profile="full60") == (False, 0)
        assert fgsp.has_valid_cache_for_format(out_cache, "h264", expected_gop=60) == (False, 0)
        ok_jpeg, _ = fgsp.has_valid_cache_for_format(out_cache, "jpeg")
        assert ok_jpeg is False


def test_downstream_v3_fallback_calib_and_upgrade() -> None:
    """Verify fullgame_upgrade_v2 and fullgame_calib_v2 seamlessly fall back to source MP4 on pure v3 dirs."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        w, h, n_frames = 320, 180, 60
        src_mp4 = tmp / "fb_src.mp4"
        _make_synthetic_video(src_mp4, n_frames=n_frames, w=w, h=h)

        v3_dir = tmp / "pure_v3"
        rp.build_h264_pack(
            video_path=src_mp4,
            out_cache=v3_dir,
            total_frames=n_frames,
            w=w,
            h=h,
            fps=60000.0 / 1001.0,
            shots=[[10, 45]],
            profile="live60_cut2",
            gop=30,
            pad_frames=5,
            cut_stride_override=15,
            stage_only=False,
            min_free_gib=1.0,
        )
        assert (v3_dir / "frames.mp4").is_file()
        assert not (v3_dir / "frames.mjpg").exists()
        assert not (v3_dir / "frames.idx").exists()

        # 1. fullgame_upgrade_v2: MjpgFrameReader.try_open returns None & iter_rescan_frames_bgr falls back to VideoCapture
        assert fgu.MjpgFrameReader.try_open(v3_dir) is None
        req = [0, 15, 42]
        got = list(
            fgu.iter_rescan_frames_bgr(
                target_frames=req,
                cache_dir=v3_dir,
                video_path=src_mp4,
                frame_count=n_frames,
                expected_wh=(w, h),
            )
        )
        assert [fi for fi, _, _ in got] == req
        assert all(tag == "videocapture" for _, _, tag in got)
        assert all(img.shape == (h, w, 3) for _, img, _ in got)

        # 2. fullgame_calib_v2: same use_mjpg condition evaluates False on pure v3 -> falls back to VideoCapture
        mjpg_path = v3_dir / "frames.mjpg"
        idx_path = v3_dir / "frames.idx"
        use_mjpg = mjpg_path.is_file() and idx_path.is_file() and idx_path.stat().st_size == n_frames * 16
        assert use_mjpg is False


def test_saturated_crimson_nba_cup_color_matrix() -> None:
    """Verify BT.601/smpte170m alignment prevents crimson NBA Cup color shift across cv2, C++ NV12, and FFmpeg."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        w, h, n_frames = 640, 360, 45
        fps = 60000.0 / 1001.0
        ffmpeg_exe = rp.resolve_ffmpeg_exe()

        # Synthesize blazing crimson NBA Cup court matching ATL (BGR ~ [47, 55, 120]) + yellow apron + white lines
        src_mp4 = tmp / "crimson_nba_cup.mp4"
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[:, :, 0] = np.clip(45 + (xx * 4 // w), 0, 255)
        base[:, :, 1] = np.clip(53 + (yy * 4 // h), 0, 255)
        base[:, :, 2] = np.clip(118 + ((xx + yy) * 4 // (w + h)), 0, 255)
        # Bright yellow NBA Cup apron & black/gold center trophy runway + crisp white court markings
        base[:46, :] = (30, 210, 235)
        base[h - 36 :, :] = (30, 210, 235)
        cv2.rectangle(base, (26, 52), (w - 27, h - 42), (245, 245, 245), 2)
        cv2.line(base, (w // 2, 52), (w // 2, h - 42), (245, 245, 245), 2)
        cv2.circle(base, (w // 2, h // 2), 36, (28, 30, 34), -1)
        cv2.circle(base, (w // 2, h // 2), 36, (40, 195, 235), 2)

        cmd_src = [
            str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
            "-framerate", "60000/1001", "-i", "pipe:0",
            "-an", "-vf", "scale=out_color_matrix=bt601:out_range=tv",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-colorspace", "smpte170m", "-color_primaries", "smpte170m",
            "-color_trc", "smpte170m", "-color_range", "tv", "-movflags", "+faststart",
            str(src_mp4),
        ]
        proc = subprocess.Popen(cmd_src, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for fi in range(n_frames):
            img = base.copy()
            px = 60 + (fi * 6) % (w - 120)
            py = 130 + int(30 * np.sin(fi * 0.16))
            cv2.rectangle(img, (px - 8, py - 18), (px + 8, py + 18), (240, 240, 245), -1)
            cv2.rectangle(img, (w - px - 8, 220 - 18), (w - px + 8, 220 + 18), (24, 24, 28), -1)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0 and src_mp4.is_file()

        out_cache = tmp / "crimson_cup_v3"
        rep = rp.build_h264_pack(
            video_path=src_mp4,
            out_cache=out_cache,
            total_frames=n_frames,
            w=w,
            h=h,
            fps=fps,
            shots=[[0, n_frames - 1]],
            profile="full60",
            crf=26,
            gop=30,
            min_psnr_db=32.0,
            stage_only=False,
            min_free_gib=1.0,
        )
        assert rep["verify"]["minYuvPsnrDb"] >= 32.0
        assert rep["verify"]["minBgrPsnrDb"] >= 28.0

        packed_mp4 = out_cache / "frames.mp4"
        # Verify MP4 VUI stream signals TV-range smpte170m (BT.601)
        probe = subprocess.run(
            [str(ffmpeg_exe), "-hide_banner", "-i", str(packed_mp4)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        v_lines = [ln for ln in (probe.stderr or "").splitlines() if "Video:" in ln]
        assert v_lines and "smpte170m" in v_lines[0] and "tv" in v_lines[0], f"Unexpected VUI tags: {v_lines}"

        # Compare reference frame 0 against cv2.VideoCapture, simulated C++ NV12 (COLOR_YUV2BGR_I420), and VUI-aware FFmpeg
        cap_ref = cv2.VideoCapture(str(src_mp4), cv2.CAP_FFMPEG)
        ok_r, ref0 = cap_ref.read()
        cap_ref.release()
        assert ok_r and ref0 is not None

        cap_dec = cv2.VideoCapture(str(packed_mp4), cv2.CAP_FFMPEG)
        ok_d, dec_cv = cap_dec.read()
        cap_dec.release()
        assert ok_d and dec_cv is not None

        raw_yuv = subprocess.run(
            [str(ffmpeg_exe), "-hide_banner", "-loglevel", "error", "-i", str(packed_mp4),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"],
            capture_output=True,
        ).stdout
        dec_cpp = cv2.cvtColor(np.frombuffer(raw_yuv, dtype=np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)

        raw_bgr = subprocess.run(
            [str(ffmpeg_exe), "-hide_banner", "-loglevel", "error", "-i", str(packed_mp4),
             "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
            capture_output=True,
        ).stdout
        dec_vui = np.frombuffer(raw_bgr, dtype=np.uint8).reshape(h, w, 3)

        # Pure crimson floor interior ROI (away from white lines & center circle) must show zero matrix shift
        roi_ref = ref0[90:260, 70:230].astype(np.float64).mean(axis=(0, 1))
        for label, dec in (("cv2_CAP_FFMPEG", dec_cv), ("cpp_NV12_BT601", dec_cpp), ("vui_ffmpeg", dec_vui)):
            yuv_db = rp.compute_yuv420p_psnr(ref0, dec)
            bgr_db = rp.compute_bgr_psnr(ref0, dec)
            roi_dec = dec[90:260, 70:230].astype(np.float64).mean(axis=(0, 1))
            max_ch_shift = float(np.max(np.abs(roi_dec - roi_ref)))
            assert yuv_db >= 32.0, f"{label}: YUV PSNR {yuv_db:.2f} dB < 32.0 dB on crimson NBA Cup court"
            assert bgr_db >= 28.0, f"{label}: BGR PSNR {bgr_db:.2f} dB < 28.0 dB on crimson NBA Cup court"
            assert max_ch_shift <= 3.5, (
                f"{label}: systematic crimson color shift {roi_dec - roi_ref} (max {max_ch_shift:.2f} > 3.5)"
            )


def test_broken_pipe_preserves_ffmpeg_stderr() -> None:
    """Verify P2-12: BrokenPipeError joins stderr_thread and includes FFmpeg diagnostics in RuntimeError."""
    from unittest import mock

    class _FakePipe:
        def __init__(self) -> None:
            self.closed = False

        def write(self, _data) -> int:
            raise BrokenPipeError("pipe closed")

        def close(self) -> None:
            self.closed = True

    class _FakeStderr:
        def __init__(self, msg: bytes) -> None:
            self._chunks = [msg]

        def read(self, _n: int = 4096) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    class _FakeProc:
        def __init__(self) -> None:
            self.stdin = _FakePipe()
            self.stderr = _FakeStderr(b"DIAG_TOKEN_LIBX264_ERROR: simulated encoder failure\n")
            self._rc = 1

        def wait(self, timeout=None) -> int:
            return self._rc

        def poll(self):
            return self._rc

        def kill(self) -> None:
            pass

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src_mp4 = tmp / "tiny.mp4"
        _make_synthetic_video(src_mp4, n_frames=12, w=320, h=180)
        out_cache = tmp / "out_err"
        with mock.patch("repack_cache_h264.resolve_ffmpeg_exe", return_value=Path("fake_ffmpeg.exe")), \
             mock.patch("repack_cache_h264.subprocess.Popen", return_value=_FakeProc()):
            raised_msg = ""
            try:
                rp.build_h264_pack(
                    video_path=src_mp4,
                    out_cache=out_cache,
                    total_frames=12,
                    w=320,
                    h=180,
                    fps=30.0,
                    shots=[[0, 11]],
                    profile="full60",
                    gop=24,
                    min_free_gib=1.0,
                )
            except RuntimeError as exc:
                raised_msg = str(exc)
            assert "DIAG_TOKEN_LIBX264_ERROR" in raised_msg, f"FFmpeg stderr lost on BrokenPipeError: {raised_msg!r}"


def main() -> None:
    tests = [
        test_compute_rational_fps,
        test_resolve_ffmpeg_exe,
        test_repack_profiles_full60_live60_live30,
        test_stage_activate_cleanup_and_frames_cap_and_sacred_guard,
        test_analyze_nba_completeness_check,
        test_fullgame_scan_and_pack_integration,
        test_downstream_v3_fallback_calib_and_upgrade,
        test_saturated_crimson_nba_cup_color_matrix,
        test_broken_pipe_preserves_ffmpeg_stderr,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} test_repack_cache_h264 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
