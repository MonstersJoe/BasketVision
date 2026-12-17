"""Comprehensive unit tests for Phase 0 & Phase 3.1 Python ingest/teams/rosters/scan/calib upgrades.

Covers:
  1. `tools/nba_teams.py`: multi-word city/team parsing, longest-first matching, strict
     3-letter code handling (zero false positives on 'min'/'was'/all-caps prose), brand colors.
  2. `tools/nba_rosters.py`: 2024-25 pre/post deadline split + 2025-26 rosters across all 30 teams,
     compact per-era sizes, date-selected priors, custom overrides, cached +/-1d boxscore lookup,
     and silent offline/timeout fail-open.
  3. `tools/repack_cache_h264.py`: dynamic GOP `max(24, round(fps))` (24..60fps + real MP4 pack),
     fps-gated `live30_cut2` stride (`fps >= 45` only), and `resolve_ffmpeg_exe()`.
  4. `tools/analyze_nba.py`: `<=720p` & even-dim normalization for ALL local CFR/VFR inputs
     (including real FFmpeg transcode on >720p CFR & odd-dim video), game date extraction
     from explicit/filename/title/description/upload_date, and CLI forwarding to P1/P3/P4.
  5. `tools/fullgame_scan_and_pack.py`: `court_keypoints_v3 -> v2 -> v1` + `--kp-model` resolver,
     unconditional `q3StartFrame == -1` even on full 4-quarter games, auto GOP default.
  6. `tools/fullgame_calib_v2.py`: `court_keypoints_v3 -> v2 -> v1` + `--kp-model` resolver,
     `--seed-anchors` JSON loading + 4-pt DLT / 6-pt RANSAC H0 computation + single-seed-anchor
     4-DOF optical-flow propagation across a multi-second shot with 0 automatic KP detections.
"""

from __future__ import annotations

import datetime as dt_mod
import http.client
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.error
from unittest import mock

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import analyze_nba as anba
import fullgame_calib_v2 as fgcal
import fullgame_scan_and_pack as fgsp
import nba_rosters as ro
import nba_teams as nt
import repack_cache_h264 as rp


def test_nba_teams_title_and_filename_parsing() -> None:
    """Verify multi-word cities match accurately and English words ('min', 'was') never false-match."""
    # Multi-word cities & full team names
    assert nt.infer_teams_from_text("New York Knicks vs Los Angeles Lakers 10 min") == ("NYK", "LAL")
    assert nt.infer_teams_from_text("Los Angeles Lakers vs. LA Clippers") == ("LAL", "LAC")
    assert nt.infer_teams_from_text("Golden State Warriors vs. Oklahoma City Thunder") == ("GSW", "OKC")
    assert nt.infer_teams_from_text("New Orleans Pelicans @ San Antonio Spurs") == ("NOP", "SAS")
    assert nt.infer_teams_from_text("Portland Trail Blazers vs Philadelphia 76ers") == ("POR", "PHI")
    assert nt.infer_teams_from_text("New York vs Los Angeles Lakers") == ("NYK", "LAL")
    assert nt.infer_teams_from_text("Golden State vs New Orleans") == ("GSW", "NOP")
    assert nt.infer_teams_from_text("San Antonio vs Oklahoma City") == ("SAS", "OKC")
    assert nt.infer_teams_from_text("Cleveland Cavaliers vs. the Golden State Warriors") == ("CLE", "GSW")
    assert nt.infer_teams_from_text("new_york_knicks_vs_los_angeles_lakers.mp4") == ("NYK", "LAL")

    # Zero false matches on English words ("min", "was", "no", "sa") & all-caps prose
    assert nt.infer_teams_from_text("5 min highlights") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("game was crazy") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("This game was 10 min of highlights") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("Lakers game was 5 min long") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("Knicks 10 min recap was wild") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("THIS GAME WAS CRAZY | 5 MIN HIGHLIGHTS") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("Lakers 10 MIN Highlights") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("5_min_game_was_crazy.mp4") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("that was at min 5") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("no way sa is better") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("wasdal_seg") == ("HOME", "AWAY")
    assert nt.infer_teams_from_text("nba_20241212_q02_wide01") == ("HOME", "AWAY")

    # Valid uppercase codes & explicit filename matchups
    assert nt.infer_teams_from_text("MIN vs WAS Full Game") == ("MIN", "WAS")
    assert nt.infer_teams_from_text("MIN @ WAS (5 min highlights)") == ("MIN", "WAS")
    assert nt.infer_teams_from_text("NYK - LAL Full Game (10 min)") == ("NYK", "LAL")
    assert nt.infer_teams_from_text("Game 5: MIN at DEN") == ("MIN", "DEN")
    assert nt.infer_teams_from_text("GS @ NY") == ("GSW", "NYK")
    assert nt.infer_teams_from_text("WSH vs PHO") == ("WAS", "PHX")
    assert nt.infer_teams_from_text("2025-01-27-was-vs-dal") == ("WAS", "DAL")
    assert nt.infer_teams_from_text("2025-01-27-was-vs-dal_18m") == ("WAS", "DAL")
    assert nt.infer_teams_from_text("2024-12-03-hou-at-sac.mp4") == ("HOU", "SAC")
    assert nt.infer_teams_from_text("bos-det.mp4") == ("BOS", "DET")

    # Brand color table completeness
    assert set(nt.NBA_TEAM_COLORS.keys()) == set(nt.NBA_CODES)
    for code, (c1, c2) in nt.NBA_TEAM_COLORS.items():
        assert len(c1) == 7 and c1.startswith("#") and len(c2) == 7 and c2.startswith("#"), code


def test_nba_rosters_seasonal_split_and_boxscore_fail_open() -> None:
    """Verify pre/post 2024-25 + 2025-26 rosters, compactness, cached +/-1d boxscore, and offline fail-open."""
    # All 30 teams covered & compact per-era sizing (14..23 numbers/team, never diluted to 35+)
    for name, table in (
        ("PRE", ro.NBA_ROSTERS_2024_25_PRE),
        ("POST", ro.NBA_ROSTERS_2024_25_POST),
        ("2025_26", ro.NBA_ROSTERS_2025_26),
    ):
        assert set(table.keys()) == set(nt.NBA_CODES), f"{name} missing teams"
        for team, nums in table.items():
            assert 13 <= len(nums) <= 24, f"{name}[{team}] unexpected size {len(nums)}"
            for n in nums:
                assert ro.canonicalize_jersey(n) == n, f"Non-canonical jersey {n!r} in {name}[{team}]"

    # Pre-deadline (< 2025-02-07)
    dal_pre = ro.get_soft_roster_prior("DAL", mode="auto", game_date="2025-01-27")
    lal_pre = ro.get_soft_roster_prior("LAL", mode="auto", game_date="20250127")
    gsw_pre = ro.get_soft_roster_prior("GSW", mode="auto", game_date="2025-02-06")
    sac_pre = ro.get_soft_roster_prior("SAC", mode="auto", game_date="2025-01-15")
    sas_pre = ro.get_soft_roster_prior("SAS", mode="auto", game_date="2025-01-15")
    was_pre = ro.get_soft_roster_prior("WAS", mode="auto", game_date="2025-01-27")
    assert dal_pre is not None and "77" in dal_pre and "3" not in dal_pre and "32" not in dal_pre
    assert lal_pre is not None and "3" in lal_pre and "77" not in lal_pre
    assert gsw_pre is not None and "22" in gsw_pre and "10" not in gsw_pre
    assert sac_pre is not None and "5" in sac_pre and "8" not in sac_pre
    assert sas_pre is not None and "4" not in sas_pre
    assert was_pre is not None and "33" in was_pre and "32" not in was_pre

    # Post-deadline (2025-02-07 .. 2025-06-30)
    lal_post = ro.get_soft_roster_prior("LAL", mode="auto", game_date="2025-02-07")
    dal_post = ro.get_soft_roster_prior("DAL", mode="auto", game_date="2025-03-15")
    gsw_post = ro.get_soft_roster_prior("GSW", mode="auto", game_date="2025-03-15")
    sas_post = ro.get_soft_roster_prior("SAS", mode="auto", game_date="2025-03-15")
    sac_post = ro.get_soft_roster_prior("SAC", mode="auto", game_date="2025-03-15")
    tor_post = ro.get_soft_roster_prior("TOR", mode="auto", game_date="2025-03-15")
    mil_post = ro.get_soft_roster_prior("MIL", mode="auto", game_date="2025-03-15")
    was_post = ro.get_soft_roster_prior("WAS", mode="auto", game_date="2025-03-15")
    assert lal_post is not None and "77" in lal_post and "3" not in lal_post
    assert dal_post is not None and "3" in dal_post and "77" not in dal_post
    assert gsw_post is not None and "10" in gsw_post and "22" not in gsw_post
    assert sas_post is not None and "4" in sas_post
    assert sac_post is not None and "8" in sac_post and "5" not in sac_post
    assert tor_post is not None and "3" in tor_post
    assert mil_post is not None and "18" in mil_post
    assert was_post is not None and "32" in was_post and "33" not in was_post

    # 2025-26 season (>= 2025-07-01)
    dal_26 = ro.get_soft_roster_prior("DAL", mode="auto", game_date="2025-11-15")
    hou_26 = ro.get_soft_roster_prior("HOU", mode="auto", game_date="20251115")
    orl_26 = ro.get_soft_roster_prior("ORL", mode="auto", game_date="2025-11-15")
    mil_26 = ro.get_soft_roster_prior("MIL", mode="auto", game_date="2025-11-15")
    sas_26 = ro.get_soft_roster_prior("SAS", mode="auto", game_date="2025-11-15")
    phi_26 = ro.get_soft_roster_prior("PHI", mode="auto", game_date="2025-11-15")
    cha_26 = ro.get_soft_roster_prior("CHA", mode="auto", game_date="2025-11-15")
    uta_26 = ro.get_soft_roster_prior("UTA", mode="auto", game_date="2025-11-15")
    was_26 = ro.get_soft_roster_prior("WAS", mode="auto", game_date="2025-11-15")
    assert dal_26 is not None and {"3", "32"}.issubset(dal_26) and "77" not in dal_26
    assert hou_26 is not None and "7" in hou_26
    assert orl_26 is not None and "3" in orl_26
    assert mil_26 is not None and {"0", "3"}.issubset(mil_26)
    assert sas_26 is not None and {"1", "2", "4"}.issubset(sas_26)
    assert phi_26 is not None and "77" in phi_26
    assert cha_26 is not None and "7" in cha_26
    assert uta_26 is not None and "19" in uta_26
    assert was_26 is not None and {"0", "7", "12", "18", "20"}.issubset(was_26)

    # Backward-compatible calls (no game_date)
    was_def = ro.get_soft_roster_prior("WAS")
    assert was_def is not None and {"0", "8", "13", "18", "20", "24", "33"}.issubset(was_def)
    assert not ({"11", "21", "25", "26"} & was_def)
    assert ro.get_soft_roster_prior("WAS", "off") is None
    assert ro.get_soft_roster_prior("HOME", "auto") is None

    # Boxscore cache hit on exact date & date-1d (cross-timezone safety), plus offline silent fail-open
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cache_dir = root / "bin" / "data" / "cache" / "_rosters_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Write cached boxscore for 2025-11-14 (one day before query date 2025-11-15)
        (cache_dir / "2025-11-14_LAL.json").write_text(
            json.dumps({"date": "2025-11-14", "team": "LAL", "jerseys": ["77", "23", "15", "00"]}),
            encoding="utf-8",
        )
        hit = ro.get_soft_roster_prior("LAL", mode="boxscore", project_root=root, game_date="2025-11-15")
        assert hit == {"77", "23", "15", "00"}, f"Expected +/-1d cached boxscore hit, got {hit}"

        # Offline / network error (including http.client.HTTPException) must silently fail open
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            fb_box = ro.get_soft_roster_prior("DAL", mode="boxscore", project_root=root, game_date="2025-11-15")
            assert fb_box == set(ro.NBA_ROSTERS_2025_26["DAL"])
            fb_auto = ro.get_soft_roster_prior(
                "DAL", mode="auto", project_root=root, game_date="2025-01-27", allow_online=True
            )
            assert fb_auto == set(ro.NBA_ROSTERS_2024_25_PRE["DAL"])

        with mock.patch("urllib.request.urlopen", side_effect=http.client.IncompleteRead(b"partial")):
            assert ro._http_get_json("https://example.invalid/box.json", timeout_sec=1.0) is None
            fb_http = ro.get_soft_roster_prior("DAL", mode="boxscore", project_root=root, game_date="2025-11-15")
            assert fb_http == set(ro.NBA_ROSTERS_2025_26["DAL"])

    # parse_game_date must handle datetime (subclass of date) without returning ISO timestamp
    assert ro.parse_game_date(dt_mod.datetime(2025, 3, 15, 22, 30, 0)) == "2025-03-15"
    assert ro.parse_game_date(dt_mod.date(2025, 1, 27)) == "2025-01-27"
    assert ro.parse_game_date("2025-02-31") is None
    assert ro.select_roster_era(dt_mod.datetime(2025, 3, 15, 19, 0, 0)) == "2024-25-post"

    # Verify JSON parsers for official NBA CDN & ESPN summary payloads
    nba_sample = {
        "game": {
            "homeTeam": {"teamTricode": "LAL", "players": [{"jerseyNum": "77"}, {"jerseyNum": "23"}, {"jerseyNum": "00"}]},
            "awayTeam": {"teamTricode": "GS", "players": [{"jerseyNum": "30"}, {"jerseyNum": "10"}]},
        }
    }
    parsed_nba = ro._extract_jerseys_from_nba_boxscore(nba_sample)
    assert parsed_nba == {"LAL": {"77", "23", "00"}, "GSW": {"30", "10"}}

    espn_sample = {
        "boxscore": {
            "players": [
                {
                    "team": {"abbreviation": "WSH"},
                    "statistics": [{"athletes": [{"athlete": {"jersey": "0"}}, {"athlete": {"jersey": "12"}}]}],
                }
            ]
        }
    }
    parsed_espn = ro._extract_jerseys_from_espn_summary(espn_sample)
    assert parsed_espn == {"WAS": {"0", "12"}}


def _write_synthetic_mp4(
    out_mp4: Path,
    w: int,
    h: int,
    fps_num: int = 30,
    fps_den: int = 1,
    n_frames: int = 60,
    pix_fmt: str = "yuv420p",
) -> None:
    """Create a smooth synthetic court-like MP4 via FFmpeg (supports odd dims via yuv444p)."""
    ffmpeg_exe = rp.resolve_ffmpeg_exe()
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.zeros((h, w, 3), dtype=np.uint8)
    base[:, :, 0] = np.clip(95 + (xx * 30 // max(w, 1)), 0, 255)
    base[:, :, 1] = np.clip(145 + (yy * 35 // max(h, 1)), 0, 255)
    base[:, :, 2] = np.clip(185 + ((xx + yy) * 25 // max(w + h, 1)), 0, 255)
    cv2.rectangle(base, (12, 12), (max(14, w - 13), max(14, h - 13)), (235, 235, 235), 2)
    cmd = [
        str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
        "-framerate", f"{fps_num}/{fps_den}", "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-pix_fmt", pix_fmt,
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(n_frames):
        img = base.copy()
        px = 24 + (fi * 3) % max(1, w - 48)
        py = h // 2 + int(min(20, h // 6) * math.sin(fi * 0.15))
        cv2.circle(img, (px, py), max(4, min(10, h // 20)), (40, 110, 220), -1)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    assert ret == 0 and out_mp4.is_file(), f"FFmpeg synth failed (rc={ret}): {err}"


def test_repack_dynamic_gop_and_live30_stride() -> None:
    """Verify dynamic GOP max(24, round(fps)), fps>=45 live30_cut2 guard, and real 30fps MP4 packing."""
    assert rp.compute_default_gop(15.0) == 24
    assert rp.compute_default_gop(23.976) == 24
    assert rp.compute_default_gop(24.0) == 24
    assert rp.compute_default_gop(25.0) == 25
    assert rp.compute_default_gop(29.97) == 30
    assert rp.compute_default_gop(30.0) == 30
    assert rp.compute_default_gop(50.0) == 50
    assert rp.compute_default_gop(59.94) == 60
    assert rp.compute_default_gop(60.0) == 60

    # live30_cut2 stride must NEVER halve 24/25/30fps, and MUST halve 50/59.94/60fps
    for low_fps in (23.976, 24.0, 25.0, 29.97, 30.0, 44.9):
        assert rp.resolve_live_stride("live30_cut2", low_fps) == 1
        assert anba.effective_h264_live_stride("live30_cut2", low_fps) == 1
        keep, vidx, vf = rp.build_frame_selection_plan(120, low_fps, [[20, 80]], profile="live30_cut2", pad_frames=5)
        assert vidx is not None
        assert bool(np.all(keep[20:81])), f"live30_cut2 dropped live frames at {low_fps} fps!"

    for hi_fps in (45.0, 50.0, 59.94, 60.0):
        assert rp.resolve_live_stride("live30_cut2", hi_fps) == 2
        keep, vidx, _ = rp.build_frame_selection_plan(120, hi_fps, [[20, 80]], profile="live30_cut2", pad_frames=5)
        assert vidx is not None
        assert int(np.sum(keep[20:80])) == 30

    # End-to-end 30fps pack with default gop=0 -> meta['gop'] == 30 & exact IDR cadence
    exe = rp.resolve_ffmpeg_exe()
    assert exe.is_file()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "clip30.mp4"
        _write_synthetic_mp4(src, 320, 180, fps_num=30, fps_den=1, n_frames=90)
        out_cache = tmp / "cache30"
        rep = rp.build_h264_pack(
            video_path=src,
            out_cache=out_cache,
            total_frames=90,
            w=320,
            h=180,
            fps=30.0,
            shots=[[15, 75]],
            profile="live30_cut2",
            gop=0,
            pad_frames=5,
            min_free_gib=1.0,
        )
        assert rep["meta"]["gop"] == 30
        assert rep["gopSpot"]["keyframe_indices"] == list(range(0, rep["meta"]["videoFrames"], 30))


def test_analyze_nba_normalization_date_and_cli_forwarding() -> None:
    """Verify <=720p/even-dim CFR normalization (logic + real FFmpeg), game date parsing, and P1/P3/P4 forwarding."""
    # Normalized dimension math
    assert anba.compute_normalized_dims(1920, 1080) == (1280, 720)
    assert anba.compute_normalized_dims(3840, 2160) == (1280, 720)
    assert anba.compute_normalized_dims(1279, 720) == (1278, 720)
    assert anba.compute_normalized_dims(1280, 719) == (1280, 718)
    assert anba.compute_normalized_dims(1080, 1080) == (720, 720)
    assert anba.compute_normalized_dims(1280, 720) == (1280, 720)
    assert anba.compute_normalized_dims(854, 480) == (854, 480)

    # Trigger evaluation: ALL local CFR >720p and odd-dim MP4s MUST normalize!
    need_1080, reasons_1080, _ = anba.evaluate_normalization_need(1920, 1080, 59.94, 59.94, ".mp4", is_web=False)
    assert need_1080 and any("res>" in r for r in reasons_1080)

    need_4k, _, _ = anba.evaluate_normalization_need(3840, 2160, 30.0, 30.0, ".mp4", is_web=False)
    assert need_4k

    need_odd_w, reasons_ow, _ = anba.evaluate_normalization_need(1279, 720, 30.0, 30.0, ".mp4", is_web=False)
    assert need_odd_w and any("odd_dims" in r for r in reasons_ow)

    need_odd_h, reasons_oh, _ = anba.evaluate_normalization_need(1280, 719, 30.0, 30.0, ".mp4", is_web=False)
    assert need_odd_h and any("odd_dims" in r for r in reasons_oh)

    need_vfr, reasons_vfr, _ = anba.evaluate_normalization_need(1280, 720, 29.97, 60.0, ".mp4", is_web=False)
    assert need_vfr and any("vfr" in r for r in reasons_vfr)

    # P1-6 regressions: 1k tbr VFR MP4, CFR .mkv/.webm, and >60fps CFR MP4
    ff_1k = "  Stream #0:0[0x1]: Video: h264, yuv420p, 1280x720, 29.97 fps, 1k tbr, 1000 tbn"
    info_1k = anba.parse_ffmpeg_stream_info(ff_1k)
    assert info_1k["w"] == 1280 and info_1k["h"] == 720
    assert abs(info_1k["avg_fps"] - 29.97) < 1e-3 and info_1k["tbr_fps"] == 1000.0
    need_1k, reasons_1k, _ = anba.evaluate_normalization_need(
        info_1k["w"], info_1k["h"], info_1k["avg_fps"], info_1k["tbr_fps"], ".mp4", is_web=False
    )
    assert need_1k and any("vfr" in r for r in reasons_1k), f"1k tbr VFR MP4 missed: {reasons_1k}"

    ff_90k = "  Stream #0:0: Video: hevc, yuv420p, 1280x720, 30 fps, 1.5k tbr, 90k tbn"
    info_90k = anba.parse_ffmpeg_stream_info(ff_90k)
    assert info_90k["tbr_fps"] == 1500.0

    for ext in (".mkv", ".webm"):
        need_cont, reasons_cont, _ = anba.evaluate_normalization_need(1280, 720, 30.0, 30.0, ext, is_web=False)
        assert need_cont and any(f"container({ext})" in r for r in reasons_cont), f"CFR {ext} skipped norm: {reasons_cont}"

    need_hfr, reasons_hfr, tgt_hfr = anba.evaluate_normalization_need(1280, 720, 120.0, 120.0, ".mp4", is_web=False)
    assert need_hfr and any("fps>60" in r for r in reasons_hfr) and tgt_hfr == 60.0, f">60fps CFR missed: {reasons_hfr}"

    need_clean, _, _ = anba.evaluate_normalization_need(1280, 720, 59.94, 59.94, ".mp4", is_web=False)
    assert not need_clean

    # Real FFmpeg end-to-end normalization on local CFR 1600x900, odd-dim 641x360, and hash collision / --force
    ffmpeg_exe = rp.resolve_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        inbox = tmp / "inbox"

        mp4_hd = tmp / "local_cfr_900p.mp4"
        _write_synthetic_mp4(mp4_hd, 1600, 900, fps_num=30, fps_den=1, n_frames=18)
        norm_hd = anba.check_vfr_and_normalize(mp4_hd, inbox, ffmpeg_exe, is_web=False)
        assert norm_hd != mp4_hd and norm_hd.is_file()
        cap = cv2.VideoCapture(str(norm_hd), cv2.CAP_FFMPEG)
        nw, nh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert nw == 1280 and nh == 720

        # Same filename stem in two different directories must NOT collide in inbox cache
        dir_a = tmp / "dir_a"
        dir_b = tmp / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        same_a = dir_a / "game.mp4"
        same_b = dir_b / "game.mp4"
        _write_synthetic_mp4(same_a, 1400, 788, fps_num=30, fps_den=1, n_frames=12)
        _write_synthetic_mp4(same_b, 1400, 788, fps_num=30, fps_den=1, n_frames=18)
        out_a = anba.check_vfr_and_normalize(same_a, inbox, ffmpeg_exe, is_web=False)
        out_b = anba.check_vfr_and_normalize(same_b, inbox, ffmpeg_exe, is_web=False)
        assert out_a != out_b, f"Hash collision for same stem in different dirs: {out_a} == {out_b}"
        assert out_a.is_file() and out_b.is_file()

        # force=True must re-encode instead of reusing cached _cfr720.mp4
        old_mtime = out_a.stat().st_mtime_ns
        os.utime(out_a, ns=(old_mtime - 5_000_000_000, old_mtime - 5_000_000_000))
        stale_mtime = out_a.stat().st_mtime_ns
        out_a_forced = anba.check_vfr_and_normalize(same_a, inbox, ffmpeg_exe, is_web=False, force=True)
        assert out_a_forced == out_a and out_a_forced.stat().st_mtime_ns > stale_mtime

        mp4_odd = tmp / "local_cfr_odd.mp4"
        _write_synthetic_mp4(mp4_odd, 641, 360, fps_num=30, fps_den=1, n_frames=18, pix_fmt="yuv444p")
        norm_odd = anba.check_vfr_and_normalize(mp4_odd, inbox, ffmpeg_exe, is_web=False)
        assert norm_odd != mp4_odd and norm_odd.is_file()
        cap = cv2.VideoCapture(str(norm_odd), cv2.CAP_FFMPEG)
        ow, oh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert ow == 640 and oh == 360 and (ow % 2) == 0 and (oh % 2) == 0

    # Game date parsing priority
    assert anba.extract_game_date(boxscore_date="20250315", filename="2025-01-27-was-vs-dal") == "2025-03-15"
    assert anba.extract_game_date(filename="2025-01-27-was-vs-dal") == "2025-01-27"
    assert anba.extract_game_date(filename="nba_20241212_q02_wide01") == "2024-12-12"
    assert anba.extract_game_date(title="Knicks vs Lakers", description="Classic game on February 27, 2025.") == "2025-02-27"
    assert anba.extract_game_date(title="Knicks vs Lakers", upload_date="20251108") == "2025-11-08"
    assert anba.extract_game_date(title="No date here") is None

    # CLI parser & stage command forwarding (including --wasb-model, --handler-model, --force)
    ap = anba.build_arg_parser()
    parsed = ap.parse_args([
        "--input", "clip.mp4",
        "--boxscore-date", "2025-11-15",
        "--roster-prior", "boxscore",
        "--kp-model", "bin/data/models/court_keypoints_v3.onnx",
        "--wasb-model", "bin/data/models/ball_temporal_wasb3f_v2.onnx",
        "--handler-model", "bin/data/models/ball_handler_v2.onnx",
        "--seed-anchors", "anchors.json",
        "--force",
    ])
    assert parsed.boxscore_date == "2025-11-15"
    assert parsed.roster_prior == "boxscore"
    assert parsed.kp_model == "bin/data/models/court_keypoints_v3.onnx"
    assert parsed.wasb_model == "bin/data/models/ball_temporal_wasb3f_v2.onnx"
    assert parsed.handler_model == "bin/data/models/ball_handler_v2.onnx"
    assert parsed.force is True

    cmds = anba.build_stage_commands(
        python_exe=sys.executable,
        video_path=Path("clip.mp4"),
        cache_dir=Path("bin/data/cache/demo"),
        work_dir=Path("obj/clip_work/demo"),
        clip_id="demo",
        title="NYK vs LAL",
        team_a="NYK",
        team_b="LAL",
        court_spec="courts/nba.json",
        max_minutes=0.0,
        detector_model="ebard",
        kp_model=parsed.kp_model,
        wasb_model=parsed.wasb_model,
        handler_model=parsed.handler_model,
        game_date="2025-11-15",
        roster_prior=parsed.roster_prior,
        seed_anchors=parsed.seed_anchors,
        force=parsed.force,
    )
    assert "--kp-model" in cmds["p1"] and parsed.kp_model in cmds["p1"]
    assert "--kp-model" in cmds["p3"] and "--seed-anchors" in cmds["p3"]
    assert "--kp-model" not in cmds["p4"], "Unused --kp-model should not be forwarded to P4"
    assert "--wasb-model" in cmds["p4"] and parsed.wasb_model in cmds["p4"]
    assert "--handler-model" in cmds["p4"] and parsed.handler_model in cmds["p4"]
    assert "--game-date" in cmds["p4"] and "2025-11-15" in cmds["p4"]
    assert "--roster-prior" in cmds["p4"] and "boxscore" in cmds["p4"]
    assert "--force-c" in cmds["p4"] and "--force-rescan" in cmds["p4"] and "--force-wasb" in cmds["p4"]


def test_kp_model_resolution_and_p1_q3_start_frame() -> None:
    """Verify v3 -> v2 -> v1 + explicit override resolution in P1 & P3, and P1 q3StartFrame == -1."""
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td)
        v1 = mdir / "court_keypoints.onnx"
        v2 = mdir / "court_keypoints_v2.onnx"
        v3 = mdir / "court_keypoints_v3.onnx"
        custom = mdir / "custom_kp.onnx"

        v1.write_bytes(b"v1")
        assert fgsp.resolve_kp_model_path("", models_dir=mdir) == v1
        assert fgcal.resolve_kp_model_path("", models_dir=mdir) == v1

        v2.write_bytes(b"v2")
        assert fgsp.resolve_kp_model_path("", models_dir=mdir) == v2
        assert fgcal.resolve_kp_model_path("", models_dir=mdir) == v2

        v3.write_bytes(b"v3")
        assert fgsp.resolve_kp_model_path("", models_dir=mdir) == v3
        assert fgcal.resolve_kp_model_path("", models_dir=mdir) == v3
        # P2-8: "auto" (case-insensitive) must trigger auto-resolution, not PROJECT/"auto"
        assert fgsp.resolve_kp_model_path("auto", models_dir=mdir) == v3
        assert fgsp.resolve_kp_model_path(" AUTO ", models_dir=mdir) == v3
        assert fgcal.resolve_kp_model_path("auto", models_dir=mdir) == v3
        assert fgcal.resolve_kp_model_path(" AUTO ", models_dir=mdir) == v3

        custom.write_bytes(b"custom")
        assert fgsp.resolve_kp_model_path(str(custom), models_dir=mdir) == custom
        assert fgcal.resolve_kp_model_path(str(custom), models_dir=mdir) == custom

        # CWD-relative existing file must be found before prepending PROJECT
        orig_cwd = Path.cwd()
        try:
            os.chdir(mdir)
            assert fgsp.resolve_kp_model_path("custom_kp.onnx", models_dir=mdir) == custom.resolve()
            assert fgcal.resolve_kp_model_path("custom_kp.onnx", models_dir=mdir) == custom.resolve()
        finally:
            os.chdir(orig_cwd)

        # P1-10: shots_scan.json signature validator must reject video/model/max_minutes changes
        vid_a = mdir / "vid_a.mp4"
        vid_b = mdir / "vid_b.mp4"
        vid_a.write_bytes(b"video_a")
        vid_b.write_bytes(b"video_b_different")
        vp_s, vsz, vmt = fgsp._file_identity(vid_a)
        kp_s, ksz, kmt = fgsp._file_identity(v3)
        valid_scan = {
            "totalFrames": 300, "w": 1280, "h": 720, "fps": 30.0,
            "shots": [[0, 299]], "quarters": [{"name": "CLIP", "startFrame": 0, "endFrame": 299}],
            "videoPath": vp_s, "videoSize": vsz, "videoMtimeNs": vmt,
            "kpModel": kp_s, "kpModelSize": ksz, "kpModelMtimeNs": kmt,
            "maxMinutes": 0.0,
        }
        assert fgsp.is_valid_scan_cache(valid_scan, vid_a, v3, 0.0)[0] is True
        assert fgsp.is_valid_scan_cache(valid_scan, vid_b, v3, 0.0)[0] is False
        assert fgsp.is_valid_scan_cache(valid_scan, vid_a, v2, 0.0)[0] is False
        assert fgsp.is_valid_scan_cache(valid_scan, vid_a, v3, 5.0)[0] is False

        # P1 write_match_manifest MUST write q3StartFrame == -1 unconditionally even with 4 quarters
        out_cache = mdir / "fullgame_cache"
        out_cache.mkdir()
        scan = {
            "w": 1280,
            "h": 720,
            "fps": 60.0,
            "totalFrames": 320000,
            "shots": [[1000, 70000], [80000, 150000], [170000, 240000], [250000, 315000]],
            "quarters": [
                {"name": "Q1", "startFrame": 0, "endFrame": 79999},
                {"name": "Q2", "startFrame": 80000, "endFrame": 164999},
                {"name": "Q3", "startFrame": 165000, "endFrame": 244999},
                {"name": "Q4", "startFrame": 245000, "endFrame": 319999},
            ],
        }
        mpath = fgsp.write_match_manifest(
            out_cache, Path("2025-01-27-was-vs-dal.mp4"), scan, 320000,
            clip_id="demo_fg", title="WAS vs DAL", team_a="WAS", team_b="DAL",
            court_spec="courts/nba.json",
        )
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        assert manifest["q3StartFrame"] == -1, f"P1 must write q3StartFrame=-1, got {manifest['q3StartFrame']}"
        assert len(manifest["quarters"]) == 4

    # P1 CLI arg defaults
    p1_args = fgsp.build_arg_parser().parse_args(["--video", "v.mp4", "--out-cache", "c", "--work", "w"])
    assert p1_args.h264_gop == 0
    assert p1_args.kp_model == ""


def _make_synthetic_broadcast_h(yaw_rad: float = 0.0, focal_px: float = 1500.0, fw: int = 1280, fh: int = 720) -> np.ndarray:
    """Create a physically valid NBA main-broadcast court-to-image homography (meters -> pixels)."""
    C_rh = np.array([14.325, 28.5, -10.5], dtype=np.float64)
    target = np.array([14.325 + 6.0 * math.sin(yaw_rad), 7.62, 0.0], dtype=np.float64)
    z_axis = target - C_rh
    z_axis /= np.linalg.norm(z_axis)
    # World down is +Z_rh = (0, 0, 1) -> camera Y points downward on screen
    world_down = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(world_down, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    rvec, _ = cv2.Rodrigues(R)
    return fgcal._homography_from_ptz(C_rh, rvec.ravel(), focal_px, fw * 0.5, fh * 0.5)


def test_calib_seed_anchors_h0_and_propagation() -> None:
    """Verify --seed-anchors JSON parsing, 4-pt DLT / 6-pt RANSAC H0 solve, and single-seed 4-DOF propagation."""
    fw, fh = 1280, 720
    H_gt = _make_synthetic_broadcast_h(yaw_rad=0.0, focal_px=1450.0, fw=fw, fh=fh)
    assert fgcal.sanity_check_h(H_gt, fw, fh), "Synthetic broadcast H_gt must pass sanity_check_h"

    proj_all = fgcal.project_pts(fgcal.COURT_VERTS, H_gt)
    in_view = [
        i for i in range(len(fgcal.COURT_VERTS))
        if 40.0 <= proj_all[i, 0] <= fw - 40.0 and 40.0 <= proj_all[i, 1] <= fh - 40.0
    ]
    assert len(in_view) >= 8, f"Expected >=8 visible court keypoints, got {len(in_view)}"

    # Pick 4 well-spread points (DLT) and 6 well-spread points with 1 corrupted outlier (RANSAC)
    spread_6 = [in_view[int(round(k * (len(in_view) - 1) / 5))] for k in range(6)]
    outlier_idx = next(i for i in in_view if i not in spread_6)
    pts_4 = [[int(idx), float(proj_all[idx, 0]), float(proj_all[idx, 1])] for idx in (spread_6[0], spread_6[2], spread_6[3], spread_6[5])]
    pts_6_noisy = [
        [int(idx), float(proj_all[idx, 0] + (0.3 if k % 2 == 0 else -0.3)), float(proj_all[idx, 1] + 0.2)]
        for k, idx in enumerate(spread_6)
    ]
    # Add 7th gross outlier point to verify MAGSAC rejects it cleanly
    pts_7_outlier = pts_6_noisy + [[int(outlier_idx), float(proj_all[outlier_idx, 0] + 120.0), float(proj_all[outlier_idx, 1] - 90.0)]]

    with tempfile.TemporaryDirectory() as td:
        seed_json = Path(td) / "seeds.json"
        seed_json.write_text(
            json.dumps([
                {"frame": 10, "points": pts_4},
                {"frame": 70, "points": pts_7_outlier},
                {"frame": 99, "points": pts_4[:3]},  # <4 pts -> must be skipped cleanly
            ]),
            encoding="utf-8",
        )
        loaded = fgcal.load_seed_anchors(seed_json, fw, fh)
        assert set(loaded.keys()) == {10, 70}

        for fi in (10, 70):
            anc = loaded[fi]
            assert fgcal.sanity_check_h(anc["H"], fw, fh)
            assert fgcal.cpp_check_calib_h(anc["H"], fw, fh)
            p_rec = fgcal.project_pts(fgcal.COURT_VERTS[in_view], anc["H"])
            med_err = float(np.median(np.linalg.norm(p_rec - proj_all[in_view], axis=1)))
            assert med_err < 2.0, f"Seed frame {fi} reprojection error too high: {med_err:.2f} px"
            assert anc["C_rh"] is not None and anc["C_rh"][1] > 15.0 and -anc["C_rh"][2] > 2.0

    # Verify 1-seed-anchor propagation across a 180-frame (3s @ 60fps) panning shot via 4-DOF flow
    fps = 60.0
    flow_frames = list(range(0, 181, 2))  # 30 Hz flow, 91 samples spanning 3.0s (> default 2.0s span!)
    H_by_k = [_make_synthetic_broadcast_h(yaw_rad=-0.12 + 0.24 * (k / (len(flow_frames) - 1)), focal_px=1450.0, fw=fw, fh=fh) for k in range(len(flow_frames))]
    flow_dhs: list[np.ndarray | None] = [None]
    flow_shifts = [0.0]
    for k in range(1, len(flow_frames)):
        dH = H_by_k[k] @ np.linalg.inv(H_by_k[k - 1])
        dH /= dH[2, 2]
        flow_dhs.append(dH)
        flow_shifts.append(2.5)

    # ONLY 1 seed anchor at frame 0 — zero other KP anchors!
    single_anchor = {0: (H_by_k[0], 0.5, 20.0, 1450.0)}
    fused = fgcal.fuse_shot_flow_and_anchors(
        0, 180, flow_frames, flow_dhs, flow_shifts, single_anchor,
        fw, fh, fps, max_fallback_span_s=5.0,
    )
    assert len(fused) == 181, f"Expected all 181 frames propagated from 1 seed anchor, got {len(fused)}"
    # Check accuracy at frame 180 (3.0s away from the single seed anchor!)
    p_gt_end = fgcal.project_pts(fgcal.COURT_VERTS[in_view], H_by_k[-1])
    p_est_end = fgcal.project_pts(fgcal.COURT_VERTS[in_view], fused[180][0])
    end_err = float(np.median(np.linalg.norm(p_est_end - p_gt_end, axis=1)))
    assert end_err < 3.0, f"Propagated end-frame error too high: {end_err:.2f} px"
    assert all(fgcal.cpp_check_calib_h(h, fw, fh) for h, _ in fused.values())

    # Verify _trim_and_split_by_ptz preserves a shot with 1 seed anchor & 0 other KP hits
    kp_eval = {0: {"is_valid_main": True, "all_med_err": 0.5, "has_kps": True}}
    for fi in flow_frames[1::3]:
        kp_eval[fi] = {"is_valid_main": False, "all_med_err": 999.0, "has_kps": False}
    assert fgcal._trim_and_split_by_ptz(flow_frames, kp_eval, fps, seed_frames=None) == []
    kept = fgcal._trim_and_split_by_ptz(flow_frames, kp_eval, fps, seed_frames={0})
    assert kept == [(0, len(flow_frames) - 1)], f"Expected full shot preserved with seed anchor, got {kept}"

    # P1-7 regression: seed anchor surrounded by high-error raw KP frames (has_kps=True, all_med_err=55.0 > 40px)
    # on a 6-second shot (360 frames @ 60fps) must NEVER be split or edge-trimmed away!
    long_flow = list(range(0, 361, 2))  # 6.0s at 30 Hz flow
    seed_mid = 180
    kp_eval_bad_kps = {}
    for fi in long_flow[::3]:  # 10 Hz KP frames across the entire 6s shot
        if fi == seed_mid:
            kp_eval_bad_kps[fi] = {"is_valid_main": True, "all_med_err": 0.6, "has_kps": True}
        else:
            kp_eval_bad_kps[fi] = {"is_valid_main": False, "all_med_err": 55.0, "has_kps": True}
    assert fgcal._trim_and_split_by_ptz(long_flow, kp_eval_bad_kps, fps, seed_frames=None) == []
    kept_seed = fgcal._trim_and_split_by_ptz(long_flow, kp_eval_bad_kps, fps, seed_frames={seed_mid})
    assert kept_seed == [(0, len(long_flow) - 1)], (
        f"P1-7 regression: seed-anchored shot with has_kps=True, err=55.0px was split/dropped: {kept_seed}"
    )


def test_p1_scan_sensitivity_and_boundary_refinement() -> None:
    """Verify P1 scan defaults (kp_thr=0.30, min_shot_sec=1.2s, boundary=0.25) & +-stride refinement with 0% cutaway leak."""
    import inspect

    assert fgsp.DEFAULT_P1_KP_THR == 0.30
    assert fgsp.DEFAULT_P1_BOUNDARY_KP_THR == 0.25
    assert fgsp.DEFAULT_P1_MIN_SHOT_SEC == 1.2
    sig = inspect.signature(fgsp.run_shot_scan)
    assert sig.parameters["kp_thr"].default == 0.30
    assert sig.parameters["boundary_kp_thr"].default == 0.25
    assert sig.parameters["min_shot_sec"].default == 1.2

    # 7-minute clip @ 60fps (stride=30):
    # - Shot A: coarse live samples at [780, 810, ..., 1260] -> [780, 1289]; genuine live actually starts at 758 (DET fi=762)
    # - Shot B: short 1.5s live shot at [8760, 8790, 8820] -> [8760, 8849] (90f = 1.5s >= 1.2s, previously dropped < 2.0s!)
    # - Blip C: 0.5s single-sample blip at [4500] -> [4500, 4529] (30f = 0.5s < 1.2s -> MUST stay dropped!)
    fps = 60.0
    stride = 30
    total_frames = 25200  # 7 min
    live_coarse = set(range(780, 1290, stride)) | {4500, 8760, 8790, 8820}
    samples = [(fi, 10 if fi in live_coarse else 0, 8 if fi in live_coarse else 0) for fi in range(0, total_frames, stride)]

    shots = fgsp.segment_shots_from_samples(samples, total_frames=total_frames, fps=fps, stride=stride, min_kp=5)
    assert shots == [[780, 1289], [8760, 8849]], f"Unexpected coarse shots (min_shot_sec=1.2s): {shots}"

    # Boundary refinement outward by +-stride at boundary_kp_thr=0.25:
    # True broadcast live frames: [758..1312] (cutaways < 758 and > 1312 have 0 kps!) and [8740..8860]
    def _mock_probe(fi: int) -> int:
        if 758 <= fi <= 1312:
            return 7
        if 8740 <= fi <= 8860:
            return 6
        return 0  # cutaway: 0 kps >= 0.25

    refined = fgsp.refine_shot_boundaries(shots, total_frames=total_frames, fps=fps, stride=stride, probe_kp_count=_mock_probe, min_kp=5)
    assert len(refined) == 2
    s0, e0 = refined[0]
    s1, e1 = refined[1]
    # Must recover fi=762 (pre-780) and fi=1305 (post-1289) while leaking ZERO cutaway frames (<758 or >1312)!
    assert 758 <= s0 <= 762, f"Start refinement missed fi=762 or leaked cutaway: s0={s0}"
    assert 1305 <= e0 <= 1312, f"End refinement missed post-shot live or leaked cutaway: e0={e0}"
    assert 8740 <= s1 <= 8745 and 8855 <= e1 <= 8860, f"Short shot refinement unexpected: [{s1}, {e1}]"


def main() -> None:
    tests = [
        test_nba_teams_title_and_filename_parsing,
        test_nba_rosters_seasonal_split_and_boxscore_fail_open,
        test_repack_dynamic_gop_and_live30_stride,
        test_analyze_nba_normalization_date_and_cli_forwarding,
        test_kp_model_resolution_and_p1_q3_start_frame,
        test_p1_scan_sensitivity_and_boundary_refinement,
        test_calib_seed_anchors_h0_and_propagation,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} test_py_2025_phase0_3 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
