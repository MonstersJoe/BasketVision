"""FrameCache v3 closed-GOP zero-B-frame H.264 packer and zero-race staging tool.

Converts or packs an NBA ClipBundle's display-frame layer into FrameCache v3:
  - `frames.mp4`: strict closed-GOP (`-g G -keyint_min G -sc_threshold 0`),
    zero-B-frame (`-bf 0`), constant-frame-rate (`-fps_mode cfr`), audio-free
    (`-an`), faststart (`+faststart`), BT.601 (`smpte170m` TV-range) `yuv420p` High@L4.1 H.264
    so FFmpeg encoding, OpenCV `cv2.VideoCapture`, C++ `Mp4RandomReader` (`cv::COLOR_YUV2RGB_NV12`),
    and VUI-aware players all agree on color space with zero saturated-color shift.
  - `frames.vidx` (optional): little-endian `int32[frames]` mapping each logical
    timeline frame `0..frames-1` to a video stream frame `0..videoFrames-1`.
    Omitted in `full60` profile (`videoFrames == frames`); written in hybrid
    profiles (`live60_cut2`, `live30_cut2`).
  - `meta.json`: v3 `h264_mp4` metadata including exact rational framerate
    (`videoFpsNum`, `videoFpsDen`, `videoFps`) and `gop`.

Zero accuracy impact guarantee:
  - Never modifies `calib.bvbin`, `tracks.bvbin`, `entities.bvbin`, or
    `match.json`; verifies streaming SHA-256 equality before and after every
    operation (`--stage-only`, `--activate-staged`, `--cleanup-old`, direct).
  - Refuses to touch the sacred baseline cache `wasdal_seg`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT = TOOLS_DIR.parent

PROTECTED_CLIP_IDS = {"wasdal_seg"}
PROTECTED_ANALYSIS_FILES = ("calib.bvbin", "tracks.bvbin", "entities.bvbin", "match.json")
VALID_PROFILES = ("full60", "live60_cut2", "live30_cut2")
MIN_FREE_GIB = 50.0
MAX_PACK_BYTES = int(5.5 * 1024**3)


def _assert_not_sacred_cache(cache_dir: Path) -> None:
    """Abort immediately if target cache directory is a protected sacred baseline."""
    if cache_dir.name.lower() in PROTECTED_CLIP_IDS:
        raise RuntimeError(f"REFUSED: '{cache_dir.name}' is a protected sacred baseline cache and must never be modified.")


def check_free_space(path: Path, label: str = "", min_free_gib: float = MIN_FREE_GIB) -> float:
    """Verify disk free space at `path` exceeds `min_free_gib` GiB; returns free GiB."""
    path.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(path).free / (1024.0**3)
    if free_gib < min_free_gib:
        raise RuntimeError(f"ABORT ({label}): free space {free_gib:.1f} GiB < {min_free_gib:.0f} GiB safety floor")
    return free_gib


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write compact UTF-8 JSON to `path` via a sibling `.tmp` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def compute_file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of `path`, or `'absent'` if not a file."""
    if not path.is_file():
        return "absent"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def snapshot_analysis_hashes(cache_dir: Path) -> dict[str, str]:
    """Capture SHA-256 digests of all immutable AI analysis artifacts in `cache_dir`."""
    return {name: compute_file_sha256(cache_dir / name) for name in PROTECTED_ANALYSIS_FILES}


def assert_analysis_hashes_unchanged(cache_dir: Path, before: dict[str, str]) -> dict[str, str]:
    """Recompute SHA-256 digests of all AI analysis artifacts and assert 100% equality."""
    after = snapshot_analysis_hashes(cache_dir)
    changed = [k for k in PROTECTED_ANALYSIS_FILES if before.get(k) != after.get(k)]
    if changed:
        raise RuntimeError(
            f"INTEGRITY VIOLATION: protected analysis files changed in {cache_dir}: {changed}"
        )
    return after


def _probe_ffmpeg_version(exe: Path) -> tuple[bool, str]:
    """Verify `exe` launches cleanly with `-version` (catches missing-DLL 0xC0000142 crashes)."""
    if not exe.is_file():
        return False, "file not found"
    try:
        res = subprocess.run(
            [str(exe), "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if res.returncode != 0:
        err_snip = (res.stderr or res.stdout or "").strip().splitlines()
        detail = err_snip[0] if err_snip else f"exit code {res.returncode} (0x{res.returncode & 0xFFFFFFFF:08X})"
        return False, detail
    first_line = (res.stdout or "").strip().splitlines()
    return True, (first_line[0] if first_line else "ok")


def resolve_ffmpeg_exe(override: str = "") -> Path:
    """Locate and `-version`-verify a working FFmpeg executable.

    Priority:
      1. Explicit `override` path (raises immediately if invalid).
      2. `imageio_ffmpeg.get_ffmpeg_exe()` (verified working on Windows host).
      3. `ffmpeg` on system PATH.
      4. `tools/bin/ffmpeg.exe` (only if `-version` succeeds).

    Returns:
      Absolute `Path` to a verified working FFmpeg binary.
    """
    if override and override.strip():
        cand = Path(override.strip())
        if not cand.is_absolute():
            cand = (PROJECT / cand) if (PROJECT / cand).is_file() else cand.resolve()
        ok, info = _probe_ffmpeg_version(cand)
        if not ok:
            raise RuntimeError(f"Explicit --ffmpeg binary failed '-version' check ({cand}): {info}")
        return cand

    candidates: list[Path] = []
    try:
        import imageio_ffmpeg

        img_ff = imageio_ffmpeg.get_ffmpeg_exe()
        if img_ff:
            candidates.append(Path(img_ff))
    except Exception:
        pass

    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        candidates.append(Path(sys_ff))

    local_ff = PROJECT / "tools" / "bin" / "ffmpeg.exe"
    if local_ff.is_file():
        candidates.append(local_ff)

    errors: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand.resolve()).lower() if cand.exists() else str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        ok, info = _probe_ffmpeg_version(cand)
        if ok:
            return cand
        errors.append(f"{cand}: {info}")

    raise RuntimeError("No working FFmpeg binary found. Tried: " + ("; ".join(errors) if errors else "none"))


def compute_rational_fps(fps: float) -> tuple[int, int, float]:
    """Convert floating-point FPS to exact rational `(num, den, round(num/den, 8))`.

    Follows the shared FrameCache v3 contract:
      - `abs(fps - 60000/1001) < 0.05` -> `(60000, 1001)`
      - `abs(fps - 30000/1001) < 0.05` -> `(30000, 1001)`
      - `abs(fps - round(fps)) < 0.01` -> `(round(fps), 1)`
      - otherwise -> `(round(fps * 1000), 1000)`
    """
    f = float(fps)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"Invalid fps: {fps}")
    if abs(f - round(f)) < 0.01:
        num, den = max(1, int(round(f))), 1
    elif abs(f - (60000.0 / 1001.0)) < 0.05:
        num, den = 60000, 1001
    elif abs(f - (30000.0 / 1001.0)) < 0.05:
        num, den = 30000, 1001
    else:
        num, den = max(1, int(round(f * 1000.0))), 1000
    return num, den, round(num / den, 8)


def compute_default_gop(fps: float) -> int:
    """Compute ~1s closed-GOP keyframe interval from source FPS (clamped >= 24 frames).

    Inputs:
      fps: video frame rate in Hz (e.g. 23.976, 24, 25, 29.97, 30, 50, 59.94, 60).
    Returns:
      Positive integer GOP interval ``max(24, int(round(fps)))`` (30 if fps invalid).
    """
    f = float(fps)
    if not np.isfinite(f) or f <= 0.0:
        return 30
    return max(24, int(round(f)))


def resolve_live_stride(profile: str, fps: float, live_stride_override: int = 0) -> int:
    """Resolve live-shot temporal stride so ``live30_cut2`` only halves high-FPS (>=45 Hz) sources.

    Inputs:
      profile: FrameCache v3 profile ('full60', 'live60_cut2', 'live30_cut2').
      fps: source video frame rate in Hz.
      live_stride_override: explicit positive stride override (0 = auto).
    Returns:
      Positive integer stride applied inside live shots (>= 1).
    """
    if int(live_stride_override) > 0:
        return int(live_stride_override)
    if profile == "live30_cut2":
        f = float(fps)
        return 2 if (np.isfinite(f) and f >= 45.0) else 1
    return 1


def build_frame_selection_plan(
    total_frames: int,
    fps: float,
    shots: list[list[int]] | list[tuple[int, int]],
    profile: str = "live60_cut2",
    pad_frames: int = 20,
    live_stride_override: int = 0,
    cut_stride_override: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Compute kept-frame mask and optional `frames.vidx` mapping for a v3 profile.

    Inputs:
      total_frames: logical clip frame count (`> 0`).
      fps: source video timeline framerate in Hz.
      shots: list of `[startFrame, endFrame]` inclusive live-play intervals.
      profile: `'full60'`, `'live60_cut2'` (default), or `'live30_cut2'`.
      pad_frames: safety margin frames expanded on each side of every shot (default 20).
      live_stride_override: optional positive stride override inside live shots.
      cut_stride_override: optional positive stride override outside live shots.

    Returns:
      `(keep_mask, vidx_or_none, video_frames)` where:
        - `keep_mask`: `bool[total_frames]`, `keep_mask[0]` is always True.
        - `vidx_or_none`: `None` for `'full60'`; little-endian `int32[total_frames]`
          mapping logical frame `i` -> video stream frame `0..video_frames-1` for
          hybrid profiles (`'live60_cut2'`, `'live30_cut2'`).
        - `video_frames`: exact number of encoded frames in `frames.mp4`.
    """
    n = int(total_frames)
    if n <= 0:
        raise ValueError(f"total_frames must be > 0, got {total_frames}")
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown profile '{profile}'; expected one of {VALID_PROFILES}")

    if profile == "full60":
        keep_mask = np.ones(n, dtype=np.bool_)
        return keep_mask, None, n

    live_stride = resolve_live_stride(profile, fps, live_stride_override)
    cut_stride = int(cut_stride_override) if cut_stride_override > 0 else max(15, int(round(float(fps) * 0.5)))

    live_mask = np.zeros(n, dtype=np.bool_)
    pad = max(0, int(pad_frames))
    for seg in shots:
        if len(seg) < 2:
            continue
        lo = max(0, int(seg[0]) - pad)
        hi = min(n - 1, int(seg[1]) + pad)
        if lo <= hi:
            live_mask[lo:hi + 1] = True

    idx = np.arange(n, dtype=np.int64)
    keep_mask = (live_mask & ((idx % live_stride) == 0)) | ((~live_mask) & ((idx % cut_stride) == 0))
    keep_mask[0] = True

    vidx = (np.cumsum(keep_mask, dtype=np.int32) - 1).astype("<i4")
    video_frames = int(keep_mask.sum())
    if video_frames <= 0 or int(vidx[0]) != 0 or int(vidx[-1]) != video_frames - 1:
        raise RuntimeError(f"Internal vidx invariant failed: video_frames={video_frames}")
    return keep_mask, vidx, video_frames


def compute_yuv420p_psnr(bgr_ref: np.ndarray, bgr_dec: np.ndarray) -> float:
    """Compute standard YUV420p PSNR (dB, matching FFmpeg `psnr`) between two BGR24 images."""
    h = min(bgr_ref.shape[0], bgr_dec.shape[0]) & ~1
    w = min(bgr_ref.shape[1], bgr_dec.shape[1]) & ~1
    if h <= 0 or w <= 0:
        return 0.0
    ya = cv2.cvtColor(bgr_ref[:h, :w], cv2.COLOR_BGR2YUV_I420).astype(np.float64)
    yb = cv2.cvtColor(bgr_dec[:h, :w], cv2.COLOR_BGR2YUV_I420).astype(np.float64)
    mse = float(np.mean((ya - yb) ** 2))
    if mse < 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def compute_bgr_psnr(bgr_ref: np.ndarray, bgr_dec: np.ndarray) -> float:
    """Compute BGR24 PSNR (dB) between two identically-shaped uint8 BGR images."""
    val = float(cv2.PSNR(bgr_ref, bgr_dec))
    return 99.0 if (not np.isfinite(val) or val > 99.0) else val


def select_sample_video_indices(video_frames: int, n_samples: int = 5) -> list[int]:
    """Select up to `n_samples` evenly-spaced interior video frame indices in `[0, video_frames-1]`."""
    n = int(video_frames)
    if n <= 0:
        return []
    k = min(n, max(1, int(n_samples)))
    pts = [min(n - 1, max(0, int(round((i + 0.5) * n / k)) - 1)) for i in range(k)]
    # Deduplicate preserving ascending order
    out = sorted(set(pts))
    return out


def verify_closed_gop_and_no_bframes(
    mp4_path: Path,
    ffmpeg_exe: Path,
    expected_gop: int,
    max_check_frames: int = 0,
    expected_total_frames: int | None = None,
) -> dict[str, Any]:
    """Inspect decoded frame metadata via FFmpeg `showinfo` to verify closed GOP and zero B-frames.

    Inputs:
      mp4_path: path to encoded MP4 file.
      ffmpeg_exe: verified FFmpeg executable.
      expected_gop: fixed IDR keyframe interval (`>= 1`).
      max_check_frames: if `> 0`, inspect only the first `max_check_frames` frames (fast spot check).
      expected_total_frames: if provided (and `max_check_frames == 0`), assert exact frame count.

    Returns:
      Dict with `checked_frames`, `i_frames`, `p_frames`, `b_frames`, `keyframe_indices`.
    """
    cmd = [str(ffmpeg_exe), "-hide_banner", "-i", str(mp4_path)]
    if max_check_frames > 0:
        cmd.extend(["-frames:v", str(int(max_check_frames))])
    cmd.extend(["-vf", "showinfo", "-f", "null", "-"])
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        tail = (res.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(f"FFmpeg showinfo inspection failed for {mp4_path}: {' | '.join(tail)}")

    pat = re.compile(r"\bn:\s*(\d+)\b.*?\biskey:(\d)\b.*?\btype:([IPB?])\b")
    frames_seen = 0
    i_frames = 0
    p_frames = 0
    b_frames = 0
    keyframes: list[int] = []
    bad_gop: list[str] = []

    for ln in (res.stderr or "").splitlines():
        if "Parsed_showinfo" not in ln:
            continue
        m = pat.search(ln)
        if not m:
            continue
        n = int(m.group(1))
        iskey = int(m.group(2))
        ftype = m.group(3)
        frames_seen += 1
        if ftype == "I":
            i_frames += 1
        elif ftype == "P":
            p_frames += 1
        elif ftype == "B":
            b_frames += 1
        if iskey == 1:
            keyframes.append(n)
        expect_key = (n % expected_gop) == 0
        if expect_key and (iskey != 1 or ftype != "I"):
            bad_gop.append(f"frame {n}: expected I-keyframe, got iskey={iskey} type={ftype}")
        elif (not expect_key) and (iskey != 0 or ftype != "P"):
            bad_gop.append(f"frame {n}: expected non-key P-frame, got iskey={iskey} type={ftype}")

    if frames_seen == 0:
        raise RuntimeError(f"FFmpeg showinfo decoded 0 frames from {mp4_path}")
    if expected_total_frames is not None and max_check_frames <= 0 and frames_seen != expected_total_frames:
        raise RuntimeError(f"showinfo frame count mismatch: got {frames_seen}, expected {expected_total_frames}")
    if b_frames > 0:
        raise RuntimeError(f"B-frames detected ({b_frames}) in {mp4_path}; FrameCache v3 requires -bf 0")
    if bad_gop:
        raise RuntimeError(f"Closed-GOP violation (gop={expected_gop}) in {mp4_path}: {bad_gop[:5]}")

    return {
        "checked_frames": frames_seen,
        "i_frames": i_frames,
        "p_frames": p_frames,
        "b_frames": b_frames,
        "keyframe_indices": keyframes,
    }


def verify_encoded_mp4(
    mp4_path: Path,
    expected_w: int,
    expected_h: int,
    expected_video_frames: int,
    sample_refs: dict[int, tuple[int, np.ndarray]],
    min_psnr_db: float = 32.0,
) -> dict[str, Any]:
    """Decode `mp4_path` sequentially with `cv2.VideoCapture` and verify exact count, size, and PSNR.

    Inputs:
      mp4_path: encoded MP4 file (may have `.tmp` or `.staged` suffix — FFmpeg demuxer sniffs MP4 header).
      expected_w, expected_h: frame pixel dimensions.
      expected_video_frames: exact required decoded video frame count.
      sample_refs: dict mapping `video_frame_idx -> (logical_frame_idx, reference_bgr24)`.
      min_psnr_db: minimum required YUV420p PSNR in dB (default 32.0).

    Returns:
      Verification metrics dictionary with per-sample YUV/BGR PSNR and summary stats.
    """
    if not mp4_path.is_file() or mp4_path.stat().st_size <= 0:
        raise RuntimeError(f"Encoded MP4 missing or empty: {mp4_path}")

    cap = cv2.VideoCapture(str(mp4_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"cv2.VideoCapture failed to open encoded MP4: {mp4_path}")

    try:
        got_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        got_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got_w != expected_w or got_h != expected_h:
            raise RuntimeError(
                f"Encoded MP4 dimensions mismatch: got {got_w}x{got_h}, expected {expected_w}x{expected_h}"
            )

        need_retrieve = set(sample_refs.keys())
        if expected_video_frames > 0:
            need_retrieve.add(0)
            need_retrieve.add(expected_video_frames - 1)

        sample_reports: list[dict[str, Any]] = []
        bgr_floor = max(24.0, float(min_psnr_db) - 4.0)
        decoded_count = 0

        while True:
            if not cap.grab():
                break
            if decoded_count in need_retrieve:
                ok, dec = cap.retrieve()
                if not ok or dec is None:
                    raise RuntimeError(f"Failed to retrieve decoded frame {decoded_count} from {mp4_path}")
                if dec.shape[1] != expected_w or dec.shape[0] != expected_h or dec.ndim != 3 or dec.shape[2] != 3:
                    raise RuntimeError(
                        f"Decoded frame {decoded_count} shape mismatch: {dec.shape} != {(expected_h, expected_w, 3)}"
                    )
                if decoded_count in sample_refs:
                    logical_idx, ref_bgr = sample_refs[decoded_count]
                    ref_mean = float(ref_bgr.mean())
                    dec_mean = float(dec.mean())
                    if ref_mean > 5.0 and dec_mean < 2.5:
                        raise RuntimeError(
                            f"Decoded sample frame v={decoded_count} (f={logical_idx}) is unexpectedly black "
                            f"(dec_mean={dec_mean:.2f}, ref_mean={ref_mean:.2f})"
                        )
                    yuv_psnr = compute_yuv420p_psnr(ref_bgr, dec)
                    bgr_psnr = compute_bgr_psnr(ref_bgr, dec)
                    sample_reports.append({
                        "videoFrame": int(decoded_count),
                        "logicalFrame": int(logical_idx),
                        "yuvPsnrDb": round(yuv_psnr, 2),
                        "bgrPsnrDb": round(bgr_psnr, 2),
                        "refMean": round(ref_mean, 2),
                        "decMean": round(dec_mean, 2),
                    })
                    if yuv_psnr < min_psnr_db:
                        raise RuntimeError(
                            f"PSNR check failed at video frame {decoded_count} (logical {logical_idx}): "
                            f"YUV PSNR {yuv_psnr:.2f} dB < {min_psnr_db:.2f} dB (BGR PSNR {bgr_psnr:.2f} dB)"
                        )
                    if bgr_psnr < bgr_floor:
                        raise RuntimeError(
                            f"BGR PSNR floor failed at video frame {decoded_count} (logical {logical_idx}): "
                            f"BGR PSNR {bgr_psnr:.2f} dB < {bgr_floor:.2f} dB"
                        )
            decoded_count += 1
    finally:
        cap.release()

    if decoded_count != expected_video_frames:
        raise RuntimeError(
            f"Decoded frame count mismatch in {mp4_path.name}: got {decoded_count}, expected {expected_video_frames}"
        )
    if len(sample_reports) != len(sample_refs):
        raise RuntimeError(
            f"Sample verification incomplete: checked {len(sample_reports)}/{len(sample_refs)} samples"
        )

    yuv_vals = [s["yuvPsnrDb"] for s in sample_reports]
    bgr_vals = [s["bgrPsnrDb"] for s in sample_reports]
    return {
        "decodedFrames": decoded_count,
        "w": expected_w,
        "h": expected_h,
        "samples": sample_reports,
        "minYuvPsnrDb": round(min(yuv_vals), 2) if yuv_vals else 0.0,
        "meanYuvPsnrDb": round(float(np.mean(yuv_vals)), 2) if yuv_vals else 0.0,
        "minBgrPsnrDb": round(min(bgr_vals), 2) if bgr_vals else 0.0,
        "meanBgrPsnrDb": round(float(np.mean(bgr_vals)), 2) if bgr_vals else 0.0,
    }


def build_h264_pack(
    video_path: Path,
    out_cache: Path,
    total_frames: int,
    w: int,
    h: int,
    fps: float,
    shots: list[list[int]] | list[tuple[int, int]],
    *,
    profile: str = "live60_cut2",
    crf: int = 26,
    preset: str = "veryfast",
    gop: int = 0,
    pad_frames: int = 20,
    live_stride_override: int = 0,
    cut_stride_override: int = 0,
    src_name: str = "",
    ffmpeg_override: str = "",
    stage_only: bool = False,
    min_psnr_db: float = 32.0,
    min_free_gib: float = MIN_FREE_GIB,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Encode a FrameCache v3 closed-GOP H.264 bundle from `video_path` into `out_cache`.

    When `stage_only=True`:
      Writes `frames.mp4.staged`, optional `frames.vidx.staged`, and
      `meta.v3.staged.json` WITHOUT touching active `meta.json`, `frames.mjpg`,
      or `frames.idx`.
    When `stage_only=False`:
      Atomically writes `frames.mp4`, optional `frames.vidx` (removing any stale
      `frames.vidx` for `full60`), and `meta.json` v3.

    Never modifies `calib.bvbin`, `tracks.bvbin`, `entities.bvbin`, or `match.json`.
    Returns a detailed summary dict with paths, sizes, frame counts, PSNR report,
    closed-GOP check, and analysis-file SHA-256 verification.
    """
    _assert_not_sacred_cache(out_cache)
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if w <= 0 or h <= 0 or (w % 2) != 0 or (h % 2) != 0:
        raise ValueError(f"H.264 yuv420p requires positive even dimensions, got {w}x{h}")
    if gop < 0:
        raise ValueError(f"gop must be >= 0 (0 = auto), got {gop}")
    resolved_gop = compute_default_gop(fps) if int(gop) == 0 else int(gop)

    out_cache.mkdir(parents=True, exist_ok=True)
    free_gib = check_free_space(out_cache, "before h264 pack", min_free_gib=min_free_gib)
    ffmpeg_exe = resolve_ffmpeg_exe(ffmpeg_override)
    hashes_before = snapshot_analysis_hashes(out_cache)

    fps_num, fps_den, video_fps = compute_rational_fps(fps)
    keep_mask, vidx, video_frames = build_frame_selection_plan(
        total_frames=total_frames,
        fps=fps,
        shots=shots,
        profile=profile,
        pad_frames=pad_frames,
        live_stride_override=live_stride_override,
        cut_stride_override=cut_stride_override,
    )
    sample_vid_set = set(select_sample_video_indices(video_frames, n_samples=5))

    print(
        f"[FrameCache v3] Encoding {out_cache.name}: profile={profile} frames={total_frames} "
        f"-> videoFrames={video_frames} ({100.0 * video_frames / max(total_frames, 1):.1f}%) "
        f"{w}x{h} @{fps_num}/{fps_den} ({video_fps:.6f} fps) gop={resolved_gop} crf={crf} preset={preset} "
        f"stage_only={stage_only} free={free_gib:.1f} GiB",
        flush=True,
    )
    print(f"[FrameCache v3] Using FFmpeg: {ffmpeg_exe}", flush=True)

    mp4_tmp = out_cache / "frames.mp4.tmp"
    vidx_tmp = out_cache / "frames.vidx.tmp"
    for p in (mp4_tmp, vidx_tmp):
        if p.exists():
            p.unlink()

    cmd = [
        str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
        "-framerate", f"{fps_num}/{fps_den}", "-i", "pipe:0",
        "-an", "-fps_mode", "cfr",
        "-vf", "scale=out_color_matrix=bt601:out_range=tv,setparams=colorspace=smpte170m:color_primaries=smpte170m:color_trc=smpte170m:range=tv",
        "-c:v", "libx264", "-preset", str(preset), "-crf", str(int(crf)),
        "-profile:v", "high", "-level:v", "4.1",
        "-g", str(resolved_gop), "-keyint_min", str(resolved_gop), "-sc_threshold", "0", "-bf", "0",
        "-x264-params", "open-gop=0:scenecut=0:bframes=0",
        "-pix_fmt", "yuv420p",
        "-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m", "-color_range", "tv",
        "-movflags", "+faststart",
        "-f", "mp4",
        str(mp4_tmp),
    ]

    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video with CAP_FFMPEG: {video_path}")

    t0 = time.perf_counter()
    sample_refs: dict[int, tuple[int, np.ndarray]] = {}
    stderr_chunks: list[bytes] = []
    proc: subprocess.Popen[bytes] | None = None
    stderr_thread: threading.Thread | None = None

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=8 * 1024 * 1024,
        )
        assert proc.stdin is not None and proc.stderr is not None

        def _drain_stderr() -> None:
            assert proc is not None and proc.stderr is not None
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                stderr_chunks.append(chunk)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        fidx = 0
        written_vid = 0
        while fidx < total_frames:
            if not cap.grab():
                break
            if keep_mask[fidx]:
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    raise RuntimeError(f"cap.retrieve() failed at source frame {fidx} of {video_path}")
                if bgr.shape[1] != w or bgr.shape[0] != h:
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                if not bgr.flags["C_CONTIGUOUS"]:
                    bgr = np.ascontiguousarray(bgr)
                if written_vid in sample_vid_set:
                    sample_refs[written_vid] = (fidx, bgr.copy())
                try:
                    proc.stdin.write(memoryview(bgr))
                except BrokenPipeError as exc:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    if stderr_thread is not None and stderr_thread.is_alive():
                        stderr_thread.join(timeout=5.0)
                    stderr_tail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[-800:]
                    detail = f": {stderr_tail}" if stderr_tail else ""
                    raise RuntimeError(
                        f"FFmpeg stdin pipe closed early at logical frame {fidx} (video frame {written_vid}){detail}"
                    ) from exc
                written_vid += 1
            fidx += 1

            if (fidx % 15000) == 0 or fidx == total_frames:
                dt = max(time.perf_counter() - t0, 1e-3)
                frac = min(1.0, fidx / max(total_frames, 1))
                if progress_cb is not None:
                    progress_cb(frac, f"Packing H.264 cache ({int(frac * 100)}%)")
                cur_mb = mp4_tmp.stat().st_size / (1024.0**2) if mp4_tmp.is_file() else 0.0
                print(
                    f"  [FrameCache v3] {fidx}/{total_frames} ({100.0 * frac:.1f}%)  "
                    f"encoded={written_vid}/{video_frames}  size={cur_mb:.1f} MiB  "
                    f"scan={fidx / dt:.0f} fps  enc={written_vid / dt:.0f} fps",
                    flush=True,
                )

        proc.stdin.close()
        ret = proc.wait()
        stderr_thread.join(timeout=10.0)
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

        if fidx != total_frames:
            raise RuntimeError(
                f"Source video ended early at frame {fidx}, expected exact frames={total_frames} ({video_path})"
            )
        if written_vid != video_frames:
            raise RuntimeError(f"Encoded video frame count mismatch: wrote {written_vid}, planned {video_frames}")
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_text[-800:]}")
        if not mp4_tmp.is_file() or mp4_tmp.stat().st_size <= 0:
            raise RuntimeError(f"FFmpeg produced missing or empty MP4: {mp4_tmp}")
        mp4_bytes = mp4_tmp.stat().st_size
        if mp4_bytes > MAX_PACK_BYTES:
            raise RuntimeError(
                f"ABORT: encoded frames.mp4 ({mp4_bytes / 1024**3:.2f} GiB) exceeded "
                f"{MAX_PACK_BYTES / 1024**3:.1f} GiB safety cap"
            )

        t_enc = time.perf_counter() - t0
        print(
            f"[FrameCache v3] Encode complete in {t_enc:.1f}s ({mp4_bytes / 1024**2:.2f} MiB). "
            f"Running mandatory post-encode verification...",
            flush=True,
        )

        # Mandatory self-verification: decode frames.mp4.tmp with cv2.VideoCapture + PSNR + closed-GOP spot check
        t_ver0 = time.perf_counter()
        verify_info = verify_encoded_mp4(
            mp4_tmp,
            expected_w=w,
            expected_h=h,
            expected_video_frames=video_frames,
            sample_refs=sample_refs,
            min_psnr_db=min_psnr_db,
        )
        gop_spot_frames = min(video_frames, max(3 * resolved_gop, 120))
        gop_info = verify_closed_gop_and_no_bframes(
            mp4_tmp,
            ffmpeg_exe=ffmpeg_exe,
            expected_gop=resolved_gop,
            max_check_frames=gop_spot_frames,
        )
        t_ver = time.perf_counter() - t_ver0
        print(
            f"[FrameCache v3] Verified in {t_ver:.1f}s: decoded={verify_info['decodedFrames']}=={video_frames}, "
            f"YUV PSNR min={verify_info['minYuvPsnrDb']:.2f} dB / mean={verify_info['meanYuvPsnrDb']:.2f} dB, "
            f"BGR PSNR min={verify_info['minBgrPsnrDb']:.2f} dB / mean={verify_info['meanBgrPsnrDb']:.2f} dB, "
            f"closed-GOP spot ({gop_info['checked_frames']}f): I={gop_info['i_frames']} P={gop_info['p_frames']} B={gop_info['b_frames']}",
            flush=True,
        )

        # Build v3 meta.json payload matching exact shared C++/Python contract
        meta_v3 = {
            "version": 3,
            "mode": "h264_mp4",
            "profile": str(profile),
            "w": int(w),
            "h": int(h),
            "fps": round(float(fps), 6),
            "frames": int(total_frames),
            "videoFrames": int(video_frames),
            "videoFps": video_fps,
            "videoFpsNum": int(fps_num),
            "videoFpsDen": int(fps_den),
            "gop": int(resolved_gop),
            "src": src_name or video_path.name,
        }

        vidx_bytes = 0
        if vidx is not None:
            raw_vidx = np.ascontiguousarray(vidx, dtype="<i4").tobytes()
            if len(raw_vidx) != total_frames * 4:
                raise RuntimeError(f"vidx byte length mismatch: {len(raw_vidx)} != {total_frames * 4}")
            vidx_tmp.write_bytes(raw_vidx)
            vidx_bytes = len(raw_vidx)

        if stage_only:
            mp4_dst = out_cache / "frames.mp4.staged"
            vidx_dst = out_cache / "frames.vidx.staged"
            meta_dst = out_cache / "meta.v3.staged.json"
            os.replace(mp4_tmp, mp4_dst)
            if vidx is not None:
                os.replace(vidx_tmp, vidx_dst)
            elif vidx_dst.exists():
                vidx_dst.unlink()
            write_json_atomic(meta_dst, meta_v3)
        else:
            mp4_dst = out_cache / "frames.mp4"
            vidx_dst = out_cache / "frames.vidx"
            meta_dst = out_cache / "meta.json"
            os.replace(mp4_tmp, mp4_dst)
            if vidx is not None:
                os.replace(vidx_tmp, vidx_dst)
            elif vidx_dst.exists():
                # Profile full60 has no frames.vidx; remove any stale vidx from prior hybrid profile
                vidx_dst.unlink()
            write_json_atomic(meta_dst, meta_v3)

        hashes_after = assert_analysis_hashes_unchanged(out_cache, hashes_before)
        t_total = time.perf_counter() - t0
        free_after = shutil.disk_usage(out_cache).free / (1024.0**3)
        print(
            f"[FrameCache v3] DONE ({'STAGED' if stage_only else 'ACTIVE'}) in {t_total:.1f}s: "
            f"{mp4_dst.name}={mp4_bytes / 1024**2:.2f} MiB, "
            f"vidx={vidx_bytes / 1024**2:.2f} MiB, free={free_after:.1f} GiB",
            flush=True,
        )

        return {
            "cacheDir": str(out_cache),
            "stageOnly": stage_only,
            "profile": profile,
            "mp4Path": str(mp4_dst),
            "vidxPath": str(vidx_dst) if vidx is not None else "",
            "metaPath": str(meta_dst),
            "mp4Bytes": mp4_bytes,
            "vidxBytes": vidx_bytes,
            "meta": meta_v3,
            "verify": verify_info,
            "gopSpot": gop_info,
            "analysisSha256": hashes_after,
            "elapsedSec": round(t_total, 2),
        }
    finally:
        cap.release()
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass
            proc.kill()
            proc.wait()
        if stderr_thread is not None and stderr_thread.is_alive():
            stderr_thread.join(timeout=2.0)
        for tmp_p in (mp4_tmp, vidx_tmp):
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass


def activate_staged_bundle(cache_dir: Path) -> dict[str, Any]:
    """Atomically promote staged FrameCache v3 files to active status without deleting old v2 files.

    Swaps:
      - `frames.mp4.staged` -> `frames.mp4`
      - `frames.vidx.staged` -> `frames.vidx` (or removes stale `frames.vidx` if `videoFrames == frames`)
      - backs up existing `meta.json` -> `meta.v2.bak.json` (when active `meta.json` is not already v3)
      - `meta.v3.staged.json` -> `meta.json`

    Preserves `frames.mjpg` and `frames.idx` until `--cleanup-old` is explicitly invoked.
    Asserts SHA-256 invariance of `calib.bvbin`, `tracks.bvbin`, `entities.bvbin`, `match.json`.
    """
    _assert_not_sacred_cache(cache_dir)
    mp4_staged = cache_dir / "frames.mp4.staged"
    vidx_staged = cache_dir / "frames.vidx.staged"
    meta_staged = cache_dir / "meta.v3.staged.json"
    meta_active = cache_dir / "meta.json"
    meta_bak = cache_dir / "meta.v2.bak.json"

    if not mp4_staged.is_file() or mp4_staged.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing or empty staged MP4: {mp4_staged}")
    if not meta_staged.is_file():
        raise FileNotFoundError(f"Missing staged metadata: {meta_staged}")

    meta_v3 = json.loads(meta_staged.read_text(encoding="utf-8"))
    if int(meta_v3.get("version", 0)) != 3 or meta_v3.get("mode") != "h264_mp4":
        raise RuntimeError(f"Invalid staged meta.v3.staged.json: {meta_v3}")

    frames = int(meta_v3.get("frames", 0))
    video_frames = int(meta_v3.get("videoFrames", frames))
    if frames <= 0 or video_frames <= 0:
        raise RuntimeError(f"Invalid frame counts in staged meta: frames={frames}, videoFrames={video_frames}")

    has_vidx_staged = vidx_staged.is_file()
    if video_frames != frames and not has_vidx_staged:
        raise FileNotFoundError(
            f"Staged hybrid bundle (videoFrames={video_frames} != frames={frames}) missing {vidx_staged}"
        )
    if has_vidx_staged and vidx_staged.stat().st_size != frames * 4:
        raise RuntimeError(
            f"Staged frames.vidx size mismatch: {vidx_staged.stat().st_size} != {frames * 4}"
        )

    hashes_before = snapshot_analysis_hashes(cache_dir)

    # Back up existing non-v3 meta.json cleanly before swapping
    if meta_active.is_file():
        try:
            cur_meta = json.loads(meta_active.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cur_meta = {}
        if int(cur_meta.get("version", 0)) != 3:
            tmp_bak = meta_bak.with_suffix(meta_bak.suffix + ".tmp")
            shutil.copy2(meta_active, tmp_bak)
            os.replace(tmp_bak, meta_bak)

    mp4_final = cache_dir / "frames.mp4"
    vidx_final = cache_dir / "frames.vidx"

    os.replace(mp4_staged, mp4_final)
    if has_vidx_staged:
        os.replace(vidx_staged, vidx_final)
    elif vidx_final.is_file():
        vidx_final.unlink()
    os.replace(meta_staged, meta_active)

    hashes_after = assert_analysis_hashes_unchanged(cache_dir, hashes_before)
    print(
        f"[FrameCache v3] ACTIVATED {cache_dir.name}: "
        f"frames.mp4={mp4_final.stat().st_size / 1024**2:.2f} MiB, "
        f"frames.vidx={(vidx_final.stat().st_size / 1024**2) if vidx_final.is_file() else 0.0:.2f} MiB "
        f"(legacy frames.mjpg/frames.idx preserved until --cleanup-old)",
        flush=True,
    )
    return {
        "cacheDir": str(cache_dir),
        "meta": meta_v3,
        "mp4Bytes": mp4_final.stat().st_size,
        "vidxBytes": vidx_final.stat().st_size if vidx_final.is_file() else 0,
        "analysisSha256": hashes_after,
    }


def cleanup_old_v2_files(cache_dir: Path) -> dict[str, Any]:
    """Remove superseded v2 files (`frames.mjpg`, `frames.idx`, `meta.v2.bak.json`) from an active v3 cache.

    Refuses to delete anything unless active `meta.json` is valid v3 `h264_mp4` and
    `frames.mp4` (plus `frames.vidx` if hybrid) are verified intact on disk.
    Asserts SHA-256 invariance of `calib.bvbin`, `tracks.bvbin`, `entities.bvbin`, `match.json`.
    """
    _assert_not_sacred_cache(cache_dir)
    meta_active = cache_dir / "meta.json"
    mp4_active = cache_dir / "frames.mp4"
    vidx_active = cache_dir / "frames.vidx"

    if not meta_active.is_file():
        raise FileNotFoundError(f"Missing meta.json in {cache_dir}; refusing --cleanup-old")
    meta = json.loads(meta_active.read_text(encoding="utf-8"))
    if int(meta.get("version", 0)) != 3 or meta.get("mode") != "h264_mp4":
        raise RuntimeError(
            f"Active meta.json in {cache_dir} is not v3 h264_mp4 (version={meta.get('version')}, "
            f"mode={meta.get('mode')!r}); refusing --cleanup-old"
        )
    if not mp4_active.is_file() or mp4_active.stat().st_size <= 0:
        raise RuntimeError(f"Active frames.mp4 missing or empty in {cache_dir}; refusing --cleanup-old")

    frames = int(meta.get("frames", 0))
    video_frames = int(meta.get("videoFrames", frames))
    if video_frames != frames:
        if not vidx_active.is_file() or vidx_active.stat().st_size != frames * 4:
            raise RuntimeError(
                f"Active hybrid v3 bundle in {cache_dir} missing valid frames.vidx; refusing --cleanup-old"
            )

    hashes_before = snapshot_analysis_hashes(cache_dir)
    removed: dict[str, int] = {}
    reclaimed = 0
    for fname in ("frames.mjpg", "frames.idx", "meta.v2.bak.json"):
        p = cache_dir / fname
        if p.is_file():
            sz = p.stat().st_size
            p.unlink()
            removed[fname] = sz
            reclaimed += sz

    hashes_after = assert_analysis_hashes_unchanged(cache_dir, hashes_before)
    print(
        f"[FrameCache v3] CLEANUP {cache_dir.name}: removed {list(removed.keys())}, "
        f"reclaimed {reclaimed / 1024**2:.2f} MiB ({reclaimed / 1024**3:.3f} GiB)",
        flush=True,
    )
    return {
        "cacheDir": str(cache_dir),
        "removed": removed,
        "reclaimedBytes": reclaimed,
        "analysisSha256": hashes_after,
    }


def _resolve_source_video(video_arg: str, cache_dir: Path, meta: dict[str, Any]) -> Path:
    """Resolve source MP4 path from explicit `--video` or fallback search using `meta.json['src']`."""
    if video_arg and video_arg.strip():
        p = Path(video_arg.strip())
        if not p.is_absolute():
            p = (PROJECT / p) if (PROJECT / p).is_file() else p.resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Source video not found: {video_arg}")
        return p

    src_name = str(meta.get("src", "")).strip()
    if src_name:
        for base in (
            PROJECT / "Dataset" / "nba_videos",
            PROJECT / "bin" / "data" / "inbox",
            PROJECT / "bin" / "data",
        ):
            cand = base / src_name
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Source video not specified (--video) and could not auto-locate '{src_name}' for {cache_dir}"
    )


def repack_existing_cache(
    cache_dir: Path,
    video_arg: str = "",
    *,
    profile: str = "live60_cut2",
    crf: int = 26,
    preset: str = "veryfast",
    gop: int = 0,
    pad_frames: int = 20,
    cut_stride: int = 0,
    ffmpeg_override: str = "",
    stage_only: bool = False,
    keep_backup: bool = False,
    min_psnr_db: float = 32.0,
    min_free_gib: float = MIN_FREE_GIB,
) -> dict[str, Any]:
    """Repack an existing ClipBundle cache directory into FrameCache v3 from its source MP4.

    Respects `meta.json['frames']` as the authoritative frame count cap (e.g. 64,735
    for an 18-minute clip cut from a 315,472-frame full-game source video), and loads
    `shots` from `match.json` when present.
    """
    _assert_not_sacred_cache(cache_dir)
    meta_path = cache_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Existing meta.json not found in {cache_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    video_path = _resolve_source_video(video_arg, cache_dir, meta)
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {video_path}")
    try:
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()

    w = int(meta.get("w", vid_w))
    h = int(meta.get("h", vid_h))
    fps = float(meta.get("fps", vid_fps))
    if not np.isfinite(fps) or fps <= 1.0:
        fps = vid_fps if (np.isfinite(vid_fps) and vid_fps > 1.0) else 30.0
    total_frames = int(meta.get("frames", 0))
    if total_frames <= 0:
        raise RuntimeError(f"Invalid frames={total_frames} in {meta_path}")

    match_path = cache_dir / "match.json"
    shots: list[list[int]] = []
    if match_path.is_file():
        match_data = json.loads(match_path.read_text(encoding="utf-8"))
        shots = match_data.get("shots", []) or []

    src_name = str(meta.get("src", "")).strip() or video_path.name

    # Always stage first, then activate (if not --stage-only) so meta.v2.bak.json is preserved cleanly
    report = build_h264_pack(
        video_path=video_path,
        out_cache=cache_dir,
        total_frames=total_frames,
        w=w,
        h=h,
        fps=fps,
        shots=shots,
        profile=profile,
        crf=crf,
        preset=preset,
        gop=gop,
        pad_frames=pad_frames,
        cut_stride_override=cut_stride,
        src_name=src_name,
        ffmpeg_override=ffmpeg_override,
        stage_only=True,
        min_psnr_db=min_psnr_db,
        min_free_gib=min_free_gib,
    )

    if not stage_only:
        activate_staged_bundle(cache_dir)
        report["stageOnly"] = False
        report["mp4Path"] = str(cache_dir / "frames.mp4")
        report["vidxPath"] = str(cache_dir / "frames.vidx") if (cache_dir / "frames.vidx").is_file() else ""
        report["metaPath"] = str(cache_dir / "meta.json")
        if not keep_backup:
            cleanup_info = cleanup_old_v2_files(cache_dir)
            report["cleanup"] = cleanup_info

    return report


def _resolve_cache_dir(cache_arg: str) -> Path:
    p = Path(cache_arg.strip())
    if not p.is_absolute():
        if (PROJECT / p).exists():
            return PROJECT / p
        if (PROJECT / "bin" / "data" / "cache" / p).exists():
            return PROJECT / "bin" / "data" / "cache" / p
        return PROJECT / p
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="FrameCache v3 closed-GOP H.264 packer & zero-race stager")
    ap.add_argument("--cache", "--cache-dir", dest="cache", required=True, help="Target ClipBundle cache directory")
    ap.add_argument("--video", default="", help="Source MP4 video path (auto-located from meta.json['src'] if omitted)")
    ap.add_argument("--profile", choices=VALID_PROFILES, default="live60_cut2", help="Frame selection profile (default: live60_cut2)")
    ap.add_argument("--crf", type=int, default=26, help="libx264 CRF quality (default: 26)")
    ap.add_argument("--preset", default="veryfast", help="libx264 speed preset (default: veryfast)")
    ap.add_argument("--gop", type=int, default=0, help="Fixed closed IDR GOP interval in frames (0 = auto max(24, round(fps)))")
    ap.add_argument("--pad-frames", type=int, default=20, help="Safety margin frames around each live shot (default: 20)")
    ap.add_argument("--cut-stride", type=int, default=0, help="Cutaway frame stride override (0 = auto ~2 fps)")
    ap.add_argument("--ffmpeg", default="", help="Optional path to FFmpeg executable")
    ap.add_argument("--min-psnr", type=float, default=32.0, help="Minimum YUV420p PSNR (dB) on 5 sample frames (default: 32.0)")
    ap.add_argument("--stage-only", action="store_true", help="Write *.staged files only without touching active meta.json/v2 files")
    ap.add_argument("--activate-staged", action="store_true", help="Atomically activate staged v3 files (keeps v2 backup until --cleanup-old)")
    ap.add_argument("--cleanup-old", action="store_true", help="Remove superseded frames.mjpg/frames.idx/meta.v2.bak.json after v3 verification")
    ap.add_argument("--keep-backup", action="store_true", help="In direct repack mode, retain legacy frames.mjpg/frames.idx/meta.v2.bak.json")
    ap.add_argument("--report-json", default="", help="Optional path to write JSON summary report")
    args = ap.parse_args(argv)

    mode_flags = sum(bool(x) for x in (args.stage_only, args.activate_staged, args.cleanup_old))
    if mode_flags > 1:
        ap.error("Specify at most one of --stage-only, --activate-staged, --cleanup-old")

    cache_dir = _resolve_cache_dir(args.cache)

    if args.activate_staged:
        result = activate_staged_bundle(cache_dir)
    elif args.cleanup_old:
        result = cleanup_old_v2_files(cache_dir)
    else:
        result = repack_existing_cache(
            cache_dir=cache_dir,
            video_arg=args.video,
            profile=args.profile,
            crf=args.crf,
            preset=args.preset,
            gop=args.gop,
            pad_frames=args.pad_frames,
            cut_stride=args.cut_stride,
            ffmpeg_override=args.ffmpeg,
            stage_only=args.stage_only,
            keep_backup=args.keep_backup,
            min_psnr_db=args.min_psnr,
        )

    if args.report_json:
        write_json_atomic(Path(args.report_json), result)


if __name__ == "__main__":
    main()
