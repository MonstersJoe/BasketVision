"""Universal NBA Video / URL -> BasketVision ClipBundle Orchestrator (Stages P0..P4).

Shared single entry point for BOTH CLI (tools/analyze_nba.ps1) and C++ in-app GUI import
(ClipJobRunner). Runs each stage in a fresh subprocess so RTX 5060 8 GB VRAM stays clean:
  P0: Local file validation OR yt-dlp URL download (<=720p) + <=720p/even-dim/CFR guard (ffmpeg)
  P1: fullgame_scan_and_pack.py  -> shots, quarters, FrameCache v3 h264_mp4 (or v2 jpeg_pack), match.json v2
  P2: fullgame_upgrade_v2.py --pass a   -> pure image-space E-BARD CUDA + RTMPose + crop shards
  P3: fullgame_calib_v2.py              -> masked LK optical flow + sub-pixel KP -> calib.bvbin
  P4: fullgame_upgrade_v2.py --pass bcd -> Lab 2-means + ByteTrack + 6-layer Jersey + Ball -> tracks/entities.bvbin
"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import warnings

warnings.filterwarnings("ignore")

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nba_teams import infer_teams_from_text, normalize_team_code, slugify_clip_id
from repack_cache_h264 import VALID_PROFILES, resolve_live_stride

PROTECTED_CLIP_IDS = {"wasdal_seg"}

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_MDY_TEXT_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(199\d|20[0-3]\d)\b",
    re.IGNORECASE,
)
_DMY_TEXT_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALT})\.?,?\s+(199\d|20[0-3]\d)\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(199\d|20[0-3]\d)[-_/](\d{1,2})[-_/](\d{1,2})(?!\d)")
_COMPACT_DATE_RE = re.compile(r"(?<!\d)(199\d|20[0-3]\d)(\d{2})(\d{2})(?!\d)")


def write_progress(
    progress_path: Path | None,
    stage: str,
    percent: float,
    detail: str,
    clip_id: str,
    done: bool = False,
    ok: bool = True,
    error: str = "",
) -> None:
    if progress_path is None:
        return
    try:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
        tmp.write_text(json.dumps({
            "stage": stage,
            "percent": round(float(percent), 2),
            "detail": detail,
            "clipId": clip_id,
            "done": bool(done),
            "ok": bool(ok),
            "error": error[:400],
        }, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, progress_path)
    except OSError:
        pass


def find_ytdlp() -> str | None:
    p = shutil.which("yt-dlp")
    if p:
        return p
    cand = Path(sys.executable).parent / "Scripts" / "yt-dlp.exe"
    if cand.is_file():
        return str(cand)
    return None


def find_ffmpeg() -> Path | None:
    try:
        from repack_cache_h264 import resolve_ffmpeg_exe
        return resolve_ffmpeg_exe()
    except Exception as exc:
        print(f"[P0] WARNING: resolve_ffmpeg_exe failed ({exc}); trying fallback paths.", flush=True)
    local = PROJECT / "tools" / "bin" / "ffmpeg.exe"
    if local.is_file():
        return local
    sys_ff = shutil.which("ffmpeg")
    return Path(sys_ff) if sys_ff else None


def verify_clip_bundle_files(cache_dir: Path) -> list[str]:
    """Validate on-disk ClipBundle completeness for FrameCache v1, v2 (`jpeg_pack`), and v3 (`h264_mp4`).

    Returns the list of verified relative filenames inside `cache_dir` (for bundle size accounting).
    Raises `RuntimeError` if `meta.json` is invalid or any required file is missing / malformed.
    """
    meta_path = cache_dir / "meta.json"
    if not meta_path.is_file():
        raise RuntimeError("ClipBundle incomplete; missing: meta.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"ClipBundle meta.json unreadable: {exc}") from exc

    version = int(meta.get("version", 0))
    mode = str(meta.get("mode", ""))
    frames = int(meta.get("frames", 0))
    video_frames = int(meta.get("videoFrames", frames))

    required = ["meta.json", "match.json", "calib.bvbin", "tracks.bvbin", "entities.bvbin"]
    if version == 3 and mode == "h264_mp4":
        required.append("frames.mp4")
        vidx_path = cache_dir / "frames.vidx"
        needs_vidx = (video_frames != frames) or vidx_path.is_file()
        if needs_vidx:
            required.append("frames.vidx")
    elif version == 2 or mode == "jpeg_pack":
        required.extend(["frames.mjpg", "frames.idx"])
    elif version == 1:
        required.append("frames.bin")
    else:
        raise RuntimeError(f"ClipBundle unsupported FrameCache meta.json: version={version}, mode={mode!r}")

    missing = [f for f in required if not (cache_dir / f).is_file()]
    if missing:
        raise RuntimeError(f"ClipBundle incomplete; missing: {', '.join(missing)}")

    if version == 3 and mode == "h264_mp4":
        if (cache_dir / "frames.mp4").stat().st_size <= 0:
            raise RuntimeError("ClipBundle incomplete; frames.mp4 is empty")
        if "frames.vidx" in required:
            expected_vidx_bytes = frames * 4
            got_vidx_bytes = (cache_dir / "frames.vidx").stat().st_size
            if frames <= 0 or got_vidx_bytes != expected_vidx_bytes:
                raise RuntimeError(
                    f"ClipBundle malformed frames.vidx: size={got_vidx_bytes} bytes != expected {expected_vidx_bytes}"
                )

    return required


def is_url(s: str) -> bool:
    low = (s or "").strip().lower()
    return low.startswith("http://") or low.startswith("https://")


def _parse_date_from_single_text(text: str) -> str | None:
    """Extract the first valid calendar date ('YYYY-MM-DD') from a single text string."""
    if not text:
        return None
    for m in _ISO_DATE_RE.finditer(text):
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            pass
    for m in _COMPACT_DATE_RE.finditer(text):
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            pass
    for m in _MDY_TEXT_RE.finditer(text):
        mo = _MONTH_MAP.get(m.group(1).lower())
        if mo:
            try:
                return date(int(m.group(3)), mo, int(m.group(2))).isoformat()
            except ValueError:
                pass
    for m in _DMY_TEXT_RE.finditer(text):
        mo = _MONTH_MAP.get(m.group(2).lower())
        if mo:
            try:
                return date(int(m.group(3)), mo, int(m.group(1))).isoformat()
            except ValueError:
                pass
    return None


def extract_game_date(
    boxscore_date: str = "",
    filename: str = "",
    title: str = "",
    description: str = "",
    upload_date: str = "",
) -> str | None:
    """Resolve canonical game date ('YYYY-MM-DD') by priority: explicit > filename > title > description > upload_date."""
    for candidate in (boxscore_date, filename, title, description, upload_date):
        parsed = _parse_date_from_single_text(str(candidate or "").strip())
        if parsed is not None:
            return parsed
    return None


def download_url_video(
    url: str,
    inbox_dir: Path,
    ffmpeg_path: Path | None,
    progress_path: Path | None,
) -> tuple[Path, str, dict[str, str]]:
    """Download a <=720p MP4 via yt-dlp and extract metadata (`id`, `title`, `upload_date`, `description`)."""
    clean_url = str(url or "").strip()
    if (
        not clean_url
        or clean_url.startswith("-")
        or not (clean_url.lower().startswith("http://") or clean_url.lower().startswith("https://"))
        or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in clean_url)
    ):
        raise ValueError(f"Unsupported or unsafe video URL: {url!r}")

    ytdlp = find_ytdlp()
    if not ytdlp:
        raise RuntimeError("yt-dlp not found; install yt-dlp to import online video links.")

    inbox_dir.mkdir(parents=True, exist_ok=True)
    write_progress(progress_path, "DOWNLOAD", 2.0, "Fetching video metadata", "")

    # Fetch ID, title, upload_date, and JSON-escaped description in one fast probe
    meta_cmd = [
        ytdlp,
        "--no-playlist",
        "--print",
        "%(id)s\t%(title)s\t%(upload_date)s\t%(description)j",
        "--skip-download",
        "--",
        clean_url,
    ]
    res = subprocess.run(
        meta_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
    )
    if res.returncode != 0 or not res.stdout.strip():
        err_tail = (res.stderr or res.stdout or "yt-dlp metadata failed").strip().splitlines()[-1]
        raise RuntimeError(f"URL probe failed: {err_tail}")
    line = res.stdout.strip().splitlines()[0]
    parts = line.split("\t", 3)
    vid_id = parts[0].strip() if len(parts) > 0 and parts[0].strip() else "web"
    title = parts[1].strip() if len(parts) > 1 and parts[1].strip() else vid_id
    upload_date_raw = parts[2].strip() if len(parts) > 2 else ""
    if upload_date_raw.lower() in ("na", "none", "null"):
        upload_date_raw = ""
    description = ""
    if len(parts) > 3 and parts[3].strip():
        raw_desc = parts[3].strip()
        try:
            dec = json.loads(raw_desc)
            description = str(dec) if dec is not None else ""
        except ValueError:
            description = "" if raw_desc.lower() in ("na", "none", "null") else raw_desc

    meta_info = {
        "id": vid_id,
        "title": title,
        "upload_date": upload_date_raw,
        "description": description,
    }

    slug = slugify_clip_id(f"{title}_{vid_id}", max_len=40)
    out_mp4 = inbox_dir / f"{slug}.mp4"
    meta_sidecar = inbox_dir / f"{slug}.ytmeta.json"
    try:
        meta_sidecar.write_text(json.dumps(meta_info, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass

    if out_mp4.is_file() and out_mp4.stat().st_size > 100_000:
        print(f"[P0 Download] Reusing cached download: {out_mp4}", flush=True)
        return out_mp4, title, meta_info

    write_progress(progress_path, "DOWNLOAD", 3.5, f"Downloading <=720p video ({title[:36]})", slug)
    fmt = "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]"
    dl_cmd = [
        ytdlp,
        "--no-playlist",
        "--no-part",
        "-f", fmt,
        "--merge-output-format", "mp4",
        "-o", str(out_mp4),
        "--",
        clean_url,
    ]
    if ffmpeg_path is not None:
        dl_cmd.extend(["--ffmpeg-location", str(ffmpeg_path.parent)])

    print(f"[P0 Download] Running yt-dlp -> {out_mp4.name}", flush=True)
    dl = subprocess.run(dl_cmd)
    if dl.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(f"yt-dlp download failed (exit {dl.returncode})")
    return out_mp4, title, meta_info


def compute_normalized_dims(w: int, h: int, max_w: int = 1280, max_h: int = 720) -> tuple[int, int]:
    """Compute <=720p even pixel dimensions preserving aspect ratio (never upscaling).

    Inputs:
      w, h: source video width and height in pixels.
      max_w, max_h: maximum allowed width and height in pixels (default 1280x720).
    Returns:
      Even ``(out_w, out_h)`` satisfying ``2 <= out_w <= max_w`` and ``2 <= out_h <= max_h``.
    """
    if w <= 0 or h <= 0:
        return max_w, max_h
    scale = min(1.0, float(max_w) / float(w), float(max_h) / float(h))
    out_w = max(2, int(math.floor((w * scale) / 2.0)) * 2)
    out_h = max(2, int(math.floor((h * scale) / 2.0)) * 2)
    return out_w, out_h


def parse_ffmpeg_stream_info(stderr_text: str) -> dict[str, Any]:
    """Parse primary video stream dimensions and fps/tbr from `ffmpeg -i` stderr output."""
    w, h = 0, 0
    avg_fps: float | None = None
    tbr_fps: float | None = None
    for line in (stderr_text or "").splitlines():
        if "Stream #" not in line or "Video:" not in line:
            continue
        m_dim = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:\s|\[|,|$)", line)
        if m_dim:
            w, h = int(m_dim.group(1)), int(m_dim.group(2))
        m_fps = re.search(
            r",\s*([0-9]+(?:\.[0-9]+)?)\s*fps,\s*([0-9]+(?:\.[0-9]+)?)(k?)\s*tbr\b",
            line,
            re.IGNORECASE,
        )
        if m_fps:
            avg_fps = float(m_fps.group(1))
            tbr_val = float(m_fps.group(2))
            tbr_fps = tbr_val * 1000.0 if m_fps.group(3).lower() == "k" else tbr_val
        else:
            m_only_fps = re.search(r",\s*([0-9]+(?:\.[0-9]+)?)\s*fps\b", line)
            if m_only_fps:
                avg_fps = float(m_only_fps.group(1))
            m_only_tbr = re.search(r",\s*([0-9]+(?:\.[0-9]+)?)(k?)\s*tbr\b", line, re.IGNORECASE)
            if m_only_tbr:
                tbr_val = float(m_only_tbr.group(1))
                tbr_fps = tbr_val * 1000.0 if m_only_tbr.group(2).lower() == "k" else tbr_val
        break
    return {"w": w, "h": h, "avg_fps": avg_fps, "tbr_fps": tbr_fps}


def evaluate_normalization_need(
    w: int,
    h: int,
    avg_fps: float | None,
    tbr_fps: float | None,
    suffix: str,
    is_web: bool,
) -> tuple[bool, list[str], float]:
    """Decide whether a video requires P0 normalization (`<=720p`, even dimensions, <=60fps, or CFR).

    Enforces `<=720p` (`w <= 1280 and h <= 720`), even `(w, h)`, `<=60fps`, and MP4 CFR container
    for ALL inputs (including local CFR 1080p/4K, >60fps, .webm/.mkv, or odd-dimension files),
    preventing `-level:v 4.1` errors, 720p pixel-gate breakage, and C++ RAM bloat.

    Returns:
      ``(needs_normalize, reasons, target_fps)``.
    """
    reasons: list[str] = []
    target_fps = 30.0
    if avg_fps is not None and math.isfinite(avg_fps) and avg_fps > 0.0:
        target_fps = min(60.0, max(24.0, round(avg_fps, 3)))
        if avg_fps > 60.5:
            reasons.append(f"fps>60({avg_fps:.2f})")

    if (w > 1280) or (h > 720):
        reasons.append(f"res>{1280}x{720}({w}x{h})")
    if (w > 0 and (w % 2) != 0) or (h > 0 and (h % 2) != 0):
        reasons.append(f"odd_dims({w}x{h})")

    suf = (suffix or "").lower()
    if suf in (".webm", ".mkv"):
        reasons.append(f"container({suf})")
    if avg_fps is not None and tbr_fps is not None and avg_fps > 0.0 and tbr_fps > 0.0:
        rel_diff = abs(tbr_fps - avg_fps) / max(avg_fps, 1.0)
        if rel_diff > 0.04:
            reasons.append(f"vfr(fps={avg_fps:.2f},tbr={tbr_fps:.2f})")
    elif is_web and suf not in (".webm", ".mkv"):
        reasons.append(f"container({suf or 'web'})")

    return bool(reasons), reasons, target_fps


def _probe_video_stream(video_path: Path, ffmpeg_path: Path | None) -> dict[str, Any]:
    """Probe video `(w, h, avg_fps, tbr_fps)` via FFmpeg `-i` with OpenCV fallback."""
    info = {"w": 0, "h": 0, "avg_fps": None, "tbr_fps": None}
    if ffmpeg_path is not None:
        try:
            probe = subprocess.run(
                [str(ffmpeg_path), "-hide_banner", "-i", str(video_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            info = parse_ffmpeg_stream_info(probe.stderr or "")
        except OSError as exc:
            print(f"[P0 Probe] WARNING: FFmpeg probe failed ({exc}); trying OpenCV fallback.", flush=True)

    if info["w"] <= 0 or info["h"] <= 0 or info["avg_fps"] is None:
        cap = None
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
            if cap.isOpened():
                cw = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                ch = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                cfps = float(cap.get(cv2.CAP_PROP_FPS))
                if info["w"] <= 0 and cw > 0:
                    info["w"] = cw
                if info["h"] <= 0 and ch > 0:
                    info["h"] = ch
                if info["avg_fps"] is None and math.isfinite(cfps) and cfps > 1.0:
                    info["avg_fps"] = cfps
        except Exception as exc:
            print(f"[P0 Probe] WARNING: OpenCV fallback video probe failed ({exc}).", flush=True)
        finally:
            if cap is not None:
                cap.release()
    return info


def check_vfr_and_normalize(
    video_path: Path,
    inbox_dir: Path,
    ffmpeg_path: Path | None,
    is_web: bool,
    force: bool = False,
) -> Path:
    """Enforce <=720p, even width/height, <=60fps, and CFR MP4 normalization for ALL local & web inputs.

    Prevents H.264 High@L4.1 macroblock overflows, 720p downstream pixel-gate mismatches,
    odd-dimension yuv420p failures, VFR frame-sync drift, and C++ RAM bloat on 1080p/4K files.
    """
    stream = _probe_video_stream(video_path, ffmpeg_path)
    w, h = int(stream["w"]), int(stream["h"])
    needs_norm, reasons, target_fps = evaluate_normalization_need(
        w=w,
        h=h,
        avg_fps=stream["avg_fps"],
        tbr_fps=stream["tbr_fps"],
        suffix=video_path.suffix,
        is_web=is_web,
    )
    if not needs_norm:
        return video_path
    if ffmpeg_path is None:
        raise RuntimeError(
            f"Video requires P0 normalization ({', '.join(reasons)}) but no working FFmpeg executable was found."
        )

    out_w, out_h = compute_normalized_dims(w, h) if (w > 0 and h > 0) else (0, 0)
    inbox_dir.mkdir(parents=True, exist_ok=True)
    st = video_path.stat()
    src_sig = f"{video_path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", errors="replace")
    short_hash = hashlib.sha256(src_sig).hexdigest()[:10]
    cfr_mp4 = inbox_dir / f"{slugify_clip_id(video_path.stem)}_{short_hash}_cfr720.mp4"
    if (not force) and cfr_mp4.is_file() and cfr_mp4.stat().st_size > 100_000:
        cached_info = _probe_video_stream(cfr_mp4, ffmpeg_path)
        cw, ch = int(cached_info["w"]), int(cached_info["h"])
        cfps = cached_info["avg_fps"]
        fps_ok = (cfps is None) or (math.isfinite(cfps) and cfps <= 60.5)
        if cw > 0 and ch > 0 and cw <= 1280 and ch <= 720 and (cw % 2) == 0 and (ch % 2) == 0 and fps_ok:
            print(f"[P0 Norm] Reusing normalized <=720p CFR video: {cfr_mp4.name} ({cw}x{ch})", flush=True)
            return cfr_mp4

    vf_scale = (
        f"scale={out_w}:{out_h}:flags=lanczos"
        if (out_w > 0 and out_h > 0)
        else "scale='trunc(min(1280,iw*min(1,720/ih))/2)*2':'trunc(min(720,ih*min(1,1280/iw))/2)*2':flags=lanczos"
    )
    print(
        f"[P0 Norm] Normalizing ({', '.join(reasons)}) -> {cfr_mp4.name} "
        f"({out_w or '<=1280'}x{out_h or '<=720'} @ {target_fps:.3f} fps CFR)...",
        flush=True,
    )
    tmp_mp4 = cfr_mp4.with_suffix(".tmp.mp4")
    cmd = [
        str(ffmpeg_path), "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(video_path),
        "-an", "-fps_mode", "cfr", "-r", f"{target_fps:.3f}",
        "-vf", vf_scale,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    try:
        r = subprocess.run(cmd)
        if r.returncode != 0 or not tmp_mp4.is_file():
            # Hard failure if original dimensions violate <=720p or even-dim H.264 contract
            if (w > 1280) or (h > 720) or (w > 0 and (w % 2) != 0) or (h > 0 and (h % 2) != 0):
                raise RuntimeError(
                    f"P0 normalization failed for {video_path.name} ({', '.join(reasons)}); cannot proceed with invalid dimensions."
                )
            print("[P0 Norm] Normalization skipped (ffmpeg returned error); using original video.", flush=True)
            return video_path
        os.replace(tmp_mp4, cfr_mp4)
        return cfr_mp4
    finally:
        if tmp_mp4.exists():
            try:
                tmp_mp4.unlink()
            except OSError:
                pass


def effective_h264_live_stride(profile: str, fps: float, live_stride_override: int = 0) -> int:
    """Return effective live-shot stride matching FrameCache v3 (`live30_cut2` only halves when fps >= 45)."""
    return resolve_live_stride(profile, fps, live_stride_override)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Universal NBA Video / URL -> BasketVision ClipBundle")
    ap.add_argument("--input", required=True, help="Local video path (MP4/MKV/MOV) or online video URL")
    ap.add_argument("--clip-id", default="", help="Optional cache directory name under bin/data/cache/")
    ap.add_argument("--title", default="", help="Optional display title in UI")
    ap.add_argument("--team-a", default="", help="Optional 3-letter Team A code (auto-inferred if omitted)")
    ap.add_argument("--team-b", default="", help="Optional 3-letter Team B code (auto-inferred if omitted)")
    ap.add_argument("--court-spec", default="courts/nba.json", help="Court spec relative to bin/data/")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="0 = full video, >0 = analyze first N minutes")
    ap.add_argument("--detector-model", default="ebard", help="'ebard' (local CUDA ONNX) or custom YOLO .pt path")
    ap.add_argument("--kp-model", default="", help="Optional court keypoint ONNX path override (empty/'auto' = auto v3 -> v2 -> v1)")
    ap.add_argument("--wasb-model", default="", help="Optional WASB-3F temporal ball ONNX path override forwarded to P4 (empty/'auto' = v2 -> v1; 'off' disables)")
    ap.add_argument("--handler-model", default="", help="Optional Stage 3 ball-handler ONNX path override forwarded to P4 (empty/'auto' = v2 -> v1; 'off' disables)")
    ap.add_argument("--boxscore-date", "--game-date", dest="boxscore_date", default="", help="Optional game date YYYY-MM-DD / YYYYMMDD for seasonal/boxscore roster prior")
    ap.add_argument(
        "--roster-prior",
        default="auto",
        help="Roster soft-prior mode forwarded to P4 (auto=cache-first fail-open played-only boxscore when date known + seasonal fallback|off|boxscore|2024-25-pre|2024-25-post|2025-26|union)",
    )
    ap.add_argument("--h264-profile", choices=VALID_PROFILES, default="live60_cut2", help="FrameCache v3 H.264 profile (default: live60_cut2)")
    ap.add_argument("--seed-anchors", default="", help="Optional JSON file of manual seed anchors forwarded to P3 fullgame_calib_v2.py")
    ap.add_argument("--progress-json", default="", help="Atomic JSON progress file polled by C++ UI")
    ap.add_argument("--export-stats", action="store_true", help="Invoke bin/MiniProject.exe --export-stats <clip_id> after Stage P4 completes")
    ap.add_argument("--force", action="store_true", help="Re-run all stages ignoring existing checkpoints")
    return ap


def build_stage_commands(
    *,
    python_exe: str,
    video_path: Path,
    cache_dir: Path,
    work_dir: Path,
    clip_id: str,
    title: str,
    team_a: str,
    team_b: str,
    court_spec: str,
    max_minutes: float,
    detector_model: str,
    kp_model: str = "",
    wasb_model: str = "",
    handler_model: str = "",
    game_date: str | None = None,
    roster_prior: str = "auto",
    h264_profile: str = "live60_cut2",
    seed_anchors: str = "",
    progress_path: Path | None = None,
    force: bool = False,
) -> dict[str, list[str]]:
    """Construct subprocess command lists for Stages P1, P2, P3, and P4 with clean CLI forwarding."""
    prog_args = ["--progress-json", str(progress_path)] if progress_path else []

    # Stage P1: Shot scan + FrameCache v3 h264_mp4 (default) + match.json v2
    cmd_p1 = [
        python_exe, "-W", "ignore", "-u", str(TOOLS_DIR / "fullgame_scan_and_pack.py"),
        "--video", str(video_path),
        "--out-cache", str(cache_dir),
        "--work", str(work_dir),
        "--clip-id", clip_id,
        "--title", title,
        "--team-a", team_a,
        "--team-b", team_b,
        "--court-spec", court_spec,
        "--max-minutes", f"{max_minutes:.3f}",
        "--h264-profile", h264_profile,
        *prog_args,
    ]
    if kp_model and kp_model.strip():
        cmd_p1.extend(["--kp-model", kp_model.strip()])
    if force:
        cmd_p1.extend(["--force-scan", "--force-pack"])

    # Stage P2: Pure image-space detection + RTMPose + crop shards (zero calib dependency)
    cmd_p2 = [
        python_exe, "-W", "ignore", "-u", str(TOOLS_DIR / "fullgame_upgrade_v2.py"),
        "--video", str(video_path),
        "--cache", str(cache_dir),
        "--work", str(work_dir),
        "--pass", "a",
        "--detector-model", detector_model,
        *prog_args,
    ]
    if force:
        cmd_p2.append("--force-a")

    # Stage P3: Drift-free masked LK optical flow + sub-pixel court keypoints -> calib.bvbin
    cmd_p3 = [
        python_exe, "-W", "ignore", "-u", str(TOOLS_DIR / "fullgame_calib_v2.py"),
        "--video", str(video_path),
        "--cache", str(cache_dir),
        "--pass-a-ckpt", str(work_dir / "pass_a_ckpt.pkl"),
        *prog_args,
    ]
    if kp_model and kp_model.strip():
        cmd_p3.extend(["--kp-model", kp_model.strip()])
    if seed_anchors and seed_anchors.strip():
        cmd_p3.extend(["--seed-anchors", seed_anchors.strip()])

    # Stage P4: Universal Lab 2-means + ByteTrack + SavGol + 6-Layer Jersey + Ball ROI
    cmd_p4 = [
        python_exe, "-W", "ignore", "-u", str(TOOLS_DIR / "fullgame_upgrade_v2.py"),
        "--video", str(video_path),
        "--cache", str(cache_dir),
        "--work", str(work_dir),
        "--pass", "bcd",
        "--detector-model", detector_model,
        *prog_args,
    ]
    if wasb_model and wasb_model.strip():
        cmd_p4.extend(["--wasb-model", wasb_model.strip()])
    if handler_model and handler_model.strip():
        cmd_p4.extend(["--handler-model", handler_model.strip()])
    if game_date and game_date.strip():
        cmd_p4.extend(["--game-date", game_date.strip()])
    if roster_prior and roster_prior.strip():
        cmd_p4.extend(["--roster-prior", roster_prior.strip()])
    if force:
        cmd_p4.extend(["--force-c", "--force-rescan", "--force-wasb"])

    return {"p1": cmd_p1, "p2": cmd_p2, "p3": cmd_p3, "p4": cmd_p4}


def run_stage(label: str, cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n==================== {label} ====================", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd) if cwd is not None else None)
    if res.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {res.returncode}")
    print(f"-------------------- {label} OK ({(time.perf_counter()-t0)/60:.2f} min) --------------------", flush=True)


def run_stats_export_hook(clip_id: str, cache_dir: Path, progress_path: Path | None = None) -> Path:
    """Invoke headless `bin/MiniProject.exe --export-stats <clip_id>` with cwd=`bin/`."""
    bin_dir = PROJECT / "bin"
    exe_path = bin_dir / "MiniProject.exe"
    if not exe_path.is_file():
        raise RuntimeError(
            f"--export-stats requested, but {exe_path} was not found. Build Release first."
        )
    write_progress(progress_path, "STATS_EXPORT", 97.0, f"Exporting stats_index.json ({clip_id})", clip_id)
    run_stage(
        "STAGE P5: Single-Source-of-Truth Stats Export (C++)",
        [str(exe_path), "--export-stats", clip_id],
        cwd=bin_dir,
    )
    stats_path = cache_dir / "stats_index.json"
    if not stats_path.is_file() or stats_path.stat().st_size <= 0:
        raise RuntimeError(f"Stats export completed without writing {stats_path}")
    return stats_path


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    progress_path = Path(args.progress_json) if args.progress_json else None
    inbox_dir = PROJECT / "bin" / "data" / "inbox"
    ffmpeg_path = find_ffmpeg()
    clip_id = ""
    t_total = time.perf_counter()

    try:
        raw_input = args.input.strip()
        web_mode = is_url(raw_input)
        title_hint = args.title.strip()
        yt_meta: dict[str, str] = {}

        if web_mode:
            video_path, dl_title, yt_meta = download_url_video(raw_input, inbox_dir, ffmpeg_path, progress_path)
            if not title_hint:
                title_hint = dl_title
        else:
            p = Path(raw_input)
            if not p.is_absolute():
                p = (PROJECT / raw_input) if (PROJECT / raw_input).is_file() else p.resolve()
            if not p.is_file():
                raise RuntimeError(f"Input video file not found: {raw_input}")
            video_path = p
            if not title_hint:
                title_hint = video_path.stem

        orig_stem = video_path.stem
        video_path = check_vfr_and_normalize(video_path, inbox_dir, ffmpeg_path, web_mode, force=args.force)

        # Derive safe clip_id (never overwrite sacred coursework demo cache 'wasdal_seg')
        if args.clip_id.strip():
            clip_id = slugify_clip_id(args.clip_id.strip())
        else:
            base_slug = slugify_clip_id(orig_stem, max_len=36)
            if args.max_minutes > 0.0:
                min_tag = f"{int(round(args.max_minutes))}m" if abs(args.max_minutes - round(args.max_minutes)) < 1e-3 else f"{args.max_minutes:.1f}m".replace(".", "p")
                clip_id = slugify_clip_id(f"{base_slug}_{min_tag}", max_len=44)
            else:
                clip_id = base_slug
        if clip_id in PROTECTED_CLIP_IDS:
            clip_id = f"{clip_id}_v2"

        cache_dir = PROJECT / "bin" / "data" / "cache" / clip_id
        work_dir = PROJECT / "obj" / "clip_work" / clip_id
        cache_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        inf_a, inf_b = infer_teams_from_text(title_hint or orig_stem)
        team_a = normalize_team_code(args.team_a) or inf_a
        team_b = normalize_team_code(args.team_b) or inf_b
        game_date = extract_game_date(
            boxscore_date=args.boxscore_date,
            filename=orig_stem,
            title=title_hint,
            description=yt_meta.get("description", ""),
            upload_date=yt_meta.get("upload_date", ""),
        )

        if args.max_minutes > 0.0 and not args.title.strip():
            title = f"{team_a} vs {team_b} ({int(round(args.max_minutes))}m)"
        elif args.title.strip():
            title = args.title.strip()
        else:
            title = f"{team_a} vs {team_b} ({orig_stem[:24]})"

        print(
            f"[analyze_nba] input={video_path}\n"
            f"              clip_id={clip_id} | teams={team_a} vs {team_b} | game_date={game_date or 'unknown'} "
            f"| roster_prior={args.roster_prior} | max_minutes={args.max_minutes or 'FULL'}\n"
            f"              cache={cache_dir}\n"
            f"              work={work_dir}",
            flush=True,
        )
        write_progress(progress_path, "INIT", 4.0, f"Preparing {team_a} vs {team_b}", clip_id)

        cmds = build_stage_commands(
            python_exe=sys.executable,
            video_path=video_path,
            cache_dir=cache_dir,
            work_dir=work_dir,
            clip_id=clip_id,
            title=title,
            team_a=team_a,
            team_b=team_b,
            court_spec=args.court_spec,
            max_minutes=args.max_minutes,
            detector_model=args.detector_model,
            kp_model=args.kp_model,
            wasb_model=args.wasb_model,
            handler_model=args.handler_model,
            game_date=game_date,
            roster_prior=args.roster_prior,
            h264_profile=args.h264_profile,
            seed_anchors=args.seed_anchors,
            progress_path=progress_path,
            force=args.force,
        )

        run_stage("STAGE P1: Broadcast Shot Scan & FrameCache Pack", cmds["p1"])
        run_stage("STAGE P2: Player Detection & RTMPose (Pass A)", cmds["p2"])
        run_stage("STAGE P3: Drift-Free Court Calibration (calib_v2)", cmds["p3"])
        run_stage("STAGE P4: Team Lab Clustering, Tracking, Jersey ID & Ball ROI", cmds["p4"])

        # Verify complete ClipBundle contract on disk (supports v2 jpeg_pack and v3 h264_mp4)
        required = verify_clip_bundle_files(cache_dir)

        if args.export_stats:
            run_stats_export_hook(clip_id, cache_dir, progress_path)

        total_mb = sum((cache_dir / f).stat().st_size for f in required) / (1024.0 ** 2)
        elapsed_min = (time.perf_counter() - t_total) / 60.0
        print(
            f"\n[analyze_nba SUCCESS] clip_id={clip_id} | bundle={total_mb:.1f} MiB | elapsed={elapsed_min:.2f} min\n"
            f"  Open in app: press O or click clip pill -> {clip_id}\n"
            f"  Headless card: bin\\MiniProject.exe --card data/{clip_id}.mp4 <N> exports/{clip_id}.png",
            flush=True,
        )
        write_progress(progress_path, "DONE", 100.0, f"Ready ({total_mb:.0f} MB)", clip_id, done=True, ok=True)

    except Exception as exc:
        msg = str(exc) or exc.__class__.__name__
        print(f"\n[analyze_nba ERROR] {msg}", file=sys.stderr, flush=True)
        write_progress(progress_path, "ERROR", 0.0, "", clip_id, done=True, ok=False, error=msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
