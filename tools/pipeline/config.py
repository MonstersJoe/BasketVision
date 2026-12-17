"""Configuration, path resolution, shared constants, and binary I/O helpers for the P2/P4 pipeline."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import Any, Sequence
import warnings

import numpy as np

warnings.filterwarnings("ignore")

TOOLS_DIR: Path = Path(__file__).resolve().parents[1]
PROJECT: Path = Path(__file__).resolve().parents[2]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
CUDA12_DIR: Path = PROJECT / "obj" / "minimap_vision" / "cuda12"
if CUDA12_DIR.is_dir() and str(CUDA12_DIR) not in sys.path:
    sys.path.insert(0, str(CUDA12_DIR))

import nba_teams as _nba_teams_mod  # noqa: E402
from nba_rosters import get_soft_roster_prior, parse_game_date  # noqa: E402
from nba_teams import (  # noqa: E402
    NBA_TEAM_COLORS,
    ensure_distinct_team_hexes,
    lab_to_readable_hex,
    normalize_team_code,
)

COURT_L: float = 28.65
COURT_W: float = 15.24
COURT_MARGIN: float = 0.55
RESCAN_CKPT_VERSION: str = "rescan_v3"
RESCAN_V3_MIN_GAP_S: float = 0.35
RESCAN_V3_LONG_GAP_S: float = 2.50
RESCAN_V3_DEAD_BALL_GAP_S: float = 3.60
RESCAN_V3_MIN_LIVE_SPEED_MPS: float = 1.50
RESCAN_V3_EDGE_MIN_GAP_S: float = 0.50
RESCAN_V3_EDGE_MIN_SPEED_MPS: float = 1.20
RESCAN_V3_GATE_RADIUS_PX: float = 70.0
RESCAN_V3_GATE_HIGH_CF: float = 0.65
RESCAN_V3_GATE_VERY_HIGH_CF: float = 0.72
RESCAN_V3_GATE_HIGH_WARMTH: float = 0.25
RESCAN_V3_CROP_W: int = 700
RESCAN_V3_CROP_H: int = 490
MIN_FREE_GIB: float = 50.0
DINO_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DINO_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DINO_BAND_WEIGHTS: np.ndarray = np.array([1.0, 1.3, 0.8, 0.6, 1.3, 1.4], dtype=np.float32)
LAB_CLUSTER_WEIGHTS: np.ndarray = np.array([1.00, 1.15, 1.15], dtype=np.float32)
DARK_VS_DARK_LAB_WEIGHTS: np.ndarray = np.array([0.50, 1.50, 1.50], dtype=np.float32)

# Official 30-team NBA primary/secondary brand hex colors (single source of truth in nba_teams.py)
# Used ONLY as secondary polarity fallback when high-confidence jersey OCR / roster prior is unavailable.
NBA_BRAND_HEX: dict[str, tuple[str, str]] = NBA_TEAM_COLORS


def _get_soft_roster_prior_compat(
    team_code: str,
    mode: str = "auto",
    project_root: Path | None = None,
    game_date: str | None = None,
    allow_online: bool = False,
) -> set[str] | None:
    """Safely invoke `nba_rosters.get_soft_roster_prior` across legacy and 2025 signatures.

    Inputs:
      team_code: canonical or alias NBA team code (e.g. 'WAS', 'DAL').
      mode: 'auto', 'off', or 'boxscore'.
      project_root: optional repository root path.
      game_date: optional date string ('YYYY-MM-DD' or 'YYYYMMDD').
      allow_online: whether optional boxscore lookup is allowed.
    Returns:
      Soft prior `set[str]` of canonical jersey strings, or `None`.
    """
    m = (mode or "auto").strip().lower()
    if m == "off":
        return None
    sig = inspect.signature(get_soft_roster_prior)
    params = sig.parameters
    kwargs: dict[str, Any] = {"team_code": team_code, "project_root": project_root}
    if "game_date" in params and game_date:
        kwargs["game_date"] = str(game_date)
    if "allow_online" in params:
        kwargs["allow_online"] = bool(allow_online or (m == "boxscore"))
        kwargs["mode"] = m
    else:
        kwargs["mode"] = "auto" if m == "boxscore" else m
    return get_soft_roster_prior(**kwargs)


def _infer_game_date(
    explicit_date: str = "",
    manifest: dict[str, Any] | None = None,
    clip_id: str = "",
    video_path: Path | None = None,
) -> str | None:
    """Resolve optional ISO game date (`YYYY-MM-DD`) via `nba_rosters.parse_game_date`."""
    candidates: list[object] = [explicit_date or ""]
    if isinstance(manifest, dict):
        candidates.append(manifest.get("gameDate", "") or "")
        candidates.append(manifest.get("title", "") or "")
    candidates.append(clip_id or "")
    if video_path is not None:
        candidates.append(Path(video_path).stem)
    for raw in candidates:
        parsed = parse_game_date(raw)
        if parsed is not None:
            return parsed
    return None


def check_free_space(path: Path) -> float:
    """Verify at least `MIN_FREE_GIB` GiB free disk space at `path` and return free GiB."""
    path.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(path).free / (1024.0 ** 3)
    if free_gib < MIN_FREE_GIB:
        raise RuntimeError(f"ABORT: free space {free_gib:.1f} GiB < {MIN_FREE_GIB:.0f} GiB")
    return free_gib


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically serialize JSON `payload` to `path` via a `.tmp` sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def emit_progress(progress_path: Path | None, stage: str, pct: float, detail: str, clip_id: str) -> None:
    """Write pipeline progress JSON to `progress_path` if provided, ignoring transient OS errors."""
    if progress_path is None:
        return
    try:
        write_json_atomic(progress_path, {
            "stage": stage,
            "percent": round(float(pct), 2),
            "detail": detail,
            "clipId": clip_id,
            "done": False,
            "ok": True,
            "error": "",
        })
    except OSError:
        pass


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute 2D bounding-box IoU for `(x, y, w, h)` boxes in pixels."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def should_suppress_player_as_referee(
    p_box: Sequence[float],
    p_conf: float,
    rf_box: Sequence[float],
    rf_conf: float,
    *,
    min_ref_conf: float = 0.24,
) -> bool:
    """Return True iff a player detection overlaps a referee detection strongly enough to suppress it.

    Guards against two empirically verified failure modes of unconditional `IoU >= 0.35` suppression:
      1. Dark / City Edition same-box misclassifications (`IoU >= 0.85` where `p_conf > rf_conf` by +0.13..+0.51).
      2. Referee-player occlusion collateral drops (`IoU in [0.37, 0.61]` with a genuine player behind a ref).

    Inputs:
      p_box: player bounding box `(x, y, w, h)` in pixels.
      p_conf: player class confidence in `[0, 1]`.
      rf_box: referee bounding box `(x, y, w, h)` in pixels.
      rf_conf: referee class confidence in `[0, 1]`.
      min_ref_conf: minimum referee confidence floor (default `0.24`, matching `e_bard` decode).
    Returns:
      True iff the player detection should be suppressed as a referee duplicate.
    """
    rf_c = float(rf_conf)
    if rf_c < float(min_ref_conf):
        return False
    p_c = float(p_conf)
    iou = box_iou(p_box, rf_box)
    clause1_margin = 0.0 if p_c >= 0.55 else 0.10
    return bool(
        (iou >= 0.65 and rf_c >= p_c - clause1_margin)
        or (iou >= 0.45 and rf_c >= 0.50 and (p_c < 0.38 or rf_c >= p_c + 0.25))
    )


def project_pt(inv_h: np.ndarray, x: float, y: float) -> tuple[float, float] | None:
    """Apply 3x3 planar homography `inv_h` to 2D point `(x, y)`, returning `None` near infinity."""
    pw = inv_h[2, 0] * x + inv_h[2, 1] * y + inv_h[2, 2]
    if abs(pw) < 1e-9:
        return None
    return float((inv_h[0, 0] * x + inv_h[0, 1] * y + inv_h[0, 2]) / pw), float(
        (inv_h[1, 0] * x + inv_h[1, 1] * y + inv_h[1, 2]) / pw
    )


def _resolve_versioned_onnx(
    explicit: str,
    candidates: tuple[str, ...],
    label: str,
    models_dir: Path | None = None,
) -> Path | None:
    """Resolve an ONNX model path via explicit override or prioritized filename list in `models_dir`.

    Inputs:
      explicit: CLI path override, empty string for auto-resolution, or 'off'/'none'/'disable'.
      candidates: ordered filenames from newest to oldest (e.g. v3 -> v2 -> v1).
      label: log prefix for missing explicit overrides.
      models_dir: optional directory override (defaults to `PROJECT / 'bin/data/models'`).
    Returns:
      Resolved `Path` to an existing `.onnx` file, or `None` if disabled/unavailable.
    """
    arg = (explicit or "").strip()
    low = arg.lower()
    if low in ("off", "none", "disable", "disabled"):
        return None
    if low not in ("", "auto"):
        p = Path(arg)
        if not p.is_absolute():
            p = p.resolve() if p.is_file() else (PROJECT / p)
        if not p.is_file():
            print(f"[{label}] Requested model not found ({p}); skipping.", flush=True)
            return None
        return p
    mdir = Path(models_dir) if models_dir is not None else (PROJECT / "bin" / "data" / "models")
    for fname in candidates:
        cand = mdir / fname
        if cand.is_file():
            return cand
    return None


def resolve_court_kp_onnx(kp_model: str = "", models_dir: Path | None = None) -> Path | None:
    """Auto-resolve court keypoints ONNX in priority order `v3 -> v2 -> v1` (or CLI override)."""
    return _resolve_versioned_onnx(
        kp_model,
        ("court_keypoints_v3.onnx", "court_keypoints_v2.onnx", "court_keypoints.onnx"),
        label="Court KP Model",
        models_dir=models_dir,
    )


def resolve_wasb_temporal_onnx(ball_temporal_onnx: str = "", models_dir: Path | None = None) -> Path | None:
    """Auto-resolve WASB-3F temporal ball ONNX in priority order `v3 -> v2 -> v1` (or CLI override)."""
    return _resolve_versioned_onnx(
        ball_temporal_onnx,
        (
            "ball_temporal_wasb3f_v3.onnx",
            "ball_temporal_wasb3f_v2.onnx",
            "ball_temporal_wasb3f_v1.onnx",
            "ball_temporal_wasb3f.onnx",
        ),
        label="P4 Pass D WASB-3F",
        models_dir=models_dir,
    )


def resolve_ball_handler_onnx(ball_handler_onnx: str = "", models_dir: Path | None = None) -> Path | None:
    """Auto-resolve Stage 3 ball-handler ONNX in priority order `v2 -> v1` (or CLI override)."""
    return _resolve_versioned_onnx(
        ball_handler_onnx,
        ("ball_handler_v2.onnx", "ball_handler_v1.onnx"),
        label="P4 Pass D Stage 3",
        models_dir=models_dir,
    )


def load_calib_full(
    path: Path,
) -> tuple[int, int, int, np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
    """Load `calib.bvbin` (`BVCAL001`) returning `(frame_count, w, h, trusted_mask, fwd_h_map, i2c_map, rms_arr)`."""
    raw = path.read_bytes()
    assert struct.calcsize("<8sIIII") == 24 and struct.calcsize("<I9dfBBBx") == 84
    magic, frame_count, entry_count, w, h = struct.unpack_from("<8sIIII", raw, 0)
    assert magic == b"BVCAL001", f"Bad calib magic: {magic}"
    fwd_h_map: dict[int, np.ndarray] = {}
    i2c_map: dict[int, np.ndarray] = {}
    rms_arr = np.zeros(frame_count, dtype=np.float32)
    trusted_mask = np.zeros(frame_count, dtype=np.bool_)
    rec_s = struct.Struct("<I9dfBBBx")
    pos = 24
    for _ in range(entry_count):
        vals = rec_s.unpack_from(raw, pos)
        pos += 84
        fi = int(vals[0])
        if fi < frame_count and vals[11] and vals[12] and vals[13] == 0:
            H = np.array(vals[1:10], dtype=np.float64).reshape(3, 3)
            try:
                inv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(inv)):
                fwd_h_map[fi] = H
                i2c_map[fi] = inv
                rms_arr[fi] = float(vals[10])
                trusted_mask[fi] = True
    return frame_count, w, h, trusted_mask, fwd_h_map, i2c_map, rms_arr


def load_existing_pass_bc_outputs(
    cache_dir: Path,
    frame_count: int,
    trusted_mask: np.ndarray,
) -> tuple[dict[int, list[tuple[Any, ...]]], list[tuple[int, int, int, int, str]], int] | None:
    """Load existing Pass B (`tracks.bvbin`) & Pass C (`entities.bvbin` ID intervals) for `--only-pass-d`.

    Returns `(on_court_tracks, assigned_intervals, trusted_frames)` or `None` if files are missing/incompatible.
    """
    tracks_path = cache_dir / "tracks.bvbin"
    ent_path = cache_dir / "entities.bvbin"
    if not tracks_path.is_file() or not ent_path.is_file():
        return None

    raw_t = tracks_path.read_bytes()
    hdr_fmt = "<8sIIIIfB3x8s8sI"
    fhdr_fmt = "<IfHHBBHffI"
    rec_fmt = "<i9fBB2x"
    hdr_sz = struct.calcsize(hdr_fmt)
    if len(raw_t) < hdr_sz:
        return None
    magic_t, n_frames, present_frames, *_ = struct.unpack_from(hdr_fmt, raw_t, 0)
    if magic_t != b"BVTRK001" or int(n_frames) != int(frame_count):
        return None

    fhdr_sz, rec_sz = struct.calcsize(fhdr_fmt), struct.calcsize(rec_fmt)
    off = hdr_sz
    on_court_tracks: dict[int, list[tuple[Any, ...]]] = {}
    for _ in range(int(present_frames)):
        if off + fhdr_sz > len(raw_t):
            return None
        fi, _t_sec, ntr, *_ = struct.unpack_from(fhdr_fmt, raw_t, off)
        off += fhdr_sz
        if off + int(ntr) * rec_sz > len(raw_t):
            return None
        lst: list[tuple[Any, ...]] = []
        for _k in range(ntr):
            tid, bx, by, bw, bh, fx, fy, cx, cy, cf, tm, fl = struct.unpack_from(rec_fmt, raw_t, off)
            off += rec_sz
            if fl & 2:
                lst.append((
                    int(tid), float(bx), float(by), float(bw), float(bh),
                    float(fx), float(fy), float(cx), float(cy), float(cf),
                    int(tm), 1, 1 if (fl & 16) else 0,
                ))
        if fi < len(trusted_mask) and trusted_mask[fi] and lst:
            on_court_tracks[int(fi)] = lst

    raw_e = ent_path.read_bytes()
    if len(raw_e) < 24:
        return None
    magic_e, efc, n_iv, _n_balls, _ = struct.unpack_from("<8sIIII", raw_e, 0)
    if magic_e != b"BVENT001" or int(efc) != int(frame_count):
        return None
    assigned_intervals: list[tuple[int, int, int, int, str]] = []
    pos = 24
    iv_s = struct.Struct("<iiiB3x8s")
    if pos + int(n_iv) * iv_s.size > len(raw_e):
        return None
    for _ in range(n_iv):
        tid, f0, f1, tm, jb = iv_s.unpack_from(raw_e, pos)
        pos += iv_s.size
        jersey = jb.rstrip(b"\x00").decode("ascii", errors="ignore")
        assigned_intervals.append((int(tid), int(f0), int(f1), int(tm), jersey))

    return on_court_tracks, assigned_intervals, int(np.sum(trusted_mask))
