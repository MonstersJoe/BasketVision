"""2025 Multi-Arena NBA Generalization Benchmark, Manifest Verifier & GT Sampler.

Implements Phase 1 & Phase 4.1 verification infrastructure for BasketVision:
  - `verify-manifest`: validates strict arena-disjoint train/val/test splits,
    zero `wasdal_seg` leakage, video/ClipBundle file existence, resolution/fps/duration
    bounds (rejecting highlight reels), and disk safety floor (`>= 50 GiB`).
  - `eval-clip <clip_dir>`: computes §4.1 gate metrics directly from a ClipBundle
    (`meta.json`, `match.json`, `calib.bvbin`, `tracks.bvbin`, `entities.bvbin`,
    optional `ball3d.bvbin`), optional independent manual GT (`--gt-dir`), and
    optional ONNX audits (`--audit-ebard`, `--audit-jersey`).
  - `eval-suite --manifest <json> --split <split>`: aggregates per-arena metrics
    across a split into a §4.1 Pass/Fail Markdown + JSON gate report.
  - `sample-gt-frames --manifest <json> --split test`: extracts 30-50 evenly
    spaced frames per unseen test arena into `Dataset/nba_2025_multi/manual_gt/`
    together with a ready-to-annotate independent GT JSON template.

Coordinate systems & units:
  - Court coordinates `(cx, cy)` are in meters: `x in [0, court_l]`, `y in [0, court_w]`
    loaded from `bin/data/courts/nba.json` (never hardcoded).
  - Image coordinates `(x_px, y_px)` are in pixels at the clip's `(w, h)` resolution.
  - Speeds are in meters/second (`m/s`); durations in seconds (`s`); reprojection errors in pixels (`px`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
from typing import Any
import warnings
import zipfile

warnings.filterwarnings("ignore")

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
CUDA12_DIR = PROJECT / "obj" / "minimap_vision" / "cuda12"
if CUDA12_DIR.is_dir() and str(CUDA12_DIR) not in sys.path:
    sys.path.insert(0, str(CUDA12_DIR))

TEAM_A_ID = 1  # Matches C++ Team::A (1) in BVTRK001 & BVENT001
TEAM_B_ID = 2  # Matches C++ Team::B (2) in BVTRK001 & BVENT001

SACRED_CLIP_IDS = {"wasdal_seg"}
WASDAL_SEG_PARENT_CLIP = "2025-01-27-was-vs-dal"
WASDAL_SEG_EXCLUDED_WINDOW = (134500, 138800)
VALID_FLOOR_TYPES = {"regular_wood", "dark_paint", "warm_floor", "nba_cup_colored"}
VALID_SPLITS = ("train", "val", "test")
MIN_FREE_GIB = 50.0
FULLGAME_MIN_DURATION_S = 2400.0
CONTIGUOUS_CLIP_MIN_DURATION_S = 240.0
GT_LIVE_TRUSTED_RATE_MIN = 0.85
BALL_OBS_COV_MIN = 0.20


# ---------------------------------------------------------------------------
# Environment, Court Spec & Path Helpers
# ---------------------------------------------------------------------------

def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve `raw_path` relative to repository root when not already absolute."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (PROJECT / p).resolve()


def load_court_spec(spec_rel: str = "courts/nba.json") -> dict[str, float]:
    """Load court geometry (meters) from `bin/data/<spec_rel>`.

    Inputs:
        spec_rel: relative path under `bin/data/` (e.g. `'courts/nba.json'`).
    Returns:
        Dict with keys `length`, `width`, `paintWidth`, `paintDepth`, `threeRadius`,
        `cornerThreeDist`, `rimToBaseline`, `centerCircleRadius`, `restrictedAreaRadius` (all meters).
    """
    candidates = [
        PROJECT / "bin" / "data" / spec_rel,
        PROJECT / "bin" / "data" / "courts" / "nba.json",
        PROJECT / spec_rel,
        Path(spec_rel),
    ]
    for cand in candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            return {
                "length": float(data["length"]),
                "width": float(data["width"]),
                "paintWidth": float(data["paintWidth"]),
                "paintDepth": float(data["paintDepth"]),
                "threeRadius": float(data["threeRadius"]),
                "cornerThreeDist": float(data["cornerThreeDist"]),
                "rimToBaseline": float(data["rimToBaseline"]),
                "centerCircleRadius": float(data["centerCircleRadius"]),
                "restrictedAreaRadius": float(data["restrictedAreaRadius"]),
            }
    raise FileNotFoundError(f"Court spec JSON not found (tried {spec_rel} and bin/data/courts/nba.json)")


def nba_court_vertices(spec: dict[str, float]) -> np.ndarray:
    """Return canonical 33 NBA court keypoints in court meters, shape `(33, 2)` float64.

    Order matches `tools/fullgame_calib_v2.py::nba_court_vertices` and `court_keypoints_*.onnx`.
    """
    L = spec["length"]
    WD = spec["width"]
    paint_w = spec["paintWidth"]
    ft_line = spec["paintDepth"]
    base_off = spec["cornerThreeDist"]
    basket = spec["rimToBaseline"]
    # Exact geometric intersection of 3pt arc with corner-3 sideline (`y = base_off`)
    dy_corner = WD * 0.5 - base_off
    dx_arc = math.sqrt(max(0.0, spec["threeRadius"] ** 2 - dy_corner ** 2))
    base_key = basket + dx_arc
    tp_center_x = basket + spec["threeRadius"]
    tp_corner_x = base_key + (tp_center_x - base_key) * 0.89
    # Match canonical constants when standard NBA spec is loaded
    if abs(L - 28.65) < 0.02 and abs(WD - 15.24) < 0.02:
        base_key, tp_corner_x, tp_center_x = 4.24, 8.35, 8.84
    pl = (WD - paint_w) * 0.5
    pr = WD - pl
    c = WD * 0.5
    left = [
        (0.0, 0.0), (0.0, base_off), (0.0, pl), (0.0, pr), (0.0, WD - base_off), (0.0, WD),
        (base_key, base_off), (basket, c), (base_key, WD - base_off),
        (ft_line, pl), (ft_line, c), (ft_line, pr),
        (tp_center_x, c), (tp_corner_x, 0.0), (tp_corner_x, WD),
    ]
    mid = [(L * 0.5, 0.0), (L * 0.5, c), (L * 0.5, WD)]
    right = [(L - x, WD - y) for (x, y) in left]
    return np.asarray(left + mid + right, dtype=np.float64)


def check_disk_free_gib(path: Path) -> float:
    """Return available disk space in GiB at `path` (creating parents only if needed for probe)."""
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# Exact Binary ClipBundle Readers (BVCAL001 / BVTRK001 / BVENT001 / ball3d)
# ---------------------------------------------------------------------------

def cpp_check_calib_h(
    H: np.ndarray,
    fw: int,
    fh: int,
    court_l: float,
    court_w: float,
    max_scale_mult: float = 8.0,
) -> bool:
    """Exact parity check with C++ `CourtReferences.cpp::checkCalibH` & `setCourtToImage`.

    Inputs:
        H: `(3, 3)` float64 court-to-image homography mapping court meters `(x, y)` to pixels `(px, py)`.
        fw, fh: video frame width and height in pixels.
        court_l, court_w: court length and width in meters.
        max_scale_mult: maximum allowed projected court bounding-box scale relative to frame (C++ = 8.0).
    Returns:
        `True` iff `H` passes all determinant, projective sign, overlap, and scale checks.
    """
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    h = H.astype(np.float64).reshape(9)
    c00 = h[4] * h[8] - h[5] * h[7]
    c01 = -(h[3] * h[8] - h[5] * h[6])
    c02 = h[3] * h[7] - h[4] * h[6]
    det = h[0] * c00 + h[1] * c01 + h[2] * c02
    if not np.isfinite(det) or abs(det) < 1e-12:
        return False

    cx = (0.0, court_l, court_l, 0.0)
    cy = (0.0, 0.0, court_w, court_w)
    ws, xs, ys = [], [], []
    for k in range(4):
        w = h[6] * cx[k] + h[7] * cy[k] + h[8]
        if not np.isfinite(w) or abs(w) < 1e-12:
            return False
        px = np.float32((h[0] * cx[k] + h[1] * cy[k] + h[2]) / w)
        py = np.float32((h[3] * cx[k] + h[4] * cy[k] + h[5]) / w)
        if not np.isfinite(px) or not np.isfinite(py):
            return False
        ws.append(float(w))
        xs.append(float(px))
        ys.append(float(py))

    if min(ws) * max(ws) <= 0.0:
        return False
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    ox0, oy0 = max(0.0, x0), max(0.0, y0)
    ox1, oy1 = min(float(fw), x1), min(float(fh), y1)
    if ox1 <= ox0 or oy1 <= oy0:
        return False
    overlap = (ox1 - ox0) * (oy1 - oy0)
    if overlap < 0.05 * float(fw) * float(fh):
        return False
    w_span = x1 - x0
    h_span = y1 - y0
    if w_span < 0.15 * fw or h_span < 0.10 * fh:
        return False
    if w_span > max_scale_mult * fw or h_span > max_scale_mult * fh:
        return False
    return True


def project_court_to_image(pts_m: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Project `(N, 2)` court-meter points through 3x3 court-to-image homography `H` into pixels."""
    pts = np.asarray(pts_m, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    p = hom @ H.T
    w = p[:, 2:3]
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    good = np.isfinite(w[:, 0]) & (np.abs(w[:, 0]) >= 1e-9)
    out[good] = p[good, :2] / w[good]
    return out


def load_calib_bvbin(calib_path: Path) -> dict[str, Any]:
    """Load `calib.bvbin` (`BVCAL001`).

    Returns:
        dict with keys `frame_count`, `entry_count`, `w`, `h`,
        `trusted_h: {frame_idx: (H_3x3_float64, rms_px)}`, `all_valid_count`, `cutaway_count`.
    """
    raw = calib_path.read_bytes()
    hdr_s = struct.Struct("<8sIIII")
    rec_s = struct.Struct("<I9dfBBBx")
    magic, fc, ec, w, h = hdr_s.unpack_from(raw, 0)
    if magic != b"BVCAL001":
        raise ValueError(f"Bad calib.bvbin magic {magic!r} in {calib_path}")
    trusted_h: dict[int, tuple[np.ndarray, float]] = {}
    all_valid = 0
    cutaway = 0
    pos = hdr_s.size
    for _ in range(ec):
        v = rec_s.unpack_from(raw, pos)
        pos += rec_s.size
        fi = int(v[0])
        is_valid, is_trusted, is_cut = int(v[11]), int(v[12]), int(v[13])
        if is_valid:
            all_valid += 1
        if is_cut:
            cutaway += 1
        if 0 <= fi < fc and is_valid and is_trusted and is_cut == 0:
            H = np.array(v[1:10], dtype=np.float64).reshape(3, 3)
            trusted_h[fi] = (H, float(v[10]))
    return {
        "frame_count": int(fc),
        "entry_count": int(ec),
        "w": int(w),
        "h": int(h),
        "trusted_h": trusted_h,
        "all_valid_count": all_valid,
        "cutaway_count": cutaway,
    }


def load_tracks_bvbin(tracks_path: Path) -> dict[str, Any]:
    """Load `tracks.bvbin` (`BVTRK001`).

    Returns:
        dict with keys `frame_count`, `w`, `h`, `fps`, `teamA`, `teamB`,
        `frames: {frame_idx: list[(tid, bx, by, bw, bh, fx, fy, cx, cy, conf, team, flags)]}`
        where `(bx, by, bw, bh, fx, fy)` are pixels and `(cx, cy)` are court meters.
    """
    raw = tracks_path.read_bytes()
    file_hdr_s = struct.Struct("<8sIIIIfB3x8s8sI")
    fh_s = struct.Struct("<IfHHBBHffI")
    rec_s = struct.Struct("<i9fBB2x")
    magic, fc, ec, w, h, fps, _, tA_b, tB_b, _ = file_hdr_s.unpack_from(raw, 0)
    if magic != b"BVTRK001":
        raise ValueError(f"Bad tracks.bvbin magic {magic!r} in {tracks_path}")
    team_a = tA_b.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
    team_b = tB_b.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
    pos = file_hdr_s.size
    frames: dict[int, list[tuple[int, float, float, float, float, float, float, float, float, float, int, int]]] = {}
    for _ in range(ec):
        if pos + fh_s.size > len(raw):
            break
        fi, _, n_tr, *_ = fh_s.unpack_from(raw, pos)
        pos += fh_s.size
        rows = []
        for _ in range(n_tr):
            if pos + rec_s.size > len(raw):
                break
            tid, bx, by, bw, bh, fx, fy, cx, cy, cf, tm, fl = rec_s.unpack_from(raw, pos)
            pos += rec_s.size
            rows.append((
                int(tid), float(bx), float(by), float(bw), float(bh),
                float(fx), float(fy), float(cx), float(cy), float(cf), int(tm), int(fl),
            ))
        if rows:
            frames[int(fi)] = rows
    return {
        "frame_count": int(fc),
        "w": int(w),
        "h": int(h),
        "fps": float(fps),
        "teamA": team_a,
        "teamB": team_b,
        "frames": frames,
    }


def load_entities_bvbin(ent_path: Path, ball3d_path: Path | None = None) -> dict[str, Any]:
    """Load jersey identity intervals and 3D/court ball records from `entities.bvbin` (`BVENT001`).

    If an optional standalone `ball3d.bvbin` exists with `BVBAL001` or `BVENT001` records,
    reads it cleanly; otherwise extracts ball records from `entities.bvbin` (standard v2 schema).

    Returns:
        dict with keys:
          - `frame_count`: int
          - `identities`: list of `(tid, f0, f1, team_id, jersey_str)`
          - `balls`: dict `{frame_idx: (cx_m, cy_m, ix_px, iy_px, conf, est_flag)}`
          - `ball_source`: str (`'entities.bvbin'` or `'ball3d.bvbin'`)
    """
    raw = ent_path.read_bytes()
    hdr_s = struct.Struct("<8sIIII")
    id_s = struct.Struct("<iiiB3x8s")
    ball_s = struct.Struct("<IfffffB3x")
    magic, fc, nid, nball, _ = hdr_s.unpack_from(raw, 0)
    if magic != b"BVENT001":
        raise ValueError(f"Bad entities.bvbin magic {magic!r} in {ent_path}")
    identities: list[tuple[int, int, int, int, str]] = []
    pos = hdr_s.size
    for _ in range(nid):
        tid, f0, f1, team, jraw = id_s.unpack_from(raw, pos)
        pos += id_s.size
        jstr = jraw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
        identities.append((int(tid), int(f0), int(f1), int(team), jstr))

    balls: dict[int, tuple[float, float, float, float, float, int]] = {}
    ball_source = "entities.bvbin"
    for _ in range(nball):
        fi, cx, cy, ix, iy, cf, est = ball_s.unpack_from(raw, pos)
        pos += ball_s.size
        balls[int(fi)] = (float(cx), float(cy), float(ix), float(iy), float(cf), int(est))

    if ball3d_path is not None and ball3d_path.is_file() and not balls:
        raw_b = ball3d_path.read_bytes()
        if len(raw_b) >= 24 and raw_b[:8] in (b"BVENT001", b"BVBAL001"):
            _, _, b_nid, b_nball, _ = hdr_s.unpack_from(raw_b, 0)
            bpos = hdr_s.size + (b_nid * id_s.size if raw_b[:8] == b"BVENT001" else 0)
            for _ in range(b_nball):
                if bpos + ball_s.size > len(raw_b):
                    break
                fi, cx, cy, ix, iy, cf, est = ball_s.unpack_from(raw_b, bpos)
                bpos += ball_s.size
                balls[int(fi)] = (float(cx), float(cy), float(ix), float(iy), float(cf), int(est))
            ball_source = "ball3d.bvbin"

    return {
        "frame_count": int(fc),
        "identities": identities,
        "balls": balls,
        "ball_source": ball_source,
    }


class ClipFrameReader:
    """Read RGB frames from a ClipBundle (FrameCache v3 `h264_mp4` or v2 `jpeg_pack`) or raw MP4."""

    def __init__(self, source_path: Path):
        self.source_path = source_path
        self._cap: cv2.VideoCapture | None = None
        self._vidx: np.ndarray | None = None
        self._mjpg_f = None
        self._idx_offsets: np.ndarray | None = None
        self._idx_sizes: np.ndarray | None = None
        self._idx_flags: np.ndarray | None = None
        self.mode = "none"
        self.frame_count = 0

        if source_path.is_file():
            self._cap = cv2.VideoCapture(str(source_path))
            self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.mode = "raw_mp4"
        elif source_path.is_dir():
            meta_p = source_path / "meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            self.frame_count = int(meta.get("frames", 0))
            if (source_path / "frames.mp4").is_file():
                self._cap = cv2.VideoCapture(str(source_path / "frames.mp4"))
                vidx_p = source_path / "frames.vidx"
                if vidx_p.is_file():
                    self._vidx = np.fromfile(vidx_p, dtype=np.int32)
                self.mode = "h264_mp4"
            elif (source_path / "frames.mjpg").is_file() and (source_path / "frames.idx").is_file():
                # FrameCache v2 frames.idx exact 16-byte record schema: <QII (off, sz, flag)
                raw_idx = (source_path / "frames.idx").read_bytes()
                n_idx = len(raw_idx) // 16
                if n_idx > 0:
                    arr = np.frombuffer(
                        raw_idx[: n_idx * 16],
                        dtype=np.dtype([("off", "<u8"), ("sz", "<u4"), ("flag", "<u4")]),
                    ).copy()
                    self._idx_offsets = arr["off"]
                    self._idx_sizes = arr["sz"]
                    self._idx_flags = arr["flag"]
                    self.frame_count = min(self.frame_count, n_idx) if self.frame_count > 0 else n_idx
                    self._mjpg_f = open(source_path / "frames.mjpg", "rb")
                    self.mode = "jpeg_pack"

    def read_bgr(self, frame_idx: int) -> np.ndarray | None:
        """Decode logical timeline frame `frame_idx` as BGR uint8 `(H, W, 3)`."""
        if self.mode in ("raw_mp4", "h264_mp4") and self._cap is not None:
            vfi = int(self._vidx[frame_idx]) if (self._vidx is not None and 0 <= frame_idx < len(self._vidx)) else frame_idx
            if vfi < 0:
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, vfi)
            ok, bgr = self._cap.read()
            return bgr if (ok and bgr is not None) else None
        if (
            self.mode == "jpeg_pack"
            and self._mjpg_f is not None
            and self._idx_offsets is not None
            and self._idx_sizes is not None
        ):
            if frame_idx < 0 or frame_idx >= len(self._idx_offsets):
                return None
            off = int(self._idx_offsets[frame_idx])
            sz = int(self._idx_sizes[frame_idx])
            if sz <= 0:
                return None
            self._mjpg_f.seek(off)
            raw_bytes = self._mjpg_f.read(sz)
            if len(raw_bytes) != sz:
                return None
            buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._mjpg_f is not None:
            self._mjpg_f.close()
            self._mjpg_f = None


# ---------------------------------------------------------------------------
# Subcommand 1: verify-manifest
# ---------------------------------------------------------------------------

def _extract_row_frame_indices(row: dict[str, Any]) -> set[int]:
    """Extract all frame indices referenced by a court/ball/jersey dataset row."""
    fis: set[int] = set()
    for key in ("frame_idx", "frame"):
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fis.add(int(val))
    for key in ("all_frame_indices", "frame_indices", "triplet"):
        vals = row.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fis.add(int(v))
    path_strs: list[str] = []
    if isinstance(row.get("image"), str):
        path_strs.append(row["image"])
    if isinstance(row.get("frames"), list):
        path_strs.extend(str(p) for p in row["frames"])
    if isinstance(row.get("triplets_by_step"), dict):
        for v in row["triplets_by_step"].values():
            if isinstance(v, list):
                path_strs.extend(str(p) for p in v)
    for ps in path_strs:
        for m in re.findall(r"(?:^|[/\\_])f(\d{6})\.jpg$", ps):
            fis.add(int(m))
    return fis


def audit_dataset_rows_for_wasdal_leak(
    rows: list[dict[str, Any]],
    source_label: str = "",
    forbidden_arenas: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Return error strings for any row leaking `wasdal_seg`, `[134500..138800]` of `2025-01-27-was-vs-dal`, or test arenas."""
    errs: list[str] = []
    w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW
    forb = {str(a).strip().upper() for a in (forbidden_arenas or ())}
    tag = f"{source_label}: " if source_label else ""
    for idx, r in enumerate(rows):
        clip = str(r.get("clip", "")).strip()
        cl = clip.lower()
        arena = str(r.get("arena_id", "")).strip().upper()
        if "wasdal_seg" in cl:
            errs.append(f"{tag}row {idx} leaks sacred clip '{clip}'")
        if forb and arena in forb:
            errs.append(f"{tag}row {idx} leaks forbidden test arena '{arena}'")
        if cl == WASDAL_SEG_PARENT_CLIP.lower():
            bad_fis = sorted(fi for fi in _extract_row_frame_indices(r) if w0 <= fi <= w1)
            if bad_fis:
                errs.append(
                    f"{tag}row {idx} leaks {WASDAL_SEG_PARENT_CLIP} frames {bad_fis} inside "
                    f"wasdal_seg excluded window [{w0}..{w1}]"
                )
    return errs


def _audit_dataset_path_for_leaks(
    ds_path: Path,
    forbidden_arenas: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Audit a dataset directory, `.jsonl` file, or `.zip` archive for `wasdal_seg` window & test-arena leaks."""
    errs: list[str] = []
    if not ds_path.exists():
        errs.append(f"Dataset path not found for leak audit: {ds_path}")
        return errs
    if ds_path.is_file() and ds_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(ds_path, "r") as zf:
            for name in zf.namelist():
                norm = name.replace("\\", "/")
                if norm.endswith("train.jsonl") or norm.endswith("val.jsonl"):
                    rows = [json.loads(line) for line in zf.read(name).decode("utf-8").splitlines() if line.strip()]
                    errs.extend(audit_dataset_rows_for_wasdal_leak(rows, f"{ds_path.name}:{norm}", forbidden_arenas))
        return errs
    if ds_path.is_file() and ds_path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        errs.extend(audit_dataset_rows_for_wasdal_leak(rows, str(ds_path), forbidden_arenas))
        return errs
    if ds_path.is_dir():
        for jp in sorted(ds_path.rglob("*.jsonl")):
            if jp.name in ("train.jsonl", "val.jsonl"):
                rows = [json.loads(line) for line in jp.read_text(encoding="utf-8").splitlines() if line.strip()]
                errs.extend(audit_dataset_rows_for_wasdal_leak(rows, str(jp), forbidden_arenas))
    return errs


def verify_manifest(
    manifest_path: Path,
    check_video_probe: bool = True,
    dataset_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Validate arena disjointness, `wasdal_seg` & `[134500..138800]` isolation, file existence, and clip stats.

    Inputs:
        manifest_path: path to `Dataset/nba_2025_multi/manifest.json`.
        check_video_probe: if `True`, open each `.mp4` with OpenCV to verify `(w, h, fps, duration_s)`.
        dataset_dirs: optional list of exported dataset directories / `.jsonl` / `.zip` paths to audit
                      for zero rows inside `WASDAL_SEG_EXCLUDED_WINDOW` (`[134500..138800]`) for
                      `2025-01-27-was-vs-dal` and zero `test` arena leakage.
    Returns:
        Structured report dict with `ok: bool`, `errors: list[str]`, `warnings: list[str]`,
        `split_arenas`, `clip_checks`, and `disk_free_gib`.
    """
    errors: list[str] = []
    warnings_list: list[str] = []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    splits_meta = data.get("splits", {})
    clips = data.get("clips", [])
    reg_only = data.get("regression_only", [])

    # 1. Check strict arena_id disjointness across train/val/test
    split_arenas: dict[str, set[str]] = {s: set() for s in VALID_SPLITS}
    declared_arenas: dict[str, set[str]] = {
        s: {str(a).upper() for a in splits_meta.get(f"{s}_arenas", [])} for s in VALID_SPLITS
    }

    seen_clip_ids: set[str] = set()
    clip_checks: list[dict[str, Any]] = []
    w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW

    for c in clips:
        cid = str(c.get("clip_id", "")).strip()
        split = str(c.get("split", "")).strip().lower()
        arena = str(c.get("arena_id", "")).strip().upper()
        floor_type = str(c.get("floor_type", "")).strip()
        source_kind = str(c.get("source_kind", "video")).strip().lower()

        if not cid:
            errors.append("Encountered clip entry with empty clip_id")
            continue
        if cid in seen_clip_ids:
            errors.append(f"Duplicate clip_id in manifest: {cid}")
        seen_clip_ids.add(cid)

        # Sacred wasdal_seg zero-leakage guard
        if cid.lower() in SACRED_CLIP_IDS or "wasdal_seg" in str(c.get("video_path", "")).lower() or "wasdal_seg" in str(c.get("cache_dir", "")).lower():
            errors.append(f"LEAKAGE VIOLATION: sacred baseline '{cid}' MUST NOT appear in train/val/test clips!")

        # P0-2: Guard 2025-01-27-was-vs-dal parent clip frame window [134500..138800]
        if cid.lower() == WASDAL_SEG_PARENT_CLIP.lower():
            ex_wins = c.get("excluded_frame_windows") or []
            window_covered = any(
                isinstance(w, (list, tuple)) and len(w) >= 2 and int(w[0]) <= w0 and int(w[1]) >= w1
                for w in ex_wins
            )
            explicit_fis = _extract_row_frame_indices(c)
            bad_fis = sorted(fi for fi in explicit_fis if w0 <= fi <= w1)
            if bad_fis:
                errors.append(
                    f"LEAKAGE VIOLATION: '{cid}' explicitly references frames {bad_fis} inside "
                    f"wasdal_seg window [{w0}..{w1}]!"
                )
            frange = c.get("frame_range")
            if isinstance(frange, (list, tuple)) and len(frange) >= 2:
                r0, r1 = int(frange[0]), int(frange[1])
                if not (r1 < w0 or r0 > w1) and not window_covered:
                    errors.append(
                        f"LEAKAGE VIOLATION: '{cid}' frame_range [{r0}..{r1}] overlaps wasdal_seg window [{w0}..{w1}]!"
                    )
            if not window_covered:
                warnings_list.append(
                    f"{cid}: overlaps sacred wasdal_seg window [{w0}..{w1}]; exporters MUST mask this window."
                )

        if split not in VALID_SPLITS:
            errors.append(f"Invalid split '{split}' for clip '{cid}' (expected one of {VALID_SPLITS})")
        else:
            split_arenas[split].add(arena)
            if declared_arenas[split] and arena not in declared_arenas[split]:
                errors.append(f"Clip '{cid}' arena '{arena}' missing from splits.{split}_arenas")

        if floor_type not in VALID_FLOOR_TYPES:
            errors.append(f"Invalid floor_type '{floor_type}' for clip '{cid}' (valid: {sorted(VALID_FLOOR_TYPES)})")

        chk: dict[str, Any] = {
            "clip_id": cid,
            "arena_id": arena,
            "split": split,
            "floor_type": floor_type,
            "source_kind": source_kind,
            "ok": True,
            "issues": [],
        }

        if source_kind == "cached_bundle":
            cache_dir = resolve_project_path(c.get("cache_dir", ""))
            req = ("meta.json", "match.json", "calib.bvbin", "tracks.bvbin", "entities.bvbin")
            missing = [f for f in req if not (cache_dir / f).is_file()]
            if missing:
                chk["ok"] = False
                chk["issues"].append(f"Missing cache files in {cache_dir}: {missing}")
                errors.append(f"{cid}: missing cache files {missing}")
            else:
                meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
                chk["width"] = int(meta.get("w", 0))
                chk["height"] = int(meta.get("h", 0))
                chk["fps"] = round(float(meta.get("fps", 0.0)), 3)
                frames = int(meta.get("frames", 0))
                chk["duration_sec"] = round(frames / max(1e-6, float(meta.get("fps", 1.0))), 1)
        else:
            vpath = resolve_project_path(c.get("video_path", ""))
            ppath = resolve_project_path(c.get("preview_path", "")) if c.get("preview_path") else None
            if not vpath.is_file() or vpath.stat().st_size < 1_000_000:
                chk["ok"] = False
                chk["issues"].append(f"Video file missing or too small: {vpath}")
                errors.append(f"{cid}: video missing or <1MB ({vpath})")
            elif check_video_probe:
                cap = cv2.VideoCapture(str(vpath))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                dur = n / fps if fps > 0 else 0.0
                chk["width"] = w
                chk["height"] = h
                chk["fps"] = round(fps, 3)
                chk["duration_sec"] = round(dur, 1)
                chk["size_mb"] = round(vpath.stat().st_size / 1e6, 1)
                if w <= 0 or h <= 0 or fps <= 0:
                    chk["ok"] = False
                    chk["issues"].append(f"Unreadable video stream ({w}x{h} @ {fps}fps)")
                    errors.append(f"{cid}: unreadable video stream")
                if h > 720:
                    chk["ok"] = False
                    chk["issues"].append(f"Height {h}px > 720p limit")
                    errors.append(f"{cid}: height {h} > 720")
                if dur < CONTIGUOUS_CLIP_MIN_DURATION_S:
                    chk["ok"] = False
                    chk["issues"].append(f"Duration {dur:.1f}s < {CONTIGUOUS_CLIP_MIN_DURATION_S:.0f}s contiguous window floor")
                    errors.append(f"{cid}: duration {dur:.1f}s < {CONTIGUOUS_CLIP_MIN_DURATION_S:.0f}s")
            if ppath is not None and not ppath.is_file():
                warnings_list.append(f"{cid}: preview contact sheet missing ({ppath})")

        clip_checks.append(chk)

    # Check pairwise arena disjointness (both derived from clips and declared in splits)
    for s in VALID_SPLITS:
        if declared_arenas[s] and declared_arenas[s] != split_arenas[s]:
            errors.append(
                f"splits.{s}_arenas ({sorted(declared_arenas[s])}) != clip-derived arenas ({sorted(split_arenas[s])})"
            )
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        inter = split_arenas[a] & split_arenas[b]
        if inter:
            errors.append(f"ARENA LEAKAGE: {a}_arenas ∩ {b}_arenas = {sorted(inter)} (must be empty!)")

    # Verify wasdal_seg is explicitly listed under regression_only
    reg_ids = {str(r.get("clip_id", "")).lower() for r in reg_only}
    if "wasdal_seg" not in reg_ids:
        errors.append("Manifest must explicitly list 'wasdal_seg' under top-level 'regression_only'.")

    # Verify unseen test split domain coverage
    test_clips = [c for c in clips if str(c.get("split", "")).lower() == "test"]
    test_floors = {str(c.get("floor_type", "")) for c in test_clips}
    if len(split_arenas["test"]) < 4:
        warnings_list.append(f"test_arenas has {len(split_arenas['test'])} arenas (target >= 4 unseen arenas)")
    missing_floors = VALID_FLOOR_TYPES - test_floors
    if missing_floors:
        warnings_list.append(f"test_arenas missing floor_type categories: {sorted(missing_floors)}")

    # P0-2 / P0-3: Audit any exported dataset paths provided via CLI/argument or manifest `dataset_dirs`
    ds_targets: list[Path] = []
    if dataset_dirs:
        ds_targets.extend(Path(p) for p in dataset_dirs)
    for raw_ds in (data.get("dataset_dirs") or data.get("datasets") or []):
        ds_targets.append(resolve_project_path(raw_ds))
    forbidden_test = split_arenas["test"] | declared_arenas["test"]
    for ds_p in ds_targets:
        errors.extend(_audit_dataset_path_for_leaks(ds_p, forbidden_arenas=forbidden_test))

    # Disk space check
    disk_free = check_disk_free_gib(manifest_path.parent)
    if disk_free < MIN_FREE_GIB:
        errors.append(f"Disk free space {disk_free:.2f} GiB < {MIN_FREE_GIB:.0f} GiB safety floor")

    return {
        "ok": len(errors) == 0,
        "manifest": str(manifest_path),
        "errors": errors,
        "warnings": warnings_list,
        "split_arenas": {k: sorted(v) for k, v in split_arenas.items()},
        "test_floor_types": sorted(test_floors),
        "regression_only": sorted(reg_ids),
        "wasdal_seg_excluded_window": list(WASDAL_SEG_EXCLUDED_WINDOW),
        "clip_count": len(clips),
        "disk_free_gib": round(disk_free, 2),
        "clips": clip_checks,
    }


# ---------------------------------------------------------------------------
# Metric Helpers: ECE, ONNX Audits, Possessions v2 & DeadBall Check
# ---------------------------------------------------------------------------

def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over top-1 predicted probabilities."""
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if len(targets) == 0:
        return float("nan")
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    acc = (pred == targets).astype(np.float64)
    n = len(targets)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        sel = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(sel):
            ece += (float(np.sum(sel)) / n) * abs(float(np.mean(acc[sel])) - float(np.mean(conf[sel])))
    return float(ece)


def _box_iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0.0 else 0.0


def _create_ort_session(onnx_path: Path):
    """Create an ONNX Runtime session with automatic Windows CUDA12 DLL preloading."""
    try:
        import torch  # Registers cuBLAS/cuDNN DLL paths cleanly on Windows before ORT init
        _ = torch.__version__
    except Exception:
        pass
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            pass
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    avail = set(ort.get_available_providers())
    use_prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=use_prov)


def audit_ebard_on_frames(
    reader: ClipFrameReader,
    sample_frames: list[int],
    onnx_path: Path,
    gt_boxes_by_frame: dict[int, list[tuple[float, float, float, float]]] | None = None,
) -> dict[str, Any]:
    """Audit `e_bard_yolov8n.onnx` player recall and referee-suppression rate on sampled frames.

    Uses exact Pass A inference thresholds (`player cls=2 conf>=0.18`, `ref cls=3 conf>=0.24`,
    `fullgame_upgrade_v2.should_suppress_player_as_referee`, input 704x704 letterbox).
    """
    if not onnx_path.is_file():
        return {"available": False, "reason": f"ONNX not found: {onnx_path}"}
    try:
        from fullgame_upgrade_v2 import should_suppress_player_as_referee
        sess = _create_ort_session(onnx_path)
    except Exception as exc:
        return {"available": False, "reason": f"onnxruntime/helper init failed: {exc}"}
    inp_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    imgsz = int(in_shape[2]) if (len(in_shape) == 4 and isinstance(in_shape[2], int)) else 704

    raw_p_tot = 0
    kept_p_tot = 0
    ref_tot = 0
    sup_tot = 0
    frames_run = 0
    gt_matched = 0
    gt_total = 0

    for fi in sample_frames:
        bgr = reader.read_bgr(fi)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fh, fw = rgb.shape[:2]
        scale = min(imgsz / fw, imgsz / fh)
        nw, nh = int(round(fw * scale)), int(round(fh * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        pad_x = (imgsz - nw) // 2
        pad_y = (imgsz - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        out = sess.run(None, {inp_name: blob})[0][0]
        if out.shape[0] < out.shape[1]:
            out = out.T  # (N, 4 + C)

        def decode_cls(cid: int, thr: float, nms_iou: float) -> list[tuple[float, float, float, float, float]]:
            scores = out[:, 4 + cid]
            m = scores >= thr
            if not np.any(m):
                return []
            sub = out[m]
            sc = scores[m]
            cx = (sub[:, 0] - pad_x) / scale
            cy = (sub[:, 1] - pad_y) / scale
            bw = sub[:, 2] / scale
            bh = sub[:, 3] / scale
            x0 = np.clip(cx - bw * 0.5, 0.0, fw - 1.0)
            y0 = np.clip(cy - bh * 0.5, 0.0, fh - 1.0)
            bw = np.clip(bw, 1.0, fw - x0)
            bh = np.clip(bh, 1.0, fh - y0)
            keep = (bw >= 10.0) & (bh >= 20.0)
            if not np.any(keep):
                return []
            boxes = np.column_stack((x0[keep], y0[keep], bw[keep], bh[keep]))
            sc = sc[keep]
            idxs = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), thr, nms_iou)
            if len(idxs) == 0:
                return []
            return [
                (float(boxes[int(i), 0]), float(boxes[int(i), 1]), float(boxes[int(i), 2]),
                 float(boxes[int(i), 3]), float(sc[int(i)]))
                for i in np.asarray(idxs).ravel()
            ]

        players = decode_cls(2, 0.18, 0.50)
        refs = decode_cls(3, 0.24, 0.45)
        kept_p = [
            p for p in players
            if not any(should_suppress_player_as_referee(p[:4], p[4], rf[:4], rf[4]) for rf in refs)
        ]
        sup = len(players) - len(kept_p)

        frames_run += 1
        raw_p_tot += len(players)
        kept_p_tot += len(kept_p)
        ref_tot += len(refs)
        sup_tot += sup

        if gt_boxes_by_frame and fi in gt_boxes_by_frame:
            for gb in gt_boxes_by_frame[fi]:
                gt_total += 1
                if any(_box_iou_xywh(p[:4], gb) >= 0.45 for p in kept_p):
                    gt_matched += 1

    if frames_run == 0:
        return {"available": False, "reason": "No frames decoded for E-BARD audit"}

    mean_refs = ref_tot / frames_run
    sup_rate = sup_tot / max(1, raw_p_tot)
    res: dict[str, Any] = {
        "available": True,
        "frames_audited": frames_run,
        "mean_raw_players": round(raw_p_tot / frames_run, 2),
        "mean_kept_players": round(kept_p_tot / frames_run, 2),
        "mean_refs": round(mean_refs, 2),
        "ref_suppressed_total": sup_tot,
        "ref_suppression_rate": round(sup_rate, 4),
        # NBA has 3 officials; >3.8 mean refs or >15% player suppression flags dark/striped jersey false positives
        "systematic_ref_false_suppression": bool(mean_refs > 3.8 or sup_rate > 0.15),
    }
    if gt_total > 0:
        res["gt_player_recall"] = round(gt_matched / gt_total, 4)
        res["gt_player_boxes"] = gt_total
    return res


def audit_jersey_reader_on_frames(
    reader: ClipFrameReader,
    tracks_frames: dict[int, list[tuple]],
    identities: list[tuple[int, int, int, int, str]],
    sample_frames: list[int],
    onnx_path: Path,
    gt_jerseys: dict[tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    """Audit `jersey_reader_v4_t4.onnx` `hc70` rate (and precision against GT/assigned intervals).

    Uses exact `jersey_specialist_v4.build_v4_onnx_tensor()` `[1, 1, 6, 96, 96]` input contract
    and reads calibrated softmax probabilities from output `'probs'`.
    """
    if not onnx_path.is_file():
        return {"available": False, "reason": f"ONNX not found: {onnx_path}"}
    try:
        from jersey_specialist_v4 import build_v4_onnx_tensor
        from jersey_v3_model import LABELS
        sess = _create_ort_session(onnx_path)
    except Exception as exc:
        return {"available": False, "reason": f"Dependency/session init failed: {exc}"}

    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    # Build quick lookup from (tid, fi) -> assigned jersey string
    tid_intervals: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for tid, f0, f1, _, jstr in identities:
        if jstr:
            tid_intervals[tid].append((f0, f1, jstr))

    n_crops = 0
    n_hc70 = 0
    n_hc70_gt = 0
    n_hc70_gt_ok = 0
    n_hc70_agree = 0
    n_hc70_with_id = 0

    for fi in sample_frames:
        rows = tracks_frames.get(fi)
        if not rows:
            continue
        bgr = reader.read_bgr(fi)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fh, fw = rgb.shape[:2]
        for row in rows:
            tid, bx, by, bw, bh, _, _, _, _, _, _, fl = row
            if not (fl & 2) or bw < 14.0 or bh < 32.0:
                continue
            # Torso ROI: upper 15%..62% height, central 76% width
            x0 = max(0, int(round(bx + 0.12 * bw)))
            x1 = min(fw, int(round(bx + 0.88 * bw)))
            y0 = max(0, int(round(by + 0.15 * bh)))
            y1 = min(fh, int(round(by + 0.62 * bh)))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            crop = rgb[y0:y1, x0:x1]
            # [1, 1, 6, 96, 96] exact jersey_reader_v4_t4.onnx contract
            x_in = np.ascontiguousarray(build_v4_onnx_tensor([crop], invert_luma=False)[None, ...], dtype=np.float32)
            outs = sess.run(out_names, {inp_name: x_in})
            out_map = dict(zip(out_names, outs))
            probs = np.asarray(out_map.get("probs", outs[0]), dtype=np.float64).reshape(-1)
            if len(probs) != len(LABELS):
                continue
            if probs.max() > 1.001 or probs.min() < -0.001:
                z = probs - np.max(probs)
                ez = np.exp(z)
                probs = ez / np.sum(ez)
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
            n_crops += 1
            if pred_idx != 0 and conf >= 0.70:
                n_hc70 += 1
                pred_lbl = str(LABELS[pred_idx])
                if gt_jerseys and (fi, tid) in gt_jerseys:
                    n_hc70_gt += 1
                    if pred_lbl == str(gt_jerseys[(fi, tid)]):
                        n_hc70_gt_ok += 1
                for f0, f1, jstr in tid_intervals.get(tid, ()):
                    if f0 <= fi <= f1:
                        n_hc70_with_id += 1
                        if pred_lbl == jstr:
                            n_hc70_agree += 1
                        break

    res: dict[str, Any] = {
        "available": True,
        "crops_audited": n_crops,
        "hc70_count": n_hc70,
        "hc70_rate": round(n_hc70 / max(1, n_crops), 4),
        "hc70_interval_agreement": round(n_hc70_agree / max(1, n_hc70_with_id), 4) if n_hc70_with_id > 0 else None,
    }
    if n_hc70_gt > 0:
        res["hc70_prec"] = round(n_hc70_gt_ok / n_hc70_gt, 4)
        res["hc70_gt_samples"] = n_hc70_gt
    return res


def _detect_deadball_and_possessions(
    shots: list[tuple[int, int]],
    tracks_frames: dict[int, list[tuple]],
    balls: dict[int, tuple[float, float, float, float, float, int]],
    fps: float,
    court_l: float,
    q3_start_frame: int,
) -> dict[str, Any]:
    """Audit DeadBall false ball draws, ball teleports >3.5m, and possession invariants.

    Mirrors `TacticalAnalyzer.cpp` Stage 3 DeadBall stillness gating and §4.1 checks:
      - `deadball_false_draws`: frames in sustained dead-ball stoppages (`>= 2.0s` where
        median player speed `< 0.55 m/s` and no observed ball) where an estimated ball (`est != 0`) is drawn.
      - `ball_teleports_gt_3_5m`: single-step (`df <= 2`) ball court jumps exceeding `3.5 m` inside a shot.
      - `poss_gt_35s`: contiguous same-half live possession runs exceeding `35.0 s` without change/stoppage.
      - `poss_mixed` / `poss_unk` / `poss_halfcourt_mismatch`: possession quality diagnostics.
    """
    dt_nom = 1.0 / max(1.0, fps)
    dead_hold_f = max(12, int(round(2.0 * fps)))
    dead_gap_f = max(12, int(round(2.0 * fps)))
    switch_hold_f = max(3, int(round(0.45 * fps)))
    max_poss_s = 35.0

    teleports = 0
    deadball_false_draws = 0
    poss_gt_35s = 0
    poss_mixed = 0
    poss_unk = 0
    poss_half_mismatch = 0
    poss_total = 0

    half_x = court_l * 0.5
    # Pass 1: tally per-half direction votes (`half_votes`), deadball false draws, teleports,
    # and per-shot ball-frame sequences `(fi, nearest_team_or_-1, bx_m)`.
    half_votes: dict[int, Counter] = {0: Counter(), 1: Counter()}  # half_idx -> Counter[(team, side_pos_x)]
    shot_ball_seqs: list[list[tuple[int, int, float]]] = []

    for s0, e0 in shots:
        prev_ball_fi = -1
        prev_ball_xy: tuple[float, float] | None = None
        still_flags: list[bool] = []
        est_ball_flags: list[bool] = []
        seq: list[tuple[int, int, float]] = []

        prev_pos_by_tid: dict[int, tuple[int, float, float]] = {}

        for fi in range(s0, e0 + 1):
            rows = [r for r in tracks_frames.get(fi, ()) if (r[11] & 2)]
            # Median on-court player speed (m/s)
            speeds = []
            for r in rows:
                tid, cx, cy = r[0], r[7], r[8]
                if tid in prev_pos_by_tid:
                    pfi, pcx, pcy = prev_pos_by_tid[tid]
                    df = fi - pfi
                    if 1 <= df <= max(2, int(round(0.25 * fps))):
                        speeds.append(math.hypot(cx - pcx, cy - pcy) / (df * dt_nom))
                prev_pos_by_tid[tid] = (fi, cx, cy)
            med_pspd = float(np.median(speeds)) if speeds else 0.0

            b = balls.get(fi)
            if b is not None:
                bx, by, _, _, _, est = b
                if prev_ball_xy is not None and 1 <= (fi - prev_ball_fi) <= 2:
                    jump = math.hypot(bx - prev_ball_xy[0], by - prev_ball_xy[1])
                    if jump > 3.5:
                        teleports += 1
                prev_ball_fi = fi
                prev_ball_xy = (bx, by)

                # Nearest on-court player to ball for possession/direction inference
                best_d = 999.0
                best_tm = -1
                for r in rows:
                    d = math.hypot(r[7] - bx, r[8] - by)
                    if d < best_d:
                        best_d = d
                        best_tm = r[10]
                side = 1 if bx >= half_x else 0
                if best_tm in (TEAM_A_ID, TEAM_B_ID) and best_d <= 2.2:
                    h_idx = 1 if (q3_start_frame > 0 and fi >= q3_start_frame) else 0
                    half_votes[h_idx][(best_tm, side)] += 1
                    seq.append((fi, best_tm, float(bx)))
                else:
                    seq.append((fi, -1, float(bx)))
                is_still = (len(rows) >= 6 and med_pspd < 0.55 and est != 0)
                still_flags.append(is_still)
                est_ball_flags.append(est != 0)
            else:
                still_flags.append(len(rows) >= 6 and med_pspd < 0.55)
                est_ball_flags.append(False)

        # Count sustained dead-ball runs (>= dead_hold_f) where an estimated ball is drawn
        run = 0
        for idx, is_st in enumerate(still_flags):
            if is_st:
                run += 1
            else:
                if run >= dead_hold_f:
                    deadball_false_draws += sum(1 for k in range(idx - run, idx) if est_ball_flags[k])
                run = 0
        if run >= dead_hold_f:
            deadball_false_draws += sum(1 for k in range(len(still_flags) - run, len(still_flags)) if est_ball_flags[k])

        if seq:
            shot_ball_seqs.append(seq)

    # Finalize per-half direction lock from complete Pass-1 votes
    half_a_pos: dict[int, bool | None] = {}
    dir_lock: dict[str, Any] = {}
    for h_idx, label in ((0, "H1"), (1, "H2")):
        v = half_votes[h_idx]
        tot_v = int(sum(v.values()))
        if tot_v > 0:
            a_pos = (v[(TEAM_A_ID, 1)] + v[(TEAM_B_ID, 0)]) >= (v[(TEAM_A_ID, 0)] + v[(TEAM_B_ID, 1)])
            half_a_pos[h_idx] = bool(a_pos)
            dir_lock[label] = {"teamA_attacks_pos_x": bool(a_pos), "votes": tot_v}
        else:
            half_a_pos[h_idx] = None

    # Pass 2: segment possessions by team change (debounced) / shot boundary / ball-absence gap
    # (NEVER by midline flip!) and evaluate poss_mixed, poss_unk, and poss_half_mismatch accurately.
    def _eval_segment(seg: list[tuple[int, int, float]]) -> None:
        nonlocal poss_total, poss_gt_35s, poss_mixed, poss_unk, poss_half_mismatch
        if not seg:
            return
        dur_s = (seg[-1][0] - seg[0][0]) * dt_nom
        if dur_s < 2.5:
            return
        poss_total += 1
        if dur_s > max_poss_s:
            poss_gt_35s += 1

        seg_teams: Counter = Counter()
        seg_bxs: list[float] = []
        has_deep_l = False
        has_deep_r = False
        for _, tm, bx in seg:
            seg_bxs.append(bx)
            if bx < 0.35 * court_l:
                has_deep_l = True
            elif bx > 0.65 * court_l:
                has_deep_r = True
            if tm in (TEAM_A_ID, TEAM_B_ID):
                seg_teams[tm] += 1

        tot_tm = seg_teams[TEAM_A_ID] + seg_teams[TEAM_B_ID]
        min_tm = min(seg_teams[TEAM_A_ID], seg_teams[TEAM_B_ID])
        mixed_teams = (tot_tm > 0 and min_tm >= 3 and (min_tm / tot_tm) >= 0.25)
        if (has_deep_l and has_deep_r) or mixed_teams:
            poss_mixed += 1

        if tot_tm == 0:
            poss_unk += 1
            return

        seg_mid_fi = (seg[0][0] + seg[-1][0]) // 2
        h_idx = 1 if (q3_start_frame > 0 and seg_mid_fi >= q3_start_frame) else 0
        a_pos = half_a_pos.get(h_idx)
        if a_pos is not None:
            dom_tm = TEAM_A_ID if seg_teams[TEAM_A_ID] >= seg_teams[TEAM_B_ID] else TEAM_B_ID
            expected_pos_x = a_pos if dom_tm == TEAM_A_ID else (not a_pos)
            actual_pos_x = bool(float(np.median(seg_bxs)) >= half_x)
            if actual_pos_x != expected_pos_x:
                poss_half_mismatch += 1

    for seq in shot_ball_seqs:
        seg: list[tuple[int, int, float]] = []
        cur_team = -1
        pending_team = -1
        pending_count = 0
        pending_start_idx = -1

        for fi, tm, bx in seq:
            # Break segment on large missing-ball gap (stoppage / dead-ball break)
            if seg and (fi - seg[-1][0]) > dead_gap_f:
                _eval_segment(seg)
                seg = []
                cur_team = -1
                pending_team = -1
                pending_count = 0
                pending_start_idx = -1

            if tm in (TEAM_A_ID, TEAM_B_ID):
                if cur_team == -1:
                    # If an unknown prefix already ran >= 2.5s, close it as an unknown segment before starting team seg
                    if seg and (fi - seg[0][0]) * dt_nom >= 2.5:
                        _eval_segment(seg)
                        seg = []
                    cur_team = tm
                    pending_team = -1
                    pending_count = 0
                    pending_start_idx = -1
                    seg.append((fi, tm, bx))
                elif tm == cur_team:
                    pending_team = -1
                    pending_count = 0
                    pending_start_idx = -1
                    seg.append((fi, tm, bx))
                else:
                    if pending_team != tm:
                        pending_team = tm
                        pending_count = 1
                        pending_start_idx = len(seg)
                    else:
                        pending_count += 1
                    seg.append((fi, tm, bx))
                    if pending_count >= switch_hold_f:
                        _eval_segment(seg[:pending_start_idx])
                        seg = seg[pending_start_idx:]
                        cur_team = tm
                        pending_team = -1
                        pending_count = 0
                        pending_start_idx = -1
            else:
                seg.append((fi, tm, bx))

        _eval_segment(seg)

    return {
        "ball_teleports_gt_3_5m": int(teleports),
        "deadball_false_draws": int(deadball_false_draws),
        "possessions_analyzed": int(poss_total),
        "poss_gt_35s": int(poss_gt_35s),
        "poss_mixed": int(poss_mixed),
        "poss_unk": int(poss_unk),
        "poss_halfcourt_mismatch": int(poss_half_mismatch),
        "direction_lock": dir_lock,
    }


def _check_polarity_via_rosters(
    team_a: str,
    team_b: str,
    identities: list[tuple[int, int, int, int, str]],
    game_date: str | None = None,
) -> dict[str, Any]:
    """Cross-check whether recognized jersey numbers align with `(teamA, teamB)` or look inverted."""
    try:
        from nba_rosters import get_soft_roster_prior
    except Exception:
        return {"checked": False, "reason": "nba_rosters import failed"}

    p_a = get_soft_roster_prior(team_a, mode="auto", project_root=PROJECT, game_date=game_date)
    p_b = get_soft_roster_prior(team_b, mode="auto", project_root=PROJECT, game_date=game_date)
    if not p_a or not p_b:
        return {"checked": False, "reason": f"Missing roster prior for ({team_a}, {team_b})"}

    j_by_tm: dict[int, set[str]] = {TEAM_A_ID: set(), TEAM_B_ID: set()}
    for _, _, _, tm, jstr in identities:
        if tm in (TEAM_A_ID, TEAM_B_ID) and jstr:
            j_by_tm[tm].add(jstr)

    if len(j_by_tm[TEAM_A_ID]) + len(j_by_tm[TEAM_B_ID]) < 4:
        return {"checked": False, "reason": "Too few distinct jersey identities (<4) for roster polarity test"}

    direct_hits = len(j_by_tm[TEAM_A_ID] & p_a) + len(j_by_tm[TEAM_B_ID] & p_b)
    swapped_hits = len(j_by_tm[TEAM_A_ID] & p_b) + len(j_by_tm[TEAM_B_ID] & p_a)
    inverted = swapped_hits > direct_hits + 1
    return {
        "checked": True,
        "teamA": team_a,
        "teamB": team_b,
        "distinct_jerseys_A": len(j_by_tm[TEAM_A_ID]),
        "distinct_jerseys_B": len(j_by_tm[TEAM_B_ID]),
        "direct_roster_hits": int(direct_hits),
        "swapped_roster_hits": int(swapped_hits),
        "polarity_inverted": bool(inverted),
    }


# ---------------------------------------------------------------------------
# Subcommand 2: eval-clip
# ---------------------------------------------------------------------------

def eval_clip(
    clip_dir: Path,
    floor_type: str = "regular_wood",
    gt_dir: Path | None = None,
    game_date: str | None = None,
    audit_ebard: bool = False,
    audit_jersey: bool = False,
    ebard_onnx: Path | None = None,
    jersey_onnx: Path | None = None,
    audit_samples: int = 24,
) -> dict[str, Any]:
    """Evaluate a single ClipBundle against all Phase 4.1 generalization gates.

    Inputs:
        clip_dir: directory containing `meta.json`, `match.json`, `calib.bvbin`,
                  `tracks.bvbin`, `entities.bvbin` (and optional `ball3d.bvbin`).
        floor_type: one of `regular_wood`, `dark_paint`, `warm_floor`, `nba_cup_colored`.
        gt_dir: optional directory holding independent manual GT JSON (`<clip_id>.json` or
                `<clip_id>/gt.json`) for `PCK@8px`, `reproj_p50_px`, cutaway leak, and `hc70`.
        game_date: optional `YYYY-MM-DD` date string for era-specific roster polarity check.
        audit_ebard: if `True`, run `e_bard_yolov8n.onnx` ref-suppression audit on sampled frames.
        audit_jersey: if `True`, run `jersey_reader_v4_t4.onnx` `hc70` audit on sampled frames.
    Returns:
        Structured evaluation report dict with raw metrics and pass/fail/skip gate verdicts.
    """
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    match = json.loads((clip_dir / "match.json").read_text(encoding="utf-8"))
    clip_id = str(match.get("clipId", clip_dir.name))
    spec = load_court_spec(str(match.get("courtSpec", "courts/nba.json")))
    court_l, court_w = spec["length"], spec["width"]
    court_verts = nba_court_vertices(spec)

    fw = int(meta.get("w", match.get("w", 1280)))
    fh = int(meta.get("h", match.get("h", 720)))
    fps = float(meta.get("fps", match.get("fps", 59.94006)))
    total_frames = int(meta.get("frames", match.get("totalFrames", 0)))
    duration_sec = float(match.get("durationSec", total_frames / max(1e-6, fps)))
    is_fullgame = duration_sec >= FULLGAME_MIN_DURATION_S
    shots = [(int(s[0]), int(s[1])) for s in match.get("shots", [])]
    q3_start = int(match.get("q3StartFrame", -1))
    team_a = str(match.get("teamA", "HOME"))
    team_b = str(match.get("teamB", "AWAY"))

    calib = load_calib_bvbin(clip_dir / "calib.bvbin")
    tracks = load_tracks_bvbin(clip_dir / "tracks.bvbin")
    b3d_path = clip_dir / "ball3d.bvbin"
    entities = load_entities_bvbin(clip_dir / "entities.bvbin", b3d_path if b3d_path.is_file() else None)

    trusted_h = calib["trusted_h"]
    tracks_frames = tracks["frames"]
    identities = entities["identities"]
    balls = entities["balls"]

    # Build set of all frames inside cleaned broadcast shots
    shot_frame_list: list[int] = []
    for s0, e0 in shots:
        shot_frame_list.extend(range(s0, e0 + 1))
    shot_frame_set = set(shot_frame_list)
    n_shot_frames = len(shot_frame_set)

    # --- A. Court Calibration ---
    n_trusted = len(trusted_h)
    n_cpp_pass = 0
    rms_vals: list[float] = []
    for fi, (H, rms) in trusted_h.items():
        if cpp_check_calib_h(H, fw, fh, court_l, court_w, max_scale_mult=8.0):
            n_cpp_pass += 1
        if math.isfinite(rms) and rms > 0:
            rms_vals.append(rms)
    cpp_pass_rate = (n_cpp_pass / n_trusted) if n_trusted > 0 else 0.0
    trusted_in_shots = sum(1 for fi in shot_frame_set if fi in trusted_h)
    calib_shot_cov = trusted_in_shots / max(1, n_shot_frames)

    # --- Optional Independent Manual GT Loading ---
    gt_data: dict[str, Any] | None = None
    if gt_dir is not None:
        for cand in (
            gt_dir / f"{clip_id}.json",
            gt_dir / f"{clip_id}_gt.json",
            gt_dir / clip_id / "gt.json",
        ):
            if cand.is_file():
                gt_data = json.loads(cand.read_text(encoding="utf-8"))
                break

    pck_8px: float | None = None
    pck_4px: float | None = None
    pck_8px_896: float | None = None
    pck_4px_896: float | None = None
    reproj_p50: float | None = None
    reproj_p90: float | None = None
    reproj_p50_896: float | None = None
    cutaway_leak_rate: float | None = None
    gt_live_trusted_rate: float | None = None
    n_gt_frames = 0
    n_gt_live_trusted = 0
    n_gt_kps = 0
    gt_boxes_by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
    gt_jerseys: dict[tuple[int, int], str] = {}
    gt_polarity_ok: bool | None = None

    if gt_data is not None:
        if "team_polarity_ok" in gt_data and gt_data["team_polarity_ok"] is not None:
            gt_polarity_ok = bool(gt_data["team_polarity_ok"])
        kp_errs: list[float] = []
        kp_errs_896: list[float] = []
        r_896 = min(896.0 / max(1.0, float(fw)), 512.0 / max(1.0, float(fh)))
        gt_cut_total = 0
        gt_cut_leaked = 0
        for rec in gt_data.get("frames", []):
            # P1-16: Skip explicitly unverified GT entries
            if rec.get("gt_verified") is False:
                continue
            fi = int(rec["frame"])
            is_bc = rec.get("is_broadcast")
            if is_bc is None:
                is_bc = rec.get("is_live")
            if is_bc is False:
                gt_cut_total += 1
                if fi in trusted_h:
                    gt_cut_leaked += 1
                continue
            if is_bc is True:
                n_gt_frames += 1
                if fi in trusted_h:
                    n_gt_live_trusted += 1
            kps = rec.get("keypoints", [])
            if kps and fi in trusted_h:
                H = trusted_h[fi][0]
                for kp in kps:
                    if "court_x_m" in kp and "court_y_m" in kp:
                        cm = np.array([[float(kp["court_x_m"]), float(kp["court_y_m"])]], dtype=np.float64)
                    elif "kp_idx" in kp:
                        idx = int(kp["kp_idx"])
                        if not (0 <= idx < len(court_verts)):
                            continue
                        cm = court_verts[idx:idx + 1]
                    else:
                        continue
                    proj = project_court_to_image(cm, H)[0]
                    if np.all(np.isfinite(proj)):
                        err = float(math.hypot(proj[0] - float(kp["x_px"]), proj[1] - float(kp["y_px"])))
                        kp_errs.append(err)
                        kp_errs_896.append(err * r_896)
            if rec.get("player_boxes"):
                gt_boxes_by_frame[fi] = [tuple(float(v) for v in b[:4]) for b in rec["player_boxes"]]
            for jrec in rec.get("jersey_samples", []):
                if "tid" in jrec and "jersey" in jrec and str(jrec["jersey"]).strip():
                    gt_jerseys[(fi, int(jrec["tid"]))] = str(jrec["jersey"]).strip()

        if n_gt_frames > 0:
            gt_live_trusted_rate = float(n_gt_live_trusted / n_gt_frames)
        if kp_errs:
            arr_e = np.asarray(kp_errs, dtype=np.float64)
            arr_e896 = np.asarray(kp_errs_896, dtype=np.float64)
            n_gt_kps = len(kp_errs)
            pck_8px = float(np.mean(arr_e <= 8.0))
            pck_4px = float(np.mean(arr_e <= 4.0))
            reproj_p50 = float(np.median(arr_e))
            reproj_p90 = float(np.percentile(arr_e, 90))
            pck_8px_896 = float(np.mean(arr_e896 <= 8.0))
            pck_4px_896 = float(np.mean(arr_e896 <= 4.0))
            reproj_p50_896 = float(np.median(arr_e896))
        if gt_cut_total > 0:
            cutaway_leak_rate = float(gt_cut_leaked / gt_cut_total)

    # --- B. Player Detection, Kinematics & Team Polarity ---
    dt_nom = 1.0 / max(1.0, fps)
    on_counts: list[int] = []
    team_a_counts: list[int] = []
    team_b_counts: list[int] = []
    speeds_mps: list[float] = []
    max_speed_mps = 0.0

    for s0, e0 in shots:
        prev_xy: dict[int, tuple[int, float, float]] = {}
        for fi in range(s0, e0 + 1):
            if fi not in trusted_h:
                continue
            rows = [r for r in tracks_frames.get(fi, ()) if (r[11] & 2)]
            na = sum(1 for r in rows if r[10] == TEAM_A_ID)
            nb = sum(1 for r in rows if r[10] == TEAM_B_ID)
            on_counts.append(na + nb)
            team_a_counts.append(na)
            team_b_counts.append(nb)
            for r in rows:
                tid, cx, cy = r[0], r[7], r[8]
                if tid in prev_xy:
                    pfi, pcx, pcy = prev_xy[tid]
                    df = fi - pfi
                    if df == 1:
                        spd = math.hypot(cx - pcx, cy - pcy) / dt_nom
                        speeds_mps.append(spd)
                        if spd > max_speed_mps:
                            max_speed_mps = spd
                prev_xy[tid] = (fi, cx, cy)

    mean_on = float(np.mean(on_counts)) if on_counts else 0.0
    mean_a = float(np.mean(team_a_counts)) if team_a_counts else 0.0
    mean_b = float(np.mean(team_b_counts)) if team_b_counts else 0.0
    pct_eq10 = float(np.mean(np.asarray(on_counts) == 10)) if on_counts else 0.0
    pct_ge8 = float(np.mean(np.asarray(on_counts) >= 8)) if on_counts else 0.0
    spd_arr = np.asarray(speeds_mps, dtype=np.float64) if speeds_mps else np.zeros(0)
    spd_p99 = float(np.percentile(spd_arr, 99)) if len(spd_arr) else 0.0
    spd_gt_11_5 = float(np.mean(spd_arr > 11.5)) if len(spd_arr) else 0.0

    polarity_info = _check_polarity_via_rosters(team_a, team_b, identities, game_date=game_date)
    polarity_inverted: bool | None = None
    if gt_polarity_ok is not None:
        polarity_inverted = not gt_polarity_ok
    elif polarity_info.get("checked"):
        polarity_inverted = bool(polarity_info["polarity_inverted"])

    # --- C. Jersey Identity Conflicts & Coverage ---
    tid_to_ints: dict[int, list[tuple[int, int, int, str]]] = defaultdict(list)
    for tid, f0, f1, tm, jstr in identities:
        if jstr:
            tid_to_ints[tid].append((f0, f1, tm, jstr))

    dup_conflict_frames = 0
    total_player_frames = 0
    assigned_player_frames = 0
    for fi in shot_frame_list:
        if fi not in trusted_h:
            continue
        rows = [r for r in tracks_frames.get(fi, ()) if (r[11] & 2)]
        seen_tj: set[tuple[int, str]] = set()
        frame_conflict = False
        for r in rows:
            total_player_frames += 1
            tid = r[0]
            tm_trk = r[10]
            j_assigned = ""
            tm_use = tm_trk
            for f0, f1, tm_i, jstr in tid_to_ints.get(tid, ()):
                if f0 <= fi <= f1:
                    j_assigned = jstr
                    tm_use = tm_i
                    break
            if j_assigned:
                assigned_player_frames += 1
                key = (tm_use, j_assigned)
                if key in seen_tj:
                    frame_conflict = True
                seen_tj.add(key)
        if frame_conflict:
            dup_conflict_frames += 1

    jersey_frame_cov = assigned_player_frames / max(1, total_player_frames)

    # --- D. 3D Basketball + Layer-1 Completion ---
    live_ball_frames = 0
    live_ball_obs = 0
    live_ball_est = 0
    for fi in shot_frame_set:
        if fi not in trusted_h:
            continue
        b = balls.get(fi)
        if b is not None:
            live_ball_frames += 1
            if b[5] == 0:
                live_ball_obs += 1
            else:
                live_ball_est += 1
    ball_live_cov = live_ball_frames / max(1, trusted_in_shots)
    ball_obs_cov = live_ball_obs / max(1, trusted_in_shots)

    dyn = _detect_deadball_and_possessions(shots, tracks_frames, balls, fps, court_l, q3_start)

    # Optional sidecar model eval JSONs (WASB-3F / ball_handler_v2) if present
    wasb_eval: dict[str, Any] = {}
    bh_eval: dict[str, Any] = {}
    for base in (clip_dir, clip_dir / "work"):
        wp = base / "ball_wasb3f_eval.json"
        if wp.is_file() and not wasb_eval:
            wasb_eval = json.loads(wp.read_text(encoding="utf-8"))
        bp = base / "ball_handler_eval.json"
        if bp.is_file() and not bh_eval:
            bh_eval = json.loads(bp.read_text(encoding="utf-8"))

    # --- Optional ONNX Audits (E-BARD ref suppression & Jersey hc70) ---
    ebard_res: dict[str, Any] = {"available": False, "reason": "Not requested (pass --audit-ebard)"}
    jersey_res: dict[str, Any] = {"available": False, "reason": "Not requested (pass --audit-jersey)"}
    if audit_ebard or audit_jersey:
        sorted_live = sorted(fi for fi in shot_frame_set if fi in trusted_h)
        if sorted_live:
            idxs = np.linspace(0, len(sorted_live) - 1, min(audit_samples, len(sorted_live))).astype(int)
            sample_fis = [sorted_live[int(i)] for i in idxs]
            reader = ClipFrameReader(clip_dir)
            try:
                if audit_ebard:
                    ep = ebard_onnx or (PROJECT / "bin" / "data" / "models" / "e_bard_yolov8n.onnx")
                    ebard_res = audit_ebard_on_frames(reader, sample_fis, ep, gt_boxes_by_frame or None)
                if audit_jersey:
                    jp = jersey_onnx or (PROJECT / "bin" / "data" / "models" / "jersey_reader_v4_t4.onnx")
                    jersey_res = audit_jersey_reader_on_frames(
                        reader, tracks_frames, identities, sample_fis, jp, gt_jerseys or None
                    )
            finally:
                reader.close()

    # --- E. Halftime q3StartFrame Sanity (aligned with FULLGAME_MIN_DURATION_S = 2400s) ---
    if duration_sec < FULLGAME_MIN_DURATION_S:
        q3_ok = (q3_start == -1)
    else:
        q3_ok = (q3_start > 0 and 0.30 * total_frames <= q3_start <= 0.70 * total_frames)

    # --- Assemble §4.1 Hard Gates ---
    is_cup = (floor_type == "nba_cup_colored")
    pck_thr = 0.85 if is_cup else 0.88
    p50_thr = 5.5 if is_cup else 4.5
    jersey_cov_thr = 0.90 if is_fullgame else 0.82
    ball_cov_thr = 0.90 if is_fullgame else 0.82

    def gate(val: Any, passed: bool | None, target: str, required: bool = True) -> dict[str, Any]:
        status = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        return {"value": val, "target": target, "status": status, "required": bool(required)}

    gates = {
        "calib_cpp_checkCalibH": gate(round(cpp_pass_rate * 100.0, 2), abs(cpp_pass_rate - 1.0) < 1e-9 and n_trusted > 0, "== 100.0%"),
        "gt_live_trusted_rate": gate(
            round(gt_live_trusted_rate * 100.0, 2) if gt_live_trusted_rate is not None else None,
            (gt_live_trusted_rate >= GT_LIVE_TRUSTED_RATE_MIN) if gt_live_trusted_rate is not None else None,
            f">= {GT_LIVE_TRUSTED_RATE_MIN * 100:.0f}%",
        ),
        "calib_pck_8px": gate(round(pck_8px * 100.0, 2) if pck_8px is not None else None, (pck_8px >= pck_thr) if pck_8px is not None else None, f">= {pck_thr*100:.0f}%"),
        "calib_pck_8px_896": gate(
            round(pck_8px_896 * 100.0, 2) if pck_8px_896 is not None else None,
            (pck_8px_896 >= pck_thr) if pck_8px_896 is not None else None,
            f">= {pck_thr*100:.0f}%",
            required=False,
        ),
        "calib_reproj_p50_px": gate(round(reproj_p50, 2) if reproj_p50 is not None else None, (reproj_p50 <= p50_thr) if reproj_p50 is not None else None, f"<= {p50_thr:.1f} px"),
        "calib_cutaway_leak": gate(round(cutaway_leak_rate * 100.0, 2) if cutaway_leak_rate is not None else None, (cutaway_leak_rate <= 0.005) if cutaway_leak_rate is not None else None, "<= 0.5%"),
        "players_mean_on": gate(round(mean_on, 2), mean_on >= 8.5, ">= 8.5"),
        "players_max_speed_mps": gate(round(max_speed_mps, 2), max_speed_mps <= 11.5, "<= 11.5 m/s"),
        "players_polarity_ok": gate(None if polarity_inverted is None else (not polarity_inverted), (not polarity_inverted) if polarity_inverted is not None else None, "100% correct"),
        "jersey_dup_conflicts": gate(dup_conflict_frames, dup_conflict_frames == 0, "== 0"),
        "jersey_coverage": gate(round(jersey_frame_cov * 100.0, 2), jersey_frame_cov >= jersey_cov_thr, f">= {jersey_cov_thr*100:.0f}%"),
        "jersey_hc70_prec": gate(
            round(jersey_res["hc70_prec"] * 100.0, 2) if "hc70_prec" in jersey_res else None,
            (jersey_res["hc70_prec"] >= 0.92) if "hc70_prec" in jersey_res else None,
            ">= 92%",
            required=False,
        ),
        "ball_live_coverage": gate(round(ball_live_cov * 100.0, 2), ball_live_cov >= ball_cov_thr, f">= {ball_cov_thr*100:.0f}%"),
        "ball_obs_coverage": gate(round(ball_obs_cov * 100.0, 2), ball_obs_cov >= BALL_OBS_COV_MIN, f">= {BALL_OBS_COV_MIN*100:.0f}%"),
        "ball_deadball_false_draws": gate(dyn["deadball_false_draws"], dyn["deadball_false_draws"] == 0, "== 0"),
        "ball_teleports_gt_3_5m": gate(dyn["ball_teleports_gt_3_5m"], dyn["ball_teleports_gt_3_5m"] == 0, "== 0"),
        "ball_wasb_f1": gate(wasb_eval.get("f1"), (float(wasb_eval["f1"]) >= 0.88) if "f1" in wasb_eval else None, ">= 0.88", required=False),
        "ball_hard_fp_fpr": gate(
            round(float(wasb_eval["hard_fp_fpr"]) * 100.0, 2) if "hard_fp_fpr" in wasb_eval else None,
            (float(wasb_eval["hard_fp_fpr"]) <= 0.05) if "hard_fp_fpr" in wasb_eval else None,
            "<= 5.0%",
            required=False,
        ),
        "ball_handler_sm1s_ece": gate(
            bh_eval.get("sm1s_ece"),
            (float(bh_eval["sm1s_ece"]) <= 0.06) if "sm1s_ece" in bh_eval else None,
            "<= 0.06",
            required=False,
        ),
        "poss_gt_35s": gate(dyn["poss_gt_35s"], dyn["poss_gt_35s"] == 0, "== 0"),
        "poss_mixed": gate(dyn["poss_mixed"], dyn["poss_mixed"] == 0, "== 0"),
        "poss_unk": gate(dyn["poss_unk"], dyn["poss_unk"] == 0, "== 0"),
        "poss_halfcourt_mismatch": gate(dyn["poss_halfcourt_mismatch"], dyn["poss_halfcourt_mismatch"] == 0, "== 0"),
        "halftime_q3_rule": gate(q3_start, q3_ok, "== -1 (clip) / valid halftime (full)"),
    }

    n_fail = sum(1 for g in gates.values() if g["status"] == "FAIL")
    n_pass = sum(1 for g in gates.values() if g["status"] == "PASS")
    n_skip = sum(1 for g in gates.values() if g["status"] == "SKIP")
    n_req_skip = sum(1 for g in gates.values() if g["status"] == "SKIP" and g.get("required", True))
    clip_status = "FAIL" if n_fail > 0 else ("INCOMPLETE" if n_req_skip > 0 else "PASS")

    return {
        "clip_id": clip_id,
        "clip_dir": str(clip_dir),
        "floor_type": floor_type,
        "resolution": [fw, fh],
        "fps": round(fps, 3),
        "duration_sec": round(duration_sec, 1),
        "is_fullgame": is_fullgame,
        "shots_count": len(shots),
        "teamA": team_a,
        "teamB": team_b,
        "q3StartFrame": q3_start,
        "calibration": {
            "trusted_frames": n_trusted,
            "cpp_pass_frames": n_cpp_pass,
            "cpp_pass_rate": round(cpp_pass_rate, 6),
            "shot_coverage": round(calib_shot_cov, 4),
            "rms_p50_px": round(float(np.median(rms_vals)), 2) if rms_vals else None,
            "rms_p95_px": round(float(np.percentile(rms_vals, 95)), 2) if rms_vals else None,
            "gt_frames": n_gt_frames,
            "gt_live_trusted_frames": n_gt_live_trusted,
            "gt_live_trusted_rate": round(gt_live_trusted_rate, 4) if gt_live_trusted_rate is not None else None,
            "gt_kps": n_gt_kps,
            "pck_8px": round(pck_8px, 4) if pck_8px is not None else None,
            "pck_4px": round(pck_4px, 4) if pck_4px is not None else None,
            "pck_8px_896": round(pck_8px_896, 4) if pck_8px_896 is not None else None,
            "pck_4px_896": round(pck_4px_896, 4) if pck_4px_896 is not None else None,
            "reproj_p50_px": round(reproj_p50, 2) if reproj_p50 is not None else None,
            "reproj_p90_px": round(reproj_p90, 2) if reproj_p90 is not None else None,
            "reproj_p50_896_px": round(reproj_p50_896, 2) if reproj_p50_896 is not None else None,
            "cutaway_leak_rate": round(cutaway_leak_rate, 4) if cutaway_leak_rate is not None else None,
        },
        "players": {
            "mean_on": round(mean_on, 2),
            "mean_teamA": round(mean_a, 2),
            "mean_teamB": round(mean_b, 2),
            "pct_eq10": round(pct_eq10, 4),
            "pct_ge8": round(pct_ge8, 4),
            "max_speed_mps": round(max_speed_mps, 2),
            "p99_speed_mps": round(spd_p99, 2),
            "frac_gt_11_5_mps": round(spd_gt_11_5, 5),
            "polarity": polarity_info,
            "ebard_audit": ebard_res,
        },
        "jerseys": {
            "intervals_count": len(identities),
            "dup_conflict_frames": dup_conflict_frames,
            "frame_coverage": round(jersey_frame_cov, 4),
            "reader_audit": jersey_res,
        },
        "ball": {
            "source": entities["ball_source"],
            "live_coverage": round(ball_live_cov, 4),
            "obs_coverage": round(ball_obs_cov, 4),
            "ball_obs_coverage": round(ball_obs_cov, 4),
            "live_obs_frames": live_ball_obs,
            "live_est_frames": live_ball_est,
            "deadball_false_draws": dyn["deadball_false_draws"],
            "teleports_gt_3_5m": dyn["ball_teleports_gt_3_5m"],
            "wasb_eval": wasb_eval,
            "handler_eval": bh_eval,
        },
        "possessions": {
            "analyzed": dyn["possessions_analyzed"],
            "gt_35s": dyn["poss_gt_35s"],
            "mixed": dyn["poss_mixed"],
            "unk": dyn["poss_unk"],
            "halfcourt_mismatch": dyn["poss_halfcourt_mismatch"],
            "direction_lock": dyn["direction_lock"],
        },
        "gates": gates,
        "summary": {
            "status": clip_status,
            "pass": n_pass,
            "fail": n_fail,
            "skip": n_skip,
            "required_skip": n_req_skip,
        },
    }


def render_suite_markdown(suite: dict[str, Any]) -> str:
    """Render a crisp §4.1 Pass/Fail Markdown gate table from an `eval-suite` report dict."""
    lines = [
        f"# NBA 2025 Multi-Arena Benchmark Report (`split={suite['split']}`)",
        "",
        f"- Manifest: `{suite['manifest']}`",
        f"- Evaluated ClipBundles: `{suite['evaluated']}` / `{suite['total_clips']}` (pending cache: `{suite['pending_cache']}`)",
        f"- Overall Status: **`{suite['status']}`** (pass={suite['totals']['pass']}, fail={suite['totals']['fail']}, skip={suite['totals']['skip']})",
        "",
        "## Per-Arena Gate Matrix (§4.1)",
        "",
        "| Clip ID | Arena | Floor Type | cppH | PCK@8px | p50(px) | mean_on | maxSpd | Polarity | DupJ | J-Cov | BallCov | DeadBall | TP>3.5m | Poss>35s | Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in suite["results"]:
        if item.get("status") == "PENDING_CACHE":
            lines.append(
                f"| `{item['clip_id']}` | `{item['arena_id']}` | `{item['floor_type']}` | — | — | — | — | — | — | — | — | — | — | — | — | PENDING |"
            )
            continue
        g = item["gates"]
        def fmt_g(k: str, suffix: str = "") -> str:
            v = g[k]["value"]
            st = g[k]["status"]
            if v is None:
                return "SKIP"
            mark = "✅" if st == "PASS" else ("❌" if st == "FAIL" else "⚪")
            return f"{mark} {v}{suffix}"

        lines.append(
            f"| `{item['clip_id']}` | `{item['arena_id']}` | `{item['floor_type']}` | "
            f"{fmt_g('calib_cpp_checkCalibH', '%')} | {fmt_g('calib_pck_8px', '%')} | {fmt_g('calib_reproj_p50_px')} | "
            f"{fmt_g('players_mean_on')} | {fmt_g('players_max_speed_mps')} | {fmt_g('players_polarity_ok')} | "
            f"{fmt_g('jersey_dup_conflicts')} | {fmt_g('jersey_coverage', '%')} | {fmt_g('ball_live_coverage', '%')} | "
            f"{fmt_g('ball_deadball_false_draws')} | {fmt_g('ball_teleports_gt_3_5m')} | {fmt_g('poss_gt_35s')} | "
            f"**{item['summary']['status']}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand 3: eval-suite
# ---------------------------------------------------------------------------

def eval_suite(
    manifest_path: Path,
    split: str = "test",
    cache_root: Path | None = None,
    gt_dir: Path | None = None,
    audit_ebard: bool = False,
    audit_jersey: bool = False,
) -> dict[str, Any]:
    """Evaluate all clips in a manifest split against §4.1 gates."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache_base = cache_root or (PROJECT / "bin" / "data" / "cache")
    clips = data.get("clips", [])
    if split != "all":
        clips = [c for c in clips if str(c.get("split", "")).lower() == split.lower()]

    results: list[dict[str, Any]] = []
    tot_pass = tot_fail = tot_skip = tot_req_skip = pending = evaluated = 0

    for c in clips:
        cid = str(c["clip_id"])
        arena = str(c["arena_id"])
        floor_type = str(c.get("floor_type", "regular_wood"))
        game_date = c.get("game_date")

        cdir = resolve_project_path(c["cache_dir"]) if c.get("cache_dir") else (cache_base / cid)
        req_ok = all((cdir / fn).is_file() for fn in ("meta.json", "match.json", "calib.bvbin", "tracks.bvbin", "entities.bvbin"))
        if not req_ok:
            pending += 1
            results.append({
                "clip_id": cid,
                "arena_id": arena,
                "floor_type": floor_type,
                "cache_dir": str(cdir),
                "status": "PENDING_CACHE",
            })
            continue

        rep = eval_clip(
            clip_dir=cdir,
            floor_type=floor_type,
            gt_dir=gt_dir,
            game_date=game_date,
            audit_ebard=audit_ebard,
            audit_jersey=audit_jersey,
        )
        rep["arena_id"] = arena
        evaluated += 1
        tot_pass += rep["summary"]["pass"]
        tot_fail += rep["summary"]["fail"]
        tot_skip += rep["summary"]["skip"]
        tot_req_skip += rep["summary"].get("required_skip", 0)
        results.append(rep)

    if tot_fail > 0:
        status = "FAIL"
    elif pending > 0 or evaluated == 0 or tot_req_skip > 0:
        status = "INCOMPLETE"
    else:
        status = "PASS"
    return {
        "manifest": str(manifest_path),
        "split": split,
        "status": status,
        "total_clips": len(clips),
        "evaluated": evaluated,
        "pending_cache": pending,
        "totals": {"pass": tot_pass, "fail": tot_fail, "skip": tot_skip, "required_skip": tot_req_skip},
        "results": results,
    }


# ---------------------------------------------------------------------------
# Subcommand 4: sample-gt-frames
# ---------------------------------------------------------------------------

def _is_usable_frame(bgr: np.ndarray) -> bool:
    """Reject near-black fades or flat graphic slates using luma/gradient variance."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 18.0:
        return False
    edges = cv2.Canny(gray, 60, 150)
    return float(np.mean(edges > 0)) >= 0.015


def sample_gt_frames(
    manifest_path: Path,
    split: str = "test",
    frames_per_clip: int = 40,
    out_dir: Path | None = None,
    cache_root: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract 30-50 evenly spaced live frames per arena into `Dataset/nba_2025_multi/manual_gt/`.

    Prefers cleaned broadcast shots from a ClipBundle if present; otherwise samples
    evenly across the raw contiguous `.mp4` clip (skipping dark fade frames).
    Writes a ready-to-annotate `gt_template.json` alongside extracted JPEGs.
    """
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_root = out_dir or (manifest_path.parent / "manual_gt")
    cache_base = cache_root or (PROJECT / "bin" / "data" / "cache")
    target_root.mkdir(parents=True, exist_ok=True)

    clips = [c for c in data.get("clips", []) if split == "all" or str(c.get("split", "")).lower() == split.lower()]
    summary: list[dict[str, Any]] = []

    for c in clips:
        cid = str(c["clip_id"])
        arena = str(c["arena_id"])
        floor_type = str(c.get("floor_type", "regular_wood"))

        cdir = resolve_project_path(c["cache_dir"]) if c.get("cache_dir") else (cache_base / cid)
        use_bundle = (cdir / "meta.json").is_file() and (cdir / "match.json").is_file() and (
            (cdir / "frames.mp4").is_file() or (cdir / "frames.mjpg").is_file()
        )
        src_path = cdir if use_bundle else resolve_project_path(c.get("video_path", ""))
        if not src_path.exists():
            summary.append({"clip_id": cid, "arena_id": arena, "status": "MISSING_SOURCE", "extracted": 0})
            continue

        clip_gt_dir = target_root / cid
        frames_dir = clip_gt_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        tpl_path = clip_gt_dir / "gt_template.json"
        if tpl_path.is_file() and not overwrite:
            existing = json.loads(tpl_path.read_text(encoding="utf-8"))
            summary.append({
                "clip_id": cid,
                "arena_id": arena,
                "status": "EXISTING",
                "extracted": len(existing.get("frames", [])),
                "template": str(tpl_path),
            })
            continue

        reader = ClipFrameReader(src_path)
        try:
            fps = float(c.get("fps", 59.94006))
            candidate_entries: list[tuple[int, int, int]] = []  # (fi, shot_s0, shot_e0)
            max_fi = max(0, reader.frame_count - 1)
            if use_bundle:
                mj = json.loads((cdir / "match.json").read_text(encoding="utf-8"))
                fps = float(mj.get("fps", fps))
                for s0, e0 in mj.get("shots", []):
                    lo_s = max(0, int(s0))
                    hi_s = min(max_fi, int(e0))
                    if hi_s >= lo_s:
                        candidate_entries.extend((fi, lo_s, hi_s) for fi in range(lo_s, hi_s + 1))
            if not candidate_entries:
                total_f = max(1, reader.frame_count)
                # Trim 3% margins to avoid clip start/end cut transients
                lo = int(0.03 * total_f)
                hi = max(lo, min(max_fi, int(0.97 * total_f) - 1))
                candidate_entries = [(fi, lo, hi) for fi in range(lo, hi + 1)]

            n_want = max(1, min(frames_per_clip, len(candidate_entries)))
            idxs = np.linspace(0, len(candidate_entries) - 1, n_want).astype(int)
            entries: list[dict[str, Any]] = []
            seen_fis: set[int] = set()
            w_out = h_out = 0

            for raw_i in idxs:
                base_fi, s_lo, s_hi = candidate_entries[int(raw_i)]
                chosen_fi: int | None = None
                bgr = None
                # Probe small neighborhood strictly clamped inside owning shot [s_lo, s_hi] & deduplicated
                for delta in (0, 15, -15, 30, -30, 60):
                    fi_try = max(s_lo, min(s_hi, base_fi + delta))
                    if fi_try in seen_fis:
                        continue
                    img = reader.read_bgr(fi_try)
                    if img is not None and _is_usable_frame(img):
                        chosen_fi = fi_try
                        bgr = img
                        break
                if bgr is None and base_fi not in seen_fis:
                    bgr = reader.read_bgr(base_fi)
                    if bgr is not None:
                        chosen_fi = base_fi
                if bgr is None or chosen_fi is None or chosen_fi in seen_fis:
                    continue
                seen_fis.add(chosen_fi)
                h_out, w_out = bgr.shape[:2]
                fname = f"f_{chosen_fi:06d}.jpg"
                cv2.imwrite(str(frames_dir / fname), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                entries.append({
                    "frame": int(chosen_fi),
                    "timestamp_sec": round(chosen_fi / max(1e-6, fps), 3),
                    "image": f"frames/{fname}",
                    "is_broadcast": None,
                    "keypoints": [],
                    "ball_px": None,
                    "player_boxes": [],
                    "jersey_samples": [],
                })
        finally:
            reader.close()

        tpl = {
            "schema_version": 1,
            "clip_id": cid,
            "arena_id": arena,
            "floor_type": floor_type,
            "home_team": c.get("home_team", arena),
            "away_team": c.get("away_team", ""),
            "game_date": c.get("game_date", ""),
            "court_spec": "bin/data/courts/nba.json",
            "width": w_out,
            "height": h_out,
            "fps": round(fps, 3),
            "team_polarity_ok": None,
            "notes": "Annotate is_broadcast (true/false), keypoints [{kp_idx, x_px, y_px}], and optional ball_px / jersey_samples.",
            "frames": entries,
        }
        tpl_path.write_text(json.dumps(tpl, indent=2), encoding="utf-8")
        summary.append({
            "clip_id": cid,
            "arena_id": arena,
            "status": "EXTRACTED",
            "extracted": len(entries),
            "template": str(tpl_path),
        })

    return {"out_dir": str(target_root), "split": split, "clips": summary}


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nba_2025_benchmark.py",
        description="2025 Multi-Arena NBA Generalization Manifest Verifier, Evaluator & GT Sampler",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-manifest", help="Verify strict arena disjointness, files, and zero wasdal_seg leakage")
    p_ver.add_argument("--manifest", type=Path, default=Path("Dataset/nba_2025_multi/manifest.json"))
    p_ver.add_argument("--no-probe", action="store_true", help="Skip OpenCV video stream probing")
    p_ver.add_argument("--dataset-dir", nargs="*", type=Path, default=None, help="Optional dataset dir/zip/jsonl paths to audit for wasdal_seg window & test arena leaks")
    p_ver.add_argument("--json-out", type=Path, default=None)

    p_ec = sub.add_parser("eval-clip", help="Evaluate a single ClipBundle against Phase 4.1 gates")
    p_ec.add_argument("clip_dir", type=Path, help="Path to ClipBundle directory (e.g. bin/data/cache/<clip_id>)")
    p_ec.add_argument("--floor-type", default="regular_wood", choices=sorted(VALID_FLOOR_TYPES))
    p_ec.add_argument("--gt-dir", type=Path, default=None, help="Optional directory containing independent manual GT JSON")
    p_ec.add_argument("--game-date", type=str, default=None, help="Optional YYYY-MM-DD game date for roster polarity audit")
    p_ec.add_argument("--audit-ebard", action="store_true", help="Run e_bard_yolov8n.onnx ref-suppression audit")
    p_ec.add_argument("--audit-jersey", action="store_true", help="Run jersey_reader_v4_t4.onnx hc70 audit")
    p_ec.add_argument("--ebard-onnx", type=Path, default=None)
    p_ec.add_argument("--jersey-onnx", type=Path, default=None)
    p_ec.add_argument("--audit-samples", type=int, default=24)
    p_ec.add_argument("--json-out", type=Path, default=None)

    p_es = sub.add_parser("eval-suite", help="Evaluate all clips in a manifest split and emit §4.1 Markdown/JSON table")
    p_es.add_argument("--manifest", type=Path, default=Path("Dataset/nba_2025_multi/manifest.json"))
    p_es.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p_es.add_argument("--cache-root", type=Path, default=None)
    p_es.add_argument("--gt-dir", type=Path, default=None)
    p_es.add_argument("--audit-ebard", action="store_true")
    p_es.add_argument("--audit-jersey", action="store_true")
    p_es.add_argument("--json-out", type=Path, default=None)
    p_es.add_argument("--md-out", type=Path, default=None)

    p_sg = sub.add_parser("sample-gt-frames", help="Extract 30-50 evenly spaced live frames per arena for independent GT")
    p_sg.add_argument("--manifest", type=Path, default=Path("Dataset/nba_2025_multi/manifest.json"))
    p_sg.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p_sg.add_argument("--frames-per-clip", type=int, default=40)
    p_sg.add_argument("--out-dir", type=Path, default=None)
    p_sg.add_argument("--cache-root", type=Path, default=None)
    p_sg.add_argument("--overwrite", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "verify-manifest":
        mpath = resolve_project_path(args.manifest)
        ds_dirs = [resolve_project_path(p) for p in args.dataset_dir] if args.dataset_dir else None
        rep = verify_manifest(mpath, check_video_probe=not args.no_probe, dataset_dirs=ds_dirs)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[verify-manifest] {mpath}")
        print(f"  Status         : {'PASS' if rep['ok'] else 'FAIL'}")
        print(f"  Disk free      : {rep['disk_free_gib']:.2f} GiB (safety floor >= {MIN_FREE_GIB:.0f} GiB)")
        print(f"  train_arenas   : {rep['split_arenas']['train']}")
        print(f"  val_arenas     : {rep['split_arenas']['val']}")
        print(f"  test_arenas    : {rep['split_arenas']['test']} (floor_types={rep['test_floor_types']})")
        print(f"  regression_only: {rep['regression_only']}")
        print("  Clips:")
        for c in rep["clips"]:
            st = "OK  " if c["ok"] else "FAIL"
            dims = f"{c.get('width', 0)}x{c.get('height', 0)}@{c.get('fps', 0)}fps {c.get('duration_sec', 0)}s"
            print(f"    [{st}] {c['split']:5s} | {c['arena_id']:3s} | {c['floor_type']:15s} | {c['clip_id']:30s} | {dims}")
        for w in rep["warnings"]:
            print(f"  WARN : {w}")
        for e in rep["errors"]:
            print(f"  ERROR: {e}")
        return 0 if rep["ok"] else 1

    if args.cmd == "eval-clip":
        cdir = resolve_project_path(args.clip_dir)
        gt_d = resolve_project_path(args.gt_dir) if args.gt_dir else None
        rep = eval_clip(
            clip_dir=cdir,
            floor_type=args.floor_type,
            gt_dir=gt_d,
            game_date=args.game_date,
            audit_ebard=args.audit_ebard,
            audit_jersey=args.audit_jersey,
            ebard_onnx=resolve_project_path(args.ebard_onnx) if args.ebard_onnx else None,
            jersey_onnx=resolve_project_path(args.jersey_onnx) if args.jersey_onnx else None,
            audit_samples=args.audit_samples,
        )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[eval-clip] {rep['clip_id']} ({rep['floor_type']}) -> {rep['summary']['status']} "
              f"(pass={rep['summary']['pass']}, fail={rep['summary']['fail']}, skip={rep['summary']['skip']})")
        for k, g in rep["gates"].items():
            print(f"  [{g['status']:4s}] {k:28s}: value={g['value']}  target={g['target']}")
        return 0 if rep["summary"]["status"] == "PASS" else 1

    if args.cmd == "eval-suite":
        mpath = resolve_project_path(args.manifest)
        rep = eval_suite(
            manifest_path=mpath,
            split=args.split,
            cache_root=resolve_project_path(args.cache_root) if args.cache_root else None,
            gt_dir=resolve_project_path(args.gt_dir) if args.gt_dir else None,
            audit_ebard=args.audit_ebard,
            audit_jersey=args.audit_jersey,
        )
        md = render_suite_markdown(rep)
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
        print(md)
        return 0 if rep["status"] == "PASS" else 1

    if args.cmd == "sample-gt-frames":
        mpath = resolve_project_path(args.manifest)
        rep = sample_gt_frames(
            manifest_path=mpath,
            split=args.split,
            frames_per_clip=args.frames_per_clip,
            out_dir=resolve_project_path(args.out_dir) if args.out_dir else None,
            cache_root=resolve_project_path(args.cache_root) if args.cache_root else None,
            overwrite=args.overwrite,
        )
        print(f"[sample-gt-frames] split={rep['split']} -> {rep['out_dir']}")
        for c in rep["clips"]:
            print(f"  {c['clip_id']:30s} | {c['arena_id']:3s} | {c['status']:10s} | frames={c['extracted']}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
