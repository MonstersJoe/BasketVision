"""Stage P1: Broadcast-shot & quarter scan + FrameCache v3 h264_mp4 (or v2 jpeg_pack) + match.json v2.

Works for any NBA video (1-min clips, Q1 pilots, or 88-min full games, 24-60 fps):
  - Scans broadcast main-camera shots with auto-resolved court_keypoints_v3 -> v2 -> v1 ONNX on CUDA (~2 Hz)
  - Detects quarters (Q1..Q4 for full games, CLIP for shorter videos) while writing q3StartFrame=-1
    (single source of truth: P4 Pass B writes the validated halftime direction-changepoint frame)
  - Packs FrameCache v3 closed-GOP H.264 (`frames.mp4` + optional `frames.vidx` + `meta.json` v3) by default,
    or legacy v2 `jpeg_pack` (`frames.mjpg` + `frames.idx` + `meta.json` v2) with `--pack-format jpeg`
  - Safety guardrails: >=50 GiB free disk floor, 5.5 GiB pack cap, atomic temp->replace writes
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import warnings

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

from nba_teams import infer_teams_from_text, normalize_team_code, slugify_clip_id
from repack_cache_h264 import VALID_PROFILES, build_h264_pack, compute_default_gop

MIN_FREE_GIB = 50.0
MAX_PACK_BYTES = int(5.5 * 1024**3)
KP_W = 896
KP_H = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def check_free_space(path: Path, label: str = "") -> float:
    path.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(path).free / (1024.0**3)
    if free_gib < MIN_FREE_GIB:
        raise RuntimeError(f"ABORT ({label}): free space {free_gib:.1f} GiB < {MIN_FREE_GIB:.0f} GiB safety floor")
    return free_gib


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def emit_progress(progress_path: Path | None, stage: str, pct: float, detail: str, clip_id: str) -> None:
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


def resolve_kp_model_path(kp_model_arg: str = "", models_dir: Path | None = None) -> Path:
    """Auto-resolve court keypoint ONNX model: explicit ``--kp-model``, else v3 -> v2 -> v1.

    Inputs:
      kp_model_arg: optional explicit ONNX path override (''/'auto' for auto-resolution,
                    or absolute / CWD-relative / project-relative path).
      models_dir: optional models directory (defaults to ``bin/data/models``).
    Returns:
      Resolved ``Path`` to the highest-priority existing court keypoint ONNX file.
    """
    arg = str(kp_model_arg or "").strip()
    if arg.lower() not in ("", "auto"):
        p = Path(arg)
        if p.is_absolute():
            return p
        return p.resolve() if p.is_file() else (PROJECT / p)
    base = Path(models_dir) if models_dir is not None else (PROJECT / "bin" / "data" / "models")
    for fname in ("court_keypoints_v3.onnx", "court_keypoints_v2.onnx", "court_keypoints.onnx"):
        cand = base / fname
        if cand.is_file():
            return cand
    return base / "court_keypoints.onnx"


def load_kp_session(model_path: Path):
    import torch  # noqa: F401 - preloads CUDA 12.8 DLLs for ONNX Runtime
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    providers = [
        ("CUDAExecutionProvider", {
            "gpu_mem_limit": 2 * 1024**3,
            "cudnn_conv_algo_search": "HEURISTIC",
        }),
        "CPUExecutionProvider",
    ]
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    print(f"[P1 Scan] {model_path.name} provider: {sess.get_providers()[0]}", flush=True)
    return sess


def prep_kp(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    r = min(KP_W / w, KP_H / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    res = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left = int(round((KP_W - nw) / 2.0 - 0.1))
    top = int(round((KP_H - nh) / 2.0 - 0.1))
    canvas = np.full((KP_H, KP_W, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = res
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray((x - IMAGENET_MEAN) / IMAGENET_STD)


def detect_quarters(total_frames: int, fps: float, shots: list) -> list:
    """Split a full game into Q1..Q4 using the 3 largest inter-shot breaks; shorter clips keep 1 segment."""
    if total_frames <= 0 or fps <= 0:
        return [{"name": "Q1", "startFrame": 0, "endFrame": max(0, total_frames - 1)}]
    dur_min = total_frames / fps / 60.0
    if dur_min < 28.0 or len(shots) < 8:
        name = "Q1" if dur_min >= 10.0 else "CLIP"
        return [{"name": name, "startFrame": 0, "endFrame": total_frames - 1}]

    gaps = []
    for i in range(len(shots) - 1):
        g0 = shots[i][1]
        g1 = shots[i + 1][0]
        if g1 > g0:
            gaps.append((g1 - g0, (g0 + g1) // 2, g0, g1))

    cuts = []
    for frac in (0.25, 0.50, 0.75):
        lo = int((frac - 0.10) * total_frames)
        hi = int((frac + 0.10) * total_frames)
        cand = [g for g in gaps if lo <= g[1] <= hi]
        if cand:
            best = max(cand, key=lambda x: x[0])
            cuts.append(best[1])
        else:
            cuts.append(int(frac * total_frames))
    cuts = sorted(cuts)
    bounds = [0] + cuts + [total_frames - 1]
    quarters = []
    for qi in range(4):
        quarters.append({
            "name": f"Q{qi + 1}",
            "startFrame": int(bounds[qi]),
            "endFrame": int(bounds[qi + 1] - (1 if qi < 3 else 0)),
        })
    return quarters


def _file_identity(path: Path) -> tuple[str, int, int]:
    """Return `(resolved_path_str, size_bytes, mtime_ns)` for cache signature validation."""
    resolved = str(path.resolve())
    try:
        st = path.stat()
        return resolved, int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return resolved, -1, -1


def is_valid_scan_cache(
    scan: dict,
    video_path: Path,
    model_path: Path,
    max_minutes: float,
) -> tuple[bool, str]:
    """Validate whether a cached `shots_scan.json` matches current source video, KP model, and `max_minutes`.

    Returns:
      `(is_valid, reason)` where `reason` explains why a stale cache was rejected.
    """
    if not isinstance(scan, dict):
        return False, "payload is not a JSON object"
    if int(scan.get("totalFrames", 0)) <= 0 or int(scan.get("w", 0)) <= 0 or int(scan.get("h", 0)) <= 0:
        return False, "missing or invalid frame dimensions/count"
    if not isinstance(scan.get("shots"), list) or not isinstance(scan.get("quarters"), list):
        return False, "missing shots/quarters arrays"

    vid_path, vid_sz, vid_mt = _file_identity(video_path)
    if scan.get("videoPath") != vid_path or int(scan.get("videoSize", -2)) != vid_sz or int(scan.get("videoMtimeNs", -2)) != vid_mt:
        return False, "source video path/size/mtime changed"

    kp_path, kp_sz, kp_mt = _file_identity(model_path)
    if scan.get("kpModel") != kp_path or int(scan.get("kpModelSize", -2)) != kp_sz or int(scan.get("kpModelMtimeNs", -2)) != kp_mt:
        return False, "court keypoint model changed"

    cached_max_min = scan.get("maxMinutes")
    if cached_max_min is None or abs(float(cached_max_min) - float(max_minutes)) > 1e-3:
        return False, f"maxMinutes changed ({cached_max_min} != {max_minutes})"

    return True, "ok"


DEFAULT_P1_KP_THR = 0.30
DEFAULT_P1_BOUNDARY_KP_THR = 0.25
DEFAULT_P1_MIN_SHOT_SEC = 1.2


def segment_shots_from_samples(
    samples: list[tuple[int, int, int]],
    total_frames: int,
    fps: float,
    stride: int,
    min_kp: int = 5,
    min_shot_sec: float = DEFAULT_P1_MIN_SHOT_SEC,
) -> list[list[int]]:
    """Build broadcast shot intervals `[start_f, end_f]` from coarse P1 keypoint count samples.

    Inputs:
      samples: list of `(frame_idx, kp_count_main, kp_count_060)` at coarse `stride` spacing.
      total_frames: total decoded video frame count.
      fps: video frame rate in Hz.
      stride: coarse scan stride in frames (~0.50 s).
      min_kp: minimum visible keypoints at `kp_thr` to classify a sample as broadcast live (default `5`).
      min_shot_sec: minimum shot duration in seconds for clips >= 2 min (default `1.2` s).
    Returns:
      Sorted, merged list of `[start_frame, end_frame]` inclusive broadcast shot intervals.
    """
    is_live = [int(c_main) >= int(min_kp) for (_, c_main, _) in samples]
    n = len(is_live)
    for i in range(1, n - 1):
        if not is_live[i] and is_live[i - 1] and is_live[i + 1]:
            is_live[i] = True
    for i in range(1, n - 2):
        if not is_live[i] and not is_live[i + 1] and is_live[i - 1] and is_live[i + 2]:
            is_live[i] = is_live[i + 1] = True

    fps_safe = max(float(fps), 1.0)
    dur_min = total_frames / fps_safe / 60.0
    eff_min_shot_sec = 1.0 if dur_min < 2.0 else float(min_shot_sec)
    min_shot_frames = max(15, int(round(eff_min_shot_sec * fps_safe)))

    shots: list[list[int]] = []
    i = 0
    while i < n:
        if not is_live[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_live[j + 1]:
            j += 1
        start_f = int(samples[i][0])
        end_f = min(int(total_frames) - 1, int(samples[j][0]) + int(stride) - 1)
        if (end_f - start_f + 1) >= min_shot_frames:
            shots.append([start_f, end_f])
        i = j + 1

    # Merge shots separated by <= 1.5s
    merged: list[list[int]] = []
    max_gap = int(round(1.5 * fps_safe))
    for s, e in shots:
        if merged and s - merged[-1][1] <= max_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    shots = merged

    # Fallback for short clips with subtle court visibility
    if not shots and any(int(c_main) >= 4 for (_, c_main, _) in samples):
        shots = [[0, max(0, int(total_frames) - 1)]]

    return shots


def collect_boundary_probe_frames(
    shots: list[list[int]],
    total_frames: int,
    stride: int,
) -> list[int]:
    """Compute sorted fine-substep frame indices spanning `+-stride` around every shot start/end."""
    if not shots or total_frames <= 0 or stride <= 1:
        return []
    sub = max(2, int(round(float(stride) / 6.0)))
    max_f = int(total_frames) - 1
    probes: set[int] = set()
    for s, e in shots:
        s_lo = max(0, int(s) - int(stride))
        for f in range(int(s) - sub, s_lo - 1, -sub):
            probes.add(f)
        if s_lo < int(s):
            probes.add(s_lo)
        e_hi = min(max_f, int(e) + int(stride))
        for f in range(int(e) + sub, e_hi + 1, sub):
            probes.add(f)
        if e_hi > int(e):
            probes.add(e_hi)
    return sorted(probes)


def refine_shot_boundaries(
    shots: list[list[int]],
    total_frames: int,
    fps: float,
    stride: int,
    probe_kp_count,
    min_kp: int = 5,
) -> list[list[int]]:
    """Refine shot start/end outward by up to `+-stride` using a lower boundary threshold (e.g. `0.25`).

    Only expands onto frames with `probe_kp_count(fi) >= min_kp`, recovering genuine live broadcast
    frames clipped by coarse 0.50 s stride quantization while keeping cutaway leak at 0.0%.

    Inputs:
      shots: list of `[start_f, end_f]` coarse broadcast shot bounds.
      total_frames: total video frame count.
      fps: video frame rate in Hz.
      stride: coarse scan stride in frames.
      probe_kp_count: callable `(frame_idx: int) -> int` returning visible keypoint count at `boundary_kp_thr`.
      min_kp: minimum visible keypoint count required to extend a boundary (default `5`).
    Returns:
      Refined, re-merged list of `[start_f, end_f]` inclusive shot intervals.
    """
    if not shots or total_frames <= 0 or stride <= 1:
        return [list(sh) for sh in shots]

    sub = max(2, int(round(float(stride) / 6.0)))
    max_f = int(total_frames) - 1
    refined: list[list[int]] = []
    for s_raw, e_raw in shots:
        s, e = int(s_raw), int(e_raw)
        # Outward start refinement in [max(0, s - stride) .. s - 1]
        s_lo = max(0, s - int(stride))
        start_probes = list(range(s - sub, s_lo - 1, -sub))
        if s_lo < s and (not start_probes or start_probes[-1] != s_lo):
            start_probes.append(s_lo)
        new_s = s
        for f_p in start_probes:
            if int(probe_kp_count(f_p)) >= int(min_kp):
                new_s = min(new_s, f_p)

        # Outward end refinement in [e + 1 .. min(max_f, e + stride)]
        e_hi = min(max_f, e + int(stride))
        end_probes = list(range(e + sub, e_hi + 1, sub))
        if e_hi > e and (not end_probes or end_probes[-1] != e_hi):
            end_probes.append(e_hi)
        new_e = e
        for f_p in end_probes:
            if int(probe_kp_count(f_p)) >= int(min_kp):
                new_e = max(new_e, f_p)

        refined.append([max(0, new_s), min(max_f, new_e)])

    # Re-merge shots that now overlap or fall within <= 1.5s
    max_gap = int(round(1.5 * max(float(fps), 1.0)))
    merged: list[list[int]] = []
    for s, e in sorted(refined, key=lambda x: (x[0], x[1])):
        if merged and s - merged[-1][1] <= max_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def run_shot_scan(
    video_path: Path,
    model_path: Path,
    out_json: Path,
    max_minutes: float = 0.0,
    kp_thr: float = DEFAULT_P1_KP_THR,
    min_kp: int = 5,
    boundary_kp_thr: float = DEFAULT_P1_BOUNDARY_KP_THR,
    min_shot_sec: float = DEFAULT_P1_MIN_SHOT_SEC,
    progress_path: Path | None = None,
    clip_id: str = "",
) -> dict:
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with CAP_FFMPEG: {video_path}")
    sess = None
    eff_bnd_thr = min(float(boundary_kp_thr), float(kp_thr))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1.0:
            fps = 30.0
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        max_frames = int(round(max_minutes * 60.0 * fps)) if max_minutes > 0.0 else 0
        target_frames = min(reported, max_frames) if (max_frames > 0 and reported > 0) else (max_frames or reported)

        # Adaptive ~2 Hz sampling independent of 29.97 vs 59.94 fps
        stride = max(10, int(round(fps * 0.50)))
        print(
            f"[P1 Scan] {video_path.name}: {w}x{h} @{fps:.3f}fps reported={reported} "
            f"cap={max_frames or 'full'} stride={stride} kp_thr={kp_thr:.2f} bnd_thr={eff_bnd_thr:.2f}",
            flush=True,
        )

        sess = load_kp_session(model_path)
        inp_name = sess.get_inputs()[0].name
        out_names = [o.name for o in sess.get_outputs()]
        vis_idx = 1
        for idx, o in enumerate(sess.get_outputs()):
            if len(o.shape) <= 3 and (o.shape[-1] == 33 or o.shape[-1] is None):
                vis_idx = idx

        samples = []  # (frame_idx, kp_count_main, kp_count_060)
        bnd_counts_cache: dict[int, int] = {}
        t0 = time.perf_counter()
        fidx = 0
        while True:
            if max_frames > 0 and fidx >= max_frames:
                break
            if (fidx % stride) == 0:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                blob = prep_kp(bgr)
                outs = sess.run(out_names, {inp_name: blob})
                vis = np.asarray(outs[vis_idx]).reshape(-1)
                probs = 1.0 / (1.0 + np.exp(-np.clip(vis, -20.0, 20.0)))
                c_main = int(np.sum(probs >= kp_thr))
                c60 = int(np.sum(probs >= 0.60))
                bnd_counts_cache[fidx] = int(np.sum(probs >= eff_bnd_thr))
                samples.append((fidx, c_main, c60))
                if len(samples) % 250 == 0:
                    dt = time.perf_counter() - t0
                    frac = min(1.0, fidx / max(target_frames, 1))
                    emit_progress(progress_path, "SCAN", 5.0 + 10.0 * frac,
                                  f"Scanning broadcast shots ({int(frac * 100)}%)", clip_id)
                    print(f"  [P1 Scan] frame {fidx}/{target_frames} ({100.0*frac:.1f}%)  {len(samples)} samples in {dt:.1f}s", flush=True)
            else:
                if not cap.grab():
                    break
            fidx += 1

        total_frames = fidx
        if total_frames <= 0:
            raise RuntimeError(f"Decoded 0 frames from video: {video_path}")

        shots = segment_shots_from_samples(
            samples,
            total_frames=total_frames,
            fps=fps,
            stride=stride,
            min_kp=min_kp,
            min_shot_sec=min_shot_sec,
        )

        # Refine shot start/end outward by +-stride at boundary_kp_thr (0.25) with 0.0% cutaway leak
        probe_frames = [
            f for f in collect_boundary_probe_frames(shots, total_frames, stride)
            if f not in bnd_counts_cache
        ]
        if probe_frames:
            cur_pos = -1
            for f_target in probe_frames:
                if cur_pos < 0 or f_target < cur_pos or (f_target - cur_pos) > 90:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(f_target))
                    cur_pos = f_target
                else:
                    while cur_pos < f_target:
                        if not cap.grab():
                            break
                        cur_pos += 1
                ok, bgr = cap.read()
                cur_pos += 1
                if not ok or bgr is None:
                    bnd_counts_cache[f_target] = 0
                    continue
                blob = prep_kp(bgr)
                outs = sess.run(out_names, {inp_name: blob})
                vis = np.asarray(outs[vis_idx]).reshape(-1)
                probs = 1.0 / (1.0 + np.exp(-np.clip(vis, -20.0, 20.0)))
                bnd_counts_cache[f_target] = int(np.sum(probs >= eff_bnd_thr))

        if shots:
            shots = refine_shot_boundaries(
                shots,
                total_frames=total_frames,
                fps=fps,
                stride=stride,
                probe_kp_count=lambda fi_q: bnd_counts_cache.get(int(fi_q), 0),
                min_kp=min_kp,
            )
    finally:
        cap.release()
        if sess is not None:
            del sess

    dur_min = total_frames / fps / 60.0
    live_frames = sum(e - s + 1 for s, e in shots)
    quarters = detect_quarters(total_frames, fps, shots)
    dt = time.perf_counter() - t0
    print(
        f"[P1 Scan] Done in {dt:.1f}s: total={total_frames} frames ({dur_min:.2f} min), "
        f"shots={len(shots)}, live={live_frames} frames ({live_frames/fps/60:.2f} min, "
        f"{100.0*live_frames/max(total_frames,1):.1f}%), quarters={[q['name'] + '@' + str(q['startFrame']) for q in quarters]}",
        flush=True,
    )

    vid_path_s, vid_sz, vid_mt = _file_identity(video_path)
    kp_path_s, kp_sz, kp_mt = _file_identity(model_path)
    payload = {
        "video": video_path.name,
        "videoPath": vid_path_s,
        "videoSize": vid_sz,
        "videoMtimeNs": vid_mt,
        "kpModel": kp_path_s,
        "kpModelSize": kp_sz,
        "kpModelMtimeNs": kp_mt,
        "maxMinutes": round(float(max_minutes), 4),
        "w": w,
        "h": h,
        "fps": fps,
        "totalFrames": total_frames,
        "stride": stride,
        "kpThreshold": kp_thr,
        "boundaryKpThreshold": eff_bnd_thr,
        "minShotSec": float(min_shot_sec),
        "minKp": min_kp,
        "liveFrames": live_frames,
        "shots": shots,
        "quarters": quarters,
        "samples": samples,
    }
    write_json_atomic(out_json, payload)
    return payload


def encode_jpeg_task(bgr: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


def build_jpeg_pack(
    video_path: Path,
    out_cache: Path,
    scan: dict,
    live_stride: int = 0,
    live_q: int = 80,
    cut_stride: int = 0,
    cut_q: int = 55,
    pad_frames: int = 20,
    progress_path: Path | None = None,
    clip_id: str = "",
) -> int:
    free_gib = check_free_space(out_cache, "before jpeg_pack")
    total_frames = int(scan["totalFrames"])
    fps = float(scan["fps"])
    w = int(scan["w"])
    h = int(scan["h"])

    live_frames_est = int(scan.get("liveFrames", total_frames))
    if live_stride <= 0:
        if live_frames_est > 120000:
            live_stride = 4 if fps >= 45.0 else 2
            live_q = min(live_q, 65)
        elif live_frames_est > 55000:
            live_stride = 3 if fps >= 45.0 else 2
            live_q = min(live_q, 72)
        else:
            live_stride = 2 if fps >= 45.0 else 1
    if cut_stride <= 0:
        cut_stride = max(15, int(round(fps * 0.50)))

    print(
        f"[P1 Pack] Building v2 jpeg_pack -> {out_cache} (frames={total_frames}, "
        f"live_stride={live_stride} Q={live_q}, cut_stride={cut_stride} Q={cut_q}, free={free_gib:.1f} GiB)",
        flush=True,
    )

    live_mask = np.zeros(total_frames + 1024, dtype=np.bool_)
    for s, e in scan["shots"]:
        lo = max(0, int(s) - pad_frames)
        hi = min(len(live_mask) - 1, int(e) + pad_frames)
        live_mask[lo:hi + 1] = True

    pack_tmp = out_cache / "frames.mjpg.tmp"
    idx_tmp = out_cache / "frames.idx.tmp"
    pack_final = out_cache / "frames.mjpg"
    idx_final = out_cache / "frames.idx"
    meta_final = out_cache / "meta.json"

    for p in (pack_tmp, idx_tmp):
        if p.exists():
            p.unlink()

    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    t0 = time.perf_counter()
    cur_offset = 0
    last_offset = 0
    last_size = 0
    unique_count = 0
    fidx = 0

    BATCH = 24
    try:
        with open(pack_tmp, "wb", buffering=4 * 1024 * 1024) as f_pack, \
             open(idx_tmp, "wb", buffering=1024 * 1024) as f_idx, \
             ThreadPoolExecutor(max_workers=6) as pool:

            def flush_batch(batch_items):
                nonlocal cur_offset, last_offset, last_size, unique_count
                if not batch_items:
                    return
                futures = [pool.submit(encode_jpeg_task, img, q) if is_enc else None for is_enc, img, q in batch_items]
                idx_chunk = bytearray()
                for (is_enc, _, _), fut in zip(batch_items, futures):
                    if is_enc:
                        data = fut.result()
                        sz = len(data)
                        if cur_offset + sz > MAX_PACK_BYTES:
                            raise RuntimeError(f"ABORT: frames.mjpg exceeded {MAX_PACK_BYTES / 1024**3:.1f} GiB safety cap")
                        f_pack.write(data)
                        last_offset = cur_offset
                        last_size = sz
                        cur_offset += sz
                        unique_count += 1
                        idx_chunk += struct.pack("<QII", last_offset, last_size, 1)
                    else:
                        idx_chunk += struct.pack("<QII", last_offset, last_size, 0)
                f_idx.write(idx_chunk)

            batch = []
            while fidx < total_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                in_live = bool(live_mask[fidx]) if fidx < len(live_mask) else False
                if fidx == 0:
                    need_enc, q = True, live_q
                elif in_live:
                    need_enc, q = ((fidx % live_stride) == 0), live_q
                else:
                    need_enc, q = ((fidx % cut_stride) == 0), cut_q
                batch.append((need_enc, bgr if need_enc else None, q))
                fidx += 1
                if len(batch) >= BATCH:
                    flush_batch(batch)
                    batch.clear()
                    if fidx % 6000 == 0:
                        dt = time.perf_counter() - t0
                        frac = min(1.0, fidx / max(total_frames, 1))
                        emit_progress(progress_path, "PACK", 15.0 + 10.0 * frac,
                                      f"Packing JPEG cache ({int(frac * 100)}%)", clip_id)
                    if fidx % 15000 == 0:
                        dt = time.perf_counter() - t0
                        gb = cur_offset / (1024.0**3)
                        free_now = check_free_space(out_cache, f"at frame {fidx}")
                        print(
                            f"  [P1 Pack] {fidx}/{total_frames} ({100.0*fidx/max(total_frames,1):.1f}%)  "
                            f"unique={unique_count}  pack={gb:.2f} GiB  free={free_now:.1f} GiB  "
                            f"{fidx/max(dt,1e-3):.0f} fps",
                            flush=True,
                        )
            flush_batch(batch)
            batch.clear()

        if fidx <= 0:
            raise RuntimeError("No frames written to jpeg_pack")

        os.replace(pack_tmp, pack_final)
        os.replace(idx_tmp, idx_final)
    finally:
        cap.release()
        for tmp_p in (pack_tmp, idx_tmp):
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
    meta = {
        "version": 2,
        "mode": "jpeg_pack",
        "w": w,
        "h": h,
        "fps": round(fps, 6),
        "frames": fidx,
        "src": video_path.name,
    }
    write_json_atomic(meta_final, meta)
    dt = time.perf_counter() - t0
    free_after = shutil.disk_usage(out_cache).free / (1024.0**3)
    print(
        f"[P1 Pack] DONE in {dt:.1f}s: frames={fidx}, unique_jpegs={unique_count}, "
        f"frames.mjpg={cur_offset / 1024**2:.1f} MiB, frames.idx={(fidx * 16) / 1024**2:.2f} MiB, "
        f"free={free_after:.1f} GiB",
        flush=True,
    )
    return fidx


def has_valid_cache_for_format(
    out_cache: Path,
    pack_format: str,
    *,
    expected_frames: int | None = None,
    expected_profile: str | None = None,
    expected_gop: int | None = None,
    expected_fps: float | None = None,
) -> tuple[bool, int]:
    """Check whether `out_cache` already holds a complete FrameCache matching `pack_format`, frame count, profile & GOP."""
    meta_path = out_cache / "meta.json"
    if not meta_path.is_file():
        return False, 0
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, 0
    ver = int(meta.get("version", 0))
    frames = int(meta.get("frames", 0))
    if frames <= 0:
        return False, 0
    if expected_frames is not None and frames != int(expected_frames):
        return False, 0

    if pack_format == "h264":
        mp4 = out_cache / "frames.mp4"
        if ver == 3 and meta.get("mode") == "h264_mp4" and mp4.is_file() and mp4.stat().st_size > 0:
            vframes = int(meta.get("videoFrames", frames))
            vidx = out_cache / "frames.vidx"
            if expected_profile is not None:
                cached_prof = str(meta.get("profile", "")).strip()
                if cached_prof:
                    if cached_prof != expected_profile:
                        return False, 0
                elif expected_profile == "full60":
                    if vframes != frames or vidx.exists():
                        return False, 0
                else:
                    return False, 0
            if expected_gop is not None:
                fps_ref = float(expected_fps) if (expected_fps is not None and expected_fps > 0.0) else float(meta.get("fps", 30.0))
                resolved_exp_gop = compute_default_gop(fps_ref) if int(expected_gop) == 0 else int(expected_gop)
                if int(meta.get("gop", 0)) != resolved_exp_gop:
                    return False, 0
            if vframes == frames:
                if (not vidx.exists()) or (vidx.is_file() and vidx.stat().st_size == frames * 4):
                    return True, frames
            elif vidx.is_file() and vidx.stat().st_size == frames * 4:
                return True, frames
        return False, 0

    if pack_format == "jpeg":
        idx_p = out_cache / "frames.idx"
        if ver == 2 and (out_cache / "frames.mjpg").is_file() and idx_p.is_file() and idx_p.stat().st_size == frames * 16:
            return True, frames
        return False, 0

    return False, 0


def pack_h264_from_scan(
    video_path: Path,
    out_cache: Path,
    scan: dict,
    *,
    profile: str = "live60_cut2",
    crf: int = 26,
    gop: int = 0,
    pad_frames: int = 20,
    live_stride: int = 0,
    cut_stride: int = 0,
    ffmpeg_override: str = "",
    progress_path: Path | None = None,
    clip_id: str = "",
) -> int:
    """Pack a FrameCache v3 closed-GOP H.264 bundle directly from `scan` output; returns logical frame count."""
    def _cb(frac: float, detail: str) -> None:
        emit_progress(progress_path, "PACK", 15.0 + 10.0 * frac, detail, clip_id)

    report = build_h264_pack(
        video_path=video_path,
        out_cache=out_cache,
        total_frames=int(scan["totalFrames"]),
        w=int(scan["w"]),
        h=int(scan["h"]),
        fps=float(scan["fps"]),
        shots=scan.get("shots", []) or [],
        profile=profile,
        crf=crf,
        gop=gop,
        pad_frames=pad_frames,
        live_stride_override=live_stride,
        cut_stride_override=cut_stride,
        src_name=video_path.name,
        ffmpeg_override=ffmpeg_override,
        stage_only=False,
        progress_cb=_cb,
    )
    return int(report["meta"]["frames"])


def write_match_manifest(
    out_cache: Path,
    video_path: Path,
    scan: dict,
    packed_frames: int,
    clip_id: str,
    title: str,
    team_a: str,
    team_b: str,
    court_spec: str,
) -> Path:
    fps = float(scan["fps"])
    shots = []
    for s, e in scan["shots"]:
        s_c = max(0, min(packed_frames - 1, int(s)))
        e_c = max(s_c, min(packed_frames - 1, int(e)))
        if e_c >= s_c:
            shots.append([s_c, e_c])
    quarters = []
    for q in scan["quarters"]:
        s_c = max(0, min(packed_frames - 1, int(q["startFrame"])))
        e_c = max(s_c, min(packed_frames - 1, int(q["endFrame"])))
        quarters.append({"name": q["name"], "startFrame": s_c, "endFrame": e_c})

    # Single source of truth: P1 always writes q3StartFrame = -1 so a rough 50% midpoint
    # never short-circuits C++ auto-swap; P4 Pass B writes the validated halftime frame.
    q3_start = -1
    live_frames = sum(e - s + 1 for s, e in shots)

    manifest = {
        "schemaVersion": 2,
        "pipelineVersion": "2.0-universal",
        "clipId": clip_id,
        "title": title,
        "video": video_path.name,
        "teamA": team_a,
        "teamB": team_b,
        "teamAColorHex": "",
        "teamBColorHex": "",
        "courtSpec": court_spec,
        "w": int(scan["w"]),
        "h": int(scan["h"]),
        "fps": round(fps, 6),
        "totalFrames": int(packed_frames),
        "liveFrames": int(live_frames),
        "durationSec": round(packed_frames / max(fps, 1.0), 3),
        "q3StartFrame": int(q3_start),
        "quarters": quarters,
        "shots": shots,
    }
    out_path = out_cache / "match.json"
    write_json_atomic(out_path, manifest)
    print(
        f"[P1 Manifest] Wrote {out_path.name}: {team_a} vs {team_b}, "
        f"frames={packed_frames}, shots={len(shots)}, quarters={len(quarters)}, q3Start={q3_start}",
        flush=True,
    )
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-cache", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--clip-id", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--team-a", default="")
    ap.add_argument("--team-b", default="")
    ap.add_argument("--court-spec", default="courts/nba.json")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument(
        "--pack-format",
        choices=("h264", "jpeg"),
        default="h264",
        help="FrameCache format: 'h264' (v3 closed-GOP H.264, default) or 'jpeg' (legacy v2 jpeg_pack)",
    )
    ap.add_argument("--h264-profile", choices=VALID_PROFILES, default="live60_cut2")
    ap.add_argument("--h264-crf", type=int, default=26)
    ap.add_argument("--h264-gop", type=int, default=0, help="Closed IDR GOP interval in frames (0 = auto max(24, round(fps)))")
    ap.add_argument("--kp-model", default="", help="Optional court keypoint ONNX path override (empty = auto court_keypoints_v3 -> v2 -> v1)")
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--live-stride", type=int, default=0)
    ap.add_argument("--live-q", type=int, default=80)
    ap.add_argument("--cut-stride", type=int, default=0)
    ap.add_argument("--cut-q", type=int, default=55)
    ap.add_argument("--progress-json", default="")
    ap.add_argument("--force-scan", action="store_true")
    ap.add_argument("--force-pack", action="store_true")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    video_path = (PROJECT / args.video) if not Path(args.video).is_absolute() else Path(args.video)
    out_cache = (PROJECT / args.out_cache) if not Path(args.out_cache).is_absolute() else Path(args.out_cache)
    work_dir = (PROJECT / args.work) if not Path(args.work).is_absolute() else Path(args.work)
    progress_path = Path(args.progress_json) if args.progress_json else None
    model_path = resolve_kp_model_path(args.kp_model)
    print(f"[P1 Scan] Selected court keypoint model: {model_path.name}", flush=True)

    clip_id = args.clip_id.strip() or slugify_clip_id(out_cache.name)
    inferred_a, inferred_b = infer_teams_from_text(args.title or video_path.stem)
    team_a = normalize_team_code(args.team_a) or inferred_a
    team_b = normalize_team_code(args.team_b) or inferred_b
    title = args.title.strip() or f"{team_a} vs {team_b} ({video_path.stem})"

    check_free_space(out_cache, "startup")
    work_dir.mkdir(parents=True, exist_ok=True)
    scan_json = work_dir / "shots_scan.json"
    scan = None
    if scan_json.is_file() and not args.force_scan:
        try:
            cand_scan = json.loads(scan_json.read_text(encoding="utf-8"))
            valid_scan, scan_reason = is_valid_scan_cache(cand_scan, video_path, model_path, args.max_minutes)
            if valid_scan:
                print(f"[P1 Scan] Reusing existing {scan_json}", flush=True)
                scan = cand_scan
            else:
                print(f"[P1 Scan] Invalidating stale {scan_json} ({scan_reason}); rescanning.", flush=True)
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            print(f"[P1 Scan] WARNING: unreadable {scan_json} ({exc}); rescanning.", flush=True)
    if scan is None:
        emit_progress(progress_path, "SCAN", 5.0, "Scanning broadcast shots", clip_id)
        scan = run_shot_scan(
            video_path, model_path, scan_json,
            max_minutes=args.max_minutes,
            progress_path=progress_path,
            clip_id=clip_id,
        )

    cache_ok, existing_frames = has_valid_cache_for_format(
        out_cache,
        args.pack_format,
        expected_frames=int(scan["totalFrames"]),
        expected_profile=args.h264_profile if args.pack_format == "h264" else None,
        expected_gop=args.h264_gop if args.pack_format == "h264" else None,
        expected_fps=float(scan["fps"]),
    )
    if cache_ok and not args.force_pack:
        packed_frames = existing_frames
        ver_tag = "v3 h264_mp4" if args.pack_format == "h264" else "v2 jpeg_pack"
        print(f"[P1 Pack] Reusing existing {ver_tag} cache at {out_cache} ({packed_frames} frames)", flush=True)
    elif args.pack_format == "h264":
        emit_progress(progress_path, "PACK", 15.0, "Packing H.264 cache", clip_id)
        packed_frames = pack_h264_from_scan(
            video_path, out_cache, scan,
            profile=args.h264_profile,
            crf=args.h264_crf,
            gop=args.h264_gop,
            live_stride=args.live_stride,
            cut_stride=args.cut_stride,
            ffmpeg_override=args.ffmpeg,
            progress_path=progress_path,
            clip_id=clip_id,
        )
    else:
        emit_progress(progress_path, "PACK", 15.0, "Packing JPEG cache", clip_id)
        packed_frames = build_jpeg_pack(
            video_path, out_cache, scan,
            live_stride=args.live_stride, live_q=args.live_q,
            cut_stride=args.cut_stride, cut_q=args.cut_q,
            progress_path=progress_path,
            clip_id=clip_id,
        )

    write_match_manifest(
        out_cache, video_path, scan, packed_frames,
        clip_id=clip_id, title=title, team_a=team_a, team_b=team_b,
        court_spec=args.court_spec,
    )
    emit_progress(progress_path, "PACK", 25.0, "Video scan & cache ready", clip_id)


if __name__ == "__main__":
    main()
