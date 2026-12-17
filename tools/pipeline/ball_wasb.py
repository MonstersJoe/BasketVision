"""WASB-3F temporal basketball detector and Stage 3 ball-handler carrier inference."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import inspect
import math
import os
from pathlib import Path
import pickle
import time
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from .ball_roi import ball_floor_contrast_score
from .config import COURT_L, COURT_W
from vision.jersey import normalize_floor_palette  # noqa: E402


def predict_stage3_carrier_probs_safe(
    on_court_tracks: dict[int, list[tuple[Any, ...]]],
    fwd_h_map: dict[int, np.ndarray],
    handler_onnx_path: Path | None,
    fw: int,
    fh: int,
    fps: float,
    court_size: tuple[float, float] = (COURT_L, COURT_W),
    shots: Sequence[Sequence[int]] | None = None,
) -> dict[int, dict[int, float]] | None:
    """Safely run Stage 3 `ball_handler_net.predict_clip_carrier_probs` if the model and module exist.

    Inputs:
      on_court_tracks: `{frame_idx: list[on-court player tuples]}` (court meters `q[7..8]`, team `q[10]`).
      fwd_h_map: `{frame_idx: 3x3 court-to-image homography}`.
      handler_onnx_path: path to `ball_handler_v1.onnx`, or `None`.
      fw, fh: video frame dimensions in pixels.
      fps: video frame rate in Hz.
      court_size: `(court_l, court_w)` in meters.
      shots: optional list of `[start_frame, end_frame]` broadcast shot bounds for temporal smoothing.

    Returns:
      `{frame_idx: {track_id: calibrated_prob}}` or `None` when disabled/unavailable.
    """
    if handler_onnx_path is None or not Path(handler_onnx_path).is_file():
        return None
    try:
        from ball_handler_net import predict_clip_carrier_probs
    except ImportError as exc:
        print(f"[P4 Pass D Stage 3] ball_handler_net unavailable ({exc}); falling back to Stage 1+2.", flush=True)
        return None

    t0 = time.perf_counter()
    try:
        sig = inspect.signature(predict_clip_carrier_probs)
        kwargs: dict[str, Any] = {
            "tracks_by_frame": on_court_tracks,
            "calibs_by_frame": fwd_h_map,
            "model_path": handler_onnx_path,
            "court_size": court_size,
            "fps": float(fps),
        }
        if "fw" in sig.parameters:
            kwargs["fw"] = int(fw)
        if "fh" in sig.parameters:
            kwargs["fh"] = int(fh)
        if "frame_size" in sig.parameters:
            kwargs["frame_size"] = (int(fw), int(fh))
        if "shots" in sig.parameters and shots is not None:
            kwargs["shots"] = shots
        probs = predict_clip_carrier_probs(**kwargs)
        print(
            f"[P4 Pass D Stage 3] {Path(handler_onnx_path).name} scored {len(probs)} frames "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return probs
    except Exception as exc:
        print(
            f"[P4 Pass D Stage 3] Inference failed ({exc}); falling back gracefully to Stage 1+2.",
            flush=True,
        )
        return None


def run_temporal_ball_wasb3f(
    model_path: Path,
    video_path: Path,
    work_dir: Path,
    shots: Sequence[Sequence[int]],
    trusted_mask: np.ndarray,
    ball_raw_merged: dict[int, list[tuple[Any, ...]]],
    frame_count: int,
    fw: int,
    fh: int,
    fps: float,
    conf_thr: float = 0.45,
    floor_palette: np.ndarray | None = None,
    floor_tols: float | np.ndarray = 20.0,
    force_wasb: bool = False,
) -> int:
    """Run optional Colab-trained 3-frame WASB-3F temporal basketball detector and merge detections.

    ONNX contract (opset 17):
      - Input : `frames`  (B, 9, 288, 512) float32 in [0, 1], RGB triplets (f-step, f, f+step)
      - Output: `heatmap` (B, 1, 288, 512) float32 raw logits (sigmoid peak scaled to full frame pixels)

    Inputs:
      model_path: path to `ball_temporal_wasb3f_v3.onnx`, `ball_temporal_wasb3f_v2.onnx`, or `ball_temporal_wasb3f.onnx`.
      video_path: source video path (pixels fw x fh).
      work_dir: checkpoint directory for `ball_wasb3f_ckpt.pkl`.
      shots: list of [s0, e0] inclusive broadcast frame ranges.
      trusted_mask: bool array length frame_count marking calibrated frames.
      ball_raw_merged: dict[int, list] updated in-place with (gx, gy, bw, bh, cf, contrast_score) tuples [px].
      frame_count, fw, fh, fps: video metadata (frames, px, px, Hz).
      conf_thr: minimum sigmoid heatmap peak probability to accept.
      floor_palette, floor_tols: optional multi-modal OpenCV uint8 Lab court floor palette for relative contrast gating.
      force_wasb: if True, ignore existing `ball_wasb3f_ckpt.pkl` and re-run inference.

    Returns:
      Number of frames that received a merged temporal ball detection.
    """
    import onnxruntime as ort

    t0 = time.perf_counter()
    st = model_path.stat()
    step = 2 if fps >= 45.0 else 1
    shots_sig = [(int(s0), int(e0)) for s0, e0 in shots]
    pal_norm = normalize_floor_palette(floor_palette, floor_tols)
    if pal_norm is not None:
        pal_sig = (
            tuple(np.round(pal_norm[0], 1).ravel().tolist()),
            tuple(np.round(pal_norm[1], 2).ravel().tolist()),
        )
    else:
        tols_arr = np.asarray(floor_tols, dtype=np.float32).ravel()
        pal_sig = ((), tuple(np.round(tols_arr, 2).tolist()))
    trusted_hash = hashlib.sha256(np.ascontiguousarray(trusted_mask, dtype=np.bool_).tobytes()).hexdigest()[:16]
    ckpt_key = (
        "wasb3f_v4_fc",
        model_path.name,
        int(st.st_size),
        int(st.st_mtime),
        int(frame_count),
        int(len(shots)),
        round(float(fps), 3),
        int(step),
        round(float(conf_thr), 4),
        pal_sig,
        trusted_hash,
    )
    ckpt_path = work_dir / "ball_wasb3f_ckpt.pkl"

    def _merge_detections(added_map: dict[int, list[tuple[Any, ...]]]) -> tuple[int, int]:
        """Merge temporally consistent WASB-3F detections into ball_raw_merged.

        Suppresses isolated single-frame mid-confidence (<0.78) blips that have
        no nearby WASB-3F or raw YOLO support within +/- 2*step frames (<=95 px),
        which otherwise break Viterbi stationary-hold bridges.
        """
        n_merged = 0
        n_filtered = 0
        win = 2 * step
        for fi_m, dets_m in added_map.items():
            existing = ball_raw_merged.get(fi_m, ())
            kept: list[tuple[Any, ...]] = []
            for gx, gy, bw, bh, cf, wrm in dets_m:
                if any(
                    math.hypot(gx - ex, gy - ey) < 10.0 and ecf >= cf
                    for ex, ey, _, _, ecf, *_ in existing
                ):
                    continue
                if cf < 0.78:
                    has_support = any(
                        math.hypot(gx - ex, gy - ey) <= 25.0
                        for ex, ey, *_ in existing
                    )
                    if not has_support:
                        for dt in range(-win, win + 1):
                            if dt == 0:
                                continue
                            fj = fi_m + dt
                            if any(
                                math.hypot(gx - nx, gy - ny) <= 95.0
                                for nx, ny, *_ in added_map.get(fj, ())
                            ) or any(
                                math.hypot(gx - nx, gy - ny) <= 95.0
                                for nx, ny, *_ in ball_raw_merged.get(fj, ())
                            ):
                                has_support = True
                                break
                    if not has_support:
                        n_filtered += 1
                        continue
                kept.append((gx, gy, bw, bh, cf, wrm))
            if kept:
                ball_raw_merged.setdefault(fi_m, []).extend(kept)
                n_merged += 1
        return n_merged, n_filtered

    if ckpt_path.is_file() and not force_wasb:
        try:
            with open(ckpt_path, "rb") as f_ck:
                ck = pickle.load(f_ck)
            if isinstance(ck, dict) and ck.get("key") == ckpt_key and ck.get("shots_sig") == shots_sig:
                n_m, n_f = _merge_detections(ck.get("added", {}))
                print(
                    f"[P4 Pass D WASB-3F] Reused cached temporal detections "
                    f"({n_m} merged, {n_f} isolated blips filtered from {model_path.name})",
                    flush=True,
                )
                return n_m
        except Exception as exc:
            print(
                f"[P4 Pass D WASB-3F] WARNING: ignoring unreadable {ckpt_path.name} ({exc}); recomputing.",
                flush=True,
            )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    providers: list[Any] = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "gpu_mem_limit": int(2.0 * 1024**3),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
        )
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    cap = None
    temporal_added: dict[int, list[tuple[Any, ...]]] = {}
    n_targets = 0
    try:
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        inp_name, out_name = inp.name, out.name
        in_h = int(inp.shape[2]) if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0 else 288
        in_w = int(inp.shape[3]) if len(inp.shape) == 4 and isinstance(inp.shape[3], int) and inp.shape[3] > 0 else 512
        dyn_batch = (len(inp.shape) >= 1) and ((not isinstance(inp.shape[0], int)) or inp.shape[0] <= 0)
        batch_sz = 4 if dyn_batch else 1
        print(f"[P4 Pass D WASB-3F] Loaded {model_path.name} ({in_w}x{in_h}, batch={batch_sz}) on {sess.get_providers()[0]}", flush=True)

        triplets_by_end: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        needed_frames: set[int] = set()
        for s0, e0 in shots:
            for fi in range(s0, e0 + 1, step):
                if not trusted_mask[fi]:
                    continue
                f_prev = max(s0, fi - step)
                f_next = min(e0, fi + step)
                triplets_by_end[f_next].append((f_prev, fi, f_next))
                needed_frames.add(f_prev)
                needed_frames.add(fi)
                needed_frames.add(f_next)
                n_targets += 1

        if not needed_frames:
            return 0

        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for WASB-3F temporal inference: {video_path}")

        max_need = min(frame_count - 1, max(needed_frames))
        rgb_full_cache: dict[int, np.ndarray] = {}
        rgb_small_cache: dict[int, np.ndarray] = {}
        batch_tensors: list[np.ndarray] = []
        batch_meta: list[tuple[int, np.ndarray]] = []
        est_d = float(np.clip(fh * 0.022, 10.0, 26.0))
        sx = fw / float(in_w)
        sy = fh / float(in_h)

        def _flush_wasb() -> None:
            if not batch_tensors:
                return
            x_in = np.ascontiguousarray(np.stack(batch_tensors, axis=0), dtype=np.float32)
            logits = sess.run([out_name], {inp_name: x_in})[0]
            for bi, (fi_c, rgb_c) in enumerate(batch_meta):
                hm = logits[bi, 0]
                probs = 1.0 / (1.0 + np.exp(-np.clip(hm, -20.0, 20.0)))
                py_i, px_i = np.unravel_index(int(np.argmax(probs)), probs.shape)
                peak = float(probs[py_i, px_i])
                if peak < conf_thr:
                    continue
                px_f, py_f = float(px_i), float(py_i)
                if 1 <= px_i < in_w - 1 and 1 <= py_i < in_h - 1:
                    patch = probs[py_i - 1:py_i + 2, px_i - 1:px_i + 2].astype(np.float64)
                    patch = np.maximum(0.0, patch - patch.min())
                    s_p = float(patch.sum())
                    if s_p > 1e-8:
                        px_f += float(np.clip((patch[:, 2].sum() - patch[:, 0].sum()) / s_p, -0.5, 0.5))
                        py_f += float(np.clip((patch[2, :].sum() - patch[0, :].sum()) / s_p, -0.5, 0.5))
                gx = float(np.clip(px_f * sx, 0.0, fw - 1.0))
                gy = float(np.clip(py_f * sy, 0.0, fh - 1.0))
                wrm = ball_floor_contrast_score(
                    rgb_c, gx, gy, est_d, est_d, floor_palette=floor_palette, floor_tols=floor_tols
                )
                if peak >= 0.55 or (peak >= conf_thr and wrm >= 0.18):
                    temporal_added[fi_c] = [(gx, gy, est_d, est_d, peak, wrm)]
            batch_tensors.clear()
            batch_meta.clear()

        fidx = 0
        evict_lag = 2 * step + 2
        while fidx <= max_need:
            if fidx in needed_frames:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_full_cache[fidx] = rgb
                rgb_small_cache[fidx] = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
                for f_prev, fi_c, f_next in triplets_by_end.get(fidx, ()):
                    if f_prev in rgb_small_cache and fi_c in rgb_small_cache and f_next in rgb_small_cache:
                        arr = np.concatenate(
                            [
                                rgb_small_cache[f_prev].astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0),
                                rgb_small_cache[fi_c].astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0),
                                rgb_small_cache[f_next].astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0),
                            ],
                            axis=0,
                        )
                        batch_tensors.append(arr)
                        batch_meta.append((fi_c, rgb_full_cache[fi_c]))
                        if len(batch_tensors) >= batch_sz:
                            _flush_wasb()
            else:
                if not cap.grab():
                    break
            old_cut = fidx - evict_lag
            if old_cut in rgb_small_cache:
                rgb_small_cache.pop(old_cut, None)
                rgb_full_cache.pop(old_cut, None)
            fidx += 1

        _flush_wasb()
    finally:
        if cap is not None:
            cap.release()
        del sess
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tmp_w = ckpt_path.with_suffix(".tmp")
    try:
        with open(tmp_w, "wb") as f_out:
            pickle.dump({"key": ckpt_key, "shots_sig": shots_sig, "added": temporal_added}, f_out, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_w, ckpt_path)
    finally:
        if tmp_w.exists():
            try:
                tmp_w.unlink()
            except OSError:
                pass

    n_merged, n_filtered = _merge_detections(temporal_added)
    print(
        f"[P4 Pass D WASB-3F] Detected {len(temporal_added)}/{n_targets} frames "
        f"(merged {n_merged}, {n_filtered} isolated blips filtered) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return n_merged
