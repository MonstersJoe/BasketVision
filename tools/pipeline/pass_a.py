"""Stage P2 (--pass a): Pure image-space sequential detection, RTMPose, and 6 Hz crop shards."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from typing import Any

import cv2
import numpy as np
import torch

from .ball_roi import ball_floor_contrast_score
from .config import PROJECT, box_iou, emit_progress
from .detectors import (
    RTMPoseBatchCUDA,
    UniversalBasketballDetector,
    extract_body_196x98,
    locate_foot_damped,
    warp_torso_96,
)
from .team_color import extract_torso_lab, sample_frame_floor_labs_uncalibrated
from vision.jersey import fit_multimodal_floor_palette  # noqa: E402


def run_pass_a(
    video_path: Path,
    cache_dir: Path,
    work_dir: Path,
    detector_model: str,
    stride: int,
    force_a: bool,
    progress_path: Path | None,
) -> dict[str, Any]:
    """Stage P2: Pure image-space detection + batched RTMPose + 6 Hz crop shards (zero calib dependency)."""
    shard_dir = work_dir / "crop_shards"
    work_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cache_dir / "match.json").read_text(encoding="utf-8"))
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    clip_id = str(manifest.get("clipId", cache_dir.name))
    frame_count = int(meta["frames"])
    fps = float(meta["fps"])
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    if stride <= 0:
        stride = 2 if fps >= 45.0 else 1

    shots = [[int(s), int(e)] for s, e in manifest.get("shots", [])]
    if not shots:
        shots = [[0, max(0, frame_count - 1)]]

    sample_mask = np.zeros(frame_count, dtype=np.bool_)
    for s0, e0 in shots:
        s0, e0 = max(0, s0), min(frame_count - 1, e0)
        sample_mask[s0:e0 + 1:stride] = True
        sample_mask[s0] = True
        sample_mask[e0] = True
    n_sample = int(sample_mask.sum())
    crop_mod = max(1, int(round((fps / stride) / 6.0)))  # ~6 Hz crop sampling

    shots_hash = hashlib.sha256(json.dumps(shots, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    video_path_sig = str(video_path.resolve())
    det_model_sig = str(detector_model or "ebard").strip()
    if det_model_sig.lower() != "ebard":
        dp = Path(det_model_sig)
        if not dp.is_absolute():
            dp = dp.resolve() if dp.is_file() else (PROJECT / dp)
        det_model_sig = str(dp.resolve()) if dp.exists() else det_model_sig

    def _unlink_stale_shards() -> None:
        for stale in list(shard_dir.glob("shard_*.pkl")) + list(shard_dir.glob("shard_*.tmp")):
            try:
                stale.unlink()
            except OSError as exc:
                print(f"[P2 Pass A] WARNING: failed to unlink stale shard {stale.name}: {exc}", flush=True)

    pass_a_ckpt = work_dir / "pass_a_ckpt.pkl"
    det_by_frame: dict[int, list[tuple[Any, ...]]] = {}
    raw_counts: dict[int, int] = {}
    ball_raw: dict[int, list[tuple[Any, ...]]] = {}
    resume_from, next_shard = 0, 0
    if force_a:
        _unlink_stale_shards()
    elif pass_a_ckpt.is_file():
        try:
            with open(pass_a_ckpt, "rb") as f:
                ck = pickle.load(f)
            sig_ok = (
                isinstance(ck, dict)
                and int(ck.get("schema", 1)) == 2
                and int(ck.get("frame_count", -1)) == frame_count
                and int(ck.get("stride", -1)) == stride
                and ck.get("detector_model") == det_model_sig
                and ck.get("shots_hash") == shots_hash
                and ck.get("video_path") == video_path_sig
                and isinstance(ck.get("det_by_frame"), dict)
                and isinstance(ck.get("raw_counts"), dict)
                and isinstance(ck.get("ball_raw"), dict)
            )
            if sig_ok:
                det_by_frame = ck["det_by_frame"]
                raw_counts = ck["raw_counts"]
                ball_raw = ck["ball_raw"]
                resume_from = int(ck["next_frame"])
                next_shard = int(ck["next_shard"])
                print(f"[P2 Pass A] Resumed at frame {resume_from}/{frame_count} ({len(det_by_frame)}/{n_sample} frames)", flush=True)
            else:
                print(
                    f"[P2 Pass A] Invalidating stale {pass_a_ckpt.name} "
                    f"(schema/detector/stride/shots/video mismatch); restarting from frame 0.",
                    flush=True,
                )
                _unlink_stale_shards()
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, KeyError, TypeError) as exc:
            print(f"[P2 Pass A] WARNING: corrupt {pass_a_ckpt.name} ({exc}); rebuilding from frame 0.", flush=True)
            _unlink_stale_shards()

    if resume_from >= frame_count:
        return {"det_by_frame": det_by_frame, "raw_counts": raw_counts, "ball_raw": ball_raw, "stride": stride}

    emit_progress(progress_path, "DETECT", 26.0, "Detecting players & poses (GPU)", clip_id)
    detector = None
    pose_net = None
    cap = None
    t0 = time.perf_counter()
    try:
        detector = UniversalBasketballDetector(detector_model, PROJECT / "bin/data/models/e_bard_yolov8n.onnx", imgsz=960)
        pose_net = RTMPoseBatchCUDA(PROJECT / "bin/data/models/rtmpose_halpe26.onnx", max_batch=32)

        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        # Sequential skip to resume_from guarantees exact frame numbering even on non-keyframe cuts
        fidx = 0
        while fidx < resume_from:
            if not cap.grab():
                break
            fidx += 1

        buf_fi: list[int] = []
        buf_bgr: list[np.ndarray] = []
        buf_rgb: list[np.ndarray] = []
        sh_torsos: list[bytes] = []
        sh_bodies: list[bytes] = []
        pass_a_floor_samples: list[np.ndarray] = []
        pass_a_floor_pal: tuple[np.ndarray, np.ndarray] | None = None
        floor_pal_milestones = (8, 24, 64, 160, 320)
        next_floor_milestone_idx = 0
        done_det = len(det_by_frame)

        def flush_shard() -> None:
            nonlocal next_shard
            if not sh_torsos:
                return
            sp = shard_dir / f"shard_{next_shard:04d}.pkl"
            sp_tmp = sp.with_suffix(".pkl.tmp")
            try:
                with open(sp_tmp, "wb") as sf:
                    pickle.dump({"torsos": list(sh_torsos), "bodies": list(sh_bodies)}, sf, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(sp_tmp, sp)
            finally:
                if sp_tmp.exists():
                    try:
                        sp_tmp.unlink()
                    except OSError:
                        pass
            sh_torsos.clear()
            sh_bodies.clear()
            next_shard += 1

        def flush_batch() -> None:
            nonlocal done_det, pass_a_floor_pal, next_floor_milestone_idx
            if not buf_fi:
                return
            det_res = detector.detect_batch(buf_bgr, buf_rgb)
            # Update lightweight running multi-modal floor palette from uncalibrated near-foot floor patches
            if len(pass_a_floor_samples) < 400:
                for _fi_s, rgb_s, (pl_s, _, _) in zip(buf_fi, buf_rgb, det_res):
                    if pl_s:
                        fl_pts = sample_frame_floor_labs_uncalibrated(rgb_s, pl_s)
                        if len(fl_pts) > 0:
                            pass_a_floor_samples.append(fl_pts)
                n_fl_samp = len(pass_a_floor_samples)
                should_refit_pal = (pass_a_floor_pal is None)
                while next_floor_milestone_idx < len(floor_pal_milestones) and n_fl_samp >= floor_pal_milestones[next_floor_milestone_idx]:
                    should_refit_pal = True
                    next_floor_milestone_idx += 1
                if pass_a_floor_samples and should_refit_pal:
                    stacked_fl = np.vstack(pass_a_floor_samples)
                    if len(stacked_fl) >= 24:
                        pass_a_floor_pal = fit_multimodal_floor_palette(stacked_fl, max_clusters=3)
            fl_c = pass_a_floor_pal[0] if pass_a_floor_pal is not None else None
            fl_t: float | np.ndarray = pass_a_floor_pal[1] if pass_a_floor_pal is not None else 20.0

            pose_inputs: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []
            pose_meta: list[tuple[int, int]] = []
            per_slot: list[tuple[int, np.ndarray, list[tuple[float, float, float, float, float]], int]] = []
            for bi, (fi, rgb, (players, balls, n_raw)) in enumerate(zip(buf_fi, buf_rgb, det_res)):
                if balls:
                    ball_raw[fi] = [
                        (bx, by, bw, bh, cf, ball_floor_contrast_score(rgb, bx, by, bw, bh, floor_palette=fl_c, floor_tols=fl_t))
                        for bx, by, bw, bh, cf in balls
                    ]
                for ci, (bx, by, bw, bh, cf) in enumerate(players):
                    pose_inputs.append((rgb, (bx, by, bw, bh)))
                    pose_meta.append((bi, ci))
                per_slot.append((fi, rgb, players, n_raw))

            pts_all, sc_all = pose_net.infer_crops(pose_inputs)
            pose_by_slot: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
            for pi, (bi, ci) in enumerate(pose_meta):
                pose_by_slot[bi][ci] = (pts_all[pi], sc_all[pi])

            for bi, (fi, rgb, players, n_raw) in enumerate(per_slot):
                final_p: list[tuple[Any, ...]] = []
                sample_crop = ((fi // max(1, stride)) % crop_mod == 0)
                for ci, (bx, by, bw, bh, cf) in enumerate(players):
                    pts, sc = pose_by_slot[bi][ci]
                    fx, fy = locate_foot_damped((bx, by, bw, bh), pts, sc, players, ci)
                    torso, is_pose = warp_torso_96(rgb, (bx, by, bw, bh), pts, sc)
                    body = extract_body_196x98(rgb, (bx, by, bw, bh))
                    lab_med = extract_torso_lab(
                        rgb, (bx, by, bw, bh), torso if is_pose else None, body,
                        floor_palette=fl_c, floor_tols=fl_t, is_pose=is_pose,
                    )
                    crop_ref = None
                    if sample_crop and bh >= 34.0 and bw >= 12.0:
                        overlapped = any(cj != ci and box_iou((bx, by, bw, bh), players[cj][:4]) >= 0.32 for cj in range(len(players)))
                        if not overlapped:
                            if torso is not None and body is not None:
                                ok_t, enc_t = cv2.imencode(".jpg", torso[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
                                ok_b, enc_b = cv2.imencode(".jpg", body[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 94])
                                if ok_t and ok_b:
                                    crop_ref = (next_shard, len(sh_torsos), 1 if is_pose else 0)
                                    sh_torsos.append(enc_t.tobytes())
                                    sh_bodies.append(enc_b.tobytes())
                                    if len(sh_torsos) >= 2500:
                                        flush_shard()
                    # Schema v2 image-space 9-tuple: (bx, by, bw, bh, fx, fy, cf, lab_med, crop_ref)
                    final_p.append((bx, by, bw, bh, fx, fy, cf, lab_med, crop_ref))
                det_by_frame[fi] = final_p
                raw_counts[fi] = int(n_raw)
                done_det += 1

            buf_fi.clear()
            buf_bgr.clear()
            buf_rgb.clear()

        def save_ckpt(nf: int) -> None:
            flush_shard()
            tmp = pass_a_ckpt.with_suffix(".tmp")
            try:
                with open(tmp, "wb") as f:
                    pickle.dump({
                        "schema": 2,
                        "frame_count": frame_count,
                        "stride": stride,
                        "detector_model": det_model_sig,
                        "shots_hash": shots_hash,
                        "video_path": video_path_sig,
                        "det_by_frame": det_by_frame,
                        "raw_counts": raw_counts,
                        "ball_raw": ball_raw,
                        "next_frame": int(nf),
                        "next_shard": next_shard,
                    }, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, pass_a_ckpt)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

        while fidx < frame_count:
            if sample_mask[fidx]:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                buf_fi.append(fidx)
                buf_bgr.append(bgr)
                buf_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if len(buf_fi) >= 8:
                    flush_batch()
                    if done_det % 600 < 8:
                        frac = min(1.0, done_det / max(n_sample, 1))
                        emit_progress(progress_path, "DETECT", 26.0 + 28.0 * frac,
                                      f"Detecting players & poses ({int(frac * 100)}%)", clip_id)
                    if done_det % 3000 < 8:
                        dt = time.perf_counter() - t0
                        print(
                            f"  [P2 Pass A] frame {fidx}/{frame_count} ({100*fidx/max(1,frame_count):.1f}%) "
                            f"det={done_det}/{n_sample} {done_det/max(dt,1e-3):.1f} fps (shards={next_shard})",
                            flush=True,
                        )
            else:
                if not cap.grab():
                    break
            fidx += 1
            if fidx % 45000 == 0:
                flush_batch()
                save_ckpt(fidx)
                print(f"  [P2 Pass A] Checkpoint saved @ frame {fidx}", flush=True)

        flush_batch()
        if fidx < frame_count:
            print(
                f"[P2 Pass A] WARNING: video decode stopped early at frame {fidx}/{frame_count}; "
                f"saving partial checkpoint at next_frame={fidx} (not marked complete).",
                flush=True,
            )
            save_ckpt(fidx)
        else:
            save_ckpt(frame_count)
    finally:
        if cap is not None:
            cap.release()
        if detector is not None:
            del detector
        if pose_net is not None:
            del pose_net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    emit_progress(progress_path, "DETECT", 54.0, "Player detection & poses complete", clip_id)
    print(
        f"[P2 Pass A DONE] {len(det_by_frame)} frames, {len(ball_raw)} ball frames, "
        f"{next_shard} crop shards in {(time.perf_counter() - t0)/60:.2f} min",
        flush=True,
    )
    return {"det_by_frame": det_by_frame, "raw_counts": raw_counts, "ball_raw": ball_raw, "stride": stride}
