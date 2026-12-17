"""Pass D orchestration: WASB-3F -> Stage 1 pre-solve -> rescan_v3 -> Stage 3 -> 3D solve -> BVENT001."""

from __future__ import annotations

from collections import Counter
import math
import os
from pathlib import Path
import pickle
import struct
import time
from typing import Any

import cv2
import numpy as np
import torch

from .ball_roi import (
    ball_floor_contrast_score,
    compute_rescan_v3_cache_key,
    filter_rescan_v3_temporal_gate,
    infer_rescan_frame_steps,
    plan_rescan_v3_jobs,
)
from .ball_wasb import predict_stage3_carrier_probs_safe, run_temporal_ball_wasb3f
from .config import (
    COURT_L,
    COURT_W,
    PROJECT,
    RESCAN_CKPT_VERSION,
    RESCAN_V3_CROP_H,
    RESCAN_V3_CROP_W,
    RESCAN_V3_GATE_HIGH_CF,
    RESCAN_V3_GATE_HIGH_WARMTH,
    RESCAN_V3_GATE_RADIUS_PX,
    RESCAN_V3_GATE_VERY_HIGH_CF,
    RESCAN_V3_LONG_GAP_S,
    RESCAN_V3_MIN_GAP_S,
    emit_progress,
    resolve_ball_handler_onnx,
    resolve_wasb_temporal_onnx,
)
from .detectors import UniversalBasketballDetector
from .frame_io import iter_rescan_frames_bgr
from vision.ball import solve_clip_balls  # noqa: E402


def _run_pass_d_and_write_entities(
    video_path: Path,
    cache_dir: Path,
    work_dir: Path,
    detector_model: str,
    reuse_balls: bool,
    progress_path: Path | None,
    clip_id: str,
    frame_count: int,
    fw: int,
    fh: int,
    fps: float,
    shots: list[list[int]],
    trusted_mask: np.ndarray,
    fwd_h_map: dict[int, np.ndarray],
    ball_raw: dict[int, list[tuple[Any, ...]]],
    on_court_tracks: dict[int, list[tuple[Any, ...]]],
    assigned_intervals: list[tuple[int, int, int, int, str]],
    tot_f: int,
    t_all: float,
    ball_temporal_onnx: str = "",
    ball_handler_onnx: str = "",
    force_rescan: bool = False,
    force_wasb: bool = False,
    floor_palette: np.ndarray | None = None,
    floor_tols: float | np.ndarray = 20.0,
) -> None:
    """Execute Pass D (WASB-3F -> Stage 1 pre-solve -> rescan_v3 -> Stage 3 -> final 3D solve) & write BVENT001."""
    # =========================================================================
    # PASS D: WASB-3F FIRST -> Stage 2 rescan_v3 (frames.mjpg O(1) + anti-FP)
    #         -> Stage 3 Ball-Handler Net -> Final 3D Solver -> entities.bvbin
    # =========================================================================
    emit_progress(progress_path, "BALL", 92.0, "Tracking basketball & writing ClipBundle", clip_id)
    ent_final = cache_dir / "entities.bvbin"
    balls_out: list[tuple[Any, ...]] | None = None
    if reuse_balls and ent_final.is_file():
        raw_e = ent_final.read_bytes()
        if len(raw_e) >= 24:
            emagic, efc, enid, enball, _ = struct.unpack_from("<8sIIII", raw_e, 0)
            bpos = 24 + enid * 24
            if emagic == b"BVENT001" and efc == frame_count and enball > 0 and bpos + enball * 28 <= len(raw_e):
                balls_out = [struct.unpack_from("<IfffffB3x", raw_e, bpos + i * 28) for i in range(enball)]
                print(f"[P4 Pass D] Reused {len(balls_out)} ball records from existing entities.bvbin", flush=True)

    if balls_out is None:
        t_ball = time.perf_counter()
        step = 2 if fps >= 45.0 else 1
        shots_sig = [(int(s0), int(e0)) for s0, e0 in shots]
        ball_raw_merged: dict[int, list[tuple[Any, ...]]] = {fi: list(blist) for fi, blist in ball_raw.items()}

        # ---------------------------------------------------------------------
        # D1: Run WASB-3F 3-frame temporal detector FIRST (auto-resolving v3 -> v2 -> v1)
        # ---------------------------------------------------------------------
        temporal_path = resolve_wasb_temporal_onnx(ball_temporal_onnx)

        if temporal_path is not None:
            run_temporal_ball_wasb3f(
                model_path=temporal_path,
                video_path=video_path,
                work_dir=work_dir,
                shots=shots,
                trusted_mask=trusted_mask,
                ball_raw_merged=ball_raw_merged,
                frame_count=frame_count,
                fw=fw,
                fh=fh,
                fps=fps,
                floor_palette=floor_palette,
                floor_tols=floor_tols,
                force_wasb=force_wasb,
            )

        # ---------------------------------------------------------------------
        # D2: Stage 2 (rescan_v3): Stage 1 pre-solve -> >0.35s gap-only 1:1 ROI
        #     via O(1) frames.mjpg seek + strict temporal anti-FP gate
        # ---------------------------------------------------------------------
        t_rescan = time.perf_counter()
        wasb3f_ckpt_path = work_dir / "ball_wasb3f_ckpt.pkl"
        rescan_key = compute_rescan_v3_cache_key(
            frame_count=frame_count,
            raw_ball_len=len(ball_raw),
            shots=shots,
            wasb3f_ckpt_path=wasb3f_ckpt_path,
            on_court_tracks=on_court_tracks,
            temporal_enabled=(temporal_path is not None),
        )
        rescan_ckpt = work_dir / "ball_rescan_ckpt.pkl"
        rescan_loaded = False
        if rescan_ckpt.is_file() and not force_rescan:
            try:
                with open(rescan_ckpt, "rb") as rf:
                    rck = pickle.load(rf)
                if (
                    rck.get("version") == RESCAN_CKPT_VERSION
                    and rck.get("key") == rescan_key
                    and rck.get("shots_sig") == shots_sig
                ):
                    cached_added = rck.get("added", {})
                    for fi_r, bl_r in cached_added.items():
                        ball_raw_merged.setdefault(fi_r, []).extend(bl_r)
                    n_k = int(rck.get("n_kept_hits", sum(len(v) for v in cached_added.values())))
                    n_rj = int(rck.get("n_rejected_hits", 0))
                    print(
                        f"[P4 Pass D Stage 2] Reused cached {RESCAN_CKPT_VERSION} ROI rescan "
                        f"({len(cached_added)} frames, kept={n_k}, rejected={n_rj})",
                        flush=True,
                    )
                    rescan_loaded = True
                else:
                    print(
                        f"[P4 Pass D Stage 2] Invalidating stale ball_rescan_ckpt.pkl "
                        f"(version={rck.get('version')!r}; expected {RESCAN_CKPT_VERSION})",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[P4 Pass D Stage 2] WARNING: ignoring unreadable {rescan_ckpt.name} ({exc}); recomputing.",
                    flush=True,
                )
                rescan_loaded = False

        if not rescan_loaded:
            t_pre = time.perf_counter()
            pre_balls, _pre_stats = solve_clip_balls(
                shots=shots,
                ball_raw=ball_raw_merged,
                fwd_h_map=fwd_h_map,
                all_frame_tracks=on_court_tracks,
                fw=fw,
                fh=fh,
                fps=fps,
                court_l=COURT_L,
                court_w=COURT_W,
            )
            cw = min(RESCAN_V3_CROP_W, fw)
            ch = min(RESCAN_V3_CROP_H, fh)
            rescan_jobs, n_gaps, n_miss_f = plan_rescan_v3_jobs(
                shots=shots,
                pre_balls=pre_balls,
                trusted_mask=trusted_mask,
                on_court_tracks=on_court_tracks,
                fw=fw,
                fh=fh,
                fps=fps,
                step=step,
                min_gap_s=RESCAN_V3_MIN_GAP_S,
                long_gap_s=RESCAN_V3_LONG_GAP_S,
                cw=cw,
                ch=ch,
            )
            print(
                f"[P4 Pass D Stage 2] Pre-solve ({len(pre_balls)} balls in {time.perf_counter() - t_pre:.1f}s) -> "
                f"{n_gaps} remaining >{RESCAN_V3_MIN_GAP_S:.2f}s mid-shot gaps "
                f"({n_miss_f} missing f, {len(rescan_jobs)} sampled f, "
                f"{sum(len(v) for v in rescan_jobs.values())} {cw}x{ch} crops)",
                flush=True,
            )

            rescan_raw: dict[int, list[tuple[Any, ...]]] = {}
            src_counts: Counter[str] = Counter()
            if rescan_jobs:
                det_ball = UniversalBasketballDetector(
                    detector_model,
                    PROJECT / "bin/data/models/e_bard_yolov8n.onnx",
                    imgsz=960,
                )
                try:
                    rb_meta: list[tuple[int, int, int, np.ndarray]] = []
                    rb_bgr: list[np.ndarray] = []
                    rb_rgb: list[np.ndarray] = []

                    def flush_ball_batch() -> None:
                        if not rb_meta:
                            return
                        all_cands = det_ball.detect_ball_crops_batch(rb_bgr, rb_rgb)
                        for (fi, x0, y0, rgb_full), cands in zip(rb_meta, all_cands):
                            existing = ball_raw_merged.get(fi, ())
                            prev_raw = rescan_raw.get(fi, [])
                            for bx, by, bw, bh, cf in cands:
                                gx, gy = bx + x0, by + y0
                                wrm = ball_floor_contrast_score(
                                    rgb_full, gx, gy, bw, bh, floor_palette=floor_palette, floor_tols=floor_tols
                                )
                                if not ((cf >= 0.18 and wrm >= 0.20) or cf >= 0.45):
                                    continue
                                cf_out = max(float(cf * 0.90), 0.45) if cf >= 0.45 else float(cf * 0.90)
                                if any(
                                    math.hypot(gx - ex, gy - ey) < 8.0 and ecf >= cf_out
                                    for ex, ey, _, _, ecf, *_ in existing
                                ):
                                    continue
                                dup_idx = next(
                                    (
                                        idx_d
                                        for idx_d, (ax, ay, _, _, _acf, *_) in enumerate(prev_raw)
                                        if math.hypot(gx - ax, gy - ay) < 8.0
                                    ),
                                    None,
                                )
                                if dup_idx is not None:
                                    if cf_out > prev_raw[dup_idx][4]:
                                        prev_raw[dup_idx] = (gx, gy, bw, bh, cf_out, wrm)
                                    continue
                                prev_raw.append((gx, gy, bw, bh, cf_out, wrm))
                            if prev_raw:
                                rescan_raw[fi] = prev_raw
                        rb_meta.clear()
                        rb_bgr.clear()
                        rb_rgb.clear()

                    for fidx, bgr, src_tag in iter_rescan_frames_bgr(
                        target_frames=sorted(rescan_jobs.keys()),
                        cache_dir=cache_dir,
                        video_path=video_path,
                        frame_count=frame_count,
                        expected_wh=(fw, fh),
                    ):
                        src_counts[src_tag] += 1
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        for x0, y0 in rescan_jobs[fidx]:
                            rb_meta.append((fidx, x0, y0, rgb))
                            rb_bgr.append(bgr[y0:y0 + ch, x0:x0 + cw])
                            rb_rgb.append(rgb[y0:y0 + ch, x0:x0 + cw])
                            if len(rb_meta) >= 16:
                                flush_ball_batch()
                    flush_ball_batch()
                finally:
                    del det_ball
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            n_raw_hits = sum(len(v) for v in rescan_raw.values())
            rescan_frame_steps = infer_rescan_frame_steps(rescan_jobs.keys(), step)
            rescan_kept, n_kept_hits, n_rej_hits = filter_rescan_v3_temporal_gate(
                rescan_raw=rescan_raw,
                neighbor_dets=ball_raw_merged,
                step=step,
                radius_px=RESCAN_V3_GATE_RADIUS_PX,
                high_cf_thr=RESCAN_V3_GATE_HIGH_CF,
                high_warmth_thr=RESCAN_V3_GATE_HIGH_WARMTH,
                very_high_cf_thr=RESCAN_V3_GATE_VERY_HIGH_CF,
                frame_steps=rescan_frame_steps,
            )
            for fi_k, dets_k in rescan_kept.items():
                ball_raw_merged.setdefault(fi_k, []).extend(dets_k)

            src_summary = ",".join(f"{k}={v}" for k, v in sorted(src_counts.items())) or "none"
            tmp_r = rescan_ckpt.with_suffix(".tmp")
            try:
                with open(tmp_r, "wb") as rf:
                    pickle.dump(
                        {
                            "version": RESCAN_CKPT_VERSION,
                            "key": rescan_key,
                            "frame_count": int(frame_count),
                            "raw_len": int(len(ball_raw)),
                            "shots_len": int(len(shots)),
                            "shots_sig": shots_sig,
                            "n_gaps": int(n_gaps),
                            "n_gap_frames": int(len(rescan_jobs)),
                            "n_raw_hits": int(n_raw_hits),
                            "n_kept_hits": int(n_kept_hits),
                            "n_rejected_hits": int(n_rej_hits),
                            "frame_source": src_summary,
                            "added": rescan_kept,
                        },
                        rf,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                os.replace(tmp_r, rescan_ckpt)
            finally:
                if tmp_r.exists():
                    try:
                        tmp_r.unlink()
                    except OSError:
                        pass
            print(
                f"[P4 Pass D Stage 2] {RESCAN_CKPT_VERSION} ({src_summary}): "
                f"raw_hits={n_raw_hits}, kept={n_kept_hits} ({len(rescan_kept)} frames), "
                f"rejected={n_rej_hits} in {time.perf_counter() - t_rescan:.1f}s",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # D3: Stage 3 (Optional Calibrated Ball-Handler Net — Post-Stage-1 Only)
        # ---------------------------------------------------------------------
        handler_path = resolve_ball_handler_onnx(ball_handler_onnx)
        carrier_probs_by_frame = predict_stage3_carrier_probs_safe(
            on_court_tracks=on_court_tracks,
            fwd_h_map=fwd_h_map,
            handler_onnx_path=handler_path,
            fw=fw,
            fh=fh,
            fps=fps,
            court_size=(COURT_L, COURT_W),
            shots=shots,
        )

        # ---------------------------------------------------------------------
        # D4: Final Stage 1 3D Solver (+ strictly post-Stage-1 Stage 3 gap fill)
        # ---------------------------------------------------------------------
        balls_out, b_stats = solve_clip_balls(
            shots=shots,
            ball_raw=ball_raw_merged,
            fwd_h_map=fwd_h_map,
            all_frame_tracks=on_court_tracks,
            fw=fw,
            fh=fh,
            fps=fps,
            court_l=COURT_L,
            court_w=COURT_W,
            carrier_probs_by_frame=carrier_probs_by_frame,
        )
        print(
            f"[P4 Pass D 3D] carried={b_stats.get('carried', 0)} ballistic={b_stats.get('ballistic', 0)} "
            f"air_interp={b_stats.get('air_interp', 0)} bridged={b_stats.get('bridged', 0)} "
            f"stage3_bridged={b_stats.get('stage3_bridged', 0)} in {time.perf_counter() - t_ball:.1f}s",
            flush=True,
        )

    assert balls_out is not None
    clean_intervals = sorted(
        (
            (int(tid), int(first_f), int(last_f), int(tm_id), str(jersey))
            for tid, first_f, last_f, tm_id, jersey in assigned_intervals
            if int(tid) >= 0 and int(first_f) <= int(last_f) and int(tm_id) in (1, 2) and str(jersey).strip()
        ),
        key=lambda rec: (rec[0], rec[1], rec[2]),
    )
    ent_tmp = cache_dir / "entities.bvbin.tmp"
    try:
        with open(ent_tmp, "wb", buffering=2 * 1024 * 1024) as f_out:
            f_out.write(struct.pack("<8sIIII", b"BVENT001", frame_count, len(clean_intervals), len(balls_out), 0))
            for tid, first_f, last_f, tm_id, jersey in clean_intervals:
                jb = jersey.encode("ascii", errors="ignore")[:8].ljust(8, b"\x00")
                f_out.write(struct.pack("<iiiB3x8s", int(tid), int(first_f), int(last_f), int(tm_id), jb))
            for fi, cx, cy, ix, iy, cf, est in balls_out:
                f_out.write(struct.pack("<IfffffB3x", int(fi), float(cx), float(cy), float(ix), float(iy), float(cf), int(est)))
        os.replace(ent_tmp, ent_final)
    finally:
        if ent_tmp.exists():
            try:
                ent_tmp.unlink()
            except OSError:
                pass

    emit_progress(progress_path, "FINALIZE", 99.0, "ClipBundle finalized", clip_id)
    print(
        f"[P4 Pass D DONE] entities.bvbin={ent_final.stat().st_size/1024**2:.2f} MiB "
        f"(id_intervals={len(clean_intervals)}), "
        f"balls={len(balls_out)}/{tot_f} ({100*len(balls_out)/max(1,tot_f):.1f}%), "
        f"Pass BCD elapsed={(time.perf_counter()-t_all)/60:.2f} min",
        flush=True,
    )
