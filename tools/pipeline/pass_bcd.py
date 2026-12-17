"""Stage P4 (--pass bcd): Re-projection, team Lab 2-means, ByteTrack, Pass C v4/v3, and Pass D."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import pickle
import re
import struct
import time
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from .config import (
    COURT_L,
    COURT_MARGIN,
    COURT_W,
    PROJECT,
    _infer_game_date,
    box_iou,
    emit_progress,
    ensure_distinct_team_hexes,
    lab_to_readable_hex,
    load_calib_full,
    load_existing_pass_bc_outputs,
    project_pt,
    write_json_atomic,
)
from .ocr_reid import dino_sim, extract_dinov2_embeddings, run_ppocr_batch
from .pass_d import _run_pass_d_and_write_entities
from .quarters import detect_halftime_q3_start_frame, detect_quarters_and_ot
from .team_color import (
    align_cluster_polarity_pre_pass_b,
    cluster_team_labs_2means,
    estimate_game_floor_palette,
    extract_uniform_lab,
    team_margin_score,
)
from .tracking_bytetrack import track_shot_bytetrack
from .tracking_smoothing import encode_track_flags, select_on_court_indices
from jersey_v3_model import (  # noqa: E402
    ConvNeXtJerseyReaderV3Local,
    JERSEY_SIZE,
    LABELS,
    LABEL_TO_IDX,
    predict_probs,
    to_structural_v3,
)
from vision.jersey import DARK_TEAM_L_THRESHOLD, run_pass_c_v4  # noqa: E402


def run_pass_bcd(
    video_path: Path,
    cache_dir: Path,
    work_dir: Path,
    detector_model: str,
    jersey_ckpt: Path,
    force_c: bool,
    reuse_balls: bool,
    progress_path: Path | None,
    ball_temporal_onnx: str = "",
    jersey_v4_onnx: str = "",
    roster_prior: str = "auto",
    pass_c_version: str = "v4",
    ball_handler_onnx: str = "",
    only_pass_d: bool = False,
    force_rescan: bool = False,
    force_wasb: bool = False,
    game_date: str = "",
    kp_model: str = "",
) -> None:
    """Stage P4: Re-project through calib.bvbin + Lab 2-means + Polarity + ByteTrack + Jersey Specialist v4 + Ball ROI."""
    t_all = time.perf_counter()
    shard_dir = work_dir / "crop_shards"
    manifest_path = cache_dir / "match.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    clip_id = str(manifest.get("clipId", cache_dir.name))
    team_a_code = str(manifest.get("teamA", "HOME")) or "HOME"
    team_b_code = str(manifest.get("teamB", "AWAY")) or "AWAY"
    eff_game_date = _infer_game_date(game_date, manifest=manifest, clip_id=clip_id, video_path=video_path)
    print(f"[P4 Models] game_date={eff_game_date or 'auto'}", flush=True)
    shots = [[int(s), int(e)] for s, e in manifest.get("shots", [])]
    quarters = manifest.get("quarters") or [{"name": "CLIP", "startFrame": 0, "endFrame": int(meta["frames"]) - 1}]
    fps = float(meta["fps"])
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0

    frame_count, fw, fh, trusted_mask, fwd_h_map, i2c_map, rms_arr = load_calib_full(cache_dir / "calib.bvbin")
    shots = [
        [max(0, int(s)), min(frame_count - 1, int(e))]
        for s, e in shots
        if max(0, int(s)) <= min(frame_count - 1, int(e))
    ]
    shots.sort(key=lambda se: (se[0], se[1]))
    if not shots:
        shots = [[0, max(0, frame_count - 1)]]

    pass_a_ckpt = work_dir / "pass_a_ckpt.pkl"
    if not pass_a_ckpt.is_file():
        raise RuntimeError(f"Missing Pass A checkpoint: {pass_a_ckpt}")
    try:
        with open(pass_a_ckpt, "rb") as f:
            ck_a = pickle.load(f)
        if not isinstance(ck_a, dict) or not all(k in ck_a for k in ("det_by_frame", "raw_counts", "ball_raw")):
            raise ValueError("missing required Pass A keys")
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Corrupt or unreadable Pass A checkpoint {pass_a_ckpt} ({exc}); re-run Stage P2 with --force-a.") from exc
    raw_dets = ck_a["det_by_frame"]
    raw_counts_in = ck_a["raw_counts"]
    ball_raw = ck_a["ball_raw"]
    stride = int(ck_a.get("stride", 2 if fps >= 45.0 else 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Estimate game-specific 1-3 cluster multi-modal OpenCV Lab floor palette (captures NBA Cup floors)
    floor_pal_pair = estimate_game_floor_palette(
        cache_dir=cache_dir,
        video_path=video_path,
        shard_dir=shard_dir,
        fwd_h_map=fwd_h_map,
        raw_dets=raw_dets,
        frame_count=frame_count,
        fw=fw,
        fh=fh,
        max_clusters=3,
    )
    floor_palette = floor_pal_pair[0] if floor_pal_pair is not None else None
    floor_tols: float | np.ndarray = floor_pal_pair[1] if floor_pal_pair is not None else 20.0
    if floor_palette is not None:
        pal_desc = ", ".join(f"({c[0]:.0f},{c[1]:.0f},{c[2]:.0f})" for c in floor_palette)
        print(f"[P4 Floor Palette] {len(floor_palette)} OpenCV Lab cluster(s): {pal_desc}", flush=True)

    if only_pass_d:
        reused_bc = load_existing_pass_bc_outputs(cache_dir, frame_count, trusted_mask)
        if reused_bc is not None:
            on_court_tracks, assigned_intervals, tot_f = reused_bc
            print(
                f"[P4 --only-pass-d] Reusing existing Pass B tracks ({len(on_court_tracks)} frames) "
                f"& Pass C jersey intervals ({len(assigned_intervals)}) bit-for-bit",
                flush=True,
            )
            _run_pass_d_and_write_entities(
                video_path=video_path,
                cache_dir=cache_dir,
                work_dir=work_dir,
                detector_model=detector_model,
                reuse_balls=reuse_balls,
                progress_path=progress_path,
                clip_id=clip_id,
                frame_count=frame_count,
                fw=fw,
                fh=fh,
                fps=fps,
                shots=shots,
                trusted_mask=trusted_mask,
                fwd_h_map=fwd_h_map,
                ball_raw=ball_raw,
                on_court_tracks=on_court_tracks,
                assigned_intervals=assigned_intervals,
                tot_f=tot_f,
                t_all=t_all,
                ball_temporal_onnx=ball_temporal_onnx,
                ball_handler_onnx=ball_handler_onnx,
                force_rescan=force_rescan,
                force_wasb=force_wasb,
                floor_palette=floor_palette,
                floor_tols=floor_tols,
            )
            return
        print(
            "[P4 --only-pass-d] Existing tracks.bvbin / entities.bvbin unavailable or mismatched; "
            "falling back to full Pass B+C+D.",
            flush=True,
        )

    emit_progress(progress_path, "TRACK", 76.0, "Clustering jerseys & tracking players", clip_id)

    # Resolve Pass C / Polarity jersey reader paths early
    ocr_onnx_path = PROJECT / "obj/minimap_vision/ocr/rapidocr_onnxruntime/models/ch_PP-OCRv3_rec_infer.onnx"
    jv4_arg = (jersey_v4_onnx or "").strip()
    jv4_low = jv4_arg.lower()
    if jv4_low in ("off", "none", "disable", "disabled"):
        jv4_path: Path | None = None
    elif jv4_low not in ("", "auto"):
        p_jv4 = Path(jv4_arg)
        jv4_path = p_jv4 if p_jv4.is_absolute() else (p_jv4.resolve() if p_jv4.is_file() else (PROJECT / p_jv4))
        if not jv4_path.is_file():
            print(
                f"[P4 Pass C v4] Requested --jersey-v4-onnx not found ({jv4_path}); "
                f"falling back to {jersey_ckpt.name}",
                flush=True,
            )
            jv4_path = None
    else:
        default_jv4 = PROJECT / "bin/data/models/jersey_reader_v4_t4.onnx"
        jv4_path = default_jv4 if default_jv4.is_file() else None

    # Map (sh_id, idx_in) -> is_pose from Pass A crop_refs (pass_a_ckpt v2 has no RTMPose keypoints)
    crop_is_pose_map = {
        (int(rec[8][0]), int(rec[8][1])): (int(rec[8][2]) == 1)
        for plist in raw_dets.values()
        for rec in plist
        if rec[8] is not None
    }

    # 0. Pre-extract clean torso-core CIE Lab [p30(L), med(a), med(b)] from warped torso_96 (separated from shorts)
    shard_torso_lab: dict[tuple[int, int], np.ndarray] = {}
    if shard_dir.is_dir():
        for sp in sorted(shard_dir.glob("shard_*.pkl")):
            m_sh = re.search(r"shard_(\d+)\.pkl$", sp.name)
            if not m_sh:
                continue
            sh_id = int(m_sh.group(1))
            try:
                with open(sp, "rb") as sf:
                    sd = pickle.load(sf)
            except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, TypeError) as exc:
                print(f"[P4 Team Lab] WARNING: skipping corrupt crop shard {sp.name} ({exc}).", flush=True)
                continue
            t_arr = sd.get("torsos", [])
            b_arr = sd.get("bodies", [])
            for idx_in in range(max(len(t_arr), len(b_arr))):
                ti = cv2.imdecode(np.frombuffer(t_arr[idx_in], np.uint8), cv2.IMREAD_COLOR) if idx_in < len(t_arr) else None
                bi = cv2.imdecode(np.frombuffer(b_arr[idx_in], np.uint8), cv2.IMREAD_COLOR) if (ti is None and idx_in < len(b_arr)) else None
                t_rgb = ti[:, :, ::-1] if ti is not None else None
                b_rgb = bi[:, :, ::-1] if bi is not None else None
                lv = extract_uniform_lab(
                    t_rgb,
                    b_rgb,
                    floor_palette=floor_palette,
                    floor_tols=floor_tols,
                    is_pose=crop_is_pose_map.get((sh_id, idx_in), True),
                )
                if lv is not None:
                    shard_torso_lab[(sh_id, idx_in)] = lv

    # 1. Re-project Pass A image-space footpoints through calib.bvbin v2 + gather interior Lab samples
    proj_raw: dict[int, list[tuple[Any, ...]]] = {}
    raw_counts: dict[int, tuple[int, int]] = {}
    pose_lab_samples: list[np.ndarray] = []
    lab_samples: list[np.ndarray] = []
    for fi, plist in raw_dets.items():
        if fi not in i2c_map:
            continue
        inv_h = i2c_map[fi]
        n_raw = raw_counts_in.get(fi, len(plist))
        if isinstance(n_raw, tuple):
            n_raw = int(n_raw[0])
        kept: list[tuple[Any, ...]] = []
        n_off = 0
        for rec in plist:
            bx, by, bw, bh, fx, fy, cf, lab_med, crop_ref = rec
            pt = project_pt(inv_h, fx, fy)
            if pt is None or not (-COURT_MARGIN <= pt[0] <= COURT_L + COURT_MARGIN and -COURT_MARGIN <= pt[1] <= COURT_W + COURT_MARGIN):
                n_off += 1
                continue
            if crop_ref is not None and (crop_ref[0], crop_ref[1]) in shard_torso_lab:
                lab_eff = shard_torso_lab[(crop_ref[0], crop_ref[1])]
                if crop_ref[2] == 1 and 1.2 <= pt[1] <= 14.0 and cf >= 0.40:
                    pose_lab_samples.append(lab_eff)
            else:
                lab_eff = lab_med
            kept.append((bx, by, bw, bh, fx, fy, pt[0], pt[1], cf, lab_eff, crop_ref))
            if lab_eff is not None and 1.2 <= pt[1] <= 14.0 and cf >= 0.40:
                lab_samples.append(lab_eff)
        proj_raw[fi] = kept
        raw_counts[fi] = (int(n_raw), int(n_off))

    # 2. Universal unsupervised CIE Lab 3D 2-means clustering + OCR/Brand polarity alignment -> (cA, cB)
    cluster_src = pose_lab_samples if len(pose_lab_samples) >= 60 else lab_samples
    c0, c1 = cluster_team_labs_2means(cluster_src)
    cA, cB, pol_info = align_cluster_polarity_pre_pass_b(
        c0=c0,
        c1=c1,
        proj_raw=proj_raw,
        shard_dir=shard_dir,
        team_a_code=team_a_code,
        team_b_code=team_b_code,
        roster_prior_mode=roster_prior,
        game_date=eff_game_date,
        jersey_v4_onnx=jv4_path,
        ocr_onnx=ocr_onnx_path,
        project_root=PROJECT,
    )
    team_centroids = (cA, cB)
    hex_a, hex_b = ensure_distinct_team_hexes(lab_to_readable_hex(cA, "#E6EAF0"), lab_to_readable_hex(cB, "#5B8CE0"))
    manifest["teamAColorHex"] = hex_a
    manifest["teamBColorHex"] = hex_b
    if eff_game_date:
        manifest["gameDate"] = eff_game_date
    write_json_atomic(manifest_path, manifest)
    print(
        f"[P4 Team Lab] 2-means on {len(cluster_src)} {'pose-cloth' if cluster_src is pose_lab_samples else 'bbox'} samples | "
        f"polarity={pol_info['method']} swapped={pol_info['should_swap']} "
        f"(norm={pol_info['score_normal']:.1f}, swap={pol_info['score_swapped']:.1f}, "
        f"disc_hits={pol_info['disc_hits']}, brand_m={pol_info['brand_margin']:.1f}) -> "
        f"{team_a_code} Lab=({cA[0]:.0f},{cA[1]:.0f},{cA[2]:.0f}) {hex_a} | "
        f"{team_b_code} Lab=({cB[0]:.0f},{cB[1]:.0f},{cB[2]:.0f}) {hex_b}",
        flush=True,
    )

    # Attach continuous signed team margin score ts to every projected detection.
    # On dark-vs-dark matchups, restrict frame-level ByteTrack `ts` to calibrated shard_torso_lab
    # crops (neutral 0.0 on uncropped frames) so noisy uncalibrated Pass A bbox Lab never fractures
    # dark-vs-dark tracks; track-level shard weighted-median Lab assigns team identity cleanly.
    is_dvd_clip = (abs(float(cA[0]) - float(cB[0])) < 45.0 and max(float(cA[0]), float(cB[0])) < 95.0)
    use_shard_only_ts = is_dvd_clip and (len(shard_torso_lab) >= 60)
    det_by_frame: dict[int, list[tuple[Any, ...]]] = {}
    for fi, klist in proj_raw.items():
        det_by_frame[fi] = [
            (
                bx, by, bw, bh, fx, fy, cx, cy, cf,
                team_margin_score(lab_med, cA, cB)
                if (not use_shard_only_ts or (crop_ref is not None and (crop_ref[0], crop_ref[1]) in shard_torso_lab))
                else 0.0,
                lab_med,
                crop_ref,
            )
            for (bx, by, bw, bh, fx, fy, cx, cy, cf, lab_med, crop_ref) in klist
        ]

    # =========================================================================
    # PASS B: Adaptive-FPS ByteTrack + Crowd Filter + SavGol -> tracks.bvbin
    # =========================================================================
    print("[P4 Pass B] Running ByteTrack + kinematic reconnect + anisotropic smoothing -> tracks.bvbin...", flush=True)
    all_frame_tracks: dict[int, list[tuple[Any, ...]]] = {}
    all_track_meta: dict[int, dict[str, Any]] = {}
    shot_begin_map: dict[int, int] = {}
    next_tid = 1
    tot_dropped_crowd = 0
    all_speeds: list[float] = []
    for s0, e0 in shots:
        s0, e0 = max(0, s0), min(frame_count - 1, e0)
        # Assign monotonic shot start for EVERY trusted frame in [s0..e0] so heldFrames never resets mid-shot
        for fi in range(s0, e0 + 1):
            if trusted_mask[fi]:
                shot_begin_map[fi] = s0
        sf = [fi for fi in range(s0, e0 + 1) if fi in det_by_frame]
        if not sf:
            continue
        f_tr, t_meta, next_tid, dc, spds = track_shot_bytetrack(
            sf, det_by_frame, next_tid, team_centroids, fwd_h_map, fps, stride, shard_torso_lab, fw=fw
        )
        tot_dropped_crowd += dc
        all_speeds.extend(spds)
        for fi, tlist in f_tr.items():
            all_frame_tracks[fi] = tlist
        all_track_meta.update(t_meta)
    print(f"[P4 Pass B] Track-level perimeter/crowd filter dropped {tot_dropped_crowd} non-player tracks", flush=True)

    tracks_tmp = cache_dir / "tracks.bvbin.tmp"
    tracks_final = cache_dir / "tracks.bvbin"
    q_stats = {q["name"]: {"frames": 0, "sumA": 0, "sumB": 0, "eq10": 0, "ge8": 0} for q in quarters}

    def q_of(fi: int) -> str:
        for q in quarters:
            if int(q["startFrame"]) <= fi <= int(q["endFrame"]):
                return str(q["name"])
        return str(quarters[-1]["name"])

    tA_bytes = team_a_code.encode("ascii", errors="ignore")[:8].ljust(8, b"\x00")
    tB_bytes = team_b_code.encode("ascii", errors="ignore")[:8].ljust(8, b"\x00")
    total_written = 0
    on_court_tracks: dict[int, list[tuple[Any, ...]]] = {}  # fi -> list of onCourt tuples passed to 3D ball carrier matcher
    prev_on_tids: set[int] = set()
    prev_shot_s0 = -1
    try:
        with open(tracks_tmp, "wb", buffering=4 * 1024 * 1024) as f_out:
            f_out.write(b"\x00" * 52)
            buf = bytearray()
            for fi in range(frame_count):
                t_sec = float(fi / fps)
                is_tr = bool(trusted_mask[fi])
                cur_s0 = shot_begin_map.get(fi, -1) if is_tr else -1
                if cur_s0 != prev_shot_s0:
                    prev_on_tids.clear()
                    prev_shot_s0 = cur_s0
                tlist = all_frame_tracks.get(fi, []) if is_tr else []

                tA, tB, on_set = select_on_court_indices(tlist, prev_on_tids)
                prev_on_tids = {int(tlist[i][0]) for i in on_set}
                if is_tr and on_set:
                    on_court_tracks[fi] = [tlist[i] for i in on_set]
                occ_set: set[int] = set()
                oc_l = list(on_set)
                for a_i in range(len(oc_l)):
                    for b_i in range(a_i + 1, len(oc_l)):
                        if box_iou(tlist[oc_l[a_i]][1:5], tlist[oc_l[b_i]][1:5]) >= 0.55:
                            occ_set.add(oc_l[a_i])
                            occ_set.add(oc_l[b_i])
                nA, nB = min(5, len(tA)), min(5, len(tB))
                n_raw, n_off = raw_counts.get(fi, (len(tlist), 0))
                if is_tr:
                    qs = q_stats[q_of(fi)]
                    qs["frames"] += 1
                    qs["sumA"] += nA
                    qs["sumB"] += nB
                    if nA + nB == 10:
                        qs["eq10"] += 1
                    if nA + nB >= 8:
                        qs["ge8"] += 1
                cflags = (1 | 2) if is_tr else 4
                held = min(65535, max(0, fi - cur_s0)) if (is_tr and cur_s0 >= 0) else 0
                rms = float(rms_arr[fi]) if is_tr else 0.0
                buf += struct.pack("<IfHHBBHffI", fi, t_sec, len(tlist), min(65535, n_raw), cflags, min(255, len(on_set)), held, 0.0, rms, n_off)
                for i, t in enumerate(tlist):
                    tid_v, bx, by, bw, bh, fx, fy, cx, cy, cf, tm, _, est_fl = t[:13]
                    bridge_dur_s = float(t[13]) if len(t) > 13 else (1.0 if est_fl else 0.0)
                    inc = i in on_set
                    if inc:
                        cx, cy = min(COURT_L, max(0.0, cx)), min(COURT_W, max(0.0, cy))
                    fl = encode_track_flags(est_fl, bridge_dur_s, inc, i in occ_set)
                    buf += struct.pack("<i9fBB2x", int(tid_v), float(bx), float(by), float(bw), float(bh), float(fx), float(fy), float(cx), float(cy), float(cf), int(tm), int(fl))
                total_written += len(tlist)
                if len(buf) >= 2 * 1024 * 1024:
                    f_out.write(buf)
                    buf.clear()
            if buf:
                f_out.write(buf)
            f_out.seek(0)
            f_out.write(struct.pack("<8sIIIIfB3x8s8sI", b"BVTRK001", frame_count, frame_count, fw, fh, float(fps), 1, tA_bytes, tB_bytes, total_written))
        os.replace(tracks_tmp, tracks_final)
    finally:
        if tracks_tmp.exists():
            try:
                tracks_tmp.unlink()
            except OSError:
                pass

    tot_f = sum(v["frames"] for v in q_stats.values())
    tot_a = sum(v["sumA"] for v in q_stats.values())
    tot_b = sum(v["sumB"] for v in q_stats.values())
    tot_10 = sum(v["eq10"] for v in q_stats.values())
    tot_8 = sum(v["ge8"] for v in q_stats.values())
    spd_msg = ""
    if all_speeds:
        sp = np.array(all_speeds, dtype=np.float32)
        spd_msg = f" | speed(m/s): p50={np.median(sp):.2f} p90={np.percentile(sp,90):.2f} >12m/s={100*np.mean(sp>12.0):.2f}%"
    print(
        f"[P4 Pass B DONE] tracks.bvbin={tracks_final.stat().st_size/1024**2:.1f} MiB, unique_tracks={len(all_track_meta)}, "
        f"mean_on={(tot_a+tot_b)/max(1,tot_f):.2f} ({team_a_code}={tot_a/max(1,tot_f):.2f}, {team_b_code}={tot_b/max(1,tot_f):.2f}), "
        f"==10={100*tot_10/max(1,tot_f):.1f}%, >=8={100*tot_8/max(1,tot_f):.1f}%{spd_msg}",
        flush=True,
    )

    # Single-source halftime q3StartFrame (null-hypothesis-gated) & compliant NBA OT periods
    q3_start, q3_diag = detect_halftime_q3_start_frame(
        on_court_tracks=on_court_tracks,
        shots=shots,
        total_frames=frame_count,
        fps=fps,
        trusted_mask=trusted_mask,
    )
    quarters_out = detect_quarters_and_ot(
        total_frames=frame_count,
        fps=fps,
        shots=shots,
        trusted_mask=trusted_mask,
        q3_start_frame=q3_start,
    )
    manifest["q3StartFrame"] = int(q3_start)
    manifest["quarters"] = quarters_out
    write_json_atomic(manifest_path, manifest)
    print(
        f"[P4 Halftime/OT] q3StartFrame={q3_start} ({q3_diag.get('reason', '')}, "
        f"acc_H0={q3_diag.get('acc_h0', 0):.3f}, acc_H1={q3_diag.get('acc_h1', 0):.3f}, "
        f"GLR={q3_diag.get('glr_eff', 0):.1f}) | periods={[q['name'] + '@' + str(q['startFrame']) for q in quarters_out]}",
        flush=True,
    )

    # =========================================================================
    # PASS C: Jersey Identity (v4 Per-Game Specialist default, or legacy v3)
    # =========================================================================
    emit_progress(progress_path, "JERSEY", 83.0, "Recognizing jersey numbers (CNN+OCR+DINOv2)", clip_id)
    assigned_intervals: list[tuple[int, int, int, int, str]] = []

    if pass_c_version == "v4":
        crop_ref_frames = {
            (int(rec[8][0]), int(rec[8][1])): int(fi)
            for fi, plist in raw_dets.items()
            for rec in plist
            if rec[8] is not None
        }
        assigned_intervals, _v4_stats = run_pass_c_v4(
            all_track_meta=all_track_meta,
            on_court_tracks=on_court_tracks,
            shard_dir=shard_dir,
            fwd_h_map=fwd_h_map,
            shots=shots,
            cA=cA,
            cB=cB,
            fps=fps,
            team_a_code=team_a_code,
            team_b_code=team_b_code,
            jersey_ckpt=jersey_ckpt,
            jersey_v4_onnx=jv4_path,
            ocr_onnx=ocr_onnx_path,
            roster_prior_mode=roster_prior,
            work_dir=work_dir,
            force_c=force_c,
            device=device,
            all_frame_tracks=all_frame_tracks,
            crop_ref_frames=crop_ref_frames,
            fw=fw,
            fh=fh,
            project_root=PROJECT,
            game_date=eff_game_date,
            floor_lab_override=floor_pal_pair,
        )
    else:
        shard_reqs: dict[int, list[tuple[int, int, bool]]] = defaultdict(list)
        for tid, tm in all_track_meta.items():
            refs = tm["crop_refs"]
            if not refs:
                continue
            pose_refs = [r for r in refs if r[2] == 1]
            use_refs = pose_refs if len(pose_refs) >= 4 else refs
            picks_t = [use_refs[int(i)] for i in np.linspace(0, len(use_refs) - 1, min(12, len(use_refs))).round().astype(int)]
            picks_b = [refs[int(i)] for i in np.linspace(0, len(refs) - 1, min(6, len(refs))).round().astype(int)]
            for sh_id, idx_in, _ in picks_t:
                shard_reqs[sh_id].append((idx_in, tid, False))
            for sh_id, idx_in, _ in picks_b:
                shard_reqs[sh_id].append((idx_in, tid, True))

        v3_shots_sig = [(int(s0), int(e0)) for s0, e0 in shots]
        v3_track_sig = (len(all_track_meta), min(all_track_meta.keys(), default=0), max(all_track_meta.keys(), default=0))
        pass_c_ckpt = work_dir / "pass_c_feats_ckpt.pkl"
        loaded_v3 = False
        probs_by_track: dict[int, np.ndarray] = {}
        top_views: dict[int, list[int]] = {}
        ocr_by_track: dict[int, dict[str, list[float]]] = {}
        dino_embs: dict[int, np.ndarray] = {}
        if pass_c_ckpt.is_file() and not force_c:
            try:
                with open(pass_c_ckpt, "rb") as f:
                    ck_c = pickle.load(f)
                if isinstance(ck_c, dict) and ck_c.get("shots_sig") == v3_shots_sig and ck_c.get("track_sig") == v3_track_sig:
                    probs_by_track = ck_c["probs_by_track"]
                    top_views = ck_c["top_views"]
                    ocr_by_track = ck_c["ocr_by_track"]
                    dino_embs = ck_c["dino_embs"]
                    loaded_v3 = True
                    print(f"[P4 Pass C v3] Resumed L1a/L1b/L2 cache: {len(probs_by_track)} probs, {len(ocr_by_track)} ocr, {len(dino_embs)} dino", flush=True)
            except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, KeyError, TypeError) as exc:
                print(f"[P4 Pass C v3] WARNING: ignoring corrupt {pass_c_ckpt.name} ({exc}); recomputing.", flush=True)
                loaded_v3 = False
        if not loaded_v3:
            torsos_by_track: dict[int, list[np.ndarray]] = defaultdict(list)
            bodies_by_track: dict[int, list[np.ndarray]] = defaultdict(list)
            for sh_id in sorted(shard_reqs.keys()):
                sp_pkl = shard_dir / f"shard_{sh_id:04d}.pkl"
                if sp_pkl.is_file():
                    try:
                        with open(sp_pkl, "rb") as sf:
                            d = pickle.load(sf)
                    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, TypeError) as exc:
                        print(f"[P4 Pass C v3] WARNING: skipping corrupt crop shard {sp_pkl.name} ({exc}).", flush=True)
                        continue
                    t_arr, b_arr = d["torsos"], d["bodies"]
                    for idx_in, tid, is_body in shard_reqs[sh_id]:
                        if idx_in < len(b_arr if is_body else t_arr):
                            raw_b = b_arr[idx_in] if is_body else t_arr[idx_in]
                            bgr_im = cv2.imdecode(np.frombuffer(raw_b, np.uint8), cv2.IMREAD_COLOR)
                            if bgr_im is not None:
                                rgb_im = bgr_im[:, :, ::-1].copy()
                                if is_body:
                                    bodies_by_track[tid].append(rgb_im)
                                else:
                                    torsos_by_track[tid].append(rgb_im)
            print(f"[P4 Pass C v3] Loaded RTMPose crops for {len(torsos_by_track)}/{len(all_track_meta)} tracks", flush=True)

            if jersey_ckpt.is_file() and torsos_by_track:
                try:
                    ckpt = torch.load(jersey_ckpt, map_location=device, weights_only=True)
                except Exception as exc:
                    print(
                        f"[Pass C L1a] WARNING: weights_only=True failed on local checkpoint {jersey_ckpt.name} "
                        f"({exc}); falling back to weights_only=False.",
                        flush=True,
                    )
                    ckpt = torch.load(jersey_ckpt, map_location=device, weights_only=False)
                comp_w = float(ckpt.get("comp_weight", 0.75))
                j_model = ConvNeXtJerseyReaderV3Local(pretrained=False, embed_dim=int(ckpt.get("embed_dim", 512)), dropout=0.25).to(device)
                j_model.load_state_dict(ckpt["state_dict"])
                j_model.eval()
                print(f"[Pass C L1a] Loaded {jersey_ckpt.name} on {device}", flush=True)

                by_len: dict[int, list[int]] = defaultdict(list)
                for tid, clist in torsos_by_track.items():
                    if clist:
                        by_len[len(clist)].append(tid)
                t0_c = time.perf_counter()
                with torch.inference_mode():
                    for klen, tids_k in by_len.items():
                        bs = max(1, min(8, 32 // max(1, klen)))
                        for st in range(0, len(tids_k), bs):
                            grp = tids_k[st:st + bs]
                            arr_all: list[np.ndarray] = []
                            for tid in grp:
                                clist = torsos_by_track[tid]
                                for y0, y1 in ((0, 96), (0, 84), (10, 96)):
                                    arr_all.append(np.stack([to_structural_v3(c[y0:y1], JERSEY_SIZE) for c in clist], axis=0))
                            x = torch.from_numpy(np.stack(arr_all, axis=0)).to(device, non_blocking=True)
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                out = j_model(x)
                            probs = predict_probs(out, comp_weight=comp_w).cpu().numpy().astype(np.float64)
                            weights = out["weights"].float().cpu().numpy()
                            for bi, tid in enumerate(grp):
                                probs_by_track[tid] = probs[3 * bi:3 * bi + 3].mean(axis=0)
                                top_views[tid] = np.argsort(-weights[3 * bi])[:4].tolist()
                del j_model
                torch.cuda.empty_cache()
                print(f"[Pass C L1a] Scored {len(probs_by_track)} tracks with 3-crop TTA in {time.perf_counter() - t0_c:.1f}s", flush=True)

            dark_teams: set[int] = set()
            if float(cA[0]) < DARK_TEAM_L_THRESHOLD:
                dark_teams.add(1)
            if float(cB[0]) < DARK_TEAM_L_THRESHOLD:
                dark_teams.add(2)

            ocr_by_track = run_ppocr_batch(ocr_onnx_path, torsos_by_track, all_track_meta, top_views, dark_teams)
            dino_embs = extract_dinov2_embeddings(bodies_by_track, all_track_meta, device) if bodies_by_track else {}

            tmp_c = pass_c_ckpt.with_suffix(".tmp")
            try:
                with open(tmp_c, "wb") as f:
                    pickle.dump(
                        {
                            "pass_c_version": "v3",
                            "shots_sig": v3_shots_sig,
                            "track_sig": v3_track_sig,
                            "probs_by_track": probs_by_track,
                            "top_views": top_views,
                            "ocr_by_track": ocr_by_track,
                            "dino_embs": dino_embs,
                        },
                        f,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                os.replace(tmp_c, pass_c_ckpt)
            finally:
                if tmp_c.exists():
                    try:
                        tmp_c.unlink()
                    except OSError:
                        pass

        # Fuse OCR numeric reads into CNN probabilities
        probs_by_track = {tid: p.copy() for tid, p in probs_by_track.items()}
        for tid, hits in ocr_by_track.items():
            if tid not in probs_by_track:
                continue
            p = probs_by_track[tid]
            for num, confs in hits.items():
                li = LABEL_TO_IDX.get(num)
                if li is None:
                    continue
                n_h = len(confs)
                mc = max(confs)
                boost = 0.0
                if n_h >= 2 and mc >= 0.78:
                    boost = 0.45 if len(num) == 2 else 0.30
                elif n_h >= 1 and mc >= 0.85 and len(num) == 2:
                    boost = 0.28
                if boost > 0:
                    p[li] = min(0.99, p[li] + boost)
            p /= max(1e-8, p.sum())
            probs_by_track[tid] = p

        shot_tracks: dict[tuple[int, int], list[int]] = defaultdict(list)
        track_shot: dict[int, int] = {}
        for tid, tm in all_track_meta.items():
            mid = (tm["first"] + tm["last"]) // 2
            for si, (s0, e0) in enumerate(shots):
                if s0 <= mid <= e0:
                    shot_tracks[(si, tm["team"])].append(tid)
                    track_shot[tid] = si
                    break

        # Layer 3: Intra-shot DINOv2 + kinematic stitching
        parent = {t: t for t in all_track_meta}
        group_members = {t: [t] for t in all_track_meta}

        def find_r(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def groups_overlap(ra: int, rb: int) -> bool:
            for ma in group_members[ra]:
                sa, ea = all_track_meta[ma]["first"], all_track_meta[ma]["last"]
                for mb in group_members[rb]:
                    sb, eb = all_track_meta[mb]["first"], all_track_meta[mb]["last"]
                    if sa <= eb and sb <= ea:
                        return True
            return False

        def cnn_disagrees(ta: int, tb: int) -> bool:
            pa, pb = probs_by_track.get(ta), probs_by_track.get(tb)
            if pa is None or pb is None:
                return False
            ia, ib = 1 + int(np.argmax(pa[1:])), 1 + int(np.argmax(pb[1:]))
            return float(pa[ia]) >= 0.65 and float(pb[ib]) >= 0.65 and ia != ib

        stitched = 0
        for (si, tm_id), tids in shot_tracks.items():
            tids_s = sorted(tids, key=lambda t: all_track_meta[t]["first"])
            for i in range(len(tids_s)):
                ta = tids_s[i]
                if ta not in dino_embs:
                    continue
                ra = find_r(ta)
                best_b: int | None = None
                best_sc = 0.0
                end_a = all_track_meta[ta]["last"]
                ca_x, ca_y = all_track_meta[ta]["obs_last"][7], all_track_meta[ta]["obs_last"][8]
                for j in range(i + 1, len(tids_s)):
                    tb = tids_s[j]
                    gap = all_track_meta[tb]["first"] - end_a
                    if gap <= 0:
                        continue
                    if gap > int(6.0 * fps):
                        break
                    if tb not in dino_embs or cnn_disagrees(ta, tb):
                        continue
                    rb = find_r(tb)
                    if ra == rb or groups_overlap(ra, rb):
                        continue
                    cb_x, cb_y = all_track_meta[tb]["obs_first"][7], all_track_meta[tb]["obs_first"][8]
                    dt = gap / fps
                    max_d = (4.5 * dt + 1.8) if dt <= 2.5 else (6.0 * dt + 2.5)
                    if math.hypot(cb_x - ca_x, cb_y - ca_y) > max_d:
                        continue
                    sim = dino_sim(dino_embs[ta], dino_embs[tb])
                    thr = 0.48 if dt <= 2.5 else 0.56
                    if sim >= thr and sim > best_sc:
                        best_sc, best_b = sim, tb
                if best_b is not None:
                    rb = find_r(best_b)
                    if ra != rb and not groups_overlap(ra, rb):
                        parent[rb] = ra
                        group_members[ra].extend(group_members[rb])
                        group_members[rb] = []
                        stitched += 1

        groups: dict[int, list[int]] = defaultdict(list)
        for t in all_track_meta:
            groups[find_r(t)].append(t)
        group_prob: dict[int, np.ndarray] = {}
        group_emb: dict[int, np.ndarray] = {}
        group_span: dict[int, tuple[int, int]] = {}
        for root, members in groups.items():
            group_span[root] = (
                min(all_track_meta[m]["first"] for m in members),
                max(all_track_meta[m]["last"] for m in members),
            )
            ps = [probs_by_track[m] * max(1, all_track_meta[m]["n_obs"]) for m in members if m in probs_by_track]
            if ps:
                gp = np.sum(ps, axis=0)
                gp /= max(1e-8, gp.sum())
                group_prob[root] = gp
            es = [dino_embs[m] for m in members if m in dino_embs]
            if es:
                ge = np.mean(es, axis=0)
                ge /= np.maximum(np.linalg.norm(ge, axis=-1, keepdims=True), 1e-8)
                group_emb[root] = ge
        print(f"[Pass C L3] Intra-shot DINOv2 stitching merged {stitched} track fragments", flush=True)

        assigned_root: dict[int, tuple[int, str, float]] = {}

        def root_overlaps_num(roots_in_shot: list[int], target_root: int, num: str) -> bool:
            sa, ea = group_span[target_root]
            for r in roots_in_shot:
                if r in assigned_root and assigned_root[r][1] == num:
                    sb, eb = group_span[r]
                    if sa <= eb and sb <= ea:
                        return True
            return False

        # Layer 4: Unsupervised roster discovery (adaptive to clip shot count!) + Hungarian uniqueness
        min_shots_roster = 2 if len(shots) >= 4 else 1
        min_bp_roster = 0.55 if min_shots_roster >= 2 else 0.65
        team_num_shots: dict[int, dict[str, set[int]]] = {1: defaultdict(set), 2: defaultdict(set)}
        team_num_score: dict[int, Counter[str]] = {1: Counter(), 2: Counter()}
        for root, gp in group_prob.items():
            tm_id = all_track_meta[root]["team"]
            si = track_shot.get(root, -1)
            bi = 1 + int(np.argmax(gp[1:]))
            bp = float(gp[bi])
            if bp >= min_bp_roster and si >= 0:
                num = LABELS[bi]
                team_num_shots[tm_id][num].add(si)
                team_num_score[tm_id][num] += bp

        active_roster: dict[int, set[str]] = {}
        for tm_id in (1, 2):
            cands = [
                (num, len(ss), team_num_score[tm_id][num])
                for num, ss in team_num_shots[tm_id].items()
                if len(ss) >= min_shots_roster
            ]
            cands.sort(key=lambda x: (x[1], x[2]), reverse=True)
            active_roster[tm_id] = {num for num, _, _ in cands[:15]}
            tname = team_a_code if tm_id == 1 else team_b_code
            print(
                f"[Pass C L4] Discovered {tname} roster ({len(active_roster[tm_id])}): "
                f"{sorted(active_roster[tm_id], key=lambda x: int(x) if x != '00' else 100)}",
                flush=True,
            )

        shot_roots: dict[tuple[int, int], list[int]] = defaultdict(list)
        for root in groups:
            si = track_shot.get(root, -1)
            if si >= 0:
                shot_roots[(si, all_track_meta[root]["team"])].append(root)

        for (si, tm_id), roots in shot_roots.items():
            roster = active_roster[tm_id]
            valid_r = [r for r in roots if r in group_prob]
            if not valid_r:
                continue
            cand_nums = set(roster)
            for r in valid_r:
                gp = group_prob[r]
                bi = 1 + int(np.argmax(gp[1:]))
                if float(gp[bi]) >= 0.72:
                    cand_nums.add(LABELS[bi])
            cand_list = sorted(cand_nums)
            if not cand_list:
                continue
            cand_idx = [LABEL_TO_IDX[num] for num in cand_list]
            nr, nc = len(valid_r), len(cand_list)
            cost = np.full((nr, nc + nr), 0.0, dtype=np.float64)
            for i, r in enumerate(valid_r):
                gp = group_prob[r]
                for j, (num, li) in enumerate(zip(cand_list, cand_idx)):
                    prob = float(gp[li])
                    thr = 0.42 if num in roster else 0.72
                    cost[i, j] = -(prob - thr + 0.05) if prob >= thr else 10.0
            rows, cols = linear_sum_assignment(cost)
            for r_i, c_i in zip(rows, cols):
                if c_i < nc and cost[r_i, c_i] < 0.0:
                    num = cand_list[c_i]
                    assigned_root[valid_r[r_i]] = (tm_id, num, float(group_prob[valid_r[r_i]][cand_idx[c_i]]))
            for r in sorted(valid_r, key=lambda x: group_span[x][1] - group_span[x][0], reverse=True):
                if r in assigned_root:
                    continue
                gp = group_prob[r]
                bi = 1 + int(np.argmax(gp[1:]))
                num, prob = LABELS[bi], float(gp[bi])
                thr = 0.50 if num in roster else 0.76
                if prob >= thr and not root_overlaps_num(roots, r, num):
                    assigned_root[r] = (tm_id, num, prob)

        # Layer 5: Cross-shot DINOv2 Re-ID cascade
        reid_added = 0
        for rnd in range(2):
            proto_vecs: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
            for root, (tm_id, num, cf) in assigned_root.items():
                if cf >= 0.55 and root in group_emb:
                    proto_vecs[(tm_id, num)].append(group_emb[root])
            protos: dict[tuple[int, str], np.ndarray] = {}
            min_proto = 2 if len(shots) >= 4 else 1
            for key, vs in proto_vecs.items():
                if len(vs) >= min_proto:
                    m = np.mean(vs, axis=0)
                    protos[key] = m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-8)

            for (si, tm_id), roots in shot_roots.items():
                unlabeled = [r for r in roots if r not in assigned_root and r in group_emb]
                avail = [num for (t2, num) in protos if t2 == tm_id]
                if not unlabeled or not avail:
                    continue
                nu, na = len(unlabeled), len(avail)
                cost = np.full((nu, na + nu), 0.0, dtype=np.float64)
                for i, r in enumerate(unlabeled):
                    gp = group_prob.get(r)
                    for j, num in enumerate(avail):
                        if root_overlaps_num(roots, r, num):
                            cost[i, j] = 10.0
                            continue
                        sim = dino_sim(group_emb[r], protos[(tm_id, num)])
                        if gp is not None:
                            bi = 1 + int(np.argmax(gp[1:]))
                            if float(gp[bi]) >= 0.65 and LABELS[bi] != num:
                                cost[i, j] = 10.0
                                continue
                            p_sup = float(gp[LABEL_TO_IDX[num]])
                        else:
                            p_sup = 0.0
                        comb = sim + 0.25 * p_sup
                        thr = 0.44 if rnd == 0 else 0.39
                        cost[i, j] = -(comb - thr + 0.02) if comb >= thr else 10.0
                rows, cols = linear_sum_assignment(cost)
                for r_i, c_i in zip(rows, cols):
                    if c_i < na and cost[r_i, c_i] < 0.0:
                        num = avail[c_i]
                        if not root_overlaps_num(roots, unlabeled[r_i], num):
                            assigned_root[unlabeled[r_i]] = (tm_id, num, 0.50)
                            reid_added += 1

        # Layer 6: Same-shot 4-to-5 lineup closure
        closure_added = 0
        shot_lineups: dict[tuple[int, int], set[str]] = {}
        for (si, tm_id), roots in shot_roots.items():
            nums = {assigned_root[r][1] for r in roots if r in assigned_root}
            if len(nums) == 5:
                shot_lineups[(si, tm_id)] = nums

        for (si, tm_id), roots in shot_roots.items():
            known = {assigned_root[r][1] for r in roots if r in assigned_root}
            unknown = [r for r in roots if r not in assigned_root]
            if len(known) == 4 and len(unknown) == 1:
                best_5th: str | None = None
                best_gap = 999
                for (sj, tj), lset in shot_lineups.items():
                    if tj == tm_id and known.issubset(lset) and abs(sj - si) <= 6:
                        if abs(sj - si) < best_gap:
                            best_gap = abs(sj - si)
                            best_5th = next(iter(lset - known))
                if best_5th is not None:
                    ur = unknown[0]
                    gp = group_prob.get(ur)
                    vetoed = False
                    if gp is not None:
                        bi = 1 + int(np.argmax(gp[1:]))
                        if float(gp[bi]) >= 0.65 and LABELS[bi] != best_5th:
                            vetoed = True
                    if not vetoed and not root_overlaps_num(roots, ur, best_5th):
                        assigned_root[ur] = (tm_id, best_5th, 0.45)
                        closure_added += 1

        # Expand back to member tracks + enforce strict 0 same-frame duplicate (team, jersey)
        assigned_tracks: dict[int, tuple[int, str]] = {}
        for root, (tm_id, num, _) in assigned_root.items():
            for m in groups[root]:
                assigned_tracks[m] = (tm_id, num)

        by_tj: dict[tuple[int, str], list[tuple[int, int, int]]] = defaultdict(list)
        for tid, (tm_id, num) in assigned_tracks.items():
            by_tj[(tm_id, num)].append((all_track_meta[tid]["first"], all_track_meta[tid]["last"], tid))
        conflicts_rm = 0
        for key, spans in by_tj.items():
            spans.sort()
            last_e = -1
            for s0, e0, tid in spans:
                if s0 <= last_e:
                    assigned_tracks.pop(tid, None)
                    conflicts_rm += 1
                else:
                    last_e = e0

        tot_w = sum(tm["last"] - tm["first"] + 1 for tm in all_track_meta.values())
        lab_w = sum(all_track_meta[tid]["last"] - all_track_meta[tid]["first"] + 1 for tid in assigned_tracks)
        print(
            f"[P4 Pass C v3 DONE] Assigned {len(assigned_tracks)}/{len(all_track_meta)} tracks "
            f"(reid_added={reid_added}, closure_added={closure_added}, conflicts_rm={conflicts_rm}, "
            f"weighted_jersey_cov={100*lab_w/max(1,tot_w):.1f}%)",
            flush=True,
        )
        for tid in sorted(assigned_tracks.keys()):
            tm_id, jersey = assigned_tracks[tid]
            tm = all_track_meta[tid]
            assigned_intervals.append((int(tid), int(tm["first"]), int(tm["last"]), int(tm_id), str(jersey)))

    _run_pass_d_and_write_entities(
        video_path=video_path,
        cache_dir=cache_dir,
        work_dir=work_dir,
        detector_model=detector_model,
        reuse_balls=reuse_balls,
        progress_path=progress_path,
        clip_id=clip_id,
        frame_count=frame_count,
        fw=fw,
        fh=fh,
        fps=fps,
        shots=shots,
        trusted_mask=trusted_mask,
        fwd_h_map=fwd_h_map,
        ball_raw=ball_raw,
        on_court_tracks=on_court_tracks,
        assigned_intervals=assigned_intervals,
        tot_f=tot_f,
        t_all=t_all,
        ball_temporal_onnx=ball_temporal_onnx,
        ball_handler_onnx=ball_handler_onnx,
        force_rescan=force_rescan,
        force_wasb=force_wasb,
        floor_palette=floor_palette,
        floor_tols=floor_tols,
    )
