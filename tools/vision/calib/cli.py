"""CLI entrypoint and calibration orchestration for Stage P3 (calib.bvbin v4)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import struct
import time
from typing import Any

import cv2
import numpy as np

from .court_geometry import (
    PROJECT,
    cpp_check_calib_h,
    emit_progress,
    implied_focal_px,
    load_court_dims,
    nba_court_vertices,
    project_pts,
    visible_image_grid,
    write_json_atomic,
)
from .court_geometry import sanity_check_h
from .fusion import (
    _trim_and_split_by_ptz,
    estimate_mjpg_live_step,
    fuse_shot_flow_and_anchors,
    smooth_dense_shot_homographies,
)
from .keypoints import (
    extract_kp_subpix,
    load_kp_session,
    load_seed_anchors,
    prep_kp,
    resolve_kp_model_path,
    solve_frame_h_from_kps,
)
from .optical_flow import (
    _fit_rotational_dh,
    build_static_mask,
    compute_frame_hist_and_thumb,
    match_static_floor_correspondences,
    split_shot_on_visual_cuts,
)
from .ptz_ba import (
    decompose_h_pose,
    estimate_shared_camera_ba,
    solve_ptz_fixed_c,
)


def _refine_existing_calib(
    calib_path: Path,
    cache_dir: Path,
    frame_count: int,
    shots: list[list[int]],
    flow_stride: int,
    fw: int,
    fh: int,
    fps: float,
    court_l: float,
    court_w: float,
) -> dict[int, tuple[np.ndarray, float]]:
    """Apply dense PCHIP+C2 visible-grid smoothing to an existing valid calib.bvbin."""
    old_h_map: dict[int, tuple[np.ndarray, float]] = {}
    if calib_path.is_file():
        raw_c = calib_path.read_bytes()
        if len(raw_c) >= 24:
            magic, old_fc, entry_count, _, _ = struct.unpack_from("<8sIIII", raw_c, 0)
            if magic == b"BVCAL001" and old_fc == frame_count and len(raw_c) >= 24 + entry_count * 84:
                rec_s = struct.Struct("<I9dfBBBx")
                pos = 24
                for _ in range(entry_count):
                    v = rec_s.unpack_from(raw_c, pos)
                    pos += 84
                    if v[11] and v[12] and v[13] == 0:
                        H_old = np.array(v[1:10], dtype=np.float64).reshape(3, 3)
                        if sanity_check_h(H_old, fw, fh, court_l=court_l, court_w=court_w):
                            old_h_map[int(v[0])] = (H_old, float(v[10]))
    if not old_h_map:
        raise RuntimeError(f"--refine-existing requested but no valid calib.bvbin found in {cache_dir}")
    img_grid = visible_image_grid(fw, fh)
    new_trusted: dict[int, tuple[np.ndarray, float]] = {}
    for s0, e0 in shots:
        s0, e0 = max(0, s0), min(frame_count - 1, e0)
        sfs = [fi for fi in range(s0, e0 + 1, flow_stride) if fi in old_h_map]
        if s0 in old_h_map and (not sfs or sfs[0] != s0):
            sfs.insert(0, s0)
        if e0 in old_h_map and (not sfs or sfs[-1] != e0):
            sfs.append(e0)
        pts_list: list[np.ndarray] = []
        rms_list: list[float] = []
        ok_fs: list[int] = []
        for fi in sfs:
            H_i, r_i = old_h_map[fi]
            try:
                cpts = project_pts(img_grid, np.linalg.inv(H_i))
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(cpts)):
                ok_fs.append(fi)
                pts_list.append(cpts)
                rms_list.append(r_i)
        if ok_fs:
            new_trusted.update(smooth_dense_shot_homographies(
                s0, e0, np.array(ok_fs, dtype=np.int64), np.stack(pts_list, axis=0),
                np.array(rms_list, dtype=np.float64), fw, fh, fps, court_l=court_l, court_w=court_w,
            ))
    return new_trusted


def _run_calibration_pipeline(
    args: argparse.Namespace,
    video_path: Path,
    cache_dir: Path,
    progress_path: Path | None,
    clip_id: str,
    frame_count: int,
    fw: int,
    fh: int,
    fps: float,
    court_l: float,
    court_w: float,
    court_verts: np.ndarray,
    shots: list[list[int]],
    flow_stride: int,
    kp_stride: int,
) -> tuple[dict[int, tuple[np.ndarray, float]], list[list[int]], int, int]:
    """Run full 3-phase calibration: optical flow + 10Hz KP scan, Joint BA, and PTZ-gated fusion."""
    det_by_frame: dict[int, list[Any]] = {}
    if args.pass_a_ckpt:
        pa_path = (PROJECT / args.pass_a_ckpt) if not Path(args.pass_a_ckpt).is_absolute() else Path(args.pass_a_ckpt)
        if pa_path.is_file():
            try:
                with open(pa_path, "rb") as f:
                    pa_obj = pickle.load(f)
                if isinstance(pa_obj, dict) and isinstance(pa_obj.get("det_by_frame"), dict):
                    det_by_frame = pa_obj["det_by_frame"]
                else:
                    print(f"[P3 Calib v4] WARNING: unexpected pass_a_ckpt structure in {pa_path}; proceeding without player masks.", flush=True)
            except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError, TypeError) as exc:
                print(f"[P3 Calib v4] WARNING: unreadable pass_a_ckpt {pa_path} ({exc}); proceeding without player masks.", flush=True)
            print(f"[P3 Calib v4] Loaded {len(det_by_frame)} player-box frames for static-court masking", flush=True)

    emit_progress(progress_path, 55.0, "Running v4 10Hz court calibration & cut detection", clip_id)
    seed_anchors: dict[int, dict[str, Any]] = {}
    if args.seed_anchors and args.seed_anchors.strip():
        seed_anchors = load_seed_anchors(
            args.seed_anchors.strip(), fw, fh,
            court_verts=court_verts, court_l=court_l, court_w=court_w,
        )
        print(f"[P3 Calib v4] Loaded {len(seed_anchors)} validated manual seed anchor(s): {sorted(seed_anchors.keys())}", flush=True)
    kp_model_path = resolve_kp_model_path(args.kp_model)
    print(f"[P3 Calib v4] Selected court keypoint model: {kp_model_path.name}", flush=True)
    sess = load_kp_session(kp_model_path)
    f_mjpg: Any = None
    cap: Any = None
    try:
        inp_meta = sess.get_inputs()[0]
        inp_name = inp_meta.name
        dyn_kp_batch = (len(inp_meta.shape) >= 1) and ((not isinstance(inp_meta.shape[0], int)) or inp_meta.shape[0] <= 0)
        kp_batch_sz = 4 if dyn_kp_batch else 1
        out_metas = sess.get_outputs()
        out_names = [o.name for o in out_metas]
        hm_idx = next((i for i, o in enumerate(out_metas) if len(o.shape) == 4), 0)
        vis_idx = next((i for i, o in enumerate(out_metas) if i != hm_idx and len(o.shape) == 2 and o.shape[-1] == 33), 1 if hm_idx == 0 else 0)

        sift_obj = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.02, edgeThreshold=14)
        bf_matcher = cv2.BFMatcher(cv2.NORM_L2)

        flow_mask = np.full(frame_count, -1, dtype=np.int32)
        kp_mask = np.zeros(frame_count, dtype=np.bool_)
        for si, (s0, e0) in enumerate(shots):
            s0, e0 = max(0, s0), min(frame_count - 1, e0)
            flow_mask[s0:e0 + 1:flow_stride] = si
            flow_mask[s0] = si
            flow_mask[e0] = si
            kp_mask[s0:e0 + 1:kp_stride] = True
            kp_mask[s0] = True
            kp_mask[e0] = True
            for f_seed in seed_anchors:
                if s0 <= f_seed <= e0:
                    flow_mask[f_seed] = si
                    kp_mask[f_seed] = True

        max_needed = min(frame_count - 1, max(e for _, e in shots))
        n_flow_tot = int(np.sum(flow_mask >= 0))
        n_kp_tot = int(np.sum(kp_mask))
        print(
            f"[P3 Calib v4] {len(shots)} input shots, fps={fps:.2f}, flow={n_flow_tot} (stride={flow_stride}), "
            f"kp={n_kp_tot} (stride={kp_stride}, batch={kp_batch_sz})",
            flush=True,
        )

        mjpg_path = cache_dir / "frames.mjpg"
        idx_path = cache_dir / "frames.idx"
        use_mjpg = mjpg_path.is_file() and idx_path.is_file() and idx_path.stat().st_size == frame_count * 16
        idx_bytes: bytes | None = None
        if use_mjpg:
            idx_bytes = idx_path.read_bytes()
            mjpg_live_step = estimate_mjpg_live_step(idx_bytes, shots)
            if mjpg_live_step is not None and mjpg_live_step > float(flow_stride):
                print(
                    f"[P3 Calib v4] FrameCache {mjpg_path.name} is sparse "
                    f"(median live step={mjpg_live_step:.1f} > flow_stride={flow_stride}); "
                    f"falling back to exact VideoCapture on {video_path.name}",
                    flush=True,
                )
                use_mjpg = False
                idx_bytes = None
            else:
                f_mjpg = open(mjpg_path, "rb")
                step_info = f", median_step={mjpg_live_step:.1f}" if mjpg_live_step is not None else ""
                print(f"[P3 Calib v4] Using fast random-access FrameCache ({mjpg_path.name}{step_info})", flush=True)
        if not use_mjpg:
            cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")

        f_default = 1.9 * fw
        shot_flow_frames: list[list[int]] = [[] for _ in shots]
        shot_flow_pairs: list[list[tuple[np.ndarray | None, np.ndarray | None, bool] | None]] = [[] for _ in shots]
        shot_flow_ok: list[list[bool]] = [[] for _ in shots]
        shot_hists: list[list[np.ndarray]] = [[] for _ in shots]
        shot_thumbs: list[list[np.ndarray]] = [[] for _ in shots]
        shot_raw_kps: list[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [{} for _ in shots]
        shot_strict_8dof: list[dict[int, tuple[np.ndarray, float, float, int, float, float]]] = [{} for _ in shots]
        clean_ba_anchors: list[dict[str, Any]] = []
        clean_ba_relaxed: list[dict[str, Any]] = []

        prev_gray: list[np.ndarray | None] = [None] * len(shots)
        prev_mask: list[np.ndarray | None] = [None] * len(shots)

        done_flow = 0
        done_kp = 0
        valid_8dof = 0
        sift_rescues = 0
        vo_breaks = 0
        t0 = time.perf_counter()

        kp_pending: list[tuple[np.ndarray, int, int, float, int, int]] = []

        def _flush_kp_batch() -> None:
            nonlocal done_kp, valid_8dof
            if not kp_pending:
                return
            batch_x = (
                kp_pending[0][0]
                if len(kp_pending) == 1
                else np.ascontiguousarray(np.concatenate([item[0] for item in kp_pending], axis=0), dtype=np.float32)
            )
            outs = sess.run(out_names, {inp_name: batch_x})
            hms = outs[hm_idx]
            viss = outs[vis_idx]
            for bi, (_, fi_b, si_b, r_b, left_b, top_b) in enumerate(kp_pending):
                ix, iy, probs, inside = extract_kp_subpix(hms[bi], viss[bi], r_b, left_b, top_b, fw, fh)
                shot_raw_kps[si_b][fi_b] = (ix, iy, probs, inside)
                H, rms, qual, n_inl, wspan, hspan, in_c, in_i = solve_frame_h_from_kps(
                    ix, iy, probs, inside, fw, fh, strict=True,
                    court_verts=court_verts, court_l=court_l, court_w=court_w,
                )
                if H is not None:
                    shot_strict_8dof[si_b][fi_b] = (H, rms, qual, n_inl, wspan, hspan)
                    valid_8dof += 1
                    f_imp = implied_focal_px(H, fw, fh)
                    if f_imp is not None and 0.55 * fw <= f_imp <= 4.8 * fw:
                        R_d, C_rh_d = decompose_h_pose(H, f_imp, fw, fh, court_l=court_l, court_w=court_w)
                        if R_d is not None and C_rh_d is not None and C_rh_d[1] > 15.0 and -C_rh_d[2] > 2.0:
                            rec = {"si": si_b, "fi": fi_b, "cpts": in_c, "ipts": in_i, "R": R_d, "C_rh": C_rh_d, "f_est": f_imp}
                            if n_inl >= 8 and rms <= 3.5 and wspan >= 0.35 * fw and hspan >= 0.14 * fh:
                                clean_ba_anchors.append(rec)
                            elif n_inl >= 7 and rms <= 5.0 and wspan >= 0.30 * fw and hspan >= 0.12 * fh:
                                clean_ba_relaxed.append(rec)
                done_kp += 1
            kp_pending.clear()

        def _process_frame(fidx_i: int, si_i: int, bgr_img: np.ndarray) -> None:
            nonlocal done_flow, sift_rescues, vo_breaks
            hist, thumb = compute_frame_hist_and_thumb(bgr_img)
            half_gray = cv2.cvtColor(cv2.resize(bgr_img, (fw // 2, fh // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            dets = det_by_frame.get(fidx_i) or det_by_frame.get(fidx_i - 1) or det_by_frame.get(fidx_i + 1) or []
            smask = build_static_mask(fh, fw, dets)

            pg = prev_gray[si_i]
            pm = prev_mask[si_i]
            if pg is None or pm is None:
                pair_entry = None
                f_ok = True
            else:
                p0, p1, used_sift, f_ok = match_static_floor_correspondences(
                    pg, half_gray, pm, smask, fw, fh, f_default, sift_obj, bf_matcher
                )
                if f_ok:
                    pair_entry = (p0, p1, used_sift)
                    if used_sift:
                        sift_rescues += 1
                else:
                    pair_entry = None
                    vo_breaks += 1

            shot_flow_frames[si_i].append(fidx_i)
            shot_flow_pairs[si_i].append(pair_entry)
            shot_flow_ok[si_i].append(f_ok)
            shot_hists[si_i].append(hist)
            shot_thumbs[si_i].append(thumb)
            prev_gray[si_i] = half_gray
            prev_mask[si_i] = smask
            done_flow += 1

            if kp_mask[fidx_i]:
                blob, r, left, top = prep_kp(bgr_img)
                kp_pending.append((blob, fidx_i, si_i, r, left, top))
                if len(kp_pending) >= kp_batch_sz:
                    _flush_kp_batch()

            if done_flow % 1000 == 0:
                frac = min(1.0, done_flow / max(n_flow_tot, 1))
                emit_progress(progress_path, 55.0 + 14.0 * frac,
                              f"v4 court calibration scan ({int(frac * 100)}%)", clip_id)
            if done_flow % 5000 == 0:
                _flush_kp_batch()
                dt = time.perf_counter() - t0
                print(
                    f"  [P3 Calib v4] frame {fidx_i}/{max_needed} flow={done_flow}/{n_flow_tot} "
                    f"kp={done_kp}/{n_kp_tot} strict8={valid_8dof} ba_clean={len(clean_ba_anchors)} "
                    f"sift={sift_rescues} vo_brk={vo_breaks} ({done_flow/max(dt,1e-3):.1f} f/s)",
                    flush=True,
                )

        if use_mjpg and idx_bytes is not None:
            needed_indices = np.where(flow_mask >= 0)[0]
            for fidx_np in needed_indices:
                fidx = int(fidx_np)
                off, ln, _ = struct.unpack_from("<QII", idx_bytes, fidx * 16)
                f_mjpg.seek(off)
                bgr = cv2.imdecode(np.frombuffer(f_mjpg.read(ln), dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                _process_frame(fidx, int(flow_mask[fidx]), bgr)
            _flush_kp_batch()
        else:
            fidx = 0
            while fidx <= max_needed:
                si = int(flow_mask[fidx])
                if si >= 0:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    _process_frame(fidx, si, bgr)
                else:
                    if not cap.grab():
                        break
                fidx += 1
            _flush_kp_batch()
    finally:
        if f_mjpg is not None:
            try:
                f_mjpg.close()
            except OSError:
                pass
        if cap is not None:
            cap.release()
        del sess

    # Inject validated --seed-anchors into strict 8-DOF & BA anchor pools before Joint BA
    if seed_anchors:
        seed_injected = 0
        for si in range(len(shots)):
            ff_set = set(shot_flow_frames[si])
            for f_seed, s_anc in seed_anchors.items():
                if f_seed not in ff_set:
                    continue
                shot_strict_8dof[si][f_seed] = (
                    s_anc["H"], s_anc["rms"], s_anc["quality"],
                    s_anc["n_inliers"], s_anc["wspan"], s_anc["hspan"],
                )
                seed_injected += 1
                if s_anc["R"] is not None and s_anc["C_rh"] is not None:
                    if s_anc["C_rh"][1] > 15.0 and -s_anc["C_rh"][2] > 2.0:
                        clean_ba_anchors.append({
                            "si": si,
                            "fi": f_seed,
                            "cpts": s_anc["cpts"],
                            "ipts": s_anc["ipts"],
                            "R": s_anc["R"],
                            "C_rh": s_anc["C_rh"],
                            "f_est": s_anc["f_est"],
                        })
        print(f"[P3 Calib v4] Injected {seed_injected} seed anchor(s) into flow/BA anchor pools", flush=True)

    # Phase 2: Joint Bundle Adjustment for shared 3D main-broadcast arena camera center C_arena
    emit_progress(progress_path, 70.0, "Solving shared 3D arena camera & filtering cutaways", clip_id)
    ba_pool = clean_ba_anchors if len(clean_ba_anchors) >= 8 else (clean_ba_anchors + clean_ba_relaxed)
    t_ba = time.perf_counter()
    C_arena_rh, ba_med_err = estimate_shared_camera_ba(ba_pool, fw, fh, max_ba_anchors=60)
    if C_arena_rh is not None:
        print(
            f"[P3 Calib v4] Joint BA ({min(len(ba_pool), 60)}/{len(ba_pool)} clean anchors) in "
            f"{time.perf_counter() - t_ba:.2f}s -> C_arena=({C_arena_rh[0]:.2f}, {C_arena_rh[1]:.2f}, {-C_arena_rh[2]:.2f}) m, "
            f"med_err={ba_med_err:.2f} px",
            flush=True,
        )
    else:
        print("[P3 Calib v4] WARNING: insufficient clean anchors for Joint BA; falling back to 8-DOF only", flush=True)

    # Phase 3: Intra-shot visual cut split + fixed-C_arena 4-DOF PTZ gating + hybrid anchor & 4-DOF flow fusion
    new_trusted: dict[int, tuple[np.ndarray, float]] = {}
    cleaned_shots: list[list[int]] = []
    n_visual_subs = 0
    n_rejected_subs = 0
    n_ptz_anchors = 0
    n_8dof_anchors = 0

    for si, (_orig_s0, _orig_e0) in enumerate(shots):
        ffs = shot_flow_frames[si]
        if len(ffs) < 4:
            continue
        vis_ranges = split_shot_on_visual_cuts(ffs, shot_hists[si], shot_thumbs[si], shot_flow_ok[si], fps)
        n_visual_subs += len(vis_ranges)

        for r_lo, r_hi in vis_ranges:
            sub_ffs = ffs[r_lo : r_hi + 1]
            sub_pairs = shot_flow_pairs[si][r_lo : r_hi + 1]
            if len(sub_ffs) < 4:
                n_rejected_subs += 1
                continue

            # Evaluate every 10 Hz KP frame in this visual sub-shot with fixed-C_arena 4-DOF PTZ
            kp_eval: dict[int, dict[str, Any]] = {}
            if C_arena_rh is not None:
                for fi in sub_ffs:
                    raw = shot_raw_kps[si].get(fi)
                    if raw is None:
                        continue
                    ix, iy, probs, inside = raw
                    sel = (probs >= 0.42) & inside
                    if int(np.sum(sel)) < 4:
                        sel = (probs >= 0.35) & inside
                    if int(np.sum(sel)) < 4:
                        kp_eval[fi] = {"is_valid_main": False, "all_med_err": 999.0, "ptz": None, "has_kps": False}
                        continue
                    ptz_res = solve_ptz_fixed_c(
                        court_verts[sel], np.stack([ix[sel], iy[sel]], axis=1), probs[sel],
                        C_arena_rh, fw, fh, court_l=court_l, court_w=court_w,
                    )
                    if ptz_res is None:
                        kp_eval[fi] = {"is_valid_main": False, "all_med_err": 999.0, "ptz": None, "has_kps": False}
                    else:
                        kp_eval[fi] = {
                            "is_valid_main": ptz_res["is_valid_main"],
                            "all_med_err": ptz_res["all_med_err"],
                            "ptz": ptz_res,
                            "has_kps": True,
                        }
                for f_seed in sub_ffs:
                    s_anc = seed_anchors.get(f_seed)
                    if s_anc is not None:
                        kp_eval[f_seed] = {
                            "is_valid_main": True,
                            "all_med_err": float(s_anc["rms"]),
                            "ptz": {
                                "H": s_anc["H"],
                                "f_px": float(s_anc["f_est"]),
                                "all_med_err": float(s_anc["rms"]),
                                "n_inl": int(s_anc["n_inliers"]),
                                "n_tot": int(s_anc["n_inliers"]),
                                "rms_inl": float(s_anc["rms"]),
                                "is_valid_main": True,
                            },
                            "has_kps": True,
                        }
                ptz_ranges = _trim_and_split_by_ptz(
                    sub_ffs, kp_eval, fps,
                    seed_frames=set(seed_anchors.keys()) if seed_anchors else None,
                )
            else:
                ptz_ranges = [(0, len(sub_ffs) - 1)]

            if not ptz_ranges:
                med_e = float(np.median([v["all_med_err"] for v in kp_eval.values()])) if kp_eval else 999.0
                print(
                    f"  [P3 Gate] REJECT sub-shot S{si} [{sub_ffs[0]}..{sub_ffs[-1]}] "
                    f"(med_ptz_err={med_e:.1f}px, valid_ptz=0)",
                    flush=True,
                )
                n_rejected_subs += 1
                continue

            for p_lo, p_hi in ptz_ranges:
                c_ffs = sub_ffs[p_lo : p_hi + 1]
                c_pairs = sub_pairs[p_lo : p_hi + 1]
                s0_c, e0_c = int(c_ffs[0]), int(c_ffs[-1])
                sub_has_seed = bool(seed_anchors) and any(fi in seed_anchors for fi in c_ffs)

                if C_arena_rh is not None:
                    sub_errs = [kp_eval[fi]["all_med_err"] for fi in c_ffs if fi in kp_eval and kp_eval[fi]["all_med_err"] < 900.0]
                    valid_ptz_cnt = sum(1 for fi in c_ffs if fi in kp_eval and kp_eval[fi]["is_valid_main"])
                    sub_med_err = float(np.median(sub_errs)) if sub_errs else 999.0
                    if (not sub_has_seed and sub_med_err > 25.0) or valid_ptz_cnt < (1 if sub_has_seed else 2):
                        print(
                            f"  [P3 Gate] REJECT sub-shot S{si} [{s0_c}..{e0_c}] "
                            f"(med_ptz_err={sub_med_err:.1f}px, valid_ptz={valid_ptz_cnt})",
                            flush=True,
                        )
                        n_rejected_subs += 1
                        continue
                else:
                    sub_med_err = 0.0

                # Build hybrid anchors: crisp wide-spread 8-DOF primary on wide shots, 4-DOF PTZ primary on narrow views
                g9_chk = visible_image_grid(fw, fh)
                anc_8dof: dict[int, tuple[np.ndarray, float, float, float]] = {}
                anc_ptz: dict[int, dict[str, Any]] = {}
                kp_in_sub = 0
                for fi in c_ffs:
                    ev = kp_eval.get(fi)
                    if fi in shot_raw_kps[si]:
                        kp_in_sub += 1
                    ptz = ev["ptz"] if (ev is not None and ev["is_valid_main"]) else None
                    s8 = shot_strict_8dof[si].get(fi)

                    chosen_8: tuple[np.ndarray, float, float, float] | None = None
                    if s8 is not None:
                        H8, rms8, qual8, n_inl8, _, _ = s8
                        f8 = implied_focal_px(H8, fw, fh)
                        agrees = False
                        if ptz is not None:
                            c8 = project_pts(g9_chk, np.linalg.inv(H8))
                            p_check = project_pts(c8, ptz["H"])
                            if np.all(np.isfinite(p_check)) and float(np.median(np.linalg.norm(p_check - g9_chk, axis=1))) <= 28.0:
                                agrees = True
                        elif C_arena_rh is None or (n_inl8 >= 7 and rms8 <= 4.0):
                            agrees = True
                        if agrees:
                            chosen_8 = (H8, rms8, max(0.5, 2.5 * qual8), float(f8 or (ptz["f_px"] if ptz is not None else f_default)))

                    # Try PTZ-verified medium 8-DOF (n_inl >= 6, rms <= 3.5) when strict 8-DOF missed
                    if chosen_8 is None and ptz is not None and fi in shot_raw_kps[si]:
                        ix, iy, probs, inside = shot_raw_kps[si][fi]
                        H8l, rms8l, qual8l, n_inl8l, _, _, _, _ = solve_frame_h_from_kps(
                            ix, iy, probs, inside, fw, fh, strict=False,
                            court_verts=court_verts, court_l=court_l, court_w=court_w,
                        )
                        if H8l is not None and n_inl8l >= 6 and rms8l <= 3.5:
                            c8l = project_pts(g9_chk, np.linalg.inv(H8l))
                            p_check = project_pts(c8l, ptz["H"])
                            if np.all(np.isfinite(p_check)) and float(np.median(np.linalg.norm(p_check - g9_chk, axis=1))) <= 16.0:
                                f8l = implied_focal_px(H8l, fw, fh) or ptz["f_px"]
                                chosen_8 = (H8l, rms8l, max(0.4, 1.5 * qual8l), float(f8l))

                    if chosen_8 is not None:
                        anc_8dof[fi] = chosen_8
                    if ptz is not None:
                        anc_ptz[fi] = ptz

                # On wide shots with abundant crisp 8-DOF anchors, keep PTZ as low-weight gap-filler so it never pulls 8-DOF off
                abundant_8dof = (len(anc_8dof) >= 6) and (len(anc_8dof) >= 0.30 * max(1, kp_in_sub))
                sub_anchors: dict[int, tuple[np.ndarray, float, float, float]] = {}
                anchor_f_pts: list[tuple[int, float]] = []
                for fi in c_ffs:
                    s_anc = seed_anchors.get(fi)
                    if s_anc is not None:
                        sub_anchors[fi] = (s_anc["H"], s_anc["rms"], s_anc["quality"], float(s_anc["f_est"]))
                        anchor_f_pts.append((fi, float(s_anc["f_est"])))
                        n_8dof_anchors += 1
                    elif fi in anc_8dof:
                        sub_anchors[fi] = anc_8dof[fi]
                        anchor_f_pts.append((fi, anc_8dof[fi][3]))
                        n_8dof_anchors += 1
                    elif fi in anc_ptz:
                        ptz = anc_ptz[fi]
                        w_scale = 0.14 if abundant_8dof else 0.50
                        qual_ptz = float(ptz["n_inl"]) * w_scale / max(1.8, ptz["rms_inl"])
                        sub_anchors[fi] = (ptz["H"], ptz["rms_inl"], qual_ptz, float(ptz["f_px"]))
                        anchor_f_pts.append((fi, float(ptz["f_px"])))
                        n_ptz_anchors += 1

                if len(sub_anchors) < (1 if sub_has_seed else 2):
                    n_rejected_subs += 1
                    continue

                # Interpolate smooth per-frame focal length for exact 4-DOF spherical rotational+zoom flow
                anchor_f_pts.sort(key=lambda t: t[0])
                af_x = np.array([t[0] for t in anchor_f_pts], dtype=np.float64)
                af_y = np.array([t[1] for t in anchor_f_pts], dtype=np.float64)
                f_med_sub = float(np.clip(np.median(af_y), 0.6 * fw, 4.5 * fw))
                # Clamp focal outliers before interpolating
                af_y = np.clip(af_y, 0.65 * f_med_sub, 1.45 * f_med_sub)
                per_k_f = np.interp(np.array(c_ffs, dtype=np.float64), af_x, af_y)

                # Re-fit exact 4-DOF spherical rotational + zoom dH using instantaneous sub-shot focal length
                c_dhs: list[np.ndarray | None] = [None] * len(c_ffs)
                c_shifts: list[float] = [0.0] * len(c_ffs)
                for k in range(1, len(c_ffs)):
                    pe = c_pairs[k]
                    if pe is None:
                        continue
                    p0_k, p1_k, used_sift_k = pe
                    if p0_k is None or p1_k is None:
                        continue
                    dH_k, sh_k = _fit_rotational_dh(
                        p0_k, p1_k, fw, fh, float(per_k_f[k - 1]),
                        max_shift=180.0 if used_sift_k else 120.0,
                    )
                    c_dhs[k] = dH_k
                    c_shifts[k] = sh_k

                fallback_span_s = (
                    max(2.0, (e0_c - s0_c) / max(fps, 1.0) + 1.0)
                    if sub_has_seed
                    else 2.0
                )
                res = fuse_shot_flow_and_anchors(
                    s0_c, e0_c, c_ffs, c_dhs, c_shifts, sub_anchors, fw, fh, fps,
                    court_l=court_l, court_w=court_w,
                    max_fallback_span_s=fallback_span_s,
                )
                if res:
                    ks_res = sorted(res.keys())
                    new_trusted.update(res)
                    cleaned_shots.append([int(ks_res[0]), int(ks_res[-1])])
                    print(
                        f"  [P3 Gate] KEEP   sub-shot S{si} [{ks_res[0]}..{ks_res[-1]}] "
                        f"({len(res)}f, anchors={len(sub_anchors)}, med_ptz={sub_med_err:.1f}px, f={f_med_sub:.0f}px)",
                        flush=True,
                    )

    cleaned_shots.sort(key=lambda pair: pair[0])
    print(
        f"[P3 Calib v4] Sub-shot summary: input={len(shots)} -> visual={n_visual_subs} -> kept={len(cleaned_shots)} "
        f"(rejected={n_rejected_subs}, 8dof_anc={n_8dof_anchors}, ptz_anc={n_ptz_anchors})",
        flush=True,
    )
    return new_trusted, cleaned_shots, sift_rescues, vo_breaks


def _measure_jitter(
    hmap: dict[int, tuple[np.ndarray, float]],
    label: str,
    fw: int,
    fh: int,
    court_l: float,
    court_w: float,
) -> None:
    """Log on-screen and court-floor 2nd-difference smoothness statistics for calibrated frames."""
    fs = sorted(hmap.keys())
    if len(fs) < 3:
        print(f"  [{label}] insufficient frames ({len(fs)}) for jitter stats", flush=True)
        return
    grid = visible_image_grid(fw, fh)
    test_pts = np.array(
        [[0.0, 0.0], [court_l * 0.5, court_w * 0.5], [court_l, court_w], [5.79, 5.18], [court_l - 5.79, court_w - 5.18]],
        dtype=np.float32,
    )
    amed_l: list[float] = []
    a_onscr_l: list[float] = []
    a_vis_m_l: list[float] = []
    big_j = 0
    for i in range(1, len(fs) - 1):
        f0, f1, f2 = fs[i - 1], fs[i], fs[i + 1]
        if f1 - f0 == 1 and f2 - f1 == 1:
            p0 = project_pts(test_pts, hmap[f0][0])
            p1 = project_pts(test_pts, hmap[f1][0])
            p2 = project_pts(test_pts, hmap[f2][0])
            acc_all = np.linalg.norm(p2 - 2 * p1 + p0, axis=1)
            med_acc = float(np.median(acc_all))
            max_v = float(np.max(np.linalg.norm(p1 - p0, axis=1)))
            amed_l.append(med_acc)
            # On-screen 2nd-diff: project frame f1's visible court floor points through f0, f1, f2
            c1 = project_pts(grid, np.linalg.inv(hmap[f1][0]))
            q0 = project_pts(c1, hmap[f0][0])
            q2 = project_pts(c1, hmap[f2][0])
            on_acc = float(np.median(np.linalg.norm(q2 - 2.0 * grid + q0, axis=1)))
            a_onscr_l.append(on_acc)
            if med_acc > 2.0 or max_v > 25.0:
                big_j += 1
            c0 = project_pts(grid, np.linalg.inv(hmap[f0][0]))
            c2 = project_pts(grid, np.linalg.inv(hmap[f2][0]))
            a_vis_m_l.append(float(np.median(np.linalg.norm(c2 - 2 * c1 + c0, axis=1))))
    if not amed_l:
        return
    amed = np.array(amed_l)
    a_onscr = np.array(a_onscr_l)
    a_vis_m = np.array(a_vis_m_l)
    print(
        f"  [{label}] on-screen 2nd-diff (px/f^2): p50={np.median(a_onscr):.4f} "
        f"p90={np.percentile(a_onscr, 90):.4f} p99={np.percentile(a_onscr, 99):.4f} | "
        f"5pt med p90={np.percentile(amed, 90):.4f} p99={np.percentile(amed, 99):.4f} | "
        f"vis-floor p90={np.percentile(a_vis_m, 90) * 100:.2f}cm/f^2 | big_jumps={big_j}",
        flush=True,
    )


def _write_calib_bvbin(
    calib_path: Path,
    frame_count: int,
    fw: int,
    fh: int,
    new_trusted: dict[int, tuple[np.ndarray, float]],
) -> None:
    """Atomically write BVCAL001 binary calibration table to `calib_path`."""
    calib_tmp = calib_path.parent / "calib.bvbin.tmp"
    zero9 = (0.0,) * 9
    try:
        with open(calib_tmp, "wb", buffering=4 * 1024 * 1024) as f_out:
            f_out.write(struct.pack("<8sIIII", b"BVCAL001", frame_count, frame_count, fw, fh))
            buf = bytearray()
            for fi in range(frame_count):
                entry = new_trusted.get(fi)
                if entry is not None:
                    h9 = tuple(float(v) for v in entry[0].reshape(9))
                    buf += struct.pack("<I9dfBBBx", fi, *h9, float(entry[1]), 1, 1, 0)
                else:
                    buf += struct.pack("<I9dfBBBx", fi, *zero9, 0.0, 0, 0, 1)
                if len(buf) >= 2 * 1024 * 1024:
                    f_out.write(buf)
                    buf.clear()
            if buf:
                f_out.write(buf)
        os.replace(calib_tmp, calib_path)
    finally:
        if calib_tmp.exists():
            try:
                calib_tmp.unlink()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Stage P3 court calibration (`calib.bvbin` v4)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--pass-a-ckpt", default="")
    ap.add_argument("--flow-stride", type=int, default=0, help="0 = auto (~30 fps)")
    ap.add_argument("--kp-stride", type=int, default=0, help="0 = auto (~10 fps)")
    ap.add_argument("--kp-model", default="", help="Optional court keypoint ONNX path (empty = auto-detect court_keypoints_v3 -> v2 -> v1)")
    ap.add_argument("--seed-anchors", default="", help="Optional JSON list of {frame, points: [[kp_idx, x, y], ...]} high-confidence seed anchors")
    ap.add_argument("--progress-json", default="")
    ap.add_argument("--max-shots", type=int, default=0)
    ap.add_argument("--refine-existing", action="store_true", help="Apply dense PCHIP+C2 visible-grid smoothing to existing calib.bvbin")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    video_path = (PROJECT / args.video) if not Path(args.video).is_absolute() else Path(args.video)
    cache_dir = (PROJECT / args.cache) if not Path(args.cache).is_absolute() else Path(args.cache)
    progress_path = Path(args.progress_json) if args.progress_json else None

    match_path = cache_dir / "match.json"
    manifest = json.loads(match_path.read_text(encoding="utf-8"))
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    clip_id = str(manifest.get("clipId", cache_dir.name))
    frame_count = int(meta["frames"])
    fw = int(meta["w"])
    fh = int(meta["h"])
    fps = float(meta["fps"])
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    court_l, court_w = load_court_dims(manifest)
    court_verts = nba_court_vertices(court_l, court_w)

    # Default ~30 Hz optical flow (stride=2 @ 60fps) and ~10 Hz keypoints (stride=6 @ 60fps)
    flow_stride = args.flow_stride if args.flow_stride > 0 else max(1, int(round(fps / 30.0)))
    kp_stride = args.kp_stride if args.kp_stride > 0 else max(flow_stride * 2, int(round(fps / 10.0)))
    kp_stride = max(flow_stride, int(round(kp_stride / flow_stride)) * flow_stride)

    shots = [[int(s), int(e)] for s, e in manifest.get("shots", [])]
    if args.max_shots > 0:
        shots = shots[:args.max_shots]
    if not shots:
        shots = [[0, max(0, frame_count - 1)]]

    calib_path = cache_dir / "calib.bvbin"
    cleaned_shots: list[list[int]] | None = None

    if args.refine_existing:
        new_trusted = _refine_existing_calib(
            calib_path, cache_dir, frame_count, shots, flow_stride, fw, fh, fps, court_l, court_w
        )
        sift_rescues = vo_breaks = 0
    else:
        new_trusted, cleaned_shots, sift_rescues, vo_breaks = _run_calibration_pipeline(
            args, video_path, cache_dir, progress_path, clip_id,
            frame_count, fw, fh, fps, court_l, court_w, court_verts,
            shots, flow_stride, kp_stride,
        )

    # Verify zero C++ checkCalibH rejections on every output frame
    cpp_reject = 0
    for fi, (Hf, _) in list(new_trusted.items()):
        if not cpp_check_calib_h(Hf, fw, fh, court_l=court_l, court_w=court_w, max_scale_mult=8.0):
            cpp_reject += 1
            del new_trusted[fi]

    print(
        f"[P3 Calib v4] Fused {len(new_trusted)}/{frame_count} trusted frames "
        f"(cpp_reject={cpp_reject}, sift_rescues={sift_rescues}, vo_breaks={vo_breaks}) in {(time.perf_counter()-t_all)/60:.2f} min",
        flush=True,
    )
    _measure_jitter(new_trusted, "calib_v4", fw, fh, court_l, court_w)

    if args.max_shots > 0:
        print("[P3 Calib v4] Dry-run complete (--max-shots > 0); calib.bvbin and match.json not modified.", flush=True)
        return

    _write_calib_bvbin(calib_path, frame_count, fw, fh, new_trusted)

    # Atomically update match.json's `shots` field (preserving all other keys!)
    if cleaned_shots is not None and len(cleaned_shots) > 0:
        manifest["shots"] = cleaned_shots
        write_json_atomic(match_path, manifest)
        print(f"[P3 Calib v4] Updated {match_path} shots -> {len(cleaned_shots)} cleaned broadcast sub-shots", flush=True)

    emit_progress(progress_path, 75.0, "Court calibration v4 complete", clip_id)
    print(f"[P3 Calib v4 DONE] Wrote {calib_path} ({len(new_trusted)} trusted frames) in {(time.perf_counter()-t_all)/60:.2f} min", flush=True)
