"""Top-level Pass C v4 pipeline orchestration, feature caching, and coverage reporting."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np
import torch

from ..ball.types import BallCamera  # noqa: F401
from .crop_quality import normalize_floor_palette, select_quality_crops
from .features import extract_multicue_features, whiten_team_features
from .ocr_scoring import score_segments_jersey
from .solver import solve_game_identities_and_trim
from .specialist import PerGamePlayerSpecialist
from .tracklets import _resolve_crop_ref_frames_from_pass_a, split_tracks_into_segments
from .types import (
    DARK_TEAM_L_THRESHOLD,
    PASS_C_VERSION,
    PROJECT_ROOT,
    Segment,
    _get_soft_roster_prior_compat,
)


def _compute_cache_signatures(
    all_track_meta: dict[Any, Any],
    shots: list[Any],
    jersey_ckpt: Path | None,
    jersey_v4_onnx: Path | None,
    ocr_onnx: Path | None,
    cA: np.ndarray,
    cB: np.ndarray,
    floor_lab_override: tuple[np.ndarray, float | np.ndarray] | None = None,
) -> dict[str, str]:
    """Compute collision-proof cache signatures binding version, shots, models, team Lab, floor palette, and tracks."""
    shots_sig = hashlib.sha256(
        json.dumps([[int(s0), int(e0)] for s0, e0 in shots], separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    def _file_sig(p: Path | None) -> str:
        if p is None or not Path(p).is_file():
            return "none"
        st = Path(p).stat()
        return f"{Path(p).name}:{st.st_size}:{int(st.st_mtime)}"

    def _round_lab(vec: np.ndarray) -> list[float]:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
        return [round(float(v), 1) for v in arr[:3]]

    floor_sig_obj: dict[str, Any] | None = None
    if floor_lab_override is not None:
        pal = normalize_floor_palette(floor_lab_override[0], floor_lab_override[1])
        if pal is not None:
            centers, tols = pal
            floor_sig_obj = {
                "c": [[round(float(x), 1) for x in row] for row in centers],
                "t": [round(float(t), 1) for t in tols],
            }

    dark_sig = (int(float(cA[0]) < DARK_TEAM_L_THRESHOLD), int(float(cB[0]) < DARK_TEAM_L_THRESHOLD))
    model_sig = hashlib.sha256(
        json.dumps(
            [
                _file_sig(jersey_v4_onnx),
                _file_sig(jersey_ckpt),
                _file_sig(ocr_onnx),
                dark_sig,
                _round_lab(cA),
                _round_lab(cB),
                floor_sig_obj,
            ],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    track_summary = [
        (int(tid), int(tm["team"]), int(tm["first"]), int(tm["last"]), int(tm.get("n_obs", 0)), len(tm.get("crop_refs") or ()))
        for tid, tm in sorted(all_track_meta.items())
    ]
    track_sig = hashlib.sha256(
        json.dumps(track_summary, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "pass_c_version": PASS_C_VERSION,
        "shots_sig": shots_sig,
        "model_sig": model_sig,
        "track_sig": track_sig,
    }


def _attach_on_court_fractions(segments: list[Segment], on_court_tracks: dict[Any, Any]) -> None:
    """Compute exact fraction of frames each segment is active in `on_court_tracks`."""
    if not on_court_tracks:
        for seg in segments:
            seg.on_court_frac = 1.0
        return
    frames_by_tid: dict[int, list[int]] = defaultdict(list)
    for fi, tlist in on_court_tracks.items():
        fi_i = int(fi)
        for rec in tlist:
            frames_by_tid[int(rec[0])].append(fi_i)
    for flist in frames_by_tid.values():
        flist.sort()
    for seg in segments:
        flist = frames_by_tid.get(seg.tid)
        if not flist:
            seg.on_court_frac = 0.0
            continue
        cnt = bisect_right(flist, seg.last) - bisect_left(flist, seg.first)
        seg.on_court_frac = float(np.clip(cnt / float(max(1, seg.duration_frames)), 0.0, 1.0))


def _compute_on_court_coverage(
    intervals: list[tuple[int, int, int, int, str]],
    on_court_tracks: dict[Any, Any],
) -> tuple[float, int, int]:
    """Compute exact on-court player-frame jersey coverage over `on_court_tracks`."""
    by_tid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for tid, f0, f1, _, _ in intervals:
        by_tid[int(tid)].append((int(f0), int(f1)))
    tot = 0
    lab = 0
    for fi, tlist in on_court_tracks.items():
        fi_i = int(fi)
        for rec in tlist:
            tid = int(rec[0])
            tot += 1
            for f0, f1 in by_tid.get(tid, ()):
                if f0 <= fi_i <= f1:
                    lab += 1
                    break
    return (float(lab) / max(1, tot)), lab, tot


def run_pass_c_v4(
    all_track_meta: dict[Any, Any],
    on_court_tracks: dict[Any, Any],
    shard_dir: Path,
    fwd_h_map: dict[Any, Any],
    shots: list[Any],
    cA: np.ndarray,
    cB: np.ndarray,
    fps: float,
    team_a_code: str,
    team_b_code: str,
    jersey_ckpt: Path | None = None,
    jersey_v4_onnx: Path | None = None,
    ocr_onnx: Path | None = None,
    roster_prior_mode: str = "auto",
    work_dir: Path | None = None,
    force_c: bool = False,
    device: torch.device | str | None = None,
    all_frame_tracks: dict[Any, Any] | None = None,
    crop_ref_frames: dict[Any, Any] | None = None,
    fw: int = 1280,
    fh: int = 720,
    project_root: Path | None = None,
    game_date: str | None = None,
    floor_lab_override: tuple[np.ndarray, float | np.ndarray] | None = None,
    allow_online: bool | None = None,
) -> tuple[list[tuple[int, int, int, int, str]], dict[str, Any]]:
    """Execute full Pass C v4 automatic per-game jersey specialization & multi-interval solver.

    Inputs:
      all_track_meta: dict {tid: track metadata dict from Pass B}
      on_court_tracks: dict {fi: list of on-court track tuples}
      shard_dir: Path to Pass A `crop_shards` directory
      fwd_h_map: dict {fi: 3x3 court-to-image floor homography}
      shots: list of [start_frame, end_frame] broadcast shot intervals
      cA, cB: team 1 and team 2 CIE Lab centroids (float32[3])
      fps: video frame rate (Hz)
      team_a_code, team_b_code: 3-letter NBA team codes or 'HOME'/'AWAY'
      jersey_ckpt: Path to fallback `jersey_reader_v3_rtx5060.pth`
      jersey_v4_onnx: optional Path to drop-in `jersey_reader_v4_t4.onnx` (auto-checked if None)
      ocr_onnx: optional Path to `ch_PP-OCRv3_rec_infer.onnx` (auto-resolved if None)
      roster_prior_mode: 'auto' (soft NBA prior) or 'off' (purely unsupervised)
      work_dir: Path to clip work directory for `pass_c_v4_feats_ckpt.pkl` caching
      force_c: if True, bypass feature cache and recompute crop/CNN/OCR/DINOv2 features
      device: torch device or 'cuda'/'cpu' (auto-detected if None)
      all_frame_tracks: optional full per-frame tracks dict (falls back to `on_court_tracks`)
      crop_ref_frames: optional {(sh_id, idx_in): fi} map (auto-loaded from pass_a_ckpt if None)
      fw, fh: video frame width and height in pixels (default 1280x720)
      project_root: optional repository root path
    Returns:
      (assigned_intervals, stats_dict) where `assigned_intervals` is a sorted list of
      `(tid, first_frame, last_frame, team_id, jersey_str)` guaranteed to have strictly 0
      same-frame duplicate `(team_id, jersey_str)` assignments.
    """
    t_all = time.perf_counter()
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    shard_path = Path(shard_dir)
    work_path = Path(work_dir) if work_dir is not None else None

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    else:
        dev = device

    # Resolve optional drop-in v4 ONNX & default PP-OCRv3 paths cleanly
    eff_v4_onnx: Path | None = Path(jersey_v4_onnx) if jersey_v4_onnx else (root / "bin" / "data" / "models" / "jersey_reader_v4_t4.onnx")
    if eff_v4_onnx is not None and not eff_v4_onnx.is_file():
        eff_v4_onnx = None
    eff_ckpt = Path(jersey_ckpt) if jersey_ckpt else (root / "obj" / "minimap_vision" / "jersey_reader_v3_rtx5060.pth")
    eff_ocr = (
        Path(ocr_onnx)
        if ocr_onnx
        else (root / "obj" / "minimap_vision" / "ocr" / "rapidocr_onnxruntime" / "models" / "ch_PP-OCRv3_rec_infer.onnx")
    )

    frame_tracks = all_frame_tracks if all_frame_tracks is not None else on_court_tracks
    sigs = _compute_cache_signatures(
        all_track_meta,
        shots,
        eff_ckpt,
        eff_v4_onnx,
        eff_ocr,
        cA,
        cB,
        floor_lab_override=floor_lab_override,
    )
    ckpt_path = (work_path / "pass_c_v4_feats_ckpt.pkl") if work_path is not None else None

    loaded_cache = False
    segments: list[Segment] = []
    probs_by_seg: dict[int, np.ndarray] = {}
    ocr_by_seg: dict[int, dict[str, Any]] = {}
    legibility_by_seg: dict[int, float] = {}
    raw_feats: dict[str, Any] = {}
    model_used = "cached"

    if ckpt_path is not None and ckpt_path.is_file() and not force_c:
        try:
            with open(ckpt_path, "rb") as f:
                ck = pickle.load(f)
            if not isinstance(ck, dict):
                raise ValueError(f"Expected dict feature cache, got {type(ck).__name__}")
            if (
                ck.get("pass_c_version") == sigs["pass_c_version"]
                and ck.get("shots_sig") == sigs["shots_sig"]
                and ck.get("model_sig") == sigs["model_sig"]
                and ck.get("track_sig") == sigs["track_sig"]
            ):
                segments = ck["segments"]
                probs_by_seg = ck["probs_by_seg"]
                ocr_by_seg = ck["ocr_by_seg"]
                legibility_by_seg = ck.get("legibility_by_seg", {})
                raw_feats = ck["raw_feats"]
                model_used = str(ck.get("model_used", "cached"))
                loaded_cache = True
                print(
                    f"[Pass C v4] Resumed feature cache ({len(segments)} segments, "
                    f"model={model_used}, sig={sigs['track_sig'][:8]})",
                    flush=True,
                )
            else:
                print("[Pass C v4] Stale pass_c_v4_feats_ckpt.pkl signature mismatch; recomputing...", flush=True)
        except Exception as exc:
            print(f"[Pass C v4 WARN] Failed loading corrupt/unreadable feature cache ({exc}); recomputing...", flush=True)

    if not loaded_cache:
        # Check whether any crop_ref lacks frame index fi
        need_ref_map = (crop_ref_frames is None) and any(
            len(cr) < 4 for tm in all_track_meta.values() for cr in (tm.get("crop_refs") or ())
        )
        eff_ref_frames = crop_ref_frames if crop_ref_frames is not None else (
            _resolve_crop_ref_frames_from_pass_a(work_path) if need_ref_map else {}
        )

        # Stage 1: Pure sub-tracklet splitting
        segments = split_tracks_into_segments(
            all_track_meta=all_track_meta,
            frame_tracks=frame_tracks,
            shots=shots,
            fps=fps,
            crop_ref_frames=eff_ref_frames,
        )
        n_split_extra = max(0, len(segments) - len(all_track_meta))
        print(
            f"[Pass C v4 Split] {len(all_track_meta)} tracks -> {len(segments)} pure segments "
            f"(+{n_split_extra} crossing/long-track splits)",
            flush=True,
        )

        # Stage 2: Quality-gated crop selection across ALL crop_refs
        torsos_by_seg, bodies_by_seg, crop_meta_by_seg, floor_lab, floor_tol = select_quality_crops(
            segments=segments,
            shard_dir=shard_path,
            frame_tracks=frame_tracks,
            cA=cA,
            cB=cB,
            floor_lab_override=floor_lab_override,
        )

        # Stage 3: Calibrated multi-view jersey inference + PP-OCRv3
        probs_by_seg, ocr_by_seg, torso_emb_by_seg, legibility_by_seg, model_used = score_segments_jersey(
            segments=segments,
            torsos_by_seg=torsos_by_seg,
            crop_meta_by_seg=crop_meta_by_seg,
            cA=cA,
            cB=cB,
            jersey_ckpt=eff_ckpt,
            jersey_v4_onnx=eff_v4_onnx,
            ocr_onnx=eff_ocr,
            device=dev,
        )

        # Stage 4: 4-cue multi-cue appearance extraction (DINOv2 + body parts + 3D height + torso struct)
        raw_feats = extract_multicue_features(
            segments=segments,
            bodies_by_seg=bodies_by_seg,
            torsos_by_seg=torsos_by_seg,
            torso_emb_by_seg=torso_emb_by_seg,
            fwd_h_map=fwd_h_map,
            frame_tracks=frame_tracks,
            shots=shots,
            fw=fw,
            fh=fh,
            floor_lab=floor_lab,
            floor_tol=floor_tol,
            device=dev,
            cA=cA,
            cB=cB,
        )

        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = ckpt_path.with_suffix(".tmp")
            with open(tmp_p, "wb") as f:
                pickle.dump(
                    {
                        **sigs,
                        "model_used": model_used,
                        "segments": segments,
                        "probs_by_seg": probs_by_seg,
                        "ocr_by_seg": ocr_by_seg,
                        "legibility_by_seg": legibility_by_seg,
                        "raw_feats": raw_feats,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp_p, ckpt_path)

    # Attach exact on-court fraction to every segment (even when resumed from feature cache!)
    _attach_on_court_fractions(segments, on_court_tracks)

    # Stage 4b: Within-team shrinkage whitening & Z-score calibration (< 0.1 s)
    feat_bundle = whiten_team_features(
        segments=segments,
        raw_dino=raw_feats.get("raw_dino", {}),
        raw_parts=raw_feats.get("raw_parts", {}),
        raw_heights=raw_feats.get("raw_heights", {}),
        raw_torso_emb=raw_feats.get("raw_torso", {}),
    )

    # Stage 5: Automatic per-game player specialization (online Ridge + 2-round EM)
    # Precompute both teams' soft priors once so each team receives its opponent's prior (opp_prior)
    # for opponent-leak suppression in Stage 5 & Stage 6 without redundant boxscore lookups.
    pre_priors: dict[int, set[str] | None] = {}
    for tm, tcode, opp_code in ((1, team_a_code, team_b_code), (2, team_b_code, team_a_code)):
        pre_priors[tm] = _get_soft_roster_prior_compat(
            team_code=tcode,
            mode=roster_prior_mode,
            project_root=root,
            game_date=game_date,
            allow_online=allow_online,
            opponent_code=opp_code,
        )

    specialists: dict[int, PerGamePlayerSpecialist] = {}
    soft_priors: dict[int, set[str] | None] = {}
    opp_priors: dict[int, set[str] | None] = {}
    spec_summaries: dict[int, dict[str, Any]] = {}
    for tm, tcode, opp_code in ((1, team_a_code, team_b_code), (2, team_b_code, team_a_code)):
        other_tm = 2 if tm == 1 else 1
        sp = PerGamePlayerSpecialist(
            team_id=tm,
            team_code=tcode,
            roster_prior_mode=roster_prior_mode,
            project_root=root,
            game_date=game_date,
            opponent_code=opp_code,
            opp_prior=pre_priors.get(other_tm),
            allow_online=allow_online,
            soft_prior=pre_priors.get(tm),
        )
        spec_summaries[tm] = sp.fit_em(
            segments=segments,
            probs_by_seg=probs_by_seg,
            ocr_by_seg=ocr_by_seg,
            feat_bundle=feat_bundle,
            n_shots=max(1, len(shots)),
            fps=fps,
            n_rounds=2,
        )
        specialists[tm] = sp
        soft_priors[tm] = sp.soft_prior
        opp_priors[tm] = sp.opp_prior

    # Stage 6: Lineup-continuity shot solver + 4-to-5 / 3-to-5 closure + interval trimming
    intervals, solver_stats = solve_game_identities_and_trim(
        segments=segments,
        probs_by_seg=probs_by_seg,
        ocr_by_seg=ocr_by_seg,
        specialists=specialists,
        feat_bundle=feat_bundle,
        shots=shots,
        fps=fps,
        soft_priors=soft_priors,
        opp_priors=opp_priors,
    )

    # Compute final track-weighted and on-court coverage stats
    tot_w = sum(max(1, int(tm["last"]) - int(tm["first"]) + 1) for tm in all_track_meta.values())
    lab_w = sum(max(1, f1 - f0 + 1) for _, f0, f1, _, _ in intervals)
    on_cov, on_lab, on_tot = _compute_on_court_coverage(intervals, on_court_tracks)

    unique_jerseys: dict[int, set[str]] = {1: set(), 2: set()}
    for _, _, _, tm, j in intervals:
        unique_jerseys[tm].add(j)

    elapsed_s = time.perf_counter() - t_all
    stats: dict[str, Any] = {
        **solver_stats,
        "pass_c_version": PASS_C_VERSION,
        "model_used": model_used,
        "roster_prior_mode": roster_prior_mode,
        "cached_features": loaded_cache,
        "n_tracks": len(all_track_meta),
        "weighted_jersey_cov": float(lab_w) / max(1, tot_w),
        "on_court_jersey_cov": on_cov,
        "on_court_labeled_frames": on_lab,
        "on_court_total_frames": on_tot,
        "rosters": {
            team_a_code: sorted(unique_jerseys[1], key=lambda x: int(x) if x != "00" else 100),
            team_b_code: sorted(unique_jerseys[2], key=lambda x: int(x) if x != "00" else 100),
        },
        "specialist": spec_summaries,
        "elapsed_s": elapsed_s,
    }
    print(
        f"[Pass C v4 DONE] intervals={len(intervals)} (from {len(segments)} segs / {len(all_track_meta)} tracks) | "
        f"on_court_cov={100.0 * on_cov:.1f}% ({on_lab}/{on_tot}), weighted_cov={100.0 * stats['weighted_jersey_cov']:.1f}% | "
        f"reid={solver_stats['reid_added']}, closure={solver_stats['closure_added']}, "
        f"trimmed={solver_stats['trimmed_events']}, dups={solver_stats['same_frame_duplicates']} | "
        f"{team_a_code}={len(unique_jerseys[1])} {team_b_code}={len(unique_jerseys[2])} ({elapsed_s:.1f}s)",
        flush=True,
    )
    return intervals, stats
