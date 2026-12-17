"""Stage 1: Sub-tracklet pure splitting into non-overlapping single-player Segments."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import pickle
from typing import Any, Sequence

from .types import Segment, box_iou


def _resolve_crop_ref_frames_from_pass_a(work_dir: Path | None) -> dict[tuple[int, int], int]:
    """Build (sh_id, idx_in) -> frame_idx map from pass_a_ckpt.pkl when 3-tuple crop_refs lack fi."""
    if work_dir is None:
        return {}
    p = Path(work_dir) / "pass_a_ckpt.pkl"
    if not p.is_file():
        return {}
    try:
        with open(p, "rb") as f:
            ck = pickle.load(f)
        if not isinstance(ck, dict):
            raise ValueError(f"Expected dict checkpoint, got {type(ck).__name__}")
        dets = ck.get("det_by_frame", {})
    except Exception as exc:
        print(f"[Pass C v4 WARN] Failed reading {p.name} ({exc}); skipping crop_ref frame map.", flush=True)
        return {}
    out: dict[tuple[int, int], int] = {}
    for fi, plist in dets.items():
        fi_i = int(fi)
        for rec in plist:
            if len(rec) >= 9 and rec[8] is not None:
                cr = rec[8]
                out[(int(cr[0]), int(cr[1]))] = fi_i
    return out


def _normalize_frame_obs(
    rec: Sequence[Any],
) -> tuple[int, float, float, float, float, float, float, float, float, float, int, int]:
    """Normalize a frame_tracks tuple to (tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, est_fl)."""
    tid = int(rec[0])
    bx, by, bw, bh = float(rec[1]), float(rec[2]), float(rec[3]), float(rec[4])
    fx, fy = float(rec[5]), float(rec[6])
    cx, cy = float(rec[7]), float(rec[8])
    cf = float(rec[9]) if len(rec) > 9 else 1.0
    team = int(rec[10]) if len(rec) > 10 else 1
    est_fl = int(rec[12]) if len(rec) > 12 else (int(rec[11]) if len(rec) == 12 else 0)
    return tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, est_fl


def split_tracks_into_segments(
    all_track_meta: dict[Any, Any],
    frame_tracks: dict[Any, Any],
    shots: list[Any],
    fps: float,
    crop_ref_frames: dict[Any, Any] | None = None,
    crossing_iou_thr: float = 0.22,
    crossing_dist_m: float = 0.75,
    min_crossing_samples: int = 2,
    max_chunk_s: float = 12.0,
    appearance_breaks_by_tid: dict[Any, Any] | None = None,
) -> list[Segment]:
    """Split ByteTrack tracks into clean non-overlapping single-player Segments.

    Splits each track at:
      1. Same-team crossings where box_iou >= crossing_iou_thr (0.22) OR court distance
         < crossing_dist_m (0.75 m) lasting >= min_crossing_samples (2) sampled frames.
      2. Long-track (> max_chunk_s = 12 s) internal occlusion bridges (est_fl == 1),
         explicit appearance/number breakpoints, high-overlap points, or bounded <= 12 s
         sub-chunks so ID switches inside 30-60 s tracks never contaminate whole tracks.

    Inputs:
      all_track_meta: {tid: {"id", "team", "first", "last", "obs_first", "obs_last", "crop_refs", "n_obs"}}
      frame_tracks: {fi: [(tid, bx, by, bw, bh, fx, fy, cx, cy, cf, team, ...), ...]}
      shots: list of [start_frame, end_frame] pairs
      fps: video frame rate (Hz)
      crop_ref_frames: optional {(sh_id, idx_in): fi} map for 3-tuple crop_refs
      appearance_breaks_by_tid: optional {tid: [frame_idx, ...]} external breakpoints
    Returns:
      List of non-overlapping Segment instances sorted by (shot_idx, first, tid, seg_id).
    """
    fps_eff = max(float(fps), 1.0)
    obs_by_tid: dict[int, list[Any]] = defaultdict(list)
    any_overlap_by_tid_frame: dict[int, dict[int, float]] = defaultdict(dict)

    # Index per-track observations from frame_tracks
    sorted_frames = sorted(int(fi) for fi in frame_tracks.keys())
    sample_step = max(1, int(round(fps_eff / 15.0)))
    crossing_hits: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)

    last_sampled_fi = -10**9
    for fi in sorted_frames:
        raw_list = frame_tracks.get(fi) or frame_tracks.get(str(fi)) or []
        if not raw_list:
            continue
        normed = [_normalize_frame_obs(r) for r in raw_list]
        for rec in normed:
            tid, bx, by, bw, bh, fx, fy, cx, cy, cf, _, est_fl = rec
            if tid in all_track_meta:
                obs_by_tid[tid].append((fi, bx, by, bw, bh, fx, fy, cx, cy, cf, est_fl))

        # Sample at ~15 Hz (or every frame on sparse tracks) for crossing & overlap checks
        do_sample = (fi - last_sampled_fi >= sample_step) or (len(sorted_frames) <= 2500)
        if not do_sample:
            continue
        last_sampled_fi = fi

        n_p = len(normed)
        for i in range(n_p):
            ti, bxi, byi, bwi, bhi, _, _, cxi, cyi, _, tmi, _ = normed[i]
            if ti not in all_track_meta:
                continue
            max_any = 0.0
            for j in range(n_p):
                if i == j:
                    continue
                tj, bxj, byj, bwj, bhj, _, _, cxj, cyj, _, tmj, _ = normed[j]
                iou = box_iou((bxi, byi, bwi, bhi), (bxj, byj, bwj, bhj))
                if iou > max_any:
                    max_any = iou
                if j > i and tj in all_track_meta and tmi == tmj:
                    dist = math.hypot(cxi - cxj, cyi - cyj)
                    if iou >= crossing_iou_thr or dist < crossing_dist_m:
                        sev = max(iou, 1.0 - dist / max(crossing_dist_m, 1e-3))
                        pair_key = (ti, tj) if ti < tj else (tj, ti)
                        crossing_hits[pair_key].append((fi, sev))
            if max_any > 0.0:
                any_overlap_by_tid_frame[ti][fi] = max_any

    # Extract per-tid crossing split points from episodes lasting >= min_crossing_samples
    episode_gap_f = max(4, int(round(0.35 * fps_eff)))
    crossing_splits_by_tid: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (ta, tb), hits in crossing_hits.items():
        hits.sort(key=lambda x: x[0])
        ep: list[tuple[int, float]] = [hits[0]]
        episodes: list[list[tuple[int, float]]] = []
        for h in hits[1:]:
            if h[0] - ep[-1][0] <= episode_gap_f:
                ep.append(h)
            else:
                episodes.append(ep)
                ep = [h]
        episodes.append(ep)
        for grp in episodes:
            if len(grp) >= min_crossing_samples:
                peak_fi, peak_sev = max(grp, key=lambda x: x[1])
                crossing_splits_by_tid[ta].append((peak_fi, peak_sev))
                crossing_splits_by_tid[tb].append((peak_fi, peak_sev))

    def _find_shot_idx(first_f: int, last_f: int) -> int:
        if not shots:
            return 0
        mid = (first_f + last_f) // 2
        for si, (s0, e0) in enumerate(shots):
            if int(s0) <= mid <= int(e0):
                return si
        best_si, best_d = 0, 10**12
        for si, (s0, e0) in enumerate(shots):
            d = 0 if int(s0) <= mid <= int(e0) else min(abs(mid - int(s0)), abs(mid - int(e0)))
            if d < best_d:
                best_d, best_si = d, si
        return best_si

    min_seg_f = max(8, int(round(0.85 * fps_eff)))
    min_cross_sep_f = max(12, int(round(2.2 * fps_eff)))
    max_chunk_f = max(24, int(round(max_chunk_s * fps_eff)))
    min_long_half_f = max(12, int(round(min(3.0, max_chunk_s * 0.30) * fps_eff)))

    segments: list[Segment] = []
    next_seg_id = 0

    for tid in sorted(all_track_meta.keys()):
        tm = all_track_meta[tid]
        team = int(tm["team"])
        first_f = int(tm["first"])
        last_f = int(tm["last"])
        if last_f < first_f:
            continue
        shot_idx = _find_shot_idx(first_f, last_f)

        obs = sorted(obs_by_tid.get(tid, []), key=lambda o: o[0])
        if not obs:
            # Fallback to obs_first / obs_last if frame_tracks omitted this track
            for key in ("obs_first", "obs_last"):
                ro = tm.get(key)
                if ro is not None and len(ro) >= 10:
                    obs.append((
                        int(ro[0]), float(ro[1]), float(ro[2]), float(ro[3]), float(ro[4]),
                        float(ro[5]), float(ro[6]), float(ro[7]), float(ro[8]), float(ro[9]),
                        int(ro[10]) if len(ro) > 10 else 0,
                    ))
            obs.sort(key=lambda o: o[0])

        # Resolve (sh_id, idx_in, is_pose, fi) for every crop_ref
        raw_refs = tm.get("crop_refs") or []
        resolved_refs: list[tuple[int, int, int, int]] = []
        n_refs = len(raw_refs)
        for r_idx, cr in enumerate(raw_refs):
            sh_id, idx_in, is_pose = int(cr[0]), int(cr[1]), int(cr[2])
            if len(cr) >= 4 and cr[3] is not None:
                fi_r = int(cr[3])
            elif crop_ref_frames and (sh_id, idx_in) in crop_ref_frames:
                val = crop_ref_frames[(sh_id, idx_in)]
                fi_r = int(val[0]) if isinstance(val, (tuple, list)) else int(val)
            else:
                if n_refs <= 1:
                    fi_r = (first_f + last_f) // 2
                else:
                    fi_r = int(round(first_f + (last_f - first_f) * (r_idx / float(n_refs - 1))))
            fi_r = max(first_f, min(last_f, fi_r))
            resolved_refs.append((sh_id, idx_in, is_pose, fi_r))
        resolved_refs.sort(key=lambda r: r[3])

        # 1. Deduplicate & validate same-team crossing split points
        raw_cross = sorted(crossing_splits_by_tid.get(tid, []), key=lambda x: x[0])
        chosen_splits: list[tuple[int, str]] = []
        if raw_cross:
            # Cluster close crossing peaks and keep highest-severity peak per cluster
            cluster = [raw_cross[0]]
            merged_peaks: list[tuple[int, float]] = []
            for item in raw_cross[1:]:
                if item[0] - cluster[-1][0] < min_cross_sep_f:
                    cluster.append(item)
                else:
                    merged_peaks.append(max(cluster, key=lambda x: x[1]))
                    cluster = [item]
            merged_peaks.append(max(cluster, key=lambda x: x[1]))
            for pf, _ in merged_peaks:
                if pf - first_f >= min_seg_f and last_f - pf >= min_seg_f:
                    chosen_splits.append((int(pf), "crossing"))

        # Add optional external appearance/number breakpoints
        if appearance_breaks_by_tid and tid in appearance_breaks_by_tid:
            for bf in sorted(int(x) for x in appearance_breaks_by_tid[tid]):
                if bf - first_f >= min_seg_f and last_f - bf >= min_seg_f:
                    if all(abs(bf - sf) >= min_cross_sep_f for sf, _ in chosen_splits):
                        chosen_splits.append((bf, "appearance"))

        chosen_splits.sort(key=lambda x: x[0])

        # Build initial intervals from crossing + appearance splits
        init_bounds: list[tuple[int, int, str]] = []
        cur_s = first_f
        prev_reason = ""
        for sf, reason in chosen_splits:
            if sf >= cur_s + min_seg_f and last_f - sf >= min_seg_f:
                init_bounds.append((cur_s, sf, prev_reason))
                cur_s = sf + 1
                prev_reason = reason
        init_bounds.append((cur_s, last_f, prev_reason))

        # 2. Subdivide long (> max_chunk_s) intervals at occlusion bridges, overlaps, or clean chunks
        ov_map = any_overlap_by_tid_frame.get(tid, {})
        est_runs_all = [o[0] for o in obs if o[10] == 1]

        final_bounds: list[tuple[int, int, str]] = []
        queue = list(init_bounds)
        while queue:
            s0, s1, reason_s = queue.pop(0)
            span = s1 - s0 + 1
            if span <= max_chunk_f or span < 2 * min_long_half_f:
                final_bounds.append((s0, s1, reason_s))
                continue

            lo_bp = s0 + min_long_half_f
            hi_bp = s1 - min_long_half_f
            if hi_bp <= lo_bp:
                final_bounds.append((s0, s1, reason_s))
                continue

            # Candidate A: midpoint of longest internal est_fl == 1 occlusion bridge
            est_in = [f for f in est_runs_all if lo_bp <= f <= hi_bp]
            best_bp: int | None = None
            bp_reason = "long_track"
            if len(est_in) >= 3:
                best_run: list[int] = []
                cur_run: list[int] = [est_in[0]]
                for f in est_in[1:]:
                    if f - cur_run[-1] <= 2:
                        cur_run.append(f)
                    else:
                        if len(cur_run) > len(best_run):
                            best_run = cur_run
                        cur_run = [f]
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                if len(best_run) >= 3:
                    best_bp = best_run[len(best_run) // 2]
                    bp_reason = "occlusion"

            # Candidate B: highest any-team box overlap inside [lo_bp, hi_bp]
            if best_bp is None and ov_map:
                ov_cands = [(f, iou) for f, iou in ov_map.items() if lo_bp <= f <= hi_bp and iou >= 0.25]
                if ov_cands:
                    best_bp = max(ov_cands, key=lambda x: x[1])[0]
                    bp_reason = "occlusion"

            # Candidate C: balanced chunk boundary (keeps chunks <= max_chunk_s)
            if best_bp is None:
                n_chunks = max(2, int(math.ceil(span / float(max_chunk_f))))
                best_bp = s0 + int(round(span / float(n_chunks)))
                best_bp = max(lo_bp, min(hi_bp, best_bp))
                bp_reason = "long_track"

            # Avoid creating a 0-crop chunk if parent has crops
            sub_refs = [r for r in resolved_refs if s0 <= r[3] <= s1]
            if len(sub_refs) >= 4:
                left_n = sum(1 for r in sub_refs if r[3] <= best_bp)
                right_n = len(sub_refs) - left_n
                if left_n < 1 or right_n < 1:
                    mid_ref_f = sub_refs[len(sub_refs) // 2][3]
                    if lo_bp <= mid_ref_f <= hi_bp:
                        best_bp = mid_ref_f
                    else:
                        final_bounds.append((s0, s1, reason_s))
                        continue

            queue.insert(0, (best_bp + 1, s1, bp_reason))
            queue.insert(0, (s0, best_bp, reason_s))

        # Materialize Segment objects with exact sliced obs_list and crop_refs
        for s0, s1, s_reason in final_bounds:
            seg_obs = [o for o in obs if s0 <= o[0] <= s1]
            seg_refs = [r for r in resolved_refs if s0 <= r[3] <= s1]
            segments.append(
                Segment(
                    seg_id=next_seg_id,
                    tid=int(tid),
                    shot_idx=int(shot_idx),
                    team=team,
                    first=int(s0),
                    last=int(s1),
                    obs_list=seg_obs,
                    crop_refs=seg_refs,
                    split_reason=s_reason,
                )
            )
            next_seg_id += 1

    segments.sort(key=lambda s: (s.shot_idx, s.first, s.tid, s.seg_id))
    for new_id, seg in enumerate(segments):
        seg.seg_id = new_id
    return segments
