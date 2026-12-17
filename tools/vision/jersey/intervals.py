"""Interval arithmetic, zero-duplicate verification, and conflict-aware shot assignment."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import Segment


def subtract_intervals(
    base: tuple[int, int],
    cut: tuple[int, int],
) -> list[tuple[int, int]]:
    """Subtract inclusive integer interval `cut = (b0, b1)` from `base = (a0, a1)`.

    Inputs:
      base: (a0, a1) inclusive frame interval with a0 <= a1
      cut: (b0, b1) inclusive frame interval to remove
    Returns:
      List of 0, 1, or 2 remaining non-overlapping inclusive intervals strictly disjoint from `cut`.
    """
    a0, a1 = int(base[0]), int(base[1])
    b0, b1 = int(cut[0]), int(cut[1])
    if a1 < a0:
        return []
    if b1 < a0 or b0 > a1:
        return [(a0, a1)]
    out: list[tuple[int, int]] = []
    if a0 < b0:
        out.append((a0, b0 - 1))
    if b1 < a1:
        out.append((b1 + 1, a1))
    return out


def verify_zero_same_frame_duplicates(intervals: list[tuple[int, int, int, int, str]]) -> int:
    """Count any same-frame duplicate (team_id, jersey) pairs across all intervals (must be 0)."""
    by_tj: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)
    for _, f0, f1, tm, jersey in intervals:
        by_tj[(int(tm), str(jersey))].append((int(f0), int(f1)))
    dups = 0
    for spans in by_tj.values():
        spans.sort()
        last_e = -10**12
        for f0, f1 in spans:
            if f0 <= last_e:
                dups += min(f1, last_e) - f0 + 1
            if f1 > last_e:
                last_e = f1
    return dups


def trim_and_merge_intervals(
    raw_assignments: list[tuple[int, int, int, int, str, float]],
    fps: float,
    min_piece_frames: int = 8,
) -> tuple[list[tuple[int, int, int, int, str]], dict[str, Any]]:
    """Trim overlapping (team, jersey) intervals instead of deleting whole tracks, then merge.

    When two segments claiming the same (team_id, jersey) overlap on a short boundary
    (e.g. 1.5 s), keeps the higher-priority (confidence * sqrt(duration)) interval intact
    and subtracts ONLY the overlapping frames from the lower-priority interval, dropping
    a trimmed piece only if its remaining length is < `min_piece_frames` (default 8).
    Merges adjacent same-(tid, team_id, jersey) intervals across tiny gaps when conflict-free.

    Inputs:
      raw_assignments: list of (tid, first_frame, last_frame, team_id, jersey_str, conf)
      fps: video frame rate (Hz)
      min_piece_frames: minimum frame count to keep a trimmed interval remainder (default 8)
    Returns:
      (sorted list of (tid, first, last, team_id, jersey_str), trim_stats dict).
    """
    by_tj: dict[tuple[int, str], list[tuple[int, int, int, float]]] = defaultdict(list)
    for tid, f0, f1, tm, jersey, cf in raw_assignments:
        if f1 < f0 or not jersey:
            continue
        by_tj[(int(tm), str(jersey))].append((int(tid), int(f0), int(f1), float(cf)))

    kept_by_tid: dict[int, list[tuple[int, int, int, str, float]]] = defaultdict(list)
    trimmed_events = 0
    dropped_short = 0

    for (tm, jersey), items in by_tj.items():
        # Prioritize longer & higher-confidence assignments so short overlaps never kill 30 s tracks
        items.sort(
            key=lambda x: (x[3] * math.sqrt(max(1, x[2] - x[1] + 1)), x[3], x[2] - x[1] + 1),
            reverse=True,
        )
        occ_starts: list[int] = []
        occ_ends: list[int] = []
        for tid, f0, f1, cf in items:
            idx_o = bisect_left(occ_ends, f0)
            cur_s = f0
            pieces: list[tuple[int, int]] = []
            n_o = len(occ_starts)
            while idx_o < n_o and occ_starts[idx_o] <= f1:
                o0 = occ_starts[idx_o]
                o1 = occ_ends[idx_o]
                trimmed_events += 1
                if cur_s < o0:
                    pieces.append((cur_s, o0 - 1))
                if o1 + 1 > cur_s:
                    cur_s = o1 + 1
                if cur_s > f1:
                    break
                idx_o += 1
            if cur_s <= f1:
                pieces.append((cur_s, f1))

            for p0, p1 in pieces:
                if (p1 - p0 + 1) >= min_piece_frames:
                    ins_i = bisect_left(occ_starts, p0)
                    occ_starts.insert(ins_i, p0)
                    occ_ends.insert(ins_i, p1)
                    kept_by_tid[tid].append((p0, p1, tm, jersey, cf))
                else:
                    dropped_short += 1

    # Enforce strict per-tid non-overlap (safety guard)
    clean_intervals: list[tuple[int, int, int, int, str]] = []
    for tid, items in kept_by_tid.items():
        items.sort(key=lambda x: (x[4] * math.sqrt(max(1, x[1] - x[0] + 1)), x[1] - x[0] + 1), reverse=True)
        tid_s: list[int] = []
        tid_e: list[int] = []
        tid_kept: list[tuple[int, int, int, str]] = []
        for f0, f1, tm, jersey, _ in items:
            idx_o = bisect_left(tid_e, f0)
            cur_s = f0
            pieces = []
            n_o = len(tid_s)
            while idx_o < n_o and tid_s[idx_o] <= f1:
                o0 = tid_s[idx_o]
                o1 = tid_e[idx_o]
                if cur_s < o0:
                    pieces.append((cur_s, o0 - 1))
                if o1 + 1 > cur_s:
                    cur_s = o1 + 1
                if cur_s > f1:
                    break
                idx_o += 1
            if cur_s <= f1:
                pieces.append((cur_s, f1))
            for p0, p1 in pieces:
                if (p1 - p0 + 1) >= min_piece_frames:
                    ins_i = bisect_left(tid_s, p0)
                    tid_s.insert(ins_i, p0)
                    tid_e.insert(ins_i, p1)
                    tid_kept.append((p0, p1, tm, jersey))
        for f0, f1, tm, jersey in tid_kept:
            clean_intervals.append((int(tid), int(f0), int(f1), int(tm), str(jersey)))

    # Merge adjacent same-(tid, team, jersey) intervals across tiny gaps if bridging causes 0 conflicts
    max_gap_f = max(6, int(round(0.25 * max(fps, 1.0))))
    by_tj_other: dict[tuple[int, str], list[tuple[int, int, int]]] = defaultdict(list)
    for tid, f0, f1, tm, j in clean_intervals:
        by_tj_other[(tm, j)].append((f0, f1, tid))
    by_tj_ends: dict[tuple[int, str], list[int]] = {}
    for k_tj, spans in by_tj_other.items():
        spans.sort(key=lambda x: x[0])
        by_tj_ends[k_tj] = [x[1] for x in spans]

    by_tid_sorted: dict[int, list[tuple[int, int, int, str]]] = defaultdict(list)
    for tid, f0, f1, tm, j in clean_intervals:
        by_tid_sorted[tid].append((f0, f1, tm, j))

    merged_out: list[tuple[int, int, int, int, str]] = []
    merged_count = 0
    for tid, items in sorted(by_tid_sorted.items()):
        items.sort(key=lambda x: x[0])
        cur = [items[0]]
        for f0, f1, tm, j in items[1:]:
            pf0, pf1, ptm, pj = cur[-1]
            if ptm == tm and pj == j and (f0 - pf1 - 1) <= max_gap_f:
                gap_lo, gap_hi = pf1 + 1, f0 - 1
                conflict = False
                if gap_lo <= gap_hi:
                    spans = by_tj_other[(tm, j)]
                    ends_s = by_tj_ends[(tm, j)]
                    idx_c = bisect_left(ends_s, gap_lo)
                    n_s = len(spans)
                    while idx_c < n_s and spans[idx_c][0] <= gap_hi:
                        if spans[idx_c][2] != tid:
                            conflict = True
                            break
                        idx_c += 1
                if not conflict:
                    cur[-1] = (pf0, max(pf1, f1), tm, j)
                    merged_count += 1
                    continue
            cur.append((f0, f1, tm, j))
        for f0, f1, tm, j in cur:
            merged_out.append((tid, f0, f1, tm, j))

    merged_out.sort(key=lambda x: (x[0], x[1], x[2]))
    dups = verify_zero_same_frame_duplicates(merged_out)
    assert dups == 0, f"Invariant violated: {dups} same-frame duplicate (team, jersey) frames!"
    return merged_out, {
        "trimmed_events": trimmed_events,
        "dropped_short": dropped_short,
        "merged_intervals": merged_count,
        "same_frame_duplicates": dups,
    }


def _strongly_overlaps(sa: Segment, sb: Segment, fps: float) -> bool:
    """True when two segments overlap substantially enough to represent distinct players."""
    ov = min(sa.last, sb.last) - max(sa.first, sb.first) + 1
    if ov <= 0:
        return False
    min_dur = min(sa.duration_frames, sb.duration_frames)
    tol = min(int(round(2.0 * max(fps, 1.0))), max(6, int(round(0.35 * min_dur))))
    return ov >= tol


def _solve_shot_team_conflict_aware(
    segs: list[Segment],
    cand_nums: list[str],
    score_mat: np.ndarray,
    accept_mat: np.ndarray,
    fps: float,
) -> dict[int, tuple[str, float]]:
    """Conflict-aware multi-window Hungarian + 1-opt/2-opt assignment inside a single (shot, team).

    Crucially allows non-overlapping sequential segments of the SAME player inside a long
    shot to BOTH receive that player's jersey number, while enforcing distinct labels on
    all strongly-overlapping simultaneous segments.
    """
    m = len(segs)
    c = len(cand_nums)
    if m == 0 or c == 0:
        return {}

    # Precompute strong overlap adjacency list
    conflicts: list[list[int]] = [[] for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            if _strongly_overlaps(segs[i], segs[j], fps):
                conflicts[i].append(j)
                conflicts[j].append(i)

    # Duration- and on-court-weighted reward matrix so long active on-court tracks always outrank
    # short fragments or off-court/sideline 6th-man duplicate tracks
    eff_fps = max(float(fps), 1.0)
    dur_w = np.array(
        [
            float(np.clip(math.sqrt(max(0.5, s.duration_frames / eff_fps)), 0.70, 4.50))
            * (0.20 + 0.80 * float(np.clip(getattr(s, "on_court_frac", 1.0), 0.0, 1.0)))
            for s in segs
        ],
        dtype=np.float64,
    )
    w_score = score_mat * dur_w[:, None]

    assign = [-1] * m  # index into cand_nums, or -1 (unassigned)

    # 1. Priority-ordered simultaneous Hungarian waves (anchors/longest high-conf segments go FIRST
    #    so short noisy fragments starting 20 frames earlier can never block a 10 s p=0.97 segment!)
    seg_best = np.array(
        [float(np.max(w_score[i, accept_mat[i]])) if np.any(accept_mat[i]) else -1.0 for i in range(m)],
        dtype=np.float64,
    )
    priority_order = np.argsort(-seg_best).tolist()
    for seed_i in priority_order:
        if assign[seed_i] != -1 or seg_best[seed_i] <= 0.0:
            continue
        t_mid = (segs[seed_i].first + segs[seed_i].last) // 2
        active_un = [i for i, s in enumerate(segs) if assign[i] == -1 and s.first <= t_mid <= s.last]
        if seed_i not in active_un:
            active_un.append(seed_i)
        nu = len(active_un)
        cost = np.full((nu, c + nu), 0.0, dtype=np.float64)
        for ri, i in enumerate(active_un):
            blocked = {assign[nb] for nb in conflicts[i] if assign[nb] != -1}
            for cj in range(c):
                if cj in blocked or not accept_mat[i, cj]:
                    cost[ri, cj] = 1e4
                else:
                    cost[ri, cj] = -float(w_score[i, cj])
        rows, cols = linear_sum_assignment(cost)
        for r_i, c_i in zip(rows, cols):
            if c_i < c and cost[r_i, c_i] < 0.0:
                seg_i = active_un[r_i]
                if all(assign[nb] != c_i for nb in conflicts[seg_i]):
                    assign[seg_i] = int(c_i)

    # 2. Exact eviction-aware 1-opt & 2-opt local search maximizing duration-weighted shot reward
    for _ in range(4):
        improved = False
        # Eviction-aware 1-opt: allow a strong segment to take class cj even if weaker overlapping
        # fragment(s) currently hold cj, re-homing evicted fragments when possible
        for i in priority_order:
            if not np.any(accept_mat[i]):
                continue
            cur_c = assign[i]
            cur_sc = float(w_score[i, cur_c]) if cur_c != -1 else 0.0
            best_move: tuple[int, list[tuple[int, int]]] | None = None
            best_delta = 1e-6

            for cj in range(c):
                if cj == cur_c or not accept_mat[i, cj]:
                    continue
                blockers = [nb for nb in conflicts[i] if assign[nb] == cj]
                loss = sum(float(w_score[nb, cj]) for nb in blockers)
                rehome: list[tuple[int, int]] = []
                rehome_gain = 0.0
                if blockers:
                    # Check whether evicted blockers can smoothly move to a conflict-free alternate class
                    temp_used: dict[int, int] = {i: cj}
                    for nb in blockers:
                        nb_blocked = {
                            (temp_used[k] if k in temp_used else assign[k])
                            for k in conflicts[nb]
                            if (k in temp_used or assign[k] != -1)
                        }
                        alt_c, alt_sc = -1, 0.0
                        for ca in range(c):
                            if ca != cj and ca not in nb_blocked and accept_mat[nb, ca]:
                                sc_a = float(w_score[nb, ca])
                                if sc_a > alt_sc:
                                    alt_sc, alt_c = sc_a, ca
                        temp_used[nb] = alt_c
                        rehome.append((nb, alt_c))
                        rehome_gain += alt_sc

                delta = (float(w_score[i, cj]) - cur_sc) - loss + rehome_gain
                if delta > best_delta:
                    best_delta = delta
                    best_move = (cj, rehome)

            if best_move is not None:
                new_c, rehome = best_move
                assign[i] = new_c
                for nb, alt_c in rehome:
                    assign[nb] = alt_c
                improved = True

        # 2-opt: swap classes between two strongly-overlapping segments
        for i in range(m):
            ci = assign[i]
            if ci == -1:
                continue
            for j in conflicts[i]:
                if j <= i:
                    continue
                cj = assign[j]
                if cj == -1 or cj == ci:
                    continue
                if not (accept_mat[i, cj] and accept_mat[j, ci]):
                    continue
                if any(assign[nb] == cj for nb in conflicts[i] if nb != j):
                    continue
                if any(assign[nb] == ci for nb in conflicts[j] if nb != i):
                    continue
                old_sc = float(w_score[i, ci] + w_score[j, cj])
                new_sc = float(w_score[i, cj] + w_score[j, ci])
                if new_sc > old_sc + 1e-6:
                    assign[i], assign[j] = cj, ci
                    improved = True
        if not improved:
            break

    out: dict[int, tuple[str, float]] = {}
    for i, ci in enumerate(assign):
        if ci != -1:
            out[segs[i].seg_id] = (cand_nums[ci], float(score_mat[i, ci]))
    return out
