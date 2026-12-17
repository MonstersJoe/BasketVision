"""Stage 6: Lineup-continuity shot solver, lineup closure, and interval trimming."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
import math
from typing import Any

import numpy as np

from .intervals import (
    _solve_shot_team_conflict_aware,
    _strongly_overlaps,
    subtract_intervals,
    trim_and_merge_intervals,
)
from .ocr_scoring import LABELS, LABEL_TO_IDX, _strong_raw_2d_ocr
from .specialist import PerGamePlayerSpecialist
from .types import Segment


def solve_game_identities_and_trim(
    segments: list[Segment],
    probs_by_seg: dict[int, np.ndarray],
    ocr_by_seg: dict[int, dict[str, Any]],
    specialists: dict[int, PerGamePlayerSpecialist],
    feat_bundle: dict[str, Any],
    shots: list[Any],
    fps: float,
    soft_priors: dict[int, set[str] | None] | None = None,
    opp_priors: dict[int, set[str] | None] | None = None,
) -> tuple[list[tuple[int, int, int, int, str]], dict[str, Any]]:
    """Solve joint shot-level player identities with lineup continuity + closure + trimming.

    Stages:
      1. Joint score = calibrated OCR/CNN log-prob + Per-Game Specialist log-prob +
         adjacent-shot 5-man lineup continuity prior (<= 15 s gap, 2 iterative passes).
      2. Conflict-aware multi-window Hungarian + 1-opt/2-opt allowing non-overlapping
         sequential fragments of the same player inside a long shot.
      3. Specialist-verified 4-to-5 and 3-to-5 lineup closure (2 sweeps).
      4. Safe intra-track continuity fill across non-crossing long-track splits.
      5. Interval trimming (`subtract_intervals`) & merging -> strictly 0 duplicates.

    Returns:
      (sorted list of (tid, first_frame, last_frame, team_id, jersey_str), solver_stats dict).
    """
    seg_by_id = {s.seg_id: s for s in segments}
    shot_team_segs: dict[tuple[int, int], list[Segment]] = defaultdict(list)
    for seg in segments:
        shot_team_segs[(seg.shot_idx, seg.team)].append(seg)

    # Precompute specialist predictions for every segment
    spec_probs_by_seg: dict[int, dict[str, float]] = {}
    spec_raw_by_seg: dict[int, dict[str, float]] = {}
    for seg in segments:
        sp = specialists.get(seg.team)
        if sp is not None:
            pr, rw = sp.predict_probs(seg.seg_id, feat_bundle)
            if pr:
                spec_probs_by_seg[seg.seg_id] = pr
                spec_raw_by_seg[seg.seg_id] = rw

    # Precompute shot time bounds for <= 15 s adjacent-shot lineup continuity
    shot_bounds: dict[int, tuple[int, int]] = {}
    for si, (s0, e0) in enumerate(shots):
        shot_bounds[si] = (int(s0), int(e0))
    for seg in segments:
        if seg.shot_idx not in shot_bounds:
            shot_bounds[seg.shot_idx] = (seg.first, seg.last)

    def _shot_gap_s(si: int, sj: int) -> float:
        a0, a1 = shot_bounds.get(si, (0, 0))
        b0, b1 = shot_bounds.get(sj, (0, 0))
        if a1 < b0:
            return (b0 - a1) / max(fps, 1.0)
        if b1 < a0:
            return (a0 - b1) / max(fps, 1.0)
        return 0.0

    # Precompute strong raw 2-digit PP-OCRv3 reads (>=2 hits, max >=0.90) across all segments
    # so Stage 6 never blindly force-maps crisp contradicting 2-digit OCR onto a wrong roster jersey.
    raw_2d_by_seg: dict[int, tuple[str, int, int, float]] = {}
    raw_2d_segs_by_team: dict[tuple[int, str], int] = defaultdict(int)
    raw_2d_shots_by_team: dict[tuple[int, str], set[int]] = defaultdict(set)
    for seg in segments:
        r2d = _strong_raw_2d_ocr(ocr_by_seg.get(seg.seg_id))
        if r2d is not None:
            raw_2d_by_seg[seg.seg_id] = r2d
            raw_2d_segs_by_team[(seg.team, r2d[0])] += 1
            raw_2d_shots_by_team[(seg.team, r2d[0])].add(seg.shot_idx)

    def _raw_2d_canonical(sid_x: int, amap_x: dict[str, str]) -> tuple[str, int, int, float] | None:
        r2d = raw_2d_by_seg.get(sid_x)
        if r2d is None:
            return None
        r_num, r_nh, r_nc, r_mc = r2d
        return amap_x.get(r_num, r_num), r_nh, r_nc, r_mc

    def _build_shot_matrices(
        si: int,
        tm: int,
        segs: list[Segment],
        lineup_bonus: dict[str, float],
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        sp = specialists.get(tm)
        roster = set(sp.active_roster) if sp is not None else set()
        alias_map = getattr(sp, "alias_map", {}) if sp is not None else {}
        sp_prior = (soft_priors or {}).get(tm)
        if sp_prior is None and sp is not None:
            sp_prior = getattr(sp, "soft_prior", None)
        opp_prior = (opp_priors or {}).get(tm)
        if opp_prior is None and sp is not None:
            opp_prior = getattr(sp, "opp_prior", None)
        if opp_prior is None and soft_priors is not None:
            other_tm = 2 if tm == 1 else (1 if tm == 2 else -1)
            opp_prior = soft_priors.get(other_tm)

        def _is_opp_only(num_x: str) -> bool:
            return (
                opp_prior is not None
                and sp_prior is not None
                and (num_x in opp_prior)
                and (num_x not in sp_prior)
            )

        cand_set = set(roster)
        # Allow one-off non-active-roster CNN candidates on short (< 4 shot) clips or empty rosters;
        # in multi-shot games (>= 4 shots), dynamically admit non-active-roster numbers ONLY when
        # backed by crisp multi-hit 2-digit PP-OCRv3 (never a pruned phantom alias or opponent-exclusive
        # jersey) so unlisted late signings / bench players are recovered without admitting opponent leaks.
        if len(shots) < 4 or not cand_set:
            for seg in segs:
                p = probs_by_seg.get(seg.seg_id)
                if p is not None and float(p[0]) <= 0.35:
                    bi = 1 + int(np.argmax(p[1:]))
                    num_b = LABELS[bi]
                    if _is_opp_only(num_b):
                        continue
                    thr_add = 0.72 if (sp_prior is None or num_b in sp_prior) else 0.84
                    if float(p[bi]) >= thr_add:
                        cand_set.add(num_b)
        for seg in segs:
            r2d_raw = raw_2d_by_seg.get(seg.seg_id)
            if r2d_raw is None:
                continue
            r_num, r_nh, r_nc, r_mc = r2d_raw
            if r_num in cand_set or r_num in alias_map or _is_opp_only(r_num):
                continue
            n_tm_shots = len(raw_2d_shots_by_team.get((tm, r_num), ()))
            # On multi-shot games, require crisp raw 2-digit OCR across >= 2 distinct shots before
            # dynamically adding a non-active-roster jersey (preventing 1-shot opponent leaks from
            # entering cand_set, while the raw 2-digit veto below still blocks wrong teammate mapping).
            if n_tm_shots >= 2 or len(shots) < 4 or not roster:
                cand_set.add(r_num)

        cand_nums = sorted(cand_set, key=lambda x: int(x) if x != "00" else 100)
        m, c = len(segs), len(cand_nums)
        score_mat = np.full((m, c), -1e3, dtype=np.float64)
        accept_mat = np.zeros((m, c), dtype=bool)
        if m == 0 or c == 0:
            return cand_nums, score_mat, accept_mat

        eps = 0.015
        unif_c = 1.0 / max(5.0, float(c))
        for i, seg in enumerate(segs):
            sid = seg.seg_id
            p_ocr = probs_by_seg.get(sid)
            p_sp = spec_probs_by_seg.get(sid, {})
            r_sp = spec_raw_by_seg.get(sid, {})
            r2d_c = _raw_2d_canonical(sid, alias_map)
            has_raw_2d = r2d_c is not None
            raw_2d_canon = r2d_c[0] if r2d_c is not None else ""
            raw_2d_mc = r2d_c[3] if r2d_c is not None else 0.0
            has_ocr = (p_ocr is not None) or has_raw_2d
            has_sp = bool(p_sp)
            if not has_ocr and not has_sp:
                continue

            p_blank = float(p_ocr[0]) if p_ocr is not None else (0.20 if has_raw_2d else 1.0)
            if has_raw_2d:
                p_blank = min(p_blank, 0.25)
            leg = float(np.clip(1.0 - p_blank, 0.05, 1.0)) if has_ocr else 0.0
            if p_ocr is not None:
                ocr_top_idx = 1 + int(np.argmax(p_ocr[1:]))
                ocr_top_num = LABELS[ocr_top_idx]
                ocr_top_p = float(p_ocr[ocr_top_idx])
            else:
                ocr_top_num = raw_2d_canon
                ocr_top_p = 0.74 if has_raw_2d else 0.0
            if has_raw_2d:
                ocr_top_num = raw_2d_canon
                ocr_top_p = max(ocr_top_p, 0.74 if raw_2d_mc >= 0.92 else 0.72)

            # If OCR's top guess is NOT even an active player in this game (e.g. blurry/hallucinated
            # digit confusion), down-weight the OCR log-likelihood penalty so the Per-Game Specialist
            # and lineup continuity can cleanly recover the true teammate — UNLESS raw PP-OCRv3
            # has crisp multi-hit 2-digit evidence OR CNN cleanly reads an unadmitted real/crisp player
            # (targeted open-set guard: prevents misassigning unadmitted subs like PHX #00 / DET #8 / DAL #21).
            ocr_top_canon = alias_map.get(ocr_top_num, ocr_top_num)
            ocr_top_in_prior = (sp_prior is not None and ocr_top_num in sp_prior)
            targeted_open_set_ocr = (
                has_ocr
                and (ocr_top_canon not in cand_set)
                and (p_blank <= 0.25)
                and (
                    (ocr_top_in_prior and ocr_top_p >= 0.55)
                    or (ocr_top_p >= 0.82)
                )
            )
            ocr_out_of_roster = (
                has_ocr
                and (not has_raw_2d)
                and (not targeted_open_set_ocr)
                and (ocr_top_canon not in cand_set)
                and (ocr_top_p >= 0.35)
            )
            w_ocr = (0.35 if ocr_out_of_roster else 1.65) * leg
            w_sp = 1.45 if has_sp else 0.0
            for j, num in enumerate(cand_nums):
                li = LABEL_TO_IDX.get(num)
                po = float(p_ocr[li]) if (p_ocr is not None and li is not None) else 0.0
                # If a pruned phantom alias (e.g. '15'->'18', '9'->'0', '18'->'46') was merged into `num`,
                # softly fold its OCR probability mass into `num` instead of treating it as a contradiction.
                if p_ocr is not None and alias_map:
                    for al_num, par_num in alias_map.items():
                        if par_num == num and al_num in LABEL_TO_IDX:
                            po = min(0.95, po + 0.65 * float(p_ocr[LABEL_TO_IDX[al_num]]))
                if has_raw_2d and raw_2d_canon == num:
                    po = max(po, 0.74 if raw_2d_mc >= 0.92 else 0.72)
                ps = float(p_sp.get(num, 0.0))
                rs = float(r_sp.get(num, -0.5))

                # Crisp raw 2-digit PP-OCRv3 contradiction veto: never force-map a segment whose raw
                # PP-OCRv3 clearly reads another 2-digit number (>=2 hits, max >=0.90) onto a wrong
                # active-roster teammate (even if the raw 2-digit number is unlisted / not in cand_set).
                if has_raw_2d and raw_2d_canon != num and po < 0.12:
                    continue

                # Targeted open-set out-of-roster CNN contradiction veto: when CNN cleanly reads an
                # unadmitted in-prior or high-conf (>= 0.82) jersey with p_blank <= 0.25, never
                # misassign to a different active player unless po >= 0.12 or rs >= 0.52.
                if targeted_open_set_ocr and ocr_top_canon != num:
                    if not (po >= 0.12 or (has_sp and rs >= 0.52)):
                        continue

                # Strong OCR contradiction guard: never assign teammate X if crisp OCR clearly reads
                # another active roster teammate Y (out-of-roster misreads require strong specialist)
                if has_ocr and ocr_top_p >= 0.76 and p_blank <= 0.30 and ocr_top_canon != num and po < 0.08:
                    if ocr_top_canon in cand_set:
                        continue
                    if not (has_sp and ps >= 0.45 and rs >= 0.16):
                        continue

                # Bayesian unreadable-mixture likelihood: blurry/blank mass distributes uniformly over roster
                po_eff = po + p_blank * unif_c
                lp_ocr = math.log(po_eff + eps) - math.log(max(0.12, unif_c) + eps) if has_ocr else 0.0
                # Specialist softmax is closed over `sp.classes`; treat dynamically admitted non-specialist
                # candidates neutrally (lp_sp = 0.0) rather than penalizing them with log(eps).
                lp_sp = (math.log(ps + eps) - math.log(max(0.12, unif_c) + eps)) if (has_sp and num in p_sp) else 0.0
                l_cont = float(lineup_bonus.get(num, 0.0))
                l_pr = 0.22 if (sp_prior is not None and num in sp_prior) else 0.0
                raw_obj = w_ocr * lp_ocr + w_sp * lp_sp + 0.85 * l_cont + l_pr

                # Calibrated acceptance gate (either strong OCR, strong specialist, or solid joint)
                in_roster = num in roster
                ok_ocr = has_ocr and (
                    (po >= (0.40 if in_roster else 0.72) and p_blank <= 0.58)
                    or (po >= 0.30 and l_cont >= 0.40 and in_roster)
                )
                ok_sp = has_sp and in_roster and (
                    (ps >= 0.42 and rs >= 0.16)
                    or (ps >= 0.28 and rs >= 0.12 and (l_cont >= 0.35 or po >= 0.18))
                )
                ok_joint = has_ocr and has_sp and in_roster and (po >= 0.18 and ps >= 0.24 and rs >= 0.10)

                if (ok_ocr or ok_sp or ok_joint) and raw_obj > -0.35:
                    # Shift into strictly positive reward space so Hungarian prefers assigning over dummy
                    score_mat[i, j] = max(0.05, raw_obj + 0.55)
                    accept_mat[i, j] = True

        return cand_nums, score_mat, accept_mat

    # Pass 1 (no lineup continuity) -> Pass 2 (adjacent-shot <= 15 s 5-man lineup continuity)
    assigned: dict[int, tuple[int, str, float, str]] = {}  # seg_id -> (team, num, conf, source)
    sorted_shot_team_items = sorted(shot_team_segs.items())
    all_shot_ids = sorted(shot_bounds.keys())
    near_shots_15s: dict[int, list[tuple[int, float]]] = {}
    for si in all_shot_ids:
        nbrs_s: list[tuple[int, float]] = []
        for sj in all_shot_ids:
            if sj == si:
                continue
            gap_s = _shot_gap_s(si, sj)
            if gap_s <= 15.0 or abs(sj - si) <= 1:
                decay = math.exp(-gap_s / 12.0) if gap_s <= 15.0 else 0.35
                nbrs_s.append((sj, decay))
        near_shots_15s[si] = nbrs_s

    for pass_idx in range(2):
        shot_top5_prev: dict[tuple[int, int], list[str]] = {}
        if pass_idx == 1:
            shot_lineups_prev: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
            for sid, (tm, num, cf, _) in assigned.items():
                if cf >= 0.45:
                    shot_lineups_prev[(seg_by_id[sid].shot_idx, tm)][num] += cf  # type: ignore[operator]
            for k_st, cnt in shot_lineups_prev.items():
                shot_top5_prev[k_st] = [num for num, _ in cnt.most_common(5)]

        new_assigned: dict[int, tuple[int, str, float, str]] = {}
        for (si, tm), segs in sorted_shot_team_items:
            lineup_bonus: dict[str, float] = {}
            if pass_idx == 1:
                for sj, decay in near_shots_15s.get(si, ()):
                    top5 = shot_top5_prev.get((sj, tm))
                    if top5:
                        for num in top5:
                            prev_d = lineup_bonus.get(num, 0.0)
                            if decay > prev_d:
                                lineup_bonus[num] = decay

            cand_nums, score_mat, accept_mat = _build_shot_matrices(si, tm, segs, lineup_bonus)
            res = _solve_shot_team_conflict_aware(segs, cand_nums, score_mat, accept_mat, fps)
            sp_tm = specialists.get(tm)
            amap_tm = getattr(sp_tm, "alias_map", {}) if sp_tm is not None else {}
            for sid, (num, obj_sc) in res.items():
                p_ocr = probs_by_seg.get(sid)
                po = float(p_ocr[LABEL_TO_IDX[num]]) if (p_ocr is not None and num in LABEL_TO_IDX) else 0.0
                r2d_c = _raw_2d_canonical(sid, amap_tm)
                if r2d_c is not None and r2d_c[0] == num:
                    po = max(po, 0.74 if r2d_c[3] >= 0.92 else 0.72)
                ps = float(spec_probs_by_seg.get(sid, {}).get(num, 0.0))
                cf = max(po, 0.85 * ps, 1.0 - math.exp(-(obj_sc if obj_sc > 0.1 else 0.1) * 0.45))
                if cf < 0.35:
                    cf = 0.35
                elif cf > 0.99:
                    cf = 0.99
                src = "ocr" if po >= ps else "specialist"
                new_assigned[sid] = (tm, num, cf, src)
        assigned = new_assigned

    reid_added = sum(1 for _, (_, _, _, src) in assigned.items() if src == "specialist")

    # Specialist-verified 4-to-5 and 3-to-5 lineup closure (2 sweeps)
    closure_added = 0
    for _ in range(2):
        # Collect confirmed 5-man lineups (per shot and per simultaneous time slice)
        confirmed_5: list[tuple[int, int, set[str]]] = []  # (shot_idx, team, set_of_5)
        for (si, tm), segs in shot_team_segs.items():
            # Evaluate at midpoints of segments to find clean 5-player simultaneous lineups
            t_probes = sorted({(s.first + s.last) // 2 for s in segs})
            seen_sets: list[set[str]] = []
            for t in t_probes:
                act = {assigned[s.seg_id][1] for s in segs if s.seg_id in assigned and s.first <= t <= s.last}
                if len(act) == 5 and act not in seen_sets:
                    seen_sets.append(act)
                    confirmed_5.append((si, tm, act))
            whole = {assigned[s.seg_id][1] for s in segs if s.seg_id in assigned}
            if len(whole) == 5 and whole not in seen_sets:
                confirmed_5.append((si, tm, whole))

        if not confirmed_5:
            break

        added_this_sweep = 0
        for (si, tm), segs in sorted(shot_team_segs.items()):
            # Probe at each unlabeled segment's midpoint for simultaneous 4-to-5 or 3-to-5 closure
            unlabeled_segs = [s for s in segs if s.seg_id not in assigned]
            if not unlabeled_segs:
                continue
            unlabeled_segs.sort(key=lambda s: s.duration_frames, reverse=True)
            for useg in unlabeled_segs:
                if useg.seg_id in assigned:
                    continue
                t_mid = (useg.first + useg.last) // 2
                simul_all = [s for s in segs if s.first <= t_mid <= s.last]
                # Prefer active on-court segments when counting the 5-man simultaneous lineup so
                # off-court 6th-man tracks do not mask a real 4-to-5 or 3-to-5 closure.
                simul_oc = [s for s in simul_all if getattr(s, "on_court_frac", 1.0) >= 0.35 or s.seg_id == useg.seg_id]
                simul = simul_oc if len(simul_oc) <= 5 and len(simul_oc) >= 4 else simul_all
                known_nums = {assigned[s.seg_id][1] for s in simul if s.seg_id in assigned}
                unk_simul = [s for s in simul if s.seg_id not in assigned]
                if len(known_nums) not in (3, 4) or len(unk_simul) not in (1, 2):
                    continue

                # Find closest 5-man reference lineup containing `known_nums`
                best_ref: set[str] | None = None
                best_dist = 1e9
                for sj, tj, l5 in confirmed_5:
                    if tj != tm or not known_nums.issubset(l5):
                        continue
                    gap_s = _shot_gap_s(si, sj)
                    # Allow up to 45 s / 6 shots (or any shot on short <= 4-shot clips)
                    if len(shots) <= 4 or gap_s <= 45.0 or abs(sj - si) <= 6:
                        d_key = gap_s + 0.5 * abs(sj - si)
                        if d_key < best_dist:
                            best_dist = d_key
                            best_ref = l5
                if best_ref is None:
                    continue
                missing = sorted(best_ref - known_nums)

                def _ocr_veto(seg_x: Segment, target_num: str) -> bool:
                    sp_x = specialists.get(seg_x.team)
                    amap_x = getattr(sp_x, "alias_map", {}) if sp_x is not None else {}
                    sp_prior_x = (soft_priors or {}).get(seg_x.team)
                    if sp_prior_x is None and sp_x is not None:
                        sp_prior_x = getattr(sp_x, "soft_prior", None)
                    p = probs_by_seg.get(seg_x.seg_id)
                    li = LABEL_TO_IDX.get(target_num)
                    p_t = float(p[li]) if (p is not None and li is not None) else 0.0
                    if p is not None and amap_x:
                        for al_num, par_num in amap_x.items():
                            if par_num == target_num and al_num in LABEL_TO_IDX:
                                p_t = min(0.95, p_t + 0.65 * float(p[LABEL_TO_IDX[al_num]]))
                    # Inspect raw PP-OCRv3 crisp 2-digit hits first so diluted probs cannot hide contradictions
                    r2d_c = _raw_2d_canonical(seg_x.seg_id, amap_x)
                    if r2d_c is not None and r2d_c[0] != target_num and p_t < 0.12:
                        return True
                    if p is None or float(p[0]) > 0.35:
                        return False
                    bi = 1 + int(np.argmax(p[1:]))
                    top_raw = LABELS[bi]
                    top_canon = amap_x.get(top_raw, top_raw)
                    top_p = float(p[bi])
                    if top_canon == target_num:
                        return False
                    if float(p[0]) <= 0.25 and p_t < 0.12 and (
                        (sp_prior_x is not None and top_raw in sp_prior_x and top_p >= 0.55)
                        or top_p >= 0.82
                    ):
                        return True
                    return top_p >= 0.72 and p_t < 0.08

                def _pair_compat(seg_x: Segment, target_num: str) -> float:
                    ps = float(spec_probs_by_seg.get(seg_x.seg_id, {}).get(target_num, 0.15))
                    p = probs_by_seg.get(seg_x.seg_id)
                    li = LABEL_TO_IDX.get(target_num)
                    po = float(p[li]) if (p is not None and li is not None) else 0.05
                    return 0.65 * math.log(ps + 1e-3) + 0.35 * math.log(po + 1e-3)

                def _has_strong_conflict(seg_x: Segment, target_num: str) -> bool:
                    return any(
                        s.seg_id in assigned and assigned[s.seg_id][1] == target_num and _strongly_overlaps(seg_x, s, fps)
                        for s in segs
                    )

                if len(known_nums) == 4 and len(missing) == 1 and len(unk_simul) == 1:
                    m_num = missing[0]
                    ux = unk_simul[0]
                    if _ocr_veto(ux, m_num) or _has_strong_conflict(ux, m_num):
                        continue
                    sp_dict = spec_probs_by_seg.get(ux.seg_id, {})
                    if sp_dict and m_num in sp_dict:
                        # Specialist sanity check: must not be bottom-ranked contradicting appearance
                        ranked_sp = sorted(sp_dict.items(), key=lambda x: x[1], reverse=True)
                        top3 = {k for k, _ in ranked_sp[:4]}
                        if sp_dict[m_num] < 0.04 and m_num not in top3:
                            continue
                    cf = float(np.clip(0.46 + 0.35 * sp_dict.get(m_num, 0.15), 0.42, 0.80))
                    assigned[ux.seg_id] = (tm, m_num, cf, "closure45")
                    closure_added += 1
                    added_this_sweep += 1

                elif len(known_nums) == 3 and len(missing) == 2 and len(unk_simul) == 2:
                    u1, u2 = unk_simul[0], unk_simul[1]
                    m1, m2 = missing[0], missing[1]
                    # Evaluate both bijections (u1->m1, u2->m2) vs (u1->m2, u2->m1)
                    opt_a_ok = not (
                        _ocr_veto(u1, m1) or _ocr_veto(u2, m2)
                        or _has_strong_conflict(u1, m1) or _has_strong_conflict(u2, m2)
                    )
                    opt_b_ok = not (
                        _ocr_veto(u1, m2) or _ocr_veto(u2, m1)
                        or _has_strong_conflict(u1, m2) or _has_strong_conflict(u2, m1)
                    )
                    if not opt_a_ok and not opt_b_ok:
                        continue
                    sc_a = (_pair_compat(u1, m1) + _pair_compat(u2, m2)) if opt_a_ok else -1e9
                    sc_b = (_pair_compat(u1, m2) + _pair_compat(u2, m1)) if opt_b_ok else -1e9
                    chosen_pair = ((u1, m1), (u2, m2)) if sc_a >= sc_b else ((u1, m2), (u2, m1))
                    margin = abs(sc_a - sc_b)
                    mean_ps = 0.5 * (
                        spec_probs_by_seg.get(chosen_pair[0][0].seg_id, {}).get(chosen_pair[0][1], 0.0)
                        + spec_probs_by_seg.get(chosen_pair[1][0].seg_id, {}).get(chosen_pair[1][1], 0.0)
                    )
                    # Require specialist verification to break the 2-way symmetry reliably
                    if margin >= 0.15 or mean_ps >= 0.18 or (opt_a_ok != opt_b_ok):
                        for ux, mx in chosen_pair:
                            ps_x = spec_probs_by_seg.get(ux.seg_id, {}).get(mx, 0.15)
                            assigned[ux.seg_id] = (tm, mx, float(np.clip(0.42 + 0.30 * ps_x, 0.40, 0.76)), "closure35")
                            closure_added += 1
                            added_this_sweep += 1

                elif len(known_nums) == 3 and len(missing) == 2 and len(unk_simul) == 1:
                    ux = unk_simul[0]
                    sp_dict = spec_probs_by_seg.get(ux.seg_id, {})
                    if sp_dict:
                        cands_m = [
                            (sp_dict.get(m_num, 0.0), m_num)
                            for m_num in missing
                            if not _ocr_veto(ux, m_num) and not _has_strong_conflict(ux, m_num)
                        ]
                        cands_m.sort(reverse=True)
                        if cands_m and cands_m[0][0] >= 0.32:
                            sec_v = cands_m[1][0] if len(cands_m) > 1 else 0.0
                            if cands_m[0][0] - sec_v >= 0.14:
                                mx = cands_m[0][1]
                                assigned[ux.seg_id] = (tm, mx, float(np.clip(0.45 + 0.30 * cands_m[0][0], 0.42, 0.78)), "closure35")
                                closure_added += 1
                                added_this_sweep += 1
        if added_this_sweep == 0:
            break

    # Safe intra-track continuity across non-crossing long_track splits of the SAME tid
    by_tid_segs: dict[int, list[Segment]] = defaultdict(list)
    for seg in segments:
        by_tid_segs[seg.tid].append(seg)
    intra_filled = 0
    for tid, tsegs in by_tid_segs.items():
        if len(tsegs) < 2:
            continue
        tsegs.sort(key=lambda s: s.first)
        for idx, seg in enumerate(tsegs):
            if seg.seg_id in assigned:
                continue
            left_num: str | None = None
            right_num: str | None = None
            if idx > 0 and seg.split_reason == "long_track" and tsegs[idx - 1].seg_id in assigned:
                left_num = assigned[tsegs[idx - 1].seg_id][1]
            if idx + 1 < len(tsegs) and tsegs[idx + 1].split_reason == "long_track" and tsegs[idx + 1].seg_id in assigned:
                right_num = assigned[tsegs[idx + 1].seg_id][1]
            cand_num: str | None = None
            if left_num is not None and left_num == right_num:
                cand_num = left_num
            elif left_num is not None and right_num is None:
                ps_l = spec_probs_by_seg.get(seg.seg_id, {}).get(left_num, 0.25)
                if ps_l >= 0.22:
                    cand_num = left_num
            elif right_num is not None and left_num is None:
                ps_r = spec_probs_by_seg.get(seg.seg_id, {}).get(right_num, 0.25)
                if ps_r >= 0.22:
                    cand_num = right_num
            if cand_num is None:
                continue
            p = probs_by_seg.get(seg.seg_id)
            sp_ic = specialists.get(seg.team)
            amap_ic = getattr(sp_ic, "alias_map", {}) if sp_ic is not None else {}
            r2d_ic = _raw_2d_canonical(seg.seg_id, amap_ic)
            li_ic = LABEL_TO_IDX.get(cand_num)
            p_cand_ic = float(p[li_ic]) if (p is not None and li_ic is not None) else 0.0
            if p is not None and amap_ic:
                for al_num, par_num in amap_ic.items():
                    if par_num == cand_num and al_num in LABEL_TO_IDX:
                        p_cand_ic = min(0.95, p_cand_ic + 0.65 * float(p[LABEL_TO_IDX[al_num]]))
            if r2d_ic is not None and r2d_ic[0] != cand_num and p_cand_ic < 0.12:
                continue
            if p is not None and float(p[0]) <= 0.35:
                bi = 1 + int(np.argmax(p[1:]))
                top_ic = amap_ic.get(LABELS[bi], LABELS[bi])
                if float(p[bi]) >= 0.72 and top_ic != cand_num:
                    continue
            same_shot_segs = shot_team_segs.get((seg.shot_idx, seg.team), [])
            if any(s.seg_id in assigned and assigned[s.seg_id][1] == cand_num and _strongly_overlaps(seg, s, fps) for s in same_shot_segs):
                continue
            assigned[seg.seg_id] = (seg.team, cand_num, 0.48, "intra_cont")
            intra_filled += 1

    # Convert primary assignments to raw intervals (scale priority by on_court_frac so off-court
    # 6th-man tracks never trim away frames from an active on-court player!)
    raw_assignments: list[tuple[int, int, int, int, str, float]] = []
    for sid, (tm, num, cf, _) in assigned.items():
        seg = seg_by_id[sid]
        oc_w = 0.25 + 0.75 * float(np.clip(getattr(seg, "on_court_frac", 1.0), 0.0, 1.0))
        raw_assignments.append((seg.tid, seg.first, seg.last, tm, num, cf * oc_w))

    base_intervals, _ = trim_and_merge_intervals(raw_assignments, fps=fps, min_piece_frames=8)

    # Trim-aware recovery pass: recover free non-overlapping sub-intervals (>= 18f @ 60fps / >= 10f @ 30fps)
    # of partially-blocked high-conf segments instead of dropping the whole segment before trimming!
    min_free_f = max(10, int(round(0.30 * max(fps, 1.0))))
    occ_tj_s: dict[tuple[int, str], list[int]] = defaultdict(list)
    occ_tj_e: dict[tuple[int, str], list[int]] = defaultdict(list)
    occ_tid_s: dict[int, list[int]] = defaultdict(list)
    occ_tid_e: dict[int, list[int]] = defaultdict(list)

    def _insert_occ(s_list: list[int], e_list: list[int], a0: int, a1: int) -> None:
        pos = bisect_left(s_list, a0)
        s_list.insert(pos, a0)
        e_list.insert(pos, a1)

    for tid_i, f0_i, f1_i, tm_i, j_i in base_intervals:
        _insert_occ(occ_tj_s[(tm_i, j_i)], occ_tj_e[(tm_i, j_i)], f0_i, f1_i)
        _insert_occ(occ_tid_s[tid_i], occ_tid_e[tid_i], f0_i, f1_i)

    def _subtract_sorted(pieces: list[tuple[int, int]], s_list: list[int], e_list: list[int]) -> list[tuple[int, int]]:
        if not s_list or not pieces:
            return pieces
        out_p: list[tuple[int, int]] = []
        n_o = len(s_list)
        for p0, p1 in pieces:
            idx_o = bisect_left(e_list, p0)
            cur_s = p0
            while idx_o < n_o and s_list[idx_o] <= p1:
                o0 = s_list[idx_o]
                o1 = e_list[idx_o]
                if cur_s < o0:
                    out_p.append((cur_s, o0 - 1))
                if o1 + 1 > cur_s:
                    cur_s = o1 + 1
                if cur_s > p1:
                    break
                idx_o += 1
            if cur_s <= p1:
                out_p.append((cur_s, p1))
        return out_p

    def _free_pieces(seg_x: Segment, num_x: str) -> list[tuple[int, int]]:
        pieces = [(seg_x.first, seg_x.last)]
        pieces = _subtract_sorted(pieces, occ_tj_s.get((seg_x.team, num_x), []), occ_tj_e.get((seg_x.team, num_x), []))
        if not pieces:
            return []
        pieces = _subtract_sorted(pieces, occ_tid_s.get(seg_x.tid, []), occ_tid_e.get(seg_x.tid, []))
        if not pieces:
            return []
        return [(p0, p1) for p0, p1 in pieces if (p1 - p0 + 1) >= min_free_f]

    unassigned_segs = [s for s in segments if s.seg_id not in assigned]

    # Rank unassigned segments by strongest OCR/specialist evidence * sqrt(duration)
    def _unlab_priority(seg_x: Segment) -> float:
        p = probs_by_seg.get(seg_x.seg_id)
        po_max = float(np.max(p[1:])) * max(0.1, 1.0 - float(p[0])) if p is not None else 0.0
        ps_max = max(spec_probs_by_seg.get(seg_x.seg_id, {}).values(), default=0.0)
        return max(po_max, ps_max) * math.sqrt(max(1, seg_x.duration_frames))

    unassigned_segs.sort(key=_unlab_priority, reverse=True)
    trim_recovered_segs = 0
    trim_recovered_frames = 0

    for seg in unassigned_segs:
        sid = seg.seg_id
        sp = specialists.get(seg.team)
        roster = set(sp.active_roster) if sp is not None else set()
        alias_map = getattr(sp, "alias_map", {}) if sp is not None else {}
        if not roster:
            continue
        p_ocr = probs_by_seg.get(sid)
        p_sp = spec_probs_by_seg.get(sid, {})
        r_sp = spec_raw_by_seg.get(sid, {})
        r2d_rec = _raw_2d_canonical(sid, alias_map)
        has_raw_2d_rec = r2d_rec is not None
        raw_2d_canon_rec = r2d_rec[0] if r2d_rec is not None else ""
        raw_2d_mc_rec = r2d_rec[3] if r2d_rec is not None else 0.0
        has_ocr = (p_ocr is not None) or has_raw_2d_rec
        has_sp = bool(p_sp)
        if not has_ocr and not has_sp:
            continue

        p_blank = float(p_ocr[0]) if p_ocr is not None else (0.20 if has_raw_2d_rec else 1.0)
        if has_raw_2d_rec:
            p_blank = min(p_blank, 0.25)
        if p_ocr is not None:
            ocr_top_idx = 1 + int(np.argmax(p_ocr[1:]))
            ocr_top_num = LABELS[ocr_top_idx]
            ocr_top_p = float(p_ocr[ocr_top_idx])
        else:
            ocr_top_num = raw_2d_canon_rec
            ocr_top_p = 0.74 if has_raw_2d_rec else 0.0
        if has_raw_2d_rec:
            ocr_top_num = raw_2d_canon_rec
            ocr_top_p = max(ocr_top_p, 0.74 if raw_2d_mc_rec >= 0.92 else 0.72)

        sp_prior_rec = (soft_priors or {}).get(seg.team)
        if sp_prior_rec is None and sp is not None:
            sp_prior_rec = getattr(sp, "soft_prior", None)
        ocr_top_canon_rec = alias_map.get(ocr_top_num, ocr_top_num)
        targeted_open_set_rec = (
            has_ocr
            and (ocr_top_canon_rec not in roster)
            and (p_blank <= 0.25)
            and (
                (sp_prior_rec is not None and ocr_top_num in sp_prior_rec and ocr_top_p >= 0.55)
                or (ocr_top_p >= 0.82)
            )
        )
        ocr_top_blocked = (not _free_pieces(seg, ocr_top_canon_rec)) if (has_ocr and ocr_top_canon_rec in roster) else False
        best_choice: tuple[str, list[tuple[int, int]], float, int] | None = None
        best_rank = 0.0
        for num in sorted(roster, key=lambda x: int(x) if x != "00" else 100):
            li = LABEL_TO_IDX.get(num)
            po = float(p_ocr[li]) if (p_ocr is not None and li is not None) else 0.0
            if p_ocr is not None and alias_map:
                for al_num, par_num in alias_map.items():
                    if par_num == num and al_num in LABEL_TO_IDX:
                        po = min(0.95, po + 0.65 * float(p_ocr[LABEL_TO_IDX[al_num]]))
            if has_raw_2d_rec and raw_2d_canon_rec == num:
                po = max(po, 0.74 if raw_2d_mc_rec >= 0.92 else 0.72)
            ps = float(p_sp.get(num, 0.0))
            rs = float(r_sp.get(num, -0.5))

            if has_raw_2d_rec and raw_2d_canon_rec != num and po < 0.12:
                continue
            if targeted_open_set_rec and ocr_top_canon_rec != num:
                if not (po >= 0.12 or (has_sp and rs >= 0.52)):
                    continue
            if has_ocr and ocr_top_canon_rec in roster and ocr_top_p >= 0.72 and p_blank <= 0.35 and ocr_top_canon_rec != num and po < 0.10:
                # If ocr_top_num is 100% occupied by a higher-conf teammate on these frames,
                # mutual exclusion allows a high-confidence specialist match to recover this player.
                if not (ocr_top_blocked and has_sp and ps >= 0.65 and rs >= 0.28):
                    continue
            if has_ocr and ocr_top_canon_rec not in roster and ocr_top_p >= 0.76 and p_blank <= 0.30 and po < 0.08:
                if not (has_sp and ps >= 0.45 and rs >= 0.16):
                    continue

            strong_ocr = has_ocr and po >= 0.45 and p_blank <= 0.55
            strong_spec = has_sp and ps >= 0.44 and rs >= 0.16
            joint_ok = has_ocr and has_sp and po >= 0.20 and ps >= 0.28 and rs >= 0.10
            if not (strong_ocr or strong_spec or joint_ok):
                continue

            free_p = _free_pieces(seg, num)
            if not free_p:
                continue
            free_tot = sum(p1 - p0 + 1 for p0, p1 in free_p)
            sup = max(po * max(0.3, 1.0 - p_blank), 0.90 * ps, 0.55 * po + 0.55 * ps)
            oc_w = 0.25 + 0.75 * float(np.clip(getattr(seg, "on_court_frac", 1.0), 0.0, 1.0))
            rank_sc = sup * oc_w * math.sqrt(float(free_tot))
            if rank_sc > best_rank:
                best_rank = rank_sc
                cf_rec = float(np.clip(max(po, 0.85 * ps), 0.38, 0.95)) * oc_w
                best_choice = (num, free_p, cf_rec, free_tot)

        if best_choice is not None:
            num, free_p, cf_rec, free_tot = best_choice
            for p0, p1 in free_p:
                raw_assignments.append((seg.tid, p0, p1, seg.team, num, cf_rec * 0.92))
                _insert_occ(occ_tj_s[(seg.team, num)], occ_tj_e[(seg.team, num)], p0, p1)
                _insert_occ(occ_tid_s[seg.tid], occ_tid_e[seg.tid], p0, p1)
            trim_recovered_segs += 1
            trim_recovered_frames += free_tot

    # Final interval trimming + merging (strictly 0 same-frame duplicates!)
    intervals, trim_stats = trim_and_merge_intervals(raw_assignments, fps=fps, min_piece_frames=8)

    stats: dict[str, Any] = {
        "n_segments": len(segments),
        "n_assigned_segments": len(assigned) + trim_recovered_segs,
        "n_intervals": len(intervals),
        "reid_added": reid_added,
        "closure_added": closure_added,
        "intra_filled": intra_filled,
        "trim_recovered_segs": trim_recovered_segs,
        "trim_recovered_frames": trim_recovered_frames,
        **trim_stats,
    }
    return intervals, stats
