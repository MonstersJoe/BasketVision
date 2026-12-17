"""Stage 5: Automatic per-game player specialization (online Multi-Class Ridge + 2-round EM)."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .ocr_scoring import LABELS, LABEL_TO_IDX, _strong_raw_2d_ocr
from .types import (
    _UNSET,
    MAX_ACTIVE_ROSTER,
    Segment,
    _get_soft_roster_prior_compat,
    _l2_normalize,
    _softmax,
    are_confusable_jerseys,
)


class PerGamePlayerSpecialist:
    """Online per-team, per-game multi-cue player classifier (< 0.5 s fit per game).

    Discovers the active game roster (<= 15 players/team) from clean high-confidence
    anchors with optional soft NBA roster prior (`auto` | `off`), prunes intra-class
    feature outliers, fits a closed-form regularized Multi-Class Ridge + whitened
    cosine prototype classifier, and refines via 2-round self-training EM with strict
    same-frame mutual exclusion.
    """

    def __init__(
        self,
        team_id: int,
        team_code: str,
        roster_prior_mode: str = "auto",
        project_root: Path | None = None,
        game_date: str | None = None,
        opponent_code: str | None = None,
        opp_prior: set[str] | None | object = _UNSET,
        allow_online: bool | None = None,
        soft_prior: set[str] | None | object = _UNSET,
    ) -> None:
        self.team_id = int(team_id)
        self.team_code = str(team_code)
        self.roster_prior_mode = str(roster_prior_mode)
        self.game_date = game_date
        self.opponent_code = opponent_code
        self.allow_online = allow_online
        if soft_prior is _UNSET:
            self.soft_prior: set[str] | None = _get_soft_roster_prior_compat(
                team_code=team_code,
                mode=roster_prior_mode,
                project_root=project_root,
                game_date=game_date,
                allow_online=allow_online,
                opponent_code=opponent_code,
            )
        else:
            self.soft_prior = set(soft_prior) if isinstance(soft_prior, (set, frozenset, list, tuple)) else None
        if opp_prior is _UNSET:
            if opponent_code and (roster_prior_mode or "auto").strip().lower() != "off":
                self.opp_prior: set[str] | None = _get_soft_roster_prior_compat(
                    team_code=opponent_code,
                    mode=roster_prior_mode,
                    project_root=project_root,
                    game_date=game_date,
                    allow_online=allow_online,
                    opponent_code=team_code,
                )
            else:
                self.opp_prior = None
        else:
            self.opp_prior = set(opp_prior) if isinstance(opp_prior, (set, frozenset, list, tuple)) else None
        self.active_roster: set[str] = set()
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}
        self.ridge_W: np.ndarray | None = None  # (D+1, C)
        self.proto_phi: np.ndarray | None = None  # (C, D)
        self.proto_dino: dict[str, np.ndarray] = {}
        self.proto_torso: dict[str, np.ndarray] = {}
        self.proto_height: dict[str, float] = {}
        self.score_sigma: float = 0.25
        self.anchor_counts: dict[str, int] = {}
        self.alias_map: dict[str, str] = {}
        self.em_promoted: int = 0

    def discover_roster_and_anchors(
        self,
        segments: list[Segment],
        probs_by_seg: dict[int, np.ndarray],
        ocr_by_seg: dict[int, dict[str, Any]],
        feat_bundle: dict[str, Any],
        n_shots: int,
        fps: float = 60.0,
        opp_prior: set[str] | None = None,
    ) -> tuple[set[str], dict[str, list[tuple[int, float]]]]:
        """Discover active per-team game roster (<= 15) and clean anchor segments."""
        eff_opp_prior = opp_prior if opp_prior is not None else self.opp_prior
        tm_segs = [s for s in segments if s.team == self.team_id]
        if not tm_segs:
            return set(), {}

        # Per-segment top candidate extraction with 2-digit PP-OCRv3 contradiction guard
        shot_num_cands: dict[tuple[int, str], list[tuple[Segment, float, bool]]] = defaultdict(list)
        all_num_cands: dict[str, list[tuple[Segment, float, bool]]] = defaultdict(list)

        for seg in tm_segs:
            p = probs_by_seg.get(seg.seg_id)
            if p is None or len(p) < len(LABELS):
                continue
            p_blank = float(p[0])
            bi = 1 + int(np.argmax(p[1:]))
            top_num = LABELS[bi]
            top_p = float(p[bi])
            p_copy = p[1:].copy()
            p_copy[bi - 1] = 0.0
            sec_p = float(np.max(p_copy))
            margin = top_p - sec_p

            hits = ocr_by_seg.get(seg.seg_id, {})
            # 1. Check for strong 2-digit PP-OCRv3 read contradicting ConvNeXt's top_num
            strong_2d_ocr: list[tuple[float, int, str]] = []
            for onum, ents in hits.items():
                if len(onum) == 2 and ents:
                    n_h = len(ents)
                    mc = max(float(c) for _, c in ents)
                    if n_h >= 2 or mc >= 0.85:
                        strong_2d_ocr.append((mc + 0.05 * min(n_h, 6), n_h, onum))
            if strong_2d_ocr:
                strong_2d_ocr.sort(reverse=True)
                best_o_sc, best_o_nh, best_o_num = strong_2d_ocr[0]
                li_o = LABEL_TO_IDX.get(best_o_num)
                p_o = float(p[li_o]) if li_o is not None else 0.0
                mc_o = max(float(c) for _, c in hits[best_o_num])
                crisp_2d_multi = (best_o_nh >= 2 and mc_o >= 0.88)
                if best_o_num == top_num:
                    # CNN and strong 2-digit PP-OCRv3 AGREE: apply the strong 2-digit OCR floor
                    # boost when OCR is crisp (mc >= 0.85), fixing the agreement-penalizes-OCR paradox.
                    if li_o is not None and mc_o >= 0.85 and (p_o >= 0.10 or crisp_2d_multi):
                        top_p = max(top_p, 0.72 if best_o_nh >= 2 else 0.62)
                        margin = max(margin, 0.25)
                        if crisp_2d_multi:
                            p_blank = min(p_blank, 0.25)
                else:
                    # NEVER let 2-digit OCR override an in-prior or >=2x-more-frequent 1-digit/CNN read
                    # (eliminates MIN #15 overriding #5/#55 and MEM #48 overriding #46, plus opp leaks).
                    top_in_prior = (self.soft_prior is not None and top_num in self.soft_prior)
                    best_o_in_prior = (self.soft_prior is not None and best_o_num in self.soft_prior)
                    best_o_opp_only = (
                        eff_opp_prior is not None
                        and self.soft_prior is not None
                        and best_o_num in eff_opp_prior
                        and not best_o_in_prior
                    )
                    top_ocr_ents = hits.get(top_num, ())
                    top_ocr_nh = len(top_ocr_ents)
                    top_ocr_mc = max((float(c) for _, c in top_ocr_ents), default=0.0)
                    dominant_1d_ocr = any(
                        len(k) == 1
                        and ents
                        and len(ents) >= 2 * best_o_nh
                        and max(float(c) for _, c in ents) >= 0.78
                        and (k == top_num or (k in best_o_num and not best_o_in_prior))
                        for k, ents in hits.items()
                    )
                    override_blocked = (
                        (top_in_prior and not best_o_in_prior)
                        or best_o_opp_only
                        or (top_ocr_nh >= 2 * best_o_nh and top_ocr_mc >= 0.78)
                        or dominant_1d_ocr
                    )
                    if override_blocked:
                        # Keep CNN's `top_num`; if `top_num` itself has strong 2-digit OCR, apply agreement boost.
                        for _, nh_t, num_t in strong_2d_ocr:
                            if num_t == top_num:
                                mc_t = max(float(c) for _, c in hits[num_t])
                                crisp_t = (nh_t >= 2 and mc_t >= 0.88)
                                if mc_t >= 0.85 and (top_p >= 0.10 or crisp_t):
                                    top_p = max(top_p, 0.72 if nh_t >= 2 else 0.62)
                                    margin = max(margin, 0.25)
                                    if crisp_t:
                                        p_blank = min(p_blank, 0.25)
                                break
                    else:
                        # Do NOT admit this segment as an anchor for the contradicted `top_num`!
                        # Credit `best_o_num` instead if CNN has non-trivial support or multi-hit crisp OCR.
                        if li_o is not None and (p_o >= 0.10 or crisp_2d_multi):
                            top_num = best_o_num
                            top_p = max(p_o, 0.72 if best_o_nh >= 2 else 0.62)
                            margin = max(margin, 0.25)
                            if crisp_2d_multi:
                                p_blank = min(p_blank, 0.25)
                        else:
                            continue

            has_ocr = bool(top_num in hits and any(float(c) >= 0.78 for _, c in hits[top_num]))
            in_prior = (self.soft_prior is not None and top_num in self.soft_prior)
            unlisted_with_prior = (self.soft_prior is not None and top_num not in self.soft_prior)

            if in_prior:
                min_p = 0.42 if (n_shots <= 3 or has_ocr) else 0.46
                max_blank = 0.56
            elif unlisted_with_prior:
                # Never hard-banned! Only require stronger visual proof to suppress hallucinations
                min_p = 0.66 if not has_ocr else 0.58
                max_blank = 0.34
            else:
                # Purely unsupervised (mode=="off" or unknown team)
                min_p = 0.44 if (n_shots <= 3 or has_ocr) else 0.50
                max_blank = 0.54

            if p_blank <= max_blank and top_p >= min_p and (margin >= 0.12 or has_ocr):
                shot_num_cands[(seg.shot_idx, top_num)].append((seg, top_p, has_ocr))
                all_num_cands[top_num].append((seg, top_p, has_ocr))

        # Resolve same-frame conflicts among anchors claiming the same number
        clean_anchors_by_num: dict[str, list[tuple[int, float, int, float]]] = defaultdict(list)
        for num, items in all_num_cands.items():
            # Sort descending by (has_ocr, top_p, duration)
            items_s = sorted(items, key=lambda x: (1 if x[2] else 0, x[1], x[0].duration_frames), reverse=True)
            kept: list[Segment] = []
            for seg, top_p, has_ocr in items_s:
                if any(seg.first <= k.last and k.first <= seg.last for k in kept):
                    continue
                kept.append(seg)
                dur_s = seg.duration_frames / max(fps, 1.0)
                w = top_p * min(1.8, math.sqrt(max(0.5, dur_s) / 2.5)) * (1.30 if has_ocr else 1.0)
                clean_anchors_by_num[num].append((seg.seg_id, float(top_p), seg.shot_idx, float(w)))

        # Identify strong 2-digit candidates so 1-digit partial OCR clips (e.g. '3' from '31', '2' from '25')
        # cannot grant a free OCR bypass or spawn phantom single-digit aliases on multi-shot games.
        strong_2d_nums: set[str] = set()
        for num, entries in clean_anchors_by_num.items():
            if len(num) != 2:
                continue
            ps_2 = [tp for _, tp, _, _ in entries]
            n_2d_ocr = sum(
                1 for sid_e, _, _, _ in entries
                if num in ocr_by_seg.get(sid_e, {}) and any(float(c) >= 0.80 for _, c in ocr_by_seg[sid_e][num])
            )
            if (len(entries) >= 4 and max(ps_2, default=0.0) >= 0.80) or n_2d_ocr >= 3:
                strong_2d_nums.add(num)

        def _has_2d_parent_contradiction(num_1d: str, sid_q: int, parent_2d_set: set[str]) -> bool:
            """Return True if any 2-digit parent containing `num_1d` has direct OCR or CNN support on `sid_q`."""
            if len(num_1d) != 1 or not parent_2d_set:
                return False
            hits_q = ocr_by_seg.get(sid_q, {})
            p_q = probs_by_seg.get(sid_q)
            for n2 in parent_2d_set:
                if len(n2) != 2 or num_1d not in n2:
                    continue
                if n2 in hits_q and any(float(c) >= 0.72 for _, c in hits_q[n2]):
                    return True
                if p_q is not None:
                    li2 = LABEL_TO_IDX.get(n2)
                    if li2 is not None and li2 < len(p_q) and float(p_q[li2]) >= 0.15:
                        return True
            return False

        # Score candidate jersey numbers across shots
        seg_by_id_loc = {s.seg_id: s for s in tm_segs}
        ranked_nums: list[tuple[int, int, float, str]] = []
        for num, entries in clean_anchors_by_num.items():
            by_shot_best: dict[int, float] = {}
            by_shot_p: dict[int, float] = {}
            has_ocr_any = False
            ocr_ag_cnt = 0
            ocr_2d_shots: set[int] = set()
            ocr_2d_crisp_shots: set[int] = set()
            max_ocr_conf = 0.0
            tot_dur_s = 0.0
            n_hi70 = 0
            n_hi85 = 0
            n_clean_hi70 = 0
            n_clean_hi85 = 0
            # Never mark "0" as a partial fragment of "00" when "00" has 0 segment support
            # or when both "0" and "00" are in soft_prior (e.g. DET/PHX/DAL/GSW/WAS co-play).
            if len(num) == 1:
                eff_parent_2d = {
                    n2 for n2 in strong_2d_nums
                    if num in n2
                    and not (
                        num == "0"
                        and n2 == "00"
                        and (
                            len(clean_anchors_by_num.get("00", ())) == 0
                            or (self.soft_prior is not None and "0" in self.soft_prior and "00" in self.soft_prior)
                        )
                    )
                }
            else:
                eff_parent_2d = set()
            is_partial_1d = bool(eff_parent_2d)
            in_prior_cand = (self.soft_prior is not None and num in self.soft_prior)
            is_opp_only = (
                eff_opp_prior is not None
                and self.soft_prior is not None
                and (num in eff_opp_prior)
                and (num not in self.soft_prior)
            )
            for sid_e, tp, si, w in entries:
                by_shot_best[si] = max(by_shot_best.get(si, 0.0), w)
                by_shot_p[si] = max(by_shot_p.get(si, 0.0), tp)
                contra_2d = is_partial_1d and _has_2d_parent_contradiction(num, sid_e, eff_parent_2d)
                if tp >= 0.70:
                    n_hi70 += 1
                    if not contra_2d:
                        n_clean_hi70 += 1
                if tp >= 0.85:
                    n_hi85 += 1
                    if not contra_2d:
                        n_clean_hi85 += 1
                if sid_e in seg_by_id_loc:
                    tot_dur_s += seg_by_id_loc[sid_e].duration_frames / max(fps, 1.0)
                hits_e = ocr_by_seg.get(sid_e, {})
                if (not is_partial_1d) and num in hits_e and hits_e[num]:
                    mc_e = max(float(c) for _, c in hits_e[num])
                    if mc_e >= 0.80:
                        has_ocr_any = True
                        ocr_ag_cnt += 1
                        max_ocr_conf = max(max_ocr_conf, mc_e)
                        if len(num) == 2:
                            ocr_2d_shots.add(si)
                            if mc_e >= 0.88 or (len(hits_e[num]) >= 2 and mc_e >= 0.85):
                                ocr_2d_crisp_shots.add(si)
            n_sh = len(by_shot_best)
            tot_sc = float(sum(by_shot_best.values()))
            max_p = float(max(by_shot_p.values()))
            n_segs = len(entries)
            ocr_2d = ocr_ag_cnt if len(num) == 2 else 0
            # Multi-shot crisp 2-digit OCR bypass: ensures unlisted late signings / two-way players
            # (and short-stint bench players) backed by verified multi-shot crisp 2-digit OCR are never hard-rejected,
            # while NEVER letting an opponent-exclusive jersey bypass `soft_prior` (eliminates MEM #25, MIA #00/#28).
            multi_shot_2d_ocr_ok = (
                (not is_opp_only)
                and has_ocr_any
                and n_sh >= 2
                and ocr_2d >= 2
                and len(ocr_2d_shots) >= 2
                and len(ocr_2d_crisp_shots) >= 2
                and max_ocr_conf >= 0.88
                and tot_sc >= 1.40
                and tot_dur_s >= 3.5
            )

            # Single-digit partial-OCR guard on multi-shot games (n_shots >= 8):
            # Preserve genuine active 1-digit starters (especially dark/City jerseys where PP-OCRv3
            # yields 0 reads on thin colored single digits) when backed by crisp, uncontradicted
            # multi-shot jv4 anchors, while still rejecting weak partial-digit fragments or segments
            # contradicted by a 2-digit parent.
            if is_partial_1d and n_shots >= 8:
                if in_prior_cand:
                    partial_1d_ok = (
                        (
                            max_p >= 0.86
                            and (
                                (n_clean_hi70 >= 3 and n_clean_hi85 >= 1 and n_sh >= 3)
                                or (n_clean_hi70 >= 2 and n_clean_hi85 >= 2 and n_sh >= 2)
                                or (n_clean_hi70 >= 5 and n_clean_hi85 >= 1 and n_sh >= 2)
                            )
                        )
                        or (
                            n_sh >= 3
                            and tot_dur_s >= 15.0
                            and tot_sc >= 2.50
                            and max_p >= 0.78
                            and n_clean_hi70 >= 1
                        )
                    )
                else:
                    partial_1d_ok = (n_clean_hi70 >= 5 and n_clean_hi85 >= 2 and max_p >= 0.86)
                if not partial_1d_ok:
                    continue

            if self.soft_prior is not None:
                if num in self.soft_prior:
                    if n_shots >= 8:
                        # Dark-jersey in-prior starter clause (e.g. MEM #22 Bane on dark teal)
                        dark_prior_ok = (
                            n_sh >= 2
                            and n_segs >= 3
                            and tot_dur_s >= 18.0
                            and tot_sc >= 1.80
                            and max_p >= 0.60
                        )
                        # Crisp 1-shot in-prior cameo clause (fixes auto-stricter-than-off paradox;
                        # recovers PHX #00 O'Neale, DAL #21 Gafford, MIA #12 Dru Smith)
                        crisp_1shot_prior_ok = (
                            max_p >= 0.88
                            and has_ocr_any
                            and tot_dur_s >= 4.5
                            and tot_sc >= 1.45
                        )
                        ok = (
                            (
                                (max_p >= 0.80 or has_ocr_any)
                                and tot_dur_s >= 12.0
                                and (
                                    (n_sh >= 2 and (tot_sc >= 1.65 or (has_ocr_any and tot_sc >= 1.25)) and n_segs >= 3)
                                    or (n_sh >= 3 and tot_sc >= 1.45)
                                )
                            )
                            or dark_prior_ok
                            or crisp_1shot_prior_ok
                            or multi_shot_2d_ocr_ok
                        )
                    else:
                        min_req_sh = 1 if n_shots <= 4 else 2
                        ok = (n_sh >= min_req_sh) or (max_p >= 0.72 and tot_sc >= 0.85) or multi_shot_2d_ocr_ok
                    if ok:
                        ranked_nums.append((1, n_sh, tot_sc * 1.35, num))
                else:
                    # Unlisted player: admitted whenever strong across >= 3 shots (or >= 2 on short clips),
                    # or backed by multi-shot crisp 2-digit PP-OCRv3 (late signings / two-way players).
                    # NEVER admit an opponent-exclusive jersey via unlisted bypass (prevents opponent leaks).
                    if is_opp_only:
                        ok = False
                    else:
                        req_sh = 3 if n_shots >= 5 else max(2, min(n_shots, 2))
                        min_sc_unlisted = 2.6 if n_shots >= 8 else 2.0
                        ok = (
                            (n_sh >= req_sh and tot_sc >= min_sc_unlisted and (n_shots < 8 or (max_p >= 0.80 and tot_dur_s >= 15.0)))
                            or multi_shot_2d_ocr_ok
                            or (n_shots <= 2 and n_segs >= 2 and max_p >= 0.84)
                        )
                    if ok:
                        ranked_nums.append((0, n_sh, tot_sc, num))
            else:
                if n_shots >= 8:
                    ok = (
                        (
                            (max_p >= 0.80 or has_ocr_any)
                            and tot_dur_s >= 12.0
                            and ((n_sh >= 2 and tot_sc >= 1.50) or (max_p >= 0.82 and has_ocr_any and tot_sc >= 1.20))
                        )
                        or multi_shot_2d_ocr_ok
                    )
                elif n_shots >= 6:
                    ok = (n_sh >= 2) or (max_p >= 0.78 and tot_sc >= 1.05) or multi_shot_2d_ocr_ok
                else:
                    ok = (n_sh >= 1 and (max_p >= 0.48 or tot_sc >= 0.55))
                if ok:
                    ranked_nums.append((0, n_sh, tot_sc, num))

        # Sort candidates by multi-shot evidence; defer MAX_ACTIVE_ROSTER (15) truncation until
        # AFTER phantom alias/clone merging so clones do not evict genuine active players.
        ranked_nums.sort(key=lambda x: (x[2] + 0.35 * x[0], x[1], x[0]), reverse=True)
        rank_key_by_num = {num: (sc + 0.35 * tier, n_sh, tier) for tier, n_sh, sc, num in ranked_nums}
        roster = {num for _, _, _, num in ranked_nums}

        # Build anchor map & run intra-class feature outlier pruning
        phi_map = feat_bundle.get("phi", {})
        dino_c_map = feat_bundle.get("dino_centered", {})
        anchors_out: dict[str, list[tuple[int, float]]] = {}
        for num in roster:
            anchors_out[num] = [(sid, tp) for sid, tp, _, _ in clean_anchors_by_num[num]]

        # Outlier pruning when >= 3 anchors have features
        medoids: dict[str, np.ndarray] = {}
        for num, a_list in anchors_out.items():
            f_vecs = [(phi_map[sid], tp) for sid, tp in a_list if sid in phi_map]
            if f_vecs:
                w_sum = sum((v * (tp * tp) for v, tp in f_vecs), np.zeros_like(f_vecs[0][0]))
                medoids[num] = _l2_normalize(w_sum)

        pruned_anchors: dict[str, list[tuple[int, float]]] = {}
        for num, a_list in anchors_out.items():
            feat_items = [(sid, tp) for sid, tp in a_list if sid in phi_map]
            if len(feat_items) < 3 or num not in medoids:
                pruned_anchors[num] = a_list
                continue
            vecs = np.stack([phi_map[sid] for sid, _ in feat_items], axis=0)
            sims_self = vecs @ medoids[num]
            med_sim = float(np.median(sims_self))
            mad = float(np.median(np.abs(sims_self - med_sim)))
            keep_sids: set[int] = set()
            for idx, (sid, tp) in enumerate(feat_items):
                s_own = float(sims_self[idx])
                best_other = max(
                    (float(vecs[idx] @ mv) for onum, mv in medoids.items() if onum != num),
                    default=-1.0,
                )
                is_outlier = (s_own < med_sim - max(0.18, 2.0 * mad)) and (s_own < 0.22 or best_other > s_own + 0.16)
                if not is_outlier:
                    keep_sids.add(sid)
            if len(keep_sids) < 2:
                for sid, _ in sorted(feat_items, key=lambda x: x[1], reverse=True)[:2]:
                    keep_sids.add(sid)
            pruned_anchors[num] = [(sid, tp) for sid, tp in a_list if (sid not in phi_map) or (sid in keep_sids)]

        # Multi-cue prototype alias merging / weak-clone pruning on multi-shot games (n_shots >= 6):
        # Detects phantom digit-confusion aliases (e.g. '15'->'18', '9'->'0', '22'->'20', '3'->'31')
        # that never genuinely co-occur with the real player and share high whitened multi-cue similarity.
        if n_shots >= 6 and len(roster) >= 2:
            def _num_stats(num_k: str, active_roster_cur: set[str]) -> dict[str, Any]:
                al = pruned_anchors.get(num_k, [])
                ps_k = [tp for _, tp in al]
                n_a = len(al)
                nh70 = sum(1 for tp in ps_k if tp >= 0.70)
                nh85 = sum(1 for tp in ps_k if tp >= 0.85)
                mp = max(ps_k, default=0.0)
                ocr_ag = sum(
                    1 for sid_k, _ in al
                    if num_k in ocr_by_seg.get(sid_k, {}) and any(float(c) >= 0.80 for _, c in ocr_by_seg[sid_k][num_k])
                )
                ocr_2d = ocr_ag if len(num_k) == 2 else 0
                in_prior_k = bool(self.soft_prior is not None and num_k in self.soft_prior)
                n_shots_k = len({seg_by_id_loc[sid_k].shot_idx for sid_k, _ in al if sid_k in seg_by_id_loc})
                parent_2d_cur = {n2 for n2 in active_roster_cur if len(n2) == 2 and num_k in n2} if len(num_k) == 1 else set()
                nh70_clean = 0
                nh85_clean = 0
                for sid_k, tp in al:
                    contra = bool(parent_2d_cur) and _has_2d_parent_contradiction(num_k, sid_k, parent_2d_cur)
                    if not contra:
                        if tp >= 0.70:
                            nh70_clean += 1
                        if tp >= 0.85:
                            nh85_clean += 1
                verified_1d = (
                    len(num_k) == 1
                    and (
                        (in_prior_k and nh70_clean >= 5 and nh85_clean >= 3 and n_shots_k >= 3)
                        or ((not in_prior_k) and nh70_clean >= 8 and nh85_clean >= 4 and n_shots_k >= 4)
                    )
                )
                f_vs = [(phi_map[sid_k], tp) for sid_k, tp in al if sid_k in phi_map]
                m_phi = _l2_normalize(sum((v * (tp * tp) for v, tp in f_vs), np.zeros_like(f_vs[0][0]))) if f_vs else None
                d_vs = [(dino_c_map[sid_k], tp) for sid_k, tp in al if sid_k in dino_c_map]
                m_dino = _l2_normalize(sum((v * (tp * tp) for v, tp in d_vs), np.zeros_like(d_vs[0][0]))) if d_vs else None
                strength = n_a + 1.5 * nh85 + 1.5 * ocr_2d
                return {
                    "n": n_a, "hi70": nh70, "hi85": nh85, "max_p": mp,
                    "hi70_clean": nh70_clean, "hi85_clean": nh85_clean,
                    "in_prior": in_prior_k, "n_shots": n_shots_k, "verified_1d": verified_1d,
                    "ocr_ag": ocr_ag, "ocr_2d": ocr_2d, "phi": m_phi, "dino": m_dino,
                    "strength": strength,
                }

            def _pair_cooc(na: str, nb: str) -> int:
                cnt = 0
                for sa, pa in pruned_anchors.get(na, ()):
                    if pa < 0.60 or sa not in seg_by_id_loc:
                        continue
                    sga = seg_by_id_loc[sa]
                    for sb, pb in pruned_anchors.get(nb, ()):
                        if pb < 0.60 or sb not in seg_by_id_loc:
                            continue
                        sgb = seg_by_id_loc[sb]
                        if sga.first <= sgb.last and sgb.first <= sga.last:
                            cnt += 1
                return cnt

            # Iteratively merge weakest phantom aliases into stronger real players
            merged_any = True
            while merged_any and len(roster) >= 2:
                merged_any = False
                st_map = {n: _num_stats(n, roster) for n in roster}
                # Test weaker candidates first (ascending strength)
                cand_order = sorted(roster, key=lambda n: st_map[n]["strength"])
                for weak in cand_order:
                    sw = st_map[weak]
                    if sw["phi"] is None:
                        continue
                    # Never prune a strongly verified player with abundant high-conf anchors:
                    #  - 2-digit OCR-verified player, OR
                    #  - 1-digit active starter with strong multi-shot uncontradicted jv4 support
                    #    (critical on dark/City jerseys where PP-OCRv3 yields ocr_2d == 0).
                    if sw["ocr_2d"] >= 4 and sw["hi85"] >= 3:
                        continue
                    if sw["verified_1d"]:
                        continue
                    best_parent: str | None = None
                    best_sim = -1.0
                    for strong in roster:
                        if strong == weak:
                            continue
                        ss = st_map[strong]
                        if ss["phi"] is None or ss["strength"] <= sw["strength"] * 1.15:
                            continue
                        c_phi = float(np.dot(sw["phi"], ss["phi"]))
                        c_dino = float(np.dot(sw["dino"], ss["dino"])) if (sw["dino"] is not None and ss["dino"] is not None) else 0.0
                        cooc = _pair_cooc(strong, weak)
                        cooc_rate = cooc / float(max(1, min(sw["n"], ss["n"])))
                        if cooc > 1 and cooc_rate > 0.18:
                            continue
                        confusable = are_confusable_jerseys(strong, weak)
                        # Shield active 1-digit soft-prior players with crisp uncontradicted jv4 anchors
                        # so `sw["ocr_2d"] == 0` + `ss["n"] >= 2 * sw["n"]` alone cannot drop them.
                        strong_1d_prior_shield = (
                            len(weak) == 1
                            and sw["in_prior"]
                            and sw["hi70_clean"] >= 3
                            and sw["hi85_clean"] >= 2
                        )
                        # Condition A: Strong multi-cue clone (high whitened phi + DINO/confusable + near-zero cooc)
                        if strong_1d_prior_shield:
                            is_strong_clone = (
                                confusable
                                and cooc == 0
                                and c_phi >= 0.78
                                and c_dino >= 0.62
                                and sw["hi85_clean"] <= 2
                            )
                        else:
                            is_strong_clone = (
                                c_phi >= 0.52
                                and (c_dino >= 0.35 or confusable)
                                and (sw["ocr_2d"] <= 2)
                                and (sw["hi85"] <= 2 or ss["n"] >= 2 * sw["n"])
                            )
                        # Condition B: Unverified weak confusable clone (no OCR, no p>=0.85, max_p<0.82, positive phi)
                        is_weak_clone = (
                            confusable
                            and sw["ocr_ag"] == 0
                            and sw["hi85"] == 0
                            and sw["max_p"] < 0.82
                            and c_phi >= 0.28
                        )
                        # Condition C: Unlisted confusable weak class gated on centered DINOv2 (c_dino >= 0.52,
                        # c_phi >= 0.15 when cooc == 0; or stricter c_dino >= 0.58, c_phi >= 0.25 on tiny
                        # n <= 4 phantom classes with a single noisy overlap cooc == 1), even when noisy OCR
                        # hits exist (merges MEM #18/#48 -> #46).
                        is_unlisted_dino_clone = (
                            (self.soft_prior is not None)
                            and (not sw["in_prior"])
                            and ss["in_prior"]
                            and confusable
                            and (
                                (cooc == 0 and c_dino >= 0.52 and c_phi >= 0.15)
                                or (cooc == 1 and sw["n"] <= 4 and c_dino >= 0.58 and c_phi >= 0.25)
                            )
                        )
                        sim_rank = max(c_phi, c_dino) if is_unlisted_dino_clone else c_phi
                        if (is_strong_clone or is_weak_clone or is_unlisted_dino_clone) and sim_rank > best_sim:
                            best_sim = sim_rank
                            best_parent = strong

                    if best_parent is not None:
                        # Merge non-conflicting anchors from `weak` into `best_parent` and drop `weak`
                        occ_p = [
                            (seg_by_id_loc[sid_p].first, seg_by_id_loc[sid_p].last)
                            for sid_p, _ in pruned_anchors[best_parent]
                            if sid_p in seg_by_id_loc
                        ]
                        for sid_w, tp_w in pruned_anchors[weak]:
                            sgw = seg_by_id_loc.get(sid_w)
                            if sgw is None:
                                continue
                            if any(sgw.first <= o1 and o0 <= sgw.last for o0, o1 in occ_p):
                                continue
                            occ_p.append((sgw.first, sgw.last))
                            pruned_anchors[best_parent].append((sid_w, float(tp_w) * 0.75))
                        pruned_anchors.pop(weak, None)
                        roster.discard(weak)
                        # Record alias mapping (resolving transitive chains cleanly)
                        self.alias_map[weak] = best_parent
                        for ak, av in list(self.alias_map.items()):
                            if av == weak:
                                self.alias_map[ak] = best_parent
                        merged_any = True
                        break

        # Apply NBA 15-player active roster cap AFTER phantom alias/clone merging has freed slots
        if len(roster) > MAX_ACTIVE_ROSTER:
            keep_order = sorted(
                roster,
                key=lambda n: (
                    rank_key_by_num.get(n, (0.0, 0, 0))[0] + 0.10 * len(pruned_anchors.get(n, ())),
                    rank_key_by_num.get(n, (0.0, 0, 0))[1],
                    rank_key_by_num.get(n, (0.0, 0, 0))[2],
                ),
                reverse=True,
            )
            roster = set(keep_order[:MAX_ACTIVE_ROSTER])
            pruned_anchors = {n: v for n, v in pruned_anchors.items() if n in roster}

        self.active_roster = roster
        self.anchor_counts = {num: len(v) for num, v in pruned_anchors.items()}
        return roster, pruned_anchors

    def _fit_from_samples(
        self,
        samples_by_num: dict[str, list[tuple[int, float]]],
        feat_bundle: dict[str, Any],
        all_tm_sids: list[int],
    ) -> None:
        """Fit closed-form Shrinkage Multi-Class Ridge + whitened cosine prototypes (< 5 ms)."""
        phi_map = feat_bundle.get("phi", {})
        dino_c = feat_bundle.get("dino_centered", {})
        torso_c = feat_bundle.get("torso_centered", {})
        heights = feat_bundle.get("heights", {})

        valid_classes = sorted(
            [num for num, items in samples_by_num.items() if any(sid in phi_map for sid, _ in items)],
            key=lambda x: int(x) if x != "00" else 100,
        )
        self.classes = valid_classes
        self.class_to_idx = {c: i for i, c in enumerate(valid_classes)}
        self.proto_dino = {}
        self.proto_torso = {}
        self.proto_height = {}
        self.ridge_W = None
        self.proto_phi = None

        c_cnt = len(valid_classes)
        if c_cnt == 0:
            return

        # Build sample matrices and per-class prototypes
        X_rows: list[np.ndarray] = []
        W_rows: list[float] = []
        Y_rows: list[np.ndarray] = []
        proto_rows: list[np.ndarray] = []
        d_feat = len(next(iter(phi_map[sid] for num in valid_classes for sid, _ in samples_by_num[num] if sid in phi_map)))

        for ci, num in enumerate(valid_classes):
            p_acc = np.zeros(d_feat, dtype=np.float64)
            p_w = 0.0
            d_acc: np.ndarray | None = None
            t_acc: np.ndarray | None = None
            h_vals: list[float] = []
            h_ws: list[float] = []
            for sid, wt in samples_by_num[num]:
                w = max(0.05, float(wt))
                if sid in phi_map:
                    v = phi_map[sid].astype(np.float64)
                    X_rows.append(v)
                    W_rows.append(w)
                    y = np.zeros(c_cnt, dtype=np.float64)
                    y[ci] = 1.0
                    Y_rows.append(y)
                    p_acc += w * v
                    p_w += w
                if sid in dino_c:
                    dv = dino_c[sid].astype(np.float64) * w
                    d_acc = dv if d_acc is None else (d_acc + dv)
                if sid in torso_c:
                    tv = torso_c[sid].astype(np.float64) * w
                    t_acc = tv if t_acc is None else (t_acc + tv)
                if sid in heights and heights[sid][1]:
                    h_vals.append(float(heights[sid][0]))
                    h_ws.append(w)
            proto_rows.append(_l2_normalize(p_acc / max(p_w, 1e-8)))
            if d_acc is not None:
                self.proto_dino[num] = _l2_normalize(d_acc)
            if t_acc is not None:
                self.proto_torso[num] = _l2_normalize(t_acc)
            if h_vals:
                self.proto_height[num] = float(np.average(h_vals, weights=h_ws))

        self.proto_phi = np.stack(proto_rows, axis=0).astype(np.float32)

        if c_cnt >= 2 and len(X_rows) >= c_cnt:
            X = np.stack(X_rows, axis=0)  # (N, D)
            Y = np.stack(Y_rows, axis=0)  # (N, C)
            sw = np.sqrt(np.array(W_rows, dtype=np.float64))[:, None]
            # Append unpenalized bias column
            X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
            Xw = X_aug * sw
            Yw = Y * sw
            A = Xw.T @ Xw
            tr = float(np.trace(A[:-1, :-1]))
            lam = max(1.2, 0.25 * tr / max(1, d_feat))
            reg = np.eye(d_feat + 1, dtype=np.float64) * lam
            reg[-1, -1] = 1e-4  # tiny bias stabilization
            self.ridge_W = np.linalg.solve(A + reg, Xw.T @ Yw).astype(np.float32)

        # Calibrate score dispersion across all team segments so softmax temperature is scale-invariant
        all_raw: list[np.ndarray] = []
        for sid in all_tm_sids:
            rs = self._raw_scores_vec(sid, feat_bundle)
            if rs is not None:
                all_raw.append(rs)
        if all_raw:
            mat = np.stack(all_raw, axis=0)
            self.score_sigma = float(np.clip(np.std(mat), 0.16, 0.65))
        else:
            self.score_sigma = 0.25

    def _raw_scores_vec(self, seg_id: int, feat_bundle: dict[str, Any]) -> np.ndarray | None:
        """Compute unnormalized multi-cue specialist score vector of length C for `seg_id`."""
        if not self.classes or self.proto_phi is None:
            return None
        phi = feat_bundle.get("phi", {}).get(seg_id)
        if phi is None:
            return None

        c_cnt = len(self.classes)
        s_proto = (self.proto_phi @ phi).astype(np.float64)  # (C,)

        if self.ridge_W is not None:
            x_aug = np.append(phi, np.float32(1.0))
            s_ridge = (x_aug @ self.ridge_W).astype(np.float64)
        else:
            s_ridge = s_proto.copy()

        # Band-weighted centered DINOv2 cosine calibrated by team empirical Z-score
        s_dino_z = np.zeros(c_cnt, dtype=np.float64)
        dv = feat_bundle.get("dino_centered", {}).get(seg_id)
        if dv is not None:
            mu_p, sd_p = feat_bundle.get("dino_pair_stats", {}).get(self.team_id, (0.0, 0.12))
            for ci, num in enumerate(self.classes):
                pd = self.proto_dino.get(num)
                if pd is not None:
                    z = (float(np.dot(dv, pd)) - mu_p) / max(sd_p, 0.04)
                    s_dino_z[ci] = float(np.clip(z * 0.22, -0.45, 0.75))

        # Clean torso structural font similarity
        s_torso = np.zeros(c_cnt, dtype=np.float64)
        tv = feat_bundle.get("torso_centered", {}).get(seg_id)
        if tv is not None:
            for ci, num in enumerate(self.classes):
                pt = self.proto_torso.get(num)
                if pt is not None:
                    s_torso[ci] = float(np.dot(tv, pt))

        # Soft 3D standing height mismatch penalty (when both heights valid and >= 1.72 m)
        h_pen = np.zeros(c_cnt, dtype=np.float64)
        h_seg, h_ok = feat_bundle.get("heights", {}).get(seg_id, (2.00, False))
        if h_ok and h_seg >= 1.72:
            for ci, num in enumerate(self.classes):
                hp = self.proto_height.get(num)
                if hp is not None and hp >= 1.72:
                    h_pen[ci] = min(0.32, max(0.0, abs(h_seg - hp) - 0.15) * 1.25)

        raw = 0.45 * s_ridge + 0.35 * s_proto + 0.22 * s_dino_z + 0.14 * s_torso - h_pen
        return raw

    def predict_probs(self, seg_id: int, feat_bundle: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
        """Predict temperature-calibrated specialist probabilities and raw scores for `seg_id`.

        Returns:
          (prob_by_num, raw_score_by_num). Both empty dicts if no features or no fitted classes.
        """
        raw = self._raw_scores_vec(seg_id, feat_bundle)
        if raw is None:
            return {}, {}
        if len(self.classes) == 1:
            sc = float(raw[0])
            p = 1.0 / (1.0 + math.exp(-np.clip((sc - 0.20) / 0.12, -20.0, 20.0)))
            return {self.classes[0]: float(p)}, {self.classes[0]: sc}
        temp = max(0.10, 0.42 * self.score_sigma)
        probs = _softmax(raw, temp=temp)
        return (
            {num: float(probs[i]) for i, num in enumerate(self.classes)},
            {num: float(raw[i]) for i, num in enumerate(self.classes)},
        )

    def fit_em(
        self,
        segments: list[Segment],
        probs_by_seg: dict[int, np.ndarray],
        ocr_by_seg: dict[int, dict[str, Any]],
        feat_bundle: dict[str, Any],
        n_shots: int,
        fps: float = 60.0,
        n_rounds: int = 2,
    ) -> dict[str, Any]:
        """Discover active roster, fit initial specialist, and run 2-round self-training EM.

        Enforces strict same-frame mutual exclusion during pseudo-label promotion so two
        overlapping segments never corrupt the same player prototype.
        """
        t0 = time.perf_counter()
        tm_segs = [s for s in segments if s.team == self.team_id]
        all_tm_sids = [s.seg_id for s in tm_segs]
        roster, base_anchors = self.discover_roster_and_anchors(
            segments=segments,
            probs_by_seg=probs_by_seg,
            ocr_by_seg=ocr_by_seg,
            feat_bundle=feat_bundle,
            n_shots=n_shots,
            fps=fps,
        )
        if not roster:
            return {"roster": [], "anchors": 0, "em_promoted": 0, "elapsed_s": 0.0}

        # Round 0: fit on clean OCR/CNN anchors
        base_samples: dict[str, list[tuple[int, float]]] = {
            num: [(sid, max(0.4, float(tp))) for sid, tp in a_list]
            for num, a_list in base_anchors.items()
        }
        anchor_sids = {sid for a_list in base_anchors.values() for sid, _ in a_list}
        self._fit_from_samples(base_samples, feat_bundle, all_tm_sids)

        # 2-round EM self-training with strict same-frame mutual exclusion
        phi_map = feat_bundle.get("phi", {})
        em_promoted_total = 0
        for rnd in range(n_rounds):
            if len(self.classes) < 2:
                break
            prob_thr = 0.56 if rnd == 0 else 0.50
            margin_thr = 0.16 if rnd == 0 else 0.12
            promo_w = 0.45 if rnd == 0 else 0.55

            # Gather candidate promotions per (num)
            cands_by_num: dict[str, list[tuple[Segment, float, float]]] = defaultdict(list)
            for seg in tm_segs:
                sid = seg.seg_id
                if sid in anchor_sids or sid not in phi_map:
                    continue
                p_spec, raw_sc = self.predict_probs(sid, feat_bundle)
                if not p_spec:
                    continue
                ranked = sorted(p_spec.items(), key=lambda x: x[1], reverse=True)
                best_num, best_ps = ranked[0]
                sec_ps = ranked[1][1] if len(ranked) > 1 else 0.0

                # Check OCR/CNN compatibility (veto strong contradiction, including raw crisp 2-digit PP-OCRv3)
                p_ocr = probs_by_seg.get(sid)
                ocr_boost = 0.0
                p_best_ocr = 0.0
                if p_ocr is not None:
                    li = LABEL_TO_IDX.get(best_num)
                    if li is not None:
                        p_best_ocr = float(p_ocr[li])
                raw_2d_em = _strong_raw_2d_ocr(ocr_by_seg.get(sid))
                if raw_2d_em is not None:
                    raw_2d_canon_em = self.alias_map.get(raw_2d_em[0], raw_2d_em[0])
                    if raw_2d_canon_em != best_num and p_best_ocr < 0.12:
                        continue
                if p_ocr is not None:
                    bi = 1 + int(np.argmax(p_ocr[1:]))
                    top_em_raw = LABELS[bi]
                    top_em_canon = self.alias_map.get(top_em_raw, top_em_raw)
                    if float(p_ocr[bi]) >= 0.70 and float(p_ocr[0]) <= 0.35 and top_em_canon != best_num:
                        continue
                    if (
                        top_em_canon != best_num
                        and top_em_canon not in self.active_roster
                        and float(p_ocr[0]) <= 0.25
                        and p_best_ocr < 0.12
                        and self.soft_prior is not None
                        and top_em_raw in self.soft_prior
                        and float(p_ocr[bi]) >= 0.55
                    ):
                        continue
                    ocr_boost = 0.25 * p_best_ocr

                eff_p = min(0.99, best_ps + ocr_boost)
                if eff_p >= prob_thr and (best_ps - sec_ps) >= margin_thr and raw_sc.get(best_num, -1.0) >= 0.18:
                    cands_by_num[best_num].append((seg, eff_p, promo_w * eff_p))

            # Merge base anchors + conflict-free promotions (strict same-frame mutual exclusion)
            round_samples: dict[str, list[tuple[int, float]]] = {
                num: list(items) for num, items in base_samples.items()
            }
            seg_by_id = {s.seg_id: s for s in tm_segs}
            promoted_this_round = 0
            for num, cands in cands_by_num.items():
                occupied = [
                    (seg_by_id[sid].first, seg_by_id[sid].last)
                    for sid, _ in round_samples.get(num, [])
                    if sid in seg_by_id
                ]
                cands.sort(key=lambda x: x[1], reverse=True)
                for seg, _, wt in cands:
                    if any(seg.first <= o1 and o0 <= seg.last for o0, o1 in occupied):
                        continue
                    occupied.append((seg.first, seg.last))
                    round_samples.setdefault(num, []).append((seg.seg_id, wt))
                    promoted_this_round += 1

            em_promoted_total = promoted_this_round
            self._fit_from_samples(round_samples, feat_bundle, all_tm_sids)

        self.em_promoted = em_promoted_total
        elapsed = time.perf_counter() - t0
        sorted_r = sorted(self.active_roster, key=lambda x: int(x) if x != "00" else 100)
        print(
            f"[Pass C v4 Specialist] {self.team_code} roster ({len(sorted_r)}): {sorted_r} | "
            f"anchors={len(anchor_sids)}, em_promoted={em_promoted_total}, prior={self.roster_prior_mode} "
            f"({elapsed:.2f}s)",
            flush=True,
        )
        return {
            "roster": sorted_r,
            "anchors": len(anchor_sids),
            "em_promoted": em_promoted_total,
            "elapsed_s": elapsed,
        }
