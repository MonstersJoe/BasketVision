"""Single-source halftime `q3StartFrame` changepoint and compliant NBA period/OT detection."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .config import COURT_L, COURT_W


def compute_attack_direction_votes(
    on_court_tracks: dict[int, list[tuple[Any, ...]]],
    fps: float,
    court_l: float = COURT_L,
    court_w: float = COURT_W,
    rim_to_baseline: float = 1.60,
    margin_m: float = 0.65,
    sample_hz: float = 4.0,
) -> list[tuple[int, float, float, float, float]]:
    """Compute chronological attack-direction votes `(fi, lA, lB, rA, rB)` from Pass B `on_court_tracks`.

    Mirrors `TacticalAnalyzer.cpp::accumulateDirVote`: in half-court offense (`centroid_x < 0.42*L`
    or `> 0.58*L`), the defending team packs closer to the rim while the attacking team spaces farther
    out (`fd_attack > fd_defend + margin_m`).

    Inputs:
      on_court_tracks: `{frame_idx: list[track_tuple]}` with court coords `t[7..8]` (m) and team `t[10]` in `{1, 2}`.
      fps: video frame rate in Hz.
      court_l, court_w, rim_to_baseline: NBA court dimensions in meters.
      margin_m: minimum mean frontcourt hoop-distance separation (meters) to cast a vote.
      sample_hz: target temporal sampling frequency (Hz) for FPS-invariant vote density.
    Returns:
      Chronological list of `(frame_idx, lA, lB, rA, rB)` tuples where `lA+rB` votes for State +1
      (`Team A attacks Left, Team B attacks Right`) and `lB+rA` votes for State -1.
    """
    frames = sorted(int(fi) for fi in on_court_tracks.keys())
    if not frames:
        return []
    fps_eff = max(float(fps), 1.0)
    step_f = max(1, int(round(fps_eff / max(sample_hz, 0.5)))) if len(frames) > 2000 else 1

    left_hoop_x = float(rim_to_baseline)
    right_hoop_x = float(court_l - rim_to_baseline)
    mid_y = 0.5 * float(court_w)
    left_cent_thr = 0.42 * float(court_l)
    right_cent_thr = 0.58 * float(court_l)
    left_front_max = 0.55 * float(court_l)
    right_front_min = 0.45 * float(court_l)

    votes: list[tuple[int, float, float, float, float]] = []
    last_sampled = -10**9
    for fi in frames:
        if fi - last_sampled < step_f:
            continue
        tlist = on_court_tracks.get(fi)
        if not tlist:
            continue
        cxs_all: list[float] = []
        a_pts: list[tuple[float, float]] = []
        b_pts: list[tuple[float, float]] = []
        for rec in tlist:
            tm = int(rec[10])
            if tm not in (1, 2):
                continue
            cx, cy = float(rec[7]), float(rec[8])
            if not (math.isfinite(cx) and math.isfinite(cy)):
                continue
            cxs_all.append(cx)
            if tm == 1:
                a_pts.append((cx, cy))
            else:
                b_pts.append((cx, cy))
        if len(a_pts) < 2 or len(b_pts) < 2:
            continue
        last_sampled = fi
        cent_x = float(np.mean(cxs_all))
        lA = lB = rA = rB = 0.0
        if cent_x < left_cent_thr:
            fa = [math.hypot(cx - left_hoop_x, cy - mid_y) for cx, cy in a_pts if cx <= left_front_max]
            fb = [math.hypot(cx - left_hoop_x, cy - mid_y) for cx, cy in b_pts if cx <= left_front_max]
            if len(fa) >= 2 and len(fb) >= 2:
                da, db = float(np.mean(fa)), float(np.mean(fb))
                if da > db + margin_m:
                    lA = 1.0
                elif db > da + margin_m:
                    lB = 1.0
        elif cent_x > right_cent_thr:
            fa = [math.hypot(cx - right_hoop_x, cy - mid_y) for cx, cy in a_pts if cx >= right_front_min]
            fb = [math.hypot(cx - right_hoop_x, cy - mid_y) for cx, cy in b_pts if cx >= right_front_min]
            if len(fa) >= 2 and len(fb) >= 2:
                da, db = float(np.mean(fa)), float(np.mean(fb))
                if da > db + margin_m:
                    rA = 1.0
                elif db > da + margin_m:
                    rB = 1.0
        if (lA + lB + rA + rB) > 0.0:
            votes.append((fi, lA, lB, rA, rB))
    return votes


def detect_halftime_q3_start_frame(
    on_court_tracks: dict[int, list[tuple[Any, ...]]],
    shots: Sequence[Sequence[int]],
    total_frames: int,
    fps: float,
    trusted_mask: np.ndarray | None = None,
    min_live_sec: float = 360.0,
    min_half_frac: float = 0.15,
    min_half_purity: float = 0.65,
    min_acc_gain: float = 0.12,
    min_glr: float = 16.0,
    sample_hz: float = 4.0,
) -> tuple[int, dict[str, Any]]:
    """Null-hypothesis-gated single-changepoint attack-direction detector for halftime `q3StartFrame`.

    Compares Null Hypothesis H0 ("no basket swap across the clip") against Alternative Hypothesis H1
    ("exact single opposite-polarity halftime swap at frame k"). Guarantees:
      - Single-quarter / single-half / short clips (where H0 fits as well as H1 or live play < `min_live_sec`)
        return `q3StartFrame = -1`.
      - Full / condensed full / OT games with a statistically strong single direction reversal return
        the exact halftime frame (snapped to the largest inter-shot break inside the optimal plateau).
      - Per official NBA rules, OT periods do NOT reverse baskets, so OT games still have exactly 1 swap!

    Inputs:
      on_court_tracks: `{frame_idx: list[track_tuple]}` from Pass B.
      shots: list of `[start_frame, end_frame]` broadcast shot intervals.
      total_frames: total clip frame count.
      fps: frame rate in Hz.
      trusted_mask: optional bool array of calibrated frames (length `total_frames`).
      min_live_sec: minimum live play duration (seconds) required to consider a halftime swap.
      min_half_frac: minimum fraction of votes on each side of the changepoint.
      min_half_purity: minimum directional purity in BOTH halves (`>= 0.65`).
      min_acc_gain: minimum accuracy improvement `acc_H1 - acc_H0` over the no-swap null hypothesis.
      min_glr: minimum 1 Hz-normalized binomial generalized likelihood ratio `2*(LL1 - LL0)`.
      sample_hz: vote sampling frequency (Hz).
    Returns:
      `(q3_start_frame, diagnostics_dict)` where `q3_start_frame == -1` if H0 is retained.
    """
    fps_eff = max(float(fps), 1.0)
    if trusted_mask is not None and len(trusted_mask) > 0:
        live_frames = int(np.sum(trusted_mask))
    elif shots:
        live_frames = sum(max(0, int(e) - int(s) + 1) for s, e in shots)
    else:
        live_frames = len(on_court_tracks)
    live_sec = float(live_frames) / fps_eff

    diag: dict[str, Any] = {
        "live_sec": round(live_sec, 2),
        "n_votes": 0,
        "acc_h0": 0.0,
        "acc_h1": 0.0,
        "h1_purity": 0.0,
        "h2_purity": 0.0,
        "glr_eff": 0.0,
        "reason": "",
    }
    if live_sec < float(min_live_sec):
        diag["reason"] = f"live_sec_short({live_sec:.1f}s<{min_live_sec:.0f}s)"
        return -1, diag

    votes = compute_attack_direction_votes(on_court_tracks, fps=fps_eff, sample_hz=sample_hz)
    m = len(votes)
    diag["n_votes"] = m
    if m < 20:
        diag["reason"] = f"too_few_votes({m})"
        return -1, diag

    fis = np.array([v[0] for v in votes], dtype=np.int64)
    lA = np.array([v[1] for v in votes], dtype=np.float64)
    lB = np.array([v[2] for v in votes], dtype=np.float64)
    rA = np.array([v[3] for v in votes], dtype=np.float64)
    rB = np.array([v[4] for v in votes], dtype=np.float64)

    # Prefix sums for O(M) single-changepoint scan
    pLA = np.concatenate(([0.0], np.cumsum(lA)))
    pLB = np.concatenate(([0.0], np.cumsum(lB)))
    pRA = np.concatenate(([0.0], np.cumsum(rA)))
    pRB = np.concatenate(([0.0], np.cumsum(rB)))

    p_pos = pLA + pRB  # State +1: Team A attacks Left, Team B attacks Right
    p_neg = pLB + pRA  # State -1: Team A attacks Right, Team B attacks Left
    S_pos = float(p_pos[m])
    S_neg = float(p_neg[m])
    N_tot = S_pos + S_neg
    if N_tot < 20.0:
        diag["reason"] = f"low_total_votes({N_tot:.1f})"
        return -1, diag

    # Normalize effective independent sample count to exact distinct-second occupancy (<= 1 vote/sec;
    # immune to commercial/timeout gaps inflating wall-clock span and immune to 60fps over-sampling)
    eff_scale = max(0.01, min(1.0, float(len({int(f // fps_eff) for f in fis})) / float(max(1, m))))
    diag["eff_scale"] = round(eff_scale, 4)

    C0 = max(S_pos, S_neg)
    acc0 = C0 / N_tot
    diag["acc_h0"] = round(acc0, 4)

    min_k = max(5, int(math.ceil(float(min_half_frac) * m)))
    max_k = min(m - 5, int(math.floor((1.0 - float(min_half_frac)) * m)))
    if max_k <= min_k:
        diag["reason"] = "insufficient_scan_window"
        return -1, diag

    ks = np.arange(min_k, max_k + 1)
    pos1 = p_pos[ks]
    neg1 = p_neg[ks]
    pos2 = S_pos - pos1
    neg2 = S_neg - neg1

    # Option A (+1 -> -1): pos1 + neg2; Option B (-1 -> +1): neg1 + pos2
    c_a = pos1 + neg2
    c_b = neg1 + pos2
    c_best_arr = np.maximum(c_a, c_b)
    opt_a_wins = c_a >= c_b

    best_rel = int(np.argmax(c_best_arr))
    best_k = int(ks[best_rel])
    C1 = float(c_best_arr[best_rel])
    acc1 = C1 / N_tot
    use_opt_a = bool(opt_a_wins[best_rel])

    n1 = float(pos1[best_rel] + neg1[best_rel])
    n2 = float(pos2[best_rel] + neg2[best_rel])
    h1_pur = float((pos1[best_rel] if use_opt_a else neg1[best_rel]) / max(1.0, n1))
    h2_pur = float((neg2[best_rel] if use_opt_a else pos2[best_rel]) / max(1.0, n2))

    # Effective binomial GLR: 2 * (LL_H1 - LL_H0)
    def _binom_ll(k_succ: float, n_obs: float) -> float:
        p = float(np.clip(k_succ / max(1e-9, n_obs), 1e-6, 1.0 - 1e-6))
        return k_succ * math.log(p) + (n_obs - k_succ) * math.log(1.0 - p)

    glr_eff = 2.0 * (_binom_ll(C1 * eff_scale, N_tot * eff_scale) - _binom_ll(C0 * eff_scale, N_tot * eff_scale))
    diag.update({
        "acc_h1": round(acc1, 4),
        "h1_purity": round(h1_pur, 4),
        "h2_purity": round(h2_pur, 4),
        "glr_eff": round(glr_eff, 2),
        "eff_n1": round(n1 * eff_scale, 1),
        "eff_n2": round(n2 * eff_scale, 1),
    })

    # Null-hypothesis rejection gates
    if (n1 * eff_scale) < 12.0 or (n2 * eff_scale) < 12.0:
        diag["reason"] = "insufficient_half_votes"
        return -1, diag
    if h1_pur < float(min_half_purity) or h2_pur < float(min_half_purity):
        diag["reason"] = f"weak_half_purity({h1_pur:.2f},{h2_pur:.2f})"
        return -1, diag
    if (acc1 - acc0) < float(min_acc_gain):
        diag["reason"] = f"null_hypothesis_retained(acc1-acc0={acc1-acc0:+.3f}<{min_acc_gain:.2f})"
        return -1, diag
    if glr_eff < float(min_glr):
        diag["reason"] = f"low_glr({glr_eff:.1f}<{min_glr:.1f})"
        return -1, diag

    # Anti-symmetry guard on each half (matches TacticalAnalyzer.cpp:234-242)
    for lo_i, hi_i in ((0, best_k), (best_k, m)):
        la_h = float(pLA[hi_i] - pLA[lo_i])
        lb_h = float(pLB[hi_i] - pLB[lo_i])
        ra_h = float(pRA[hi_i] - pRA[lo_i])
        rb_h = float(pRB[hi_i] - pRB[lo_i])
        lt, rt = la_h + lb_h, ra_h + rb_h
        if lt * eff_scale >= 10.0 and rt * eff_scale >= 10.0:
            l_pref = 1 if la_h > lb_h else 2
            r_pref = 1 if ra_h > rb_h else 2
            l_conf = max(la_h, lb_h) / lt
            r_conf = max(ra_h, rb_h) / rt
            if l_pref == r_pref and min(l_conf, r_conf) > 0.72:
                diag["reason"] = "anti_symmetry_guard"
                return -1, diag

    # Snap exact halftime q3StartFrame to the largest inter-shot break inside the optimal plateau
    plateau_thr = C1 - max(1.5, 0.015 * N_tot)
    plat_idxs = ks[c_best_arr >= plateau_thr]
    f_lo = int(fis[max(0, int(plat_idxs[0]) - 1)])
    f_hi = int(fis[min(m - 1, int(plat_idxs[-1]))])
    f_raw = int(fis[best_k])

    q3_frame = f_raw
    if shots and len(shots) >= 2:
        shots_s = sorted((int(s), int(e)) for s, e in shots)
        best_gap = -1
        best_start: int | None = None
        for idx_s in range(len(shots_s) - 1):
            g_end = shots_s[idx_s][1]
            g_next = shots_s[idx_s + 1][0]
            # Break straddles or lies inside the optimal changepoint plateau
            if g_next >= f_lo and g_end <= f_hi and g_next > g_end:
                gap_len = g_next - g_end
                if gap_len > best_gap:
                    best_gap = gap_len
                    best_start = g_next
        if best_start is not None:
            q3_frame = int(best_start)

    q3_frame = max(1, min(max(1, int(total_frames) - 1), int(q3_frame)))
    diag["reason"] = "halftime_swap_detected"
    diag["q3StartFrame"] = q3_frame
    return q3_frame, diag


def detect_quarters_and_ot(
    total_frames: int,
    fps: float,
    shots: Sequence[Sequence[int]] | None,
    trusted_mask: np.ndarray | None = None,
    q3_start_frame: int = -1,
) -> list[dict[str, Any]]:
    """Build compliant NBA period labels (`CLIP` / `Q1..Q4` / `OT1` / `OT2`) from P3 live play & breaks.

    Follows official NBA rules: baskets swap ONLY at halftime (`q3_start_frame`), NEVER between
    Q4 -> OT1 or OT1 -> OT2. Uses P3-cleaned `live_minutes` (relative to first-half `t_half`,
    where regulation ends near `~2 * t_half` and each 5-min OT adds `~(5/24) * t_half`) plus
    post-halftime major inter-shot break gaps, avoiding false OT triggers on commercial-heavy
    100-150 min broadcast 4-quarter games.

    Inputs:
      total_frames: total clip frame count.
      fps: video frame rate in Hz.
      shots: list of `[start_frame, end_frame]` inclusive broadcast shot intervals.
      trusted_mask: optional bool array of P3-calibrated frames (length `total_frames`).
      q3_start_frame: validated halftime frame (`> 0`) or `-1` when no halftime swap exists.
    Returns:
      Contiguous list of `{"name": str, "startFrame": int, "endFrame": int}` covering `[0..total_frames-1]`.
    """
    tf = max(1, int(total_frames))
    fps_eff = max(float(fps), 1.0)
    dur_min = float(tf) / fps_eff / 60.0
    shots_s = sorted(
        (max(0, min(tf - 1, int(s))), max(0, min(tf - 1, int(e))))
        for s, e in (shots or [])
        if int(e) >= int(s)
    )

    def _shot_live_frames(s0: int, e0: int) -> int:
        if trusted_mask is not None and len(trusted_mask) > 0:
            hi = min(len(trusted_mask), e0 + 1)
            lo = max(0, s0)
            return int(np.sum(trusted_mask[lo:hi])) if hi > lo else 0
        return max(0, e0 - s0 + 1)

    def _best_break_in_live_window(
        sub_shots: list[tuple[int, int]],
        live_counts: list[int],
        lo_frac: float,
        hi_frac: float,
        default_frac: float = 0.50,
    ) -> tuple[int, float]:
        """Find largest inter-shot break whose cumulative live fraction falls in `[lo_frac, hi_frac]`."""
        tot_live = sum(live_counts)
        if len(sub_shots) < 2 or tot_live <= 0:
            if not sub_shots:
                return tf // 2, 0.0
            s_min, s_max = sub_shots[0][0], sub_shots[-1][1]
            return int(s_min + default_frac * (s_max - s_min)), 0.0

        cum = 0
        best_gap = -1
        best_frame: int | None = None
        fallback_frame = sub_shots[len(sub_shots) // 2][0]
        fallback_diff = 1e9
        for i in range(len(sub_shots) - 1):
            cum += live_counts[i]
            frac = cum / float(tot_live)
            gap_f = sub_shots[i + 1][0] - sub_shots[i][1]
            split_f = int(sub_shots[i + 1][0])
            if abs(frac - default_frac) < fallback_diff:
                fallback_diff = abs(frac - default_frac)
                fallback_frame = split_f
            if lo_frac <= frac <= hi_frac and gap_f > best_gap:
                best_gap = gap_f
                best_frame = split_f
        if best_frame is not None and best_gap > 0:
            return int(best_frame), float(best_gap) / fps_eff
        return int(fallback_frame), 0.0

    # Case 1: No halftime swap (single quarter / single half / short clip)
    if q3_start_frame <= 0 or q3_start_frame >= tf - 1 or len(shots_s) < 4:
        live_tot_min = sum(_shot_live_frames(s, e) for s, e in shots_s) / fps_eff / 60.0 if shots_s else 0.0
        if live_tot_min >= 18.0 and len(shots_s) >= 12:
            counts = [_shot_live_frames(s, e) for s, e in shots_s]
            q2_f, q12_gap_s = _best_break_in_live_window(shots_s, counts, 0.35, 0.65, 0.50)
            if 1 <= q2_f < tf - 1 and q12_gap_s >= 15.0:
                return [
                    {"name": "Q1", "startFrame": 0, "endFrame": q2_f - 1},
                    {"name": "Q2", "startFrame": q2_f, "endFrame": tf - 1},
                ]
        name = "Q1" if dur_min >= 10.0 else "CLIP"
        return [{"name": name, "startFrame": 0, "endFrame": tf - 1}]

    # Case 2: Validated halftime swap at `q3_start_frame` -> Q1, Q2, Q3, Q4 (+ optional OT1, OT2)
    h1_shots = [(s, e) for s, e in shots_s if (s + e) // 2 < q3_start_frame]
    h2_shots = [(s, e) for s, e in shots_s if (s + e) // 2 >= q3_start_frame]
    h1_live = [_shot_live_frames(s, e) for s, e in h1_shots]
    h2_live = [_shot_live_frames(s, e) for s, e in h2_shots]

    t_half_min = sum(h1_live) / fps_eff / 60.0
    t_post_min = sum(h2_live) / fps_eff / 60.0

    q2_start, q12_gap_s = _best_break_in_live_window(h1_shots, h1_live, 0.35, 0.65, 0.50)
    q2_start = max(1, min(q3_start_frame - 1, q2_start))

    # Reference quarter break duration (for separating true period intermissions from brief dead balls)
    ref_break_s = max(20.0, q12_gap_s)
    min_ot_gap_s = max(20.0, min(75.0, 0.42 * ref_break_s))

    # Detect OT1 using P3 cleaned live_minutes relative to t_half (regulation H2 ~ 1.0 * t_half; +OT1 ~ 1.21 * t_half)
    ot1_start: int | None = None
    ot2_start: int | None = None
    if (
        t_half_min >= 8.0
        and len(h2_shots) >= 4
        and (t_post_min / max(t_half_min, 1e-6)) >= 1.14
        and (t_post_min - t_half_min) >= max(2.2, 0.14 * t_half_min)
    ):
        cum_m = 0.0
        best_ot1_score = -1.0
        for i in range(len(h2_shots) - 1):
            cum_m += h2_live[i] / fps_eff / 60.0
            rem_m = t_post_min - cum_m
            gap_s = float(h2_shots[i + 1][0] - h2_shots[i][1]) / fps_eff
            # Regulation ends near ~1.0 * t_half post-halftime (total ~2.0 * t_half)
            if (
                (0.86 * t_half_min <= cum_m <= 1.18 * t_half_min)
                and rem_m >= max(2.2, 0.14 * t_half_min)
                and gap_s >= min_ot_gap_s
            ):
                # Prefer major intermission closest to 1.0 * t_half
                proximity = 1.0 - min(1.0, abs(cum_m - t_half_min) / max(0.25 * t_half_min, 1.0))
                sc = gap_s * (0.65 + 0.35 * proximity)
                if sc > best_ot1_score:
                    best_ot1_score = sc
                    ot1_start = int(h2_shots[i + 1][0])

    if ot1_start is not None:
        reg_h2_shots = [(s, e) for s, e in h2_shots if (s + e) // 2 < ot1_start]
        reg_h2_live = [_shot_live_frames(s, e) for s, e in reg_h2_shots]
        q4_start, _ = _best_break_in_live_window(reg_h2_shots, reg_h2_live, 0.35, 0.65, 0.50)
        q4_start = max(q3_start_frame + 1, min(ot1_start - 1, q4_start))

        # Detect OT2 when post-OT1 live play >= ~2 OT periods (~0.34 * t_half) with a clear break
        ot_shots = [(s, e) for s, e in h2_shots if (s + e) // 2 >= ot1_start]
        ot_live = [_shot_live_frames(s, e) for s, e in ot_shots]
        tot_ot_min = sum(ot_live) / fps_eff / 60.0
        if len(ot_shots) >= 2 and tot_ot_min >= max(4.5, 0.34 * t_half_min):
            cum_ot = 0.0
            best_ot2_score = -1.0
            expected_ot1_m = (5.0 / 24.0) * t_half_min
            for i in range(len(ot_shots) - 1):
                cum_ot += ot_live[i] / fps_eff / 60.0
                rem_ot = tot_ot_min - cum_ot
                gap_s = float(ot_shots[i + 1][0] - ot_shots[i][1]) / fps_eff
                if (
                    (max(1.8, 0.13 * t_half_min) <= cum_ot <= max(8.5, 0.32 * t_half_min))
                    and rem_ot >= max(1.8, 0.13 * t_half_min)
                    and gap_s >= 0.75 * min_ot_gap_s
                ):
                    proximity = 1.0 - min(1.0, abs(cum_ot - expected_ot1_m) / max(0.15 * t_half_min, 1.0))
                    sc = gap_s * (0.65 + 0.35 * proximity)
                    if sc > best_ot2_score:
                        best_ot2_score = sc
                        ot2_start = int(ot_shots[i + 1][0])

        periods = [
            {"name": "Q1", "startFrame": 0, "endFrame": q2_start - 1},
            {"name": "Q2", "startFrame": q2_start, "endFrame": q3_start_frame - 1},
            {"name": "Q3", "startFrame": q3_start_frame, "endFrame": q4_start - 1},
            {"name": "Q4", "startFrame": q4_start, "endFrame": ot1_start - 1},
        ]
        if ot2_start is not None and ot1_start < ot2_start < tf - 1:
            periods.append({"name": "OT1", "startFrame": ot1_start, "endFrame": ot2_start - 1})
            periods.append({"name": "OT2", "startFrame": ot2_start, "endFrame": tf - 1})
        else:
            periods.append({"name": "OT1", "startFrame": ot1_start, "endFrame": tf - 1})
        return periods

    # Standard 4-quarter regulation game
    q4_start, _ = _best_break_in_live_window(h2_shots, h2_live, 0.35, 0.65, 0.50)
    q4_start = max(q3_start_frame + 1, min(tf - 1, q4_start))
    return [
        {"name": "Q1", "startFrame": 0, "endFrame": q2_start - 1},
        {"name": "Q2", "startFrame": q2_start, "endFrame": q3_start_frame - 1},
        {"name": "Q3", "startFrame": q3_start_frame, "endFrame": q4_start - 1},
        {"name": "Q4", "startFrame": q4_start, "endFrame": tf - 1},
    ]
