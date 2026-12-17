"""Stage 3: Calibrated multi-view jersey inference (v4 ONNX / v3 PyTorch) and PP-OCRv3 fusion."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

from .types import (
    DARK_TEAM_L_THRESHOLD,
    DINO_MEAN,
    DINO_STD,
    TOOLS_DIR,
    Segment,
    _l2_normalize,
)

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from jersey_v3_model import (  # noqa: E402
    ConvNeXtJerseyReaderV3Local,
    JERSEY_SIZE,
    LABELS,
    LABEL_TO_IDX,
    predict_probs,
    to_structural_v3,
)


def build_v4_onnx_tensor(rgb_list: list[np.ndarray], invert_luma: bool = False) -> np.ndarray:
    """Build [K, 6, 96, 96] float32 input matching the `jersey_reader_v4_t4.onnx` contract.

    Channels:
      - 0..2: ImageNet-normalized RGB ((rgb / 255.0 - mean) / std)
      - 3..5: to_structural_v3(rgb, size=96, invert_luma=invert_luma) in [-1, 1]
    """
    views: list[np.ndarray] = []
    for rgb in rgb_list:
        if rgb.shape[0] != JERSEY_SIZE or rgb.shape[1] != JERSEY_SIZE:
            im = cv2.resize(rgb, (JERSEY_SIZE, JERSEY_SIZE), interpolation=cv2.INTER_LINEAR)
        else:
            im = rgb
        rgb_f = (im.astype(np.float32) * (1.0 / 255.0) - DINO_MEAN[None, None, :]) / DINO_STD[None, None, :]
        rgb_ch = rgb_f.transpose(2, 0, 1)  # (3, 96, 96)
        str_ch = to_structural_v3(im, size=JERSEY_SIZE, invert_luma=invert_luma)  # (3, 96, 96)
        views.append(np.concatenate([rgb_ch, str_ch], axis=0))
    return np.stack(views, axis=0).astype(np.float32)


def extract_structural_torso_desc(torsos: list[np.ndarray]) -> np.ndarray | None:
    """Extract a 108-d spatial-pooled structural descriptor from up to 4 clean torso crops."""
    if not torsos:
        return None
    vecs: list[np.ndarray] = []
    for im in torsos[:4]:
        st = to_structural_v3(im, size=JERSEY_SIZE, invert_luma=False)  # (3, 96, 96)
        # Pool center digit region [12:84, 12:84] into 6x6x3 = 108-d vector
        cen = st[:, 12:84, 12:84].reshape(3, 6, 12, 6, 12).mean(axis=(2, 4)).reshape(-1)
        vecs.append(_l2_normalize(cen))
    return _l2_normalize(np.mean(vecs, axis=0)) if vecs else None


def calibrate_segment_probs(
    p_tta: np.ndarray,
    crop_metas: list[dict[str, Any]],
    is_precalibrated: bool = False,
) -> tuple[np.ndarray, float]:
    """Apply sharpness-, occlusion-, and TTA-consistency-aware uncertainty calibration.

    Prevents blurry/side-view crops from outputting fake 0.60+ confidence by shrinking
    unreliable probability mass into blank (index 0) and softening overconfident peaks.

    Inputs:
      p_tta: float array of shape (n_tta, 102) over jersey_v3_model.LABELS
      crop_metas: list of quality metadata dicts for the segment's selected torso crops
      is_precalibrated: True when probs come from a calibrated v4 ONNX legibility model
    Returns:
      (calibrated_probs [102,] float64 summing to 1.0, legibility_score in [0, 1]).
    """
    p_arr = np.asarray(p_tta, dtype=np.float64)
    if p_arr.ndim == 1:
        p_arr = p_arr[None, :]
    if is_precalibrated and p_arr.shape[0] >= 2:
        # Legibility-weighted TTA fusion: trusts well-framed crop/polarity passes while keeping blank bags blank
        w_tta = 0.25 + 0.75 * np.clip(1.0 - p_arr[:, 0], 0.0, 1.0)
        w_tta = w_tta / max(1e-12, float(w_tta.sum()))
        p_mean = np.sum(p_arr * w_tta[:, None], axis=0)
    else:
        p_mean = np.mean(p_arr, axis=0)
    p_mean = np.clip(p_mean, 0.0, 1.0)
    p_mean /= max(1e-12, float(p_mean.sum()))

    top_idx = 1 + int(np.argmax(p_mean[1:]))
    # TTA agreement across crop/polarity shifts
    if p_arr.shape[0] >= 2:
        per_pass_top = 1 + np.argmax(p_arr[:, 1:], axis=1)
        agree_frac = float(np.mean(per_pass_top == top_idx))
        # Soft probability agreement: ratio of min-to-max or mean prob on winning class
        p_win = p_arr[:, top_idx]
        prob_stab = float(np.median(p_win) / max(float(np.max(p_win)), 1e-6))
        tta_f = 0.55 + 0.45 * (0.60 * agree_frac + 0.40 * prob_stab)
    else:
        tta_f = 0.90

    if crop_metas:
        laps = sorted((float(m.get("lap_var", 0.0)) for m in crop_metas), reverse=True)
        grads = sorted((float(m.get("grad_energy", 0.0)) for m in crop_metas), reverse=True)
        top_lap = float(np.median(laps[:3]))
        top_grad = float(np.median(grads[:3]))
        n_clean = sum(1 for m in crop_metas if m.get("unoccluded", False) and not m.get("rejected", False))
        sharp_f = float(np.clip(0.32 + 0.68 * (math.log1p(max(0.0, top_lap)) / math.log1p(85.0)), 0.32, 1.0))
        grad_f = float(np.clip(0.40 + 0.60 * (top_grad / 44.0), 0.40, 1.0))
        clean_f = 1.0 if n_clean >= 3 else (0.88 if n_clean == 2 else (0.70 if n_clean == 1 else 0.42))
    else:
        sharp_f, grad_f, clean_f = 0.40, 0.45, 0.42

    if is_precalibrated:
        # v4 ONNX already has calibrated p_blank; apply only gentle guard when n_clean == 0
        cal_factor = float(np.clip(0.75 + 0.25 * (sharp_f * clean_f), 0.55, 1.0))
    else:
        cal_factor = float(np.clip(sharp_f * grad_f * clean_f * tta_f, 0.12, 1.0))

    p_digits = p_mean[1:].copy()
    d_sum = float(p_digits.sum())
    if d_sum <= 1e-9:
        out = np.zeros_like(p_mean)
        out[0] = 1.0
        return out, 0.0

    # Mild temperature softening when quality is low (suppresses sharp hallucinations)
    gamma = 0.72 + 0.28 * cal_factor
    p_soft = np.power(np.maximum(p_digits, 1e-12), gamma)
    p_soft /= max(1e-12, float(p_soft.sum()))

    target_digit_mass = d_sum * cal_factor
    out = np.zeros_like(p_mean)
    out[1:] = p_soft * target_digit_mass
    out[0] = max(0.0, 1.0 - float(out[1:].sum()))
    out /= max(1e-12, float(out.sum()))
    legibility = float(np.clip(1.0 - out[0], 0.0, 1.0))
    return out, legibility


def _strong_raw_2d_ocr(
    hits: dict[str, list[tuple[int, float]]] | None,
    min_hits: int = 2,
    min_conf: float = 0.90,
) -> tuple[str, int, int, float] | None:
    """Return `(jersey_str, n_hits, n_crops, max_conf)` for the dominant crisp 2-digit PP-OCRv3 read, or None."""
    if not hits:
        return None
    best: tuple[float, int, int, float, str] | None = None
    for onum, ents in hits.items():
        if len(onum) != 2 or not ents or onum not in LABEL_TO_IDX:
            continue
        n_h = len(ents)
        mc = max(float(c) for _, c in ents)
        if n_h >= min_hits and mc >= min_conf:
            n_crops = len({int(vi) for vi, _ in ents})
            sc = mc + 0.05 * min(n_h, 6) + 0.04 * min(n_crops, 4)
            if best is None or sc > best[0]:
                best = (sc, n_h, n_crops, mc, onum)
    if best is None:
        return None
    return best[4], best[1], best[2], best[3]


def fuse_ocr_into_probs(
    probs_by_seg: dict[int, np.ndarray],
    ocr_by_seg: dict[int, dict[str, list[tuple[int, float]]]],
) -> dict[int, np.ndarray]:
    """Conservatively fuse PP-OCRv3 numeric reads into calibrated CNN probabilities.

    Dampens and caps competing secondary noisy OCR strings whenever a dominant multi-hit
    crisp 2-digit OCR consensus exists so secondary noise cannot dilute the consensus
    probability below anchor admission thresholds.

    Inputs:
      probs_by_seg: {seg_id: float64[102]} calibrated CNN probability distributions
      ocr_by_seg: {seg_id: {jersey_str: [(crop_idx, conf), ...]}}
    Returns:
      New dict {seg_id: float64[102]} with boosted probability mass on verified OCR reads.
    """
    out = {sid: p.copy() for sid, p in probs_by_seg.items()}
    for sid, hits in ocr_by_seg.items():
        if sid not in out:
            continue
        p = out[sid]
        p_cnn = p.copy()
        cnn_top_idx = 1 + int(np.argmax(p_cnn[1:]))
        cnn_top_num = LABELS[cnn_top_idx]
        cnn_top_p = float(p_cnn[cnn_top_idx])

        cand_boosts: list[tuple[str, int, float, int, int, float]] = []
        any_strong = False
        for num, entries in hits.items():
            li = LABEL_TO_IDX.get(num)
            if li is None or not entries:
                continue
            confs = [float(c) for _, c in entries]
            n_crops = len({int(vi) for vi, _ in entries})
            n_h = len(confs)
            mc = max(confs)
            boost = 0.0
            if n_crops >= 2 and mc >= 0.78:
                boost = 0.52 if len(num) == 2 else 0.34
                any_strong = True
            elif n_h >= 2 and mc >= 0.80:
                boost = 0.42 if len(num) == 2 else 0.26
                any_strong = True
            elif n_h >= 1 and mc >= 0.88 and len(num) == 2:
                boost = 0.26
            if boost > 0.0:
                cand_boosts.append((num, li, boost, n_crops, n_h, mc))

        if not cand_boosts:
            continue

        # Detect dominant multi-hit crisp 2-digit OCR consensus
        dom_2d: tuple[str, int, float, int, int, float] | None = None
        dom_2d_sc = -1.0
        dom_2d_list: list[tuple[float, tuple[str, int, float, int, int, float]]] = []
        for item in cand_boosts:
            num, li, boost, n_crops, n_h, mc = item
            if len(num) == 2 and ((n_h >= 2 and mc >= 0.88) or (n_crops >= 2 and mc >= 0.85)):
                sc = mc + 0.05 * min(n_h, 6) + 0.06 * min(n_crops, 4)
                dom_2d_list.append((sc, item))
        if dom_2d_list:
            dom_2d_list.sort(key=lambda x: x[0], reverse=True)
            dom_2d_sc, dom_2d = dom_2d_list[0]

        if dom_2d is not None:
            d_num, d_li, d_boost, d_crops, d_nh, d_mc = dom_2d
            sec_raw: list[tuple[int, float]] = []
            for num, li, boost, n_crops, n_h, mc in cand_boosts:
                if num == d_num:
                    continue
                if len(num) == 1:
                    scale = 0.15 if num in d_num else 0.25
                else:
                    sc_cur = mc + 0.05 * min(n_h, 6) + 0.06 * min(n_crops, 4)
                    scale = 0.22 if (dom_2d_sc - sc_cur >= 0.06 or mc < d_mc - 0.04) else 0.45
                sec_raw.append((li, boost * scale))
            sec_sum = sum(b for _, b in sec_raw)
            sec_cap = 0.16
            cap_scale = (sec_cap / sec_sum) if sec_sum > sec_cap else 1.0
            for li, b in sec_raw:
                p[li] = min(0.99, float(p[li]) + b * cap_scale)

            p[d_li] = min(0.99, float(p[d_li]) + max(d_boost, 0.58 if d_crops >= 2 else 0.52))
            p[0] = float(p[0]) * 0.25
            p /= max(1e-12, float(p.sum()))

            # Keep multi-hit crisp 2-digit consensus above 0.58 when CNN agrees or is uncertain
            if cnn_top_num == d_num or cnn_top_p < 0.55:
                target_floor = 0.64 if (d_crops >= 2 and d_mc >= 0.90) else (0.62 if (d_nh >= 3 and d_mc >= 0.92) else 0.60)
                cur_val = float(p[d_li])
                if cur_val < target_floor:
                    rem_cur = max(1e-12, 1.0 - cur_val)
                    scale_other = (1.0 - target_floor) / rem_cur
                    p *= scale_other
                    p[d_li] = target_floor
                    p /= max(1e-12, float(p.sum()))
        else:
            for _, li, boost, _, _, _ in cand_boosts:
                p[li] = min(0.99, float(p[li]) + boost)
            if any_strong:
                # Independent multi-crop OCR proves jersey is legible; trim excess blank mass
                p[0] = float(p[0]) * 0.45
            p /= max(1e-12, float(p.sum()))
        out[sid] = p
    return out


def _run_ppocr_on_segments(
    ocr_onnx: Path | None,
    torsos_by_seg: dict[int, list[np.ndarray]],
    crop_meta_by_seg: dict[int, list[dict[str, Any]]],
    seg_by_id: dict[int, Segment],
    top_views_by_seg: dict[int, list[int]],
    dark_teams: set[int],
) -> dict[int, dict[str, list[tuple[int, float]]]]:
    """Run direct ONNX PP-OCRv3 on top legible clean torso crops per segment."""
    if ocr_onnx is None or not Path(ocr_onnx).is_file():
        print("[Pass C v4 OCR] PP-OCRv3 ONNX not found; skipping OCR fusion.", flush=True)
        return {}
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    sess = ort.InferenceSession(
        str(ocr_onnx),
        sess_options=opts,
        providers=[
            (
                "CUDAExecutionProvider",
                {
                    "gpu_mem_limit": int(1.5 * 1024**3),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
            "CPUExecutionProvider",
        ],
    )
    vocab = ["", *sess.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]
    inp_name = sess.get_inputs()[0].name
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    tasks: list[tuple[int, int, int, np.ndarray]] = []
    for sid, idxs in top_views_by_seg.items():
        clist = torsos_by_seg.get(sid, [])
        mlist = crop_meta_by_seg.get(sid, [])
        tm = seg_by_id[sid].team
        for vi in idxs:
            if 0 <= vi < len(clist):
                if vi < len(mlist):
                    if mlist[vi].get("rejected", False) or float(mlist[vi].get("lap_var", 0.0)) < 14.0:
                        continue
                tasks.append((sid, vi, tm, clist[vi]))

    t0 = time.perf_counter()
    ocr_by_seg: dict[int, dict[str, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
    bands = ((12, 62), (22, 74), (16, 82))
    for mode in ("clahe", "rgb"):
        for y0, y1 in bands:
            for st in range(0, len(tasks), 48):
                grp = tasks[st:st + 48]
                sub_h, sub_w = y1 - y0, 76
                width = round(48 * sub_w / sub_h)
                tens = np.zeros((len(grp), 48, max(128, width), 3), dtype=np.float32)
                for bi, (_, _, tm, crop) in enumerate(grp):
                    patch = crop[y0:y1, 10:86]
                    if mode == "clahe":
                        g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                        if tm in dark_teams:
                            g = 255 - g
                        g = clahe.apply(g)
                        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                    else:
                        bgr = patch[:, :, ::-1]
                    tens[bi, :, :width] = (
                        cv2.resize(bgr, (width, 48), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                        * (1.0 / 127.5)
                        - 1.0
                    )
                logits = sess.run(None, {inp_name: np.ascontiguousarray(tens.transpose(0, 3, 1, 2))})[0]
                for bi, prob in enumerate(logits):
                    ids = prob.argmax(axis=-1)
                    sel = (ids != 0) & (ids != np.r_[0, ids[:-1]])
                    txt = "".join(vocab[c] for c in ids[sel]).strip()
                    if not re.fullmatch(r"00|[1-9][0-9]|[0-9]", txt):
                        continue
                    cf = float(prob.max(axis=-1)[sel].min())
                    if cf >= 0.64:
                        sid, vi, _, _ = grp[bi]
                        ocr_by_seg[sid][txt].append((int(vi), cf))

    del sess
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[Pass C v4 OCR] PP-OCRv3 on {len(tasks)} clean views done in "
        f"{time.perf_counter() - t0:.1f}s ({len(ocr_by_seg)} segments with reads)",
        flush=True,
    )
    return {sid: dict(m) for sid, m in ocr_by_seg.items()}


def score_segments_jersey(
    segments: list[Segment],
    torsos_by_seg: dict[int, list[np.ndarray]],
    crop_meta_by_seg: dict[int, list[dict[str, Any]]],
    cA: np.ndarray,
    cB: np.ndarray,
    jersey_ckpt: Path | None,
    jersey_v4_onnx: Path | None,
    ocr_onnx: Path | None,
    device: torch.device,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, list[tuple[int, float]]]], dict[int, np.ndarray], dict[int, float], str]:
    """Run multi-view calibrated jersey inference (v4 ONNX or v3 PyTorch) + PP-OCRv3 fusion.

    Supports drop-in `jersey_reader_v4_t4.onnx` ([B, K, 6, 96, 96] -> probs, weights, legibility)
    with seamless fallback to `ConvNeXtJerseyReaderV3Local` using dual-polarity TTA on dark
    teams (c_team[0] < 138.0) and sharpness/TTA-consistency uncertainty calibration.

    Returns:
      (probs_by_seg, ocr_by_seg, torso_emb_by_seg, legibility_by_seg, model_used_str).
    """
    seg_by_id = {s.seg_id: s for s in segments}
    dark_teams: set[int] = set()
    if float(cA[0]) < DARK_TEAM_L_THRESHOLD:
        dark_teams.add(1)
    if float(cB[0]) < DARK_TEAM_L_THRESHOLD:
        dark_teams.add(2)

    probs_by_seg: dict[int, np.ndarray] = {}
    legibility_by_seg: dict[int, float] = {}
    top_views_by_seg: dict[int, list[int]] = {}
    torso_emb_by_seg: dict[int, np.ndarray] = {}
    model_used = "none"

    use_v4_onnx = jersey_v4_onnx is not None and Path(jersey_v4_onnx).is_file()
    if use_v4_onnx and torsos_by_seg:
        import onnxruntime as ort

        t0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        sess = ort.InferenceSession(
            str(jersey_v4_onnx),
            sess_options=opts,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "gpu_mem_limit": int(2.5 * 1024**3),
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                ),
                "CPUExecutionProvider",
            ],
        )
        inp_name = sess.get_inputs()[0].name
        out_names = [o.name for o in sess.get_outputs()]
        model_used = f"v4_onnx:{Path(jersey_v4_onnx).name}"
        print(f"[Pass C v4 CNN] Loaded drop-in {Path(jersey_v4_onnx).name} ({sess.get_providers()[0]}, dark_teams={sorted(dark_teams)})", flush=True)

        by_key_v4: dict[tuple[int, bool], list[int]] = defaultdict(list)
        for sid, clist in torsos_by_seg.items():
            if clist:
                by_key_v4[(len(clist), seg_by_id[sid].team in dark_teams)].append(sid)

        for (klen, is_dark), sids_k in by_key_v4.items():
            # v4 ONNX is natively trained with spatial jitter + dual-polarity; 1-pass light / 2-pass dark matches 5-TTA at 3x speed
            tta_specs = ((0, 96, False), (0, 96, True)) if is_dark else ((0, 96, False),)
            n_tta = len(tta_specs)
            bs = max(1, min(6, 64 // max(1, klen * n_tta)))
            for st in range(0, len(sids_k), bs):
                grp = sids_k[st:st + bs]
                arr_all: list[np.ndarray] = []
                for sid in grp:
                    clist = torsos_by_seg[sid]
                    for y0, y1, inv in tta_specs:
                        shifted = [im[y0:y1] for im in clist] if (y0 != 0 or y1 != JERSEY_SIZE) else clist
                        arr_all.append(build_v4_onnx_tensor(shifted, invert_luma=inv))
                x_in = np.ascontiguousarray(np.stack(arr_all, axis=0), dtype=np.float32)
                outs_all = sess.run(out_names, {inp_name: x_in})
                out_map = dict(zip(out_names, outs_all))
                p_all = np.asarray(out_map.get("probs", outs_all[0]), dtype=np.float64).reshape(len(grp), n_tta, -1)
                w_all = np.asarray(out_map.get("weights", outs_all[1]), dtype=np.float64).reshape(len(grp), n_tta, klen)
                leg_all = np.asarray(
                    out_map.get("legibility", outs_all[2] if len(outs_all) > 2 else outs_all[1]),
                    dtype=np.float64,
                ).reshape(len(grp), n_tta, klen)

                for bi, sid in enumerate(grp):
                    p_cal, leg_sc = calibrate_segment_probs(
                        p_all[bi],
                        crop_meta_by_seg.get(sid, []),
                        is_precalibrated=True,
                    )
                    probs_by_seg[sid] = p_cal
                    w_v = w_all[bi, 0]
                    leg_v = np.max(leg_all[bi], axis=0)
                    legibility_by_seg[sid] = float(0.5 * leg_sc + 0.5 * float(np.max(leg_v)))
                    metas = crop_meta_by_seg.get(sid, [])
                    q_arr = np.array([m.get("score", 1.0) for m in metas], dtype=np.float64) if len(metas) == klen else np.ones(klen)
                    rank_sc = w_v * np.clip(leg_v, 0.1, 1.0) * np.sqrt(np.maximum(q_arr, 0.05))
                    top_views_by_seg[sid] = np.argsort(-rank_sc)[:5].tolist()
                    desc = extract_structural_torso_desc(torsos_by_seg[sid])
                    if desc is not None:
                        torso_emb_by_seg[sid] = desc
        del sess
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Pass C v4 CNN] Scored {len(probs_by_seg)} segments with v4 ONNX in {time.perf_counter() - t0:.1f}s", flush=True)

    elif jersey_ckpt is not None and Path(jersey_ckpt).is_file() and torsos_by_seg:
        t0 = time.perf_counter()
        try:
            ckpt = torch.load(jersey_ckpt, map_location=device, weights_only=True)
        except Exception as exc:
            # Fallback only for trusted local training checkpoints containing non-allowlisted metadata
            print(
                f"[Pass C v4 WARN] torch.load(weights_only=True) failed for {Path(jersey_ckpt).name} ({exc}); "
                "falling back to trusted local checkpoint load.",
                flush=True,
            )
            ckpt = torch.load(jersey_ckpt, map_location=device, weights_only=False)
        comp_w = float(ckpt.get("comp_weight", 0.75))
        j_model = ConvNeXtJerseyReaderV3Local(
            pretrained=False,
            embed_dim=int(ckpt.get("embed_dim", 512)),
            dropout=0.25,
        ).to(device)
        j_model.load_state_dict(ckpt["state_dict"])
        j_model.eval()
        model_used = f"v3_pth:{Path(jersey_ckpt).name}"
        print(f"[Pass C v4 CNN] Loaded fallback {Path(jersey_ckpt).name} on {device} (dark_teams={sorted(dark_teams)})", flush=True)

        # Group by (klen, is_dark) so TTA pass counts align cleanly per batch
        by_key: dict[tuple[int, bool], list[int]] = defaultdict(list)
        for sid, clist in torsos_by_seg.items():
            if clist:
                by_key[(len(clist), seg_by_id[sid].team in dark_teams)].append(sid)

        with torch.inference_mode():
            for (klen, is_dark), sids_k in by_key.items():
                tta_specs_v3: tuple[tuple[int, int, bool], ...] = (
                    ((0, 96, False), (0, 84, False), (10, 96, False), (0, 96, True), (0, 84, True))
                    if is_dark
                    else ((0, 96, False), (0, 84, False), (10, 96, False))
                )
                n_tta = len(tta_specs_v3)
                bs = max(1, min(12, 48 // max(1, klen)))
                for st in range(0, len(sids_k), bs):
                    grp = sids_k[st:st + bs]
                    arr_all_v3: list[np.ndarray] = []
                    for sid in grp:
                        clist = torsos_by_seg[sid]
                        for y0, y1, inv in tta_specs_v3:
                            arr_all_v3.append(
                                np.stack([to_structural_v3(c[y0:y1], JERSEY_SIZE, invert_luma=inv) for c in clist], axis=0)
                            )
                    x = torch.from_numpy(np.stack(arr_all_v3, axis=0)).to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        b_t, k_t, c_t, h_t, w_t = x.shape
                        feat = j_model.features(x.reshape(b_t * k_t, c_t, h_t, w_t))
                        emb = j_model.proj(feat).view(b_t, k_t, -1)
                        w_attn = j_model.attn(emb).softmax(dim=1)
                        pooled = (emb * w_attn).sum(dim=1)
                        out = {
                            "len": j_model.head_len(pooled),
                            "d1": j_model.head_d1(pooled),
                            "d2": j_model.head_d2(pooled),
                            "whole": j_model.head_whole(pooled),
                            "weights": w_attn.squeeze(-1),
                        }
                    probs = predict_probs(out, comp_weight=comp_w).cpu().numpy().astype(np.float64)
                    weights = out["weights"].float().cpu().numpy()
                    pooled_np = pooled.float().cpu().numpy()

                    for bi, sid in enumerate(grp):
                        p_seg_tta = probs[n_tta * bi:n_tta * (bi + 1)]
                        p_cal, leg_sc = calibrate_segment_probs(
                            p_seg_tta,
                            crop_meta_by_seg.get(sid, []),
                            is_precalibrated=False,
                        )
                        probs_by_seg[sid] = p_cal
                        legibility_by_seg[sid] = leg_sc

                        # Quality-weighted top view ranking for PP-OCRv3
                        w_v = weights[n_tta * bi]
                        if is_dark and n_tta >= 4:
                            w_v = 0.55 * w_v + 0.45 * weights[n_tta * bi + 3]
                        metas = crop_meta_by_seg.get(sid, [])
                        q_arr = np.array([m.get("score", 1.0) for m in metas], dtype=np.float64) if len(metas) == klen else np.ones(klen)
                        rank_sc = w_v * np.sqrt(np.maximum(q_arr, 0.05))
                        top_views_by_seg[sid] = np.argsort(-rank_sc)[:5].tolist()

                        # Cue (d): clean torso structural embedding from ConvNeXt pooled representation
                        torso_emb_by_seg[sid] = _l2_normalize(pooled_np[n_tta * bi])
        del j_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[Pass C v4 CNN] Scored {len(probs_by_seg)} segments (dual-polarity dark TTA) in "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    ocr_by_seg = _run_ppocr_on_segments(
        ocr_onnx=ocr_onnx,
        torsos_by_seg=torsos_by_seg,
        crop_meta_by_seg=crop_meta_by_seg,
        seg_by_id=seg_by_id,
        top_views_by_seg=top_views_by_seg,
        dark_teams=dark_teams,
    )
    probs_fused = fuse_ocr_into_probs(probs_by_seg, ocr_by_seg)
    return probs_fused, ocr_by_seg, torso_emb_by_seg, legibility_by_seg, model_used
