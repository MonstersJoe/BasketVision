"""Unseen-Arena Court Keypoint ONNX Ablation Evaluator (`v1` vs `v2` vs `v3_r0` vs `v3`).

Evaluates any list of strict 2-output court keypoint ONNX models (`input [B,3,512,896]` ->
`heatmaps [B,33,128,224]`, `visibility [B,33]`) against the visually verified independent
manual ground truth under `Dataset/nba_2025_multi/manual_gt/<clip_id>/gt.json` across the
unseen `test` arenas (`DET`, `PHX`, `MEM`, `SAC` NBA Cup).

Coordinate systems & units:
  - Native image coordinates `(x_px, y_px)` are in pixels at each clip's native `(width, height)`
    resolution (1280x720), matching `tools/nba_2025_benchmark.py` §4.1 gates.
  - Letterbox model coordinates `(u_896, v_896)` are in pixels on the `896x512` model canvas
    (gray-114 padding), matching `tools/colab_train/train_court_kp_local.py` & `r0_vs_v2_ort_benchmark.json`.
  - Court coordinates `(cx, cy)` are in meters loaded from `bin/data/courts/nba.json` (never hardcoded).
  - Visibility F1 (`vis_f1_60`, `vis_f1_50`), drop-in `cutaway_auc` (top-5 mean visibility prob),
    and `raw_cutaway_leak_kp60` (`max(probs) >= 0.60` on cutaway frames) match
    `train_court_kp_local.py::evaluate_court_model` verbatim.

Usage example:
  python tools/eval_unseen_kp_ablation.py \
      --gt-dir Dataset/nba_2025_multi/manual_gt \
      --models v1=bin/data/models/court_keypoints.onnx \
               v2=bin/data/models/court_keypoints_v2.onnx \
               v3_r0=bin/data/models/court_keypoints_v3_r0.onnx \
               v3=bin/data/models/court_keypoints_v3.onnx \
      --json-out Dataset/nba_2025_multi/manual_gt/ablation_after_v3.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import cv2
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
CUDA12_DIR = PROJECT / "obj" / "minimap_vision" / "cuda12"
if CUDA12_DIR.is_dir() and str(CUDA12_DIR) not in sys.path:
    sys.path.insert(0, str(CUDA12_DIR))

import fullgame_calib_v2 as calib
import nba_2025_benchmark as bench

NUM_KEYPOINTS = 33
KP_W, KP_H = calib.KP_W, calib.KP_H

DEFAULT_MODELS = [
    "v1=bin/data/models/court_keypoints.onnx",
    "v2=bin/data/models/court_keypoints_v2.onnx",
    "v3_r0=bin/data/models/court_keypoints_v3_r0.onnx",
]


def resolve_path(raw: str | Path) -> Path:
    """Resolve `raw` relative to repository root if not already absolute."""
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT / p).resolve()


def parse_model_specs(specs: list[str]) -> list[tuple[str, Path]]:
    """Parse CLI `--models` entries (`label=path` or bare `path`) into `(label, Path)` pairs.

    Inputs:
        specs: list of strings like `'v3=bin/data/models/court_keypoints_v3.onnx'` or `'path/to/m.onnx'`.
    Returns:
        Ordered list of `(label, resolved_onnx_path)`.
    """
    out: list[tuple[str, Path]] = []
    for raw in specs:
        s = raw.strip()
        if not s:
            continue
        if "=" in s:
            label, pstr = s.split("=", 1)
            label = label.strip()
            path = resolve_path(pstr.strip())
        else:
            path = resolve_path(s)
            label = path.stem
        out.append((label, path))
    return out


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney / rank ROC-AUC for binary labels `y_true in {0, 1}`.

    Inputs:
        y_true: `(N,)` int/bool array (`1` = broadcast, `0` = cutaway).
        y_score: `(N,)` float array (higher = more likely broadcast).
    Returns:
        ROC-AUC in `[0.0, 1.0]`, or `nan` if only one class is present.
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle tied scores with average ranks
    i = 0
    n = len(ys)
    while i < n:
        j = i + 1
        while j < n and ys[order[j]] == ys[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def create_kp_ort_session(onnx_path: Path, use_cpu: bool = False):
    """Create an ONNX Runtime session for a court keypoint model (CUDA with CPU fallback).

    Inputs:
        onnx_path: path to `.onnx` model file.
        use_cpu: if `True`, force `CPUExecutionProvider`.
    Returns:
        `(session, provider_name, input_name, hm_out_idx, vis_out_idx)`.
    """
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not use_cpu:
        try:
            import torch  # Registers cuBLAS/cuDNN DLLs on Windows before ORT init
            _ = torch.__version__
        except Exception:
            pass
    import onnxruntime as ort

    if not use_cpu and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            pass

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 4
    avail = set(ort.get_available_providers())
    if (not use_cpu) and ("CUDAExecutionProvider" in avail):
        providers: list[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "gpu_mem_limit": int(1.5 * 1024**3),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    inp_name = sess.get_inputs()[0].name
    outs = sess.get_outputs()
    if len(outs) < 2:
        raise ValueError(f"Expected 2 outputs (heatmaps, visibility) in {onnx_path}, got {len(outs)}")
    hm_idx = 0 if len(outs[0].shape) == 4 else 1
    vis_idx = 1 - hm_idx
    return sess, sess.get_providers()[0], inp_name, hm_idx, vis_idx


def load_manual_gt_suite(gt_dir: Path) -> list[dict[str, Any]]:
    """Discover and load all `<clip_id>/gt.json` independent GT files under `gt_dir`.

    Inputs:
        gt_dir: root directory (default `Dataset/nba_2025_multi/manual_gt`).
    Returns:
        Sorted list of loaded GT dicts, each augmented with `_clip_dir: Path`.
    """
    gt_files = sorted(gt_dir.glob("*/gt.json"))
    if not gt_files:
        raise FileNotFoundError(f"No */gt.json files found under {gt_dir}")
    suite: list[dict[str, Any]] = []
    for gp in gt_files:
        doc = json.loads(gp.read_text(encoding="utf-8"))
        doc["_clip_dir"] = gp.parent
        doc["_gt_path"] = str(gp)
        suite.append(doc)
    return suite


def _summarize_bucket(acc: dict[str, Any]) -> dict[str, Any]:
    """Aggregate raw accumulated errors, visibility counts, and cutaway scores into final metrics."""
    errs_1280 = np.asarray(acc["errs_1280"], dtype=np.float64)
    errs_896 = np.asarray(acc["errs_896"], dtype=np.float64)
    errs_pv60 = np.asarray(acc["errs_1280_pv60"], dtype=np.float64)
    h_errs_1280 = np.asarray(acc["homog_errs_1280"], dtype=np.float64)

    def _kp_stats(arr: np.ndarray) -> dict[str, float | None]:
        if len(arr) == 0:
            return {"pck_4px": None, "pck_8px": None, "median_px": None, "p90_px": None, "mean_px": None}
        return {
            "pck_4px": round(float(np.mean(arr <= 4.0)), 4),
            "pck_8px": round(float(np.mean(arr <= 8.0)), 4),
            "median_px": round(float(np.median(arr)), 2),
            "p90_px": round(float(np.percentile(arr, 90)), 2),
            "mean_px": round(float(np.mean(arr)), 2),
        }

    s1280 = _kp_stats(errs_1280)
    s896 = _kp_stats(errs_896)
    spv60 = _kp_stats(errs_pv60)
    sh = _kp_stats(h_errs_1280)

    def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)
        return round(float(f1), 4), round(float(prec), 4), round(float(rec), 4)

    vis_f1_60, vis_p60, vis_r60 = _f1(acc["vis60_tp"], acc["vis60_fp"], acc["vis60_fn"])
    vis_f1_50, vis_p50, vis_r50 = _f1(acc["vis50_tp"], acc["vis50_fp"], acc["vis50_fn"])

    auc = compute_roc_auc(np.asarray(acc["bc_labels"]), np.asarray(acc["bc_scores"]))
    n_cut = int(acc["n_cutaway"])
    n_live = int(acc["n_live_verified"])
    cut_max = np.asarray(acc["cut_max_vis"], dtype=np.float64)
    cut_n60 = np.asarray(acc["cut_n_kp60"], dtype=np.int32)

    raw_leak_kp60 = round(float(np.mean(cut_max >= 0.60)), 4) if n_cut > 0 else None
    raw_leak_ge5 = round(float(np.mean(cut_n60 >= 5)), 4) if n_cut > 0 else None
    cut_h_leak = round(float(acc["cut_homog_leaks"] / n_cut), 4) if n_cut > 0 else None
    live_h_solve = round(float(acc["live_homog_solved"] / max(1, n_live)), 4)
    mean_ms = round(float(np.mean(acc["lat_ms"])), 2) if acc["lat_ms"] else None

    return {
        "n_frames_total": int(acc["n_total"]),
        "n_live_verified": n_live,
        "n_cutaway": n_cut,
        "n_gt_kps": int(len(errs_1280)),
        # Native 1280x720 image-pixel metrics (matching nba_2025_benchmark.py §4.1 gates)
        "pck_4px": s1280["pck_4px"],
        "pck_8px": s1280["pck_8px"],
        "median_err_px": s1280["median_px"],
        "p90_err_px": s1280["p90_px"],
        "mean_err_px": s1280["mean_px"],
        # 896x512 letterbox model-space metrics (matching train_court_kp_local.py)
        "pck_4px_896": s896["pck_4px"],
        "pck_8px_896": s896["pck_8px"],
        "median_err_896_px": s896["median_px"],
        "mean_err_896_px": s896["mean_px"],
        # Conditional accuracy on GT-visible keypoints where model fires prob >= 0.60 (native 1280px)
        "n_kps_predvis60": int(len(errs_pv60)),
        "pck_4px_predvis60": spv60["pck_4px"],
        "pck_8px_predvis60": spv60["pck_8px"],
        "median_err_predvis60_px": spv60["median_px"],
        # Visibility classification across all 160 frames (live + cutaway)
        "vis_f1_60": vis_f1_60,
        "vis_prec_60": vis_p60,
        "vis_rec_60": vis_r60,
        "vis_f1_50": vis_f1_50,
        # Cutaway separation & leak rates
        "cutaway_auc": round(auc, 4) if math.isfinite(auc) else None,
        "raw_cutaway_leak_kp60": raw_leak_kp60,
        "raw_cutaway_leak_ge5kp60": raw_leak_ge5,
        "cutaway_homog_leak": cut_h_leak,
        "cutaway_max_vis_p50": round(float(np.median(cut_max)), 4) if n_cut > 0 else None,
        "cutaway_max_vis_p90": round(float(np.percentile(cut_max, 90)), 4) if n_cut > 0 else None,
        # Downstream strict-RANSAC homography solve rate & reprojection accuracy (1280x720 px)
        "homog_solve_rate": live_h_solve,
        "homog_pck_8px": sh["pck_8px"],
        "homog_reproj_p50_px": sh["median_px"],
        "ms_per_frame": mean_ms,
    }


def _new_bucket() -> dict[str, Any]:
    return {
        "n_total": 0,
        "n_live_verified": 0,
        "n_cutaway": 0,
        "errs_1280": [],
        "errs_896": [],
        "errs_1280_pv60": [],
        "homog_errs_1280": [],
        "live_homog_solved": 0,
        "vis60_tp": 0, "vis60_fp": 0, "vis60_fn": 0,
        "vis50_tp": 0, "vis50_fp": 0, "vis50_fn": 0,
        "bc_labels": [],
        "bc_scores": [],
        "cut_max_vis": [],
        "cut_n_kp60": [],
        "cut_homog_leaks": 0,
        "lat_ms": [],
    }


def _resolve_is_broadcast(rec: dict[str, Any]) -> bool | None:
    """Resolve verified broadcast flag (`True`/`False`), or `None` if unverified or null/unset."""
    if rec.get("gt_verified") is False:
        return None
    val = rec.get("is_broadcast")
    if val is None:
        val = rec.get("is_live")
    if val is None:
        return None
    return bool(val)


def evaluate_model_on_suite(
    label: str,
    onnx_path: Path,
    suite: list[dict[str, Any]],
    use_cpu: bool = False,
) -> dict[str, Any]:
    """Run one court keypoint ONNX model across all unseen test arenas in `suite`.

    Inputs:
        label: short human-readable model identifier (e.g. `'v1'`, `'v2'`, `'v3_r0'`, `'v3'`).
        onnx_path: path to ONNX file.
        suite: list of loaded GT JSON docs from `load_manual_gt_suite()`.
        use_cpu: if `True`, force CPUExecutionProvider.
    Returns:
        Structured dict with model metadata, `overall`, `by_clip` (non-colliding), and `by_arena` summaries.
    """
    sess, provider, inp_name, hm_idx, vis_idx = create_kp_ort_session(onnx_path, use_cpu=use_cpu)
    # P3-10: Run 1 warmup inference pass before timing frame 0 (eliminates cold ORT/CUDA JIT latency spike)
    _ = sess.run(None, {inp_name: np.zeros((1, 3, KP_H, KP_W), dtype=np.float32)})

    overall_acc = _new_bucket()
    arena_accs: dict[str, dict[str, Any]] = {}
    arena_meta: dict[str, dict[str, Any]] = {}
    by_clip: dict[str, dict[str, Any]] = {}

    for doc in suite:
        arena = str(doc["arena_id"])
        clip_id = str(doc["clip_id"])
        floor_type = str(doc.get("floor_type", "regular_wood"))
        clip_dir: Path = doc["_clip_dir"]
        spec = bench.load_court_spec(str(doc.get("court_spec", "courts/nba.json")))
        court_l, court_w = spec["length"], spec["width"]
        verts = bench.nba_court_vertices(spec).astype(np.float32)

        clip_acc = _new_bucket()
        if arena not in arena_accs:
            arena_accs[arena] = _new_bucket()
            arena_meta[arena] = {"clip_ids": [], "floor_type": floor_type}
        arena_meta[arena]["clip_ids"].append(clip_id)
        arena_acc = arena_accs[arena]

        for rec in doc.get("frames", []):
            is_bc = _resolve_is_broadcast(rec)
            if is_bc is None:
                continue

            img_path = clip_dir / str(rec["image"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise FileNotFoundError(f"Missing GT frame image: {img_path}")
            fh, fw = bgr.shape[:2]
            blob, r, left, top = calib.prep_kp(bgr)

            t0 = time.perf_counter()
            outs = sess.run(None, {inp_name: blob})
            dt_ms = (time.perf_counter() - t0) * 1000.0

            hm = outs[hm_idx]
            vis = outs[vis_idx]
            ix, iy, probs, inside = calib.extract_kp_subpix(hm, vis, r, left, top, fw, fh)

            # Model-space 896x512 predicted coords
            u_pred = ix * r + left
            v_pred = iy * r + top

            # Build GT visibility mask & GT keypoint coordinates
            gt_vis = np.zeros(NUM_KEYPOINTS, dtype=bool)
            gt_xy_1280 = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float64)
            gt_xy_896 = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float64)
            if is_bc:
                for kp in rec.get("keypoints", []):
                    k = int(kp["kp_idx"])
                    if 0 <= k < NUM_KEYPOINTS:
                        gx = float(kp["x_px"])
                        gy = float(kp["y_px"])
                        gt_vis[k] = True
                        gt_xy_1280[k] = (gx, gy)
                        gt_xy_896[k] = (gx * r + left, gy * r + top)

            pv60 = probs >= 0.60
            pv50 = probs >= 0.50
            tp60 = int(np.sum(pv60 & gt_vis))
            fp60 = int(np.sum(pv60 & (~gt_vis)))
            fn60 = int(np.sum((~pv60) & gt_vis))
            tp50 = int(np.sum(pv50 & gt_vis))
            fp50 = int(np.sum(pv50 & (~gt_vis)))
            fn50 = int(np.sum((~pv50) & gt_vis))

            # Exact drop-in broadcastness score from train_court_kp_local.py
            bc_score = float(np.mean(np.sort(probs)[-5:]))

            # Downstream strict homography check (exact fullgame_calib_v2 contract; deterministic USAC_MAGSAC seed)
            cv2.setRNGSeed(42)
            H_pred, *_ = calib.solve_frame_h_from_kps(
                ix, iy, probs, inside, fw, fh,
                strict=True, court_verts=verts, court_l=court_l, court_w=court_w,
            )

            for acc in (clip_acc, arena_acc, overall_acc):
                acc["n_total"] += 1
                acc["lat_ms"].append(dt_ms)
                acc["vis60_tp"] += tp60
                acc["vis60_fp"] += fp60
                acc["vis60_fn"] += fn60
                acc["vis50_tp"] += tp50
                acc["vis50_fp"] += fp50
                acc["vis50_fn"] += fn50
                acc["bc_labels"].append(1 if is_bc else 0)
                acc["bc_scores"].append(bc_score)

                if is_bc:
                    acc["n_live_verified"] += 1
                    for k in np.where(gt_vis)[0]:
                        e1280 = float(math.hypot(float(ix[k]) - gt_xy_1280[k, 0], float(iy[k]) - gt_xy_1280[k, 1]))
                        e896 = float(math.hypot(float(u_pred[k]) - gt_xy_896[k, 0], float(v_pred[k]) - gt_xy_896[k, 1]))
                        acc["errs_1280"].append(e1280)
                        acc["errs_896"].append(e896)
                        if pv60[k]:
                            acc["errs_1280_pv60"].append(e1280)
                    if H_pred is not None:
                        acc["live_homog_solved"] += 1
                        proj_gt = calib.project_pts(verts[gt_vis], H_pred)
                        if np.all(np.isfinite(proj_gt)):
                            herr = np.linalg.norm(proj_gt - gt_xy_1280[gt_vis], axis=1)
                            acc["homog_errs_1280"].extend(float(v) for v in herr)
                else:
                    acc["n_cutaway"] += 1
                    acc["cut_max_vis"].append(float(np.max(probs)))
                    acc["cut_n_kp60"].append(int(np.sum(probs >= 0.60)))
                    if H_pred is not None:
                        acc["cut_homog_leaks"] += 1

        c_sum = _summarize_bucket(clip_acc)
        c_sum["clip_id"] = clip_id
        c_sum["arena_id"] = arena
        c_sum["floor_type"] = floor_type
        by_clip[clip_id] = c_sum

    by_arena: dict[str, dict[str, Any]] = {}
    for arena, a_acc in arena_accs.items():
        a_sum = _summarize_bucket(a_acc)
        a_sum["clip_id"] = arena_meta[arena]["clip_ids"][0]
        a_sum["clip_ids"] = list(arena_meta[arena]["clip_ids"])
        a_sum["floor_type"] = arena_meta[arena]["floor_type"]
        by_arena[arena] = a_sum

    return {
        "label": label,
        "onnx_path": str(onnx_path),
        "onnx_name": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
        "provider": provider,
        "overall": _summarize_bucket(overall_acc),
        "by_clip": by_clip,
        "by_arena": by_arena,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown comparison tables (overall + per-arena) for all evaluated models."""
    lines = [
        "# Unseen 4-Arena Court Keypoint ONNX Ablation",
        "",
        f"- GT Dir: `{report['gt_dir']}`",
        f"- Arenas: `{', '.join(report['arenas'])}` (`{report['totals']['live_verified']}` verified live frames, "
        f"`{report['totals']['cutaway']}` cutaway frames, `{report['totals']['gt_kps']}` verified keypoints)",
        "- Pixel space: primary `PCK@4px / PCK@8px / Med(px)` reported in **native 1280x720 px** (matching §4.1 gates), "
        "with `896x512` model-space `PCK@4/8 / Med` also included in JSON & table.",
        "",
        "## Overall (All 4 Unseen Test Arenas Combined)",
        "",
        "| Model | PCK@4px (1280) | PCK@8px (1280) | Med px (1280) | PCK@4/8 (896) | Med (896) | visF1@0.60 | Cut AUC | Raw Leak (kp>=.60) | H-Leak (strict) | H-Solve% | H-Reproj p50 |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(v: float | None) -> str:
        return "—" if v is None else f"{v * 100.0:.1f}%"

    def num(v: float | None, fmt: str = ".2f") -> str:
        return "—" if v is None else format(v, fmt)

    for m in report["models"]:
        o = m["overall"]
        lines.append(
            f"| **{m['label']}** (`{m['onnx_name']}`) | {pct(o['pck_4px'])} | {pct(o['pck_8px'])} | "
            f"{num(o['median_err_px'])} | {pct(o['pck_4px_896'])} / {pct(o['pck_8px_896'])} | {num(o['median_err_896_px'])} | "
            f"{num(o['vis_f1_60'], '.4f')} | {num(o['cutaway_auc'], '.4f')} | {pct(o['raw_cutaway_leak_kp60'])} | "
            f"{pct(o['cutaway_homog_leak'])} | {pct(o['homog_solve_rate'])} | {num(o['homog_reproj_p50_px'])} px |"
        )

    lines.extend([
        "",
        "## Per-Clip Breakdown (1280x720 Native px)",
        "",
        "| Clip | Arena | Floor Type | Model | PCK@4px | PCK@8px | Med px | visF1@0.60 | Cut AUC | Raw Leak | H-Leak | H-Solve% | H-p50 px |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cmeta in report.get("clips", []):
        cid = cmeta["clip_id"]
        arena = cmeta["arena_id"]
        for m in report["models"]:
            a = (m.get("by_clip") or {}).get(cid) or m["by_arena"][arena]
            lines.append(
                f"| `{cid}` | `{arena}` | `{a['floor_type']}` | **{m['label']}** | {pct(a['pck_4px'])} | {pct(a['pck_8px'])} | "
                f"{num(a['median_err_px'])} | {num(a['vis_f1_60'], '.4f')} | {num(a['cutaway_auc'], '.4f')} | "
                f"{pct(a['raw_cutaway_leak_kp60'])} | {pct(a['cutaway_homog_leak'])} | "
                f"{pct(a['homog_solve_rate'])} | {num(a['homog_reproj_p50_px'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval_unseen_kp_ablation.py",
        description="Evaluate court keypoint ONNX models (v1, v2, v3_r0, v3, ...) on unseen 4-arena manual GT.",
    )
    p.add_argument(
        "--gt-dir",
        type=Path,
        default=Path("Dataset/nba_2025_multi/manual_gt"),
        help="Directory containing <clip_id>/gt.json independent manual GT files.",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="One or more model specs as label=path.onnx or path.onnx.",
    )
    p.add_argument("--cpu", action="store_true", help="Force CPUExecutionProvider instead of CUDA.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional output path for structured JSON report.")
    p.add_argument("--md-out", type=Path, default=None, help="Optional output path for Markdown table.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gt_dir = resolve_path(args.gt_dir)
    suite = load_manual_gt_suite(gt_dir)
    model_specs = parse_model_specs(args.models)
    if not model_specs:
        raise SystemExit("No models specified via --models")

    arenas = sorted({str(doc["arena_id"]) for doc in suite})
    tot_live = 0
    tot_cut = 0
    tot_kps = 0
    for doc in suite:
        for r in doc.get("frames", []):
            is_bc = _resolve_is_broadcast(r)
            if is_bc is None:
                continue
            if is_bc:
                tot_live += 1
                tot_kps += len(r.get("keypoints", []))
            else:
                tot_cut += 1

    model_reports = []
    for label, mpath in model_specs:
        print(f"[eval] Running {label} ({mpath.name}) across {len(suite)} unseen arenas...", flush=True)
        res = evaluate_model_on_suite(label, mpath, suite, use_cpu=args.cpu)
        model_reports.append(res)

    report = {
        "schema_version": 1,
        "gt_dir": str(gt_dir),
        "arenas": arenas,
        "clips": [
            {
                "clip_id": doc["clip_id"],
                "arena_id": doc["arena_id"],
                "floor_type": doc["floor_type"],
                "gt_path": doc["_gt_path"],
            }
            for doc in suite
        ],
        "totals": {
            "frames": tot_live + tot_cut,
            "live_verified": tot_live,
            "cutaway": tot_cut,
            "gt_kps": tot_kps,
        },
        "models": model_reports,
    }

    md = render_markdown_report(report)
    if args.json_out:
        jp = resolve_path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[eval] Saved JSON report -> {jp}", flush=True)
    if args.md_out:
        mp = resolve_path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8")
        print(f"[eval] Saved Markdown report -> {mp}", flush=True)

    print()
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
