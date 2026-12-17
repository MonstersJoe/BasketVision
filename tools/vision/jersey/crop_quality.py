"""Stage 2: Multi-modal floor Lab modeling and crop quality gating across shards."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import cv2
import numpy as np

from .types import TOOLS_DIR, Segment, box_iou

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from jersey_v3_model import JERSEY_SIZE  # noqa: E402


def normalize_floor_palette(
    floor_lab: np.ndarray | None,
    floor_tol: float | np.ndarray = 20.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalize single-mode `(3,)` or multi-modal `(K, 3)` OpenCV uint8 Lab floor palette.

    Inputs:
      floor_lab: None, 1D `(3,)` centroid, or 2D `(K, 3)` cluster centroids in OpenCV uint8 Lab (`L,a,b in [0..255]`).
      floor_tol: scalar tolerance or 1D `(K,)` per-cluster Euclidean tolerances in OpenCV uint8 Lab units.
    Returns:
      `(centers [K, 3] float32, tols [K,] float32)` or None if `floor_lab` is None/empty.
    """
    if floor_lab is None:
        return None
    arr = np.asarray(floor_lab, dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        if arr.shape[0] < 3:
            return None
        centers = arr[:3].reshape(1, 3)
    elif arr.ndim == 2 and arr.shape[1] >= 3:
        centers = arr[:, :3].copy()
    else:
        return None
    k = centers.shape[0]
    tol_arr = np.asarray(floor_tol, dtype=np.float32).reshape(-1)
    if tol_arr.size == 0:
        tols = np.full(k, 20.0, dtype=np.float32)
    elif tol_arr.size == 1:
        tols = np.full(k, float(tol_arr[0]), dtype=np.float32)
    elif tol_arr.size >= k:
        tols = tol_arr[:k].copy()
    else:
        tols = np.full(k, float(np.median(tol_arr)), dtype=np.float32)
    tols = np.clip(tols, 12.0, 36.0)
    return centers, tols


def fit_multimodal_floor_palette(
    lab_samples: np.ndarray,
    max_clusters: int = 3,
    min_cluster_frac: float = 0.08,
    min_sep_lab: float = 24.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a 1..`max_clusters` multi-modal court floor palette in OpenCV uint8 Lab (`L,a,b in [0..255]`).

    Captures standard single-color wood courts as 1 cluster while automatically expanding to 2-3
    clusters on multi-colored NBA Cup courts (primary court + center runway + painted key)
    whenever clusters are well-separated (>= `min_sep_lab` Euclidean Lab) and materially populated.

    Inputs:
      lab_samples: `(N, 3)` float32/uint8 array of floor samples in OpenCV uint8 Lab space.
      max_clusters: maximum number of floor color modes (default 3).
      min_cluster_frac: minimum fraction of samples per cluster to retain a multi-modal split.
      min_sep_lab: minimum pairwise Euclidean Lab separation between retained cluster centroids.
    Returns:
      `(centers [K, 3] float32, tols [K,] float32)` sorted by cluster size descending, or None.
    """
    if lab_samples is None:
        return None
    X = np.asarray(lab_samples, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] < 3 or X.shape[0] < 10:
        return None
    X = X[:, :3]
    finite = np.all(np.isfinite(X), axis=1)
    X = X[finite]
    n = X.shape[0]
    if n < 10:
        return None
    if n > 8000:
        idx = np.linspace(0, n - 1, 8000).round().astype(int)
        X = X[idx]
        n = X.shape[0]

    def _summarize_clusters(labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        centers_l: list[np.ndarray] = []
        tols_l: list[float] = []
        counts_l: list[int] = []
        inertia_tot = 0.0
        for ci in range(k):
            pts = X[labels == ci]
            if len(pts) == 0:
                continue
            med = np.median(pts, axis=0).astype(np.float32)
            dists = np.linalg.norm(pts - med[None, :], axis=1)
            mad = float(np.median(dists))
            tol = float(np.clip(max(16.0, 2.2 * mad), 16.0, 30.0))
            inertia_tot += float(np.sum(dists * dists))
            centers_l.append(med)
            tols_l.append(tol)
            counts_l.append(int(len(pts)))
        order = np.argsort(-np.asarray(counts_l, dtype=np.int64))
        centers_arr = np.stack([centers_l[i] for i in order], axis=0).astype(np.float32)
        tols_arr = np.asarray([tols_l[i] for i in order], dtype=np.float32)
        counts_arr = np.asarray([counts_l[i] for i in order], dtype=np.int64)
        return centers_arr, tols_arr, counts_arr, inertia_tot

    best_centers, best_tols, _, prev_inertia = _summarize_clusters(np.zeros(n, dtype=np.int64), 1)
    k_cap = max(1, min(int(max_clusters), n // 8))

    for k in range(2, k_cap + 1):
        rng = np.random.default_rng(42 + k * 17)
        cand_best_inertia = float("inf")
        cand_best_labels: np.ndarray | None = None
        for _ in range(6):
            # Deterministic k-means++ initialization
            c_list = [X[int(rng.integers(0, n))].copy()]
            for _ in range(1, k):
                d2_min = np.min(
                    np.stack([np.sum((X - c[None, :]) ** 2, axis=1) for c in c_list], axis=1),
                    axis=1,
                )
                s_d2 = float(d2_min.sum())
                if s_d2 <= 1e-8:
                    c_list.append(X[int(rng.integers(0, n))].copy())
                else:
                    probs = d2_min / s_d2
                    c_list.append(X[int(rng.choice(n, p=probs))].copy())
            C = np.stack(c_list, axis=0)
            labels = np.zeros(n, dtype=np.int64)
            for _ in range(25):
                d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=-1)
                new_labels = np.argmin(d2, axis=1)
                if np.array_equal(new_labels, labels):
                    break
                labels = new_labels
                moved = 0.0
                for ci in range(k):
                    m_c = labels == ci
                    if np.any(m_c):
                        nc = X[m_c].mean(axis=0)
                        moved += float(np.linalg.norm(nc - C[ci]))
                        C[ci] = nc
                if moved < 1e-3:
                    break
            d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=-1)
            labels = np.argmin(d2, axis=1)
            inertia_try = float(np.min(d2, axis=1).sum())
            if inertia_try < cand_best_inertia:
                cand_best_inertia = inertia_try
                cand_best_labels = labels

        if cand_best_labels is None:
            break
        centers_k, tols_k, counts_k, inertia_k = _summarize_clusters(cand_best_labels, k)
        if len(centers_k) < k:
            break
        min_cnt = int(counts_k.min())
        min_frac = float(min_cnt) / float(n)
        if min_cnt < 6 or min_frac < float(min_cluster_frac):
            break
        # Verify all cluster centroids are genuinely distinct in OpenCV uint8 Lab space
        min_pair_sep = float("inf")
        for a in range(k):
            for b in range(a + 1, k):
                sep = float(np.linalg.norm(centers_k[a] - centers_k[b]))
                if sep < min_pair_sep:
                    min_pair_sep = sep
        if min_pair_sep < float(min_sep_lab):
            break
        # Require meaningful inertia reduction (avoids splitting unimodal wood noise)
        if prev_inertia > 1e-6 and (inertia_k / prev_inertia) > 0.75:
            break
        best_centers, best_tols, prev_inertia = centers_k, tols_k, inertia_k

    return best_centers, best_tols


def estimate_court_floor_lab(
    shard_dir: Path | None,
    sample_limit: int = 360,
    max_clusters: int = 3,
    extra_floor_labs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate this game's multi-modal court floor OpenCV uint8 Lab palette (1-3 clusters).

    Samples bottom-left `[170:195, :14]` and bottom-right `[170:195, 84:]` corners separately
    from 196x98 body crops across shards (preserving distinct colors along painted-key / NBA Cup
    runway boundaries), optionally fused with court-projected floor Lab samples (`extra_floor_labs`).

    Inputs:
      shard_dir: directory containing Pass A `shard_XXXX.pkl` files (optional if `extra_floor_labs` given).
      sample_limit: maximum number of body crops to sample across shards.
      max_clusters: maximum floor color clusters in OpenCV uint8 Lab (default 3).
      extra_floor_labs: optional `(M, 3)` float32 array of court-projected floor samples in OpenCV Lab.
    Returns:
      `(floor_centers [K, 3] float32, floor_tols [K,] float32)` in OpenCV uint8 Lab (`L,a,b in [0..255]`),
      or None if fewer than 10 floor samples are available.
    """
    samples: list[np.ndarray] = []
    if shard_dir is not None and Path(shard_dir).is_dir():
        shard_files = sorted(Path(shard_dir).glob("shard_*.pkl"))
        if shard_files:
            per_shard = max(8, sample_limit // max(1, len(shard_files)))
            for sp in shard_files:
                try:
                    with open(sp, "rb") as f:
                        sd = pickle.load(f)
                    if not isinstance(sd, dict):
                        raise ValueError(f"Expected dict shard, got {type(sd).__name__}")
                    bodies = sd.get("bodies", [])
                except Exception as exc:
                    print(
                        f"[Pass C v4 WARN] Skipping corrupt/unreadable shard {sp.name} during floor Lab estimation ({exc}).",
                        flush=True,
                    )
                    continue
                if not bodies:
                    continue
                idxs = np.linspace(0, len(bodies) - 1, min(per_shard, len(bodies))).round().astype(int)
                for idx in idxs:
                    im = cv2.imdecode(np.frombuffer(bodies[int(idx)], np.uint8), cv2.IMREAD_COLOR)
                    if im is None or im.shape[0] < 180 or im.shape[1] < 90:
                        continue
                    rgb = im[:, :, ::-1]
                    # Sample left and right bottom corners separately so NBA Cup / paint borders aren't averaged
                    for patch in (rgb[170:195, :14], rgb[170:195, 84:]):
                        pix = patch.reshape(-1, 3)
                        if len(pix) == 0:
                            continue
                        lab = cv2.cvtColor(pix.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
                        med_c = np.median(lab, axis=0)
                        # Skip pure bright white court boundary lines so they don't hijack a floor cluster
                        if float(med_c[0]) > 224.0 and math.hypot(float(med_c[1]) - 128.0, float(med_c[2]) - 128.0) < 12.0:
                            continue
                        samples.append(med_c)

    if extra_floor_labs is not None:
        ext = np.asarray(extra_floor_labs, dtype=np.float32)
        if ext.ndim == 2 and ext.shape[1] >= 3 and len(ext) > 0:
            if samples:
                arr = np.vstack([np.stack(samples, axis=0), ext[:, :3]])
            else:
                arr = ext[:, :3]
        else:
            arr = np.stack(samples, axis=0) if samples else np.zeros((0, 3), dtype=np.float32)
    else:
        arr = np.stack(samples, axis=0) if samples else np.zeros((0, 3), dtype=np.float32)

    if len(arr) < 10:
        return None
    return fit_multimodal_floor_palette(arr, max_clusters=max_clusters)


def _compute_floor_mask(
    rgb_patch: np.ndarray,
    team_lab: np.ndarray | None = None,
    floor_lab: np.ndarray | None = None,
    floor_tol: float | np.ndarray = 20.0,
) -> np.ndarray:
    """Compute boolean mask of court-floor pixels on an RGB patch using multi-modal OpenCV Lab palette.

    When `floor_lab` (1D `(3,)` or 2D `(K, 3)` multi-modal palette) is provided, classifies floor
    pixels strictly by minimum Euclidean distance to the calibrated floor palette (no hardcoded
    maple HSV mask, preventing false masking of warm jerseys on colored NBA Cup courts). Falls back
    to the maple HSV heuristic only when `floor_lab is None`.
    """
    lab = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    if team_lab is not None:
        t_lab: np.ndarray | None = np.asarray(team_lab, dtype=np.float32)
        d_team: np.ndarray | None = np.linalg.norm(lab - t_lab[None, None, :], axis=-1)
    else:
        t_lab = None
        d_team = None

    palette = normalize_floor_palette(floor_lab, floor_tol)
    if palette is not None:
        centers, tols = palette
        if t_lab is not None:
            # Skip any court-floor cluster that collides with this team's own uniform Lab
            # (e.g., black NBA Cup painted aprons/logos vs Black City Edition jerseys),
            # while keeping all non-colliding floor modes active and relying on flat-contrast
            # rejection for blank uniform-colored patches.
            d_ct = np.linalg.norm(centers - t_lab[None, :], axis=1)
            keep_c = d_ct > (tols + 12.0)
            if not np.any(keep_c):
                return np.zeros(lab.shape[:2], dtype=np.bool_)
            centers = centers[keep_c]
            tols = tols[keep_c]
        # Distance from every pixel to every active floor mode: (H, W, K)
        dists = np.linalg.norm(lab[:, :, None, :] - centers[None, None, :, :], axis=-1)
        best_k = np.argmin(dists, axis=-1)
        d_floor = np.take_along_axis(dists, best_k[:, :, None], axis=-1)[:, :, 0]
        tol_map = tols[best_k]
        emp = d_floor <= tol_map
        if d_team is not None:
            emp &= (d_floor < 0.78 * d_team) & (d_team > 16.0)
        return emp

    # Legacy fallback when no game floor palette is supplied
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    maple = (h >= 8) & (h <= 28) & (s >= 42) & (s <= 178) & (v >= 105) & (v <= 248)
    if t_lab is not None and d_team is not None:
        if float(t_lab[2]) >= 150.0 and float(t_lab[0]) >= 135.0:
            maple &= (d_team > 26.0)
    return maple


def score_torso_crop(
    torso_rgb: np.ndarray,
    *,
    max_other_iou: float = 0.0,
    is_pose: int = 1,
    bh: float = 120.0,
    team_lab: np.ndarray | None = None,
    opp_lab: np.ndarray | None = None,
    floor_lab: np.ndarray | None = None,
    floor_tol: float | np.ndarray = 20.0,
) -> dict[str, Any]:
    """Score a single 96x96 RGB torso crop for jersey readability, occlusion, and floor leakage.

    Inputs:
      torso_rgb: uint8 RGB array (expected 96x96x3; resized if different)
      max_other_iou: max 2D box IoU with any other player on the same frame
      is_pose: 1 if RTMPose perspective-warped, 0 if bbox fallback
      bh: source player bounding box height in pixels
      team_lab, opp_lab: optional team / opponent CIE Lab centroids [L, a, b]
      floor_lab, floor_tol: optional game-calibrated court floor Lab centroid & tolerance
    Returns:
      dict with keys: score, lap_var, grad_energy, contrast, wood_frac,
      max_other_iou, is_pose, bh, rejected, unoccluded.
    """
    if torso_rgb is None or torso_rgb.size == 0:
        return {
            "score": 0.0, "lap_var": 0.0, "grad_energy": 0.0, "contrast": 0.0,
            "wood_frac": 1.0, "max_other_iou": float(max_other_iou), "is_pose": int(is_pose),
            "bh": float(bh), "rejected": True, "unoccluded": False,
        }
    if torso_rgb.shape[0] != JERSEY_SIZE or torso_rgb.shape[1] != JERSEY_SIZE:
        img = cv2.resize(torso_rgb, (JERSEY_SIZE, JERSEY_SIZE), interpolation=cv2.INTER_LINEAR)
    else:
        img = torso_rgb

    band = img[14:80, 14:82]
    gray = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = float(np.mean(np.hypot(gx, gy)))
    contrast = float(np.percentile(gray, 92) - np.percentile(gray, 8))

    floor_mask = _compute_floor_mask(band, team_lab=team_lab, floor_lab=floor_lab, floor_tol=floor_tol)
    wood_frac = float(np.mean(floor_mask))

    # Reject wood/floor patches (>= 0.45) and flat featureless blank patches
    rejected = bool((wood_frac >= 0.45) or (contrast < 14.0 and grad_energy < 8.0))
    unoccluded = bool(max_other_iou <= 0.12)

    purity_w = 1.0
    if team_lab is not None and opp_lab is not None:
        t_l = np.asarray(team_lab, dtype=np.float32)
        o_l = np.asarray(opp_lab, dtype=np.float32)
        if float(np.linalg.norm(t_l - o_l)) >= 28.0:
            # Sample outer jersey cloth border (avoids digit ink in center band, which can share opp color!)
            border_pix = np.vstack([
                img[4:14, 18:78].reshape(-1, 3),
                img[18:76, 4:14].reshape(-1, 3),
                img[18:76, 82:92].reshape(-1, 3),
            ])
            b_lab = cv2.cvtColor(border_pix.reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
            dt_arr = np.linalg.norm(b_lab - t_l[None, :], axis=1)
            do_arr = np.linalg.norm(b_lab - o_l[None, :], axis=1)
            opp_dom_frac = float(np.mean((do_arr + 18.0) < dt_arr))
            if opp_dom_frac >= 0.72 and wood_frac < 0.30:
                purity_w = 0.55

    if max_other_iou <= 0.12:
        occ_w = 1.0
    elif max_other_iou <= 0.25:
        occ_w = 0.30
    else:
        occ_w = 0.05

    pose_w = 1.45 if int(is_pose) == 1 else 0.72
    scale_w = float(np.clip((float(bh) - 28.0) / 105.0, 0.22, 1.35))
    sharp_w = min(1.5, math.sqrt(max(0.0, lap_var) / 140.0))
    grad_w = min(1.5, grad_energy / 62.0)
    wood_w = max(0.05, 1.0 - 1.6 * wood_frac)

    score = float(occ_w * pose_w * scale_w * (0.60 * sharp_w + 0.40 * grad_w) * wood_w * purity_w)
    if rejected:
        score *= 0.01

    return {
        "score": score,
        "lap_var": lap_var,
        "grad_energy": grad_energy,
        "contrast": contrast,
        "wood_frac": wood_frac,
        "max_other_iou": float(max_other_iou),
        "is_pose": int(is_pose),
        "bh": float(bh),
        "rejected": rejected,
        "unoccluded": unoccluded,
    }


def _select_diverse_top_k(candidates: list[dict[str, Any]], k: int, top_pure: int) -> list[dict[str, Any]]:
    """Select top-k candidates blending highest quality with temporal diversity across the segment."""
    if len(candidates) <= k:
        return list(candidates)
    ranked = sorted(candidates, key=lambda c: c["meta"]["score"], reverse=True)
    chosen = ranked[:top_pure]
    chosen_ids = {id(c) for c in chosen}
    rem = [c for c in ranked[top_pure:] if id(c) not in chosen_ids]
    need = k - len(chosen)
    if need <= 0 or not rem:
        return chosen[:k]

    rem_by_f = sorted(rem, key=lambda c: c["fi"])
    f0, f1 = rem_by_f[0]["fi"], rem_by_f[-1]["fi"]
    if f1 <= f0:
        return chosen + rem[:need]

    # Pick highest-quality remaining crop from each temporal bin
    edges = np.linspace(f0, f1 + 1, need + 1)
    picked_bins: list[dict[str, Any]] = []
    for bi in range(need):
        lo, hi = edges[bi], edges[bi + 1]
        in_bin = [c for c in rem if lo <= c["fi"] < hi and id(c) not in chosen_ids]
        if in_bin:
            best = max(in_bin, key=lambda c: c["meta"]["score"])
            picked_bins.append(best)
            chosen_ids.add(id(best))
    chosen.extend(picked_bins)
    if len(chosen) < k:
        for c in rem:
            if id(c) not in chosen_ids:
                chosen.append(c)
                chosen_ids.add(id(c))
                if len(chosen) >= k:
                    break
    chosen.sort(key=lambda c: c["meta"]["score"], reverse=True)
    return chosen[:k]


def select_quality_crops(
    segments: list[Segment],
    shard_dir: Path,
    frame_tracks: dict[Any, Any],
    cA: np.ndarray,
    cB: np.ndarray,
    max_torsos: int = 16,
    max_bodies: int = 10,
    floor_lab_override: tuple[np.ndarray, float | np.ndarray] | None = None,
) -> tuple[dict[int, list[np.ndarray]], dict[int, list[np.ndarray]], dict[int, list[dict[str, Any]]], np.ndarray | None, float | np.ndarray]:
    """Evaluate ALL crop_refs per segment from crop_shards and select Top-K clean crops.

    Performs a single sequential pass over each shard file. Evaluates every candidate
    torso crop by occlusion IoU, pose flag, bbox height, digit-band sharpness/gradient,
    and floor fraction (< 0.45), rejecting blank wood-floor patches.

    Inputs:
      segments: list of Segment objects
      shard_dir: directory containing Pass A `shard_XXXX.pkl` files
      frame_tracks: {fi: [(tid, bx, by, bw, bh, ...), ...]}
      cA, cB: team 1 and team 2 CIE Lab centroids
      max_torsos: max torso crops retained per segment (default 16)
      max_bodies: max clean unoccluded body crops retained per segment (default 10)
      floor_lab_override: optional (floor_lab, floor_tol) tuple (skips shard sampling)
    Returns:
      (torsos_by_seg, bodies_by_seg, crop_meta_by_seg, floor_lab, floor_tol).
    """
    t0 = time.perf_counter()
    if floor_lab_override is not None:
        floor_lab: np.ndarray | None = floor_lab_override[0]
        floor_tol: float | np.ndarray = floor_lab_override[1]
    else:
        fl = estimate_court_floor_lab(shard_dir)
        floor_lab, floor_tol = (fl[0], fl[1]) if fl is not None else (None, 20.0)

    # Pre-index per-frame boxes for O(1) occlusion IoU & bh lookup
    boxes_by_frame: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for fi, plist in frame_tracks.items():
        fi_i = int(fi)
        bmap: dict[int, tuple[float, float, float, float]] = {}
        for r in plist:
            bmap[int(r[0])] = (float(r[1]), float(r[2]), float(r[3]), float(r[4]))
        boxes_by_frame[fi_i] = bmap

    seg_by_id = {s.seg_id: s for s in segments}
    shard_queries: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for seg in segments:
        for sh_id, idx_in, is_pose, fi in seg.crop_refs:
            shard_queries[int(sh_id)].append((int(idx_in), seg.seg_id, int(is_pose), int(fi)))

    def _lookup_box_and_occ(tid: int, fi: int) -> tuple[float, float]:
        bmap = boxes_by_frame.get(fi)
        if bmap is None or tid not in bmap:
            for d in (1, -1, 2, -2):
                cand = boxes_by_frame.get(fi + d)
                if cand is not None and tid in cand:
                    bmap = cand
                    break
        if bmap is None or tid not in bmap:
            return 100.0, 0.0
        my_b = bmap[tid]
        max_iou = 0.0
        for otid, ob in bmap.items():
            if otid != tid:
                v = box_iou(my_b, ob)
                if v > max_iou:
                    max_iou = v
        return float(my_b[3]), max_iou

    cands_by_seg: dict[int, list[dict[str, Any]]] = defaultdict(list)
    n_eval = 0
    n_rejected = 0

    for sh_id in sorted(shard_queries.keys()):
        sp = Path(shard_dir) / f"shard_{sh_id:04d}.pkl"
        if not sp.is_file():
            continue
        try:
            with open(sp, "rb") as sf:
                sd = pickle.load(sf)
            if not isinstance(sd, dict):
                raise ValueError(f"Expected dict shard, got {type(sd).__name__}")
        except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError) as exc:
            print(f"[Pass C v4 WARN] Skipping corrupt/unreadable shard {sp.name} during crop selection ({exc}).", flush=True)
            continue
        t_arr = sd.get("torsos", [])
        b_arr = sd.get("bodies", [])
        for idx_in, seg_id, is_pose, fi in shard_queries[sh_id]:
            if idx_in < 0 or idx_in >= len(t_arr):
                continue
            bgr_t = cv2.imdecode(np.frombuffer(t_arr[idx_in], np.uint8), cv2.IMREAD_COLOR)
            if bgr_t is None:
                continue
            torso_rgb = bgr_t[:, :, ::-1].copy()
            seg = seg_by_id[seg_id]
            bh, max_iou = _lookup_box_and_occ(seg.tid, fi)
            t_lab = cA if seg.team == 1 else cB
            o_lab = cB if seg.team == 1 else cA
            meta = score_torso_crop(
                torso_rgb,
                max_other_iou=max_iou,
                is_pose=is_pose,
                bh=bh,
                team_lab=t_lab,
                opp_lab=o_lab,
                floor_lab=floor_lab,
                floor_tol=floor_tol,
            )
            n_eval += 1
            if meta["rejected"]:
                n_rejected += 1
            body_raw = b_arr[idx_in] if idx_in < len(b_arr) else None
            cands_by_seg[seg_id].append({
                "fi": fi,
                "torso": torso_rgb,
                "body_raw": body_raw,
                "meta": meta,
            })

    torsos_by_seg: dict[int, list[np.ndarray]] = {}
    bodies_by_seg: dict[int, list[np.ndarray]] = {}
    crop_meta_by_seg: dict[int, list[dict[str, Any]]] = {}

    for seg in segments:
        cands = cands_by_seg.get(seg.seg_id, [])
        if not cands:
            continue

        # Torso selection: strictly drop wood-floor / blank rejected crops
        valid_t = [c for c in cands if not c["meta"]["rejected"]]
        if valid_t:
            picked_t = _select_diverse_top_k(valid_t, max_torsos, top_pure=min(10, max_torsos))
            torsos_by_seg[seg.seg_id] = [c["torso"] for c in picked_t]
            crop_meta_by_seg[seg.seg_id] = [dict(c["meta"], fi=c["fi"]) for c in picked_t]

        # Clean body selection: prioritize unoccluded & non-rejected with temporal spread
        body_pool = [c for c in cands if c["body_raw"] is not None]
        if body_pool:
            tier0 = [c for c in body_pool if c["meta"]["unoccluded"] and not c["meta"]["rejected"]]
            tier1 = [c for c in body_pool if c["meta"]["max_other_iou"] <= 0.25 and not c["meta"]["rejected"]]
            use_pool = tier0 if len(tier0) >= 3 else (tier1 if tier1 else body_pool)
            picked_b = _select_diverse_top_k(use_pool, max_bodies, top_pure=min(4, max_bodies))
            dec_bodies: list[np.ndarray] = []
            for c in picked_b:
                bgr_b = cv2.imdecode(np.frombuffer(c["body_raw"], np.uint8), cv2.IMREAD_COLOR)
                if bgr_b is not None:
                    dec_bodies.append(bgr_b[:, :, ::-1].copy())
            if dec_bodies:
                bodies_by_seg[seg.seg_id] = dec_bodies

    print(
        f"[Pass C v4 QG] Evaluated {n_eval} crops across {len(segments)} segments "
        f"(rejected={n_rejected} [{100.0 * n_rejected / max(1, n_eval):.1f}%], "
        f"torsos={len(torsos_by_seg)}, bodies={len(bodies_by_seg)}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return torsos_by_seg, bodies_by_seg, crop_meta_by_seg, floor_lab, floor_tol
