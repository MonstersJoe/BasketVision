"""Stage 4: 4-cue per-game appearance feature extraction and within-team shrinkage whitening."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..ball.types import BallCamera
from .crop_quality import _compute_floor_mask, normalize_floor_palette
from .ocr_scoring import extract_structural_torso_desc
from .types import (
    DINO_BAND_WEIGHTS,
    DINO_MEAN,
    DINO_STD,
    PART_KEYS,
    PART_WEIGHTS,
    Segment,
    _l2_normalize,
    box_iou,
)


def _non_floor_pixels(
    patch_rgb: np.ndarray,
    floor_lab: np.ndarray | None = None,
    floor_tol: float | np.ndarray = 20.0,
    min_keep_frac: float = 0.25,
    team_lab: np.ndarray | None = None,
    protect_dark_neutral: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lab_pixels [N, 3], hsv_pixels [N, 3]) after subtracting court floor background.

    Protects dark-neutral NBA Cup floor clusters (e.g. black painted aprons/logos) from stripping
    black shoes, black compression tights, and black arm sleeves, and passes `team_lab` to the
    floor collision shield whenever provided.
    """
    lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    n_tot = len(lab)
    if n_tot == 0:
        return lab, hsv

    eff_floor_lab: np.ndarray | None = floor_lab
    eff_floor_tol: float | np.ndarray = floor_tol
    palette = normalize_floor_palette(floor_lab, floor_tol)
    if palette is not None:
        centers, tols = palette
        if protect_dark_neutral:
            # Exclude dark-neutral court clusters (L < 72, chroma < 18) so black NBA Cup
            # aprons never erase black shoes, tights, or sleeves from body-part descriptors.
            chroma_c = np.hypot(centers[:, 1] - 128.0, centers[:, 2] - 128.0)
            non_dark_neutral = ~((centers[:, 0] < 72.0) & (chroma_c < 18.0))
            if not np.any(non_dark_neutral):
                return lab, hsv
            centers = centers[non_dark_neutral]
            tols = tols[non_dark_neutral]
        eff_floor_lab = centers
        eff_floor_tol = tols
        palette = (centers, tols)

    f_mask = _compute_floor_mask(
        patch_rgb, team_lab=team_lab, floor_lab=eff_floor_lab, floor_tol=eff_floor_tol
    ).reshape(-1)
    keep = ~f_mask
    min_n = max(12, int(round(min_keep_frac * n_tot)))
    if int(keep.sum()) >= min_n:
        return lab[keep], hsv[keep]
    if palette is not None:
        centers, _ = palette
        dists = np.min(np.linalg.norm(lab[:, None, :] - centers[None, :, :], axis=-1), axis=1)
        idx = np.argsort(dists)[-min(n_tot, max(min_n, int(0.35 * n_tot))):]
        return lab[idx], hsv[idx]
    return lab, hsv


def extract_body_part_descriptors(
    body_rgb: np.ndarray,
    floor_lab: np.ndarray | None = None,
    floor_tol: float | np.ndarray = 20.0,
    team_lab: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Extract 4 anatomical part descriptors from a clean 196x98 RGB full-body crop.

    Bands (rows x cols on 196x98 body crop):
      - shoe [166:194, 16:82]: floor-subtracted sat-weighted 12-bin Hue + Lab quantiles (24-d)
      - shin [120:166, 20:78]: L/R shins/tights Lab + white/black/skin ratios + L/R asym (24-d)
      - arm  [36:96, 10:30] & [36:96, 68:88]: L/R upper/forearm sleeve stats + L/R asym (20-d)
      - head [2:28, 28:70]: hair/face/white-headband Lab descriptor (8-d)

    Returns:
      dict mapping {'shoe', 'shin', 'arm', 'head'} -> float32 feature vectors.
    """
    if body_rgb.shape[0] != 196 or body_rgb.shape[1] != 98:
        im = cv2.resize(body_rgb, (98, 196), interpolation=cv2.INTER_LINEAR)
    else:
        im = body_rgb

    # 1. Shoe band [166:194, 16:82] -> 24-d
    slab, shsv = _non_floor_pixels(
        im[166:194, 16:82], floor_lab=floor_lab, floor_tol=floor_tol, min_keep_frac=0.22, team_lab=team_lab
    )
    sat_w = np.clip((shsv[:, 1] - 45.0) / 155.0, 0.0, 1.0)
    hue_hist, _ = np.histogram(shsv[:, 0], bins=12, range=(0.0, 180.0), weights=sat_w)
    hue_hist = hue_hist / (len(shsv) + 1e-6)
    l_st = np.percentile(slab[:, 0], [15, 50, 85]) / 255.0
    a_st = (np.percentile(slab[:, 1], [15, 50, 85]) - 128.0) / 64.0
    b_st = (np.percentile(slab[:, 2], [15, 50, 85]) - 128.0) / 64.0
    shoe_vec = np.concatenate([
        hue_hist * 2.8,
        l_st, a_st, b_st,
        [
            float((shsv[:, 1] >= 85.0).mean()),
            float((slab[:, 0] <= 75.0).mean()),
            float((slab[:, 0] >= 185.0).mean()),
        ],
    ]).astype(np.float32)

    # 2. Shin / tights [120:166, 20:78] split into Left [20:49] and Right [49:78] -> 24-d
    def _shin_side(patch: np.ndarray) -> np.ndarray:
        plab, _ = _non_floor_pixels(
            patch, floor_lab=floor_lab, floor_tol=floor_tol, min_keep_frac=0.25, team_lab=team_lab
        )
        L, A, B = plab[:, 0], plab[:, 1], plab[:, 2]
        dark_r = float((L <= 80.0).mean())
        white_r = float(((L >= 170.0) & (np.abs(A - 128.0) <= 14.0) & (np.abs(B - 128.0) <= 16.0)).mean())
        skin_r = float(((A >= 133.0) & (B >= 133.0) & (L >= 65.0) & (L <= 195.0)).mean())
        return np.array([
            float(np.median(L)) / 255.0,
            float(np.median(A) - 128.0) / 40.0,
            float(np.median(B) - 128.0) / 40.0,
            dark_r, white_r, skin_r,
        ], dtype=np.float32)

    sL = _shin_side(im[120:166, 20:49])
    sR = _shin_side(im[120:166, 49:78])
    shin_vec = np.concatenate([sL, sR, 0.5 * (sL + sR), sL - sR]).astype(np.float32)

    # 3. L/R Arm sleeves [36:96, 10:30] & [36:96, 68:88] -> 20-d
    def _arm_sub(patch: np.ndarray) -> np.ndarray:
        plab, _ = _non_floor_pixels(
            patch, floor_lab=floor_lab, floor_tol=floor_tol, min_keep_frac=0.25, team_lab=team_lab
        )
        L, A, B = plab[:, 0], plab[:, 1], plab[:, 2]
        return np.array([
            float(np.median(L)) / 255.0,
            float(np.median(A) - 128.0) / 40.0,
            float(np.median(B) - 128.0) / 40.0,
            float((L <= 75.0).mean()),
            float(((L >= 175.0) & (np.abs(A - 128.0) <= 14.0)).mean()),
        ], dtype=np.float32)

    aL = np.concatenate([_arm_sub(im[36:66, 10:30]), _arm_sub(im[66:96, 10:30])])
    aR = np.concatenate([_arm_sub(im[36:66, 68:88]), _arm_sub(im[66:96, 68:88])])
    arm_vec = np.concatenate([0.5 * (aL + aR), aL - aR]).astype(np.float32)

    # 4. Head / hair / headband [2:28, 28:70] -> 8-d
    hpatch = cv2.cvtColor(im[2:28, 28:70], cv2.COLOR_RGB2LAB).astype(np.float32)
    top_h = hpatch[:13, :, :]
    face_h = hpatch[13:, :, :]
    L_th, A_th, B_th = top_h[:, :, 0], top_h[:, :, 1], top_h[:, :, 2]
    wb_band = float(((L_th >= 175.0) & (np.abs(A_th - 128.0) <= 14.0) & (np.abs(B_th - 128.0) <= 16.0)).mean())
    dark_hair = float((L_th <= 65.0).mean())
    face_med_l = float(np.median(face_h[:, :, 0]))
    top_med_l = float(np.median(L_th))
    head_vec = np.array([
        face_med_l / 255.0,
        float(np.median(face_h[:, :, 1]) - 128.0) / 40.0,
        float(np.median(face_h[:, :, 2]) - 128.0) / 40.0,
        float(np.percentile(hpatch[:, :, 0], 15)) / 255.0,
        float(np.percentile(hpatch[:, :, 0], 90)) / 255.0,
        wb_band * 2.5,
        dark_hair,
        (face_med_l - top_med_l) / 128.0,
    ], dtype=np.float32)

    return {"shoe": shoe_vec, "shin": shin_vec, "arm": arm_vec, "head": head_vec}


def estimate_segment_height_m(
    seg: Segment,
    fwd_h_map: dict[Any, Any],
    boxes_by_frame: dict[Any, Any],
    shot_focals: dict[int, float],
    fw: int,
    fh: int,
    cam_cache: dict[int, BallCamera] | None = None,
) -> tuple[float, bool]:
    """Estimate calibrated 3D physical player height (meters) via BallCamera pinhole decomposition.

    Evaluates clean, unoccluded, unclipped, upright frames of `seg` and returns the median
    standing height in meters plus a boolean validity flag.

    Inputs:
      seg: Segment with obs_list in (fi, bx, by, bw, bh, fx, fy, cx, cy, cf, est_fl) format
      fwd_h_map: {fi: 3x3 court-to-image floor homography}
      boxes_by_frame: {fi: {tid: (bx, by, bw, bh)}}
      shot_focals: {shot_idx: median pinhole focal length in pixels}
      fw, fh: image width and height in pixels
      cam_cache: optional mutable {fi: BallCamera} cache reused across segments
    Returns:
      (height_m in [1.55, 2.38], is_valid bool).
    """
    if not seg.obs_list or not fwd_h_map:
        return 2.00, False

    center = np.array([float(fw), float(fh)], dtype=np.float64) * 0.5
    focal = float(shot_focals.get(seg.shot_idx, 1.35 * fw))

    clean_obs: list[Any] = []
    for o in seg.obs_list:
        fi, bx, by, bw, bh, _, _, cx, cy, _, est_fl = o
        if est_fl != 0 or fi not in fwd_h_map:
            continue
        if bh < 38.0 or bw < 10.0:
            continue
        ar = bw / max(1.0, bh)
        if not (0.18 <= ar <= 0.72):
            continue
        if by < 6.0 or (by + bh) > (fh - 6.0):
            continue
        bmap = boxes_by_frame.get(fi)
        if bmap:
            my_b = (bx, by, bw, bh)
            if any(otid != seg.tid and box_iou(my_b, ob) > 0.12 for otid, ob in bmap.items()):
                continue
        clean_obs.append(o)

    if not clean_obs:
        return 2.00, False

    picks = np.linspace(0, len(clean_obs) - 1, min(25, len(clean_obs))).round().astype(int)
    heights: list[float] = []
    for pi in picks:
        fi, _, by, _, _, _, _, cx, cy, _, _ = clean_obs[int(pi)]
        cam = cam_cache.get(fi) if cam_cache is not None else None
        if cam is None:
            try:
                cam = BallCamera(fwd_h_map[fi], focal, center)
            except np.linalg.LinAlgError:
                continue
            if cam_cache is not None:
                cam_cache[fi] = cam
        p0 = cam.project_3d(float(cx), float(cy), 0.0)
        p2 = cam.project_3d(float(cx), float(cy), 2.0)
        px_per_2m = float(p0[1] - p2[1])
        if px_per_2m < 12.0 or not np.isfinite(px_per_2m):
            continue
        h_m = 2.0 * (float(p0[1]) - float(by)) / px_per_2m
        if 1.55 <= h_m <= 2.38:
            heights.append(float(h_m))

    if not heights:
        return 2.00, False
    return float(np.median(heights)), True


@torch.inference_mode()
def extract_dinov2_raw_embeddings(
    bodies_by_seg: dict[int, list[np.ndarray]],
    device: torch.device,
) -> dict[int, np.ndarray]:
    """Extract raw 6-band L2-normalized DINOv2 ViT-B/14 embeddings (6, 768) per segment."""
    if not bodies_by_seg:
        return {}
    t0 = time.perf_counter()
    env_local = os.environ.get("BASKETVISION_DINOV2_LOCAL_DIR", "").strip()
    local_candidates = [
        *([Path(env_local)] if env_local else []),
        Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main",
        Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main",
    ]
    hub_local = next((p for p in local_candidates if p.is_dir()), None)
    if hub_local is not None:
        dino = torch.hub.load(str(hub_local), "dinov2_vitb14", source="local", verbose=False).to(device).eval()
    else:
        allow_remote = os.environ.get("BASKETVISION_ALLOW_REMOTE_TORCH_HUB", "").strip().lower() in ("1", "true", "yes")
        if not allow_remote:
            raise RuntimeError(
                "Local DINOv2 torch.hub cache not found (checked "
                f"{', '.join(str(p) for p in local_candidates)}). "
                "Silent remote torch.hub.load is disabled by default; populate the local cache "
                "or set BASKETVISION_ALLOW_REMOTE_TORCH_HUB=1 to opt in explicitly."
            )
        remote_repo = os.environ.get("BASKETVISION_DINOV2_HUB_REPO", "facebookresearch/dinov2").strip() or "facebookresearch/dinov2"
        print(f"[Pass C v4 DINO] Explicitly opted in to remote torch.hub.load({remote_repo!r}).", flush=True)
        dino = torch.hub.load(remote_repo, "dinov2_vitb14", verbose=False).to(device).eval()

    mean_t = torch.tensor(DINO_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(DINO_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    sids = [sid for sid, bl in bodies_by_seg.items() if bl]
    flat_imgs: list[np.ndarray] = []
    slices: list[tuple[int, int, int]] = []
    cur = 0
    for sid in sids:
        bl = bodies_by_seg[sid]
        flat_imgs.extend(bl)
        slices.append((sid, cur, cur + len(bl)))
        cur += len(bl)

    all_feats = np.zeros((len(flat_imgs), 6, 768), dtype=np.float32)
    for st in range(0, len(flat_imgs), 48):
        ed = min(len(flat_imgs), st + 48)
        arr = np.stack(
            [
                cv2.resize(im, (98, 196), interpolation=cv2.INTER_LINEAR)
                if (im.shape[0] != 196 or im.shape[1] != 98)
                else im
                for im in flat_imgs[st:ed]
            ],
            axis=0,
        )
        x = torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        x = (x - mean_t) / std_t
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            fd = dino.forward_features(x)
            cls_tok = fd["x_norm_clstoken"].float()
            ptok = fd["x_norm_patchtokens"].float().view(-1, 14, 7, 768)[:, :, 1:6, :]
        bands = torch.stack([
            cls_tok,
            ptok[:, 0:2, :, :].mean(dim=(1, 2)),
            ptok[:, 2:5, :, :].mean(dim=(1, 2)),
            ptok[:, 5:8, :, :].mean(dim=(1, 2)),
            ptok[:, 8:11, :, :].mean(dim=(1, 2)),
            ptok[:, 11:14, :, :].mean(dim=(1, 2)),
        ], dim=1)
        bands = F.normalize(bands, dim=-1)
        all_feats[st:ed] = bands.cpu().numpy()

    raw_emb: dict[int, np.ndarray] = {}
    for sid, s0, s1 in slices:
        m = all_feats[s0:s1].mean(axis=0)
        n = np.linalg.norm(m, axis=-1, keepdims=True)
        raw_emb[sid] = (m / np.maximum(n, 1e-8)).astype(np.float32)

    del dino
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Pass C v4 DINO] Extracted 6-band DINOv2 for {len(raw_emb)} segments in {time.perf_counter() - t0:.1f}s", flush=True)
    return raw_emb


def whiten_team_features(
    segments: list[Segment],
    raw_dino: dict[int, np.ndarray],
    raw_parts: dict[int, dict[str, np.ndarray]],
    raw_heights: dict[int, tuple[float, bool]],
    raw_torso_emb: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Perform within-team shrinkage whitening, Z-score calibration, and multi-cue assembly.

    Fixes the raw team-centered DINOv2 scale mismatch (0.14 vs 0.44) by projecting each
    team's weighted 6-band embeddings into shrinkage-whitened PCA space AND computing
    each team's empirical pairwise cosine distribution (mu_pair, std_pair) for exact
    Z-score calibration.

    Inputs:
      segments: list of Segment objects
      raw_dino: {seg_id: (6, D_b) or (D,) float32 array}
      raw_parts: {seg_id: {'shoe', 'shin', 'arm', 'head'} -> float32}
      raw_heights: {seg_id: (height_m, is_valid)}
      raw_torso_emb: {seg_id: float32 vector}
    Returns:
      feat_bundle dict containing per-team whitened unified vectors `phi`, centered DINO
      vectors `dino_centered`, empirical cosine stats `dino_pair_stats`, normalized `parts`,
      `heights`, `torso_centered`, and `team_dim`.
    """
    seg_by_id = {s.seg_id: s for s in segments}
    z_dino: dict[int, np.ndarray] = {}
    dino_centered: dict[int, np.ndarray] = {}
    dino_pair_stats: dict[int, tuple[float, float]] = {}
    norm_parts: dict[int, dict[str, np.ndarray | None]] = {}
    torso_centered: dict[int, np.ndarray] = {}
    torso_pca: dict[int, np.ndarray] = {}
    team_dino_dim: dict[int, int] = {}
    team_torso_dim: dict[int, int] = {}

    bw = DINO_BAND_WEIGHTS / float(np.sum(DINO_BAND_WEIGHTS))

    for tm in (1, 2):
        # 1. Within-team shrinkage-whitened DINOv2 + empirical pairwise Z-score stats
        tm_d_sids = [sid for sid in raw_dino if sid in seg_by_id and seg_by_id[sid].team == tm]
        if tm_d_sids:
            sample0 = np.asarray(raw_dino[tm_d_sids[0]], dtype=np.float32)
            is_6band = sample0.ndim == 2 and sample0.shape[0] == len(DINO_BAND_WEIGHTS)
            if is_6band:
                stack = np.stack([np.asarray(raw_dino[sid], dtype=np.float32) for sid in tm_d_sids], axis=0)  # (N, 6, D)
                mu_b = stack.mean(axis=0)  # (6, D)
                c_b = stack - mu_b[None, :, :]
                c_b = c_b / np.maximum(np.linalg.norm(c_b, axis=-1, keepdims=True), 1e-8)
                # Band-weighted flat representation for PCA whitening & centered cosine
                flat = (c_b * np.sqrt(bw)[None, :, None]).reshape(len(tm_d_sids), -1)
                flat = flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-8)
                for idx, sid in enumerate(tm_d_sids):
                    dino_centered[sid] = flat[idx].astype(np.float32)
            else:
                stack = np.stack([np.asarray(raw_dino[sid], dtype=np.float32).reshape(-1) for sid in tm_d_sids], axis=0)
                mu_v = stack.mean(axis=0)
                flat = stack - mu_v[None, :]
                flat = flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-8)
                for idx, sid in enumerate(tm_d_sids):
                    dino_centered[sid] = flat[idx].astype(np.float32)

            n_tm = flat.shape[0]
            # Empirical off-diagonal pairwise cosine distribution for Z-score calibration
            if n_tm >= 3:
                sim_m = flat @ flat.T
                off = sim_m[~np.eye(n_tm, dtype=bool)]
                dino_pair_stats[tm] = (float(np.mean(off)), max(0.04, float(np.std(off))))
            else:
                dino_pair_stats[tm] = (0.0, 0.12)

            # Shrinkage PCA whitening: Xc = U S Vt -> project & scale by 1 / sqrt(S^2/N + lam)
            if n_tm >= 3:
                Xc = flat - flat.mean(axis=0, keepdims=True)
                U, S, _ = np.linalg.svd(Xc, full_matrices=False)
                d_keep = min(64, max(2, n_tm - 1), Xc.shape[1])
                eigs = (S[:d_keep] ** 2) / float(n_tm)
                shrink = 0.25 if n_tm < 25 else 0.15
                lam = max(1e-5, shrink * float(np.mean(eigs)))
                Z = U[:, :d_keep] * (S[:d_keep] / np.sqrt(eigs + lam))[None, :]
                Z = Z / np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-8)
                team_dino_dim[tm] = d_keep
                for idx, sid in enumerate(tm_d_sids):
                    z_dino[sid] = Z[idx].astype(np.float32)
            else:
                team_dino_dim[tm] = flat.shape[1]
                for idx, sid in enumerate(tm_d_sids):
                    z_dino[sid] = flat[idx].astype(np.float32)
        else:
            dino_pair_stats[tm] = (0.0, 0.12)
            team_dino_dim[tm] = 0

        # 2. Per-team Z-score standardization for anatomical parts
        part_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tm_p_sids = [sid for sid in raw_parts if sid in seg_by_id and seg_by_id[sid].team == tm]
        for pk in PART_KEYS:
            arr = [raw_parts[sid][pk] for sid in tm_p_sids if pk in raw_parts[sid] and raw_parts[sid][pk] is not None]
            if len(arr) >= 2:
                mat = np.stack(arr, axis=0).astype(np.float32)
                part_stats[pk] = (mat.mean(axis=0), np.maximum(mat.std(axis=0), 0.12))
            elif len(arr) == 1:
                part_stats[pk] = (np.zeros_like(arr[0], dtype=np.float32), np.ones_like(arr[0], dtype=np.float32))
        for sid in tm_p_sids:
            pn: dict[str, np.ndarray | None] = {}
            for pk in PART_KEYS:
                val = raw_parts[sid].get(pk)
                if val is None or pk not in part_stats:
                    pn[pk] = None
                else:
                    mu, sd = part_stats[pk]
                    z = np.clip((val - mu) / sd, -3.5, 3.5)
                    pn[pk] = _l2_normalize(z)
            norm_parts[sid] = pn

        # 3. Per-team centered torso structural embedding (PCA-16 for Ridge + full centered for cosine)
        tm_t_sids = [sid for sid in raw_torso_emb if sid in seg_by_id and seg_by_id[sid].team == tm]
        if len(tm_t_sids) >= 3:
            tmat = np.stack([_l2_normalize(raw_torso_emb[sid]) for sid in tm_t_sids], axis=0)
            tc = tmat - tmat.mean(axis=0, keepdims=True)
            tc = tc / np.maximum(np.linalg.norm(tc, axis=-1, keepdims=True), 1e-8)
            Ut, St, _ = np.linalg.svd(tc, full_matrices=False)
            dt = min(16, max(2, len(tm_t_sids) - 1), tc.shape[1])
            et = (St[:dt] ** 2) / float(len(tm_t_sids))
            lam_t = max(1e-5, 0.25 * float(np.mean(et)))
            Zt = Ut[:, :dt] * (St[:dt] / np.sqrt(et + lam_t))[None, :]
            Zt = Zt / np.maximum(np.linalg.norm(Zt, axis=-1, keepdims=True), 1e-8)
            team_torso_dim[tm] = dt
            for idx, sid in enumerate(tm_t_sids):
                torso_centered[sid] = tc[idx].astype(np.float32)
                torso_pca[sid] = Zt[idx].astype(np.float32)
        elif tm_t_sids:
            team_torso_dim[tm] = 0
            for sid in tm_t_sids:
                torso_centered[sid] = _l2_normalize(raw_torso_emb[sid])
        else:
            team_torso_dim[tm] = 0

    # Assemble unified per-segment multi-cue feature vector `phi` (same dim within each team)
    part_dims = {"shoe": 24, "shin": 24, "arm": 20, "head": 8}
    phi_by_seg: dict[int, np.ndarray] = {}
    team_phi_dim: dict[int, int] = {}

    for tm in (1, 2):
        d_dino = team_dino_dim[tm]
        d_torso = team_torso_dim[tm]
        d_tot = d_dino + sum(part_dims.values()) + 1 + d_torso
        team_phi_dim[tm] = d_tot

    for seg in segments:
        sid = seg.seg_id
        tm = seg.team
        has_any = (sid in z_dino) or (sid in norm_parts) or (sid in torso_pca)
        if not has_any:
            continue
        blocks: list[np.ndarray] = []
        d_dino = team_dino_dim[tm]
        if d_dino > 0:
            v_d = z_dino.get(sid)
            blocks.append((v_d * 1.00) if v_d is not None else np.zeros(d_dino, dtype=np.float32))
        pn = norm_parts.get(sid, {})
        for pk in PART_KEYS:
            pv = pn.get(pk)
            if pv is not None and len(pv) == part_dims[pk]:
                blocks.append(pv * PART_WEIGHTS[pk])
            else:
                blocks.append(np.zeros(part_dims[pk], dtype=np.float32))
        h_m, h_ok = raw_heights.get(sid, (2.00, False))
        h_z = float(np.clip((h_m - 2.00) / 0.12, -2.5, 2.5)) * 0.35 if h_ok else 0.0
        blocks.append(np.array([h_z], dtype=np.float32))
        d_torso = team_torso_dim[tm]
        if d_torso > 0:
            v_t = torso_pca.get(sid)
            blocks.append((v_t * 0.30) if v_t is not None else np.zeros(d_torso, dtype=np.float32))
        phi_by_seg[sid] = _l2_normalize(np.concatenate(blocks, axis=0))

    return {
        "phi": phi_by_seg,
        "z_dino": z_dino,
        "dino_centered": dino_centered,
        "dino_pair_stats": dino_pair_stats,
        "parts": norm_parts,
        "heights": raw_heights,
        "torso_centered": torso_centered,
        "team_phi_dim": team_phi_dim,
    }


def extract_multicue_features(
    segments: list[Segment],
    bodies_by_seg: dict[int, list[np.ndarray]],
    torsos_by_seg: dict[int, list[np.ndarray]],
    torso_emb_by_seg: dict[int, np.ndarray],
    fwd_h_map: dict[Any, Any],
    frame_tracks: dict[Any, Any],
    shots: list[Any],
    fw: int,
    fh: int,
    floor_lab: np.ndarray | None,
    floor_tol: float | np.ndarray,
    device: torch.device,
    cA: np.ndarray | None = None,
    cB: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract all 4 per-game appearance cues (DINOv2, body parts, 3D height, torso struct)."""
    t0 = time.perf_counter()
    raw_dino = extract_dinov2_raw_embeddings(bodies_by_seg, device)

    # (b) Anatomical part descriptors (element-wise median across clean body crops)
    seg_by_id_mc = {s.seg_id: s for s in segments}
    raw_parts: dict[int, dict[str, np.ndarray]] = {}
    for sid, blist in bodies_by_seg.items():
        if not blist:
            continue
        seg_mc = seg_by_id_mc.get(sid)
        t_lab_mc = (cA if seg_mc.team == 1 else cB) if seg_mc is not None else None
        p_lists: dict[str, list[np.ndarray]] = {pk: [] for pk in PART_KEYS}
        for im in blist:
            pd = extract_body_part_descriptors(
                im, floor_lab=floor_lab, floor_tol=floor_tol, team_lab=t_lab_mc
            )
            for pk in PART_KEYS:
                p_lists[pk].append(pd[pk])
        raw_parts[sid] = {
            pk: np.median(np.stack(p_lists[pk], axis=0), axis=0).astype(np.float32)
            for pk in PART_KEYS
            if p_lists[pk]
        }

    # (c) Calibrated 3D physical player height via BallCamera
    boxes_by_frame: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for fi, plist in frame_tracks.items():
        fi_i = int(fi)
        boxes_by_frame[fi_i] = {int(r[0]): (float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in plist}

    center = np.array([float(fw), float(fh)], dtype=np.float64) * 0.5
    shot_focals: dict[int, float] = {}
    for si, (s0, e0) in enumerate(shots):
        s_frames = [fi for fi in range(int(s0), int(e0) + 1) if fi in fwd_h_map]
        if s_frames:
            idxs = np.linspace(0, len(s_frames) - 1, min(180, len(s_frames))).round().astype(int)
            mats = [fwd_h_map[s_frames[int(i)]] for i in idxs]
            shot_focals[si] = BallCamera.focal_per_shot(mats, center, fw)
        else:
            shot_focals[si] = float(1.35 * fw)

    cam_cache: dict[int, BallCamera] = {}
    raw_heights: dict[int, tuple[float, bool]] = {}
    for seg in segments:
        raw_heights[seg.seg_id] = estimate_segment_height_m(
            seg, fwd_h_map, boxes_by_frame, shot_focals, fw, fh, cam_cache=cam_cache
        )

    # (d) Torso structural embedding (prefer ConvNeXt emb, fallback to structural descriptor)
    raw_torso: dict[int, np.ndarray] = dict(torso_emb_by_seg)
    for sid, tlist in torsos_by_seg.items():
        if sid not in raw_torso and tlist:
            d = extract_structural_torso_desc(tlist)
            if d is not None:
                raw_torso[sid] = d

    n_valid_h = sum(1 for _, ok in raw_heights.values() if ok)
    print(
        f"[Pass C v4 Feats] Multi-cue ready (dino={len(raw_dino)}, parts={len(raw_parts)}, "
        f"height3d={n_valid_h}/{len(segments)}, torso={len(raw_torso)}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {
        "raw_dino": raw_dino,
        "raw_parts": raw_parts,
        "raw_heights": raw_heights,
        "raw_torso": raw_torso,
    }
