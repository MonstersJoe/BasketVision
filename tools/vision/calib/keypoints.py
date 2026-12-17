"""Court keypoint ONNX inference, sub-pixel extraction, seed anchor loading, and 8-DOF homography solving."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .court_geometry import (
    COURT_VERTS,
    DEFAULT_COURT_L,
    DEFAULT_COURT_W,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT,
    STRIDE_HM,
    implied_focal_px,
    project_pts,
    sanity_check_h,
)
from .ptz_ba import decompose_h_pose

KP_W, KP_H = 896, 512
HM_ROWS, HM_COLS = 128, 224


def resolve_kp_model_path(kp_model_arg: str = "", models_dir: Path | None = None) -> Path:
    """Resolve court keypoint ONNX path: explicit --kp-model, else court_keypoints_v3 -> v2 -> v1.

    Inputs:
      kp_model_arg: optional explicit ONNX path override (''/'auto' for auto-resolution,
                    or absolute / CWD-relative / project-relative path).
      models_dir: optional models directory (defaults to ``bin/data/models``).
    Returns:
      Resolved ``Path`` to the highest-priority existing court keypoint ONNX model.
    """
    arg = str(kp_model_arg or "").strip()
    if arg.lower() not in ("", "auto"):
        p = Path(arg)
        if p.is_absolute():
            return p
        return p.resolve() if p.is_file() else (PROJECT / p)
    base = Path(models_dir) if models_dir is not None else (PROJECT / "bin" / "data" / "models")
    for fname in ("court_keypoints_v3.onnx", "court_keypoints_v2.onnx", "court_keypoints.onnx"):
        cand = base / fname
        if cand.is_file():
            return cand
    return base / "court_keypoints.onnx"


def compute_seed_anchor_h(
    points: list[Any],
    fw: int,
    fh: int,
    court_verts: np.ndarray = COURT_VERTS,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> dict[str, Any] | None:
    """Compute a validated court-to-image homography H0 from 4+ manual/seed ``[kp_idx, x, y]`` correspondences.

    Inputs:
      points: sequence of ``[kp_idx, x, y]`` where ``kp_idx`` indexes ``court_verts`` (0..32)
        and ``(x, y)`` are image pixel coordinates in ``(fw, fh)``.
      fw, fh: video frame dimensions in pixels.
      court_verts: canonical 33-point court coordinates in meters, shape ``(33, 2)``.
      court_l, court_w: court length and width in meters.
    Returns:
      Anchor dict ``{'H', 'rms', 'quality', 'n_inliers', 'wspan', 'hspan', 'cpts', 'ipts', 'f_est', 'R', 'C_rh'}``
      when valid under ``sanity_check_h()``, or ``None`` if insufficient/degenerate.
    """
    c_list: list[np.ndarray] = []
    i_list: list[list[float]] = []
    seen_kps: set[int] = set()
    n_verts = len(court_verts)
    for item in points or []:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        try:
            kidx = int(item[0])
            px = float(item[1])
            py = float(item[2])
        except (TypeError, ValueError):
            continue
        if not (0 <= kidx < n_verts) or kidx in seen_kps:
            continue
        if not (math.isfinite(px) and math.isfinite(py)):
            continue
        seen_kps.add(kidx)
        c_list.append(court_verts[kidx])
        i_list.append([px, py])

    if len(c_list) < 4:
        return None
    cpts = np.asarray(c_list, dtype=np.float32)
    ipts = np.asarray(i_list, dtype=np.float32)

    H: np.ndarray | None = None
    in_c = cpts
    in_i = ipts
    if len(cpts) >= 5:
        H_r, mask = cv2.findHomography(cpts, ipts, cv2.USAC_MAGSAC, 6.0, maxIters=1500)
        if H_r is not None and mask is not None:
            inl = mask.ravel().astype(bool)
            if int(np.sum(inl)) >= 4:
                in_c = cpts[inl]
                in_i = ipts[inl]
                H_ref, _ = cv2.findHomography(in_c, in_i, 0)
                if H_ref is not None and sanity_check_h(H_ref, fw, fh, court_l=court_l, court_w=court_w):
                    H = H_ref
                elif sanity_check_h(H_r, fw, fh, court_l=court_l, court_w=court_w):
                    H = H_r
    if H is None:
        H_dlt, _ = cv2.findHomography(cpts, ipts, 0)
        if H_dlt is None or not sanity_check_h(H_dlt, fw, fh, court_l=court_l, court_w=court_w):
            return None
        H = H_dlt
        in_c = cpts
        in_i = ipts

    if abs(float(H[2, 2])) < 1e-12:
        return None
    H = (H / H[2, 2]).astype(np.float64)
    pred = project_pts(in_c, H)
    if not np.all(np.isfinite(pred)):
        return None
    err = np.linalg.norm(pred - in_i.astype(np.float64), axis=1)
    rms = float(np.sqrt(np.mean(err ** 2)))
    if not math.isfinite(rms) or rms > 20.0:
        return None

    wspan = float(in_i[:, 0].max() - in_i[:, 0].min())
    hspan = float(in_i[:, 1].max() - in_i[:, 1].min())
    n_inl = int(len(in_c))
    f_est = implied_focal_px(H, fw, fh)
    f_use = float(f_est) if (f_est is not None and 0.45 * fw <= f_est <= 5.5 * fw) else float(1.9 * fw)
    R_d, C_rh_d = decompose_h_pose(H, f_use, fw, fh, court_l=court_l, court_w=court_w)
    quality = max(12.0, n_inl * max(0.25, wspan / max(fw, 1)) * max(0.12, hspan / max(fh, 1)) / max(0.8, rms) * 4.0)
    return {
        "H": H,
        "rms": rms,
        "quality": float(quality),
        "n_inliers": n_inl,
        "wspan": wspan,
        "hspan": hspan,
        "cpts": in_c.astype(np.float64),
        "ipts": in_i.astype(np.float64),
        "f_est": f_use,
        "R": R_d,
        "C_rh": C_rh_d,
    }


def load_seed_anchors(
    seed_anchors_path: Path | str,
    fw: int,
    fh: int,
    court_verts: np.ndarray = COURT_VERTS,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> dict[int, dict[str, Any]]:
    """Load and solve optional ``--seed-anchors`` JSON of ``[{frame: int, points: [[kp_idx, x, y], ...]}]``.

    Returns:
      Dict mapping integer video frame index -> validated seed anchor dict from ``compute_seed_anchor_h()``.
    """
    p = Path(seed_anchors_path)
    if not p.is_absolute():
        p = (PROJECT / p) if (PROJECT / p).is_file() else p.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Seed anchors JSON not found: {seed_anchors_path}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("anchors") or raw.get("seed_anchors") or []
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Seed anchors JSON must be a list or dict with 'anchors', got {type(raw).__name__}")

    out: dict[int, dict[str, Any]] = {}
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict) or "frame" not in entry or "points" not in entry:
            print(f"[P3 Seed] Skipping malformed seed anchor #{idx}", flush=True)
            continue
        try:
            fi = int(entry["frame"])
        except (TypeError, ValueError):
            continue
        solved = compute_seed_anchor_h(
            entry["points"], fw, fh,
            court_verts=court_verts, court_l=court_l, court_w=court_w,
        )
        if solved is None:
            print(f"[P3 Seed] WARNING: seed anchor frame={fi} failed DLT/sanity validation; skipped", flush=True)
            continue
        solved["frame"] = fi
        out[fi] = solved
    return out


def load_kp_session(model_path: Path) -> Any:
    """Load court keypoint ONNX model with CUDAExecutionProvider (CPU fallback) and log model filename."""
    import torch  # noqa: F401
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=[
            (
                "CUDAExecutionProvider",
                {
                    "gpu_mem_limit": int(2.0 * 1024**3),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
            "CPUExecutionProvider",
        ],
    )
    print(f"[P3 Calib v4] {model_path.name} provider: {sess.get_providers()[0]}", flush=True)
    return sess


def prep_kp(bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Letterbox and ImageNet-normalize a BGR frame for court_keypoints.onnx; returns (blob, scale, left, top)."""
    h, w = bgr.shape[:2]
    r = min(KP_W / w, KP_H / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    res = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left = int(round((KP_W - nw) / 2.0 - 0.1))
    top = int(round((KP_H - nh) / 2.0 - 0.1))
    canvas = np.full((KP_H, KP_W, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = res
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray((x - IMAGENET_MEAN) / IMAGENET_STD), r, left, top


def extract_kp_subpix(
    hm: np.ndarray,
    vis: np.ndarray,
    r: float,
    left: int,
    top: int,
    fw: int,
    fh: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 3x3 sub-pixel refined keypoint coordinates (pixels), sigmoid probabilities, and in-frame mask."""
    probs = (1.0 / (1.0 + np.exp(-np.clip(vis.reshape(-1), -20.0, 20.0)))).astype(np.float32)
    hm3 = hm.reshape(33, HM_ROWS, HM_COLS)
    hm_flat = hm3.reshape(33, HM_ROWS * HM_COLS)
    argmax_idx = np.argmax(hm_flat, axis=1)
    hy = (argmax_idx // HM_COLS).astype(np.float64)
    hx = (argmax_idx % HM_COLS).astype(np.float64)

    for k in range(33):
        cx_i, cy_i = int(hx[k]), int(hy[k])
        if 1 <= cx_i < HM_COLS - 1 and 1 <= cy_i < HM_ROWS - 1:
            patch = hm3[k, cy_i - 1:cy_i + 2, cx_i - 1:cx_i + 2].astype(np.float64)
            patch = np.maximum(0.0, patch - patch.min())
            s = patch.sum()
            if s > 1e-8:
                dx = (patch[:, 2].sum() - patch[:, 0].sum()) / s
                dy = (patch[2, :].sum() - patch[0, :].sum()) / s
                hx[k] += np.clip(dx, -0.5, 0.5)
                hy[k] += np.clip(dy, -0.5, 0.5)

    ix = ((hx * STRIDE_HM - left) / r).astype(np.float32)
    iy = ((hy * STRIDE_HM - top) / r).astype(np.float32)
    inside = (ix >= 0.0) & (ix < fw) & (iy >= 0.0) & (iy < fh)
    return ix, iy, probs, inside


def solve_frame_h_from_kps(
    ix: np.ndarray,
    iy: np.ndarray,
    probs: np.ndarray,
    inside: np.ndarray,
    fw: int,
    fh: int,
    strict: bool = True,
    court_verts: np.ndarray = COURT_VERTS,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> tuple[np.ndarray | None, float, float, int, float, float, np.ndarray | None, np.ndarray | None]:
    """Solve 8-DOF court-to-image homography (meters -> pixels) from sub-pixel keypoints with spread & C++ gates.

    Returns:
        (H, rms_px, quality, n_inliers, wspan_px, hspan_px, inl_court_pts, inl_img_pts) or (None, -1, 0, 0, 0, 0, None, None).
    """
    min_inl = 7 if strict else 5
    max_rms = 6.5 if strict else 12.0
    min_wspan = 0.30 * fw if strict else 0.18 * fw
    min_hspan = 0.11 * fh if strict else 0.07 * fh

    for thr in (0.58, 0.48, 0.38):
        sel = (probs >= thr) & inside
        if int(np.sum(sel)) < max(6, min_inl):
            continue
        cpts = court_verts[sel]
        ipts = np.stack([ix[sel], iy[sel]], axis=1).astype(np.float32)
        H, mask = cv2.findHomography(cpts, ipts, cv2.USAC_MAGSAC, 5.0, maxIters=1500)
        if H is None or mask is None:
            continue
        inl = mask.ravel().astype(bool)
        n_inl = int(np.sum(inl))
        if n_inl < min_inl:
            continue
        in_c = cpts[inl]
        in_i = ipts[inl]
        wspan = float(in_i[:, 0].max() - in_i[:, 0].min())
        hspan = float(in_i[:, 1].max() - in_i[:, 1].min())
        if wspan < min_wspan or hspan < min_hspan:
            continue
        H_ref, _ = cv2.findHomography(in_c, in_i, 0)
        if H_ref is not None and sanity_check_h(H_ref, fw, fh, court_l=court_l, court_w=court_w):
            H = H_ref
        elif not sanity_check_h(H, fw, fh, court_l=court_l, court_w=court_w):
            continue
        pred = project_pts(in_c, H)
        if not np.all(np.isfinite(pred)):
            continue
        err = np.linalg.norm(pred - in_i.astype(np.float64), axis=1)
        rms = float(np.sqrt(np.mean(err ** 2)))
        if rms <= max_rms:
            H = H / H[2, 2]
            quality = n_inl * (wspan / fw) * (hspan / fh) / max(1.0, rms)
            return H, rms, quality, n_inl, wspan, hspan, in_c.astype(np.float64), in_i.astype(np.float64)
    return None, -1.0, 0.0, 0, 0.0, 0.0, None, None
