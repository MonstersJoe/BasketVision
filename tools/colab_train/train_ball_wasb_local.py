"""Local RTX 5060 (8 GB) & Colab T4 (16 GB) Trainer for WASB-3F Temporal Basketball v2.

Trains/fine-tunes the 3-frame temporal basketball heatmap detector (`WASB-3F v2`) with:
  1. Auto-adapted VRAM batching (no `vram_gb >= 10.0` assert):
       - <= 9.5 GB (RTX 5060 8 GB): batch_size=8, grad_accum=2 (effective batch=16)
       - >= 12.0 GB (Colab T4 16 GB): batch_size=16, grad_accum=1
  2. Multi-stride temporal sampling (`step in {2, 3}` on 60fps sources via `triplets_by_step`)
     so one model covers `33.3 ms` (30/60fps) AND `40-50 ms` (24/25/50fps) inference intervals.
  3. Mined `neg_noball` / `neg_hard_fp` / `neg_cutaway` hard negatives + rim/head/shoe/warm-floor
     `hard_neg_xy` penalty spots + strong multi-arena floor/color jitter eliminating warmth bias.
  4. Arena-balanced sampling (`WeightedRandomSampler`) and strict arena-disjoint validation check.
  5. Strict drop-in FP32 ONNX export (`ball_temporal_wasb3f_v2.onnx`, opset 17):
       - Input : `frames`  (B, 9, 288, 512) float32 in [0, 1]
       - Output: `heatmap` (B, 1, 288, 512) float32 logits
     Immediately validated via `onnx.checker` and `onnxruntime`.

Usage:
  python tools/colab_train/train_ball_wasb_local.py \\
      --data-dir obj/colab_datasets/ball_temporal_ds \\
      --work-dir obj/local_train/wasb3f_v2_work \\
      --init-ckpt auto \\
      --output-onnx bin/data/models/ball_temporal_wasb3f_v2.onnx \\
      --epochs 25
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, default_collate

COLAB_DIR = Path(__file__).resolve().parent
PROJECT = COLAB_DIR.parents[1] if len(COLAB_DIR.parents) >= 2 else COLAB_DIR
DEFAULT_BALL_INIT = PROJECT / "obj" / "local_train" / "ball_out" / "best_wasb3f.pt"
PROTECTED_ONNX_NAMES = {"court_keypoints.onnx", "yolov8n.onnx"}
WASDAL_SEG_PARENT_CLIP = "2025-01-27-was-vs-dal"
WASDAL_SEG_EXCLUDED_WINDOW = (134500, 138800)
DEFAULT_FORBIDDEN_TEST_ARENAS: frozenset[str] = frozenset({"DET", "PHX", "MEM", "SAC"})


def load_forbidden_test_arenas(manifest_path: Path | None = None) -> frozenset[str]:
    """Load held-out unseen `test` arena IDs from `Dataset/nba_2025_multi/manifest.json` with fallback."""
    candidates: list[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    candidates.extend([
        PROJECT / "Dataset" / "nba_2025_multi" / "manifest.json",
        Path("Dataset/nba_2025_multi/manifest.json"),
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                doc = json.loads(cand.read_text(encoding="utf-8"))
                arenas: set[str] = set()
                for c in doc.get("clips", []):
                    if str(c.get("split", "")).strip().lower() == "test":
                        a = str(c.get("arena_id", "")).strip().upper()
                        if a:
                            arenas.add(a)
                for a in doc.get("splits", {}).get("test_arenas", []):
                    s = str(a).strip().upper()
                    if s:
                        arenas.add(s)
                if arenas:
                    return frozenset(arenas)
            except Exception:
                pass
    return DEFAULT_FORBIDDEN_TEST_ARENAS


FORBIDDEN_TEST_ARENAS: frozenset[str] = load_forbidden_test_arenas()

DEFAULT_CFG: dict[str, Any] = {
    "img_w": 512,
    "img_h": 288,
    "gauss_sigma": 2.8,
    "base_channels": 24,
    "epochs": 30,
    "batch_size": 0,          # 0 = auto (8/accum=2 on <=9.5GB, 16/accum=1 on 12-19GB T4, 24/accum=1 on >=20GB L4/A100)
    "grad_accum": 0,
    "num_workers": -1,        # -1 = auto (0 on Windows; 4 on Linux >=20GB L4; 2 on Linux T4)
    "lr": 1.0e-3,
    "min_lr": 2.5e-5,
    "weight_decay": 1e-4,
    "warmup_epochs": 2,
    "grad_clip": 5.0,
    "use_amp_fp16": True,
    # Loss weights (hard-negative + rim/head/shoe/warm-floor FP suppression)
    "focal_alpha": 2.0,
    "focal_beta": 4.0,
    "hard_neg_triplet_weight": 4.0,
    "fp_spot_weight": 10.0,
    "fp_spot_radius_px": 10.0,
    "mse_aux_weight": 1.5,
    # Multi-arena & multi-fps generalization
    "arena_balance_alpha": 0.80,
    "oversample_30fps": 2.0,
    "floor_hue_aug_prob": 0.40,
    "eval_conf_thr": 0.50,
    "loc_acc_radius_px": 5.0,
    "seed": 42,
}


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def detect_gpu_and_batch_config(
    device: torch.device,
    batch_size: int = 0,
    grad_accum: int = 0,
    vram_gb_override: float | None = None,
) -> tuple[int, int, float]:
    """Auto-select `(batch_size, grad_accum, vram_gb)` across 3 GPU tiers (8 GB RTX 5060, 16 GB T4, >=20 GB L4/A100)."""
    vram_gb = 0.0
    if vram_gb_override is not None:
        vram_gb = float(vram_gb_override)
    elif device.type == "cuda" and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)

    if device.type == "cuda" and vram_gb > 0.0:
        if vram_gb <= 9.5 and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
        if batch_size <= 0:
            if vram_gb >= 20.0:
                batch_size = 24
            elif vram_gb >= 12.0:
                batch_size = 16
            else:
                batch_size = 8
        if grad_accum <= 0:
            grad_accum = 2 if vram_gb <= 9.5 else 1
    else:
        if batch_size <= 0:
            batch_size = 2
        if grad_accum <= 0:
            grad_accum = 1
    return int(batch_size), int(grad_accum), float(vram_gb)


def detect_num_workers(
    device: torch.device,
    vram_gb: float,
    requested_workers: int = -1,
    is_windows: bool | None = None,
) -> int:
    """Select DataLoader worker count: 0 on Windows; explicit `--num-workers N` respected on Linux; auto (`-1`) clamped to <= 2 on Linux."""
    win = (os.name == "nt") if is_windows is None else bool(is_windows)
    if win:
        return 0
    if requested_workers >= 0:
        return int(requested_workers)
    if device.type != "cuda":
        return 0
    # Auto mode clamps Linux workers to <= 2 to stay safely inside container RAM limits;
    # callers on high-RAM L4 VMs can explicitly pass --num-workers 4.
    return 2


def extract_dataset_zip(zip_path: Path, data_root: Path) -> Path:
    """Extract a dataset ZIP cleanly into `data_root` (handles both nested `dir/train.jsonl` and flat `train.jsonl`)."""
    import zipfile

    zip_path = Path(zip_path)
    data_root = Path(data_root)
    if (data_root / "train.jsonl").is_file():
        return data_root
    data_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist()]
        has_root_prefix = any(n.startswith(f"{data_root.name}/") for n in names)
        dest = data_root.parent if has_root_prefix else data_root
        print(f"[WASB-3F] Extracting {zip_path} -> {dest} ...", flush=True)
        zf.extractall(dest)
    if (data_root / "train.jsonl").is_file():
        return data_root
    matches = sorted(data_root.rglob("train.jsonl"))
    if matches:
        return matches[0].parent
    return data_root


def resolve_amp_dtype(device: torch.device, amp_dtype_str: str = "auto", use_amp: bool = True) -> torch.dtype | None:
    if (not use_amp) or device.type != "cuda" or amp_dtype_str == "fp32":
        return None
    if amp_dtype_str == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if amp_dtype_str == "fp16":
        return torch.float16
    cc_major, _ = torch.cuda.get_device_capability(0)
    if cc_major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _amp_autocast(enabled: bool, device: torch.device, amp_dtype: torch.dtype | None = torch.float16):
    use = bool(enabled and device.type == "cuda" and amp_dtype is not None)
    dt = amp_dtype if amp_dtype is not None else torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=use, dtype=dt)
    return torch.cuda.amp.autocast(enabled=use, dtype=dt)


def _make_grad_scaler(enabled: bool, device: torch.device, amp_dtype: torch.dtype | None = torch.float16):
    use = bool(enabled and device.type == "cuda" and amp_dtype == torch.float16)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use)
    return torch.cuda.amp.GradScaler(enabled=use)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Dataset + Multi-Stride + Multi-Arena Floor/Color Augmentations
# ---------------------------------------------------------------------------
def render_gaussian_heatmap(h: int, w: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    """Render a peak-normalized 2D Gaussian heatmap (max == 1.0) centered at sub-pixel (cx, cy)."""
    hm = np.zeros((h, w), dtype=np.float32)
    rad = int(math.ceil(3.5 * sigma))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - rad), min(w, ix + rad + 1)
    y0, y1 = max(0, iy - rad), min(h, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return hm
    xs = np.arange(x0, x1, dtype=np.float32) - float(cx)
    ys = np.arange(y0, y1, dtype=np.float32) - float(cy)
    xx, yy = np.meshgrid(xs, ys)
    hm[y0:y1, x0:x1] = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    hm_max = hm.max()
    if hm_max > 0.0:
        hm /= hm_max
    return hm


def apply_directional_motion_blur(img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Apply a linear directional motion blur kernel to simulate whip pans and fast passes."""
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


_U8_RAMP = np.arange(256, dtype=np.float32)


def apply_consistent_floor_color_jitter(
    imgs: list[np.ndarray],
    bxy: list[float] | None = None,
    strong_floor_shift: bool = False,
    rng: random.Random | None = None,
    cool_wb_prob: float = 0.35,
) -> list[np.ndarray]:
    """Temporally consistent photometric + multi-arena floor hue shift across all 3 frames.

    Includes:
      - Cool/desaturated white-balance shift (blue-channel boost + orange-chroma damping,
        simulating cool grey NBA Cup courts like SAC).
      - Dark-arena photometric gamma jitter (`0.65..1.25`, simulating dim arenas like DET).
      - Multi-arena floor hue/saturation/value shifts when `strong_floor_shift=True`.

    Shifts all 3 frames uniformly without any `bxy`-centered exemption halo so ground-truth ball
    coordinates are NEVER leaked into the input image (fixes P1-12 shortcut leakage).
    """
    _ = bxy  # Intentionally unused: never leak GT coordinates into input appearance
    r = rng if rng is not None else random
    alpha = r.uniform(0.80, 1.22)
    beta = r.uniform(-14.0, 14.0)
    gamma = r.uniform(0.65, 1.25)
    inv_gamma = 1.0 / gamma
    cool_mode = r.random() < float(cool_wb_prob)

    if cool_mode:
        # Cool/desaturated broadcast cast: damp red/orange chroma, boost blue channel
        h_shift = r.randint(-12, 12)
        s_mult = r.uniform(0.42, 0.82)
        v_mult = r.uniform(0.78, 1.00)
        wb = np.array([r.uniform(0.76, 0.94), r.uniform(0.92, 1.04), r.uniform(1.06, 1.28)], dtype=np.float32)
        floor_hue_delta = r.choice([r.randint(85, 125), r.randint(-20, 20)])
        floor_sat_mult = r.uniform(0.12, 0.55) if strong_floor_shift else 1.0
        floor_val_mult = r.uniform(0.65, 1.05) if strong_floor_shift else 1.0
    else:
        h_shift = r.randint(-14, 14)
        s_mult = r.uniform(0.68, 1.32)
        v_mult = 1.0
        wb = np.array([r.uniform(0.88, 1.12), r.uniform(0.93, 1.07), r.uniform(0.88, 1.14)], dtype=np.float32)
        if strong_floor_shift and r.random() < 0.25:
            # Desaturated slate/charcoal/grey court variant
            floor_hue_delta = r.randint(-20, 20)
            floor_sat_mult = r.uniform(0.15, 0.55)
            floor_val_mult = r.uniform(0.55, 0.95)
        else:
            floor_hue_delta = r.choice([r.randint(-90, -24), r.randint(24, 90), r.randint(-10, 8)])
            floor_sat_mult = r.uniform(0.85, 1.85) if strong_floor_shift else 1.0
            floor_val_mult = r.uniform(0.65, 1.15) if strong_floor_shift else 1.0

    # Apply photometric gamma (gamma < 1.0 darkens midtones for dim arenas; > 1.0 brightens)
    # followed by channel white-balance & contrast/offset uniformly via a single 256-entry LUT.
    gamma_ramp = np.power(_U8_RAMP * (1.0 / 255.0), inv_gamma) * 255.0
    lut_rgb = np.empty((256, 1, 3), dtype=np.uint8)
    for c in range(3):
        lut_rgb[:, 0, c] = np.clip(np.round(gamma_ramp * (alpha * float(wb[c])) + beta), 0.0, 255.0).astype(np.uint8)

    lut_hsv_base = np.empty((256, 1, 3), dtype=np.uint8)
    lut_hsv_base[:, 0, 0] = ((_U8_RAMP + h_shift) % 180.0).astype(np.uint8)
    lut_hsv_base[:, 0, 1] = np.clip(_U8_RAMP * s_mult, 0.0, 255.0).astype(np.uint8)
    lut_hsv_base[:, 0, 2] = np.clip(_U8_RAMP * v_mult, 0.0, 255.0).astype(np.uint8)

    lut_hsv_floor: np.ndarray | None = None
    if strong_floor_shift:
        lut_hsv_floor = np.empty((256, 1, 3), dtype=np.uint8)
        lut_hsv_floor[:, 0, 0] = (((_U8_RAMP + floor_hue_delta) % 180.0 + h_shift) % 180.0).astype(np.uint8)
        lut_hsv_floor[:, 0, 1] = np.clip(np.clip(_U8_RAMP * floor_sat_mult, 0.0, 255.0) * s_mult, 0.0, 255.0).astype(np.uint8)
        lut_hsv_floor[:, 0, 2] = np.clip(np.clip(_U8_RAMP * floor_val_mult, 0.0, 255.0) * v_mult, 0.0, 255.0).astype(np.uint8)

    out_imgs: list[np.ndarray] = []
    for im in imgs:
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        out_hsv = cv2.LUT(hsv, lut_hsv_base)
        if strong_floor_shift and lut_hsv_floor is not None:
            hsv_fl = cv2.LUT(hsv, lut_hsv_floor)
            fmask_u8 = (((hsv[:, :, 1] > 32) & (hsv[:, :, 2] > 65))).astype(np.uint8)
            cv2.copyTo(hsv_fl, fmask_u8, out_hsv)
        im_j = cv2.LUT(cv2.cvtColor(out_hsv, cv2.COLOR_HSV2RGB), lut_rgb)
        out_imgs.append(im_j)
    return out_imgs


class BallTemporalDataset(Dataset):
    """3-frame temporal basketball dataset supporting multi-fps `triplets_by_step` (`step in {2, 3}`)."""

    def __init__(self, rows: list[dict], data_root: Path, cfg: dict[str, Any], is_train: bool = True, eval_step: str | None = None):
        self.rows = rows
        self.data_root = Path(data_root)
        self.cfg = cfg
        self.is_train = is_train
        self.eval_step = eval_step
        self.seed = int(cfg.get("seed", 42))
        self.epoch = 0
        self.w = int(cfg["img_w"])
        self.h = int(cfg["img_h"])
        self.sigma = float(cfg["gauss_sigma"])
        self.floor_hue_aug_prob = float(cfg.get("floor_hue_aug_prob", 0.40))

    def set_epoch(self, epoch: int) -> None:
        """Advance per-epoch deterministic augmentation seed."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _read_rgb(self, rel_or_abs: str, rec: dict) -> np.ndarray:
        if rec.get("abs_paths"):
            p = Path(rel_or_abs)
        else:
            base = Path(rec["base_dir"]) if "base_dir" in rec else self.data_root
            p = base / rel_or_abs
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read ball frame: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != self.w or rgb.shape[0] != self.h:
            rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return rgb

    def _select_frame_paths(self, rec: dict, rng: random.Random | None = None) -> list[str]:
        r = rng if rng is not None else random
        by_step = rec.get("triplets_by_step")
        if isinstance(by_step, dict) and by_step:
            if not self.is_train:
                if self.eval_step and str(self.eval_step) in by_step:
                    return list(by_step[str(self.eval_step)])
                return list(rec["frames"])
            # Training: randomly sample across exported multi-fps steps (e.g. step=2 [33.3ms] & step=3 [50ms])
            steps = sorted(by_step.keys(), key=lambda s: int(s))
            if len(steps) == 1:
                return list(by_step[steps[0]])
            # Prefer step=2 (55%) & step=3 (45%) when both present on 60fps sources
            if "2" in by_step and "3" in by_step and len(steps) == 2:
                chosen = "2" if r.random() < 0.55 else "3"
                return list(by_step[chosen])
            return list(by_step[r.choice(steps)])
        return list(rec["frames"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.get_with_rng(idx, rng=None)

    def get_with_rng(self, idx: int, rng: random.Random | None = None) -> dict[str, Any]:
        rec = self.rows[idx]
        r = rng if rng is not None else random.Random(self.seed + self.epoch * max(1, len(self.rows)) + idx)
        frame_paths = self._select_frame_paths(rec, rng=r)
        imgs = [self._read_rgb(fp, rec) for fp in frame_paths]
        has_ball = int(rec["has_ball"])
        bxy = list(rec["ball_xy"]) if (has_ball == 1 and rec.get("ball_xy") is not None) else None
        hard_negs = [list(pt) for pt in rec.get("hard_neg_xy", [])]

        if self.is_train:
            # 1. Temporal reversal (f2, f1, f0): center frame f1 stays invariant
            if r.random() < 0.5:
                imgs = [imgs[2], imgs[1], imgs[0]]

            # 2. Horizontal flip with exact x -> (W - 1 - x) coordinate swap
            if r.random() < 0.5:
                imgs = [np.ascontiguousarray(im[:, ::-1, :]) for im in imgs]
                if bxy is not None:
                    bxy[0] = (self.w - 1.0) - bxy[0]
                hard_negs = [[(self.w - 1.0) - hx, hy] for hx, hy in hard_negs]

            # 3. Temporally consistent scale + translation
            if r.random() < 0.65:
                sc = r.uniform(0.88, 1.12)
                tx = r.uniform(-0.06, 0.06) * self.w
                ty = r.uniform(-0.06, 0.06) * self.h
                cx0, cy0 = self.w * 0.5, self.h * 0.5
                M = np.array(
                    [[sc, 0.0, (1.0 - sc) * cx0 + tx], [0.0, sc, (1.0 - sc) * cy0 + ty]],
                    dtype=np.float32,
                )
                imgs = [
                    cv2.warpAffine(im, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
                    for im in imgs
                ]
                if bxy is not None:
                    nx = sc * bxy[0] + M[0, 2]
                    ny = sc * bxy[1] + M[1, 2]
                    if 2.0 <= nx <= self.w - 3.0 and 2.0 <= ny <= self.h - 3.0:
                        bxy = [float(nx), float(ny)]
                    else:
                        bxy = None
                        has_ball = 0
                new_hn = []
                for hx, hy in hard_negs:
                    nhx = sc * hx + M[0, 2]
                    nhy = sc * hy + M[1, 2]
                    if 0.0 <= nhx < self.w and 0.0 <= nhy < self.h:
                        new_hn.append([float(nhx), float(nhy)])
                hard_negs = new_hn

            # 4. Photometric + multi-arena warm/NBA Cup floor color shift (uniform, zero GT leakage)
            if r.random() < 0.85:
                strong_fl = (r.random() < self.floor_hue_aug_prob)
                imgs = apply_consistent_floor_color_jitter(imgs, bxy=None, strong_floor_shift=strong_fl, rng=r)

            # 5. Directional motion blur
            if r.random() < 0.25:
                ks = r.choice([3, 5, 7])
                ang = r.uniform(-25.0, 25.0)
                imgs = [apply_directional_motion_blur(im, ks, ang) for im in imgs]

            # 6. Random cutout (never hides GT ball center)
            if r.random() < 0.35:
                for _ in range(r.randint(1, 3)):
                    cw = r.randint(14, 52)
                    ch = r.randint(14, 44)
                    x0 = r.randint(0, self.w - cw)
                    y0 = r.randint(0, self.h - ch)
                    if bxy is not None:
                        if (x0 - 8 <= bxy[0] <= x0 + cw + 8) and (y0 - 8 <= bxy[1] <= y0 + ch + 8):
                            continue
                    fill_col = tuple(int(r.randint(20, 220)) for _ in range(3))
                    for im in imgs:
                        im[y0:y0 + ch, x0:x0 + cw] = fill_col

            # 7. Synthetic static orange/skin/shoe distractors across ALL 3 frames (trains temporal FP rejection)
            if r.random() < 0.30:
                for _ in range(r.randint(1, 2)):
                    sx = r.uniform(20.0, self.w - 20.0)
                    sy = r.uniform(16.0, self.h - 20.0)
                    if bxy is None or math.hypot(sx - bxy[0], sy - bxy[1]) > 32.0:
                        rad = r.randint(3, 6)
                        col = r.choice([
                            (r.randint(180, 240), r.randint(75, 130), r.randint(20, 70)),   # orange ball/rim
                            (r.randint(195, 240), r.randint(135, 175), r.randint(95, 135)), # bald head / warm floor
                            (r.randint(210, 250), r.randint(50, 95), r.randint(30, 65)),    # red/orange shoe
                        ])
                        for im in imgs:
                            cv2.circle(im, (int(round(sx)), int(round(sy))), rad, col, -1, lineType=cv2.LINE_AA)
                        hard_negs.append([sx, sy])

        arr = np.concatenate(
            [im.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0) for im in imgs],
            axis=0,
        )
        if has_ball == 1 and bxy is not None:
            hm = render_gaussian_heatmap(self.h, self.w, bxy[0], bxy[1], self.sigma)
            gt_xy = np.array([bxy[0], bxy[1]], dtype=np.float32)
        else:
            hm = np.zeros((self.h, self.w), dtype=np.float32)
            gt_xy = np.array([-1.0, -1.0], dtype=np.float32)

        base_w = 1.0 if has_ball == 1 else float(self.cfg["hard_neg_triplet_weight"])
        wmap = np.full((self.h, self.w), base_w, dtype=np.float32)
        fp_rad = int(round(float(self.cfg["fp_spot_radius_px"])))
        fp_w = float(self.cfg["fp_spot_weight"])
        for hx, hy in hard_negs:
            cv2.circle(wmap, (int(round(hx)), int(round(hy))), fp_rad, fp_w, -1)

        return {
            "frames": torch.from_numpy(np.ascontiguousarray(arr)),
            "heatmap": torch.from_numpy(hm[None, :, :]),
            "weight": torch.from_numpy(wmap[None, :, :]),
            "has_ball": torch.tensor(has_ball, dtype=torch.float32),
            "gt_xy": torch.from_numpy(gt_xy),
            "sample_type": str(rec.get("sample_type", "unknown")),
        }


class ThreadedPrefetchLoader:
    """Single-process deterministic threaded batch prefetcher for Windows (avoids torch spawn MemoryError)."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = False,
        sampler: Any = None,
        drop_last: bool = False,
        num_threads: int = 4,
        prefetch_batches: int = 4,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.sampler = sampler
        self.drop_last = bool(drop_last)
        self.num_threads = max(1, int(num_threads))
        self.prefetch_batches = max(1, int(prefetch_batches))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.sampler) if self.sampler is not None else len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def _batch_indices(self, epoch: int) -> list[list[int]]:
        if self.sampler is not None:
            idxs = [int(i) for i in self.sampler]
        else:
            idxs = list(range(len(self.dataset)))
            if self.shuffle:
                random.Random(self.seed + epoch).shuffle(idxs)
        batches = [idxs[i:i + self.batch_size] for i in range(0, len(idxs), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        return batches

    def _load_batch(self, idxs: list[int], epoch: int) -> dict[str, Any]:
        n_ds = max(1, len(self.dataset))
        get_rng_fn = getattr(self.dataset, "get_with_rng", None)
        if callable(get_rng_fn):
            items = [get_rng_fn(i, random.Random(self.seed + epoch * n_ds + i)) for i in idxs]
        else:
            items = [self.dataset[i] for i in idxs]
        return default_collate(items)

    def __iter__(self):
        epoch = self.epoch
        batches = self._batch_indices(epoch)
        if not batches:
            return
        if self.num_threads <= 1 or len(batches) <= 2:
            for b in batches:
                yield self._load_batch(b, epoch)
            return
        ex = ThreadPoolExecutor(max_workers=self.num_threads)
        try:
            q: deque = deque()
            it = iter(batches)
            for _ in range(min(self.prefetch_batches, len(batches))):
                q.append(ex.submit(self._load_batch, next(it), epoch))
            while q:
                fut = q.popleft()
                batch = fut.result()
                try:
                    nxt = next(it)
                    q.append(ex.submit(self._load_batch, nxt, epoch))
                except StopIteration:
                    pass
                yield batch
        finally:
            ex.shutdown(wait=False, cancel_futures=True)


def is_30fps_triplet_row(row: dict) -> bool:
    """Return True if a training row represents a 30fps (`fps < 45`) or `step == 1` triplet."""
    fps = row.get("fps")
    if fps is not None:
        try:
            if 0.0 < float(fps) < 45.0:
                return True
        except (TypeError, ValueError):
            pass
    if row.get("step") is not None:
        try:
            if int(row["step"]) == 1:
                return True
        except (TypeError, ValueError):
            pass
    by_step = row.get("triplets_by_step")
    if isinstance(by_step, dict) and by_step:
        if "1" in by_step and "2" not in by_step and "3" not in by_step:
            return True
    triplet = row.get("triplet")
    if isinstance(triplet, (list, tuple)) and len(triplet) == 3:
        try:
            if abs(int(triplet[1]) - int(triplet[0])) == 1 and abs(int(triplet[2]) - int(triplet[1])) == 1:
                return True
        except (TypeError, ValueError):
            pass
    return False


def compute_arena_and_30fps_weights(
    rows: list[dict],
    alpha: float = 0.80,
    oversample_30fps: float = 2.0,
) -> list[float] | None:
    """Compute per-row sampling weights combining arena balancing (`alpha`) and 30fps/`step==1` oversampling."""
    if not rows:
        return None
    arenas = [str(r.get("arena_id") or r.get("clip") or "default") for r in rows]
    counts = Counter(arenas)
    use_arena = (float(alpha) > 0.0) and (len(counts) > 1)
    is_30 = [is_30fps_triplet_row(r) for r in rows]
    ov = float(oversample_30fps)
    use_30fps = (ov > 0.0) and (abs(ov - 1.0) > 1e-6) and any(is_30) and (not all(is_30))
    if not use_arena and not use_30fps:
        return None
    weights: list[float] = []
    for a, flag30 in zip(arenas, is_30):
        w = (1.0 / (float(counts[a]) ** float(alpha))) if use_arena else 1.0
        if use_30fps and flag30:
            w *= ov
        weights.append(float(w))
    return weights


def build_arena_balanced_sampler(
    rows: list[dict],
    alpha: float = 0.80,
    oversample_30fps: float = 2.0,
    seed: int | None = None,
) -> WeightedRandomSampler | None:
    """Build deterministic arena-balanced + 30fps-oversampled `WeightedRandomSampler`."""
    weights = compute_arena_and_30fps_weights(rows, alpha=alpha, oversample_30fps=oversample_30fps)
    if weights is None:
        return None
    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(rows),
        replacement=True,
        generator=gen,
    )


# ---------------------------------------------------------------------------
# WASB-3F Architecture & Loss (100% Drop-In Compatible with v1 checkpoints & ONNX)
# ---------------------------------------------------------------------------
class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w), inplace=True)))
        return x * w


class ResSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SqueezeExcite(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.silu(out + self.skip(x), inplace=True)


class UpFusionBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.fuse = ResSEBlock(in_ch + skip_ch, out_ch, stride=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class WASB3FNet(nn.Module):
    """3-Frame Temporal Basketball Heatmap Detector (WASB-3F v2).

    Input:  frames  (B, 9, 288, 512) float32 in [0, 1]
    Output: heatmap (B, 1, 288, 512) float32 logits
    """

    def __init__(self, base: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.stem = nn.Sequential(
            nn.Conv2d(15, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            ResSEBlock(c1, c1, stride=1),
        )
        self.enc1 = nn.Sequential(ResSEBlock(c1, c2, stride=2), ResSEBlock(c2, c2, stride=1))
        self.enc2 = nn.Sequential(ResSEBlock(c2, c3, stride=2), ResSEBlock(c3, c3, stride=1))
        self.enc3 = nn.Sequential(ResSEBlock(c3, c4, stride=2), ResSEBlock(c4, c4, stride=1))
        self.bottleneck = nn.Sequential(ResSEBlock(c4, c4, stride=2), ResSEBlock(c4, c4, stride=1))
        self.up3 = UpFusionBlock(c4, c4, c3)
        self.up2 = UpFusionBlock(c3, c3, c2)
        self.up1 = UpFusionBlock(c2, c2, c1)
        self.up0 = UpFusionBlock(c1, c1, c1)
        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1),
        )
        nn.init.constant_(self.head[-1].bias, -4.5)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        f0 = frames[:, 0:3, :, :]
        f1 = frames[:, 3:6, :, :]
        f2 = frames[:, 6:9, :, :]
        x = torch.cat([frames, f1 - f0, f2 - f1], dim=1)
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottleneck(s3)
        d3 = self.up3(b, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1, s0)
        return self.head(d0)


class WeightedFocalHeatmapLoss(nn.Module):
    """FP16-safe CenterNet-style Focal BCE + auxiliary Focal-MSE with hard-negative weighting."""

    def __init__(self, alpha: float = 2.0, beta: float = 4.0, mse_w: float = 1.5):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.mse_w = float(mse_w)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        target_f = target.float()
        weight_f = weight.float()
        probs = torch.sigmoid(logits_f)

        pos_mask = (target_f >= 0.99).float()
        neg_mask = 1.0 - pos_mask

        log_p = F.logsigmoid(logits_f)
        log_1mp = F.logsigmoid(-logits_f)

        pos_loss = -pos_mask * torch.pow(1.0 - probs, self.alpha) * log_p
        neg_loss = -neg_mask * torch.pow(1.0 - target_f, self.beta) * torch.pow(probs, self.alpha) * log_1mp * weight_f

        num_pos = pos_mask.sum().clamp(min=1.0)
        focal_term = (pos_loss.sum() + neg_loss.sum()) / num_pos

        mse_wmap = torch.where(target_f > 0.05, torch.full_like(weight_f, 10.0), weight_f)
        mse_term = (mse_wmap * (probs - target_f).pow(2)).mean() * 100.0
        return focal_term + self.mse_w * mse_term


# ---------------------------------------------------------------------------
# Evaluation & Strict FP32 ONNX Export Verification
# ---------------------------------------------------------------------------
def decode_heatmap_peak_subpix(prob_map: np.ndarray) -> tuple[float, float, float]:
    """Extract sub-pixel `(px, py, peak_prob)` from a single `(H, W)` sigmoid probability map."""
    h, w = prob_map.shape
    flat_idx = int(np.argmax(prob_map))
    cy, cx = divmod(flat_idx, w)
    peak = float(prob_map[cy, cx])
    px, py = float(cx), float(cy)
    if 1 <= cx < w - 1 and 1 <= cy < h - 1:
        patch = prob_map[cy - 1:cy + 2, cx - 1:cx + 2].astype(np.float64)
        patch = np.maximum(0.0, patch - patch.min())
        s = float(patch.sum())
        if s > 1e-8:
            px += float(np.clip(float(patch[:, 2].sum() - patch[:, 0].sum()) / s, -0.5, 0.5))
            py += float(np.clip(float(patch[2, :].sum() - patch[0, :].sum()) / s, -0.5, 0.5))
    return px, py, peak


@torch.no_grad()
def evaluate_ball_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    cfg: dict[str, Any],
    conf_thr: float = 0.50,
    loc_rad: float = 5.0,
) -> dict[str, Any]:
    """Evaluate precision, recall, F1, <5px loc accuracy, cutaway FPR, hard-FP FPR, and no-ball FPR."""
    model.eval()
    tp = fp = fn = tn = 0
    neg_cut_fp = neg_cut_n = 0
    neg_hard_fp = neg_hard_n = 0
    neg_nb_fp = neg_nb_n = 0
    pos_within_r = pos_total = 0
    tp_errs: list[float] = []
    all_preds: list[tuple[float, int, float]] = []

    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        has_ball = batch["has_ball"].numpy()
        gt_xy = batch["gt_xy"].numpy()
        stypes = batch["sample_type"]

        with _amp_autocast(bool(cfg["use_amp_fp16"]), device, cfg.get("_amp_dtype", torch.float16)):
            logits = model(frames)
        probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()

        for i in range(probs.shape[0]):
            px, py, peak = decode_heatmap_peak_subpix(probs[i])
            hb = int(has_ball[i] > 0.5)
            st = stypes[i]
            err = float(math.hypot(px - gt_xy[i, 0], py - gt_xy[i, 1])) if hb else float("inf")
            all_preds.append((peak, hb, err))

            if hb:
                pos_total += 1
                if peak >= conf_thr and err <= loc_rad:
                    tp += 1
                    pos_within_r += 1
                    tp_errs.append(err)
                elif peak >= conf_thr:
                    fp += 1
                    fn += 1
                else:
                    fn += 1
            else:
                if peak >= conf_thr:
                    fp += 1
                else:
                    tn += 1
                if st == "neg_cutaway":
                    neg_cut_n += 1
                    if peak >= conf_thr:
                        neg_cut_fp += 1
                elif st == "neg_hard_fp":
                    neg_hard_n += 1
                    if peak >= conf_thr:
                        neg_hard_fp += 1
                elif st == "neg_noball":
                    neg_nb_n += 1
                    if peak >= conf_thr:
                        neg_nb_fp += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    loc_acc_5px = pos_within_r / max(1, pos_total)
    med_err = float(np.median(tp_errs)) if tp_errs else float("nan")

    best_thr, best_f1 = conf_thr, f1
    for thr in np.linspace(0.25, 0.85, 13):
        t_tp = t_fp = t_fn = 0
        for peak, hb, err in all_preds:
            if hb:
                if peak >= thr and err <= loc_rad:
                    t_tp += 1
                elif peak >= thr:
                    t_fp += 1
                    t_fn += 1
                else:
                    t_fn += 1
            elif peak >= thr:
                t_fp += 1
        p_t = t_tp / max(1, t_tp + t_fp)
        r_t = t_tp / max(1, t_tp + t_fn)
        f1_t = 2.0 * p_t * r_t / max(1e-9, p_t + r_t)
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thr = float(thr)

    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "loc_acc_5px": round(loc_acc_5px, 4),
        "median_tp_err_px": round(med_err, 2) if math.isfinite(med_err) else None,
        "cutaway_fpr": round(neg_cut_fp / max(1, neg_cut_n), 4),
        "hard_fp_fpr": round(neg_hard_fp / max(1, neg_hard_n), 4),
        "noball_fpr": round(neg_nb_fp / max(1, neg_nb_n), 4),
        "best_thr": round(best_thr, 2),
        "best_f1": round(best_f1, 4),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_hard_fp": neg_hard_n, "n_noball": neg_nb_n, "n_cutaway": neg_cut_n},
    }


def export_and_verify_ball_onnx(
    model_cpu: WASB3FNet,
    out_onnx_path: Path,
    val_sample_in: torch.Tensor,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Export strict drop-in FP32 `ball_temporal_wasb3f_v2.onnx` and validate via `onnx` + `onnxruntime`."""
    import onnx
    import onnxruntime as ort

    out_onnx_path = Path(out_onnx_path)
    if out_onnx_path.name.lower() in PROTECTED_ONNX_NAMES:
        raise RuntimeError(f"REFUSED: '{out_onnx_path.name}' is protected!")
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model_cpu.cpu().eval()
    img_h, img_w = int(cfg["img_h"]), int(cfg["img_w"])
    dummy_in = torch.rand(1, 9, img_h, img_w, dtype=torch.float32)

    kwargs: dict[str, Any] = dict(
        opset_version=17,
        do_constant_folding=True,
        input_names=["frames"],
        output_names=["heatmap"],
        dynamic_axes={"frames": {0: "batch"}, "heatmap": {0: "batch"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy_in, str(out_onnx_path), **kwargs)
    m_onnx = onnx.load(str(out_onnx_path))
    onnx.checker.check_model(m_onnx)

    sess = ort.InferenceSession(str(out_onnx_path), providers=["CPUExecutionProvider"])
    inps = sess.get_inputs()
    outs = sess.get_outputs()
    assert len(inps) == 1 and len(outs) == 1, f"Expected 1 input & 1 output, got {len(inps)} / {len(outs)}"
    assert inps[0].name == "frames" and inps[0].type == "tensor(float)", f"Bad input: {inps[0]}"
    assert outs[0].name == "heatmap" and outs[0].type == "tensor(float)", f"Bad output: {outs[0]}"

    val_x = val_sample_in[: min(2, val_sample_in.shape[0])].float().cpu()
    with torch.no_grad():
        pt_out = model_cpu(val_x).numpy()
    ort_out = sess.run(["heatmap"], {"frames": val_x.numpy()})[0]
    b = int(val_x.shape[0])
    assert ort_out.shape == (b, 1, img_h, img_w) and ort_out.dtype == np.float32, f"Bad output shape/dtype: {ort_out.shape} {ort_out.dtype}"
    assert np.all(np.isfinite(ort_out)), "Non-finite ONNX outputs!"

    max_abs = float(np.max(np.abs(pt_out - ort_out)))
    mean_abs = float(np.mean(np.abs(pt_out - ort_out)))
    assert max_abs < 1e-3, f"ONNX parity error too large: {max_abs}"

    return {
        "onnx_path": str(out_onnx_path),
        "size_mb": round(out_onnx_path.stat().st_size / (1024.0 ** 2), 2),
        "inputs": [(i.name, list(i.shape), i.type) for i in inps],
        "outputs": [(o.name, list(o.shape), o.type) for o in outs],
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
    }


def train_ball_wasb(args: argparse.Namespace) -> dict[str, Any]:
    """Full end-to-end training, evaluation, and strict FP32 ONNX export for WASB-3F v2."""
    cfg = dict(DEFAULT_CFG)
    cfg["base_channels"] = args.base_channels
    cfg["epochs"] = args.epochs
    cfg["warmup_epochs"] = int(getattr(args, "warmup_epochs", 2))
    cfg["lr"] = args.lr
    cfg["arena_balance_alpha"] = args.arena_balance_alpha
    cfg["oversample_30fps"] = float(getattr(args, "oversample_30fps", 2.0))
    cfg["floor_hue_aug_prob"] = args.floor_hue_aug_prob
    cfg["use_amp_fp16"] = not bool(args.no_amp)
    cfg["seed"] = args.seed

    seed_everything(cfg["seed"])
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    bs, ga, vram_gb = detect_gpu_and_batch_config(device, args.batch_size, args.grad_accum)
    cfg["batch_size"] = bs
    cfg["grad_accum"] = ga
    amp_dtype = resolve_amp_dtype(device, getattr(args, "amp_dtype", "auto"), cfg["use_amp_fp16"])
    cfg["_amp_dtype"] = amp_dtype
    prefetch_threads = int(getattr(args, "prefetch_threads", 0))
    if os.name == "nt":
        cv2.setNumThreads(1 if prefetch_threads >= 4 else 2)
        if args.num_workers > 0:
            print(f"[WASB-3F] Windows detected: overriding num_workers={args.num_workers} -> 0 (avoids spawn MemoryError)", flush=True)
    else:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    cfg["num_workers"] = detect_num_workers(device, vram_gb, requested_workers=int(args.num_workers))
    if os.name != "nt" and int(args.num_workers) < 0 and cfg["num_workers"] > 2:
        cfg["num_workers"] = 2

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_dir)
    copy_out_dir = Path(args.copy_outputs_to) if getattr(args, "copy_outputs_to", None) else None

    if args.dataset_zip and Path(args.dataset_zip).is_file():
        data_root = extract_dataset_zip(Path(args.dataset_zip), data_root)

    assert (data_root / "train.jsonl").is_file(), f"Missing {data_root / 'train.jsonl'}"
    assert (data_root / "val.jsonl").is_file(), f"Missing {data_root / 'val.jsonl'}"

    train_rows = load_jsonl(data_root / "train.jsonl")
    val_rows = load_jsonl(data_root / "val.jsonl")
    meta_path = data_root / "meta.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    if args.val_arenas:
        val_set = {a.strip().upper() for a in args.val_arenas if a.strip()}
        all_rows = train_rows + val_rows
        train_rows = [r for r in all_rows if str(r.get("arena_id", "")).upper() not in val_set]
        val_rows = [r for r in all_rows if str(r.get("arena_id", "")).upper() in val_set]

    assert len(train_rows) > 0, f"Empty train_rows after filtering (val_arenas={args.val_arenas})!"
    assert len(val_rows) > 0, f"Empty val_rows after filtering (val_arenas={args.val_arenas})!"

    def _row_paths(row: dict) -> set[str]:
        ps = set(row.get("frames", []))
        for v in (row.get("triplets_by_step") or {}).values():
            ps.update(v)
        return ps

    # Strict zero-leakage assertions across clips, wasdal_seg parent window, FORBIDDEN_TEST_ARENAS, shots, arenas, and ALL multi-step frame paths
    import re as _re
    w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW
    for r in train_rows + val_rows:
        clip_l = str(r.get("clip", "")).strip().lower()
        arena_u = str(r.get("arena_id", "")).strip().upper()
        assert "wasdal_seg" not in clip_l, "ZERO-LEAK VIOLATION: wasdal_seg present!"
        assert arena_u not in FORBIDDEN_TEST_ARENAS, (
            f"ZERO-LEAK VIOLATION: unseen test arena '{arena_u}' in FORBIDDEN_TEST_ARENAS {sorted(FORBIDDEN_TEST_ARENAS)}!"
        )
        if clip_l == WASDAL_SEG_PARENT_CLIP.lower():
            row_fis: set[int] = set()
            if r.get("frame_idx") is not None:
                row_fis.add(int(r["frame_idx"]))
            for p_str in _row_paths(r):
                for m in _re.findall(r"(?:^|[/\\_])f(\d{6})\.jpg$", str(p_str)):
                    row_fis.add(int(m))
            bad_fis = sorted(fi for fi in row_fis if w0 <= fi <= w1)
            assert not bad_fis, (
                f"ZERO-LEAK VIOLATION: {WASDAL_SEG_PARENT_CLIP} frames {bad_fis} inside wasdal_seg window [{w0}..{w1}]!"
            )
    tr_shots = {r["shot_id"] for r in train_rows}
    va_shots = {r["shot_id"] for r in val_rows}
    assert tr_shots.isdisjoint(va_shots), "Shot leakage detected in ball_temporal_ds!"

    tr_paths = {p for r in train_rows for p in _row_paths(r)}
    va_paths = {p for r in val_rows for p in _row_paths(r)}
    assert tr_paths.isdisjoint(va_paths), "Frame path leakage detected between train and val!"
    tr_arenas = {str(r.get("arena_id", r["clip"])).strip().upper() for r in train_rows}
    va_arenas = {str(r.get("arena_id", r["clip"])).strip().upper() for r in val_rows}
    if len(tr_arenas | va_arenas) >= 2:
        assert tr_arenas.isdisjoint(va_arenas), f"Arena leakage detected: {tr_arenas & va_arenas}"

    n_tr_30fps = sum(1 for r in train_rows if is_30fps_triplet_row(r))
    print(
        f"[WASB-3F] Device={device} (VRAM={vram_gb:.1f}GB, amp={amp_dtype}) | bs={bs} x grad_accum={ga} (eff={bs * ga}) | "
        f"workers={cfg['num_workers']} prefetch_threads={prefetch_threads} | train={len(train_rows)} (30fps/step1={n_tr_30fps}, ov={cfg['oversample_30fps']:.2f}x) "
        f"val={len(val_rows)} | train_arenas={sorted(tr_arenas)} val_arenas={sorted(va_arenas)}",
        flush=True,
    )

    train_ds = BallTemporalDataset(train_rows, data_root, cfg, is_train=True)
    val_ds = BallTemporalDataset(val_rows, data_root, cfg, is_train=False)
    sampler = build_arena_balanced_sampler(
        train_rows,
        alpha=cfg["arena_balance_alpha"],
        oversample_30fps=cfg["oversample_30fps"],
        seed=cfg["seed"],
    )

    def _make_loader(ds: Dataset, shuffle: bool = False, sampler_obj: Any = None, drop_last: bool = False, is_eval: bool = False) -> Any:
        if cfg["num_workers"] == 0 and prefetch_threads > 1 and device.type == "cuda":
            nt = min(2, prefetch_threads) if is_eval else prefetch_threads
            return ThreadedPrefetchLoader(
                ds,
                batch_size=bs,
                shuffle=shuffle,
                sampler=sampler_obj,
                drop_last=drop_last,
                num_threads=nt,
                prefetch_batches=4 if not is_eval else 2,
                seed=cfg["seed"],
            )
        nw = 0 if is_eval else int(cfg["num_workers"])
        dl_kw: dict[str, Any] = {
            "batch_size": bs,
            "shuffle": shuffle,
            "sampler": sampler_obj,
            "num_workers": nw,
            "pin_memory": (device.type == "cuda" and os.name != "nt" and not is_eval),
            "drop_last": drop_last,
            "persistent_workers": False,
        }
        if nw > 0:
            dl_kw["prefetch_factor"] = 2
        return DataLoader(ds, **dl_kw)

    train_loader = _make_loader(
        train_ds,
        shuffle=(sampler is None),
        sampler_obj=sampler,
        drop_last=(len(train_ds) >= bs),
        is_eval=False,
    )
    val_loader = _make_loader(
        val_ds,
        shuffle=False,
        sampler_obj=None,
        drop_last=False,
        is_eval=True,
    )

    model = WASB3FNet(base=cfg["base_channels"]).to(device)
    init_ckpt_path: Path | None = None
    if args.init_ckpt == "auto":
        if DEFAULT_BALL_INIT.is_file():
            init_ckpt_path = DEFAULT_BALL_INIT
    elif args.init_ckpt and args.init_ckpt.lower() != "none":
        init_ckpt_path = Path(args.init_ckpt)
        if not init_ckpt_path.is_file():
            raise FileNotFoundError(f"--init-ckpt not found: {init_ckpt_path}")

    if init_ckpt_path is not None:
        ck0 = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        sd = ck0["model"] if isinstance(ck0, dict) and "model" in ck0 else ck0
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[WASB-3F] Warm-started from {init_ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    criterion = WeightedFocalHeatmapLoss(
        alpha=cfg["focal_alpha"], beta=cfg["focal_beta"], mse_w=cfg["mse_aux_weight"]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = _make_grad_scaler(bool(cfg["use_amp_fp16"]), device, amp_dtype)

    def lr_lambda(ep: int) -> float:
        if ep < cfg["warmup_epochs"]:
            return float(ep + 1) / float(max(1, cfg["warmup_epochs"]))
        prog = float(ep - cfg["warmup_epochs"]) / float(max(1, cfg["epochs"] - cfg["warmup_epochs"]))
        min_ratio = cfg["min_lr"] / cfg["lr"]
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_ckpt_path = work_dir / "best_wasb3f_v2.pt"
    resume = bool(getattr(args, "resume", False))
    if not resume and best_ckpt_path.is_file():
        if init_ckpt_path is None or best_ckpt_path.resolve() != init_ckpt_path.resolve():
            best_ckpt_path.unlink()
    best_score = -1.0
    saved_best_this_run = False
    history: list[dict[str, Any]] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        train_ds.set_epoch(epoch)
        if hasattr(train_loader, "set_epoch"):
            train_loader.set_epoch(epoch)
        model.train()
        ep_loss = 0.0
        n_steps = 0
        t_ep = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            if args.max_steps_per_epoch > 0 and step_idx > args.max_steps_per_epoch:
                break
            frames = batch["frames"].to(device, non_blocking=True)
            target = batch["heatmap"].to(device, non_blocking=True)
            weight = batch["weight"].to(device, non_blocking=True)

            with _amp_autocast(bool(cfg["use_amp_fp16"]), device, amp_dtype):
                logits = model(frames)
                loss = criterion(logits, target, weight)
                loss_scaled = loss / float(ga)

            scaler.scale(loss_scaled).backward()
            if (step_idx % ga == 0) or (step_idx == len(train_loader)) or (args.max_steps_per_epoch > 0 and step_idx == args.max_steps_per_epoch):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            ep_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        avg_loss = ep_loss / max(1, n_steps)
        metrics = evaluate_ball_model(model, val_loader, device, cfg, conf_thr=cfg["eval_conf_thr"], loc_rad=cfg["loc_acc_radius_px"])
        # Composite score explicitly rewards low hard_fp_fpr & noball_fpr alongside F1 & <5px accuracy!
        score = (
            0.55 * metrics["f1"]
            + 0.25 * metrics["loc_acc_5px"]
            + 0.10 * (1.0 - metrics["hard_fp_fpr"])
            + 0.10 * (1.0 - metrics["noball_fpr"])
        )
        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0

        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "lr": round(optimizer.param_groups[0]["lr"], 6), **metrics})
        saved_tag = ""
        if score > best_score:
            best_score = score
            saved_best_this_run = True
            torch.save({"model": model.state_dict(), "cfg": cfg, "metrics": metrics, "epoch": epoch}, best_ckpt_path)
            saved_tag = " *BEST*"
            if copy_out_dir is not None:
                try:
                    copy_out_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(best_ckpt_path, copy_out_dir / best_ckpt_path.name)
                except Exception as exc:
                    print(f"[WARN] Mid-run checkpoint sync to {copy_out_dir} failed: {exc}", flush=True)

        print(
            f"Ep {epoch:02d}/{cfg['epochs']} | loss={avg_loss:.4f} | "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
            f"(bestF1={metrics['best_f1']:.3f}@{metrics['best_thr']:.2f}) | "
            f"<5px={metrics['loc_acc_5px']:.3f} med={metrics['median_tp_err_px']}px | "
            f"hfpFPR={metrics['hard_fp_fpr']:.3f} nbFPR={metrics['noball_fpr']:.3f} cutFPR={metrics['cutaway_fpr']:.3f} | "
            f"{time.perf_counter() - t_ep:.1f}s | VRAM={peak_vram:.2f}GB{saved_tag}",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del optimizer, scheduler, scaler, criterion, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Export & verify drop-in FP32 ONNX
    if (not saved_best_this_run) and (not resume):
        raise RuntimeError(f"No valid checkpoint was saved during this run (refusing stale {best_ckpt_path}).")
    if not best_ckpt_path.is_file():
        raise FileNotFoundError(f"Missing best checkpoint for ONNX export: {best_ckpt_path}")
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model_cpu = WASB3FNet(base=cfg["base_channels"]).cpu().eval()
    model_cpu.load_state_dict(ckpt["model"])

    out_onnx = Path(args.output_onnx) if args.output_onnx else (work_dir / "ball_temporal_wasb3f_v2.onnx")
    val_sample_in = torch.stack([val_ds[i]["frames"] for i in range(min(2, len(val_ds)))], dim=0)
    onnx_info = export_and_verify_ball_onnx(model_cpu, out_onnx, val_sample_in, cfg)
    print(
        f"[WASB-3F] Exported & verified FP32 ONNX: {onnx_info['onnx_path']} "
        f"({onnx_info['size_mb']} MiB) | max_abs_diff={onnx_info['max_abs_diff']:.6f}",
        flush=True,
    )

    metrics_path = work_dir / "ball_wasb3f_v2_metrics.json"
    payload = {
        "model_file": out_onnx.name,
        "opset": 17,
        "train_arenas": sorted(tr_arenas),
        "val_arenas": sorted(va_arenas),
        "oversample_30fps": float(cfg["oversample_30fps"]),
        "train_30fps_rows": int(n_tr_30fps),
        "input_spec": {"name": "frames", "shape": ["batch", 9, cfg["img_h"], cfg["img_w"]], "dtype": "float32", "range": "[0,1] RGB x 3"},
        "output_spec": {"name": "heatmap", "shape": ["batch", 1, cfg["img_h"], cfg["img_w"]], "dtype": "float32", "semantics": "logits"},
        "best_epoch": int(ckpt["epoch"]),
        "best_metrics": ckpt["metrics"],
        "onnx_verify": onnx_info,
        "elapsed_min": round((time.perf_counter() - t_train_start) / 60.0, 2),
        "history": history,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if copy_out_dir is not None:
        copy_out_dir.mkdir(parents=True, exist_ok=True)
        for artifact in (out_onnx, best_ckpt_path, metrics_path):
            dst = copy_out_dir / artifact.name
            if artifact.resolve() != dst.resolve():
                shutil.copy2(artifact, dst)
        print(
            f"[WASB-3F] Synced outputs -> {copy_out_dir}: "
            f"{out_onnx.name}, {best_ckpt_path.name}, {metrics_path.name}",
            flush=True,
        )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train WASB-3F v2 temporal basketball detector (Colab L4 22.5GB, T4 16GB & RTX 5060 8GB).")
    ap.add_argument("--data-dir", type=Path, default=PROJECT / "obj" / "colab_datasets" / "ball_temporal_ds")
    ap.add_argument("--dataset-zip", type=Path, default=None, help="Optional ZIP to auto-extract if --data-dir absent")
    ap.add_argument("--work-dir", type=Path, default=PROJECT / "obj" / "local_train" / "wasb3f_v2_work")
    ap.add_argument("--output-onnx", "--out-onnx", dest="output_onnx", type=Path, default=None, help="Output ONNX path (e.g. bin/data/models/ball_temporal_wasb3f_v2.onnx)")
    ap.add_argument("--copy-outputs-to", type=Path, default=None, help="Optional Drive output dir to persist .onnx, .pt, and metrics.json")
    ap.add_argument("--init-ckpt", default="auto", help="'auto' (loads best_wasb3f.pt if present), 'none', or path to .pt")
    ap.add_argument("--base-channels", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=int, default=2, help="Linear LR warmup epochs")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto (8 on <=9.5GB, 16 on 12-19GB T4, 24 on >=20GB L4/A100)")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto (2 on <=9.5GB, 1 on >=12GB)")
    ap.add_argument("--num-workers", type=int, default=-1, help="-1 = auto (0 on Windows; <=2 on Linux); explicit N respected on Linux")
    ap.add_argument("--resume", action="store_true", help="Allow reusing existing best_wasb3f_v2.pt in a reused --work-dir")
    ap.add_argument("--prefetch-threads", type=int, default=0, help="Optional single-process prefetch threads when num-workers=0 (0 = disabled for lowest Windows commit RAM)")
    ap.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--arena-balance-alpha", type=float, default=0.80)
    ap.add_argument("--oversample-30fps", type=float, default=2.0, help="Sampling weight multiplier for 30fps (fps<45) / step==1 training triplets (default: 2.0)")
    ap.add_argument("--floor-hue-aug-prob", type=float, default=0.40)
    ap.add_argument("--val-arenas", nargs="*", default=None, help="Optional explicit held-out arena IDs")
    ap.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="Optional step cap per epoch (for fast 1-batch smoke checks)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_ball_wasb(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
