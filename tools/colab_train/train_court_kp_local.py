"""Local RTX 5060 (8 GB) & Colab T4 (16 GB) Trainer for Multi-Arena Court Keypoints v3.

Shares model, dataset, NBA Cup floor-repainting augmentation, loss, evaluation, and
STRICT 2-output FP32 ONNX export logic with `train_court_kp_t4.ipynb`.

Key 2025 generalization upgrades:
  1. Auto-adapts batch size & gradient accumulation to GPU VRAM (no `vram_gb >= 10.0` assert):
       - <= 9.5 GB (RTX 5060 8 GB): batch_size=4, grad_accum=2 (effective batch=8)
       - >= 12.0 GB (Colab T4 16 GB): batch_size=8, grad_accum=1
  2. v1 teacher distillation DISABLED by default (`--teacher-distill off`); optional
     `--teacher-distill gated` runs ONLY on regular wood courts when teacher median
     error < 4.0 px so v1 can NEVER poison v3 on NBA Cup colored courts.
  3. Integrates `nba_floor_repaint.py` (strictly pure `nba.json` geometry) + strong
     gamut color jitter + top/bottom scorebug occlusion + synthetic PiP/interview
     hard negatives suppressing all 33 `visibility` logits.
  4. Preserves `HFLIP_PERM_33`, arena-balanced sampling, and arena-disjoint validation.
  5. STRICT 2-output FP32 ONNX ABI (`heatmaps (B,33,128,224)` + `visibility (B,33)`):
     NEVER adds a 3rd output head (matches C++ `OrtRuntime.cpp` & Python P1/P3).
     Immediately verifies exported ONNX with `onnx.checker` and `onnxruntime`.

Usage:
  python tools/colab_train/train_court_kp_local.py \\
      --data-dir obj/colab_datasets/court_kp_ds \\
      --work-dir obj/local_train/court_v3_r0 \\
      --round0-init auto \\
      --output-onnx bin/data/models/court_keypoints_v3_r0.onnx \\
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
import sys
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
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

from nba_floor_repaint import (  # noqa: E402
    DEFAULT_NBA_JSON,
    NBAFloorRepainter,
    refill_letterbox_bars,
    resolve_default_nba_json,
)

# Exact 33-keypoint involution permutation under horizontal image flip (court x -> L - x, y -> y)
HFLIP_PERM_33: list[int] = [
    23, 22, 21, 20, 19, 18, 26, 25, 24, 29, 28, 27, 30, 32, 31,
    15, 16, 17,
    5, 4, 3, 2, 1, 0, 8, 7, 6, 11, 10, 9, 12, 14, 13,
]
assert all(HFLIP_PERM_33[HFLIP_PERM_33[i]] == i for i in range(33)), "HFLIP_PERM_33 must be an involution!"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

DEFAULT_ROUND0_INIT_R0 = PROJECT / "obj" / "local_train" / "court_r0_out" / "best_court_kp_v3.pt"
DEFAULT_ROUND0_INIT = PROJECT / "obj" / "local_train" / "court_out" / "best_court_kp_v2.pt"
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
    "kp_w": 896,
    "kp_h": 512,
    "hm_w": 224,
    "hm_h": 128,
    "hm_stride": 4,
    "num_kp": 33,
    "hm_sigma": 2.0,
    "backbone": "hrnet_w18",
    "fpn_dim": 192,
    "epochs": 30,
    "batch_size": 0,          # 0 = auto (4/accum=2 on <=9.5GB, 8/accum=1 on 12-19GB T4, 12/accum=1 on >=20GB L4/A100)
    "grad_accum": 0,          # 0 = auto-adapt by GPU VRAM
    "num_workers": -1,        # -1 = auto (0 on Windows; 4 on Linux >=20GB L4; 2 on Linux T4)
    "lr": 4e-4,
    "backbone_lr_mult": 0.35,
    "min_lr": 1.2e-5,
    "weight_decay": 1e-4,
    "warmup_epochs": 2,
    "grad_clip": 5.0,
    "use_amp_fp16": True,
    # Loss weights
    "w_hm_kl": 1.0,
    "w_dsnt_l1": 0.45,
    "w_vis_bce": 1.35,
    "w_cutaway_vis_mult": 2.0,  # Strong suppression of 33-dim visibility logits on cutaway/PiP/interview negatives
    "w_broadcast_bce": 0.35,    # Auxiliary train-only head (NEVER exported in ONNX!)
    # 2025 generalization augmentations
    "repaint_prob": 0.60,       # NBA Cup & 2025 multi-arena geometric floor repainting
    "line_recolor_prob": 0.25,  # Non-white/colored court lines (GSW red, gold, blue, teal, charcoal; 75% crisp white)
    "color_jitter_prob": 0.80,
    "scorebug_prob": 0.55,
    "pip_neg_prob": 0.06,       # Synthetic PiP / split-screen / interview hard negatives
    "arena_balance_alpha": 0.85,
    # Teacher distillation: OFF by default so v1 NEVER poisons v3 on NBA Cup colored courts
    "teacher_distill": "off",   # "off" | "gated"
    "teacher_onnx_path": "",
    "teacher_max_err_px": 4.0,
    "distill_hm_weight": 0.20,
    "distill_vis_weight": 0.12,
    "distill_temp": 2.0,
    "static_batch_1": False,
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
                batch_size = 12
            elif vram_gb >= 12.0:
                batch_size = 8
            else:
                batch_size = 4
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
        print(f"[CourtKP] Extracting {zip_path} -> {dest} ...", flush=True)
        zf.extractall(dest)
    if (data_root / "train.jsonl").is_file():
        return data_root
    matches = sorted(data_root.rglob("train.jsonl"))
    if matches:
        return matches[0].parent
    return data_root


def resolve_amp_dtype(device: torch.device, amp_dtype_str: str = "auto", use_amp: bool = True) -> torch.dtype | None:
    """Resolve AMP autocast dtype (`bfloat16` on Blackwell/Ampere+, `float16` on Turing T4, `None` for FP32)."""
    if (not use_amp) or device.type != "cuda" or amp_dtype_str == "fp32":
        return None
    if amp_dtype_str == "bf16":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if amp_dtype_str == "fp16":
        return torch.float16
    # auto: prefer native bfloat16 on Ampere/Ada/Blackwell (cc >= 8.0), fp16 on T4 (cc 7.5)
    cc_major, _ = torch.cuda.get_device_capability(0)
    if cc_major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _amp_autocast(enabled: bool, device: torch.device, amp_dtype: torch.dtype | None = torch.float16):
    """Compatibility wrapper for BF16/FP16 autocast across PyTorch 2.0-2.11+."""
    use = bool(enabled and device.type == "cuda" and amp_dtype is not None)
    dt = amp_dtype if amp_dtype is not None else torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=use, dtype=dt)
    return torch.cuda.amp.autocast(enabled=use, dtype=dt)


def _make_grad_scaler(enabled: bool, device: torch.device, amp_dtype: torch.dtype | None = torch.float16):
    """Enable GradScaler strictly for FP16 (BF16 & FP32 do not require loss scaling)."""
    use = bool(enabled and device.type == "cuda" and amp_dtype == torch.float16)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use)
    return torch.cuda.amp.GradScaler(enabled=use)


def load_jsonl(path: Path) -> list[dict]:
    """Load UTF-8 JSONL rows."""
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


_SAT_MASK_LUT = np.clip((np.arange(256, dtype=np.float32) - 26.0) / 38.0, 0.0, 1.0)
_U8_RAMP = np.arange(256, dtype=np.float32)
_U8_NORM = _U8_RAMP * (1.0 / 255.0)


# ---------------------------------------------------------------------------
# Multi-Arena 2025 Augmentations
# ---------------------------------------------------------------------------
def randomize_arena_court_colors(
    rgb: np.ndarray,
    strong: bool = True,
    rng: random.Random | None = None,
) -> np.ndarray:
    """Fast LUT-accelerated color gamut jitter preserving crisp white lines (covers 30 arenas + LED lighting)."""
    r = rng if rng is not None else random
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    hue_shift = r.uniform(-90.0, 90.0) if strong else r.uniform(-16.0, 16.0)
    s_scale = r.uniform(0.50, 2.05) if strong else r.uniform(0.82, 1.22)
    v_scale = r.uniform(0.72, 1.28) if strong else r.uniform(0.86, 1.15)
    v_bias = r.uniform(-18.0, 18.0) if strong else r.uniform(-10.0, 10.0)

    dh_lut = np.round(hue_shift * _SAT_MASK_LUT).astype(np.int16)
    s_lut = np.clip(np.round(_U8_RAMP * (1.0 + (s_scale - 1.0) * _SAT_MASK_LUT)), 0, 255).astype(np.uint8)
    v_lut = np.clip(np.round(_U8_RAMP * v_scale + v_bias), 0, 255).astype(np.uint8)

    hsv[:, :, 0] = ((h.astype(np.int16) + dh_lut[s]) % 180).astype(np.uint8)
    hsv[:, :, 1] = cv2.LUT(s, s_lut)
    hsv[:, :, 2] = cv2.LUT(v, v_lut)
    rgb_out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Fused 3-channel 256-entry LUT for gamma + arena LED white-balance (15x faster than float32 np.power!)
    if r.random() < 0.55:
        base_curve = np.power(_U8_NORM, r.uniform(0.82, 1.22))
    else:
        base_curve = _U8_NORM
    wb = np.array(
        [r.uniform(0.88, 1.12), r.uniform(0.93, 1.07), r.uniform(0.88, 1.12)],
        dtype=np.float32,
    )
    rgb_lut = np.clip(np.round(base_curve[:, None] * (255.0 * wb[None, :])), 0, 255).astype(np.uint8).reshape(1, 256, 3)
    return cv2.LUT(rgb_out, rgb_lut)


def add_synthetic_scorebug(
    rgb: np.ndarray,
    kps: np.ndarray,
    vis: np.ndarray,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Overlay realistic ESPN/TNT/ABC/FanDuel/League-Pass top/bottom scorebugs & mask occluded keypoints."""
    r = rng if rng is not None else random
    h, w = rgb.shape[:2]
    out = rgb.copy()
    kps_out, vis_out = kps.copy(), vis.copy()

    style = r.choice(["bottom_bar", "bottom_ticker", "bottom_right", "bottom_left", "top_bar", "top_corner"])
    if style == "bottom_bar":
        bw = r.randint(int(0.45 * w), int(0.88 * w))
        bh = r.randint(28, 56)
        x0 = r.randint(max(0, (w - bw) // 2 - 40), max(0, min(w - bw, (w - bw) // 2 + 40)))
        y0 = h - bh - r.randint(4, 22)
    elif style == "bottom_ticker":
        bw = w
        bh = r.randint(28, 62)
        x0 = 0
        y0 = h - bh
    elif style == "bottom_right":
        bw = r.randint(170, 330)
        bh = r.randint(36, 72)
        x0 = w - bw - r.randint(8, 32)
        y0 = h - bh - r.randint(8, 28)
    elif style == "bottom_left":
        bw = r.randint(170, 330)
        bh = r.randint(36, 72)
        x0 = r.randint(8, 32)
        y0 = h - bh - r.randint(8, 28)
    elif style == "top_bar":
        bw = r.randint(int(0.35 * w), int(0.85 * w))
        bh = r.randint(26, 50)
        x0 = r.randint(0, max(0, w - bw))
        y0 = r.randint(0, 18)
    else:
        bw = r.randint(110, 210)
        bh = r.randint(26, 52)
        x0 = r.choice([r.randint(10, 36), w - bw - r.randint(10, 36)])
        y0 = r.randint(8, 28)

    bg_col = (r.randint(10, 55), r.randint(10, 55), r.randint(12, 65))
    accent_col = (r.randint(60, 240), r.randint(30, 220), r.randint(30, 240))
    alpha = r.uniform(0.82, 1.0)
    patch = out[y0:y0 + bh, x0:x0 + bw].copy()
    bug = np.full_like(patch, bg_col, dtype=np.uint8)
    stripe_w = max(8, bw // 10)
    bug[:, :stripe_w] = accent_col
    for _ in range(r.randint(2, 6)):
        tx0 = r.randint(stripe_w + 4, max(stripe_w + 5, bw - 30))
        ty0 = r.randint(4, max(5, bh - 12))
        tw = r.randint(14, min(56, max(15, bw - tx0)))
        th = r.randint(6, min(14, max(7, bh - ty0)))
        bug[ty0:ty0 + th, tx0:tx0 + tw] = (235, 235, 235)
    out[y0:y0 + bh, x0:x0 + bw] = cv2.addWeighted(bug, alpha, patch, 1.0 - alpha, 0.0)

    # Mark keypoints strictly hidden behind opaque scorebug as invisible
    if alpha >= 0.88:
        for k in range(len(vis_out)):
            if vis_out[k] > 0.5 and (x0 + 2 <= kps_out[k, 0] <= x0 + bw - 2) and (y0 + 2 <= kps_out[k, 1] <= y0 + bh - 2):
                vis_out[k] = 0.0
                kps_out[k] = 0.0
    return out, kps_out, vis_out


def synthesize_pip_interview_negative(
    rgb: np.ndarray,
    bg_rgb: np.ndarray | None = None,
    rng: random.Random | None = None,
) -> np.ndarray:
    """Synthesize a broadcast PiP / split-screen / studio-interview hard negative frame.

    Places a shrunken court inset over a cutaway or graphic studio backdrop so the network
    learns to suppress ALL 33 `visibility` logits on PiP/interview frames instead of firing
    keypoints inside a tiny picture-in-picture box.
    """
    r = rng if rng is not None else random
    h, w = rgb.shape[:2]
    if bg_rgb is not None and bg_rgb.shape[:2] == (h, w):
        canvas = bg_rgb.copy()
    else:
        # Studio / broadcast stat-card gradient backdrop
        c0 = np.array([r.randint(12, 65), r.randint(14, 65), r.randint(20, 85)], dtype=np.float32)
        c1 = np.array([r.randint(25, 130), r.randint(20, 110), r.randint(25, 140)], dtype=np.float32)
        grad = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w, 1)
        canvas = np.clip((1.0 - grad) * c0 + grad * c1, 0, 255).astype(np.uint8)
        canvas = np.broadcast_to(canvas, (h, w, 3)).copy()
        # Graphic stat panels / coach interview cards
        for _ in range(r.randint(2, 5)):
            px0 = r.randint(10, w - 180)
            py0 = r.randint(10, h - 90)
            pw = r.randint(90, min(320, w - px0))
            ph = r.randint(36, min(140, h - py0))
            col = (r.randint(18, 220), r.randint(18, 220), r.randint(18, 220))
            cv2.rectangle(canvas, (px0, py0), (px0 + pw, py0 + ph), col, -1)

    mode = r.choice(["corner_pip", "split_screen", "full_graphic"])
    if mode == "corner_pip":
        pw = r.randint(int(0.24 * w), int(0.40 * w))
        ph = int(round(pw * (h / float(w))))
        inset = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        x0 = r.choice([r.randint(16, 48), w - pw - r.randint(16, 48)])
        y0 = r.choice([r.randint(16, 48), h - ph - r.randint(24, 64)])
        cv2.rectangle(canvas, (max(0, x0 - 3), max(0, y0 - 3)), (min(w - 1, x0 + pw + 3), min(h - 1, y0 + ph + 3)), (240, 240, 240), -1)
        canvas[y0:y0 + ph, x0:x0 + pw] = inset
    elif mode == "split_screen":
        pw = r.randint(int(0.36 * w), int(0.46 * w))
        ph = r.randint(int(0.46 * h), int(0.68 * h))
        inset = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        x0 = r.choice([18, w - pw - 18])
        y0 = (h - ph) // 2 + r.randint(-24, 24)
        y0 = max(12, min(h - ph - 12, y0))
        cv2.rectangle(canvas, (x0 - 3, y0 - 3), (x0 + pw + 3, y0 + ph + 3), (235, 235, 235), -1)
        canvas[y0:y0 + ph, x0:x0 + pw] = inset
    # Bottom broadcast banner
    bh = r.randint(36, 66)
    cv2.rectangle(canvas, (0, h - bh), (w, h), (18, 22, 32), -1)
    return canvas


def apply_fast_pan_warp(
    rgb: np.ndarray,
    kps: np.ndarray,
    vis: np.ndarray,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply random zoom + pan shift + roll + mild perspective homography warp to image & 33 keypoints."""
    r = rng if rng is not None else random
    h, w = rgb.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    ang = r.uniform(-3.8, 3.8)
    sc = r.uniform(0.84, 1.16)
    tx = r.uniform(-0.08, 0.08) * w
    ty = r.uniform(-0.07, 0.07) * h

    M_aff = cv2.getRotationMatrix2D((cx, cy), ang, sc)
    M_aff[0, 2] += tx
    M_aff[1, 2] += ty
    H_warp = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float64)

    src_quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    jitter = np.array(
        [
            [r.uniform(-0.03, 0.03) * w, r.uniform(-0.03, 0.03) * h],
            [r.uniform(-0.03, 0.03) * w, r.uniform(-0.03, 0.03) * h],
            [r.uniform(-0.03, 0.03) * w, r.uniform(-0.03, 0.03) * h],
            [r.uniform(-0.03, 0.03) * w, r.uniform(-0.03, 0.03) * h],
        ],
        dtype=np.float32,
    )
    H_persp = cv2.getPerspectiveTransform(src_quad, src_quad + jitter)
    M_total = H_persp @ H_warp

    warped = cv2.warpPerspective(
        rgb, M_total, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114)
    )
    kps_new = np.zeros_like(kps)
    vis_new = np.zeros_like(vis)
    for k in range(len(vis)):
        if vis[k] < 0.5:
            continue
        p = M_total @ np.array([float(kps[k, 0]), float(kps[k, 1]), 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-6 or not np.all(np.isfinite(p)):
            continue
        nx, ny = float(p[0] / p[2]), float(p[1] / p[2])
        if 3.0 <= nx <= w - 4.0 and 3.0 <= ny <= h - 4.0:
            kps_new[k, 0] = nx
            kps_new[k, 1] = ny
            vis_new[k] = 1.0
    return warped, kps_new, vis_new


def apply_horizontal_motion_blur(rgb: np.ndarray, ksize: int) -> np.ndarray:
    """Apply horizontal camera whip-pan blur."""
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / float(ksize)
    return cv2.filter2D(rgb, -1, kernel)


def build_kp_gaussian_targets(
    kps_896: np.ndarray,
    vis: np.ndarray,
    hm_h: int,
    hm_w: int,
    stride: int,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized 2D Gaussian probability maps (33, hm_h, hm_w) + continuous coords (33, 2) in heatmap cells."""
    targets = np.zeros((len(vis), hm_h, hm_w), dtype=np.float32)
    hm_coords = np.zeros((len(vis), 2), dtype=np.float32)
    xs = np.arange(hm_w, dtype=np.float32)[None, :]
    ys = np.arange(hm_h, dtype=np.float32)[:, None]
    inv2s2 = 0.5 / (sigma * sigma)

    for k in range(len(vis)):
        if vis[k] < 0.5:
            continue
        hx = float(np.clip(kps_896[k, 0] / float(stride), 0.0, hm_w - 1.0))
        hy = float(np.clip(kps_896[k, 1] / float(stride), 0.0, hm_h - 1.0))
        hm_coords[k, 0] = hx
        hm_coords[k, 1] = hy
        g = np.exp(-((xs - hx) ** 2 + (ys - hy) ** 2) * inv2s2)
        s = float(g.sum())
        if s > 1e-8:
            targets[k] = g / s
    return targets, hm_coords


class CourtKeypointDataset(Dataset):
    """896x512 multi-arena court keypoint dataset with online NBA Cup floor repainting & PiP negatives."""

    def __init__(
        self,
        rows: list[dict],
        data_root: Path,
        cfg: dict[str, Any],
        is_train: bool = True,
        nba_json_path: Path = DEFAULT_NBA_JSON,
        deterministic_cup_eval: bool = False,
        eval_seed: int = 2025,
    ):
        self.rows = rows
        self.data_root = Path(data_root)
        self.cfg = cfg
        self.is_train = is_train
        self.deterministic_cup_eval = bool(deterministic_cup_eval)
        self.eval_seed = int(eval_seed)
        self.seed = int(cfg.get("seed", 42))
        self.epoch = 0
        self.w = int(cfg["kp_w"])
        self.h = int(cfg["kp_h"])
        self.hm_w = int(cfg["hm_w"])
        self.hm_h = int(cfg["hm_h"])
        self.stride = int(cfg["hm_stride"])
        self.sigma = float(cfg["hm_sigma"])
        self.repaint_prob = float(cfg.get("repaint_prob", 0.60)) if is_train else 0.0
        self.line_recolor_prob = float(cfg.get("line_recolor_prob", 0.25))
        self.color_jitter_prob = float(cfg.get("color_jitter_prob", 0.80)) if is_train else 0.0
        self.scorebug_prob = float(cfg.get("scorebug_prob", 0.55)) if is_train else 0.0
        self.pip_neg_prob = float(cfg.get("pip_neg_prob", 0.06)) if is_train else 0.0
        self.need_clean_input = str(cfg.get("teacher_distill", "off")) != "off"
        # Keep per-worker RAM flat on both Windows and Colab Linux VMs (no unbounded mask cache in forked workers)
        cache_cap = 0
        self.repainter = (
            NBAFloorRepainter(nba_json_path, max_cache_items=cache_cap)
            if (self.repaint_prob > 0.0 or self.deterministic_cup_eval)
            else None
        )
        self.cutaway_images = [r["image"] for r in rows if int(r.get("is_broadcast", 1)) == 0]

    def __len__(self) -> int:
        return len(self.rows)

    def _read_rgb(self, rel_path: str) -> np.ndarray:
        img_p = self.data_root / rel_path
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read court image: {img_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != self.w or rgb.shape[0] != self.h:
            rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return rgb

    def set_epoch(self, epoch: int) -> None:
        """Advance per-epoch deterministic augmentation seed."""
        self.epoch = int(epoch)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.get_with_rng(idx, rng=None)

    def get_with_rng(self, idx: int, rng: random.Random | None = None) -> dict[str, Any]:
        rec = self.rows[idx]
        r = rng if rng is not None else random.Random(self.seed + self.epoch * max(1, len(self.rows)) + idx)
        rgb = self._read_rgb(rec["image"])
        is_bc = int(rec["is_broadcast"])
        kps = np.asarray(rec["kps_896"], dtype=np.float32).copy()
        vis = np.asarray(rec["vis"], dtype=np.float32).copy()
        court_style = str(rec.get("court_style", "regular")).lower()
        H_raw = rec.get("H_896")
        H_896 = np.asarray(H_raw, dtype=np.float64).reshape(3, 3) if H_raw is not None else None
        player_boxes = rec.get("player_boxes_896") or None
        orig_wh = rec.get("orig_wh") or None

        rgb_for_teacher = rgb.copy() if self.need_clean_input else None
        geo_warped = False
        repainted = False

        if (not self.is_train) and self.deterministic_cup_eval and is_bc == 1 and self.repainter is not None:
            # Deterministic NBA Cup / dark-paint / warm-wood repaint across validation frames
            from nba_floor_repaint import NBA_2025_PALETTES

            det_rng = random.Random(self.eval_seed + idx * 7919)
            pal = NBA_2025_PALETTES[idx % len(NBA_2025_PALETTES)]
            rgb_rep, rep_info = self.repainter.repaint(
                rgb,
                H=H_896,
                kps_xy=kps,
                vis=vis,
                player_boxes=player_boxes,
                palette=pal,
                rng=det_rng,
                add_glare=(idx % 2 == 0),
                preserve_letterbox=True,
                cache_key=rec["image"],
                line_recolor_p=self.line_recolor_prob,
                orig_wh=orig_wh,
            )
            if rep_info.get("applied"):
                rgb = rgb_rep
                repainted = True

        if self.is_train:
            # 0. Synthetic PiP / split-screen / interview hard negative (suppresses all 33 vis logits!)
            if is_bc == 1 and self.pip_neg_prob > 0.0 and r.random() < self.pip_neg_prob:
                bg_rgb = None
                if self.cutaway_images and r.random() < 0.65:
                    try:
                        bg_rgb = self._read_rgb(r.choice(self.cutaway_images))
                    except Exception:
                        bg_rgb = None
                rgb = synthesize_pip_interview_negative(rgb, bg_rgb=bg_rgb, rng=r)
                is_bc = 0
                vis[:] = 0.0
                kps[:] = 0.0
                geo_warped = True

            # 1. Exact NBA-geometry multi-region NBA Cup / 2025 arena floor repainting (BEFORE flip/warp!)
            if is_bc == 1 and self.repainter is not None and r.random() < self.repaint_prob:
                rgb_rep, rep_info = self.repainter.repaint(
                    rgb,
                    H=H_896,
                    kps_xy=kps,
                    vis=vis,
                    player_boxes=player_boxes,
                    rng=r,
                    preserve_letterbox=True,
                    cache_key=rec["image"],
                    line_recolor_p=self.line_recolor_prob,
                    orig_wh=orig_wh,
                )
                if rep_info.get("applied"):
                    rgb = rgb_rep
                    repainted = True

            # 2. Exact 33-keypoint horizontal flip (court x -> L - x, y -> y)
            if r.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                if rgb_for_teacher is not None:
                    rgb_for_teacher = np.ascontiguousarray(rgb_for_teacher[:, ::-1, :])
                if is_bc == 1:
                    kps = kps[HFLIP_PERM_33]
                    vis = vis[HFLIP_PERM_33]
                    mask = vis > 0.5
                    kps[mask, 0] = (self.w - 1.0) - kps[mask, 0]

            # 3. Fast-pan perspective / affine warp
            if r.random() < 0.65:
                rgb_w, kps_w, vis_w = apply_fast_pan_warp(rgb, kps, vis, rng=r)
                if is_bc == 0 or float(vis_w.sum()) >= 4.0:
                    rgb, kps, vis = rgb_w, kps_w, vis_w
                    geo_warped = True

            # 4. Strong color gamut & arena lighting jitter
            if r.random() < self.color_jitter_prob:
                rgb = randomize_arena_court_colors(rgb, strong=(not repainted), rng=r)
                if (not geo_warped) and orig_wh is not None:
                    rgb = refill_letterbox_bars(rgb, orig_wh=orig_wh, pad_val=114)

            # 5. Synthetic ESPN/TNT/ABC/RSN top & bottom scorebug overlays
            if r.random() < self.scorebug_prob:
                rgb, kps, vis = add_synthetic_scorebug(rgb, kps, vis, rng=r)

            # 6. Horizontal whip-pan motion blur & random player-shaped occlusions
            if r.random() < 0.30:
                rgb = apply_horizontal_motion_blur(rgb, r.choice([3, 5, 7, 9]))
            if r.random() < 0.35:
                for _ in range(r.randint(1, 3)):
                    pw = r.randint(18, 46)
                    ph = r.randint(52, 130)
                    px0 = r.randint(0, self.w - pw)
                    py0 = r.randint(0, self.h - ph)
                    col = tuple(int(r.randint(15, 230)) for _ in range(3))
                    rgb[py0:py0 + ph, px0:px0 + pw] = col

        if is_bc == 0:
            vis[:] = 0.0
            kps[:] = 0.0

        x = (rgb.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
        if rgb_for_teacher is not None:
            x_clean = (rgb_for_teacher.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
            clean_t = torch.from_numpy(np.ascontiguousarray(x_clean))
        else:
            clean_t = torch.empty(0, dtype=torch.float32)
        hm_targets, hm_coords = build_kp_gaussian_targets(kps, vis, self.hm_h, self.hm_w, self.stride, self.sigma)

        # Gated teacher distillation ONLY allowed on un-repainted, un-warped REGULAR wood broadcast frames!
        can_distill = 1.0 if (is_bc == 1 and not geo_warped and not repainted and court_style == "regular") else 0.0

        return {
            "input": torch.from_numpy(np.ascontiguousarray(x)),
            "clean_input": clean_t,
            "can_distill": torch.tensor(can_distill, dtype=torch.float32),
            "hm_target": torch.from_numpy(hm_targets),
            "hm_coords": torch.from_numpy(hm_coords),
            "kps_896": torch.from_numpy(kps),
            "vis": torch.from_numpy(vis),
            "is_broadcast": torch.tensor(float(is_bc), dtype=torch.float32),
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


def build_arena_balanced_sampler(rows: list[dict], alpha: float = 0.85) -> WeightedRandomSampler | None:
    """Create an arena-balanced `WeightedRandomSampler` so all arenas contribute equitably."""
    if not rows:
        return None
    arenas = [str(r.get("arena_id") or r.get("clip") or "default") for r in rows]
    counts = Counter(arenas)
    if len(counts) <= 1 or alpha <= 0.0:
        return None
    weights = [1.0 / (float(counts[a]) ** float(alpha)) for a in arenas]
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(rows), replacement=True)


# ---------------------------------------------------------------------------
# Model & Strict 2-Output FP32 ONNX Export Wrapper
# ---------------------------------------------------------------------------
class ConvBnSiLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CourtKeypointV2Net(nn.Module):
    """Multi-arena 33-keypoint + visibility detector (parameter-compatible with v2 checkpoints).

    Train-time output: `(heatmaps (B,33,128,224), visibility (B,33), broadcast_logit (B,1))`.
    ONNX export MUST wrap in `DropInCourtKeypointWrapper` to emit STRICT 2-output FP32 ONNX!
    """

    def __init__(self, backbone_name: str = "hrnet_w18", fpn_dim: int = 192, num_kp: int = 33, pretrained: bool = True):
        super().__init__()
        import timm

        self.num_kp = int(num_kp)
        try:
            self.backbone = timm.create_model(
                backbone_name, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4)
            )
            self.backbone_name = backbone_name
        except Exception as exc:
            print(f"[WARN] Could not create backbone '{backbone_name}' ({exc}); falling back to 'resnet34'.")
            self.backbone = timm.create_model(
                "resnet34", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4)
            )
            self.backbone_name = "resnet34"

        chs = list(self.backbone.feature_info.channels())
        assert len(chs) == 4, f"Expected 4 FPN feature levels, got {chs}"

        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_dim, kernel_size=1, bias=False) for c in chs])
        self.lat_bn = nn.ModuleList([nn.BatchNorm2d(fpn_dim) for _ in chs])
        self.smooth = nn.ModuleList([ConvBnSiLU(fpn_dim, fpn_dim, k=3, p=1) for _ in range(3)])

        self.fuse_p2 = nn.Sequential(
            ConvBnSiLU(fpn_dim * 2, fpn_dim, k=3, p=1),
            ConvBnSiLU(fpn_dim, fpn_dim, k=3, p=1),
        )
        self.hm_head = nn.Sequential(
            ConvBnSiLU(fpn_dim, fpn_dim, k=3, p=1),
            nn.Conv2d(fpn_dim, num_kp, kernel_size=1),
        )
        self.vis_mlp = nn.Sequential(
            nn.Linear(fpn_dim * 2 + 2, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )
        # Auxiliary training-only head (NEVER exported into ONNX!)
        self.broadcast_head = nn.Sequential(
            nn.Linear(chs[-1] * 2, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c2, c3, c4, c5 = self.backbone(x)

        p5 = self.lat_bn[3](self.lat[3](c5))
        p4 = self.smooth[2](self.lat_bn[2](self.lat[2](c4)) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth[1](self.lat_bn[1](self.lat[1](c3)) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth[0](self.lat_bn[0](self.lat[0](c2)) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))

        p3_up = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse_p2(torch.cat([p2, p3_up], dim=1))
        heatmaps = self.hm_head(feat)  # (B, 33, 128, 224)

        B, K, Hh, Hw = heatmaps.shape
        hm_flat = heatmaps.reshape(B, K, Hh * Hw)
        att = F.softmax(hm_flat, dim=-1)
        feat_flat = feat.reshape(B, feat.shape[1], Hh * Hw).transpose(1, 2)
        kp_local = torch.bmm(att, feat_flat)
        global_p2 = feat.mean(dim=(2, 3), keepdim=False).unsqueeze(1).expand(B, K, -1)
        hm_max = hm_flat.max(dim=-1, keepdim=True).values
        hm_mean = hm_flat.mean(dim=-1, keepdim=True)
        vis_in = torch.cat([kp_local, global_p2, hm_max, hm_mean], dim=-1)
        visibility = self.vis_mlp(vis_in).squeeze(-1)  # (B, 33)

        g_avg = c5.mean(dim=(2, 3))
        g_max = c5.amax(dim=(2, 3))
        broadcast_logit = self.broadcast_head(torch.cat([g_avg, g_max], dim=1))
        return heatmaps, visibility, broadcast_logit


class DropInCourtKeypointWrapper(nn.Module):
    """STRICT 2-output FP32 ONNX export wrapper (`heatmaps (B,33,128,224)` + `visibility (B,33)`).

    Matches C++ `OrtRuntime.cpp` (FP32-only check) and Python P1/P3 `vis_idx` contract verbatim.
    """

    def __init__(self, core: CourtKeypointV2Net):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heatmaps, visibility, _ = self.core(x)
        return heatmaps.float(), visibility.float()


class CourtKeypointLoss(nn.Module):
    """FP16-safe Spatial KL-Div + DSNT Smooth-L1 + Cutaway/PiP-Weighted Visibility BCE."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.hm_h = int(cfg["hm_h"])
        self.hm_w = int(cfg["hm_w"])
        self.w_hm_kl = float(cfg["w_hm_kl"])
        self.w_dsnt = float(cfg["w_dsnt_l1"])
        self.w_vis = float(cfg["w_vis_bce"])
        self.w_cut_mult = float(cfg["w_cutaway_vis_mult"])
        self.w_bc = float(cfg["w_broadcast_bce"])
        self.register_buffer("grid_x", torch.arange(self.hm_w, dtype=torch.float32).view(1, 1, 1, self.hm_w))
        self.register_buffer("grid_y", torch.arange(self.hm_h, dtype=torch.float32).view(1, 1, self.hm_h, 1))

    def forward(self, hm_logits: torch.Tensor, vis_logits: torch.Tensor, bc_logit: torch.Tensor, batch: dict) -> dict[str, torch.Tensor]:
        hm_f = hm_logits.float()
        vis_f = vis_logits.float()
        bc_f = bc_logit.float().squeeze(-1)

        hm_tgt = batch["hm_target"].to(hm_f.device, non_blocking=True).float()
        hm_coords = batch["hm_coords"].to(hm_f.device, non_blocking=True).float()
        vis_tgt = batch["vis"].to(hm_f.device, non_blocking=True).float()
        is_bc = batch["is_broadcast"].to(hm_f.device, non_blocking=True).float()

        B, K, Hh, Hw = hm_f.shape
        log_p = F.log_softmax(hm_f.reshape(B, K, -1), dim=-1)
        probs = log_p.exp().reshape(B, K, Hh, Hw)

        vis_mask = vis_tgt * is_bc.unsqueeze(1)
        n_vis = vis_mask.sum().clamp(min=1.0)
        kl_per_kp = F.kl_div(log_p, hm_tgt.reshape(B, K, -1), reduction="none").sum(dim=-1)
        loss_kl = (kl_per_kp * vis_mask).sum() / n_vis

        pred_x = (probs * self.grid_x).sum(dim=(2, 3))
        pred_y = (probs * self.grid_y).sum(dim=(2, 3))
        pred_xy = torch.stack([pred_x, pred_y], dim=-1)
        l1_per_kp = F.smooth_l1_loss(pred_xy, hm_coords, beta=1.0, reduction="none").sum(dim=-1)
        loss_dsnt = (l1_per_kp * vis_mask).sum() / n_vis

        # Strongly suppress all 33 visibility logits on cutaway / PiP / interview negatives!
        vis_bce_raw = F.binary_cross_entropy_with_logits(vis_f, vis_tgt, reduction="none")
        sample_w = torch.where(is_bc > 0.5, torch.ones_like(is_bc), torch.full_like(is_bc, self.w_cut_mult))
        loss_vis = (vis_bce_raw * sample_w.unsqueeze(1)).mean()

        loss_bc = F.binary_cross_entropy_with_logits(bc_f, is_bc)
        total = self.w_hm_kl * loss_kl + self.w_dsnt * loss_dsnt + self.w_vis * loss_vis + self.w_bc * loss_bc
        return {
            "total": total,
            "kl": loss_kl.detach(),
            "dsnt": loss_dsnt.detach(),
            "vis": loss_vis.detach(),
            "bc": loss_bc.detach(),
        }


# ---------------------------------------------------------------------------
# Sub-pixel Evaluation & Gated Teacher Helper
# ---------------------------------------------------------------------------
def extract_kp_subpix_896(hm: np.ndarray, vis: np.ndarray, stride: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3x3 sub-pixel peak decoder matching `tools/fullgame_calib_v2.py::extract_kp_subpix`."""
    probs = (1.0 / (1.0 + np.exp(-np.clip(vis.reshape(-1), -20.0, 20.0)))).astype(np.float32)
    K, Hh, Hw = hm.shape
    hm_flat = hm.reshape(K, Hh * Hw)
    argmax_idx = np.argmax(hm_flat, axis=1)
    hy = (argmax_idx // Hw).astype(np.float64)
    hx = (argmax_idx % Hw).astype(np.float64)
    for k in range(K):
        cx_i, cy_i = int(hx[k]), int(hy[k])
        if 1 <= cx_i < Hw - 1 and 1 <= cy_i < Hh - 1:
            patch = hm[k, cy_i - 1:cy_i + 2, cx_i - 1:cx_i + 2].astype(np.float64)
            patch = np.maximum(0.0, patch - patch.min())
            s = float(patch.sum())
            if s > 1e-8:
                dx = float(patch[:, 2].sum() - patch[:, 0].sum()) / s
                dy = float(patch[2, :].sum() - patch[0, :].sum()) / s
                hx[k] += float(np.clip(dx, -0.5, 0.5))
                hy[k] += float(np.clip(dy, -0.5, 0.5))
    return (hx * stride).astype(np.float32), (hy * stride).astype(np.float32), probs


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without requiring scikit-learn."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


class GatedTeacherDistiller:
    """Optional v1 teacher wrapper that ONLY distills on regular wood courts when teacher error < 4px."""

    def __init__(self, teacher_onnx_path: Path, max_err_px: float = 4.0, stride: int = 4):
        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        self.sess = ort.InferenceSession(str(teacher_onnx_path), providers=providers)
        t_inp = self.sess.get_inputs()[0]
        t_outs = self.sess.get_outputs()
        self.inp_name = t_inp.name
        self.hm_idx = 0 if len(t_outs[0].shape) == 4 else 1
        self.vis_idx = 1 - self.hm_idx
        self.static_b1 = isinstance(t_inp.shape[0], int) and t_inp.shape[0] == 1
        self.max_err_px = float(max_err_px)
        self.stride = int(stride)

    def run_gated(
        self,
        clean_input_cpu: np.ndarray,
        gt_kps_cpu: np.ndarray,
        gt_vis_cpu: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run teacher and return `(t_hm, t_vis, gate_mask)` where `gate_mask[i]==1` iff median error < max_err_px."""
        if self.static_b1:
            hms, viss = [], []
            for i in range(clean_input_cpu.shape[0]):
                outs = self.sess.run(None, {self.inp_name: clean_input_cpu[i:i + 1]})
                hms.append(outs[self.hm_idx])
                viss.append(outs[self.vis_idx])
            t_hm = np.concatenate(hms, axis=0)
            t_vis = np.concatenate(viss, axis=0)
        else:
            outs = self.sess.run(None, {self.inp_name: clean_input_cpu})
            t_hm, t_vis = outs[self.hm_idx], outs[self.vis_idx]

        gate = np.zeros(t_hm.shape[0], dtype=np.float32)
        for i in range(t_hm.shape[0]):
            px, py, probs = extract_kp_subpix_896(t_hm[i], t_vis[i], stride=self.stride)
            gv = gt_vis_cpu[i] > 0.5
            pv = probs >= 0.55
            both = gv & pv
            if int(both.sum()) >= 4:
                errs = np.hypot(px[both] - gt_kps_cpu[i, both, 0], py[both] - gt_kps_cpu[i, both, 1])
                if float(np.median(errs)) < self.max_err_px:
                    gate[i] = 1.0
        return t_hm, t_vis, gate


@torch.no_grad()
def evaluate_court_model(model: nn.Module, loader: DataLoader, device: torch.device, cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate PCK@4px/8px, median error, visibility F1, and drop-in 2-output cutaway ROC-AUC."""
    model.eval()
    kp_errs: list[float] = []
    vis_tp = vis_fp = vis_fn = 0
    vis60_tp = vis60_fp = vis60_fn = 0
    bc_labels: list[int] = []
    bc_vis_scores: list[float] = []
    cutaway_max_vis: list[float] = []

    for batch in loader:
        inp = batch["input"].to(device, non_blocking=True)
        gt_kps = batch["kps_896"].numpy()
        gt_vis = batch["vis"].numpy()
        is_bc = batch["is_broadcast"].numpy()

        with _amp_autocast(bool(cfg["use_amp_fp16"]), device, cfg.get("_amp_dtype", torch.float16)):
            hm_out, vis_out, _ = model(inp)
        hm_np = hm_out.float().cpu().numpy()
        vis_np = vis_out.float().cpu().numpy()

        for i in range(hm_np.shape[0]):
            px, py, probs = extract_kp_subpix_896(hm_np[i], vis_np[i], stride=int(cfg["hm_stride"]))
            gv = gt_vis[i] > 0.5
            pv50 = probs >= 0.50
            pv60 = probs >= 0.60

            vis_tp += int(np.sum(pv50 & gv))
            vis_fp += int(np.sum(pv50 & (~gv)))
            vis_fn += int(np.sum((~pv50) & gv))

            vis60_tp += int(np.sum(pv60 & gv))
            vis60_fp += int(np.sum(pv60 & (~gv)))
            vis60_fn += int(np.sum((~pv60) & gv))

            bc_labels.append(int(is_bc[i] > 0.5))
            bc_vis_scores.append(float(np.mean(np.sort(probs)[-5:])))

            if is_bc[i] > 0.5:
                for k in range(33):
                    if gv[k]:
                        kp_errs.append(float(math.hypot(px[k] - gt_kps[i, k, 0], py[k] - gt_kps[i, k, 1])))
            else:
                cutaway_max_vis.append(float(np.max(probs)))

    errs = np.asarray(kp_errs, dtype=np.float64) if kp_errs else np.array([999.0])
    pck_4px = float(np.mean(errs <= 4.0))
    pck_8px = float(np.mean(errs <= 8.0))
    med_err = float(np.median(errs))
    mean_err = float(np.mean(errs))
    vis_f1_50 = 2.0 * vis_tp / max(1, 2 * vis_tp + vis_fp + vis_fn)
    vis_f1_60 = 2.0 * vis60_tp / max(1, 2 * vis60_tp + vis60_fp + vis60_fn)
    auc_vis = compute_roc_auc(np.array(bc_labels), np.array(bc_vis_scores))
    cut_fp_rate = float(np.mean(np.array(cutaway_max_vis) >= 0.60)) if cutaway_max_vis else 0.0

    return {
        "pck_4px": round(pck_4px, 4),
        "pck_8px": round(pck_8px, 4),
        "median_err_px": round(med_err, 2),
        "mean_err_px": round(mean_err, 2),
        "vis_f1_50": round(vis_f1_50, 4),
        "vis_f1_60": round(vis_f1_60, 4),
        "cutaway_auc_dropin": round(auc_vis, 4) if math.isfinite(auc_vis) else None,
        "cutaway_kp60_leak_rate": round(cut_fp_rate, 4),
    }


def export_and_verify_court_onnx(
    core_cpu: CourtKeypointV2Net,
    out_onnx_path: Path,
    val_sample_in: torch.Tensor,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Export STRICT 2-output FP32 ONNX (`heatmaps`, `visibility`) and validate via `onnx` + `onnxruntime`."""
    import onnx
    import onnxruntime as ort

    out_onnx_path = Path(out_onnx_path)
    if out_onnx_path.name.lower() in PROTECTED_ONNX_NAMES:
        raise RuntimeError(f"REFUSED: '{out_onnx_path.name}' is a protected baseline ONNX file and must NEVER be overwritten!")
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    core_cpu = core_cpu.cpu().eval()
    dropin_cpu = DropInCourtKeypointWrapper(core_cpu).eval()
    kp_h, kp_w = int(cfg["kp_h"]), int(cfg["kp_w"])
    hm_h, hm_w = int(cfg["hm_h"]), int(cfg["hm_w"])
    dynamic = not bool(cfg.get("static_batch_1", False))

    dummy_in = torch.randn(1, 3, kp_h, kp_w, dtype=torch.float32)
    kwargs: dict[str, Any] = dict(
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["heatmaps", "visibility"],
    )
    if dynamic:
        kwargs["dynamic_axes"] = {
            "input": {0: "batch"},
            "heatmaps": {0: "batch"},
            "visibility": {0: "batch"},
        }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(dropin_cpu, dummy_in, str(out_onnx_path), **kwargs)
    m_onnx = onnx.load(str(out_onnx_path))
    onnx.checker.check_model(m_onnx)

    # Immediate strict ORT contract validation (2 outputs, FP32, exact spatial shapes, parity < 1e-3)
    sess = ort.InferenceSession(str(out_onnx_path), providers=["CPUExecutionProvider"])
    inps = sess.get_inputs()
    outs = sess.get_outputs()
    assert len(inps) == 1, f"Expected 1 input, got {len(inps)}"
    assert len(outs) == 2, f"CRITICAL ABI VIOLATION: expected STRICT 2 outputs (heatmaps, visibility), got {len(outs)}: {[o.name for o in outs]}"
    assert inps[0].name == "input" and inps[0].type == "tensor(float)", f"Bad input spec: {inps[0]}"
    assert outs[0].name == "heatmaps" and outs[0].type == "tensor(float)", f"Bad output[0] spec: {outs[0]}"
    assert outs[1].name == "visibility" and outs[1].type == "tensor(float)", f"Bad output[1] spec: {outs[1]}"

    val_x = val_sample_in[: (1 if not dynamic else min(2, val_sample_in.shape[0]))].float().cpu()
    with torch.no_grad():
        pt_hm, pt_vis = dropin_cpu(val_x)
        pt_hm_np, pt_vis_np = pt_hm.numpy(), pt_vis.numpy()

    ort_hm, ort_vis = sess.run(["heatmaps", "visibility"], {"input": val_x.numpy()})
    b = int(val_x.shape[0])
    assert ort_hm.shape == (b, 33, hm_h, hm_w) and ort_hm.dtype == np.float32, f"Bad heatmaps output: {ort_hm.shape} {ort_hm.dtype}"
    assert ort_vis.shape == (b, 33) and ort_vis.dtype == np.float32, f"Bad visibility output: {ort_vis.shape} {ort_vis.dtype}"
    assert np.all(np.isfinite(ort_hm)) and np.all(np.isfinite(ort_vis)), "Non-finite ONNX outputs!"

    hm_diff = float(np.max(np.abs(pt_hm_np - ort_hm)))
    vis_diff = float(np.max(np.abs(pt_vis_np - ort_vis)))
    assert hm_diff < 1e-3 and vis_diff < 1e-3, f"ONNX parity error too large: hm={hm_diff}, vis={vis_diff}"

    return {
        "onnx_path": str(out_onnx_path),
        "size_mb": round(out_onnx_path.stat().st_size / (1024.0 ** 2), 2),
        "inputs": [(i.name, list(i.shape), i.type) for i in inps],
        "outputs": [(o.name, list(o.shape), o.type) for o in outs],
        "heatmaps_max_abs": hm_diff,
        "visibility_max_abs": vis_diff,
    }


def train_court_kp(args: argparse.Namespace) -> dict[str, Any]:
    """Full end-to-end training, evaluation, and strict 2-output FP32 ONNX export."""
    cfg = dict(DEFAULT_CFG)
    cfg["backbone"] = args.backbone
    cfg["fpn_dim"] = args.fpn_dim
    cfg["epochs"] = args.epochs
    cfg["warmup_epochs"] = args.warmup_epochs
    cfg["lr"] = args.lr
    cfg["repaint_prob"] = args.repaint_prob
    cfg["line_recolor_prob"] = float(getattr(args, "line_recolor_prob", 0.25))
    cfg["pip_neg_prob"] = args.pip_neg_prob
    cfg["teacher_distill"] = args.teacher_distill
    cfg["teacher_onnx_path"] = str(args.teacher_onnx) if args.teacher_onnx else ""
    cfg["teacher_max_err_px"] = args.teacher_max_err_px
    cfg["arena_balance_alpha"] = args.arena_balance_alpha
    cfg["static_batch_1"] = bool(args.static_batch_1)
    cfg["use_amp_fp16"] = not bool(args.no_amp)
    cfg["seed"] = args.seed

    seed_everything(cfg["seed"])
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    bs, ga, vram_gb = detect_gpu_and_batch_config(device, args.batch_size, args.grad_accum)
    cfg["batch_size"] = bs
    cfg["grad_accum"] = ga
    amp_dtype = resolve_amp_dtype(device, getattr(args, "amp_dtype", "auto"), cfg["use_amp_fp16"])
    cfg["_amp_dtype"] = amp_dtype
    if os.name == "nt":
        # Keep Windows virtual commit memory lean (avoids OpenCV/PyTorch 24-thread TLS bloat & ArrayMemoryError)
        cv2.setNumThreads(2)
        if args.num_workers > 0:
            print(f"[CourtKP] Windows detected: overriding num_workers={args.num_workers} -> 0 (avoids spawn MemoryError)", flush=True)
    else:
        # Critical on Linux Colab: disable OpenCV internal thread pool before DataLoader fork() to prevent deadlocks & RAM bloat
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    cfg["num_workers"] = detect_num_workers(device, vram_gb, requested_workers=int(args.num_workers))
    if os.name != "nt" and int(args.num_workers) < 0 and cfg["num_workers"] > 2:
        # Auto mode caps forked workers to 2 on Linux VMs; explicit --num-workers is respected.
        cfg["num_workers"] = 2

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_dir)
    nba_json_path = Path(args.nba_json) if getattr(args, "nba_json", None) else resolve_default_nba_json()
    copy_out_dir = Path(args.copy_outputs_to) if getattr(args, "copy_outputs_to", None) else None

    if args.dataset_zip and Path(args.dataset_zip).is_file():
        data_root = extract_dataset_zip(Path(args.dataset_zip), data_root)

    assert (data_root / "train.jsonl").is_file(), f"Missing {data_root / 'train.jsonl'}"
    assert (data_root / "val.jsonl").is_file(), f"Missing {data_root / 'val.jsonl'}"

    train_rows = load_jsonl(data_root / "train.jsonl")
    val_rows = load_jsonl(data_root / "val.jsonl")
    meta_path = data_root / "meta.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    # Optional explicit arena-disjoint re-split override
    if args.val_arenas:
        val_set = {a.strip().upper() for a in args.val_arenas if a.strip()}
        all_rows = train_rows + val_rows
        train_rows = [r for r in all_rows if str(r.get("arena_id", "")).upper() not in val_set]
        val_rows = [r for r in all_rows if str(r.get("arena_id", "")).upper() in val_set]

    assert len(train_rows) > 0, f"Empty train_rows after filtering (val_arenas={args.val_arenas})!"
    assert len(val_rows) > 0, f"Empty val_rows after filtering (val_arenas={args.val_arenas})!"

    # Strict zero-leakage assertions (wasdal_seg clip & parent window, FORBIDDEN_TEST_ARENAS, shots, images, arenas)
    w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW
    for r in train_rows + val_rows:
        clip_l = str(r.get("clip", "")).strip().lower()
        arena_u = str(r.get("arena_id", "")).strip().upper()
        assert "wasdal_seg" not in clip_l, "ZERO-LEAK VIOLATION: wasdal_seg present!"
        assert arena_u not in FORBIDDEN_TEST_ARENAS, (
            f"ZERO-LEAK VIOLATION: unseen test arena '{arena_u}' in FORBIDDEN_TEST_ARENAS {sorted(FORBIDDEN_TEST_ARENAS)}!"
        )
        if clip_l == WASDAL_SEG_PARENT_CLIP.lower() and r.get("frame_idx") is not None:
            fi = int(r["frame_idx"])
            assert not (w0 <= fi <= w1), (
                f"ZERO-LEAK VIOLATION: {WASDAL_SEG_PARENT_CLIP} frame {fi} inside wasdal_seg window [{w0}..{w1}]!"
            )
    tr_shots = {r["shot_id"] for r in train_rows}
    va_shots = {r["shot_id"] for r in val_rows}
    assert tr_shots.isdisjoint(va_shots), "Shot leakage detected between train and val!"
    tr_imgs = {r["image"] for r in train_rows}
    va_imgs = {r["image"] for r in val_rows}
    assert tr_imgs.isdisjoint(va_imgs), "Image leakage detected between train and val!"
    tr_arenas = {str(r.get("arena_id", r["clip"])).strip().upper() for r in train_rows}
    va_arenas = {str(r.get("arena_id", r["clip"])).strip().upper() for r in val_rows}
    if len(tr_arenas | va_arenas) >= 2:
        assert tr_arenas.isdisjoint(va_arenas), f"Arena leakage detected: {tr_arenas & va_arenas}"

    print(
        f"[CourtKP] Device={device} (VRAM={vram_gb:.1f}GB, amp={amp_dtype}) | bs={bs} x grad_accum={ga} (eff={bs * ga}) | "
        f"workers={cfg['num_workers']} | train={len(train_rows)} val={len(val_rows)} | "
        f"train_arenas={sorted(tr_arenas)} val_arenas={sorted(va_arenas)} | "
        f"repaint_p={cfg['repaint_prob']} line_recolor_p={cfg['line_recolor_prob']} teacher_distill={cfg['teacher_distill']}",
        flush=True,
    )

    prefetch_threads = int(getattr(args, "prefetch_threads", 0))

    def _make_loader(ds: Dataset, shuffle: bool = False, sampler: Any = None, drop_last: bool = False, is_eval: bool = False) -> Any:
        if cfg["num_workers"] == 0 and prefetch_threads > 1 and device.type == "cuda":
            return ThreadedPrefetchLoader(
                ds,
                batch_size=bs,
                shuffle=shuffle,
                sampler=sampler,
                drop_last=drop_last,
                num_threads=prefetch_threads,
                prefetch_batches=2,
                seed=cfg["seed"],
            )
        nw = 0 if is_eval else int(cfg["num_workers"])
        dl_kwargs: dict[str, Any] = {
            "batch_size": bs,
            "shuffle": shuffle,
            "sampler": sampler,
            "num_workers": nw,
            "pin_memory": (device.type == "cuda" and os.name != "nt" and not is_eval),
            "drop_last": drop_last,
            "persistent_workers": False,
        }
        if nw > 0:
            dl_kwargs["prefetch_factor"] = 2
        return DataLoader(ds, **dl_kwargs)

    train_ds = CourtKeypointDataset(train_rows, data_root, cfg, is_train=True, nba_json_path=nba_json_path)
    val_ds = CourtKeypointDataset(val_rows, data_root, cfg, is_train=False, nba_json_path=nba_json_path)
    val_cup_loader: Any = None
    if bool(getattr(args, "eval_nba_cup", False)):
        val_cup_ds = CourtKeypointDataset(
            val_rows,
            data_root,
            cfg,
            is_train=False,
            nba_json_path=nba_json_path,
            deterministic_cup_eval=True,
            eval_seed=cfg["seed"] + 2025,
        )
        val_cup_loader = _make_loader(val_cup_ds, shuffle=False, sampler=None, drop_last=False, is_eval=True)

    sampler = build_arena_balanced_sampler(train_rows, alpha=cfg["arena_balance_alpha"])
    train_loader = _make_loader(
        train_ds,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(len(train_ds) >= bs),
        is_eval=False,
    )
    val_loader = _make_loader(val_ds, shuffle=False, sampler=None, drop_last=False, is_eval=True)

    # Resolve Round 0 warm-start checkpoint
    init_ckpt_path: Path | None = None
    if args.round0_init == "auto":
        if DEFAULT_ROUND0_INIT_R0.is_file():
            init_ckpt_path = DEFAULT_ROUND0_INIT_R0
        elif DEFAULT_ROUND0_INIT.is_file():
            init_ckpt_path = DEFAULT_ROUND0_INIT
    elif args.round0_init and args.round0_init.lower() != "none":
        init_ckpt_path = Path(args.round0_init)
        if not init_ckpt_path.is_file():
            raise FileNotFoundError(f"--round0-init checkpoint not found: {init_ckpt_path}")

    use_pretrained_backbone = (init_ckpt_path is None) and (not args.no_pretrained)
    model = CourtKeypointV2Net(
        backbone_name=cfg["backbone"],
        fpn_dim=cfg["fpn_dim"],
        num_kp=cfg["num_kp"],
        pretrained=use_pretrained_backbone,
    ).to(device)

    if init_ckpt_path is not None:
        ck_init = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        sd = ck_init["model"] if isinstance(ck_init, dict) and "model" in ck_init else ck_init
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(
            f"[CourtKP] Warm-started from {init_ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )

    criterion = CourtKeypointLoss(cfg).to(device)

    # Optional gated teacher distiller (OFF by default!)
    teacher: GatedTeacherDistiller | None = None
    if cfg["teacher_distill"] == "gated":
        tp = Path(cfg["teacher_onnx_path"]) if cfg["teacher_onnx_path"] else (PROJECT / "bin" / "data" / "models" / "court_keypoints.onnx")
        if tp.is_file():
            teacher = GatedTeacherDistiller(tp, max_err_px=cfg["teacher_max_err_px"], stride=cfg["hm_stride"])
            print(f"[CourtKP] Gated teacher distillation ENABLED (<{cfg['teacher_max_err_px']}px, regular wood only): {tp.name}", flush=True)
        else:
            print(f"[CourtKP] Teacher ONNX not found at {tp}; proceeding with teacher distillation OFF.", flush=True)
    else:
        print("[CourtKP] Teacher distillation OFF (NBA Cup safe).", flush=True)

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": cfg["lr"] * cfg["backbone_lr_mult"]},
            {"params": head_params, "lr": cfg["lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    scaler = _make_grad_scaler(bool(cfg["use_amp_fp16"]), device, amp_dtype)

    def lr_lambda(ep: int) -> float:
        if ep < cfg["warmup_epochs"]:
            return float(ep + 1) / float(max(1, cfg["warmup_epochs"]))
        prog = float(ep - cfg["warmup_epochs"]) / float(max(1, cfg["epochs"] - cfg["warmup_epochs"]))
        min_ratio = cfg["min_lr"] / cfg["lr"]
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_ckpt_path = work_dir / "best_court_kp_v3.pt"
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
            inp = batch["input"].to(device, non_blocking=True)

            with _amp_autocast(bool(cfg["use_amp_fp16"]), device, amp_dtype):
                hm_out, vis_out, bc_out = model(inp)
                losses = criterion(hm_out, vis_out, bc_out, batch)
                loss = losses["total"]

                if teacher is not None:
                    can_d = batch["can_distill"]
                    if float(can_d.sum()) > 0.5:
                        d_idx = torch.nonzero(can_d > 0.5, as_tuple=False).squeeze(-1)
                        t_hm_np, t_vis_np, gate_np = teacher.run_gated(
                            batch["clean_input"][d_idx].numpy(),
                            batch["kps_896"][d_idx].numpy(),
                            batch["vis"][d_idx].numpy(),
                        )
                        if float(gate_np.sum()) > 0.5:
                            gate_t = torch.from_numpy(gate_np).to(device, non_blocking=True).float()
                            t_hm = torch.from_numpy(t_hm_np).to(device, non_blocking=True).float()
                            t_vis = torch.from_numpy(t_vis_np).to(device, non_blocking=True).float()
                            t_vis_prob = torch.sigmoid(t_vis)
                            T = float(cfg["distill_temp"])
                            s_logp = F.log_softmax(hm_out[d_idx].float().flatten(2) / T, dim=-1)
                            t_prob = F.softmax(t_hm.flatten(2) / T, dim=-1)
                            gt_v = batch["vis"][d_idx].to(device, non_blocking=True).float()
                            d_mask = (t_vis_prob >= 0.55).float() * gt_v * gate_t.unsqueeze(1)
                            n_dm = d_mask.sum().clamp(min=1.0)
                            kd_hm = (F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * d_mask).sum() / n_dm * (T * T)
                            vis_diff = (torch.sigmoid(vis_out[d_idx].float()) - t_vis_prob).pow(2).mean(dim=-1)
                            kd_vis = (vis_diff * gate_t).sum() / gate_t.sum().clamp(min=1.0)
                            loss = loss + cfg["distill_hm_weight"] * kd_hm + cfg["distill_vis_weight"] * kd_vis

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
            if step_idx % 150 == 0:
                print(
                    f"  [Ep {epoch:02d}/{cfg['epochs']} step {step_idx}/{len(train_loader)}] "
                    f"avg_loss={ep_loss / n_steps:.4f} ({time.perf_counter() - t_ep:.1f}s)",
                    flush=True,
                )

        scheduler.step()
        avg_loss = ep_loss / max(1, n_steps)
        metrics = evaluate_court_model(model, val_loader, device, cfg)
        auc_term = metrics["cutaway_auc_dropin"] if metrics["cutaway_auc_dropin"] is not None else 0.5
        wood_score = 0.50 * metrics["pck_4px"] + 0.15 * metrics["pck_8px"] + 0.20 * metrics["vis_f1_60"] + 0.15 * auc_term

        cup_metrics: dict[str, Any] | None = None
        if val_cup_loader is not None:
            cup_metrics = evaluate_court_model(model, val_cup_loader, device, cfg)
            cup_auc = cup_metrics["cutaway_auc_dropin"] if cup_metrics["cutaway_auc_dropin"] is not None else 0.5
            cup_score = 0.45 * cup_metrics["pck_4px"] + 0.25 * cup_metrics["pck_8px"] + 0.15 * cup_metrics["vis_f1_60"] + 0.15 * cup_auc
            score = 0.45 * wood_score + 0.55 * cup_score
            metrics["nba_cup_val"] = cup_metrics
        else:
            score = wood_score

        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0

        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), **metrics})
        saved_tag = ""
        if score > best_score:
            best_score = score
            saved_best_this_run = True
            torch.save(
                {
                    "model": model.state_dict(),
                    "backbone": model.backbone_name,
                    "cfg": cfg,
                    "metrics": metrics,
                    "epoch": epoch,
                },
                best_ckpt_path,
            )
            saved_tag = " *BEST*"
            if copy_out_dir is not None:
                try:
                    copy_out_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(best_ckpt_path, copy_out_dir / best_ckpt_path.name)
                except Exception as exc:
                    print(f"[WARN] Mid-run checkpoint sync to {copy_out_dir} failed: {exc}", flush=True)

        cup_str = ""
        if cup_metrics is not None:
            cup_str = (
                f" | CUP: PCK@4={cup_metrics['pck_4px']:.3f} PCK@8={cup_metrics['pck_8px']:.3f} "
                f"med={cup_metrics['median_err_px']}px visF1={cup_metrics['vis_f1_60']:.3f}"
            )
        print(
            f"Ep {epoch:02d}/{cfg['epochs']} | loss={avg_loss:.4f} | "
            f"WOOD: PCK@4={metrics['pck_4px']:.3f} PCK@8={metrics['pck_8px']:.3f} med={metrics['median_err_px']}px "
            f"visF1={metrics['vis_f1_60']:.3f} cutAUC={metrics['cutaway_auc_dropin']} leak={metrics['cutaway_kp60_leak_rate']:.3f}"
            f"{cup_str} | {time.perf_counter() - t_ep:.1f}s | VRAM={peak_vram:.2f}GB{saved_tag}",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Free GPU training state before CPU ONNX export & ORT check (maximizes free Windows commit RAM)
    del optimizer, scheduler, scaler, criterion, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Export STRICT 2-output FP32 ONNX from best checkpoint
    if (not saved_best_this_run) and (not resume):
        raise RuntimeError(f"No valid checkpoint was saved during this run (refusing stale {best_ckpt_path}).")
    if not best_ckpt_path.is_file():
        raise FileNotFoundError(f"Missing best checkpoint for ONNX export: {best_ckpt_path}")
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    core_cpu = CourtKeypointV2Net(
        backbone_name=ckpt["backbone"],
        fpn_dim=cfg["fpn_dim"],
        num_kp=cfg["num_kp"],
        pretrained=False,
    ).cpu().eval()
    core_cpu.load_state_dict(ckpt["model"])

    out_onnx = Path(args.output_onnx) if args.output_onnx else (work_dir / "court_keypoints_v3.onnx")
    val_sample_in = torch.stack([val_ds[i]["input"] for i in range(min(2, len(val_ds)))], dim=0)
    onnx_info = export_and_verify_court_onnx(core_cpu, out_onnx, val_sample_in, cfg)
    print(
        f"[CourtKP] Exported & verified STRICT 2-output FP32 ONNX: {onnx_info['onnx_path']} "
        f"({onnx_info['size_mb']} MiB) | hm_diff={onnx_info['heatmaps_max_abs']:.6f} vis_diff={onnx_info['visibility_max_abs']:.6f}",
        flush=True,
    )

    metrics_path = work_dir / "court_kp_v3_metrics.json"
    payload = {
        "model_file": out_onnx.name,
        "backbone": ckpt["backbone"],
        "opset": 17,
        "strict_2_output_fp32": True,
        "teacher_distill": cfg["teacher_distill"],
        "train_arenas": sorted(tr_arenas),
        "val_arenas": sorted(va_arenas),
        "input_spec": {"name": "input", "shape": ["batch", 3, cfg["kp_h"], cfg["kp_w"]], "dtype": "float32"},
        "output_spec": [
            {"name": "heatmaps", "shape": ["batch", 33, cfg["hm_h"], cfg["hm_w"]], "dtype": "float32", "stride": 4},
            {"name": "visibility", "shape": ["batch", 33], "dtype": "float32", "semantics": "logits"},
        ],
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
            f"[CourtKP] Synced outputs -> {copy_out_dir}: "
            f"{out_onnx.name}, {best_ckpt_path.name}, {metrics_path.name}",
            flush=True,
        )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Court Keypoints v3 (Colab L4 22.5GB, T4 16GB & RTX 5060 8GB).")
    ap.add_argument("--data-dir", type=Path, default=PROJECT / "obj" / "colab_datasets" / "court_kp_ds")
    ap.add_argument("--dataset-zip", type=Path, default=None, help="Optional ZIP to auto-extract if --data-dir absent")
    ap.add_argument("--nba-json", type=Path, default=None, help="Path to nba.json court geometry (auto-resolved if omitted)")
    ap.add_argument("--work-dir", type=Path, default=PROJECT / "obj" / "local_train" / "court_kp_v3_work")
    ap.add_argument("--output-onnx", type=Path, default=None, help="Output ONNX path (e.g. bin/data/models/court_keypoints_v3.onnx)")
    ap.add_argument("--copy-outputs-to", type=Path, default=None, help="Optional Drive output dir to persist .onnx, .pt, and metrics.json")
    ap.add_argument("--round0-init", default="auto", help="'auto' (loads best_court_kp_v3/v2.pt if present), 'none', or path to .pt checkpoint")
    ap.add_argument("--backbone", default="hrnet_w18", choices=("hrnet_w18", "resnet34"))
    ap.add_argument("--fpn-dim", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup-epochs", type=int, default=2, help="Linear LR warmup epochs")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto (4 on <=9.5GB, 8 on 12-19GB T4, 12 on >=20GB L4/A100)")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto (2 on <=9.5GB, 1 on >=12GB)")
    ap.add_argument("--num-workers", type=int, default=-1, help="-1 = auto (0 on Windows; <=2 on Linux); explicit N respected on Linux")
    ap.add_argument("--resume", action="store_true", help="Allow reusing existing best_court_kp_v3.pt in a reused --work-dir")
    ap.add_argument("--prefetch-threads", type=int, default=0, help="Optional single-process prefetch threads when num-workers=0 (0 = disabled for lowest Windows commit RAM)")
    ap.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto", help="Mixed precision dtype (auto=bf16 on Ada L4/Ampere/Blackwell, fp16 on T4)")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--repaint-prob", type=float, default=0.60, help="Probability of NBA Cup geometric floor repainting")
    ap.add_argument("--line-recolor-prob", type=float, default=0.25, help="Probability of non-white/colored court-line tinting when repainting (GSW red/gold/blue/teal/charcoal)")
    ap.add_argument("--eval-nba-cup", action="store_true", help="Also run deterministic NBA Cup repainted validation every epoch & jointly select best checkpoint")
    ap.add_argument("--pip-neg-prob", type=float, default=0.06, help="Probability of synthetic PiP/interview hard negative")
    ap.add_argument("--arena-balance-alpha", type=float, default=0.85, help="Inverse arena frequency balancing exponent")
    ap.add_argument("--val-arenas", nargs="*", default=None, help="Optional explicit held-out arena IDs")
    ap.add_argument("--teacher-distill", choices=("off", "gated"), default="off", help="v1 teacher distillation (OFF by default!)")
    ap.add_argument("--teacher-onnx", type=Path, default=None, help="Path to teacher ONNX when --teacher-distill gated")
    ap.add_argument("--teacher-max-err-px", type=float, default=4.0, help="Max median teacher error (px) to allow gated distillation")
    ap.add_argument("--static-batch-1", action="store_true", help="Export static batch=1 ONNX instead of dynamic batch")
    ap.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP")
    ap.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet backbone download (useful for offline unit smoke tests)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="Optional step cap per epoch (for fast 1-batch smoke checks)")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_court_kp(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
