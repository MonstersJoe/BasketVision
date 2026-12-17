"""Train a luminance-invariant compositional multi-view NBA jersey reader on RTX 5060.

Stage A: Pre-train on procedurally synthesized NBA jersey torso tracklets across all 101
         valid numbers ("00", "0".."99") + unreadable negatives.
Stage B: Fine-tune on E-BARD pose-cropped NBA broadcast tracklets, strictly excluding
         game 0022400657 (wasdal_seg.mp4) to guarantee zero data leakage.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import time
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
import torch.nn.functional as F


PROJECT = Path(__file__).resolve().parents[1]
LABELS = ["", "00", *map(str, range(100))]
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}
SIZE = 64
EXCLUDED_GAME = "0022400657"

# Precompute mapping from 102 LABELS to (length_class, d1, d2)
LABEL_LEN = np.zeros(len(LABELS), dtype=np.int64)
LABEL_D1 = np.full(len(LABELS), -1, dtype=np.int64)
LABEL_D2 = np.full(len(LABELS), -1, dtype=np.int64)
VALID_2D_PAIRS = []  # (d1, d2, label_idx)
for _i, _lbl in enumerate(LABELS):
    if _lbl == "":
        LABEL_LEN[_i] = 0
    elif len(_lbl) == 1:
        LABEL_LEN[_i] = 1
        LABEL_D1[_i] = int(_lbl[0])
    else:
        LABEL_LEN[_i] = 2
        LABEL_D1[_i] = int(_lbl[0])
        LABEL_D2[_i] = int(_lbl[1])
        VALID_2D_PAIRS.append((int(_lbl[0]), int(_lbl[1]), _i))


_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))


def to_structural_3ch(image: np.ndarray, invert: bool = False) -> np.ndarray:
    """Convert an RGB or grayscale 64x64 crop into 3 luminance-structural float32 channels in [-1, 1].

    Ch 0: Normalized luminance.
    Ch 1: CLAHE local-contrast luminance.
    Ch 2: High-pass local stroke contrast (gray - blur(9x9)).
    """
    if image.ndim == 3:
        g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        g = image
    if g.shape != (SIZE, SIZE):
        g = cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    if invert:
        g = 255 - g
    c0 = g.astype(np.float32) * (1.0 / 127.5) - 1.0
    c1 = _CLAHE.apply(g).astype(np.float32) * (1.0 / 127.5) - 1.0
    blur = cv2.GaussianBlur(g, (9, 9), 0).astype(np.float32)
    c2 = np.clip((g.astype(np.float32) - blur) * (1.0 / 48.0), -1.0, 1.0)
    return np.stack((c0, c1, c2), axis=0)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResBasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


class CompositionalJerseyReader(nn.Module):
    """Small-image CoordConv SE-ResNet with multi-view legibility attention and compositional digit heads."""

    def __init__(self, embed_dim: int = 384, dropout: float = 0.20):
        super().__init__()
        # Register static 2D CoordConv grid (x, y in [-1, 1]) for left-vs-right digit order awareness.
        ys = torch.linspace(-1.0, 1.0, SIZE)
        xs = torch.linspace(-1.0, 1.0, SIZE)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack((xx, yy), dim=0).unsqueeze(0), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(5, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResBasicBlock(64, 64, 1), ResBasicBlock(64, 64, 1))
        self.stage2 = nn.Sequential(ResBasicBlock(64, 128, 2), ResBasicBlock(128, 128, 1))
        self.stage3 = nn.Sequential(ResBasicBlock(128, 256, 2), ResBasicBlock(256, 256, 1))
        self.stage4 = nn.Sequential(ResBasicBlock(256, 384, 2), ResBasicBlock(384, 384, 1))

        # Horizontal-order-preserving pooling (2 rows x 4 cols) retains left-to-right digit layout.
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(384 * 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )
        self.head_len = nn.Linear(embed_dim, 3)
        self.head_d1 = nn.Linear(embed_dim, 10)
        self.head_d2 = nn.Linear(embed_dim, 10)
        self.head_whole = nn.Linear(embed_dim, len(LABELS))

    def backbone_parameters(self):
        for mod in (self.stem, self.stage1, self.stage2, self.stage3, self.stage4):
            yield from mod.parameters()

    def head_parameters(self):
        for mod in (self.proj, self.attn, self.head_len, self.head_d1, self.head_d2, self.head_whole):
            yield from mod.parameters()

    def encode_views(self, flat: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(flat.size(0), -1, -1, -1)
        x = torch.cat((flat, coords), dim=1)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.proj(x)

    def forward(self, views: torch.Tensor, return_view_logits: bool = False):
        """views: (B, K, 3, 64, 64) float32 tensor."""
        b, k, c, h, w = views.shape
        emb = self.encode_views(views.reshape(b * k, c, h, w)).view(b, k, -1)
        attn_logits = self.attn(emb)
        weights = attn_logits.softmax(dim=1)
        pooled = (emb * weights).sum(dim=1)
        out = {
            "len": self.head_len(pooled),
            "d1": self.head_d1(pooled),
            "d2": self.head_d2(pooled),
            "whole": self.head_whole(pooled),
            "weights": weights.squeeze(-1),
        }
        if return_view_logits:
            out["v_len"] = self.head_len(emb)
            out["v_d1"] = self.head_d1(emb)
            out["v_d2"] = self.head_d2(emb)
        return out


def predict_probs(out: dict, comp_weight: float = 0.75, temperature: float = 1.0) -> torch.Tensor:
    """Combine compositional digit heads and whole-number head into a 102-class probability vector."""
    p_len = (out["len"].float() / temperature).softmax(dim=-1)      # (B, 3)
    p_d1 = (out["d1"].float() / temperature).softmax(dim=-1)        # (B, 10)
    p_d2 = (out["d2"].float() / temperature).softmax(dim=-1)        # (B, 10)
    p_whole = (out["whole"].float() / temperature).softmax(dim=-1)  # (B, 102)

    bsz = p_len.size(0)
    device = p_len.device
    p_comp = torch.zeros((bsz, len(LABELS)), dtype=torch.float32, device=device)
    # Unreadable
    p_comp[:, 0] = p_len[:, 0]
    # 1-digit "0".."9" -> indices 2..11 in LABELS
    for d in range(10):
        p_comp[:, LABEL_TO_IDX[str(d)]] = p_len[:, 1] * p_d1[:, d]
    # 2-digit valid NBA numbers ("00" and "10".."99"): renormalize joint over valid pairs
    joint = p_d1.unsqueeze(2) * p_d2.unsqueeze(1)  # (B, 10, 10)
    raw_2d = torch.stack([joint[:, d1, d2] for d1, d2, _ in VALID_2D_PAIRS], dim=1)
    norm_2d = raw_2d / raw_2d.sum(dim=1, keepdim=True).clamp_min(1e-8)
    for col, (_, _, lbl_idx) in enumerate(VALID_2D_PAIRS):
        p_comp[:, lbl_idx] = p_len[:, 2] * norm_2d[:, col]

    probs = comp_weight * p_comp + (1.0 - comp_weight) * p_whole
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def compute_loss(out: dict, y_whole: torch.Tensor, whole_weight: torch.Tensor = None, label_smoothing: float = 0.03):
    device = y_whole.device
    y_np = y_whole.detach().cpu().numpy()
    y_len = torch.from_numpy(LABEL_LEN[y_np]).to(device)
    y_d1 = torch.from_numpy(LABEL_D1[y_np]).to(device)
    y_d2 = torch.from_numpy(LABEL_D2[y_np]).to(device)

    loss_len = F.cross_entropy(out["len"], y_len, label_smoothing=label_smoothing)
    mask1 = y_d1 >= 0
    loss_d1 = F.cross_entropy(out["d1"][mask1], y_d1[mask1], label_smoothing=label_smoothing) if mask1.any() else 0.0
    mask2 = y_d2 >= 0
    loss_d2 = F.cross_entropy(out["d2"][mask2], y_d2[mask2], label_smoothing=label_smoothing) if mask2.any() else 0.0
    loss_whole = F.cross_entropy(out["whole"], y_whole, weight=whole_weight, label_smoothing=label_smoothing)

    loss = 0.8 * loss_len + 1.2 * loss_d1 + 1.2 * loss_d2 + 0.8 * loss_whole

    # Auxiliary per-view supervision (lighter weight so attention still learns to downweight blurry views)
    if "v_len" in out:
        k = out["v_len"].size(1)
        vl = out["v_len"].reshape(-1, 3)
        vd1 = out["v_d1"].reshape(-1, 10)
        vd2 = out["v_d2"].reshape(-1, 10)
        yl_rep = y_len.unsqueeze(1).expand(-1, k).reshape(-1)
        yd1_rep = y_d1.unsqueeze(1).expand(-1, k).reshape(-1)
        yd2_rep = y_d2.unsqueeze(1).expand(-1, k).reshape(-1)
        aux = 0.20 * F.cross_entropy(vl, yl_rep, label_smoothing=0.05)
        m1 = yd1_rep >= 0
        if m1.any():
            aux = aux + 0.25 * F.cross_entropy(vd1[m1], yd1_rep[m1], label_smoothing=0.05)
        m2 = yd2_rep >= 0
        if m2.any():
            aux = aux + 0.25 * F.cross_entropy(vd2[m2], yd2_rep[m2], label_smoothing=0.05)
        loss = loss + aux
    return loss


# ---------------------------------------------------------------------------
# Procedural synthetic NBA jersey generator (Stage A)
# ---------------------------------------------------------------------------
_SYNTH_WORDS = [
    "MAVS", "WIZARDS", "SPURS", "LAKERS", "CELTICS", "HEAT", "BULLS", "NETS",
    "SUNS", "BUCKS", "HAWKS", "KINGS", "JAZZ", "MAGIC", "PACERS", "CAVS",
    "COULIBALY", "KISPERT", "IRVING", "THOMPSON", "HOLMES", "DINWIDDIE",
    "WASHINGTON", "DALLAS", "POOLE", "SARR", "GRIMES", "PROSPER", "GAFFORD",
]


def discover_fonts() -> list:
    fdir = Path(r"C:\Windows\Fonts")
    preferred = [
        "impact.ttf", "arialbd.ttf", "bahnschrift.ttf", "segoeuib.ttf",
        "consolab.ttf", "calibrib.ttf", "verdanab.ttf", "tahomabd.ttf",
        "trebucbd.ttf", "ariblk.ttf",
    ]
    found = [str(fdir / f) for f in preferred if (fdir / f).is_file()]
    if not found:
        raise RuntimeError("No bold Windows TTF fonts found in C:\\Windows\\Fonts")
    return found


def render_synthetic_view(label: str, fonts: list, rng: random.Random) -> np.ndarray:
    """Render one realistic 64x64 grayscale NBA jersey torso crop."""
    dark_cloth = rng.random() < 0.5
    bg_val = rng.randint(15, 72) if dark_cloth else rng.randint(178, 240)
    fg_val = rng.randint(188, 248) if dark_cloth else rng.randint(18, 95)
    canvas = np.full((SIZE, SIZE), bg_val, dtype=np.float32)

    # Subtle vertical & horizontal jersey fold shading
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    gx = rng.uniform(-0.35, 0.35)
    gy = rng.uniform(-0.35, 0.35)
    canvas += gx * (xx - 32.0) + gy * (yy - 32.0)
    if rng.random() < 0.6:
        freq = rng.uniform(0.12, 0.30)
        phase = rng.uniform(0, 2 * math.pi)
        amp = rng.uniform(4.0, 14.0)
        canvas += amp * np.sin(freq * (xx * rng.uniform(0.6, 1.2) + yy * rng.uniform(-0.4, 0.4)) + phase)

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(img)

    if label != "":
        font_path = rng.choice(fonts)
        # Single digits can be slightly wider; 2-digit numbers slightly more compact.
        fsize = rng.randint(25, 36) if len(label) == 1 else rng.randint(22, 33)
        font = ImageFont.truetype(font_path, fsize)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx = 32 + rng.randint(-7, 7)
        cy = rng.randint(24, 38)
        x0 = cx - tw // 2 - bbox[0]
        y0 = cy - th // 2 - bbox[1]

        stroke_w = rng.choice([0, 0, 1, 2])
        outline_val = max(0, min(255, int(0.5 * bg_val + 0.5 * (255 - fg_val))))
        draw.text((x0, y0), label, fill=fg_val, font=font,
                  stroke_width=stroke_w, stroke_fill=outline_val if stroke_w else None)

        # Optional nameplate or team wordmark above the number (very common in NBA backs/fronts!)
        if rng.random() < 0.72:
            word = rng.choice(_SYNTH_WORDS)
            wfont = ImageFont.truetype(rng.choice(fonts), rng.randint(7, 11))
            wb = draw.textbbox((0, 0), word, font=wfont)
            ww, wh = wb[2] - wb[0], wb[3] - wb[1]
            wx = 32 - ww // 2 - wb[0] + rng.randint(-4, 4)
            wy = max(0, y0 - wh - rng.randint(2, 7))
            draw.text((wx, wy), word, fill=fg_val, font=wfont)

        # Optional side trim / armhole edge
        if rng.random() < 0.45:
            trim_val = rng.randint(20, 220)
            w_trim = rng.randint(2, 6)
            if rng.random() < 0.5:
                draw.rectangle([0, 0, w_trim, SIZE], fill=trim_val)
            else:
                draw.rectangle([SIZE - w_trim, 0, SIZE, SIZE], fill=trim_val)
    else:
        # Unreadable negative: blank torso, side profile, or heavy clutter/stripes
        if rng.random() < 0.5:
            for _ in range(rng.randint(1, 3)):
                x1, y1 = rng.randint(0, 40), rng.randint(0, 40)
                x2, y2 = x1 + rng.randint(10, 35), y1 + rng.randint(10, 35)
                draw.rectangle([x1, y1, x2, y2], fill=rng.randint(20, 220))

    arr = np.array(img, dtype=np.uint8)

    # Random perspective tilt / horizontal squeeze
    pts1 = np.float32([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]])
    jitter = rng.uniform(2.0, 8.0)
    pts2 = pts1 + np.float32([[rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)] for _ in range(4)])
    H = cv2.getPerspectiveTransform(pts1, pts2)
    arr = cv2.warpPerspective(arr, H, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)

    # Simulate 720p broadcast resolution drop + slight motion blur
    if rng.random() < 0.85:
        small_w = rng.randint(22, 46)
        small_h = rng.randint(24, 50)
        arr = cv2.resize(arr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        arr = cv2.resize(arr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.45:
        k = rng.choice([3, 5])
        arr = cv2.GaussianBlur(arr, (k, k), rng.uniform(0.4, 1.2))

    # Occasional partial arm/opponent occlusion
    if rng.random() < 0.22:
        ox = rng.randint(0, SIZE - 14)
        oy = rng.randint(0, SIZE - 14)
        ow = rng.randint(8, 22)
        oh = rng.randint(8, 24)
        arr[oy:oy + oh, ox:ox + ow] = rng.randint(30, 190)

    # Sensor noise
    noise = np.random.normal(0.0, rng.uniform(2.0, 9.0), arr.shape).astype(np.float32)
    arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return arr


def build_synthetic_dataset(n_tracklets: int, views_per_tracklet: int, fonts: list, seed: int):
    rng = random.Random(seed)
    examples = []
    valid_numbers = LABELS[1:]  # 101 numbers: "00", "0".."99"
    for i in range(n_tracklets):
        if i % 10 == 0:
            lbl = ""
        else:
            lbl = valid_numbers[i % len(valid_numbers)]
        views = np.stack([render_synthetic_view(lbl, fonts, rng) for _ in range(views_per_tracklet)], axis=0)
        examples.append((LABEL_TO_IDX[lbl], views))
    return examples


# ---------------------------------------------------------------------------
# E-BARD dataset loader (strictly excluding 0022400657)
# ---------------------------------------------------------------------------
@dataclass
class Tracklet:
    game: str
    label: int
    gray_frames: np.ndarray  # (N, 64, 64) uint8 grayscale


def load_ebard_archive(path: Path) -> list:
    examples = []
    skipped_target = 0
    with zipfile.ZipFile(path) as archive:
        members = set(archive.namelist())
        for part in ("train", "val", "test"):
            for row in json.loads(archive.read(f"{part}_cropped_frames_multi_image.json")):
                m = re.search(r"-(\d{10})_", row["image"][0])
                if m is None:
                    continue
                game = m[1]
                if game == EXCLUDED_GAME:
                    skipped_target += 1
                    continue
                lbl = row["conversations"][-1]["value"].strip().lower()
                if lbl == "nan":
                    lbl = ""
                if lbl not in LABEL_TO_IDX:
                    continue
                views = []
                for location in row["image"]:
                    name = "annotated_crop/" + location.split("annotated_crop/", 1)[-1]
                    if name not in members:
                        continue
                    encoded = np.frombuffer(archive.read(name), dtype=np.uint8)
                    im = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
                    if im is None:
                        continue
                    im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                    views.append(im)
                if len(views) >= 4:
                    examples.append(Tracklet(game, LABEL_TO_IDX[lbl], np.stack(views, axis=0)))
    assert all(e.game != EXCLUDED_GAME for e in examples), "Data leakage detected: target game present!"
    print(f"Loaded {len(examples)} E-BARD tracklets (strictly skipped {skipped_target} from {EXCLUDED_GAME})", flush=True)
    return examples


def make_batch_tensor(gray_views: np.ndarray, augment_polarity: bool, rng: random.Random) -> np.ndarray:
    """Convert (B, K, 64, 64) uint8 grayscale views into (B, K, 3, 64, 64) structural float32."""
    b, k = gray_views.shape[:2]
    out = np.empty((b, k, 3, SIZE, SIZE), dtype=np.float32)
    for bi in range(b):
        inv = augment_polarity and (rng.random() < 0.5)
        for ki in range(k):
            out[bi, ki] = to_structural_3ch(gray_views[bi, ki], invert=inv)
    return out


def gpu_augment(images: torch.Tensor) -> torch.Tensor:
    """Domain-bridging per-view GPU augmentations (geometry, aspect, blur/noise, cutout, contrast)."""
    b, k, c, h, w = images.shape
    device = images.device
    flat = images.reshape(b * k, c, h, w)
    n = b * k

    # Per-view affine with independent x/y scale (bridges E-BARD 33x52 aspect vs shirts.npz 64x64)
    sx = 1.0 + (torch.rand(n, device=device) * 2 - 1) * 0.18
    sy = 1.0 + (torch.rand(n, device=device) * 2 - 1) * 0.18
    angle = (torch.rand(n, device=device) * 2 - 1) * (13.0 * math.pi / 180.0)
    shear_x = (torch.rand(n, device=device) * 2 - 1) * 0.12
    tx = (torch.rand(n, device=device) * 2 - 1) * 0.15
    ty = (torch.rand(n, device=device) * 2 - 1) * 0.18

    ca, sa = torch.cos(angle), torch.sin(angle)
    mat = torch.zeros((n, 2, 3), device=device)
    mat[:, 0, 0] = sx * ca
    mat[:, 0, 1] = -sy * sa + shear_x
    mat[:, 1, 0] = sx * sa
    mat[:, 1, 1] = sy * ca
    mat[:, 0, 2] = tx
    mat[:, 1, 2] = ty

    grid = F.affine_grid(mat, flat.shape, align_corners=False)
    flat = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Contrast/brightness jitter
    gain = 0.85 + 0.30 * torch.rand((n, 1, 1, 1), device=device)
    bias = 0.16 * (torch.rand((n, 1, 1, 1), device=device) - 0.5)
    flat = (flat * gain + bias).clamp(-1.0, 1.0)

    # Occasional Gaussian noise
    if random.random() < 0.5:
        flat = (flat + torch.randn_like(flat) * 0.04).clamp(-1.0, 1.0)

    # Occasional small random cutout (arm/hand occlusion)
    cut_mask = torch.rand(n, device=device) < 0.25
    if cut_mask.any():
        idxs = torch.where(cut_mask)[0]
        for idx in idxs.tolist():
            ch = random.randint(6, 16)
            cw = random.randint(6, 16)
            cy = random.randint(0, h - ch)
            cx = random.randint(0, w - cw)
            flat[idx, :, cy:cy + ch, cx:cx + cw] = 0.0

    return flat.view(b, k, c, h, w)


@torch.inference_mode()
def evaluate_tracklets(model: nn.Module, examples: list, device: torch.device, views: int = 16, comp_weight: float = 0.75):
    model.eval()
    correct = total = accepted = accepted_correct = 0
    rng = random.Random(0)
    for off in range(0, len(examples), 32):
        grp = examples[off:off + 32]
        imgs = []
        for row in grp:
            n_f = len(row.gray_frames)
            steps = np.linspace(0, n_f - 1, views).round().astype(int)
            imgs.append(row.gray_frames[steps])
        arr = make_batch_tensor(np.stack(imgs, axis=0), augment_polarity=False, rng=rng)
        x = torch.from_numpy(arr).to(device)
        y = torch.tensor([row.label for row in grp], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x)
        probs = predict_probs(out, comp_weight=comp_weight)
        conf, pred = probs.max(dim=-1)
        trusted = (conf >= 0.70) & (pred != 0)
        correct += (pred == y).sum().item()
        total += len(y)
        accepted += trusted.sum().item()
        accepted_correct += ((pred == y) & trusted).sum().item()
    return correct, total, accepted_correct, accepted


@torch.inference_mode()
def benchmark_wasdal_reviewed(model: nn.Module, device: torch.device, comp_weight: float = 0.75):
    """Zero-leakage external evaluation on wasdal_jersey_review.json (game 0022400657)."""
    shirts_path = PROJECT / "obj/minimap_vision/shirts.npz"
    review_path = PROJECT / "data/eval/wasdal_jersey_review.json"
    if not shirts_path.is_file() or not review_path.is_file():
        return None
    s = np.load(shirts_path)
    crops, meta = s["crops"], s["meta"]
    rev = json.loads(review_path.read_text(encoding="utf-8"))["rows"]

    model.eval()
    tot = top1 = top2 = 0
    acc65 = acc65_hit = acc80 = acc80_hit = 0
    for tid, f0, f1, team, num, ev in rev:
        if not num or num not in LABEL_TO_IDX:
            continue
        idx = np.where((meta[:, 1] == tid) & (meta[:, 0] >= f0) & (meta[:, 0] <= f1))[0]
        if len(idx) < 4:
            continue
        # 3-crop vertical TTA
        probs_sum = None
        for y0, y1 in ((0, 64), (0, 56), (6, 64)):
            views = []
            for ci in idx:
                sub = crops[ci, y0:y1]
                views.append(to_structural_3ch(sub, invert=False))
            x = torch.from_numpy(np.stack(views, axis=0)[None]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x)
            p = predict_probs(out, comp_weight=comp_weight)[0]
            probs_sum = p if probs_sum is None else probs_sum + p
        p = probs_sum / 3.0
        vals, idxs = torch.topk(p, 2)
        p1, c1 = LABELS[idxs[0].item()], vals[0].item()
        p2 = LABELS[idxs[1].item()]
        tot += 1
        if p1 == num:
            top1 += 1
        if num in (p1, p2):
            top2 += 1
        if c1 >= 0.65 and p1 != "":
            acc65 += 1
            acc65_hit += int(p1 == num)
        if c1 >= 0.80 and p1 != "":
            acc80 += 1
            acc80_hit += int(p1 == num)

    print(
        f"[Zero-Leakage WASDAL Reviewed >=4 crops] top1={top1}/{tot} ({100*top1/max(1,tot):.1f}%), "
        f"top2={top2}/{tot} ({100*top2/max(1,tot):.1f}%), "
        f"conf>=0.65: {acc65_hit}/{acc65} ({100*acc65_hit/max(1,acc65):.1f}%), "
        f"conf>=0.80: {acc80_hit}/{acc80} ({100*acc80_hit/max(1,acc80):.1f}%)",
        flush=True,
    )
    # Also print S10/S11/S12 key tracks
    key_tids = [515, 520, 524, 526, 552, 554, 564, 567, 570, 579, 580, 586, 609, 610, 611]
    print("--- New CNN v2 on S10/S11/S12 key tracks ---", flush=True)
    for tid in key_tids:
        idx = np.where((meta[:, 1] == tid) & (meta[:, 0] >= 2700))[0]
        if len(idx) == 0:
            continue
        probs_sum = None
        for y0, y1 in ((0, 64), (0, 56), (6, 64)):
            views = [to_structural_3ch(crops[ci, y0:y1], invert=False) for ci in idx]
            x = torch.from_numpy(np.stack(views, axis=0)[None]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x)
            p = predict_probs(out, comp_weight=comp_weight)[0]
            probs_sum = p if probs_sum is None else probs_sum + p
        p = probs_sum / 3.0
        vals, idxs = torch.topk(p, 2)
        print(
            f"  T{tid:3d} (n={len(idx):2d}): {LABELS[idxs[0].item()]:>2s}({vals[0].item():.2f})  "
            f"{LABELS[idxs[1].item()]:>2s}({vals[1].item():.2f})",
            flush=True,
        )
    return {"top1": top1, "tot": tot, "acc65_hit": acc65_hit, "acc65": acc65, "acc80_hit": acc80_hit, "acc80": acc80}


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)

    t0 = time.perf_counter()
    model = CompositionalJerseyReader(embed_dim=384, dropout=0.20).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: CompositionalJerseyReader ({n_params:.2f}M params)", flush=True)

    # ---- Stage A: Synthetic NBA Jersey Pretraining ----
    if args.pretrain_epochs > 0:
        fonts = discover_fonts()
        print(f"Generating {args.synth_tracklets} synthetic 8-view tracklets using {len(fonts)} fonts...", flush=True)
        synth_data = build_synthetic_dataset(args.synth_tracklets, 8, fonts, seed=args.seed)
        print(f"Synthetic dataset ready in {time.perf_counter() - t0:.1f}s", flush=True)

        opt_pre = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
        sched_pre = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pre, args.pretrain_epochs, eta_min=1e-4)
        rng = random.Random(args.seed + 1)
        for ep in range(args.pretrain_epochs):
            model.train()
            rng.shuffle(synth_data)
            ep_loss = 0.0
            steps = 0
            for off in range(0, len(synth_data), args.batch):
                grp = synth_data[off:off + args.batch]
                imgs = np.stack([g[1] for g in grp], axis=0)
                arr = make_batch_tensor(imgs, augment_polarity=True, rng=rng)
                x = gpu_augment(torch.from_numpy(arr).to(device))
                y = torch.tensor([g[0] for g in grp], device=device)
                opt_pre.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(x, return_view_logits=True)
                    loss = compute_loss(out, y, label_smoothing=0.03)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_pre.step()
                ep_loss += loss.item()
                steps += 1
            sched_pre.step()
            if (ep + 1) in (1, 4, 8, args.pretrain_epochs):
                print(
                    f"[Pretrain {ep + 1:2d}/{args.pretrain_epochs}] loss={ep_loss/max(1,steps):.3f} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    # ---- Stage B: E-BARD Real Multi-View Fine-Tuning ----
    examples = load_ebard_archive(args.archive)
    games = sorted({e.game for e in examples})
    rng = random.Random(args.seed)
    rng.shuffle(games)
    cut = max(1, len(games) // 7)
    val_games = set(games[:cut])
    test_games = set(games[cut:2 * cut])
    val_rows = [e for e in examples if e.game in val_games]
    test_rows = [e for e in examples if e.game in test_games]
    train_rows = [e for e in examples if e.game not in val_games and e.game not in test_games]
    print(
        f"E-BARD split: {len(games)} games -> {len(train_rows)} train / {len(val_rows)} val / {len(test_rows)} test tracklets",
        flush=True,
    )

    counts = Counter(e.label for e in train_rows)
    whole_weight = torch.tensor(
        [1.0 / max(1, counts[i]) ** 0.25 if counts[i] > 0 else 1.0 for i in range(len(LABELS))],
        dtype=torch.float32,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.backbone_parameters()), "lr": 3e-4},
            {"params": list(model.head_parameters()), "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=2e-5)

    best_score = (-1.0, -1)
    best_state = None
    for ep in range(args.epochs):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        for off in range(0, len(order), args.batch):
            grp = [train_rows[i] for i in order[off:off + args.batch]]
            imgs = []
            for row in grp:
                n_f = len(row.gray_frames)
                idx = np.sort(np.random.choice(n_f, 8, replace=n_f < 8))
                imgs.append(row.gray_frames[idx])
            arr = make_batch_tensor(np.stack(imgs, axis=0), augment_polarity=True, rng=rng)
            x = gpu_augment(torch.from_numpy(arr).to(device))
            y = torch.tensor([row.label for row in grp], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(x, return_view_logits=True)
                loss = compute_loss(out, y, whole_weight=whole_weight, label_smoothing=0.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        vc, vt, vgc, vga = evaluate_tracklets(model, val_rows, device, views=16)
        v_prec = vgc / max(1, vga)
        v_acc = vc / max(1, vt)
        if (ep + 1) in (1, 5, 10, 15, 20, 25, 30, args.epochs) or (v_acc, vgc) > best_score:
            print(
                f"[Finetune {ep + 1:2d}/{args.epochs}] val={vc}/{vt} ({100*v_acc:.1f}%), "
                f"conf>=0.70={vgc}/{vga} ({100*v_prec:.1f}%), {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        if (v_acc, vgc) > best_score:
            best_score = (v_acc, vgc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    tc, tt, tgc, tga = evaluate_tracklets(model, test_rows, device, views=16)
    print(
        f"[Held-out E-BARD Test Games] top1={tc}/{tt} ({100*tc/max(1,tt):.1f}%), "
        f"conf>=0.70={tgc}/{tga} ({100*tgc/max(1,tga):.1f}%)",
        flush=True,
    )

    wasdal_stats = benchmark_wasdal_reviewed(model, device)

    payload = {
        "version": 2,
        "arch": "CompositionalJerseyReader",
        "size": SIZE,
        "labels": LABELS,
        "comp_weight": 0.75,
        "excluded_game": EXCLUDED_GAME,
        "ebard_val": {"correct": int(round(best_score[0] * len(val_rows))), "total": len(val_rows)},
        "ebard_test": {"correct": tc, "total": tt, "hc_correct": tgc, "hc_total": tga},
        "wasdal_reviewed": wasdal_stats,
        "state_dict": best_state,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_name(args.out.name + ".tmp")
    try:
        torch.save(payload, tmp_out)
        os.replace(tmp_out, args.out)
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink()
        raise
    print(f"Saved checkpoint -> {args.out} ({time.perf_counter() - t0:.1f}s total)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "obj/minimap_vision/ebard_pose_partial.zip")
    parser.add_argument("--out", type=Path, default=PROJECT / "obj/minimap_vision/jersey_reader_v2.pth")
    parser.add_argument("--pretrain-epochs", type=int, default=12)
    parser.add_argument("--synth-tracklets", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4187)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
