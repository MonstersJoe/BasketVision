"""Inference-only ConvNeXt-Small NBA Jersey Reader v3 model and preprocessing.

Loads pretrained local checkpoints such as obj/minimap_vision/jersey_reader_v3_rtx5060.pth
without pulling in training-only dataset or font synthesis dependencies.
"""

import threading

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ConvNeXt_Small_Weights, convnext_small

LABELS = ["", "00", *map(str, range(100))]
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}
JERSEY_SIZE = 96

VALID_2D_PAIRS = []
for _i, _lbl in enumerate(LABELS):
    if len(_lbl) == 2:
        VALID_2D_PAIRS.append((int(_lbl[0]), int(_lbl[1]), _i))

_TLS = threading.local()


def _get_clahe():
    c = getattr(_TLS, "clahe", None)
    if c is None:
        c = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
        _TLS.clahe = c
    return c


def to_structural_v3(image: np.ndarray, size: int = JERSEY_SIZE, invert_luma: bool = False) -> np.ndarray:
    """Convert RGB or grayscale torso crop to 3 color-agnostic structural float32 channels in [-1, 1]."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:
        rgb = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        rgb = image[:, :, :3]
    if rgb.shape[0] != size or rgb.shape[1] != size:
        interp = cv2.INTER_AREA if (rgb.shape[0] >= size and rgb.shape[1] >= size) else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (size, size), interpolation=interp)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_u8 = lab[:, :, 0]
    if invert_luma:
        l_u8 = 255 - l_u8

    c0 = _get_clahe().apply(l_u8).astype(np.float32) * (1.0 / 127.5) - 1.0
    l_f = l_u8.astype(np.float32)
    l_blur = cv2.GaussianBlur(l_f, (11, 11), 0)
    c1 = np.clip((l_f - l_blur) * (1.0 / 48.0), -1.0, 1.0)

    a_f = lab[:, :, 1].astype(np.float32)
    b_f = lab[:, :, 2].astype(np.float32)
    a_diff = np.abs(a_f - cv2.GaussianBlur(a_f, (11, 11), 0))
    b_diff = np.abs(b_f - cv2.GaussianBlur(b_f, (11, 11), 0))
    chroma_mag = np.maximum(a_diff, b_diff)
    c2 = np.clip(chroma_mag * (1.0 / 24.0), 0.0, 1.0) * 2.0 - 1.0
    return np.stack((c0, c1, c2), axis=0).astype(np.float32)


class ConvNeXtJerseyReaderV3Local(nn.Module):
    """ConvNeXt-Small backbone with (2, 4) horizontal order pooling, legibility attention, and compositional heads."""

    def __init__(self, pretrained: bool = False, embed_dim: int = 512, dropout: float = 0.25):
        super().__init__()
        weights = ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        base = convnext_small(weights=weights)
        self.features = base.features
        feat_dim = 768
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(feat_dim * 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.head_len = nn.Linear(embed_dim, 3)
        self.head_d1 = nn.Linear(embed_dim, 10)
        self.head_d2 = nn.Linear(embed_dim, 10)
        self.head_whole = nn.Linear(embed_dim, len(LABELS))

    def forward(self, views: torch.Tensor, return_view_logits: bool = False) -> dict:
        b, k, c, h, w = views.shape
        feat = self.features(views.reshape(b * k, c, h, w))
        emb = self.proj(feat).view(b, k, -1)
        weights = self.attn(emb).softmax(dim=1)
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
    p_len = (out["len"].float() / temperature).softmax(dim=-1)
    p_d1 = (out["d1"].float() / temperature).softmax(dim=-1)
    p_d2 = (out["d2"].float() / temperature).softmax(dim=-1)
    p_whole = (out["whole"].float() / temperature).softmax(dim=-1)

    bsz = p_len.size(0)
    device = p_len.device
    p_comp = torch.zeros((bsz, len(LABELS)), dtype=torch.float32, device=device)
    p_comp[:, 0] = p_len[:, 0]
    for d in range(10):
        p_comp[:, LABEL_TO_IDX[str(d)]] = p_len[:, 1] * p_d1[:, d]
    joint = p_d1.unsqueeze(2) * p_d2.unsqueeze(1)
    raw_2d = torch.stack([joint[:, d1, d2] for d1, d2, _ in VALID_2D_PAIRS], dim=1)
    norm_2d = raw_2d / raw_2d.sum(dim=1, keepdim=True).clamp_min(1e-8)
    for col, (_, _, lbl_idx) in enumerate(VALID_2D_PAIRS):
        p_comp[:, lbl_idx] = p_len[:, 2] * norm_2d[:, col]

    probs = comp_weight * p_comp + (1.0 - comp_weight) * p_whole
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
