"""Legacy Pass C v3 PP-OCRv3 batch inference and team-centered DINOv2 Re-ID embeddings."""

from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import DINO_BAND_WEIGHTS, DINO_MEAN, DINO_STD


def run_ppocr_batch(
    ocr_onnx: Path,
    crops_by_track: dict[int, list[np.ndarray]],
    track_meta: dict[int, dict[str, Any]],
    top_views: dict[int, list[int]],
    dark_teams: set[int],
) -> dict[int, dict[str, list[float]]]:
    """Adaptive-polarity direct ONNX PP-OCRv3 on top legible crops per track (CUDA accelerated)."""
    import onnxruntime as ort

    if not ocr_onnx.is_file():
        print("[Pass C L1b] PP-OCRv3 ONNX not found; skipping OCR fusion.", flush=True)
        return {}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    sess = ort.InferenceSession(
        str(ocr_onnx),
        sess_options=opts,
        providers=[("CUDAExecutionProvider", {"gpu_mem_limit": int(1.5 * 1024**3)}), "CPUExecutionProvider"],
    )
    ocr_by_track: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    t0 = time.perf_counter()
    try:
        print(f"[Pass C L1b] PP-OCRv3 provider: {sess.get_providers()[0]}", flush=True)
        vocab = ["", *sess.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]
        inp_name = sess.get_inputs()[0].name
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

        tasks: list[tuple[int, int, np.ndarray]] = []
        for tid, idxs in top_views.items():
            clist = crops_by_track.get(tid, [])
            tm = track_meta[tid]["team"]
            for vi in idxs:
                if 0 <= vi < len(clist):
                    tasks.append((tid, tm, clist[vi]))

        print(f"[Pass C L1b] Running direct ONNX PP-OCRv3 on {len(tasks)} top legible crops...", flush=True)
        bands = ((12, 62), (22, 74), (16, 82))
        for mode in ("clahe", "rgb"):
            for y0, y1 in bands:
                for st in range(0, len(tasks), 48):
                    grp = tasks[st:st + 48]
                    sub_h, sub_w = y1 - y0, 76
                    width = round(48 * sub_w / sub_h)
                    tens = np.zeros((len(grp), 48, max(128, width), 3), dtype=np.float32)
                    for bi, (tid, tm, crop) in enumerate(grp):
                        patch = crop[y0:y1, 10:86]
                        if mode == "clahe":
                            g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                            if tm in dark_teams:
                                g = 255 - g
                            g = clahe.apply(g)
                            bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                        else:
                            bgr = patch[:, :, ::-1]
                        tens[bi, :, :width] = cv2.resize(bgr, (width, 48), interpolation=cv2.INTER_CUBIC).astype(np.float32) * (1.0 / 127.5) - 1.0
                    logits = sess.run(None, {inp_name: np.ascontiguousarray(tens.transpose(0, 3, 1, 2))})[0]
                    for bi, prob in enumerate(logits):
                        ids = prob.argmax(axis=-1)
                        sel = (ids != 0) & (ids != np.r_[0, ids[:-1]])
                        txt = "".join(vocab[c] for c in ids[sel]).strip()
                        if not re.fullmatch(r"00|[1-9][0-9]|[0-9]", txt):
                            continue
                        cf = float(prob.max(axis=-1)[sel].min())
                        if cf >= 0.62:
                            ocr_by_track[grp[bi][0]][txt].append(cf)
    finally:
        del sess
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[Pass C L1b] PP-OCRv3 done in {time.perf_counter() - t0:.1f}s ({len(ocr_by_track)} tracks with numeric reads)", flush=True)
    return {tid: dict(m) for tid, m in ocr_by_track.items()}


@torch.inference_mode()
def extract_dinov2_embeddings(
    bodies_by_track: dict[int, list[np.ndarray]],
    track_meta: dict[int, dict[str, Any]],
    device: torch.device,
) -> dict[int, np.ndarray]:
    """Extract team-centered 6-band DINOv2 ViT-B/14 embeddings from local torch.hub cache."""
    t0 = time.perf_counter()
    hub_local = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
    if hub_local.is_dir():
        dino = torch.hub.load(str(hub_local), "dinov2_vitb14", source="local", verbose=False).to(device).eval()
    elif os.environ.get("BASKETVISION_ALLOW_REMOTE_TORCH_HUB", "").strip() == "1":
        print("[Pass C L2] WARNING: Local DINOv2 cache missing; loading from torch.hub (BASKETVISION_ALLOW_REMOTE_TORCH_HUB=1).", flush=True)
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True, verbose=False).to(device).eval()
    else:
        raise RuntimeError(
            f"Local DINOv2 hub cache not found at {hub_local}. Unpinned remote torch.hub.load is disabled by default; "
            "populate the local cache or set BASKETVISION_ALLOW_REMOTE_TORCH_HUB=1 to allow remote download."
        )
    print(f"[Pass C L2] Loaded DINOv2 ViT-B/14 on {device}", flush=True)

    mean_t = torch.tensor(DINO_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(DINO_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    tids = [t for t, bl in bodies_by_track.items() if bl]
    flat_imgs: list[np.ndarray] = []
    slices: list[tuple[int, int, int]] = []
    cur = 0
    for t in tids:
        bl = bodies_by_track[t]
        flat_imgs.extend(bl)
        slices.append((t, cur, cur + len(bl)))
        cur += len(bl)

    all_feats = np.zeros((len(flat_imgs), 6, 768), dtype=np.float32)
    for st in range(0, len(flat_imgs), 48):
        ed = min(len(flat_imgs), st + 48)
        arr = np.stack([cv2.resize(im, (98, 196), interpolation=cv2.INTER_LINEAR) for im in flat_imgs[st:ed]], axis=0)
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
    for t, s0, s1 in slices:
        m = all_feats[s0:s1].mean(axis=0)
        n = np.linalg.norm(m, axis=-1, keepdims=True)
        raw_emb[t] = m / np.maximum(n, 1e-8)

    centered: dict[int, np.ndarray] = {}
    for tm in (1, 2):
        tm_tids = [t for t in raw_emb if track_meta[t]["team"] == tm]
        if not tm_tids:
            continue
        mu = np.mean(np.stack([raw_emb[t] for t in tm_tids], axis=0), axis=0)
        for t in tm_tids:
            v = raw_emb[t] - mu
            v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
            centered[t] = v

    del dino
    torch.cuda.empty_cache()
    print(f"[Pass C L2] Extracted team-centered DINOv2 embeddings for {len(centered)} tracks in {time.perf_counter() - t0:.1f}s", flush=True)
    return centered


def dino_sim(ea: np.ndarray, eb: np.ndarray) -> float:
    """Compute weighted 6-band cosine similarity between two DINOv2 player embeddings."""
    sims = np.sum(ea * eb, axis=-1)
    return float(np.sum(sims * DINO_BAND_WEIGHTS) / np.sum(DINO_BAND_WEIGHTS))
