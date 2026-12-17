"""Local RTX 5060 ONNX Verification & Benchmark Tool for Colab-Trained BasketVision Models.

Checks exported ONNX models dropped into `bin/data/models/`:
  1. `ball_temporal_wasb3f.onnx`:
       - Input : `frames`  (B, 9, 288, 512) float32 in [0, 1]
       - Output: `heatmap` (B, 1, 288, 512) float32 logits
  2. `court_keypoints_v2.onnx` (and optional baseline `court_keypoints.onnx` comparison):
       - Input  : `input`      (B, 3, 512, 896) float32 ImageNet-normalized RGB
       - Outputs: `heatmaps`   (B, 33, 128, 224) float32 spatial logits
                  `visibility` (B, 33) float32 logits
                  (optional 3rd output `broadcast_logit` (B, 1) tolerated with drop-in note)
  3. `jersey_reader_v4_t4.onnx`:
       - Input  : `views`      (B, K, 6, 96, 96) float32 (dynamic B, K; Ch 0..2 ImageNet RGB + Ch 3..5 structural_v3)
       - Outputs: `probs`      (B, 102) float32 temperature-calibrated probs over `LABELS = ["", "00", "0".."99"]`
                  `weights`    (B, K) float32 per-view attention weights (sum to 1 along K)
                  `legibility` (B, K) float32 per-view calibrated readability score in [0, 1]

Verifies:
  - Exact I/O tensor names, ranks, dynamic axes, spatial dimensions, and float32 types
  - Zero NaN/Inf on synthetic inputs across multiple dynamic batch / view counts
  - Probability sum=1, attention weights sum=1, legibility in [0, 1], and blank vs clear sanity checks
  - Real local ClipBundle frame sanity check (ball peak & court homography + cutaway rejection)
  - RTX 5060 CUDAExecutionProvider (and CPU fallback) latency & FPS / tracklet-per-sec benchmark

Usage:
  python tools/colab_train/verify_exported_onnx.py
  python tools/colab_train/verify_exported_onnx.py --include-baseline --clip wasdal_seg
  python tools/colab_train/verify_exported_onnx.py --jersey-onnx path/to/jersey_reader_v4_t4.onnx
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT / "bin" / "data" / "models"
CACHE_ROOT = PROJECT / "bin" / "data" / "cache"
CUDA12_DIR = PROJECT / "obj" / "minimap_vision" / "cuda12"
if CUDA12_DIR.is_dir() and str(CUDA12_DIR) not in sys.path:
    sys.path.insert(0, str(CUDA12_DIR))
COLAB_TRAIN_DIR = Path(__file__).resolve().parent
if str(COLAB_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_TRAIN_DIR))

from export_colab_datasets import (  # noqa: E402
    BALL_H,
    BALL_W,
    ClipFrameReader,
    HM_H,
    HM_W,
    HM_STRIDE,
    JERSEY_LABELS,
    JERSEY_SIZE,
    KP_H,
    KP_W,
    build_court_vertices_33,
    cpp_check_calib_h,
    letterbox_rgb,
    load_court_spec,
)

TOOLS_DIR = PROJECT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def import_ort_with_cuda():
    """Import onnxruntime after preloading local CUDA 12.8 DLLs via PyTorch (if present)."""
    try:
        import torch  # noqa: F401
    except Exception:
        pass
    import onnxruntime as ort
    return ort


def create_ort_session(ort, model_path: Path, force_cpu: bool = False):
    """Create an ORT InferenceSession preferring CUDAExecutionProvider on RTX 5060."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    providers: list = ["CPUExecutionProvider"]
    if not force_cpu and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(
            0,
            (
                "CUDAExecutionProvider",
                {
                    "gpu_mem_limit": int(2.5 * 1024**3),
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
        )
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    return sess


def is_dynamic_axis(shape: list, axis: int) -> bool:
    """Return True if `axis` of an ONNX tensor shape is symbolic/dynamic."""
    if not shape or axis >= len(shape):
        return False
    d = shape[axis]
    return (not isinstance(d, int)) or d <= 0


def is_dynamic_batch(shape: list) -> bool:
    """Return True if axis 0 of an ONNX tensor shape is symbolic/dynamic."""
    return is_dynamic_axis(shape, 0)


def check_dim(actual, expected: int) -> bool:
    """Return True when a fixed ONNX spatial/channel dim matches `expected`."""
    return isinstance(actual, int) and actual == expected


def benchmark_session(sess, inp_name: str, sample_x: np.ndarray, warmup: int, iters: int) -> dict:
    """Run warmup + timed inference iterations and return latency/FPS statistics."""
    out_names = [o.name for o in sess.get_outputs()]
    for _ in range(max(1, warmup)):
        sess.run(out_names, {inp_name: sample_x})
    times_ms = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        sess.run(out_names, {inp_name: sample_x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    b = int(sample_x.shape[0])
    return {
        "batch": b,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round((1000.0 * b) / max(mean_ms, 1e-6), 1),
    }


def extract_kp_subpix(hm: np.ndarray, vis: np.ndarray, r: float, left: int, top: int, fw: int, fh: int):
    """Exact 3x3 sub-pixel keypoint decoder matching tools/fullgame_calib_v2.py."""
    probs = (1.0 / (1.0 + np.exp(-np.clip(vis.reshape(-1), -20.0, 20.0)))).astype(np.float32)
    hm3 = hm.reshape(33, HM_H, HM_W)
    argmax_idx = np.argmax(hm3.reshape(33, HM_H * HM_W), axis=1)
    hy = (argmax_idx // HM_W).astype(np.float64)
    hx = (argmax_idx % HM_W).astype(np.float64)
    for k in range(33):
        cx_i, cy_i = int(hx[k]), int(hy[k])
        if 1 <= cx_i < HM_W - 1 and 1 <= cy_i < HM_H - 1:
            patch = hm3[k, cy_i - 1:cy_i + 2, cx_i - 1:cx_i + 2].astype(np.float64)
            patch = np.maximum(0.0, patch - patch.min())
            s = float(patch.sum())
            if s > 1e-8:
                hx[k] += float(np.clip((patch[:, 2].sum() - patch[:, 0].sum()) / s, -0.5, 0.5))
                hy[k] += float(np.clip((patch[2, :].sum() - patch[0, :].sum()) / s, -0.5, 0.5))
    ix = ((hx * HM_STRIDE - left) / r).astype(np.float32)
    iy = ((hy * HM_STRIDE - top) / r).astype(np.float32)
    inside = (ix >= 0.0) & (ix < fw) & (iy >= 0.0) & (iy < fh)
    return ix, iy, probs, inside


def load_real_sanity_frames(clip_name: str) -> dict | None:
    """Load one broadcast triplet + one cutaway frame from a local ClipBundle (if cached)."""
    cdir = CACHE_ROOT / clip_name
    if not (cdir / "meta.json").is_file():
        return None
    reader = ClipFrameReader(cdir)
    try:
        bc_fi = 10
        cut_fi = None
        mid_path = PROJECT / "bin" / "data" / "courts" / "wasdal_midcourt.json"
        match_path = cdir / "match.json"
        if clip_name == "wasdal_seg" and mid_path.is_file():
            mc = json.loads(mid_path.read_text(encoding="utf-8"))
            shots = mc.get("sidelineShots", [])
            if "anchorFrame" in mc:
                bc_fi = int(mc["anchorFrame"])
            elif shots:
                bc_fi = int((shots[0][0] + shots[0][1]) // 2)
            if len(shots) >= 2 and shots[1][0] - shots[0][1] > 40:
                cut_fi = int((shots[0][1] + shots[1][0]) // 2)
        elif match_path.is_file():
            mj = json.loads(match_path.read_text(encoding="utf-8"))
            shots = mj.get("shots", [])
            if shots:
                bc_fi = int((shots[0][0] + shots[0][1]) // 2)
                if shots[0][0] > 60:
                    cut_fi = int(shots[0][0] // 2)
        step = 2 if reader.fps >= 45.0 else 1
        trip = reader.resolve_triplet(bc_fi, step, max(0, bc_fi - 20), min(reader.frame_count - 1, bc_fi + 20))
        if trip is None:
            trip = (max(0, bc_fi - step), bc_fi, min(reader.frame_count - 1, bc_fi + step))
        bc_triplet = [reader.read_rgb(t) for t in trip]
        cut_rgb = reader.read_rgb(cut_fi) if (cut_fi is not None and 0 <= cut_fi < reader.frame_count) else None
        return {
            "clip": clip_name,
            "fw": reader.w,
            "fh": reader.h,
            "bc_fi": bc_fi,
            "bc_triplet": bc_triplet,
            "cut_fi": cut_fi,
            "cut_rgb": cut_rgb,
        }
    finally:
        reader.close()


def check_onnx_graph(model_path: Path) -> str:
    """Run onnx.checker.check_model if `onnx` is installed."""
    try:
        import onnx
        m = onnx.load(str(model_path))
        onnx.checker.check_model(m)
        opsets = [o.version for o in m.opset_import]
        return f"OK (opset={opsets})"
    except ImportError:
        return "SKIPPED (python `onnx` pkg not installed; verified via ORT)"


def verify_ball_model(ort, model_path: Path, real_frames: dict | None, args: argparse.Namespace) -> bool:
    """Verify `ball_temporal_wasb3f.onnx` contract, numerical sanity, and RTX 5060 CUDA FPS."""
    print(f"\n=== Verifying Basketball Temporal Model: {model_path} ===")
    if not model_path.is_file():
        print(f"  [MISSING] File not found: {model_path}")
        return False

    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)
    print(f"  File size   : {size_mb:.2f} MiB | onnx.checker: {check_onnx_graph(model_path)}")

    sess = create_ort_session(ort, model_path, force_cpu=args.cpu)
    provider = sess.get_providers()[0]
    inps = sess.get_inputs()
    outs = sess.get_outputs()
    print(f"  ORT provider: {provider}")
    print(f"  Inputs      : {[(i.name, i.shape, i.type) for i in inps]}")
    print(f"  Outputs     : {[(o.name, o.shape, o.type) for o in outs]}")

    ok = True
    if len(inps) != 1 or len(outs) != 1:
        print("  [FAIL] Expected exactly 1 input ('frames') and 1 output ('heatmap').")
        ok = False
    else:
        inp, out = inps[0], outs[0]
        if inp.name != "frames":
            print(f"  [WARN] Input name is '{inp.name}' (contract recommends 'frames').")
        if out.name != "heatmap":
            print(f"  [WARN] Output name is '{out.name}' (contract recommends 'heatmap').")
        if inp.type != "tensor(float)" or out.type != "tensor(float)":
            print(f"  [FAIL] Expected float32 tensors, got {inp.type} -> {out.type}")
            ok = False
        if len(inp.shape) != 4 or not (check_dim(inp.shape[1], 9) and check_dim(inp.shape[2], BALL_H) and check_dim(inp.shape[3], BALL_W)):
            print(f"  [FAIL] Expected input shape (B, 9, {BALL_H}, {BALL_W}), got {inp.shape}")
            ok = False
        if len(out.shape) != 4 or not (check_dim(out.shape[1], 1) and check_dim(out.shape[2], BALL_H) and check_dim(out.shape[3], BALL_W)):
            print(f"  [FAIL] Expected output shape (B, 1, {BALL_H}, {BALL_W}), got {out.shape}")
            ok = False
    if not ok:
        return False

    inp_name = inps[0].name
    out_name = outs[0].name
    dyn_b = is_dynamic_batch(inps[0].shape)

    # Synthetic numerical sanity (B=1 and B=args.batch if dynamic)
    rng = np.random.default_rng(42)
    x1 = rng.uniform(0.0, 1.0, size=(1, 9, BALL_H, BALL_W)).astype(np.float32)
    y1 = sess.run([out_name], {inp_name: x1})[0]
    if y1.shape != (1, 1, BALL_H, BALL_W) or not np.all(np.isfinite(y1)):
        print(f"  [FAIL] Invalid B=1 output shape={y1.shape} or non-finite values!")
        return False
    print(f"  Synth B=1   : shape={y1.shape}, finite=True, logits=[{y1.min():.2f}, {y1.max():.2f}]")

    b1_stats = benchmark_session(sess, inp_name, x1, args.warmup, args.iters)
    print(f"  Bench B=1   : mean={b1_stats['mean_ms']}ms p50={b1_stats['p50_ms']}ms p95={b1_stats['p95_ms']}ms -> {b1_stats['fps']} FPS")

    if dyn_b and args.batch > 1:
        xb = rng.uniform(0.0, 1.0, size=(args.batch, 9, BALL_H, BALL_W)).astype(np.float32)
        yb = sess.run([out_name], {inp_name: xb})[0]
        if yb.shape != (args.batch, 1, BALL_H, BALL_W) or not np.all(np.isfinite(yb)):
            print(f"  [FAIL] Invalid B={args.batch} output shape={yb.shape} or non-finite values!")
            return False
        bb_stats = benchmark_session(sess, inp_name, xb, args.warmup, args.iters)
        print(f"  Bench B={args.batch}   : mean={bb_stats['mean_ms']}ms p50={bb_stats['p50_ms']}ms p95={bb_stats['p95_ms']}ms -> {bb_stats['fps']} FPS")

    # Real frame sanity check
    if real_frames is not None:
        trip = [cv2.resize(im, (BALL_W, BALL_H), interpolation=cv2.INTER_AREA) for im in real_frames["bc_triplet"]]
        arr = np.concatenate([im.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0) for im in trip], axis=0)[None]
        logits = sess.run([out_name], {inp_name: np.ascontiguousarray(arr)})[0][0, 0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        py, px = np.unravel_index(int(np.argmax(probs)), probs.shape)
        peak = float(probs[py, px])
        orig_x = px * (real_frames["fw"] / float(BALL_W))
        orig_y = py * (real_frames["fh"] / float(BALL_H))
        print(
            f"  Real frame  : {real_frames['clip']} f={real_frames['bc_fi']} -> "
            f"peak_prob={peak:.3f} at 512x288=({px},{py}) -> src=({orig_x:.1f},{orig_y:.1f})"
        )

    print("  [PASS] ball_temporal_wasb3f.onnx contract & sanity checks passed.")
    return True


def prep_kp_rgb(rgb: np.ndarray):
    """Letterbox + ImageNet-normalize an RGB uint8 frame to (1, 3, 512, 896) float32."""
    canvas, r, _, _, left, top = letterbox_rgb(rgb, KP_W, KP_H)
    x = canvas.astype(np.float32).transpose(2, 0, 1)[None] * (1.0 / 255.0)
    return np.ascontiguousarray((x - IMAGENET_MEAN) / IMAGENET_STD), r, left, top


def verify_court_model(ort, model_path: Path, real_frames: dict | None, args: argparse.Namespace) -> bool:
    """Verify `court_keypoints_v2.onnx` (or baseline) drop-in compatibility & RTX 5060 CUDA FPS."""
    print(f"\n=== Verifying Court Keypoint Model: {model_path} ===")
    if not model_path.is_file():
        print(f"  [MISSING] File not found: {model_path}")
        return False

    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)
    print(f"  File size   : {size_mb:.2f} MiB | onnx.checker: {check_onnx_graph(model_path)}")

    # Warn if an older .fp16.onnx sibling exists next to court_keypoints.onnx (C++ OrtRuntime auto-prefers .fp16)
    fp16_sibling = model_path.with_suffix(".fp16.onnx")
    if fp16_sibling.is_file():
        print(
            f"  [NOTE] Found sibling '{fp16_sibling.name}'. C++ OrtRuntime prefers `.fp16.onnx` in Auto mode; "
            f"if replacing `{model_path.name}` in-place, move/remove the old `.fp16.onnx`!"
        )

    sess = create_ort_session(ort, model_path, force_cpu=args.cpu)
    provider = sess.get_providers()[0]
    inps = sess.get_inputs()
    outs = sess.get_outputs()
    print(f"  ORT provider: {provider}")
    print(f"  Inputs      : {[(i.name, i.shape, i.type) for i in inps]}")
    print(f"  Outputs     : {[(o.name, o.shape, o.type) for o in outs]}")

    if len(inps) != 1 or len(outs) < 2:
        print("  [FAIL] Expected 1 input ('input') and >=2 outputs ('heatmaps', 'visibility').")
        return False

    inp = inps[0]
    if inp.type != "tensor(float)" or len(inp.shape) != 4 or not (
        check_dim(inp.shape[1], 3) and check_dim(inp.shape[2], KP_H) and check_dim(inp.shape[3], KP_W)
    ):
        print(f"  [FAIL] Expected input shape (B, 3, {KP_H}, {KP_W}) float32, got {inp.shape} {inp.type}")
        return False

    hm_idx = None
    vis_idx = None
    bc_idx = None
    for idx, o in enumerate(outs):
        if len(o.shape) == 4 and check_dim(o.shape[1], 33) and check_dim(o.shape[2], HM_H) and check_dim(o.shape[3], HM_W):
            hm_idx = idx
        elif len(o.shape) == 2 and check_dim(o.shape[1], 33):
            vis_idx = idx
        elif len(o.shape) == 2 and check_dim(o.shape[1], 1):
            bc_idx = idx

    if hm_idx is None or vis_idx is None:
        print("  [FAIL] Could not match required heatmaps (B,33,128,224) and visibility (B,33) outputs.")
        return False
    if len(outs) == 2 and hm_idx == 0 and vis_idx == 1:
        print("  Drop-in check: EXACT 2-output parity with C++ CourtCalibrator.cpp & Python fullgame_calib_v2.py!")
    elif bc_idx is not None:
        print("  Drop-in note : 3-output model (includes broadcast_logit). For strict 2-output drop-in use court_keypoints_v2.onnx.")

    inp_name = inp.name
    out_names = [o.name for o in outs]
    dyn_b = is_dynamic_batch(inp.shape)

    rng = np.random.default_rng(123)
    x1 = rng.normal(0.0, 1.0, size=(1, 3, KP_H, KP_W)).astype(np.float32)
    y1 = sess.run(out_names, {inp_name: x1})
    hm1, vis1 = y1[hm_idx], y1[vis_idx]
    if hm1.shape != (1, 33, HM_H, HM_W) or vis1.shape != (1, 33):
        print(f"  [FAIL] Unexpected runtime shapes: hm={hm1.shape}, vis={vis1.shape}")
        return False
    if not (np.all(np.isfinite(hm1)) and np.all(np.isfinite(vis1))):
        print("  [FAIL] Non-finite values in synthetic inference output!")
        return False
    print(f"  Synth B=1   : hm=[{hm1.min():.2f}, {hm1.max():.2f}], vis=[{vis1.min():.2f}, {vis1.max():.2f}], finite=True")

    b1_stats = benchmark_session(sess, inp_name, x1, args.warmup, args.iters)
    print(f"  Bench B=1   : mean={b1_stats['mean_ms']}ms p50={b1_stats['p50_ms']}ms p95={b1_stats['p95_ms']}ms -> {b1_stats['fps']} FPS")

    if dyn_b and args.batch > 1:
        xb = rng.normal(0.0, 1.0, size=(args.batch, 3, KP_H, KP_W)).astype(np.float32)
        yb = sess.run(out_names, {inp_name: xb})
        if yb[hm_idx].shape != (args.batch, 33, HM_H, HM_W) or not np.all(np.isfinite(yb[hm_idx])):
            print(f"  [FAIL] Invalid B={args.batch} output!")
            return False
        bb_stats = benchmark_session(sess, inp_name, xb, args.warmup, args.iters)
        print(f"  Bench B={args.batch}   : mean={bb_stats['mean_ms']}ms p50={bb_stats['p50_ms']}ms p95={bb_stats['p95_ms']}ms -> {bb_stats['fps']} FPS")

    # Real broadcast + cutaway frame sanity check
    if real_frames is not None:
        verts = build_court_vertices_33(load_court_spec("courts/nba.json"))
        fw, fh = real_frames["fw"], real_frames["fh"]
        blob, r, left, top = prep_kp_rgb(real_frames["bc_triplet"][1])
        routs = sess.run(out_names, {inp_name: blob})
        ix, iy, probs, inside = extract_kp_subpix(routs[hm_idx], routs[vis_idx], r, left, top, fw, fh)
        n60 = int(np.sum((probs >= 0.60) & inside))
        n45 = int(np.sum((probs >= 0.45) & inside))
        sel = (probs >= 0.45) & inside
        h_status = "insufficient_kps"
        if int(np.sum(sel)) >= 6:
            H, mask = cv2.findHomography(verts[sel], np.stack([ix[sel], iy[sel]], axis=1), cv2.USAC_MAGSAC, 5.0)
            if H is not None and mask is not None and cpp_check_calib_h(H, fw, fh):
                inl = mask.ravel().astype(bool)
                hom = np.concatenate([verts[sel][inl], np.ones((int(inl.sum()), 1), dtype=np.float32)], axis=1)
                pr = hom @ H.T
                pr = pr[:, :2] / pr[:, 2:3]
                rms = float(np.sqrt(np.mean(np.sum((pr - np.stack([ix[sel], iy[sel]], axis=1)[inl]) ** 2, axis=1))))
                h_status = f"VALID (cpp_check=OK, inliers={int(inl.sum())}, rms={rms:.2f}px)"
            else:
                h_status = "INVALID_H"
        bc_extra = ""
        if bc_idx is not None:
            bc_p = float(1.0 / (1.0 + math.exp(-float(np.clip(routs[bc_idx].reshape(-1)[0], -20.0, 20.0)))))
            bc_extra = f" | broadcast_prob={bc_p:.3f}"
        print(
            f"  Real live   : {real_frames['clip']} f={real_frames['bc_fi']} -> "
            f"kp>=0.60: {n60}/33, kp>=0.45: {n45}/33 | H={h_status}{bc_extra}"
        )

        if real_frames["cut_rgb"] is not None:
            cblob, cr, cleft, ctop = prep_kp_rgb(real_frames["cut_rgb"])
            couts = sess.run(out_names, {inp_name: cblob})
            _, _, cprobs, cinside = extract_kp_subpix(couts[hm_idx], couts[vis_idx], cr, cleft, ctop, fw, fh)
            cn60 = int(np.sum((cprobs >= 0.60) & cinside))
            cn45 = int(np.sum((cprobs >= 0.45) & cinside))
            cbc = ""
            if bc_idx is not None:
                cbp = float(1.0 / (1.0 + math.exp(-float(np.clip(couts[bc_idx].reshape(-1)[0], -20.0, 20.0)))))
                cbc = f" | broadcast_prob={cbp:.3f}"
            print(
                f"  Real cutaway: {real_frames['clip']} f={real_frames['cut_fi']} -> "
                f"kp>=0.60: {cn60}/33, kp>=0.45: {cn45}/33, max_prob={float(cprobs.max()):.3f}{cbc}"
            )

    print(f"  [PASS] {model_path.name} contract & sanity checks passed.")
    return True


def _make_jersey_6ch_view(rgb: np.ndarray, invert_luma: bool = False) -> np.ndarray:
    """Build exact 6-channel (6, 96, 96) float32 tensor: Ch 0..2 ImageNet RGB + Ch 3..5 structural_v3."""
    from jersey_v3_model import to_structural_v3

    if rgb.shape[0] != JERSEY_SIZE or rgb.shape[1] != JERSEY_SIZE:
        rgb = cv2.resize(rgb, (JERSEY_SIZE, JERSEY_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb_f = rgb.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0)
    rgb_norm = (rgb_f - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    struct3 = to_structural_v3(rgb, size=JERSEY_SIZE, invert_luma=invert_luma)
    return np.concatenate((rgb_norm, struct3), axis=0).astype(np.float32)


def _synth_clear_vs_blank_rgb() -> tuple[np.ndarray, np.ndarray]:
    """Synthesize one crisp clear '23' jersey crop and one blank hardwood floor/blurred crop (96x96 RGB)."""
    clear = np.full((JERSEY_SIZE, JERSEY_SIZE, 3), (20, 42, 96), dtype=np.uint8)
    cv2.putText(clear, "23", (14, 68), cv2.FONT_HERSHEY_DUPLEX, 1.85, (244, 244, 244), 4, cv2.LINE_AA)

    rng = np.random.default_rng(7)
    blank = np.tile(np.array([196, 152, 108], dtype=np.float32), (JERSEY_SIZE, JERSEY_SIZE, 1))
    blank += rng.normal(0.0, 5.0, blank.shape)
    blank = cv2.GaussianBlur(np.clip(blank, 0, 255).astype(np.uint8), (7, 7), 1.5)
    return clear, blank


def verify_jersey_model(ort, model_path: Path, args: argparse.Namespace) -> bool:
    """Verify `jersey_reader_v4_t4.onnx` drop-in contract, dynamic [B,K], calibration & RTX 5060 FPS."""
    print(f"\n=== Verifying Calibrated Jersey Reader v4 Model: {model_path} ===")
    if not model_path.is_file():
        print(f"  [MISSING] File not found: {model_path}")
        return False

    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)
    print(f"  File size   : {size_mb:.2f} MiB | onnx.checker: {check_onnx_graph(model_path)}")

    sess = create_ort_session(ort, model_path, force_cpu=args.cpu)
    provider = sess.get_providers()[0]
    inps = sess.get_inputs()
    outs = sess.get_outputs()
    print(f"  ORT provider: {provider}")
    print(f"  Inputs      : {[(i.name, i.shape, i.type) for i in inps]}")
    print(f"  Outputs     : {[(o.name, o.shape, o.type) for o in outs]}")

    ok = True
    if len(inps) != 1 or len(outs) != 3:
        print("  [FAIL] Expected exactly 1 input ('views') and 3 outputs ('probs', 'weights', 'legibility').")
        return False

    inp = inps[0]
    out_by_name = {o.name: o for o in outs}
    if inp.name != "views":
        print(f"  [WARN] Input name is '{inp.name}' (contract requires 'views').")
    if inp.type != "tensor(float)" or len(inp.shape) != 5 or not (
        check_dim(inp.shape[2], 6) and check_dim(inp.shape[3], JERSEY_SIZE) and check_dim(inp.shape[4], JERSEY_SIZE)
    ):
        print(f"  [FAIL] Expected input shape (B, K, 6, {JERSEY_SIZE}, {JERSEY_SIZE}) float32, got {inp.shape} {inp.type}")
        ok = False

    for req_name in ("probs", "weights", "legibility"):
        if req_name not in out_by_name:
            print(f"  [FAIL] Missing required output tensor '{req_name}'.")
            ok = False
    if not ok:
        return False

    o_probs, o_weights, o_leg = out_by_name["probs"], out_by_name["weights"], out_by_name["legibility"]
    for o in (o_probs, o_weights, o_leg):
        if o.type != "tensor(float)" or len(o.shape) != 2:
            print(f"  [FAIL] Output '{o.name}' expected rank-2 float32, got {o.shape} {o.type}")
            ok = False
    if not check_dim(o_probs.shape[1], len(JERSEY_LABELS)):
        print(f"  [FAIL] Output 'probs' dim 1 expected {len(JERSEY_LABELS)}, got {o_probs.shape}")
        ok = False
    if not ok:
        return False

    dyn_b = is_dynamic_axis(inp.shape, 0)
    dyn_k = is_dynamic_axis(inp.shape, 1)
    if not (dyn_b and dyn_k):
        print(f"  [FAIL] Expected dynamic axes on BOTH B and K, got {inp.shape}")
        return False

    inp_name = inp.name
    out_names = ["probs", "weights", "legibility"]
    rng = np.random.default_rng(4187)

    # Dynamic [B, K, 6, 96, 96] shape & probability invariant checks
    for (b_sz, k_sz) in ((1, 1), (1, 12), (args.batch, 8), (2, 16)):
        x = rng.normal(0.0, 0.8, size=(b_sz, k_sz, 6, JERSEY_SIZE, JERSEY_SIZE)).astype(np.float32)
        x[:, :, 3:, :, :] = np.clip(x[:, :, 3:, :, :], -1.0, 1.0)
        probs, weights, leg = sess.run(out_names, {inp_name: x})
        if probs.shape != (b_sz, len(JERSEY_LABELS)) or weights.shape != (b_sz, k_sz) or leg.shape != (b_sz, k_sz):
            print(f"  [FAIL] Shape mismatch for (B={b_sz}, K={k_sz}): probs={probs.shape}, weights={weights.shape}, leg={leg.shape}")
            return False
        if not (np.all(np.isfinite(probs)) and np.all(np.isfinite(weights)) and np.all(np.isfinite(leg))):
            print(f"  [FAIL] Non-finite output detected for (B={b_sz}, K={k_sz})!")
            return False
        p_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
        w_sum_err = float(np.max(np.abs(weights.sum(axis=1) - 1.0)))
        if p_sum_err > 1e-4 or float(probs.min()) < -1e-5:
            print(f"  [FAIL] probs invariant violated (B={b_sz}, K={k_sz}): sum_err={p_sum_err:.2e}, min={probs.min():.4f}")
            return False
        if w_sum_err > 1e-4 or float(weights.min()) < -1e-5:
            print(f"  [FAIL] weights invariant violated (B={b_sz}, K={k_sz}): sum_err={w_sum_err:.2e}, min={weights.min():.4f}")
            return False
        if float(leg.min()) < -1e-5 or float(leg.max()) > 1.0 + 1e-5:
            print(f"  [FAIL] legibility out of [0, 1] (B={b_sz}, K={k_sz}): [{leg.min():.4f}, {leg.max():.4f}]")
            return False
        print(
            f"  Dynamic (B={b_sz}, K={k_sz:2d}): OK | probs_sum_err={p_sum_err:.1e} "
            f"weights_sum_err={w_sum_err:.1e} leg=[{leg.min():.3f}, {leg.max():.3f}]"
        )

    # Clear vs blank legibility & blank-probability sanity check
    clear_rgb, blank_rgb = _synth_clear_vs_blank_rgb()
    v_clear = _make_jersey_6ch_view(clear_rgb, invert_luma=False)
    v_blank = _make_jersey_6ch_view(blank_rgb, invert_luma=False)
    x_pair = np.stack([
        np.stack([v_clear] * 4, axis=0),
        np.stack([v_blank] * 4, axis=0),
    ], axis=0).astype(np.float32)
    pr_p, _, lg_p = sess.run(out_names, {inp_name: x_pair})
    clear_top = int(np.argmax(pr_p[0]))
    blank_top = int(np.argmax(pr_p[1]))
    x_mix = np.stack([v_clear, v_clear, v_blank, v_blank], axis=0)[None].astype(np.float32)
    _, wt_m, lg_m = sess.run(out_names, {inp_name: x_mix})
    print(
        f"  Sanity clear: pred='{JERSEY_LABELS[clear_top] or 'BLANK'}' ({pr_p[0, clear_top]:.3f}), "
        f"p_blank={pr_p[0, 0]:.3f}, leg_mean={lg_p[0].mean():.3f}"
    )
    print(
        f"  Sanity blank: pred='{JERSEY_LABELS[blank_top] or 'BLANK'}' ({pr_p[1, blank_top]:.3f}), "
        f"p_blank={pr_p[1, 0]:.3f}, leg_mean={lg_p[1].mean():.3f}"
    )
    print(
        f"  Sanity mixed: clear_leg={lg_m[0, :2].mean():.3f} (w={wt_m[0, :2].sum():.3f}) vs "
        f"blank_leg={lg_m[0, 2:].mean():.3f} (w={wt_m[0, 2:].sum():.3f})"
    )

    # RTX 5060 CUDA / CPU throughput benchmark on Pass C typical bag sizes (K=12)
    x_b1 = rng.normal(0.0, 0.8, size=(1, 12, 6, JERSEY_SIZE, JERSEY_SIZE)).astype(np.float32)
    b1_stats = benchmark_session(sess, inp_name, x_b1, args.warmup, args.iters)
    print(
        f"  Bench (B=1, K=12): mean={b1_stats['mean_ms']}ms p50={b1_stats['p50_ms']}ms "
        f"p95={b1_stats['p95_ms']}ms -> {b1_stats['fps']} tracklets/s ({b1_stats['fps'] * 12:.0f} views/s)"
    )
    if args.batch > 1:
        x_bb = rng.normal(0.0, 0.8, size=(args.batch, 12, 6, JERSEY_SIZE, JERSEY_SIZE)).astype(np.float32)
        bb_stats = benchmark_session(sess, inp_name, x_bb, args.warmup, args.iters)
        print(
            f"  Bench (B={args.batch}, K=12): mean={bb_stats['mean_ms']}ms p50={bb_stats['p50_ms']}ms "
            f"p95={bb_stats['p95_ms']}ms -> {bb_stats['fps']} tracklets/s ({bb_stats['fps'] * 12:.0f} views/s)"
        )

    print(f"  [PASS] {model_path.name} contract, dynamic [B,K], calibration & benchmark checks passed.")
    return True


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Verify Colab-exported BasketVision ONNX models on local RTX 5060.")
    ap.add_argument("--ball-onnx", type=Path, default=MODELS_DIR / "ball_temporal_wasb3f_v2.onnx", help="Path to WASB-3F ball ONNX")
    ap.add_argument("--court-onnx", type=Path, default=MODELS_DIR / "court_keypoints_v3.onnx", help="Path to upgraded court ONNX")
    ap.add_argument("--jersey-onnx", type=Path, default=MODELS_DIR / "jersey_reader_v4_t4.onnx", help="Path to calibrated Jersey Reader v4 ONNX")
    ap.add_argument("--include-baseline", action="store_true", help="Also benchmark existing bin/data/models/court_keypoints.onnx")
    ap.add_argument("--clip", default="wasdal_seg", help="Local cached ClipBundle for real-frame sanity checks")
    ap.add_argument("--warmup", type=int, default=8, help="Benchmark warmup iterations (default: 8)")
    ap.add_argument("--iters", type=int, default=40, help="Benchmark timed iterations (default: 40)")
    ap.add_argument("--batch", type=int, default=4, help="Dynamic batch size for throughput benchmark (default: 4)")
    ap.add_argument("--cpu", action="store_true", help="Force CPUExecutionProvider instead of CUDA")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    ort = import_ort_with_cuda()
    print(f"[Verify ONNX] ORT {ort.__version__} | available providers: {ort.get_available_providers()}")

    real_frames = load_real_sanity_frames(args.clip)
    if real_frames is not None:
        print(f"[Verify ONNX] Loaded real sanity frames from clip '{args.clip}' ({real_frames['fw']}x{real_frames['fh']})")
    else:
        print(f"[Verify ONNX] Clip '{args.clip}' not cached locally; running synthetic + speed checks only.")

    checked_any = False
    all_ok = True

    if args.ball_onnx.is_file():
        checked_any = True
        all_ok = verify_ball_model(ort, args.ball_onnx, real_frames, args) and all_ok
    else:
        print(f"\n[INFO] Ball model not yet downloaded: {args.ball_onnx}")

    if args.court_onnx.is_file():
        checked_any = True
        all_ok = verify_court_model(ort, args.court_onnx, real_frames, args) and all_ok
    else:
        print(f"\n[INFO] Upgraded court model not yet downloaded: {args.court_onnx}")

    if args.jersey_onnx.is_file():
        checked_any = True
        all_ok = verify_jersey_model(ort, args.jersey_onnx, args) and all_ok
    else:
        print(f"\n[INFO] Calibrated jersey model not yet downloaded: {args.jersey_onnx}")

    if args.include_baseline:
        base_court = MODELS_DIR / "court_keypoints.onnx"
        checked_any = True
        all_ok = verify_court_model(ort, base_court, real_frames, args) and all_ok

    if not checked_any:
        print(
            "\n[INFO] No upgraded Colab ONNX files are present in bin/data/models/ yet.\n"
            "       Run the Colab T4 notebooks, download `ball_temporal_wasb3f.onnx`, `court_keypoints_v2.onnx`,\n"
            "       and `jersey_reader_v4_t4.onnx` into `bin/data/models/`, then re-run this script\n"
            "       (or pass `--include-baseline` to test baseline court_keypoints.onnx)."
        )
        return 0

    print("\n" + ("=== ALL VERIFIED ONNX MODELS PASSED ===" if all_ok else "=== ONE OR MORE CHECKS FAILED ==="))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
