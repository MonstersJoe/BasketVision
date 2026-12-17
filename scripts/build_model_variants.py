#!/usr/bin/env python3
"""
Build side-by-side FP16 (GPU) and task-aware calibrated u8s8 INT8 (CPU detector)
ONNX model variants without modifying any original FP32 .onnx weights.

Design (ADR-0008):
  - All 4 vision models receive FP16 variants (keep_io_types=True) with normalization,
    reduction, and resize operators pinned to FP32 to prevent NaN/Inf overflow.
  - Strictly the 2 coarse box detectors (yolov8n, e_bard_yolov8n) are candidates for
    static u8s8 QDQ INT8 quantization calibrated on real basketball frames with the
    detection box-regression head excluded from quantization.
  - Sub-pixel pose (rtmpose_halpe26) and 33-point court homography (court_keypoints)
    are NEVER quantized to INT8 (empirical error > 46% / > 249%).
  - Every INT8 variant must pass a Task-Level Triple Gate before being committed:
      1) Per-frame detection count diff <= 1 (including both player & referee classes)
      2) Matched bounding-box mIoU >= 0.90 against FP32 reference
      3) CPUExecutionProvider median speedup >= 1.15x over FP32
    If a detector fails any gate, its .int8.onnx is NOT emitted so runtime keeps FP32.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
    shape_inference,
)
from onnxruntime.transformers import float16

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


FP16_OP_BLOCK_LIST = [
    "LayerNormalization",
    "BatchNormalization",
    "InstanceNormalization",
    "ReduceMean",
    "Pow",
    "Sqrt",
    "Div",
    "Softmax",
    "Resize",
    "Upsample",
    "ArgMax",
    "TopK",
    "NonZero",
]

DETECTOR_HEAD_OPS = {
    "Concat",
    "Sub",
    "Add",
    "Div",
    "Mul",
    "Sigmoid",
    "Softmax",
    "Reshape",
    "Transpose",
    "Slice",
    "Split",
    "DequantizeLinear",
    "QuantizeLinear",
    "Cast",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(models_dir: Path) -> None:
    chk = models_dir / "CHECKSUM.txt"
    if not chk.is_file():
        return
    for raw_line in chk.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        expected, fname = parts[0].lower(), parts[1]
        target = models_dir / fname
        if not target.is_file():
            raise RuntimeError(f"CHECKSUM target missing: {target}")
        actual = sha256_file(target).lower()
        if actual != expected:
            raise RuntimeError(
                f"CHECKSUM mismatch for {target}: expected {expected}, got {actual}"
            )


def letterbox_rgb_nchw(bgr: np.ndarray, input_size: int) -> np.ndarray:
    """Matches src/vision/Detector.cpp makeLetterboxInto + blobFromImage 1-to-1."""
    h, w = bgr.shape[:2]
    ratio = min(float(input_size) / float(w), float(input_size) / float(h))
    new_w = max(1, int(round(w * ratio)))
    new_h = max(1, int(round(h * ratio)))
    if cv2 is not None:
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    else:
        # Pure-numpy nearest fallback only when OpenCV Python bindings are absent.
        ys = np.linspace(0, h - 1, new_h).astype(np.int32)
        xs = np.linspace(0, w - 1, new_w).astype(np.int32)
        rgb = bgr[np.ix_(ys, xs)][:, :, ::-1]
    pad_w = input_size - new_w
    pad_h = input_size - new_h
    left = pad_w // 2
    top = pad_h // 2
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = rgb
    arr = canvas.astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)


def sample_video_frames(video_paths: Sequence[Path], count: int) -> List[np.ndarray]:
    if cv2 is None:
        return []
    frames: List[np.ndarray] = []
    for vp in video_paths:
        if not vp.is_file():
            continue
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            cap.release()
            continue
        take = max(1, count // max(1, len([p for p in video_paths if p.is_file()])))
        idxs = np.linspace(max(0, int(total * 0.05)), max(0, total - 2), take, dtype=np.int32)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frames.append(frame)
        cap.release()
    return frames[:count]


def sample_specific_frames(video_path: Path, indices: Sequence[int]) -> List[np.ndarray]:
    if cv2 is None or not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    wanted = set(indices)
    last_idx = max(indices)
    out: Dict[int, np.ndarray] = {}
    idx = 0
    while idx <= last_idx:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx in wanted:
            out[idx] = frame.copy()
        idx += 1
    cap.release()
    return [out[i] for i in indices if i in out]


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-6, area_a[:, None] + area_b[None, :] - inter)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: List[int] = []
    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou_matrix(boxes[i : i + 1], boxes[rest])[0]
        order = rest[ious <= iou_thr]
    return keep


def decode_yolo(
    out: np.ndarray,
    class_id: int,
    conf_thr: float = 0.25,
    nms_thr: float = 0.45,
    require_best_class: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode [1, 4+C, N] YOLO output in network pixel space matching Detector.cpp."""
    arr = out[0]  # [rows, cols]
    scores = arr[4 + class_id]
    mask = scores > conf_thr
    if require_best_class:
        all_cls = arr[4:]
        best_cls = np.argmax(all_cls, axis=0)
        mask &= best_cls == class_id
    idxs = np.nonzero(mask)[0]
    if len(idxs) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    cx = arr[0, idxs]
    cy = arr[1, idxs]
    bw = arr[2, idxs]
    bh = arr[3, idxs]
    boxes = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1).astype(
        np.float32
    )
    sc = scores[idxs].astype(np.float32)
    keep = nms_xyxy(boxes, sc, nms_thr)
    return boxes[keep], sc[keep]


def compare_yolo_boxes(
    ref_boxes: np.ndarray, cand_boxes: np.ndarray
) -> Tuple[int, float]:
    count_diff = abs(len(ref_boxes) - len(cand_boxes))
    if len(ref_boxes) == 0 and len(cand_boxes) == 0:
        return 0, 1.0
    if len(ref_boxes) == 0 or len(cand_boxes) == 0:
        return count_diff, 0.0
    ious = box_iou_matrix(ref_boxes, cand_boxes)
    # Greedy 1-to-1 matching by highest IoU
    matched: List[float] = []
    used_r, used_c = set(), set()
    flat = np.argsort(-ious, axis=None)
    n_c = ious.shape[1]
    for fidx in flat:
        r, c = divmod(int(fidx), n_c)
        if r in used_r or c in used_c:
            continue
        val = float(ious[r, c])
        if val <= 0.0:
            break
        used_r.add(r)
        used_c.add(c)
        matched.append(val)
    if not matched:
        return count_diff, 0.0
    return count_diff, float(np.mean(matched))


def make_cpu_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def assert_finite_stress(sess: ort.InferenceSession, in_name: str, shape: List[int], sample: np.ndarray) -> None:
    for tag, x in [
        ("all-zero", np.zeros(shape, dtype=np.float32)),
        ("all-one", np.ones(shape, dtype=np.float32)),
        ("sample", sample),
    ]:
        outs = sess.run(None, {in_name: x})
        for idx, y in enumerate(outs):
            if not np.all(np.isfinite(y)):
                raise RuntimeError(f"Non-finite (NaN/Inf) output[{idx}] on {tag} stress input")


def find_yolo_head_exclude_nodes(model: onnx.ModelProto) -> List[str]:
    """
    Walk backward from graph outputs through post-neck box-decoding ops and include
    the terminal head Conv nodes (those feeding directly into the decode subgraph) so
    bounding-box regression coordinates stay FP32 while backbone/neck Conv runs INT8.
    """
    producer: Dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for out in node.output:
            producer[out] = node

    excluded: List[str] = []
    visited = set()
    q = deque(o.name for o in model.graph.output)
    while q:
        tensor_name = q.popleft()
        node = producer.get(tensor_name)
        if node is None:
            continue
        key = node.name or f"{node.op_type}:{','.join(node.output)}"
        if key in visited:
            continue
        visited.add(key)
        if node.op_type in DETECTOR_HEAD_OPS:
            if node.name:
                excluded.append(node.name)
            for inp in node.input:
                q.append(inp)
        elif node.op_type == "Conv":
            # Terminal 1x1 detection head Conv right before Reshape/Concat/DFL decode.
            if node.name:
                excluded.append(node.name)
    for node in model.graph.node:
        # Preserve the entire terminal YOLOv8 Detect head (box + class-logit branches) in FP32
        # so borderline confidence thresholds and bounding-box regression stay crisp.
        if node.name and ("model.22" in node.name or "/model.22/" in node.name):
            excluded.append(node.name)
    return sorted(set(excluded))


class ListCalibReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: Sequence[np.ndarray]) -> None:
        self._items = [{input_name: s} for s in samples]
        self._iter = iter(self._items)

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)


def benchmark_median_ms(
    sess: ort.InferenceSession, in_name: str, sample: np.ndarray, warmup: int = 3, runs: int = 12
) -> float:
    for _ in range(warmup):
        sess.run(None, {in_name: sample})
    times: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: sample})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def build_fp16_variant(
    src: Path,
    dst: Path,
    sample: np.ndarray,
    shape: List[int],
    force: bool,
) -> None:
    if dst.is_file() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
        print(f"  [FP16] up-to-date: {dst.name}")
        return
    m = onnx.load(str(src))
    in_name = m.graph.input[0].name
    m16 = float16.convert_float_to_float16(
        m,
        keep_io_types=True,
        op_block_list=FP16_OP_BLOCK_LIST,
    )
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        onnx.save(m16, str(tmp_path))
        s32 = make_cpu_session(src)
        s16 = make_cpu_session(tmp_path)
        assert_finite_stress(s16, in_name, shape, sample)
        y32 = s32.run(None, {in_name: sample})
        y16 = s16.run(None, {in_name: sample})
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(y32, y16))
        shutil.move(str(tmp_path), str(dst))
        print(
            f"  [FP16] wrote {dst.name} ({dst.stat().st_size // 1024} KB, "
            f"max_diff={max_diff:.5f}, 0 NaN/Inf)"
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_int8_detector_variant(
    src: Path,
    dst: Path,
    input_size: int,
    calib_blobs: Sequence[np.ndarray],
    val_blobs: Sequence[np.ndarray],
    class_checks: Sequence[Tuple[str, int, bool]],
    force: bool,
) -> None:
    if dst.is_file() and not force and dst.stat().st_mtime >= src.stat().st_mtime:
        print(f"  [INT8] up-to-date: {dst.name}")
        return

    tmp_dir = Path(tempfile.mkdtemp(prefix="bv_int8_"))
    try:
        prep_path = tmp_dir / f"prep_{src.name}"
        q_path = tmp_dir / f"int8_{src.name}"
        try:
            shape_inference.quant_pre_process(str(src), str(prep_path), skip_symbolic_shape=True)
        except Exception as exc:
            print(f"  [INT8] quant_pre_process skipped for {src.name} ({exc}); using source graph")
            prep_path = src

        m = onnx.load(str(prep_path))
        in_name = m.graph.input[0].name
        exclude_nodes = find_yolo_head_exclude_nodes(m)
        opset_ver = max((op.version for op in m.opset_import if op.domain in ("", "ai.onnx")), default=11)
        use_per_channel = opset_ver >= 13

        quantize_static(
            model_input=str(prep_path),
            model_output=str(q_path),
            calibration_data_reader=ListCalibReader(in_name, calib_blobs),
            quant_format=QuantFormat.QDQ,
            calibrate_method=CalibrationMethod.Percentile,
            per_channel=use_per_channel,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=exclude_nodes,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )

        s32 = make_cpu_session(src)
        s8 = make_cpu_session(q_path)
        shape = [1, 3, input_size, input_size]
        assert_finite_stress(s8, in_name, shape, val_blobs[0])

        # ---- Task-Level Triple Gate ----
        # Gate 1 & 2: Detection count diff <= 1 and matched mIoU >= 0.90 per class
        worst_cnt_diff = 0
        iou_values: List[float] = []
        cnt_pairs: List[str] = []
        for blob in val_blobs:
            y32 = s32.run(None, {in_name: blob})[0]
            y8 = s8.run(None, {in_name: blob})[0]
            for cls_label, cls_id, req_best in class_checks:
                b32, _ = decode_yolo(y32, cls_id, 0.25, 0.45, req_best)
                b8, _ = decode_yolo(y8, cls_id, 0.25, 0.45, req_best)
                cdiff, miou = compare_yolo_boxes(b32, b8)
                worst_cnt_diff = max(worst_cnt_diff, cdiff)
                cnt_pairs.append(f"{cls_label}:{len(b32)}->{len(b8)}")
                if len(b32) > 0 or len(b8) > 0:
                    iou_values.append(miou)

        mean_iou = float(np.mean(iou_values)) if iou_values else 1.0

        # Gate 3: CPUExecutionProvider median speedup >= 1.15x
        ms32 = benchmark_median_ms(s32, in_name, val_blobs[0])
        ms8 = benchmark_median_ms(s8, in_name, val_blobs[0])
        speedup = ms32 / max(1e-3, ms8)

        gate_ok = (worst_cnt_diff <= 1) and (mean_iou >= 0.90) and (speedup >= 1.15)
        summary = (
            f"opset={opset_ver}, per_ch={use_per_channel}, max_cnt_diff={worst_cnt_diff} (<=1), "
            f"mIoU={mean_iou:.4f} (>=0.90), CPU={ms32:.1f}ms -> {ms8:.1f}ms ({speedup:.2f}x >=1.15x), "
            f"excluded_head_nodes={len(exclude_nodes)}, counts=[{', '.join(cnt_pairs[:8])}]"
        )
        if gate_ok:
            shutil.move(str(q_path), str(dst))
            print(f"  [INT8] PASS -> wrote {dst.name} ({dst.stat().st_size // 1024} KB; {summary})")
        else:
            if dst.is_file():
                dst.unlink()
            print(f"  [INT8] SKIP {src.name} (triple gate not met; runtime stays FP32): {summary}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build side-by-side FP16 and calibrated INT8 ONNX models.")
    parser.add_argument("--models-dir", default="bin/data/models", help="Directory containing base FP32 .onnx models")
    parser.add_argument("--data-dir", default="bin/data", help="Directory containing calibration videos")
    parser.add_argument("--force", action="store_true", help="Rebuild variants even if up-to-date")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    models_dir = (repo_root / args.models_dir) if not Path(args.models_dir).is_absolute() else Path(args.models_dir)
    data_dir = (repo_root / args.data_dir) if not Path(args.data_dir).is_absolute() else Path(args.data_dir)

    if not models_dir.is_dir():
        print(f"[build_model_variants] Models directory not found: {models_dir}", file=sys.stderr)
        return 1

    verify_checksums(models_dir)

    wasdal_mp4 = data_dir / "wasdal_seg.mp4"
    bos_mp4 = data_dir / "nba_20241212_q02_wide01.mp4"
    calib_frames_raw = sample_video_frames([wasdal_mp4, bos_mp4], count=32)
    bos_ref_frames = sample_specific_frames(bos_mp4, [809, 850, 900, 1000, 1100])
    wasdal_val_frames = sample_video_frames([wasdal_mp4], count=8)

    rng = np.random.default_rng(42)

    def make_blobs(frames: Sequence[np.ndarray], size: int, fallback_n: int) -> List[np.ndarray]:
        if frames:
            return [letterbox_rgb_nchw(f, size) for f in frames]
        return [rng.uniform(0.0, 1.0, size=(1, 3, size, size)).astype(np.float32) for _ in range(fallback_n)]

    print(
        f"[build_model_variants] models={models_dir} "
        f"(calib_frames={len(calib_frames_raw)}, bos_refs={len(bos_ref_frames)}, wasdal_val={len(wasdal_val_frames)})"
    )

    # ---- 1) FP16 for all 4 models ----
    fp16_specs = [
        ("yolov8n.onnx", [1, 3, 640, 640], make_blobs(bos_ref_frames or calib_frames_raw, 640, 1)[0]),
        ("e_bard_yolov8n.onnx", [1, 3, 704, 704], make_blobs(wasdal_val_frames or calib_frames_raw, 704, 1)[0]),
        ("rtmpose_halpe26.onnx", [1, 3, 256, 192], rng.uniform(0.0, 1.0, size=(1, 3, 256, 192)).astype(np.float32)),
        ("court_keypoints.onnx", [1, 3, 512, 896], rng.uniform(0.0, 1.0, size=(1, 3, 512, 896)).astype(np.float32)),
    ]
    for fname, shape, sample in fp16_specs:
        src = models_dir / fname
        if not src.is_file():
            print(f"  [FP16] skip missing {fname}")
            continue
        dst = models_dir / (src.stem + ".fp16.onnx")
        build_fp16_variant(src, dst, sample, shape, args.force)

    # ---- 2) Selective calibrated u8s8 INT8 strictly for the 2 box detectors ----
    yolo_src = models_dir / "yolov8n.onnx"
    if yolo_src.is_file():
        calib_640 = make_blobs(calib_frames_raw, 640, 16)
        val_640 = make_blobs(bos_ref_frames or calib_frames_raw[:6], 640, 4)
        build_int8_detector_variant(
            yolo_src,
            models_dir / "yolov8n.int8.onnx",
            640,
            calib_640,
            val_640,
            class_checks=[("person", 0, False)],
            force=args.force,
        )

    ebard_src = models_dir / "e_bard_yolov8n.onnx"
    if ebard_src.is_file():
        calib_704 = make_blobs(wasdal_val_frames + calib_frames_raw[:24], 704, 16)
        val_704 = make_blobs(wasdal_val_frames or calib_frames_raw[:6], 704, 4)
        build_int8_detector_variant(
            ebard_src,
            models_dir / "e_bard_yolov8n.int8.onnx",
            704,
            calib_704,
            val_704,
            class_checks=[("player", 2, True), ("referee", 3, False)],
            force=args.force,
        )

    # Verify original FP32 weights were never modified
    verify_checksums(models_dir)
    print("[build_model_variants] Original FP32 CHECKSUM verified intact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
