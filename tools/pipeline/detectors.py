"""Player/ball detectors, batched CUDA RTMPose inference, and crop/footpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .config import PROJECT, box_iou, should_suppress_player_as_referee
from jersey_v3_model import JERSEY_SIZE  # noqa: E402


class UniversalBasketballDetector:
    """Single-pass local E-BARD YOLOv8n ONNX detector on CUDA (default) or optional custom .pt YOLO."""

    def __init__(self, detector_model: str, ebard_onnx: Path, imgsz: int = 960) -> None:
        self.imgsz: int = imgsz
        self.use_custom_pt: bool = False
        self.model: Any = None
        self.ebard: Any = None
        self.ebard_inp: str = ""
        self.ebard_size: int = 704

        dm = (detector_model or "ebard").strip()
        if dm.lower() != "ebard":
            pt_path = (PROJECT / dm) if not Path(dm).is_absolute() else Path(dm)
            if pt_path.is_file():
                from ultralytics import YOLO

                self.model = YOLO(str(pt_path))
                self.use_custom_pt = True
                print(f"[Detector] Loaded custom YOLO .pt: {pt_path.name} @ {imgsz}", flush=True)
                return
            print(f"[Detector] Custom model not found ({pt_path}); falling back to local e_bard_yolov8n.onnx", flush=True)

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.ebard = ort.InferenceSession(
            str(ebard_onnx),
            sess_options=opts,
            providers=[
                ("CUDAExecutionProvider", {"gpu_mem_limit": int(1.5 * 1024**3), "cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider",
            ],
        )
        inp = self.ebard.get_inputs()[0]
        self.ebard_inp = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[-1], int) and inp.shape[-1] > 0:
            self.ebard_size = int(inp.shape[-1])
        print(
            f"[Detector] Local {ebard_onnx.name} ({self.ebard_size}px) provider: {self.ebard.get_providers()[0]}",
            flush=True,
        )

    def _infer_ebard_one(
        self,
        rgb: np.ndarray,
        need_players: bool = True,
    ) -> tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float, float, float]], int]:
        fh, fw = rgb.shape[:2]
        sz = self.ebard_size
        scale = min(sz / fw, sz / fh)
        nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        dx, dy = (sz - nw) // 2, (sz - nh) // 2
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)
        out = self.ebard.run(None, {self.ebard_inp: tensor})[0][0]
        cls_scores = out[4:]
        best_cls = np.argmax(cls_scores, axis=0)

        def decode(
            cid: int,
            thr: float,
            nms_iou: float,
            req_best: bool,
            min_w: float,
            min_h: float,
            max_wh: float,
        ) -> list[tuple[float, float, float, float, float]]:
            sc = cls_scores[cid]
            mask = sc >= thr
            if req_best:
                mask &= (best_cls == cid)
            if not np.any(mask):
                return []
            cx = (out[0, mask] - dx) / scale
            cy = (out[1, mask] - dy) / scale
            bw = out[2, mask] / scale
            bh = out[3, mask] / scale
            scores = sc[mask]
            x0 = np.clip(cx - bw * 0.5, 0.0, fw - 1.0)
            y0 = np.clip(cy - bh * 0.5, 0.0, fh - 1.0)
            bw = np.clip(bw, 1.0, fw - x0)
            bh = np.clip(bh, 1.0, fh - y0)
            keep = (bw >= min_w) & (bh >= min_h) & (bw <= max_wh) & (bh <= max_wh)
            if not np.any(keep):
                return []
            boxes = np.column_stack((x0[keep], y0[keep], bw[keep], bh[keep]))
            scores = scores[keep]
            idxs = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), thr, nms_iou)
            if len(idxs) == 0:
                return []
            return [
                (
                    float(boxes[int(i), 0]),
                    float(boxes[int(i), 1]),
                    float(boxes[int(i), 2]),
                    float(boxes[int(i), 3]),
                    float(scores[int(i)]),
                )
                for i in np.asarray(idxs).ravel()
            ]

        balls = decode(0, 0.16, 0.35, True, 4.0, 4.0, 52.0)
        if not need_players:
            return [], balls, 0
        players = decode(2, 0.18, 0.50, False, 10.0, 20.0, 9999.0)
        refs = decode(3, 0.24, 0.45, False, 10.0, 20.0, 9999.0)
        kept_p = [
            p for p in players
            if not any(should_suppress_player_as_referee(p[:4], p[4], rf[:4], rf[4]) for rf in refs)
        ]
        balls_c = [(bx + bw * 0.5, by + bh * 0.5, bw, bh, cf) for bx, by, bw, bh, cf in balls]
        balls_c.sort(key=lambda b: b[4], reverse=True)
        return kept_p, balls_c[:4], len(players)

    def detect_batch(
        self,
        bgr_list: list[np.ndarray],
        rgb_list: list[np.ndarray],
    ) -> list[tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float, float, float]], int]]:
        """Run player/referee/ball detection across a batch of BGR/RGB frames."""
        if self.use_custom_pt:
            res_list = self.model.predict(bgr_list, imgsz=self.imgsz, conf=0.14, iou=0.50, verbose=False, device=0)
            out: list[tuple[list[tuple[float, float, float, float, float]], list[tuple[float, float, float, float, float]], int]] = []
            for r_obj, rgb in zip(res_list, rgb_list):
                fh, fw = rgb.shape[:2]
                players: list[tuple[float, float, float, float, float]] = []
                refs: list[tuple[float, float, float, float, float]] = []
                balls: list[tuple[float, float, float, float, float]] = []
                if r_obj.boxes is not None and len(r_obj.boxes) > 0:
                    xyxy = r_obj.boxes.xyxy.cpu().numpy()
                    confs = r_obj.boxes.conf.cpu().numpy()
                    clss = r_obj.boxes.cls.cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), cf, cid in zip(xyxy, confs, clss):
                        bx = float(np.clip(x1, 0.0, fw - 1.0))
                        by = float(np.clip(y1, 0.0, fh - 1.0))
                        bw = float(np.clip(x2 - x1, 1.0, fw - bx))
                        bh = float(np.clip(y2 - y1, 1.0, fh - by))
                        if cid == 2 and cf >= 0.28 and bw >= 10.0 and bh >= 20.0:
                            refs.append((bx, by, bw, bh, float(cf)))
                        elif cid == 1 and cf >= 0.16 and bw >= 10.0 and bh >= 20.0:
                            players.append((bx, by, bw, bh, float(cf)))
                        elif cid == 0 and cf >= 0.14 and 4.0 <= bw <= 52.0 and 4.0 <= bh <= 52.0:
                            balls.append((bx + bw * 0.5, by + bh * 0.5, bw, bh, float(cf)))
                kept_p = [
                    p for p in players
                    if not any(
                        should_suppress_player_as_referee(p[:4], p[4], rf[:4], rf[4], min_ref_conf=0.28)
                        for rf in refs
                    )
                ]
                balls.sort(key=lambda b: b[4], reverse=True)
                out.append((kept_p, balls[:4], len(players)))
            return out

        return [self._infer_ebard_one(rgb, need_players=True) for rgb in rgb_list]

    def detect_ball_crops_batch(
        self,
        bgr_crops: list[np.ndarray],
        rgb_crops: list[np.ndarray],
    ) -> list[list[tuple[float, float, float, float, float]]]:
        """Run ball-only detection on zoomed ROI crops, returning `(cx, cy, w, h, conf)` lists."""
        if not bgr_crops:
            return []
        if self.use_custom_pt:
            res_list = self.model.predict(bgr_crops, imgsz=640, conf=0.14, iou=0.40, classes=[0], verbose=False, device=0)
            outs: list[list[tuple[float, float, float, float, float]]] = []
            for r in res_list:
                out: list[tuple[float, float, float, float, float]] = []
                if r.boxes is not None and len(r.boxes) > 0:
                    for (x1, y1, x2, y2), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        bw, bh = float(x2 - x1), float(y2 - y1)
                        if 4.0 <= bw <= 54.0 and 4.0 <= bh <= 54.0:
                            out.append((float((x1 + x2) * 0.5), float((y1 + y2) * 0.5), bw, bh, float(cf)))
                outs.append(out)
            return outs
        outs_eb: list[list[tuple[float, float, float, float, float]]] = []
        for rgb_crop in rgb_crops:
            _, balls_c, _ = self._infer_ebard_one(rgb_crop, need_players=False)
            outs_eb.append([(bx + bw * 0.5, by + bh * 0.5, bw, bh, cf) for bx, by, bw, bh, cf in balls_c])
        return outs_eb


class RTMPoseBatchCUDA:
    """Batched HALPE26 CUDA pose estimator (shoulders/hips + ankles/feet)."""

    KEY_IDXS: list[int] = [5, 6, 11, 12, 15, 16, 20, 21, 22, 23]

    def __init__(self, onnx_path: Path, max_batch: int = 32) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.sess: Any = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=[("CUDAExecutionProvider", {"gpu_mem_limit": int(1.5 * 1024**3), "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"],
        )
        self.inp_name: str = self.sess.get_inputs()[0].name
        self.max_batch: int = max_batch
        print(f"[P2 Pass A] rtmpose_halpe26.onnx provider: {self.sess.get_providers()[0]} (max_batch={max_batch})", flush=True)

    def infer_crops(
        self,
        images_and_boxes: list[tuple[np.ndarray, Sequence[float]]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run batched RTMPose inference on `(rgb, (bx, by, bw, bh))` inputs; returns `(pts, scores)`."""
        n = len(images_and_boxes)
        if n == 0:
            return np.zeros((0, len(self.KEY_IDXS), 2), dtype=np.float32), np.zeros((0, len(self.KEY_IDXS)), dtype=np.float32)
        h_in, w_in = 256, 192
        aspect = w_in / float(h_in)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        all_pts = np.zeros((n, len(self.KEY_IDXS), 2), dtype=np.float32)
        all_sc = np.zeros((n, len(self.KEY_IDXS)), dtype=np.float32)

        for st in range(0, n, self.max_batch):
            ed = min(n, st + self.max_batch)
            m = ed - st
            tensor = np.empty((m, 3, h_in, w_in), dtype=np.float32)
            centers = np.empty((m, 2), dtype=np.float32)
            sizes = np.empty((m, 2), dtype=np.float32)
            for i in range(m):
                rgb, (bx, by, bw, bh) = images_and_boxes[st + i]
                cx, cy = bx + bw * 0.5, by + bh * 0.5
                sw = max(bw, bh * aspect) * 1.25
                sh = max(bh, bw / aspect) * 1.25
                sx, sy = w_in / max(1.0, sw), h_in / max(1.0, sh)
                M = np.array([[sx, 0.0, w_in * 0.5 - sx * cx], [0.0, sy, h_in * 0.5 - sy * cy]], dtype=np.float32)
                crop = cv2.warpAffine(rgb, M, (w_in, h_in), flags=cv2.INTER_LINEAR).astype(np.float32)
                tensor[i] = ((crop - mean) / std).transpose(2, 0, 1)
                centers[i] = (cx, cy)
                sizes[i] = (sw, sh)
            simcc_x, simcc_y = self.sess.run(["simcc_x", "simcc_y"], {self.inp_name: tensor})
            jx = simcc_x[:, self.KEY_IDXS, :]
            jy = simcc_y[:, self.KEY_IDXS, :]
            fx = jx.argmax(axis=2) / float(w_in * 2)
            fy = jy.argmax(axis=2) / float(h_in * 2)
            frac = np.stack((fx, fy), axis=-1)
            all_pts[st:ed] = centers[:, None, :] + (frac - 0.5) * sizes[:, None, :]
            all_sc[st:ed] = np.minimum(jx.max(axis=2), jy.max(axis=2))
        return all_pts, all_sc


def locate_foot_damped(
    box: Sequence[float],
    pts: np.ndarray,
    sc: np.ndarray,
    all_boxes: list[Sequence[float]],
    my_idx: int,
) -> tuple[float, float]:
    """Box-bottom damped footpoint with neighbor-foot swap rejection to eliminate >12 m/s jitter spikes."""
    bx, by, bw, bh = box
    bot_x, bot_y = float(bx + bw * 0.5), float(by + bh)
    foot_pts, foot_sc = pts[4:], sc[4:]
    good = (foot_sc >= 0.35) & (foot_pts[:, 0] >= bx - bw * 0.15) & (foot_pts[:, 0] <= bx + bw * 1.15) & (
        foot_pts[:, 1] >= by + bh * 0.58) & (foot_pts[:, 1] <= by + bh * 1.12)
    if not np.any(good):
        return bot_x, bot_y

    w = foot_sc[good]
    p = foot_pts[good]
    rt_fx = float(np.sum(p[:, 0] * w) / np.sum(w))
    rt_fy = float(np.max(p[:, 1]) * 0.65 + (np.sum(p[:, 1] * w) / np.sum(w)) * 0.35)

    # Reject RTMPose footpoint if it snapped onto an overlapping neighbor's lower leg
    for j, ob in enumerate(all_boxes):
        if j == my_idx:
            continue
        if box_iou(box, ob[:4]) >= 0.25:
            ox, oy, ow, oh = ob[:4]
            if (ox <= rt_fx <= ox + ow) and (oy + oh * 0.60 <= rt_fy <= oy + oh * 1.08):
                if abs(rt_fx - (ox + ow * 0.5)) + 3.0 < abs(rt_fx - bot_x):
                    return bot_x, bot_y

    # Box-bottom damping (55% RTMPose + 45% stable box bottom + 1.5% shoe-sole offset)
    fx = 0.55 * rt_fx + 0.45 * bot_x
    fy = 0.55 * rt_fy + 0.45 * bot_y + 0.015 * bh
    fx = float(np.clip(fx, bx + bw * 0.10, bx + bw * 0.90))
    fy = float(np.clip(fy, by + bh * 0.80, by + bh * 1.06))
    return fx, fy


def warp_torso_96(
    rgb: np.ndarray,
    box: Sequence[float],
    pts: np.ndarray,
    sc: np.ndarray,
) -> tuple[np.ndarray | None, bool]:
    """Extract a `96x96` pose-warped torso crop (or bbox fallback) and return `(crop_rgb, is_pose)`."""
    sh, hi = pts[:2], pts[2:4]
    sh_sc, hi_sc = sc[:2], sc[2:4]
    if float(min(sh_sc.min(), hi_sc.min())) >= 0.35:
        sh = sh[sh[:, 0].argsort()]
        hi = hi[hi[:, 0].argsort()]
        torso_len = float(np.linalg.norm(hi.mean(0) - sh.mean(0)))
        sh_span = sh[1] - sh[0]
        if 0.18 * box[3] <= torso_len <= 0.62 * box[3] and float(np.linalg.norm(sh_span)) >= 0.22 * box[2]:
            top = sh + 0.09 * (hi - sh)
            bot = sh + 0.83 * (hi - sh)
            lr = 0.62 * sh_span + 0.38 * (hi[1] - hi[0])
            pad = 0.09 * lr
            corners = np.float32([top[0] - pad, top[1] + pad, bot[1] + pad, bot[0] - pad])
            if cv2.contourArea(corners) >= 120.0 and cv2.isContourConvex(corners):
                dst = np.float32([[0, 0], [JERSEY_SIZE - 1, 0], [JERSEY_SIZE - 1, JERSEY_SIZE - 1], [0, JERSEY_SIZE - 1]])
                return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(corners, dst), (JERSEY_SIZE, JERSEY_SIZE), flags=cv2.INTER_LINEAR), True
    fh, fw = rgb.shape[:2]
    bx, by, bw, bh = box
    x0, x1 = max(0, int(bx + bw * 0.16)), min(fw, int(bx + bw * 0.84))
    y0, y1 = max(0, int(by + bh * 0.16)), min(fh, int(by + bh * 0.54))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None, False
    return cv2.resize(rgb[y0:y1, x0:x1], (JERSEY_SIZE, JERSEY_SIZE), interpolation=cv2.INTER_LINEAR), False


def extract_body_196x98(rgb: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    """Extract a `196x98` (H x W) RGB full-body crop around `(bx, by, bw, bh)`, or `None` if too small."""
    fh, fw = rgb.shape[:2]
    bx, by, bw, bh = box
    x0, x1 = max(0, int(bx - bw * 0.05)), min(fw, int(bx + bw * 1.05))
    y0, y1 = max(0, int(by - bh * 0.03)), min(fh, int(by + bh * 1.03))
    if x1 - x0 < 8 or y1 - y0 < 16:
        return None
    return cv2.resize(rgb[y0:y1, x0:x1], (98, 196), interpolation=cv2.INTER_LINEAR)
