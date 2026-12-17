"""Core 3D geometry constants, data structures, and pinhole camera model for basketball tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

BASKETBALL_DIAMETER_M: float = 0.24
RIM_Z_M: float = 3.05
GRAVITY_MPS2: float = 9.81
DEFAULT_BALL_Z_M: float = 1.15
MAX_BALL_Z_M: float = 7.2
MAX_BALL_GAP_S: float = 0.50          # Strict blind uncarried gap limit (seconds)
MAX_HANDOFF_GAP_S: float = 0.85       # Carrier / near-player handoff or short pass limit (seconds)
MAX_CARRIED_GAP_S: float = 1.40       # Same-carrier moving hidden dribble curved trajectory limit (seconds)
MAX_STATIONARY_CARRIED_GAP_S: float = 3.60  # Same-carrier stationary back-to-camera hold limit (seconds)
STATIONARY_CARRIER_MAX_DISP_M: float = 2.40  # Max carrier displacement for stationary hold bridging (meters)


@dataclass
class BallObs:
    """Single image-space basketball detection.

    Units & coordinates:
      pixels: np.ndarray shape (2,), float64 image coordinates (ix, iy) in pixels
      size:   float min(bbox_w, bbox_h) in pixels
      confidence: float detector confidence in [0, 1]
      warmth: float orange-warmth patch score in [0, 1]
    """

    pixels: np.ndarray  # shape (2,), float64 (x, y)
    size: float
    confidence: float
    warmth: float


@dataclass
class _Cand:
    """Internal candidate record enriched with 3D court geometry for filtering & Viterbi DP."""

    fi: int
    obs: BallObs
    floor_xy: np.ndarray | None
    shift_xy: np.ndarray | None
    court_xy: np.ndarray | None
    z_est: float
    z_lo: float
    z_hi: float
    is_carried: bool
    carrier_tid: int | None
    overlaps_player: bool
    rim_idx: int
    rim_dist_px: float
    rim_rel_px: np.ndarray | None
    is_rim_arc: bool = False


class BallCamera:
    """Calibrated 3D pinhole camera decomposed from a court-to-image floor homography.

    Coordinate systems:
      - Court world coordinates: (X, Y, Z) in meters, X in [0, court_l], Y in [0, court_w], Z >= 0 up
      - Image coordinates: (ix, iy) in pixels, origin top-left, +y downward
    """

    @staticmethod
    def focal_per_shot(matrices: list[np.ndarray], center: np.ndarray, fw: int) -> float:
        """Estimate median pinhole focal length (pixels) from court-to-image homographies."""
        estimates: list[float] = []
        for h in matrices:
            axes = h[:2, :2] - center[:, None] * h[2, :2]
            z = h[2, :2]
            div = float(z[0] ** 2 - z[1] ** 2)
            if abs(div) < 1e-10:
                continue
            f2 = float((np.sum(axes[:, 1] ** 2) - np.sum(axes[:, 0] ** 2)) / div)
            if np.isfinite(f2) and f2 > 0.0:
                f = math.sqrt(f2)
                if 0.55 * fw <= f <= 3.5 * fw:
                    estimates.append(f)
        if not estimates:
            return float(1.35 * fw)
        return float(np.clip(np.median(estimates), 0.65 * fw, 3.0 * fw))

    def __init__(self, floor_to_image: np.ndarray, focal: float, center: np.ndarray) -> None:
        h = np.asarray(floor_to_image, dtype=np.float64)
        self.h = h
        h00, h01, h02 = float(h[0, 0]), float(h[0, 1]), float(h[0, 2])
        h10, h11, h12 = float(h[1, 0]), float(h[1, 1]), float(h[1, 2])
        h20, h21, h22 = float(h[2, 0]), float(h[2, 1]), float(h[2, 2])
        c00 = h11 * h22 - h12 * h21
        c01 = h02 * h21 - h01 * h22
        c02 = h01 * h12 - h02 * h11
        c10 = h12 * h20 - h10 * h22
        c11 = h00 * h22 - h02 * h20
        c12 = h02 * h10 - h00 * h12
        c20 = h10 * h21 - h11 * h20
        c21 = h01 * h20 - h00 * h21
        c22 = h00 * h11 - h01 * h10
        det = h00 * c00 + h01 * c10 + h02 * c20
        if abs(det) < 1e-18:
            inv = np.linalg.inv(h)
        else:
            id_det = 1.0 / det
            inv = np.array(
                [
                    [c00 * id_det, c01 * id_det, c02 * id_det],
                    [c10 * id_det, c11 * id_det, c12 * id_det],
                    [c20 * id_det, c21 * id_det, c22 * id_det],
                ],
                dtype=np.float64,
            )
        self.inverse = inv
        f = float(focal)
        self.focal = f
        cx, cy = float(center[0]), float(center[1])
        inv_f = 1.0 / f
        p00 = (h00 - cx * h20) * inv_f
        p01 = (h01 - cx * h21) * inv_f
        p02 = (h02 - cx * h22) * inv_f
        p10 = (h10 - cy * h20) * inv_f
        p11 = (h11 - cy * h21) * inv_f
        p12 = (h12 - cy * h22) * inv_f
        p20, p21, p22 = h20, h21, h22
        n0 = math.sqrt(p00 * p00 + p10 * p10 + p20 * p20)
        n1 = math.sqrt(p01 * p01 + p11 * p11 + p21 * p21)
        self.scale = 0.5 * (n0 + n1)
        vx = p10 * p21 - p20 * p11
        vy = p20 * p01 - p00 * p21
        vz = p00 * p11 - p10 * p01
        vnorm = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vnorm < 1e-12:
            vx, vy, vz = 0.0, -1.0, 0.0
        else:
            dot_p2 = -(vx * p02 + vy * p12 + vz * p22)
            sgn = 1.0 if dot_p2 > 0.0 else (-1.0 if dot_p2 < 0.0 else 0.0)
            s_v = sgn / vnorm
            vx *= s_v
            vy *= s_v
            vz *= s_v
        self.height = -(vx * p02 + vy * p12 + vz * p22) / (self.scale if self.scale > 1e-9 else 1e-9)
        svx, svy, svz = self.scale * vx, self.scale * vy, self.scale * vz
        up0 = f * svx + cx * svz
        up1 = f * svy + cy * svz
        up2 = svz
        # Ensure +Z moves UP in image coordinates (smaller image y)
        w0 = h20 * 14.325 + h21 * 7.62 + h22
        w1 = w0 + up2
        y0_num = h10 * 14.325 + h11 * 7.62 + h12
        y0 = (y0_num / w0) if abs(w0) >= 1e-9 else 1e6
        y1 = ((y0_num + up1) / w1) if abs(w1) >= 1e-9 else 1e6
        if y1 > y0:
            up0, up1, up2 = -up0, -up1, -up2
        self.up = np.array([up0, up1, up2], dtype=np.float64)
        gs0 = float(inv[0, 0]) * up0 + float(inv[0, 1]) * up1 + float(inv[0, 2]) * up2
        gs1 = float(inv[1, 0]) * up0 + float(inv[1, 1]) * up1 + float(inv[1, 2]) * up2
        gs2 = float(inv[2, 0]) * up0 + float(inv[2, 1]) * up1 + float(inv[2, 2]) * up2
        self.ground_shift = np.array([gs0, gs1, gs2], dtype=np.float64)
        self._h00, self._h01, self._h02 = h00, h01, h02
        self._h10, self._h11, self._h12 = h10, h11, h12
        self._h20, self._h21, self._h22 = h20, h21, h22
        self._up0, self._up1, self._up2 = up0, up1, up2
        self._i00, self._i01, self._i02 = float(inv[0, 0]), float(inv[0, 1]), float(inv[0, 2])
        self._i10, self._i11, self._i12 = float(inv[1, 0]), float(inv[1, 1]), float(inv[1, 2])
        self._i20, self._i21, self._i22 = float(inv[2, 0]), float(inv[2, 1]), float(inv[2, 2])
        self._gs0, self._gs1, self._gs2 = gs0, gs1, gs2

    def project_3d(self, x: float, y: float, z: float) -> np.ndarray:
        """Project 3D court point (x, y, z) in meters -> 2D image pixel (ix, iy)."""
        w = self._h20 * x + self._h21 * y + self._h22 + z * self._up2
        if abs(w) < 1e-9:
            return np.array([1e6, 1e6], dtype=np.float64)
        inv_w = 1.0 / w
        px = (self._h00 * x + self._h01 * y + self._h02 + z * self._up0) * inv_w
        py = (self._h10 * x + self._h11 * y + self._h12 + z * self._up1) * inv_w
        return np.array([px, py], dtype=np.float64)

    def floor_ray(self, ball: BallObs) -> tuple[np.ndarray, np.ndarray]:
        """Back-project pixel (ix, iy) to court ray P(z) = floor + shift * z (meters)."""
        bx = float(ball.pixels[0])
        by = float(ball.pixels[1])
        r0 = self._i00 * bx + self._i01 * by + self._i02
        r1 = self._i10 * bx + self._i11 * by + self._i12
        r2 = self._i20 * bx + self._i21 * by + self._i22
        rw = r2 if abs(r2) >= 1e-9 else 1e-9
        inv_rw = 1.0 / rw
        fl0 = r0 * inv_rw
        fl1 = r1 * inv_rw
        scale_1 = (1.0 + self._gs2) * inv_rw
        sh0 = r0 * scale_1 - self._gs0 - fl0
        sh1 = r1 * scale_1 - self._gs1 - fl1
        return np.array([fl0, fl1], dtype=np.float64), np.array([sh0, sh1], dtype=np.float64)

    def point_at_height(self, ball: BallObs, height_z: float) -> np.ndarray:
        """Evaluate court (X, Y) in meters along ball viewing ray at height Z (meters)."""
        floor, shift = self.floor_ray(ball)
        return floor + shift * float(height_z)

    def match_carrier(
        self,
        ball: BallObs,
        players: Sequence[tuple[Any, ...]],
        prev_xy: np.ndarray | None = None,
        prev_tid: int | None = None,
    ) -> tuple[np.ndarray | None, float | None, int | None]:
        """Anchor ball height Z to an overlapping visible player.

        Inputs:
          ball: BallObs in image pixels
          players: sequence of on-court track tuples (tid, bx, by, bw, bh, fx, fy, cx, cy, ...)
          prev_xy: optional recent ball court position (meters) to break 2D crossing depth-swaps
          prev_tid: optional recent carrier track ID
        Returns:
          (xy_m, z_m, tid) in court meters & track ID, or (None, None, None) if airborne.
        """
        floor, shift = self.floor_ray(ball)
        fl0, fl1 = float(floor[0]), float(floor[1])
        sh0, sh1 = float(shift[0]), float(shift[1])
        ss = sh0 * sh0 + sh1 * sh1 + 1e-9
        inv_ss = 1.0 / ss
        x, y = float(ball.pixels[0]), float(ball.pixels[1])
        has_prev = prev_xy is not None
        px0 = float(prev_xy[0]) if has_prev else 0.0  # type: ignore[index]
        py0 = float(prev_xy[1]) if has_prev else 0.0  # type: ignore[index]
        best_rank = 1e30
        best_base = 0.0
        best_h = 0.0
        best_tid = -1
        found = False
        for q in players:
            tid, bx, by, bw, bh, _fx, fy, cx, cy = q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]
            if not (bx - 0.65 * bw <= x <= bx + 1.65 * bw and by - 0.16 * bh <= y <= fy + 26.0):
                continue
            gx = float(cx)
            gy = float(cy)
            dx = gx - fl0
            dy = gy - fl1
            height = (dx * sh0 + dy * sh1) * inv_ss
            if -0.18 <= height <= 2.40:
                rx = dx - sh0 * height
                ry = dy - sh1 * height
                residual = math.hypot(rx, ry)
                if residual < 0.85:
                    denom_w = 2.5 * bw
                    if denom_w < 1.0:
                        denom_w = 1.0
                    base_err = residual + abs(x - (bx + bw * 0.5)) / denom_w
                    rank_cost = base_err
                    if has_prev:
                        d_prev = math.hypot(gx - px0, gy - py0)
                        rank_cost += 0.22 * (6.0 if d_prev > 6.0 else d_prev)
                    tid_i = int(tid)
                    if prev_tid is not None and tid_i == prev_tid:
                        rank_cost -= 0.18
                    if not found or rank_cost < best_rank:
                        found = True
                        best_rank = rank_cost
                        best_base = base_err
                        best_h = height
                        best_tid = tid_i
        if found:
            z = BASKETBALL_DIAMETER_M * 0.5
            if best_h > z:
                z = 2.40 if best_h > 2.40 else best_h
            return np.array([fl0 + sh0 * z, fl1 + sh1 * z], dtype=np.float64), z, (best_tid if best_base < 0.76 else None)
        return None, None, None
