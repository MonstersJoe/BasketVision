"""4-DOF spherical PTZ camera pose decomposition, fixed-center solver, and sparse Joint BA."""

from __future__ import annotations

import math
from typing import Any, Callable

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csc_matrix

from .court_geometry import DEFAULT_COURT_L, DEFAULT_COURT_W, sanity_check_h


def _rodrigues_single(rvec: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy SO(3) Rodrigues matrix for a 3-vector rvec."""
    rx, ry, rz = float(rvec[0]), float(rvec[1]), float(rvec[2])
    th2 = rx * rx + ry * ry + rz * rz
    if th2 < 1e-16:
        return np.array(
            [[1.0, -rz, ry], [rz, 1.0, -rx], [-ry, rx, 1.0]],
            dtype=np.float64,
        )
    th = math.sqrt(th2)
    inv_th = 1.0 / th
    kx, ky, kz = rx * inv_th, ry * inv_th, rz * inv_th
    c = math.cos(th)
    s = math.sin(th)
    omc = 1.0 - c
    return np.array(
        [
            [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
            [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
            [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
        ],
        dtype=np.float64,
    )


def _rodrigues_batch(rvecs: np.ndarray) -> np.ndarray:
    """Vectorized SO(3) Rodrigues matrices (N, 3) -> (N, 3, 3) in pure NumPy."""
    n = len(rvecs)
    rx = rvecs[:, 0]
    ry = rvecs[:, 1]
    rz = rvecs[:, 2]
    th2 = rx * rx + ry * ry + rz * rz
    small = th2 < 1e-12
    th = np.sqrt(np.where(small, 1.0, th2))
    A = np.where(small, 1.0 - th2 / 6.0, np.sin(th) / th)
    B = np.where(small, 0.5 - th2 / 24.0, (1.0 - np.cos(th)) / np.where(small, 1.0, th2))
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - B * (ry * ry + rz * rz)
    R[:, 0, 1] = B * rx * ry - A * rz
    R[:, 0, 2] = B * rx * rz + A * ry
    R[:, 1, 0] = B * rx * ry + A * rz
    R[:, 1, 1] = 1.0 - B * (rx * rx + rz * rz)
    R[:, 1, 2] = B * ry * rz - A * rx
    R[:, 2, 0] = B * rx * rz - A * ry
    R[:, 2, 1] = B * ry * rz + A * rx
    R[:, 2, 2] = 1.0 - B * (rx * rx + ry * ry)
    return R


def kabsch_so3(
    src_rays: np.ndarray,
    dst_rays: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form optimal proper rotation R in SO(3) minimizing sum w_i ||R @ src_i - dst_i||^2."""
    if weights is not None:
        M = (dst_rays * weights[:, None]).T @ src_rays
    else:
        M = dst_rays.T @ src_rays
    U, _, Vt = np.linalg.svd(M)
    d = float(np.linalg.det(U @ Vt))
    if d < 0.0:
        U[:, 2] *= -1.0
    return U @ Vt


def decompose_h_pose(
    H: np.ndarray,
    f_px: float,
    fw: int,
    fh: int,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Decompose court-to-image homography H at focal f_px (pixels) into (R in SO(3), C_rh in right-handed meters).

    World convention: X in [0, court_l] right, Y in [0, court_w] down-screen, Z_down = -Z_up into floor,
    so camera above floor has C_rh = (C_x, C_y, -C_z) with C_z = -C_rh[2] > 0.
    """
    cx, cy = fw * 0.5, fh * 0.5
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        M = np.linalg.solve(K, H.astype(np.float64))
    except np.linalg.LinAlgError:
        return None, None
    if float((M @ np.array([court_l * 0.5, court_w * 0.5, 1.0], dtype=np.float64))[2]) < 0.0:
        M = -M
    s = 0.5 * (float(np.linalg.norm(M[:, 0])) + float(np.linalg.norm(M[:, 1])))
    if not np.isfinite(s) or s < 1e-12:
        return None, None
    r1, r2, t = M[:, 0] / s, M[:, 1] / s, M[:, 2] / s
    r3 = np.cross(r1, r2)
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, r3]))
    if float(np.linalg.det(U @ Vt)) < 0.0:
        U[:, 2] *= -1.0
    R = U @ Vt
    C_rh = -R.T @ t
    if not np.all(np.isfinite(C_rh)):
        return None, None
    return R, C_rh


def _project_ptz_floor(
    cpts: np.ndarray,
    C_rh: np.ndarray,
    rvec: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project floor points (N, 2) meters through fixed camera center C_rh, rotation rvec, focal f_px."""
    R = _rodrigues_single(rvec)
    X3 = np.column_stack([cpts[:, 0] - C_rh[0], cpts[:, 1] - C_rh[1], np.full(len(cpts), -C_rh[2], dtype=np.float64)])
    pc = X3 @ R.T
    zc = pc[:, 2]
    z_safe = np.where(zc > 1e-3, zc, 1e-3)
    u = cx + f_px * (pc[:, 0] / z_safe)
    v = cy + f_px * (pc[:, 1] / z_safe)
    return np.column_stack([u, v]), zc


def _homography_from_ptz(
    C_rh: np.ndarray,
    rvec: np.ndarray,
    f_px: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Build 3x3 court-to-image floor homography (meters -> pixels) from (C_rh, rvec, f_px)."""
    R, _ = cv2.Rodrigues(rvec)
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    t = -R @ C_rh
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    if abs(H[2, 2]) > 1e-12:
        H /= H[2, 2]
    return H


def estimate_shared_camera_ba(
    clean_anchors: list[dict[str, Any]],
    fw: int,
    fh: int,
    max_ba_anchors: int = 60,
) -> tuple[np.ndarray | None, float]:
    """Estimate shared 3D main-broadcast camera center C_arena_rh (meters, Z_down) via sparse Joint BA.

    Args:
        clean_anchors: List of dicts with keys ('cpts', 'ipts', 'R', 'C_rh', 'f_est', 'fi').
        fw, fh: Video width and height in pixels.
        max_ba_anchors: Maximum stratified anchors fed into sparse `least_squares` (`soft_l1`).

    Returns:
        (C_arena_rh (3,) float64, ba_median_err_px) or (None, inf) if insufficient anchors.
    """
    if len(clean_anchors) < 3:
        return None, float("inf")

    Cs = np.array([a["C_rh"] for a in clean_anchors], dtype=np.float64)
    # Robust spatial mode clustering (immune even if >40% of clip were non-broadcast cameras)
    best_cluster: np.ndarray | list[int] = []
    for i in range(len(Cs)):
        d = np.linalg.norm(Cs - Cs[i], axis=1)
        idx = np.where(d <= 12.0)[0]
        if len(idx) > len(best_cluster):
            best_cluster = idx
    if len(best_cluster) < 3:
        best_cluster = np.arange(len(clean_anchors))

    clustered = [clean_anchors[int(i)] for i in best_cluster]
    clustered.sort(key=lambda a: a["fi"])
    if len(clustered) > max_ba_anchors:
        pick = np.linspace(0, len(clustered) - 1, max_ba_anchors).round().astype(int)
        ba_anc = [clustered[int(i)] for i in pick]
    else:
        ba_anc = clustered

    cx, cy = fw * 0.5, fh * 0.5
    n_anc = len(ba_anc)
    x0 = np.zeros(3 + 4 * n_anc, dtype=np.float64)
    x0[:3] = np.median([a["C_rh"] for a in ba_anc], axis=0)
    total_pts = sum(len(a["cpts"]) for a in ba_anc)

    all_cpts = np.vstack([np.asarray(a["cpts"], dtype=np.float64) for a in ba_anc])
    all_ipts = np.vstack([np.asarray(a["ipts"], dtype=np.float64) for a in ba_anc])
    anc_of_pt = np.empty(total_pts, dtype=np.int64)
    anc_slices: list[tuple[int, int]] = []
    pos = 0
    for i, a in enumerate(ba_anc):
        rv, _ = cv2.Rodrigues(a["R"])
        x0[3 + 4 * i : 3 + 4 * i + 3] = rv.ravel()
        x0[3 + 4 * i + 3] = math.log(np.clip(a["f_est"], 0.45 * fw, 5.5 * fw))
        m_i = len(a["cpts"])
        anc_of_pt[pos : pos + m_i] = i
        anc_slices.append((pos, pos + m_i))
        pos += m_i

    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0], ub[0] = -25.0, 55.0
    lb[1], ub[1] = 15.0, 90.0
    lb[2], ub[2] = -35.0, -2.0
    lb[6::4] = math.log(0.45 * fw)
    ub[6::4] = math.log(5.5 * fw)
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    n_rows = 2 * total_pts
    n_cols = 3 + 4 * n_anc
    row_u = np.arange(0, n_rows, 2, dtype=np.int64)
    row_v = row_u + 1
    c_rows = np.concatenate([
        np.arange(n_rows, dtype=np.int64),
        np.arange(n_rows, dtype=np.int64),
        np.arange(n_rows, dtype=np.int64),
    ])
    c_cols = np.concatenate([
        np.zeros(n_rows, dtype=np.int64),
        np.ones(n_rows, dtype=np.int64),
        np.full(n_rows, 2, dtype=np.int64),
    ])
    anc_col_base = 3 + 4 * anc_of_pt
    r_rows_all = np.concatenate([
        c_rows,
        row_u, row_v,
        row_u, row_v,
        row_u, row_v,
        row_u, row_v,
    ])
    r_cols_all = np.concatenate([
        c_cols,
        anc_col_base, anc_col_base,
        anc_col_base + 1, anc_col_base + 1,
        anc_col_base + 2, anc_col_base + 2,
        anc_col_base + 3, anc_col_base + 3,
    ])

    def ba_res(p: np.ndarray) -> np.ndarray:
        C = p[:3]
        p_anc = p[3:].reshape(n_anc, 4)
        R_all = _rodrigues_batch(p_anc[:, :3])
        f_all = np.exp(p_anc[:, 3])
        R_pt = R_all[anc_of_pt]
        f_pt = f_all[anc_of_pt]
        dx = all_cpts[:, 0] - C[0]
        dy = all_cpts[:, 1] - C[1]
        dz = -C[2]
        pcx = R_pt[:, 0, 0] * dx + R_pt[:, 0, 1] * dy + R_pt[:, 0, 2] * dz
        pcy = R_pt[:, 1, 0] * dx + R_pt[:, 1, 1] * dy + R_pt[:, 1, 2] * dz
        pcz = R_pt[:, 2, 0] * dx + R_pt[:, 2, 1] * dy + R_pt[:, 2, 2] * dz
        z_safe = np.where(pcz > 1e-3, pcz, 1e-3)
        inv_z = 1.0 / z_safe
        du = (cx + f_pt * (pcx * inv_z)) - all_ipts[:, 0]
        dv = (cy + f_pt * (pcy * inv_z)) - all_ipts[:, 1]
        if np.any(pcz <= 0.2):
            for s_i, e_i in anc_slices:
                if np.any(pcz[s_i:e_i] <= 0.2):
                    du[s_i:e_i] += 200.0
                    dv[s_i:e_i] += 200.0
        out = np.empty(n_rows, dtype=np.float64)
        out[0::2] = du
        out[1::2] = dv
        return out

    def ba_jac(p: np.ndarray) -> csc_matrix:
        C = p[:3]
        p_anc = p[3:].reshape(n_anc, 4)
        rvecs = p_anc[:, :3]
        R_all = _rodrigues_batch(rvecs)
        f_all = np.exp(p_anc[:, 3])

        rx, ry, rz = rvecs[:, 0], rvecs[:, 1], rvecs[:, 2]
        th2 = rx * rx + ry * ry + rz * rz
        small = th2 < 1e-10
        th = np.sqrt(np.where(small, 1.0, th2))
        c1 = np.where(small, 0.5 - th2 / 24.0, (1.0 - np.cos(th)) / np.where(small, 1.0, th2))
        c2 = np.where(small, 1.0 / 6.0 - th2 / 120.0, (th - np.sin(th)) / np.where(small, 1.0, th2 * th))
        Jl = np.empty((n_anc, 3, 3), dtype=np.float64)
        Jl[:, 0, 0] = 1.0 - c2 * (ry * ry + rz * rz)
        Jl[:, 0, 1] = c2 * rx * ry - c1 * rz
        Jl[:, 0, 2] = c2 * rx * rz + c1 * ry
        Jl[:, 1, 0] = c2 * rx * ry + c1 * rz
        Jl[:, 1, 1] = 1.0 - c2 * (rx * rx + rz * rz)
        Jl[:, 1, 2] = c2 * ry * rz - c1 * rx
        Jl[:, 2, 0] = c2 * rx * rz - c1 * ry
        Jl[:, 2, 1] = c2 * ry * rz + c1 * rx
        Jl[:, 2, 2] = 1.0 - c2 * (rx * rx + ry * ry)

        R_pt = R_all[anc_of_pt]
        Jl_pt = Jl[anc_of_pt]
        f_pt = f_all[anc_of_pt]

        dx = all_cpts[:, 0] - C[0]
        dy = all_cpts[:, 1] - C[1]
        dz = -C[2]
        pcx = R_pt[:, 0, 0] * dx + R_pt[:, 0, 1] * dy + R_pt[:, 0, 2] * dz
        pcy = R_pt[:, 1, 0] * dx + R_pt[:, 1, 1] * dy + R_pt[:, 1, 2] * dz
        pcz = R_pt[:, 2, 0] * dx + R_pt[:, 2, 1] * dy + R_pt[:, 2, 2] * dz
        z_ok = pcz > 1e-3
        z_safe = np.where(z_ok, pcz, 1e-3)
        inv_z = 1.0 / z_safe
        f_iz = f_pt * inv_z
        du_dz = np.where(z_ok, -f_iz * (pcx * inv_z), 0.0)
        dv_dz = np.where(z_ok, -f_iz * (pcy * inv_z), 0.0)

        du_dC = -(f_iz[:, None] * R_pt[:, 0, :] + du_dz[:, None] * R_pt[:, 2, :])
        dv_dC = -(f_iz[:, None] * R_pt[:, 1, :] + dv_dz[:, None] * R_pt[:, 2, :])

        gu0 = du_dz * pcy
        gu1 = f_iz * pcz - du_dz * pcx
        gu2 = -f_iz * pcy
        gv0 = -f_iz * pcz + dv_dz * pcy
        gv1 = -dv_dz * pcx
        gv2 = f_iz * pcx

        du_dr0 = gu0 * Jl_pt[:, 0, 0] + gu1 * Jl_pt[:, 1, 0] + gu2 * Jl_pt[:, 2, 0]
        du_dr1 = gu0 * Jl_pt[:, 0, 1] + gu1 * Jl_pt[:, 1, 1] + gu2 * Jl_pt[:, 2, 1]
        du_dr2 = gu0 * Jl_pt[:, 0, 2] + gu1 * Jl_pt[:, 1, 2] + gu2 * Jl_pt[:, 2, 2]
        dv_dr0 = gv0 * Jl_pt[:, 0, 0] + gv1 * Jl_pt[:, 1, 0] + gv2 * Jl_pt[:, 2, 0]
        dv_dr1 = gv0 * Jl_pt[:, 0, 1] + gv1 * Jl_pt[:, 1, 1] + gv2 * Jl_pt[:, 2, 1]
        dv_dr2 = gv0 * Jl_pt[:, 0, 2] + gv1 * Jl_pt[:, 1, 2] + gv2 * Jl_pt[:, 2, 2]

        du_dlf = f_iz * pcx
        dv_dlf = f_iz * pcy

        c0_v = np.empty(n_rows, dtype=np.float64); c0_v[0::2] = du_dC[:, 0]; c0_v[1::2] = dv_dC[:, 0]
        c1_v = np.empty(n_rows, dtype=np.float64); c1_v[0::2] = du_dC[:, 1]; c1_v[1::2] = dv_dC[:, 1]
        c2_v = np.empty(n_rows, dtype=np.float64); c2_v[0::2] = du_dC[:, 2]; c2_v[1::2] = dv_dC[:, 2]
        data = np.concatenate([
            c0_v, c1_v, c2_v,
            du_dr0, dv_dr0,
            du_dr1, dv_dr1,
            du_dr2, dv_dr2,
            du_dlf, dv_dlf,
        ])
        return csc_matrix((data, (r_rows_all, r_cols_all)), shape=(n_rows, n_cols))

    sol = least_squares(
        ba_res, x0, jac=ba_jac, bounds=(lb, ub),
        method="trf", loss="soft_l1", f_scale=2.5, max_nfev=120,
    )
    C_arena_rh = sol.x[:3].copy()
    err_2d = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    return C_arena_rh, float(np.median(err_2d))


def solve_ptz_fixed_c(
    cpts: np.ndarray,
    ipts: np.ndarray,
    probs: np.ndarray,
    C_rh: np.ndarray | None,
    fw: int,
    fh: int,
    court_l: float = DEFAULT_COURT_L,
    court_w: float = DEFAULT_COURT_W,
) -> dict[str, Any] | None:
    """Solve 4-DOF PTZ (rvec, focal) with fixed 3D camera center C_rh (meters, Z_down).

    Uses an 8-point coarse focal grid + optional 3-point Kabsch seeding followed by all-point
    `soft_l1` nonlinear refinement (letting focal length converge freely on narrow views) and
    guarded inlier refit.

    Returns:
        dict with keys ('H', 'f_px', 'all_med_err', 'n_inl', 'n_tot', 'rms_inl', 'is_valid_main') or None.
    """
    m = len(cpts)
    if m < 4 or C_rh is None:
        return None
    cx, cy = fw * 0.5, fh * 0.5
    cpts64 = cpts.astype(np.float64)
    ipts64 = ipts.astype(np.float64)
    w64 = np.maximum(probs.astype(np.float64), 0.1)

    X3 = np.column_stack([cpts64[:, 0] - C_rh[0], cpts64[:, 1] - C_rh[1], np.full(m, -C_rh[2], dtype=np.float64)])
    d_rays = X3 / np.maximum(np.linalg.norm(X3, axis=1, keepdims=True), 1e-9)

    f_grid = (0.70 * fw, 0.95 * fw, 1.25 * fw, 1.65 * fw, 2.15 * fw, 2.75 * fw, 3.45 * fw, 4.30 * fw)
    best_seed: tuple[tuple[int, float], np.ndarray, float] | None = None
    scored_f: list[tuple[tuple[int, float], float, np.ndarray]] = []

    def eval_seed(R_cand: np.ndarray, f_cand: float) -> tuple[tuple[int, float], np.ndarray, float]:
        pc = X3 @ R_cand.T
        zc = pc[:, 2]
        if np.any(zc <= 0.2):
            return (-1, -1e9), R_cand, f_cand
        inv_z = 1.0 / zc
        du = (cx + f_cand * (pc[:, 0] * inv_z)) - ipts64[:, 0]
        dv = (cy + f_cand * (pc[:, 1] * inv_z)) - ipts64[:, 1]
        errs = np.hypot(du, dv)
        n_in = int(np.count_nonzero(errs <= 20.0))
        med = float(np.median(errs))
        return (n_in, -med), R_cand, f_cand

    for f_try in f_grid:
        q = np.column_stack([(ipts64[:, 0] - cx) / f_try, (ipts64[:, 1] - cy) / f_try, np.ones(m, dtype=np.float64)])
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        R_all = kabsch_so3(d_rays, q, w64)
        sc, R_best_c, ft = eval_seed(R_all, f_try)
        scored_f.append((sc, f_try, q))
        if best_seed is None or sc > best_seed[0]:
            best_seed = (sc, R_best_c, ft)

    # Try compact 3-point triplets only at top-3 focal lengths if all-point Kabsch did not lock >=60%
    if best_seed is None or best_seed[0][0] < max(4, int(0.60 * m)):
        scored_f.sort(key=lambda item: item[0], reverse=True)
        order = np.argsort(-w64)
        top_k = order[:min(m, 8)]
        triplets: list[tuple[int, int, int]] = []
        nk = len(top_k)
        for a in range(nk):
            for b in range(a + 1, nk):
                for c in range(b + 1, nk):
                    triplets.append((int(top_k[a]), int(top_k[b]), int(top_k[c])))
        if len(triplets) > 14:
            step = len(triplets) / 14.0
            triplets = [triplets[int(i * step)] for i in range(14)]
        for _, f_try, q in scored_f[:3]:
            for tri in triplets:
                idx = list(tri)
                R_t = kabsch_so3(d_rays[idx], q[idx])
                sc, R_best_c, ft = eval_seed(R_t, f_try)
                if best_seed is None or sc > best_seed[0]:
                    best_seed = (sc, R_best_c, ft)

    if best_seed is None:
        return None
    _, R0_best, f0 = best_seed
    r0_vec, _ = cv2.Rodrigues(R0_best)
    r0 = r0_vec.ravel()
    log_f_min, log_f_max = math.log(0.45 * fw), math.log(5.5 * fw)
    x0 = np.array([r0[0], r0[1], r0[2], np.clip(math.log(f0), log_f_min + 1e-4, log_f_max - 1e-4)], dtype=np.float64)

    def make_res_and_jac(sel_X3: np.ndarray, sel_i: np.ndarray) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
        n_s = len(sel_X3)
        sx0, sy0 = sel_i[:, 0], sel_i[:, 1]

        def res_fn(p: np.ndarray) -> np.ndarray:
            f = math.exp(p[3])
            R = _rodrigues_single(p[:3])
            pc = sel_X3 @ R.T
            zc = pc[:, 2]
            z_safe = np.where(zc > 1e-3, zc, 1e-3)
            inv_z = 1.0 / z_safe
            out = np.empty(2 * n_s, dtype=np.float64)
            out[0::2] = (cx + f * (pc[:, 0] * inv_z)) - sx0
            out[1::2] = (cy + f * (pc[:, 1] * inv_z)) - sy0
            if np.any(zc <= 0.2):
                out += 300.0
            return out

        def jac_fn(p: np.ndarray) -> np.ndarray:
            rx, ry, rz = float(p[0]), float(p[1]), float(p[2])
            f = math.exp(p[3])
            R = _rodrigues_single(p[:3])
            pc = sel_X3 @ R.T
            pcx, pcy, pcz = pc[:, 0], pc[:, 1], pc[:, 2]
            z_ok = pcz > 1e-3
            z_safe = np.where(z_ok, pcz, 1e-3)
            inv_z = 1.0 / z_safe
            f_iz = f * inv_z
            du_dz = np.where(z_ok, -f_iz * (pcx * inv_z), 0.0)
            dv_dz = np.where(z_ok, -f_iz * (pcy * inv_z), 0.0)

            th2 = rx * rx + ry * ry + rz * rz
            if th2 < 1e-10:
                c1 = 0.5 - th2 / 24.0
                c2 = 1.0 / 6.0 - th2 / 120.0
            else:
                th = math.sqrt(th2)
                c1 = (1.0 - math.cos(th)) / th2
                c2 = (th - math.sin(th)) / (th2 * th)
            Jl = np.array([
                [1.0 - c2 * (ry * ry + rz * rz), c2 * rx * ry - c1 * rz, c2 * rx * rz + c1 * ry],
                [c2 * rx * ry + c1 * rz, 1.0 - c2 * (rx * rx + rz * rz), c2 * ry * rz - c1 * rx],
                [c2 * rx * rz - c1 * ry, c2 * ry * rz + c1 * rx, 1.0 - c2 * (rx * rx + ry * ry)],
            ], dtype=np.float64)

            gu = np.column_stack([du_dz * pcy, f_iz * pcz - du_dz * pcx, -f_iz * pcy]) @ Jl
            gv = np.column_stack([-f_iz * pcz + dv_dz * pcy, -dv_dz * pcx, f_iz * pcx]) @ Jl
            J = np.empty((2 * n_s, 4), dtype=np.float64)
            J[0::2, :3] = gu
            J[1::2, :3] = gv
            J[0::2, 3] = f_iz * pcx
            J[1::2, 3] = f_iz * pcy
            return J

        return res_fn, jac_fn

    res_all, jac_all = make_res_and_jac(X3, ipts64)
    sol = least_squares(
        res_all,
        x0,
        jac=jac_all,
        bounds=([-np.inf, -np.inf, -np.inf, log_f_min], [np.inf, np.inf, np.inf, log_f_max]),
        method="trf", loss="soft_l1", f_scale=4.0, max_nfev=45,
    )
    rv_opt = sol.x[:3]
    f_opt = math.exp(sol.x[3])
    pred_all, zc_all = _project_ptz_floor(cpts64, C_rh, rv_opt, f_opt, cx, cy)
    errs_all = np.where(zc_all > 0.2, np.linalg.norm(pred_all - ipts64, axis=1), 1e4)

    # Guarded clean inlier refit only when a clear majority of points are tight inliers
    inl = (errs_all <= 12.0) & (zc_all > 0.5)
    n_inl = int(np.sum(inl))
    if n_inl >= max(4, int(0.55 * m)):
        res_in, jac_in = make_res_and_jac(X3[inl], ipts64[inl])
        sol2 = least_squares(
            res_in,
            sol.x,
            jac=jac_in,
            bounds=([-np.inf, -np.inf, -np.inf, log_f_min], [np.inf, np.inf, np.inf, log_f_max]),
            method="trf", loss="linear", max_nfev=25,
        )
        rv2 = sol2.x[:3]
        f2 = math.exp(sol2.x[3])
        pred2, zc2 = _project_ptz_floor(cpts64, C_rh, rv2, f2, cx, cy)
        errs2 = np.where(zc2 > 0.2, np.linalg.norm(pred2 - ipts64, axis=1), 1e4)
        if float(np.median(errs2)) <= float(np.median(errs_all)) + 1.5:
            rv_opt, f_opt, errs_all, zc_all = rv2, f2, errs2, zc2
            inl = (errs_all <= 12.0) & (zc_all > 0.5)
            n_inl = int(np.sum(inl))

    all_med_err = float(np.median(errs_all))
    rms_inl = float(np.sqrt(np.mean(errs_all[inl] ** 2))) if n_inl >= 4 else float(all_med_err)
    H_ptz = _homography_from_ptz(C_rh, rv_opt, f_opt, cx, cy)
    ok_h = sanity_check_h(H_ptz, fw, fh, court_l=court_l, court_w=court_w)
    is_valid_main = bool(
        ok_h
        and all_med_err <= 25.0
        and n_inl >= 4
        and (n_inl / float(m)) >= 0.45
        and rms_inl <= 10.0
    )
    return {
        "H": H_ptz,
        "f_px": float(f_opt),
        "all_med_err": all_med_err,
        "n_inl": n_inl,
        "n_tot": m,
        "rms_inl": rms_inl,
        "is_valid_main": is_valid_main,
    }
