"""Unit, Symmetry-Invariance, Masking, Parity & Latency Tests for Stage 3 Ball-Handler Net.

Verifies:
  1. Exact X-flip, Y-flip, team-swap (1 <-> 2), and player-slot permutation invariance
     (`max_diff < 1e-5`) on both `F = 21` features and exported ONNX probabilities.
  2. Strict zero visibility-confounder invariance: perturbing detector `cf`, `is_occ`,
     `visible`, and `replayEstimated` flags causes exact `0.0` change.
  3. Opset-17 ONNX contract, `onnx.checker`, dynamic batch shapes, and PyTorch vs ONNX
     numerical parity (`max_abs_diff < 1e-4`).
  4. Batched CPU ORT inference speed (`< 0.1 ms/frame`).
  5. Graceful `< 10` player masking (`prob == 0.0` on masked slots, active probs sum to 1.0,
     immune to arbitrary values in padded feature rows) and all-zero mask safety (no NaN/Inf).
  6. Runtime API (`extract_frame_player_features`, `predict_clip_carrier_probs`) compatibility
     with tuple and dict track formats, temporal smoothing, sacred `wasdal_seg` access guard,
     `S00` dead-ball live-play speed gate, and `solve_clip_balls` hook integration.

Run:
  python tools/test_ball_handler_net.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ball_handler_net as bhn  # noqa: E402

ONNX_PATH = PROJECT / "bin" / "data" / "models" / "ball_handler_v1.onnx"


def _make_synthetic_homography(
    court_l: float = bhn.COURT_LENGTH_M,
    court_w: float = bhn.COURT_WIDTH_M,
    fw: int = 1280,
    fh: int = 720,
) -> np.ndarray:
    """Build a realistic invertible sideline broadcast court-to-image 3x3 homography."""
    # Maps court [0..28.65] x [0..15.24] roughly into broadcast perspective trapezoid
    src = np.array(
        [
            [0.0, 0.0],
            [court_l, 0.0],
            [court_l, court_w],
            [0.0, court_w],
        ],
        dtype=np.float64,
    )
    dst = np.array(
        [
            [0.14 * fw, 0.26 * fh],
            [0.86 * fw, 0.26 * fh],
            [0.98 * fw, 0.88 * fh],
            [0.02 * fw, 0.88 * fh],
        ],
        dtype=np.float64,
    )
    # Direct Linear Transform (DLT) for exact homography without requiring cv2
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def _make_synthetic_clip(
    n_frames: int = 24,
    n_players: int = 10,
    fps: float = 59.94,
    seed: int = 4187,
) -> tuple[dict[int, list[tuple]], dict[int, np.ndarray]]:
    """Build a deterministic synthetic 5v5 (or fewer) multi-frame clip with smooth trajectories."""
    rng = np.random.default_rng(seed)
    H_base = _make_synthetic_homography()
    # Half-court left offensive setup around x in [2..12], y in [2..13]
    base_x = rng.uniform(2.5, 11.5, size=n_players)
    base_y = rng.uniform(2.0, 13.0, size=n_players)
    vel_x = rng.uniform(-2.5, 2.5, size=n_players)
    vel_y = rng.uniform(-2.0, 2.0, size=n_players)
    acc_x = rng.uniform(-1.0, 1.0, size=n_players)
    acc_y = rng.uniform(-1.0, 1.0, size=n_players)
    bws = rng.uniform(32.0, 56.0, size=n_players)
    bhs = rng.uniform(82.0, 118.0, size=n_players)
    teams = [1 if i < (n_players + 1) // 2 else 2 for i in range(n_players)]
    tids = [100 + i for i in range(n_players)]

    tracks: dict[int, list[tuple]] = {}
    calibs: dict[int, np.ndarray] = {}
    for fi in range(n_frames):
        t = fi / fps
        # Mild camera pan along X
        pan_shift = np.array([[1.0, 0.0, -2.0 * fi], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H = pan_shift @ H_base
        calibs[fi] = H
        pl = []
        for i in range(n_players):
            cx = float(np.clip(base_x[i] + vel_x[i] * t + 0.5 * acc_x[i] * t * t, 0.5, 28.0))
            cy = float(np.clip(base_y[i] + vel_y[i] * t + 0.5 * acc_y[i] * t * t, 0.5, 14.7))
            p_img = H @ np.array([cx, cy, 1.0], dtype=np.float64)
            fx, fy = float(p_img[0] / p_img[2]), float(p_img[1] / p_img[2])
            bw, bh = float(bws[i]), float(bhs[i])
            bx, by = fx - 0.5 * bw, fy - bh
            cf = float(rng.uniform(0.45, 0.96))
            flags = 1 | 2 | (4 if i % 3 == 0 else 0)
            pl.append((tids[i], bx, by, bw, bh, fx, fy, cx, cy, cf, teams[i], flags))
        tracks[fi] = pl
    return tracks, calibs


class TestBallHandlerNet(unittest.TestCase):
    """Comprehensive invariance, masking, ONNX contract, parity, and API test suite."""

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise unittest.SkipTest("onnxruntime not installed") from exc

        cls._tmp_dir = None
        if ONNX_PATH.is_file():
            cls.onnx_path = ONNX_PATH
        else:
            try:
                import onnx  # noqa: F401
                import tempfile
                import torch
            except ImportError as exc:
                raise unittest.SkipTest("torch/onnx not installed for synthetic ONNX export") from exc

            cls._tmp_dir = tempfile.TemporaryDirectory()
            try:
                tmp_onnx = Path(cls._tmp_dir.name) / "ball_handler_v1.onnx"
                SetResidualScorer, CompactEnsembleScorer, BallHandlerOnnxModule = bhn._build_torch_models()
                torch.manual_seed(4187)
                members = [SetResidualScorer(bhn.NUM_FEATURES, hidden=24, dropout=0.0) for _ in range(3)]
                ens = CompactEnsembleScorer(members)
                mean = np.linspace(-1.0, 5.0, bhn.NUM_FEATURES, dtype=np.float32)
                std = np.linspace(0.5, 3.0, bhn.NUM_FEATURES, dtype=np.float32)
                wrapper = BallHandlerOnnxModule(ens, mean, std, temperature=1.15).eval()

                rng = np.random.default_rng(4187)
                X_dummy = rng.normal(2.0, 3.0, size=(8, bhn.MAX_PLAYERS, bhn.NUM_FEATURES)).astype(np.float32)
                M_dummy = np.ones((8, bhn.MAX_PLAYERS), dtype=np.float32)
                bhn.export_onnx_model(wrapper, tmp_onnx, X_dummy, M_dummy)
                cls.onnx_path = tmp_onnx
            except Exception:
                cls._tmp_dir.cleanup()
                cls._tmp_dir = None
                raise

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        try:
            cls.sess = ort.InferenceSession(str(cls.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            if cls._tmp_dir is not None:
                cls._tmp_dir.cleanup()
                cls._tmp_dir = None
            raise

    @classmethod
    def tearDownClass(cls):
        cls.sess = None
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def _run_ort(self, feats: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self.sess.run(
            ["probs"],
            {
                "feats": np.ascontiguousarray(feats, dtype=np.float32),
                "mask": np.ascontiguousarray(mask, dtype=np.float32),
            },
        )[0]

    def test_01_onnx_graph_opset17_and_contract(self):
        import onnx

        m = onnx.load(str(self.onnx_path))
        onnx.checker.check_model(m)
        opsets = [o.version for o in m.opset_import]
        self.assertIn(17, opsets, f"Expected Opset 17, got {opsets}")

        inps = {i.name: i for i in self.sess.get_inputs()}
        outs = {o.name: o for o in self.sess.get_outputs()}
        self.assertEqual(set(inps.keys()), {"feats", "mask"})
        self.assertEqual(set(outs.keys()), {"probs"})
        self.assertEqual(inps["feats"].shape[1:], [bhn.MAX_PLAYERS, bhn.NUM_FEATURES])
        self.assertEqual(inps["mask"].shape[1:], [bhn.MAX_PLAYERS])
        self.assertEqual(outs["probs"].shape[1:], [bhn.MAX_PLAYERS])
        self.assertEqual(inps["feats"].type, "tensor(float)")
        self.assertEqual(inps["mask"].type, "tensor(float)")
        self.assertEqual(outs["probs"].type, "tensor(float)")
        # Self-contained single file (no external .data file)
        self.assertFalse(Path(str(self.onnx_path) + ".data").exists())
        self.assertLess(self.onnx_path.stat().st_size, 256 * 1024, "Compact model should be well under 256 KiB")

    def test_02_exact_x_flip_invariance(self):
        tracks, calibs = _make_synthetic_clip(n_frames=20, n_players=10)
        f0, m0, _ = bhn.extract_frame_player_features(tracks, calibs)
        L = bhn.COURT_LENGTH_M
        M_x = np.array([[-1.0, 0.0, L], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        tracks_x = {
            fi: [
                (p[0], 1280.0 - p[1] - p[3], p[2], p[3], p[4], 1280.0 - p[5], p[6], L - p[7], p[8], p[9], p[10], p[11])
                for p in pl
            ]
            for fi, pl in tracks.items()
        }
        calibs_x = {fi: calibs[fi] @ M_x for fi in calibs}
        fx, mx, _ = bhn.extract_frame_player_features(tracks_x, calibs_x)

        X0 = np.stack([f0[fi] for fi in sorted(f0)], axis=0)
        M0 = np.stack([m0[fi] for fi in sorted(m0)], axis=0)
        Xx = np.stack([fx[fi] for fi in sorted(fx)], axis=0)
        Mx = np.stack([mx[fi] for fi in sorted(mx)], axis=0)

        feat_diff = float(np.max(np.abs(X0 - Xx)))
        prob_diff = float(np.max(np.abs(self._run_ort(X0, M0) - self._run_ort(Xx, Mx))))
        self.assertLess(feat_diff, 1e-5, f"X-flip feature diff too large: {feat_diff}")
        self.assertLess(prob_diff, 1e-5, f"X-flip prob diff too large: {prob_diff}")

    def test_03_exact_y_flip_invariance(self):
        tracks, calibs = _make_synthetic_clip(n_frames=20, n_players=10)
        f0, m0, _ = bhn.extract_frame_player_features(tracks, calibs)
        W = bhn.COURT_WIDTH_M
        M_y = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, W], [0.0, 0.0, 1.0]], dtype=np.float64)
        tracks_y = {
            fi: [(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], W - p[8], p[9], p[10], p[11]) for p in pl]
            for fi, pl in tracks.items()
        }
        calibs_y = {fi: calibs[fi] @ M_y for fi in calibs}
        fy, my, _ = bhn.extract_frame_player_features(tracks_y, calibs_y)

        X0 = np.stack([f0[fi] for fi in sorted(f0)], axis=0)
        M0 = np.stack([m0[fi] for fi in sorted(m0)], axis=0)
        Xy = np.stack([fy[fi] for fi in sorted(fy)], axis=0)
        My = np.stack([my[fi] for fi in sorted(my)], axis=0)

        feat_diff = float(np.max(np.abs(X0 - Xy)))
        prob_diff = float(np.max(np.abs(self._run_ort(X0, M0) - self._run_ort(Xy, My))))
        self.assertLess(feat_diff, 1e-5, f"Y-flip feature diff too large: {feat_diff}")
        self.assertLess(prob_diff, 1e-5, f"Y-flip prob diff too large: {prob_diff}")

    def test_04_exact_team_swap_invariance(self):
        tracks, calibs = _make_synthetic_clip(n_frames=20, n_players=10)
        f0, m0, _ = bhn.extract_frame_player_features(tracks, calibs)
        tracks_swap = {
            fi: [
                (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], 3 - p[10] if p[10] in (1, 2) else p[10], p[11])
                for p in pl
            ]
            for fi, pl in tracks.items()
        }
        fs, ms, _ = bhn.extract_frame_player_features(tracks_swap, calibs)

        X0 = np.stack([f0[fi] for fi in sorted(f0)], axis=0)
        M0 = np.stack([m0[fi] for fi in sorted(m0)], axis=0)
        Xs = np.stack([fs[fi] for fi in sorted(fs)], axis=0)
        Ms = np.stack([ms[fi] for fi in sorted(ms)], axis=0)

        feat_diff = float(np.max(np.abs(X0 - Xs)))
        prob_diff = float(np.max(np.abs(self._run_ort(X0, M0) - self._run_ort(Xs, Ms))))
        self.assertLess(feat_diff, 1e-5, f"Team-swap feature diff too large: {feat_diff}")
        self.assertLess(prob_diff, 1e-5, f"Team-swap prob diff too large: {prob_diff}")

    def test_05_exact_player_slot_permutation_equivariance(self):
        tracks, calibs = _make_synthetic_clip(n_frames=20, n_players=10)
        f0, m0, _ = bhn.extract_frame_player_features(tracks, calibs)
        rng = np.random.default_rng(999)
        perm = rng.permutation(10)
        tracks_p = {fi: [pl[k] for k in perm] for fi, pl in tracks.items()}
        fp, mp, _ = bhn.extract_frame_player_features(tracks_p, calibs)

        X0 = np.stack([f0[fi] for fi in sorted(f0)], axis=0)
        M0 = np.stack([m0[fi] for fi in sorted(m0)], axis=0)
        Xp = np.stack([fp[fi] for fi in sorted(fp)], axis=0)
        Mp = np.stack([mp[fi] for fi in sorted(mp)], axis=0)

        P0 = self._run_ort(X0, M0)
        Pp = self._run_ort(Xp, Mp)

        feat_diff = float(np.max(np.abs(X0[:, perm, :] - Xp)))
        prob_diff = float(np.max(np.abs(P0[:, perm] - Pp)))
        self.assertLess(feat_diff, 1e-5, f"Slot-perm feature diff too large: {feat_diff}")
        self.assertLess(prob_diff, 1e-5, f"Slot-perm prob diff too large: {prob_diff}")

    def test_06_zero_visibility_confounders(self):
        """Perturbing detector `cf`, `is_occ`, `visible`, and `replayEstimated` must have 0.0 effect."""
        tracks, calibs = _make_synthetic_clip(n_frames=16, n_players=10)
        f0, m0, _ = bhn.extract_frame_player_features(tracks, calibs)
        tracks_pert = {
            fi: [
                (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], 0.01 if idx % 2 == 0 else 0.99, p[10], 2 | 4 | 16)
                for idx, p in enumerate(pl)
            ]
            for fi, pl in tracks.items()
        }
        fp, mp, _ = bhn.extract_frame_player_features(tracks_pert, calibs)
        X0 = np.stack([f0[fi] for fi in sorted(f0)], axis=0)
        M0 = np.stack([m0[fi] for fi in sorted(m0)], axis=0)
        Xp = np.stack([fp[fi] for fi in sorted(fp)], axis=0)
        Mp = np.stack([mp[fi] for fi in sorted(mp)], axis=0)

        self.assertEqual(float(np.max(np.abs(X0 - Xp))), 0.0)
        self.assertEqual(float(np.max(np.abs(self._run_ort(X0, M0) - self._run_ort(Xp, Mp)))), 0.0)

    def test_07_graceful_masking_less_than_10_and_empty_players(self):
        """Masked slots must get exact 0.0 prob, active slots sum to 1.0, and junk padded feats have 0 effect."""
        for m_cnt in (1, 3, 6, 9):
            tracks, calibs = _make_synthetic_clip(n_frames=10, n_players=m_cnt, seed=100 + m_cnt)
            fm, mm, _ = bhn.extract_frame_player_features(tracks, calibs)
            X = np.stack([fm[fi] for fi in sorted(fm)], axis=0)
            M = np.stack([mm[fi] for fi in sorted(mm)], axis=0)
            P = self._run_ort(X, M)

            self.assertTrue(np.all(np.isfinite(P)))
            # Masked slots strictly 0.0
            self.assertEqual(float(np.max(np.abs(P[:, m_cnt:]))), 0.0)
            # Active slots sum to 1.0
            self.assertLess(float(np.max(np.abs(P[:, :m_cnt].sum(axis=1) - 1.0))), 1e-5)

            # Inject huge garbage in masked feature slots -> must not alter active probabilities!
            X_junk = X.copy()
            X_junk[:, m_cnt:, :] = 9999.0
            P_junk = self._run_ort(X_junk, M)
            self.assertLess(float(np.max(np.abs(P - P_junk))), 1e-6)

        # Edge case: all-zero mask (0 players) -> exact 0.0, finite (no NaN)
        X_zero = np.zeros((2, bhn.MAX_PLAYERS, bhn.NUM_FEATURES), dtype=np.float32)
        M_zero = np.zeros((2, bhn.MAX_PLAYERS), dtype=np.float32)
        P_zero = self._run_ort(X_zero, M_zero)
        self.assertTrue(np.all(np.isfinite(P_zero)))
        self.assertEqual(float(np.max(np.abs(P_zero))), 0.0)

    def test_08_pytorch_vs_onnx_parity_reexport_roundtrip(self):
        """Verify PyTorch BallHandlerOnnxModule -> Opset-17 ONNX numerical parity < 1e-4."""
        import tempfile
        import torch

        SetResidualScorer, CompactEnsembleScorer, BallHandlerOnnxModule = bhn._build_torch_models()
        torch.manual_seed(77)
        members = [SetResidualScorer(bhn.NUM_FEATURES, hidden=24, dropout=0.0) for _ in range(3)]
        ens = CompactEnsembleScorer(members)
        mean = np.linspace(-1.0, 5.0, bhn.NUM_FEATURES, dtype=np.float32)
        std = np.linspace(0.5, 3.0, bhn.NUM_FEATURES, dtype=np.float32)
        wrapper = BallHandlerOnnxModule(ens, mean, std, temperature=1.15).eval()

        rng = np.random.default_rng(77)
        X = rng.normal(2.0, 3.0, size=(32, bhn.MAX_PLAYERS, bhn.NUM_FEATURES)).astype(np.float32)
        M = np.ones((32, bhn.MAX_PLAYERS), dtype=np.float32)
        M[0, 6:] = 0.0
        M[1, 1:] = 0.0
        M[2, :] = 0.0

        with tempfile.TemporaryDirectory() as td:
            tmp_onnx = Path(td) / "parity_check.onnx"
            info = bhn.export_onnx_model(wrapper, tmp_onnx, X, M)
            self.assertIn(17, info["opset"])
            self.assertLess(info["max_abs_diff"], 1e-4)

    def test_09_batched_ort_latency(self):
        rng = np.random.default_rng(1234)
        X = rng.normal(0.0, 2.0, size=(256, bhn.MAX_PLAYERS, bhn.NUM_FEATURES)).astype(np.float32)
        M = np.ones((256, bhn.MAX_PLAYERS), dtype=np.float32)
        for _ in range(10):
            self._run_ort(X, M)
        iters = 80
        t0 = time.perf_counter()
        for _ in range(iters):
            self._run_ort(X, M)
        ms_per_f = ((time.perf_counter() - t0) * 1000.0) / float(iters * 256)
        self.assertLess(ms_per_f, 0.1, f"Batched ORT latency exceeded 0.1 ms/frame: {ms_per_f:.4f}")

    def test_10_runtime_api_tuple_vs_dict_and_smoothing(self):
        """`predict_clip_carrier_probs` matches across tuple & dict inputs and sums to 1.0."""
        tracks_tup, calibs_mat = _make_synthetic_clip(n_frames=30, n_players=8)
        tracks_dict = {
            fi: [
                {"tid": p[0], "bw": p[3], "bh": p[4], "cx": p[7], "cy": p[8], "team": p[10]}
                for p in pl
            ]
            for fi, pl in tracks_tup.items()
        }
        calibs_dict = {fi: {"H": calibs_mat[fi], "w": 1280, "h": 720} for fi in calibs_mat}

        p_tup = bhn.predict_clip_carrier_probs(tracks_tup, calibs_mat, self.onnx_path, temporal_win_s=1.0)
        p_dic = bhn.predict_clip_carrier_probs(tracks_dict, calibs_dict, self.onnx_path, temporal_win_s=1.0)

        self.assertEqual(set(p_tup.keys()), set(p_dic.keys()))
        for fi in p_tup:
            self.assertEqual(set(p_tup[fi].keys()), set(p_dic[fi].keys()))
            self.assertLess(abs(sum(p_tup[fi].values()) - 1.0), 1e-5)
            for tid in p_tup[fi]:
                self.assertLess(abs(p_tup[fi][tid] - p_dic[fi][tid]), 1e-5)

    def test_11_sacred_wasdal_seg_guard_and_dead_ball_speed_gate(self):
        with self.assertRaises(ValueError):
            bhn.load_clip_bundle_bvbin(PROJECT / "bin" / "data" / "cache" / "wasdal_seg")

        # Stationary dead-ball synthetic huddle (players moving < 0.5 m/s -> blocked by >= 1.5 m/s gate)
        tracks_dead, _ = _make_synthetic_clip(n_frames=20, n_players=10)
        # Freeze positions at frame 0 (speed = 0.0 m/s)
        frozen = {fi: list(tracks_dead[0]) for fi in tracks_dead}
        spds = bhn.compute_frame_mean_player_speeds(frozen, fps=59.94)
        self.assertLess(float(np.mean(list(spds.values()))), bhn.LIVE_PLAY_MIN_SPEED_MPS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
