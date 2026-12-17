"""Compatibility, default-path, PEP 420, circular-import, AST typing, and security tests.

Verifies the refactored subpackage architecture across all 7 monolith shims
and their canonical subpackages (`vision/ball`, `vision/calib`, `vision/jersey`,
`pipeline`, `stats/engine`, `stats/agent`, `stats/web`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stats_test_fixtures import _make_fake_png_bytes, assert_zero_network_imports

SHIM_NAMES: tuple[str, ...] = (
    "ball_3d_tracker",
    "fullgame_calib_v2",
    "jersey_specialist_v4",
    "fullgame_upgrade_v2",
    "stats_engine",
    "stats_agent",
    "stats_web",
)

CLI_SHIM_NAMES: tuple[str, ...] = (
    "fullgame_upgrade_v2",
    "fullgame_calib_v2",
    "stats_agent",
    "stats_web",
)

LEAF_SUBPACKAGES: tuple[str, ...] = (
    "vision/ball",
    "vision/calib",
    "vision/jersey",
    "pipeline",
    "stats/engine",
    "stats/agent",
    "stats/web",
)

REQUIRED_SHIM_SYMBOLS: dict[str, tuple[str, ...]] = {
    "ball_3d_tracker": (
        "BallCamera",
        "BallObs",
        "DEFAULT_BALL_Z_M",
        "GRAVITY_MPS2",
        "RIM_Z_M",
        "_Cand",
        "_fill_post_stage1_possession_gaps",
        "carried_ball_gap",
        "choose_ball_in_shot",
        "filter_playing_volume",
        "fit_ballistic_leg",
        "reject_world_stationary_fps",
        "select_ball_viterbi",
        "solve_clip_balls",
    ),
    "fullgame_calib_v2": (
        "COURT_VERTS",
        "KP_H",
        "KP_W",
        "_homography_from_ptz",
        "_trim_and_split_by_ptz",
        "cpp_check_calib_h",
        "estimate_mjpg_live_step",
        "extract_kp_subpix",
        "fuse_shot_flow_and_anchors",
        "load_seed_anchors",
        "main",
        "prep_kp",
        "project_pts",
        "resolve_kp_model_path",
        "sanity_check_h",
        "solve_frame_h_from_kps",
    ),
    "jersey_specialist_v4": (
        "DARK_TEAM_L_THRESHOLD",
        "MAX_ACTIVE_ROSTER",
        "PART_KEYS",
        "PASS_C_VERSION",
        "PerGamePlayerSpecialist",
        "Segment",
        "_compute_cache_signatures",
        "_get_soft_roster_prior_compat",
        "_resolve_crop_ref_frames_from_pass_a",
        "_solve_shot_team_conflict_aware",
        "are_confusable_jerseys",
        "build_v4_onnx_tensor",
        "calibrate_segment_probs",
        "estimate_court_floor_lab",
        "estimate_segment_height_m",
        "extract_body_part_descriptors",
        "fit_multimodal_floor_palette",
        "fuse_ocr_into_probs",
        "score_torso_crop",
        "select_quality_crops",
        "solve_game_identities_and_trim",
        "split_tracks_into_segments",
        "subtract_intervals",
        "trim_and_merge_intervals",
        "verify_zero_same_frame_duplicates",
        "whiten_team_features",
    ),
    "fullgame_upgrade_v2": (
        "COURT_L",
        "COURT_W",
        "DARK_VS_DARK_LAB_WEIGHTS",
        "LAB_CLUSTER_WEIGHTS",
        "MjpgFrameReader",
        "NBA_BRAND_HEX",
        "RESCAN_CKPT_VERSION",
        "_absorb_clone_tracks",
        "_bridge_hermite",
        "_decide_polarity_by_brand_color",
        "_effective_lab_cluster_weights",
        "_get_soft_roster_prior_compat",
        "_infer_game_date",
        "ball_floor_contrast_score",
        "ball_warmth_rgb",
        "box_iou",
        "cluster_team_labs_2means",
        "compute_rescan_v3_cache_key",
        "decide_team_polarity_swap",
        "detect_halftime_q3_start_frame",
        "detect_quarters_and_ot",
        "encode_track_flags",
        "extract_lab_from_rgb_patch",
        "extract_uniform_lab",
        "filter_rescan_v3_temporal_gate",
        "infer_rescan_frame_steps",
        "iter_rescan_frames_bgr",
        "load_existing_pass_bc_outputs",
        "main",
        "plan_rescan_v3_jobs",
        "predict_stage3_carrier_probs_safe",
        "resolve_ball_handler_onnx",
        "resolve_court_kp_onnx",
        "resolve_wasb_temporal_onnx",
        "sample_court_projected_floor_labs",
        "select_on_court_indices",
        "should_suppress_player_as_referee",
        "suppress_cross_team_duplicate_tracks",
        "team_margin_score",
        "track_shot_bytetrack",
    ),
    "stats_engine": (
        "PROJECT",
        "StatsEngine",
        "TOOL_SCHEMAS",
        "TOOLS_DIR",
        "_RosterResolver",
        "_SCHEMA_SQL",
        "_atomic_write_text",
        "_safe_float",
        "_safe_int",
        "subprocess",
        "validate_clip_id",
        "validate_safe_filename",
    ),
    "stats_agent": (
        "DeferredPreviewBackend",
        "InferenceBackend",
        "MODEL_RUNTIME_PRESETS",
        "ModelConfig",
        "PRESET_CATALOG",
        "PROJECT",
        "RECOMMENDED_MODELS",
        "StatsAgent",
        "StatsEngine",
        "TOOL_SCHEMAS",
        "TOOLS_DIR",
        "_build_arg_parser",
        "load_model_ui_config",
        "main",
        "save_model_ui_config",
    ),
    "stats_web": (
        "BadRequestError",
        "BasketVisionStatsServer",
        "DEFAULT_REPO_ROOT",
        "ForbiddenError",
        "INDEX_HTML",
        "LengthRequiredError",
        "MODEL_RUNTIME_PRESETS",
        "PRESET_CATALOG",
        "PayloadTooLargeError",
        "RECOMMENDED_MODELS",
        "StatsAgent",
        "StatsEngine",
        "StatsWebRequestHandler",
        "TOOL_SCHEMAS",
        "create_server",
        "load_model_ui_config",
        "main",
        "save_model_ui_config",
    ),
}


def _collect_subpackage_py_files() -> list[Path]:
    """Collect all Python files inside the refactored leaf subpackages and the 7 shims."""
    files: list[Path] = [TOOLS_DIR / f"{name}.py" for name in SHIM_NAMES]
    for rel in LEAF_SUBPACKAGES:
        sub_dir = TOOLS_DIR / rel
        if sub_dir.is_dir():
            files.extend(sorted(sub_dir.rglob("*.py")))
    return files


def _collect_subpackage_module_names() -> list[tuple[str, str]]:
    """Return ``(top_level_mod, tools_prefixed_mod)`` pairs for every subpackage module."""
    pairs: list[tuple[str, str]] = []
    for rel in LEAF_SUBPACKAGES:
        sub_dir = TOOLS_DIR / rel
        if not sub_dir.is_dir():
            continue
        pkg_dots = rel.replace("/", ".")
        pairs.append((pkg_dots, f"tools.{pkg_dots}"))
        for py in sorted(sub_dir.glob("*.py")):
            if py.name == "__init__.py":
                continue
            mod_name = f"{pkg_dots}.{py.stem}"
            pairs.append((mod_name, f"tools.{mod_name}"))
    return pairs


def _check_function_annotations(tree: ast.AST) -> list[str]:
    """Return missing annotation descriptions for every FunctionDef/AsyncFunctionDef."""
    missing: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args_obj = node.args
        all_args: list[ast.arg] = [
            *args_obj.posonlyargs,
            *args_obj.args,
            *args_obj.kwonlyargs,
        ]
        if args_obj.vararg is not None:
            all_args.append(args_obj.vararg)
        if args_obj.kwarg is not None:
            all_args.append(args_obj.kwarg)
        for idx, arg in enumerate(all_args):
            if idx == 0 and arg.arg in ("self", "cls"):
                continue
            if arg.annotation is None:
                missing.append(f"L{node.lineno}:{node.name} param '{arg.arg}'")
        if node.returns is None:
            missing.append(f"L{node.lineno}:{node.name} return")
    return missing


def _has_future_annotations(tree: ast.Module) -> bool:
    """Return True if ``from __future__ import annotations`` is present."""
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
        ):
            return True
    return False


class TestRefactorCompat(unittest.TestCase):
    """Black-box compatibility & static invariant suite for refactored tools/ subpackages."""

    def test_01_pep420_namespace_and_leaf_init_layout(self) -> None:
        for forbidden_init in (
            TOOLS_DIR / "__init__.py",
            TOOLS_DIR / "vision" / "__init__.py",
            TOOLS_DIR / "stats" / "__init__.py",
        ):
            self.assertFalse(
                forbidden_init.exists(),
                f"PEP 420 namespace package violation: {forbidden_init} must NOT exist",
            )
        for rel in LEAF_SUBPACKAGES:
            init_file = TOOLS_DIR / rel / "__init__.py"
            self.assertTrue(init_file.is_file(), f"Missing leaf subpackage __init__.py: {init_file}")

    def test_02_dual_import_identity_all_and_private_symbols(self) -> None:
        for name in SHIM_NAMES:
            with self.subTest(shim=name):
                mod_flat = importlib.import_module(name)
                mod_pkg = importlib.import_module(f"tools.{name}")
                all_list = getattr(mod_flat, "__all__", None)
                self.assertIsInstance(all_list, list, f"{name}.__all__ must be a list")
                self.assertGreater(len(all_list), 0, f"{name}.__all__ must be non-empty")
                self.assertEqual(all_list, getattr(mod_pkg, "__all__", None))

                for sym in set(all_list) | set(REQUIRED_SHIM_SYMBOLS[name]):
                    self.assertTrue(hasattr(mod_flat, sym), f"{name} missing symbol {sym!r}")
                    self.assertTrue(hasattr(mod_pkg, sym), f"tools.{name} missing symbol {sym!r}")
                    self.assertIs(
                        getattr(mod_pkg, sym),
                        getattr(mod_flat, sym),
                        f"Split-brain identity mismatch for {name}.{sym}",
                    )

        # Verify nba_rosters shares the exact sys.modules instance patched by tests
        import nba_rosters as ro
        import vision.jersey  # noqa: F401
        import tools.vision.jersey  # noqa: F401

        self.assertIs(sys.modules.get("nba_rosters"), ro)

    def test_03_default_repo_and_model_path_depth_regressions(self) -> None:
        import fullgame_calib_v2 as fgcal
        import fullgame_upgrade_v2 as fgu
        import stats_agent as sa
        import stats_engine as se
        import stats_web as sw

        self.assertEqual(se.StatsEngine().repo_root, PROJECT_ROOT)
        self.assertEqual(sw.DEFAULT_REPO_ROOT, PROJECT_ROOT)

        srv = sw.create_server(port=0, quiet=True)
        try:
            self.assertEqual(srv.repo_root, PROJECT_ROOT)
            self.assertEqual(srv.engine.repo_root, PROJECT_ROOT)
        finally:
            srv.server_close()

        cfg = sa.load_model_ui_config(None)
        self.assertIsInstance(cfg, sa.ModelConfig)
        cfg_path = sa._model_config_path(None)
        self.assertEqual(
            cfg_path,
            PROJECT_ROOT / "bin" / "data" / "cache" / "_agent_bridge" / "model_ui_config.json",
        )

        kp_path = fgcal.resolve_kp_model_path("")
        self.assertTrue(kp_path.is_relative_to(PROJECT_ROOT / "bin" / "data" / "models"))
        self.assertEqual(fgu.PROJECT, PROJECT_ROOT)
        kp_path_u = fgu.resolve_court_kp_onnx("")
        if kp_path_u is None:
            expected_cand = PROJECT_ROOT / "bin" / "data" / "models" / "court_keypoints_v3.onnx"
            with mock.patch.object(
                Path,
                "is_file",
                autospec=True,
                side_effect=lambda p: p == expected_cand,
            ):
                kp_path_u = fgu.resolve_court_kp_onnx("")
        self.assertIsNotNone(kp_path_u)
        self.assertTrue(kp_path_u.is_relative_to(PROJECT_ROOT / "bin" / "data" / "models"))

    def test_04_mock_patch_subprocess_shims(self) -> None:
        import stats_engine as se

        cid = "2025-04-18-dal-vs-mem-playin"
        png_bytes = _make_fake_png_bytes(1600, 900)

        for target_idx, patch_target in enumerate((
            "stats_engine.subprocess.run",
            "tools.stats_engine.subprocess.run",
            "stats_engine.subprocess",
        )):
            with self.subTest(patch_target=patch_target), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                engine = se.StatsEngine(repo_root=tmp)
                engine.ingest_json_dict(
                    cid,
                    {
                        "schemaVersion": 1,
                        "match": {
                            "clipId": cid,
                            "title": "DAL vs MEM",
                            "teamA": "DAL",
                            "teamB": "MEM",
                            "fps": 60.0,
                            "totalFrames": 120,
                        },
                        "quality": {"totalFrames": 120},
                        "teams": {"A": {"code": "DAL"}, "B": {"code": "MEM"}},
                        "segments": [],
                        "players": [],
                        "matchups": [],
                    },
                    write_json=True,
                )
                engine.exe_path.parent.mkdir(parents=True, exist_ok=True)
                engine.exe_path.write_bytes(b"MZ_FAKE_EXE")
                calls: list[list[str]] = []

                def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                    calls.append(list(cmd))
                    out_png = Path(cmd[4])
                    out_png.parent.mkdir(parents=True, exist_ok=True)
                    out_png.write_bytes(png_bytes)
                    return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

                if target_idx == 2:
                    fake_sub = mock.MagicMock()
                    fake_sub.run.side_effect = _fake_run
                    with mock.patch(patch_target, fake_sub):
                        card = engine.render_evidence_card(cid, 10, guard=True)
                else:
                    with mock.patch(patch_target, side_effect=_fake_run):
                        card = engine.render_evidence_card(cid, 10, guard=True)

                self.assertTrue(card["ok"], f"{patch_target} did not intercept render_evidence_card")
                self.assertEqual(len(calls), 1)
                self.assertEqual(card["width"], 1600)

    def test_05_cli_help_entrypoints(self) -> None:
        for mod in CLI_SHIM_NAMES:
            script_path = str(TOOLS_DIR / f"{mod}.py")
            for mode, cmd, cwd in (
                ("script", [sys.executable, script_path, "--help"], PROJECT_ROOT),
                ("module", [sys.executable, "-m", f"tools.{mod}", "--help"], PROJECT_ROOT),
            ):
                with self.subTest(mod=mod, mode=mode):
                    proc = subprocess.run(
                        cmd,
                        cwd=str(cwd),
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"{cmd} failed (rc={proc.returncode}):\n{proc.stderr}",
                    )
                    self.assertGreater(len(proc.stdout.strip()), 20)

    def test_06_zero_circular_imports_fresh_subprocesses(self) -> None:
        mod_pairs = _collect_subpackage_module_names()
        self.assertGreaterEqual(len(mod_pairs), 15)
        missing_dirs = [f"tools/{rel}" for rel in LEAF_SUBPACKAGES if not (TOOLS_DIR / rel).is_dir()]

        jobs = [
            (cwd, target)
            for flat_mod, pkg_mod in mod_pairs
            for cwd, target in ((TOOLS_DIR, flat_mod), (PROJECT_ROOT, pkg_mod))
        ]

        def _probe(job: tuple[Path, str]) -> str | None:
            cwd, target = job
            proc = subprocess.run(
                [sys.executable, "-c", f"import {target}"],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                return f"{target} (cwd={cwd.name}, rc={proc.returncode}): {proc.stderr.strip()}"
            return None

        with ThreadPoolExecutor(max_workers=3) as pool:
            import_errors = [err for err in pool.map(_probe, jobs) if err is not None]

        self.assertEqual(missing_dirs, [], f"Missing subpackage directories: {missing_dirs}")
        self.assertEqual(import_errors, [], "Fresh subprocess import failures:\n  " + "\n  ".join(import_errors))

    def test_07_ast_type_annotations_and_future_import(self) -> None:
        for rel in LEAF_SUBPACKAGES:
            self.assertTrue((TOOLS_DIR / rel).is_dir(), f"Missing subpackage directory: tools/{rel}")

        py_files = _collect_subpackage_py_files()
        self.assertGreaterEqual(len(py_files), len(SHIM_NAMES) + len(LEAF_SUBPACKAGES))
        failures: list[str] = []

        for py_path in py_files:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            rel = py_path.relative_to(PROJECT_ROOT)
            if not _has_future_annotations(tree):
                failures.append(f"{rel}: missing 'from __future__ import annotations'")
            missing = _check_function_annotations(tree)
            for item in missing:
                failures.append(f"{rel}: {item}")

        self.assertEqual(
            failures,
            [],
            "Missing type annotations / __future__ import:\n  " + "\n  ".join(failures[:40]),
        )

    def test_08_zero_network_imports_ast_audit(self) -> None:
        assert_zero_network_imports(self, TOOLS_DIR)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    total = result.testsRun
    print(f"ALL {total}/{total} test_refactor_compat TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
