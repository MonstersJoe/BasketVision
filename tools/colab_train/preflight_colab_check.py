"""Local Pre-Flight Verifier & Bundler for Google Colab L4 Training Kit (Phase 2A & 2B).

Runs 100% locally on CPU (zero GPU contention) BEFORE uploading to Google Drive or opening
Colab L4 so ZERO compute units are wasted on import, path, ZIP-layout, CLI-flag, or ONNX bugs.

What it verifies:
  1. Packages the exact `code_bundle.zip` (`nba_floor_repaint.py`, `nba.json`,
     `train_court_kp_local.py`, `train_ball_wasb_local.py`).
  2. Validates all 3 Colab `.ipynb` notebooks (JSON, Python AST per cell, zero `vram_gb >= 10`,
     `/content/drive/MyDrive/CS4187_Colab_Train_2025` & `/content/work` layout, AND 100% exact
     CLI flag parity between notebook `TRAIN_CMD` and `train_*_local.py` `argparse` options!).
  3. Unpacks `code_bundle.zip` + dataset ZIPs into an isolated temp dir mimicking `/content/work/`
     (OUTSIDE the git repo tree to catch any hidden repo-relative paths!).
  4. Executes unpacked `train_court_kp_local.py` (1 epoch / max 4 steps on CPU, `nba_floor_repaint`
     + colored court lines + `--eval-nba-cup` + `--teacher-distill off` + `--copy-outputs-to`)
     and independently verifies STRICT 2-output FP32 `court_keypoints_v3.onnx` via `onnx` + `ort`.
  5. Executes unpacked `train_ball_wasb_local.py` (1 epoch / max 4 steps on CPU, multi-step
     `triplets_by_step` + `neg_noball`/`neg_hard_fp` + `--copy-outputs-to`) and independently
     verifies drop-in FP32 `ball_temporal_wasb3f_v2.onnx` via `onnx` + `ort`.

Usage:
  # Fast CPU-only synthetic pre-flight (no real dataset ZIPs required yet):
  python tools/colab_train/preflight_colab_check.py

  # Pre-flight against REAL dataset ZIPs before uploading to Google Drive:
  python tools/colab_train/preflight_colab_check.py \\
      --court-zip obj/colab_datasets/court_kp_ds.zip \\
      --ball-zip obj/colab_datasets/ball_temporal_ds.zip \\
      --build-code-bundle obj/colab_datasets/code_bundle.zip
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort

COLAB_DIR = Path(__file__).resolve().parent
PROJECT = COLAB_DIR.parents[1]
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

CODE_BUNDLE_FILES: list[tuple[Path, str]] = [
    (COLAB_DIR / "nba_floor_repaint.py", "nba_floor_repaint.py"),
    (PROJECT / "bin" / "data" / "courts" / "nba.json", "nba.json"),
    (COLAB_DIR / "train_court_kp_local.py", "train_court_kp_local.py"),
    (COLAB_DIR / "train_ball_wasb_local.py", "train_ball_wasb_local.py"),
]


def build_code_bundle(out_zip: Path) -> Path:
    """Create the standalone `code_bundle.zip` uploaded to Google Drive for Colab L4."""
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in CODE_BUNDLE_FILES:
            if not src.is_file():
                raise FileNotFoundError(f"Missing required code_bundle source file: {src}")
            zf.write(src, arcname=arcname)
    return out_zip


def _extract_cli_flags_from_nb_code(code: str) -> set[str]:
    """Extract all `--flag` literals inside `TRAIN_CMD = [...]` from notebook Python source."""
    tree = ast.parse(code)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "TRAIN_CMD" in targets and isinstance(node.value, ast.List):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.startswith("--"):
                        flags.add(elt.value)
    return flags


def _supported_cli_flags(script_path: Path) -> set[str]:
    """Run `script.py --help` and collect every `--option` accepted by its `argparse` parser."""
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout))


def verify_notebooks_and_cli_parity() -> dict[str, list[str]]:
    """Verify JSON, Python AST, L4 Drive/SSD layout, and 100% CLI flag parity across all Colab notebooks."""
    court_supported = _supported_cli_flags(COLAB_DIR / "train_court_kp_local.py")
    ball_supported = _supported_cli_flags(COLAB_DIR / "train_ball_wasb_local.py")
    summary: dict[str, list[str]] = {}

    for nb_name in ("train_court_kp_t4.ipynb", "train_ball_wasb_t4.ipynb", "train_jersey_reader_t4.ipynb"):
        nb_path = COLAB_DIR / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = []
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                assert "vram_gb >= 10" not in src, f"Stale VRAM assert in {nb_name} cell {idx}"
                ast.parse(src, filename=f"{nb_name}:cell_{idx}")
                code_cells.append(src)
        joined = "\n".join(code_cells)

        if nb_name == "train_court_kp_t4.ipynb":
            assert "CS4187_Colab_Train_2025" in joined
            assert "/content/work" in joined
            assert "code_bundle.zip" in joined
            assert "court_kp_ds_2025.zip" in joined
            assert "best_court_kp_v3_r0.pt" in joined
            assert "FORBIDDEN_TEST_ARENAS" in joined
            assert '"teacher_distill": "off"' in joined
            assert "assert len(ort_outs) == 2" in joined
            assert "export_3out_variant" not in joined
            used_flags = _extract_cli_flags_from_nb_code(joined)
            assert used_flags, f"No TRAIN_CMD flags parsed from {nb_name}"
            unknown = used_flags - court_supported
            assert not unknown, f"{nb_name} passes unknown CLI flags to train_court_kp_local.py: {sorted(unknown)}"
            summary[nb_name] = sorted(used_flags)
        elif nb_name == "train_ball_wasb_t4.ipynb":
            assert "CS4187_Colab_Train_2025" in joined
            assert "/content/work" in joined
            assert "code_bundle.zip" in joined
            assert "ball_temporal_ds_2025.zip" in joined
            assert "best_wasb3f.pt" in joined
            assert "FORBIDDEN_TEST_ARENAS" in joined
            assert "triplets_by_step" in joined
            assert "noball_fpr" in joined
            assert "ball_temporal_wasb3f_v2.onnx" in joined
            used_flags = _extract_cli_flags_from_nb_code(joined)
            assert used_flags, f"No TRAIN_CMD flags parsed from {nb_name}"
            unknown = used_flags - ball_supported
            assert not unknown, f"{nb_name} passes unknown CLI flags to train_ball_wasb_local.py: {sorted(unknown)}"
            summary[nb_name] = sorted(used_flags)
        else:
            assert "CS4187_Colab_Train_2025" in joined
            assert "FORBIDDEN_TEST_ARENAS" in joined
            assert "torch.cuda.amp.autocast" not in joined
            assert "torch.amp.autocast" in joined
            assert "l2sp_alpha" in joined
            assert "compute_l2sp_penalty" in joined
            summary[nb_name] = ["l2sp_ok"]
    return summary


def _build_synthetic_court_zip(out_zip: Path) -> Path:
    """Create a realistic miniature `court_kp_ds.zip` (8 train + 4 val, arena-disjoint) using real NBA geometry."""
    import export_colab_datasets as ecd
    import nba_floor_repaint as nfr

    tmp_ds = out_zip.parent / "_tmp_syn_court" / "court_kp_ds"
    (tmp_ds / "images" / "syn_clip").mkdir(parents=True, exist_ok=True)
    spec = nfr.load_nba_court_spec()
    verts = ecd.build_court_vertices_33(spec)

    dal_dir = ecd.CACHE_ROOT / "2025-01-27-was-vs-dal_18m"
    rows_tr: list[dict] = []
    rows_va: list[dict] = []

    if (dal_dir / "calib.bvbin").is_file() and (dal_dir / "frames.mp4").is_file():
        trusted_h, _, _ = ecd.load_calib_bvbin(dal_dir / "calib.bvbin")
        pboxes = ecd.load_tracks_bvbin_boxes(dal_dir / "tracks.bvbin")
        bc_frames = [f for f, (_, rms) in sorted(trusted_h.items()) if rms < 3.0][:9]
        cut_frames = [100, 200, 300]
        with ecd.ClipFrameReader(dal_dir) as reader:
            r_lb, _, _, left_lb, top_lb = ecd.compute_letterbox_params(reader.w, reader.h, ecd.KP_W, ecd.KP_H)
            A_lb = np.array([[r_lb, 0.0, float(left_lb)], [0.0, r_lb, float(top_lb)], [0.0, 0.0, 1.0]], dtype=np.float64)
            for idx, fi in enumerate(bc_frames):
                rgb = reader.read_rgb(fi)
                rel = f"images/syn_clip/bc_{fi:06d}.jpg"
                ecd.save_resized_rgb_jpeg(rgb, tmp_ds / rel, ecd.KP_W, ecd.KP_H, 85, letterbox=True)
                H, rms = trusted_h[fi]
                kps_xy, vis = ecd.project_court_verts_to_letterbox(H, verts, reader.w, reader.h, ecd.KP_W, ecd.KP_H)
                H_896 = (A_lb @ H).reshape(-1)
                H_896 = H_896 / H_896[8]
                boxes_896 = [[bx * r_lb + left_lb, by * r_lb + top_lb, bw * r_lb, bh * r_lb] for (bx, by, bw, bh, _, _) in pboxes.get(fi, ())]
                row = {
                    "clip": "syn_clip",
                    "arena_id": "DAL" if idx < 6 else "BOS",
                    "court_style": "regular",
                    "shot_id": f"syn_clip:shot_{idx:03d}",
                    "frame_idx": fi,
                    "image": rel,
                    "is_broadcast": 1,
                    "kps_896": kps_xy.tolist(),
                    "vis": [int(v) for v in vis.tolist()],
                    "n_vis": int(vis.sum()),
                    "calib_rms_px": float(rms),
                    "H_896": H_896.tolist(),
                    "player_boxes_896": boxes_896,
                    "orig_wh": [reader.w, reader.h],
                }
                (rows_tr if idx < 6 else rows_va).append(row)
            for idx, fi in enumerate(cut_frames):
                rgb = reader.read_rgb(fi)
                rel = f"images/syn_clip/cut_{fi:06d}.jpg"
                ecd.save_resized_rgb_jpeg(rgb, tmp_ds / rel, ecd.KP_W, ecd.KP_H, 85, letterbox=True)
                row = {
                    "clip": "syn_clip",
                    "arena_id": "DAL" if idx < 2 else "BOS",
                    "court_style": "regular",
                    "shot_id": f"syn_clip:cut_{idx:03d}",
                    "frame_idx": fi,
                    "image": rel,
                    "is_broadcast": 0,
                    "kps_896": [[0.0, 0.0]] * 33,
                    "vis": [0] * 33,
                    "n_vis": 0,
                    "calib_rms_px": -1.0,
                    "H_896": None,
                    "player_boxes_896": [],
                    "orig_wh": [reader.w, reader.h],
                }
                (rows_tr if idx < 2 else rows_va).append(row)
    else:
        # Pure synthetic fallback if cache is absent
        H_syn = np.array([[22.0, -3.0, 140.0], [0.0, 18.0, 140.0], [0.0, -0.008, 1.0]], dtype=np.float64)
        for idx in range(12):
            img = np.full((512, 896, 3), (195, 165, 125), dtype=np.uint8)
            cv2.rectangle(img, (140, 140), (750, 420), (245, 245, 245), 3)
            rel = f"images/syn_clip/f{idx:04d}.jpg"
            cv2.imwrite(str(tmp_ds / rel), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            is_bc = 1 if idx % 4 != 3 else 0
            kps = [[160.0 + k * 18.0, 160.0 + (k % 5) * 40.0] if is_bc else [0.0, 0.0] for k in range(33)]
            vis = [1 if is_bc else 0] * 33
            row = {
                "clip": "syn_clip",
                "arena_id": "DAL" if idx < 8 else "BOS",
                "court_style": "regular",
                "shot_id": f"syn_clip:s{idx:03d}",
                "frame_idx": idx,
                "image": rel,
                "is_broadcast": is_bc,
                "kps_896": kps,
                "vis": vis,
                "n_vis": sum(vis),
                "calib_rms_px": 1.5 if is_bc else -1.0,
                "H_896": H_syn.reshape(-1).tolist() if is_bc else None,
                "player_boxes_896": [[300.0, 220.0, 36.0, 90.0]] if is_bc else [],
                "orig_wh": [1280, 720],
            }
            (rows_tr if idx < 8 else rows_va).append(row)

    ecd.write_jsonl(tmp_ds / "train.jsonl", rows_tr)
    ecd.write_jsonl(tmp_ds / "val.jsonl", rows_va)
    (tmp_ds / "meta.json").write_text(json.dumps({"split_mode": "arena"}), encoding="utf-8")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in tmp_ds.rglob("*"):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(tmp_ds.parent)))
    shutil.rmtree(tmp_ds.parent, ignore_errors=True)
    return out_zip


def _build_synthetic_ball_zip(out_zip: Path) -> Path:
    """Create a realistic miniature `ball_temporal_ds.zip` (8 train + 4 val, multi-step `step in {2,3}`)."""
    import export_colab_datasets as ecd

    tmp_ds = out_zip.parent / "_tmp_syn_ball" / "ball_temporal_ds"
    fdir = tmp_ds / "frames" / "syn_ball"
    fdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2025)
    for idx in range(36):
        img = rng.integers(35, 205, size=(288, 512, 3), dtype=np.uint8)
        cv2.circle(img, (120 + idx * 5, 130 + (idx % 3) * 8), 5, (30, 110, 220), -1)
        cv2.imwrite(str(fdir / f"f{idx:06d}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    def _mk(shot: str, arena: str, center: int, stype: str, hb: int) -> dict:
        return {
            "clip": "syn_ball",
            "arena_id": arena,
            "shot_id": shot,
            "frame_idx": center,
            "fps": 59.94,
            "frames": [f"frames/syn_ball/f{center - 2:06d}.jpg", f"frames/syn_ball/f{center:06d}.jpg", f"frames/syn_ball/f{center + 2:06d}.jpg"],
            "triplets_by_step": {
                "2": [f"frames/syn_ball/f{center - 2:06d}.jpg", f"frames/syn_ball/f{center:06d}.jpg", f"frames/syn_ball/f{center + 2:06d}.jpg"],
                "3": [f"frames/syn_ball/f{center - 3:06d}.jpg", f"frames/syn_ball/f{center:06d}.jpg", f"frames/syn_ball/f{center + 3:06d}.jpg"],
            },
            "has_ball": hb,
            "ball_xy": [250.0, 140.0] if hb else None,
            "orig_wh": [1280, 720],
            "conf": 0.92 if hb else 0.0,
            "sample_type": stype,
            "hard_neg_xy": [[110.0, 90.0], [380.0, 180.0]],
        }

    rows_tr = [
        _mk("syn_ball:shot_00", "DAL", 3, "pos", 1),
        _mk("syn_ball:shot_00", "DAL", 4, "pos", 1),
        _mk("syn_ball:shot_01", "DAL", 5, "neg_noball", 0),
        _mk("syn_ball:shot_01", "NYK", 6, "neg_hard_fp", 0),
        _mk("syn_ball:shot_02", "NYK", 7, "pos", 1),
        _mk("syn_ball:shot_02", "NYK", 8, "neg_noball", 0),
        _mk("syn_ball:cut_00", "DAL", 9, "neg_cutaway", 0),
        _mk("syn_ball:shot_03", "CLE", 10, "pos", 1),
    ]
    rows_va = [
        _mk("syn_ball:shot_10", "MIL", 22, "pos", 1),
        _mk("syn_ball:shot_10", "MIL", 23, "neg_noball", 0),
        _mk("syn_ball:shot_11", "MIL", 24, "neg_hard_fp", 0),
        _mk("syn_ball:cut_10", "MIL", 25, "neg_cutaway", 0),
    ]
    ecd.write_jsonl(tmp_ds / "train.jsonl", rows_tr)
    ecd.write_jsonl(tmp_ds / "val.jsonl", rows_va)
    (tmp_ds / "meta.json").write_text(json.dumps({"split_mode": "arena"}), encoding="utf-8")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in tmp_ds.rglob("*"):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(tmp_ds.parent)))
    shutil.rmtree(tmp_ds.parent, ignore_errors=True)
    return out_zip


def _verify_court_onnx(onnx_path: Path) -> None:
    assert onnx_path.is_file() and onnx_path.stat().st_size > 0, f"Missing court ONNX: {onnx_path}"
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inps, outs = sess.get_inputs(), sess.get_outputs()
    assert len(inps) == 1 and inps[0].name == "input" and inps[0].type == "tensor(float)"
    assert len(outs) == 2, f"ABI FAIL: expected 2 outputs, got {len(outs)}"
    assert outs[0].name == "heatmaps" and outs[0].type == "tensor(float)"
    assert outs[1].name == "visibility" and outs[1].type == "tensor(float)"
    hm, vis = sess.run(["heatmaps", "visibility"], {"input": np.zeros((1, 3, 512, 896), dtype=np.float32)})
    assert hm.shape == (1, 33, 128, 224) and hm.dtype == np.float32 and np.all(np.isfinite(hm))
    assert vis.shape == (1, 33) and vis.dtype == np.float32 and np.all(np.isfinite(vis))


def _verify_ball_onnx(onnx_path: Path) -> None:
    assert onnx_path.is_file() and onnx_path.stat().st_size > 0, f"Missing ball ONNX: {onnx_path}"
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inps, outs = sess.get_inputs(), sess.get_outputs()
    assert len(inps) == 1 and inps[0].name == "frames" and inps[0].type == "tensor(float)"
    assert len(outs) == 1 and outs[0].name == "heatmap" and outs[0].type == "tensor(float)"
    hm = sess.run(["heatmap"], {"frames": np.zeros((1, 9, 288, 512), dtype=np.float32)})[0]
    assert hm.shape == (1, 1, 288, 512) and hm.dtype == np.float32 and np.all(np.isfinite(hm))


DEFAULT_FORBIDDEN_TEST_ARENAS: frozenset[str] = frozenset({"DET", "PHX", "MEM", "SAC"})
WASDAL_SEG_PARENT_CLIP = "2025-01-27-was-vs-dal"
WASDAL_SEG_EXCLUDED_WINDOW = (134500, 138800)


def load_forbidden_test_arenas(manifest_path: Path | None = None) -> frozenset[str]:
    """Load held-out unseen `test` arena IDs from `Dataset/nba_2025_multi/manifest.json` with fallback."""
    candidates: list[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    candidates.extend([
        PROJECT / "Dataset" / "nba_2025_multi" / "manifest.json",
        Path("Dataset/nba_2025_multi/manifest.json"),
    ])
    for cand in candidates:
        if cand.is_file():
            try:
                doc = json.loads(cand.read_text(encoding="utf-8"))
                arenas: set[str] = set()
                for c in doc.get("clips", []):
                    if str(c.get("split", "")).strip().lower() == "test":
                        a = str(c.get("arena_id", "")).strip().upper()
                        if a:
                            arenas.add(a)
                for a in doc.get("splits", {}).get("test_arenas", []):
                    s = str(a).strip().upper()
                    if s:
                        arenas.add(s)
                if arenas:
                    return frozenset(arenas)
            except Exception:
                pass
    return DEFAULT_FORBIDDEN_TEST_ARENAS


FORBIDDEN_TEST_ARENAS: frozenset[str] = load_forbidden_test_arenas()


def _extract_row_frame_indices(row: dict) -> set[int]:
    """Extract all frame indices referenced by a court/ball/jersey dataset row."""
    fis: set[int] = set()
    for key in ("frame_idx", "frame"):
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fis.add(int(val))
    for key in ("all_frame_indices", "frame_indices", "triplet"):
        vals = row.get(key)
        if isinstance(vals, list):
            for v in vals:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fis.add(int(v))
    path_strs: list[str] = []
    if isinstance(row.get("image"), str):
        path_strs.append(row["image"])
    if isinstance(row.get("frames"), list):
        path_strs.extend(str(p) for p in row["frames"])
    if isinstance(row.get("triplets_by_step"), dict):
        for v in row["triplets_by_step"].values():
            if isinstance(v, list):
                path_strs.extend(str(p) for p in v)
    for ps in path_strs:
        for m in re.findall(r"(?:^|[/\\_])f(\d{6})\.jpg$", ps):
            fis.add(int(m))
    return fis


def _audit_zip_and_zero_leak(zip_path: Path) -> dict:
    """Verify ZIP CRC integrity (`testzip() is None`) + strict zero leakage (`wasdal_seg`, parent window `[134500..138800]`, `FORBIDDEN_TEST_ARENAS`, `train∩val=∅`)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt ZIP entry in {zip_path.name}: {bad}"
        names = [n.replace("\\", "/") for n in zf.namelist()]
        tr_name = next((n for n in names if n.endswith("train.jsonl")), None)
        va_name = next((n for n in names if n.endswith("val.jsonl")), None)
        assert tr_name and va_name, f"Missing train/val jsonl in {zip_path.name}"
        tr_rows = [json.loads(line) for line in zf.read(tr_name).decode("utf-8").splitlines() if line.strip()]
        va_rows = [json.loads(line) for line in zf.read(va_name).decode("utf-8").splitlines() if line.strip()]

    w0, w1 = WASDAL_SEG_EXCLUDED_WINDOW
    for split_name, rows in (("train", tr_rows), ("val", va_rows)):
        for r in rows:
            clip = str(r.get("clip", "")).strip()
            arena = str(r.get("arena_id", "")).strip().upper()
            assert "wasdal_seg" not in clip.lower(), f"ZERO-LEAK FAIL: wasdal_seg in {zip_path.name} ({split_name})"
            assert arena not in FORBIDDEN_TEST_ARENAS, f"ZERO-LEAK FAIL: unseen test arena '{arena}' in {zip_path.name} ({split_name})"
            if clip.lower() == WASDAL_SEG_PARENT_CLIP.lower():
                bad_fis = sorted(fi for fi in _extract_row_frame_indices(r) if w0 <= fi <= w1)
                assert not bad_fis, (
                    f"ZERO-LEAK FAIL: {WASDAL_SEG_PARENT_CLIP} frames {bad_fis} inside wasdal_seg window "
                    f"[{w0}..{w1}] in {zip_path.name} ({split_name})"
                )
    tr_arenas = sorted({str(r.get("arena_id", "")).strip().upper() for r in tr_rows})
    va_arenas = sorted({str(r.get("arena_id", "")).strip().upper() for r in va_rows})
    if len(set(tr_arenas) | set(va_arenas)) >= 2:
        assert set(tr_arenas).isdisjoint(set(va_arenas)), f"Arena overlap in {zip_path.name}: {set(tr_arenas) & set(va_arenas)}"
    return {
        "zip_name": zip_path.name,
        "size_mb": round(zip_path.stat().st_size / (1024.0 ** 2), 2),
        "train_n": len(tr_rows),
        "val_n": len(va_rows),
        "train_arenas": tr_arenas,
        "val_arenas": va_arenas,
    }


def run_preflight(args: argparse.Namespace) -> dict:
    """Execute end-to-end isolated Colab L4 pre-flight check (CPU smoke or real-ZIP CUDA)."""
    t0 = time.perf_counter()
    print("=== [1/4] Verifying Colab notebooks (JSON, AST, L4 layout, exact CLI flag parity) ===", flush=True)
    nb_summary = verify_notebooks_and_cli_parity()
    for k, v in nb_summary.items():
        print(f"  [OK] {k}: {len(v)} verified CLI flags / checks", flush=True)

    if args.build_code_bundle:
        b_path = build_code_bundle(args.build_code_bundle)
        with zipfile.ZipFile(b_path, "r") as zf:
            assert zf.testzip() is None, f"Corrupt code_bundle.zip: {b_path}"
        print(f"  [OK] Built & CRC-verified code_bundle.zip -> {b_path} ({b_path.stat().st_size / 1024.0:.1f} KiB)", flush=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="bv_colab_preflight_"))
    try:
        drive_sim = tmp_root / "drive"
        work_sim = tmp_root / "work"
        code_sim = work_sim / "code"
        out_sim = drive_sim / "outputs"
        for d in (drive_sim, work_sim, code_sim, out_sim):
            d.mkdir(parents=True, exist_ok=True)

        # Build & unpack code_bundle.zip completely OUTSIDE repo tree (mimicking /content/work/code/)
        bundle_zip = build_code_bundle(drive_sim / "code_bundle.zip")
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            assert zf.testzip() is None
            zf.extractall(code_sim)
        for _, arcname in CODE_BUNDLE_FILES:
            assert (code_sim / arcname).is_file(), f"Missing {arcname} after unpacking code_bundle.zip"
        print(f"\n=== [2/4] Unpacked standalone code_bundle.zip -> {code_sim} (outside repo tree) ===", flush=True)

        # Prepare & CRC+zero-leak audit court_kp_ds & ball_temporal_ds ZIPs
        if args.court_zip:
            court_zip = Path(args.court_zip).resolve()
            assert court_zip.is_file(), f"--court-zip not found: {court_zip}"
        else:
            court_zip = _build_synthetic_court_zip(drive_sim / "court_kp_ds_2025.zip")

        if args.ball_zip:
            ball_zip = Path(args.ball_zip).resolve()
            assert ball_zip.is_file(), f"--ball-zip not found: {ball_zip}"
        else:
            ball_zip = _build_synthetic_ball_zip(drive_sim / "ball_temporal_ds_2025.zip")

        c_audit = _audit_zip_and_zero_leak(court_zip)
        b_audit = _audit_zip_and_zero_leak(ball_zip)
        print(f"  [OK] Court ZIP CRC & zero-leak PASSED: {c_audit}", flush=True)
        print(f"  [OK] Ball  ZIP CRC & zero-leak PASSED: {b_audit}", flush=True)

        use_cuda = bool(getattr(args, "cuda", False))
        court_ckpt = str(Path(args.court_ckpt).resolve()) if getattr(args, "court_ckpt", None) else "none"
        ball_ckpt = str(Path(args.ball_ckpt).resolve()) if getattr(args, "ball_ckpt", None) else "none"
        use_real_court_arch = use_cuda or (court_ckpt != "none")
        use_real_ball_arch = use_cuda or (ball_ckpt != "none")

        # Run unpacked train_court_kp_local.py via subprocess from work_sim (exact Colab invocation path!)
        dev_tag = "CUDA" if use_cuda else "CPU"
        print(f"\n=== [3/4] Pre-flight: unpacked train_court_kp_local.py ({dev_tag}, <= {args.max_steps} steps, colored lines, STRICT 2-out FP32) ===", flush=True)
        court_run_dir = work_sim / "court_v3_out"
        court_onnx = court_run_dir / "court_keypoints_v3.onnx"
        court_cmd = [
            sys.executable,
            "-u",
            str(code_sim / "train_court_kp_local.py"),
            "--data-dir", str(work_sim / "court_kp_ds"),
            "--dataset-zip", str(court_zip),
            "--work-dir", str(court_run_dir),
            "--output-onnx", str(court_onnx),
            "--nba-json", str(code_sim / "nba.json"),
            "--copy-outputs-to", str(out_sim),
            "--round0-init", court_ckpt,
            "--backbone", "hrnet_w18" if use_real_court_arch else "resnet34",
            "--fpn-dim", "192" if use_real_court_arch else "64",
            "--teacher-distill", "off",
            "--repaint-prob", "1.0",
            "--line-recolor-prob", "0.5",
            "--pip-neg-prob", "0.06",
            "--arena-balance-alpha", "0.80",
            "--eval-nba-cup",
            "--epochs", "1",
            "--warmup-epochs", "1",
            "--lr", "2.5e-4",
            "--batch-size", "4" if use_cuda else "2",
            "--grad-accum", "2" if use_cuda else "1",
            "--num-workers", "0",
            "--max-steps-per-epoch", str(args.max_steps),
            "--seed", "42",
        ]
        if not use_real_court_arch:
            court_cmd.append("--no-pretrained")
        if not use_cuda:
            court_cmd.append("--cpu")

        p_court = subprocess.run(court_cmd, cwd=str(work_sim), capture_output=True, text=True)
        if p_court.returncode != 0:
            print(p_court.stdout)
            print(p_court.stderr, file=sys.stderr)
            raise RuntimeError(f"Court pre-flight failed (exit={p_court.returncode})")
        for line in p_court.stdout.strip().splitlines()[-6:]:
            print("  " + line, flush=True)

        _verify_court_onnx(out_sim / "court_keypoints_v3.onnx")
        assert (out_sim / "best_court_kp_v3.pt").is_file()
        assert (out_sim / "court_kp_v3_metrics.json").is_file()
        print("  [OK] Court pre-flight PASSED (Drive outputs synced + STRICT 2-output FP32 ORT verified!)", flush=True)

        # Run unpacked train_ball_wasb_local.py via subprocess from work_sim
        print(f"\n=== [4/4] Pre-flight: unpacked train_ball_wasb_local.py ({dev_tag}, <= {args.max_steps} steps, multi-step, FP32 ONNX) ===", flush=True)
        ball_run_dir = work_sim / "ball_v2_out"
        ball_onnx = ball_run_dir / "ball_temporal_wasb3f_v2.onnx"
        ball_cmd = [
            sys.executable,
            "-u",
            str(code_sim / "train_ball_wasb_local.py"),
            "--data-dir", str(work_sim / "ball_temporal_ds"),
            "--dataset-zip", str(ball_zip),
            "--work-dir", str(ball_run_dir),
            "--output-onnx", str(ball_onnx),
            "--copy-outputs-to", str(out_sim),
            "--init-ckpt", ball_ckpt,
            "--base-channels", "24" if use_real_ball_arch else "8",
            "--epochs", "1",
            "--warmup-epochs", "1",
            "--lr", "8e-4",
            "--arena-balance-alpha", "0.80",
            "--floor-hue-aug-prob", "0.40",
            "--batch-size", "8" if use_cuda else "2",
            "--grad-accum", "2" if use_cuda else "1",
            "--num-workers", "0",
            "--max-steps-per-epoch", str(args.max_steps),
            "--seed", "42",
        ]
        if not use_cuda:
            ball_cmd.append("--cpu")

        p_ball = subprocess.run(ball_cmd, cwd=str(work_sim), capture_output=True, text=True)
        if p_ball.returncode != 0:
            print(p_ball.stdout)
            print(p_ball.stderr, file=sys.stderr)
            raise RuntimeError(f"Ball pre-flight failed (exit={p_ball.returncode})")
        for line in p_ball.stdout.strip().splitlines()[-6:]:
            print("  " + line, flush=True)

        _verify_ball_onnx(out_sim / "ball_temporal_wasb3f_v2.onnx")
        assert (out_sim / "best_wasb3f_v2.pt").is_file()
        assert (out_sim / "ball_wasb3f_v2_metrics.json").is_file()
        print("  [OK] Ball pre-flight PASSED (Drive outputs synced + FP32 ORT verified!)", flush=True)

        elapsed = round(time.perf_counter() - t0, 2)
        print(f"\nALL COLAB L4 PRE-FLIGHT CHECKS PASSED in {elapsed}s — safe to upload & run on Colab L4!", flush=True)
        return {"ok": True, "elapsed_s": elapsed, "notebooks": nb_summary, "court_audit": c_audit, "ball_audit": b_audit}
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Local CPU/CUDA pre-flight verifier for Colab L4 training kit.")
    ap.add_argument("--court-zip", type=Path, default=None, help="Optional real court_kp_ds_2025.zip to pre-flight before upload")
    ap.add_argument("--ball-zip", type=Path, default=None, help="Optional real ball_temporal_ds_2025.zip to pre-flight before upload")
    ap.add_argument("--court-ckpt", type=Path, default=None, help="Optional real warm-start checkpoint (best_court_kp_v3_r0.pt)")
    ap.add_argument("--ball-ckpt", type=Path, default=None, help="Optional real warm-start checkpoint (best_wasb3f.pt)")
    ap.add_argument("--cuda", action="store_true", help="Run real-architecture pre-flight on local CUDA GPU (RTX 5060)")
    ap.add_argument("--build-code-bundle", type=Path, default=None, help="Optional path to write standalone code_bundle.zip for Drive upload")
    ap.add_argument("--max-steps", type=int, default=4, help="Max training steps per epoch during pre-flight (default 4)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_preflight(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
