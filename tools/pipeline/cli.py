"""CLI entrypoint for Stages P2 (--pass a) & P4 (--pass bcd) of the BasketVision pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import PROJECT, check_free_space
from .pass_a import run_pass_a
from .pass_bcd import run_pass_bcd


def main() -> None:
    """Parse CLI arguments and run Stage P2 (`--pass a`) and/or Stage P4 (`--pass bcd`)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--pass", dest="pass_mode", choices=("a", "bcd", "all"), default="all")
    ap.add_argument("--stage", choices=("", "p2", "p4", "all"), default="", help="Optional stage alias for --pass (p2=a, p4=bcd, all=all)")
    ap.add_argument("--detector-model", default="ebard", help="'ebard' (local CUDA ONNX) or custom YOLO .pt path")
    ap.add_argument("--jersey-ckpt", default="obj/minimap_vision/jersey_reader_v3_rtx5060.pth")
    ap.add_argument("--jersey-v4-onnx", default="", help="Optional Colab T4 jersey_reader_v4_t4.onnx (auto-detects bin/data/models/jersey_reader_v4_t4.onnx if present)")
    ap.add_argument(
        "--roster-prior",
        choices=("auto", "off", "boxscore", "2024-25-pre", "2024-25-post", "2024-25", "2025-26", "union"),
        default="auto",
        help="NBA soft roster prior mode for polarity & Pass C v4",
    )
    ap.add_argument("--game-date", default="", help="Optional ISO game date (YYYY-MM-DD or YYYYMMDD) for 2024-25/2025-26 roster prior selection")
    ap.add_argument("--kp-model", default="", help="Optional court keypoints ONNX override (auto-resolves v3 -> v2 -> v1)")
    ap.add_argument("--wasb-model", default="", help="Optional WASB-3F temporal ball ONNX override (alias for --ball-temporal-onnx; auto-resolves v2 -> v1)")
    ap.add_argument("--handler-model", default="", help="Optional Stage 3 ball-handler ONNX override (alias for --ball-handler-onnx; auto-resolves v2 -> v1)")
    ap.add_argument("--pass-c-version", choices=("v4", "v3"), default="v4", help="Pass C engine version (default: v4 specialist)")
    ap.add_argument("--stride", type=int, default=0, help="0 = auto (2 for >=45fps, 1 for <45fps)")
    ap.add_argument("--progress-json", default="")
    ap.add_argument("--force-a", action="store_true")
    ap.add_argument("--force-c", action="store_true")
    ap.add_argument("--reuse-balls", action="store_true")
    ap.add_argument("--only-pass-d", action="store_true", help="Reuse existing tracks.bvbin & Pass C jersey intervals and run Pass D only")
    ap.add_argument("--force-rescan", action="store_true", help="Ignore ball_rescan_ckpt.pkl and re-run Stage 2 rescan_v3")
    ap.add_argument("--force-wasb", action="store_true", help="Ignore ball_wasb3f_ckpt.pkl and re-run WASB-3F temporal ball detector")
    ap.add_argument("--ball-temporal-onnx", default="", help="Optional WASB-3F 3-frame temporal ball ONNX (auto-loads v2 -> v1 if present; 'off' disables)")
    ap.add_argument("--ball-handler-onnx", default="", help="Optional Stage 3 ball_handler ONNX (auto-loads v2 -> v1 if present; 'off' disables)")
    args = ap.parse_args()

    stage_map = {"p2": "a", "p4": "bcd", "all": "all"}
    pass_mode = stage_map[args.stage] if args.stage else ("bcd" if args.only_pass_d and args.pass_mode == "all" else args.pass_mode)

    video_path = (PROJECT / args.video) if not Path(args.video).is_absolute() else Path(args.video)
    cache_dir = (PROJECT / args.cache) if not Path(args.cache).is_absolute() else Path(args.cache)
    work_dir = (PROJECT / args.work) if not Path(args.work).is_absolute() else Path(args.work)
    jersey_ckpt = (PROJECT / args.jersey_ckpt) if not Path(args.jersey_ckpt).is_absolute() else Path(args.jersey_ckpt)
    progress_path = Path(args.progress_json) if args.progress_json else None
    eff_wasb_onnx = args.wasb_model or args.ball_temporal_onnx
    eff_handler_onnx = args.handler_model or args.ball_handler_onnx

    check_free_space(cache_dir)

    if pass_mode in ("a", "all"):
        run_pass_a(
            video_path=video_path,
            cache_dir=cache_dir,
            work_dir=work_dir,
            detector_model=args.detector_model,
            stride=args.stride,
            force_a=args.force_a,
            progress_path=progress_path,
        )

    if pass_mode in ("bcd", "all"):
        run_pass_bcd(
            video_path=video_path,
            cache_dir=cache_dir,
            work_dir=work_dir,
            detector_model=args.detector_model,
            jersey_ckpt=jersey_ckpt,
            force_c=args.force_c,
            reuse_balls=args.reuse_balls,
            progress_path=progress_path,
            ball_temporal_onnx=eff_wasb_onnx,
            jersey_v4_onnx=args.jersey_v4_onnx,
            roster_prior=args.roster_prior,
            pass_c_version=args.pass_c_version,
            ball_handler_onnx=eff_handler_onnx,
            only_pass_d=args.only_pass_d,
            force_rescan=args.force_rescan,
            force_wasb=args.force_wasb,
            game_date=args.game_date,
            kp_model=args.kp_model,
        )
