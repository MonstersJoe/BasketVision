"""Universal 3D Pinhole & Gravity-Parabola Basketball Tracker (v4) compatibility shim.

Canonical implementation lives in `tools/vision/ball/`.
"""

from __future__ import annotations

from pathlib import Path
import sys

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from vision.ball import (  # noqa: E402
    BASKETBALL_DIAMETER_M,
    DEFAULT_BALL_Z_M,
    GRAVITY_MPS2,
    MAX_BALL_GAP_S,
    MAX_BALL_Z_M,
    MAX_CARRIED_GAP_S,
    MAX_HANDOFF_GAP_S,
    MAX_STATIONARY_CARRIED_GAP_S,
    RIM_Z_M,
    STATIONARY_CARRIER_MAX_DISP_M,
    BallCamera,
    BallObs,
    _build_tracklets,
    _Cand,
    _dedup_frame_cands,
    _fill_post_stage1_possession_gaps,
    _gap_mean_player_speed_mps,
    _is_player_anchored,
    _overlaps_on_court_player,
    _ray_intersects_prism,
    _resolve_boundary_tid,
    _resolve_carried_pair_tid,
    _resolve_endpoint_team,
    _world_pair_dist,
    carried_ball_gap,
    choose_ball_in_shot,
    filter_playing_volume,
    fit_ballistic_leg,
    is_ballistic_air_run,
    reject_world_stationary_fps,
    select_ball_viterbi,
    smooth_non_ballistic_series,
    solve_clip_balls,
    split_air_run,
)

__all__: list[str] = [
    "BASKETBALL_DIAMETER_M",
    "BallCamera",
    "BallObs",
    "DEFAULT_BALL_Z_M",
    "GRAVITY_MPS2",
    "MAX_BALL_GAP_S",
    "MAX_BALL_Z_M",
    "MAX_CARRIED_GAP_S",
    "MAX_HANDOFF_GAP_S",
    "MAX_STATIONARY_CARRIED_GAP_S",
    "RIM_Z_M",
    "STATIONARY_CARRIER_MAX_DISP_M",
    "carried_ball_gap",
    "choose_ball_in_shot",
    "filter_playing_volume",
    "fit_ballistic_leg",
    "is_ballistic_air_run",
    "reject_world_stationary_fps",
    "select_ball_viterbi",
    "smooth_non_ballistic_series",
    "solve_clip_balls",
    "split_air_run",
]
