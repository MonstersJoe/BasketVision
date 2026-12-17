"""Universal 3D Pinhole & Gravity-Parabola Basketball Tracker (v4) subpackage."""

from __future__ import annotations

from .ballistics import (
    _resolve_boundary_tid,
    _resolve_carried_pair_tid,
    carried_ball_gap,
    fit_ballistic_leg,
    is_ballistic_air_run,
    smooth_non_ballistic_series,
    split_air_run,
)
from .filters import (
    _overlaps_on_court_player,
    _ray_intersects_prism,
    filter_playing_volume,
    reject_world_stationary_fps,
)
from .possession_gaps import (
    _fill_post_stage1_possession_gaps,
    _gap_mean_player_speed_mps,
    _is_player_anchored,
    _resolve_endpoint_team,
)
from .solver import solve_clip_balls
from .types import (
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
    _Cand,
)
from .viterbi import (
    _build_tracklets,
    _dedup_frame_cands,
    _world_pair_dist,
    choose_ball_in_shot,
    select_ball_viterbi,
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
