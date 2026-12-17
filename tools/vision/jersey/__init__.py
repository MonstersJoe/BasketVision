"""Pass C v4: Automatic Per-Game Player Specialization & Multi-Cue Jersey Identity Engine."""

from __future__ import annotations

from .crop_quality import (
    _compute_floor_mask,
    _select_diverse_top_k,
    estimate_court_floor_lab,
    fit_multimodal_floor_palette,
    normalize_floor_palette,
    score_torso_crop,
    select_quality_crops,
)
from .features import (
    _non_floor_pixels,
    estimate_segment_height_m,
    extract_body_part_descriptors,
    extract_dinov2_raw_embeddings,
    extract_multicue_features,
    whiten_team_features,
)
from .intervals import (
    _solve_shot_team_conflict_aware,
    _strongly_overlaps,
    subtract_intervals,
    trim_and_merge_intervals,
    verify_zero_same_frame_duplicates,
)
from .ocr_scoring import (
    _run_ppocr_on_segments,
    _strong_raw_2d_ocr,
    build_v4_onnx_tensor,
    calibrate_segment_probs,
    extract_structural_torso_desc,
    fuse_ocr_into_probs,
    score_segments_jersey,
)
from .pass_c import (
    _attach_on_court_fractions,
    _compute_cache_signatures,
    _compute_on_court_coverage,
    run_pass_c_v4,
)
from .solver import solve_game_identities_and_trim
from .specialist import PerGamePlayerSpecialist
from .tracklets import (
    _normalize_frame_obs,
    _resolve_crop_ref_frames_from_pass_a,
    split_tracks_into_segments,
)
from .types import (
    _CONFUSABLE_DIGITS,
    _UNSET,
    DARK_TEAM_L_THRESHOLD,
    DINO_BAND_WEIGHTS,
    DINO_MEAN,
    DINO_STD,
    MAX_ACTIVE_ROSTER,
    PART_KEYS,
    PART_WEIGHTS,
    PASS_C_VERSION,
    PROJECT_ROOT,
    TOOLS_DIR,
    Segment,
    _get_soft_roster_prior_compat,
    _l2_normalize,
    _softmax,
    are_confusable_jerseys,
    box_iou,
)

__all__: list[str] = [
    "DARK_TEAM_L_THRESHOLD",
    "DINO_BAND_WEIGHTS",
    "DINO_MEAN",
    "DINO_STD",
    "MAX_ACTIVE_ROSTER",
    "PART_KEYS",
    "PART_WEIGHTS",
    "PASS_C_VERSION",
    "PROJECT_ROOT",
    "PerGamePlayerSpecialist",
    "Segment",
    "TOOLS_DIR",
    "are_confusable_jerseys",
    "box_iou",
    "build_v4_onnx_tensor",
    "calibrate_segment_probs",
    "estimate_court_floor_lab",
    "estimate_segment_height_m",
    "extract_body_part_descriptors",
    "extract_dinov2_raw_embeddings",
    "extract_multicue_features",
    "extract_structural_torso_desc",
    "fit_multimodal_floor_palette",
    "fuse_ocr_into_probs",
    "normalize_floor_palette",
    "run_pass_c_v4",
    "score_segments_jersey",
    "score_torso_crop",
    "select_quality_crops",
    "solve_game_identities_and_trim",
    "split_tracks_into_segments",
    "subtract_intervals",
    "trim_and_merge_intervals",
    "verify_zero_same_frame_duplicates",
    "whiten_team_features",
]
