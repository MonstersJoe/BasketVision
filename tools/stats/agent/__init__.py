"""Canonical deterministic analytics agent, chart builders, and CLI subpackage."""

from __future__ import annotations

from ..engine import (
    StatsEngine,
    TOOL_SCHEMAS,
    _atomic_write_text,
    _safe_float,
    _safe_int,
    validate_clip_id,
    validate_safe_filename,
)
from .agent import StatsAgent
from .charts import (
    _CROSS_MATCH_UNITS,
    _HEX_COLOR_RE,
    _REPORT_CSS,
    _build_cross_match_chart,
    _build_on_off_diverging_chart,
    _build_player_zone_chart,
    _build_team_compare_chart,
    _fmt_delta,
    _fmt_num,
    _h,
    _norm_jersey_local,
    _render_html_table,
    _render_svg_on_off_diverging,
    _render_svg_player_zone,
    _render_svg_team_compare,
    _svg_coord,
    _svg_hex,
    _svg_trunc,
)
from .cli import _build_arg_parser, main
from .presets import (
    MODEL_RUNTIME_PRESETS,
    PRESET_CATALOG,
    PROJECT,
    RECOMMENDED_MODELS,
    TOOLS_DIR,
    DeferredPreviewBackend,
    InferenceBackend,
    ModelConfig,
    _BASE_URL_RE,
    _PRESET_IDS,
    _model_config_path,
    _plan_tools_for_message,
    load_model_ui_config,
    save_model_ui_config,
)

__all__ = [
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
    "load_model_ui_config",
    "main",
    "save_model_ui_config",
    "validate_clip_id",
    "validate_safe_filename",
]
