"""Pluggable local-LLM agent shell & deterministic analytics runner (backward-compatible shim)."""

from __future__ import annotations

from pathlib import Path
import sys

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from stats.agent import (  # noqa: E402
    MODEL_RUNTIME_PRESETS,
    PRESET_CATALOG,
    PROJECT,
    RECOMMENDED_MODELS,
    TOOL_SCHEMAS,
    TOOLS_DIR,
    DeferredPreviewBackend,
    InferenceBackend,
    ModelConfig,
    StatsAgent,
    StatsEngine,
    _BASE_URL_RE,
    _CROSS_MATCH_UNITS,
    _HEX_COLOR_RE,
    _PRESET_IDS,
    _REPORT_CSS,
    _atomic_write_text,
    _build_arg_parser,
    _build_cross_match_chart,
    _build_on_off_diverging_chart,
    _build_player_zone_chart,
    _build_team_compare_chart,
    _fmt_delta,
    _fmt_num,
    _h,
    _model_config_path,
    _norm_jersey_local,
    _plan_tools_for_message,
    _render_html_table,
    _render_svg_on_off_diverging,
    _render_svg_player_zone,
    _render_svg_team_compare,
    _safe_float,
    _safe_int,
    _svg_coord,
    _svg_hex,
    _svg_trunc,
    load_model_ui_config,
    main,
    save_model_ui_config,
    validate_clip_id,
    validate_safe_filename,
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

if __name__ == "__main__":
    raise SystemExit(main())
