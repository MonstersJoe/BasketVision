"""Deterministic read-only SQLite statistical engine for BasketVision (backward-compatible shim)."""

from __future__ import annotations

from pathlib import Path
import subprocess  # noqa: F401 - preserved for mock.patch("stats_engine.subprocess.run", ...)
import sys

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from stats.engine import (  # noqa: E402
    PROJECT,
    StatsEngine,
    TOOL_SCHEMAS,
    TOOLS_DIR,
    _CLIP_ID_RE,
    _CLIP_LABEL_RE,
    _CROSS_MATCH_METRICS,
    _EXPORT_FORMATS,
    _EXPORT_QUERY_TYPES,
    _ISO_DATE_RE,
    _JERSEY_SAFE_RE,
    _NBA_ALIASES,
    _NBA_NAMES_2024_25_POST_OVERRIDES,
    _NBA_NAMES_2024_25_PRE,
    _PLAYER_SORT_COLUMNS,
    _POSSESSION_SORT_COLUMNS,
    _RosterResolver,
    _SAFE_FILENAME_RE,
    _SCHEMA_SQL,
    _SEASON_2025_26_START,
    _SEGMENT_KIND_MAP,
    _SPLIT_BY_ALLOWLIST,
    _TRADE_DEADLINE_2025_POST_START,
    _UNKNOWN_TEAM_CODES,
    _atomic_replace_file,
    _atomic_write_text,
    _canonicalize_jersey,
    _escape_like,
    _format_mmss,
    _get_subprocess_module,
    _normalize_half,
    _normalize_team_code,
    _parse_bool,
    _parse_iso_date,
    _read_png_dimensions,
    _round_opt,
    _safe_float,
    _safe_int,
    _sanitize_clip_label,
    _select_era,
    _team_code_variants,
    validate_clip_id,
    validate_safe_filename,
)

__all__ = [
    "PROJECT",
    "StatsEngine",
    "TOOL_SCHEMAS",
    "TOOLS_DIR",
    "validate_clip_id",
    "validate_safe_filename",
]
