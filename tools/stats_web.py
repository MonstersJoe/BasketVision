#!/usr/bin/env python3
"""BasketVision Companion Web Stats Panel (backward-compatible shim & CLI entrypoint)."""

from __future__ import annotations

from pathlib import Path
import sys

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from stats.web import (  # noqa: E402
    ALLOWED_DESKTOP_ACTIONS,
    ALLOWED_LOOPBACK_HOSTS,
    BYTE_RANGE_RE,
    DEFAULT_REPO_ROOT,
    DESKTOP_ONLINE_WINDOW_MS,
    DESKTOP_STANDBY_WINDOW_MS,
    EXPORT_MIME_TYPES,
    INDEX_HTML,
    MAX_REQUEST_BODY_BYTES,
    MODEL_RUNTIME_PRESETS,
    PRESET_CATALOG,
    RAW_TRAVERSAL_RE,
    RECOMMENDED_MODELS,
    SAFE_CARD_FILENAME_RE,
    SAFE_CLIP_FILENAME_RE,
    SAFE_CLIP_ID_RE,
    SAFE_EXPORT_FILENAME_RE,
    TOOL_SCHEMAS,
    TOOLS_DIR,
    BadRequestError,
    BasketVisionStatsServer,
    ForbiddenError,
    LengthRequiredError,
    ModelConfig,
    PayloadTooLargeError,
    StatsAgent,
    StatsEngine,
    StatsWebRequestHandler,
    _atomic_write_json,
    _coerce_bool,
    _coerce_int,
    _extract_host_without_port,
    _format_time_mmss,
    _now_epoch_ms,
    _read_json_safe,
    _resolve_safe_static_file,
    _sanitize_json_value,
    _sanitize_path_segment,
    _strict_bool_field,
    _strict_int_field,
    _validate_clip_id_strict,
    create_server,
    load_model_ui_config,
    main,
    save_model_ui_config,
    validate_clip_id,
    validate_safe_filename,
)

__all__ = [
    "ALLOWED_DESKTOP_ACTIONS",
    "ALLOWED_LOOPBACK_HOSTS",
    "BYTE_RANGE_RE",
    "BadRequestError",
    "BasketVisionStatsServer",
    "DEFAULT_REPO_ROOT",
    "DESKTOP_ONLINE_WINDOW_MS",
    "DESKTOP_STANDBY_WINDOW_MS",
    "EXPORT_MIME_TYPES",
    "ForbiddenError",
    "INDEX_HTML",
    "LengthRequiredError",
    "MAX_REQUEST_BODY_BYTES",
    "MODEL_RUNTIME_PRESETS",
    "ModelConfig",
    "PRESET_CATALOG",
    "PayloadTooLargeError",
    "RAW_TRAVERSAL_RE",
    "RECOMMENDED_MODELS",
    "SAFE_CARD_FILENAME_RE",
    "SAFE_CLIP_FILENAME_RE",
    "SAFE_CLIP_ID_RE",
    "SAFE_EXPORT_FILENAME_RE",
    "StatsAgent",
    "StatsEngine",
    "StatsWebRequestHandler",
    "TOOL_SCHEMAS",
    "TOOLS_DIR",
    "create_server",
    "load_model_ui_config",
    "main",
    "save_model_ui_config",
    "validate_clip_id",
    "validate_safe_filename",
]

if __name__ == "__main__":
    raise SystemExit(main())
