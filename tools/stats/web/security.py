"""Security validators, loopback restrictions, path sanitization, and atomic JSON helpers."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Optional

from ..engine import StatsEngine, validate_clip_id, validate_safe_filename

TOOLS_DIR = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_REQUEST_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB safety cap
DESKTOP_ONLINE_WINDOW_MS = 5000
DESKTOP_STANDBY_WINDOW_MS = 60000
ALLOWED_DESKTOP_ACTIONS = frozenset({"seek", "select_player", "switch_clip", "play_pause"})

SAFE_CLIP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_CARD_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}\.png$", re.IGNORECASE)
SAFE_EXPORT_FILENAME_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}\.(csv|md|json|txt|html)$", re.IGNORECASE
)
SAFE_CLIP_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}\.mp4$", re.IGNORECASE)
RAW_TRAVERSAL_RE = re.compile(r"(?:\.\.|%2e%2e|%2f|%5c|%00|/|\\|\x00)", re.IGNORECASE)
BYTE_RANGE_RE = re.compile(r"^\s*bytes=(\d*)-(\d*)\s*$", re.IGNORECASE)

EXPORT_MIME_TYPES: dict[str, str] = {
    ".csv": "text/csv; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".html": "text/html; charset=utf-8",
}


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds MAX_REQUEST_BODY_BYTES."""


class BadRequestError(ValueError):
    """Raised when client request parameters or JSON payload are invalid."""


class LengthRequiredError(Exception):
    """Raised when a chunked/streaming POST omits Content-Length."""


class ForbiddenError(Exception):
    """Raised when Host/Origin/Sec-Fetch-Site validation fails."""


def _extract_host_without_port(raw_host: str) -> str:
    """Extract lowercase hostname from an HTTP Host header, stripping optional port."""
    h = (raw_host or "").strip()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        if end < 0:
            return ""
        rest = h[end + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return ""
        return h[1:end].lower()
    if ":" in h:
        host_part, port_part = h.rsplit(":", 1)
        if not port_part.isdigit():
            return ""
        return host_part.lower()
    return h.lower()


def _now_epoch_ms() -> int:
    """Return current Unix epoch timestamp in milliseconds."""
    return int(time.time() * 1000)


def _format_time_mmss(frame_index: int, fps: float) -> str:
    """Format a frame index and FPS into ``MM:SS`` or ``H:MM:SS`` display string."""
    if fps <= 0.0 or frame_index < 0:
        return "00:00"
    total_sec = max(0, int(round(frame_index / fps)))
    hours, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC-8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _sanitize_path_segment(raw_segment: str, label: str = "parameter") -> str:
    """Strictly validate a single URL path segment against path traversal."""
    if not isinstance(raw_segment, str) or not raw_segment:
        raise BadRequestError(f"Missing {label}")
    if RAW_TRAVERSAL_RE.search(raw_segment):
        raise BadRequestError(f"Invalid {label}: path traversal or separator rejected")
    decoded = urllib.parse.unquote(raw_segment)
    if (
        not decoded
        or ".." in decoded
        or "/" in decoded
        or "\\" in decoded
        or "\x00" in decoded
        or ":" in decoded
        or decoded.startswith(".")
    ):
        raise BadRequestError(f"Invalid {label}: unsafe characters rejected")
    return decoded


def _validate_clip_id_strict(raw_clip_id: Any, engine: Optional[StatsEngine] = None) -> str:
    """Validate a clip_id string strictly against traversal and engine allowlist rules."""
    if not isinstance(raw_clip_id, str) or not raw_clip_id.strip():
        raise BadRequestError("Missing clip_id")
    cleaned = _sanitize_path_segment(raw_clip_id.strip(), "clip_id")
    if not SAFE_CLIP_ID_RE.fullmatch(cleaned):
        raise BadRequestError(f"Invalid clip_id: {raw_clip_id!r}")
    if engine is not None and hasattr(engine, "validate_clip_id"):
        cleaned = engine.validate_clip_id(cleaned)
    else:
        cleaned = validate_clip_id(cleaned)
    return cleaned


def _resolve_safe_static_file(
    base_dir: Path, raw_filename: str, pattern: re.Pattern[str], label: str
) -> Path:
    """Resolve a static file inside ``base_dir`` safely, rejecting traversal escapes."""
    filename = _sanitize_path_segment(raw_filename, label)
    filename = validate_safe_filename(filename)
    if not pattern.fullmatch(filename):
        raise BadRequestError(f"Invalid {label} filename")
    base_resolved = base_dir.resolve()
    target = (base_resolved / filename).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise BadRequestError(f"Path outside allowed {label} directory") from exc
    return target


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with brief retry for Windows concurrent reader locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(
            _sanitize_json_value(payload),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    data = text.encode("utf-8")
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        last_err: Optional[OSError] = None
        for attempt in range(8):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.01 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_json_safe(path: Path, max_bytes: int = 256 * 1024) -> Optional[dict[str, Any]]:
    """Read a small JSON file tolerating missing files or transient Windows replace locks."""
    for attempt in range(5):
        try:
            if not path.is_file():
                return None
            size = path.stat().st_size
            if size <= 0 or size > max_bytes:
                return None
            raw = path.read_bytes()
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except PermissionError:
            time.sleep(0.008 * (attempt + 1))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
    return None


def _coerce_bool(value: Any, field: str) -> bool:
    """Coerce boolean, 0/1 int, or yes/no/true/false string into a strict bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise BadRequestError(f"Field '{field}' must be a boolean")


def _coerce_int(value: Any, field: str) -> int:
    """Coerce int, integral finite float, or numeric string into an int."""
    if isinstance(value, bool):
        raise BadRequestError(f"Field '{field}' must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError as exc:
            raise BadRequestError(f"Field '{field}' must be an integer") from exc
    raise BadRequestError(f"Field '{field}' must be an integer")


def _strict_bool_field(value: Any, field: str) -> bool:
    """Require an exact Python bool value for ``field``."""
    if not isinstance(value, bool):
        raise BadRequestError(f"Field '{field}' must be a boolean")
    return value


def _strict_int_field(value: Any, field: str) -> int:
    """Require an exact non-bool Python int value for ``field``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadRequestError(f"Field '{field}' must be an integer")
    return value
