"""Validation patterns, allowlists, atomic file helpers, and pure parsing utilities."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[2]
PROJECT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Strict validation patterns & allowlists
# ---------------------------------------------------------------------------

_CLIP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,180}$")
_CLIP_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
_JERSEY_SAFE_RE = re.compile(r"^[A-Za-z0-9]{1,4}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_TRADE_DEADLINE_2025_POST_START = "2025-02-07"
_SEASON_2025_26_START = "2025-07-01"

_NBA_ALIASES: dict[str, str] = {
    "WSH": "WAS",
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "PHO": "PHX",
    "BRK": "BKN",
    "CHO": "CHA",
    "UTAH": "UTA",
}

_UNKNOWN_TEAM_CODES = frozenset({
    "", "HOME", "AWAY", "TEAMA", "TEAMB", "UNK", "UNKNOWN", "TBD", "A", "B",
})

_SEGMENT_KIND_MAP: dict[str, str] = {
    "possession": "Possession",
    "transition": "Transition",
    "freethrow": "FreeThrow",
    "free_throw": "FreeThrow",
    "deadball": "DeadBall",
    "dead_ball": "DeadBall",
    "secondchance": "SecondChance",
    "second_chance": "SecondChance",
}

_PLAYER_SORT_COLUMNS: dict[str, tuple[str, str]] = {
    "distancem": ("distance_m", "DESC"),
    "distance_m": ("distance_m", "DESC"),
    "activesec": ("active_sec", "DESC"),
    "active_sec": ("active_sec", "DESC"),
    "activeframes": ("active_frames", "DESC"),
    "active_frames": ("active_frames", "DESC"),
    "speedmps": ("speed_mps", "DESC"),
    "speed_mps": ("speed_mps", "DESC"),
    "maxspeedmps": ("max_speed_mps", "DESC"),
    "max_speed_mps": ("max_speed_mps", "DESC"),
    "sprintcount": ("sprint_count", "DESC"),
    "sprint_count": ("sprint_count", "DESC"),
    "paintpct": ("paint_pct", "DESC"),
    "paint_pct": ("paint_pct", "DESC"),
    "threepct": ("three_pct", "DESC"),
    "three_pct": ("three_pct", "DESC"),
    "cornerpct": ("corner_pct", "DESC"),
    "corner_pct": ("corner_pct", "DESC"),
    "ballcarrysec": ("ball_carry_sec", "DESC"),
    "ball_carry_sec": ("ball_carry_sec", "DESC"),
    "offenseframes": ("offense_frames", "DESC"),
    "offense_frames": ("offense_frames", "DESC"),
    "openlookframes": ("open_look_frames", "DESC"),
    "open_look_frames": ("open_look_frames", "DESC"),
    "openlookpct": ("open_look_pct", "DESC"),
    "open_look_pct": ("open_look_pct", "DESC"),
    "meannearestdefm": ("mean_nearest_def_m", "DESC"),
    "mean_nearest_def_m": ("mean_nearest_def_m", "DESC"),
    "jersey": ("CAST(CASE WHEN jersey GLOB '[0-9]*' THEN jersey ELSE '999' END AS INTEGER)", "ASC"),
}

_POSSESSION_SORT_COLUMNS: dict[str, tuple[str, str]] = {
    "durationsec": ("duration_sec", "DESC"),
    "duration_sec": ("duration_sec", "DESC"),
    "startframe": ("start_frame", "ASC"),
    "start_frame": ("start_frame", "ASC"),
    "openlookpct": ("open_look_pct", "DESC"),
    "open_look_pct": ("open_look_pct", "DESC"),
    "openlookframes": ("open_look_frames", "DESC"),
    "open_look_frames": ("open_look_frames", "DESC"),
    "spacingm": ("spacing_m", "DESC"),
    "spacing_m": ("spacing_m", "DESC"),
    "widthm": ("width_m", "DESC"),
    "width_m": ("width_m", "DESC"),
    "depthm": ("depth_m", "DESC"),
    "depth_m": ("depth_m", "DESC"),
    "aream2": ("area_m2", "DESC"),
    "area_m2": ("area_m2", "DESC"),
    "compactnessm": ("compactness_m", "ASC"),
    "compactness_m": ("compactness_m", "ASC"),
    "paintcount": ("paint_count", "DESC"),
    "paint_count": ("paint_count", "DESC"),
    "threecount": ("three_count", "DESC"),
    "three_count": ("three_count", "DESC"),
    "meannearestdefm": ("mean_nearest_def_m", "DESC"),
    "mean_nearest_def_m": ("mean_nearest_def_m", "DESC"),
    "ballcovpct": ("ball_cov_pct", "DESC"),
    "ball_cov_pct": ("ball_cov_pct", "DESC"),
}

_CROSS_MATCH_METRICS: dict[str, tuple[str, str]] = {
    "meanspacingm": ("mean_spacing_m", "meanSpacingM"),
    "mean_spacing_m": ("mean_spacing_m", "meanSpacingM"),
    "meanwidthm": ("mean_width_m", "meanWidthM"),
    "mean_width_m": ("mean_width_m", "meanWidthM"),
    "meandepthm": ("mean_depth_m", "meanDepthM"),
    "mean_depth_m": ("mean_depth_m", "meanDepthM"),
    "meanaream2": ("mean_area_m2", "meanAreaM2"),
    "mean_area_m2": ("mean_area_m2", "meanAreaM2"),
    "meancompactnessm": ("mean_compactness_m", "meanCompactnessM"),
    "mean_compactness_m": ("mean_compactness_m", "meanCompactnessM"),
    "meanpaintcount": ("mean_paint_count", "meanPaintCount"),
    "mean_paint_count": ("mean_paint_count", "meanPaintCount"),
    "meanthreecount": ("mean_three_count", "meanThreeCount"),
    "mean_three_count": ("mean_three_count", "meanThreeCount"),
    "openlookframepct": ("open_look_frame_pct", "openLookFramePct"),
    "open_look_frame_pct": ("open_look_frame_pct", "openLookFramePct"),
    "meannearestdefm": ("mean_nearest_def_m", "meanNearestDefM"),
    "mean_nearest_def_m": ("mean_nearest_def_m", "meanNearestDefM"),
    "offensesec": ("offense_sec", "offenseSec"),
    "offense_sec": ("offense_sec", "offenseSec"),
    "offensesegments": ("offense_segments", "offenseSegments"),
    "offense_segments": ("offense_segments", "offenseSegments"),
    "transitionsegments": ("transition_segments", "transitionSegments"),
    "transition_segments": ("transition_segments", "transitionSegments"),
    "secondchancesegments": ("second_chance_segments", "secondChanceSegments"),
    "second_chance_segments": ("second_chance_segments", "secondChanceSegments"),
    "freethrowsegments": ("free_throw_segments", "freeThrowSegments"),
    "free_throw_segments": ("free_throw_segments", "freeThrowSegments"),
    "liveframes": ("live_frames", "liveFrames"),
    "live_frames": ("live_frames", "liveFrames"),
}

_SPLIT_BY_ALLOWLIST = frozenset({"team", "half", "quarter", "segment_kind", "player_on_off"})

_EXPORT_QUERY_TYPES = frozenset({
    "match_summary",
    "team_stats",
    "player_stats",
    "player_leaderboard",
    "possessions",
    "matchups",
    "splits",
    "cross_match",
})

_EXPORT_FORMATS: dict[str, str] = {
    "csv": "csv",
    "md": "md",
    "markdown": "md",
    "json": "json",
}

# ---------------------------------------------------------------------------
# Pure utility helpers
# ---------------------------------------------------------------------------


def _get_subprocess_module() -> Any:
    """Return patched ``subprocess`` on ``stats_engine`` shim if active, else real ``subprocess``."""
    for mod_name in ("stats_engine", "tools.stats_engine"):
        shim = sys.modules.get(mod_name)
        if shim is not None:
            sub = getattr(shim, "subprocess", None)
            if sub is not None and sub is not subprocess:
                return sub
    return subprocess


def validate_clip_id(clip_id: str) -> str:
    """Validate and return a safe ``clip_id`` (blocks path traversal)."""
    if not isinstance(clip_id, str):
        raise ValueError(f"clip_id must be a string, got {type(clip_id).__name__}")
    cleaned = clip_id.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or "\x00" in cleaned
        or not _CLIP_ID_RE.match(cleaned)
    ):
        raise ValueError(f"Invalid clip_id: {clip_id!r}")
    return cleaned


def validate_safe_filename(filename: str) -> str:
    """Validate a flat filename with no directory components or traversal."""
    if not isinstance(filename, str):
        raise ValueError(f"filename must be a string, got {type(filename).__name__}")
    cleaned = filename.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or "\x00" in cleaned
        or cleaned.startswith(".")
        or not _SAFE_FILENAME_RE.match(cleaned)
    ):
        raise ValueError(f"Invalid filename: {filename!r}")
    return cleaned


def _sanitize_clip_label(label: Any) -> str:
    """Sanitize a clip export label to ``^[A-Za-z0-9_-]{1,24}$`` (fallback ``'seg'``)."""
    if label is None:
        return "seg"
    raw = str(label).strip()
    if not raw:
        return "seg"
    if _CLIP_LABEL_RE.fullmatch(raw):
        return raw
    if re.fullmatch(r"[A-Za-z0-9_ -]+", raw):
        cand = re.sub(r"\s+", "_", raw).strip("_-")[:24]
        if cand and _CLIP_LABEL_RE.fullmatch(cand):
            return cand
    return "seg"


def _atomic_replace_file(src: Path, dst: Path) -> None:
    """Atomically replace ``dst`` with ``src`` (with brief Windows retry)."""
    last_err: OSError | None = None
    for attempt in range(8):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.02 * (attempt + 1))
    if last_err is not None:
        raise last_err


def _normalize_team_code(code: str | None) -> str:
    """Normalize an NBA team code using canonical broadcast aliases."""
    if not code:
        return ""
    up = str(code).strip().upper()
    return _NBA_ALIASES.get(up, up)


def _team_code_variants(norm_code: str) -> list[str]:
    """Return canonical team code plus all known broadcast aliases mapping to it."""
    variants = {norm_code}
    for alias, canon in _NBA_ALIASES.items():
        if canon == norm_code:
            variants.add(alias)
    return sorted(variants)


def _parse_bool(val: Any, name: str, default: bool | None = None) -> bool | None:
    """Strictly parse a boolean tool argument (rejecting arbitrary strings like 'false' -> True)."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"Invalid boolean value for '{name}': {val!r}")


def _canonicalize_jersey(raw: Any) -> str:
    """Canonicalize jersey string (preserving '00', stripping leading '#' and zeros)."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if s.startswith("#"):
        s = s[1:].strip()
    if not s:
        return ""
    if s == "00":
        return "00"
    if s.isascii() and s.isdigit():
        return str(int(s))
    return s.upper()


def _normalize_half(raw: Any, quarter: str = "") -> str:
    """Normalize half indicator ('H1' or 'H2') from int, string, or quarter name."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return "H2" if int(raw) >= 2 else "H1"
    s = str(raw or "").strip().upper()
    if s in ("H1", "1", "FIRST", "1ST"):
        return "H1"
    if s in ("H2", "2", "SECOND", "2ND"):
        return "H2"
    q = str(quarter or "").strip().upper()
    if q.startswith("Q3") or q.startswith("Q4") or q.startswith("OT") or q == "H2":
        return "H2"
    return "H1"


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Parse finite float or return ``default``."""
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    """Parse finite integer or return ``default``."""
    if val is None or isinstance(val, bool):
        return default
    try:
        if isinstance(val, float) and not math.isfinite(val):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _round_opt(val: float | None, digits: int = 3) -> float | None:
    """Round a finite float to ``digits``, returning ``None`` for non-finite/``None``."""
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _format_mmss(seconds: float) -> str:
    """Format non-negative seconds as ``MM:SS``."""
    sec = max(0.0, _safe_float(seconds, 0.0))
    total = int(round(sec))
    mins, rem = divmod(total, 60)
    return f"{mins:02d}:{rem:02d}"


def _atomic_write_text(target: Path, text: str, encoding: str = "utf-8") -> int:
    """Atomically write text to ``target`` via sibling temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode(encoding)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(raw)
            fh.flush()
        last_err: OSError | None = None
        for attempt in range(6):
            try:
                os.replace(str(tmp_path), str(target))
                tmp_path = None
                return len(raw)
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
        return len(raw)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Read PNG (width, height) from IHDR header using stdlib only."""
    try:
        with png_path.open("rb") as fh:
            sig = fh.read(24)
        if len(sig) >= 24 and sig[:8] == b"\x89PNG\r\n\x1a\n" and sig[12:16] == b"IHDR":
            w, h = struct.unpack(">II", sig[16:24])
            if w > 0 and h > 0:
                return int(w), int(h)
    except OSError:
        pass
    return 1600, 900


def _escape_like(term: str) -> str:
    """Escape SQLite ``LIKE`` wildcards (``\\``, ``%``, ``_``)."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_iso_date(raw: str | None) -> str | None:
    """Extract ``YYYY-MM-DD`` ISO date substring if present."""
    if not raw:
        return None
    s = str(raw).strip()
    if _ISO_DATE_RE.match(s):
        return s
    m = re.search(r"(\d{4}-\d{2}-\d{2})", s)
    if m:
        return m.group(1)
    return None


def _select_era(game_date: str | None) -> str:
    """Select NBA roster era ('pre', 'post', or '2025_26') for ``game_date``."""
    iso = _parse_iso_date(game_date)
    if not iso:
        return "post"
    if iso < _TRADE_DEADLINE_2025_POST_START:
        return "pre"
    if iso < _SEASON_2025_26_START:
        return "post"
    return "2025_26"
