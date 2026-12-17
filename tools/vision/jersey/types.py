"""Core constants, data structures, and shared utilities for Pass C v4 jersey identity engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

TOOLS_DIR: Path = Path(__file__).resolve().parents[2]
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nba_rosters import get_soft_roster_prior  # noqa: E402

PASS_C_VERSION: str = "v4.1"
DINO_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DINO_STD: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DINO_BAND_WEIGHTS: np.ndarray = np.array([1.0, 1.3, 0.8, 0.6, 1.3, 1.4], dtype=np.float32)
PART_KEYS: tuple[str, ...] = ("shoe", "shin", "arm", "head")
PART_WEIGHTS: dict[str, float] = {"shoe": 0.65, "shin": 0.50, "arm": 0.45, "head": 0.45}
MAX_ACTIVE_ROSTER: int = 15
# OpenCV uint8 CIE Lab lightness threshold (L in [0..255]; 138 ~= CIE L* 54.1)
# Covers black, navy, dark green, red, purple, and medium-dark uniforms while leaving white/cream light.
DARK_TEAM_L_THRESHOLD: float = 138.0

_UNSET: object = object()

# Visually confusable single-digit pairs in broadcast NBA jersey fonts
_CONFUSABLE_DIGITS: dict[str, frozenset[str]] = {
    "0": frozenset({"0", "6", "8", "9"}),
    "1": frozenset({"1", "4", "7"}),
    "2": frozenset({"2", "3", "5", "7"}),
    "3": frozenset({"2", "3", "5", "8", "9"}),
    "4": frozenset({"1", "4", "7", "9"}),
    "5": frozenset({"2", "3", "5", "6", "8", "9"}),
    "6": frozenset({"0", "5", "6", "8", "9"}),
    "7": frozenset({"1", "2", "4", "7"}),
    "8": frozenset({"0", "3", "5", "6", "8", "9"}),
    "9": frozenset({"0", "3", "4", "5", "6", "8", "9"}),
}


def _get_soft_roster_prior_compat(
    team_code: str,
    mode: str = "auto",
    project_root: Path | None = None,
    game_date: str | None = None,
    allow_online: bool | None = None,
    opponent_code: str | None = None,
) -> set[str] | None:
    """Safely invoke `nba_rosters.get_soft_roster_prior` across old and 2025 signatures.

    When ``allow_online`` is ``None`` (default), automatically enables cache-first fail-open
    played-only boxscore lookup whenever ``mode in ('auto', 'boxscore')`` and ``game_date``
    is known (unless ``BASKETVISION_OFFLINE_ROSTERS=1`` is set in the environment).

    Inputs:
      team_code: canonical or alias NBA team code (e.g. 'WAS', 'DAL', 'HOME').
      mode: 'auto', 'off', or 'boxscore'.
      project_root: optional repository root path.
      game_date: optional ISO date ('YYYY-MM-DD' or 'YYYYMMDD') for 2024-25-pre/post / 2025-26 selection.
      allow_online: tri-state flag (None = auto-enable when mode in {'auto','boxscore'} and game_date known).
      opponent_code: optional opponent NBA code to disambiguate back-to-back boxscore dates.
    Returns:
      Soft prior `set[str]` of canonical jersey numbers, or `None`.
    """
    m = (mode or "auto").strip().lower()
    if m == "off":
        return None
    if allow_online is None:
        offline_env = os.environ.get("BASKETVISION_OFFLINE_ROSTERS", "").strip().lower() in ("1", "true", "yes")
        eff_allow_online = (not offline_env) and bool(game_date) and (m in ("auto", "boxscore"))
    else:
        eff_allow_online = bool(allow_online or (m == "boxscore"))
    sig = inspect.signature(get_soft_roster_prior)
    params = sig.parameters
    kwargs: dict[str, Any] = {"team_code": team_code, "project_root": project_root}
    if "game_date" in params and game_date:
        kwargs["game_date"] = str(game_date)
    if "opponent_code" in params and opponent_code:
        kwargs["opponent_code"] = str(opponent_code)
    if "allow_online" in params:
        kwargs["allow_online"] = eff_allow_online
        kwargs["mode"] = m
    else:
        # Backward compatibility with pre-2025 nba_rosters.py that only accepts 'auto'|'off'
        kwargs["mode"] = "auto" if m == "boxscore" else m
    return get_soft_roster_prior(**kwargs)


@dataclass
class Segment:
    """Pure single-player temporal sub-tracklet extracted from a ByteTrack track.

    Coordinate systems & units:
      - first, last: inclusive 0-based video frame indices.
      - obs_list: chronological list of (fi, bx, by, bw, bh, fx, fy, cx, cy, cf, est_fl),
        where (bx, by, bw, bh, fx, fy) are image pixels and (cx, cy) are court meters.
      - crop_refs: chronological list of (sh_id, idx_in, is_pose, fi).
    """

    seg_id: int
    tid: int
    shot_idx: int
    team: int
    first: int
    last: int
    obs_list: list[Any] = field(default_factory=list)
    crop_refs: list[Any] = field(default_factory=list)
    split_reason: str = ""
    on_court_frac: float = 1.0

    @property
    def duration_frames(self) -> int:
        """Return inclusive frame span (at least 1 frame)."""
        return max(1, int(self.last) - int(self.first) + 1)


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute 2D axis-aligned IoU for boxes (x, y, w, h) in pixels."""
    ax0, ay0, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64) / max(float(temp), 1e-6)
    v = v - np.max(v)
    e = np.exp(np.clip(v, -60.0, 0.0))
    return e / max(float(e.sum()), 1e-12)


def are_confusable_jerseys(a: str, b: str) -> bool:
    """Return True if jersey strings `a` and `b` form a substring or single-digit confusion pair."""
    if not a or not b or a == b:
        return False
    # Partial single-digit clip of a 2-digit number (e.g. '3' in '31', '2' in '25', '0' in '20')
    if len(a) == 1 and len(b) == 2 and a in b:
        return True
    if len(b) == 1 and len(a) == 2 and b in a:
        return True
    # Single-digit visual font confusion (e.g. '0' <-> '9', '5' <-> '8')
    if len(a) == 1 and len(b) == 1:
        return b in _CONFUSABLE_DIGITS.get(a, frozenset())
    # 2-digit Hamming-distance-1 pair (e.g. '15' <-> '18', '22' <-> '20') OR
    # both digits visually confusable in broadcast fonts (e.g. '46' <-> '18': 4<->1 and 6<->8)
    if len(a) == 2 and len(b) == 2:
        if (a[0] == b[0]) or (a[1] == b[1]):
            return True
        return (
            b[0] in _CONFUSABLE_DIGITS.get(a[0], frozenset())
            and b[1] in _CONFUSABLE_DIGITS.get(a[1], frozenset())
        )
    return False


def _l2_normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return (arr / n) if n > eps else np.zeros_like(arr, dtype=np.float32)
