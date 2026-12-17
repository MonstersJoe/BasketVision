"""StatsEngine composition class and strict allowlisted tool dispatcher."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator

from .card_export import _StatsCardExportMixin
from .clip_export import _StatsClipExportMixin
from .ingest import _StatsIngestMixin
from .queries_core import _StatsCoreQueriesMixin
from .queries_splits import _StatsSplitQueriesMixin
from .rosters import _RosterResolver
from .validators import (
    PROJECT,
    _parse_bool,
    validate_clip_id as _validate_clip_id,
    validate_safe_filename as _validate_safe_filename,
)


def _clone_json_obj(obj: Any) -> Any:
    """Fast recursive copy for JSON-primitive dicts/lists (avoids copy.deepcopy overhead)."""
    t = type(obj)
    if t is dict:
        return {k: _clone_json_obj(v) for k, v in obj.items()}
    if t is list:
        return [_clone_json_obj(v) for v in obj]
    return obj


class StatsEngine(
    _StatsIngestMixin,
    _StatsCoreQueriesMixin,
    _StatsSplitQueriesMixin,
    _StatsCardExportMixin,
    _StatsClipExportMixin,
):
    """Deterministic SQLite read-only analytics engine over BasketVision exports."""

    def __init__(self, repo_root: str | Path | None = None) -> None:
        self.repo_root: Path = (
            Path(repo_root).resolve()
            if repo_root is not None
            else PROJECT
        )
        self.bin_dir: Path = self.repo_root / "bin"
        self.data_dir: Path = self.bin_dir / "data"
        self.cache_dir: Path = self.data_dir / "cache"
        self.rosters_cache_dir: Path = self.cache_dir / "_rosters_cache"
        self.bridge_dir: Path = self.cache_dir / "_agent_bridge"
        self.cards_dir: Path = self.data_dir / "exports" / "stats_cards"
        self.stats_exports_dir: Path = self.data_dir / "exports" / "stats"
        self.clips_exports_dir: Path = self.data_dir / "exports" / "clips"
        self.db_path: Path = self.bridge_dir / "stats_index.sqlite3"
        self.exe_path: Path = self.bin_dir / "MiniProject.exe"

        self._write_lock = threading.RLock()
        self._header_lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._card_locks_guard = threading.Lock()
        self._card_locks: dict[str, threading.Lock] = {}
        self._ffmpeg_lock = threading.Lock()
        self._ffmpeg_probe_cache: dict[str, bool] = {}
        self._db_initialized = False
        self._db_ro_uri: str | None = None
        self._db_path_str: str = str(self.db_path)
        self._db_wal_str: str = self._db_path_str + "-wal"
        self._cache_root_resolved: Path | None = None
        self._db_generation: int = 0
        self._snapshot_local = threading.local()
        self._validated_clips: set[str] = set()
        self._ingested_mtime_cache: dict[str, tuple[tuple[Any, ...], float, int]] = {}
        self._query_cache: dict[tuple[Any, ...], tuple[tuple[Any, ...], Any]] = {}
        self._clip_frames_cache: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        self._roster = _RosterResolver(self.rosters_cache_dir, self.data_dir)
        self._header_cache: dict[str, tuple[float, int, dict[str, Any]]] = {}

    @contextmanager
    def snapshot_context(self) -> Iterator[None]:
        """Pin DB/source stat tokens for the duration of one consistent read batch/request.

        Zero TTL staleness: tokens are freshly read on entry, invalidated immediately on any
        in-process write (``_db_generation`` bump), and discarded when the context exits.
        """
        depth = getattr(self._snapshot_local, "depth", 0)
        if depth == 0:
            self._snapshot_local.gen = self._db_generation
            self._snapshot_local.db_tok = None
            self._snapshot_local.clip_toks = {}
        self._snapshot_local.depth = depth + 1
        try:
            yield
        finally:
            self._snapshot_local.depth = depth
            if depth == 0:
                self._snapshot_local.db_tok = None
                self._snapshot_local.clip_toks = {}

    def clear_query_cache(self) -> None:
        """Clear all in-memory query, frame-index, and ingestion verification caches."""
        with self._cache_lock:
            self._query_cache.clear()
            self._clip_frames_cache.clear()
            self._ingested_mtime_cache.clear()
            self._validated_clips.clear()
        if getattr(self._snapshot_local, "depth", 0) > 0:
            self._snapshot_local.db_tok = None
            self._snapshot_local.clip_toks = {}

    def _invalidate_caches_on_write(self) -> None:
        """Bump DB write generation and drop stale query/frame caches after a mutation."""
        with self._cache_lock:
            self._db_generation += 1
            self._query_cache.clear()
            self._clip_frames_cache.clear()
            self._ingested_mtime_cache.clear()
        if getattr(self._snapshot_local, "depth", 0) > 0:
            self._snapshot_local.gen = self._db_generation
            self._snapshot_local.db_tok = None
            self._snapshot_local.clip_toks = {}

    def _db_file_token(self) -> tuple[Any, ...]:
        """Direct stat-based token detecting in-process or external SQLite/WAL mutations (zero TTL lag)."""
        in_snap = getattr(self._snapshot_local, "depth", 0) > 0
        if in_snap:
            if getattr(self._snapshot_local, "gen", -1) == self._db_generation:
                cached = getattr(self._snapshot_local, "db_tok", None)
                if cached is not None:
                    return cached
            else:
                self._snapshot_local.gen = self._db_generation
                self._snapshot_local.db_tok = None
                self._snapshot_local.clip_toks = {}
        db_str = str(self.db_path)
        wal_str = db_str + "-wal"
        try:
            st = os.stat(db_str)
            db_sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            db_sig = (0, 0)
        try:
            wst = os.stat(wal_str)
            wal_sig = (wst.st_mtime_ns, wst.st_size)
        except OSError:
            wal_sig = (0, 0)
        tok = (self._db_generation, db_sig, wal_sig)
        if in_snap:
            self._snapshot_local.db_tok = tok
        return tok

    def _clip_state_token(self, cid: str) -> tuple[Any, ...]:
        """Combined DB + per-clip stats_index.json stat token for zero-stale caching."""
        in_snap = getattr(self._snapshot_local, "depth", 0) > 0
        if in_snap:
            if getattr(self._snapshot_local, "gen", -1) == self._db_generation:
                ctoks = getattr(self._snapshot_local, "clip_toks", None)
                if ctoks is not None and cid in ctoks:
                    return ctoks[cid]
            else:
                self._snapshot_local.gen = self._db_generation
                self._snapshot_local.db_tok = None
                self._snapshot_local.clip_toks = {}
        stats_str = str(self.cache_dir / cid / "stats_index.json")
        try:
            sst = os.stat(stats_str)
            src_sig = (sst.st_mtime_ns, sst.st_size)
        except OSError:
            src_sig = (0, 0)
        tok = (self._db_file_token(), src_sig)
        if in_snap:
            self._snapshot_local.clip_toks[cid] = tok
        return tok

    def _cache_get(self, key: tuple[Any, ...], token: tuple[Any, ...]) -> tuple[bool, Any]:
        with self._cache_lock:
            entry = self._query_cache.get(key)
            if entry is not None and entry[0] == token:
                return True, _clone_json_obj(entry[1])
        return False, None

    def _cache_put(self, key: tuple[Any, ...], token: tuple[Any, ...], value: Any) -> None:
        with self._cache_lock:
            if len(self._query_cache) >= 512:
                self._query_cache.clear()
            self._query_cache[key] = (token, _clone_json_obj(value))

    def validate_clip_id(self, clip_id: str) -> str:
        """Validate ``clip_id`` and ensure its cache path stays inside ``cache_dir``."""
        cleaned = _validate_clip_id(clip_id)
        cache_root = self._cache_root_resolved
        if cache_root is None:
            cache_root = self.cache_dir.resolve()
            if os.path.isdir(cache_root):
                self._cache_root_resolved = cache_root
        candidate = cache_root / cleaned
        if candidate.parent != cache_root:
            raise ValueError(f"clip_id escapes cache_dir: {clip_id!r}")
        with self._cache_lock:
            already_ok = cleaned in self._validated_clips
        if already_ok:
            return cleaned
        is_reparse = candidate.is_symlink() or (
            hasattr(candidate, "is_junction") and candidate.is_junction()
        )
        if is_reparse:
            if candidate.resolve().parent != cache_root:
                raise ValueError(f"clip_id escapes cache_dir: {clip_id!r}")
        elif os.path.isdir(candidate):
            with self._cache_lock:
                if len(self._validated_clips) >= 512:
                    self._validated_clips.clear()
                self._validated_clips.add(cleaned)
        return cleaned

    def validate_safe_filename(self, filename: str) -> str:
        """Validate a flat filename with no directory traversal."""
        return _validate_safe_filename(filename)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Strictly allowlisted tool dispatcher (zero eval, zero arbitrary SQL)."""
        if arguments is not None and not isinstance(arguments, dict):
            raise ValueError(f"Tool arguments must be a dict, got {type(arguments).__name__}")
        args = dict(arguments or {})
        tool_name = str(name or "").strip()

        def _req(key: str) -> Any:
            if key not in args or args[key] is None:
                raise ValueError(f"Missing required argument '{key}' for tool '{tool_name}'")
            return args[key]

        if tool_name == "list_cached_matches":
            return self.list_cached_matches()
        if tool_name == "get_match_summary":
            return self.get_match_summary(_req("clip_id"))
        if tool_name == "query_team_stats":
            return self.query_team_stats(
                clip_id=_req("clip_id"),
                team=args.get("team"),
                quarter=args.get("quarter"),
                segment_kind=args.get("segment_kind"),
            )
        if tool_name == "query_player_stats":
            return self.query_player_stats(
                clip_id=_req("clip_id"),
                team=args.get("team"),
                jersey=args.get("jersey"),
                name_query=args.get("name_query"),
                sort_by=args.get("sort_by", "distanceM"),
                limit=args.get("limit", 15),
            )
        if tool_name == "query_possessions":
            return self.query_possessions(
                clip_id=_req("clip_id"),
                offense_team=args.get("offense_team"),
                kind=args.get("kind"),
                min_duration_sec=args.get("min_duration_sec", 0.0),
                has_open_look=_parse_bool(args.get("has_open_look"), "has_open_look", default=None),
                sort_by=args.get("sort_by", "durationSec"),
                limit=args.get("limit", 10),
            )
        if tool_name == "compare_splits":
            return self.compare_splits(
                clip_id=_req("clip_id"),
                split_by=_req("split_by"),
                filter_a=args.get("filter_a"),
                filter_b=args.get("filter_b"),
            )
        if tool_name == "query_matchups":
            return self.query_matchups(
                clip_id=_req("clip_id"),
                offense_jersey=args.get("offense_jersey"),
                defender_jersey=args.get("defender_jersey"),
                min_sec=args.get("min_sec", 3.0),
                limit=args.get("limit", 15),
            )
        if tool_name == "compare_across_matches":
            return self.compare_across_matches(
                clip_ids=args.get("clip_ids"),
                team_code=args.get("team_code"),
                metric=args.get("metric", "meanSpacingM"),
            )
        if tool_name == "render_evidence_card":
            return self.render_evidence_card(
                clip_id=_req("clip_id"),
                frame_index=_req("frame_index"),
                guard=bool(_parse_bool(args.get("guard", True), "guard", default=True)),
                matchup_jerseys=args.get("matchup_jerseys"),
            )
        if tool_name == "export_stats_table":
            return self.export_stats_table(
                clip_id=args.get("clip_id"),
                query_type=args.get("query_type", "match_summary"),
                fmt=args.get("fmt", "csv"),
                params=args.get("params"),
            )

        raise ValueError(f"Unknown or disallowed tool: {name!r}")
