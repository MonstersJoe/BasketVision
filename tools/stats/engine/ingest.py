"""SQLite connection management, match discovery, export, and ingestion mixin."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time
from typing import Any, Iterator

from .rosters import _RosterResolver
from .schemas import _SCHEMA_SQL
from .validators import (
    _SEGMENT_KIND_MAP,
    _atomic_write_text,
    _canonicalize_jersey,
    _get_subprocess_module,
    _normalize_half,
    _parse_iso_date,
    _round_opt,
    _safe_float,
    _safe_int,
)


class _StatsIngestMixin:
    """Discovery, subprocess stats export, SQLite ingestion, and row mapping helpers."""

    # -----------------------------------------------------------------------
    # Path & SQLite management
    # -----------------------------------------------------------------------

    def _clip_dir(self, clip_id: str) -> Path:
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        return self.cache_dir / cid  # type: ignore[attr-defined]

    def _stats_json_path(self, clip_id: str) -> Path:
        return self._clip_dir(clip_id) / "stats_index.json"

    def _ensure_db_schema(self) -> None:
        if self._db_initialized and os.path.isfile(self.db_path):  # type: ignore[attr-defined]
            return
        with self._write_lock:  # type: ignore[attr-defined]
            if self._db_initialized and os.path.isfile(self.db_path):  # type: ignore[attr-defined]
                return
            self.bridge_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)  # type: ignore[attr-defined]
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA temp_store=MEMORY;")
                conn.execute("PRAGMA cache_size=-32768;")
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()
            self._db_ro_uri = self.db_path.resolve().as_uri() + "?mode=ro"  # type: ignore[attr-defined]
            self._db_initialized = True

    @contextmanager
    def _db_conn(self, readonly: bool = True) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection that is always closed on exit (no Windows locks)."""
        self._ensure_db_schema()
        if readonly:
            uri = self._db_ro_uri or (self.db_path.resolve().as_uri() + "?mode=ro")  # type: ignore[attr-defined]
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute("PRAGMA query_only=ON;")
                yield conn
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)  # type: ignore[attr-defined]
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA temp_store=MEMORY;")
                conn.execute("PRAGMA cache_size=-32768;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # -----------------------------------------------------------------------
    # Discovery, export & ingestion
    # -----------------------------------------------------------------------

    def _read_stats_header_cached(
        self,
        stats_path: Path,
        db_row: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            st = stats_path.stat()
        except OSError:
            return {}
        key = str(stats_path)
        with self._header_lock:  # type: ignore[attr-defined]
            cached = self._header_cache.get(key)  # type: ignore[attr-defined]
            if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
                return cached[2]

        # Fast path: reuse SQLite matches metadata when source_mtime matches disk mtime
        if db_row is not None and abs(_safe_float(db_row.get("source_mtime"), -1.0) - st.st_mtime) <= 1e-6:
            hdr = {
                "schemaVersion": _safe_int(db_row.get("schema_version"), 1),
                "exportedAtUtc": str(db_row.get("exported_at_utc") or ""),
                "match": {
                    "title": str(db_row.get("title") or ""),
                    "video": str(db_row.get("video") or ""),
                    "gameDate": str(db_row.get("game_date") or ""),
                    "teamA": str(db_row.get("team_a") or ""),
                    "teamB": str(db_row.get("team_b") or ""),
                    "fps": _safe_float(db_row.get("fps"), 0.0),
                    "totalFrames": _safe_int(db_row.get("total_frames"), 0),
                    "durationSec": _safe_float(db_row.get("duration_sec"), 0.0),
                },
                "quality": {
                    "trustedPct": _safe_float(db_row.get("q_trusted_pct"), 0.0),
                    "resolvedBallCovPct": _safe_float(db_row.get("q_resolved_ball_cov_pct"), 0.0),
                },
                "sizeBytes": int(st.st_size),
            }
            with self._header_lock:  # type: ignore[attr-defined]
                self._header_cache[key] = (st.st_mtime, st.st_size, hdr)  # type: ignore[attr-defined]
            return hdr

        try:
            data = json.loads(stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        hdr = {
            "schemaVersion": _safe_int(data.get("schemaVersion"), 1),
            "exportedAtUtc": str(data.get("exportedAtUtc") or ""),
            "match": data.get("match") if isinstance(data.get("match"), dict) else {},
            "quality": data.get("quality") if isinstance(data.get("quality"), dict) else {},
            "sizeBytes": int(st.st_size),
        }
        with self._header_lock:  # type: ignore[attr-defined]
            self._header_cache[key] = (st.st_mtime, st.st_size, hdr)  # type: ignore[attr-defined]
        return hdr

    @staticmethod
    def _is_stats_stale(clip_dir: Path, stats_path: Path) -> bool:
        if not stats_path.is_file():
            return True
        try:
            stats_mtime = stats_path.stat().st_mtime
        except OSError:
            return True
        for dep in ("tracks.bvbin", "tracks.json", "entities.bvbin", "match.json"):
            p = clip_dir / dep
            if p.is_file():
                try:
                    if p.stat().st_mtime > stats_mtime + 1e-6:
                        return True
                except OSError:
                    pass
        return False

    def discover_matches(self) -> list[dict[str, Any]]:
        """Discover all cached matches in ``bin/data/cache`` plus any DB-ingested clips."""
        db_clips: dict[str, dict[str, Any]] = {}
        if self.db_path.is_file():  # type: ignore[attr-defined]
            try:
                with self._db_conn(readonly=True) as conn:
                    rows = conn.execute(
                        "SELECT clip_id, schema_version, source_mtime, title, video, game_date, "
                        "team_a, team_b, fps, total_frames, duration_sec, exported_at_utc, "
                        "q_trusted_pct, q_resolved_ball_cov_pct FROM matches"
                    ).fetchall()
                for r in rows:
                    db_clips[str(r["clip_id"])] = dict(r)
            except sqlite3.Error:
                pass

        found: dict[str, dict[str, Any]] = {}
        if self.cache_dir.is_dir():  # type: ignore[attr-defined]
            for entry in sorted(self.cache_dir.iterdir(), key=lambda p: p.name.lower()):  # type: ignore[attr-defined]
                if not entry.is_dir():
                    continue
                name = entry.name
                if name.startswith("_") or name.startswith("."):
                    continue
                try:
                    cid = self.validate_clip_id(name)  # type: ignore[attr-defined]
                except ValueError:
                    continue
                stats_path = entry / "stats_index.json"
                match_json_path = entry / "match.json"
                meta_json_path = entry / "meta.json"
                has_tracks = (entry / "tracks.bvbin").is_file() or (entry / "tracks.json").is_file()
                if not (stats_path.is_file() or has_tracks or match_json_path.is_file()):
                    continue

                match_meta: dict[str, Any] = {}
                if match_json_path.is_file():
                    try:
                        parsed = json.loads(match_json_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            match_meta = parsed
                    except (OSError, json.JSONDecodeError):
                        pass
                meta_info: dict[str, Any] = {}
                if meta_json_path.is_file():
                    try:
                        parsed = json.loads(meta_json_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            meta_info = parsed
                    except (OSError, json.JSONDecodeError):
                        pass

                has_stats = stats_path.is_file()
                stale = self._is_stats_stale(entry, stats_path)
                hdr = self._read_stats_header_cached(stats_path, db_clips.get(cid)) if has_stats else {}
                hdr_match = hdr.get("match") or {}
                hdr_qual = hdr.get("quality") or {}

                fps = _safe_float(
                    hdr_match.get("fps") or match_meta.get("fps") or meta_info.get("fps"), 0.0
                )
                total_frames = _safe_int(
                    hdr_match.get("totalFrames") or match_meta.get("totalFrames") or meta_info.get("frames"), 0
                )
                duration_sec = _safe_float(
                    hdr_match.get("durationSec") or match_meta.get("durationSec"),
                    (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0,
                )
                team_a = str(hdr_match.get("teamA") or match_meta.get("teamA") or "")
                team_b = str(hdr_match.get("teamB") or match_meta.get("teamB") or "")
                title = str(
                    hdr_match.get("title")
                    or match_meta.get("title")
                    or (f"{team_a} vs {team_b} ({cid})" if team_a and team_b else cid)
                )
                game_date = str(
                    hdr_match.get("gameDate")
                    or match_meta.get("gameDate")
                    or (_parse_iso_date(cid) or "")
                )
                video = str(hdr_match.get("video") or match_meta.get("video") or meta_info.get("src") or "")

                found[cid] = {
                    "clipId": cid,
                    "title": title,
                    "video": video,
                    "gameDate": game_date,
                    "teamA": team_a,
                    "teamB": team_b,
                    "fps": round(fps, 3),
                    "totalFrames": total_frames,
                    "durationSec": round(duration_sec, 2),
                    "hasTracks": has_tracks,
                    "hasStatsIndex": has_stats,
                    "statsFresh": bool(has_stats and not stale),
                    "statsStale": bool(has_stats and stale),
                    "ingestedInDb": cid in db_clips,
                    "exportedAtUtc": str(hdr.get("exportedAtUtc") or ""),
                    "trustedPct": _round_opt(_safe_float(hdr_qual.get("trustedPct")), 2) if hdr_qual else None,
                    "resolvedBallCovPct": (
                        _round_opt(_safe_float(hdr_qual.get("resolvedBallCovPct")), 2) if hdr_qual else None
                    ),
                    "statsSizeBytes": int(hdr.get("sizeBytes") or 0),
                }

        # Include synthetic / in-DB-only clips (e.g. ingested via ingest_json_dict(write_json=False))
        for cid, row in db_clips.items():
            if cid not in found:
                found[cid] = {
                    "clipId": cid,
                    "title": str(row["title"]),
                    "video": str(row["video"]),
                    "gameDate": str(row["game_date"]),
                    "teamA": str(row["team_a"]),
                    "teamB": str(row["team_b"]),
                    "fps": round(_safe_float(row["fps"]), 3),
                    "totalFrames": _safe_int(row["total_frames"]),
                    "durationSec": round(_safe_float(row["duration_sec"]), 2),
                    "hasTracks": False,
                    "hasStatsIndex": False,
                    "statsFresh": True,
                    "statsStale": False,
                    "ingestedInDb": True,
                    "exportedAtUtc": str(row["exported_at_utc"]),
                    "trustedPct": round(_safe_float(row["q_trusted_pct"]), 2),
                    "resolvedBallCovPct": round(_safe_float(row["q_resolved_ball_cov_pct"]), 2),
                    "statsSizeBytes": 0,
                }

        return sorted(found.values(), key=lambda m: (not m["hasStatsIndex"], m["clipId"].lower()))

    def _has_ingested_clip(self, clip_id: str) -> tuple[bool, float]:
        if not os.path.isfile(self.db_path):  # type: ignore[attr-defined]
            return False, -1.0
        db_tok = self._db_file_token()  # type: ignore[attr-defined]
        with self._cache_lock:  # type: ignore[attr-defined]
            cached = self._ingested_mtime_cache.get(clip_id)  # type: ignore[attr-defined]
            if cached is not None and cached[0] == db_tok:
                return True, cached[1]
        with self._db_conn(readonly=True) as conn:
            row = conn.execute(
                "SELECT source_mtime FROM matches WHERE clip_id = ?", (clip_id,)
            ).fetchone()
        if row is None:
            return False, -1.0
        sm = _safe_float(row["source_mtime"], 0.0)
        with self._cache_lock:  # type: ignore[attr-defined]
            self._ingested_mtime_cache[clip_id] = (db_tok, sm, -1)  # type: ignore[attr-defined]
        return True, sm

    def _ensure_ingested(self, clip_id: str) -> str:
        cid, _ = self._ensure_ingested_with_token(clip_id)
        return cid

    def _ensure_ingested_with_token(self, clip_id: str) -> tuple[str, tuple[Any, ...]]:
        """Ensure clip is ingested and return ``(cid, state_token)`` with a single stat pass."""
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        tok = self._clip_state_token(cid)  # type: ignore[attr-defined]
        db_tok, src_sig = tok
        has_json = src_sig[0] > 0 or src_sig[1] > 0
        fsize = int(src_sig[1]) if has_json else -1

        with self._cache_lock:  # type: ignore[attr-defined]
            cached = self._ingested_mtime_cache.get(cid)  # type: ignore[attr-defined]
            if cached is not None and cached[0] == db_tok:
                if not has_json:
                    return cid, tok
                if cached[2] == fsize and abs(cached[1] - (src_sig[0] / 1_000_000_000.0)) <= 1e-6:
                    return cid, tok

        stats_path = self._stats_json_path(cid)
        if has_json:
            try:
                st = os.stat(stats_path)
                mtime = st.st_mtime
                fsize = st.st_size
            except OSError:
                has_json = False
                mtime = -1.0
        if has_json:
            exists, db_mtime = self._has_ingested_clip(cid)
            if exists and abs(db_mtime - mtime) <= 1e-6:
                with self._cache_lock:  # type: ignore[attr-defined]
                    self._ingested_mtime_cache[cid] = (db_tok, db_mtime, fsize)  # type: ignore[attr-defined]
                return cid, tok
            with self._write_lock:  # type: ignore[attr-defined]
                try:
                    st2 = os.stat(stats_path)
                except OSError:
                    exists2, _ = self._has_ingested_clip(cid)
                    if exists2:
                        return cid, self._clip_state_token(cid)  # type: ignore[attr-defined]
                    raise FileNotFoundError(
                        f"stats_index.json not found for clip '{cid}'. "
                        f"Export it first with ensure_exported('{cid}') or MiniProject.exe --export-stats {cid}."
                    )
                mtime2 = st2.st_mtime
                exists2, db_mtime2 = self._has_ingested_clip(cid)
                if not exists2 or abs(db_mtime2 - mtime2) > 1e-6:
                    raw = json.loads(stats_path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict):
                        raise ValueError(f"Malformed stats_index.json for {cid}: expected JSON object")
                    self._ingest_dict_internal(cid, raw, source_mtime=mtime2)
                    tok2 = self._clip_state_token(cid)  # type: ignore[attr-defined]
                    with self._cache_lock:  # type: ignore[attr-defined]
                        self._ingested_mtime_cache[cid] = (tok2[0], mtime2, st2.st_size)  # type: ignore[attr-defined]
                    return cid, tok2
            return cid, self._clip_state_token(cid)  # type: ignore[attr-defined]

        exists, _ = self._has_ingested_clip(cid)
        if exists:
            return cid, tok
        raise FileNotFoundError(
            f"stats_index.json not found for clip '{cid}'. "
            f"Export it first with ensure_exported('{cid}') or MiniProject.exe --export-stats {cid}."
        )

    def ensure_exported(
        self,
        clip_id: str,
        force: bool = False,
        timeout_sec: float = 120.0,
    ) -> dict[str, Any]:
        """Ensure ``stats_index.json`` exists, is fresh, and is ingested into SQLite.

        When missing or stale (or ``force=True``), invokes
        ``bin/MiniProject.exe --export-stats <clip_id>`` from ``bin/``.
        """
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        clip_dir = self._clip_dir(cid)
        stats_path = self._stats_json_path(cid)

        if not force:
            if stats_path.is_file() and not self._is_stats_stale(clip_dir, stats_path):
                self._ensure_ingested(cid)
                return {
                    "ok": True,
                    "clipId": cid,
                    "status": "cached",
                    "exported": False,
                    "path": str(stats_path),
                    "bytes": int(stats_path.stat().st_size),
                }
            if not stats_path.is_file():
                in_db, _ = self._has_ingested_clip(cid)
                if in_db:
                    return {
                        "ok": True,
                        "clipId": cid,
                        "status": "in_db",
                        "exported": False,
                        "path": str(stats_path),
                        "bytes": 0,
                    }

        if not self.exe_path.is_file():  # type: ignore[attr-defined]
            raise FileNotFoundError(
                f"MiniProject.exe not found at {self.exe_path}; build the C++ project first."  # type: ignore[attr-defined]
            )
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"Cached clip directory not found: {clip_dir}")

        t0 = time.perf_counter()
        cmd = [str(self.exe_path), "--export-stats", cid]  # type: ignore[attr-defined]
        try:
            proc = _get_subprocess_module().run(
                cmd,
                cwd=str(self.bin_dir),  # type: ignore[attr-defined]
                capture_output=True,
                text=True,
                timeout=max(5.0, float(timeout_sec)),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"--export-stats timed out after {timeout_sec}s for {cid}") from exc

        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0 or not stats_path.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(
                f"MiniProject.exe --export-stats failed for '{cid}' (rc={proc.returncode}): {detail}"
            )

        self._ensure_ingested(cid)
        return {
            "ok": True,
            "clipId": cid,
            "status": "exported",
            "exported": True,
            "path": str(stats_path),
            "bytes": int(stats_path.stat().st_size),
            "elapsedSec": elapsed,
        }

    def export_missing_matches(
        self,
        timeout_sec: float = 120.0,
        include_stale: bool = True,
        lock_provider: Any = None,
    ) -> dict[str, Any]:
        """Sequentially export all cached matches lacking a fresh ``stats_index.json``."""
        t0 = time.perf_counter()
        matches = self.discover_matches()
        exported: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        for m in matches:
            cid = str(m.get("clipId") or "")
            if not cid:
                continue
            if m.get("statsFresh"):
                skipped.append({"clipId": cid, "reason": "already_fresh"})
                continue
            if not include_stale and m.get("hasStatsIndex"):
                skipped.append({"clipId": cid, "reason": "existing_stale"})
                continue
            if not m.get("hasTracks") and not m.get("hasStatsIndex"):
                skipped.append({"clipId": cid, "reason": "no_tracks"})
                continue

            force_flag = bool(m.get("statsStale"))
            try:
                if callable(lock_provider):
                    with lock_provider(cid):
                        res = self.ensure_exported(cid, force=force_flag, timeout_sec=timeout_sec)
                else:
                    res = self.ensure_exported(cid, force=force_flag, timeout_sec=timeout_sec)
                if res.get("exported"):
                    exported.append({
                        "clipId": cid,
                        "status": str(res.get("status") or "exported"),
                        "bytes": _safe_int(res.get("bytes"), 0),
                        "elapsedSec": _safe_float(res.get("elapsedSec"), 0.0),
                    })
                else:
                    skipped.append({
                        "clipId": cid,
                        "reason": str(res.get("status") or "cached"),
                    })
            except (FileNotFoundError, RuntimeError, TimeoutError, ValueError, OSError) as exc:
                failed.append({"clipId": cid, "error": str(exc)})

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        return {
            "ok": True,
            "exported": exported,
            "skipped": skipped,
            "failed": failed,
            "exportedCount": len(exported),
            "skippedCount": len(skipped),
            "failedCount": len(failed),
            "elapsedMs": elapsed_ms,
        }

    def ingest_json_dict(
        self,
        clip_id: str,
        data: dict[str, Any],
        write_json: bool = False,
    ) -> dict[str, Any]:
        """Ingest a ``stats_index.json`` dict into SQLite (optionally writing disk JSON)."""
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        if not isinstance(data, dict):
            raise ValueError("data must be a JSON object dict")

        source_mtime = 0.0
        stats_path = self._stats_json_path(cid)
        if write_json:
            payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            _atomic_write_text(stats_path, payload + "\n")
            source_mtime = stats_path.stat().st_mtime

        return self._ingest_dict_internal(cid, data, source_mtime=source_mtime)

    def _ingest_dict_internal(
        self,
        clip_id: str,
        data: dict[str, Any],
        source_mtime: float,
    ) -> dict[str, Any]:
        roster: _RosterResolver = self._roster  # type: ignore[attr-defined]
        roster.refresh()
        roster_memo: dict[tuple[str, str], tuple[str, bool | None]] = {}

        def _fast_roster(tcode_x: str, jersey_x: str) -> tuple[str, bool | None]:
            k_r = (tcode_x, jersey_x)
            hit_r = roster_memo.get(k_r)
            if hit_r is None:
                hit_r = roster.lookup_loaded(tcode_x, jersey_x, game_date=game_date)
                roster_memo[k_r] = hit_r
            return hit_r

        _isfinite = math.isfinite

        def _f(v: Any, default: float = 0.0) -> float:
            t = type(v)
            if t is float:
                return v if _isfinite(v) else default
            if t is int:
                return float(v)
            return _safe_float(v, default)

        def _i(v: Any, default: int = 0) -> int:
            t = type(v)
            if t is int:
                return v
            if t is float:
                return int(v) if _isfinite(v) else default
            return _safe_int(v, default)

        schema_version = _i(data.get("schemaVersion"), 1)
        exported_at = str(data.get("exportedAtUtc") or "")
        match = data.get("match") if isinstance(data.get("match"), dict) else {}
        quality = data.get("quality") if isinstance(data.get("quality"), dict) else {}
        teams_obj = data.get("teams") if isinstance(data.get("teams"), dict) else {}
        segments_raw = data.get("segments") if isinstance(data.get("segments"), list) else []
        players_raw = data.get("players") if isinstance(data.get("players"), list) else []
        matchups_raw = data.get("matchups") if isinstance(data.get("matchups"), list) else []

        team_a = str(match.get("teamA") or (teams_obj.get("A") or {}).get("code") or "A")
        team_b = str(match.get("teamB") or (teams_obj.get("B") or {}).get("code") or "B")
        game_date = str(match.get("gameDate") or _parse_iso_date(clip_id) or "")
        fps = _f(match.get("fps"), 59.94006)
        total_frames = _i(match.get("totalFrames"), _i(quality.get("totalFrames"), 0))
        duration_sec = _f(
            match.get("durationSec"),
            (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0,
        )
        title = str(match.get("title") or f"{team_a} vs {team_b} ({clip_id})")
        video = str(match.get("video") or "")
        court_spec = str(match.get("courtSpec") or "courts/nba.json")
        q3_start = _i(match.get("q3StartFrame"), -1)
        quarters = match.get("quarters") if isinstance(match.get("quarters"), list) else []
        quarters_json = json.dumps(quarters, ensure_ascii=False, allow_nan=False)

        team_rows: list[tuple[Any, ...]] = []
        for slot in ("A", "B"):
            td = teams_obj.get(slot)
            if not isinstance(td, dict):
                continue
            code = str(td.get("code") or (team_a if slot == "A" else team_b))
            team_rows.append((
                clip_id,
                slot,
                code,
                _i(td.get("liveFrames")),
                _i(td.get("offenseSegments")),
                _i(td.get("transitionSegments")),
                _i(td.get("secondChanceSegments")),
                _i(td.get("freeThrowSegments")),
                _f(td.get("offenseSec")),
                _f(td.get("meanWidthM")),
                _f(td.get("meanDepthM")),
                _f(td.get("meanAreaM2")),
                _f(td.get("meanSpacingM")),
                _f(td.get("meanCompactnessM")),
                _f(td.get("meanPaintCount")),
                _f(td.get("meanThreeCount")),
                _f(td.get("openLookFramePct")),
                _f(td.get("meanNearestDefM")),
            ))

        seg_rows: list[tuple[Any, ...]] = []
        on_court_rows: list[tuple[Any, ...]] = []
        seen_seg_ids: set[int] = set()
        max_seg_id = -1
        for idx, s in enumerate(segments_raw):
            if not isinstance(s, dict):
                continue
            s_get = s.get
            seg_id = _i(s_get("segId"), idx)
            if seg_id in seen_seg_ids:
                seg_id = max_seg_id + 1
            seen_seg_ids.add(seg_id)
            if seg_id > max_seg_id:
                max_seg_id = seg_id

            quarter = str(s_get("quarter") or "CLIP")
            half = _normalize_half(s_get("half"), quarter)
            off_team = str(s_get("offenseTeam") or "UNK").strip().upper()
            if off_team not in ("A", "B", "UNK"):
                off_team = "UNK"
            off_code = str(s_get("offenseCode") or (team_a if off_team == "A" else team_b if off_team == "B" else ""))
            kind_raw = str(s_get("kind") or "Possession").strip()
            kind = _SEGMENT_KIND_MAP.get(kind_raw.lower(), kind_raw or "Possession")

            raw_on_a = s_get("onCourtA")
            if raw_on_a:
                on_a_unique = sorted({v for x in raw_on_a if (v := _i(x, -1)) >= 0})
                for sid in on_a_unique:
                    on_court_rows.append((clip_id, seg_id, "A", sid))
                on_a_json = "[" + ", ".join(map(str, on_a_unique)) + "]"
            else:
                on_a_json = "[]"

            raw_on_b = s_get("onCourtB")
            if raw_on_b:
                on_b_unique = sorted({v for x in raw_on_b if (v := _i(x, -1)) >= 0})
                for sid in on_b_unique:
                    on_court_rows.append((clip_id, seg_id, "B", sid))
                on_b_json = "[" + ", ".join(map(str, on_b_unique)) + "]"
            else:
                on_b_json = "[]"

            sf_v = _i(s_get("startFrame"))
            seg_rows.append((
                clip_id,
                seg_id,
                _i(s_get("possessionId"), 0),
                str(s_get("label") or f"S{seg_id + 1:02d}"),
                kind,
                off_team,
                off_code,
                half,
                quarter,
                sf_v,
                _i(s_get("endFrame")),
                _i(s_get("peakFrame"), sf_v),
                _f(s_get("startSec")),
                _f(s_get("endSec")),
                _f(s_get("durationSec")),
                _i(s_get("trustedFrames")),
                _f(s_get("ballCovPct")),
                _f(s_get("widthM")),
                _f(s_get("depthM")),
                _f(s_get("areaM2")),
                _f(s_get("spacingM")),
                _f(s_get("compactnessM")),
                _f(s_get("paintCount")),
                _f(s_get("threeCount")),
                _i(s_get("openLookFrames")),
                _f(s_get("openLookPct")),
                _f(s_get("meanNearestDefM")),
                _i(s_get("primaryCarrierSid"), -1),
                _canonicalize_jersey(s_get("primaryCarrierJersey")),
                on_a_json,
                on_b_json,
            ))

        player_rows: list[tuple[Any, ...]] = []
        pq_rows: list[tuple[Any, ...]] = []
        sid_to_name: dict[int, str] = {}
        seen_sids: set[int] = set()
        for idx, p in enumerate(players_raw):
            if not isinstance(p, dict):
                continue
            p_get = p.get
            sid = _i(p_get("selectionId"), idx)
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            team = str(p_get("team") or "UNK").strip().upper()
            if team not in ("A", "B", "UNK"):
                team = "UNK"
            tcode = str(p_get("teamCode") or (team_a if team == "A" else team_b if team == "B" else ""))
            jersey = _canonicalize_jersey(p_get("jersey"))
            explicit_name = str(p_get("playerName") or p_get("name") or "").strip()
            roster_name, verified = _fast_roster(tcode, jersey)
            final_name = explicit_name or roster_name
            sid_to_name[sid] = final_name
            verified_int = None if verified is None else (1 if verified else 0)

            player_rows.append((
                clip_id,
                sid,
                team,
                tcode,
                jersey,
                final_name,
                verified_int,
                _i(p_get("activeFrames")),
                _f(p_get("activeSec")),
                _f(p_get("distanceM")),
                _f(p_get("speedMps")),
                _f(p_get("maxSpeedMps")),
                _i(p_get("sprintCount")),
                _f(p_get("paintPct")),
                _f(p_get("threePct")),
                _f(p_get("cornerPct")),
                _f(p_get("ballCarrySec")),
                _i(p_get("offenseFrames")),
                _i(p_get("openLookFrames")),
                _f(p_get("openLookPct")),
                _f(p_get("meanNearestDefM")),
            ))

            by_q = p_get("byQuarter") if isinstance(p_get("byQuarter"), list) else []
            seen_q: set[str] = set()
            for qrow in by_q:
                if not isinstance(qrow, dict):
                    continue
                q_get = qrow.get
                qname = str(q_get("quarter") or "CLIP")
                if qname in seen_q:
                    continue
                seen_q.add(qname)
                pq_rows.append((
                    clip_id,
                    sid,
                    qname,
                    _normalize_half(q_get("half"), qname),
                    _f(q_get("activeSec")),
                    _f(q_get("distanceM")),
                    _f(q_get("speedMps")),
                    _i(q_get("sprintCount")),
                    _f(q_get("ballCarrySec")),
                    _f(q_get("openLookPct")),
                ))

        matchup_rows: list[tuple[Any, ...]] = []
        for idx, m in enumerate(matchups_raw):
            if not isinstance(m, dict):
                continue
            m_get = m.get
            off_sid = _i(m_get("offenseSid"), -1)
            def_sid = _i(m_get("defenderSid"), -1)
            off_team = str(m_get("offenseTeam") or "UNK").strip().upper()
            def_team = str(m_get("defenderTeam") or "UNK").strip().upper()
            off_j = _canonicalize_jersey(m_get("offenseJersey"))
            def_j = _canonicalize_jersey(m_get("defenderJersey"))
            off_code = team_a if off_team == "A" else team_b if off_team == "B" else ""
            def_code = team_a if def_team == "A" else team_b if def_team == "B" else ""
            off_name = sid_to_name.get(off_sid) or _fast_roster(off_code, off_j)[0]
            def_name = sid_to_name.get(def_sid) or _fast_roster(def_code, def_j)[0]
            raw_samples = m_get("sampleFrames")
            if raw_samples:
                samples = [v for x in raw_samples if (v := _i(x, -1)) >= 0]
                samples_json = "[" + ", ".join(map(str, samples)) + "]"
            else:
                samples_json = "[]"

            matchup_rows.append((
                clip_id,
                idx,
                off_sid,
                off_team,
                off_j,
                off_name,
                def_sid,
                def_team,
                def_j,
                def_name,
                _i(m_get("sharedFrames")),
                _f(m_get("sharedSec")),
                _f(m_get("meanDistM")),
                _f(m_get("minDistM")),
                _i(m_get("openLookFrames")),
                _f(m_get("openLookPct")),
                _i(m_get("screenCloseCount")),
                _i(m_get("paintEntryCount")),
                samples_json,
            ))

        with self._write_lock:  # type: ignore[attr-defined]
            with self._db_conn(readonly=False) as conn:
                existed = conn.execute(
                    "SELECT 1 FROM matches WHERE clip_id = ? LIMIT 1", (clip_id,)
                ).fetchone() is not None
                if existed:
                    for tbl in ("teams", "segments", "segment_on_court", "players", "player_quarters", "matchups", "matches"):
                        conn.execute(f"DELETE FROM {tbl} WHERE clip_id = ?", (clip_id,))

                conn.execute(
                    """
                    INSERT INTO matches (
                        clip_id, schema_version, exported_at_utc, source_mtime,
                        title, video, game_date, team_a, team_b, court_spec,
                        fps, total_frames, duration_sec, q3_start_frame, quarters_json,
                        q_total_frames, q_trusted_frames, q_trusted_pct, q_live_frames,
                        q_dead_ball_frames, q_raw_ball_cov_pct, q_resolved_ball_cov_pct,
                        q_dead_ball_overlap, q_untrusted_overlap, q_jumps_over_35m
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clip_id,
                        schema_version,
                        exported_at,
                        source_mtime,
                        title,
                        video,
                        game_date,
                        team_a,
                        team_b,
                        court_spec,
                        fps,
                        total_frames,
                        duration_sec,
                        q3_start,
                        quarters_json,
                        _safe_int(quality.get("totalFrames"), total_frames),
                        _safe_int(quality.get("trustedFrames")),
                        _safe_float(quality.get("trustedPct")),
                        _safe_int(quality.get("liveFrames")),
                        _safe_int(quality.get("deadBallFrames")),
                        _safe_float(quality.get("rawBallCovPct")),
                        _safe_float(quality.get("resolvedBallCovPct")),
                        _safe_int(quality.get("deadBallOverlap")),
                        _safe_int(quality.get("untrustedOverlap")),
                        _safe_int(quality.get("jumpsOver35m")),
                    ),
                )

                if team_rows:
                    conn.executemany(
                        """
                        INSERT INTO teams VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        team_rows,
                    )
                if seg_rows:
                    conn.executemany(
                        """
                        INSERT INTO segments VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        seg_rows,
                    )
                if on_court_rows:
                    conn.executemany(
                        "INSERT OR IGNORE INTO segment_on_court VALUES (?, ?, ?, ?)",
                        on_court_rows,
                    )
                if player_rows:
                    conn.executemany(
                        """
                        INSERT INTO players VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        player_rows,
                    )
                if pq_rows:
                    conn.executemany(
                        "INSERT INTO player_quarters VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        pq_rows,
                    )
                if matchup_rows:
                    conn.executemany(
                        """
                        INSERT INTO matchups VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        matchup_rows,
                    )
            self._invalidate_caches_on_write()  # type: ignore[attr-defined]
            db_tok = self._db_file_token()  # type: ignore[attr-defined]
            with self._cache_lock:  # type: ignore[attr-defined]
                self._ingested_mtime_cache[clip_id] = (db_tok, float(source_mtime), -1)  # type: ignore[attr-defined]

        return {
            "ok": True,
            "clipId": clip_id,
            "teams": len(team_rows),
            "segments": len(seg_rows),
            "players": len(player_rows),
            "matchups": len(matchup_rows),
        }

    # -----------------------------------------------------------------------
    # Internal query helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _match_row_to_dicts(row: sqlite3.Row) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            quarters = json.loads(row["quarters_json"])
        except json.JSONDecodeError:
            quarters = []
        match_d = {
            "clipId": str(row["clip_id"]),
            "schemaVersion": int(row["schema_version"]),
            "exportedAtUtc": str(row["exported_at_utc"]),
            "title": str(row["title"]),
            "video": str(row["video"]),
            "gameDate": str(row["game_date"]),
            "teamA": str(row["team_a"]),
            "teamB": str(row["team_b"]),
            "courtSpec": str(row["court_spec"]),
            "fps": round(_safe_float(row["fps"]), 3),
            "totalFrames": int(row["total_frames"]),
            "durationSec": round(_safe_float(row["duration_sec"]), 2),
            "q3StartFrame": int(row["q3_start_frame"]),
            "quarters": quarters,
        }
        quality_d = {
            "totalFrames": int(row["q_total_frames"]),
            "trustedFrames": int(row["q_trusted_frames"]),
            "trustedPct": round(_safe_float(row["q_trusted_pct"]), 2),
            "liveFrames": int(row["q_live_frames"]),
            "deadBallFrames": int(row["q_dead_ball_frames"]),
            "rawBallCovPct": round(_safe_float(row["q_raw_ball_cov_pct"]), 2),
            "resolvedBallCovPct": round(_safe_float(row["q_resolved_ball_cov_pct"]), 2),
            "deadBallOverlap": int(row["q_dead_ball_overlap"]),
            "untrustedOverlap": int(row["q_untrusted_overlap"]),
            "jumpsOver35m": int(row["q_jumps_over_35m"]),
        }
        return match_d, quality_d

    @staticmethod
    def _team_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "team": str(row["team"]),
            "code": str(row["code"]),
            "liveFrames": int(row["live_frames"]),
            "offenseSegments": int(row["offense_segments"]),
            "transitionSegments": int(row["transition_segments"]),
            "secondChanceSegments": int(row["second_chance_segments"]),
            "freeThrowSegments": int(row["free_throw_segments"]),
            "offenseSec": round(_safe_float(row["offense_sec"]), 2),
            "meanWidthM": round(_safe_float(row["mean_width_m"]), 3),
            "meanDepthM": round(_safe_float(row["mean_depth_m"]), 3),
            "meanAreaM2": round(_safe_float(row["mean_area_m2"]), 2),
            "meanSpacingM": round(_safe_float(row["mean_spacing_m"]), 3),
            "meanCompactnessM": round(_safe_float(row["mean_compactness_m"]), 3),
            "meanPaintCount": round(_safe_float(row["mean_paint_count"]), 3),
            "meanThreeCount": round(_safe_float(row["mean_three_count"]), 3),
            "openLookFramePct": round(_safe_float(row["open_look_frame_pct"]), 2),
            "meanNearestDefM": round(_safe_float(row["mean_nearest_def_m"]), 3),
        }

    @staticmethod
    def _player_display(team_code: str, jersey: str, name: str, sid: int) -> str:
        prefix = f"{team_code} " if team_code else ""
        if name and jersey:
            return f"{name} ({prefix}#{jersey})".strip()
        if name:
            return f"{name} ({prefix}SID:{sid})".strip()
        if jersey:
            return f"{prefix}#{jersey}".strip()
        return f"{prefix}SID:{sid}".strip()

    @classmethod
    def _player_row_to_dict(
        cls,
        row: sqlite3.Row,
        by_quarter: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        verified_raw = row["roster_verified"]
        verified = None if verified_raw is None else bool(verified_raw)
        tcode = str(row["team_code"])
        jersey = str(row["jersey"])
        pname = str(row["player_name"])
        sid = int(row["selection_id"])
        return {
            "selectionId": sid,
            "team": str(row["team"]),
            "teamCode": tcode,
            "jersey": jersey,
            "playerName": pname,
            "displayName": cls._player_display(tcode, jersey, pname, sid),
            "rosterVerified": verified,
            "activeFrames": int(row["active_frames"]),
            "activeSec": round(_safe_float(row["active_sec"]), 2),
            "distanceM": round(_safe_float(row["distance_m"]), 2),
            "speedMps": round(_safe_float(row["speed_mps"]), 3),
            "maxSpeedMps": round(_safe_float(row["max_speed_mps"]), 3),
            "sprintCount": int(row["sprint_count"]),
            "paintPct": round(_safe_float(row["paint_pct"]), 2),
            "threePct": round(_safe_float(row["three_pct"]), 2),
            "cornerPct": round(_safe_float(row["corner_pct"]), 2),
            "ballCarrySec": round(_safe_float(row["ball_carry_sec"]), 2),
            "offenseFrames": int(row["offense_frames"]),
            "openLookFrames": int(row["open_look_frames"]),
            "openLookPct": round(_safe_float(row["open_look_pct"]), 2),
            "meanNearestDefM": round(_safe_float(row["mean_nearest_def_m"]), 3),
            "byQuarter": by_quarter if by_quarter is not None else [],
        }

    @staticmethod
    def _resolve_team_slot(match_row: sqlite3.Row, team_arg: str | None) -> str | None:
        from .validators import _normalize_team_code

        if team_arg is None:
            return None
        s = str(team_arg).strip().upper()
        if not s or s == "ALL":
            return None
        if s in ("A", "TEAMA", "TEAM_A"):
            return "A"
        if s in ("B", "TEAMB", "TEAM_B"):
            return "B"
        if s in ("UNK", "UNKNOWN"):
            return "UNK"
        norm = _normalize_team_code(s)
        ta = _normalize_team_code(str(match_row["team_a"]))
        tb = _normalize_team_code(str(match_row["team_b"]))
        if ta and norm == ta:
            return "A"
        if tb and norm == tb:
            return "B"
        raise ValueError(
            f"Unknown team {team_arg!r} for clip '{match_row['clip_id']}' "
            f"(expected 'A', 'B', '{match_row['team_a']}', or '{match_row['team_b']}')"
        )

    @staticmethod
    def _normalize_kind_arg(kind: str | None) -> str | None:
        if kind is None:
            return None
        s = str(kind).strip()
        if not s:
            return None
        low = s.lower()
        if low == "all":
            return "ALL"
        mapped = _SEGMENT_KIND_MAP.get(low)
        if mapped is None:
            raise ValueError(
                f"Invalid segment kind {kind!r}; expected one of {sorted(set(_SEGMENT_KIND_MAP.values()))}"
            )
        return mapped

    @staticmethod
    def _aggregate_segments_sql(
        conn: sqlite3.Connection,
        where_sql: str,
        params: list[Any] | tuple[Any, ...],
        order_sql: str = "",
        alias: str = "",
    ) -> tuple[dict[str, Any], list[sqlite3.Row]]:
        """Compute exact weighted tactical aggregates directly inside SQLite + fetch up to 5 sample rows."""
        p = f"{alias}." if alias else ""
        w_expr = (
            f"CASE WHEN {p}trusted_frames > 0 THEN CAST({p}trusted_frames AS REAL) "
            f"WHEN {p}duration_sec > 0.001 THEN {p}duration_sec ELSE 0.001 END"
        )
        from_sql = f"segments {alias}" if alias else "segments"
        agg_row = conn.execute(
            f"SELECT COUNT(*), "
            f"SUM(CASE WHEN {p}duration_sec > 0.0 THEN {p}duration_sec ELSE 0.0 END), "
            f"SUM(CASE WHEN {p}trusted_frames > 0 THEN {p}trusted_frames ELSE 0 END), "
            f"SUM(CASE WHEN {p}open_look_frames > 0 THEN {p}open_look_frames ELSE 0 END), "
            f"SUM({w_expr}), "
            f"SUM({p}width_m * ({w_expr})), "
            f"SUM({p}depth_m * ({w_expr})), "
            f"SUM({p}area_m2 * ({w_expr})), "
            f"SUM({p}spacing_m * ({w_expr})), "
            f"SUM({p}compactness_m * ({w_expr})), "
            f"SUM({p}paint_count * ({w_expr})), "
            f"SUM({p}three_count * ({w_expr})), "
            f"SUM({p}open_look_pct * ({w_expr})), "
            f"SUM({p}mean_nearest_def_m * ({w_expr})), "
            f"SUM({p}ball_cov_pct * ({w_expr})) "
            f"FROM {from_sql} WHERE {where_sql}",
            params,
        ).fetchone()
        n = int(agg_row[0] or 0) if agg_row is not None else 0
        if n == 0:
            return _StatsIngestMixin._aggregate_segment_rows([]), []

        ord_clause = f" ORDER BY {order_sql}" if order_sql else ""
        sample_rows = conn.execute(
            f"SELECT {p}seg_id, {p}label, {p}start_frame, {p}end_frame, {p}peak_frame "
            f"FROM {from_sql} WHERE {where_sql}{ord_clause} LIMIT 5",
            params,
        ).fetchall()

        total_sec = float(agg_row[1] or 0.0)
        total_trusted = int(agg_row[2] or 0)
        total_open_frames = int(agg_row[3] or 0)
        w_sum = float(agg_row[4] or 0.0)
        denom = w_sum if w_sum > 0.0 else 1.0
        open_pct = (100.0 * total_open_frames / total_trusted) if total_trusted > 0 else (float(agg_row[12] or 0.0) / denom)
        return {
            "empty": False,
            "segmentCount": n,
            "offenseSec": round(total_sec, 2),
            "trustedFrames": total_trusted,
            "meanDurationSec": round(total_sec / n, 2),
            "meanWidthM": round(float(agg_row[5] or 0.0) / denom, 3),
            "meanDepthM": round(float(agg_row[6] or 0.0) / denom, 3),
            "meanAreaM2": round(float(agg_row[7] or 0.0) / denom, 2),
            "meanSpacingM": round(float(agg_row[8] or 0.0) / denom, 3),
            "meanCompactnessM": round(float(agg_row[9] or 0.0) / denom, 3),
            "meanPaintCount": round(float(agg_row[10] or 0.0) / denom, 3),
            "meanThreeCount": round(float(agg_row[11] or 0.0) / denom, 3),
            "openLookFrames": total_open_frames,
            "openLookPct": round(open_pct, 2),
            "meanNearestDefM": round(float(agg_row[13] or 0.0) / denom, 3),
            "meanBallCovPct": round(float(agg_row[14] or 0.0) / denom, 2),
            "sampleFrames": [int(r["peak_frame"]) for r in sample_rows],
        }, sample_rows

    @staticmethod
    def _aggregate_segment_rows(rows: list[sqlite3.Row]) -> dict[str, Any]:
        """Compute frame/duration-weighted tactical means over segment rows (ZeroDivision-safe)."""
        n = len(rows)
        if n == 0:
            return {
                "empty": True,
                "segmentCount": 0,
                "offenseSec": 0.0,
                "trustedFrames": 0,
                "meanDurationSec": 0.0,
                "meanWidthM": 0.0,
                "meanDepthM": 0.0,
                "meanAreaM2": 0.0,
                "meanSpacingM": 0.0,
                "meanCompactnessM": 0.0,
                "meanPaintCount": 0.0,
                "meanThreeCount": 0.0,
                "openLookFrames": 0,
                "openLookPct": 0.0,
                "meanNearestDefM": 0.0,
                "meanBallCovPct": 0.0,
                "sampleFrames": [],
            }

        total_sec = 0.0
        total_trusted = 0
        total_open_frames = 0
        w_sum = 0.0
        acc = {
            "width_m": 0.0,
            "depth_m": 0.0,
            "area_m2": 0.0,
            "spacing_m": 0.0,
            "compactness_m": 0.0,
            "paint_count": 0.0,
            "three_count": 0.0,
            "open_look_pct": 0.0,
            "mean_nearest_def_m": 0.0,
            "ball_cov_pct": 0.0,
        }
        sample_frames: list[int] = []
        for r in rows:
            dur = max(0.0, _safe_float(r["duration_sec"]))
            tf = max(0, _safe_int(r["trusted_frames"]))
            weight = float(tf) if tf > 0 else max(dur, 0.001)
            total_sec += dur
            total_trusted += tf
            total_open_frames += max(0, _safe_int(r["open_look_frames"]))
            w_sum += weight
            for k in acc:
                acc[k] += _safe_float(r[k]) * weight
            if len(sample_frames) < 5:
                sample_frames.append(int(r["peak_frame"]))

        denom = w_sum if w_sum > 0.0 else 1.0
        open_pct = (100.0 * total_open_frames / total_trusted) if total_trusted > 0 else (acc["open_look_pct"] / denom)
        return {
            "empty": False,
            "segmentCount": n,
            "offenseSec": round(total_sec, 2),
            "trustedFrames": total_trusted,
            "meanDurationSec": round(total_sec / n, 2),
            "meanWidthM": round(acc["width_m"] / denom, 3),
            "meanDepthM": round(acc["depth_m"] / denom, 3),
            "meanAreaM2": round(acc["area_m2"] / denom, 2),
            "meanSpacingM": round(acc["spacing_m"] / denom, 3),
            "meanCompactnessM": round(acc["compactness_m"] / denom, 3),
            "meanPaintCount": round(acc["paint_count"] / denom, 3),
            "meanThreeCount": round(acc["three_count"] / denom, 3),
            "openLookFrames": total_open_frames,
            "openLookPct": round(open_pct, 2),
            "meanNearestDefM": round(acc["mean_nearest_def_m"] / denom, 3),
            "meanBallCovPct": round(acc["ball_cov_pct"] / denom, 2),
            "sampleFrames": sample_frames,
        }
