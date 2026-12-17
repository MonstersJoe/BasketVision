"""Core read-only query tools (match summary, team, player, possessions, annotations, snapshot)."""

from __future__ import annotations

from bisect import bisect_right
import json
import sqlite3
import time
from typing import Any

from .validators import (
    _PLAYER_SORT_COLUMNS,
    _POSSESSION_SORT_COLUMNS,
    _canonicalize_jersey,
    _escape_like,
    _format_mmss,
    _parse_bool,
    _safe_float,
    _safe_int,
)


class _StatsCoreQueriesMixin:
    """Core match, team, player, possession, annotation, and snapshot queries."""

    def list_cached_matches(self) -> dict[str, Any]:
        """Tool 1: List all cached matches and their stats export freshness."""
        matches = self.discover_matches()  # type: ignore[attr-defined]
        return {
            "ok": True,
            "count": len(matches),
            "matches": matches,
        }

    def get_match_summary(self, clip_id: str) -> dict[str, Any]:
        """Tool 2: Comprehensive match overview with teams, quality, top players, and top possessions."""
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        ckey = ("get_match_summary", cid)
        hit, cached = self._cache_get(ckey, tok)  # type: ignore[attr-defined]
        if hit:
            return cached

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            match_d, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            fps = max(1.0, _safe_float(mrow["fps"], 59.94006))

            team_rows = conn.execute(
                "SELECT * FROM teams WHERE clip_id = ? ORDER BY team ASC", (cid,)
            ).fetchall()
            teams_d = {str(r["team"]): self._team_row_to_dict(r) for r in team_rows}  # type: ignore[attr-defined]

            seg_counts = conn.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN kind != 'DeadBall' THEN 1 ELSE 0 END) AS live "
                "FROM segments WHERE clip_id = ?",
                (cid,),
            ).fetchone()
            player_count = int(
                conn.execute("SELECT COUNT(*) FROM players WHERE clip_id = ?", (cid,)).fetchone()[0]
            )
            matchup_count = int(
                conn.execute("SELECT COUNT(*) FROM matchups WHERE clip_id = ?", (cid,)).fetchone()[0]
            )

            prows = conn.execute(
                "SELECT * FROM players WHERE clip_id = ? "
                "ORDER BY distance_m DESC, active_sec DESC, selection_id ASC LIMIT 5",
                (cid,),
            ).fetchall()
            sids = [int(r["selection_id"]) for r in prows]
            by_q_map: dict[int, list[dict[str, Any]]] = {sid: [] for sid in sids}
            if sids:
                placeholders = ",".join("?" for _ in sids)
                qrows = conn.execute(
                    f"SELECT * FROM player_quarters WHERE clip_id = ? "
                    f"AND selection_id IN ({placeholders}) ORDER BY selection_id ASC, quarter ASC",
                    [cid, *sids],
                ).fetchall()
                for qr in qrows:
                    by_q_map[int(qr["selection_id"])].append({
                        "quarter": str(qr["quarter"]),
                        "half": str(qr["half"]),
                        "activeSec": round(_safe_float(qr["active_sec"]), 2),
                        "distanceM": round(_safe_float(qr["distance_m"]), 2),
                        "speedMps": round(_safe_float(qr["speed_mps"]), 3),
                        "sprintCount": int(qr["sprint_count"]),
                        "ballCarrySec": round(_safe_float(qr["ball_carry_sec"]), 2),
                        "openLookPct": round(_safe_float(qr["open_look_pct"]), 2),
                    })
            top_players = [
                self._player_row_to_dict(r, by_q_map.get(int(r["selection_id"]), []))  # type: ignore[attr-defined]
                for r in prows
            ]

            poss_rows = conn.execute(
                "SELECT * FROM segments WHERE clip_id = ? AND duration_sec >= 0.0 AND kind != 'DeadBall' "
                "ORDER BY duration_sec DESC, seg_id ASC LIMIT 5",
                (cid,),
            ).fetchall()
            player_names = {
                int(pr["selection_id"]): str(pr["player_name"])
                for pr in conn.execute(
                    "SELECT selection_id, player_name FROM players WHERE clip_id = ?", (cid,)
                ).fetchall()
            }

        poss_out, citations = self._format_possession_rows(cid, fps, poss_rows, player_names)
        res = {
            "ok": True,
            "clipId": cid,
            "match": match_d,
            "quality": quality_d,
            "teams": teams_d,
            "counts": {
                "segments": int(seg_counts["total"] or 0),
                "liveSegments": int(seg_counts["live"] or 0),
                "players": player_count,
                "matchups": matchup_count,
            },
            "topPlayers": top_players,
            "topPossessions": poss_out,
            "citations": citations,
        }
        self._cache_put(ckey, tok, res)  # type: ignore[attr-defined]
        return res

    def query_team_stats(
        self,
        clip_id: str,
        team: str | None = None,
        quarter: str | None = None,
        segment_kind: str | None = None,
    ) -> dict[str, Any]:
        """Tool 3: Team tactical metrics, optionally sliced by team, quarter/half, or segment kind."""
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        norm_kind = self._normalize_kind_arg(segment_kind)  # type: ignore[attr-defined]
        norm_quarter = str(quarter).strip().upper() if quarter else None
        ckey = ("query_team_stats", cid, str(team) if team is not None else None, norm_quarter, norm_kind)
        hit, cached = self._cache_get(ckey, tok)  # type: ignore[attr-defined]
        if hit:
            return cached

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            _, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            slot = self._resolve_team_slot(mrow, team)  # type: ignore[attr-defined]

            if norm_quarter is None and norm_kind is None:
                sql = "SELECT * FROM teams WHERE clip_id = ?"
                params: list[Any] = [cid]
                if slot is not None:
                    sql += " AND team = ?"
                    params.append(slot)
                sql += " ORDER BY team ASC"
                rows = conn.execute(sql, params).fetchall()
                teams_list = [self._team_row_to_dict(r) for r in rows]  # type: ignore[attr-defined]
                res = {
                    "ok": True,
                    "clipId": cid,
                    "source": "teams_table",
                    "filters": {"team": slot, "quarter": None, "segment_kind": None},
                    "teams": teams_list,
                    "quality": quality_d,
                }
                self._cache_put(ckey, tok, res)  # type: ignore[attr-defined]
                return res

            target_slots = [slot] if slot is not None else ["A", "B"]
            teams_out: list[dict[str, Any]] = []
            for sl in target_slots:
                where = ["clip_id = ?", "offense_team = ?"]
                qparams: list[Any] = [cid, sl]
                if norm_kind is not None and norm_kind != "ALL":
                    where.append("kind = ?")
                    qparams.append(norm_kind)
                elif norm_kind is None:
                    where.append("kind != 'DeadBall'")
                if norm_quarter in ("H1", "H2"):
                    where.append("half = ?")
                    qparams.append(norm_quarter)
                elif norm_quarter is not None:
                    where.append("UPPER(quarter) = ?")
                    qparams.append(norm_quarter)

                agg, _ = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, " AND ".join(where), qparams, order_sql="start_frame ASC"
                )
                code = str(mrow["team_a"] if sl == "A" else mrow["team_b"] if sl == "B" else "UNK")
                teams_out.append({
                    "team": sl,
                    "code": code,
                    "offenseSegments": agg["segmentCount"],
                    "offenseSec": agg["offenseSec"],
                    "trustedFrames": agg["trustedFrames"],
                    "meanWidthM": agg["meanWidthM"],
                    "meanDepthM": agg["meanDepthM"],
                    "meanAreaM2": agg["meanAreaM2"],
                    "meanSpacingM": agg["meanSpacingM"],
                    "meanCompactnessM": agg["meanCompactnessM"],
                    "meanPaintCount": agg["meanPaintCount"],
                    "meanThreeCount": agg["meanThreeCount"],
                    "openLookFramePct": agg["openLookPct"],
                    "meanNearestDefM": agg["meanNearestDefM"],
                    "empty": agg["empty"],
                })

        res = {
            "ok": True,
            "clipId": cid,
            "source": "segments_weighted",
            "filters": {"team": slot, "quarter": norm_quarter, "segment_kind": norm_kind},
            "teams": teams_out,
            "quality": quality_d,
        }
        self._cache_put(ckey, tok, res)  # type: ignore[attr-defined]
        return res

    def query_player_stats(
        self,
        clip_id: str,
        team: str | None = None,
        jersey: str | None = None,
        name_query: str | None = None,
        sort_by: str = "distanceM",
        limit: int = 15,
    ) -> dict[str, Any]:
        """Tool 4: Per-player metrics with roster name enrichment and by-quarter breakdown."""
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        sort_key = str(sort_by or "distanceM").strip().lower()
        if sort_key not in _PLAYER_SORT_COLUMNS:
            raise ValueError(
                f"Invalid sort_by {sort_by!r}; allowed: {sorted(_PLAYER_SORT_COLUMNS.keys())}"
            )
        order_col, order_dir = _PLAYER_SORT_COLUMNS[sort_key]
        lim = max(1, min(200, _safe_int(limit, 15)))
        norm_j = _canonicalize_jersey(jersey) if jersey is not None else ""
        nq_norm = str(name_query).strip() if name_query else None
        ckey = ("query_player_stats", cid, str(team) if team is not None else None, norm_j, nq_norm, sort_by, lim)
        hit, cached = self._cache_get(ckey, tok)  # type: ignore[attr-defined]
        if hit:
            return cached

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            _, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            slot = self._resolve_team_slot(mrow, team)  # type: ignore[attr-defined]

            where = ["clip_id = ?"]
            params: list[Any] = [cid]
            if slot is not None:
                where.append("team = ?")
                params.append(slot)
            if norm_j:
                where.append("jersey = ?")
                params.append(norm_j)
            if name_query is not None and str(name_query).strip():
                pattern = f"%{_escape_like(str(name_query).strip().lower())}%"
                where.append(
                    "(LOWER(player_name) LIKE ? ESCAPE '\\' OR LOWER(jersey) LIKE ? ESCAPE '\\' "
                    "OR LOWER(team_code) LIKE ? ESCAPE '\\')"
                )
                params.extend([pattern, pattern, pattern])

            sql = (
                f"SELECT * FROM players WHERE {' AND '.join(where)} "
                f"ORDER BY {order_col} {order_dir}, active_sec DESC, selection_id ASC LIMIT ?"
            )
            params.append(lim)
            prows = conn.execute(sql, params).fetchall()

            sids = [int(r["selection_id"]) for r in prows]
            by_q_map: dict[int, list[dict[str, Any]]] = {sid: [] for sid in sids}
            if sids:
                placeholders = ",".join("?" for _ in sids)
                qrows = conn.execute(
                    f"SELECT * FROM player_quarters WHERE clip_id = ? "
                    f"AND selection_id IN ({placeholders}) ORDER BY selection_id ASC, quarter ASC",
                    [cid, *sids],
                ).fetchall()
                for qr in qrows:
                    by_q_map[int(qr["selection_id"])].append({
                        "quarter": str(qr["quarter"]),
                        "half": str(qr["half"]),
                        "activeSec": round(_safe_float(qr["active_sec"]), 2),
                        "distanceM": round(_safe_float(qr["distance_m"]), 2),
                        "speedMps": round(_safe_float(qr["speed_mps"]), 3),
                        "sprintCount": int(qr["sprint_count"]),
                        "ballCarrySec": round(_safe_float(qr["ball_carry_sec"]), 2),
                        "openLookPct": round(_safe_float(qr["open_look_pct"]), 2),
                    })

        players_out = [
            self._player_row_to_dict(r, by_q_map.get(int(r["selection_id"]), []))  # type: ignore[attr-defined]
            for r in prows
        ]
        res = {
            "ok": True,
            "clipId": cid,
            "filters": {
                "team": slot,
                "jersey": norm_j or None,
                "name_query": nq_norm,
                "sort_by": sort_by,
                "limit": lim,
            },
            "count": len(players_out),
            "players": players_out,
            "quality": quality_d,
        }
        self._cache_put(ckey, tok, res)  # type: ignore[attr-defined]
        return res

    @staticmethod
    def _format_possession_rows(
        cid: str,
        fps: float,
        rows: list[sqlite3.Row],
        player_names: dict[int, str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        poss_out: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        for r in rows:
            start_f = int(r["start_frame"])
            end_f = int(r["end_frame"])
            peak_f = int(r["peak_frame"])
            start_s = _safe_float(r["start_sec"], start_f / fps)
            end_s = _safe_float(r["end_sec"], end_f / fps)
            peak_s = peak_f / fps
            carrier_sid = int(r["primary_carrier_sid"])
            carrier_jersey = str(r["primary_carrier_jersey"])
            carrier_name = player_names.get(carrier_sid, "")
            cit = {
                "clipId": cid,
                "frameIndex": peak_f,
                "startFrame": start_f,
                "endFrame": end_f,
                "timeStr": _format_mmss(peak_s),
                "label": f"{r['label']} {r['offense_code']} {r['kind']} ({_format_mmss(peak_s)})",
                "segId": int(r["seg_id"]),
                "segLabel": str(r["label"]),
                "kind": str(r["kind"]),
                "offenseCode": str(r["offense_code"]),
                "selectSid": carrier_sid if carrier_sid >= 0 else None,
            }
            citations.append(cit)
            try:
                on_a = json.loads(r["on_court_a_json"])
            except json.JSONDecodeError:
                on_a = []
            try:
                on_b = json.loads(r["on_court_b_json"])
            except json.JSONDecodeError:
                on_b = []

            poss_out.append({
                "segId": int(r["seg_id"]),
                "possessionId": int(r["possession_id"]),
                "label": str(r["label"]),
                "kind": str(r["kind"]),
                "offenseTeam": str(r["offense_team"]),
                "offenseCode": str(r["offense_code"]),
                "half": str(r["half"]),
                "quarter": str(r["quarter"]),
                "startFrame": start_f,
                "endFrame": end_f,
                "peakFrame": peak_f,
                "startSec": round(start_s, 2),
                "endSec": round(end_s, 2),
                "durationSec": round(_safe_float(r["duration_sec"]), 2),
                "startTimeStr": _format_mmss(start_s),
                "endTimeStr": _format_mmss(end_s),
                "peakTimeStr": _format_mmss(peak_s),
                "trustedFrames": int(r["trusted_frames"]),
                "ballCovPct": round(_safe_float(r["ball_cov_pct"]), 2),
                "widthM": round(_safe_float(r["width_m"]), 3),
                "depthM": round(_safe_float(r["depth_m"]), 3),
                "areaM2": round(_safe_float(r["area_m2"]), 2),
                "spacingM": round(_safe_float(r["spacing_m"]), 3),
                "compactnessM": round(_safe_float(r["compactness_m"]), 3),
                "paintCount": round(_safe_float(r["paint_count"]), 3),
                "threeCount": round(_safe_float(r["three_count"]), 3),
                "openLookFrames": int(r["open_look_frames"]),
                "openLookPct": round(_safe_float(r["open_look_pct"]), 2),
                "meanNearestDefM": round(_safe_float(r["mean_nearest_def_m"]), 3),
                "primaryCarrierSid": carrier_sid,
                "primaryCarrierJersey": carrier_jersey,
                "primaryCarrierName": carrier_name,
                "onCourtA": on_a,
                "onCourtB": on_b,
                "citation": cit,
            })
        return poss_out, citations

    def query_possessions(
        self,
        clip_id: str,
        offense_team: str | None = None,
        kind: str | None = None,
        min_duration_sec: float = 0.0,
        has_open_look: bool | None = None,
        sort_by: str = "durationSec",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Tool 5: Query tactical possessions/segments with clickable frame citations."""
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        sort_key = str(sort_by or "durationSec").strip().lower()
        if sort_key not in _POSSESSION_SORT_COLUMNS:
            raise ValueError(
                f"Invalid sort_by {sort_by!r}; allowed: {sorted(_POSSESSION_SORT_COLUMNS.keys())}"
            )
        order_col, order_dir = _POSSESSION_SORT_COLUMNS[sort_key]
        norm_kind = self._normalize_kind_arg(kind)  # type: ignore[attr-defined]
        min_dur = max(0.0, _safe_float(min_duration_sec, 0.0))
        open_filter = _parse_bool(has_open_look, "has_open_look", default=None)
        lim = max(1, min(200, _safe_int(limit, 10)))
        ckey = (
            "query_possessions",
            cid,
            str(offense_team) if offense_team is not None else None,
            norm_kind,
            min_dur,
            open_filter,
            sort_by,
            lim,
        )
        hit, cached = self._cache_get(ckey, tok)  # type: ignore[attr-defined]
        if hit:
            return cached

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            _, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            fps = max(1.0, _safe_float(mrow["fps"], 59.94006))
            slot = self._resolve_team_slot(mrow, offense_team)  # type: ignore[attr-defined]

            where = ["clip_id = ?", "duration_sec >= ?"]
            params: list[Any] = [cid, min_dur]
            if slot is not None:
                where.append("offense_team = ?")
                params.append(slot)
            if norm_kind is None:
                where.append("kind != 'DeadBall'")
            elif norm_kind != "ALL":
                where.append("kind = ?")
                params.append(norm_kind)
            if open_filter is True:
                where.append("open_look_frames > 0")
            elif open_filter is False:
                where.append("open_look_frames = 0")

            sql = (
                f"SELECT * FROM segments WHERE {' AND '.join(where)} "
                f"ORDER BY {order_col} {order_dir}, seg_id ASC LIMIT ?"
            )
            params.append(lim)
            rows = conn.execute(sql, params).fetchall()

            player_names = {
                int(pr["selection_id"]): str(pr["player_name"])
                for pr in conn.execute(
                    "SELECT selection_id, player_name FROM players WHERE clip_id = ?", (cid,)
                ).fetchall()
            }

        poss_out, citations = self._format_possession_rows(cid, fps, rows, player_names)
        res = {
            "ok": True,
            "clipId": cid,
            "filters": {
                "offense_team": slot,
                "kind": norm_kind,
                "min_duration_sec": min_dur,
                "has_open_look": open_filter,
                "sort_by": sort_by,
                "limit": lim,
            },
            "count": len(poss_out),
            "possessions": poss_out,
            "citations": citations,
            "quality": quality_d,
        }
        self._cache_put(ckey, tok, res)  # type: ignore[attr-defined]
        return res

    # -----------------------------------------------------------------------
    # Per-clip annotations (bookmarks & chalkboard strokes) & frame context
    # -----------------------------------------------------------------------

    def get_clip_annotations(self, clip_id: str) -> dict[str, Any]:
        """Read per-clip bookmarks and chalkboard strokes from ``annotations.json`` safely.

        Handles missing, empty, or corrupt files gracefully without raising; rejects
        invalid or path-traversal ``clip_id`` with ``ValueError``.
        """
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        ann_path = self._clip_dir(cid) / "annotations.json"  # type: ignore[attr-defined]
        empty_base: dict[str, Any] = {
            "ok": True,
            "clipId": cid,
            "exists": False,
            "corrupt": False,
            "schemaVersion": 1,
            "updatedAtEpochMs": 0,
            "bookmarks": [],
            "strokes": [],
            "bookmarkCount": 0,
            "strokeCount": 0,
        }
        if not ann_path.is_file():
            return empty_base

        raw_bytes: bytes | None = None
        for attempt in range(5):
            try:
                size = ann_path.stat().st_size
                if size <= 0 or size > 4 * 1024 * 1024:
                    return {**empty_base, "exists": True, "corrupt": True, "error": "Invalid annotations.json size"}
                raw_bytes = ann_path.read_bytes()
                break
            except PermissionError:
                time.sleep(0.01 * (attempt + 1))
            except OSError:
                return {**empty_base, "exists": True, "corrupt": True, "error": "Unable to read annotations.json"}

        if raw_bytes is None:
            return {**empty_base, "exists": True, "corrupt": True, "error": "Unable to read annotations.json"}

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {**empty_base, "exists": True, "corrupt": True, "error": "Malformed annotations.json"}
        if not isinstance(parsed, dict):
            return {**empty_base, "exists": True, "corrupt": True, "error": "annotations.json root must be an object"}

        fps = self._resolve_clip_fps(cid)  # type: ignore[attr-defined]
        max_annotations = 4096
        bookmarks_out: list[dict[str, Any]] = []
        raw_bookmarks = parsed.get("bookmarks")
        if isinstance(raw_bookmarks, list):
            for item in raw_bookmarks:
                if len(bookmarks_out) >= max_annotations:
                    break
                if not isinstance(item, dict):
                    continue
                raw_f = item.get("frameIndex")
                if isinstance(raw_f, bool):
                    continue
                fidx = _safe_int(raw_f, -1)
                if fidx < 0:
                    continue
                raw_t = item.get("timeSec")
                fallback_sec = (fidx / fps) if fps > 0.0 else 0.0
                time_sec = (
                    max(0.0, _safe_float(raw_t, fallback_sec))
                    if (raw_t is not None and not isinstance(raw_t, bool))
                    else fallback_sec
                )
                label = " ".join(str(item.get("label") or "").split())
                bookmarks_out.append({
                    "frameIndex": fidx,
                    "timeSec": round(time_sec, 2),
                    "timeStr": _format_mmss(time_sec),
                    "label": label,
                })
        bookmarks_out.sort(key=lambda b: (b["frameIndex"], b["label"]))

        strokes_out: list[dict[str, Any]] = []
        raw_strokes = parsed.get("strokes")
        if isinstance(raw_strokes, list):
            for item in raw_strokes:
                if len(strokes_out) >= max_annotations:
                    break
                if not isinstance(item, dict):
                    continue
                sf = max(0, _safe_int(item.get("startFrame"), 0))
                ef = max(0, _safe_int(item.get("endFrame"), 0))
                if ef < sf:
                    sf, ef = ef, sf
                strokes_out.append({
                    "tool": str(item.get("tool") or "").strip(),
                    "startX": round(_safe_float(item.get("startX"), 0.0), 3),
                    "startY": round(_safe_float(item.get("startY"), 0.0), 3),
                    "endX": round(_safe_float(item.get("endX"), 0.0), 3),
                    "endY": round(_safe_float(item.get("endY"), 0.0), 3),
                    "startFrame": sf,
                    "endFrame": ef,
                    "colorTeam": str(item.get("colorTeam") or "UNK").strip().upper(),
                })

        return {
            "ok": True,
            "clipId": cid,
            "exists": True,
            "corrupt": False,
            "schemaVersion": _safe_int(parsed.get("schemaVersion"), 1),
            "updatedAtEpochMs": max(0, _safe_int(parsed.get("updatedAtEpochMs"), 0)),
            "bookmarks": bookmarks_out,
            "strokes": strokes_out,
            "bookmarkCount": len(bookmarks_out),
            "strokeCount": len(strokes_out),
        }

    def _get_clip_segment_index(self, cid: str, tok: tuple[Any, ...]) -> dict[str, Any]:
        """Build or reuse a lightweight O(log N) interval index with lazy per-segment detail caching."""
        with self._cache_lock:  # type: ignore[attr-defined]
            cached = self._clip_frames_cache.get(cid)  # type: ignore[attr-defined]
            if cached is not None and cached[0] == tok:
                return cached[1]

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            match_d, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            fps = max(1.0, _safe_float(mrow["fps"], 59.94006))

            conn.row_factory = None
            seg_tuples = conn.execute(
                "SELECT seg_id, label, kind, start_frame, end_frame, duration_sec "
                "FROM segments WHERE clip_id = ? ORDER BY start_frame ASC, seg_id ASC",
                (cid,),
            ).fetchall()
            conn.row_factory = sqlite3.Row
            team_rows = conn.execute(
                "SELECT * FROM teams WHERE clip_id = ?", (cid,)
            ).fetchall()
            player_rows = conn.execute(
                "SELECT selection_id, team, team_code, jersey, player_name FROM players WHERE clip_id = ?",
                (cid,),
            ).fetchall()

        teams_map = {str(r["team"]): self._team_row_to_dict(r) for r in team_rows}  # type: ignore[attr-defined]
        player_map: dict[int, dict[str, Any]] = {}
        for pr in player_rows:
            sid = int(pr["selection_id"])
            tcode = str(pr["team_code"])
            jersey = str(pr["jersey"])
            pname = str(pr["player_name"])
            player_map[sid] = {
                "selectionId": sid,
                "team": str(pr["team"]),
                "teamCode": tcode,
                "jersey": jersey,
                "playerName": pname,
                "displayName": self._player_display(tcode, jersey, pname, sid),  # type: ignore[attr-defined]
            }

        live_segs: list[dict[str, Any]] = []
        dead_segs: list[dict[str, Any]] = []
        for seg_id, lbl, kind, sf, ef, dur_s in seg_tuples:
            lbl_s = str(lbl)
            entry: dict[str, Any] = {
                "seg_id": int(seg_id),
                "label_upper": lbl_s.upper(),
                "start_frame": int(sf),
                "end_frame": int(ef),
            }
            if str(kind) == "DeadBall":
                entry["dead_info"] = {
                    "segId": int(seg_id),
                    "label": lbl_s,
                    "startFrame": int(sf),
                    "endFrame": int(ef),
                    "durationSec": round(_safe_float(dur_s), 2),
                }
                dead_segs.append(entry)
            else:
                live_segs.append(entry)

        def _build_index(items: list[dict[str, Any]]) -> tuple[list[int], list[int], list[int], list[int]]:
            starts = [e["start_frame"] for e in items]
            pref_max_end: list[int] = []
            cur_max = -10**12
            for e in items:
                if e["end_frame"] > cur_max:
                    cur_max = e["end_frame"]
                pref_max_end.append(cur_max)
            by_end_order = sorted(range(len(items)), key=lambda i: (items[i]["end_frame"], items[i]["seg_id"]))
            ends_sorted = [items[i]["end_frame"] for i in by_end_order]
            return starts, pref_max_end, by_end_order, ends_sorted

        live_starts, live_pmax, live_end_ord, live_ends_sorted = _build_index(live_segs)
        dead_starts, dead_pmax, _, _ = _build_index(dead_segs)

        idx_obj: dict[str, Any] = {
            "match": match_d,
            "quality": quality_d,
            "fps": fps,
            "teams_map": teams_map,
            "player_map": player_map,
            "live_segs": live_segs,
            "live_starts": live_starts,
            "live_pmax": live_pmax,
            "live_end_ord": live_end_ord,
            "live_ends_sorted": live_ends_sorted,
            "dead_segs": dead_segs,
            "dead_starts": dead_starts,
            "dead_pmax": dead_pmax,
            "seg_detail_cache": {},
        }
        with self._cache_lock:  # type: ignore[attr-defined]
            if len(self._clip_frames_cache) >= 32:  # type: ignore[attr-defined]
                self._clip_frames_cache.clear()  # type: ignore[attr-defined]
            self._clip_frames_cache[cid] = (tok, idx_obj)  # type: ignore[attr-defined]
        return idx_obj

    def _load_segment_detail(self, cid: str, idx_obj: dict[str, Any], seg_id: int) -> dict[str, Any]:
        """Lazily fetch & cache full parsed segment payload for a single ``seg_id``."""
        detail_cache: dict[int, dict[str, Any]] = idx_obj["seg_detail_cache"]
        hit = detail_cache.get(seg_id)
        if hit is not None:
            return hit

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            r = conn.execute(
                "SELECT * FROM segments WHERE clip_id = ? AND seg_id = ?", (cid, seg_id)
            ).fetchone()
        if r is None:
            raise FileNotFoundError(f"Segment {seg_id} not found for clip {cid}")

        match_d = idx_obj["match"]
        fps = idx_obj["fps"]
        teams_map = idx_obj["teams_map"]
        player_map = idx_obj["player_map"]

        try:
            on_a = [int(x) for x in json.loads(r["on_court_a_json"])]
        except (json.JSONDecodeError, TypeError, ValueError):
            on_a = []
        try:
            on_b = [int(x) for x in json.loads(r["on_court_b_json"])]
        except (json.JSONDecodeError, TypeError, ValueError):
            on_b = []

        def _resolve_lineup(sids: list[int], slot: str, code: str) -> list[dict[str, Any]]:
            out_l: list[dict[str, Any]] = []
            for sid_x in sids:
                info = player_map.get(sid_x)
                if info is not None:
                    out_l.append(dict(info))
                else:
                    out_l.append({
                        "selectionId": sid_x,
                        "team": slot,
                        "teamCode": code,
                        "jersey": "",
                        "playerName": "",
                        "displayName": self._player_display(code, "", "", sid_x),  # type: ignore[attr-defined]
                    })
            return out_l

        carrier_sid = int(r["primary_carrier_sid"])
        carrier_info = player_map.get(carrier_sid)
        carrier_jersey = str(r["primary_carrier_jersey"])
        carrier_name = carrier_info["playerName"] if carrier_info else ""
        carrier_disp = (
            carrier_info["displayName"]
            if carrier_info
            else (f"#{carrier_jersey}" if carrier_jersey else "--")
        )
        start_f, end_f, peak_f = int(r["start_frame"]), int(r["end_frame"]), int(r["peak_frame"])
        start_s = _safe_float(r["start_sec"], start_f / fps)
        end_s = _safe_float(r["end_sec"], end_f / fps)
        seg_d: dict[str, Any] = {
            "segId": int(r["seg_id"]),
            "possessionId": int(r["possession_id"]),
            "label": str(r["label"]),
            "kind": str(r["kind"]),
            "offenseTeam": str(r["offense_team"]),
            "offenseCode": str(r["offense_code"]),
            "half": str(r["half"]),
            "quarter": str(r["quarter"]),
            "startFrame": start_f,
            "endFrame": end_f,
            "peakFrame": peak_f,
            "startSec": round(start_s, 2),
            "endSec": round(end_s, 2),
            "durationSec": round(_safe_float(r["duration_sec"]), 2),
            "startTimeStr": _format_mmss(start_s),
            "endTimeStr": _format_mmss(end_s),
            "peakTimeStr": _format_mmss(peak_f / fps),
            "trustedFrames": int(r["trusted_frames"]),
            "ballCovPct": round(_safe_float(r["ball_cov_pct"]), 2),
            "widthM": round(_safe_float(r["width_m"]), 3),
            "depthM": round(_safe_float(r["depth_m"]), 3),
            "areaM2": round(_safe_float(r["area_m2"]), 2),
            "spacingM": round(_safe_float(r["spacing_m"]), 3),
            "compactnessM": round(_safe_float(r["compactness_m"]), 3),
            "paintCount": round(_safe_float(r["paint_count"]), 3),
            "threeCount": round(_safe_float(r["three_count"]), 3),
            "openLookFrames": int(r["open_look_frames"]),
            "openLookPct": round(_safe_float(r["open_look_pct"]), 2),
            "meanNearestDefM": round(_safe_float(r["mean_nearest_def_m"]), 3),
            "primaryCarrierSid": carrier_sid,
            "primaryCarrierJersey": carrier_jersey,
            "primaryCarrierName": carrier_name,
            "primaryCarrierDisplay": carrier_disp,
            "onCourtA": on_a,
            "onCourtB": on_b,
            "onCourtAPlayers": _resolve_lineup(on_a, "A", match_d["teamA"]),
            "onCourtBPlayers": _resolve_lineup(on_b, "B", match_d["teamB"]),
        }
        team_avg = teams_map.get(seg_d["offenseTeam"])
        delta_vs_avg: dict[str, float | None] = {}
        if team_avg is not None:
            for sk, tk in (
                ("widthM", "meanWidthM"),
                ("depthM", "meanDepthM"),
                ("areaM2", "meanAreaM2"),
                ("spacingM", "meanSpacingM"),
                ("paintCount", "meanPaintCount"),
                ("threeCount", "meanThreeCount"),
                ("openLookPct", "openLookFramePct"),
                ("meanNearestDefM", "meanNearestDefM"),
            ):
                delta_vs_avg[sk] = round(_safe_float(seg_d[sk]) - _safe_float(team_avg.get(tk)), 3)
        payload = {
            "seg_dict": seg_d,
            "team_avg": team_avg,
            "delta_vs_avg": delta_vs_avg,
        }
        with self._cache_lock:  # type: ignore[attr-defined]
            detail_cache[seg_id] = payload
        return payload

    def get_segment_at_frame(
        self,
        clip_id: str,
        frame_index: int,
        active_seg_label: str | None = None,
    ) -> dict[str, Any]:
        """Locate the exact (or nearest live) tactical segment covering ``frame_index``.

        Resolves on-court player names for Team A/B, attaches the offending team's
        match average, and computes segment-vs-average deltas. Handles cutaway/gap
        and DeadBall frames cleanly without raising.
        """
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        if isinstance(frame_index, bool):
            raise ValueError("frame_index must be a non-negative integer, not bool")
        fidx = max(0, _safe_int(frame_index, 0))
        want_label = str(active_seg_label or "").strip().upper()
        idx_obj = self._get_clip_segment_index(cid, tok)

        match_d = idx_obj["match"]
        quality_d = idx_obj["quality"]
        fps = idx_obj["fps"]
        live_segs: list[dict[str, Any]] = idx_obj["live_segs"]
        live_starts: list[int] = idx_obj["live_starts"]
        live_pmax: list[int] = idx_obj["live_pmax"]
        dead_segs: list[dict[str, Any]] = idx_obj["dead_segs"]
        dead_starts: list[int] = idx_obj["dead_starts"]
        dead_pmax: list[int] = idx_obj["dead_pmax"]

        exact_live: list[dict[str, Any]] = []
        hi_l = bisect_right(live_starts, fidx)
        for k in range(hi_l - 1, -1, -1):
            if live_pmax[k] < fidx:
                break
            e = live_segs[k]
            if e["end_frame"] >= fidx:
                exact_live.append(e)

        covering_dead: dict[str, Any] | None = None
        hi_d = bisect_right(dead_starts, fidx)
        for k in range(hi_d - 1, -1, -1):
            if dead_pmax[k] < fidx:
                break
            e = dead_segs[k]
            if e["end_frame"] >= fidx:
                covering_dead = e
        covering_dead_info = dict(covering_dead["dead_info"]) if covering_dead is not None else None

        chosen: dict[str, Any] | None = None
        match_type = "none"
        is_cutaway = True
        frame_distance: int | None = None

        if exact_live:
            exact_live.sort(
                key=lambda e: (
                    0 if (want_label and e["label_upper"] == want_label) else 1,
                    e["end_frame"] - e["start_frame"],
                )
            )
            chosen = exact_live[0]
            match_type = "exact"
            is_cutaway = False
            frame_distance = 0
        elif live_segs:
            cands: list[dict[str, Any]] = []
            if hi_l < len(live_segs):
                min_after_sf = live_segs[hi_l]["start_frame"]
                k_a = hi_l
                while k_a < len(live_segs) and live_segs[k_a]["start_frame"] == min_after_sf:
                    cands.append(live_segs[k_a])
                    k_a += 1
            live_ends_sorted: list[int] = idx_obj["live_ends_sorted"]
            live_end_ord: list[int] = idx_obj["live_end_ord"]
            pos_e = bisect_right(live_ends_sorted, fidx) - 1
            if pos_e >= 0:
                max_before_ef = live_ends_sorted[pos_e]
                k_b = pos_e
                while k_b >= 0 and live_ends_sorted[k_b] == max_before_ef:
                    cands.append(live_segs[live_end_ord[k_b]])
                    k_b -= 1
            if not cands:
                cands = live_segs

            def _edist(e: dict[str, Any]) -> int:
                sf, ef = e["start_frame"], e["end_frame"]
                if sf <= fidx <= ef:
                    return 0
                return min(abs(fidx - sf), abs(fidx - ef))

            chosen = min(
                cands,
                key=lambda e: (
                    _edist(e),
                    0 if (want_label and e["label_upper"] == want_label) else 1,
                    e["seg_id"],
                ),
            )
            frame_distance = _edist(chosen)
            match_type = "nearest_from_deadball" if covering_dead is not None else "nearest"
            is_cutaway = True
        elif covering_dead is not None:
            chosen = covering_dead
            match_type = "exact_deadball"
            is_cutaway = True
            frame_distance = 0

        if chosen is None:
            return {
                "ok": True,
                "clipId": cid,
                "frameIndex": fidx,
                "timeStr": _format_mmss(fidx / fps),
                "matchType": "none",
                "isCutaway": True,
                "frameDistance": None,
                "coveringDeadBall": covering_dead_info,
                "match": dict(match_d),
                "quality": dict(quality_d),
                "segment": None,
                "teamAverage": None,
                "deltaVsTeamAvg": {},
            }

        detail = self._load_segment_detail(cid, idx_obj, chosen["seg_id"])
        seg_d = dict(detail["seg_dict"])
        seg_d["onCourtA"] = list(seg_d["onCourtA"])
        seg_d["onCourtB"] = list(seg_d["onCourtB"])
        seg_d["onCourtAPlayers"] = [dict(p) for p in seg_d["onCourtAPlayers"]]
        seg_d["onCourtBPlayers"] = [dict(p) for p in seg_d["onCourtBPlayers"]]
        team_avg = dict(detail["team_avg"]) if detail["team_avg"] is not None else None
        return {
            "ok": True,
            "clipId": cid,
            "frameIndex": fidx,
            "timeStr": _format_mmss(fidx / fps),
            "matchType": match_type,
            "isCutaway": is_cutaway,
            "frameDistance": frame_distance,
            "coveringDeadBall": covering_dead_info,
            "match": dict(match_d),
            "quality": dict(quality_d),
            "segment": seg_d,
            "teamAverage": team_avg,
            "deltaVsTeamAvg": dict(detail["delta_vs_avg"]),
        }

    def get_segments_at_frames(
        self,
        clip_id: str,
        frame_indices: list[int] | tuple[int, ...],
        active_seg_label: str | None = None,
    ) -> list[dict[str, Any]]:
        """Batch frame-scrub lookup validating DB/file state once under a consistent snapshot."""
        with self.snapshot_context():  # type: ignore[attr-defined]
            return [self.get_segment_at_frame(clip_id, f, active_seg_label=active_seg_label) for f in frame_indices]

    # -----------------------------------------------------------------------
    # Compact LLM snapshot
    # -----------------------------------------------------------------------

    def build_compact_snapshot(self, clip_id: str) -> dict[str, Any]:
        """Build a compact (<~3 KB) grounded match snapshot for small local LLMs."""
        cid = self._ensure_ingested(clip_id)  # type: ignore[attr-defined]
        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            match_d, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]

            trows = conn.execute(
                "SELECT * FROM teams WHERE clip_id = ? ORDER BY team ASC", (cid,)
            ).fetchall()
            teams_compact = {
                str(r["team"]): {
                    "code": str(r["code"]),
                    "offSegs": int(r["offense_segments"]),
                    "transSegs": int(r["transition_segments"]),
                    "offSec": round(_safe_float(r["offense_sec"]), 1),
                    "spacingM": round(_safe_float(r["mean_spacing_m"]), 2),
                    "widthM": round(_safe_float(r["mean_width_m"]), 2),
                    "depthM": round(_safe_float(r["mean_depth_m"]), 2),
                    "paintCnt": round(_safe_float(r["mean_paint_count"]), 2),
                    "threeCnt": round(_safe_float(r["mean_three_count"]), 2),
                    "openLookPct": round(_safe_float(r["open_look_frame_pct"]), 1),
                    "nearDefM": round(_safe_float(r["mean_nearest_def_m"]), 2),
                }
                for r in trows
            }

            prows = conn.execute(
                "SELECT selection_id, team, team_code, jersey, player_name, active_sec, "
                "distance_m, speed_mps, ball_carry_sec, open_look_pct "
                "FROM players WHERE clip_id = ? ORDER BY active_sec DESC LIMIT 8",
                (cid,),
            ).fetchall()
            top_players = [
                {
                    "sid": int(r["selection_id"]),
                    "team": str(r["team_code"]),
                    "jersey": str(r["jersey"]),
                    "name": str(r["player_name"]),
                    "sec": round(_safe_float(r["active_sec"]), 1),
                    "distM": round(_safe_float(r["distance_m"]), 1),
                    "spd": round(_safe_float(r["speed_mps"]), 2),
                    "carrySec": round(_safe_float(r["ball_carry_sec"]), 1),
                    "openPct": round(_safe_float(r["open_look_pct"]), 1),
                }
                for r in prows
            ]

            mrows = conn.execute(
                "SELECT offense_team, offense_jersey, offense_name, defender_team, defender_jersey, "
                "defender_name, shared_sec, mean_dist_m, open_look_pct "
                "FROM matchups WHERE clip_id = ? ORDER BY shared_sec DESC LIMIT 5",
                (cid,),
            ).fetchall()
            top_matchups = [
                {
                    "off": f"{r['offense_team']}#{r['offense_jersey']}" + (f" {r['offense_name']}" if r["offense_name"] else ""),
                    "def": f"{r['defender_team']}#{r['defender_jersey']}" + (f" {r['defender_name']}" if r["defender_name"] else ""),
                    "sec": round(_safe_float(r["shared_sec"]), 1),
                    "distM": round(_safe_float(r["mean_dist_m"]), 2),
                    "openPct": round(_safe_float(r["open_look_pct"]), 1),
                }
                for r in mrows
            ]

        return {
            "clipId": cid,
            "match": {
                "title": match_d["title"],
                "gameDate": match_d["gameDate"],
                "teamA": match_d["teamA"],
                "teamB": match_d["teamB"],
                "fps": match_d["fps"],
                "totalFrames": match_d["totalFrames"],
                "durationSec": match_d["durationSec"],
            },
            "quality": {
                "trustedPct": quality_d["trustedPct"],
                "resolvedBallCovPct": quality_d["resolvedBallCovPct"],
                "liveFrames": quality_d["liveFrames"],
                "deadBallFrames": quality_d["deadBallFrames"],
            },
            "teams": teams_compact,
            "topPlayers": top_players,
            "topMatchups": top_matchups,
        }
