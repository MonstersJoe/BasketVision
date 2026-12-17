"""Split comparison, matchup, and cross-match query tools."""

from __future__ import annotations

import json
import re
import sqlite3
import statistics
from typing import Any

from .validators import (
    _CROSS_MATCH_METRICS,
    _SPLIT_BY_ALLOWLIST,
    _canonicalize_jersey,
    _format_mmss,
    _normalize_half,
    _normalize_team_code,
    _safe_float,
    _safe_int,
    _team_code_variants,
)


class _StatsSplitQueriesMixin:
    """Split comparisons, matchup queries, and cross-match tactical comparison tools."""

    def _compute_split_delta(
        self,
        group_a: dict[str, Any],
        group_b: dict[str, Any],
    ) -> dict[str, float | None]:
        metric_keys = (
            "offenseSec",
            "meanDurationSec",
            "meanWidthM",
            "meanDepthM",
            "meanAreaM2",
            "meanSpacingM",
            "meanCompactnessM",
            "meanPaintCount",
            "meanThreeCount",
            "openLookPct",
            "meanNearestDefM",
            "meanBallCovPct",
        )
        if group_a.get("empty") or group_b.get("empty"):
            return {k: None for k in metric_keys}
        return {
            k: round(_safe_float(group_a.get(k)) - _safe_float(group_b.get(k)), 3)
            for k in metric_keys
        }

    def _resolve_player_for_on_off(
        self,
        conn: sqlite3.Connection,
        mrow: sqlite3.Row,
        clip_id: str,
        filter_a: Any,
        filter_b: Any,
    ) -> tuple[sqlite3.Row, str, bool, list[dict[str, Any]]]:
        """Resolve target player and side ('offense'|'defense') for player_on_off split."""
        side = "offense"
        team_hint: str | None = None

        if isinstance(filter_b, str) and filter_b.strip():
            fb = filter_b.strip()
            low = fb.lower()
            if low in ("offense", "off", "offence"):
                side = "offense"
            elif low in ("defense", "def", "defence"):
                side = "defense"
            elif ":" in fb:
                part_t, part_s = fb.split(":", 1)
                if part_t.strip():
                    team_hint = self._resolve_team_slot(mrow, part_t.strip())  # type: ignore[attr-defined]
                if part_s.strip().lower() in ("defense", "def", "defence"):
                    side = "defense"
            else:
                team_hint = self._resolve_team_slot(mrow, fb)  # type: ignore[attr-defined]
        elif isinstance(filter_b, dict):
            if filter_b.get("team"):
                team_hint = self._resolve_team_slot(mrow, str(filter_b["team"]))  # type: ignore[attr-defined]
            if str(filter_b.get("side") or "").lower() in ("defense", "def"):
                side = "defense"

        all_players = conn.execute(
            "SELECT * FROM players WHERE clip_id = ? AND team IN ('A', 'B') "
            "ORDER BY active_sec DESC, selection_id ASC",
            (clip_id,),
        ).fetchall()
        if not all_players:
            raise ValueError(f"No Team A/B players found in clip '{clip_id}' for player_on_off split.")

        # Auto-pick best player if filter_a is omitted
        if filter_a is None or (isinstance(filter_a, str) and not filter_a.strip()):
            candidates_pool = [p for p in all_players if team_hint is None or p["team"] == team_hint]
            if not candidates_pool:
                candidates_pool = all_players
            # Prefer a player with both ON and OFF offensive segments (2 grouped queries, O(1) SQL)
            team_totals = {
                str(r["offense_team"]): int(r["cnt"])
                for r in conn.execute(
                    "SELECT offense_team, COUNT(*) AS cnt FROM segments "
                    "WHERE clip_id = ? AND kind != 'DeadBall' GROUP BY offense_team",
                    (clip_id,),
                ).fetchall()
            }
            on_counts = {
                (str(r["team"]), int(r["selection_id"])): int(r["cnt"])
                for r in conn.execute(
                    "SELECT o.team, o.selection_id, COUNT(*) AS cnt "
                    "FROM segments s "
                    "JOIN segment_on_court o ON o.clip_id = s.clip_id AND o.seg_id = s.seg_id "
                    "WHERE s.clip_id = ? AND s.kind != 'DeadBall' AND s.offense_team = o.team "
                    "GROUP BY o.team, o.selection_id",
                    (clip_id,),
                ).fetchall()
            }
            best_row = candidates_pool[0]
            for p in candidates_pool:
                tot = team_totals.get(str(p["team"]), 0)
                if tot < 2:
                    continue
                on_cnt = on_counts.get((str(p["team"]), int(p["selection_id"])), 0)
                if 0 < on_cnt < tot:
                    best_row = p
                    break
            return best_row, side, False, []

        # Parse structured or string filter_a
        want_sid: int | None = None
        want_jersey = ""
        want_name = ""

        pool = [p for p in all_players if team_hint is None or p["team"] == team_hint]
        if isinstance(filter_a, int) and not isinstance(filter_a, bool):
            # Could be selectionId or jersey; check selectionId first within team_hint scope
            sid_matches = [p for p in pool if int(p["selection_id"]) == filter_a]
            if sid_matches:
                return sid_matches[0], side, False, []
            want_jersey = _canonicalize_jersey(filter_a)
        elif isinstance(filter_a, dict):
            if filter_a.get("team"):
                team_hint = self._resolve_team_slot(mrow, str(filter_a["team"]))  # type: ignore[attr-defined]
            if filter_a.get("selectionId") is not None:
                want_sid = _safe_int(filter_a["selectionId"], -1)
            if filter_a.get("jersey") is not None:
                want_jersey = _canonicalize_jersey(filter_a["jersey"])
            if filter_a.get("name") or filter_a.get("playerName"):
                want_name = str(filter_a.get("name") or filter_a.get("playerName")).strip().lower()
        else:
            raw = str(filter_a).strip()
            m_sid = re.match(r"^sid\s*[:=#]?\s*(\d+)$", raw, re.IGNORECASE)
            if m_sid:
                want_sid = int(m_sid.group(1))
            else:
                # Check "<TEAM> #<JERSEY>", "<TEAM>#<JERSEY>", "<TEAM>:<JERSEY>", or "<TEAM> <JERSEY>"
                m_tj = re.match(r"^([A-Za-z]{1,6})(?:\s*[:\s]\s*#?|\s*#)(\d{1,2}|00)$", raw)
                if m_tj:
                    t_tok, j_tok = m_tj.group(1), m_tj.group(2)
                    try:
                        team_hint = self._resolve_team_slot(mrow, t_tok)  # type: ignore[attr-defined]
                        want_jersey = _canonicalize_jersey(j_tok)
                    except ValueError:
                        want_name = raw.lower()
                elif re.match(r"^#?(?:00|\d{1,2})$", raw):
                    want_jersey = _canonicalize_jersey(raw)
                else:
                    # Also handle "Name (#31)" or "Name (DAL #31)"
                    m_paren = re.search(r"\((?:([A-Za-z]{2,4})\s+)?#?(00|\d{1,2})\)", raw)
                    if m_paren:
                        if m_paren.group(1):
                            try:
                                team_hint = self._resolve_team_slot(mrow, m_paren.group(1))  # type: ignore[attr-defined]
                            except ValueError:
                                pass
                        want_jersey = _canonicalize_jersey(m_paren.group(2))
                    want_name = re.sub(r"\([^)]*\)", "", raw).strip().lower()

        pool = [p for p in all_players if team_hint is None or p["team"] == team_hint]
        matches: list[sqlite3.Row] = []

        if want_sid is not None and want_sid >= 0:
            matches = [p for p in pool if int(p["selection_id"]) == want_sid]
        if not matches and want_jersey and want_name:
            matches = [
                p for p in pool
                if str(p["jersey"]) == want_jersey and want_name in str(p["player_name"]).lower()
            ]
        if not matches and want_jersey:
            matches = [p for p in pool if str(p["jersey"]) == want_jersey]
        if not matches and want_name:
            # Exact full name first, then substring
            matches = [p for p in pool if str(p["player_name"]).lower() == want_name]
            if not matches:
                matches = [p for p in pool if want_name in str(p["player_name"]).lower()]

        if not matches:
            avail = [
                f"{p['team_code']} #{p['jersey']}" + (f" {p['player_name']}" if p["player_name"] else "")
                for p in all_players[:10]
            ]
            raise ValueError(
                f"Player {filter_a!r} not found in clip '{clip_id}'. "
                f"Available players include: {', '.join(avail)}"
            )

        ambiguous = len(matches) > 1
        candidates = [
            {
                "selectionId": int(p["selection_id"]),
                "team": str(p["team"]),
                "teamCode": str(p["team_code"]),
                "jersey": str(p["jersey"]),
                "playerName": str(p["player_name"]),
                "displayName": self._player_display(  # type: ignore[attr-defined]
                    str(p["team_code"]), str(p["jersey"]), str(p["player_name"]), int(p["selection_id"])
                ),
                "activeSec": round(_safe_float(p["active_sec"]), 2),
            }
            for p in matches
        ]
        # Deterministic pick: highest activeSec (already sorted by active_sec DESC)
        return matches[0], side, ambiguous, candidates

    def compare_splits(
        self,
        clip_id: str,
        split_by: str,
        filter_a: Any = None,
        filter_b: Any = None,
    ) -> dict[str, Any]:
        """Tool 6: Side-by-side split comparison (team, half, quarter, segment_kind, player_on_off)."""
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        sb = str(split_by or "").strip().lower()
        if sb not in _SPLIT_BY_ALLOWLIST:
            raise ValueError(
                f"Invalid split_by {split_by!r}; expected one of {sorted(_SPLIT_BY_ALLOWLIST)}"
            )
        fa_key = (
            type(filter_a).__name__,
            json.dumps(filter_a, sort_keys=True) if isinstance(filter_a, (dict, list)) else filter_a,
        )
        fb_key = (
            type(filter_b).__name__,
            json.dumps(filter_b, sort_keys=True) if isinstance(filter_b, (dict, list)) else filter_b,
        )
        ckey = ("compare_splits", cid, sb, fa_key, fb_key)
        hit, cached = self._cache_get(ckey, tok)  # type: ignore[attr-defined]
        if hit:
            return cached

        notes: list[str] = []
        extra: dict[str, Any] = {}

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            _, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            fps = max(1.0, _safe_float(mrow["fps"], 59.94006))

            if sb == "team":
                slot_a = self._resolve_team_slot(mrow, str(filter_a) if filter_a else "A") or "A"  # type: ignore[attr-defined]
                slot_b = self._resolve_team_slot(mrow, str(filter_b) if filter_b else "B") or "B"  # type: ignore[attr-defined]
                group_a, rows_a = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND offense_team = ? AND kind != 'DeadBall'", (cid, slot_a)
                )
                group_b, rows_b = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND offense_team = ? AND kind != 'DeadBall'", (cid, slot_b)
                )
                label_a = f"Team {slot_a} ({mrow['team_a'] if slot_a == 'A' else mrow['team_b']})"
                label_b = f"Team {slot_b} ({mrow['team_a'] if slot_b == 'A' else mrow['team_b']})"

            elif sb == "half":
                ha = _normalize_half(filter_a if filter_a is not None else "H1")
                hb = _normalize_half(filter_b if filter_b is not None else "H2")
                group_a, rows_a = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND half = ? AND kind != 'DeadBall'", (cid, ha)
                )
                group_b, rows_b = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND half = ? AND kind != 'DeadBall'", (cid, hb)
                )
                label_a, label_b = f"Half {ha}", f"Half {hb}"

            elif sb == "quarter":
                distinct_q = [
                    str(r["quarter"])
                    for r in conn.execute(
                        "SELECT DISTINCT quarter FROM segments WHERE clip_id = ? AND kind != 'DeadBall' "
                        "ORDER BY start_frame ASC",
                        (cid,),
                    ).fetchall()
                ]
                qa = str(filter_a).strip().upper() if filter_a else (distinct_q[0] if len(distinct_q) >= 1 else "Q1")
                qb = str(filter_b).strip().upper() if filter_b else (distinct_q[1] if len(distinct_q) >= 2 else "Q2")
                group_a, rows_a = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND UPPER(quarter) = ? AND kind != 'DeadBall'", (cid, qa)
                )
                group_b, rows_b = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND UPPER(quarter) = ? AND kind != 'DeadBall'", (cid, qb)
                )
                label_a, label_b = qa, qb

            elif sb == "segment_kind":
                ka = self._normalize_kind_arg(str(filter_a) if filter_a else "Possession") or "Possession"  # type: ignore[attr-defined]
                kb = self._normalize_kind_arg(str(filter_b) if filter_b else "Transition") or "Transition"  # type: ignore[attr-defined]
                group_a, rows_a = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND kind = ?", (cid, ka)
                )
                group_b, rows_b = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn, "clip_id = ? AND kind = ?", (cid, kb)
                )
                label_a, label_b = ka, kb

            else:  # player_on_off
                player_row, side, ambiguous, candidates = self._resolve_player_for_on_off(
                    conn, mrow, cid, filter_a, filter_b
                )
                p_team = str(player_row["team"])
                other_team = "B" if p_team == "A" else "A"
                target_off_team = p_team if side == "offense" else other_team
                sid = int(player_row["selection_id"])

                group_a, rows_a = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn,
                    """
                    s.clip_id = ? AND s.offense_team = ? AND s.kind != 'DeadBall'
                    AND EXISTS (
                        SELECT 1 FROM segment_on_court o
                        WHERE o.clip_id = s.clip_id AND o.seg_id = s.seg_id
                          AND o.team = ? AND o.selection_id = ?
                    )
                    """,
                    (cid, target_off_team, p_team, sid),
                    order_sql="s.start_frame ASC",
                    alias="s",
                )
                group_b, rows_b = self._aggregate_segments_sql(  # type: ignore[attr-defined]
                    conn,
                    """
                    s.clip_id = ? AND s.offense_team = ? AND s.kind != 'DeadBall'
                    AND NOT EXISTS (
                        SELECT 1 FROM segment_on_court o
                        WHERE o.clip_id = s.clip_id AND o.seg_id = s.seg_id
                          AND o.team = ? AND o.selection_id = ?
                    )
                    """,
                    (cid, target_off_team, p_team, sid),
                    order_sql="s.start_frame ASC",
                    alias="s",
                )

                disp = self._player_display(  # type: ignore[attr-defined]
                    str(player_row["team_code"]),
                    str(player_row["jersey"]),
                    str(player_row["player_name"]),
                    sid,
                )
                side_tag = "Offense" if side == "offense" else "Defense"
                label_a = f"{disp} ON ({side_tag})"
                label_b = f"{disp} OFF ({side_tag})"
                extra["player"] = {
                    "selectionId": sid,
                    "team": p_team,
                    "teamCode": str(player_row["team_code"]),
                    "jersey": str(player_row["jersey"]),
                    "playerName": str(player_row["player_name"]),
                    "displayName": disp,
                    "side": side,
                }
                extra["ambiguous"] = ambiguous
                if ambiguous:
                    extra["candidates"] = candidates
                    cand_str = ", ".join(c["displayName"] for c in candidates)
                    notes.append(
                        f"Multiple players matched {filter_a!r} ({cand_str}); selected highest-active-time "
                        f"player {disp}. Pass team+jersey (e.g. '{player_row['team_code']} #{player_row['jersey']}') "
                        f"or selectionId to disambiguate."
                    )

        delta = self._compute_split_delta(group_a, group_b)

        if group_a["empty"] and group_b["empty"]:
            notes.append("Both split groups have 0 matching segments.")
        elif group_a["empty"]:
            notes.append(f"'{label_a}' has 0 matching segments; delta values are null.")
        elif group_b["empty"]:
            notes.append(f"'{label_b}' has 0 matching segments (100% in '{label_a}'); delta values are null.")

        citations: list[dict[str, Any]] = []
        for lbl, grp, seg_rows in ((label_a, group_a, rows_a), (label_b, group_b, rows_b)):
            for idx_r, fidx in enumerate(grp["sampleFrames"][:2]):
                cit_item: dict[str, Any] = {
                    "clipId": cid,
                    "frameIndex": fidx,
                    "timeStr": _format_mmss(fidx / fps),
                    "label": f"{lbl} @ {_format_mmss(fidx / fps)}",
                }
                if idx_r < len(seg_rows):
                    srow = seg_rows[idx_r]
                    cit_item["startFrame"] = int(srow["start_frame"])
                    cit_item["endFrame"] = int(srow["end_frame"])
                    cit_item["segLabel"] = str(srow["label"])
                    cit_item["segId"] = int(srow["seg_id"])
                citations.append(cit_item)

        result: dict[str, Any] = {
            "ok": True,
            "clipId": cid,
            "splitBy": sb,
            "labelA": label_a,
            "labelB": label_b,
            "groupA": group_a,
            "groupB": group_b,
            "delta": delta,
            "notes": notes,
            "citations": citations,
            "quality": quality_d,
        }
        result.update(extra)
        self._cache_put(ckey, tok, result)  # type: ignore[attr-defined]
        return result

    def query_matchups(
        self,
        clip_id: str,
        offense_jersey: str | None = None,
        defender_jersey: str | None = None,
        min_sec: float = 3.0,
        limit: int = 15,
    ) -> dict[str, Any]:
        """Tool 7: Query offense-vs-defender matchup pairs with sample frame citations."""
        cid, tok = self._ensure_ingested_with_token(clip_id)  # type: ignore[attr-defined]
        lim = max(1, min(200, _safe_int(limit, 15)))
        min_s = max(0.0, _safe_float(min_sec, 3.0))
        ckey = (
            "query_matchups",
            cid,
            str(offense_jersey) if offense_jersey is not None else None,
            str(defender_jersey) if defender_jersey is not None else None,
            min_s,
            lim,
        )
        hit, cached = self._cache_get(ckey, tok)  # type: ignore[attr-defined]
        if hit:
            return cached

        def _parse_jersey_filter(mrow: sqlite3.Row, raw: str | None) -> tuple[str | None, str]:
            if raw is None or not str(raw).strip():
                return None, ""
            txt = str(raw).strip()
            m = re.match(r"^([A-Za-z]{1,6})(?:\s*[:\s]\s*#?|\s*#)(\d{1,2}|00)$", txt)
            if m:
                t_slot = self._resolve_team_slot(mrow, m.group(1))  # type: ignore[attr-defined]
                return t_slot, _canonicalize_jersey(m.group(2))
            return None, _canonicalize_jersey(txt)

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            mrow = conn.execute("SELECT * FROM matches WHERE clip_id = ?", (cid,)).fetchone()
            if mrow is None:
                raise FileNotFoundError(f"Match not found in DB: {cid}")
            _, quality_d = self._match_row_to_dicts(mrow)  # type: ignore[attr-defined]
            fps = max(1.0, _safe_float(mrow["fps"], 59.94006))
            team_a, team_b = str(mrow["team_a"]), str(mrow["team_b"])

            off_team_f, off_j = _parse_jersey_filter(mrow, offense_jersey)
            def_team_f, def_j = _parse_jersey_filter(mrow, defender_jersey)

            where = ["clip_id = ?", "shared_sec >= ?"]
            params: list[Any] = [cid, min_s]
            if off_team_f is not None:
                where.append("offense_team = ?")
                params.append(off_team_f)
            if off_j:
                where.append("offense_jersey = ?")
                params.append(off_j)
            if def_team_f is not None:
                where.append("defender_team = ?")
                params.append(def_team_f)
            if def_j:
                where.append("defender_jersey = ?")
                params.append(def_j)

            rows = conn.execute(
                f"SELECT * FROM matchups WHERE {' AND '.join(where)} "
                f"ORDER BY shared_sec DESC, shared_frames DESC LIMIT ?",
                [*params, lim],
            ).fetchall()

        matchups_out: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        for r in rows:
            ot = str(r["offense_team"])
            dt = str(r["defender_team"])
            oc = team_a if ot == "A" else team_b if ot == "B" else ""
            dc = team_a if dt == "A" else team_b if dt == "B" else ""
            oj = str(r["offense_jersey"])
            dj = str(r["defender_jersey"])
            oname = str(r["offense_name"])
            dname = str(r["defender_name"])
            odisp = self._player_display(oc, oj, oname, int(r["offense_sid"]))  # type: ignore[attr-defined]
            ddisp = self._player_display(dc, dj, dname, int(r["defender_sid"]))  # type: ignore[attr-defined]
            try:
                samples = json.loads(r["sample_frames_json"])
            except json.JSONDecodeError:
                samples = []

            cit = None
            if samples:
                sf = int(samples[0])
                pair = [oj, dj] if (oj and dj) else []
                cit = {
                    "clipId": cid,
                    "frameIndex": sf,
                    "timeStr": _format_mmss(sf / fps),
                    "label": f"{odisp} vs {ddisp} ({_format_mmss(sf / fps)})",
                    "matchupJerseys": pair,
                    "selectSid": int(r["offense_sid"]) if int(r["offense_sid"]) >= 0 else None,
                }
                citations.append(cit)

            matchups_out.append({
                "offenseSid": int(r["offense_sid"]),
                "offenseTeam": ot,
                "offenseCode": oc,
                "offenseJersey": oj,
                "offenseName": oname,
                "offenseDisplay": odisp,
                "defenderSid": int(r["defender_sid"]),
                "defenderTeam": dt,
                "defenderCode": dc,
                "defenderJersey": dj,
                "defenderName": dname,
                "defenderDisplay": ddisp,
                "sharedFrames": int(r["shared_frames"]),
                "sharedSec": round(_safe_float(r["shared_sec"]), 2),
                "meanDistM": round(_safe_float(r["mean_dist_m"]), 3),
                "minDistM": round(_safe_float(r["min_dist_m"]), 3),
                "openLookFrames": int(r["open_look_frames"]),
                "openLookPct": round(_safe_float(r["open_look_pct"]), 2),
                "screenCloseCount": int(r["screen_close_count"]),
                "paintEntryCount": int(r["paint_entry_count"]),
                "sampleFrames": samples,
                "citation": cit,
            })

        res = {
            "ok": True,
            "clipId": cid,
            "filters": {
                "offense_jersey": off_j or None,
                "defender_jersey": def_j or None,
                "min_sec": min_s,
                "limit": lim,
            },
            "count": len(matchups_out),
            "matchups": matchups_out,
            "citations": citations,
            "quality": quality_d,
        }
        self._cache_put(ckey, tok, res)  # type: ignore[attr-defined]
        return res

    def compare_across_matches(
        self,
        clip_ids: list[str] | None = None,
        team_code: str | None = None,
        metric: str = "meanSpacingM",
    ) -> dict[str, Any]:
        """Tool 8: Cross-match comparison of an allowlisted team tactical metric."""
        mkey = str(metric or "meanSpacingM").strip().lower()
        if mkey not in _CROSS_MATCH_METRICS:
            raise ValueError(
                f"Invalid metric {metric!r}; allowed: {sorted({v[1] for v in _CROSS_MATCH_METRICS.values()})}"
            )
        sql_col, canonical_metric = _CROSS_MATCH_METRICS[mkey]
        norm_team = _normalize_team_code(team_code) if team_code else None

        target_cids: list[str] = []
        if clip_ids is not None:
            if not isinstance(clip_ids, (list, tuple)):
                raise ValueError("clip_ids must be a list of clip IDs")
            for raw_cid in clip_ids:
                if not isinstance(raw_cid, str) or not raw_cid.strip():
                    raise ValueError("clip_ids entries must be non-empty strings")
                target_cids.append(self._ensure_ingested(raw_cid))  # type: ignore[attr-defined]
        else:
            for item in self.discover_matches():  # type: ignore[attr-defined]
                if item["hasStatsIndex"] or item["ingestedInDb"]:
                    try:
                        target_cids.append(self._ensure_ingested(item["clipId"]))  # type: ignore[attr-defined]
                    except (FileNotFoundError, ValueError, json.JSONDecodeError):
                        pass

        if not target_cids:
            return {
                "ok": True,
                "metric": canonical_metric,
                "teamCode": norm_team,
                "count": 0,
                "rows": [],
                "summary": {"mean": None, "min": None, "max": None, "stdev": None},
            }

        with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
            placeholders = ",".join("?" for _ in target_cids)
            where = [f"t.clip_id IN ({placeholders})"]
            params: list[Any] = list(target_cids)
            if norm_team:
                variants = _team_code_variants(norm_team)
                v_ph = ",".join("?" for _ in variants)
                where.append(f"UPPER(t.code) IN ({v_ph})")
                params.extend(variants)

            sql = (
                f"SELECT t.clip_id, m.title, m.game_date, m.team_a, m.team_b, "
                f"m.q_trusted_pct, m.q_resolved_ball_cov_pct, "
                f"t.team, t.code, t.offense_segments, t.offense_sec, t.{sql_col} AS metric_val "
                f"FROM teams t JOIN matches m ON m.clip_id = t.clip_id "
                f"WHERE {' AND '.join(where)} "
                f"ORDER BY metric_val DESC, t.clip_id ASC, t.team ASC"
            )
            rows = conn.execute(sql, params).fetchall()

        out_rows: list[dict[str, Any]] = []
        vals: list[float] = []
        for r in rows:
            val = round(_safe_float(r["metric_val"]), 3)
            vals.append(val)
            slot = str(r["team"])
            opp = str(r["team_b"] if slot == "A" else r["team_a"])
            out_rows.append({
                "clipId": str(r["clip_id"]),
                "title": str(r["title"]),
                "gameDate": str(r["game_date"]),
                "team": slot,
                "code": str(r["code"]),
                "opponentCode": opp,
                "metric": canonical_metric,
                "value": val,
                "offenseSegments": int(r["offense_segments"]),
                "offenseSec": round(_safe_float(r["offense_sec"]), 2),
                "trustedPct": round(_safe_float(r["q_trusted_pct"]), 2),
                "resolvedBallCovPct": round(_safe_float(r["q_resolved_ball_cov_pct"]), 2),
            })

        summary = {
            "mean": round(statistics.mean(vals), 3) if vals else None,
            "min": round(min(vals), 3) if vals else None,
            "max": round(max(vals), 3) if vals else None,
            "stdev": round(statistics.stdev(vals), 3) if len(vals) >= 2 else (0.0 if len(vals) == 1 else None),
        }
        return {
            "ok": True,
            "metric": canonical_metric,
            "teamCode": norm_team,
            "count": len(out_rows),
            "rows": out_rows,
            "summary": summary,
        }
