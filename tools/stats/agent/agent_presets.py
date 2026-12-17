"""Deterministic SQLite analytics preset runner mixin for StatsAgent."""

from __future__ import annotations

from typing import Any

from ..engine import _safe_float, _safe_int
from .charts import (
    _build_cross_match_chart,
    _build_on_off_diverging_chart,
    _build_player_zone_chart,
    _build_team_compare_chart,
    _fmt_delta,
    _fmt_num,
)
from .presets import _PRESET_IDS


class _StatsAgentPresetsMixin:
    """Mixin implementing deterministic SQLite preset workflows on StatsAgent."""

    def run_preset(
        self,
        clip_id: str | None,
        preset_id: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one of the 8 deterministic SQLite analytics presets (100% real)."""
        pid = str(preset_id or "").strip().lower()
        if pid not in _PRESET_IDS:
            raise ValueError(f"Unknown preset_id {preset_id!r}; allowed: {sorted(_PRESET_IDS)}")

        p = dict(params or {})
        trace: list[dict[str, Any]] = []
        tables: list[dict[str, Any]] = []
        charts: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        cards: list[dict[str, Any]] = []
        exports: list[dict[str, Any]] = []
        quality: dict[str, Any] | None = None
        cid_clean: str | None = None

        if clip_id is not None and str(clip_id).strip() and str(clip_id).strip().lower() != "all":
            cid_clean = self.engine.validate_clip_id(str(clip_id))  # type: ignore[attr-defined]

        if pid == "match_summary":
            if not cid_clean:
                raise ValueError("clip_id is required for preset 'match_summary'")
            res = self._trace_tool(trace, "get_match_summary", {"clip_id": cid_clean})  # type: ignore[attr-defined]
            m = res["match"]
            quality = res["quality"]
            teams_d = res["teams"]
            counts = res["counts"]
            citations = list(res.get("citations") or [])

            team_rows = [teams_d[k] for k in ("A", "B") if k in teams_d]
            tables.append({
                "title": "Team Tactical Metrics (Single Source of Truth)",
                "columns": [
                    "team", "code", "offenseSegments", "transitionSegments", "offenseSec",
                    "meanSpacingM", "meanWidthM", "meanDepthM", "meanAreaM2",
                    "meanPaintCount", "meanThreeCount", "openLookFramePct", "meanNearestDefM",
                ],
                "rows": team_rows,
            })
            if res.get("topPlayers"):
                tables.append({
                    "title": "Top 5 Players by Distance Covered",
                    "columns": [
                        "displayName", "teamCode", "activeSec", "distanceM",
                        "speedMps", "sprintCount", "ballCarrySec", "openLookPct",
                    ],
                    "rows": res["topPlayers"],
                })
            if res.get("topPossessions"):
                tables.append({
                    "title": "Top 5 Longest Possessions",
                    "columns": [
                        "label", "offenseCode", "kind", "quarter", "startTimeStr",
                        "durationSec", "spacingM", "openLookPct", "primaryCarrierJersey",
                    ],
                    "rows": res["topPossessions"],
                })

            tA = teams_d.get("A", {})
            tB = teams_d.get("B", {})
            md = (
                f"## {m['title']} — 整场战术总览 (Match Summary)\n\n"
                f"- **Clip**: `{cid_clean}` | **Date**: `{m['gameDate'] or '--'}` | "
                f"**Duration**: `{_fmt_num(m['durationSec'], 1, 's')}` (`{m['totalFrames']}` frames @ `{_fmt_num(m['fps'], 2)}` fps)\n"
                f"- **Data Quality**: Calib Trusted **{_fmt_num(quality['trustedPct'], 1, '%')}**, "
                f"Resolved Ball Cov **{_fmt_num(quality['resolvedBallCovPct'], 1, '%')}**, "
                f"Live Frames `{quality['liveFrames']}` / DeadBall `{quality['deadBallFrames']}`\n"
                f"- **Coverage**: `{counts['liveSegments']}` live segments (`{counts['segments']}` total), "
                f"`{counts['players']}` players, `{counts['matchups']}` matchups\n"
            )
            if tA and tB:
                charts.append(
                    _build_team_compare_chart(
                        f"Team Tactical Profile — {tA.get('code', 'A')} vs {tB.get('code', 'B')}",
                        str(tA.get("code") or "Team A"),
                        str(tB.get("code") or "Team B"),
                        tA,
                        tB,
                    )
                )
                md += (
                    f"- **{tA.get('code', 'A')} vs {tB.get('code', 'B')} Spacing**: "
                    f"**{_fmt_num(tA.get('meanSpacingM'), 2, ' m')}** vs **{_fmt_num(tB.get('meanSpacingM'), 2, ' m')}** | "
                    f"**Open Look %**: **{_fmt_num(tA.get('openLookFramePct'), 1, '%')}** vs "
                    f"**{_fmt_num(tB.get('openLookFramePct'), 1, '%')}**\n"
                )
            title = f"Match Summary — {m['title']}"

        elif pid == "player_leaderboard":
            if not cid_clean:
                raise ValueError("clip_id is required for preset 'player_leaderboard'")
            sort_by = str(p.get("sort_by") or "distanceM")
            limit = _safe_int(p.get("limit"), 15)
            res = self._trace_tool(  # type: ignore[attr-defined]
                trace,
                "query_player_stats",
                {
                    "clip_id": cid_clean,
                    "team": p.get("team"),
                    "jersey": p.get("jersey"),
                    "name_query": p.get("name_query"),
                    "sort_by": sort_by,
                    "limit": limit,
                },
            )
            quality = res["quality"]
            players = res["players"]
            tables.append({
                "title": f"Player Leaderboard (sorted by {sort_by})",
                "columns": [
                    "displayName", "teamCode", "jersey", "activeSec", "distanceM",
                    "speedMps", "maxSpeedMps", "sprintCount", "ballCarrySec",
                    "paintPct", "threePct", "openLookPct", "meanNearestDefM",
                ],
                "rows": players,
            })
            if players:
                charts.append(
                    _build_player_zone_chart(
                        f"Top {min(8, len(players))} Players — Distance & Zone Distribution",
                        players,
                        limit=8,
                    )
                )
            leader_str = (
                f"Top player: **{players[0]['displayName']}** "
                f"(`{players[0]['distanceM']} m`, `{players[0]['activeSec']} s`, "
                f"carry `{players[0]['ballCarrySec']} s`, open look `{players[0]['openLookPct']}%`)."
                if players
                else "No matching players found."
            )
            md = (
                f"## 球员跑动与空间榜单 (Player Leaderboard — `{cid_clean}`)\n\n"
                f"- **Sorted by**: `{sort_by}` | **Matched**: `{len(players)}` players\n"
                f"- {leader_str}\n"
            )
            title = f"Player Leaderboard — {cid_clean}"

        elif pid == "player_on_off":
            if not cid_clean:
                raise ValueError("clip_id is required for preset 'player_on_off'")
            filter_a = p.get("player")
            if filter_a is None:
                filter_a = p.get("filter_a") or p.get("jersey") or p.get("selectionId") or p.get("name")
            filter_b = p.get("filter_b")
            if filter_b is None:
                team_param = p.get("team")
                side_param = p.get("side")
                if team_param and side_param:
                    filter_b = f"{team_param}:{side_param}"
                elif team_param:
                    filter_b = team_param
                elif side_param:
                    filter_b = side_param

            res = self._trace_tool(  # type: ignore[attr-defined]
                trace,
                "compare_splits",
                {
                    "clip_id": cid_clean,
                    "split_by": "player_on_off",
                    "filter_a": filter_a,
                    "filter_b": filter_b,
                },
            )
            quality = res["quality"]
            citations = list(res.get("citations") or [])
            ga, gb, dl = res["groupA"], res["groupB"], res["delta"]
            tables.append({
                "title": f"On/Off Split: {res['labelA']} vs {res['labelB']}",
                "columns": [
                    "split", "segmentCount", "offenseSec", "meanSpacingM",
                    "meanWidthM", "meanDepthM", "meanPaintCount",
                    "meanThreeCount", "openLookPct", "meanNearestDefM",
                ],
                "rows": [
                    {"split": res["labelA"], **ga},
                    {"split": res["labelB"], **gb},
                    {
                        "split": "Delta (ON - OFF)",
                        "segmentCount": ga["segmentCount"] - gb["segmentCount"],
                        "offenseSec": dl["offenseSec"],
                        "meanSpacingM": dl["meanSpacingM"],
                        "meanWidthM": dl["meanWidthM"],
                        "meanDepthM": dl["meanDepthM"],
                        "meanPaintCount": dl["meanPaintCount"],
                        "meanThreeCount": dl["meanThreeCount"],
                        "openLookPct": dl["openLookPct"],
                        "meanNearestDefM": dl["meanNearestDefM"],
                    },
                ],
            })
            notes_md = "\n".join(f"- **Note**: {n}" for n in res.get("notes") or [])
            md = (
                f"## 球员在场/不在场影响分析 (Player On/Off — `{cid_clean}`)\n\n"
                f"- **ON**: `{res['labelA']}` — `{ga['segmentCount']}` segs (`{_fmt_num(ga['offenseSec'], 1, 's')}`), "
                f"Spacing **{_fmt_num(ga['meanSpacingM'], 2, ' m')}**, Open Look **{_fmt_num(ga['openLookPct'], 1, '%')}**\n"
                f"- **OFF**: `{res['labelB']}` — `{gb['segmentCount']}` segs (`{_fmt_num(gb['offenseSec'], 1, 's')}`), "
                f"Spacing **{_fmt_num(gb['meanSpacingM'], 2, ' m')}**, Open Look **{_fmt_num(gb['openLookPct'], 1, '%')}**\n"
                f"- **Delta (ON - OFF)**: Spacing **{_fmt_delta(dl['meanSpacingM'], 2, ' m')}**, "
                f"Open Look **{_fmt_delta(dl['openLookPct'], 1, '%')}**, "
                f"Nearest Defender **{_fmt_delta(dl['meanNearestDefM'], 2, ' m')}**\n"
            )
            if notes_md:
                md += f"\n{notes_md}\n"
            charts.append(_build_on_off_diverging_chart(res))
            title = f"Player On/Off — {res.get('player', {}).get('displayName', cid_clean)}"

        elif pid == "matchups":
            if not cid_clean:
                raise ValueError("clip_id is required for preset 'matchups'")
            res = self._trace_tool(  # type: ignore[attr-defined]
                trace,
                "query_matchups",
                {
                    "clip_id": cid_clean,
                    "offense_jersey": p.get("offense_jersey"),
                    "defender_jersey": p.get("defender_jersey"),
                    "min_sec": _safe_float(p.get("min_sec"), 3.0),
                    "limit": _safe_int(p.get("limit"), 15),
                },
            )
            quality = res["quality"]
            citations = list(res.get("citations") or [])
            rows = res["matchups"]
            tables.append({
                "title": "Top Offense-vs-Defender Matchups",
                "columns": [
                    "offenseDisplay", "defenderDisplay", "sharedSec",
                    "meanDistM", "minDistM", "openLookPct",
                    "screenCloseCount", "paintEntryCount",
                ],
                "rows": rows,
            })
            top_line = (
                f"Primary pairing: **{rows[0]['offenseDisplay']}** guarded by **{rows[0]['defenderDisplay']}** "
                f"(`{rows[0]['sharedSec']} s`, mean dist `{rows[0]['meanDistM']} m`, open look `{rows[0]['openLookPct']}%`)."
                if rows
                else "No matchup pairs met the minimum shared-duration threshold."
            )
            md = (
                f"## 核心攻防对位分析 (Matchups — `{cid_clean}`)\n\n"
                f"- **Pairings found**: `{len(rows)}` (min shared >= `{res['filters']['min_sec']} s`)\n"
                f"- {top_line}\n"
            )
            title = f"Matchups — {cid_clean}"

        elif pid == "top_possessions":
            if not cid_clean:
                raise ValueError("clip_id is required for preset 'top_possessions'")
            sort_by = str(p.get("sort_by") or "durationSec")
            res = self._trace_tool(  # type: ignore[attr-defined]
                trace,
                "query_possessions",
                {
                    "clip_id": cid_clean,
                    "offense_team": p.get("offense_team"),
                    "kind": p.get("kind"),
                    "min_duration_sec": _safe_float(p.get("min_duration_sec"), 0.0),
                    "has_open_look": p.get("has_open_look"),
                    "sort_by": sort_by,
                    "limit": _safe_int(p.get("limit"), 10),
                },
            )
            quality = res["quality"]
            citations = list(res.get("citations") or [])
            rows = res["possessions"]
            tables.append({
                "title": f"Top Possessions (sorted by {sort_by})",
                "columns": [
                    "label", "offenseCode", "kind", "quarter", "startTimeStr",
                    "durationSec", "spacingM", "widthM", "paintCount",
                    "threeCount", "openLookPct", "primaryCarrierJersey",
                ],
                "rows": rows,
            })
            md = (
                f"## 关键回合排行 (Top Possessions — `{cid_clean}`)\n\n"
                f"- **Sorted by**: `{sort_by}` | **Returned**: `{len(rows)}` live segments\n"
                f"- Click any citation chip below to jump `MiniProject.exe` to the peak frame or render a 1600x900 card.\n"
            )
            title = f"Top Possessions — {cid_clean}"

        elif pid == "cross_match":
            metric = str(p.get("metric") or "meanSpacingM")
            res = self._trace_tool(  # type: ignore[attr-defined]
                trace,
                "compare_across_matches",
                {
                    "clip_ids": p.get("clip_ids"),
                    "team_code": p.get("team_code"),
                    "metric": metric,
                },
            )
            rows = res["rows"]
            summ = res["summary"]
            tables.append({
                "title": f"Cross-Match Comparison ({res['metric']})",
                "columns": [
                    "clipId", "gameDate", "code", "opponentCode", "value",
                    "offenseSegments", "offenseSec", "trustedPct", "resolvedBallCovPct",
                ],
                "rows": rows,
            })
            if rows:
                charts.append(_build_cross_match_chart(res))
            md = (
                f"## 跨场比赛横向对比 (Cross-Match Comparison — `{res['metric']}`)\n\n"
                f"- **Team-Match Rows**: `{len(rows)}` | "
                f"**Mean**: `{_fmt_num(summ['mean'], 3)}` | "
                f"**Min / Max**: `{_fmt_num(summ['min'], 3)}` / `{_fmt_num(summ['max'], 3)}` | "
                f"**Stdev**: `{_fmt_num(summ['stdev'], 3)}`\n"
            )
            title = f"Cross-Match Comparison — {res['metric']}"

        else:  # export_csv | export_md
            fmt = "csv" if pid == "export_csv" else "md"
            qt = str(p.get("query_type") or "match_summary")
            if not cid_clean and qt != "cross_match":
                raise ValueError(f"clip_id is required for preset '{pid}' with query_type='{qt}'")
            res = self._trace_tool(  # type: ignore[attr-defined]
                trace,
                "export_stats_table",
                {
                    "clip_id": cid_clean,
                    "query_type": qt,
                    "fmt": fmt,
                    "params": p.get("params") or {},
                },
            )
            exports.append(res)
            md = (
                f"## 统计表导出完成 (Export {fmt.upper()})\n\n"
                f"- **File**: `{res['filename']}` (`{res['rowCount']}` rows, `{res['bytes']}` bytes)\n"
                f"- **Download URL**: `{res['url']}`\n"
                f"- **Disk Path**: `{res['path']}`\n\n"
                f"```\n{res['preview']}\n```\n"
            )
            title = f"Export {fmt.upper()} — {res['filename']}"

        return {
            "ok": True,
            "mode": "deterministic_preset",
            "preset_id": pid,
            "clip_id": cid_clean,
            "title": title,
            "assistant_markdown": md,
            "tables": tables,
            "charts": charts,
            "citations": citations,
            "tool_trace": trace,
            "quality": quality,
            "cards": cards,
            "exports": exports,
        }
