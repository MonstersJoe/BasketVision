"""Desktop live context analytics mixin (segment & player modes) for StatsAgent."""

from __future__ import annotations

import time
from typing import Any

from ..engine import _safe_int
from .charts import (
    _build_on_off_diverging_chart,
    _build_player_zone_chart,
    _build_team_compare_chart,
    _fmt_delta,
    _fmt_num,
    _norm_jersey_local,
)


class _StatsAgentContextMixin:
    """Mixin implementing live Desktop segment and player context analysis."""

    def analyze_desktop_context(
        self,
        desktop_state: dict[str, Any] | None,
        mode: str,
        render_card: bool = True,
    ) -> dict[str, Any]:
        """Analyze live Desktop context (``mode='segment'`` or ``mode='player'``)."""
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in ("segment", "player"):
            raise ValueError(f"Invalid desktop context mode {mode!r}; expected 'segment' or 'player'")
        if not isinstance(desktop_state, dict) or not desktop_state:
            raise ValueError("Desktop state is missing or empty (MiniProject.exe offline)")

        raw_cid = desktop_state.get("clipId") if "clipId" in desktop_state else desktop_state.get("clip_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise ValueError("Desktop state has no active clipId")
        cid = self.engine.validate_clip_id(raw_cid.strip())  # type: ignore[attr-defined]

        try:
            self.engine.ensure_exported(cid, force=False)  # type: ignore[attr-defined]
        except FileNotFoundError:
            self.engine._ensure_ingested(cid)  # type: ignore[attr-defined]

        if norm_mode == "segment":
            return self._analyze_desktop_segment(cid, desktop_state, render_card=bool(render_card))
        return self._analyze_desktop_player(cid, desktop_state)

    def _analyze_desktop_segment(
        self,
        cid: str,
        desktop_state: dict[str, Any],
        render_card: bool = True,
    ) -> dict[str, Any]:
        raw_frame = desktop_state.get("frameIndex") if "frameIndex" in desktop_state else desktop_state.get("frame_index", 0)
        if isinstance(raw_frame, bool):
            raise ValueError("desktop_state.frameIndex must be an integer, not bool")
        frame_index = max(0, _safe_int(raw_frame, 0))
        active_seg_label = str(
            desktop_state.get("activeSegLabel") or desktop_state.get("active_seg_label") or ""
        ).strip()

        trace: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        seg_info = self.engine.get_segment_at_frame(cid, frame_index, active_seg_label=active_seg_label)  # type: ignore[attr-defined]
        trace.append({
            "tool": "get_segment_at_frame",
            "arguments": {"clip_id": cid, "frame_index": frame_index, "active_seg_label": active_seg_label or None},
            "ok": True,
            "elapsedMs": round((time.perf_counter() - t0) * 1000.0, 2),
            "result": {
                "matchType": seg_info["matchType"],
                "isCutaway": seg_info["isCutaway"],
                "frameDistance": seg_info["frameDistance"],
                "label": seg_info["segment"]["label"] if seg_info["segment"] else None,
            },
        })

        match_d = seg_info["match"]
        quality = seg_info["quality"]
        seg = seg_info["segment"]
        team_avg = seg_info["teamAverage"]
        delta = seg_info["deltaVsTeamAvg"]
        time_str = seg_info["timeStr"]

        tables: list[dict[str, Any]] = []
        charts: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        cards: list[dict[str, Any]] = []

        if seg is None:
            cit_text = f"[Cutaway @ {time_str} | f={frame_index}]"
            citations.append({
                "clipId": cid,
                "frameIndex": frame_index,
                "timeStr": time_str,
                "label": f"Cutaway @ {time_str} | f={frame_index}",
            })
            md = (
                f"## 当前桌面帧上下文分析 (Desktop Frame Context — `{cid}`)\n\n"
                f"- **Citation**: `{cit_text}`\n"
                f"- 当前帧 `#{frame_index}` (`{time_str}`) 未匹配到任何已记录战术回合（可能为切镜/死球或未切分片段）。\n"
            )
            title = f"Desktop Context — Cutaway #{frame_index}"
        else:
            lbl = seg["label"]
            cit_text = f"[{lbl} @ {time_str} | f={frame_index}]"
            carrier_sid = seg["primaryCarrierSid"]
            citations.append({
                "clipId": cid,
                "frameIndex": frame_index,
                "startFrame": seg["startFrame"],
                "endFrame": seg["endFrame"],
                "timeStr": time_str,
                "label": f"{lbl} @ {time_str} | f={frame_index}",
                "segId": seg["segId"],
                "segLabel": lbl,
                "selectSid": carrier_sid if carrier_sid >= 0 else None,
            })
            if seg["peakFrame"] != frame_index:
                citations.append({
                    "clipId": cid,
                    "frameIndex": seg["peakFrame"],
                    "startFrame": seg["startFrame"],
                    "endFrame": seg["endFrame"],
                    "timeStr": seg["peakTimeStr"],
                    "label": f"{lbl} Peak ({seg['offenseCode']} {seg['kind']}) @ {seg['peakTimeStr']}",
                    "segId": seg["segId"],
                    "segLabel": lbl,
                    "selectSid": carrier_sid if carrier_sid >= 0 else None,
                })

            metric_defs = (
                ("Width (m)", "widthM", "meanWidthM", 2, " m"),
                ("Depth (m)", "depthM", "meanDepthM", 2, " m"),
                ("Area (m²)", "areaM2", "meanAreaM2", 1, " m²"),
                ("Spacing (m)", "spacingM", "meanSpacingM", 2, " m"),
                ("Paint Count", "paintCount", "meanPaintCount", 2, ""),
                ("3PT Count", "threeCount", "meanThreeCount", 2, ""),
                ("Open Look %", "openLookPct", "openLookFramePct", 1, "%"),
                ("Nearest Def (m)", "meanNearestDefM", "meanNearestDefM", 2, " m"),
            )
            cmp_rows = []
            for m_label, sk, tk, digs, suf in metric_defs:
                s_val = seg.get(sk)
                t_val = team_avg.get(tk) if team_avg else None
                d_val = delta.get(sk)
                cmp_rows.append({
                    "metric": m_label,
                    "segmentValue": _fmt_num(s_val, digs, suf),
                    "teamMatchAvg": _fmt_num(t_val, digs, suf) if t_val is not None else "--",
                    "deltaVsAvg": _fmt_delta(d_val, digs, suf) if d_val is not None else "--",
                })
            tables.append({
                "title": f"Segment {lbl} ({seg['offenseCode']} {seg['kind']}) vs Team Match Average",
                "columns": ["metric", "segmentValue", "teamMatchAvg", "deltaVsAvg"],
                "rows": cmp_rows,
            })

            lineup_rows = []
            for p_obj in seg["onCourtAPlayers"] + seg["onCourtBPlayers"]:
                is_carrier = p_obj["selectionId"] == carrier_sid and carrier_sid >= 0
                lineup_rows.append({
                    "selectionId": p_obj["selectionId"],
                    "teamCode": p_obj["teamCode"],
                    "jersey": p_obj["jersey"] or "--",
                    "displayName": p_obj["displayName"],
                    "role": "Primary Carrier" if is_carrier else "On Court",
                })
            if lineup_rows:
                tables.append({
                    "title": f"On-Court Lineups for {lbl} ({len(seg['onCourtAPlayers'])}A / {len(seg['onCourtBPlayers'])}B)",
                    "columns": ["displayName", "teamCode", "jersey", "role"],
                    "rows": lineup_rows,
                })

            if team_avg:
                charts.append(
                    _build_team_compare_chart(
                        f"{lbl} ({seg['offenseCode']}) vs Team Match Avg",
                        f"{lbl} (当前回合)",
                        f"{seg['offenseCode']} 场均",
                        seg,
                        team_avg,
                        key_map=(
                            ("widthM", "meanWidthM", "Width", "m", "widthM", 15.0),
                            ("depthM", "meanDepthM", "Depth", "m", "depthM", 12.0),
                            ("spacingM", "meanSpacingM", "Spacing", "m", "spacingM", 8.0),
                            ("paintCount", "meanPaintCount", "Paint", "", "paintCount", 3.0),
                            ("threeCount", "meanThreeCount", "3PT", "", "threeCount", 4.0),
                            ("openLookPct", "openLookFramePct", "Open Look", "%", "openLookPct", 100.0),
                        ),
                    )
                )

            on_a_str = ", ".join(p["displayName"] for p in seg["onCourtAPlayers"]) or "--"
            on_b_str = ", ".join(p["displayName"] for p in seg["onCourtBPlayers"]) or "--"
            note_lines: list[str] = []
            if seg_info["matchType"] == "nearest_from_deadball":
                db_lbl = (seg_info.get("coveringDeadBall") or {}).get("label", "DeadBall")
                note_lines.append(
                    f"> 提示：当前帧 `#{frame_index}` 位于死球片段 `{db_lbl}` 内，已自动关联最近有效回合 **{lbl}**（相距 `{seg_info['frameDistance']}` 帧）。"
                )
            elif seg_info["matchType"] == "nearest":
                note_lines.append(
                    f"> 提示：当前帧 `#{frame_index}` 处于切镜/间隙区间，已自动关联最近有效回合 **{lbl}**（相距 `{seg_info['frameDistance']}` 帧）。"
                )
            elif seg_info["matchType"] == "exact_deadball":
                note_lines.append(
                    f"> 提示：当前帧 `#{frame_index}` 位于死球片段 `{lbl}` 内，本场尚无其他有效进攻回合。"
                )

            md = (
                f"## 当前回合深度剖析 · {lbl} ({seg['offenseCode']} {seg['kind']})\n\n"
                + ("\n".join(note_lines) + "\n\n" if note_lines else "")
                + f"- **Citation**: `{cit_text}` | **Window**: `{seg['startTimeStr']}–{seg['endTimeStr']}` "
                f"(`f={seg['startFrame']}..{seg['endFrame']}`, `{seg['durationSec']}s`, `{seg['quarter']}/{seg['half']}`)\n"
                f"- **Primary Ball Carrier**: **{seg['primaryCarrierDisplay']}** (`#{seg['primaryCarrierJersey'] or '--'}`)\n"
                f"- **Spacing & Geometry**: Width **{_fmt_num(seg['widthM'], 2, ' m')}** ({_fmt_delta(delta.get('widthM'), 2, ' m')}), "
                f"Depth **{_fmt_num(seg['depthM'], 2, ' m')}** ({_fmt_delta(delta.get('depthM'), 2, ' m')}), "
                f"Area **{_fmt_num(seg['areaM2'], 1, ' m²')}**, "
                f"Spacing **{_fmt_num(seg['spacingM'], 2, ' m')}** ({_fmt_delta(delta.get('spacingM'), 2, ' m')})\n"
                f"- **Shot Quality & Zones**: Paint **{_fmt_num(seg['paintCount'], 2)}**, 3PT **{_fmt_num(seg['threeCount'], 2)}**, "
                f"Open Look **{_fmt_num(seg['openLookPct'], 1, '%')}** ({_fmt_delta(delta.get('openLookPct'), 1, '%')}), "
                f"Nearest Def **{_fmt_num(seg['meanNearestDefM'], 2, ' m')}** ({_fmt_delta(delta.get('meanNearestDefM'), 2, ' m')})\n"
                f"- **On Court ({match_d['teamA']})**: {on_a_str}\n"
                f"- **On Court ({match_d['teamB']})**: {on_b_str}\n"
            )
            title = f"Current Segment — {lbl} ({seg['offenseCode']})"

        card_warning: str | None = None
        if render_card:
            total_frames = _safe_int(match_d.get("totalFrames"), 0)
            card_frame = min(frame_index, total_frames - 1) if total_frames > 0 else frame_index
            try:
                card_res = self._trace_tool(  # type: ignore[attr-defined]
                    trace,
                    "render_evidence_card",
                    {"clip_id": cid, "frame_index": card_frame, "guard": True},
                )
                if card_res.get("ok"):
                    cards.append(card_res)
                else:
                    card_warning = str(card_res.get("error") or "Evidence card unavailable")
            except (ValueError, RuntimeError, OSError) as exc:
                card_warning = str(exc)

        return {
            "ok": True,
            "mode": "desktop_context_segment",
            "context_mode": "segment",
            "clip_id": cid,
            "frame_index": frame_index,
            "citation_text": cit_text,
            "match_type": seg_info["matchType"],
            "is_cutaway": seg_info["isCutaway"],
            "frame_distance": seg_info["frameDistance"],
            "covering_deadball": seg_info.get("coveringDeadBall"),
            "segment": seg,
            "team_average": team_avg,
            "delta_vs_team_avg": delta,
            "card_warning": card_warning,
            "title": title,
            "assistant_markdown": md,
            "tables": tables,
            "charts": charts,
            "citations": citations,
            "tool_trace": trace,
            "quality": quality,
            "cards": cards,
            "exports": [],
        }

    def _analyze_desktop_player(
        self,
        cid: str,
        desktop_state: dict[str, Any],
    ) -> dict[str, Any]:
        raw_sid = desktop_state.get("selectedSid") if "selectedSid" in desktop_state else desktop_state.get("selected_sid")
        if isinstance(raw_sid, bool):
            raise ValueError("desktop_state.selectedSid must be an integer, not bool")
        selected_sid = _safe_int(raw_sid, -1) if raw_sid is not None else -1
        raw_jersey = desktop_state.get("selectedJersey") if "selectedJersey" in desktop_state else desktop_state.get("selected_jersey")
        selected_jersey = _norm_jersey_local(raw_jersey)

        if selected_sid < 0 and not selected_jersey:
            raise ValueError(
                "No player is currently selected on Desktop (selectedSid < 0 and selectedJersey empty)"
            )

        trace: list[dict[str, Any]] = []
        ps_res = self._trace_tool(  # type: ignore[attr-defined]
            trace,
            "query_player_stats",
            {"clip_id": cid, "sort_by": "distanceM", "limit": 200},
        )
        all_players: list[dict[str, Any]] = list(ps_res.get("players") or [])
        quality = ps_res.get("quality")

        target: dict[str, Any] | None = None
        if selected_sid >= 0:
            target = next((p for p in all_players if int(p["selectionId"]) == selected_sid), None)
        if target is None and selected_jersey:
            raw_team = desktop_state.get("selectedTeam") or desktop_state.get("selected_team")
            want_team = str(raw_team or "").strip().upper()
            jersey_matches = [
                p for p in all_players if _norm_jersey_local(p.get("jersey")) == selected_jersey
            ]
            if want_team:
                target = next(
                    (
                        p for p in jersey_matches
                        if str(p.get("team") or "").upper() == want_team
                        or str(p.get("teamCode") or "").upper() == want_team
                    ),
                    None,
                )
            if target is None and jersey_matches:
                target = jersey_matches[0]
        if target is None:
            raise ValueError(
                f"Selected player (sid={selected_sid}, jersey={selected_jersey or '--'}) not found in clip '{cid}'"
            )

        sid = int(target["selectionId"])
        disp = str(target["displayName"])
        on_off = self._trace_tool(  # type: ignore[attr-defined]
            trace,
            "compare_splits",
            {"clip_id": cid, "split_by": "player_on_off", "filter_a": f"sid:{sid}"},
        )
        mu_res = self._trace_tool(  # type: ignore[attr-defined]
            trace,
            "query_matchups",
            {"clip_id": cid, "min_sec": 0.5, "limit": 200},
        )
        player_matchups = [
            m for m in (mu_res.get("matchups") or [])
            if int(m.get("offenseSid", -1)) == sid or int(m.get("defenderSid", -1)) == sid
        ]

        tables: list[dict[str, Any]] = [
            {
                "title": f"Player Profile — {disp}",
                "columns": [
                    "displayName", "teamCode", "jersey", "activeSec", "distanceM",
                    "speedMps", "maxSpeedMps", "sprintCount", "ballCarrySec",
                    "paintPct", "threePct", "cornerPct", "openLookPct", "meanNearestDefM",
                ],
                "rows": [target],
            }
        ]
        if target.get("byQuarter"):
            tables.append({
                "title": f"Quarter Splits — {disp}",
                "columns": ["quarter", "half", "activeSec", "distanceM", "speedMps", "sprintCount", "ballCarrySec", "openLookPct"],
                "rows": target["byQuarter"],
            })

        ga, gb, dl = on_off["groupA"], on_off["groupB"], on_off["delta"]
        tables.append({
            "title": f"On/Off Team Impact — {disp}",
            "columns": [
                "split", "segmentCount", "offenseSec", "meanSpacingM",
                "meanWidthM", "meanDepthM", "meanPaintCount", "meanThreeCount",
                "openLookPct", "meanNearestDefM",
            ],
            "rows": [
                {"split": on_off["labelA"], **ga},
                {"split": on_off["labelB"], **gb},
                {
                    "split": "Delta (ON - OFF)",
                    "segmentCount": ga["segmentCount"] - gb["segmentCount"],
                    **{k: dl[k] for k in ("offenseSec", "meanSpacingM", "meanWidthM", "meanDepthM", "meanPaintCount", "meanThreeCount", "openLookPct", "meanNearestDefM")},
                },
            ],
        })
        if player_matchups:
            tables.append({
                "title": f"Direct Matchups Involving {disp}",
                "columns": [
                    "offenseDisplay", "defenderDisplay", "sharedSec",
                    "meanDistM", "minDistM", "openLookPct", "screenCloseCount", "paintEntryCount",
                ],
                "rows": player_matchups[:12],
            })

        # Build charts: On/Off diverging delta + Zone profile vs same-team peers
        charts: list[dict[str, Any]] = [_build_on_off_diverging_chart(on_off)]
        peers = [target] + [
            p for p in all_players
            if p["team"] == target["team"] and int(p["selectionId"]) != sid
        ][:7]
        charts.append(
            _build_player_zone_chart(
                f"{target['teamCode'] or target['team']} Workload & Zone Profile (Focus: {disp})",
                peers,
                limit=8,
            )
        )

        # Deduplicate citations from On/Off + direct matchups
        citations: list[dict[str, Any]] = []
        seen_cits: set[tuple[int, str]] = set()
        for c in list(on_off.get("citations") or []) + [
            m["citation"] for m in player_matchups[:8] if m.get("citation")
        ]:
            key = (int(c.get("frameIndex", -1)), str(c.get("label", "")))
            if key[0] >= 0 and key not in seen_cits:
                seen_cits.add(key)
                citations.append(c)

        notes_md = "\n".join(f"- **Note**: {n}" for n in on_off.get("notes") or [])
        mu_summary = (
            f"Primary matchup: **{player_matchups[0]['offenseDisplay']}** vs **{player_matchups[0]['defenderDisplay']}** "
            f"(`{player_matchups[0]['sharedSec']}s`, mean dist `{player_matchups[0]['meanDistM']} m`, open look `{player_matchups[0]['openLookPct']}%`)."
            if player_matchups
            else "No direct matchup pairings above 0.5s recorded."
        )
        md = (
            f"## 球员深度球探报告 · {disp}\n\n"
            f"- **Clip**: `{cid}` | **Selection ID**: `SID {sid}` | **Team**: `{target['teamCode'] or target['team']}`\n"
            f"- **Workload & Speed**: Active **{_fmt_num(target['activeSec'], 1, 's')}**, Distance **{_fmt_num(target['distanceM'], 1, ' m')}**, "
            f"Avg/Max Speed **{_fmt_num(target['speedMps'], 2)} / {_fmt_num(target['maxSpeedMps'], 2)} m/s**, "
            f"Sprints `{target['sprintCount']}`, Ball Carry **{_fmt_num(target['ballCarrySec'], 1, 's')}**\n"
            f"- **Floor Zones & Shooting Space**: Paint **{_fmt_num(target['paintPct'], 1, '%')}**, 3PT **{_fmt_num(target['threePct'], 1, '%')}** "
            f"(Corner **{_fmt_num(target['cornerPct'], 1, '%')}**), Open Look **{_fmt_num(target['openLookPct'], 1, '%')}**, "
            f"Nearest Def **{_fmt_num(target['meanNearestDefM'], 2, ' m')}**\n"
            f"- **On/Off Impact**: ON `{ga['segmentCount']}` segs vs OFF `{gb['segmentCount']}` segs — "
            f"Spacing **{_fmt_delta(dl['meanSpacingM'], 2, ' m')}**, Open Look **{_fmt_delta(dl['openLookPct'], 1, '%')}**, "
            f"Nearest Def **{_fmt_delta(dl['meanNearestDefM'], 2, ' m')}**\n"
            f"- **Matchups ({len(player_matchups)})**: {mu_summary}\n"
        )
        if notes_md:
            md += f"\n{notes_md}\n"

        return {
            "ok": True,
            "mode": "desktop_context_player",
            "context_mode": "player",
            "clip_id": cid,
            "player": target,
            "on_off": on_off,
            "matchups": player_matchups,
            "title": f"Player Scouting — {disp}",
            "assistant_markdown": md,
            "tables": tables,
            "charts": charts,
            "citations": citations,
            "tool_trace": trace,
            "quality": quality,
            "cards": [],
            "exports": [],
        }
