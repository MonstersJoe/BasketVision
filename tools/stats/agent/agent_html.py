"""Standalone offline HTML5 tactical report exporter mixin for StatsAgent."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..engine import (
    _atomic_write_text,
    _safe_float,
    _safe_int,
    validate_safe_filename,
)
from .charts import (
    _REPORT_CSS,
    _build_on_off_diverging_chart,
    _build_player_zone_chart,
    _build_team_compare_chart,
    _fmt_num,
    _h,
    _render_html_table,
    _render_svg_on_off_diverging,
    _render_svg_player_zone,
    _render_svg_team_compare,
)


class _StatsAgentHtmlMixin:
    """Mixin implementing self-contained offline HTML tactical report export."""

    def _collect_report_evidence_cards(
        self,
        cid: str,
        bookmarks: list[dict[str, Any]],
        possessions_dur: list[dict[str, Any]],
        possessions_open: list[dict[str, Any]],
        total_frames: int,
        max_cards: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Render up to ``max_cards`` 1600x900 PNG cards as Base64 data URIs (bookmarks first)."""
        candidates: list[dict[str, Any]] = []
        seen_frames: set[int] = set()

        def _push(frame_idx: int, caption: str, detail: str, source: str) -> None:
            if frame_idx < 0 or (total_frames > 0 and frame_idx >= total_frames):
                return
            if frame_idx in seen_frames:
                return
            seen_frames.add(frame_idx)
            candidates.append({
                "frameIndex": frame_idx,
                "caption": caption,
                "detail": detail,
                "source": source,
            })

        for bm in bookmarks:
            fidx = _safe_int(bm.get("frameIndex"), -1)
            tstr = str(bm.get("timeStr") or "00:00")
            blbl = str(bm.get("label") or "").strip() or "Bookmark"
            _push(fidx, f"[{blbl} @ {tstr} | f={fidx}]", "Desktop Bookmark", "bookmark")

        for seg in possessions_open:
            if _safe_int(seg.get("openLookFrames"), 0) <= 0:
                continue
            pf = _safe_int(seg.get("peakFrame"), -1)
            tstr = str(seg.get("peakTimeStr") or "00:00")
            slbl = str(seg.get("label") or "SEG")
            det = (
                f"{seg.get('offenseCode', '')} {seg.get('kind', '')} · "
                f"Open Look {_fmt_num(seg.get('openLookPct'), 1, '%')} · "
                f"Spacing {_fmt_num(seg.get('spacingM'), 2, ' m')}"
            ).strip()
            _push(pf, f"[{slbl} @ {tstr} | f={pf}]", det, "open_look")

        for seg in possessions_dur:
            pf = _safe_int(seg.get("peakFrame"), -1)
            tstr = str(seg.get("peakTimeStr") or "00:00")
            slbl = str(seg.get("label") or "SEG")
            det = (
                f"{seg.get('offenseCode', '')} {seg.get('kind', '')} · "
                f"Duration {_fmt_num(seg.get('durationSec'), 1, 's')} · "
                f"Spacing {_fmt_num(seg.get('spacingM'), 2, ' m')}"
            ).strip()
            _push(pf, f"[{slbl} @ {tstr} | f={pf}]", det, "possession")

        embedded: list[dict[str, Any]] = []
        warnings: list[str] = []
        for cand in candidates[:max_cards]:
            fidx = int(cand["frameIndex"])
            try:
                res = self.engine.render_evidence_card(cid, frame_index=fidx, guard=True)  # type: ignore[attr-defined]
                if res.get("ok") and res.get("path"):
                    img_path = Path(str(res["path"]))
                    if img_path.is_file() and img_path.stat().st_size > 0:
                        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                        embedded.append({
                            **cand,
                            "width": _safe_int(res.get("width"), 1600),
                            "height": _safe_int(res.get("height"), 900),
                            "dataUri": f"data:image/png;base64,{b64}",
                        })
                    else:
                        warnings.append(f"Frame {fidx}: rendered card PNG missing on disk")
                else:
                    warnings.append(f"Frame {fidx}: {res.get('error') or 'evidence card unavailable'}")
            except (ValueError, RuntimeError, OSError) as exc:
                warnings.append(f"Frame {fidx}: {exc}")
        return embedded, warnings

    def export_html_report(
        self,
        clip_id: str,
        include_cards: bool = True,
        max_cards: int = 4,
    ) -> dict[str, Any]:
        """Generate a 100% self-contained offline single-page dark HTML tactical report.

        Writes atomically to ``bin/data/exports/stats/report_<clipId>_<utcstamp>.html``
        with inline SVG charts, styled HTML tables, desktop bookmarks/chalkboard summary,
        and optional Base64-embedded 1600x900 evidence cards (zero external URLs/scripts).
        """
        cid = self.engine.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        if not isinstance(include_cards, bool):
            raise ValueError(f"include_cards must be a boolean, got {type(include_cards).__name__}")
        if isinstance(max_cards, bool) or not isinstance(max_cards, int):
            raise ValueError(f"max_cards must be an integer, got {type(max_cards).__name__}")
        if max_cards < 0 or max_cards > 8:
            raise ValueError(f"max_cards must be in [0, 8], got {max_cards}")

        self.engine._ensure_ingested(cid)  # type: ignore[attr-defined]

        summary = self.engine.get_match_summary(cid)  # type: ignore[attr-defined]
        players_res = self.engine.query_player_stats(cid, sort_by="distanceM", limit=15)  # type: ignore[attr-defined]
        try:
            on_off_res: dict[str, Any] | None = self.engine.compare_splits(cid, split_by="player_on_off")  # type: ignore[attr-defined]
        except ValueError:
            on_off_res = None
        matchups_res = self.engine.query_matchups(cid, min_sec=2.0, limit=12)  # type: ignore[attr-defined]
        poss_dur_res = self.engine.query_possessions(cid, sort_by="durationSec", limit=12)  # type: ignore[attr-defined]
        poss_open_res = self.engine.query_possessions(cid, sort_by="openLookPct", limit=8)  # type: ignore[attr-defined]
        ann_res = self.engine.get_clip_annotations(cid)  # type: ignore[attr-defined]

        m = summary["match"]
        q = summary["quality"]
        teams_d = summary["teams"]
        counts = summary["counts"]
        players = list(players_res.get("players") or [])
        matchups = list(matchups_res.get("matchups") or [])
        possessions = list(poss_dur_res.get("possessions") or [])
        bookmarks = list(ann_res.get("bookmarks") or [])
        strokes = list(ann_res.get("strokes") or [])

        embedded_cards: list[dict[str, Any]] = []
        card_warnings: list[str] = []
        if include_cards and max_cards > 0:
            embedded_cards, card_warnings = self._collect_report_evidence_cards(
                cid,
                bookmarks,
                possessions,
                list(poss_open_res.get("possessions") or []),
                _safe_int(m.get("totalFrames"), 0),
                max_cards,
            )

        now_dt = datetime.now(timezone.utc)
        generated_at_utc = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        utcstamp = now_dt.strftime("%Y%m%dT%H%M%S_%fZ")
        html_doc = self._render_standalone_html_report(
            cid=cid,
            match=m,
            quality=q,
            teams=teams_d,
            counts=counts,
            players=players,
            on_off=on_off_res,
            matchups=matchups,
            possessions=possessions,
            bookmarks=bookmarks,
            strokes=strokes,
            embedded_cards=embedded_cards,
            card_warnings=card_warnings,
            generated_at_utc=generated_at_utc,
        )

        filename = validate_safe_filename(f"report_{cid}_{utcstamp}.html")
        out_path = self.engine.stats_exports_dir / filename  # type: ignore[attr-defined]
        byte_len = _atomic_write_text(out_path, html_doc, encoding="utf-8")

        return {
            "ok": True,
            "clipId": cid,
            "filename": filename,
            "path": str(out_path),
            "url": f"/api/export/{filename}",
            "bytes": byte_len,
            "cardCount": len(embedded_cards),
            "cardWarnings": card_warnings,
            "bookmarkCount": int(ann_res.get("bookmarkCount", 0)),
            "generatedAtUtc": generated_at_utc,
        }

    @staticmethod
    def _render_standalone_html_report(
        *,
        cid: str,
        match: dict[str, Any],
        quality: dict[str, Any],
        teams: dict[str, dict[str, Any]],
        counts: dict[str, Any],
        players: list[dict[str, Any]],
        on_off: dict[str, Any] | None,
        matchups: list[dict[str, Any]],
        possessions: list[dict[str, Any]],
        bookmarks: list[dict[str, Any]],
        strokes: list[dict[str, Any]],
        embedded_cards: list[dict[str, Any]],
        card_warnings: list[str],
        generated_at_utc: str,
    ) -> str:
        """Assemble self-contained dark HTML5 report (zero external links, zero JS)."""
        title = str(match.get("title") or cid)
        team_a = str(match.get("teamA") or "Team A")
        team_b = str(match.get("teamB") or "Team B")
        gdate = str(match.get("gameDate") or "--")
        dur_s = _safe_float(match.get("durationSec"), 0.0)
        fps = _safe_float(match.get("fps"), 0.0)
        tot_f = _safe_int(match.get("totalFrames"), 0)

        trusted = _safe_float(quality.get("trustedPct"), 0.0)
        ball_cov = _safe_float(quality.get("resolvedBallCovPct"), 0.0)
        dead_ov = _safe_int(quality.get("deadBallOverlap"), 0)
        untr_ov = _safe_int(quality.get("untrustedOverlap"), 0)
        jumps = _safe_int(quality.get("jumpsOver35m"), 0)
        audit_ok = dead_ov == 0 and untr_ov == 0
        t_cls = "pill-good" if trusted >= 85 else ("pill-warn" if trusted >= 65 else "pill-bad")
        b_cls = "pill-good" if ball_cov >= 80 else ("pill-warn" if ball_cov >= 55 else "pill-bad")
        a_cls = "pill-good" if audit_ok else "pill-warn"
        audit_lbl = (
            f"Audit: PASS (jumps={jumps})"
            if audit_ok
            else f"Audit: REVIEW (deadOv={dead_ov}, untrOv={untr_ov}, jumps={jumps})"
        )

        # Inline SVG charts
        chart_svgs: list[str] = []
        t_a_row = teams.get("A") or {}
        t_b_row = teams.get("B") or {}
        if t_a_row and t_b_row:
            chart_svgs.append(
                _render_svg_team_compare(
                    _build_team_compare_chart(
                        f"Team Formation Profile — {t_a_row.get('code', team_a)} vs {t_b_row.get('code', team_b)}",
                        str(t_a_row.get("code") or team_a),
                        str(t_b_row.get("code") or team_b),
                        t_a_row,
                        t_b_row,
                    )
                )
            )
        if players:
            chart_svgs.append(
                _render_svg_player_zone(
                    _build_player_zone_chart(
                        f"Top {min(8, len(players))} Players — Distance & Floor Zone Share",
                        players,
                        limit=8,
                    )
                )
            )
        if on_off is not None:
            chart_svgs.append(_render_svg_on_off_diverging(_build_on_off_diverging_chart(on_off)))

        # Tables
        team_rows = [teams[k] for k in ("A", "B") if k in teams]
        tbl_teams = _render_html_table(
            "Team Formation Comparison (Single Source of Truth)",
            [
                ("team", "Slot", False), ("code", "Team", False),
                ("offenseSegments", "Off Segs", True), ("transitionSegments", "Trans", True),
                ("offenseSec", "Off Sec", True), ("meanSpacingM", "Spacing (m)", True),
                ("meanWidthM", "Width (m)", True), ("meanDepthM", "Depth (m)", True),
                ("meanAreaM2", "Area (m²)", True), ("meanPaintCount", "Paint", True),
                ("meanThreeCount", "3PT", True), ("openLookFramePct", "Open %", True),
                ("meanNearestDefM", "Near Def (m)", True),
            ],
            team_rows,
        )
        tbl_players = _render_html_table(
            f"Player Workload & Spacing Leaderboard (Top {len(players)})",
            [
                ("displayName", "Player", False), ("teamCode", "Team", False),
                ("activeSec", "Active (s)", True), ("distanceM", "Dist (m)", True),
                ("speedMps", "Avg m/s", True), ("maxSpeedMps", "Max m/s", True),
                ("sprintCount", "Sprints", True), ("ballCarrySec", "Carry (s)", True),
                ("paintPct", "Paint %", True), ("threePct", "3PT %", True),
                ("cornerPct", "Corner %", True), ("openLookPct", "Open %", True),
                ("meanNearestDefM", "Near Def (m)", True),
            ],
            players,
        )

        on_off_html = ""
        if on_off is not None:
            ga, gb, dl = on_off["groupA"], on_off["groupB"], on_off["delta"]
            on_off_rows = [
                {"split": on_off["labelA"], **ga},
                {"split": on_off["labelB"], **gb},
                {
                    "split": "Delta (ON - OFF)",
                    "segmentCount": ga["segmentCount"] - gb["segmentCount"],
                    **{k: dl.get(k) for k in ("offenseSec", "meanSpacingM", "meanWidthM", "meanDepthM", "meanPaintCount", "meanThreeCount", "openLookPct", "meanNearestDefM")},
                },
            ]
            notes_html = "".join(f'<div class="note-box">{_h(n)}</div>' for n in (on_off.get("notes") or []))
            on_off_html = (
                '<section class="section"><h2>Primary Player ON/OFF Impact</h2>'
                + _render_html_table(
                    f"{on_off['labelA']} vs {on_off['labelB']}",
                    [
                        ("split", "Split", False), ("segmentCount", "Segs", True),
                        ("offenseSec", "Off Sec", True), ("meanSpacingM", "Spacing (m)", True),
                        ("meanWidthM", "Width (m)", True), ("meanDepthM", "Depth (m)", True),
                        ("meanPaintCount", "Paint", True), ("meanThreeCount", "3PT", True),
                        ("openLookPct", "Open %", True), ("meanNearestDefM", "Near Def (m)", True),
                    ],
                    on_off_rows,
                )
                + notes_html
                + "</section>"
            )

        tbl_matchups = _render_html_table(
            f"Top Defender Matchups ({len(matchups)} pairs, >= 2.0s)",
            [
                ("offenseDisplay", "Offense", False), ("defenderDisplay", "Defender", False),
                ("sharedSec", "Shared (s)", True), ("meanDistM", "Mean Dist (m)", True),
                ("minDistM", "Min Dist (m)", True), ("openLookPct", "Open %", True),
                ("screenCloseCount", "Screens", True), ("paintEntryCount", "Paint Ent.", True),
            ],
            matchups,
            empty_msg="No matchup pairs exceeded 2.0s shared time.",
        )

        poss_display = [
            {**p, "window": f"{p.get('startTimeStr', '')}–{p.get('endTimeStr', '')} (f={p.get('startFrame', 0)}..{p.get('endFrame', 0)})"}
            for p in possessions
        ]
        tbl_poss = _render_html_table(
            f"Key Live Possessions (Top {len(poss_display)} by Duration)",
            [
                ("label", "Seg", False), ("offenseCode", "Team", False), ("kind", "Kind", False),
                ("quarter", "Qtr", False), ("window", "Window", False), ("durationSec", "Dur (s)", True),
                ("spacingM", "Spacing (m)", True), ("widthM", "Width (m)", True),
                ("paintCount", "Paint", True), ("threeCount", "3PT", True),
                ("openLookPct", "Open %", True), ("primaryCarrierJersey", "Carrier #", False),
            ],
            poss_display,
        )

        # Bookmarks & Chalkboard annotations summary
        bm_rows = [
            {
                "frameIndex": b.get("frameIndex"),
                "timeStr": b.get("timeStr") or "00:00",
                "label": b.get("label") or f"Bookmark #{b.get('frameIndex', 0)}",
            }
            for b in bookmarks[:40]
        ]
        stroke_counts: dict[str, int] = {}
        for st in strokes:
            tname = str(st.get("tool") or "Stroke")
            stroke_counts[tname] = stroke_counts.get(tname, 0) + 1
        stroke_summary_rows = [
            {"tool": k, "count": v}
            for k, v in sorted(stroke_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        ann_html = (
            '<section class="section"><h2>Desktop Bookmarks &amp; Chalkboard Summary</h2>'
            + f'<div class="badges"><span class="pill mono">Bookmarks: {len(bookmarks)}</span>'
            + f'<span class="pill mono">Chalkboard Strokes: {len(strokes)}</span></div>'
            + _render_html_table(
                "Saved Desktop Bookmarks",
                [("frameIndex", "Frame", True), ("timeStr", "Time", False), ("label", "Label", False)],
                bm_rows,
                empty_msg="No desktop bookmarks recorded for this clip.",
            )
            + (
                _render_html_table(
                    "Chalkboard Strokes by Tool",
                    [("tool", "Drawing Tool", False), ("count", "Stroke Count", True)],
                    stroke_summary_rows,
                )
                if stroke_summary_rows
                else ""
            )
            + "</section>"
        )

        # Embedded 1600x900 Base64 evidence cards
        cards_section = ""
        if embedded_cards or card_warnings:
            tiles = "".join(
                '<figure class="card-tile" style="margin:0;">'
                f'<img src="{c["dataUri"]}" alt="{_h(c["caption"])}">'
                '<figcaption class="card-cap">'
                f'<span class="mono"><strong>{_h(c["caption"])}</strong></span>'
                f'<span>{_h(c["detail"])} ({_h(c["width"])}×{_h(c["height"])})</span>'
                "</figcaption></figure>"
                for c in embedded_cards
            )
            warn_html = (
                '<div class="note-box">Evidence card notes: '
                + _h(" | ".join(card_warnings[:6]))
                + "</div>"
                if card_warnings
                else ""
            )
            cards_section = (
                '<section class="section"><h2>1600×900 Visual Evidence Tactical Cards</h2>'
                + (f'<div class="cards-grid">{tiles}</div>' if tiles else "")
                + warn_html
                + "</section>"
            )

        charts_section = (
            '<section class="section"><h2>Visual Tactical Charts</h2>'
            f'<div class="charts-grid">{"".join(chart_svgs)}</div></section>'
            if chart_svgs
            else ""
        )

        return (
            "<!DOCTYPE html>\n"
            '<html lang="zh-CN">\n<head>\n'
            '<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>BasketVision Tactical Report · {_h(title)}</title>\n"
            f"<style>{_REPORT_CSS}</style>\n"
            "</head>\n<body>\n<main class=\"page\">\n"
            '<header class="hdr"><div>'
            f"<h1>{_h(title)}</h1>"
            '<div class="hdr-sub mono">'
            f"Clip: {_h(cid)} · Date: {_h(gdate)} · Duration: {_h(f'{dur_s:.1f}s')} "
            f"({_h(tot_f)} frames @ {_h(f'{fps:.2f}')} fps) · Live Segs: {_h(counts.get('liveSegments', 0))} · "
            f"Generated: {_h(generated_at_utc)}"
            "</div></div>"
            '<div class="badges">'
            f'<span class="pill pill-a mono">{_h(team_a)}</span>'
            f'<span class="pill pill-b mono">{_h(team_b)}</span>'
            f'<span class="pill {t_cls} mono">Trusted: {_h(f"{trusted:.1f}%")}</span>'
            f'<span class="pill {b_cls} mono">Ball Cov: {_h(f"{ball_cov:.1f}%")}</span>'
            f'<span class="pill {a_cls} mono">{_h(audit_lbl)}</span>'
            "</div></header>\n"
            + charts_section
            + '<section class="section"><h2>Team Formation &amp; Player Analytics</h2>'
            + tbl_teams
            + tbl_players
            + "</section>\n"
            + on_off_html
            + '<section class="section"><h2>Matchups &amp; Key Possessions</h2>'
            + tbl_matchups
            + tbl_poss
            + "</section>\n"
            + ann_html
            + cards_section
            + f'<footer class="foot mono">BasketVision Standalone Offline Tactical Report · {_h(cid)} · {_h(generated_at_utc)}</footer>\n'
            + "</main>\n</body>\n</html>\n"
        )
