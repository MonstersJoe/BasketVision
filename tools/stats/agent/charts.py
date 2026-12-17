"""Structured offline SVG chart payload builders and HTML/SVG rendering utilities."""

from __future__ import annotations

import html
import math
import re
from typing import Any

from ..engine import _safe_float, _safe_int

_CROSS_MATCH_UNITS: dict[str, str] = {
    "meanSpacingM": "m",
    "meanWidthM": "m",
    "meanDepthM": "m",
    "meanAreaM2": "m²",
    "meanCompactnessM": "m",
    "meanPaintCount": "",
    "meanThreeCount": "",
    "openLookFramePct": "%",
    "meanNearestDefM": "m",
    "offenseSec": "s",
    "offenseSegments": "",
    "transitionSegments": "",
    "secondChanceSegments": "",
    "freeThrowSegments": "",
    "liveFrames": "",
}

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

_REPORT_CSS = """
:root{--bg:#0E1117;--bg2:#0A0D12;--card:#161B22;--card2:#1C222B;--border:#2A3241;--text:#ECEEF0;--sec:#B6BEC9;--muted:#878B94;--ta:#4C7FE8;--tb:#F2713D;--good:#3FB950;--warn:#E0AE46;--bad:#F85149;--accent:#58A6FF;--mono:ui-monospace,'Cascadia Mono','JetBrains Mono',Consolas,monospace;--sans:'Segoe UI','PingFang SC','Microsoft YaHei',system-ui,-apple-system,sans-serif;}
*{box-sizing:border-box;}
body{margin:0;padding:24px;background:var(--bg);color:var(--text);font-family:var(--sans);font-size:13px;line-height:1.5;}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums;}
.page{max-width:1240px;margin:0 auto;display:flex;flex-direction:column;gap:18px;}
.hdr{background:linear-gradient(145deg,#161B22 0%,#111827 100%);border:1px solid var(--border);border-radius:12px;padding:18px 22px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:14px;}
.hdr h1{margin:0 0 6px 0;font-size:21px;letter-spacing:0.01em;}
.hdr-sub{color:var(--sec);font-size:12px;}
.badges{display:flex;flex-wrap:wrap;gap:7px;align-items:center;}
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--card2);color:var(--sec);}
.pill-a{border-color:rgba(76,127,232,0.55);background:rgba(76,127,232,0.16);color:#90B4FF;}
.pill-b{border-color:rgba(242,113,61,0.55);background:rgba(242,113,61,0.16);color:#FFA27A;}
.pill-good{border-color:rgba(63,185,80,0.45);background:rgba(63,185,80,0.14);color:#7EE787;}
.pill-warn{border-color:rgba(224,174,70,0.45);background:rgba(224,174,70,0.14);color:#F2CC60;}
.pill-bad{border-color:rgba(248,81,73,0.45);background:rgba(248,81,73,0.14);color:#FF7B72;}
.section{background:var(--card);border:1px solid var(--border);border-radius:11px;padding:15px 17px;display:flex;flex-direction:column;gap:12px;}
.section h2{margin:0;font-size:14px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;color:var(--accent);border-bottom:1px solid var(--border);padding-bottom:7px;}
.charts-grid{display:grid;grid-template-columns:1fr;gap:12px;}
.chart-card{background:var(--bg2);border:1px solid var(--border);border-radius:8px;padding:10px 12px;}
.chart-head{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;}
.chart-title{font-size:12px;font-weight:700;color:var(--sec);}
.chart-legend{display:inline-flex;gap:10px;flex-wrap:wrap;font-size:11px;color:var(--muted);}
.chart-legend-item{display:inline-flex;align-items:center;gap:4px;}
.chart-swatch{width:10px;height:10px;border-radius:2px;display:inline-block;}
svg.chart-svg{width:100%;height:auto;display:block;}
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:8px;background:var(--bg2);}
.table-caption{padding:7px 11px;font-size:12px;font-weight:700;color:var(--sec);background:#121721;border-bottom:1px solid var(--border);}
table.data-table{width:100%;border-collapse:collapse;font-size:12px;}
table.data-table th{text-align:left;padding:7px 9px;background:#131924;color:var(--muted);font-size:11px;font-weight:700;border-bottom:1px solid var(--border);white-space:nowrap;}
table.data-table th.num,table.data-table td.num{text-align:right;}
table.data-table td{padding:6px 9px;border-bottom:1px solid #1C2330;white-space:nowrap;}
table.data-table tr:last-child td{border-bottom:none;}
.empty-note{padding:12px;color:var(--muted);font-size:12px;}
.cards-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px;}
.card-tile{background:var(--bg2);border:1px solid var(--border);border-radius:9px;overflow:hidden;display:flex;flex-direction:column;}
.card-tile img{width:100%;height:auto;display:block;background:#05070A;}
.card-cap{padding:8px 11px;font-size:11px;color:var(--sec);border-top:1px solid #1E2533;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;}
.note-box{background:rgba(224,174,70,0.1);border:1px solid rgba(224,174,70,0.4);color:#F2CC60;border-radius:7px;padding:8px 11px;font-size:12px;}
.foot{text-align:center;color:var(--muted);font-size:11px;padding:6px 0 12px 0;}
@media print{body{background:#0E1117;padding:8px;} .section,.card-tile{break-inside:avoid;}}
""".strip()


def _norm_jersey_local(raw: Any) -> str:
    """Normalize a jersey number string locally without external dependencies."""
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


def _build_team_compare_chart(
    title: str,
    label_a: str,
    label_b: str,
    metrics_a: dict[str, Any],
    metrics_b: dict[str, Any],
    *,
    key_map: tuple[tuple[str, str, str, str, str, float], ...] | None = None,
    color_a: str = "#4C7FE8",
    color_b: str = "#F2713D",
) -> dict[str, Any]:
    """Build ``team_compare_bars`` chart spec for side-by-side grouped horizontal bars."""
    specs = key_map or (
        ("meanWidthM", "meanWidthM", "Width", "m", "meanWidthM", 15.0),
        ("meanDepthM", "meanDepthM", "Depth", "m", "meanDepthM", 12.0),
        ("meanSpacingM", "meanSpacingM", "Spacing", "m", "meanSpacingM", 8.0),
        ("meanPaintCount", "meanPaintCount", "Paint", "", "meanPaintCount", 3.0),
        ("meanThreeCount", "meanThreeCount", "3PT", "", "meanThreeCount", 4.0),
        ("openLookFramePct", "openLookFramePct", "Open Look", "%", "openLookFramePct", 100.0),
    )
    items: list[dict[str, Any]] = []
    for ka, kb, lbl, unit, key_id, scale_floor in specs:
        va = round(_safe_float(metrics_a.get(ka), 0.0), 2)
        vb = round(_safe_float(metrics_b.get(kb), 0.0), 2)
        items.append({
            "key": key_id,
            "label": lbl,
            "unit": unit,
            "a": va,
            "b": vb,
            "scaleMax": round(max(va, vb, scale_floor * 0.25, 0.1), 2),
        })
    return {
        "type": "team_compare_bars",
        "title": title,
        "seriesA": {"label": label_a, "color": color_a},
        "seriesB": {"label": label_b, "color": color_b},
        "metrics": items,
    }


def _build_player_zone_chart(
    title: str,
    players: list[dict[str, Any]],
    limit: int = 8,
) -> dict[str, Any]:
    """Build ``player_zone_bars`` chart spec (top N distance + Paint/3PT/Corner stacked bars)."""
    rows: list[dict[str, Any]] = []
    for p in players[: max(1, limit)]:
        jersey = str(p.get("jersey") or "")
        pname = str(p.get("playerName") or "")
        tcode = str(p.get("teamCode") or p.get("team") or "")
        if pname and jersey:
            short_lbl = f"{pname} (#{jersey})"
        elif jersey:
            short_lbl = f"{tcode} #{jersey}".strip()
        else:
            short_lbl = str(p.get("displayName") or f"SID {p.get('selectionId', '')}")
        rows.append({
            "selectionId": _safe_int(p.get("selectionId"), -1),
            "label": short_lbl,
            "team": str(p.get("team") or "UNK"),
            "teamCode": tcode,
            "distanceM": round(_safe_float(p.get("distanceM"), 0.0), 1),
            "paintPct": round(max(0.0, min(100.0, _safe_float(p.get("paintPct"), 0.0))), 1),
            "threePct": round(max(0.0, min(100.0, _safe_float(p.get("threePct"), 0.0))), 1),
            "cornerPct": round(max(0.0, min(100.0, _safe_float(p.get("cornerPct"), 0.0))), 1),
        })
    return {
        "type": "player_zone_bars",
        "title": title,
        "players": rows,
    }


def _build_on_off_diverging_chart(split_res: dict[str, Any]) -> dict[str, Any]:
    """Build ``on_off_diverging`` chart spec centered at 0 for ON minus OFF deltas."""
    ga = split_res.get("groupA") or {}
    gb = split_res.get("groupB") or {}
    dl = split_res.get("delta") or {}
    player_disp = (split_res.get("player") or {}).get("displayName") or split_res.get("labelA", "Player")
    specs = (
        ("meanSpacingM", "Spacing", "m", 1.5),
        ("meanWidthM", "Width", "m", 2.5),
        ("meanDepthM", "Depth", "m", 2.0),
        ("meanPaintCount", "Paint Cnt", "", 1.0),
        ("meanThreeCount", "3PT Cnt", "", 1.0),
        ("openLookPct", "Open Look", "%", 25.0),
        ("meanNearestDefM", "Nearest Def", "m", 1.0),
    )
    items: list[dict[str, Any]] = []
    for k, lbl, unit, floor_span in specs:
        raw_d = dl.get(k)
        d_val = None if raw_d is None else round(_safe_float(raw_d, 0.0), 2)
        items.append({
            "key": k,
            "label": lbl,
            "unit": unit,
            "on": round(_safe_float(ga.get(k), 0.0), 2),
            "off": round(_safe_float(gb.get(k), 0.0), 2),
            "delta": d_val,
            "scaleMax": round(max(abs(d_val or 0.0), floor_span), 2),
        })
    return {
        "type": "on_off_diverging",
        "title": f"On/Off Impact Delta — {player_disp}",
        "labelA": str(split_res.get("labelA") or "ON"),
        "labelB": str(split_res.get("labelB") or "OFF"),
        "emptyA": bool(ga.get("empty")),
        "emptyB": bool(gb.get("empty")),
        "metrics": items,
    }


def _build_cross_match_chart(cross_res: dict[str, Any]) -> dict[str, Any]:
    """Build ``cross_match_bars`` horizontal bar chart spec across exported clips."""
    metric = str(cross_res.get("metric") or "meanSpacingM")
    unit = _CROSS_MATCH_UNITS.get(metric, "")
    summ = cross_res.get("summary") or {}
    items: list[dict[str, Any]] = []
    for r in (cross_res.get("rows") or [])[:16]:
        code = str(r.get("code") or r.get("team") or "")
        opp = str(r.get("opponentCode") or "")
        gdate = str(r.get("gameDate") or "")
        cid = str(r.get("clipId") or "")
        tag = gdate if gdate else cid[:14]
        lbl = f"{code} vs {opp} ({tag})" if opp else f"{code} ({tag})"
        items.append({
            "label": lbl,
            "clipId": cid,
            "team": str(r.get("team") or "A"),
            "code": code,
            "value": round(_safe_float(r.get("value"), 0.0), 2),
        })
    return {
        "type": "cross_match_bars",
        "title": f"Cross-Match Comparison — {metric}",
        "metric": metric,
        "unit": unit,
        "mean": round(_safe_float(summ["mean"]), 2) if summ.get("mean") is not None else None,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Offline Standalone HTML Report Builders (Pure HTML5 + Inline SVG, Zero CDN)
# ---------------------------------------------------------------------------


def _h(val: Any) -> str:
    """Strictly HTML-escape any dynamic text or attribute value."""
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def _svg_hex(val: Any, fallback: str) -> str:
    """Validate a 6-digit hex color string or return ``fallback``."""
    s = str(val or "").strip()
    return s if _HEX_COLOR_RE.fullmatch(s) else fallback


def _svg_coord(val: float, fallback: float = 0.0) -> str:
    """Format a finite SVG coordinate to 1 decimal place."""
    f = float(val) if math.isfinite(val) else fallback
    return f"{f:.1f}"


def _svg_trunc(val: Any, max_len: int) -> str:
    """Truncate label text for SVG rendering with ellipsis."""
    s = str(val or "")
    return (s[: max(1, max_len - 1)] + "…") if len(s) > max_len else s


def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    """Format numeric value or return ``--`` if missing."""
    if val is None:
        return "--"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{f:.{digits}f}{suffix}"


def _fmt_delta(val: Any, digits: int = 2, suffix: str = "") -> str:
    """Format signed delta value or return ``--`` if missing."""
    if val is None:
        return "--"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    sign = "+" if f > 0 else ""
    return f"{sign}{f:.{digits}f}{suffix}"


def _render_svg_team_compare(chart: dict[str, Any]) -> str:
    """Render ``team_compare_bars`` chart spec as pure inline SVG."""
    metrics = chart.get("metrics") or []
    if not metrics:
        return ""
    sa = chart.get("seriesA") or {}
    sb = chart.get("seriesB") or {}
    col_a = _svg_hex(sa.get("color"), "#4C7FE8")
    col_b = _svg_hex(sb.get("color"), "#F2713D")
    lbl_a = str(sa.get("label") or "Team A")
    lbl_b = str(sb.get("label") or "Team B")
    w, row_h, pad_l, pad_r, pad_t, bar_h = 680, 38, 96, 82, 8, 12
    bar_max = w - pad_l - pad_r
    h = pad_t + len(metrics) * row_h + 8
    parts: list[str] = []
    for idx, m in enumerate(metrics):
        y = pad_t + idx * row_h
        va = _safe_float(m.get("a"), 0.0)
        vb = _safe_float(m.get("b"), 0.0)
        unit = str(m.get("unit") or "")
        scale = max(va, vb, _safe_float(m.get("scaleMax"), 0.0), 0.1)
        wa = max(2.0, min(float(bar_max), (max(0.0, va) / scale) * bar_max))
        wb = max(2.0, min(float(bar_max), (max(0.0, vb) / scale) * bar_max))
        digs = 1 if unit == "%" else 2
        fmt_a = f"{va:.{digs}f}" + (f" {unit}" if unit else "")
        fmt_b = f"{vb:.{digs}f}" + (f" {unit}" if unit else "")
        mlbl = str(m.get("label") or m.get("key") or "")
        tip = f"{mlbl}: {lbl_a} {fmt_a} vs {lbl_b} {fmt_b}"
        parts.append(
            f"<g><title>{_h(tip)}</title>"
            f'<text x="{_svg_coord(pad_l - 8)}" y="{_svg_coord(y + 18)}" text-anchor="end" fill="#B6BEC9" font-size="11" font-weight="600">{_h(_svg_trunc(mlbl, 13))}</text>'
            f'<rect x="{_svg_coord(pad_l)}" y="{_svg_coord(y + 2)}" width="{_svg_coord(bar_max)}" height="{bar_h}" rx="3" fill="#131924"/>'
            f'<rect x="{_svg_coord(pad_l)}" y="{_svg_coord(y + 2)}" width="{_svg_coord(wa)}" height="{bar_h}" rx="3" fill="{col_a}"/>'
            f'<text x="{_svg_coord(pad_l + wa + 6)}" y="{_svg_coord(y + 12)}" fill="#CFE0FF" font-size="10" class="mono">{_h(fmt_a)}</text>'
            f'<rect x="{_svg_coord(pad_l)}" y="{_svg_coord(y + 17)}" width="{_svg_coord(bar_max)}" height="{bar_h}" rx="3" fill="#131924"/>'
            f'<rect x="{_svg_coord(pad_l)}" y="{_svg_coord(y + 17)}" width="{_svg_coord(wb)}" height="{bar_h}" rx="3" fill="{col_b}"/>'
            f'<text x="{_svg_coord(pad_l + wb + 6)}" y="{_svg_coord(y + 27)}" fill="#FFC5AB" font-size="10" class="mono">{_h(fmt_b)}</text>'
            "</g>"
        )
    title = str(chart.get("title") or "Team Formation Comparison")
    legend = (
        '<div class="chart-legend">'
        f'<span class="chart-legend-item"><span class="chart-swatch" style="background:{col_a}"></span>{_h(lbl_a)}</span>'
        f'<span class="chart-legend-item"><span class="chart-swatch" style="background:{col_b}"></span>{_h(lbl_b)}</span>'
        "</div>"
    )
    return (
        '<div class="chart-card">'
        f'<div class="chart-head"><span class="chart-title">{_h(title)}</span>{legend}</div>'
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_h(title)}">{"".join(parts)}</svg>'
        "</div>"
    )


def _render_svg_player_zone(chart: dict[str, Any]) -> str:
    """Render ``player_zone_bars`` chart spec (top 8 distance + Paint/3PT/Corner stacked bars)."""
    players = (chart.get("players") or [])[:8]
    if not players:
        return ""
    w, row_h, pad_t, name_w, dist_w, gap, zone_w = 740, 28, 22, 152, 210, 58, 240
    dist_x = name_w + 6
    zone_x = dist_x + dist_w + gap
    h = pad_t + len(players) * row_h + 8
    max_dist = max([10.0] + [max(0.0, _safe_float(p.get("distanceM"), 0.0)) for p in players])
    parts: list[str] = [
        f'<text x="{_svg_coord(dist_x)}" y="13" fill="#878B94" font-size="10" font-weight="700">DISTANCE (m)</text>',
        f'<text x="{_svg_coord(zone_x)}" y="13" fill="#878B94" font-size="10" font-weight="700">COURT ZONES (Paint / 3PT / Corner)</text>',
    ]
    for idx, p in enumerate(players):
        y = pad_t + idx * row_h
        dist = max(0.0, _safe_float(p.get("distanceM"), 0.0))
        dw = max(2.0, (dist / max_dist) * dist_w)
        team = str(p.get("team") or "")
        t_col = "#4C7FE8" if team == "A" else ("#F2713D" if team == "B" else "#6E7781")
        paint = max(0.0, _safe_float(p.get("paintPct"), 0.0))
        three = max(0.0, _safe_float(p.get("threePct"), 0.0))
        corner = max(0.0, min(three, _safe_float(p.get("cornerPct"), 0.0)))
        arc3 = max(0.0, three - corner)
        raw_sum = paint + arc3 + corner
        norm = (100.0 / raw_sum) if raw_sum > 100.0 else 1.0
        wp = (paint * norm / 100.0) * zone_w
        wa = (arc3 * norm / 100.0) * zone_w
        wc = (corner * norm / 100.0) * zone_w
        wo = max(0.0, zone_w - wp - wa - wc)
        lbl = str(p.get("label") or "")
        tip = f"{lbl} — Dist {dist:.1f} m | Paint {paint:.1f}% | 3PT {three:.1f}% (Corner {corner:.1f}%)"
        parts.append(
            f"<g><title>{_h(tip)}</title>"
            f'<text x="{_svg_coord(name_w)}" y="{_svg_coord(y + 15)}" text-anchor="end" fill="#ECEEF0" font-size="11">{_h(_svg_trunc(lbl, 21))}</text>'
            f'<rect x="{_svg_coord(dist_x)}" y="{_svg_coord(y + 4)}" width="{dist_w}" height="14" rx="3" fill="#131924"/>'
            f'<rect x="{_svg_coord(dist_x)}" y="{_svg_coord(y + 4)}" width="{_svg_coord(dw)}" height="14" rx="3" fill="{t_col}"/>'
            f'<text x="{_svg_coord(dist_x + dw + 5)}" y="{_svg_coord(y + 15)}" fill="#B6BEC9" font-size="10" class="mono">{_h(f"{dist:.0f}m")}</text>'
            f'<rect x="{_svg_coord(zone_x)}" y="{_svg_coord(y + 4)}" width="{_svg_coord(wp)}" height="14" fill="#F2713D"/>'
            f'<rect x="{_svg_coord(zone_x + wp)}" y="{_svg_coord(y + 4)}" width="{_svg_coord(wa)}" height="14" fill="#4C7FE8"/>'
            f'<rect x="{_svg_coord(zone_x + wp + wa)}" y="{_svg_coord(y + 4)}" width="{_svg_coord(wc)}" height="14" fill="#3FB950"/>'
            f'<rect x="{_svg_coord(zone_x + wp + wa + wc)}" y="{_svg_coord(y + 4)}" width="{_svg_coord(wo)}" height="14" fill="#252E3D"/>'
            f'<text x="{_svg_coord(zone_x + zone_w + 6)}" y="{_svg_coord(y + 15)}" fill="#878B94" font-size="9.5" class="mono">{_h(f"{paint:.0f}/{three:.0f}%")}</text>'
            "</g>"
        )
    title = str(chart.get("title") or "Top 8 Players — Distance & Zone Distribution")
    legend = (
        '<div class="chart-legend">'
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#F2713D"></span>Paint</span>'
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#4C7FE8"></span>Arc 3PT</span>'
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#3FB950"></span>Corner 3</span>'
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#252E3D"></span>Mid/Other</span>'
        "</div>"
    )
    return (
        '<div class="chart-card">'
        f'<div class="chart-head"><span class="chart-title">{_h(title)}</span>{legend}</div>'
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_h(title)}">{"".join(parts)}</svg>'
        "</div>"
    )


def _render_svg_on_off_diverging(chart: dict[str, Any]) -> str:
    """Render ``on_off_diverging`` chart spec centered at 0 for ON minus OFF deltas."""
    metrics = chart.get("metrics") or []
    if not metrics:
        return ""
    w, row_h, pad_l, pad_r, pad_t = 680, 30, 106, 24, 18
    plot_w = w - pad_l - pad_r
    mid_x = pad_l + plot_w / 2.0
    half_w = max(60.0, plot_w / 2.0 - 68.0)
    h = pad_t + len(metrics) * row_h + 10
    parts: list[str] = [
        f'<line x1="{_svg_coord(mid_x)}" y1="{_svg_coord(pad_t - 4)}" x2="{_svg_coord(mid_x)}" y2="{_svg_coord(h - 6)}" stroke="#3B465A" stroke-width="1.2" stroke-dasharray="3 3"/>',
        f'<text x="{_svg_coord(mid_x)}" y="12" text-anchor="middle" fill="#878B94" font-size="10" class="mono">0 (ON - OFF)</text>',
    ]
    for idx, m in enumerate(metrics):
        y = pad_t + idx * row_h
        raw_d = m.get("delta")
        unit = str(m.get("unit") or "")
        digs = 1 if unit == "%" else 2
        mlbl = str(m.get("label") or m.get("key") or "")
        on_s = _fmt_num(m.get("on"), digs)
        off_s = _fmt_num(m.get("off"), digs)
        if raw_d is None or isinstance(raw_d, bool) or not math.isfinite(_safe_float(raw_d, float("nan"))):
            tip = f"{mlbl}: ON {on_s} / OFF {off_s} (Delta N/A)"
            parts.append(
                f"<g><title>{_h(tip)}</title>"
                f'<text x="{_svg_coord(pad_l - 8)}" y="{_svg_coord(y + 17)}" text-anchor="end" fill="#B6BEC9" font-size="11">{_h(_svg_trunc(mlbl, 13))}</text>'
                f'<text x="{_svg_coord(mid_x + 8)}" y="{_svg_coord(y + 17)}" fill="#878B94" font-size="10" class="mono">N/A (single split)</text></g>'
            )
            continue
        d = float(raw_d)
        scale = max(abs(d), _safe_float(m.get("scaleMax"), 1.0), 0.1)
        bw = max(3.0, min(half_w, (abs(d) / scale) * half_w))
        pos = d >= 0.0
        bx = mid_x if pos else (mid_x - bw)
        col = "#3FB950" if pos else "#F85149"
        txt_col = "#7EE787" if pos else "#FF7B72"
        d_txt = f"{'+' if (pos and d > 0.0) else ''}{d:.{digs}f}" + (f" {unit}" if unit else "")
        tx = (mid_x + bw + 6.0) if pos else (mid_x - bw - 6.0)
        anchor = "start" if pos else "end"
        tip = f"{mlbl}: ON {on_s}{unit} vs OFF {off_s}{unit} (Delta {d_txt})"
        parts.append(
            f"<g><title>{_h(tip)}</title>"
            f'<text x="{_svg_coord(pad_l - 8)}" y="{_svg_coord(y + 17)}" text-anchor="end" fill="#B6BEC9" font-size="11" font-weight="600">{_h(_svg_trunc(mlbl, 13))}</text>'
            f'<rect x="{_svg_coord(pad_l)}" y="{_svg_coord(y + 5)}" width="{_svg_coord(plot_w)}" height="16" rx="3" fill="#131924"/>'
            f'<rect x="{_svg_coord(bx)}" y="{_svg_coord(y + 5)}" width="{_svg_coord(bw)}" height="16" rx="3" fill="{col}"/>'
            f'<text x="{_svg_coord(tx)}" y="{_svg_coord(y + 17)}" text-anchor="{anchor}" fill="{txt_col}" font-size="10" class="mono">{_h(d_txt)}</text>'
            "</g>"
        )
    title = str(chart.get("title") or "Primary Player ON/OFF Impact Delta")
    legend = (
        '<div class="chart-legend">'
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#3FB950"></span>ON 提升 (+)</span>'
        '<span class="chart-legend-item"><span class="chart-swatch" style="background:#F85149"></span>ON 下降 (-)</span>'
        "</div>"
    )
    return (
        '<div class="chart-card">'
        f'<div class="chart-head"><span class="chart-title">{_h(title)}</span>{legend}</div>'
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="{_h(title)}">{"".join(parts)}</svg>'
        "</div>"
    )


def _render_html_table(
    title: str,
    columns: list[tuple[str, str, bool]],
    rows: list[dict[str, Any]],
    empty_msg: str = "No records available.",
) -> str:
    """Render a strictly HTML-escaped styled data table. ``columns`` is ``[(key, header, is_numeric)]``."""
    if not rows:
        return (
            '<div class="table-wrap">'
            f'<div class="table-caption">{_h(title)}</div>'
            f'<div class="empty-note">{_h(empty_msg)}</div>'
            "</div>"
        )
    th_html = "".join(
        f'<th class="{"num" if is_num else ""}">{_h(hdr)}</th>'
        for _, hdr, is_num in columns
    )
    tr_parts: list[str] = []
    for r in rows:
        tds: list[str] = []
        for key, _, is_num in columns:
            val = r.get(key)
            if val is None or val == "":
                disp = "—"
            elif isinstance(val, bool):
                disp = "Yes" if val else "No"
            elif isinstance(val, float):
                disp = f"{val:.2f}" if math.isfinite(val) else "—"
            else:
                disp = str(val)
            tds.append(f'<td class="{"num mono" if is_num else ""}">{_h(disp)}</td>')
        tr_parts.append(f"<tr>{''.join(tds)}</tr>")
    return (
        '<div class="table-wrap">'
        f'<div class="table-caption">{_h(title)}</div>'
        f'<table class="data-table"><thead><tr>{th_html}</tr></thead>'
        f'<tbody>{"".join(tr_parts)}</tbody></table>'
        "</div>"
    )
