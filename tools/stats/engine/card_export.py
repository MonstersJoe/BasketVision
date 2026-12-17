"""Evidence card PNG rendering and CSV/Markdown/JSON table export mixin."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import os
import re
import sqlite3
import subprocess
import threading
from typing import Any

from .validators import (
    _EXPORT_FORMATS,
    _EXPORT_QUERY_TYPES,
    _JERSEY_SAFE_RE,
    _atomic_replace_file,
    _atomic_write_text,
    _canonicalize_jersey,
    _format_mmss,
    _get_subprocess_module,
    _parse_bool,
    _read_png_dimensions,
    _safe_float,
    _safe_int,
    validate_safe_filename,
)


class _StatsCardExportMixin:
    """Visual evidence card rendering and grounded table export tools."""

    def render_evidence_card(
        self,
        clip_id: str,
        frame_index: int,
        guard: bool = True,
        matchup_jerseys: list[str] | tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Tool 9: Render a 1600x900 visual evidence PNG via ``MiniProject.exe --card``."""
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        if isinstance(frame_index, bool):
            raise ValueError(f"frame_index must be a non-negative integer, got bool {frame_index!r}")
        if isinstance(frame_index, int):
            fidx = frame_index
        elif isinstance(frame_index, str) and re.match(r"^\s*-?\d+\s*$", frame_index):
            fidx = int(frame_index.strip())
        else:
            raise ValueError(f"frame_index must be a non-negative integer, got {frame_index!r}")
        if fidx < 0:
            raise ValueError(f"frame_index must be >= 0, got {fidx}")

        guard_flag = bool(_parse_bool(guard, "guard", default=True))

        pair: list[str] = []
        if matchup_jerseys is not None:
            if not isinstance(matchup_jerseys, (list, tuple)) or len(matchup_jerseys) != 2:
                raise ValueError("matchup_jerseys must be a 2-element list/tuple [jerseyA, jerseyB]")
            for raw_j in matchup_jerseys:
                cj = _canonicalize_jersey(raw_j)
                if not cj or not _JERSEY_SAFE_RE.match(cj):
                    raise ValueError(f"Invalid jersey in matchup_jerseys: {raw_j!r}")
                pair.append(cj)

        fps = 59.94006
        total_frames = 0
        if self.db_path.is_file():  # type: ignore[attr-defined]
            try:
                with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
                    r = conn.execute(
                        "SELECT fps, total_frames FROM matches WHERE clip_id = ?", (cid,)
                    ).fetchone()
                    if r is not None:
                        if _safe_float(r["fps"]) > 0:
                            fps = _safe_float(r["fps"])
                        total_frames = _safe_int(r["total_frames"], 0)
            except sqlite3.Error:
                pass
        if total_frames <= 0:
            clip_dir = self._clip_dir(cid)  # type: ignore[attr-defined]
            for meta_name, key in (("match.json", "totalFrames"), ("meta.json", "frames")):
                mp = clip_dir / meta_name
                if mp.is_file():
                    try:
                        md = json.loads(mp.read_text(encoding="utf-8"))
                        if isinstance(md, dict):
                            total_frames = _safe_int(md.get(key), 0)
                            if _safe_float(md.get("fps")) > 0:
                                fps = _safe_float(md.get("fps"))
                            if total_frames > 0:
                                break
                    except (OSError, json.JSONDecodeError):
                        pass
        if total_frames > 0 and fidx >= total_frames:
            raise ValueError(
                f"frame_index {fidx} out of range [0, {total_frames - 1}] for clip '{cid}'"
            )

        time_str = _format_mmss(fidx / fps)

        suffix_parts = [f"card_{cid}_f{fidx}"]
        if guard_flag:
            suffix_parts.append("g")
        if pair:
            suffix_parts.append(f"m{pair[0]}_{pair[1]}")
        filename = validate_safe_filename("_".join(suffix_parts) + ".png")
        out_path = self.cards_dir / filename  # type: ignore[attr-defined]

        if out_path.is_file() and out_path.stat().st_size > 100:
            w, h = _read_png_dimensions(out_path)
            return {
                "ok": True,
                "clipId": cid,
                "frameIndex": fidx,
                "timeStr": time_str,
                "filename": filename,
                "path": str(out_path),
                "url": f"/api/card/{filename}",
                "width": w,
                "height": h,
                "guard": guard_flag,
                "matchupJerseys": pair,
                "cached": True,
            }

        if not self.exe_path.is_file():  # type: ignore[attr-defined]
            return {
                "ok": False,
                "error": f"MiniProject.exe not found at {self.exe_path}",  # type: ignore[attr-defined]
                "clipId": cid,
                "frameIndex": fidx,
                "timeStr": time_str,
                "filename": filename,
                "path": str(out_path),
                "url": f"/api/card/{filename}",
                "width": 0,
                "height": 0,
                "guard": guard_flag,
                "matchupJerseys": pair,
                "cached": False,
            }

        self.cards_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
        with self._card_locks_guard:  # type: ignore[attr-defined]
            card_lock = self._card_locks.get(filename)  # type: ignore[attr-defined]
            if card_lock is None:
                if len(self._card_locks) >= 512:  # type: ignore[attr-defined]
                    stale = [k for k, lk in self._card_locks.items() if not lk.locked()]  # type: ignore[attr-defined]
                    for k in stale:
                        del self._card_locks[k]  # type: ignore[attr-defined]
                card_lock = threading.Lock()
                self._card_locks[filename] = card_lock  # type: ignore[attr-defined]

        with card_lock:
            if out_path.is_file() and out_path.stat().st_size > 100:
                w, h = _read_png_dimensions(out_path)
                return {
                    "ok": True,
                    "clipId": cid,
                    "frameIndex": fidx,
                    "timeStr": time_str,
                    "filename": filename,
                    "path": str(out_path),
                    "url": f"/api/card/{filename}",
                    "width": w,
                    "height": h,
                    "guard": guard_flag,
                    "matchupJerseys": pair,
                    "cached": True,
                }

            tmp_path = self.cards_dir / f".{filename}.tmp.{os.getpid()}.{threading.get_ident()}.png"  # type: ignore[attr-defined]
            cmd = [str(self.exe_path), "--card", cid, str(fidx), str(tmp_path)]  # type: ignore[attr-defined]
            if guard_flag:
                cmd.append("--guard")
            if pair:
                cmd.extend(["--matchup", pair[0], pair[1]])

            try:
                try:
                    proc = _get_subprocess_module().run(
                        cmd,
                        cwd=str(self.bin_dir),  # type: ignore[attr-defined]
                        capture_output=True,
                        text=True,
                        timeout=90.0,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return {
                        "ok": False,
                        "error": f"MiniProject.exe --card timed out for {cid} frame {fidx}",
                        "clipId": cid,
                        "frameIndex": fidx,
                        "timeStr": time_str,
                        "filename": filename,
                        "path": str(out_path),
                        "url": f"/api/card/{filename}",
                        "width": 0,
                        "height": 0,
                        "guard": guard_flag,
                        "matchupJerseys": pair,
                        "cached": False,
                    }

                if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= 100:
                    detail = (proc.stderr or proc.stdout or "").strip()[-400:]
                    return {
                        "ok": False,
                        "error": f"MiniProject.exe --card failed (rc={proc.returncode}): {detail}",
                        "clipId": cid,
                        "frameIndex": fidx,
                        "timeStr": time_str,
                        "filename": filename,
                        "path": str(out_path),
                        "url": f"/api/card/{filename}",
                        "width": 0,
                        "height": 0,
                        "guard": guard_flag,
                        "matchupJerseys": pair,
                        "cached": False,
                    }

                with tmp_path.open("rb") as fh_sig:
                    hdr_sig = fh_sig.read(8)
                if hdr_sig != b"\x89PNG\r\n\x1a\n":
                    return {
                        "ok": False,
                        "error": "MiniProject.exe --card produced invalid PNG header",
                        "clipId": cid,
                        "frameIndex": fidx,
                        "timeStr": time_str,
                        "filename": filename,
                        "path": str(out_path),
                        "url": f"/api/card/{filename}",
                        "width": 0,
                        "height": 0,
                        "guard": guard_flag,
                        "matchupJerseys": pair,
                        "cached": False,
                    }

                _atomic_replace_file(tmp_path, out_path)
                w, h = _read_png_dimensions(out_path)
                return {
                    "ok": True,
                    "clipId": cid,
                    "frameIndex": fidx,
                    "timeStr": time_str,
                    "filename": filename,
                    "path": str(out_path),
                    "url": f"/api/card/{filename}",
                    "width": w,
                    "height": h,
                    "guard": guard_flag,
                    "matchupJerseys": pair,
                    "cached": False,
                }
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

    @staticmethod
    def render_markdown_table(columns: list[str], rows: list[dict[str, Any]]) -> str:
        """Render ``(columns, rows)`` as a GitHub-Flavored Markdown table."""
        if not columns:
            return "_No columns._"

        def _cell(v: Any) -> str:
            if v is None:
                return "--"
            return str(v).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

        header = "| " + " | ".join(_cell(c) for c in columns) + " |"
        sep = "| " + " | ".join("---" for _ in columns) + " |"
        body = [
            "| " + " | ".join(_cell(r.get(c)) for c in columns) + " |"
            for r in rows
        ]
        return "\n".join([header, sep, *body])

    _render_markdown_table = render_markdown_table

    def export_stats_table(
        self,
        clip_id: str | None,
        query_type: str = "match_summary",
        fmt: str = "csv",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Tool 10: Export grounded stats table to ``bin/data/exports/stats/`` (CSV/MD/JSON)."""
        qt = str(query_type or "match_summary").strip().lower()
        if qt not in _EXPORT_QUERY_TYPES:
            raise ValueError(
                f"Invalid query_type {query_type!r}; allowed: {sorted(_EXPORT_QUERY_TYPES)}"
            )
        norm_fmt = _EXPORT_FORMATS.get(str(fmt or "csv").strip().lower())
        if norm_fmt is None:
            raise ValueError(f"Invalid export format {fmt!r}; allowed: csv, md, json")

        p = dict(params or {})
        cid_clean: str | None = None
        if clip_id is not None and str(clip_id).strip() and str(clip_id).strip().lower() != "all":
            cid_clean = self.validate_clip_id(str(clip_id))  # type: ignore[attr-defined]
        elif qt != "cross_match":
            raise ValueError(f"clip_id is required for query_type={qt!r}")

        columns: list[str]
        rows: list[dict[str, Any]]
        meta: dict[str, Any] = {}

        if qt in ("match_summary", "team_stats"):
            assert cid_clean is not None
            res = self.query_team_stats(  # type: ignore[attr-defined]
                cid_clean,
                team=p.get("team"),
                quarter=p.get("quarter"),
                segment_kind=p.get("segment_kind"),
            )
            columns = [
                "team", "code", "offenseSegments", "offenseSec",
                "meanSpacingM", "meanWidthM", "meanDepthM", "meanAreaM2",
                "meanCompactnessM", "meanPaintCount", "meanThreeCount",
                "openLookFramePct", "meanNearestDefM",
            ]
            rows = [{c: r.get(c) for c in columns} for r in res["teams"]]
            meta = {"source": res["source"], "quality": res["quality"]}

        elif qt in ("player_stats", "player_leaderboard"):
            assert cid_clean is not None
            res = self.query_player_stats(  # type: ignore[attr-defined]
                cid_clean,
                team=p.get("team"),
                jersey=p.get("jersey"),
                name_query=p.get("name_query"),
                sort_by=str(p.get("sort_by") or "distanceM"),
                limit=_safe_int(p.get("limit"), 30),
            )
            columns = [
                "selectionId", "team", "teamCode", "jersey", "playerName",
                "activeSec", "distanceM", "speedMps", "maxSpeedMps", "sprintCount",
                "paintPct", "threePct", "cornerPct", "ballCarrySec",
                "openLookPct", "meanNearestDefM",
            ]
            rows = [{c: r.get(c) for c in columns} for r in res["players"]]
            meta = {"quality": res["quality"]}

        elif qt == "possessions":
            assert cid_clean is not None
            res = self.query_possessions(  # type: ignore[attr-defined]
                cid_clean,
                offense_team=p.get("offense_team"),
                kind=p.get("kind"),
                min_duration_sec=_safe_float(p.get("min_duration_sec"), 0.0),
                has_open_look=p.get("has_open_look"),
                sort_by=str(p.get("sort_by") or "durationSec"),
                limit=_safe_int(p.get("limit"), 50),
            )
            columns = [
                "segId", "label", "kind", "offenseCode", "half", "quarter",
                "startFrame", "endFrame", "peakFrame", "durationSec",
                "spacingM", "widthM", "depthM", "paintCount", "threeCount",
                "openLookPct", "meanNearestDefM", "primaryCarrierJersey",
            ]
            rows = [{c: r.get(c) for c in columns} for r in res["possessions"]]
            meta = {"quality": res["quality"]}

        elif qt == "matchups":
            assert cid_clean is not None
            res = self.query_matchups(  # type: ignore[attr-defined]
                cid_clean,
                offense_jersey=p.get("offense_jersey"),
                defender_jersey=p.get("defender_jersey"),
                min_sec=_safe_float(p.get("min_sec"), 3.0),
                limit=_safe_int(p.get("limit"), 50),
            )
            columns = [
                "offenseDisplay", "defenderDisplay", "sharedSec",
                "meanDistM", "minDistM", "openLookPct",
                "screenCloseCount", "paintEntryCount",
            ]
            rows = [{c: r.get(c) for c in columns} for r in res["matchups"]]
            meta = {"quality": res["quality"]}

        elif qt == "splits":
            assert cid_clean is not None
            res = self.compare_splits(  # type: ignore[attr-defined]
                cid_clean,
                split_by=str(p.get("split_by") or "team"),
                filter_a=p.get("filter_a"),
                filter_b=p.get("filter_b"),
            )
            columns = [
                "split", "segmentCount", "offenseSec", "meanSpacingM",
                "meanWidthM", "meanDepthM", "meanAreaM2", "meanCompactnessM",
                "meanPaintCount", "meanThreeCount", "openLookPct", "meanNearestDefM",
            ]
            rows = [
                {"split": res["labelA"], **{c: res["groupA"].get(c) for c in columns[1:]}},
                {"split": res["labelB"], **{c: res["groupB"].get(c) for c in columns[1:]}},
                {"split": "Delta (A - B)", **{c: res["delta"].get(c) for c in columns[1:]}},
            ]
            meta = {"splitBy": res["splitBy"], "notes": res["notes"]}

        else:  # cross_match
            res = self.compare_across_matches(  # type: ignore[attr-defined]
                clip_ids=p.get("clip_ids"),
                team_code=p.get("team_code"),
                metric=str(p.get("metric") or "meanSpacingM"),
            )
            columns = [
                "clipId", "gameDate", "team", "code", "opponentCode",
                "metric", "value", "offenseSegments", "offenseSec",
                "trustedPct", "resolvedBallCovPct",
            ]
            rows = [{c: r.get(c) for c in columns} for r in res["rows"]]
            meta = {"summary": res["summary"]}

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        clip_tag = cid_clean if cid_clean is not None else "all_matches"
        filename = validate_safe_filename(f"{clip_tag}_{qt}_{ts}.{norm_fmt}")
        out_path = self.stats_exports_dir / filename  # type: ignore[attr-defined]

        if norm_fmt == "csv":
            def _csv_cell(v: Any) -> Any:
                if v is None:
                    return ""
                if isinstance(v, str) and v:
                    if v[0] in ("\t", "\r", "\n"):
                        return "'" + v
                    stripped = v.lstrip(" \t\r\n\v\f")
                    if stripped and stripped[0] in ("=", "+", "-", "@"):
                        if stripped[0] == "-" and re.fullmatch(r"-\d+(?:\.\d+)?", stripped):
                            return v
                        return "'" + v
                return v

            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _csv_cell(row.get(k)) for k in columns})
            content = buf.getvalue()
        elif norm_fmt == "md":
            title_hdr = f"# BasketVision Stats Export — {clip_tag} ({qt})\n\n"
            content = title_hdr + self._render_markdown_table(columns, rows) + "\n"
        else:
            payload = {
                "clipId": cid_clean,
                "queryType": qt,
                "exportedAtUtc": datetime.now(timezone.utc).isoformat(),
                "columns": columns,
                "rows": rows,
                "meta": meta,
            }
            content = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

        byte_len = _atomic_write_text(out_path, content)
        preview_lines = content.splitlines()[:12]
        preview = "\n".join(preview_lines)

        return {
            "ok": True,
            "clipId": cid_clean,
            "queryType": qt,
            "format": norm_fmt,
            "filename": filename,
            "path": str(out_path),
            "url": f"/api/export/{filename}",
            "rowCount": len(rows),
            "preview": preview,
            "bytes": byte_len,
        }
