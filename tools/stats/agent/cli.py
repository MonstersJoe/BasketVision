"""CLI entrypoint (--list, --clip, --preset, --no-llm, --export) for StatsAgent."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ..engine import StatsEngine, validate_clip_id
from .agent import StatsAgent
from .presets import _PRESET_IDS


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``stats_agent.py``."""
    parser = argparse.ArgumentParser(
        prog="stats_agent.py",
        description="BasketVision deterministic SQLite stats agent & preset runner (Phase 1).",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root (defaults to MiniProject/).")
    parser.add_argument("--list", action="store_true", help="List all cached matches and stats_index.json status.")
    parser.add_argument("--clip", default=None, help="Target clip_id (e.g. '2025-04-18-dal-vs-mem-playin').")
    parser.add_argument(
        "--preset",
        default=None,
        choices=sorted(_PRESET_IDS),
        help="Deterministic analytics preset to execute.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run deterministic SQLite report mode without LLM inference.",
    )
    parser.add_argument(
        "--export",
        default=None,
        choices=["csv", "md", "markdown", "json"],
        help="Export grounded stats table to bin/data/exports/stats/.",
    )
    parser.add_argument(
        "--query-type",
        default="match_summary",
        help="Query type for --export or export presets (default: match_summary).",
    )
    parser.add_argument(
        "--export-stats",
        action="store_true",
        help="Invoke MiniProject.exe --export-stats first if stats_index.json is missing/stale.",
    )
    parser.add_argument("--team", default=None, help="Optional team filter ('A', 'B', or team code).")
    parser.add_argument("--jersey", default=None, help="Optional jersey filter.")
    parser.add_argument("--player", default=None, help="Player selector for player_on_off preset.")
    parser.add_argument("--sort-by", default=None, help="Sort column for player_leaderboard / top_possessions.")
    parser.add_argument("--metric", default=None, help="Metric name for cross_match preset.")
    parser.add_argument("--limit", type=int, default=15, help="Row limit for tabular presets.")
    parser.add_argument("--json", action="store_true", help="Print full structured JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for deterministic SQLite analytics and exports."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    engine = StatsEngine(repo_root=args.repo_root)
    agent = StatsAgent(engine)

    try:
        if args.list:
            res = engine.list_cached_matches()
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(f"Cached matches ({res['count']}):")
                for m in res["matches"]:
                    status = "FRESH" if m["statsFresh"] else ("STALE" if m["statsStale"] else "NO_STATS")
                    print(
                        f"  - {m['clipId']:32s} [{status:8s}] "
                        f"{m['teamA'] or '?'} vs {m['teamB'] or '?'} "
                        f"({m['totalFrames']} frames, {m['durationSec']}s)"
                    )
            return 0

        clip_id = validate_clip_id(args.clip) if args.clip else None
        if args.export_stats:
            if not clip_id:
                print("Error: --export-stats requires --clip <clip_id>", file=sys.stderr)
                return 2
            exp_info = engine.ensure_exported(clip_id)
            if not args.json:
                print(f"[export-stats] {clip_id}: {exp_info['status']} -> {exp_info['path']}")

        if args.export:
            exp_params: dict[str, Any] = {}
            if args.team:
                exp_params["team"] = args.team
            if args.jersey:
                exp_params["jersey"] = args.jersey
            if args.sort_by:
                exp_params["sort_by"] = args.sort_by
            if args.metric:
                exp_params["metric"] = args.metric
            exp_params["limit"] = args.limit
            out = engine.export_stats_table(
                clip_id=clip_id,
                query_type=args.query_type,
                fmt=args.export,
                params=exp_params,
            )
            if args.json:
                print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(f"Exported {out['format'].upper()} ({out['rowCount']} rows, {out['bytes']} bytes) -> {out['path']}")
                print(out["preview"])
            return 0

        preset_id = args.preset or ("match_summary" if (args.no_llm or clip_id) else None)
        if preset_id:
            params: dict[str, Any] = {"limit": args.limit}
            if args.team:
                params["team"] = args.team
                params["offense_team"] = args.team
                params["team_code"] = args.team
            if args.jersey:
                params["jersey"] = args.jersey
            if args.player:
                params["player"] = args.player
            if args.sort_by:
                params["sort_by"] = args.sort_by
            if args.metric:
                params["metric"] = args.metric
            if args.query_type:
                params["query_type"] = args.query_type

            res = agent.run_preset(clip_id, preset_id, params=params)
            if args.json:
                print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(res["assistant_markdown"])
                for tbl in res.get("tables", []):
                    print(f"### {tbl['title']}")
                    print(engine.render_markdown_table(tbl["columns"], tbl["rows"]))
                    print()
            return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"[stats_agent] Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 0
