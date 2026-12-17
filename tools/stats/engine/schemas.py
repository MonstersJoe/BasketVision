"""OpenAI-compatible tool schemas and SQLite DDL for BasketVision stats engine."""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# OpenAI-compatible Tool Schemas (all 10 strictly allowlisted tools)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_cached_matches",
            "description": "List all cached basketball matches in bin/data/cache with stats_index.json export status and quality metadata.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_match_summary",
            "description": "Return full tactical overview for one match: metadata, calibration/ball quality, Team A/B metrics, top players, and longest possessions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string", "description": "Cached clip identifier, e.g. '2025-04-18-dal-vs-mem-playin'."},
                },
                "required": ["clip_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_team_stats",
            "description": "Query team-level tactical metrics (spacing, width, depth, area, compactness, paint/3PT count, open-look %, nearest defender distance) with optional team, quarter/half, or segment kind filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "team": {"type": ["string", "null"], "description": "'A', 'B', or 3-letter team code (e.g. 'DAL')."},
                    "quarter": {"type": ["string", "null"], "description": "Quarter or half filter (e.g. 'Q1', 'Q4', 'H1', 'H2', 'CLIP')."},
                    "segment_kind": {
                        "type": ["string", "null"],
                        "enum": ["Possession", "Transition", "SecondChance", "FreeThrow", "DeadBall", None],
                    },
                },
                "required": ["clip_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_player_stats",
            "description": "Query per-player movement, spacing, ball-carry, sprint, and open-look metrics enriched with roster names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "team": {"type": ["string", "null"], "description": "'A', 'B', or 3-letter team code."},
                    "jersey": {"type": ["string", "null"], "description": "Jersey number such as '31' or '00'."},
                    "name_query": {"type": ["string", "null"], "description": "Case-insensitive substring match on player name or jersey."},
                    "sort_by": {
                        "type": "string",
                        "default": "distanceM",
                        "enum": [
                            "distanceM", "activeSec", "speedMps", "maxSpeedMps",
                            "sprintCount", "paintPct", "threePct", "cornerPct",
                            "ballCarrySec", "openLookPct", "meanNearestDefM", "jersey",
                        ],
                    },
                    "limit": {"type": "integer", "default": 15, "minimum": 1, "maximum": 200},
                },
                "required": ["clip_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_possessions",
            "description": "Query live tactical possession/transition segments with frame citations, spacing metrics, and primary ball carrier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "offense_team": {"type": ["string", "null"], "description": "'A', 'B', or 3-letter team code."},
                    "kind": {
                        "type": ["string", "null"],
                        "description": "Segment kind ('Possession', 'Transition', 'SecondChance', 'FreeThrow', 'DeadBall', or 'all'). Defaults to live segments excluding DeadBall.",
                    },
                    "min_duration_sec": {"type": "number", "default": 0.0, "minimum": 0.0},
                    "has_open_look": {"type": ["boolean", "null"]},
                    "sort_by": {
                        "type": "string",
                        "default": "durationSec",
                        "enum": [
                            "durationSec", "startFrame", "openLookPct", "openLookFrames",
                            "spacingM", "widthM", "depthM", "areaM2", "compactnessM",
                            "paintCount", "threeCount", "meanNearestDefM", "ballCovPct",
                        ],
                    },
                    "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 200},
                },
                "required": ["clip_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_splits",
            "description": "Compare tactical metrics across splits: team (A vs B), half (H1 vs H2), quarter, segment_kind, or player_on_off.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "split_by": {
                        "type": "string",
                        "enum": ["team", "half", "quarter", "segment_kind", "player_on_off"],
                    },
                    "filter_a": {"type": ["string", "integer", "object", "null"], "description": "Left split specifier (or player jersey/name/selectionId for player_on_off)."},
                    "filter_b": {"type": ["string", "integer", "object", "null"], "description": "Right split specifier (or optional team / 'offense' / 'defense' for player_on_off)."},
                },
                "required": ["clip_id", "split_by"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_matchups",
            "description": "Query offense-vs-defender matchup pairs with shared time, mean/min separation distance, open-look %, screens, and paint entries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "offense_jersey": {"type": ["string", "null"], "description": "Optional offense jersey or 'TEAM #jersey'."},
                    "defender_jersey": {"type": ["string", "null"], "description": "Optional defender jersey or 'TEAM #jersey'."},
                    "min_sec": {"type": "number", "default": 3.0, "minimum": 0.0},
                    "limit": {"type": "integer", "default": 15, "minimum": 1, "maximum": 200},
                },
                "required": ["clip_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_across_matches",
            "description": "Compare a team tactical metric across multiple exported cached matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_ids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Optional subset of clip_ids; omits to scan all exported matches.",
                    },
                    "team_code": {"type": ["string", "null"], "description": "Optional 3-letter NBA team code filter."},
                    "metric": {
                        "type": "string",
                        "default": "meanSpacingM",
                        "enum": [
                            "meanSpacingM", "meanWidthM", "meanDepthM", "meanAreaM2",
                            "meanCompactnessM", "meanPaintCount", "meanThreeCount",
                            "openLookFramePct", "meanNearestDefM", "offenseSec",
                            "offenseSegments", "transitionSegments", "secondChanceSegments",
                            "freeThrowSegments", "liveFrames",
                        ],
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_evidence_card",
            "description": "Render a 1600x900 visual tactical report card PNG for a specific match frame via MiniProject.exe --card.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": "string"},
                    "frame_index": {"type": "integer", "minimum": 0},
                    "guard": {"type": "boolean", "default": True},
                    "matchup_jerseys": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "required": ["clip_id", "frame_index"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "export_stats_table",
            "description": "Export grounded statistics table as CSV, Markdown, or JSON into bin/data/exports/stats/.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clip_id": {"type": ["string", "null"]},
                    "query_type": {
                        "type": "string",
                        "default": "match_summary",
                        "enum": [
                            "match_summary", "team_stats", "player_stats",
                            "player_leaderboard", "possessions", "matchups",
                            "splits", "cross_match",
                        ],
                    },
                    "fmt": {"type": "string", "default": "csv", "enum": ["csv", "md", "markdown", "json"]},
                    "params": {"type": ["object", "null"]},
                },
                "required": ["clip_id"],
                "additionalProperties": False,
            },
        },
    },
]

# ---------------------------------------------------------------------------
# SQLite DDL
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    clip_id                 TEXT PRIMARY KEY,
    schema_version          INTEGER NOT NULL,
    exported_at_utc         TEXT NOT NULL,
    source_mtime            REAL NOT NULL,
    title                   TEXT NOT NULL,
    video                   TEXT NOT NULL,
    game_date               TEXT NOT NULL,
    team_a                  TEXT NOT NULL,
    team_b                  TEXT NOT NULL,
    court_spec              TEXT NOT NULL,
    fps                     REAL NOT NULL,
    total_frames            INTEGER NOT NULL,
    duration_sec            REAL NOT NULL,
    q3_start_frame          INTEGER NOT NULL,
    quarters_json           TEXT NOT NULL,
    q_total_frames          INTEGER NOT NULL,
    q_trusted_frames        INTEGER NOT NULL,
    q_trusted_pct           REAL NOT NULL,
    q_live_frames           INTEGER NOT NULL,
    q_dead_ball_frames      INTEGER NOT NULL,
    q_raw_ball_cov_pct      REAL NOT NULL,
    q_resolved_ball_cov_pct REAL NOT NULL,
    q_dead_ball_overlap     INTEGER NOT NULL,
    q_untrusted_overlap     INTEGER NOT NULL,
    q_jumps_over_35m        INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS teams (
    clip_id                TEXT NOT NULL,
    team                   TEXT NOT NULL,
    code                   TEXT NOT NULL,
    live_frames            INTEGER NOT NULL,
    offense_segments       INTEGER NOT NULL,
    transition_segments    INTEGER NOT NULL,
    second_chance_segments INTEGER NOT NULL,
    free_throw_segments    INTEGER NOT NULL,
    offense_sec            REAL NOT NULL,
    mean_width_m           REAL NOT NULL,
    mean_depth_m           REAL NOT NULL,
    mean_area_m2           REAL NOT NULL,
    mean_spacing_m         REAL NOT NULL,
    mean_compactness_m     REAL NOT NULL,
    mean_paint_count       REAL NOT NULL,
    mean_three_count       REAL NOT NULL,
    open_look_frame_pct    REAL NOT NULL,
    mean_nearest_def_m     REAL NOT NULL,
    PRIMARY KEY (clip_id, team)
);

CREATE TABLE IF NOT EXISTS segments (
    clip_id                TEXT NOT NULL,
    seg_id                 INTEGER NOT NULL,
    possession_id          INTEGER NOT NULL,
    label                  TEXT NOT NULL,
    kind                   TEXT NOT NULL,
    offense_team           TEXT NOT NULL,
    offense_code           TEXT NOT NULL,
    half                   TEXT NOT NULL,
    quarter                TEXT NOT NULL,
    start_frame            INTEGER NOT NULL,
    end_frame              INTEGER NOT NULL,
    peak_frame             INTEGER NOT NULL,
    start_sec              REAL NOT NULL,
    end_sec                REAL NOT NULL,
    duration_sec           REAL NOT NULL,
    trusted_frames         INTEGER NOT NULL,
    ball_cov_pct           REAL NOT NULL,
    width_m                REAL NOT NULL,
    depth_m                REAL NOT NULL,
    area_m2                REAL NOT NULL,
    spacing_m              REAL NOT NULL,
    compactness_m          REAL NOT NULL,
    paint_count            REAL NOT NULL,
    three_count            REAL NOT NULL,
    open_look_frames       INTEGER NOT NULL,
    open_look_pct          REAL NOT NULL,
    mean_nearest_def_m     REAL NOT NULL,
    primary_carrier_sid    INTEGER NOT NULL,
    primary_carrier_jersey TEXT NOT NULL,
    on_court_a_json        TEXT NOT NULL,
    on_court_b_json        TEXT NOT NULL,
    PRIMARY KEY (clip_id, seg_id)
);

CREATE TABLE IF NOT EXISTS segment_on_court (
    clip_id      TEXT NOT NULL,
    seg_id       INTEGER NOT NULL,
    team         TEXT NOT NULL,
    selection_id INTEGER NOT NULL,
    PRIMARY KEY (clip_id, seg_id, team, selection_id)
);

CREATE TABLE IF NOT EXISTS players (
    clip_id            TEXT NOT NULL,
    selection_id       INTEGER NOT NULL,
    team               TEXT NOT NULL,
    team_code          TEXT NOT NULL,
    jersey             TEXT NOT NULL,
    player_name        TEXT NOT NULL,
    roster_verified    INTEGER,
    active_frames      INTEGER NOT NULL,
    active_sec         REAL NOT NULL,
    distance_m         REAL NOT NULL,
    speed_mps          REAL NOT NULL,
    max_speed_mps      REAL NOT NULL,
    sprint_count       INTEGER NOT NULL,
    paint_pct          REAL NOT NULL,
    three_pct          REAL NOT NULL,
    corner_pct         REAL NOT NULL,
    ball_carry_sec     REAL NOT NULL,
    offense_frames     INTEGER NOT NULL,
    open_look_frames   INTEGER NOT NULL,
    open_look_pct      REAL NOT NULL,
    mean_nearest_def_m REAL NOT NULL,
    PRIMARY KEY (clip_id, selection_id)
);

CREATE TABLE IF NOT EXISTS player_quarters (
    clip_id        TEXT NOT NULL,
    selection_id   INTEGER NOT NULL,
    quarter        TEXT NOT NULL,
    half           TEXT NOT NULL,
    active_sec     REAL NOT NULL,
    distance_m     REAL NOT NULL,
    speed_mps      REAL NOT NULL,
    sprint_count   INTEGER NOT NULL,
    ball_carry_sec REAL NOT NULL,
    open_look_pct  REAL NOT NULL,
    PRIMARY KEY (clip_id, selection_id, quarter)
);

CREATE TABLE IF NOT EXISTS matchups (
    clip_id            TEXT NOT NULL,
    matchup_idx        INTEGER NOT NULL,
    offense_sid        INTEGER NOT NULL,
    offense_team       TEXT NOT NULL,
    offense_jersey     TEXT NOT NULL,
    offense_name       TEXT NOT NULL,
    defender_sid       INTEGER NOT NULL,
    defender_team      TEXT NOT NULL,
    defender_jersey    TEXT NOT NULL,
    defender_name      TEXT NOT NULL,
    shared_frames      INTEGER NOT NULL,
    shared_sec         REAL NOT NULL,
    mean_dist_m        REAL NOT NULL,
    min_dist_m         REAL NOT NULL,
    open_look_frames   INTEGER NOT NULL,
    open_look_pct      REAL NOT NULL,
    screen_close_count INTEGER NOT NULL,
    paint_entry_count  INTEGER NOT NULL,
    sample_frames_json TEXT NOT NULL,
    PRIMARY KEY (clip_id, matchup_idx)
);

CREATE INDEX IF NOT EXISTS idx_teams_code ON teams(code, clip_id);
CREATE INDEX IF NOT EXISTS idx_segments_filter ON segments(clip_id, offense_team, kind, half, quarter);
CREATE INDEX IF NOT EXISTS idx_segments_frames ON segments(clip_id, kind, start_frame, end_frame);
CREATE INDEX IF NOT EXISTS idx_segments_duration ON segments(clip_id, duration_sec DESC);
CREATE INDEX IF NOT EXISTS idx_segments_openlook ON segments(clip_id, open_look_frames DESC);
CREATE INDEX IF NOT EXISTS idx_seg_oncourt_player ON segment_on_court(clip_id, team, selection_id, seg_id);
CREATE INDEX IF NOT EXISTS idx_players_team_jersey ON players(clip_id, team, jersey);
CREATE INDEX IF NOT EXISTS idx_players_name ON players(clip_id, player_name);
CREATE INDEX IF NOT EXISTS idx_matchups_jerseys ON matchups(clip_id, offense_jersey, defender_jersey, shared_sec DESC);
"""
