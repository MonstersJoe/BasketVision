"""30-team NBA active jersey number soft-prior dictionary with seasonal era splitting and optional boxscore lookup.

Provides a lightweight soft prior over canonical NBA jersey strings ("00", "0".."99")
for Pass C v4 anchor discovery and Pass B team polarity alignment. Unlisted numbers are
NEVER hard-banned: downstream solvers only apply a gentle score bonus to listed numbers
and still admit unlisted players (e.g. mid-season trades, 10-day contracts, or different
seasons) whenever visual evidence is strong across multiple shots.

Seasonal era selection (when ``game_date`` is supplied):
  - ``< 2025-02-07``              -> ``NBA_ROSTERS_2024_25_PRE`` (pre-2025 trade deadline)
  - ``2025-02-07 .. 2025-06-30``  -> ``NBA_ROSTERS_2024_25_POST`` (post-deadline & 2025 playoffs)
  - ``>= 2025-07-01``             -> ``NBA_ROSTERS_2025_26`` (2025-26 season rosters & rookies)
  - ``game_date is None``         -> compact multi-season union fallback

Optional online boxscore lookup (``mode="boxscore"`` or ``allow_online=True``) queries
official NBA/ESPN daily scoreboards across ``[date, date-1d, date+1d]`` (timezone safety),
caches results under ``bin/data/cache/_rosters_cache/``, enforces ``timeout <= 5s``, and
always fails open silently to the local date-selected prior on any error.

Optional per-project overrides are loaded from ``bin/data/rosters_custom.json`` if present.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import http.client
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DEFAULT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from nba_teams import NBA_CODES, normalize_team_code

# Canonical jersey string validator matching jersey_v3_model.LABELS[1:] ("00", "0".."99")
_VALID_JERSEY_RE = re.compile(r"^(?:00|[0-9]|[1-9][0-9])$")

# Non-team generic placeholders that must always return None (purely unsupervised mode)
_UNKNOWN_TEAM_CODES = frozenset({"", "HOME", "AWAY", "TEAMA", "TEAMB", "UNK", "UNKNOWN", "TBD"})

# Season boundary cutoffs (ISO YYYY-MM-DD)
TRADE_DEADLINE_2025_POST_START = "2025-02-07"
SEASON_2025_26_START = "2025-07-01"

# Hard network budget for optional boxscore lookups (seconds) and payload cap (bytes)
MAX_BOXSCORE_TIMEOUT_SEC = 5.0
MAX_BOXSCORE_RESPONSE_BYTES = 16 * 1024 * 1024
# Disk cache schema version (v2 adds played_only filtering and invalidates old DNP-tainted online cache entries)
BOXSCORE_CACHE_SCHEMA_VERSION = 2
_ISO_MIN_RE = re.compile(r"^PT(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# 2024-25 PRE-TRADE-DEADLINE (< 2025-02-07) — compact ~15-21 numbers per team
# ---------------------------------------------------------------------------
NBA_ROSTERS_2024_25_PRE: dict[str, frozenset[str]] = {
    "ATL": frozenset({
        "0", "1", "2", "4", "5", "8", "10", "11", "12", "13", "15",
        "17", "18", "22", "24", "25", "27", "29", "41",
    }),
    "BOS": frozenset({
        "0", "4", "7", "8", "9", "11", "12", "13", "20", "26", "27", "30",
        "40", "42", "44", "55", "88",
    }),
    "BKN": frozenset({
        "0", "1", "2", "4", "7", "8", "9", "10", "13", "17", "20", "21", "22",
        "24", "27", "28", "33", "45",
    }),
    "CHA": frozenset({
        "0", "1", "2", "3", "4", "5", "7", "8", "9", "10", "11", "12", "14",
        "21", "22", "23", "24", "25", "30", "31", "67",
    }),
    "CHI": frozenset({
        "0", "2", "3", "5", "7", "8", "9", "11", "14", "15", "17",
        "21", "22", "25", "27", "32", "44",
    }),
    "CLE": frozenset({
        "1", "2", "3", "4", "5", "8", "9", "10", "13", "15", "20", "21",
        "24", "31", "32", "33", "35", "45",
    }),
    "DAL": frozenset({
        "0", "1", "2", "5", "7", "8", "10", "11", "13", "20", "21",
        "25", "26", "31", "42", "77", "88",
    }),
    "DEN": frozenset({
        "0", "1", "3", "4", "5", "6", "8", "9", "10", "14", "15", "21", "22",
        "23", "24", "27", "31", "32",
    }),
    "DET": frozenset({
        "0", "00", "2", "5", "7", "8", "9", "12", "13", "14", "19", "23",
        "24", "25", "28", "31", "34", "43",
    }),
    "GSW": frozenset({
        "0", "00", "1", "2", "3", "4", "5", "7", "8", "15", "21", "22",
        "23", "30", "31", "32", "43", "61", "71",
    }),
    "HOU": frozenset({
        "0", "1", "2", "3", "4", "5", "7", "8", "9", "10", "12", "15", "17",
        "28", "32", "58",
    }),
    "IND": frozenset({
        "0", "1", "2", "3", "5", "8", "9", "10", "12", "13", "16", "22", "23",
        "26", "29", "33", "43",
    }),
    "LAC": frozenset({
        "1", "2", "4", "5", "7", "8", "9", "11", "12", "14", "21", "23",
        "24", "33", "40", "55", "77",
    }),
    "LAL": frozenset({
        "1", "2", "3", "4", "5", "7", "9", "10", "11", "12", "15", "17",
        "20", "23", "28", "30", "55", "94",
    }),
    "MEM": frozenset({
        "0", "1", "2", "3", "5", "7", "10", "12", "13", "14", "15", "22", "24", "30",
        "35", "36", "45", "46", "55",
    }),  # incl. Vince Williams Jr.(5)
    "MIA": frozenset({
        "0", "2", "5", "7", "8", "9", "11", "12", "13", "14", "15", "16", "18",
        "22", "24", "42", "44", "55",
    }),  # incl. Dru Smith(12)
    "MIL": frozenset({
        "0", "5", "7", "9", "11", "12", "13", "17", "20", "21", "22",
        "24", "34", "44", "55", "77",
    }),
    "MIN": frozenset({
        "0", "1", "3", "4", "5", "7", "8", "9", "10", "11", "14", "22", "27",
        "30", "33", "55",
    }),
    "NOP": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "11", "12", "14", "15", "17",
        "21", "22", "24", "25", "27", "50",
    }),
    "NYK": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "9", "11", "13", "20", "23", "25",
        "32", "44", "55",
    }),
    "OKC": frozenset({
        "2", "3", "5", "6", "7", "8", "9", "11", "13", "14", "15", "21", "22",
        "25", "34", "44", "55", "88",
    }),
    "ORL": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "13", "14", "21", "22", "23",
        "34", "35", "50",
    }),
    "PHI": frozenset({
        "0", "1", "5", "7", "8", "9", "11", "12", "14", "16", "17", "19", "20",
        "21", "23", "28", "30", "50",
    }),
    "PHX": frozenset({
        "0", "00", "1", "2", "3", "4", "8", "10", "11", "12", "14", "17", "20", "21",
        "22", "23", "35",
    }),  # incl. Royce O'Neale(00)
    "POR": frozenset({
        "00", "1", "2", "4", "5", "7", "8", "9", "10", "17", "21", "23", "24",
        "26", "33", "34", "35", "72",
    }),
    "SAC": frozenset({
        "0", "3", "5", "7", "9", "10", "11", "13", "15", "17", "20", "22",
        "23", "25", "41", "99",
    }),  # incl. Jae Crowder(99), Isaac Jones(17)
    "SAS": frozenset({
        "0", "1", "3", "5", "7", "10", "14", "22", "23", "24", "25", "28",
        "30", "33", "40", "54", "55",
    }),
    "TOR": frozenset({
        "0", "1", "2", "4", "5", "9", "11", "14", "17", "19", "23", "24", "25",
        "30", "41", "77",
    }),
    "UTA": frozenset({
        "0", "2", "3", "5", "8", "10", "13", "15", "19", "20", "22", "23", "24",
        "25", "28", "30", "33", "34",
    }),
    "WAS": frozenset({
        "0", "00", "1", "4", "7", "8", "9", "13", "14", "15", "16", "17",
        "18", "20", "22", "24", "33", "35", "88",
    }),
}

# ---------------------------------------------------------------------------
# 2024-25 POST-TRADE-DEADLINE (2025-02-07 .. 2025-06-30) — incl. Feb 2025 moves
# ---------------------------------------------------------------------------
NBA_ROSTERS_2024_25_POST: dict[str, frozenset[str]] = {
    "ATL": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "11", "14", "15",
        "17", "18", "20", "22", "24", "25", "27", "29",
    }),  # +LeVert(3), +Mann(14), +Niang(20); -Hunter(12), -Bogdanovic(13)
    "BOS": frozenset({
        "0", "4", "7", "8", "9", "11", "12", "13", "20", "26", "27", "30",
        "40", "42", "44", "55", "88",
    }),
    "BKN": frozenset({
        "0", "1", "2", "4", "7", "8", "9", "10", "13", "17", "20", "21", "22",
        "24", "27", "28", "33", "45",
    }),
    "CHA": frozenset({
        "0", "1", "2", "3", "4", "5", "7", "8", "9", "10", "11", "12", "14",
        "21", "22", "23", "24", "25", "30", "31", "34", "67",
    }),
    "CHI": frozenset({
        "0", "2", "3", "5", "7", "9", "11", "12", "13", "14", "15", "17",
        "21", "22", "25", "27", "30", "32", "44",
    }),  # +Collins(12), +Huerter(13), +Tre Jones(30); -LaVine(8)
    "CLE": frozenset({
        "1", "2", "4", "5", "8", "9", "10", "12", "13", "15", "21",
        "24", "31", "32", "33", "35", "45",
    }),  # +De'Andre Hunter(12); -LeVert(3), -Niang(20)
    "DAL": frozenset({
        "0", "00", "1", "2", "3", "5", "7", "8", "10", "11", "13", "16", "20",
        "21", "25", "26", "31",
    }),  # +Anthony Davis(3), +Max Christie(00), +Caleb Martin(16); -Luka(77), -Kleber(42), -Morris(88)
    "DEN": frozenset({
        "0", "1", "3", "4", "5", "6", "8", "9", "10", "14", "15", "21", "22",
        "23", "24", "27", "31", "32",
    }),
    "DET": frozenset({
        "0", "00", "2", "5", "7", "8", "9", "12", "13", "14", "17", "19", "23",
        "24", "25", "28", "31", "34", "43",
    }),  # +Schroder(17)
    "GSW": frozenset({
        "0", "00", "2", "3", "4", "5", "7", "8", "10", "15", "21",
        "23", "30", "31", "32", "43", "61",
    }),  # +Jimmy Butler(10); -Wiggins(22), -Anderson(1), -Schroder(71)
    "HOU": frozenset({
        "0", "1", "2", "3", "4", "5", "7", "8", "9", "10", "12", "15", "17",
        "28", "32", "58",
    }),
    "IND": frozenset({
        "0", "1", "2", "3", "5", "8", "9", "10", "12", "13", "16", "22", "23",
        "26", "29", "33", "43",
    }),
    "LAC": frozenset({
        "1", "2", "4", "5", "7", "8", "9", "10", "11", "12", "21", "23",
        "24", "25", "33", "40", "55",
    }),  # +Bogdanovic(10), +Simmons(25); -Mann(14), -KPJ(77)
    "LAL": frozenset({
        "1", "2", "4", "5", "7", "9", "10", "11", "14", "15", "17",
        "20", "23", "28", "30", "55", "77", "88", "94",
    }),  # +Luka Doncic(77), +Kleber(14), +Morris(88); -AD(3), -Christie(12)
    "MEM": frozenset({
        "0", "1", "2", "3", "5", "7", "8", "10", "12", "13", "14", "15", "22", "24", "30",
        "35", "45", "46", "55",
    }),  # incl. Vince Williams Jr.(5), Lamar Stevens(8); -Smart(36)
    "MIA": frozenset({
        "0", "2", "5", "7", "8", "9", "11", "12", "13", "14", "15", "16", "20",
        "22", "24", "42", "44", "45", "55",
    }),  # +Wiggins(22), +Anderson(20), +Davion Mitchell(45), Dru Smith(12); -Butler(22), -Richardson(18)
    "MIL": frozenset({
        "0", "3", "5", "7", "9", "11", "12", "13", "17", "18", "20", "21",
        "24", "34", "44", "55",
    }),  # +Kyle Kuzma(18), +Kevin Porter Jr(3); -Middleton(22), -AJ Johnson(77)
    "MIN": frozenset({
        "0", "1", "3", "4", "5", "7", "8", "9", "10", "11", "14", "22", "27",
        "30", "33", "55",
    }),
    "NOP": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "11", "12", "13", "15", "17",
        "21", "22", "24", "25", "27", "50",
    }),  # +Bruce Brown(0), +Kelly Olynyk(13); -Ingram(14)
    "NYK": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "9", "11", "13", "20", "23", "25",
        "32", "44", "55",
    }),
    "OKC": frozenset({
        "2", "3", "5", "6", "7", "8", "9", "11", "13", "14", "15", "21", "22",
        "25", "34", "44", "55", "88",
    }),
    "ORL": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "13", "14", "21", "22", "23",
        "34", "35", "50",
    }),
    "PHI": frozenset({
        "0", "1", "5", "7", "8", "9", "11", "12", "14", "16", "17", "19", "20",
        "21", "23", "28", "30", "50",
    }),
    "PHX": frozenset({
        "0", "00", "1", "2", "3", "4", "8", "10", "11", "12", "14", "17", "20", "21",
        "22", "23", "35",
    }),  # incl. Royce O'Neale(00)
    "POR": frozenset({
        "00", "1", "2", "4", "5", "7", "8", "9", "10", "17", "21", "23", "24",
        "26", "33", "34", "35", "72",
    }),
    "SAC": frozenset({
        "0", "3", "7", "8", "10", "11", "13", "15", "17", "20", "22",
        "23", "25", "41",
    }),  # +Zach LaVine(8), +Valanciunas(17); -Fox(5), -Huerter(9)
    "SAS": frozenset({
        "0", "1", "3", "4", "5", "7", "10", "14", "22", "24", "25", "28",
        "30", "40", "54", "55",
    }),  # +De'Aaron Fox(4); -Collins(23), -Tre Jones(33)
    "TOR": frozenset({
        "0", "1", "2", "3", "4", "5", "9", "14", "17", "19", "23", "24", "25",
        "30", "77",
    }),  # +Brandon Ingram(3); -Bruce Brown(11), -Olynyk(41)
    "UTA": frozenset({
        "0", "2", "3", "5", "8", "10", "13", "15", "19", "20", "22", "23", "24",
        "25", "28", "30", "33", "34",
    }),
    "WAS": frozenset({
        "0", "00", "1", "4", "5", "7", "8", "9", "13", "14", "15", "16",
        "18", "20", "22", "24", "32", "35", "36", "88",
    }),  # +Khris Middleton(32), +AJ Johnson(5), +Marcus Smart(36); -Kuzma(33), -Valanciunas(17)
}

# Full 2024-25 season reference union (preserves 100% backward compatibility with existing tests)
NBA_ROSTERS_2024_25: dict[str, frozenset[str]] = {
    code: frozenset(NBA_ROSTERS_2024_25_PRE[code] | NBA_ROSTERS_2024_25_POST[code])
    for code in NBA_CODES
}

# ---------------------------------------------------------------------------
# 2025-26 SEASON (>= 2025-07-01) — compact ~15-21 numbers per team
# Covers verified 2025 offseason moves & 2025 NBA Draft lottery picks;
# uncertain fringe/two-way slots intentionally omitted (soft prior never bans).
# ---------------------------------------------------------------------------
NBA_ROSTERS_2025_26: dict[str, frozenset[str]] = {
    "ATL": frozenset({
        "1", "2", "4", "5", "7", "8", "10", "11", "14", "17", "18", "20",
        "24", "25", "27", "29",
    }),  # +Porzingis(8), +NAW(7)
    "BOS": frozenset({
        "0", "4", "7", "8", "9", "11", "12", "20", "26", "27", "30",
        "40", "42", "52", "55", "88",
    }),  # +Anfernee Simons(4), +Minott(8), +Garza(52); -Holiday(4), -Porzingis(8)
    "BKN": frozenset({
        "0", "1", "4", "7", "8", "9", "10", "13", "17", "20", "21", "22",
        "24", "27", "28", "33", "45",
    }),  # +Michael Porter Jr.(17); -Cam Johnson(2)
    "CHA": frozenset({
        "0", "1", "2", "3", "4", "5", "7", "8", "10", "11", "12", "14",
        "21", "22", "23", "24", "30", "31",
    }),  # +Kon Knueppel(7), +Collin Sexton(8)
    "CHI": frozenset({
        "0", "3", "5", "7", "9", "11", "12", "13", "14", "15", "21", "22",
        "25", "27", "30", "32", "35", "44",
    }),  # +Isaac Okoro(35); -Lonzo Ball(2)
    "CLE": frozenset({
        "1", "2", "4", "5", "8", "9", "10", "12", "13", "15", "21", "24",
        "31", "32", "33", "45",
    }),  # +Lonzo Ball(2), Hunter(12); -Okoro(35)
    "DAL": frozenset({
        "0", "00", "1", "2", "3", "5", "7", "8", "10", "11", "13", "16",
        "21", "25", "26", "31", "32",
    }),  # +Cooper Flagg(32), +D'Angelo Russell(5), AD(3)
    "DEN": frozenset({
        "0", "3", "4", "5", "6", "8", "9", "10", "11", "14", "15", "21",
        "22", "23", "24", "27", "32",
    }),  # +Cam Johnson(23), +Bruce Brown(11); -MPJ(1)
    "DET": frozenset({
        "0", "00", "2", "5", "7", "8", "9", "12", "13", "14", "17", "23",
        "24", "25", "28", "31", "34", "55",
    }),  # +Duncan Robinson(55)
    "GSW": frozenset({
        "0", "00", "2", "3", "4", "5", "7", "8", "10", "15", "21", "23",
        "30", "31", "32", "43", "61",
    }),  # Jimmy Butler(10), Curry(30), Green(23)
    "HOU": frozenset({
        "0", "1", "2", "3", "5", "7", "8", "9", "10", "12", "15", "17",
        "28", "32", "58",
    }),  # +Kevin Durant(7)
    "IND": frozenset({
        "0", "1", "2", "3", "5", "8", "9", "10", "12", "13", "16", "22",
        "23", "26", "29", "43",
    }),  # -Myles Turner(33)
    "LAC": frozenset({
        "1", "2", "4", "5", "7", "8", "9", "10", "11", "12", "21", "23",
        "24", "25", "33", "40", "55",
    }),
    "LAL": frozenset({
        "1", "2", "4", "5", "7", "9", "10", "11", "14", "15", "17", "20",
        "23", "28", "30", "55", "77", "88",
    }),  # Luka(77), LeBron(23), Reaves(15)
    "MEM": frozenset({
        "0", "1", "2", "3", "7", "10", "12", "13", "14", "15", "24", "30",
        "35", "45", "46", "55",
    }),  # -Desmond Bane(22)
    "MIA": frozenset({
        "0", "2", "5", "7", "8", "9", "11", "13", "14", "15", "16", "20",
        "22", "24", "42", "44", "45",
    }),  # Wiggins(22), Mitchell(45); -Duncan Robinson(55)
    "MIL": frozenset({
        "0", "3", "5", "7", "9", "11", "12", "13", "17", "20", "21", "24",
        "34", "44", "55",
    }),  # +Myles Turner(3), Kuzma switched to #0
    "MIN": frozenset({
        "0", "1", "3", "4", "5", "7", "8", "10", "11", "14", "22", "27",
        "30", "33", "55",
    }),  # -NAW(9)
    "NOP": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "11", "12", "13", "15",
        "17", "21", "22", "24", "25", "27",
    }),  # +Jordan Poole(3)
    "NYK": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "9", "11", "13", "20", "23",
        "25", "28", "32", "44", "55",
    }),  # +Guerschon Yabusele(28)
    "OKC": frozenset({
        "2", "3", "5", "6", "7", "8", "9", "11", "13", "14", "15", "21",
        "22", "25", "34", "44", "55", "88",
    }),
    "ORL": frozenset({
        "0", "1", "2", "3", "4", "5", "8", "10", "13", "14", "21", "22",
        "23", "34", "35", "50",
    }),  # +Desmond Bane(3)
    "PHI": frozenset({
        "0", "1", "5", "7", "8", "9", "11", "12", "14", "16", "17", "19",
        "20", "21", "23", "30", "50", "77",
    }),  # +VJ Edgecombe(77); -Yabusele(28)
    "PHX": frozenset({
        "0", "00", "1", "2", "3", "4", "8", "10", "11", "12", "14", "17", "20",
        "21", "22", "23",
    }),  # incl. Royce O'Neale(00); -Kevin Durant(35)
    "POR": frozenset({
        "00", "2", "4", "5", "7", "8", "9", "10", "17", "21", "23", "24",
        "26", "33", "34", "35", "72",
    }),  # +Jrue Holiday(5); -Anfernee Simons(1)
    "SAC": frozenset({
        "0", "3", "7", "8", "10", "11", "13", "15", "17", "20", "22", "23",
        "25", "41",
    }),  # LaVine(8), Sabonis(11), DeRozan(10)
    "SAS": frozenset({
        "0", "1", "2", "3", "4", "5", "7", "10", "14", "22", "24", "25",
        "28", "30", "40", "54", "55",
    }),  # +Dylan Harper(2), Fox(4), Wemby(1), Castle(5)
    "TOR": frozenset({
        "0", "1", "2", "3", "4", "5", "9", "14", "17", "19", "23", "24",
        "25", "30", "77",
    }),  # Ingram(3), Barnes(4), Quickley(5), Barrett(9)
    "UTA": frozenset({
        "0", "3", "5", "8", "10", "13", "15", "19", "20", "22", "23", "24",
        "25", "28", "30", "33", "34",
    }),  # +Ace Bailey(19), +Nurkic(30); -Sexton(2)
    "WAS": frozenset({
        "0", "00", "1", "3", "4", "5", "7", "8", "9", "12", "14", "16",
        "18", "20", "22", "24", "27", "32", "35", "36",
    }),  # +Tre Johnson III(12), +CJ McCollum(3), Middleton(32); -Poole(13), -Kuzma(33)
}

assert set(NBA_ROSTERS_2024_25_PRE.keys()) == set(NBA_CODES), "NBA_ROSTERS_2024_25_PRE must cover all 30 NBA_CODES"
assert set(NBA_ROSTERS_2024_25_POST.keys()) == set(NBA_CODES), "NBA_ROSTERS_2024_25_POST must cover all 30 NBA_CODES"
assert set(NBA_ROSTERS_2024_25.keys()) == set(NBA_CODES), "NBA_ROSTERS_2024_25 must cover all 30 NBA_CODES"
assert set(NBA_ROSTERS_2025_26.keys()) == set(NBA_CODES), "NBA_ROSTERS_2025_26 must cover all 30 NBA_CODES"


def canonicalize_jersey(raw: object) -> str | None:
    """Normalize a jersey number to canonical string ('00', '0'..'99'), or None if invalid.

    Inputs:
      raw: int or str representation of a basketball jersey number (e.g. 13, '00', '07').
    Returns:
      Canonical jersey string matching jersey_v3_model.LABELS[1:], or None.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s == "00":
        return "00"
    if s.isdigit():
        # Strip leading zeros except single '0' (preserve '00' handled above)
        s = str(int(s))
    if _VALID_JERSEY_RE.match(s):
        return s
    return None


def parse_game_date(raw: object) -> str | None:
    """Parse a game date ('YYYY-MM-DD', 'YYYYMMDD', 'YYYY/MM/DD', or date/datetime) to canonical 'YYYY-MM-DD'."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    s = str(raw).strip()
    if not s:
        return None
    m = re.search(r"(?<!\d)(\d{4})[-_/](\d{1,2})[-_/](\d{1,2})(?!\d)", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m8 = re.search(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", s)
        if not m8:
            return None
        y, mo, d = int(m8.group(1)), int(m8.group(2)), int(m8.group(3))
    try:
        dt = date(y, mo, d)
    except ValueError:
        return None
    if not (1990 <= dt.year <= 2035):
        return None
    return dt.isoformat()


def select_roster_era(game_date: str | None) -> str:
    """Map an ISO 'YYYY-MM-DD' game date to a compact roster era key."""
    iso = parse_game_date(game_date)
    if iso is None:
        return "union"
    if iso < TRADE_DEADLINE_2025_POST_START:
        return "2024-25-pre"
    if iso < SEASON_2025_26_START:
        return "2024-25-post"
    return "2025-26"


def _local_roster_for_era(team_code: str, era: str) -> set[str] | None:
    """Look up the local static jersey prior for normalized ``team_code`` and ``era``."""
    if era == "2024-25-pre":
        base = NBA_ROSTERS_2024_25_PRE.get(team_code)
    elif era == "2024-25-post":
        base = NBA_ROSTERS_2024_25_POST.get(team_code)
    elif era == "2024-25":
        base = NBA_ROSTERS_2024_25.get(team_code)
    elif era == "2025-26":
        base = NBA_ROSTERS_2025_26.get(team_code)
    else:
        b24 = NBA_ROSTERS_2024_25.get(team_code)
        b25 = NBA_ROSTERS_2025_26.get(team_code)
        if b24 is None and b25 is None:
            return None
        base = (b24 or frozenset()) | (b25 or frozenset())
    return set(base) if base is not None else None


def _load_custom_rosters(project_root: Path | None) -> dict[str, set[str]]:
    """Load optional jersey overrides from ``bin/data/rosters_custom.json``."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT_DEFAULT
    custom_path = root / "bin" / "data" / "rosters_custom.json"
    if not custom_path.is_file():
        return {}
    try:
        raw = json.loads(custom_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    table = raw.get("teams", raw) if isinstance(raw.get("teams"), dict) else raw
    out: dict[str, set[str]] = {}
    for k, vals in table.items():
        if not isinstance(k, str) or not isinstance(vals, (list, tuple, set)):
            continue
        code = normalize_team_code(k)
        if not code or code in _UNKNOWN_TEAM_CODES:
            continue
        cleaned = {c for c in (canonicalize_jersey(v) for v in vals) if c is not None}
        if cleaned:
            out[code] = cleaned
    return out


def _boxscore_cache_dir(project_root: Path | None) -> Path:
    """Return canonical on-disk directory for cached daily boxscore rosters."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT_DEFAULT
    return root / "bin" / "data" / "cache" / "_rosters_cache"


def _candidate_cache_paths(team_code: str, iso_date: str, project_root: Path | None) -> list[Path]:
    """Return candidate cache paths (v2 played-only schema first, then legacy manual fixtures)."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT_DEFAULT
    dirs = [root / "bin" / "data" / "cache" / "_rosters_cache", root / "rosters_cache"]
    paths: list[Path] = []
    for d in dirs:
        paths.append(d / f"{iso_date}_{team_code}_v{BOXSCORE_CACHE_SCHEMA_VERSION}.json")
        paths.append(d / f"{iso_date}_{team_code}.json")
        paths.append(d / f"boxscore_{iso_date}.json")
    return paths


def _read_cached_boxscore(
    team_code: str,
    iso_date: str,
    project_root: Path | None,
    opponent_code: str | None = None,
) -> set[str] | None:
    """Try reading cached boxscore jersey numbers for ``team_code`` on ``iso_date``.

    Rejects stale schema-v1 auto-fetched online cache files (which lacked ``played_only``
    filtering and could contain DNP players), while still honoring schema-v2 entries and
    explicit manual/fixture files.
    """
    opp_norm = normalize_team_code(opponent_code or "") if opponent_code else ""
    if opp_norm in _UNKNOWN_TEAM_CODES:
        opp_norm = ""
    for p in _candidate_cache_paths(team_code, iso_date, project_root):
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        vals = None
        if isinstance(data, list):
            vals = data
        elif isinstance(data, dict):
            schema_v = int(data.get("schema_version", 1)) if isinstance(data.get("schema_version", 1), int) else 1
            src_low = str(data.get("source", "")).strip().lower()
            if (
                schema_v < BOXSCORE_CACHE_SCHEMA_VERSION
                and "played_only" not in data
                and src_low in ("nba_cdn", "espn", "online")
            ):
                # Do not reuse stale v1 DNP-tainted online boxscore cache entries.
                continue
            if opp_norm:
                cached_opp = normalize_team_code(str(data.get("opponent", "")))
                if cached_opp and cached_opp not in _UNKNOWN_TEAM_CODES and cached_opp != opp_norm:
                    continue
            if isinstance(data.get("jerseys"), list):
                vals = data["jerseys"]
            elif isinstance(data.get("teams"), dict) and isinstance(data["teams"].get(team_code), list):
                vals = data["teams"][team_code]
            elif isinstance(data.get(team_code), list):
                vals = data[team_code]
        if vals:
            cleaned = {c for c in (canonicalize_jersey(v) for v in vals) if c is not None}
            if cleaned:
                return cleaned
    return None


def _write_cached_boxscore(
    iso_date: str,
    rosters_by_team: dict[str, set[str]],
    project_root: Path | None,
    source: str = "online",
    played_only_by_team: dict[str, bool] | None = None,
) -> None:
    """Persist fetched daily boxscore jersey lists atomically under ``bin/data/cache/_rosters_cache/``."""
    if not rosters_by_team:
        return
    cache_dir = _boxscore_cache_dir(project_root)
    all_codes = [c for c in rosters_by_team if rosters_by_team[c]]
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for code, nums in rosters_by_team.items():
            if not nums:
                continue
            target = cache_dir / f"{iso_date}_{code}_v{BOXSCORE_CACHE_SCHEMA_VERSION}.json"
            tmp = target.with_suffix(".json.tmp")
            payload: dict[str, object] = {
                "schema_version": BOXSCORE_CACHE_SCHEMA_VERSION,
                "date": iso_date,
                "team": code,
                "source": source,
                "played_only": bool((played_only_by_team or {}).get(code, False)),
                "jerseys": sorted(nums, key=lambda x: (-1 if x == "00" else int(x))),
            }
            opps = [c for c in all_codes if c != code]
            if len(opps) == 1:
                payload["opponent"] = opps[0]
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp.replace(target)
    except OSError:
        pass


def _parse_played_minutes(raw: object) -> float:
    """Parse NBA/ESPN boxscore minutes string/number to float minutes (0.0 on DNP/blank/invalid)."""
    if raw is None or isinstance(raw, bool):
        return 0.0
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    s = str(raw).strip()
    if not s or s.upper() in ("--", "-", "DNP", "N/A", "NONE"):
        return 0.0
    m_iso = _ISO_MIN_RE.match(s)
    if m_iso:
        mins = float(m_iso.group(1) or 0.0)
        secs = float(m_iso.group(2) or 0.0)
        return max(0.0, mins + secs / 60.0)
    if ":" in s:
        parts = s.split(":")
        if len(parts) == 2:
            try:
                return max(0.0, float(parts[0]) + float(parts[1]) / 60.0)
            except ValueError:
                return 0.0
    try:
        return max(0.0, float(s))
    except ValueError:
        return 0.0


def _http_get_json(url: str, timeout_sec: float, headers: dict[str, str] | None = None) -> dict | None:
    """Fetch JSON over HTTPS with strict timeout and 16 MiB cap; returns None on any transport/parse error."""
    t = max(0.25, min(MAX_BOXSCORE_TIMEOUT_SEC, float(timeout_sec)))
    req_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BasketVision/2.0",
        "Accept": "application/json, text/plain, */*",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=t) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            raw_bytes = resp.read(MAX_BOXSCORE_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_BOXSCORE_RESPONSE_BYTES:
                return None
            raw = raw_bytes.decode("utf-8", errors="replace")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError):
        return None


def _extract_jerseys_from_nba_boxscore_with_meta(
    payload: dict,
) -> tuple[dict[str, set[str]], dict[str, bool]]:
    """Extract ({team_code: set[jersey]}, {team_code: played_only}) from official cdn.nba.com liveData JSON.

    Filters to players who actually played (`not didNotPlay and played != "0" and MIN > 0`),
    falling back to the full dressed roster ONLY when 0 players have MIN > 0 (e.g. pre-game).
    """
    out: dict[str, set[str]] = {}
    played_meta: dict[str, bool] = {}
    game = payload.get("game")
    if not isinstance(game, dict):
        return out, played_meta
    for side in ("homeTeam", "awayTeam"):
        team_obj = game.get(side)
        if not isinstance(team_obj, dict):
            continue
        code = normalize_team_code(str(team_obj.get("teamTricode", "")))
        if not code or code in _UNKNOWN_TEAM_CODES:
            continue
        players = team_obj.get("players")
        if not isinstance(players, list):
            continue
        all_nums: set[str] = set()
        played_nums: set[str] = set()
        for p in players:
            if not isinstance(p, dict):
                continue
            c = canonicalize_jersey(p.get("jerseyNum"))
            if c is None:
                continue
            all_nums.add(c)
            if bool(p.get("didNotPlay")):
                continue
            played_flag = str(p.get("played", "")).strip()
            if played_flag == "0":
                continue
            stats_d = p.get("statistics") if isinstance(p.get("statistics"), dict) else {}
            min_raw = None
            for k in ("minutes", "minutesCalculated", "min"):
                if k in stats_d and stats_d[k] is not None:
                    min_raw = stats_d[k]
                    break
            if min_raw is None:
                for k in ("minutes", "min"):
                    if k in p and p[k] is not None:
                        min_raw = p[k]
                        break
            if min_raw is not None:
                if _parse_played_minutes(min_raw) > 0.0:
                    played_nums.add(c)
            elif played_flag == "1":
                played_nums.add(c)
        if played_nums:
            out[code] = played_nums
            played_meta[code] = True
        elif all_nums:
            out[code] = all_nums
            played_meta[code] = False
    return out, played_meta


def _extract_jerseys_from_nba_boxscore(payload: dict) -> dict[str, set[str]]:
    """Extract {team_code: set[jersey]} (played-only when MIN > 0 available) from cdn.nba.com liveData JSON."""
    rosters, _ = _extract_jerseys_from_nba_boxscore_with_meta(payload)
    return rosters


def _extract_jerseys_from_espn_summary_with_meta(
    payload: dict,
) -> tuple[dict[str, set[str]], dict[str, bool]]:
    """Extract ({team_code: set[jersey]}, {team_code: played_only}) from ESPN NBA game summary JSON.

    Filters to players who actually played (`not didNotPlay and MIN > 0`), falling back to
    the full dressed roster ONLY when 0 players have MIN > 0 (e.g. pre-game / in-progress).
    """
    out: dict[str, set[str]] = {}
    played_meta: dict[str, bool] = {}
    box = payload.get("boxscore")
    if not isinstance(box, dict):
        return out, played_meta
    players_groups = box.get("players")
    if not isinstance(players_groups, list):
        return out, played_meta
    for grp in players_groups:
        if not isinstance(grp, dict):
            continue
        team_info = grp.get("team") if isinstance(grp.get("team"), dict) else {}
        code = normalize_team_code(str(team_info.get("abbreviation", "")))
        if not code or code in _UNKNOWN_TEAM_CODES:
            continue
        all_nums: set[str] = set()
        played_nums: set[str] = set()
        for stat_blk in grp.get("statistics", []) or []:
            if not isinstance(stat_blk, dict):
                continue
            col_names = stat_blk.get("names") or stat_blk.get("keys") or []
            min_idx: int | None = 0
            if isinstance(col_names, list) and col_names:
                min_idx = None
                for idx_c, cname in enumerate(col_names):
                    clow = str(cname).strip().lower()
                    if clow in ("min", "minutes"):
                        min_idx = idx_c
                        break
            for ath_row in stat_blk.get("athletes", []) or []:
                if not isinstance(ath_row, dict):
                    continue
                ath = ath_row.get("athlete") if isinstance(ath_row.get("athlete"), dict) else {}
                c = canonicalize_jersey(ath.get("jersey"))
                if c is None:
                    continue
                all_nums.add(c)
                if bool(ath_row.get("didNotPlay")):
                    continue
                stats_arr = ath_row.get("stats")
                mins = 0.0
                if isinstance(stats_arr, list) and min_idx is not None and 0 <= min_idx < len(stats_arr):
                    mins = _parse_played_minutes(stats_arr[min_idx])
                elif ath_row.get("minutes") is not None or ath_row.get("min") is not None:
                    mins = _parse_played_minutes(ath_row.get("minutes") or ath_row.get("min"))
                if mins > 0.0:
                    played_nums.add(c)
        if played_nums:
            out[code] = played_nums
            played_meta[code] = True
        elif all_nums:
            out[code] = all_nums
            played_meta[code] = False
    return out, played_meta


def _extract_jerseys_from_espn_summary(payload: dict) -> dict[str, set[str]]:
    """Extract {team_code: set[jersey]} (played-only when MIN > 0 available) from ESPN NBA summary JSON."""
    rosters, _ = _extract_jerseys_from_espn_summary_with_meta(payload)
    return rosters


def _fetch_boxscore_for_date_online_with_meta(
    team_code: str,
    iso_date: str,
    deadline: float,
    opponent_code: str | None = None,
) -> tuple[dict[str, set[str]], str, dict[str, bool]]:
    """Query ESPN public scoreboard+summary FIRST, then NBA CDN fallback, for ``team_code`` on ``iso_date``.

    When ``opponent_code`` is provided, only matches games between ``team_code`` and ``opponent_code``
    so back-to-back games across UTC date boundaries never pull the wrong opponent's boxscore.
    """
    rem = deadline - time.monotonic()
    if rem <= 0.25:
        return {}, "", {}

    opp_norm = normalize_team_code(opponent_code or "") if opponent_code else ""
    if opp_norm in _UNKNOWN_TEAM_CODES:
        opp_norm = ""

    # 1. Primary: ESPN public scoreboard -> game summary (reliable ~2.6s; avoids stats.nba.com timeout starvation)
    yyyymmdd = iso_date.replace("-", "")
    espn_sb = _http_get_json(
        f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={yyyymmdd}",
        timeout_sec=min(2.5, rem),
    )
    if isinstance(espn_sb, dict):
        for ev in espn_sb.get("events", []) or []:
            if not isinstance(ev, dict):
                continue
            ev_id = str(ev.get("id", "")).strip()
            comps = ev.get("competitions") or []
            comp_codes: set[str] = set()
            for comp in comps:
                if not isinstance(comp, dict):
                    continue
                for c_team in comp.get("competitors", []) or []:
                    if not isinstance(c_team, dict):
                        continue
                    abbr = normalize_team_code(str(((c_team.get("team") or {}).get("abbreviation", ""))))
                    if abbr:
                        comp_codes.add(abbr)
            matched = (team_code in comp_codes) and (not opp_norm or opp_norm in comp_codes)
            if ev_id and matched:
                rem2 = deadline - time.monotonic()
                if rem2 > 0.25:
                    summ = _http_get_json(
                        f"https://site.web.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={ev_id}",
                        timeout_sec=min(3.5, rem2),
                    )
                    if summ is not None:
                        rosters, played_meta = _extract_jerseys_from_espn_summary_with_meta(summ)
                        if team_code in rosters and (not opp_norm or opp_norm in rosters):
                            return rosters, "espn", played_meta

    # 2. Fallback: Official NBA scoreboardv3 -> cdn.nba.com liveData boxscore
    rem = deadline - time.monotonic()
    if rem <= 0.25:
        return {}, "", {}
    nba_headers = {
        "Referer": "https://www.nba.com/",
        "Origin": "https://www.nba.com",
        "x-nba-stats-origin": "stats",
        "x-nba-stats-token": "true",
    }
    sb_url = f"https://stats.nba.com/stats/scoreboardv3?GameDate={iso_date}&LeagueID=00"
    sb = _http_get_json(sb_url, timeout_sec=min(2.0, rem), headers=nba_headers)
    if isinstance(sb, dict):
        games = ((sb.get("scoreboard") or {}).get("games") or []) if isinstance(sb.get("scoreboard"), dict) else []
        for g in games:
            if not isinstance(g, dict):
                continue
            ht = normalize_team_code(str(((g.get("homeTeam") or {}).get("teamTricode", ""))))
            at = normalize_team_code(str(((g.get("awayTeam") or {}).get("teamTricode", ""))))
            gid = str(g.get("gameId", "")).strip()
            if gid and team_code in (ht, at) and (not opp_norm or opp_norm in (ht, at)):
                rem2 = deadline - time.monotonic()
                if rem2 > 0.25:
                    bx_url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json"
                    bx = _http_get_json(bx_url, timeout_sec=min(2.5, rem2), headers={"Referer": "https://www.nba.com/"})
                    if bx is not None:
                        rosters, played_meta = _extract_jerseys_from_nba_boxscore_with_meta(bx)
                        if team_code in rosters and (not opp_norm or opp_norm in rosters):
                            return rosters, "nba_cdn", played_meta

    return {}, "", {}


def _fetch_boxscore_for_date_online(
    team_code: str,
    iso_date: str,
    deadline: float,
    opponent_code: str | None = None,
) -> tuple[dict[str, set[str]], str]:
    """Backward-compatible wrapper returning ``(rosters_by_team, source)`` with ESPN-first lookup."""
    rosters, source, _ = _fetch_boxscore_for_date_online_with_meta(
        team_code, iso_date, deadline, opponent_code=opponent_code
    )
    return rosters, source


def fetch_boxscore_roster_prior(
    team_code: str,
    game_date: str | None,
    project_root: Path | None = None,
    timeout_sec: float = MAX_BOXSCORE_TIMEOUT_SEC,
    opponent_code: str | None = None,
) -> set[str] | None:
    """Lookup played-only game-day jersey numbers over ``[date, date-1d, date+1d]`` with local cache & <=5s timeout.

    Always fails open cleanly (returns ``None``) on offline/network/timeout/parse errors.
    """
    norm = normalize_team_code(team_code or "")
    if not norm or norm in _UNKNOWN_TEAM_CODES:
        return None
    iso = parse_game_date(game_date)
    if iso is None:
        return None

    base_dt = date.fromisoformat(iso)
    # Check exact date first, then -1d and +1d for US/UTC/Asia cross-timezone game dates
    probe_dates = [
        base_dt.isoformat(),
        (base_dt - timedelta(days=1)).isoformat(),
        (base_dt + timedelta(days=1)).isoformat(),
    ]

    # 1. Zero-network local cache check across [date, date-1d, date+1d]
    for d_str in probe_dates:
        cached = _read_cached_boxscore(norm, d_str, project_root, opponent_code=opponent_code)
        if cached:
            return cached

    # 2. Online query bounded by strict total wall-clock budget (<= 5.0s)
    budget = max(0.25, min(MAX_BOXSCORE_TIMEOUT_SEC, float(timeout_sec)))
    deadline = time.monotonic() + budget
    for d_str in probe_dates:
        if time.monotonic() >= deadline - 0.15:
            break
        rosters, source, played_meta = _fetch_boxscore_for_date_online_with_meta(
            norm, d_str, deadline, opponent_code=opponent_code
        )
        if norm in rosters:
            _write_cached_boxscore(
                d_str, rosters, project_root, source=source, played_only_by_team=played_meta
            )
            return set(rosters[norm])

    return None


def get_soft_roster_prior(
    team_code: str,
    mode: str = "auto",
    project_root: Path | None = None,
    game_date: str | None = None,
    allow_online: bool = False,
    opponent_code: str | None = None,
) -> set[str] | None:
    """Return a soft prior set of canonical jersey numbers for ``team_code``, or ``None``.

    Inputs:
      team_code: 3-letter NBA team code or alias (e.g. 'WAS', 'WSH', 'DAL', 'HOME').
      mode:
        - 'auto': date-selected compact era prior ('2024-25-pre' / '2024-25-post' / '2025-26',
          or union fallback when ``game_date`` is None); queries cached/online boxscore first
          only when ``allow_online=True`` and ``game_date`` is provided.
        - 'boxscore': checks cached/online official boxscore over ``[date-1d, date, date+1d]``
          (hard timeout <= 5s) and silently fails open to the local date-selected prior.
        - '2024-25-pre' | '2024-25-post' | '2024-25' | '2025-26' | 'union': explicit local era.
        - 'off': always returns None (purely unsupervised mode).
      project_root: optional repository root path for ``bin/data/rosters_custom.json`` and
        ``bin/data/cache/_rosters_cache/``.
      game_date: optional game date ('YYYY-MM-DD' or 'YYYYMMDD') for era & boxscore selection.
      allow_online: when True with ``mode='auto'``, enables optional fail-open boxscore lookup.

    Returns:
      ``set[str]`` of canonical jersey strings ('00', '0'..'99') when enabled and ``team_code``
      resolves to a known NBA team or custom-overridden team; ``None`` when ``mode == 'off'``
      or ``team_code`` is generic ('HOME'/'AWAY') or unrecognized.
      Callers MUST treat this strictly as a soft prior and NEVER hard-ban unlisted numbers.
    """
    m = (mode or "auto").strip().lower()
    if m == "off":
        return None
    norm = normalize_team_code(team_code or "")
    if not norm or norm in _UNKNOWN_TEAM_CODES:
        return None

    custom = _load_custom_rosters(project_root)
    if norm in custom:
        return set(custom[norm])

    # Explicit static era modes
    if m in ("2024-25-pre", "2024-25-post", "2024-25", "2025-26", "union"):
        return _local_roster_for_era(norm, m)

    # Optional game-day boxscore lookup (cache-first, <=5s timeout, silent fail-open)
    if (m == "boxscore" or (m == "auto" and allow_online)) and game_date:
        box = fetch_boxscore_roster_prior(
            norm,
            game_date,
            project_root=project_root,
            opponent_code=opponent_code,
        )
        if box:
            return box

    era = select_roster_era(game_date)
    return _local_roster_for_era(norm, era)
