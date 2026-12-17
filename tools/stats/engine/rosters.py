"""Era-aware NBA roster tables and ``_rosters_cache`` resolver."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import re
import threading
from typing import Any

from .validators import (
    _UNKNOWN_TEAM_CODES,
    _canonicalize_jersey,
    _normalize_team_code,
    _parse_iso_date,
    _select_era,
)

# ---------------------------------------------------------------------------
# Era-aware NBA player name lookup fallback (used when _rosters_cache JSON
# stores jerseys without explicit athlete names)
# ---------------------------------------------------------------------------

_NBA_NAMES_2024_25_PRE: dict[str, dict[str, str]] = {
    "ATL": {
        "1": "Jalen Johnson", "5": "Dyson Daniels", "10": "Zaccharie Risacher",
        "11": "Trae Young", "12": "De'Andre Hunter", "13": "Bogdan Bogdanovic",
        "15": "Clint Capela", "17": "Onyeka Okongwu", "24": "Garrison Mathews",
    },
    "CLE": {
        "1": "Max Strus", "2": "Ty Jerome", "3": "Caris LeVert",
        "4": "Evan Mobley", "10": "Darius Garland", "20": "Georges Niang",
        "31": "Jarrett Allen", "32": "Dean Wade", "35": "Isaac Okoro",
        "45": "Donovan Mitchell",
    },
    "DAL": {
        "0": "Dante Exum", "1": "Jaden Hardy", "2": "Dereck Lively II",
        "5": "Quentin Grimes", "7": "Dwight Powell", "8": "Olivier-Maxence Prosper",
        "10": "Brandon Williams", "11": "Kyrie Irving", "13": "Naji Marshall",
        "20": "Kessler Edwards", "21": "Daniel Gafford", "25": "P.J. Washington",
        "26": "Spencer Dinwiddie", "31": "Klay Thompson", "42": "Maxi Kleber",
        "77": "Luka Doncic",
    },
    "DET": {
        "00": "Ronald Holland II", "0": "Jalen Duren", "2": "Cade Cunningham",
        "5": "Malik Beasley", "7": "Paul Reed", "8": "Tim Hardaway Jr.",
        "9": "Ausar Thompson", "12": "Tobias Harris", "19": "Simone Fontecchio",
        "23": "Jaden Ivey", "25": "Marcus Sasser", "28": "Isaiah Stewart",
    },
    "GSW": {
        "00": "Jonathan Kuminga", "0": "Gary Payton II", "1": "Kyle Anderson",
        "2": "Brandin Podziemski", "4": "Moses Moody", "5": "Kevon Looney",
        "7": "Buddy Hield", "22": "Andrew Wiggins", "23": "Draymond Green",
        "30": "Stephen Curry", "32": "Trayce Jackson-Davis", "71": "Dennis Schroder",
    },
    "HOU": {
        "0": "Aaron Holiday", "1": "Amen Thompson", "4": "Jalen Green",
        "5": "Fred VanVleet", "8": "Jae'Sean Tate", "9": "Dillon Brooks",
        "10": "Jabari Smith Jr.", "12": "Steven Adams", "15": "Reed Sheppard",
        "17": "Tari Eason", "28": "Alperen Sengun", "32": "Jeff Green",
    },
    "IND": {
        "0": "Tyrese Haliburton", "00": "Bennedict Mathurin", "1": "Obi Toppin",
        "2": "Andrew Nembhard", "3": "Thomas Bryant", "5": "Jarace Walker",
        "9": "T.J. McConnell", "23": "Aaron Nesmith", "26": "Ben Sheppard",
        "33": "Myles Turner", "43": "Pascal Siakam",
    },
    "LAC": {
        "1": "James Harden", "2": "Kawhi Leonard", "5": "Derrick Jones Jr.",
        "7": "Amir Coffey", "8": "Kris Dunn", "14": "Terance Mann",
        "24": "Norman Powell", "33": "Nicolas Batum", "40": "Ivica Zubac",
    },
    "LAL": {
        "1": "D'Angelo Russell", "2": "Jarred Vanderbilt", "3": "Anthony Davis",
        "4": "Dalton Knecht", "7": "Gabe Vincent", "11": "Jaxson Hayes",
        "12": "Max Christie", "15": "Austin Reaves", "17": "Dorian Finney-Smith",
        "23": "LeBron James", "28": "Rui Hachimura",
    },
    "MEM": {
        "0": "Jaylen Wells", "1": "Scotty Pippen Jr.", "3": "Jake LaRavia",
        "5": "Vince Williams Jr.", "7": "Santi Aldama", "10": "Luke Kennard",
        "12": "Ja Morant", "13": "Jaren Jackson Jr.", "14": "Zach Edey",
        "15": "Brandon Clarke", "22": "Desmond Bane", "30": "Jay Huff",
        "36": "Marcus Smart", "45": "GG Jackson", "46": "John Konchar",
    },
    "MIA": {
        "2": "Terry Rozier", "5": "Nikola Jovic", "7": "Kel'el Ware",
        "11": "Jaime Jaquez Jr.", "12": "Dru Smith", "13": "Bam Adebayo",
        "14": "Tyler Herro", "18": "Alec Burks", "22": "Jimmy Butler",
        "24": "Haywood Highsmith", "42": "Kevin Love", "55": "Duncan Robinson",
    },
    "MIL": {
        "0": "Damian Lillard", "5": "Gary Trent Jr.", "9": "Bobby Portis",
        "11": "Brook Lopez", "12": "Taurean Prince", "20": "AJ Green",
        "22": "Khris Middleton", "34": "Giannis Antetokounmpo", "44": "Andre Jackson Jr.",
    },
    "MIN": {
        "0": "Donte DiVincenzo", "3": "Jaden McDaniels", "4": "Rob Dillingham",
        "5": "Anthony Edwards", "9": "Nickeil Alexander-Walker", "10": "Mike Conley",
        "11": "Naz Reid", "22": "Joe Ingles", "27": "Rudy Gobert",
        "30": "Julius Randle", "55": "Luka Garza",
    },
    "NYK": {
        "1": "Cameron Payne", "2": "Miles McBride", "3": "Josh Hart",
        "8": "OG Anunoby", "11": "Jalen Brunson", "23": "Mitchell Robinson",
        "25": "Mikal Bridges", "32": "Karl-Anthony Towns", "5": "Precious Achiuwa",
    },
    "OKC": {
        "2": "Shai Gilgeous-Alexander", "5": "Luguentz Dort", "6": "Jaylin Williams",
        "7": "Chet Holmgren", "8": "Jalen Williams", "9": "Alex Caruso",
        "11": "Isaiah Joe", "21": "Aaron Wiggins", "22": "Cason Wallace",
        "55": "Isaiah Hartenstein",
    },
    "PHI": {
        "0": "Tyrese Maxey", "1": "Andre Drummond", "8": "Paul George",
        "9": "Kelly Oubre Jr.", "12": "Eric Gordon", "16": "Caleb Martin",
        "20": "Jared McCain", "21": "Joel Embiid", "28": "Guerschon Yabusele",
    },
    "PHX": {
        "00": "Royce O'Neale", "0": "Ryan Dunn", "1": "Devin Booker",
        "2": "Nick Richards", "3": "Bradley Beal", "4": "Oso Ighodaro",
        "8": "Grayson Allen", "20": "Jusuf Nurkic", "21": "Tyus Jones",
        "22": "Mason Plumlee", "35": "Kevin Durant",
    },
    "POR": {
        "00": "Scoot Henderson", "1": "Anfernee Simons", "2": "Deandre Ayton",
        "8": "Deni Avdija", "9": "Jerami Grant", "17": "Shaedon Sharpe",
        "23": "Donovan Clingan", "33": "Toumani Camara", "35": "Robert Williams III",
    },
    "SAC": {
        "0": "Malik Monk", "3": "Kevin Huerter", "5": "De'Aaron Fox",
        "7": "Doug McDermott", "9": "Trey Lyles", "10": "DeMar DeRozan",
        "11": "Domantas Sabonis", "13": "Keegan Murray", "17": "Isaac Jones",
        "20": "Colby Jones", "23": "Keon Ellis", "25": "Alex Len",
        "99": "Jae Crowder",
    },
    "SAS": {
        "1": "Victor Wembanyama", "3": "Chris Paul", "5": "Stephon Castle",
        "10": "Jeremy Sochan", "24": "Devin Vassell", "30": "Julian Champagnie",
        "40": "Harrison Barnes", "0": "Keldon Johnson",
    },
    "WAS": {
        "0": "Bilal Coulibaly", "4": "Jared Butler", "7": "Bub Carrington",
        "9": "Justin Champagnie", "13": "Jordan Poole", "15": "Malcolm Brogdon",
        "17": "Jonas Valanciunas", "18": "Kyshawn George", "20": "Alex Sarr",
        "22": "Richaun Holmes", "24": "Corey Kispert", "33": "Kyle Kuzma",
    },
}

_NBA_NAMES_2024_25_POST_OVERRIDES: dict[str, dict[str, str]] = {
    "DAL": {
        "00": "Max Christie",
        "3": "Anthony Davis",
        "16": "Caleb Martin",
        "5": "",
        "42": "",
        "77": "",
    },
    "LAL": {
        "77": "Luka Doncic",
        "14": "Maxi Kleber",
        "3": "",
        "12": "",
    },
    "MEM": {
        "8": "Lamar Stevens",
        "35": "Marvin Bagley III",
        "3": "",
        "36": "",
    },
    "GSW": {
        "10": "Jimmy Butler",
        "22": "",
    },
    "MIA": {
        "22": "Andrew Wiggins",
        "45": "Davion Mitchell",
    },
    "SAC": {
        "8": "Zach LaVine",
        "17": "Jonas Valanciunas",
        "5": "",
        "3": "",
    },
    "SAS": {
        "4": "De'Aaron Fox",
    },
    "PHI": {
        "5": "Quentin Grimes",
        "16": "",
    },
    "WAS": {
        "22": "Khris Middleton",
        "36": "Marcus Smart",
        "33": "",
        "17": "",
    },
    "MIL": {
        "18": "Kyle Kuzma",
        "22": "",
    },
}

# ---------------------------------------------------------------------------
# Roster enrichment from bin/data/cache/_rosters_cache/ + era fallback
# ---------------------------------------------------------------------------


class _RosterResolver:
    """Enriches (team_code, jersey) with cached boxscore verification & player names."""

    def __init__(self, rosters_cache_dir: Path, data_dir: Path) -> None:
        self._rosters_dir = rosters_cache_dir
        self._custom_path = data_dir / "rosters_custom.json"
        self._lock = threading.RLock()
        self._sig: tuple[tuple[str, float], ...] = ()
        # (team, date) -> set[jersey]
        self._boxscore_jerseys: dict[tuple[str, str], set[str]] = {}
        # (team, date) -> {jersey: name}
        self._dated_names: dict[tuple[str, str], dict[str, str]] = {}
        # team -> {jersey: name}
        self._team_names: dict[str, dict[str, str]] = {}
        self._snapshot: tuple[
            dict[tuple[str, str], set[str]],
            dict[tuple[str, str], dict[str, str]],
            dict[str, dict[str, str]],
        ] = (self._boxscore_jerseys, self._dated_names, self._team_names)

    def _compute_signature(self) -> tuple[tuple[str, float], ...]:
        items: list[tuple[str, float]] = []
        if self._rosters_dir.is_dir():
            try:
                for p in sorted(self._rosters_dir.glob("*.json")):
                    try:
                        items.append((p.name, p.stat().st_mtime))
                    except OSError:
                        pass
            except OSError:
                pass
        if self._custom_path.is_file():
            try:
                items.append(("__custom__", self._custom_path.stat().st_mtime))
            except OSError:
                pass
        return tuple(items)

    @staticmethod
    def _extract_names_from_payload(payload: Any) -> dict[str, str]:
        names: dict[str, str] = {}
        if not isinstance(payload, dict):
            return names
        for key in ("names", "player_names", "playerNames", "roster_names"):
            mapping = payload.get(key)
            if isinstance(mapping, dict):
                for j_raw, name_raw in mapping.items():
                    j = _canonicalize_jersey(j_raw)
                    n = str(name_raw or "").strip()
                    if j and n:
                        names[j] = n
        for key in ("players", "roster", "athletes"):
            arr = payload.get(key)
            if isinstance(arr, list):
                for item in arr:
                    if not isinstance(item, dict):
                        continue
                    j = _canonicalize_jersey(item.get("jersey") or item.get("number"))
                    n = str(
                        item.get("name")
                        or item.get("fullName")
                        or item.get("displayName")
                        or item.get("playerName")
                        or ""
                    ).strip()
                    if j and n:
                        names[j] = n
            elif isinstance(arr, dict):
                for j_raw, name_raw in arr.items():
                    j = _canonicalize_jersey(j_raw)
                    n = str(name_raw or "").strip()
                    if j and n:
                        names[j] = n
        return names

    def _reload_if_needed(self) -> None:
        sig = self._compute_signature()
        if sig == self._sig:
            return
        box_jerseys: dict[tuple[str, str], set[str]] = {}
        dated_names: dict[tuple[str, str], dict[str, str]] = {}
        team_names: dict[str, dict[str, str]] = {}

        if self._rosters_dir.is_dir():
            for p in sorted(self._rosters_dir.glob("*.json")):
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                team = _normalize_team_code(data.get("team") or data.get("teamCode"))
                iso_date = _parse_iso_date(data.get("date"))
                if not team:
                    m = re.match(r"^(?:(\d{4}-\d{2}-\d{2})_)?([A-Za-z]{2,4})(?:_|$)", p.stem)
                    if m:
                        if not iso_date and m.group(1):
                            iso_date = m.group(1)
                        team = _normalize_team_code(m.group(2))
                if not team or team in _UNKNOWN_TEAM_CODES:
                    continue

                jerseys_raw = data.get("jerseys")
                if isinstance(jerseys_raw, list) and iso_date:
                    jset = {_canonicalize_jersey(x) for x in jerseys_raw if _canonicalize_jersey(x)}
                    if jset:
                        box_jerseys[(team, iso_date)] = jset

                extracted = self._extract_names_from_payload(data)
                if extracted:
                    if iso_date:
                        dated_names.setdefault((team, iso_date), {}).update(extracted)
                    team_names.setdefault(team, {}).update(extracted)

        if self._custom_path.is_file():
            try:
                cdata = json.loads(self._custom_path.read_text(encoding="utf-8"))
                if isinstance(cdata, dict):
                    for t_raw, entry in cdata.items():
                        t = _normalize_team_code(t_raw)
                        if not t or t in _UNKNOWN_TEAM_CODES:
                            continue
                        if isinstance(entry, dict):
                            extracted = self._extract_names_from_payload(entry)
                            if not extracted:
                                # Direct {jersey: name} mapping
                                for jr, nr in entry.items():
                                    j = _canonicalize_jersey(jr)
                                    n = str(nr or "").strip()
                                    if j and n and isinstance(nr, str):
                                        extracted[j] = n
                            if extracted:
                                team_names.setdefault(t, {}).update(extracted)
            except (OSError, json.JSONDecodeError):
                pass

        self._boxscore_jerseys = box_jerseys
        self._dated_names = dated_names
        self._team_names = team_names
        self._snapshot = (box_jerseys, dated_names, team_names)
        self._sig = sig

    def refresh(self) -> None:
        """Refresh on-disk roster tables once before a batch of lookups."""
        with self._lock:
            self._reload_if_needed()

    def lookup_loaded(
        self,
        team_code: str | None,
        jersey: str | None,
        game_date: str | None = None,
    ) -> tuple[str, bool | None]:
        """Fast lookup assuming ``refresh()`` was already called for this batch."""
        team = _normalize_team_code(team_code)
        j = _canonicalize_jersey(jersey)
        if not team or team in _UNKNOWN_TEAM_CODES or not j:
            return "", None

        iso = _parse_iso_date(game_date)
        probe_dates: list[str] = []
        if iso:
            try:
                dt = date.fromisoformat(iso)
                probe_dates = [
                    dt.isoformat(),
                    (dt - timedelta(days=1)).isoformat(),
                    (dt + timedelta(days=1)).isoformat(),
                ]
            except ValueError:
                probe_dates = [iso]

        box_jerseys, dated_names, team_names = self._snapshot
        verified: bool | None = None
        for d_str in probe_dates:
            jset = box_jerseys.get((team, d_str))
            if jset is not None:
                verified = j in jset
                break

        for d_str in probe_dates:
            nm = dated_names.get((team, d_str), {}).get(j, "")
            if nm:
                return nm, verified

        nm = team_names.get(team, {}).get(j, "")
        if nm:
            return nm, verified

        era = _select_era(game_date)
        pre_map = _NBA_NAMES_2024_25_PRE.get(team, {})
        if era == "pre":
            return pre_map.get(j, ""), verified
        post_ovr = _NBA_NAMES_2024_25_POST_OVERRIDES.get(team, {})
        if j in post_ovr:
            return post_ovr[j], verified
        return pre_map.get(j, ""), verified

    def lookup(
        self,
        team_code: str | None,
        jersey: str | None,
        game_date: str | None = None,
    ) -> tuple[str, bool | None]:
        """Return ``(player_name, roster_verified)`` for ``(team_code, jersey, game_date)``."""
        team = _normalize_team_code(team_code)
        j = _canonicalize_jersey(jersey)
        if not team or team in _UNKNOWN_TEAM_CODES or not j:
            return "", None

        with self._lock:
            self._reload_if_needed()
            return self.lookup_loaded(team, j, game_date=game_date)
