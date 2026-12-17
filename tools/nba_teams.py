"""30-team NBA code inference, clip ID slugification, and dark-UI Lab->RGB color helpers."""

import hashlib
import math
import re

import cv2
import numpy as np

# Canonical 3-letter NBA team codes + common broadcast aliases and city/nickname keywords.
NBA_CODES = (
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
)

NBA_ALIASES = {
    "WSH": "WAS",
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "PHO": "PHX",
    "BRK": "BKN",
    "CHO": "CHA",
    "UTAH": "UTA",
}

NBA_KEYWORDS = {
    # Full official team names & city+nickname phrases (matched longest-first)
    "atlanta hawks": "ATL",
    "boston celtics": "BOS",
    "brooklyn nets": "BKN",
    "charlotte hornets": "CHA",
    "chicago bulls": "CHI",
    "cleveland cavaliers": "CLE", "cleveland cavs": "CLE",
    "dallas mavericks": "DAL", "dallas mavs": "DAL",
    "denver nuggets": "DEN",
    "detroit pistons": "DET",
    "golden state warriors": "GSW",
    "houston rockets": "HOU",
    "indiana pacers": "IND",
    "los angeles clippers": "LAC", "la clippers": "LAC", "l.a. clippers": "LAC",
    "los angeles lakers": "LAL", "la lakers": "LAL", "l.a. lakers": "LAL",
    "memphis grizzlies": "MEM",
    "miami heat": "MIA",
    "milwaukee bucks": "MIL",
    "minnesota timberwolves": "MIN", "minnesota wolves": "MIN",
    "new orleans pelicans": "NOP",
    "new york knicks": "NYK",
    "oklahoma city thunder": "OKC",
    "orlando magic": "ORL",
    "philadelphia 76ers": "PHI", "philadelphia sixers": "PHI",
    "phoenix suns": "PHX",
    "portland trail blazers": "POR", "portland blazers": "POR",
    "sacramento kings": "SAC",
    "san antonio spurs": "SAS",
    "toronto raptors": "TOR",
    "utah jazz": "UTA",
    "washington wizards": "WAS",
    # Multi-word cities & nicknames (note: bare "los angeles" / "la" omitted as ambiguous LAL vs LAC)
    "golden state": "GSW",
    "new orleans": "NOP",
    "new york": "NYK",
    "oklahoma city": "OKC",
    "san antonio": "SAS",
    "trail blazers": "POR",
    # Single-word nicknames & unambiguous cities
    "hawks": "ATL", "atlanta": "ATL",
    "celtics": "BOS", "boston": "BOS",
    "nets": "BKN", "brooklyn": "BKN",
    "hornets": "CHA", "charlotte": "CHA",
    "bulls": "CHI", "chicago": "CHI",
    "cavaliers": "CLE", "cavs": "CLE", "cleveland": "CLE",
    "mavericks": "DAL", "mavs": "DAL", "dallas": "DAL",
    "nuggets": "DEN", "denver": "DEN",
    "pistons": "DET", "detroit": "DET",
    "warriors": "GSW",
    "rockets": "HOU", "houston": "HOU",
    "pacers": "IND", "indiana": "IND",
    "clippers": "LAC",
    "lakers": "LAL",
    "grizzlies": "MEM", "memphis": "MEM",
    "heat": "MIA", "miami": "MIA",
    "bucks": "MIL", "milwaukee": "MIL",
    "timberwolves": "MIN", "wolves": "MIN", "minnesota": "MIN",
    "pelicans": "NOP",
    "knicks": "NYK",
    "thunder": "OKC", "oklahoma": "OKC",
    "magic": "ORL", "orlando": "ORL",
    "76ers": "PHI", "sixers": "PHI", "philadelphia": "PHI", "philly": "PHI",
    "suns": "PHX", "phoenix": "PHX",
    "blazers": "POR", "portland": "POR",
    "kings": "SAC", "sacramento": "SAC",
    "spurs": "SAS",
    "raptors": "TOR", "toronto": "TOR",
    "jazz": "UTA", "utah": "UTA",
    "wizards": "WAS", "washington": "WAS",
}

# Official 30-team brand primary & secondary hex colors (synced with src/ui/Theme.cpp::kNbaTeams).
NBA_TEAM_COLORS: dict[str, tuple[str, str]] = {
    "ATL": ("#E03A3E", "#C1D32F"),
    "BOS": ("#008348", "#BB9753"),
    "BKN": ("#B8C0CC", "#2B2F36"),
    "CHA": ("#00788C", "#1D1160"),
    "CHI": ("#CE1141", "#1B1D20"),
    "CLE": ("#9E2A3B", "#FDBB30"),
    "DAL": ("#0064B1", "#BBC4CA"),
    "DEN": ("#FEC524", "#0E2240"),
    "DET": ("#C8102E", "#1D42BA"),
    "GSW": ("#1D428A", "#FFC72C"),
    "HOU": ("#CE1141", "#C4CED4"),
    "IND": ("#FDBB30", "#002D62"),
    "LAC": ("#C8102E", "#1D428A"),
    "LAL": ("#FDB927", "#552583"),
    "MEM": ("#5D76A9", "#12173F"),
    "MIA": ("#B81D38", "#F9A01B"),
    "MIL": ("#006A4E", "#EEE1C6"),
    "MIN": ("#236192", "#78BE20"),
    "NOP": ("#C8102E", "#B4975A"),
    "NYK": ("#F58426", "#006BB6"),
    "OKC": ("#007AC1", "#EF3B24"),
    "ORL": ("#0077C0", "#C4CED4"),
    "PHI": ("#006BB6", "#ED174C"),
    "PHX": ("#E56020", "#5B358C"),
    "POR": ("#E03A3E", "#C4CED4"),
    "SAC": ("#724C9F", "#BAC3C9"),
    "SAS": ("#C4CED4", "#34383F"),
    "TOR": ("#CE1141", "#A1A1A4"),
    "UTA": ("#F9A01B", "#00471B"),
    "WAS": ("#E31837", "#002B5C"),
}

_ALL_CODE_TOKENS = {c: c for c in NBA_CODES}
_ALL_CODE_TOKENS.update(NBA_ALIASES)

# 3-letter team codes that collide with common English words or abbreviations
_AMBIGUOUS_WORD_CODES = frozenset({
    "MIN", "WAS", "DEN", "MIA", "MEM", "POR", "SAC", "CHI", "TOR", "IND", "CHA", "NOP", "PHI", "MIL",
})

# Precompiled longest-first patterns for accurate multi-word city/nickname & strict code matching
_KEYWORDS_BY_LEN = sorted(NBA_KEYWORDS.keys(), key=len, reverse=True)


def _kw_to_regex(kw: str) -> str:
    parts = [re.escape(p) for p in kw.split()]
    return r"[\s_-]+".join(parts)


_KW_ALT = "|".join(_kw_to_regex(kw) for kw in _KEYWORDS_BY_LEN)
_KW_FULL_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + _KW_ALT + r")(?![A-Za-z0-9])", re.IGNORECASE)
_KW_END_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + _KW_ALT + r")$", re.IGNORECASE)
_KW_START_RE = re.compile(r"^(?:" + _KW_ALT + r")(?![A-Za-z0-9])", re.IGNORECASE)

_CODES_3PLUS_UPPER = sorted([t for t in _ALL_CODE_TOKENS if len(t) >= 3], key=len, reverse=True)
_CODES_ALL_UPPER = sorted(_ALL_CODE_TOKENS.keys(), key=len, reverse=True)

_UPPER_3PLUS_ALT = "|".join(re.escape(t) for t in _CODES_3PLUS_UPPER)
_UPPER_ALL_ALT = "|".join(re.escape(t) for t in _CODES_ALL_UPPER)
_LOWER_3PLUS_ALT = "|".join(re.escape(t.lower()) for t in _CODES_3PLUS_UPPER)

_UPPER_3PLUS_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + _UPPER_3PLUS_ALT + r")(?![A-Za-z0-9])")
_UPPER_ALL_END_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + _UPPER_ALL_ALT + r")$")
_UPPER_ALL_START_RE = re.compile(r"^(?:" + _UPPER_ALL_ALT + r")(?![A-Za-z0-9])")
_LOWER_3PLUS_END_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + _LOWER_3PLUS_ALT + r")$")
_LOWER_3PLUS_START_RE = re.compile(r"^(?:" + _LOWER_3PLUS_ALT + r")(?![A-Za-z0-9])")

# Matchup separator: vs / vs. / v. / @ / at (optionally followed by "the ")
_MATCHUP_SEP_RE = re.compile(
    r"(?:[\s_-]+(?:vs\.?|v\.?)|[\s_-]*@|(?<=[\s_-])at(?=[\s_-]))[\s_-]*(?:the[\s_-]+)?",
    re.IGNORECASE,
)


def normalize_team_code(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]", "", (raw or "").strip().upper())
    if not s:
        return ""
    if s in _ALL_CODE_TOKENS:
        return _ALL_CODE_TOKENS[s]
    return s[:4]


def _canonical_kw(matched: str) -> str:
    norm = re.sub(r"[\s_-]+", " ", matched.strip().lower())
    return NBA_KEYWORDS.get(norm, "")


def _match_team_at_end(s: str, allow_lower_code: bool) -> str:
    m = _KW_END_RE.search(s)
    if m:
        return _canonical_kw(m.group(0))
    m = _UPPER_ALL_END_RE.search(s)
    if m:
        return _ALL_CODE_TOKENS.get(m.group(0), "")
    if allow_lower_code:
        m = _LOWER_3PLUS_END_RE.search(s)
        if m:
            return _ALL_CODE_TOKENS.get(m.group(0).upper(), "")
    return ""


def _match_team_at_start(s: str, allow_lower_code: bool) -> str:
    m = _KW_START_RE.search(s)
    if m:
        return _canonical_kw(m.group(0))
    m = _UPPER_ALL_START_RE.search(s)
    if m:
        return _ALL_CODE_TOKENS.get(m.group(0), "")
    if allow_lower_code:
        m = _LOWER_3PLUS_START_RE.search(s)
        if m:
            return _ALL_CODE_TOKENS.get(m.group(0).upper(), "")
    return ""


def _is_all_caps_prose(text: str) -> bool:
    """Detect all-caps sentence titles (e.g. 'THIS GAME WAS CRAZY 5 MIN') where 'WAS'/'MIN' are prose."""
    if not re.search(r"\s", text):
        return False
    if any(ch.islower() for ch in text):
        return False
    words = re.findall(r"[A-Z]{2,}", text)
    if len(words) < 3:
        return False
    non_code = [w for w in words if w not in _ALL_CODE_TOKENS]
    return len(non_code) >= 2


def infer_teams_from_text(text: str) -> tuple[str, str]:
    """Infer (teamA, teamB) canonical NBA codes from filename or video title; fallback ('HOME', 'AWAY').

    Matching priority:
      1. Explicit '<TeamA> vs/@/at <TeamB>' matchup using longest-first multi-word city+nickname
         phrases, uppercase codes, or delimiter-bound lowercase 3-letter filename codes.
      2. Ordered full-text scan: longest-first non-overlapping keyword phrases followed by
         strictly UPPERCASE 3-4 letter codes (never false-matching lowercase English words
         such as 'min' -> MIN or 'was' -> WAS, nor '<N> MIN' durations).
      3. Pure filename-slug fallback (no whitespace) for adjacent unambiguous lowercase 3-letter
         codes such as 'bos-det.mp4' or 'lal_gsw_2025.mp4'.
    """
    if not text:
        return "HOME", "AWAY"
    raw = str(text)

    # 1. Explicit "<TeamA> vs/@/at <TeamB>" pattern supporting multi-word names & codes
    for sep in _MATCHUP_SEP_RE.finditer(raw):
        sep_str = sep.group(0)
        # Reject lowercase 'was at min' in English prose; allow lowercase codes only for vs/@ or -at-/_at_
        is_space_at = ("at" in sep_str.lower()) and ("-" not in sep_str) and ("_" not in sep_str)
        allow_lower = not is_space_at
        left_s = raw[:sep.start()].rstrip(" \t-_.")
        right_s = raw[sep.end():].lstrip(" \t-_.")
        if not left_s or not right_s:
            continue
        t1 = _match_team_at_end(left_s, allow_lower_code=allow_lower)
        t2 = _match_team_at_start(right_s, allow_lower_code=allow_lower)
        if t1 and t2 and t1 != t2:
            return t1, t2

    # 2. Ordered full-text scan (longest-first non-overlapping keywords, then strict UPPERCASE codes)
    spans: list[tuple[int, int, str]] = []
    for mt in _KW_FULL_RE.finditer(raw):
        code = _canonical_kw(mt.group(0))
        if code:
            spans.append((mt.start(), mt.end(), code))

    all_caps_prose = _is_all_caps_prose(raw)
    for mt in _UPPER_3PLUS_RE.finditer(raw):
        st, en = mt.start(), mt.end()
        if any(not (en <= a or st >= b) for a, b, _ in spans):
            continue
        tok = mt.group(0)
        code = _ALL_CODE_TOKENS.get(tok, "")
        if not code:
            continue
        # Guard "<number> MIN" durations (e.g. "5 MIN HIGHLIGHTS", "10MIN")
        if code == "MIN" and re.search(r"\d+\s*$", raw[:st]):
            continue
        # Guard English words in ALL-CAPS sentences ("THIS GAME WAS CRAZY")
        if all_caps_prose and tok in _AMBIGUOUS_WORD_CODES:
            continue
        spans.append((st, en, code))

    spans.sort(key=lambda x: x[0])
    ordered: list[str] = []
    for _, _, code in spans:
        if code not in ordered:
            ordered.append(code)
            if len(ordered) == 2:
                return ordered[0], ordered[1]

    # 3. Pure filename-slug fallback (no whitespace) for adjacent unambiguous lowercase codes (e.g. "bos-det.mp4")
    stripped = raw.strip()
    if stripped and not re.search(r"\s", stripped):
        stem = re.sub(r"\.(?:mp4|mkv|mov|avi|webm|m4v)$", "", stripped, flags=re.IGNORECASE)
        toks = [t for t in re.split(r"[-_.]+", stem) if t]
        for i in range(len(toks) - 1):
            a_up = toks[i].upper()
            b_up = toks[i + 1].upper()
            if (
                len(a_up) >= 3 and len(b_up) >= 3
                and a_up in _ALL_CODE_TOKENS and b_up in _ALL_CODE_TOKENS
                and a_up not in _AMBIGUOUS_WORD_CODES and b_up not in _AMBIGUOUS_WORD_CODES
            ):
                ca, cb = _ALL_CODE_TOKENS[a_up], _ALL_CODE_TOKENS[b_up]
                if ca != cb:
                    return ca, cb

    return "HOME", "AWAY"


def slugify_clip_id(text: str, max_len: int = 44) -> str:
    """Create a filesystem-safe lowercase ASCII clip ID suitable for bin/data/cache/<clip_id>."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip()).strip("_-").lower()
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        h = hashlib.sha1((text or "clip").encode("utf-8", errors="ignore")).hexdigest()[:10]
        return f"clip_{h}"
    if len(cleaned) > max_len:
        h = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:6]
        cleaned = f"{cleaned[:max_len - 7].rstrip('_-')}_{h}"
    return cleaned


def lab_to_readable_hex(lab_vec: np.ndarray, fallback_hex: str = "#D4D8E0") -> str:
    """Convert an OpenCV uint8-scale CIE Lab vector (L in [0..255], a/b centered 128) to a dark-UI readable #RRGGBB."""
    if lab_vec is None or len(lab_vec) < 3 or not np.all(np.isfinite(lab_vec)):
        return fallback_hex
    L, a, b = float(lab_vec[0]), float(lab_vec[1]), float(lab_vec[2])
    # Boost very dark jerseys onto a readable luminous tint on #18181B dark carbon surfaces
    chroma = math.hypot(a - 128.0, b - 128.0)
    if L < 140.0:
        if chroma < 9.0:
            # Dark neutral / black jersey -> cool steel blue-slate so it stays visible against carbon UI
            return "#6B8BB8"
        scale = min(2.20, 34.0 / max(chroma, 1.0))
        a = 128.0 + (a - 128.0) * scale
        b = 128.0 + (b - 128.0) * scale
        L = max(145.0, L + 55.0)
    elif L > 205.0 and chroma < 14.0:
        # White / cream jersey -> clean cool off-white
        return "#E6EAF0"

    lab_u8 = np.array([[[
        int(np.clip(round(L), 0, 255)),
        int(np.clip(round(a), 0, 255)),
        int(np.clip(round(b), 0, 255)),
    ]]], dtype=np.uint8)
    rgb = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)[0, 0]
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def ensure_distinct_team_hexes(hex_a: str, hex_b: str) -> tuple[str, str]:
    """Guarantee perceptual separation between Team A and Team B marker colors on dark UI."""
    def parse(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        if len(h) != 6:
            return (220, 224, 232)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    ra, ga, ba = parse(hex_a)
    rb, gb, bb = parse(hex_b)
    dist = math.sqrt((ra - rb) ** 2 + (ga - gb) ** 2 + (ba - bb) ** 2)
    if dist < 70.0:
        # Fallback to high-contrast cool white vs amber-coral
        return "#E6EAF0", "#E87D4B"
    return hex_a, hex_b
