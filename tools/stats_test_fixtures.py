"""Shared synthetic fixtures, HTTP helpers, and AST security helpers for Stats tests.

Intentionally NOT prefixed with ``test_`` so ``unittest discover`` does not
collect this module as a test suite.
"""

from __future__ import annotations

import ast
import http.client
import json
from pathlib import Path
import struct
import sys
from typing import Any
import unittest
import zlib

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import stats_engine as se

FORBIDDEN_NETWORK_MODULES: frozenset[str] = frozenset({
    "urllib",
    "http",
    "socket",
    "requests",
    "httpx",
    "aiohttp",
})


def _make_fake_png_bytes(width: int = 1600, height: int = 900) -> bytes:
    """Build a valid minimal PNG whose IHDR reports exact (width, height) and >100 bytes."""
    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_scanline = b"\x00" + (b"\x10\x20\x30" * 64)
    idat = zlib.compress(raw_scanline)
    comment = _chunk(b"tEXt", b"Comment\x00BasketVisionSyntheticEvidenceCardPayloadForTesting")
    return sig + _chunk(b"IHDR", ihdr) + comment + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_dal_mem_stats_index(clip_id: str = "2025-04-18-dal-vs-mem-playin") -> dict[str, Any]:
    """Build a rich schemaVersion=1 stats_index.json covering all edge cases.

    Players:
      - Team A (DAL):
          sid 101: #3  (Anthony Davis — post-deadline DAL; plays 2/3 DAL segs -> ON & OFF)
          sid 102: #31 (Klay Thompson — plays 3/3 DAL segs -> 100% ON, 0 OFF)
          sid 103: #1  (Jaden Hardy — shares jersey #1 with MEM #1 -> ambiguity test)
          sid 104: #00 (Max Christie — post-deadline DAL; plays 1/3 DAL segs)
      - Team B (MEM):
          sid 201: #12 (Ja Morant — plays 2/3 MEM segs -> ON & OFF)
          sid 202: #1  (Scotty Pippen Jr. — shares jersey #1 with DAL #1)
          sid 203: #13 (Jaren Jackson Jr. — plays 0/3 MEM segs -> 0% ON, 100% OFF)
          sid 204: #22 (Desmond Bane — plays 2/3 MEM segs)
    """
    return {
        "schemaVersion": 1,
        "exportedAtUtc": "2025-04-19T02:00:00Z",
        "match": {
            "clipId": clip_id,
            "title": "DAL vs MEM Play-In (2025-04-18)",
            "video": "videos/2025-04-18-dal-vs-mem-playin.mp4",
            "gameDate": "2025-04-18",
            "teamA": "DAL",
            "teamB": "MEM",
            "courtSpec": "courts/nba.json",
            "fps": 60.0,
            "totalFrames": 3600,
            "durationSec": 60.0,
            "q3StartFrame": 1800,
            "quarters": [
                {"name": "Q1", "startFrame": 0, "endFrame": 899},
                {"name": "Q2", "startFrame": 900, "endFrame": 1799},
                {"name": "Q3", "startFrame": 1800, "endFrame": 2699},
                {"name": "Q4", "startFrame": 2700, "endFrame": 3599},
            ],
        },
        "quality": {
            "totalFrames": 3600,
            "trustedFrames": 3420,
            "trustedPct": 95.0,
            "liveFrames": 3000,
            "deadBallFrames": 600,
            "rawBallCovPct": 72.5,
            "resolvedBallCovPct": 91.2,
            "deadBallOverlap": 0,
            "untrustedOverlap": 0,
            "jumpsOver35m": 1,
        },
        "teams": {
            "A": {
                "code": "DAL",
                "liveFrames": 1500,
                "offenseSegments": 3,
                "transitionSegments": 1,
                "secondChanceSegments": 0,
                "freeThrowSegments": 0,
                "offenseSec": 25.0,
                "meanWidthM": 11.4,
                "meanDepthM": 7.8,
                "meanAreaM2": 58.2,
                "meanSpacingM": 5.65,
                "meanCompactnessM": 4.10,
                "meanPaintCount": 1.35,
                "meanThreeCount": 2.85,
                "openLookFramePct": 41.5,
                "meanNearestDefM": 2.45,
            },
            "B": {
                "code": "MEM",
                "liveFrames": 1500,
                "offenseSegments": 3,
                "transitionSegments": 0,
                "secondChanceSegments": 1,
                "freeThrowSegments": 1,
                "offenseSec": 25.0,
                "meanWidthM": 10.2,
                "meanDepthM": 7.1,
                "meanAreaM2": 51.0,
                "meanSpacingM": 5.05,
                "meanCompactnessM": 3.85,
                "meanPaintCount": 1.80,
                "meanThreeCount": 2.20,
                "openLookFramePct": 31.0,
                "meanNearestDefM": 2.05,
            },
        },
        "segments": [
            {
                "segId": 1,
                "possessionId": 1,
                "label": "P01",
                "kind": "Possession",
                "offenseTeam": "A",
                "offenseCode": "DAL",
                "half": 1,  # Deliberately integer 1 to verify H1 normalization
                "quarter": "Q1",
                "startFrame": 60,
                "endFrame": 659,
                "peakFrame": 360,
                "startSec": 1.0,
                "endSec": 11.0,
                "durationSec": 10.0,
                "trustedFrames": 580,
                "ballCovPct": 94.0,
                "widthM": 12.0,
                "depthM": 8.0,
                "areaM2": 62.0,
                "spacingM": 6.0,
                "compactnessM": 4.2,
                "paintCount": 1.2,
                "threeCount": 3.1,
                "openLookFrames": 290,
                "openLookPct": 50.0,
                "meanNearestDefM": 2.70,
                "primaryCarrierSid": 101,
                "primaryCarrierJersey": "3",
                "onCourtA": [101, 102, 103, 104],
                "onCourtB": [201, 202, 204],
            },
            {
                "segId": 2,
                "possessionId": 2,
                "label": "P02",
                "kind": "Possession",
                "offenseTeam": "B",
                "offenseCode": "MEM",
                "half": "H1",
                "quarter": "Q1",
                "startFrame": 660,
                "endFrame": 1259,
                "peakFrame": 960,
                "startSec": 11.0,
                "endSec": 21.0,
                "durationSec": 10.0,
                "trustedFrames": 580,
                "ballCovPct": 90.0,
                "widthM": 10.5,
                "depthM": 7.2,
                "areaM2": 52.0,
                "spacingM": 5.3,
                "compactnessM": 3.9,
                "paintCount": 1.7,
                "threeCount": 2.3,
                "openLookFrames": 232,
                "openLookPct": 40.0,
                "meanNearestDefM": 2.25,
                "primaryCarrierSid": 201,
                "primaryCarrierJersey": "12",
                "onCourtA": [101, 102, 103],
                "onCourtB": [201, 202, 204],
            },
            {
                "segId": 3,
                "possessionId": 3,
                "label": "P03",
                "kind": "Transition",
                "offenseTeam": "A",
                "offenseCode": "DAL",
                "half": "H1",
                "quarter": "Q2",
                "startFrame": 1260,
                "endFrame": 1559,
                "peakFrame": 1410,
                "startSec": 21.0,
                "endSec": 26.0,
                "durationSec": 5.0,
                "trustedFrames": 290,
                "ballCovPct": 92.0,
                "widthM": 11.8,
                "depthM": 8.4,
                "areaM2": 60.0,
                "spacingM": 6.2,
                "compactnessM": 4.4,
                "paintCount": 1.1,
                "threeCount": 3.0,
                "openLookFrames": 145,
                "openLookPct": 50.0,
                "meanNearestDefM": 2.80,
                "primaryCarrierSid": 102,
                "primaryCarrierJersey": "31",
                "onCourtA": [101, 102, 103],
                "onCourtB": [201, 202],
            },
            {
                "segId": 4,
                "possessionId": -1,
                "label": "S01",
                "kind": "DeadBall",
                "offenseTeam": "UNK",
                "offenseCode": "UNK",
                "half": "H1",
                "quarter": "Q2",
                "startFrame": 1560,
                "endFrame": 1799,
                "peakFrame": 1680,
                "startSec": 26.0,
                "endSec": 30.0,
                "durationSec": 4.0,
                "trustedFrames": 200,
                "ballCovPct": 10.0,
                "widthM": 0.0,
                "depthM": 0.0,
                "areaM2": 0.0,
                "spacingM": 0.0,
                "compactnessM": 0.0,
                "paintCount": 0.0,
                "threeCount": 0.0,
                "openLookFrames": 0,
                "openLookPct": 0.0,
                "meanNearestDefM": 0.0,
                "primaryCarrierSid": -1,
                "primaryCarrierJersey": "",
                "onCourtA": [],
                "onCourtB": [],
            },
            {
                "segId": 5,
                "possessionId": 4,
                "label": "P04",
                "kind": "Possession",
                "offenseTeam": "A",
                "offenseCode": "DAL",
                "half": 2,  # Deliberately integer 2 to verify H2 normalization
                "quarter": "Q3",
                "startFrame": 1860,
                "endFrame": 2459,
                "peakFrame": 2160,
                "startSec": 31.0,
                "endSec": 41.0,
                "durationSec": 10.0,
                "trustedFrames": 580,
                "ballCovPct": 89.0,
                "widthM": 10.4,
                "depthM": 7.0,
                "areaM2": 52.0,
                "spacingM": 4.8,
                "compactnessM": 3.7,
                "paintCount": 1.8,
                "threeCount": 2.4,
                "openLookFrames": 116,
                "openLookPct": 20.0,
                "meanNearestDefM": 1.90,
                "primaryCarrierSid": 103,
                "primaryCarrierJersey": "1",
                "onCourtA": [102, 103],  # Note: sid 101 (#3) is OFF!
                "onCourtB": [202, 204],
            },
            {
                "segId": 6,
                "possessionId": 5,
                "label": "P05",
                "kind": "SecondChance",
                "offenseTeam": "B",
                "offenseCode": "MEM",
                "half": "H2",
                "quarter": "Q3",
                "startFrame": 2460,
                "endFrame": 3059,
                "peakFrame": 2760,
                "startSec": 41.0,
                "endSec": 51.0,
                "durationSec": 10.0,
                "trustedFrames": 580,
                "ballCovPct": 93.0,
                "widthM": 9.8,
                "depthM": 6.8,
                "areaM2": 48.0,
                "spacingM": 4.9,
                "compactnessM": 3.7,
                "paintCount": 2.0,
                "threeCount": 2.0,
                "openLookFrames": 0,
                "openLookPct": 0.0,
                "meanNearestDefM": 1.85,
                "primaryCarrierSid": 201,
                "primaryCarrierJersey": "12",
                "onCourtA": [102, 104],
                "onCourtB": [201, 204],
            },
            {
                "segId": 7,
                "possessionId": 6,
                "label": "P06",
                "kind": "FreeThrow",
                "offenseTeam": "B",
                "offenseCode": "MEM",
                "half": "H2",
                "quarter": "Q4",
                "startFrame": 3060,
                "endFrame": 3359,
                "peakFrame": 3210,
                "startSec": 51.0,
                "endSec": 56.0,
                "durationSec": 5.0,
                "trustedFrames": 290,
                "ballCovPct": 85.0,
                "widthM": 9.2,
                "depthM": 6.5,
                "areaM2": 45.0,
                "spacingM": 4.5,
                "compactnessM": 3.6,
                "paintCount": 2.1,
                "threeCount": 1.9,
                "openLookFrames": 58,
                "openLookPct": 20.0,
                "meanNearestDefM": 2.00,
                "primaryCarrierSid": 204,
                "primaryCarrierJersey": "22",
                "onCourtA": [101, 102],
                "onCourtB": [202, 204],  # Note: sid 201 (#12) is OFF!
            },
        ],
        "players": [
            {
                "selectionId": 101,
                "team": "A",
                "teamCode": "DAL",
                "jersey": "3",
                "activeFrames": 1800,
                "activeSec": 30.0,
                "distanceM": 135.4,
                "speedMps": 4.51,
                "maxSpeedMps": 7.80,
                "sprintCount": 5,
                "paintPct": 42.0,
                "threePct": 18.0,
                "cornerPct": 5.0,
                "ballCarrySec": 8.5,
                "offenseFrames": 900,
                "openLookFrames": 360,
                "openLookPct": 40.0,
                "meanNearestDefM": 2.55,
                "byQuarter": [
                    {"quarter": "Q1", "half": "H1", "activeSec": 15.0, "distanceM": 68.0, "speedMps": 4.53, "sprintCount": 3, "ballCarrySec": 5.0, "openLookPct": 45.0},
                    {"quarter": "Q2", "half": "H1", "activeSec": 10.0, "distanceM": 46.4, "speedMps": 4.64, "sprintCount": 2, "ballCarrySec": 3.5, "openLookPct": 35.0},
                    {"quarter": "Q4", "half": "H2", "activeSec": 5.0, "distanceM": 21.0, "speedMps": 4.20, "sprintCount": 0, "ballCarrySec": 0.0, "openLookPct": 20.0},
                ],
            },
            {
                "selectionId": 102,
                "team": "A",
                "teamCode": "DAL",
                "jersey": "31",
                "activeFrames": 2400,
                "activeSec": 40.0,
                "distanceM": 168.2,
                "speedMps": 4.21,
                "maxSpeedMps": 7.20,
                "sprintCount": 6,
                "paintPct": 8.0,
                "threePct": 72.0,
                "cornerPct": 28.0,
                "ballCarrySec": 4.2,
                "offenseFrames": 1500,
                "openLookFrames": 675,
                "openLookPct": 45.0,
                "meanNearestDefM": 2.90,
                "byQuarter": [
                    {"quarter": "Q1", "half": "H1", "activeSec": 20.0, "distanceM": 84.0, "speedMps": 4.20, "sprintCount": 3, "ballCarrySec": 2.0, "openLookPct": 50.0},
                    {"quarter": "Q3", "half": "H2", "activeSec": 20.0, "distanceM": 84.2, "speedMps": 4.21, "sprintCount": 3, "ballCarrySec": 2.2, "openLookPct": 40.0},
                ],
            },
            {
                "selectionId": 103,
                "team": "A",
                "teamCode": "DAL",
                "jersey": "1",
                "activeFrames": 1500,
                "activeSec": 25.0,
                "distanceM": 112.0,
                "speedMps": 4.48,
                "maxSpeedMps": 7.90,
                "sprintCount": 4,
                "paintPct": 25.0,
                "threePct": 45.0,
                "cornerPct": 12.0,
                "ballCarrySec": 7.8,
                "offenseFrames": 1200,
                "openLookFrames": 360,
                "openLookPct": 30.0,
                "meanNearestDefM": 2.15,
                "byQuarter": [],
            },
            {
                "selectionId": 104,
                "team": "A",
                "teamCode": "DAL",
                "jersey": "00",
                "activeFrames": 900,
                "activeSec": 15.0,
                "distanceM": 64.5,
                "speedMps": 4.30,
                "maxSpeedMps": 7.10,
                "sprintCount": 2,
                "paintPct": 12.0,
                "threePct": 60.0,
                "cornerPct": 30.0,
                "ballCarrySec": 1.8,
                "offenseFrames": 600,
                "openLookFrames": 240,
                "openLookPct": 40.0,
                "meanNearestDefM": 2.60,
                "byQuarter": [],
            },
            {
                "selectionId": 201,
                "team": "B",
                "teamCode": "MEM",
                "jersey": "12",
                "activeFrames": 2100,
                "activeSec": 35.0,
                "distanceM": 162.0,
                "speedMps": 4.63,
                "maxSpeedMps": 8.40,
                "sprintCount": 8,
                "paintPct": 38.0,
                "threePct": 30.0,
                "cornerPct": 4.0,
                "ballCarrySec": 13.5,
                "offenseFrames": 1200,
                "openLookFrames": 300,
                "openLookPct": 25.0,
                "meanNearestDefM": 1.95,
                "byQuarter": [],
            },
            {
                "selectionId": 202,
                "team": "B",
                "teamCode": "MEM",
                "jersey": "1",
                "activeFrames": 1200,
                "activeSec": 20.0,
                "distanceM": 92.0,
                "speedMps": 4.60,
                "maxSpeedMps": 7.60,
                "sprintCount": 3,
                "paintPct": 20.0,
                "threePct": 50.0,
                "cornerPct": 15.0,
                "ballCarrySec": 5.0,
                "offenseFrames": 900,
                "openLookFrames": 180,
                "openLookPct": 20.0,
                "meanNearestDefM": 2.10,
                "byQuarter": [],
            },
            {
                "selectionId": 203,
                "team": "B",
                "teamCode": "MEM",
                "jersey": "13",
                "activeFrames": 300,
                "activeSec": 5.0,
                "distanceM": 18.0,
                "speedMps": 3.60,
                "maxSpeedMps": 5.50,
                "sprintCount": 0,
                "paintPct": 55.0,
                "threePct": 20.0,
                "cornerPct": 2.0,
                "ballCarrySec": 0.5,
                "offenseFrames": 0,
                "openLookFrames": 0,
                "openLookPct": 0.0,
                "meanNearestDefM": 1.80,
                "byQuarter": [],
            },
            {
                "selectionId": 204,
                "team": "B",
                "teamCode": "MEM",
                "jersey": "22",
                "activeFrames": 2000,
                "activeSec": 33.33,
                "distanceM": 144.0,
                "speedMps": 4.32,
                "maxSpeedMps": 7.50,
                "sprintCount": 5,
                "paintPct": 18.0,
                "threePct": 58.0,
                "cornerPct": 22.0,
                "ballCarrySec": 6.4,
                "offenseFrames": 1500,
                "openLookFrames": 525,
                "openLookPct": 35.0,
                "meanNearestDefM": 2.35,
                "byQuarter": [],
            },
        ],
        "matchups": [
            {
                "offenseSid": 102,
                "offenseTeam": "A",
                "offenseJersey": "31",
                "defenderSid": 204,
                "defenderTeam": "B",
                "defenderJersey": "22",
                "sharedFrames": 720,
                "sharedSec": 12.0,
                "meanDistM": 2.85,
                "minDistM": 0.95,
                "openLookFrames": 324,
                "openLookPct": 45.0,
                "screenCloseCount": 3,
                "paintEntryCount": 1,
                "sampleFrames": [360, 1410, 2160],
            },
            {
                "offenseSid": 201,
                "offenseTeam": "B",
                "offenseJersey": "12",
                "defenderSid": 103,
                "defenderTeam": "A",
                "defenderJersey": "1",
                "sharedFrames": 600,
                "sharedSec": 10.0,
                "meanDistM": 1.92,
                "minDistM": 0.65,
                "openLookFrames": 120,
                "openLookPct": 20.0,
                "screenCloseCount": 4,
                "paintEntryCount": 3,
                "sampleFrames": [960, 2760],
            },
            {
                "offenseSid": 101,
                "offenseTeam": "A",
                "offenseJersey": "3",
                "defenderSid": 202,
                "defenderTeam": "B",
                "defenderJersey": "1",
                "sharedFrames": 240,
                "sharedSec": 4.0,
                "meanDistM": 2.40,
                "minDistM": 0.80,
                "openLookFrames": 96,
                "openLookPct": 40.0,
                "screenCloseCount": 1,
                "paintEntryCount": 2,
                "sampleFrames": [400],
            },
        ],
    }


def _make_hou_sac_stats_index(clip_id: str = "2024-12-03-hou-vs-sac-cup") -> dict[str, Any]:
    """Build a second pre-deadline clip for cross-match comparison & era roster checks."""
    return {
        "schemaVersion": 1,
        "exportedAtUtc": "2024-12-04T04:00:00Z",
        "match": {
            "clipId": clip_id,
            "title": "HOU vs SAC Cup (2024-12-03)",
            "video": "videos/2024-12-03-hou-vs-sac-cup.mp4",
            "gameDate": "2024-12-03",
            "teamA": "HOU",
            "teamB": "SAC",
            "courtSpec": "courts/nba.json",
            "fps": 60.0,
            "totalFrames": 1800,
            "durationSec": 30.0,
            "q3StartFrame": -1,
            "quarters": [{"name": "Q1", "startFrame": 0, "endFrame": 1799}],
        },
        "quality": {
            "totalFrames": 1800,
            "trustedFrames": 1710,
            "trustedPct": 95.0,
            "liveFrames": 1600,
            "deadBallFrames": 200,
            "rawBallCovPct": 70.0,
            "resolvedBallCovPct": 88.5,
            "deadBallOverlap": 0,
            "untrustedOverlap": 0,
            "jumpsOver35m": 0,
        },
        "teams": {
            "A": {
                "code": "HOU",
                "liveFrames": 800,
                "offenseSegments": 2,
                "transitionSegments": 1,
                "secondChanceSegments": 0,
                "freeThrowSegments": 0,
                "offenseSec": 13.3,
                "meanWidthM": 10.9,
                "meanDepthM": 7.5,
                "meanAreaM2": 55.0,
                "meanSpacingM": 5.35,
                "meanCompactnessM": 4.0,
                "meanPaintCount": 1.6,
                "meanThreeCount": 2.5,
                "openLookFramePct": 36.0,
                "meanNearestDefM": 2.20,
            },
            "B": {
                "code": "SAC",
                "liveFrames": 800,
                "offenseSegments": 2,
                "transitionSegments": 0,
                "secondChanceSegments": 0,
                "freeThrowSegments": 0,
                "offenseSec": 13.3,
                "meanWidthM": 11.7,
                "meanDepthM": 8.1,
                "meanAreaM2": 60.5,
                "meanSpacingM": 5.95,
                "meanCompactnessM": 4.25,
                "meanPaintCount": 1.25,
                "meanThreeCount": 3.05,
                "openLookFramePct": 44.0,
                "meanNearestDefM": 2.60,
            },
        },
        "segments": [
            {
                "segId": 1,
                "possessionId": 1,
                "label": "P01",
                "kind": "Possession",
                "offenseTeam": "A",
                "offenseCode": "HOU",
                "half": "H1",
                "quarter": "Q1",
                "startFrame": 0,
                "endFrame": 799,
                "peakFrame": 400,
                "startSec": 0.0,
                "endSec": 13.33,
                "durationSec": 13.33,
                "trustedFrames": 760,
                "ballCovPct": 90.0,
                "widthM": 10.9,
                "depthM": 7.5,
                "areaM2": 55.0,
                "spacingM": 5.35,
                "compactnessM": 4.0,
                "paintCount": 1.6,
                "threeCount": 2.5,
                "openLookFrames": 274,
                "openLookPct": 36.0,
                "meanNearestDefM": 2.20,
                "primaryCarrierSid": 301,
                "primaryCarrierJersey": "28",
                "onCourtA": [301],
                "onCourtB": [401],
            },
            {
                "segId": 2,
                "possessionId": 2,
                "label": "P02",
                "kind": "Possession",
                "offenseTeam": "B",
                "offenseCode": "SAC",
                "half": "H1",
                "quarter": "Q1",
                "startFrame": 800,
                "endFrame": 1599,
                "peakFrame": 1200,
                "startSec": 13.33,
                "endSec": 26.67,
                "durationSec": 13.33,
                "trustedFrames": 760,
                "ballCovPct": 88.0,
                "widthM": 11.7,
                "depthM": 8.1,
                "areaM2": 60.5,
                "spacingM": 5.95,
                "compactnessM": 4.25,
                "paintCount": 1.25,
                "threeCount": 3.05,
                "openLookFrames": 334,
                "openLookPct": 44.0,
                "meanNearestDefM": 2.60,
                "primaryCarrierSid": 401,
                "primaryCarrierJersey": "5",
                "onCourtA": [301],
                "onCourtB": [401],
            },
        ],
        "players": [
            {
                "selectionId": 301,
                "team": "A",
                "teamCode": "HOU",
                "jersey": "28",
                "activeFrames": 1500,
                "activeSec": 25.0,
                "distanceM": 110.0,
                "speedMps": 4.40,
                "maxSpeedMps": 7.0,
                "sprintCount": 3,
                "paintPct": 50.0,
                "threePct": 15.0,
                "cornerPct": 2.0,
                "ballCarrySec": 9.0,
                "offenseFrames": 800,
                "openLookFrames": 240,
                "openLookPct": 30.0,
                "meanNearestDefM": 2.0,
                "byQuarter": [],
            },
            {
                "selectionId": 401,
                "team": "B",
                "teamCode": "SAC",
                "jersey": "5",
                "activeFrames": 1500,
                "activeSec": 25.0,
                "distanceM": 128.0,
                "speedMps": 5.12,
                "maxSpeedMps": 8.8,
                "sprintCount": 7,
                "paintPct": 28.0,
                "threePct": 42.0,
                "cornerPct": 8.0,
                "ballCarrySec": 11.0,
                "offenseFrames": 800,
                "openLookFrames": 360,
                "openLookPct": 45.0,
                "meanNearestDefM": 2.55,
                "byQuarter": [],
            },
        ],
        "matchups": [],
    }


def _build_temp_repo(tmp: Path) -> tuple[Path, se.StatsEngine]:
    """Create an isolated temp repo root with synthetic clips and roster cache."""
    cache_dir = tmp / "bin" / "data" / "cache"
    rosters_dir = cache_dir / "_rosters_cache"
    rosters_dir.mkdir(parents=True, exist_ok=True)
    (tmp / "bin" / "data" / "exports" / "stats_cards").mkdir(parents=True, exist_ok=True)
    (tmp / "bin" / "data" / "exports" / "stats").mkdir(parents=True, exist_ok=True)

    dal_boxscore = {
        "schema_version": 2,
        "date": "2025-04-18",
        "team": "DAL",
        "opponent": "MEM",
        "source": "espn",
        "played_only": True,
        "jerseys": ["00", "1", "3", "31"],
    }
    mem_boxscore = {
        "schema_version": 2,
        "date": "2025-04-18",
        "team": "MEM",
        "opponent": "DAL",
        "source": "espn",
        "played_only": True,
        "jerseys": ["1", "12", "13", "22"],
    }
    (rosters_dir / "2025-04-18_DAL_v2.json").write_text(
        json.dumps(dal_boxscore, indent=2), encoding="utf-8"
    )
    (rosters_dir / "2025-04-18_MEM_v2.json").write_text(
        json.dumps(mem_boxscore, indent=2), encoding="utf-8"
    )

    engine = se.StatsEngine(repo_root=tmp)
    engine.ingest_json_dict("2025-04-18-dal-vs-mem-playin", _make_dal_mem_stats_index(), write_json=True)
    engine.ingest_json_dict("2024-12-03-hou-vs-sac-cup", _make_hou_sac_stats_index(), write_json=True)
    return tmp, engine


def _raw_http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Send a raw HTTP request without URL path normalization."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        hdrs = dict(headers or {})
        if body is not None and "Content-Length" not in hdrs:
            hdrs["Content-Length"] = str(len(body))
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _http_json(
    port: int,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    """Send an HTTP JSON request and decode the JSON response."""
    body = None
    headers: dict[str, str] = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    status, hdrs, raw = _raw_http_request(port, method, path, body=body, headers=headers)
    data = json.loads(raw.decode("utf-8")) if raw else {}
    return status, hdrs, data


def _write_synthetic_mp4(
    out_path: Path,
    frame_count: int = 60,
    fps: float = 30.0,
    width: int = 160,
    height: int = 96,
) -> None:
    """Create a real playable synthetic MP4 inside an isolated temp directory."""
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open synthetic MP4: {out_path}")
    try:
        for i in range(frame_count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 7) % 256
            frame[:, :, 1] = (40 + i * 3) % 256
            frame[:, :, 2] = (120 + i * 5) % 256
            bar_x = int((i / max(1, frame_count - 1)) * (width - 16))
            frame[16:40, bar_x : bar_x + 16] = (240, 220, 60)
            writer.write(frame)
    finally:
        writer.release()


def _probe_mp4_frames(mp4_path: Path) -> tuple[int, int, int]:
    """Decode an MP4 via cv2.VideoCapture and return (decoded_frames, width, height)."""
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise AssertionError(f"cv2.VideoCapture failed to open MP4: {mp4_path}")
    try:
        decoded = 0
        w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        while True:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            decoded += 1
            h, w = frm.shape[:2]
        return decoded, w, h
    finally:
        cap.release()


def _collect_stats_no_net_files(tools_dir: Path = TOOLS_DIR) -> list[Path]:
    """Collect stats_agent.py, stats_engine.py shims and all modules under stats/agent & stats/engine."""
    files: list[Path] = [
        tools_dir / "stats_agent.py",
        tools_dir / "stats_engine.py",
    ]
    for sub in (tools_dir / "stats" / "agent", tools_dir / "stats" / "engine"):
        if sub.is_dir():
            files.extend(sorted(sub.glob("*.py")))
    return files


def assert_zero_network_imports(tc: unittest.TestCase, tools_dir: Path = TOOLS_DIR) -> None:
    """AST-verify that stats_agent/stats_engine shims and subpackages import zero network libraries."""
    files = _collect_stats_no_net_files(tools_dir)
    tc.assertGreaterEqual(len(files), 4, "Expected stats_agent/stats_engine shims and subpackages")
    for path in files:
        tc.assertTrue(path.is_file(), f"Missing audited stats file: {path}")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        bad = imported & FORBIDDEN_NETWORK_MODULES
        tc.assertEqual(bad, set(), f"Forbidden network imports in {path}: {sorted(bad)}")
