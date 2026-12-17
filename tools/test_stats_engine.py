"""Unit & integration tests for ``stats_engine`` / ``tools/stats/engine/``.

Covers SQLite ingest, era-aware & ``_rosters_cache/`` enrichment, all 10
allowlisted tools, security/SQLi/traversal guards, clip annotations, possession
MP4 clip export (1:1, strided ``frames.vidx``, OpenCV fallback, real cached clip
smoke into ``TemporaryDirectory``), and CSV formula neutralization.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import stats_engine as se
from stats_test_fixtures import (
    _build_temp_repo,
    _make_dal_mem_stats_index,
    _make_fake_png_bytes,
    _probe_mp4_frames,
    _write_synthetic_mp4,
)


class TestStatsEngine(unittest.TestCase):
    """Verify StatsEngine SQLite ingest, roster enrichment, all 10 tools, and security."""

    def test_01_sqlite_ingest_indexes_and_roster_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            self.assertTrue(engine.db_path.is_file())

            with engine._db_conn(readonly=True) as conn:
                indexes = {
                    r["name"]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
                }
                self.assertGreaterEqual(len(indexes), 5, f"Expected SQLite indexes, got {indexes}")

                halves = {
                    r["seg_id"]: r["half"]
                    for r in conn.execute(
                        "SELECT seg_id, half FROM segments WHERE clip_id = ?",
                        ("2025-04-18-dal-vs-mem-playin",),
                    ).fetchall()
                }
                self.assertEqual(halves[1], "H1", "Integer half=1 must normalize to H1")
                self.assertEqual(halves[5], "H2", "Integer half=2 must normalize to H2")

                on_court_cnt = conn.execute(
                    "SELECT COUNT(*) FROM segment_on_court WHERE clip_id = ?",
                    ("2025-04-18-dal-vs-mem-playin",),
                ).fetchone()[0]
                self.assertGreater(on_court_cnt, 10)

            dal_players = engine.query_player_stats("2025-04-18-dal-vs-mem-playin", team="DAL")["players"]
            by_jersey = {p["jersey"]: p for p in dal_players}
            self.assertEqual(by_jersey["3"]["playerName"], "Anthony Davis")
            self.assertEqual(by_jersey["31"]["playerName"], "Klay Thompson")
            self.assertEqual(by_jersey["00"]["playerName"], "Max Christie")
            self.assertTrue(by_jersey["3"]["rosterVerified"])

            sac_players = engine.query_player_stats("2024-12-03-hou-vs-sac-cup", team="SAC")["players"]
            self.assertEqual(sac_players[0]["jersey"], "5")
            self.assertEqual(sac_players[0]["playerName"], "De'Aaron Fox")
            hou_players = engine.query_player_stats("2024-12-03-hou-vs-sac-cup", team="HOU")["players"]
            self.assertEqual(hou_players[0]["playerName"], "Alperen Sengun")

            snap = engine.build_compact_snapshot("2025-04-18-dal-vs-mem-playin")
            snap_bytes = json.dumps(snap, allow_nan=False).encode("utf-8")
            self.assertLess(len(snap_bytes), 4096)
            self.assertEqual(snap["clipId"], "2025-04-18-dal-vs-mem-playin")

    def test_02_tools_1_to_5_matches_summary_team_player_possessions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"

            listed = engine.call_tool("list_cached_matches", {})
            self.assertTrue(listed["ok"])
            self.assertEqual(listed["count"], 2)
            cids = {m["clipId"] for m in listed["matches"]}
            self.assertEqual(cids, {cid, "2024-12-03-hou-vs-sac-cup"})

            summary = engine.call_tool("get_match_summary", {"clip_id": cid})
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["match"]["teamA"], "DAL")
            self.assertEqual(summary["match"]["teamB"], "MEM")
            self.assertEqual(summary["counts"]["segments"], 7)
            self.assertEqual(summary["counts"]["liveSegments"], 6)
            self.assertEqual(summary["counts"]["players"], 8)
            self.assertEqual(summary["counts"]["matchups"], 3)
            self.assertAlmostEqual(summary["teams"]["A"]["meanSpacingM"], 5.65, places=2)
            self.assertGreater(len(summary["citations"]), 0)

            ts_all = engine.call_tool("query_team_stats", {"clip_id": cid})
            self.assertEqual(ts_all["source"], "teams_table")
            self.assertEqual(len(ts_all["teams"]), 2)

            ts_q3 = engine.call_tool("query_team_stats", {"clip_id": cid, "team": "DAL", "quarter": "Q3"})
            self.assertEqual(ts_q3["source"], "segments_weighted")
            self.assertEqual(len(ts_q3["teams"]), 1)
            self.assertEqual(ts_q3["teams"][0]["code"], "DAL")
            self.assertEqual(ts_q3["teams"][0]["offenseSegments"], 1)
            self.assertAlmostEqual(ts_q3["teams"][0]["meanSpacingM"], 4.8, places=2)

            ts_trans = engine.call_tool("query_team_stats", {"clip_id": cid, "segment_kind": "Transition"})
            dal_trans = [t for t in ts_trans["teams"] if t["code"] == "DAL"][0]
            self.assertEqual(dal_trans["offenseSegments"], 1)
            self.assertAlmostEqual(dal_trans["meanSpacingM"], 6.2, places=2)

            ps = engine.call_tool("query_player_stats", {"clip_id": cid, "sort_by": "distanceM", "limit": 3})
            self.assertEqual(ps["count"], 3)
            self.assertEqual(ps["players"][0]["jersey"], "31")
            self.assertEqual(len(ps["players"][0]["byQuarter"]), 2)

            ps_name = engine.call_tool("query_player_stats", {"clip_id": cid, "name_query": "Morant"})
            self.assertEqual(ps_name["count"], 1)
            self.assertEqual(ps_name["players"][0]["jersey"], "12")
            self.assertEqual(ps_name["players"][0]["teamCode"], "MEM")

            ps_carry = engine.call_tool("query_player_stats", {"clip_id": cid, "sort_by": "ballCarrySec", "limit": 1})
            self.assertEqual(ps_carry["players"][0]["jersey"], "12")

            poss = engine.call_tool(
                "query_possessions",
                {"clip_id": cid, "offense_team": "DAL", "has_open_look": True, "sort_by": "spacingM"},
            )
            self.assertTrue(poss["ok"])
            self.assertEqual(poss["count"], 3)
            self.assertEqual(poss["possessions"][0]["label"], "P03")
            self.assertEqual(poss["citations"][0]["frameIndex"], 1410)

            poss_no_open = engine.call_tool(
                "query_possessions",
                {"clip_id": cid, "has_open_look": False},
            )
            self.assertEqual(poss_no_open["count"], 1)
            self.assertEqual(poss_no_open["possessions"][0]["label"], "P05")

    def test_03_tool_6_compare_splits_and_player_on_off_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"

            sp_team = engine.compare_splits(cid, "team", "DAL", "MEM")
            self.assertTrue(sp_team["ok"])
            self.assertEqual(sp_team["groupA"]["segmentCount"], 3)
            self.assertEqual(sp_team["groupB"]["segmentCount"], 3)
            self.assertIsNotNone(sp_team["delta"]["meanSpacingM"])

            sp_half = engine.compare_splits(cid, "half", "1", "2")
            self.assertEqual(sp_half["groupA"]["segmentCount"], 3)
            self.assertEqual(sp_half["groupB"]["segmentCount"], 3)
            self.assertGreater(sp_half["delta"]["meanSpacingM"], 0.0)

            sp_q = engine.compare_splits(cid, "quarter", "Q1", "Q3")
            self.assertEqual(sp_q["groupA"]["segmentCount"], 2)
            self.assertEqual(sp_q["groupB"]["segmentCount"], 2)

            sp_kind = engine.compare_splits(cid, "segment_kind", "Possession", "Transition")
            self.assertEqual(sp_kind["groupA"]["segmentCount"], 3)
            self.assertEqual(sp_kind["groupB"]["segmentCount"], 1)

            sp_ad = engine.compare_splits(cid, "player_on_off", "DAL #3")
            self.assertEqual(sp_ad["player"]["selectionId"], 101)
            self.assertEqual(sp_ad["groupA"]["segmentCount"], 2)
            self.assertEqual(sp_ad["groupB"]["segmentCount"], 1)
            self.assertAlmostEqual(sp_ad["delta"]["meanSpacingM"], 1.267, places=2)
            self.assertFalse(sp_ad["ambiguous"])

            sp_ja_off = engine.compare_splits(cid, "player_on_off", "MEM #12", "offense")
            self.assertEqual(sp_ja_off["player"]["team"], "B")
            self.assertEqual(sp_ja_off["groupA"]["segmentCount"], 2)
            self.assertEqual(sp_ja_off["groupB"]["segmentCount"], 1)
            self.assertIsNotNone(sp_ja_off["delta"]["meanSpacingM"])

            sp_ja_def = engine.compare_splits(cid, "player_on_off", "MEM #12", "defense")
            self.assertEqual(sp_ja_def["player"]["side"], "defense")
            self.assertEqual(sp_ja_def["groupA"]["segmentCount"], 2)
            self.assertEqual(sp_ja_def["groupB"]["segmentCount"], 1)

            sp_100 = engine.compare_splits(cid, "player_on_off", "DAL #31")
            self.assertEqual(sp_100["groupA"]["segmentCount"], 3)
            self.assertEqual(sp_100["groupB"]["segmentCount"], 0)
            self.assertTrue(sp_100["groupB"]["empty"])
            self.assertIsNone(sp_100["delta"]["meanSpacingM"])
            self.assertTrue(any("0 matching segments" in n for n in sp_100["notes"]))

            sp_0 = engine.compare_splits(cid, "player_on_off", "MEM #13")
            self.assertEqual(sp_0["groupA"]["segmentCount"], 0)
            self.assertTrue(sp_0["groupA"]["empty"])
            self.assertEqual(sp_0["groupB"]["segmentCount"], 3)
            self.assertIsNone(sp_0["delta"]["meanSpacingM"])
            self.assertTrue(any("0 matching segments" in n for n in sp_0["notes"]))

            sp_amb = engine.compare_splits(cid, "player_on_off", "#1")
            self.assertTrue(sp_amb["ambiguous"])
            self.assertEqual(len(sp_amb["candidates"]), 2)
            self.assertEqual(sp_amb["player"]["teamCode"], "DAL")

            sp_disamb = engine.compare_splits(cid, "player_on_off", "MEM #1")
            self.assertFalse(sp_disamb["ambiguous"])
            self.assertEqual(sp_disamb["player"]["teamCode"], "MEM")
            self.assertEqual(sp_disamb["player"]["selectionId"], 202)

    def test_04_tools_7_to_10_matchups_cross_match_card_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"

            mu = engine.call_tool("query_matchups", {"clip_id": cid, "min_sec": 3.0})
            self.assertEqual(mu["count"], 3)
            self.assertEqual(mu["matchups"][0]["offenseJersey"], "31")
            self.assertEqual(mu["matchups"][0]["defenderJersey"], "22")
            self.assertEqual(mu["citations"][0]["matchupJerseys"], ["31", "22"])

            mu_filt = engine.call_tool("query_matchups", {"clip_id": cid, "defender_jersey": "1", "min_sec": 3.0})
            self.assertEqual(mu_filt["count"], 2)

            xm = engine.call_tool("compare_across_matches", {"metric": "meanSpacingM"})
            self.assertEqual(xm["count"], 4)
            self.assertEqual(xm["rows"][0]["code"], "SAC")
            self.assertAlmostEqual(xm["summary"]["max"], 5.95, places=2)
            self.assertAlmostEqual(xm["summary"]["min"], 5.05, places=2)

            xm_dal = engine.call_tool(
                "compare_across_matches",
                {"clip_ids": [cid], "team_code": "DAL", "metric": "openLookFramePct"},
            )
            self.assertEqual(xm_dal["count"], 1)
            self.assertAlmostEqual(xm_dal["rows"][0]["value"], 41.5, places=2)

            missing_card = engine.call_tool(
                "render_evidence_card",
                {"clip_id": cid, "frame_index": 360, "guard": True},
            )
            self.assertFalse(missing_card["ok"])
            self.assertIn("not found", missing_card["error"].lower())

            engine.exe_path.parent.mkdir(parents=True, exist_ok=True)
            engine.exe_path.write_bytes(b"MZ_FAKE_EXE")
            png_bytes = _make_fake_png_bytes(1600, 900)
            invocations: list[list[str]] = []

            def _fake_card_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                invocations.append(list(cmd))
                out_png = Path(cmd[4])
                out_png.parent.mkdir(parents=True, exist_ok=True)
                out_png.write_bytes(png_bytes)
                return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

            with mock.patch("stats_engine.subprocess.run", side_effect=_fake_card_run):
                card1 = engine.call_tool(
                    "render_evidence_card",
                    {"clip_id": cid, "frame_index": 360, "guard": True, "matchup_jerseys": ["31", "22"]},
                )
                self.assertTrue(card1["ok"])
                self.assertFalse(card1["cached"])
                self.assertEqual(card1["width"], 1600)
                self.assertEqual(card1["height"], 900)
                self.assertTrue(card1["url"].startswith("/api/card/"))
                self.assertIn("--guard", invocations[0])
                self.assertIn("--matchup", invocations[0])

                card2 = engine.call_tool(
                    "render_evidence_card",
                    {"clip_id": cid, "frame_index": 360, "guard": True, "matchup_jerseys": ["31", "22"]},
                )
                self.assertTrue(card2["ok"])
                self.assertTrue(card2["cached"])
                self.assertEqual(len(invocations), 1)

            with self.assertRaises(ValueError):
                engine.render_evidence_card(cid, -5)
            with self.assertRaises(ValueError):
                engine.render_evidence_card(cid, 10, matchup_jerseys=["31"])

            exp_csv = engine.call_tool(
                "export_stats_table",
                {"clip_id": cid, "query_type": "player_stats", "fmt": "csv"},
            )
            self.assertTrue(exp_csv["ok"])
            self.assertEqual(exp_csv["format"], "csv")
            self.assertEqual(exp_csv["rowCount"], 8)
            csv_path = Path(exp_csv["path"])
            self.assertTrue(csv_path.is_file())
            parsed_csv = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
            self.assertEqual(len(parsed_csv), 8)

            exp_md = engine.call_tool(
                "export_stats_table",
                {"clip_id": cid, "query_type": "matchups", "fmt": "md"},
            )
            self.assertTrue(exp_md["ok"])
            self.assertIn("| offenseDisplay |", Path(exp_md["path"]).read_text(encoding="utf-8"))

            exp_json = engine.call_tool(
                "export_stats_table",
                {"clip_id": None, "query_type": "cross_match", "fmt": "json"},
            )
            self.assertTrue(exp_json["ok"])
            parsed_json = json.loads(Path(exp_json["path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(parsed_json["rows"]), 4)

    def test_05_security_traversal_sqli_and_allowlists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"

            schema_names = {t["function"]["name"] for t in se.TOOL_SCHEMAS}
            self.assertEqual(len(schema_names), 10)
            expected_tools = {
                "list_cached_matches",
                "get_match_summary",
                "query_team_stats",
                "query_player_stats",
                "query_possessions",
                "compare_splits",
                "query_matchups",
                "compare_across_matches",
                "render_evidence_card",
                "export_stats_table",
            }
            self.assertEqual(schema_names, expected_tools)

            bad_clips = [
                "",
                "..",
                "../wasdal_seg",
                "..\\wasdal_seg",
                "a/b",
                "a\\b",
                ".hidden",
                "C:windows",
                "clip\x00evil",
                "wasdal' OR '1'='1",
                "wasdal; DROP TABLE matches;--",
            ]
            for bad in bad_clips:
                with self.assertRaises(ValueError, msg=f"clip_id should be rejected: {bad!r}"):
                    engine.validate_clip_id(bad)

            for bad_fn in ("../secret.png", "a/b.png", "a\\b.csv", ".env", "foo:bar.png", "x\x00.png"):
                with self.assertRaises(ValueError, msg=f"filename should be rejected: {bad_fn!r}"):
                    engine.validate_safe_filename(bad_fn)

            for bad_tool in ("execute_sql", "eval", "__import__", "drop_table", ""):
                with self.assertRaises(ValueError):
                    engine.call_tool(bad_tool, {})

            with self.assertRaises(ValueError):
                engine.query_player_stats(cid, sort_by="distance_m; DROP TABLE players;--")
            with self.assertRaises(ValueError):
                engine.query_possessions(cid, sort_by="duration_sec UNION SELECT 1")
            with self.assertRaises(ValueError):
                engine.compare_splits(cid, split_by="team; DROP TABLE segments;--")
            with self.assertRaises(ValueError):
                engine.compare_across_matches(metric="mean_spacing_m; DELETE FROM teams;--")
            with self.assertRaises(ValueError):
                engine.export_stats_table(cid, query_type="raw_sql", fmt="csv")
            with self.assertRaises(ValueError):
                engine.export_stats_table(cid, query_type="match_summary", fmt="exe")

            sqli_res = engine.query_player_stats(cid, name_query="' OR '1'='1; DROP TABLE players;--")
            self.assertEqual(sqli_res["count"], 0)
            after = engine.query_player_stats(cid)
            self.assertEqual(after["count"], 8, "SQLite players table must remain untouched after SQLi payload")


class TestStatsEngineExportsAndAnnotations(unittest.TestCase):
    """Verify engine annotations, segment lookup, MP4 clip exports, and hardening."""

    def test_15_engine_clip_annotations_and_segment_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            ann_path = tmp / "bin" / "data" / "cache" / cid / "annotations.json"

            eng_missing = engine.get_clip_annotations(cid)
            self.assertTrue(eng_missing["ok"])
            self.assertFalse(eng_missing["exists"])
            self.assertFalse(eng_missing["corrupt"])
            self.assertEqual(eng_missing["bookmarks"], [])
            self.assertEqual(eng_missing["strokes"], [])
            self.assertEqual(eng_missing["bookmarkCount"], 0)
            self.assertEqual(eng_missing["strokeCount"], 0)

            valid_payload = {
                "schemaVersion": 1,
                "clipId": cid,
                "updatedAtEpochMs": 1745028000123,
                "bookmarks": [
                    {"frameIndex": 1410, "label": 'P03  Break\n<img src=x onerror=alert("xss")>'},
                    {"frameIndex": 360, "timeSec": 6.0, "label": "P01 · 00:06"},
                    {"frameIndex": True, "timeSec": 1.0, "label": "bool-ignored"},
                    {"frameIndex": -10, "timeSec": 0.0, "label": "neg-ignored"},
                    "not-a-dict",
                ],
                "strokes": [
                    {
                        "tool": "RunArrow",
                        "startX": 4.25,
                        "startY": 7.5,
                        "endX": 9.75,
                        "endY": 11.2,
                        "startFrame": 300,
                        "endFrame": 420,
                        "colorTeam": "a",
                    },
                    {
                        "tool": "ScreenBar",
                        "startX": 6.0,
                        "startY": 5.0,
                        "endX": 6.5,
                        "endY": 5.8,
                        "startFrame": 1350,
                        "endFrame": 1450,
                        "colorTeam": "B",
                    },
                ],
            }
            ann_path.write_text(json.dumps(valid_payload, indent=2), encoding="utf-8")
            eng_valid = engine.get_clip_annotations(cid)
            self.assertTrue(eng_valid["ok"])
            self.assertTrue(eng_valid["exists"])
            self.assertFalse(eng_valid["corrupt"])
            self.assertEqual(eng_valid["schemaVersion"], 1)
            self.assertEqual(eng_valid["updatedAtEpochMs"], 1745028000123)
            self.assertEqual(eng_valid["bookmarkCount"], 2)
            self.assertEqual(eng_valid["strokeCount"], 2)
            self.assertEqual([b["frameIndex"] for b in eng_valid["bookmarks"]], [360, 1410])
            self.assertEqual(eng_valid["bookmarks"][0]["timeStr"], "00:06")
            self.assertAlmostEqual(eng_valid["bookmarks"][1]["timeSec"], 23.5, places=1)
            self.assertNotIn("\n", eng_valid["bookmarks"][1]["label"])
            self.assertEqual(eng_valid["strokes"][0]["colorTeam"], "A")

            for corrupt_content in ("{truncated-json", "", "[]"):
                ann_path.write_text(corrupt_content, encoding="utf-8")
                eng_corrupt = engine.get_clip_annotations(cid)
                self.assertTrue(eng_corrupt["ok"])
                self.assertTrue(eng_corrupt["exists"])
                self.assertTrue(eng_corrupt["corrupt"])
                self.assertEqual(eng_corrupt["bookmarks"], [])
                self.assertEqual(eng_corrupt["strokes"], [])

            with self.assertRaises(ValueError):
                engine.get_clip_annotations("../evil")

            # Segment lookup at live, cutaway, and deadball frames
            seg_exact = engine.get_segment_at_frame(cid, 360, active_seg_label="P01")
            self.assertEqual(seg_exact["matchType"], "exact")
            self.assertFalse(seg_exact["isCutaway"])
            self.assertEqual(seg_exact["segment"]["label"], "P01")

            seg_cut = engine.get_segment_at_frame(cid, 30)
            self.assertEqual(seg_cut["matchType"], "nearest")
            self.assertTrue(seg_cut["isCutaway"])
            self.assertEqual(seg_cut["frameDistance"], 30)

            seg_db = engine.get_segment_at_frame(cid, 1680, active_seg_label="S01")
            self.assertEqual(seg_db["matchType"], "nearest_from_deadball")
            self.assertTrue(seg_db["isCutaway"])
            self.assertEqual(seg_db["coveringDeadBall"]["label"], "S01")

            # Bool timeSec fallback, reversed stroke frames swapped, 4096 item cap
            ann_path.write_text(
                json.dumps({
                    "schemaVersion": 1,
                    "clipId": cid,
                    "updatedAtEpochMs": 1745028000500,
                    "bookmarks": [
                        {"frameIndex": 600, "timeSec": True, "label": "bool-time"},
                        *[{"frameIndex": i, "timeSec": i / 60.0, "label": f"b{i}"} for i in range(4120)],
                    ],
                    "strokes": [
                        {
                            "tool": "PassArrow",
                            "startX": 1.0,
                            "startY": 2.0,
                            "endX": 3.0,
                            "endY": 4.0,
                            "startFrame": 500,
                            "endFrame": 300,
                            "colorTeam": "b",
                        },
                        *[
                            {
                                "tool": "RunArrow",
                                "startX": 0.0,
                                "startY": 0.0,
                                "endX": 1.0,
                                "endY": 1.0,
                                "startFrame": 10,
                                "endFrame": 20,
                                "colorTeam": "A",
                            }
                            for _ in range(4120)
                        ],
                    ],
                }),
                encoding="utf-8",
            )
            capped = engine.get_clip_annotations(cid)
            self.assertEqual(capped["bookmarkCount"], 4096)
            self.assertEqual(capped["strokeCount"], 4096)
            bool_bm = next(b for b in capped["bookmarks"] if b["label"] == "bool-time")
            self.assertAlmostEqual(bool_bm["timeSec"], 10.0, places=1)
            self.assertEqual(capped["strokes"][0]["startFrame"], 300)
            self.assertEqual(capped["strokes"][0]["endFrame"], 500)
            self.assertEqual(capped["strokes"][0]["colorTeam"], "B")

    def test_22_engine_possession_mp4_clip_exporter_synthetic_and_strided(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, engine = _build_temp_repo(Path(td))
            cache_dir = tmp / "bin" / "data" / "cache"

            # Case A: 1:1 non-strided synthetic video
            cid_1to1 = "synth-1to1-clip"
            d_1to1 = cache_dir / cid_1to1
            d_1to1.mkdir(parents=True, exist_ok=True)
            _write_synthetic_mp4(d_1to1 / "frames.mp4", frame_count=60, fps=30.0, width=160, height=96)
            (d_1to1 / "meta.json").write_text(
                json.dumps({
                    "version": 3, "mode": "h264", "w": 160, "h": 96,
                    "fps": 30.0, "frames": 60, "videoFrames": 60,
                    "videoFpsNum": 30, "videoFpsDen": 1, "stride": 1,
                }),
                encoding="utf-8",
            )

            c1 = engine.export_possession_clip(cid_1to1, 10, 39, label="P01_Test")
            self.assertTrue(c1["ok"])
            self.assertEqual(c1["frameCount"], 30)
            self.assertAlmostEqual(c1["durationSec"], 1.0, places=2)
            self.assertEqual(c1["label"], "P01_Test")
            self.assertFalse(c1["cached"])
            out1 = Path(c1["path"])
            self.assertIn(b"ftyp", out1.read_bytes()[:32])
            self.assertEqual(_probe_mp4_frames(out1), (30, 160, 96))

            c1_hit = engine.export_possession_clip(cid_1to1, 10, 39, label="P01_Test")
            self.assertTrue(c1_hit["cached"])
            self.assertEqual(c1_hit["encoder"], "cached")
            self.assertEqual(c1_hit["bytes"], c1["bytes"])

            # Case B: Strided FrameCache v3 with frames.vidx
            cid_str = "synth-strided-vidx"
            d_str = cache_dir / cid_str
            d_str.mkdir(parents=True, exist_ok=True)
            _write_synthetic_mp4(d_str / "frames.mp4", frame_count=30, fps=30.0, width=160, height=96)
            (d_str / "meta.json").write_text(
                json.dumps({
                    "version": 3, "mode": "h264", "w": 160, "h": 96,
                    "fps": 30.0, "frames": 60, "videoFrames": 30,
                    "videoFpsNum": 30, "videoFpsDen": 1, "stride": 2,
                }),
                encoding="utf-8",
            )
            vidx_vals = [i // 2 for i in range(60)]
            (d_str / "frames.vidx").write_bytes(struct.pack(f"<{len(vidx_vals)}i", *vidx_vals))

            c2 = engine.export_possession_clip(cid_str, 10, 49, label="../<script>bad")
            self.assertEqual(c2["label"], "seg")
            self.assertEqual(c2["frameCount"], 40)
            self.assertEqual(_probe_mp4_frames(Path(c2["path"])), (40, 160, 96))

            # Case C: OpenCV fallback when FFmpeg is unavailable
            with mock.patch.object(engine, "_resolve_ffmpeg_exe", return_value=None):
                c3 = engine.export_possession_clip(cid_1to1, 0, 14, label="CvFallback")
            self.assertTrue(str(c3["encoder"]).startswith("opencv"))
            self.assertEqual(_probe_mp4_frames(Path(c3["path"]))[0], 15)

            # Case D: Validation errors -> ValueError / FileNotFoundError
            for bad_args in (
                (True, 20, "x", 120.0),
                (0, False, "x", 120.0),
                (-1, 10, "x", 120.0),
                (30, 10, "x", 120.0),
                (0, 60, "x", 120.0),
                (0, 10, "x", True),
                (0, 10, "x", 0.0),
                (0, 10, "x", 120.1),
            ):
                with self.assertRaises(ValueError):
                    engine.export_possession_clip(
                        cid_1to1,
                        bad_args[0],  # type: ignore[arg-type]
                        bad_args[1],  # type: ignore[arg-type]
                        label=bad_args[2],
                        max_sec=bad_args[3],  # type: ignore[arg-type]
                    )

            with self.assertRaises(ValueError):
                engine.export_possession_clip("../bad", 0, 5)
            with self.assertRaises(FileNotFoundError):
                engine.export_possession_clip("2025-04-18-dal-vs-mem-playin", 0, 30)

    def test_24_engine_real_cached_clip_mp4_smoke_isolated_output(self) -> None:
        """Read-only MP4 export smoke test on real cached clips writing ONLY into TemporaryDirectory."""
        real_root = TOOLS_DIR.parent
        real_cache = real_root / "bin" / "data" / "cache"
        dal_dir = real_cache / "2025-04-18-dal-vs-mem-playin"
        was_dir = real_cache / "wasdal_seg"
        if not (dal_dir / "frames.mp4").is_file() and not (was_dir / "frames.mp4").is_file():
            self.skipTest("No real cached frames.mp4 clips found on disk")

        with tempfile.TemporaryDirectory() as td:
            iso_root = Path(td) / "real_smoke_out"
            real_engine = se.StatsEngine(repo_root=real_root)
            real_engine.clips_exports_dir = iso_root / "clips"
            real_engine.stats_exports_dir = iso_root / "stats"
            real_engine.cards_dir = iso_root / "cards"
            real_engine.bridge_dir = iso_root / "_agent_bridge"
            real_engine.db_path = iso_root / "_agent_bridge" / "stats_index.sqlite3"

            if (dal_dir / "frames.mp4").is_file():
                dal_res = real_engine.export_possession_clip(
                    "2025-04-18-dal-vs-mem-playin",
                    start_frame=13500,
                    end_frame=13619,
                    label="SmokeDal",
                )
                self.assertTrue(dal_res["ok"])
                self.assertEqual(dal_res["frameCount"], 120)
                self.assertGreater(dal_res["bytes"], 2048)
                dal_out = Path(dal_res["path"])
                self.assertTrue(str(dal_out.resolve()).startswith(str(iso_root.resolve())))
                self.assertIn(b"ftyp", dal_out.read_bytes()[:32])
                dec_dal, w_dal, h_dal = _probe_mp4_frames(dal_out)
                self.assertEqual(dec_dal, 120)
                self.assertGreater(w_dal, 0)
                self.assertGreater(h_dal, 0)

            if (was_dir / "frames.mp4").is_file():
                was_res = real_engine.export_possession_clip(
                    "wasdal_seg",
                    start_frame=60,
                    end_frame=119,
                    label="SmokeWas",
                )
                self.assertTrue(was_res["ok"])
                self.assertEqual(was_res["frameCount"], 60)
                self.assertGreater(was_res["bytes"], 2048)
                was_out = Path(was_res["path"])
                self.assertTrue(str(was_out.resolve()).startswith(str(iso_root.resolve())))
                dec_was, _, _ = _probe_mp4_frames(was_out)
                self.assertEqual(dec_was, 60)

    def test_26_engine_hardening_and_csv_formula_defense(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"

            # Bool / OOB card frame_index & strict string-bool parsing
            with self.assertRaises(ValueError):
                engine.render_evidence_card(cid, True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                engine.render_evidence_card(cid, 3600)

            poss_false = engine.call_tool("query_possessions", {"clip_id": cid, "has_open_look": "false"})
            self.assertEqual(poss_false["count"], 1)
            self.assertEqual(poss_false["possessions"][0]["label"], "P05")
            with self.assertRaises(ValueError):
                engine.call_tool("query_possessions", {"clip_id": cid, "has_open_look": "maybe"})

            # Ranged citations on query_possessions & compare_splits
            poss = engine.query_possessions(cid, sort_by="durationSec", limit=5)
            for cit in poss["citations"]:
                self.assertIsInstance(cit.get("startFrame"), int)
                self.assertIsInstance(cit.get("endFrame"), int)
                self.assertLessEqual(cit["startFrame"], cit["endFrame"])
                self.assertTrue(cit.get("segLabel"))

            sp = engine.compare_splits(cid, split_by="player_on_off", filter_a="DAL #3")
            self.assertGreaterEqual(len(sp["citations"]), 1)
            self.assertIsInstance(sp["citations"][0].get("startFrame"), int)
            self.assertIsInstance(sp["citations"][0].get("endFrame"), int)

            # CSV formula neutralization
            idx_payload = _make_dal_mem_stats_index(clip_id=cid)
            idx_payload["players"][0]["teamCode"] = "=CMD|'/C calc'!A0"
            idx_payload["players"][1]["teamCode"] = " =cmd"
            idx_payload["players"][2]["teamCode"] = "\n=cmd"
            idx_payload["players"][3]["teamCode"] = "  +cmd"
            idx_payload["players"][4]["teamCode"] = " -1+cmd"
            idx_payload["players"][5]["teamCode"] = "-3.5"
            idx_payload["players"][6]["teamCode"] = " -3.5"
            engine.ingest_json_dict(cid, idx_payload, write_json=True)
            exp_inj = engine.export_stats_table(cid, query_type="player_stats", fmt="csv")
            inj_rows = list(csv.DictReader(io.StringIO(Path(exp_inj["path"]).read_text(encoding="utf-8"))))
            team_codes = {r["selectionId"]: r["teamCode"] for r in inj_rows}
            self.assertEqual(team_codes["101"], "'=CMD|'/C calc'!A0")
            self.assertEqual(team_codes["102"], "' =cmd")
            self.assertEqual(team_codes["103"], "'\n=cmd")
            self.assertEqual(team_codes["104"], "'  +cmd")
            self.assertEqual(team_codes["201"], "' -1+cmd")
            self.assertEqual(team_codes["202"], "-3.5")
            self.assertEqual(team_codes["203"], " -3.5")

    def test_27_compare_across_matches_rejects_non_list_clip_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"

            for bad_clip_ids in ("not_a_list", 123, {"a": 1}, True, [123], [None], [""], ["   "]):
                with self.assertRaises(ValueError):
                    engine.compare_across_matches(
                        clip_ids=bad_clip_ids,  # type: ignore[arg-type]
                        metric="meanSpacingM",
                    )

            with self.assertRaises(ValueError):
                engine.call_tool(
                    "compare_across_matches",
                    {"metric": "meanSpacingM", "clip_ids": "not_a_list"},
                )

            ok_res = engine.compare_across_matches(clip_ids=[cid], metric="meanSpacingM")
            self.assertTrue(ok_res["ok"])
            self.assertGreaterEqual(ok_res["count"], 1)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    total = result.testsRun
    print(f"ALL {total}/{total} test_stats_engine TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
