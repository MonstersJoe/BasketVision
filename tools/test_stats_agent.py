"""Unit & integration tests for ``stats_agent`` / ``tools/stats/agent/``.

Covers ``MODEL_RUNTIME_PRESETS``, ``ModelConfig`` validation & persistence,
deterministic presets over real SQLite, deferred chat zero-HTTP guarantees
(AST audit across shims + ``stats/agent`` + ``stats/engine`` and runtime guards),
CLI ``--no-llm``/``--list``/``--export`` modes, desktop context analytics,
structured SVG chart payloads, and standalone offline HTML report generation.
"""

from __future__ import annotations

import html.parser
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import stats_agent as sa
import stats_engine as se
from stats_test_fixtures import (
    _build_temp_repo,
    _make_dal_mem_stats_index,
    _make_fake_png_bytes,
    assert_zero_network_imports,
)


class TestStatsAgent(unittest.TestCase):
    """Verify StatsAgent presets, ModelConfig persistence, zero-HTTP deferred chat, and CLI."""

    def test_06_model_runtime_presets_and_config_persistence(self) -> None:
        self.assertEqual(set(sa.MODEL_RUNTIME_PRESETS.keys()), {"ollama", "lmstudio", "llamacpp"})
        rec_ids = {m["id"] for m in sa.RECOMMENDED_MODELS}
        self.assertTrue({"qwen3:4b", "qwen2.5:7b", "qwen3:8b"}.issubset(rec_ids))

        cfg = sa.ModelConfig.from_dict({
            "runtime": "lmstudio",
            "model": "qwen2.5:7b",
            "base_url": "http://127.0.0.1:1234/v1",
            "temperature": 9.9,
            "max_tool_steps": 99,
            "inference_enabled": True,
            "backend_status": "live",
        })
        self.assertEqual(cfg.runtime, "lmstudio")
        self.assertEqual(cfg.temperature, 2.0)
        self.assertEqual(cfg.max_tool_steps, 12)
        self.assertFalse(cfg.inference_enabled)
        self.assertEqual(cfg.backend_status, "deferred_ui_preview")

        with self.assertRaises(ValueError):
            sa.ModelConfig(runtime="openai_cloud")
        with self.assertRaises(ValueError):
            sa.ModelConfig(base_url="ftp://127.0.0.1:11434")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sa.save_model_ui_config(root, cfg)
            loaded = sa.load_model_ui_config(root)
            self.assertEqual(loaded.to_dict(), cfg.to_dict())

    def test_07_all_deterministic_presets_real_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            agent = sa.StatsAgent(engine)
            cid = "2025-04-18-dal-vs-mem-playin"

            preset_ids = [p["id"] for p in sa.PRESET_CATALOG]
            self.assertEqual(
                set(preset_ids),
                {
                    "match_summary",
                    "player_leaderboard",
                    "player_on_off",
                    "matchups",
                    "top_possessions",
                    "cross_match",
                    "export_csv",
                    "export_md",
                },
            )

            for pid in preset_ids:
                params = {"player": "DAL #3"} if pid == "player_on_off" else {}
                res = agent.run_preset(cid, pid, params=params)
                self.assertTrue(res["ok"], f"Preset {pid} failed")
                self.assertEqual(res["mode"], "deterministic_preset")
                self.assertEqual(res["preset_id"], pid)
                self.assertTrue(len(res["assistant_markdown"]) > 20)
                self.assertGreaterEqual(len(res["tool_trace"]), 1)
                if pid in ("export_csv", "export_md"):
                    self.assertEqual(len(res["exports"]), 1)
                    self.assertTrue(Path(res["exports"][0]["path"]).is_file())
                else:
                    self.assertGreaterEqual(len(res["tables"]), 1)

            with self.assertRaises(ValueError):
                agent.run_preset(cid, "nonexistent_preset")

    def test_08_deferred_chat_zero_external_http_calls(self) -> None:
        # 1) Static AST audit: stats_agent.py, stats_engine.py, stats/agent/*, stats/engine/*
        assert_zero_network_imports(self, TOOLS_DIR)

        # 2) Runtime guard: forbid any socket / urllib / http.client outbound attempt
        def _forbid(*args: object, **kwargs: object) -> None:
            raise AssertionError(f"External network call forbidden in deferred preview mode: {args!r}")

        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            agent = sa.StatsAgent(engine)
            cid = "2025-04-18-dal-vs-mem-playin"

            prompts = [
                "对比 #3 在场和不在场 (on/off) 空间影响",
                "谁防守 #31 最多？看看 matchup 对位数据",
                "列出跑动距离最高的球员榜单",
                "展示空位最多的关键回合 possession",
                "跨场比赛 compare across matches 对比空间",
                "导出 csv 统计表格并渲染 frame 360 证据图",
                "总结一下这场比赛",
            ]
            with mock.patch("socket.create_connection", side_effect=_forbid), \
                 mock.patch("socket.socket.connect", side_effect=_forbid), \
                 mock.patch("urllib.request.urlopen", side_effect=_forbid), \
                 mock.patch("http.client.HTTPConnection.request", side_effect=_forbid):
                for msg in prompts:
                    reply = agent.handle_chat(cid, msg)
                    self.assertTrue(reply["ok"])
                    self.assertEqual(reply["mode"], "ui_preview_deferred")
                    self.assertGreater(reply["compact_snapshot_bytes"], 50)
                    self.assertGreaterEqual(len(reply["planned_tools"]), 1)
                    self.assertGreaterEqual(len(reply["recommended_presets"]), 1)
                    self.assertFalse(reply["model_config"]["inference_enabled"])
                    self.assertEqual(reply["model_config"]["backend_status"], "deferred_ui_preview")

    def test_09_agent_cli_no_llm_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, _ = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            script = str(TOOLS_DIR / "stats_agent.py")

            p_list = subprocess.run(
                [sys.executable, script, "--repo-root", str(tmp), "--list", "--json"],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(p_list.returncode, 0, p_list.stderr)
            d_list = json.loads(p_list.stdout)
            self.assertEqual(d_list["count"], 2)

            p_sum = subprocess.run(
                [sys.executable, script, "--repo-root", str(tmp), "--clip", cid, "--no-llm", "--json"],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(p_sum.returncode, 0, p_sum.stderr)
            d_sum = json.loads(p_sum.stdout)
            self.assertTrue(d_sum["ok"])
            self.assertEqual(d_sum["preset_id"], "match_summary")

            p_onoff = subprocess.run(
                [
                    sys.executable, script, "--repo-root", str(tmp),
                    "--clip", cid, "--preset", "player_on_off", "--player", "DAL #3", "--no-llm",
                ],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(p_onoff.returncode, 0, p_onoff.stderr)
            self.assertIn("Anthony Davis", p_onoff.stdout)

            p_exp = subprocess.run(
                [
                    sys.executable, "-B", script, "--repo-root", str(tmp),
                    "--clip", cid, "--export", "csv", "--query-type", "player_stats", "--json",
                ],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(p_exp.returncode, 0, p_exp.stderr)
            d_exp = json.loads(p_exp.stdout)
            self.assertTrue(d_exp["ok"])
            self.assertTrue(Path(d_exp["path"]).is_file())

    def test_09b_agent_cli_missing_or_invalid_clip_clean_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, _ = _build_temp_repo(Path(td))
            script = str(TOOLS_DIR / "stats_agent.py")

            p_missing = subprocess.run(
                [
                    sys.executable, "-B", script, "--repo-root", str(tmp),
                    "--preset", "match_summary", "--clip", "nonexistent_clip",
                ],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(p_missing.returncode, 1)
            self.assertIn("[stats_agent] Error:", p_missing.stderr)
            self.assertNotIn("Traceback", p_missing.stderr)
            self.assertNotIn("Traceback", p_missing.stdout)

            p_invalid = subprocess.run(
                [
                    sys.executable, "-B", script, "--repo-root", str(tmp),
                    "--preset", "match_summary", "--clip", "../evil",
                ],
                capture_output=True, text=True, timeout=20, check=False,
            )
            self.assertEqual(p_invalid.returncode, 1)
            self.assertIn("[stats_agent] Error:", p_invalid.stderr)
            self.assertNotIn("Traceback", p_invalid.stderr)
            self.assertNotIn("Traceback", p_invalid.stdout)


class TestStatsAgentContextAndReports(unittest.TestCase):
    """Verify agent context analytics, pure preset SVG chart payloads, and HTML reports."""

    def test_16_desktop_analyze_context_segment_and_player(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            agent = sa.StatsAgent(engine)
            cid = "2025-04-18-dal-vs-mem-playin"

            with self.assertRaises(ValueError):
                agent.analyze_desktop_context(None, mode="segment", render_card=False)

            seg_res = agent.analyze_desktop_context(
                {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
                mode="segment",
                render_card=False,
            )
            self.assertTrue(seg_res["ok"])
            self.assertEqual(seg_res["mode"], "desktop_context_segment")
            self.assertEqual(seg_res["match_type"], "exact")
            self.assertFalse(seg_res["is_cutaway"])
            self.assertEqual(seg_res["frame_distance"], 0)
            self.assertEqual(seg_res["segment"]["label"], "P01")
            self.assertAlmostEqual(seg_res["segment"]["spacingM"], 6.0, places=2)
            self.assertAlmostEqual(seg_res["segment"]["openLookPct"], 50.0, places=1)
            self.assertAlmostEqual(seg_res["delta_vs_team_avg"]["spacingM"], 0.35, places=2)
            names_a = {p["playerName"] for p in seg_res["segment"]["onCourtAPlayers"]}
            names_b = {p["playerName"] for p in seg_res["segment"]["onCourtBPlayers"]}
            self.assertIn("Anthony Davis", names_a)
            self.assertIn("Klay Thompson", names_a)
            self.assertIn("Ja Morant", names_b)
            self.assertEqual(seg_res["citation_text"], "[P01 @ 00:06 | f=360]")
            self.assertEqual(seg_res["cards"], [])
            self.assertTrue(any(c["type"] == "team_compare_bars" for c in seg_res["charts"]))

            res_noexe = agent.analyze_desktop_context(
                {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
                mode="segment",
                render_card=True,
            )
            self.assertEqual(res_noexe["cards"], [])
            self.assertTrue(res_noexe["card_warning"])

            engine.exe_path.parent.mkdir(parents=True, exist_ok=True)
            engine.exe_path.write_bytes(b"MZ_FAKE_EXE")
            png_bytes = _make_fake_png_bytes(1600, 900)

            def _fake_card_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                out_png = Path(cmd[4])
                out_png.parent.mkdir(parents=True, exist_ok=True)
                out_png.write_bytes(png_bytes)
                return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

            with mock.patch("stats_engine.subprocess.run", side_effect=_fake_card_run):
                res_card = agent.analyze_desktop_context(
                    {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
                    mode="segment",
                    render_card=True,
                )
            self.assertEqual(len(res_card["cards"]), 1)
            self.assertEqual(res_card["cards"][0]["width"], 1600)
            self.assertEqual(res_card["cards"][0]["height"], 900)

            res_cut = agent.analyze_desktop_context(
                {"clipId": cid, "frameIndex": 30},
                mode="segment",
                render_card=False,
            )
            self.assertEqual(res_cut["match_type"], "nearest")
            self.assertTrue(res_cut["is_cutaway"])
            self.assertEqual(res_cut["frame_distance"], 30)
            self.assertEqual(res_cut["segment"]["label"], "P01")

            res_db = agent.analyze_desktop_context(
                {"clipId": cid, "frameIndex": 1680, "activeSegLabel": "S01"},
                mode="segment",
                render_card=False,
            )
            self.assertEqual(res_db["match_type"], "nearest_from_deadball")
            self.assertTrue(res_db["is_cutaway"])
            self.assertEqual(res_db["covering_deadball"]["label"], "S01")
            self.assertNotEqual(res_db["segment"]["kind"], "DeadBall")

            pl_res = agent.analyze_desktop_context(
                {"clipId": cid, "selectedSid": 101},
                mode="player",
            )
            self.assertTrue(pl_res["ok"])
            self.assertEqual(pl_res["mode"], "desktop_context_player")
            self.assertEqual(pl_res["player"]["selectionId"], 101)
            self.assertEqual(pl_res["player"]["playerName"], "Anthony Davis")
            self.assertEqual(pl_res["on_off"]["groupA"]["segmentCount"], 2)
            self.assertEqual(pl_res["on_off"]["groupB"]["segmentCount"], 1)
            self.assertGreaterEqual(len(pl_res["matchups"]), 1)
            self.assertGreaterEqual(len(pl_res["tables"]), 4)
            self.assertEqual({c["type"] for c in pl_res["charts"]}, {"on_off_diverging", "player_zone_bars"})

            pl_j = agent.analyze_desktop_context(
                {"clipId": cid, "selectedSid": -1, "selectedJersey": "31"},
                mode="player",
            )
            self.assertEqual(pl_j["player"]["selectionId"], 102)
            self.assertTrue(pl_j["on_off"]["groupB"]["empty"])

            # Fallback normalizes "#01" + selectedTeam="MEM" -> Scotty Pippen Jr. (sid 202)
            pl_01 = agent.analyze_desktop_context(
                {"clipId": cid, "selectedSid": -1, "selectedJersey": "#01", "selectedTeam": "MEM"},
                mode="player",
            )
            self.assertEqual(pl_01["player"]["selectionId"], 202)
            self.assertEqual(pl_01["player"]["teamCode"], "MEM")

            for bad_state, bad_mode in (
                ({"clipId": cid, "frameIndex": 0}, "invalid"),
                ({"clipId": cid, "frameIndex": 0}, ""),
                ({"clipId": cid, "selectedSid": -1, "selectedJersey": ""}, "player"),
                ({"clipId": cid, "selectedSid": 99999}, "player"),
                ({"clipId": "../evil", "frameIndex": 0}, "segment"),
                ({"clipId": cid, "frameIndex": True}, "segment"),
                ({"clipId": cid, "selectedSid": True}, "player"),
            ):
                with self.assertRaises(ValueError):
                    agent.analyze_desktop_context(bad_state, mode=bad_mode, render_card=False)

    def test_17_agent_svg_chart_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            agent = sa.StatsAgent(engine)
            cid = "2025-04-18-dal-vs-mem-playin"

            res_sum = agent.run_preset(cid, "match_summary")
            self.assertEqual(len(res_sum["charts"]), 1)
            ch_team = res_sum["charts"][0]
            self.assertEqual(ch_team["type"], "team_compare_bars")
            self.assertEqual(len(ch_team["metrics"]), 6)
            self.assertRegex(ch_team["seriesA"]["color"], r"^#[0-9A-Fa-f]{6}$")
            self.assertRegex(ch_team["seriesB"]["color"], r"^#[0-9A-Fa-f]{6}$")
            json.dumps(ch_team, allow_nan=False)

            res_lb = agent.run_preset(cid, "player_leaderboard")
            ch_pz = res_lb["charts"][0]
            self.assertEqual(ch_pz["type"], "player_zone_bars")
            self.assertGreaterEqual(len(ch_pz["players"]), 1)
            self.assertLessEqual(len(ch_pz["players"]), 8)
            for p in ch_pz["players"]:
                self.assertTrue(math.isfinite(p["distanceM"]))
                self.assertGreaterEqual(p["paintPct"], 0.0)
                self.assertLessEqual(p["paintPct"], 100.0)
            json.dumps(ch_pz, allow_nan=False)

            res_oo = agent.run_preset(cid, "player_on_off", params={"player": "DAL #3"})
            ch_oo = res_oo["charts"][0]
            self.assertEqual(ch_oo["type"], "on_off_diverging")
            self.assertEqual(len(ch_oo["metrics"]), 7)
            self.assertFalse(ch_oo["emptyA"])
            self.assertFalse(ch_oo["emptyB"])
            self.assertIsNotNone(ch_oo["metrics"][0]["delta"])
            json.dumps(ch_oo, allow_nan=False)

            res_oo_100 = agent.run_preset(cid, "player_on_off", params={"player": "DAL #31"})
            ch_oo_100 = res_oo_100["charts"][0]
            self.assertEqual(ch_oo_100["type"], "on_off_diverging")
            self.assertTrue(ch_oo_100["emptyB"])
            self.assertIsNone(ch_oo_100["metrics"][0]["delta"])
            json.dumps(ch_oo_100, allow_nan=False)

            res_xm = agent.run_preset(cid, "cross_match", params={"metric": "meanSpacingM"})
            ch_xm = res_xm["charts"][0]
            self.assertEqual(ch_xm["type"], "cross_match_bars")
            self.assertEqual(len(ch_xm["items"]), 4)
            self.assertEqual(ch_xm["unit"], "m")
            self.assertTrue(math.isfinite(ch_xm["mean"]))
            json.dumps(ch_xm, allow_nan=False)

    def test_19_p1_deferred_llm_zero_external_http_guard(self) -> None:
        # 1) Static AST re-verification across shims + stats/agent + stats/engine
        assert_zero_network_imports(self, TOOLS_DIR)

        # 2) Runtime network block across deferred chat + P1 context analytics + chart presets
        def _forbid(*args: object, **kwargs: object) -> None:
            raise AssertionError(f"External network call forbidden in deferred preview mode: {args!r}")

        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            agent = sa.StatsAgent(engine)
            with mock.patch("socket.create_connection", side_effect=_forbid), \
                 mock.patch("socket.socket.connect", side_effect=_forbid), \
                 mock.patch("urllib.request.urlopen", side_effect=_forbid), \
                 mock.patch("http.client.HTTPConnection.request", side_effect=_forbid):
                chat = agent.handle_chat(cid, "分析当前回合与球员 on/off 表现")
                self.assertTrue(chat["ok"])
                self.assertEqual(chat["mode"], "ui_preview_deferred")
                self.assertEqual(chat["charts"], [])
                self.assertFalse(chat["model_config"]["inference_enabled"])
                self.assertEqual(chat["model_config"]["backend_status"], "deferred_ui_preview")

                seg_ctx = agent.analyze_desktop_context(
                    {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
                    mode="segment",
                    render_card=False,
                )
                self.assertTrue(seg_ctx["ok"])
                self.assertTrue(any(c["type"] == "team_compare_bars" for c in seg_ctx["charts"]))

                pl_ctx = agent.analyze_desktop_context(
                    {"clipId": cid, "selectedSid": 101},
                    mode="player",
                )
                self.assertTrue(pl_ctx["ok"])
                self.assertEqual({c["type"] for c in pl_ctx["charts"]}, {"on_off_diverging", "player_zone_bars"})

    def test_21_agent_standalone_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, engine = _build_temp_repo(Path(td))
            agent = sa.StatsAgent(engine)
            cid = "2025-04-18-dal-vs-mem-playin"
            xss_title = 'DAL vs MEM <script>alert("xss")</script><img src=x onerror=alert(1)>'
            xss_bm = '<svg onload=alert("bm")>Key Corner 3 & "Switch"'

            idx_payload = _make_dal_mem_stats_index(clip_id=cid)
            idx_payload["match"]["title"] = xss_title
            engine.ingest_json_dict(cid, idx_payload, write_json=True)
            ann_path = tmp / "bin" / "data" / "cache" / cid / "annotations.json"
            ann_path.write_text(
                json.dumps({
                    "schemaVersion": 1,
                    "clipId": cid,
                    "updatedAtEpochMs": 1745028000500,
                    "bookmarks": [
                        {"frameIndex": 360, "timeSec": 6.0, "label": xss_bm},
                        {"frameIndex": 1410, "timeSec": 23.5, "label": "P03 Peak"},
                    ],
                    "strokes": [
                        {
                            "tool": "PassArrow",
                            "startX": 2.0, "startY": 4.0, "endX": 8.0, "endY": 6.0,
                            "startFrame": 300, "endFrame": 400, "colorTeam": "A",
                        }
                    ],
                }),
                encoding="utf-8",
            )

            engine.exe_path.parent.mkdir(parents=True, exist_ok=True)
            engine.exe_path.write_bytes(b"MZ_FAKE_EXE")
            png_bytes = _make_fake_png_bytes(1600, 900)
            import base64
            expected_b64 = base64.b64encode(png_bytes).decode("ascii")
            rendered_frames: list[int] = []

            def _fake_card_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                frame_arg = int(cmd[3])
                out_png = Path(cmd[4])
                rendered_frames.append(frame_arg)
                out_png.parent.mkdir(parents=True, exist_ok=True)
                out_png.write_bytes(png_bytes)
                return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

            with mock.patch("stats_engine.subprocess.run", side_effect=_fake_card_run):
                res = agent.export_html_report(cid, include_cards=True, max_cards=2)

            self.assertTrue(res["ok"])
            self.assertEqual(res["clipId"], cid)
            self.assertEqual(res["cardCount"], 2)
            self.assertEqual(res["cardWarnings"], [])
            self.assertEqual(res["bookmarkCount"], 2)
            self.assertEqual(rendered_frames, [360, 1410])
            self.assertTrue(res["filename"].startswith(f"report_{cid}_") and res["filename"].endswith(".html"))
            html_doc = Path(res["path"]).read_text(encoding="utf-8")

            self.assertTrue(html_doc.startswith("<!DOCTYPE html>"))
            self.assertIn("<svg ", html_doc)
            self.assertGreaterEqual(html_doc.count("<svg "), 3)
            self.assertIn(f"data:image/png;base64,{expected_b64}", html_doc)
            self.assertEqual(html_doc.count("data:image/png;base64,"), 2)
            self.assertEqual(re.findall(r"https?://", html_doc, flags=re.IGNORECASE), [])
            self.assertEqual(re.findall(r"<script\b", html_doc, flags=re.IGNORECASE), [])

            class _DomAuditParser(html.parser.HTMLParser):
                def __init__(self) -> None:
                    super().__init__()
                    self.script_tags: list[str] = []
                    self.event_attrs: list[tuple[str, str]] = []
                    self.img_srcs: list[str] = []

                def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                    t = tag.lower()
                    if t == "script":
                        self.script_tags.append(t)
                    for k, v in attrs:
                        kl = k.lower()
                        if kl.startswith("on"):
                            self.event_attrs.append((t, kl))
                        if t == "img" and kl == "src":
                            self.img_srcs.append(v or "")

            auditor = _DomAuditParser()
            auditor.feed(html_doc)
            self.assertEqual(auditor.script_tags, [], "Exported HTML must have zero <script> tags")
            self.assertEqual(auditor.event_attrs, [], f"Forbidden DOM event attrs: {auditor.event_attrs}")
            self.assertEqual(len(auditor.img_srcs), 2)
            for src_val in auditor.img_srcs:
                self.assertTrue(src_val.startswith("data:image/png;base64,"))
            self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_doc)
            self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_doc)
            self.assertIn("&lt;svg onload=alert(&quot;bm&quot;)&gt;", html_doc)
            self.assertIn("PassArrow", html_doc)

            with mock.patch.object(
                engine, "render_evidence_card", side_effect=RuntimeError("mock card error")
            ):
                res_w = agent.export_html_report(cid, include_cards=True, max_cards=2)
            self.assertEqual(res_w["cardCount"], 0)
            self.assertGreaterEqual(len(res_w["cardWarnings"]), 1)
            self.assertIn("mock card error", res_w["cardWarnings"][0])

            for bad_inc, bad_max in (
                (True, True),
                (True, False),
                (True, -1),
                (True, 9),
                (True, "2"),
                (True, 1.5),
                ("yes", 2),
                (1, 2),
            ):
                with self.assertRaises(ValueError):
                    agent.export_html_report(
                        cid,
                        include_cards=bad_inc,  # type: ignore[arg-type]
                        max_cards=bad_max,  # type: ignore[arg-type]
                    )

    def test_24_agent_real_cached_clip_html_smoke_isolated_output(self) -> None:
        """Read-only HTML report export smoke test on real cached clip into TemporaryDirectory."""
        real_root = TOOLS_DIR.parent
        dal_dir = real_root / "bin" / "data" / "cache" / "2025-04-18-dal-vs-mem-playin"
        if not (dal_dir / "stats_index.json").is_file():
            self.skipTest("Real cached 2025-04-18-dal-vs-mem-playin/stats_index.json not found on disk")

        with tempfile.TemporaryDirectory() as td:
            iso_root = Path(td) / "real_agent_smoke_out"
            real_engine = se.StatsEngine(repo_root=real_root)
            real_engine.clips_exports_dir = iso_root / "clips"
            real_engine.stats_exports_dir = iso_root / "stats"
            real_engine.cards_dir = iso_root / "cards"
            real_engine.bridge_dir = iso_root / "_agent_bridge"
            real_engine.db_path = iso_root / "_agent_bridge" / "stats_index.sqlite3"
            real_agent = sa.StatsAgent(real_engine)

            html_res = real_agent.export_html_report(
                "2025-04-18-dal-vs-mem-playin", include_cards=False, max_cards=0
            )
            self.assertTrue(html_res["ok"])
            self.assertGreater(html_res["bytes"], 10_000)
            html_path = Path(html_res["path"])
            self.assertTrue(str(html_path.resolve()).startswith(str(iso_root.resolve())))
            html_txt = html_path.read_text(encoding="utf-8")
            self.assertIn("<svg ", html_txt)
            self.assertEqual(re.findall(r"https?://", html_txt, flags=re.IGNORECASE), [])
            self.assertEqual(re.findall(r"<script\b", html_txt, flags=re.IGNORECASE), [])

    def test_25_agent_citations_and_zero_http_guard(self) -> None:
        assert_zero_network_imports(self, TOOLS_DIR)

        def _forbid(*args: object, **kwargs: object) -> None:
            raise AssertionError(f"Forbidden outbound network call: {args!r}")

        with tempfile.TemporaryDirectory() as td:
            _, engine = _build_temp_repo(Path(td))
            cid = "2025-04-18-dal-vs-mem-playin"
            agent = sa.StatsAgent(engine)

            ctx = agent.analyze_desktop_context(
                {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
                mode="segment",
                render_card=False,
            )
            self.assertGreaterEqual(len(ctx["citations"]), 1)
            self.assertEqual(ctx["citations"][0]["startFrame"], 60)
            self.assertEqual(ctx["citations"][0]["endFrame"], 659)

            with mock.patch("socket.create_connection", side_effect=_forbid), \
                 mock.patch("socket.socket.connect", side_effect=_forbid), \
                 mock.patch("urllib.request.urlopen", side_effect=_forbid), \
                 mock.patch("http.client.HTTPConnection.request", side_effect=_forbid):
                rep = agent.export_html_report(cid, include_cards=False, max_cards=0)
                self.assertTrue(rep["ok"])
                chat = agent.handle_chat(cid, "导出本场报告并总结关键回合")
                self.assertTrue(chat["ok"])
                self.assertEqual(chat["mode"], "ui_preview_deferred")
                self.assertFalse(chat["model_config"]["inference_enabled"])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    total = result.testsRun
    print(f"ALL {total}/{total} test_stats_agent TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
