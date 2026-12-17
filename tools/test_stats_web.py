"""Unit & integration tests for ``stats_web`` / ``tools/stats/web/``.

Covers ``create_server(port=0)``, all REST endpoints, loopback & DNS-rebinding
``Host`` / CSRF guards, XSS/CSP/nosniff/HTML safety, path traversal 400/404,
1 MiB Content-Length 413 cap, chunked 411, concurrent non-blocking polling,
Phase 2 C++ ``AgentBridge`` IPC contract, ``node --check`` static JS checks,
HTTP 206 Range serving, and security hardening regressions.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import html.parser
import io
import json
import math
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import stats_agent as sa
import stats_web as sw
from stats_test_fixtures import (
    _build_temp_repo,
    _http_json,
    _make_dal_mem_stats_index,
    _make_fake_png_bytes,
    _make_hou_sac_stats_index,
    _probe_mp4_frames,
    _raw_http_request,
    _write_synthetic_mp4,
    assert_zero_network_imports,
)


class _WebServerTestBase(unittest.TestCase):
    """Shared isolated server lifecycle for stats_web integration suites."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp, self.engine = _build_temp_repo(Path(self._td.name))
        self.server = sw.create_server(host="127.0.0.1", port=0, repo_root=self.tmp, quiet=True)
        self.port = self.server.server_port
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)
        self._td.cleanup()


class TestStatsWeb(_WebServerTestBase):
    """Verify stats_web.py create_server(port=0), REST endpoints, security & concurrency."""

    def test_10_web_all_rest_endpoints_and_ui_shell(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"

        with self.assertRaises(ValueError):
            sw.create_server(host="0.0.0.0", port=0, repo_root=self.tmp, quiet=True)

        st, hdrs, raw = _raw_http_request(self.port, "GET", "/")
        self.assertEqual(st, 200)
        self.assertIn("text/html", hdrs.get("content-type", ""))
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        csp_hdr = hdrs.get("content-security-policy", "")
        self.assertIn("script-src 'self';", csp_hdr)
        self.assertNotIn("script-src 'self' 'unsafe-inline'", csp_hdr)
        html_doc = raw.decode("utf-8")
        self.assertIn("Ollama", html_doc)
        self.assertIn("LM Studio", html_doc)
        self.assertIn("llama.cpp", html_doc)
        self.assertIn('<script src="/static/studio.js" defer></script>', html_doc)
        self.assertNotIn("onclick=", html_doc.lower())

        st_js, hdrs_js, raw_js = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_js, 200)
        self.assertIn("application/javascript", hdrs_js.get("content-type", ""))
        self.assertIn("function esc(", raw_js.decode("utf-8"))

        st_h, _, raw_h = _raw_http_request(self.port, "HEAD", "/api/health")
        self.assertEqual(st_h, 200)
        self.assertEqual(raw_h, b"")

        st, _, health = _http_json(self.port, "GET", "/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["llmMode"], "ui_preview_deferred")
        self.assertFalse(health["inferenceEnabled"])

        st, _, matches = _http_json(self.port, "GET", "/api/matches")
        self.assertEqual(st, 200)
        self.assertEqual(matches["count"], 2)

        st, _, exp_resp = _http_json(self.port, "POST", f"/api/matches/{cid}/export", {"force": False})
        self.assertEqual(st, 200)
        self.assertTrue(exp_resp["ok"])
        self.assertEqual(exp_resp["clipId"], cid)

        for pid, params in (
            ("match_summary", {}),
            ("player_leaderboard", {"sort_by": "distanceM", "limit": 5}),
            ("player_on_off", {"player": "DAL #3"}),
            ("matchups", {"min_sec": 3.0}),
            ("top_possessions", {"limit": 5}),
            ("cross_match", {"metric": "meanSpacingM"}),
            ("export_csv", {"query_type": "player_stats"}),
            ("export_md", {"query_type": "match_summary"}),
        ):
            st, _, pres = _http_json(
                self.port,
                "POST",
                "/api/preset",
                {"clip_id": cid, "preset_id": pid, "params": params},
            )
            self.assertEqual(st, 200, f"Preset {pid} returned {st}: {pres}")
            self.assertTrue(pres["ok"])
            if pid == "export_csv":
                exp_url = pres["exports"][0]["url"]
                st_dl, hdrs_dl, dl_bytes = _raw_http_request(self.port, "GET", exp_url)
                self.assertEqual(st_dl, 200)
                self.assertIn("text/csv", hdrs_dl.get("content-type", ""))
                self.assertIn("attachment", hdrs_dl.get("content-disposition", ""))
                self.assertGreater(len(dl_bytes), 40)

        st, _, tool_ok = _http_json(
            self.port,
            "POST",
            "/api/tool",
            {"name": "query_team_stats", "arguments": {"clip_id": cid, "team": "DAL"}},
        )
        self.assertEqual(st, 200)
        self.assertTrue(tool_ok["ok"])
        self.assertEqual(tool_ok["result"]["teams"][0]["code"], "DAL")

        st_bad, _, _ = _http_json(
            self.port,
            "POST",
            "/api/tool",
            {"name": "drop_database", "arguments": {}},
        )
        self.assertEqual(st_bad, 400)

        st, _, chat = _http_json(
            self.port,
            "POST",
            "/api/chat",
            {"clip_id": cid, "message": "Compare #3 on/off impact and matchups"},
        )
        self.assertEqual(st, 200)
        self.assertTrue(chat["ok"])
        self.assertEqual(chat["mode"], "ui_preview_deferred")
        self.assertFalse(chat["model_config"]["inference_enabled"])
        self.assertGreater(chat["compact_snapshot_bytes"], 50)

        st, _, cfg_get = _http_json(self.port, "GET", "/api/model/config")
        self.assertEqual(st, 200)
        self.assertIn("ollama", cfg_get["runtimePresets"])

        st, _, cfg_post = _http_json(
            self.port,
            "POST",
            "/api/model/config",
            {
                "runtime": "llamacpp",
                "model": "qwen3:8b",
                "base_url": "http://127.0.0.1:8080/v1",
                "temperature": 0.35,
                "max_tool_steps": 6,
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(cfg_post["config"]["runtime"], "llamacpp")
        self.assertEqual(cfg_post["config"]["model"], "qwen3:8b")
        self.assertFalse(cfg_post["inferenceEnabled"])

        st_cfg_bad, _, _ = _http_json(self.port, "POST", "/api/model/config", {"runtime": "invalid_rt"})
        self.assertEqual(st_cfg_bad, 400)

        sample_png = _make_fake_png_bytes(1600, 900)
        (self.engine.cards_dir / "card_test_f100.png").write_bytes(sample_png)
        st_c, hdrs_c, raw_c = _raw_http_request(self.port, "GET", "/api/card/card_test_f100.png")
        self.assertEqual(st_c, 200)
        self.assertEqual(hdrs_c.get("content-type"), "image/png")
        self.assertEqual(raw_c, sample_png)

        st_c404, _, _ = _http_json(self.port, "GET", "/api/card/nonexistent_card_f999.png")
        self.assertEqual(st_c404, 404)

        st_e404, _, _ = _http_json(self.port, "GET", "/api/export/nonexistent_table.csv")
        self.assertEqual(st_e404, 404)

        st_u, _, _ = _http_json(self.port, "GET", "/api/does-not-exist")
        self.assertEqual(st_u, 404)

    def test_11_web_security_xss_path_traversal_and_body_cap(self) -> None:
        traversal_gets = [
            "/api/card/..%2f..%2fsecret.png",
            "/api/card/../../../Windows/win.ini",
            "/api/card/sub%5cfile.png",
            "/api/card/not_an_image.txt",
            "/api/export/..%2f..%2fsecret.csv",
            "/api/export/..%5csecret.json",
            "/api/export/malware.exe",
        ]
        for bad_path in traversal_gets:
            st, _, _ = _raw_http_request(self.port, "GET", bad_path)
            self.assertEqual(st, 400, f"Expected 400 for traversal GET {bad_path}, got {st}")

        st_exp_bad, _, _ = _raw_http_request(self.port, "POST", "/api/matches/..%2fwasdal/export", body=b"{}")
        self.assertEqual(st_exp_bad, 400)

        st_tool_bad, _, _ = _http_json(
            self.port,
            "POST",
            "/api/tool",
            {"name": "get_match_summary", "arguments": {"clip_id": "../etc/passwd"}},
        )
        self.assertEqual(st_tool_bad, 400)

        st_413, _, err_413 = _raw_http_request(
            self.port,
            "POST",
            "/api/chat",
            body=b"",
            headers={"Content-Type": "application/json", "Content-Length": str(2 * 1024 * 1024)},
        )
        self.assertEqual(st_413, 413)
        self.assertFalse(json.loads(err_413.decode("utf-8"))["ok"])

        st_400, _, _ = _raw_http_request(
            self.port,
            "POST",
            "/api/chat",
            body=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_400, 400)

        xss_str = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
        st_x, hdrs_x, data_x = _http_json(
            self.port,
            "POST",
            "/api/chat",
            {"clip_id": "2025-04-18-dal-vs-mem-playin", "message": xss_str},
        )
        self.assertEqual(st_x, 200)
        self.assertIn("application/json", hdrs_x.get("content-type", ""))
        self.assertEqual(hdrs_x.get("x-content-type-options"), "nosniff")
        self.assertTrue(data_x["ok"])

    def test_12_web_concurrent_polling_and_nonblocking_export(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"
        export_started = threading.Event()
        export_release = threading.Event()
        orig_ensure = self.server.engine.ensure_exported

        def _slow_ensure(clip_id: str, force: bool = False, timeout_sec: float = 120.0) -> dict[str, object]:
            export_started.set()
            export_release.wait(timeout=3.0)
            return orig_ensure(clip_id, force=False, timeout_sec=timeout_sec)

        with mock.patch.object(self.server.engine, "ensure_exported", side_effect=_slow_ensure):
            export_result: dict[str, object] = {}

            def _run_export() -> None:
                st, _, data = _http_json(self.port, "POST", f"/api/matches/{cid}/export", {"force": True})
                export_result["status"] = st
                export_result["data"] = data

            t_exp = threading.Thread(target=_run_export)
            t_exp.start()
            self.assertTrue(export_started.wait(timeout=3.0), "Export thread did not start")

            t0 = time.monotonic()

            def _poll_worker(idx: int) -> int:
                if idx % 3 == 0:
                    st, _, d = _http_json(self.port, "GET", "/api/desktop/state")
                    assert d["ok"]
                    return st
                if idx % 3 == 1:
                    st, _, d = _http_json(self.port, "GET", "/api/health")
                    assert d["ok"]
                    return st
                st, _, d = _http_json(
                    self.port,
                    "POST",
                    "/api/preset",
                    {"clip_id": cid, "preset_id": "match_summary"},
                )
                assert d["ok"]
                return st

            with ThreadPoolExecutor(max_workers=8) as pool:
                statuses = list(pool.map(_poll_worker, range(16)))
            poll_elapsed = time.monotonic() - t0

            export_release.set()
            t_exp.join(timeout=5.0)

            self.assertTrue(all(s == 200 for s in statuses), f"Non-200 statuses under concurrency: {statuses}")
            self.assertLess(poll_elapsed, 2.0, f"Concurrent polling stalled during export ({poll_elapsed:.2f}s)")
            self.assertEqual(export_result.get("status"), 200)


class TestPhase2IpcContract(_WebServerTestBase):
    """Verify exact JSON contract between C++ AgentBridge and Python Companion Web."""

    def test_13_ipc_state_command_and_ack_roundtrip(self) -> None:
        bridge = self.engine.bridge_dir
        bridge.mkdir(parents=True, exist_ok=True)
        state_path = bridge / "desktop_state.json"
        cmd_path = bridge / "desktop_command.json"
        ack_path = bridge / "desktop_ack.json"

        st, _, ds0 = _http_json(self.port, "GET", "/api/desktop/state")
        self.assertEqual(st, 200)
        self.assertFalse(ds0["online"])
        self.assertEqual(ds0["status"], "offline")
        self.assertIsNone(ds0["state"])

        now_ms = int(time.time() * 1000)
        cpp_state = {
            "schemaVersion": 1,
            "pid": 4242,
            "updatedAtEpochMs": now_ms,
            "clipId": "2025-04-18-dal-vs-mem-playin",
            "videoPath": "videos/2025-04-18-dal-vs-mem-playin.mp4",
            "teamA": "DAL",
            "teamB": "MEM",
            "frameIndex": 360,
            "totalFrames": 3600,
            "fps": 60.0,
            "playing": True,
            "selectedSid": 101,
            "selectedJersey": "3",
            "activeSegIndex": 0,
            "activeSegLabel": "P01",
        }
        state_path.write_text(json.dumps(cpp_state) + "\n", encoding="utf-8")

        st, _, ds_on = _http_json(self.port, "GET", "/api/desktop/state")
        self.assertEqual(st, 200)
        self.assertTrue(ds_on["online"])
        self.assertEqual(ds_on["status"], "online")
        self.assertEqual(ds_on["state"]["clipId"], "2025-04-18-dal-vs-mem-playin")
        self.assertEqual(ds_on["state"]["selectedJersey"], "3")
        self.assertEqual(ds_on["state"]["timeStr"], "00:06")

        cpp_state["updatedAtEpochMs"] = now_ms - 15000
        state_path.write_text(json.dumps(cpp_state) + "\n", encoding="utf-8")
        st, _, ds_sb = _http_json(self.port, "GET", "/api/desktop/state")
        self.assertFalse(ds_sb["online"])
        self.assertEqual(ds_sb["status"], "standby")

        cpp_state["updatedAtEpochMs"] = now_ms - 120000
        state_path.write_text(json.dumps(cpp_state) + "\n", encoding="utf-8")
        st, _, ds_off = _http_json(self.port, "GET", "/api/desktop/state")
        self.assertFalse(ds_off["online"])
        self.assertEqual(ds_off["status"], "offline")

        st, _, res_seek = _http_json(
            self.port,
            "POST",
            "/api/desktop/command",
            {
                "commandId": "cmd-verify-seek-1",
                "action": "seek",
                "clipId": "2025-04-18-dal-vs-mem-playin",
                "frameIndex": 1410,
                "selectSid": 102,
                "pause": True,
            },
        )
        self.assertEqual(st, 200)
        self.assertTrue(res_seek["ok"])
        on_disk = json.loads(cmd_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["schemaVersion"], 1)
        self.assertEqual(on_disk["commandId"], "cmd-verify-seek-1")
        self.assertEqual(on_disk["action"], "seek")
        self.assertEqual(on_disk["clipId"], "2025-04-18-dal-vs-mem-playin")
        self.assertEqual(on_disk["frameIndex"], 1410)
        self.assertEqual(on_disk["selectSid"], 102)
        self.assertTrue(on_disk["pause"])

        st, _, _ = _http_json(
            self.port, "POST", "/api/desktop/command", {"action": "select_player", "selectSid": 201}
        )
        self.assertEqual(st, 200)
        on_disk = json.loads(cmd_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["action"], "select_player")
        self.assertEqual(on_disk["selectSid"], 201)

        st, _, _ = _http_json(
            self.port,
            "POST",
            "/api/desktop/command",
            {"action": "switch_clip", "clipId": "2024-12-03-hou-vs-sac-cup"},
        )
        self.assertEqual(st, 200)
        on_disk = json.loads(cmd_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["action"], "switch_clip")
        self.assertEqual(on_disk["clipId"], "2024-12-03-hou-vs-sac-cup")

        st, _, _ = _http_json(self.port, "POST", "/api/desktop/command", {"action": "play_pause"})
        self.assertEqual(st, 200)
        on_disk = json.loads(cmd_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["action"], "play_pause")

        for bad_cmd in (
            {"action": "exec_shell"},
            {"action": "seek"},
            {"action": "seek", "frameIndex": -1},
            {"action": "select_player"},
            {"action": "switch_clip"},
            {"action": "switch_clip", "clipId": "../evil"},
        ):
            st_b, _, _ = _http_json(self.port, "POST", "/api/desktop/command", bad_cmd)
            self.assertEqual(st_b, 400, f"Expected 400 for bad desktop command {bad_cmd!r}")

        cpp_ack = {
            "schemaVersion": 1,
            "commandId": "cmd-verify-seek-1",
            "ok": True,
            "message": "Seeked to frame 1410",
            "handledAtEpochMs": now_ms,
        }
        ack_path.write_text(json.dumps(cpp_ack) + "\n", encoding="utf-8")
        st, _, ds_ack = _http_json(self.port, "GET", "/api/desktop/state")
        self.assertEqual(st, 200)
        self.assertEqual(ds_ack["ack"]["commandId"], "cmd-verify-seek-1")
        self.assertTrue(ds_ack["ack"]["ok"])
        self.assertEqual(ds_ack["ack"]["message"], "Seeked to frame 1410")

    def test_14_review_optimization_regressions(self) -> None:
        """Verify Wave 1 code-review hardening fixes across engine, agent, and web server."""
        cid = "2025-04-18-dal-vs-mem-playin"

        with self.assertRaises(ValueError):
            self.engine.render_evidence_card(cid, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.engine.render_evidence_card(cid, 3600)

        st_b, _, _ = _http_json(
            self.port,
            "POST",
            "/api/tool",
            {"name": "render_evidence_card", "arguments": {"clip_id": cid, "frame_index": True}},
        )
        self.assertEqual(st_b, 400)
        st_oor, _, _ = _http_json(
            self.port,
            "POST",
            "/api/tool",
            {"name": "render_evidence_card", "arguments": {"clip_id": cid, "frame_index": 99999}},
        )
        self.assertEqual(st_oor, 400)

        poss_false = self.engine.call_tool(
            "query_possessions", {"clip_id": cid, "has_open_look": "false"}
        )
        self.assertEqual(poss_false["count"], 1)
        self.assertEqual(poss_false["possessions"][0]["label"], "P05")
        with self.assertRaises(ValueError):
            self.engine.call_tool("query_possessions", {"clip_id": cid, "has_open_look": "maybe"})

        sp_nospace = self.engine.compare_splits(cid, "player_on_off", "DAL#3")
        self.assertEqual(sp_nospace["player"]["selectionId"], 101)
        sp_sid = self.engine.compare_splits(cid, "player_on_off", "sid:202")
        self.assertEqual(sp_sid["player"]["selectionId"], 202)
        self.assertEqual(sp_sid["player"]["teamCode"], "MEM")
        self.assertFalse(sp_sid["ambiguous"])

        for bad_cfg in (
            {"temperature": 5.5},
            {"base_url": "ftp://127.0.0.1:11434/v1"},
            {"runtime": "unsupported_runtime"},
            {"max_tool_steps": 99},
        ):
            st_c, _, _ = _http_json(
                self.port,
                "POST",
                "/api/chat",
                {"clip_id": cid, "message": "summary", "model_config": bad_cfg},
            )
            self.assertEqual(st_c, 400, f"Expected 400 for invalid chat model_config {bad_cfg!r}")

        st_411, _, _ = _raw_http_request(
            self.port,
            "POST",
            "/api/chat",
            body=None,
            headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
        )
        self.assertEqual(st_411, 411)

        st_js, _, raw_js = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_js, 200)
        js_txt = raw_js.decode("utf-8")
        self.assertIn('"sid:"', js_txt)
        self.assertIn('action: "select_player", selectSid: sid', js_txt)
        self.assertIn("if (clipId) cmd.clipId = clipId;", js_txt)

        st_ml, _, chat_ml = _http_json(
            self.port,
            "POST",
            "/api/chat",
            {"clip_id": cid, "message": "Line one\nLine two\nLine three"},
        )
        self.assertEqual(st_ml, 200)
        self.assertIn("Line one Line two Line three", chat_ml["assistant_markdown"])

        # PY-5: compare_across_matches rejects non-list / non-string clip_ids with HTTP 400
        for bad_cids in ("not_a_list", 123, {"a": 1}, [123], [None], [""]):
            st_bad_cids, _, body_bad_cids = _http_json(
                self.port,
                "POST",
                "/api/tool",
                {
                    "name": "compare_across_matches",
                    "arguments": {"metric": "meanSpacingM", "clip_ids": bad_cids},
                },
            )
            self.assertEqual(st_bad_cids, 400, f"Expected 400 for clip_ids={bad_cids!r}, got {st_bad_cids}")
            self.assertFalse(body_bad_cids.get("ok"))

        st_ok_cids, _, body_ok_cids = _http_json(
            self.port,
            "POST",
            "/api/tool",
            {
                "name": "compare_across_matches",
                "arguments": {"metric": "meanSpacingM", "clip_ids": [cid]},
            },
        )
        self.assertEqual(st_ok_cids, 200)
        self.assertTrue(body_ok_cids.get("ok"))


class TestStatsWebExportsAndSecurity(_WebServerTestBase):
    """Verify web endpoints for UX P1/P2 exports, HTTP 206, JS syntax, and security audit."""

    def test_15_clip_annotations_engine_and_rest_api(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"
        ann_path = self.tmp / "bin" / "data" / "cache" / cid / "annotations.json"

        eng_missing = self.engine.get_clip_annotations(cid)
        self.assertTrue(eng_missing["ok"])
        self.assertFalse(eng_missing["exists"])
        self.assertFalse(eng_missing["corrupt"])
        self.assertEqual(eng_missing["bookmarks"], [])
        self.assertEqual(eng_missing["strokes"], [])
        self.assertEqual(eng_missing["bookmarkCount"], 0)
        self.assertEqual(eng_missing["strokeCount"], 0)

        st_h, _, raw_h = _raw_http_request(self.port, "HEAD", f"/api/matches/{cid}/annotations")
        self.assertEqual(st_h, 200)
        self.assertEqual(raw_h, b"")

        st, hdrs, api_missing = _http_json(self.port, "GET", f"/api/matches/{cid}/annotations")
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        self.assertFalse(api_missing["exists"])
        self.assertEqual(api_missing["bookmarkCount"], 0)

        xss_lbl = 'P03  Break\n<img src=x onerror=alert("xss")>'
        valid_payload = {
            "schemaVersion": 1,
            "clipId": cid,
            "updatedAtEpochMs": 1745028000123,
            "bookmarks": [
                {"frameIndex": 1410, "label": xss_lbl},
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

        st_v, hdrs_v, api_valid = _http_json(self.port, "GET", f"/api/matches/{cid}/annotations")
        self.assertEqual(st_v, 200)
        self.assertIn("application/json", hdrs_v.get("content-type", ""))
        self.assertEqual(hdrs_v.get("x-content-type-options"), "nosniff")
        self.assertTrue(api_valid["ok"])
        self.assertTrue(api_valid["exists"])
        self.assertFalse(api_valid["corrupt"])
        self.assertEqual(api_valid["schemaVersion"], 1)
        self.assertEqual(api_valid["updatedAtEpochMs"], 1745028000123)
        self.assertEqual(api_valid["bookmarkCount"], 2)
        self.assertEqual(api_valid["strokeCount"], 2)
        bms = api_valid["bookmarks"]
        self.assertEqual([b["frameIndex"] for b in bms], [360, 1410])
        self.assertEqual(bms[0]["timeStr"], "00:06")
        self.assertAlmostEqual(bms[1]["timeSec"], 23.5, places=1)
        self.assertEqual(bms[1]["timeStr"], "00:24")
        self.assertNotIn("\n", bms[1]["label"])
        self.assertEqual(api_valid["strokes"][0]["tool"], "RunArrow")
        self.assertEqual(api_valid["strokes"][0]["colorTeam"], "A")
        self.assertEqual(api_valid["strokes"][1]["tool"], "ScreenBar")

        for corrupt_content in ("{truncated-json", "", "[]"):
            ann_path.write_text(corrupt_content, encoding="utf-8")
            st_c, _, api_c = _http_json(self.port, "GET", f"/api/matches/{cid}/annotations")
            self.assertEqual(st_c, 200, f"Corrupt annotations ({corrupt_content!r}) must return 200 gracefully")
            self.assertTrue(api_c["ok"])
            self.assertTrue(api_c["exists"])
            self.assertTrue(api_c["corrupt"])
            self.assertEqual(api_c["bookmarks"], [])
            self.assertEqual(api_c["strokes"], [])

        with self.assertRaises(ValueError):
            self.engine.get_clip_annotations("../evil")
        for bad_url in (
            "/api/matches/..%2fevil/annotations",
            "/api/matches/..%5cevil/annotations",
            "/api/matches/.hidden/annotations",
            "/api/matches/a%2fb/annotations",
        ):
            st_b, _, _ = _raw_http_request(self.port, "GET", bad_url)
            self.assertEqual(st_b, 400, f"Expected 400 for traversal annotations GET {bad_url}, got {st_b}")

    def test_16_desktop_analyze_context_segment_and_player(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"

        st_off, _, err_off = _http_json(
            self.port, "POST", "/api/desktop/analyze-context", {"mode": "segment", "render_card": False}
        )
        self.assertEqual(st_off, 400)
        self.assertFalse(err_off["ok"])

        st_seg, _, seg_res = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "segment",
                "render_card": False,
                "desktop_state": {
                    "clipId": cid,
                    "frameIndex": 360,
                    "activeSegLabel": "P01",
                },
            },
        )
        self.assertEqual(st_seg, 200, seg_res)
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

        st_noexe, _, res_noexe = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "segment",
                "render_card": True,
                "desktop_state": {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
            },
        )
        self.assertEqual(st_noexe, 200)
        self.assertEqual(res_noexe["cards"], [])
        self.assertTrue(res_noexe["card_warning"])

        self.server.engine.exe_path.parent.mkdir(parents=True, exist_ok=True)
        self.server.engine.exe_path.write_bytes(b"MZ_FAKE_EXE")
        png_bytes = _make_fake_png_bytes(1600, 900)

        def _fake_card_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            out_png = Path(cmd[4])
            out_png.parent.mkdir(parents=True, exist_ok=True)
            out_png.write_bytes(png_bytes)
            return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

        with mock.patch("stats_engine.subprocess.run", side_effect=_fake_card_run):
            st_card, _, res_card = _http_json(
                self.port,
                "POST",
                "/api/desktop/analyze-context",
                {
                    "mode": "segment",
                    "render_card": True,
                    "desktop_state": {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
                },
            )
        self.assertEqual(st_card, 200)
        self.assertEqual(len(res_card["cards"]), 1)
        self.assertEqual(res_card["cards"][0]["width"], 1600)
        self.assertEqual(res_card["cards"][0]["height"], 900)
        st_img, hdrs_img, img_raw = _raw_http_request(self.port, "GET", res_card["cards"][0]["url"])
        self.assertEqual(st_img, 200)
        self.assertEqual(hdrs_img.get("content-type"), "image/png")
        self.assertEqual(img_raw, png_bytes)

        st_cut, _, res_cut = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "segment",
                "render_card": False,
                "desktop_state": {"clipId": cid, "frameIndex": 30},
            },
        )
        self.assertEqual(st_cut, 200)
        self.assertEqual(res_cut["match_type"], "nearest")
        self.assertTrue(res_cut["is_cutaway"])
        self.assertEqual(res_cut["frame_distance"], 30)
        self.assertEqual(res_cut["segment"]["label"], "P01")

        st_db, _, res_db = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "segment",
                "render_card": False,
                "desktop_state": {"clipId": cid, "frameIndex": 1680, "activeSegLabel": "S01"},
            },
        )
        self.assertEqual(st_db, 200)
        self.assertEqual(res_db["match_type"], "nearest_from_deadball")
        self.assertTrue(res_db["is_cutaway"])
        self.assertEqual(res_db["covering_deadball"]["label"], "S01")
        self.assertNotEqual(res_db["segment"]["kind"], "DeadBall")

        self.server.engine.bridge_dir.mkdir(parents=True, exist_ok=True)
        (self.server.engine.bridge_dir / "desktop_state.json").write_text(
            json.dumps({
                "schemaVersion": 1,
                "pid": 4242,
                "updatedAtEpochMs": int(time.time() * 1000),
                "clipId": cid,
                "frameIndex": 360,
                "totalFrames": 3600,
                "fps": 60.0,
                "playing": False,
                "selectedSid": 101,
                "selectedJersey": "3",
                "activeSegIndex": 0,
                "activeSegLabel": "P01",
            }),
            encoding="utf-8",
        )
        st_live_seg, _, live_seg = _http_json(
            self.port, "POST", "/api/desktop/analyze-context", {"mode": "segment", "render_card": False}
        )
        self.assertEqual(st_live_seg, 200)
        self.assertEqual(live_seg["segment"]["label"], "P01")

        st_pl, _, pl_res = _http_json(
            self.port, "POST", "/api/desktop/analyze-context", {"mode": "player"}
        )
        self.assertEqual(st_pl, 200, pl_res)
        self.assertTrue(pl_res["ok"])
        self.assertEqual(pl_res["mode"], "desktop_context_player")
        self.assertEqual(pl_res["player"]["selectionId"], 101)
        self.assertEqual(pl_res["player"]["playerName"], "Anthony Davis")
        self.assertEqual(pl_res["on_off"]["groupA"]["segmentCount"], 2)
        self.assertEqual(pl_res["on_off"]["groupB"]["segmentCount"], 1)
        self.assertGreaterEqual(len(pl_res["matchups"]), 1)
        self.assertGreaterEqual(len(pl_res["tables"]), 4)
        chart_types = {c["type"] for c in pl_res["charts"]}
        self.assertEqual(chart_types, {"on_off_diverging", "player_zone_bars"})
        self.assertGreaterEqual(len(pl_res["citations"]), 1)

        st_j, _, pl_j = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "player",
                "desktop_state": {"clipId": cid, "selectedSid": -1, "selectedJersey": "31"},
            },
        )
        self.assertEqual(st_j, 200)
        self.assertEqual(pl_j["player"]["selectionId"], 102)
        self.assertTrue(pl_j["on_off"]["groupB"]["empty"])

        bad_payloads = [
            {"mode": "invalid"},
            {"mode": ""},
            {"mode": "player", "desktop_state": {"clipId": cid, "selectedSid": -1, "selectedJersey": ""}},
            {"mode": "player", "desktop_state": {"clipId": cid, "selectedSid": 99999}},
            {"mode": "segment", "desktop_state": {"clipId": "../evil", "frameIndex": 0}},
            {"mode": "segment", "desktop_state": {"clipId": cid, "frameIndex": True}},
            {"mode": "player", "desktop_state": {"clipId": cid, "selectedSid": True}},
            {"mode": "segment", "render_card": "maybe", "desktop_state": {"clipId": cid, "frameIndex": 0}},
        ]
        for payload in bad_payloads:
            st_bad, _, err_bad = _http_json(self.port, "POST", "/api/desktop/analyze-context", payload)
            self.assertEqual(st_bad, 400, f"Expected 400 for {payload!r}, got {st_bad}: {err_bad}")

    def test_17_svg_chart_payloads_and_xss_safe_html_js(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"

        st, _, res_sum = _http_json(self.port, "POST", "/api/preset", {"clip_id": cid, "preset_id": "match_summary"})
        self.assertEqual(st, 200)
        self.assertEqual(len(res_sum["charts"]), 1)
        ch_team = res_sum["charts"][0]
        self.assertEqual(ch_team["type"], "team_compare_bars")
        self.assertEqual(len(ch_team["metrics"]), 6)
        self.assertRegex(ch_team["seriesA"]["color"], r"^#[0-9A-Fa-f]{6}$")
        self.assertRegex(ch_team["seriesB"]["color"], r"^#[0-9A-Fa-f]{6}$")
        json.dumps(ch_team, allow_nan=False)

        st, _, res_lb = _http_json(self.port, "POST", "/api/preset", {"clip_id": cid, "preset_id": "player_leaderboard"})
        self.assertEqual(st, 200)
        ch_pz = res_lb["charts"][0]
        self.assertEqual(ch_pz["type"], "player_zone_bars")
        self.assertGreaterEqual(len(ch_pz["players"]), 1)
        self.assertLessEqual(len(ch_pz["players"]), 8)
        for p in ch_pz["players"]:
            self.assertTrue(math.isfinite(p["distanceM"]))
            self.assertGreaterEqual(p["paintPct"], 0.0)
            self.assertLessEqual(p["paintPct"], 100.0)
        json.dumps(ch_pz, allow_nan=False)

        st, _, res_oo = _http_json(
            self.port,
            "POST",
            "/api/preset",
            {"clip_id": cid, "preset_id": "player_on_off", "params": {"player": "DAL #3"}},
        )
        self.assertEqual(st, 200)
        ch_oo = res_oo["charts"][0]
        self.assertEqual(ch_oo["type"], "on_off_diverging")
        self.assertEqual(len(ch_oo["metrics"]), 7)
        self.assertFalse(ch_oo["emptyA"])
        self.assertFalse(ch_oo["emptyB"])
        self.assertIsNotNone(ch_oo["metrics"][0]["delta"])
        json.dumps(ch_oo, allow_nan=False)

        st, _, res_oo_100 = _http_json(
            self.port,
            "POST",
            "/api/preset",
            {"clip_id": cid, "preset_id": "player_on_off", "params": {"player": "DAL #31"}},
        )
        self.assertEqual(st, 200)
        ch_oo_100 = res_oo_100["charts"][0]
        self.assertEqual(ch_oo_100["type"], "on_off_diverging")
        self.assertTrue(ch_oo_100["emptyB"])
        self.assertIsNone(ch_oo_100["metrics"][0]["delta"])
        json.dumps(ch_oo_100, allow_nan=False)

        st, _, res_xm = _http_json(
            self.port,
            "POST",
            "/api/preset",
            {"clip_id": cid, "preset_id": "cross_match", "params": {"metric": "meanSpacingM"}},
        )
        self.assertEqual(st, 200)
        ch_xm = res_xm["charts"][0]
        self.assertEqual(ch_xm["type"], "cross_match_bars")
        self.assertEqual(len(ch_xm["items"]), 4)
        self.assertEqual(ch_xm["unit"], "m")
        self.assertTrue(math.isfinite(ch_xm["mean"]))
        json.dumps(ch_xm, allow_nan=False)

        st_html, hdrs_html, raw_html = _raw_http_request(self.port, "GET", "/")
        self.assertEqual(st_html, 200)
        self.assertIn("content-security-policy", hdrs_html)
        self.assertEqual(hdrs_html.get("x-content-type-options"), "nosniff")
        html_doc = raw_html.decode("utf-8")

        inline_handlers = re.findall(
            r"\bon(?:click|input|change|error|load|submit|mouseover|focus)\s*=",
            html_doc,
            flags=re.IGNORECASE,
        )
        self.assertEqual(inline_handlers, [], f"Forbidden inline event handlers in HTML: {inline_handlers}")
        cdn_refs = re.findall(
            r"<(?:script[^>]+src|link[^>]+href)\s*=\s*['\"]https?://",
            html_doc,
            flags=re.IGNORECASE,
        )
        self.assertEqual(cdn_refs, [], f"Forbidden external CDN links in HTML: {cdn_refs}")

        for required_html_token in (
            "/static/studio.js",
            "bookmarksCard",
            "matchSearchInput",
            "btnAnalyzeContextSegment",
            "btnAnalyzeContextPlayer",
            "btnExportMissing",
        ):
            self.assertIn(required_html_token, html_doc, f"Missing expected P1 HTML symbol: {required_html_token}")

        st_js, hdrs_js, raw_js = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_js, 200)
        self.assertIn("application/javascript", hdrs_js.get("content-type", ""))
        self.assertEqual(hdrs_js.get("x-content-type-options"), "nosniff")
        js_doc = raw_js.decode("utf-8")
        for required_js_token in (
            "function esc(",
            "function safeHexColor(",
            "function safeCoord(",
            "function renderTeamCompareSvg(",
            "function renderPlayerZoneSvg(",
            "function renderOnOffDivergingSvg(",
            "function renderCrossMatchSvg(",
            "sortable-th",
            "table-filter-input",
        ):
            self.assertIn(required_js_token, js_doc, f"Missing expected P1 JS symbol: {required_js_token}")

        inline_script_bodies = [
            body.strip()
            for body in re.findall(r"<script[^>]*>(.*?)</script>", html_doc, flags=re.DOTALL | re.IGNORECASE)
            if body.strip()
        ]
        self.assertEqual(inline_script_bodies, [], "companion_index.html must not contain inline <script> blocks")
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required to run `node --check` on studio.js")
        studio_js_path = TOOLS_DIR / "stats" / "web" / "static" / "studio.js"
        self.assertTrue(studio_js_path.is_file(), f"Missing static JS asset: {studio_js_path}")
        self.assertEqual(raw_js, studio_js_path.read_bytes())
        proc = subprocess.run(
            [node_bin, "--check", str(studio_js_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"`node --check` failed on studio.js:\n{proc.stderr}")

        st_x, hdrs_x, res_x = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "segment",
                "render_card": False,
                "desktop_state": {
                    "clipId": cid,
                    "frameIndex": 360,
                    "activeSegLabel": '<script>alert("xss")</script>',
                },
            },
        )
        self.assertEqual(st_x, 200)
        self.assertIn("application/json", hdrs_x.get("content-type", ""))
        self.assertEqual(hdrs_x.get("x-content-type-options"), "nosniff")
        self.assertTrue(res_x["ok"])

    def test_18_batch_export_missing_and_nonblocking_concurrency(self) -> None:
        cache_dir = self.tmp / "bin" / "data" / "cache"

        cid_missing = "2025-05-01-bos-vs-nyk-missing"
        d_missing = cache_dir / cid_missing
        d_missing.mkdir(parents=True, exist_ok=True)
        (d_missing / "meta.json").write_text(json.dumps({"fps": 60.0, "totalFrames": 600}), encoding="utf-8")
        (d_missing / "tracks.json").write_text("[]", encoding="utf-8")

        cid_notracks = "2025-05-02-okc-vs-den-notracks"
        d_notracks = cache_dir / cid_notracks
        d_notracks.mkdir(parents=True, exist_ok=True)
        (d_notracks / "meta.json").write_text(json.dumps({"fps": 60.0, "totalFrames": 600}), encoding="utf-8")

        cid_fail = "2025-05-03-lal-vs-gsw-fail"
        d_fail = cache_dir / cid_fail
        d_fail.mkdir(parents=True, exist_ok=True)
        (d_fail / "meta.json").write_text(json.dumps({"fps": 60.0, "totalFrames": 600}), encoding="utf-8")
        (d_fail / "tracks.json").write_text("[]", encoding="utf-8")

        batch_started = threading.Event()
        batch_release = threading.Event()
        orig_ensure = self.server.engine.ensure_exported

        def _mock_ensure(clip_id: str, force: bool = False, timeout_sec: float = 120.0) -> dict[str, object]:
            if clip_id == cid_missing:
                batch_started.set()
                batch_release.wait(timeout=3.0)
                self.server.engine.ingest_json_dict(
                    cid_missing,
                    _make_hou_sac_stats_index(clip_id=cid_missing),
                    write_json=True,
                )
                return {"ok": True, "clipId": cid_missing, "exported": True, "status": "exported", "bytes": 2048, "elapsedSec": 0.05}
            if clip_id == cid_fail:
                raise RuntimeError("Simulated exporter failure")
            return orig_ensure(clip_id, force=force, timeout_sec=timeout_sec)

        with mock.patch.object(self.server.engine, "ensure_exported", side_effect=_mock_ensure):
            batch_result: dict[str, object] = {}

            def _run_batch() -> None:
                st, _, data = _http_json(self.port, "POST", "/api/matches/export-missing", {"includeStale": True})
                batch_result["status"] = st
                batch_result["data"] = data

            t_batch = threading.Thread(target=_run_batch)
            t_batch.start()
            self.assertTrue(batch_started.wait(timeout=3.0), "Batch export did not begin")

            t0 = time.monotonic()

            def _poll(idx: int) -> int:
                path = "/api/desktop/state" if idx % 2 == 0 else "/api/health"
                st_p, _, d_p = _http_json(self.port, "GET", path)
                assert d_p["ok"]
                return st_p

            with ThreadPoolExecutor(max_workers=8) as pool:
                poll_statuses = list(pool.map(_poll, range(16)))
            poll_elapsed = time.monotonic() - t0

            batch_release.set()
            t_batch.join(timeout=5.0)

        self.assertTrue(all(s == 200 for s in poll_statuses), f"Polling failed during batch export: {poll_statuses}")
        self.assertLess(poll_elapsed, 2.0, f"Concurrent polling stalled during batch export ({poll_elapsed:.2f}s)")
        self.assertEqual(batch_result.get("status"), 200)
        bdata = batch_result["data"]
        assert isinstance(bdata, dict)
        self.assertTrue(bdata["ok"])
        self.assertEqual(bdata["exportedCount"], 1)
        self.assertEqual(bdata["exported"][0]["clipId"], cid_missing)
        self.assertEqual(bdata["failedCount"], 1)
        self.assertEqual(bdata["failed"][0]["clipId"], cid_fail)
        self.assertEqual(bdata["skippedCount"], 2)
        skip_map = {s["clipId"]: s["reason"] for s in bdata["skipped"]}
        self.assertEqual(skip_map.get("2025-04-18-dal-vs-mem-playin"), "already_fresh")
        self.assertEqual(skip_map.get("2024-12-03-hou-vs-sac-cup"), "already_fresh")
        all_touched = {e["clipId"] for e in bdata["exported"]} | {f["clipId"] for f in bdata["failed"]}
        self.assertNotIn(cid_notracks, all_touched)
        self.assertIsInstance(bdata.get("matches"), list)

        for bad_body in (
            {"timeoutSec": 0},
            {"timeoutSec": -10},
            {"timeoutSec": 9999},
            {"timeoutSec": "abc"},
            {"includeStale": "maybe"},
        ):
            st_b, _, _ = _http_json(self.port, "POST", "/api/matches/export-missing", bad_body)
            self.assertEqual(st_b, 400, f"Expected 400 for export-missing payload {bad_body!r}, got {st_b}")

    def test_20_ux_p1_review_hardening_regressions(self) -> None:
        """Verify UX P1 Wave 1 code-review hardening fixes across engine, agent, and web server."""
        cid = "2025-04-18-dal-vs-mem-playin"

        self.server.engine.bridge_dir.mkdir(parents=True, exist_ok=True)
        state_file = self.server.engine.bridge_dir / "desktop_state.json"
        now_ms = int(time.time() * 1000)
        base_state = {
            "schemaVersion": 1,
            "pid": 4242,
            "clipId": cid,
            "frameIndex": 360,
            "totalFrames": 3600,
            "fps": 60.0,
            "playing": False,
            "selectedSid": 101,
            "selectedJersey": "3",
            "activeSegIndex": 0,
            "activeSegLabel": "P01",
        }
        state_file.write_text(
            json.dumps({**base_state, "updatedAtEpochMs": now_ms - 120_000}), encoding="utf-8"
        )
        st_stale, _, _ = _http_json(
            self.port, "POST", "/api/desktop/analyze-context", {"mode": "segment", "render_card": False}
        )
        self.assertEqual(st_stale, 400)

        state_file.write_text(
            json.dumps({**base_state, "updatedAtEpochMs": now_ms - 15_000}), encoding="utf-8"
        )
        st_standby, _, d_standby = _http_json(
            self.port, "POST", "/api/desktop/analyze-context", {"mode": "segment", "render_card": False}
        )
        self.assertEqual(st_standby, 200)
        self.assertEqual(d_standby["segment"]["label"], "P01")

        st_bm, _, _ = _http_json(self.port, "POST", "/api/matches/export-missing", {"timeoutSec": True})
        self.assertEqual(st_bm, 400)
        st_bs, _, _ = _http_json(
            self.port, "POST", f"/api/matches/{cid}/export", {"force": False, "timeoutSec": True}
        )
        self.assertEqual(st_bs, 400)

        ann_path = self.tmp / "bin" / "data" / "cache" / cid / "annotations.json"
        ann_path.write_text(
            json.dumps({
                "schemaVersion": 1,
                "clipId": cid,
                "updatedAtEpochMs": now_ms,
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
        ann = self.engine.get_clip_annotations(cid)
        self.assertTrue(ann["ok"])
        self.assertFalse(ann["corrupt"])
        self.assertEqual(ann["bookmarkCount"], 4096)
        self.assertEqual(ann["strokeCount"], 4096)
        bool_bm = next(b for b in ann["bookmarks"] if b["label"] == "bool-time")
        self.assertAlmostEqual(bool_bm["timeSec"], 10.0, places=1)
        self.assertEqual(ann["strokes"][0]["startFrame"], 300)
        self.assertEqual(ann["strokes"][0]["endFrame"], 500)
        self.assertEqual(ann["strokes"][0]["colorTeam"], "B")

        with mock.patch.object(
            self.server.engine, "render_evidence_card", side_effect=RuntimeError("boom")
        ):
            st_ce, _, d_ce = _http_json(
                self.port,
                "POST",
                "/api/desktop/analyze-context",
                {
                    "mode": "segment",
                    "render_card": True,
                    "desktop_state": {"clipId": cid, "frameIndex": 360},
                },
            )
        self.assertEqual(st_ce, 200)
        self.assertTrue(d_ce["ok"])
        self.assertEqual(d_ce["cards"], [])
        self.assertIn("boom", str(d_ce["card_warning"]))

        st_j, _, d_j = _http_json(
            self.port,
            "POST",
            "/api/desktop/analyze-context",
            {
                "mode": "player",
                "desktop_state": {
                    "clipId": cid,
                    "selectedSid": -1,
                    "selectedJersey": "#01",
                    "selectedTeam": "MEM",
                },
            },
        )
        self.assertEqual(st_j, 200)
        self.assertEqual(d_j["player"]["selectionId"], 202)
        self.assertEqual(d_j["player"]["teamCode"], "MEM")

        st_js, _, raw_js = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_js, 200)
        js_doc = raw_js.decode("utf-8")
        self.assertIn("Math.min(three, Number(p.cornerPct) || 0)", js_doc)
        self.assertNotIn("Math.min(three || 100", js_doc)

    def test_21_standalone_html_report_and_rest_api(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"
        xss_title = 'DAL vs MEM <script>alert("xss")</script><img src=x onerror=alert(1)>'
        xss_bm = '<svg onload=alert("bm")>Key Corner 3 & "Switch"'

        idx_payload = _make_dal_mem_stats_index(clip_id=cid)
        idx_payload["match"]["title"] = xss_title
        self.server.engine.ingest_json_dict(cid, idx_payload, write_json=True)
        ann_path = self.tmp / "bin" / "data" / "cache" / cid / "annotations.json"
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

        self.server.engine.exe_path.parent.mkdir(parents=True, exist_ok=True)
        self.server.engine.exe_path.write_bytes(b"MZ_FAKE_EXE")
        png_bytes = _make_fake_png_bytes(1600, 900)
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
            st, _, res = _http_json(
                self.port,
                "POST",
                f"/api/matches/{cid}/export-html",
                {"includeCards": True, "maxCards": 2},
            )
        self.assertEqual(st, 200, res)
        self.assertTrue(res["ok"])
        self.assertEqual(res["clipId"], cid)
        self.assertEqual(res["cardCount"], 2)
        self.assertEqual(res["cardWarnings"], [])
        self.assertEqual(res["bookmarkCount"], 2)
        self.assertEqual(rendered_frames, [360, 1410])
        self.assertTrue(res["filename"].startswith(f"report_{cid}_") and res["filename"].endswith(".html"))
        self.assertTrue(res["url"].startswith("/api/export/"))
        self.assertGreater(res["bytes"], 4000)

        st_get, hdrs_get, raw_html = _raw_http_request(self.port, "GET", res["url"])
        self.assertEqual(st_get, 200)
        self.assertEqual(hdrs_get.get("content-type"), "text/html; charset=utf-8")
        self.assertEqual(hdrs_get.get("x-content-type-options"), "nosniff")
        self.assertIn("inline", hdrs_get.get("content-disposition", ""))
        csp = hdrs_get.get("content-security-policy", "")
        self.assertIn("default-src 'none'", csp)
        self.assertIn("img-src data:", csp)
        html_doc = raw_html.decode("utf-8")

        st_dl, hdrs_dl, raw_dl = _raw_http_request(self.port, "GET", res["url"] + "?download=1")
        self.assertEqual(st_dl, 200)
        self.assertIn("attachment", hdrs_dl.get("content-disposition", ""))
        self.assertEqual(raw_dl, raw_html)

        st_head, _, raw_head = _raw_http_request(self.port, "HEAD", res["url"])
        self.assertEqual(st_head, 200)
        self.assertEqual(raw_head, b"")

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
            self.assertTrue(src_val.startswith("data:image/png;base64,"), f"Unexpected img src: {src_val[:40]}")
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_doc)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_doc)
        self.assertIn("&lt;svg onload=alert(&quot;bm&quot;)&gt;", html_doc)
        self.assertIn("PassArrow", html_doc)

        with mock.patch.object(
            self.server.engine, "render_evidence_card", side_effect=RuntimeError("mock card error")
        ):
            st_w, _, res_w = _http_json(
                self.port,
                "POST",
                f"/api/matches/{cid}/export-html",
                {"includeCards": True, "maxCards": 2},
            )
        self.assertEqual(st_w, 200)
        self.assertEqual(res_w["cardCount"], 0)
        self.assertGreaterEqual(len(res_w["cardWarnings"]), 1)
        self.assertIn("mock card error", res_w["cardWarnings"][0])

        for bad_body in (
            {"maxCards": True},
            {"maxCards": False},
            {"maxCards": -1},
            {"maxCards": 9},
            {"maxCards": "2"},
            {"maxCards": 1.5},
            {"includeCards": "yes"},
            {"includeCards": 1},
        ):
            st_b, _, _ = _http_json(self.port, "POST", f"/api/matches/{cid}/export-html", bad_body)
            self.assertEqual(st_b, 400, f"Expected 400 for export-html {bad_body!r}, got {st_b}")

        st_trav1, _, _ = _raw_http_request(self.port, "POST", "/api/matches/..%2fevil/export-html", body=b"{}")
        self.assertEqual(st_trav1, 400)
        st_trav2, _, _ = _raw_http_request(self.port, "GET", "/api/export/..%2fsecret.html")
        self.assertEqual(st_trav2, 400)
        st_miss, _, _ = _http_json(self.port, "POST", "/api/matches/nonexistent-clip/export-html", {})
        self.assertEqual(st_miss, 404)

    def test_22_possession_mp4_clip_exporter_synthetic_and_strided(self) -> None:
        cache_dir = self.tmp / "bin" / "data" / "cache"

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

        st1, _, c1 = _http_json(
            self.port,
            "POST",
            f"/api/matches/{cid_1to1}/export-clip",
            {"startFrame": 10, "endFrame": 39, "label": "P01_Test"},
        )
        self.assertEqual(st1, 200, c1)
        self.assertTrue(c1["ok"])
        self.assertEqual(c1["clipId"], cid_1to1)
        self.assertEqual(c1["startFrame"], 10)
        self.assertEqual(c1["endFrame"], 39)
        self.assertEqual(c1["frameCount"], 30)
        self.assertAlmostEqual(c1["durationSec"], 1.0, places=2)
        self.assertEqual(c1["label"], "P01_Test")
        self.assertFalse(c1["cached"])
        self.assertGreater(c1["bytes"], 512)
        out1 = Path(c1["path"])
        self.assertTrue(out1.is_file())
        self.assertIn(b"ftyp", out1.read_bytes()[:32])
        dec1, w1, h1 = _probe_mp4_frames(out1)
        self.assertEqual((dec1, w1, h1), (30, 160, 96))

        st1_hit, _, c1_hit = _http_json(
            self.port,
            "POST",
            f"/api/matches/{cid_1to1}/export-clip",
            {"startFrame": 10, "endFrame": 39, "label": "P01_Test"},
        )
        self.assertEqual(st1_hit, 200)
        self.assertTrue(c1_hit["cached"])
        self.assertEqual(c1_hit["encoder"], "cached")
        self.assertEqual(c1_hit["bytes"], c1["bytes"])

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

        st2, _, c2 = _http_json(
            self.port,
            "POST",
            f"/api/matches/{cid_str}/export-clip",
            {"startFrame": 10, "endFrame": 49, "label": "../<script>bad"},
        )
        self.assertEqual(st2, 200, c2)
        self.assertEqual(c2["label"], "seg")
        self.assertEqual(c2["frameCount"], 40)
        dec2, w2, h2 = _probe_mp4_frames(Path(c2["path"]))
        self.assertEqual((dec2, w2, h2), (40, 160, 96))

        with mock.patch.object(self.server.engine, "_resolve_ffmpeg_exe", return_value=None):
            st3, _, c3 = _http_json(
                self.port,
                "POST",
                f"/api/matches/{cid_1to1}/export-clip",
                {"startFrame": 0, "endFrame": 14, "label": "CvFallback"},
            )
        self.assertEqual(st3, 200, c3)
        self.assertTrue(str(c3["encoder"]).startswith("opencv"))
        dec3, _, _ = _probe_mp4_frames(Path(c3["path"]))
        self.assertEqual(dec3, 15)

        cid_long = "synth-long-meta"
        d_long = cache_dir / cid_long
        d_long.mkdir(parents=True, exist_ok=True)
        _write_synthetic_mp4(d_long / "frames.mp4", frame_count=10, fps=30.0, width=160, height=96)
        (d_long / "meta.json").write_text(
            json.dumps({"fps": 30.0, "frames": 10000, "videoFrames": 10000, "w": 160, "h": 96}),
            encoding="utf-8",
        )
        for bad_clip_body in (
            {"startFrame": True, "endFrame": 20},
            {"startFrame": 0, "endFrame": False},
            {"startFrame": "0", "endFrame": 10},
            {"startFrame": 0.5, "endFrame": 10},
            {"startFrame": -1, "endFrame": 10},
            {"startFrame": 30, "endFrame": 10},
            {"startFrame": 0, "endFrame": 60},
            {"startFrame": 0, "endFrame": 10, "label": 12345},
            {"startFrame": 0, "endFrame": 10, "maxSec": True},
            {"startFrame": 0, "endFrame": 10, "maxSec": 0},
            {"startFrame": 0, "endFrame": 10, "maxSec": 121},
            {"startFrame": 0},
        ):
            st_b, _, _ = _http_json(self.port, "POST", f"/api/matches/{cid_1to1}/export-clip", bad_clip_body)
            self.assertEqual(st_b, 400, f"Expected 400 for export-clip {bad_clip_body!r}, got {st_b}")

        st_over, _, _ = _http_json(
            self.port,
            "POST",
            f"/api/matches/{cid_long}/export-clip",
            {"startFrame": 0, "endFrame": 4000, "label": "TooLong"},
        )
        self.assertEqual(st_over, 400)

        st_tr, _, _ = _raw_http_request(
            self.port, "POST", "/api/matches/..%2fbad/export-clip", body=b'{"startFrame":0,"endFrame":5}'
        )
        self.assertEqual(st_tr, 400)
        st_novid, _, _ = _http_json(
            self.port,
            "POST",
            "/api/matches/2025-04-18-dal-vs-mem-playin/export-clip",
            {"startFrame": 0, "endFrame": 30},
        )
        self.assertEqual(st_novid, 404)

    def test_23_clip_http_206_range_serving_and_concurrency(self) -> None:
        cache_dir = self.tmp / "bin" / "data" / "cache"
        cid = "synth-range-clip"
        d_clip = cache_dir / cid
        d_clip.mkdir(parents=True, exist_ok=True)
        _write_synthetic_mp4(d_clip / "frames.mp4", frame_count=45, fps=30.0, width=160, height=96)
        (d_clip / "meta.json").write_text(
            json.dumps({"fps": 30.0, "frames": 45, "videoFrames": 45, "w": 160, "h": 96}),
            encoding="utf-8",
        )

        st_exp, _, exp = _http_json(
            self.port,
            "POST",
            f"/api/matches/{cid}/export-clip",
            {"startFrame": 0, "endFrame": 44, "label": "RangeTest"},
        )
        self.assertEqual(st_exp, 200, exp)
        clip_url = exp["url"]
        full_bytes = Path(exp["path"]).read_bytes()
        total_len = len(full_bytes)
        self.assertGreater(total_len, 1500)

        st_full, hdrs_full, body_full = _raw_http_request(self.port, "GET", clip_url)
        self.assertEqual(st_full, 200)
        self.assertEqual(hdrs_full.get("content-type"), "video/mp4")
        self.assertEqual(hdrs_full.get("accept-ranges"), "bytes")
        self.assertEqual(hdrs_full.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs_full.get("content-length"), str(total_len))
        self.assertEqual(body_full, full_bytes)

        st_hd, hdrs_hd, body_hd = _raw_http_request(self.port, "HEAD", clip_url)
        self.assertEqual(st_hd, 200)
        self.assertEqual(hdrs_hd.get("content-length"), str(total_len))
        self.assertEqual(body_hd, b"")

        st_dl, hdrs_dl, _ = _raw_http_request(self.port, "GET", clip_url + "?download=1")
        self.assertEqual(st_dl, 200)
        self.assertIn("attachment", hdrs_dl.get("content-disposition", ""))

        st_r1, h_r1, b_r1 = _raw_http_request(self.port, "GET", clip_url, headers={"Range": "bytes=0-1023"})
        self.assertEqual(st_r1, 206)
        self.assertEqual(h_r1.get("content-range"), f"bytes 0-1023/{total_len}")
        self.assertEqual(h_r1.get("content-length"), "1024")
        self.assertEqual(b_r1, full_bytes[:1024])

        st_r2, h_r2, b_r2 = _raw_http_request(self.port, "GET", clip_url, headers={"Range": "bytes=1024-"})
        self.assertEqual(st_r2, 206)
        self.assertEqual(h_r2.get("content-range"), f"bytes 1024-{total_len - 1}/{total_len}")
        self.assertEqual(b_r2, full_bytes[1024:])

        st_r3, h_r3, b_r3 = _raw_http_request(self.port, "GET", clip_url, headers={"Range": "bytes=-256"})
        self.assertEqual(st_r3, 206)
        self.assertEqual(h_r3.get("content-range"), f"bytes {total_len - 256}-{total_len - 1}/{total_len}")
        self.assertEqual(b_r3, full_bytes[-256:])

        st_r4, h_r4, b_r4 = _raw_http_request(self.port, "GET", clip_url, headers={"Range": "bytes=0-999999999"})
        self.assertEqual(st_r4, 206)
        self.assertEqual(h_r4.get("content-range"), f"bytes 0-{total_len - 1}/{total_len}")
        self.assertEqual(b_r4, full_bytes)

        for bad_range in ("bytes=99999999-", "bytes=500-100", "bytes=-0", "bytes=-", "items=0-10"):
            st_416, h_416, _ = _raw_http_request(self.port, "GET", clip_url, headers={"Range": bad_range})
            self.assertEqual(st_416, 416, f"Expected 416 for Range={bad_range!r}, got {st_416}")
            self.assertEqual(h_416.get("content-range"), f"bytes */{total_len}")

        for bad_clip_path in (
            "/api/clip/..%2fsecret.mp4",
            "/api/clip/../../../Windows/win.ini",
            "/api/clip/sub%5ca.mp4",
            "/api/clip/not_a_video.txt",
        ):
            st_400, _, _ = _raw_http_request(self.port, "GET", bad_clip_path)
            self.assertEqual(st_400, 400, f"Expected 400 for {bad_clip_path}, got {st_400}")
        st_404, _, _ = _raw_http_request(self.port, "GET", "/api/clip/nonexistent_clip_f0-10.mp4")
        self.assertEqual(st_404, 404)

        started = threading.Event()
        release = threading.Event()
        orig_export_clip = self.server.engine.export_possession_clip

        def _slow_export_clip(*args: object, **kwargs: object) -> dict[str, object]:
            started.set()
            release.wait(timeout=3.0)
            return orig_export_clip(*args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(self.server.engine, "export_possession_clip", side_effect=_slow_export_clip):
            clip_res_box: dict[str, object] = {}

            def _run_clip() -> None:
                st_c, _, d_c = _http_json(
                    self.port,
                    "POST",
                    f"/api/matches/{cid}/export-clip",
                    {"startFrame": 5, "endFrame": 20, "label": "Concurrent"},
                )
                clip_res_box["status"] = st_c
                clip_res_box["data"] = d_c

            t_clip = threading.Thread(target=_run_clip)
            t_clip.start()
            self.assertTrue(started.wait(timeout=3.0), "Clip export did not begin")

            t0 = time.monotonic()

            def _poll(idx: int) -> int:
                path = "/api/desktop/state" if idx % 2 == 0 else "/api/health"
                st_p, _, d_p = _http_json(self.port, "GET", path)
                assert d_p["ok"]
                return st_p

            with ThreadPoolExecutor(max_workers=8) as pool:
                statuses = list(pool.map(_poll, range(16)))
            elapsed = time.monotonic() - t0

            release.set()
            t_clip.join(timeout=10.0)

        self.assertTrue(all(s == 200 for s in statuses), f"Polling failed during clip export: {statuses}")
        self.assertLess(elapsed, 2.0, f"Polling stalled during clip export ({elapsed:.2f}s)")
        self.assertEqual(clip_res_box.get("status"), 200)
        clip_data = clip_res_box["data"]
        assert isinstance(clip_data, dict)
        self.assertTrue(clip_data["ok"])

    def test_25_p2_embedded_js_node_check_citations_and_zero_http_guard(self) -> None:
        cid = "2025-04-18-dal-vs-mem-playin"

        poss = self.engine.query_possessions(cid, sort_by="durationSec", limit=5)
        self.assertTrue(poss["ok"])
        self.assertGreaterEqual(len(poss["citations"]), 1)
        for cit in poss["citations"]:
            self.assertIsInstance(cit.get("startFrame"), int)
            self.assertIsInstance(cit.get("endFrame"), int)
            self.assertLessEqual(cit["startFrame"], cit["endFrame"])
            self.assertTrue(cit.get("segLabel"))

        sp = self.engine.compare_splits(cid, split_by="player_on_off", filter_a="DAL #3")
        self.assertGreaterEqual(len(sp["citations"]), 1)
        self.assertIsInstance(sp["citations"][0].get("startFrame"), int)
        self.assertIsInstance(sp["citations"][0].get("endFrame"), int)

        ctx = self.server.agent.analyze_desktop_context(
            {"clipId": cid, "frameIndex": 360, "activeSegLabel": "P01"},
            mode="segment",
            render_card=False,
        )
        self.assertGreaterEqual(len(ctx["citations"]), 1)
        self.assertEqual(ctx["citations"][0]["startFrame"], 60)
        self.assertEqual(ctx["citations"][0]["endFrame"], 659)

        st, hdrs, raw = _raw_http_request(self.port, "GET", "/")
        self.assertEqual(st, 200)
        self.assertIn("media-src 'self'", hdrs.get("content-security-policy", ""))
        html_doc = raw.decode("utf-8")
        self.assertIn('data-action="export-html"', html_doc)
        self.assertIn('<script src="/static/studio.js" defer></script>', html_doc)

        st_js, _, raw_js = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_js, 200)
        js_doc = raw_js.decode("utf-8")
        for token in (
            "exportHtmlReportForActiveMatch",
            "exportClipForChip",
            "renderClipTileHtml",
            'data-action="export-clip"',
            "/export-html",
            "/export-clip",
            "/api/clip/",
            "<video ",
        ):
            self.assertIn(token, js_doc, f"Missing expected P2 JS token: {token}")

        self.assertEqual(
            re.findall(r"\bon(?:click|input|change|error|load|submit|mouseover|focus)\s*=", html_doc, flags=re.IGNORECASE),
            [],
        )
        self.assertEqual(
            re.findall(r"\bon(?:click|input|change|error|load|submit|mouseover|focus)\s*=", js_doc, flags=re.IGNORECASE),
            [],
        )
        self.assertEqual(
            re.findall(r"<(?:script[^>]+src|link[^>]+href)\s*=\s*['\"]https?://", html_doc, flags=re.IGNORECASE),
            [],
        )

        inline_scripts = [
            body.strip()
            for body in re.findall(r"<script[^>]*>(.*?)</script>", html_doc, flags=re.DOTALL | re.IGNORECASE)
            if body.strip()
        ]
        self.assertEqual(inline_scripts, [], "Expected zero inline <script> blocks in companion_index.html")
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for `node --check`")
        studio_js_path = TOOLS_DIR / "stats" / "web" / "static" / "studio.js"
        proc = subprocess.run(
            [node_bin, "--check", str(studio_js_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"`node --check` failed on studio.js:\n{proc.stderr}")

        # Zero-HTTP AST audit across shims + stats/agent + stats/engine
        assert_zero_network_imports(self, TOOLS_DIR)

        def _forbid(*args: object, **kwargs: object) -> None:
            raise AssertionError(f"Forbidden outbound network call: {args!r}")

        agent = sa.StatsAgent(self.engine)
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

    def test_26_p2_review_hardening_regressions(self) -> None:
        """Verify UX P2 Wave 1 code-review hardening fixes across engine and web server."""
        cid = "2025-04-18-dal-vs-mem-playin"

        with self.assertRaises(ValueError):
            self.engine.export_possession_clip(cid, 0, 10, max_sec=120.1)

        st_rep, _, rep = _http_json(
            self.port, "POST", f"/api/matches/{cid}/export-html", {"includeCards": False, "maxCards": 0}
        )
        self.assertEqual(st_rep, 200)
        st_h, hdrs_h, _ = _raw_http_request(self.port, "GET", rep["url"])
        self.assertEqual(st_h, 200)
        csp = hdrs_h.get("content-security-policy", "")
        self.assertIn("base-uri 'none'", csp)
        self.assertIn("form-action 'none'", csp)
        self.assertIn("frame-ancestors 'none'", csp)

        st_js, _, raw_js = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_js, 200)
        js_txt = raw_js.decode("utf-8")
        self.assertIn("Number.isFinite(sf)", js_txt)
        self.assertIn("data-clip-url", js_txt)

    def test_27_security_audit_hardening_regressions(self) -> None:
        """Verify DNS-rebinding Host checks, CSRF Origin/Sec-Fetch-Site guards, CSV formula defense, and URL checks."""
        cid = "2025-04-18-dal-vs-mem-playin"

        for bad_host in (
            "evil.example:8765",
            "attacker.local",
            "192.168.1.50:8765",
            "127.0.0.1:notport",
            "[::1]:notaport",
            "[::1]:",
            "",
            "   ",
        ):
            st_h, _, err_h = _raw_http_request(
                self.port, "GET", "/api/health", headers={"Host": bad_host}
            )
            self.assertEqual(st_h, 403, f"Expected 403 for Host={bad_host!r}, got {st_h}: {err_h}")

        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
            sock.sendall(b"GET /api/health HTTP/1.1\r\nConnection: close\r\n\r\n")
            raw_resp = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                raw_resp += chunk
        self.assertTrue(raw_resp.startswith(b"HTTP/1.0 403") or raw_resp.startswith(b"HTTP/1.1 403"), raw_resp[:80])
        for good_host in (f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"):
            st_ok, _, _ = _raw_http_request(
                self.port, "GET", "/api/health", headers={"Host": good_host}
            )
            self.assertEqual(st_ok, 200, f"Expected 200 for loopback Host={good_host!r}, got {st_ok}")

        for bad_hdrs in (
            {"Origin": "https://evil.example"},
            {"Origin": "null"},
            {"Origin": "file://"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            st_csrf, _, _ = _raw_http_request(
                self.port,
                "POST",
                "/api/preset",
                body=json.dumps({"clip_id": cid, "preset_id": "match_summary"}).encode("utf-8"),
                headers={"Content-Type": "application/json", **bad_hdrs},
            )
            self.assertEqual(st_csrf, 403, f"Expected 403 CSRF rejection for {bad_hdrs!r}, got {st_csrf}")

        st_same, _, _ = _raw_http_request(
            self.port,
            "POST",
            "/api/preset",
            body=json.dumps({"clip_id": cid, "preset_id": "match_summary"}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{self.port}",
                "Sec-Fetch-Site": "same-origin",
            },
        )
        self.assertEqual(st_same, 200)

        exp_csv = self.engine.export_stats_table(cid, query_type="splits", fmt="csv", params={"split_by": "team"})
        csv_text = Path(exp_csv["path"]).read_text(encoding="utf-8")
        self.assertNotIn("'=CMD", csv_text)
        idx_payload = _make_dal_mem_stats_index(clip_id=cid)
        idx_payload["players"][0]["teamCode"] = "=CMD|'/C calc'!A0"
        idx_payload["players"][1]["teamCode"] = " =cmd"
        idx_payload["players"][2]["teamCode"] = "\n=cmd"
        idx_payload["players"][3]["teamCode"] = "  +cmd"
        idx_payload["players"][4]["teamCode"] = " -1+cmd"
        idx_payload["players"][5]["teamCode"] = "-3.5"
        idx_payload["players"][6]["teamCode"] = " -3.5"
        self.engine.ingest_json_dict(cid, idx_payload, write_json=True)
        exp_inj = self.engine.export_stats_table(cid, query_type="player_stats", fmt="csv")
        inj_rows = list(csv.DictReader(io.StringIO(Path(exp_inj["path"]).read_text(encoding="utf-8"))))
        team_codes = {r["selectionId"]: r["teamCode"] for r in inj_rows}
        self.assertEqual(team_codes["101"], "'=CMD|'/C calc'!A0")
        self.assertEqual(team_codes["102"], "' =cmd")
        self.assertEqual(team_codes["103"], "'\n=cmd")
        self.assertEqual(team_codes["104"], "'  +cmd")
        self.assertEqual(team_codes["201"], "' -1+cmd")
        self.assertEqual(team_codes["202"], "-3.5")
        self.assertEqual(team_codes["203"], " -3.5")

        import analyze_nba as anba
        for unsafe_url in ("--exec=calc.exe", "-o", "file:///C:/Windows/win.ini", "https://example.com/a b"):
            with self.assertRaises(ValueError):
                anba.download_url_video(unsafe_url, self.tmp / "inbox", None, None)

    def test_28_studio_ui_cache_etag_timeout_and_toctou_hardening(self) -> None:
        """Verify #15 audit fixes: handler timeout, weak ETag/gzip/304, cross_match & NTFS cache invalidation, TOCTOU 404, bounded locks, and /static/studio.css."""
        import gzip as gzip_mod
        from stats.web.handlers import StatsWebRequestHandler

        self.assertIsInstance(StatsWebRequestHandler.timeout, (int, float))
        self.assertGreater(StatsWebRequestHandler.timeout, 0.0)
        self.assertLessEqual(StatsWebRequestHandler.timeout, 30.0)

        # 2. Static studio CSS asset serving + weak ETag + gzip + 304 without Content-Length + traversal 400
        st_css, hdrs_css, raw_css = _raw_http_request(
            self.port, "GET", "/static/studio.css", headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual(st_css, 200)
        self.assertIn("text/css", hdrs_css.get("content-type", ""))
        self.assertEqual(hdrs_css.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs_css.get("content-encoding"), "gzip")
        etag_css = hdrs_css.get("etag", "")
        self.assertTrue(etag_css.startswith('W/"'), f"Expected weak ETag for gzip response, got {etag_css!r}")
        css_text = gzip_mod.decompress(raw_css).decode("utf-8")
        self.assertIn("--bg: #0B0E14", css_text)

        st_304, hdrs_304, body_304 = _raw_http_request(
            self.port, "GET", "/static/studio.css", headers={"If-None-Match": etag_css, "Accept-Encoding": "gzip"}
        )
        self.assertEqual(st_304, 304)
        self.assertEqual(body_304, b"")
        self.assertNotIn("content-length", hdrs_304, "304 Not Modified must omit Content-Length")
        self.assertEqual(hdrs_304.get("etag"), etag_css)

        st_trav, _, _ = _raw_http_request(self.port, "GET", "/static/..%2fserver.py")
        self.assertEqual(st_trav, 400)
        st_miss_css, _, _ = _raw_http_request(self.port, "GET", "/static/does_not_exist.css")
        self.assertEqual(st_miss_css, 404)

        cid_a = "2025-04-18-dal-vs-mem-playin"
        cid_b = "2024-12-03-hou-vs-sac-cup"
        st1, h1, xm1 = _http_json(
            self.port, "POST", "/api/preset", {"clip_id": cid_a, "preset_id": "cross_match", "params": {"metric": "meanSpacingM"}}
        )
        self.assertEqual(st1, 200)
        self.assertEqual(h1.get("x-cache"), "MISS")
        st2, h2, xm2 = _http_json(
            self.port, "POST", "/api/preset", {"clip_id": cid_a, "preset_id": "cross_match", "params": {"metric": "meanSpacingM"}}
        )
        self.assertEqual(st2, 200)
        self.assertEqual(h2.get("x-cache"), "HIT")
        self.assertEqual(xm1["charts"], xm2["charts"])

        updated_b = _make_hou_sac_stats_index(clip_id=cid_b)
        updated_b["teams"]["A"]["meanSpacingM"] = 7.77
        self.server.engine.ingest_json_dict(cid_b, updated_b, write_json=True)
        st3, h3, xm3 = _http_json(
            self.port, "POST", "/api/preset", {"clip_id": cid_a, "preset_id": "cross_match", "params": {"metric": "meanSpacingM"}}
        )
        self.assertEqual(st3, 200)
        self.assertEqual(h3.get("x-cache"), "MISS")
        vals3 = [it["value"] for it in xm3["charts"][0]["items"]]
        self.assertIn(7.77, vals3)

        sig_before = self.server._matches_signature()
        meta_p = self.tmp / "bin" / "data" / "cache" / cid_a / "meta.json"
        meta_p.write_text('{"fps":60.0,"totalFrames":3601}\n', encoding="utf-8")
        sig_after = self.server._matches_signature()
        self.assertNotEqual(sig_before, sig_after)

        # 5. TOCTOU FileNotFoundError -> 404 (not 500) without leaking local path
        card_p = self.engine.cards_dir / "toctou_test_f1.png"
        card_p.write_bytes(_make_fake_png_bytes(1600, 900))
        orig_open = Path.open

        def _vanish_open(path_self: Path, *args: object, **kwargs: object) -> object:
            if path_self.name == "toctou_test_f1.png":
                raise FileNotFoundError("vanished")
            return orig_open(path_self, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(Path, "open", _vanish_open):
            st_toctou, _, body_toctou = _http_json(self.port, "GET", "/api/card/toctou_test_f1.png")
        self.assertEqual(st_toctou, 404)
        self.assertNotIn(str(self.tmp), body_toctou.get("error", ""))

        for idx in range(320):
            self.server.get_export_lock(f"clip-{idx}")
            self.server.get_clip_export_lock(f"html:clip-{idx}")
        self.assertLessEqual(len(self.server._export_locks), self.server._max_lock_entries)
        self.assertLessEqual(len(self.server._clip_export_locks), self.server._max_lock_entries)

    def test_29_studio_js_extraction_caching_csp_and_syntax(self) -> None:
        """Verify /static/studio.js serving (MIME, gzip, weak ETag, 304, traversal), strict CSP, zero inline JS, and node --check."""
        import gzip as gzip_mod
        from stats.web.handlers import SAFE_STATIC_ASSET_RE
        from stats.web.security import BadRequestError, _resolve_safe_static_file

        studio_js_path = TOOLS_DIR / "stats" / "web" / "static" / "studio.js"
        template_path = TOOLS_DIR / "stats" / "web" / "templates" / "companion_index.html"
        self.assertTrue(studio_js_path.is_file(), f"Missing extracted JS asset: {studio_js_path}")
        disk_js_bytes = studio_js_path.read_bytes()
        self.assertGreater(len(disk_js_bytes), 50_000)

        # 1. GET /static/studio.js with gzip + weak ETag + nosniff + Cache-Control
        st_gz, hdrs_gz, body_gz = _raw_http_request(
            self.port, "GET", "/static/studio.js", headers={"Accept-Encoding": "gzip"}
        )
        self.assertEqual(st_gz, 200)
        self.assertEqual(hdrs_gz.get("content-type"), "application/javascript; charset=utf-8")
        self.assertEqual(hdrs_gz.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs_gz.get("cache-control"), "no-cache")
        self.assertEqual(hdrs_gz.get("vary"), "Accept-Encoding")
        self.assertEqual(hdrs_gz.get("content-encoding"), "gzip")
        etag_js = hdrs_gz.get("etag", "")
        self.assertTrue(etag_js.startswith('W/"') and etag_js.endswith('"'), f"Expected weak ETag, got {etag_js!r}")
        self.assertLess(len(body_gz), len(disk_js_bytes))
        self.assertEqual(gzip_mod.decompress(body_gz), disk_js_bytes)

        # 2. Identity GET /static/studio.js without gzip returns exact bytes and matching weak ETag
        st_id, hdrs_id, body_id = _raw_http_request(self.port, "GET", "/static/studio.js")
        self.assertEqual(st_id, 200)
        self.assertEqual(hdrs_id.get("content-type"), "application/javascript; charset=utf-8")
        self.assertNotIn("content-encoding", hdrs_id)
        self.assertEqual(hdrs_id.get("etag"), etag_js)
        self.assertEqual(body_id, disk_js_bytes)

        # 3. Conditional GET with If-None-Match returns 304 Not Modified without Content-Length or body
        st_304, hdrs_304, body_304 = _raw_http_request(
            self.port,
            "GET",
            "/static/studio.js",
            headers={"If-None-Match": etag_js, "Accept-Encoding": "gzip"},
        )
        self.assertEqual(st_304, 304)
        self.assertEqual(body_304, b"")
        self.assertNotIn("content-length", hdrs_304)
        self.assertEqual(hdrs_304.get("etag"), etag_js)
        self.assertEqual(hdrs_304.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs_304.get("vary"), "Accept-Encoding")

        # 4. HEAD /static/studio.js returns 200 with empty body and matching metadata
        st_head, hdrs_head, body_head = _raw_http_request(self.port, "HEAD", "/static/studio.js")
        self.assertEqual(st_head, 200)
        self.assertEqual(body_head, b"")
        self.assertEqual(hdrs_head.get("content-type"), "application/javascript; charset=utf-8")
        self.assertEqual(hdrs_head.get("etag"), etag_js)

        # 5. Traversal, bad extension, missing .js, and escaped-path resolution checks
        for bad_static in (
            "/static/..%2fserver.py",
            "/static/..%2f..%2fevil.js",
            "/static/sub%5cstudio.js",
            "/static/payload.exe",
        ):
            st_bad, _, _ = _raw_http_request(self.port, "GET", bad_static)
            self.assertEqual(st_bad, 400, f"Expected 400 for {bad_static}, got {st_bad}")
        st_miss, _, _ = _raw_http_request(self.port, "GET", "/static/does_not_exist.js")
        self.assertEqual(st_miss, 404)

        outside_js = Path(self._td.name) / "outside.js"
        outside_js.write_text("console.log('escape');\n", encoding="utf-8")
        fake_static = Path(self._td.name) / "static_jail"
        fake_static.mkdir(parents=True, exist_ok=True)
        orig_resolve = Path.resolve

        def _fake_escape_resolve(path_self: Path, *args: object, **kwargs: object) -> Path:
            if path_self.name == "escape.js":
                return outside_js.resolve()
            return orig_resolve(path_self, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(Path, "resolve", _fake_escape_resolve):
            with self.assertRaises(BadRequestError):
                _resolve_safe_static_file(fake_static, "escape.js", SAFE_STATIC_ASSET_RE, "static")

        # 6. Strict HTML separation & tightened CSP (script-src 'self' with zero 'unsafe-inline')
        st_idx, hdrs_idx, raw_idx = _raw_http_request(self.port, "GET", "/")
        self.assertEqual(st_idx, 200)
        csp = hdrs_idx.get("content-security-policy", "")
        script_src_match = re.search(r"script-src\s+([^;]+)", csp)
        self.assertIsNotNone(script_src_match, f"Missing script-src in CSP: {csp!r}")
        assert script_src_match is not None
        self.assertEqual(script_src_match.group(1).strip(), "'self'")
        self.assertNotIn("unsafe-inline", script_src_match.group(1))

        html_doc = raw_idx.decode("utf-8")
        self.assertLess(len(template_path.read_text(encoding="utf-8").splitlines()), 400)
        self.assertGreater(len(disk_js_bytes.decode("utf-8").splitlines()), 2000)

        class _ScriptAuditParser(html.parser.HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.in_script = False
                self.script_tags: list[dict[str, str | None]] = []
                self.inline_bodies: list[str] = []
                self._buf: list[str] = []

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                if tag.lower() == "script":
                    self.in_script = True
                    self._buf = []
                    self.script_tags.append({k.lower(): v for k, v in attrs})

            def handle_data(self, data: str) -> None:
                if self.in_script:
                    self._buf.append(data)

            def handle_endtag(self, tag: str) -> None:
                if tag.lower() == "script" and self.in_script:
                    body = "".join(self._buf).strip()
                    if body:
                        self.inline_bodies.append(body)
                    self.in_script = False

        audit = _ScriptAuditParser()
        audit.feed(html_doc)
        self.assertEqual(audit.inline_bodies, [], "companion_index.html must have zero inline executable <script> blocks")
        self.assertEqual(len(audit.script_tags), 1)
        self.assertEqual(audit.script_tags[0].get("src"), "/static/studio.js")
        self.assertIn("defer", audit.script_tags[0])

        # 7. Real `node --check` directly on tools/stats/web/static/studio.js
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required to run `node --check`")
        proc = subprocess.run(
            [node_bin, "--check", str(studio_js_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"`node --check` failed on studio.js:\n{proc.stderr}")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    total = result.testsRun
    print(f"ALL {total}/{total} test_stats_web TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
