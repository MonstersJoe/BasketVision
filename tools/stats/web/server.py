"""Multi-threaded loopback HTTP server and factory for BasketVision Companion Web UI."""

from __future__ import annotations

from collections import OrderedDict
import gzip
import hashlib
import json
import math
import os
import threading
import urllib.parse
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Union

from ..agent import (
    MODEL_RUNTIME_PRESETS,
    PRESET_CATALOG,
    RECOMMENDED_MODELS,
    ModelConfig,
    StatsAgent,
    load_model_ui_config,
    save_model_ui_config,
)
from ..engine import TOOL_SCHEMAS, StatsEngine
from .handlers import StatsWebRequestHandler
from .security import (
    ALLOWED_DESKTOP_ACTIONS,
    ALLOWED_LOOPBACK_HOSTS,
    DEFAULT_REPO_ROOT,
    DESKTOP_ONLINE_WINDOW_MS,
    DESKTOP_STANDBY_WINDOW_MS,
    BadRequestError,
    _atomic_write_json,
    _coerce_bool,
    _coerce_int,
    _format_time_mmss,
    _now_epoch_ms,
    _read_json_safe,
    _sanitize_json_value,
    _validate_clip_id_strict,
)

READONLY_PRESETS = frozenset({
    "match_summary",
    "player_leaderboard",
    "player_on_off",
    "matchups",
    "top_possessions",
    "cross_match",
})

READONLY_TOOLS = frozenset({
    "list_cached_matches",
    "get_match_summary",
    "query_team_stats",
    "query_player_stats",
    "query_possessions",
    "compare_splits",
    "query_matchups",
    "compare_across_matches",
})


def encode_json_fast(payload: Any) -> bytes:
    """Serialize payload to compact RFC-8259 UTF-8 JSON, sanitizing only on NaN/Inf/Path."""
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (ValueError, TypeError):
        safe_payload = _sanitize_json_value(payload)
        return json.dumps(
            safe_payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")


def compute_etag(data: bytes) -> str:
    """Return a weak quoted ETag (RFC 9110 §8.8.3.3 safe across identity/gzip)."""
    return 'W/"' + hashlib.sha256(data).hexdigest()[:16] + '"'


def compress_gzip_if_smaller(data: bytes, min_bytes: int = 512, level: int = 5) -> Optional[bytes]:
    """Compress payload with gzip when larger than threshold and compression reduces size."""
    if len(data) < min_bytes:
        return None
    gz = gzip.compress(data, compresslevel=level)
    return gz if len(gz) < len(data) else None


_MATCH_WATCH_FILES = (
    "stats_index.json",
    "tracks.bvbin",
    "tracks.json",
    "entities.bvbin",
    "match.json",
    "meta.json",
)


def _file_stat_sig_str(path_str: str) -> tuple[int, int]:
    try:
        st = os.stat(path_str)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (-1, -1)


def _file_stat_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (-1, -1)


def _sqlite_change_counter(db_path: Path) -> bytes:
    """Read SQLite's 4-byte file change counter (header bytes 24..28) for exact invalidation."""
    try:
        with db_path.open("rb") as fh:
            hdr = fh.read(28)
            return hdr[24:28] if len(hdr) >= 28 else b""
    except OSError:
        return b""


class BasketVisionStatsServer(ThreadingHTTPServer):
    """Multi-threaded loopback HTTP server for BasketVision Companion Stats Panel."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        repo_root: Optional[Union[str, Path]] = None,
        quiet: bool = False,
    ) -> None:
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(
                f"BasketVision Stats Web UI is restricted to local loopback hosts "
                f"{sorted(ALLOWED_LOOPBACK_HOSTS)}; refusing host={host!r}"
            )
        self.bind_host = host
        self.quiet = quiet
        self.repo_root = Path(repo_root).resolve() if repo_root else DEFAULT_REPO_ROOT
        self.engine = StatsEngine(repo_root=self.repo_root)
        self.model_config = load_model_ui_config(self.repo_root)
        self.agent = StatsAgent(self.engine, config=self.model_config)

        self._bridge_lock = threading.Lock()
        self._config_lock = threading.Lock()
        self._batch_export_lock = threading.Lock()
        self._export_locks_guard = threading.Lock()
        self._export_locks: OrderedDict[str, threading.Lock] = OrderedDict()
        self._clip_export_locks_guard = threading.Lock()
        self._clip_export_locks: OrderedDict[str, threading.Lock] = OrderedDict()
        self._max_lock_entries: int = 256

        # Thread-safe stat/change-counter validated response caches (zero stale reads)
        self._cache_lock = threading.Lock()
        self._cache_generation: int = 0
        self._matches_cache: Optional[tuple[Any, list[dict[str, Any]], bytes, Optional[bytes], str]] = None
        self._model_cfg_cache: Optional[tuple[Any, dict[str, Any], bytes, Optional[bytes], str]] = None
        self._query_cache: OrderedDict[tuple[Any, ...], tuple[bytes, Optional[bytes], str]] = OrderedDict()
        self._query_cache_max = 96

        self._allowed_tool_names = frozenset(
            schema["function"]["name"]
            for schema in TOOL_SCHEMAS
            if isinstance(schema, dict)
            and isinstance(schema.get("function"), dict)
            and isinstance(schema["function"].get("name"), str)
        )
        super().__init__((host, port), StatsWebRequestHandler)

    @property
    def bridge_dir(self) -> Path:
        """Return the AgentBridge IPC directory path under ``repo_root``."""
        return self.engine.bridge_dir

    def _get_bounded_lock(
        self,
        guard: threading.Lock,
        store: OrderedDict[str, threading.Lock],
        key: str,
    ) -> threading.Lock:
        with guard:
            lock = store.get(key)
            if lock is not None:
                store.move_to_end(key)
                return lock
            if len(store) >= self._max_lock_entries:
                to_evict = len(store) - self._max_lock_entries + 1
                for old_key, old_lock in list(store.items()):
                    if to_evict <= 0:
                        break
                    if old_lock.acquire(blocking=False):
                        try:
                            del store[old_key]
                            to_evict -= 1
                        finally:
                            old_lock.release()
            lock = threading.Lock()
            store[key] = lock
            return lock

    def get_export_lock(self, clip_id: str) -> threading.Lock:
        """Return a bounded per-clip lock guarding stats export operations."""
        return self._get_bounded_lock(self._export_locks_guard, self._export_locks, clip_id)

    def get_clip_export_lock(self, key: str) -> threading.Lock:
        """Return a bounded per-key lock guarding HTML report or MP4 clip exports."""
        return self._get_bounded_lock(self._clip_export_locks_guard, self._clip_export_locks, key)

    def invalidate_caches(self) -> None:
        """Clear in-memory response caches after mutations or exports."""
        with self._cache_lock:
            self._cache_generation += 1
            self._matches_cache = None
            self._model_cfg_cache = None
            self._query_cache.clear()

    def _current_cache_generation(self) -> int:
        with self._cache_lock:
            return self._cache_generation

    def _db_signature(self, gen: Optional[int] = None) -> tuple[Any, ...]:
        db_path = self.engine.db_path
        wal_path = Path(str(db_path) + "-wal")
        use_gen = self._current_cache_generation() if gen is None else gen
        return (
            use_gen,
            _file_stat_sig(db_path),
            _sqlite_change_counter(db_path),
            _file_stat_sig(wal_path),
        )

    def _matches_signature(self, gen: Optional[int] = None) -> tuple[Any, ...]:
        entries: list[tuple[Any, ...]] = []
        cache_dir_str = str(self.engine.cache_dir)
        try:
            with os.scandir(cache_dir_str) as it:
                dirs = sorted(
                    (e for e in it if e.is_dir() and not e.name.startswith(("_", "."))),
                    key=lambda e: e.name.lower(),
                )
            for d in dirs:
                try:
                    d_mtime = int(d.stat().st_mtime_ns)
                except OSError:
                    d_mtime = -1
                file_sigs = tuple(
                    _file_stat_sig_str(os.path.join(d.path, fname))
                    for fname in _MATCH_WATCH_FILES
                )
                entries.append((d.name, d_mtime, file_sigs))
        except OSError:
            pass
        return (self._db_signature(gen=gen), tuple(entries))

    def get_matches_cached(self) -> tuple[list[dict[str, Any]], bytes, Optional[bytes], str]:
        """Return cached (matches, json_bytes, gzip_bytes, etag) validated by fs + SQLite signatures."""
        gen_before = self._current_cache_generation()
        sig_before = self._matches_signature(gen=gen_before)
        with self._cache_lock:
            cached = self._matches_cache
            if cached is not None and cached[0] == sig_before:
                return cached[1], cached[2], cached[3], cached[4]

        matches = self.engine.discover_matches()
        payload = {"ok": True, "matches": matches, "count": len(matches)}
        raw = encode_json_fast(payload)
        gz = compress_gzip_if_smaller(raw)
        etag = compute_etag(raw)
        sig_after = self._matches_signature(gen=gen_before)
        with self._cache_lock:
            if self._cache_generation == gen_before:
                self._matches_cache = (sig_after, matches, raw, gz, etag)
        return matches, raw, gz, etag

    def _clip_stats_sig(self, clip_id: Optional[str]) -> tuple[Any, ...]:
        if not clip_id:
            return ()
        base = self.engine.cache_dir / clip_id
        return (
            _file_stat_sig(base / "stats_index.json"),
            _file_stat_sig(base / "annotations.json"),
        )

    def _query_cache_get(self, key: tuple[Any, ...]) -> Optional[tuple[bytes, Optional[bytes], str]]:
        with self._cache_lock:
            hit = self._query_cache.get(key)
            if hit is not None:
                self._query_cache.move_to_end(key)
            return hit

    def _query_cache_put_if_gen(
        self,
        expected_gen: int,
        key: tuple[Any, ...],
        value: tuple[bytes, Optional[bytes], str],
    ) -> None:
        with self._cache_lock:
            if self._cache_generation != expected_gen:
                return
            self._query_cache[key] = value
            self._query_cache.move_to_end(key)
            while len(self._query_cache) > self._query_cache_max:
                self._query_cache.popitem(last=False)

    def run_preset_encoded(
        self, clip_id: Optional[str], preset_id: str, params: dict[str, Any]
    ) -> tuple[bytes, Optional[bytes], str, bool]:
        """Run a preset, reusing pre-serialized cached bytes for read-only deterministic queries."""
        cacheable = preset_id in READONLY_PRESETS
        params_key = ""
        gen_before = 0
        is_cross = (preset_id == "cross_match") or (not clip_id)
        if cacheable:
            try:
                params_key = json.dumps(params, sort_keys=True, separators=(",", ":"))
            except TypeError:
                cacheable = False
            else:
                gen_before = self._current_cache_generation()
                db_sig = self._db_signature(gen=gen_before)
                clip_sig = self._matches_signature(gen=gen_before) if is_cross else self._clip_stats_sig(clip_id)
                cache_key = ("preset", preset_id, clip_id or "", params_key, db_sig, clip_sig)
                hit = self._query_cache_get(cache_key)
                if hit is not None:
                    return hit[0], hit[1], hit[2], True

        result = self.agent.run_preset(clip_id, preset_id, params=params)
        raw = encode_json_fast(result)
        gz = compress_gzip_if_smaller(raw)
        etag = compute_etag(raw)
        if cacheable and result.get("ok") is True:
            post_db_sig = self._db_signature(gen=gen_before)
            post_clip_sig = self._matches_signature(gen=gen_before) if is_cross else self._clip_stats_sig(clip_id)
            post_key = ("preset", preset_id, clip_id or "", params_key, post_db_sig, post_clip_sig)
            self._query_cache_put_if_gen(gen_before, post_key, (raw, gz, etag))
        return raw, gz, etag, False

    def call_tool_encoded(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> tuple[bytes, Optional[bytes], str, bool]:
        """Run a StatsEngine tool, caching read-only deterministic tool responses."""
        cacheable = tool_name in READONLY_TOOLS
        args_key = ""
        gen_before = 0
        cid_raw = arguments.get("clip_id")
        cid_str = str(cid_raw) if isinstance(cid_raw, str) and cid_raw.lower() != "all" else None
        is_cross = (
            tool_name in ("compare_across_matches", "list_cached_matches")
            or not cid_str
            or bool(arguments.get("clip_ids"))
        )
        if cacheable:
            try:
                args_key = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
            except TypeError:
                cacheable = False
            else:
                gen_before = self._current_cache_generation()
                db_sig = self._db_signature(gen=gen_before)
                clip_sig = self._matches_signature(gen=gen_before) if is_cross else self._clip_stats_sig(cid_str)
                cache_key = ("tool", tool_name, args_key, db_sig, clip_sig)
                hit = self._query_cache_get(cache_key)
                if hit is not None:
                    return hit[0], hit[1], hit[2], True

        result = self.engine.call_tool(tool_name, arguments)
        raw = encode_json_fast({"ok": True, "tool": tool_name, "result": result})
        gz = compress_gzip_if_smaller(raw)
        etag = compute_etag(raw)
        if cacheable:
            post_db_sig = self._db_signature(gen=gen_before)
            post_clip_sig = self._matches_signature(gen=gen_before) if is_cross else self._clip_stats_sig(cid_str)
            post_key = ("tool", tool_name, args_key, post_db_sig, post_clip_sig)
            self._query_cache_put_if_gen(gen_before, post_key, (raw, gz, etag))
        return raw, gz, etag, False

    def read_desktop_state(self) -> dict[str, Any]:
        """Read desktop_state.json + desktop_ack.json and compute Online/Standby/Offline."""
        now_ms = _now_epoch_ms()
        state_path = self.bridge_dir / "desktop_state.json"
        ack_path = self.bridge_dir / "desktop_ack.json"
        state = _read_json_safe(state_path)
        ack = _read_json_safe(ack_path)

        online = False
        status = "offline"
        age_ms: Optional[int] = None
        enriched_state: Optional[dict[str, Any]] = None

        if state is not None:
            enriched_state = dict(state)
            updated_raw = state.get("updatedAtEpochMs")
            updated_ms: Optional[int] = None
            if isinstance(updated_raw, (int, float)) and not isinstance(updated_raw, bool) and math.isfinite(updated_raw):
                updated_ms = int(updated_raw)
            if updated_ms is not None and updated_ms > 0:
                raw_age = now_ms - updated_ms
                age_ms = max(0, raw_age)
                if -5000 <= raw_age <= DESKTOP_ONLINE_WINDOW_MS:
                    online = True
                    status = "online"
                elif -5000 <= raw_age <= DESKTOP_STANDBY_WINDOW_MS:
                    status = "standby"
                else:
                    status = "offline"
            else:
                try:
                    mtime_ms = int(state_path.stat().st_mtime * 1000)
                    raw_age = now_ms - mtime_ms
                    age_ms = max(0, raw_age)
                    if -5000 <= raw_age <= DESKTOP_ONLINE_WINDOW_MS:
                        online = True
                        status = "online"
                    elif -5000 <= raw_age <= DESKTOP_STANDBY_WINDOW_MS:
                        status = "standby"
                except OSError:
                    pass

            frame_idx = state.get("frameIndex", 0)
            fps = state.get("fps", 0.0)
            try:
                fi_int = int(frame_idx)
                fps_f = float(fps)
            except (TypeError, ValueError):
                fi_int = 0
                fps_f = 0.0
            enriched_state["timeStr"] = _format_time_mmss(fi_int, fps_f)

        return {
            "ok": True,
            "online": online,
            "status": status,
            "ageMs": age_ms,
            "onlineThresholdMs": DESKTOP_ONLINE_WINDOW_MS,
            "state": enriched_state,
            "ack": ack,
            "serverTimeEpochMs": now_ms,
        }

    def write_desktop_command(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate and atomically write desktop_command.json for MiniProject.exe AgentBridge."""
        raw_action = body.get("action")
        if not isinstance(raw_action, str) or raw_action.strip() not in ALLOWED_DESKTOP_ACTIONS:
            raise BadRequestError(
                f"Invalid desktop action: {raw_action!r}. Allowed: {sorted(ALLOWED_DESKTOP_ACTIONS)}"
            )
        action = raw_action.strip()

        raw_cmd_id = body.get("commandId") or body.get("command_id")
        if raw_cmd_id is not None:
            if not isinstance(raw_cmd_id, str) or not raw_cmd_id.strip() or len(raw_cmd_id.strip()) > 128:
                raise BadRequestError("commandId must be a non-empty string (<= 128 chars)")
            command_id = raw_cmd_id.strip()
        else:
            command_id = f"cmd-{_now_epoch_ms()}-{uuid.uuid4().hex[:8]}"

        cmd: dict[str, Any] = {
            "schemaVersion": 1,
            "commandId": command_id,
            "issuedAtEpochMs": _now_epoch_ms(),
            "action": action,
        }

        raw_clip_id = body.get("clipId") if "clipId" in body else body.get("clip_id")
        if raw_clip_id is not None and str(raw_clip_id).strip() != "":
            cmd["clipId"] = _validate_clip_id_strict(str(raw_clip_id), self.engine)

        raw_frame = body.get("frameIndex") if "frameIndex" in body else body.get("frame_index")
        raw_sid = body.get("selectSid") if "selectSid" in body else body.get("select_sid")
        has_pause = "pause" in body and body.get("pause") is not None

        if action == "seek":
            if raw_frame is None:
                raise BadRequestError("Action 'seek' requires integer 'frameIndex'")
            frame_idx = _coerce_int(raw_frame, "frameIndex")
            if frame_idx < 0:
                raise BadRequestError("Field 'frameIndex' must be >= 0")
            cmd["frameIndex"] = frame_idx
            if raw_sid is not None:
                sid = _coerce_int(raw_sid, "selectSid")
                if sid < -1:
                    raise BadRequestError("Field 'selectSid' must be >= -1")
                cmd["selectSid"] = sid
            cmd["pause"] = _coerce_bool(body["pause"], "pause") if has_pause else True

        elif action == "select_player":
            if raw_sid is None:
                raise BadRequestError("Action 'select_player' requires integer 'selectSid'")
            sid = _coerce_int(raw_sid, "selectSid")
            if sid < -1:
                raise BadRequestError("Field 'selectSid' must be >= -1")
            cmd["selectSid"] = sid

        elif action == "switch_clip":
            if "clipId" not in cmd:
                raise BadRequestError("Action 'switch_clip' requires 'clipId'")

        elif action == "play_pause":
            if has_pause:
                cmd["pause"] = _coerce_bool(body["pause"], "pause")

        cmd_path = self.bridge_dir / "desktop_command.json"
        with self._bridge_lock:
            _atomic_write_json(cmd_path, cmd)

        desktop_info = self.read_desktop_state()
        return {
            "ok": True,
            "commandId": command_id,
            "command": cmd,
            "desktopOnline": desktop_info["online"],
            "desktopStatus": desktop_info["status"],
        }

    def get_model_config_encoded(self) -> tuple[bytes, Optional[bytes], str]:
        """Return stat-validated cached (json_bytes, gzip_bytes, etag) for /api/model/config."""
        cfg_path = self.bridge_dir / "model_ui_config.json"
        gen_before = self._current_cache_generation()
        sig_before = (gen_before, _file_stat_sig(cfg_path))
        with self._cache_lock:
            cached = self._model_cfg_cache
            if cached is not None and cached[0] == sig_before:
                return cached[2], cached[3], cached[4]

        payload = self.get_model_config_payload()
        raw = encode_json_fast(payload)
        gz = compress_gzip_if_smaller(raw)
        etag = compute_etag(raw)
        sig_after = (gen_before, _file_stat_sig(cfg_path))
        with self._cache_lock:
            if self._cache_generation == gen_before:
                self._model_cfg_cache = (sig_after, payload, raw, gz, etag)
        return raw, gz, etag

    def get_model_config_payload(self) -> dict[str, Any]:
        """Return persisted local model UI config along with runtime and preset catalogs."""
        with self._config_lock:
            cfg = load_model_ui_config(self.repo_root)
            self.model_config = cfg
            self.agent.config = cfg
        return {
            "ok": True,
            "config": cfg.to_dict(),
            "runtimePresets": MODEL_RUNTIME_PRESETS,
            "recommendedModels": RECOMMENDED_MODELS,
            "presets": PRESET_CATALOG,
            "backendStatus": "deferred_ui_preview",
            "inferenceEnabled": False,
        }

    def _validate_model_config_dict(
        self, base_dict: dict[str, Any], updates: dict[str, Any]
    ) -> ModelConfig:
        """Merge and strictly validate local model UI configuration (zero network)."""
        key_map = {
            "runtime": "runtime",
            "model": "model",
            "base_url": "base_url",
            "baseUrl": "base_url",
            "temperature": "temperature",
            "max_tool_steps": "max_tool_steps",
            "maxToolSteps": "max_tool_steps",
            "max_tokens": "max_tokens",
            "maxTokens": "max_tokens",
            "language": "language",
        }
        normalized = dict(base_dict)
        for src_key, dst_key in key_map.items():
            if src_key in updates and updates[src_key] is not None:
                normalized[dst_key] = updates[src_key]

        runtime = str(normalized.get("runtime", "ollama")).strip().lower()
        if runtime not in MODEL_RUNTIME_PRESETS:
            raise BadRequestError(
                f"Unsupported runtime {runtime!r}; allowed: {sorted(MODEL_RUNTIME_PRESETS.keys())}"
            )
        normalized["runtime"] = runtime

        model_name = str(normalized.get("model", "")).strip()
        if not model_name or len(model_name) > 128 or any(ord(c) < 32 for c in model_name):
            raise BadRequestError("Model name must be 1..128 printable characters")
        normalized["model"] = model_name

        base_url = str(normalized.get("base_url", "")).strip()
        if not base_url:
            base_url = str(MODEL_RUNTIME_PRESETS[runtime].get("default_base_url", ""))
        if any(c.isspace() or ord(c) < 32 for c in base_url):
            raise BadRequestError("base_url must not contain whitespace or control characters")
        parsed_url = urllib.parse.urlsplit(base_url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise BadRequestError("base_url must be a valid http:// or https:// URL")
        normalized["base_url"] = base_url

        raw_temp = normalized.get("temperature", 0.2)
        if isinstance(raw_temp, bool):
            raise BadRequestError("temperature must be a number")
        try:
            temp = float(raw_temp)
        except (TypeError, ValueError) as exc:
            raise BadRequestError("temperature must be a number") from exc
        if not math.isfinite(temp) or temp < 0.0 or temp > 2.0:
            raise BadRequestError("temperature must be between 0.0 and 2.0")
        normalized["temperature"] = round(temp, 3)

        max_steps = _coerce_int(normalized.get("max_tool_steps", 5), "max_tool_steps")
        if max_steps < 1 or max_steps > 12:
            raise BadRequestError("max_tool_steps must be between 1 and 12")
        normalized["max_tool_steps"] = max_steps

        if "max_tokens" in normalized and normalized["max_tokens"] is not None:
            max_toks = _coerce_int(normalized["max_tokens"], "max_tokens")
            if max_toks < 128 or max_toks > 8192:
                raise BadRequestError("max_tokens must be between 128 and 8192")
            normalized["max_tokens"] = max_toks

        if "language" in normalized and normalized["language"] is not None:
            lang = str(normalized["language"]).strip().lower()
            if lang not in ("zh", "en", "bilingual"):
                raise BadRequestError("language must be one of: zh, en, bilingual")
            normalized["language"] = lang

        # Strictly lock backend deferred status per user requirement
        normalized["backend_status"] = "deferred_ui_preview"
        normalized["inference_enabled"] = False

        cfg = ModelConfig.from_dict(normalized)
        cfg.backend_status = "deferred_ui_preview"
        cfg.inference_enabled = False
        return cfg

    def resolve_chat_model_config(self, override_raw: Any) -> ModelConfig:
        """Snapshot persisted model config safely and validate optional per-request overrides."""
        with self._config_lock:
            base_dict = self.model_config.to_dict()
        if override_raw is None:
            return ModelConfig.from_dict(base_dict)
        if not isinstance(override_raw, dict):
            raise BadRequestError("'model_config' must be a JSON object")
        return self._validate_model_config_dict(base_dict, override_raw)

    def update_model_config(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate & save local model UI configuration (strictly zero outbound HTTP)."""
        with self._config_lock:
            current = load_model_ui_config(self.repo_root).to_dict()
            cfg = self._validate_model_config_dict(current, body)
            saved = save_model_ui_config(self.repo_root, cfg)
            self.model_config = saved
            self.agent.config = saved
        with self._cache_lock:
            self._cache_generation += 1
            self._model_cfg_cache = None

        return {
            "ok": True,
            "config": saved.to_dict(),
            "backendStatus": "deferred_ui_preview",
            "inferenceEnabled": False,
            "message": "UI model configuration saved locally (inference backend deferred).",
        }


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> BasketVisionStatsServer:
    """Create a loopback-bound BasketVision Companion Web server.

    Supports ``port=0`` for clean ephemeral-port testing.
    """
    return BasketVisionStatsServer(host=host, port=port, repo_root=repo_root, quiet=quiet)
