"""HTTP/1.1 request handler and HTML template loader for BasketVision Companion Web UI."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from .security import (
    ALLOWED_LOOPBACK_HOSTS,
    BYTE_RANGE_RE,
    EXPORT_MIME_TYPES,
    MAX_REQUEST_BODY_BYTES,
    SAFE_CARD_FILENAME_RE,
    SAFE_CLIP_FILENAME_RE,
    SAFE_EXPORT_FILENAME_RE,
    BadRequestError,
    ForbiddenError,
    LengthRequiredError,
    PayloadTooLargeError,
    _coerce_bool,
    _extract_host_without_port,
    _now_epoch_ms,
    _resolve_safe_static_file,
    _sanitize_json_value,
    _strict_bool_field,
    _strict_int_field,
    _validate_clip_id_strict,
)

if TYPE_CHECKING:
    from .server import BasketVisionStatsServer

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
SAFE_STATIC_ASSET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.(css|js|svg|png)$", re.IGNORECASE)
STATIC_MIME_TYPES: dict[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}

INDEX_HTML: str = (
    Path(__file__).resolve().parent / "templates" / "companion_index.html"
).read_text(encoding="utf-8")
_INDEX_HTML_BYTES: bytes = INDEX_HTML.encode("utf-8")
_INDEX_HTML_GZIP: bytes = gzip.compress(_INDEX_HTML_BYTES, compresslevel=6)
_INDEX_HTML_ETAG: str = 'W/"' + hashlib.sha256(_INDEX_HTML_BYTES).hexdigest()[:16] + '"'


def _accepts_gzip(accept_encoding: Optional[str]) -> bool:
    """Return True if client's Accept-Encoding header permits gzip."""
    if not accept_encoding:
        return False
    for part in accept_encoding.split(","):
        token = part.strip().lower()
        if not token:
            continue
        pieces = [p.strip() for p in token.split(";")]
        if pieces[0] != "gzip":
            continue
        q_val = 1.0
        for param in pieces[1:]:
            if param.startswith("q="):
                try:
                    q_val = float(param[2:])
                except ValueError:
                    q_val = 0.0
        if q_val > 0.0:
            return True
    return False


def _if_none_match_hit(if_none_match: Optional[str], etag: Optional[str]) -> bool:
    """Return True if If-None-Match matches the strong/weak ETag."""
    if not if_none_match or not etag:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:].strip()
    for part in if_none_match.split(","):
        cand = part.strip()
        if cand == "*":
            return True
        if cand.startswith("W/"):
            cand = cand[2:].strip()
        if cand == target:
            return True
    return False


def _encode_json_bytes(payload: Any) -> bytes:
    """Fast compact RFC-8259 JSON encoder with NaN/Inf/Path sanitization fallback."""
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


class StatsWebRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 request handler for BasketVision Companion Web UI & REST API."""

    protocol_version = "HTTP/1.1"
    timeout = 15.0
    server: BasketVisionStatsServer

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (TimeoutError, socket.timeout):
            self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        msg = format % args
        sys.stderr.write(f"[stats_web] {self.address_string()} - {msg}\n")

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: Optional[dict[str, str]] = None,
        head_only: bool = False,
        etag: Optional[str] = None,
        allow_gzip: bool = False,
        precompressed_gzip: Optional[bytes] = None,
    ) -> None:
        try:
            wire_etag = etag
            if wire_etag and allow_gzip and not wire_etag.startswith("W/"):
                wire_etag = f"W/{wire_etag}"

            if status == HTTPStatus.OK and wire_etag and _if_none_match_hit(self.headers.get("If-None-Match"), wire_etag):
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", wire_etag)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                if allow_gzip:
                    self.send_header("Vary", "Accept-Encoding")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                return

            payload = body
            use_gzip = False
            if allow_gzip and len(body) >= 512 and _accepts_gzip(self.headers.get("Accept-Encoding")):
                gz = precompressed_gzip if precompressed_gzip is not None else gzip.compress(body, compresslevel=4)
                if len(gz) < len(body):
                    payload = gz
                    use_gzip = True

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            if wire_etag:
                self.send_header("ETag", wire_etag)
            if allow_gzip:
                self.send_header("Vary", "Accept-Encoding")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if not head_only and payload:
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
            self.close_connection = True

    def _send_json_encoded(
        self,
        status: int,
        encoded: bytes,
        head_only: bool = False,
        etag: Optional[str] = None,
        precompressed_gzip: Optional[bytes] = None,
        cache_control: str = "no-store",
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        hdrs = {"Cache-Control": cache_control}
        if extra_headers:
            hdrs.update(extra_headers)
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            encoded,
            extra_headers=hdrs,
            head_only=head_only,
            etag=etag,
            allow_gzip=True,
            precompressed_gzip=precompressed_gzip,
        )

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        head_only: bool = False,
        etag: Optional[str] = None,
        cache_control: str = "no-store",
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        encoded = _encode_json_bytes(payload)
        self._send_json_encoded(
            status,
            encoded,
            head_only=head_only,
            etag=etag,
            cache_control=cache_control,
            extra_headers=extra_headers,
        )

    def _send_error_json(self, status: int, message: str, detail: Optional[str] = None) -> None:
        payload: dict[str, Any] = {"ok": False, "error": message}
        if detail:
            payload["detail"] = detail
        self._send_json(status, payload)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        transfer_enc = self.headers.get("Transfer-Encoding")
        if raw_len is None or raw_len.strip() == "":
            if transfer_enc is not None and transfer_enc.strip():
                raise LengthRequiredError(
                    "Transfer-Encoding without Content-Length is not supported; provide Content-Length"
                )
            return {}
        try:
            length = int(raw_len.strip())
        except ValueError as exc:
            raise BadRequestError("Invalid Content-Length header") from exc
        if length < 0:
            raise BadRequestError("Negative Content-Length header")
        if length > MAX_REQUEST_BODY_BYTES:
            raise PayloadTooLargeError(
                f"Request body too large ({length} bytes > {MAX_REQUEST_BODY_BYTES} byte limit)"
            )
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        try:
            decoded = raw.decode("utf-8")
            parsed = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Malformed JSON request body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise BadRequestError("JSON request body must be an object")
        return parsed

    def _split_raw_path(self) -> tuple[str, dict[str, list[str]]]:
        parsed = urllib.parse.urlsplit(self.path)
        return parsed.path, urllib.parse.parse_qs(parsed.query)

    def _validate_request_origin_and_host(self, is_write: bool) -> None:
        host_hdr = self.headers.get("Host")
        if host_hdr is not None:
            if not host_hdr.strip():
                raise ForbiddenError("Disallowed empty Host header")
            host_only = _extract_host_without_port(host_hdr)
            if host_only not in ALLOWED_LOOPBACK_HOSTS:
                raise ForbiddenError("Disallowed Host header")
        elif is_write or str(getattr(self, "request_version", "")).upper() >= "HTTP/1.1":
            raise ForbiddenError("Missing Host header")

        origin_hdr = self.headers.get("Origin")
        if origin_hdr is not None and origin_hdr.strip():
            parsed_origin = urllib.parse.urlsplit(origin_hdr.strip())
            origin_host = (parsed_origin.hostname or "").lower()
            if (
                parsed_origin.scheme.lower() not in ("http", "https")
                or origin_host not in ALLOWED_LOOPBACK_HOSTS
            ):
                raise ForbiddenError("Cross-origin request rejected")

        if is_write:
            fetch_site = self.headers.get("Sec-Fetch-Site")
            if fetch_site is not None and fetch_site.strip().lower() == "cross-site":
                raise ForbiddenError("Cross-site POST request rejected")

    def do_HEAD(self) -> None:
        """Serve HTTP HEAD requests using the GET dispatcher without a response body."""
        self._dispatch_get(head_only=True)

    def do_GET(self) -> None:
        """Serve HTTP GET requests for the web dashboard, REST data, and static assets."""
        self._dispatch_get(head_only=False)

    def _send_video_range(
        self,
        target: Path,
        query: dict[str, list[str]],
        head_only: bool = False,
    ) -> None:
        """Serve an MP4 file with ``Accept-Ranges: bytes`` and full HTTP 206 Range support."""
        dl_vals = query.get("download", [])
        force_dl = any(v.strip().lower() in ("1", "true", "yes") for v in dl_vals)
        range_hdr = self.headers.get("Range")

        with target.open("rb") as fh:
            file_size = int(os.fstat(fh.fileno()).st_size)
            start = 0
            end = file_size - 1
            status = HTTPStatus.OK

            if range_hdr is not None and range_hdr.strip():
                m = BYTE_RANGE_RE.fullmatch(range_hdr)
                if not m or file_size <= 0 or (m.group(1) == "" and m.group(2) == ""):
                    self._send_bytes(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        "application/json; charset=utf-8",
                        b'{"ok":false,"error":"Invalid Range header"}',
                        extra_headers={
                            "Accept-Ranges": "bytes",
                            "Content-Range": f"bytes */{file_size}",
                        },
                        head_only=head_only,
                    )
                    return
                s_raw, e_raw = m.group(1), m.group(2)
                if s_raw == "":
                    suffix_len = int(e_raw)
                    if suffix_len <= 0:
                        self._send_bytes(
                            HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                            "application/json; charset=utf-8",
                            b'{"ok":false,"error":"Range not satisfiable"}',
                            extra_headers={
                                "Accept-Ranges": "bytes",
                                "Content-Range": f"bytes */{file_size}",
                            },
                            head_only=head_only,
                        )
                        return
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(s_raw)
                    end = int(e_raw) if e_raw != "" else (file_size - 1)
                    if start >= file_size or start > end:
                        self._send_bytes(
                            HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                            "application/json; charset=utf-8",
                            b'{"ok":false,"error":"Range not satisfiable"}',
                            extra_headers={
                                "Accept-Ranges": "bytes",
                                "Content-Range": f"bytes */{file_size}",
                            },
                            head_only=head_only,
                        )
                        return
                    end = min(end, file_size - 1)
                status = HTTPStatus.PARTIAL_CONTENT

            content_len = max(0, end - start + 1) if file_size > 0 else 0
            if not head_only and content_len > 0:
                fh.seek(start)
            try:
                self.send_response(status)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(content_len))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=300")
                self.send_header("Connection", "close")
                if status == HTTPStatus.PARTIAL_CONTENT:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                if force_dl:
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.end_headers()
                if not head_only and content_len > 0:
                    remaining = content_len
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, socket.timeout):
                self.close_connection = True

    def _dispatch_get(self, head_only: bool = False) -> None:
        t_req = time.perf_counter()
        try:
            self._validate_request_origin_and_host(is_write=False)
            raw_path, query = self._split_raw_path()

            if raw_path in ("/", "/index.html"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    _INDEX_HTML_BYTES,
                    extra_headers={
                        "Cache-Control": "no-cache",
                        "Content-Security-Policy": (
                            "default-src 'self'; "
                            "script-src 'self'; "
                            "style-src 'self' 'unsafe-inline'; "
                            "img-src 'self' data:; "
                            "media-src 'self'; "
                            "connect-src 'self'; "
                            "frame-ancestors 'none'"
                        ),
                    },
                    head_only=head_only,
                    etag=_INDEX_HTML_ETAG,
                    allow_gzip=True,
                    precompressed_gzip=_INDEX_HTML_GZIP,
                )
                return

            if raw_path.startswith("/static/"):
                raw_filename = raw_path[len("/static/") :]
                target = _resolve_safe_static_file(
                    STATIC_DIR,
                    raw_filename,
                    SAFE_STATIC_ASSET_RE,
                    "static",
                )
                try:
                    with target.open("rb") as fh:
                        st = os.fstat(fh.fileno())
                        etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
                        mime = STATIC_MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                        if _if_none_match_hit(self.headers.get("If-None-Match"), etag):
                            body = b""
                        else:
                            body = fh.read()
                except (FileNotFoundError, IsADirectoryError):
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Static asset not found: {target.name}")
                    return
                except PermissionError:
                    if not target.is_file():
                        self._send_error_json(HTTPStatus.NOT_FOUND, f"Static asset not found: {target.name}")
                        return
                    raise
                self._send_bytes(
                    HTTPStatus.OK,
                    mime,
                    body,
                    extra_headers={"Cache-Control": "no-cache"},
                    head_only=head_only,
                    etag=etag,
                    allow_gzip=target.suffix.lower() in (".css", ".js", ".svg"),
                )
                return

            if raw_path == "/api/health":
                desktop = self.server.read_desktop_state()
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "basketvision-stats-web",
                        "version": 1,
                        "host": self.server.bind_host,
                        "port": self.server.server_port,
                        "repoRoot": str(self.server.repo_root),
                        "llmMode": "ui_preview_deferred",
                        "inferenceEnabled": False,
                        "desktopOnline": desktop["online"],
                        "desktopStatus": desktop["status"],
                        "serverTimeEpochMs": _now_epoch_ms(),
                    },
                    head_only=head_only,
                    extra_headers={"X-Response-Time-Ms": elapsed_ms},
                )
                return

            if raw_path == "/api/matches":
                _matches, raw_bytes, gz_bytes, etag = self.server.get_matches_cached()
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json_encoded(
                    HTTPStatus.OK,
                    raw_bytes,
                    head_only=head_only,
                    etag=etag,
                    precompressed_gzip=gz_bytes,
                    cache_control="no-cache",
                    extra_headers={"X-Response-Time-Ms": elapsed_ms},
                )
                return

            if raw_path.startswith("/api/matches/") and raw_path.endswith("/annotations"):
                middle = raw_path[len("/api/matches/") : -len("/annotations")]
                clip_id = _validate_clip_id_strict(middle, self.server.engine)
                ann = self.server.engine.get_clip_annotations(clip_id)
                raw_bytes = _encode_json_bytes(ann)
                etag = 'W/"' + hashlib.sha256(raw_bytes).hexdigest()[:16] + '"'
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json_encoded(
                    HTTPStatus.OK,
                    raw_bytes,
                    head_only=head_only,
                    etag=etag,
                    cache_control="no-cache",
                    extra_headers={"X-Response-Time-Ms": elapsed_ms},
                )
                return

            if raw_path == "/api/model/config":
                raw_bytes, gz_bytes, etag = self.server.get_model_config_encoded()
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json_encoded(
                    HTTPStatus.OK,
                    raw_bytes,
                    head_only=head_only,
                    etag=etag,
                    precompressed_gzip=gz_bytes,
                    cache_control="no-cache",
                    extra_headers={"X-Response-Time-Ms": elapsed_ms},
                )
                return

            if raw_path == "/api/desktop/state":
                state_payload = self.server.read_desktop_state()
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json(
                    HTTPStatus.OK,
                    state_payload,
                    head_only=head_only,
                    extra_headers={"X-Response-Time-Ms": elapsed_ms},
                )
                return

            if raw_path.startswith("/api/card/"):
                raw_filename = raw_path[len("/api/card/") :]
                target = _resolve_safe_static_file(
                    self.server.engine.cards_dir,
                    raw_filename,
                    SAFE_CARD_FILENAME_RE,
                    "card",
                )
                try:
                    with target.open("rb") as fh:
                        st = os.fstat(fh.fileno())
                        etag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
                        if _if_none_match_hit(self.headers.get("If-None-Match"), etag):
                            body = b""
                        else:
                            body = fh.read()
                except (FileNotFoundError, IsADirectoryError):
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Card not found: {target.name}")
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    "image/png",
                    body,
                    extra_headers={"Cache-Control": "private, max-age=30"},
                    head_only=head_only,
                    etag=etag,
                )
                return

            if raw_path.startswith("/api/export/"):
                raw_filename = raw_path[len("/api/export/") :]
                target = _resolve_safe_static_file(
                    self.server.engine.stats_exports_dir,
                    raw_filename,
                    SAFE_EXPORT_FILENAME_RE,
                    "export",
                )
                ext = target.suffix.lower()
                mime = EXPORT_MIME_TYPES.get(ext, "application/octet-stream")
                extra_hdrs: dict[str, str] = {"Cache-Control": "no-store"}
                if ext == ".html":
                    extra_hdrs["Content-Security-Policy"] = (
                        "default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
                    )
                    dl_vals = query.get("download", [])
                    force_dl = any(v.strip().lower() in ("1", "true", "yes") for v in dl_vals)
                    disp = "attachment" if force_dl else "inline"
                    extra_hdrs["Content-Disposition"] = f'{disp}; filename="{target.name}"'
                else:
                    extra_hdrs["Content-Disposition"] = f'attachment; filename="{target.name}"'
                try:
                    with target.open("rb") as fh:
                        st = os.fstat(fh.fileno())
                        etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
                        if _if_none_match_hit(self.headers.get("If-None-Match"), etag):
                            body = b""
                        else:
                            body = fh.read()
                except (FileNotFoundError, IsADirectoryError):
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Export file not found: {target.name}")
                    return
                self._send_bytes(
                    HTTPStatus.OK,
                    mime,
                    body,
                    extra_headers=extra_hdrs,
                    head_only=head_only,
                    etag=etag,
                    allow_gzip=True,
                )
                return

            if raw_path.startswith("/api/clip/"):
                raw_filename = raw_path[len("/api/clip/") :]
                target = _resolve_safe_static_file(
                    self.server.engine.clips_exports_dir,
                    raw_filename,
                    SAFE_CLIP_FILENAME_RE,
                    "clip",
                )
                try:
                    self._send_video_range(target, query, head_only=head_only)
                except (FileNotFoundError, IsADirectoryError):
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Clip file not found: {target.name}")
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {raw_path}")
        except (TimeoutError, socket.timeout):
            self.close_connection = True
        except ForbiddenError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except BadRequestError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except Exception as exc:
            if not getattr(self.server, "quiet", False):
                sys.stderr.write(f"[stats_web] unhandled GET error: {exc}\n")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error")

    def do_POST(self) -> None:
        """Serve HTTP POST REST endpoints for presets, tools, chat, exports, and desktop IPC."""
        t_req = time.perf_counter()
        try:
            self._validate_request_origin_and_host(is_write=True)
            raw_path, _query = self._split_raw_path()

            # Match export: POST /api/matches/<clip_id>/export
            if raw_path.startswith("/api/matches/") and raw_path.endswith("/export"):
                middle = raw_path[len("/api/matches/") : -len("/export")]
                clip_id = _validate_clip_id_strict(middle, self.server.engine)
                body = self._read_json_body()
                force = _coerce_bool(body["force"], "force") if "force" in body and body["force"] is not None else True
                timeout_sec = 120.0
                if "timeoutSec" in body or "timeout_sec" in body:
                    raw_to = body.get("timeoutSec", body.get("timeout_sec"))
                    if raw_to is not None:
                        if isinstance(raw_to, bool):
                            raise BadRequestError("timeoutSec must be numeric")
                        try:
                            timeout_sec = float(raw_to)
                        except (TypeError, ValueError) as exc:
                            raise BadRequestError("timeoutSec must be numeric") from exc
                        if not math.isfinite(timeout_sec) or timeout_sec <= 0 or timeout_sec > 600:
                            raise BadRequestError("timeoutSec must be in (0, 600]")

                clip_lock = self.server.get_export_lock(clip_id)
                t0 = time.monotonic()
                with clip_lock:
                    export_res = self.server.engine.ensure_exported(
                        clip_id, force=force, timeout_sec=timeout_sec
                    )
                self.server.invalidate_caches()
                elapsed_ms = int(round((time.monotonic() - t0) * 1000))
                matches, _raw, _gz, _etag = self.server.get_matches_cached()
                match_entry = next((m for m in matches if m.get("clipId") == clip_id), None)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "clipId": clip_id,
                        "elapsedMs": elapsed_ms,
                        "export": export_res,
                        "match": match_entry,
                    },
                )
                return

            if raw_path == "/api/preset":
                body = self._read_json_body()
                preset_id = body.get("preset_id") or body.get("presetId")
                if not isinstance(preset_id, str) or not preset_id.strip():
                    raise BadRequestError("Missing 'preset_id'")
                preset_id = preset_id.strip()

                raw_clip_id = body.get("clip_id") if "clip_id" in body else body.get("clipId")
                clip_id: Optional[str] = None
                if raw_clip_id is not None and str(raw_clip_id).strip() != "":
                    clip_id = _validate_clip_id_strict(str(raw_clip_id), self.server.engine)

                params = body.get("params")
                if params is None:
                    params = {}
                if not isinstance(params, dict):
                    raise BadRequestError("'params' must be a JSON object")

                raw_bytes, gz_bytes, _etag, cache_hit = self.server.run_preset_encoded(
                    clip_id, preset_id, params=params
                )
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json_encoded(
                    HTTPStatus.OK,
                    raw_bytes,
                    precompressed_gzip=gz_bytes,
                    extra_headers={
                        "X-Response-Time-Ms": elapsed_ms,
                        "X-Cache": "HIT" if cache_hit else "MISS",
                    },
                )
                return

            if raw_path == "/api/tool":
                body = self._read_json_body()
                tool_name = body.get("name") or body.get("tool")
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise BadRequestError("Missing tool 'name'")
                tool_name = tool_name.strip()
                if tool_name not in self.server._allowed_tool_names:
                    raise BadRequestError(
                        f"Unknown or disallowed tool: {tool_name!r}"
                    )
                arguments = body.get("arguments")
                if arguments is None:
                    arguments = body.get("args", {})
                if not isinstance(arguments, dict):
                    raise BadRequestError("'arguments' must be a JSON object")

                # Validate clip_id / clip_ids early when provided
                if "clip_id" in arguments and arguments["clip_id"] is not None:
                    raw_cid = str(arguments["clip_id"]).strip()
                    if raw_cid and raw_cid.lower() != "all":
                        arguments = dict(arguments)
                        arguments["clip_id"] = _validate_clip_id_strict(raw_cid, self.server.engine)
                if "clip_ids" in arguments and arguments["clip_ids"] is not None:
                    raw_cids = arguments["clip_ids"]
                    if not isinstance(raw_cids, list):
                        raise BadRequestError("'clip_ids' must be a list of clip IDs")
                    validated_ids: list[str] = []
                    for item in raw_cids:
                        if not isinstance(item, str) or not item.strip():
                            raise BadRequestError("Each item in 'clip_ids' must be a non-empty string")
                        validated_ids.append(_validate_clip_id_strict(item, self.server.engine))
                    arguments = dict(arguments)
                    arguments["clip_ids"] = validated_ids

                raw_bytes, gz_bytes, _etag, cache_hit = self.server.call_tool_encoded(
                    tool_name, arguments
                )
                elapsed_ms = f"{(time.perf_counter() - t_req) * 1000.0:.2f}"
                self._send_json_encoded(
                    HTTPStatus.OK,
                    raw_bytes,
                    precompressed_gzip=gz_bytes,
                    extra_headers={
                        "X-Response-Time-Ms": elapsed_ms,
                        "X-Cache": "HIT" if cache_hit else "MISS",
                    },
                )
                return

            if raw_path == "/api/chat":
                body = self._read_json_body()
                message = body.get("message")
                if not isinstance(message, str) or not message.strip():
                    raise BadRequestError("Missing non-empty 'message'")
                if len(message) > 8000:
                    raise BadRequestError("Message exceeds 8000 character limit")

                raw_clip_id = body.get("clip_id") if "clip_id" in body else body.get("clipId")
                clip_id_opt: Optional[str] = None
                if raw_clip_id is not None and str(raw_clip_id).strip() != "":
                    clip_id_opt = _validate_clip_id_strict(str(raw_clip_id), self.server.engine)

                override_cfg_raw = (
                    body["model_config"]
                    if "model_config" in body
                    else body.get("modelConfig")
                )
                cfg_obj = self.server.resolve_chat_model_config(override_cfg_raw)

                # Strictly deferred preview mode (ZERO outbound LLM HTTP requests)
                response = self.server.agent.handle_chat(
                    clip_id_opt, message.strip(), model_config=cfg_obj
                )
                self._send_json(HTTPStatus.OK, response)
                return

            if raw_path == "/api/model/config":
                body = self._read_json_body()
                updated = self.server.update_model_config(body)
                self._send_json(HTTPStatus.OK, updated)
                return

            if raw_path == "/api/desktop/command":
                body = self._read_json_body()
                res = self.server.write_desktop_command(body)
                self._send_json(HTTPStatus.OK, res)
                return

            if raw_path == "/api/desktop/analyze-context":
                body = self._read_json_body()
                raw_mode = body.get("mode")
                if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in ("segment", "player"):
                    raise BadRequestError("Field 'mode' must be 'segment' or 'player'")
                mode = raw_mode.strip().lower()

                raw_rc = body.get("render_card") if "render_card" in body else body.get("renderCard")
                render_card = _coerce_bool(raw_rc, "render_card") if raw_rc is not None else True

                has_override = ("desktop_state" in body and body["desktop_state"] is not None) or (
                    "desktopState" in body and body["desktopState"] is not None
                )
                if has_override:
                    ov = body.get("desktop_state") if "desktop_state" in body else body.get("desktopState")
                    if not isinstance(ov, dict):
                        raise BadRequestError("'desktop_state' must be a JSON object")
                    desktop_state = dict(ov)
                else:
                    live = self.server.read_desktop_state()
                    if live.get("status") == "offline" or not isinstance(live.get("state"), dict):
                        raise BadRequestError(
                            "No active desktop state available (MiniProject.exe offline)"
                        )
                    desktop_state = dict(live["state"])

                raw_cid = desktop_state.get("clipId") if "clipId" in desktop_state else desktop_state.get("clip_id")
                cid = _validate_clip_id_strict(raw_cid, self.server.engine)
                desktop_state["clipId"] = cid

                clip_lock = self.server.get_export_lock(cid)
                with clip_lock:
                    try:
                        self.server.engine.ensure_exported(cid, force=False)
                    except FileNotFoundError:
                        self.server.engine._ensure_ingested(cid)

                res = self.server.agent.analyze_desktop_context(
                    desktop_state, mode=mode, render_card=render_card
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if raw_path == "/api/matches/export-missing":
                body = self._read_json_body()
                timeout_sec = 120.0
                if "timeoutSec" in body or "timeout_sec" in body:
                    raw_to = body.get("timeoutSec", body.get("timeout_sec"))
                    if raw_to is not None:
                        if isinstance(raw_to, bool):
                            raise BadRequestError("timeoutSec must be numeric")
                        try:
                            timeout_sec = float(raw_to)
                        except (TypeError, ValueError) as exc:
                            raise BadRequestError("timeoutSec must be numeric") from exc
                        if not math.isfinite(timeout_sec) or timeout_sec <= 0 or timeout_sec > 600:
                            raise BadRequestError("timeoutSec must be in (0, 600]")
                raw_stale = body.get("includeStale") if "includeStale" in body else body.get("include_stale")
                include_stale = _coerce_bool(raw_stale, "includeStale") if raw_stale is not None else True

                with self.server._batch_export_lock:
                    batch_res = self.server.engine.export_missing_matches(
                        timeout_sec=timeout_sec,
                        include_stale=include_stale,
                        lock_provider=self.server.get_export_lock,
                    )
                self.server.invalidate_caches()
                matches, _raw, _gz, _etag = self.server.get_matches_cached()
                batch_res["matches"] = matches
                self._send_json(HTTPStatus.OK, batch_res)
                return

            # Standalone offline HTML tactical report: POST /api/matches/<clip_id>/export-html
            if raw_path.startswith("/api/matches/") and raw_path.endswith("/export-html"):
                middle = raw_path[len("/api/matches/") : -len("/export-html")]
                clip_id = _validate_clip_id_strict(middle, self.server.engine)
                body = self._read_json_body()
                include_cards = True
                if "includeCards" in body or "include_cards" in body:
                    raw_ic = body["includeCards"] if "includeCards" in body else body["include_cards"]
                    if raw_ic is not None:
                        include_cards = _strict_bool_field(raw_ic, "includeCards")
                max_cards = 4
                if "maxCards" in body or "max_cards" in body:
                    raw_mc = body["maxCards"] if "maxCards" in body else body["max_cards"]
                    if raw_mc is not None:
                        max_cards = _strict_int_field(raw_mc, "maxCards")
                        if max_cards < 0 or max_cards > 8:
                            raise BadRequestError("Field 'maxCards' must be between 0 and 8")

                with self.server.get_clip_export_lock(f"html:{clip_id}"):
                    report_res = self.server.agent.export_html_report(
                        clip_id,
                        include_cards=include_cards,
                        max_cards=max_cards,
                    )
                self._send_json(HTTPStatus.OK, report_res)
                return

            # Selected possession / frame-range MP4 clip export: POST /api/matches/<clip_id>/export-clip
            if raw_path.startswith("/api/matches/") and raw_path.endswith("/export-clip"):
                middle = raw_path[len("/api/matches/") : -len("/export-clip")]
                clip_id = _validate_clip_id_strict(middle, self.server.engine)
                body = self._read_json_body()
                raw_sf = body["startFrame"] if "startFrame" in body else body.get("start_frame")
                raw_ef = body["endFrame"] if "endFrame" in body else body.get("end_frame")
                if raw_sf is None or raw_ef is None:
                    raise BadRequestError("Fields 'startFrame' and 'endFrame' are required integers")
                start_frame = _strict_int_field(raw_sf, "startFrame")
                end_frame = _strict_int_field(raw_ef, "endFrame")
                raw_lbl = body.get("label", "")
                if raw_lbl is None:
                    label_str = ""
                elif isinstance(raw_lbl, str):
                    label_str = raw_lbl
                else:
                    raise BadRequestError("Field 'label' must be a string")
                max_sec = 120.0
                if "maxSec" in body or "max_sec" in body:
                    raw_ms = body["maxSec"] if "maxSec" in body else body["max_sec"]
                    if raw_ms is not None:
                        if isinstance(raw_ms, bool) or not isinstance(raw_ms, (int, float)):
                            raise BadRequestError("Field 'maxSec' must be numeric")
                        max_sec = float(raw_ms)
                        if not math.isfinite(max_sec) or max_sec <= 0.0 or max_sec > 120.0:
                            raise BadRequestError("Field 'maxSec' must be in (0, 120]")

                with self.server.get_clip_export_lock(f"clip:{clip_id}"):
                    clip_res = self.server.engine.export_possession_clip(
                        clip_id,
                        start_frame=start_frame,
                        end_frame=end_frame,
                        label=label_str,
                        max_sec=max_sec,
                    )
                self._send_json(HTTPStatus.OK, clip_res)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {raw_path}")
        except (TimeoutError, socket.timeout):
            self.close_connection = True
            self._send_error_json(HTTPStatus.REQUEST_TIMEOUT, "Request timed out")
        except ForbiddenError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except LengthRequiredError as exc:
            self._send_error_json(HTTPStatus.LENGTH_REQUIRED, str(exc))
        except PayloadTooLargeError as exc:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc))
        except BadRequestError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except Exception as exc:
            if not getattr(self.server, "quiet", False):
                sys.stderr.write(f"[stats_web] unhandled POST error: {exc}\n")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error")
