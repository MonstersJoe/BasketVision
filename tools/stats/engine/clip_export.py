"""Possession / frame-range MP4 clip exporter and FrameCache v3 vidx slice reader."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import threading
from typing import Any, Iterator

from .validators import (
    _atomic_replace_file,
    _get_subprocess_module,
    _safe_float,
    _safe_int,
    _sanitize_clip_label,
    validate_safe_filename,
)


class _StatsClipExportMixin:
    """MP4 clip export helpers supporting FrameCache v3 (vidx) and v2 (jpeg_pack)."""

    def _resolve_ffmpeg_exe(self) -> Path | None:
        """Locate and ``-version``-verify a working FFmpeg binary (PATH -> imageio_ffmpeg -> tools/bin)."""
        candidates: list[Path] = []
        sys_ff = shutil.which("ffmpeg")
        if sys_ff:
            candidates.append(Path(sys_ff))
        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]

            img_ff = imageio_ffmpeg.get_ffmpeg_exe()
            if img_ff:
                candidates.append(Path(img_ff))
        except Exception:
            pass
        local_ff = self.repo_root / "tools" / "bin" / "ffmpeg.exe"  # type: ignore[attr-defined]
        if local_ff.is_file():
            candidates.append(local_ff)

        seen: set[str] = set()
        for cand in candidates:
            if not cand.is_file():
                continue
            key = str(cand.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            with self._ffmpeg_lock:  # type: ignore[attr-defined]
                cached_ok = self._ffmpeg_probe_cache.get(key)  # type: ignore[attr-defined]
            if cached_ok is True:
                return cand
            if cached_ok is False:
                continue
            ok = False
            try:
                proc = _get_subprocess_module().run(
                    [str(cand), "-version"],
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    check=False,
                )
                ok = proc.returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
            with self._ffmpeg_lock:  # type: ignore[attr-defined]
                self._ffmpeg_probe_cache[key] = ok  # type: ignore[attr-defined]
            if ok:
                return cand
        return None

    def _load_clip_video_meta(self, clip_id: str) -> dict[str, Any]:
        """Load frame count, FPS, and FrameCache v3 rational FPS metadata for ``clip_id``."""
        clip_dir = self._clip_dir(clip_id)  # type: ignore[attr-defined]
        meta_json: dict[str, Any] = {}
        match_json: dict[str, Any] = {}
        for fname, target in (("meta.json", meta_json), ("match.json", match_json)):
            p = clip_dir / fname
            if p.is_file():
                try:
                    parsed = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        target.update(parsed)
                except (OSError, json.JSONDecodeError):
                    pass

        db_total = 0
        db_fps = 0.0
        if self.db_path.is_file():  # type: ignore[attr-defined]
            try:
                with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
                    r = conn.execute(
                        "SELECT fps, total_frames FROM matches WHERE clip_id = ?", (clip_id,)
                    ).fetchone()
                    if r is not None:
                        db_fps = _safe_float(r["fps"], 0.0)
                        db_total = _safe_int(r["total_frames"], 0)
            except sqlite3.Error:
                pass

        total_frames = _safe_int(meta_json.get("frames"), 0) or db_total or _safe_int(match_json.get("totalFrames"), 0)
        fps = _safe_float(meta_json.get("fps"), 0.0) or db_fps or _safe_float(match_json.get("fps"), 0.0)
        video_frames = _safe_int(meta_json.get("videoFrames"), 0)
        fps_num = _safe_int(meta_json.get("videoFpsNum"), 0)
        fps_den = _safe_int(meta_json.get("videoFpsDen"), 0)
        video_fps = (
            (fps_num / fps_den)
            if (fps_num > 0 and fps_den > 0)
            else (_safe_float(meta_json.get("videoFps"), 0.0) or fps)
        )
        w = _safe_int(meta_json.get("w"), 0)
        h = _safe_int(meta_json.get("h"), 0)

        mp4_path = clip_dir / "frames.mp4"
        if mp4_path.is_file() and (total_frames <= 0 or fps <= 0.0 or w <= 0 or h <= 0):
            try:
                import cv2  # type: ignore[import-not-found]

                cap = cv2.VideoCapture(str(mp4_path))
                try:
                    if cap.isOpened():
                        c_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                        c_fps = float(cap.get(cv2.CAP_PROP_FPS))
                        c_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                        c_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                        if total_frames <= 0 and c_frames > 0:
                            total_frames = c_frames
                        if video_frames <= 0 and c_frames > 0:
                            video_frames = c_frames
                        if fps <= 0.0 and math.isfinite(c_fps) and c_fps > 0.0:
                            fps = c_fps
                        if video_fps <= 0.0 and math.isfinite(c_fps) and c_fps > 0.0:
                            video_fps = c_fps
                        if w <= 0 and c_w > 0:
                            w = c_w
                        if h <= 0 and c_h > 0:
                            h = c_h
                finally:
                    cap.release()
            except Exception:
                pass

        if video_frames <= 0:
            video_frames = total_frames
        if fps <= 0.0:
            fps = video_fps if video_fps > 0.0 else 59.94006
        if video_fps <= 0.0:
            video_fps = fps

        return {
            "version": _safe_int(meta_json.get("version"), 0),
            "mode": str(meta_json.get("mode") or ""),
            "stride": _safe_int(meta_json.get("stride"), 1),
            "w": w,
            "h": h,
            "fps": fps,
            "totalFrames": total_frames,
            "videoFrames": video_frames,
            "videoFps": video_fps,
            "videoFpsNum": fps_num,
            "videoFpsDen": fps_den,
        }

    @staticmethod
    def _read_vidx_slice(
        clip_dir: Path,
        start_frame: int,
        end_frame: int,
        meta: dict[str, Any],
    ) -> tuple[list[int], bool]:
        """Map logical ``[start_frame..end_frame]`` to physical ``frames.mp4`` frame indices."""
        count = end_frame - start_frame + 1
        total_frames = int(meta["totalFrames"])
        video_frames = int(meta["videoFrames"])
        vidx_path = clip_dir / "frames.vidx"

        if vidx_path.is_file():
            expected_bytes = total_frames * 4
            got_bytes = vidx_path.stat().st_size
            if total_frames > 0 and got_bytes != expected_bytes:
                raise RuntimeError(
                    f"frames.vidx size mismatch for '{clip_dir.name}': {got_bytes} != {expected_bytes}"
                )
            with vidx_path.open("rb") as fh:
                fh.seek(start_frame * 4)
                raw = fh.read(count * 4)
            if len(raw) != count * 4:
                raise RuntimeError(f"Short read on frames.vidx for '{clip_dir.name}'")
            slice_vidx = list(struct.unpack(f"<{count}i", raw))
            for vf in slice_vidx:
                if vf < 0 or (video_frames > 0 and vf >= video_frames):
                    raise RuntimeError(
                        f"Corrupt frames.vidx index {vf} out of [0, {video_frames}) for '{clip_dir.name}'"
                    )
            v0 = slice_vidx[0]
            is_1to1 = all(slice_vidx[i] == v0 + i for i in range(count))
            return slice_vidx, is_1to1

        stride = max(1, _safe_int(meta.get("stride"), 1))
        if stride > 1:
            hi = max(0, video_frames - 1) if video_frames > 0 else (end_frame // stride)
            slice_vidx = [min(hi, f // stride) for f in range(start_frame, end_frame + 1)]
            return slice_vidx, False

        if video_frames > 0 and total_frames > 0 and video_frames != total_frames:
            raise RuntimeError(
                f"frames.vidx missing while videoFrames ({video_frames}) != frames ({total_frames}) in '{clip_dir.name}'"
            )
        return list(range(start_frame, end_frame + 1)), True

    @staticmethod
    def _pipe_bgr_to_ffmpeg(
        ffmpeg_exe: Path,
        frames_iter: Iterator[Any],
        w: int,
        h: int,
        fps_arg: str,
        tmp_path: Path,
    ) -> None:
        """Pipe raw BGR24 numpy frames into FFmpeg libx264 yuv420p +faststart."""
        vf_args: list[str] = []
        if (w % 2) != 0 or (h % 2) != 0:
            vf_args = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        cmd = [
            str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
            "-framerate", fps_arg, "-i", "pipe:0",
            "-an", *vf_args,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-f", "mp4", str(tmp_path),
        ]
        stderr_chunks: list[bytes] = []
        proc = _get_subprocess_module().Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stderr is not None

        def _drain() -> None:
            assert proc.stderr is not None
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                stderr_chunks.append(chunk)

        t_err = threading.Thread(target=_drain, daemon=True)
        t_err.start()
        try:
            written = 0
            for bgr in frames_iter:
                proc.stdin.write(memoryview(bgr))
                written += 1
            proc.stdin.close()
            ret = proc.wait(timeout=180.0)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait(timeout=10.0)
            raise
        finally:
            t_err.join(timeout=5.0)
            for pipe_stream in (proc.stdin, proc.stderr):
                if pipe_stream is not None:
                    try:
                        pipe_stream.close()
                    except OSError:
                        pass
        if ret != 0 or written == 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
            err_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[-400:]
            raise RuntimeError(f"FFmpeg pipe encode failed (rc={ret}, written={written}): {err_txt}")

    def _encode_mp4_via_ffmpeg(
        self,
        ffmpeg_exe: Path,
        mp4_path: Path,
        slice_vidx: list[int],
        is_1to1: bool,
        meta: dict[str, Any],
        tmp_path: Path,
    ) -> str:
        """Encode physical slice from ``frames.mp4`` using FFmpeg libx264 yuv420p +faststart."""
        v_start = slice_vidx[0]
        v_end = slice_vidx[-1]
        frame_count = len(slice_vidx)
        fps_num = int(meta["videoFpsNum"])
        fps_den = int(meta["videoFpsDen"])
        logical_fps = float(meta["fps"])
        video_fps = float(meta["videoFps"])
        fps_arg = (
            f"{fps_num}/{fps_den}"
            if (fps_num > 0 and fps_den > 0 and abs(video_fps - logical_fps) < 0.05)
            else f"{logical_fps:.6f}"
        )
        start_ts = (v_start * fps_den / fps_num) if (fps_num > 0 and fps_den > 0) else (v_start / video_fps)

        if is_1to1:
            vf_args: list[str] = []
            w, h = int(meta["w"]), int(meta["h"])
            if (w > 0 and (w % 2) != 0) or (h > 0 and (h % 2) != 0):
                vf_args = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
            cmd = [
                str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start_ts:.6f}",
                "-i", str(mp4_path),
                "-frames:v", str(frame_count),
                "-an", *vf_args,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-f", "mp4", str(tmp_path),
            ]
            proc = _get_subprocess_module().run(cmd, capture_output=True, text=True, timeout=180.0, check=False)
            if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
                detail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(f"FFmpeg clip export failed (rc={proc.returncode}): {detail}")
            return "ffmpeg"

        # Non-1:1 strided range: repeat physical frames per slice_vidx to preserve true real-time duration
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            # Pure-ffmpeg fallback without OpenCV: stretch timestamps to logical duration
            n_phys = max(1, v_end - v_start + 1)
            stretch = (frame_count / logical_fps) / (n_phys / video_fps)
            cmd = [
                str(ffmpeg_exe), "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{start_ts:.6f}",
                "-i", str(mp4_path),
                "-frames:v", str(n_phys),
                "-an",
                "-vf", f"setpts=(PTS-STARTPTS)*{stretch:.6f},pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-r", fps_arg,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-f", "mp4", str(tmp_path),
            ]
            proc = _get_subprocess_module().run(cmd, capture_output=True, text=True, timeout=180.0, check=False)
            if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
                detail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(f"FFmpeg strided clip export failed (rc={proc.returncode}): {detail}")
            return "ffmpeg"

        counts: dict[int, int] = {}
        for vf in slice_vidx:
            counts[vf] = counts.get(vf, 0) + 1

        cap = cv2.VideoCapture(str(mp4_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open frames.mp4 for strided export: {mp4_path}")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(v_start))
            first_ok, first_bgr = cap.read()
            if not first_ok or first_bgr is None:
                raise RuntimeError(f"Failed to read video frame {v_start} from {mp4_path}")
            fh, fw = int(first_bgr.shape[0]), int(first_bgr.shape[1])

            def _gen() -> Iterator[Any]:
                cur_bgr = np.ascontiguousarray(first_bgr)
                for _ in range(counts.get(v_start, 0)):
                    yield cur_bgr
                for vf in range(v_start + 1, v_end + 1):
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    mult = counts.get(vf, 0)
                    if mult <= 0:
                        continue
                    if bgr.shape[1] != fw or bgr.shape[0] != fh:
                        bgr = cv2.resize(bgr, (fw, fh))
                    cur_bgr = np.ascontiguousarray(bgr)
                    for _ in range(mult):
                        yield cur_bgr

            self._pipe_bgr_to_ffmpeg(ffmpeg_exe, _gen(), fw, fh, fps_arg, tmp_path)
            return "ffmpeg"
        finally:
            cap.release()

    @staticmethod
    def _encode_mp4_via_opencv(
        mp4_path: Path,
        slice_vidx: list[int],
        fps: float,
        tmp_path: Path,
    ) -> str:
        """OpenCV fallback encoder (tries ``avc1`` then ``mp4v``)."""
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Neither ffmpeg nor OpenCV (cv2) is available to export MP4 clips") from exc

        v_start = slice_vidx[0]
        v_end = slice_vidx[-1]
        counts: dict[int, int] = {}
        for vf in slice_vidx:
            counts[vf] = counts.get(vf, 0) + 1

        cap = cv2.VideoCapture(str(mp4_path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open cached video: {mp4_path}")

        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(v_start))
            ok0, first_bgr = cap.read()
            if not ok0 or first_bgr is None:
                raise RuntimeError(f"OpenCV failed to read start frame {v_start} from {mp4_path}")
            fh, fw = int(first_bgr.shape[0]), int(first_bgr.shape[1])

            last_err = "VideoWriter failed to open"
            for codec in ("avc1", "mp4v"):
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                fourcc = cv2.VideoWriter_fourcc(*codec)
                writer = cv2.VideoWriter(str(tmp_path), fourcc, float(fps), (fw, fh))
                if not writer.isOpened():
                    writer.release()
                    last_err = f"OpenCV VideoWriter({codec}) failed to open"
                    continue
                try:
                    written = 0
                    for _ in range(counts.get(v_start, 0)):
                        writer.write(first_bgr)
                        written += 1
                    for vf in range(v_start + 1, v_end + 1):
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            break
                        mult = counts.get(vf, 0)
                        if mult <= 0:
                            continue
                        if bgr.shape[1] != fw or bgr.shape[0] != fh:
                            bgr = cv2.resize(bgr, (fw, fh))
                        for _ in range(mult):
                            writer.write(bgr)
                            written += 1
                finally:
                    writer.release()

                if written > 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                    return f"opencv_{codec}"
                # Re-seek before trying next codec
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(v_start))
                cap.read()
            raise RuntimeError(last_err)
        finally:
            cap.release()

    def _encode_jpeg_pack_clip(
        self,
        clip_dir: Path,
        start_frame: int,
        end_frame: int,
        fps: float,
        ffmpeg_exe: Path | None,
        tmp_path: Path,
    ) -> str:
        """Encode logical frame range from a v2 ``frames.mjpg`` + ``frames.idx`` cache."""
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to decode v2 jpeg_pack caches") from exc

        idx_path = clip_dir / "frames.idx"
        mjpg_path = clip_dir / "frames.mjpg"
        count = end_frame - start_frame + 1
        with idx_path.open("rb") as fidx:
            fidx.seek(start_frame * 16)
            raw_idx = fidx.read(count * 16)
        if len(raw_idx) != count * 16:
            raise RuntimeError(f"Short read on frames.idx for '{clip_dir.name}'")
        entries = [struct.unpack_from("<QII", raw_idx, i * 16) for i in range(count)]
        if not entries:
            raise RuntimeError("No frames decoded from v2 jpeg_pack")

        mjpg_size = mjpg_path.stat().st_size
        max_frame_bytes = 32 * 1024 * 1024
        for offset, size, _flags in entries:
            if size <= 0 or size > max_frame_bytes or offset + size > mjpg_size:
                raise RuntimeError(
                    f"Corrupt frames.idx entry (offset={offset}, size={size}, mjpg_size={mjpg_size})"
                )

        # Probe first JPEG only for (fh, fw), then stream lazily in O(1) RAM
        with mjpg_path.open("rb") as fmjpg:
            first_off, first_sz, _ = entries[0]
            fmjpg.seek(first_off)
            first_img = cv2.imdecode(np.frombuffer(fmjpg.read(first_sz), dtype=np.uint8), cv2.IMREAD_COLOR)
            if first_img is None:
                raise RuntimeError(f"Failed to decode JPEG at offset {first_off}")
            fh, fw = int(first_img.shape[0]), int(first_img.shape[1])

        def _iter_jpeg_frames() -> Iterator[Any]:
            with mjpg_path.open("rb") as fmjpg:
                cache_key: tuple[int, int] | None = None
                cache_bgr: Any = None
                for offset, size, _flags in entries:
                    key = (offset, size)
                    if key != cache_key:
                        fmjpg.seek(offset)
                        buf = np.frombuffer(fmjpg.read(size), dtype=np.uint8)
                        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                        if img is None:
                            raise RuntimeError(f"Failed to decode JPEG at offset {offset}")
                        if img.shape[1] != fw or img.shape[0] != fh:
                            img = cv2.resize(img, (fw, fh))
                        cache_key = key
                        cache_bgr = np.ascontiguousarray(img)
                    yield cache_bgr

        if ffmpeg_exe is not None:
            try:
                self._pipe_bgr_to_ffmpeg(ffmpeg_exe, _iter_jpeg_frames(), fw, fh, f"{fps:.6f}", tmp_path)
                return "ffmpeg"
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
        for codec in ("avc1", "mp4v"):
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(tmp_path), fourcc, float(fps), (fw, fh))
            if not writer.isOpened():
                writer.release()
                continue
            try:
                for bgr in _iter_jpeg_frames():
                    writer.write(bgr)
            finally:
                writer.release()
            if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                return f"opencv_{codec}"
        raise RuntimeError("Failed to encode v2 jpeg_pack clip")

    def export_possession_clip(
        self,
        clip_id: str,
        start_frame: int,
        end_frame: int,
        label: str = "",
        max_sec: float = 120.0,
    ) -> dict[str, Any]:
        """Export a selected logical frame range ``[start_frame..end_frame]`` to browser-ready H.264 MP4.

        Maps logical frames through ``frames.vidx`` / ``meta.json`` for FrameCache v3 strided
        caches, enforces strict bounds & ``max_sec`` duration cap, writes atomically into
        ``bin/data/exports/clips/``, and reuses existing non-empty clips on disk.
        """
        cid = self.validate_clip_id(clip_id)  # type: ignore[attr-defined]
        if isinstance(start_frame, bool) or not isinstance(start_frame, int):
            raise ValueError(f"start_frame must be an integer, got {type(start_frame).__name__}")
        if isinstance(end_frame, bool) or not isinstance(end_frame, int):
            raise ValueError(f"end_frame must be an integer, got {type(end_frame).__name__}")
        if isinstance(max_sec, bool) or not isinstance(max_sec, (int, float)):
            raise ValueError(f"max_sec must be a positive number, got {type(max_sec).__name__}")
        max_sec_f = float(max_sec)
        if not math.isfinite(max_sec_f) or max_sec_f <= 0.0 or max_sec_f > 120.0:
            raise ValueError(f"max_sec must be finite in (0, 120], got {max_sec!r}")
        if start_frame < 0 or end_frame < start_frame:
            raise ValueError(f"Invalid frame range [{start_frame}..{end_frame}] (require 0 <= start <= end)")

        clip_dir = self._clip_dir(cid)  # type: ignore[attr-defined]
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"Cached clip directory not found: '{cid}'")

        meta = self._load_clip_video_meta(cid)
        total_frames = int(meta["totalFrames"])
        fps = float(meta["fps"])
        if total_frames > 0 and end_frame >= total_frames:
            raise ValueError(
                f"Frame range [{start_frame}..{end_frame}] out of range [0, {total_frames - 1}] for clip '{cid}'"
            )

        frame_count = end_frame - start_frame + 1
        duration_sec = frame_count / fps if fps > 0.0 else 0.0
        if duration_sec > max_sec_f + 1e-6:
            raise ValueError(
                f"Requested clip duration ({duration_sec:.2f}s, {frame_count} frames) exceeds max_sec={max_sec_f:.1f}s"
            )

        mp4_path = clip_dir / "frames.mp4"
        mjpg_path = clip_dir / "frames.mjpg"
        idx_path = clip_dir / "frames.idx"
        has_mp4 = mp4_path.is_file() and mp4_path.stat().st_size > 0
        has_jpeg = mjpg_path.is_file() and idx_path.is_file() and mjpg_path.stat().st_size > 0
        if not has_mp4 and not has_jpeg:
            raise FileNotFoundError(f"Cached video (frames.mp4 / frames.mjpg) not found for clip '{cid}'")
        if total_frames <= 0:
            raise FileNotFoundError(f"Unable to determine frame count for clip '{cid}'")

        safe_label = _sanitize_clip_label(label)
        filename = validate_safe_filename(f"clip_{cid}_{safe_label}_f{start_frame}-{end_frame}.mp4")
        self.clips_exports_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[attr-defined]
        out_path = (self.clips_exports_dir.resolve() / filename).resolve()  # type: ignore[attr-defined]
        if out_path.parent != self.clips_exports_dir.resolve():  # type: ignore[attr-defined]
            raise ValueError(f"Clip export path escapes clips_exports_dir: {filename!r}")

        if out_path.is_file() and out_path.stat().st_size > 0:
            return {
                "ok": True,
                "clipId": cid,
                "startFrame": start_frame,
                "endFrame": end_frame,
                "frameCount": frame_count,
                "fps": round(fps, 3),
                "durationSec": round(duration_sec, 2),
                "label": safe_label,
                "filename": filename,
                "path": str(out_path),
                "url": f"/api/clip/{filename}",
                "bytes": int(out_path.stat().st_size),
                "encoder": "cached",
                "cached": True,
            }

        tmp_path = self.clips_exports_dir / f".{filename}.{os.getpid()}.{threading.get_ident()}.tmp.mp4"  # type: ignore[attr-defined]
        ffmpeg_exe = self._resolve_ffmpeg_exe()
        encoder = ""
        try:
            if has_mp4:
                slice_vidx, is_1to1 = self._read_vidx_slice(clip_dir, start_frame, end_frame, meta)
                if ffmpeg_exe is not None:
                    try:
                        encoder = self._encode_mp4_via_ffmpeg(
                            ffmpeg_exe, mp4_path, slice_vidx, is_1to1, meta, tmp_path
                        )
                    except Exception:
                        if tmp_path.exists():
                            try:
                                tmp_path.unlink()
                            except OSError:
                                pass
                        encoder = self._encode_mp4_via_opencv(mp4_path, slice_vidx, fps, tmp_path)
                else:
                    encoder = self._encode_mp4_via_opencv(mp4_path, slice_vidx, fps, tmp_path)
            else:
                encoder = self._encode_jpeg_pack_clip(clip_dir, start_frame, end_frame, fps, ffmpeg_exe, tmp_path)

            if not tmp_path.is_file() or tmp_path.stat().st_size <= 0:
                raise RuntimeError("Clip encoder produced empty MP4 output")
            _atomic_replace_file(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return {
            "ok": True,
            "clipId": cid,
            "startFrame": start_frame,
            "endFrame": end_frame,
            "frameCount": frame_count,
            "fps": round(fps, 3),
            "durationSec": round(duration_sec, 2),
            "label": safe_label,
            "filename": filename,
            "path": str(out_path),
            "url": f"/api/clip/{filename}",
            "bytes": int(out_path.stat().st_size),
            "encoder": encoder,
            "cached": False,
        }

    def _resolve_clip_fps(self, clip_id: str) -> float:
        """Best-effort FPS lookup from SQLite or clip JSON metadata (fallback 59.94)."""
        if self.db_path.is_file():  # type: ignore[attr-defined]
            try:
                with self._db_conn(readonly=True) as conn:  # type: ignore[attr-defined]
                    r = conn.execute(
                        "SELECT fps FROM matches WHERE clip_id = ?", (clip_id,)
                    ).fetchone()
                    if r is not None and _safe_float(r["fps"]) > 0.0:
                        return _safe_float(r["fps"])
            except sqlite3.Error:
                pass
        clip_dir = self._clip_dir(clip_id)  # type: ignore[attr-defined]
        for name in ("stats_index.json", "match.json", "meta.json"):
            p = clip_dir / name
            if not p.is_file():
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                cand = raw.get("match", {}).get("fps") if name == "stats_index.json" and isinstance(raw.get("match"), dict) else raw.get("fps")
                f = _safe_float(cand, 0.0)
                if f > 0.0:
                    return f
            except (OSError, json.JSONDecodeError):
                pass
        return 59.94006
