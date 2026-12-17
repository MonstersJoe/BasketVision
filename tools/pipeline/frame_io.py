"""O(1) FrameCache v2 (`frames.mjpg` + `frames.idx`) reader and VideoCapture fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from . import config as _config  # noqa: F401


class MjpgFrameReader:
    """O(1) random-access BGR frame reader backed by FrameCache v2 (`frames.mjpg` + `frames.idx`).

    Binary index layout (`frames.idx`): 16 bytes per frame (`<QII` = byte_offset, byte_size, flags),
    where `flags & 1` indicates a uniquely encoded native-resolution JPEG keyframe.

    Coordinate system / outputs:
      - `read_bgr(frame_idx)` returns a `(H, W, 3)` uint8 BGR image in native image pixels, or `None`.
    """

    _IDX_DTYPE: np.dtype = np.dtype([("offset", "<u8"), ("size", "<u4"), ("flags", "<u4")])

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir: Path = Path(cache_dir)
        self.mjpg_path: Path = self.cache_dir / "frames.mjpg"
        self.idx_path: Path = self.cache_dir / "frames.idx"
        if not self.mjpg_path.is_file() or not self.idx_path.is_file():
            raise FileNotFoundError(f"Missing frames.mjpg/frames.idx in {self.cache_dir}")
        idx_raw = self.idx_path.read_bytes()
        if len(idx_raw) < 16 or (len(idx_raw) % 16) != 0:
            raise ValueError(f"Invalid frames.idx size ({len(idx_raw)} bytes) in {self.cache_dir}")
        self._mjpg_size: int = int(self.mjpg_path.stat().st_size)
        if self._mjpg_size <= 0:
            raise ValueError(f"Empty frames.mjpg in {self.cache_dir}")
        self._index: np.ndarray = np.frombuffer(idx_raw, dtype=self._IDX_DTYPE)
        self.num_frames: int = int(len(self._index))
        self._fh: Any = open(self.mjpg_path, "rb")

    @classmethod
    def try_open(cls, cache_dir: Path | None) -> MjpgFrameReader | None:
        """Open a FrameCache v2 JPEG pack if present and valid; return None otherwise."""
        if cache_dir is None:
            return None
        try:
            return cls(cache_dir)
        except (OSError, ValueError):
            return None

    def is_unique(self, frame_idx: int) -> bool:
        """True when `frame_idx` maps to a uniquely encoded JPEG keyframe (`flags & 1`)."""
        if frame_idx < 0 or frame_idx >= self.num_frames:
            return False
        return bool(int(self._index[frame_idx]["flags"]) & 1)

    def duplicate_entry_stats(self, frame_indices: list[int]) -> tuple[int, int, int, float]:
        """Count how many requested 0-based frames share duplicate `(offset, size)` JPEG entries.

        Inputs:
          frame_indices: list of 0-based video frame indices.
        Returns:
          `(n_shared, n_unique, n_valid, shared_ratio)` where `n_shared` is the number of valid
          requested frames whose `(offset, size)` pair appears more than once in the request.
        """
        counts: dict[tuple[int, int], int] = {}
        n_valid = 0
        for fi in frame_indices:
            if fi < 0 or fi >= self.num_frames:
                continue
            rec = self._index[fi]
            size = int(rec["size"])
            if size <= 0:
                continue
            key = (int(rec["offset"]), size)
            counts[key] = counts.get(key, 0) + 1
            n_valid += 1
        n_unique = len(counts)
        n_shared = sum(cnt for cnt in counts.values() if cnt > 1)
        shared_ratio = (float(n_shared) / float(n_valid)) if n_valid > 0 else 0.0
        return n_shared, n_unique, n_valid, shared_ratio

    def read_bgr(self, frame_idx: int) -> np.ndarray | None:
        """O(1) seek and decode `frame_idx` to a BGR uint8 `(H, W, 3)` array, or None on error."""
        if self._fh is None or frame_idx < 0 or frame_idx >= self.num_frames:
            return None
        rec = self._index[frame_idx]
        offset = int(rec["offset"])
        size = int(rec["size"])
        if size <= 0 or (offset + size) > self._mjpg_size:
            return None
        self._fh.seek(offset)
        raw = self._fh.read(size)
        if len(raw) != size:
            return None
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)

    def close(self) -> None:
        """Close the underlying `frames.mjpg` file handle."""
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None

    def __enter__(self) -> MjpgFrameReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def iter_rescan_frames_bgr(
    target_frames: list[int] | set[int],
    cache_dir: Path | None,
    video_path: Path | None,
    frame_count: int,
    expected_wh: tuple[int, int] | None = None,
) -> Iterator[tuple[int, np.ndarray, str]]:
    """Yield `(frame_idx, bgr_img, source_tag)` using O(1) `frames.mjpg` seek with `VideoCapture` fallback.

    Inputs:
      target_frames: 0-based video frame indices to decode.
      cache_dir: ClipBundle cache directory containing optional `frames.mjpg` + `frames.idx`.
      video_path: fallback MP4 path opened via `cv2.VideoCapture` ONLY when `frames.mjpg`/`frames.idx`
                  is absent or cannot decode requested frames at `expected_wh`.
      frame_count: total clip frame count.
      expected_wh: optional `(fw, fh)` pixel dimensions required for coordinate consistency.

    Yields:
      `(frame_idx, bgr_uint8, source_tag)` where `bgr_uint8` has shape `(H, W, 3)` and
      `source_tag` is `"mjpg"` or `"videocapture"`.
    """
    ordered = sorted({int(fi) for fi in target_frames if 0 <= int(fi) < int(frame_count)})
    if not ordered:
        return

    fallback_frames: list[int] = []
    reader = MjpgFrameReader.try_open(cache_dir)
    if reader is not None:
        try:
            n_shared, n_unique, n_valid, shared_ratio = reader.duplicate_entry_stats(ordered)
            if n_valid >= 2 and shared_ratio > 0.15:
                vlabel = Path(video_path).name if video_path is not None else "<none>"
                print(
                    f"[Pass D rescan_v3] FrameCache frames.idx is sparse for requested frames "
                    f"({n_shared}/{n_valid} = {shared_ratio * 100.0:.1f}% share duplicate (offset,size), "
                    f"unique={n_unique}); falling back to exact VideoCapture on {vlabel}",
                    flush=True,
                )
                fallback_frames = ordered
            else:
                for fi in ordered:
                    bgr = reader.read_bgr(fi)
                    if bgr is not None and (
                        expected_wh is None or (bgr.shape[1] == expected_wh[0] and bgr.shape[0] == expected_wh[1])
                    ):
                        yield fi, bgr, "mjpg"
                    else:
                        fallback_frames.append(fi)
        finally:
            reader.close()
    else:
        fallback_frames = ordered

    if not fallback_frames:
        return

    if video_path is None or not Path(video_path).is_file():
        raise RuntimeError(
            f"Cannot decode {len(fallback_frames)} Pass D rescan frames: "
            f"frames.mjpg/frames.idx absent and fallback video missing ({video_path})"
        )

    need_set = set(fallback_frames)
    max_f = min(int(frame_count) - 1, max(need_set))
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for Pass D ROI rescan fallback: {video_path}")
    try:
        fidx = 0
        while fidx <= max_f:
            if fidx in need_set:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                yield fidx, bgr, "videocapture"
            else:
                if not cap.grab():
                    break
            fidx += 1
    finally:
        cap.release()
