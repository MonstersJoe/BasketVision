#pragma once

// Mp4RandomReader -- Pure leaf I/O adapter for FrameCache v3 (h264_mp4).
//
// Reads closed-GOP, zero-B-frame, constant-frame-rate H.264 MP4 streams using
// Windows Media Foundation (IMFSourceReader) with:
//   * PIMPL isolation (no <windows.h>, <mfreadwrite.h>, COM, or OpenCV headers
//     exposed to callers in src/core/).
//   * Thread-safe COM apartment guard supporting both STA (UI main thread) and
//     MTA (background prefetch worker threads).
//   * Internal 32-slot RGB24 LRU cache keyed by video stream frame index.
//   * Zero-seek sequential fast path and exact timestamp-verified closed-GOP
//     random seek path.
//
// Layering (ARCHITECTURE.md §1, ADR-0002, ADR-0009):
//   * Pure leaf under src/io/: never includes core/, vision/, analysis/, app/,
//     or ui/.
//   * No OpenGL calls and no exceptions escaping public methods.

#include "ofPixels.h"

#include <memory>
#include <string>

namespace bv {

class Mp4RandomReader {
public:
    Mp4RandomReader();
    ~Mp4RandomReader();

    Mp4RandomReader(const Mp4RandomReader&)            = delete;
    Mp4RandomReader& operator=(const Mp4RandomReader&) = delete;

    // Open a closed-GOP zero-B-frame CFR H.264 MP4 stream and validate frame 0.
    // Units / coordinates:
    //   * mp4Path        : UTF-8 (or native) path to frames.mp4
    //   * expectedW/H    : expected visible frame size in pixels (> 0)
    //   * expectedFrames : total video stream frame count (> 0)
    //   * expectedFps    : nominal stream frame rate in frames/second (> 0)
    //   * gopSize        : closed IDR GOP interval in video frames (>= 1)
    //   * fpsNum/fpsDen  : optional exact rational frame rate (both > 0 =>
    //                      frameDur100ns = 1e7 * fpsDen / fpsNum; else 1e7 / expectedFps)
    // Returns false and logs an error on missing/corrupt stream or dimension mismatch.
    bool open(const std::string& mp4Path,
              int expectedW,
              int expectedH,
              int expectedFrames,
              double expectedFps,
              int gopSize,
              int fpsNum = 0,
              int fpsDen = 0);

    // Release Media Foundation resources and clear the internal RGB24 LRU cache.
    void close();

    // True iff open() succeeded and the reader is ready to serve frames.
    bool isOpen() const;

    // Read video stream frame `videoFrameIndex` (0..frameCount()-1) into tightly packed
    // RGB24 `outRgb` (width() x height() x 3 bytes, top-down image coordinates).
    // External caller serializes concurrent calls on the same instance.
    bool readVideoFrame(int videoFrameIndex, ofPixels& outRgb);

    // Copy contiguous vertical row band [y0, y1) (pixel rows, 0 <= y0 < y1 <= height())
    // of RGB24 video frame `videoFrameIndex` into `dst` ((y1 - y0) * width() * 3 bytes).
    bool readVideoFrameRows(int videoFrameIndex, int y0, int y1, unsigned char* dst);

    // Visible frame width/height in pixels, total video frame count, and stream fps (Hz).
    int    width() const;
    int    height() const;
    int    frameCount() const;
    double fps() const;

    // Encode a deterministic synthetic closed-GOP zero-B-frame CFR H.264 MP4 test clip
    // using Windows Media Foundation (IMFSinkWriter) with no external processes or GUI DLLs.
    // Frames contain distinct RGB quadrants (TL=Red, TR=Green, BL=Blue) and a moving per-frame
    // yellow block in the bottom-right quadrant for orientation/RGB/seek self-testing.
    static bool encodeClosedGopTestClip(const std::string& mp4Path,
                                        int width,
                                        int height,
                                        int frames,
                                        int gopSize,
                                        int fpsNum,
                                        int fpsDen,
                                        std::string* errOut = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bv
