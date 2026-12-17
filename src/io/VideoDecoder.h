#pragma once

// VideoDecoder -- Sequential decoder: decodes a video from start to finish into RGB24 frames.
//
// Why sequential instead of random seek:
//   On this platform OpenCV uses the MSMF backend. On some H.264 streams,
//   cap.set(CAP_PROP_POS_FRAMES) restarts decoding mid-GOP, triggering
//   `mmco: unref short failure` and corrupt frames or failures (see docs/adr/0003
//   and ARCHITECTURE.md §5.2). Therefore this class only reads sequentially:
//   after open(), call next() from frame 0 onward and never call set().
//   FrameCache::build() is the sole caller, decoding once while writing to disk.
//
// Threading model:
//   * No GL calls: never creates ofTexture / ofFbo, calls ofDraw*, or queries
//     window dimensions. Safe to run on worker threads without a GL context.
//   * Each instance is used on a single thread; separate instances share no state
//     (MSMF COM initialization is handled internally by OpenCV).
//
// Failure convention (ARCHITECTURE.md §10): return false + ofLogError, no exceptions.
//   cv::VideoCapture may throw cv::Exception on some backends; open()/next() catch
//   and convert them to false so exceptions never leak to callers.
//
// Color format: cv::VideoCapture outputs BGR (or BGRA/GRAY), which is converted
//   here to RGB24 to match the ofPixels / FrameCache contract.

#include "ofPixels.h"

#include <memory>
#include <string>

// Include OpenCV headers only in .cpp so callers never see cv:: types or macros.
namespace cv {
class VideoCapture;
}

namespace bv {

// Metadata reported by the container/decoder. Only fps and dimensions are reliable;
// reportedFrames is an estimate (MSMF often infers from bitrate/duration) for diagnostics only.
struct VideoInfo {
    int         width          = 0;
    int         height         = 0;
    double      fps            = 0.0;   // Container-reported value; <= 0 if unavailable
    long long   reportedFrames = 0;     // CAP_PROP_FRAME_COUNT, for logging/cross-checks only
    std::string source;                 // Path passed to open()
};

class VideoDecoder {
public:
    VideoDecoder();
    ~VideoDecoder();

    VideoDecoder(const VideoDecoder&)            = delete;
    VideoDecoder& operator=(const VideoDecoder&) = delete;

    // Open video and read metadata without setting any CAP_PROP_* (no seeking).
    bool open(const std::string& path);
    void close();
    bool isOpen() const;

    const VideoInfo& info() const { return info_; }

    // Number of frames decoded so far (== index of next frame returned by next()).
    int framesRead() const { return framesRead_; }

    // Distinguishes normal EOF from a decode error after next() returns false.
    // Callers use this to reject truncated caches (FrameCache treats errors as fatal).
    bool hadError() const { return hadError_; }

    // Sequentially decode the next frame into RGB24. Returns false at EOF or on error.
    // outRgb is resized/reallocated to (width, height, 3) if needed.
    bool next(ofPixels& outRgb);

private:
    struct Scratch;
    std::unique_ptr<cv::VideoCapture> cap_;
    std::unique_ptr<Scratch>          scratch_;
    VideoInfo                         info_{};
    int                               framesRead_ = 0;
    bool                              hadError_   = false;
};

} // namespace bv
