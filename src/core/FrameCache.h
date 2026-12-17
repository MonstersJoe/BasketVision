#pragma once

// FrameCache -- Stage 0 artifact: video -> on-disk raw frame cache (sequential RGB24).
//
// Contract (ARCHITECTURE.md §5.2; public signatures must not change):
//     bool build(const std::string& videoPath, const std::string& cacheDir);
//     bool open(const std::string& cacheDir);
//     int  frameCount() const;  float fps() const;
//     int  width() const;       int height() const;
//     bool readFrame(int index, ofPixels& out) const;   // RGB24
//
// Disk layout (fixed; any change invalidates existing caches):
//     <cacheDir>/meta.json    { "version":1, "w":1280, "h":720,
//                               "fps":29.970001, "frames":1799, "src":"xxx.mp4" }
//     <cacheDir>/frames.bin   sequentially concatenated RGB24 frames
//                             byte offset of frame i = i * w * h * 3
//
// Conventions:
//   * Cache directory naming (clipId) is chosen by caller; convention is
//     clipId = video filename without extension (see clipIdFromVideo()).
//   * "version" in meta.json is the format version. If an unrecognized version
//     is read, open() returns false and logs a rebuild message; no auto-migration.
//   * build() is idempotent: if a valid cache already exists in cacheDir, it
//     reuses it without re-decoding. Delete the directory to force a rebuild.
//   * readFrame() seeks/reads via a guarded stream without loading the whole file
//     into memory, so concurrent readFrame() calls on the same FrameCache are safe.
//   * No GL calls: never create ofTexture/ofFbo, call ofDraw*, or query window size.
//     Must be safe to run on worker threads without a GL context.
//   * No exceptions: failures return false + ofLogError.
//
// Dependencies: core/FrameCache depends on io/VideoDecoder and io/Mp4RandomReader
//   (pure leaf adapters below core; core never depends upward on analysis/vision/ui).

#include "ofPixels.h"

#include <array>
#include <cstdint>
#ifndef _WIN32
#include <fstream>
#endif
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bv {

class Mp4RandomReader;

class FrameCache {
public:
    // On-disk format version:
    //   v1 = raw RGB24 frames.bin
    //   v2 = indexed JPEG pack (frames.mjpg + frames.idx)
    //   v3 = closed-GOP zero-B-frame H.264 MP4 (frames.mp4 + optional frames.vidx)
    static constexpr int kFormatVersion   = 1;
    static constexpr int kFormatVersionV2 = 2;
    static constexpr int kFormatVersionV3 = 3;

    FrameCache();
    ~FrameCache();
    FrameCache(const FrameCache&) = delete;
    FrameCache& operator=(const FrameCache&) = delete;

    // Decode once and write to disk. videoPath may be absolute or relative to data dir.
    // If a valid cache already exists, returns true directly without re-decoding.
    bool build(const std::string& videoPath, const std::string& cacheDir);

    // Open an existing cache. Returns false if meta is missing, version mismatches, or frames.bin size differs.
    bool open(const std::string& cacheDir);

    int   frameCount() const { return frames_; }
    float fps() const { return fps_; }
    int   width() const { return width_; }
    int   height() const { return height_; }

    // Read frame `index` into `out` (RGB24). Returns false on out-of-range or I/O error without crashing.
    bool readFrame(int index, ofPixels& out) const;

    // Read-only helpers outside the contract (do not alter §5.2 signatures)
    // Explicitly build a disk-safe v2 jpeg_pack cache (stride <= 0 chooses 2 for >=45fps else 1).
    bool               buildJpegPack(const std::string& videoPath, const std::string& cacheDir, int stride = 0);
    // Read a contiguous vertical row band [y0, y1) of RGB24 frame `index` into `dst` ((y1 - y0) * width * 3 bytes).
    bool               readFrameRows(int index, int y0, int y1, unsigned char* dst) const;
    // Source keyframe index whose pixels back `index` (equals `index` for v1/v3 identity; shared frame index for v2/v3 vidx packs).
    int                sourceFrameOf(int index) const;
    bool               isJpegPack() const { return formatVersion_ == kFormatVersionV2; }
    bool               isH264Mp4() const { return formatVersion_ == kFormatVersionV3; }
    bool               isCompressedPack() const {
        return formatVersion_ == kFormatVersionV2 || formatVersion_ == kFormatVersionV3;
    }
    int                formatVersion() const { return formatVersion_; }
    bool               isOpen() const { return opened_; }
    const std::string& cacheDir() const { return cacheDir_; }
    const std::string& sourceName() const { return src_; }
    std::int64_t       frameBytes() const { return frameBytes_; }   // w*h*3
    double             durationSec() const { return fps_ > 0.f ? static_cast<double>(frames_) / fps_ : 0.0; }

    // Project convention: clipId = video filename stem ("a/b/x.mp4" -> "x").
    static std::string clipIdFromVideo(const std::string& videoPath);
    // <cacheRoot>/<clipId>
    static std::string cacheDirFor(const std::string& cacheRoot, const std::string& videoPath);

private:
    struct Meta {
        int         version        = 0;
        std::string mode;
        int         w              = 0;
        int         h              = 0;
        double      fps            = 0.0;
        int         frames         = -1;
        int         videoFrames    = -1;
        double      videoFps       = 0.0;
        int         videoFpsNum    = 0;
        int         videoFpsDen    = 0;
        int         gop            = 0;
        bool        hasVideoFrames = false;
        bool        hasVideoFps    = false;
        bool        hasVideoFpsNum = false;
        bool        hasVideoFpsDen = false;
        bool        hasGop         = false;
        std::string src;
    };

    // Binary entry in frames.idx for v2 jpeg_pack (16 bytes, little-endian <QII).
    struct JpegIndexEntry {
        std::uint64_t offset = 0;
        std::uint32_t size   = 0;
        std::uint32_t flags  = 0;
    };
    static_assert(sizeof(JpegIndexEntry) == 16, "JpegIndexEntry must be 16 bytes");

    struct JpegLruSlot {
        std::uint64_t              offset = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t              stamp  = 0;
        std::vector<unsigned char> rgb;
    };
    static constexpr std::size_t kJpegLruSlots = 8;

    bool                 readMeta(const std::string& path, Meta& out, std::string& err) const;
    bool                 writeMeta(const std::string& path, const Meta& m) const;
    void                 reset();
    void                 rebuildJpegSourceFrames();
    const unsigned char* decodeJpegToLruLocked(std::uint64_t offset, std::uint32_t size) const;
    bool                 ensureMp4ReaderLocked() const;
#ifdef _WIN32
    void                 openV1Mmap();
    void                 closeV1Mmap();
#endif

    std::string  cacheDir_;      // Normalized directory path (no trailing separator)
    std::string  framesFile_;    // cacheDir_/frames.bin (v1), frames.mjpg (v2), or frames.mp4 (v3)
    std::string  src_;           // Original video filename ("src" in meta.json)
    int          formatVersion_ = kFormatVersion;
    int          width_      = 0;
    int          height_     = 0;
    int          frames_     = 0;
    float        fps_        = 0.f;
    std::int64_t frameBytes_ = 0;
    std::uint64_t packBytes_ = 0;
    bool         opened_     = false;

    std::vector<JpegIndexEntry> jpegIndex_;
    std::vector<int>            jpegSourceFrame_;
    mutable std::array<JpegLruSlot, kJpegLruSlots> jpegLru_{};
    mutable std::uint64_t                          jpegLruClock_ = 0;
    mutable std::vector<unsigned char>             jpegReadBuf_;

    int                                      v3VideoFrames_ = 0;
    double                                   v3VideoFps_    = 0.0;
    int                                      v3Gop_         = 60;
    int                                      v3FpsNum_      = 0;
    int                                      v3FpsDen_      = 0;
    std::vector<std::int32_t>                v3Vidx_;
    std::vector<int>                         v3SourceFrame_;
    mutable std::unique_ptr<Mp4RandomReader> mp4Reader_;
    mutable bool                             v3OpenFailed_  = false;

    // Reuse persistent read-only handles/streams for sequential playback vs random row sampling without lock/read-ahead contention.
    mutable std::mutex    seqReadMutex_;
    mutable std::mutex    rndReadMutex_;
#ifdef _WIN32
    mutable void*         seqReadHandle_ = nullptr; // Sequential full-frame handle (FILE_FLAG_SEQUENTIAL_SCAN)
    mutable void*         rndReadHandle_ = nullptr; // Random row-band handle (FILE_FLAG_RANDOM_ACCESS)
    void*                 v1MapFile_     = nullptr;
    void*                 v1MapHandle_   = nullptr;
    const unsigned char*  v1MapPtr_      = nullptr;
    std::uint64_t         v1MapBytes_    = 0;
#else
    mutable std::ifstream seqReadStream_;
    mutable std::ifstream rndReadStream_;
#endif
};

} // namespace bv
