#pragma once

// FrameCacheSelfTest -- Stage 0 self-test (F-01..F-09).
//
// Modes:
//   * Default (`fullVideo = false`, unless env `BV_FRAMECACHE_FULL=1`):
//     Fast, deterministic, low-disk (< 50 MB) synthetic cache roundtrip,
//     JsonScan edge-case validation, Unicode UTF-8 path support, and RAII cleanup.
//   * Full video (`fullVideo = true` or `BV_FRAMECACHE_FULL=1`):
//     Full decode pass on bin/data/nba_20241212_q02_wide01.mp4 with RAII cleanup
//     of both cacheA and cacheB on exit (success or failure).
//
// Design constraints:
//   * Runs before window creation (in main.cpp after ofInit() and before
//     ofCreateWindow()), proving this layer truly requires no GL context.
//   * Depends only on FrameCache, PathUtil, ofPixels, and the C++ standard library;
//     never touches ofTexture, ofFbo, or ofDraw*.
//   * No exceptions: failures record the reason in result.detail without crashing subsequent tests.

#include <string>
#include <vector>

namespace bv {

struct FrameCacheTestResult {
    std::string id;      // "F-01"
    std::string title;   // One-line summary
    std::string detail;  // Actual vs. expected values
    bool        pass = false;
};

// Summary counters for report header and CLI exit code.
struct FrameCacheSelfTestSummary {
    bool        ran = false;
    std::string dataDir;
    std::string videoPath;
    std::string cacheDirA;
    std::string cacheDirB;

    double    buildMs    = 0.0;   // Full decode pass in F-01
    double    rebuildMs  = 0.0;   // Second full decode pass in F-07
    double    reopenMs   = 0.0;   // Single open() duration in F-02
    long long cacheBytes = 0;     // frames.bin byte size
    int       frameCount = 0;
    float     fps        = 0.f;
    int       width      = 0;
    int       height     = 0;

    int  passed = 0;
    int  total  = 0;
    bool allPassed() const { return total > 0 && passed == total; }
};

// dataDir is the path to bin/data (trailing separator optional; empty falls back to temp dir).
std::vector<FrameCacheTestResult> runFrameCacheSelfTest(const std::string&         dataDir,
                                                        FrameCacheSelfTestSummary& summary);

std::vector<FrameCacheTestResult> runFrameCacheSelfTest(const std::string&         dataDir,
                                                        FrameCacheSelfTestSummary& summary,
                                                        bool                       fullVideo);

// Plain-text report (also written to bin/data/framecache_selftest.txt).
std::string formatFrameCacheSelfTestReport(const std::vector<FrameCacheTestResult>& results,
                                           const FrameCacheSelfTestSummary&         summary,
                                           const std::string&                       generatedAt);

} // namespace bv
