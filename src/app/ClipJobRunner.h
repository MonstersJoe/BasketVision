#pragma once

// ClipJobRunner -- Non-blocking background launcher for tools/analyze_nba.py.
//
// Coordinates / lifecycle:
//   - Spawns Python GPU worker via Win32 CreateProcessW (CREATE_NO_WINDOW) so
//     the live 60 fps UI remains completely responsive while any local MP4/MKV
//     or remote URL (YouTube / Bilibili / direct link) is analyzed into a
//     standard ClipBundle under bin/data/cache/<clipId>/.
//   - Polls an atomic progress.json file written by the worker at low frequency
//     (<= 3 Hz) and reports structured status back to ofApp.
//   - Safe to destroy at any time (cancels active worker cleanly).

#include <chrono>
#include <string>

namespace bv {

struct ClipJobStatus {
    bool        active     = false;
    bool        finished   = false;
    bool        succeeded  = false;
    float       percent    = 0.f;   // 0..100
    double      elapsedSec = 0.0;   // Seconds since job launch
    double      etaSec     = -1.0;  // Estimated remaining seconds (< 0 when unavailable)
    std::string stage;              // "INGEST" | "SCAN" | "DETECT" | "CALIB" | "TRACK" | "DONE" | "ERROR"
    std::string detail;
    std::string clipId;
    std::string error;
    std::string logPath;            // UTF-8 path to worker stdout/stderr log (_import_last.log)
};

class ClipJobRunner {
public:
    ClipJobRunner() = default;
    ~ClipJobRunner();

    ClipJobRunner(const ClipJobRunner&)            = delete;
    ClipJobRunner& operator=(const ClipJobRunner&) = delete;

    // Start background analysis of a local video path or HTTP(S) URL.
    // maxMinutes <= 0 analyzes the full video; > 0 caps duration (e.g. 18 for Q1 pilot).
    bool start(const std::string& source, float maxMinutes, const std::string& cacheRoot,
               std::string& outError);

    // Poll process liveness and throttled progress.json updates.
    ClipJobStatus poll();

    // Return latest snapshot without touching OS handles or disk.
    const ClipJobStatus& status() const { return status_; }

    bool isActive() const { return status_.active; }

    // Request immediate termination of any running worker and release OS handles.
    void cancel();

    // Pure parser for worker progress.json (exposed for headless unit tests).
    static bool parseProgressJson(const std::string& rawBytes, ClipJobStatus& out);

    // Pure ETA estimator from elapsed time (s) and progress percent (0..100).
    // Returns -1.0 when percent < 2.0f || percent >= 99.5f || elapsedSec < 1.0 (or non-finite),
    // otherwise elapsedSec * (100.0 - percent) / percent clamped to [0.0, 86400.0].
    static double computeImportEtaSec(double elapsedSec, float percent);

    // Validate and sanitize a candidate local video path or http(s) URL before spawning.
    static bool validateSourceInput(const std::string& raw, std::string& cleaned, std::string& outError);

private:
    void closeHandles();
    void readProgressFile();

    void*                                 procHandle_   = nullptr;
    void*                                 jobHandle_    = nullptr;
    void*                                 logHandle_    = nullptr;
    std::string                           progressPath_;
    std::string                           logPath_;
    ClipJobStatus                         status_{};
    std::chrono::steady_clock::time_point startedAt_{};
    std::chrono::steady_clock::time_point lastPollTime_{};
};

} // namespace bv
