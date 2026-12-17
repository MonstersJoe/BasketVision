#pragma once

// CourtCalibSelfTest - Self-test suite for CourtCalibrator (C-01..C-08).
//
// Design constraints (consistent with DetectorSelfTest):
//   * Pure CPU + OpenCV videoio. **No GL window**, no ofTexture / ofFbo.
//   * Reference values come from the verified Python calibration reference
//     (same court_keypoints.onnx / yolov8n.onnx) on exact FNV-1a verified frames.
//   * Never throws; failure reasons are recorded in result details.
//
// Test frame definition (sole deterministic definition):
//   Exact middle frame (sequential FFmpeg decode from frame 0 to total//2) pinned
//   under bin/data/court_frames/<NAME>_mid.png and verified by FNV-1a fingerprint.
//   Deterministic extraction from bin/data/{nba_20241212_q02_wide01,14294_17_18,
//   150_17_18,156_17_18}.mp4 uses Python OpenCV CAP_FFMPEG sequential decode to
//   total//2; C-07 frame 251005 matches data/eval/annotate/10_WAS_paint.png and
//   Dataset/nba_videos/2025-01-27-was-vs-dal.mp4 FFmpeg seek 251005 (0x2847ac0b41140d45).
//   Unverified MSMF/FrameCache fallbacks are refused; missing or mismatched optional
//   reference fixtures emit [SKIP] rather than calibrating on wrong frames.
//
// Cases:
//   C-01  Keypoint model / court JSON load succeeds; 33 court vertices; invalid path returns false
//   C-02  Keypoint count at fixed thr=0.60 within +-2 of Python across verified reference frames
//   C-03  Post-refinement IoU within +-0.10 of Python on verified frames (also lists
//         the spec sheet's reference values side-by-side and explains discrepancies)
//   C-04  Post-refinement keypoint RMS remains finite & bounded while refinement never
//         increases objective cost (joint kp + IoU optimization; reports RMS delta)
//   C-04b Refinement never worsens the cost function / lowers IoU (true invariant of refine())
//   C-05  Single-frame latency (median of verified frames, or bundled broadcast/synthetic fallback;
//         target < 1200 ms) + per-stage breakdown
//   C-06  All-black image / empty ofPixels does not crash and returns ok == false
//   C-07  Low-angle frame (2025-01-27 was-vs-dal frame 251005, fp 0x2847ac0b41140d45):
//         adaptive threshold yields >= 6 keypoints and refined paint IoU >= 0.85 (Python: 0.93)
//   C-08  Offline numeric guards (pyRound non-finite, nelderMead8 NaN/Inf, singular H)

#include <string>
#include <vector>

namespace bv {

struct CourtCalibTestResult {
    std::string id;      // "C-01"
    std::string title;   // One-line summary
    std::string detail;  // Actual vs expected values (or [SKIP] reason)
    bool        pass    = false;
    bool        skipped = false; // True when optional reference fixture is absent or unverified
};

// Run C-01..C-08 and return results ordered by ID.
std::vector<CourtCalibTestResult> runCourtCalibSelfTest();

// Format as a plain-text report suitable for saving to disk or pasting.
std::string formatCourtCalibSelfTestReport(const std::vector<CourtCalibTestResult>& results,
                                           const std::string& generatedAt);

} // namespace bv
