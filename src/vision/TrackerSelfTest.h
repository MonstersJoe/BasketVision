#pragma once

// TrackerSelfTest -- Unit tests and mutation tests for vision/Tracker.
//
// Uses **synthetic sequences** exclusively, with no video / model / GL context:
//   T-01..T-07  7 tracking scenarios required by the task specification
//   T-08        Additional: low-score detections (0.30 < highScore) must sustain
//               a track via stage-2 association
//   H-01..H-05  Hungarian solver (including cross-check vs brute-force enumeration)
//   K-01..K-03  7-D Kalman filter (convergence / Mahalanobis gate / degenerate input)
//   E-01/E-02   Robustness (empty frames, bad detections, bad timestamps) & per-frame timing
//   MT-01..MT-03 Mutation tests: deliberately break maxAge / iouGate / low-score band
//               and verify the corresponding cases fail (proving the tests have teeth)
//
// Usage: `MiniProject.exe --selftest` (see main.cpp). Exit code 0 = all pass.
// Pure computation, no GL, no file I/O; file output is handled by main.cpp.

#include <string>
#include <vector>

namespace bv {

struct TrackerTestResult {
    std::string id;      // "T-01"
    std::string title;   // one-line description
    std::string detail;  // measured vs expected values
    bool        pass = false;
};

std::vector<TrackerTestResult> runTrackerSelfTest();

// Formats results into a plain-text report (parameters, per-case measurements, summary line).
std::string formatTrackerSelfTestReport(const std::vector<TrackerTestResult>& results,
                                        const std::string& generatedAt);

} // namespace bv
