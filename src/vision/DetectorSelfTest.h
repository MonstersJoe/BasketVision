#pragma once

// DetectorSelfTest - Self-test suite for Detector (D-01..D-07).
//
// Design constraints:
//   * Pure CPU. **No GL window**, no ofTexture / ofFbo, so it can run headless
//     via `MiniProject.exe --selftest` (main.cpp returns directly).
//   * Reference counts were verified with Python + the same yolov8n.onnx
//     (conf = 0.25, NMS = 0.45, input 640x640).
//   * Never throws; failures record details in the result struct.
//
// Cases:
//   D-01  Model loads with isLoaded() == true; invalid path returns false (no throw)
//   D-02  Person detection counts on 5 reference frames within +-2 of reference
//   D-03  All boxes stay inside frame bounds: 0 <= x, x+w <= W; 0 <= y, y+h <= H
//   D-04  3 consecutive calls on the same frame yield identical results (determinism)
//   D-05  1080p -> 640 single-frame latency (prints median ms)
//   D-06  All-black / empty image does not crash; returns 0 or very few boxes
//   D-07  (Extra) 4 threads calling detect() concurrently match single-thread baseline field-for-field

#include <string>
#include <vector>

namespace bv {

struct DetectorTestResult {
    std::string id;      // "D-01"
    std::string title;   // One-line summary
    std::string detail;  // Actual vs expected values
    bool        pass = false;
};

// Run D-01..D-07 and return results ordered by ID.
std::vector<DetectorTestResult> runDetectorSelfTest();

// Format as a plain-text report (includes environment info, per-test actuals, and summary).
std::string formatDetectorSelfTestReport(const std::vector<DetectorTestResult>& results,
                                        const std::string& generatedAt);

} // namespace bv
