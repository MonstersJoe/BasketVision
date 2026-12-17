#pragma once

// MetricsSelfTest -- Unit tests for METRICS.md §5 (M-01..M-10) +
// task-required M-11 (direction invariance) / M-12 (input immutability) + 4 supplementary cases.
//
// Pure computation with no file I/O or oF runtime dependency: ofApp writes
// the results to bin/data/metrics_selftest.txt and logs them; the same cases
// can also run standalone without oF.

#include <string>
#include <vector>

namespace bv {

struct SelfTestResult {
    std::string id;      // "M-01"
    std::string title;   // One-line description
    std::string detail;  // Actual vs. expected values
    bool        pass = false;
};

std::vector<SelfTestResult> runMetricsSelfTest();

// Render results into a plain-text report for disk output (including CourtSpec
// stub parameters, per-case actual/expected values, and summary line).
// generatedAt is provided by the caller (oF ofGetTimestampString or CLI timestamp).
std::string formatMetricsSelfTestReport(const std::vector<SelfTestResult>& results,
                                        const std::string& generatedAt);

} // namespace bv
