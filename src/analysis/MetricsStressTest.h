#pragma once

// MetricsStressTest -- Property-based stress tests with random data, supplementing
// cases uncovered by the 10 manual tests in METRICS.md:
//
//   1. Direction invariance: for arbitrary float coordinates, whether the 5 shape
//      metrics are bitwise equal for attacksPositiveX = true vs. false;
//   2. Convex hull consistency: vertices come from input points, area <= bounding
//      box area, and area >= 0;
//   3. Degenerate inputs: 0/1/2 players, all coincident, out-of-bounds, and huge
//      coordinates -> no crash, no NaN;
//   4. Three-point line: fine-grid point-by-point cross-check against independent
//      "two straight segments + arc" reference;
//   5. DISTANCE: random motion sequences vs. hand-computed totals; repeated calls
//      on the same frame do not accumulate;
//   6. player(): distToNearestMate / distToNearestOpp vs. brute-force recomputation.
//
// Does not write files; callers decide how to persist output (main.cpp --stress).

#include <string>

namespace bv {

struct StressResult {
    int         cases    = 0;
    int         failures = 0;
    std::string summary;  // Multi-line plain text
};

StressResult runMetricsStressTest(unsigned seed = 20261117u, int randomSets = 20000,
                                  int gridProbes = 4000);

} // namespace bv
