#pragma once

// Hungarian.h -- Linear Assignment Problem (LAP) solver.
//
// Implements the shortest-augmenting-path variant of the Kuhn-Munkres /
// Jonker-Volgenant family (e-maxx style, O(n^2 m) complexity on a dense matrix).
// No third-party dependency is pulled in:
//   * Depends only on <vector> / <cmath> -- no GL, no oF, no OpenCV;
//   * The tracker only solves a small LAP of order ~tens per frame, so the
//     binary size and licensing overhead of vendoring a library are unjustified;
//   * We need explicit "infeasible edge = big-M" semantics, and writing our own
//     locks down the exact contract with the caller.
//
// Semantic contract (callers must follow):
//   cost[i][j]  = cost of assigning row i to column j, **smaller is better**.
//                 For infeasible edges, fill a sufficiently large value
//                 (>= kInfeasibleCost); the solver does not interpret it and
//                 simply minimizes total cost.
//   result[i]   = column index assigned to row i; -1 means unassigned.
//                 Exactly min(n, m) rows are assigned; all others are -1.
//   Rectangular matrices (n != m) and empty matrices are supported.
//   Returns false only for two invalid-input cases: ragged matrices or
//   non-finite values (in which case result is cleared).
//   The solver **never throws exceptions**.
//
// Correctness evidence: see H-01..H-05 in TrackerSelfTest.cpp (including
// cross-checks against brute-force enumeration on 6x6 matrices).

#include <vector>

namespace bv {

// Recommended value for infeasible edges. Choosing 1e9 ensures that summing
// dozens of such edges stays within double's exact integer range (2^53),
// avoiding precision loss during solver comparisons.
constexpr double kInfeasibleCost = 1e9;

// Solves minimum-cost assignment. See file header for the semantic contract.
bool solveAssignment(const std::vector<std::vector<double>>& cost, std::vector<int>& result);

// Flat row-major (rows x cols) overload avoiding nested std::vector allocations in hot loops.
bool solveAssignmentFlat(const double* cost, int rows, int cols, std::vector<int>& result);

// Computes total cost corresponding to result (for testing/debugging; unassigned rows are skipped).
double assignmentCost(const std::vector<std::vector<double>>& cost, const std::vector<int>& result);

} // namespace bv
