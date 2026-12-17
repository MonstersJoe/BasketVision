#include "Hungarian.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace bv {
namespace {

constexpr int kStackCols = 64;

void coreImpl(const double* c, int rows, int cols,
              double* u, double* v, double* minv, int* p, int* way, char* used,
              std::vector<int>& out) {
    const double kInf = std::numeric_limits<double>::infinity();
    std::fill_n(u, rows + 1, 0.0);
    std::fill_n(v, cols + 1, 0.0);
    std::fill_n(p, cols + 1, 0);
    std::fill_n(way, cols + 1, 0);

    for (int i = 1; i <= rows; ++i) {
        p[0] = i;               // sentinel: column 0 = start of current pass
        int j0 = 0;
        std::fill_n(minv, cols + 1, kInf);
        std::fill_n(used, cols + 1, 0);

        do {
            used[j0] = 1;
            const int i0 = p[j0];   // row currently matched to column j0
            const double* rowPtr = c + static_cast<std::size_t>(i0 - 1) * static_cast<std::size_t>(cols);
            const double ui0 = u[i0];
            double delta = kInf;
            int j1 = 0;

            for (int j = 1; j <= cols; ++j) {
                if (used[j]) continue;
                const double cur = rowPtr[j - 1] - ui0 - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }

            if (!(delta < kInf)) {
                out.assign(static_cast<std::size_t>(rows), -1);
                return;
            }

            for (int j = 0; j <= cols; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);   // found an empty column -> augmenting path complete

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    out.assign(static_cast<std::size_t>(rows), -1);
    for (int j = 1; j <= cols; ++j) {
        const int i = p[j];
        if (i >= 1 && i <= rows) out[static_cast<std::size_t>(i - 1)] = j - 1;
    }
}

void core(const double* c, int rows, int cols, std::vector<int>& out) {
    if (rows <= kStackCols && cols <= kStackCols) {
        std::array<double, kStackCols + 1> u, v, minv;
        std::array<int, kStackCols + 1> p, way;
        std::array<char, kStackCols + 1> used;
        coreImpl(c, rows, cols, u.data(), v.data(), minv.data(), p.data(), way.data(), used.data(), out);
        return;
    }
    std::vector<double> u(static_cast<std::size_t>(rows + 1));
    std::vector<double> v(static_cast<std::size_t>(cols + 1));
    std::vector<double> minv(static_cast<std::size_t>(cols + 1));
    std::vector<int>    p(static_cast<std::size_t>(cols + 1));
    std::vector<int>    way(static_cast<std::size_t>(cols + 1));
    std::vector<char>   used(static_cast<std::size_t>(cols + 1));
    coreImpl(c, rows, cols, u.data(), v.data(), minv.data(), p.data(), way.data(), used.data(), out);
}

} // namespace

bool solveAssignmentFlat(const double* cost, int n, int m, std::vector<int>& result) {
    result.clear();
    if (n < 0 || m < 0) return false;
    if (n == 0) return true;
    if (m == 0) {
        result.assign(static_cast<std::size_t>(n), -1);
        return true;
    }
    if (cost == nullptr) return false;
    const std::size_t total = static_cast<std::size_t>(n) * static_cast<std::size_t>(m);
    for (std::size_t k = 0; k < total; ++k) {
        if (!std::isfinite(cost[k])) return false;
    }

    if (n <= m) {
        core(cost, n, m, result);
        return true;
    }

    // More rows than columns: transpose first, then map col->row back to row->col.
    constexpr std::size_t kStackTransposeCap = 4096u;
    std::array<double, kStackTransposeCap> flatStack;
    std::vector<double> flatHeap;
    double* flatPtr = nullptr;
    if (total <= kStackTransposeCap) {
        flatPtr = flatStack.data();
    } else {
        flatHeap.resize(total);
        flatPtr = flatHeap.data();
    }
    for (int i = 0; i < n; ++i) {
        const double* src = cost + static_cast<std::size_t>(i) * static_cast<std::size_t>(m);
        for (int j = 0; j < m; ++j) {
            flatPtr[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] = src[j];
        }
    }
    std::vector<int> colToRow;
    core(flatPtr, m, n, colToRow);

    result.assign(static_cast<std::size_t>(n), -1);
    for (int j = 0; j < m; ++j) {
        const int i = colToRow[static_cast<std::size_t>(j)];
        if (i >= 0 && i < n) result[static_cast<std::size_t>(i)] = j;
    }
    return true;
}

bool solveAssignment(const std::vector<std::vector<double>>& cost, std::vector<int>& result) {
    result.clear();

    const int n = static_cast<int>(cost.size());
    if (n == 0) return true;                          // 0 rows: empty solution

    const int m = static_cast<int>(cost[0].size());
    for (const std::vector<double>& row : cost) {
        if (static_cast<int>(row.size()) != m) return false;   // ragged matrix
        for (double x : row) {
            if (!std::isfinite(x)) return false;               // reject NaN / inf
        }
    }
    if (m == 0) {
        result.assign(static_cast<std::size_t>(n), -1);        // 0 columns: rows exist but no columns
        return true;
    }

    if (n <= m) {
        std::vector<double> flat;
        flat.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(m));
        for (const std::vector<double>& row : cost) flat.insert(flat.end(), row.begin(), row.end());
        core(flat.data(), n, m, result);
        return true;
    }

    // More rows than columns: transpose first, then map col->row back to row->col.
    std::vector<double> flat(static_cast<std::size_t>(n) * static_cast<std::size_t>(m));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            flat[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] = cost[i][j];
        }
    }
    std::vector<int> colToRow;   // after transpose, "rows" are the original columns
    core(flat.data(), m, n, colToRow);

    result.assign(static_cast<std::size_t>(n), -1);
    for (int j = 0; j < m; ++j) {
        const int i = colToRow[static_cast<std::size_t>(j)];
        if (i >= 0 && i < n) result[static_cast<std::size_t>(i)] = j;
    }
    return true;
}

double assignmentCost(const std::vector<std::vector<double>>& cost, const std::vector<int>& result) {
    double total = 0.0;
    for (std::size_t i = 0; i < result.size() && i < cost.size(); ++i) {
        const int j = result[i];
        if (j < 0 || static_cast<std::size_t>(j) >= cost[i].size()) continue;
        total += cost[i][static_cast<std::size_t>(j)];
    }
    return total;
}

} // namespace bv
