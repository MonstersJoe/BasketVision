// CourtCalibratorRefine.cpp -- HSV paint-lane segmentation, lane IoU masks,
//                              reprojection error, and 8D Nelder-Mead refinement
//                              for CourtCalibrator (split from CourtCalibrator.cpp).
//
// Coordinates:
//   - `cpts` and `geo_.laneQuads` / `geo_.cc` are in court metres [0, L] x [0, WD].
//   - `ipts`, `roi`, and `H` (court -> image) operate in source image pixels.
//   - Zero OpenGL calls; safe on background worker threads.

#include "CourtCalibrator.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bv {
namespace {

using SteadyClock = std::chrono::steady_clock;

// refine(): iters=(10., 3.), maxiter=600, xatol=.04, fatol=1e-3
constexpr int    kNmMaxIter = 600;
constexpr double kNmXatol   = 0.04;
constexpr double kNmFatol   = 1e-3;

// Cost weights (matches Python reference tools/calib_seq5.py)
constexpr double kCostWarp    = 0.05;   // 0.05 * mean(|delta|)
constexpr double kCostIou     = 600.0;  // 600 * (1 - IoU)
constexpr double kInvalidCost = 1.0e9;  // Penalty returned for singular / non-finite homographies

// Area-fraction window for paint_mask
constexpr double kAreaFracLo = 0.004;
constexpr double kAreaFracHi = 0.28;

double msSince(const SteadyClock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

bool isValidHomography3x3(const cv::Mat& Hm) {
    if (Hm.empty() || Hm.rows != 3 || Hm.cols != 3 || Hm.type() != CV_64F) {
        return false;
    }
    double m[9];
    if (Hm.isContinuous()) {
        const double* p = Hm.ptr<double>(0);
        for (int i = 0; i < 9; ++i) {
            if (!std::isfinite(p[i])) return false;
            m[i] = p[i];
        }
    } else {
        for (int r = 0; r < 3; ++r) {
            const double* p = Hm.ptr<double>(r);
            for (int c = 0; c < 3; ++c) {
                if (!std::isfinite(p[c])) return false;
                m[r * 3 + c] = p[c];
            }
        }
    }
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7])
                     - m[1] * (m[3] * m[8] - m[5] * m[6])
                     + m[2] * (m[3] * m[7] - m[4] * m[6]);
    return std::isfinite(det) && std::abs(det) > 1e-12;
}

double computeIouMasked(const cv::Mat& pm, const cv::Mat& lm, const cv::Mat& vd, bool pmAlreadyMasked) {
    const int rows = std::min({pm.rows, lm.rows, vd.rows});
    const int cols = std::min({pm.cols, lm.cols, vd.cols});
    if (rows <= 0 || cols <= 0) return 0.0;
    std::int64_t interCnt = 0;
    std::int64_t unionCnt = 0;
#if defined(__AVX2__)
    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vOne  = _mm256_set1_epi8(1);
    __m256i accInter = _mm256_setzero_si256();
    __m256i accUnion = _mm256_setzero_si256();
    for (int r = 0; r < rows; ++r) {
        const uchar* pPm = pm.ptr<uchar>(r);
        const uchar* pLm = lm.ptr<uchar>(r);
        const uchar* pVd = vd.ptr<uchar>(r);
        int c = 0;
        for (; c + 32 <= cols; c += 32) {
            const __m256i vPm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pPm + c));
            const __m256i vLm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pLm + c));
            const __m256i vVd = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pVd + c));
            const __m256i a = _mm256_min_epu8(pmAlreadyMasked ? vPm : _mm256_and_si256(vPm, vVd), vOne);
            const __m256i b = _mm256_min_epu8(_mm256_and_si256(vLm, vVd), vOne);
            accInter = _mm256_add_epi64(accInter, _mm256_sad_epu8(_mm256_and_si256(a, b), vZero));
            accUnion = _mm256_add_epi64(accUnion, _mm256_sad_epu8(_mm256_or_si256(a, b), vZero));
        }
        for (; c < cols; ++c) {
            const uchar v = pVd[c];
            const uchar a = (pmAlreadyMasked ? pPm[c] : (pPm[c] & v)) ? 1u : 0u;
            const uchar b = (pLm[c] & v) ? 1u : 0u;
            interCnt += (a & b);
            unionCnt += (a | b);
        }
    }
    alignas(32) std::int64_t tmpI[4]{}, tmpU[4]{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmpI), accInter);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmpU), accUnion);
    interCnt += tmpI[0] + tmpI[1] + tmpI[2] + tmpI[3];
    unionCnt += tmpU[0] + tmpU[1] + tmpU[2] + tmpU[3];
#else
    for (int r = 0; r < rows; ++r) {
        const uchar* pPm = pm.ptr<uchar>(r);
        const uchar* pLm = lm.ptr<uchar>(r);
        const uchar* pVd = vd.ptr<uchar>(r);
        for (int c = 0; c < cols; ++c) {
            const uchar v = pVd[c];
            const uchar a = (pmAlreadyMasked ? pPm[c] : (pPm[c] & v)) ? 1u : 0u;
            const uchar b = (pLm[c] & v) ? 1u : 0u;
            interCnt += (a & b);
            unionCnt += (a | b);
        }
    }
#endif
    return (unionCnt > 0) ? (static_cast<double>(interCnt) / static_cast<double>(unionCnt)) : 0.0;
}

} // namespace

namespace detail {

// 8D Nelder-Mead. Matches scipy.optimize._optimize._minimize_neldermead semantics
// (rho=1, chi=2, psi=0.5, sigma=0.5; iteration starts at 1, convergence check at
//  top of loop, argsort at end of each iteration to move best vertex to index 0).
NmResult nelderMead8(const std::function<double(const double*)>& f,
                     const std::array<double, 8>& x0, double step) {
    constexpr int    N     = 8;
    constexpr double rho   = 1.0;
    constexpr double chi   = 2.0;
    constexpr double psi   = 0.5;
    constexpr double sigma = 0.5;

    auto sanitize = [](double v) -> double {
        return std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
    };
    auto evalSafe = [&](const double* x) -> double {
        return sanitize(f(x));
    };

    std::array<std::array<double, N>, N + 1> sim{};
    std::array<double, N + 1>                fsim{};

    sim[0] = x0;
    for (int k = 0; k < N; ++k) {
        sim[k + 1] = x0;
        sim[k + 1][k] += step;      // Python: best + np.eye(8) * s
    }
    for (int k = 0; k <= N; ++k) {
        fsim[k] = evalSafe(sim[k].data());
    }

    auto sortSimplex = [&]() {
        std::array<int, N + 1> idx{};
        for (int i = 0; i <= N; ++i) idx[i] = i;
        std::stable_sort(idx.begin(), idx.end(),
                         [&](int a, int b) { return sanitize(fsim[a]) < sanitize(fsim[b]); });
        std::array<std::array<double, N>, N + 1> s2{};
        std::array<double, N + 1>                f2{};
        for (int i = 0; i <= N; ++i) {
            s2[i] = sim[idx[i]];
            f2[i] = fsim[idx[i]];
        }
        sim  = s2;
        fsim = f2;
    };
    sortSimplex();
    if (!std::isfinite(fsim[0])) {
        NmResult out;
        out.x     = sim[0];
        out.f     = fsim[0];
        out.iters = 0;
        return out;
    }

    int iterations = 1;
    while (iterations < kNmMaxIter) {
        double dxMax = 0.0;
        double dfMax = 0.0;
        for (int i = 1; i <= N; ++i) {
            for (int j = 0; j < N; ++j) {
                dxMax = std::max(dxMax, std::fabs(sim[i][j] - sim[0][j]));
            }
            const double df = std::isfinite(fsim[i])
                                  ? std::fabs(fsim[0] - fsim[i])
                                  : std::numeric_limits<double>::infinity();
            dfMax = std::max(dfMax, df);
        }
        if (dxMax <= kNmXatol && dfMax <= kNmFatol) {
            break;
        }

        double xbar[N];
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int i = 0; i < N; ++i) s += sim[i][j];
            xbar[j] = s / N;
        }

        double xr[N];
        for (int j = 0; j < N; ++j) {
            xr[j] = (1.0 + rho) * xbar[j] - rho * sim[N][j];
        }
        const double fxr = evalSafe(xr);

        int doshrink = 0;
        if (fxr < fsim[0]) {
            double xe[N];
            for (int j = 0; j < N; ++j) {
                xe[j] = (1.0 + rho * chi) * xbar[j] - rho * chi * sim[N][j];
            }
            const double fxe = evalSafe(xe);
            if (fxe < fxr) {
                std::copy(xe, xe + N, sim[N].begin());
                fsim[N] = fxe;
            } else {
                std::copy(xr, xr + N, sim[N].begin());
                fsim[N] = fxr;
            }
        } else if (fxr < fsim[N - 1]) {
            std::copy(xr, xr + N, sim[N].begin());
            fsim[N] = fxr;
        } else {
            if (fxr < fsim[N]) {
                double xc[N];
                for (int j = 0; j < N; ++j) {
                    xc[j] = (1.0 + psi * rho) * xbar[j] - psi * rho * sim[N][j];
                }
                const double fxc = evalSafe(xc);
                if (fxc <= fxr) {
                    std::copy(xc, xc + N, sim[N].begin());
                    fsim[N] = fxc;
                } else {
                    doshrink = 1;
                }
            } else {
                double xcc[N];
                for (int j = 0; j < N; ++j) {
                    xcc[j] = (1.0 - psi) * xbar[j] + psi * sim[N][j];
                }
                const double fxcc = evalSafe(xcc);
                if (fxcc < fsim[N]) {
                    std::copy(xcc, xcc + N, sim[N].begin());
                    fsim[N] = fxcc;
                } else {
                    doshrink = 1;
                }
            }

            if (doshrink) {
                for (int j = 1; j <= N; ++j) {
                    for (int d = 0; d < N; ++d) {
                        sim[j][d] = sim[0][d] + sigma * (sim[j][d] - sim[0][d]);
                    }
                    fsim[j] = evalSafe(sim[j].data());
                }
            }
        }

        sortSimplex();
        ++iterations;
        if (!std::isfinite(fsim[0])) {
            break;
        }
    }

    NmResult out;
    out.x     = sim[0];
    out.f     = fsim[0];
    out.iters = iterations;
    return out;
}

} // namespace detail

// paint_mask(): HSV segmentation of the painted key blob; player boxes only mask out IoU valid region.
CourtCalibrator::PaintOut CourtCalibrator::paintMask(const cv::Mat& bgr,
                                                     const std::vector<cv::Rect2f>& people,
                                                     const cv::Mat* hint) {
    PaintOut  out;
    const int h = bgr.rows;
    const int w = bgr.cols;

    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    const int cut = std::clamp(static_cast<int>(h * 0.15), 0, h);
    cv::Mat m = cv::Mat::zeros(h, w, CV_8U);
    for (int y = cut; y < h; ++y) {
        const uchar* hrow = hsv.ptr<uchar>(y);
        uchar*       mrow = m.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
            const int k = x * 3;
            const uchar H = hrow[k];
            const uchar S = hrow[k + 1];
            const uchar V = hrow[k + 2];
            mrow[x] = (S > 90 && V > 50 && (H < 5 || H > 32)) ? 1u : 0u;
        }
    }

    cv::Mat valid = cv::Mat::ones(h, w, CV_8U);
    for (const cv::Rect2f& b : people) {
        const int pad = static_cast<int>(0.15 * std::max(b.width, b.height));
        const int x0  = static_cast<int>(b.x) - pad;
        const int y0  = static_cast<int>(b.y) - pad;
        const int x1  = static_cast<int>(b.x + b.width) + pad;
        const int y1  = static_cast<int>(b.y + b.height) + pad;
        cv::rectangle(valid, cv::Point(x0, y0), cv::Point(x1, y1), cv::Scalar(0), cv::FILLED);
    }

    // Segment blob on the full mask; players are masked out only in IoU
    static const cv::Mat kOpenKernel  = cv::Mat::ones(5, 5, CV_8U);
    static const cv::Mat kCloseKernel = cv::Mat::ones(11, 11, CV_8U);
    cv::morphologyEx(m, m, cv::MORPH_OPEN, kOpenKernel);
    cv::morphologyEx(m, m, cv::MORPH_CLOSE, kCloseKernel);

    cv::Mat   lab, stats, centroids;
    const int n = cv::connectedComponentsWithStats(m, lab, stats, centroids, 8, CV_32S);

    if (n <= 1) {
        out.blob      = cv::Mat::zeros(h, w, CV_8U);
        out.valid     = cv::Mat::zeros(h, w, CV_8U);   // Python also returns all-zero valid here
        out.paintable = false;
        return out;
    }

    const double     totalPx = static_cast<double>(lab.total());
    std::vector<int> cands;
    for (int i = 1; i < n; ++i) {
        const double frac = stats.at<int>(i, cv::CC_STAT_AREA) / totalPx;
        if (frac > kAreaFracLo && frac < kAreaFracHi) {
            cands.push_back(i);
        }
    }
    if (cands.empty()) {
        out.blob      = cv::Mat::zeros(h, w, CV_8U);
        out.valid     = valid;
        out.paintable = false;
        return out;
    }

    auto argMaxArea = [&]() {
        int    bestI = cands[0];
        double bestA = stats.at<int>(cands[0], cv::CC_STAT_AREA);
        for (std::size_t k = 1; k < cands.size(); ++k) {
            const double a = stats.at<int>(cands[k], cv::CC_STAT_AREA);
            if (a > bestA) {
                bestA = a;
                bestI = cands[k];
            }
        }
        return bestI;
    };

    int idx = -1;
    if (hint != nullptr && !hint->empty()) {
        // Use H0-projected lane mask as hint and pick the component with largest overlap
        std::vector<long long> overlap(static_cast<std::size_t>(n), 0);
        for (int y = 0; y < h; ++y) {
            const int*   lp = lab.ptr<int>(y);
            const uchar* hp = hint->ptr<uchar>(y);
            for (int x = 0; x < w; ++x) {
                if (hp[x] != 0) {
                    overlap[static_cast<std::size_t>(lp[x])] += 1;
                }
            }
        }
        int    bestI  = -1;
        double bestOv = 0.0;
        for (int i : cands) {
            const double ov = static_cast<double>(overlap[static_cast<std::size_t>(i)]);
            if (ov > bestOv) {
                bestI  = i;
                bestOv = ov;
            }
        }
        idx = (bestI >= 0 && bestOv > 0.0) ? bestI : argMaxArea();
    } else {
        idx = argMaxArea();
    }

    cv::Mat blob(h, w, CV_8U);
    std::int64_t blobCount = 0;
    for (int y = 0; y < h; ++y) {
        const int* lp = lab.ptr<int>(y);
        uchar*     bp = blob.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
            const uchar hit = (lp[x] == idx) ? 1u : 0u;
            bp[x] = hit;
            blobCount += hit;
        }
    }

    const double blobSum = static_cast<double>(blobCount);
    const double frac    = blobSum / totalPx;
    if (!(frac > kAreaFracLo && frac < kAreaFracHi)) {
        out.blob      = blob;
        out.valid     = valid;
        out.paintable = false;
        return out;
    }

    const int bx  = stats.at<int>(idx, cv::CC_STAT_LEFT);
    const int by  = stats.at<int>(idx, cv::CC_STAT_TOP);
    const int bw  = stats.at<int>(idx, cv::CC_STAT_WIDTH);
    const int bh  = stats.at<int>(idx, cv::CC_STAT_HEIGHT);
    const int pad = static_cast<int>(0.35 * std::max(bw, bh));

    const int x0 = std::max(0, bx - pad);
    const int y0 = std::max(0, by - pad);
    const int x1 = std::min(w, bx + bw + pad);
    const int y1 = std::min(h, by + bh + pad);

    out.blob      = blob;
    out.valid     = valid;
    out.paintable = true;
    out.roi       = cv::Rect(x0, y0, x1 - x0, y1 - y0);
    return out;
}

cv::Mat CourtCalibrator::laneMaskFull(const cv::Mat& H, int fw, int fh) const {
    cv::Mat out = cv::Mat::zeros(fh, fw, CV_8U);
    if (!detail::allFinite3x3(H)) {
        return out;
    }
    for (const std::vector<cv::Point2f>& q : geo_.laneQuads) {
        std::vector<cv::Point2f> proj;
        cv::perspectiveTransform(q, proj, H);
        std::vector<cv::Point> ip;
        ip.reserve(proj.size());
        for (const cv::Point2f& pt : proj) {
            ip.emplace_back(pyRound(pt.x), pyRound(pt.y));
        }
        cv::fillPoly(out, std::vector<std::vector<cv::Point>>{ip}, cv::Scalar(1));
    }
    return out;
}

cv::Mat CourtCalibrator::laneMaskRoi(const cv::Mat& H, const cv::Rect& roi) {
    if (bufLane_.size() != cv::Size(roi.width, roi.height) || bufLane_.type() != CV_8U) {
        bufLane_ = cv::Mat::zeros(roi.height, roi.width, CV_8U);
    } else {
        bufLane_.setTo(0);
    }
    if (!detail::allFinite3x3(H)) {
        return bufLane_;
    }

    const double* h = H.ptr<double>(0);
    for (const std::vector<cv::Point2f>& q : geo_.laneQuads) {
        cv::Point ip[8];
        const int n = static_cast<int>(std::min<std::size_t>(q.size(), 8));
        for (int i = 0; i < n; ++i) {
            const double x = static_cast<double>(q[static_cast<std::size_t>(i)].x);
            const double y = static_cast<double>(q[static_cast<std::size_t>(i)].y);
            const double w = h[6] * x + h[7] * y + h[8];
            const double invW = (std::abs(w) > 1e-12) ? (1.0 / w) : 0.0;
            const double px = (h[0] * x + h[1] * y + h[2]) * invW;
            const double py = (h[3] * x + h[4] * y + h[5]) * invW;
            ip[i] = cv::Point(pyRound(px - roi.x), pyRound(py - roi.y));
        }
        const cv::Point* pts = ip;
        cv::fillPoly(bufLane_, &pts, &n, 1, cv::Scalar(1));
    }
    return bufLane_;
}

double CourtCalibrator::iouRoi(const cv::Mat& pmRoi, const cv::Mat& lmRoi,
                               const cv::Mat& validRoi) {
    return computeIouMasked(pmRoi, lmRoi, validRoi, false);
}

double CourtCalibrator::meanReprojErr(const std::vector<cv::Point2f>& cpts,
                                      const std::vector<cv::Point2f>& ipts, const cv::Mat& H) {
    if (cpts.empty() || !detail::allFinite3x3(H)) return 999.0;
    const double* h = H.ptr<double>(0);
    double sum = 0.0;
    const std::size_t n = cpts.size();
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(cpts[i].x);
        const double y = static_cast<double>(cpts[i].y);
        const double w = h[6] * x + h[7] * y + h[8];
        const double invW = (std::abs(w) > 1e-12) ? (1.0 / w) : 0.0;
        const double dx = (h[0] * x + h[1] * y + h[2]) * invW - static_cast<double>(ipts[i].x);
        const double dy = (h[3] * x + h[4] * y + h[5]) * invW - static_cast<double>(ipts[i].y);
        const double err = std::sqrt(dx * dx + dy * dy);
        if (!std::isfinite(err)) return 999.0;
        sum += err;
    }
    return sum / static_cast<double>(n);
}

double CourtCalibrator::inlierReprojRms(const std::vector<cv::Point2f>& cpts,
                                        const std::vector<cv::Point2f>& ipts,
                                        const cv::Mat& mask, const cv::Mat& H) {
    if (cpts.empty() || !detail::allFinite3x3(H)) return 999.0;
    std::vector<cv::Point2f> pr;
    cv::perspectiveTransform(cpts, pr, H);
    double sumSq = 0.0;
    int    cnt   = 0;
    for (std::size_t i = 0; i < cpts.size(); ++i) {
        if (mask.at<uchar>(static_cast<int>(i)) == 0) continue;
        const double dx = static_cast<double>(pr[i].x) - ipts[i].x;
        const double dy = static_cast<double>(pr[i].y) - ipts[i].y;
        if (!std::isfinite(dx) || !std::isfinite(dy)) continue;
        sumSq += dx * dx + dy * dy;
        ++cnt;
    }
    return (cnt > 0) ? std::sqrt(sumSq / static_cast<double>(cnt)) : 999.0;
}

cv::Mat CourtCalibrator::refineHomographyWithPaint(const cv::Mat& H0, const PaintOut& po,
                                                   const std::vector<cv::Point2f>& cpts,
                                                   const std::vector<cv::Point2f>& ipts,
                                                   double& outScore) {
    const cv::Rect roi = po.roi;
    const cv::Mat  pmRoi(po.blob, roi);
    const cv::Mat  vdRoi(po.valid, roi);

    // a = pm & valid does not depend on H; precompute once
    cv::Mat pmValid;
    cv::bitwise_and(pmRoi, vdRoi, pmValid);

    debug_.iouBefore = static_cast<float>(iouRoi(pmRoi, laneMaskRoi(H0, roi), vdRoi));

    if (!isValidHomography3x3(H0)) {
        outScore = debug_.iouBefore;
        return H0.clone();
    }

    auto costFn = [&](const cv::Mat& Hm, const double* x) -> double {
        if (!isValidHomography3x3(Hm)) {
            return kInvalidCost;
        }
        for (int i = 0; i < 8; ++i) {
            if (!std::isfinite(x[i])) {
                return kInvalidCost;
            }
        }
        const double* h = Hm.ptr<double>(0);
        const std::size_t nPts = cpts.size();
        double kpSum = 0.0;
        for (std::size_t i = 0; i < nPts; ++i) {
            const double cx = static_cast<double>(cpts[i].x);
            const double cy = static_cast<double>(cpts[i].y);
            const double w  = h[6] * cx + h[7] * cy + h[8];
            if (!std::isfinite(w) || std::abs(w) <= 1e-12) {
                return kInvalidCost;
            }
            const double invW = 1.0 / w;
            const double px = (h[0] * cx + h[1] * cy + h[2]) * invW;
            const double py = (h[3] * cx + h[4] * cy + h[5]) * invW;
            if (!std::isfinite(px) || !std::isfinite(py)) {
                return kInvalidCost;
            }
            const double dx = px - static_cast<double>(ipts[i].x);
            const double dy = py - static_cast<double>(ipts[i].y);
            const double err = std::sqrt(dx * dx + dy * dy);
            if (!std::isfinite(err)) {
                return kInvalidCost;
            }
            kpSum += err;
        }
        const double kp = (nPts > 0) ? (kpSum / static_cast<double>(nPts)) : 999.0;

        double warp = 0.0;
        for (int i = 0; i < 4; ++i) {
            warp += std::sqrt(x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1]);
        }
        warp = kCostWarp * (warp / 4.0);

        const cv::Mat lm = laneMaskRoi(Hm, roi);
        const double iou   = computeIouMasked(pmValid, lm, vdRoi, true);
        const double total = kp + warp + kCostIou * (1.0 - iou);
        return std::isfinite(total) ? total : kInvalidCost;
    };

    const auto tRef = SteadyClock::now();

    cv::Point2f ccArr[4];
    for (int i = 0; i < 4; ++i) {
        ccArr[i] = geo_.cc.at<cv::Point2f>(i);
    }
    std::vector<cv::Point2f> c0(4);
    cv::perspectiveTransform(std::vector<cv::Point2f>(ccArr, ccArr + 4), c0, H0);   // court -> image
    for (const cv::Point2f& pt : c0) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
            outScore        = debug_.iouBefore;
            debug_.refineMs = msSince(tRef);
            return H0.clone();
        }
    }

    auto hOf = [&](const double* x) -> cv::Mat {
        cv::Point2f dstArr[4];
        for (int i = 0; i < 4; ++i) {
            if (!std::isfinite(x[2 * i]) || !std::isfinite(x[2 * i + 1])) {
                return cv::Mat();
            }
            const cv::Point2f& ci = c0[static_cast<std::size_t>(i)];
            const double dx = static_cast<double>(ci.x) + x[2 * i];
            const double dy = static_cast<double>(ci.y) + x[2 * i + 1];
            if (!std::isfinite(dx) || !std::isfinite(dy)) {
                return cv::Mat();
            }
            dstArr[i] = cv::Point2f(static_cast<float>(dx), static_cast<float>(dy));
        }
        return cv::getPerspectiveTransform(ccArr, dstArr);
    };

    std::array<double, 8> best{};
    double                bc = costFn(hOf(best.data()), best.data());
    debug_.costBefore        = static_cast<float>(bc);
    const double steps[2]    = {10.0, 3.0};
    for (const double s : steps) {
        detail::NmResult res = detail::nelderMead8(
            [&](const double* x) { return costFn(hOf(x), x); }, best, s);
        if (std::isfinite(res.f) && res.f < bc) {
            best = res.x;
            bc   = res.f;
        }
    }
    cv::Mat H1 = hOf(best.data());
    if (!isValidHomography3x3(H1)) {
        H1 = H0.clone();
        bc = debug_.costBefore;
    }
    debug_.costAfter = static_cast<float>(bc);
    debug_.refineMs  = msSince(tRef);

    outScore        = iouRoi(pmRoi, laneMaskRoi(H1, roi), vdRoi);
    debug_.iouAfter = static_cast<float>(outScore);
    return H1;
}

} // namespace bv
