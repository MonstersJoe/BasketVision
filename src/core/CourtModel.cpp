#include "CourtModel.h"

#include "ofLog.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <sstream>

namespace bv {
namespace {

// Area threshold for treating three points as near-collinear (signed area = 2x triangle area).
constexpr double kAreaEpsCourt = 1.0e-3;   // m^2
constexpr double kAreaEpsImage = 1.0e-1;   // px^2

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// Log the uncalibrated warning at most once. Const getters stay read-only by using a
// function-local atomic flag instead of a mutable member, avoiding data races across threads.
void warnUncalibratedOnce(const char* fn) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        ofLogError("CourtModel") << fn << "() called before a successful setControlPoints() -- returning NaN "
                                                    "(check isCalibrated() first)";
    }
}

// Transform a point using a 3x3 row-major matrix (normalized by w).
// Rejects w <= 1e-12 (points on or behind the camera plane) or non-finite values.
bool applyH(const double h[9], double x, double y, double& ox, double& oy) {
    const double w = h[6] * x + h[7] * y + h[8];
    if (!std::isfinite(w) || w <= 1.0e-12) return false;
    ox = (h[0] * x + h[1] * y + h[2]) / w;
    oy = (h[3] * x + h[4] * y + h[5]) / w;
    return std::isfinite(ox) && std::isfinite(oy);
}

// Homographies are defined up to non-zero scale; normalize sign so a canonical
// in-front-of-camera reference point (court center when spec is loaded, else fallback)
// evaluates with w > 0, keeping behind-camera rejection (w <= 1e-12) consistent.
void normalizeHomographySign(double h[9], bool specLoaded, const CourtSpec& spec,
                             double fallbackX, double fallbackY) {
    double refX = fallbackX;
    double refY = fallbackY;
    if (specLoaded && std::isfinite(spec.length) && spec.length > 0.f &&
        std::isfinite(spec.width) && spec.width > 0.f) {
        refX = static_cast<double>(spec.length) * 0.5;
        refY = static_cast<double>(spec.width) * 0.5;
    }
    double w = h[6] * refX + h[7] * refY + h[8];
    if (!std::isfinite(w) || std::fabs(w) <= 1.0e-12) {
        w = h[6] * fallbackX + h[7] * fallbackY + h[8];
    }
    if (std::isfinite(w) && w < 0.0) {
        for (int i = 0; i < 9; ++i) h[i] = -h[i];
    }
}

bool matToArray(const cv::Mat& m, double out[9]) {
    if (m.rows != 3 || m.cols != 3 || m.empty()) return false;
    cv::Mat d;
    m.convertTo(d, CV_64F);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double v = d.at<double>(r, c);
            if (!std::isfinite(v)) return false;
            out[r * 3 + c] = v;
        }
    }
    return true;
}

// Twice the signed triangle area: >0 counter-clockwise, <0 clockwise, ~=0 collinear.
double signedArea2(const glm::vec2& a, const glm::vec2& b, const glm::vec2& c) {
    return static_cast<double>(b.x - a.x) * static_cast<double>(c.y - a.y)
         - static_cast<double>(b.y - a.y) * static_cast<double>(c.x - a.x);
}

} // namespace

bool CourtModel::loadSpec(const std::string& jsonPath) {
    CourtSpec s;
    if (!s.loadFromJson(jsonPath)) {
        ofLogError("CourtModel") << "loadSpec failed: " << jsonPath;
        return false;
    }
    return setSpec(s);
}

bool CourtModel::setSpec(const CourtSpec& spec) {
    if (!spec.isUsable()) {
        ofLogError("CourtModel") << "setSpec failed: " << spec.validationError();
        return false;
    }
    spec_       = spec;
    specLoaded_ = true;
    if (calibrated_) {
        const double cx = static_cast<double>(spec_.length) * 0.5;
        const double cy = static_cast<double>(spec_.width) * 0.5;
        const double w = H_[6] * cx + H_[7] * cy + H_[8];
        if (std::isfinite(w) && w < -1.0e-12) {
            for (int i = 0; i < 9; ++i) {
                H_[i]    = -H_[i];
                Hinv_[i] = -Hinv_[i];
            }
        }
    }
    buildGeometry();
    // Note: H depends only on control points, not on spec, so keep existing calibration.
    return true;
}

void CourtModel::copyCalibrationFrom(const CourtModel& other) {
    calibrated_ = other.calibrated_;
    std::copy(other.H_, other.H_ + 9, H_);
    std::copy(other.Hinv_, other.Hinv_ + 9, Hinv_);
    looRms_ = other.looRms_;
}

bool CourtModel::setControlPoints(const std::vector<CourtPoint>& pts) {
    // Fail-closed on error: reset to uncalibrated so no stale H can be misused.
    calibrated_ = false;
    looRms_     = -1.f;

    const std::size_t n = pts.size();
    if (n < 4) {
        ofLogError("CourtModel") << "setControlPoints: need at least 4 point pairs, got " << n;
        return false;
    }

    for (std::size_t i = 0; i < n; ++i) {
        const auto& p = pts[i];
        if (!std::isfinite(p.m.x) || !std::isfinite(p.m.y) ||
            !std::isfinite(p.px.x) || !std::isfinite(p.px.y)) {
            ofLogError("CourtModel") << "setControlPoints: non-finite coordinate at point #" << i;
            return false;
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = i + 1; k < n; ++k) {
            const float dm = glm::length(pts[i].m - pts[k].m);
            const float dp = glm::length(pts[i].px - pts[k].px);
            if (dm < 1.0e-3f || dp < 1.0e-2f) {
                ofLogError("CourtModel") << "setControlPoints: duplicate control points #" << i << " and #" << k
                                         << " (dm=" << dm << " m, dpx=" << dp << " px)";
                return false;
            }
        }
    }

    if (specLoaded_) {
        constexpr float kPad = 1.0f;
        for (std::size_t i = 0; i < n; ++i) {
            const glm::vec2 m = pts[i].m;
            if (m.x < -kPad || m.x > spec_.length + kPad || m.y < -kPad || m.y > spec_.width + kPad) {
                ofLogError("CourtModel") << "setControlPoints: point #" << i << " at (" << m.x << ", " << m.y
                                         << ") m lies outside the court [0," << spec_.length << "] x [0," << spec_.width
                                         << "] m -- wrong units (cm/m) or wrong spec?";
                return false;
            }
        }
    }

    // A homography preserves orientation globally (or flips all triples together):
    // for any triple, the sign match between court and image signed areas must agree.
    // Mixing CW and CCW order yields both matching and flipped triples -> reject.
    int         nSame = 0, nFlip = 0, nDegenerate = 0;
    std::string firstFlip;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = i + 1; k < n; ++k) {
            for (std::size_t l = k + 1; l < n; ++l) {
                const double am = signedArea2(pts[i].m, pts[k].m, pts[l].m);
                const double ap = signedArea2(pts[i].px, pts[k].px, pts[l].px);
                if (std::fabs(am) < kAreaEpsCourt || std::fabs(ap) < kAreaEpsImage) {
                    ++nDegenerate;
                    continue;
                }
                if ((am > 0.0) == (ap > 0.0)) {
                    ++nSame;
                } else {
                    ++nFlip;
                    if (firstFlip.empty()) {
                        std::ostringstream os;
                        os << "#" << i << " (" << pts[i].m.x << ", " << pts[i].m.y << ")->(" << pts[i].px.x << ", "
                           << pts[i].px.y << ") px, #" << k << " (" << pts[k].m.x << ", " << pts[k].m.y << ")->("
                           << pts[k].px.x << ", " << pts[k].px.y << ") px, #" << l << " (" << pts[l].m.x << ", "
                           << pts[l].m.y << ")->(" << pts[l].px.x << ", " << pts[l].px.y << ") px";
                        firstFlip = os.str();
                    }
                }
            }
        }
    }
    if (nSame > 0 && nFlip > 0) {
        ofLogError("CourtModel") << "setControlPoints: inconsistent point order -- " << nSame
                                 << " triples keep orientation but " << nFlip
                                 << " flip it (clockwise/counter-clockwise mixed, or point pairs mismatched). "
                                 << "First flipped triple: " << firstFlip;
        return false;
    }
    if (nSame + nFlip == 0) {
        ofLogError("CourtModel") << "setControlPoints: every triple is (near-)collinear -- cannot solve a homography";
        return false;
    }
    if (nDegenerate > 0) {
        ofLogNotice("CourtModel") << "setControlPoints: " << nDegenerate
                                  << " near-collinear triple(s) ignored by the order check";
    }

    // 4) Solve H: court(m) -> image(px)
    std::vector<cv::Point2d> src, dst;
    src.reserve(n);
    dst.reserve(n);
    for (const auto& p : pts) {
        src.emplace_back(static_cast<double>(p.m.x), static_cast<double>(p.m.y));
        dst.emplace_back(static_cast<double>(p.px.x), static_cast<double>(p.px.y));
    }

    cv::Mat H, Hinv;
    try {
        H = cv::findHomography(src, dst, 0);
    } catch (const cv::Exception& e) {
        ofLogError("CourtModel") << "findHomography threw: " << e.what();
        return false;
    }
    if (H.empty() || H.rows != 3 || H.cols != 3) {
        ofLogError("CourtModel") << "findHomography returned an empty matrix (degenerate point set)";
        return false;
    }

    double h[9]{};
    double hi[9]{};
    if (!matToArray(H, h)) {
        ofLogError("CourtModel") << "H contains non-finite values";
        return false;
    }

    double meanMx = 0.0;
    double meanMy = 0.0;
    for (const auto& p : pts) {
        meanMx += static_cast<double>(p.m.x);
        meanMy += static_cast<double>(p.m.y);
    }
    meanMx /= static_cast<double>(n);
    meanMy /= static_cast<double>(n);
    normalizeHomographySign(h, specLoaded_, spec_, meanMx, meanMy);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            H.at<double>(r, c) = h[r * 3 + c];
        }
    }

    // Invert H: try LU first, fall back to SVD whenever det == 0 or non-finite.
    double det = 0.0;
    try {
        det = cv::invert(H, Hinv, cv::DECOMP_LU);
    } catch (const cv::Exception& e) {
        ofLogNotice("CourtModel") << "invert(LU) threw: " << e.what();
        det = 0.0;
        Hinv.release();
    }
    if (det == 0.0 || !std::isfinite(det) || Hinv.empty() || !matToArray(Hinv, hi)) {
        double svdDet = 0.0;
        try {
            svdDet = cv::invert(H, Hinv, cv::DECOMP_SVD);
        } catch (const cv::Exception& e) {
            ofLogError("CourtModel") << "invert(SVD) threw: " << e.what();
            return false;
        }
        if (svdDet == 0.0 || !std::isfinite(svdDet) || Hinv.empty() || !matToArray(Hinv, hi)) {
            ofLogError("CourtModel") << "H is singular (not invertible)";
            return false;
        }
    }

    // Inverse sanity check: H * H^-1 must be close to identity; otherwise numerically singular.
    {
        double maxOff = 0.0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                double s = 0.0;
                for (int k = 0; k < 3; ++k) s += h[r * 3 + k] * hi[k * 3 + c];
                const double target = (r == c) ? 1.0 : 0.0;
                maxOff = std::max(maxOff, std::fabs(s - target));
            }
        }
        if (!(maxOff < 1.0e-6)) {
            ofLogError("CourtModel") << "H * H^-1 deviates from identity by " << maxOff << " -- refuse to calibrate";
            return false;
        }
    }

    double maxResidPx = 0.0;
    double sumResidPx = 0.0;
    for (const auto& p : pts) {
        double u = 0.0, v = 0.0;
        if (!applyH(h, p.m.x, p.m.y, u, v)) {
            ofLogError("CourtModel") << "control point (" << p.m.x << ", " << p.m.y << ") m maps to infinity";
            return false;
        }
        const double d = std::hypot(u - static_cast<double>(p.px.x), v - static_cast<double>(p.px.y));
        maxResidPx = std::max(maxResidPx, d);
        sumResidPx += d;
    }

    float looRms = -1.f;
    if (n >= 5) {
        double sumSq = 0.0;
        bool   failed = false;
        for (std::size_t i = 0; i < n && !failed; ++i) {
            std::vector<cv::Point2d> s2, d2;   // image -> court
            s2.reserve(n - 1);
            d2.reserve(n - 1);
            for (std::size_t k = 0; k < n; ++k) {
                if (k == i) continue;
                s2.emplace_back(static_cast<double>(pts[k].px.x), static_cast<double>(pts[k].px.y));
                d2.emplace_back(static_cast<double>(pts[k].m.x), static_cast<double>(pts[k].m.y));
            }
            cv::Mat G;
            try {
                G = cv::findHomography(s2, d2, 0);
            } catch (const cv::Exception& e) {
                ofLogWarning("CourtModel") << "LOO fold #" << i << " threw: " << e.what();
                failed = true;
                break;
            }
            double g[9]{};
            if (G.empty() || !matToArray(G, g)) {
                ofLogWarning("CourtModel") << "LOO fold #" << i << " is degenerate (homography not solvable)";
                failed = true;
                break;
            }
            double meanPx = 0.0, meanPy = 0.0;
            for (const auto& sp : s2) {
                meanPx += sp.x;
                meanPy += sp.y;
            }
            meanPx /= static_cast<double>(s2.size());
            meanPy /= static_cast<double>(s2.size());
            const double wFold = g[6] * meanPx + g[7] * meanPy + g[8];
            if (std::isfinite(wFold) && wFold < 0.0) {
                for (double& gv : g) gv = -gv;
            }
            double cx = 0.0, cy = 0.0;
            if (!applyH(g, pts[i].px.x, pts[i].px.y, cx, cy)) {
                ofLogWarning("CourtModel") << "LOO fold #" << i << " maps the held-out pixel to infinity";
                failed = true;
                break;
            }
            const double ex = cx - static_cast<double>(pts[i].m.x);
            const double ey = cy - static_cast<double>(pts[i].m.y);
            sumSq += ex * ex + ey * ey;
        }
        if (failed) {
            ofLogWarning("CourtModel") << "leave-one-out could not be evaluated, reprojectionErrorMeters() = -1 (unknown)";
        } else {
            looRms = static_cast<float>(std::sqrt(sumSq / static_cast<double>(n)));
        }
    } else {
        ofLogNotice("CourtModel") << "only " << n
                                  << " control points: leave-one-out is not determined (needs >= 5), "
                                     "reprojectionErrorMeters() = -1 (unknown)";
    }

    std::copy(h, h + 9, H_);
    std::copy(hi, hi + 9, Hinv_);
    calibrated_ = true;
    looRms_     = looRms;

    {
        std::ostringstream os;
        os << "calibrated with " << n << " point pairs; max fit residual " << maxResidPx << " px (mean "
           << (sumResidPx / static_cast<double>(n)) << " px); LOO RMS ";
        if (looRms >= 0.f) os << looRms << " m";
        else os << "n/a (<5 points)";
        ofLogNotice("CourtModel") << os.str();
    }
    if (maxResidPx > 50.0) {
        ofLogWarning("CourtModel") << "max fit residual is " << maxResidPx
                                   << " px -- at least one control point is probably misplaced";
    }
    return true;
}

bool CourtModel::setCourtToImage(const double hIn[9]) {
    if (hIn == nullptr) return false;
    double h[9]{};
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(hIn[i])) {
            ofLogError("CourtModel") << "setCourtToImage: non-finite entry at index " << i;
            return false;
        }
        h[i] = hIn[i];
    }
    normalizeHomographySign(h, specLoaded_, spec_, 0.0, 0.0);
    const double n0 = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    const double n1 = std::sqrt(h[3] * h[3] + h[4] * h[4] + h[5] * h[5]);
    const double n2 = std::sqrt(h[6] * h[6] + h[7] * h[7] + h[8] * h[8]);
    const double rowScale = n0 * n1 * n2;
    const double c00 = h[4] * h[8] - h[5] * h[7];
    const double c01 = h[5] * h[6] - h[3] * h[8];
    const double c02 = h[3] * h[7] - h[4] * h[6];
    const double det = h[0] * c00 + h[1] * c01 + h[2] * c02;
    if (!std::isfinite(det) || !std::isfinite(rowScale) || rowScale == 0.0 ||
        !(std::fabs(det) > 1.0e-12 * rowScale)) {
        ofLogError("CourtModel") << "setCourtToImage: matrix is singular";
        return false;
    }
    const double invDet = 1.0 / det;
    const double hi[9] = {
        c00 * invDet,
        (h[2] * h[7] - h[1] * h[8]) * invDet,
        (h[1] * h[5] - h[2] * h[4]) * invDet,
        c01 * invDet,
        (h[0] * h[8] - h[2] * h[6]) * invDet,
        (h[2] * h[3] - h[0] * h[5]) * invDet,
        c02 * invDet,
        (h[1] * h[6] - h[0] * h[7]) * invDet,
        (h[0] * h[4] - h[1] * h[3]) * invDet
    };
    for (double v : hi) {
        if (!std::isfinite(v)) {
            ofLogError("CourtModel") << "setCourtToImage: inverse contains non-finite values";
            return false;
        }
    }
    double maxOff = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double s = h[r * 3 + 0] * hi[0 * 3 + c] +
                             h[r * 3 + 1] * hi[1 * 3 + c] +
                             h[r * 3 + 2] * hi[2 * 3 + c];
            maxOff = std::max(maxOff, std::fabs(s - (r == c ? 1.0 : 0.0)));
        }
    }
    if (!(maxOff < 1.0e-6)) {
        ofLogError("CourtModel") << "setCourtToImage: H * H^-1 deviates from identity by " << maxOff;
        return false;
    }
    std::copy(h, h + 9, H_);
    std::copy(hi, hi + 9, Hinv_);
    looRms_     = -1.f;
    calibrated_ = true;
    return true;
}

bool CourtModel::isCalibrated() const {
    return calibrated_;
}

glm::vec2 CourtModel::imageToCourt(const glm::vec2& px) const {
    if (!calibrated_) {
        warnUncalibratedOnce("imageToCourt");
        return {kNaN, kNaN};
    }
    double x = 0.0, y = 0.0;
    if (!applyH(Hinv_, static_cast<double>(px.x), static_cast<double>(px.y), x, y)) return {kNaN, kNaN};
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    if (!std::isfinite(fx) || !std::isfinite(fy)) return {kNaN, kNaN};
    return {fx, fy};
}

glm::vec2 CourtModel::courtToImage(const glm::vec2& m) const {
    if (!calibrated_) {
        warnUncalibratedOnce("courtToImage");
        return {kNaN, kNaN};
    }
    double x = 0.0, y = 0.0;
    if (!applyH(H_, static_cast<double>(m.x), static_cast<double>(m.y), x, y)) return {kNaN, kNaN};
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    if (!std::isfinite(fx) || !std::isfinite(fy)) return {kNaN, kNaN};
    return {fx, fy};
}

float CourtModel::reprojectionErrorMeters() const {
    return looRms_;
}

const CourtSpec& CourtModel::spec() const {
    return spec_;
}

void CourtModel::buildGeometry() {
    if (!specLoaded_) {
        ofLogError("CourtModel") << "buildGeometry() called before loadSpec() -- lines() stays empty";
        lines_.clear();
        return;
    }
    buildCourtLines(spec_, lines_);
    ofLogNotice("CourtModel") << "court geometry: " << lines_.size() << " polylines built from spec \"" << spec_.name << "\"";
}

const std::vector<ofPolyline>& CourtModel::lines() const {
    return lines_;
}

} // namespace bv
