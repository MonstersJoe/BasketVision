#include "SortKalman.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bv {
namespace {

constexpr float  kMinArea   = 1.f;      // state area lower bound (px^2)
constexpr float  kMinAspect = 1e-6f;    // state aspect-ratio lower bound
constexpr double kMaxDt     = 100.0;    // hard cap on single-step extrapolation

constexpr double kQPos      = 1.0;
constexpr double kQVelPos   = 0.01;
constexpr double kQVelScale = 0.0001;
constexpr double kInitPPos  = 10.0;
constexpr double kInitPVel  = 10000.0;

inline bool finite4(float a, float b, float c, float d) {
    return std::isfinite(a) && std::isfinite(b) && std::isfinite(c) && std::isfinite(d);
}

inline void computeMeasurementVars(const SortKalmanParams& params, float s, float r,
                                   double& rPosVar, double& rScaleVar, double& rAspectVar) {
    const float sc = std::max(s, kMinArea);
    const float rc = std::max(r, kMinAspect);
    const float h  = std::sqrt(std::max(sc / rc, 0.f));

    const double sigPos = std::max(params.minPositionSigmaPx, params.positionSigmaRatio * h);
    const double sigS   = std::max(params.minScaleSigma, params.scaleSigmaRatio * sc);
    const double sigR   = std::max(params.minAspectSigma, params.aspectSigmaRatio * rc);

    rPosVar    = sigPos * sigPos;
    rScaleVar  = sigS * sigS;
    rAspectVar = sigR * sigR;
}

} // namespace

void SortKalman::init(float cx, float cy, float s, float r, const SortKalmanParams& params) {
    params_ = params;

    const double initVals[3] = {static_cast<double>(cx), static_cast<double>(cy), static_cast<double>(s)};
    for (int i = 0; i < 3; ++i) {
        post_[i] = Block2D{initVals[i], 0.0, kInitPPos, 0.0, kInitPVel};
        pre_[i]  = post_[i];
    }
    postR_  = static_cast<double>(r);
    preR_   = postR_;
    postPR_ = kInitPPos;
    prePR_  = postPR_;

    lastDt_ = 1.0;
    inited_ = true;
}

void SortKalman::predict(double dtFrames) {
    if (!inited_) return;

    double dt = dtFrames;
    if (!std::isfinite(dt) || dt <= 0.0) dt = 1.0;
    dt = std::min(dt, kMaxDt);
    const double dt2 = dt * dt;

    constexpr double kQVel[3] = {kQVelPos, kQVelPos, kQVelScale};
    for (int i = 0; i < 3; ++i) {
        const Block2D& p = post_[i];
        Block2D& q       = pre_[i];
        q.x   = p.x + dt * p.v;
        q.v   = p.v;
        q.p00 = p.p00 + 2.0 * dt * p.p01 + dt2 * p.p11 + kQPos;
        q.p01 = p.p01 + dt * p.p11;
        q.p11 = p.p11 + kQVel[i];
        post_[i] = q;
    }
    preR_   = postR_;
    prePR_  = postPR_ + kQPos;
    postR_  = preR_;
    postPR_ = prePR_;

    lastDt_ = dt;
}

bool SortKalman::correct(float cx, float cy, float s, float r) {
    if (!inited_) return false;
    if (!finite4(cx, cy, s, r)) return false;
    if (!(s > 0.f) || !(r > 0.f)) return false;

    double rPosVar = 0.0, rScaleVar = 0.0, rAspectVar = 0.0;
    computeMeasurementVars(params_, s, r, rPosVar, rScaleVar, rAspectVar);

    const double z[3]    = {static_cast<double>(cx), static_cast<double>(cy), static_cast<double>(s)};
    const double rVar[3] = {rPosVar, rPosVar, rScaleVar};

    for (int i = 0; i < 3; ++i) {
        const Block2D& pr = pre_[i];
        const double   S  = pr.p00 + rVar[i];
        const double   invS = (std::isfinite(S) && S > 1e-18) ? (1.0 / S) : 0.0;
        const double   k0   = pr.p00 * invS;
        const double   k1   = pr.p01 * invS;
        const double   y    = z[i] - pr.x;

        Block2D& po = post_[i];
        po.x   = pr.x + k0 * y;
        po.v   = pr.v + k1 * y;
        const double oneMinusK0 = 1.0 - k0;
        po.p00 = oneMinusK0 * pr.p00;
        po.p01 = oneMinusK0 * pr.p01;
        po.p11 = pr.p11 - k1 * pr.p01;
    }

    const double sr   = prePR_ + rAspectVar;
    const double invSr = (std::isfinite(sr) && sr > 1e-18) ? (1.0 / sr) : 0.0;
    const double kr   = prePR_ * invSr;
    postR_  = preR_ + kr * (static_cast<double>(r) - preR_);
    postPR_ = (1.0 - kr) * prePR_;

    return stateFinite();
}

double SortKalman::measurementDistanceSq(float cx, float cy, float s, float r) const {
    if (!inited_) return std::numeric_limits<double>::infinity();
    if (!finite4(cx, cy, s, r)) return std::numeric_limits<double>::infinity();
    if (!(s > 0.f) || !(r > 0.f)) return std::numeric_limits<double>::infinity();

    double rPosVar = 0.0, rScaleVar = 0.0, rAspectVar = 0.0;
    computeMeasurementVars(params_, s, r, rPosVar, rScaleVar, rAspectVar);

    const double s0 = pre_[0].p00 + rPosVar;
    const double s1 = pre_[1].p00 + rPosVar;
    const double s2 = pre_[2].p00 + rScaleVar;
    const double s3 = prePR_      + rAspectVar;
    if (!(s0 > 1e-18) || !(s1 > 1e-18) || !(s2 > 1e-18) || !(s3 > 1e-18)) {
        return std::numeric_limits<double>::infinity();
    }

    const double y0 = static_cast<double>(cx) - pre_[0].x;
    const double y1 = static_cast<double>(cy) - pre_[1].x;
    const double y2 = static_cast<double>(s)  - pre_[2].x;
    const double y3 = static_cast<double>(r)  - preR_;

    const double d2 = (y0 * y0) / s0 + (y1 * y1) / s1 + (y2 * y2) / s2 + (y3 * y3) / s3;
    if (!std::isfinite(d2)) return std::numeric_limits<double>::infinity();
    return std::max(d2, 0.0);
}

bool SortKalman::stateFinite() const {
    if (!inited_) return false;
    return std::isfinite(post_[0].x) && std::isfinite(post_[0].v) &&
           std::isfinite(post_[1].x) && std::isfinite(post_[1].v) &&
           std::isfinite(post_[2].x) && std::isfinite(post_[2].v) &&
           std::isfinite(postR_);
}

KalmanBox SortKalman::box() const {
    KalmanBox b;
    if (!stateFinite()) return b;

    const float s = std::max(static_cast<float>(post_[2].x), kMinArea);
    const float r = std::max(static_cast<float>(postR_), kMinAspect);

    float w = std::sqrt(std::max(s * r, 0.f));
    float h = (w > 0.f) ? (s / w) : std::sqrt(std::max(s / r, 0.f));
    if (!std::isfinite(w) || !(w > 1e-3f)) w = 1.f;
    if (!std::isfinite(h) || !(h > 1e-3f)) h = 1.f;

    b.x = static_cast<float>(post_[0].x) - w * 0.5f;
    b.y = static_cast<float>(post_[1].x) - h * 0.5f;
    b.w = w;
    b.h = h;
    return b;
}

float SortKalman::centerX() const {
    return inited_ ? static_cast<float>(post_[0].x) : 0.f;
}

float SortKalman::centerY() const {
    return inited_ ? static_cast<float>(post_[1].x) : 0.f;
}

float SortKalman::area() const {
    return inited_ ? static_cast<float>(post_[2].x) : 0.f;
}

float SortKalman::aspect() const {
    return inited_ ? static_cast<float>(postR_) : 0.f;
}

} // namespace bv
