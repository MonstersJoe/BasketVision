#pragma once

// SortKalman.h -- SORT Kalman filter (7-D state, 4-D measurement).
//
// State vector x = [cx, cy, s, r, vcx, vcy, vs]
//   cx, cy : bounding-box center (px)
//   s      : area = w * h (px^2). Area is used instead of w/h because area
//            scales more linearly with camera distance and IoU is more tolerant
//            of area estimation error.
//   r      : aspect ratio = w / h, approximately distance-invariant
//   v*     : per-frame rates of change for the first three (px/frame, px^2/frame, 1/frame)
//
// Measurement z = [cx, cy, s, r]. The caller provides dt (in frames) for the
// transition matrix F, so constant 30fps input gives dt == 1 (numerically
// identical to classic SORT), while dropped frames or variable FPS extrapolate
// proportionally to elapsed time.
//
// Why noise is not constant:
//   Detector jitter is only a few pixels for distant (small) boxes, but tens
//   of pixels for nearby (large) boxes. A fixed R either triggers false gate
//   rejections on large boxes or leaves small boxes unguarded. Therefore R
//   scales adaptively with box size: sigma_pos = max(minPos, kPosRatio * h),
//   sigma_s = max(minScale, kScaleRatio * s), sigma_r = max(minAspect, kAspectRatio * r).
//   This follows the same principle as DeepSORT's std_weight_position = 1/20.
//
// Why kPosRatio is 0.10 instead of DeepSORT's 0.05:
//   R models **innovation** variance, not just detector jitter. Kalman
//   innovation also includes constant-velocity model error -- players
//   routinely accelerate by 2-3 px within a single frame, and errors grow
//   larger across missed frames. Using sigma_pos = h/20 (4 px for an 80 px
//   player) with chi2(4, 0.95) = 9.4877 would reject normal accelerations as
//   outliers and repeatedly drop tracks; sigma_pos = h/10 leaves enough margin.
//   Test K-02 specifically verifies this calibration: a 15 px normal deviation
//   must pass the gate, while a 200 px jump must be rejected.
//
// Depends only on STL (**no oF / GL / OpenCV**), enabling headless unit tests.

namespace bv {

// Pixel-coordinate bounding box (x, y, w, h). Intentionally avoids ofRectangle to keep this layer independently testable.
struct KalmanBox {
    float x = 0.f;
    float y = 0.f;
    float w = 0.f;
    float h = 0.f;
};

struct SortKalmanParams {
    float positionSigmaRatio = 0.10f;   // sigma_pos / h
    float scaleSigmaRatio    = 0.10f;   // sigma_s / s
    float aspectSigmaRatio   = 0.10f;   // sigma_r / r
    float minPositionSigmaPx = 0.5f;    // lower bound so tiny boxes do not collapse the gate to 0
    float minScaleSigma      = 1.0f;
    float minAspectSigma     = 1e-3f;
};

class SortKalman {
public:
    // Initializes filter from a single detection (zero velocity; large initial covariance for fast convergence over the first few frames)
    void init(float cx, float cy, float s, float r, const SortKalmanParams& params = {});

    // dtFrames: frames elapsed since the last predict/update (1.0 = one nominal frame). Non-positive values are clamped to 1.
    void predict(double dtFrames);

    // Corrects state with a measurement. Returns false without modifying state if measurement is invalid (non-finite / s <= 0 / r <= 0).
    bool correct(float cx, float cy, float s, float r);

    // Squared Mahalanobis distance of a measurement against the current prior (4 DoF).
    // Typical gate is chi2(4, 0.95) = 9.4877. Returns +inf if prior is degenerate (caller rejects).
    double measurementDistanceSq(float cx, float cy, float s, float r) const;

    // Checks whether all state entries are finite (tracker uses this to reset the filter from the last good box)
    bool stateFinite() const;

    // Converts state -> pixel box. Clamps degenerate s / r to numerical lower bounds; never returns negative width/height.
    KalmanBox box() const;

    float centerX() const;
    float centerY() const;
    float area() const;
    float aspect() const;
    double lastDtFrames() const { return lastDt_; }

    bool isInitialized() const { return inited_; }

private:
    // Exact block-diagonal decomposition of 7D SORT Kalman filter:
    // F, H, Q, R, and P0 decouple [cx,vcx], [cy,vcy], [s,vs] (three 2x2 symmetric blocks)
    // and [r] (one 1x1 scalar block), with all cross-block covariances identically zero.
    struct Block2D {
        double x = 0.0, v = 0.0;
        double p00 = 0.0, p01 = 0.0, p11 = 0.0;
    };

    Block2D          pre_[3]{};
    Block2D          post_[3]{};
    double           preR_    = 0.0;
    double           postR_   = 0.0;
    double           prePR_   = 0.0;
    double           postPR_  = 0.0;
    SortKalmanParams params_{};
    double           lastDt_  = 1.0;
    bool             inited_  = false;
};

} // namespace bv
