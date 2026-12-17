#pragma once

// CourtCalibrator - Automatic single-frame image -> court (m) calibration (homography).
//
// Line-by-line C++ port of tools/calib_seq5.py (which is the authoritative reference).
// Mapping:
//     Python                 C++
//     court_vertices()   ->  Geo::vertices          (33 court points; order must match)
//     lane_quads()       ->  Geo::laneQuads         (two key/paint quads)
//     prep()             ->  prep()                 (letterbox 896x512 + normalization)
//     CourtKP.run()      ->  runKeypoints()         (dnn forward + heatmap argmax decode)
//     People.boxes()     ->  bv::Detector           (reuses existing YOLOv8n wrapper)
//     paint_mask()       ->  paintMask()
//     lane_mask_full()   ->  laneMaskFull()
//     lane_mask_roi()    ->  laneMaskRoi()
//     iou_roi()          ->  iouRoi()
//     refine()           ->  refine() + nelderMead8() (in-house, no external deps)
//     calibrate()        ->  calibrate()
//
// Threading model (consistent with Detector):
//   * calibrate() is called from worker threads; **no GL calls allowed** - this
//     class creates no ofTexture/ofFbo, calls no ofDraw*, reads no window size,
//     and runs without a GL context.
//   * cv::dnn::Net setInput/forward is not thread-safe; serialized internally via std::mutex.
//
// Error convention: all failures return ok=false (or empty result) without throwing;
// reasons are logged via ofLogError("CourtCalibrator").
//
// Dependency direction: vision/ uses only core/Types.h (ofPixels / Detection) + OpenCV,
// introducing no new dependencies.

#include "Detector.h"

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bv {

namespace detail {

// Python round() uses round-half-to-even; std::nearbyint under default FE_TONEAREST matches it.
// Guard non-finite values and clamp to [-1e6, 1e6] before narrowing to int to avoid UB.
inline int pyRound(double v) {
    if (!std::isfinite(v)) return 0;
    const double clamped = std::clamp(v, -1.0e6, 1.0e6);
    return static_cast<int>(std::nearbyint(clamped));
}

// Return true iff m is a 3x3 CV_64F matrix with all 9 entries finite.
bool allFinite3x3(const cv::Mat& m);

// Safely invert a 3x3 CV_64F homography via DECOMP_LU (requiring |det| > 1e-12),
// falling back to DECOMP_SVD only if non-singular. Returns false on singular/non-finite matrices.
bool invertHomography3x3(const cv::Mat& src, cv::Mat& dst);

struct NmResult {
    std::array<double, 8> x{};
    double                f     = 0.0;
    int                   iters = 0;
};

// 8D Nelder-Mead optimizer with total-ordering handling of non-finite objective values.
NmResult nelderMead8(const std::function<double(const double*)>& f,
                     const std::array<double, 8>& x0, double step);

} // namespace detail

// Calibration result. See below for H direction (note: inverse of Python's H).
struct CalibResult {
    bool  ok = false;

    // 3x3 CV_64F, direction = image(px) -> court(m), in meters.
    //
    // !! In the Python reference, H is in the opposite direction (court -> image,
    //    because cv2.findHomography(cpts, ipts) passes court coordinates as src).
    //    This class exposes image->court per the interface contract; retrieve the
    //    Python-direction matrix via debug().HcourtToImage / courtToImage().
    cv::Mat H;

    std::string mode;        // "iou" (paint segmented, IoU-refined) | "line" (keypoint fallback)
    float       score = 0.f; // mode=="iou": refined lane IoU; mode=="line": keypoint RMS (px)
    int         keypoints = 0;  // Final accepted keypoints (Python len(ipts), though threshold may be < 0.60)
    int         inliers   = 0;  // RANSAC inlier count (Python mask.sum())
    float       kpRmsPx   = 0.f;// Pre-refinement keypoint RMS over RANSAC inliers (px, Python kp_rms)

    // Adaptive visibility threshold (0.60 can be too strict on low-angle / partial-court shots)
    // Tries 0.60 -> 0.50 -> 0.45 -> 0.40 -> 0.35 in order, adopting the first rung with >= 6
    // points; when 0.60 suffices, results match the Python reference bitwise/exactly.
    float visThreshold  = 0.0f;   // Actual threshold used
    bool  lowConfidence = false;  // visThreshold < 0.5: downstream (UI) should flag "low-confidence
                                  // calibration", while still returning and using the result
};

// Intermediate quantities for self-test/diagnostics only (not part of public contract);
// overwritten on each calibrate() call.
struct CalibDebug {
    bool     paintable   = false; // Whether the paint/lane was segmented (Python paintable)
    bool     detectorOk  = false; // Whether person detector loaded (player exclusion skipped on failure)
    int      peopleBoxes = 0;     // Number of person boxes (Python len(pboxes))
    cv::Rect roi;                 // Candidate paint bounding box (valid when paintable)
    int      keypointsRaw = 0;    // Same as CalibResult::keypoints (at the active threshold)
    int      keypointsAt060 = 0;  // Point count at fixed 0.60 threshold (== Python len(ipts))
    int      inliers      = 0;

    float kpMeanBeforePx = 0.f;   // Mean reprojection error over all keypoints (before refinement)
    float kpMeanAfterPx  = 0.f;   // Same (after refinement)
    float kpRmsBeforePx  = 0.f;   // Pre-refinement RMS over RANSAC inliers (== CalibResult::kpRmsPx)
    float kpRmsAfterPx   = 0.f;   // Post-refinement RMS over the same RANSAC inlier subset
    float iouBefore      = 0.f;   // H0 IoU over ROI (meaningful only when paintable)
    float iouAfter       = 0.f;
    float costBefore     = 0.f;   // Initial cost in refine()
    float costAfter      = 0.f;   // Best cost in refine() (<= costBefore)

    double keypointMs = 0.0;      // Keypoint inference + decoding
    double detectMs   = 0.0;      // Player detection
    double segmentMs  = 0.0;      // Paint segmentation
    double refineMs   = 0.0;      // Nelder-Mead refinement
    double totalMs    = 0.0;      // Entire calibrate() call

    cv::Mat H0;                   // Unrefined RANSAC homography (image -> court)
    cv::Mat HcourtToImage;        // Refined court -> image homography (== Python H)

    std::vector<cv::Point2f> imagePts;   // Retained keypoints (px)
    std::vector<cv::Point2f> courtPts;   // Corresponding court coordinates (m)

    void clear();
};

class CourtCalibrator {
public:
    CourtCalibrator() = default;
    ~CourtCalibrator() = default;

    CourtCalibrator(const CourtCalibrator&) = delete;
    CourtCalibrator& operator=(const CourtCalibrator&) = delete;

    // Load keypoint model (court_keypoints.onnx) and court dimensions (courts/*.json).
    //
    // Field mapping in courtJsonPath follows FIBA/NBA conventions:
    //     length -> L, width -> WD, paintWidth -> paint_w, paintDepth -> ft_line,
    //     cornerThreeDist -> base_off, rimToBaseline -> basket,
    //     centerCircleRadius -> ft_r
    // Three additional constants (base_key / tp_corner_x / tp_center_x) are absent
    // from JSON and default to Python reference values 4.24 / 8.35 / 8.84 (overridable
    // if matching keys are provided).
    //
    // Person detector (yolov8n.onnx) search order: $BV_PERSON_ONNX -> same directory as
    // keypoint model -> ofToDataPath("models/yolov8n.onnx"). Not finding it is non-fatal;
    // player exclusion is simply skipped.
    //
    // Returns false only if loading the keypoint model fails (never throws).
    bool load(const std::string& keypointOnnxPath, const std::string& courtJsonPath);

    // Single-frame calibration. frame must be 8-bit (RGB / BGR / RGBA / BGRA / GRAY;
    // oF default is RGB). Read-only; frame is not modified. Thread-safe (serialized by mutex_).
    // Returns H in meters/pixel units (image px -> court m).
    CalibResult calibrate(const ofPixels& frame);

    bool isLoaded() const { return loaded_.load(std::memory_order_acquire); }
    bool detectorLoaded() const { return detectorOk_.load(std::memory_order_acquire); }
    const char* backendName() const noexcept;

    // Thread-safe snapshot copy of diagnostics from the latest calibrate() call.
    CalibDebug debug() const;

    // Thread-safe snapshot copy of Python-direction H (court m -> image px), for line overlay rendering.
    cv::Mat courtToImage() const;

    // Court coordinates (m) of the 33 keypoints (ordered to match model output channels).
    const std::vector<cv::Point2f>& courtVertices() const { return geo_.vertices; }

private:
    // Court geometry (Python module-level constants L/WD/G/PL/PR/CC).
    struct Geo {
        double L          = 28.65;   // Court length (m)
        double WD         = 15.24;   // Court width (m)
        double paintW     = 4.88;    // Paint width (m)
        double ftLine     = 5.79;    // Free-throw line to baseline (m)
        double baseOff    = 0.91;    // Corner 3-point line to sideline (m)
        double baseKey    = 4.24;    // Baseline "key" tick mark x (m)
        double basket     = 1.60;    // Rim center to baseline (m)
        double ftR        = 1.83;    // Free-throw circle radius (m; unused in vertex table, kept for downstream)
        double tpCornerX  = 8.35;    // x where straight corner-3 line ends (m)
        double tpCenterX  = 8.84;    // x of top-of-arc 3-point circle center (m)
        double PL         = 5.18;    // (WD - paintW) / 2
        double PR         = 10.06;   // WD - PL

        std::vector<cv::Point2f>              vertices;   // 33 keypoints
        std::vector<std::vector<cv::Point2f>> laneQuads;  // 2 quads (left/right paint)
        cv::Mat                               cc;         // 4x2 CV_32F court corners
    };

    void buildGeo();
    bool loadCourtJson(const std::string& path);
    bool loadDetector(const std::string& keypointOnnxPath);

    // 33-channel observations for one frame: single forward pass allows changing thresholds freely.
    struct KpObs {
        float prob   = 0.f;   // sigmoid(visibility)
        float x      = 0.f;   // Un-letterboxed image pixel coordinate
        float y      = 0.f;
        bool  inside = false; // 0 <= x < fw && 0 <= y < fh
    };

    const char* backendNameLocked() const noexcept;
    bool inferKeypointsLocked(const cv::Mat& bgr, std::vector<KpObs>& obs);
    void selectKeypoints(const std::vector<KpObs>& obs, float visThreshold,
                         std::vector<cv::Point2f>& ipts,
                         std::vector<cv::Point2f>& cpts) const;
    static int countKeypoints(const std::vector<KpObs>& obs, float visThreshold);

    struct PaintOut {
        cv::Mat  blob;        // Paint mask (0/1)
        cv::Mat  valid;       // Valid pixels (1 - player exclusion mask)
        bool     paintable = false;
        cv::Rect roi;         // Empty if none
    };

    PaintOut   paintMask(const cv::Mat& bgr, const std::vector<cv::Rect2f>& people,
                         const cv::Mat* hint);
    cv::Mat    laneMaskFull(const cv::Mat& H, int fw, int fh) const;
    // Non-const: reuses bufLane_ internally to avoid allocating megabytes per cost evaluation
    cv::Mat    laneMaskRoi(const cv::Mat& H, const cv::Rect& roi);
    static double iouRoi(const cv::Mat& pmRoi, const cv::Mat& lmRoi, const cv::Mat& validRoi);
    static double meanReprojErr(const std::vector<cv::Point2f>& cpts,
                                const std::vector<cv::Point2f>& ipts, const cv::Mat& H);
    static double inlierReprojRms(const std::vector<cv::Point2f>& cpts,
                                  const std::vector<cv::Point2f>& ipts,
                                  const cv::Mat& mask, const cv::Mat& H);
    // Jointly optimize keypoint reprojection error and paint IoU via 8D Nelder-Mead.
    cv::Mat refineHomographyWithPaint(const cv::Mat& H0, const PaintOut& po,
                                      const std::vector<cv::Point2f>& cpts,
                                      const std::vector<cv::Point2f>& ipts,
                                      double& outScore);

    // Python round() uses round-half-to-even; std::nearbyint under default FE_TONEAREST matches it.
    static int pyRound(double v) { return detail::pyRound(v); }

    Geo                        geo_{};
    OrtSessionRunner           ort_;
    std::vector<OrtTensorView> ortOutputsScratch_;
    cv::dnn::Net               net_;
    std::unique_ptr<Detector>  detector_;   // yolov8n; null if load failed (skips player exclusion)
    std::atomic<bool>          loaded_{false};
    std::atomic<bool>          detectorOk_{false};
    std::atomic<bool>          cvFallbackLoaded_{false};
    mutable std::mutex         mutex_;      // Serializes load/inferKeypoints/calibrate/debug access
    CalibDebug   debug_{};

    // Pre-allocated lane mask buffer for ROI IoU evaluation (avoids heap allocations in Nelder-Mead)
    cv::Mat bufLane_;

    static constexpr int kNumKp = 33;
};

} // namespace bv
