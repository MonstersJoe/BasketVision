#pragma once

// Detector - OpenCV DNN wrapper for YOLOv8n (ONNX).
//
// Contract (ARCHITECTURE.md §5.3):
//     bool load(const std::string& onnxPath, const DetectorConfig& cfg);
//     std::vector<Detection> detect(const ofPixels& frame);
//     bool isLoaded() const;
//
// Threading model (ARCHITECTURE.md §7):
//   * detect() is called on worker threads; modifies no externally visible state.
//   * **No GL calls allowed**: creates no ofTexture / ofFbo, calls no ofDraw*,
//     reads no window dimensions. Safe to run on threads without a GL context.
//   * cv::dnn::Net::forward() is not thread-safe; detect() serializes forward
//     passes internally via std::mutex. Concurrent worker calls serialize cleanly
//     without corrupting network state.
//
// Failure convention (ARCHITECTURE.md §10): returns false / empty vector, logs
// reason via ofLogError("Detector"), **never throws**.
//
// Dependency direction: vision/ may only depend on core/ (Types.h). Uses only
// OpenCV DNN here with no new external dependencies.

#include "core/Types.h"
#include "vision/OrtRuntime.h"
#include "ofPixels.h"

#include <opencv2/dnn.hpp>

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace bv {

// Detector parameters. Defaults match Python reference (conf 0.25 / NMS 0.45 / 640);
// overridden at runtime by the "detector" section of bin/data/config.json (ARCHITECTURE.md §8).
struct DetectorConfig {
    float conf      = 0.25f;   // Confidence threshold; strictly greater than conf is kept (matches Python)
    float nms       = 0.45f;   // NMS IoU threshold
    int   inputSize = 640;     // Network input side length; yolov8n.onnx expects static 640x640
    int   classId   = 0;       // Retained COCO class ID (0 = person)
    int   maxDetections = 300; // Max boxes returned after NMS (<= 0 means unlimited)
    bool  requireBestClass = false; // When selecting players, other classes (e.g. referee) must score lower
};

class Detector {
public:
    Detector() = default;
    ~Detector() = default;

    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    // Load ONNX model. Returns false on failure (no exceptions); isLoaded() remains false.
    bool load(const std::string& onnxPath, const DetectorConfig& cfg);

    // Single-frame detection; returns image pixel coordinates (un-letterboxed and clamped to [0,w]x[0,h]).
    // frame must be 8-bit: RGB / BGR / RGBA / BGRA / GRAY (oF default is RGB).
    // **Read-only**: modifies neither frame nor internal config.
    std::vector<Detection> detect(const ofPixels& frame);

    // Run detection with the same loaded network using custom class/threshold overrides
    // (e.g., zoomed crop re-scan or referee boxes); input/output are in frame pixel coordinates.
    std::vector<Detection> detectWith(const ofPixels& frame, const DetectorConfig& overrideCfg);

    // Run a single forward pass and decode two class/threshold configurations from the same output tensor.
    bool detectMulti(const ofPixels& frame, const DetectorConfig& cfg1, const DetectorConfig& cfg2,
                     std::vector<Detection>& out1, std::vector<Detection>& out2);

    // Zero-copy sub-rectangle detection in source frame coordinates [x, x+w) x [y, y+h).
    // Returned boxes are in crop-local pixel coordinates [0, w] x [0, h] (matching ofPixels::cropTo + detectWith).
    std::vector<Detection> detectCrop(const ofPixels& frame, int x, int y, int w, int h,
                                      const DetectorConfig& overrideCfg);

    bool isLoaded() const { return loaded_.load(std::memory_order_acquire); }

    const char* backendName() const noexcept;

    DetectorConfig config() const;

private:
    const char* backendNameLocked() const noexcept;
    bool forwardAndDecode(const ofPixels& frame,
                          const DetectorConfig& cfg1, std::vector<Detection>& out1,
                          const DetectorConfig* cfg2, std::vector<Detection>* out2);
    bool forwardAndDecodeRegion(const ofPixels& frame, int rx, int ry, int rw, int rh,
                                const DetectorConfig& cfg1, std::vector<Detection>& out1,
                                const DetectorConfig* cfg2, std::vector<Detection>* out2);
    bool forwardAndDecodeRegionLocked(const ofPixels& frame, int rx, int ry, int rw, int rh,
                                      const DetectorConfig& cfg1, std::vector<Detection>& out1,
                                      const DetectorConfig* cfg2, std::vector<Detection>* out2);

    OrtSessionRunner            ort_;
    std::vector<OrtTensorView>  ortOutputsScratch_;
    cv::dnn::Net                net_;
    DetectorConfig              config_{};
    std::atomic<bool>           loaded_{false};
    std::atomic<bool>           cvFallbackLoaded_{false};
    mutable std::mutex          mutex_;   // Serializes session/net forward and decode scratch
    std::vector<cv::Rect2d>     boxesScratch_;
    std::vector<float>          confidencesScratch_;
    std::vector<int>            keepScratch_;
};

} // namespace bv
