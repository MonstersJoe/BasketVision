#pragma once

#include "vision/OrtRuntime.h"
#include "ofPixels.h"
#include "ofRectangle.h"

#include <opencv2/dnn.hpp>

#include <atomic>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace bv {

// Estimates HALPE26 shoe contact points on the analysis thread. Inputs and outputs are in source image pixels.
class FootLocator {
public:
    FootLocator() = default;
    ~FootLocator() = default;

    FootLocator(const FootLocator&) = delete;
    FootLocator& operator=(const FootLocator&) = delete;

    bool load(const std::string& path);
    bool loaded() const noexcept {
        return ort_.isLoaded() || cvFallbackLoaded_.load(std::memory_order_acquire);
    }
    const char* backendName() const noexcept;

    // RGB24 source image and player boxes share the same coordinate frame. Returns one optional foot point per box.
    std::vector<std::optional<glm::vec2>> locate(const ofPixels& rgb,
                                                const std::vector<ofRectangle>& boxes);

private:
    OrtSessionRunner           ort_;
    std::vector<OrtTensorView> ortOutputsScratch_;
    std::vector<float>         batchBlobScratch_;
    cv::dnn::Net               net_;
    cv::Mat                    patchScratch_;
    cv::Mat                    blobScratch_;
    std::vector<cv::Mat>       outputScratch_;
    std::atomic<bool>          cvFallbackLoaded_{false};
    mutable std::mutex         mutex_;
    bool                       warned_ = false;
};

} // namespace bv
