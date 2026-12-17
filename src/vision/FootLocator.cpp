#include "vision/FootLocator.h"

#include "core/PathUtil.h"
#include "core/Types.h"
#include "ofFileUtils.h"
#include "ofLog.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bv {
namespace {

constexpr int kWidth = 192;
constexpr int kHeight = 256;
constexpr int kHalpeKeypoints = 26;
constexpr int kSplitRatio = 2;
constexpr float kCropPadding = 1.25f;
constexpr float kMinScore = 0.32f;
constexpr float kSoleOffset = 0.015f;

struct InputCrop {
    glm::vec2 center{0.f};
    glm::vec2 size{0.f};
};

struct Joint {
    glm::vec2 px;
    float score;
};

struct NormLuts {
    std::array<float, 256> r{};
    std::array<float, 256> g{};
    std::array<float, 256> b{};

    NormLuts() {
        constexpr float kMeanR = 123.675f, kMeanG = 116.28f, kMeanB = 103.53f;
        constexpr float kInvStdR = 1.f / 58.395f, kInvStdG = 1.f / 57.12f, kInvStdB = 1.f / 57.375f;
        for (int i = 0; i < 256; ++i) {
            const float f = static_cast<float>(i);
            r[static_cast<std::size_t>(i)] = (f - kMeanR) * kInvStdR;
            g[static_cast<std::size_t>(i)] = (f - kMeanG) * kInvStdG;
            b[static_cast<std::size_t>(i)] = (f - kMeanB) * kInvStdB;
        }
    }
};

const NormLuts& footNormLuts() {
    static const NormLuts luts;
    return luts;
}

void prepareBlobSample(const cv::Mat& rgb, const ofRectangle& box, InputCrop& crop,
                       cv::Mat& patchScratch, float* dstSample) {
    constexpr float aspect = static_cast<float>(kWidth) / kHeight;
    crop.center = {box.x + box.width * 0.5f, box.y + box.height * 0.5f};
    crop.size = kCropPadding * glm::vec2(std::max(box.width, aspect * box.height),
                                         std::max(box.height, box.width / aspect));
    const float sx = kWidth / crop.size.x;
    const float sy = kHeight / crop.size.y;
    const cv::Matx23f affine(sx, 0.f, kWidth * 0.5f - sx * crop.center.x,
                            0.f, sy, kHeight * 0.5f - sy * crop.center.y);
    cv::warpAffine(rgb, patchScratch, affine, cv::Size(kWidth, kHeight));

    const NormLuts& luts = footNormLuts();
    const float* lutR = luts.r.data();
    const float* lutG = luts.g.data();
    const float* lutB = luts.b.data();
    constexpr std::size_t kPlane = static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight);
    float* dstR = dstSample;
    float* dstG = dstR + kPlane;
    float* dstB = dstG + kPlane;

    for (int y = 0; y < kHeight; ++y) {
        const unsigned char* src = patchScratch.ptr<unsigned char>(y);
        float* rowR = dstR + static_cast<std::size_t>(y) * kWidth;
        float* rowG = dstG + static_cast<std::size_t>(y) * kWidth;
        float* rowB = dstB + static_cast<std::size_t>(y) * kWidth;
        for (int x = 0; x < kWidth; ++x) {
            const int k = x * 3;
            rowR[x] = lutR[src[k]];
            rowG[x] = lutG[src[k + 1]];
            rowB[x] = lutB[src[k + 2]];
        }
    }
}

int argmaxFinite(const float* data, int n, float& outVal) noexcept {
    int bestIdx = -1;
    float bestVal = -std::numeric_limits<float>::infinity();
    int i = 0;
#if defined(__AVX2__)
    __m256 vBest = _mm256_set1_ps(bestVal);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(data + i);
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vBest, _CMP_GT_OQ));
        if (mask != 0) {
            for (int lane = 0; lane < 8; ++lane) {
                if ((mask & (1 << lane)) == 0) continue;
                const float val = data[i + lane];
                if (std::isfinite(val) && (bestIdx < 0 || val > bestVal)) {
                    bestVal = val;
                    bestIdx = i + lane;
                }
            }
            if (bestIdx >= 0) vBest = _mm256_set1_ps(bestVal);
        }
    }
#endif
    for (; i < n; ++i) {
        const float val = data[i];
        if (std::isfinite(val) && (bestIdx < 0 || val > bestVal)) {
            bestVal = val;
            bestIdx = i;
        }
    }
    outVal = bestVal;
    return bestIdx;
}

Joint keypoint(const float* xBase, int lenX, const float* yBase, int lenY,
               int joint, const InputCrop& crop) {
    const float* xs = xBase + static_cast<std::size_t>(joint) * static_cast<std::size_t>(lenX);
    const float* ys = yBase + static_cast<std::size_t>(joint) * static_cast<std::size_t>(lenY);
    float scoreX = -std::numeric_limits<float>::infinity();
    float scoreY = -std::numeric_limits<float>::infinity();
    const int bestX = argmaxFinite(xs, lenX, scoreX);
    const int bestY = argmaxFinite(ys, lenY, scoreY);
    if (bestX < 0 || bestY < 0) {
        return {{0.f, 0.f}, -std::numeric_limits<float>::infinity()};
    }
    const glm::vec2 offset(static_cast<float>(bestX) / (kWidth * kSplitRatio) - 0.5f,
                           static_cast<float>(bestY) / (kHeight * kSplitRatio) - 0.5f);
    return {crop.center + offset * crop.size, std::min(scoreX, scoreY)};
}

bool validOutput(const cv::Mat& axis, int size) {
    return axis.dims == 3 && axis.type() == CV_32F && axis.isContinuous() &&
           axis.size[0] == 1 && axis.size[1] == kHalpeKeypoints &&
           axis.size[2] == size * kSplitRatio;
}

struct FootCandidate {
    glm::vec2 px{0.f};
    float     score = 0.f;
    bool      inNeighborFootZone = false;
};

bool isValidFootBox(const ofRectangle& b) noexcept {
    return std::isfinite(b.x) && std::isfinite(b.y) &&
           std::isfinite(b.width) && std::isfinite(b.height) &&
           b.width > 1.f && b.height > 1.f;
}

// Check whether a candidate shoe point falls inside another player's lower-body foot zone
// while that peer sits closer to the point than the current box center.
bool fallsInNeighborFootZone(const glm::vec2& pt, std::size_t selfIdx,
                             const std::vector<ofRectangle>& allBoxes) {
    const ofRectangle& self = allBoxes[selfIdx];
    const float selfCx = self.x + self.width * 0.5f;
    const float selfDistX = std::abs(pt.x - selfCx);
    for (std::size_t j = 0; j < allBoxes.size(); ++j) {
        if (j == selfIdx) continue;
        const ofRectangle& peer = allBoxes[j];
        if (!isValidFootBox(peer)) continue;
        const bool inX = pt.x >= peer.x + 0.08f * peer.width && pt.x <= peer.x + 0.92f * peer.width;
        const bool inY = pt.y >= peer.y + 0.65f * peer.height && pt.y <= peer.y + 1.08f * peer.height;
        if (!inX || !inY) continue;
        const float peerCx = peer.x + peer.width * 0.5f;
        // Only treat as neighbor contamination when the shoe is noticeably closer to the peer's centerline.
        if (std::abs(pt.x - peerCx) + 0.08f * self.width < selfDistX) {
            return true;
        }
    }
    return false;
}

std::optional<glm::vec2> estimate(const float* xBase, int lenX, const float* yBase, int lenY,
                                  const InputCrop& crop, std::size_t selfIdx,
                                  const std::vector<ofRectangle>& allBoxes) {
    const ofRectangle& box = allBoxes[selfIdx];
    // HALPE26 defines ankle, two toe keypoints, and heel for each foot (left/right).
    constexpr std::array<std::array<int, 4>, 2> feet{{{15, 20, 22, 24}, {16, 21, 23, 25}}};
    std::array<FootCandidate, 2> cands{};
    int candCount = 0;
    for (const auto& ids : feet) {
        const Joint ankle = keypoint(xBase, lenX, yBase, lenY, ids[0], crop);
        if (!(ankle.score >= kMinScore)) continue;
        glm::vec2 shoe{0.f};
        float scoreSum = 0.f;
        int samples = 0;
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const Joint p = keypoint(xBase, lenX, yBase, lenY, ids[i], crop);
            if (!(p.score >= kMinScore) || glm::distance(p.px, ankle.px) > 0.22f * box.height ||
                p.px.x < box.x - 0.15f * box.width || p.px.x > box.x + 1.15f * box.width ||
                p.px.y < box.y + 0.58f * box.height || p.px.y > box.y + 1.12f * box.height) continue;
            shoe += p.px;
            scoreSum += p.score;
            ++samples;
        }
        if (samples < 2) continue;
        const glm::vec2 footPx = shoe / static_cast<float>(samples);
        cands[static_cast<std::size_t>(candCount++)] = {
            footPx,
            0.5f * (ankle.score + scoreSum / static_cast<float>(samples)),
            fallsInNeighborFootZone(footPx, selfIdx, allBoxes)
        };
    }

    if (candCount == 0) return std::nullopt;

    // Prefer clean feet over feet that drifted into a screener/defender's lower box.
    bool hasClean = false;
    for (int i = 0; i < candCount; ++i) {
        if (!cands[static_cast<std::size_t>(i)].inNeighborFootZone) hasClean = true;
    }
    std::array<FootCandidate, 2> usable{};
    int usableCount = 0;
    for (int i = 0; i < candCount; ++i) {
        const FootCandidate& c = cands[static_cast<std::size_t>(i)];
        if (hasClean && c.inNeighborFootZone) continue;
        usable[static_cast<std::size_t>(usableCount++)] = c;
    }
    if (usableCount == 0) return std::nullopt;

    glm::vec2 bestFoot = usable[0].px;
    if (usableCount == 2) {
        // During a running stride in sideline broadcast view, the ground-contact stance foot sits
        // lower in image space (larger px.y) while the swing foot lifts upward (smaller px.y).
        // Progressively favor the lower stance foot as vertical foot separation grows.
        const std::size_t lowIdx  = (usable[0].px.y >= usable[1].px.y) ? 0u : 1u;
        const std::size_t highIdx = 1u - lowIdx;
        const float boxH = std::max(1.f, box.height);
        const float sepNorm = (usable[lowIdx].px.y - usable[highIdx].px.y) / boxH;
        const float strideT = std::clamp((sepNorm - 0.03f) / 0.09f, 0.f, 1.f);
        const float stanceBias = 0.50f + 0.38f * strideT;
        const float wLow  = std::max(0.1f, usable[lowIdx].score) * stanceBias;
        const float wHigh = std::max(0.1f, usable[highIdx].score) * (1.f - stanceBias);
        bestFoot = (wLow * usable[lowIdx].px + wHigh * usable[highIdx].px) / (wLow + wHigh);
    }

    // Shoe keypoints lie on the upper shoe; apply a small downward offset toward the sole.
    // Favor clean pose-derived ground contact over raw bounding-box bottom to damp flight-phase bbox bounce.
    const float footWeight = hasClean ? ((usableCount == 2) ? 0.78f : 0.65f) : 0.50f;
    glm::vec2 point = footWeight * bestFoot + (1.f - footWeight) * footPoint(box);
    point.y += kSoleOffset * box.height;
    return point;
}

} // namespace

const char* FootLocator::backendName() const noexcept {
    if (ort_.backend() != InferenceBackend::None) return ort_.backendName();
    if (cvFallbackLoaded_.load(std::memory_order_acquire)) return "OpenCV-DNN-CPU";
    return "None";
}

bool FootLocator::load(const std::string& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    cvFallbackLoaded_.store(false, std::memory_order_release);
    ort_.reset();
    net_ = cv::dnn::Net();
    warned_ = false;

    std::filesystem::path fsPath;
    if (path.empty() || (!pathutil::resolveExistingFsPath(path, fsPath) && !ofFile::doesFileExist(path))) {
        return false;
    }
    if (!ort_.load(path, "FootLocator")) {
        const std::string cvPath = !fsPath.empty() ? pathutil::toNarrowOpenCvPath(fsPath) : path;
        try {
            net_ = cv::dnn::readNetFromONNX(cvPath);
            if (!net_.empty()) {
                net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
                net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
                cvFallbackLoaded_.store(true, std::memory_order_release);
            }
        } catch (const cv::Exception& e) {
            ofLogWarning("FootLocator") << e.what();
        }
    }
    if (loaded()) {
        ofLogNotice("FootLocator") << "HALPE26 ONNX [" << backendName()
                                   << (ort_.isLoaded() ? (std::string("/") + ort_.precisionName()) : std::string())
                                   << "]: " << path;
    }
    return loaded();
}

std::vector<std::optional<glm::vec2>> FootLocator::locate(const ofPixels& rgb,
                                                         const std::vector<ofRectangle>& boxes) {
    std::vector<std::optional<glm::vec2>> result(boxes.size());
    if (!loaded() || boxes.empty() || rgb.getWidth() == 0 || rgb.getHeight() == 0 ||
        rgb.getNumChannels() != 3 || rgb.getData() == nullptr) {
        return result;
    }

    std::vector<std::size_t> validIndices;
    validIndices.reserve(boxes.size());
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        if (isValidFootBox(boxes[i])) validIndices.push_back(i);
    }
    if (validIndices.empty()) return result;

    std::lock_guard<std::mutex> lock(mutex_);
    if (!ort_.isLoaded() && !cvFallbackLoaded_.load(std::memory_order_acquire)) {
        if (!warned_) {
            ofLogError("FootLocator") << "locate(): neither ORT nor OpenCV DNN fallback is loaded";
            warned_ = true;
        }
        return result;
    }
    try {
        const cv::Mat raw(static_cast<int>(rgb.getHeight()), static_cast<int>(rgb.getWidth()),
                          CV_8UC3, const_cast<unsigned char*>(rgb.getData()));
        cv::Mat bgrConverted;
        const cv::Mat* imgPtr = &raw;
        if (rgb.getPixelFormat() == OF_PIXELS_BGR) {
            cv::cvtColor(raw, bgrConverted, cv::COLOR_BGR2RGB);
            imgPtr = &bgrConverted;
        }
        const cv::Mat& image = *imgPtr;
        if (patchScratch_.rows != kHeight || patchScratch_.cols != kWidth || patchScratch_.type() != CV_8UC3) {
            patchScratch_.create(kHeight, kWidth, CV_8UC3);
        }

        // Batched [B, 3, 256, 192] forward pass via ONNX Runtime (CUDA, DirectML, or CPU EP).
        // Process in bounded chunks <= 12 (or <= 4 on low-VRAM DirectML adapters < 2 GiB to prevent TDR),
        // bucketed to {1, 4, 8, 12} on GPU backends so cuDNN/DX12 metacommands reuse cached plans.
        if (ort_.isLoaded()) {
            constexpr std::size_t kMaxBatch = 12;
            const std::size_t batchCap = ort_.isLowVramGpu() ? 4u : kMaxBatch;
            const bool bucketGpu = (ort_.backend() == InferenceBackend::OrtCuda ||
                                    ort_.backend() == InferenceBackend::OrtDml);
            constexpr std::size_t kSampleFloats =
                static_cast<std::size_t>(3) * static_cast<std::size_t>(kHeight) *
                static_cast<std::size_t>(kWidth);
            static const std::vector<const char*> kOrtOutputNames{"simcc_x", "simcc_y"};
            const int64_t expW = static_cast<int64_t>(kWidth * kSplitRatio);
            const int64_t expH = static_cast<int64_t>(kHeight * kSplitRatio);
            const std::size_t sliceX =
                static_cast<std::size_t>(kHalpeKeypoints) * static_cast<std::size_t>(expW);
            const std::size_t sliceY =
                static_cast<std::size_t>(kHalpeKeypoints) * static_cast<std::size_t>(expH);
            const int lenX = kWidth * kSplitRatio;
            const int lenY = kHeight * kSplitRatio;

            std::array<InputCrop, kMaxBatch> chunkCrops{};
            for (std::size_t offset = 0; offset < validIndices.size(); offset += batchCap) {
                const std::size_t chunkN = std::min(batchCap, validIndices.size() - offset);
                std::size_t runBatch = chunkN;
                if (bucketGpu && chunkN > 1) {
                    runBatch = (chunkN <= 4) ? 4 : ((chunkN <= 8) ? 8 : 12);
                }
                batchBlobScratch_.resize(runBatch * kSampleFloats);
                for (std::size_t k = 0; k < chunkN; ++k) {
                    const std::size_t boxIdx = validIndices[offset + k];
                    prepareBlobSample(image, boxes[boxIdx], chunkCrops[k], patchScratch_,
                                      batchBlobScratch_.data() + k * kSampleFloats);
                }
                if (runBatch > chunkN) {
                    std::fill(batchBlobScratch_.begin() +
                                  static_cast<std::ptrdiff_t>(chunkN * kSampleFloats),
                              batchBlobScratch_.end(), 0.f);
                }

                const int64_t inDims[4] = {static_cast<int64_t>(runBatch), 3, kHeight, kWidth};
                OrtOutputGuard outGuard(ort_);
                if (!ort_.runFloat(batchBlobScratch_.data(), batchBlobScratch_.size(), inDims, 4,
                                   kOrtOutputNames, ortOutputsScratch_, "FootLocator") ||
                    ortOutputsScratch_.size() != 2) {
                    if (!warned_) ofLogWarning("FootLocator") << "ORT batched SimCC forward failed";
                    warned_ = true;
                    return result;
                }

                const auto& outX = ortOutputsScratch_[0];
                const auto& outY = ortOutputsScratch_[1];
                if (!outX.data || !outY.data || outX.shape.size() != 3 || outY.shape.size() != 3 ||
                    outX.shape[0] != static_cast<int64_t>(runBatch) ||
                    outY.shape[0] != static_cast<int64_t>(runBatch) ||
                    outX.shape[1] != kHalpeKeypoints || outY.shape[1] != kHalpeKeypoints ||
                    outX.shape[2] != expW || outY.shape[2] != expH) {
                    if (!warned_) ofLogWarning("FootLocator") << "Unexpected ORT SimCC output shape";
                    warned_ = true;
                    return result;
                }

                for (std::size_t k = 0; k < chunkN; ++k) {
                    const std::size_t boxIdx = validIndices[offset + k];
                    result[boxIdx] = estimate(outX.data + k * sliceX, lenX,
                                              outY.data + k * sliceY, lenY,
                                              chunkCrops[k], boxIdx, boxes);
                }
            }
            return result;
        }

        if (!cvFallbackLoaded_.load(std::memory_order_acquire)) {
            if (!warned_) {
                ofLogError("FootLocator") << "locate(): OpenCV DNN fallback is not loaded";
                warned_ = true;
            }
            return result;
        }

        // Fallback: OpenCV 4.11 bundled with ofxOpenCv folds SimCC's dynamic batch dimension to 1.
        static const std::vector<cv::String> kOutputNames{"simcc_x", "simcc_y"};
        if (blobScratch_.empty()) {
            const int blobDims[4] = {1, 3, kHeight, kWidth};
            blobScratch_.create(4, blobDims, CV_32F);
        }
        for (const std::size_t boxIdx : validIndices) {
            InputCrop crop;
            prepareBlobSample(image, boxes[boxIdx], crop, patchScratch_, blobScratch_.ptr<float>(0));
            net_.setInput(blobScratch_);
            net_.forward(outputScratch_, kOutputNames);
            if (outputScratch_.size() != 2 || !validOutput(outputScratch_[0], kWidth) ||
                !validOutput(outputScratch_[1], kHeight)) {
                if (!warned_) ofLogWarning("FootLocator") << "Unexpected SimCC output shape";
                warned_ = true;
                return result;
            }
            result[boxIdx] = estimate(outputScratch_[0].ptr<float>(0), outputScratch_[0].size[2],
                                      outputScratch_[1].ptr<float>(0), outputScratch_[1].size[2],
                                      crop, boxIdx, boxes);
        }
    } catch (const cv::Exception& e) {
        if (!warned_) ofLogWarning("FootLocator") << e.what();
        warned_ = true;
    }
    return result;
}

} // namespace bv
