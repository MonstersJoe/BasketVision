// Detector.cpp - YOLOv8n (ONNX) -> OpenCV DNN.
//
// Logic matches the verified Python reference implementation 1-to-1:
//   1. letterbox: uniform scale to inputSize x inputSize, centered gray (114,114,114)
//      padding, recording ratio and (dx, dy);
//   2. cv::dnn::blobFromImage(canvas, 1/255, (inputSize, inputSize), Scalar(),
//      swapRB=true, crop=false);
//   3. forward() -> (1, 84, 8400). Access 3D Mat via size[], **no transpose**,
//      indexed as ptr[c * N + i];
//   4. Keep only target class (class 0 = person), score > conf;
//   5. Un-letterbox: x = (x - dx) / ratio, then clamp to frame bounds;
//   6. cv::dnn::NMSBoxes deduplication.
//
// Note on channel order: oF's ofPixels uses RGB (also FrameCache contract), while
// blobFromImage(swapRB=true) expects BGR input - equivalent to cv2-decoded BGR
// frames in Python. So we convert RGB->BGR first and then pass swapRB=true,
// giving bitwise-identical inputs to Python. If the caller passes OF_PIXELS_BGR,
// conversion is skipped.

#include "Detector.h"

#include "core/PathUtil.h"
#include "ofLog.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <filesystem>
#if defined(__AVX2__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace bv {
namespace {

// Letterbox padding value: matches Python reference (114, 114, 114).
constexpr int kPadValue = 114;

struct Letterbox {
    float ratio = 1.f;   // Scale factor from source image -> network input
    float dx    = 0.f;   // Left padding (in network input coordinates)
    float dy    = 0.f;   // Top padding (in network input coordinates)
};

const std::array<float, 256>& inv255Lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        constexpr double kScale = 1.0 / 255.0;
        for (int i = 0; i < 256; ++i) {
            t[static_cast<std::size_t>(i)] = static_cast<float>(static_cast<double>(i) * kScale);
        }
        return t;
    }();
    return lut;
}

void makeLetterboxBlobInto(const cv::Mat& srcImg, int inputSize, bool swapRB, Letterbox& lb,
                           cv::Mat& resizedBuf, std::vector<float>& blobData) {
    const int w = srcImg.cols;
    const int h = srcImg.rows;

    lb.ratio = std::min(static_cast<float>(inputSize) / static_cast<float>(w),
                        static_cast<float>(inputSize) / static_cast<float>(h));

    const int newW = std::clamp(static_cast<int>(std::lround(static_cast<float>(w) * lb.ratio)), 1, inputSize);
    const int newH = std::clamp(static_cast<int>(std::lround(static_cast<float>(h) * lb.ratio)), 1, inputSize);

    const cv::Mat* src = &srcImg;
    if (newW != w || newH != h) {
        cv::resize(srcImg, resizedBuf, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
        src = &resizedBuf;
    }

    const int padW = inputSize - newW;
    const int padH = inputSize - newH;
    const int left = padW / 2;
    const int top  = padH / 2;
    const int rightStart = left + newW;
    const int botStart   = top + newH;

    lb.dx = static_cast<float>(left);
    lb.dy = static_cast<float>(top);

    const std::size_t stride = static_cast<std::size_t>(inputSize);
    const std::size_t plane  = stride * stride;
    blobData.resize(3u * plane);

    const float* lut   = inv255Lut().data();
    const float  padF  = lut[kPadValue];
    float* dstR = blobData.data();
    float* dstG = dstR + plane;
    float* dstB = dstG + plane;

    const std::size_t topElems = static_cast<std::size_t>(top) * stride;
    if (topElems > 0) {
        std::fill_n(dstR, topElems, padF);
        std::fill_n(dstG, topElems, padF);
        std::fill_n(dstB, topElems, padF);
    }
    const std::size_t botRows  = static_cast<std::size_t>(inputSize - botStart);
    const std::size_t botElems = botRows * stride;
    if (botElems > 0) {
        const std::size_t botOff = static_cast<std::size_t>(botStart) * stride;
        std::fill_n(dstR + botOff, botElems, padF);
        std::fill_n(dstG + botOff, botElems, padF);
        std::fill_n(dstB + botOff, botElems, padF);
    }

    const int c0 = swapRB ? 2 : 0;
    const int c2 = swapRB ? 0 : 2;
    const std::size_t rightElems = static_cast<std::size_t>(inputSize - rightStart);

    for (int y = 0; y < newH; ++y) {
        const unsigned char* srow = src->ptr<unsigned char>(y);
        const std::size_t rowOff = static_cast<std::size_t>(top + y) * stride;
        float* rowR = dstR + rowOff;
        float* rowG = dstG + rowOff;
        float* rowB = dstB + rowOff;

        if (left > 0) {
            std::fill_n(rowR, static_cast<std::size_t>(left), padF);
            std::fill_n(rowG, static_cast<std::size_t>(left), padF);
            std::fill_n(rowB, static_cast<std::size_t>(left), padF);
        }
        float* outR = rowR + left;
        float* outG = rowG + left;
        float* outB = rowB + left;
        for (int x = 0; x < newW; ++x) {
            const int k = x * 3;
            outR[x] = lut[srow[k + c0]];
            outG[x] = lut[srow[k + 1]];
            outB[x] = lut[srow[k + c2]];
        }
        if (rightElems > 0) {
            std::fill_n(rowR + rightStart, rightElems, padF);
            std::fill_n(rowG + rightStart, rightElems, padF);
            std::fill_n(rowB + rightStart, rightElems, padF);
        }
    }
}

// Wrap ofPixels (or an optional sub-rectangle [rx, rx+rw) x [ry, ry+rh)) as a 3-channel cv::Mat.
// Sets swapRB=true only when the wrapped matrix is in BGR order so blobFromImage always outputs RGB NCHW.
// Populates (cropOffsetX, cropOffsetY) = (clampedX0 - rx, clampedY0 - ry) for negative-origin crops.
bool toNetMatRegion(const ofPixels& frame, int rx, int ry, int rw, int rh,
                    cv::Mat& mat, bool& swapRB, cv::Mat& cvtScratch,
                    float& cropOffsetX, float& cropOffsetY) {
    cropOffsetX = 0.f;
    cropOffsetY = 0.f;
    const int w = static_cast<int>(frame.getWidth());
    const int h = static_cast<int>(frame.getHeight());
    const int nch = static_cast<int>(frame.getNumChannels());
    const unsigned char* data = frame.getData();

    if (w <= 0 || h <= 0 || data == nullptr || nch <= 0) {
        ofLogError("Detector") << "detect(): empty or invalid ofPixels (" << w << "x" << h
                               << ", channels=" << nch << ")";
        return false;
    }

    const ofPixelFormat fmt = frame.getPixelFormat();
    // const_cast only constructs a read-only cv::Mat; raw is never written.
    cv::Mat raw(h, w, CV_8UC(nch), const_cast<unsigned char*>(data));
    if (rw >= 0 && rh >= 0) {
        const int64_t x0 = std::clamp<int64_t>(static_cast<int64_t>(rx), 0, static_cast<int64_t>(w));
        const int64_t y0 = std::clamp<int64_t>(static_cast<int64_t>(ry), 0, static_cast<int64_t>(h));
        const int64_t x1 = std::clamp<int64_t>(static_cast<int64_t>(rx) + static_cast<int64_t>(rw),
                                               0, static_cast<int64_t>(w));
        const int64_t y1 = std::clamp<int64_t>(static_cast<int64_t>(ry) + static_cast<int64_t>(rh),
                                               0, static_cast<int64_t>(h));
        if (x1 <= x0 || y1 <= y0) return false;
        cropOffsetX = static_cast<float>(x0 - static_cast<int64_t>(rx));
        cropOffsetY = static_cast<float>(y0 - static_cast<int64_t>(ry));
        raw = raw(cv::Rect(static_cast<int>(x0), static_cast<int>(y0),
                           static_cast<int>(x1 - x0), static_cast<int>(y1 - y0)));
    }

    if (nch == 3) {
        mat = raw;   // Zero-copy view for both RGB and BGR; letterbox pad (114,114,114) is channel-symmetric.
        swapRB = (fmt == OF_PIXELS_BGR);
    } else if (nch == 4) {
        cv::cvtColor(raw, cvtScratch, (fmt == OF_PIXELS_BGRA) ? cv::COLOR_BGRA2BGR
                                                               : cv::COLOR_RGBA2BGR);
        mat = cvtScratch;
        swapRB = true;
    } else if (nch == 1) {
        cv::cvtColor(raw, cvtScratch, cv::COLOR_GRAY2BGR);
        mat = cvtScratch;
        swapRB = true;
    } else {
        ofLogError("Detector") << "detect(): unsupported channel count " << nch;
        return false;
    }
    return true;
}

// Decode [1, 4 + numClasses, numCandidates] output, filter by class, un-letterbox, and apply NMS.
void decodeOutput(const cv::Mat& out, const Letterbox& lb, float frameW, float frameH,
                  const DetectorConfig& cfg, std::vector<cv::Rect2d>& boxes,
                  std::vector<float>& confidences, std::vector<int>& keep,
                  std::vector<Detection>& dets) {
    if (out.dims != 3) {
        ofLogError("Detector") << "unexpected output dims=" << out.dims << " (expected 3)";
        return;
    }

    const int batch = out.size[0];
    const int rows  = out.size[1];   // 84 = 4 box coords + 80 classes
    const int cols  = out.size[2];   // 8400 candidate anchors
    if (batch != 1 || rows < 5 || cols <= 0) {
        ofLogError("Detector") << "unexpected output shape " << batch << "x" << rows << "x" << cols;
        return;
    }
    if (cfg.classId < 0 || cfg.classId + 4 >= rows) {
        ofLogError("Detector") << "classId " << cfg.classId << " out of range for " << rows
                               << " output rows";
        return;
    }
    if (lb.ratio <= 0.f) {
        ofLogError("Detector") << "invalid letterbox ratio " << lb.ratio;
        return;
    }

    // (1,84,8400) is **contiguous**: ptr[c * N + i], c = channel, i = candidate.
    // Do not transpose (transposing turns 8400 scans into 84x8400 random accesses).
    const float* p = out.ptr<float>(0);
    const float* scores = p + static_cast<std::size_t>(4 + cfg.classId) * cols;

    boxes.clear();
    confidences.clear();
    if (boxes.capacity() < 128) {
        boxes.reserve(128);
        confidences.reserve(128);
    }

    const float invRatio = 1.f / lb.ratio;
    auto processAnchor = [&](int i) {
        const float score = scores[i];
        if (!std::isfinite(score) || !(score > cfg.conf)) {   // Strictly greater, matching Python
            return;
        }
        if (cfg.requireBestClass) {
            float bestOther = 0.f;
            for (int row = 4; row < rows; ++row) {
                if (row != 4 + cfg.classId) {
                    const float v = p[row * cols + i];
                    if (std::isfinite(v)) bestOther = std::max(bestOther, v);
                }
            }
            if (bestOther >= score) return;
        }

        const float cx = p[0 * cols + i];
        const float cy = p[1 * cols + i];
        const float bw = p[2 * cols + i];
        const float bh = p[3 * cols + i];
        if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) || !std::isfinite(bh)) {
            return;
        }

        float x1 = (cx - bw * 0.5f - lb.dx) * invRatio;
        float y1 = (cy - bh * 0.5f - lb.dy) * invRatio;
        float x2 = (cx + bw * 0.5f - lb.dx) * invRatio;
        float y2 = (cy + bh * 0.5f - lb.dy) * invRatio;
        if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) {
            return;
        }

        // Clamp to frame bounds (D-03 requires 0 <= x, x+w <= W)
        x1 = std::clamp(x1, 0.f, frameW);
        x2 = std::clamp(x2, 0.f, frameW);
        y1 = std::clamp(y1, 0.f, frameH);
        y2 = std::clamp(y2, 0.f, frameH);
        if (x2 - x1 < 1.f || y2 - y1 < 1.f) {
            return;   // Completely inside padding / degenerate box
        }

        boxes.emplace_back(static_cast<double>(x1), static_cast<double>(y1),
                           static_cast<double>(x2 - x1), static_cast<double>(y2 - y1));
        confidences.push_back(score);
    };

    int i = 0;
#if defined(__AVX2__)
    const __m256 vConf = _mm256_set1_ps(cfg.conf);
    for (; i + 8 <= cols; i += 8) {
        const __m256 v = _mm256_loadu_ps(scores + i);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vConf, _CMP_GT_OQ));
        while (mask != 0) {
            unsigned long lane = 0;
            _BitScanForward(&lane, static_cast<unsigned long>(mask));
            processAnchor(i + static_cast<int>(lane));
            mask &= (mask - 1);
        }
    }
#endif
    for (; i < cols; ++i) {
        processAnchor(i);
    }

    if (boxes.empty()) {
        return;
    }

    keep.clear();
    cv::dnn::NMSBoxes(boxes, confidences, cfg.conf, cfg.nms, keep, 1.f,
                      cfg.maxDetections > 0 ? cfg.maxDetections : 0);

    if (cfg.maxDetections > 0 && static_cast<int>(keep.size()) > cfg.maxDetections) {
        keep.resize(static_cast<std::size_t>(cfg.maxDetections));
    }

    dets.reserve(keep.size());
    for (const int k : keep) {
        Detection d;
        d.box     = ofRectangle(static_cast<float>(boxes[k].x),
                                static_cast<float>(boxes[k].y),
                                static_cast<float>(boxes[k].width),
                                static_cast<float>(boxes[k].height));
        d.score   = confidences[k];
        d.classId = cfg.classId;
        dets.push_back(d);
    }
}

} // namespace

bool Detector::load(const std::string& onnxPath, const DetectorConfig& cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    loaded_.store(false, std::memory_order_release);

    if (onnxPath.empty()) {
        ofLogError("Detector") << "load(): empty onnx path";
        return false;
    }
    if (cfg.inputSize <= 0) {
        ofLogError("Detector") << "load(): invalid inputSize " << cfg.inputSize;
        return false;
    }
    if (!(cfg.conf >= 0.f && cfg.conf < 1.f)) {
        ofLogError("Detector") << "load(): invalid conf " << cfg.conf;
        return false;
    }
    if (!(cfg.nms > 0.f && cfg.nms <= 1.f)) {
        ofLogError("Detector") << "load(): invalid nms " << cfg.nms;
        return false;
    }

    cvFallbackLoaded_.store(false, std::memory_order_release);
    ort_.reset();
    net_ = cv::dnn::Net();

    // Prefer ONNX Runtime (CUDAExecutionProvider -> CPUExecutionProvider), falling back to OpenCV DNN CPU.
    if (!ort_.load(onnxPath, "Detector")) {
        std::filesystem::path fsPath;
        const std::string cvPath = pathutil::resolveExistingFsPath(onnxPath, fsPath)
                                       ? pathutil::toNarrowOpenCvPath(fsPath)
                                       : onnxPath;
        try {
            net_ = cv::dnn::readNetFromONNX(cvPath);
        } catch (const cv::Exception& e) {
            ofLogError("Detector") << "readNetFromONNX failed for '" << onnxPath << "': " << e.what();
            net_ = cv::dnn::Net();
            return false;
        } catch (const std::exception& e) {
            ofLogError("Detector") << "readNetFromONNX failed (std) for '" << onnxPath
                                   << "': " << e.what();
            net_ = cv::dnn::Net();
            return false;
        }

        if (net_.empty()) {
            ofLogError("Detector") << "readNetFromONNX returned an empty net for '" << onnxPath << "'";
            return false;
        }

        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        cvFallbackLoaded_.store(true, std::memory_order_release);
    }

    config_ = cfg;
    loaded_.store(true, std::memory_order_release);

    ofLogNotice("Detector") << "loaded '" << onnxPath << "' [" << backendNameLocked()
                            << (ort_.isLoaded() ? (std::string("/") + ort_.precisionName()) : std::string())
                            << "] conf=" << config_.conf
                            << " nms=" << config_.nms << " input=" << config_.inputSize
                            << " classId=" << config_.classId;
    return true;
}

const char* Detector::backendNameLocked() const noexcept {
    if (ort_.backend() != InferenceBackend::None) return ort_.backendName();
    if (cvFallbackLoaded_.load(std::memory_order_acquire)) return "OpenCV-DNN-CPU";
    return "None";
}

const char* Detector::backendName() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return backendNameLocked();
}

DetectorConfig Detector::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

std::vector<Detection> Detector::detect(const ofPixels& frame) {
    std::vector<Detection> dets;
    std::lock_guard<std::mutex> lock(mutex_);
    const DetectorConfig cfgCopy = config_;
    forwardAndDecodeRegionLocked(frame, 0, 0, -1, -1, cfgCopy, dets, nullptr, nullptr);
    return dets;
}

std::vector<Detection> Detector::detectWith(const ofPixels& frame, const DetectorConfig& cfg) {
    std::vector<Detection> dets;
    forwardAndDecode(frame, cfg, dets, nullptr, nullptr);
    return dets;
}

bool Detector::detectMulti(const ofPixels& frame, const DetectorConfig& cfg1, const DetectorConfig& cfg2,
                           std::vector<Detection>& out1, std::vector<Detection>& out2) {
    return forwardAndDecode(frame, cfg1, out1, &cfg2, &out2);
}

std::vector<Detection> Detector::detectCrop(const ofPixels& frame, int x, int y, int w, int h,
                                            const DetectorConfig& overrideCfg) {
    std::vector<Detection> dets;
    if (w <= 0 || h <= 0) return dets;
    forwardAndDecodeRegion(frame, x, y, w, h, overrideCfg, dets, nullptr, nullptr);
    return dets;
}

bool Detector::forwardAndDecode(const ofPixels& frame,
                                const DetectorConfig& cfg1, std::vector<Detection>& out1,
                                const DetectorConfig* cfg2, std::vector<Detection>* out2) {
    return forwardAndDecodeRegion(frame, 0, 0, -1, -1, cfg1, out1, cfg2, out2);
}

bool Detector::forwardAndDecodeRegion(const ofPixels& frame, int rx, int ry, int rw, int rh,
                                      const DetectorConfig& cfg1, std::vector<Detection>& out1,
                                      const DetectorConfig* cfg2, std::vector<Detection>* out2) {
    std::lock_guard<std::mutex> lock(mutex_);
    return forwardAndDecodeRegionLocked(frame, rx, ry, rw, rh, cfg1, out1, cfg2, out2);
}

bool Detector::forwardAndDecodeRegionLocked(const ofPixels& frame, int rx, int ry, int rw, int rh,
                                            const DetectorConfig& cfg1, std::vector<Detection>& out1,
                                            const DetectorConfig* cfg2, std::vector<Detection>* out2) {
    out1.clear();
    if (out2) out2->clear();
    if (!loaded_.load(std::memory_order_acquire)) {
        ofLogError("Detector") << (cfg2 ? "detectMulti()" : "detect()")
                               << " called before a successful load()";
        return false;
    }

    const char* fnTag = cfg2 ? "detectMulti()" : "detect()";
    try {
        struct PreprocessScratch {
            cv::Mat            cvt;
            cv::Mat            resized;
            std::vector<float> blobData;
        };
        thread_local PreprocessScratch tls;

        cv::Mat img;
        bool swapRB = true;
        float cropOffsetX = 0.f;
        float cropOffsetY = 0.f;
        if (!toNetMatRegion(frame, rx, ry, rw, rh, img, swapRB, tls.cvt,
                            cropOffsetX, cropOffsetY)) {
            return false;
        }

        auto applyCropOffset = [&](std::vector<Detection>& dets) {
            if (cropOffsetX == 0.f && cropOffsetY == 0.f) return;
            for (Detection& d : dets) {
                d.box.x += cropOffsetX;
                d.box.y += cropOffsetY;
            }
        };

        const int frameW    = img.cols;
        const int frameH    = img.rows;
        const int inputSize = config_.inputSize;

        Letterbox lb;
        makeLetterboxBlobInto(img, inputSize, swapRB, lb, tls.resized, tls.blobData);
        if (tls.blobData.empty()) {
            ofLogError("Detector") << "letterbox preprocessing produced an empty blob";
            return false;
        }

        // mutex_ is already held across loaded_/config_.inputSize read and forward/decode.
        if (ort_.isLoaded()) {
            OrtOutputGuard outGuard(ort_);
            const int64_t inDims[4] = {1, 3, inputSize, inputSize};
            const std::size_t inCount = tls.blobData.size();
            if (!ort_.runFloat(tls.blobData.data(), inCount, inDims, 4, {},
                               ortOutputsScratch_, "Detector") ||
                ortOutputsScratch_.empty() || ortOutputsScratch_[0].shape.size() != 3 ||
                ortOutputsScratch_[0].data == nullptr) {
                ofLogError("Detector") << fnTag << " ORT forward produced invalid output shape";
                if (!ort_.isLoaded() && !cvFallbackLoaded_.load(std::memory_order_acquire)) {
                    loaded_.store(false, std::memory_order_release);
                }
                return false;
            }
            const auto& sh = ortOutputsScratch_[0].shape;
            const int outSizes[3] = {
                static_cast<int>(sh[0]),
                static_cast<int>(sh[1]),
                static_cast<int>(sh[2])
            };
            const cv::Mat out(3, outSizes, CV_32F,
                              const_cast<float*>(ortOutputsScratch_[0].data));
            decodeOutput(out, lb, static_cast<float>(frameW), static_cast<float>(frameH), cfg1,
                         boxesScratch_, confidencesScratch_, keepScratch_, out1);
            applyCropOffset(out1);
            if (cfg2 && out2) {
                decodeOutput(out, lb, static_cast<float>(frameW), static_cast<float>(frameH), *cfg2,
                             boxesScratch_, confidencesScratch_, keepScratch_, *out2);
                applyCropOffset(*out2);
            }
            return true;
        }

        if (!cvFallbackLoaded_.load(std::memory_order_acquire)) {
            ofLogError("Detector") << fnTag << " neither ORT nor OpenCV DNN fallback is loaded";
            loaded_.store(false, std::memory_order_release);
            return false;
        }

        const int blobDims[4] = {1, 3, inputSize, inputSize};
        const cv::Mat blobView(4, blobDims, CV_32F, tls.blobData.data());
        net_.setInput(blobView);
        const cv::Mat out = net_.forward();
        decodeOutput(out, lb, static_cast<float>(frameW), static_cast<float>(frameH), cfg1,
                     boxesScratch_, confidencesScratch_, keepScratch_, out1);
        applyCropOffset(out1);
        if (cfg2 && out2) {
            decodeOutput(out, lb, static_cast<float>(frameW), static_cast<float>(frameH), *cfg2,
                         boxesScratch_, confidencesScratch_, keepScratch_, *out2);
            applyCropOffset(*out2);
        }
        return true;
    } catch (const cv::Exception& e) {
        ofLogError("Detector") << fnTag << " failed: " << e.what();
    } catch (const std::exception& e) {
        ofLogError("Detector") << fnTag << " failed (std): " << e.what();
    }
    out1.clear();
    if (out2) out2->clear();
    return false;
}

} // namespace bv
