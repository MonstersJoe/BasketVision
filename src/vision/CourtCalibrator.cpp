// CourtCalibrator.cpp - Line-by-line C++ port of tools/calib_seq5.py.
//
// Suggested reading order: geometry (buildGeo) -> prep/inferKeypoints -> paintMask ->
//                          laneMask*/iouRoi -> nelderMead8/refine -> calibrate.
//
// All numerical constants, thresholds, cost weights, and Nelder-Mead parameters come
// directly from the Python reference implementation; each section notes the
// corresponding Python line numbers - check against the original before modifying.
//
// Hard constraints:
//   * No GL calls (this file only includes OpenCV + ofPixels types)
//   * Never throws (catches cv::Exception / std::exception at boundaries)
//   * No extra external libraries (Nelder-Mead is self-contained; JSON uses a minimal scanner)

#define _CRT_SECURE_NO_WARNINGS   // std::getenv (used only to read BV_PERSON_ONNX)

#include "CourtCalibrator.h"

#include "core/PathUtil.h"
#include "ofFileUtils.h"
#include "ofLog.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace bv {
namespace {

using SteadyClock = std::chrono::steady_clock;

// Python module-level constants
constexpr int   kW      = 896;            // W
constexpr int   kHt     = 512;            // H
constexpr int   kStride = 4;              // STRIDE
constexpr int   kHMCols = kW / kStride;   // 224
constexpr int   kHMRows = kHt / kStride;  // 128
constexpr int   kPadValue = 114;          // Gray letterbox padding
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};   // MEAN
constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};   // STD
constexpr float kVisThr  = 0.60f;         // CourtKP.run(thr=.60) - Python's fixed threshold
constexpr int   kMinKeypoints = 6;        // calibrate(): len(ipts) < 6 -> fail

// Adaptive threshold ladder: matches Python bitwise when 0.60 suffices; relaxes step-by-step
// otherwise. On low-angle / partial-court shots, 0.60 can yield as few as 4 keypoints.
constexpr float kVisLadder[]      = {kVisThr, 0.50f, 0.45f, 0.40f, 0.35f};
constexpr float kLowConfidenceThr = 0.50f;  // threshold < 0.5 -> mark result lowConfidence

constexpr double kRansacThresh = 12.0;    // findHomography(..., cv2.RANSAC, 12.)
constexpr float  kPersonConf   = 0.30f;   // People(conf=.30)
constexpr float  kPersonNms    = 0.45f;

double msSince(const SteadyClock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

// Minimal JSON number reader: finds "key": number in a flat object (enough for courts/*.json).
bool jsonNumber(const std::string& text, const char* key, double& out) {
    const std::string needle = std::string("\"") + key + "\"";
    std::size_t       pos    = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        std::size_t p = pos + needle.size();
        while (p < text.size() &&
               (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) {
            ++p;
        }
        if (p < text.size() && text[p] == ':') {
            ++p;
            while (p < text.size() &&
                   (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) {
                ++p;
            }
            char*        end = nullptr;
            const double v   = std::strtod(text.c_str() + p, &end);
            if (end != nullptr && end != text.c_str() + p && std::isfinite(v)) {
                out = v;
                return true;
            }
        }
        pos += needle.size();
    }
    return false;
}

// ofPixels -> cv::Mat(BGR). Equivalent to toBgr in Detector.cpp (duplicated locally
// to avoid exposing an internal Detector helper as a public symbol).
bool toBgr(const ofPixels& frame, cv::Mat& bgr) {
    if (!frame.isAllocated()) {
        ofLogError("CourtCalibrator") << "calibrate(): ofPixels not allocated / empty frame";
        return false;
    }
    const int w   = static_cast<int>(frame.getWidth());
    const int h   = static_cast<int>(frame.getHeight());
    const int nch = static_cast<int>(frame.getNumChannels());

    const unsigned char* data = frame.getData();
    if (w <= 0 || h <= 0 || data == nullptr || nch <= 0) {
        ofLogError("CourtCalibrator") << "calibrate(): empty ofPixels (" << w << "x" << h
                                      << ", channels=" << nch << ")";
        return false;
    }

    const ofPixelFormat fmt = frame.getPixelFormat();
    cv::Mat             raw(h, w, CV_8UC(nch), const_cast<unsigned char*>(data));

    if (nch == 3) {
        if (fmt == OF_PIXELS_BGR) {
            bgr = raw;                                  // Already BGR, zero-copy
        } else {
            cv::cvtColor(raw, bgr, cv::COLOR_RGB2BGR);  // oF default is RGB
        }
    } else if (nch == 4) {
        cv::cvtColor(raw, bgr, (fmt == OF_PIXELS_BGRA) ? cv::COLOR_BGRA2BGR
                                                       : cv::COLOR_RGBA2BGR);
    } else if (nch == 1) {
        cv::cvtColor(raw, bgr, cv::COLOR_GRAY2BGR);
    } else {
        ofLogError("CourtCalibrator") << "calibrate(): unsupported channel count " << nch;
        return false;
    }
    return true;
}

// prep(): uniform resize + centered gray padding -> RGB -> /255 -> normalize -> NCHW.
//   Python:
//     r = min(W/w, H/h); nw, nh = int(round(w*r)), int(round(h*r))
//     left = int(round((W-nw)/2 - .1)); top = int(round((H-nh)/2 - .1))
struct Prep {
    cv::Mat blob;
    float   r    = 1.f;
    int     left = 0;
    int     top  = 0;
};

struct CalibNormLuts {
    std::array<float, 256> ch[3]{};

    CalibNormLuts() {
        constexpr double kInv255 = 1.0 / 255.0;
        for (int c = 0; c < 3; ++c) {
            const float m = kMean[c];
            const float s = kStd[c];
            for (int i = 0; i < 256; ++i) {
                const float f = static_cast<float>(static_cast<double>(i) * kInv255);
                ch[c][static_cast<std::size_t>(i)] = (f - m) / s;
            }
        }
    }
};

const CalibNormLuts& calibNormLuts() {
    static const CalibNormLuts luts;
    return luts;
}

bool prep(const cv::Mat& bgr, Prep& out) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        ofLogError("CourtCalibrator") << "prep(): expected 8-bit BGR, got type " << bgr.type();
        return false;
    }
    const int w = bgr.cols;
    const int h = bgr.rows;

    const double r  = std::min(static_cast<double>(kW) / w, static_cast<double>(kHt) / h);
    const int    nw = std::clamp(static_cast<int>(std::nearbyint(w * r)), 1, kW);
    const int    nh = std::clamp(static_cast<int>(std::nearbyint(h * r)), 1, kHt);

    cv::Mat res;
    cv::resize(bgr, res, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);

    const int left = std::clamp(static_cast<int>(std::nearbyint((kW - nw) / 2.0 - .1)), 0, kW - nw);
    const int top  = std::clamp(static_cast<int>(std::nearbyint((kHt - nh) / 2.0 - .1)), 0, kHt - nh);
    const int rightStart = left + nw;
    const int botStart   = top + nh;

    int sz[4] = {1, 3, kHt, kW};
    out.blob  = cv::Mat(4, sz, CV_32F);
    out.r     = static_cast<float>(r);
    out.left  = left;
    out.top   = top;

    const CalibNormLuts& luts = calibNormLuts();
    const float* lutR = luts.ch[0].data();
    const float* lutG = luts.ch[1].data();
    const float* lutB = luts.ch[2].data();
    const float  padR = lutR[kPadValue];
    const float  padG = lutG[kPadValue];
    const float  padB = lutB[kPadValue];

    float* dstR = out.blob.ptr<float>(0, 0);
    float* dstG = out.blob.ptr<float>(0, 1);
    float* dstB = out.blob.ptr<float>(0, 2);

    const std::size_t topElems = static_cast<std::size_t>(top) * static_cast<std::size_t>(kW);
    if (topElems > 0) {
        std::fill_n(dstR, topElems, padR);
        std::fill_n(dstG, topElems, padG);
        std::fill_n(dstB, topElems, padB);
    }
    const std::size_t botElems = static_cast<std::size_t>(kHt - botStart) * static_cast<std::size_t>(kW);
    if (botElems > 0) {
        const std::size_t botOff = static_cast<std::size_t>(botStart) * static_cast<std::size_t>(kW);
        std::fill_n(dstR + botOff, botElems, padR);
        std::fill_n(dstG + botOff, botElems, padG);
        std::fill_n(dstB + botOff, botElems, padB);
    }

    const std::size_t rightElems = static_cast<std::size_t>(kW - rightStart);
    for (int y = 0; y < nh; ++y) {
        const uchar* srow = res.ptr<uchar>(y);
        const std::size_t rowOff = static_cast<std::size_t>(top + y) * static_cast<std::size_t>(kW);
        float* rowR = dstR + rowOff;
        float* rowG = dstG + rowOff;
        float* rowB = dstB + rowOff;
        if (left > 0) {
            std::fill_n(rowR, static_cast<std::size_t>(left), padR);
            std::fill_n(rowG, static_cast<std::size_t>(left), padG);
            std::fill_n(rowB, static_cast<std::size_t>(left), padB);
        }
        float* outR = rowR + left;
        float* outG = rowG + left;
        float* outB = rowB + left;
        for (int x = 0; x < nw; ++x) {
            const int k = x * 3;
            outB[x] = lutB[srow[k]];
            outG[x] = lutG[srow[k + 1]];
            outR[x] = lutR[srow[k + 2]];
        }
        if (rightElems > 0) {
            std::fill_n(rowR + rightStart, rightElems, padR);
            std::fill_n(rowG + rightStart, rightElems, padG);
            std::fill_n(rowB + rightStart, rightElems, padB);
        }
    }
    return true;
}

int argmaxHeatmap(const float* hk, int n) noexcept {
    int   bestIdx = 0;
    float bestVal = std::isfinite(hk[0]) ? hk[0] : -std::numeric_limits<float>::infinity();
    int   i       = 1;
#if defined(__AVX2__)
    __m256 vBest = _mm256_set1_ps(bestVal);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(hk + i);
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vBest, _CMP_GT_OQ));
        if (mask != 0) {
            for (int lane = 0; lane < 8; ++lane) {
                if ((mask & (1 << lane)) == 0) continue;
                const float val = hk[i + lane];
                if (std::isfinite(val) && val > bestVal) {
                    bestVal = val;
                    bestIdx = i + lane;
                }
            }
            vBest = _mm256_set1_ps(bestVal);
        }
    }
#endif
    for (; i < n; ++i) {
        const float val = hk[i];
        if (std::isfinite(val) && val > bestVal) {
            bestVal = val;
            bestIdx = i;
        }
    }
    return bestIdx;
}

} // namespace

namespace detail {

bool allFinite3x3(const cv::Mat& m) {
    if (m.empty() || m.rows != 3 || m.cols != 3 || m.type() != CV_64F) {
        return false;
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(m.at<double>(r, c))) {
                return false;
            }
        }
    }
    return true;
}

bool invertHomography3x3(const cv::Mat& src, cv::Mat& dst) {
    if (!allFinite3x3(src)) {
        return false;
    }
    const double det = cv::determinant(src);
    if (!std::isfinite(det) || std::abs(det) <= 1e-12) {
        return false;
    }
    cv::Mat inv;
    const double luDet = cv::invert(src, inv, cv::DECOMP_LU);
    if (!std::isfinite(luDet) || std::abs(luDet) <= 1e-12 || !allFinite3x3(inv)) {
        const double svdCond = cv::invert(src, inv, cv::DECOMP_SVD);
        if (!std::isfinite(svdCond) || svdCond <= 1e-12 || !allFinite3x3(inv)) {
            return false;
        }
    }
    if (inv.type() != CV_64F) {
        inv.convertTo(inv, CV_64F);
    }
    if (!allFinite3x3(inv)) {
        return false;
    }
    dst = std::move(inv);
    return true;
}

} // namespace detail

void CalibDebug::clear() {
    *this = CalibDebug();
}

void CourtCalibrator::buildGeo() {
    // court_vertices() / lane_quads() (Python lines 34..47)
    Geo& g = geo_;
    g.PL   = (g.WD - g.paintW) * 0.5;
    g.PR   = g.WD - g.PL;

    const double c = g.WD * 0.5;

    g.vertices.clear();
    g.vertices.reserve(33);
    auto add = [&g](double x, double y) {
        g.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y));
    };

    add(0.0, 0.0);
    add(0.0, g.baseOff);
    add(0.0, g.PL);
    add(0.0, g.PR);
    add(0.0, g.WD - g.baseOff);
    add(0.0, g.WD);
    add(g.baseKey, g.baseOff);
    add(g.basket, c);
    add(g.baseKey, g.WD - g.baseOff);
    add(g.ftLine, g.PL);
    add(g.ftLine, c);
    add(g.ftLine, g.PR);
    add(g.tpCenterX, c);
    add(g.tpCornerX, 0.0);
    add(g.tpCornerX, g.WD);

    add(g.L * 0.5, 0.0);
    add(g.L * 0.5, c);
    add(g.L * 0.5, g.WD);

    // (L, WD) - left: 15 mirrored vertices (note: uses the first 15 already stored as float)
    for (int i = 0; i < 15; ++i) {
        const double x = g.L - static_cast<double>(g.vertices[static_cast<std::size_t>(i)].x);
        const double y = g.WD - static_cast<double>(g.vertices[static_cast<std::size_t>(i)].y);
        add(x, y);
    }

    g.laneQuads.clear();
    g.laneQuads.push_back({cv::Point2f(0.f, static_cast<float>(g.PL)),
                           cv::Point2f(static_cast<float>(g.ftLine), static_cast<float>(g.PL)),
                           cv::Point2f(static_cast<float>(g.ftLine), static_cast<float>(g.PR)),
                           cv::Point2f(0.f, static_cast<float>(g.PR))});
    g.laneQuads.push_back(
        {cv::Point2f(static_cast<float>(g.L), static_cast<float>(g.PL)),
         cv::Point2f(static_cast<float>(g.L - g.ftLine), static_cast<float>(g.PL)),
         cv::Point2f(static_cast<float>(g.L - g.ftLine), static_cast<float>(g.PR)),
         cv::Point2f(static_cast<float>(g.L), static_cast<float>(g.PR))});

    // CC: four court corners; order must match Python exactly
    g.cc                    = cv::Mat(4, 1, CV_32FC2);
    g.cc.at<cv::Point2f>(0) = cv::Point2f(0.f, 0.f);
    g.cc.at<cv::Point2f>(1) = cv::Point2f(static_cast<float>(g.L), 0.f);
    g.cc.at<cv::Point2f>(2) = cv::Point2f(static_cast<float>(g.L), static_cast<float>(g.WD));
    g.cc.at<cv::Point2f>(3) = cv::Point2f(0.f, static_cast<float>(g.WD));
}

bool CourtCalibrator::loadCourtJson(const std::string& path) {
    std::error_code ec;
    std::filesystem::path fsPath;
    if (!pathutil::makeFsPath(path, fsPath) || !std::filesystem::is_regular_file(fsPath, ec) || ec) {
        ofLogWarning("CourtCalibrator") << "court json not found: '" << path
                                        << "' (using Python's NBA constants)";
        return false;
    }
    const std::uintmax_t sz = std::filesystem::file_size(fsPath, ec);
    if (ec || sz > 4u * 1024u * 1024u) {
        ofLogWarning("CourtCalibrator") << "court json exceeds max size: '" << path << "'";
        return false;
    }
    std::ifstream f(fsPath, std::ios::binary);
    if (!f) {
        ofLogWarning("CourtCalibrator") << "court json not found: '" << path
                                        << "' (using Python's NBA constants)";
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    Geo next = geo_;
    bool dimsOk = true;
    auto readPos = [&](const char* key, double& dst) {
        double v = 0.0;
        if (jsonNumber(text, key, v)) {
            if (std::isfinite(v) && v > 0.0) dst = v;
            else dimsOk = false;
        }
    };
    auto readNonNeg = [&](const char* key, double& dst) {
        double v = 0.0;
        if (jsonNumber(text, key, v)) {
            if (std::isfinite(v) && v >= 0.0) dst = v;
            else dimsOk = false;
        }
    };
    readPos("length", next.L);
    readPos("width", next.WD);
    readPos("paintWidth", next.paintW);
    readPos("paintDepth", next.ftLine);
    readNonNeg("cornerThreeDist", next.baseOff);
    readPos("rimToBaseline", next.basket);
    readPos("centerCircleRadius", next.ftR);
    // The three constants below are hardcoded in Python and absent from JSON; override if present, else keep defaults.
    readPos("baseKey", next.baseKey);
    readPos("tpCornerX", next.tpCornerX);
    readPos("tpCenterX", next.tpCenterX);
    readPos("tp_corner_x", next.tpCornerX);
    readPos("tp_center_x", next.tpCenterX);

    if (!dimsOk || !(next.L > 0.0 && next.WD > 0.0 && next.paintW > 0.0 && next.paintW < next.WD &&
                     next.ftLine > 0.0 && next.ftLine < next.L && next.baseOff * 2.0 < next.WD &&
                     next.basket > 0.0 && next.basket < next.L)) {
        ofLogWarning("CourtCalibrator") << "court json has invalid/out-of-range dimensions: '" << path
                                        << "' (keeping defaults)";
        return false;
    }
    geo_ = std::move(next);

    ofLogNotice("CourtCalibrator") << "court '" << path << "': L=" << geo_.L << " WD=" << geo_.WD
                                   << " paint=" << geo_.paintW << "x" << geo_.ftLine
                                   << " baseOff=" << geo_.baseOff << " basket=" << geo_.basket;
    return true;
}

bool CourtCalibrator::loadDetector(const std::string& keypointOnnxPath) {
    detector_.reset();
    detectorOk_.store(false, std::memory_order_release);

    std::vector<std::string> candidates;
    if (const char* env = std::getenv("BV_PERSON_ONNX")) {
        if (env[0] != '\0') {
            candidates.emplace_back(env);
        }
    }
    const std::size_t slash = keypointOnnxPath.find_last_of("\\/");
    if (slash != std::string::npos) {
        candidates.push_back(keypointOnnxPath.substr(0, slash + 1) + "yolov8n.onnx");
    }
    candidates.push_back(ofToDataPath("models/yolov8n.onnx", true));

    for (const std::string& p : candidates) {
        std::filesystem::path probeFs;
        std::error_code probeEc;
        if (!pathutil::resolveExistingFsPath(p, probeFs) ||
            !std::filesystem::is_regular_file(probeFs, probeEc) || probeEc) {
            continue;
        }

        auto           det = std::make_unique<Detector>();
        DetectorConfig cfg;
        cfg.conf      = kPersonConf;   // Python People(conf=.30)
        cfg.nms       = kPersonNms;
        cfg.classId   = 0;             // person
        cfg.inputSize = 640;
        if (det->load(p, cfg)) {
            detector_ = std::move(det);
            detectorOk_.store(true, std::memory_order_release);
            ofLogNotice("CourtCalibrator") << "person detector: '" << p << "'";
            return true;
        }
    }
    ofLogWarning("CourtCalibrator")
        << "no person detector (yolov8n.onnx); player exclusion disabled "
           "(IoU will be computed on the raw paint mask)";
    return false;
}

const char* CourtCalibrator::backendNameLocked() const noexcept {
    if (ort_.backend() != InferenceBackend::None) return ort_.backendName();
    if (cvFallbackLoaded_.load(std::memory_order_acquire)) return "OpenCV-DNN-CPU";
    return "None";
}

const char* CourtCalibrator::backendName() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return backendNameLocked();
}

CalibDebug CourtCalibrator::debug() const {
    std::lock_guard<std::mutex> lock(mutex_);
    CalibDebug copy    = debug_;
    copy.H0            = debug_.H0.clone();
    copy.HcourtToImage = debug_.HcourtToImage.clone();
    return copy;
}

cv::Mat CourtCalibrator::courtToImage() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return debug_.HcourtToImage.clone();
}

bool CourtCalibrator::load(const std::string& keypointOnnxPath,
                           const std::string& courtJsonPath) {
    std::lock_guard<std::mutex> lock(mutex_);
    loaded_.store(false, std::memory_order_release);
    detectorOk_.store(false, std::memory_order_release);
    cvFallbackLoaded_.store(false, std::memory_order_release);
    detector_.reset();
    debug_.clear();

    if (keypointOnnxPath.empty()) {
        ofLogError("CourtCalibrator") << "load(): empty keypoint model path";
        return false;
    }

    // 1) Geometry (build first so no partial state remains if a later step fails)
    geo_ = Geo();
    if (!courtJsonPath.empty()) {
        loadCourtJson(courtJsonPath);
    } else {
        ofLogWarning("CourtCalibrator") << "load(): empty court json path, using NBA defaults";
    }
    buildGeo();

    // 2) Keypoint model (prefer ONNX Runtime CUDA -> CPU, fall back to OpenCV DNN CPU)
    try {
        ort_.reset();
        net_ = cv::dnn::Net();
        if (!ort_.load(keypointOnnxPath, "CourtCalibrator")) {
            std::filesystem::path fsPath;
            const std::string cvPath = pathutil::resolveExistingFsPath(keypointOnnxPath, fsPath)
                                           ? pathutil::toNarrowOpenCvPath(fsPath)
                                           : keypointOnnxPath;
            net_ = cv::dnn::readNetFromONNX(cvPath);
            if (net_.empty()) {
                ofLogError("CourtCalibrator") << "readNetFromONNX returned an empty net for '"
                                              << keypointOnnxPath << "'";
                net_ = cv::dnn::Net();
                return false;
            }
            net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            cvFallbackLoaded_.store(true, std::memory_order_release);
        }
    } catch (const cv::Exception& e) {
        ofLogError("CourtCalibrator") << "readNetFromONNX failed for '" << keypointOnnxPath
                                      << "': " << e.what();
        net_ = cv::dnn::Net();
        return false;
    } catch (const std::exception& e) {
        ofLogError("CourtCalibrator") << "readNetFromONNX failed (std) for '" << keypointOnnxPath
                                      << "': " << e.what();
        net_ = cv::dnn::Net();
        return false;
    }

    // 3) Person detector (optional; OrtSessionRunner::load already validates & pre-warms CUDA)
    loadDetector(keypointOnnxPath);

    loaded_.store(true, std::memory_order_release);
    ofLogNotice("CourtCalibrator") << "loaded keypoints '" << keypointOnnxPath << "' ["
                                   << backendNameLocked()
                                   << (ort_.isLoaded() ? (std::string("/") + ort_.precisionName()) : std::string())
                                   << "] (33 kp, "
                                   << kW << "x" << kHt << " input)";
    return true;
}

// First half of CourtKP.run(): forward pass + per-channel argmax -> x = hx*4, y = hy*4
// -> un-letterbox. Retain all 33 channel probabilities so selectKeypoints() can test
// adaptive thresholds with only a single forward pass.
bool CourtCalibrator::inferKeypointsLocked(const cv::Mat& bgr, std::vector<KpObs>& obs) {
    obs.clear();

    Prep p;
    if (!prep(bgr, p)) {
        return false;
    }

    auto decodeHeatmaps = [&](const float* hmPtr, const float* visPtr) {
        const int    fw = bgr.cols;
        const int    fh = bgr.rows;
        const double r  = static_cast<double>(p.r);

        obs.resize(static_cast<std::size_t>(kNumKp));
        for (int k = 0; k < kNumKp; ++k) {
            KpObs& o = obs[static_cast<std::size_t>(k)];

            o.prob = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(visPtr[k]))));

            const float* hk      = hmPtr + static_cast<std::size_t>(k) * (kHMRows * kHMCols);
            const int    bestIdx = argmaxHeatmap(hk, kHMRows * kHMCols);
            const int    hy      = bestIdx / kHMCols;
            const int    hx      = bestIdx % kHMCols;

            o.x      = static_cast<float>((hx * kStride - p.left) / r);
            o.y      = static_cast<float>((hy * kStride - p.top) / r);
            o.inside = (o.x >= 0.f && o.x < fw && o.y >= 0.f && o.y < fh);
        }
    };

    if (ort_.isLoaded()) {
        OrtOutputGuard outGuard(ort_);
        const int64_t inDims[4] = {1, 3, kHt, kW};
        const std::size_t inCount =
            static_cast<std::size_t>(3) * static_cast<std::size_t>(kHt) * static_cast<std::size_t>(kW);
        if (!ort_.runFloat(p.blob.ptr<float>(0), inCount, inDims, 4, {},
                           ortOutputsScratch_, "CourtCalibrator")) {
            if (!ort_.isLoaded() && !cvFallbackLoaded_.load(std::memory_order_acquire)) {
                loaded_.store(false, std::memory_order_release);
            }
            return false;
        }
        const float* hmPtr  = nullptr;
        const float* visPtr = nullptr;
        for (const OrtTensorView& v : ortOutputsScratch_) {
            if (!v.data) continue;
            if (v.shape.size() == 4 && v.shape[0] == 1 && v.shape[1] == kNumKp &&
                v.shape[2] == kHMRows && v.shape[3] == kHMCols) {
                hmPtr = v.data;
            } else if (!v.shape.empty() && v.shape.size() <= 3) {
                int64_t prod = 1;
                bool valid = true;
                for (int64_t d : v.shape) {
                    if (d <= 0 || d > kNumKp / prod) {
                        valid = false;
                        break;
                    }
                    prod *= d;
                }
                if (valid && prod == kNumKp) visPtr = v.data;
            }
        }
        if (!hmPtr || !visPtr) {
            ofLogError("CourtCalibrator") << "unexpected ORT keypoint output tensor shapes";
            return false;
        }
        decodeHeatmaps(hmPtr, visPtr);
        return true;
    }

    if (!cvFallbackLoaded_.load(std::memory_order_acquire)) {
        ofLogError("CourtCalibrator") << "neither ORT nor OpenCV DNN fallback is loaded";
        loaded_.store(false, std::memory_order_release);
        return false;
    }

    std::vector<cv::Mat>    outs;
    std::vector<cv::String> names;
    try {
        net_.setInput(p.blob);
        names = net_.getUnconnectedOutLayersNames();
        net_.forward(outs, names);
    } catch (const cv::Exception& e) {
        ofLogError("CourtCalibrator") << "keypoint forward failed: " << e.what();
        return false;
    }

    // Identify outputs by shape: heatmaps is (1,33,128,224), visibility is (1,33).
    const cv::Mat* hm  = nullptr;
    const cv::Mat* vis = nullptr;
    for (const cv::Mat& m : outs) {
        if (m.dims == 4 && m.size[1] == kNumKp && m.size[2] == kHMRows && m.size[3] == kHMCols) {
            hm = &m;
        } else if (m.total() == static_cast<std::size_t>(kNumKp) && m.dims <= 3) {
            vis = &m;
        }
    }
    if (hm == nullptr || vis == nullptr) {
        std::ostringstream s;
        for (const cv::Mat& m : outs) {
            s << " [" << m.dims << "d " << m.size[0];
            for (int i = 1; i < m.dims; ++i) {
                s << "x" << m.size[i];
            }
            s << "]";
        }
        ofLogError("CourtCalibrator") << "unexpected keypoint model outputs:" << s.str()
                                      << " (expected heatmaps (1,33,128,224) + visibility (1,33))";
        return false;
    }
    if (!hm->isContinuous() || !vis->isContinuous()) {
        ofLogError("CourtCalibrator") << "keypoint outputs are not continuous";
        return false;
    }

    decodeHeatmaps(hm->ptr<float>(0), vis->ptr<float>(0));
    return true;
}

int CourtCalibrator::countKeypoints(const std::vector<KpObs>& obs, float visThreshold) {
    int n = 0;
    for (const KpObs& o : obs) {
        if (o.prob >= visThreshold && o.inside) {
            ++n;
        }
    }
    return n;
}

// Filter keypoints by threshold while preserving ascending k to match court_vertices().
void CourtCalibrator::selectKeypoints(const std::vector<KpObs>& obs, float visThreshold,
                                      std::vector<cv::Point2f>& ipts,
                                      std::vector<cv::Point2f>& cpts) const {
    ipts.clear();
    cpts.clear();
    for (std::size_t k = 0; k < obs.size(); ++k) {
        const KpObs& o = obs[k];
        if (o.prob < visThreshold || !o.inside) {
            continue;
        }
        ipts.emplace_back(o.x, o.y);
        cpts.push_back(geo_.vertices[k]);
    }
}

// calibrate() (Python lines 211..249)
CalibResult CourtCalibrator::calibrate(const ofPixels& frame) {
    std::lock_guard<std::mutex> lock(mutex_);
    CalibResult r;
    debug_.clear();

    if (!loaded_.load(std::memory_order_acquire)) {
        ofLogError("CourtCalibrator") << "calibrate() called before a successful load()";
        return r;
    }

    const auto tAll = SteadyClock::now();
    const char* stage = "start";

    try {
        cv::Mat bgr;
        if (!toBgr(frame, bgr)) {
            return r;
        }
        const int fw = bgr.cols;
        const int fh = bgr.rows;

        // Single forward pass yields 33 channel probabilities; walk the 0.60 -> 0.35 ladder
        // so low-angle / partial-court shots can relax until >= 6 keypoints are found.
        stage = "keypoints";
        const auto         tKp = SteadyClock::now();
        std::vector<KpObs> obs;
        if (!inferKeypointsLocked(bgr, obs)) {
            return r;
        }
        debug_.keypointMs     = msSince(tKp);
        debug_.keypointsAt060 = countKeypoints(obs, kVisLadder[0]);

        float                    usedThr = kVisLadder[0];
        std::vector<cv::Point2f> ipts, cpts;
        for (const float thr : kVisLadder) {
            usedThr = thr;
            selectKeypoints(obs, thr, ipts, cpts);
            if (static_cast<int>(ipts.size()) >= kMinKeypoints) {
                break;
            }
        }
        debug_.keypointsRaw = static_cast<int>(ipts.size());
        debug_.imagePts     = ipts;
        debug_.courtPts     = cpts;
        r.keypoints         = static_cast<int>(ipts.size());
        r.visThreshold      = usedThr;
        r.lowConfidence     = usedThr < kLowConfidenceThr;
        if (r.lowConfidence) {
            ofLogWarning("CourtCalibrator")
                << "visibility threshold lowered to " << usedThr << " (" << ipts.size()
                << " keypoints) -> lowConfidence; downstream must flag this frame";
        }

        if (ipts.size() < static_cast<std::size_t>(kMinKeypoints)) {
            ofLogWarning("CourtCalibrator") << "only " << ipts.size() << " keypoints even at thr="
                                            << usedThr << " (need >= " << kMinKeypoints << ")";
            debug_.totalMs = msSince(tAll);
            return r;
        }

        stage = "ransac";
        // Point sets -> CV_32FC2 (matches Python np.float32)
        const int n = static_cast<int>(ipts.size());
        cv::Mat   ptsCam(n, 1, CV_32FC2, const_cast<cv::Point2f*>(cpts.data()));
        cv::Mat   ptsImg(n, 1, CV_32FC2, const_cast<cv::Point2f*>(ipts.data()));

        cv::Mat mask;
        cv::Mat H0 = cv::findHomography(ptsCam, ptsImg, cv::RANSAC, kRansacThresh, mask);
        if (H0.empty()) {
            ofLogWarning("CourtCalibrator") << "findHomography returned an empty matrix";
            debug_.totalMs = msSince(tAll);
            return r;
        }
        H0.convertTo(H0, CV_64F);
        if (!detail::allFinite3x3(H0)) {
            ofLogWarning("CourtCalibrator") << "findHomography produced non-finite entries";
            debug_.totalMs = msSince(tAll);
            return r;
        }

        const int inl        = cv::countNonZero(mask);
        r.inliers            = inl;
        debug_.inliers       = inl;
        const double kpRms   = (inl > 0) ? inlierReprojRms(cpts, ipts, mask, H0) : 999.0;
        r.kpRmsPx            = static_cast<float>(kpRms);
        debug_.kpRmsBeforePx = r.kpRmsPx;
        debug_.kpMeanBeforePx = static_cast<float>(meanReprojErr(cpts, ipts, H0));

        stage = "detect";
        std::vector<cv::Rect2f> people;
        if (detectorOk_.load(std::memory_order_acquire) && detector_) {
            const auto                   tDet = SteadyClock::now();
            const std::vector<Detection> dets = detector_->detect(frame);
            people.reserve(dets.size());
            for (const Detection& d : dets) {
                people.emplace_back(d.box.x, d.box.y, d.box.width, d.box.height);
            }
            debug_.detectMs    = msSince(tDet);
            debug_.peopleBoxes = static_cast<int>(dets.size());
            debug_.detectorOk  = true;
        }

        stage = "paintmask";
        PaintOut po;
        {
            const auto    tSeg = SteadyClock::now();
            const cv::Mat hint = laneMaskFull(H0, fw, fh);
            po                 = paintMask(bgr, people, &hint);
            debug_.segmentMs   = msSince(tSeg);
        }
        debug_.paintable = po.paintable;
        debug_.roi       = po.roi;

        cv::Mat     H1    = H0;
        std::string mode  = "line";
        double      score = kpRms;

        if (po.paintable && po.roi.width > 1 && po.roi.height > 1) {
            stage = "refine";
            H1    = refineHomographyWithPaint(H0, po, cpts, ipts, score);
            mode  = "iou";
        }

        stage                 = "final";
        debug_.kpMeanAfterPx  = static_cast<float>(meanReprojErr(cpts, ipts, H1));
        debug_.kpRmsAfterPx   = static_cast<float>(inlierReprojRms(cpts, ipts, mask, H1));

        cv::Mat imgToCourt;
        cv::Mat H0inv;
        if (!detail::invertHomography3x3(H1, imgToCourt) ||
            !detail::invertHomography3x3(H0, H0inv) ||
            !std::isfinite(score)) {
            ofLogWarning("CourtCalibrator")
                << "singular or non-finite homography; rejecting calibration";
            debug_.totalMs = msSince(tAll);
            return r;
        }

        debug_.HcourtToImage = H1.clone();       // Python convention: court -> image
        debug_.H0            = H0inv;

        r.ok      = true;
        r.H       = imgToCourt;
        r.mode    = mode;
        r.score   = static_cast<float>(score);
        r.inliers = inl;
        debug_.totalMs = msSince(tAll);
        return r;
    } catch (const cv::Exception& e) {
        ofLogError("CourtCalibrator") << "calibrate() failed at stage [" << stage << "]: " << e.what();
        debug_.totalMs = msSince(tAll);
        return CalibResult();
    } catch (const std::exception& e) {
        ofLogError("CourtCalibrator") << "calibrate() failed (std): " << e.what();
        debug_.totalMs = msSince(tAll);
        return CalibResult();
    }
}

} // namespace bv
