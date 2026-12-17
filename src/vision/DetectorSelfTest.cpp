// DetectorSelfTest.cpp - D-01..D-07, see header comments in DetectorSelfTest.h.
//
// Reference counts (Python + same yolov8n.onnx, conf=0.25, NMS=0.45, 640x640):
//     frame  809 -> 10 persons
//     frame  850 -> 15
//     frame  900 -> 18
//     frame 1000 -> 10
//     frame 1100 -> 13
// Video: 1280x720 @ 29.97fps, 1799 frames.
//
// Pure CPU, no GL, no window. All failures return via result entries without throwing.

#define _CRT_SECURE_NO_WARNINGS   // std::getenv, used only to read BV_DATA_DIR

#include "DetectorSelfTest.h"

#include "Detector.h"
#include "FootLocator.h"
#include "core/FrameCache.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace bv {
namespace {

namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;

// Reference frame indices (0-based, sequential cv::VideoCapture read index) and Python person counts.
struct FrameRef {
    int index;
    int expected;
};

constexpr FrameRef kRefs[] = {
    { 809,  10},
    { 850,  15},
    { 900,  18},
    {1000,  10},
    {1100,  13},
};
constexpr int kRefCount = static_cast<int>(sizeof(kRefs) / sizeof(kRefs[0]));

constexpr int kTolerance     = 2;     // D-02: allowed tolerance +-2
constexpr int kBlackMaxBoxes = 2;     // D-06: max boxes allowed on an all-black frame
constexpr int kTimingWarmup  = 2;     // D-05: warmup runs (excluded from timing stats)
constexpr int kTimingRuns    = 16;    // D-05: timed iterations
constexpr int kTimingW       = 1920;  // D-05: 1080p input width
constexpr int kTimingH       = 1080;
constexpr int kThreads       = 4;     // D-07: concurrent worker count
constexpr int kCallsPerThread = 3;    // D-07: calls per worker thread

constexpr const char* kModelRel = "models/yolov8n.onnx";
constexpr const char* kVideoRel = "nba_20241212_q02_wide01.mp4";

bool fileExists(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

// Locate files under bin/data. Search order:
//   $BV_DATA_DIR / oF data path (cwd) / beside executable / current working directory.
// Works whether launched from bin/, project root, or double-clicked.
std::string resolveDataFile(const std::string& rel) {
    std::vector<fs::path> candidates;
    if (const char* env = std::getenv("BV_DATA_DIR")) {
        if (env[0] != '\0') {
            candidates.emplace_back(fs::path(env) / rel);
        }
    }
    candidates.emplace_back(fs::path(ofToDataPath(rel, true)));
    candidates.emplace_back(fs::path(ofFilePath::getCurrentExeDir()) / "data" / rel);
    candidates.emplace_back(fs::path(ofFilePath::getCurrentWorkingDirectory()) / "data" / rel);

    for (const auto& c : candidates) {
        if (fileExists(c)) {
            return c.string();
        }
    }
    return candidates[1].string();   // Return oF default path for error diagnostics if missing
}

// cv::Mat(BGR) -> ofPixels(RGB). oF / FrameCache contract uses RGB.
ofPixels toRgbPixels(const cv::Mat& bgr) {
    ofPixels px;
    if (bgr.empty()) {
        return px;
    }
    cv::Mat rgb;
    if (bgr.channels() == 3) {
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    } else if (bgr.channels() == 4) {
        cv::cvtColor(bgr, rgb, cv::COLOR_BGRA2RGB);
    } else if (bgr.channels() == 1) {
        cv::cvtColor(bgr, rgb, cv::COLOR_GRAY2RGB);
    } else {
        return px;
    }
    px.setFromPixels(rgb.data, static_cast<std::size_t>(rgb.cols),
                     static_cast<std::size_t>(rgb.rows), OF_PIXELS_RGB);
    return px;
}

// D-03 criterion: 0 <= x, x+w <= W (with 1e-3 floating-point tolerance)
bool boxInside(const Detection& d, float w, float h) {
    const float x  = d.box.x;
    const float y  = d.box.y;
    const float bw = d.box.width;
    const float bh = d.box.height;
    if (!(bw > 0.f) || !(bh > 0.f)) {
        return false;
    }
    constexpr float eps = 1e-3f;
    return x >= -eps && y >= -eps && x + bw <= w + eps && y + bh <= h + eps;
}

// Check whether two detection lists match field-for-field (D-04 / D-07)
bool sameDetections(const std::vector<Detection>& a, const std::vector<Detection>& b) {
    if (a.size() != b.size() || a.empty()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].classId != b[i].classId || a[i].score != b[i].score ||
            a[i].box.x != b[i].box.x || a[i].box.y != b[i].box.y ||
            a[i].box.width != b[i].box.width || a[i].box.height != b[i].box.height) {
            return false;
        }
    }
    return true;
}

double medianOf(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::string oneLine(const std::string& s) {
    std::string out = s;
    std::replace(out.begin(), out.end(), '\n', ' ');
    return out;
}

} // namespace

std::vector<DetectorTestResult> runDetectorSelfTest() {
    std::vector<DetectorTestResult> results;
    results.reserve(6);

    const std::string modelPath = resolveDataFile(kModelRel);
    const std::string videoPath = resolveDataFile(kVideoRel);

    // Config matching reference numbers: conf=0.25 / NMS=0.45 / 640x640 / classId=0
    DetectorConfig cfg;

    Detector detector;
    const bool loaded = detector.load(modelPath, cfg);

    // Invalid path must return false instead of throwing
    bool badPathRejected = false;
    {
        Detector probe;
        const bool ok = probe.load(modelPath + ".missing.onnx", cfg);
        badPathRejected = (!ok && !probe.isLoaded());
    }

    // D-01
    {
        std::ostringstream s;
        s << "load('" << modelPath << "') backend=" << detector.backendName()
          << " cfg(conf=" << cfg.conf << ", nms=" << cfg.nms
          << ", input=" << cfg.inputSize << ", classId=" << cfg.classId << ") -> isLoaded()="
          << (detector.isLoaded() ? "true" : "false")
          << "; missing path rejected=" << (badPathRejected ? "true" : "false");
        results.push_back({"D-01", "model loads (isLoaded() == true)", s.str(),
                           loaded && detector.isLoaded() && badPathRejected});
    }

    // Video: sequential decode up to last reference frame to avoid seek inaccuracies
    bool videoOk = false;
    int  videoFrames = 0;
    int  vidW = 0;
    int  vidH = 0;
    double videoFps = 0.0;
    std::string videoBackend = "n/a";
    std::vector<cv::Mat> frameBgr(static_cast<std::size_t>(kRefCount));

    if (loaded) {
        try {
            cv::VideoCapture cap;

            // Prefer FFMPEG backend first: the Python reference decodes with FFmpeg, and
            // frame numbers / pixel values are only bitwise comparable with the same decoder
            // (other backends like MSMF use slightly different YUV->RGB rounding, nudging
            // borderline scores). Fall back to default backend if unavailable.
            bool opened = false;
            try {
                opened = cap.open(videoPath, cv::CAP_FFMPEG) && cap.isOpened();
                if (opened) {
                    videoBackend = cap.getBackendName();
                }
            } catch (const cv::Exception&) {
                opened = false;
            }
            if (!opened) {
                cap.release();
                opened = cap.open(videoPath) && cap.isOpened();
                if (opened) {
                    videoBackend = cap.getBackendName() + " (fallback, CAP_FFMPEG unavailable)";
                }
            }

            if (cap.isOpened()) {
                videoFps    = cap.get(cv::CAP_PROP_FPS);
                videoFrames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));

                const int lastIndex = kRefs[kRefCount - 1].index;
                int index = 0;
                cv::Mat f;
                while (index <= lastIndex && cap.read(f)) {
                    if (f.empty()) {
                        break;
                    }
                    if (index == 0) {
                        vidW = f.cols;
                        vidH = f.rows;
                    }
                    for (int k = 0; k < kRefCount; ++k) {
                        if (kRefs[k].index == index) {
                            frameBgr[static_cast<std::size_t>(k)] = f.clone();
                            break;
                        }
                    }
                    ++index;
                }

                videoOk = true;
                for (int k = 0; k < kRefCount; ++k) {
                    if (frameBgr[static_cast<std::size_t>(k)].empty()) {
                        videoOk = false;
                        ofLogError("DetectorSelfTest")
                            << "could not decode reference frame " << kRefs[k].index
                            << " from '" << videoPath << "'";
                    }
                }
            } else {
                ofLogError("DetectorSelfTest") << "cannot open video '" << videoPath << "'";
            }
        } catch (const cv::Exception& e) {
            ofLogError("DetectorSelfTest") << "video decode failed: " << e.what();
            videoOk = false;
        } catch (const std::exception& e) {
            ofLogError("DetectorSelfTest") << "video decode failed (std): " << e.what();
            videoOk = false;
        }

        if (!videoOk) {
            std::vector<fs::path> cacheRoots;
            if (const char* env = std::getenv("BV_DATA_DIR")) {
                if (env[0] != '\0') {
                    cacheRoots.emplace_back(fs::path(env) / "cache");
                }
            }
            cacheRoots.emplace_back(fs::path(ofToDataPath("cache", true)));
            cacheRoots.emplace_back(fs::path(ofFilePath::getCurrentExeDir()) / "data" / "cache");
            cacheRoots.emplace_back(fs::path(ofFilePath::getCurrentWorkingDirectory()) / "data" / "cache");

            for (const fs::path& root : cacheRoots) {
                const std::string cacheDir = FrameCache::cacheDirFor(root.string(), videoPath);
                FrameCache cache;
                if (!cache.open(cacheDir)) {
                    continue;
                }
                bool cacheOk = true;
                ofPixels px;
                for (int k = 0; k < kRefCount; ++k) {
                    if (!cache.readFrame(kRefs[k].index, px) ||
                        px.getWidth() == 0 || px.getHeight() == 0 || px.getNumChannels() != 3) {
                        cacheOk = false;
                        ofLogError("DetectorSelfTest")
                            << "could not read reference frame " << kRefs[k].index
                            << " from FrameCache '" << cacheDir << "'";
                        break;
                    }
                    const cv::Mat rgbMat(static_cast<int>(px.getHeight()),
                                         static_cast<int>(px.getWidth()),
                                         CV_8UC3, px.getData());
                    cv::cvtColor(rgbMat, frameBgr[static_cast<std::size_t>(k)], cv::COLOR_RGB2BGR);
                }
                if (cacheOk) {
                    videoFps     = static_cast<double>(cache.fps());
                    videoFrames  = cache.frameCount();
                    vidW         = cache.width();
                    vidH         = cache.height();
                    videoBackend = "FrameCache (" + cacheDir + ")";
                    videoOk      = true;
                    break;
                }
            }
        }
    }

    std::vector<int>      counts(static_cast<std::size_t>(kRefCount), -1);
    std::vector<ofPixels> pixels(static_cast<std::size_t>(kRefCount));
    int   boxesChecked = 0;
    int   boxesOutside = 0;
    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;

    if (loaded && videoOk) {
        // Optional diagnostic: when BV_SELFTEST_DUMP=1, dump decoded reference frames to
        // PNG to compare pixel-for-pixel against Python (isolates decode vs inference diffs).
        const char* dumpEnv = std::getenv("BV_SELFTEST_DUMP");
        const bool  dumpFrames = (dumpEnv != nullptr && dumpEnv[0] != '\0' &&
                                  std::string(dumpEnv) != "0");
        const fs::path dumpDir = fs::path(ofToDataPath("selftest_frames", true));
        if (dumpFrames) {
            std::error_code ec;
            fs::create_directories(dumpDir, ec);
        }

        for (int k = 0; k < kRefCount; ++k) {
            const cv::Mat& bgr = frameBgr[static_cast<std::size_t>(k)];
            pixels[static_cast<std::size_t>(k)] = toRgbPixels(bgr);
            const std::vector<Detection> dets = detector.detect(pixels[static_cast<std::size_t>(k)]);
            counts[static_cast<std::size_t>(k)] = static_cast<int>(dets.size());

            if (dumpFrames) {
                const std::string file =
                    (dumpDir / ("frame_" + std::to_string(kRefs[k].index) + ".png")).string();
                if (!cv::imwrite(file, bgr)) {
                    ofLogError("DetectorSelfTest") << "could not dump " << file;
                }
            }

            const float w = static_cast<float>(bgr.cols);
            const float h = static_cast<float>(bgr.rows);
            for (const auto& d : dets) {
                ++boxesChecked;
                if (!boxInside(d, w, h)) {
                    ++boxesOutside;
                    ofLogError("DetectorSelfTest")
                        << "box outside frame " << kRefs[k].index << ": x=" << d.box.x
                        << " y=" << d.box.y << " w=" << d.box.width << " h=" << d.box.height
                        << " (frame " << w << "x" << h << ")";
                }
                minX = std::min(minX, d.box.x);
                minY = std::min(minY, d.box.y);
                maxX = std::max(maxX, d.box.x + d.box.width);
                maxY = std::max(maxY, d.box.y + d.box.height);
            }
        }
    }

    // D-02
    {
        std::ostringstream s;
        bool ok = loaded && videoOk;
        int  maxDiff = 0;
        for (int k = 0; k < kRefCount; ++k) {
            const int got = counts[static_cast<std::size_t>(k)];
            const int ref = kRefs[k].expected;
            if (got < 0) {
                ok = false;
                s << (k ? "  " : "") << kRefs[k].index << "=n/a";
                continue;
            }
            const int diff = std::abs(got - ref);
            maxDiff = std::max(maxDiff, diff);
            if (diff > kTolerance) {
                ok = false;
            }
            s << (k ? "  " : "") << kRefs[k].index << ":" << got << "/" << ref;
        }
        s << "  (got/ref, max|diff|=" << maxDiff << ", tol=±" << kTolerance << ")";
        if (loaded && videoOk) {
            s << "  video " << vidW << "x" << vidH << " fps=" << std::fixed << std::setprecision(2)
              << videoFps << " frames=" << videoFrames << " backend=" << videoBackend;
        } else {
            s << "  video unavailable: " << videoPath;
        }
        if (std::getenv("BV_SELFTEST_DUMP") != nullptr) {
            s << "  [frames dumped to data/selftest_frames for cross-check]";
        }
        results.push_back({"D-02", "5 reference frames match Python (person count)", s.str(), ok});
    }

    // D-03
    {
        std::ostringstream s;
        const bool ok = loaded && videoOk && boxesChecked > 0 && boxesOutside == 0;
        if (boxesChecked > 0) {
            s << boxesChecked << " boxes over 5 frames, outside frame=" << boxesOutside
              << ", x in [" << std::fixed << std::setprecision(1) << minX << ", " << maxX
              << "], y in [" << minY << ", " << maxY << "], frame " << vidW << "x" << vidH;
        } else {
            s << "no boxes to check (model/video unavailable)";
        }
        results.push_back({"D-03", "all boxes inside the frame (0 <= x, x+w <= W)", s.str(), ok});
    }

    // D-04
    {
        std::ostringstream s;
        bool ok = false;
        if (loaded && pixels[1].isAllocated()) {
            const std::vector<Detection> a = detector.detect(pixels[1]);
            const std::vector<Detection> b = detector.detect(pixels[1]);
            const std::vector<Detection> c = detector.detect(pixels[1]);

            const bool identical = sameDetections(a, b) && sameDetections(b, c);
            ok = identical;
            s << "frame " << kRefs[1].index << " x3 -> " << a.size() << "/" << b.size() << "/"
              << c.size() << " boxes, all fields bitwise-identical="
              << (identical ? "true" : "false");
        } else {
            s << "skipped: reference frame " << kRefs[1].index << " unavailable";
        }
        results.push_back({"D-04", "detect() is deterministic (same frame x3)", s.str(), ok});
    }

    // D-05
    {
        std::ostringstream s;
        bool   ok  = false;
        double med = 0.0;
        double lo  = 0.0;
        double hi  = 0.0;
        if (loaded) {
            cv::Mat base;
            if (videoOk) {
                cv::resize(frameBgr[0], base, cv::Size(kTimingW, kTimingH), 0, 0, cv::INTER_LINEAR);
            } else {
                base = cv::Mat(kTimingH, kTimingW, CV_8UC3);
                cv::RNG rng(12345);
                rng.fill(base, cv::RNG::UNIFORM, 0, 256);
            }

            const ofPixels px = toRgbPixels(base);
            for (int i = 0; i < kTimingWarmup; ++i) {
                (void)detector.detect(px);
            }

            std::vector<double> ms;
            ms.reserve(kTimingRuns);
            for (int i = 0; i < kTimingRuns; ++i) {
                const auto t0 = SteadyClock::now();
                const std::vector<Detection> dets = detector.detect(px);
                const auto t1 = SteadyClock::now();
                (void)dets;
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            med = medianOf(ms);
            lo  = *std::min_element(ms.begin(), ms.end());
            hi  = *std::max_element(ms.begin(), ms.end());
            ok  = med > 0.0 && med < 5000.0;
            s << kTimingW << "x" << kTimingH << " -> letterbox 640 -> forward: median "
              << std::fixed << std::setprecision(1) << med << " ms (min " << lo << ", max " << hi
              << ", n=" << kTimingRuns << ")"
              << (videoOk ? ", input upscaled from 1280x720 ref frame" : ", input synthetic noise");
        } else {
            s << "skipped: model not loaded";
        }
        results.push_back({"D-05", "1080p single-frame latency (median)", s.str(), ok});
    }

    // D-06
    {
        std::ostringstream s;
        bool ok = false;
        if (loaded) {
            const cv::Mat black = cv::Mat::zeros(kTimingH, kTimingW, CV_8UC3);
            const ofPixels px   = toRgbPixels(black);
            const std::vector<Detection> dets = detector.detect(px);

            bool inside = true;
            for (const auto& d : dets) {
                if (!boxInside(d, static_cast<float>(black.cols), static_cast<float>(black.rows))) {
                    inside = false;
                }
            }

            // Empty ofPixels must also safely return empty results (no crash, no throw)
            const std::vector<Detection> emptyPixels = detector.detect(ofPixels());
            const bool zeroCropOk =
                detector.detectCrop(px, 0, 0, 0, 100, cfg).empty() &&
                detector.detectCrop(px, 0, 0, 100, -5, cfg).empty() &&
                detector.detectCrop(px, 99999, 99999, 200, 200, cfg).empty();

            bool cropParityOk = true;
            bool footBatchOk  = true;
            if (pixels[1].isAllocated()) {
                const int wRef = static_cast<int>(pixels[1].getWidth());
                const int hRef = static_cast<int>(pixels[1].getHeight());
                const auto cropInBounds = detector.detectCrop(pixels[1], 0, 0, 600, 470, cfg);
                const auto cropNegOrig  = detector.detectCrop(pixels[1], -40, -30, 640, 500, cfg);
                if (cropInBounds.empty() || cropInBounds.size() != cropNegOrig.size()) {
                    cropParityOk = false;
                } else {
                    for (std::size_t k = 0; k < cropInBounds.size(); ++k) {
                        if (std::abs((cropNegOrig[k].box.x - 40.f) - cropInBounds[k].box.x) > 1e-3f ||
                            std::abs((cropNegOrig[k].box.y - 30.f) - cropInBounds[k].box.y) > 1e-3f ||
                            std::abs(cropNegOrig[k].box.width - cropInBounds[k].box.width) > 1e-3f ||
                            std::abs(cropNegOrig[k].box.height - cropInBounds[k].box.height) > 1e-3f) {
                            cropParityOk = false;
                        }
                    }
                }
                const auto cropClampRef =
                    detector.detectCrop(pixels[1], 100, 80, wRef - 100, hRef - 80, cfg);
                const auto cropClampMax = detector.detectCrop(
                    pixels[1], 100, 80, std::numeric_limits<int>::max(),
                    std::numeric_limits<int>::max(), cfg);
                if (!sameDetections(cropClampRef, cropClampMax)) {
                    cropParityOk = false;
                }

                const std::string footPath = resolveDataFile("models/rtmpose_halpe26.onnx");
                FootLocator foot;
                if (foot.load(footPath)) {
                    const auto refBoxes = detector.detect(pixels[1]);
                    ofRectangle chosenBox;
                    std::optional<glm::vec2> singleFoot;
                    for (const Detection& d : refBoxes) {
                        const auto one = foot.locate(pixels[1], {d.box});
                        if (one.size() == 1 && one[0].has_value()) {
                            chosenBox  = d.box;
                            singleFoot = one[0];
                            break;
                        }
                    }
                    if (!singleFoot.has_value()) {
                        footBatchOk = false;
                    } else {
                        std::vector<ofRectangle> mixed;
                        mixed.push_back(ofRectangle(0.f, 0.f, 0.f, 0.f));
                        mixed.push_back(ofRectangle(50.f, 50.f, -20.f, -40.f));
                        mixed.push_back(ofRectangle(std::numeric_limits<float>::quiet_NaN(),
                                                    10.f, 40.f, 80.f));
                        for (int k = 0; k < 15; ++k) mixed.push_back(chosenBox);
                        const auto batchOut = foot.locate(pixels[1], mixed);
                        const auto emptyFoot = foot.locate(ofPixels(), {chosenBox});
                        if (batchOut.size() != 18u || batchOut[0].has_value() ||
                            batchOut[1].has_value() || batchOut[2].has_value() ||
                            emptyFoot.size() != 1u || emptyFoot[0].has_value()) {
                            footBatchOk = false;
                        } else {
                            for (std::size_t k = 3; k < batchOut.size(); ++k) {
                                if (!batchOut[k].has_value() ||
                                    glm::distance(*batchOut[k], *singleFoot) > 1e-2f) {
                                    footBatchOk = false;
                                }
                            }
                        }
                    }
                }
            }

            ok = static_cast<int>(dets.size()) <= kBlackMaxBoxes && inside &&
                 emptyPixels.empty() && zeroCropOk && cropParityOk && footBatchOk;
            s << kTimingW << "x" << kTimingH << " all-zero frame -> " << dets.size()
              << " boxes (max allowed " << kBlackMaxBoxes << "), no crash, boxes inside="
              << (inside ? "true" : "false")
              << "; empty ofPixels -> " << emptyPixels.size()
              << "; cropNeg/overflow=" << (cropParityOk && zeroCropOk ? "ok" : "FAIL")
              << "; footBatch15+deg=" << (footBatchOk ? "ok" : "FAIL");
        } else {
            s << "skipped: model not loaded";
        }
        results.push_back({"D-06", "blank (all-black) frame does not crash", s.str(), ok});
    }

    // D-07 (extra)
    // ARCHITECTURE.md §7 requires detect() to run on worker threads. Since cv::dnn::Net's
    // setInput/forward is not thread-safe, Detector serializes calls internally with a mutex;
    // verify 4 concurrent threads produce results identical field-for-field to single-threaded baseline.
    {
        std::ostringstream s;
        bool ok = false;
        if (loaded && pixels[1].isAllocated()) {
            const std::vector<Detection> baseline = detector.detect(pixels[1]);

            std::atomic<int> mismatches{0};
            std::atomic<int> calls{0};
            std::vector<std::thread> workers;
            workers.reserve(kThreads);
            for (int t = 0; t < kThreads; ++t) {
                workers.emplace_back([&detector, &pixels, &baseline, &mismatches, &calls]() {
                    for (int i = 0; i < kCallsPerThread; ++i) {
                        const std::vector<Detection> d = detector.detect(pixels[1]);
                        calls.fetch_add(1);
                        if (!sameDetections(d, baseline)) {
                            mismatches.fetch_add(1);
                        }
                    }
                });
            }
            for (auto& w : workers) {
                w.join();
            }
            ok = mismatches.load() == 0 && !baseline.empty() &&
                 calls.load() == kThreads * kCallsPerThread;
            s << kThreads << " threads x " << kCallsPerThread << " concurrent detect() on frame "
              << kRefs[1].index << " -> " << calls.load() << " calls, mismatches vs "
              << "single-threaded baseline=" << mismatches.load() << " (" << baseline.size()
              << " boxes)";
        } else {
            s << "skipped: reference frame " << kRefs[1].index << " unavailable";
        }
        results.push_back({"D-07", "detect() is safe + identical from 4 worker threads", s.str(), ok});
    }

    int passed = 0;
    for (const auto& r : results) {
        if (r.pass) {
            ++passed;
        }
        (r.pass ? std::cout : std::cerr) << (r.pass ? "  PASS  " : "  FAIL  ") << r.id << "  "
                                         << oneLine(r.detail) << std::endl;
    }
    ofLogNotice("DetectorSelfTest") << "detector self-test " << passed << "/" << results.size();

    return results;
}

std::string formatDetectorSelfTestReport(const std::vector<DetectorTestResult>& results,
                                        const std::string& generatedAt) {
    int passed = 0;
    for (const auto& r : results) {
        if (r.pass) {
            ++passed;
        }
    }

    std::ostringstream txt;
    txt << "DETECTOR SELF-TEST REPORT (MiniProject.exe --selftest)\n";
    txt << "generated : " << generatedAt << "\n";
    txt << "opencv    : " << CV_VERSION << "\n";
    txt << "backend   : cv::dnn, DNN_BACKEND_OPENCV / DNN_TARGET_CPU (no GL context, no window)\n";
    txt << "pipeline  : letterbox(114) -> blobFromImage(1/255, 640x640, swapRB=true, crop=false)"
           " -> forward (1,84,8400) -> class0 > conf -> un-letterbox -> NMSBoxes\n";
    txt << "reference : Python, same yolov8n.onnx, conf=0.25 nms=0.45 input=640, count tol=+/-"
        << kTolerance << "\n";
    txt << "note      : count differences of 1 can come from the video decoder. This OpenCV build\n"
           "            has no FFmpeg backend and falls back to MSMF, while the Python reference\n"
           "            decoded with FFmpeg; run tools/crosscheck_frames.py to confirm that Python\n"
           "            gets the same counts as this report on the very same pixels.\n\n";

    for (const auto& r : results) {
        txt << "[" << (r.pass ? "PASS" : "FAIL") << "] " << r.id << "  " << r.title << "\n";
        txt << "       " << r.detail << "\n";
    }

    txt << "\nSUMMARY: " << passed << "/" << results.size() << " "
        << (passed == static_cast<int>(results.size()) ? "PASSED" : "FAILED") << "\n";
    return txt.str();
}

} // namespace bv
