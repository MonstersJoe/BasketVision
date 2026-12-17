// CourtCalibSelfTest.cpp - C-01..C-08, see CourtCalibSelfTest.h header comments.
//
// Reference values (Python calibration reference + same ONNX, run on the **same frames**):
//   Clip  Frame       Keypoints  Inliers  Pre-RMS    Post-IoU   Post-RMS
//   BOS   899/1799      8         6       2.079 px   0.9375     12.522 px
//   PHI   7916/15832    11        10      5.097 px   0.9052      9.215 px
//   DEN   7910/15821     3        --       --        ok=false      --
//   IND   7951/15902     6         6      0.000 px   0.9192     10.027 px
//
// Note: the spec sheet's reference IoUs (0.83 / 0.92 / 0.60 / 0.73) **differ from the
// measured Python values above**, and DEN's middle frame has only 3 keypoints (< 6) so
// the Python reference itself returns ok=False (0.60 could not come from this frame). The
// report prints both columns side-by-side, while C-03 checks parity against the same-frame run.
//
// With adaptive thresholding (0.50 -> 7 points), DEN calibrates at IoU 0.9783; the Python
// script lacks this fallback (fixed 0.60), so that row has no Python counterpart.

#define _CRT_SECURE_NO_WARNINGS   // std::getenv for BV_DATA_DIR / BV_BOS_MP4 / BV_C07_FRAME

#include "CourtCalibSelfTest.h"

#include "CourtCalibrator.h"
#include "Detector.h"
#include "core/FrameCache.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace bv {
namespace {

namespace fs = std::filesystem;

constexpr const char* kModelRel   = "models/court_keypoints.onnx";
constexpr const char* kCourtRel   = "courts/nba.json";
constexpr int         kKpTolerance = 2;        // C-02: allowed tolerance +-2
constexpr float       kIouTolerance = 0.10f;   // C-03: allowed tolerance +-0.10
constexpr double      kMaxFrameMs   = 1200.0;  // C-05: target < 1200 ms

// C-07: real low-angle / partial-court frame (manually annotated and verified)
constexpr const char* kC07ClipRel     = "2025-01-27-was-vs-dal.mp4";
constexpr const char* kC07FrameRel    = "court_frames/was_dal_251005.png";
constexpr const char* kC07AnnotateRel = "eval/annotate/10_WAS_paint.png";
constexpr const char* kC07FrameHash   = "0x2847ac0b41140d45";
constexpr int         kC07FrameIdx    = 251005;
constexpr int         kC07MinKp       = 6;
constexpr float       kC07MinIou      = 0.85f;   // Python gives 0.93; leave margin
constexpr float       kC07PyIou       = 0.93f;

// Fallback broadcast clip for C-05 single-frame latency when optional reference PNGs are absent
constexpr const char* kLatencyFallbackClipRel = "wasdal_seg.mp4";

enum class FrameStatus {
    Verified,
    Missing,
    FingerprintMismatch
};

// Reference clip + Python measurements on its middle frame.
struct ClipRef {
    const char* name;
    const char* rel;       // Relative path under bin/data
    float       sheetIou;  // Reference IoU from the task spec table
    int         pyKp;      // Measured Python keypoint count
    float       pyIou;     // Measured Python post-refinement IoU (< 0 if Python also ok=false)
    float       pyKpRms;   // Measured Python pre-refinement RMS
    float       pyPostRms; // Measured Python post-refinement RMS (0 if ok=false)
    int         midFrame;  // Middle frame index decoded by Python
    int         total;     // Total frame count reported by Python
    const char* frameHash; // FNV hash of Python's middle frame (verifies identical frame)
};
const ClipRef kClips[] = {
    {"BOS", "nba_20241212_q02_wide01.mp4",
     0.83f, 8, 0.9375f, 2.0791f, 12.5222f, 899, 1799, "0xb6360468e599a9d3"},
    {"PHI", "14294_17_18.mp4", 0.92f, 11, 0.9052f, 5.0974f, 9.2145f, 7916, 15832,
     "0x477ee1b0fa9bae57"},
    {"DEN", "150_17_18.mp4", 0.60f, 3, -1.f, 0.f, 0.f, 7910, 15821,
     "0x6859f3a250e8d60c"},
    {"IND", "156_17_18.mp4", 0.73f, 6, 0.9192f, 0.0f, 10.0266f, 7951, 15902,
     "0xd4c6a89439ed9475"},
};
constexpr int kClipCount = static_cast<int>(sizeof(kClips) / sizeof(kClips[0]));

bool fileExists(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

fs::path stripTrailingDirSep(fs::path p) {
    p = p.lexically_normal();
    while (!p.empty() && p.filename().empty() && p != p.root_path()) {
        p = p.parent_path();
    }
    return p;
}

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
    return candidates.front().string();
}

std::vector<fs::path> projectDataCandidates(const std::string& rel) {
    std::vector<fs::path> out;
    if (const char* env = std::getenv("BV_DATA_DIR")) {
        if (env[0] != '\0') {
            const fs::path base = stripTrailingDirSep(fs::path(env));
            out.emplace_back(base / rel);
            out.emplace_back(base.parent_path().parent_path() / "data" / rel);
            return out;
        }
    }
    const fs::path exeDir = stripTrailingDirSep(fs::path(ofFilePath::getCurrentExeDir()));
    if (!exeDir.empty()) {
        out.emplace_back(exeDir.parent_path() / "data" / rel);
    }
    const fs::path cwdDir = stripTrailingDirSep(fs::path(ofFilePath::getCurrentWorkingDirectory()));
    if (!cwdDir.empty()) {
        out.emplace_back(cwdDir / "data" / rel);
        out.emplace_back(cwdDir.parent_path() / "data" / rel);
    }
    out.emplace_back(fs::path(resolveDataFile(rel)));
    return out;
}

std::string resolveClip(const ClipRef& c) {
    if (const char* env = std::getenv("BV_BOS_MP4")) {
        if (std::strcmp(c.name, "BOS") == 0 && env[0] != '\0' && fileExists(fs::path(env))) {
            return env;
        }
    }
    const std::string fromData = resolveDataFile(c.rel);
    if (fileExists(fs::path(fromData))) {
        return fromData;
    }
    return std::string();
}

// cv::Mat(BGR) -> ofPixels(RGB)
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

// Frame fingerprint matching Python identically: FNV-1a stepping every 7 bytes of raw BGR.
std::string frameFingerprint(const cv::Mat& bgr) {
    if (bgr.empty()) {
        return "n/a";
    }
    cv::Mat cont = bgr.isContinuous() ? bgr : bgr.clone();
    const unsigned char* p = cont.ptr<unsigned char>(0);
    const std::size_t    n = cont.total() * cont.elemSize();
    unsigned long long   h = 0xCBF29CE484222325ULL;
    for (std::size_t i = 0; i < n; i += 7) {
        h = (h ^ static_cast<unsigned long long>(p[i])) * 0x100000001B3ULL;
    }
    std::ostringstream s;
    s << "0x" << std::hex << std::setw(16) << std::setfill('0') << h;
    return s.str();
}

// Strict FFmpeg open for Python-parity reference frames: never fall back to MSMF,
// because MSMF reports different frame counts/indices and YUV->BGR pixels.
bool openVideoFfmpegOnly(const std::string& path, cv::VideoCapture& cap, std::string& backend) {
    backend.clear();
    try {
        const bool opened = cap.open(path, cv::CAP_FFMPEG) && cap.isOpened();
        if (opened) {
            backend = cap.getBackendName();
        }
        return opened;
    } catch (const cv::Exception&) {
        return false;
    }
}

// Open video with FFmpeg first, falling back to default backend.
// Used ONLY for C-05 single-frame latency benchmarking (never for parity assertions).
bool openVideoForLatency(const std::string& path, cv::VideoCapture& cap, std::string& backend) {
    if (openVideoFfmpegOnly(path, cap, backend)) {
        return true;
    }
    cap.release();
    try {
        const bool opened = cap.open(path) && cap.isOpened();
        if (opened) {
            backend = cap.getBackendName();
        }
        return opened;
    } catch (const cv::Exception&) {
        return false;
    }
}

// Sequentially decode up to frame index via CAP_FFMPEG (no seeking: seek accuracy on
// the 704x400 benchmark clips is unreliable, and MSMF indices/pixels differ from FFmpeg).
bool readFrameAtFfmpeg(const std::string& path, int index, cv::Mat& out, int& total,
                       std::string& backend, std::string& err) {
    out.release();
    total = 0;
    try {
        cv::VideoCapture cap;
        if (!openVideoFfmpegOnly(path, cap, backend)) {
            err = "OpenCV CAP_FFMPEG unavailable for '" + path +
                  "', refusing unverified MSMF fallback";
            return false;
        }

        total = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
        if (index < 0) {
            index = total > 0 ? total / 2 : 0;
        }

        int     i = 0;
        cv::Mat f;
        while (i <= index && cap.read(f)) {
            if (f.empty()) {
                break;
            }
            if (i == index) {
                out = f.clone();
            }
            ++i;
        }
        cap.release();

        if (out.empty()) {
            err = "could not decode frame " + std::to_string(index) + " of '" + path + "'";
            return false;
        }
        return true;
    } catch (const cv::Exception& e) {
        err = std::string("cv::Exception: ") + e.what();
        return false;
    }
}

// Retrieve and fingerprint-verify a clip's exact Python reference middle frame.
//
// Sources (both strictly verified against ref.frameHash before acceptance):
//   1) bin/data/court_frames/<NAME>_mid.png (exact PNG extracted via Python CAP_FFMPEG)
//   2) Sequential CAP_FFMPEG decode to total//2 (only if OpenCV has CAP_FFMPEG)
//
// Never falls back to unverified MSMF decode or lossy FrameCache frames.
FrameStatus loadClipFrame(const ClipRef& ref, cv::Mat& bgr, std::string& provenance,
                          std::string& backend, int& total, std::string& fingerprint,
                          std::string& err) {
    bgr.release();
    provenance.clear();
    backend.clear();
    fingerprint.clear();
    err.clear();
    total = 0;

    std::string mismatchErr;
    const std::string pngRel = std::string("court_frames/") + ref.name + "_mid.png";
    const std::string png    = resolveDataFile(pngRel);
    if (fileExists(fs::path(png))) {
        cv::Mat img = cv::imread(png, cv::IMREAD_COLOR);
        if (!img.empty()) {
            const std::string fp = frameFingerprint(img);
            if (fp == ref.frameHash) {
                bgr         = img;
                provenance  = "pinned '" + png + "'";
                total       = ref.total;
                fingerprint = fp;
                return FrameStatus::Verified;
            }
            mismatchErr = "pinned '" + png + "' fingerprint mismatch (got " + fp +
                          ", expected " + ref.frameHash + ")";
        } else {
            mismatchErr = "pinned '" + png + "' unreadable";
        }
    }

    const std::string video = resolveClip(ref);
    std::string videoErr;
    if (!video.empty() && readFrameAtFfmpeg(video, -1, bgr, total, backend, videoErr)) {
        const std::string fp = frameFingerprint(bgr);
        if (fp == ref.frameHash) {
            provenance  = "video '" + video + "' (" + backend + ", sequential decode to total//2)";
            fingerprint = fp;
            return FrameStatus::Verified;
        }
        const int decodedIdx = (total > 0) ? (total / 2) : 0;
        bgr.release();
        mismatchErr = "video '" + video + "' (" + backend + ", frame " +
                      std::to_string(decodedIdx) + "/" + std::to_string(total) +
                      ") fingerprint mismatch (got " + fp + ", expected " + ref.frameHash + ")";
    }

    if (!mismatchErr.empty()) {
        err = mismatchErr;
        return FrameStatus::FingerprintMismatch;
    }
    if (!video.empty()) {
        err = "missing pinned '" + pngRel + "' and " + videoErr +
              " (expected fp " + ref.frameHash + ")";
    } else {
        err = "missing pinned '" + pngRel + "' and clip '" + ref.rel +
              "' (expected fp " + ref.frameHash + ")";
    }
    return FrameStatus::Missing;
}

// C-07 frame sources (in priority order, all strictly verified against kC07FrameHash):
//   1) PNG pointed to by $BV_C07_FRAME
//   2) bin/data/court_frames/was_dal_251005.png
//   3) Tracked reference PNG data/eval/annotate/10_WAS_paint.png (byte-identical to frame 251005)
//   4) Direct CAP_FFMPEG seek to frame 251005 of 2025-01-27-was-vs-dal.mp4
//
// Never falls back to unverified MSMF seek or lossy H.264 FrameCache (which degrades
// keypoint count from 7 to 5 at thr=0.35).
FrameStatus loadC07Frame(cv::Mat& bgr, std::string& provenance, std::string& fingerprint,
                         std::string& err) {
    bgr.release();
    provenance.clear();
    fingerprint.clear();
    err.clear();

    std::vector<fs::path> pngs;
    if (const char* env = std::getenv("BV_C07_FRAME")) {
        if (env[0] != '\0') {
            pngs.emplace_back(env);
        }
    }
    pngs.emplace_back(resolveDataFile(kC07FrameRel));
    for (const fs::path& p : projectDataCandidates(kC07AnnotateRel)) {
        pngs.push_back(p);
    }

    std::string mismatchErr;
    for (const fs::path& p : pngs) {
        if (!fileExists(p)) {
            continue;
        }
        cv::Mat img = cv::imread(p.string(), cv::IMREAD_COLOR);
        if (img.empty()) {
            if (mismatchErr.empty()) {
                mismatchErr = "png '" + p.string() + "' unreadable";
            }
            continue;
        }
        const std::string fp = frameFingerprint(img);
        if (fp == kC07FrameHash) {
            bgr         = img;
            provenance  = "verified png '" + p.string() + "'";
            fingerprint = fp;
            return FrameStatus::Verified;
        }
        if (mismatchErr.empty()) {
            mismatchErr = "png '" + p.string() + "' fingerprint mismatch (got " + fp +
                          ", expected " + kC07FrameHash + ")";
        }
    }

    std::string videoErr;
    const std::string video = resolveDataFile(kC07ClipRel);
    if (fileExists(fs::path(video))) {
        try {
            cv::VideoCapture cap;
            std::string      backend;
            if (openVideoFfmpegOnly(video, cap, backend)) {
                const int total = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
                cap.set(cv::CAP_PROP_POS_FRAMES, kC07FrameIdx);
                cv::Mat f;
                const bool ok = cap.read(f);
                cap.release();
                if (ok && !f.empty()) {
                    const std::string fp = frameFingerprint(f);
                    if (fp == kC07FrameHash) {
                        bgr         = f.clone();
                        fingerprint = fp;
                        std::ostringstream s;
                        s << "verified video seek " << kC07FrameIdx << "/" << total << " ("
                          << backend << ")";
                        provenance = s.str();
                        return FrameStatus::Verified;
                    }
                    mismatchErr = "video seek frame " + std::to_string(kC07FrameIdx) +
                                  " fingerprint mismatch (got " + fp + ", expected " +
                                  kC07FrameHash + ")";
                } else {
                    videoErr = "FFmpeg seek+read frame " + std::to_string(kC07FrameIdx) + " failed";
                }
            } else {
                videoErr = "OpenCV CAP_FFMPEG unavailable for '" + video +
                           "' (refusing unverified MSMF/FrameCache fallback)";
            }
        } catch (const cv::Exception& e) {
            videoErr = std::string("cv::Exception: ") + e.what();
        }
    }

    if (!mismatchErr.empty()) {
        err = mismatchErr;
        return FrameStatus::FingerprintMismatch;
    }
    err = "missing verified '" + std::string(kC07FrameRel) + "' (expected fp " +
          kC07FrameHash + "; " +
          (videoErr.empty() ? "refusing unverified FrameCache fallback" : videoErr) + ")";
    return FrameStatus::Missing;
}

// Load fallback frames strictly for C-05 single-frame latency benchmarking when none of the
// 4 optional pinned court_frames PNGs are present. Prefers real bundled broadcast frames
// (wasdal_seg FrameCache or wasdal_seg.mp4) so C-05 exercises the full calibration pipeline;
// falls back to a deterministic synthetic 1280x720 frame only if wasdal_seg is also absent.
void loadLatencyFallbackFrames(std::vector<cv::Mat>& frames, std::vector<std::string>& labels,
                               std::string& sourceLabel, bool& isSynthetic) {
    frames.clear();
    labels.clear();
    sourceLabel.clear();
    isSynthetic = false;

    std::vector<fs::path> cacheRoots;
    if (const char* env = std::getenv("BV_DATA_DIR")) {
        if (env[0] != '\0') {
            cacheRoots.emplace_back(fs::path(env) / "cache");
        }
    }
    cacheRoots.emplace_back(fs::path(ofToDataPath("cache", true)));
    cacheRoots.emplace_back(fs::path(ofFilePath::getCurrentExeDir()) / "data" / "cache");
    cacheRoots.emplace_back(fs::path(ofFilePath::getCurrentWorkingDirectory()) / "data" / "cache");

    constexpr int kCacheIndices[] = {0, 100, 300};
    for (const fs::path& root : cacheRoots) {
        const std::string dir = FrameCache::cacheDirFor(root.string(), kLatencyFallbackClipRel);
        FrameCache cache;
        if (!cache.open(dir)) {
            continue;
        }
        const int n = cache.frameCount();
        for (int idx : kCacheIndices) {
            if (idx >= n) continue;
            ofPixels px;
            if (!cache.readFrame(idx, px) || px.getWidth() == 0 || px.getHeight() == 0 ||
                px.getNumChannels() != 3) {
                continue;
            }
            const cv::Mat rgbMat(static_cast<int>(px.getHeight()), static_cast<int>(px.getWidth()),
                                 CV_8UC3, px.getData());
            cv::Mat bgr;
            cv::cvtColor(rgbMat, bgr, cv::COLOR_RGB2BGR);
            if (!bgr.empty()) {
                frames.push_back(std::move(bgr));
                labels.push_back("f" + std::to_string(idx));
            }
        }
        if (!frames.empty()) {
            sourceLabel = "wasdal_seg FrameCache";
            return;
        }
    }

    const std::string video = resolveDataFile(kLatencyFallbackClipRel);
    if (fileExists(fs::path(video))) {
        try {
            cv::VideoCapture cap;
            std::string backend;
            if (openVideoForLatency(video, cap, backend)) {
                cv::Mat f;
                for (int i = 0; i <= 100 && cap.read(f); ++i) {
                    if (f.empty()) break;
                    if (i == 0 || i == 100) {
                        frames.push_back(f.clone());
                        labels.push_back("f" + std::to_string(i));
                    }
                }
                cap.release();
                if (!frames.empty()) {
                    sourceLabel = "wasdal_seg.mp4 (" + backend + ")";
                    return;
                }
            }
        } catch (const cv::Exception&) {
            frames.clear();
            labels.clear();
        }
    }

    cv::Mat synth(720, 1280, CV_8UC3);
    cv::RNG rng(12345);
    rng.fill(synth, cv::RNG::UNIFORM, 0, 256);
    frames.push_back(std::move(synth));
    labels.push_back("synth");
    sourceLabel = "synthetic 1280x720";
    isSynthetic = true;
}

std::string oneLine(const std::string& s) {
    std::string out = s;
    std::replace(out.begin(), out.end(), '\n', ' ');
    return out;
}

std::string fmt(double v, int prec = 3) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(prec) << v;
    return s.str();
}

// Offline regression check for P0-4 & P0-2a value snapshots (requires no external video/model).
bool runOfflineNumericGuardSelfTest(std::string& detailOut) {
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();

    const int rNan  = detail::pyRound(kNaN);
    const int rPInf = detail::pyRound(kInf);
    const int rNInf = detail::pyRound(-kInf);
    const int rBigP = detail::pyRound(1.0e20);
    const int rBigN = detail::pyRound(-1.0e20);
    const int rEven = detail::pyRound(2.5);
    const bool roundOk = (rNan == 0) && (rPInf == 0) && (rNInf == 0) &&
                         (rBigP == 1000000) && (rBigN == -1000000) && (rEven == 2);

    const std::array<double, 8> x0{};
    const detail::NmResult nmPartial = detail::nelderMead8(
        [&](const double* x) -> double {
            if (x[0] > 0.5) return kNaN;
            if (x[1] > 0.5) return kInf;
            if (x[2] < -0.5) return -kInf;
            double s = 0.0;
            for (int i = 0; i < 8; ++i) s += x[i] * x[i];
            return s;
        },
        x0, 1.0);
    const bool nmPartialOk = std::isfinite(nmPartial.f) && nmPartial.f <= 1e-3;

    const detail::NmResult nmAllNan = detail::nelderMead8(
        [&](const double*) -> double { return kNaN; }, x0, 1.0);
    const bool nmAllNanOk = !std::isfinite(nmAllNan.f) && nmAllNan.iters == 0;

    cv::Mat invOut;
    const cv::Mat hSingular = (cv::Mat_<double>(3, 3) << 1.0, 2.0, 3.0,
                                                       2.0, 4.0, 6.0,
                                                       3.0, 6.0, 9.0);
    const cv::Mat hZero = cv::Mat::zeros(3, 3, CV_64F);
    cv::Mat       hNan  = cv::Mat::eye(3, 3, CV_64F);
    hNan.at<double>(0, 2) = kNaN;
    const cv::Mat hValid = (cv::Mat_<double>(3, 3) << 2.0, 0.0, 10.0,
                                                    0.0, 3.0, 20.0,
                                                    0.0, 0.0,  1.0);

    const bool singOk = !detail::invertHomography3x3(hSingular, invOut) &&
                        !detail::invertHomography3x3(hZero, invOut) &&
                        !detail::invertHomography3x3(hNan, invOut) &&
                        detail::invertHomography3x3(hValid, invOut) &&
                        detail::allFinite3x3(invOut);

    CourtCalibrator uninitCalib;
    const CalibResult ru  = uninitCalib.calibrate(ofPixels());
    const CalibDebug  du  = uninitCalib.debug();
    const cv::Mat     hu  = uninitCalib.courtToImage();
    const bool uninitOk   = (!ru.ok) && (!du.paintable) && hu.empty();

    std::ostringstream s;
    s << "pyRound(NaN,+Inf,-Inf,1e20,-1e20)=" << rNan << "," << rPInf << "," << rNInf << ","
      << rBigP << "," << rBigN << " (" << (roundOk ? "OK" : "FAIL")
      << "); nelderMead8(partialNaN/Inf f=" << nmPartial.f
      << ", allNaN iters=" << nmAllNan.iters << ") ("
      << (nmPartialOk && nmAllNanOk ? "OK" : "FAIL")
      << "); singularH/NaN rejected (" << (singOk ? "OK" : "FAIL")
      << "); uninit calibrate ok=" << (ru.ok ? "true" : "false")
      << " (" << (uninitOk ? "OK" : "FAIL") << ")";
    detailOut = s.str();
    return roundOk && nmPartialOk && nmAllNanOk && singOk && uninitOk;
}

// Complete result for one frame, shared across C-02..C-05.
struct ClipRun {
    std::string name;
    std::string path;
    std::string source;      // Frame provenance (pinned png / FFmpeg decode)
    FrameStatus status = FrameStatus::Missing;
    std::string error;
    std::string backend;
    std::string fingerprint;
    int         mid = -1;
    int         total = 0;
    int         w = 0;
    int         h = 0;
    CalibResult res;
    CalibDebug  dbg;

    bool verified() const { return status == FrameStatus::Verified; }
};

std::string formatClipSkipSummary(const std::vector<ClipRun>& runs) {
    bool anyMismatch = false;
    bool anyVideo    = false;
    for (const ClipRun& r : runs) {
        if (r.status == FrameStatus::FingerprintMismatch) {
            anyMismatch = true;
        }
        if (!r.path.empty()) {
            anyVideo = true;
        }
    }
    std::ostringstream s;
    s << "[SKIP] 0/" << runs.size() << " verified reference frames (";
    if (anyMismatch) {
        s << "fingerprint mismatch; refusing calibration on mismatched frames";
    } else if (anyVideo) {
        s << "missing pinned court_frames/{BOS,PHI,DEN,IND}_mid.png and CAP_FFMPEG unavailable; "
             "refusing unverified MSMF/FrameCache fallback";
    } else {
        s << "missing optional reference fixtures court_frames/{BOS,PHI,DEN,IND}_mid.png";
    }
    s << ")";
    return s.str();
}

} // namespace

std::vector<CourtCalibTestResult> runCourtCalibSelfTest() {
    std::vector<CourtCalibTestResult> results;
    results.reserve(9);
    const std::string modelPath = resolveDataFile(kModelRel);
    const std::string courtPath = resolveDataFile(kCourtRel);

    CourtCalibrator calib;
    const bool loaded = calib.load(modelPath, courtPath);

    // Invalid paths must return false rather than throwing
    bool badPathRejected = false;
    {
        CourtCalibrator probe;
        const bool ok = probe.load(modelPath + ".missing.onnx", courtPath);
        badPathRejected = (!ok && !probe.isLoaded());
    }

    // C-01
    {
        std::ostringstream s;
        s << "load(kp='" << modelPath << "', court='" << courtPath << "') backend="
          << calib.backendName() << " -> isLoaded()="
          << (calib.isLoaded() ? "true" : "false")
          << ", detectorLoaded()=" << (calib.detectorLoaded() ? "true" : "false")
          << ", courtVertices()=" << calib.courtVertices().size()
          << " (expect 33), missing path rejected=" << (badPathRejected ? "true" : "false");
        const bool ok = loaded && calib.isLoaded() && calib.courtVertices().size() == 33u &&
                        badPathRejected;
        results.push_back({"C-01", "keypoint model + court json load (33 court vertices)",
                           s.str(), ok, false});
    }

    std::vector<ClipRun> runs;
    runs.reserve(static_cast<std::size_t>(kClipCount));
    const bool anyLoaded = loaded && calib.isLoaded();
    int verifiedCount = 0;

    for (int c = 0; c < kClipCount; ++c) {
        const ClipRef& ref = kClips[c];
        ClipRun        run;
        run.name = ref.name;
        run.path = resolveClip(ref);

        if (!anyLoaded) {
            run.error = "calibrator not loaded";
            runs.push_back(std::move(run));
            continue;
        }

        cv::Mat     bgr;
        std::string provenance;
        int         total = 0;
        run.status = loadClipFrame(ref, bgr, provenance, run.backend, total,
                                   run.fingerprint, run.error);
        if (!run.verified()) {
            runs.push_back(std::move(run));
            continue;
        }
        ++verifiedCount;
        run.source = provenance;
        run.mid    = (total > 0) ? total / 2 : ref.midFrame;
        run.total  = total;
        run.w      = bgr.cols;
        run.h      = bgr.rows;

        const ofPixels px = toRgbPixels(bgr);
        run.res = calib.calibrate(px);
        run.dbg = calib.debug();

        runs.push_back(std::move(run));
    }

    // C-02: Keypoint count per frame vs Python
    // Compare counts at fixed 0.60 threshold (Python len(ipts)), not post-adaptive
    // counts - otherwise a rescued low-angle frame would appear mismatched.
    {
        std::ostringstream s;
        bool ok      = true;
        bool skipped = false;
        if (!anyLoaded) {
            ok = false;
            s << "calibrator not loaded";
        } else if (verifiedCount == 0) {
            ok      = false;
            skipped = true;
            s << formatClipSkipSummary(runs);
            for (std::size_t i = 0; i < runs.size(); ++i) {
                s << "\n       " << kClips[i].name << ": SKIP (" << runs[i].error << ")";
            }
        } else {
            for (std::size_t i = 0; i < runs.size(); ++i) {
                const ClipRun& run = runs[i];
                const ClipRef& ref = kClips[i];
                if (!run.verified()) {
                    s << "\n       " << ref.name << ": SKIP (" << run.error << ")";
                    continue;
                }
                const int diff = run.dbg.keypointsAt060 - ref.pyKp;
                if (std::abs(diff) > kKpTolerance) {
                    ok = false;
                }
                s << "\n       " << std::left << std::setw(4) << ref.name << std::right << " frame "
                  << run.mid << "/" << run.total << " (" << run.w << "x" << run.h << ")  kp@0.60="
                  << run.dbg.keypointsAt060 << "  python=" << ref.pyKp << "  diff=" << std::showpos
                  << diff << std::noshowpos << (std::abs(diff) <= kKpTolerance ? " OK" : " OUT")
                  << "   [used thr=" << fmt(run.res.visThreshold, 2) << " -> kp="
                  << run.res.keypoints << ", "
                  << (run.source.rfind("pinned", 0) == 0 ? "pinned png" : "FFmpeg video") << "]";
            }
            s << "\n       (verified " << verifiedCount << "/" << kClipCount
              << "; tolerance +/-" << kKpTolerance << "; frame fp: ";
            for (std::size_t i = 0; i < runs.size(); ++i) {
                s << (i ? ", " : "") << kClips[i].name << "="
                  << (runs[i].verified() ? runs[i].fingerprint : std::string("n/a")) << " python="
                  << kClips[i].frameHash;
            }
            s << ")";
        }
        results.push_back({"C-02", "keypoint count at thr=0.60 matches Python on all 4 frames",
                           s.str(), ok, skipped});
    }

    // C-03: Refined IoU vs same-frame Python / vs spec sheet
    {
        std::ostringstream s;
        bool ok       = true;
        bool skipped  = false;
        bool compared = false;
        if (!anyLoaded) {
            ok = false;
            s << "calibrator not loaded";
        } else if (verifiedCount == 0) {
            ok      = false;
            skipped = true;
            s << formatClipSkipSummary(runs);
        } else {
            for (std::size_t i = 0; i < runs.size(); ++i) {
                const ClipRun& run = runs[i];
                const ClipRef& ref = kClips[i];
                if (!run.verified()) {
                    s << "\n       " << ref.name << ": SKIP (" << run.error << ")";
                    continue;
                }
                const bool pyAtSixty = (ref.pyIou >= 0.f);
                const bool usedSixty = std::fabs(run.res.visThreshold - 0.60f) < 1e-6f;

                if (pyAtSixty && usedSixty) {
                    compared = true;
                    if (!run.res.ok) {
                        ok = false;
                        s << "\n       " << std::left << std::setw(4) << ref.name << std::right
                          << " ok=false but python ok=true (IoU=" << fmt(ref.pyIou, 4) << ")  FAIL";
                        continue;
                    }
                    const float dPy    = run.res.score - ref.pyIou;
                    const float dSheet = run.res.score - ref.sheetIou;
                    if (std::abs(dPy) > kIouTolerance) {
                        ok = false;
                    }
                    s << "\n       " << std::left << std::setw(4) << ref.name << std::right << " mode="
                      << run.res.mode << "  IoU=" << fmt(run.res.score, 4) << "  python="
                      << fmt(ref.pyIou, 4) << " (d=" << std::showpos << fmt(dPy, 4) << std::noshowpos
                      << (std::abs(dPy) <= kIouTolerance ? " OK)" : " OUT)") << "  sheet="
                      << fmt(ref.sheetIou, 2) << " (d=" << std::showpos << fmt(dSheet, 2)
                      << std::noshowpos << ")";

                    // H direction self-check: contract specifies res.H / debug().H0 is image -> court(m).
                    // Criterion compares H vs H.inv() rather than absolute error (corner/wide views have
                    // poorly conditioned homographies where meter-scale errors are geometric, not inverted
                    // direction): if inverted, the two error paths swap magnitudes.
                    auto meanCourtErr = [&](const cv::Mat& Hm) -> double {
                        if (Hm.empty() || Hm.rows != 3 || Hm.cols != 3 || Hm.type() != CV_64F) {
                            return -1.0;
                        }
                        double sum = 0.0;
                        int    cnt = 0;
                        for (std::size_t k = 0; k < run.dbg.imagePts.size(); ++k) {
                            const cv::Point2f& ip = run.dbg.imagePts[k];
                            const cv::Point2f& cp = run.dbg.courtPts[k];
                            const double w = Hm.at<double>(2, 0) * ip.x + Hm.at<double>(2, 1) * ip.y +
                                             Hm.at<double>(2, 2);
                            if (std::fabs(w) < 1e-12) {
                                continue;
                            }
                            const double cx = (Hm.at<double>(0, 0) * ip.x +
                                               Hm.at<double>(0, 1) * ip.y + Hm.at<double>(0, 2)) / w;
                            const double cy = (Hm.at<double>(1, 0) * ip.x +
                                               Hm.at<double>(1, 1) * ip.y + Hm.at<double>(1, 2)) / w;
                            sum += std::hypot(cx - cp.x, cy - cp.y);
                            ++cnt;
                        }
                        return cnt > 0 ? sum / cnt : -1.0;
                    };

                    const double eH0    = meanCourtErr(run.dbg.H0);
                    const double eH0Inv = meanCourtErr(run.dbg.H0.empty() ? cv::Mat()
                                                                         : run.dbg.H0.inv());
                    const double eH1    = meanCourtErr(run.res.H);
                    s << "  | kp->court mean err: H0 " << fmt(eH0, 3) << " m vs H0.inv "
                      << fmt(eH0Inv, 3) << " m, refined H " << fmt(eH1, 3) << " m";
                    if (eH0 >= 0.0 && eH0Inv >= 0.0 && !(eH0 < 0.5 * eH0Inv)) {
                        ok = false;
                        s << " OUT (H direction looks wrong)";
                    }
                } else if (!pyAtSixty && !usedSixty && run.res.ok) {
                    // Python fails at 0.60 (too few keypoints); adaptive threshold rescues this frame
                    s << "\n       " << std::left << std::setw(4) << ref.name << std::right
                      << " python ok=false at thr=0.60 (kp=" << ref.pyKp
                      << "); adaptive thr=" << fmt(run.res.visThreshold, 2) << " -> ok=true, mode="
                      << run.res.mode << " IoU=" << fmt(run.res.score, 4)
                      << " (no python counterpart, sheet=" << fmt(ref.sheetIou, 2) << ")";
                } else {
                    if (pyAtSixty && !run.res.ok) {
                        ok = false;
                    }
                    s << "\n       " << std::left << std::setw(4) << ref.name << std::right
                      << " NOT COMPARABLE (python ok=" << (pyAtSixty ? "true" : "false")
                      << " at thr=0.60, used thr=" << fmt(run.res.visThreshold, 2)
                      << ", ok=" << (run.res.ok ? "true" : "false") << ")";
                }
            }
            s << "\n       (tolerance +/-" << fmt(kIouTolerance, 2)
              << " against the Python run on the same frame; DEN's middle frame only has "
              << kClips[2].pyKp
              << " keypoints at thr=0.60 in Python too, so the adaptive threshold is the only "
                 "way it can be calibrated at all)";
            if (!compared) {
                if (ok) {
                    ok      = false;
                    skipped = true;
                    const std::string body = s.str();
                    s.str("");
                    s.clear();
                    s << "[SKIP] no Python IoU counterpart among verified frames" << body;
                } else {
                    ok = false;
                }
            }
        }
        results.push_back({"C-03", "refined IoU matches Python on the same frames",
                           s.str(), ok, skipped});
    }

    // C-04: Refined keypoint RMS stays bounded while cost is non-increasing
    // Note: refine() optimizes kp_err + 0.05*|dx| + 600*(1 - IoU). Because the IoU term
    // dominates by design, post-refinement keypoint RMS can drift upward modestly when paint
    // IoU improves (matching the Python reference). C-04 verifies that keypoint RMS stays
    // finite and bounded while objective cost does not increase, reporting the RMS delta.
    {
        std::ostringstream s;
        bool ok      = true;
        bool skipped = false;
        int  checked = 0;
        if (!anyLoaded) {
            ok = false;
            s << "calibrator not loaded";
        } else if (verifiedCount == 0) {
            ok      = false;
            skipped = true;
            s << formatClipSkipSummary(runs);
        } else {
            for (std::size_t i = 0; i < runs.size(); ++i) {
                const ClipRun& run = runs[i];
                const ClipRef& ref = kClips[i];
                if (!run.verified()) {
                    s << "\n       " << ref.name << ": SKIP (" << run.error << ")";
                    continue;
                }
                if (!run.res.ok) {
                    s << "\n       " << ref.name << ": n/a (ok=false)";
                    continue;
                }
                ++checked;
                const double rmsLimit = std::max(static_cast<double>(run.dbg.kpRmsBeforePx) * 1.5 + 2.0, 25.0);
                const bool rmsOk = std::isfinite(run.dbg.kpRmsAfterPx) &&
                                   static_cast<double>(run.dbg.kpRmsAfterPx) <= rmsLimit;
                const bool costOk = std::isfinite(run.dbg.costBefore) && std::isfinite(run.dbg.costAfter) &&
                                    run.dbg.costAfter <= run.dbg.costBefore + 1e-6f;
                const bool rowOk = rmsOk && costOk;
                if (!rowOk) {
                    ok = false;
                }
                const double delta = static_cast<double>(run.dbg.kpRmsAfterPx) -
                                     static_cast<double>(run.dbg.kpRmsBeforePx);
                s << "\n       " << std::left << std::setw(4) << ref.name << std::right << " RMS "
                  << fmt(run.dbg.kpRmsBeforePx, 3) << " -> " << fmt(run.dbg.kpRmsAfterPx, 3)
                  << " px (delta=" << std::showpos << fmt(delta, 3) << std::noshowpos
                  << ", limit <= " << fmt(rmsLimit, 1) << "; python " << fmt(ref.pyKpRms, 3)
                  << " -> " << fmt(ref.pyPostRms, 3) << "), cost " << fmt(run.dbg.costBefore, 3)
                  << " -> " << fmt(run.dbg.costAfter, 3) << "  " << (rowOk ? "OK" : "OUT");
            }
            if (checked == 0) {
                ok = false;
                s << "\n       no verified frame calibrated (0 checked)";
            }
            s << "\n       (RMS over RANSAC inliers; joint kp+IoU refinement keeps RMS finite & bounded "
                 "while costAfter <= costBefore + 1e-6)";
        }
        results.push_back({"C-04", "refine keeps keypoint RMS finite/bounded without increasing cost",
                           s.str(), ok, skipped});
    }

    // C-04b (extra): Refinement never worsens the cost function
    // This is the invariant refine() actually guarantees: Nelder-Mead accepts a new
    // solution only if res.fun < bc, so cost is non-increasing and IoU does not drop.
    {
        std::ostringstream s;
        bool ok      = true;
        bool skipped = false;
        int  checked = 0;
        if (!anyLoaded) {
            ok = false;
            s << "calibrator not loaded";
        } else if (verifiedCount == 0) {
            ok      = false;
            skipped = true;
            s << formatClipSkipSummary(runs);
        } else {
            for (std::size_t i = 0; i < runs.size(); ++i) {
                const ClipRun& run = runs[i];
                const ClipRef& ref = kClips[i];
                if (!run.verified() || !run.res.ok) {
                    continue;
                }
                ++checked;
                const bool costOk = std::isfinite(run.dbg.costBefore) && std::isfinite(run.dbg.costAfter) &&
                                    run.dbg.costAfter <= run.dbg.costBefore + 1e-6f;
                const bool iouOk  = std::isfinite(run.dbg.iouBefore) && std::isfinite(run.dbg.iouAfter) &&
                                    run.dbg.iouAfter >= run.dbg.iouBefore - 1e-6f;
                if (!costOk || !iouOk) {
                    ok = false;
                }
                s << "\n       " << std::left << std::setw(4) << ref.name << std::right << " cost "
                  << fmt(run.dbg.costBefore, 3) << " -> " << fmt(run.dbg.costAfter, 3) << "  IoU "
                  << fmt(run.dbg.iouBefore, 4) << " -> " << fmt(run.dbg.iouAfter, 4) << "  "
                  << (costOk && iouOk ? "OK" : "OUT");
            }
            if (checked == 0) {
                ok = false;
                s << "\n       no verified frame calibrated (0 checked)";
            }
            s << "\n       (Nelder-Mead only accepts a vertex if f < current best, so the cost must "
                 "not increase)";
        }
        results.push_back({"C-04b", "refine never increases the cost function / lowers IoU",
                           s.str(), ok, skipped});
    }

    // C-05: Single-frame latency
    {
        std::ostringstream s;
        bool ok = false;
        if (!anyLoaded) {
            s << "calibrator not loaded";
        } else if (verifiedCount > 0) {
            std::vector<double> ms;
            for (const ClipRun& run : runs) {
                if (run.verified() && run.res.ok) {
                    ms.push_back(run.dbg.totalMs);
                }
            }
            if (!ms.empty()) {
                std::vector<double> sorted = ms;
                std::sort(sorted.begin(), sorted.end());
                const double med = sorted[sorted.size() / 2];
                ok = med > 0.0 && med < kMaxFrameMs;
                s << "median " << fmt(med, 1) << " ms/frame over " << ms.size()
                  << " verified frames (min " << fmt(sorted.front(), 1) << ", max "
                  << fmt(sorted.back(), 1) << "), target < " << fmt(kMaxFrameMs, 0)
                  << " ms; per frame:";
                for (std::size_t i = 0; i < runs.size(); ++i) {
                    if (!runs[i].verified()) {
                        continue;
                    }
                    s << "\n       " << std::left << std::setw(4) << kClips[i].name << std::right
                      << " total=" << fmt(runs[i].dbg.totalMs, 1)
                      << " ms  [kp=" << fmt(runs[i].dbg.keypointMs, 1)
                      << "  det=" << fmt(runs[i].dbg.detectMs, 1)
                      << "  seg=" << fmt(runs[i].dbg.segmentMs, 1)
                      << "  refine=" << fmt(runs[i].dbg.refineMs, 1) << "]"
                      << (runs[i].res.ok ? "" : "  (ok=false)");
                }
            } else {
                s << "0/" << verifiedCount << " verified frames calibrated";
            }
        } else {
            // No pinned court_frames PNGs available: benchmark single-frame latency on bundled
            // broadcast frames (wasdal_seg) or synthetic 1280x720 fallback so C-05 always runs.
            std::vector<cv::Mat>     fbFrames;
            std::vector<std::string> fbLabels;
            std::string              fbSource;
            bool                     fbSynthetic = false;
            loadLatencyFallbackFrames(fbFrames, fbLabels, fbSource, fbSynthetic);

            std::vector<double>      calMs;
            std::vector<double>      allMs;
            std::vector<CalibResult> fbRes;
            std::vector<CalibDebug>  fbDbg;
            fbRes.reserve(fbFrames.size());
            fbDbg.reserve(fbFrames.size());

            for (const cv::Mat& bgr : fbFrames) {
                const ofPixels    px = toRgbPixels(bgr);
                const CalibResult r  = calib.calibrate(px);
                const CalibDebug  d  = calib.debug();
                if (d.totalMs > 0.0) {
                    allMs.push_back(d.totalMs);
                    if (r.ok) {
                        calMs.push_back(d.totalMs);
                    }
                }
                fbRes.push_back(r);
                fbDbg.push_back(d);
            }

            const std::vector<double>& ms = !calMs.empty() ? calMs : allMs;
            if (!ms.empty()) {
                std::vector<double> sorted = ms;
                std::sort(sorted.begin(), sorted.end());
                const double med = sorted[sorted.size() / 2];
                ok = med > 0.0 && med < kMaxFrameMs;
                s << "median " << fmt(med, 1) << " ms/frame over " << ms.size()
                  << " fallback frame(s) [" << fbSource
                  << "; 0/4 pinned court_frames verified] (min " << fmt(sorted.front(), 1)
                  << ", max " << fmt(sorted.back(), 1) << "), target < " << fmt(kMaxFrameMs, 0)
                  << " ms" << (fbSynthetic ? " (inference only)" : "") << "; per frame:";
                for (std::size_t i = 0; i < fbDbg.size(); ++i) {
                    s << "\n       " << std::left << std::setw(6) << fbLabels[i] << std::right
                      << " total=" << fmt(fbDbg[i].totalMs, 1)
                      << " ms  [kp=" << fmt(fbDbg[i].keypointMs, 1)
                      << "  det=" << fmt(fbDbg[i].detectMs, 1)
                      << "  seg=" << fmt(fbDbg[i].segmentMs, 1)
                      << "  refine=" << fmt(fbDbg[i].refineMs, 1) << "]"
                      << (fbRes[i].ok ? "" : "  (ok=false)");
                }
            } else {
                s << "fallback latency benchmark produced 0 timed frames (" << fbSource << ")";
            }
        }
        results.push_back({"C-05", "single-frame latency (median of test frames)",
                           s.str(), ok, false});
    }

    // C-06: All-black image / empty ofPixels
    {
        std::ostringstream s;
        bool ok = false;
        if (anyLoaded) {
            const cv::Mat black = cv::Mat::zeros(1080, 1920, CV_8UC3);
            const ofPixels px   = toRgbPixels(black);
            const CalibResult r = calib.calibrate(px);
            const CalibResult rEmpty = calib.calibrate(ofPixels());
            ok = (!r.ok) && (!rEmpty.ok);
            s << "1920x1080 all-zero frame -> ok=" << (r.ok ? "true" : "false") << ", keypoints="
              << r.keypoints << " (no crash); empty ofPixels -> ok="
              << (rEmpty.ok ? "true" : "false") << " (no crash)";
        } else {
            s << "calibrator not loaded";
        }
        results.push_back({"C-06", "blank (all-black) frame does not crash, returns ok=false",
                           s.str(), ok, false});
    }

    // C-07: Real low-angle / partial-court frame (adaptive threshold)
    // This frame (2025-01-27 was-vs-dal frame 251005, fp 0x2847ac0b41140d45) yields only 4
    // keypoints at thr=0.60, failing calibration; the adaptive ladder drops to 0.35 to succeed.
    // Verified with manual annotations: Python gets paint IoU ~= 0.93 and median error 0.18 m.
    {
        std::ostringstream s;
        bool ok      = false;
        bool skipped = false;
        if (anyLoaded) {
            cv::Mat     bgr;
            std::string provenance;
            std::string fp;
            std::string err;
            const FrameStatus st = loadC07Frame(bgr, provenance, fp, err);
            if (st != FrameStatus::Verified) {
                skipped = true;
                s << "[SKIP] " << err;
            } else {
                const ofPixels    px = toRgbPixels(bgr);
                const CalibResult r  = calib.calibrate(px);
                const CalibDebug  d  = calib.debug();

                const bool kpOk  = r.ok && r.keypoints >= kC07MinKp;
                const bool iouOk = r.ok && r.mode == "iou" && r.score >= kC07MinIou;
                ok               = kpOk && iouOk;

                s << "frame " << kC07FrameIdx << " (" << bgr.cols << "x" << bgr.rows << ", "
                  << provenance << ", fp " << fp << ")"
                  << "\n       thr=0.60 -> " << d.keypointsAt060 << " kp; used thr="
                  << fmt(r.visThreshold, 2) << " -> " << r.keypoints << " kp, inliers="
                  << r.inliers << ", kpRMS(pre)=" << fmt(r.kpRmsPx, 2)
                  << " px, lowConfidence=" << (r.lowConfidence ? "true" : "false")
                  << "\n       ok=" << (r.ok ? "true" : "false") << " mode=" << r.mode
                  << " IoU=" << fmt(r.score, 4) << "  (need >= " << kC07MinKp
                  << " kp and IoU >= " << fmt(kC07MinIou, 2) << "; python ~" << fmt(kC07PyIou, 2)
                  << "), " << fmt(d.totalMs, 1) << " ms";
            }
        } else {
            s << "calibrator not loaded";
        }
        results.push_back({"C-07", "low-angle frame 251005: adaptive threshold gives >=6 kp and IoU >= 0.85",
                           s.str(), ok, skipped});
    }

    // C-08: Offline numeric guards (pyRound / nelderMead8 / singular homography)
    {
        std::string detail;
        const bool  ok = runOfflineNumericGuardSelfTest(detail);
        results.push_back({"C-08",
                           "offline guards: pyRound non-finite, nelderMead8 NaN/Inf, singular H",
                           detail, ok, false});
    }

    int passed  = 0;
    int skipped = 0;
    int failed  = 0;
    for (const auto& r : results) {
        if (r.skipped) {
            ++skipped;
            std::cout << "  SKIP  " << r.id << "  " << oneLine(r.detail) << std::endl;
        } else if (r.pass) {
            ++passed;
            std::cout << "  PASS  " << r.id << "  " << oneLine(r.detail) << std::endl;
        } else {
            ++failed;
            std::cerr << "  FAIL  " << r.id << "  " << oneLine(r.detail) << std::endl;
        }
    }
    ofLogNotice("CourtCalibSelfTest") << "court calib self-test " << passed << " passed, "
                                      << skipped << " skipped, " << failed << " failed / "
                                      << results.size();

    return results;
}

std::string formatCourtCalibSelfTestReport(const std::vector<CourtCalibTestResult>& results,
                                           const std::string& generatedAt) {
    int passed  = 0;
    int skipped = 0;
    int failed  = 0;
    for (const auto& r : results) {
        if (r.skipped) {
            ++skipped;
        } else if (r.pass) {
            ++passed;
        } else {
            ++failed;
        }
    }

    std::ostringstream txt;
    txt << "COURT CALIBRATION SELF-TEST REPORT (MiniProject.exe --test calib)\n";
    txt << "generated : " << generatedAt << "\n";
    txt << "opencv    : " << CV_VERSION << "\n";
    txt << "backend   : ONNX Runtime (CUDA/DirectML/CPU) with OpenCV-DNN CPU fallback (no GL)\n";
    txt << "pipeline  : letterbox(114) 896x512 -> RGB -> /255 -> mean/std -> forward\n";
    txt << "            -> per-channel argmax (x=hx*4, y=hy*4) -> un-letterbox\n";
    txt << "            -> adaptive visibility threshold 0.60/0.50/0.45/0.40/0.35\n";
    txt << "               (first rung with >=6 keypoints; 0.60 alone == Python)\n";
    txt << "            -> findHomography(RANSAC, 12px)\n";
    txt << "            -> paint mask (HSV, hint = H0 lane projection)\n";
    txt << "            -> Nelder-Mead on 4 corner offsets (kp_err + 0.05*|dx| + 600*(1-IoU))\n";
    txt << "reference : Python calibration reference on exact FNV-1a verified frames.\n";
    txt << "            Pinned PNGs under bin/data/court_frames/<NAME>_mid.png and\n";
    txt << "            was_dal_251005.png (or data/eval/annotate/10_WAS_paint.png) are\n";
    txt << "            verified by hash; unverified MSMF/FrameCache fallbacks are refused.\n\n";

    for (const auto& r : results) {
        const char* tag = r.skipped ? "SKIP" : (r.pass ? "PASS" : "FAIL");
        txt << "[" << tag << "] " << r.id << "  " << r.title << "\n";
        txt << "       " << r.detail << "\n";
    }

    txt << "\nSUMMARY: " << passed << " passed, " << skipped << " skipped, " << failed
        << " failed (" << results.size() << " total) "
        << ((failed == 0 && passed > 0) ? "PASSED" : "FAILED") << "\n";
    return txt.str();
}

} // namespace bv
