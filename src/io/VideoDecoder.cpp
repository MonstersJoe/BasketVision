// VideoDecoder.cpp
//
// Single responsibility: sequential cv::VideoCapture decoding -> RGB24 ofPixels.
//
// Key constraints (per docs/adr/0003 and ARCHITECTURE.md §5.2):
//   * NEVER call cap.set(CAP_PROP_POS_FRAMES) / set(CAP_PROP_POS_MSEC):
//     MSMF seeking triggers `mmco: unref short failure` on some H.264 clips.
//     This file only performs open + sequential read.
//   * No GL calls and no ofTexture allocations.
//   * No exceptions: cv::Exception is caught at open()/next() boundaries and returns false.

#include "VideoDecoder.h"

#include "ofLog.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace bv {
namespace {

// Sanity-check container-reported fps; treat implausible values as unavailable.
bool plausibleFps(double v) {
    return std::isfinite(v) && v > 0.001 && v < 1000.0;
}

bool hasNonAscii(std::string_view s) {
    for (const char c : s) {
        if (static_cast<unsigned char>(c) >= 0x80u) return true;
    }
    return false;
}

#ifdef _WIN32
bool mbToWide(UINT codePage, DWORD flags, std::string_view src, std::wstring& dst) {
    dst.clear();
    if (src.empty()) return true;
    const int srcLen = static_cast<int>(src.size());
    const int n = ::MultiByteToWideChar(codePage, flags, src.data(), srcLen, nullptr, 0);
    if (n <= 0) return false;
    dst.resize(static_cast<std::size_t>(n));
    return ::MultiByteToWideChar(codePage, flags, src.data(), srcLen, dst.data(), n) == n;
}

bool wideToAcp(const std::wstring& ws, std::string& dst) {
    dst.clear();
    if (ws.empty()) return true;
    const int wsLen = static_cast<int>(ws.size());
    BOOL unmapped = FALSE;
    const int n = ::WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, ws.data(), wsLen,
                                        nullptr, 0, nullptr, &unmapped);
    if (n <= 0 || unmapped) return false;
    dst.resize(static_cast<std::size_t>(n));
    return ::WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, ws.data(), wsLen,
                                 dst.data(), n, nullptr, &unmapped) == n && !unmapped;
}
#endif

bool resolveExistingFsPath(std::string_view raw, std::filesystem::path& out) {
    std::error_code ec;
#ifdef _WIN32
    std::wstring wUtf8;
    if (mbToWide(CP_UTF8, MB_ERR_INVALID_CHARS, raw, wUtf8)) {
        std::filesystem::path utf8Cand(wUtf8);
        if (std::filesystem::exists(utf8Cand, ec) && !ec) {
            out = std::move(utf8Cand);
            return true;
        }
    }
    if (hasNonAscii(raw)) {
        std::wstring wAcp;
        if (mbToWide(CP_ACP, 0, raw, wAcp)) {
            std::filesystem::path acpCand(wAcp);
            ec.clear();
            if (std::filesystem::exists(acpCand, ec) && !ec) {
                out = std::move(acpCand);
                return true;
            }
        }
    }
    if (!wUtf8.empty()) out = std::filesystem::path(wUtf8);
    return false;
#else
    if (raw.empty()) return false;
    std::filesystem::path utf8Cand(
        std::u8string_view(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
    if (std::filesystem::exists(utf8Cand, ec) && !ec) {
        out = std::move(utf8Cand);
        return true;
    }
    if (hasNonAscii(raw)) {
        try {
            std::filesystem::path nativeCand(raw);
            ec.clear();
            if (std::filesystem::exists(nativeCand, ec) && !ec) {
                out = std::move(nativeCand);
                return true;
            }
        } catch (...) {
        }
    }
    out = std::move(utf8Cand);
    return false;
#endif
}

std::string toNarrowOpenCvPath(const std::filesystem::path& p) {
#ifdef _WIN32
    const std::wstring w = p.wstring();
    if (w.empty()) return std::string();
    std::string narrow;
    if (wideToAcp(w, narrow)) return narrow;

    const DWORD shortLen = ::GetShortPathNameW(w.c_str(), nullptr, 0);
    if (shortLen > 0) {
        std::wstring shortW(static_cast<std::size_t>(shortLen), L'\0');
        const DWORD got = ::GetShortPathNameW(w.c_str(), shortW.data(), shortLen);
        if (got > 0 && got < shortLen) {
            shortW.resize(static_cast<std::size_t>(got));
            if (wideToAcp(shortW, narrow)) return narrow;
        }
    }
#endif
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

} // namespace

struct VideoDecoder::Scratch {
    cv::Mat rawFrame;
};

VideoDecoder::VideoDecoder() = default;

VideoDecoder::~VideoDecoder() { close(); }

void VideoDecoder::close() {
    if (cap_) {
        cap_->release();
        cap_.reset();
    }
    scratch_.reset();
    info_       = VideoInfo{};
    framesRead_ = 0;
    hadError_   = false;
}

bool VideoDecoder::isOpen() const { return cap_ && cap_->isOpened(); }

bool VideoDecoder::open(const std::string& path) {
    close();

    if (path.empty()) {
        ofLogError("VideoDecoder") << "open(): empty path";
        return false;
    }

    std::error_code ec;
    std::filesystem::path fsPath;
    if (!resolveExistingFsPath(path, fsPath)) {
        ofLogError("VideoDecoder") << "open(): file does not exist: " << path;
        return false;
    }
    if (!std::filesystem::is_regular_file(fsPath, ec) || ec) {
        ofLogError("VideoDecoder") << "open(): not a regular file: " << path;
        return false;
    }

    try {
        cap_ = std::make_unique<cv::VideoCapture>();
        const std::string openPath = toNarrowOpenCvPath(fsPath);
        // Let OpenCV choose the default backend (MSMF on Windows) without setting properties.
        if (!cap_->open(openPath)) {
            ofLogError("VideoDecoder") << "open(): VideoCapture failed to open " << path;
            close();
            return false;
        }
        if (!cap_->isOpened()) {
            ofLogError("VideoDecoder") << "open(): isOpened() == false " << path;
            close();
            return false;
        }

        info_.source = path;

        const double w = cap_->get(cv::CAP_PROP_FRAME_WIDTH);
        const double h = cap_->get(cv::CAP_PROP_FRAME_HEIGHT);
        info_.width  = (std::isfinite(w) && w > 0.0 && w < 100000.0) ? static_cast<int>(std::lround(w)) : 0;
        info_.height = (std::isfinite(h) && h > 0.0 && h < 100000.0) ? static_cast<int>(std::lround(h)) : 0;

        const double fps = cap_->get(cv::CAP_PROP_FPS);
        info_.fps        = plausibleFps(fps) ? fps : 0.0;

        const double n = cap_->get(cv::CAP_PROP_FRAME_COUNT);
        info_.reportedFrames =
            (std::isfinite(n) && n > 0.0 && n < 1.0e9) ? static_cast<long long>(std::llround(n)) : 0;

        std::string backend;
        try {
            backend = cap_->getBackendName();   // Diagnostic only; failure does not affect decoding
        } catch (const std::exception&) {
            backend = "?";
        }

        ofLogNotice("VideoDecoder") << "opened " << path << "  " << info_.width << "x" << info_.height
                                    << "  fps=" << info_.fps << "  reportedFrames=" << info_.reportedFrames
                                    << "  backend=" << backend;
        return true;
    } catch (const std::exception& e) {
        ofLogError("VideoDecoder") << "open(): decoder threw exception: " << e.what();
        close();
        return false;
    } catch (...) {
        ofLogError("VideoDecoder") << "open(): decoder threw unknown exception";
        close();
        return false;
    }
}

bool VideoDecoder::next(ofPixels& outRgb) {
    if (!isOpen()) {
        ofLogError("VideoDecoder") << "next(): decoder is not open";
        return false;
    }

    try {
        if (!scratch_) scratch_ = std::make_unique<Scratch>();
        cv::Mat& frame = scratch_->rawFrame;
        if (!cap_->read(frame)) {
            // Normal EOF or backend error; hadError_ distinguishes the two for FrameCache.
            return false;
        }
        if (frame.empty()) {
            hadError_ = true;
            ofLogError("VideoDecoder") << "next(): decoded empty frame (index " << framesRead_ << ")";
            return false;
        }

        const int w = frame.cols;
        const int h = frame.rows;
        if (w <= 0 || h <= 0) {
            hadError_ = true;
            ofLogError("VideoDecoder") << "next(): invalid frame size " << w << "x" << h;
            return false;
        }

        // Some backends do not report dimensions until the first frame; lock dimensions afterwards.
        if (info_.width <= 0 || info_.height <= 0) {
            info_.width  = w;
            info_.height = h;
        } else if (w != info_.width || h != info_.height) {
            hadError_ = true;
            ofLogError("VideoDecoder") << "next(): frame size changed " << w << "x" << h << " != initial "
                                       << info_.width << "x" << info_.height << " (incompatible with cache format)";
            return false;
        }

        if (frame.depth() != CV_8U) {
            hadError_ = true;
            ofLogError("VideoDecoder") << "next(): expected 8-bit frame (depth=" << frame.depth() << ")";
            return false;
        }

        const int ch = frame.channels();
        int cvtCode = -1;
        if (ch == 3) {
            cvtCode = cv::COLOR_BGR2RGB;
        } else if (ch == 4) {
            cvtCode = cv::COLOR_BGRA2RGB;
        } else if (ch == 1) {
            cvtCode = cv::COLOR_GRAY2RGB;
        } else {
            hadError_ = true;
            ofLogError("VideoDecoder") << "next(): unsupported channel count " << ch;
            return false;
        }

        // Reallocate only when dimensions or pixel format change, then convert directly into outRgb.
        if (static_cast<int>(outRgb.getWidth()) != w || static_cast<int>(outRgb.getHeight()) != h ||
            outRgb.getNumChannels() != 3 || outRgb.getPixelFormat() != OF_PIXELS_RGB) {
            outRgb.allocate(w, h, OF_PIXELS_RGB);
        }

        cv::Mat dstRgb(h, w, CV_8UC3, outRgb.getData());
        cv::cvtColor(frame, dstRgb, cvtCode);
        if (dstRgb.data != outRgb.getData()) {
            if (!dstRgb.isContinuous()) dstRgb = dstRgb.clone();
            const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
            std::memcpy(outRgb.getData(), dstRgb.data, bytes);
        }

        ++framesRead_;
        return true;
    } catch (const std::exception& e) {
        hadError_ = true;
        ofLogError("VideoDecoder") << "next(): decoder threw exception: " << e.what();
        return false;
    } catch (...) {
        hadError_ = true;
        ofLogError("VideoDecoder") << "next(): decoder threw unknown exception";
        return false;
    }
}

} // namespace bv
