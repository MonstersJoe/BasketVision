#pragma once

// ColorFeature - Team color feature (header-only)
//
// Compresses a player's torso crop into a 3D color vector:
//
//     a = S*cos(2*pi*H/180)     b = S*sin(2*pi*H/180)     v = V
//
// Why this design (three empirical findings from real footage):
//
// 1) **Do not use raw hue**. The project footage includes "dark navy vs pure
//    white" matchups. White jerseys have undefined hue (saturation ~= 0), so
//    clustering by hue alone lumps the entire white team together. Encoding
//    saturation into color-wheel coordinates (a, b) and adding brightness v
//    separates "white (low S, high V)" from "navy (medium S, low V)" in
//    feature space.
//
// 2) **Must mask out local floor background**. In wide-angle views a player
//    may be only 40x80 px, with plenty of hardwood floor inside the bounding
//    box. The floor's beige color (high saturation + medium-high brightness)
//    pulls every player's feature toward the same point, making teams
//    inseparable. Solution: sample a "background ring" around the box to
//    estimate the per-frame floor color via median, and discard torso pixels
//    sufficiently close to it.
//
// 3) **Use median instead of mean**. Remaining background/shadow pixels act
//    as outliers rather than noise, and the median is robust to them.
//
// Only pure functions live here (no GL, no state), so both vision/ and app/
// can share the exact same implementation.

#include "core/Types.h"
#include "ofPixels.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace bv {

struct ColorFeat {
    float a    = 0.f;
    float b    = 0.f;
    float v    = 0.f;
    float edge = 0.f;   // Texture term: normalized horizontal gradient energy in torso region (higher for striped shirts)
    int   n    = 0;     // Number of pixels included in statistics
    bool  ok   = false;
};

namespace detail {

inline cv::Mat rgbViewOf(const ofPixels& px) {
    return cv::Mat(static_cast<int>(px.getHeight()), static_cast<int>(px.getWidth()), CV_8UC3,
                   const_cast<unsigned char*>(px.getData()));
}

// Central jersey patch in source pixels. Clip it before reading a player at the image edge.
inline cv::Rect torsoRegion(const ofPixels& px, const ofRectangle& box) {
    if (!std::isfinite(box.x) || !std::isfinite(box.y) ||
        !std::isfinite(box.width) || !std::isfinite(box.height) ||
        box.width <= 0.f || box.height <= 0.f) {
        return {};
    }
    const float fw = static_cast<float>(px.getWidth());
    const float fh = static_cast<float>(px.getHeight());
    const float fx0 = std::floor(box.x + box.width * 0.30f);
    const float fy0 = std::floor(box.y + box.height * 0.18f);
    const float fx1 = std::ceil(box.x + box.width * 0.70f);
    const float fy1 = std::ceil(box.y + box.height * 0.45f);
    if (!std::isfinite(fx0) || !std::isfinite(fy0) || !std::isfinite(fx1) || !std::isfinite(fy1)) {
        return {};
    }
    const int x0 = static_cast<int>(std::clamp(fx0, 0.f, fw));
    const int y0 = static_cast<int>(std::clamp(fy0, 0.f, fh));
    const int x1 = static_cast<int>(std::clamp(fx1, 0.f, fw));
    const int y1 = static_cast<int>(std::clamp(fy1, 0.f, fh));
    if (x1 - x0 < 4 || y1 - y0 < 4) return {};
    return {x0, y0, x1 - x0, y1 - y0};
}

// Sample background (floor) color from a ring around the box; return false if unavailable.
inline bool localBackground(const ofPixels& px, const ofRectangle& box, cv::Vec3b& out) {
    if (px.getData() == nullptr || px.getNumChannels() != 3) return false;
    if (!std::isfinite(box.x) || !std::isfinite(box.y) ||
        !std::isfinite(box.width) || !std::isfinite(box.height) ||
        box.width <= 0.f || box.height <= 0.f) {
        return false;
    }
    cv::Mat rgb = rgbViewOf(px);
    const int w = rgb.cols, h = rgb.rows;
    if (w <= 0 || h <= 0) return false;
    const float fw = static_cast<float>(w);
    const float fh = static_cast<float>(h);
    const float pad = std::max(4.f, 0.35f * std::min(box.width, box.height));
    const float fx0 = box.x - pad;
    const float fy0 = box.y + box.height * 0.55f;   // Sample near lower body only
    const float fx1 = box.x + box.width + pad;
    const float fy1 = box.y + box.height + pad * 0.5f;
    if (!std::isfinite(pad) || !std::isfinite(fx0) || !std::isfinite(fy0) ||
        !std::isfinite(fx1) || !std::isfinite(fy1)) {
        return false;
    }
    const int x0 = static_cast<int>(std::clamp(fx0, 0.f, fw));
    const int y0 = static_cast<int>(std::clamp(fy0, 0.f, fh));
    const int x1 = static_cast<int>(std::clamp(fx1, 0.f, fw));
    const int y1 = static_cast<int>(std::clamp(fy1, 0.f, fh));
    if (x1 - x0 < 8 || y1 - y0 < 6) return false;

    std::array<int, 256> hr{}, hg{}, hb{};
    int count = 0;
    for (int y = y0; y < y1; y += 2) {
        const unsigned char* p = rgb.ptr<unsigned char>(y);
        for (int x = x0; x < x1; x += 2) {
            // Keep only pixels outside the player bounding box
            const bool inside = (x >= box.x + 2 && x <= box.x + box.width - 2 &&
                                 y >= box.y + 2 && y <= box.y + box.height - 2);
            if (inside) continue;
            const int k = x * 3;
            const int rCh = p[k], gCh = p[k + 1], bCh = p[k + 2];
            if (rCh + gCh + bCh < 60) continue;
            // Dark painted floor areas (e.g., dark blue key) resemble dark jerseys; do not treat as wood floor background.
            if (std::max(rCh, std::max(gCh, bCh)) < 95 && bCh > rCh + 10) continue;
            ++hr[static_cast<std::size_t>(rCh)];
            ++hg[static_cast<std::size_t>(gCh)];
            ++hb[static_cast<std::size_t>(bCh)];
            ++count;
        }
    }
    if (count < 24) return false;
    const int mid = count / 2;
    auto histMed = [mid](const std::array<int, 256>& h) -> unsigned char {
        int acc = 0;
        for (int v = 0; v < 256; ++v) {
            acc += h[static_cast<std::size_t>(v)];
            if (acc > mid) return static_cast<unsigned char>(v);
        }
        return 255;
    };
    out = cv::Vec3b(histMed(hb), histMed(hg), histMed(hr));
    return true;
}

inline const std::array<float, 180>& hueCosLut() {
    static const std::array<float, 180> kLut = []() {
        std::array<float, 180> lut{};
        for (int h = 0; h < 180; ++h) lut[static_cast<std::size_t>(h)] = std::cos(static_cast<float>(h) * 0.03490658503988659f);
        return lut;
    }();
    return kLut;
}

inline const std::array<float, 180>& hueSinLut() {
    static const std::array<float, 180> kLut = []() {
        std::array<float, 180> lut{};
        for (int h = 0; h < 180; ++h) lut[static_cast<std::size_t>(h)] = std::sin(static_cast<float>(h) * 0.03490658503988659f);
        return lut;
    }();
    return kLut;
}

} // namespace detail

// Compute statistics over the torso region (center 40% width, 18%..45% height of box),
// excluding pixels close to the floor color.
// box is in image pixel coordinates; px must be 8-bit RGB (oF default).
inline ColorFeat torsoFeature(const ofPixels& px, const ofRectangle& box) {
    ColorFeat f;
    if (px.getData() == nullptr || px.getNumChannels() != 3) return f;

    cv::Vec3b bg;
    const bool hasBg = detail::localBackground(px, box, bg);
    // RGB distance threshold to floor color: 60 (max 441). Dark jerseys and pure white are kept,
    // while hardwood/blue painted floor is discarded.
    // Instead of a fixed threshold, keep the "farthest 30%" of pixels from the floor color (see below).

    const cv::Rect torso = detail::torsoRegion(px, box);
    if (torso.empty()) return f;
    const cv::Mat roi = detail::rgbViewOf(px)(torso);
    const std::size_t area =
        static_cast<std::size_t>(torso.width) * static_cast<std::size_t>(torso.height);

    // Use stack buffers for normal torso crops (<= 2048 px) to avoid 7 heap allocations per player.
    constexpr std::size_t kMaxStackPixels = 2048;
    std::array<unsigned char, kMaxStackPixels * 3u> hsvStack;
    cv::Mat hsvHeap;
    cv::Mat hsv = (area <= kMaxStackPixels)
                      ? cv::Mat(torso.height, torso.width, CV_8UC3, hsvStack.data())
                      : hsvHeap;
    cv::cvtColor(roi, hsv, cv::COLOR_RGB2HSV);

    std::array<float, kMaxStackPixels> dist2Stack;
    std::array<float, kMaxStackPixels> sortedStack;
    std::vector<float> dist2Heap;
    std::vector<float> sortedHeap;
    float* dist2Ptr = nullptr;
    std::size_t dist2Count = 0;

    // Keep only the pixels farthest from the floor color.
    if (hasBg && area > 0) {
        if (area <= kMaxStackPixels) {
            dist2Ptr = dist2Stack.data();
        } else {
            dist2Heap.resize(area);
            dist2Ptr = dist2Heap.data();
        }
        for (int y = 0; y < hsv.rows; ++y) {
            const unsigned char* pc = roi.ptr<unsigned char>(y);
            for (int x = 0; x < hsv.cols; ++x) {
                const int k = x * 3;
                const int dr = static_cast<int>(pc[k]) - bg[2];
                const int dg = static_cast<int>(pc[k + 1]) - bg[1];
                const int db = static_cast<int>(pc[k + 2]) - bg[0];
                dist2Ptr[dist2Count++] = static_cast<float>(dr * dr + dg * dg + db * db);
            }
        }
    }
    float keepThreshold = -1.f;
    if (hasBg && dist2Count > 0) {
        float* sortedPtr = nullptr;
        if (dist2Count <= kMaxStackPixels) {
            std::copy_n(dist2Ptr, dist2Count, sortedStack.data());
            sortedPtr = sortedStack.data();
        } else {
            sortedHeap.assign(dist2Ptr, dist2Ptr + dist2Count);
            sortedPtr = sortedHeap.data();
        }
        const std::size_t top = dist2Count - static_cast<std::size_t>(dist2Count * 0.30);
        std::nth_element(sortedPtr, sortedPtr + top, sortedPtr + dist2Count);
        keepThreshold = sortedPtr[top];
    }

    const auto& cosLut = detail::hueCosLut();
    const auto& sinLut = detail::hueSinLut();
    std::array<float, kMaxStackPixels> avStack, bvStack, vvStack, evStack;
    std::vector<float> avHeap, bvHeap, vvHeap, evHeap;
    float* avPtr = nullptr;
    float* bvPtr = nullptr;
    float* vvPtr = nullptr;
    float* evPtr = nullptr;
    if (area <= kMaxStackPixels) {
        avPtr = avStack.data();
        bvPtr = bvStack.data();
        vvPtr = vvStack.data();
        evPtr = evStack.data();
    } else {
        avHeap.resize(area);
        bvHeap.resize(area);
        vvHeap.resize(area);
        evHeap.resize(area);
        avPtr = avHeap.data();
        bvPtr = bvHeap.data();
        vvPtr = vvHeap.data();
        evPtr = evHeap.data();
    }

    std::size_t outCount = 0;
    for (int y = 0; y < hsv.rows; ++y) {
        const unsigned char* ph = hsv.ptr<unsigned char>(y);
        const unsigned char* pc = roi.ptr<unsigned char>(y);
        for (int x = 1; x + 1 < hsv.cols; ++x) {
            const int k = x * 3;
            const int Hi = std::min(179, static_cast<int>(ph[k]));
            const float S = static_cast<float>(ph[k + 1]) * (1.f / 255.f);
            const float V = static_cast<float>(ph[k + 2]) * (1.f / 255.f);
            if (V < 0.08f) continue;                       // Skip near-black pixels (shorts/shadows)

            if (hasBg && keepThreshold >= 0.f) {
                const bool darkJersey = (V < 0.30f && std::max(bg[0], std::max(bg[1], bg[2])) >= 105);
                const bool crispLightJersey = (S < 0.22f && V > 0.68f);
                const std::size_t rr = static_cast<std::size_t>(y * hsv.cols + x);
                if (!darkJersey && !crispLightJersey &&
                    rr < dist2Count && dist2Ptr[rr] < keepThreshold) {
                    continue;
                }
            }

            avPtr[outCount] = S * cosLut[static_cast<std::size_t>(Hi)];
            bvPtr[outCount] = S * sinLut[static_cast<std::size_t>(Hi)];
            vvPtr[outCount] = V;

            // Texture: horizontal brightness difference between left/right neighbors. Referee
            // vertical-stripe shirts score noticeably higher than solid jerseys; jersey numbers
            // also contribute slightly, though their area fraction is small.
            const int lumL = pc[k - 3] + pc[k - 2] + pc[k - 1];
            const int lumR = pc[k + 3] + pc[k + 4] + pc[k + 5];
            evPtr[outCount] = std::fabs(static_cast<float>(lumR - lumL)) / 765.f;
            ++outCount;
        }
    }
    const int n = static_cast<int>(outCount);
    if (n < 40) return f;

    auto median = [outCount](float* v) {
        const std::size_t mid = outCount / 2u;
        std::nth_element(v, v + mid, v + outCount);
        return v[mid];
    };
    f.a    = median(avPtr);
    f.b    = median(bvPtr);
    f.v    = median(vvPtr);
    f.edge = median(evPtr);
    f.n    = n;
    f.ok   = true;
    return f;
}

// Brightness is more stable than hue (hue becomes noisy at low saturation), so weight v higher.
inline float featDist2(const ColorFeat& x, const ColorFeat& y) {
    const float da = x.a - y.a;
    const float db = x.b - y.b;
    const float dv = (x.v - y.v) * 1.5f;
    return da * da + db * db + dv * dv;
}

} // namespace bv
