#pragma once

// FloorOcclusion -- Court-metre floor geometry helpers and foreground leg occlusion mask engine.
//
// Coordinates and units:
//   - Court geometry inputs (centerM, aM, bM, radiusM, dashM, gapM) are in court metres (m).
//   - Clipped polygons, emitted segments, bounds, contentRect, clipRect, and screenRect are in screen pixels (px).
//   - ForegroundPatch::srcRoi and rgbPixels indexing are in source image pixels (px).
//   - Header-only and GL-free so both Shell.cpp (GL) and TacticalCardDraw.cpp / tests (CPU) share one source of truth.

#include "ofMain.h"

#include "core/FloorTunerParams.h"
#include "core/Types.h"
#include "ui/Chalkboard.h"
#include "ui/DrawUtil.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

namespace bv {
namespace ui {
namespace floor_fx {

constexpr float kMaxProjectedPx      = 1.0e4f;
constexpr float kGuardContestRadiusM = 1.50f; // Defender floor contest circle radius (m)
constexpr float kOpenCatchOuterM     = 1.10f; // Open-receiver outer floor catch halo radius (m)
constexpr float kOpenCatchInnerM     = 0.78f; // Open-receiver inner floor catch ring radius (m)
constexpr float kWhatIfGhostM        = 0.65f; // What-If baseline ghost floor ring radius (m)
constexpr float kWhatIfTargetM       = 0.75f; // What-If edited target floor ring radius (m)
constexpr float kFocusFootRingM      = 0.38f; // Dual-selected player foot anchor ring radius (m)
constexpr float kOpenSpacingDistM    = 3.50f; // Pairwise open separation color threshold (m)
constexpr float kScreenCloseDistM    = 1.10f; // Pairwise tight screen separation color threshold (m)
constexpr int   kFloorZoneSegments   = 32;    // Polygon vertex count for projected court circles

// True when a projected screen-space point (px) is finite and within sanity limits.
inline bool isSaneScreenPt(const glm::vec2& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) &&
           std::fabs(p.x) < kMaxProjectedPx && std::fabs(p.y) < kMaxProjectedPx;
}

// Project a court-metre circle centered at centerM (m) with radiusM (m) into a Sutherland-Hodgman
// clipped polygon in screen pixels (px) against clipRect. Returns empty if unprojectable or clipped away.
inline std::vector<glm::vec2> projectCourtCirclePoly(const glm::vec2& centerM, float radiusM,
                                                     const ofRectangle& clipRect,
                                                     const Chalkboard::CourtProjector& project,
                                                     int segments = 32) {
    if (!project || !std::isfinite(centerM.x) || !std::isfinite(centerM.y) ||
        !std::isfinite(radiusM) || radiusM <= 1e-4f || segments < 3) {
        return {};
    }
    std::vector<glm::vec2> poly;
    poly.reserve(static_cast<std::size_t>(segments));
    for (int i = 0; i < segments; ++i) {
        const float ang = (6.28318530718f * static_cast<float>(i)) / static_cast<float>(segments);
        const glm::vec2 s = project(glm::vec2(centerM.x + radiusM * std::cos(ang),
                                              centerM.y + radiusM * std::sin(ang)));
        if (!isSaneScreenPt(s)) return {};
        poly.push_back(s);
    }
    return draw::clipPolygon(poly, clipRect);
}

// Emit perspective-foreshortened dashed segments from aM to bM (court metres) with dashM / gapM (m),
// projected and clipped against clipRect (screen px), invoking onSeg(aScreenPx, bScreenPx).
inline void emitCourtDashedLine(const glm::vec2& aM, const glm::vec2& bM,
                                float dashM, float gapM,
                                const ofRectangle& clipRect,
                                const Chalkboard::CourtProjector& project,
                                const std::function<void(const glm::vec2&, const glm::vec2&)>& onSeg) {
    if (!project || !onSeg) return;
    if (!std::isfinite(aM.x) || !std::isfinite(aM.y) || !std::isfinite(bM.x) || !std::isfinite(bM.y)) return;
    if (!std::isfinite(dashM) || !std::isfinite(gapM) || dashM <= 1e-4f || gapM < 0.f || (dashM + gapM) <= 1e-4f) {
        return;
    }
    const glm::vec2 diff = bM - aM;
    const float len = glm::length(diff);
    if (!std::isfinite(len) || len < 1e-3f) return;
    const glm::vec2 dir = diff / len;
    const float step = dashM + gapM;
    for (float t = 0.f; t < len; t += step) {
        const float t1 = std::min(t + dashM, len);
        const glm::vec2 aS = project(aM + dir * t);
        const glm::vec2 bS = project(aM + dir * t1);
        if (!isSaneScreenPt(aS) || !isSaneScreenPt(bS)) continue;
        glm::vec2 c0, c1;
        if (draw::clipSegment(aS, bS, clipRect, c0, c1)) onSeg(c0, c1);
    }
}

// Expand screen-space bounding rectangle (px) to include pt (px) inflated by padPx (px).
inline void growFloorBounds(ofRectangle& bounds, bool& hasBounds, const glm::vec2& pt, float padPx = 4.f) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) return;
    const float p  = std::max(0.f, padPx);
    const float x0 = pt.x - p;
    const float y0 = pt.y - p;
    const float x1 = pt.x + p;
    const float y1 = pt.y + p;
    if (!hasBounds) {
        bounds.set(x0, y0, x1 - x0, y1 - y0);
        hasBounds = true;
    } else {
        const float minX = std::min(bounds.getLeft(), x0);
        const float minY = std::min(bounds.getTop(), y0);
        const float maxX = std::max(bounds.getRight(), x1);
        const float maxY = std::max(bounds.getBottom(), y1);
        bounds.set(minX, minY, maxX - minX, maxY - minY);
    }
}

// Expand screen-space bounding rectangle (px) to include every vertex of poly (px) inflated by padPx (px).
inline void growFloorBoundsPoly(ofRectangle& bounds, bool& hasBounds,
                                const std::vector<glm::vec2>& poly, float padPx = 4.f) {
    for (const glm::vec2& pt : poly) {
        growFloorBounds(bounds, hasBounds, pt, padPx);
    }
}

// Extracted foreground leg/shoe occlusion patch for compositing players over court-floor graphics.
// srcRoi is in source image pixels; screenRect is mapped into viewport screen pixels; alpha is row-major [0..255].
struct ForegroundPatch {
    cv::Rect                   srcRoi;
    ofRectangle                screenRect;
    std::vector<unsigned char> alpha;
    int                        width  = 0;
    int                        height = 0;
};

namespace detail {

struct ExclBox {
    float x0 = 0.f;
    float y0 = 0.f;
    float x1 = 0.f;
    float y1 = 0.f;
};

struct RingSample {
    int           lum = 0;
    unsigned char r   = 0;
    unsigned char g   = 0;
    unsigned char b   = 0;
};

inline std::array<float, 3> channelMedian(const std::vector<RingSample>& samples,
                                          std::size_t lo, std::size_t hi,
                                          std::vector<unsigned char>& scratch) {
    const std::size_t count = hi - lo;
    const std::size_t mid   = count / 2u;
    std::array<float, 3> out{0.f, 0.f, 0.f};

    scratch.resize(count);
    for (std::size_t i = 0; i < count; ++i) scratch[i] = samples[lo + i].r;
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid), scratch.end());
    out[0] = static_cast<float>(scratch[mid]);

    for (std::size_t i = 0; i < count; ++i) scratch[i] = samples[lo + i].g;
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid), scratch.end());
    out[1] = static_cast<float>(scratch[mid]);

    for (std::size_t i = 0; i < count; ++i) scratch[i] = samples[lo + i].b;
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(mid), scratch.end());
    out[2] = static_cast<float>(scratch[mid]);

    return out;
}

inline void collectVisibleExclusions(const FrameTracks& frame, std::vector<ExclBox>& out) {
    for (const Track& t : frame.tracks) {
        if (!t.visible || t.recoveredFoot) continue;
        if (!std::isfinite(t.box.x) || !std::isfinite(t.box.y) ||
            !std::isfinite(t.box.width) || !std::isfinite(t.box.height)) {
            continue;
        }
        if (t.box.width <= 0.f || t.box.height <= 0.f) continue;
        out.push_back({t.box.x - 1.f, t.box.y - 1.f,
                       t.box.x + t.box.width + 1.f, t.box.y + t.box.height + 1.f});
    }
}

} // namespace detail

// Extract foreground leg & shoe alpha masks from rgbPixels (source image px) for visible displayFrame players
// whose screen-space bounding boxes overlap floorGraphicBounds (screen px) and clipRect (screen px).
// rawFrame, when non-null, contributes additional visible player boxes to the background-ring exclusion list.
inline void extractForegroundLegPatches(const ofPixels& rgbPixels,
                                        const FrameTracks& displayFrame,
                                        const FrameTracks* rawFrame,
                                        const ofRectangle& contentRect,
                                        const ofRectangle& clipRect,
                                        const ofRectangle& floorGraphicBounds,
                                        std::vector<ForegroundPatch>& outPatches,
                                        float colorDistSqThresh = FloorTunerParams::kBaseLegDistSqThresh) {
    outPatches.clear();
    if (!rgbPixels.isAllocated() || rgbPixels.getNumChannels() < 3 ||
        floorGraphicBounds.width <= 1.f || floorGraphicBounds.height <= 1.f ||
        contentRect.width <= 1.f || contentRect.height <= 1.f ||
        clipRect.width <= 1.f || clipRect.height <= 1.f) {
        return;
    }

    const int imgW = static_cast<int>(rgbPixels.getWidth());
    const int imgH = static_cast<int>(rgbPixels.getHeight());
    const int ch   = static_cast<int>(rgbPixels.getNumChannels());
    if (imgW < 4 || imgH < 4) return;

    const unsigned char* pxData = rgbPixels.getData();
    if (pxData == nullptr) return;

    const float sx = contentRect.width / static_cast<float>(imgW);
    const float sy = contentRect.height / static_cast<float>(imgH);

    std::vector<detail::ExclBox> allExcl;
    allExcl.reserve(displayFrame.tracks.size() + (rawFrame != nullptr ? rawFrame->tracks.size() : 0u));
    detail::collectVisibleExclusions(displayFrame, allExcl);
    if (rawFrame != nullptr) {
        detail::collectVisibleExclusions(*rawFrame, allExcl);
    }

    std::vector<detail::ExclBox>    localExcl;
    std::vector<detail::RingSample> samples;
    std::vector<unsigned char>      chanScratch;
    const cv::Mat                   morphKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));

    const float     kBaseDistSqThresh  =
        (std::isfinite(colorDistSqThresh) && colorDistSqThresh >= 100.f)
            ? colorDistSqThresh
            : FloorTunerParams::kBaseLegDistSqThresh;
    constexpr float kOuterCornerMult   = 2.1f;
    constexpr int   kMinRingSamples    = 6;
    constexpr int   kDualProtoMinCount = 16;

    for (const Track& t : displayFrame.tracks) {
        if (!t.visible || t.recoveredFoot) continue;
        if (!std::isfinite(t.box.x) || !std::isfinite(t.box.y) ||
            !std::isfinite(t.box.width) || !std::isfinite(t.box.height)) {
            continue;
        }
        if (t.box.width < 8.f || t.box.height < 16.f) continue;

        const ofRectangle boxR(contentRect.x + t.box.x * sx,
                               contentRect.y + t.box.y * sy,
                               t.box.width * sx,
                               t.box.height * sy);
        if (!boxR.intersects(floorGraphicBounds) || !boxR.intersects(clipRect)) continue;

        const int rawX0 = static_cast<int>(std::floor(t.box.x - 2.f));
        const int rawX1 = static_cast<int>(std::ceil(t.box.x + t.box.width + 2.f));
        const int rawY0 = static_cast<int>(std::floor(t.box.y + t.box.height * 0.18f));
        const int rawY1 = static_cast<int>(std::ceil(t.box.y + t.box.height + 3.f));
        if (rawX1 <= 0 || rawX0 >= imgW || rawY1 <= 0 || rawY0 >= imgH) continue;

        const int x0   = std::clamp(rawX0, 0, imgW - 1);
        const int x1   = std::clamp(rawX1, x0 + 1, imgW);
        const int y0   = std::clamp(rawY0, 0, imgH - 1);
        const int y1   = std::clamp(rawY1, y0 + 1, imgH);
        const int roiW = x1 - x0;
        const int roiH = y1 - y0;
        if (roiW < 2 || roiH < 2) continue;

        const float pad = std::clamp(0.32f * t.box.width, 5.f, 24.f);
        const int   rx0 = std::clamp(static_cast<int>(std::floor(t.box.x - pad)), 0, imgW - 1);
        const int   rx1 = std::clamp(static_cast<int>(std::ceil(t.box.x + t.box.width + pad)), rx0 + 1, imgW);
        const int   ry0 = y0;
        const int   ry1 = std::clamp(static_cast<int>(std::ceil(static_cast<float>(y1) + pad * 0.4f)), ry0 + 1, imgH);

        localExcl.clear();
        for (const detail::ExclBox& b : allExcl) {
            if (b.x1 < static_cast<float>(rx0) || b.x0 > static_cast<float>(rx1) ||
                b.y1 < static_cast<float>(ry0) || b.y0 > static_cast<float>(ry1)) {
                continue;
            }
            localExcl.push_back(b);
        }

        auto sampleRing = [&](int step) {
            samples.clear();
            for (int y = ry0; y < ry1; y += step) {
                const float fy = static_cast<float>(y);
                const unsigned char* row = pxData + (static_cast<std::size_t>(y) * static_cast<std::size_t>(imgW)) *
                                                        static_cast<std::size_t>(ch);
                for (int x = rx0; x < rx1; x += step) {
                    const float fx = static_cast<float>(x);
                    bool excluded = false;
                    for (const detail::ExclBox& b : localExcl) {
                        if (fx >= b.x0 && fx <= b.x1 && fy >= b.y0 && fy <= b.y1) {
                            excluded = true;
                            break;
                        }
                    }
                    if (excluded) continue;
                    const unsigned char* p = row + static_cast<std::size_t>(x) * static_cast<std::size_t>(ch);
                    const int lum = 2 * static_cast<int>(p[0]) + 4 * static_cast<int>(p[1]) + 3 * static_cast<int>(p[2]);
                    samples.push_back({lum, p[0], p[1], p[2]});
                }
            }
        };

        const int ringArea = (rx1 - rx0) * (ry1 - ry0);
        const int initStep = (ringArea > 4000) ? 2 : 1;
        sampleRing(initStep);
        if (static_cast<int>(samples.size()) < kDualProtoMinCount && initStep > 1) {
            sampleRing(1);
        }
        if (static_cast<int>(samples.size()) < kMinRingSamples) continue;

        std::array<float, 3> bgDark{};
        std::array<float, 3> bgBright{};
        if (static_cast<int>(samples.size()) < kDualProtoMinCount) {
            bgDark   = detail::channelMedian(samples, 0u, samples.size(), chanScratch);
            bgBright = bgDark;
        } else {
            const std::size_t mid = samples.size() / 2u;
            std::nth_element(samples.begin(),
                             samples.begin() + static_cast<std::ptrdiff_t>(mid),
                             samples.end(),
                             [](const detail::RingSample& a, const detail::RingSample& b) {
                                 return a.lum < b.lum;
                             });
            bgDark   = detail::channelMedian(samples, 0u, mid, chanScratch);
            bgBright = detail::channelMedian(samples, mid, samples.size(), chanScratch);
        }

        const float boxCx = t.box.x + t.box.width * 0.5f;
        const float footCx = (std::isfinite(t.footPx.x) &&
                              t.footPx.x >= t.box.x &&
                              t.footPx.x <= t.box.x + t.box.width)
                                 ? t.footPx.x
                                 : boxCx;
        const float invBoxW = 1.f / std::max(1.f, t.box.width);

        cv::Mat rawMask(roiH, roiW, CV_8UC1);
        for (int ry = 0; ry < roiH; ++ry) {
            const int srcY = y0 + ry;
            const unsigned char* srcRow = pxData + (static_cast<std::size_t>(srcY) * static_cast<std::size_t>(imgW) +
                                                    static_cast<std::size_t>(x0)) *
                                                       static_cast<std::size_t>(ch);
            unsigned char* maskRow = rawMask.ptr<unsigned char>(ry);
            for (int rx = 0; rx < roiW; ++rx) {
                const unsigned char* p = srcRow + static_cast<std::size_t>(rx) * static_cast<std::size_t>(ch);
                const float r = static_cast<float>(p[0]);
                const float g = static_cast<float>(p[1]);
                const float b = static_cast<float>(p[2]);

                const float dR0 = r - bgBright[0];
                const float dG0 = g - bgBright[1];
                const float dB0 = b - bgBright[2];
                const float d2Bright = 2.f * dR0 * dR0 + 4.f * dG0 * dG0 + 3.f * dB0 * dB0;

                const float dR1 = r - bgDark[0];
                const float dG1 = g - bgDark[1];
                const float dB1 = b - bgDark[2];
                const float d2Dark = 2.f * dR1 * dR1 + 4.f * dG1 * dG1 + 3.f * dB1 * dB1;

                const float d2 = std::min(d2Bright, d2Dark);

                const float pxCenterX    = static_cast<float>(x0 + rx) + 0.5f;
                const float distBoxFrac  = std::fabs(pxCenterX - boxCx) * invBoxW;
                const float distFootFrac = std::fabs(pxCenterX - footCx) * invBoxW;
                const bool  inCore       = (distBoxFrac <= 0.40f) || (distFootFrac <= 0.42f);
                const float thresh       = inCore ? kBaseDistSqThresh : (kBaseDistSqThresh * kOuterCornerMult);
                maskRow[rx] = (d2 >= thresh) ? static_cast<unsigned char>(255) : static_cast<unsigned char>(0);
            }
        }

        cv::Mat closedMask;
        cv::Mat openedMask;
        cv::Mat smoothMask;
        cv::morphologyEx(rawMask, closedMask, cv::MORPH_CLOSE, morphKernel);
        cv::morphologyEx(closedMask, openedMask, cv::MORPH_OPEN, morphKernel);
        cv::GaussianBlur(openedMask, smoothMask, cv::Size(3, 3), 0.85, 0.85, cv::BORDER_REPLICATE);

        unsigned char maxAlpha = 0;
        std::vector<unsigned char> alphaBuf(static_cast<std::size_t>(roiW) * static_cast<std::size_t>(roiH));
        for (int ry = 0; ry < roiH; ++ry) {
            const unsigned char* srcRow = smoothMask.ptr<unsigned char>(ry);
            unsigned char* dstRow = alphaBuf.data() + static_cast<std::size_t>(ry) * static_cast<std::size_t>(roiW);
            for (int rx = 0; rx < roiW; ++rx) {
                const unsigned char a = srcRow[rx];
                dstRow[rx] = a;
                if (a > maxAlpha) maxAlpha = a;
            }
        }
        if (maxAlpha < 32) continue;

        ForegroundPatch patch;
        patch.srcRoi = cv::Rect(x0, y0, roiW, roiH);
        patch.screenRect.set(contentRect.x + static_cast<float>(x0) * sx,
                             contentRect.y + static_cast<float>(y0) * sy,
                             static_cast<float>(roiW) * sx,
                             static_cast<float>(roiH) * sy);
        patch.width  = roiW;
        patch.height = roiH;
        patch.alpha  = std::move(alphaBuf);
        outPatches.push_back(std::move(patch));
    }
}

} // namespace floor_fx
} // namespace ui
} // namespace bv
