#pragma once

// TacticalCardDraw -- Headless OpenCV canvas renderer for 1600x900 Tactical
//                     Report Cards (split from TacticalCardCpu.cpp).
//
// Coordinates:
//   - Canvas layout uses design-pixel coordinates from ui::computeLayout(1600, 900).
//   - Player and chalkboard geometry originate in court metres [0, length] x [0, width]
//     and project via CourtModel::courtToImage() / MinimapView::courtToScreen().

#include "analysis/TacticalAnalyzer.h"
#include "app/Pipeline.h"
#include "core/CourtModel.h"
#include "core/CourtSpec.h"
#include "core/FloorTunerParams.h"
#include "core/Types.h"
#include "ui/Chalkboard.h"
#include "ui/Theme.h"

#include "ofPixels.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace bv {

struct TacticalCardData {
    std::string                        clipFileName;
    int                                frameIdx    = 0;
    int                                totalFrames = 1;
    float                              fps         = 60.f;
    const CourtSpec*                   spec        = nullptr;
    const FrameResult*                 rawRes      = nullptr;
    const FrameTracks*                 dispFrame   = nullptr;
    const TeamMetrics*                 baseMetricsA = nullptr;
    const TeamMetrics*                 baseMetricsB = nullptr;
    const TeamMetrics*                 metricsA     = nullptr;
    const TeamMetrics*                 metricsB     = nullptr;
    const ofPixels*                    rgbPixels    = nullptr;
    const CourtModel*                  frameModel   = nullptr;
    const std::vector<TacticalSegment>* segments    = nullptr;
    int                                activeSeg    = -1;
    int                                segAttackHalf = -1; // -1 = transition/cutaway (omit arrow), 0 = left [0, L/2), 1 = right [L/2, L]
    const std::vector<MatchupLink>*    matchups     = nullptr;
    const std::vector<WhatIfOverride>* overrides    = nullptr;
    const PairwiseSeries*              pairwise     = nullptr;
    const ui::Chalkboard*              chalk        = nullptr;
    ui::TeamBranding                   branding{};
    bool                               matchupMode  = false;
    bool                               showGuard    = false;
    bool                               demoChalk    = false;
    bool                               demoWhatIf   = false;
    bool                               activeIsA    = true;
    int                                selA         = -1;
    int                                selB         = -1;
    FloorTunerParams                   tuner{};
};

// Render the complete 7-panel 1600x900 BGR report card canvas without touching OpenGL.
cv::Mat renderTacticalCardCanvas(const TacticalCardData& d);

} // namespace bv
