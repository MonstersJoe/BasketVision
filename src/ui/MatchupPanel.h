#pragma once

// MatchupPanel -- Dual-player pairwise distance curve & tactical event view
//                 inside Layout::metrics (1052, 512, 548, 280), UI_SPEC sec. 5.2.
//
// Displays:
//   - Header: selected player matchup ("WAS #7 vs DAL #26") + MED / MIN stats
//   - Plot:   solid line for measured frames, dashed line for occlusion-estimated
//             frames, horizontal reference hairlines at 1.1 m (SCREEN) and 3.5 m
//             (OPEN), event markers, and clickable vertical playhead cursor
//   - Footer: measured/estimated coverage + live What-If distance comparison
//
// Font safety: uses only ASCII + Theme.h constants (kMiddle, kEmDash) loaded by
// Theme.cpp so every glyph renders crisply without missing-glyph boxes.

#include "ofMain.h"

#include "analysis/TacticalAnalyzer.h"
#include "ui/Layout.h"
#include "ui/Theme.h"

#include <string>

namespace bv {
namespace ui {

struct MatchupViewData {
    const PairwiseSeries* series          = nullptr;
    int                   currentFrame    = 0;
    float                 screenCloseM    = 1.1f;
    float                 openLookM       = 3.5f;
    bool                  whatIfActive    = false;
    float                 whatIfLiveDistM = -1.f; // >= 0 when both selected players are active on paused frame
    float                 whatIfBaseDistM = -1.f; // Baseline distance on the same frame before dragging
    bool                  customRange     = false;
    std::string           playerALabel;           // Optional resolved player A header label (e.g. "DAL #21 D. Gafford")
    std::string           playerBLabel;           // Optional resolved player B header label (e.g. "MEM #13 J. Jackson Jr.")
};

class MatchupPanel {
public:
    static ofRectangle plotRect(const Layout& L);

    // Map screen X inside plotRect(L) to a clamped frame index in [startFrame, endFrame].
    static int frameAtX(const Layout& L, float mouseX, int startFrame, int endFrame);

    static void draw(const Layout& L, const MatchupViewData& data);
};

} // namespace ui
} // namespace bv
