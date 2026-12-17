#pragma once

// ControlDeck -- Interactive tactical switchboard & mode tab bar inside
//                Layout::metrics (1052, 512, 548, 280), UI_SPEC §5.
//
// Coordinates and units:
//   - All layout rects scale proportionally with Layout (sx, sy) from the
//     1600 x 900 design coordinate system.
//   - Top tab bar (height kTabBarH = 30 design px) stays pinned across all
//     three bottom-right modes: CONTROLS (default), MATCHUP, and METRICS,
//     together with a one-click SAVE PNG export button.
//   - Hit testing and rendering share buttons() as a single source of truth
//     so pointer targets stay pixel-locked to drawn controls at any resolution.
//
// Font safety: uses only ASCII + Theme.h constants (kMiddle, kEmDash, kSup2)
// loaded by Theme.cpp.

#include "ofMain.h"

#include "ui/Chalkboard.h"
#include "ui/Layout.h"
#include "ui/Theme.h"

#include <string>
#include <vector>

namespace bv {
namespace ui {

enum class BottomPaneMode {
    Controls = 0, // Default interactive toggle switches & chalkboard tools
    Matchup  = 1, // Dual-player pairwise distance curve (MatchupPanel)
    Metrics  = 2, // 6-row team formation metrics (SidePanel::drawTabbed)
    Tuner    = 3  // Live tactical floor & occlusion parameter sliders (TunerPanel)
};

enum class ControlAction {
    None = 0,
    // Persistent top tab bar
    ModeControls,
    ModeMatchup,
    ModeMetrics,
    ModeTuner,
    OpenStatsAgent,
    SavePng,
    // Row 1: BOARD overlays
    ToggleGuard,
    ToggleAreaHull,
    ToggleHalfCourt,
    ToggleCamFov,
    // Row 2: VIDEO overlays & team focus
    ToggleVideoOverlay,
    ToggleJerseyTags,
    ToggleActiveTeam,
    // Row 3: CHALK bidirectional floor tools
    ToolOff,
    ToolRun,
    ToolPass,
    ToolScreen,
    ToolZone,
    // Row 4: EDIT chalk & matchup curve range
    ChalkUndo,
    ChalkClear,
    SetRangeIn,
    SetRangeOut,
    ClearRange,
    // Row 5: What-If reset
    ResetWhatIf
};

struct ControlDeckState {
    BottomPaneMode mode               = BottomPaneMode::Controls;
    ControlAction  hoveredAction      = ControlAction::None;
    bool           showGuard          = false;
    bool           showAreaHull       = false;
    bool           halfCourt          = false;
    bool           showCamFov         = false;
    bool           showVideoOverlay   = true;
    bool           showJerseyTags     = true;
    bool           activeIsA          = true;
    ChalkTool      chalkTool          = ChalkTool::Off;
    int            chalkStrokesHere   = 0;
    int            rangeStartFrame    = -1;
    int            rangeEndFrame      = -1;
    bool           whatIfActive       = false;
    std::string    whatIfSummary;
    int            openLookCount      = 0;
    float          minGuardDistM      = -1.f;
    bool           savedToastActive   = false;
    bool           tunerModified      = false;
    TeamBranding   branding{};
};

struct ControlButton {
    ControlAction action  = ControlAction::None;
    ofRectangle   rect{};
    std::string   label;
    bool          active  = false;
    bool          isTab   = false;
    bool          showDot = false;
    ofColor       accent{};
    bool          inRail  = false; // True for NLE segmented-rail controls (borderless resting, solid active)
};

class ControlDeck {
public:
    static constexpr float kTabBarH = 30.f; // Design units

    // Return the body area below the persistent tab bar inside Layout::metrics.
    static ofRectangle bodyRect(const Layout& L);

    // Collect all interactive buttons (tab bar + optional Controls body rows) in screen pixels.
    static std::vector<ControlButton> buttons(const Layout& L, const ControlDeckState& st,
                                              bool includeBody = true);

    // Hit-test screen point pt (pixels) against currently visible ControlDeck buttons.
    static ControlAction hitTest(const Layout& L, const ControlDeckState& st, const glm::vec2& pt);

    // Draw the persistent top mode tab bar + SAVE PNG action inside Layout::metrics.
    static void drawTabBar(const Layout& L, const ControlDeckState& st);

    // Draw the 5-row tactical switchboard body inside bodyRect(L).
    static void drawControlsBody(const Layout& L, const ControlDeckState& st);
};

} // namespace ui
} // namespace bv
