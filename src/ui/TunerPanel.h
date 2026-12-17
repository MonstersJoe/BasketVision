#pragma once

// TunerPanel -- Interactive live tactical floor & occlusion parameter tuner inside
//               ControlDeck::bodyRect(L) (1052, 542, 548, 250 design px).
//
// Coordinates and units:
//   - All layout rects scale proportionally with Layout (sx, sy) from 1600x900 design space.
//   - Parameter values follow FloorTunerParams units (court metres, multipliers, or [0, 1] alpha).
//   - Geometry, hit-testing, and value-mapping functions are GL-free so headless tests
//     and mouse input share a single source of truth with GL rendering.

#include "ofMain.h"

#include "core/FloorTunerParams.h"
#include "ui/Layout.h"

#include <array>
#include <string>

namespace bv {
namespace ui {

enum class TunerParamId : int {
    SnapRadius    = 0,
    ArrivalRadius = 1,
    ArrivalRing   = 2,
    ChalkScale    = 3,
    HaloOpacity   = 4,
    GuardRadius   = 5,
    OpenThresh    = 6,
    OpenHalo      = 7,
    LegAlpha      = 8,
    LegSens       = 9,
    Count         = 10
};

enum class TunerButtonId : int {
    None          = 0,
    ToggleGuard   = 1,
    CycleLegMask  = 2,
    ResetDefaults = 3
};

struct TunerParamSpec {
    TunerParamId id         = TunerParamId::SnapRadius;
    const char*  label      = "";
    const char*  unit       = "";
    const char*  tooltip    = "";
    float        minVal     = 0.f;
    float        maxVal     = 1.f;
    float        step       = 0.05f;
    float        defaultVal = 0.f;
    bool         isPercent  = false;
};

struct TunerPanelState {
    FloorTunerParams params{};
    int              hoveredSlider = -1;
    int              activeSlider  = -1;
    TunerButtonId    hoveredButton = TunerButtonId::None;
    bool             showGuard     = false;
};

class TunerPanel {
public:
    static constexpr int kParamCount = static_cast<int>(TunerParamId::Count);

    static const TunerParamSpec& specAt(int paramIndex);

    // Screen-pixel bounding rect for slider cell paramIndex (0..kParamCount-1).
    static ofRectangle sliderCellRect(const Layout& L, int paramIndex);

    // Screen-pixel horizontal fader track rect inside sliderCellRect(L, paramIndex).
    static ofRectangle sliderTrackRect(const Layout& L, int paramIndex);

    // Screen-pixel rects for the 3 Row-5 action buttons: [0]=ToggleGuard, [1]=CycleLegMask, [2]=ResetDefaults.
    static std::array<ofRectangle, 3> actionButtonRects(const Layout& L);

    // Hit-test screen point pt (px) against the 10 slider cells; returns 0..kParamCount-1 or -1.
    static int hitTestSlider(const Layout& L, const glm::vec2& pt);

    // Hit-test screen point pt (px) against the 3 Row-5 action buttons.
    static TunerButtonId hitTestButton(const Layout& L, const glm::vec2& pt);

    static float getParam(const FloorTunerParams& p, int paramIndex);
    static void  setParam(FloorTunerParams& p, int paramIndex, float value);

    // Map screen X coordinate (px) across sliderTrackRect(L, paramIndex) into a quantized, clamped value.
    // Gently snaps to factory default within ~1.2% track width unless fineNoSnap is true.
    static float valueAtX(const Layout& L, int paramIndex, float mouseX, bool fineNoSnap = false);

    // Increment or decrement parameter paramIndex by stepDelta * spec.step, clamped to [minVal, maxVal].
    static void nudgeParam(FloorTunerParams& p, int paramIndex, int stepDelta);

    // Reset a single parameter paramIndex back to its factory default.
    static void resetParam(FloorTunerParams& p, int paramIndex);

    // Format a parameter value as compact ASCII readout (e.g. "0.95m", "1.00x", "100%").
    static std::string formatParamValue(int paramIndex, float value);

    // Draw the 2x5 slider matrix + Row-5 quick toggles and reset bar inside ControlDeck::bodyRect(L).
    static void draw(const Layout& L, const TunerPanelState& st);
};

} // namespace ui
} // namespace bv
