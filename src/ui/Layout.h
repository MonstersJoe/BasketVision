#pragma once

// Layout -- UI_SPEC §3 main layout
//
// The design coordinate system is 1600 x 900, and all rectangles are defined
// at that resolution; compute(w, h) simply scales the design rects by
// (w/1600, h/900). At 1600x900, scale = (1, 1) and matches §3 pixel-for-pixel;
// at 1280x720, scale = (0.8, 0.8) and all blocks remain non-overlapping.
//
// Note: Panels are separated by 12px whitespace + 1px rule lines (§1),
// not rounded cards.

#include "ofMain.h"

#include <array>

namespace bv {
namespace ui {

constexpr float kDesignW = 1600.f;
constexpr float kDesignH = 900.f;

struct Layout {
    float width  = kDesignW;
    float height = kDesignH;
    float sx     = 1.f;
    float sy     = 1.f;

    // 7 layout rectangles from §3 (top bar / video / right column / round header / minimap / metrics / timeline)
    ofRectangle topBar;       // (0,0,1600,52)
    ofRectangle video;        // (0,52,1040,740)
    ofRectangle rightColumn;  // (1052,52,548,740)
    ofRectangle roundHeader;  // (1052,52,548,44)
    ofRectangle minimap;      // (1052,96,548,416)
    ofRectangle metrics;      // (1052,512,548,280)
    ofRectangle timeline;     // (0,792,1600,108)

    // §3 spacing rules
    float insetX = 16.f;   // Panel horizontal inner padding
    float insetY = 16.f;   // Panel vertical inner padding
    float gapX   = 12.f;   // Horizontal gap between blocks
    float gapY   = 12.f;   // Vertical gap between blocks

    float contentLeft = 16.f;     // = 16 at 1600px width
    float valueRightX = 1588.f;   // = 1588 at 1600px width (§5 right-aligned value column)

    // Primary panels (checked for non-overlap in U-02)
    std::array<ofRectangle, 4> primaryPanels() const { return {topBar, video, rightColumn, timeline}; }
};

Layout computeLayout(float w, float h);

// Strict overlap check: only intersection area > 0.5 px^2 counts as overlap (touching edges do not).
bool rectsOverlap(const ofRectangle& a, const ofRectangle& b);
// Whether outer fully contains inner (0.5px tolerance).
bool rectContains(const ofRectangle& outer, const ofRectangle& inner);
// Whether r lies completely inside [0, w] x [0, h] (0.5px tolerance).
bool rectInsideCanvas(const ofRectangle& r, float w, float h);

} // namespace ui
} // namespace bv
