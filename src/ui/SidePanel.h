#pragma once

// SidePanel -- Right-column metrics panel (UI_SPEC §5)
//
// 6 rows x 44px. Each row contains:
//   - Name  (12px muted, left-aligned at x=1068)
//   - Value (28px mono, right-aligned to the value column right edge)
//   - Unit  (12px muted, placed 4px to the right of the value)
//   - Bar   (y+30, height 3px, x=1068 -> 1588, background slot in rule color)
//
// A/B comparison: when both teams are valid, the bar splits vertically into
// top (Team A) and bottom (Team B) halves with a 1px rule divider.
// Invalid (valid=false): value shows em dash, bar is unfilled, row at 40% opacity.
//
// Jitter-free numbers: values are always drawn right-aligned
// (x = numberRightX - textWidth) with a monospace font, so digit changes only
// shift the left edge while the right edge stays pixel-locked (U-03).

#include "ofMain.h"

#include "Layout.h"
#include "Theme.h"
#include "core/Types.h"

#include <array>
#include <string>

namespace bv {
namespace ui {

struct MetricRow {
    std::string name;
    std::string unit;
    std::string value;            // Pre-formatted display string (e.g., "12.4" or em dash)
    std::string deltaText;        // Optional signed What-If diff (e.g., "+14" or "-1.2")
    float       normA = 0.f;      // 0..1, Team A bar length ratio
    float       normB = 0.f;
    float       baseNormA = 0.f;  // Baseline bar ratio before What-If overrides
    float       baseNormB = 0.f;
    bool        hasBaseline = false;
    bool        validA = false;
    bool        validB = false;
    bool        rowValid = false; // Valid only when the active team (activeIsA) is valid
    bool        hovered  = false;
    bool        locked   = false;
};

struct SidePanelState {
    std::array<MetricRow, 6> rows{};
    bool activeIsA  = true;
    int  hoveredRow = -1;
    int  lockedRow  = -1;
};

class SidePanel {
public:
    static constexpr int   kRowCount  = 6;
    static constexpr int   kAreaRow   = 2;
    static constexpr float kRowHeight = 44.f;   // Design units

    // Geometry (derived from Layout; matches §5 absolute coords at 1600x900)
    static float       rowHeight(const Layout& L) { return kRowHeight * L.sy; }
    static float       nameX(const Layout& L) { return L.metrics.x + L.insetX; }               // 1068
    static float       valueRightX(const Layout& L) { return L.valueRightX; }                   // 1588
    static float       numberRightX(const Layout& L, int row);                                  // Left of unit label
    static ofRectangle rowRect(const Layout& L, int row);
    static ofRectangle trackRect(const Layout& L, int row);   // Bar track slot (y+30, height 3)
    // Compact row geometry for the tabbed METRICS view below ControlDeck::kTabBarH (30 design px).
    static ofRectangle tabbedRowRect(const Layout& L, int row);

    static void build(SidePanelState& st, const TeamMetrics& a, const TeamMetrics& b, bool activeIsA,
                      const TeamMetrics* baseA = nullptr, const TeamMetrics* baseB = nullptr);

    static void draw(const Layout& L, const SidePanelState& st, const TeamBranding& branding = {});
    static void drawTabbed(const Layout& L, const SidePanelState& st, const TeamBranding& branding = {});
};

} // namespace ui
} // namespace bv
