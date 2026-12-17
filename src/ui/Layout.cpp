#include "Layout.h"

#include "Theme.h"   // bv::ui::space::k*

#include <algorithm>
#include <cmath>

namespace bv {
namespace ui {
namespace {

// Reference design rectangles from UI_SPEC §3 (1600 x 900)
struct DesignRect {
    float x, y, w, h;
};

constexpr DesignRect kTopBar      = {0.f, 0.f, 1600.f, 52.f};
constexpr DesignRect kVideo       = {0.f, 52.f, 1040.f, 740.f};
constexpr DesignRect kRightColumn = {1052.f, 52.f, 548.f, 740.f};
constexpr DesignRect kRoundHeader = {1052.f, 52.f, 548.f, 44.f};
constexpr DesignRect kMinimap     = {1052.f, 96.f, 548.f, 416.f};
constexpr DesignRect kMetrics     = {1052.f, 512.f, 548.f, 280.f};
constexpr DesignRect kTimeline    = {0.f, 792.f, 1600.f, 108.f};

ofRectangle scaled(const DesignRect& r, float sx, float sy) {
    return ofRectangle(r.x * sx, r.y * sy, r.w * sx, r.h * sy);
}

} // namespace

Layout computeLayout(float w, float h) {
    Layout L;
    const float effW = (std::isfinite(w) && w > 0.f) ? w : kDesignW;
    const float effH = (std::isfinite(h) && h > 0.f) ? h : kDesignH;
    L.width  = effW;
    L.height = effH;
    L.sx     = effW / kDesignW;
    L.sy     = effH / kDesignH;

    L.topBar      = scaled(kTopBar, L.sx, L.sy);
    L.video       = scaled(kVideo, L.sx, L.sy);
    L.rightColumn = scaled(kRightColumn, L.sx, L.sy);
    L.roundHeader = scaled(kRoundHeader, L.sx, L.sy);
    L.minimap     = scaled(kMinimap, L.sx, L.sy);
    L.metrics     = scaled(kMetrics, L.sx, L.sy);
    L.timeline    = scaled(kTimeline, L.sx, L.sy);

    L.insetX      = space::kInset * L.sx;
    L.insetY      = space::kInset * L.sy;
    L.gapX        = space::kBlockGap * L.sx;
    L.gapY        = space::kBlockGap * L.sy;
    L.contentLeft = space::kInset * L.sx;
    L.valueRightX = effW - space::kValueRight * L.sx;
    return L;
}

bool rectsOverlap(const ofRectangle& a, const ofRectangle& b) {
    const float x0 = std::max(a.getLeft(), b.getLeft());
    const float x1 = std::min(a.getRight(), b.getRight());
    const float y0 = std::max(a.getTop(), b.getTop());
    const float y1 = std::min(a.getBottom(), b.getBottom());
    if (x1 <= x0 || y1 <= y0) return false;
    return (x1 - x0) * (y1 - y0) > 0.5f;
}

bool rectContains(const ofRectangle& outer, const ofRectangle& inner) {
    constexpr float kEps = 0.5f;
    return inner.getLeft() >= outer.getLeft() - kEps && inner.getRight() <= outer.getRight() + kEps &&
           inner.getTop() >= outer.getTop() - kEps && inner.getBottom() <= outer.getBottom() + kEps;
}

bool rectInsideCanvas(const ofRectangle& r, float w, float h) {
    constexpr float kEps = 0.5f;
    return r.getLeft() >= -kEps && r.getTop() >= -kEps && r.getRight() <= w + kEps && r.getBottom() <= h + kEps;
}

} // namespace ui
} // namespace bv
