#include "TunerPanel.h"

#include "ControlDeck.h"
#include "DrawUtil.h"
#include "Theme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bv {
namespace ui {
namespace {

constexpr float kGridTopRel  = 34.f;
constexpr float kRowPitchRel = 38.f;
constexpr float kCellHRel    = 36.f;
constexpr float kColGapRel   = 16.f;
constexpr float kDiv2Rel     = 227.f;
constexpr float kRow5TopRel  = 229.f;
constexpr float kRow5HRel    = 48.f;
constexpr float kBtnHRel     = 26.f;

const std::array<TunerParamSpec, TunerPanel::kParamCount> kSpecs = {{
    {TunerParamId::SnapRadius,    "SNAP RADIUS",   "m", "Auto-snap capture radius around players (m)",
     FloorTunerParams::kMinSnapRadiusM, FloorTunerParams::kMaxSnapRadiusM, 0.05f, 0.95f, false},
    {TunerParamId::ArrivalRadius, "ARRIVE DIST",   "m", "Distance to target where run ring turns green (m)",
     FloorTunerParams::kMinArrivalRadiusM, FloorTunerParams::kMaxArrivalRadiusM, 0.05f, 0.85f, false},
    {TunerParamId::ArrivalRing,   "TARGET RING",   "m", "Run/screen destination floor ring radius (m)",
     FloorTunerParams::kMinArrivalRingRadiusM, FloorTunerParams::kMaxArrivalRingRadiusM, 0.02f, 0.72f, false},
    {TunerParamId::ChalkScale,    "CHALK WIDTH",   "x", "Stroke width scale for chalk and floor links",
     FloorTunerParams::kMinChalkWidthScale, FloorTunerParams::kMaxChalkWidthScale, 0.05f, 1.00f, false},
    {TunerParamId::HaloOpacity,   "HALO OPACITY",  "x", "Fill and outline opacity gain for floor halos",
     FloorTunerParams::kMinHaloOpacityScale, FloorTunerParams::kMaxHaloOpacityScale, 0.05f, 1.00f, false},
    {TunerParamId::GuardRadius,   "GUARD RADIUS",  "m", "Defender floor contest zone circle radius (m)",
     FloorTunerParams::kMinGuardContestRadiusM, FloorTunerParams::kMaxGuardContestRadiusM, 0.05f, 1.50f, false},
    {TunerParamId::OpenThresh,    "OPEN THRESH",   "m", "Min defender distance to mark receiver OPEN (m)",
     FloorTunerParams::kMinOpenSpacingDistM, FloorTunerParams::kMaxOpenSpacingDistM, 0.10f, 3.50f, false},
    {TunerParamId::OpenHalo,      "OPEN HALO",     "m", "Green OPEN catch floor halo outer radius (m)",
     FloorTunerParams::kMinOpenCatchOuterM, FloorTunerParams::kMaxOpenCatchOuterM, 0.05f, 1.10f, false},
    {TunerParamId::LegAlpha,      "LEG OCCLUDE",   "%", "Foreground leg mask opacity (0%=off, 100%=solid)",
     FloorTunerParams::kMinLegOcclusionAlpha, FloorTunerParams::kMaxLegOcclusionAlpha, 0.05f, 1.00f, true},
    {TunerParamId::LegSens,       "LEG MASK SENS", "x", "Leg color-mask sensitivity across court tones",
     FloorTunerParams::kMinLegOcclusionSens, FloorTunerParams::kMaxLegOcclusionSens, 0.05f, 1.00f, false},
}};

float quantizeAndClamp(const TunerParamSpec& sp, float raw) {
    if (!std::isfinite(raw)) return sp.defaultVal;
    const float clamped = std::clamp(raw, sp.minVal, sp.maxVal);
    if (sp.step <= 1e-6f) return clamped;
    const float snapped = sp.minVal + std::round((clamped - sp.minVal) / sp.step) * sp.step;
    return std::clamp(snapped, sp.minVal, sp.maxVal);
}

void drawActionBtn(const Layout& L, const ofRectangle& r, const std::string& label,
                   bool active, bool hovered, const ofColor& accent, bool warnStyle) {
    const Palette& p  = pal();
    const float    sc = std::min(L.sx, L.sy);
    const ofColor  fill = active ? p.surfaceActive : (hovered ? p.pillHover : p.pillBg);
    const ofColor  stroke = (warnStyle && active)
                                ? withAlpha(accent, 0.72f)
                                : (hovered ? p.ruleStrong : p.rule);
    draw::roundedRect(r, 2.f * sc, fill, stroke, 1.f);
    if (active) {
        ofFill();
        ofSetColor(warnStyle ? accent : p.text);
        ofDrawRectangle(r.x + 1.f, r.y + 1.f, 2.5f * sc, std::max(1.f, r.height - 2.f));
    }
    const ofColor tc = (warnStyle && active) ? accent : ((active || hovered) ? p.text : p.muted);
    const float   cy = r.y + r.height * 0.5f;
    textCenter(fonts().section11, label, r.x + r.width * 0.5f,
               baselineForCenter(fonts().section11, label, cy), tc);
}

} // namespace

const TunerParamSpec& TunerPanel::specAt(int paramIndex) {
    const int clamped = std::clamp(paramIndex, 0, kParamCount - 1);
    return kSpecs[static_cast<std::size_t>(clamped)];
}

ofRectangle TunerPanel::sliderCellRect(const Layout& L, int paramIndex) {
    if (paramIndex < 0 || paramIndex >= kParamCount) return ofRectangle();
    const int   col    = paramIndex / 5;
    const int   row    = paramIndex % 5;
    const float x0     = L.metrics.x + L.insetX;
    const float x1     = L.valueRightX;
    const float colGap = kColGapRel * L.sx;
    const float colW   = std::max(1.f, (x1 - x0 - colGap) * 0.5f);
    const float cx     = (col == 0) ? x0 : (x0 + colW + colGap);
    const float cy     = L.metrics.y + (kGridTopRel + static_cast<float>(row) * kRowPitchRel) * L.sy;
    return ofRectangle(cx, cy, colW, kCellHRel * L.sy);
}

ofRectangle TunerPanel::sliderTrackRect(const Layout& L, int paramIndex) {
    const ofRectangle cell = sliderCellRect(L, paramIndex);
    if (cell.width <= 1.f || cell.height <= 1.f) return ofRectangle();
    const float padX   = 4.f * L.sx;
    const float trackH = std::max(4.f, 5.f * L.sy);
    const float trackY = cell.y + 25.f * L.sy - trackH * 0.5f;
    return ofRectangle(cell.x + padX, trackY, std::max(1.f, cell.width - 2.f * padX), trackH);
}

std::array<ofRectangle, 3> TunerPanel::actionButtonRects(const Layout& L) {
    const float x0 = L.metrics.x + L.insetX;
    const float x1 = L.valueRightX;
    const float bh = kBtnHRel * L.sy;
    const float by = L.metrics.y + (kRow5TopRel + (kRow5HRel - kBtnHRel) * 0.5f) * L.sy;
    const float wGuard = 86.f * L.sx;
    const float wLeg   = 84.f * L.sx;
    const float wReset = 92.f * L.sx;
    const float gap    = 6.f * L.sx;
    return {{
        ofRectangle(x0, by, wGuard, bh),
        ofRectangle(x0 + wGuard + gap, by, wLeg, bh),
        ofRectangle(x1 - wReset, by, wReset, bh),
    }};
}

int TunerPanel::hitTestSlider(const Layout& L, const glm::vec2& pt) {
    if (!ControlDeck::bodyRect(L).inside(pt.x, pt.y)) return -1;
    for (int i = 0; i < kParamCount; ++i) {
        if (sliderCellRect(L, i).inside(pt.x, pt.y)) return i;
    }
    return -1;
}

TunerButtonId TunerPanel::hitTestButton(const Layout& L, const glm::vec2& pt) {
    if (!ControlDeck::bodyRect(L).inside(pt.x, pt.y)) return TunerButtonId::None;
    const auto rects = actionButtonRects(L);
    if (rects[0].inside(pt.x, pt.y)) return TunerButtonId::ToggleGuard;
    if (rects[1].inside(pt.x, pt.y)) return TunerButtonId::CycleLegMask;
    if (rects[2].inside(pt.x, pt.y)) return TunerButtonId::ResetDefaults;
    return TunerButtonId::None;
}

float TunerPanel::getParam(const FloorTunerParams& p, int paramIndex) {
    const FloorTunerParams s = p.sanitized();
    switch (static_cast<TunerParamId>(paramIndex)) {
        case TunerParamId::SnapRadius:    return s.snapRadiusM;
        case TunerParamId::ArrivalRadius: return s.arrivalRadiusM;
        case TunerParamId::ArrivalRing:   return s.arrivalRingRadiusM;
        case TunerParamId::ChalkScale:    return s.chalkWidthScale;
        case TunerParamId::HaloOpacity:   return s.haloOpacityScale;
        case TunerParamId::GuardRadius:   return s.guardContestRadiusM;
        case TunerParamId::OpenThresh:    return s.openSpacingDistM;
        case TunerParamId::OpenHalo:      return s.openCatchOuterM;
        case TunerParamId::LegAlpha:      return s.legOcclusionAlpha;
        case TunerParamId::LegSens:       return s.legOcclusionSens;
        default:                          return 0.f;
    }
}

void TunerPanel::setParam(FloorTunerParams& p, int paramIndex, float value) {
    if (paramIndex < 0 || paramIndex >= kParamCount) return;
    const TunerParamSpec& sp = specAt(paramIndex);
    const float v = std::isfinite(value) ? std::clamp(value, sp.minVal, sp.maxVal) : sp.defaultVal;
    switch (static_cast<TunerParamId>(paramIndex)) {
        case TunerParamId::SnapRadius:    p.snapRadiusM         = v; break;
        case TunerParamId::ArrivalRadius: p.arrivalRadiusM      = v; break;
        case TunerParamId::ArrivalRing:   p.arrivalRingRadiusM  = v; break;
        case TunerParamId::ChalkScale:    p.chalkWidthScale     = v; break;
        case TunerParamId::HaloOpacity:   p.haloOpacityScale    = v; break;
        case TunerParamId::GuardRadius:   p.guardContestRadiusM = v; break;
        case TunerParamId::OpenThresh:    p.openSpacingDistM    = v; break;
        case TunerParamId::OpenHalo:      p.openCatchOuterM     = v; break;
        case TunerParamId::LegAlpha:      p.legOcclusionAlpha   = v; break;
        case TunerParamId::LegSens:       p.legOcclusionSens    = v; break;
        default: break;
    }
}

float TunerPanel::valueAtX(const Layout& L, int paramIndex, float mouseX, bool fineNoSnap) {
    const TunerParamSpec& sp = specAt(paramIndex);
    const ofRectangle tr = sliderTrackRect(L, paramIndex);
    if (tr.width <= 1e-3f) return sp.defaultVal;
    const float norm = std::clamp((mouseX - tr.x) / tr.width, 0.f, 1.f);
    const float span = std::max(1e-5f, sp.maxVal - sp.minVal);
    const float defNorm = std::clamp((sp.defaultVal - sp.minVal) / span, 0.f, 1.f);
    if (!fineNoSnap && std::fabs(norm - defNorm) <= 0.015f) {
        return sp.defaultVal;
    }
    const float raw = sp.minVal + norm * span;
    return fineNoSnap ? std::clamp(raw, sp.minVal, sp.maxVal) : quantizeAndClamp(sp, raw);
}

void TunerPanel::nudgeParam(FloorTunerParams& p, int paramIndex, int stepDelta) {
    if (paramIndex < 0 || paramIndex >= kParamCount || stepDelta == 0) return;
    const TunerParamSpec& sp = specAt(paramIndex);
    const float cur  = getParam(p, paramIndex);
    const float next = quantizeAndClamp(sp, cur + static_cast<float>(stepDelta) * sp.step);
    setParam(p, paramIndex, next);
}

void TunerPanel::resetParam(FloorTunerParams& p, int paramIndex) {
    if (paramIndex < 0 || paramIndex >= kParamCount) return;
    setParam(p, paramIndex, specAt(paramIndex).defaultVal);
}

std::string TunerPanel::formatParamValue(int paramIndex, float value) {
    const TunerParamSpec& sp = specAt(paramIndex);
    const float v = std::isfinite(value) ? std::clamp(value, sp.minVal, sp.maxVal) : sp.defaultVal;
    char buf[32];
    if (sp.isPercent) {
        const int pct = static_cast<int>(std::lround(v * 100.f));
        std::snprintf(buf, sizeof(buf), "%d%%", pct);
    } else {
        std::snprintf(buf, sizeof(buf), "%.2f%s", static_cast<double>(v), sp.unit);
    }
    return std::string(buf);
}

void TunerPanel::draw(const Layout& L, const TunerPanelState& st) {
    const Palette&         p  = pal();
    const FloorTunerParams tp = st.params.sanitized();
    const float            x0 = L.metrics.x + L.insetX;
    const float            x1 = L.valueRightX;
    const float            sc = std::min(L.sx, L.sy);

    for (int i = 0; i < kParamCount; ++i) {
        const TunerParamSpec& sp       = specAt(i);
        const ofRectangle     cell     = sliderCellRect(L, i);
        const ofRectangle     tr       = sliderTrackRect(L, i);
        const float           val      = getParam(tp, i);
        const bool            modified = (std::fabs(val - sp.defaultVal) > 1e-3f);
        const bool            active   = (st.activeSlider == i);
        const bool            hovered  = (st.hoveredSlider == i) || active;

        if (hovered) {
            draw::roundedRect(cell, 3.f * sc, withAlpha(p.pillHover, 0.42f), withAlpha(p.rule, 0.70f), 1.f);
        }

        const float labelY = cell.y + 10.5f * L.sy;
        float       titleX = cell.x + 4.f * L.sx;
        if (modified) {
            draw::disc(titleX + 2.5f * sc, labelY, 2.2f * sc, p.warn);
            titleX += 8.f * L.sx;
        }
        const ofColor titleCol = (hovered || modified) ? p.text : p.muted;
        textLeft(fonts().section11, sp.label, titleX,
                 baselineForCenter(fonts().section11, sp.label, labelY), titleCol);

        const std::string valStr = formatParamValue(i, val);
        const ofColor valCol = active ? p.warn : (modified ? p.warn : (hovered ? p.text : p.muted));
        textRight(fonts().mono12, valStr, cell.getRight() - 4.f * L.sx,
                  baselineForCenter(fonts().mono12, valStr, labelY), valCol);

        // Recessed slider rail trough
        draw::roundedRect(tr, 2.f * sc, p.ink, hovered ? p.ruleStrong : p.rule, 1.f);

        const float span    = std::max(1e-5f, sp.maxVal - sp.minVal);
        const float norm    = std::clamp((val - sp.minVal) / span, 0.f, 1.f);
        const float defNorm = std::clamp((sp.defaultVal - sp.minVal) / span, 0.f, 1.f);
        const float knobX   = tr.x + norm * tr.width;
        const float defX    = tr.x + defNorm * tr.width;

        // Active fill segment
        const float fillW = std::max(0.f, knobX - tr.x);
        if (fillW > 1.f) {
            const ofColor fillCol = (active || modified) ? withAlpha(p.warn, 0.85f) : withAlpha(p.text, 0.75f);
            draw::roundedRect(ofRectangle(tr.x + 0.5f, tr.y + 0.5f,
                                          std::max(0.f, fillW - 0.5f), std::max(1.f, tr.height - 1.f)),
                              1.5f * sc, fillCol);
        }

        // Default tick mark
        draw::hairlineV(defX, tr.y - 2.f * L.sy, tr.getBottom() + 2.f * L.sy,
                        withAlpha(p.ruleStrong, 0.92f));

        // Crisp NLE fader thumb
        const float thumbW = std::max(5.f, 6.5f * L.sx);
        const float thumbH = std::max(10.f, 12.f * L.sy);
        const ofRectangle thumbR(knobX - thumbW * 0.5f,
                                 tr.y + tr.height * 0.5f - thumbH * 0.5f,
                                 thumbW, thumbH);
        const ofColor thumbFill   = active ? p.warn : (hovered ? p.text : p.surfaceActive);
        const ofColor thumbStroke = active ? p.text : (modified ? p.warn : p.ruleStrong);
        draw::roundedRect(thumbR, 1.8f * sc, thumbFill, thumbStroke, 1.f);
    }

    // Row 5 divider & quick controls bar
    draw::hairlineH(x0, x1, L.metrics.y + kDiv2Rel * L.sy, withAlpha(p.rule, 0.85f));

    const auto rects = actionButtonRects(L);
    drawActionBtn(L, rects[0], st.showGuard ? "GUARD: ON" : "GUARD: OFF",
                  st.showGuard, st.hoveredButton == TunerButtonId::ToggleGuard, p.calibOk, false);

    const std::string legLbl = (tp.legOcclusionAlpha <= 0.05f)
                                   ? "LEG: OFF"
                                   : ((tp.legOcclusionAlpha < 0.85f) ? "LEG: 60%" : "LEG: 100%");
    const bool legActive = (tp.legOcclusionAlpha > 0.05f);
    drawActionBtn(L, rects[1], legLbl, legActive,
                  st.hoveredButton == TunerButtonId::CycleLegMask, p.text, false);

    const bool hasEdits = !tp.isDefault();
    drawActionBtn(L, rects[2], "RESET ALL", hasEdits,
                  st.hoveredButton == TunerButtonId::ResetDefaults, p.warn, true);

    const float tipX0 = rects[1].getRight() + 8.f * L.sx;
    const float tipX1 = rects[2].x - 8.f * L.sx;
    const float tipW  = tipX1 - tipX0;
    if (tipW > 24.f * L.sx) {
        const float sCy = L.metrics.y + (kRow5TopRel + kRow5HRel * 0.5f) * L.sy;
        std::string tipText;
        ofColor     tipCol = p.muted;
        const int   focusIdx = (st.activeSlider >= 0) ? st.activeSlider : st.hoveredSlider;
        if (focusIdx >= 0 && focusIdx < kParamCount) {
            tipText = specAt(focusIdx).tooltip;
            tipCol  = p.text;
        } else if (st.hoveredButton == TunerButtonId::ToggleGuard) {
            tipText = "Toggle 1.50m guard zones & OPEN halos";
            tipCol  = p.text;
        } else if (st.hoveredButton == TunerButtonId::CycleLegMask) {
            tipText = "Cycle leg occlusion 100% / 60% / OFF";
            tipCol  = p.text;
        } else if (st.hoveredButton == TunerButtonId::ResetDefaults) {
            tipText = "Restore all 10 floor params to default";
            tipCol  = hasEdits ? p.warn : p.text;
        } else {
            tipText = std::string("Drag/scroll sliders ") + kMiddle + " R-click resets one";
        }
        const std::string shown = utf8FitWidth(fonts().name12, tipText, tipW);
        textLeft(fonts().name12, shown, tipX0, baselineForCenter(fonts().name12, shown, sCy), tipCol);
    }
}

} // namespace ui
} // namespace bv
