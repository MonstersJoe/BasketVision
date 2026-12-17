#include "SidePanel.h"

#include "DrawUtil.h"
#include "Theme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bv {
namespace ui {
namespace {

// Definitions for the 6 metric rows. maxValue is only used to map values to bar lengths (display scale, not data).
// Names and units strictly follow the English copy in UI_SPEC §9.
struct RowDef {
    const char* name;
    const char* unit;
    float       maxValue;
    int         fmt;   // 0 = fmtMeters, 1 = fmtArea (0 decimal places), 2 = fmtCount
};

const RowDef kRows[SidePanel::kRowCount] = {
    {"WIDTH",   "m",        15.f,  0},
    {"DEPTH",   "m",        15.f,  0},
    {"AREA",    "m\xC2\xB2", 100.f, 1},   // m²
    {"SPACING", "m",        10.f,  0},
    {"COMPACT", "m",        8.f,   0},
    {"COVERED", "m",        20.f,  0},
};

float rawMetric(const TeamMetrics& m, int i) {
    switch (i) {
        case 0: return m.width;
        case 1: return m.depth;
        case 2: return m.area;
        case 3: return m.spacing;
        case 4: return m.compactness;
        case 5: return m.distanceCovered;
        default: return 0.f;
    }
}

std::string formatMetric(int i, const TeamMetrics& m, bool valid) {
    if (!valid) return std::string(kEmDash);
    switch (kRows[i].fmt) {
        case 1: return fmtArea(rawMetric(m, i));
        default: return fmtMeters(rawMetric(m, i));
    }
}

float normOf(int i, const TeamMetrics& m, bool valid) {
    if (!valid) return 0.f;
    const float mx = std::max(1e-3f, kRows[i].maxValue);
    return ofClamp(rawMetric(m, i) / mx, 0.f, 1.f);
}

// Value baseline and bar layout (row-relative coordinates, in design units)
constexpr float kNameBaselineRel        = 22.f;
constexpr float kValueBaselineRel       = 25.f;
constexpr float kBarTopRel              = 30.f;   // Bar top at y+30
constexpr float kBarHeightRel           = 7.f;    // Height 7px: 3px A + 1px divider + 3px B (v1 3px was too thin)
constexpr float kUnitGapRel             = 4.f;    // Unit placed 4px to the right of the value
constexpr float kTabbedTopRel           = 34.f;   // Below ControlDeck::kTabBarH (30px) + 4px padding
constexpr float kTabbedRowHeightRel     = 40.f;   // 6 * 40 = 240px -> ends at y=786 inside 792
constexpr float kTabbedNameBaselineRel  = 19.f;
constexpr float kTabbedValueBaselineRel = 22.f;
constexpr float kTabbedBarTopRel        = 27.f;

} // namespace

float SidePanel::numberRightX(const Layout& L, int row) {
    static const std::array<std::string, kRowCount> kUnitStrings = {
        kRows[0].unit, kRows[1].unit, kRows[2].unit,
        kRows[3].unit, kRows[4].unit, kRows[5].unit
    };
    const int idx = (row < 0 || row >= kRowCount) ? 0 : row;
    const float unitW = textWidth(fonts().name12, kUnitStrings[static_cast<std::size_t>(idx)]);
    return valueRightX(L) - unitW - kUnitGapRel * L.sx;
}

ofRectangle SidePanel::rowRect(const Layout& L, int row) {
    const float h = rowHeight(L);
    return ofRectangle(L.metrics.x, L.metrics.y + L.insetY + static_cast<float>(row) * h, L.metrics.width, h);
}

ofRectangle SidePanel::trackRect(const Layout& L, int row) {
    const ofRectangle r = rowRect(L, row);
    return ofRectangle(nameX(L), r.y + kBarTopRel * L.sy, std::max(1.f, valueRightX(L) - nameX(L)),
                       kBarHeightRel * L.sy);
}

ofRectangle SidePanel::tabbedRowRect(const Layout& L, int row) {
    const float h = kTabbedRowHeightRel * L.sy;
    return ofRectangle(L.metrics.x, L.metrics.y + kTabbedTopRel * L.sy + static_cast<float>(row) * h,
                       L.metrics.width, h);
}

void SidePanel::build(SidePanelState& st, const TeamMetrics& a, const TeamMetrics& b, bool activeIsA,
                      const TeamMetrics* baseA, const TeamMetrics* baseB) {
    st.activeIsA = activeIsA;
    for (int i = 0; i < kRowCount; ++i) {
        MetricRow& r = st.rows[static_cast<std::size_t>(i)];
        r.name       = kRows[i].name;
        r.unit       = kRows[i].unit;
        r.validA     = a.valid;
        r.validB     = b.valid;
        r.normA      = normOf(i, a, a.valid);
        r.normB      = normOf(i, b, b.valid);
        r.hasBaseline = (baseA != nullptr && baseB != nullptr);
        r.baseNormA   = (baseA != nullptr) ? normOf(i, *baseA, baseA->valid) : 0.f;
        r.baseNormB   = (baseB != nullptr) ? normOf(i, *baseB, baseB->valid) : 0.f;
        r.deltaText.clear();

        const bool activeValid = activeIsA ? a.valid : b.valid;
        r.rowValid = activeValid;
        // Invalid values take the fmt* invalid branch, producing an em dash (not 0.0)
        r.value = formatMetric(i, activeIsA ? a : b, activeValid);

        if (r.hasBaseline) {
            const TeamMetrics& cur  = activeIsA ? a : b;
            const TeamMetrics& base = activeIsA ? *baseA : *baseB;
            if (cur.valid && base.valid) {
                const float diff = rawMetric(cur, i) - rawMetric(base, i);
                const float eps  = (kRows[i].fmt == 1) ? 0.5f : 0.05f;
                if (std::fabs(diff) >= eps) {
                    char buf[32] = {0};
                    std::snprintf(buf, sizeof(buf), (kRows[i].fmt == 1) ? "%+.0f" : "%+.1f",
                                  static_cast<double>(diff));
                    r.deltaText = buf;
                }
            }
        }

        r.hovered = (st.hoveredRow == i);
        r.locked  = (st.lockedRow == i);
    }
}

namespace {

void drawRowsImpl(const Layout& L, const SidePanelState& st, const TeamBranding& branding, bool tabbed) {
    const Palette& p      = pal();
    const ofColor  colorA = teamColor(Team::A, branding);
    const ofColor  colorB = teamColor(Team::B, branding);
    const ofColor  actCol = st.activeIsA ? colorA : colorB;
    const float    nameBaseRel  = tabbed ? kTabbedNameBaselineRel  : kNameBaselineRel;
    const float    valueBaseRel = tabbed ? kTabbedValueBaselineRel : kValueBaselineRel;
    const float    barTopRel    = tabbed ? kTabbedBarTopRel        : kBarTopRel;
    const float    nx           = SidePanel::nameX(L);
    const float    barW         = std::max(1.f, SidePanel::valueRightX(L) - nx);
    const float    sc           = std::min(L.sx, L.sy);

    // Cohesive elevated studio surface behind metrics panel (when drawn standalone in --shot/--shotreal).
    if (!tabbed) {
        ofFill();
        ofSetColor(p.panel);
        ofDrawRectangle(L.metrics);
        draw::hairlineH(L.metrics.x, L.metrics.getRight(), L.metrics.y, p.rule);
        draw::hairlineH(L.metrics.x, L.metrics.getRight(), L.metrics.y + 1.f, withAlpha(p.specular, 0.04f));
    }

    thread_local ofMesh barChromeMesh;
    barChromeMesh.clear();
    barChromeMesh.setMode(OF_PRIMITIVE_TRIANGLES);

    for (int i = 0; i < SidePanel::kRowCount; ++i) {
        const MetricRow&  r   = st.rows[static_cast<std::size_t>(i)];
        const ofRectangle rr  = tabbed ? SidePanel::tabbedRowRect(L, i) : SidePanel::rowRect(L, i);
        const float       mul = r.rowValid ? 1.f : 0.40f;   // §5: 40% row opacity when invalid
        const bool        hot = r.hovered || r.locked;

        if (hot) {
            const ofRectangle cardR(nx - 8.f * L.sx, rr.y + 1.5f * L.sy,
                                    barW + 16.f * L.sx, std::max(1.f, rr.height - 2.5f * L.sy));
            draw::roundedRect(cardR, 3.f * sc, withAlpha(p.panelElevated, 0.92f),
                              withAlpha(p.ruleStrong, 0.85f), 1.f);
            draw::appendQuad(barChromeMesh, cardR.x + 1.f, cardR.y + 3.f * L.sy,
                             2.5f * sc, std::max(1.f, cardR.height - 6.f * L.sy),
                             ofFloatColor(withAlpha(actCol, 0.95f)));
        } else if (i > 0) {
            draw::appendQuad(barChromeMesh, nx, std::round(rr.y), barW, 1.f,
                             ofFloatColor(withAlpha(p.rule, 0.45f)));
        }

        const ofColor nameCol = hot ? p.text : p.muted;
        textTracked(fonts().section11, r.name, nx, rr.y + nameBaseRel * L.sy,
                    type::kSection * kSectionTracking * L.sx, withAlpha(nameCol, mul));

        const float valueBase = rr.y + valueBaseRel * L.sy;
        const float numRight  = SidePanel::numberRightX(L, i);
        textRight(fonts().metricValue, r.value, numRight, valueBase, withAlpha(p.text, mul));
        if (r.hasBaseline && !r.deltaText.empty() && r.rowValid) {
            const float valW = textWidth(fonts().metricValue, r.value);
            const float dw   = textWidth(fonts().mono12, r.deltaText) + 8.f * L.sx;
            const float dh   = 15.f * L.sy;
            const float dx   = numRight - valW - 10.f * L.sx - dw;
            const float dy   = valueBase - dh + 1.5f * L.sy;
            draw::roundedRect(ofRectangle(dx, dy, dw, dh), 2.5f * sc,
                              withAlpha(p.warn, 0.14f), withAlpha(p.warn, 0.55f), 1.f);
            textCenter(fonts().mono12, r.deltaText, dx + dw * 0.5f,
                       baselineForCenter(fonts().mono12, r.deltaText, dy + dh * 0.5f), p.warn);
        }

        textLeft(fonts().name12, r.unit, numRight + kUnitGapRel * L.sx, valueBase, withAlpha(p.muted, mul));

        const ofRectangle track(nx, rr.y + barTopRel * L.sy, barW, kBarHeightRel * L.sy);
        draw::appendQuad(barChromeMesh, track.x, track.y, track.width, track.height,
                         ofFloatColor(withAlpha(p.ink, mul)));
        draw::appendQuad(barChromeMesh, track.x, track.y, track.width, 1.f,
                         ofFloatColor(withAlpha(p.rule, 0.80f * mul)));

        const ofFloatColor tickCol(withAlpha(p.ruleStrong, 0.40f * mul));
        for (int q = 1; q <= 3; ++q) {
            const float tx = std::round(track.x + track.width * (0.25f * static_cast<float>(q)));
            draw::appendQuad(barChromeMesh, tx, track.y + 1.f, 1.f, std::max(1.f, track.height - 1.f), tickCol);
        }

        if (!r.rowValid) continue;

        const float fillAlpha = (hot ? 1.0f : 0.86f) * mul;   // §5: hover raises alpha
        const bool  split     = r.validA && r.validB;

        if (split) {
            // 7px = 3px A + 1px divider + 3px B (scaled by L.sx / L.sy); emphasize active focal team.
            const float y0   = std::round(track.y);
            const float wA   = std::round(track.width * r.normA);
            const float wB   = std::round(track.width * r.normB);
            const float subH = 3.f * L.sy;
            const float divH = 1.f * L.sy;
            const float bOff = 4.f * L.sy;
            const float aAlpha = st.activeIsA ? fillAlpha : (fillAlpha * 0.52f);
            const float bAlpha = st.activeIsA ? (fillAlpha * 0.52f) : fillAlpha;

            if (wA > 0.5f) {
                draw::appendQuad(barChromeMesh, track.x, y0, wA, subH, ofFloatColor(withAlpha(colorA, aAlpha)));
                if (st.activeIsA && wA >= 4.f) {
                    draw::appendQuad(barChromeMesh, track.x + wA - 2.f, y0, 2.f, subH,
                                     ofFloatColor(withAlpha(p.text, 0.72f * mul)));
                }
            }
            if (wB > 0.5f) {
                draw::appendQuad(barChromeMesh, track.x, y0 + bOff, wB, subH, ofFloatColor(withAlpha(colorB, bAlpha)));
                if (!st.activeIsA && wB >= 4.f) {
                    draw::appendQuad(barChromeMesh, track.x + wB - 2.f, y0 + bOff, 2.f, subH,
                                     ofFloatColor(withAlpha(p.text, 0.72f * mul)));
                }
            }
            draw::appendQuad(barChromeMesh, track.x, y0 + subH, track.width, divH,
                             ofFloatColor(withAlpha(p.ink, 0.90f * mul)));

            if (r.hasBaseline) {
                const ofFloatColor baseCol(withAlpha(p.text, 0.90f));
                draw::appendQuad(barChromeMesh, std::round(track.x + track.width * r.baseNormA), y0 - 1.f * L.sy,
                                 1.5f * L.sx, 4.f * L.sy, baseCol);
                draw::appendQuad(barChromeMesh, std::round(track.x + track.width * r.baseNormB), y0 + bOff,
                                 1.5f * L.sx, 4.f * L.sy, baseCol);
            }
        } else {
            const ofColor c = r.validA ? colorA : colorB;
            const float   w = track.width * (r.validA ? r.normA : r.normB);
            if (w > 0.5f) {
                draw::appendQuad(barChromeMesh, track.x, track.y, w, track.height, ofFloatColor(withAlpha(c, fillAlpha)));
                if (w >= 4.f) {
                    draw::appendQuad(barChromeMesh, track.x + w - 2.f, track.y, 2.f, track.height,
                                     ofFloatColor(withAlpha(p.text, 0.72f * mul)));
                }
            }
            if (r.hasBaseline) {
                const float bn = r.validA ? r.baseNormA : r.baseNormB;
                draw::appendQuad(barChromeMesh, std::round(track.x + track.width * bn), track.y - 1.f * L.sy,
                                 1.5f * L.sx, track.height + 2.f * L.sy, ofFloatColor(withAlpha(p.text, 0.90f)));
            }
        }
    }

    if (barChromeMesh.getNumVertices() > 0) {
        ofFill();
        ofSetColor(255);
        barChromeMesh.draw();
    }
}

} // namespace

void SidePanel::draw(const Layout& L, const SidePanelState& st, const TeamBranding& branding) {
    drawRowsImpl(L, st, branding, false);
}

void SidePanel::drawTabbed(const Layout& L, const SidePanelState& st, const TeamBranding& branding) {
    drawRowsImpl(L, st, branding, true);
}

} // namespace ui
} // namespace bv
