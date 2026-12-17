#include "ControlDeck.h"

#include "DrawUtil.h"

#include <algorithm>
#include <cmath>

namespace bv {
namespace ui {
namespace {

// Row vertical layout inside Layout::metrics (design units, 1600 x 900).
constexpr float kTabTopRel    = 3.f;
constexpr float kTabHRel      = 23.f;
constexpr float kRow1TopRel   = 34.f;
constexpr float kRow2TopRel   = 82.f;
constexpr float kDiv1Rel      = 129.f;
constexpr float kRow3TopRel   = 131.f;
constexpr float kRow4TopRel   = 179.f;
constexpr float kDiv2Rel      = 227.f;
constexpr float kRow5TopRel   = 229.f;
constexpr float kRowHRel      = 46.f;
constexpr float kRow5HRel     = 48.f;
constexpr float kBtnHRel      = 28.f;
constexpr float kStatusBtnH   = 26.f;
constexpr float kLabelColWRel = 66.f;
constexpr float kTabGapRel    = 4.f;

float rowBtnY(const Layout& L, float rowTopRel, float rowHRel, float h) {
    return L.metrics.y + (rowTopRel + (rowHRel - h / std::max(1e-4f, L.sy)) * 0.5f) * L.sy;
}

void appendTabBarButtons(const Layout& L, const ControlDeckState& st, std::vector<ControlButton>& out) {
    const Palette& p = pal();
    const float x0   = L.metrics.x + L.insetX;
    const float x1   = L.valueRightX;
    const float y    = L.metrics.y + kTabTopRel * L.sy;
    const float h    = kTabHRel * L.sy;
    const float gap  = kTabGapRel * L.sx;

    float cx = x0;
    const float wCtrl  = 76.f * L.sx;
    const float wMat   = 68.f * L.sx;
    const float wMet   = 64.f * L.sx;
    const float wTune  = 46.f * L.sx;

    out.push_back({ControlAction::ModeControls, ofRectangle(cx, y, wCtrl, h), "CONTROLS",
                   st.mode == BottomPaneMode::Controls, true, false, p.text, false});
    cx += wCtrl + gap;
    out.push_back({ControlAction::ModeMatchup, ofRectangle(cx, y, wMat, h), "MATCHUP",
                   st.mode == BottomPaneMode::Matchup, true, false, p.text, false});
    cx += wMat + gap;
    out.push_back({ControlAction::ModeMetrics, ofRectangle(cx, y, wMet, h), "METRICS",
                   st.mode == BottomPaneMode::Metrics, true, false, p.text, false});
    cx += wMet + gap;
    out.push_back({ControlAction::ModeTuner, ofRectangle(cx, y, wTune, h), "TUNE",
                   st.mode == BottomPaneMode::Tuner, true, st.tunerModified, p.warn, false});

    const float wSave  = 92.f * L.sx;
    const float wStats = 62.f * L.sx;
    const float saveX  = x1 - wSave;
    const float statsX = saveX - gap - wStats;
    if (st.mode == BottomPaneMode::Metrics) {
        // Inline focal-team switch when viewing METRICS so users do not need to jump back to CONTROLS.
        const Team activeTeam = st.activeIsA ? Team::A : Team::B;
        const std::string teamLbl = "TEAM: " + std::string(teamCode(activeTeam, st.branding));
        const float wTeam = 86.f * L.sx;
        out.push_back({ControlAction::ToggleActiveTeam, ofRectangle(statsX - gap - wTeam, y, wTeam, h),
                       teamLbl, true, false, true, teamColor(activeTeam, st.branding), false});
    }
    out.push_back({ControlAction::OpenStatsAgent, ofRectangle(statsX, y, wStats, h), "STATS",
                   false, false, false, p.text, false});
    out.push_back({ControlAction::SavePng, ofRectangle(saveX, y, wSave, h),
                   st.savedToastActive ? "SAVED PNG" : "SAVE PNG",
                   st.savedToastActive, false, false, st.savedToastActive ? p.calibOk : p.text, false});
}

void appendControlsBodyButtons(const Layout& L, const ControlDeckState& st, std::vector<ControlButton>& out) {
    const Palette& p      = pal();
    const float    x0     = L.metrics.x + L.insetX;
    const float    x1     = L.valueRightX;
    const float    bx0    = x0 + kLabelColWRel * L.sx;
    const float    bw     = std::max(1.f, x1 - bx0);
    const float    segGap = 1.f; // 1px internal hairline between segments inside each NLE rail
    const float    bh     = kBtnHRel * L.sy;

    {
        const float y  = rowBtnY(L, kRow1TopRel, kRowHRel, bh);
        const float w  = (bw - 3.f * segGap) * 0.25f;
        float       cx = bx0;
        out.push_back({ControlAction::ToggleGuard, ofRectangle(cx, y, w, bh), "GUARD",
                       st.showGuard, false, false, p.text, true});
        cx += w + segGap;
        out.push_back({ControlAction::ToggleAreaHull, ofRectangle(cx, y, w, bh), "AREA HULL",
                       st.showAreaHull, false, false, p.text, true});
        cx += w + segGap;
        out.push_back({ControlAction::ToggleHalfCourt, ofRectangle(cx, y, w, bh), "HALF COURT",
                       st.halfCourt, false, false, p.text, true});
        cx += w + segGap;
        out.push_back({ControlAction::ToggleCamFov, ofRectangle(cx, y, std::max(1.f, x1 - cx), bh), "CAM FOV",
                       st.showCamFov, false, false, p.text, true});
    }

    // Row 2: VIDEO (3 equal segments; reserve chromatic team accent exclusively for TEAM selector)
    {
        const float y  = rowBtnY(L, kRow2TopRel, kRowHRel, bh);
        const float w  = (bw - 2.f * segGap) / 3.f;
        float       cx = bx0;
        out.push_back({ControlAction::ToggleVideoOverlay, ofRectangle(cx, y, w, bh), "BOXES & COURT",
                       st.showVideoOverlay, false, false, p.text, true});
        cx += w + segGap;
        out.push_back({ControlAction::ToggleJerseyTags, ofRectangle(cx, y, w, bh), "JERSEY TAGS",
                       st.showJerseyTags, false, false, p.text, true});
        cx += w + segGap;
        const Team activeTeam = st.activeIsA ? Team::A : Team::B;
        const std::string teamLbl = "TEAM: " + std::string(teamCode(activeTeam, st.branding));
        out.push_back({ControlAction::ToggleActiveTeam, ofRectangle(cx, y, std::max(1.f, x1 - cx), bh), teamLbl,
                       true, false, true, teamColor(activeTeam, st.branding), true});
    }

    {
        const float y    = rowBtnY(L, kRow3TopRel, kRowHRel, bh);
        const float wOff = 60.f * L.sx;
        const float wT   = (bw - wOff - 4.f * segGap) * 0.25f;
        float       cx   = bx0;
        out.push_back({ControlAction::ToolOff, ofRectangle(cx, y, wOff, bh), "OFF",
                       st.chalkTool == ChalkTool::Off, false, false, p.text, true});
        cx += wOff + segGap;
        out.push_back({ControlAction::ToolRun, ofRectangle(cx, y, wT, bh), "RUN",
                       st.chalkTool == ChalkTool::RunArrow, false, false, p.text, true});
        cx += wT + segGap;
        out.push_back({ControlAction::ToolPass, ofRectangle(cx, y, wT, bh), "PASS",
                       st.chalkTool == ChalkTool::PassArrow, false, false, p.text, true});
        cx += wT + segGap;
        out.push_back({ControlAction::ToolScreen, ofRectangle(cx, y, wT, bh), "SCREEN",
                       st.chalkTool == ChalkTool::ScreenBar, false, false, p.text, true});
        cx += wT + segGap;
        out.push_back({ControlAction::ToolZone, ofRectangle(cx, y, std::max(1.f, x1 - cx), bh), "ZONE",
                       st.chalkTool == ChalkTool::ZoneCircle, false, false, p.text, true});
    }

    {
        const float y    = rowBtnY(L, kRow4TopRel, kRowHRel, bh);
        const float net  = std::max(5.f, bw - 4.f * segGap);
        const float w0   = net * 0.21f;
        const float w1   = net * 0.17f;
        const float w2   = net * 0.20f;
        const float w3   = net * 0.20f;
        float       cx   = bx0;
        const std::string undoLbl =
            (st.chalkStrokesHere > 0) ? ("UNDO (" + std::to_string(st.chalkStrokesHere) + ")") : "UNDO";
        const std::string inLbl =
            (st.rangeStartFrame >= 0) ? ("IN " + std::to_string(st.rangeStartFrame)) : "SET [";
        const std::string outLbl =
            (st.rangeEndFrame >= 0) ? ("OUT " + std::to_string(st.rangeEndFrame)) : "SET ]";
        const bool hasRange = (st.rangeStartFrame >= 0 || st.rangeEndFrame >= 0);

        out.push_back({ControlAction::ChalkUndo, ofRectangle(cx, y, w0, bh), undoLbl,
                       st.chalkStrokesHere > 0, false, false, p.text, true});
        cx += w0 + segGap;
        out.push_back({ControlAction::ChalkClear, ofRectangle(cx, y, w1, bh), "CLEAR",
                       false, false, false, p.danger, true});
        cx += w1 + segGap;
        out.push_back({ControlAction::SetRangeIn, ofRectangle(cx, y, w2, bh), inLbl,
                       st.rangeStartFrame >= 0, false, false, p.warn, true});
        cx += w2 + segGap;
        out.push_back({ControlAction::SetRangeOut, ofRectangle(cx, y, w3, bh), outLbl,
                       st.rangeEndFrame >= 0, false, false, p.warn, true});
        cx += w3 + segGap;
        out.push_back({ControlAction::ClearRange, ofRectangle(cx, y, std::max(1.f, x1 - cx), bh), "FULL SHOT",
                       !hasRange, false, false, p.text, true});
    }

    {
        const float sh = kStatusBtnH * L.sy;
        const float y  = rowBtnY(L, kRow5TopRel, kRow5HRel, sh);
        const float w  = 112.f * L.sx;
        if (st.whatIfActive) {
            out.push_back({ControlAction::ResetWhatIf, ofRectangle(x1 - w, y, w, sh), "RESET WHAT-IF",
                           true, false, false, p.warn, false});
        } else {
            out.push_back({ControlAction::ModeMatchup, ofRectangle(x1 - w, y, w, sh), "MATCHUP",
                           false, false, false, p.text, false});
        }
    }
}

const char* hoverTooltipFor(ControlAction a) {
    switch (a) {
        case ControlAction::ToggleGuard:        return "Nearest-defender links & OPEN halos";
        case ControlAction::ToggleAreaHull:     return "Team formation convex hulls on board";
        case ControlAction::ToggleHalfCourt:    return "Focus active half-court or full court";
        case ControlAction::ToggleCamFov:       return "Calibrated broadcast camera FOV cone";
        case ControlAction::ToggleVideoOverlay: return "Toggle video player boxes & overlays";
        case ControlAction::ToggleJerseyTags:   return "Show or hide jersey number tags";
        case ControlAction::ToggleActiveTeam:   return "Switch focal team for Metrics & What-If";
        case ControlAction::ToolOff:            return "Exit floor chalkboard drawing mode";
        case ControlAction::ToolRun:            return "Draw solid run arrow on floor or board";
        case ControlAction::ToolPass:           return "Draw dashed pass arrow on floor or board";
        case ControlAction::ToolScreen:         return "Draw screen T-bar on floor or board";
        case ControlAction::ToolZone:           return "Draw shaded zone circle on floor or board";
        case ControlAction::ChalkUndo:          return "Undo latest chalk stroke on this shot";
        case ControlAction::ChalkClear:         return "Clear all chalk strokes on this shot";
        case ControlAction::SetRangeIn:         return "Set Matchup Curve custom start frame";
        case ControlAction::SetRangeOut:        return "Set Matchup Curve custom end frame";
        case ControlAction::ClearRange:         return "Reset Matchup Curve to full shot";
        case ControlAction::ResetWhatIf:        return "Restore original tracked positions";
        case ControlAction::ModeMatchup:        return "Open pairwise distance curve";
        case ControlAction::ModeTuner:          return "Live tactical floor & occlusion sliders (P)";
        case ControlAction::OpenStatsAgent:     return "Open local Companion Web Stats Panel (S)";
        case ControlAction::SavePng:            return "Export 1600x900 Tactical Report PNG";
        default:                                return nullptr;
    }
}

void drawButtonGl(const Layout& L, const ControlButton& btn, bool hovered) {
    const Palette&     p  = pal();
    const ofRectangle& r  = btn.rect;
    const float        cy = r.y + r.height * 0.5f;
    const float        sc = std::min(L.sx, L.sy);

    // 1) Architectural flat text tab with clean 2px bottom indicator (no pill box behind tab)
    if (btn.isTab) {
        if (hovered && !btn.active) {
            draw::roundedRect(r, 2.f * sc, withAlpha(p.pillHover, 0.55f));
        }
        if (btn.active) {
            ofFill();
            ofSetColor(p.text);
            ofDrawRectangle(r.x + 4.f * L.sx, r.getBottom() - 2.f * L.sy,
                            std::max(1.f, r.width - 8.f * L.sx), 2.f * L.sy);
        }
        const ofColor tc = btn.active ? p.text : (hovered ? p.text : p.muted);
        textCenter(fonts().section11, btn.label, r.x + r.width * 0.5f,
                   baselineForCenter(fonts().section11, btn.label, cy), tc);
        if (btn.showDot) {
            draw::disc(r.getRight() - 4.5f * L.sx, r.y + 5.5f * L.sy, 2.2f * sc, btn.accent);
        }
        return;
    }

    const bool isSave   = (btn.action == ControlAction::SavePng);
    const bool isDanger = (btn.action == ControlAction::ChalkClear);
    const bool isTeam   = (btn.action == ControlAction::ToggleActiveTeam);
    const bool isWarn   = (btn.action == ControlAction::ResetWhatIf ||
                           btn.action == ControlAction::SetRangeIn ||
                           btn.action == ControlAction::SetRangeOut);

    if (btn.inRail) {
        // 2) NLE segmented-rail item: borderless resting inside recessed rail, clean solid active block.
        if (btn.active) {
            ofFill();
            ofSetColor(hovered ? withAlpha(p.surfaceActive, 1.f) : p.surfaceActive);
            ofDrawRectangle(r);
            // Crisp 2px top accent tick (achromatic white for UI chrome, team/warn only for data state)
            const ofColor barCol = isTeam ? btn.accent : (isWarn ? p.warn : p.text);
            ofSetColor(barCol);
            ofDrawRectangle(r.x, r.y, r.width, std::max(1.5f, 2.f * L.sy));
        } else if (hovered) {
            ofFill();
            ofSetColor(p.pillHover);
            ofDrawRectangle(r);
        }
    } else {
        // 3) Standalone flat utility button (2px micro-radius, subtle 1px hairline, zero neon glow).
        const ofColor fill = btn.active
            ? p.surfaceActive
            : (hovered ? p.pillHover : p.pillBg);
        const ofColor stroke = (isTeam && btn.active)
            ? withAlpha(btn.accent, 0.70f)
            : (hovered ? p.ruleStrong : p.rule);
        draw::roundedRect(r, 2.f * sc, fill, stroke, 1.f);
        if (isTeam && btn.active) {
            ofFill();
            ofSetColor(btn.accent);
            ofDrawRectangle(r.x + 1.f, r.y + 1.f, 2.5f * sc, std::max(1.f, r.height - 2.f));
        }
    }

    float leftBound  = r.x + 4.f * L.sx;
    float rightBound = r.getRight() - 4.f * L.sx;
    const bool isChalkIcon = (btn.action == ControlAction::ToolRun ||
                              btn.action == ControlAction::ToolPass ||
                              btn.action == ControlAction::ToolScreen ||
                              btn.action == ControlAction::ToolZone);
    if (isChalkIcon) {
        const float   ix    = r.x + 13.f * L.sx;
        const float   iconS = 4.4f * sc;
        const float   lw    = std::max(1.2f, 1.35f * sc);
        const ofColor ic    = btn.active ? (isWarn ? p.warn : p.text) : (hovered ? p.text : p.muted);
        if (btn.action == ControlAction::ToolRun)         draw::iconRunArrow(ix, cy, iconS, ic, lw);
        else if (btn.action == ControlAction::ToolPass)   draw::iconPassArrow(ix, cy, iconS, ic, lw);
        else if (btn.action == ControlAction::ToolScreen) draw::iconScreenT(ix, cy, iconS, ic, lw);
        else if (btn.action == ControlAction::ToolZone)   draw::iconZoneRing(ix, cy, iconS * 0.85f, ic, lw);
        leftBound = ix + iconS + 3.f * L.sx;
    } else if (isSave) {
        const float   ix    = r.x + 13.f * L.sx;
        const float   iconS = 4.4f * sc;
        const ofColor ic    = btn.active ? p.calibOk : (hovered ? p.text : p.muted);
        draw::iconExport(ix, cy, iconS, ic, std::max(1.2f, 1.3f * sc));
        leftBound = ix + iconS + 3.f * L.sx;
    } else if (btn.showDot && isTeam) {
        const float dotR = 3.0f * sc;
        const float dotX = r.x + 11.f * L.sx;
        draw::disc(dotX, cy, dotR, btn.accent);
        leftBound = dotX + dotR + 3.f * L.sx;
    } else if (btn.action == ControlAction::ModeMatchup) {
        draw::iconChevronRight(r.getRight() - 11.f * L.sx, cy, 3.8f * sc,
                               hovered ? p.text : p.muted, std::max(1.2f, 1.4f * sc));
        rightBound = r.getRight() - 17.f * L.sx;
    }

    const float textCenterX = (leftBound + rightBound) * 0.5f;
    ofColor tc = btn.active ? p.text : (hovered ? p.text : p.muted);
    if (isDanger && hovered) tc = p.danger;
    else if (btn.active && isWarn) tc = p.warn;
    else if (btn.active && isSave) tc = p.calibOk;
    textCenter(fonts().section11, btn.label, textCenterX,
               baselineForCenter(fonts().section11, btn.label, cy), tc);
}

} // namespace

ofRectangle ControlDeck::bodyRect(const Layout& L) {
    const float dy = kTabBarH * L.sy;
    return ofRectangle(L.metrics.x, L.metrics.y + dy, L.metrics.width, std::max(1.f, L.metrics.height - dy));
}

std::vector<ControlButton> ControlDeck::buttons(const Layout& L, const ControlDeckState& st, bool includeBody) {
    std::vector<ControlButton> out;
    out.reserve(includeBody ? 25 : 7);
    appendTabBarButtons(L, st, out);
    if (includeBody) appendControlsBodyButtons(L, st, out);
    return out;
}

ControlAction ControlDeck::hitTest(const Layout& L, const ControlDeckState& st, const glm::vec2& pt) {
    if (!L.metrics.inside(pt.x, pt.y)) return ControlAction::None;
    const bool includeBody = (st.mode == BottomPaneMode::Controls);
    const auto btns = buttons(L, st, includeBody);
    for (const ControlButton& b : btns) {
        if (b.rect.inside(pt.x, pt.y)) return b.action;
    }
    return ControlAction::None;
}

void ControlDeck::drawTabBar(const Layout& L, const ControlDeckState& st) {
    const Palette& p  = pal();
    const float    x0 = L.metrics.x + L.insetX;
    const float    x1 = L.valueRightX;

    ofFill();
    ofSetColor(p.panel);
    ofDrawRectangle(L.metrics);
    draw::hairlineH(L.metrics.x, L.metrics.getRight(), L.metrics.y, p.rule);
    draw::hairlineH(L.metrics.x, L.metrics.getRight(), L.metrics.y + 1.f, withAlpha(p.specular, 0.045f));

    thread_local std::vector<ControlButton> tabBtns;
    tabBtns.clear();
    tabBtns.reserve(7);
    appendTabBarButtons(L, st, tabBtns);
    for (const ControlButton& b : tabBtns) {
        const bool hov = (st.hoveredAction == b.action && b.action != ControlAction::None);
        drawButtonGl(L, b, hov);
    }

    draw::hairlineH(x0, x1, L.metrics.y + kTabBarH * L.sy, p.rule);
}

void ControlDeck::drawControlsBody(const Layout& L, const ControlDeckState& st) {
    const Palette& p   = pal();
    const float    x0  = L.metrics.x + L.insetX;
    const float    x1  = L.valueRightX;
    const float    bx0 = x0 + kLabelColWRel * L.sx;
    const float    bw  = std::max(1.f, x1 - bx0);
    const float    bh  = kBtnHRel * L.sy;
    const float    sc  = std::min(L.sx, L.sy);

    // Group row headers + recessed NLE segmented rail troughs behind Rows 1..4
    const struct {
        const char* title;
        float       topRel;
    } kRowTitles[4] = {
        {"BOARD", kRow1TopRel},
        {"VIDEO", kRow2TopRel},
        {"CHALK", kRow3TopRel},
        {"EDIT",  kRow4TopRel},
    };
    for (const auto& rt : kRowTitles) {
        const float cy = L.metrics.y + (rt.topRel + kRowHRel * 0.5f) * L.sy;
        textTracked(fonts().section11, rt.title, x0, baselineForCenter(fonts().section11, rt.title, cy),
                    type::kSection * kSectionTracking * L.sx, p.muted);
        const float ry = rowBtnY(L, rt.topRel, kRowHRel, bh);
        draw::roundedRect(ofRectangle(bx0 - 1.f, ry - 1.f, bw + 2.f, bh + 2.f), 3.f * sc, p.ink, p.rule, 1.f);
    }

    draw::hairlineH(x0, x1, L.metrics.y + kDiv1Rel * L.sy, withAlpha(p.rule, 0.85f));
    draw::hairlineH(x0, x1, L.metrics.y + kDiv2Rel * L.sy, withAlpha(p.rule, 0.85f));

    // Draw all interactive body segments & standalone action button (zero per-frame heap allocation)
    thread_local std::vector<ControlButton> bodyBtns;
    bodyBtns.clear();
    bodyBtns.reserve(20);
    appendControlsBodyButtons(L, st, bodyBtns);
    for (std::size_t i = 0; i < bodyBtns.size(); ++i) {
        const ControlButton& b = bodyBtns[i];
        const bool hov = (st.hoveredAction == b.action && b.action != ControlAction::None);
        drawButtonGl(L, b, hov);
        if (b.inRail && i + 1 < bodyBtns.size() && bodyBtns[i + 1].inRail &&
            std::fabs(bodyBtns[i + 1].rect.y - b.rect.y) < 1.f) {
            draw::hairlineV(b.rect.getRight(), b.rect.y + 3.f * L.sy, b.rect.getBottom() - 3.f * L.sy, p.rule);
        }
    }

    const float sCy = L.metrics.y + (kRow5TopRel + kRow5HRel * 0.5f) * L.sy;
    const char* hovTip = hoverTooltipFor(st.hoveredAction);
    if (st.whatIfActive) {
        const std::string msg = st.whatIfSummary.empty() ? "WHAT-IF ACTIVE" : st.whatIfSummary;
        const float pw = std::min(bw + kLabelColWRel * L.sx - 122.f * L.sx, textWidth(fonts().mono12, msg) + 14.f * L.sx);
        const float ph = 20.f * L.sy;
        draw::roundedRect(ofRectangle(x0, sCy - ph * 0.5f, pw, ph), 3.f * sc,
                          withAlpha(p.warn, 0.14f), withAlpha(p.warn, 0.55f), 1.f);
        const std::string shown = utf8FitWidth(fonts().mono12, msg, std::max(24.f, pw - 12.f * L.sx));
        textLeft(fonts().mono12, shown, x0 + 7.f * L.sx, baselineForCenter(fonts().mono12, shown, sCy), p.warn);
    } else if (hovTip != nullptr) {
        textLeft(fonts().name12, hovTip, x0, baselineForCenter(fonts().name12, hovTip, sCy), p.text);
    } else if (st.chalkTool != ChalkTool::Off) {
        const std::string msg = "CHALK ACTIVE  " + std::string(kMiddle) + "  Drag on video floor or 2D court";
        textLeft(fonts().name12, msg, x0, baselineForCenter(fonts().name12, msg, sCy), p.text);
    } else {
        float cx = x0;
        const bool hasOpen = (st.openLookCount > 0);
        const std::string openTxt = "OPEN " + std::to_string(st.openLookCount);
        const float ow = textWidth(fonts().mono12, openTxt) + 14.f * L.sx;
        const float ph = 20.f * L.sy;
        draw::roundedRect(ofRectangle(cx, sCy - ph * 0.5f, ow, ph), 3.f * sc,
                          hasOpen ? withAlpha(p.warn, 0.14f) : p.ink,
                          hasOpen ? withAlpha(p.warn, 0.52f) : p.rule, 1.f);
        textCenter(fonts().mono12, openTxt, cx + ow * 0.5f,
                   baselineForCenter(fonts().mono12, openTxt, sCy),
                   hasOpen ? p.warn : p.muted);
        cx += ow + 8.f * L.sx;

        const std::string guardStr =
            (st.minGuardDistM >= 0.f && std::isfinite(st.minGuardDistM))
                ? (fmtMeters(st.minGuardDistM) + "m")
                : std::string(kEmDash);
        const std::string guardTxt = "MIN GUARD " + guardStr;
        const float gw = textWidth(fonts().mono12, guardTxt) + 14.f * L.sx;
        draw::roundedRect(ofRectangle(cx, sCy - ph * 0.5f, gw, ph), 3.f * sc, p.ink, p.rule, 1.f);
        textCenter(fonts().mono12, guardTxt, cx + gw * 0.5f,
                   baselineForCenter(fonts().mono12, guardTxt, sCy), p.text);
    }
}

} // namespace ui
} // namespace bv
