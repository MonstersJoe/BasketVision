#include "UiSelfTest.h"

#include "ControlDeck.h"
#include "DrawUtil.h"
#include "Layout.h"
#include "MinimapView.h"
#include "Shell.h"
#include "SidePanel.h"
#include "SyntheticScene.h"
#include "Theme.h"
#include "TunerPanel.h"
#include "analysis/MetricEngine.h"
#include "analysis/TacticalAnalyzer.h"
#include "core/CourtModel.h"
#include "core/CourtSpec.h"
#include "core/PathUtil.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>

namespace bv {
namespace ui {
namespace {

constexpr float kTol01 = 2.0f;    // U-01 tolerance (UI_SPEC allows +/-2px)
constexpr float kTol02 = 1.0f;    // U-02 scaling tolerance
constexpr float kTol05 = 0.75f;   // U-05 screen coordinate tolerance

bool approxEq(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

std::string rectStr(const ofRectangle& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1) << "(" << r.x << "," << r.y << "," << r.width << "," << r.height
       << ")";
    return os.str();
}

std::string pairStr(float a, float b) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << a << " vs " << b;
    return os.str();
}

struct ExpectedRect {
    const char* name;
    ofRectangle r;
};

// Verbatim table from UI_SPEC sec. 3
const ExpectedRect kExpected[7] = {
    {"topBar", ofRectangle(0.f, 0.f, 1600.f, 52.f)},
    {"video", ofRectangle(0.f, 52.f, 1040.f, 740.f)},
    {"rightColumn", ofRectangle(1052.f, 52.f, 548.f, 740.f)},
    {"roundHeader", ofRectangle(1052.f, 52.f, 548.f, 44.f)},
    {"minimap", ofRectangle(1052.f, 96.f, 548.f, 416.f)},
    {"metrics", ofRectangle(1052.f, 512.f, 548.f, 280.f)},
    {"timeline", ofRectangle(0.f, 792.f, 1600.f, 108.f)},
};

const ofRectangle& actualRect(const Layout& L, int i) {
    switch (i) {
        case 0: return L.topBar;
        case 1: return L.video;
        case 2: return L.rightColumn;
        case 3: return L.roundHeader;
        case 4: return L.minimap;
        case 5: return L.metrics;
        default: return L.timeline;
    }
}

TestResult testU01() {
    TestResult r{"U-01", "Layout::compute(1600,900) matches UI_SPEC sec. 3", true, ""};

    const Layout L = computeLayout(1600.f, 900.f);
    std::ostringstream os;
    for (int i = 0; i < 7; ++i) {
        const ofRectangle& a = actualRect(L, i);
        const ofRectangle& e = kExpected[i].r;
        const bool ok = approxEq(a.x, e.x, kTol01) && approxEq(a.y, e.y, kTol01) && approxEq(a.width, e.width, kTol01) &&
                        approxEq(a.height, e.height, kTol01);
        if (!ok) {
            r.pass = false;
            os << kExpected[i].name << " got " << rectStr(a) << " want " << rectStr(e) << "; ";
        }
    }
    if (r.pass) {
        os << "7/7 rects within +/-" << kTol01 << "px; scale = " << L.sx << " / " << L.sy
           << "; value column right edge x = " << L.valueRightX << " (spec 1588)";
    }
    r.detail = os.str();
    return r;
}

TestResult testU02() {
    TestResult r{"U-02", "1280x720 scales proportionally without overlap", true, ""};
    std::ostringstream os;

    const Layout L = computeLayout(1280.f, 720.f);
    const float    sx = 1280.f / 1600.f;
    const float    sy = 720.f / 900.f;

    // (a) Every rect scales proportionally and stays completely inside the canvas
    for (int i = 0; i < 7; ++i) {
        const ofRectangle& a = actualRect(L, i);
        const ofRectangle& e = kExpected[i].r;
        if (!approxEq(a.x, e.x * sx, kTol02) || !approxEq(a.y, e.y * sy, kTol02) ||
            !approxEq(a.width, e.width * sx, kTol02) || !approxEq(a.height, e.height * sy, kTol02)) {
            r.pass = false;
            os << kExpected[i].name << " not scaled: " << rectStr(a) << " vs expected "
               << rectStr(ofRectangle(e.x * sx, e.y * sy, e.width * sx, e.height * sy)) << "; ";
        }
        if (!rectInsideCanvas(a, 1280.f, 720.f)) {
            r.pass = false;
            os << kExpected[i].name << " outside canvas; ";
        }
    }

    // (b) Primary panels are pairwise disjoint
    const auto primary = L.primaryPanels();
    for (std::size_t i = 0; i < primary.size(); ++i) {
        for (std::size_t k = i + 1; k < primary.size(); ++k) {
            if (rectsOverlap(primary[i], primary[k])) {
                r.pass = false;
                os << "primary panels overlap: " << rectStr(primary[i]) << " x " << rectStr(primary[k]) << "; ";
            }
        }
    }

    // (c) All three right-column sub-blocks are disjoint and contained within rightColumn
    const ofRectangle subs[3] = {L.roundHeader, L.minimap, L.metrics};
    for (int i = 0; i < 3; ++i) {
        if (!rectContains(L.rightColumn, subs[i])) {
            r.pass = false;
            os << "sub-block not inside right column: " << rectStr(subs[i]) << "; ";
        }
        for (int k = i + 1; k < 3; ++k) {
            if (rectsOverlap(subs[i], subs[k])) {
                r.pass = false;
                os << "sub-blocks overlap: " << rectStr(subs[i]) << " x " << rectStr(subs[k]) << "; ";
            }
        }
    }

    if (r.pass) {
        os << "scale " << pairStr(L.sx, sx) << " / " << pairStr(L.sy, sy) << "; video-height + timeline-top = "
           << (L.video.getBottom()) << " == " << L.timeline.getTop() << "; 4 primary panels disjoint, 3 sub-blocks disjoint";
    }
    r.detail = os.str();
    return r;
}

TestResult testU03() {
    TestResult r{"U-03", "value right edge does not move when 9.9 -> 12.4", true, ""};
    std::ostringstream os;

    const Layout L   = computeLayout(1600.f, 900.f);
    const auto&  f   = fonts().metricValue;
    const float  num = SidePanel::numberRightX(L, 0);   // Value right edge (left of unit)

    const std::string a = fmtMeters(9.9f);    // "9.9"
    const std::string b = fmtMeters(12.4f);   // "12.4"
    const float wa = textWidth(f, a);
    const float wb = textWidth(f, b);

    const float xa = num - wa;
    const float xb = num - wb;
    const float ra = xa + wa;   // Right edge
    const float rb = xb + wb;

    if (!approxEq(ra, rb, 0.01f) || !approxEq(ra, num, 0.01f)) {
        r.pass = false;
        os << "right edges differ: " << pairStr(ra, rb) << " (should both be " << num << "); ";
    }
    if (!(wb > wa)) {
        r.pass = false;
        os << "expected '12.4' wider than '9.9': " << pairStr(wb, wa) << "; ";
    }
    if (approxEq(xa, xb, 0.01f)) {
        r.pass = false;
        os << "left edge did not move -- alignment is not right-anchored: " << pairStr(xa, xb) << "; ";
    }
    // Monospace font self-check: '0' and '8' have equal width
    const float w0 = textWidth(f, "0");
    const float w8 = textWidth(f, "8");
    if (!approxEq(w0, w8, 0.5f)) {
        r.pass = false;
        os << "font is not monospaced: width('0')=" << w0 << " width('8')=" << w8 << "; ";
    }

    if (r.pass) {
        os << std::fixed << std::setprecision(2) << "'9.9' w=" << wa << " x=" << xa << "; '12.4' w=" << wb
           << " x=" << xb << "; both right edges = " << ra << "; mono('0'/'8') = " << w0 << "/" << w8;
    }
    r.detail = os.str();
    return r;
}

TestResult testU04() {
    TestResult r{"U-04", "valid=false renders an em dash, not 0.0", true, ""};
    std::ostringstream os;

    const Layout L = computeLayout(1600.f, 900.f);

    TeamMetrics invalid;                 // valid = false, all values zero
    invalid.width      = 0.f;
    invalid.depth      = 0.f;
    invalid.validCount = 2;
    TeamMetrics good = invalid;
    good.valid       = true;
    good.width       = 12.4f;
    good.depth       = 8.1f;
    good.area        = 68.f;
    good.spacing     = 6.1f;
    good.compactness = 5.2f;

    SidePanelState st;
    SidePanel::build(st, invalid, good, /*activeIsA=*/true);

    const std::string dash = kEmDash;
    for (int i = 0; i < SidePanel::kRowCount; ++i) {
        const MetricRow& row = st.rows[static_cast<std::size_t>(i)];
        if (row.value != dash) {
            r.pass = false;
            os << "row " << i << " (" << row.name << ") value='" << row.value << "' want em dash; ";
        }
        if (row.value == "0.0" || row.value == "0") {
            r.pass = false;
            os << "row " << i << " rendered a zero instead of an invalid marker; ";
        }
        if (row.rowValid) {
            r.pass = false;
            os << "row " << i << " flagged valid although team A is invalid; ";
        }
        if (row.normA != 0.f) {
            r.pass = false;
            os << "row " << i << " bar not empty; ";
        }
    }
    int dashCount = 0;
    for (const MetricRow& row : st.rows) {
        if (row.value == dash) ++dashCount;
    }
    if (dashCount != SidePanel::kRowCount) {
        r.pass = false;
        os << "only " << dashCount << "/" << SidePanel::kRowCount << " rows show the dash; ";
    }

    if (fmtMeters(std::nanf("")) != dash) {
        r.pass = false;
        os << "fmtMeters(NaN) != em dash; ";
    }
    if (fmtArea(std::nanf("")) != dash) {
        r.pass = false;
        os << "fmtArea(NaN) != em dash; ";
    }

    SidePanelState st2;
    SidePanel::build(st2, good, good, true);
    if (st2.rows[0].value != "12.4" || !st2.rows[0].rowValid) {
        r.pass = false;
        os << "valid row did not render a number ('" << st2.rows[0].value << "'); ";
    }

    if (r.pass) {
        os << "6/6 rows = \"" << dash << "\" (utf8 " << dash.size() << " bytes), rowValid=false, bars empty; "
           << "valid counter-check WIDTH=\"" << st2.rows[0].value << "\"";
    }
    r.detail = os.str();
    return r;
}

TestResult testU05(const SyntheticScene& scene, const MinimapView& minimap) {
    TestResult r{"U-05", "minimap player dots land on the right screen position", true, ""};
    std::ostringstream os;

    if (!scene.ready()) {
        r.pass  = false;
        r.detail = "synthetic scene not ready (court spec not loaded)";
        return r;
    }

    const Layout L = computeLayout(1600.f, 900.f);
    const auto   g = minimap.computeGeom(L);
    const float  fit = g.fit;

    // The metric center of the current view must map to the geometric center of courtRect.
    const float viewX0 = !minimap.isFullCourt() && minimap.viewHalf() == 1
                             ? scene.spec().halfLength() : 0.f;
    const glm::vec2 centreM(viewX0 + minimap.viewLenM() * 0.5f, minimap.viewWidM() * 0.5f);
    const glm::vec2 centreS = minimap.courtToScreen(g, centreM);
    const glm::vec2 wantCentre(g.courtRect.x + g.courtRect.width * 0.5f,
                              g.courtRect.y + g.courtRect.height * 0.5f);
    if (glm::length(centreS - wantCentre) > kTol05) {
        r.pass = false;
        os << "centre maps to (" << centreS.x << "," << centreS.y << ") want (" << wantCentre.x << ","
           << wantCentre.y << "); ";
    }

    // Known court coordinates: view top-left / bottom-right corners -> corners of courtRect
    const glm::vec2 tlM(viewX0, 0.f);
    const glm::vec2 brM(viewX0 + minimap.viewLenM(), minimap.viewWidM());
    const glm::vec2 tlS = minimap.courtToScreen(g, tlM);
    const glm::vec2 brS = minimap.courtToScreen(g, brM);
    if (!approxEq(tlS.x, g.courtRect.x, kTol05) || !approxEq(tlS.y, g.courtRect.y, kTol05)) {
        r.pass = false;
        os << "view top-left -> (" << tlS.x << "," << tlS.y << ") want (" << g.courtRect.x << ","
           << g.courtRect.y << "); ";
    }
    if (!approxEq(brS.x, g.courtRect.getRight(), kTol05) || !approxEq(brS.y, g.courtRect.getBottom(), kTol05)) {
        r.pass = false;
        os << "view bottom-right -> (" << brS.x << "," << brS.y << ") want (" << g.courtRect.getRight() << ","
           << g.courtRect.getBottom() << "); ";
    }

    // 1 m has equal screen length along x and y, preserving the true aspect ratio of the current view.
    const float dx1 = glm::length(minimap.courtToScreen(g, glm::vec2(viewX0 + 1.f, 5.f)) -
                                  minimap.courtToScreen(g, glm::vec2(viewX0, 5.f)));
    const float dy1 = glm::length(minimap.courtToScreen(g, glm::vec2(viewX0, 6.f)) -
                                  minimap.courtToScreen(g, glm::vec2(viewX0, 5.f)));
    if (std::fabs(dx1 - dy1) > 0.05f) {
        r.pass = false;
        os << "anisotropic: 1 m -> " << dx1 << " px in x but " << dy1 << " px in y; ";
    }
    if (!approxEq(g.courtRect.width / g.courtRect.height, minimap.viewLenM() / minimap.viewWidM(), 0.002f)) {
        r.pass = false;
        os << "court aspect changed: " << (g.courtRect.width / g.courtRect.height) << " vs "
           << (minimap.viewLenM() / minimap.viewWidM()) << "; ";
    }
    if (!approxEq(fit, dx1, 0.05f)) {
        r.pass = false;
        os << "fit scale mismatch: " << pairStr(fit, dx1) << "; ";
    }

    // Synthetic players: screen coordinates must match the same court-to-screen transform and fall inside courtRect
    const FrameTracks f = scene.frameAt(42.0, Scenario::Normal);
    int               inside = 0;
    for (const Track& tr : f.tracks) {
        const glm::vec2 s = minimap.courtToScreen(g, tr.courtM);
        if (g.courtRect.inside(s.x, s.y)) ++inside;
    }
    if (inside != static_cast<int>(f.tracks.size())) {
        r.pass = false;
        os << inside << "/" << f.tracks.size() << " synthetic players fall inside the court rect; ";
    }

    if (r.pass) {
        os << "courtRect " << rectStr(g.courtRect) << " fit=" << std::fixed << std::setprecision(3) << fit
           << " px/m; centre->(" << centreS.x << "," << centreS.y << "); "
           << minimap.viewLenM() << ":" << minimap.viewWidM() << " aspect kept; "
           << inside << "/" << f.tracks.size() << " dots inside";
    }
    r.detail = os.str();
    return r;
}

TestResult testU06(const SyntheticScene& scene) {
    MinimapView map;
    map.setup(scene.spec(), true);
    const auto layout = computeLayout(1600, 900);
    const glm::vec2 location{scene.spec().length * 0.72f, scene.spec().width * 0.47f};
    bool fixed = true;
    for (int half : {-1, 0, 1}) {
        if (half < 0) map.setViewFull(); else map.setViewHalf(half);
        const auto g = map.computeGeom(layout);
        const auto original = map.courtToScreen(g, location);
        map.setAttacksPositiveX(false);
        fixed = fixed && map.courtToScreen(map.computeGeom(layout), location) == original;
        map.setAttacksPositiveX(true);
        fixed = fixed && map.courtToScreen(map.computeGeom(layout), location) == original;
    }
    return {"U-06", "changing attack direction preserves the selected court view", fixed, "full, left and right court"};
}

TestResult testU07(const SyntheticScene& scene) {
    MinimapView map;
    map.setup(scene.spec(), true);
    const Layout layout = computeLayout(1600, 900);
    const auto g = map.computeGeom(layout);
    FrameTracks players = scene.frameAt(0.0, Scenario::Normal);
    MinimapScene sc;
    sc.frame = &players;
    sc.teamBranding = makeTeamBranding("WAS", "DAL");
    sc.drawLabels = false;
    ofFbo fbo;
    fbo.allocate(1600, 900, GL_RGBA);
    const auto render = [&]() {
        fbo.begin();
        ofClear(0, 255);
        map.draw(layout, sc);
        fbo.end();
        ofPixels result;
        fbo.readToPixels(result);
        return result;
    };
    const auto same = [](const ofPixels& a, const ofPixels& b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
    };
    const auto measured = render();
    sc.aValid = sc.bValid = true;
    sc.teamA.hull = {{4.f, 4.f}, {14.f, 5.f}, {8.f, 12.f}};
    sc.teamB.hull = sc.teamA.hull;
    bool ok = same(measured, render());
    for (Track& q : players.tracks) {
        q.replayEstimated = true;
        q.onCourt = q.visible = false;
        ok = ok && map.hitTest(g, map.courtToScreen(g, q.courtM), players) == q.id;
    }
    ok = ok && same(measured, render());
    for (Track& q : players.tracks) {
        q.onCourt = q.visible = q.occluded = q.positionEstimated = true;
        q.replayEstimated = false;
    }
    ok = ok && same(measured, render());
    sc.showArea = true;
    ok = ok && !same(measured, render());
    sc.showArea = false;
    players.timeSec = 1.0;
    FrameTracks past = players;
    past.timeSec = 0.5;
    past.tracks.front().courtM.x -= 2.f;
    sc.selectedTrackId = players.tracks.front().id;
    const auto focused = render();
    map.ingest(past, past.timeSec, 10);
    map.ingest(players, players.timeSec, 10);
    ok = ok && !same(focused, render());
    sc.selectedTrackId = -1;
    ok = ok && same(measured, render());
    sc.selectedTrackId = players.tracks.front().id;
    map.ingest(players, players.timeSec, 12);
    ok = ok && same(focused, render());
    sc.selectedTrackId = -1;
    players.tracks.clear();
    ok = ok && !same(measured, render());
    return {"U-07", "short misses retain the exact marker pixels and remain selectable", ok,
            "WAS and DAL, observed / bridged / occluded, isolated trail / area, camera-cut reset"};
}

TestResult testU08(const SyntheticScene& scene) {
    TestResult r{"U-08", "MinimapView::ingest is idempotent on same-timestamp re-ingest", true, ""};
    if (!scene.ready()) {
        r.pass   = false;
        r.detail = "synthetic scene not ready (court spec not loaded)";
        return r;
    }

    MinimapView map;
    map.setup(scene.spec(), true);

    constexpr int kSeg = 7;
    constexpr double kDt = 1.0 / 30.0;
    for (int k = 0; k < 6; ++k) {
        const double t = 10.0 + static_cast<double>(k) * kDt;
        FrameTracks f = scene.frameAt(t, Scenario::Normal);
        f.ball = ReplayBall{{14.f + 0.1f * static_cast<float>(k), 7.5f}, false};
        map.ingest(f, t, kSeg);
    }

    const double t6 = 10.0 + 6.0 * kDt;
    FrameTracks f6 = scene.frameAt(t6, Scenario::Normal);
    f6.ball = ReplayBall{{14.6f, 7.5f}, false};
    const int droppedId = f6.tracks.front().selectionId();
    f6.tracks.erase(f6.tracks.begin());

    Track newcomer;
    newcomer.id         = 999;
    newcomer.team       = Team::A;
    newcomer.courtM     = {5.f, 5.f};
    newcomer.onCourt    = true;
    newcomer.visible    = true;
    newcomer.confidence = 0.90f;
    f6.tracks.push_back(newcomer);

    map.ingest(f6, t6, kSeg);
    const Team offSeed = map.resolveGuardOffense(Team::A, Team::A, t6, true);
    const Team offHold = map.resolveGuardOffense(Team::Unknown, Team::B, t6, true);

    FrameTracks before = f6;
    map.applyDisplayPositions(before);

    // Re-ingest the exact same frame/timestamp/segment (e.g., paused refresh or export freeze).
    map.ingest(f6, t6, kSeg);
    const Team offAfter = map.resolveGuardOffense(Team::Unknown, Team::B, t6, true);

    FrameTracks after = f6;
    map.applyDisplayPositions(after);

    std::ostringstream os;
    auto hasId = [](const FrameTracks& ft, int sid) {
        for (const Track& tr : ft.tracks) {
            if (tr.selectionId() == sid) return true;
        }
        return false;
    };

    if (offSeed != Team::A || offHold != Team::A || offAfter != Team::A) {
        r.pass = false;
        os << "stickyOffenseTeam_ reset on dt==0; ";
    }
    if (!before.ball || !after.ball || glm::distance(before.ball->courtM, after.ball->courtM) > 1e-5f) {
        r.pass = false;
        os << "ballState_ lost or shifted on dt==0; ";
    }
    if (before.tracks.size() != 10 || after.tracks.size() != before.tracks.size()) {
        r.pass = false;
        os << "track count changed across dt==0 (" << before.tracks.size() << " -> " << after.tracks.size() << "); ";
    }
    if (!hasId(after, droppedId) || hasId(after, 999) || map.isHullEligible(999)) {
        r.pass = false;
        os << "Death-Grace / warmup state reset on dt==0; ";
    }
    if (r.pass) {
        for (std::size_t i = 0; i < before.tracks.size(); ++i) {
            if (before.tracks[i].selectionId() != after.tracks[i].selectionId() ||
                glm::distance(before.tracks[i].courtM, after.tracks[i].courtM) > 1e-5f) {
                r.pass = false;
                os << "displayMarkers_ perturbed on dt==0 at index " << i << "; ";
                break;
            }
        }
    }

    // Counter-check: switching segments at the same timestamp must still reset shot state.
    map.ingest(f6, t6, kSeg + 1);
    FrameTracks afterSegCut = f6;
    map.applyDisplayPositions(afterSegCut);
    if (hasId(afterSegCut, droppedId) || !hasId(afterSegCut, 999)) {
        r.pass = false;
        os << "segment change failed to reset temporal state; ";
    }

    if (r.pass) {
        os << "10 confirmed/grace markers + ball + sticky offense preserved across dt==0; segment cut resets cleanly";
    }
    r.detail = os.str();
    return r;
}

TestResult testU09(const SyntheticScene& scene) {
    TestResult r{"U-09", "MinimapScene::attackHalf separates arrow direction from drawHull attacksPositiveX", true, ""};
    if (!scene.ready()) {
        r.pass   = false;
        r.detail = "synthetic scene not ready (court spec not loaded)";
        return r;
    }

    MinimapScene defaultScene;
    MinimapView  map;
    map.setup(scene.spec(), true);

    std::ostringstream os;
    if (defaultScene.attackHalf != -2) {
        r.pass = false;
        os << "default attackHalf=" << defaultScene.attackHalf << " want -2; ";
    }
    if (map.resolveAttackDirection(-2) != 1 ||
        map.resolveAttackDirection(-1) != 0 ||
        map.resolveAttackDirection(0) != -1 ||
        map.resolveAttackDirection(1) != 1) {
        r.pass = false;
        os << "attackPositiveX=true mapping mismatch; ";
    }

    map.setAttacksPositiveX(false);
    if (map.attacksPositiveX() != false ||
        map.resolveAttackDirection(-2) != -1 ||
        map.resolveAttackDirection(-1) != 0 ||
        map.resolveAttackDirection(0) != -1 ||
        map.resolveAttackDirection(1) != 1) {
        r.pass = false;
        os << "attackPositiveX=false mapping mismatch; ";
    }

    if (r.pass) {
        os << "attackHalf {-2,-1,0,1} -> {legacy,omit,left,right} while attacksPositiveX_ stays decoupled";
    }
    r.detail = os.str();
    return r;
}

TestResult testU10(const SyntheticScene& scene) {
    TestResult r{"U-10", "Batch 3 UI & geometry guards (dashedLine, CourtSpec/CourtModel, MetricEngine, hitTest, HUD)",
                 true, ""};
    if (!scene.ready()) {
        r.pass   = false;
        r.detail = "synthetic scene not ready (court spec not loaded)";
        return r;
    }

    std::ostringstream os;
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();

    // 1) DrawUtil::dashedLine guards against zero/negative/NaN dash & gap without GL calls or hanging
    {
        const ofRectangle clip(0.f, 0.f, 100.f, 100.f);
        draw::dashedLine({0.f, 0.f}, {50.f, 0.f}, 0.f, 0.f, clip, 1.f);
        draw::dashedLine({0.f, 0.f}, {50.f, 0.f}, -2.f, 2.f, clip, 1.f);
        draw::dashedLine({0.f, 0.f}, {50.f, 0.f}, 2.f, -2.f, clip, 1.f);
        draw::dashedLine({0.f, 0.f}, {50.f, 0.f}, kNaN, 2.f, clip, 1.f);
        draw::dashedLine({0.f, 0.f}, {50.f, 0.f}, 2.f, kNaN, clip, 1.f);
        draw::dashedLine({0.f, 0.f}, {kInf, 0.f}, 4.f, 3.f, clip, 1.f);
    }

    // 2) CourtSpec::validationError rejects +Inf and NaN dimensions (P2-8)
    {
        CourtSpec infSpec = scene.spec();
        infSpec.length = kInf;
        if (infSpec.validationError().empty() || infSpec.isUsable()) {
            r.pass = false;
            os << "CourtSpec accepted +Inf length; ";
        }
        CourtSpec nanSpec = scene.spec();
        nanSpec.width = kNaN;
        if (nanSpec.validationError().empty() || nanSpec.isUsable()) {
            r.pass = false;
            os << "CourtSpec accepted NaN width; ";
        }
    }

    // 3) CourtModel singular matrix rejection (P2-13) and behind-camera w <= 0 rejection (P2-8)
    {
        CourtModel cm;
        cm.setSpec(scene.spec());
        const double singularH[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0};
        if (cm.setCourtToImage(singularH) || cm.isCalibrated()) {
            r.pass = false;
            os << "CourtModel::setCourtToImage accepted singular matrix; ";
        }

        const float L = scene.spec().length;
        const float W = scene.spec().width;
        const std::vector<CourtPoint> pts = {
            {{200.f, 800.f}, {0.f, 0.f}},
            {{1400.f, 800.f}, {L, 0.f}},
            {{1100.f, 300.f}, {L, W}},
            {{500.f, 300.f}, {0.f, W}},
        };
        if (!cm.setControlPoints(pts) || !cm.isCalibrated()) {
            r.pass = false;
            os << "CourtModel::setControlPoints failed on perspective quad; ";
        } else {
            const glm::vec2 centerPx = cm.courtToImage({L * 0.5f, W * 0.5f});
            const glm::vec2 centerBack = cm.imageToCourt(centerPx);
            if (!std::isfinite(centerBack.x) || !std::isfinite(centerBack.y) ||
                std::fabs(centerBack.x - L * 0.5f) > 0.05f || std::fabs(centerBack.y - W * 0.5f) > 0.05f) {
                r.pass = false;
                os << "CourtModel center round-trip failed; ";
            }
            // Perspective quad horizon is at y = -200 px; y = -500 px is behind the camera plane (w <= 0).
            const glm::vec2 behind = cm.imageToCourt({800.f, -500.f});
            if (std::isfinite(behind.x) || std::isfinite(behind.y)) {
                r.pass = false;
                os << "CourtModel::imageToCourt accepted behind-camera point (w <= 0); ";
            }
        }
    }

    // 4) MetricEngine::team rejects CourtSpec with +Inf (P2-14)
    {
        CourtSpec infSpec = scene.spec();
        infSpec.length = kInf;
        MetricEngine eng(infSpec);
        const FrameTracks ft = scene.frameAt(1.0, Scenario::Normal);
        const TeamMetrics tm = eng.team(ft, Team::A, true);
        if (tm.valid) {
            r.pass = false;
            os << "MetricEngine::team accepted +Inf CourtSpec; ";
        }
    }

    // 5) MinimapView::hitTest matches resolvePlayerBoardGeom clamping (P2-6) & videoHudRect scales (P2-5)
    {
        MinimapView mv;
        mv.setup(scene.spec(), true);
        const Layout L1 = computeLayout(1600.f, 900.f);
        const Layout L2 = computeLayout(1280.f, 720.f);
        const auto   g  = mv.computeGeom(L1);

        FrameTracks ft;
        ft.frameIndex = 0;
        ft.timeSec    = 0.0;

        Track outLeft;
        outLeft.id      = 42;
        outLeft.team    = Team::A;
        outLeft.onCourt = true;
        outLeft.visible = true;
        outLeft.courtM  = {-0.35f, scene.spec().width * 0.5f};
        ft.tracks.push_back(outLeft);

        Track bad;
        bad.id      = 43;
        bad.team    = Team::B;
        bad.onCourt = true;
        bad.visible = true;
        bad.courtM  = {kNaN, 5.f};
        ft.tracks.push_back(bad);

        const glm::vec2 clampedScreen = mv.courtToScreen(g, {0.f, scene.spec().width * 0.5f});
        if (mv.hitTest(g, clampedScreen, ft) != 42) {
            r.pass = false;
            os << "MinimapView::hitTest missed clamped border track; ";
        }

        for (bool expanded : {false, true}) {
            const ofRectangle lb1 = videoLetterboxRect(L1);
            const ofRectangle lb2 = videoLetterboxRect(L2);
            const ofRectangle h1  = videoHudRect(L1, expanded);
            const ofRectangle h2  = videoHudRect(L2, expanded);
            if (!approxEq(h2.x - lb2.x, (h1.x - lb1.x) * L2.sx, 0.25f) ||
                !approxEq(h2.y - lb2.y, (h1.y - lb1.y) * L2.sy, 0.25f) ||
                !approxEq(h2.width, h1.width * L2.sx, 0.25f) ||
                !approxEq(h2.height, h1.height * L2.sy, 0.25f)) {
                r.pass = false;
                os << "videoHudRect(expanded=" << (expanded ? 1 : 0) << ") did not scale proportionally; ";
            }
        }
    }

    if (r.pass) {
        os << "dashedLine guards, CourtSpec/CourtModel +Inf/NaN/w<=0, MetricEngine +Inf, Minimap clamping, HUD scaling verified";
    }
    r.detail = os.str();
    return r;
}

TestResult testU11() {
    TestResult r{"U-11", "Top-bar clip switcher pill, dropdown menu & import cached-match layout/hitTest", true, ""};
    std::ostringstream os;

    ShellState st;
    st.fileName  = "WAS vs DAL (18m)";
    st.clipCount = 3;
    st.clipIndex = 0;
    st.clipMenu  = {
        {"2025-01-27-was-vs-dal_18m", "WAS vs DAL (18m)", "18:00 FULL", true},
        {"nba_20241212_q02_wide01", "HOME vs AWAY (nba_20241212_q02_wide01)", "01:00 CLIP", true},
        {"wasdal_seg", "wasdal_seg", "01:00 DEMO", false},
    };

    const std::array<std::pair<float, float>, 2> sizes = {{{1600.f, 900.f}, {1280.f, 720.f}}};
    for (const auto& sz : sizes) {
        const Layout L = computeLayout(sz.first, sz.second);
        const ofRectangle pillR = topBarClipPillRect(L, st);
        const ofRectangle impR  = topBarImportRect(L, st);
        const ofRectangle helpR = topBarHelpRect(L);

        if (pillR.width <= 40.f || pillR.x < L.topBar.x || pillR.getRight() > impR.x ||
            impR.getRight() > helpR.x || pillR.y < L.topBar.y || pillR.getBottom() > L.topBar.getBottom()) {
            r.pass = false;
            os << "topBar pill/import/help overlap at " << static_cast<int>(sz.first) << "x" << static_cast<int>(sz.second) << "; ";
        }

        st.clipMenuOpen = false;
        if (hitTestClipMenu(L, st, {pillR.x + 10.f, L.topBar.getBottom() + 20.f}) != -2) {
            r.pass = false;
            os << "closed clip menu did not return -2; ";
        }

        st.clipMenuOpen = true;
        const ofRectangle menuR = clipMenuRect(L, st);
        if (menuR.width < 200.f || menuR.height < 100.f ||
            menuR.x < 0.f || menuR.getRight() > sz.first ||
            menuR.y < L.topBar.getBottom() || menuR.getBottom() > sz.second) {
            r.pass = false;
            os << "clipMenuRect out of bounds at " << static_cast<int>(sz.first) << "x" << static_cast<int>(sz.second) << "; ";
        }
        const int n = static_cast<int>(st.clipMenu.size());
        float prevBot = menuR.y;
        for (int i = 0; i <= n; ++i) {
            const ofRectangle rr = clipMenuRowRect(L, st, i);
            if (rr.width <= 1.f || rr.height <= 1.f || rr.y < prevBot - 0.5f ||
                rr.x < menuR.x || rr.getRight() > menuR.getRight() || rr.getBottom() > menuR.getBottom()) {
                r.pass = false;
                os << "clipMenuRowRect(" << i << ") invalid; ";
            }
            const int got = hitTestClipMenu(L, st, {rr.x + rr.width * 0.5f, rr.y + rr.height * 0.5f});
            if (got != i) {
                r.pass = false;
                os << "hitTestClipMenu row " << i << " got " << got << "; ";
            }
            prevBot = rr.getBottom();
        }
        if (hitTestClipMenu(L, st, {menuR.getRight() + 20.f, menuR.y + 10.f}) != -1) {
            r.pass = false;
            os << "outside clip menu click did not return -1; ";
        }

        // Import modal OpenCached button hitTest (present when matched, absent when unmatched)
        st.importModalOpen        = true;
        st.importMatchedClipId    = "2025-01-27-was-vs-dal_18m";
        st.importMatchedClipTitle = "WAS vs DAL (18m)";
        const ofRectangle mR = importModalRect(L);
        const float footY = mR.getBottom() - 29.f * L.sy;
        const float cachedX = mR.getRight() - 24.f * L.sx - 136.f * L.sx - 10.f * L.sx - 64.f * L.sx;
        if (hitTestImportModal(L, st, {cachedX, footY}) != ImportModalHit::OpenCached) {
            r.pass = false;
            os << "import modal OpenCached button missed hitTest; ";
        }
        st.importMatchedClipId.clear();
        st.importMatchedClipTitle.clear();
        if (hitTestImportModal(L, st, {cachedX, footY}) == ImportModalHit::OpenCached) {
            r.pass = false;
            os << "import modal hit OpenCached when unmatched; ";
        }
    }

    if (r.pass) {
        os << "1600x900 & 1280x720 pill/menu bounds, 4/4 menu row hitTests, outside=-1, closed=-2, Import OpenCached verified";
    }
    r.detail = os.str();
    return r;
}

TestResult testU12(const SyntheticScene& scene) {
    TestResult r{"U-12", "MinimapView CarrierHold zero-lag lock, 0.24s carrier grace follow & dt==0 idempotency",
                 true, ""};
    if (!scene.ready()) {
        r.pass   = false;
        r.detail = "synthetic scene not ready (court spec not loaded)";
        return r;
    }

    std::ostringstream os;
    MinimapView map;
    map.setup(scene.spec(), true);

    auto makeTwoPlayerFrame = [](int frameIdx, double t, const glm::vec2& carrierM,
                                 const glm::vec2& otherM, const std::optional<ReplayBall>& ball) {
        FrameTracks f;
        f.frameIndex = frameIdx;
        f.timeSec    = t;

        Track carrier;
        carrier.id           = 101;
        carrier.team         = Team::A;
        carrier.jerseyNumber = "13";
        carrier.courtM       = carrierM;
        carrier.onCourt      = true;
        carrier.visible      = true;
        carrier.confidence   = 0.95f;
        f.tracks.push_back(carrier);

        Track other;
        other.id           = 201;
        other.team         = Team::B;
        other.jerseyNumber = "7";
        other.courtM       = otherM;
        other.onCourt      = true;
        other.visible      = true;
        other.confidence   = 0.95f;
        f.tracks.push_back(other);

        f.ball = ball;
        return f;
    };

    auto findTrackPos = [](const FrameTracks& ft, int sid, glm::vec2& outPos) -> bool {
        for (const Track& tr : ft.tracks) {
            if (tr.selectionId() == sid) {
                outPos = tr.courtM;
                return true;
            }
        }
        return false;
    };

    const int carrierSid = jerseySelectionId(Team::A, "13");
    const glm::vec2 farPlayerM(22.0f, 11.0f);

    // (a) BallSource::CarrierHold locks with zero lag onto the carrier's smoothed display marker
    // and follows What-If drag overrides cleanly.
    constexpr int kSegA = 1;
    constexpr double kDtA = 1.0 / 30.0;
    for (int k = 0; k < 6; ++k) {
        const double t = 5.0 + static_cast<double>(k) * kDtA;
        const glm::vec2 cPos(10.0f + 0.10f * static_cast<float>(k), 7.5f);
        ReplayBall b;
        b.courtM = cPos + glm::vec2(0.35f, 0.10f);
        b.interpolated = false;
        b.source = BallSource::Measured;
        const FrameTracks f = makeTwoPlayerFrame(k, t, cPos, farPlayerM, b);
        map.ingest(f, t, kSegA);
    }

    FrameTracks holdFrame7;
    glm::vec2 carrierDisp7{0.f, 0.f};
    const double t7 = 5.0 + 7.0 * kDtA;
    for (int k = 6; k <= 7; ++k) {
        const double t = 5.0 + static_cast<double>(k) * kDtA;
        const glm::vec2 cPos(10.0f + 0.10f * static_cast<float>(k), 7.5f);
        ReplayBall holdBall;
        holdBall.courtM             = cPos + glm::vec2(1.40f, -0.90f); // Deliberately offset from carrier
        holdBall.interpolated       = true;
        holdBall.source             = BallSource::CarrierHold;
        holdBall.carrierSelectionId = carrierSid;
        const FrameTracks f = makeTwoPlayerFrame(k, t, cPos, farPlayerM, holdBall);
        map.ingest(f, t, kSegA);
        if (k == 7) {
            holdFrame7 = f;
        }
    }

    FrameTracks dispHold = holdFrame7;
    map.applyDisplayPositions(dispHold);
    if (!findTrackPos(dispHold, carrierSid, carrierDisp7)) {
        r.pass = false;
        os << "carrier track missing after applyDisplayPositions; ";
    } else {
        if (!map.hasDisplayBall() ||
            map.displayBallSource() != BallSource::CarrierHold ||
            map.displayBallCarrierId() != carrierSid ||
            !dispHold.ball ||
            dispHold.ball->source != BallSource::CarrierHold ||
            dispHold.ball->carrierSelectionId != carrierSid) {
            r.pass = false;
            os << "CarrierHold metadata not preserved; ";
        } else if (glm::distance(dispHold.ball->courtM, carrierDisp7) > 1e-5f ||
                   glm::distance(map.displayBallCourtM(), carrierDisp7) > 1e-5f) {
            r.pass = false;
            os << "CarrierHold did not zero-lag lock to carrier display marker; ";
        }

        // Verify What-If override sync for CarrierHold display resolution
        const Layout L = computeLayout(1600.f, 900.f);
        const auto   g = map.computeGeom(L);
        const glm::vec2 draggedPos(18.0f, 4.0f);
        std::vector<WhatIfOverride> ovs = {{carrierSid, carrierDisp7, draggedPos}};
        MinimapScene sc;
        sc.frame           = &dispHold;
        sc.realReplay      = true;
        sc.whatIfOverrides = &ovs;
        glm::vec2 resolvedM{0.f, 0.f};
        BallSource resolvedSrc = BallSource::Measured;
        if (!map.resolveBallCourtM(g, sc, resolvedM, &resolvedSrc) ||
            resolvedSrc != BallSource::CarrierHold ||
            glm::distance(resolvedM, draggedPos) > 1e-4f) {
            r.pass = false;
            os << "CarrierHold did not follow What-If override position; ";
        }
    }

    // (c1) dt == 0 repeated ingest during CarrierHold is 100% idempotent
    const glm::vec2 holdBallBefore = map.displayBallCourtM();
    map.ingest(holdFrame7, t7, kSegA);
    map.ingest(holdFrame7, t7, kSegA);
    if (!map.hasDisplayBall() ||
        map.displayBallSource() != BallSource::CarrierHold ||
        map.displayBallCarrierId() != carrierSid ||
        glm::distance(map.displayBallCourtM(), holdBallBefore) > 1e-5f) {
        r.pass = false;
        os << "CarrierHold perturbed on dt==0 re-ingest; ";
    }

    // (b) Grace hold stays alive at 0.20s (< 0.24s), follows moving carrier rather than freezing,
    // stays idempotent across dt == 0 re-ingest, and expires cleanly past 0.25s.
    constexpr int kSegB = 2;
    constexpr double kDtB = 0.05;
    FrameTracks lastMeasFrame;
    for (int k = 0; k <= 4; ++k) {
        const double t = 20.0 + static_cast<double>(k) * kDtB;
        const glm::vec2 cPos(12.0f + 0.10f * static_cast<float>(k), 7.5f);
        ReplayBall b;
        b.courtM       = cPos + glm::vec2(0.30f, -0.15f);
        b.interpolated = false;
        b.source       = BallSource::Measured;
        const FrameTracks f = makeTwoPlayerFrame(100 + k, t, cPos, farPlayerM, b);
        map.ingest(f, t, kSegB);
        if (k == 4) lastMeasFrame = f;
    }

    FrameTracks dispMeas = lastMeasFrame;
    map.applyDisplayPositions(dispMeas);
    glm::vec2 carrierAtMeas{0.f, 0.f};
    if (!dispMeas.ball || !findTrackPos(dispMeas, carrierSid, carrierAtMeas)) {
        r.pass = false;
        os << "measured warmup frame missing ball or carrier; ";
    } else {
        const glm::vec2 ballAtMeas = dispMeas.ball->courtM;
        const glm::vec2 expectedOffset = ballAtMeas - carrierAtMeas;

        FrameTracks graceFrame020;
        const double tGrace020 = 20.20 + 4.0 * kDtB;
        for (int m = 1; m <= 4; ++m) {
            const double t = 20.20 + static_cast<double>(m) * kDtB;
            const glm::vec2 cPos(12.40f + 0.15f * static_cast<float>(m), 7.5f);
            const FrameTracks f = makeTwoPlayerFrame(104 + m, t, cPos, farPlayerM, std::nullopt);
            map.ingest(f, t, kSegB);
            if (m == 4) graceFrame020 = f;
        }

        FrameTracks dispGrace020 = graceFrame020;
        map.applyDisplayPositions(dispGrace020);
        glm::vec2 carrierAtGrace020{0.f, 0.f};
        if (!map.hasDisplayBall() || !dispGrace020.ball ||
            !findTrackPos(dispGrace020, carrierSid, carrierAtGrace020)) {
            r.pass = false;
            os << "grace hold expired early at 0.20s (< 0.24s); ";
        } else {
            const glm::vec2 ballAtGrace020 = dispGrace020.ball->courtM;
            if (!dispGrace020.ball->interpolated ||
                dispGrace020.ball->source != BallSource::Interpolated) {
                r.pass = false;
                os << "grace hold did not report Interpolated provenance; ";
            }
            if (ballAtGrace020.x <= ballAtMeas.x + 0.25f) {
                r.pass = false;
                os << "grace hold froze instead of following carrier (" << ballAtMeas.x << " -> "
                   << ballAtGrace020.x << "); ";
            }
            if (glm::distance(ballAtGrace020 - carrierAtGrace020, expectedOffset) > 1e-4f) {
                r.pass = false;
                os << "grace hold carrier offset drifted; ";
            }

            // (c2) dt == 0 repeated ingest during grace hold must not advance grace timer
            for (int rep = 0; rep < 3; ++rep) {
                map.ingest(graceFrame020, tGrace020, kSegB);
            }
            if (!map.hasDisplayBall() ||
                glm::distance(map.displayBallCourtM(), ballAtGrace020) > 1e-5f) {
                r.pass = false;
                os << "grace hold timer advanced or shifted on dt==0 re-ingest; ";
            }
        }

        // Advance past 0.25s (> 0.24s grace limit): ball must expire cleanly
        const double tExpired = 20.20 + 5.0 * kDtB;
        const FrameTracks fExpired = makeTwoPlayerFrame(109, tExpired, {13.15f, 7.5f}, farPlayerM, std::nullopt);
        map.ingest(fExpired, tExpired, kSegB);
        FrameTracks dispExpired = fExpired;
        map.applyDisplayPositions(dispExpired);
        if (map.hasDisplayBall() || dispExpired.ball.has_value()) {
            r.pass = false;
            os << "grace hold failed to expire at 0.25s (> 0.24s); ";
        }
    }

    if (r.pass) {
        os << "CarrierHold zero-lag lock + What-If sync, 0.20s moving carrier grace, 0.25s expiry & dt==0 idempotency verified";
    }
    r.detail = os.str();
    return r;
}

TestResult testU13() {
    TestResult r{"U-13", "makeTeamBranding 30-team & #000000 dark-floor luminance + Lab contrast guardrails", true, ""};
    std::ostringstream os;

    auto srgbLin = [](unsigned char ch) {
        const float v = static_cast<float>(ch) / 255.f;
        return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    auto relLum = [&](const ofColor& c) {
        return 0.2126f * srgbLin(c.r) + 0.7152f * srgbLin(c.g) + 0.0722f * srgbLin(c.b);
    };
    auto floorCr = [&](const ofColor& c) {
        const float l1 = relLum(c);
        const float l2 = relLum(pal().courtFloor);
        return (std::max(l1, l2) + 0.05f) / (std::min(l1, l2) + 0.05f);
    };
    auto labDE = [&](const ofColor& a, const ofColor& b) {
        auto toLab = [&](const ofColor& c, float& L, float& aa, float& bb) {
            const float rr = srgbLin(c.r), gg = srgbLin(c.g), bl = srgbLin(c.b);
            const float x = (0.4124564f * rr + 0.3575761f * gg + 0.1804375f * bl) / 0.95047f;
            const float y = (0.2126729f * rr + 0.7151522f * gg + 0.0721750f * bl);
            const float z = (0.0193339f * rr + 0.1191920f * gg + 0.9503041f * bl) / 1.08883f;
            auto f = [](float u) { return (u > 0.008856f) ? std::cbrt(u) : (7.787f * u + 16.f / 116.f); };
            L  = 116.f * f(y) - 16.f;
            aa = 500.f * (f(x) - f(y));
            bb = 200.f * (f(y) - f(z));
        };
        float L1 = 0.f, a1 = 0.f, b1 = 0.f, L2 = 0.f, a2 = 0.f, b2 = 0.f;
        toLab(a, L1, a1, b1);
        toLab(b, L2, a2, b2);
        return std::sqrt((L1 - L2) * (L1 - L2) + (a1 - a2) * (a1 - a2) + (b1 - b2) * (b1 - b2));
    };

    static const std::array<const char*, 30> kCodes = {
        "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
        "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
        "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS"
    };

    float minFloorCr = 1e9f;
    float minPairDE  = 1e9f;
    int   pairsChecked = 0;
    for (std::size_t i = 0; i < kCodes.size(); ++i) {
        for (std::size_t j = i + 1; j < kCodes.size(); ++j) {
            const TeamBranding tb = makeTeamBranding(kCodes[i], kCodes[j]);
            const ofColor ca = teamColor(Team::A, tb);
            const ofColor cb = teamColor(Team::B, tb);
            const float crA = floorCr(ca);
            const float crB = floorCr(cb);
            const float dE  = labDE(ca, cb);
            minFloorCr = std::min(minFloorCr, std::min(crA, crB));
            minPairDE  = std::min(minPairDE, dE);
            ++pairsChecked;
            if (crA < 2.5f || crB < 2.5f || dE < 32.0f) {
                r.pass = false;
                os << kCodes[i] << "/" << kCodes[j] << " cr=(" << crA << "," << crB << ") dE=" << dE << "; ";
            }
        }
    }

    // Explicit black (#000000 via kExplicitBlackHex sentinel) and same-color hex collision checks
    const TeamBranding blackCustom = makeTeamBranding("HOME", "AWAY", kExplicitBlackHex, kExplicitBlackHex);
    const ofColor bcA = teamColor(Team::A, blackCustom);
    const ofColor bcB = teamColor(Team::B, blackCustom);
    if (floorCr(bcA) < 2.5f || floorCr(bcB) < 2.5f || labDE(bcA, bcB) < 32.0f) {
        r.pass = false;
        os << "black custom failed cr/dE; ";
    }

    const TeamBranding bknSasBlack = makeTeamBranding("BKN", "SAS", kExplicitBlackHex, kExplicitBlackHex);
    if (floorCr(teamColor(Team::A, bknSasBlack)) < 2.5f ||
        floorCr(teamColor(Team::B, bknSasBlack)) < 2.5f ||
        labDE(teamColor(Team::A, bknSasBlack), teamColor(Team::B, bknSasBlack)) < 32.0f) {
        r.pass = false;
        os << "BKN/SAS explicit black failed cr/dE; ";
    }

    // Only Team B explicit hex colliding with default Team A must shift defaulted Team A, not overwrite Team B.
    const TeamBranding onlyBCollide = makeTeamBranding("HOME", "AWAY", 0u, 0x4C7FE8u);
    if (teamColor(Team::B, onlyBCollide) != ofColor::fromHex(0x4C7FE8) ||
        teamColor(Team::A, onlyBCollide) != pal().teamB) {
        r.pass = false;
        os << "only-B collision overwrote explicit Team B; ";
    }

    // Baseline non-regression: distinct pairs keep exact original RGB
    const TeamBranding wasDal = makeTeamBranding("WAS", "DAL");
    const TeamBranding lalBos = makeTeamBranding("LAL", "BOS");
    const TeamBranding cust   = makeTeamBranding("HOME", "AWAY", 0xAA3344u, 0x2277CCu);
    if (teamColor(Team::A, wasDal) != ofColor::fromHex(0xE31837) ||
        teamColor(Team::B, wasDal) != ofColor::fromHex(0x0064B1) ||
        teamColor(Team::A, lalBos) != ofColor::fromHex(0xFDB927) ||
        teamColor(Team::B, lalBos) != ofColor::fromHex(0x008348) ||
        teamColor(Team::A, cust)   != ofColor::fromHex(0xAA3344) ||
        teamColor(Team::B, cust)   != ofColor::fromHex(0x2277CC)) {
        r.pass = false;
        os << "baseline distinct colors shifted unexpectedly; ";
    }

    if (r.pass) {
        os << std::fixed << std::setprecision(2)
           << pairsChecked << "/435 NBA pairs + #000000 guards ok (minFloorCR=" << minFloorCr
           << ", minDeltaE=" << minPairDE << "); WAS/DAL, LAL/BOS, custom exact";
    }
    r.detail = os.str();
    return r;
}

TestResult testU14() {
    TestResult r{"U-14", "Shell OT1/OT2 period pill widths & 6-digit frame margin at 1600x900 and 1280x720", true, ""};
    std::ostringstream os;

    ShellState st;
    st.realClip     = true;
    st.durationSec  = 7200.0;
    st.fps          = 60.f;
    st.currentFrame = 399999;
    st.totalFrames  = 400000;
    st.viewStartSec = 0.0;
    st.viewEndSec   = 7200.0;
    st.quarters     = {
        {"Q1",  0.0,    1200.0, true},
        {"Q2",  1200.0, 2400.0, true},
        {"Q3",  2400.0, 3600.0, true},
        {"Q4",  3600.0, 4800.0, true},
        {"OT1", 4800.0, 6000.0, true},
        {"OT2", 6000.0, 7200.0, true},
    };

    const std::string maxFrameLabel = "F 399999 / 400000";
    const std::array<std::pair<float, float>, 2> sizes = {{{1600.f, 900.f}, {1280.f, 720.f}}};
    for (const auto& sz : sizes) {
        const Layout L = computeLayout(sz.first, sz.second);
        const ofRectangle allR  = timelineQuarterPillRect(L, st, -1);
        const ofRectangle q1R   = timelineQuarterPillRect(L, st, 0);
        const ofRectangle ot1R  = timelineQuarterPillRect(L, st, 4);
        const ofRectangle ot2R  = timelineQuarterPillRect(L, st, 5);
        const ofRectangle skipR = timelineSkipCutRect(L, st);
        const ofRectangle macR  = timelineMacroRect(L, st);
        const ofRectangle strR  = timelineActiveStripRect(L, st);

        // Pills must be strictly monotonic and non-overlapping
        ofRectangle prev = allR;
        for (int qi = 0; qi < static_cast<int>(st.quarters.size()); ++qi) {
            const ofRectangle qr = timelineQuarterPillRect(L, st, qi);
            if (qr.x < prev.getRight() || rectsOverlap(prev, qr) || !rectContains(L.timeline, qr)) {
                r.pass = false;
                os << "pill " << qi << " overlap/OOB at " << static_cast<int>(sz.first) << "; ";
            }
            prev = qr;
        }
        if (ot1R.width < 36.f * L.sx || ot2R.width < 36.f * L.sx || ot1R.width <= q1R.width) {
            r.pass = false;
            os << "OT pill too narrow at " << static_cast<int>(sz.first)
               << " (OT1=" << ot1R.width << ", Q1=" << q1R.width << "); ";
        }
        const float ot1TxtW = textWidth(fonts().section11, "OT1");
        if (ot1R.width < ot1TxtW + 6.f * L.sx) {
            r.pass = false;
            os << "OT1 pill narrower than label text (" << ot1R.width << " vs " << ot1TxtW << "); ";
        }
        if (rectsOverlap(ot2R, skipR) || rectsOverlap(skipR, macR) || macR.width < 200.f * L.sx) {
            r.pass = false;
            os << "OT2/SKIP/macro overlap or cramped at " << static_cast<int>(sz.first) << "; ";
        }

        // 6-digit frame counter must fit cleanly right of the strip without colliding with strip right edge
        const float frameW = textWidth(fonts().mono12, maxFrameLabel);
        const float frameLeftX = L.valueRightX - frameW;
        if (frameLeftX < strR.getRight() + 4.f) {
            r.pass = false;
            os << "6-digit frame label overlaps strip at " << static_cast<int>(sz.first)
               << " (frameLeft=" << frameLeftX << " vs stripRight=" << strR.getRight() << "); ";
        }
    }

    if (r.pass) {
        const Layout L720 = computeLayout(1280.f, 720.f);
        const float gap720 = (L720.valueRightX - textWidth(fonts().mono12, maxFrameLabel)) -
                             timelineActiveStripRect(L720, st).getRight();
        os << std::fixed << std::setprecision(1)
           << "OT1/OT2 w=" << timelineQuarterPillRect(L720, st, 4).width
           << "px @1280x720 (>= 28.8px); 6-digit gap=" << gap720 << "px; macro w="
           << timelineMacroRect(L720, st).width << "px";
    }
    r.detail = os.str();
    return r;
}

TestResult testU15(const SyntheticScene& scene) {
    TestResult r{"U-15", "ADR-0012: MinimapView::setAttacksPositiveX syncs with TacticalAnalyzer & MetricEngine", true, ""};
    if (!scene.ready()) {
        r.pass   = false;
        r.detail = "synthetic scene not ready";
        return r;
    }

    std::ostringstream os;
    MinimapView map;
    map.setup(scene.spec(), true);
    MetricEngine eng(scene.spec());

    for (bool teamAAttacksRight : {true, false}) {
        const bool metricFlagA = TacticalAnalyzer::metricEngineFlagForAttackDir(teamAAttacksRight);
        map.setAttacksPositiveX(metricFlagA);
        if (map.attacksPositiveX() != metricFlagA) {
            r.pass = false;
            os << "MinimapView::attacksPositiveX did not reflect metricFlagA=" << (metricFlagA ? 1 : 0) << "; ";
        }
        // Explicit real-mode attackHalf {-1, 0, 1} must remain decoupled from attacksPositiveX_
        if (map.resolveAttackDirection(-1) != 0 ||
            map.resolveAttackDirection(0)  != -1 ||
            map.resolveAttackDirection(1)  != 1) {
            r.pass = false;
            os << "resolveAttackDirection coupled unexpectedly; ";
        }

        // Place Team::A and Team::B in their respective attacking halves with 1 paint player + 2 three-point shooters
        // so wrong MetricEngine direction flags measurably break paintCount, threeCount, and hull unrotation.
        const CourtSpec& sp = scene.spec();
        const float paintOffX = 0.5f * sp.paintDepth;
        const float threeOffX = sp.rimToBaseline + sp.threeRadius + 1.5f;
        const float midY      = 0.5f * sp.width;
        const float wingOffY  = std::min(0.4f * sp.width, 3.5f);

        FrameTracks ft;
        ft.frameIndex = teamAAttacksRight ? 10 : 900;
        auto mkTr = [](int id, Team tm, float x, float y) {
            Track tr;
            tr.id = id; tr.team = tm; tr.courtM = {x, y};
            tr.onCourt = true; tr.visible = true; tr.confidence = 0.9f;
            return tr;
        };
        const float aPaintX = teamAAttacksRight ? (sp.length - paintOffX) : paintOffX;
        const float aThreeX = teamAAttacksRight ? (sp.length - threeOffX) : threeOffX;
        const float bPaintX = teamAAttacksRight ? paintOffX : (sp.length - paintOffX);
        const float bThreeX = teamAAttacksRight ? threeOffX : (sp.length - threeOffX);
        ft.tracks = {
            mkTr(1, Team::A, aPaintX, midY),
            mkTr(2, Team::A, aThreeX, midY - wingOffY),
            mkTr(3, Team::A, aThreeX, midY + wingOffY),
            mkTr(4, Team::B, bPaintX, midY),
            mkTr(5, Team::B, bThreeX, midY - wingOffY),
            mkTr(6, Team::B, bThreeX, midY + wingOffY),
        };
        const TeamMetrics tmA      = eng.team(ft, Team::A, map.attacksPositiveX());
        const TeamMetrics tmB      = eng.team(ft, Team::B, !map.attacksPositiveX());
        const TeamMetrics tmAWrong = eng.team(ft, Team::A, !map.attacksPositiveX());
        const TeamMetrics tmBWrong = eng.team(ft, Team::B, map.attacksPositiveX());
        if (!tmA.valid || tmA.paintCount != 1 || tmA.threeCount != 2 ||
            !tmB.valid || tmB.paintCount != 1 || tmB.threeCount != 2) {
            r.pass = false;
            os << "synced paint/three mismatch for aPos=" << (teamAAttacksRight ? 1 : 0)
               << " A=(" << tmA.paintCount << "," << tmA.threeCount << ")"
               << " B=(" << tmB.paintCount << "," << tmB.threeCount << "); ";
        }
        if (tmAWrong.paintCount != 0 || tmAWrong.threeCount != 3 ||
            tmBWrong.paintCount != 0 || tmBWrong.threeCount != 3) {
            r.pass = false;
            os << "flipped-flag paint/three failed to diverge for aPos=" << (teamAAttacksRight ? 1 : 0) << "; ";
        }
        auto checkHull = [&](const std::vector<glm::vec2>& hull, bool flag, Team tm) {
            if (hull.size() < 3) return false;
            for (const glm::vec2& v : hull) {
                const glm::vec2 courtPt = flag ? v : glm::vec2(sp.length - v.x, sp.width - v.y);
                float best = 1e9f;
                for (const Track& tr : ft.tracks) {
                    if (tr.team == tm) best = std::min(best, glm::distance(courtPt, tr.courtM));
                }
                if (best > 1e-4f) return false;
            }
            return true;
        };
        if (!checkHull(tmA.hull, map.attacksPositiveX(), Team::A) ||
            !checkHull(tmB.hull, !map.attacksPositiveX(), Team::B) ||
            checkHull(tmA.hull, !map.attacksPositiveX(), Team::A) ||
            checkHull(tmB.hull, map.attacksPositiveX(), Team::B)) {
            r.pass = false;
            os << "hull unrotation check/mismatch failed for aPos=" << (teamAAttacksRight ? 1 : 0) << "; ";
        }
    }

    if (r.pass) {
        os << "MinimapView::attacksPositiveX synced with MetricEngine for H1 (+x) and H2 (-x); paint/three=1/2 vs wrong=0/3; hulls unrotate cleanly & reject !flag";
    }
    r.detail = os.str();
    return r;
}

TestResult testU16() {
    TestResult r{"U-16", "ControlDeck 4-tab layout, STATS & TunerPanel slider containment/hitTest (1600x900 & 1280x720)",
                 true, ""};
    std::ostringstream os;

    const std::array<std::pair<float, float>, 2> sizes = {{{1600.f, 900.f}, {1280.f, 720.f}}};
    const std::array<BottomPaneMode, 4> modes = {
        BottomPaneMode::Controls, BottomPaneMode::Matchup, BottomPaneMode::Metrics, BottomPaneMode::Tuner
    };
    int checked = 0;

    for (const auto& sz : sizes) {
        const Layout L = computeLayout(sz.first, sz.second);
        for (const BottomPaneMode m : modes) {
            for (bool wi : {false, true}) {
                ControlDeckState st;
                st.mode          = m;
                st.whatIfActive  = wi;
                st.tunerModified = wi;
                st.branding      = makeTeamBranding("WAS", "DAL");

                const bool includeBody = (m == BottomPaneMode::Controls);
                const auto btns = ControlDeck::buttons(L, st, includeBody);
                const std::size_t expectedCount = (m == BottomPaneMode::Controls) ? 24u
                                                : (m == BottomPaneMode::Metrics)  ? 7u : 6u;
                if (btns.size() != expectedCount) {
                    r.pass = false;
                    os << "count=" << btns.size() << " want=" << expectedCount
                       << " at " << static_cast<int>(sz.first) << " mode=" << static_cast<int>(m) << "; ";
                }

                int statsHits = 0;
                for (std::size_t i = 0; i < btns.size(); ++i) {
                    ++checked;
                    const ControlButton& b = btns[i];
                    if (!rectContains(L.metrics, b.rect)) {
                        r.pass = false;
                        os << "btn '" << b.label << "' OOB at " << static_cast<int>(sz.first) << "; ";
                    }
                    const glm::vec2 ctr(b.rect.x + b.rect.width * 0.5f, b.rect.y + b.rect.height * 0.5f);
                    if (ControlDeck::hitTest(L, st, ctr) != b.action) {
                        r.pass = false;
                        os << "hitTest mismatch for '" << b.label << "'; ";
                    }
                    for (std::size_t k = i + 1; k < btns.size(); ++k) {
                        if (rectsOverlap(b.rect, btns[k].rect)) {
                            r.pass = false;
                            os << "overlap '" << b.label << "' x '" << btns[k].label
                               << "' at " << static_cast<int>(sz.first) << "; ";
                        }
                    }
                    if (b.action == ControlAction::OpenStatsAgent) {
                        ++statsHits;
                        if (b.label != "STATS") {
                            r.pass = false;
                            os << "STATS label='" << b.label << "'; ";
                        }
                        if (fonts().loaded) {
                            const float tw = textWidth(fonts().section11, b.label);
                            if (b.rect.width < tw + 6.f * L.sx) {
                                r.pass = false;
                                os << "STATS button narrower than text (" << b.rect.width << " vs " << tw << "); ";
                            }
                        }
                    }
                }
                if (statsHits != 1) {
                    r.pass = false;
                    os << "statsHits=" << statsHits << " at mode=" << static_cast<int>(m) << "; ";
                }
            }
        }

        // Verify TunerPanel 10 slider cells + 3 Row-5 action buttons containment, non-overlap & hitTest
        const ofRectangle body = ControlDeck::bodyRect(L);
        std::vector<ofRectangle> tunerRects;
        tunerRects.reserve(static_cast<std::size_t>(TunerPanel::kParamCount) + 3u);
        for (int i = 0; i < TunerPanel::kParamCount; ++i) {
            const ofRectangle cell = TunerPanel::sliderCellRect(L, i);
            const ofRectangle tr   = TunerPanel::sliderTrackRect(L, i);
            if (!rectContains(body, cell) || !rectContains(cell, tr)) {
                r.pass = false;
                os << "tuner slider " << i << " OOB at " << static_cast<int>(sz.first) << "; ";
            }
            const glm::vec2 ctr(cell.x + cell.width * 0.5f, cell.y + cell.height * 0.5f);
            if (TunerPanel::hitTestSlider(L, ctr) != i) {
                r.pass = false;
                os << "tuner hitTestSlider mismatch " << i << "; ";
            }
            tunerRects.push_back(cell);
        }
        const auto actRects = TunerPanel::actionButtonRects(L);
        const std::array<TunerButtonId, 3> actIds = {
            TunerButtonId::ToggleGuard, TunerButtonId::CycleLegMask, TunerButtonId::ResetDefaults
        };
        for (std::size_t i = 0; i < actRects.size(); ++i) {
            if (!rectContains(body, actRects[i])) {
                r.pass = false;
                os << "tuner btn " << i << " OOB at " << static_cast<int>(sz.first) << "; ";
            }
            const glm::vec2 ctr(actRects[i].x + actRects[i].width * 0.5f, actRects[i].y + actRects[i].height * 0.5f);
            if (TunerPanel::hitTestButton(L, ctr) != actIds[i]) {
                r.pass = false;
                os << "tuner hitTestButton mismatch " << i << "; ";
            }
            tunerRects.push_back(actRects[i]);
        }
        for (std::size_t i = 0; i < tunerRects.size(); ++i) {
            for (std::size_t k = i + 1; k < tunerRects.size(); ++k) {
                if (rectsOverlap(tunerRects[i], tunerRects[k])) {
                    r.pass = false;
                    os << "tuner rect overlap " << i << " x " << k << " at " << static_cast<int>(sz.first) << "; ";
                }
            }
        }
    }

    if (r.pass) {
        os << "checked " << checked << " button configs + 26 tuner rects across 1600x900 & 1280x720 (Controls=24, Matchup/Tuner=6, Metrics=7); STATS & TunerPanel hitTest ok";
    }
    r.detail = os.str();
    return r;
}

TestResult testU17() {
    TestResult r{"U-17", "Scrollable 20-clip ClipMenu, timelineLoopRect, ClearSource & topBarToastRect (1600x900 & 1280x720)",
                 true, ""};
    std::ostringstream os;

    ShellState st;
    st.fileName  = "2025-01-27-was-vs-dal_18m.mp4";
    st.clipCount = 20;
    st.clipIndex = 0;
    st.clipMenu.reserve(20);
    for (int i = 0; i < 20; ++i) {
        st.clipMenu.push_back({
            "clip_" + std::to_string(i),
            "Game Clip " + std::to_string(i + 1) + " (WAS vs DAL)",
            "05:00 CLIP",
            true
        });
    }

    const std::array<std::pair<float, float>, 2> sizes = {{{1600.f, 900.f}, {1280.f, 720.f}}};
    for (const auto& sz : sizes) {
        const Layout L = computeLayout(sz.first, sz.second);
        const int    n = static_cast<int>(st.clipMenu.size());

        // (a) Scrollable 20-clip ClipMenu containment, pinned "+ IMPORT", and scrolled row hitTest
        st.clipMenuOpen   = true;
        st.clipMenuScroll = 0;
        const int vis = clipMenuVisibleRows(L, st);
        if (vis <= 0 || vis > ShellState::kClipMenuMaxVisible || vis >= n) {
            r.pass = false;
            os << "vis=" << vis << " unexpected at " << static_cast<int>(sz.first) << "; ";
        }
        const ofRectangle m = clipMenuRect(L, st);
        if (m.width < 200.f || m.height < 100.f ||
            m.x < 0.f || m.getRight() > sz.first ||
            m.y < L.topBar.getBottom() || m.getBottom() > sz.second - 24.f ||
            m.getBottom() > sz.second - 8.f) {
            r.pass = false;
            os << "20-clip menu OOB at " << static_cast<int>(sz.first) << "x" << static_cast<int>(sz.second)
               << " bottom=" << m.getBottom() << "; ";
        }

        const std::array<int, 3> scrollDeltas = {0, 5, 100};
        for (int delta : scrollDeltas) {
            if (delta == 0) st.clipMenuScroll = 0;
            else scrollClipMenu(st, L, delta);

            const int expectedMax = std::max(0, n - vis);
            if (st.clipMenuScroll < 0 || st.clipMenuScroll > expectedMax) {
                r.pass = false;
                os << "clipMenuScroll out of range (" << st.clipMenuScroll << "); ";
            }
            // Visible clip rows must hit their scrolled indices
            for (int slot = 0; slot < vis; ++slot) {
                const int realIdx = st.clipMenuScroll + slot;
                const ofRectangle rr = clipMenuRowRect(L, st, realIdx);
                if (rr.width <= 1.f || rr.height <= 1.f || !rectContains(m, rr)) {
                    r.pass = false;
                    os << "visible row " << realIdx << " invalid at scroll=" << st.clipMenuScroll << "; ";
                }
                const int got = hitTestClipMenu(L, st, {rr.x + rr.width * 0.5f, rr.y + rr.height * 0.5f});
                if (got != realIdx) {
                    r.pass = false;
                    os << "scrolled hitTest got " << got << " want " << realIdx << "; ";
                }
            }
            // Off-window clip rows must return empty rects
            if (st.clipMenuScroll > 0 && clipMenuRowRect(L, st, 0).width > 0.f) {
                r.pass = false;
                os << "scrolled-above row 0 still returned non-empty rect; ";
            }
            if (st.clipMenuScroll + vis < n && clipMenuRowRect(L, st, n - 1).width > 0.f) {
                r.pass = false;
                os << "scrolled-below row " << (n - 1) << " still returned non-empty rect; ";
            }
            // Pinned "+ IMPORT" row must always be visible and hittable as index n
            const ofRectangle footerR = clipMenuRowRect(L, st, n);
            if (footerR.width <= 1.f || footerR.height <= 1.f || !rectContains(m, footerR) ||
                hitTestClipMenu(L, st, {footerR.x + footerR.width * 0.5f, footerR.y + footerR.height * 0.5f}) != n) {
                r.pass = false;
                os << "pinned + IMPORT row failed at scroll=" << st.clipMenuScroll << "; ";
            }
        }

        // ensureClipMenuSelectionVisible scrolls to reveal bottom and top selections
        st.clipMenuScroll = 0;
        st.clipIndex      = 18;
        ensureClipMenuSelectionVisible(st, L);
        if (18 < st.clipMenuScroll || 18 >= st.clipMenuScroll + vis ||
            clipMenuRowRect(L, st, 18).width <= 1.f) {
            r.pass = false;
            os << "ensureClipMenuSelectionVisible(18) failed (scroll=" << st.clipMenuScroll << "); ";
        }
        st.clipIndex = 1;
        ensureClipMenuSelectionVisible(st, L);
        if (st.clipMenuScroll > 1 || clipMenuRowRect(L, st, 1).width <= 1.f) {
            r.pass = false;
            os << "ensureClipMenuSelectionVisible(1) failed (scroll=" << st.clipMenuScroll << "); ";
        }
        scrollClipMenu(st, -999);
        if (st.clipMenuScroll != 0) {
            r.pass = false;
            os << "scrollClipMenu(-999) did not clamp to 0; ";
        }
        st.clipMenuOpen = false;

        // (b) timelineLoopRect positive size, containment & zero overlap with speed and strip (short & long modes)
        for (bool longMode : {false, true}) {
            ShellState tlSt;
            tlSt.realClip    = true;
            tlSt.durationSec = longMode ? 720.0 : 45.0;
            if (longMode) {
                tlSt.quarters = {{"Q1", 0.0, 360.0, true}, {"Q2", 360.0, 720.0, true}};
            }
            const ofRectangle spR  = timelineSpeedRect(L, tlSt);
            const ofRectangle lpR  = timelineLoopRect(L, tlSt);
            const ofRectangle strR = timelineActiveStripRect(L, tlSt);
            if (lpR.width < 24.f || lpR.height < 12.f || !rectContains(L.timeline, lpR)) {
                r.pass = false;
                os << "timelineLoopRect invalid/OOB at " << static_cast<int>(sz.first) << "; ";
            }
            if (lpR.x < spR.getRight() || rectsOverlap(spR, lpR)) {
                r.pass = false;
                os << "timelineLoopRect overlaps speed at " << static_cast<int>(sz.first) << "; ";
            }
            if (strR.x < lpR.getRight() + 2.f || rectsOverlap(lpR, strR)) {
                r.pass = false;
                os << "timelineLoopRect overlaps strip at " << static_cast<int>(sz.first) << "; ";
            }
            if (!longMode) {
                const ofRectangle lpShort = timelineLoopRect(L);
                if (!approxEq(lpShort.x, lpR.x, 0.01f) || !approxEq(lpShort.y, lpR.y, 0.01f) ||
                    !approxEq(lpShort.width, lpR.width, 0.01f) || !approxEq(lpShort.height, lpR.height, 0.01f)) {
                    r.pass = false;
                    os << "timelineLoopRect(L) mismatch with short-mode overload; ";
                }
            }
        }

        // (c) ImportModalHit::ClearSource and topBarToastRect
        st.importModalOpen   = true;
        st.importSourceInput = "https://www.youtube.com/watch?v=test1234";
        const ofRectangle imR = importModalRect(L);
        const glm::vec2 clearPt(imR.getRight() - 24.f * L.sx - 6.f * L.sx - 16.f * L.sx,
                                imR.y + 89.f * L.sy);
        if (hitTestImportModal(L, st, clearPt) != ImportModalHit::ClearSource) {
            r.pass = false;
            os << "ImportModalHit::ClearSource missed when non-empty at " << static_cast<int>(sz.first) << "; ";
        }
        st.importSourceInput.clear();
        if (hitTestImportModal(L, st, clearPt) == ImportModalHit::ClearSource) {
            r.pass = false;
            os << "ImportModalHit::ClearSource triggered when empty at " << static_cast<int>(sz.first) << "; ";
        }
        st.importModalOpen = false;

        st.statusToast  = "SAVED: card_001.png";
        st.savedPngPath = "bin/data/exports/card_001.png";
        const ofRectangle toastR = topBarToastRect(L, st);
        const ofRectangle impR   = topBarImportRect(L, st);
        const ofRectangle helpR  = topBarHelpRect(L);
        if (toastR.width <= 20.f || !rectContains(L.topBar, toastR) ||
            rectsOverlap(toastR, impR) || rectsOverlap(toastR, helpR)) {
            r.pass = false;
            os << "topBarToastRect invalid/overlap at " << static_cast<int>(sz.first) << "; ";
        }
        st.statusToast.clear();
        st.savedPngPath.clear();
    }

    // Adaptive height check on short viewport (1280x420): menu must never overflow bottom - 24px
    {
        const Layout Lshort = computeLayout(1280.f, 420.f);
        st.clipMenuOpen = true;
        const ofRectangle ms = clipMenuRect(Lshort, st);
        if (ms.getBottom() > Lshort.height - 24.f) {
            r.pass = false;
            os << "short-viewport menu overflowed (" << ms.getBottom() << " > " << (Lshort.height - 24.f) << "); ";
        }
    }

    if (r.pass) {
        os << "20-clip scrollable menu (vis<=10, pinned +IMPORT, scrolled hitTest & short-screen adapt), "
           << "timelineLoopRect non-overlap, Import ClearSource & topBarToastRect verified at 1600x900 & 1280x720";
    }
    r.detail = os.str();
    return r;
}

TestResult testU18() {
    TestResult r{"U-18", "Video zoom/pan clamping, cursor invariance, zoomed hitTest & import error log UI", true, ""};
    std::ostringstream os;

    // CPU-only 16:9 image (setUseTexture(false) ensures zero GL calls during headless --selftest).
    ofImage dummyImg;
    dummyImg.setUseTexture(false);
    dummyImg.allocate(1920, 1080, OF_IMAGE_GRAYSCALE);

    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const std::array<std::pair<float, float>, 2> sizes = {{{1600.f, 900.f}, {1280.f, 720.f}}};

    for (const auto& sz : sizes) {
        const Layout      L  = computeLayout(sz.first, sz.second);
        const ofRectangle lb = videoLetterboxRect(L);

        // (a) videoContentRect clamping at 1.0x and 2.5x (zero exposed black border)
        const glm::vec2 pan1 = clampVideoPanNorm(1.0f, {0.75f, -0.60f});
        const ofRectangle r1 = videoContentRect(L, 1.0f, {0.75f, -0.60f});
        if (pan1.x != 0.f || pan1.y != 0.f ||
            !approxEq(r1.x, lb.x, 1e-4f) || !approxEq(r1.y, lb.y, 1e-4f) ||
            !approxEq(r1.width, lb.width, 1e-4f) || !approxEq(r1.height, lb.height, 1e-4f)) {
            r.pass = false;
            os << "1.0x contentRect != lb at " << static_cast<int>(sz.first) << "; ";
        }

        const std::array<glm::vec2, 5> testPans = {{
            {-5.f, -5.f}, {0.f, 0.f}, {5.f, 5.f}, {-1.f, 1.f}, {kNaN, kInf}
        }};
        for (const glm::vec2& pIn : testPans) {
            const ofRectangle cR = videoContentRect(L, 2.5f, pIn);
            if (!approxEq(cR.width, lb.width * 2.5f, 1e-2f) ||
                !approxEq(cR.height, lb.height * 2.5f, 1e-2f) ||
                cR.x > lb.x + 1e-4f || cR.getRight() < lb.getRight() - 1e-4f ||
                cR.y > lb.y + 1e-4f || cR.getBottom() < lb.getBottom() - 1e-4f) {
                r.pass = false;
                os << "2.5x contentRect exposed border at " << static_cast<int>(sz.first) << "; ";
            }
        }

        // (b) zoomVideoAroundPoint cursor invariance (< 1e-3 px) + zoom bounds clamping
        ShellState zSt;
        const glm::vec2 anchor(lb.x + 0.37f * lb.width, lb.y + 0.62f * lb.height);
        const ofRectangle r0 = videoContentRect(L, zSt.videoZoom, zSt.videoPanNorm);
        const float u0 = (anchor.x - r0.x) / r0.width;
        const float v0 = (anchor.y - r0.y) / r0.height;
        zoomVideoAroundPoint(L, zSt, anchor, 1.80f);
        zoomVideoAroundPoint(L, zSt, anchor, 1.35f); // ~2.43x
        const ofRectangle rZ = videoContentRect(L, zSt.videoZoom, zSt.videoPanNorm);
        const glm::vec2 mapped(rZ.x + u0 * rZ.width, rZ.y + v0 * rZ.height);
        if (glm::distance(mapped, anchor) > 1e-3f) {
            r.pass = false;
            os << "zoomVideoAroundPoint drifted " << glm::distance(mapped, anchor) << "px; ";
        }
        zoomVideoAroundPoint(L, zSt, anchor, 5.0f);
        if (!approxEq(zSt.videoZoom, 3.0f, 1e-4f)) {
            r.pass = false;
            os << "max zoom clamp failed (" << zSt.videoZoom << "); ";
        }
        zoomVideoAroundPoint(L, zSt, anchor, 0.1f);
        if (!approxEq(zSt.videoZoom, 1.0f, 1e-4f) || zSt.videoPanNorm.x != 0.f || zSt.videoPanNorm.y != 0.f) {
            r.pass = false;
            os << "min zoom reset failed (" << zSt.videoZoom << "); ";
        }

        // (c) videoZoomBadgeRect inside lb & disjoint from HUD when zoomed, empty at 1.0x
        zSt.videoZoom = 1.0f;
        if (videoZoomBadgeRect(L, zSt).width > 0.f) {
            r.pass = false;
            os << "zoom badge non-empty at 1.0x; ";
        }
        zSt.videoZoom = 2.5f;
        const ofRectangle badgeR = videoZoomBadgeRect(L, zSt);
        const ofRectangle hudR   = videoHudRect(L, true);
        if (badgeR.width < 60.f || !rectContains(lb, badgeR) || rectsOverlap(badgeR, hudR)) {
            r.pass = false;
            os << "zoom badge OOB/HUD overlap at " << static_cast<int>(sz.first) << "; ";
        }

        // (d) hitTestVideoPlayer zoom parity at 2.5x + strict lb clipping
        FrameTracks ft;
        Track p1;
        p1.id      = 77;
        p1.team    = Team::A;
        p1.visible = true;
        p1.onCourt = true;
        p1.box     = ofRectangle(900.f, 480.f, 80.f, 160.f);
        ft.tracks.push_back(p1);

        Track pEdge;
        pEdge.id      = 88;
        pEdge.team    = Team::B;
        pEdge.visible = true;
        pEdge.onCourt = true;
        pEdge.box     = ofRectangle(1820.f, 480.f, 90.f, 160.f);
        ft.tracks.push_back(pEdge);

        RealVideoView rv;
        rv.videoImg     = &dummyImg;
        rv.displayFrame = &ft;
        rv.videoZoom    = 2.5f;
        rv.videoPanNorm = glm::vec2(0.25f, -0.20f);
        const ofRectangle cR = videoContentRect(L, rv.videoZoom, rv.videoPanNorm);
        const float sx = cR.width / 1920.f;
        const float sy = cR.height / 1080.f;
        const glm::vec2 zoomedCtr(cR.x + (p1.box.x + p1.box.width * 0.5f) * sx,
                                  cR.y + (p1.box.y + p1.box.height * 0.5f) * sy);
        if (!lb.inside(zoomedCtr.x, zoomedCtr.y) || hitTestVideoPlayer(L, rv, zoomedCtr) != 77) {
            r.pass = false;
            os << "hitTestVideoPlayer missed zoomed track 77 at " << static_cast<int>(sz.first) << "; ";
        }
        const glm::vec2 outsidePt(cR.x + (pEdge.box.x + pEdge.box.width * 0.5f) * sx,
                                  cR.y + (pEdge.box.y + pEdge.box.height * 0.5f) * sy);
        if (lb.inside(outsidePt.x, outsidePt.y) || hitTestVideoPlayer(L, rv, outsidePt) != -1) {
            r.pass = false;
            os << "hitTestVideoPlayer accepted out-of-letterbox zoomed track; ";
        }

        // (e) topBarImportLogRect / topBarImportDismissRect & ImportModalHit::ViewLog non-overlap
        ShellState errSt;
        errSt.fileName           = "2025-01-27-was-vs-dal_18m.mp4";
        errSt.clipCount          = 20;
        errSt.clipIndex          = 11;
        errSt.importJob.active   = false;
        errSt.importJob.hasError = true;
        errSt.importJob.error    = "Worker exited with code 1";
        errSt.importJob.logPath  = "bin/data/cache/_import_last.log";

        const ofRectangle clipR = topBarClipPillRect(L, errSt);
        const ofRectangle impR  = topBarImportRect(L, errSt);
        const ofRectangle logR  = topBarImportLogRect(L, errSt);
        const ofRectangle disR  = topBarImportDismissRect(L, errSt);
        const ofRectangle helpR = topBarHelpRect(L);
        if (logR.width < 36.f || disR.width < 12.f ||
            !rectContains(L.topBar, logR) || !rectContains(L.topBar, disR) ||
            rectsOverlap(clipR, logR) || rectsOverlap(impR, logR) ||
            rectsOverlap(logR, disR) || rectsOverlap(disR, helpR) ||
            disR.getRight() >= helpR.x) {
            r.pass = false;
            os << "topBarImportLog/Dismiss overlap or OOB at " << static_cast<int>(sz.first) << "; ";
        }

        errSt.importModalOpen = true;
        const ofRectangle mR = importModalRect(L);
        const glm::vec2 modalLogPt(mR.getRight() - 24.f * L.sx - 24.f * L.sx,
                                   mR.y + 72.f * L.sy + 34.f * L.sy + 26.f * L.sy + 30.f * L.sy +
                                       30.f * L.sy + 28.f * L.sy + 22.f * L.sy);
        if (hitTestImportModal(L, errSt, modalLogPt) != ImportModalHit::ViewLog) {
            r.pass = false;
            os << "ImportModalHit::ViewLog missed at " << static_cast<int>(sz.first) << "; ";
        }
        errSt.importJob.logPath.clear();
        if (topBarImportLogRect(L, errSt).width > 0.f ||
            topBarImportDismissRect(L, errSt).width <= 0.f ||
            hitTestImportModal(L, errSt, modalLogPt) == ImportModalHit::ViewLog) {
            r.pass = false;
            os << "empty logPath did not hide VIEW LOG cleanly; ";
        }
    }

    if (r.pass) {
        os << "videoContentRect 1.0x/2.5x clamps, zoomVideoAroundPoint (<1e-3px), zoom badge, "
           << "hitTestVideoPlayer 2.5x parity & topBar/modal VIEW LOG non-overlap ok at 1600x900 & 1280x720";
    }
    r.detail = os.str();
    return r;
}

} // namespace

std::vector<TestResult> UiSelfTest::run(const SyntheticScene& scene, const MinimapView& minimap,
                                        bool hasGlContext) {
    std::vector<TestResult> out;
    out.push_back(testU01());
    out.push_back(testU02());
    out.push_back(testU03());
    out.push_back(testU04());
    out.push_back(testU05(scene, minimap));
    out.push_back(testU06(scene));
    out.push_back(testU08(scene));
    out.push_back(testU09(scene));
    out.push_back(testU10(scene));
    out.push_back(testU11());
    out.push_back(testU12(scene));
    out.push_back(testU13());
    out.push_back(testU14());
    out.push_back(testU15(scene));
    out.push_back(testU16());
    out.push_back(testU17());
    out.push_back(testU18());
    if (hasGlContext) {
        out.push_back(testU07(scene));
    }
    return out;
}

std::string UiSelfTest::format(const std::vector<TestResult>& results, const std::string& timestamp) {
    std::ostringstream os;
    os << "BASKETVISION UI SELF-TEST\n";
    os << "generated: " << timestamp << "\n\n";
    int pass = 0;
    for (const TestResult& r : results) {
        if (r.pass) ++pass;
        os << (r.pass ? "[PASS] " : "[FAIL] ") << r.id << "  " << r.title << "\n";
        os << "       " << r.detail << "\n";
    }
    os << "\n" << pass << "/" << results.size() << " passed\n";
    return os.str();
}

int UiSelfTest::runHeadless() {
    SyntheticScene scene;
    const std::string specPath = ofToDataPath("courts/fiba.json", true);
    if (!scene.setup(specPath)) {
        ofLogError("UiSelfTest") << "headless synthetic scene setup failed: " << specPath;
    }
    MinimapView minimap;
    minimap.setup(scene.spec(), scene.attacksPositiveX());

    const std::vector<TestResult> results = run(scene, minimap, false);
    const std::string report = format(results, ofGetTimestampString("%Y-%m-%d %H:%M:%S"));

    const std::string outPath = ofToDataPath("ui_selftest.txt", true);
    std::filesystem::path outFs;
    if (pathutil::makeFsPath(outPath, outFs)) {
        std::ofstream f(outFs);
        if (f) f << report;
    } else {
        std::ofstream f(outPath);
        if (f) f << report;
    }

    std::cout << "\n" << report << std::flush;

    int passed = 0;
    for (const TestResult& r : results) {
        if (r.pass) ++passed;
    }
    ofLogNotice("UiSelfTest") << "headless selftest " << passed << "/" << results.size()
                              << " -> " << outPath;
    return (!results.empty() && passed == static_cast<int>(results.size())) ? 0 : 1;
}

} // namespace ui
} // namespace bv
