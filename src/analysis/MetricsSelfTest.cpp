#include "MetricsSelfTest.h"

#include "BallContinuity.h"
#include "MetricEngine.h"
#include "MetricsTestSpec.h"
#include "TacticalAnalyzer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace bv {
namespace {

struct Seed {
    int   id;
    Team  team;
    float x;
    float y;
    bool  occluded;
    bool  visible;
    float lostSec;
};

Seed A(int id, float x, float y, bool occluded = false, bool visible = true,
       float lostSec = 0.f) {
    return Seed{id, Team::A, x, y, occluded, visible, lostSec};
}

Seed B(int id, float x, float y, bool occluded = false, bool visible = true,
       float lostSec = 0.f) {
    return Seed{id, Team::B, x, y, occluded, visible, lostSec};
}

Track makeTrack(const Seed& s) {
    Track tr;
    tr.id = s.id;
    tr.team = s.team;
    tr.courtM = glm::vec2(s.x, s.y);
    tr.footPx = glm::vec2(s.x * 10.f + 3.f, s.y * 10.f + 7.f);  // Metrics must not use pixel coordinates
    tr.box.x = s.x * 10.f;
    tr.box.y = s.y * 10.f;
    tr.box.width = 20.f;
    tr.box.height = 60.f;
    tr.confidence = 0.9f;
    tr.occluded = s.occluded;
    tr.visible = s.visible;
    tr.lostSec = s.lostSec;
    tr.onCourt = true;
    return tr;
}

FrameTracks frame(int index, double t, std::initializer_list<Seed> seeds) {
    FrameTracks f;
    f.frameIndex = index;
    f.timeSec = t;
    f.tracks.reserve(seeds.size());
    for (const Seed& s : seeds) f.tracks.push_back(makeTrack(s));
    return f;
}

FrameTracks teamFrame(int index, double t, const std::vector<glm::vec2>& pts,
                      Team team = Team::A) {
    FrameTracks f;
    f.frameIndex = index;
    f.timeSec = t;
    f.tracks.reserve(pts.size());
    int id = 1;
    for (const glm::vec2& p : pts) {
        f.tracks.push_back(makeTrack(
            Seed{id++, team, p.x, p.y, false, true, 0.f}));
    }
    return f;
}

// For M-12: field-by-field comparison of two frames (metric functions must not mutate input)
bool sameFrameTracks(const FrameTracks& a, const FrameTracks& b) {
    if (a.frameIndex != b.frameIndex) return false;
    if (a.timeSec != b.timeSec) return false;
    if (a.tracks.size() != b.tracks.size()) return false;
    for (std::size_t i = 0; i < a.tracks.size(); ++i) {
        const Track& x = a.tracks[i];
        const Track& y = b.tracks[i];
        if (x.id != y.id || x.playerIndex != y.playerIndex || x.team != y.team) return false;
        if (x.box.x != y.box.x || x.box.y != y.box.y || x.box.width != y.box.width ||
            x.box.height != y.box.height)
            return false;
        if (x.footPx.x != y.footPx.x || x.footPx.y != y.footPx.y) return false;
        if (x.courtM.x != y.courtM.x || x.courtM.y != y.courtM.y) return false;
        if (x.confidence != y.confidence) return false;
        if (x.occluded != y.occluded || x.visible != y.visible) return false;
        if (x.lostSec != y.lostSec) return false;
        if (x.onCourt != y.onCourt || x.recoveredFoot != y.recoveredFoot ||
            x.replayEstimated != y.replayEstimated || x.replayTrackId != y.replayTrackId ||
            x.jerseyNumber != y.jerseyNumber)
            return false;
    }
    return true;
}

std::string num(double v, int prec = 6) {
    std::ostringstream s;
    if (std::isfinite(v) && v != 0.0 && std::fabs(v) < 1e-3) {
        s << std::scientific << std::setprecision(prec);
    } else {
        s << std::fixed << std::setprecision(prec);
    }
    s << v;
    return s.str();
}

struct Checker {
    bool ok = true;
    std::vector<std::string> items;

    void add(const std::string& name, bool pass, const std::string& info) {
        ok = ok && pass;
        items.push_back((pass ? "" : "!! ") + name + " = " + info);
    }

    // |got - exp| <= tol
    void close(const std::string& name, double got, double exp, double tol = 1e-5) {
        const bool pass =
            std::isfinite(got) && std::isfinite(exp) && std::fabs(got - exp) <= tol;
        add(name, pass, num(got) + " (exp " + num(exp) + ")");
    }

    // Bitwise equality (M-11 direction invariance requires exact equality)
    void same(const std::string& name, double a, double b) {
        add(name, a == b, num(a, 9) + " vs " + num(b, 9) + " (must be bitwise equal)");
    }

    void eq(const std::string& name, int got, int exp) {
        add(name, got == exp, std::to_string(got) + " (exp " + std::to_string(exp) + ")");
    }

    void truth(const std::string& name, bool cond) {
        add(name, cond, cond ? "true" : "false (exp true)");
    }

    void falsity(const std::string& name, bool cond) {
        add(name, !cond, cond ? "true (exp false)" : "false");
    }

    void finite(const std::string& name, double v) {
        add(name, std::isfinite(v), num(v));
    }

    // Informational note only; does not affect pass/fail (e.g., item not asserted here)
    void info(const std::string& name, const std::string& text) {
        items.push_back(name + ": " + text);
    }

    std::string detail() const {
        std::ostringstream s;
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i) s << "; ";
            s << items[i];
        }
        return s.str();
    }
};

SelfTestResult result(const char* id, const char* title, const Checker& c) {
    SelfTestResult r;
    r.id = id;
    r.title = title;
    r.pass = c.ok;
    r.detail = c.detail();
    return r;
}

// Independent three-point line geometry: explicitly split into "two straight
// segments + one arc" to cross-check the engine's equivalent OR criterion.
// Tangent junction x_j = hoopX + sqrt(R^2 - (W/2 - inset)^2).
bool threeLineReference(float px, float py, const CourtSpec& s) {
    const double x = px;
    const double y = py;
    const double halfW = static_cast<double>(s.width) * 0.5;
    const double lateral = std::fabs(y - halfW);
    const double straight = halfW - static_cast<double>(s.cornerThreeDist);
    const double dx = x - static_cast<double>(s.rimToBaseline);
    const double r = static_cast<double>(s.threeRadius);

    const double r2 = r * r - straight * straight;
    if (straight <= 0.0 || r2 <= 0.0) return std::hypot(dx, lateral) >= r;

    const double junctionX = static_cast<double>(s.rimToBaseline) + std::sqrt(r2);
    // Straight segments only exist between baseline (x >= 0) and tangent; behind baseline, arc only.
    if (x >= 0.0 && x <= junctionX) return lateral >= straight;   // Two corner straight segments
    return std::hypot(dx, lateral) >= r;                          // Circular arc
}

// M-12: verify signatures take const FrameTracks& at compile time (prevent accidental non-const / by-value)
static_assert(std::is_same_v<decltype(&MetricEngine::team),
                             TeamMetrics (MetricEngine::*)(const FrameTracks&, Team, bool) const>,
              "M-12: MetricEngine::team must be const and accept const FrameTracks&");
static_assert(std::is_same_v<decltype(&MetricEngine::player),
                             PlayerMetrics (MetricEngine::*)(const FrameTracks&, int, bool) const>,
              "M-12: MetricEngine::player must be const and accept const FrameTracks&");
static_assert(std::is_same_v<decltype(&MetricEngine::hasEnoughPlayers),
                             bool (MetricEngine::*)(const FrameTracks&, Team) const>,
              "M-12: MetricEngine::hasEnoughPlayers must be const and accept const FrameTracks&");

} // namespace

std::vector<SelfTestResult> runMetricsSelfTest() {
    std::vector<SelfTestResult> out;
    out.reserve(41);

    const CourtSpec fiba = fibaCourtSpec();  // Explicit FIBA spec (CourtSpec defaults to 0)

    // M-01 Right triangle: AREA / WIDTH / DEPTH
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {A(1, 0.f, 0.f), A(2, 2.f, 0.f), A(3, 0.f, 3.f)});
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.truth("valid", m.valid);
        c.eq("validCount", m.validCount, 3);
        c.close("AREA", m.area, 3.0);
        c.close("WIDTH", m.width, 3.0);
        c.close("DEPTH", m.depth, 2.0);
        c.eq("hull.size", static_cast<int>(m.hull.size()), 3);
        out.push_back(result("M-01", "right triangle AREA/WIDTH/DEPTH", c));
    }

    // M-02 Rectangle (4 points): AREA = 6
    {
        MetricEngine eng(fiba);
        const FrameTracks f =
            frame(0, 0.0, {A(1, 0.f, 0.f), A(2, 2.f, 0.f), A(3, 0.f, 3.f), A(4, 2.f, 3.f)});
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.truth("valid", m.valid);
        c.close("AREA", m.area, 6.0);
        c.close("WIDTH", m.width, 3.0);
        c.close("DEPTH", m.depth, 2.0);
        out.push_back(result("M-02", "rectangle (4 points) AREA=6", c));
    }

    // M-03 Square of side 2: COMPACTNESS = sqrt(2)
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {A(1, 0.f, 0.f), A(2, 2.f, 0.f), A(3, 2.f, 2.f),
                                             A(4, 0.f, 2.f)});
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.close("COMPACTNESS", m.compactness, std::sqrt(2.0));
        c.close("SPACING", m.spacing, 2.0);
        c.close("centroid.x", m.centroid.x, 1.0);
        c.close("centroid.y", m.centroid.y, 1.0);
        out.push_back(result("M-03", "square COMPACTNESS=sqrt(2)", c));
    }

    // M-04 SPACING: {(0,0),(10,0),(10,1)}
    //
    // Per §1.4 min_{j!=i} dist, nearest neighbors are 10, 1, 1 -> SPACING = 4.0.
    // The (10+1+9.055)/3 ~ 6.685 printed in METRICS.md contradicts its own formula
    // (the third point (10,1) is distance 1 from (10,0), not 9.055) -- a typo in the
    // spec; see self-test report §5.
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {A(1, 0.f, 0.f), A(2, 10.f, 0.f), A(3, 10.f, 1.f)});
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.close("SPACING", m.spacing, 4.0);
        c.close("WIDTH", m.width, 1.0);
        c.close("DEPTH", m.depth, 10.0);
        c.info("METRICS.md printed 6.685",
               "=(10+1+9.055)/3 contradicts min-neighbor formula: nearest neighbor of (10,1) is (10,0) at dist 1");
        out.push_back(result("M-04", "SPACING mean nearest-neighbor distance (formula=4.0)", c));
    }

    // M-05 PAINT: 5 players inside the paint + 2 just outside -> 5
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {
            A(1, 0.5f, 5.5f), A(2, 1.5f, 6.5f), A(3, 2.5f, 7.5f), A(4, 3.5f, 8.5f),
            A(5, 5.0f, 9.0f),
            A(6, 6.5f, 7.5f),   // x > paintDepth(5.8)
            A(7, 2.0f, 10.3f),  // |y - 7.5| > 2.45
        });
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.eq("PAINT", m.paintCount, 5);
        c.eq("validCount", m.validCount, 7);
        c.truth("valid", m.valid);
        out.push_back(result("M-05", "paint occupancy PAINT=5 (2 players just outside)", c));
    }

    // M-06 THREE: 5 players outside the three-point line + 3 inside -> 5
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {
            A(1, 20.f, 2.f), A(2, 21.f, 5.f), A(3, 22.f, 7.5f), A(4, 23.f, 10.f),
            A(5, 24.f, 13.f),
            A(6, 4.f, 7.5f), A(7, 6.f, 7.5f), A(8, 1.575f, 6.f),  // Inside the three-point line
        });
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.eq("THREE", m.threeCount, 5);
        c.eq("validCount", m.validCount, 8);
        out.push_back(result("M-06", "beyond three-point arc THREE=5 (3 players inside)", c));
    }

    // M-07 Only 2 eligible points -> valid=false, all metrics 0
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {
            A(1, 0.f, 0.f), A(2, 5.f, 5.f),
            A(3, 1.f, 1.f, /*occluded=*/true),      // Occluded -> filtered out
            B(4, 2.f, 2.f),                         // Opponent team -> filtered out
        });
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.falsity("valid", m.valid);
        c.eq("validCount", m.validCount, 0);
        c.close("WIDTH", m.width, 0.0);
        c.close("DEPTH", m.depth, 0.0);
        c.close("AREA", m.area, 0.0);
        c.close("SPACING", m.spacing, 0.0);
        c.close("COMPACTNESS", m.compactness, 0.0);
        c.eq("PAINT", m.paintCount, 0);
        c.eq("THREE", m.threeCount, 0);
        c.close("DISTANCE", m.distanceCovered, 0.0);
        c.close("centroid.x", m.centroid.x, 0.0);
        c.close("centroid.y", m.centroid.y, 0.0);
        c.eq("hull empty", static_cast<int>(m.hull.size()), 0);
        c.falsity("hasEnoughPlayers", eng.hasEnoughPlayers(f, Team::A));
        out.push_back(result("M-07", "2 eligible points -> all metrics zeroed", c));
    }

    // M-08 All occluded -> valid=false
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {A(1, 1.f, 1.f, true), A(2, 2.f, 2.f, true),
                                             A(3, 3.f, 3.f, true), A(4, 4.f, 4.f, true),
                                             A(5, 5.f, 5.f, true)});
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.falsity("valid", m.valid);
        c.eq("validCount", m.validCount, 0);
        c.close("AREA", m.area, 0.0);
        c.close("COMPACTNESS", m.compactness, 0.0);
        c.eq("PAINT", m.paintCount, 0);
        c.eq("THREE", m.threeCount, 0);
        c.falsity("hasEnoughPlayers", eng.hasEnoughPlayers(f, Team::A));
        out.push_back(result("M-08", "all players occluded -> all metrics zeroed", c));
    }

    // M-09 Three collinear points: AREA=0, no division by zero, no crash (hull degenerates to 2 points)
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {A(1, 1.f, 1.f), A(2, 5.f, 1.f), A(3, 9.f, 1.f)});
        const TeamMetrics m = eng.team(f, Team::A, true);  // Not crashing proves no out-of-bounds access
        Checker c;
        c.truth("valid", m.valid);
        c.close("AREA", m.area, 0.0);
        c.eq("hull.size (degenerate)", static_cast<int>(m.hull.size()), 2);
        c.close("WIDTH", m.width, 0.0);
        c.close("DEPTH", m.depth, 8.0);
        c.close("SPACING", m.spacing, 4.0);
        c.close("COMPACTNESS", m.compactness, 8.0 / 3.0);
        c.finite("AREA finite", m.area);
        c.finite("COMPACTNESS finite", m.compactness);
        c.finite("SPACING finite", m.spacing);
        out.push_back(result("M-09", "collinear 3 points AREA=0 without division by zero", c));
    }

    // M-10 Round-trip path (0,0)->(5,0)->(0,0): distance = 10
    //      Three players moving together to verify team = mean(player), plus:
    //        - repeated calls on the same frame do not double-count
    //        - non-consecutive frame index (seek) resets distance
    {
        MetricEngine eng(fiba);
        const FrameTracks f0 = frame(0, 0.0, {A(1, 0.f, 0.f), A(2, 1.f, 0.f), A(3, 2.f, 0.f)});
        const FrameTracks f1 = frame(1, 0.5, {A(1, 5.f, 0.f), A(2, 6.f, 0.f), A(3, 7.f, 0.f)});
        const FrameTracks f2 = frame(2, 1.0, {A(1, 0.f, 0.f), A(2, 1.f, 0.f), A(3, 2.f, 0.f)});
        const FrameTracks f5 = frame(5, 1.5, {A(1, 0.f, 0.f), A(2, 1.f, 0.f), A(3, 2.f, 0.f)});

        Checker c;
        const TeamMetrics m0 = eng.team(f0, Team::A, true);
        c.close("t=0.0 DISTANCE", m0.distanceCovered, 0.0);
        const TeamMetrics m1 = eng.team(f1, Team::A, true);
        c.close("t=0.5 DISTANCE", m1.distanceCovered, 5.0);
        const TeamMetrics m1b = eng.team(f1, Team::A, true);
        c.close("t=0.5 repeated call does not accumulate", m1b.distanceCovered, 5.0);
        const TeamMetrics m2 = eng.team(f2, Team::A, true);
        c.close("t=1.0 DISTANCE", m2.distanceCovered, 10.0);
        const TeamMetrics m5 = eng.team(f5, Team::A, true);
        c.close("frame skip (2->5) resets DISTANCE", m5.distanceCovered, 0.0);
        c.truth("valid", m2.valid);
        out.push_back(result("M-10", "round-trip path DISTANCE=10", c));
    }

    // M-11 Direction invariance: same points with true/false -> 5 shape metrics bitwise equal
    //      (all coordinates and 28/15 are exact binary floats, so 180-deg rotation
    //       is exact in double and bitwise equality can be strictly verified)
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(0, 0.0, {A(1, 1.f, 2.f), A(2, 5.5f, 3.25f),
                                             A(3, 12.f, 7.75f), A(4, 20.f, 11.f)});
        const TeamMetrics pos = eng.team(f, Team::A, true);
        const TeamMetrics neg = eng.team(f, Team::A, false);
        Checker c;
        c.truth("both directions valid", pos.valid && neg.valid);
        c.eq("validCount", pos.validCount, neg.validCount);
        c.same("WIDTH", pos.width, neg.width);
        c.same("DEPTH", pos.depth, neg.depth);
        c.same("AREA", pos.area, neg.area);
        c.same("SPACING", pos.spacing, neg.spacing);
        c.same("COMPACTNESS", pos.compactness, neg.compactness);
        // PAINT/THREE are not rotation-invariant: flipping direction changes which
        // hoop is the attacking target, so they cannot test direction invariance
        // (that expected change is tested in M-13 instead).
        c.info("note", "PAINT/THREE excluded here (flipping direction changes target hoop; see M-13)");
        out.push_back(result("M-11", "direction invariance (5 shape metrics bitwise equal)", c));
    }

    // M-12 Input immutability: functions do not modify FrameTracks; signatures static_asserted at compile time
    {
        MetricEngine eng(fiba);
        const FrameTracks f = frame(7, 3.5, {
            A(1, 1.f, 1.f), A(2, 4.f, 2.f), A(3, 9.f, 6.f, /*occluded=*/true),
            A(4, 2.f, 12.f),
            A(7, 5.f, 5.f, false, /*visible=*/false, /*lostSec=*/0.7f),  // Filtered out
            B(5, 20.f, 4.f), B(6, 3.f, 3.f),
        });
        const FrameTracks before = f;

        const TeamMetrics ma = eng.team(f, Team::A, true);
        const TeamMetrics mb = eng.team(f, Team::B, false);
        const PlayerMetrics p1 = eng.player(f, 1, true);
        const PlayerMetrics p3 = eng.player(f, 3, true);  // Occluded -> all zeros
        const bool enough = eng.hasEnoughPlayers(f, Team::A);

        Checker c;
        c.truth("FrameTracks unchanged field-by-field", sameFrameTracks(f, before));
        c.truth("hasEnoughPlayers(A)", enough);
        c.eq("A validCount", ma.validCount, 3);   // ids 1,2,4; id 3 occluded, id 7 lost
        // Team B has only 2 eligible points -> valid=false, validCount is also 0 ("all zeros" rule)
        c.eq("B validCount", mb.validCount, 0);
        c.falsity("B valid (2 players)", mb.valid);
        // Player 1: Team A centroid = ((1+4+2)/3, (1+2+12)/3) = (7/3, 5)
        c.close("player(1).distToCentroid", p1.distToCentroid,
                std::sqrt(16.0 / 9.0 + 16.0));
        c.close("player(1).distToNearestMate", p1.distToNearestMate, std::sqrt(10.0));
        c.close("player(1).distToNearestOpp", p1.distToNearestOpp, std::sqrt(8.0));
        c.falsity("player(1).ballSide", p1.ballSide);
        c.close("player(3) occluded -> 0", p3.distToCentroid, 0.0);
        c.close("player(3) occluded -> 0", p3.distToNearestOpp, 0.0);
        c.truth("player(999) missing -> 0", eng.player(f, 999, true).distToCentroid == 0.f);
        out.push_back(result("M-12", "input immutability (const + field snapshot check)", c));
    }

    // M-13 (Supplementary) Attacking direction genuinely affects PAINT/THREE: must flip under full mirroring
    //      Catches implementations that flip only x without y, or skip flipping altogether.
    {
        MetricEngine eng(fiba);
        // 5 players clustered near the far baseline on a 28x15 court (x=26..28);
        // whether they are inside or outside the paint depends on attacking direction:
        //   attacksPositiveX == false -> mapped to attacking half x=0..2, y=6..9.5 -> PAINT=5
        //   attacksPositiveX == true  -> left at x=26..28 -> PAINT=0, and all outside three-point line
        const FrameTracks f = frame(0, 0.0, {A(1, 26.f, 5.5f), A(2, 26.5f, 6.5f),
                                             A(3, 27.f, 7.5f), A(4, 27.5f, 8.5f),
                                             A(5, 28.f, 9.f)});
        const TeamMetrics pos = eng.team(f, Team::A, true);
        const TeamMetrics neg = eng.team(f, Team::A, false);
        Checker c;
        c.eq("PAINT(+x)", pos.paintCount, 0);
        c.eq("PAINT(-x)", neg.paintCount, 5);
        c.eq("THREE(+x)", pos.threeCount, 5);
        c.eq("THREE(-x)", neg.threeCount, 0);
        c.same("WIDTH direction-invariant", pos.width, neg.width);
        c.same("DEPTH direction-invariant", pos.depth, neg.depth);
        c.eq("validCount", neg.validCount, 5);
        out.push_back(result("M-13", "supplementary: mirrored attack flips PAINT/THREE (both x and y)", c));
    }

    // M-14 (Supplementary) Court parameterization: same point set yields different results across CourtSpecs
    //      Proves 6.75 / 0.9 / 5.8 / 28 / 15 are not hardcoded.
    {
        CourtSpec nba = fiba;   // NBA parameters from METRICS Appendix B
        nba.length = 28.65f;
        nba.width = 15.24f;
        nba.paintWidth = 4.88f;
        nba.paintDepth = 5.79f;
        nba.threeRadius = 7.24f;
        nba.cornerThreeDist = 0.91f;
        nba.rimToBaseline = 1.575f;
        nba.centerCircleRadius = 1.8f;
        nba.restrictedRadius = 1.25f;

        // Three points at distance ~7.0 m from FIBA hoop (1.575, 7.5): three-pointers under FIBA, not under NBA
        const FrameTracks arc = frame(0, 0.0, {A(1, 8.575f, 7.62f), A(2, 6.525f, 12.57f),
                                               A(3, 6.525f, 2.67f)});
        MetricEngine engFiba(fiba);
        MetricEngine engNba(nba);

        // Same 3 points yield different PAINT between FIBA and a 6.0 m paint depth
        const FrameTracks edge = frame(1, 0.0, {A(1, 5.9f, 7.5f), A(2, 5.9f, 6.5f),
                                                A(3, 5.9f, 8.5f)});
        CourtSpec deep = fiba;
        deep.paintDepth = 6.0f;
        MetricEngine engDeep(deep);

        // 30x16 court + mirrored attack: same absolute coordinates under different length/width
        // (widen threeRadius as well so the corner straight segments still meet the arc consistently)
        const FrameTracks farFrame = frame(2, 0.0, {A(1, 28.f, 7.f), A(2, 28.5f, 8.f),
                                                   A(3, 29.f, 9.f)});
        CourtSpec big = fiba;
        big.length = 30.0f;
        big.width = 16.0f;
        big.threeRadius = 7.5f;
        big.cornerThreeDist = 1.0f;
        big.rimToBaseline = 1.6f;
        MetricEngine engBig(big);

        Checker c;
        c.eq("THREE(FIBA R=6.75)", engFiba.team(arc, Team::A, true).threeCount, 3);
        c.eq("THREE(NBA R=7.24)", engNba.team(arc, Team::A, true).threeCount, 0);
        c.eq("PAINT(FIBA depth=5.8)", engFiba.team(edge, Team::A, true).paintCount, 0);
        c.eq("PAINT(depth=6.0)", engDeep.team(edge, Team::A, true).paintCount, 3);
        c.eq("PAINT(L=30,W=16 mirrored)", engBig.team(farFrame, Team::A, false).paintCount, 3);
        out.push_back(result("M-14", "supplementary: CourtSpec parameterization (threeRadius/paintDepth/dims)", c));
    }

    // M-15 (Supplementary) Three-point geometry cross-check: engine's "straight OR arc" criterion
    //      vs. independent "two straight segments + one arc (piecewise at tangent)". 15 probes compared point-by-point.
    {
        MetricEngine eng(fiba);
        const std::vector<glm::vec2> probes = {
            {2.5f, 0.5f},    {2.5f, 0.95f},  {2.5f, 0.85f},  {2.99f, 0.89f},
            {3.0f, 0.92f},   {3.2f, 0.95f},  {1.575f, 0.74f}, {1.575f, 0.8f},
            {0.0f, 7.5f},    {0.9f, 7.5f},   {8.4f, 7.5f},    {8.2f, 7.5f},
            {7.5f, 15.0f},   {7.5f, 7.5f},   {20.0f, 3.0f},
        };

        Checker c;
        int mismatches = 0;
        std::string firstMismatch;
        for (std::size_t i = 0; i < probes.size(); ++i) {
            // Place 3 players at the same spot so threeCount directly reflects that point's classification
            const FrameTracks f =
                frame(static_cast<int>(i), 0.0,
                      {A(1, probes[i].x, probes[i].y), A(2, probes[i].x, probes[i].y),
                       A(3, probes[i].x, probes[i].y)});
            const bool got = (eng.team(f, Team::A, true).threeCount == 3);
            const bool exp = threeLineReference(probes[i].x, probes[i].y, fiba);
            if (got != exp) {
                ++mismatches;
                if (firstMismatch.empty()) {
                    std::ostringstream s;
                    s << "(" << num(probes[i].x, 2) << "," << num(probes[i].y, 2) << ") got "
                      << (got ? "three" : "not") << " exp " << (exp ? "three" : "not");
                    firstMismatch = s.str();
                }
            }
        }
        c.add("pointwise cross-check", mismatches == 0,
              std::to_string(probes.size() - mismatches) + "/" +
                  std::to_string(probes.size()) + " matched" +
                  (firstMismatch.empty() ? "" : (", first mismatch " + firstMismatch)));

        // Multi-point sum (also verifies counting is accumulated per player)
        const FrameTracks all = teamFrame(99, 0.0, probes);
        int expectedTotal = 0;
        for (const glm::vec2& p : probes) {
            if (threeLineReference(p.x, p.y, fiba)) ++expectedTotal;
        }
        c.eq("THREE total", eng.team(all, Team::A, true).threeCount, expectedTotal);
        out.push_back(result("M-15", "supplementary: three-point line (2 straight segments + arc) cross-check", c));
    }

    // M-16 (Supplementary) Literal behavior of outlier filtering
    //      METRICS §3 uses threshold 3 * COMPACTNESS, which itself grows with the
    //      outlier, so with 5 players one far point is not actually dropped (see
    //      self-test report §5). This locks down current behavior: far point kept -> hull area 10 instead of 1.
    {
        MetricEngine eng(fiba);
        const FrameTracks f = teamFrame(0, 0.0, {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f},
                                                 {1.f, 1.f}, {10.f, 10.f}});
        const TeamMetrics m = eng.team(f, Team::A, true);
        Checker c;
        c.close("AREA (far point retained per spec formula)", m.area, 10.0, 1e-4);
        c.close("WIDTH", m.width, 10.0);
        c.close("DEPTH", m.depth, 10.0);
        c.eq("validCount", m.validCount, 5);
        out.push_back(result("M-16", "supplementary: outlier rule behavior (spec formula retains 5th point)", c));
    }

    // M-17 (P1-3) onCourt==false tracks excluded from team() and player()
    //      even when occluded==false and visible==true.
    {
        MetricEngine eng(fiba);
        FrameTracks fOnlyTwoOnCourt = frame(0, 0.0, {
            A(1, 2.f, 4.f), A(2, 6.f, 8.f),
            A(3, 10.f, 10.f), A(4, 14.f, 12.f), A(5, 18.f, 14.f),
        });
        fOnlyTwoOnCourt.tracks[2].onCourt = false;
        fOnlyTwoOnCourt.tracks[3].onCourt = false;
        fOnlyTwoOnCourt.tracks[4].onCourt = false;

        const TeamMetrics mLow = eng.team(fOnlyTwoOnCourt, Team::A, true);
        const PlayerMetrics pOff = eng.player(fOnlyTwoOnCourt, 3, true);

        FrameTracks fThreeOnCourt = frame(1, 0.1, {
            A(1, 0.f, 0.f), A(2, 2.f, 0.f), A(3, 0.f, 3.f),
            A(4, 25.f, 14.f), // Off-court spectator (visible=true, occluded=false)
            B(5, 2.f, 3.f),
            B(6, 20.f, 14.f), // Off-court opponent
        });
        fThreeOnCourt.tracks[3].onCourt = false;
        fThreeOnCourt.tracks[5].onCourt = false;

        const TeamMetrics mThree = eng.team(fThreeOnCourt, Team::A, true);
        const PlayerMetrics pOn1 = eng.player(fThreeOnCourt, 1, true);

        Checker c;
        c.falsity("2 onCourt + 3 offCourt -> valid=false", mLow.valid);
        c.eq("2 onCourt -> validCount=0", mLow.validCount, 0);
        c.falsity("2 onCourt -> hasEnoughPlayers=false", eng.hasEnoughPlayers(fOnlyTwoOnCourt, Team::A));
        c.close("off-court player(3) centroid -> 0", pOff.distToCentroid, 0.0);
        c.close("off-court player(3) mate -> 0", pOff.distToNearestMate, 0.0);
        c.truth("3 onCourt + 1 offCourt -> valid=true", mThree.valid);
        c.eq("3 onCourt + 1 offCourt -> validCount=3", mThree.validCount, 3);
        c.close("3 onCourt AREA=3 (off-court ignored)", mThree.area, 3.0);
        c.close("on-court player(1) nearestMate=2", pOn1.distToNearestMate, 2.0);
        c.close("on-court player(1) nearestOpp=sqrt(13)", pOn1.distToNearestOpp, std::sqrt(13.0));
        out.push_back(result("M-17", "onCourt==false exclusion (team + player + hasEnoughPlayers)", c));
    }

    // M-18 (P1-3) Track::selectionId() aggregates distanceCovered and resolves
    //      MetricEngine::player() across raw tr.id handoffs.
    {
        MetricEngine eng(fiba);
        auto mkPlayer = [](int id, int replayId, const std::string& jersey, float x, float y) {
            Track tr;
            tr.id            = id;
            tr.replayTrackId = replayId;
            tr.jerseyNumber  = jersey;
            tr.team          = Team::A;
            tr.courtM        = glm::vec2(x, y);
            tr.confidence    = 0.95f;
            tr.onCourt       = true;
            tr.visible       = true;
            return tr;
        };

        FrameTracks f0;
        f0.frameIndex = 0;
        f0.timeSec    = 0.0;
        f0.tracks = {
            mkPlayer(10, 10, "",  0.f, 0.f),
            mkPlayer(11, 11, "7", 1.f, 0.f), // selectionId() uses jerseySelectionId(Team::A, "7") > kDirectLimit
            mkPlayer(12, 12, "",  2.f, 0.f),
        };

        // Raw tracker IDs all change on frame 1 while replayTrackId / jersey stay constant;
        // each player moves +3.0 m along +x.
        FrameTracks f1;
        f1.frameIndex = 1;
        f1.timeSec    = 0.5;
        f1.tracks = {
            mkPlayer(101, 10, "",  3.f, 0.f),
            mkPlayer(102, 99, "7", 4.f, 0.f), // raw id & replayTrackId changed, jersey "7" keeps selectionId()
            mkPlayer(103, 12, "",  5.f, 0.f),
            mkPlayer(200, 10, "", 20.f, 10.f), // ineligible off-court duplicate must not shadow
        };
        f1.tracks[3].onCourt = false;
        f1.tracks.push_back(Track{});
        f1.tracks.back().id = 300;
        f1.tracks.back().team = Team::B;
        f1.tracks.back().courtM = glm::vec2(4.f, 4.f);
        f1.tracks.back().onCourt = true;
        f1.tracks.back().visible = true;

        const TeamMetrics m0 = eng.team(f0, Team::A, true);
        const TeamMetrics m1 = eng.team(f1, Team::A, true);

        const int sidReplay = f1.tracks[0].selectionId(); // 10
        const int sidJersey = f1.tracks[1].selectionId(); // jerseySelectionId(Team::A, "7")
        const PlayerMetrics pmByReplay = eng.player(f1, sidReplay, true);
        const PlayerMetrics pmByJersey = eng.player(f1, sidJersey, true);
        const PlayerMetrics pmByRawId  = eng.player(f1, 101, true); // fallback to tr.id

        Checker c;
        c.close("f0 DISTANCE=0", m0.distanceCovered, 0.0);
        c.close("f1 DISTANCE=3.0 across raw ID handoff", m1.distanceCovered, 3.0);
        c.close("player(selectionId=10) distToCentroid=1.0", pmByReplay.distToCentroid, 1.0);
        c.close("player(jerseySelectionId) distToNearestMate=1.0", pmByJersey.distToNearestMate, 1.0);
        c.close("player(jerseySelectionId) distToNearestOpp=4.0", pmByJersey.distToNearestOpp, 4.0);
        c.close("player(raw id=101 fallback) distToCentroid=1.0", pmByRawId.distToCentroid, 1.0);
        out.push_back(result("M-18", "selectionId() distance aggregation & player() ID handoff resolution", c));
    }

    // T-01..T-06: Phase 3 TacticalAnalyzer unit tests (zero image/OpenCV deps)
    auto makeCourtTrack = [](int id, Team team, float x, float y,
                             const std::string& jersey = "",
                             bool replayEst = false, bool occluded = false) {
        Track tr;
        tr.id              = id;
        tr.team            = team;
        tr.courtM          = glm::vec2(x, y);
        tr.confidence      = 0.95f;
        tr.onCourt         = !replayEst;
        tr.visible         = !replayEst;
        tr.replayEstimated = replayEst;
        tr.occluded        = occluded;
        tr.jerseyNumber    = jersey;
        return tr;
    };

    // T-01: buildSegments cuts cutaway gaps, merges <0.5s micro-gaps, and splits midcourt half-flip
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f; // 10 fps synthetic sequence -> 1s = 10 frames
        std::vector<FrameTracks> seq;
        std::vector<bool> trusted;
        // Frames 0..59 (6s): left half (DAL attacks left hoop at x=1.575 -> DAL farther on perimeter, WAS inside)
        // Includes a 2-frame (<0.5s) micro-drop at frames 20..21 that must be merged.
        for (int i = 0; i < 60; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            f.tracks = {
                makeCourtTrack(1, Team::A, 3.0f, 6.0f),
                makeCourtTrack(2, Team::A, 3.5f, 8.5f),
                makeCourtTrack(3, Team::A, 4.0f, 7.5f),
                makeCourtTrack(4, Team::B, 8.5f, 3.0f),
                makeCourtTrack(5, Team::B, 9.0f, 7.5f),
                makeCourtTrack(6, Team::B, 8.5f, 12.0f)
            };
            f.ball = ReplayBall{glm::vec2(8.6f, 7.4f), false};
            seq.push_back(f);
            trusted.push_back(i != 20 && i != 21);
        }
        // Frames 60..119 (6s): right half (WAS attacks right hoop at x=26.425 -> WAS farther on perimeter, DAL inside)
        for (int i = 60; i < 120; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            f.tracks = {
                makeCourtTrack(1, Team::A, 19.5f, 3.0f),
                makeCourtTrack(2, Team::A, 19.0f, 7.5f),
                makeCourtTrack(3, Team::A, 19.5f, 12.0f),
                makeCourtTrack(4, Team::B, 24.5f, 6.0f),
                makeCourtTrack(5, Team::B, 25.0f, 8.5f),
                makeCourtTrack(6, Team::B, 24.0f, 7.5f)
            };
            f.ball = ReplayBall{glm::vec2(19.2f, 7.4f), false};
            seq.push_back(f);
            trusted.push_back(true);
        }
        // Frames 120..149 (3s): cutaway (untrusted)
        for (int i = 120; i < 150; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            seq.push_back(f);
            trusted.push_back(false);
        }
        // Frames 150..179 (3s): right half WAS again
        for (int i = 150; i < 180; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            f.tracks = {
                makeCourtTrack(1, Team::A, 19.5f, 4.0f),
                makeCourtTrack(2, Team::A, 19.5f, 11.0f),
                makeCourtTrack(4, Team::B, 24.5f, 6.5f),
                makeCourtTrack(5, Team::B, 24.5f, 8.5f)
            };
            seq.push_back(f);
            trusted.push_back(true);
        }

        const auto segs = ta.buildSegments(seq, trusted, kFps);
        Checker c;
        c.eq("segment count", static_cast<int>(segs.size()), 3);
        if (segs.size() == 3) {
            c.eq("seg0 half", segs[0].attackHalf, 0);
            c.eq("seg0 offense Team::B", static_cast<int>(segs[0].offenseTeam), static_cast<int>(Team::B));
            c.add("seg0 covers micro-gap", segs[0].startFrame == 0 && segs[0].endFrame >= 50,
                  "[" + std::to_string(segs[0].startFrame) + "," + std::to_string(segs[0].endFrame) + "]");
            c.eq("seg1 half", segs[1].attackHalf, 1);
            c.eq("seg1 offense Team::A", static_cast<int>(segs[1].offenseTeam), static_cast<int>(Team::A));
            c.eq("seg2 start after cutaway", segs[2].startFrame, 150);
            c.eq("seg2 offense Team::A", static_cast<int>(segs[2].offenseTeam), static_cast<int>(Team::A));
        }
        out.push_back(result("T-01", "TacticalAnalyzer: shot segmentation, micro-gap merge, midcourt half-flip", c));
    }

    // T-02: computeMatchups nearest defender pairing and OPEN >= 3.5 m threshold
    {
        TacticalAnalyzer ta(fiba);
        FrameTracks f;
        f.frameIndex = 10;
        f.timeSec    = 1.0;
        f.tracks = {
            makeCourtTrack(10, Team::A, 20.0f, 3.0f, "7"),   // Tightly guarded: 1.0 m from DAL #26
            makeCourtTrack(11, Team::A, 22.0f, 13.0f, "24"), // Wide open corner: 4.0 m from DAL #31
            makeCourtTrack(20, Team::B, 21.0f, 3.0f, "26"),
            makeCourtTrack(21, Team::B, 22.0f, 9.0f, "31")
        };
        const auto links = ta.computeMatchups(f, Team::A, 3.5f);
        Checker c;
        c.eq("matchup count", static_cast<int>(links.size()), 2);
        const int sid7  = f.tracks[0].selectionId();
        const int sid24 = f.tracks[1].selectionId();
        const int sid26 = f.tracks[2].selectionId();
        const int sid31 = f.tracks[3].selectionId();
        for (const MatchupLink& lk : links) {
            if (lk.offenseId == sid7) {
                c.eq("WAS #7 defender", lk.defenseId, sid26);
                c.close("WAS #7 distM", lk.distM, 1.0, 1e-4);
                c.add("WAS #7 not open", !lk.openLook, lk.openLook ? "open" : "guarded");
            } else if (lk.offenseId == sid24) {
                c.eq("WAS #24 defender", lk.defenseId, sid31);
                c.close("WAS #24 distM", lk.distM, 4.0, 1e-4);
                c.add("WAS #24 open", lk.openLook, lk.openLook ? "open" : "guarded");
            }
        }
        out.push_back(result("T-02", "TacticalAnalyzer: nearest-defender matchup & OPEN threshold", c));
    }

    // T-03: buildPairwiseSeries excludes replayEstimated occlusion frames from medianMeasuredM
    {
        TacticalAnalyzer ta(fiba);
        std::vector<FrameTracks> seq;
        const float dists[5] = {2.0f, 0.5f, 0.6f, 4.0f, 6.0f};
        const bool  est[5]   = {false, true, true, false, false};
        for (int i = 0; i < 5; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = i * 0.1;
            f.tracks = {
                makeCourtTrack(1, Team::A, 20.0f, 7.5f, "7", false),
                makeCourtTrack(2, Team::B, 20.0f + dists[i], 7.5f, "26", est[i])
            };
            seq.push_back(f);
        }
        const int sidA = seq[0].tracks[0].selectionId();
        const int sidB = seq[0].tracks[1].selectionId();
        const PairwiseSeries s = ta.buildPairwiseSeries(seq, 0, 4, sidA, sidB);
        Checker c;
        c.eq("measuredFrames", s.measuredFrames, 3);
        c.eq("estimatedFrames", s.estimatedFrames, 2);
        c.close("medianMeasuredM (median of 2,4,6)", s.medianMeasuredM, 4.0, 1e-4);
        c.close("minMeasuredM", s.minMeasuredM, 2.0, 1e-4);
        c.close("maxMeasuredM", s.maxMeasuredM, 6.0, 1e-4);
        c.close("minAnyM (includes estimated)", s.minAnyM, 0.5, 1e-4);
        out.push_back(result("T-03", "TacticalAnalyzer: measured vs estimated pairwise distance stats", c));
    }

    // T-04: buildPairwiseSeries detects ScreenClose, PaintEntry, and OpenLook events
    {
        TacticalAnalyzer ta(fiba);
        std::vector<FrameTracks> seq;
        // 30 frames:
        //   0..10: A approaches B down to 0.8 m at frame 5 (ScreenClose)
        //   11..18: A enters right paint (x >= 28.0 - 5.8 = 22.2, y = 7.5) for >= 3 frames (PaintEntry)
        //   19..29: A separates past 3.5 m from B (OpenLook)
        for (int i = 0; i < 30; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = i * 0.1;
            float ax = 18.0f, bx = 20.0f;
            if (i <= 10) {
                const float d = 0.8f + 0.3f * std::fabs(static_cast<float>(i - 5));
                ax = 20.0f - d;
                bx = 20.0f;
            } else if (i <= 18) {
                ax = 23.0f; // Inside right paint [22.2, 28.0] x [5.05, 9.95]
                bx = 21.0f; // Dist = 2.0 m (< 3.5)
            } else {
                ax = 24.5f;
                bx = 20.0f; // Dist = 4.5 m (>= 3.5 -> OpenLook)
            }
            f.tracks = {
                makeCourtTrack(1, Team::A, ax, 7.5f, "7"),
                makeCourtTrack(2, Team::B, bx, 7.5f, "26")
            };
            seq.push_back(f);
        }
        const int sidA = seq[0].tracks[0].selectionId();
        const int sidB = seq[0].tracks[1].selectionId();
        const PairwiseSeries s = ta.buildPairwiseSeries(seq, 0, 29, sidA, sidB, 1.1f, 3.5f);
        bool hasScreen = false, hasPaint = false, hasOpen = false;
        for (const TacticalEvent& ev : s.events) {
            if (ev.kind == TacticalEventKind::ScreenClose && ev.frameIndex == 5) hasScreen = true;
            if (ev.kind == TacticalEventKind::PaintEntry && ev.frameIndex == 11) hasPaint = true;
            if (ev.kind == TacticalEventKind::OpenLook && ev.frameIndex == 19) hasOpen = true;
        }
        Checker c;
        c.add("ScreenClose @ f5", hasScreen, hasScreen ? "found" : "missing");
        c.add("PaintEntry @ f11", hasPaint, hasPaint ? "found" : "missing");
        c.add("OpenLook @ f19", hasOpen, hasOpen ? "found" : "missing");
        out.push_back(result("T-04", "TacticalAnalyzer: ScreenClose / PaintEntry / OpenLook events", c));
    }

    // T-05: Track::selectionId() keeps jersey-identified players continuous across raw ID switches
    {
        TacticalAnalyzer ta(fiba);
        std::vector<FrameTracks> seq;
        for (int i = 0; i < 6; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = i * 0.1;
            const int rawIdB = (i < 3) ? 186 : 235; // Tracker ID switches mid-shot while jersey stays "26"
            f.tracks = {
                makeCourtTrack(178, Team::A, 20.0f, 7.5f, "7"),
                makeCourtTrack(rawIdB, Team::B, 22.0f, 7.5f, "26")
            };
            seq.push_back(f);
        }
        const int sidA = seq[0].tracks[0].selectionId();
        const int sidB = seq[0].tracks[1].selectionId();
        const PairwiseSeries s = ta.buildPairwiseSeries(seq, 0, 5, sidA, sidB);
        Checker c;
        c.eq("continuous measured frames across ID switch", s.measuredFrames, 6);
        c.close("constant 2.0 m distance", s.medianMeasuredM, 2.0, 1e-4);
        out.push_back(result("T-05", "TacticalAnalyzer: Track::selectionId() continuity across ID switch", c));
    }

    // T-06: applyOverrides updates MetricEngine & computeMatchups without mutating base FrameTracks
    {
        TacticalAnalyzer ta(fiba);
        MetricEngine eng(fiba);
        FrameTracks base;
        base.frameIndex = 0;
        base.timeSec    = 0.0;
        base.tracks = {
            makeCourtTrack(1, Team::A, 20.0f, 3.0f, "7"),
            makeCourtTrack(2, Team::A, 20.0f, 7.5f, "20"),
            makeCourtTrack(3, Team::A, 22.0f, 12.0f, "24"),
            makeCourtTrack(4, Team::B, 22.0f, 3.0f, "26"),
            makeCourtTrack(5, Team::B, 22.0f, 7.5f, "31"),
            makeCourtTrack(6, Team::B, 24.0f, 7.5f, "5")
        };
        const FrameTracks snapshot = base;
        const TeamMetrics baseB = eng.team(base, Team::B, false);
        const int sidDef = base.tracks[3].selectionId();

        // Drag defender DAL #26 from (22, 3) to (22, 11.5) to close out on WAS #24
        const std::vector<WhatIfOverride> ovs = {{sidDef, {22.0f, 3.0f}, {22.0f, 11.5f}}};
        const FrameTracks edited = ta.applyOverrides(base, ovs);
        const TeamMetrics editB  = eng.team(edited, Team::B, false);
        const auto baseLinks     = ta.computeMatchups(base, Team::A, 3.5f);
        const auto editLinks     = ta.computeMatchups(edited, Team::A, 3.5f);

        float dist24Base = -1.f, dist24Edit = -1.f;
        const int sid24 = base.tracks[2].selectionId();
        for (const MatchupLink& lk : baseLinks) if (lk.offenseId == sid24) dist24Base = lk.distM;
        for (const MatchupLink& lk : editLinks) if (lk.offenseId == sid24) dist24Edit = lk.distM;

        Checker c;
        c.add("base FrameTracks unchanged", sameFrameTracks(base, snapshot), "immutable check");
        c.add("Team B area changed", std::fabs(editB.area - baseB.area) > 0.1f,
              num(baseB.area, 2) + " -> " + num(editB.area, 2));
        c.close("WAS #24 dist after closeout", dist24Edit, 0.5, 1e-4);
        c.add("closeout reduced matchup distance", dist24Edit < dist24Base - 3.0f,
              num(dist24Base, 2) + " -> " + num(dist24Edit, 2));
        out.push_back(result("T-06", "TacticalAnalyzer: non-destructive What-If override recomputation", c));
    }

    // T-07 (P1-6): OpenLook resets prevMeasured across estimated/invalid gaps
    {
        TacticalAnalyzer ta(fiba);
        std::vector<FrameTracks> seq;
        // f0: measured 1.5 m (< 3.5)
        // f1: estimated 2.0 m (gap)
        // f2: measured 4.5 m (>= 3.5) -> must NOT fire OpenLook across gap
        // f3: measured 2.0 m (< 3.5)
        // f4: measured 4.5 m (>= 3.5) -> MUST fire OpenLook at f4
        const float dists[5] = {1.5f, 2.0f, 4.5f, 2.0f, 4.5f};
        const bool  est[5]   = {false, true, false, false, false};
        for (int i = 0; i < 5; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = i * 0.1;
            f.tracks = {
                makeCourtTrack(1, Team::A, 20.0f, 7.5f, "7"),
                makeCourtTrack(2, Team::B, 20.0f + dists[i], 7.5f, "26", est[i])
            };
            seq.push_back(f);
        }
        const int sidA = seq[0].tracks[0].selectionId();
        const int sidB = seq[0].tracks[1].selectionId();
        const PairwiseSeries s = ta.buildPairwiseSeries(seq, 0, 4, sidA, sidB, 1.1f, 3.5f);
        int openAtF2 = 0, openAtF4 = 0, totalOpen = 0;
        for (const TacticalEvent& ev : s.events) {
            if (ev.kind != TacticalEventKind::OpenLook) continue;
            ++totalOpen;
            if (ev.frameIndex == 2) ++openAtF2;
            if (ev.frameIndex == 4) ++openAtF4;
        }
        Checker c;
        c.eq("no OpenLook across gap (f2)", openAtF2, 0);
        c.eq("OpenLook on consecutive measured crossing (f4)", openAtF4, 1);
        c.eq("total OpenLook events", totalOpen, 1);
        out.push_back(result("T-07", "TacticalAnalyzer: OpenLook resets across estimated/missing gap", c));
    }

    // T-08 (P1-6): PaintEntry 1-frame dropout inside paint does not trigger false entry
    {
        TacticalAnalyzer ta(fiba);
        TacticalConfig cfg;
        cfg.eventDebounceFrames = 1; // Ensure only the 3-state logic suppresses duplicate PaintEntry
        TacticalAnalyzer taNoDebounce(fiba, cfg);

        std::vector<FrameTracks> seq;
        // f0: outside paint (x=18)
        // f1..f4: inside right paint (x=24) -> 1 PaintEntry at f1
        // f5: player A missing (1-frame dropout)
        // f6..f9: inside right paint (x=24) -> must NOT re-trigger PaintEntry
        for (int i = 0; i < 10; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = i * 0.1;
            if (i != 5) {
                const float ax = (i == 0) ? 18.0f : 24.0f;
                f.tracks.push_back(makeCourtTrack(1, Team::A, ax, 7.5f, "7"));
            }
            f.tracks.push_back(makeCourtTrack(2, Team::B, 20.0f, 7.5f, "26"));
            seq.push_back(f);
        }
        const int sidA = seq[0].tracks[0].selectionId();
        const int sidB = seq[0].tracks[1].selectionId();
        const PairwiseSeries s = taNoDebounce.buildPairwiseSeries(seq, 0, 9, sidA, sidB);
        int paintCountA = 0, paintFrame = -1;
        for (const TacticalEvent& ev : s.events) {
            if (ev.kind == TacticalEventKind::PaintEntry && ev.actorId == sidA) {
                ++paintCountA;
                paintFrame = ev.frameIndex;
            }
        }
        Checker c;
        c.eq("PaintEntry count for A (dropout inside paint)", paintCountA, 1);
        c.eq("PaintEntry frame", paintFrame, 1);
        out.push_back(result("T-08", "TacticalAnalyzer: PaintEntry 1-frame dropout inside paint", c));
    }

    // T-09 (P1-6): buildSegments() accepts valid negative baseline rawX coordinates
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f; // splitMinRun=40, splitHold=18
        std::vector<FrameSummary> summaries;
        summaries.reserve(50);
        for (int i = 0; i < 50; ++i) {
            FrameSummary s;
            s.frameIndex   = i;
            s.timeSec      = static_cast<double>(i) / kFps;
            s.calibTrusted = true;
            s.countA       = 3;
            s.countB       = 3;
            if (i < 25) {
                // Slightly behind x=0 baseline (valid negative court X) -> left half (attackHalf=0)
                s.meanXA = -0.3f;
                s.meanXB = -0.1f;
                s.hoopDistLeftA  = 4.0f;
                s.hoopDistLeftB  = 2.0f;
                s.hoopDistRightA = 26.0f;
                s.hoopDistRightB = 26.0f;
            } else {
                // Right half (attackHalf=1)
                s.meanXA = 22.0f;
                s.meanXB = 24.0f;
                s.hoopDistLeftA  = 20.0f;
                s.hoopDistLeftB  = 22.0f;
                s.hoopDistRightA = 5.0f;
                s.hoopDistRightB = 3.0f;
            }
            summaries.push_back(s);
        }
        const auto segs = ta.buildSegments(summaries, kFps);
        Checker c;
        c.eq("segment count across negative-X to right-half flip", static_cast<int>(segs.size()), 2);
        if (segs.size() == 2) {
            c.eq("seg0 attackHalf", segs[0].attackHalf, 0);
            c.eq("seg1 attackHalf", segs[1].attackHalf, 1);
        }
        out.push_back(result("T-09", "TacticalAnalyzer: buildSegments handles negative baseline rawX", c));
    }

    // T-10 (P1-6): applyOverrides rejects NaN/Inf & invalid spec, and clears recoveredFoot
    {
        TacticalAnalyzer ta(fiba);
        FrameTracks base;
        base.frameIndex = 0;
        Track tr = makeCourtTrack(1, Team::A, 12.0f, 7.5f, "7", /*replayEst=*/true, /*occluded=*/true);
        tr.onCourt       = false;
        tr.visible       = false;
        tr.recoveredFoot = true;
        tr.lostSec       = 0.8f;
        base.tracks.push_back(tr);
        const int sid = tr.selectionId();

        // 1) Valid override clears recoveredFoot / occluded / replayEstimated
        const FrameTracks editedValid = ta.applyOverrides(
            base, {{sid, {12.0f, 7.5f}, {20.0f, 10.0f}}});
        // 2) NaN / Inf overrides must be skipped without clamping to maxX/maxY
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        const float kInf = std::numeric_limits<float>::infinity();
        const FrameTracks editedNonFinite = ta.applyOverrides(
            base, {{sid, {12.0f, 7.5f}, {kNaN, kInf}}});
        // 3) Invalid CourtSpec (zero length/width) must return unchanged copy
        TacticalAnalyzer taBadSpec(CourtSpec{});
        const FrameTracks editedBadSpec = taBadSpec.applyOverrides(
            base, {{sid, {12.0f, 7.5f}, {20.0f, 10.0f}}});

        Checker c;
        const Track& ev = editedValid.tracks[0];
        c.close("valid override x", ev.courtM.x, 20.0);
        c.close("valid override y", ev.courtM.y, 10.0);
        c.truth("valid override sets onCourt", ev.onCourt);
        c.truth("valid override sets visible", ev.visible);
        c.falsity("valid override clears occluded", ev.occluded);
        c.falsity("valid override clears replayEstimated", ev.replayEstimated);
        c.falsity("valid override clears recoveredFoot", ev.recoveredFoot);
        c.close("valid override resets lostSec", ev.lostSec, 0.0);

        const Track& en = editedNonFinite.tracks[0];
        c.close("NaN/Inf override rejected (x unchanged)", en.courtM.x, 12.0);
        c.close("NaN/Inf override rejected (y unchanged)", en.courtM.y, 7.5);
        c.truth("NaN/Inf override preserves recoveredFoot", en.recoveredFoot);

        const Track& eb = editedBadSpec.tracks[0];
        c.close("invalid spec override rejected (x unchanged)", eb.courtM.x, 12.0);
        c.close("invalid spec override rejected (y unchanged)", eb.courtM.y, 7.5);
        out.push_back(result("T-10", "TacticalAnalyzer: applyOverrides NaN/spec guards & clears recoveredFoot", c));
    }

    // T-11..T-17: Possession Recognition v2 (Phase 1 + Phase 2) unit tests

    // T-11: Regression test for v1 state-machine deadlock (<1.8s initial half -> 12s other half -> 12s back)
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        std::vector<FrameTracks> seq;
        std::vector<bool> trusted;
        // 0..11 (1.2s, < old 1.8s splitHold): right half (Team A perimeter offense)
        // 12..131 (12.0s): left half (Team B perimeter offense)
        // 132..251 (12.0s): right half (Team A perimeter offense)
        for (int i = 0; i < 252; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            const bool inLeft = (i >= 12 && i < 132);
            const float jitter = 0.25f * std::sin(static_cast<float>(i) * 0.3f);
            if (inLeft) {
                f.tracks = {
                    makeCourtTrack(1, Team::A, 3.2f, 6.0f + jitter),
                    makeCourtTrack(2, Team::A, 3.6f, 8.5f - jitter),
                    makeCourtTrack(3, Team::A, 4.0f, 7.5f),
                    makeCourtTrack(4, Team::B, 8.6f + jitter, 3.5f),
                    makeCourtTrack(5, Team::B, 9.0f, 7.5f + jitter),
                    makeCourtTrack(6, Team::B, 8.6f - jitter, 11.5f)
                };
                f.ball = ReplayBall{glm::vec2(8.8f + jitter, 7.5f), false};
            } else {
                f.tracks = {
                    makeCourtTrack(1, Team::A, 19.4f + jitter, 3.5f),
                    makeCourtTrack(2, Team::A, 19.0f, 7.5f + jitter),
                    makeCourtTrack(3, Team::A, 19.4f - jitter, 11.5f),
                    makeCourtTrack(4, Team::B, 24.4f, 6.0f + jitter),
                    makeCourtTrack(5, Team::B, 24.8f, 8.5f - jitter),
                    makeCourtTrack(6, Team::B, 24.0f, 7.5f)
                };
                f.ball = ReplayBall{glm::vec2(19.1f + jitter, 7.5f), false};
            }
            seq.push_back(f);
            trusted.push_back(true);
        }

        const auto segsLocked = ta.buildSegments(seq, trusted, kFps);
        SegmentBuildOptions optsUnlocked;
        optsUnlocked.enableDirectionLock = false;
        const auto segsUnlocked = ta.buildSegments(seq, trusted, kFps, optsUnlocked);

        int mixedLocked = 0, unkLocked = 0;
        for (const TacticalSegment& s : segsLocked) {
            if (s.attackHalf == -1) ++mixedLocked;
            if (s.offenseTeam == Team::Unknown) ++unkLocked;
        }
        int mixedUnlocked = 0, unkUnlocked = 0;
        for (const TacticalSegment& s : segsUnlocked) {
            if (s.attackHalf == -1) ++mixedUnlocked;
            if (s.offenseTeam == Team::Unknown) ++unkUnlocked;
        }

        Checker c;
        c.eq("locked segment count", static_cast<int>(segsLocked.size()), 2);
        c.eq("locked zero MIXED", mixedLocked, 0);
        c.eq("locked zero UNK", unkLocked, 0);
        if (segsLocked.size() == 2) {
            c.eq("locked seg0 half=0 (left)", segsLocked[0].attackHalf, 0);
            c.eq("locked seg0 offense=B", static_cast<int>(segsLocked[0].offenseTeam), static_cast<int>(Team::B));
            c.eq("locked seg1 half=1 (right)", segsLocked[1].attackHalf, 1);
            c.eq("locked seg1 offense=A", static_cast<int>(segsLocked[1].offenseTeam), static_cast<int>(Team::A));
        }
        c.eq("unlocked segment count", static_cast<int>(segsUnlocked.size()), 2);
        c.eq("unlocked zero MIXED", mixedUnlocked, 0);
        c.eq("unlocked zero UNK", unkUnlocked, 0);
        out.push_back(result("T-11", "Possession v2: deadlock regression (<1.8s initial half splits cleanly, 0 MIXED)", c));
    }

    // T-12: H1/H2 q3StartFrame direction swap lock & trailing backcourt outlier immunity
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        std::vector<FrameTracks> seq;
        std::vector<bool> trusted;
        // H1 (frames 0..179): Team A attacks Left (0), Team B attacks Right (1)
        //   0..59:   Left half, Team A offense (clean)
        //   60..119: Right half, Team B offense (clean)
        //   120..179: Left half, Team A offense WITH 1 trailing Team B defender left at x=25.0
        //             (would poison full-court hoopDistLeftB > hoopDistLeftA in v1, but frontHoopLeft ignores x>0.55*L!)
        // Halftime cutaway: frames 180..209 (untrusted)
        // H2 (frames 210..329, q3StartFrame=210): Teams SWAP hoops! Team A attacks Right (1), Team B attacks Left (0)
        //   210..269: Right half, Team A offense
        //   270..329: Left half, Team B offense
        for (int i = 0; i < 330; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            if (i >= 180 && i < 210) {
                seq.push_back(f);
                trusted.push_back(false);
                continue;
            }
            const float dy = 0.25f * std::sin(static_cast<float>(i) * 0.25f);
            if (i < 60) {
                // H1 Left: Team A perimeter offense, Team B shell defense
                f.tracks = {
                    makeCourtTrack(1, Team::A, 8.5f, 3.0f + dy),
                    makeCourtTrack(2, Team::A, 9.0f, 7.5f + dy),
                    makeCourtTrack(3, Team::A, 8.5f, 12.0f + dy),
                    makeCourtTrack(4, Team::B, 3.0f, 6.0f),
                    makeCourtTrack(5, Team::B, 3.5f, 7.5f),
                    makeCourtTrack(6, Team::B, 3.0f, 9.0f)
                };
                f.ball = ReplayBall{glm::vec2(8.8f, 7.5f + dy), false};
            } else if (i < 120) {
                // H1 Right: Team B perimeter offense, Team A shell defense
                f.tracks = {
                    makeCourtTrack(1, Team::A, 24.5f, 6.0f),
                    makeCourtTrack(2, Team::A, 24.0f, 7.5f),
                    makeCourtTrack(3, Team::A, 24.5f, 9.0f),
                    makeCourtTrack(4, Team::B, 19.0f, 3.0f + dy),
                    makeCourtTrack(5, Team::B, 18.5f, 7.5f + dy),
                    makeCourtTrack(6, Team::B, 19.0f, 12.0f + dy)
                };
                f.ball = ReplayBall{glm::vec2(18.8f, 7.5f + dy), false};
            } else if (i < 180) {
                // H1 Left: Team A offense, PLUS a trailing Team B backcourt cherry-picker at x=25.5
                f.tracks = {
                    makeCourtTrack(1, Team::A, 8.5f, 3.5f + dy),
                    makeCourtTrack(2, Team::A, 9.0f, 7.5f + dy),
                    makeCourtTrack(3, Team::A, 8.5f, 11.5f + dy),
                    makeCourtTrack(4, Team::B, 3.2f, 6.5f),
                    makeCourtTrack(5, Team::B, 3.4f, 8.5f),
                    makeCourtTrack(6, Team::B, 25.5f, 7.5f) // Outlier defender in backcourt
                };
                f.ball = ReplayBall{glm::vec2(8.7f, 7.5f + dy), false};
            } else if (i < 270) {
                // H2 Right (swapped): Team A perimeter offense, Team B shell defense
                f.tracks = {
                    makeCourtTrack(1, Team::A, 19.0f, 3.0f + dy),
                    makeCourtTrack(2, Team::A, 18.5f, 7.5f + dy),
                    makeCourtTrack(3, Team::A, 19.0f, 12.0f + dy),
                    makeCourtTrack(4, Team::B, 24.5f, 6.0f),
                    makeCourtTrack(5, Team::B, 24.0f, 7.5f),
                    makeCourtTrack(6, Team::B, 24.5f, 9.0f)
                };
                f.ball = ReplayBall{glm::vec2(18.8f, 7.5f + dy), false};
            } else {
                // H2 Left (swapped): Team B perimeter offense, Team A shell defense
                f.tracks = {
                    makeCourtTrack(1, Team::A, 3.0f, 6.0f),
                    makeCourtTrack(2, Team::A, 3.5f, 7.5f),
                    makeCourtTrack(3, Team::A, 3.0f, 9.0f),
                    makeCourtTrack(4, Team::B, 8.5f, 3.0f + dy),
                    makeCourtTrack(5, Team::B, 9.0f, 7.5f + dy),
                    makeCourtTrack(6, Team::B, 8.5f, 12.0f + dy)
                };
                f.ball = ReplayBall{glm::vec2(8.8f, 7.5f + dy), false};
            }
            seq.push_back(f);
            trusted.push_back(true);
        }

        SegmentBuildOptions opts;
        opts.q3StartFrame = 210;
        const auto segs = ta.buildSegments(seq, trusted, kFps, opts);

        // Find segments covering representative mid-frames: H1-outlier (f150), H2-right (f240), H2-left (f300).
        auto findCovering = [&](int frameIdx) -> const TacticalSegment* {
            for (const TacticalSegment& s : segs) {
                if (s.startFrame <= frameIdx && frameIdx <= s.endFrame) return &s;
            }
            return nullptr;
        };
        const TacticalSegment* sH1Left    = findCovering(30);
        const TacticalSegment* sH1Right   = findCovering(90);
        const TacticalSegment* sH1Outlier = findCovering(150);
        const TacticalSegment* sH2Right   = findCovering(240);
        const TacticalSegment* sH2Left    = findCovering(300);

        Checker c;
        c.truth("H1 left found & Team::A", sH1Left && sH1Left->attackHalf == 0 && sH1Left->offenseTeam == Team::A);
        c.truth("H1 right found & Team::B", sH1Right && sH1Right->attackHalf == 1 && sH1Right->offenseTeam == Team::B);
        c.truth("H1 outlier left stays Team::A", sH1Outlier && sH1Outlier->attackHalf == 0 && sH1Outlier->offenseTeam == Team::A);
        c.truth("H2 right swapped to Team::A", sH2Right && sH2Right->attackHalf == 1 && sH2Right->offenseTeam == Team::A);
        c.truth("H2 left swapped to Team::B", sH2Left && sH2Left->attackHalf == 0 && sH2Left->offenseTeam == Team::B);
        out.push_back(result("T-12", "Possession v2: H1/H2 q3StartFrame direction swap & backcourt outlier immunity", c));
    }

    // T-13: Backcourt ball-carrier transition unification (A holds ball in right half pushing left)
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        std::vector<FrameTracks> seq;
        std::vector<bool> trusted;
        // 0..59   (6.0s): Team B attacks right hoop (establishes L=A, R=B direction lock) + missed shot at right rim
        // 60..94  (3.5s): Team A rebounds in right half (x=24.5) and dribbles left to x=13.3 (-3.2 m/s)
        //                 holding ball cleanly (distA=0.25m, distB=2.6m), while players push left.
        // 95..214 (12.0s): Team A runs left-half set offense (A perimeter x~8.5, B shell x~3.5).
        for (int i = 0; i < 215; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            if (i < 60) {
                const float swingY = 3.2f * std::sin(static_cast<float>(i) * 0.09f);
                f.tracks = {
                    makeCourtTrack(1, Team::A, 24.4f, 6.0f + swingY * 0.25f),
                    makeCourtTrack(2, Team::A, 24.0f, 7.5f + swingY * 0.25f),
                    makeCourtTrack(3, Team::A, 24.4f, 9.0f + swingY * 0.25f),
                    makeCourtTrack(4, Team::B, 19.2f, 3.5f + swingY * 0.5f),
                    makeCourtTrack(5, Team::B, 18.6f, 7.5f + swingY),
                    makeCourtTrack(6, Team::B, 19.2f, 11.5f + swingY * 0.5f)
                };
                // Approach right rim on final 0.5s (missed shot -> rim cue activates turnover window)
                const glm::vec2 ballM = (i >= 55)
                                            ? glm::vec2(26.1f, 7.5f)
                                            : glm::vec2(18.9f, 7.5f + swingY);
                f.ball = ReplayBall{ballM, false};
            } else if (i < 95) {
                const float t = static_cast<float>(i - 60) / 34.f;
                const float carrierX = 24.5f - 11.2f * t; // 24.5 -> 13.3 (-3.29 m/s)
                f.tracks = {
                    makeCourtTrack(1, Team::A, carrierX, 7.5f),
                    makeCourtTrack(2, Team::A, carrierX - 1.5f, 3.5f),
                    makeCourtTrack(3, Team::A, carrierX - 1.5f, 11.5f),
                    makeCourtTrack(4, Team::B, carrierX - 2.6f, 6.0f),
                    makeCourtTrack(5, Team::B, carrierX - 2.8f, 9.0f),
                    makeCourtTrack(6, Team::B, std::min(27.5f, carrierX + 2.6f), 7.5f)
                };
                f.ball = ReplayBall{glm::vec2(carrierX - 0.25f, 7.5f), false};
            } else {
                const float swingY = 3.2f * std::sin(static_cast<float>(i - 95) * 0.09f);
                f.tracks = {
                    makeCourtTrack(1, Team::A, 8.6f, 3.5f + swingY * 0.5f),
                    makeCourtTrack(2, Team::A, 9.2f, 7.5f + swingY),
                    makeCourtTrack(3, Team::A, 8.6f, 11.5f + swingY * 0.5f),
                    makeCourtTrack(4, Team::B, 3.2f, 6.0f + swingY * 0.25f),
                    makeCourtTrack(5, Team::B, 3.6f, 7.5f + swingY * 0.25f),
                    makeCourtTrack(6, Team::B, 3.2f, 9.0f + swingY * 0.25f)
                };
                f.ball = ReplayBall{glm::vec2(9.0f, 7.5f + swingY), false};
            }
            seq.push_back(f);
            trusted.push_back(true);
        }

        const auto segs = ta.buildSegments(seq, trusted, kFps);
        const TacticalSegment* segPush = nullptr;
        for (const TacticalSegment& s : segs) {
            if (s.startFrame <= 75 && 75 <= s.endFrame) segPush = &s;
        }
        Checker c;
        c.eq("2 clean possessions (B right -> unified A push+left)", static_cast<int>(segs.size()), 2);
        c.truth("backcourt push @ f75 belongs to Team::A left possession",
                segPush && segPush->offenseTeam == Team::A && segPush->attackHalf == 0);
        if (segs.size() == 2) {
            c.eq("seg0 offense Team::B (right)", static_cast<int>(segs[0].offenseTeam), static_cast<int>(Team::B));
            c.eq("seg1 offense Team::A (left)", static_cast<int>(segs[1].offenseTeam), static_cast<int>(Team::A));
            c.truth("seg1 starts in backcourt near rebound (<= f70, well before midcourt f95)",
                    segs[1].startFrame <= 70);
            c.eq("seg1 covers frontcourt end", segs[1].endFrame, 214);
        }
        out.push_back(result("T-13", "Possession v2: backcourt ball-carrier push unifies into frontcourt possession", c));
    }

    // T-14: FreeThrow & DeadBall detection + post-FT rebound transition split
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        std::vector<FrameTracks> seq;
        std::vector<bool> trusted;
        // 0..59   (6.0s): Live moving offense (Team B attacks left hoop; establishes dir lock L=B, R=A)
        // 60..139 (8.0s): DeadBall stoppage (crowd stationary near midcourt, no ball -> >= 4.5s core)
        // 140..199 (6.0s): FreeThrow at right FT line (x = 28.0 - 5.8 = 22.2, y = 7.5), static ball & crowd
        // 200..214 (1.5s): FT shot misses at right rim (26.425, 7.5), Team B rebounds & begins push left
        // 215..289 (7.5s): Team B pushes & runs live moving offense in left half
        for (int i = 0; i < 290; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            if (i < 60) {
                const float swingY = 3.2f * std::sin(static_cast<float>(i) * 0.09f);
                const float shiftX = 1.0f * std::cos(static_cast<float>(i) * 0.09f);
                f.tracks = {
                    makeCourtTrack(1, Team::A, 3.2f, 6.0f + swingY * 0.25f),
                    makeCourtTrack(2, Team::A, 3.6f, 7.5f + swingY * 0.25f),
                    makeCourtTrack(3, Team::A, 3.2f, 9.0f + swingY * 0.25f),
                    makeCourtTrack(4, Team::B, 8.6f + shiftX, 3.5f + swingY * 0.5f),
                    makeCourtTrack(5, Team::B, 9.2f + shiftX, 7.5f + swingY),
                    makeCourtTrack(6, Team::B, 8.6f + shiftX, 11.5f + swingY * 0.5f)
                };
                f.ball = ReplayBall{glm::vec2(9.0f + shiftX, 7.5f + swingY), false};
            } else if (i < 140) {
                // DeadBall: completely stationary crowd near midcourt, no ball
                f.tracks = {
                    makeCourtTrack(1, Team::A, 13.5f, 6.0f),
                    makeCourtTrack(2, Team::A, 13.8f, 7.5f),
                    makeCourtTrack(3, Team::A, 13.5f, 9.0f),
                    makeCourtTrack(4, Team::B, 14.5f, 6.0f),
                    makeCourtTrack(5, Team::B, 14.2f, 7.5f),
                    makeCourtTrack(6, Team::B, 14.5f, 9.0f)
                };
            } else if (i < 200) {
                // FreeThrow at right FT circle (x = 22.2, y = 7.5)
                f.tracks = {
                    makeCourtTrack(1, Team::A, 22.0f, 7.5f),
                    makeCourtTrack(2, Team::A, 23.0f, 5.0f),
                    makeCourtTrack(3, Team::A, 23.0f, 10.0f),
                    makeCourtTrack(4, Team::B, 24.5f, 5.2f),
                    makeCourtTrack(5, Team::B, 24.5f, 9.8f),
                    makeCourtTrack(6, Team::B, 23.8f, 5.2f)
                };
                f.ball = ReplayBall{glm::vec2(22.2f, 7.5f), false};
            } else if (i < 215) {
                // Rim bounce + Team B defensive rebound & outlet push left
                const float t = static_cast<float>(i - 200) / 14.f;
                const float bx = (i < 206) ? (22.2f + 4.2f * (static_cast<float>(i - 200) / 5.f))
                                           : (25.5f - 10.0f * t);
                f.tracks = {
                    makeCourtTrack(1, Team::A, 22.0f - 4.0f * t, 7.5f),
                    makeCourtTrack(2, Team::A, 23.0f - 4.0f * t, 5.0f),
                    makeCourtTrack(3, Team::A, 23.0f - 4.0f * t, 10.0f),
                    makeCourtTrack(4, Team::B, bx - 0.25f, 7.5f),
                    makeCourtTrack(5, Team::B, bx - 2.0f, 4.5f),
                    makeCourtTrack(6, Team::B, bx - 2.0f, 10.5f)
                };
                f.ball = ReplayBall{glm::vec2(bx, 7.5f), false};
            } else {
                const float swingY = 3.2f * std::sin(static_cast<float>(i - 215) * 0.09f);
                const float shiftX = 1.0f * std::cos(static_cast<float>(i - 215) * 0.09f);
                f.tracks = {
                    makeCourtTrack(1, Team::A, 3.2f, 6.0f + swingY * 0.25f),
                    makeCourtTrack(2, Team::A, 3.6f, 7.5f + swingY * 0.25f),
                    makeCourtTrack(3, Team::A, 3.2f, 9.0f + swingY * 0.25f),
                    makeCourtTrack(4, Team::B, 8.6f + shiftX, 3.5f + swingY * 0.5f),
                    makeCourtTrack(5, Team::B, 9.2f + shiftX, 7.5f + swingY),
                    makeCourtTrack(6, Team::B, 8.6f + shiftX, 11.5f + swingY * 0.5f)
                };
                f.ball = ReplayBall{glm::vec2(9.0f + shiftX, 7.5f + swingY), false};
            }
            seq.push_back(f);
            trusted.push_back(true);
        }

        const auto segs = ta.buildSegments(seq, trusted, kFps);
        const TacticalSegment* segDead   = nullptr;
        const TacticalSegment* segFt     = nullptr;
        const TacticalSegment* segPostFt = nullptr;
        for (const TacticalSegment& s : segs) {
            if (s.startFrame <= 100 && 100 <= s.endFrame) segDead   = &s;
            if (s.startFrame <= 170 && 170 <= s.endFrame) segFt     = &s;
            if (s.startFrame <= 250 && 250 <= s.endFrame) segPostFt = &s;
        }

        Checker c;
        c.truth("DeadBall detected @ f100",
                segDead && segDead->kind == SegmentKind::DeadBall &&
                segDead->offenseTeam == Team::Unknown && segDead->possessionId == -1);
        c.truth("FreeThrow detected @ f170 (Team::A, half=1)",
                segFt && segFt->kind == SegmentKind::FreeThrow &&
                segFt->offenseTeam == Team::A && segFt->attackHalf == 1 && segFt->possessionId >= 1);
        c.truth("post-FT rebound splits to Team::B left possession @ f250",
                segPostFt && segPostFt != segFt &&
                segPostFt->offenseTeam == Team::B && segPostFt->attackHalf == 0 &&
                segFt && segPostFt->possessionId != segFt->possessionId);
        out.push_back(result("T-14", "Possession v2: FreeThrow & DeadBall classification + post-FT transition split", c));
    }

    // T-15: Logical possessionId linking across 3s cutaway (shared) vs 15s cutaway (new ID)
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        std::vector<FrameTracks> seq;
        std::vector<bool> trusted;
        // 0..39   (4.0s):  Right half Team A offense
        // 40..69  (3.0s):  Short cutaway (<= 6.0s) -> next segment MUST share possessionId & continuedFromPrev=true
        // 70..109 (4.0s):  Right half Team A offense (continuation)
        // 110..259 (15.0s): Long cutaway (> 6.0s) -> next segment MUST get a new possessionId & continuedFromPrev=false
        // 260..299 (4.0s): Right half Team A offense (new logical possession)
        for (int i = 0; i < 300; ++i) {
            FrameTracks f;
            f.frameIndex = i;
            f.timeSec    = static_cast<double>(i) / kFps;
            const bool isCut = (i >= 40 && i < 70) || (i >= 110 && i < 260);
            if (!isCut) {
                f.tracks = {
                    makeCourtTrack(1, Team::A, 19.0f, 3.5f),
                    makeCourtTrack(2, Team::A, 18.8f, 7.5f),
                    makeCourtTrack(3, Team::A, 19.0f, 11.5f),
                    makeCourtTrack(4, Team::B, 24.4f, 6.0f),
                    makeCourtTrack(5, Team::B, 24.6f, 7.5f),
                    makeCourtTrack(6, Team::B, 24.4f, 9.0f)
                };
                f.ball = ReplayBall{glm::vec2(18.9f, 7.5f), false};
            }
            seq.push_back(f);
            trusted.push_back(!isCut);
        }

        const auto segs = ta.buildSegments(seq, trusted, kFps);
        Checker c;
        c.eq("3 calibrated segments around 2 cutaways", static_cast<int>(segs.size()), 3);
        if (segs.size() == 3) {
            c.eq("seg0 possessionId=1", segs[0].possessionId, 1);
            c.falsity("seg0 continuedFromPrev=false", segs[0].continuedFromPrev);
            c.eq("seg1 shares possessionId=1 across 3s cutaway", segs[1].possessionId, 1);
            c.truth("seg1 continuedFromPrev=true", segs[1].continuedFromPrev);
            c.eq("seg2 starts new possessionId=2 after 15s cutaway", segs[2].possessionId, 2);
            c.falsity("seg2 continuedFromPrev=false", segs[2].continuedFromPrev);
        }
        out.push_back(result("T-15", "Possession v2: logical possessionId links 3s cutaway and separates 15s cutaway", c));
    }

    // T-16: Unlocked synthetic fallback (both halves favor Team::A -> anti-symmetry guard + Mode B Viterbi)
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        std::vector<FrameSummary> summaries;
        // 0..9   (1.0s): brief right-half stub (tests Mode B immunity to old deadlock)
        // 10..89 (8.0s): left half, Team A perimeter offense (hoopDistLeftA > B)
        // 90..169 (8.0s): right half, Team A perimeter offense (hoopDistRightA > B)
        for (int i = 0; i < 170; ++i) {
            FrameSummary s;
            s.frameIndex   = i;
            s.timeSec      = static_cast<double>(i) / kFps;
            s.calibTrusted = true;
            s.countA       = 3;
            s.countB       = 3;
            if (i >= 10 && i < 90) {
                s.meanXA = 8.5f;
                s.meanXB = 3.5f;
                s.hoopDistLeftA  = 7.5f;
                s.hoopDistLeftB  = 2.2f;
                s.hoopDistRightA = 18.5f;
                s.hoopDistRightB = 23.0f;
            } else {
                s.meanXA = 19.5f;
                s.meanXB = 24.5f;
                s.hoopDistLeftA  = 18.5f;
                s.hoopDistLeftB  = 23.0f;
                s.hoopDistRightA = 7.5f;
                s.hoopDistRightB = 2.2f;
            }
            summaries.push_back(s);
        }

        const auto segs = ta.buildSegments(summaries, kFps);
        Checker c;
        c.eq("2 unlocked half-court segments", static_cast<int>(segs.size()), 2);
        if (segs.size() == 2) {
            c.eq("seg0 attackHalf=0 (left)", segs[0].attackHalf, 0);
            c.eq("seg0 offense=Team::A (not flipped by bogus lock)", static_cast<int>(segs[0].offenseTeam), static_cast<int>(Team::A));
            c.eq("seg1 attackHalf=1 (right)", segs[1].attackHalf, 1);
            c.eq("seg1 offense=Team::A (not flipped by bogus lock)", static_cast<int>(segs[1].offenseTeam), static_cast<int>(Team::A));
        }
        out.push_back(result("T-16", "Possession v2: anti-symmetry guard & Mode B unlocked half-court Viterbi", c));
    }

    // T-17: Phase 2 SecondChance (OREB) split on >=24s possession vs no over-split on <22s possession
    {
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 10.f;
        auto makePossessionWithOreb = [&](int totalFrames, int rimStartF, int rimEndF, int resetStartF) {
            std::vector<FrameTracks> seq;
            std::vector<bool> trusted;
            seq.reserve(static_cast<std::size_t>(totalFrames));
            trusted.reserve(static_cast<std::size_t>(totalFrames));
            for (int i = 0; i < totalFrames; ++i) {
                FrameTracks f;
                f.frameIndex = i;
                f.timeSec    = static_cast<double>(i) / kFps;
                // Realistic slow perimeter ball/player swing (period ~7s, speed ~2 m/s >> DeadBall thresholds).
                const float phase  = static_cast<float>(i) * 0.09f;
                const float swingX = 1.0f * std::cos(phase);
                const float swingY = 3.2f * std::sin(phase);
                f.tracks = {
                    makeCourtTrack(1, Team::A, 19.2f + swingX, 3.5f + swingY * 0.4f),
                    makeCourtTrack(2, Team::A, 18.8f + swingX, 7.5f + swingY),
                    makeCourtTrack(3, Team::A, 19.2f + swingX, 11.5f + swingY * 0.4f),
                    makeCourtTrack(4, Team::B, 24.4f + swingX * 0.3f, 6.0f + swingY * 0.35f),
                    makeCourtTrack(5, Team::B, 24.8f + swingX * 0.3f, 7.5f + swingY * 0.35f),
                    makeCourtTrack(6, Team::B, 24.4f + swingX * 0.3f, 9.0f + swingY * 0.35f)
                };
                glm::vec2 ballM(19.4f + swingX, 7.5f + swingY); // Perimeter (~7.0 m from right rim at 26.425)
                if (i >= rimStartF && i <= rimEndF) {
                    ballM = glm::vec2(25.6f, 7.5f);             // Rim contact (~0.83 m <= 2.4 m)
                } else if (i > rimEndF && i < resetStartF) {
                    const float u = static_cast<float>(i - rimEndF) / static_cast<float>(resetStartF - rimEndF);
                    ballM = glm::vec2(25.0f - 2.0f * u, 7.5f);  // Rebound pull-out (1.4 m -> 3.4 m)
                } else if (i >= resetStartF) {
                    ballM = glm::vec2(20.2f + swingX, 7.5f + swingY); // Perimeter reset (~6.2 m >= 4.2 m)
                }
                f.ball = ReplayBall{ballM, false};
                seq.push_back(f);
                trusted.push_back(true);
            }
            return std::make_pair(seq, trusted);
        };

        // Case A: 30s possession (300 frames) with rim contact at 14s (f138..145) & reset at 16s (f160) -> MUST split
        const auto longClip  = makePossessionWithOreb(300, 138, 145, 160);
        const auto segsLong  = ta.buildSegments(longClip.first, longClip.second, kFps);

        // Case B: 20s possession (200 frames, < 22s) with rim contact at 10s (f98..105) & reset at 12s (f120) -> MUST NOT split
        const auto shortClip = makePossessionWithOreb(200, 98, 105, 120);
        const auto segsShort = ta.buildSegments(shortClip.first, shortClip.second, kFps);

        Checker c;
        c.eq("30s OREB splits into 2 segments", static_cast<int>(segsLong.size()), 2);
        if (segsLong.size() == 2) {
            c.eq("long seg0 kind=Possession", static_cast<int>(segsLong[0].kind), static_cast<int>(SegmentKind::Possession));
            c.eq("long seg1 kind=SecondChance", static_cast<int>(segsLong[1].kind), static_cast<int>(SegmentKind::SecondChance));
            c.eq("long seg1 shares possessionId", segsLong[1].possessionId, segsLong[0].possessionId);
            c.truth("long seg1 continuedFromPrev=true", segsLong[1].continuedFromPrev);
            c.truth("split near reset frame (~160)",
                    segsLong[1].startFrame >= 155 && segsLong[1].startFrame <= 170);
            c.eq("long seg0 offense=A", static_cast<int>(segsLong[0].offenseTeam), static_cast<int>(Team::A));
            c.eq("long seg1 offense=A", static_cast<int>(segsLong[1].offenseTeam), static_cast<int>(Team::A));
        }
        c.eq("20s possession NOT over-split", static_cast<int>(segsShort.size()), 1);
        if (segsShort.size() == 1) {
            c.eq("short seg0 kind=Possession", static_cast<int>(segsShort[0].kind), static_cast<int>(SegmentKind::Possession));
        }
        out.push_back(result("T-17", "Possession v2 (Phase 2): SecondChance OREB split on 30s & no over-split on 20s", c));
    }

    // T-18 (ADR-0012): autoSwapMinClipSec=600 condensed full-game halftime swap vs no false swap
    {
        const TacticalConfig defaultCfg;
        TacticalAnalyzer ta(fiba);
        constexpr float kFps = 2.f;
        constexpr int kFrames = 1400; // 700 s (>= 600 s condensed threshold, < old 1800 s threshold)

        auto buildHalfSummary = [&](int f, bool teamAAttacksRight, bool leftHalfActive) {
            FrameSummary s;
            s.frameIndex   = f;
            s.timeSec      = static_cast<double>(f) / kFps;
            s.calibTrusted = true;
            s.countA       = 4;
            s.countB       = 4;
            const bool aIsOffense = leftHalfActive ? !teamAAttacksRight : teamAAttacksRight;
            if (leftHalfActive) {
                s.meanXA = aIsOffense ? 8.5f : 3.5f;
                s.meanXB = aIsOffense ? 3.5f : 8.5f;
                s.hoopDistLeftA  = aIsOffense ? 7.6f : 2.3f;
                s.hoopDistLeftB  = aIsOffense ? 2.3f : 7.6f;
                s.hoopDistRightA = 20.0f;
                s.hoopDistRightB = 20.0f;
            } else {
                s.meanXA = aIsOffense ? 19.5f : 24.5f;
                s.meanXB = aIsOffense ? 24.5f : 19.5f;
                s.hoopDistLeftA  = 20.0f;
                s.hoopDistLeftB  = 20.0f;
                s.hoopDistRightA = aIsOffense ? 7.6f : 2.3f;
                s.hoopDistRightB = aIsOffense ? 2.3f : 7.6f;
            }
            return s;
        };

        // Case A: 700 s condensed full game with q3StartFrame == -1 (H1: A->left, H2: A->right)
        std::vector<FrameSummary> swapped;
        swapped.reserve(kFrames);
        for (int f = 0; f < kFrames; ++f) {
            const bool aAttacksRight = (f >= 700);
            const bool leftHalf      = ((f / 20) % 2 == 0); // 10 s alternating half-court possessions
            swapped.push_back(buildHalfSummary(f, aAttacksRight, leftHalf));
        }

        SegmentBuildOptions autoOpts;
        autoOpts.q3StartFrame = -1;
        const auto segsSwapped = ta.buildSegments(swapped, kFps, autoOpts);
        const auto spansBuilt  = ta.directionSpans();
        const auto spansDirect = ta.inferDirectionSpans(swapped, kFps, autoOpts);
        const auto qH1         = ta.queryTeamAAttacksPositiveX(150);
        const auto qH2         = ta.queryTeamAAttacksPositiveX(1200);

        // Case B: 700 s single-half clip (A->right throughout) must NOT false-swap
        std::vector<FrameSummary> steady;
        steady.reserve(kFrames);
        for (int f = 0; f < kFrames; ++f) {
            const bool leftHalf = ((f / 20) % 2 == 0);
            steady.push_back(buildHalfSummary(f, /*teamAAttacksRight=*/true, leftHalf));
        }
        TacticalAnalyzer taSteady(fiba);
        taSteady.buildSegments(steady, kFps, autoOpts);
        const auto spansSteady = taSteady.directionSpans();
        const auto qS1         = taSteady.queryTeamAAttacksPositiveX(150);
        const auto qS2         = taSteady.queryTeamAAttacksPositiveX(1200);

        Checker c;
        c.close("default autoSwapMinClipSec == 600 s", defaultCfg.autoSwapMinClipSec, 600.0, 1e-4);
        c.truth("swapped clip produced live segments", !segsSwapped.empty());
        c.eq("700 s condensed clip splits into 2 direction spans", static_cast<int>(spansBuilt.size()), 2);
        c.eq("inferDirectionSpans matches buildSegments span count", static_cast<int>(spansDirect.size()),
             static_cast<int>(spansBuilt.size()));
        if (spansBuilt.size() == 2) {
            c.truth("H1 & H2 spans both locked", spansBuilt[0].locked && spansBuilt[1].locked);
            c.truth("halftime boundary near midpoint (~700)",
                    spansBuilt[1].startFrame >= 560 && spansBuilt[1].startFrame <= 840);
        }
        c.truth("H1 query locked false (A attacks left)", qH1.has_value() && !(*qH1));
        c.truth("H2 query locked true (A attacks right)", qH2.has_value() && *qH2);
        c.eq("steady 700 s clip stays 1 span (no false swap)", static_cast<int>(spansSteady.size()), 1);
        c.truth("steady H1 & H2 both locked true",
                qS1.has_value() && *qS1 && qS2.has_value() && *qS2);
        out.push_back(result("T-18", "ADR-0012: autoSwapMinClipSec=600 condensed halftime swap & DirectionLock query", c));
    }

    // T-19 (ADR-0012): DirectionLock -> MetricEngine paint/three counts & hull inverse-rotation consistency
    {
        TacticalAnalyzer ta(fiba);
        MetricEngine eng(fiba);
        constexpr float kFps = 10.f;

        std::vector<FrameSummary> summaries;
        summaries.reserve(1200);
        for (int f = 0; f < 1200; ++f) {
            const bool aAttacksRight = (f < 600);
            const bool leftHalf      = ((f / 50) % 2 == 0);
            const bool aIsOffense    = leftHalf ? !aAttacksRight : aAttacksRight;
            FrameSummary s;
            s.frameIndex   = f;
            s.timeSec      = static_cast<double>(f) / kFps;
            s.calibTrusted = true;
            s.countA       = 4;
            s.countB       = 4;
            if (leftHalf) {
                s.meanXA = aIsOffense ? 8.5f : 3.5f;
                s.meanXB = aIsOffense ? 3.5f : 8.5f;
                s.hoopDistLeftA  = aIsOffense ? 7.6f : 2.3f;
                s.hoopDistLeftB  = aIsOffense ? 2.3f : 7.6f;
                s.hoopDistRightA = 20.0f;
                s.hoopDistRightB = 20.0f;
            } else {
                s.meanXA = aIsOffense ? 19.5f : 24.5f;
                s.meanXB = aIsOffense ? 24.5f : 19.5f;
                s.hoopDistLeftA  = 20.0f;
                s.hoopDistLeftB  = 20.0f;
                s.hoopDistRightA = aIsOffense ? 7.6f : 2.3f;
                s.hoopDistRightB = aIsOffense ? 2.3f : 7.6f;
            }
            summaries.push_back(s);
        }
        SegmentBuildOptions opts;
        opts.q3StartFrame = 600;
        ta.buildSegments(summaries, kFps, opts);

        auto unrotateHull = [&](const std::vector<glm::vec2>& hull, bool metricFlag) {
            std::vector<glm::vec2> court;
            court.reserve(hull.size());
            for (const glm::vec2& v : hull) {
                court.push_back(metricFlag ? v : glm::vec2(fiba.length - v.x, fiba.width - v.y));
            }
            return court;
        };
        auto maxHullErrToTracks = [](const std::vector<glm::vec2>& courtHull, const FrameTracks& ft, Team team) {
            float worst = 0.f;
            for (const glm::vec2& v : courtHull) {
                float best = 1e9f;
                for (const Track& tr : ft.tracks) {
                    if (tr.team != team) continue;
                    best = std::min(best, glm::distance(v, tr.courtM));
                }
                worst = std::max(worst, best);
            }
            return worst;
        };

        // H1 frame (f=100): Team A attacks right hoop (+x), Team B attacks left hoop (-x)
        FrameTracks fH1;
        fH1.frameIndex = 100;
        fH1.timeSec    = 10.0;
        fH1.tracks = {
            makeCourtTrack(1, Team::A, 24.5f, 6.2f), // Right paint
            makeCourtTrack(2, Team::A, 25.5f, 7.5f), // Right paint
            makeCourtTrack(3, Team::A, 24.5f, 8.8f), // Right paint
            makeCourtTrack(4, Team::A, 18.0f, 3.0f), // Outside right 3pt arc
            makeCourtTrack(5, Team::A, 18.0f, 12.0f),// Outside right 3pt arc
            makeCourtTrack(6, Team::B, 2.5f, 6.5f),  // Left paint
            makeCourtTrack(7, Team::B, 3.5f, 8.5f),  // Left paint
            makeCourtTrack(8, Team::B, 10.5f, 2.5f), // Outside left 3pt arc
            makeCourtTrack(9, Team::B, 10.5f, 7.5f), // Outside left 3pt arc
            makeCourtTrack(10, Team::B, 10.5f, 12.5f)// Outside left 3pt arc
        };
        const bool aPosH1   = ta.teamAAttacksPositiveX(100);
        const bool flagH1   = ta.metricEngineFlagForTeamA(100);
        const TeamMetrics mA1 = eng.team(fH1, Team::A, flagH1);
        const TeamMetrics mB1 = eng.team(fH1, Team::B, !flagH1);
        const float errA1 = maxHullErrToTracks(unrotateHull(mA1.hull, flagH1), fH1, Team::A);
        const float errB1 = maxHullErrToTracks(unrotateHull(mB1.hull, !flagH1), fH1, Team::B);
        const float wrongFlipErrA1 = maxHullErrToTracks(unrotateHull(mA1.hull, !flagH1), fH1, Team::A);

        // H2 frame (f=900): Halftime swap -> Team A attacks left hoop (-x), Team B attacks right hoop (+x)
        FrameTracks fH2;
        fH2.frameIndex = 900;
        fH2.timeSec    = 90.0;
        fH2.tracks = {
            makeCourtTrack(1, Team::A, 2.5f, 6.2f),  // Left paint
            makeCourtTrack(2, Team::A, 3.5f, 7.5f),  // Left paint
            makeCourtTrack(3, Team::A, 2.5f, 8.8f),  // Left paint
            makeCourtTrack(4, Team::A, 10.0f, 3.0f), // Outside left 3pt arc
            makeCourtTrack(5, Team::A, 10.0f, 12.0f),// Outside left 3pt arc
            makeCourtTrack(6, Team::B, 25.5f, 6.5f), // Right paint
            makeCourtTrack(7, Team::B, 24.5f, 8.5f), // Right paint
            makeCourtTrack(8, Team::B, 17.5f, 2.5f), // Outside right 3pt arc
            makeCourtTrack(9, Team::B, 17.5f, 7.5f), // Outside right 3pt arc
            makeCourtTrack(10, Team::B, 17.5f, 12.5f)// Outside right 3pt arc
        };
        const bool aPosH2   = ta.teamAAttacksPositiveX(900);
        const bool flagH2   = ta.metricEngineFlagForTeamA(900);
        const TeamMetrics mA2 = eng.team(fH2, Team::A, flagH2);
        const TeamMetrics mB2 = eng.team(fH2, Team::B, !flagH2);
        const float errA2 = maxHullErrToTracks(unrotateHull(mA2.hull, flagH2), fH2, Team::A);
        const float errB2 = maxHullErrToTracks(unrotateHull(mB2.hull, !flagH2), fH2, Team::B);

        Checker c;
        c.truth("H1 A attacks +x -> metricFlagA == false", aPosH1 && !flagH1);
        c.eq("H1 Team A paintCount", mA1.paintCount, 3);
        c.eq("H1 Team A threeCount", mA1.threeCount, 2);
        c.eq("H1 Team B paintCount", mB1.paintCount, 2);
        c.eq("H1 Team B threeCount", mB1.threeCount, 3);
        c.truth("H1 unrotated hulls match tracks (<= 1e-4 m)", errA1 < 1e-4f && errB1 < 1e-4f && !mA1.hull.empty());
        c.truth("mismatched flag would flip hull > 10 m", wrongFlipErrA1 > 10.f);
        c.truth("H2 A attacks -x -> metricFlagA == true", !aPosH2 && flagH2);
        c.eq("H2 Team A paintCount", mA2.paintCount, 3);
        c.eq("H2 Team A threeCount", mA2.threeCount, 2);
        c.eq("H2 Team B paintCount", mB2.paintCount, 2);
        c.eq("H2 Team B threeCount", mB2.threeCount, 3);
        c.truth("H2 unrotated hulls match tracks (<= 1e-4 m)", errA2 < 1e-4f && errB2 < 1e-4f && !mA2.hull.empty());
        out.push_back(result("T-19", "ADR-0012: DirectionLock -> MetricEngine paint/three & hull unrotation sync", c));
    }

    // B-01..B-06: BallContinuity (Layer 1) live-play ball occlusion tests
    auto makeSegment = [](int idx, int lo, int hi, double fps, Team off, SegmentKind kind) {
        TacticalSegment seg;
        seg.index       = idx;
        seg.startFrame  = lo;
        seg.endFrame    = hi;
        seg.startSec    = static_cast<double>(lo) / fps;
        seg.endSec      = static_cast<double>(hi) / fps;
        seg.offenseTeam = off;
        seg.kind        = kind;
        seg.calibrated  = true;
        return seg;
    };

    auto makeView = [](const std::vector<FrameTracks>& frames) -> FrameTracksView {
        return [&frames](int fi) -> const FrameTracks* {
            if (fi < 0 || fi >= static_cast<int>(frames.size())) return nullptr;
            return &frames[static_cast<std::size_t>(fi)];
        };
    };

    // B-01: Case 1 -- same-carrier 2.2 s moving occlusion across raw ID switch
    //       (constant selectionId() via jersey), internal 0.3 s carrier blink,
    //       CarrierHold tag, and 0.00 m endpoint seam error.
    {
        constexpr int    kFrames = 40;
        constexpr double kFps    = 10.0;
        std::vector<FrameTracks> frames(static_cast<std::size_t>(kFrames));
        std::vector<std::optional<ReplayBall>> rawBalls(static_cast<std::size_t>(kFrames));
        std::vector<std::uint8_t> trusted(static_cast<std::size_t>(kFrames), 1u);
        const std::vector<TacticalSegment> segs = {
            makeSegment(0, 0, kFrames - 1, kFps, Team::A, SegmentKind::Possession)
        };

        const int carrierSid = jerseySelectionId(Team::A, "7");
        const glm::vec2 offL(0.35f, 0.20f);
        const glm::vec2 offR(-0.25f, 0.10f);
        auto carrierPos = [](int f) -> glm::vec2 {
            return {8.0f + 0.30f * static_cast<float>(f),
                    5.0f + 0.10f * static_cast<float>(f)};
        };

        for (int f = 0; f < kFrames; ++f) {
            frames[static_cast<std::size_t>(f)].frameIndex = f;
            frames[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            const glm::vec2 cp = carrierPos(f);
            // Brief 3-frame internal carrier blink at f=18..20 (0.3 s <= 0.75 s)
            if (f < 18 || f > 20) {
                const int rawId = (f < 20) ? 10 : 99; // Raw tracker ID switches mid-occlusion
                frames[static_cast<std::size_t>(f)].tracks.push_back(
                    makeCourtTrack(rawId, Team::A, cp.x, cp.y, "7"));
            }
            // Distant defender 2.5 m away
            frames[static_cast<std::size_t>(f)].tracks.push_back(
                makeCourtTrack(20, Team::B, cp.x, cp.y + 2.5f, "26"));

            if (f <= 8) {
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{cp + offL, false, BallSource::Measured, -1};
            } else if (f >= 31) {
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{cp + offR, false, BallSource::Measured, -1};
            }
        }

        std::vector<std::optional<ReplayBall>> resolved;
        const BallContinuityStats st = BallContinuity::resolve(
            kFrames, kFps, fiba, rawBalls, trusted, segs, makeView(frames), resolved);

        Checker c;
        c.eq("case1SameCarrierGaps", st.case1SameCarrierGaps, 1);
        c.eq("case1Frames (2.2s @ 10fps)", st.case1Frames, 22);
        c.eq("filledCarrierHold", st.filledCarrierHold, 22);
        c.eq("filledInterpolated", st.filledInterpolated, 0);
        c.eq("rawLiveBallFrames", st.rawLiveBallFrames, 18);
        c.eq("resolvedLiveBallFrames", st.resolvedLiveBallFrames, 40);

        bool allCarrierHold = true;
        bool rawUntouched   = true;
        double maxFormulaErr = 0.0;
        for (int f = 0; f < kFrames; ++f) {
            const auto& r = resolved[static_cast<std::size_t>(f)];
            if (f >= 9 && f <= 30) {
                if (!r.has_value() ||
                    r->source != BallSource::CarrierHold ||
                    !r->interpolated ||
                    r->carrierSelectionId != carrierSid) {
                    allCarrierHold = false;
                } else {
                    const float u = static_cast<float>(f - 8) / 23.0f;
                    const glm::vec2 expPos = carrierPos(f) + (1.f - u) * offL + u * offR;
                    const double err = std::hypot(static_cast<double>(r->courtM.x - expPos.x),
                                                  static_cast<double>(r->courtM.y - expPos.y));
                    maxFormulaErr = std::max(maxFormulaErr, err);
                }
            } else if (r.has_value()) {
                rawUntouched = false;
            }
        }
        // Check 0.00 m endpoint seam consistency at fL=8->9 and fR=30->31.
        double seamErrL = 999.0;
        double seamErrR = 999.0;
        if (resolved[9].has_value() && resolved[30].has_value()) {
            const glm::vec2 off9  = resolved[9]->courtM - carrierPos(9);
            const glm::vec2 expOff9 = (22.f / 23.f) * offL + (1.f / 23.f) * offR;
            seamErrL = std::hypot(static_cast<double>(off9.x - expOff9.x),
                                  static_cast<double>(off9.y - expOff9.y));
            const glm::vec2 off30 = resolved[30]->courtM - carrierPos(30);
            const glm::vec2 expOff30 = (1.f / 23.f) * offL + (22.f / 23.f) * offR;
            seamErrR = std::hypot(static_cast<double>(off30.x - expOff30.x),
                                  static_cast<double>(off30.y - expOff30.y));
        }
        c.truth("all 9..30 CarrierHold with carrierSid", allCarrierHold);
        c.truth("raw frames untouched in outResolved", rawUntouched);
        c.close("max trajectory error across ID switch + blink (m)", maxFormulaErr, 0.0, 1e-4);
        c.close("left seam offset continuity error (m)", seamErrL, 0.0, 1e-4);
        c.close("right seam offset continuity error (m)", seamErrR, 0.0, 1e-4);
        out.push_back(result("B-01", "BallContinuity: Case 1 same-carrier 2.2s ID-switch CarrierHold & 0 seam err", c));
    }

    // B-02: Case 2 -- short 3-phase pass (0.9 s, A -> B) smooth curve + speed bound,
    //       plus 2-frame short flight fallback.
    {
        constexpr int    kFrames = 28;
        constexpr double kFps    = 10.0;
        std::vector<FrameTracks> frames(static_cast<std::size_t>(kFrames));
        std::vector<std::optional<ReplayBall>> rawBalls(static_cast<std::size_t>(kFrames));
        std::vector<std::uint8_t> trusted(static_cast<std::size_t>(kFrames), 1u);
        const std::vector<TacticalSegment> segs = {
            makeSegment(0, 0, kFrames - 1, kFps, Team::A, SegmentKind::Possession)
        };

        auto passerPos = [](int f) -> glm::vec2 {
            return {10.0f + 0.10f * static_cast<float>(f), 4.0f};
        };
        auto receiverPos = [](int f) -> glm::vec2 {
            return {18.0f, 11.0f - 0.10f * static_cast<float>(f)};
        };

        for (int f = 0; f < kFrames; ++f) {
            frames[static_cast<std::size_t>(f)].frameIndex = f;
            frames[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            const glm::vec2 pA = passerPos(f);
            const glm::vec2 pB = receiverPos(f);
            frames[static_cast<std::size_t>(f)].tracks = {
                makeCourtTrack(1, Team::A, pA.x, pA.y, "7"),
                makeCourtTrack(2, Team::A, pB.x, pB.y, "24")
            };
            if (f <= 5) {
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{pA + glm::vec2(0.20f, 0.0f), false, BallSource::Measured, -1};
            } else if (f >= 15 && f <= 20) {
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{pB + glm::vec2(-0.20f, 0.0f), false, BallSource::Measured, -1};
            } else if (f >= 23) {
                // Separate 2-frame flight gap at f=21..22 (cnt=2 < 6 -> Case2_ShortFlight)
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(20.0f, 8.0f), false, BallSource::Measured, -1};
            }
        }

        std::vector<std::optional<ReplayBall>> resolved;
        const BallContinuityConfig cfg;
        const BallContinuityStats st = BallContinuity::resolve(
            kFrames, kFps, fiba, rawBalls, trusted, segs, makeView(frames), resolved, cfg);

        const double maxAllowedStep = static_cast<double>(cfg.continuityStepSlackM) +
                                      static_cast<double>(cfg.continuityMaxSpeedMps) / kFps;
        double maxStepObs = 0.0;
        bool allInterpPass = true;
        glm::vec2 prevPt = rawBalls[5]->courtM;
        for (int f = 6; f <= 14; ++f) {
            const auto& r = resolved[static_cast<std::size_t>(f)];
            if (!r.has_value() ||
                r->source != BallSource::Interpolated ||
                !r->interpolated ||
                r->carrierSelectionId != -1) {
                allInterpPass = false;
                continue;
            }
            const double step = std::hypot(static_cast<double>(r->courtM.x - prevPt.x),
                                           static_cast<double>(r->courtM.y - prevPt.y));
            maxStepObs = std::max(maxStepObs, step);
            prevPt = r->courtM;
        }
        maxStepObs = std::max(maxStepObs,
                              std::hypot(static_cast<double>(rawBalls[15]->courtM.x - prevPt.x),
                                         static_cast<double>(rawBalls[15]->courtM.y - prevPt.y)));

        // fT1=8, fT2=12; f=6..8 follow passer, f=10 is exact smoothstep midpoint, f=12..14 follow receiver.
        const glm::vec2 p1 = passerPos(8) + glm::vec2(0.20f, 0.0f);
        const glm::vec2 p2 = receiverPos(12) + glm::vec2(-0.20f, 0.0f);
        const glm::vec2 midExp = 0.5f * (p1 + p2);

        Checker c;
        c.eq("case2ShortPassGaps", st.case2ShortPassGaps, 1);
        c.eq("case2ShortPassFrames", st.case2ShortPassFrames, 9);
        c.eq("case2ShortFlightGaps (2-frame flight)", st.case2ShortFlightGaps, 1);
        c.eq("case2ShortFlightFrames", st.case2ShortFlightFrames, 2);
        c.truth("pass 6..14 all Interpolated with sid=-1", allInterpPass);
        c.truth("maxStep <= continuity bound", maxStepObs <= maxAllowedStep);
        if (resolved[7].has_value() && resolved[10].has_value() && resolved[13].has_value()) {
            const glm::vec2 exp7  = passerPos(7) + glm::vec2(0.20f, 0.0f);
            const glm::vec2 exp13 = receiverPos(13) + glm::vec2(-0.20f, 0.0f);
            c.close("phase 1 @ f7 tracks passer x", resolved[7]->courtM.x, exp7.x, 1e-4);
            c.close("phase 2 @ f10 smoothstep midpoint x", resolved[10]->courtM.x, midExp.x, 1e-4);
            c.close("phase 2 @ f10 smoothstep midpoint y", resolved[10]->courtM.y, midExp.y, 1e-4);
            c.close("phase 3 @ f13 tracks receiver y", resolved[13]->courtM.y, exp13.y, 1e-4);
        }
        out.push_back(result("B-02", "BallContinuity: Case 2 short 3-phase pass (0.9s) & short-flight fallback", c));
    }

    // B-03: Case 3 -- mid-length (1.8 s) same-offense transfer CarrierHold(A) -> Interpolated -> CarrierHold(B),
    //       and rejection when receiver is a defender or neither carrier matches offenseTeam.
    {
        constexpr int    kFrames = 30;
        constexpr double kFps    = 10.0;
        auto runTransferClip = [&](Team teamL, Team teamR, Team segOffense,
                                   std::vector<std::optional<ReplayBall>>& outRes,
                                   int& outSidL, int& outSidR) -> BallContinuityStats {
            std::vector<FrameTracks> frames(static_cast<std::size_t>(kFrames));
            std::vector<std::optional<ReplayBall>> rawBalls(static_cast<std::size_t>(kFrames));
            std::vector<std::uint8_t> trusted(static_cast<std::size_t>(kFrames), 1u);
            const std::vector<TacticalSegment> segs = {
                makeSegment(0, 0, kFrames - 1, kFps, segOffense, SegmentKind::Possession)
            };
            outSidL = jerseySelectionId(teamL, "7");
            outSidR = jerseySelectionId(teamR, "24");
            for (int f = 0; f < kFrames; ++f) {
                frames[static_cast<std::size_t>(f)].frameIndex = f;
                frames[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
                const glm::vec2 pA(10.0f + 0.05f * static_cast<float>(f), 5.0f);
                const glm::vec2 pB(15.0f, 9.0f - 0.05f * static_cast<float>(f));
                frames[static_cast<std::size_t>(f)].tracks = {
                    makeCourtTrack(1, teamL, pA.x, pA.y, "7"),
                    makeCourtTrack(2, teamR, pB.x, pB.y, "24")
                };
                if (f <= 5) {
                    rawBalls[static_cast<std::size_t>(f)] =
                        ReplayBall{pA + glm::vec2(0.20f, 0.0f), false, BallSource::Measured, -1};
                } else if (f >= 24) {
                    rawBalls[static_cast<std::size_t>(f)] =
                        ReplayBall{pB + glm::vec2(-0.20f, 0.0f), false, BallSource::Measured, -1};
                }
            }
            return BallContinuity::resolve(
                kFrames, kFps, fiba, rawBalls, trusted, segs, makeView(frames), outRes);
        };

        std::vector<std::optional<ReplayBall>> resSameOff, resCrossTeam, resDefOnly;
        int sidA1 = -1, sidA2 = -1, unused1 = -1, unused2 = -1;
        const BallContinuityStats stOk = runTransferClip(Team::A, Team::A, Team::A, resSameOff, sidA1, sidA2);
        const BallContinuityStats stCross = runTransferClip(Team::A, Team::B, Team::A, resCrossTeam, unused1, unused2);
        const BallContinuityStats stDef = runTransferClip(Team::B, Team::B, Team::A, resDefOnly, unused1, unused2);

        // fM1 = 6 + round(0.38 * 17) = 12, fM2 = 6 + round(0.62 * 17) = 17
        bool phaseTagsOk = true;
        for (int f = 6; f <= 23; ++f) {
            const auto& r = resSameOff[static_cast<std::size_t>(f)];
            if (!r.has_value()) { phaseTagsOk = false; break; }
            if (f <= 12) {
                if (r->source != BallSource::CarrierHold || r->carrierSelectionId != sidA1) phaseTagsOk = false;
            } else if (f >= 17) {
                if (r->source != BallSource::CarrierHold || r->carrierSelectionId != sidA2) phaseTagsOk = false;
            } else {
                if (r->source != BallSource::Interpolated || r->carrierSelectionId != -1) phaseTagsOk = false;
            }
        }

        Checker c;
        c.eq("same-offense case3MidTransferGaps", stOk.case3MidTransferGaps, 1);
        c.eq("same-offense case3Frames", stOk.case3Frames, 18);
        c.eq("same-offense filledCarrierHold", stOk.filledCarrierHold, 14);
        c.eq("same-offense filledInterpolated", stOk.filledInterpolated, 4);
        c.truth("3-stage CarrierHold(A)->Interpolated->CarrierHold(B) tags", phaseTagsOk);
        c.eq("cross-team (A->B) 1.8s rejected", stCross.filledTotal, 0);
        c.eq("defense-only (B->B on A offense) 1.8s rejected", stDef.filledTotal, 0);
        out.push_back(result("B-03", "BallContinuity: Case 3 same-offense 1.8s transfer & cross-team/defense reject", c));
    }

    // B-04: Case 4 -- open-ended ShotStart / ShotEnd one-sided extension:
    //       (a) capped at 1.50 s on both ends, (b) stops when carrier vanishes > 0.20 s,
    //       (c) stops immediately at DeadBall boundary.
    {
        constexpr double kFps = 10.0;
        const int sidCarrier = jerseySelectionId(Team::A, "7");

        // Sub-case (a): 60 frames, balls only on 25..34 -> 15 frames backward (10..24) + 15 forward (35..49)
        std::vector<FrameTracks> framesA(60);
        std::vector<std::optional<ReplayBall>> rawA(60);
        std::vector<std::uint8_t> trustedA(60, 1u);
        const std::vector<TacticalSegment> segsA = {
            makeSegment(0, 0, 59, kFps, Team::A, SegmentKind::Possession)
        };
        for (int f = 0; f < 60; ++f) {
            framesA[static_cast<std::size_t>(f)].frameIndex = f;
            framesA[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            const float x = 10.0f + 0.10f * static_cast<float>(f);
            framesA[static_cast<std::size_t>(f)].tracks.push_back(
                makeCourtTrack(1, Team::A, x, 7.5f, "7"));
            if (f >= 25 && f <= 34) {
                rawA[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(x + 0.20f, 7.5f), false, BallSource::Measured, -1};
            }
        }
        std::vector<std::optional<ReplayBall>> resA;
        const BallContinuityStats stA = BallContinuity::resolve(
            60, kFps, fiba, rawA, trustedA, segsA, makeView(framesA), resA);

        bool capBoundsOk = true;
        for (int f = 0; f < 60; ++f) {
            const bool expectFilled = (f >= 10 && f <= 24) || (f >= 35 && f <= 49);
            const auto& r = resA[static_cast<std::size_t>(f)];
            if (r.has_value() != expectFilled) { capBoundsOk = false; break; }
            if (expectFilled && (r->source != BallSource::CarrierHold || r->carrierSelectionId != sidCarrier)) {
                capBoundsOk = false;
                break;
            }
        }

        // Sub-case (b): carrier vanishes after f=9 -> fills f=5..9 + 2 blink frames (10..11), stops at f=12
        std::vector<FrameTracks> framesB(30);
        std::vector<std::optional<ReplayBall>> rawB(30);
        std::vector<std::uint8_t> trustedB(30, 1u);
        const std::vector<TacticalSegment> segsB = {
            makeSegment(0, 0, 29, kFps, Team::A, SegmentKind::Possession)
        };
        for (int f = 0; f < 30; ++f) {
            framesB[static_cast<std::size_t>(f)].frameIndex = f;
            framesB[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            if (f <= 9) {
                framesB[static_cast<std::size_t>(f)].tracks.push_back(
                    makeCourtTrack(1, Team::A, 12.0f, 7.5f, "7"));
            }
            if (f <= 4) {
                rawB[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(12.2f, 7.5f), false, BallSource::Measured, -1};
            }
        }
        std::vector<std::optional<ReplayBall>> resB;
        const BallContinuityStats stB = BallContinuity::resolve(
            30, kFps, fiba, rawB, trustedB, segsB, makeView(framesB), resB);

        // Sub-case (c): DeadBall starts at f=10 -> stops cleanly at f=9 (5 frames filled, 0 DeadBall)
        std::vector<FrameTracks> framesC(30);
        std::vector<std::optional<ReplayBall>> rawC(30);
        std::vector<std::uint8_t> trustedC(30, 1u);
        const std::vector<TacticalSegment> segsC = {
            makeSegment(0, 0, 9, kFps, Team::A, SegmentKind::Possession),
            makeSegment(1, 10, 29, kFps, Team::Unknown, SegmentKind::DeadBall)
        };
        for (int f = 0; f < 30; ++f) {
            framesC[static_cast<std::size_t>(f)].frameIndex = f;
            framesC[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            framesC[static_cast<std::size_t>(f)].tracks.push_back(
                makeCourtTrack(1, Team::A, 12.0f, 7.5f, "7"));
            if (f <= 4) {
                rawC[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(12.2f, 7.5f), false, BallSource::Measured, -1};
            }
        }
        std::vector<std::optional<ReplayBall>> resC;
        const BallContinuityStats stC = BallContinuity::resolve(
            30, kFps, fiba, rawC, trustedC, segsC, makeView(framesC), resC);
        int deadHitsC = 0;
        for (int f = 10; f < 30; ++f) {
            if (resC[static_cast<std::size_t>(f)].has_value()) ++deadHitsC;
        }

        Checker c;
        c.eq("sub-case A case4BoundaryGaps", stA.case4BoundaryGaps, 2);
        c.eq("sub-case A case4Frames (1.5s cap each end)", stA.case4Frames, 30);
        c.truth("sub-case A exact [10..24] & [35..49] CarrierHold", capBoundsOk);
        c.eq("sub-case B stops after 0.2s carrier vanish (7 frames)", stB.case4Frames, 7);
        c.falsity("sub-case B f=12 empty after vanish", resB[12].has_value());
        c.eq("sub-case C stops at DeadBall boundary (5 frames)", stC.case4Frames, 5);
        c.eq("sub-case C DeadBall hits", deadHitsC, 0);
        c.eq("sub-case C deadBallSkipped", stC.deadBallSkipped, 20);
        out.push_back(result("B-04", "BallContinuity: Case 4 boundary 1.5s cap, vanish stop & DeadBall stop", c));
    }

    // B-05: Anti-hallucination hard boundaries:
    //       DeadBall 0 hits, untrusted 0 hits, teleport chord rejected, raw balls never overwritten,
    //       and mid-gap carrier teleport caught by checkContinuity().
    {
        constexpr int    kFrames = 80;
        constexpr double kFps    = 10.0;
        std::vector<FrameTracks> frames(static_cast<std::size_t>(kFrames));
        std::vector<std::optional<ReplayBall>> rawBalls(static_cast<std::size_t>(kFrames));
        std::vector<std::uint8_t> trusted(static_cast<std::size_t>(kFrames), 1u);
        const std::vector<TacticalSegment> segs = {
            makeSegment(0, 0, 19, kFps, Team::A, SegmentKind::Possession),
            makeSegment(1, 20, 39, kFps, Team::Unknown, SegmentKind::DeadBall),
            makeSegment(2, 40, 79, kFps, Team::A, SegmentKind::Possession)
        };

        for (int f = 0; f < kFrames; ++f) {
            frames[static_cast<std::size_t>(f)].frameIndex = f;
            frames[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            frames[static_cast<std::size_t>(f)].tracks.push_back(
                makeCourtTrack(1, Team::A, 12.0f, 7.5f, "7"));
            if (f >= 50 && f <= 59) {
                trusted[static_cast<std::size_t>(f)] = 0u; // Untrusted cutaway
                continue;
            }
            if (f >= 20 && f <= 39) continue; // DeadBall gap
            if (f == 5 || f == 6) continue;   // 2-frame gap with super-speed teleport at f=7
            if (f == 7) {
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(27.0f, 14.0f), false, BallSource::Measured, -1};
            } else {
                rawBalls[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(12.1f, 7.5f), false, BallSource::Measured, -1};
            }
        }

        const auto rawSnapshot = rawBalls;
        std::vector<std::optional<ReplayBall>> resolved;
        const BallContinuityStats st = BallContinuity::resolve(
            kFrames, kFps, fiba, rawBalls, trusted, segs, makeView(frames), resolved);

        int deadHits = 0, untrustedHits = 0, rawOverwrites = 0, teleportHits = 0;
        for (int f = 0; f < kFrames; ++f) {
            const bool filled = resolved[static_cast<std::size_t>(f)].has_value();
            if (f >= 20 && f <= 39 && filled) ++deadHits;
            if (f >= 50 && f <= 59 && filled) ++untrustedHits;
            if ((f == 5 || f == 6) && filled) ++teleportHits;
            if (rawBalls[static_cast<std::size_t>(f)].has_value() && filled) ++rawOverwrites;
        }
        bool rawUnchanged = (rawBalls.size() == rawSnapshot.size());
        for (std::size_t i = 0; rawUnchanged && i < rawBalls.size(); ++i) {
            if (rawBalls[i].has_value() != rawSnapshot[i].has_value()) rawUnchanged = false;
            else if (rawBalls[i].has_value() &&
                     (rawBalls[i]->courtM.x != rawSnapshot[i]->courtM.x ||
                      rawBalls[i]->courtM.y != rawSnapshot[i]->courtM.y)) {
                rawUnchanged = false;
            }
        }

        // Continuity rejection check: 1.5 s same-carrier gap where carrier teleports 12 m in 1 frame mid-gap.
        constexpr int kContFrames = 25;
        std::vector<FrameTracks> contFrames(kContFrames);
        std::vector<std::optional<ReplayBall>> contRaw(kContFrames);
        std::vector<std::uint8_t> contTrusted(kContFrames, 1u);
        const std::vector<TacticalSegment> contSegs = {
            makeSegment(0, 0, kContFrames - 1, kFps, Team::A, SegmentKind::Possession)
        };
        for (int f = 0; f < kContFrames; ++f) {
            contFrames[static_cast<std::size_t>(f)].frameIndex = f;
            contFrames[static_cast<std::size_t>(f)].timeSec    = static_cast<double>(f) / kFps;
            const float px = (f <= 12) ? 8.0f : 20.0f; // 12 m single-frame jump at f=12->13
            contFrames[static_cast<std::size_t>(f)].tracks.push_back(
                makeCourtTrack(1, Team::A, px, 7.5f, "7"));
            if (f <= 4) {
                contRaw[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(8.1f, 7.5f), false, BallSource::Measured, -1};
            } else if (f >= 20) {
                contRaw[static_cast<std::size_t>(f)] =
                    ReplayBall{glm::vec2(20.1f, 7.5f), false, BallSource::Measured, -1};
            }
        }
        std::vector<std::optional<ReplayBall>> contRes;
        const BallContinuityStats stCont = BallContinuity::resolve(
            kContFrames, kFps, fiba, contRaw, contTrusted, contSegs, makeView(contFrames), contRes);

        Checker c;
        c.eq("DeadBall filled frames", deadHits, 0);
        c.eq("deadBallSkipped", st.deadBallSkipped, 20);
        c.eq("untrusted filled frames", untrustedHits, 0);
        c.eq("super-speed teleport chord filled frames", teleportHits, 0);
        c.eq("existing raw balls overwritten", rawOverwrites, 0);
        c.eq("total filled on anti-hallucination clip", st.filledTotal, 0);
        c.truth("rawBalls immutable", rawUnchanged);
        c.eq("mid-gap jump rejectedContinuityGaps", stCont.rejectedContinuityGaps, 1);
        c.eq("mid-gap jump filledTotal", stCont.filledTotal, 0);
        out.push_back(result("B-05", "BallContinuity: anti-hallucination guards (DeadBall/untrusted/teleport/immutability)", c));
    }

    // B-06: Empty inputs, invalid CourtSpec/fps, mismatched buffers, null frameView,
    //       and repeatability / fixed-point idempotency.
    {
        std::vector<std::optional<ReplayBall>> outEmpty, outNeg, outBadSpec, outBadFps, outNullView;
        const std::vector<std::optional<ReplayBall>> emptyRaw;
        const std::vector<std::uint8_t> emptyTrust;
        const std::vector<TacticalSegment> emptySegs;

        const BallContinuityStats stEmpty = BallContinuity::resolve(
            0, 30.0, fiba, emptyRaw, emptyTrust, emptySegs, FrameTracksView{}, outEmpty);
        const BallContinuityStats stNeg = BallContinuity::resolve(
            -5, 30.0, fiba, emptyRaw, emptyTrust, emptySegs, FrameTracksView{}, outNeg);

        std::vector<std::optional<ReplayBall>> shortRaw(10);
        shortRaw[0] = ReplayBall{glm::vec2(10.0f, 7.5f), false, BallSource::Measured, -1};
        shortRaw[4] = ReplayBall{glm::vec2(12.0f, 7.5f), false, BallSource::Measured, -1};
        const std::vector<std::uint8_t> shortTrust(8, 1u); // Shorter than totalFrames=20

        const BallContinuityStats stBadSpec = BallContinuity::resolve(
            20, 30.0, CourtSpec{}, shortRaw, shortTrust, emptySegs, FrameTracksView{}, outBadSpec);
        const BallContinuityStats stBadFps = BallContinuity::resolve(
            20, 0.0, fiba, shortRaw, shortTrust, emptySegs, FrameTracksView{}, outBadFps);
        const BallContinuityStats stNullView = BallContinuity::resolve(
            20, 10.0, fiba, shortRaw, shortTrust, emptySegs, FrameTracksView{}, outNullView);

        // Determinism & fixed-point idempotency:
        // Run 1 and Run 2 (overwriting pre-populated junk) produce bitwise identical results;
        // Run 3 feeding (raw || resolved) produces 0 new fills.
        std::vector<std::optional<ReplayBall>> run1;
        std::vector<std::optional<ReplayBall>> run2(20, ReplayBall{glm::vec2(1.f, 1.f), true, BallSource::CarrierHold, 999});
        const BallContinuityStats stR1 = BallContinuity::resolve(
            20, 10.0, fiba, shortRaw, shortTrust, emptySegs, FrameTracksView{}, run1);
        const BallContinuityStats stR2 = BallContinuity::resolve(
            20, 10.0, fiba, shortRaw, shortTrust, emptySegs, FrameTracksView{}, run2);

        bool identicalRuns = (run1.size() == run2.size()) && (stR1.filledTotal == stR2.filledTotal);
        std::vector<std::optional<ReplayBall>> mergedRaw(20);
        for (std::size_t i = 0; i < 20; ++i) {
            if (run1[i].has_value() != run2[i].has_value()) {
                identicalRuns = false;
            } else if (run1[i].has_value()) {
                if (run1[i]->courtM.x != run2[i]->courtM.x ||
                    run1[i]->courtM.y != run2[i]->courtM.y ||
                    run1[i]->source != run2[i]->source ||
                    run1[i]->carrierSelectionId != run2[i]->carrierSelectionId) {
                    identicalRuns = false;
                }
            }
            if (i < shortRaw.size() && shortRaw[i].has_value()) mergedRaw[i] = shortRaw[i];
            else mergedRaw[i] = run1[i];
        }
        std::vector<std::optional<ReplayBall>> run3;
        const BallContinuityStats stR3 = BallContinuity::resolve(
            20, 10.0, fiba, mergedRaw, shortTrust, emptySegs, FrameTracksView{}, run3);

        Checker c;
        c.truth("empty input -> empty outResolved", outEmpty.empty() && stEmpty.filledTotal == 0);
        c.finite("empty elapsedMs finite", stEmpty.elapsedMs);
        c.truth("negative totalFrames -> empty outResolved", outNeg.empty() && stNeg.filledTotal == 0);
        c.eq("invalid CourtSpec -> 0 fills", stBadSpec.filledTotal, 0);
        c.eq("invalid CourtSpec out size", static_cast<int>(outBadSpec.size()), 20);
        c.eq("invalid fps=0 -> 0 fills", stBadFps.filledTotal, 0);
        c.eq("null frameView short flight fills 3 frames (f1..f3)", stNullView.filledTotal, 3);
        c.eq("null frameView case2ShortFlightGaps", stNullView.case2ShortFlightGaps, 1);
        c.truth("repeated resolve() clears stale outResolved & is bitwise deterministic", identicalRuns);
        c.eq("fixed-point idempotency (second pass on merged balls -> 0 fills)", stR3.filledTotal, 0);
        out.push_back(result("B-06", "BallContinuity: empty/invalid spec & fps guards, null view & idempotency", c));
    }

    // M-19: MetricEngine::stepDistance() matches team().distanceCovered bit-for-bit
    // across normal sequences, <3 player gaps, and halftime direction flips.
    {
        MetricEngine fullEng(fiba);
        MetricEngine fastEng(fiba);
        Checker c;

        bool allExact = true;
        float lastDistA = 0.f;
        float postFlipDistA = 0.f;
        for (int fi = 0; fi < 12; ++fi) {
            FrameTracks ft;
            ft.frameIndex = fi;
            ft.timeSec    = static_cast<double>(fi) / 30.0;
            const bool dropToTwo = (fi == 4);
            const int count = dropToTwo ? 2 : 4;
            for (int k = 0; k < count; ++k) {
                Track tr = makeTrack(A(100 + k, 4.f + static_cast<float>(fi) * 0.5f + static_cast<float>(k),
                                       3.f + static_cast<float>(k) * 2.f));
                ft.tracks.push_back(tr);
            }
            const bool aPos = (fi < 8);
            const TeamMetrics tm = fullEng.team(ft, Team::A, aPos);
            const float fastDist = fastEng.stepDistance(ft, Team::A, aPos);
            if (std::fabs(tm.distanceCovered - fastDist) > 1e-6f) allExact = false;
            if (fi == 7) lastDistA = fastDist;
            if (fi == 8) postFlipDistA = fastDist;
        }
        c.truth("stepDistance matches team().distanceCovered across 12 frames incl. <3 gap & flip", allExact);
        c.truth("accumulated distance before direction flip > 2.5 m", lastDistA > 2.5f);
        c.close("direction flip resets distance to 0.0 m", postFlipDistA, 0.0, 1e-6);
        out.push_back(result("M-19", "MetricEngine::stepDistance matches team().distanceCovered without hull alloc", c));
    }

    return out;
}

std::string formatMetricsSelfTestReport(const std::vector<SelfTestResult>& results,
                                        const std::string& generatedAt) {
    const CourtSpec spec = fibaCourtSpec();  // Parameters used for self-test (real CourtSpec defaults to all zeros)
    int passed = 0;
    for (const SelfTestResult& r : results) {
        if (r.pass) ++passed;
    }

    std::ostringstream s;
    s << "BASKETVISION - METRICS SELF-TEST\n";
    s << "generated : " << generatedAt << "\n";
    s << "compiled  : " << __DATE__ << " " << __TIME__ << "\n";
    s << std::fixed << std::setprecision(3);
    s << "court spec: length=" << spec.length << " width=" << spec.width
      << " paint=" << spec.paintWidth << "x" << spec.paintDepth
      << " threeRadius=" << spec.threeRadius
      << " cornerThreeDist=" << spec.cornerThreeDist
      << " rimToBaseline=" << spec.rimToBaseline
      << "   (" << spec.name << ")\n";
    s << "coverage  : METRICS.md M-01..M-10 + M-11..M-19 + T-01..T-19 tactical + B-01..B-06 ball continuity\n\n";
    for (const SelfTestResult& r : results) {
        s << (r.pass ? "[PASS] " : "[FAIL] ") << r.id << "  " << r.title << "\n";
        s << "       " << r.detail << "\n";
    }
    s << "\nRESULT: " << passed << "/" << results.size()
      << (passed == static_cast<int>(results.size()) ? " PASS" : " FAIL") << "\n";
    return s.str();
}

} // namespace bv
