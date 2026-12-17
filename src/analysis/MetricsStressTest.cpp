#include "MetricsStressTest.h"

#include "MetricEngine.h"
#include "MetricsTestSpec.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace bv {
namespace {

constexpr double kTol = 1e-3;

std::string fmt(double v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(6) << v;
    return s.str();
}

Track makeTrack(int id, Team team, float x, float y) {
    Track t;
    t.id = id;
    t.team = team;
    t.courtM = glm::vec2(x, y);
    t.footPx = glm::vec2(x * 10.f + 1.f, y * 10.f + 2.f);
    t.box.x = x * 10.f;
    t.box.y = y * 10.f;
    t.box.width = 20.f;
    t.box.height = 60.f;
    t.confidence = 0.9f;
    t.onCourt = true;
    return t;
}

struct Reporter {
    int cases = 0;
    int failures = 0;
    int logged = 0;
    std::ostringstream detail;

    void fail(const std::string& what) {
        ++failures;
        if (logged < 12) {
            detail << "    ! " << what << "\n";
            ++logged;
        }
    }
    void check(bool cond, const std::string& what) {
        if (!cond) fail(what);
    }
};

bool finiteMetrics(const TeamMetrics& m) {
    return std::isfinite(m.width) && std::isfinite(m.depth) && std::isfinite(m.area) &&
           std::isfinite(m.spacing) && std::isfinite(m.compactness) &&
           std::isfinite(m.distanceCovered) && std::isfinite(m.centroid.x) &&
           std::isfinite(m.centroid.y);
}

bool zeroMetrics(const TeamMetrics& m) {
    return !m.valid && m.validCount == 0 && m.width == 0.f && m.depth == 0.f &&
           m.area == 0.f && m.spacing == 0.f && m.compactness == 0.f &&
           m.paintCount == 0 && m.threeCount == 0 && m.distanceCovered == 0.f &&
           m.hull.empty() && m.centroid.x == 0.f && m.centroid.y == 0.f;
}

// Independent "two straight segments + arc" implementation (isomorphic to the
// reference in MetricsSelfTest.cpp; intentionally rewritten here to cross-check
// the engine's OR criterion).
bool threeRef(double x, double y, const CourtSpec& s) {
    const double halfW = static_cast<double>(s.width) * 0.5;
    const double lateral = std::fabs(y - halfW);
    const double straight = halfW - static_cast<double>(s.cornerThreeDist);
    const double dx = x - static_cast<double>(s.rimToBaseline);
    const double r = static_cast<double>(s.threeRadius);
    const double r2 = r * r - straight * straight;
    if (straight <= 0.0 || r2 <= 0.0) return std::hypot(dx, lateral) >= r;
    const double junctionX = static_cast<double>(s.rimToBaseline) + std::sqrt(r2);
    // Straight segments only exist between baseline (x >= 0) and tangent; behind baseline, arc only.
    if (x >= 0.0 && x <= junctionX) return lateral >= straight;
    return std::hypot(dx, lateral) >= r;
}

} // namespace

StressResult runMetricsStressTest(unsigned seed, int randomSets, int gridProbes) {
    Reporter rep;
    std::mt19937 rng(seed);

    const CourtSpec spec = fibaCourtSpec();
    const double L = spec.length;
    const double W = spec.width;

    // Sampling range derived from CourtSpec (allows 1 m out-of-bounds; METRICS §3 keeps out-of-bounds points)
    std::uniform_real_distribution<float> ux(-1.0f, static_cast<float>(L) + 1.0f);
    std::uniform_real_distribution<float> uy(-1.0f, static_cast<float>(W) + 1.0f);
    std::uniform_int_distribution<int>    un(3, 8);

    MetricEngine eng(spec);

    // 1 + 2. Random point sets: direction invariance + convex hull consistency + numeric bounds
    int dirMismatch = 0;
    double dirMaxDiff = 0.0;
    for (int i = 0; i < randomSets; ++i) {
        const int n = un(rng);
        FrameTracks f;
        f.frameIndex = i;
        f.timeSec = static_cast<double>(i);
        f.tracks.reserve(n);
        std::vector<glm::dvec2> attackPos;
        attackPos.reserve(n);
        for (int k = 0; k < n; ++k) {
            const float x = ux(rng);
            const float y = uy(rng);
            f.tracks.push_back(makeTrack(k + 1, Team::A, x, y));
            attackPos.emplace_back(x, y);
        }

        const TeamMetrics pos = eng.team(f, Team::A, true);
        const TeamMetrics neg = eng.team(f, Team::A, false);
        ++rep.cases;

        rep.check(pos.valid && neg.valid, "random: valid must be true");
        rep.check(finiteMetrics(pos) && finiteMetrics(neg), "random: encountered NaN/Inf");
        rep.check(pos.validCount == n && neg.validCount == n, "random: validCount");

        const double d[5] = {
            std::fabs(static_cast<double>(pos.width) - neg.width),
            std::fabs(static_cast<double>(pos.depth) - neg.depth),
            std::fabs(static_cast<double>(pos.area) - neg.area),
            std::fabs(static_cast<double>(pos.spacing) - neg.spacing),
            std::fabs(static_cast<double>(pos.compactness) - neg.compactness)};
        for (double v : d) dirMaxDiff = std::max(dirMaxDiff, v);
        if (pos.width != neg.width || pos.depth != neg.depth || pos.area != neg.area ||
            pos.spacing != neg.spacing || pos.compactness != neg.compactness) {
            ++dirMismatch;
            if (dirMismatch <= 3) {
                std::ostringstream s;
                s << "dir mismatch set#" << i << " n=" << n << " |dW|=" << d[0]
                  << " |dD|=" << d[1] << " |dA|=" << d[2] << " |dS|=" << d[3]
                  << " |dC|=" << d[4];
                rep.fail(s.str());
            }
        }

        double minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
        for (const auto& p : attackPos) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
        }
        const double bw = maxX - minX;
        const double bh = maxY - minY;
        const double diag = std::hypot(bw, bh);

        rep.check(pos.width >= 0.f && pos.depth >= 0.f, "random: negative width/depth");
        rep.check(pos.area >= 0.f, "random: negative area");
        rep.check(pos.spacing >= 0.f && pos.compactness >= 0.f, "random: negative spacing/compactness");
        // width is the y-axis span; depth is the x-axis span
        rep.check(pos.width <= bh + kTol, "random: WIDTH exceeds bounding box");
        rep.check(pos.depth <= bw + kTol, "random: DEPTH exceeds bounding box");
        rep.check(pos.area <= bw * bh + kTol, "random: AREA exceeds bounding box area");
        rep.check(pos.spacing <= diag + kTol, "random: SPACING exceeds diagonal");
        rep.check(pos.compactness <= diag + kTol, "random: COMPACTNESS exceeds diagonal");
        rep.check(pos.paintCount >= 0 && pos.paintCount <= n, "random: PAINT out of bounds");
        rep.check(pos.threeCount >= 0 && pos.threeCount <= n, "random: THREE out of bounds");
        rep.check(static_cast<int>(pos.hull.size()) <= n, "random: hull vertex count exceeds input size");

        // Hull vertices must come from input points (compared in attacking-frame coordinates)
        for (const glm::vec2& h : pos.hull) {
            bool found = false;
            for (const auto& p : attackPos) {
                if (std::fabs(static_cast<double>(h.x) - p.x) <= 1e-4 &&
                    std::fabs(static_cast<double>(h.y) - p.y) <= 1e-4) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                rep.fail("random: hull vertex not found in input point set");
                break;
            }
        }
    }

    // 3. Degenerate inputs: 0/1/2 players, all coincident, NaN/Inf, huge coordinates
    {
        FrameTracks empty;
        empty.frameIndex = 0;
        ++rep.cases;
        rep.check(zeroMetrics(eng.team(empty, Team::A, true)), "empty: expected all zeros");
        rep.check(!eng.hasEnoughPlayers(empty, Team::A), "empty: hasEnoughPlayers expected false");
        rep.check(eng.player(empty, 1, true).distToCentroid == 0.f, "empty: player expected all zeros");
    }
    for (int n = 1; n <= 2; ++n) {
        FrameTracks f;
        f.frameIndex = 100 + n;
        for (int k = 0; k < n; ++k) f.tracks.push_back(makeTrack(k + 1, Team::A, 3.f * k, 2.f * k));
        ++rep.cases;
        rep.check(zeroMetrics(eng.team(f, Team::A, true)), "n<3: expected all zeros");
        rep.check(!eng.hasEnoughPlayers(f, Team::A), "n<3: hasEnoughPlayers expected false");
    }
    {
        FrameTracks f;
        f.frameIndex = 200;
        for (int k = 0; k < 5; ++k) f.tracks.push_back(makeTrack(k + 1, Team::A, 7.25f, 8.5f));
        const TeamMetrics m = eng.team(f, Team::A, true);
        ++rep.cases;
        rep.check(m.valid, "all-same: valid");
        rep.check(m.width == 0.f && m.depth == 0.f && m.area == 0.f, "all-same: geometry expected 0");
        rep.check(m.spacing == 0.f && m.compactness == 0.f, "all-same: spacing/compactness expected 0");
        rep.check(finiteMetrics(m), "all-same: NaN");
    }
    {
        FrameTracks f;
        f.frameIndex = 201;
        f.tracks.push_back(makeTrack(1, Team::A, 1.f, 1.f));
        f.tracks.push_back(makeTrack(2, Team::A, 2.f, 2.f));
        f.tracks.push_back(makeTrack(3, Team::A, std::numeric_limits<float>::quiet_NaN(), 3.f));
        ++rep.cases;
        // NaN point is filtered out -> only 2 left -> invalid, and must never crash
        const TeamMetrics m = eng.team(f, Team::A, true);
        rep.check(zeroMetrics(m), "nan: NaN coordinate must be filtered and zero out metrics");
        rep.check(!eng.hasEnoughPlayers(f, Team::A), "nan: hasEnoughPlayers expected false");
    }
    {
        FrameTracks f;
        f.frameIndex = 202;
        for (int k = 0; k < 4; ++k) {
            f.tracks.push_back(makeTrack(k + 1, Team::A, 1e6f + 2.f * k, 1e6f + 3.f * k));
        }
        const TeamMetrics m = eng.team(f, Team::A, true);
        ++rep.cases;
        rep.check(finiteMetrics(m), "huge: 1e6 coordinates must not produce Inf/NaN");
        rep.check(m.valid, "huge: valid");
    }

    // 4. Three-point line: fine-grid point-by-point cross-check
    int gridCases = 0;
    int gridMismatch = 0;
    std::ostringstream gridDetail;
    const int ixMax = 2 * static_cast<int>(L + 1.0);   // x: -1 .. L+1, step 0.5
    const int iyMax = 4 * static_cast<int>(W + 1.0);   // y: -0.25 .. W+1, step 0.25
    for (int ix = -2; ix <= ixMax && gridCases < gridProbes; ++ix) {
        for (int iy = -1; iy <= iyMax && gridCases < gridProbes; ++iy) {
            const float x = 0.5f * static_cast<float>(ix);
            const float y = 0.25f * static_cast<float>(iy);
            FrameTracks f;
            f.frameIndex = 1000 + gridCases;
            for (int k = 0; k < 3; ++k) f.tracks.push_back(makeTrack(k + 1, Team::A, x, y));
            const bool engineThree = (eng.team(f, Team::A, true).threeCount == 3);
            const bool refThree = threeRef(x, y, spec);
            ++gridCases;
            if (engineThree != refThree) {
                ++gridMismatch;
                if (gridMismatch <= 3) {
                    gridDetail << "    ! three mismatch (" << x << "," << y << ") engine="
                               << (engineThree ? 1 : 0) << " ref=" << (refThree ? 1 : 0)
                               << "\n";
                }
            }
        }
    }
    rep.cases += gridCases;
    if (gridMismatch > 0) {
        rep.failures += gridMismatch;
        rep.detail << gridDetail.str();
    }

    // 5. DISTANCE: random motion sequence vs. hand-computed accumulation
    {
        std::uniform_real_distribution<float> step(-2.0f, 2.0f);
        for (int trial = 0; trial < 100; ++trial) {
            MetricEngine e(spec);
            const int n = 3 + (trial % 3);
            std::vector<glm::vec2> p;
            for (int k = 0; k < n; ++k) {
                p.emplace_back(static_cast<float>(k), static_cast<float>(W * 0.5));
            }
            std::vector<double> acc(n, 0.0);
            bool ok = true;

            for (int frame = 0; frame < 6; ++frame) {
                FrameTracks f;
                f.frameIndex = frame;
                f.timeSec = 0.1 * frame;
                for (int k = 0; k < n; ++k) {
                    f.tracks.push_back(makeTrack(k + 1, Team::A, p[k].x, p[k].y));
                }
                const TeamMetrics m = e.team(f, Team::A, true);
                const double expect =
                    std::accumulate(acc.begin(), acc.end(), 0.0) / static_cast<double>(n);
                if (std::fabs(static_cast<double>(m.distanceCovered) - expect) > 1e-4) ok = false;
                // Calling again on the same frame must not accumulate twice
                const TeamMetrics again = e.team(f, Team::A, true);
                if (again.distanceCovered != m.distanceCovered) ok = false;

                std::vector<glm::vec2> next(n);
                for (int k = 0; k < n; ++k) {
                    next[k] = glm::vec2(p[k].x + step(rng), p[k].y + step(rng));
                    acc[k] += std::hypot(static_cast<double>(next[k].x - p[k].x),
                                         static_cast<double>(next[k].y - p[k].y));
                }
                p.swap(next);
                ++rep.cases;
            }
            if (!ok) rep.fail("distance: mismatch vs manual sum or duplicate same-frame accumulation");
        }
    }

    // 6. player(): nearest teammate / nearest opponent vs. brute-force recomputation
    {
        for (int trial = 0; trial < 200; ++trial) {
            FrameTracks f;
            f.frameIndex = 5000 + trial;
            for (int k = 0; k < 4; ++k) {
                f.tracks.push_back(makeTrack(k + 1, Team::A, ux(rng), uy(rng)));
            }
            for (int k = 0; k < 4; ++k) {
                f.tracks.push_back(makeTrack(100 + k, Team::B, ux(rng), uy(rng)));
            }
            for (int k = 0; k < 4; ++k) {
                const int id = k + 1;
                const PlayerMetrics pm = eng.player(f, id, true);
                const glm::vec2 self = f.tracks[k].courtM;
                double mate = 1e9, opp = 1e9;
                for (int j = 0; j < 4; ++j) {
                    if (j == k) continue;
                    mate = std::min(mate, static_cast<double>(
                                             glm::distance(self, f.tracks[j].courtM)));
                }
                for (int j = 4; j < 8; ++j) {
                    opp = std::min(opp, static_cast<double>(
                                            glm::distance(self, f.tracks[j].courtM)));
                }
                ++rep.cases;
                if (std::fabs(pm.distToNearestMate - mate) > 1e-4) {
                    rep.fail("player: distToNearestMate mismatch vs brute-force");
                }
                if (std::fabs(pm.distToNearestOpp - opp) > 1e-4) {
                    rep.fail("player: distToNearestOpp mismatch vs brute-force");
                }
                if (pm.ballSide) rep.fail("player: ballSide must always be false");
            }
        }
    }

    std::ostringstream s;
    s << "BASKETVISION - METRICS STRESS TEST\n";
    s << "seed=" << seed << "  randomSets=" << randomSets << "  gridProbes=" << gridCases << "\n";
    s << "checks(cases)         : " << rep.cases << "\n";
    s << "direction mismatches  : " << dirMismatch << " / " << randomSets
      << "  (max |delta| " << fmt(dirMaxDiff) << ")\n";
    s << "three-line probes     : " << (gridCases - gridMismatch) << "/" << gridCases
      << " agree with piecewise reference\n";
    s << "failures              : " << rep.failures << "\n";
    if (rep.failures > 0) s << rep.detail.str();
    s << "RESULT: " << (rep.failures == 0 ? "PASS" : "FAIL") << "\n";

    StressResult r;
    r.cases = rep.cases;
    r.failures = rep.failures;
    r.summary = s.str();
    return r;
}

} // namespace bv
