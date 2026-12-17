#include "MetricEngine.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace bv {
namespace {

constexpr int    kMinPlayers    = 3;    // Fewer than 3 points cannot form an area
constexpr double kOutlierFactor = 3.0;  // METRICS §3
constexpr double kLostSecGrace  = 0.5;  // METRICS §0

// CourtSpec adapter layer -- the only place coupled to CourtSpec fields.
//
// Compiles directly against core/CourtSpec.h (Lead/core agent's official spec):
//   length / width / paintWidth / paintDepth / threeRadius /
//   cornerThreeDist / rimToBaseline
// If fields are later replaced by accessors, only the 7 helpers below need
// updating; all remaining code reads through them with no hardcoded
// 28 / 15 / 6.75 / 5.8 values.
double courtLength(const CourtSpec& s)       { return static_cast<double>(s.length); }
double courtWidth(const CourtSpec& s)        { return static_cast<double>(s.width); }
double paintWidth(const CourtSpec& s)        { return static_cast<double>(s.paintWidth); }
double paintDepth(const CourtSpec& s)        { return static_cast<double>(s.paintDepth); }
double threeRadius(const CourtSpec& s)       { return static_cast<double>(s.threeRadius); }
double cornerInset(const CourtSpec& s)       { return static_cast<double>(s.cornerThreeDist); }
double hoopFromBaseline(const CourtSpec& s)  { return static_cast<double>(s.rimToBaseline); }

// Whether the spec parameters are sufficient for geometric calculations. When
// invalid, team() / player() return all zeros (valid=false).
// Note: core/CourtSpec also has a stricter isUsable() (including center circle /
// restricted-area radii unrelated to metrics); here we validate only the 7 fields
// actually used by this module so metrics do not zero out just because e.g.
// free-throw circle radius is unset.
bool specUsable(const CourtSpec& s) {
    auto pos = [](double v) { return std::isfinite(v) && v > 0.0; };
    return pos(courtLength(s)) && pos(courtWidth(s)) && pos(paintWidth(s)) &&
           pos(paintDepth(s)) && pos(threeRadius(s)) && pos(cornerInset(s)) &&
           pos(hoopFromBaseline(s));
}

// Input filtering (METRICS §0). Tracks with non-finite coordinates are also
// dropped: NaN breaks strict weak ordering in the convex-hull comparator
// (std::sort UB) and must be rejected before entering the algorithm.
bool eligibleTrack(const Track& t) {
    if (!t.onCourt) return false;
    if (t.occluded) return false;
    if (!t.visible && static_cast<double>(t.lostSec) > kLostSecGrace) return false;
    if (!std::isfinite(t.courtM.x) || !std::isfinite(t.courtM.y)) return false;
    return true;
}

// Attacking coordinate frame (ARCHITECTURE §3.3): own attacking direction is
// always +x. 180-deg rotation flips both x and y. y must also be flipped, or
// WIDTH stays right while paint/three-point zones become misaligned.
glm::dvec2 toAttackFrame(const glm::dvec2& p, bool attacksPositiveX, double length,
                         double width) {
    if (attacksPositiveX) return p;
    return glm::dvec2(length - p.x, width - p.y);
}

inline double distSq(const glm::dvec2& a, const glm::dvec2& b) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    return dx * dx + dy * dy;
}

inline double dist(const glm::dvec2& a, const glm::dvec2& b) {
    return std::sqrt(distSq(a, b));
}

// Three-point line check: two straight segments + one circular arc (FIBA).
//
//   Straight segments: |y - W/2| = W/2 - 0.9, from baseline to arc tangent
//   Arc: centered at (hoopFromBaseline, W/2) with radius 6.75 m
//
// Criterion uses logical OR of the two:
//     |dy| >= W/2 - 0.9   ||   dist(p, hoop) >= R
//
// Why OR is exact geometry rather than an approximation: the tangent junction
// between the straight lines and the arc is at
//     x_j = hoopX + sqrt(R^2 - (W/2 - 0.9)^2)      (= 2.990 m under FIBA)
// For 0 <= x <= x_j, the true boundary is the straight line, and dist >= R is
// a subset of that region; for x > x_j, |dy| >= W/2 - 0.9 implies dist >= R.
// In both regions, the OR matches the exact boundary (which is why corner
// threes are closer to the hoop than above-the-break threes). Thus both the
// corner-straight and arc regions are handled accurately.
//
// Boundary note: for x < 0 (behind the backboard / beyond the baseline),
// strictly speaking no straight segment exists, only the arc. Under FIBA
// parameters both interpretations are equivalent (whenever |dy| >= W/2 - 0.9
// and x <= 0, dist > 6.75 holds); under other radii (e.g. NBA 7.24 m), the
// doc's OR criterion classifies a small patch beyond the baseline as three.
// This implementation follows the spec literally; out-of-bounds classification
// only affects one-off debug display anyway.
bool outsideThreeLine(const glm::dvec2& p, double halfWidth, double hoopX, double radius,
                      double cornerLimit) {
    const double lateral = std::abs(p.y - halfWidth);
    if (cornerLimit > 0.0 && lateral >= cornerLimit) return true;  // Two corner straight segments
    const double dx = p.x - hoopX;
    return (dx * dx + lateral * lateral) >= (radius * radius);     // Circular arc (sqrt-free)
}

// Andrew's monotone chain (METRICS Appendix A). Three additions over Appendix A:
//   1. Deduplicate first: duplicate points cause extra iterations in the
//      "<= 0 pop" loop and complicate degeneracy checks;
//   2. Return immediately if < 3 points (same as Appendix A);
//   3. When all points are collinear, returning the 2 endpoints is **expected**
//      (zero area); callers inspect hull.size() for degeneracy rather than
//      padding a third point here.
// Returns vertices in CCW order with no duplicate start/end point.
double cross(const glm::dvec2& o, const glm::dvec2& a, const glm::dvec2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

void convexHullInto(std::vector<glm::dvec2>& pts, std::vector<glm::dvec2>& h) {
    const std::size_t n = pts.size();
    if (n <= 16u) {
        for (std::size_t i = 1; i < n; ++i) {
            const glm::dvec2 key = pts[i];
            std::size_t j = i;
            while (j > 0 && (key.x < pts[j - 1].x || (key.x == pts[j - 1].x && key.y < pts[j - 1].y))) {
                pts[j] = pts[j - 1];
                --j;
            }
            pts[j] = key;
        }
    } else {
        std::sort(pts.begin(), pts.end(), [](const glm::dvec2& a, const glm::dvec2& b) {
            return a.x < b.x || (a.x == b.x && a.y < b.y);
        });
    }
    pts.erase(std::unique(pts.begin(), pts.end(),
                          [](const glm::dvec2& a, const glm::dvec2& b) {
                              return a.x == b.x && a.y == b.y;
                          }),
              pts.end());
    if (pts.size() < 3) {
        h = pts;
        return;
    }

    h.resize(2 * pts.size());
    std::size_t k = 0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
        while (k >= 2 && cross(h[k - 2], h[k - 1], pts[i]) <= 0.0) --k;
        h[k++] = pts[i];
    }
    for (std::size_t i = pts.size() - 1, t = k + 1; i > 0; --i) {
        while (k >= t && cross(h[k - 2], h[k - 1], pts[i - 1]) <= 0.0) --k;
        h[k++] = pts[i - 1];
    }
    h.resize(k > 0 ? k - 1 : 0);
}

double polygonArea(const std::vector<glm::dvec2>& p) {
    if (p.size() < 3) return 0.0;
    double a = 0.0;
    for (std::size_t i = 0, n = p.size(); i < n; ++i) {
        const glm::dvec2& u = p[i];
        const glm::dvec2& v = p[(i + 1) % n];
        a += u.x * v.y - v.x * u.y;
    }
    return std::abs(a) * 0.5;
}

void dropOutliersInto(const std::vector<glm::dvec2>& pts,
                      const glm::dvec2& centroid, double compactness,
                      std::vector<glm::dvec2>& out) {
    if (compactness <= 0.0) {
        out = pts;
        return;
    }
    const double threshold   = kOutlierFactor * compactness;
    const double thresholdSq = threshold * threshold;
    out.clear();
    out.reserve(pts.size());
    for (const glm::dvec2& p : pts) {
        if (distSq(p, centroid) <= thresholdSq) out.push_back(p);
    }
    if (out.size() < static_cast<std::size_t>(kMinPlayers)) out = pts;
}

} // namespace

MetricEngine::MetricEngine(const CourtSpec& spec) : spec_(spec) {
    // Copy by value so callers may pass a temporary CourtSpec without dangling references.
}

int MetricEngine::teamIndex(Team t) {
    const int i = static_cast<int>(t);
    return (i >= 0 && i < 3) ? i : 0;
}

void MetricEngine::resetDistance() {
    for (DistanceState& s : dist_) {
        s.primed = false;
        s.lastFrameIndex = -1;
        s.lastTimeSec = -1.0;
        s.lastAttacksPositiveX = false;
        s.lastPos.clear();
        s.clearTravelled();
    }
}

void MetricEngine::collectInto(const FrameTracks& f, Team t, std::vector<Sample>& out) const {
    out.clear();
    out.reserve(f.tracks.size());
    for (const Track& tr : f.tracks) {
        if (tr.team != t) continue;
        if (!eligibleTrack(tr)) continue;
        out.push_back(Sample{tr.selectionId(), glm::dvec2(tr.courtM.x, tr.courtM.y)});
    }
}

void MetricEngine::updateDistance(const FrameTracks& f, Team t,
                                  const std::vector<Sample>& samples,
                                  bool attacksPositiveX) const {
    DistanceState& st = dist_[teamIndex(t)];

    // Repeated calls on the same frame (e.g., UI redraws every frame): do not accumulate.
    const bool sameFrame =
        (f.frameIndex >= 0 && st.primed && f.frameIndex == st.lastFrameIndex) ||
        (f.frameIndex < 0 && st.primed && st.lastFrameIndex < 0 && f.timeSec == st.lastTimeSec);
    if (sameFrame) return;

    // Consecutive frames: frameIndex increments by exactly +1 (falling back to
    // strictly increasing timeSec if frameIndex is unavailable). Otherwise treat
    // as seek / clip switch and reset.
    bool consecutive = false;
    if (st.primed) {
        if (st.lastFrameIndex >= 0 && f.frameIndex >= 0) {
            consecutive = (f.frameIndex == st.lastFrameIndex + 1);
        } else {
            consecutive = f.timeSec > st.lastTimeSec;
        }
        if (attacksPositiveX != st.lastAttacksPositiveX) consecutive = false;
    }

    if (!consecutive) {
        st.lastPos.clear();
        st.clearTravelled();
        st.primed = true;
    }

    if (st.primed && !st.lastPos.empty()) {
        for (const Sample& s : samples) {
            for (const Sample& prev : st.lastPos) {
                if (prev.id == s.id) {
                    st.addTravelled(s.id, dist(s.court, prev.court));
                    break;
                }
            }
        }
    }

    st.lastPos.clear();
    st.lastPos.reserve(samples.size());
    for (const Sample& s : samples) {
        bool updated = false;
        for (Sample& existing : st.lastPos) {
            if (existing.id == s.id) {
                existing.court = s.court;
                updated = true;
                break;
            }
        }
        if (!updated) st.lastPos.push_back(s);
    }
    st.lastFrameIndex = f.frameIndex;
    st.lastTimeSec = f.timeSec;
    st.lastAttacksPositiveX = attacksPositiveX;
    st.primed = true;
}

double MetricEngine::meanDistanceCovered(Team t, const std::vector<Sample>& samples) const {
    if (samples.empty()) return 0.0;
    const DistanceState& st = dist_[teamIndex(t)];
    double sum = 0.0;
    for (const Sample& s : samples) {
        sum += st.getTravelled(s.id);
    }
    return sum / static_cast<double>(samples.size());
}

float MetricEngine::stepDistance(const FrameTracks& f, Team t, bool attacksPositiveX) const {
    collectInto(f, t, samplesScratch_);
    updateDistance(f, t, samplesScratch_, attacksPositiveX);
    if (!specUsable(spec_) || static_cast<int>(samplesScratch_.size()) < kMinPlayers) {
        return 0.f;
    }
    return static_cast<float>(meanDistanceCovered(t, samplesScratch_));
}

TeamMetrics MetricEngine::team(const FrameTracks& f, Team t, bool attacksPositiveX) const {
    TeamMetrics out;  // Defaults to all zeros, valid=false, empty hull

    collectInto(f, t, samplesScratch_);
    const std::vector<Sample>& samples = samplesScratch_;

    // Update distanceCovered before the validity check: resetting on a frame
    // with < 3 players would falsely drop DISTANCE to 0 on brief missed detections.
    updateDistance(f, t, samples, attacksPositiveX);

    if (!specUsable(spec_)) return out;

    const int n = static_cast<int>(samples.size());
    if (n < kMinPlayers) {
        // METRICS §0: |P| < 3 -> valid = false, all numeric fields = 0.
        // validCount is also 0: no points participate in metric calculation.
        return out;
    }

    const double L = courtLength(spec_);
    const double W = courtWidth(spec_);

    ptsScratch_.clear();
    ptsScratch_.reserve(samples.size());
    for (const Sample& s : samples) {
        ptsScratch_.push_back(toAttackFrame(s.court, attacksPositiveX, L, W));
    }
    const std::vector<glm::dvec2>& pts = ptsScratch_;

    // Centroid / COMPACTNESS (METRICS §1.5)
    glm::dvec2 centroid(0.0, 0.0);
    for (const glm::dvec2& p : pts) centroid += p;
    centroid /= static_cast<double>(n);

    double compactness = 0.0;
    for (const glm::dvec2& p : pts) compactness += dist(p, centroid);
    compactness /= static_cast<double>(n);

    // WIDTH / DEPTH (METRICS §1.1 / §1.2)
    double minX = pts[0].x, maxX = pts[0].x, minY = pts[0].y, maxY = pts[0].y;
    for (const glm::dvec2& p : pts) {
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }

    // SPACING (METRICS §1.4): mean distance from each point to its nearest teammate
    double spacing = 0.0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
        double bestSq = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < pts.size(); ++j) {
            if (i == j) continue;
            bestSq = std::min(bestSq, distSq(pts[i], pts[j]));
        }
        spacing += std::isfinite(bestSq) ? std::sqrt(bestSq) : 0.0;
    }
    spacing /= static_cast<double>(n);

    // PAINT / THREE (METRICS §1.6 / §1.7), evaluated in the attacking frame
    const double halfW       = W * 0.5;
    const double paintHalf   = paintWidth(spec_) * 0.5;
    const double pdepth      = paintDepth(spec_);
    const double hoopX       = hoopFromBaseline(spec_);
    const double radius      = threeRadius(spec_);
    const double cornerLimit = halfW - cornerInset(spec_);

    int paintCount = 0;
    int threeCount = 0;
    for (const glm::dvec2& p : pts) {
        const bool inPaint =
            p.x >= 0.0 && p.x <= pdepth && std::abs(p.y - halfW) <= paintHalf;
        if (inPaint) ++paintCount;
        if (outsideThreeLine(p, halfW, hoopX, radius, cornerLimit)) ++threeCount;
    }

    // AREA = convex hull area (after §3 outlier removal). <= 2 points degenerate to a segment -> 0.
    dropOutliersInto(pts, centroid, compactness, hullInScratch_);
    convexHullInto(hullInScratch_, hullScratch_);
    const double area = polygonArea(hullScratch_);

    out.width       = static_cast<float>(maxY - minY);
    out.depth       = static_cast<float>(maxX - minX);
    out.area        = static_cast<float>(area);
    out.spacing     = static_cast<float>(spacing);
    out.compactness = static_cast<float>(compactness);
    out.paintCount  = paintCount;
    out.threeCount  = threeCount;
    out.distanceCovered = static_cast<float>(meanDistanceCovered(t, samples));

    out.centroid = glm::vec2(static_cast<float>(centroid.x), static_cast<float>(centroid.y));
    out.hull.reserve(hullScratch_.size());
    for (const glm::dvec2& p : hullScratch_) {
        out.hull.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
    }

    out.validCount = n;
    out.valid      = true;
    return out;
}

PlayerMetrics MetricEngine::player(const FrameTracks& f, int trackId,
                                  bool attacksPositiveX) const {
    PlayerMetrics out;  // Defaults to all zeros + ballSide=false

    if (!specUsable(spec_)) return out;

    // Target player: must exist and pass the same filter (off-court / occluded positions -> 0).
    // Match Track::selectionId() first so stitched/jersey-identified tracks resolve cleanly;
    // fall back to raw Track::id if no eligible track matched by selectionId().
    const Track* self = nullptr;
    for (const Track& tr : f.tracks) {
        if (eligibleTrack(tr) && tr.selectionId() == trackId) {
            self = &tr;
            break;
        }
    }
    if (self == nullptr) {
        for (const Track& tr : f.tracks) {
            if (eligibleTrack(tr) && tr.id == trackId) {
                self = &tr;
                break;
            }
        }
    }
    if (self == nullptr) return out;

    const Team myTeam = self->team;
    const double L = courtLength(spec_);
    const double W = courtWidth(spec_);

    const glm::dvec2 selfPos =
        toAttackFrame(glm::dvec2(self->courtM.x, self->courtM.y), attacksPositiveX, L, W);

    // Single zero-allocation pass for team centroid, nearest teammate, and nearest opponent.
    glm::dvec2 centroid(0.0, 0.0);
    std::size_t mateCount = 0;
    double bestMateSq = std::numeric_limits<double>::infinity();
    double bestOppSq  = std::numeric_limits<double>::infinity();

    for (const Track& tr : f.tracks) {
        if (!eligibleTrack(tr)) continue;
        if (tr.team == myTeam) {
            const glm::dvec2 p =
                toAttackFrame(glm::dvec2(tr.courtM.x, tr.courtM.y), attacksPositiveX, L, W);
            centroid += p;
            ++mateCount;
            if (&tr != self) {
                bestMateSq = std::min(bestMateSq, distSq(selfPos, p));
            }
        } else if (tr.team != Team::Unknown) {
            const glm::dvec2 p =
                toAttackFrame(glm::dvec2(tr.courtM.x, tr.courtM.y), attacksPositiveX, L, W);
            bestOppSq = std::min(bestOppSq, distSq(selfPos, p));
        }
    }
    if (mateCount == 0) return out;

    centroid /= static_cast<double>(mateCount);
    out.distToCentroid    = static_cast<float>(dist(selfPos, centroid));
    out.distToNearestMate = std::isfinite(bestMateSq) ? static_cast<float>(std::sqrt(bestMateSq)) : 0.0f;
    out.distToNearestOpp  = std::isfinite(bestOppSq) ? static_cast<float>(std::sqrt(bestOppSq)) : 0.0f;

    // Ball position is not detected in this project; always false without external
    // ball data (METRICS §2 explicitly forbids using "closer side to hoop" as a proxy).
    out.ballSide = false;
    return out;
}

bool MetricEngine::hasEnoughPlayers(const FrameTracks& f, Team t) const {
    int n = 0;
    for (const Track& tr : f.tracks) {
        if (tr.team == t && eligibleTrack(tr)) ++n;
    }
    return n >= kMinPlayers;
}

} // namespace bv
