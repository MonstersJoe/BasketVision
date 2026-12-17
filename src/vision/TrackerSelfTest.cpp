#include "TrackerSelfTest.h"

#include "Hungarian.h"
#include "SortKalman.h"
#include "Tracker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace bv {
namespace {

std::string num(double v, int prec = 3) {
    std::ostringstream s;
    if (!std::isfinite(v)) {
        s << (std::isnan(v) ? "nan" : (v > 0 ? "+inf" : "-inf"));
        return s.str();
    }
    if (v != 0.0 && std::fabs(v) < 1e-3) {
        s << std::scientific << std::setprecision(prec) << v;
    } else {
        s << std::fixed << std::setprecision(prec) << v;
    }
    return s.str();
}

std::string joinStrings(const std::vector<std::string>& v, const char* sep = ",") {
    std::ostringstream s;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s << sep;
        s << v[i];
    }
    return s.str();
}

struct Checker {
    bool                     ok = true;
    std::vector<std::string> items;

    void add(const std::string& name, bool pass, const std::string& info) {
        ok = ok && pass;
        items.push_back((pass ? "" : "!! ") + name + " = " + info);
    }

    void truth(const std::string& name, bool cond) { add(name, cond, cond ? "true" : "false (exp true)"); }

    void falsity(const std::string& name, bool cond) { add(name, !cond, cond ? "true (exp false)" : "false"); }

    void eq(const std::string& name, int got, int exp) {
        add(name, got == exp, std::to_string(got) + " (exp " + std::to_string(exp) + ")");
    }

    void le(const std::string& name, double got, double lim) {
        add(name, std::isfinite(got) && got <= lim, num(got) + " (<= " + num(lim) + ")");
    }

    void lt(const std::string& name, double got, double lim) {
        add(name, std::isfinite(got) && got < lim, num(got) + " (< " + num(lim) + ")");
    }

    void ge(const std::string& name, double got, double lim) {
        add(name, std::isfinite(got) && got >= lim, num(got) + " (>= " + num(lim) + ")");
    }

    void close(const std::string& name, double got, double exp, double tol = 1e-6) {
        add(name, std::isfinite(got) && std::fabs(got - exp) <= tol,
            num(got) + " (exp " + num(exp) + ")");
    }

    // Log only; does not affect pass/fail
    void info(const std::string& name, const std::string& text) { items.push_back(name + ": " + text); }

    std::string detail() const {
        std::ostringstream s;
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i) s << "; ";
            s << items[i];
        }
        return s.str();
    }
};

TrackerTestResult makeResult(const char* id, const char* title, const Checker& c) {
    TrackerTestResult r;
    r.id     = id;
    r.title  = title;
    r.pass   = c.ok;
    r.detail = c.detail();
    return r;
}

// Constant-velocity target: x0/y0 is center at frame 0; vx/vy are in px/frame.
struct Target {
    float      x0 = 0.f, y0 = 0.f;
    float      vx = 0.f, vy = 0.f;
    float      w = 40.f, h = 80.f;
    int        firstFrame = 0;
    int        lastFrame  = 1 << 29;
    ofRectangle boxAt(int f) const {
        return ofRectangle(x0 + vx * static_cast<float>(f) - w * 0.5f,
                           y0 + vy * static_cast<float>(f) - h * 0.5f, w, h);
    }
    glm::vec2 centerAt(int f) const {
        return glm::vec2(x0 + vx * static_cast<float>(f), y0 + vy * static_cast<float>(f));
    }
};

Detection detOf(const ofRectangle& b, float score = 0.9f) {
    Detection d;
    d.box     = b;
    d.score   = score;
    d.classId = 0;
    return d;
}

double timeOf(int frame, double fps = 30.0) { return static_cast<double>(frame) / fps; }

glm::vec2 centerOf(const Track& t) {
    return glm::vec2(t.box.x + t.box.width * 0.5f, t.box.y + t.box.height * 0.5f);
}

float centerError(const Track& t, const ofRectangle& gt) {
    const glm::vec2 c  = centerOf(t);
    const float     gx = gt.x + gt.width * 0.5f;
    const float     gy = gt.y + gt.height * 0.5f;
    const float     dx = c.x - gx;
    const float     dy = c.y - gy;
    return std::sqrt(dx * dx + dy * dy);
}

const Track* byId(const std::vector<Track>& ts, int id) {
    for (const Track& t : ts) {
        if (t.id == id) return &t;
    }
    return nullptr;
}

// Track nearest to the given center (returns nullptr beyond maxDist)
const Track* nearest(const std::vector<Track>& ts, const glm::vec2& c, float maxDist) {
    const Track* best  = nullptr;
    float        bestD = maxDist;
    for (const Track& t : ts) {
        const glm::vec2 tc = centerOf(t);
        const float     dx = tc.x - c.x;
        const float     dy = tc.y - c.y;
        const float     d  = std::sqrt(dx * dx + dy * dy);
        if (d <= bestD) {
            bestD = d;
            best  = &t;
        }
    }
    return best;
}

int idOfNearest(const std::vector<Track>& ts, const glm::vec2& c, float maxDist) {
    const Track* t = nearest(ts, c, maxDist);
    return t ? t->id : -1;
}

std::set<int> collectIds(const std::vector<std::vector<Track>>& seq) {
    std::set<int> ids;
    for (const std::vector<Track>& fr : seq) {
        for (const Track& t : fr) ids.insert(t.id);
    }
    return ids;
}

using Sequence = std::vector<std::vector<Track>>;

// Runs frames steps; gen(frame) supplies detections for that frame
template <typename Gen>
Sequence runSequence(const TrackerConfig& cfg, int frames, Gen&& gen) {
    Tracker tr(cfg);
    Sequence seq(static_cast<std::size_t>(frames));
    for (int f = 0; f < frames; ++f) {
        seq[static_cast<std::size_t>(f)] =
            tr.update(gen(f), timeOf(f));
    }
    return seq;
}

// Helper used across tests: converts Target list + skip filter into detections
std::vector<Detection> detsOfTargets(const std::vector<Target>& targets, int frame,
                                     const std::vector<int>& skipIndices = {}) {
    std::vector<Detection> dets;
    dets.reserve(targets.size());
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (std::find(skipIndices.begin(), skipIndices.end(), static_cast<int>(i)) != skipIndices.end()) {
            continue;
        }
        const Target& t = targets[i];
        if (frame < t.firstFrame || frame > t.lastFrame) continue;
        dets.push_back(detOf(t.boxAt(frame)));
    }
    return dets;
}

// T-01  3 targets at constant velocity for 100 frames, noiseless detections
TrackerTestResult scenarioT01(const TrackerConfig& cfg) {
    const int kFrames = 100;
    const std::vector<Target> targets = {
        {200.f, 200.f, 3.0f, 1.0f, 40.f, 80.f},
        {600.f, 250.f, -2.0f, 0.5f, 40.f, 80.f},
        {900.f, 600.f, 0.5f, -1.0f, 40.f, 80.f},
    };

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) { return detsOfTargets(targets, f); });

    Checker c;
    const std::set<int> ids = collectIds(seq);
    c.eq("distinct ids", static_cast<int>(ids.size()), 3);

    // Canonical ID: track nearest to each GT at frame 10
    int   canonical[3] = {-1, -1, -1};
    for (int g = 0; g < 3; ++g) {
        canonical[g] = idOfNearest(seq[10], targets[g].centerAt(10), 30.f);
        c.truth(std::string("T-01 GT") + std::to_string(g) + " found at f=10", canonical[g] > 0);
    }

    // Position error vs GT + ID swap check (nearest track's ID must remain the canonical ID)
    double maxErrAll    = 0.0;
    double maxErrSteady = 0.0;
    double maxErrEarly  = 0.0;
    int    swapFrames   = 0;
    for (int f = 0; f < kFrames; ++f) {
        for (int g = 0; g < 3; ++g) {
            if (canonical[g] <= 0) continue;
            const Track* t = byId(seq[static_cast<std::size_t>(f)], canonical[g]);
            if (!t) continue;
            const double err = centerError(*t, targets[g].boxAt(f));
            maxErrAll = std::max(maxErrAll, err);
            if (f >= 10) maxErrSteady = std::max(maxErrSteady, err);
            else maxErrEarly = std::max(maxErrEarly, err);
            if (f >= 10 && idOfNearest(seq[static_cast<std::size_t>(f)], targets[g].centerAt(f), 60.f) !=
                               canonical[g]) {
                ++swapFrames;
            }
        }
    }
    // Spec requires "position error < 1 px": must hold across the entire noiseless run (including track init)
    c.lt("max center err (all 100 frames)", maxErrAll, 1.0);
    c.lt("max center err (f>=10)", maxErrSteady, 1.0);
    c.eq("frames with id swap (f>=10)", swapFrames, 0);
    c.info("max center err (f<10, warmup)", num(maxErrEarly) + " px");

    // Frame 100 (index 99) still present with unchanged ID
    for (int g = 0; g < 3; ++g) {
        const Track* t = byId(seq[kFrames - 1], canonical[g]);
        c.truth(std::string("GT") + std::to_string(g) + " id stable at f=99", t != nullptr);
    }

    return makeResult("T-01", "3 targets / constant velocity / 100 frames / noiseless", c);
}

// T-02  2 targets crossing paths (boxes overlap during frames 41..59)
TrackerTestResult scenarioT02(const TrackerConfig& cfg) {
    const int kFrames = 100;
    // A: cx = 150 + 2t, B: cx = 350 - 2t -> coincide at f=50; |dx| < 40 spans exactly f=41..59
    const std::vector<Target> targets = {
        {150.f, 300.f, 2.0f, 0.0f, 40.f, 80.f},
        {350.f, 330.f, -2.0f, 0.0f, 40.f, 80.f},
    };

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) { return detsOfTargets(targets, f); });

    Checker c;
    c.eq("distinct ids", static_cast<int>(collectIds(seq).size()), 2);

    int canonical[2] = {-1, -1};
    for (int g = 0; g < 2; ++g) {
        canonical[g] = idOfNearest(seq[30], targets[g].centerAt(30), 30.f);
        c.truth(std::string("GT") + std::to_string(g) + " found at f=30", canonical[g] > 0);
    }
    c.truth("two different ids before crossing", canonical[0] != canonical[1]);

    // Must not swap IDs during crossing: canonical-ID track must keep following its own GT
    double maxErr = 0.0;
    for (int f = 30; f < kFrames; ++f) {
        for (int g = 0; g < 2; ++g) {
            if (canonical[g] <= 0) continue;
            const Track* t = byId(seq[static_cast<std::size_t>(f)], canonical[g]);
            if (!t) {
                maxErr = std::numeric_limits<double>::infinity();
                continue;
            }
            maxErr = std::max(maxErr, static_cast<double>(centerError(*t, targets[g].boxAt(f))));
        }
    }
    c.lt("max center err after crossing (f=30..99)", maxErr, 5.0);

    // After crossing ends (f=70), both tracks remain on their respective targets
    const int id70a = idOfNearest(seq[70], targets[0].centerAt(70), 30.f);
    const int id70b = idOfNearest(seq[70], targets[1].centerAt(70), 30.f);
    c.eq("GT0 id at f=70", id70a, canonical[0]);
    c.eq("GT1 id at f=70", id70b, canonical[1]);
    const int id99a = idOfNearest(seq[99], targets[0].centerAt(99), 30.f);
    const int id99b = idOfNearest(seq[99], targets[1].centerAt(99), 30.f);
    c.eq("GT0 id at f=99", id99a, canonical[0]);
    c.eq("GT1 id at f=99", id99b, canonical[1]);

    // Verify boxes actually overlapped during crossing (otherwise the test tests nothing)
    float minIouSameFrame = 1.f;
    for (int f = 41; f <= 59; ++f) {
        const ofRectangle a = targets[0].boxAt(f);
        const ofRectangle b = targets[1].boxAt(f);
        const float x1 = std::max(a.x, b.x), y1 = std::max(a.y, b.y);
        const float x2 = std::min(a.x + a.width, b.x + b.width);
        const float y2 = std::min(a.y + a.height, b.y + b.height);
        const float iw = x2 - x1, ih = y2 - y1;
        if (iw > 0.f && ih > 0.f) {
            const float inter = iw * ih;
            const float uni   = a.width * a.height + b.width * b.height - inter;
            minIouSameFrame   = std::min(minIouSameFrame, inter / uni);
        } else {
            minIouSameFrame = 0.f;
        }
    }
    c.ge("min IoU between the two GT boxes during f=41..59", minIouSameFrame, 0.01);

    // Occlusion semantics: overlapping frames must be marked occluded; separated frames must not
    const Track* a10 = byId(seq[10], canonical[0]);
    const Track* b10 = byId(seq[10], canonical[1]);
    c.truth("both visible at f=10", a10 && b10 && a10->visible && b10->visible);
    c.falsity("not occluded at f=10 (boxes apart)", (a10 && a10->occluded) || (b10 && b10->occluded));
    const Track* a50 = byId(seq[50], canonical[0]);
    const Track* b50 = byId(seq[50], canonical[1]);
    c.truth("both occluded at f=50 (IoU 0.45 > 0.30)", a50 && b50 && a50->occluded && b50->occluded);

    return makeResult("T-02", "2 targets crossing (boxes overlap f=41..59)", c);
}

// T-08  When detection score drops into the low-score band (0.3 < highScore),
//       **stage 2** must sustain the track -- this proves two-stage association
//       is active: low-score detections cannot start new tracks, yet must update
//       existing matched tracks (visible stays true, confidence updates).
TrackerTestResult scenarioT08(const TrackerConfig& cfg) {
    const int kFrames = 80;
    const std::vector<Target> targets = {
        {300.f, 350.f, 1.5f, 0.6f, 40.f, 80.f},
    };
    const int kLowFrom = 20;
    const int kLowTo   = 40;

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) {
        const float score = (f >= kLowFrom && f <= kLowTo) ? 0.30f : 0.90f;
        return std::vector<Detection>{detOf(targets[0].boxAt(f), score)};
    });

    Checker c;
    c.eq("distinct ids", static_cast<int>(collectIds(seq).size()), 1);

    const int id = idOfNearest(seq[10], targets[0].centerAt(10), 30.f);
    c.truth("target found before the low-score window", id > 0);

    int lowScoreVisible   = 0;
    int lowScoreMissed    = 0;
    int confidenceMatches = 0;
    for (int f = kLowFrom; f <= kLowTo; ++f) {
        const Track* t = byId(seq[static_cast<std::size_t>(f)], id);
        if (!t) {
            ++lowScoreMissed;
            continue;
        }
        if (t->visible) ++lowScoreVisible; else ++lowScoreMissed;
        if (std::fabs(t->confidence - 0.30f) <= 1e-6f) ++confidenceMatches;
    }
    c.eq("frames kept visible by the low-score stage", lowScoreVisible, kLowTo - kLowFrom + 1);
    c.eq("frames skipped during the low-score window", lowScoreMissed, 0);
    c.eq("frames whose confidence came from the low-score detection", confidenceMatches,
         kLowTo - kLowFrom + 1);
    c.eq("id after the low-score window", idOfNearest(seq[60], targets[0].centerAt(60), 30.f), id);

    return makeResult("T-08", "low-score detections (0.30) sustain a track via stage 2", c);
}

// T-09  OC-SORT OCR + ORU: target runs right (+8 px/frame), disappears for 12
//       frames behind a screen, and reappears stopped/reversing left (-3 px/frame).
//       Classic Kalman drifts ~96 px right (0 IoU with the reappearance box), so
//       Stage-3 OCR must recover the original ID and ORU must reset velocity so
//       subsequent frames stay locked on the reversed motion.
TrackerTestResult scenarioT09(const TrackerConfig& cfg) {
    constexpr int   kFrames = 56;
    constexpr int   kOccFrom = 20;
    constexpr int   kOccTo   = 31; // 12 occluded frames
    constexpr float kW = 48.f, kH = 96.f, kCy = 300.f;

    auto centerAt = [&](int f) -> glm::vec2 {
        if (f < kOccFrom) return {200.f + 8.f * static_cast<float>(f), kCy};
        // Last observed center before occlusion is at f = 19: x = 352.
        const float stopX = 200.f + 8.f * static_cast<float>(kOccFrom - 1);
        if (f <= kOccTo) return {stopX, kCy};
        return {stopX - 3.f * static_cast<float>(f - (kOccTo + 1)), kCy};
    };
    auto boxAt = [&](int f) -> ofRectangle {
        const glm::vec2 c = centerAt(f);
        return ofRectangle(c.x - kW * 0.5f, c.y - kH * 0.5f, kW, kH);
    };

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) {
        if (f >= kOccFrom && f <= kOccTo) return std::vector<Detection>{};
        return std::vector<Detection>{detOf(boxAt(f), 0.90f)};
    });

    Checker c;
    const int preId = idOfNearest(seq[15], centerAt(15), 25.f);
    c.truth("target confirmed before occlusion", preId > 0);

    const Track* reapp = byId(seq[kOccTo + 1], preId);
    c.truth("same ID recovered via OCR on reappearance frame", reapp != nullptr && reapp->visible);

    int lockedAfter = 0;
    float maxCenterErr = 0.f;
    for (int f = kOccTo + 2; f <= 45; ++f) {
        const Track* t = byId(seq[static_cast<std::size_t>(f)], preId);
        if (t && t->visible) {
            ++lockedAfter;
            const glm::vec2 tc(t->box.x + t->box.width * 0.5f, t->box.y + t->box.height * 0.5f);
            maxCenterErr = std::max(maxCenterErr, glm::distance(tc, centerAt(f)));
        }
    }
    c.eq("frames locked onto reversed target after ORU", lockedAfter, 45 - (kOccTo + 2) + 1);
    c.le("max center error after ORU (px)", maxCenterErr, 20.f);
    return makeResult("T-09", "OC-SORT OCR+ORU recovers stopped/reversed target after occlusion", c);
}

// T-10  OC-SORT OCM: two targets cross in opposite horizontal directions at
//       nearly identical y with slight overlap jitter; OCM angular consistency
//       must preserve both pre-crossing IDs with zero ID switches.
TrackerTestResult scenarioT10(const TrackerConfig& cfg) {
    constexpr int   kFrames = 52;
    constexpr float kW = 46.f, kH = 92.f;

    auto centerA = [](int f) -> glm::vec2 { return {200.f + 6.f * static_cast<float>(f), 300.f}; };
    auto centerB = [](int f) -> glm::vec2 { return {500.f - 6.f * static_cast<float>(f), 304.f}; };
    auto makeBox = [&](const glm::vec2& c) {
        return ofRectangle(c.x - kW * 0.5f, c.y - kH * 0.5f, kW, kH);
    };

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) {
        glm::vec2 a = centerA(f);
        glm::vec2 b = centerB(f);
        // Inject minor detection jitter right during the crossing overlap (frames 25..26).
        if (f == 25 || f == 26) { a.x += 2.f; b.x -= 2.f; }
        return std::vector<Detection>{detOf(makeBox(a), 0.90f), detOf(makeBox(b), 0.90f)};
    });

    Checker c;
    const int idA = idOfNearest(seq[10], centerA(10), 25.f);
    const int idB = idOfNearest(seq[10], centerB(10), 25.f);
    c.truth("both targets confirmed before crossing", idA > 0 && idB > 0 && idA != idB);
    c.eq("target A keeps original ID after crossing", idOfNearest(seq[45], centerA(45), 25.f), idA);
    c.eq("target B keeps original ID after crossing", idOfNearest(seq[45], centerB(45), 25.f), idB);
    return makeResult("T-10", "OC-SORT OCM preserves IDs during opposite-direction crossing", c);
}

// T-03  Target A has no detections during frames 30..55
TrackerTestResult scenarioT03(const TrackerConfig& cfg) {
    const int kFrames = 100;
    const std::vector<Target> targets = {
        {300.f, 300.f, 2.0f, 0.5f, 40.f, 80.f},
        {800.f, 400.f, -1.0f, 0.2f, 40.f, 80.f},
    };
    const int kLostFrom = 30;
    const int kLostTo   = 55;

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) {
        std::vector<Detection> dets;
        if (f < kLostFrom || f > kLostTo) dets.push_back(detOf(targets[0].boxAt(f)));
        dets.push_back(detOf(targets[1].boxAt(f)));
        return dets;
    });

    Checker c;
    c.eq("distinct ids", static_cast<int>(collectIds(seq).size()), 2);

    const int idBefore = idOfNearest(seq[20], targets[0].centerAt(20), 30.f);
    c.truth("A found before loss (f=20)", idBefore > 0);

    // While lost: track must persist (visible=false, lostSec growing) and predicted position must not drift far
    int    lostEmitted       = 0;
    int    visibleDuringLoss = 0;
    double maxPredErr        = 0.0;
    for (int f = kLostFrom; f <= kLostTo; ++f) {
        const Track* t = byId(seq[static_cast<std::size_t>(f)], idBefore);
        if (!t) continue;
        ++lostEmitted;
        if (t->visible) ++visibleDuringLoss;
        maxPredErr = std::max(maxPredErr, static_cast<double>(centerError(*t, targets[0].boxAt(f))));
        if (f == kLostTo) {
            c.close("lostSec at f=55", t->lostSec, (kLostTo - (kLostFrom - 1)) / 30.0, 1e-3);
        }
    }
    c.eq("frames emitted as lost", lostEmitted, kLostTo - kLostFrom + 1);
    c.eq("frames wrongly marked visible during loss", visibleDuringLoss, 0);
    c.lt("max prediction err while lost", maxPredErr, 5.0);

    // After recovery: same ID is preserved and track immediately becomes visible again
    const Track* t60 = byId(seq[60], idBefore);
    c.truth("A still present at f=60", t60 != nullptr);
    if (t60) {
        c.truth("A visible again at f=60", t60->visible);
        c.close("lostSec after recovery", t60->lostSec, 0.0, 1e-6);
    }
    c.eq("A id at f=90", idOfNearest(seq[90], targets[0].centerAt(90), 30.f), idBefore);

    return makeResult("T-03", "target A has no detection during f=30..55", c);
}

// T-04  Single-frame false detection (isolated noise) must not produce a persistent track
TrackerTestResult scenarioT04(const TrackerConfig& cfg) {
    const int kFrames = 60;
    const std::vector<Target> targets = {
        {400.f, 400.f, 1.5f, 0.3f, 40.f, 80.f},
    };
    const int   kPhantomFrame  = 40;
    const float kPhantomX      = 900.f;
    const float kPhantomY      = 150.f;

    Tracker tr(cfg);
    Sequence             seq(static_cast<std::size_t>(kFrames));
    std::vector<int>     phantomHits;   // output tracks appearing near the phantom detection
    int                  trackCountAt45 = -1;
    int                  trackCountAt50 = -1;

    for (int f = 0; f < kFrames; ++f) {
        std::vector<Detection> dets = detsOfTargets(targets, f);
        if (f == kPhantomFrame) {
            dets.push_back(detOf(ofRectangle(kPhantomX - 20.f, kPhantomY - 40.f, 40.f, 80.f), 0.95f));
        }
        seq[static_cast<std::size_t>(f)] = tr.update(dets, timeOf(f));
        if (f == 45) trackCountAt45 = tr.trackCount();
        if (f == 50) trackCountAt50 = tr.trackCount();

        if (f >= kPhantomFrame && f <= kPhantomFrame + 8) {
            const Track* p = nearest(seq[static_cast<std::size_t>(f)], glm::vec2(kPhantomX, kPhantomY), 60.f);
            if (p) phantomHits.push_back(p->id);
        }
    }

    Checker c;
    c.eq("distinct ids in output", static_cast<int>(collectIds(seq).size()), 1);
    c.eq("output tracks near phantom (f=40..48)", static_cast<int>(phantomHits.size()), 0);
    // n_init works: single-frame noise is neither emitted nor retained internally for long (maxAgeTentative=2)
    c.eq("internal track count at f=45", trackCountAt45, 1);
    c.eq("internal track count at f=50", trackCountAt50, 1);

    const int idTarget = idOfNearest(seq[20], targets[0].centerAt(20), 30.f);
    c.truth("real target tracked before phantom", idTarget > 0);
    c.eq("real target id after phantom", idOfNearest(seq[55], targets[0].centerAt(55), 30.f), idTarget);

    return makeResult("T-04", "single-frame phantom detection (f=40)", c);
}

// T-05  10 targets + +-2px random detection jitter
TrackerTestResult scenarioT05(const TrackerConfig& cfg) {
    const int kFrames = 100;
    std::vector<Target> targets;
    targets.reserve(10);
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 5; ++i) {
            Target t;
            t.x0 = 200.f + 160.f * static_cast<float>(i);
            t.y0 = 250.f + 300.f * static_cast<float>(j);
            t.vx = (static_cast<float>(i) - 2.f) * 0.2f;
            t.vy = (j == 0) ? 0.3f : -0.3f;
            t.w  = 36.f;
            t.h  = 72.f;
            targets.push_back(t);
        }
    }

    std::mt19937                          rng(1234u);
    std::uniform_real_distribution<float> jitter(-2.f, 2.f);

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) {
        std::vector<Detection> dets;
        for (const Target& t : targets) {
            ofRectangle b = t.boxAt(f);
            b.x += jitter(rng);
            b.y += jitter(rng);
            b.width  = std::max(4.f, b.width + jitter(rng));
            b.height = std::max(4.f, b.height + jitter(rng));
            dets.push_back(detOf(b));
        }
        return dets;
    });

    Checker c;
    const int kFirstEval = 10;
    int canonical[10];
    for (int g = 0; g < 10; ++g) {
        canonical[g] = idOfNearest(seq[kFirstEval], targets[static_cast<std::size_t>(g)].centerAt(kFirstEval), 40.f);
        c.truth(std::string("GT") + std::to_string(g) + " found at f=10", canonical[g] > 0);
    }

    int    hit = 0, miss = 0, swap = 0;
    double maxErr = 0.0;
    for (int f = kFirstEval; f < kFrames; ++f) {
        for (int g = 0; g < 10; ++g) {
            const Target& t = targets[static_cast<std::size_t>(g)];
            const Track*  p = nearest(seq[static_cast<std::size_t>(f)], t.centerAt(f), 40.f);
            if (!p) {
                ++miss;
                continue;
            }
            if (p->id == canonical[g]) {
                ++hit;
                maxErr = std::max(maxErr, static_cast<double>(centerError(*p, t.boxAt(f))));
            } else {
                ++swap;
            }
        }
    }
    const int    total = 10 * (kFrames - kFirstEval);
    const double rate  = (total > 0) ? static_cast<double>(hit) / static_cast<double>(total) : 0.0;

    c.ge("id preservation rate", rate, 0.95);
    c.eq("frames with a swapped id", swap, 0);
    c.eq("frames with no track", miss, 0);
    c.info("hits/total", std::to_string(hit) + "/" + std::to_string(total));
    c.info("max center err (jittered)", num(maxErr) + " px");
    c.le("distinct ids (<= 10 targets + churn)", static_cast<int>(collectIds(seq).size()), 10);

    return makeResult("T-05", "10 targets / +-2px detection jitter / 100 frames", c);
}

// T-06  Target vanishes permanently after frame 50 -> must be deleted before frame 80
TrackerTestResult scenarioT06(const TrackerConfig& cfg) {
    const int kFrames = 100;
    std::vector<Target> targets = {
        {250.f, 300.f, 2.0f, 0.5f, 40.f, 80.f},
        {700.f, 500.f, -1.5f, -0.3f, 40.f, 80.f},
    };
    targets[1].lastFrame = 49;   // vanishes permanently starting at frame 50

    const Sequence seq = runSequence(cfg, kFrames, [&](int f) { return detsOfTargets(targets, f); });

    Checker c;
    const int idA = idOfNearest(seq[20], targets[0].centerAt(20), 30.f);
    const int idB = idOfNearest(seq[20], targets[1].centerAt(20), 30.f);
    c.truth("B found before disappearing (f=20)", idB > 0);

    // f=70: B should still exist, with visible=false and lostSec ~= 0.7s
    const Track* b70 = byId(seq[70], idB);
    c.truth("B still present at f=70", b70 != nullptr);
    if (b70) {
        c.falsity("B visible at f=70", b70->visible);
        c.close("B lostSec at f=70", b70->lostSec, 21.0 / 30.0, 1e-3);
    }
    // Boundary: still present at missed == maxAge (30), deleted at 31
    c.truth("B still present at f=79 (missed == maxAge)", byId(seq[79], idB) != nullptr);
    c.truth("B deleted at f=80 (missed == maxAge + 1)", byId(seq[80], idB) == nullptr);
    for (int f = 80; f < kFrames; ++f) {
        if (byId(seq[static_cast<std::size_t>(f)], idB) != nullptr) {
            c.falsity(std::string("B absent at f=") + std::to_string(f), true);
            break;
        }
    }

    c.eq("A id at f=99", idOfNearest(seq[99], targets[0].centerAt(99), 30.f), idA);

    return makeResult("T-06", "target B vanishes after f=49 (maxAge=30)", c);
}

// T-07  After reset(), IDs restart from 1 with no leftover state
TrackerTestResult scenarioT07(const TrackerConfig& cfg) {
    const std::vector<Target> targets = {
        {200.f, 200.f, 2.0f, 0.0f, 40.f, 80.f},
        {500.f, 300.f, -1.0f, 0.5f, 40.f, 80.f},
        {800.f, 600.f, 0.0f, -1.0f, 40.f, 80.f},
    };

    Tracker tr(cfg);
    std::set<int> before;
    for (int f = 0; f < 10; ++f) {
        const std::vector<Track> out = tr.update(detsOfTargets(targets, f), timeOf(f));
        for (const Track& t : out) before.insert(t.id);
    }

    Checker c;
    c.eq("ids before reset", static_cast<int>(before.size()), 3);
    c.truth("ids before reset are {1,2,3}", before == std::set<int>({1, 2, 3}));

    tr.reset();
    c.eq("internal track count right after reset", tr.trackCount(), 0);
    c.eq("confirmed count right after reset", tr.confirmedTrackCount(), 0);
    c.eq("frame 1 after reset confirms nothing (n_init)",
         static_cast<int>(tr.update(detsOfTargets(targets, 0), timeOf(0)).size()), 0);

    // Frame 2 is still unconfirmed (n_init=3)
    const std::vector<Track> out2 = tr.update(detsOfTargets(targets, 1), timeOf(1));
    c.eq("frame 2 after reset confirms nothing", static_cast<int>(out2.size()), 0);

    // Frame 3 confirms, and IDs must restart at 1, 2, 3
    const std::vector<Track> out3 = tr.update(detsOfTargets(targets, 2), timeOf(2));
    std::set<int> after;
    for (const Track& t : out3) after.insert(t.id);
    c.eq("confirmed count at frame 3", static_cast<int>(after.size()), 3);
    c.truth("ids after reset are {1,2,3}", after == std::set<int>({1, 2, 3}));

    // Old IDs must not appear after reset (3 targets -> only 1..3)
    for (int id : after) c.truth(std::string("id ") + std::to_string(id) + " <= 3", id <= 3);

    // Calling reset() twice is safe; running another frame afterwards does not crash
    tr.reset();
    tr.reset();
    c.eq("double reset keeps count 0", tr.trackCount(), 0);
    c.eq("frame after double reset yields nothing", static_cast<int>(
              tr.update(detsOfTargets(targets, 0), timeOf(0)).size()),
         0);

    return makeResult("T-07", "reset() clears state and restarts ids at 1", c);
}

// T-11  60fps nominalDtSec: dt = 1/60s with nominalDtSec = 1/60s advances at
//       dtFrames == 1.0, maintaining constant-velocity accuracy + ORU recovery
TrackerTestResult sixtyFpsNominalDt(const TrackerConfig& baseCfg) {
    Checker c;
    TrackerConfig cfg60 = baseCfg;
    cfg60.nominalDtSec = 1.0 / 60.0;

    // Direct step ratio + Kalman dtFrames verification at 60fps.
    const double dtStep = (1.0 / 60.0) / cfg60.nominalDtSec;
    c.close("60fps dtFrames ratio", dtStep, 1.0, 1e-12);
    {
        SortKalman kf;
        kf.init(100.f, 100.f, 3200.f, 0.5f);
        kf.predict(dtStep);
        c.close("kalman lastDtFrames at 60fps", kf.lastDtFrames(), 1.0, 1e-12);
    }

    // 1) Constant velocity at 60fps with a 5-frame occlusion (f=30..34).
    const std::vector<Target> cvTargets = {
        {200.f, 240.f, 4.0f, 1.5f, 44.f, 88.f},
    };
    const int kCvFrames = 60;
    Tracker trCv(cfg60);
    Sequence seqCv(static_cast<std::size_t>(kCvFrames));
    for (int f = 0; f < kCvFrames; ++f) {
        std::vector<Detection> dets;
        if (f < 30 || f > 34) {
            dets = detsOfTargets(cvTargets, f);
        }
        seqCv[static_cast<std::size_t>(f)] = trCv.update(dets, timeOf(f, 60.0));
    }

    const int cvId = idOfNearest(seqCv[15], cvTargets[0].centerAt(15), 25.f);
    c.truth("60fps CV target confirmed before loss", cvId > 0);
    double maxCvSteadyErr = 0.0;
    for (int f = 10; f < 30; ++f) {
        const Track* t = byId(seqCv[static_cast<std::size_t>(f)], cvId);
        if (t) maxCvSteadyErr = std::max(maxCvSteadyErr, static_cast<double>(centerError(*t, cvTargets[0].boxAt(f))));
    }
    c.lt("60fps CV max steady error (f=10..29)", maxCvSteadyErr, 1.0);

    double maxCvLostErr = 0.0;
    for (int f = 30; f <= 34; ++f) {
        const Track* t = byId(seqCv[static_cast<std::size_t>(f)], cvId);
        if (t) {
            maxCvLostErr = std::max(maxCvLostErr, static_cast<double>(centerError(*t, cvTargets[0].boxAt(f))));
            if (f == 34) {
                c.close("60fps lostSec at f=34", t->lostSec, 5.0 / 60.0, 1e-3);
            }
        }
    }
    c.lt("60fps lost-frame prediction error (proves dtFrames == 1.0)", maxCvLostErr, 2.0);
    const Track* cvRecovered = byId(seqCv[35], cvId);
    c.truth("60fps CV target visible on reappearance", cvRecovered != nullptr && cvRecovered->visible);

    // 2) ORU recovery at 60fps: target runs +8 px/frame, occluded 12 frames, reverses -3 px/frame.
    constexpr int   kOruFrames = 56;
    constexpr int   kOccFrom   = 20;
    constexpr int   kOccTo     = 31;
    constexpr float kW = 48.f, kH = 96.f, kCy = 300.f;
    auto oruCenterAt = [&](int f) -> glm::vec2 {
        if (f < kOccFrom) return {200.f + 8.f * static_cast<float>(f), kCy};
        const float stopX = 200.f + 8.f * static_cast<float>(kOccFrom - 1);
        if (f <= kOccTo) return {stopX, kCy};
        return {stopX - 3.f * static_cast<float>(f - (kOccTo + 1)), kCy};
    };
    auto oruBoxAt = [&](int f) -> ofRectangle {
        const glm::vec2 ctr = oruCenterAt(f);
        return ofRectangle(ctr.x - kW * 0.5f, ctr.y - kH * 0.5f, kW, kH);
    };

    Tracker trOru(cfg60);
    Sequence seqOru(static_cast<std::size_t>(kOruFrames));
    for (int f = 0; f < kOruFrames; ++f) {
        std::vector<Detection> dets;
        if (f < kOccFrom || f > kOccTo) {
            dets.push_back(detOf(oruBoxAt(f), 0.90f));
        }
        seqOru[static_cast<std::size_t>(f)] = trOru.update(dets, timeOf(f, 60.0));
    }

    const int oruId = idOfNearest(seqOru[15], oruCenterAt(15), 25.f);
    c.truth("60fps ORU target confirmed before occlusion", oruId > 0);
    const Track* oruReapp = byId(seqOru[kOccTo + 1], oruId);
    c.truth("60fps OCR recovers ID on reappearance", oruReapp != nullptr && oruReapp->visible);

    int oruLocked = 0;
    float oruMaxErr = 0.f;
    for (int f = kOccTo + 2; f <= 45; ++f) {
        const Track* t = byId(seqOru[static_cast<std::size_t>(f)], oruId);
        if (t && t->visible) {
            ++oruLocked;
            const glm::vec2 tc(t->box.x + t->box.width * 0.5f, t->box.y + t->box.height * 0.5f);
            oruMaxErr = std::max(oruMaxErr, glm::distance(tc, oruCenterAt(f)));
        }
    }
    c.eq("60fps frames locked onto reversed target after ORU", oruLocked, 45 - (kOccTo + 2) + 1);
    c.le("60fps ORU max center error (px)", oruMaxErr, 20.f);

    return makeResult("T-11", "60fps nominalDtSec=1/60: dtFrames==1, CV + ORU recovery", c);
}

// H-01..H-05  Hungarian solver
struct BruteForceBest {
    double   cost = std::numeric_limits<double>::infinity();
    std::vector<int> assign;
};

// Brute-force optimum when rows <= cols (small instances: n <= 6, m <= 7)
BruteForceBest bruteForceBest(const std::vector<std::vector<double>>& cost) {
    BruteForceBest best;
    const int n = static_cast<int>(cost.size());
    const int m = n > 0 ? static_cast<int>(cost[0].size()) : 0;
    std::vector<int> cols(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) cols[static_cast<std::size_t>(i)] = i;

    do {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += cost[static_cast<std::size_t>(i)][static_cast<std::size_t>(cols[static_cast<std::size_t>(i)])];
        if (sum < best.cost) {
            best.cost = sum;
            best.assign.assign(cols.begin(), cols.begin() + n);
        }
    } while (std::next_permutation(cols.begin(), cols.end()));
    return best;
}

TrackerTestResult hungarianIdentity() {
    Checker c;
    const std::vector<std::vector<double>> cost = {{0.0, 5.0, 9.0}, {5.0, 0.0, 4.0}, {9.0, 4.0, 0.0}};
    std::vector<int> a;
    c.truth("solve ok", solveAssignment(cost, a));
    c.eq("size", static_cast<int>(a.size()), 3);
    if (a.size() == 3) {
        c.eq("row0", a[0], 0);
        c.eq("row1", a[1], 1);
        c.eq("row2", a[2], 2);
        c.close("total cost", assignmentCost(cost, a), 0.0);
    }
    return makeResult("H-01", "assignment: diagonal is optimal", c);
}

TrackerTestResult hungarianPermutation() {
    Checker c;
    // Optimal assignment is (2, 0, 1)
    const std::vector<std::vector<double>> cost = {{9.0, 4.0, 1.0}, {1.0, 9.0, 4.0}, {4.0, 1.0, 9.0}};
    std::vector<int> a;
    c.truth("solve ok", solveAssignment(cost, a));
    if (a.size() == 3) {
        c.eq("row0", a[0], 2);
        c.eq("row1", a[1], 0);
        c.eq("row2", a[2], 1);
        c.close("total cost", assignmentCost(cost, a), 3.0);
    }
    return makeResult("H-02", "assignment: non-trivial permutation", c);
}

TrackerTestResult hungarianRectangular() {
    Checker c;
    // 2x3: optimal is (0, 2) -> 1 + 1 = 2
    const std::vector<std::vector<double>> wide = {{1.0, 2.0, 3.0}, {3.0, 2.0, 1.0}};
    std::vector<int> a;
    c.truth("2x3 solve ok", solveAssignment(wide, a));
    if (a.size() == 2) {
        c.eq("2x3 row0", a[0], 0);
        c.eq("2x3 row1", a[1], 2);
        c.close("2x3 cost", assignmentCost(wide, a), 2.0);
    }

    // 3x2: optimal is row0->col0(1) + row2->col1(1) = 2, row1 unassigned
    const std::vector<std::vector<double>> tall = {{1.0, 9.0}, {5.0, 8.0}, {7.0, 1.0}};
    std::vector<int> b;
    c.truth("3x2 solve ok", solveAssignment(tall, b));
    if (b.size() == 3) {
        c.close("3x2 cost", assignmentCost(tall, b), 2.0);
        c.eq("3x2 assigned count", (b[0] >= 0 ? 1 : 0) + (b[1] >= 0 ? 1 : 0) + (b[2] >= 0 ? 1 : 0), 2);
        c.truth("3x2 assignments are distinct", b[0] != b[1] && b[1] != b[2] && b[0] != b[2]);
    }
    return makeResult("H-03", "assignment: rectangular 2x3 and 3x2", c);
}

TrackerTestResult hungarianInfeasible() {
    Checker c;
    const double BIG = kInfeasibleCost;
    // row0 can only go to col2; must not steal col0/col1 from rows that actually need them
    const std::vector<std::vector<double>> cost = {
        {BIG, BIG, 1.0},
        {BIG, 2.0, BIG},
        {3.0, BIG, BIG},
    };
    std::vector<int> a;
    c.truth("solve ok", solveAssignment(cost, a));
    if (a.size() == 3) {
        c.eq("row0", a[0], 2);
        c.eq("row1", a[1], 1);
        c.eq("row2", a[2], 0);
        c.close("total cost", assignmentCost(cost, a), 6.0);
    }

    // All infeasible: must still return a valid (big-M) assignment instead of crashing or looping
    const std::vector<std::vector<double>> allBad = {{BIG, BIG}, {BIG, BIG}};
    std::vector<int> b;
    c.truth("all-infeasible solve ok", solveAssignment(allBad, b));
    c.eq("all-infeasible still assigns 2", static_cast<int>(b.size()), 2);

    std::vector<int> z1, z2;
    c.truth("empty ok", solveAssignment({}, z1));
    c.eq("empty size", static_cast<int>(z1.size()), 0);
    c.truth("zero-column ok", solveAssignment(std::vector<std::vector<double>>{{}, {}}, z2));
    c.eq("zero-column rows", static_cast<int>(z2.size()), 2);
    if (z2.size() == 2) {
        c.eq("zero-column row0", z2[0], -1);
        c.eq("zero-column row1", z2[1], -1);
    }

    // Non-finite values / ragged matrices must be rejected (return false) without throwing
    std::vector<int> b1, b2;
    c.falsity("NaN rejected",
              solveAssignment(std::vector<std::vector<double>>{{1.0, std::nan("")}, {2.0, 3.0}}, b1));
    c.falsity("ragged rejected",
              solveAssignment(std::vector<std::vector<double>>{{1.0, 2.0}, {3.0}}, b2));
    return makeResult("H-04", "assignment: infeasible (big-M) edges and invalid inputs", c);
}

TrackerTestResult hungarianVsBruteForce() {
    Checker c;
    std::mt19937                           rng(2024u);
    std::uniform_real_distribution<double> u(0.0, 10.0);

    int    solveFailures = 0;
    int    mismatches    = 0;
    double maxDelta      = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<std::vector<double>> cost6(6, std::vector<double>(6));
        for (auto& row : cost6) for (double& v : row) v = u(rng);
        std::vector<int> a6;
        if (!solveAssignment(cost6, a6)) ++solveFailures;
        const BruteForceBest b6 = bruteForceBest(cost6);
        const double d6 = std::fabs(assignmentCost(cost6, a6) - b6.cost);
        maxDelta = std::max(maxDelta, d6);
        if (d6 > 1e-9) ++mismatches;

        // 5x7 (rectangular, rows < cols)
        std::vector<std::vector<double>> cost57(5, std::vector<double>(7));
        for (auto& row : cost57) for (double& v : row) v = u(rng);
        std::vector<int> a57;
        if (!solveAssignment(cost57, a57)) ++solveFailures;
        const BruteForceBest b57 = bruteForceBest(cost57);
        const double d57 = std::fabs(assignmentCost(cost57, a57) - b57.cost);
        maxDelta = std::max(maxDelta, d57);
        if (d57 > 1e-9) ++mismatches;

        // 7x5 (rows > cols, exercises transpose branch): transposing yields 5x7 for brute-force check
        std::vector<std::vector<double>> cost75(7, std::vector<double>(5));
        for (auto& row : cost75) for (double& v : row) v = u(rng);
        std::vector<int> a75;
        if (!solveAssignment(cost75, a75)) ++solveFailures;
        std::vector<std::vector<double>> t75(5, std::vector<double>(7));
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 5; ++j) {
                t75[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] =
                    cost75[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            }
        }
        const BruteForceBest b75 = bruteForceBest(t75);
        const double d75 = std::fabs(assignmentCost(cost75, a75) - b75.cost);
        maxDelta = std::max(maxDelta, d75);
        if (d75 > 1e-9) ++mismatches;
    }

    c.eq("solve() failures", solveFailures, 0);
    c.eq("mismatches vs brute force (60 problems)", mismatches, 0);
    c.le("max cost delta", maxDelta, 1e-9);
    c.info("problems", "20x 6x6 + 20x 5x7 + 20x 7x5(transposed)");
    return makeResult("H-05", "assignment: 60 random problems vs brute force", c);
}

// K-01..K-03  Kalman filter
TrackerTestResult kalmanConvergence() {
    Checker c;
    SortKalman kf;
    const float vx = 5.f, vy = 2.f;
    float cx = 100.f, cy = 100.f;
    const float s = 3200.f, r = 0.5f;
    kf.init(cx, cy, s, r);
    for (int i = 0; i < 25; ++i) {
        kf.predict(1.0);
        cx += vx;
        cy += vy;
        if (!kf.correct(cx, cy, s, r)) {
            c.truth("correct ok", false);
            break;
        }
    }
    const KalmanBox b = kf.box();
    c.close("filtered cx", b.x + b.w * 0.5, cx, 1.0);
    c.close("filtered cy", b.y + b.h * 0.5, cy, 1.0);
    c.close("filtered area", b.w * b.h, s, 0.05 * s);
    c.close("dt recorded", kf.lastDtFrames(), 1.0, 1e-12);
    return makeResult("K-01", "kalman: converges on constant-velocity target", c);
}

TrackerTestResult kalmanMahalanobisGate() {
    Checker c;
    SortKalman kf;
    const float s = 3200.f, r = 0.5f;
    kf.init(400.f, 300.f, s, r);

    // Let filter converge under constant velocity first, then verify gate calibration
    float cx = 400.f, cy = 300.f;
    for (int i = 0; i < 20; ++i) {
        kf.predict(1.0);
        cx += 3.f;
        cy += 1.f;
        kf.correct(cx, cy, s, r);
    }
    kf.predict(1.0);
    const float px = kf.centerX();
    const float py = kf.centerY();

    const double dNear  = kf.measurementDistanceSq(px + 2.f, py + 1.f, s, r);
    const double dAccel = kf.measurementDistanceSq(px + 15.f, py, s, r);   // normal acceleration
    const double dFar   = kf.measurementDistanceSq(px + 200.f, py, s, r);  // large jump

    c.le("d2 (2px jitter)", dNear, 9.4877);
    c.le("d2 (15px acceleration must still pass)", dAccel, 9.4877);
    c.ge("d2 (200px jump must be rejected)", dFar, 9.4877);
    c.info("d2 2px / 15px / 200px", num(dNear, 4) + " / " + num(dAccel, 3) + " / " + num(dFar, 3));

    // Invalid measurements -> rejected while keeping state finite
    c.falsity("correct() rejects NaN", kf.correct(std::nanf(""), 0.f, s, r));
    c.falsity("correct() rejects s<=0", kf.correct(400.f, 300.f, 0.f, r));
    c.truth("state still finite", kf.stateFinite());
    return makeResult("K-02", "kalman: Mahalanobis gate separates good/outlier", c);
}

TrackerTestResult kalmanDegenerate() {
    Checker c;
    SortKalman kf;
    // Degenerate input: 1x1 box
    kf.init(10.f, 10.f, 1.f, 1.f);
    for (int i = 0; i < 5; ++i) {
        kf.predict(1.0);
        kf.correct(10.f + static_cast<float>(i), 10.f, 1.f, 1.f);
    }
    const KalmanBox b = kf.box();
    c.truth("box finite", std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.w) && std::isfinite(b.h));
    c.truth("w > 0", b.w > 0.f);
    c.truth("h > 0", b.h > 0.f);

    // Calling before init() must be safe
    SortKalman raw;
    raw.predict(1.0);
    raw.correct(1.f, 1.f, 1.f, 1.f);
    c.eq("uninitialised correct() returns false", raw.correct(1.f, 1.f, 1.f, 1.f), 0);
    c.falsity("uninitialised stateFinite", raw.stateFinite());

    // Extreme dt must not corrupt state
    SortKalman kf2;
    kf2.init(0.f, 0.f, 3200.f, 0.5f);
    kf2.predict(0.0);      // invalid dt -> treated as 1
    kf2.predict(-5.0);
    kf2.predict(1e9);
    c.truth("extreme dt keeps state finite", kf2.stateFinite());
    return makeResult("K-03", "kalman: degenerate sizes and extreme dt", c);
}

// E-01  Robustness: empty frames / bad detections / bad timestamps
TrackerTestResult robustness() {
    Checker c;
    Tracker tr;
    const ofRectangle goodBox(200.f, 200.f, 40.f, 80.f);

    c.eq("empty frame on fresh tracker", static_cast<int>(tr.update({}, 0.0).size()), 0);
    c.eq("track count after empty frame", tr.trackCount(), 0);

    // Bad detections: NaN coordinates, negative size, NaN score, negative score
    std::vector<Detection> bad;
    {
        Detection d;
        d.box = ofRectangle(std::nanf(""), 10.f, 40.f, 80.f);
        bad.push_back(d);
    }
    {
        Detection d;
        d.box = ofRectangle(10.f, 10.f, -40.f, 80.f);
        bad.push_back(d);
    }
    {
        Detection d;
        d.box = ofRectangle(10.f, 10.f, 40.f, 80.f);
        d.score = std::nanf("");
        bad.push_back(d);
    }
    {
        Detection d;
        d.box = ofRectangle(10.f, 10.f, 40.f, 80.f);
        d.score = -1.f;
        bad.push_back(d);
    }
    c.eq("all-bad frame yields nothing", static_cast<int>(tr.update(bad, timeOf(1)).size()), 0);
    c.eq("bad detections never create tracks", tr.trackCount(), 0);

    // Bad timestamps: NaN, backwards, large jump. Track must still confirm.
    c.eq("NaN timestamp frame", static_cast<int>(tr.update({detOf(goodBox)}, std::nan("")).size()), 0);
    c.eq("backwards timestamp frame", static_cast<int>(tr.update({detOf(goodBox)}, 0.0).size()), 0);
    const std::vector<Track> out = tr.update({detOf(goodBox)}, 5.0);   // large time jump
    c.eq("after time jump the track confirms", static_cast<int>(out.size()), 1);
    if (!out.empty()) {
        c.eq("id", out[0].id, 1);
        c.truth("box finite", std::isfinite(out[0].box.x) && std::isfinite(out[0].box.width));
        c.close("footPx.x == box center x", out[0].footPx.x, out[0].box.x + out[0].box.width * 0.5f, 1e-4);
        c.close("footPx.y == box bottom", out[0].footPx.y, out[0].box.y + out[0].box.height, 1e-4);
        c.truth("courtM left at 0", out[0].courtM.x == 0.f && out[0].courtM.y == 0.f);
        c.eq("playerIndex default", out[0].playerIndex, -1);
        c.truth("team default Unknown", out[0].team == Team::Unknown);
        c.truth("visible", out[0].visible);
        c.close("lostSec", out[0].lostSec, 0.0, 1e-6);
    }

    TrackerConfig badCfg;
    badCfg.maxAge = 0;
    c.falsity("setConfig rejects maxAge=0", tr.setConfig(badCfg));
    badCfg = TrackerConfig{};
    badCfg.iouGate = 0.f;
    c.falsity("setConfig rejects iouGate=0", tr.setConfig(badCfg));
    badCfg = TrackerConfig{};
    badCfg.lowScore = 0.9f;   // >= highScore
    c.falsity("setConfig rejects lowScore>=highScore", tr.setConfig(badCfg));
    badCfg = TrackerConfig{};
    badCfg.nominalDtSec = 0.0;
    c.falsity("setConfig rejects nominalDtSec=0", tr.setConfig(badCfg));
    c.truth("default config still valid", validateTrackerConfig(TrackerConfig{}));
    c.truth("rejected config did not clobber the live one", tr.config().maxAge == 30);

    return makeResult("E-01", "robustness: empty/bad detections, bad timestamps, config guards", c);
}

// E-02  Per-frame latency (runs on worker thread; must not bottleneck analysis)
TrackerTestResult performance() {
    Checker c;
    const int kFrames = 300;
    std::vector<Target> targets;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 4; ++i) {
            Target t;
            t.x0 = 150.f + 400.f * static_cast<float>(i);
            t.y0 = 200.f + 300.f * static_cast<float>(j);
            t.vx = (static_cast<float>(i) - 1.5f) * 0.3f;
            t.vy = (static_cast<float>(j) - 1.f) * 0.2f;
            targets.push_back(t);
        }
    }

    Tracker tr;
    // Warm-up (first frame allocates OpenCV matrices)
    tr.update(detsOfTargets(targets, 0), timeOf(0));

    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < kFrames; ++f) {
        tr.update(detsOfTargets(targets, f), timeOf(f));
    }
    const auto   t1  = std::chrono::steady_clock::now();
    const double ms  = std::chrono::duration<double, std::milli>(t1 - t0).count() / kFrames;

    c.lt("avg ms per frame (12 targets)", ms, 5.0);
    c.info("frames", std::to_string(kFrames));
    return makeResult("E-02", "performance: 12 targets / 12 detections per frame", c);
}

using ScenarioFn = TrackerTestResult (*)(const TrackerConfig&);

struct ScenarioEntry {
    const char* id;
    const char* title;
    ScenarioFn  fn;
};

const ScenarioEntry kScenarios[] = {
    {"T-01", "3 targets, constant velocity, noiseless", &scenarioT01},
    {"T-02", "2 targets crossing", &scenarioT02},
    {"T-03", "target lost for 26 frames", &scenarioT03},
    {"T-04", "single-frame phantom detection", &scenarioT04},
    {"T-05", "10 targets with +-2px jitter", &scenarioT05},
    {"T-06", "target vanishes permanently", &scenarioT06},
    {"T-07", "reset() semantics", &scenarioT07},
    {"T-08", "low-score detections sustain a track", &scenarioT08},
    {"T-09", "OC-SORT OCR+ORU occlusion recovery", &scenarioT09},
    {"T-10", "OC-SORT OCM crossing preservation", &scenarioT10},
};

// Run all scenarios with broken config and require at least minFailures failures
TrackerTestResult mutationCheck(const char* id, const char* title, const TrackerConfig& broken,
                                int minFailures) {
    Checker c;
    std::vector<std::string> failed;
    for (const ScenarioEntry& e : kScenarios) {
        const TrackerTestResult r = e.fn(broken);
        if (!r.pass) failed.push_back(e.id);
    }
    c.ge("scenarios that fail under the mutation", static_cast<double>(failed.size()),
         static_cast<double>(minFailures));
    c.info("failing scenarios", failed.empty() ? std::string("none") : joinStrings(failed));
    return makeResult(id, title, c);
}

} // namespace

std::vector<TrackerTestResult> runTrackerSelfTest() {
    const TrackerConfig cfg;   // defaults match config.json defaults in ARCHITECTURE 8
    std::vector<TrackerTestResult> out;

    for (const ScenarioEntry& e : kScenarios) out.push_back(e.fn(cfg));
    out.push_back(sixtyFpsNominalDt(cfg));

    out.push_back(hungarianIdentity());
    out.push_back(hungarianPermutation());
    out.push_back(hungarianRectangular());
    out.push_back(hungarianInfeasible());
    out.push_back(hungarianVsBruteForce());

    out.push_back(kalmanConvergence());
    out.push_back(kalmanMahalanobisGate());
    out.push_back(kalmanDegenerate());

    out.push_back(robustness());
    out.push_back(performance());

    {
        TrackerConfig broken = cfg;
        broken.maxAge = 1;   // delete immediately on loss -> long-occlusion and permanent-loss cases must fail
        out.push_back(mutationCheck("MT-01", "mutation: maxAge 30 -> 1 (expect >= 2 failures)", broken, 2));
    }
    {
        TrackerConfig broken = cfg;
        broken.iouGate = 0.99f;   // gate too strict -> fails to associate even during initialization
        out.push_back(mutationCheck("MT-02", "mutation: iouGate 0.30 -> 0.99 (expect >= 2 failures)", broken, 2));
    }
    {
        TrackerConfig broken = cfg;
        broken.lowScore  = 0.60f;   // disable low-score band completely: 0.30 detections get dropped
        broken.highScore = 0.70f;
        out.push_back(mutationCheck("MT-03",
                                    "mutation: low-score band disabled (T-08 must fail)", broken, 1));
    }

    return out;
}

std::string formatTrackerSelfTestReport(const std::vector<TrackerTestResult>& results,
                                        const std::string& generatedAt) {
    const TrackerConfig cfg;
    int passed = 0;
    for (const TrackerTestResult& r : results) {
        if (r.pass) ++passed;
    }

    std::ostringstream s;
    s << "BASKETVISION - TRACKER SELF-TEST\n";
    s << "generated : " << generatedAt << "\n";
    s << "compiled  : " << __DATE__ << " " << __TIME__ << "\n";
    s << std::fixed << std::setprecision(3);
    s << "tracker   : maxAge=" << cfg.maxAge << " nInit=" << cfg.nInit
      << " maxAgeTentative=" << cfg.maxAgeTentative
      << " iouGate=" << cfg.iouGate << " iouGateLow=" << cfg.iouGateLow
      << " highScore=" << cfg.highScore << " lowScore=" << cfg.lowScore
      << " chi2=" << cfg.mahalanobisChi2
      << " nominalDtSec=" << cfg.nominalDtSec
      << " occludedIou=" << cfg.occludedIou << "\n";
    s << "coverage  : T-01..T-11 (synthetic sequences incl. OC-SORT OCR/ORU/OCM & 60fps nominalDtSec) + H-01..H-05 (Hungarian, incl. brute-force"
         " cross-check) + K-01..K-03 (7-state Kalman) + E-01/E-02 (robustness, timing)"
         " + MT-01..MT-03 (mutation)\n\n";

    for (const TrackerTestResult& r : results) {
        s << (r.pass ? "[PASS] " : "[FAIL] ") << r.id << "  " << r.title << "\n";
        s << "       " << r.detail << "\n";
    }

    int failed = static_cast<int>(results.size()) - passed;
    s << "\nRESULT: " << passed << "/" << results.size()
      << (failed == 0 ? " PASS" : " FAIL") << "\n";
    return s.str();
}

} // namespace bv
