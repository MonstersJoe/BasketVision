#include "Tracker.h"

#include "Hungarian.h"
#include "SortKalman.h"

#include "ofLog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace bv {
namespace {

// Big-M sentinel in the cost matrix representing an infeasible edge. After
// solving, any assignment landing on big-M is discarded (it only keeps the
// assignment matrix solvable).
constexpr double kBigCost = 1e6;

float iou(const ofRectangle& a, const ofRectangle& b) {
    if (!(a.width > 0.f) || !(a.height > 0.f) || !(b.width > 0.f) || !(b.height > 0.f)) {
        return 0.f;
    }
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.width, b.x + b.width);
    const float y2 = std::min(a.y + a.height, b.y + b.height);
    const float iw = x2 - x1;
    const float ih = y2 - y1;
    if (!(iw > 0.f) || !(ih > 0.f)) return 0.f;

    const float inter = iw * ih;
    const float uni   = a.width * a.height + b.width * b.height - inter;
    if (!(uni > 0.f)) return 0.f;
    return std::clamp(inter / uni, 0.f, 1.f);
}

bool boxFinite(const ofRectangle& b) {
    return std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.width) &&
           std::isfinite(b.height);
}

// Checks whether a detection is usable: finite box coordinates, positive size, finite score.
bool detectionUsable(const Detection& d) {
    if (!boxFinite(d.box)) return false;
    if (!(d.box.width > 0.f) || !(d.box.height > 0.f)) return false;
    return std::isfinite(d.score);
}

// Measurement vector (also used for initialization: s = w*h, r = w/h)
struct Measurement {
    float cx = 0.f;
    float cy = 0.f;
    float s  = 0.f;
    float r  = 0.f;
};

Measurement measurementOf(const ofRectangle& b) {
    Measurement m;
    m.cx = b.x + b.width * 0.5f;
    m.cy = b.y + b.height * 0.5f;
    m.s  = b.width * b.height;
    m.r  = (b.height > 0.f) ? (b.width / b.height) : 1.f;
    return m;
}

ofRectangle toRectangle(const KalmanBox& b) {
    return ofRectangle(b.x, b.y, b.w, b.h);
}

struct SortTrack {
    int        id      = -1;
    SortKalman kf;

    int    hits            = 0;   // cumulative successful associations (= total hits in track lifetime)
    int    missed          = 0;   // **current** consecutive missed frames
    double lastMatchSec    = 0.0; // timestamp of most recent hit (for computing lostSec)
    float  score           = 0.f; // detection score from most recent association

    ofRectangle box;              // estimated box for current frame (predict -> correct after match)
    bool        hasBox = false;

    // Observation-centric history for OC-SORT (OCM + OCR + ORU).
    struct ObsEntry {
        int   frame = -1;
        float cx    = 0.f;
        float cy    = 0.f;
    };
    static constexpr int              kMaxObsHist = 8;
    std::array<ObsEntry, kMaxObsHist> obsHist{};
    int                               obsCount     = 0;
    ofRectangle                       lastObsBox;
    int                               lastObsFrame = -1;
    bool                              hasLastObs   = false;

    bool confirmed(int nInit) const { return hits >= nInit; }
};

// Computes unit motion direction from observation-centric history (OC-SORT OCM).
// Returns false if fewer than 2 observations exist or displacement is below 2 px.
bool obsDirection(const SortTrack& t, int deltaFrames, float& dx, float& dy) {
    if (t.obsCount < 2) return false;
    const int latestIdx = (t.obsCount - 1) % SortTrack::kMaxObsHist;
    const int stepsBack = std::min({t.obsCount - 1, std::max(1, deltaFrames), SortTrack::kMaxObsHist - 1});
    const int prevIdx   = (t.obsCount - 1 - stepsBack) % SortTrack::kMaxObsHist;
    const float vx = t.obsHist[static_cast<std::size_t>(latestIdx)].cx -
                     t.obsHist[static_cast<std::size_t>(prevIdx)].cx;
    const float vy = t.obsHist[static_cast<std::size_t>(latestIdx)].cy -
                     t.obsHist[static_cast<std::size_t>(prevIdx)].cy;
    const float len = std::sqrt(vx * vx + vy * vy);
    if (!(len >= 2.0f)) return false;
    dx = vx / len;
    dy = vy / len;
    return true;
}

// Hungarian assignment: tracks x dets cost matrix = 1 - IoU (+ optional OCM
// angular consistency penalty) with IoU and Mahalanobis hard gates.
// Returns trackToDet sized to tracks.size(), with -1 for unmatched tracks.
void associateInto(const std::vector<SortTrack>& tracks,
                   const std::vector<int>& trackIdx,
                   const std::vector<Detection>& dets,
                   const std::vector<int>& detIdx,
                   float iouGate,
                   bool useMahalanobis,
                   double mahalanobisChi2,
                   float ocmWeight,
                   int ocmDeltaFrames,
                   std::vector<double>& cost,
                   std::vector<int>& assignment,
                   std::vector<int>& trackToDet) {
    trackToDet.assign(tracks.size(), -1);
    if (trackIdx.empty() || detIdx.empty()) return;

    const int nt = static_cast<int>(trackIdx.size());
    const int nd = static_cast<int>(detIdx.size());
    const std::size_t cols = static_cast<std::size_t>(nd);

    constexpr int kStackDets = 64;
    std::array<Measurement, kStackDets> detMeasStack;
    std::vector<Measurement> detMeasHeap;
    Measurement* detMeas = nullptr;
    if (nd <= kStackDets) {
        detMeas = detMeasStack.data();
    } else {
        detMeasHeap.resize(static_cast<std::size_t>(nd));
        detMeas = detMeasHeap.data();
    }
    for (int j = 0; j < nd; ++j) {
        detMeas[j] = measurementOf(dets[static_cast<std::size_t>(detIdx[j])].box);
    }

    cost.assign(static_cast<std::size_t>(nt) * cols, kBigCost);
    for (int i = 0; i < nt; ++i) {
        const SortTrack& t = tracks[static_cast<std::size_t>(trackIdx[i])];
        float vx = 0.f, vy = 0.f;
        const bool hasDir = (ocmWeight > 0.f) && t.hasLastObs && obsDirection(t, ocmDeltaFrames, vx, vy);
        const float lcx = t.lastObsBox.x + t.lastObsBox.width * 0.5f;
        const float lcy = t.lastObsBox.y + t.lastObsBox.height * 0.5f;
        const float tx0 = t.box.x;
        const float ty0 = t.box.y;
        const float tx1 = tx0 + t.box.width;
        const float ty1 = ty0 + t.box.height;
        double* row = cost.data() + static_cast<std::size_t>(i) * cols;
        for (int j = 0; j < nd; ++j) {
            const Detection& d = dets[static_cast<std::size_t>(detIdx[j])];
            if (iouGate > 0.f &&
                (d.box.x >= tx1 || d.box.x + d.box.width <= tx0 ||
                 d.box.y >= ty1 || d.box.y + d.box.height <= ty0)) {
                continue;
            }
            const float ov = iou(t.box, d.box);
            if (!(ov >= iouGate)) continue;                       // gate 1: IoU

            const Measurement& m = detMeas[j];
            if (useMahalanobis) {
                if (!(t.kf.measurementDistanceSq(m.cx, m.cy, m.s, m.r) <= mahalanobisChi2)) {
                    continue;                                     // gate 2: Mahalanobis
                }
            }
            double c = 1.0 - static_cast<double>(ov);
            if (hasDir) {
                const float rx = m.cx - lcx;
                const float ry = m.cy - lcy;
                const float rlen = std::sqrt(rx * rx + ry * ry);
                if (rlen >= 2.0f) {
                    const float cosAng = std::clamp((vx * rx + vy * ry) / rlen, -1.f, 1.f);
                    const double angPenalty = 0.5 * (1.0 - static_cast<double>(cosAng));
                    c += static_cast<double>(ocmWeight) * angPenalty;
                }
            }
            row[static_cast<std::size_t>(j)] = c;
        }
    }

    if (!solveAssignmentFlat(cost.data(), nt, nd, assignment)) {
        ofLogError("Tracker") << "Hungarian solver rejected the cost matrix; no association this frame";
        return;
    }

    for (int i = 0; i < static_cast<int>(assignment.size()); ++i) {
        const int j = assignment[static_cast<std::size_t>(i)];
        if (j < 0) continue;
        const double c = cost[static_cast<std::size_t>(i) * cols + static_cast<std::size_t>(j)];
        if (!(c < kBigCost * 0.5)) continue;   // infeasible edge, discard
        trackToDet[static_cast<std::size_t>(trackIdx[static_cast<std::size_t>(i)])] =
            detIdx[static_cast<std::size_t>(j)];
    }
}

// OC-SORT Stage-3 Observation-Centric Recovery (OCR):
// Matches unmatched confirmed lost tracks against remaining high-score
// detections using each track's last real observation box (no Mahalanobis gate).
void associateOcrInto(const std::vector<SortTrack>& tracks,
                      const std::vector<int>& trackIdx,
                      const std::vector<Detection>& dets,
                      const std::vector<int>& detIdx,
                      float iouGateOcr,
                      std::vector<double>& cost,
                      std::vector<int>& assignment,
                      std::vector<int>& trackToDet) {
    trackToDet.assign(tracks.size(), -1);
    if (trackIdx.empty() || detIdx.empty()) return;

    const int nt = static_cast<int>(trackIdx.size());
    const int nd = static_cast<int>(detIdx.size());
    const std::size_t cols = static_cast<std::size_t>(nd);
    cost.assign(static_cast<std::size_t>(nt) * cols, kBigCost);
    for (int i = 0; i < nt; ++i) {
        const SortTrack& t = tracks[static_cast<std::size_t>(trackIdx[i])];
        if (!t.hasLastObs) continue;
        double* row = cost.data() + static_cast<std::size_t>(i) * cols;
        for (int j = 0; j < nd; ++j) {
            const Detection& d = dets[static_cast<std::size_t>(detIdx[j])];
            const float ov = iou(t.lastObsBox, d.box);
            if (!(ov >= iouGateOcr)) continue;
            row[static_cast<std::size_t>(j)] = 1.0 - static_cast<double>(ov);
        }
    }

    if (!solveAssignmentFlat(cost.data(), nt, nd, assignment)) return;
    for (int i = 0; i < static_cast<int>(assignment.size()); ++i) {
        const int j = assignment[static_cast<std::size_t>(i)];
        if (j < 0) continue;
        if (!(cost[static_cast<std::size_t>(i) * cols + static_cast<std::size_t>(j)] < kBigCost * 0.5)) continue;
        trackToDet[static_cast<std::size_t>(trackIdx[static_cast<std::size_t>(i)])] =
            detIdx[static_cast<std::size_t>(j)];
    }
}

} // namespace

struct Tracker::Impl {
    TrackerConfig          cfg;
    std::vector<SortTrack> tracks;

    int    nextId     = 1;
    int    frameIndex = -1;
    double lastTimeSec = std::numeric_limits<double>::quiet_NaN();

    // Log throttling: report each kind of anomaly once to avoid spamming at 30fps
    bool warnedBadTime   = false;
    bool warnedBadDet    = false;
    bool warnedFilter    = false;

    // Reusable per-frame association scratch buffers (eliminates heap churn in update()).
    std::vector<int>    highScratch;
    std::vector<int>    lowScratch;
    std::vector<char>   detUsedScratch;
    std::vector<char>   trackMatchedScratch;
    std::vector<int>    idxTracksScratch;
    std::vector<int>    idxDetsScratch;
    std::vector<double> costScratch;
    std::vector<int>    assignScratch;
    std::vector<int>    trackToDetScratch;

    void applyMatch(SortTrack& t, const Detection& d, int frame, double now) {
        const Measurement m = measurementOf(d.box);

        // OC-SORT Observation-Centric Re-Update (ORU):
        // When recovering after >= 1 missed frames, re-initialize the filter at the last real
        // observation (clearing over-confident pre-occlusion velocity covariance) and replay
        // linearly interpolated virtual measurements to reach the reappearance state cleanly.
        if (cfg.useOcsort && t.missed > 0 && t.hasLastObs && frame > t.lastObsFrame) {
            const int gap = std::min(frame - t.lastObsFrame, std::max(1, cfg.maxAge + 1));
            if (gap >= 2) {
                double oruDt = 1.0;
                if (now > t.lastMatchSec && cfg.nominalDtSec > 0.0 && std::isfinite(cfg.nominalDtSec)) {
                    const double step =
                        (now - t.lastMatchSec) / (static_cast<double>(gap) * cfg.nominalDtSec);
                    if (std::isfinite(step) && step > 0.0) {
                        oruDt = std::clamp(step, 1e-3, std::max(1.0, cfg.maxDtFrames));
                        if (std::abs(oruDt - 1.0) <= 1e-6) oruDt = 1.0;
                    }
                }
                const Measurement m0 = measurementOf(t.lastObsBox);
                t.kf.init(m0.cx, m0.cy, m0.s, m0.r);
                for (int k = 1; k < gap; ++k) {
                    const float a = static_cast<float>(k) / static_cast<float>(gap);
                    t.kf.predict(oruDt);
                    t.kf.correct(m0.cx + a * (m.cx - m0.cx),
                                 m0.cy + a * (m.cy - m0.cy),
                                 m0.s  + a * (m.s  - m0.s),
                                 m0.r  + a * (m.r  - m0.r));
                }
                t.kf.predict(oruDt);
                if (!t.kf.stateFinite()) {
                    t.kf.init(m.cx, m.cy, m.s, m.r);
                }
            }
        }

        if (!t.kf.correct(m.cx, m.cy, m.s, m.r)) {
            if (!warnedFilter) {
                ofLogWarning("Tracker") << "Kalman correct() rejected a measurement; keeping prediction";
                warnedFilter = true;
            }
        }
        t.hits += 1;
        t.missed = 0;
        t.lastMatchSec = now;
        if (std::isfinite(d.score)) t.score = d.score;

        t.lastObsBox   = d.box;
        t.lastObsFrame = frame;
        t.hasLastObs   = true;
        t.obsHist[static_cast<std::size_t>(t.obsCount % SortTrack::kMaxObsHist)] = {frame, m.cx, m.cy};
        t.obsCount += 1;

        if (t.kf.stateFinite()) {
            t.box    = toRectangle(t.kf.box());
            t.hasBox = true;
        } else if (!t.hasBox) {
            t.box    = d.box;   // fallback: use detection box if filter has diverged
            t.hasBox = true;
        }
    }

    // Computes current frame timestamp and step dtFrames relative to the previous frame (with fallback for invalid timestamps).
    double computeFrameStep(double timeSec, double& outNow) {
        outNow = timeSec;
        if (!std::isfinite(outNow)) {
            if (!warnedBadTime) {
                ofLogWarning("Tracker") << "non-finite timeSec; falling back to nominal frame step";
                warnedBadTime = true;
            }
            outNow = std::isfinite(lastTimeSec) ? (lastTimeSec + cfg.nominalDtSec) : 0.0;
        }

        double dtFrames = 1.0;
        if (frameIndex >= 0 && std::isfinite(lastTimeSec)) {
            const double dts = outNow - lastTimeSec;
            if (!(dts > 0.0)) {
                if (!warnedBadTime) {
                    ofLogWarning("Tracker") << "timeSec is not increasing (" << lastTimeSec << " -> " << outNow
                                            << "); treating as one nominal frame";
                    warnedBadTime = true;
                }
                dtFrames = 1.0;
            } else {
                const double hi = std::max(1.0, cfg.maxDtFrames);
                dtFrames = std::clamp(dts / cfg.nominalDtSec, 1e-3, hi);
            }
        }
        return dtFrames;
    }

    // Predicts all tracks and recovers from extreme numerical divergence.
    void predictTracks(double dtFrames) {
        for (SortTrack& t : tracks) {
            t.kf.predict(dtFrames);

            if (!t.kf.stateFinite()) {
                if (!warnedFilter) {
                    ofLogWarning("Tracker") << "Kalman state became non-finite; re-initialising from last box";
                    warnedFilter = true;
                }
                if (t.hasBox) {
                    const Measurement m = measurementOf(t.box);
                    t.kf.init(m.cx, m.cy, m.s, m.r);
                }
            }
            if (t.kf.stateFinite()) {
                t.box    = toRectangle(t.kf.box());
                t.hasBox = true;
            }
        }
    }

    // Splits valid detections into high-score and low-score buckets per ByteTrack thresholds.
    void splitDetections(const std::vector<Detection>& dets,
                         std::vector<int>& high, std::vector<int>& low) {
        high.clear();
        low.clear();
        high.reserve(dets.size());
        low.reserve(dets.size());
        for (int i = 0; i < static_cast<int>(dets.size()); ++i) {
            const Detection& d = dets[static_cast<std::size_t>(i)];
            if (!detectionUsable(d)) {
                if (!warnedBadDet) {
                    ofLogWarning("Tracker") << "dropping unusable detection (non-finite box or non-positive size)";
                    warnedBadDet = true;
                }
                continue;
            }
            if (d.score < cfg.lowScore) continue;
            if (d.score >= cfg.highScore) high.push_back(i);
            else low.push_back(i);
        }
    }

    // Exports confirmed tracks sorted by ID and flags pairwise high-overlap geometric occlusion hints.
    std::vector<Track> buildOutputTracks(double now) const {
        std::vector<Track> out;
        out.reserve(tracks.size());
        for (const SortTrack& t : tracks) {
            if (!t.confirmed(cfg.nInit)) continue;
            if (t.missed > 0 && !cfg.emitLostTracks) continue;

            Track o;
            o.id         = t.id;
            o.box        = t.box;
            o.footPx     = footPoint(t.box);
            o.confidence = t.score;
            o.visible    = (t.missed == 0);
            o.lostSec    = o.visible ? 0.f
                                     : static_cast<float>(std::max(0.0, now - t.lastMatchSec));
            o.occluded   = false;
            o.courtM     = glm::vec2(0.f, 0.f);
            out.push_back(o);
        }
        std::sort(out.begin(), out.end(), [](const Track& a, const Track& b) { return a.id < b.id; });

        for (std::size_t i = 0; i < out.size(); ++i) {
            if (!out[i].visible) continue;
            for (std::size_t j = i + 1; j < out.size(); ++j) {
                if (!out[j].visible) continue;
                if (iou(out[i].box, out[j].box) >= cfg.occludedIou) {
                    out[i].occluded = true;
                    out[j].occluded = true;
                }
            }
        }
        return out;
    }
};

bool validateTrackerConfig(const TrackerConfig& c) {
    if (c.maxAge < 1) return false;
    if (c.nInit < 1) return false;
    if (c.maxAgeTentative < 0) return false;
    if (!(c.iouGate > 0.f && c.iouGate <= 1.f)) return false;
    if (!(c.iouGateLow >= 0.f && c.iouGateLow <= 1.f)) return false;
    if (!(c.highScore > 0.f && c.highScore <= 1.f)) return false;
    if (!(c.lowScore >= 0.f && c.lowScore < c.highScore)) return false;
    if (c.useMahalanobis && !(c.mahalanobisChi2 > 0.0)) return false;
    if (!(c.nominalDtSec > 0.0) || !std::isfinite(c.nominalDtSec)) return false;
    if (!(c.maxDtFrames >= 1.0) || !std::isfinite(c.maxDtFrames)) return false;
    if (!(c.occludedIou > 0.f && c.occludedIou <= 1.f)) return false;
    if (!(c.ocmWeight >= 0.f) || !std::isfinite(c.ocmWeight)) return false;
    if (!(c.iouGateOcr >= 0.f && c.iouGateOcr <= 1.f)) return false;
    if (c.ocmDeltaFrames < 1) return false;
    return true;
}

Tracker::Tracker() : impl_(std::make_unique<Impl>()) {}

Tracker::Tracker(const TrackerConfig& cfg) : impl_(std::make_unique<Impl>()) {
    if (!setConfig(cfg)) {
        ofLogWarning("Tracker") << "Tracker(cfg): invalid config, keeping defaults";
    }
}

Tracker::~Tracker() = default;
Tracker::Tracker(Tracker&&) noexcept = default;
Tracker& Tracker::operator=(Tracker&&) noexcept = default;

bool Tracker::setConfig(const TrackerConfig& cfg) {
    if (!impl_) return false;
    if (!validateTrackerConfig(cfg)) {
        ofLogError("Tracker") << "setConfig rejected: maxAge=" << cfg.maxAge
                              << " nInit=" << cfg.nInit
                              << " maxAgeTentative=" << cfg.maxAgeTentative
                              << " iouGate=" << cfg.iouGate
                              << " iouGateLow=" << cfg.iouGateLow
                              << " highScore=" << cfg.highScore
                              << " lowScore=" << cfg.lowScore
                              << " mahalanobisChi2=" << cfg.mahalanobisChi2
                              << " nominalDtSec=" << cfg.nominalDtSec
                              << " maxDtFrames=" << cfg.maxDtFrames
                              << " occludedIou=" << cfg.occludedIou;
        return false;
    }
    impl_->cfg = cfg;
    return true;
}

const TrackerConfig& Tracker::config() const {
    return impl_->cfg;
}

void Tracker::reset() {
    if (!impl_) return;
    impl_->tracks.clear();
    impl_->nextId      = 1;
    impl_->frameIndex  = -1;
    impl_->lastTimeSec = std::numeric_limits<double>::quiet_NaN();
    impl_->warnedBadTime = false;
    impl_->warnedBadDet  = false;
    impl_->warnedFilter  = false;
    ofLogVerbose("Tracker") << "reset()";
}

int Tracker::trackCount() const {
    return impl_ ? static_cast<int>(impl_->tracks.size()) : 0;
}

int Tracker::confirmedTrackCount() const {
    if (!impl_) return 0;
    int n = 0;
    for (const SortTrack& t : impl_->tracks) {
        if (t.confirmed(impl_->cfg.nInit)) ++n;
    }
    return n;
}

std::vector<Track> Tracker::update(const std::vector<Detection>& dets, double timeSec) {
    if (!impl_) return {};

    Impl& s = *impl_;
    const TrackerConfig& cfg = s.cfg;

    double now = 0.0;
    const double dtFrames = s.computeFrameStep(timeSec, now);
    s.frameIndex += 1;
    const int frame = s.frameIndex;

    s.predictTracks(dtFrames);
    std::vector<int>& high = s.highScratch;
    std::vector<int>& low  = s.lowScratch;
    s.splitDetections(dets, high, low);

    std::vector<char>& detUsed      = s.detUsedScratch;
    std::vector<char>& trackMatched = s.trackMatchedScratch;
    detUsed.assign(dets.size(), 0);
    trackMatched.assign(s.tracks.size(), 0);

    // 3) Stage 1: high-score detections x all tracks (with optional OC-SORT OCM angular penalty)
    {
        std::vector<int>& allTracks = s.idxTracksScratch;
        allTracks.resize(s.tracks.size());
        std::iota(allTracks.begin(), allTracks.end(), 0);
        const float ocmW = cfg.useOcsort ? cfg.ocmWeight : 0.f;
        associateInto(s.tracks, allTracks, dets, high,
                      cfg.iouGate, cfg.useMahalanobis, cfg.mahalanobisChi2,
                      ocmW, cfg.ocmDeltaFrames,
                      s.costScratch, s.assignScratch, s.trackToDetScratch);
        for (int ti = 0; ti < static_cast<int>(s.tracks.size()); ++ti) {
            const int di = s.trackToDetScratch[static_cast<std::size_t>(ti)];
            if (di < 0) continue;
            s.applyMatch(s.tracks[static_cast<std::size_t>(ti)], dets[static_cast<std::size_t>(di)],
                         frame, now);
            detUsed[static_cast<std::size_t>(di)]      = 1;
            trackMatched[static_cast<std::size_t>(ti)] = 1;
        }
    }

    // 4) Stage 2: low-score detections x remaining tracks updated in the previous frame (ByteTrack second association)
    {
        std::vector<int>& remTracks = s.idxTracksScratch;
        remTracks.clear();
        for (int ti = 0; ti < static_cast<int>(s.tracks.size()); ++ti) {
            const std::size_t k = static_cast<std::size_t>(ti);
            if (!trackMatched[k] && s.tracks[k].missed == 0) remTracks.push_back(ti);
        }
        std::vector<int>& remLow = s.idxDetsScratch;
        remLow.clear();
        for (int i : low) {
            if (!detUsed[static_cast<std::size_t>(i)]) remLow.push_back(i);
        }
        if (!remTracks.empty() && !remLow.empty()) {
            associateInto(s.tracks, remTracks, dets, remLow,
                          cfg.iouGateLow, cfg.useMahalanobis,
                          cfg.mahalanobisChi2, 0.f, cfg.ocmDeltaFrames,
                          s.costScratch, s.assignScratch, s.trackToDetScratch);
            for (int ti : remTracks) {
                const int di = s.trackToDetScratch[static_cast<std::size_t>(ti)];
                if (di < 0) continue;
                s.applyMatch(s.tracks[static_cast<std::size_t>(ti)],
                             dets[static_cast<std::size_t>(di)], frame, now);
                detUsed[static_cast<std::size_t>(di)]      = 1;
                trackMatched[static_cast<std::size_t>(ti)] = 1;
            }
        }
    }

    // 4b) Stage 3 (OC-SORT OCR): remaining high-score detections x confirmed lost tracks via last real observation box
    if (cfg.useOcsort && cfg.iouGateOcr > 0.f) {
        std::vector<int>& ocrTracks = s.idxTracksScratch;
        ocrTracks.clear();
        for (int ti = 0; ti < static_cast<int>(s.tracks.size()); ++ti) {
            const std::size_t k = static_cast<std::size_t>(ti);
            if (!trackMatched[k] && s.tracks[k].confirmed(cfg.nInit) &&
                s.tracks[k].missed > 0 && s.tracks[k].hasLastObs) {
                ocrTracks.push_back(ti);
            }
        }
        std::vector<int>& remHigh = s.idxDetsScratch;
        remHigh.clear();
        for (int i : high) {
            if (!detUsed[static_cast<std::size_t>(i)]) remHigh.push_back(i);
        }
        if (!ocrTracks.empty() && !remHigh.empty()) {
            associateOcrInto(s.tracks, ocrTracks, dets, remHigh, cfg.iouGateOcr,
                             s.costScratch, s.assignScratch, s.trackToDetScratch);
            for (int ti : ocrTracks) {
                const int di = s.trackToDetScratch[static_cast<std::size_t>(ti)];
                if (di < 0) continue;
                s.applyMatch(s.tracks[static_cast<std::size_t>(ti)],
                             dets[static_cast<std::size_t>(di)], frame, now);
                detUsed[static_cast<std::size_t>(di)]      = 1;
                trackMatched[static_cast<std::size_t>(ti)] = 1;
            }
        }
    }

    for (std::size_t k = 0; k < s.tracks.size(); ++k) {
        if (!trackMatched[k]) s.tracks[k].missed += 1;
    }

    for (int i : high) {
        const std::size_t di = static_cast<std::size_t>(i);
        if (detUsed[di]) continue;

        const Measurement m = measurementOf(dets[di].box);
        SortTrack t;
        t.id             = s.nextId++;
        t.hits           = 1;
        t.missed         = 0;
        t.lastMatchSec   = now;
        t.score          = dets[di].score;
        t.box            = dets[di].box;
        t.hasBox         = true;
        t.kf.init(m.cx, m.cy, m.s, m.r);
        t.lastObsBox     = dets[di].box;
        t.lastObsFrame   = frame;
        t.hasLastObs     = true;
        t.obsHist[0]     = {frame, m.cx, m.cy};
        t.obsCount       = 1;
        s.tracks.push_back(std::move(t));
    }

    s.tracks.erase(std::remove_if(s.tracks.begin(), s.tracks.end(),
                                  [&cfg](const SortTrack& t) {
                                      const int limit = t.confirmed(cfg.nInit) ? cfg.maxAge
                                                                               : cfg.maxAgeTentative;
                                      return t.missed > limit;
                                  }),
                   s.tracks.end());

    s.lastTimeSec = now;
    return s.buildOutputTracks(now);
}

} // namespace bv
