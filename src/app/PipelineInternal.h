#pragma once

// PipelineInternal -- Private implementation state shared by Pipeline.cpp,
// PipelineStage1.cpp (Stage 1 offline analysis), PipelineReplay.cpp, and
// PipelineReplayPasses.cpp (Stage 2 replay synthesis).
//
// Coordinates:
//   - Bounding boxes and footPx are in source image pixels.
//   - courtM, smoothedCourtM, and velocity estimates are in physical court
//     metres [0, length] x [0, width].

#include "app/CourtReferences.h"
#include "app/Pipeline.h"
#include "app/ReplayEntities.h"

#include "analysis/MetricEngine.h"
#include "vision/ColorFeature.h"
#include "vision/CourtCalibrator.h"
#include "vision/Detector.h"
#include "vision/FootLocator.h"
#include "vision/Tracker.h"

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bv {

inline bool insideCourt(const CourtSpec& s, const glm::vec2& m, float margin) {
    if (!std::isfinite(m.x) || !std::isfinite(m.y)) return false;
    return m.x >= -margin && m.x <= s.length + margin &&
           m.y >= -margin && m.y <= s.width + margin;
}

// Inbounders or corner shooters often step within 0.5 m outside the baseline;
// inset along the sidelines to exclude benches and spectators (metres).
inline bool insidePlayableBaselineMargin(const CourtSpec& s, const glm::vec2& m,
                                         float margin, float sidelineInset) {
    if (!std::isfinite(m.x) || !std::isfinite(m.y)) return false;
    if (insideCourt(s, m, 0.f)) return true;
    return m.x >= -margin && m.x <= s.length + margin &&
           m.y >= sidelineInset && m.y <= s.width - sidelineInset;
}

inline glm::vec2 clampToCourt(const CourtSpec& s, const glm::vec2& m) {
    return {std::clamp(m.x, 0.f, s.length), std::clamp(m.y, 0.f, s.width)};
}

inline float rectIou(const ofRectangle& a, const ofRectangle& b) {
    if (a.width <= 0.f || a.height <= 0.f || b.width <= 0.f || b.height <= 0.f) return 0.f;
    const float area = a.getIntersection(b).getArea();
    const float uni  = a.getArea() + b.getArea() - area;
    return uni > 0.f ? area / uni : 0.f;
}

// Fraction of `inner` covered by `outer` in image pixels, in [0, 1].
inline float boxContainment(const ofRectangle& inner, const ofRectangle& outer) {
    const float innerArea = inner.getArea();
    if (innerArea <= 0.f || outer.width <= 0.f || outer.height <= 0.f) return 0.f;
    return inner.getIntersection(outer).getArea() / innerArea;
}

// When shoe observations are unavailable, box-bottom estimates are kept for replay/metrics only if strictly inside the court.
inline void limitCourtPositions(FrameResult& frame, const CourtSpec& spec, float courtMarginM) {
    frame.onCourt = frame.teamA = frame.teamB = 0;
    for (Track& player : frame.frame.tracks) {
        if (!player.onCourt) continue;
        const float margin = player.positionEstimated ? 0.f : courtMarginM;
        if (!insideCourt(spec, player.courtM, margin)) {
            player.onCourt = false;
            player.team = Team::Unknown;
            continue;
        }
        ++frame.onCourt;
        if (player.team == Team::A) ++frame.teamA;
        if (player.team == Team::B) ++frame.teamB;
    }
    frame.offCourt = static_cast<int>(frame.frame.tracks.size()) - frame.onCourt;
}

struct FloorFeatures {
    std::vector<cv::KeyPoint> points;
    cv::Mat                   descriptors;
};

// Per-track identity state (ledger for the Stage 1 player identity pool).
struct TrackState {
    static constexpr int kHist = 30;

    ColorFeat feat{};
    bool      hasFeat = false;
    int       seen    = 0;
    float     conf    = 0.f;

    int hist[kHist] = {0};
    int histIdx     = 0;
    int histCount   = 0;
    int insideCount = 0;

    Team team         = Team::Unknown;
    Team confirmed    = Team::Unknown;
    Team pendingTeam  = Team::Unknown;
    int  streak       = 0;
    int  labelChanges = 0;
    int  labels       = 0;

    int       demotedUntil = -1;
    glm::vec2 lastCourt{0.f, 0.f};
    double    lastCourtSec = -1.0;
    int       lastUpdate   = 0;

    void pushInside(bool in) {
        if (histCount == kHist) insideCount -= hist[histIdx];
        hist[histIdx] = in ? 1 : 0;
        insideCount += hist[histIdx];
        histIdx = (histIdx + 1) % kHist;
        if (histCount < kHist) ++histCount;
    }
    float insideRatio() const {
        return histCount > 0 ? static_cast<float>(insideCount) / static_cast<float>(histCount) : 0.f;
    }
    void observe(const ColorFeat& f) {
        if (!hasFeat) {
            feat    = f;
            hasFeat = true;
            return;
        }
        constexpr float kA = 0.25f;
        feat.a    += (f.a - feat.a) * kA;
        feat.b    += (f.b - feat.b) * kA;
        feat.v    += (f.v - feat.v) * kA;
        feat.edge += (f.edge - feat.edge) * kA;
        feat.n     = f.n;
    }
    void noteLabel(Team t) {
        if (t == Team::Unknown) return;
        if (team != Team::Unknown && t != team) ++labelChanges;
        ++labels;
        team = t;
    }
    float flipRate() const {
        if (labels <= 6) return 0.f;
        return static_cast<float>(labelChanges) / static_cast<float>(labels);
    }
};

// Direct-indexed sparse ID table with O(1) lookup and ascending-ID iteration.
template <typename T>
struct FlatIdMap {
    static constexpr int      kDirectLimit = 2048;
    std::vector<T>            direct;
    std::vector<std::uint8_t> present;
    std::vector<int>          touched;
    std::map<int, T>          overflow;

    void clear() {
        for (int id : touched) {
            present[static_cast<std::size_t>(id)] = 0;
            direct[static_cast<std::size_t>(id)]  = T{};
        }
        touched.clear();
        overflow.clear();
    }

    T& operator[](int id) {
        if (id >= 0 && id < kDirectLimit) {
            const std::size_t idx = static_cast<std::size_t>(id);
            if (idx >= direct.size()) {
                const std::size_t next =
                    std::min<std::size_t>(kDirectLimit, std::max<std::size_t>(idx + 64, direct.size() * 2));
                direct.resize(next);
                present.resize(next, 0);
            }
            if (!present[idx]) {
                present[idx] = 1;
                touched.push_back(id);
            }
            return direct[idx];
        }
        return overflow[id];
    }

    T* find(int id) {
        if (id >= 0 && static_cast<std::size_t>(id) < present.size()) {
            const std::size_t idx = static_cast<std::size_t>(id);
            return present[idx] ? &direct[idx] : nullptr;
        }
        const auto it = overflow.find(id);
        return it == overflow.end() ? nullptr : &it->second;
    }

    const T* find(int id) const {
        if (id >= 0 && static_cast<std::size_t>(id) < present.size()) {
            const std::size_t idx = static_cast<std::size_t>(id);
            return present[idx] ? &direct[idx] : nullptr;
        }
        const auto it = overflow.find(id);
        return it == overflow.end() ? nullptr : &it->second;
    }

    bool contains(int id) const { return find(id) != nullptr; }

    void prepareSorted() { std::sort(touched.begin(), touched.end()); }

    template <typename Fn>
    void forEachSorted(Fn&& fn) const {
        auto it = overflow.begin();
        for (; it != overflow.end() && it->first < 0; ++it) fn(it->first, it->second);
        for (int id : touched) fn(id, direct[static_cast<std::size_t>(id)]);
        for (; it != overflow.end(); ++it) fn(it->first, it->second);
    }
};

struct ReplayEstimate {
    Track track;
    bool  hadConfirmedTeam = false;
    bool  bridged          = false;
    int   support          = 0;
    bool  jerseyObserved   = false;
    bool  screenBridged    = false;
};

struct ReplayObservation {
    const Track*       track = nullptr;
    const FrameResult* frame = nullptr;
    explicit operator bool() const { return track != nullptr; }
    double time() const { return frame->frame.timeSec; }
    int    index() const { return frame->frame.frameIndex; }
};

struct ReplayEvidence {
    const Track*      current = nullptr;
    ReplayObservation before, after;
    ReplayObservation playerBefore, playerAfter;
    int               recent       = 0;
    int               futureRecent = 0;
    std::array<int, 3> jerseyVotes{}, confirmedVotes{};

    Team observedJersey(int required) const {
        const int a = jerseyVotes[static_cast<int>(Team::A)];
        const int b = jerseyVotes[static_cast<int>(Team::B)];
        if (a >= required && b == 0) return Team::A;
        if (b >= required && a == 0) return Team::B;
        return Team::Unknown;
    }
    Team displayTeam(Team history, Team jersey, int required) const {
        if (jersey == Team::Unknown || jersey == history) return history;
        const int jVotes = jerseyVotes[static_cast<int>(jersey)];
        const int hVotes = jerseyVotes[static_cast<int>(history)];
        if (jVotes >= required && hVotes == 0) return jersey;
        if (confirmedVotes[static_cast<int>(history)] >= required) return history;
        return jersey;
    }
};

struct ReplayOccAnchors {
    ReplayObservation before, after;
};

struct ReplayOnlineHandoff {
    int         previousTrack = -1;
    Team        team          = Team::Unknown;
    std::string jersey;
};

using ShirtList = std::vector<std::pair<int, Team>>;

inline constexpr std::size_t kReplayCacheSlots  = 4096; // Power of two for O(1) generation-tagged slot indexing
inline constexpr std::size_t kReplayJerseySlots = 4096; // Bounded 4,096-slot O(1) jersey sampling cache (ARCHITECTURE §12)

inline Team findShirtTeam(const ShirtList* shirts, int trackId) {
    if (!shirts) return Team::Unknown;
    for (const auto& kv : *shirts) {
        if (kv.first == trackId) return kv.second;
    }
    return Team::Unknown;
}

inline const ReplayOnlineHandoff* findOnlineHandoff(
    const std::vector<std::pair<int, ReplayOnlineHandoff>>& list, int id) {
    for (const auto& kv : list) {
        if (kv.first == id) return &kv.second;
    }
    return nullptr;
}

struct Pipeline::Impl {
    struct TrackSpan {
        int first = std::numeric_limits<int>::max();
        int last  = -1;
    };
    struct JerseyCandidatePatch {
        int      trackId = -1;
        cv::Rect torso;
        cv::Rect shorts;
    };
    struct JerseyRowBand {
        int y0 = 0;
        int y1 = 0;
    };
    struct ShotConfirmedTrack {
        struct Obs {
            int           frameIdx = -1;
            std::uint32_t trackIdx = 0;
        };
        int              trackId = -1;
        std::vector<Obs> obs; // Strictly ascending frameIdx within one contiguous monotonic shot
    };

    struct CachedCourtModelSlot {
        int           frameIndex = -1;
        std::uint64_t stamp      = 0;
        CourtModel    model;
    };
    static constexpr std::size_t kCourtModelLruSlots = 8;

    std::uint64_t             ownerId = 0;
    std::atomic<std::uint64_t> courtModelGen{1};
    PipelineConfig            cfg;
    CourtSpec                 spec;
    FrameCache                cache;
    mutable std::mutex        courtModelMutex;
    CourtModel                courtModel;
    mutable std::array<CachedCourtModelSlot, kCourtModelLruSlots> refCourtLru_{};
    mutable std::uint64_t                                         refCourtLruClock_ = 0;
    Detector                  detector;
    std::unique_ptr<Detector> basketballDetector;
    bool                      wasDalClip     = false;
    bool                      binaryFullGame = false;
    std::string               clipId;
    std::string               requestedCacheDir;
    bool                      resolvedFromSourceAlias = false;
    MatchMetadata             matchMeta;
    CourtReferenceTable       courtReferences;
    ReplayEntities            replayEntities;
    Tracker                   tracker;
    FootLocator               feet;
    std::unique_ptr<CourtCalibrator> calib;
    std::unique_ptr<MetricEngine>    metrics;
    cv::Ptr<cv::ORB>                 orb;

    std::mutex  stage1Mutex;
    std::string activeCourtJson;
    bool        genericDetectorLoaded  = false;
    bool        footLocatorChecked     = false;
    bool        calibratorLoaded       = false;
    bool        basketballModelChecked = false;

    bool        calibValid  = false;
    bool        trusted     = false;
    std::string calibReason = "init";
    std::string calibMode;
    float       calibScore  = 0.f;
    float       visThr      = 0.f;
    float       kpRms       = 0.f;
    bool        lowConf     = false;
    int         heldFrames  = 0;
    double      motionShift = 0.0;
    double      motionScale = 1.0;

    FloorFeatures anchorFeatures;
    int           lastMotionFrame = -999;
    int           anchorFrame     = -1;
    cv::Mat       courtToImage;
    cv::Mat       courtToImageAnchor;

    std::deque<ColorFeat>     samples;
    ColorFeat                 cA, cB;
    bool                      haveCenters = false;
    std::map<int, TrackState> states;
    int                       sinceTeam = 999;
    int                       frameNo   = 0;

    bool     needsCalib = false;
    int      lastFrame  = -999;
    ofPixels analyseScratchPixels;

    mutable std::mutex                     resMutex;
    std::vector<FrameResult>               results;
    std::vector<char>                      have;
    std::vector<std::optional<ReplayBall>> resolvedBalls; // Read-only Layer-1 ball overlay; never mutates replayEntities.balls
    bool                     playerOnlyResults   = false;
    Team                     whiteJerseyTeam     = Team::Unknown;
    bool                     replayIdentityValid = false;
    std::uint64_t                                jerseyCacheVersion  = 1;
    std::filesystem::path                        jerseyCacheFile;
    std::uint64_t                                jerseyCacheKey      = 0;
    mutable bool                                 jerseyCacheDirty    = false;
    mutable std::vector<ShirtList>               replayJerseys;
    mutable std::vector<int>                     replayJerseyFrame;
    mutable std::vector<std::uint64_t>           replayJerseyGen;
    mutable ShirtList                            nonCanonicalShirtsScratch;
    mutable std::vector<unsigned char>           jerseyRowScratch;
    mutable std::vector<JerseyCandidatePatch>    jerseyCandsScratch;
    mutable std::vector<JerseyRowBand>           jerseyBandsScratch;
    mutable std::vector<JerseyRowBand>           jerseyMergedScratch;
    std::uint64_t                                resultsVersion      = 1;
    mutable std::vector<FrameTracks>             replayCache;
    mutable std::vector<std::uint64_t>           replayCacheGen;
    mutable std::uint64_t                        derivedCacheVersion = 0;
    mutable std::vector<std::vector<glm::vec2>>  smoothedCourtM;
    mutable std::vector<std::uint8_t>            smoothedValid;
    mutable std::vector<int>                               shotIds;
    mutable std::vector<std::vector<ShotConfirmedTrack>>   shotConfirmedTracks;
    mutable bool                                           shotIdsBuilt        = false;
    mutable std::vector<std::vector<std::uint8_t>>         trackFlags;
    mutable bool                                           trackFlagsBuilt     = false;
    mutable std::vector<TrackSpan>               trackSpans;
    mutable std::unordered_map<int, TrackSpan>   trackSpanOverflow;
    mutable bool                                 trackSpansBuilt = false;
    mutable FlatIdMap<ReplayEvidence>            scratchIds;
    mutable FlatIdMap<ReplayOccAnchors>          scratchOccAnchors;
    std::atomic<int>                             analysed{0};
    std::atomic<int>                             runFrom{0};
    std::atomic<int>                             runTo{0};
    std::atomic<bool>                            stopFlag{false};
    std::atomic<bool>                            busy{false};
    std::thread                                  worker;
    std::atomic<bool>                            warmupStop{false};
    std::thread                                  warmupWorker;

    bool ensureGenericDetector();
    void ensureFootLocator();
    bool ensureCalibrator();
    void ensureBasketballDetector();
    void reclusterTeams();
    Team assignTeam(const ColorFeat& f, Team prev) const;
    void rescanMissedRegions(Detector& playerDetector, const ofPixels& px,
                             const CourtModel& projection, const std::vector<Detection>& referees,
                             std::vector<Detection>& dets) const;
    void refineShoePositions(const CourtModel& projection, const ofPixels& px,
                             const std::vector<Track*>& tracks, float margin);
    bool updateCalibrationForFrame(int frameIndex, const ofPixels& px,
                                   const std::function<const std::vector<Detection>&()>& motionOccluders);
    void assignTeamIdentities(const ofPixels& px, double t, bool project, bool useBasketballDetector,
                              const CourtModel& projection, const std::vector<Track*>& edgePlayers,
                              FrameResult& out);
    void pushHomography();

    void stopWarmup();
    void onBackgroundFrameStoredLocked(int frameIndex);
    void syncDerivedCachesLocked() const;
    void ensureShotAndTrackMetaLocked() const;
    void ensureTrackSpansLocked() const;
    void loadJerseySidecarLocked(const std::string& tracksPath);
    void flushJerseySidecarLocked() const;
    glm::vec2 cachedReplayCourtMLocked(int frameIndex, std::size_t trackIdx) const;
    glm::vec2 cachedReplayCourtMForTrackLocked(const Track& q, int frameIndex) const;
    std::optional<glm::vec2> cachedTrackVelocityMpsLocked(int trackId, int anchorIndex, int direction) const;
    const ShirtList* sampledJerseys(const FrameResult& frame) const;
    bool tracksCoexisted(int oldId, int newId, int startFrame, int endFrame) const;
    void applyReviewedNumber(int fIdx, int trkId, Track& q) const;
    bool identifyTrackAt(int lookupFrame, Track& q) const;
    void injectRescannedPlayers(int frameIndex, const FrameTracks& replay,
                                std::vector<ReplayEstimate>& estimates) const;
    void injectVerifiedFeet(int frameIndex, const FrameTracks& replay,
                            std::vector<ReplayEstimate>& estimates) const;
    void enforceTeamCap(int frameIndex, FrameTracks& replay, const FlatIdMap<ReplayEvidence>& ids,
                        const std::function<void()>& ensureCurrentShirts) const;
    std::vector<std::pair<int, ReplayOnlineHandoff>> matchOnlineHandoffs(
        const FrameResult& current, const FlatIdMap<ReplayEvidence>& ids,
        double handoffWindow) const;
    void recoverScreenOcclusions(
        double t, double gap, double occGapWindow, double occHandoffWindow,
        const FlatIdMap<ReplayEvidence>& ids, const FlatIdMap<ReplayOccAnchors>& occAnchors,
        const FrameTracks& replay, std::vector<ReplayEstimate>& estimates) const;
    void finalizeReplayMarkers(int frameIndex, std::vector<ReplayEstimate>& estimates, FrameTracks& replay,
                               const FlatIdMap<ReplayEvidence>& ids,
                               const std::function<void()>& ensureCurrentShirts,
                               const std::function<void(Track&&)>& insertMarker) const;
    // Return raw offline ball at 0-based frame index fi when present, else resolved live-play
    // overlay ball (court metres). Caller must hold resMutex.
    std::optional<ReplayBall> replayBallAtLocked(int fi) const {
        if (fi < 0) return std::nullopt;
        const std::size_t u = static_cast<std::size_t>(fi);
        if (u < replayEntities.balls.size() && replayEntities.balls[u].has_value()) {
            return replayEntities.balls[u];
        }
        if (u < resolvedBalls.size() && resolvedBalls[u].has_value()) {
            return resolvedBalls[u];
        }
        return std::nullopt;
    }

    FrameTracks computeReplayTracksLocked(const FrameResult& current, bool isCanonicalResult, int depth = 0) const;
};

} // namespace bv
