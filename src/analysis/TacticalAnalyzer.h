#pragma once

// TacticalAnalyzer -- Pure court-metric tactical breakdown engine (ADR-0006).
//
// Layering rule (ADR-0002): depends ONLY on core/Types.h, core/CourtSpec.h,
// analysis/MetricEngine.h, and the C++ standard library. Never includes
// OpenCV, image/GL headers, vision/, or ui/.
//
// Coordinates and units:
//   - All distances and coordinates are in court metres (m) in the fixed
//     court frame [0, spec.length] x [0, spec.width].
//   - Time is in seconds (double); frame indices are 0-based integers.
//   - Player continuity across raw tracker ID switches uses Track::selectionId().
//
// Full-game scalability hooks:
//   - buildSegments() accepts lightweight FrameSummary entries (~112 bytes/frame)
//     so 300k-frame full-game clips can be segmented in milliseconds without
//     materializing every FrameTracks into memory.
//   - buildPairwiseSeries() accepts a FrameProvider callback over a bounded
//     [startFrame, endFrame] window rather than requiring all clip frames.

#include "analysis/MetricEngine.h"
#include "core/CourtSpec.h"
#include "core/Types.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace bv {

// Lightweight per-frame metric summary used for O(N) shot & possession segmentation.
// All spatial fields are in court metres [0, spec.length] x [0, spec.width];
// timeSec is in seconds and frameIndex is 0-based.
struct FrameSummary {
    int    frameIndex       = 0;
    double timeSec          = 0.0;
    bool   calibTrusted     = false;
    int    countA           = 0;
    int    countB           = 0;
    float  meanXA           = 0.f;
    float  meanXB           = 0.f;
    float  hoopDistLeftA    = 0.f;
    float  hoopDistLeftB    = 0.f;
    float  hoopDistRightA   = 0.f;
    float  hoopDistRightB   = 0.f;
    bool   hasBall          = false;
    float  ballX            = 0.f;
    Team   ballOwnerHint    = Team::Unknown; // Closest team within ballOwnerRadiusM of ball

    // Possession Recognition v2 extensions (ADR-0010, backward-compatible defaults)
    float  meanYA           = 0.f;           // Team A mean Y (m) across active players
    float  meanYB           = 0.f;           // Team B mean Y (m) across active players
    int    frontCountLeftA  = 0;             // Active Team A players in left frontcourt (x <= 0.55 * L)
    int    frontCountLeftB  = 0;             // Active Team B players in left frontcourt (x <= 0.55 * L)
    int    frontCountRightA = 0;             // Active Team A players in right frontcourt (x >= 0.45 * L)
    int    frontCountRightB = 0;             // Active Team B players in right frontcourt (x >= 0.45 * L)
    float  frontHoopLeftA   = 0.f;           // Mean distance (m) of left-frontcourt Team A players to left rim
    float  frontHoopLeftB   = 0.f;           // Mean distance (m) of left-frontcourt Team B players to left rim
    float  frontHoopRightA  = 0.f;           // Mean distance (m) of right-frontcourt Team A players to right rim
    float  frontHoopRightB  = 0.f;           // Mean distance (m) of right-frontcourt Team B players to right rim
    float  ballY            = 0.f;           // Ball Y position (m) when hasBall == true
    bool   ballInterpolated = false;         // True when ball observation is ReplayBall::interpolated
    float  ballDistA        = -1.f;          // Nearest active Team A distance (m) to ball; < 0 if unavailable
    float  ballDistB        = -1.f;          // Nearest active Team B distance (m) to ball; < 0 if unavailable
};

// Semantic phase classification of one timeline segment (ADR-0010).
enum class SegmentKind {
    Possession   = 0, // Standard half-court live offensive possession
    Transition   = 1, // Short open-court / backcourt push with low target-frontcourt occupancy
    FreeThrow    = 2, // Ball and players stationary at left or right free-throw circle
    DeadBall     = 3, // Prolonged stoppage / pre-tipoff / referee hold (offenseTeam == Unknown)
    SecondChance = 4  // Offensive rebound / perimeter reset continuation within an extended possession
};

// One contiguous calibrated camera shot or possession-phase segment.
struct TacticalSegment {
    int         index             = 0;               // 0-based segment index
    int         startFrame        = 0;               // Inclusive start frame
    int         endFrame          = 0;               // Inclusive end frame
    double      startSec          = 0.0;             // Start timestamp (s)
    double      endSec            = 0.0;             // End timestamp (s)
    Team        offenseTeam       = Team::Unknown;   // Inferred attacking team (Unknown for DeadBall)
    int         attackHalf        = -1;              // 0 = left [0, L/2), 1 = right [L/2, L], -1 = transition/mixed
    bool        calibrated        = true;
    // Possession Recognition v2 extensions (ADR-0010)
    SegmentKind kind              = SegmentKind::Possession;
    int         possessionId      = -1;              // 1-based logical possession ID; -1 for DeadBall
    float       confidence        = 0.f;             // Classification confidence in [0, 1]
    bool        continuedFromPrev = false;           // True when continuing the previous live segment's possessionId
};

// Per-call context options for TacticalAnalyzer::buildSegments() (ADR-0010).
struct SegmentBuildOptions {
    int  q3StartFrame            = -1;   // 0-based frameIndex where Q3 begins (halftime swap); < 0 = unknown
    bool enableDirectionLock     = true; // Infer per-half (left, right) attacking-team lock
    bool enableStoppageDetection = true; // Detect FreeThrow and DeadBall intervals on moving clips
    bool enableSecondChanceSplit = true; // Split long half-court possessions on verified OREB rim-to-perimeter reset
};

// Per-half locked offensive direction span inferred by TacticalAnalyzer::buildSegments() (ADR-0012).
// Frame indices are 0-based inclusive [startFrame, endFrame] in the court frame [0, spec.length] x [0, spec.width].
// When locked == true, teamAAttacksPositiveX is true iff Team::A attacks the right basket (+x, x = spec.length)
// and Team::B attacks the left basket (-x, x = 0).
struct DirectionSpan {
    int   startFrame            = 0;     // Inclusive 0-based frameIndex
    int   endFrame              = -1;    // Inclusive 0-based frameIndex
    bool  locked                = false; // True when anti-symmetric direction lock succeeded
    bool  teamAAttacksPositiveX = true;  // Valid when locked == true (true: A -> +x right hoop)
    float confidence            = 0.f;   // Anti-symmetric lock confidence in [0, 1]
};

// Nearest-defender matchup link for one offensive player on a single frame.
struct MatchupLink {
    int       offenseId   = -1;           // Track::selectionId()
    int       defenseId   = -1;           // Nearest eligible opponent Track::selectionId()
    Team      offenseTeam = Team::Unknown;
    glm::vec2 offenseM{0.f, 0.f};         // Court metres
    glm::vec2 defenseM{0.f, 0.f};         // Court metres
    float     distM       = 0.f;          // Euclidean court distance (m)
    bool      openLook    = false;        // True when distM >= openThresholdM
};

enum class TacticalEventKind {
    ScreenClose = 0, // Local minimum distance <= screenCloseM (screen or tight contact)
    PaintEntry  = 1, // Player enters either painted lane for >= 3 consecutive frames
    OpenLook    = 2  // Measured separation crosses upward past openLookM
};

struct TacticalEvent {
    int               frameIndex = -1;
    double            timeSec    = 0.0;
    TacticalEventKind kind       = TacticalEventKind::ScreenClose;
    int               actorId    = -1;    // Track::selectionId()
    float             valueM     = 0.f;   // Distance (m) or paint depth (m)
};

struct PairwiseSample {
    int    frameIndex = -1;
    double timeSec    = 0.0;
    float  distM      = 0.f;              // Euclidean court distance (m)
    bool   valid      = false;            // True when both players exist with finite courtM
    bool   estimated  = false;            // True if either player is replayEstimated / recoveredFoot / occluded
};

struct PairwiseSeries {
    int         playerAId = -1;           // Track::selectionId()
    int         playerBId = -1;
    std::string labelA;                   // Formatted player label (e.g. "#7" or "WAS #7")
    std::string labelB;
    int         startFrame = 0;
    int         endFrame   = 0;
    std::vector<PairwiseSample> samples;
    std::vector<TacticalEvent>  events;
    float medianMeasuredM = -1.f;         // < 0 when measuredFrames == 0 (renders as em dash)
    float minMeasuredM    = -1.f;
    float maxMeasuredM    = -1.f;
    float minAnyM         = -1.f;         // Minimum across both measured and estimated frames
    int   measuredFrames  = 0;
    int   estimatedFrames = 0;
};

// Non-destructive What-If sandbox displacement for a single player on the paused frame.
struct WhatIfOverride {
    int       selectionId = -1;
    glm::vec2 originalM{0.f, 0.f};        // Baseline court position (m)
    glm::vec2 editedM{0.f, 0.f};          // Hypothetical court position (m)
};

// Configurable thresholds (all in metres / seconds / dimensionless weights;
// no hardcoded magic numbers in analysis or UI).
struct TacticalConfig {
    float openThresholdM     = 3.5f;      // Nearest-defender distance (m) to flag OPEN
    float screenCloseM       = 1.1f;      // Pairwise distance (m) local minimum for SCREEN
    float ballOwnerRadiusM   = 1.1f;      // Max distance (m) from ball to cast a legacy ball-owner hint
    float hoopDepthMarginM   = 0.15f;     // Min mean hoop-distance delta (m) to separate perimeter offense from shell defense
    float mergeGapSec        = 0.50f;     // Merge calibrated shot micro-gaps shorter than this (s)
    float minSegmentSec      = 0.40f;     // Drop micro-segments shorter than this (s) when longer shots exist
    float halfSplitMinRunSec = 4.00f;     // Minimum run duration (s) for unlocked half-court splitting
    int   paintHoldFrames     = 3;        // Consecutive frames inside paint to confirm PaintEntry
    int   eventDebounceFrames = 45;       // Minimum frame spacing between repeated events of the same kind

    // Possession Recognition v2: Stage 0 & temporal smoothing windows (ADR-0010)
    float posSmoothRadSec     = 0.25f;    // Box smoothing half-window (s) for player/ball court positions
    float velSmoothRadSec     = 0.45f;    // Central-difference half-window (s) for flow velocity (m/s)
    float fastBallStepSec     = 0.10f;    // Short half-window (s) for instantaneous ball flight speed (m/s)
    float slowMotionRadSec    = 1.00f;    // Slow central-difference half-window (s) for dead-ball stillness (m/s)

    // Possession Recognition v2: Stage 2 per-half direction lock
    float directionLockMinConf      = 0.65f;  // Min anti-symmetric consistency in [0,1] to enable Mode A lock
    float directionLockHoopMarginM  = 0.25f;  // Min frontcourt hoop-distance delta (m) for direction-lock vote
    float directionLockBallMaxM     = 1.60f;  // Max measured ball-to-player distance (m) for direction-lock ball vote
    float directionLockBallMarginM  = 0.50f;  // Min opponent-minus-owner distance margin (m) for direction-lock ball vote
    float directionLockBallWeight   = 0.35f;  // Relative weight of clean ball frames vs hoop-depth frames in direction lock
    float directionLockMinVotes     = 10.0f;  // Min weighted frame votes required to lock a half
    float directionAntiSymGuardConf = 0.75f;  // Guard threshold: unlock if both halves strongly vote for the same team
    float autoSwapMinClipSec        = 600.f;  // Min clip duration (s, 10 min) to auto-detect halftime swap when q3StartFrame <= 0
    float autoSwapMinHalfConf       = 0.75f;  // Min confidence on both halves to accept an auto-detected halftime swap

    // Possession Recognition v2: Stage 3 stoppage detection (FreeThrow & DeadBall)
    float motionGuardStepM      = 1e-3f;  // Frame-to-frame centroid step (m) threshold (90th pct) to enable stoppages
    float ftZoneRadiusXM        = 1.45f;  // Half-width along court X (m) around free-throw line for FT detection
    float ftZoneRadiusYM        = 1.75f;  // Half-width along court Y (m) around court midline for FT detection
    float ftHoldSec             = 1.20f;  // Min sustained duration (s) of static ball at FT circle
    float ftBridgeSec           = 0.45f;  // Max brief gap (s) bridged inside a FreeThrow mask
    float ftMaxBallSpeedMps     = 0.90f;  // Max smoothed ball speed (m/s) during FreeThrow setup
    float ftMaxCrowdSpeedMps    = 0.70f;  // Max smoothed crowd centroid speed (m/s) during FreeThrow setup
    float deadBallHoldSec       = 4.50f;  // Min sustained stillness duration (s) to classify DeadBall
    float deadBallBridgeSec     = 1.50f;  // Max brief motion gap (s) bridged inside a DeadBall stoppage
    float deadBallCrowdSpeedMps = 0.38f;  // Max slow crowd centroid speed (m/s) for DeadBall
    float deadBallBallSpeedMps  = 0.65f;  // Max slow ball speed (m/s) for DeadBall (when ball is observed)
    float minLiveSliverSec      = 1.20f;  // Absorb live slivers shorter than this (s) adjacent to FT/DeadBall

    // Possession Recognition v2: Stage 4 multi-cue 2-state Viterbi decoding
    float ballOwnerMaxRadiusM     = 1.80f; // Max distance (m) from ball to player for possession cue
    float ballOwnerMinMarginM     = 0.25f; // Min |distA - distB| margin (m) for possession cue
    float ballFlyingSpeedMps      = 8.00f; // Instantaneous ball speed (m/s) above which ball is treated as in-flight
    float ballInterpolatedWeight  = 0.55f; // Downweight multiplier for ReplayBall::interpolated frames
    float ballWeightFrontcourt    = 2.60f; // Ball cue base weight in carrier's attacking frontcourt
    float ballWeightBackcourt     = 3.20f; // Ball cue boosted weight in carrier's own backcourt (rebound/inbound push)
    float courtWeightNormal       = 1.60f; // Half-court position evidence weight during steady play
    float courtWeightCounterFlow  = 0.20f; // Damped half-court position weight during opposite-direction fast push
    float courtHoopEvidenceWeight = 0.65f; // Frontcourt hoop-depth tie-breaker evidence weight
    float courtHoopEvidenceMarginM = 0.20f; // Min frontcourt hoop-distance delta (m) for Stage 4 tie-breaker
    float flowEvidenceWeight      = 1.45f; // Longitudinal push velocity evidence weight
    float flowDampMinSpeedMps     = 1.60f; // Counter-flow speed (m/s) that dampens court-position inertia
    float flowEvidenceMinSpeedMps = 1.80f; // Longitudinal flow speed (m/s) required to emit flow evidence
    float flowEvidenceNormMps     = 3.80f; // Flow speed (m/s) at which flow evidence saturates
    float viterbiSwitchPenalty    = 4.60f; // Base Viterbi state switch penalty (multiplied by fps)
    float unlockedSwitchPenalty   = 3.60f; // Mode B unlocked half-court Viterbi switch penalty (multiplied by fps)
    float rimCueRadiusM           = 2.80f; // Distance (m) from either rim activating turnover/shot window
    float rimCueWindowSec         = 1.80f; // Dilation half-window (s) around rim-proximity frames
    float rimCuePenaltyScale      = 0.40f; // Switch-penalty multiplier inside rim-proximity window
    float minSwitchDwellSec       = 1.50f; // Minimum dwell duration (s) for an intra-run state switch

    // Possession Recognition v2: Phase 2 SecondChance (OREB reset)
    float secondChanceMinTotalSec     = 24.0f; // Min same-half possession duration (s) eligible for OREB split
    float secondChancePreMinSec       = 5.00f; // Min offensive duration (s) before target-rim contact
    float secondChancePostMinSec      = 4.00f; // Min remaining same-team offense (s) after perimeter reset
    float secondChanceRimRadiusM      = 2.40f; // Max ball distance (m) from target rim to count as rim contact
    float secondChanceResetRadiusM    = 4.20f; // Min ball distance (m) from target rim to confirm rebound reset
    float secondChanceResetMaxWaitSec = 5.00f; // Max elapsed time (s) after rim contact to observe perimeter reset

    // Possession Recognition v2: Stage 5 classification & logical possessionId linking
    float transitionMaxSec       = 4.00f; // Max duration (s) for a live segment to be classified Transition
    float transitionMaxFrontFrac = 0.35f; // Max target-frontcourt frame fraction to classify Transition
    float linkCutawayMaxSec      = 6.00f; // Max cutaway gap (s) across which same-team same-half segments share possessionId
    float linkFtMaxSec           = 25.0f; // Max gap (s) from live offense into a FreeThrow of the same team/half
    float linkPostFtMaxSec       = 10.0f; // Max gap (s) from FreeThrow to continuing offense of the same team/half
};

class TacticalAnalyzer {
public:
    using FrameProvider = std::function<bool(int frameIndex, FrameTracks& out)>;

    explicit TacticalAnalyzer(const CourtSpec& spec, const TacticalConfig& cfg = TacticalConfig());

    const CourtSpec&      spec() const { return spec_; }
    const TacticalConfig& config() const { return cfg_; }

    // Summarize one frame into a lightweight FrameSummary (court metres, O(K) single pass, zero heap alloc).
    // If ballOverride is non-null, it is used instead of frame.ball without copying frame.
    static FrameSummary summarizeFrame(const FrameTracks& frame, bool calibTrusted,
                                       const CourtSpec& spec, float ballOwnerRadiusM = 1.1f,
                                       const ReplayBall* ballOverride = nullptr);

    // Build calibrated shot / possession segments from lightweight summaries with explicit options.
    // Input summaries use court metres and seconds; fps > 0 scales all temporal thresholds.
    std::vector<TacticalSegment> buildSegments(const std::vector<FrameSummary>& summaries,
                                               float fps,
                                               const SegmentBuildOptions& options) const;

    // Build calibrated shot / possession segments using default SegmentBuildOptions{}.
    std::vector<TacticalSegment> buildSegments(const std::vector<FrameSummary>& summaries,
                                               float fps) const;

    // Convenience overload for unit tests and short clips held in memory (default options).
    std::vector<TacticalSegment> buildSegments(const std::vector<FrameTracks>& frames,
                                               const std::vector<bool>& calibTrusted,
                                               float fps) const;

    // Convenience overload for in-memory clips with explicit SegmentBuildOptions.
    std::vector<TacticalSegment> buildSegments(const std::vector<FrameTracks>& frames,
                                               const std::vector<bool>& calibTrusted,
                                               float fps,
                                               const SegmentBuildOptions& options) const;

    // Compute nearest-defender matchup links and openness flags for one frame (court metres).
    // When offenseTeam is Team::Unknown, infers active offense from frame geometry (fallback Team::A).
    std::vector<MatchupLink> computeMatchups(const FrameTracks& frame,
                                             Team offenseTeam,
                                             float openThresholdM = -1.f) const;

    // Build a pairwise distance curve and interpretable geometric events over [startFrame, endFrame]
    // using an on-demand FrameProvider (scales to full-game clips without loading all frames).
    PairwiseSeries buildPairwiseSeries(int startFrame, int endFrame,
                                       const FrameProvider& fetchFrame,
                                       int playerAId, int playerBId,
                                       float screenCloseM = -1.f,
                                       float openLookM = -1.f) const;

    // Convenience overload for unit tests and in-memory frame arrays.
    PairwiseSeries buildPairwiseSeries(const std::vector<FrameTracks>& frames,
                                       int startFrame, int endFrame,
                                       int playerAId, int playerBId,
                                       float screenCloseM = -1.f,
                                       float openLookM = -1.f) const;

    // Non-destructively apply What-If player overrides onto a scratch FrameTracks copy (court metres).
    FrameTracks applyOverrides(const FrameTracks& base,
                               const std::vector<WhatIfOverride>& overrides) const;

    // True when p (court metres) falls inside either left or right painted lane of spec_.
    bool isInEitherPaint(const glm::vec2& p) const;

    // Infer per-half DirectionLock spans in O(N) without mutating analyzer state (ADR-0012).
    // Inputs use court metres and seconds; fps > 0 scales auto-swap duration gating.
    std::vector<DirectionSpan> inferDirectionSpans(const std::vector<FrameSummary>& summaries,
                                                   float fps,
                                                   const SegmentBuildOptions& options = {}) const;

    // Per-half DirectionLock spans cached by the most recent buildSegments() call (0-based frame indices).
    // Note: updated by buildSegments(); do not call buildSegments() concurrently on one instance.
    const std::vector<DirectionSpan>& directionSpans() const { return directionSpans_; }

    // Query Team::A's locked physical attacking direction at 0-based frameIndex from an explicit span list (ADR-0012).
    // Returns true if Team::A attacks +x (right basket), false if Team::A attacks -x (left basket),
    // or std::nullopt when direction lock is unavailable/unlocked at frameIndex.
    static std::optional<bool> queryTeamAAttacksPositiveX(const std::vector<DirectionSpan>& spans,
                                                          int frameIndex);

    // Query Team::A's locked physical attacking direction at 0-based frameIndex from cached spans (ADR-0012).
    std::optional<bool> queryTeamAAttacksPositiveX(int frameIndex) const;

    // Query Team::A's attacking direction at 0-based frameIndex, returning fallback when unlocked (ADR-0012).
    // True = Team::A attacks +x (right basket); false = Team::A attacks -x (left basket).
    bool teamAAttacksPositiveX(int frameIndex, bool fallback = true) const;

    // Convert a team's physical attacking direction (true = +x right basket, false = -x left basket)
    // into the MetricEngine::team(frame, team, flag) coordinate-frame flag (ADR-0012).
    // Because MetricEngine evaluates paintCount/threeCount at x' = rimToBaseline (left basket when flag == true,
    // right basket via 180-deg rotation when flag == false), metricEngineFlag == !attacksPositiveX.
    // Pass the same Team::A flag to MinimapView::setAttacksPositiveX() so drawHull() unrotates identically.
    static constexpr bool metricEngineFlagForAttackDir(bool attacksPositiveX) noexcept {
        return !attacksPositiveX;
    }

    // Convenience: returns the MetricEngine::team(frame, Team::A, flag) argument for 0-based frameIndex
    // (and matching MinimapView::setAttacksPositiveX() argument), using defaultTeamAPosX when unlocked (ADR-0012).
    bool metricEngineFlagForTeamA(int frameIndex, bool defaultTeamAPosX = true) const;

private:
    Team inferOffenseFromSummary(const FrameSummary& s, int half) const;
    Team inferOffenseOverRange(const std::vector<FrameSummary>& summaries,
                               std::size_t lo, std::size_t hi, int half) const;
    int  classifyHalf(const FrameSummary& s) const;

    CourtSpec                          spec_{};
    TacticalConfig                     cfg_{};
    mutable std::vector<DirectionSpan> directionSpans_;
};

} // namespace bv
