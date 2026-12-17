#pragma once

// BallContinuity -- Pure court-metric live-play ball occlusion resolver
// (Layer 1, ADR-0011).
//
// Layering rule (ADR-0002): depends ONLY on core/Types.h, core/CourtSpec.h,
// analysis/TacticalAnalyzer.h, and the C++ standard library. Never includes
// OpenCV, openFrameworks, image/GL headers, io/, vision/, app/, or ui/.
//
// Coordinates and units:
//   - All spatial coordinates and thresholds are in court metres (m) in the
//     fixed court frame [0, spec.length] x [0, spec.width].
//   - All durations are in seconds (s); frame indices are 0-based integers.
//   - Player continuity across raw tracker ID switches uses Track::selectionId().
//
// Safety invariants:
//   - Never modifies rawBalls and never writes to a frame that already has a
//     valid raw ball observation.
//   - Never fills SegmentKind::DeadBall frames or untrusted calibration frames.
//   - Rejects any candidate fill whose frame-to-frame or seam step exceeds the
//     configured physical motion bound.

#include "analysis/TacticalAnalyzer.h"
#include "core/CourtSpec.h"
#include "core/Types.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace bv {

// Tunable physical and temporal thresholds for BallContinuity::resolve().
// All distances are in court metres (m), durations in seconds (s), speeds in m/s,
// and fractions in [0, 1].
struct BallContinuityConfig {
    float mergeGapSec = 0.50f;                   // Bridge brief untrusted micro-gaps <= this (s) when no DeadBall intervenes

    int   anchorSearchRadiusFrames           = 2;     // Search offsets 0, -1, +1, ..., +/-R around anchor frame
    float preferSidRadiusM                   = 1.40f; // Max distance (m) to match known opposite-end carrier selectionId()
    float maxCarrierOffsetM                  = 0.80f; // Max clamped ball-to-carrier local offset radius (m) for boundary hold
    float anchorRadiusM                      = 1.30f; // Base max ball-to-player distance (m) in non-strict mode
    float anchorOffenseBonusRadiusM          = 0.20f; // Additional radius (m) granted to active offenseTeam in non-strict mode
    float anchorMinMarginM                   = 0.30f; // Min (d2 - d1) separation margin (m) in non-strict mode
    float anchorOffenseGuardedRadiusM        = 1.05f; // Max distance (m) for offensive carrier tightly guarded by a defender
    float anchorOffenseScreenRadiusM         = 0.90f; // Max distance (m) for offensive carrier in tight teammate screen/handoff
    float anchorSecondOffenseRadiusM         = 1.05f; // Fallback max distance (m) when 2nd nearest is offensive and 1st is defender
    float anchorSecondOffenseMaxDeltaM       = 0.35f; // Max (d2 - d1) gap (m) for 2nd-nearest offensive fallback
    float strictAnchorRadiusM                = 0.95f; // Strict max distance (m) for Case 4 one-sided boundary anchor
    float strictAnchorMinMarginM             = 0.40f; // Strict min (d2 - d1) margin (m) for Case 4 one-sided boundary anchor
    float strictAnchorOffenseGuardedRadiusM  = 0.85f; // Strict max distance (m) for guarded offensive carrier at boundary

    float playerMaxInternalBlinkSec    = 0.75f;  // Max internal carrier track dropout (s) filled linearly
    int   playerMinInternalBlinkFrames = 3;      // Lower bound (frames) on internal blink interpolation window
    float playerMaxEdgeHoldSec         = 0.20f;  // Max edge carrier track blink (s) held constant to window endpoint
    int   playerMinEdgeHoldFrames      = 2;      // Lower bound (frames) on edge blink hold window

    float continuityStepSlackM  = 0.90f;         // Per-step positional slack (m) in continuity audit
    float continuityMaxSpeedMps = 25.0f;         // Max per-step ball speed (m/s): maxStep = slack + speed / fps
    float chordSlackM           = 0.85f;         // Positional slack (m) in chord bound for Cases 2 & 3
    float chordMaxSpeedMps      = 24.0f;         // Max average chord speed (m/s): chord <= slack + speed * spanDt
    float chordMaxDistM         = 20.0f;         // Absolute max chord length (m) for Cases 2 & 3

    float case1MaxGapSec          = 3.20f;       // Max missing-gap duration (s) for same-carrier occlusion hold
    float case1MinObsFrac         = 0.65f;       // Min observed carrier frame ratio across [fL, fR]
    float case1InterpolatedMaxSec = 0.40f;       // Gaps <= this (s) emit Interpolated; longer gaps emit CarrierHold

    float case2MaxGapSec         = 1.25f;        // Max missing-gap duration (s) for Case 2
    int   case2PassMinFrames     = 6;            // Min missing frames to use 3-phase pass instead of direct smoothstep
    float case2PassHoldStartFrac = 0.20f;        // Fraction of gap following passer before smoothstep flight
    float case2PassHoldEndFrac   = 0.80f;        // Fraction of gap where receiver catches ball after flight
    float case2PassMinObsFrac    = 0.60f;        // Min observed carrier ratio for passer and receiver

    float case3MaxGapSec       = 2.50f;          // Max missing-gap duration (s) for Case 3 (min is case2MaxGapSec)
    float case3HoldStartFrac   = 0.38f;          // Fraction of gap held on offensive passer
    float case3HoldEndFrac     = 0.62f;          // Fraction of gap where offensive receiver begins holding ball
    float case3MinObsFrac      = 0.65f;          // Min observed carrier ratio for passer and receiver windows
    float case3MaxPassDistM    = 16.0f;          // Max mid-gap flight distance (m) between release and catch
    float case3MaxPassSpeedMps = 22.0f;          // Max mid-gap flight speed (m/s) between release and catch

    float case4MaxExtendSec    = 1.50f;          // Max one-sided extension duration (s) from single anchor
    int   case4MinExtendFrames = 3;              // Lower bound (frames) on boundary extension length
    float case4MaxBlinkSec     = 0.20f;          // Max consecutive missed carrier frames (s) before stopping
    int   case4MinBlinkFrames  = 2;              // Lower bound (frames) on missed carrier streak
    float case4OffsetFadeSlope = 0.50f;          // Fade slope applied to local offset: max(min, 1 - slope * u)
    float case4OffsetFadeMin   = 0.35f;          // Minimum local offset fade multiplier

    float trackLostGraceSec    = 0.50f;          // Max Track::lostSec (s) for non-visible, non-estimated player tracks
    float rawBallSanityMarginM = 1.50f;          // Max out-of-bounds margin (m) for raw ball positions to count as valid
};

// Summary counters and timing reported by BallContinuity::resolve().
struct BallContinuityStats {
    int    totalFrames            = 0;   // Input clip frame count
    int    trustedFrames          = 0;   // Frames with trustedMask[f] != 0
    int    liveFrames             = 0;   // Trusted frames not marked SegmentKind::DeadBall
    int    deadBallFrames         = 0;   // Trusted frames marked SegmentKind::DeadBall
    int    rawLiveBallFrames      = 0;   // Live frames already covered by a valid raw ball
    int    resolvedLiveBallFrames = 0;   // Live frames covered by raw or resolved ball after resolve()
    int    filledTotal            = 0;   // Total filled missing live frames (filledCarrierHold + filledInterpolated)
    int    filledCarrierHold      = 0;   // Filled frames emitted with BallSource::CarrierHold
    int    filledInterpolated     = 0;   // Filled frames emitted with BallSource::Interpolated
    int    case1SameCarrierGaps   = 0;   // Gap count resolved via Case 1 (same carrier)
    int    case1Frames            = 0;   // Frame count resolved via Case 1
    int    case2ShortPassGaps     = 0;   // Gap count resolved via Case 2 (3-phase short pass)
    int    case2ShortPassFrames   = 0;   // Frame count resolved via Case 2 (3-phase short pass)
    int    case2ShortFlightGaps   = 0;   // Gap count resolved via Case 2 (smoothstep short flight)
    int    case2ShortFlightFrames = 0;   // Frame count resolved via Case 2 (smoothstep short flight)
    int    case3MidTransferGaps   = 0;   // Gap count resolved via Case 3 (mid-length same-offense transfer)
    int    case3Frames            = 0;   // Frame count resolved via Case 3
    int    case4BoundaryGaps      = 0;   // Gap count resolved via Case 4 (open-ended boundary hold)
    int    case4Frames            = 0;   // Frame count resolved via Case 4
    int    rejectedContinuityGaps = 0;   // Candidate gaps rejected by the per-step continuity bound
    int    deadBallSkipped        = 0;   // Missing trusted frames inside DeadBall segments skipped
    double elapsedMs              = 0.0; // Wall-clock resolve() runtime in milliseconds
};

// Non-owning on-demand lookup returning FrameTracks* at 0-based frameIndex
// (or nullptr when unavailable). Invoked only inside missing-ball gap windows.
using FrameTracksView = std::function<const FrameTracks*(int frameIndex)>;

class BallContinuity {
public:
    // Resolve live-play ball occlusion gaps into outResolved without mutating rawBalls.
    //
    // Parameters:
    //   totalFrames : clip frame count; frame indices are 0-based [0, totalFrames)
    //   fps         : frame rate in frames per second (> 0)
    //   spec        : court dimensions in metres ([0, spec.length] x [0, spec.width])
    //   rawBalls    : immutable raw/offline per-frame ball observations in court metres
    //   trustedMask : per-frame calibration trust flags (non-zero = trusted)
    //   segments    : tactical segments supplying DeadBall regions and offenseTeam
    //   frameView   : on-demand FrameTracks lookup (may be null; carrier cases then skipped)
    //   outResolved : output overlay resized to max(0, totalFrames); populated ONLY on
    //                 trusted, live frames lacking a valid raw ball observation
    //   cfg         : configurable thresholds in court metres and seconds
    //
    // Returns comprehensive coverage counters and wall-clock runtime (ms).
    static BallContinuityStats resolve(
        int totalFrames,
        double fps,
        const CourtSpec& spec,
        const std::vector<std::optional<ReplayBall>>& rawBalls,
        const std::vector<std::uint8_t>& trustedMask,
        const std::vector<TacticalSegment>& segments,
        const FrameTracksView& frameView,
        std::vector<std::optional<ReplayBall>>& outResolved,
        const BallContinuityConfig& cfg = {});
};

} // namespace bv
