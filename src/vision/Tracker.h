#pragma once

// Tracker -- Multi-target tracker (SORT + ByteTrack two-stage association).
//
// Contract (ARCHITECTURE.md 5.4):
//     void reset();
//     std::vector<Track> update(const std::vector<Detection>& dets, double timeSec);
// These two signatures are cross-module contracts and must not be changed.
// setConfig / trackCount below are **extensions** for testing and debugging,
// not part of the contract.
//
// Key implementation points
// 1) State: 7-D Kalman [cx, cy, s, r, vcx, vcy, vs] (see SortKalman.h).
// 2) Cost: 1 - IoU (between **Kalman predicted box** and detection box), plus two hard gates:
//      * IoU >= iouGate
//      * Mahalanobis d^2 <= chi2(4, 0.95) = 9.4877 (optional, see useMahalanobis)
//    Gates are encoded as "big-M" in the cost matrix; big-M matches are discarded after solving.
// 3) Assignment: custom Hungarian solver (Hungarian.h), not greedy matching.
// 4) Two-stage association (ByteTrack strategy):
//      Stage 1: high-score detections (score >= highScore) vs **all** tracks;
//      Stage 2: low-score detections (lowScore <= score < highScore) vs remaining
//               tracks that were **updated in the previous frame** (ByteTrack's
//               tracked_stracks), sustaining tracks under occlusion/blur without
//               letting low-score noise pull back already-lost tracks.
//    Low-score detections **never** initialize new tracks.
// 5) Lifecycle: a track is confirmed only after nInit (=3) consecutive hits
//    (unconfirmed tracks are not emitted); confirmed tracks are deleted only
//    after maxAge (=30) consecutive missed frames; tentative tracks use a shorter
//    maxAgeTentative (=2) to prevent noise accumulation.
// 6) Output field semantics (critical for downstream consumers):
//      id         : stable ID starting at 1; only resets after reset()
//      box        : pixel coordinates, **Kalman-filtered estimated box** (not raw detection)
//      footPx     : footPoint(box), see Types.h
//      confidence : score of the most recently associated detection (retained while lost)
//      visible    : whether matched to a detection in this frame; false means **predicted**
//      lostSec    : continuous lost duration (s); always 0 when visible == true
//      occluded   : true if box IoU >= occludedIou with another visible track in this frame.
//                   This is a **purely geometric hint**; OverlapResolver may override it
//                   using court-metric distance.
//      courtM     : always {0, 0}; populated by the caller via CourtModel
//      team / playerIndex : left at defaults (Unknown / -1); not managed by Tracker
//
// Threading: touches no GL, no oF drawing, never throws; safe to call on a worker
//            thread (see ARCHITECTURE.md 7). Not thread-safe per instance; one
//            instance per thread.
//
// Error handling: always logs via ofLogError("Tracker") / ofLogWarning("Tracker"),
//                 never throws; on failure update() returns what it can (usually empty).

#include "core/Types.h"

#include <memory>
#include <vector>

namespace bv {

// Tracker configuration. Defaults match config.json defaults in ARCHITECTURE.md 8.
struct TrackerConfig {
    int maxAge          = 30;   // max consecutive missed frames for confirmed tracks before deletion
    int nInit           = 3;    // consecutive hits required to confirm a track
    int maxAgeTentative = 2;    // max consecutive missed frames for unconfirmed tracks

    float  iouGate     = 0.30f; // stage-1 minimum IoU
    float  iouGateLow  = 0.15f; // stage-2 minimum IoU (low-score detections are noisier, gate is looser)
    float  highScore   = 0.50f; // threshold separating high-score and low-score detections
    float  lowScore    = 0.10f; // detections below this score are discarded immediately
    bool   useMahalanobis = true;
    double mahalanobisChi2 = 9.4877;  // chi2(4 dof, 0.95)

    // State velocity is in "per frame" units. Elapsed timeSec is divided by
    // nominalDtSec to compute frame step dt. Default 1/30 s gives dt == 1 at
    // 30fps, matching classic SORT numerically.
    double nominalDtSec = 1.0 / 30.0;
    double maxDtFrames  = 10.0;  // max frames per single-step extrapolation (guards against jumps/bad timestamps)

    bool  emitLostTracks = true;  // whether confirmed tracks are still emitted while lost (visible=false)
    float occludedIou    = 0.30f; // aligned with overlap.iouThreshold in ARCHITECTURE 8

    bool  useOcsort      = true;  // enable observation-centric momentum, recovery, and re-update
    float ocmWeight      = 0.20f; // angular consistency cost weight in Stage 1 (0 disables OCM)
    float iouGateOcr     = 0.20f; // Stage-3 OCR minimum IoU against last real observation box
    int   ocmDeltaFrames = 3;     // lookback observations for computing observation-centric direction
};

class Tracker {
public:
    Tracker();
    explicit Tracker(const TrackerConfig& cfg);
    ~Tracker();

    // Owns unique_ptr (pimpl): explicitly allow move, disable copy
    Tracker(const Tracker&)            = delete;
    Tracker& operator=(const Tracker&) = delete;
    Tracker(Tracker&&) noexcept;
    Tracker& operator=(Tracker&&) noexcept;

    // Clears all tracks and resets ID counter to 1. Safe to call repeatedly.
    void reset();

    // Single-frame update. dets are in pixel coordinates; timeSec is in seconds (recommended: frameIndex / fps).
    // Returns a snapshot of tracks for this frame, sorted by ascending id.
    std::vector<Track> update(const std::vector<Detection>& dets, double timeSec);

    // Returns false and logs via ofLogError if any parameter is invalid (current config unchanged).
    bool setConfig(const TrackerConfig& cfg);
    const TrackerConfig& config() const;

    int trackCount() const;           // total internal tracks (including tentative)
    int confirmedTrackCount() const;  // confirmed tracks (= upper bound on last frame output count)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Parameter validation: uses the same rules as Tracker::setConfig, exposed separately for testing.
bool validateTrackerConfig(const TrackerConfig& cfg);

} // namespace bv
