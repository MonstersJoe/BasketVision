#pragma once

// Pipeline -- Connects the seven processing modules into a single pipeline:
//
//   FrameCache -> Detection -> Tracking -> Calibration -> Projection -> Team ID -> Metrics
//
// Three invariants (verified in the Python prototype):
//   1) If calibration is untrusted, skip projection for the entire frame and report why;
//   2) Calibration is not recomputed every frame; instead, calibrate once and track
//      camera motion via ORB relative to the anchor frame, invalidating only when the
//      threshold is exceeded (prevents top-down view flicker);
//   3) Only detections whose projected foot points lie inside the court rectangle are
//      marked on-court, rendered, and included in metrics.
//
// Threading:
//   * analyseFrame() touches no GL and can be called from any thread;
//   * startBackground()/stopBackground() run a sequential worker over the clip while
//     the UI thread polls progress() and fetches completed frames via resultAt()
//     (ARCHITECTURE S7);
//   * Results can be persisted to disk (saveResults/loadResults) so subsequent opens
//     load from cache directly (Stage 1 -> Stage 2 separation, ARCHITECTURE S6).

#include "analysis/BallContinuity.h"
#include "analysis/TacticalAnalyzer.h"
#include "core/CourtModel.h"
#include "core/CourtSpec.h"
#include "core/FrameCache.h"
#include "core/Types.h"

#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bv {

struct PipelineConfig {
    std::string personOnnx    = "models/yolov8n.onnx";
    std::string basketballOnnx = "models/e_bard_yolov8n.onnx"; // Player model for the Wizards vs. Mavericks clip
    std::string keypointOnnx  = "models/court_keypoints.onnx";
    std::string footOnnx      = "models/rtmpose_halpe26.onnx";
    std::string courtJson     = "courts/nba.json";   // Clips use NBA courts; use courts/fiba.json for FIBA
    std::string wasdalCourtReference = "courts/wasdal_midcourt.json";
    std::string wasdalReplayEntities = "replay/wasdal_seg.json";
    std::string cacheRoot     = "cache";

    int    calibEveryFrames   = 3;      // Retry calibration every N frames when uncalibrated
    int    recalibEveryFrames = 300;    // Full recalibration interval (frames) to prevent drift accumulation
    bool   useCameraTracking  = true;   // false = disable ORB homography tracking (for ablation)
    bool   filterBeforeTrack  = true;   // Filter out-of-court detections via projection before tracking (for ablation)
    int    motionCheckEvery   = 2;      // Run ORB camera motion check every N frames
    float  motionFloorMarginM = 0.85f;  // Margin (m) outside previous court bounds for ORB search region
    float  motionGraphicBand  = 0.22f;  // Bottom broadcast graphic band height fraction to mask out
    float  motionMinWidth     = 0.18f;  // Minimum horizontal span ratio of matched camera inliers
    float  motionMinHeight    = 0.13f;  // Minimum vertical span ratio of matched camera inliers
    float  motionMinArea      = 0.012f; // Minimum convex hull area ratio of matched inliers
    double motionShiftPx      = 25.0;   // Invalidate calibration if shift from anchor exceeds this (px)
    double motionScaleTol     = 0.03;   // Invalidate calibration if scale change exceeds this tolerance
    int    teamEveryFrames    = 30;     // Interval (frames) between team color re-clustering
    int    teamWindowSamples  = 400;    // Sliding-window sample count for team color clustering
    float  wasdalJerseyValueGap = 0.15f; // Minimum center brightness V gap between white and navy jerseys, V in [0,1]
    float  courtMarginM       = 0.5f;   // Sideline tolerance (m); beyond this is treated as off-court.
                                        // 0.5 rather than 1.0: benches/scorer's table sit 1-2 m
                                        // outside the sideline, so 1 m would admit the entire bench.
    float  minIou             = 0.70f;  // Below this paint IoU, trust falls back to keypoint RMS
    float  kpTrustPx          = 8.0f;   // Calibration trusted if keypoint reprojection RMS <= threshold (px)
    float  detConf            = 0.25f;  // Detection confidence threshold (matches Python reference)

    // Tracker (forwarded directly to Tracker::setConfig)
    float  trackHighScore     = 0.35f;  // Minimum confidence to spawn a new track (ByteTrack stage 1)
    float  trackLowScore      = 0.15f;  // Detections below this are discarded
    int    trackNInit         = 2;      // Consecutive hits required to confirm a track
    float  trackIouGate       = 0.25f;
    float  occludedIou        = 0.55f;  // Box IoU threshold to mark occluded (metrics exclude occluded points)

    // Player identity pool (prevent referees/spectators from team assignment)
    int    maxPerTeam         = 5;      // Max active players per team (basketball prior; strongest referee filter)
    int    minTrackSeen       = 4;      // Minimum observed frames before a track enters team assignment
    float  insideRatioMin     = 0.45f;  // Min fraction of last 30 frames with foot inside court (geometry gate)
    float  teamRadius2        = 0.35f;  // Appearance gate: max squared feature distance to team center
    float  flipRateMax        = 0.45f;  // Stability gate: max label flip rate (referees oscillate)
    int    demoteFrames       = 20;     // Frames to stay Unknown after demotion by team quota gate
    int    confirmFrames      = 3;      // Consecutive matching frames to confirm team assignment (anti-flicker)
    double lostHoldSec        = 0.7;    // Hold duration (s) for last known position after track loss
    double replayGapSec       = 0.30;  // Max bidirectional bridge span (s) for brief same-ID misses in same shot
    double replayHoldSec      = 0.25;  // Max damped extrapolation hold (s) without next reliable observation
    double replayEdgeSec      = 0.30;  // Sideline lookaround window (s) to snap to nearest in-court position
    double replayHandoffSec   = 0.45;  // Max gap (s) for short-term ID handoff
    // Screen-occlusion recovery (active only when vanish/reappear occurs next to a visible player)
    double replayOcclusionGapSec     = 1.00;  // Max bidirectional bridge span (s) for same-ID occlusion
    double replayOcclusionHandoffSec = 1.20;  // Max bidirectional bridge span (s) for cross-ID screen reconnect
    float  replayOcclusionDistM      = 1.20f; // Court distance threshold (m) to classify vanishing beside another player
    float  replayOcclusionIou        = 0.15f; // Image IoU threshold to classify vanishing against another box
    float  replayMinSeparationM      = 0.35f; // Minimum anti-overlap separation (m) between interpolated point and screener
    float  replayHandoffRadiusM = 0.70f; // Position matching radius (m) after velocity extrapolation
    float  replayHandoffDriftMps = 2.2f; // Extrapolation uncertainty growth rate over gap (m/s)
    float  replayHandoffMinConf = 0.28f; // Minimum box confidence for handoff supported by track/jersey evidence
    float  replayDuplicateIou = 0.60f;  // Box IoU threshold to merge duplicate boxes for same replay identity
    float  replayMergeDistM   = 0.70f;  // Max court distance (m) to merge an invisible switched ID onto a visible box
    float  replayMergeIou     = 0.35f;  // Min box IoU to merge an invisible switched ID onto a visible box
    float  replayMergeContainment = 0.70f; // Min fraction of an invisible held box inside a visible box to suppress truncated ghosts
    int    replayMergeCoexistFrames = 12; // Lookback frames to verify two IDs never coexisted before merging
    float  baselinePlayableInsetM = 0.35f; // Sideline inset (m) inside baseline buffer to exclude benches/crowd
    float  replayPlayerConf   = 0.60f; // Minimum confidence for continuous player-class evidence
    double replayJerseySampleSec = 0.10; // Fixed sampling interval (s) for independent jersey votes in same shot
    float  wasdalJerseyCoverage = 0.60f; // Minimum torso pixel ratio matching jersey color to cast a vote
    float  wasdalJerseyOverlapIou = 0.30f; // Skip jersey voting when overlapped by another visible in-court box
    int    wasdalClothLightMin = 105, wasdalClothLightMax = 120, wasdalClothLightChroma = 58; // Cloth-normalized white/silver RGB8 gates
    int    wasdalClothDarkMax = 75;    // Max RGB8 channel for dark navy cloth pixels (excludes shadowed white jerseys)
    float  wasdalClothLightRatio = 0.45f, wasdalClothLightMaxDark = 0.38f; // Cloth-normalized white torso ratios
    int    wasdalClothLightMedV = 110; // Min median brightness over valid cloth pixels for white jerseys
    float  wasdalWhiteShortsMinLight = 0.30f, wasdalWhiteShortsMaxDark = 0.45f; // Shorts agreement gates for white jerseys
    float  wasdalClothDarkRatio = 0.62f, wasdalClothDarkMaxLight = 0.20f; // Cloth-normalized navy torso ratios
    int    wasdalClothDarkP75V = 98;   // Max 75th-percentile brightness over valid cloth pixels for navy jerseys
    float  wasdalNavyShortsMaxLight = 0.30f; // Max light ratio on shorts when classifying as navy jersey
    int    wasdalWhiteMin = 148;             // RGB8 threshold: white channel min
    int    wasdalWhiteChroma = 68, wasdalWarmTolerance = 5; // Max white chroma spread and skin/wood warm filter
    double replaySmoothSec    = 0.12;  // One-sided zero-phase smoothing window (s) for display court coords
    double replayMedianSec    = 0.085; // One-sided median window (s) to suppress foot/box-bottom spikes
    float  replaySpikeM       = 0.24f; // Residual threshold (m) above which single-frame spikes are downweighted
    bool   localRescan        = true;  // Enable zoomed local rescan on frame edges and crowded paint
    int    localRescanWidth   = 520;   // Local crop width (source image px)
    int    localRescanHeight  = 420;   // Local crop height (source image px)
    float  localRescanConf    = 0.30f; // Confidence threshold for local zoomed candidates
    float  localRescanNmsIou  = 0.38f; // IoU threshold to deduplicate local candidates against full-frame dets
    float  localRescanDetNms  = 0.58f; // Looser intra-crop NMS IoU to preserve overlapped screen players
    int    localRescanMaxCrowdRois = 2; // Max dynamic crowd/screen ROIs added per frame
    float  localRescanCrowdIou = 0.12f; // Min pairwise box IoU to trigger a dynamic crowd/screen ROI
    float  localRescanCrowdDistM = 1.35f; // Max pairwise court distance (m) to trigger a dynamic crowd/screen ROI
    int    ebardRefereeClassId = 3;    // Referee class ID in E-BARD model
    float  ebardRefereeConf   = 0.25f; // Full-frame referee suppression confidence threshold
    CourtMotionLimits replayMotion;
};

// Per-frame calibration state for UI display.
struct CalibState {
    bool        valid          = false;
    bool        trusted        = false;   // Trusted only when valid and quality passes (IoU >= minIou)
    std::string reason         = "init";   // "ok" / "motion" / "kp=5" / ...
    std::string mode;                      // "iou" | "line"
    float       score          = 0.f;      // IoU or keypoint RMS
    float       kpRmsPx        = 0.f;      // Keypoint reprojection RMS (px)
    float       visThreshold   = 0.f;
    bool        lowConfidence  = false;
    double      motionShiftPx  = 0.0;
    int         heldFrames     = 0;        // Number of frames reusing the same calibration
};

struct FrameResult {
    bool        ok = false;
    FrameTracks frame;
    CalibState  calib;

    int         detections = 0;   // Total raw detections
    int         onCourt    = 0;   // Count passing on-court check (= teamA + teamB + unassigned)
    int         offCourt   = 0;   // Count filtered out as off-court (crowd/bench/sideline referees)
    int         teamA      = 0;
    int         teamB      = 0;
    int         pool       = 0;   // Count passing geometry gate (identity pool size, diagnostic)
    int         demoted    = 0;   // Count rejected by quota/appearance gates (diagnostic)

    TeamMetrics metricsA;
    TeamMetrics metricsB;

    // Raw detections (untracked), used for overlay / diagnostics / report figures.
    std::vector<Detection> dets;
};

// Manually verified team codes persisted alongside analysis results.
struct ReplayTeamCodes {
    std::string a;
    std::string b;
};

// Per-clip match manifest metadata (schema v2) stored in <cacheDir>/match.json.
struct MatchQuarter {
    std::string name;
    int         startFrame = 0;
    int         endFrame   = 0;
};

struct MatchShot {
    int startFrame = 0;
    int endFrame   = 0;
};

struct MatchMetadata {
    int                       schemaVersion = 0;
    std::string               title;
    std::string               video;
    std::string               teamA;
    std::string               teamB;
    std::uint32_t             teamAColorHex = 0; // Optional jersey color: 0 = unset, 0x000001..0xFFFFFF = RGB hex,
                                                 // 0x01000000u (ui::kExplicitBlackHex) = explicit #000000 black
    std::uint32_t             teamBColorHex = 0; // Same encoding as teamAColorHex (0 = unset, 0x01000000u = #000000)
    std::string               courtSpec;         // Optional relative path e.g. "courts/nba.json"
    std::vector<MatchQuarter> quarters;
    std::vector<MatchShot>    shots;
    int                       q3StartFrame  = -1; // Frame index where half-court offensive directions swap
};

// One discovered ClipBundle under bin/data/cache/<clipId>/.
struct CachedClipEntry {
    std::string clipId;
    std::string videoPath;
    std::string sourceFile;  // Source video filename recorded in meta.json "src" / match.json "video"
    std::string displayName;
    std::string teamA;
    std::string teamB;
    int         frameCount = 0;
    float       fps        = 0.f;
    bool        isBinary   = false;
};

class Pipeline {
public:
    Pipeline();
    ~Pipeline();

    Pipeline(const Pipeline&)            = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Load models and court specification; returns false if any critical asset fails.
    // Stage 1 ONNX existence checks are deferred with a warning so cached Stage 2 replay
    // remains usable even when Stage 1 model weights are absent.
    bool init(const PipelineConfig& cfg);

    // Resolve Stage 1 court keypoint ONNX path in priority order:
    //   court_keypoints_v3.onnx -> court_keypoints_v2.onnx -> court_keypoints.onnx
    // Any explicit non-default filename/path override is preserved unchanged.
    static std::string resolveCourtKeypointModel(const std::string& configuredPath = "models/court_keypoints.onnx");
    // Returns the resolved Stage 1 court keypoint model path active for this Pipeline instance.
    std::string resolvedKeypointModel() const;

    // Open video: opens existing frame cache or builds it (full decode, slower).
    bool openVideo(const std::string& videoPath, bool allowBuild = true);

    // Analyze a single frame; supports out-of-order calls (resets tracker and recalibrates).
    bool analyseFrame(int frameIndex, FrameResult& out);

    // Background full-clip analysis (Stage 1); analyseFrame works standalone without threads.
    //
    // Worker sequentially analyzes [from, to), storing each frame for resultAt();
    // automatically writes to resultsPath on completion if non-empty.
    bool startBackground(int from, int to, const std::string& resultsPath = std::string());
    void stopBackground();          // Request cancellation and join (idempotent)
    bool analysing() const;         // True while worker is active
    float progress() const;         // Completion ratio in [0, 1]
    int   analysedCount() const;    // Number of completed frames

    // Retrieve result for frameIndex; returns false (leaving out unchanged) if not ready.
    bool resultAt(int frameIndex, FrameResult& out) const;
    // Generate metric replay markers from neighboring results in the same calibration segment (UI gap-fill only).
    FrameTracks replayTracks(const FrameResult& current) const;
    // Zero-copy replay synthesis directly from the cached FrameResult at frameIndex (avoids copying FrameResult).
    bool replayTracksAt(int frameIndex, FrameTracks& out) const;
    // Apply zero-phase stride-notch and spike-median smoothing across same-shot neighbors keyed by selectionId() (UI display only, court metres).
    bool smoothDisplayTracksAt(int frameIndex, FrameTracks& ioTracks) const;
    // Start an interruptible background pass to pre-populate replay caches for interactive UI playback.
    void startReplayWarmup();
    // Zero-allocation scalar metadata query for trail reconstruction without copying FrameResult.
    bool replayFrameMetaAt(int frameIndex, bool& outTrusted, double& outTimeSec, int& outHeldFrames) const;
    // Visible court floor polygon in metres, clipped to the source image for a trusted replay frame.
    std::vector<glm::vec2> cameraFootprint(int frameIndex) const;
    // Check whether frameIndex is complete without copying FrameResult (polled every frame by UI).
    bool hasResultAt(int frameIndex) const;

    // Result persistence (Stage 1 artifacts)
    bool saveResults(const std::string& path) const;
    // Optionally reads persisted A/B team codes from the replay results.
    bool loadResults(const std::string& path, ReplayTeamCodes* teams = nullptr);
    // Team codes applied when newly analyzing this clip; empty for other clips.
    ReplayTeamCodes sourceTeamCodes() const;
    // Match manifest metadata (quarters, broadcast shots, team branding, auto colors) for the active clip.
    const MatchMetadata& matchMetadata() const;
    bool isBinaryFullGame() const;
    bool hasResults() const;
    // Resolved cache directory and clipId for the currently opened video (after source-alias matching).
    std::string cacheDir() const;
    std::string clipId() const;
    static std::string resultsPathFor(const std::string& cacheDir);
    // Discover all analyzed ClipBundles (meta.json + tracks.bvbin/tracks.json) under cacheRoot.
    // Sorted deterministically: binary bundles (largest frameCount first), then wasdal_seg, then other JSON caches.
    static std::vector<CachedClipEntry> discoverCachedClips(const std::string& cacheRoot);
    // Match a video path, filename, or clipId to an existing analyzed ClipBundle under cacheRoot
    // (checking exact clipId first, then meta.json "src" / match.json "video" filename).
    static std::optional<CachedClipEntry> findCachedClipForSource(const std::string& cacheRoot,
                                                                  const std::string& sourcePathOrId);
    // Select the default video path on bare no-arg startup: prefers the largest binary ClipBundle
    // when available, falling back cleanly to "data/wasdal_seg.mp4".
    static std::string resolveDefaultStartupVideo(const std::string& cacheRoot);

    int   frameCount() const;
    int   width() const;
    int   height() const;
    float fps() const;
    // Source keyframe index whose pixels back frameIndex (locks overlays on v2 stride packs).
    int   videoSourceFrame(int frameIndex) const;

    // Court model updated on successful calibration (used for drawing court line overlays).
    CourtModel courtModel() const;
    // Per-frame read-only calibrated CourtModel (O(1) reference lookup; nullptr on untrusted/cutaway frames).
    const CourtModel* courtModelAt(int frameIndex) const;
    // Zero-allocation per-frame metric summary for O(N) shot/possession segmentation.
    bool frameSummaryAt(int frameIndex, FrameSummary& out) const;
    // Single-lock bulk summary extraction over all frames (scales to 315k-frame full-game clips in <15 ms).
    void buildAllFrameSummaries(std::vector<FrameSummary>& out) const;
    // Diagnostic audit of the resolved ball overlay against raw balls, calibration trust,
    // DeadBall segments, and per-step displacement bounds (court metres).
    struct BallContinuityAudit {
        int   deadBallOverlap  = 0;   // Resolved frames falling inside SegmentKind::DeadBall
        int   untrustedOverlap = 0;   // Resolved frames falling on untrusted calibration frames
        int   rawOverwrite     = 0;   // Resolved frames overlapping an existing raw ball
        int   jumpsOver35m     = 0;   // Adjacent frame steps (> 3.5 m) touching a resolved frame
        float maxStepM         = 0.f; // Max adjacent frame step (m) touching a resolved frame
    };

    // Resolve live-play ball occlusion gaps into a separate read-only overlay without mutating
    // raw offline balls (court metres, 0-based frame indices, segments from TacticalAnalyzer).
    BallContinuityStats resolveOccludedBalls(const std::vector<TacticalSegment>& segments,
                                             const BallContinuityConfig& cfg = {});
    // Verify safety and continuity invariants across the resolved ball overlay (court metres).
    BallContinuityAudit auditResolvedBalls(const std::vector<TacticalSegment>& segments) const;
    // Synchronize per-half DirectionLock spans inferred by TacticalAnalyzer so all Pipeline
    // MetricEngine::team() calls (analyseFrame, resultAt, loadResults) stay consistent (ADR-0012).
    void setDirectionSpans(const std::vector<DirectionSpan>& spans);
    // Thread-safe query of Team::A's physical attacking direction (+x right hoop vs -x left hoop)
    // at 0-based frameIndex; falls back to MatchMetadata::q3StartFrame when unlocked (ADR-0012).
    bool teamAAttacksPositiveXAt(int frameIndex) const;
    // Thread-safe MetricEngine::team(frame, Team::A, flag) coordinate-frame flag at 0-based frameIndex (ADR-0012).
    bool metricEngineFlagForTeamAAt(int frameIndex) const;

    const CourtSpec&  spec() const;

    // Read raw RGB pixels for frameIndex (for UI display only; performs no analysis).
    bool readFramePixels(int frameIndex, ofPixels& out) const;

    // Clear tracking, calibration, and team state (preserves cached results table).
    void reset();

private:
    friend struct ReplaySelfTestAccess;
    struct Impl;
    std::unique_ptr<Impl>      impl_;
    mutable std::mutex         directionMutex_;
    std::vector<DirectionSpan> directionSpans_;
};

// Returns true when a Stage 2 replay track has valid team, finite court coords (m),
// and is either actively observed on-court or replay-estimated.
inline bool isStage2DisplayTrack(const Track& tr) {
    return tr.team != Team::Unknown &&
           std::isfinite(tr.courtM.x) && std::isfinite(tr.courtM.y) &&
           ((tr.onCourt && tr.visible) || tr.replayEstimated);
}

// Filters and normalizes Stage 2 replay display tracks (court metres) into `dst` for MetricEngine,
// optionally enforcing an eligibility predicate (e.g. edge-flicker warmup) once >= 3 eligible tracks exist per team.
template <typename EligibleFn>
inline void filterStage2DisplayTracks(const FrameTracks& src, FrameTracks& dst,
                                      bool filterByPredicate, EligibleFn&& isEligible) {
    dst.frameIndex = src.frameIndex;
    dst.timeSec    = src.timeSec;
    dst.ball       = src.ball;
    dst.tracks.clear();
    dst.tracks.reserve(src.tracks.size());

    int warmCountA = 0;
    int warmCountB = 0;
    if (filterByPredicate) {
        for (const Track& tr : src.tracks) {
            if (!isStage2DisplayTrack(tr) || !isEligible(tr.selectionId())) continue;
            if (tr.team == Team::A) ++warmCountA;
            else if (tr.team == Team::B) ++warmCountB;
        }
    }
    const bool enforceA = filterByPredicate && warmCountA >= 3;
    const bool enforceB = filterByPredicate && warmCountB >= 3;

    for (const Track& tr : src.tracks) {
        if (!isStage2DisplayTrack(tr)) continue;
        if (((tr.team == Team::A && enforceA) || (tr.team == Team::B && enforceB)) &&
            !isEligible(tr.selectionId())) {
            continue;
        }
        Track kept = tr;
        kept.onCourt  = true;
        kept.visible  = true;
        kept.occluded = false;
        kept.lostSec  = 0.f;
        dst.tracks.push_back(std::move(kept));
    }
}

// Overload without extra eligibility filtering (used by headless card export and What-If overrides).
inline void filterStage2DisplayTracks(const FrameTracks& src, FrameTracks& dst) {
    filterStage2DisplayTracks(src, dst, false, [](int) { return true; });
}

} // namespace bv
