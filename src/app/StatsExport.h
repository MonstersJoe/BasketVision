#pragma once

// StatsExport -- Headless single-source-of-truth statistical index exporter
// (Layer 2 app/, zero OpenGL, zero ui/ dependencies).
//
// Reuses Pipeline, MetricEngine, TacticalAnalyzer (ADR-0012 direction lock),
// and BallContinuity (ADR-0011) to emit `stats_index.json` (schemaVersion=1)
// atomically via `.tmp` -> rename.
//
// Coordinates & units:
//   - Spatial quantities are in court metres (m) in [0, spec.length] x [0, spec.width].
//   - Areas are in square metres (m^2); speeds are in m/s.
//   - Times and durations are in seconds (s); frame indices are 0-based integers.
//   - All percentage fields (*Pct) are on the [0, 100] scale.
//   - Player continuity across raw tracker ID switches uses Track::selectionId().

#include "analysis/BallContinuity.h"
#include "analysis/TacticalAnalyzer.h"
#include "app/ModuleTests.h"
#include "app/Pipeline.h"
#include "core/CourtSpec.h"
#include "core/Types.h"

#include <functional>
#include <string>
#include <vector>

namespace bv {

// Configurable physical & aggregation thresholds for StatsExport (all SI units).
struct StatsExportConfig {
    CourtMotionLimits motionLimits{};        // Plausible step bound (11.0 m/s, 0.35 m noise)
    float speedWindowSec          = 0.40f;   // Window (s) for smoothed instantaneous player speed
    float minSpeedWindowSec       = 0.15f;   // Minimum contiguous span (s) for maxSpeedMps updates
    float sprintStartMps          = 5.50f;   // Speed threshold (m/s) to enter a sprint episode
    float sprintStopMps           = 4.50f;   // Hysteresis exit speed (m/s) to end a sprint episode
    float sprintMinDurationSec    = 0.50f;   // Minimum sustained duration (s) to count one sprint
    float screenReleaseSlackM     = 0.15f;   // Contact release slack (m), matching buildPairwiseSeries
    int   maxMatchupSampleFrames  = 5;       // Max representative frame indices per matchup pair
    int   maxSegmentMinPresenceF  = 10;      // Cap on minimum presence frames for onCourtA/B
    int   segmentPresenceDivisor  = 10;      // Minimum presence fraction (trustedFrames / divisor)
};

// CLI options for `MiniProject.exe --export-stats <video_or_clipId> [out.json]`
// and `MiniProject.exe --export-stats --all-cached`.
struct StatsExportCliOptions {
    std::string target;            // Video path or cached clipId
    std::string outPath;           // Optional explicit output path; empty -> cache/<clipId>/stats_index.json
    bool        allCached = false; // True when `--all-cached` is requested
};

struct StatsMatchInfo {
    std::string               clipId;
    std::string               title;
    std::string               video;
    std::string               gameDate;
    std::string               teamA;
    std::string               teamB;
    std::string               courtSpec;
    double                    fps          = 30.0;
    int                       totalFrames  = 0;
    double                    durationSec  = 0.0;
    int                       q3StartFrame = -1;
    std::vector<MatchQuarter> quarters;
};

struct StatsQualityInfo {
    int    totalFrames        = 0;
    int    trustedFrames      = 0;
    double trustedPct         = 0.0; // [0, 100]
    int    liveFrames         = 0;
    int    deadBallFrames     = 0;
    double rawBallCovPct      = 0.0; // [0, 100]
    double resolvedBallCovPct = 0.0; // [0, 100]
    int    deadBallOverlap    = 0;
    int    untrustedOverlap   = 0;
    int    jumpsOver35m       = 0;
};

struct StatsTeamSummary {
    std::string code;
    int         liveFrames           = 0;
    int         offenseSegments      = 0;
    int         transitionSegments   = 0;
    int         secondChanceSegments = 0;
    int         freeThrowSegments    = 0;
    double      offenseSec           = 0.0;
    double      meanWidthM           = 0.0;
    double      meanDepthM           = 0.0;
    double      meanAreaM2           = 0.0;
    double      meanSpacingM         = 0.0;
    double      meanCompactnessM     = 0.0;
    double      meanPaintCount       = 0.0;
    double      meanThreeCount       = 0.0;
    double      openLookFramePct     = 0.0; // [0, 100]
    double      meanNearestDefM      = 0.0;
};

struct StatsSegmentRecord {
    int              segId        = 0;
    int              possessionId = -1;
    std::string      label;                // "P01".. or "S01"..
    std::string      kind;                 // "Possession"|"Transition"|"FreeThrow"|"DeadBall"|"SecondChance"
    std::string      offenseTeam  = "UNK"; // "A"|"B"|"UNK"
    std::string      offenseCode;
    std::string      half         = "H1";  // "H1"|"H2"
    std::string      quarter      = "CLIP";
    int              startFrame   = 0;
    int              endFrame     = 0;
    int              peakFrame    = 0;
    double           startSec     = 0.0;
    double           endSec       = 0.0;
    double           durationSec  = 0.0;
    int              trustedFrames  = 0;
    double           ballCovPct     = 0.0; // [0, 100]
    double           widthM         = 0.0;
    double           depthM         = 0.0;
    double           areaM2         = 0.0;
    double           spacingM       = 0.0;
    double           compactnessM   = 0.0;
    double           paintCount     = 0.0;
    double           threeCount     = 0.0;
    int              openLookFrames = 0;
    double           openLookPct    = 0.0; // [0, 100]
    double           meanNearestDefM = 0.0;
    int              primaryCarrierSid = -1;
    std::string      primaryCarrierJersey;
    std::vector<int> onCourtA;
    std::vector<int> onCourtB;
};

struct StatsPlayerQuarter {
    std::string quarter;
    std::string half         = "H1"; // "H1"|"H2"
    double      activeSec    = 0.0;
    double      distanceM    = 0.0;
    double      speedMps     = 0.0;
    int         sprintCount  = 0;
    double      ballCarrySec = 0.0;
    double      openLookPct  = 0.0;  // [0, 100]
};

struct StatsPlayerRecord {
    int                             selectionId     = -1;
    std::string                     team            = "UNK"; // "A"|"B"
    std::string                     teamCode;
    std::string                     jersey;
    int                             activeFrames    = 0;
    double                          activeSec       = 0.0;
    double                          distanceM       = 0.0;
    double                          speedMps        = 0.0;
    double                          maxSpeedMps     = 0.0;
    int                             sprintCount     = 0;
    double                          paintPct        = 0.0; // [0, 100]
    double                          threePct        = 0.0; // [0, 100]
    double                          cornerPct       = 0.0; // [0, 100]
    double                          ballCarrySec    = 0.0;
    int                             offenseFrames   = 0;
    int                             openLookFrames  = 0;
    double                          openLookPct     = 0.0; // [0, 100]
    double                          meanNearestDefM = 0.0;
    std::vector<StatsPlayerQuarter> byQuarter;
};

struct StatsMatchupRecord {
    int              offenseSid       = -1;
    std::string      offenseTeam      = "UNK"; // "A"|"B"
    std::string      offenseJersey;
    int              defenderSid      = -1;
    std::string      defenderTeam     = "UNK"; // "A"|"B"
    std::string      defenderJersey;
    int              sharedFrames     = 0;
    double           sharedSec        = 0.0;
    double           meanDistM        = 0.0;
    double           minDistM         = 0.0;
    int              openLookFrames   = 0;
    double           openLookPct      = 0.0; // [0, 100]
    int              screenCloseCount = 0;
    int              paintEntryCount  = 0;
    std::vector<int> sampleFrames;
};

struct StatsIndex {
    int                             schemaVersion = 1;
    std::string                     exportedAtUtc;
    StatsMatchInfo                  match;
    StatsQualityInfo                quality;
    StatsTeamSummary                teamA;
    StatsTeamSummary                teamB;
    std::vector<StatsSegmentRecord> segments;
    std::vector<StatsPlayerRecord>  players;
    std::vector<StatsMatchupRecord> matchups;
};

// Build a complete StatsIndex (schemaVersion=1) in a single linear pass over frames.
// Coordinates: court metres (m), times in seconds (s), frame indices 0-based.
// Single source of truth: team metrics via MetricEngine::team() with ADR-0012 direction
// flag from TacticalAnalyzer::metricEngineFlagForTeamA(), player metrics via
// MetricEngine::player(), matchups via TacticalAnalyzer::computeMatchups(), and
// paint-entry geometry via TacticalAnalyzer::isInEitherPaint().
StatsIndex buildStatsIndex(
    const StatsMatchInfo& matchInfo,
    const CourtSpec& spec,
    const TacticalAnalyzer& tactical,
    const std::vector<FrameSummary>& summaries,
    const std::vector<TacticalSegment>& segments,
    const BallContinuityStats& ballStats,
    const Pipeline::BallContinuityAudit& ballAudit,
    const std::function<bool(int frameIndex, FrameTracks& out)>& fetchReplayFrame,
    const std::function<bool(int frameIndex)>& fallbackTeamAPosX,
    const StatsExportConfig& cfg = StatsExportConfig());

// Run the full headless Stage 2 analysis stack (segments, DirectionLock, BallContinuity,
// MetricEngine, matchups) on an already-loaded Pipeline and populate `outIndex`.
bool buildStatsIndexFromPipeline(
    Pipeline& pipe,
    const ReplayTeamCodes& teams,
    const std::string& videoLabel,
    const std::string& defaultCourtSpec,
    StatsIndex& outIndex,
    const StatsExportConfig& cfg = StatsExportConfig());

// Serialize a StatsIndex to strict RFC 8259 UTF-8 JSON (no NaN/Inf, full string escaping).
std::string serializeStatsIndexJson(const StatsIndex& index);

// Atomically write `index` as UTF-8 JSON to `outPath` via `<outPath>.tmp` -> replace.
// Cleans up the temp file on failure and never truncates an existing destination on error.
bool writeStatsIndexJsonAtomic(const std::string& outPath, const StatsIndex& index);

// Headless CLI entry point for `--export-stats <video_or_clipId> [out.json]` and `--all-cached`.
// Returns 0 on success, non-zero exit code on failure.
int runStatsExportCli(const StatsExportCliOptions& opt);

// Unit tests verifying StatsExport numerical parity (< 1e-4) against direct MetricEngine /
// TacticalAnalyzer calls, edge-case handling (empty/untrusted/NaN/escaping/halftime swap),
// and atomic JSON round-trip integrity.
std::vector<ModuleTestLine> runStatsExportSelfTest();

} // namespace bv
