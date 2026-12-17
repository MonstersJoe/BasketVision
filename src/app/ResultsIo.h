#pragma once

// ResultsIo -- Stage 1 tracks.json serialization & streaming deserialization.
//
// Coordinates:
//   - Track::box and Track::footPx are stored in source image pixels.
//   - Track::courtM and TeamMetrics are stored in court metres (nullptr when NaN).

#include "app/Pipeline.h"

#include <string>
#include <vector>

namespace bv {

struct LoadedTracksPayload {
    std::vector<FrameResult> results;
    std::vector<char>        have;
    ReplayTeamCodes          teams;
    bool                     hasTeamCodes = false;
    bool                     playerOnly   = false;
    bool                     isBinary     = false;
    int                      loadedFrames = 0;
    std::string              trackHash;
};

// Serialize Stage 1 FrameResult table to tracks.json on disk.
bool saveTracksJson(const std::string& path, const FrameCache& cache, const CourtSpec& spec,
                    const ReplayTeamCodes& teams, bool playerOnlyResults,
                    const std::vector<FrameResult>& results, const std::vector<char>& have);
bool saveTracksJson(const std::string& path, int width, int height, float fps, int frameCount,
                    const CourtSpec& spec, const ReplayTeamCodes& teams, bool playerOnlyResults,
                    const std::vector<FrameResult>& results, const std::vector<char>& have,
                    bool pretty = false);

// Stream-parse tracks.json from disk and optionally compute its FNV-1a fingerprint.
bool loadTracksJson(const std::string& path, int expectedFrames, int expectedWidth, int expectedHeight,
                    bool computeTrackHash, LoadedTracksPayload& out);

// Auto-dispatch tracks.bvbin ("BVTRK001") or tracks.json by magic header.
bool loadTracksAuto(const std::string& path, int expectedFrames, int expectedWidth, int expectedHeight,
                    bool computeTrackHash, LoadedTracksPayload& out);

struct ReprojectedCacheState {
    std::vector<FrameResult>   results;
    std::vector<char>          have;
    std::vector<DirectionSpan> directionSpans;
    ReplayTeamCodes            teams;
    bool                       hasTeamCodes        = false;
    bool                       playerOnly          = false;
    bool                       replayIdentityValid = false;
    Team                       whiteJerseyTeam     = Team::Unknown;
    int                        loadedFrames        = 0;
};

// Load/save compiled post-reprojection + DirectionLock + MetricEngine snapshot (.bvreproj)
// keyed strictly on a 64-bit fingerprint of tracks/courtRef/entities files + spec + config.
bool tryLoadReprojectedCache(const std::string& tracksPath, std::uint64_t snapshotKey,
                             int expectedFrames, int expectedWidth, int expectedHeight,
                             ReprojectedCacheState& out);
void trySaveReprojectedCache(const std::string& tracksPath, std::uint64_t snapshotKey,
                             int expectedFrames, int expectedWidth, int expectedHeight,
                             const ReprojectedCacheState& state);

} // namespace bv
