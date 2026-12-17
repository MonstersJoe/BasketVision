#pragma once

// Global shared data structures.
// Cross-module contract; only the Lead may modify this file.
// See ARCHITECTURE.md §4.
//
// Coordinate conventions (must be respected):
//   - box / footPx are image pixel coordinates and vary with camera motion
//   - courtM is in court metres and is invariant to camera motion
//   - Conversions between the two must go through CourtModel::imageToCourt / courtToImage

#include "ofRectangle.h"

#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace bv {

enum class Team { Unknown = 0, A = 1, B = 2 };

// Plausible displacement between two observations on the same physical court.
struct CourtMotionLimits {
    float maxSpeedMps = 11.f;
    float footNoiseM = 0.35f;
    bool allows(glm::vec2 a, glm::vec2 b, double elapsedSec) const {
        return elapsedSec > 0.0 && glm::distance(a, b) <= footNoiseM + maxSpeedMps * elapsedSec;
    }
};

// Single-frame detection output, in image pixels.
struct Detection {
    ofRectangle box;            // x, y, w, h
    float       score   = 0.f;
    int         classId = 0;    // Class index from the detection model
};

// Stable selection key for a verified (team, jerseyNumber) pair ("0".."99" and "00").
// Returns -1 when team is Unknown or jerseyNumber is empty / non-numeric.
inline int jerseySelectionId(Team team, const std::string& jerseyNumber) {
    if (team == Team::Unknown || jerseyNumber.empty() || jerseyNumber.size() > 2) return -1;
    int number = 0;
    for (const char digit : jerseyNumber) {
        if (digit < '0' || digit > '9') return -1;
        number = 10 * number + (digit - '0');
    }
    if (jerseyNumber == "00") number = 100;
    constexpr int kNumbersPerTeam = 101;
    return std::numeric_limits<int>::max() - number - (team == Team::B ? kNumbersPerTeam : 0);
}

// Tracker output containing a stable ID and both coordinate representations.
struct Track {
    int  id          = -1;      // Stable ID assigned by SORT
    int  playerIndex = -1;      // >= 0 once bound to a roster entry; -1 if unnamed
    Team team        = Team::Unknown;

    ofRectangle box;            // Image coordinates
    glm::vec2   footPx{0.f, 0.f};
    glm::vec2   courtM{0.f, 0.f};

    float confidence = 0.f;
    bool  occluded   = false;   // Overlaps another box; position may be unreliable
    bool  positionEstimated = false; // Frame uses box bottom to estimate foot position without a reliable shoe observation
    bool  replayEstimated = false; // Interpolated or unconfirmed point in replay; UI display flag only
    bool  visible    = true;    // Whether the track is visible in the current frame
    float lostSec    = 0.f;     // Consecutive lost duration in seconds

    // Whether the projected foot point falls inside the court rectangle (Pipeline rule 3).
    // false = spectator / bench / sideline person; excluded from UI overlays and metrics.
    // courtM may still hold a finite raw projection when onCourt == false for diagnostics.
    bool  onCourt    = false;
    std::string jerseyNumber;   // Real shirt number. Empty until verified. Preserve "00".
    bool recoveredFoot = false; // An estimated replay foot without a measured body box.
    int replayTrackId = -1;    // First tracker ID of a confirmed replay association.

    // Keep a selected, identified player across raw tracking-ID changes.
    int selectionId() const {
        const int jKey = jerseySelectionId(team, jerseyNumber);
        if (jKey >= 0) return jKey;
        return replayTrackId >= 0 ? replayTrackId : id;
    }
};

// Provenance of a replay ball estimate in court metres.
enum class BallSource : std::uint8_t {
    Measured     = 0, // Directly observed ball position
    Interpolated = 1, // Offline 3D bridge or short pass/flight trajectory interpolation
    CarrierHold  = 2  // Mid/long occlusion or boundary hold anchored to a verified carrier selectionId()
};

struct ReplayBall {
    glm::vec2  courtM{0.f, 0.f}; // Estimated floor position, in metres.
    bool       interpolated       = false;
    BallSource source             = BallSource::Measured;
    int        carrierSelectionId = -1; // Track::selectionId() when CarrierHold, else -1
};

struct FrameTracks {
    int                frameIndex = -1;
    double             timeSec    = 0.0;
    std::vector<Track> tracks;
    std::optional<ReplayBall> ball;
};

struct TrackStore {
    int   width  = 0;
    int   height = 0;
    float fps    = 0.f;
    std::vector<FrameTracks> frames;

    int size() const { return static_cast<int>(frames.size()); }

    const FrameTracks* at(int i) const {
        if (i < 0 || i >= size()) return nullptr;
        return &frames[static_cast<std::size_t>(i)];
    }

    void clear() {
        frames.clear();
        width = height = 0;
        fps   = 0.f;
    }
};

struct PlayerMetrics {
    float distToCentroid   = 0.f;   // Distance to own team centroid (m)
    float distToNearestMate = 0.f;  // Distance to nearest teammate (m)
    float distToNearestOpp = 0.f;   // Distance to nearest opponent (m)
    bool  ballSide         = false; // Ball detection not used here; always false
};

struct TeamMetrics {
    float width       = 0.f;
    float depth       = 0.f;
    float area        = 0.f;
    float spacing     = 0.f;
    float compactness = 0.f;
    int   paintCount  = 0;
    int   threeCount  = 0;
    float distanceCovered = 0.f;

    glm::vec2              centroid{0.f, 0.f};
    std::vector<glm::vec2> hull;        // Convex hull vertices in court metres

    int  validCount = 0;
    bool valid      = false;            // False when valid player count is insufficient
};

// Calibration point pair: image pixel location and corresponding court coordinates.
struct CourtPoint {
    glm::vec2 px{0.f, 0.f};
    glm::vec2 m{0.f, 0.f};
};

// Foot point: midpoint of the bounding box bottom edge.
// Do not use the box centroid -- it includes player height and drifts with camera distance.
inline glm::vec2 footPoint(const ofRectangle& box) {
    return {box.x + box.width * 0.5f, box.y + box.height};
}

} // namespace bv
