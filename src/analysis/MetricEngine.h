#pragma once

// MetricEngine -- Formation metrics engine (see METRICS.md).
//
// Consumes only court coordinates in metres (Track::courtM); agnostic to data
// sources and never touches images.
// Dependency direction: analysis/ -> core/ (never includes vision/, ofPixels,
// or OpenCV).
//
// Two subtle details handled centrally here:
//   1) Attacking coordinate frame (ARCHITECTURE §3.3): when
//      attacksPositiveX == false, points are first rotated by 180 deg via
//      { length - x, width - y } before all checks. WIDTH / DEPTH / AREA /
//      SPACING / COMPACTNESS are rotation-invariant; PAINT / THREE are not --
//      they must be evaluated relative to the team's attacking hoop, otherwise
//      paint/three counts will be mirrored.
//   2) When the number of eligible players < 3, valid = false and all numeric
//      fields are zeroed (METRICS §0).
//
// Notes:
//   - PlayerMetrics / TeamMetrics fields are frozen (Types.h is Lead's
//     contract), so outlierCount from METRICS §3 has no dedicated field: this
//     implementation applies outlier filtering only to convex hull / AREA (as
//     specified: "before computing the convex hull"); see comments in .cpp.
//   - distanceCovered requires cross-frame accumulation while team() receives
//     only a single frame, so the engine keeps a small amount of mutable state.
//     Do not call concurrently on the same instance across threads; calling from
//     the UI main thread (Stage 2 in ARCHITECTURE §7) is safe.

#include "core/CourtSpec.h"
#include "core/Types.h"

#include <array>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace bv {

class MetricEngine {
public:
    explicit MetricEngine(const CourtSpec& spec);

    // Per-frame, per-team formation metrics. f is read-only.
    TeamMetrics team(const FrameTracks& f, Team t, bool attacksPositiveX) const;

    // Individual metrics for a single player. trackId matches Track::selectionId()
    // first among eligible (on-court, non-occluded, visible) tracks, falling back
    // to raw Track::id. Returns all zeros when trackId does not exist or is
    // ineligible (PlayerMetrics has no valid field; see comments in .cpp).
    PlayerMetrics player(const FrameTracks& f, int trackId, bool attacksPositiveX) const;

    // Whether eligible player count >= 3 (without outlier removal).
    bool hasEnoughPlayers(const FrameTracks& f, Team t) const;

    // Additions beyond the contract; signatures above are unchanged
    // Reset the cross-frame distance accumulator. Call when switching clips or
    // restarting analysis; the engine also auto-resets on non-consecutive frame
    // indices (seek / frame skip), so omitting it is generally harmless.
    void resetDistance();

    // Advance only the cross-frame distance accumulator for team `t` on `f`
    // (court metres, zero heap allocations, skips convex hull / spacing / zone work).
    // Returns the same mean distanceCovered (m) as team(f, t, attacksPositiveX).distanceCovered.
    float stepDistance(const FrameTracks& f, Team t, bool attacksPositiveX) const;

private:
    // One filtered sample: Track::selectionId() + raw court coordinates (before attacking-frame transform).
    struct Sample {
        int        id = -1;
        glm::dvec2 court{0.0, 0.0};
    };

    // One entry per team; index = Team enum value (Unknown=0, A=1, B=2).
    struct DistanceState {
        static constexpr int kDirectLimit     = 2048;
        static constexpr int kJerseyDirectCap = 204;
        static constexpr int kJerseyMinId     = std::numeric_limits<int>::max() - (kJerseyDirectCap - 1);

        bool   primed               = false;
        int    lastFrameIndex       = -1;
        double lastTimeSec          = -1.0;
        bool   lastAttacksPositiveX = false;
        std::vector<Sample>             lastPos;          // previous-frame court positions (m), <= ~5 active tracks
        std::vector<double>             travelledDirect;  // O(1) direct table for 0 <= id < kDirectLimit
        std::vector<std::uint8_t>       travelledPresent;
        std::vector<int>                travelledTouched;
        std::array<double, kJerseyDirectCap>       jerseyTravelled{};
        std::array<std::uint8_t, kJerseyDirectCap> jerseyPresent{};
        std::vector<int>                           jerseyTouched;
        std::unordered_map<int, double> travelledOverflow;

        void clearTravelled() {
            for (int id : travelledTouched) {
                const auto u = static_cast<std::size_t>(id);
                travelledPresent[u] = 0;
                travelledDirect[u]  = 0.0;
            }
            travelledTouched.clear();
            for (int slot : jerseyTouched) {
                const auto u = static_cast<std::size_t>(slot);
                jerseyPresent[u]   = 0;
                jerseyTravelled[u] = 0.0;
            }
            jerseyTouched.clear();
            if (!travelledOverflow.empty()) travelledOverflow.clear();
        }

        void addTravelled(int id, double d) {
            if (id >= 0 && id < kDirectLimit) {
                const auto u = static_cast<std::size_t>(id);
                if (u >= travelledDirect.size()) {
                    const std::size_t next = std::min<std::size_t>(
                        kDirectLimit, std::max<std::size_t>(u + 64u, travelledDirect.size() * 2u));
                    travelledDirect.resize(next, 0.0);
                    travelledPresent.resize(next, 0);
                }
                if (!travelledPresent[u]) {
                    travelledPresent[u] = 1;
                    travelledDirect[u]  = 0.0;
                    travelledTouched.push_back(id);
                }
                travelledDirect[u] += d;
                return;
            }
            if (id >= kJerseyMinId) {
                const int slot = std::numeric_limits<int>::max() - id;
                const auto u = static_cast<std::size_t>(slot);
                if (!jerseyPresent[u]) {
                    jerseyPresent[u]   = 1;
                    jerseyTravelled[u] = 0.0;
                    jerseyTouched.push_back(slot);
                }
                jerseyTravelled[u] += d;
                return;
            }
            travelledOverflow[id] += d;
        }

        double getTravelled(int id) const {
            if (id >= 0 && static_cast<std::size_t>(id) < travelledPresent.size()) {
                const auto u = static_cast<std::size_t>(id);
                return travelledPresent[u] ? travelledDirect[u] : 0.0;
            }
            if (id >= kJerseyMinId) {
                const auto u = static_cast<std::size_t>(std::numeric_limits<int>::max() - id);
                return jerseyPresent[u] ? jerseyTravelled[u] : 0.0;
            }
            const auto it = travelledOverflow.find(id);
            return it != travelledOverflow.end() ? it->second : 0.0;
        }
    };

    static int teamIndex(Team t);

    void   collectInto(const FrameTracks& f, Team t, std::vector<Sample>& out) const;
    void   updateDistance(const FrameTracks& f, Team t, const std::vector<Sample>& samples,
                          bool attacksPositiveX) const;
    double meanDistanceCovered(Team t, const std::vector<Sample>& samples) const;

    CourtSpec spec_;

    // team() is const (per contract), but distanceCovered must accumulate across frames.
    mutable DistanceState dist_[3];
    // Reusable scratch buffers to eliminate per-frame heap allocations inside team().
    mutable std::vector<Sample>     samplesScratch_;
    mutable std::vector<glm::dvec2> ptsScratch_;
    mutable std::vector<glm::dvec2> hullInScratch_;
    mutable std::vector<glm::dvec2> hullScratch_;
};

} // namespace bv
