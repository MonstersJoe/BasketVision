#pragma once

// ReplayEntities -- Offline verified basketball, jersey, handoff, and foot tables.
//
// Coordinates:
//   - ReplayBall::courtM is in physical court metres [0, length] x [0, width].
//   - ReplayFoot / refinedFeet / ReplayRescannedPlayer::box & footPx are in
//     source image pixels and projected to court metres through CourtModel.

#include "core/Types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bv {

struct CourtSpec;
class FrameCache;

struct ReplayIdentity {
    int         firstFrame   = 0;
    int         lastFrame    = 0;
    Team        team         = Team::Unknown;
    std::string jersey;
    int         selectionKey = -1;
};

struct ReplayFoot {
    int       trackId = -1;
    glm::vec2 imagePx{0.f, 0.f};
    Team      team    = Team::Unknown;
};

struct ReplayReacquisition {
    int  firstFrame    = 0;
    int  lastFrame     = 0;
    int  previousTrack = -1;
    int  previousFrame = -1;
    Team team          = Team::Unknown;
};

struct ReplayForwardLink {
    int  lastBeforeFrame = -1;
    int  nextTrack       = -1;
    int  nextFrame       = -1;
    Team team            = Team::Unknown;
};

struct ReplayTeamOverride {
    int  firstFrame = 0;
    int  lastFrame  = 0;
    Team team       = Team::Unknown;
};

struct ReplayExcludedSpan {
    int firstFrame = 0;
    int lastFrame  = 0;
};

struct ReplayRescannedPlayer {
    int         trackId = -1;
    ofRectangle box;
    glm::vec2   footPx{0.f, 0.f};
    Team        team = Team::Unknown;
};

struct ReplayOrigin {
    int                   track = -1;
    Team                  team  = Team::Unknown;
    const ReplayIdentity* name  = nullptr;
};

template <typename T>
struct ReplayTrackTable {
    static constexpr int kDirectLimit = 4096;
    std::vector<std::vector<T>>             direct;
    std::unordered_map<int, std::vector<T>> overflow;

    void push(int id, T item) {
        if (id >= 0 && id < kDirectLimit) {
            const std::size_t idx = static_cast<std::size_t>(id);
            if (idx >= direct.size()) direct.resize(idx + 1);
            direct[idx].push_back(std::move(item));
        } else {
            overflow[id].push_back(std::move(item));
        }
    }

    const std::vector<T>* find(int id) const {
        if (id >= 0 && static_cast<std::size_t>(id) < direct.size()) {
            const auto& vec = direct[static_cast<std::size_t>(id)];
            return vec.empty() ? nullptr : &vec;
        }
        if (!overflow.empty()) {
            const auto it = overflow.find(id);
            return it == overflow.end() ? nullptr : &it->second;
        }
        return nullptr;
    }
};

struct FrameJerseyClaim {
    int           trackId = -1;
    std::uint8_t  team    = 0;
    std::uint16_t code    = 0;
};

struct ReplayEntities {
    std::string                                         trackHash;
    ReplayTrackTable<ReplayIdentity>                    identities;
    std::vector<std::uint32_t>                          frameClaimOffsets;
    std::vector<FrameJerseyClaim>                       frameClaims;
    std::vector<std::optional<ReplayBall>>              balls;
    std::vector<std::vector<ReplayFoot>>                feet;
    ReplayTrackTable<ReplayReacquisition>               reacquisitions;
    ReplayTrackTable<ReplayForwardLink>                 forwardReacquisitions;
    ReplayTrackTable<ReplayTeamOverride>                teamOverrides;
    ReplayTrackTable<ReplayExcludedSpan>                excluded;
    std::vector<std::vector<std::pair<int, glm::vec2>>> refinedFeet;
    std::vector<std::vector<ReplayRescannedPlayer>>     rescanned;

    const std::vector<ReplayFoot>* feetAt(int frame) const {
        if (frame < 0 || static_cast<std::size_t>(frame) >= feet.size()) return nullptr;
        const auto& vec = feet[static_cast<std::size_t>(frame)];
        return vec.empty() ? nullptr : &vec;
    }

    const std::vector<ReplayRescannedPlayer>* rescannedAt(int frame) const {
        if (frame < 0 || static_cast<std::size_t>(frame) >= rescanned.size()) return nullptr;
        const auto& vec = rescanned[static_cast<std::size_t>(frame)];
        return vec.empty() ? nullptr : &vec;
    }

    const ReplayIdentity* identityAt(int frame, int track) const {
        const auto* list = identities.find(track);
        if (!list) return nullptr;
        for (const ReplayIdentity& person : *list) {
            if (frame >= person.firstFrame && frame <= person.lastFrame) return &person;
        }
        return nullptr;
    }

    const ReplayReacquisition* reacquiredAt(int frame, int track) const {
        const auto* list = reacquisitions.find(track);
        if (!list) return nullptr;
        for (const ReplayReacquisition& player : *list) {
            if (frame >= player.firstFrame && frame <= player.lastFrame) return &player;
        }
        return nullptr;
    }

    Team teamOverrideAt(int frame, int track) const {
        const auto* list = teamOverrides.find(track);
        if (!list) return Team::Unknown;
        for (const ReplayTeamOverride& item : *list) {
            if (frame >= item.firstFrame && frame <= item.lastFrame) return item.team;
        }
        return Team::Unknown;
    }

    bool isExcludedAt(int frame, int track) const {
        const auto* list = excluded.find(track);
        if (!list) return false;
        for (const ReplayExcludedSpan& span : *list) {
            if (frame >= span.firstFrame && frame <= span.lastFrame) return true;
        }
        return false;
    }

    const glm::vec2* refinedFootAt(int frame, int track) const {
        if (frame < 0 || static_cast<std::size_t>(frame) >= refinedFeet.size()) return nullptr;
        for (const auto& entry : refinedFeet[static_cast<std::size_t>(frame)]) {
            if (entry.first == track) return &entry.second;
        }
        return nullptr;
    }

    bool hasJerseyAt(int frame, Team team, const std::string& jersey, int exceptTrack) const;
    bool crossesConflictingIdentity(int track, int fromFrame, int toFrame) const;
    bool crossesSegmentBoundary(int track, int fromFrame, int toFrame) const;
    bool hasOpposingRecentIdentity(int frame, int track, Team team, int lookbackFrames = 45) const;
    const ReplayForwardLink* nextLinkAt(int frame, int track, Team team) const;
    const ReplayIdentity*    resolveForwardJersey(int frame, int track, Team team) const;
    std::optional<ReplayOrigin> resolveOrigin(int frame, int track) const;
    bool applyIdentity(int frame, Track& track) const;
};

// Compute the 64-bit FNV-1a hex fingerprint directly from an in-memory buffer.
std::string replayTrackHashBytes(const char* data, std::size_t size);

// Load offline replay entity annotations matching the clip dimensions and court spec.
ReplayEntities loadReplayEntities(const std::string& path, const FrameCache& video, const CourtSpec& court);

} // namespace bv
