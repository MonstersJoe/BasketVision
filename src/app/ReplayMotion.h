#pragma once

#include "app/Pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace bv {

// A broadcast pan can move the camera every frame while retaining one fixed court.
inline bool sameReplayShot(const FrameResult& a, const FrameResult& b) {
    return a.calib.valid && a.calib.trusted && b.calib.valid && b.calib.trusted &&
           a.frame.frameIndex - a.calib.heldFrames == b.frame.frameIndex - b.calib.heldFrames;
}

// Offline, centred spike-resistant smoothing in physical metres.
// Combines a rolling coordinate-wise median (kills 1-3 frame vertical foot-locator spikes)
// with a symmetric zero-phase weighted average so straight runs keep their speed and timing.
// Only the same ID's observations participate (preserves peer independence R-02).
inline glm::vec2 replayCourtM(const Track& player, int index, const std::vector<FrameResult>& frames,
                              const std::vector<char>& available, const PipelineConfig& cfg) {
    const int nFrames = static_cast<int>(std::min(frames.size(), available.size()));
    if (index < 0 || index >= nFrames || !available[index]) return player.courtM;
    if (!std::isfinite(player.courtM.x) || !std::isfinite(player.courtM.y)) return player.courtM;
    const FrameResult& center = frames[index];
    const auto findPlayer = [&](int i) -> const Track* {
        const auto& tracks = frames[i].frame.tracks;
        const auto it = std::find_if(tracks.begin(), tracks.end(), [&](const Track& q) { return q.id == player.id; });
        return it == tracks.end() ? nullptr : &*it;
    };
    const auto usableNeighbor = [&](const Track* q) -> bool {
        if (!q || !q->visible || q->occluded) return false;
        if (!std::isfinite(q->courtM.x) || !std::isfinite(q->courtM.y)) return false;
        if (player.onCourt && q->onCourt && player.team != Team::Unknown && q->team != player.team) return false;
        return true;
    };

    // 1) Local symmetric rolling median to estimate a spike-free anchor.
    std::array<float, 32> medXs{};
    std::array<float, 32> medYs{};
    std::size_t medCount = 0;
    medXs[medCount] = player.courtM.x;
    medYs[medCount] = player.courtM.y;
    ++medCount;
    for (int step : {-1, 1}) {
        for (int i = index + step; i >= 0 && i < nFrames; i += step) {
            if (!available[i] || !sameReplayShot(center, frames[i])) break;
            const double dt = (frames[i].frame.timeSec - center.frame.timeSec) * step;
            if (!(dt > 0.0 && dt <= cfg.replayMedianSec)) break;
            const Track* q = findPlayer(i);
            if (!usableNeighbor(q)) continue;
            if (player.onCourt && !q->onCourt) continue;
            if (medCount < medXs.size()) {
                medXs[medCount] = q->courtM.x;
                medYs[medCount] = q->courtM.y;
                ++medCount;
            }
        }
    }
    glm::vec2 medianPt = player.courtM;
    const bool haveMedian = medCount >= 3;
    if (haveMedian) {
        auto med = [medCount](std::array<float, 32>& v) {
            const std::size_t m = medCount / 2;
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(m),
                             v.begin() + static_cast<std::ptrdiff_t>(medCount));
            return v[m];
        };
        medianPt = {med(medXs), med(medYs)};
    }

    // 2) Symmetric zero-phase weighted pairs with Huber spike rejection.
    glm::vec2 sum{0.f};
    float weights = 0.f;
    const float spikeThr = std::max(0.08f, cfg.replaySpikeM);
    for (int l = index - 1, r = index + 1; l >= 0 && r < nFrames; --l, ++r) {
        if (!available[l] || !available[r] || !sameReplayShot(center, frames[l]) || !sameReplayShot(center, frames[r])) break;
        const double before = center.frame.timeSec - frames[l].frame.timeSec;
        const double after = frames[r].frame.timeSec - center.frame.timeSec;
        const double extent = std::max(before, after);
        if (std::min(before, after) <= 0.0 || extent >= cfg.replaySmoothSec) break;
        const Track* a = findPlayer(l);
        const Track* b = findPlayer(r);
        if (player.onCourt && ((a && a->onCourt && a->team != player.team) || (b && b->onCourt && b->team != player.team))) break;
        if (!usableNeighbor(a) || !usableNeighbor(b)) continue;
        if (player.onCourt && (!a->onCourt || !b->onCourt)) continue;
        if (!cfg.replayMotion.allows(a->courtM, b->courtM, before + after)) break;
        const glm::vec2 mid = glm::mix(a->courtM, b->courtM, static_cast<float>(before / (before + after)));
        float weight = 2.f * static_cast<float>(1.0 - extent / cfg.replaySmoothSec);
        if (haveMedian) {
            const float dev = glm::distance(mid, medianPt);
            if (dev > spikeThr * 2.0f) continue;
            if (dev > spikeThr) weight *= (spikeThr / dev) * (spikeThr / dev);
        }
        sum += weight * mid;
        weights += weight;
    }
    if (weights <= 0.f) {
        // Fallback: if no symmetric pair exists but local median catches a large single-frame spike, pull toward median.
        if (haveMedian && glm::distance(player.courtM, medianPt) > spikeThr) return medianPt;
        return player.courtM;
    }
    const glm::vec2 predicted = sum / weights;
    // Strongly suppress single-frame foot-locator spikes (e.g. 0.5-1.5m vertical jumps).
    const float residual = glm::distance(player.courtM, predicted);
    float centerWeight = 1.f;
    if (residual > spikeThr) {
        const float ratio = spikeThr / residual;
        centerWeight = (residual > spikeThr * 1.8f) ? 0.05f : (ratio * ratio);
    } else if (residual > cfg.replayMotion.footNoiseM && weights >= 2.f) {
        centerWeight = cfg.replayMotion.footNoiseM / residual;
    }
    return (centerWeight * player.courtM + sum) / (centerWeight + weights);
}

// Estimate local court-plane velocity (m/s) of a track around `anchorIndex` within the same shot,
// using `smoothedAt(frameIdx, trackIdx, track)` to avoid redundant smoothing recomputation.
template <typename SmoothFn>
inline std::optional<glm::vec2> replayTrackVelocityMpsWith(int trackId, int anchorIndex, int direction,
                                                           const std::vector<FrameResult>& frames,
                                                           const std::vector<char>& available,
                                                           const PipelineConfig& cfg,
                                                           SmoothFn&& smoothedAt) {
    const int nFrames = static_cast<int>(std::min(frames.size(), available.size()));
    if (anchorIndex < 0 || anchorIndex >= nFrames || !available[anchorIndex]) {
        return std::nullopt;
    }
    const FrameResult& anchorFrame = frames[anchorIndex];
    const auto findVis = [&](int i, std::size_t& outIdx) -> const Track* {
        const auto& tr = frames[i].frame.tracks;
        for (std::size_t k = 0; k < tr.size(); ++k) {
            const Track& q = tr[k];
            if (q.id == trackId && q.visible && !q.occluded &&
                std::isfinite(q.courtM.x) && std::isfinite(q.courtM.y)) {
                outIdx = k;
                return &q;
            }
        }
        return nullptr;
    };
    std::size_t idx0 = 0;
    const Track* p0 = findVis(anchorIndex, idx0);
    if (!p0) return std::nullopt;
    const glm::vec2 c0 = smoothedAt(anchorIndex, idx0, *p0);
    if (!std::isfinite(c0.x) || !std::isfinite(c0.y)) return std::nullopt;

    glm::vec2 weightedVel{0.f, 0.f};
    float weightSum = 0.f;
    const int step = (direction >= 0) ? 1 : -1;
    for (int i = anchorIndex + step; i >= 0 && i < nFrames; i += step) {
        if (!available[i] || !sameReplayShot(anchorFrame, frames[i])) break;
        const double dt = std::abs(frames[i].frame.timeSec - anchorFrame.frame.timeSec);
        if (dt > 0.25) break;
        if (dt < 0.045) continue;
        std::size_t idxi = 0;
        const Track* pi = findVis(i, idxi);
        if (!pi) continue;
        const glm::vec2 ci = smoothedAt(i, idxi, *pi);
        if (!std::isfinite(ci.x) || !std::isfinite(ci.y)) continue;
        if (!cfg.replayMotion.allows(c0, ci, dt)) continue;
        const glm::vec2 v = (direction >= 0 ? (ci - c0) : (c0 - ci)) / static_cast<float>(dt);
        const float w = static_cast<float>(dt);
        weightedVel += w * v;
        weightSum += w;
    }
    if (weightSum <= 0.f) return std::nullopt;
    glm::vec2 vel = weightedVel / weightSum;
    const float speed = glm::length(vel);
    if (speed > cfg.replayMotion.maxSpeedMps) {
        vel *= (cfg.replayMotion.maxSpeedMps / speed);
    }
    return vel;
}

// Cubic Hermite interpolation in court metres for curved screen/roll trajectories.
// Falls back smoothly to linear interpolation when velocities are unavailable, and clamps
// tangents so noisy velocity estimates never overshoot.
inline glm::vec2 replayHermitePos(const glm::vec2& p0, const glm::vec2& p1,
                                  const std::optional<glm::vec2>& v0,
                                  const std::optional<glm::vec2>& v1,
                                  double spanSec, float u) {
    const float t = std::clamp(u, 0.f, 1.f);
    if (!v0 && !v1) return glm::mix(p0, p1, t);
    const float dt = static_cast<float>(std::max(1e-4, spanSec));
    const glm::vec2 chord = p1 - p0;
    const float maxTan = std::max(0.5f, glm::length(chord) * 1.5f);
    auto clampTan = [&](const glm::vec2& m) {
        const float len = glm::length(m);
        return (len > maxTan && len > 1e-5f) ? (m * (maxTan / len)) : m;
    };
    const glm::vec2 m0 = clampTan(v0 ? (*v0 * dt) : chord);
    const glm::vec2 m1 = clampTan(v1 ? (*v1 * dt) : chord);
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float h00 = 2.f * t3 - 3.f * t2 + 1.f;
    const float h10 = t3 - 2.f * t2 + t;
    const float h01 = -2.f * t3 + 3.f * t2;
    const float h11 = t3 - t2;
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
}

// Push an occluded interpolated marker slightly away from overlapping visible screeners
// so two markers do not collapse into one dot on the minimap.
inline glm::vec2 separateFromOccluder(const glm::vec2& pos, const std::vector<Track>& visiblePeers,
                                      int selfId, float minDistM, const CourtSpec& spec) {
    if (minDistM <= 0.f) return pos;
    glm::vec2 out = pos;
    for (const Track& peer : visiblePeers) {
        if (!peer.visible || peer.id == selfId) continue;
        if (!std::isfinite(peer.courtM.x) || !std::isfinite(peer.courtM.y)) continue;
        const glm::vec2 diff = out - peer.courtM;
        const float dist = glm::length(diff);
        if (dist < minDistM) {
            const glm::vec2 dir = (dist > 1e-4f) ? (diff / dist) : glm::vec2(0.f, 1.f);
            out = peer.courtM + dir * minDistM;
        }
    }
    out.x = std::clamp(out.x, 0.f, spec.length);
    out.y = std::clamp(out.y, 0.f, spec.width);
    return out;
}

} // namespace bv
