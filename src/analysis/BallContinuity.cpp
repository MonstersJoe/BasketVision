#include "analysis/BallContinuity.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace bv {
namespace {

constexpr float kMinNormSq = 1e-12f;

inline float clampFloat(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

inline double distSqD(const glm::vec2& a, const glm::vec2& b) {
    const double dx = static_cast<double>(a.x) - static_cast<double>(b.x);
    const double dy = static_cast<double>(a.y) - static_cast<double>(b.y);
    return dx * dx + dy * dy;
}

inline float smoothstepF(float u) {
    const float c = clampFloat(u, 0.f, 1.f);
    return c * c * (3.f - 2.f * c);
}

inline glm::vec2 clampOffset(float dx, float dy, float maxR) {
    if (maxR <= 0.f) return {0.f, 0.f};
    const float dSq = dx * dx + dy * dy;
    if (dSq <= maxR * maxR || dSq <= kMinNormSq) return {dx, dy};
    const float scale = maxR / std::sqrt(dSq);
    return {dx * scale, dy * scale};
}

inline std::uint8_t teamCode(Team t) {
    if (t == Team::A) return 1u;
    if (t == Team::B) return 2u;
    return 0u;
}

inline bool isTrackEligible(const Track& tr, const BallContinuityConfig& cfg) {
    if (tr.team == Team::Unknown) return false;
    if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) return false;
    if (tr.selectionId() < 0) return false;
    if (tr.replayEstimated) return true;
    if (!tr.onCourt) return false;
    if (!tr.visible && tr.lostSec > cfg.trackLostGraceSec) return false;
    return true;
}

struct AnchorCarrier {
    int          sid  = -1;
    std::uint8_t team = 0u; // 1 = Team::A, 2 = Team::B
    float        ox   = 0.f;
    float        oy   = 0.f;
};

struct PlayerObs {
    int          sid       = -1;
    std::uint8_t team      = 0u;
    float        px        = 0.f;
    float        py        = 0.f;
    float        distSq    = 0.f;
    bool         estimated = false;
};

struct PlayerSeries {
    int fStart = 0;
    int fEnd   = -1;
    float obsFrac = 0.f;
    std::vector<glm::vec2>    pos;
    std::vector<std::uint8_t> valid;

    bool has(int f) const {
        if (f < fStart || f > fEnd) return false;
        return valid[static_cast<std::size_t>(f - fStart)] != 0u;
    }

    const glm::vec2& at(int f) const {
        return pos[static_cast<std::size_t>(f - fStart)];
    }

    bool hasRange(int lo, int hi) const {
        if (lo > hi) return true;
        if (lo < fStart || hi > fEnd) return false;
        for (int f = lo; f <= hi; ++f) {
            if (valid[static_cast<std::size_t>(f - fStart)] == 0u) return false;
        }
        return true;
    }
};

struct LiveRun {
    int lo = 0;
    int hi = 0;
};

} // namespace

BallContinuityStats BallContinuity::resolve(
    int totalFrames,
    double fps,
    const CourtSpec& spec,
    const std::vector<std::optional<ReplayBall>>& rawBalls,
    const std::vector<std::uint8_t>& trustedMask,
    const std::vector<TacticalSegment>& segments,
    const FrameTracksView& frameView,
    std::vector<std::optional<ReplayBall>>& outResolved,
    const BallContinuityConfig& cfg) {
    const auto tStart = std::chrono::steady_clock::now();

    BallContinuityStats stats;
    outResolved.clear();

    if (totalFrames <= 0) {
        const auto tEnd = std::chrono::steady_clock::now();
        stats.elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
        return stats;
    }

    const int n = totalFrames;
    outResolved.assign(static_cast<std::size_t>(n), std::nullopt);
    stats.totalFrames = n;

    const bool specOk = std::isfinite(spec.length) && spec.length > 0.f &&
                        std::isfinite(spec.width) && spec.width > 0.f;
    const bool fpsOk  = std::isfinite(fps) && fps > 0.0;
    if (!specOk || !fpsOk) {
        const auto tEnd = std::chrono::steady_clock::now();
        stats.elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
        return stats;
    }

    const float courtL = spec.length;
    const float courtW = spec.width;
    const float ballMargin = std::max(0.f, cfg.rawBallSanityMarginM);

    std::vector<std::uint8_t> isDead(static_cast<std::size_t>(n), 0u);
    std::vector<std::uint8_t> segOff(static_cast<std::size_t>(n), 0u);
    for (const TacticalSegment& seg : segments) {
        const int lo = std::max(0, seg.startFrame);
        const int hi = std::min(n - 1, seg.endFrame);
        if (lo > hi) continue;
        const bool dead = (seg.kind == SegmentKind::DeadBall);
        const std::uint8_t deadVal = dead ? 1u : 0u;
        const std::uint8_t offVal  = dead ? 0u : teamCode(seg.offenseTeam);
        std::fill(isDead.begin() + lo, isDead.begin() + hi + 1, deadVal);
        std::fill(segOff.begin() + lo, segOff.begin() + hi + 1, offVal);
    }

    const std::size_t trustedSz = trustedMask.size();
    const std::size_t rawSz     = rawBalls.size();

    auto isTrusted = [&](int f) -> bool {
        if (f < 0) return false;
        const std::size_t idx = static_cast<std::size_t>(f);
        return idx < trustedSz && trustedMask[idx] != 0u;
    };

    auto hasRawSlot = [&](int f) -> bool {
        if (f < 0) return false;
        const std::size_t idx = static_cast<std::size_t>(f);
        return idx < rawSz && rawBalls[idx].has_value();
    };

    auto hasValidRawBall = [&](int f) -> bool {
        if (!hasRawSlot(f)) return false;
        const glm::vec2& p = rawBalls[static_cast<std::size_t>(f)]->courtM;
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
        return p.x >= -ballMargin && p.x <= courtL + ballMargin &&
               p.y >= -ballMargin && p.y <= courtW + ballMargin;
    };

    auto clampedRawBallPos = [&](int f) -> glm::vec2 {
        const glm::vec2& p = rawBalls[static_cast<std::size_t>(f)]->courtM;
        return {clampFloat(p.x, 0.f, courtL), clampFloat(p.y, 0.f, courtW)};
    };

    for (int i = 0; i < n; ++i) {
        if (!isTrusted(i)) continue;
        ++stats.trustedFrames;
        if (isDead[static_cast<std::size_t>(i)] != 0u) {
            ++stats.deadBallFrames;
            if (!hasRawSlot(i)) ++stats.deadBallSkipped;
        } else {
            ++stats.liveFrames;
            if (hasValidRawBall(i)) ++stats.rawLiveBallFrames;
        }
    }

    // 3. Extract contiguous trusted non-DeadBall live runs, bridging brief untrusted micro-gaps.
    const int mergeGap = std::max(1, static_cast<int>(std::lround(static_cast<double>(cfg.mergeGapSec) * fps)));
    std::vector<LiveRun> runs;
    {
        int i = 0;
        while (i < n) {
            if (!isTrusted(i) || isDead[static_cast<std::size_t>(i)] != 0u) {
                ++i;
                continue;
            }
            int j = i;
            while (j + 1 < n && isTrusted(j + 1) && isDead[static_cast<std::size_t>(j + 1)] == 0u) {
                ++j;
            }
            bool canMerge = false;
            if (!runs.empty() && (i - runs.back().hi) <= mergeGap) {
                bool deadBetween = false;
                for (int k = runs.back().hi + 1; k < i; ++k) {
                    if (isDead[static_cast<std::size_t>(k)] != 0u) {
                        deadBetween = true;
                        break;
                    }
                }
                canMerge = !deadBetween;
            }
            if (canMerge) {
                runs.back().hi = j;
            } else {
                runs.push_back(LiveRun{i, j});
            }
            i = j + 1;
        }
    }

    const double maxStep = static_cast<double>(cfg.continuityStepSlackM) +
                           static_cast<double>(cfg.continuityMaxSpeedMps) / fps;
    const double maxStepSq = maxStep * maxStep;
    const float  preferSidRadiusSq = cfg.preferSidRadiusM * cfg.preferSidRadiusM;
    const int    searchRadius = std::max(0, cfg.anchorSearchRadiusFrames);
    const int    maxInternalBlink = std::max(
        cfg.playerMinInternalBlinkFrames,
        static_cast<int>(std::lround(static_cast<double>(cfg.playerMaxInternalBlinkSec) * fps)));
    const int    maxEdgeHold = std::max(
        cfg.playerMinEdgeHoldFrames,
        static_cast<int>(std::lround(static_cast<double>(cfg.playerMaxEdgeHoldSec) * fps)));
    const int    case4MaxExt = std::max(
        1,
        std::max(cfg.case4MinExtendFrames,
                 static_cast<int>(std::lround(static_cast<double>(cfg.case4MaxExtendSec) * fps))));
    const int    case4MaxBlink = std::max(
        cfg.case4MinBlinkFrames,
        static_cast<int>(std::lround(static_cast<double>(cfg.case4MaxBlinkSec) * fps)));
    const double maxAnyTwoSidedGapSec = static_cast<double>(
        std::max({cfg.case1MaxGapSec, cfg.case2MaxGapSec, cfg.case3MaxGapSec}));

    std::vector<PlayerObs>  framePlayers;
    framePlayers.reserve(16);
    PlayerSeries            seriesL;
    PlayerSeries            seriesR;
    std::vector<ReplayBall> cand;

    auto findPlayerInFrame = [&](int fk, int sid, glm::vec2& outPos) -> bool {
        if (!frameView || fk < 0 || fk >= n || !isTrusted(fk)) return false;
        const FrameTracks* ft = frameView(fk);
        if (!ft) return false;
        bool found = false;
        bool foundEstimated = true;
        for (const Track& tr : ft->tracks) {
            if (!isTrackEligible(tr, cfg)) continue;
            if (tr.selectionId() != sid) continue;
            if (!found || (foundEstimated && !tr.replayEstimated)) {
                outPos.x = clampFloat(tr.courtM.x, 0.f, courtL);
                outPos.y = clampFloat(tr.courtM.y, 0.f, courtW);
                found = true;
                foundEstimated = tr.replayEstimated;
                if (!foundEstimated) break;
            }
        }
        return found;
    };

    auto findAnchorCarrier = [&](int fi, bool strict, int preferSid, std::uint8_t preferTeam) -> std::optional<AnchorCarrier> {
        if (!frameView || !hasValidRawBall(fi)) return std::nullopt;
        const glm::vec2 bPos = clampedRawBallPos(fi);
        const std::uint8_t offT = (preferTeam == 1u || preferTeam == 2u)
                                      ? preferTeam
                                      : segOff[static_cast<std::size_t>(fi)];

        const int totalOffsets = 1 + 2 * searchRadius;
        for (int oi = 0; oi < totalOffsets; ++oi) {
            const int delta = (oi == 0) ? 0 : (((oi & 1) != 0) ? -((oi + 1) / 2) : (oi / 2));
            const int fk = fi + delta;
            if (fk < 0 || fk >= n || !isTrusted(fk)) continue;
            const FrameTracks* ft = frameView(fk);
            if (!ft || ft->tracks.empty()) continue;

            framePlayers.clear();
            for (const Track& tr : ft->tracks) {
                if (!isTrackEligible(tr, cfg)) continue;
                const int sid = tr.selectionId();
                const float px = clampFloat(tr.courtM.x, 0.f, courtL);
                const float py = clampFloat(tr.courtM.y, 0.f, courtW);
                const float dx = px - bPos.x;
                const float dy = py - bPos.y;
                const float dSq = dx * dx + dy * dy;
                const std::uint8_t tm = teamCode(tr.team);

                bool updated = false;
                for (PlayerObs& existing : framePlayers) {
                    if (existing.sid == sid) {
                        if (existing.estimated && !tr.replayEstimated) {
                            existing.px = px;
                            existing.py = py;
                            existing.distSq = dSq;
                            existing.team = tm;
                            existing.estimated = false;
                        }
                        updated = true;
                        break;
                    }
                }
                if (!updated) {
                    framePlayers.push_back(PlayerObs{sid, tm, px, py, dSq, tr.replayEstimated});
                }
            }
            if (framePlayers.empty()) continue;

            // Opposite-end matched carrier shortcut.
            if (preferSid >= 0) {
                for (const PlayerObs& p : framePlayers) {
                    if (p.sid == preferSid) {
                        if (p.distSq <= preferSidRadiusSq) {
                            const glm::vec2 off = clampOffset(bPos.x - p.px, bPos.y - p.py, cfg.maxCarrierOffsetM);
                            return AnchorCarrier{p.sid, p.team, off.x, off.y};
                        }
                        break;
                    }
                }
            }

            // Find nearest and 2nd-nearest distinct players without sorting.
            std::size_t best1Idx = 0;
            std::size_t best2Idx = 0;
            bool hasBest2 = false;
            for (std::size_t k = 1; k < framePlayers.size(); ++k) {
                const PlayerObs& pk = framePlayers[k];
                const PlayerObs& b1 = framePlayers[best1Idx];
                const bool betterThan1 = (pk.distSq < b1.distSq) ||
                                         (pk.distSq == b1.distSq && pk.sid < b1.sid);
                if (betterThan1) {
                    best2Idx = best1Idx;
                    best1Idx = k;
                    hasBest2 = true;
                } else if (!hasBest2) {
                    best2Idx = k;
                    hasBest2 = true;
                } else {
                    const PlayerObs& b2 = framePlayers[best2Idx];
                    const bool betterThan2 = (pk.distSq < b2.distSq) ||
                                             (pk.distSq == b2.distSq && pk.sid < b2.sid);
                    if (betterThan2) best2Idx = k;
                }
            }

            const PlayerObs& best1 = framePlayers[best1Idx];
            const float d1 = std::sqrt(best1.distSq);
            const float d2 = hasBest2 ? std::sqrt(framePlayers[best2Idx].distSq) : 0.f;
            const std::uint8_t tm1 = best1.team;
            const std::uint8_t tm2 = hasBest2 ? framePlayers[best2Idx].team : 0u;

            const float maxR = strict ? cfg.strictAnchorRadiusM : cfg.anchorRadiusM;
            const float minM = strict ? cfg.strictAnchorMinMarginM : cfg.anchorMinMarginM;
            const bool offBonus = (offT == 1u || offT == 2u) && (tm1 == offT);

            bool ok = false;
            if (d1 <= maxR + ((offBonus && !strict) ? cfg.anchorOffenseBonusRadiusM : 0.f)) {
                if (!hasBest2 || (d2 - d1) >= minM) {
                    ok = true;
                } else if (offBonus && tm2 != offT &&
                           d1 <= (strict ? cfg.strictAnchorOffenseGuardedRadiusM
                                         : cfg.anchorOffenseGuardedRadiusM)) {
                    ok = true;
                } else if (!strict && offBonus && d1 <= cfg.anchorOffenseScreenRadiusM) {
                    ok = true;
                }
            }
            if (ok) {
                const glm::vec2 off = clampOffset(bPos.x - best1.px, bPos.y - best1.py, cfg.maxCarrierOffsetM);
                return AnchorCarrier{best1.sid, tm1, off.x, off.y};
            }

            // Fallback: nearest player is a close defender; 2nd nearest is offensive within tight radius.
            if (!strict && (offT == 1u || offT == 2u) && hasBest2) {
                const PlayerObs& best2 = framePlayers[best2Idx];
                if (tm1 != offT && tm2 == offT &&
                    d2 <= cfg.anchorSecondOffenseRadiusM &&
                    (d2 - d1) <= cfg.anchorSecondOffenseMaxDeltaM) {
                    const glm::vec2 off = clampOffset(bPos.x - best2.px, bPos.y - best2.py, cfg.maxCarrierOffsetM);
                    return AnchorCarrier{best2.sid, tm2, off.x, off.y};
                }
            }
        }
        return std::nullopt;
    };

    auto extractPlayerSeries = [&](int sid, int fStart, int fEnd, PlayerSeries& out) {
        out.fStart  = fStart;
        out.fEnd    = fEnd;
        out.obsFrac = 0.f;
        if (fEnd < fStart || !frameView) {
            out.pos.clear();
            out.valid.clear();
            return;
        }
        const int total = fEnd - fStart + 1;
        out.pos.assign(static_cast<std::size_t>(total), glm::vec2{0.f, 0.f});
        out.valid.assign(static_cast<std::size_t>(total), 0u);

        int obsCount = 0;
        int firstIdx = -1;
        int lastIdx  = -1;
        for (int idx = 0; idx < total; ++idx) {
            glm::vec2 p{0.f, 0.f};
            if (findPlayerInFrame(fStart + idx, sid, p)) {
                out.pos[static_cast<std::size_t>(idx)] = p;
                out.valid[static_cast<std::size_t>(idx)] = 1u;
                ++obsCount;
                if (firstIdx < 0) firstIdx = idx;
                lastIdx = idx;
            }
        }
        if (obsCount == 0) return;

        out.obsFrac = static_cast<float>(obsCount) / static_cast<float>(total);

        // Linearly interpolate internal blinks <= maxInternalBlink frames.
        int prevIdx = firstIdx;
        for (int idx = firstIdx + 1; idx <= lastIdx; ++idx) {
            if (out.valid[static_cast<std::size_t>(idx)] == 0u) continue;
            const int span = idx - prevIdx;
            if (span > 1 && span <= maxInternalBlink + 1) {
                const glm::vec2 p0 = out.pos[static_cast<std::size_t>(prevIdx)];
                const glm::vec2 p1 = out.pos[static_cast<std::size_t>(idx)];
                const float invSpan = 1.f / static_cast<float>(span);
                for (int k = prevIdx + 1; k < idx; ++k) {
                    const float u = static_cast<float>(k - prevIdx) * invSpan;
                    out.pos[static_cast<std::size_t>(k)] = p0 + (p1 - p0) * u;
                    out.valid[static_cast<std::size_t>(k)] = 1u;
                }
            }
            prevIdx = idx;
        }

        // Hold tiny edge blinks <= maxEdgeHold frames to the window boundary.
        if (firstIdx > 0 && firstIdx <= maxEdgeHold) {
            const glm::vec2 pFirst = out.pos[static_cast<std::size_t>(firstIdx)];
            for (int k = 0; k < firstIdx; ++k) {
                out.pos[static_cast<std::size_t>(k)] = pFirst;
                out.valid[static_cast<std::size_t>(k)] = 1u;
            }
        }
        const int tailGap = (total - 1) - lastIdx;
        if (tailGap > 0 && tailGap <= maxEdgeHold) {
            const glm::vec2 pLast = out.pos[static_cast<std::size_t>(lastIdx)];
            for (int k = lastIdx + 1; k < total; ++k) {
                out.pos[static_cast<std::size_t>(k)] = pLast;
                out.valid[static_cast<std::size_t>(k)] = 1u;
            }
        }
    };

    auto checkContinuity = [&](const std::vector<ReplayBall>& candidate, int cnt, int fL, int fR) -> bool {
        if (static_cast<int>(candidate.size()) != cnt || cnt <= 0) return false;
        bool hasPrev = false;
        glm::vec2 prev{0.f, 0.f};
        if (fL >= 0) {
            prev = clampedRawBallPos(fL);
            hasPrev = true;
        }
        for (int k = 0; k < cnt; ++k) {
            const glm::vec2& cur = candidate[static_cast<std::size_t>(k)].courtM;
            if (!std::isfinite(cur.x) || !std::isfinite(cur.y)) return false;
            if (hasPrev && distSqD(cur, prev) > maxStepSq) return false;
            prev = cur;
            hasPrev = true;
        }
        if (fR >= 0 && hasPrev) {
            const glm::vec2 bR = clampedRawBallPos(fR);
            if (distSqD(bR, prev) > maxStepSq) return false;
        }
        return true;
    };

    auto commitCandidate = [&](int gLo, const std::vector<ReplayBall>& candidate) {
        const int cnt = static_cast<int>(candidate.size());
        for (int k = 0; k < cnt; ++k) {
            const int fk = gLo + k;
            const ReplayBall& rb = candidate[static_cast<std::size_t>(k)];
            outResolved[static_cast<std::size_t>(fk)] = rb;
            ++stats.filledTotal;
            if (rb.source == BallSource::CarrierHold) {
                ++stats.filledCarrierHold;
            } else {
                ++stats.filledInterpolated;
            }
        }
    };

    for (const LiveRun& run : runs) {
        int f = run.lo;
        while (f <= run.hi) {
            if (!isTrusted(f) || isDead[static_cast<std::size_t>(f)] != 0u || hasRawSlot(f)) {
                ++f;
                continue;
            }
            const int gLo = f;
            while (f + 1 <= run.hi &&
                   isTrusted(f + 1) &&
                   isDead[static_cast<std::size_t>(f + 1)] == 0u &&
                   !hasRawSlot(f + 1)) {
                ++f;
            }
            const int gHi = f;
            ++f;

            const int cnt = gHi - gLo + 1;
            const int fL = (gLo > run.lo && hasValidRawBall(gLo - 1)) ? (gLo - 1) : -1;
            const int fR = (gHi < run.hi && hasValidRawBall(gHi + 1)) ? (gHi + 1) : -1;

            if (fL < 0 && fR < 0) continue;

            // Case 4: Open-ended ShotStart / ShotEnd one-sided carrier follow
            if (fL < 0 || fR < 0) {
                const int anchorF = (fL < 0) ? fR : fL;
                const std::optional<AnchorCarrier> anc = findAnchorCarrier(anchorF, /*strict=*/true, -1, 0u);
                if (!anc.has_value()) continue;

                const int sid = anc->sid;
                const float ox = anc->ox;
                const float oy = anc->oy;
                glm::vec2 lastXy{0.f, 0.f};
                bool hasLastXy = findPlayerInFrame(anchorF, sid, lastXy);
                glm::vec2 prevPos = clampedRawBallPos(anchorF);
                int missStreak = 0;
                int placed = 0;
                bool stoppedByContinuity = false;

                if (fL < 0) {
                    const int stopF = std::max(gLo, gHi - case4MaxExt + 1);
                    for (int fk = gHi; fk >= stopF; --fk) {
                        if (isDead[static_cast<std::size_t>(fk)] != 0u || !isTrusted(fk)) break;
                        glm::vec2 p{0.f, 0.f};
                        if (findPlayerInFrame(fk, sid, p)) {
                            lastXy = p;
                            hasLastXy = true;
                            missStreak = 0;
                        } else {
                            ++missStreak;
                            if (missStreak > case4MaxBlink || !hasLastXy) break;
                            p = lastXy;
                        }
                        const float u = static_cast<float>(gHi - fk + 1) / static_cast<float>(case4MaxExt);
                        const float fade = std::max(cfg.case4OffsetFadeMin, 1.f - cfg.case4OffsetFadeSlope * u);
                        const glm::vec2 cur{
                            clampFloat(p.x + ox * fade, 0.f, courtL),
                            clampFloat(p.y + oy * fade, 0.f, courtW)
                        };
                        if (distSqD(cur, prevPos) > maxStepSq) {
                            stoppedByContinuity = true;
                            break;
                        }
                        ReplayBall rb;
                        rb.courtM             = cur;
                        rb.interpolated       = true;
                        rb.source             = BallSource::CarrierHold;
                        rb.carrierSelectionId = sid;
                        outResolved[static_cast<std::size_t>(fk)] = rb;
                        prevPos = cur;
                        ++placed;
                    }
                } else {
                    const int stopF = std::min(gHi, gLo + case4MaxExt - 1);
                    for (int fk = gLo; fk <= stopF; ++fk) {
                        if (isDead[static_cast<std::size_t>(fk)] != 0u || !isTrusted(fk)) break;
                        glm::vec2 p{0.f, 0.f};
                        if (findPlayerInFrame(fk, sid, p)) {
                            lastXy = p;
                            hasLastXy = true;
                            missStreak = 0;
                        } else {
                            ++missStreak;
                            if (missStreak > case4MaxBlink || !hasLastXy) break;
                            p = lastXy;
                        }
                        const float u = static_cast<float>(fk - gLo + 1) / static_cast<float>(case4MaxExt);
                        const float fade = std::max(cfg.case4OffsetFadeMin, 1.f - cfg.case4OffsetFadeSlope * u);
                        const glm::vec2 cur{
                            clampFloat(p.x + ox * fade, 0.f, courtL),
                            clampFloat(p.y + oy * fade, 0.f, courtW)
                        };
                        if (distSqD(cur, prevPos) > maxStepSq) {
                            stoppedByContinuity = true;
                            break;
                        }
                        ReplayBall rb;
                        rb.courtM             = cur;
                        rb.interpolated       = true;
                        rb.source             = BallSource::CarrierHold;
                        rb.carrierSelectionId = sid;
                        outResolved[static_cast<std::size_t>(fk)] = rb;
                        prevPos = cur;
                        ++placed;
                    }
                }

                if (placed > 0) {
                    ++stats.case4BoundaryGaps;
                    stats.case4Frames += placed;
                    stats.filledTotal += placed;
                    stats.filledCarrierHold += placed;
                } else if (stoppedByContinuity) {
                    ++stats.rejectedContinuityGaps;
                }
                continue;
            }

            // Two-sided bounded gap: fL >= 0 && fR >= 0
            const int    spanF  = fR - fL;
            const double spanDt = static_cast<double>(spanF) / fps;
            const double gapDt  = static_cast<double>(cnt) / fps;
            if (gapDt > maxAnyTwoSidedGapSec) continue;

            const glm::vec2 bL = clampedRawBallPos(fL);
            const glm::vec2 bR = clampedRawBallPos(fR);
            const double chordSq = distSqD(bL, bR);
            const double chordLimit = std::min(
                static_cast<double>(cfg.chordMaxDistM),
                static_cast<double>(cfg.chordSlackM) + static_cast<double>(cfg.chordMaxSpeedMps) * spanDt);
            const bool plausibleChord = (chordLimit >= 0.0) && (chordSq <= chordLimit * chordLimit);

            std::optional<AnchorCarrier> ancL = findAnchorCarrier(fL, /*strict=*/false, -1, 0u);
            std::optional<AnchorCarrier> ancR = findAnchorCarrier(
                fR, /*strict=*/false, ancL.has_value() ? ancL->sid : -1, 0u);
            if (!ancL.has_value() && ancR.has_value()) {
                ancL = findAnchorCarrier(fL, /*strict=*/false, ancR->sid, 0u);
            }
            const int sidL = ancL.has_value() ? ancL->sid : -1;
            const int sidR = ancR.has_value() ? ancR->sid : -1;

            bool hadContinuityReject = false;

            // Case 1: Same-carrier occlusion hold (by selectionId(), up to 3.20 s)
            if (sidL >= 0 && sidL == sidR && gapDt <= static_cast<double>(cfg.case1MaxGapSec)) {
                extractPlayerSeries(sidL, fL, fR, seriesL);
                if (seriesL.obsFrac >= cfg.case1MinObsFrac && seriesL.hasRange(gLo, gHi)) {
                    const glm::vec2 pL = seriesL.has(fL) ? seriesL.at(fL) : seriesL.at(gLo);
                    const glm::vec2 pR = seriesL.has(fR) ? seriesL.at(fR) : seriesL.at(gHi);
                    const float oxL = bL.x - pL.x;
                    const float oyL = bL.y - pL.y;
                    const float oxR = bR.x - pR.x;
                    const float oyR = bR.y - pR.y;
                    const BallSource src = (gapDt <= static_cast<double>(cfg.case1InterpolatedMaxSec))
                                               ? BallSource::Interpolated
                                               : BallSource::CarrierHold;
                    const int cSid = (src == BallSource::CarrierHold) ? sidL : -1;

                    cand.resize(static_cast<std::size_t>(cnt));
                    const float invSpan = 1.f / static_cast<float>(spanF);
                    for (int k = 0; k < cnt; ++k) {
                        const int fk = gLo + k;
                        const float u = static_cast<float>(fk - fL) * invSpan;
                        const glm::vec2& p = seriesL.at(fk);
                        ReplayBall rb;
                        rb.courtM = {
                            clampFloat(p.x + (1.f - u) * oxL + u * oxR, 0.f, courtL),
                            clampFloat(p.y + (1.f - u) * oyL + u * oyR, 0.f, courtW)
                        };
                        rb.interpolated       = true;
                        rb.source             = src;
                        rb.carrierSelectionId = cSid;
                        cand[static_cast<std::size_t>(k)] = rb;
                    }
                    if (checkContinuity(cand, cnt, fL, fR)) {
                        commitCandidate(gLo, cand);
                        ++stats.case1SameCarrierGaps;
                        stats.case1Frames += cnt;
                        continue;
                    }
                    hadContinuityReject = true;
                }
            }

            // Case 2: Short gap (<= 1.25 s) -- 3-phase Pass/Handoff OR Smooth Flight
            if (gapDt <= static_cast<double>(cfg.case2MaxGapSec) && plausibleChord) {
                const int minPassFrames = std::max(2, cfg.case2PassMinFrames);
                if (sidL >= 0 && sidR >= 0 && sidL != sidR && cnt >= minPassFrames) {
                    extractPlayerSeries(sidL, fL, gHi, seriesL);
                    extractPlayerSeries(sidR, gLo, fR, seriesR);
                    const int fT1 = std::clamp(
                        gLo + static_cast<int>(std::lround(static_cast<double>(cfg.case2PassHoldStartFrac) *
                                                           static_cast<double>(cnt - 1))),
                        gLo, gHi);
                    const int fT2 = std::clamp(
                        gLo + static_cast<int>(std::lround(static_cast<double>(cfg.case2PassHoldEndFrac) *
                                                           static_cast<double>(cnt - 1))),
                        fT1, gHi);
                    const bool haveL = (seriesL.obsFrac >= cfg.case2PassMinObsFrac) &&
                                       seriesL.has(fL) && seriesL.hasRange(gLo, fT1);
                    const bool haveR = (seriesR.obsFrac >= cfg.case2PassMinObsFrac) &&
                                       seriesR.has(fR) && seriesR.hasRange(fT2, gHi);
                    if (haveL && haveR) {
                        const glm::vec2 offL = bL - seriesL.at(fL);
                        const glm::vec2 offR = bR - seriesR.at(fR);
                        const glm::vec2 p1 = seriesL.at(fT1) + offL;
                        const glm::vec2 p2 = seriesR.at(fT2) + offR;
                        const float invMid = 1.f / static_cast<float>(std::max(1, fT2 - fT1));

                        cand.resize(static_cast<std::size_t>(cnt));
                        for (int k = 0; k < cnt; ++k) {
                            const int fk = gLo + k;
                            glm::vec2 pt{0.f, 0.f};
                            if (fk <= fT1) {
                                pt = seriesL.at(fk) + offL;
                            } else if (fk >= fT2) {
                                pt = seriesR.at(fk) + offR;
                            } else {
                                const float s = smoothstepF(static_cast<float>(fk - fT1) * invMid);
                                pt = p1 + (p2 - p1) * s;
                            }
                            ReplayBall rb;
                            rb.courtM = {
                                clampFloat(pt.x, 0.f, courtL),
                                clampFloat(pt.y, 0.f, courtW)
                            };
                            rb.interpolated       = true;
                            rb.source             = BallSource::Interpolated;
                            rb.carrierSelectionId = -1;
                            cand[static_cast<std::size_t>(k)] = rb;
                        }
                        if (checkContinuity(cand, cnt, fL, fR)) {
                            commitCandidate(gLo, cand);
                            ++stats.case2ShortPassGaps;
                            stats.case2ShortPassFrames += cnt;
                            continue;
                        }
                        hadContinuityReject = true;
                    }
                }

                // Fallback smoothstep flight bridge for plausible <= 1.25 s gaps.
                cand.resize(static_cast<std::size_t>(cnt));
                const float invSpan = 1.f / static_cast<float>(spanF);
                for (int k = 0; k < cnt; ++k) {
                    const int fk = gLo + k;
                    const float s = smoothstepF(static_cast<float>(fk - fL) * invSpan);
                    const glm::vec2 pt = bL + (bR - bL) * s;
                    ReplayBall rb;
                    rb.courtM = {
                        clampFloat(pt.x, 0.f, courtL),
                        clampFloat(pt.y, 0.f, courtW)
                    };
                    rb.interpolated       = true;
                    rb.source             = BallSource::Interpolated;
                    rb.carrierSelectionId = -1;
                    cand[static_cast<std::size_t>(k)] = rb;
                }
                if (checkContinuity(cand, cnt, fL, fR)) {
                    commitCandidate(gLo, cand);
                    ++stats.case2ShortFlightGaps;
                    stats.case2ShortFlightFrames += cnt;
                    continue;
                }
                hadContinuityReject = true;
            }

            // Case 3: Mid-length same-offense transfer (1.25 s < gapDt <= 2.50 s)
            const std::uint8_t offMid = segOff[static_cast<std::size_t>(gLo + (gHi - gLo) / 2)];
            if (gapDt > static_cast<double>(cfg.case2MaxGapSec) &&
                gapDt <= static_cast<double>(cfg.case3MaxGapSec) &&
                plausibleChord &&
                sidL >= 0 && sidR >= 0 && sidL != sidR &&
                (offMid == 1u || offMid == 2u) &&
                ancL->team == offMid && ancR->team == offMid) {
                const int fM1 = std::clamp(
                    gLo + static_cast<int>(std::lround(static_cast<double>(cfg.case3HoldStartFrac) *
                                                       static_cast<double>(cnt - 1))),
                    gLo, gHi);
                const int fM2 = std::clamp(
                    gLo + static_cast<int>(std::lround(static_cast<double>(cfg.case3HoldEndFrac) *
                                                       static_cast<double>(cnt - 1))),
                    fM1, gHi);
                extractPlayerSeries(sidL, fL, fM1, seriesL);
                extractPlayerSeries(sidR, fM2, fR, seriesR);
                const bool haveL = (seriesL.obsFrac >= cfg.case3MinObsFrac) &&
                                   seriesL.has(fL) && seriesL.hasRange(gLo, fM1);
                const bool haveR = (seriesR.obsFrac >= cfg.case3MinObsFrac) &&
                                   seriesR.has(fR) && seriesR.hasRange(fM2, gHi);
                if (haveL && haveR) {
                    const glm::vec2 offL = bL - seriesL.at(fL);
                    const glm::vec2 offR = bR - seriesR.at(fR);
                    const glm::vec2 p1 = seriesL.at(fM1) + offL;
                    const glm::vec2 p2 = seriesR.at(fM2) + offR;
                    const double passDistSq = distSqD(p1, p2);
                    const double passDt = static_cast<double>(std::max(1, fM2 - fM1)) / fps;
                    const double passDistLimit = std::min(
                        static_cast<double>(cfg.case3MaxPassDistM),
                        static_cast<double>(cfg.case3MaxPassSpeedMps) * passDt);
                    if (passDistLimit >= 0.0 && passDistSq <= passDistLimit * passDistLimit) {
                        const float invMid = 1.f / static_cast<float>(std::max(1, fM2 - fM1));
                        cand.resize(static_cast<std::size_t>(cnt));
                        for (int k = 0; k < cnt; ++k) {
                            const int fk = gLo + k;
                            glm::vec2 pt{0.f, 0.f};
                            BallSource src = BallSource::Interpolated;
                            int cSid = -1;
                            if (fk <= fM1) {
                                pt = seriesL.at(fk) + offL;
                                src = BallSource::CarrierHold;
                                cSid = sidL;
                            } else if (fk >= fM2) {
                                pt = seriesR.at(fk) + offR;
                                src = BallSource::CarrierHold;
                                cSid = sidR;
                            } else {
                                const float s = smoothstepF(static_cast<float>(fk - fM1) * invMid);
                                pt = p1 + (p2 - p1) * s;
                                src = BallSource::Interpolated;
                                cSid = -1;
                            }
                            ReplayBall rb;
                            rb.courtM = {
                                clampFloat(pt.x, 0.f, courtL),
                                clampFloat(pt.y, 0.f, courtW)
                            };
                            rb.interpolated       = true;
                            rb.source             = src;
                            rb.carrierSelectionId = cSid;
                            cand[static_cast<std::size_t>(k)] = rb;
                        }
                        if (checkContinuity(cand, cnt, fL, fR)) {
                            commitCandidate(gLo, cand);
                            ++stats.case3MidTransferGaps;
                            stats.case3Frames += cnt;
                            continue;
                        }
                        hadContinuityReject = true;
                    }
                }
            }

            if (hadContinuityReject) {
                ++stats.rejectedContinuityGaps;
            }
        }
    }

    stats.resolvedLiveBallFrames = stats.rawLiveBallFrames + stats.filledTotal;
    const auto tEnd = std::chrono::steady_clock::now();
    stats.elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    return stats;
}

} // namespace bv
