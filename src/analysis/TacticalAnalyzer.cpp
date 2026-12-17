#include "TacticalAnalyzer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace bv {
namespace {

constexpr float kLostGraceSec           = 0.5f;
constexpr float kDefaultFrontFracLeft   = 0.55f;
constexpr float kDefaultFrontFracRight  = 0.45f;
constexpr float kMidcourtLowFrac        = 0.48f;
constexpr float kMidcourtHighFrac       = 0.52f;
constexpr float kDirLockLeftXFrac       = 0.42f;
constexpr float kDirLockRightXFrac      = 0.58f;
constexpr float kDirLockBallLeftXFrac   = 0.38f;
constexpr float kDirLockBallRightXFrac  = 0.62f;
constexpr float kCourtHoopLeftXFrac     = 0.46f;
constexpr float kCourtHoopRightXFrac    = 0.54f;
constexpr float kCourtPosNormFrac       = 0.35f;
constexpr float kDeadBallHalfLowFrac    = 0.45f;
constexpr float kDeadBallHalfHighFrac   = 0.55f;
constexpr float kHalfMajorityFrac       = 0.60f;
constexpr double kBallDistNormDenomM    = 2.2;
constexpr double kBallDistMinWeight     = 0.25;
constexpr double kBallMarginNormDenomM  = 0.85;
constexpr double kBallSingleTeamMarginM = 1.5;
constexpr double kHoopEvidenceNormM     = 2.5;
constexpr double kFlowBallWeight        = 0.55;
constexpr double kFlowPlayerWeight      = 0.45;
constexpr double kActivePosWeight       = 0.5;
constexpr float  kSecondChancePreOutPad = 0.8f;
constexpr float  kSecondChanceRimPad    = 0.5f;
constexpr float  kSecondChanceResetPad  = 0.5f;
constexpr float  kSecondChanceRimGapSec = 0.50f;
constexpr float  kSecondChanceConfirmSec = 0.25f;

inline bool isFinitePt(const glm::vec2& p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

inline float distSq2D(const glm::vec2& a, const glm::vec2& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}

inline float dist2D(const glm::vec2& a, const glm::vec2& b) {
    return std::sqrt(distSq2D(a, b));
}

inline double clampDouble(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

// Track eligible for spatial summaries and matchup display.
inline bool isReplayActiveTrack(const Track& tr) {
    if (tr.team == Team::Unknown) return false;
    if (!isFinitePt(tr.courtM)) return false;
    if (tr.replayEstimated) return true;
    if (!tr.onCourt) return false;
    if (!tr.visible && tr.lostSec > kLostGraceSec) return false;
    return true;
}

// Track eligible for pairwise observation (allows occluded/recovered points, which are flagged estimated).
inline bool isPairwiseTrack(const Track& tr) {
    if (!isFinitePt(tr.courtM)) return false;
    return tr.onCourt || tr.replayEstimated || tr.recoveredFoot;
}

inline bool isEstimatedTrack(const Track& tr) {
    return tr.replayEstimated || tr.recoveredFoot || tr.occluded;
}

std::string defaultTrackLabel(const Track& tr) {
    if (!tr.jerseyNumber.empty()) return "#" + tr.jerseyNumber;
    if (tr.playerIndex >= 0) return "#" + std::to_string(tr.playerIndex);
    return "ID " + std::to_string(tr.id);
}

float medianInPlace(std::vector<float>& vals) {
    if (vals.empty()) return -1.f;
    const std::size_t n = vals.size();
    const std::size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    const float hi = vals[mid];
    if ((n & 1u) != 0u) return hi;
    const float lo = *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5f * (lo + hi);
}

// Read frontcourt-filtered player counts and hoop distances for a given half (0 = left, 1 = right).
// Falls back to full-court countA/B and hoopDist* ONLY when all four frontCount* fields are zero
// (supporting legacy hand-constructed FrameSummary fixtures such as T-09).
inline bool effectiveFrontHoop(const FrameSummary& s, int half,
                               int& outCntA, int& outCntB,
                               float& outDistA, float& outDistB) {
    if (half == 0) {
        if (s.frontCountLeftA > 0 || s.frontCountLeftB > 0) {
            outCntA  = s.frontCountLeftA;
            outCntB  = s.frontCountLeftB;
            outDistA = s.frontHoopLeftA;
            outDistB = s.frontHoopLeftB;
            return true;
        }
        if (s.frontCountRightA == 0 && s.frontCountRightB == 0) {
            outCntA  = s.countA;
            outCntB  = s.countB;
            outDistA = s.hoopDistLeftA;
            outDistB = s.hoopDistLeftB;
            return true;
        }
        outCntA = 0;
        outCntB = 0;
        outDistA = 0.f;
        outDistB = 0.f;
        return false;
    }
    if (half == 1) {
        if (s.frontCountRightA > 0 || s.frontCountRightB > 0) {
            outCntA  = s.frontCountRightA;
            outCntB  = s.frontCountRightB;
            outDistA = s.frontHoopRightA;
            outDistB = s.frontHoopRightB;
            return true;
        }
        if (s.frontCountLeftA == 0 && s.frontCountLeftB == 0) {
            outCntA  = s.countA;
            outCntB  = s.countB;
            outDistA = s.hoopDistRightA;
            outDistB = s.hoopDistRightB;
            return true;
        }
        outCntA = 0;
        outCntB = 0;
        outDistA = 0.f;
        outDistB = 0.f;
        return false;
    }
    return false;
}

inline double summaryPlayerCentroidX(const FrameSummary& s) {
    const int tot = s.countA + s.countB;
    if (tot <= 0) return std::numeric_limits<double>::quiet_NaN();
    return (static_cast<double>(s.meanXA) * static_cast<double>(s.countA) +
            static_cast<double>(s.meanXB) * static_cast<double>(s.countB)) /
           static_cast<double>(tot);
}

inline double summaryPlayerCentroidY(const FrameSummary& s) {
    const int tot = s.countA + s.countB;
    if (tot <= 0) return std::numeric_limits<double>::quiet_NaN();
    return (static_cast<double>(s.meanYA) * static_cast<double>(s.countA) +
            static_cast<double>(s.meanYB) * static_cast<double>(s.countB)) /
           static_cast<double>(tot);
}

struct HalfDirLock {
    Team  leftAttack  = Team::Unknown;
    Team  rightAttack = Team::Unknown;
    float confidence  = 0.f;

    bool locked() const {
        return (leftAttack == Team::A && rightAttack == Team::B) ||
               (leftAttack == Team::B && rightAttack == Team::A);
    }
};

struct DirSpan {
    std::size_t lo = 0; // Inclusive index into summaries
    std::size_t hi = 0; // Exclusive index into summaries
    HalfDirLock lock{};
};

struct DirVotes {
    double lA = 0.0;
    double lB = 0.0;
    double rA = 0.0;
    double rB = 0.0;
};

inline void accumulateDirVote(const FrameSummary& s, float courtLength,
                              const TacticalConfig& cfg, DirVotes& v) {
    if (!s.calibTrusted) return;
    const double px = summaryPlayerCentroidX(s);
    if (std::isfinite(px)) {
        if (px < static_cast<double>(kDirLockLeftXFrac * courtLength)) {
            int fcA = 0, fcB = 0;
            float fdA = 0.f, fdB = 0.f;
            if (effectiveFrontHoop(s, 0, fcA, fcB, fdA, fdB) && fcA >= 2 && fcB >= 2) {
                if (fdA > fdB + cfg.directionLockHoopMarginM) v.lA += 1.0;
                else if (fdB > fdA + cfg.directionLockHoopMarginM) v.lB += 1.0;
            }
        } else if (px > static_cast<double>(kDirLockRightXFrac * courtLength)) {
            int fcA = 0, fcB = 0;
            float fdA = 0.f, fdB = 0.f;
            if (effectiveFrontHoop(s, 1, fcA, fcB, fdA, fdB) && fcA >= 2 && fcB >= 2) {
                if (fdA > fdB + cfg.directionLockHoopMarginM) v.rA += 1.0;
                else if (fdB > fdA + cfg.directionLockHoopMarginM) v.rB += 1.0;
            }
        }
    }

    if (s.hasBall && !s.ballInterpolated &&
        s.ballDistA >= 0.f && s.ballDistB >= 0.f &&
        std::isfinite(s.ballX) && std::isfinite(s.ballDistA) && std::isfinite(s.ballDistB)) {
        const float minD  = std::min(s.ballDistA, s.ballDistB);
        const float diffD = std::fabs(s.ballDistA - s.ballDistB);
        if (minD <= cfg.directionLockBallMaxM && diffD >= cfg.directionLockBallMarginM) {
            const double w = static_cast<double>(cfg.directionLockBallWeight);
            if (s.ballX < kDirLockBallLeftXFrac * courtLength) {
                if (s.ballDistA < s.ballDistB) v.lA += w;
                else                           v.lB += w;
            } else if (s.ballX > kDirLockBallRightXFrac * courtLength) {
                if (s.ballDistA < s.ballDistB) v.rA += w;
                else                           v.rB += w;
            }
        }
    }
}

HalfDirLock resolveDirLock(const DirVotes& v, const TacticalConfig& cfg) {
    HalfDirLock out;
    const double lTot = v.lA + v.lB;
    const double rTot = v.rA + v.rB;
    const double minVotes = static_cast<double>(cfg.directionLockMinVotes);

    // Anti-symmetry guard: if both halves strongly vote for the same attacking team
    // (e.g. synthetic fixtures like T-09 or single-team highlight reels), fall back to unlocked Mode B.
    if (lTot >= minVotes && rTot >= minVotes) {
        const Team lPref = (v.lA > v.lB) ? Team::A : Team::B;
        const Team rPref = (v.rA > v.rB) ? Team::A : Team::B;
        const double lSideConf = std::max(v.lA, v.lB) / lTot;
        const double rSideConf = std::max(v.rA, v.rB) / rTot;
        if (lPref == rPref && std::min(lSideConf, rSideConf) > static_cast<double>(cfg.directionAntiSymGuardConf)) {
            return out;
        }
    }

    const double scoreLaRb = v.lA + v.rB;
    const double scoreLbRa = v.lB + v.rA;
    const double tot = scoreLaRb + scoreLbRa;
    if (tot < minVotes) return out;

    const float conf = static_cast<float>(std::max(scoreLaRb, scoreLbRa) / tot);
    out.confidence = conf;
    if (conf < cfg.directionLockMinConf) return out;

    if (scoreLaRb >= scoreLbRa) {
        out.leftAttack  = Team::A;
        out.rightAttack = Team::B;
    } else {
        out.leftAttack  = Team::B;
        out.rightAttack = Team::A;
    }
    return out;
}

HalfDirLock inferHalfDirOverRange(const std::vector<FrameSummary>& summaries,
                                  std::size_t lo, std::size_t hi,
                                  float courtLength, const TacticalConfig& cfg) {
    DirVotes v;
    const std::size_t endIdx = std::min(hi, summaries.size());
    for (std::size_t i = lo; i < endIdx; ++i) {
        accumulateDirVote(summaries[i], courtLength, cfg, v);
    }
    return resolveDirLock(v, cfg);
}

void computeDirSpans(const std::vector<FrameSummary>& summaries,
                     float safeFps,
                     float courtLength,
                     const TacticalConfig& cfg,
                     const SegmentBuildOptions& options,
                     std::vector<DirSpan>& outSpans,
                     std::size_t& outSwapSplitIdx) {
    outSpans.clear();
    outSwapSplitIdx = 0u;
    const std::size_t n = summaries.size();
    if (n == 0u || !(std::isfinite(courtLength) && courtLength > 0.f)) return;

    if (!options.enableDirectionLock) {
        outSpans.push_back({0u, n, HalfDirLock{}});
        return;
    }

    std::size_t q3Idx = n;
    if (options.q3StartFrame > 0) {
        for (std::size_t i = 0; i < n; ++i) {
            if (summaries[i].frameIndex >= options.q3StartFrame) {
                q3Idx = i;
                break;
            }
        }
    }

    if (q3Idx > 0u && q3Idx < n) {
        outSpans.push_back({0u, q3Idx, inferHalfDirOverRange(summaries, 0u, q3Idx, courtLength, cfg)});
        outSpans.push_back({q3Idx, n, inferHalfDirOverRange(summaries, q3Idx, n, courtLength, cfg)});
        outSwapSplitIdx = q3Idx;
        return;
    }

    const double clipDurSec = static_cast<double>(n) / static_cast<double>(safeFps);
    bool usedAutoSwap = false;
    if (options.q3StartFrame <= 0 && clipDurSec >= static_cast<double>(cfg.autoSwapMinClipSec)) {
        // O(N) prefix-sum scan for maximum opposite-polarity halftime swap point.
        std::vector<double> pLA(n + 1u, 0.0), pLB(n + 1u, 0.0), pRA(n + 1u, 0.0), pRB(n + 1u, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            DirVotes dv;
            accumulateDirVote(summaries[i], courtLength, cfg, dv);
            pLA[i + 1u] = pLA[i] + dv.lA;
            pLB[i + 1u] = pLB[i] + dv.lB;
            pRA[i + 1u] = pRA[i] + dv.rA;
            pRB[i + 1u] = pRB[i] + dv.rB;
        }
        const std::size_t scanLo = n / 4u;
        const std::size_t scanHi = (3u * n) / 4u;
        double bestContrast = -1.0;
        std::size_t bestK = 0u;
        for (std::size_t k = scanLo; k <= scanHi; ++k) {
            const double s1First  = pLA[k] + pRB[k];
            const double s2First  = pLB[k] + pRA[k];
            const double s1Second = (pLA[n] - pLA[k]) + (pRB[n] - pRB[k]);
            const double s2Second = (pLB[n] - pLB[k]) + (pRA[n] - pRA[k]);
            const double cA = (s1First - s2First) + (s2Second - s1Second);
            const double cB = (s2First - s1First) + (s1Second - s2Second);
            const double contrast = std::max(cA, cB);
            if (contrast > bestContrast) {
                bestContrast = contrast;
                bestK = k;
            }
        }
        if (bestK > 0u && bestK < n) {
            const DirVotes v1{pLA[bestK], pLB[bestK], pRA[bestK], pRB[bestK]};
            const DirVotes v2{pLA[n] - pLA[bestK], pLB[n] - pLB[bestK],
                              pRA[n] - pRA[bestK], pRB[n] - pRB[bestK]};
            const HalfDirLock h1 = resolveDirLock(v1, cfg);
            const HalfDirLock h2 = resolveDirLock(v2, cfg);
            if (h1.locked() && h2.locked() &&
                h1.leftAttack != h2.leftAttack &&
                h1.confidence >= cfg.autoSwapMinHalfConf &&
                h2.confidence >= cfg.autoSwapMinHalfConf) {
                outSpans.push_back({0u, bestK, h1});
                outSpans.push_back({bestK, n, h2});
                outSwapSplitIdx = bestK;
                usedAutoSwap = true;
            }
        }
    }
    if (!usedAutoSwap) {
        outSpans.push_back({0u, n, inferHalfDirOverRange(summaries, 0u, n, courtLength, cfg)});
    }
}

std::vector<DirectionSpan> toPublicDirectionSpans(const std::vector<FrameSummary>& summaries,
                                                  const std::vector<DirSpan>& dirSpans) {
    std::vector<DirectionSpan> out;
    out.reserve(dirSpans.size());
    for (const DirSpan& ds : dirSpans) {
        if (ds.lo >= ds.hi || ds.hi > summaries.size()) continue;
        DirectionSpan pub;
        pub.startFrame            = summaries[ds.lo].frameIndex;
        pub.endFrame              = summaries[ds.hi - 1u].frameIndex;
        pub.locked                = ds.lock.locked();
        pub.teamAAttacksPositiveX = ds.lock.locked() ? (ds.lock.rightAttack == Team::A) : true;
        pub.confidence            = ds.lock.confidence;
        out.push_back(pub);
    }
    return out;
}

// NaN-aware 1D box smoothing over [k - rad, k + rad] in O(m) using reusable prefix arrays.
void smoothNan1D(const std::vector<double>& src, int rad,
                 std::vector<double>& prefSum, std::vector<int>& prefCnt,
                 std::vector<double>& dst) {
    const std::size_t m = src.size();
    prefSum.assign(m + 1u, 0.0);
    prefCnt.assign(m + 1u, 0);
    for (std::size_t k = 0; k < m; ++k) {
        const bool ok = std::isfinite(src[k]);
        prefSum[k + 1u] = prefSum[k] + (ok ? src[k] : 0.0);
        prefCnt[k + 1u] = prefCnt[k] + (ok ? 1 : 0);
    }
    dst.resize(m);
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const int im = static_cast<int>(m);
    for (int k = 0; k < im; ++k) {
        const std::size_t a = static_cast<std::size_t>(std::max(0, k - rad));
        const std::size_t b = static_cast<std::size_t>(std::min(im - 1, k + rad)) + 1u;
        const int cnt = prefCnt[b] - prefCnt[a];
        dst[static_cast<std::size_t>(k)] = (cnt > 0)
                                               ? ((prefSum[b] - prefSum[a]) / static_cast<double>(cnt))
                                               : kNaN;
    }
}

// Bridge brief false gaps <= bridgeFrames and retain contiguous true spans >= minFrames.
void buildSustainedMask(const std::vector<std::uint8_t>& raw,
                        int minFrames, int bridgeFrames,
                        std::vector<std::uint8_t>& out) {
    const std::size_t m = raw.size();
    out.assign(m, 0u);
    struct SpanIdx { std::size_t a, b; };
    std::vector<SpanIdx> spans;
    std::size_t i = 0;
    while (i < m) {
        if (!raw[i]) { ++i; continue; }
        std::size_t j = i;
        while (j + 1u < m && raw[j + 1u]) ++j;
        if (!spans.empty() && static_cast<int>(i - spans.back().b - 1u) <= bridgeFrames) {
            spans.back().b = j;
        } else {
            spans.push_back({i, j});
        }
        i = j + 1u;
    }
    for (const SpanIdx& sp : spans) {
        if (static_cast<int>(sp.b - sp.a + 1u) >= minFrames) {
            for (std::size_t k = sp.a; k <= sp.b; ++k) out[k] = 1u;
        }
    }
}

// Exact O(N) 2-state Viterbi decoder.
// State 0 rewards +eScore[t], State 1 rewards -eScore[t]; switching pays basePen (* rimScale inside rimNear).
void decodeViterbi2State(const std::vector<double>& eScore,
                         const std::vector<std::uint8_t>& rimNear,
                         double basePen, double rimPenaltyScale,
                         std::vector<std::uint8_t>& back,
                         std::vector<std::uint8_t>& states) {
    const std::size_t n = eScore.size();
    states.assign(n, 0u);
    if (n == 0u) return;

    back.assign(n * 2u, 0u);
    double dp0 = eScore[0];
    double dp1 = -eScore[0];
    back[0] = 0u;
    back[1] = 1u;

    for (std::size_t t = 1u; t < n; ++t) {
        const double pen = basePen * (rimNear[t] ? rimPenaltyScale : 1.0);
        const double ev  = eScore[t];
        double next0 = 0.0;
        double next1 = 0.0;
        if (dp0 >= dp1 - pen) {
            next0 = dp0 + ev;
            back[t * 2u + 0u] = 0u;
        } else {
            next0 = dp1 - pen + ev;
            back[t * 2u + 0u] = 1u;
        }
        if (dp1 >= dp0 - pen) {
            next1 = dp1 - ev;
            back[t * 2u + 1u] = 1u;
        } else {
            next1 = dp0 - pen - ev;
            back[t * 2u + 1u] = 0u;
        }
        dp0 = next0;
        dp1 = next1;
    }

    states[n - 1u] = (dp0 >= dp1) ? 0u : 1u;
    for (std::size_t t = n - 1u; t > 0u; --t) {
        states[t - 1u] = back[t * 2u + static_cast<std::size_t>(states[t])];
    }
}

struct StateRun {
    std::size_t r0 = 0; // Relative start index (inclusive)
    std::size_t r1 = 0; // Relative end index (inclusive)
    int         st = 0;
};

// Collapse intra-run state glitches shorter than minDwellFrames and merge identical neighbors.
void extractAndCleanStateRuns(const std::vector<std::uint8_t>& states, int minDwellFrames,
                              std::vector<StateRun>& outRuns) {
    outRuns.clear();
    const std::size_t n = states.size();
    std::size_t i = 0;
    while (i < n) {
        const int st = static_cast<int>(states[i]);
        std::size_t j = i;
        while (j + 1u < n && static_cast<int>(states[j + 1u]) == st) ++j;
        outRuns.push_back({i, j, st});
        i = j + 1u;
    }

    bool changed = true;
    while (changed && outRuns.size() > 1u) {
        changed = false;
        for (std::size_t idx = 0; idx < outRuns.size(); ++idx) {
            const StateRun& r = outRuns[idx];
            if (static_cast<int>(r.r1 - r.r0 + 1u) < minDwellFrames) {
                if (idx > 0u) {
                    outRuns[idx - 1u].r1 = r.r1;
                    outRuns.erase(outRuns.begin() + static_cast<std::ptrdiff_t>(idx));
                } else {
                    outRuns[1u].r0 = r.r0;
                    outRuns.erase(outRuns.begin());
                }
                std::size_t km = 1u;
                while (km < outRuns.size()) {
                    if (outRuns[km].st == outRuns[km - 1u].st) {
                        outRuns[km - 1u].r1 = outRuns[km].r1;
                        outRuns.erase(outRuns.begin() + static_cast<std::ptrdiff_t>(km));
                    } else {
                        ++km;
                    }
                }
                changed = true;
                break;
            }
        }
    }
}

// O(N) forward/backward morphological dilation of rimCue by +-dilRadius frames.
void dilateMask1D(const std::vector<std::uint8_t>& src, int dilRadius,
                  std::vector<std::uint8_t>& dst) {
    const std::size_t n = src.size();
    dst.assign(n, 0u);
    if (n == 0u || dilRadius < 0) return;

    int distSince = dilRadius + 1;
    for (std::size_t i = 0; i < n; ++i) {
        if (src[i]) distSince = 0;
        else if (distSince <= dilRadius) ++distSince;
        if (distSince <= dilRadius) dst[i] = 1u;
    }
    distSince = dilRadius + 1;
    for (std::size_t i = n; i > 0u; --i) {
        const std::size_t idx = i - 1u;
        if (src[idx]) distSince = 0;
        else if (distSince <= dilRadius) ++distSince;
        if (distSince <= dilRadius) dst[idx] = 1u;
    }
}

inline float logisticConfidence(double meanEv) {
    const double clamped = clampDouble(meanEv, -20.0, 20.0);
    return static_cast<float>(1.0 / (1.0 + std::exp(-clamped)));
}

// Phase 2 (Stage 4.5): inside a single same-team half-court Possession lasting >= secondChanceMinTotalSec,
// split on a verified target-rim shot contact followed by rebound/perimeter reset into Possession + SecondChance.
void emitWithSecondChanceSplit(const std::vector<FrameSummary>& summaries,
                               std::size_t segLo, std::size_t segHi,
                               Team offenseTeam, int attackHalf,
                               SegmentKind baseKind, float confidence,
                               float safeFps, const CourtSpec& spec,
                               const TacticalConfig& cfg, bool enableSecondChance,
                               std::vector<TacticalSegment>& out) {
    auto pushPiece = [&](std::size_t lo, std::size_t hi, SegmentKind kind) {
        TacticalSegment seg;
        seg.index       = static_cast<int>(out.size());
        seg.startFrame  = summaries[lo].frameIndex;
        seg.endFrame    = summaries[hi].frameIndex;
        seg.startSec    = summaries[lo].timeSec;
        seg.endSec      = summaries[hi].timeSec;
        seg.offenseTeam = offenseTeam;
        seg.attackHalf  = attackHalf;
        seg.calibrated  = true;
        seg.kind        = kind;
        seg.confidence  = std::max(0.f, std::min(1.f, confidence));
        out.push_back(seg);
    };

    const bool eligible = enableSecondChance &&
                          baseKind == SegmentKind::Possession &&
                          (offenseTeam == Team::A || offenseTeam == Team::B) &&
                          (attackHalf == 0 || attackHalf == 1) &&
                          spec.length > 0.f && spec.width > 0.f;
    if (!eligible) {
        pushPiece(segLo, segHi, baseKind);
        return;
    }

    const glm::vec2 targetHoop(
        (attackHalf == 0) ? spec.rimToBaseline : (spec.length - spec.rimToBaseline),
        spec.width * 0.5f);
    const int preMinF  = std::max(1, static_cast<int>(std::lround(cfg.secondChancePreMinSec * safeFps)));
    const int postMinF = std::max(1, static_cast<int>(std::lround(cfg.secondChancePostMinSec * safeFps)));
    const int maxWaitF = std::max(1, static_cast<int>(std::lround(cfg.secondChanceResetMaxWaitSec * safeFps)));
    const int rimGapF  = std::max(1, static_cast<int>(std::lround(kSecondChanceRimGapSec * safeFps)));
    const int confirmF = std::max(2, static_cast<int>(std::lround(kSecondChanceConfirmSec * safeFps)));

    std::size_t curLo = segLo;
    bool isFirstPiece = true;
    std::vector<float> dRim;

    while (curLo <= segHi) {
        const int len = static_cast<int>(segHi - curLo + 1u);
        const float durSec = static_cast<float>(len) / safeFps;
        if (durSec < cfg.secondChanceMinTotalSec || preMinF + postMinF >= len) {
            pushPiece(curLo, segHi, isFirstPiece ? baseKind : SegmentKind::SecondChance);
            return;
        }

        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        dRim.assign(static_cast<std::size_t>(len), kNaN);
        for (int k = 0; k < len; ++k) {
            const FrameSummary& s = summaries[curLo + static_cast<std::size_t>(k)];
            if (s.calibTrusted && s.hasBall && std::isfinite(s.ballX) && std::isfinite(s.ballY)) {
                dRim[static_cast<std::size_t>(k)] = dist2D(glm::vec2(s.ballX, s.ballY), targetHoop);
            }
        }

        const int maxSearchK = len - 1 - postMinF;
        bool sawAnyBallBeforeRim = false;
        bool sawOutsideBeforeRim = false;
        int  splitRel = -1;

        for (int k = 0; k <= maxSearchK; ++k) {
            const float dk = dRim[static_cast<std::size_t>(k)];
            const bool finK = std::isfinite(dk);
            if (k < preMinF) {
                if (finK) {
                    sawAnyBallBeforeRim = true;
                    if (dk >= cfg.secondChanceRimRadiusM + kSecondChancePreOutPad) {
                        sawOutsideBeforeRim = true;
                    }
                }
                continue;
            }

            if (finK && dk <= cfg.secondChanceRimRadiusM && (!sawAnyBallBeforeRim || sawOutsideBeforeRim)) {
                int kRimEnd = k;
                int lastRim = k;
                for (int j = k + 1; j <= maxSearchK && (j - lastRim) <= rimGapF; ++j) {
                    const float dj = dRim[static_cast<std::size_t>(j)];
                    if (std::isfinite(dj) && dj <= cfg.secondChanceRimRadiusM + kSecondChanceRimPad) {
                        lastRim = j;
                        kRimEnd = j;
                    }
                }

                const int resetHi = std::min(maxSearchK, kRimEnd + maxWaitF);
                for (int r = k + 1; r <= resetHi; ++r) {
                    const float dr = dRim[static_cast<std::size_t>(r)];
                    if (!std::isfinite(dr) || dr < cfg.secondChanceResetRadiusM) continue;

                    const int winEnd = std::min(len - 1, r + std::max(confirmF, rimGapF));
                    int validInWin   = 0;
                    int outsideInWin = 0;
                    for (int w = r; w <= winEnd; ++w) {
                        const float dw = dRim[static_cast<std::size_t>(w)];
                        if (!std::isfinite(dw)) continue;
                        ++validInWin;
                        if (dw >= cfg.secondChanceResetRadiusM - kSecondChanceResetPad) {
                            ++outsideInWin;
                        }
                    }
                    if (outsideInWin >= confirmF || (validInWin >= 2 && outsideInWin == validInWin)) {
                        splitRel = r;
                        break;
                    }
                }

                if (splitRel > 0) break;
                k = kRimEnd;
            } else if (finK) {
                sawAnyBallBeforeRim = true;
                if (dk >= cfg.secondChanceRimRadiusM + kSecondChancePreOutPad) {
                    sawOutsideBeforeRim = true;
                }
            }
        }

        if (splitRel > 0) {
            const std::size_t splitIdx = curLo + static_cast<std::size_t>(splitRel);
            pushPiece(curLo, splitIdx - 1u, isFirstPiece ? baseKind : SegmentKind::SecondChance);
            curLo = splitIdx;
            isFirstPiece = false;
        } else {
            pushPiece(curLo, segHi, isFirstPiece ? baseKind : SegmentKind::SecondChance);
            return;
        }
    }
}

} // namespace

TacticalAnalyzer::TacticalAnalyzer(const CourtSpec& spec, const TacticalConfig& cfg)
    : spec_(spec), cfg_(cfg) {}

bool TacticalAnalyzer::isInEitherPaint(const glm::vec2& p) const {
    if (!isFinitePt(p) || spec_.length <= 0.f || spec_.width <= 0.f) return false;
    const float halfW = spec_.width * 0.5f;
    const float halfPaintW = spec_.paintWidth * 0.5f;
    if (std::fabs(p.y - halfW) > halfPaintW) return false;
    const bool leftPaint  = (p.x >= 0.f && p.x <= spec_.paintDepth);
    const bool rightPaint = (p.x >= spec_.length - spec_.paintDepth && p.x <= spec_.length);
    return leftPaint || rightPaint;
}

FrameSummary TacticalAnalyzer::summarizeFrame(const FrameTracks& frame, bool calibTrusted,
                                              const CourtSpec& spec, float ballOwnerRadiusM,
                                              const ReplayBall* ballOverride) {
    FrameSummary s;
    s.frameIndex   = frame.frameIndex;
    s.timeSec      = frame.timeSec;
    s.calibTrusted = calibTrusted;

    if (!calibTrusted || spec.length <= 0.f || spec.width <= 0.f) return s;

    const glm::vec2 leftHoop(spec.rimToBaseline, spec.width * 0.5f);
    const glm::vec2 rightHoop(spec.length - spec.rimToBaseline, spec.width * 0.5f);
    const float leftFrontMaxX  = spec.length * kDefaultFrontFracLeft;
    const float rightFrontMinX = spec.length * kDefaultFrontFracRight;

    float sumXA = 0.f, sumXB = 0.f;
    float sumYA = 0.f, sumYB = 0.f;
    float sumLA = 0.f, sumLB = 0.f;
    float sumRA = 0.f, sumRB = 0.f;
    float sumFLA = 0.f, sumFLB = 0.f;
    float sumFRA = 0.f, sumFRB = 0.f;

    const ReplayBall* ballPtr = ballOverride ? ballOverride : (frame.ball ? &(*frame.ball) : nullptr);
    const bool haveBall = (ballPtr != nullptr) && isFinitePt(ballPtr->courtM);
    if (haveBall) {
        s.hasBall          = true;
        s.ballX            = ballPtr->courtM.x;
        s.ballY            = ballPtr->courtM.y;
        s.ballInterpolated = ballPtr->interpolated;
    }

    const float bestBallDistSqInit =
        (ballOwnerRadiusM > 0.f) ? (ballOwnerRadiusM * ballOwnerRadiusM) : -1.f;
    float bestBallDistSq = bestBallDistSqInit;
    Team  bestBallTeam   = Team::Unknown;
    float minBallDistSqA = std::numeric_limits<float>::infinity();
    float minBallDistSqB = std::numeric_limits<float>::infinity();

    for (const Track& tr : frame.tracks) {
        if (!isReplayActiveTrack(tr)) continue;
        const float cx = tr.courtM.x;
        const float cy = tr.courtM.y;
        const float dL = dist2D(tr.courtM, leftHoop);
        const float dR = dist2D(tr.courtM, rightHoop);
        if (tr.team == Team::A) {
            ++s.countA;
            sumXA += cx;
            sumYA += cy;
            sumLA += dL;
            sumRA += dR;
            if (cx <= leftFrontMaxX) {
                ++s.frontCountLeftA;
                sumFLA += dL;
            }
            if (cx >= rightFrontMinX) {
                ++s.frontCountRightA;
                sumFRA += dR;
            }
            if (haveBall) {
                const float dbSq = distSq2D(tr.courtM, ballPtr->courtM);
                if (dbSq < minBallDistSqA) minBallDistSqA = dbSq;
                if (dbSq < bestBallDistSq) {
                    bestBallDistSq = dbSq;
                    bestBallTeam   = Team::A;
                }
            }
        } else if (tr.team == Team::B) {
            ++s.countB;
            sumXB += cx;
            sumYB += cy;
            sumLB += dL;
            sumRB += dR;
            if (cx <= leftFrontMaxX) {
                ++s.frontCountLeftB;
                sumFLB += dL;
            }
            if (cx >= rightFrontMinX) {
                ++s.frontCountRightB;
                sumFRB += dR;
            }
            if (haveBall) {
                const float dbSq = distSq2D(tr.courtM, ballPtr->courtM);
                if (dbSq < minBallDistSqB) minBallDistSqB = dbSq;
                if (dbSq < bestBallDistSq) {
                    bestBallDistSq = dbSq;
                    bestBallTeam   = Team::B;
                }
            }
        }
    }

    if (s.countA > 0) {
        const float invA = 1.f / static_cast<float>(s.countA);
        s.meanXA         = sumXA * invA;
        s.meanYA         = sumYA * invA;
        s.hoopDistLeftA  = sumLA * invA;
        s.hoopDistRightA = sumRA * invA;
    }
    if (s.countB > 0) {
        const float invB = 1.f / static_cast<float>(s.countB);
        s.meanXB         = sumXB * invB;
        s.meanYB         = sumYB * invB;
        s.hoopDistLeftB  = sumLB * invB;
        s.hoopDistRightB = sumRB * invB;
    }
    if (s.frontCountLeftA > 0)  s.frontHoopLeftA  = sumFLA / static_cast<float>(s.frontCountLeftA);
    if (s.frontCountLeftB > 0)  s.frontHoopLeftB  = sumFLB / static_cast<float>(s.frontCountLeftB);
    if (s.frontCountRightA > 0) s.frontHoopRightA = sumFRA / static_cast<float>(s.frontCountRightA);
    if (s.frontCountRightB > 0) s.frontHoopRightB = sumFRB / static_cast<float>(s.frontCountRightB);
    if (haveBall) {
        if (std::isfinite(minBallDistSqA)) s.ballDistA = std::sqrt(minBallDistSqA);
        if (std::isfinite(minBallDistSqB)) s.ballDistB = std::sqrt(minBallDistSqB);
    }
    s.ballOwnerHint = bestBallTeam;
    return s;
}

int TacticalAnalyzer::classifyHalf(const FrameSummary& s) const {
    const float L = spec_.length;
    if (L <= 0.f) return -1;
    const int total = s.countA + s.countB;
    float activeX = -1.f;
    if (total > 0) {
        const float meanAll = (s.meanXA * static_cast<float>(s.countA) +
                               s.meanXB * static_cast<float>(s.countB)) /
                              static_cast<float>(total);
        activeX = s.hasBall ? (0.5f * s.ballX + 0.5f * meanAll) : meanAll;
    } else if (s.hasBall) {
        activeX = s.ballX;
    } else {
        return -1;
    }
    if (activeX < L * kMidcourtLowFrac) return 0;
    if (activeX > L * kMidcourtHighFrac) return 1;
    return -1;
}

Team TacticalAnalyzer::inferOffenseFromSummary(const FrameSummary& s, int half) const {
    if (half == 0 || half == 1) {
        int fcA = 0, fcB = 0;
        float fdA = 0.f, fdB = 0.f;
        if (effectiveFrontHoop(s, half, fcA, fcB, fdA, fdB) && fcA >= 2 && fcB >= 2) {
            if (fdA > fdB + cfg_.hoopDepthMarginM) return Team::A;
            if (fdB > fdA + cfg_.hoopDepthMarginM) return Team::B;
        }
    }
    if (s.hasBall && (s.ballDistA >= 0.f || s.ballDistB >= 0.f)) {
        const float da = (s.ballDistA >= 0.f) ? s.ballDistA : std::numeric_limits<float>::infinity();
        const float db = (s.ballDistB >= 0.f) ? s.ballDistB : std::numeric_limits<float>::infinity();
        const float minD = std::min(da, db);
        const float margin = (std::isfinite(da) && std::isfinite(db))
                                 ? std::fabs(da - db)
                                 : static_cast<float>(kBallSingleTeamMarginM);
        if (minD <= cfg_.ballOwnerMaxRadiusM && margin >= cfg_.ballOwnerMinMarginM) {
            return (da < db) ? Team::A : Team::B;
        }
    }
    return s.ballOwnerHint;
}

Team TacticalAnalyzer::inferOffenseOverRange(const std::vector<FrameSummary>& summaries,
                                             std::size_t lo, std::size_t hi, int half) const {
    if (half != 0 && half != 1) return Team::Unknown;
    double scoreA = 0.0;
    double scoreB = 0.0;
    for (std::size_t i = lo; i <= hi && i < summaries.size(); ++i) {
        const FrameSummary& s = summaries[i];
        if (!s.calibTrusted) continue;
        int fcA = 0, fcB = 0;
        float fdA = 0.f, fdB = 0.f;
        if (effectiveFrontHoop(s, half, fcA, fcB, fdA, fdB) && fcA >= 2 && fcB >= 2) {
            if (fdA > fdB + cfg_.hoopDepthMarginM) scoreA += 2.0;
            else if (fdB > fdA + cfg_.hoopDepthMarginM) scoreB += 2.0;
        }
        if (s.hasBall && (s.ballDistA >= 0.f || s.ballDistB >= 0.f)) {
            const float da = (s.ballDistA >= 0.f) ? s.ballDistA : std::numeric_limits<float>::infinity();
            const float db = (s.ballDistB >= 0.f) ? s.ballDistB : std::numeric_limits<float>::infinity();
            const float minD = std::min(da, db);
            const float margin = (std::isfinite(da) && std::isfinite(db))
                                     ? std::fabs(da - db)
                                     : static_cast<float>(kBallSingleTeamMarginM);
            if (minD <= cfg_.ballOwnerMaxRadiusM && margin >= cfg_.ballOwnerMinMarginM) {
                const double w = s.ballInterpolated ? static_cast<double>(cfg_.ballInterpolatedWeight) : 1.0;
                if (da < db) scoreA += w;
                else         scoreB += w;
            }
        } else {
            if (s.ballOwnerHint == Team::A) scoreA += 1.0;
            else if (s.ballOwnerHint == Team::B) scoreB += 1.0;
        }
    }
    if (scoreA > scoreB && scoreA > 0.0) return Team::A;
    if (scoreB > scoreA && scoreB > 0.0) return Team::B;
    return Team::Unknown;
}

std::vector<DirectionSpan> TacticalAnalyzer::inferDirectionSpans(
    const std::vector<FrameSummary>& summaries,
    float fps,
    const SegmentBuildOptions& options) const {
    if (summaries.empty() || !(std::isfinite(spec_.length) && spec_.length > 0.f)) {
        return {};
    }
    const float safeFps = (std::isfinite(fps) && fps > 1.f) ? fps : 30.f;
    std::vector<DirSpan> dirSpans;
    std::size_t swapSplitIdx = 0u;
    computeDirSpans(summaries, safeFps, spec_.length, cfg_, options, dirSpans, swapSplitIdx);
    return toPublicDirectionSpans(summaries, dirSpans);
}

std::optional<bool> TacticalAnalyzer::queryTeamAAttacksPositiveX(
    const std::vector<DirectionSpan>& spans, int frameIndex) {
    if (spans.empty()) return std::nullopt;
    for (const DirectionSpan& sp : spans) {
        if (frameIndex >= sp.startFrame && frameIndex <= sp.endFrame) {
            return sp.locked ? std::optional<bool>(sp.teamAAttacksPositiveX) : std::nullopt;
        }
    }
    const DirectionSpan* bestBefore = nullptr;
    const DirectionSpan* earliest   = &spans.front();
    for (const DirectionSpan& sp : spans) {
        if (sp.startFrame < earliest->startFrame) {
            earliest = &sp;
        }
        if (sp.startFrame <= frameIndex &&
            (!bestBefore || sp.startFrame > bestBefore->startFrame)) {
            bestBefore = &sp;
        }
    }
    const DirectionSpan* chosen = bestBefore ? bestBefore : earliest;
    return chosen->locked ? std::optional<bool>(chosen->teamAAttacksPositiveX) : std::nullopt;
}

std::optional<bool> TacticalAnalyzer::queryTeamAAttacksPositiveX(int frameIndex) const {
    return queryTeamAAttacksPositiveX(directionSpans_, frameIndex);
}

bool TacticalAnalyzer::teamAAttacksPositiveX(int frameIndex, bool fallback) const {
    const std::optional<bool> locked = queryTeamAAttacksPositiveX(frameIndex);
    return locked.value_or(fallback);
}

bool TacticalAnalyzer::metricEngineFlagForTeamA(int frameIndex, bool defaultTeamAPosX) const {
    return metricEngineFlagForAttackDir(teamAAttacksPositiveX(frameIndex, defaultTeamAPosX));
}

std::vector<TacticalSegment> TacticalAnalyzer::buildSegments(
    const std::vector<FrameSummary>& summaries,
    float fps,
    const SegmentBuildOptions& options) const {
    std::vector<TacticalSegment> out;
    directionSpans_.clear();
    if (summaries.empty()) return out;

    const float safeFps = (std::isfinite(fps) && fps > 1.f) ? fps : 30.f;
    const std::size_t n = summaries.size();
    const int mergeGapFrames = std::max(1, static_cast<int>(std::lround(cfg_.mergeGapSec * safeFps)));
    const int minSegFrames   = std::max(3, static_cast<int>(std::lround(cfg_.minSegmentSec * safeFps)));

    // Stage 1: Extract contiguous calibTrusted spans (merge micro-gaps <= mergeGapSec),
    // fused with the motion guard check to avoid an extra full-array memory pass.
    struct Span { std::size_t lo, hi; };
    std::vector<Span> runs;
    std::size_t totalDiffs = 0u;
    std::size_t movingDiffs = 0u;
    bool havePrevPx = false;
    double prevPx = 0.0;
    const double motionStepEps = static_cast<double>(cfg_.motionGuardStepM);
    const bool checkMotion = options.enableStoppageDetection;

    std::size_t idx = 0;
    while (idx < n) {
        if (!summaries[idx].calibTrusted) { ++idx; continue; }
        std::size_t j = idx;
        while (j + 1u < n && summaries[j + 1u].calibTrusted) ++j;
        if (checkMotion) {
            for (std::size_t k = idx; k <= j; ++k) {
                const double px = summaryPlayerCentroidX(summaries[k]);
                if (!std::isfinite(px)) continue;
                if (havePrevPx) {
                    ++totalDiffs;
                    if (std::fabs(px - prevPx) > motionStepEps) ++movingDiffs;
                }
                prevPx = px;
                havePrevPx = true;
            }
        }
        if (!runs.empty() &&
            (summaries[idx].frameIndex - summaries[runs.back().hi].frameIndex) <= mergeGapFrames) {
            runs.back().hi = j;
        } else {
            runs.push_back({idx, j});
        }
        idx = j + 1u;
    }
    if (runs.empty()) return out;
    const bool clipHasMotion = checkMotion && (totalDiffs >= 9u) && (movingDiffs * 10u > totalDiffs);

    const bool hasLongRun = std::any_of(runs.begin(), runs.end(), [&](const Span& sp) {
        return static_cast<int>(sp.hi - sp.lo + 1u) >= minSegFrames;
    });
    if (hasLongRun) {
        runs.erase(std::remove_if(runs.begin(), runs.end(), [&](const Span& sp) {
            return static_cast<int>(sp.hi - sp.lo + 1u) < minSegFrames;
        }), runs.end());
    }
    if (runs.empty()) return out;

    // Invalid CourtSpec guard: emit calibrated runs directly without dividing by court length.
    if (!(std::isfinite(spec_.length) && spec_.length > 0.f)) {
        out.reserve(runs.size());
        int nextPid = 0;
        for (const Span& sp : runs) {
            TacticalSegment seg;
            seg.index        = static_cast<int>(out.size());
            seg.startFrame   = summaries[sp.lo].frameIndex;
            seg.endFrame     = summaries[sp.hi].frameIndex;
            seg.startSec     = summaries[sp.lo].timeSec;
            seg.endSec       = summaries[sp.hi].timeSec;
            seg.calibrated   = true;
            seg.kind         = SegmentKind::Possession;
            seg.possessionId = ++nextPid;
            out.push_back(seg);
        }
        return out;
    }

    const float L     = spec_.length;
    const float W     = spec_.width;
    const float halfX = L * 0.5f;
    const float midY  = W * 0.5f;
    const float rimX  = spec_.rimToBaseline;
    const float ftX   = spec_.paintDepth;

    // Stage 2: Per-half Direction Lock (H1 / H2 via q3StartFrame or >= autoSwapMinClipSec auto-swap).
    std::vector<DirSpan> dirSpans;
    std::size_t swapSplitIdx = 0u;
    computeDirSpans(summaries, safeFps, L, cfg_, options, dirSpans, swapSplitIdx);
    directionSpans_ = toPublicDirectionSpans(summaries, dirSpans);

    // If a single calibrated run straddles a halftime swap boundary (e.g. synthetic test without cutaway),
    // split the run at swapSplitIdx so H1 and H2 decode cleanly under their own locks.
    if (swapSplitIdx > 0u && swapSplitIdx < n) {
        std::vector<Span> splitAtSwap;
        splitAtSwap.reserve(runs.size() + 1u);
        for (const Span& sp : runs) {
            if (sp.lo < swapSplitIdx && swapSplitIdx <= sp.hi) {
                splitAtSwap.push_back({sp.lo, swapSplitIdx - 1u});
                splitAtSwap.push_back({swapSplitIdx, sp.hi});
            } else {
                splitAtSwap.push_back(sp);
            }
        }
        runs.swap(splitAtSwap);
    }

    auto dirAt = [&](std::size_t globalIdx) -> HalfDirLock {
        for (const DirSpan& ds : dirSpans) {
            if (globalIdx >= ds.lo && globalIdx < ds.hi) return ds.lock;
        }
        return HalfDirLock{};
    };

    const bool runStoppages = options.enableStoppageDetection && clipHasMotion;

    // Stage 3 & Stage 4: Stoppage segmentation + 2-State Viterbi DP + Phase 2 OREB Split.
    // Reuse scratch buffers across runs to keep heap traffic near zero on 300k-frame games.
    // All speed/radius comparisons operate on squared magnitudes (zero per-frame hypot/sqrt).
    const int radPos        = std::max(1, static_cast<int>(std::lround(cfg_.posSmoothRadSec * safeFps)));
    const int radVel        = std::max(1, static_cast<int>(std::lround(cfg_.velSmoothRadSec * safeFps)));
    const int stepFast      = std::max(1, static_cast<int>(std::lround(cfg_.fastBallStepSec * safeFps)));
    const int radSlow       = std::max(2, static_cast<int>(std::lround(cfg_.slowMotionRadSec * safeFps)));
    const int ftHoldF       = std::max(4, static_cast<int>(std::lround(cfg_.ftHoldSec * safeFps)));
    const int ftBridgeF     = std::max(2, static_cast<int>(std::lround(cfg_.ftBridgeSec * safeFps)));
    const int deadHoldF     = std::max(10, static_cast<int>(std::lround(cfg_.deadBallHoldSec * safeFps)));
    const int deadBridgeF   = std::max(3, static_cast<int>(std::lround(cfg_.deadBallBridgeSec * safeFps)));
    const int minLiveSliver = std::max(4, static_cast<int>(std::lround(cfg_.minLiveSliverSec * safeFps)));
    const int rimDilRad     = std::max(1, static_cast<int>(std::lround(cfg_.rimCueWindowSec * safeFps)));
    const int minSwitchF    = std::max(4, static_cast<int>(std::lround(cfg_.minSwitchDwellSec * safeFps)));
    const int splitMinRunF  = std::max(12, static_cast<int>(std::lround(cfg_.halfSplitMinRunSec * safeFps)));

    const double ftMaxCrowdSq = static_cast<double>(cfg_.ftMaxCrowdSpeedMps) * static_cast<double>(cfg_.ftMaxCrowdSpeedMps);
    const double ftMaxBallSq  = static_cast<double>(cfg_.ftMaxBallSpeedMps) * static_cast<double>(cfg_.ftMaxBallSpeedMps);
    const double deadCrowdSq  = static_cast<double>(cfg_.deadBallCrowdSpeedMps) * static_cast<double>(cfg_.deadBallCrowdSpeedMps);
    const double deadBallSq   = static_cast<double>(cfg_.deadBallBallSpeedMps) * static_cast<double>(cfg_.deadBallBallSpeedMps);
    const double ballFlyingSq = static_cast<double>(cfg_.ballFlyingSpeedMps) * static_cast<double>(cfg_.ballFlyingSpeedMps);
    const double rimCueRadSq  = static_cast<double>(cfg_.rimCueRadiusM) * static_cast<double>(cfg_.rimCueRadiusM);
    const double rimLeftX     = static_cast<double>(rimX);
    const double rimRightX    = static_cast<double>(L - rimX);
    const double midYD        = static_cast<double>(midY);

    std::vector<double> pxR, pyR, bxR, byR, pxS, pyS, bxS, byS;
    std::vector<double> prefSum, pvx, pspdSq, bvx, bspdSq, bspdFastSq, pspdSlowSq, bspdSlowSq;
    std::vector<int>    prefCnt;
    std::vector<std::uint8_t> ftRawL, ftRawR, ftLMask, ftRMask, deadRaw, deadMask, kindArr;
    std::vector<double> eScore;
    std::vector<std::uint8_t> rimCue, rimNear, viterbiBack, viterbiStates;
    std::vector<StateRun> liveRuns;
    std::vector<float> medianScratch;

    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double safeFpsD = static_cast<double>(safeFps);
    const double invFps = 1.0 / safeFpsD;

    for (const Span& sp : runs) {
        const std::size_t m = sp.hi - sp.lo + 1u;
        const int im = static_cast<int>(m);
        const HalfDirLock dir = dirAt(sp.lo + m / 2u);
        const bool contiguousFrames =
            (summaries[sp.hi].frameIndex - summaries[sp.lo].frameIndex) == (im - 1);

        pxR.resize(m);
        bxR.resize(m);
        byR.resize(m);
        if (runStoppages) pyR.resize(m);

        for (std::size_t k = 0; k < m; ++k) {
            const FrameSummary& s = summaries[sp.lo + k];
            if (s.calibTrusted) {
                pxR[k] = summaryPlayerCentroidX(s);
                if (runStoppages) pyR[k] = summaryPlayerCentroidY(s);
                if (s.hasBall && std::isfinite(s.ballX) && std::isfinite(s.ballY)) {
                    bxR[k] = static_cast<double>(s.ballX);
                    byR[k] = static_cast<double>(s.ballY);
                } else {
                    bxR[k] = kNaN;
                    byR[k] = kNaN;
                }
            } else {
                pxR[k] = kNaN;
                if (runStoppages) pyR[k] = kNaN;
                bxR[k] = kNaN;
                byR[k] = kNaN;
            }
        }

        smoothNan1D(pxR, radPos, prefSum, prefCnt, pxS);
        smoothNan1D(bxR, radPos, prefSum, prefCnt, bxS);
        if (runStoppages) {
            smoothNan1D(pyR, radPos, prefSum, prefCnt, pyS);
            smoothNan1D(byR, radPos, prefSum, prefCnt, byS);
        }

        pvx.resize(m);
        bvx.resize(m);
        bspdFastSq.resize(m);
        if (runStoppages) {
            pspdSq.resize(m);
            bspdSq.resize(m);
            pspdSlowSq.resize(m);
            bspdSlowSq.resize(m);
        }

        auto invFrameDt = [&](int kLo, int kHi) -> double {
            int df = kHi - kLo;
            if (!contiguousFrames) {
                const int rawDf = summaries[sp.lo + static_cast<std::size_t>(kHi)].frameIndex -
                                  summaries[sp.lo + static_cast<std::size_t>(kLo)].frameIndex;
                if (rawDf > 0) df = rawDf;
            }
            return safeFpsD / static_cast<double>(std::max(1, df));
        };

        for (int k = 0; k < im; ++k) {
            const std::size_t uk = static_cast<std::size_t>(k);

            const int vLo = std::max(0, k - radVel);
            const int vHi = std::min(im - 1, k + radVel);
            const double invDtV = invFrameDt(vLo, vHi);
            const double dpvx = (pxS[static_cast<std::size_t>(vHi)] - pxS[static_cast<std::size_t>(vLo)]) * invDtV;
            const double dbvx = (bxS[static_cast<std::size_t>(vHi)] - bxS[static_cast<std::size_t>(vLo)]) * invDtV;
            pvx[uk] = dpvx;
            bvx[uk] = dbvx;

            const int fLo = std::max(0, k - stepFast);
            const int fHi = std::min(im - 1, k + stepFast);
            const double invDtF = invFrameDt(fLo, fHi);
            const double dfx = bxR[static_cast<std::size_t>(fHi)] - bxR[static_cast<std::size_t>(fLo)];
            const double dfy = byR[static_cast<std::size_t>(fHi)] - byR[static_cast<std::size_t>(fLo)];
            bspdFastSq[uk] = (dfx * dfx + dfy * dfy) * (invDtF * invDtF);

            if (runStoppages) {
                const double dpvy = (pyS[static_cast<std::size_t>(vHi)] - pyS[static_cast<std::size_t>(vLo)]) * invDtV;
                const double dbvy = (byS[static_cast<std::size_t>(vHi)] - byS[static_cast<std::size_t>(vLo)]) * invDtV;
                pspdSq[uk] = dpvx * dpvx + dpvy * dpvy;
                bspdSq[uk] = dbvx * dbvx + dbvy * dbvy;

                const int sLo = std::max(0, k - radSlow);
                const int sHi = std::min(im - 1, k + radSlow);
                const double invDtS = invFrameDt(sLo, sHi);
                const double invDtSSq = invDtS * invDtS;
                const double spx = pxS[static_cast<std::size_t>(sHi)] - pxS[static_cast<std::size_t>(sLo)];
                const double spy = pyS[static_cast<std::size_t>(sHi)] - pyS[static_cast<std::size_t>(sLo)];
                pspdSlowSq[uk] = (spx * spx + spy * spy) * invDtSSq;
                const double sbx = bxS[static_cast<std::size_t>(sHi)] - bxS[static_cast<std::size_t>(sLo)];
                const double sby = byS[static_cast<std::size_t>(sHi)] - byS[static_cast<std::size_t>(sLo)];
                bspdSlowSq[uk] = (sbx * sbx + sby * sby) * invDtSSq;
            }
        }

        // Stage 3: FreeThrow & DeadBall classification (guarded by clipHasMotion).
        kindArr.assign(m, 0u); // 0 = live, 1 = left FT, 2 = right FT, 3 = DeadBall
        if (runStoppages) {
            ftRawL.assign(m, 0u);
            ftRawR.assign(m, 0u);
            const bool canCheckFt = (ftX > 0.f && W > 0.f);
            if (canCheckFt) {
                const double ftLeftX  = static_cast<double>(ftX);
                const double ftRightX = static_cast<double>(L - ftX);
                const double ftRadX   = static_cast<double>(cfg_.ftZoneRadiusXM);
                const double ftRadY   = static_cast<double>(cfg_.ftZoneRadiusYM);
                for (std::size_t k = 0; k < m; ++k) {
                    const bool pFin = std::isfinite(pspdSq[k]) && pspdSq[k] < ftMaxCrowdSq;
                    const bool bLow = std::isfinite(bspdSq[k]) && bspdSq[k] < ftMaxBallSq;
                    if (!pFin || !bLow || !std::isfinite(bxS[k]) || !std::isfinite(byS[k])) continue;
                    if (std::fabs(byS[k] - midYD) > ftRadY) continue;
                    if (std::fabs(bxS[k] - ftLeftX) <= ftRadX)  ftRawL[k] = 1u;
                    if (std::fabs(bxS[k] - ftRightX) <= ftRadX) ftRawR[k] = 1u;
                }
            }
            buildSustainedMask(ftRawL, ftHoldF, ftBridgeF, ftLMask);
            buildSustainedMask(ftRawR, ftHoldF, ftBridgeF, ftRMask);

            deadRaw.assign(m, 0u);
            for (std::size_t k = 0; k < m; ++k) {
                if (ftLMask[k] || ftRMask[k]) continue;
                const bool pStill = std::isfinite(pspdSlowSq[k]) && pspdSlowSq[k] < deadCrowdSq;
                if (!pStill) continue;
                const bool noBall = !std::isfinite(bxS[k]);
                const bool bStill = std::isfinite(bspdSlowSq[k]) && bspdSlowSq[k] < deadBallSq;
                if (noBall || bStill) deadRaw[k] = 1u;
            }
            buildSustainedMask(deadRaw, deadHoldF, deadBridgeF, deadMask);

            for (std::size_t k = 0; k < m; ++k) {
                if (deadMask[k]) kindArr[k] = 3u;
                if (ftLMask[k])  kindArr[k] = 1u;
                if (ftRMask[k])  kindArr[k] = 2u;
            }
        }

        // Partition run into contiguous (live / FT / DeadBall) sub-spans and absorb tiny live slivers.
        struct SubSpan { std::size_t k0, k1; int kd; };
        std::vector<SubSpan> rawSpans;
        {
            std::size_t k0 = 0;
            while (k0 < m) {
                const int kd = static_cast<int>(kindArr[k0]);
                std::size_t k1 = k0;
                while (k1 + 1u < m && static_cast<int>(kindArr[k1 + 1u]) == kd) ++k1;
                rawSpans.push_back({k0, k1, kd});
                k0 = k1 + 1u;
            }
        }

        std::vector<SubSpan> subSpans;
        if (rawSpans.size() > 1u) {
            std::vector<SubSpan> merged;
            merged.reserve(rawSpans.size());
            for (SubSpan ss : rawSpans) {
                const int ssLen = static_cast<int>(ss.k1 - ss.k0 + 1u);
                if (ss.kd == 0 && ssLen < minLiveSliver && !merged.empty() && merged.back().kd != 0) {
                    merged.back().k1 = ss.k1;
                } else if (!merged.empty() && merged.back().kd == 0 &&
                           static_cast<int>(merged.back().k1 - merged.back().k0 + 1u) < minLiveSliver &&
                           ss.kd != 0) {
                    ss.k0 = merged.back().k0;
                    merged.back() = ss;
                } else {
                    merged.push_back(ss);
                }
            }
            subSpans.reserve(merged.size());
            for (const SubSpan& ss : merged) {
                if (!subSpans.empty() && subSpans.back().kd == ss.kd) {
                    subSpans.back().k1 = ss.k1;
                } else {
                    subSpans.push_back(ss);
                }
            }
        } else {
            subSpans.swap(rawSpans);
        }

        for (const SubSpan& ss : subSpans) {
            const std::size_t slen = ss.k1 - ss.k0 + 1u;
            const std::size_t gLo  = sp.lo + ss.k0;
            const std::size_t gHi  = sp.lo + ss.k1;

            if (ss.kd == 1 || ss.kd == 2) {
                const int ftHalf = (ss.kd == 1) ? 0 : 1;
                Team offT = Team::Unknown;
                float conf = 0.50f;
                if (dir.locked()) {
                    offT = (ftHalf == 0) ? dir.leftAttack : dir.rightAttack;
                    conf = 0.90f;
                } else {
                    offT = inferOffenseOverRange(summaries, gLo, gHi, ftHalf);
                    conf = (offT != Team::Unknown) ? 0.65f : 0.50f;
                }
                TacticalSegment seg;
                seg.index       = static_cast<int>(out.size());
                seg.startFrame  = summaries[gLo].frameIndex;
                seg.endFrame    = summaries[gHi].frameIndex;
                seg.startSec    = summaries[gLo].timeSec;
                seg.endSec      = summaries[gHi].timeSec;
                seg.offenseTeam = offT;
                seg.attackHalf  = ftHalf;
                seg.calibrated  = true;
                seg.kind        = SegmentKind::FreeThrow;
                seg.confidence  = conf;
                out.push_back(seg);
                continue;
            }

            if (ss.kd == 3) {
                medianScratch.clear();
                medianScratch.reserve(slen);
                for (std::size_t k = ss.k0; k <= ss.k1; ++k) {
                    if (std::isfinite(pxS[k])) medianScratch.push_back(static_cast<float>(pxS[k]));
                }
                const float mx = medianScratch.empty() ? halfX : medianInPlace(medianScratch);
                int dh = -1;
                if (mx < kDeadBallHalfLowFrac * L)      dh = 0;
                else if (mx > kDeadBallHalfHighFrac * L) dh = 1;

                TacticalSegment seg;
                seg.index       = static_cast<int>(out.size());
                seg.startFrame  = summaries[gLo].frameIndex;
                seg.endFrame    = summaries[gHi].frameIndex;
                seg.startSec    = summaries[gLo].timeSec;
                seg.endSec      = summaries[gHi].timeSec;
                seg.offenseTeam = Team::Unknown;
                seg.attackHalf  = dh;
                seg.calibrated  = true;
                seg.kind        = SegmentKind::DeadBall;
                seg.confidence  = 0.85f;
                out.push_back(seg);
                continue;
            }

            // Live play decoding: Mode A (Direction-Locked) vs Mode B (Unlocked Half-Court).
            eScore.assign(slen, 0.0);
            rimCue.assign(slen, 0u);

            if (dir.locked()) {
                // Mode A: 2-state Viterbi over {0 = Team::A offense, 1 = Team::B offense}.
                const double aDir = (dir.leftAttack == Team::A && dir.rightAttack == Team::B) ? -1.0 : +1.0;

                for (std::size_t r = 0; r < slen; ++r) {
                    const std::size_t kk = ss.k0 + r;
                    const std::size_t gf = sp.lo + kk;
                    const FrameSummary& s = summaries[gf];
                    if (!s.calibTrusted) continue;

                    const bool pOk  = std::isfinite(pxS[kk]);
                    const bool bsOk = std::isfinite(bxS[kk]);
                    const bool bOk  = std::isfinite(bxR[kk]);
                    const double ax = (pOk && bsOk)
                                          ? (kActivePosWeight * pxS[kk] + kActivePosWeight * bxS[kk])
                                          : (pOk ? pxS[kk] : bxS[kk]);

                    const bool bvxOk = std::isfinite(bvx[kk]);
                    const bool pvxOk = std::isfinite(pvx[kk]);
                    const double flowVx = (bvxOk && pvxOk)
                                              ? (kFlowBallWeight * bvx[kk] + kFlowPlayerWeight * pvx[kk])
                                              : (pvxOk ? pvx[kk] : (bvxOk ? bvx[kk] : 0.0));

                    double evCourt = 0.0;
                    if (std::isfinite(ax)) {
                        const double normPos =
                            clampDouble((ax - static_cast<double>(halfX)) /
                                            (static_cast<double>(kCourtPosNormFrac * L)),
                                        -1.0, 1.0) * aDir;
                        const double flowAlign = flowVx * aDir;
                        const bool counterFlow =
                            (normPos * flowAlign < 0.0) &&
                            (std::fabs(flowAlign) >= static_cast<double>(cfg_.flowDampMinSpeedMps));
                        const double wCourt = counterFlow
                                                  ? static_cast<double>(cfg_.courtWeightCounterFlow)
                                                  : static_cast<double>(cfg_.courtWeightNormal);
                        evCourt += wCourt * normPos;

                        // Frontcourt hoop-depth tie-breaker (immune to trailing backcourt players).
                        if (ax < static_cast<double>(kCourtHoopLeftXFrac * L)) {
                            int fcA = 0, fcB = 0;
                            float fdA = 0.f, fdB = 0.f;
                            if (effectiveFrontHoop(s, 0, fcA, fcB, fdA, fdB) && fcA >= 2 && fcB >= 2) {
                                const double diff = static_cast<double>(fdA - fdB);
                                if (std::fabs(diff) > static_cast<double>(cfg_.courtHoopEvidenceMarginM)) {
                                    evCourt += static_cast<double>(cfg_.courtHoopEvidenceWeight) *
                                               clampDouble(diff / kHoopEvidenceNormM, -1.0, 1.0);
                                }
                            }
                        } else if (ax > static_cast<double>(kCourtHoopRightXFrac * L)) {
                            int fcA = 0, fcB = 0;
                            float fdA = 0.f, fdB = 0.f;
                            if (effectiveFrontHoop(s, 1, fcA, fcB, fdA, fdB) && fcA >= 2 && fcB >= 2) {
                                const double diff = static_cast<double>(fdA - fdB);
                                if (std::fabs(diff) > static_cast<double>(cfg_.courtHoopEvidenceMarginM)) {
                                    evCourt += static_cast<double>(cfg_.courtHoopEvidenceWeight) *
                                               clampDouble(diff / kHoopEvidenceNormM, -1.0, 1.0);
                                }
                            }
                        }
                    }

                    double evBall = 0.0;
                    if (bOk) {
                        if (s.ballDistA >= 0.f || s.ballDistB >= 0.f) {
                            const double da = (s.ballDistA >= 0.f)
                                                  ? static_cast<double>(s.ballDistA)
                                                  : std::numeric_limits<double>::infinity();
                            const double db = (s.ballDistB >= 0.f)
                                                  ? static_cast<double>(s.ballDistB)
                                                  : std::numeric_limits<double>::infinity();
                            const double minD = std::min(da, db);
                            const bool notFlying = !std::isfinite(bspdFastSq[kk]) ||
                                                   bspdFastSq[kk] <= ballFlyingSq;
                            if (minD <= static_cast<double>(cfg_.ballOwnerMaxRadiusM) && notFlying) {
                                const double margin = (std::isfinite(da) && std::isfinite(db))
                                                          ? std::fabs(da - db)
                                                          : kBallSingleTeamMarginM;
                                if (margin >= static_cast<double>(cfg_.ballOwnerMinMarginM)) {
                                    const double wDist = std::max(kBallDistMinWeight, 1.0 - minD / kBallDistNormDenomM);
                                    const double wMarg = std::min(1.0, margin / kBallMarginNormDenomM);
                                    const double wObs  = s.ballInterpolated
                                                             ? static_cast<double>(cfg_.ballInterpolatedWeight)
                                                             : 1.0;
                                    const double signB = (da < db) ? +1.0 : -1.0;
                                    const bool inBackcourt =
                                        ((signB * aDir) * (bxR[kk] - static_cast<double>(halfX)) < 0.0);
                                    const double wZone = inBackcourt
                                                             ? static_cast<double>(cfg_.ballWeightBackcourt)
                                                             : static_cast<double>(cfg_.ballWeightFrontcourt);
                                    evBall = signB * wZone * wDist * wMarg * wObs;
                                }
                            }
                        } else if (s.ballOwnerHint != Team::Unknown) {
                            evBall = (s.ballOwnerHint == Team::A) ? +1.0 : -1.0;
                        }

                        if (std::isfinite(byR[kk])) {
                            const double dxL   = bxR[kk] - rimLeftX;
                            const double dxR   = bxR[kk] - rimRightX;
                            const double dyM   = byR[kk] - midYD;
                            const double dyMSq = dyM * dyM;
                            if (dxL * dxL + dyMSq <= rimCueRadSq ||
                                dxR * dxR + dyMSq <= rimCueRadSq) {
                                rimCue[r] = 1u;
                            }
                        }
                    }

                    double evFlow = 0.0;
                    if (std::fabs(flowVx) >= static_cast<double>(cfg_.flowEvidenceMinSpeedMps)) {
                        evFlow = static_cast<double>(cfg_.flowEvidenceWeight) *
                                 clampDouble((flowVx * aDir) / static_cast<double>(cfg_.flowEvidenceNormMps),
                                             -1.0, 1.0);
                    }

                    eScore[r] = evCourt + evBall + evFlow;
                }

                dilateMask1D(rimCue, rimDilRad, rimNear);
                const double basePen = static_cast<double>(cfg_.viterbiSwitchPenalty) * static_cast<double>(safeFps);
                decodeViterbi2State(eScore, rimNear, basePen,
                                    static_cast<double>(cfg_.rimCuePenaltyScale),
                                    viterbiBack, viterbiStates);
                extractAndCleanStateRuns(viterbiStates, minSwitchF, liveRuns);

                for (const StateRun& lr : liveRuns) {
                    const Team offT = (lr.st == 0) ? Team::A : Team::B;
                    const int atkHalf = (offT == dir.leftAttack) ? 0 : 1;
                    const std::size_t segLo = gLo + lr.r0;
                    const std::size_t segHi = gLo + lr.r1;
                    const float segDur = static_cast<float>(lr.r1 - lr.r0 + 1u) / safeFps;

                    int finCnt = 0;
                    int inTargetCnt = 0;
                    double evSum = 0.0;
                    for (std::size_t r = lr.r0; r <= lr.r1; ++r) {
                        evSum += eScore[r];
                        const double p = pxS[ss.k0 + r];
                        if (std::isfinite(p)) {
                            ++finCnt;
                            if ((atkHalf == 0 && p < static_cast<double>(halfX)) ||
                                (atkHalf == 1 && p > static_cast<double>(halfX))) {
                                ++inTargetCnt;
                            }
                        }
                    }
                    const float inTargetFrac = (finCnt > 0)
                                                   ? (static_cast<float>(inTargetCnt) / static_cast<float>(finCnt))
                                                   : 0.f;
                    const SegmentKind segKind =
                        (segDur < cfg_.transitionMaxSec && inTargetFrac < cfg_.transitionMaxFrontFrac)
                            ? SegmentKind::Transition
                            : SegmentKind::Possession;
                    const double meanEv = (evSum / static_cast<double>(lr.r1 - lr.r0 + 1u)) *
                                          ((lr.st == 0) ? +1.0 : -1.0);
                    const float conf = logisticConfidence(meanEv);

                    emitWithSecondChanceSplit(summaries, segLo, segHi, offT, atkHalf,
                                              segKind, conf, safeFps, spec_, cfg_,
                                              options.enableSecondChanceSplit, out);
                }
            } else {
                // Mode B (Unlocked fallback): bug-free 2-state Half-Court Viterbi {0 = Left, 1 = Right},
                // followed by frontcourt-filtered offense voting.
                if (static_cast<int>(slen) < splitMinRunF) {
                    int lv = 0, rv = 0;
                    for (std::size_t i = gLo; i <= gHi; ++i) {
                        const int h = classifyHalf(summaries[i]);
                        if (h == 0) ++lv;
                        else if (h == 1) ++rv;
                    }
                    const int totV = lv + rv;
                    int atkHalf = -1;
                    if (totV > 0) {
                        if (static_cast<float>(lv) >= kHalfMajorityFrac * static_cast<float>(totV)) atkHalf = 0;
                        else if (static_cast<float>(rv) >= kHalfMajorityFrac * static_cast<float>(totV)) atkHalf = 1;
                    }
                    const Team offT = inferOffenseOverRange(summaries, gLo, gHi, atkHalf);
                    const float segDur = static_cast<float>(slen) / safeFps;
                    const SegmentKind segKind = (atkHalf < 0 && segDur < cfg_.transitionMaxSec)
                                                    ? SegmentKind::Transition
                                                    : SegmentKind::Possession;
                    const float conf = (atkHalf >= 0 && offT != Team::Unknown) ? 0.75f : 0.50f;
                    emitWithSecondChanceSplit(summaries, gLo, gHi, offT, atkHalf,
                                              segKind, conf, safeFps, spec_, cfg_,
                                              options.enableSecondChanceSplit, out);
                } else {
                    for (std::size_t r = 0; r < slen; ++r) {
                        const std::size_t kk = ss.k0 + r;
                        const std::size_t gf = sp.lo + kk;
                        const FrameSummary& s = summaries[gf];
                        if (!s.calibTrusted) continue;

                        const bool pOk  = std::isfinite(pxS[kk]);
                        const bool bsOk = std::isfinite(bxS[kk]);
                        const double ax = (pOk && bsOk)
                                              ? (kActivePosWeight * pxS[kk] + kActivePosWeight * bxS[kk])
                                              : (pOk ? pxS[kk] : bxS[kk]);
                        if (std::isfinite(ax)) {
                            // Positive favors Left half (state 0), negative favors Right half (state 1).
                            const double normLeft =
                                clampDouble((static_cast<double>(halfX) - ax) /
                                                (static_cast<double>(kCourtPosNormFrac * L)),
                                            -1.0, 1.0);
                            eScore[r] = static_cast<double>(cfg_.courtWeightNormal) * normLeft;
                        }
                        if (std::isfinite(bxR[kk]) && std::isfinite(byR[kk])) {
                            const double dxL   = bxR[kk] - rimLeftX;
                            const double dxR   = bxR[kk] - rimRightX;
                            const double dyM   = byR[kk] - midYD;
                            const double dyMSq = dyM * dyM;
                            if (dxL * dxL + dyMSq <= rimCueRadSq ||
                                dxR * dxR + dyMSq <= rimCueRadSq) {
                                rimCue[r] = 1u;
                            }
                        }
                    }

                    dilateMask1D(rimCue, rimDilRad, rimNear);
                    const double basePen =
                        static_cast<double>(cfg_.unlockedSwitchPenalty) * static_cast<double>(safeFps);
                    decodeViterbi2State(eScore, rimNear, basePen,
                                        static_cast<double>(cfg_.rimCuePenaltyScale),
                                        viterbiBack, viterbiStates);
                    extractAndCleanStateRuns(viterbiStates, minSwitchF, liveRuns);

                    for (const StateRun& lr : liveRuns) {
                        const std::size_t segLo = gLo + lr.r0;
                        const std::size_t segHi = gLo + lr.r1;
                        int lv = 0, rv = 0;
                        double evSum = 0.0;
                        for (std::size_t r = lr.r0; r <= lr.r1; ++r) {
                            evSum += eScore[r];
                            const int h = classifyHalf(summaries[gLo + r]);
                            if (h == 0) ++lv;
                            else if (h == 1) ++rv;
                        }
                        const int totV = lv + rv;
                        int atkHalf = -1;
                        if (totV > 0) {
                            if (static_cast<float>(lv) >= kHalfMajorityFrac * static_cast<float>(totV)) atkHalf = 0;
                            else if (static_cast<float>(rv) >= kHalfMajorityFrac * static_cast<float>(totV)) atkHalf = 1;
                        }
                        const Team offT = inferOffenseOverRange(summaries, segLo, segHi, atkHalf);
                        const float segDur = static_cast<float>(lr.r1 - lr.r0 + 1u) / safeFps;
                        const SegmentKind segKind = (atkHalf < 0 && segDur < cfg_.transitionMaxSec)
                                                        ? SegmentKind::Transition
                                                        : SegmentKind::Possession;
                        const double meanEv = (evSum / static_cast<double>(lr.r1 - lr.r0 + 1u)) *
                                              ((lr.st == 0) ? +1.0 : -1.0);
                        const float conf = logisticConfidence(meanEv);

                        emitWithSecondChanceSplit(summaries, segLo, segHi, offT, atkHalf,
                                                  segKind, conf, safeFps, spec_, cfg_,
                                                  options.enableSecondChanceSplit, out);
                    }
                }
            }
        }
    }

    // Stage 5: Assign sequential indices and logical 1-based possessionId links.
    int nextPossId = 0;
    const TacticalSegment* lastLive = nullptr;
    for (std::size_t i = 0; i < out.size(); ++i) {
        TacticalSegment& seg = out[i];
        seg.index = static_cast<int>(i);
        seg.continuedFromPrev = false;

        if (seg.kind == SegmentKind::DeadBall) {
            seg.possessionId = -1;
            continue;
        }

        if (lastLive != nullptr) {
            double gapSec = 0.0;
            if (seg.startFrame >= lastLive->endFrame) {
                const int gapFrames = std::max(0, seg.startFrame - lastLive->endFrame - 1);
                gapSec = static_cast<double>(gapFrames) * invFps;
            } else {
                gapSec = std::max(0.0, seg.startSec - lastLive->endSec);
            }

            const bool sameTeam = (seg.offenseTeam == lastLive->offenseTeam) &&
                                  (seg.offenseTeam == Team::A || seg.offenseTeam == Team::B);
            const bool sameHalf = (seg.attackHalf == lastLive->attackHalf) &&
                                  (seg.attackHalf == 0 || seg.attackHalf == 1);
            const bool withinGap =
                (gapSec <= static_cast<double>(cfg_.linkCutawayMaxSec)) ||
                (seg.kind == SegmentKind::FreeThrow && gapSec <= static_cast<double>(cfg_.linkFtMaxSec)) ||
                (lastLive->kind == SegmentKind::FreeThrow && gapSec <= static_cast<double>(cfg_.linkPostFtMaxSec));

            if (sameTeam && sameHalf && withinGap) {
                seg.possessionId = lastLive->possessionId;
                seg.continuedFromPrev = true;
                lastLive = &seg;
                continue;
            }
        }

        ++nextPossId;
        seg.possessionId = nextPossId;
        lastLive = &seg;
    }

    return out;
}

std::vector<TacticalSegment> TacticalAnalyzer::buildSegments(
    const std::vector<FrameSummary>& summaries, float fps) const {
    return buildSegments(summaries, fps, SegmentBuildOptions{});
}

std::vector<TacticalSegment> TacticalAnalyzer::buildSegments(
    const std::vector<FrameTracks>& frames,
    const std::vector<bool>& calibTrusted,
    float fps,
    const SegmentBuildOptions& options) const {
    const std::size_t n = std::min(frames.size(), calibTrusted.size());
    std::vector<FrameSummary> summaries;
    summaries.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        summaries.push_back(summarizeFrame(frames[i], calibTrusted[i], spec_, cfg_.ballOwnerRadiusM));
    }
    return buildSegments(summaries, fps, options);
}

std::vector<TacticalSegment> TacticalAnalyzer::buildSegments(
    const std::vector<FrameTracks>& frames,
    const std::vector<bool>& calibTrusted,
    float fps) const {
    return buildSegments(frames, calibTrusted, fps, SegmentBuildOptions{});
}

std::vector<MatchupLink> TacticalAnalyzer::computeMatchups(
    const FrameTracks& frame, Team offenseTeam, float openThresholdM) const {
    std::vector<MatchupLink> links;
    const float openThresh = (openThresholdM > 0.f) ? openThresholdM : cfg_.openThresholdM;

    if (offenseTeam == Team::Unknown) {
        const FrameSummary s = summarizeFrame(frame, true, spec_, cfg_.ballOwnerRadiusM);
        const int half = classifyHalf(s);
        offenseTeam = inferOffenseFromSummary(s, half);
        if (offenseTeam == Team::Unknown) offenseTeam = Team::A;
    }
    const Team defenseTeam = (offenseTeam == Team::A) ? Team::B : Team::A;

    std::vector<const Track*> offPlayers;
    std::vector<const Track*> defPlayers;
    offPlayers.reserve(6);
    defPlayers.reserve(6);
    for (const Track& tr : frame.tracks) {
        if (!isReplayActiveTrack(tr)) continue;
        if (tr.team == offenseTeam) offPlayers.push_back(&tr);
        else if (tr.team == defenseTeam) defPlayers.push_back(&tr);
    }
    if (offPlayers.empty() || defPlayers.empty()) return links;

    links.reserve(offPlayers.size());
    for (const Track* off : offPlayers) {
        const Track* closestDef = nullptr;
        float closestDistSq = std::numeric_limits<float>::max();
        for (const Track* def : defPlayers) {
            const float dSq = distSq2D(off->courtM, def->courtM);
            if (dSq < closestDistSq) {
                closestDistSq = dSq;
                closestDef    = def;
            }
        }
        if (!closestDef) continue;
        const float closestDist = std::sqrt(closestDistSq);
        MatchupLink link;
        link.offenseId   = off->selectionId();
        link.defenseId   = closestDef->selectionId();
        link.offenseTeam = offenseTeam;
        link.offenseM    = off->courtM;
        link.defenseM    = closestDef->courtM;
        link.distM       = closestDist;
        link.openLook    = (closestDist >= openThresh);
        links.push_back(link);
    }

    std::sort(links.begin(), links.end(), [](const MatchupLink& a, const MatchupLink& b) {
        return a.offenseId < b.offenseId;
    });
    return links;
}

PairwiseSeries TacticalAnalyzer::buildPairwiseSeries(
    int startFrame, int endFrame,
    const FrameProvider& fetchFrame,
    int playerAId, int playerBId,
    float screenCloseM, float openLookM) const {
    PairwiseSeries series;
    series.playerAId  = playerAId;
    series.playerBId  = playerBId;
    series.startFrame = startFrame;
    series.endFrame   = endFrame;
    if (!fetchFrame || startFrame > endFrame || playerAId < 0 || playerBId < 0 || playerAId == playerBId) {
        return series;
    }

    const float screenThresh = (screenCloseM > 0.f) ? screenCloseM : cfg_.screenCloseM;
    const float openThresh   = (openLookM > 0.f) ? openLookM : cfg_.openThresholdM;

    const std::int64_t frameSpan =
        static_cast<std::int64_t>(endFrame) - static_cast<std::int64_t>(startFrame) + 1;
    if (frameSpan <= 0 || frameSpan > 10'000'000) {
        return series;
    }
    const std::size_t count = static_cast<std::size_t>(frameSpan);
    series.samples.reserve(count);

    std::vector<float> measuredDists;
    measuredDists.reserve(count);

    // 0 = present & outside paint, 1 = present & inside paint, 2 = missing/unavailable.
    std::vector<std::uint8_t> paintA(count, 2u);
    std::vector<std::uint8_t> paintB(count, 2u);

    FrameTracks frameBuf;
    for (int fIdx = startFrame; fIdx <= endFrame; ++fIdx) {
        PairwiseSample sample;
        sample.frameIndex = fIdx;
        if (fetchFrame(fIdx, frameBuf)) {
            sample.timeSec = frameBuf.timeSec;
            const Track* ta = nullptr;
            const Track* tb = nullptr;
            for (const Track& tr : frameBuf.tracks) {
                if (!isPairwiseTrack(tr)) continue;
                const int sid = tr.selectionId();
                if (sid == playerAId) ta = &tr;
                else if (sid == playerBId) tb = &tr;
            }
            if (ta && series.labelA.empty()) series.labelA = defaultTrackLabel(*ta);
            if (tb && series.labelB.empty()) series.labelB = defaultTrackLabel(*tb);

            const std::size_t rel = static_cast<std::size_t>(fIdx - startFrame);
            if (ta) paintA[rel] = isInEitherPaint(ta->courtM) ? 1u : 0u;
            if (tb) paintB[rel] = isInEitherPaint(tb->courtM) ? 1u : 0u;

            if (ta && tb) {
                sample.valid     = true;
                sample.distM     = dist2D(ta->courtM, tb->courtM);
                sample.estimated = isEstimatedTrack(*ta) || isEstimatedTrack(*tb);
                if (series.minAnyM < 0.f || sample.distM < series.minAnyM) {
                    series.minAnyM = sample.distM;
                }
                if (sample.estimated) {
                    ++series.estimatedFrames;
                } else {
                    ++series.measuredFrames;
                    measuredDists.push_back(sample.distM);
                    if (series.minMeasuredM < 0.f || sample.distM < series.minMeasuredM) {
                        series.minMeasuredM = sample.distM;
                    }
                    if (series.maxMeasuredM < 0.f || sample.distM > series.maxMeasuredM) {
                        series.maxMeasuredM = sample.distM;
                    }
                }
            }
        }
        series.samples.push_back(sample);
    }

    if (!measuredDists.empty()) {
        series.medianMeasuredM = medianInPlace(measuredDists);
    }

    // Detect interpretable geometric events (with debounce per kind)
    const int debounce = std::max(1, cfg_.eventDebounceFrames);
    int lastScreenFrame = -100000;
    int lastOpenFrame   = -100000;
    int lastPaintAFrame = -100000;
    int lastPaintBFrame = -100000;

    // 1) ScreenClose: one marker at the tightest distance inside each contiguous contact episode (<= screenThresh)
    {
        std::size_t k = 0;
        const std::size_t nS = series.samples.size();
        while (k < nS) {
            if (!series.samples[k].valid || series.samples[k].distM > screenThresh) { ++k; continue; }
            std::size_t bestIdx = k;
            std::size_t j = k;
            while (j < nS && series.samples[j].valid && series.samples[j].distM <= screenThresh + 0.15f) {
                if (series.samples[j].distM < series.samples[bestIdx].distM) bestIdx = j;
                ++j;
            }
            const PairwiseSample& best = series.samples[bestIdx];
            if ((best.frameIndex - lastScreenFrame) >= debounce) {
                series.events.push_back({best.frameIndex, best.timeSec, TacticalEventKind::ScreenClose,
                                         playerAId, best.distM});
                lastScreenFrame = best.frameIndex;
            }
            k = j;
        }
    }

    // 2) OpenLook: measured upward crossing past openThresh
    float prevMeasured = -1.f;
    for (std::size_t k = 0; k < series.samples.size(); ++k) {
        const PairwiseSample& cur = series.samples[k];
        if (!cur.valid || cur.estimated) {
            prevMeasured = -1.f;
            continue;
        }
        if (prevMeasured >= 0.f && prevMeasured < openThresh && cur.distM >= openThresh &&
            (cur.frameIndex - lastOpenFrame) >= debounce) {
            series.events.push_back({cur.frameIndex, cur.timeSec, TacticalEventKind::OpenLook,
                                     playerAId, cur.distM});
            lastOpenFrame = cur.frameIndex;
        }
        prevMeasured = cur.distM;
    }

    // 3) PaintEntry: transition from outside paint to >= paintHoldFrames consecutive frames inside paint
    // flags[k]: 0 = present & outside paint, 1 = present & inside paint, 2 = missing/unavailable
    const int hold = std::max(1, cfg_.paintHoldFrames);
    auto detectPaint = [&](const std::vector<std::uint8_t>& flags, int actorId, int& lastFrame) {
        int streak = 0;
        bool wasOutside = false;
        for (std::size_t k = 0; k < flags.size(); ++k) {
            const std::uint8_t st = flags[k];
            if (st == 2u) {
                streak = 0;
                continue;
            }
            if (st == 0u) {
                wasOutside = true;
                streak = 0;
                continue;
            }
            ++streak;
            if (wasOutside && streak == hold) {
                const std::size_t entryIdx = k + 1 - static_cast<std::size_t>(hold);
                const PairwiseSample& s = series.samples[entryIdx];
                if ((s.frameIndex - lastFrame) >= debounce) {
                    series.events.push_back({s.frameIndex, s.timeSec, TacticalEventKind::PaintEntry,
                                             actorId, s.valid ? s.distM : 0.f});
                    lastFrame = s.frameIndex;
                }
                wasOutside = false;
            }
        }
    };
    detectPaint(paintA, playerAId, lastPaintAFrame);
    detectPaint(paintB, playerBId, lastPaintBFrame);

    std::sort(series.events.begin(), series.events.end(),
              [](const TacticalEvent& a, const TacticalEvent& b) {
                  return a.frameIndex < b.frameIndex;
              });
    return series;
}

PairwiseSeries TacticalAnalyzer::buildPairwiseSeries(
    const std::vector<FrameTracks>& frames,
    int startFrame, int endFrame,
    int playerAId, int playerBId,
    float screenCloseM, float openLookM) const {
    if (frames.empty()) return {};
    const int lo = std::max(0, startFrame);
    const int hi = std::min(static_cast<int>(frames.size()) - 1, endFrame);
    auto provider = [&](int fIdx, FrameTracks& out) -> bool {
        if (fIdx < 0 || fIdx >= static_cast<int>(frames.size())) return false;
        out = frames[static_cast<std::size_t>(fIdx)];
        return true;
    };
    return buildPairwiseSeries(lo, hi, provider, playerAId, playerBId, screenCloseM, openLookM);
}

FrameTracks TacticalAnalyzer::applyOverrides(
    const FrameTracks& base,
    const std::vector<WhatIfOverride>& overrides) const {
    FrameTracks edited = base;
    if (overrides.empty()) return edited;
    if (!(std::isfinite(spec_.length) && spec_.length > 0.f &&
          std::isfinite(spec_.width) && spec_.width > 0.f)) {
        return edited;
    }

    const float maxX = spec_.length;
    const float maxY = spec_.width;

    for (Track& tr : edited.tracks) {
        const int sid = tr.selectionId();
        for (const WhatIfOverride& ov : overrides) {
            if (ov.selectionId != sid) continue;
            if (!std::isfinite(ov.editedM.x) || !std::isfinite(ov.editedM.y)) continue;
            tr.courtM.x = std::max(0.f, std::min(maxX, ov.editedM.x));
            tr.courtM.y = std::max(0.f, std::min(maxY, ov.editedM.y));
            tr.onCourt         = true;
            tr.visible         = true;
            tr.occluded        = false;
            tr.replayEstimated = false;
            tr.recoveredFoot   = false;
            tr.lostSec         = 0.f;
            break;
        }
    }
    return edited;
}

} // namespace bv
