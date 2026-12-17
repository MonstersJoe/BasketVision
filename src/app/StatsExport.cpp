#include "app/StatsExport.h"

#include "analysis/MetricEngine.h"
#include "app/JsonSaxUtil.h"
#include "core/FrameCache.h"
#include "core/PathUtil.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bv {
namespace {

inline double safeFinite(double v) {
    if (!std::isfinite(v)) return 0.0;
    return (v == 0.0) ? 0.0 : v;
}

inline bool isFinitePt(const glm::vec2& p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

inline std::uint64_t makePairKey(int a, int b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
}

const char* teamTag(Team t) {
    if (t == Team::A) return "A";
    if (t == Team::B) return "B";
    return "UNK";
}

const char* segmentKindName(SegmentKind kind) {
    switch (kind) {
        case SegmentKind::Possession:   return "Possession";
        case SegmentKind::Transition:   return "Transition";
        case SegmentKind::FreeThrow:    return "FreeThrow";
        case SegmentKind::DeadBall:     return "DeadBall";
        case SegmentKind::SecondChance: return "SecondChance";
        default:                        return "Possession";
    }
}

std::string padTwoDigits(int n) {
    return (n >= 0 && n < 10 ? "0" : "") + std::to_string(n);
}

std::string segmentLabel(const TacticalSegment& seg) {
    if (seg.possessionId > 0) return "P" + padTwoDigits(seg.possessionId);
    return "S" + padTwoDigits(seg.index + 1);
}

std::string stemOfPath(const std::string& p) {
    const std::size_t slash = p.find_last_of("/\\");
    const std::string name  = (slash == std::string::npos) ? p : p.substr(slash + 1);
    const std::size_t dot   = name.find_last_of('.');
    return (dot == std::string::npos || dot == 0) ? name : name.substr(0, dot);
}

std::string utcNowIso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    char buf[32];
    const std::size_t n = std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return (n > 0) ? std::string(buf, n) : std::string("1970-01-01T00:00:00Z");
}

std::string toUpperAscii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return out;
}

std::string resolveHalfName(int frameIndex, int q3StartFrame,
                            const std::vector<DirectionSpan>& spans,
                            const std::string& quarterName) {
    if (q3StartFrame >= 0) return (frameIndex >= q3StartFrame) ? "H2" : "H1";
    if (spans.size() >= 2u && spans[1].startFrame > 0) {
        return (frameIndex >= spans[1].startFrame) ? "H2" : "H1";
    }
    const std::string q = toUpperAscii(quarterName);
    if (q.rfind("Q3", 0) == 0 || q.rfind("Q4", 0) == 0 || q.rfind("OT", 0) == 0 || q == "H2") {
        return "H2";
    }
    return "H1";
}

// Evaluate offensive zone membership in the MetricEngine attacking coordinate frame
// (matches MetricEngine.cpp paint & three-point definitions with zero hardcoded constants).
void classifyOffensiveZones(const glm::vec2& courtM, bool metricFlag, const CourtSpec& spec,
                            bool& outInPaint, bool& outInThree, bool& outInCorner) {
    outInPaint = outInThree = outInCorner = false;
    if (!isFinitePt(courtM) || !(spec.length > 0.f && spec.width > 0.f)) return;

    const double L = static_cast<double>(spec.length);
    const double W = static_cast<double>(spec.width);
    const double px = metricFlag ? static_cast<double>(courtM.x) : (L - static_cast<double>(courtM.x));
    const double py = metricFlag ? static_cast<double>(courtM.y) : (W - static_cast<double>(courtM.y));

    const double halfW       = W * 0.5;
    const double halfL       = L * 0.5;
    const double paintHalf   = static_cast<double>(spec.paintWidth) * 0.5;
    const double pDepth      = static_cast<double>(spec.paintDepth);
    const double hoopX       = static_cast<double>(spec.rimToBaseline);
    const double radius      = static_cast<double>(spec.threeRadius);
    const double cornerLimit = halfW - static_cast<double>(spec.cornerThreeDist);
    const double lateral     = std::abs(py - halfW);

    outInPaint = (px >= 0.0 && px <= pDepth && lateral <= paintHalf);

    // Restrict three-point and corner-three occupancy to the attacking frontcourt (px <= L/2).
    if (px >= 0.0 && px <= halfL) {
        const double dx = px - hoopX;
        const bool outsideArc = std::sqrt(dx * dx + lateral * lateral) >= radius;
        const bool outsideCornerLine = (cornerLimit > 0.0 && lateral >= cornerLimit);
        outInThree = outsideCornerLine || outsideArc;

        if (outsideCornerLine && radius > 0.0) {
            const double radDiff = radius * radius - cornerLimit * cornerLimit;
            const double xJunction = hoopX + (radDiff > 0.0 ? std::sqrt(radDiff) : 0.0);
            outInCorner = (px <= xJunction);
        }
    }
}

int detectBallCarrier(const FrameTracks& normFrame, const TacticalConfig& tcfg) {
    if (!normFrame.ball.has_value() || !isFinitePt(normFrame.ball->courtM)) return -1;
    const ReplayBall& b = *normFrame.ball;
    if (b.source == BallSource::CarrierHold && b.carrierSelectionId >= 0) {
        return b.carrierSelectionId;
    }
    const Track* best1 = nullptr;
    float d1 = std::numeric_limits<float>::infinity();
    float d2 = std::numeric_limits<float>::infinity();
    for (const Track& tr : normFrame.tracks) {
        if (!isFinitePt(tr.courtM)) continue;
        const float d = glm::distance(tr.courtM, b.courtM);
        if (d < d1) {
            d2    = d1;
            d1    = d;
            best1 = &tr;
        } else if (d < d2) {
            d2 = d;
        }
    }
    if (!best1 || d1 > tcfg.ballOwnerMaxRadiusM) return -1;
    if (d1 <= tcfg.ballOwnerRadiusM || !std::isfinite(d2) || (d2 - d1) >= tcfg.ballOwnerMinMarginM) {
        return best1->selectionId();
    }
    return -1;
}

class GameDateSax final : public sax::FastSaxHandler {
public:
    std::string gameDate;

    bool start_object() override { ++depth_; return true; }
    bool end_object() override   { --depth_; return true; }
    bool start_array() override  { ++depth_; return true; }
    bool end_array() override    { --depth_; return true; }
    bool key(std::string_view k) override {
        if (depth_ == 1) topKey_.assign(k.data(), k.size());
        return true;
    }
    bool string_val(std::string_view v) override {
        if (depth_ == 1 && topKey_ == "gameDate") gameDate.assign(v.data(), v.size());
        return true;
    }

private:
    int         depth_ = 0;
    std::string topKey_;
};

std::string readMatchGameDate(const std::string& cacheDir) {
    if (cacheDir.empty()) return {};
    std::string bytes;
    if (!sax::readJsonFileBytes(cacheDir + "/match.json", bytes)) return {};
    GameDateSax handler;
    if (!sax::parseJson(bytes, handler)) return {};
    return handler.gameDate;
}

struct TeamMetricSums {
    int    frames          = 0;
    double sumWidthM       = 0.0;
    double sumDepthM       = 0.0;
    double sumAreaM2       = 0.0;
    double sumSpacingM     = 0.0;
    double sumCompactnessM = 0.0;
    double sumPaintCount   = 0.0;
    double sumThreeCount   = 0.0;

    void add(const TeamMetrics& m) {
        if (!m.valid) return;
        ++frames;
        sumWidthM       += safeFinite(m.width);
        sumDepthM       += safeFinite(m.depth);
        sumAreaM2       += safeFinite(m.area);
        sumSpacingM     += safeFinite(m.spacing);
        sumCompactnessM += safeFinite(m.compactness);
        sumPaintCount   += static_cast<double>(m.paintCount);
        sumThreeCount   += static_cast<double>(m.threeCount);
    }
};

struct TeamAccum {
    int            offenseSegments      = 0;
    int            transitionSegments   = 0;
    int            secondChanceSegments = 0;
    int            freeThrowSegments    = 0;
    double         offenseSec           = 0.0;
    TeamMetricSums offSums; // Offensive live frames (matches segments/openLook/paint/three parity)
    TeamMetricSums allSums; // Fallback only when offSums.frames == 0
    int            matchupFrames        = 0;
    int            openLookFrames       = 0;
    double         sumNearestDefM       = 0.0;
    int            nearestDefSamples    = 0;
};

struct SegAccum {
    int    trustedFrames     = 0;
    int    ballFrames        = 0;
    int    metricFrames      = 0;
    double sumWidthM         = 0.0;
    double sumDepthM         = 0.0;
    double sumAreaM2         = 0.0;
    double sumSpacingM       = 0.0;
    double sumCompactnessM   = 0.0;
    double sumPaintCount     = 0.0;
    double sumThreeCount     = 0.0;
    int    matchupFrames     = 0;
    int    openLookFrames    = 0;
    double sumNearestDefM    = 0.0;
    int    nearestDefSamples = 0;
    int    peakFrame         = -1;
    double bestPeakScore     = -1e18;
    std::unordered_map<int, int> presenceA;
    std::unordered_map<int, int> presenceB;
    std::unordered_map<int, int> carrierAll;
    std::unordered_map<int, int> carrierOff;
};

struct SpeedSample {
    int       frameIndex = -1;
    double    timeSec    = 0.0;
    glm::vec2 pos{0.f, 0.f};
};

struct PlayerQuarterAccum {
    int    activeFrames    = 0;
    double distanceM       = 0.0;
    int    sprintCount     = 0;
    int    ballCarryFrames = 0;
    int    offDefSamples   = 0;
    int    openLookFrames  = 0;
};

struct PlayerAccum {
    int         selectionId       = -1;
    int         teamVotesA        = 0;
    int         teamVotesB        = 0;
    std::string jersey;
    int         activeFrames      = 0;
    double      distanceM         = 0.0;
    double      maxSpeedMps       = 0.0;
    int         sprintCount       = 0;
    int         paintFrames       = 0;
    int         threeFrames       = 0;
    int         cornerFrames      = 0;
    int         ballCarryFrames   = 0;
    int         offenseFrames     = 0;
    int         openLookFrames    = 0;
    int         nearestDefSamples = 0;
    double      sumNearestDefM    = 0.0;

    int         lastFrame         = -100000;
    double      lastTimeSec       = 0.0;
    glm::vec2   lastPos{0.f, 0.f};
    bool        inSprint          = false;
    double      sprintStartSec    = 0.0;
    int         sprintQuarterIdx  = 0;
    std::deque<SpeedSample>        speedWin;
    std::vector<PlayerQuarterAccum> byQuarter;

    void finishSprint(double endTimeSec, double minDurSec) {
        if (!inSprint) return;
        if ((endTimeSec - sprintStartSec) >= minDurSec) {
            ++sprintCount;
            if (sprintQuarterIdx >= 0 &&
                static_cast<std::size_t>(sprintQuarterIdx) < byQuarter.size()) {
                ++byQuarter[static_cast<std::size_t>(sprintQuarterIdx)].sprintCount;
            }
        }
        inSprint = false;
    }

    Team resolvedTeam() const {
        if (teamVotesA == 0 && teamVotesB == 0) return Team::Unknown;
        return (teamVotesA >= teamVotesB) ? Team::A : Team::B;
    }
};

struct MatchupAccum {
    int    offenseSid       = -1;
    int    defenderSid      = -1;
    Team   offenseTeam      = Team::Unknown;
    Team   defenderTeam     = Team::Unknown;
    int    sharedFrames     = 0;
    double sumDistM         = 0.0;
    double minDistM         = std::numeric_limits<double>::infinity();
    int    tightestFrame    = -1;
    int    openLookFrames   = 0;
    int    screenCloseCount = 0;
    int    paintEntryCount  = 0;

    int    lastFrameSeen    = -100000;
    bool   inScreenEpisode  = false;
    int    bestScreenFrame  = -1;
    float  bestScreenDist   = std::numeric_limits<float>::infinity();
    int    lastScreenFrame  = -100000;

    bool   wasOutsidePaint  = false;
    int    paintStreak      = 0;
    int    lastPaintFrame   = -100000;

    static constexpr std::size_t kSampleCap = 64u;
    std::array<int, kSampleCap>  sampleBuf{};
    std::size_t                  sampleCount  = 0u;
    int                          sampleStride = 1;
    int                          sampleTick   = 0;

    void recordSampleFrame(int f) {
        const int tick = sampleTick++;
        if ((tick % sampleStride) != 0) return;
        if (sampleCount >= kSampleCap) {
            std::size_t w = 0u;
            for (std::size_t r = 0u; r < sampleCount; r += 2u) {
                sampleBuf[w++] = sampleBuf[r];
            }
            sampleCount = w;
            if (sampleStride <= (1 << 29)) sampleStride *= 2;
            if ((tick % sampleStride) != 0) return;
        }
        sampleBuf[sampleCount++] = f;
    }

    void finishScreenEpisode(int debounce) {
        if (!inScreenEpisode) return;
        if ((bestScreenFrame - lastScreenFrame) >= debounce) {
            ++screenCloseCount;
            lastScreenFrame = bestScreenFrame;
        }
        inScreenEpisode = false;
    }
};

} // namespace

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
    const StatsExportConfig& cfg) {
    StatsIndex idx;
    idx.schemaVersion = 1;
    idx.exportedAtUtc = utcNowIso8601();
    idx.match         = matchInfo;

    const int totalFrames = (matchInfo.totalFrames > 0)
                                ? matchInfo.totalFrames
                                : static_cast<int>(summaries.size());
    const double fps = (std::isfinite(matchInfo.fps) && matchInfo.fps > 0.0) ? matchInfo.fps : 30.0;
    const double dt  = 1.0 / fps;
    idx.match.fps         = fps;
    idx.match.totalFrames = std::max(0, totalFrames);
    idx.match.durationSec = (std::isfinite(matchInfo.durationSec) && matchInfo.durationSec > 0.0)
                                ? matchInfo.durationSec
                                : (static_cast<double>(idx.match.totalFrames) * dt);
    if (idx.match.quarters.empty()) {
        idx.match.quarters.push_back({"CLIP", 0, std::max(0, idx.match.totalFrames - 1)});
    }
    const std::vector<MatchQuarter>& quarters = idx.match.quarters;
    const std::size_t nQuarters = quarters.size();
    const std::size_t nFrames   = static_cast<std::size_t>(idx.match.totalFrames);

    std::vector<int>          segIdxOfFrame(nFrames, -1);
    std::vector<std::uint8_t> isDeadBall(nFrames, 0u);
    std::vector<int>          quarterOfFrame(nFrames, 0);

    for (std::size_t q = 0; q < nQuarters; ++q) {
        const int lo = std::max(0, quarters[q].startFrame);
        const int hi = std::min(idx.match.totalFrames - 1, quarters[q].endFrame);
        for (int f = lo; f <= hi; ++f) {
            quarterOfFrame[static_cast<std::size_t>(f)] = static_cast<int>(q);
        }
    }

    TeamAccum accA, accB;
    std::vector<SegAccum> segAccs(segments.size());
    for (std::size_t si = 0; si < segments.size(); ++si) {
        const TacticalSegment& s = segments[si];
        const int lo = std::max(0, s.startFrame);
        const int hi = std::min(idx.match.totalFrames - 1, s.endFrame);
        for (int f = lo; f <= hi; ++f) {
            segIdxOfFrame[static_cast<std::size_t>(f)] = static_cast<int>(si);
            if (s.kind == SegmentKind::DeadBall) isDeadBall[static_cast<std::size_t>(f)] = 1u;
        }
        const double segDur = (s.endSec > s.startSec)
                                  ? (s.endSec - s.startSec)
                                  : (s.endFrame >= s.startFrame
                                         ? static_cast<double>(s.endFrame - s.startFrame + 1) * dt
                                         : 0.0);
        TeamAccum* ta = (s.offenseTeam == Team::A) ? &accA
                      : (s.offenseTeam == Team::B) ? &accB : nullptr;
        if (ta && s.kind != SegmentKind::DeadBall) {
            ta->offenseSec += segDur;
            if (s.kind == SegmentKind::Possession)        ++ta->offenseSegments;
            else if (s.kind == SegmentKind::Transition)   ++ta->transitionSegments;
            else if (s.kind == SegmentKind::SecondChance) ++ta->secondChanceSegments;
            else if (s.kind == SegmentKind::FreeThrow)    ++ta->freeThrowSegments;
        }
    }

    MetricEngine metricEng(spec);
    metricEng.resetDistance();
    const TacticalConfig& tcfg = tactical.config();
    const int   debounce      = std::max(1, tcfg.eventDebounceFrames);
    const int   paintHold     = std::max(1, tcfg.paintHoldFrames);
    const float screenThresh  = tcfg.screenCloseM;
    const float screenRelease = tcfg.screenCloseM + cfg.screenReleaseSlackM;

    std::unordered_map<int, PlayerAccum>             playerMap;
    std::unordered_map<std::uint64_t, MatchupAccum>  matchupMap;
    playerMap.reserve(32);
    matchupMap.reserve(128);

    int trustedCount          = 0;
    int liveTrustedCount      = 0;
    int deadTrustedCount      = 0;
    int rawBallLiveCount      = 0;
    int resolvedBallLiveCount = 0;

    FrameTracks rawFrame;
    FrameTracks normFrame;
    std::vector<int> seenSids;
    seenSids.reserve(16);

    for (int f = 0; f < idx.match.totalFrames; ++f) {
        const std::size_t uf = static_cast<std::size_t>(f);
        const bool trusted = (uf < summaries.size()) && summaries[uf].calibTrusted;
        if (!trusted) continue;
        ++trustedCount;

        const bool dead = (isDeadBall[uf] != 0u);
        if (dead) ++deadTrustedCount;
        else      ++liveTrustedCount;

        if (!fetchReplayFrame || !fetchReplayFrame(f, rawFrame)) continue;
        filterStage2DisplayTracks(rawFrame, normFrame);
        normFrame.frameIndex = f;
        if (!std::isfinite(normFrame.timeSec) || normFrame.timeSec < 0.0) {
            normFrame.timeSec = static_cast<double>(f) * dt;
        }
        const double frameTime = normFrame.timeSec;
        const bool hasBall = normFrame.ball.has_value() && isFinitePt(normFrame.ball->courtM);
        if (!dead && hasBall) {
            ++resolvedBallLiveCount;
            if (normFrame.ball->source == BallSource::Measured) ++rawBallLiveCount;
        }

        int cntA = 0;
        int cntB = 0;
        for (const Track& tr : normFrame.tracks) {
            if (tr.team == Team::A) ++cntA;
            else if (tr.team == Team::B) ++cntB;
        }

        const int segIdx = segIdxOfFrame[uf];
        if (segIdx >= 0) {
            SegAccum& sa = segAccs[static_cast<std::size_t>(segIdx)];
            ++sa.trustedFrames;
            if (hasBall) ++sa.ballFrames;
            seenSids.clear();
            for (const Track& tr : normFrame.tracks) {
                const int sid = tr.selectionId();
                if (std::find(seenSids.begin(), seenSids.end(), sid) != seenSids.end()) continue;
                seenSids.push_back(sid);
                if (tr.team == Team::A) ++sa.presenceA[sid];
                else if (tr.team == Team::B) ++sa.presenceB[sid];
            }
            if (dead) {
                const TacticalSegment& seg = segments[static_cast<std::size_t>(segIdx)];
                const double mid   = 0.5 * static_cast<double>(seg.startFrame + seg.endFrame);
                const double score = (hasBall ? 100.0 : 0.0) + 10.0 * static_cast<double>(cntA + cntB) -
                                     1e-3 * std::abs(static_cast<double>(f) - mid);
                if (score > sa.bestPeakScore) {
                    sa.bestPeakScore = score;
                    sa.peakFrame     = f;
                }
                continue;
            }
        } else if (dead) {
            continue;
        }

        const bool fallbackPosX = fallbackTeamAPosX ? fallbackTeamAPosX(f) : true;
        const bool metricFlagA  = tactical.metricEngineFlagForTeamA(f, fallbackPosX);
        const TeamMetrics mA    = metricEng.team(normFrame, Team::A, metricFlagA);
        const TeamMetrics mB    = metricEng.team(normFrame, Team::B, !metricFlagA);

        Team frameOffTeam = Team::Unknown;
        if (segIdx >= 0) frameOffTeam = segments[static_cast<std::size_t>(segIdx)].offenseTeam;

        const std::vector<MatchupLink> links = tactical.computeMatchups(normFrame, frameOffTeam);
        if (frameOffTeam == Team::Unknown && !links.empty()) {
            frameOffTeam = links.front().offenseTeam;
        }

        accA.allSums.add(mA);
        accB.allSums.add(mB);
        if (frameOffTeam == Team::A)      accA.offSums.add(mA);
        else if (frameOffTeam == Team::B) accB.offSums.add(mB);

        bool   anyOpenLook = false;
        double linkDistSum = 0.0;
        for (const MatchupLink& lk : links) {
            const double d = safeFinite(lk.distM);
            linkDistSum += d;
            if (lk.openLook) anyOpenLook = true;

            const std::uint64_t pk = makePairKey(lk.offenseId, lk.defenseId);
            MatchupAccum& ma = matchupMap[pk];
            if (ma.sharedFrames == 0) {
                ma.offenseSid   = lk.offenseId;
                ma.defenderSid  = lk.defenseId;
                ma.offenseTeam  = lk.offenseTeam;
                ma.defenderTeam = (lk.offenseTeam == Team::A) ? Team::B : Team::A;
            }
            if (f > ma.lastFrameSeen + 1) {
                ma.finishScreenEpisode(debounce);
                ma.paintStreak = 0;
            }
            ++ma.sharedFrames;
            ma.sumDistM += d;
            if (d < ma.minDistM) {
                ma.minDistM      = d;
                ma.tightestFrame = f;
            }
            if (lk.openLook) ++ma.openLookFrames;
            ma.recordSampleFrame(f);

            if (!ma.inScreenEpisode) {
                if (lk.distM <= screenThresh) {
                    ma.inScreenEpisode = true;
                    ma.bestScreenFrame = f;
                    ma.bestScreenDist  = lk.distM;
                }
            } else {
                if (lk.distM <= screenRelease) {
                    if (lk.distM < ma.bestScreenDist) {
                        ma.bestScreenDist  = lk.distM;
                        ma.bestScreenFrame = f;
                    }
                } else {
                    ma.finishScreenEpisode(debounce);
                }
            }

            if (tactical.isInEitherPaint(lk.offenseM)) {
                ++ma.paintStreak;
                if (ma.wasOutsidePaint && ma.paintStreak == paintHold) {
                    const int entryF = f - paintHold + 1;
                    if ((entryF - ma.lastPaintFrame) >= debounce) {
                        ++ma.paintEntryCount;
                        ma.lastPaintFrame = entryF;
                    }
                    ma.wasOutsidePaint = false;
                }
            } else {
                ma.wasOutsidePaint = true;
                ma.paintStreak     = 0;
            }
            ma.lastFrameSeen = f;
        }

        if (!links.empty()) {
            TeamAccum* offAcc = (frameOffTeam == Team::A) ? &accA
                              : (frameOffTeam == Team::B) ? &accB : nullptr;
            if (offAcc) {
                ++offAcc->matchupFrames;
                if (anyOpenLook) ++offAcc->openLookFrames;
                offAcc->sumNearestDefM    += linkDistSum;
                offAcc->nearestDefSamples += static_cast<int>(links.size());
            }
        }

        const int carrierSid = detectBallCarrier(normFrame, tcfg);
        Team carrierTeam = Team::Unknown;
        if (carrierSid >= 0) {
            for (const Track& tr : normFrame.tracks) {
                if (tr.selectionId() == carrierSid) {
                    carrierTeam = tr.team;
                    break;
                }
            }
        }

        if (segIdx >= 0) {
            const TacticalSegment& seg = segments[static_cast<std::size_t>(segIdx)];
            SegAccum& sa = segAccs[static_cast<std::size_t>(segIdx)];
            const TeamMetrics* segM = (seg.offenseTeam == Team::A) ? &mA
                                    : (seg.offenseTeam == Team::B) ? &mB : nullptr;
            if (segM && segM->valid) {
                ++sa.metricFrames;
                sa.sumWidthM       += safeFinite(segM->width);
                sa.sumDepthM       += safeFinite(segM->depth);
                sa.sumAreaM2       += safeFinite(segM->area);
                sa.sumSpacingM     += safeFinite(segM->spacing);
                sa.sumCompactnessM += safeFinite(segM->compactness);
                sa.sumPaintCount   += static_cast<double>(segM->paintCount);
                sa.sumThreeCount   += static_cast<double>(segM->threeCount);
            }
            if (!links.empty()) {
                ++sa.matchupFrames;
                if (anyOpenLook) ++sa.openLookFrames;
                sa.sumNearestDefM    += linkDistSum;
                sa.nearestDefSamples += static_cast<int>(links.size());
            }
            if (carrierSid >= 0) {
                ++sa.carrierAll[carrierSid];
                if (seg.offenseTeam != Team::Unknown && carrierTeam == seg.offenseTeam) {
                    ++sa.carrierOff[carrierSid];
                }
            }
            const double mid = 0.5 * static_cast<double>(seg.startFrame + seg.endFrame);
            const double peakScore =
                (hasBall ? 1000.0 : 0.0) +
                ((segM && segM->valid) ? 500.0 : 0.0) +
                (anyOpenLook ? 200.0 : 0.0) +
                50.0 * static_cast<double>(cntA + cntB) +
                ((segM && segM->valid) ? 10.0 * safeFinite(segM->spacing) : 0.0) -
                1e-3 * std::abs(static_cast<double>(f) - mid);
            if (peakScore > sa.bestPeakScore) {
                sa.bestPeakScore = peakScore;
                sa.peakFrame     = f;
            }
        }

        const int qIdx = quarterOfFrame[uf];
        seenSids.clear();
        for (const Track& tr : normFrame.tracks) {
            if (tr.team != Team::A && tr.team != Team::B) continue;
            if (!isFinitePt(tr.courtM)) continue;
            const int sid = tr.selectionId();
            if (std::find(seenSids.begin(), seenSids.end(), sid) != seenSids.end()) continue;
            seenSids.push_back(sid);

            PlayerAccum& pa = playerMap[sid];
            if (pa.activeFrames == 0) {
                pa.selectionId = sid;
                pa.byQuarter.resize(nQuarters);
            }
            if (tr.team == Team::A) ++pa.teamVotesA;
            else                    ++pa.teamVotesB;
            if (pa.jersey.empty() && !tr.jerseyNumber.empty()) {
                pa.jersey = tr.jerseyNumber;
            }
            ++pa.activeFrames;
            PlayerQuarterAccum& qa = pa.byQuarter[static_cast<std::size_t>(qIdx)];
            ++qa.activeFrames;

            const int df = f - pa.lastFrame;
            const double elapsed = (df > 0 && frameTime > pa.lastTimeSec)
                                       ? (frameTime - pa.lastTimeSec)
                                       : (df > 0 ? static_cast<double>(df) * dt : 0.0);
            const bool contiguous = (df > 0 && df <= 3 && elapsed > 0.0 && elapsed <= 0.25 &&
                                     cfg.motionLimits.allows(pa.lastPos, tr.courtM, elapsed));
            if (contiguous) {
                const double stepM = static_cast<double>(glm::distance(pa.lastPos, tr.courtM));
                if (std::isfinite(stepM)) {
                    pa.distanceM += stepM;
                    qa.distanceM += stepM;
                }
            } else {
                pa.finishSprint(pa.lastTimeSec, static_cast<double>(cfg.sprintMinDurationSec));
                pa.speedWin.clear();
            }
            pa.speedWin.push_back({f, frameTime, tr.courtM});
            while (pa.speedWin.size() > 2u &&
                   (frameTime - pa.speedWin[1].timeSec) >= static_cast<double>(cfg.speedWindowSec)) {
                pa.speedWin.pop_front();
            }
            const double span = frameTime - pa.speedWin.front().timeSec;
            if (span >= static_cast<double>(cfg.minSpeedWindowSec)) {
                const double rawSpd =
                    static_cast<double>(glm::distance(tr.courtM, pa.speedWin.front().pos)) / span;
                const double spd =
                    std::min(static_cast<double>(cfg.motionLimits.maxSpeedMps), safeFinite(rawSpd));
                if (spd > pa.maxSpeedMps) pa.maxSpeedMps = spd;
                if (!pa.inSprint) {
                    if (spd >= static_cast<double>(cfg.sprintStartMps)) {
                        pa.inSprint         = true;
                        pa.sprintStartSec   = frameTime;
                        pa.sprintQuarterIdx = qIdx;
                    }
                } else if (spd < static_cast<double>(cfg.sprintStopMps)) {
                    pa.finishSprint(pa.lastTimeSec, static_cast<double>(cfg.sprintMinDurationSec));
                }
            }
            pa.lastFrame   = f;
            pa.lastTimeSec = frameTime;
            pa.lastPos     = tr.courtM;

            if (sid == carrierSid) {
                ++pa.ballCarryFrames;
                ++qa.ballCarryFrames;
            }

            if (tr.team == frameOffTeam) {
                ++pa.offenseFrames;
                const bool trFlag = (tr.team == Team::A) ? metricFlagA : !metricFlagA;
                bool inPaint = false, inThree = false, inCorner = false;
                classifyOffensiveZones(tr.courtM, trFlag, spec, inPaint, inThree, inCorner);
                if (inPaint)  ++pa.paintFrames;
                if (inThree)  ++pa.threeFrames;
                if (inCorner) ++pa.cornerFrames;

                const bool hasOpp = (tr.team == Team::A) ? (cntB > 0) : (cntA > 0);
                if (hasOpp) {
                    const PlayerMetrics pm = metricEng.player(normFrame, sid, trFlag);
                    if (std::isfinite(pm.distToNearestOpp)) {
                        const double oppD = static_cast<double>(pm.distToNearestOpp);
                        pa.sumNearestDefM += oppD;
                        ++pa.nearestDefSamples;
                        ++qa.offDefSamples;
                        if (pm.distToNearestOpp >= tcfg.openThresholdM) {
                            ++pa.openLookFrames;
                            ++qa.openLookFrames;
                        }
                    }
                }
            }
        }
    }

    for (auto& kv : playerMap) {
        kv.second.finishSprint(kv.second.lastTimeSec, static_cast<double>(cfg.sprintMinDurationSec));
    }
    for (auto& kv : matchupMap) {
        kv.second.finishScreenEpisode(debounce);
    }

    auto jerseyOf = [&](int sid) -> std::string {
        const auto it = playerMap.find(sid);
        return (it != playerMap.end()) ? it->second.jersey : std::string();
    };

    const bool useBallStats = (ballStats.totalFrames > 0);
    idx.quality.totalFrames    = idx.match.totalFrames;
    idx.quality.trustedFrames  = useBallStats ? ballStats.trustedFrames : trustedCount;
    idx.quality.trustedPct     = idx.quality.totalFrames > 0
                                     ? (100.0 * static_cast<double>(idx.quality.trustedFrames) /
                                        static_cast<double>(idx.quality.totalFrames))
                                     : 0.0;
    idx.quality.liveFrames     = useBallStats ? ballStats.liveFrames : liveTrustedCount;
    idx.quality.deadBallFrames = useBallStats ? ballStats.deadBallFrames : deadTrustedCount;
    const int rawBallNum = useBallStats ? ballStats.rawLiveBallFrames : rawBallLiveCount;
    const int resBallNum = useBallStats ? ballStats.resolvedLiveBallFrames : resolvedBallLiveCount;
    idx.quality.rawBallCovPct = idx.quality.liveFrames > 0
                                    ? (100.0 * static_cast<double>(rawBallNum) /
                                       static_cast<double>(idx.quality.liveFrames))
                                    : 0.0;
    idx.quality.resolvedBallCovPct = idx.quality.liveFrames > 0
                                         ? (100.0 * static_cast<double>(resBallNum) /
                                            static_cast<double>(idx.quality.liveFrames))
                                         : 0.0;
    idx.quality.deadBallOverlap  = ballAudit.deadBallOverlap;
    idx.quality.untrustedOverlap = ballAudit.untrustedOverlap;
    idx.quality.jumpsOver35m     = ballAudit.jumpsOver35m;

    auto finishTeam = [](const TeamAccum& a, const std::string& code) -> StatsTeamSummary {
        StatsTeamSummary t;
        t.code                 = code;
        const TeamMetricSums& chosen = (a.offSums.frames > 0) ? a.offSums : a.allSums;
        t.liveFrames           = chosen.frames;
        t.offenseSegments      = a.offenseSegments;
        t.transitionSegments   = a.transitionSegments;
        t.secondChanceSegments = a.secondChanceSegments;
        t.freeThrowSegments    = a.freeThrowSegments;
        t.offenseSec           = safeFinite(a.offenseSec);
        if (chosen.frames > 0) {
            const double inv = 1.0 / static_cast<double>(chosen.frames);
            t.meanWidthM       = safeFinite(chosen.sumWidthM * inv);
            t.meanDepthM       = safeFinite(chosen.sumDepthM * inv);
            t.meanAreaM2       = safeFinite(chosen.sumAreaM2 * inv);
            t.meanSpacingM     = safeFinite(chosen.sumSpacingM * inv);
            t.meanCompactnessM = safeFinite(chosen.sumCompactnessM * inv);
            t.meanPaintCount   = safeFinite(chosen.sumPaintCount * inv);
            t.meanThreeCount   = safeFinite(chosen.sumThreeCount * inv);
        }
        t.openLookFramePct = a.matchupFrames > 0
                                 ? safeFinite(100.0 * static_cast<double>(a.openLookFrames) /
                                              static_cast<double>(a.matchupFrames))
                                 : 0.0;
        t.meanNearestDefM  = a.nearestDefSamples > 0
                                 ? safeFinite(a.sumNearestDefM / static_cast<double>(a.nearestDefSamples))
                                 : 0.0;
        return t;
    };
    idx.teamA = finishTeam(accA, idx.match.teamA.empty() ? "A" : idx.match.teamA);
    idx.teamB = finishTeam(accB, idx.match.teamB.empty() ? "B" : idx.match.teamB);

    const std::vector<DirectionSpan>& dirSpans = tactical.directionSpans();
    idx.segments.reserve(segments.size());
    for (std::size_t si = 0; si < segments.size(); ++si) {
        const TacticalSegment& s = segments[si];
        const SegAccum& sa       = segAccs[si];
        StatsSegmentRecord rec;
        rec.segId        = s.index;
        rec.possessionId = s.possessionId;
        rec.label        = segmentLabel(s);
        rec.kind         = segmentKindName(s.kind);
        rec.offenseTeam  = teamTag(s.offenseTeam);
        rec.offenseCode  = (s.offenseTeam == Team::A) ? idx.teamA.code
                         : (s.offenseTeam == Team::B) ? idx.teamB.code : std::string();
        rec.startFrame   = s.startFrame;
        rec.endFrame     = s.endFrame;
        const int midF   = (s.startFrame + s.endFrame) / 2;
        rec.peakFrame    = (sa.peakFrame >= 0) ? sa.peakFrame : midF;
        rec.startSec     = safeFinite(s.startSec);
        rec.endSec       = safeFinite(s.endSec);
        rec.durationSec  = safeFinite((s.endSec > s.startSec)
                                          ? (s.endSec - s.startSec)
                                          : (s.endFrame >= s.startFrame
                                                 ? static_cast<double>(s.endFrame - s.startFrame + 1) * dt
                                                 : 0.0));
        const int clampedMid = (idx.match.totalFrames > 0)
                                   ? std::clamp(midF, 0, idx.match.totalFrames - 1)
                                   : 0;
        const int qMid = !quarterOfFrame.empty()
                             ? quarterOfFrame[static_cast<std::size_t>(clampedMid)]
                             : 0;
        rec.quarter = quarters[static_cast<std::size_t>(qMid)].name;
        rec.half    = resolveHalfName(midF, idx.match.q3StartFrame, dirSpans, rec.quarter);

        rec.trustedFrames = sa.trustedFrames;
        rec.ballCovPct    = sa.trustedFrames > 0
                                ? safeFinite(100.0 * static_cast<double>(sa.ballFrames) /
                                             static_cast<double>(sa.trustedFrames))
                                : 0.0;
        if (sa.metricFrames > 0) {
            const double inv = 1.0 / static_cast<double>(sa.metricFrames);
            rec.widthM       = safeFinite(sa.sumWidthM * inv);
            rec.depthM       = safeFinite(sa.sumDepthM * inv);
            rec.areaM2       = safeFinite(sa.sumAreaM2 * inv);
            rec.spacingM     = safeFinite(sa.sumSpacingM * inv);
            rec.compactnessM = safeFinite(sa.sumCompactnessM * inv);
            rec.paintCount   = safeFinite(sa.sumPaintCount * inv);
            rec.threeCount   = safeFinite(sa.sumThreeCount * inv);
        }
        rec.openLookFrames  = sa.openLookFrames;
        rec.openLookPct     = sa.matchupFrames > 0
                                  ? safeFinite(100.0 * static_cast<double>(sa.openLookFrames) /
                                               static_cast<double>(sa.matchupFrames))
                                  : 0.0;
        rec.meanNearestDefM = sa.nearestDefSamples > 0
                                  ? safeFinite(sa.sumNearestDefM /
                                               static_cast<double>(sa.nearestDefSamples))
                                  : 0.0;

        const auto& cMap = !sa.carrierOff.empty() ? sa.carrierOff : sa.carrierAll;
        int bestSid = -1;
        int bestCnt = 0;
        for (const auto& kv : cMap) {
            if (kv.second > bestCnt || (kv.second == bestCnt && (bestSid < 0 || kv.first < bestSid))) {
                bestSid = kv.first;
                bestCnt = kv.second;
            }
        }
        rec.primaryCarrierSid    = bestSid;
        rec.primaryCarrierJersey = (bestSid >= 0) ? jerseyOf(bestSid) : std::string();

        const int minPres = std::max(
            1, std::min(cfg.maxSegmentMinPresenceF,
                        sa.trustedFrames / std::max(1, cfg.segmentPresenceDivisor)));
        auto collectOnCourt = [&](const std::unordered_map<int, int>& pres, std::vector<int>& dst) {
            for (const auto& kv : pres) {
                if (kv.second >= minPres) dst.push_back(kv.first);
            }
            std::sort(dst.begin(), dst.end());
        };
        collectOnCourt(sa.presenceA, rec.onCourtA);
        collectOnCourt(sa.presenceB, rec.onCourtB);
        idx.segments.push_back(std::move(rec));
    }

    idx.players.reserve(playerMap.size());
    for (const auto& kv : playerMap) {
        const PlayerAccum& pa = kv.second;
        const Team tm = pa.resolvedTeam();
        if (tm != Team::A && tm != Team::B) continue;

        StatsPlayerRecord pr;
        pr.selectionId     = pa.selectionId;
        pr.team            = teamTag(tm);
        pr.teamCode        = (tm == Team::A) ? idx.teamA.code : idx.teamB.code;
        pr.jersey          = pa.jersey;
        pr.activeFrames    = pa.activeFrames;
        pr.activeSec       = safeFinite(static_cast<double>(pa.activeFrames) * dt);
        pr.distanceM       = safeFinite(pa.distanceM);
        pr.speedMps        = pr.activeSec > 0.0 ? safeFinite(pr.distanceM / pr.activeSec) : 0.0;
        pr.maxSpeedMps     = safeFinite(pa.maxSpeedMps);
        pr.sprintCount     = pa.sprintCount;
        pr.ballCarrySec    = safeFinite(static_cast<double>(pa.ballCarryFrames) * dt);
        pr.offenseFrames   = pa.offenseFrames;
        if (pa.offenseFrames > 0) {
            const double invOff = 100.0 / static_cast<double>(pa.offenseFrames);
            pr.paintPct  = safeFinite(static_cast<double>(pa.paintFrames) * invOff);
            pr.threePct  = safeFinite(static_cast<double>(pa.threeFrames) * invOff);
            pr.cornerPct = safeFinite(static_cast<double>(pa.cornerFrames) * invOff);
        }
        pr.openLookFrames  = pa.openLookFrames;
        pr.openLookPct     = pa.nearestDefSamples > 0
                                 ? safeFinite(100.0 * static_cast<double>(pa.openLookFrames) /
                                              static_cast<double>(pa.nearestDefSamples))
                                 : 0.0;
        pr.meanNearestDefM = pa.nearestDefSamples > 0
                                 ? safeFinite(pa.sumNearestDefM /
                                              static_cast<double>(pa.nearestDefSamples))
                                 : 0.0;

        for (std::size_t q = 0; q < nQuarters && q < pa.byQuarter.size(); ++q) {
            const PlayerQuarterAccum& qa = pa.byQuarter[q];
            if (qa.activeFrames <= 0) continue;
            StatsPlayerQuarter pq;
            pq.quarter      = quarters[q].name;
            pq.half         = resolveHalfName(quarters[q].startFrame, idx.match.q3StartFrame,
                                              dirSpans, quarters[q].name);
            pq.activeSec    = safeFinite(static_cast<double>(qa.activeFrames) * dt);
            pq.distanceM    = safeFinite(qa.distanceM);
            pq.speedMps     = pq.activeSec > 0.0 ? safeFinite(pq.distanceM / pq.activeSec) : 0.0;
            pq.sprintCount  = qa.sprintCount;
            pq.ballCarrySec = safeFinite(static_cast<double>(qa.ballCarryFrames) * dt);
            pq.openLookPct  = qa.offDefSamples > 0
                                  ? safeFinite(100.0 * static_cast<double>(qa.openLookFrames) /
                                               static_cast<double>(qa.offDefSamples))
                                  : 0.0;
            pr.byQuarter.push_back(std::move(pq));
        }
        idx.players.push_back(std::move(pr));
    }
    std::sort(idx.players.begin(), idx.players.end(),
              [](const StatsPlayerRecord& a, const StatsPlayerRecord& b) {
                  if (a.team != b.team) return a.team < b.team;
                  if (a.activeFrames != b.activeFrames) return a.activeFrames > b.activeFrames;
                  return a.selectionId < b.selectionId;
              });

    const int maxSamples = std::max(1, cfg.maxMatchupSampleFrames);
    idx.matchups.reserve(matchupMap.size());
    for (const auto& kv : matchupMap) {
        const MatchupAccum& ma = kv.second;
        if (ma.sharedFrames <= 0) continue;
        StatsMatchupRecord mr;
        mr.offenseSid       = ma.offenseSid;
        mr.offenseTeam      = teamTag(ma.offenseTeam);
        mr.offenseJersey    = jerseyOf(ma.offenseSid);
        mr.defenderSid      = ma.defenderSid;
        mr.defenderTeam     = teamTag(ma.defenderTeam);
        mr.defenderJersey   = jerseyOf(ma.defenderSid);
        mr.sharedFrames     = ma.sharedFrames;
        mr.sharedSec        = safeFinite(static_cast<double>(ma.sharedFrames) * dt);
        mr.meanDistM        = safeFinite(ma.sumDistM / static_cast<double>(ma.sharedFrames));
        mr.minDistM         = safeFinite(std::isfinite(ma.minDistM) ? ma.minDistM : 0.0);
        mr.openLookFrames   = ma.openLookFrames;
        mr.openLookPct      = safeFinite(100.0 * static_cast<double>(ma.openLookFrames) /
                                         static_cast<double>(ma.sharedFrames));
        mr.screenCloseCount = ma.screenCloseCount;
        mr.paintEntryCount  = ma.paintEntryCount;

        if (ma.sampleCount > 0u) {
            const std::size_t cnt  = ma.sampleCount;
            const std::size_t take = std::min<std::size_t>(cnt, static_cast<std::size_t>(maxSamples));
            for (std::size_t k = 0; k < take; ++k) {
                const std::size_t pos = (take == 1u) ? (cnt / 2u) : ((k * (cnt - 1u)) / (take - 1u));
                mr.sampleFrames.push_back(ma.sampleBuf[pos]);
            }
            if (ma.tightestFrame >= 0 &&
                std::find(mr.sampleFrames.begin(), mr.sampleFrames.end(), ma.tightestFrame) ==
                    mr.sampleFrames.end()) {
                if (static_cast<int>(mr.sampleFrames.size()) >= maxSamples) {
                    mr.sampleFrames.back() = ma.tightestFrame;
                } else {
                    mr.sampleFrames.push_back(ma.tightestFrame);
                }
            }
            std::sort(mr.sampleFrames.begin(), mr.sampleFrames.end());
            mr.sampleFrames.erase(std::unique(mr.sampleFrames.begin(), mr.sampleFrames.end()),
                                  mr.sampleFrames.end());
        }
        idx.matchups.push_back(std::move(mr));
    }
    std::sort(idx.matchups.begin(), idx.matchups.end(),
              [](const StatsMatchupRecord& a, const StatsMatchupRecord& b) {
                  if (a.sharedFrames != b.sharedFrames) return a.sharedFrames > b.sharedFrames;
                  if (a.offenseSid != b.offenseSid) return a.offenseSid < b.offenseSid;
                  return a.defenderSid < b.defenderSid;
              });

    return idx;
}

bool buildStatsIndexFromPipeline(
    Pipeline& pipe,
    const ReplayTeamCodes& teams,
    const std::string& videoLabel,
    const std::string& defaultCourtSpec,
    StatsIndex& outIndex,
    const StatsExportConfig& cfg) {
    const int totalFrames = pipe.frameCount();
    if (totalFrames <= 0 || !pipe.hasResults()) return false;

    const float fps = (std::isfinite(pipe.fps()) && pipe.fps() > 0.f) ? pipe.fps() : 30.f;
    std::vector<FrameSummary> summaries;
    pipe.buildAllFrameSummaries(summaries);

    TacticalAnalyzer tactical(pipe.spec());
    SegmentBuildOptions segOpts;
    segOpts.q3StartFrame = pipe.matchMetadata().q3StartFrame;
    const std::vector<TacticalSegment> segments = tactical.buildSegments(summaries, fps, segOpts);
    pipe.setDirectionSpans(tactical.directionSpans());

    const BallContinuityStats ballStats = pipe.resolveOccludedBalls(segments);
    const Pipeline::BallContinuityAudit ballAudit = pipe.auditResolvedBalls(segments);

    const MatchMetadata& meta = pipe.matchMetadata();
    StatsMatchInfo mi;
    mi.clipId       = !pipe.clipId().empty() ? pipe.clipId() : stemOfPath(videoLabel);
    mi.teamA        = !teams.a.empty() ? teams.a : (!meta.teamA.empty() ? meta.teamA : "A");
    mi.teamB        = !teams.b.empty() ? teams.b : (!meta.teamB.empty() ? meta.teamB : "B");
    mi.title        = !meta.title.empty() ? meta.title : (mi.teamA + " vs " + mi.teamB + " (" + mi.clipId + ")");
    mi.video        = !meta.video.empty() ? meta.video : videoLabel;
    mi.gameDate     = readMatchGameDate(pipe.cacheDir());
    mi.courtSpec    = !meta.courtSpec.empty() ? meta.courtSpec : defaultCourtSpec;
    mi.fps          = static_cast<double>(fps);
    mi.totalFrames  = totalFrames;
    mi.durationSec  = static_cast<double>(totalFrames) / static_cast<double>(fps);
    mi.q3StartFrame = meta.q3StartFrame;
    mi.quarters     = meta.quarters;

    auto fetchFrame = [&](int fi, FrameTracks& out) -> bool {
        return pipe.replayTracksAt(fi, out);
    };
    auto fallbackPosX = [&](int fi) -> bool {
        return pipe.teamAAttacksPositiveXAt(fi);
    };

    outIndex = buildStatsIndex(mi, pipe.spec(), tactical, summaries, segments,
                               ballStats, ballAudit, fetchFrame, fallbackPosX, cfg);
    return true;
}

namespace {

class JsonOut {
public:
    explicit JsonOut(std::size_t reserveBytes = 65536u) { buf_.reserve(reserveBytes); }

    const std::string& str() const { return buf_; }
    std::string        take() { return std::move(buf_); }

    void raw(char c) { buf_.push_back(c); }
    void raw(std::string_view sv) { buf_.append(sv.data(), sv.size()); }

    void key(std::string_view k) {
        strVal(k);
        buf_.push_back(':');
    }

    void intVal(int v) {
        char tmp[24];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        else buf_.push_back('0');
    }

    void numVal(double v) {
        v = safeFinite(v);
        if (v == 0.0) {
            buf_.push_back('0');
            return;
        }
        char tmp[64];
        if (std::abs(v) < 1e12) {
            const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v, std::chars_format::fixed, 6);
            if (ec == std::errc{}) {
                const char* end = ptr;
                const char* dot = nullptr;
                for (const char* p = tmp; p < end; ++p) {
                    if (*p == '.') { dot = p; break; }
                }
                if (dot) {
                    while (end > dot + 1 && *(end - 1) == '0') --end;
                    if (end == dot + 1) --end;
                }
                if (end - tmp == 2 && tmp[0] == '-' && tmp[1] == '0') {
                    buf_.push_back('0');
                    return;
                }
                buf_.append(tmp, static_cast<std::size_t>(end - tmp));
                return;
            }
        }
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        else buf_.push_back('0');
    }

    void strVal(std::string_view s) {
        buf_.push_back('"');
        const char* p   = s.data();
        const char* end = p + s.size();
        while (p < end) {
            const auto b = static_cast<unsigned char>(*p);
            switch (b) {
                case '"':  buf_.append("\\\""); ++p; break;
                case '\\': buf_.append("\\\\"); ++p; break;
                case '\b': buf_.append("\\b");  ++p; break;
                case '\f': buf_.append("\\f");  ++p; break;
                case '\n': buf_.append("\\n");  ++p; break;
                case '\r': buf_.append("\\r");  ++p; break;
                case '\t': buf_.append("\\t");  ++p; break;
                default:
                    if (b < 0x20u) {
                        char esc[8];
                        std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(b));
                        buf_.append(esc);
                        ++p;
                    } else if (b < 0x80u) {
                        buf_.push_back(static_cast<char>(b));
                        ++p;
                    } else {
                        const char* seqStart = p;
                        if (pathutil::advanceValidUtf8(p, end)) {
                            buf_.append(seqStart, static_cast<std::size_t>(p - seqStart));
                        } else {
                            char esc[8];
                            std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(b));
                            buf_.append(esc);
                            ++p;
                        }
                    }
                    break;
            }
        }
        buf_.push_back('"');
    }

    void intArray(const std::vector<int>& vals) {
        buf_.push_back('[');
        for (std::size_t i = 0; i < vals.size(); ++i) {
            if (i > 0u) buf_.push_back(',');
            intVal(vals[i]);
        }
        buf_.push_back(']');
    }

private:
    std::string buf_;
};

void writeTeamSummary(JsonOut& j, const StatsTeamSummary& t) {
    j.raw('{');
    j.key("code");                 j.strVal(t.code);
    j.raw(','); j.key("liveFrames");           j.intVal(t.liveFrames);
    j.raw(','); j.key("offenseSegments");      j.intVal(t.offenseSegments);
    j.raw(','); j.key("transitionSegments");   j.intVal(t.transitionSegments);
    j.raw(','); j.key("secondChanceSegments"); j.intVal(t.secondChanceSegments);
    j.raw(','); j.key("freeThrowSegments");    j.intVal(t.freeThrowSegments);
    j.raw(','); j.key("offenseSec");           j.numVal(t.offenseSec);
    j.raw(','); j.key("meanWidthM");           j.numVal(t.meanWidthM);
    j.raw(','); j.key("meanDepthM");           j.numVal(t.meanDepthM);
    j.raw(','); j.key("meanAreaM2");           j.numVal(t.meanAreaM2);
    j.raw(','); j.key("meanSpacingM");         j.numVal(t.meanSpacingM);
    j.raw(','); j.key("meanCompactnessM");     j.numVal(t.meanCompactnessM);
    j.raw(','); j.key("meanPaintCount");       j.numVal(t.meanPaintCount);
    j.raw(','); j.key("meanThreeCount");       j.numVal(t.meanThreeCount);
    j.raw(','); j.key("openLookFramePct");     j.numVal(t.openLookFramePct);
    j.raw(','); j.key("meanNearestDefM");      j.numVal(t.meanNearestDefM);
    j.raw('}');
}

std::uint64_t currentProcessId() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

bool atomicReplaceFile(const std::filesystem::path& tmpPath, const std::filesystem::path& dstPath) {
#ifdef _WIN32
    const std::wstring tmpW = tmpPath.wstring();
    const std::wstring dstW = dstPath.wstring();
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (::MoveFileExW(tmpW.c_str(), dstW.c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
            return true;
        }
        const DWORD err = ::GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) {
            return false;
        }
        ::Sleep(10);
    }
    return false;
#else
    std::error_code ec;
    std::filesystem::rename(tmpPath, dstPath, ec);
    return !ec;
#endif
}

} // namespace

std::string serializeStatsIndexJson(const StatsIndex& index) {
    JsonOut j(65536u + index.segments.size() * 384u + index.players.size() * 512u +
              index.matchups.size() * 256u);
    j.raw('{');
    j.key("schemaVersion"); j.intVal(index.schemaVersion);
    j.raw(','); j.key("exportedAtUtc"); j.strVal(index.exportedAtUtc);

    j.raw(','); j.key("match"); j.raw('{');
    j.key("clipId");       j.strVal(index.match.clipId);
    j.raw(','); j.key("title");        j.strVal(index.match.title);
    j.raw(','); j.key("video");        j.strVal(index.match.video);
    j.raw(','); j.key("gameDate");     j.strVal(index.match.gameDate);
    j.raw(','); j.key("teamA");        j.strVal(index.match.teamA);
    j.raw(','); j.key("teamB");        j.strVal(index.match.teamB);
    j.raw(','); j.key("courtSpec");    j.strVal(index.match.courtSpec);
    j.raw(','); j.key("fps");          j.numVal(index.match.fps);
    j.raw(','); j.key("totalFrames");  j.intVal(index.match.totalFrames);
    j.raw(','); j.key("durationSec");  j.numVal(index.match.durationSec);
    j.raw(','); j.key("q3StartFrame"); j.intVal(index.match.q3StartFrame);
    j.raw(','); j.key("quarters"); j.raw('[');
    for (std::size_t i = 0; i < index.match.quarters.size(); ++i) {
        if (i > 0u) j.raw(',');
        const MatchQuarter& q = index.match.quarters[i];
        j.raw('{');
        j.key("name");       j.strVal(q.name);
        j.raw(','); j.key("startFrame"); j.intVal(q.startFrame);
        j.raw(','); j.key("endFrame");   j.intVal(q.endFrame);
        j.raw('}');
    }
    j.raw("]}");

    j.raw(','); j.key("quality"); j.raw('{');
    j.key("totalFrames");        j.intVal(index.quality.totalFrames);
    j.raw(','); j.key("trustedFrames");      j.intVal(index.quality.trustedFrames);
    j.raw(','); j.key("trustedPct");         j.numVal(index.quality.trustedPct);
    j.raw(','); j.key("liveFrames");         j.intVal(index.quality.liveFrames);
    j.raw(','); j.key("deadBallFrames");     j.intVal(index.quality.deadBallFrames);
    j.raw(','); j.key("rawBallCovPct");      j.numVal(index.quality.rawBallCovPct);
    j.raw(','); j.key("resolvedBallCovPct"); j.numVal(index.quality.resolvedBallCovPct);
    j.raw(','); j.key("deadBallOverlap");    j.intVal(index.quality.deadBallOverlap);
    j.raw(','); j.key("untrustedOverlap");   j.intVal(index.quality.untrustedOverlap);
    j.raw(','); j.key("jumpsOver35m");       j.intVal(index.quality.jumpsOver35m);
    j.raw('}');

    j.raw(','); j.key("teams"); j.raw('{');
    j.key("A"); writeTeamSummary(j, index.teamA);
    j.raw(','); j.key("B"); writeTeamSummary(j, index.teamB);
    j.raw('}');

    j.raw(','); j.key("segments"); j.raw('[');
    for (std::size_t i = 0; i < index.segments.size(); ++i) {
        if (i > 0u) j.raw(',');
        const StatsSegmentRecord& s = index.segments[i];
        j.raw('{');
        j.key("segId");                j.intVal(s.segId);
        j.raw(','); j.key("possessionId");         j.intVal(s.possessionId);
        j.raw(','); j.key("label");                j.strVal(s.label);
        j.raw(','); j.key("kind");                 j.strVal(s.kind);
        j.raw(','); j.key("offenseTeam");          j.strVal(s.offenseTeam);
        j.raw(','); j.key("offenseCode");          j.strVal(s.offenseCode);
        j.raw(','); j.key("half");                 j.strVal(s.half);
        j.raw(','); j.key("quarter");              j.strVal(s.quarter);
        j.raw(','); j.key("startFrame");           j.intVal(s.startFrame);
        j.raw(','); j.key("endFrame");             j.intVal(s.endFrame);
        j.raw(','); j.key("peakFrame");            j.intVal(s.peakFrame);
        j.raw(','); j.key("startSec");             j.numVal(s.startSec);
        j.raw(','); j.key("endSec");               j.numVal(s.endSec);
        j.raw(','); j.key("durationSec");          j.numVal(s.durationSec);
        j.raw(','); j.key("trustedFrames");        j.intVal(s.trustedFrames);
        j.raw(','); j.key("ballCovPct");           j.numVal(s.ballCovPct);
        j.raw(','); j.key("widthM");               j.numVal(s.widthM);
        j.raw(','); j.key("depthM");               j.numVal(s.depthM);
        j.raw(','); j.key("areaM2");               j.numVal(s.areaM2);
        j.raw(','); j.key("spacingM");             j.numVal(s.spacingM);
        j.raw(','); j.key("compactnessM");         j.numVal(s.compactnessM);
        j.raw(','); j.key("paintCount");           j.numVal(s.paintCount);
        j.raw(','); j.key("threeCount");           j.numVal(s.threeCount);
        j.raw(','); j.key("openLookFrames");       j.intVal(s.openLookFrames);
        j.raw(','); j.key("openLookPct");          j.numVal(s.openLookPct);
        j.raw(','); j.key("meanNearestDefM");      j.numVal(s.meanNearestDefM);
        j.raw(','); j.key("primaryCarrierSid");    j.intVal(s.primaryCarrierSid);
        j.raw(','); j.key("primaryCarrierJersey"); j.strVal(s.primaryCarrierJersey);
        j.raw(','); j.key("onCourtA");             j.intArray(s.onCourtA);
        j.raw(','); j.key("onCourtB");             j.intArray(s.onCourtB);
        j.raw('}');
    }
    j.raw(']');

    j.raw(','); j.key("players"); j.raw('[');
    for (std::size_t i = 0; i < index.players.size(); ++i) {
        if (i > 0u) j.raw(',');
        const StatsPlayerRecord& p = index.players[i];
        j.raw('{');
        j.key("selectionId");     j.intVal(p.selectionId);
        j.raw(','); j.key("team");            j.strVal(p.team);
        j.raw(','); j.key("teamCode");        j.strVal(p.teamCode);
        j.raw(','); j.key("jersey");          j.strVal(p.jersey);
        j.raw(','); j.key("activeFrames");    j.intVal(p.activeFrames);
        j.raw(','); j.key("activeSec");       j.numVal(p.activeSec);
        j.raw(','); j.key("distanceM");       j.numVal(p.distanceM);
        j.raw(','); j.key("speedMps");        j.numVal(p.speedMps);
        j.raw(','); j.key("maxSpeedMps");     j.numVal(p.maxSpeedMps);
        j.raw(','); j.key("sprintCount");     j.intVal(p.sprintCount);
        j.raw(','); j.key("paintPct");        j.numVal(p.paintPct);
        j.raw(','); j.key("threePct");        j.numVal(p.threePct);
        j.raw(','); j.key("cornerPct");       j.numVal(p.cornerPct);
        j.raw(','); j.key("ballCarrySec");    j.numVal(p.ballCarrySec);
        j.raw(','); j.key("offenseFrames");   j.intVal(p.offenseFrames);
        j.raw(','); j.key("openLookFrames");  j.intVal(p.openLookFrames);
        j.raw(','); j.key("openLookPct");     j.numVal(p.openLookPct);
        j.raw(','); j.key("meanNearestDefM"); j.numVal(p.meanNearestDefM);
        j.raw(','); j.key("byQuarter"); j.raw('[');
        for (std::size_t q = 0; q < p.byQuarter.size(); ++q) {
            if (q > 0u) j.raw(',');
            const StatsPlayerQuarter& bq = p.byQuarter[q];
            j.raw('{');
            j.key("quarter");      j.strVal(bq.quarter);
            j.raw(','); j.key("half");         j.strVal(bq.half);
            j.raw(','); j.key("activeSec");    j.numVal(bq.activeSec);
            j.raw(','); j.key("distanceM");    j.numVal(bq.distanceM);
            j.raw(','); j.key("speedMps");     j.numVal(bq.speedMps);
            j.raw(','); j.key("sprintCount");  j.intVal(bq.sprintCount);
            j.raw(','); j.key("ballCarrySec"); j.numVal(bq.ballCarrySec);
            j.raw(','); j.key("openLookPct");  j.numVal(bq.openLookPct);
            j.raw('}');
        }
        j.raw("]}");
    }
    j.raw(']');

    j.raw(','); j.key("matchups"); j.raw('[');
    for (std::size_t i = 0; i < index.matchups.size(); ++i) {
        if (i > 0u) j.raw(',');
        const StatsMatchupRecord& m = index.matchups[i];
        j.raw('{');
        j.key("offenseSid");       j.intVal(m.offenseSid);
        j.raw(','); j.key("offenseTeam");      j.strVal(m.offenseTeam);
        j.raw(','); j.key("offenseJersey");    j.strVal(m.offenseJersey);
        j.raw(','); j.key("defenderSid");      j.intVal(m.defenderSid);
        j.raw(','); j.key("defenderTeam");     j.strVal(m.defenderTeam);
        j.raw(','); j.key("defenderJersey");   j.strVal(m.defenderJersey);
        j.raw(','); j.key("sharedFrames");     j.intVal(m.sharedFrames);
        j.raw(','); j.key("sharedSec");        j.numVal(m.sharedSec);
        j.raw(','); j.key("meanDistM");        j.numVal(m.meanDistM);
        j.raw(','); j.key("minDistM");         j.numVal(m.minDistM);
        j.raw(','); j.key("openLookFrames");   j.intVal(m.openLookFrames);
        j.raw(','); j.key("openLookPct");      j.numVal(m.openLookPct);
        j.raw(','); j.key("screenCloseCount"); j.intVal(m.screenCloseCount);
        j.raw(','); j.key("paintEntryCount");  j.intVal(m.paintEntryCount);
        j.raw(','); j.key("sampleFrames");     j.intArray(m.sampleFrames);
        j.raw('}');
    }
    j.raw("]}\n");
    return j.take();
}

bool writeStatsIndexJsonAtomic(const std::string& outPath, const StatsIndex& index) {
    if (outPath.empty()) return false;
    std::filesystem::path dstPath;
    if (!pathutil::makeFsPath(outPath, dstPath)) return false;

    std::error_code ec;
    if (std::filesystem::is_directory(dstPath, ec) && !ec) {
        ofLogError("StatsExport") << "Destination path is a directory: " << outPath;
        return false;
    }
    if (dstPath.has_parent_path()) {
        ec.clear();
        std::filesystem::create_directories(dstPath.parent_path(), ec);
        if (ec) {
            ofLogError("StatsExport") << "Failed to create output directory for: " << outPath;
            return false;
        }
    }

    static std::atomic<std::uint64_t> sTmpSeq{0u};
    const std::uint64_t seq = sTmpSeq.fetch_add(1u, std::memory_order_relaxed);
    std::filesystem::path tmpPath = dstPath;
    tmpPath += "." + std::to_string(currentProcessId()) + "." + std::to_string(seq) + ".tmp";

    const std::string payload = serializeStatsIndexJson(index);
    bool writeOk = false;
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            writeOk = ofs.good();
        }
    }
    if (!writeOk) {
        ec.clear();
        std::filesystem::remove(tmpPath, ec);
        ofLogError("StatsExport") << "Failed to write temporary stats index: " << pathutil::pathToUtf8(tmpPath);
        return false;
    }

    if (!atomicReplaceFile(tmpPath, dstPath)) {
        ec.clear();
        std::filesystem::remove(tmpPath, ec);
        ofLogError("StatsExport") << "Atomic replace failed for stats index: " << outPath;
        return false;
    }
    return true;
}

namespace {

bool exportSingleClip(const std::string& target, const std::string& explicitOut,
                      const std::string& cacheRootAbs) {
    const auto t0 = std::chrono::steady_clock::now();
    PipelineConfig cfg;
    Pipeline pipe;
    if (!pipe.init(cfg)) {
        std::cerr << "export-stats: pipeline init failed\n";
        return false;
    }

    std::string videoTarget = target;
    if (const auto found = Pipeline::findCachedClipForSource(cacheRootAbs, target)) {
        if (!found->videoPath.empty()) videoTarget = found->videoPath;
    }
    if (!pipe.openVideo(videoTarget, false)) {
        std::cerr << "export-stats: could not open cached clip: " << target << "\n";
        return false;
    }

    ReplayTeamCodes teams;
    const std::string resultsPath = Pipeline::resultsPathFor(pipe.cacheDir());
    if (!pipe.loadResults(resultsPath, &teams)) {
        std::cerr << "export-stats: could not load analysis results: " << resultsPath << "\n";
        return false;
    }

    StatsIndex index;
    if (!buildStatsIndexFromPipeline(pipe, teams, videoTarget, cfg.courtJson, index)) {
        std::cerr << "export-stats: failed to build stats index for " << target << "\n";
        return false;
    }

    const std::string outPath = !explicitOut.empty()
                                    ? explicitOut
                                    : (pipe.cacheDir() + "/stats_index.json");
    if (!writeStatsIndexJsonAtomic(outPath, index)) {
        std::cerr << "export-stats: failed to write " << outPath << "\n";
        return false;
    }

    const double elapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[export-stats] clip=" << index.match.clipId
              << " frames=" << index.match.totalFrames
              << " trusted=" << index.quality.trustedFrames
              << " segs=" << index.segments.size()
              << " players=" << index.players.size()
              << " matchups=" << index.matchups.size()
              << " elapsedMs=" << static_cast<int>(std::lround(elapsedMs))
              << " -> " << outPath << "\n";
    return true;
}

} // namespace

int runStatsExportCli(const StatsExportCliOptions& opt) {
    // Capture CWD before ofToDataPath() can mutate process working directory to bin/.
    std::error_code cwdEc;
    const std::filesystem::path launchCwd = std::filesystem::current_path(cwdEc);
    std::string resolvedOutPath = opt.outPath;
    if (!resolvedOutPath.empty()) {
        std::filesystem::path outFs;
        if (pathutil::makeFsPath(resolvedOutPath, outFs) && !outFs.is_absolute() && !launchCwd.empty()) {
            resolvedOutPath = pathutil::pathToUtf8((launchCwd / outFs).lexically_normal());
        }
    }

    PipelineConfig cfg;
    const std::string cacheRootAbs = ofToDataPath(cfg.cacheRoot, true);

    if (opt.allCached) {
        const std::vector<CachedClipEntry> clips = Pipeline::discoverCachedClips(cacheRootAbs);
        if (clips.empty()) {
            std::cerr << "export-stats: no cached clips found under " << cacheRootAbs << "\n";
            return 2;
        }
        int okCount = 0;
        int failCount = 0;
        for (const CachedClipEntry& clip : clips) {
            const std::string target = !clip.clipId.empty() ? clip.clipId : clip.videoPath;
            if (exportSingleClip(target, std::string(), cacheRootAbs)) ++okCount;
            else ++failCount;
        }
        std::cout << "[export-stats] all-cached summary: ok=" << okCount
                  << " failed=" << failCount << " total=" << clips.size() << "\n";
        return (failCount == 0 && okCount > 0) ? 0 : 3;
    }

    if (opt.target.empty()) {
        std::cerr << "export-stats: specify <video_or_clipId> [out.json] or --all-cached\n";
        return 1;
    }
    return exportSingleClip(opt.target, resolvedOutPath, cacheRootAbs) ? 0 : 4;
}

namespace {

ModuleTestLine makeStatsLine(const char* id, const char* title, bool pass, const std::string& detail) {
    ModuleTestLine l;
    l.module = "StatsExport";
    l.id     = id;
    l.title  = title;
    l.pass   = pass;
    l.detail = detail;
    return l;
}

CourtSpec makeNbaTestSpec() {
    CourtSpec s;
    s.name               = "NBA";
    s.length             = 28.65f;
    s.width              = 15.24f;
    s.paintWidth         = 4.88f;
    s.paintDepth         = 5.79f;
    s.threeRadius        = 7.24f;
    s.cornerThreeDist    = 0.91f;
    s.rimToBaseline      = 1.575f;
    s.centerCircleRadius = 1.83f;
    s.restrictedRadius   = 1.22f;
    return s;
}

Track makePlayerTrack(int id, Team team, const char* jersey, glm::vec2 courtM) {
    Track t;
    t.id           = id;
    t.team         = team;
    t.jerseyNumber = jersey ? jersey : "";
    t.courtM       = courtM;
    t.onCourt      = true;
    t.visible      = true;
    t.occluded     = false;
    t.lostSec      = 0.f;
    return t;
}

class JsonVerifySax final : public sax::FastSaxHandler {
public:
    bool sawSchemaV1 = false;
    std::string parsedTitle;

    bool key(std::string_view k) override {
        lastKey_.assign(k.data(), k.size());
        return true;
    }
    bool number_integer(std::int64_t v) override {
        if (lastKey_ == "schemaVersion" && v == 1) sawSchemaV1 = true;
        return true;
    }
    bool number_unsigned(std::uint64_t v) override {
        if (lastKey_ == "schemaVersion" && v == 1u) sawSchemaV1 = true;
        return true;
    }
    bool string_val(std::string_view s) override {
        if (lastKey_ == "title") parsedTitle.assign(s.data(), s.size());
        return true;
    }

private:
    std::string lastKey_;
};

} // namespace

std::vector<ModuleTestLine> runStatsExportSelfTest() {
    std::vector<ModuleTestLine> out;
    const CourtSpec spec = makeNbaTestSpec();

    // SE-01: Offensive-only parity (< 1e-4) for BOTH teams across halftime swap + q3StartFrame==0
    {
        constexpr int   kN   = 240;
        constexpr float kFps = 30.f;
        std::vector<FrameTracks> frames(kN);
        std::vector<FrameSummary> summaries(kN);

        for (int f = 0; f < kN; ++f) {
            FrameTracks ft;
            ft.frameIndex = f;
            ft.timeSec    = static_cast<double>(f) / static_cast<double>(kFps);
            const float jitter = 0.05f * std::sin(static_cast<float>(f) * 0.1f);
            if (f < 60) {
                // Q1/H1: Team A attacks right hoop (+x); 1 A in right paint, 3 A outside 3pt arc.
                ft.tracks.push_back(makePlayerTrack(1, Team::A, "7",  {25.5f, 7.62f + jitter}));
                ft.tracks.push_back(makePlayerTrack(2, Team::A, "11", {19.2f, 2.20f + jitter}));
                ft.tracks.push_back(makePlayerTrack(3, Team::A, "25", {18.5f, 7.62f}));
                ft.tracks.push_back(makePlayerTrack(4, Team::A, "31", {26.8f, 0.55f}));
                ft.tracks.push_back(makePlayerTrack(5, Team::A, "3",  {21.0f, 13.0f}));
                ft.tracks.push_back(makePlayerTrack(6, Team::B, "12", {25.0f, 7.20f}));
                ft.tracks.push_back(makePlayerTrack(7, Team::B, "22", {23.2f, 4.50f}));
                ft.tracks.push_back(makePlayerTrack(8, Team::B, "13", {24.2f, 8.80f}));
                ft.tracks.push_back(makePlayerTrack(9, Team::B, "14", {25.5f, 5.80f}));
                ft.tracks.push_back(makePlayerTrack(10, Team::B, "0", {23.5f, 10.6f}));
                ft.ball = ReplayBall{{18.8f, 7.62f}, false, BallSource::Measured, -1};
            } else if (f < 120) {
                // Q1/H1: Team B attacks left hoop (-x); 2 B in left paint, 2 B outside 3pt arc.
                ft.tracks.push_back(makePlayerTrack(6, Team::B, "12", {3.0f, 7.62f + jitter}));
                ft.tracks.push_back(makePlayerTrack(7, Team::B, "22", {4.4f, 6.70f}));
                ft.tracks.push_back(makePlayerTrack(8, Team::B, "13", {9.8f, 7.62f}));
                ft.tracks.push_back(makePlayerTrack(9, Team::B, "14", {1.9f, 14.60f}));
                ft.tracks.push_back(makePlayerTrack(10, Team::B, "0", {7.2f, 4.20f}));
                ft.tracks.push_back(makePlayerTrack(1, Team::A, "7",  {3.6f, 7.20f}));
                ft.tracks.push_back(makePlayerTrack(2, Team::A, "11", {5.1f, 5.30f}));
                ft.tracks.push_back(makePlayerTrack(3, Team::A, "25", {4.8f, 8.90f}));
                ft.tracks.push_back(makePlayerTrack(4, Team::A, "31", {3.5f, 6.10f}));
                ft.tracks.push_back(makePlayerTrack(5, Team::A, "3",  {5.6f, 10.8f}));
                ft.ball = ReplayBall{{9.6f, 7.62f}, false, BallSource::Measured, -1};
            } else if (f < 180) {
                // Q3/H2 (post-halftime swap): Team A attacks left hoop (-x); 2 A in left paint.
                ft.tracks.push_back(makePlayerTrack(1, Team::A, "7",  {3.1f, 7.62f + jitter}));
                ft.tracks.push_back(makePlayerTrack(2, Team::A, "11", {4.2f, 6.80f}));
                ft.tracks.push_back(makePlayerTrack(3, Team::A, "25", {10.2f, 7.62f}));
                ft.tracks.push_back(makePlayerTrack(4, Team::A, "31", {1.8f, 14.70f}));
                ft.tracks.push_back(makePlayerTrack(5, Team::A, "3",  {8.5f, 2.10f}));
                ft.tracks.push_back(makePlayerTrack(6, Team::B, "12", {3.8f, 7.40f}));
                ft.tracks.push_back(makePlayerTrack(7, Team::B, "22", {5.4f, 5.20f}));
                ft.tracks.push_back(makePlayerTrack(8, Team::B, "13", {4.6f, 8.90f}));
                ft.tracks.push_back(makePlayerTrack(9, Team::B, "14", {3.4f, 6.00f}));
                ft.tracks.push_back(makePlayerTrack(10, Team::B, "0", {5.8f, 11.2f}));
                ft.ball = ReplayBall{{10.0f, 7.62f}, false, BallSource::Measured, -1};
            } else {
                // Q3/H2 (post-halftime swap): Team B attacks right hoop (+x); 1 B in right paint.
                ft.tracks.push_back(makePlayerTrack(6, Team::B, "12", {25.4f, 7.62f + jitter}));
                ft.tracks.push_back(makePlayerTrack(7, Team::B, "22", {19.0f, 2.50f}));
                ft.tracks.push_back(makePlayerTrack(8, Team::B, "13", {18.6f, 7.62f}));
                ft.tracks.push_back(makePlayerTrack(9, Team::B, "14", {26.6f, 0.55f}));
                ft.tracks.push_back(makePlayerTrack(10, Team::B, "0", {22.0f, 11.4f}));
                ft.tracks.push_back(makePlayerTrack(1, Team::A, "7",  {24.9f, 7.20f}));
                ft.tracks.push_back(makePlayerTrack(2, Team::A, "11", {23.1f, 4.70f}));
                ft.tracks.push_back(makePlayerTrack(3, Team::A, "25", {24.0f, 8.80f}));
                ft.tracks.push_back(makePlayerTrack(4, Team::A, "31", {25.2f, 5.90f}));
                ft.tracks.push_back(makePlayerTrack(5, Team::A, "3",  {23.3f, 10.2f}));
                ft.ball = ReplayBall{{18.9f, 7.62f}, false, BallSource::Measured, -1};
            }
            summaries[static_cast<std::size_t>(f)] = TacticalAnalyzer::summarizeFrame(ft, true, spec);
            frames[static_cast<std::size_t>(f)]    = std::move(ft);
        }

        TacticalAnalyzer tactical(spec);
        SegmentBuildOptions segOpts;
        segOpts.q3StartFrame = 120;
        const auto segs = tactical.buildSegments(summaries, kFps, segOpts);

        StatsMatchInfo mi;
        mi.clipId       = "selftest_parity";
        mi.title        = "Parity Test";
        mi.video        = "parity.mp4";
        mi.gameDate     = "2025-04-18";
        mi.teamA        = "DAL";
        mi.teamB        = "MEM";
        mi.courtSpec    = "courts/nba.json";
        mi.fps          = kFps;
        mi.totalFrames  = kN;
        mi.durationSec  = static_cast<double>(kN) / kFps;
        mi.q3StartFrame = 120;
        mi.quarters     = {{"Q1", 0, 119}, {"Q3", 120, 239}};

        auto fetch = [&](int fi, FrameTracks& dst) -> bool {
            if (fi < 0 || fi >= kN) return false;
            dst = frames[static_cast<std::size_t>(fi)];
            return true;
        };
        auto fbPosX = [](int fi) { return fi < 120; };

        const StatsIndex idx = buildStatsIndex(mi, spec, tactical, summaries, segs,
                                               BallContinuityStats{}, Pipeline::BallContinuityAudit{},
                                               fetch, fbPosX);

        // Build per-frame offense map directly from tactical.buildSegments() output.
        std::vector<Team> segOff(kN, Team::Unknown);
        for (const TacticalSegment& s : segs) {
            for (int f = std::max(0, s.startFrame); f <= std::min(kN - 1, s.endFrame); ++f) {
                segOff[static_cast<std::size_t>(f)] = s.offenseTeam;
            }
        }

        // Direct reference via MetricEngine::team() & MetricEngine::player() strictly on offensive frames.
        MetricEngine refEng(spec);
        TeamMetricSums refA, refB;
        std::unordered_map<int, double> refOppSum;
        std::unordered_map<int, int>    refOppCnt;
        for (int f = 0; f < kN; ++f) {
            const bool flagA = tactical.metricEngineFlagForTeamA(f, fbPosX(f));
            const Team offT  = segOff[static_cast<std::size_t>(f)];
            if (offT == Team::A) {
                refA.add(refEng.team(frames[static_cast<std::size_t>(f)], Team::A, flagA));
            } else if (offT == Team::B) {
                refB.add(refEng.team(frames[static_cast<std::size_t>(f)], Team::B, !flagA));
            }
            for (const Track& tr : frames[static_cast<std::size_t>(f)].tracks) {
                if (tr.team != offT) continue;
                const bool trFlag = (tr.team == Team::A) ? flagA : !flagA;
                const PlayerMetrics pm = refEng.player(frames[static_cast<std::size_t>(f)], tr.selectionId(), trFlag);
                refOppSum[tr.selectionId()] += pm.distToNearestOpp;
                ++refOppCnt[tr.selectionId()];
            }
        }
        double maxErr = 0.0;
        if (refA.frames > 0) {
            const double invA = 1.0 / static_cast<double>(refA.frames);
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanWidthM - refA.sumWidthM * invA));
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanDepthM - refA.sumDepthM * invA));
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanAreaM2 - refA.sumAreaM2 * invA));
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanSpacingM - refA.sumSpacingM * invA));
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanCompactnessM - refA.sumCompactnessM * invA));
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanPaintCount - refA.sumPaintCount * invA));
            maxErr = std::max(maxErr, std::abs(idx.teamA.meanThreeCount - refA.sumThreeCount * invA));
        }
        if (refB.frames > 0) {
            const double invB = 1.0 / static_cast<double>(refB.frames);
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanWidthM - refB.sumWidthM * invB));
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanDepthM - refB.sumDepthM * invB));
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanAreaM2 - refB.sumAreaM2 * invB));
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanSpacingM - refB.sumSpacingM * invB));
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanCompactnessM - refB.sumCompactnessM * invB));
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanPaintCount - refB.sumPaintCount * invB));
            maxErr = std::max(maxErr, std::abs(idx.teamB.meanThreeCount - refB.sumThreeCount * invB));
        }
        for (const StatsPlayerRecord& pr : idx.players) {
            if (refOppCnt[pr.selectionId] > 0) {
                const double refMean = refOppSum[pr.selectionId] / static_cast<double>(refOppCnt[pr.selectionId]);
                maxErr = std::max(maxErr, std::abs(pr.meanNearestDefM - refMean));
            }
        }
        // Verify q3StartFrame == 0 marks second-half-only clips as "H2" (not "H1").
        StatsMatchInfo h2OnlyMi = mi;
        h2OnlyMi.q3StartFrame = 0;
        h2OnlyMi.quarters     = {{"CLIP", 0, kN - 1}};
        const StatsIndex h2OnlyIdx = buildStatsIndex(h2OnlyMi, spec, tactical, summaries, segs,
                                                     BallContinuityStats{}, Pipeline::BallContinuityAudit{},
                                                     fetch, fbPosX);
        const bool q3ZeroIsH2 = !h2OnlyIdx.segments.empty() && h2OnlyIdx.segments.front().half == "H2";
        const bool segParity = (idx.segments.size() == segs.size()) && segs.size() >= 4u &&
                               (refA.frames > 0 && refB.frames > 0) &&
                               (idx.teamA.liveFrames == refA.frames && idx.teamB.liveFrames == refB.frames) &&
                               (idx.teamA.meanPaintCount > 1.4 && idx.teamA.meanPaintCount < 1.6) &&
                               (idx.teamB.meanPaintCount > 1.3 && idx.teamB.meanPaintCount < 1.6) &&
                               (idx.teamA.meanThreeCount <= 3.6 && idx.teamB.meanThreeCount <= 3.6) &&
                               q3ZeroIsH2;
        const bool pass = (maxErr < 1e-4) && segParity && (idx.players.size() == 10u);
        std::ostringstream ds;
        ds << "maxErr=" << maxErr << " paintA=" << idx.teamA.meanPaintCount
           << " paintB=" << idx.teamB.meanPaintCount
           << " threeA=" << idx.teamA.meanThreeCount << " threeB=" << idx.teamB.meanThreeCount
           << " q3ZeroH2=" << (q3ZeroIsH2 ? "ok" : "FAIL")
           << " segs=" << idx.segments.size();
        out.push_back(makeStatsLine("SE-01", "StatsExport offensive parity (<1e-4) A/B, halftime swap & q3=0", pass, ds.str()));
    }

    // SE-02: Pairwise ScreenClose & PaintEntry parity + sprint hysteresis
    {
        constexpr int   kN   = 60;
        constexpr float kFps = 30.f;
        std::vector<FrameTracks> frames(kN);
        std::vector<FrameSummary> summaries(kN);
        for (int f = 0; f < kN; ++f) {
            FrameTracks ft;
            ft.frameIndex = f;
            ft.timeSec    = static_cast<double>(f) / static_cast<double>(kFps);
            // Off player #7 sprints at 7.0 m/s during frames [5..35], passes close to def #22 at f=20,
            // and enters right paint (x >= 22.86, |y-7.62| <= 2.44) during frames [45..52].
            float x7 = 16.0f;
            float y7 = 7.62f;
            if (f >= 5 && f <= 35) {
                x7 = 16.0f + 7.0f * static_cast<float>(f - 5) / kFps; // 16.0 -> 23.0 m
            } else if (f > 35) {
                x7 = (f >= 45 && f <= 52) ? 24.5f : 21.5f;
            }
            const float x22 = (f >= 18 && f <= 22) ? (x7 + 0.6f) : (x7 + 2.2f);
            ft.tracks.push_back(makePlayerTrack(1, Team::A, "7",  {x7, y7}));
            ft.tracks.push_back(makePlayerTrack(2, Team::A, "11", {18.0f, 2.0f}));
            ft.tracks.push_back(makePlayerTrack(3, Team::A, "25", {18.0f, 13.0f}));
            ft.tracks.push_back(makePlayerTrack(4, Team::B, "22", {x22, y7}));
            ft.tracks.push_back(makePlayerTrack(5, Team::B, "13", {25.0f, 3.0f}));
            ft.tracks.push_back(makePlayerTrack(6, Team::B, "14", {25.0f, 12.0f}));
            ft.ball = ReplayBall{{x7, y7}, false, BallSource::Measured, -1};
            summaries[static_cast<std::size_t>(f)] = TacticalAnalyzer::summarizeFrame(ft, true, spec);
            frames[static_cast<std::size_t>(f)]    = std::move(ft);
        }

        TacticalAnalyzer tactical(spec);
        TacticalSegment seg;
        seg.index = 0; seg.startFrame = 0; seg.endFrame = kN - 1;
        seg.startSec = 0.0; seg.endSec = static_cast<double>(kN - 1) / kFps;
        seg.offenseTeam = Team::A; seg.attackHalf = 1; seg.kind = SegmentKind::Possession; seg.possessionId = 1;
        const std::vector<TacticalSegment> segs{seg};

        StatsMatchInfo mi;
        mi.clipId = "selftest_events"; mi.teamA = "DAL"; mi.teamB = "MEM";
        mi.fps = kFps; mi.totalFrames = kN;
        auto fetch = [&](int fi, FrameTracks& dst) -> bool {
            if (fi < 0 || fi >= kN) return false;
            dst = frames[static_cast<std::size_t>(fi)];
            return true;
        };
        const StatsIndex idx = buildStatsIndex(mi, spec, tactical, summaries, segs,
                                               BallContinuityStats{}, Pipeline::BallContinuityAudit{},
                                               fetch, [](int) { return true; });
        const int sid7  = jerseySelectionId(Team::A, "7");
        const int sid22 = jerseySelectionId(Team::B, "22");
        const PairwiseSeries pw = tactical.buildPairwiseSeries(frames, 0, kN - 1, sid7, sid22);
        int pwScreens = 0, pwPaintA = 0;
        for (const TacticalEvent& ev : pw.events) {
            if (ev.kind == TacticalEventKind::ScreenClose) ++pwScreens;
            if (ev.kind == TacticalEventKind::PaintEntry && ev.actorId == sid7) ++pwPaintA;
        }
        int gotScreens = -1, gotPaint = -1;
        for (const StatsMatchupRecord& m : idx.matchups) {
            if (m.offenseSid == sid7 && m.defenderSid == sid22) {
                gotScreens = m.screenCloseCount;
                gotPaint   = m.paintEntryCount;
            }
        }
        int sprints7 = -1;
        double maxSpd7 = 0.0;
        for (const StatsPlayerRecord& p : idx.players) {
            if (p.selectionId == sid7) { sprints7 = p.sprintCount; maxSpd7 = p.maxSpeedMps; }
        }
        const bool pass = (gotScreens == pwScreens && pwScreens >= 1) &&
                          (gotPaint == pwPaintA && pwPaintA >= 1) &&
                          (sprints7 == 1 && maxSpd7 >= 6.5 && maxSpd7 <= 7.5);
        std::ostringstream ds;
        ds << "screens=" << gotScreens << "/" << pwScreens
           << " paint=" << gotPaint << "/" << pwPaintA
           << " sprints=" << sprints7 << " maxSpd=" << maxSpd7;
        out.push_back(makeStatsLine("SE-02", "Pairwise ScreenClose/PaintEntry parity & sprint hysteresis", pass, ds.str()));
    }

    // SE-03: Edge cases (empty, untrusted, NaN/Inf, string escaping) & strict JSON parse
    {
        TacticalAnalyzer tactical(spec);
        StatsMatchInfo emptyMi;
        emptyMi.clipId = "empty_clip";
        emptyMi.title  = "Quote \" \\ \n \t \x01 end";
        emptyMi.teamA  = "A";
        emptyMi.teamB  = "B";
        emptyMi.fps    = std::numeric_limits<double>::quiet_NaN();
        emptyMi.totalFrames = 0;
        const StatsIndex emptyIdx = buildStatsIndex(
            emptyMi, spec, tactical, {}, {}, BallContinuityStats{}, Pipeline::BallContinuityAudit{},
            nullptr, nullptr);
        const std::string emptyJson = serializeStatsIndexJson(emptyIdx);

        StatsIndex poisonIdx = emptyIdx;
        poisonIdx.quality.trustedPct    = std::numeric_limits<double>::infinity();
        poisonIdx.teamA.meanWidthM      = -std::numeric_limits<double>::infinity();
        poisonIdx.teamA.meanSpacingM    = std::numeric_limits<double>::quiet_NaN();
        const std::string poisonJson = serializeStatsIndexJson(poisonIdx);

        auto hasBadNumToken = [](const std::string& s) {
            return s.find("NaN") != std::string::npos || s.find("nan") != std::string::npos ||
                   s.find("Inf") != std::string::npos || s.find("inf") != std::string::npos;
        };
        JsonVerifySax h1, h2;
        const bool okEmpty  = sax::parseJson(emptyJson, h1) && h1.sawSchemaV1 &&
                              h1.parsedTitle == emptyMi.title && !hasBadNumToken(emptyJson);
        const bool okPoison = sax::parseJson(poisonJson, h2) && h2.sawSchemaV1 && !hasBadNumToken(poisonJson);
        out.push_back(makeStatsLine("SE-03", "Empty/NaN/Inf guard & RFC 8259 JSON escaping round-trip",
                                    okEmpty && okPoison,
                                    std::string("empty=") + (okEmpty ? "ok" : "FAIL") +
                                    " poison=" + (okPoison ? "ok" : "FAIL")));
    }

    // SE-04: Atomic write (.pid.seq.tmp -> MoveFileExW) & failure cleanup
    {
        const std::string outPath = ofToDataPath("cache/_selftest_stats_index.json", true);
        const std::string dirPath = ofToDataPath("cache/_selftest_stats_dir", true);
        std::filesystem::path outFs, dirFs;
        pathutil::makeFsPath(outPath, outFs);
        pathutil::makeFsPath(dirPath, dirFs);

        auto hasLeftoverTmp = [](const std::filesystem::path& targetFs) {
            std::error_code ecLocal;
            const std::string prefix = pathutil::pathToUtf8(targetFs.filename()) + ".";
            for (const auto& entry : std::filesystem::directory_iterator(targetFs.parent_path(), ecLocal)) {
                const std::string name = pathutil::pathToUtf8(entry.path().filename());
                if (name.rfind(prefix, 0) == 0 && name.size() >= 4u &&
                    name.compare(name.size() - 4u, 4u, ".tmp") == 0) {
                    return true;
                }
            }
            return false;
        };

        std::error_code ec;
        std::filesystem::remove(outFs, ec);
        std::filesystem::remove_all(dirFs, ec);

        {
            std::ofstream seed(outFs, std::ios::binary | std::ios::trunc);
            seed << "SENTINEL";
        }
        StatsIndex idx;
        idx.schemaVersion = 1;
        idx.exportedAtUtc = "2026-01-01T00:00:00Z";
        idx.match.clipId  = "atomic_test";
        idx.match.title   = "Atomic Test";

        const ofLogLevel prevLevel = ofGetLogLevel();
        ofSetLogLevel("StatsExport", OF_LOG_SILENT);
        const bool wroteOk = writeStatsIndexJsonAtomic(outPath, idx);
        std::string readBack;
        JsonVerifySax vh;
        const bool parsedBack = wroteOk && sax::readJsonFileBytes(outPath, readBack) &&
                                sax::parseJson(readBack, vh) && vh.sawSchemaV1 &&
                                vh.parsedTitle == "Atomic Test";
        const bool noTmpOk = !hasLeftoverTmp(outFs);

        std::filesystem::create_directories(dirFs, ec);
        {
            std::ofstream keep(dirFs / "keep.txt", std::ios::binary | std::ios::trunc);
            keep << "KEEP";
        }
        const bool rejDir    = !writeStatsIndexJsonAtomic(dirPath, idx);
        const bool noDirTmp  = !hasLeftoverTmp(dirFs);
        const bool dirIntact = std::filesystem::exists(dirFs / "keep.txt", ec);
        ofSetLogLevel("StatsExport", prevLevel);

        std::filesystem::remove(outFs, ec);
        std::filesystem::remove_all(dirFs, ec);

        const bool pass = parsedBack && noTmpOk && rejDir && noDirTmp && dirIntact;
        out.push_back(makeStatsLine("SE-04", "writeStatsIndexJsonAtomic replace & failure cleanup", pass,
                                    std::string("roundTrip=") + (parsedBack && noTmpOk ? "ok" : "FAIL") +
                                    " failCleanup=" + (rejDir && noDirTmp && dirIntact ? "ok" : "FAIL")));
    }

    return out;
}

} // namespace bv
