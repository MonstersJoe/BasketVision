#include "app/TacticalCardCpu.h"

#include "analysis/BallContinuity.h"
#include "analysis/MetricEngine.h"
#include "analysis/TacticalAnalyzer.h"
#include "app/Pipeline.h"
#include "app/TacticalCardDraw.h"
#include "core/CourtSpec.h"
#include "core/PathUtil.h"
#include "ui/Chalkboard.h"
#include "ui/Theme.h"

#include "ofFileUtils.h"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace bv {
namespace {

bool isAbsolutePathStr(const std::string& p) {
    if (p.size() > 1 && p[1] == ':') return true;
    if (!p.empty() && (p[0] == '/' || p[0] == '\\')) return true;
    std::filesystem::path fsPath;
    return pathutil::makeFsPath(p, fsPath) && fsPath.is_absolute();
}

std::string resolveDataPath(const std::string& p) {
    if (isAbsolutePathStr(p)) return p;
    return ofToDataPath(p, true);
}

std::string fileNameOf(const std::string& p) {
    const std::size_t k = p.find_last_of("/\\");
    return (k == std::string::npos) ? p : p.substr(k + 1);
}

std::string stemOf(const std::string& p) {
    const std::string n = fileNameOf(p);
    const std::size_t d = n.find_last_of('.');
    return (d == std::string::npos) ? n : n.substr(0, d);
}

std::string readEnvVar(const char* name) {
#ifdef _WIN32
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) return {};
    std::string val(raw);
    std::free(raw);
    return val;
#else
    const char* raw = std::getenv(name);
    return raw ? std::string(raw) : std::string();
#endif
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        switch (ch) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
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

const char* teamTag(Team team) {
    if (team == Team::A) return "A";
    if (team == Team::B) return "B";
    return "UNK";
}

void dumpSegmentsJson(const std::string& dumpPath, const std::string& clipName,
                      const ReplayTeamCodes& teams, float fps, double elapsedMs,
                      int q3StartFrame, const std::vector<TacticalSegment>& segments,
                      const BallContinuityStats& ballStats,
                      const Pipeline::BallContinuityAudit& ballAudit) {
    std::filesystem::path fsPath;
    if (!pathutil::makeFsPath(dumpPath, fsPath)) return;
    std::error_code ec;
    if (fsPath.has_parent_path()) {
        std::filesystem::create_directories(fsPath.parent_path(), ec);
    }
    std::ofstream ofs(fsPath, std::ios::binary | std::ios::trunc);
    if (!ofs) return;

    const double rawCovPct = ballStats.liveFrames > 0
        ? (100.0 * static_cast<double>(ballStats.rawLiveBallFrames) / static_cast<double>(ballStats.liveFrames))
        : 0.0;
    const double resCovPct = ballStats.liveFrames > 0
        ? (100.0 * static_cast<double>(ballStats.resolvedLiveBallFrames) / static_cast<double>(ballStats.liveFrames))
        : 0.0;
    const double maxStepM = std::isfinite(ballAudit.maxStepM) ? static_cast<double>(ballAudit.maxStepM) : 0.0;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"clip\":\"" << jsonEscape(clipName) << "\""
        << ",\"teamA\":\"" << jsonEscape(teams.a) << "\""
        << ",\"teamB\":\"" << jsonEscape(teams.b) << "\""
        << ",\"fps\":" << static_cast<double>(fps)
        << ",\"elapsedMs\":" << elapsedMs
        << ",\"q3StartFrame\":" << q3StartFrame
        << ",\"ballContinuity\":{"
        << "\"totalFrames\":" << ballStats.totalFrames
        << ",\"trustedFrames\":" << ballStats.trustedFrames
        << ",\"liveFrames\":" << ballStats.liveFrames
        << ",\"deadBallFrames\":" << ballStats.deadBallFrames
        << ",\"rawLiveBallFrames\":" << ballStats.rawLiveBallFrames
        << ",\"resolvedLiveBallFrames\":" << ballStats.resolvedLiveBallFrames
        << ",\"rawLiveCoveragePct\":" << rawCovPct
        << ",\"resolvedLiveCoveragePct\":" << resCovPct
        << ",\"filledTotal\":" << ballStats.filledTotal
        << ",\"filledCarrierHold\":" << ballStats.filledCarrierHold
        << ",\"filledInterpolated\":" << ballStats.filledInterpolated
        << ",\"case1SameCarrierGaps\":" << ballStats.case1SameCarrierGaps
        << ",\"case1Frames\":" << ballStats.case1Frames
        << ",\"case2ShortPassGaps\":" << ballStats.case2ShortPassGaps
        << ",\"case2ShortPassFrames\":" << ballStats.case2ShortPassFrames
        << ",\"case2ShortFlightGaps\":" << ballStats.case2ShortFlightGaps
        << ",\"case2ShortFlightFrames\":" << ballStats.case2ShortFlightFrames
        << ",\"case3MidTransferGaps\":" << ballStats.case3MidTransferGaps
        << ",\"case3Frames\":" << ballStats.case3Frames
        << ",\"case4BoundaryGaps\":" << ballStats.case4BoundaryGaps
        << ",\"case4Frames\":" << ballStats.case4Frames
        << ",\"rejectedContinuityGaps\":" << ballStats.rejectedContinuityGaps
        << ",\"deadBallSkipped\":" << ballStats.deadBallSkipped
        << ",\"elapsedMs\":" << ballStats.elapsedMs
        << ",\"deadBallOverlap\":" << ballAudit.deadBallOverlap
        << ",\"untrustedOverlap\":" << ballAudit.untrustedOverlap
        << ",\"rawOverwrite\":" << ballAudit.rawOverwrite
        << ",\"jumpsOver35m\":" << ballAudit.jumpsOver35m
        << ",\"maxStepM\":" << maxStepM
        << "}"
        << ",\"segments\":[";
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const TacticalSegment& seg = segments[i];
        const double dur  = std::max(0.0, seg.endSec - seg.startSec);
        const double conf = std::isfinite(seg.confidence) ? static_cast<double>(seg.confidence) : 0.0;
        if (i > 0) oss << ",";
        oss << "\n{\"i\":" << seg.index
            << ",\"lo\":" << seg.startFrame
            << ",\"hi\":" << seg.endFrame
            << ",\"dur\":" << dur
            << ",\"half\":" << seg.attackHalf
            << ",\"off\":\"" << teamTag(seg.offenseTeam) << "\""
            << ",\"kind\":\"" << segmentKindName(seg.kind) << "\""
            << ",\"pid\":" << seg.possessionId
            << ",\"conf\":" << conf
            << ",\"cont\":" << (seg.continuedFromPrev ? "true" : "false")
            << "}";
    }
    oss << "\n]}\n";
    const std::string payload = oss.str();
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
}

} // namespace

// Resolve matchup selection IDs from optional CLI jersey filters, ensuring single-jersey
// requests pair with an opposing-team matchup (never self or a teammate).
void resolveMatchupSelectionPair(const std::vector<Track>& tracks,
                                 const std::vector<MatchupLink>& matchups,
                                 const std::string& jerseyA,
                                 const std::string& jerseyB,
                                 int& selA,
                                 int& selB) {
    auto findTrackBySid = [&](int sid) -> const Track* {
        if (sid < 0) return nullptr;
        for (const Track& tr : tracks) {
            if (tr.selectionId() == sid) return &tr;
        }
        return nullptr;
    };
    auto findJersey = [&](const std::string& j, Team prefer) -> int {
        if (j.empty()) return -1;
        int fb = -1;
        for (const Track& tr : tracks) {
            if (tr.jerseyNumber == j) {
                if (prefer == Team::Unknown || tr.team == prefer) return tr.selectionId();
                if (fb < 0) fb = tr.selectionId();
            }
        }
        return fb;
    };
    auto findOpposingPartner = [&](int anchorSid) -> int {
        const Track* anchor = findTrackBySid(anchorSid);
        const Team anchorTeam = anchor ? anchor->team : Team::Unknown;
        auto isValidOpponent = [&](int candSid) -> bool {
            if (candSid < 0 || candSid == anchorSid) return false;
            const Track* cand = findTrackBySid(candSid);
            if (!cand) return false;
            if (anchorTeam == Team::A) return cand->team == Team::B;
            if (anchorTeam == Team::B) return cand->team == Team::A;
            return cand->team != Team::Unknown;
        };

        // 1. Prefer an assigned opposing matchup link involving anchorSid.
        int bestSid = -1;
        float bestDist = 1e9f;
        for (const MatchupLink& lk : matchups) {
            int candSid = -1;
            if (lk.offenseId == anchorSid && isValidOpponent(lk.defenseId)) {
                candSid = lk.defenseId;
            } else if (lk.defenseId == anchorSid && isValidOpponent(lk.offenseId)) {
                candSid = lk.offenseId;
            }
            if (candSid >= 0 && (bestSid < 0 || (std::isfinite(lk.distM) && lk.distM < bestDist))) {
                if (std::isfinite(lk.distM)) bestDist = lk.distM;
                bestSid = candSid;
            }
        }
        if (bestSid >= 0) return bestSid;

        // 2. Fall back to the nearest valid player on the opposite team.
        if (anchor && std::isfinite(anchor->courtM.x) && std::isfinite(anchor->courtM.y)) {
            for (const Track& tr : tracks) {
                const int candSid = tr.selectionId();
                if (!isValidOpponent(candSid)) continue;
                if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                const float d = std::hypot(tr.courtM.x - anchor->courtM.x, tr.courtM.y - anchor->courtM.y);
                if (d < bestDist) {
                    bestDist = d;
                    bestSid = candSid;
                }
            }
            if (bestSid >= 0) return bestSid;
        }

        // 3. Final fallback: any valid player on the opposite team.
        for (const Track& tr : tracks) {
            const int candSid = tr.selectionId();
            if (isValidOpponent(candSid)) return candSid;
        }
        return -1;
    };

    selA = findJersey(jerseyA, Team::A);
    selB = findJersey(jerseyB, Team::B);
    if (selA < 0 && selB < 0) {
        if (!matchups.empty()) {
            const MatchupLink* closest = &matchups.front();
            for (const MatchupLink& lk : matchups) {
                if (lk.distM < closest->distM) closest = &lk;
            }
            selA = closest->offenseId;
            selB = closest->defenseId;
        }
    } else if (selA >= 0 && selB < 0) {
        selB = findOpposingPartner(selA);
    } else if (selA < 0 && selB >= 0) {
        selA = findOpposingPartner(selB);
    }
}

int runTacticalCardCli(const CardCliOptions& opt) {
    const std::string video = opt.video.empty() ? "data/wasdal_seg.mp4" : opt.video;
    PipelineConfig cfg;
    Pipeline pipe;
    if (!pipe.init(cfg)) {
        std::cerr << "card: pipeline init failed\n";
        return 2;
    }
    if (!pipe.openVideo(video, false)) {
        std::cerr << "card: openVideo failed: " << video << "\n";
        return 3;
    }
    const std::string cacheDir = !pipe.cacheDir().empty()
        ? pipe.cacheDir()
        : FrameCache::cacheDirFor(ofToDataPath(cfg.cacheRoot, true), video);
    ReplayTeamCodes teams;
    if (!pipe.loadResults(Pipeline::resultsPathFor(cacheDir), &teams)) {
        std::cerr << "card: cached tracks.json not found for " << video << "\n";
        return 4;
    }

    const int totalFrames = pipe.frameCount();
    const float fps = std::max(1.f, pipe.fps());
    const int frameIdx = std::max(0, std::min(opt.frame, totalFrames - 1));

    TacticalAnalyzer tactical(pipe.spec());
    MetricEngine metricEng(pipe.spec());

    // Build calibrated shot/possession segments via single-lock O(N) bulk summaries
    std::vector<FrameSummary> summaries;
    pipe.buildAllFrameSummaries(summaries);
    SegmentBuildOptions segOpts;
    segOpts.q3StartFrame = pipe.matchMetadata().q3StartFrame;
    const auto tSeg0 = std::chrono::steady_clock::now();
    const std::vector<TacticalSegment> segments = tactical.buildSegments(summaries, fps, segOpts);
    pipe.setDirectionSpans(tactical.directionSpans());
    const double segElapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tSeg0).count();
    const BallContinuityStats ballStats = pipe.resolveOccludedBalls(segments);
    const std::string dumpPath = readEnvVar("BV_DUMP_SEGMENTS");
    if (!dumpPath.empty()) {
        const std::string clipLabel = !pipe.clipId().empty() ? pipe.clipId() : stemOf(video);
        const Pipeline::BallContinuityAudit ballAudit = pipe.auditResolvedBalls(segments);
        dumpSegmentsJson(dumpPath, clipLabel, teams, fps, segElapsedMs, segOpts.q3StartFrame,
                         segments, ballStats, ballAudit);
    }
    int activeSeg = -1;
    for (const TacticalSegment& seg : segments) {
        if (frameIdx >= seg.startFrame && frameIdx <= seg.endFrame) {
            activeSeg = seg.index;
            break;
        }
    }

    FrameResult rawRes;
    if (!pipe.resultAt(frameIdx, rawRes)) {
        std::cerr << "card: no analysis result for frame " << frameIdx << "\n";
        return 5;
    }
    FrameTracks baseFrame;
    if (!pipe.replayTracksAt(frameIdx, baseFrame)) {
        baseFrame = pipe.replayTracks(rawRes);
    }
    FrameTracks cardScratch;
    const bool cardAPos = tactical.teamAAttacksPositiveX(
        frameIdx, pipe.teamAAttacksPositiveXAt(frameIdx));
    const bool cardMetricFlagA = TacticalAnalyzer::metricEngineFlagForAttackDir(cardAPos);
    auto computeStage2CardMetrics = [&](const FrameTracks& src, float distA, float distB,
                                        TeamMetrics& outA, TeamMetrics& outB) {
        filterStage2DisplayTracks(src, cardScratch);
        outA = metricEng.team(cardScratch, Team::A, cardMetricFlagA);
        outB = metricEng.team(cardScratch, Team::B, !cardMetricFlagA);
        outA.distanceCovered = distA;
        outB.distanceCovered = distB;
    };

    TeamMetrics baseMetricsA = rawRes.metricsA;
    TeamMetrics baseMetricsB = rawRes.metricsB;
    if (rawRes.calib.trusted) {
        computeStage2CardMetrics(baseFrame, rawRes.metricsA.distanceCovered, rawRes.metricsB.distanceCovered,
                                 baseMetricsA, baseMetricsB);
    }

    std::vector<WhatIfOverride> overrides;
    bool activeIsA = true;
    if (opt.demoWhatIf) {
        const Track* targetDef = nullptr;
        for (const Track& tr : baseFrame.tracks) {
            if (tr.team == Team::B && (tr.jerseyNumber == "26" || tr.jerseyNumber == "31")) {
                targetDef = &tr;
                break;
            }
        }
        if (!targetDef) {
            for (const Track& tr : baseFrame.tracks) {
                if (tr.team == Team::B) { targetDef = &tr; break; }
            }
        }
        if (targetDef) {
            const glm::vec2 orig = targetDef->courtM;
            const glm::vec2 moved(std::clamp(orig.x - 2.2f, 1.f, pipe.spec().length - 1.f),
                                  std::clamp(orig.y + 2.4f, 1.f, pipe.spec().width - 1.f));
            overrides.push_back({targetDef->selectionId(), orig, moved});
            activeIsA = false;
        }
    }

    const FrameTracks dispFrame = overrides.empty() ? baseFrame : tactical.applyOverrides(baseFrame, overrides);
    TeamMetrics metricsA = baseMetricsA;
    TeamMetrics metricsB = baseMetricsB;
    if (!overrides.empty()) {
        computeStage2CardMetrics(dispFrame, baseMetricsA.distanceCovered, baseMetricsB.distanceCovered,
                                 metricsA, metricsB);
    }

    const Team segOffense = (activeSeg >= 0 &&
                             segments[static_cast<std::size_t>(activeSeg)].kind != SegmentKind::DeadBall)
                                ? segments[static_cast<std::size_t>(activeSeg)].offenseTeam
                                : Team::Unknown;
    const std::vector<MatchupLink> matchups = rawRes.calib.trusted
        ? tactical.computeMatchups(dispFrame, segOffense) : std::vector<MatchupLink>{};

    const MatchMetadata& matchMeta = pipe.matchMetadata();
    const ui::TeamBranding branding = ui::makeTeamBranding(teams.a, teams.b,
                                                           matchMeta.teamAColorHex, matchMeta.teamBColorHex);

    int selA = -1, selB = -1;
    PairwiseSeries pairwise;
    if (opt.matchup) {
        resolveMatchupSelectionPair(dispFrame.tracks, matchups, opt.jerseyA, opt.jerseyB, selA, selB);
        if (selA >= 0 && selB >= 0 && selA != selB) {
            const int lo = (activeSeg >= 0) ? segments[static_cast<std::size_t>(activeSeg)].startFrame
                                            : std::max(0, frameIdx - 300);
            const int hi = (activeSeg >= 0) ? segments[static_cast<std::size_t>(activeSeg)].endFrame
                                            : std::min(totalFrames - 1, frameIdx + 300);
            Team tA = Team::Unknown, tB = Team::Unknown;
            std::string jA, jB;
            auto provider = [&](int fIdx, FrameTracks& out) -> bool {
                if (fIdx < 0 || static_cast<std::size_t>(fIdx) >= summaries.size() ||
                    !summaries[static_cast<std::size_t>(fIdx)].calibTrusted) {
                    return false;
                }
                if (!pipe.replayTracksAt(fIdx, out)) return false;
                for (const Track& tr : out.tracks) {
                    if (tA == Team::Unknown && tr.selectionId() == selA) { tA = tr.team; jA = tr.jerseyNumber; }
                    if (tB == Team::Unknown && tr.selectionId() == selB) { tB = tr.team; jB = tr.jerseyNumber; }
                }
                return true;
            };
            pairwise = tactical.buildPairwiseSeries(lo, hi, provider, selA, selB);
            if (tA != Team::Unknown) {
                pairwise.labelA = std::string(ui::teamCode(tA, branding)) +
                                  (jA.empty() ? (" " + pairwise.labelA) : (" #" + jA));
            }
            if (tB != Team::Unknown) {
                pairwise.labelB = std::string(ui::teamCode(tB, branding)) +
                                  (jB.empty() ? (" " + pairwise.labelB) : (" #" + jB));
            }
        }
    }

    ui::Chalkboard chalk;
    if (opt.demoChalk) {
        const int lo = (activeSeg >= 0) ? segments[static_cast<std::size_t>(activeSeg)].startFrame : std::max(0, frameIdx - 90);
        const int hi = (activeSeg >= 0) ? segments[static_cast<std::size_t>(activeSeg)].endFrame : std::min(totalFrames - 1, frameIdx + 90);
        auto findDemoSnap = [&](const glm::vec2& pt, float maxDistM, int excludeSid = -1) -> int {
            if (segOffense != Team::Unknown) {
                int   bestOff  = -1;
                float bestDist = maxDistM;
                for (const Track& tr : dispFrame.tracks) {
                    if (tr.team != segOffense || (!tr.onCourt && !tr.replayEstimated)) continue;
                    if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                    const int sid = tr.selectionId();
                    if (sid < 0 || sid == excludeSid) continue;
                    const float d = glm::distance(tr.courtM, pt);
                    if (d <= bestDist) {
                        bestDist = d;
                        bestOff  = sid;
                    }
                }
                if (bestOff >= 0) return bestOff;
            }
            return ui::Chalkboard::findSnapPlayer(dispFrame, pt, maxDistM, excludeSid);
        };

        const glm::vec2 passStartM{25.4f, 1.5f};
        const glm::vec2 runStartM{20.6f, 4.9f};
        const int runAnchorId  = findDemoSnap(runStartM, 3.0f);
        const int passAnchorId = findDemoSnap(passStartM, 3.0f, runAnchorId);
        auto trackTeamOf = [&](int sid) -> Team {
            if (sid < 0) return Team::Unknown;
            for (const Track& tr : dispFrame.tracks) {
                if (tr.selectionId() == sid) return tr.team;
            }
            return Team::Unknown;
        };
        const Team passTeam = trackTeamOf(passAnchorId);
        const Team runTeam  = trackTeamOf(runAnchorId);
        const int passEndId = (passAnchorId >= 0 && runAnchorId >= 0 &&
                               passAnchorId != runAnchorId &&
                               passTeam != Team::Unknown && passTeam == runTeam)
                                  ? runAnchorId : -1;

        chalk.addStroke({ui::ChalkTool::PassArrow,  passStartM,     {20.6f, 4.9f},  lo, hi, Team::Unknown, passAnchorId, passEndId});
        chalk.addStroke({ui::ChalkTool::RunArrow,   runStartM,      {25.2f, 6.8f},  lo, hi, Team::Unknown, runAnchorId,  -1});
        chalk.addStroke({ui::ChalkTool::ZoneCircle, {25.2f, 6.8f},  {26.55f, 6.8f}, lo, hi, Team::Unknown, -1,           -1});
        chalk.addStroke({ui::ChalkTool::ScreenBar,  {20.0f, 10.6f}, {21.5f, 8.8f},  lo, hi, Team::Unknown, -1,           -1});
    }

    ofPixels rgbPix;
    const int videoSrcIdx = pipe.videoSourceFrame(frameIdx);
    const bool hasVideo = pipe.readFramePixels(videoSrcIdx, rgbPix) && rgbPix.isAllocated();
    const CourtModel* frameModel = rawRes.calib.trusted ? pipe.courtModelAt(videoSrcIdx) : nullptr;

    TacticalCardData card;
    card.clipFileName = fileNameOf(video);
    card.frameIdx     = frameIdx;
    card.totalFrames  = totalFrames;
    card.fps          = fps;
    card.spec         = &pipe.spec();
    card.rawRes       = &rawRes;
    card.dispFrame    = &dispFrame;
    card.baseMetricsA = &baseMetricsA;
    card.baseMetricsB = &baseMetricsB;
    card.metricsA     = &metricsA;
    card.metricsB     = &metricsB;
    card.rgbPixels    = hasVideo ? &rgbPix : nullptr;
    card.frameModel   = frameModel;
    card.segments     = &segments;
    card.activeSeg    = activeSeg;
    card.segAttackHalf = (activeSeg >= 0 && static_cast<std::size_t>(activeSeg) < segments.size() &&
                          segments[static_cast<std::size_t>(activeSeg)].kind != SegmentKind::DeadBall)
                             ? segments[static_cast<std::size_t>(activeSeg)].attackHalf
                             : -1;
    card.matchups     = &matchups;
    card.overrides    = &overrides;
    card.pairwise     = &pairwise;
    card.chalk        = &chalk;
    card.branding     = branding;
    card.matchupMode  = opt.matchup;
    card.showGuard    = opt.guard;
    card.demoChalk    = opt.demoChalk;
    card.demoWhatIf   = opt.demoWhatIf;
    card.activeIsA    = activeIsA;
    card.selA         = selA;
    card.selB         = selB;

    const cv::Mat canvas = renderTacticalCardCanvas(card);

    std::string outPath = opt.outPath.empty()
                              ? resolveDataPath("exports/card_" + stemOf(video) + "_f" + std::to_string(frameIdx) + ".png")
                              : resolveDataPath(opt.outPath);
    std::filesystem::path outFsPath;
    if (!pathutil::makeFsPath(outPath, outFsPath)) {
        std::cerr << "card: invalid output path: " << outPath << "\n";
        return 6;
    }
    std::error_code ec;
    if (outFsPath.has_parent_path()) {
        std::filesystem::create_directories(outFsPath.parent_path(), ec);
    }
    std::vector<unsigned char> encodedPng;
    encodedPng.reserve(1024u * 1024u);
    if (!cv::imencode(".png", canvas, encodedPng,
                      {cv::IMWRITE_PNG_COMPRESSION, 1,
                       cv::IMWRITE_PNG_STRATEGY, cv::IMWRITE_PNG_STRATEGY_RLE})) {
        std::cerr << "card: cv::imencode failed: " << outPath << "\n";
        return 6;
    }
    std::ofstream ofs(outFsPath, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::cerr << "card: failed to open output file: " << outPath << "\n";
        return 6;
    }
    ofs.write(reinterpret_cast<const char*>(encodedPng.data()), static_cast<std::streamsize>(encodedPng.size()));
    ofs.flush();
    if (!ofs) {
        std::cerr << "card: failed to write output file: " << outPath << "\n";
        return 6;
    }

    std::cout << "[card] wrote " << outPath << " (" << canvas.cols << "x" << canvas.rows << ")"
              << " frame=" << frameIdx
              << " segments=" << segments.size()
              << " activeSeg=" << activeSeg
              << " matchups=" << matchups.size()
              << " strokes=" << chalk.countAtFrame(frameIdx)
              << " whatIf=" << overrides.size();
    if (opt.matchup) {
        std::cout << " pair=" << pairwise.labelA << "_vs_" << pairwise.labelB
                  << " meas=" << pairwise.measuredFrames
                  << " est=" << pairwise.estimatedFrames
                  << " events=" << pairwise.events.size();
    }
    std::cout << "\n";
    return 0;
}

} // namespace bv
