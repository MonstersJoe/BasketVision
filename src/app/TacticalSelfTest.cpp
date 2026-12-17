#include "app/TacticalSelfTest.h"

#include "analysis/MetricEngine.h"
#include "analysis/TacticalAnalyzer.h"
#include "app/ClipJobRunner.h"
#include "app/CourtReferences.h"
#include "app/Pipeline.h"
#include "app/ReplayEntities.h"
#include "app/ResultsIo.h"
#include "app/SessionStore.h"
#include "app/TacticalCardCpu.h"
#include "app/TacticalCardDraw.h"
#include "core/CourtSpec.h"
#include "core/PathUtil.h"
#include "io/VideoDecoder.h"
#include "vision/ColorFeature.h"
#include "ui/Chalkboard.h"
#include "ui/ControlDeck.h"
#include "ui/FloorOcclusion.h"
#include "ui/Layout.h"
#include "ui/MatchupPanel.h"
#include "ui/MinimapView.h"
#include "ui/Shell.h"
#include "ui/SidePanel.h"
#include "ui/Theme.h"
#include "ui/TunerPanel.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace bv {
namespace {

ModuleTestLine makeLine(const char* id, const char* title, bool pass, const std::string& detail) {
    ModuleTestLine l;
    l.module = "Tactical";
    l.id     = id;
    l.title  = title;
    l.pass   = pass;
    l.detail = detail;
    return l;
}

std::string toLowerAscii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

} // namespace

std::vector<ModuleTestLine> runTacticalSelfTest() {
    std::vector<ModuleTestLine> out;

    const std::string video = "data/wasdal_seg.mp4";
    PipelineConfig cfg;
    Pipeline pipe;
    ReplayTeamCodes teams;
    const std::string cacheDir = FrameCache::cacheDirFor(ofToDataPath(cfg.cacheRoot, true), video);
    const bool loaded = pipe.init(cfg) && pipe.openVideo(video, false) &&
                        pipe.loadResults(Pipeline::resultsPathFor(cacheDir), &teams);
    if (!loaded) {
        out.push_back(makeLine("TC-00", "load cached wasdal_seg.mp4 replay", false,
                               "could not open cache/tracks.json for data/wasdal_seg.mp4"));
        // TC-11: ResultsIo float overflow (1e309 / 1e50) & transactional cal array guards
    bool tc11 = false;
    std::string tc11Detail;
    {
        const std::string tmpGuardPath = ofToDataPath("cache/_selftest_results_guard.json", true);
        auto writeGuard = [&](const std::string& body) {
            std::ofstream os(tmpGuardPath, std::ios::binary | std::ios::trunc);
            os.write(body.data(), static_cast<std::streamsize>(body.size()));
        };
        const ofLogLevel prevLevel = ofGetLogLevel();
        ofSetLogLevel("Pipeline", OF_LOG_SILENT);
        ofSetLogLevel("ResultsIo", OF_LOG_SILENT);

        LoadedTracksPayload p;
        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":1e309,\"ok\":true}]}");
        const bool rejDoubleInf = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"tr\":[{\"id\":1,\"cf\":1e50}]}]}");
        const bool rejFloatOverTrack = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"cal\":[true,true,1e50,0.5,1.0,false,0.0,0]}]}");
        const bool rejFloatOverCal = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"mA\":{\"w\":-1e50}}]}");
        const bool rejFloatOverMetric = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"cal\":[1,0,0]}]}");
        const bool rejTruncCal100 = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"cal\":[true,false,0.5]}]}");
        const bool rejTruncCalShort = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"mode\":\"iou\",\"reason\":\"ok\",\"cal\":[true,true,0.85,0.5,2.1,false,1.5,4]}]}");
        const bool okValidCal = loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p) &&
                                p.loadedFrames == 1 &&
                                p.results[0].calib.valid &&
                                p.results[0].calib.trusted &&
                                p.results[0].calib.mode == "iou" &&
                                p.results[0].calib.reason == "ok" &&
                                std::fabs(p.results[0].calib.score - 0.85f) < 1e-5f &&
                                p.results[0].calib.heldFrames == 4;

        ofSetLogLevel("ResultsIo", prevLevel);
        ofSetLogLevel("Pipeline", prevLevel);
        if (ofFile::doesFileExist(tmpGuardPath)) ofFile::removeFile(tmpGuardPath, false);

        tc11 = rejDoubleInf && rejFloatOverTrack && rejFloatOverCal && rejFloatOverMetric &&
               rejTruncCal100 && rejTruncCalShort && okValidCal;
        tc11Detail = std::string("1e309=") + (rejDoubleInf ? "rej" : "FAIL") +
                     " 1e50=" + ((rejFloatOverTrack && rejFloatOverCal && rejFloatOverMetric) ? "rej" : "FAIL") +
                     " truncCal=" + ((rejTruncCal100 && rejTruncCalShort) ? "rej" : "FAIL") +
                     " validCal=" + (okValidCal ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-11", "ResultsIo float overflow (1e309/1e50) & transactional cal array guards", tc11, tc11Detail));

    // TC-12: saveTracksJson atomic write & failure cleanup
    bool tc12 = false;
    std::string tc12Detail;
    {
        const std::string atomicPath = ofToDataPath("cache/_selftest_atomic_tracks.json", true);
        const std::string atomicTmp  = atomicPath + ".tmp";
        const std::string failDir    = ofToDataPath("cache/_selftest_atomic_dir", true);
        const std::string failTmp    = failDir + ".tmp";

        std::filesystem::path atomicFs, atomicTmpFs, failDirFs, failTmpFs;
        pathutil::makeFsPath(atomicPath, atomicFs);
        pathutil::makeFsPath(atomicTmp, atomicTmpFs);
        pathutil::makeFsPath(failDir, failDirFs);
        pathutil::makeFsPath(failTmp, failTmpFs);

        std::error_code ec;
        std::filesystem::remove(atomicFs, ec);
        std::filesystem::remove(atomicTmpFs, ec);
        std::filesystem::remove_all(failDirFs, ec);
        std::filesystem::remove(failTmpFs, ec);

        {
            std::ofstream seed(atomicFs, std::ios::binary | std::ios::trunc);
            seed << "SENTINEL_KEEP";
        }
        std::vector<FrameResult> oneRes(1);
        oneRes[0].ok = true;
        oneRes[0].frame.frameIndex = 0;
        oneRes[0].frame.timeSec = 0.0;
        std::vector<char> oneHave(1, 1);

        const ofLogLevel prevLevel = ofGetLogLevel();
        ofSetLogLevel("Pipeline", OF_LOG_SILENT);
        const bool savedOk = saveTracksJson(atomicPath, 1280, 720, 60.f, 1, pipe.spec(), teams, false, oneRes, oneHave, false);
        LoadedTracksPayload loadedBack;
        const bool reloadedOk = savedOk && loadTracksJson(atomicPath, 1, 1280, 720, false, loadedBack) &&
                                loadedBack.loadedFrames == 1;
        const bool noTmpAfterSave = !std::filesystem::exists(atomicTmpFs, ec);

        std::filesystem::create_directories(failDirFs, ec);
        {
            std::ofstream keep(failDirFs / "keep.txt", std::ios::binary | std::ios::trunc);
            keep << "KEEP";
        }
        const bool failRejected = !saveTracksJson(failDir, 1280, 720, 60.f, 1, pipe.spec(), teams, false, oneRes, oneHave, false);
        const bool noTmpAfterFail = !std::filesystem::exists(failTmpFs, ec);
        const bool dirPreserved   = std::filesystem::exists(failDirFs / "keep.txt", ec);
        ofSetLogLevel("Pipeline", prevLevel);

        std::filesystem::remove(atomicFs, ec);
        std::filesystem::remove(atomicTmpFs, ec);
        std::filesystem::remove_all(failDirFs, ec);
        std::filesystem::remove(failTmpFs, ec);

        tc12 = savedOk && reloadedOk && noTmpAfterSave && failRejected && noTmpAfterFail && dirPreserved;
        tc12Detail = std::string("atomicSave=") + (reloadedOk && noTmpAfterSave ? "ok" : "FAIL") +
                     " failCleanup=" + (failRejected && noTmpAfterFail && dirPreserved ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-12", "saveTracksJson atomic write & failure cleanup", tc12, tc12Detail));

    return out;
    }

    const int nFrames = pipe.frameCount();
    const float fps   = std::max(1.f, pipe.fps());
    TacticalAnalyzer tactical(pipe.spec());
    MetricEngine     metrics(pipe.spec());

    // TC-01: Real wasdal_seg.mp4 3,623-frame shot & half-court segmentation
    std::vector<FrameSummary> summaries;
    summaries.reserve(static_cast<std::size_t>(nFrames));
    FrameSummary sb;
    for (int i = 0; i < nFrames; ++i) {
        if (pipe.frameSummaryAt(i, sb)) summaries.push_back(sb);
        else {
            FrameSummary empty;
            empty.frameIndex = i;
            empty.timeSec    = static_cast<double>(i) / fps;
            summaries.push_back(empty);
        }
    }
    const std::vector<TacticalSegment> segs = tactical.buildSegments(summaries, fps);
    int segAt1254 = -1;
    bool cutawayExcluded = true;
    for (const TacticalSegment& s : segs) {
        if (1254 >= s.startFrame && 1254 <= s.endFrame) segAt1254 = s.index;
        if (2000 >= s.startFrame && 2000 <= s.endFrame) cutawayExcluded = false;
    }
    const bool tc01 = segs.size() >= 5 &&
                      cutawayExcluded &&
                      segs[0].startFrame == 0 &&
                      segs[0].attackHalf == 0 &&
                      segs[0].offenseTeam == Team::B &&
                      segAt1254 >= 1 &&
                      segs[static_cast<std::size_t>(segAt1254)].attackHalf == 1 &&
                      segs[static_cast<std::size_t>(segAt1254)].offenseTeam == Team::A;
    {
        std::ostringstream ds;
        ds << "segments=" << segs.size() << " cutawayExcluded=" << (cutawayExcluded ? "yes" : "no")
           << " seg0=[" << (segs.empty() ? -1 : segs[0].startFrame) << ".." << (segs.empty() ? -1 : segs[0].endFrame)
           << "] half=" << (segs.empty() ? -1 : segs[0].attackHalf)
           << " off=" << (segs.empty() ? -1 : static_cast<int>(segs[0].offenseTeam))
           << " segAt1254=" << segAt1254;
        if (segAt1254 >= 0) {
            const auto& s1 = segs[static_cast<std::size_t>(segAt1254)];
            ds << " [" << s1.startFrame << ".." << s1.endFrame << "] half=" << s1.attackHalf
               << " off=" << static_cast<int>(s1.offenseTeam);
        }
        out.push_back(makeLine("TC-01", "wasdal_seg 3,623-frame shot & half-court segmentation", tc01, ds.str()));
    }

    // TC-02: Real frame 919 nearest-defender matchups & OPEN flags
    FrameResult raw919;
    const bool have919 = pipe.resultAt(919, raw919) && raw919.calib.trusted;
    const FrameTracks replay919 = have919 ? pipe.replayTracks(raw919) : FrameTracks{};
    const auto links919 = tactical.computeMatchups(replay919, Team::A, 3.5f);
    bool tc02 = have919 && links919.size() >= 3;
    int openCnt = 0;
    for (const MatchupLink& lk : links919) {
        if (!std::isfinite(lk.distM) || lk.distM < 0.f) tc02 = false;
        if (lk.openLook != (lk.distM >= 3.5f)) tc02 = false;
        if (lk.openLook) ++openCnt;
    }
    out.push_back(makeLine("TC-02", "wasdal_seg f=919 nearest-defender matchups & OPEN check", tc02,
                           "links=" + std::to_string(links919.size()) + " open=" + std::to_string(openCnt)));

    // TC-03: Real WAS #7 vs DAL #26 pairwise screen curve across frame 1254
    FrameResult raw1254;
    const bool have1254 = pipe.resultAt(1254, raw1254) && raw1254.calib.trusted;
    const FrameTracks replay1254 = have1254 ? pipe.replayTracks(raw1254) : FrameTracks{};
    int sid7 = -1, sid26 = -1;
    for (const Track& tr : replay1254.tracks) {
        if (tr.team == Team::A && tr.jerseyNumber == "7")  sid7  = tr.selectionId();
        if (tr.team == Team::B && tr.jerseyNumber == "26") sid26 = tr.selectionId();
    }
    PairwiseSeries p1254;
    if (sid7 >= 0 && sid26 >= 0 && segAt1254 >= 0) {
        const auto& s1 = segs[static_cast<std::size_t>(segAt1254)];
        FrameResult tmp;
        auto provider = [&](int fIdx, FrameTracks& dst) -> bool {
            if (!pipe.resultAt(fIdx, tmp) || !tmp.calib.trusted) return false;
            dst = pipe.replayTracks(tmp);
            return true;
        };
        p1254 = tactical.buildPairwiseSeries(s1.startFrame, s1.endFrame, provider, sid7, sid26);
    }
    const bool tc03 = sid7 >= 0 && sid26 >= 0 &&
                      p1254.measuredFrames >= 100 &&
                      p1254.estimatedFrames >= 100 &&
                      p1254.medianMeasuredM > 0.f &&
                      p1254.minAnyM >= 0.f && p1254.minAnyM < 1.5f &&
                      !p1254.events.empty();
    {
        std::ostringstream ds;
        ds << "meas=" << p1254.measuredFrames << " est=" << p1254.estimatedFrames
           << " med=" << p1254.medianMeasuredM << "m minAny=" << p1254.minAnyM
           << "m events=" << p1254.events.size();
        out.push_back(makeLine("TC-03", "wasdal_seg WAS #7 vs DAL #26 screen curve & occlusion bridge", tc03, ds.str()));
    }

    // TC-04: Real frame 919 What-If non-destructive sandbox
    bool tc04 = false;
    std::string tc04Detail = "missing DAL #26 at f=919";
    FrameTracks stage2_919 = replay919;
    for (Track& t : stage2_919.tracks) {
        if (t.replayEstimated || t.visible) {
            t.onCourt  = true;
            t.visible  = true;
            t.occluded = false;
            t.lostSec  = 0.f;
        }
    }
    for (const Track& tr : stage2_919.tracks) {
        if (tr.team == Team::B && tr.jerseyNumber == "26") {
            const TeamMetrics baseB = metrics.team(stage2_919, Team::B, false);
            const glm::vec2 moved(std::clamp(tr.courtM.x - 2.2f, 1.f, pipe.spec().length - 1.f),
                                  std::clamp(tr.courtM.y + 2.4f, 1.f, pipe.spec().width - 1.f));
            const FrameTracks edited = tactical.applyOverrides(stage2_919, {{tr.selectionId(), tr.courtM, moved}});
            const TeamMetrics editB  = metrics.team(edited, Team::B, false);
            FrameResult verifyRaw;
            pipe.resultAt(919, verifyRaw);
            const FrameTracks verifyReplay = pipe.replayTracks(verifyRaw);
            glm::vec2 afterCheck{0.f, 0.f};
            for (const Track& q : verifyReplay.tracks) {
                if (q.selectionId() == tr.selectionId()) afterCheck = q.courtM;
            }
            const bool cacheImmutable = glm::distance(afterCheck, tr.courtM) < 1e-5f;
            const bool metricsChanged = editB.valid && baseB.valid &&
                                        std::fabs(editB.area - baseB.area) > 0.5f;
            tc04 = cacheImmutable && metricsChanged;
            std::ostringstream ds;
            ds << "areaB " << baseB.area << " -> " << editB.area
               << " cacheImmutable=" << (cacheImmutable ? "yes" : "no");
            tc04Detail = ds.str();
            break;
        }
    }
    out.push_back(makeLine("TC-04", "wasdal_seg f=919 non-destructive What-If sandbox recompute", tc04, tc04Detail));

    // TC-05: Per-frame courtModelAt, out-of-bounds guards & homography singularity rejection
    const CourtModel* cm919  = pipe.courtModelAt(919);
    const CourtModel* cm937  = pipe.courtModelAt(937);
    const CourtModel* cm2000 = pipe.courtModelAt(2000); // Cutaway must be nullptr
    const CourtModel* cmNeg  = pipe.courtModelAt(-1);
    const CourtModel* cmOob  = pipe.courtModelAt(nFrames);
    float maxRtErr = 0.f;
    bool guardOk = false;
    bool tc05 = (cm919 != nullptr && cm937 != nullptr && cm2000 == nullptr &&
                 cmNeg == nullptr && cmOob == nullptr);
    if (tc05) {
        const glm::vec2 probes[4] = {{25.4f, 1.5f}, {20.6f, 4.9f}, {25.2f, 6.8f}, {21.5f, 8.8f}};
        for (const glm::vec2& pt : probes) {
            const glm::vec2 back1 = cm919->imageToCourt(cm919->courtToImage(pt));
            const glm::vec2 back2 = cm937->imageToCourt(cm937->courtToImage(pt));
            maxRtErr = std::max(maxRtErr, glm::distance(pt, back1));
            maxRtErr = std::max(maxRtErr, glm::distance(pt, back2));
        }

        CourtModel probeModel;
        const double validH[9]    = {40.0, 0.0, 80.0, 0.0, 40.0, 60.0, 0.0, 0.0, 1.0};
        const double singularH[9] = {1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0};
        const double nearSingH[9] = {1.0, 0.0, 0.0, 1.0, 1.0e-14, 0.0, 0.0, 0.0, 1.0};
        const double nanH[9]      = {1.0, 0.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0, 1.0};
        const ofLogLevel prevLevel = ofGetLogLevel();
        ofSetLogLevel("CourtModel", OF_LOG_SILENT);
        const bool okValid = probeModel.setCourtToImage(validH);
        const glm::vec2 prePt = probeModel.courtToImage({5.f, 4.f});
        const bool rejNull = !probeModel.setCourtToImage(nullptr);
        const bool rejSing = !probeModel.setCourtToImage(singularH);
        const bool rejNear = !probeModel.setCourtToImage(nearSingH);
        const bool rejNan  = !probeModel.setCourtToImage(nanH);
        ofSetLogLevel("CourtModel", prevLevel);
        const glm::vec2 postPt = probeModel.courtToImage({5.f, 4.f});

        // SAX parser edge-case checks (nonexistent, truncated, bad version, huge float & bad box token)
        const std::string tmpSaxPath = ofToDataPath("cache/_selftest_sax_edge.json", true);
        auto writeTmp = [&](const std::string& body) {
            std::ofstream outStream(tmpSaxPath, std::ios::binary | std::ios::trunc);
            outStream.write(body.data(), static_cast<std::streamsize>(body.size()));
        };
        LoadedTracksPayload saxOut;
        ofSetLogLevel("Pipeline", OF_LOG_SILENT);
        const bool saxMissing = !loadTracksJson("cache/_nonexistent_sax_test.json", 1, 1280, 720, false, saxOut);
        writeTmp("{\"version\":1,\"w\":");
        const bool saxTrunc = !loadTracksJson(tmpSaxPath, 1, 1280, 720, false, saxOut);
        writeTmp("{\"version\":2,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[]}");
        const bool saxVer = !loadTracksJson(tmpSaxPath, 1, 1280, 720, false, saxOut);
        writeTmp("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":-0.0,\"ok\":true,\"nd\":1e40,\"tr\":[{\"id\":5,\"box\":[1,\"bad\",3,4],\"fp\":[579.4439697265625,3.9828295707702637],\"ls\":1e-400,\"cm\":null}]}]}");
        const bool saxEdge = loadTracksJson(tmpSaxPath, 1, 1280, 720, true, saxOut) &&
                             saxOut.loadedFrames == 1 &&
                             saxOut.results[0].detections == std::numeric_limits<int>::max() &&
                             saxOut.results[0].frame.tracks.size() == 1 &&
                             saxOut.results[0].frame.tracks[0].box.width == 0.f &&
                             saxOut.results[0].frame.tracks[0].footPx.x == 579.4439697265625f &&
                             saxOut.results[0].frame.tracks[0].footPx.y == 3.9828295707702637f &&
                             saxOut.results[0].frame.tracks[0].lostSec == 0.f &&
                             !saxOut.trackHash.empty();
        ofSetLogLevel("Pipeline", prevLevel);
        if (ofFile::doesFileExist(tmpSaxPath)) ofFile::removeFile(tmpSaxPath, false);

        // Verify both data/-relative and CWD-relative entity paths resolve identically,
        // non-reference Pipeline::courtModelAt rejects out-of-bounds/unanalysed frames,
        // and Chalkboard::setTool cancels in-progress preview strokes.
        FrameCache entityCache;
        const std::string cacheDir = FrameCache::cacheDirFor(ofToDataPath("cache", true), video);
        ofSetLogLevel("Replay", OF_LOG_SILENT);
        ofSetLogLevel("Pipeline", OF_LOG_SILENT);
        ofSetLogLevel("CourtSpec", OF_LOG_SILENT);
        ofSetLogLevel("CourtModel", OF_LOG_SILENT);
        const bool cacheOpened = entityCache.open(cacheDir);
        const ReplayEntities entDataRel = cacheOpened
            ? loadReplayEntities("replay/wasdal_seg.json", entityCache, pipe.spec()) : ReplayEntities{};
        const ReplayEntities entCwdRel = cacheOpened
            ? loadReplayEntities("data/replay/wasdal_seg.json", entityCache, pipe.spec()) : ReplayEntities{};
        PipelineConfig noRefCfg;
        noRefCfg.wasdalCourtReference.clear();
        noRefCfg.wasdalReplayEntities.clear();
        Pipeline noRefPipe;
        const bool noRefGuardOk = noRefPipe.init(noRefCfg) &&
                                  noRefPipe.openVideo(video, false) &&
                                  noRefPipe.courtModelAt(-1) == nullptr &&
                                  noRefPipe.courtModelAt(0) == nullptr &&
                                  noRefPipe.courtModelAt(nFrames) == nullptr;
        ofSetLogLevel("Replay", prevLevel);
        ofSetLogLevel("Pipeline", prevLevel);
        ofSetLogLevel("CourtSpec", prevLevel);
        ofSetLogLevel("CourtModel", prevLevel);
        const bool entityPathOk = !entDataRel.trackHash.empty() &&
                                  entDataRel.trackHash == entCwdRel.trackHash &&
                                  entCwdRel.frameClaimOffsets.size() == static_cast<std::size_t>(nFrames) + 1u;

        ui::Chalkboard chalk;
        chalk.setTool(ui::ChalkTool::RunArrow);
        chalk.beginStroke({2.f, 2.f}, 0, 10);
        chalk.updateStroke({6.f, 5.f});
        const bool wasDrawing = chalk.isDrawing();
        chalk.setTool(ui::ChalkTool::PassArrow);
        chalk.endStroke();
        const bool chalkCancelOk = wasDrawing && !chalk.isDrawing() && chalk.strokes().empty();

        // Non-ASCII UTF-8 FrameCache + VideoDecoder zero-exception & long-src round-trip checks
        bool fcEdgeOk = false;
        {
            const std::string cacheBase = ofToDataPath("cache", true);
            const std::string utf8Dir = cacheBase + "/_selftest_fc_\xCE\xB1\xCE\xB2_\xD1\x82\xD0\xB5\xD1\x81\xD1\x82";
            const std::filesystem::path utf8DirFs(std::u8string(utf8Dir.begin(), utf8Dir.end()));
            std::error_code ec;
            std::filesystem::remove_all(utf8DirFs, ec);
            ec.clear();
            std::filesystem::create_directories(utf8DirFs, ec);

            const std::string longSrc(320, 'x');
            std::vector<unsigned char> rawFrames(2u * 4u * 4u * 3u, 0);
            for (std::size_t k = 0; k < rawFrames.size(); ++k) {
                rawFrames[k] = static_cast<unsigned char>((k * 13u + 7u) & 0xFFu);
            }
            {
                std::ofstream fb(utf8DirFs / "frames.bin", std::ios::binary | std::ios::trunc);
                fb.write(reinterpret_cast<const char*>(rawFrames.data()),
                         static_cast<std::streamsize>(rawFrames.size()));
            }
            auto writeUtf8Meta = [&](const std::string& jsonText) {
                std::ofstream mf(utf8DirFs / "meta.json", std::ios::binary | std::ios::trunc);
                mf.write(jsonText.data(), static_cast<std::streamsize>(jsonText.size()));
            };

            ofSetLogLevel("FrameCache", OF_LOG_SILENT);
            ofSetLogLevel("VideoDecoder", OF_LOG_SILENT);
            bool openGood = false, badFpsRej = false, overflowRej = false, fracIntRej = false, decUtf8Rej = false;
            bool dblSignRej = false, unkKeyRej = false, surrogateRej = false, bomOk = false, acpPathOk = true;
            {
                FrameCache fc;
                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":1.2.3,\"frames\":2,\"src\":\"a.mp4\"}");
                badFpsRej = !fc.open(utf8Dir);
                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":30.0,\"frames\":1e40,\"src\":\"a.mp4\"}");
                overflowRej = !fc.open(utf8Dir);
                writeUtf8Meta("{\"version\":1,\"w\":4.5,\"h\":4,\"fps\":30.0,\"frames\":2,\"src\":\"a.mp4\"}");
                fracIntRej = !fc.open(utf8Dir);
                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":+-30.0,\"frames\":2,\"src\":\"a.mp4\"}");
                dblSignRej = !fc.open(utf8Dir);
                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":30.0,\"frames\":2,\"src\":\"a.mp4\",\"extra\":1.2.3}");
                unkKeyRej = !fc.open(utf8Dir);
                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":30.0,\"frames\":2,\"src\":\"a.mp4\",\"extra\":truX}");
                unkKeyRej = unkKeyRej && !fc.open(utf8Dir);
                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":30.0,\"frames\":2,\"src\":\"a\\uD800.mp4\"}");
                surrogateRej = !fc.open(utf8Dir);
                writeUtf8Meta("\xEF\xBB\xBF{\"version\":1,\"w\":4,\"h\":4,\"fps\":30.0,\"frames\":2,\"src\":\"a.mp4\",\"extra\":true}");
                bomOk = fc.open(utf8Dir);

                writeUtf8Meta("{\"version\":1,\"w\":4,\"h\":4,\"fps\":+30.0,\"frames\":2,\"src\":\"" + longSrc + "\"}");
                ofPixels f1;
                std::vector<unsigned char> rows(2u * 4u * 3u, 0);
                openGood = fc.open(utf8Dir) &&
                           fc.sourceName() == longSrc &&
                           fc.readFrame(1, f1) &&
                           f1.getData()[0] == rawFrames[48] &&
                           f1.getData()[47] == rawFrames[95] &&
                           fc.readFrameRows(1, 1, 3, rows.data()) &&
                           rows[0] == rawFrames[48 + 12] &&
                           rows[23] == rawFrames[48 + 35] &&
                           !fc.readFrame(-1, f1) &&
                           !fc.readFrame(2, f1) &&
                           !fc.readFrameRows(0, 2, 2, rows.data()) &&
                           !fc.readFrameRows(0, 0, 5, rows.data());
            }
#ifdef _WIN32
            {
                // Verify CP_ACP paths: (a) ambiguous 2-byte GBK sequences such as U+5F55 (0xC2 0xBC, valid UTF-8 for U+00BC)
                // still resolve to the existing disk directory, and (b) cacheDirFor never mixes CP_ACP and UTF-8 bytes.
                std::filesystem::path baseFs;
                if (pathutil::makeFsPath(cacheBase, baseFs)) {
                    const std::filesystem::path ambigFs = baseFs / L"_selftest_fc_acp_\u5F55";
                    std::filesystem::remove_all(ambigFs, ec);
                    ec.clear();
                    std::filesystem::create_directories(ambigFs, ec);
                    {
                        std::ofstream fb(ambigFs / "frames.bin", std::ios::binary | std::ios::trunc);
                        fb.write(reinterpret_cast<const char*>(rawFrames.data()),
                                 static_cast<std::streamsize>(rawFrames.size()));
                        std::ofstream mf(ambigFs / "meta.json", std::ios::binary | std::ios::trunc);
                        const std::string metaTxt = "{\"version\":1,\"w\":4,\"h\":4,\"fps\":30.0,\"frames\":2,\"src\":\"acp.mp4\"}";
                        mf.write(metaTxt.data(), static_cast<std::streamsize>(metaTxt.size()));
                    }
                    const std::wstring wAmbig = ambigFs.wstring();
                    BOOL unmapped = FALSE;
                    const int acpLen = ::WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, wAmbig.data(),
                                                             static_cast<int>(wAmbig.size()), nullptr, 0, nullptr, &unmapped);
                    if (acpLen > 0 && !unmapped) {
                        std::string acpDir(static_cast<std::size_t>(acpLen), '\0');
                        ::WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, wAmbig.data(),
                                              static_cast<int>(wAmbig.size()), acpDir.data(), acpLen, nullptr, &unmapped);
                        FrameCache acpFc;
                        ofPixels acpFrame;
                        const std::string mixedJoined = FrameCache::cacheDirFor(acpDir, acpDir + "/\xE6\xAF\x94\xE8\xB5\x9B.mp4");
                        acpPathOk = acpFc.open(acpDir) &&
                                    acpFc.readFrame(0, acpFrame) &&
                                    acpFrame.getData()[0] == rawFrames[0] &&
                                    pathutil::isValidUtf8(mixedJoined);
                    }
                    std::filesystem::remove_all(ambigFs, ec);
                }
            }
#endif
            VideoDecoder dec;
            decUtf8Rej = !dec.open(utf8Dir + "/_missing_\xCE\xB1\xCE\xB2\xE6\xB5\x8B.mp4");
            bool buildReuseOk = false;
            {
                FrameCache reusedFc;
                buildReuseOk = reusedFc.build(utf8Dir + "/src_\xCE\xB1\xCE\xB2.mp4", utf8Dir) &&
                               reusedFc.frameCount() == 2 &&
                               reusedFc.sourceName() == longSrc;
            }

            ofPixels unallocPx;
            ofPixels grayPx;
            grayPx.allocate(32, 32, OF_PIXELS_GRAY);
            const bool colorGuardOk = !torsoFeature(unallocPx, ofRectangle(0.f, 0.f, 20.f, 20.f)).ok &&
                                      !torsoFeature(grayPx, ofRectangle(0.f, 0.f, 20.f, 20.f)).ok;

            ofSetLogLevel("FrameCache", prevLevel);
            ofSetLogLevel("VideoDecoder", prevLevel);
            std::filesystem::remove_all(utf8DirFs, ec);
            fcEdgeOk = openGood && badFpsRej && overflowRej && fracIntRej &&
                       dblSignRej && unkKeyRej && surrogateRej && bomOk &&
                       acpPathOk && decUtf8Rej && buildReuseOk && colorGuardOk;
        }

        guardOk = okValid && rejNull && rejSing && rejNear && rejNan &&
                  probeModel.isCalibrated() && glm::distance(prePt, postPt) < 1e-6f &&
                  saxMissing && saxTrunc && saxVer && saxEdge &&
                  entityPathOk && noRefGuardOk && chalkCancelOk && fcEdgeOk;
        tc05 = std::isfinite(maxRtErr) && maxRtErr < 1e-3f && guardOk;
    }
    out.push_back(makeLine("TC-05", "courtModelAt(919/937/cutaway/oob) & homography singularity guards", tc05,
                           "maxRoundTripErr=" + std::to_string(maxRtErr) + "m guards=" + (guardOk ? "ok" : "fail")));

    // TC-06: GL-free UI layout, MinimapView::screenToCourt, MatchupPanel::frameAtX, >1h timecode
    const ui::Layout L1600 = ui::computeLayout(1600.f, 900.f);
    const ui::Layout L1280 = ui::computeLayout(1280.f, 720.f);
    bool layoutOk = true;
    const auto prim = L1280.primaryPanels();
    for (std::size_t i = 0; i < prim.size(); ++i) {
        if (!ui::rectInsideCanvas(prim[i], 1280.f, 720.f)) layoutOk = false;
        for (std::size_t k = i + 1; k < prim.size(); ++k) {
            if (ui::rectsOverlap(prim[i], prim[k])) layoutOk = false;
        }
    }
    ui::MinimapView map;
    map.setup(pipe.spec(), true);
    float mapErr = 0.f;
    for (int half : {-1, 0, 1}) {
        if (half < 0) map.setViewFull(); else map.setViewHalf(half);
        const auto g = map.computeGeom(L1600);
        const glm::vec2 pTest(half == 0 ? 6.5f : 21.5f, 7.2f);
        const glm::vec2 back = map.screenToCourt(g, map.courtToScreen(g, pTest));
        mapErr = std::max(mapErr, glm::distance(pTest, back));
    }
    const ofRectangle pr = ui::MatchupPanel::plotRect(L1600);
    const int fStart = ui::MatchupPanel::frameAtX(L1600, pr.x, 800, 1548);
    const int fEnd   = ui::MatchupPanel::frameAtX(L1600, pr.getRight(), 800, 1548);
    const std::string tcShort = ui::fmtTimecode(42.0 + 13.0 / 60.0, 60.f);
    const std::string tcLong  = ui::fmtTimecode(3909.5, 60.f); // 1h 05m 09s 30f
    const bool tc06 = layoutOk && mapErr < 1e-4f && fStart == 800 && fEnd == 1548 &&
                      tcShort == "00:42:13" && tcLong == "01:05:09:30";
    out.push_back(makeLine("TC-06", "GL-free Layout, screenToCourt inverse, frameAtX & >1h timecode", tc06,
                           "mapErr=" + std::to_string(mapErr) + " tcShort=" + tcShort + " tcLong=" + tcLong));

    // TC-07: GL-free SidePanel::build invalid em-dash & What-If signed delta
    TeamMetrics inv{}, base{}, edited{};
    base.valid = true; base.width = 10.0f; base.depth = 6.0f; base.area = 50.f; base.spacing = 4.0f; base.compactness = 3.0f;
    edited = base; edited.area = 64.f; edited.compactness = 1.8f;
    ui::SidePanelState spInv{}, spBase{}, spEdit{};
    ui::SidePanel::build(spInv, inv, base, true);
    ui::SidePanel::build(spBase, base, base, true);
    ui::SidePanel::build(spEdit, edited, base, true, &base, &base);
    const bool tc07 = spInv.rows[0].value == ui::kEmDash &&
                      !spInv.rows[0].rowValid &&
                      spBase.rows[2].deltaText.empty() &&
                      spEdit.rows[2].hasBaseline &&
                      spEdit.rows[2].deltaText == "+14" &&
                      spEdit.rows[4].deltaText == "-1.2";
    out.push_back(makeLine("TC-07", "SidePanel::build em-dash invariant & What-If signed delta", tc07,
                           "areaDelta=" + spEdit.rows[2].deltaText + " compactDelta=" + spEdit.rows[4].deltaText));

    // TC-08: Headless --card 1600x900 PNG export round-trip
    CardCliOptions copt;
    copt.video   = video;
    copt.frame   = 1254;
    copt.outPath = "exports/_selftest_card_1254.png";
    copt.matchup = true;
    copt.guard   = true;
    copt.jerseyA = "7";
    copt.jerseyB = "26";
    const int rc = runTacticalCardCli(copt);
    const std::string cardAbs = ofToDataPath(copt.outPath, true);
    cv::Mat png = (rc == 0) ? cv::imread(cardAbs) : cv::Mat();
    const bool tc08 = (rc == 0 && !png.empty() && png.cols == 1600 && png.rows == 900);
    if (ofFile::doesFileExist(cardAbs)) ofFile::removeFile(cardAbs, false);
    out.push_back(makeLine("TC-08", "headless --card 1600x900 PNG Tactical Report Card export", tc08,
                           "rc=" + std::to_string(rc) + " dims=" + std::to_string(png.cols) + "x" + std::to_string(png.rows)));

    // TC-09: ControlDeck layout containment, non-overlap & hitTest at 1600x900 and 1280x720
    bool tc09 = true;
    int  checkedBtns = 0;
    const float kDims[2][2] = {{1600.f, 900.f}, {1280.f, 720.f}};
    for (const auto& dim : kDims) {
        const ui::Layout L = ui::computeLayout(dim[0], dim[1]);
        for (bool wi : {false, true}) {
            ui::ControlDeckState st;
            st.mode         = ui::BottomPaneMode::Controls;
            st.whatIfActive = wi;
            st.branding     = ui::makeTeamBranding("WAS", "DAL");
            const auto btns = ui::ControlDeck::buttons(L, st, true);
            if (btns.size() != 24) tc09 = false;
            bool sawStatsBtn = false;
            for (std::size_t i = 0; i < btns.size(); ++i) {
                ++checkedBtns;
                if (btns[i].action == ui::ControlAction::OpenStatsAgent) sawStatsBtn = true;
                if (!ui::rectContains(L.metrics, btns[i].rect)) tc09 = false;
                const glm::vec2 ctr(btns[i].rect.x + btns[i].rect.width * 0.5f,
                                    btns[i].rect.y + btns[i].rect.height * 0.5f);
                if (ui::ControlDeck::hitTest(L, st, ctr) != btns[i].action) tc09 = false;
                for (std::size_t k = i + 1; k < btns.size(); ++k) {
                    if (ui::rectsOverlap(btns[i].rect, btns[k].rect)) tc09 = false;
                }
            }
            if (!sawStatsBtn) tc09 = false;
            // Tabbed SidePanel rows must also stay strictly inside ControlDeck::bodyRect(L)
            const ofRectangle body = ui::ControlDeck::bodyRect(L);
            for (int r = 0; r < ui::SidePanel::kRowCount; ++r) {
                if (!ui::rectContains(body, ui::SidePanel::tabbedRowRect(L, r))) tc09 = false;
            }
        }
    }
    out.push_back(makeLine("TC-09", "ControlDeck layout containment, non-overlap & hitTest (1600x900 & 1280x720)", tc09,
                           "checkedButtons=" + std::to_string(checkedBtns)));

    // TC-10: First-half recognition quality guard (frames 0..1548)
    int f0Count = 0, f0A = 0, f0B = 0;
    int unknownFrames = 0;
    int badArtifactHits = 0; // Seated table (32, 88) and Shot 0 referees (64, 98, 101)
    int dupJerseyFrames = 0;
    int earlyVisSum = 0, earlyFrames = 0;
    for (int i = 0; i <= 1548 && i < nFrames; ++i) {
        FrameResult rawI;
        if (!pipe.resultAt(i, rawI) || !rawI.calib.trusted) continue;
        const FrameTracks scene = pipe.replayTracks(rawI);
        int cntA = 0, cntB = 0, cntVis = 0;
        bool hasUnk = false, hasDup = false;
        std::set<std::pair<int, std::string>> seenJerseys;
        for (const Track& q : scene.tracks) {
            if (q.team == Team::A) ++cntA;
            else if (q.team == Team::B) ++cntB;
            else hasUnk = true;
            if (q.visible) ++cntVis;
            if (q.id == 32 || q.id == 64 || q.id == 88 || q.id == 98 || q.id == 101) ++badArtifactHits;
            if (!q.jerseyNumber.empty() && q.team != Team::Unknown) {
                if (!seenJerseys.emplace(static_cast<int>(q.team), q.jerseyNumber).second) {
                    hasDup = true;
                }
            }
        }
        if (i == 0) {
            f0Count = static_cast<int>(scene.tracks.size());
            f0A = cntA;
            f0B = cntB;
        }
        if (hasUnk) ++unknownFrames;
        if (hasDup) ++dupJerseyFrames;
        if (i <= 580) {
            earlyVisSum += cntVis;
            ++earlyFrames;
        }
    }
    const double meanEarlyVis = earlyFrames > 0
        ? static_cast<double>(earlyVisSum) / static_cast<double>(earlyFrames) : 0.0;
    // Pure true-player visible boxes/frame exceeds the pre-optimization 6.61 true-player baseline.
    const bool tc10 = f0Count >= 7 && f0A >= 3 && f0B >= 3 &&
                      unknownFrames == 0 && badArtifactHits == 0 &&
                      dupJerseyFrames == 0 && meanEarlyVis >= 6.90;
    {
        std::ostringstream ds;
        ds << std::fixed << std::setprecision(2)
           << "F0=" << f0Count << "(" << f0A << "/" << f0B << ")"
           << " unkFrames=" << unknownFrames
           << " refTableHits=" << badArtifactHits
           << " dupJersey=" << dupJerseyFrames
           << " meanVis[0..580]=" << meanEarlyVis;
        out.push_back(makeLine("TC-10", "first-half cold-start, zero-Unknown, referee/table exclusion & visible coverage", tc10, ds.str()));
    }

    // TC-11: ResultsIo float overflow (1e309 / 1e50) & transactional cal array guards
    bool tc11 = false;
    std::string tc11Detail;
    {
        const std::string tmpGuardPath = ofToDataPath("cache/_selftest_results_guard.json", true);
        auto writeGuard = [&](const std::string& body) {
            std::ofstream os(tmpGuardPath, std::ios::binary | std::ios::trunc);
            os.write(body.data(), static_cast<std::streamsize>(body.size()));
        };
        const ofLogLevel prevLevel = ofGetLogLevel();
        ofSetLogLevel("Pipeline", OF_LOG_SILENT);
        ofSetLogLevel("ResultsIo", OF_LOG_SILENT);

        LoadedTracksPayload p;
        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":1e309,\"ok\":true}]}");
        const bool rejDoubleInf = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"tr\":[{\"id\":1,\"cf\":1e50}]}]}");
        const bool rejFloatOverTrack = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"cal\":[true,true,1e50,0.5,1.0,false,0.0,0]}]}");
        const bool rejFloatOverCal = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"mA\":{\"w\":-1e50}}]}");
        const bool rejFloatOverMetric = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"cal\":[1,0,0]}]}");
        const bool rejTruncCal100 = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"cal\":[true,false,0.5]}]}");
        const bool rejTruncCalShort = !loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p);

        writeGuard("{\"version\":1,\"w\":1280,\"h\":720,\"frames\":1,\"tracks\":[{\"i\":0,\"t\":0.0,\"ok\":true,\"mode\":\"iou\",\"reason\":\"ok\",\"cal\":[true,true,0.85,0.5,2.1,false,1.5,4]}]}");
        const bool okValidCal = loadTracksJson(tmpGuardPath, 1, 1280, 720, false, p) &&
                                p.loadedFrames == 1 &&
                                p.results[0].calib.valid &&
                                p.results[0].calib.trusted &&
                                p.results[0].calib.mode == "iou" &&
                                p.results[0].calib.reason == "ok" &&
                                std::fabs(p.results[0].calib.score - 0.85f) < 1e-5f &&
                                p.results[0].calib.heldFrames == 4;

        ofSetLogLevel("ResultsIo", prevLevel);
        ofSetLogLevel("Pipeline", prevLevel);
        if (ofFile::doesFileExist(tmpGuardPath)) ofFile::removeFile(tmpGuardPath, false);

        tc11 = rejDoubleInf && rejFloatOverTrack && rejFloatOverCal && rejFloatOverMetric &&
               rejTruncCal100 && rejTruncCalShort && okValidCal;
        tc11Detail = std::string("1e309=") + (rejDoubleInf ? "rej" : "FAIL") +
                     " 1e50=" + ((rejFloatOverTrack && rejFloatOverCal && rejFloatOverMetric) ? "rej" : "FAIL") +
                     " truncCal=" + ((rejTruncCal100 && rejTruncCalShort) ? "rej" : "FAIL") +
                     " validCal=" + (okValidCal ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-11", "ResultsIo float overflow (1e309/1e50) & transactional cal array guards", tc11, tc11Detail));

    // TC-12: saveTracksJson atomic write & failure cleanup
    bool tc12 = false;
    std::string tc12Detail;
    {
        const std::string atomicPath = ofToDataPath("cache/_selftest_atomic_tracks.json", true);
        const std::string atomicTmp  = atomicPath + ".tmp";
        const std::string failDir    = ofToDataPath("cache/_selftest_atomic_dir", true);
        const std::string failTmp    = failDir + ".tmp";

        std::filesystem::path atomicFs, atomicTmpFs, failDirFs, failTmpFs;
        pathutil::makeFsPath(atomicPath, atomicFs);
        pathutil::makeFsPath(atomicTmp, atomicTmpFs);
        pathutil::makeFsPath(failDir, failDirFs);
        pathutil::makeFsPath(failTmp, failTmpFs);

        std::error_code ec;
        std::filesystem::remove(atomicFs, ec);
        std::filesystem::remove(atomicTmpFs, ec);
        std::filesystem::remove_all(failDirFs, ec);
        std::filesystem::remove(failTmpFs, ec);

        {
            std::ofstream seed(atomicFs, std::ios::binary | std::ios::trunc);
            seed << "SENTINEL_KEEP";
        }
        std::vector<FrameResult> oneRes(1);
        oneRes[0].ok = true;
        oneRes[0].frame.frameIndex = 0;
        oneRes[0].frame.timeSec = 0.0;
        std::vector<char> oneHave(1, 1);

        const ofLogLevel prevLevel = ofGetLogLevel();
        ofSetLogLevel("Pipeline", OF_LOG_SILENT);
        const bool savedOk = saveTracksJson(atomicPath, 1280, 720, 60.f, 1, pipe.spec(), teams, false, oneRes, oneHave, false);
        LoadedTracksPayload loadedBack;
        const bool reloadedOk = savedOk && loadTracksJson(atomicPath, 1, 1280, 720, false, loadedBack) &&
                                loadedBack.loadedFrames == 1;
        const bool noTmpAfterSave = !std::filesystem::exists(atomicTmpFs, ec);

        std::filesystem::create_directories(failDirFs, ec);
        {
            std::ofstream keep(failDirFs / "keep.txt", std::ios::binary | std::ios::trunc);
            keep << "KEEP";
        }
        const bool failRejected = !saveTracksJson(failDir, 1280, 720, 60.f, 1, pipe.spec(), teams, false, oneRes, oneHave, false);
        const bool noTmpAfterFail = !std::filesystem::exists(failTmpFs, ec);
        const bool dirPreserved   = std::filesystem::exists(failDirFs / "keep.txt", ec);
        ofSetLogLevel("Pipeline", prevLevel);

        std::filesystem::remove(atomicFs, ec);
        std::filesystem::remove(atomicTmpFs, ec);
        std::filesystem::remove_all(failDirFs, ec);
        std::filesystem::remove(failTmpFs, ec);

        tc12 = savedOk && reloadedOk && noTmpAfterSave && failRejected && noTmpAfterFail && dirPreserved;
        tc12Detail = std::string("atomicSave=") + (reloadedOk && noTmpAfterSave ? "ok" : "FAIL") +
                     " failCleanup=" + (failRejected && noTmpAfterFail && dirPreserved ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-12", "saveTracksJson atomic write & failure cleanup", tc12, tc12Detail));

    // TC-13: Full binary ClipBundle round-trip (FrameCache v2 + BVCAL/BVTRK/BVENT + match.json + LRU)
    bool tc13 = false;
    std::string tc13Detail;
    {
        const std::string clipId   = "_selftest_bundle_v2";
        const std::string cacheDir = ofToDataPath("cache/" + clipId, true);
        std::filesystem::path dirFs;
        pathutil::makeFsPath(cacheDir, dirFs);
        std::error_code ec;
        std::filesystem::remove_all(dirFs, ec);
        std::filesystem::create_directories(dirFs, ec);

        // 1) Write synthetic 6-frame v2 jpeg_pack (stride=2 -> 3 unique JPEGs shared as 0/1, 2/3, 4/5)
        constexpr int kW = 160, kH = 90, kN = 6;
        struct IdxRec { std::uint64_t off; std::uint32_t sz; std::uint32_t flags; };
        std::vector<IdxRec> idxs;
        std::uint64_t curOff = 0;
        {
            std::ofstream mjpg(dirFs / "frames.mjpg", std::ios::binary | std::ios::trunc);
            ofPixels pix;
            pix.allocate(kW, kH, OF_PIXELS_RGB);
            IdxRec last{};
            for (int f = 0; f < kN; ++f) {
                if (f % 2 == 0) {
                    const unsigned char val = static_cast<unsigned char>(40 + f * 30);
                    std::fill_n(pix.getData(), pix.size(), val);
                    ofBuffer jpg;
                    ofSaveImage(pix, jpg, OF_IMAGE_FORMAT_JPEG, OF_IMAGE_QUALITY_HIGH);
                    mjpg.write(jpg.getData(), static_cast<std::streamsize>(jpg.size()));
                    last = {curOff, static_cast<std::uint32_t>(jpg.size()), 1u};
                    curOff += static_cast<std::uint64_t>(jpg.size());
                }
                idxs.push_back(last);
            }
        }
        {
            std::ofstream idxf(dirFs / "frames.idx", std::ios::binary | std::ios::trunc);
            idxf.write(reinterpret_cast<const char*>(idxs.data()),
                       static_cast<std::streamsize>(idxs.size() * sizeof(IdxRec)));
        }
        {
            std::ofstream mf(dirFs / "meta.json", std::ios::binary | std::ios::trunc);
            mf << "{ \"version\":2, \"mode\":\"jpeg_pack\", \"w\":" << kW << ", \"h\":" << kH
               << ", \"fps\":60.000000, \"frames\":" << kN << ", \"src\":\"synth.mp4\" }\n";
        }
        {
            std::ofstream mm(dirFs / "match.json", std::ios::binary | std::ios::trunc);
            mm << "{\"schemaVersion\":2,\"title\":\"LAL vs BOS Test\",\"teamA\":\"LAL\",\"teamB\":\"BOS\","
                  "\"teamAColorHex\":\"#FDB927\",\"teamBColorHex\":\"#008348\",\"q3StartFrame\":3,"
                  "\"quarters\":[{\"name\":\"Q1\",\"startFrame\":0,\"endFrame\":5}],"
                  "\"shots\":[[0,3]]}\n";
        }

        {
#pragma pack(push, 1)
            struct CalHdr { char magic[8]; std::uint32_t fc, ec, w, h; };
            struct CalRec { std::uint32_t fi; double h[9]; float rms; std::uint8_t v, t, m, p; };
#pragma pack(pop)
            CalHdr hdr{{'B','V','C','A','L','0','0','1'}, kN, 4, kW, kH};
            std::ofstream cf(dirFs / "calib.bvbin", std::ios::binary | std::ios::trunc);
            cf.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            for (std::uint32_t f = 0; f < 4; ++f) {
                // Valid affine court->image mapping: x_px = 10 + 4.5*cx, y_px = 10 + 4.5*cy
                CalRec r{};
                r.fi = f;
                r.h[0] = 4.5; r.h[2] = 10.0 + static_cast<double>(f);
                r.h[4] = 4.5; r.h[5] = 10.0;
                r.h[8] = 1.0;
                r.rms  = 1.2f;
                r.v    = 1; r.t = 1; r.m = 0;
                cf.write(reinterpret_cast<const char*>(&r), sizeof(r));
            }
        }
        {
#pragma pack(push, 1)
            struct TrkHdr {
                char magic[8]; std::uint32_t fc, pf, w, h; float fps;
                std::uint8_t po, pad[3]; char tA[8], tB[8]; std::uint32_t tot;
            };
            struct FrmHdr {
                std::uint32_t fi; float ts; std::uint16_t tc, det;
                std::uint8_t cf, oc; std::uint16_t held; float sc, rms; std::uint32_t off;
            };
            struct TrkRec {
                std::int32_t id; float bx, by, bw, bh, fx, fy, cx, cy, conf;
                std::uint8_t tm, fl; std::uint16_t pad;
            };
#pragma pack(pop)
            TrkHdr hdr{};
            std::memcpy(hdr.magic, "BVTRK001", 8);
            hdr.fc = kN; hdr.pf = kN; hdr.w = kW; hdr.h = kH; hdr.fps = 60.f; hdr.po = 1;
            std::memcpy(hdr.tA, "LAL", 3);
            std::memcpy(hdr.tB, "BOS", 3);
            hdr.tot = 9;
            std::ofstream tf(dirFs / "tracks.bvbin", std::ios::binary | std::ios::trunc);
            tf.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            for (std::uint32_t f = 0; f < kN; ++f) {
                const bool live = (f < 4);
                const bool hasBridge = (f == 1);
                const std::uint16_t tc = static_cast<std::uint16_t>(live ? (hasBridge ? 3 : 2) : 0);
                const std::uint8_t  oc = static_cast<std::uint8_t>(live ? (hasBridge ? 3 : 2) : 0);
                FrmHdr fh{f, static_cast<float>(f) / 60.f, tc,
                          static_cast<std::uint16_t>(live ? 2 : 0),
                          static_cast<std::uint8_t>(live ? 3 : 4), oc,
                          static_cast<std::uint16_t>(f), 1.f, 1.2f, 0u};
                tf.write(reinterpret_cast<const char*>(&fh), sizeof(fh));
                if (live) {
                    TrkRec a{10, 40.f, 20.f, 12.f, 30.f, 46.f, 50.f, 8.f + static_cast<float>(f) * 0.2f, 7.f, 0.9f, 1, 3, 0};
                    TrkRec b{20, 80.f, 20.f, 12.f, 30.f, 86.f, 50.f, 12.f, 7.5f, 0.88f, 2, 3, 0};
                    tf.write(reinterpret_cast<const char*>(&a), sizeof(a));
                    tf.write(reinterpret_cast<const char*>(&b), sizeof(b));
                    if (hasBridge) {
                        // Occlusion bridge: visible=false, onCourt=true, replayEstimated=true, positionEstimated=false.
                        TrkRec c{30, 60.f, 20.f, 12.f, 30.f, 66.f, 50.f, 10.f, 7.2f, 0.55f, 2,
                                 static_cast<std::uint8_t>(2u | 16u), 0};
                        tf.write(reinterpret_cast<const char*>(&c), sizeof(c));
                    }
                }
            }
        }
        {
#pragma pack(push, 1)
            struct EntHdr { char magic[8]; std::uint32_t fc, ic, bc, fl; };
            struct EntId  { std::int32_t tid, f0, f1; std::uint8_t tm, pad[3]; char j[8]; };
            struct EntBal { std::uint32_t fi; float cx, cy, ix, iy, cf; std::uint8_t est, pad[3]; };
#pragma pack(pop)
            EntHdr hdr{{'B','V','E','N','T','0','0','1'}, kN, 3, 1, 0};
            EntId  i1{10, 0, 3, 1, {0,0,0}, {'2','3',0,0,0,0,0,0}};
            EntId  i2{20, 0, 3, 2, {0,0,0}, {'0',0,0,0,0,0,0,0}};
            EntId  i3{30, 0, 3, 2, {0,0,0}, {'7',0,0,0,0,0,0,0}};
            EntBal bl{1, 9.5f, 7.2f, 55.f, 40.f, 0.8f, 0, {0,0,0}};
            std::ofstream ef(dirFs / "entities.bvbin", std::ios::binary | std::ios::trunc);
            ef.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ef.write(reinterpret_cast<const char*>(&i1), sizeof(i1));
            ef.write(reinterpret_cast<const char*>(&i2), sizeof(i2));
            ef.write(reinterpret_cast<const char*>(&i3), sizeof(i3));
            ef.write(reinterpret_cast<const char*>(&bl), sizeof(bl));
        }

        // Exercise full C++ ClipBundle load + v2 FrameCache + LRU courtModelAt + discoverCachedClips.
        // Scope FrameCache and Pipeline tightly so Win32 file handles on frames.mjpg are closed
        // before modifying frames.idx or removing dirFs.
        bool v2OpenOk   = false;
        bool pipeOpenOk = false;
        bool bridgeOk   = false;
        bool replayOk   = false;
        {
            FrameCache fcV2;
            ofPixels   px0, px1;
            std::vector<unsigned char> rowBand(static_cast<std::size_t>(kW) * 10u * 3u, 0);
            v2OpenOk = fcV2.open(cacheDir) && fcV2.isJpegPack() &&
                       fcV2.sourceFrameOf(0) == 0 && fcV2.sourceFrameOf(1) == 0 &&
                       fcV2.sourceFrameOf(3) == 2 && fcV2.sourceFrameOf(5) == 4 &&
                       fcV2.readFrame(0, px0) && fcV2.readFrame(1, px1) &&
                       fcV2.readFrameRows(2, 10, 20, rowBand.data());

            Pipeline bp;
            PipelineConfig bcfg;
            ReplayTeamCodes bteams;
            pipeOpenOk = bp.init(bcfg) && bp.openVideo("data/" + clipId + ".mp4", false) &&
                         bp.loadResults(Pipeline::resultsPathFor(cacheDir), &bteams) &&
                         bp.isBinaryFullGame() && bteams.a == "LAL" && bteams.b == "BOS" &&
                         bp.videoSourceFrame(1) == 0 &&
                         bp.matchMetadata().q3StartFrame == 3 &&
                         bp.matchMetadata().quarters.size() == 1;
            const CourtModel* bcm0 = bp.courtModelAt(0);
            const CourtModel* bcm2 = bp.courtModelAt(2);
            const CourtModel* bcm5 = bp.courtModelAt(5); // cutaway
            FrameTracks bft1;
            const bool replayBaseOk = pipeOpenOk && bcm0 != nullptr && bcm2 != nullptr && bcm0 != bcm2 &&
                                      bcm5 == nullptr && bp.replayTracksAt(1, bft1) &&
                                      bft1.tracks.size() == 3 && bft1.ball.has_value() &&
                                      bft1.tracks[0].jerseyNumber == "23" && bft1.tracks[1].jerseyNumber == "0";
            bridgeOk = replayBaseOk &&
                       bft1.tracks[2].id == 30 &&
                       bft1.tracks[2].team == Team::B &&
                       !bft1.tracks[2].visible &&
                       bft1.tracks[2].onCourt &&
                       bft1.tracks[2].replayEstimated &&
                       !bft1.tracks[2].positionEstimated &&
                       bft1.tracks[2].jerseyNumber == "7";
            replayOk = replayBaseOk && bridgeOk;
        }

        // _selftest_* directories must be excluded from top-level discoverCachedClips(),
        // while a normal clip directory under an isolated probe root is still discovered with match.json metadata.
        bool excludedFromRoot = true;
        for (const auto& c : Pipeline::discoverCachedClips(ofToDataPath("cache", true))) {
            if (c.clipId == clipId) {
                excludedFromRoot = false;
                break;
            }
        }
        bool probeFoundOk = false;
        {
            const std::filesystem::path probeRootFs   = dirFs / "_discover_root";
            const std::filesystem::path probeBundleFs = probeRootFs / "lal_bos_v2";
            std::error_code pec;
            std::filesystem::create_directories(probeBundleFs, pec);
            std::filesystem::copy_file(dirFs / "meta.json", probeBundleFs / "meta.json",
                                       std::filesystem::copy_options::overwrite_existing, pec);
            std::filesystem::copy_file(dirFs / "tracks.bvbin", probeBundleFs / "tracks.bvbin",
                                       std::filesystem::copy_options::overwrite_existing, pec);
            std::filesystem::copy_file(dirFs / "match.json", probeBundleFs / "match.json",
                                       std::filesystem::copy_options::overwrite_existing, pec);
            const auto probeClips = Pipeline::discoverCachedClips(pathutil::pathToUtf8(probeRootFs));
            for (const auto& c : probeClips) {
                if (c.clipId == "lal_bos_v2" && c.isBinary && c.teamA == "LAL" && c.teamB == "BOS" &&
                    c.displayName == "LAL vs BOS Test") {
                    probeFoundOk = true;
                    break;
                }
            }
        }
        const bool discoveredOk = excludedFromRoot && probeFoundOk;

        // Corrupt frames.idx guard check (destroy fcCorrupt before removing dirFs).
        {
            std::ofstream badIdx(dirFs / "frames.idx", std::ios::binary | std::ios::trunc);
            IdxRec bad{99999999ull, 100u, 1u};
            for (int f = 0; f < kN; ++f) badIdx.write(reinterpret_cast<const char*>(&bad), sizeof(bad));
        }
        bool corruptRej = false;
        {
            const ofLogLevel prevLvl = ofGetLogLevel();
            ofSetLogLevel("FrameCache", OF_LOG_SILENT);
            FrameCache fcCorrupt;
            corruptRej = !fcCorrupt.open(cacheDir);
            ofSetLogLevel("FrameCache", prevLvl);
        }

        ec.clear();
        std::filesystem::remove_all(dirFs, ec);
        const bool removedNoErr = !ec;
        ec.clear();
        const bool cleanupOk = removedNoErr && !std::filesystem::exists(dirFs, ec);

        tc13 = v2OpenOk && pipeOpenOk && replayOk && discoveredOk && corruptRej && cleanupOk;
        tc13Detail = std::string("v2=") + (v2OpenOk ? "ok" : "FAIL") +
                     " binaryPipe=" + (replayOk ? "ok" : "FAIL") +
                     " bridge=" + (bridgeOk ? "ok" : "FAIL") +
                     " discover=" + (discoveredOk ? "ok" : "FAIL") +
                     " corruptGuard=" + (corruptRej ? "ok" : "FAIL") +
                     " cleanup=" + (cleanupOk ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-13", "ClipBundle v2 (jpeg_pack + BVCAL/BVTRK/BVENT + LRU + discover)", tc13, tc13Detail));

    // TC-14: 30-team NBA branding, two-tier macro-micro timeline & ClipJobRunner
    bool tc14 = false;
    std::string tc14Detail;
    {
        const ui::TeamBranding lalBos = ui::makeTeamBranding("LAL", "BOS");
        const ui::TeamBranding autoUnk = ui::makeTeamBranding("HOME", "AWAY", 0xAA3344u, 0x2277CCu);
        const bool brandOk = lalBos.a != nullptr && lalBos.b != nullptr &&
                             std::string(ui::teamCode(Team::A, lalBos)) == "LAL" &&
                             std::string(ui::teamCode(Team::B, lalBos)) == "BOS" &&
                             std::string(ui::teamCode(Team::A, autoUnk)) == "HOME" &&
                             ui::teamColor(Team::A, autoUnk) == ofColor::fromHex(0xAA3344) &&
                             ui::teamColor(Team::B, autoUnk) == ofColor::fromHex(0x2277CC);

        ui::ShellState st;
        st.realClip    = true;
        st.durationSec = 5200.0;
        st.fps         = 60.f;
        st.quarters    = {{"Q1", 0.0, 1200.0, true}, {"Q2", 1200.0, 2600.0, true}};
        st.viewStartSec = 0.0;
        st.viewEndSec   = 5200.0;
        const ui::Layout L = ui::computeLayout(1600.f, 900.f);
        st.selectQuarter(0);
        const bool qOk = st.isLongTimeline() && st.activeQuarter == 0 &&
                         std::fabs(st.viewEndSec - 1200.0) < 1e-3;
        st.zoomAround(600.0, 0.5);
        const bool zoomOk = std::fabs((st.viewEndSec - st.viewStartSec) - 600.0) < 1e-2 &&
                            ui::timelineMacroRect(L, st).width > 200.f &&
                            ui::timelineSkipCutRect(L, st).width > 40.f;

        ClipJobStatus js;
        const bool progOk = ClipJobRunner::parseProgressJson(
            "{\"stage\":\"CALIB\",\"percent\":64.5,\"detail\":\"LK flow\",\"clipId\":\"test_clip\",\"done\":false}",
            js) && js.stage == "CALIB" && std::fabs(js.percent - 64.5f) < 1e-3f && js.clipId == "test_clip";
        std::string cleaned, err;
        const bool urlOk  = ClipJobRunner::validateSourceInput("  https://www.youtube.com/watch?v=abc12345  ", cleaned, err) &&
                            cleaned == "https://www.youtube.com/watch?v=abc12345";
        const bool badRej = !ClipJobRunner::validateSourceInput("   ", cleaned, err) &&
                            !ClipJobRunner::validateSourceInput("https://x\nrm -rf", cleaned, err);

        tc14 = brandOk && qOk && zoomOk && progOk && urlOk && badRej;
        tc14Detail = std::string("brand30=") + (brandOk ? "ok" : "FAIL") +
                     " timeline=" + (qOk && zoomOk ? "ok" : "FAIL") +
                     " jobRunner=" + (progOk && urlOk && badRej ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-14", "30-team NBA branding, macro-micro timeline & ClipJobRunner", tc14, tc14Detail));

    // TC-15: Startup default clip selection (Option B) & source-filename alias resolution
    bool tc15 = false;
    std::string tc15Detail;
    {
        const std::string cacheRoot = ofToDataPath("cache", true);
        const auto clips = Pipeline::discoverCachedClips(cacheRoot);

        // Verify deterministic ordering: binary bundles first (frameCount descending), then non-binary,
        // and verify no _selftest* or dot-prefixed entries pollute discovered clips.
        bool orderOk = !clips.empty();
        bool sawNonBinary = false;
        int  prevBinFrames = std::numeric_limits<int>::max();
        for (const auto& c : clips) {
            if (c.clipId.empty() || c.videoPath.empty() || c.displayName.empty()) {
                orderOk = false;
                break;
            }
            if (c.clipId.front() == '.' || toLowerAscii(c.clipId).rfind("_selftest", 0) == 0) {
                orderOk = false;
                break;
            }
            if (c.isBinary) {
                if (sawNonBinary || c.frameCount > prevBinFrames) {
                    orderOk = false;
                    break;
                }
                prevBinFrames = c.frameCount;
            } else {
                sawNonBinary = true;
            }
        }

        // Verify _selftest_* (case-insensitive) and dot-prefixed bundle directories are skipped by discoverCachedClips().
        bool skipSelftestOk = false;
        {
            std::filesystem::path rootFs;
            pathutil::makeFsPath(cacheRoot, rootFs);
            const std::filesystem::path rootSkipFs  = rootFs / "_selftest_tc15_skip_check";
            const std::filesystem::path probeRootFs = rootFs / "_selftest_tc15_probe";
            std::error_code ec;
            std::filesystem::remove_all(rootSkipFs, ec);
            ec.clear();
            std::filesystem::remove_all(probeRootFs, ec);

            auto writeMinBundle = [](const std::filesystem::path& dir, const char* title, const char* srcFile) {
                std::error_code wec;
                std::filesystem::create_directories(dir, wec);
                {
                    std::ofstream mf(dir / "meta.json", std::ios::binary | std::ios::trunc);
                    mf << "{\"version\":2,\"mode\":\"jpeg_pack\",\"w\":160,\"h\":90,\"fps\":60.0,\"frames\":2,\"src\":\""
                       << srcFile << "\"}\n";
                }
                {
                    std::ofstream tf(dir / "tracks.bvbin", std::ios::binary | std::ios::trunc);
                    tf << "BVTRK001";
                }
                {
                    std::ofstream mm(dir / "match.json", std::ios::binary | std::ios::trunc);
                    mm << "{\"schemaVersion\":2,\"title\":\"" << title << "\",\"video\":\"" << srcFile
                       << "\",\"teamA\":\"AAA\",\"teamB\":\"BBB\"}\n";
                }
            };

            writeMinBundle(rootSkipFs, "Should Be Skipped", "skip_root.mp4");
            writeMinBundle(probeRootFs / "_selftest_lower", "Skip Lower", "skip_l.mp4");
            writeMinBundle(probeRootFs / "_SelfTest_Mixed", "Skip Mixed", "skip_m.mp4");
            writeMinBundle(probeRootFs / ".hidden_clip", "Skip Dot", "skip_d.mp4");
            writeMinBundle(probeRootFs / "valid_alias_clip", "Valid Clip", "orig_source_video.mp4");

            bool rootClean = true;
            for (const auto& c : Pipeline::discoverCachedClips(cacheRoot)) {
                if (c.clipId == "_selftest_tc15_skip_check" || c.clipId == "_selftest_tc15_probe" ||
                    (!c.clipId.empty() && c.clipId.front() == '.') ||
                    toLowerAscii(c.clipId).rfind("_selftest", 0) == 0) {
                    rootClean = false;
                    break;
                }
            }
            const std::string probeRootStr = pathutil::pathToUtf8(probeRootFs);
            const auto probeClips = Pipeline::discoverCachedClips(probeRootStr);
            const bool probeOnlyValid = (probeClips.size() == 1 && probeClips[0].clipId == "valid_alias_clip");
            const auto probeAlias = Pipeline::findCachedClipForSource(probeRootStr, "Dataset/nba_videos/orig_source_video.mp4");
            const bool probeAliasOk = probeAlias.has_value() && probeAlias->clipId == "valid_alias_clip";

            ec.clear();
            std::filesystem::remove_all(rootSkipFs, ec);
            const bool rm1Ok = !ec;
            ec.clear();
            std::filesystem::remove_all(probeRootFs, ec);
            const bool rm2Ok = !ec;
            ec.clear();
            const bool cleaned = rm1Ok && rm2Ok &&
                                 !std::filesystem::exists(rootSkipFs, ec) &&
                                 !std::filesystem::exists(probeRootFs, ec);
            skipSelftestOk = rootClean && probeOnlyValid && probeAliasOk && cleaned;
        }

        const std::string defVid = Pipeline::resolveDefaultStartupVideo(cacheRoot);
        const std::string fbVid  = Pipeline::resolveDefaultStartupVideo(cacheRoot + "/_nonexistent_tc15_root");
        bool defaultOk = (fbVid == "data/wasdal_seg.mp4");
        if (!clips.empty() && clips.front().isBinary) {
            defaultOk = defaultOk && (defVid == clips.front().videoPath);
        }

        // URL inputs must never alias to a local cached bundle.
        const bool urlRejOk = !Pipeline::findCachedClipForSource(
            cacheRoot, "https://example.com/2025-01-27-was-vs-dal.mp4").has_value();

        // Exercise exact match on baseline clip and source-file alias match on any full-game ClipBundle
        // whose meta.json "src" / match.json "video" differs from its clipId (e.g. 2025-01-27-was-vs-dal_18m).
        const auto exactMatch = Pipeline::findCachedClipForSource(cacheRoot, "data/wasdal_seg.mp4");
        bool matchOk = exactMatch.has_value() && exactMatch->clipId == "wasdal_seg";

        bool aliasPipeOk = true;
        std::string aliasTag = "none";
        for (const auto& c : clips) {
            if (!c.isBinary || c.sourceFile.empty()) continue;
            const std::string srcStem = FrameCache::clipIdFromVideo(c.sourceFile);
            if (toLowerAscii(srcStem) == toLowerAscii(c.clipId)) continue;

            // When an exact-clipId bundle exists for srcStem (e.g. full-game 2025-01-27-was-vs-dal
            // alongside 2025-01-27-was-vs-dal_18m), exact-clipId matching takes priority over aliasing.
            std::string exactShadowId;
            for (const auto& other : clips) {
                if (toLowerAscii(other.clipId) == toLowerAscii(srcStem)) {
                    exactShadowId = other.clipId;
                    break;
                }
            }
            const std::string rawAliasPath = "Dataset/nba_videos/" + c.sourceFile;
            const auto found = Pipeline::findCachedClipForSource(cacheRoot, rawAliasPath);
            if (!exactShadowId.empty()) {
                aliasPipeOk = found.has_value() && found->clipId == exactShadowId;
                aliasTag = c.sourceFile + "->" + exactShadowId + "(exact)";
                break;
            }
            const bool foundOk = found.has_value() && found->clipId == c.clipId;

            Pipeline ap;
            PipelineConfig acfg;
            ReplayTeamCodes ateams;
            const std::string unaliasedCache = FrameCache::cacheDirFor(cacheRoot, rawAliasPath);
            const bool openOk = ap.init(acfg) && ap.openVideo(rawAliasPath, false) &&
                                ap.clipId() == c.clipId && !ap.cacheDir().empty() &&
                                ap.frameCount() == c.frameCount;
            const bool loadOk = openOk &&
                                ap.loadResults(Pipeline::resultsPathFor(unaliasedCache), &ateams) &&
                                ap.isBinaryFullGame() &&
                                (c.teamA.empty() || ateams.a == c.teamA) &&
                                (c.teamB.empty() || ateams.b == c.teamB);
            aliasPipeOk = foundOk && openOk && loadOk;
            aliasTag = c.sourceFile + "->" + c.clipId;
            break;
        }

        tc15 = orderOk && skipSelftestOk && defaultOk && urlRejOk && matchOk && aliasPipeOk;
        tc15Detail = std::string("order=") + (orderOk ? "ok" : "FAIL") +
                     " skipSelftest=" + (skipSelftestOk ? "ok" : "FAIL") +
                     " default=" + defVid + (defaultOk ? "(ok)" : "(FAIL)") +
                     " urlRej=" + (urlRejOk ? "ok" : "FAIL") +
                     " alias=" + aliasTag + (aliasPipeOk ? "(ok)" : "(FAIL)");
    }
    out.push_back(makeLine("TC-15", "Startup default full-game clip & source-file alias openVideo", tc15, tc15Detail));

    // TC-16: wasdal_seg Possession Engine v2 invariants
    bool tc16 = false;
    std::string tc16Detail;
    {
        SegmentBuildOptions v2Opts;
        v2Opts.q3StartFrame = pipe.matchMetadata().q3StartFrame;
        const std::vector<TacticalSegment> v2Segs = tactical.buildSegments(summaries, fps, v2Opts);

        bool monotonicRanges = !v2Segs.empty();
        bool zeroLiveMixed   = true;
        bool zeroLiveUnknown = true;
        bool validPossIds    = true;
        bool validConfidence = true;
        int  prevEnd         = -1;
        int  prevPossId      = 0;
        int  liveCount       = 0;
        int  maxPossId       = 0;

        for (std::size_t i = 0; i < v2Segs.size(); ++i) {
            const TacticalSegment& s = v2Segs[i];
            if (s.index != static_cast<int>(i) || s.startFrame < 0 || s.startFrame > s.endFrame ||
                s.startFrame <= prevEnd || s.startSec > s.endSec + 1e-6) {
                monotonicRanges = false;
            }
            prevEnd = s.endFrame;

            if (!std::isfinite(s.confidence) || s.confidence < 0.f || s.confidence > 1.f) {
                validConfidence = false;
            }

            if (s.kind == SegmentKind::DeadBall) {
                if (s.possessionId != -1) validPossIds = false;
            } else {
                ++liveCount;
                if (s.attackHalf != 0 && s.attackHalf != 1) zeroLiveMixed = false;
                if (s.offenseTeam == Team::Unknown) zeroLiveUnknown = false;
                if (s.possessionId < 1 || s.possessionId < prevPossId) validPossIds = false;
                prevPossId = s.possessionId;
                if (s.possessionId > maxPossId) maxPossId = s.possessionId;
            }
        }

        const bool matchesDefault = (v2Segs.size() == segs.size());
        tc16 = monotonicRanges && zeroLiveMixed && zeroLiveUnknown &&
               validPossIds && validConfidence && liveCount > 0 && matchesDefault;
        std::ostringstream ds;
        ds << "segs=" << v2Segs.size()
           << " live=" << liveCount
           << " maxPid=" << maxPossId
           << " monotonic=" << (monotonicRanges ? "ok" : "FAIL")
           << " noMixed=" << (zeroLiveMixed ? "ok" : "FAIL")
           << " noUnk=" << (zeroLiveUnknown ? "ok" : "FAIL")
           << " pids=" << (validPossIds ? "ok" : "FAIL")
           << " conf=" << (validConfidence ? "ok" : "FAIL");
        tc16Detail = ds.str();
    }
    out.push_back(makeLine("TC-16", "wasdal_seg Possession Engine v2 invariants", tc16, tc16Detail));

    // TC-17: court_keypoints v3->v2->v1 auto-resolution & deferred Stage 1 ONNX check
    bool tc17 = false;
    std::string tc17Detail;
    {
        const std::string cacheRoot = ofToDataPath("cache", true);
        std::filesystem::path rootFs;
        pathutil::makeFsPath(cacheRoot, rootFs);
        const std::filesystem::path tmpDir = rootFs / "_selftest_tc17_models";
        std::error_code ec;
        std::filesystem::remove_all(tmpDir, ec);
        ec.clear();
        std::filesystem::create_directories(tmpDir, ec);

        auto touchFile = [](const std::filesystem::path& p) {
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ofs << "stub";
        };
        const std::filesystem::path v1 = tmpDir / "court_keypoints.onnx";
        const std::filesystem::path v2 = tmpDir / "court_keypoints_v2.onnx";
        const std::filesystem::path v3 = tmpDir / "court_keypoints_v3.onnx";
        const std::filesystem::path custom = tmpDir / "custom_kp.onnx";
        const std::string v1Utf8 = pathutil::pathToUtf8(v1);
        const std::string v2Utf8 = pathutil::pathToUtf8(v2);
        const std::string v3Utf8 = pathutil::pathToUtf8(v3);
        const std::string customUtf8 = pathutil::pathToUtf8(custom);

        touchFile(v1);
        const bool resV1 = (Pipeline::resolveCourtKeypointModel(v1Utf8) == v1Utf8);
        touchFile(v2);
        const bool resV2 = (Pipeline::resolveCourtKeypointModel(v1Utf8) == v2Utf8);
        touchFile(v3);
        const bool resV3 = (Pipeline::resolveCourtKeypointModel(v1Utf8) == v3Utf8);
        touchFile(custom);
        const bool resCustom = (Pipeline::resolveCourtKeypointModel(customUtf8) == customUtf8);

        ec.clear();
        std::filesystem::remove_all(tmpDir, ec);
        const bool cleanTmp = !ec && !std::filesystem::exists(tmpDir, ec);

        // Deferred Stage 1 check: Stage 2 cached replay opens & loads cleanly with missing Stage 1 ONNX files,
        // while live analyseFrame() fails cleanly instead of crashing.
        Pipeline pDef;
        PipelineConfig dcfg;
        dcfg.personOnnx     = "models/_nonexistent_tc17_yolo.onnx";
        dcfg.basketballOnnx = "models/_nonexistent_tc17_bball.onnx";
        dcfg.keypointOnnx   = "models/_nonexistent_tc17_kp.onnx";
        const bool initOk = pDef.init(dcfg);
        const bool openOk = initOk && pDef.openVideo("data/wasdal_seg.mp4", false);
        const std::string resPath = Pipeline::resultsPathFor(FrameCache::cacheDirFor(cacheRoot, "data/wasdal_seg.mp4"));
        const bool loadOk = openOk && pDef.loadResults(resPath);
        FrameResult cachedRes;
        const bool resultOk = loadOk && pDef.resultAt(0, cachedRes);
        FrameResult liveRes;
        const bool liveBlocked = !pDef.analyseFrame(0, liveRes) && !liveRes.ok;

        // Subcase: valid personOnnx + missing keypointOnnx on a non-reference clip must fail cleanly
        // in both analyseFrame() (out.ok == false) and startBackground() without writing uncalibrated output,
        // and match.json courtSpec switching must dynamically update the active spec.
        bool missingKpBlocked = false;
        bool courtSpecSwitched = false;
        bool cleanNoKp = false;
        {
            const std::filesystem::path noKpDir = rootFs / "_selftest_tc17_nokp";
            ec.clear();
            std::filesystem::remove_all(noKpDir, ec);
            ec.clear();
            std::filesystem::create_directories(noKpDir, ec);
            {
                ofPixels pix;
                pix.allocate(160, 90, OF_PIXELS_RGB);
                std::fill_n(pix.getData(), pix.size(), static_cast<unsigned char>(40));
                ofBuffer jpg;
                ofSaveImage(pix, jpg, OF_IMAGE_FORMAT_JPEG, OF_IMAGE_QUALITY_HIGH);
                std::ofstream mf(noKpDir / "frames.mjpg", std::ios::binary | std::ios::trunc);
                mf.write(jpg.getData(), static_cast<std::streamsize>(jpg.size()));
#pragma pack(push, 1)
                struct IdxRec { std::uint64_t off; std::uint32_t sz; std::uint32_t src; };
#pragma pack(pop)
                const IdxRec rec{0u, static_cast<std::uint32_t>(jpg.size()), 0u};
                std::ofstream ixf(noKpDir / "frames.idx", std::ios::binary | std::ios::trunc);
                ixf.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
            }
            {
                std::ofstream mf(noKpDir / "meta.json", std::ios::binary | std::ios::trunc);
                mf << "{\"version\":2,\"mode\":\"jpeg_pack\",\"w\":160,\"h\":90,\"fps\":30.0,\"frames\":1,\"src\":\"_selftest_tc17_nokp.mp4\"}\n";
            }
            {
                std::ofstream mm(noKpDir / "match.json", std::ios::binary | std::ios::trunc);
                mm << "{\"schemaVersion\":2,\"title\":\"NoKP Test\",\"video\":\"_selftest_tc17_nokp.mp4\","
                      "\"teamA\":\"HOME\",\"teamB\":\"AWAY\",\"courtSpec\":\"courts/fiba.json\"}\n";
            }
            {
                Pipeline pNoKp;
                PipelineConfig kpcfg;
                kpcfg.personOnnx   = "models/yolov8n.onnx";
                kpcfg.keypointOnnx = "models/_nonexistent_tc17_kp.onnx";
                const bool nkInit = pNoKp.init(kpcfg);
                const bool nkOpen = nkInit && pNoKp.openVideo("data/_selftest_tc17_nokp.mp4", false);
                courtSpecSwitched = nkOpen && std::fabs(pNoKp.spec().length - 28.0f) < 0.05f;
                FrameResult nkRes;
                const bool analyseFail = nkOpen && !pNoKp.analyseFrame(0, nkRes) && !nkRes.ok;
                const bool bgFail      = nkOpen && !pNoKp.startBackground(0, 1);
                missingKpBlocked       = analyseFail && bgFail;
            }
            ec.clear();
            std::filesystem::remove_all(noKpDir, ec);
            cleanNoKp = !ec && !std::filesystem::exists(noKpDir, ec);
        }

        tc17 = resV1 && resV2 && resV3 && resCustom && cleanTmp &&
               initOk && openOk && loadOk && resultOk && liveBlocked &&
               missingKpBlocked && courtSpecSwitched && cleanNoKp;
        tc17Detail = std::string("v1/v2/v3/custom=") +
                     ((resV1 && resV2 && resV3 && resCustom) ? "ok" : "FAIL") +
                     " deferredStage2=" + ((initOk && openOk && loadOk && resultOk) ? "ok" : "FAIL") +
                     " liveBlocked=" + (liveBlocked ? "ok" : "FAIL") +
                     " missingKpBlocked=" + (missingKpBlocked ? "ok" : "FAIL") +
                     " courtSpecSwitch=" + (courtSpecSwitched ? "ok" : "FAIL") +
                     " clean=" + ((cleanTmp && cleanNoKp) ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-17", "Stage 1 court_keypoints v3->v2->v1 auto-resolution & deferred Stage 2 init",
                           tc17, tc17Detail));

    // TC-18: Pipeline DirectionLock sync, explicit #000000 black hex & --card shape parity
    bool tc18 = false;
    std::string tc18Detail;
    {
        // (1) Pipeline per-frame DirectionLock query, unsorted span lookup & non-finite FPS guard
        Pipeline pDir;
        pDir.setDirectionSpans({
            DirectionSpan{0, 599, /*locked=*/true, /*teamAAttacksPositiveX=*/true, 0.95f},
            DirectionSpan{600, 1199, /*locked=*/true, /*teamAAttacksPositiveX=*/false, 0.95f},
        });
        const std::vector<DirectionSpan> unsortedSpans = {
            DirectionSpan{600, 1199, /*locked=*/true, /*teamAAttacksPositiveX=*/false, 0.95f},
            DirectionSpan{100, 499,  /*locked=*/true, /*teamAAttacksPositiveX=*/true,  0.95f},
        };
        const bool unsortedOk =
            TacticalAnalyzer::queryTeamAAttacksPositiveX(unsortedSpans, 10)   == std::optional<bool>(true) &&
            TacticalAnalyzer::queryTeamAAttacksPositiveX(unsortedSpans, 550)  == std::optional<bool>(true) &&
            TacticalAnalyzer::queryTeamAAttacksPositiveX(unsortedSpans, 1400) == std::optional<bool>(false);
        std::vector<FrameSummary> infSummaries(2);
        infSummaries[0].frameIndex = 0; infSummaries[0].calibTrusted = true;
        infSummaries[1].frameIndex = 1; infSummaries[1].calibTrusted = true;
        const TacticalAnalyzer taInf(pipe.spec());
        const auto infSpans = taInf.inferDirectionSpans(infSummaries, std::numeric_limits<float>::infinity());
        const bool infFpsOk = !infSpans.empty();
        const bool dirSyncOk =
            pDir.teamAAttacksPositiveXAt(100) == true &&
            pDir.metricEngineFlagForTeamAAt(100) == false &&
            pDir.teamAAttacksPositiveXAt(900) == false &&
            pDir.metricEngineFlagForTeamAAt(900) == true &&
            unsortedOk && infFpsOk;

        // (2) Explicit "#000000" / kExplicitBlackHex vs numeric 0 (unset -> studio default) & JSON DirectionLock recompute
        bool blackHexOk = false;
        bool jsonDirRecomputeOk = false;
        {
            const std::string cacheRoot = ofToDataPath("cache", true);
            std::filesystem::path rootFs;
            pathutil::makeFsPath(cacheRoot, rootFs);
            const std::filesystem::path bDir = rootFs / "_selftest_tc18_blackhex";
            std::error_code ec;
            std::filesystem::remove_all(bDir, ec);
            ec.clear();
            std::filesystem::create_directories(bDir, ec);

            auto writeSynthClip = [&](const std::filesystem::path& dir, const char* srcName, int nFrames) {
                ofPixels pix;
                pix.allocate(160, 90, OF_PIXELS_RGB);
                std::fill_n(pix.getData(), pix.size(), static_cast<unsigned char>(32));
                ofBuffer jpg;
                ofSaveImage(pix, jpg, OF_IMAGE_FORMAT_JPEG, OF_IMAGE_QUALITY_HIGH);
                std::ofstream mf(dir / "frames.mjpg", std::ios::binary | std::ios::trunc);
                mf.write(jpg.getData(), static_cast<std::streamsize>(jpg.size()));
#pragma pack(push, 1)
                struct IdxRec { std::uint64_t off; std::uint32_t sz; std::uint32_t src; };
#pragma pack(pop)
                std::ofstream ixf(dir / "frames.idx", std::ios::binary | std::ios::trunc);
                for (int fi = 0; fi < nFrames; ++fi) {
                    const IdxRec rec{0u, static_cast<std::uint32_t>(jpg.size()), 0u};
                    ixf.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
                }
                std::ofstream metaOut(dir / "meta.json", std::ios::binary | std::ios::trunc);
                metaOut << "{\"version\":2,\"mode\":\"jpeg_pack\",\"w\":160,\"h\":90,\"fps\":30.0,\"frames\":"
                        << nFrames << ",\"src\":\"" << srcName << "\"}\n";
            };
            writeSynthClip(bDir, "_selftest_tc18_blackhex.mp4", 1);

            // (2a) String "#000000" -> kExplicitBlackHex -> lifted neutral gray
            bool strBlackOk = false;
            {
                std::ofstream mm(bDir / "match.json", std::ios::binary | std::ios::trunc);
                mm << "{\"schemaVersion\":2,\"title\":\"BLK Test\",\"video\":\"_selftest_tc18_blackhex.mp4\","
                      "\"teamA\":\"HOME\",\"teamB\":\"AWAY\","
                      "\"teamAColorHex\":\"#000000\",\"teamBColorHex\":\"#2277CC\"}\n";
            }
            {
                Pipeline pBlk;
                PipelineConfig bcfg;
                const bool openedOk = pBlk.init(bcfg) &&
                                      pBlk.openVideo("data/_selftest_tc18_blackhex.mp4", false);
                const MatchMetadata& parsed = pBlk.matchMetadata();
                const ui::TeamBranding tb = ui::makeTeamBranding(parsed.teamA, parsed.teamB,
                                                                 parsed.teamAColorHex, parsed.teamBColorHex);
                const ofColor ca = ui::teamColor(Team::A, tb);
                const ofColor cb = ui::teamColor(Team::B, tb);
                strBlackOk = openedOk &&
                             parsed.teamAColorHex == ui::kExplicitBlackHex &&
                             parsed.teamBColorHex == 0x002277CCu &&
                             ca != ui::pal().teamA &&
                             (ca.r > 50 && ca.g > 50 && ca.b > 50) &&
                             std::abs(static_cast<int>(ca.r) - static_cast<int>(ca.b)) <= 16 &&
                             cb == ofColor::fromHex(0x2277CC);
            }

            // (2b) Numeric 0 -> unset (0u) -> studio defaults (pal().teamA / pal().teamB, NOT lifted gray)
            bool numZeroUnsetOk = false;
            {
                std::ofstream mm(bDir / "match.json", std::ios::binary | std::ios::trunc);
                mm << "{\"schemaVersion\":2,\"title\":\"Zero Test\",\"video\":\"_selftest_tc18_blackhex.mp4\","
                      "\"teamA\":\"HOME\",\"teamB\":\"AWAY\","
                      "\"teamAColorHex\":0,\"teamBColorHex\":0}\n";
            }
            {
                Pipeline pZero;
                PipelineConfig bcfg;
                const bool openedOk = pZero.init(bcfg) &&
                                      pZero.openVideo("data/_selftest_tc18_blackhex.mp4", false);
                const MatchMetadata& parsed = pZero.matchMetadata();
                const ui::TeamBranding tb = ui::makeTeamBranding(parsed.teamA, parsed.teamB,
                                                                 parsed.teamAColorHex, parsed.teamBColorHex);
                numZeroUnsetOk = openedOk &&
                                 parsed.teamAColorHex == 0u &&
                                 parsed.teamBColorHex == 0u &&
                                 ui::teamColor(Team::A, tb) == ui::pal().teamA &&
                                 ui::teamColor(Team::B, tb) == ui::pal().teamB;
            }

            // (2c) Numeric alias "teamAColor": 0x01000000 (explicit black) & out-of-range "teamBColor": -5 (rejected)
            bool numAliasRangeOk = false;
            {
                std::ofstream mm(bDir / "match.json", std::ios::binary | std::ios::trunc);
                mm << "{\"schemaVersion\":2,\"title\":\"Alias Test\",\"video\":\"_selftest_tc18_blackhex.mp4\","
                      "\"teamA\":\"HOME\",\"teamB\":\"AWAY\","
                      "\"teamAColor\":16777216,\"teamBColor\":-5}\n";
            }
            {
                Pipeline pAl;
                PipelineConfig bcfg;
                const bool openedOk = pAl.init(bcfg) &&
                                      pAl.openVideo("data/_selftest_tc18_blackhex.mp4", false);
                const MatchMetadata& parsed = pAl.matchMetadata();
                const ui::TeamBranding tb = ui::makeTeamBranding(parsed.teamA, parsed.teamB,
                                                                 parsed.teamAColorHex, parsed.teamBColorHex);
                const ofColor ca = ui::teamColor(Team::A, tb);
                numAliasRangeOk = openedOk &&
                                  parsed.teamAColorHex == ui::kExplicitBlackHex &&
                                  parsed.teamBColorHex == 0u &&
                                  ca != ui::pal().teamA &&
                                  (ca.r > 50 && ca.g > 50 && ca.b > 50) &&
                                  ui::teamColor(Team::B, tb) == ui::pal().teamB;
            }
            blackHexOk = strBlackOk && numZeroUnsetOk && numAliasRangeOk;

            // (2d) JSON loadResults() with corrected == 0 recomputes metricsA/B when inferred DirectionLock
            // differs from the unlocked default (Team::A attacking left hoop -x).
            {
                const std::filesystem::path jDir = rootFs / "_selftest_tc18_jsondir";
                ec.clear();
                std::filesystem::remove_all(jDir, ec);
                ec.clear();
                std::filesystem::create_directories(jDir, ec);
                constexpr int kN = 15;
                writeSynthClip(jDir, "_selftest_tc18_jsondir.mp4", kN);

                FrameCache fc;
                const bool fcOk = fc.open(pathutil::pathToUtf8(jDir));
                std::vector<FrameResult> synthRes(static_cast<std::size_t>(kN));
                std::vector<char> synthHave(static_cast<std::size_t>(kN), 1);
                MetricEngine wrongEng(pipe.spec());
                for (int fi = 0; fi < kN; ++fi) {
                    FrameResult& fr = synthRes[static_cast<std::size_t>(fi)];
                    fr.ok               = true;
                    fr.calib.valid      = true;
                    fr.calib.trusted    = true;
                    fr.calib.reason     = "ok";
                    fr.frame.frameIndex = fi;
                    fr.frame.timeSec    = static_cast<double>(fi) / 30.0;
                    auto mk = [](int id, Team tm, float x, float y) {
                        Track tr;
                        tr.id = id; tr.team = tm; tr.courtM = {x, y};
                        tr.onCourt = true; tr.visible = true; tr.confidence = 0.95f;
                        return tr;
                    };
                    // Team::A attacks left hoop (-x): 1 in left paint + 2 outside left 3pt arc (mean dist ~6.7 m).
                    // Team::B defends close to left hoop (mean dist ~1.7 m) -> DirectionLock locks A -> -x.
                    fr.frame.tracks = {
                        mk(1, Team::A, 2.5f,  7.62f),
                        mk(2, Team::A, 10.0f, 3.0f),
                        mk(3, Team::A, 10.0f, 12.2f),
                        mk(4, Team::B, 2.2f,  6.5f),
                        mk(5, Team::B, 2.2f,  8.7f),
                        mk(6, Team::B, 4.0f,  7.62f),
                    };
                    // Intentionally save stale metrics under unlocked default (Team::A -> +x => flag=false -> paint=0).
                    fr.metricsA = wrongEng.team(fr.frame, Team::A, false);
                    fr.metricsB = wrongEng.team(fr.frame, Team::B, true);
                }
                const std::string jsonPath = pathutil::pathToUtf8(jDir / "tracks.json");
                const bool savedOk = fcOk && saveTracksJson(jsonPath, fc, pipe.spec(),
                                                            ReplayTeamCodes{"HOME", "AWAY"}, false,
                                                            synthRes, synthHave);
                if (savedOk) {
                    Pipeline pJson;
                    PipelineConfig jcfg;
                    const bool loadedOk = pJson.init(jcfg) &&
                                          pJson.openVideo("data/_selftest_tc18_jsondir.mp4", false) &&
                                          pJson.loadResults(jsonPath);
                    FrameResult outFr;
                    jsonDirRecomputeOk = loadedOk &&
                                         !pJson.teamAAttacksPositiveXAt(5) &&
                                         pJson.resultAt(5, outFr) &&
                                         outFr.metricsA.valid &&
                                         outFr.metricsA.paintCount == 1 &&
                                         outFr.metricsA.threeCount == 2;
                }
                ec.clear();
                std::filesystem::remove_all(jDir, ec);
            }

            ec.clear();
            std::filesystem::remove_all(bDir, ec);
        }

        // (3) TacticalCardDraw marker parity:
        //   (a) Logo-less custom teams exercise drawTeamMarkerCpu: Team::A draws center white
        //       micro-diamond while Team::B does not.
        //   (b) 30-team NBA matchups (CHI vs ATL, BOS vs MIL): assert PNG files exist on disk AND
        //       verify RGBA badge pixels differ substantially from a same-color drawTeamMarkerCpu fallback disc.
        auto renderCardWithBranding = [&](const char* title, const ui::TeamBranding& branding,
                                          cv::Mat& outCanvas, glm::vec2& outPA, glm::vec2& outPB) -> bool {
            const CourtSpec& spec = pipe.spec();
            FrameResult rawRes;
            rawRes.frame.frameIndex = 0;
            rawRes.frame.timeSec    = 1.0;
            rawRes.calib.trusted    = true;
            FrameTracks dispFrame;
            dispFrame.frameIndex = 0;
            dispFrame.timeSec    = 1.0;

            Track trA;
            trA.id = 1; trA.team = Team::A; trA.courtM = {10.0f, 7.5f};
            trA.onCourt = true; trA.visible = true; trA.confidence = 0.95f;
            Track trB;
            trB.id = 2; trB.team = Team::B; trB.courtM = {18.0f, 7.5f};
            trB.onCourt = true; trB.visible = true; trB.confidence = 0.95f;
            dispFrame.tracks = {trA, trB};

            TeamMetrics tmEmpty;
            std::vector<TacticalSegment> emptySegs;
            std::vector<MatchupLink> emptyLinks;
            std::vector<WhatIfOverride> emptyOvs;
            PairwiseSeries emptyPw;
            ui::Chalkboard emptyChalk;

            TacticalCardData cd;
            cd.clipFileName  = title;
            cd.frameIdx      = 0;
            cd.totalFrames   = 10;
            cd.fps           = 30.f;
            cd.spec          = &spec;
            cd.rawRes        = &rawRes;
            cd.dispFrame     = &dispFrame;
            cd.baseMetricsA  = &tmEmpty;
            cd.baseMetricsB  = &tmEmpty;
            cd.metricsA      = &tmEmpty;
            cd.metricsB      = &tmEmpty;
            cd.segments      = &emptySegs;
            cd.matchups      = &emptyLinks;
            cd.overrides     = &emptyOvs;
            cd.pairwise      = &emptyPw;
            cd.chalk         = &emptyChalk;
            cd.branding      = branding;

            outCanvas = renderTacticalCardCanvas(cd);
            if (outCanvas.empty() || outCanvas.cols != 1600 || outCanvas.rows != 900 ||
                outCanvas.type() != CV_8UC3) {
                return false;
            }

            ui::MinimapView mv;
            mv.setup(spec, true);
            const ui::Layout L = ui::computeLayout(1600.f, 900.f);
            const auto g = mv.computeGeom(L);
            outPA = mv.courtToScreen(g, trA.courtM);
            outPB = mv.courtToScreen(g, trB.courtM);
            return true;
        };

        auto checkFallbackShapeParity = [&](const char* teamA, const char* teamB) -> bool {
            cv::Mat canvas;
            glm::vec2 pA(0.f, 0.f), pB(0.f, 0.f);
            const std::string title = std::string(teamA) + " vs " + teamB;
            if (!renderCardWithBranding(title.c_str(), ui::makeTeamBranding(teamA, teamB), canvas, pA, pB)) {
                return false;
            }
            const cv::Vec3b pixA = canvas.at<cv::Vec3b>(
                static_cast<int>(std::lround(pA.y)), static_cast<int>(std::lround(pA.x)));
            const cv::Vec3b pixB = canvas.at<cv::Vec3b>(
                static_cast<int>(std::lround(pB.y)), static_cast<int>(std::lround(pB.x)));
            const bool aCenterWhite = (pixA[0] >= 240 && pixA[1] >= 240 && pixA[2] >= 240);
            const bool bCenterNotWhite = !(pixB[0] >= 240 && pixB[1] >= 240 && pixB[2] >= 240);
            return aCenterWhite && bCenterNotWhite;
        };

        auto teamPngExists = [](const ui::TeamBrand* brand) -> bool {
            if (!brand || !brand->logoPath || !brand->logoPath[0]) return false;
            std::filesystem::path fsPath;
            std::error_code ec;
            return pathutil::resolveExistingFsPath(ofToDataPath(brand->logoPath, true), fsPath) &&
                   std::filesystem::is_regular_file(fsPath, ec) && !ec;
        };

        auto checkRgbaBadgeBlit = [&](const char* teamA, const char* teamB) -> bool {
            const ui::TeamBranding badgeBranding = ui::makeTeamBranding(teamA, teamB);
            if (!teamPngExists(badgeBranding.a) || !teamPngExists(badgeBranding.b)) {
                return false;
            }
            ui::TeamBranding fallbackBranding;
            fallbackBranding.customCodeA       = teamA;
            fallbackBranding.customCodeB       = teamB;
            fallbackBranding.overrideColorA    = ui::teamColor(Team::A, badgeBranding);
            fallbackBranding.overrideColorB    = ui::teamColor(Team::B, badgeBranding);
            fallbackBranding.hasOverrideColorA = true;
            fallbackBranding.hasOverrideColorB = true;

            cv::Mat canvasBadge, canvasFallback;
            glm::vec2 pA(0.f, 0.f), pB(0.f, 0.f), fbPA(0.f, 0.f), fbPB(0.f, 0.f);
            const std::string title = std::string(teamA) + " vs " + teamB;
            if (!renderCardWithBranding(title.c_str(), badgeBranding, canvasBadge, pA, pB) ||
                !renderCardWithBranding(title.c_str(), fallbackBranding, canvasFallback, fbPA, fbPB)) {
                return false;
            }
            const int ax = static_cast<int>(std::lround(pA.x));
            const int ay = static_cast<int>(std::lround(pA.y));
            const int bx = static_cast<int>(std::lround(pB.x));
            const int by = static_cast<int>(std::lround(pB.y));
            constexpr int kPatchHalf = 6;
            if (ax - kPatchHalf < 0 || ax + kPatchHalf >= canvasBadge.cols ||
                ay - kPatchHalf < 0 || ay + kPatchHalf >= canvasBadge.rows ||
                bx - kPatchHalf < 0 || bx + kPatchHalf >= canvasBadge.cols ||
                by - kPatchHalf < 0 || by + kPatchHalf >= canvasBadge.rows) {
                return false;
            }
            const ofColor floorCol = ui::pal().courtFloor;
            const int floorB = static_cast<int>(floorCol.b);
            const int floorG = static_cast<int>(floorCol.g);
            const int floorR = static_cast<int>(floorCol.r);
            double sumAFloor   = 0.0;
            double sumBFloor   = 0.0;
            double sumAB       = 0.0;
            double sumAFallbk  = 0.0;
            double sumBFallbk  = 0.0;
            int    samples     = 0;
            for (int dy = -kPatchHalf; dy <= kPatchHalf; ++dy) {
                for (int dx = -kPatchHalf; dx <= kPatchHalf; ++dx) {
                    const cv::Vec3b pa  = canvasBadge.at<cv::Vec3b>(ay + dy, ax + dx);
                    const cv::Vec3b pb  = canvasBadge.at<cv::Vec3b>(by + dy, bx + dx);
                    const cv::Vec3b fpa = canvasFallback.at<cv::Vec3b>(ay + dy, ax + dx);
                    const cv::Vec3b fpb = canvasFallback.at<cv::Vec3b>(by + dy, bx + dx);
                    sumAFloor += static_cast<double>(std::abs(static_cast<int>(pa[0]) - floorB) +
                                                     std::abs(static_cast<int>(pa[1]) - floorG) +
                                                     std::abs(static_cast<int>(pa[2]) - floorR));
                    sumBFloor += static_cast<double>(std::abs(static_cast<int>(pb[0]) - floorB) +
                                                     std::abs(static_cast<int>(pb[1]) - floorG) +
                                                     std::abs(static_cast<int>(pb[2]) - floorR));
                    sumAB     += static_cast<double>(std::abs(static_cast<int>(pa[0]) - static_cast<int>(pb[0])) +
                                                     std::abs(static_cast<int>(pa[1]) - static_cast<int>(pb[1])) +
                                                     std::abs(static_cast<int>(pa[2]) - static_cast<int>(pb[2])));
                    sumAFallbk += static_cast<double>(std::abs(static_cast<int>(pa[0]) - static_cast<int>(fpa[0])) +
                                                      std::abs(static_cast<int>(pa[1]) - static_cast<int>(fpa[1])) +
                                                      std::abs(static_cast<int>(pa[2]) - static_cast<int>(fpa[2])));
                    sumBFallbk += static_cast<double>(std::abs(static_cast<int>(pb[0]) - static_cast<int>(fpb[0])) +
                                                      std::abs(static_cast<int>(pb[1]) - static_cast<int>(fpb[1])) +
                                                      std::abs(static_cast<int>(pb[2]) - static_cast<int>(fpb[2])));
                    ++samples;
                }
            }
            const double denom = static_cast<double>(samples * 3);
            const double meanAFloor  = sumAFloor / denom;
            const double meanBFloor  = sumBFloor / denom;
            const double meanAB      = sumAB / denom;
            const double meanADiffFb = sumAFallbk / denom;
            const double meanBDiffFb = sumBFallbk / denom;
            return meanAFloor >= 20.0 && meanBFloor >= 20.0 && meanAB >= 15.0 &&
                   meanADiffFb >= 10.0 && meanBDiffFb >= 10.0;
        };

        const bool fallbackShapeOk = checkFallbackShapeParity("XAA", "XBB");
        const bool starBadgeOk     = checkRgbaBadgeBlit("CHI", "ATL");
        const bool shieldBadgeOk   = checkRgbaBadgeBlit("BOS", "MIL");

        tc18 = dirSyncOk && blackHexOk && jsonDirRecomputeOk &&
               fallbackShapeOk && starBadgeOk && shieldBadgeOk;
        tc18Detail = std::string("dirSync=") + (dirSyncOk ? "ok" : "FAIL") +
                     " blackHex=" + (blackHexOk ? "ok" : "FAIL") +
                     " jsonDirRecompute=" + (jsonDirRecomputeOk ? "ok" : "FAIL") +
                     " cardFallbackShape=" + (fallbackShapeOk ? "ok" : "FAIL") +
                     " cardStarBadge=" + (starBadgeOk ? "ok" : "FAIL") +
                     " cardShieldBadge=" + (shieldBadgeOk ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-18", "Pipeline DirectionLock sync, #000000 black hex & --card shape/badge parity",
                           tc18, tc18Detail));

    // TC-19: Dynamic Snap-to-Player chalk anchors, arrival state & SessionStore anchor persistence
    bool tc19 = false;
    std::string tc19Detail;
    {
        auto makeTrack = [](int id, Team tm, const char* jersey, glm::vec2 courtM,
                            bool onCourt, bool replayEst = false) {
            Track tr;
            tr.id              = id;
            tr.team            = tm;
            tr.jerseyNumber    = jersey;
            tr.courtM          = courtM;
            tr.onCourt         = onCourt;
            tr.replayEstimated = replayEst;
            tr.visible         = onCourt;
            tr.confidence      = 0.95f;
            return tr;
        };

        const int sidA   = jerseySelectionId(Team::A, "7");
        const int sidB   = jerseySelectionId(Team::B, "26");
        const int sidEst = jerseySelectionId(Team::A, "11");

        FrameTracks snapFrame;
        snapFrame.frameIndex = 100;
        snapFrame.tracks = {
            makeTrack(10, Team::A, "7",  {10.00f, 7.00f}, true,  false),
            makeTrack(20, Team::B, "26", {10.55f, 7.00f}, true,  false),
            makeTrack(30, Team::A, "99", {10.05f, 7.00f}, false, false),
            makeTrack(40, Team::A, "11", {15.00f, 7.00f}, false, true),
        };

        const int snapNearest  = ui::Chalkboard::findSnapPlayer(snapFrame, {10.10f, 7.00f});
        const int snapExcluded = ui::Chalkboard::findSnapPlayer(snapFrame, {10.10f, 7.00f},
                                                                ui::Chalkboard::kSnapRadiusM, sidA);
        const int snapReplay   = ui::Chalkboard::findSnapPlayer(snapFrame, {14.20f, 7.00f});
        const int snapFar      = ui::Chalkboard::findSnapPlayer(snapFrame, {12.00f, 7.00f});
        const int snapPastRad  = ui::Chalkboard::findSnapPlayer(snapFrame, {10.00f, 7.96f});
        const bool snapOk = (sidA > 1000000 && sidB > 1000000 &&
                             snapNearest == sidA &&
                             snapExcluded == sidB &&
                             snapReplay == sidEst &&
                             snapFar == -1 &&
                             snapPastRad == -1);

        const ui::TeamBranding branding = ui::makeTeamBranding("WAS", "DAL");
        ui::ChalkStroke runStroke;
        runStroke.tool          = ui::ChalkTool::RunArrow;
        runStroke.startM        = {10.00f, 7.00f};
        runStroke.endM          = {14.00f, 7.00f};
        runStroke.startFrame    = 100;
        runStroke.endFrame      = 200;
        runStroke.colorTeam     = Team::Unknown;
        runStroke.anchorStartId = sidA;
        runStroke.anchorEndId   = -1;

        FrameTracks frameMid;
        frameMid.frameIndex = 120;
        frameMid.tracks     = {makeTrack(10, Team::A, "7", {12.50f, 7.00f}, true)};

        FrameTracks frameArrived;
        frameArrived.frameIndex = 140;
        frameArrived.tracks     = {makeTrack(10, Team::A, "7", {13.40f, 7.00f}, true)};

        FrameTracks frameMissing;
        frameMissing.frameIndex = 160;
        frameMissing.tracks     = {makeTrack(20, Team::B, "26", {10.55f, 7.00f}, true)};

        const ui::ResolvedChalkStroke rMid     = ui::Chalkboard::resolveStroke(runStroke, &frameMid);
        const ui::ResolvedChalkStroke rArrived = ui::Chalkboard::resolveStroke(runStroke, &frameArrived);
        const ui::ResolvedChalkStroke rMissing = ui::Chalkboard::resolveStroke(runStroke, &frameMissing);
        const ui::ResolvedChalkStroke rNull    = ui::Chalkboard::resolveStroke(runStroke, nullptr);

        const bool runMoveOk = rMid.startAnchored && !rMid.arrived &&
                               glm::distance(rMid.stroke.startM, glm::vec2(12.50f, 7.00f)) < 1e-4f &&
                               ui::Chalkboard::resolvedStrokeColor(rMid, branding) == ui::pal().warn;
        const bool runArriveOk = rArrived.startAnchored && rArrived.arrived &&
                                 glm::distance(rArrived.stroke.startM, glm::vec2(13.40f, 7.00f)) < 1e-4f &&
                                 ui::Chalkboard::resolvedStrokeColor(rArrived, branding) == ui::pal().calibOk;
        const bool runFallbackOk = !rMissing.startAnchored && !rMissing.arrived &&
                                   glm::distance(rMissing.stroke.startM, runStroke.startM) < 1e-4f &&
                                   !rNull.startAnchored && !rNull.arrived &&
                                   glm::distance(rNull.stroke.startM, runStroke.startM) < 1e-4f;

        ui::ChalkStroke closePass;
        closePass.tool          = ui::ChalkTool::PassArrow;
        closePass.startM        = {10.00f, 7.00f};
        closePass.endM          = {10.05f, 7.00f};
        closePass.startFrame    = 100;
        closePass.endFrame      = 200;
        closePass.colorTeam     = Team::Unknown;
        closePass.anchorStartId = sidA;
        closePass.anchorEndId   = sidB;

        ui::ChalkStroke closeUnanchored = closePass;
        closeUnanchored.anchorStartId   = -1;
        closeUnanchored.anchorEndId     = -1;

        ui::Chalkboard board;
        board.addStroke(closeUnanchored);
        const bool rejectedShortUnanchored = board.strokes().empty();
        board.addStroke(closePass);
        const bool acceptedShortDual = (board.strokes().size() == 1u);

        FrameTracks framePass;
        framePass.frameIndex = 130;
        framePass.tracks = {
            makeTrack(10, Team::A, "7",  {9.10f, 5.25f},  true),
            makeTrack(20, Team::B, "26", {16.40f, 11.80f}, true),
        };
        const ui::ResolvedChalkStroke rPass = acceptedShortDual
            ? ui::Chalkboard::resolveStroke(board.strokes()[0], &framePass)
            : ui::ResolvedChalkStroke{};
        const bool passDualOk = rejectedShortUnanchored && acceptedShortDual &&
                                rPass.startAnchored && rPass.endAnchored && !rPass.arrived &&
                                glm::distance(rPass.stroke.startM, glm::vec2(9.10f, 5.25f)) < 1e-4f &&
                                glm::distance(rPass.stroke.endM, glm::vec2(16.40f, 11.80f)) < 1e-4f;

        ClipAnnotations ann;
        ann.clipId = "wasdal_seg";
        SavedStroke sRun;
        sRun.tool          = "RunArrow";
        sRun.startX        = 10.0f;
        sRun.startY        = 7.0f;
        sRun.endX          = 14.0f;
        sRun.endY          = 7.0f;
        sRun.startFrame    = 100;
        sRun.endFrame      = 200;
        sRun.colorTeam     = "UNK";
        sRun.anchorStartId = sidA;
        sRun.anchorEndId   = -1;

        SavedStroke sPass;
        sPass.tool          = "PassArrow";
        sPass.startX        = 10.0f;
        sPass.startY        = 7.0f;
        sPass.endX          = 10.05f;
        sPass.endY          = 7.0f;
        sPass.startFrame    = 100;
        sPass.endFrame      = 200;
        sPass.colorTeam     = "A";
        sPass.anchorStartId = sidA;
        sPass.anchorEndId   = sidB;

        ann.strokes = {sRun, sPass};
        const std::string jsonStr = SessionStore::serializeAnnotationsJson(ann, 1700000000000LL);
        ClipAnnotations parsed;
        const bool roundTripOk = SessionStore::parseAnnotationsJson(jsonStr, parsed) &&
                                 parsed.strokes.size() == 2u &&
                                 parsed.strokes[0].anchorStartId == sidA &&
                                 parsed.strokes[0].anchorEndId == -1 &&
                                 parsed.strokes[1].anchorStartId == sidA &&
                                 parsed.strokes[1].anchorEndId == sidB;

        const std::string legacyJson =
            "{\"schemaVersion\":1,\"clipId\":\"wasdal_seg\",\"updatedAtEpochMs\":1700000000000,"
            "\"bookmarks\":[],\"strokes\":[{\"tool\":\"RunArrow\",\"startX\":5.0,\"startY\":4.0,"
            "\"endX\":9.0,\"endY\":6.0,\"startFrame\":10,\"endFrame\":90,\"colorTeam\":\"A\"}]}";
        ClipAnnotations legacyParsed;
        const bool legacyOk = SessionStore::parseAnnotationsJson(legacyJson, legacyParsed) &&
                              legacyParsed.strokes.size() == 1u &&
                              legacyParsed.strokes[0].anchorStartId == -1 &&
                              legacyParsed.strokes[0].anchorEndId == -1;

        tc19 = snapOk && runMoveOk && runArriveOk && runFallbackOk && passDualOk && roundTripOk && legacyOk;
        tc19Detail = std::string("snap=") + (snapOk ? "ok" : "FAIL") +
                     " runMove=" + (runMoveOk ? "ok" : "FAIL") +
                     " arrive=" + (runArriveOk ? "ok" : "FAIL") +
                     " fallback=" + (runFallbackOk ? "ok" : "FAIL") +
                     " passDual=" + (passDualOk ? "ok" : "FAIL") +
                     " jsonRt=" + (roundTripOk ? "ok" : "FAIL") +
                     " legacyV1=" + (legacyOk ? "ok" : "FAIL");
    }
    out.push_back(makeLine("TC-19", "Dynamic Snap-to-Player chalk anchors, arrival state & SessionStore anchor persistence",
                           tc19, tc19Detail));

    // TC-20: Foreground leg occlusion two-tone separation & broadcast floor tactical projections
    bool tc20 = false;
    std::string tc20Detail;
    {
        constexpr int kW = 1280;
        constexpr int kH = 720;
        constexpr int kSplitX = 640;

        const unsigned char kBeige[3]   = {212, 178, 126};
        const unsigned char kNavy[3]    = {24,  42,  78};
        const unsigned char kShorts[3]  = {185, 36,  48};
        const unsigned char kSkin[3]    = {128, 76,  52};
        const unsigned char kSock[3]    = {246, 246, 248};
        const unsigned char kNeigh[3]   = {210, 40,  200};

        ofPixels synthRgb;
        synthRgb.allocate(kW, kH, OF_PIXELS_RGB);
        unsigned char* rawPx = synthRgb.getData();

        auto fillRectRgb = [&](int x0, int y0, int x1, int y1, const unsigned char rgb[3]) {
            const int cx0 = std::max(0, x0);
            const int cy0 = std::max(0, y0);
            const int cx1 = std::min(kW, x1);
            const int cy1 = std::min(kH, y1);
            for (int y = cy0; y < cy1; ++y) {
                unsigned char* row = rawPx + (static_cast<std::size_t>(y) * static_cast<std::size_t>(kW)) * 3u;
                for (int x = cx0; x < cx1; ++x) {
                    row[x * 3 + 0] = rgb[0];
                    row[x * 3 + 1] = rgb[1];
                    row[x * 3 + 2] = rgb[2];
                }
            }
        };

        fillRectRgb(0,       0, kSplitX, kH, kBeige);
        fillRectRgb(kSplitX, 0, kW,      kH, kNavy);

        // Primary player silhouette centered on the two-tone floor boundary inside box (590, 260, 100, 200).
        fillRectRgb(618, 264, 662, 355, kShorts);
        fillRectRgb(620, 355, 636, 412, kSkin);
        fillRectRgb(644, 355, 660, 412, kSkin);
        fillRectRgb(618, 412, 637, 458, kSock);
        fillRectRgb(643, 412, 662, 458, kSock);

        // Nearby neighbor player overlapping primary player's outer background-sampling ring.
        fillRectRgb(706, 262, 780, 414, kNeigh);

        CourtModel model;
        const double H[9] = {40.0, 0.0, 60.0,
                             0.0, 40.0, 50.0,
                             0.0, 0.0,  1.0};
        const bool calOk = model.setCourtToImage(H);

        auto pxToCourt = [](float px, float py) -> glm::vec2 {
            return {(px - 60.f) / 40.f, (py - 50.f) / 40.f};
        };

        Track trPrimary;
        trPrimary.id           = 10;
        trPrimary.team         = Team::A;
        trPrimary.jerseyNumber = "7";
        trPrimary.box.set(590.f, 260.f, 100.f, 200.f);
        trPrimary.footPx       = {640.f, 460.f};
        trPrimary.courtM       = pxToCourt(640.f, 460.f);
        trPrimary.onCourt      = true;
        trPrimary.visible      = true;
        trPrimary.confidence   = 0.96f;

        Track trNeighbor;
        trNeighbor.id           = 11;
        trNeighbor.team         = Team::A;
        trNeighbor.jerseyNumber = "12";
        trNeighbor.box.set(706.f, 260.f, 76.f, 155.f);
        trNeighbor.footPx       = {744.f, 415.f};
        trNeighbor.courtM       = pxToCourt(744.f, 415.f);
        trNeighbor.onCourt      = true;
        trNeighbor.visible      = true;
        trNeighbor.confidence   = 0.94f;

        Track trOpen;
        trOpen.id           = 12;
        trOpen.team         = Team::A;
        trOpen.jerseyNumber = "23";
        trOpen.box.set(220.f, 90.f, 64.f, 140.f);
        trOpen.footPx       = {252.f, 230.f};
        trOpen.courtM       = pxToCourt(252.f, 230.f);
        trOpen.onCourt      = true;
        trOpen.visible      = true;
        trOpen.confidence   = 0.95f;

        Track trDef;
        trDef.id           = 13;
        trDef.team         = Team::B;
        trDef.jerseyNumber = "26";
        trDef.box.set(960.f, 90.f, 64.f, 140.f);
        trDef.footPx       = {992.f, 230.f};
        trDef.courtM       = pxToCourt(992.f, 230.f);
        trDef.onCourt      = true;
        trDef.visible      = true;
        trDef.confidence   = 0.95f;

        FrameTracks dispFrame;
        dispFrame.frameIndex = 5;
        dispFrame.timeSec    = 5.0 / 30.0;
        dispFrame.tracks     = {trPrimary, trNeighbor, trOpen, trDef};

        const ofRectangle fullRect(0.f, 0.f, static_cast<float>(kW), static_cast<float>(kH));
        const ofRectangle arrowBounds(500.f, 420.f, 260.f, 30.f);
        std::vector<ui::floor_fx::ForegroundPatch> patches;
        ui::floor_fx::extractForegroundLegPatches(synthRgb, dispFrame, &dispFrame,
                                                  fullRect, fullRect, arrowBounds, patches);

        const ui::floor_fx::ForegroundPatch* mainPatch = nullptr;
        for (const ui::floor_fx::ForegroundPatch& pt : patches) {
            if (pt.srcRoi.contains(cv::Point(640, 434))) {
                mainPatch = &pt;
                break;
            }
        }

        double meanLegAlpha   = 0.0;
        double meanBeigeAlpha = 255.0;
        double meanNavyAlpha  = 255.0;
        bool   patchOk        = false;
        if (mainPatch != nullptr && mainPatch->width > 0 && mainPatch->height > 0) {
            auto sampleMeanAlpha = [&](int x0, int y0, int x1, int y1) -> double {
                double sum = 0.0;
                int    cnt = 0;
                for (int y = y0; y < y1; ++y) {
                    const int ly = y - mainPatch->srcRoi.y;
                    if (ly < 0 || ly >= mainPatch->height) continue;
                    for (int x = x0; x < x1; ++x) {
                        const int lx = x - mainPatch->srcRoi.x;
                        if (lx < 0 || lx >= mainPatch->width) continue;
                        sum += static_cast<double>(mainPatch->alpha[static_cast<std::size_t>(ly) *
                                                                    static_cast<std::size_t>(mainPatch->width) +
                                                                    static_cast<std::size_t>(lx)]);
                        ++cnt;
                    }
                }
                return cnt > 0 ? (sum / static_cast<double>(cnt)) : -1.0;
            };
            const double leftLegA  = sampleMeanAlpha(622, 360, 634, 454);
            const double rightLegA = sampleMeanAlpha(646, 360, 658, 454);
            meanLegAlpha   = (leftLegA >= 0.0 && rightLegA >= 0.0) ? (0.5 * (leftLegA + rightLegA)) : -1.0;
            meanBeigeAlpha = sampleMeanAlpha(594, 310, 612, 452);
            meanNavyAlpha  = sampleMeanAlpha(668, 310, 686, 452);
            patchOk = !patches.empty() &&
                      meanLegAlpha >= 180.0 &&
                      meanBeigeAlpha >= 0.0 && meanBeigeAlpha <= 25.0 &&
                      meanNavyAlpha  >= 0.0 && meanNavyAlpha  <= 25.0;
        }

        FrameResult rawRes;
        rawRes.ok            = true;
        rawRes.frame         = dispFrame;
        rawRes.calib.valid   = true;
        rawRes.calib.trusted = true;
        rawRes.calib.reason  = "ok";
        rawRes.detections    = static_cast<int>(dispFrame.tracks.size());
        rawRes.onCourt       = static_cast<int>(dispFrame.tracks.size());

        TeamMetrics tmEmpty;
        std::vector<TacticalSegment> emptySegs;
        PairwiseSeries emptyPw;

        MatchupLink openLink;
        openLink.offenseId   = trOpen.selectionId();
        openLink.defenseId   = trDef.selectionId();
        openLink.offenseTeam = Team::A;
        openLink.offenseM    = trOpen.courtM;
        openLink.defenseM    = trDef.courtM;
        openLink.distM       = glm::distance(trOpen.courtM, trDef.courtM);
        openLink.openLook    = true;
        const std::vector<MatchupLink> matchups = {openLink};

        WhatIfOverride wi;
        wi.selectionId = trDef.selectionId();
        wi.originalM   = trDef.courtM;
        wi.editedM     = {trDef.courtM.x - 2.8f, trDef.courtM.y + 1.8f};
        const std::vector<WhatIfOverride> overrides = {wi};

        ui::Chalkboard chalk;
        ui::ChalkStroke crossArrow;
        crossArrow.tool       = ui::ChalkTool::RunArrow;
        crossArrow.startM     = pxToCourt(500.f, 434.f);
        crossArrow.endM       = pxToCourt(760.f, 434.f);
        crossArrow.startFrame = 0;
        crossArrow.endFrame   = 10;
        crossArrow.colorTeam  = Team::A;
        chalk.addStroke(crossArrow);

        const ui::TeamBranding branding = ui::makeTeamBranding("HOME", "AWAY");

        TacticalCardData cardFx;
        cardFx.clipFileName = "tc20_occlusion.mp4";
        cardFx.frameIdx     = 5;
        cardFx.totalFrames  = 11;
        cardFx.fps          = 30.f;
        cardFx.spec         = &pipe.spec();
        cardFx.rawRes       = &rawRes;
        cardFx.dispFrame    = &dispFrame;
        cardFx.baseMetricsA = &tmEmpty;
        cardFx.baseMetricsB = &tmEmpty;
        cardFx.metricsA     = &tmEmpty;
        cardFx.metricsB     = &tmEmpty;
        cardFx.rgbPixels    = &synthRgb;
        cardFx.frameModel   = &model;
        cardFx.segments     = &emptySegs;
        cardFx.matchups     = &matchups;
        cardFx.overrides    = &overrides;
        cardFx.pairwise     = &emptyPw;
        cardFx.chalk        = &chalk;
        cardFx.branding     = branding;
        cardFx.showGuard    = true;
        cardFx.selA         = trOpen.selectionId();
        cardFx.selB         = trDef.selectionId();

        std::vector<MatchupLink> emptyMatchups;
        std::vector<WhatIfOverride> emptyOverrides;
        ui::Chalkboard emptyChalk;
        TacticalCardData cardNoFx = cardFx;
        cardNoFx.matchups  = &emptyMatchups;
        cardNoFx.overrides = &emptyOverrides;
        cardNoFx.chalk     = &emptyChalk;
        cardNoFx.showGuard = false;
        cardNoFx.selA      = -1;
        cardNoFx.selB      = -1;

        const cv::Mat canvasFx   = renderTacticalCardCanvas(cardFx);
        const cv::Mat canvasNoFx = renderTacticalCardCanvas(cardNoFx);

        const bool dimsOk = !canvasFx.empty() && canvasFx.cols == 1600 && canvasFx.rows == 900 &&
                            canvasFx.type() == CV_8UC3 &&
                            !canvasNoFx.empty() && canvasNoFx.cols == 1600 && canvasNoFx.rows == 900;

        double legDiff        = -1.0;
        double leftFloorDiff  = -1.0;
        double rightFloorDiff = -1.0;
        double floorDiff      = -1.0;
        int    overlayDiff    = 0;
        if (dimsOk) {
            const ui::Layout L = ui::computeLayout(1600.f, 900.f);
            const ofRectangle lb = ui::videoLetterboxRect(L);
            const cv::Rect lbRect(static_cast<int>(std::lround(lb.x)),
                                  static_cast<int>(std::lround(lb.y)),
                                  static_cast<int>(std::lround(lb.width)),
                                  static_cast<int>(std::lround(lb.height)));
            cv::Mat rawMat(kH, kW, CV_8UC3, synthRgb.getData());
            cv::Mat rawResizedRgb, rawResizedBgr;
            cv::resize(rawMat, rawResizedRgb, cv::Size(lbRect.width, lbRect.height), 0, 0, cv::INTER_LINEAR);
            cv::cvtColor(rawResizedRgb, rawResizedBgr, cv::COLOR_RGB2BGR);

            const float sx = lb.width / static_cast<float>(kW);
            const float sy = lb.height / static_cast<float>(kH);
            const int arrowCy = static_cast<int>(std::lround(lb.y + 434.f * sy));

            auto meanAbsDiffSpan = [&](int srcX0, int srcX1, int cyMin, int cyMax) -> double {
                const int cx0 = std::max(lbRect.x, static_cast<int>(std::ceil(lb.x + static_cast<float>(srcX0) * sx)));
                const int cx1 = std::min(lbRect.x + lbRect.width - 1,
                                         static_cast<int>(std::floor(lb.x + static_cast<float>(srcX1) * sx)));
                double sum = 0.0;
                int    cnt = 0;
                for (int cy = cyMin; cy <= cyMax; ++cy) {
                    if (cy < lbRect.y || cy >= lbRect.y + lbRect.height) continue;
                    for (int cx = cx0; cx <= cx1; ++cx) {
                        const cv::Vec3b a = canvasFx.at<cv::Vec3b>(cy, cx);
                        const cv::Vec3b b = rawResizedBgr.at<cv::Vec3b>(cy - lbRect.y, cx - lbRect.x);
                        sum += static_cast<double>(std::abs(static_cast<int>(a[0]) - static_cast<int>(b[0])) +
                                                   std::abs(static_cast<int>(a[1]) - static_cast<int>(b[1])) +
                                                   std::abs(static_cast<int>(a[2]) - static_cast<int>(b[2])));
                        ++cnt;
                    }
                }
                return cnt > 0 ? (sum / static_cast<double>(cnt * 3)) : -1.0;
            };

            const double leftLegDiff  = meanAbsDiffSpan(622, 634, arrowCy - 1, arrowCy + 1);
            const double rightLegDiff = meanAbsDiffSpan(646, 658, arrowCy - 1, arrowCy + 1);
            if (leftLegDiff >= 0.0 && rightLegDiff >= 0.0) {
                legDiff = 0.5 * (leftLegDiff + rightLegDiff);
            }

            leftFloorDiff  = meanAbsDiffSpan(530, 610, arrowCy, arrowCy);
            rightFloorDiff = meanAbsDiffSpan(668, 735, arrowCy, arrowCy);
            if (leftFloorDiff >= 0.0 && rightFloorDiff >= 0.0) {
                floorDiff = 0.5 * (leftFloorDiff + rightFloorDiff);
            }

            for (int y = lbRect.y; y < lbRect.y + lbRect.height; ++y) {
                const cv::Vec3b* rFx   = canvasFx.ptr<cv::Vec3b>(y);
                const cv::Vec3b* rNoFx = canvasNoFx.ptr<cv::Vec3b>(y);
                for (int x = lbRect.x; x < lbRect.x + lbRect.width; ++x) {
                    if (rFx[x] != rNoFx[x]) ++overlayDiff;
                }
            }
        }

        tc20 = calOk && patchOk && dimsOk &&
               legDiff >= 0.0 && legDiff < 18.0 &&
               leftFloorDiff > 30.0 && rightFloorDiff > 30.0 && floorDiff > 30.0 &&
               overlayDiff > 500;
        std::ostringstream ds;
        ds << std::fixed << std::setprecision(1)
           << "patches=" << patches.size()
           << " legA=" << meanLegAlpha
           << " beigeA=" << meanBeigeAlpha
           << " navyA=" << meanNavyAlpha
           << " legDiff=" << legDiff
           << " floorDiff=" << floorDiff
           << " fxDeltaPx=" << overlayDiff;
        tc20Detail = ds.str();
    }
    out.push_back(makeLine("TC-20", "Foreground leg occlusion two-tone separation & broadcast floor tactical projections",
                           tc20, tc20Detail));

    // TC-21: Live FloorTunerParams sanitization, TunerPanel slider math, UserPrefs persistence & render response
    bool        tc21 = false;
    std::string tc21Detail;
    {
        FloorTunerParams defP{};
        FloorTunerParams dirtyP{};
        dirtyP.snapRadiusM         = std::numeric_limits<float>::quiet_NaN();
        dirtyP.arrivalRadiusM      = 99.f;
        dirtyP.arrivalRingRadiusM  = -5.f;
        dirtyP.chalkWidthScale     = std::numeric_limits<float>::infinity();
        dirtyP.haloOpacityScale    = 10.f;
        dirtyP.guardContestRadiusM = 0.01f;
        dirtyP.openSpacingDistM    = 9.9f;
        dirtyP.openCatchOuterM     = 0.1f;
        dirtyP.legOcclusionAlpha   = -0.5f;
        dirtyP.legOcclusionSens    = 5.0f;
        const FloorTunerParams cleanP = dirtyP.sanitized();
        const bool sanitizeOk =
            defP.isDefault() &&
            !cleanP.isDefault() &&
            std::fabs(cleanP.snapRadiusM         - defP.snapRadiusM) < 1e-4f &&
            std::fabs(cleanP.arrivalRadiusM      - FloorTunerParams::kMaxArrivalRadiusM) < 1e-4f &&
            std::fabs(cleanP.arrivalRingRadiusM  - FloorTunerParams::kMinArrivalRingRadiusM) < 1e-4f &&
            std::fabs(cleanP.chalkWidthScale     - defP.chalkWidthScale) < 1e-4f &&
            std::fabs(cleanP.haloOpacityScale    - FloorTunerParams::kMaxHaloOpacityScale) < 1e-4f &&
            std::fabs(cleanP.guardContestRadiusM - FloorTunerParams::kMinGuardContestRadiusM) < 1e-4f &&
            std::fabs(cleanP.openSpacingDistM    - FloorTunerParams::kMaxOpenSpacingDistM) < 1e-4f &&
            std::fabs(cleanP.openCatchOuterM     - FloorTunerParams::kMinOpenCatchOuterM) < 1e-4f &&
            std::fabs(cleanP.legOcclusionAlpha   - FloorTunerParams::kMinLegOcclusionAlpha) < 1e-4f &&
            std::fabs(cleanP.legOcclusionSens    - FloorTunerParams::kMaxLegOcclusionSens) < 1e-4f;

        // Slider value mapping, nudging, formatting & single-slider reset across all 10 parameters
        const ui::Layout L = ui::computeLayout(1600.f, 900.f);
        bool sliderMathOk = true;
        FloorTunerParams workP{};
        for (int i = 0; i < ui::TunerPanel::kParamCount; ++i) {
            const auto& sp = ui::TunerPanel::specAt(i);
            const ofRectangle tr = ui::TunerPanel::sliderTrackRect(L, i);
            const float loVal = ui::TunerPanel::valueAtX(L, i, tr.x - 10.f, true);
            const float hiVal = ui::TunerPanel::valueAtX(L, i, tr.getRight() + 10.f, true);
            if (std::fabs(loVal - sp.minVal) > 1e-3f || std::fabs(hiVal - sp.maxVal) > 1e-3f) {
                sliderMathOk = false;
            }
            ui::TunerPanel::setParam(workP, i, sp.minVal);
            ui::TunerPanel::nudgeParam(workP, i, +2);
            const float nudged = ui::TunerPanel::getParam(workP, i);
            if (nudged <= sp.minVal + 1e-4f || nudged > sp.maxVal + 1e-4f) {
                sliderMathOk = false;
            }
            if (ui::TunerPanel::formatParamValue(i, nudged).empty()) {
                sliderMathOk = false;
            }
            ui::TunerPanel::resetParam(workP, i);
            if (std::fabs(ui::TunerPanel::getParam(workP, i) - sp.defaultVal) > 1e-3f) {
                sliderMathOk = false;
            }
        }
        sliderMathOk = sliderMathOk && workP.isDefault();

        // SessionStore UserPrefs JSON round-trip + legacy fallback
        UserPrefs up;
        up.tuner.snapRadiusM         = 1.40f;
        up.tuner.arrivalRadiusM      = 1.25f;
        up.tuner.arrivalRingRadiusM  = 1.10f;
        up.tuner.chalkWidthScale     = 1.50f;
        up.tuner.haloOpacityScale    = 0.70f;
        up.tuner.guardContestRadiusM = 2.15f;
        up.tuner.openSpacingDistM    = 4.20f;
        up.tuner.openCatchOuterM     = 1.65f;
        up.tuner.legOcclusionAlpha   = 0.60f;
        up.tuner.legOcclusionSens    = 1.35f;
        const std::string upJson = SessionStore::serializeUserPrefsJson(up, 1700000000000LL);
        UserPrefs upParsed;
        const bool prefsRtOk =
            SessionStore::parseUserPrefsJson(upJson, upParsed) &&
            std::fabs(upParsed.tuner.snapRadiusM         - 1.40f) < 1e-2f &&
            std::fabs(upParsed.tuner.arrivalRadiusM      - 1.25f) < 1e-2f &&
            std::fabs(upParsed.tuner.arrivalRingRadiusM  - 1.10f) < 1e-2f &&
            std::fabs(upParsed.tuner.chalkWidthScale     - 1.50f) < 1e-2f &&
            std::fabs(upParsed.tuner.haloOpacityScale    - 0.70f) < 1e-2f &&
            std::fabs(upParsed.tuner.guardContestRadiusM - 2.15f) < 1e-2f &&
            std::fabs(upParsed.tuner.openSpacingDistM    - 4.20f) < 1e-2f &&
            std::fabs(upParsed.tuner.openCatchOuterM     - 1.65f) < 1e-2f &&
            std::fabs(upParsed.tuner.legOcclusionAlpha   - 0.60f) < 1e-2f &&
            std::fabs(upParsed.tuner.legOcclusionSens    - 1.35f) < 1e-2f;
        UserPrefs legacyUp;
        const bool legacyUpOk =
            SessionStore::parseUserPrefsJson(
                "{\"schemaVersion\":1,\"lastClipId\":\"clip01\",\"lastFrame\":12,\"playbackRate\":1.0}",
                legacyUp) &&
            legacyUp.tuner.isDefault();

        // Render response: legOcclusionAlpha = 0 disables leg masking (arrow paints over leg), 1 preserves leg
        const CourtSpec spec21{};
        CourtModel cm21;
        const double H21[9] = {40.0, 0.0,  60.0,
                               0.0,  40.0, 50.0,
                               0.0,  0.0,  1.0};
        const bool cal21Ok = cm21.setCourtToImage(H21);
        ofPixels rgb21;
        rgb21.allocate(1280, 720, OF_PIXELS_RGB);
        for (int y = 0; y < 720; ++y) {
            for (int x = 0; x < 1280; ++x) {
                const bool legCol = (y >= 240 && y < 400 && x >= 620 && x < 660);
                rgb21.setColor(x, y, legCol ? ofColor(20, 28, 38) : ofColor(208, 178, 134));
            }
        }
        Track tr21;
        tr21.id = 77;
        tr21.team = Team::A;
        tr21.onCourt = true;
        tr21.visible = true;
        tr21.box = ofRectangle(600.f, 200.f, 80.f, 200.f);
        tr21.footPx = {640.f, 400.f};
        tr21.courtM = cm21.imageToCourt(tr21.footPx);
        FrameTracks ft21;
        ft21.frameIndex = 5;
        ft21.tracks = {tr21};
        FrameResult fr21;
        fr21.ok = true;
        fr21.calib.trusted = true;
        fr21.frame = ft21;
        ui::Chalkboard cb21;
        ui::ChalkStroke st21;
        st21.tool = ui::ChalkTool::RunArrow;
        st21.startM = cm21.imageToCourt({520.f, 340.f});
        st21.endM   = cm21.imageToCourt({760.f, 340.f});
        st21.startFrame = 0;
        st21.endFrame   = 20;
        cb21.addStroke(st21);
        TeamMetrics tm21{};
        std::vector<TacticalSegment> seg21;
        std::vector<MatchupLink> mu21;
        std::vector<WhatIfOverride> ov21;
        PairwiseSeries pw21;
        TacticalCardData baseCard;
        baseCard.clipFileName = "tuner_test.mp4";
        baseCard.frameIdx = 5;
        baseCard.totalFrames = 20;
        baseCard.fps = 30.f;
        baseCard.spec = &spec21;
        baseCard.rawRes = &fr21;
        baseCard.dispFrame = &ft21;
        baseCard.baseMetricsA = &tm21;
        baseCard.baseMetricsB = &tm21;
        baseCard.metricsA = &tm21;
        baseCard.metricsB = &tm21;
        baseCard.rgbPixels = &rgb21;
        baseCard.frameModel = &cm21;
        baseCard.segments = &seg21;
        baseCard.matchups = &mu21;
        baseCard.overrides = &ov21;
        baseCard.pairwise = &pw21;
        ui::Chalkboard emptyCb21;
        baseCard.chalk = &emptyCb21;
        baseCard.branding = ui::makeTeamBranding("WAS", "DAL");

        const cv::Mat cleanCard = renderTacticalCardCanvas(baseCard);
        TacticalCardData cardOccOn = baseCard;
        cardOccOn.chalk = &cb21;
        cardOccOn.tuner.legOcclusionAlpha = 1.0f;
        const cv::Mat matOccOn = renderTacticalCardCanvas(cardOccOn);

        TacticalCardData cardOccOff = baseCard;
        cardOccOff.chalk = &cb21;
        cardOccOff.tuner.legOcclusionAlpha = 0.0f;
        const cv::Mat matOccOff = renderTacticalCardCanvas(cardOccOff);

        double legDiffOn = -1.0;
        double legDiffOff = -1.0;
        if (!cleanCard.empty() && !matOccOn.empty() && !matOccOff.empty()) {
            const ofRectangle lb21 = ui::videoLetterboxRect(L);
            const float sx21 = lb21.width / 1280.f;
            const float sy21 = lb21.height / 720.f;
            const int x0 = static_cast<int>(std::lround(lb21.x + 626.f * sx21));
            const int x1 = static_cast<int>(std::lround(lb21.x + 654.f * sx21));
            const int cy = static_cast<int>(std::lround(lb21.y + 340.f * sy21));
            double sumOn = 0.0;
            double sumOff = 0.0;
            int cnt = 0;
            for (int x = x0; x <= x1; ++x) {
                const cv::Vec3b ref = cleanCard.at<cv::Vec3b>(cy, x);
                const cv::Vec3b pOn = matOccOn.at<cv::Vec3b>(cy, x);
                const cv::Vec3b pOff = matOccOff.at<cv::Vec3b>(cy, x);
                sumOn  += (std::abs(int(pOn[0]) - int(ref[0])) + std::abs(int(pOn[1]) - int(ref[1])) + std::abs(int(pOn[2]) - int(ref[2]))) / 3.0;
                sumOff += (std::abs(int(pOff[0]) - int(ref[0])) + std::abs(int(pOff[1]) - int(ref[1])) + std::abs(int(pOff[2]) - int(ref[2]))) / 3.0;
                ++cnt;
            }
            if (cnt > 0) {
                legDiffOn  = sumOn / static_cast<double>(cnt);
                legDiffOff = sumOff / static_cast<double>(cnt);
            }
        }
        const bool renderOk = cal21Ok && legDiffOn >= 0.0 && legDiffOn < 15.0 && legDiffOff > 35.0;
        tc21 = sanitizeOk && sliderMathOk && prefsRtOk && legacyUpOk && renderOk;
        std::ostringstream ds;
        ds << std::fixed << std::setprecision(1)
           << "sanitize=" << (sanitizeOk ? "ok" : "FAIL")
           << " slider=" << (sliderMathOk ? "ok" : "FAIL")
           << " prefsRt=" << (prefsRtOk ? "ok" : "FAIL")
           << " legacy=" << (legacyUpOk ? "ok" : "FAIL")
           << " legDiffOn=" << legDiffOn
           << " legDiffOff=" << legDiffOff;
        tc21Detail = ds.str();
    }
    out.push_back(makeLine("TC-21", "Live FloorTunerParams sanitization, TunerPanel slider math, UserPrefs persistence & render response",
                           tc21, tc21Detail));

    return out;
}

} // namespace bv
