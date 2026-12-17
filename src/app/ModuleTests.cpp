#include "app/ModuleTests.h"
#include "app/ClipJobRunner.h"
#include "app/ReplaySelfTest.h"
#include "app/RosterLookup.h"
#include "app/SessionStore.h"
#include "app/StatsExport.h"
#include "app/TacticalSelfTest.h"

#include "analysis/MetricsSelfTest.h"
#include "analysis/MetricsStressTest.h"
#include "analysis/TacticalAnalyzer.h"
#include "core/FrameCache.h"
#include "core/FrameCacheSelfTest.h"
#include "core/PathUtil.h"
#include "vision/CourtCalibSelfTest.h"
#include "vision/DetectorSelfTest.h"
#include "vision/TrackerSelfTest.h"

#include "ofFileUtils.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <system_error>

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

namespace bv {

// Defined in ClipJobRunner.cpp to test worker flags & exit finalization without bloating ClipJobRunner.h.
std::string buildClipJobWorkerCommandLineForTest(const std::string& scriptPath,
                                                 const std::string& source,
                                                 float maxMinutes,
                                                 const std::string& progressPath);
void finalizeClipJobExit(ClipJobStatus& st, unsigned long exitCode,
                         const std::string& logPath, double elapsedSec);

// Defined in TacticalCardCpu.cpp to verify single-jersey opposing-team matchup resolution.
void resolveMatchupSelectionPair(const std::vector<Track>& tracks,
                                 const std::vector<MatchupLink>& matchups,
                                 const std::string& jerseyA,
                                 const std::string& jerseyB,
                                 int& selA,
                                 int& selB);

namespace {

namespace fs = std::filesystem;

struct TempDirGuard {
    fs::path root;
    fs::path dir;

    TempDirGuard() {
        static std::atomic<std::uint64_t> seq{0};
#ifdef _WIN32
        const auto pid = static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
        const auto pid = static_cast<std::uint64_t>(::getpid());
#endif
        std::error_code ec;
        fs::path base;
        if (!pathutil::makeFsPath(ofToDataPath("cache", true), base) || base.empty()) {
            base = fs::current_path(ec);
        }
        root = base / ("_selftest_ux_" + std::to_string(pid) + "_" +
                       std::to_string(seq.fetch_add(1, std::memory_order_relaxed)));
        dir  = root / "cache";
        fs::remove_all(root, ec);
        fs::create_directories(dir, ec);
    }

    TempDirGuard(const TempDirGuard&)            = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;

    ~TempDirGuard() {
        if (!root.empty()) {
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    }
};

bool hasLeftoverTmpFiles(const fs::path& dir) {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        const std::string name = pathutil::pathToUtf8(entry.path().filename());
        if (name.size() >= 4u && name.compare(name.size() - 4u, 4u, ".tmp") == 0) {
            return true;
        }
    }
    return false;
}

bool isPrintableAsciiString(const std::string& s) {
    for (char c : s) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc < 0x20u || uc > 0x7Eu) return false;
    }
    return true;
}

bool writeTextSmall(const fs::path& p, const std::string& data) {
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream os(p, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    os.write(data.data(), static_cast<std::streamsize>(data.size()));
    return !os.fail();
}

ModuleTestLine makeUxLine(const char* id, const char* title, bool pass, const std::string& detail) {
    ModuleTestLine l;
    l.module = "UxServices";
    l.id     = id;
    l.title  = title;
    l.detail = detail;
    l.pass   = pass;
    return l;
}

std::vector<ModuleTestLine> runUxServicesSelfTest() {
    std::vector<ModuleTestLine> lines;

    // UX-01: RosterLookup (synthetic & real cache, aliases, shortName, ASCII sanitization)
    {
        TempDirGuard guard;
        const std::string tmpRoot = pathutil::pathToUtf8(guard.dir);

        // Missing _rosters_cache should still resolve built-in era-aware NBA rosters cleanly.
        RosterLookup missingDir;
        const bool okMissingPost = missingDir.load(tmpRoot, "DAL", "MEM", "2025-04-18") &&
                                   missingDir.formatBadge("DAL", "21", Team::A) == "DAL #21 D. Gafford" &&
                                   missingDir.formatBadge("MEM", "13", Team::B) == "MEM #13 J. Jackson Jr." &&
                                   missingDir.fullName(Team::A, "3") == "Anthony Davis" &&
                                   missingDir.fullName(Team::A, "77").empty();

        RosterLookup missingPre;
        const bool okMissingPre = missingPre.load(tmpRoot, "WAS", "DAL", "2025-01-27") &&
                                  missingPre.shortName(Team::B, "77") == "L. Doncic";

        // Synthetic _rosters_cache with WSH/PHO aliases, accented UTF-8 names (hex-escaped ASCII),
        // corrupt JSON file, and rosters_custom.json with BRK/CHO aliases.
        const fs::path rcDir = guard.dir / "_rosters_cache";
        const std::string wshJson =
            "{\"team\":\"WSH\",\"date\":\"2025-01-27\",\"players\":["
            "{\"jersey\":\"13\",\"name\":\"Jordan Poole\"},"
            "{\"jersey\":\"99\",\"name\":\"Luka Don\xC4\x8Di\xC4\x87\"},"
            "{\"jersey\":\"7\",\"name\":\"Kristaps Porzi\xC5\x86\xC4\xA3is\"}]}";
        const std::string phoJson =
            "{\"team\":\"PHO\",\"date\":\"2025-01-27\",\"names\":{"
            "\"15\":\"Nikola Joki\xC4\x87\","
            "\"28\":\"Alperen \xC5\x9E" "eng\xC3\xBCn\","
            "\"35\":\"Robert Williams III\"}}";
        const std::string customJson =
            "{\"BRK\":{\"4\":\"Dereck Lively II\"},\"CHO\":{\"25\":\"P.J. Washington\"}}";
        writeTextSmall(rcDir / "2025-01-27_WSH_v2.json", wshJson);
        writeTextSmall(rcDir / "2025-01-27_PHO.json", phoJson);
        writeTextSmall(rcDir / "2025-01-27_BAD.json", "{corrupt truncated");
        writeTextSmall(guard.dir / "rosters_custom.json", customJson);

        RosterLookup synth;
        const bool loadedSynth = synth.load(tmpRoot, "WAS", "PHX", "2025-01-27");
        const std::string fnDoncic = synth.fullName(Team::A, "99");
        const std::string snDoncic = synth.shortName(Team::A, "99");
        const std::string fnPorz   = synth.fullName(Team::A, "7");
        const std::string snJokic  = synth.shortName(Team::B, "15");
        const std::string snSengun = synth.shortName(Team::B, "28");
        const std::string snWill   = synth.shortName(Team::B, "35");
        const std::string badgeOk  = synth.formatBadge("WAS", "99", Team::A);
        const std::string badgeUnk = synth.formatBadge("WAS", "88", Team::A);
        const auto mapA = synth.buildNameMap(Team::A);
        bool allAscii = isPrintableAsciiString(fnDoncic) && isPrintableAsciiString(fnPorz) &&
                        isPrintableAsciiString(snJokic) && isPrintableAsciiString(snSengun);
        for (const auto& kv : mapA) {
            if (!isPrintableAsciiString(kv.second)) allAscii = false;
        }
        const bool okSynth = loadedSynth &&
                             fnDoncic == "Luka Doncic" && snDoncic == "L. Doncic" &&
                             fnPorz == "Kristaps Porzingis" &&
                             snJokic == "N. Jokic" && snSengun == "A. Sengun" &&
                             snWill == "R. Williams III" &&
                             badgeOk == "WAS #99 L. Doncic" && badgeUnk == "WAS #88" &&
                             mapA.count("99") == 1u && mapA.at("99") == "L. Doncic" && allAscii;

        RosterLookup customAliases;
        const bool okCustom = customAliases.load(tmpRoot, "BKN", "CHA") &&
                              customAliases.shortName(Team::A, "4") == "D. Lively II" &&
                              customAliases.shortName(Team::B, "25") == "P.J. Washington" &&
                              RosterLookup::formatShortName("Jaren Jackson Jr.") == "J. Jackson Jr." &&
                              RosterLookup::formatShortName("Daniel Gafford") == "D. Gafford";

        // Verify real bin/data/cache/_rosters_cache/ when available.
        bool okRealCache = true;
        const std::string realCache = ofToDataPath("cache", true);
        fs::path realCacheFs;
        std::error_code ec;
        if (pathutil::makeFsPath(realCache, realCacheFs) &&
            fs::is_directory(realCacheFs / "_rosters_cache", ec) && !ec) {
            RosterLookup realRl;
            okRealCache = realRl.load(realCache, "DAL", "MEM", "2025-04-18") &&
                          realRl.formatBadge("DAL", "21", Team::A) == "DAL #21 D. Gafford" &&
                          realRl.formatBadge("MEM", "13", Team::B) == "MEM #13 J. Jackson Jr.";
        }

        const bool pass = okMissingPost && okMissingPre && okSynth && okCustom && okRealCache;
        std::ostringstream ds;
        ds << "post=" << (okMissingPost ? "ok" : "FAIL")
           << " pre=" << (okMissingPre ? "ok" : "FAIL")
           << " synth=" << (okSynth ? "ok" : "FAIL")
           << " custom=" << (okCustom ? "ok" : "FAIL")
           << " real=" << (okRealCache ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-01", "RosterLookup cache/aliases/shortName & ASCII sanitize", pass, ds.str()));
    }

    // UX-02: SessionStore UserPrefs atomic round-trip & corrupt fallback
    {
        TempDirGuard guard;
        const std::string tmpRoot = pathutil::pathToUtf8(guard.dir);

        UserPrefs p;
        p.lastClipId   = "2025-04-18-dal-vs-mem-playin";
        p.lastFrame    = 432;
        p.playbackRate = 0.5f;
        p.showMatchups = true;
        p.showAreaHull = true;
        p.showCamFov   = true;
        p.showOverlay  = false;
        p.showLabels   = false;
        p.skipCutaways = false;
        p.loopEnabled  = true;

        UserPrefs loaded;
        const bool saved1 = SessionStore::saveUserPrefs(tmpRoot, p);
        const bool read1  = saved1 && SessionStore::loadUserPrefs(tmpRoot, loaded);
        const bool eq1    = read1 &&
                            loaded.schemaVersion == 1 &&
                            loaded.lastClipId == p.lastClipId &&
                            loaded.lastFrame == p.lastFrame &&
                            std::abs(loaded.playbackRate - p.playbackRate) < 1e-3f &&
                            loaded.showMatchups == p.showMatchups &&
                            loaded.showAreaHull == p.showAreaHull &&
                            loaded.showCamFov == p.showCamFov &&
                            loaded.showOverlay == p.showOverlay &&
                            loaded.showLabels == p.showLabels &&
                            loaded.skipCutaways == p.skipCutaways &&
                            loaded.loopEnabled == p.loopEnabled;

        // Second overwrite + NaN/Inf/traversal sanitization + zero leftover .tmp files.
        UserPrefs dirty = p;
        dirty.lastClipId   = "../escape";
        dirty.lastFrame    = -25;
        dirty.playbackRate = std::numeric_limits<float>::quiet_NaN();
        const std::string dirtyJson = SessionStore::serializeUserPrefsJson(dirty, 123456);
        const bool noBadNum = dirtyJson.find("NaN") == std::string::npos &&
                              dirtyJson.find("Inf") == std::string::npos;
        UserPrefs cleanLoaded;
        const bool saved2 = SessionStore::saveUserPrefs(tmpRoot, dirty);
        const bool read2  = saved2 && SessionStore::loadUserPrefs(tmpRoot, cleanLoaded) &&
                            cleanLoaded.lastClipId.empty() &&
                            cleanLoaded.lastFrame == 0 &&
                            std::abs(cleanLoaded.playbackRate - 1.0f) < 1e-3f;
        const bool noTmp = !hasLeftoverTmpFiles(guard.dir);

        // Corrupt/truncated JSON & unsupported schemaVersion must return false without modifying out.
        writeTextSmall(guard.dir / "_user_prefs.json", "{\"schemaVersion\":1,\"lastFrame\":");
        UserPrefs sentinel;
        sentinel.lastFrame = 777;
        const bool rejCorrupt = !SessionStore::loadUserPrefs(tmpRoot, sentinel) && sentinel.lastFrame == 777;

        writeTextSmall(guard.dir / "_user_prefs.json", "{\"schemaVersion\":99,\"lastFrame\":1}");
        const bool rejSchema = !SessionStore::loadUserPrefs(tmpRoot, sentinel) && sentinel.lastFrame == 777;

        const bool pass = eq1 && noBadNum && read2 && noTmp && rejCorrupt && rejSchema;
        std::ostringstream ds;
        ds << "rt=" << (eq1 ? "ok" : "FAIL") << " sanitize=" << (noBadNum && read2 ? "ok" : "FAIL")
           << " noTmp=" << (noTmp ? "ok" : "FAIL") << " corrupt=" << (rejCorrupt && rejSchema ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-02", "SessionStore UserPrefs atomic round-trip & corrupt guard", pass, ds.str()));
    }

    // UX-03: SessionStore ClipAnnotations round-trip, traversal rejection & NaN/Inf guard
    {
        TempDirGuard guard;
        const std::string tmpRoot = pathutil::pathToUtf8(guard.dir);
        const std::string clipId  = "2025-04-18-dal-vs-mem-playin";

        ClipAnnotations ann;
        ann.clipId = clipId;
        ann.bookmarks.push_back(FrameBookmark{120, 4.0, "P03 \"Cut\" \\ \n 00:04"});
        ann.bookmarks.push_back(FrameBookmark{355, 11.833, "P07 - 00:12"});
        ann.strokes.push_back(SavedStroke{"RunArrow", 12.5f, 4.2f, 21.0f, 7.6f, 100, 220, "A"});
        ann.strokes.push_back(SavedStroke{"PassArrow", 14.0f, 12.1f, 23.4f, 6.0f, 110, 240, "B"});
        ann.strokes.push_back(SavedStroke{"ScreenBar", 18.2f, 8.5f, 19.1f, 9.2f, 120, 180, "UNK"});
        ann.strokes.push_back(SavedStroke{"ZoneCircle", 24.0f, 7.62f, 25.5f, 7.62f, 130, 250, "A"});

        ClipAnnotations loaded;
        const bool saved = SessionStore::saveAnnotations(tmpRoot, clipId, ann);
        const bool read  = saved && SessionStore::loadAnnotations(tmpRoot, clipId, loaded);
        const bool okRt  = read &&
                           loaded.schemaVersion == 1 &&
                           loaded.clipId == clipId &&
                           loaded.updatedAtEpochMs > 0 &&
                           loaded.bookmarks.size() == 2u &&
                           loaded.bookmarks[0].frameIndex == 120 &&
                           std::abs(loaded.bookmarks[0].timeSec - 4.0) < 1e-3 &&
                           loaded.bookmarks[0].label == ann.bookmarks[0].label &&
                           loaded.bookmarks[1].frameIndex == 355 &&
                           loaded.strokes.size() == 4u &&
                           loaded.strokes[0].tool == "RunArrow" &&
                           loaded.strokes[1].tool == "PassArrow" &&
                           loaded.strokes[2].tool == "ScreenBar" &&
                           loaded.strokes[3].tool == "ZoneCircle" &&
                           loaded.strokes[0].colorTeam == "A" &&
                           loaded.strokes[1].colorTeam == "B" &&
                           loaded.strokes[2].colorTeam == "UNK" &&
                           std::abs(loaded.strokes[0].startX - 12.5f) < 1e-3f &&
                           loaded.strokes[3].endFrame == 250;
        const bool noTmp = !hasLeftoverTmpFiles(guard.dir / clipId);

        const std::string rawSchema = SessionStore::serializeAnnotationsJson(ann, 987654321);
        const bool okSchema = rawSchema.find("\"schemaVersion\":1") != std::string::npos &&
                              rawSchema.find("\"clipId\":\"2025-04-18-dal-vs-mem-playin\"") != std::string::npos &&
                              rawSchema.find("\"updatedAtEpochMs\":987654321") != std::string::npos &&
                              rawSchema.find("\"bookmarks\":[") != std::string::npos &&
                              rawSchema.find("\"strokes\":[") != std::string::npos;

        // Invalid / path-traversal clipIds must be rejected cleanly.
        bool okTraversal = true;
        const char* badIds[] = {"", "../escape", "a/b", "a\\b", ".hidden", "C:evil", "clip..id"};
        for (const char* bid : badIds) {
            ClipAnnotations tmpOut;
            if (SessionStore::saveAnnotations(tmpRoot, bid, ann)) okTraversal = false;
            if (SessionStore::loadAnnotations(tmpRoot, bid, tmpOut)) okTraversal = false;
        }

        // NaN / Inf coordinates, negative timeSec, inverted frames, unknown tool/team sanitization.
        ClipAnnotations poison;
        poison.clipId = "poison_clip";
        poison.bookmarks.push_back(FrameBookmark{-10, std::numeric_limits<double>::quiet_NaN(), "bad"});
        poison.strokes.push_back(SavedStroke{
            "UnknownTool",
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            3.5f,
            300, 100,
            "ZZ"
        });
        const std::string poisonJson = SessionStore::serializeAnnotationsJson(poison, 111);
        ClipAnnotations poisonLoaded;
        const bool okSanitize = poisonJson.find("NaN") == std::string::npos &&
                                poisonJson.find("Inf") == std::string::npos &&
                                SessionStore::saveAnnotations(tmpRoot, "poison_clip", poison) &&
                                SessionStore::loadAnnotations(tmpRoot, "poison_clip", poisonLoaded) &&
                                poisonLoaded.bookmarks.size() == 1u &&
                                poisonLoaded.bookmarks[0].frameIndex == 0 &&
                                poisonLoaded.bookmarks[0].timeSec == 0.0 &&
                                poisonLoaded.strokes.size() == 1u &&
                                poisonLoaded.strokes[0].tool == "RunArrow" &&
                                poisonLoaded.strokes[0].colorTeam == "UNK" &&
                                poisonLoaded.strokes[0].startX == 0.f &&
                                poisonLoaded.strokes[0].startY == 0.f &&
                                poisonLoaded.strokes[0].endX == 0.f &&
                                std::abs(poisonLoaded.strokes[0].endY - 3.5f) < 1e-3f &&
                                poisonLoaded.strokes[0].startFrame == 100 &&
                                poisonLoaded.strokes[0].endFrame == 300;

        // Corrupt JSON returns false and leaves output untouched.
        writeTextSmall(guard.dir / clipId / "annotations.json", "{\"schemaVersion\":1,\"strokes\":[{");
        ClipAnnotations sentinel;
        sentinel.clipId = "keep_me";
        const bool okCorrupt = !SessionStore::loadAnnotations(tmpRoot, clipId, sentinel) &&
                               sentinel.clipId == "keep_me";

        const bool pass = okRt && noTmp && okSchema && okTraversal && okSanitize && okCorrupt;
        std::ostringstream ds;
        ds << "rt=" << (okRt && noTmp ? "ok" : "FAIL")
           << " schema=" << (okSchema ? "ok" : "FAIL")
           << " traversal=" << (okTraversal ? "ok" : "FAIL")
           << " sanitize=" << (okSanitize ? "ok" : "FAIL")
           << " corrupt=" << (okCorrupt ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-03", "SessionStore ClipAnnotations round-trip & safety guards", pass, ds.str()));
    }

    // UX-04: ClipJobRunner source validation, progress JSON & --export-stats default
    {
        TempDirGuard guard;
        const fs::path dummyVideo = guard.dir / "sample clip.mp4";
        writeTextSmall(dummyVideo, "MP4");

        std::string cleaned, err;
        const bool okUrl   = ClipJobRunner::validateSourceInput("  \"https://example.com/game.mp4\"  ", cleaned, err) &&
                             cleaned == "https://example.com/game.mp4";
        const bool okLocal = ClipJobRunner::validateSourceInput(pathutil::pathToUtf8(dummyVideo), cleaned, err) &&
                             !cleaned.empty();
        const bool rejEmpty   = !ClipJobRunner::validateSourceInput("   ", cleaned, err);
        const bool rejCtrl    = !ClipJobRunner::validateSourceInput("https://example.com/a\nb", cleaned, err);
        const bool rejShort   = !ClipJobRunner::validateSourceInput("http://a", cleaned, err);
        const bool rejMissing = !ClipJobRunner::validateSourceInput(
            pathutil::pathToUtf8(guard.dir / "does_not_exist.mp4"), cleaned, err);

        ClipJobStatus st;
        const bool okProg = ClipJobRunner::parseProgressJson(
                                "{\"stage\":\"STATS_EXPORT\",\"percent\":97.5,"
                                "\"detail\":\"Exporting stats_index.json\",\"clipId\":\"demo_clip\","
                                "\"done\":false,\"ok\":false}",
                                st) &&
                            st.stage == "STATS_EXPORT" &&
                            std::abs(st.percent - 97.5f) < 1e-2f &&
                            st.clipId == "demo_clip" &&
                            !st.finished;
        const bool rejProg = !ClipJobRunner::parseProgressJson("{broken", st);

        const std::string cmd = buildClipJobWorkerCommandLineForTest(
            "C:/proj/tools/analyze_nba.py",
            pathutil::pathToUtf8(dummyVideo),
            18.0f,
            "C:/proj/bin/data/cache/_import_progress.json");
        const std::string cmdNan = buildClipJobWorkerCommandLineForTest(
            "C:/proj/tools/analyze_nba.py",
            "https://example.com/clip.mp4",
            std::numeric_limits<float>::quiet_NaN(),
            "C:/proj/bin/data/cache/_import_progress.json");
        const bool okCmd = cmd.find("--input ") != std::string::npos &&
                           cmd.find("--max-minutes 18.00") != std::string::npos &&
                           cmd.find("--progress-json ") != std::string::npos &&
                           cmd.find("--export-stats") != std::string::npos &&
                           cmd.find('"') != std::string::npos &&
                           cmdNan.find("--max-minutes 0.00") != std::string::npos &&
                           cmdNan.find("--export-stats") != std::string::npos;

        const bool pass = okUrl && okLocal && rejEmpty && rejCtrl && rejShort && rejMissing &&
                          okProg && rejProg && okCmd;
        std::ostringstream ds;
        ds << "validate=" << (okUrl && okLocal && rejEmpty && rejCtrl && rejShort && rejMissing ? "ok" : "FAIL")
           << " progress=" << (okProg && rejProg ? "ok" : "FAIL")
           << " exportStatsCmd=" << (okCmd ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-04", "ClipJobRunner validation, progress & --export-stats flag", pass, ds.str()));
    }

    // UX-05: ClipJobRunner ETA estimator boundary cases & logPath preservation on failure
    {
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        const double kInf = std::numeric_limits<double>::infinity();
        const float  kNaNf = std::numeric_limits<float>::quiet_NaN();
        const float  kInff = std::numeric_limits<float>::infinity();

        const bool okLowPct =
            ClipJobRunner::computeImportEtaSec(15.0, 0.0f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(15.0, 1.0f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(15.0, 1.99f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(0.5, 50.0f) < 0.0;
        const bool okMidPct =
            std::abs(ClipJobRunner::computeImportEtaSec(10.0, 25.0f) - 30.0) < 1e-6 &&
            std::abs(ClipJobRunner::computeImportEtaSec(42.5, 50.0f) - 42.5) < 1e-6;
        const bool okHighPct =
            ClipJobRunner::computeImportEtaSec(100.0, 99.5f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(100.0, 99.9f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(100.0, 100.0f) < 0.0;
        const bool okBadInput =
            ClipJobRunner::computeImportEtaSec(-5.0, 50.0f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(10.0, -10.0f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(kNaN, 50.0f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(10.0, kNaNf) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(kInf, 50.0f) < 0.0 &&
            ClipJobRunner::computeImportEtaSec(10.0, kInff) < 0.0;
        const bool okClamp =
            std::abs(ClipJobRunner::computeImportEtaSec(50000.0, 2.0f) - 86400.0) < 1e-6;

        // Verify parseProgressJson and failure finalization preserve logPath verbatim.
        const std::string expectedLog = "C:/proj/bin/data/cache/_import_last.log";
        ClipJobStatus failSt;
        failSt.active  = true;
        failSt.logPath = expectedLog;
        const bool okParseErr = ClipJobRunner::parseProgressJson(
                                    "{\"stage\":\"ERROR\",\"percent\":37.0,\"detail\":\"CUDA OOM\","
                                    "\"done\":true,\"ok\":false,\"error\":\"CUDA OOM\"}",
                                    failSt) &&
                                failSt.logPath == expectedLog &&
                                failSt.error == "CUDA OOM" &&
                                failSt.finished && !failSt.succeeded;
        finalizeClipJobExit(failSt, 1u, expectedLog, 18.4);
        const bool okFailFinal = !failSt.active && failSt.finished && !failSt.succeeded &&
                                 failSt.logPath == expectedLog &&
                                 failSt.error == "CUDA OOM" &&
                                 std::abs(failSt.elapsedSec - 18.4) < 1e-6 &&
                                 failSt.etaSec < 0.0;

        // Fallback error when worker exits non-zero without writing error field still keeps logPath.
        ClipJobStatus crashSt;
        crashSt.active = true;
        finalizeClipJobExit(crashSt, 2u, expectedLog, 5.2);
        const bool okCrashFinal = !crashSt.active && crashSt.finished && !crashSt.succeeded &&
                                  crashSt.logPath == expectedLog &&
                                  crashSt.error.find("code 2") != std::string::npos &&
                                  crashSt.etaSec < 0.0;

        // Success exit also preserves logPath and finalizes percent to 100%.
        ClipJobStatus okSt;
        okSt.active = true;
        finalizeClipJobExit(okSt, 0u, expectedLog, 95.0);
        const bool okSuccFinal = !okSt.active && okSt.finished && okSt.succeeded &&
                                 okSt.logPath == expectedLog &&
                                 std::abs(okSt.percent - 100.f) < 1e-3f &&
                                 okSt.etaSec < 0.0;

        const bool pass = okLowPct && okMidPct && okHighPct && okBadInput && okClamp &&
                          okParseErr && okFailFinal && okCrashFinal && okSuccFinal;
        std::ostringstream ds;
        ds << "low=" << (okLowPct ? "ok" : "FAIL")
           << " mid=" << (okMidPct ? "ok" : "FAIL")
           << " high=" << (okHighPct ? "ok" : "FAIL")
           << " bad=" << (okBadInput ? "ok" : "FAIL")
           << " clamp=" << (okClamp ? "ok" : "FAIL")
           << " logPreserve=" << (okParseErr && okFailFinal && okCrashFinal && okSuccFinal ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-05", "ClipJobRunner ETA boundaries & logPath preservation on failure", pass, ds.str()));
    }

    // UX-06: TacticalCardCpu single-jersey matchup resolution (never self or teammate)
    {
        auto makeTrack = [](int id, Team team, const char* jersey, float x, float y) {
            Track tr;
            tr.id           = id;
            tr.team         = team;
            tr.jerseyNumber = jersey;
            tr.courtM       = {x, y};
            tr.onCourt      = true;
            tr.visible      = true;
            return tr;
        };
        const std::vector<Track> tracks = {
            makeTrack(10, Team::A, "24", 12.0f, 6.0f),
            makeTrack(11, Team::A, "7",  18.0f, 9.0f),
            makeTrack(20, Team::B, "31", 12.8f, 6.2f),
            makeTrack(21, Team::B, "25", 17.5f, 8.8f),
        };
        const int sid24 = tracks[0].selectionId();
        const int sid7  = tracks[1].selectionId();
        const int sid31 = tracks[2].selectionId();
        const int sid25 = tracks[3].selectionId();

        MatchupLink closestLk;
        closestLk.offenseId   = sid24;
        closestLk.defenseId   = sid31;
        closestLk.offenseTeam = Team::A;
        closestLk.offenseM    = tracks[0].courtM;
        closestLk.defenseM    = tracks[2].courtM;
        closestLk.distM       = 0.82f;
        const std::vector<MatchupLink> matchups = {closestLk};

        // 1. Single-jersey defender colliding with closest->defenseId: must pair with opposing WAS #24, never self.
        int a1 = -1, b1 = -1;
        resolveMatchupSelectionPair(tracks, matchups, "31", "", a1, b1);
        const bool okDefCollide = (a1 == sid31 && b1 == sid24 && a1 != b1);

        // 2. Single-jersey Team B player not in matchups: must pair with nearest Team A opponent (#7), never teammate (#31).
        int a2 = -1, b2 = -1;
        resolveMatchupSelectionPair(tracks, matchups, "25", "", a2, b2);
        const bool okUnassignedDef = (a2 == sid25 && b2 == sid7 && a2 != b2);

        // 3. Single-jersey offensive player (#24): pairs with assigned defender (#31).
        int a3 = -1, b3 = -1;
        resolveMatchupSelectionPair(tracks, matchups, "24", "", a3, b3);
        const bool okOffSingle = (a3 == sid24 && b3 == sid31);

        // 4. Explicit two-jersey pair ("7", "25") preserved verbatim.
        int a4 = -1, b4 = -1;
        resolveMatchupSelectionPair(tracks, matchups, "7", "25", a4, b4);
        const bool okExplicitPair = (a4 == sid7 && b4 == sid25);

        // 5. Empty jerseys fall back to closest matchup link.
        int a5 = -1, b5 = -1;
        resolveMatchupSelectionPair(tracks, matchups, "", "", a5, b5);
        const bool okAutoClosest = (a5 == sid24 && b5 == sid31);

        const bool pass = okDefCollide && okUnassignedDef && okOffSingle && okExplicitPair && okAutoClosest;
        std::ostringstream ds;
        ds << "defCollide=" << (okDefCollide ? "ok" : "FAIL")
           << " unassignedDef=" << (okUnassignedDef ? "ok" : "FAIL")
           << " offSingle=" << (okOffSingle ? "ok" : "FAIL")
           << " pair=" << (okExplicitPair ? "ok" : "FAIL")
           << " auto=" << (okAutoClosest ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-06", "TacticalCardCpu single-jersey opposing-team matchup resolution", pass, ds.str()));
    }

    // UX-07: FrameCache::build / buildJpegPack never leak empty cache dir on missing video
    {
        TempDirGuard guard;
        const std::string missingVideo = pathutil::pathToUtf8(guard.dir / "missing_clip_xyz.mp4");
        const fs::path cacheV1 = guard.dir / "leaked_v1";
        const fs::path cacheV2 = guard.dir / "leaked_v2";

        FrameCache fc;
        std::error_code ec;
        const bool okV1 = !fc.build(missingVideo, pathutil::pathToUtf8(cacheV1)) &&
                          !fs::exists(cacheV1, ec) && !ec;
        ec.clear();
        const bool okV2 = !fc.buildJpegPack(missingVideo, pathutil::pathToUtf8(cacheV2), 0) &&
                          !fs::exists(cacheV2, ec) && !ec;

        const bool pass = okV1 && okV2;
        std::ostringstream ds;
        ds << "v1NoLeak=" << (okV1 ? "ok" : "FAIL")
           << " v2NoLeak=" << (okV2 ? "ok" : "FAIL");
        lines.push_back(makeUxLine("UX-07", "FrameCache::build zero empty-dir leak on missing video", pass, ds.str()));
    }

    return lines;
}

template <typename T>
ModuleTestLine toLine(const char* module, const T& r) {
    ModuleTestLine l;
    l.module = module;
    l.id     = r.id;
    l.title  = r.title;
    l.detail = r.detail;
    l.pass   = r.pass;
    return l;
}

bool isSkippedLine(const ModuleTestLine& l) {
    return l.pass && l.detail.rfind("[SKIP]", 0) == 0;
}

void printGroup(const char* name, const std::vector<ModuleTestLine>& lines,
                int& pass, int& skip, int& total) {
    if (lines.empty()) return;
    std::printf("\n[%s]\n", name);
    for (const ModuleTestLine& l : lines) {
        const bool skipped = isSkippedLine(l);
        const char* tag    = skipped ? "SKIP" : (l.pass ? "PASS" : "FAIL");
        std::printf("  %-6s %-58.58s %s\n", l.id.c_str(), l.title.c_str(), tag);
        if ((skipped || !l.pass) && !l.detail.empty()) std::printf("         %s\n", l.detail.c_str());
        ++total;
        if (skipped) ++skip;
        else if (l.pass) ++pass;
    }
}

} // namespace

bool runModuleTests(const std::string& section, std::vector<ModuleTestLine>& out,
                    std::string& reportText) {
    out.clear();
    const bool all = (section.empty() || section == "all");

    std::vector<ModuleTestLine> metrics, stress, tracker, det, calib, replay, tactical, statsExport, ux, framecache;
    int pass = 0, skip = 0, total = 0;

    if (all || section == "metrics") {
        for (const auto& r : runMetricsSelfTest()) metrics.push_back(toLine("MetricEngine", r));
        printGroup("MetricEngine (METRICS.md M-01..M-12)", metrics, pass, skip, total);

        const StressResult s = runMetricsStressTest();
        ModuleTestLine l;
        l.module = "MetricEngine";
        l.id     = "S-01";
        l.title  = "randomised property tests over random point sets";
        l.detail = s.summary;
        l.pass   = (s.failures == 0 && s.cases > 0);
        stress.push_back(l);
        printGroup("MetricEngine stress", stress, pass, skip, total);
    }
    if (all || section == "tracker") {
        for (const auto& r : runTrackerSelfTest()) tracker.push_back(toLine("Tracker", r));
        printGroup("Tracker (SORT + ByteTrack)", tracker, pass, skip, total);
    }
    if (all || section == "detector") {
        for (const auto& r : runDetectorSelfTest()) det.push_back(toLine("Detector", r));
        printGroup("Detector (YOLOv8n)", det, pass, skip, total);
    }
    if (all || section == "calib") {
        for (const auto& r : runCourtCalibSelfTest()) {
            ModuleTestLine l = toLine("CourtCalibrator", r);
            if (r.skipped) {
                l.pass = true;
                if (l.detail.rfind("[SKIP]", 0) != 0) {
                    l.detail = "[SKIP] " + l.detail;
                }
            }
            calib.push_back(std::move(l));
        }
        printGroup("CourtCalibrator", calib, pass, skip, total);
    }
    if (section == "replay") {
        replay = runReplaySelfTest();
        printGroup("WAS-DAL recorded replay", replay, pass, skip, total);
    }
    if (section == "tactical") {
        tactical = runTacticalSelfTest();
        printGroup("Hybrid Tactical Analyzer (Phase 3)", tactical, pass, skip, total);
    }
    if (all || section == "stats" || section == "tactical") {
        statsExport = runStatsExportSelfTest();
        printGroup("StatsExport (Single-Source-of-Truth Index)", statsExport, pass, skip, total);
    }
    if (all || section == "ux" || section == "tactical") {
        ux = runUxServicesSelfTest();
        printGroup("UX Services (RosterLookup, SessionStore, ClipJobRunner)", ux, pass, skip, total);
    }
    if (section == "framecache") {
        FrameCacheSelfTestSummary summary;
        const std::string dataDir = ofToDataPath("", true);
        for (const auto& r : runFrameCacheSelfTest(dataDir, summary)) {
            framecache.push_back(toLine("FrameCache", r));
        }
        printGroup("FrameCache (Stage 0)", framecache, pass, skip, total);
    }

    out.insert(out.end(), metrics.begin(), metrics.end());
    out.insert(out.end(), stress.begin(), stress.end());
    out.insert(out.end(), tracker.begin(), tracker.end());
    out.insert(out.end(), det.begin(), det.end());
    out.insert(out.end(), calib.begin(), calib.end());
    out.insert(out.end(), replay.begin(), replay.end());
    out.insert(out.end(), tactical.begin(), tactical.end());
    out.insert(out.end(), statsExport.begin(), statsExport.end());
    out.insert(out.end(), ux.begin(), ux.end());
    out.insert(out.end(), framecache.begin(), framecache.end());

    char head[256];
    std::snprintf(head, sizeof(head), "BASKETVISION MODULE TESTS  (%s)\n", section.c_str());
    reportText = head;
    for (const ModuleTestLine& l : out) {
        const bool skipped = isSkippedLine(l);
        const char* tag    = skipped ? "SKIP  " : (l.pass ? "PASS  " : "FAIL  ");
        reportText += "  " + l.id + "  " + tag + l.title + "\n";
        if (!l.detail.empty()) reportText += "        " + l.detail + "\n";
    }
    const int fail = total - pass - skip;
    char tail[128];
    if (skip > 0) {
        std::snprintf(tail, sizeof(tail), "\nTOTAL %d passed, %d skipped, %d failed (%d total)\n",
                      pass, skip, fail, total);
    } else {
        std::snprintf(tail, sizeof(tail), "\nTOTAL %d / %d passed\n", pass, total);
    }
    reportText += tail;

    std::printf("%s", tail);
    return total > 0 && pass > 0 && fail == 0;
}

} // namespace bv
