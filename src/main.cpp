#include "ofMain.h"

#include "ofApp.h"

#include "app/Pipeline.h"
#include "app/ModuleTests.h"
#include "app/Probe.h"
#include "app/StatsExport.h"
#include "app/TacticalCardCpu.h"
#include "core/PathUtil.h"
#include "ui/UiSelfTest.h"
#include "ofAppGLFWWindow.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <charconv>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

// Application entry point. CLI flags:
//   (none)              Live window, real pipeline (or synthetic via --demo)
//   --shot              Hidden window, offscreen 1600x900 render -> bin/data/ui_shot_*.png
//   --selftest          Run UI self-tests and write bin/data/ui_selftest.txt
//   --pipeline <video> [start] [count]
//                       Run real pipeline (no GL) and write bin/data/pipeline_report.txt
//
// Note: openFrameworks needs a GL context for FBOs and font textures, so --shot
// creates a hidden, undecorated window rather than running completely headless,
// rendering into an ofFbo. --pipeline creates no window at all: FrameCache,
// Detector, Tracker, CourtCalibrator, and MetricEngine do not touch GL.

namespace {

#ifdef _WIN32
std::string wideToUtf8(const wchar_t* ws) {
    if (!ws || !ws[0]) return {};
    const std::size_t wlenSz = std::wcslen(ws);
    if (wlenSz > static_cast<std::size_t>((std::numeric_limits<int>::max)())) return {};
    const int wlen = static_cast<int>(wlenSz);
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, ws, wlen, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<std::size_t>(n), '\0');
    const int written = ::WideCharToMultiByte(CP_UTF8, 0, ws, wlen, out.data(), n, nullptr, nullptr);
    if (written <= 0) return {};
    out.resize(static_cast<std::size_t>(written));
    return out;
}
#endif

std::vector<std::string> readUtf8Args(int argc, char** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    // Probe shell32.dll dynamically from System32 so restricted headless sandboxes where
    // delay-loaded shell32.dll fails DllMain never trigger a delay-load exception.
    if (HMODULE hShell = ::LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        using CommandLineToArgvWFn = LPWSTR*(WINAPI*)(LPCWSTR, int*);
        auto fn = reinterpret_cast<CommandLineToArgvWFn>(
            ::GetProcAddress(hShell, "CommandLineToArgvW"));
        if (fn) {
            int wargc = 0;
            if (LPWSTR* wargv = fn(::GetCommandLineW(), &wargc)) {
                out.reserve(static_cast<std::size_t>(std::max(0, wargc)));
                for (int i = 0; i < wargc; ++i) {
                    out.push_back(wideToUtf8(wargv[i]));
                }
                ::LocalFree(wargv);
                ::FreeLibrary(hShell);
                return out;
            }
        }
        ::FreeLibrary(hShell);
    }
#endif
    out.reserve(static_cast<std::size_t>(std::max(0, argc)));
    for (int i = 0; i < argc; ++i) {
        out.emplace_back(argv[i] ? argv[i] : "");
    }
    return out;
}

bool looksLikeNegativeNumber(const std::string& s) {
    return s.size() >= 2u && s[0] == '-' && (s[1] >= '0' && s[1] <= '9');
}

bool isFlagToken(const std::string& s) {
    return !s.empty() && s[0] == '-' && !looksLikeNegativeNumber(s);
}

std::string resolveCliInputPath(const std::string& raw, const std::filesystem::path& launchCwd) {
    if (raw.empty()) return raw;
    std::filesystem::path rel;
    if (!bv::pathutil::makeFsPath(raw, rel)) return raw;
    if (rel.is_absolute()) {
        return bv::pathutil::pathToUtf8(rel.lexically_normal());
    }

    std::error_code ec;
    if (!launchCwd.empty()) {
        const std::filesystem::path cand = (launchCwd / rel).lexically_normal();
        if (std::filesystem::is_regular_file(cand, ec) && !ec) {
            return bv::pathutil::pathToUtf8(cand);
        }
    }

    // Fall back to bin/data/<arg> and bin/<arg> without calling ofToDataPath so process CWD stays intact.
    const std::filesystem::path exeDir = ofFilePath::getCurrentExeDirFS();
    if (!exeDir.empty()) {
        ec.clear();
        const std::filesystem::path dataCand = (exeDir / "data" / rel).lexically_normal();
        if (std::filesystem::is_regular_file(dataCand, ec) && !ec) {
            return bv::pathutil::pathToUtf8(dataCand);
        }
        ec.clear();
        const std::filesystem::path binCand = (exeDir / rel).lexically_normal();
        if (std::filesystem::is_regular_file(binCand, ec) && !ec) {
            return bv::pathutil::pathToUtf8(binCand);
        }
    }

    // Keep original string for cached clipId tokens (e.g. "wasdal_seg") or missing-file diagnostics.
    return raw;
}

std::string resolveCliOutputPath(const std::string& raw, const std::filesystem::path& launchCwd) {
    if (raw.empty()) return raw;
    std::filesystem::path rel;
    if (!bv::pathutil::makeFsPath(raw, rel)) return raw;
    if (rel.is_absolute()) {
        return bv::pathutil::pathToUtf8(rel.lexically_normal());
    }
    if (!launchCwd.empty()) {
        return bv::pathutil::pathToUtf8((launchCwd / rel).lexically_normal());
    }
    return raw;
}

bool parseIntArg(const char* flag, const char* s, int& out) {
    if (!s || !s[0]) {
        std::cerr << flag << ": expected integer argument, got empty string\n";
        return false;
    }
    const char* begin = s;
    const char* end   = s + std::strlen(s);
    int val = 0;
    const auto res = std::from_chars(begin, end, val);
    if (res.ec == std::errc::result_out_of_range) {
        std::cerr << flag << ": integer argument out of range: '" << s << "'\n";
        return false;
    }
    if (res.ec != std::errc() || res.ptr != end) {
        std::cerr << flag << ": invalid integer argument: '" << s << "'\n";
        return false;
    }
    out = val;
    return true;
}

bool parseNonNegativeIntArg(const char* flag, const std::string& s, int& out) {
    int val = 0;
    if (!parseIntArg(flag, s.c_str(), val)) return false;
    if (val < 0) {
        std::cerr << flag << ": expected non-negative integer argument, got '" << s << "'\n";
        return false;
    }
    out = val;
    return true;
}

bool rejectTrailingArgs(const std::vector<std::string>& args, std::size_t idx) {
    if (idx + 1u >= args.size()) return true;
    const std::string& extra = args[idx + 1u];
    if (!extra.empty() && extra[0] == '-') {
        std::cerr << "Unknown option: '" << extra << "' (run with --help for usage)\n";
    } else {
        std::cerr << "Unexpected argument: '" << extra << "' (run with --help for usage)\n";
    }
    return false;
}

// Stage 1 (no GL): sequentially analyse the clip and save results for UI replay.
int runAnalyze(const std::string& video, int start, int count, bool quiet, const std::string& output) {
    bv::PipelineConfig cfg;
    bv::Pipeline pipe;
    if (!pipe.init(cfg)) {
        std::cerr << "pipeline init failed\n";
        return 2;
    }
    if (!pipe.openVideo(video, true)) {
        std::cerr << "openVideo failed: " << video << "\n";
        return 3;
    }
    const int total = pipe.frameCount();
    if (start < 0) start = 0;
    if (start >= total) {
        std::cerr << "start frame " << start << " beyond " << total << "\n";
        return 4;
    }
    const int end = (count <= 0) ? total : std::min(total, start + count);
    const std::string outPath = output.empty()
        ? bv::Pipeline::resultsPathFor(bv::FrameCache::cacheDirFor(ofToDataPath(cfg.cacheRoot, true), video))
        : output;

    if (!pipe.startBackground(start, end)) {
        std::cerr << "startBackground failed\n";
        return 5;
    }
    int lastPct = -1;
    while (pipe.analysing()) {
        const int pct = static_cast<int>(pipe.progress() * 100.f);
        if (pct != lastPct) {
            if (!quiet) {
                std::cout << "\r  analysing " << pct << "% (" << pipe.analysedCount() << "/"
                          << (end - start) << ")" << std::flush;
            }
            lastPct = pct;
        }
        ofSleepMillis(200);
    }
    if (!quiet) std::cout << "\n";
    if (!pipe.hasResults() || !pipe.saveResults(outPath)) return 6;
    std::cout << "results -> " << outPath << "\n";
    return 0;
}

int runPipeline(const std::string& video, int start, int count) {
    bv::PipelineConfig cfg;
    bv::Pipeline pipe;
    if (!pipe.init(cfg)) {
        std::cerr << "pipeline init failed\n";
        return 2;
    }
    if (!pipe.openVideo(video, true)) {
        std::cerr << "openVideo failed: " << video << "\n";
        return 3;
    }
    const int total = pipe.frameCount();
    if (start < 0) start = 0;
    if (start >= total) {
        std::cerr << "start frame " << start << " beyond " << total << "\n";
        return 4;
    }
    int end = (count <= 0) ? total : std::min(total, start + count);

    const std::string outPath = ofToDataPath("pipeline_report.txt", true);
    std::filesystem::path outFs;
    std::ofstream f;
    if (bv::pathutil::makeFsPath(outPath, outFs)) f.open(outFs);
    else f.open(outPath);
    f << "BASKETVISION PIPELINE REPORT\n";
    f << "video      : " << video << "\n";
    f << "cache      : " << pipe.frameCount() << " frames, "
      << pipe.width() << "x" << pipe.height() << " @ " << pipe.fps() << " fps\n";
    f << "court      : " << pipe.spec().name << " "
      << pipe.spec().length << " x " << pipe.spec().width << " m\n";
    f << "range      : [" << start << ", " << end << ")\n\n";
    f << "  frame  dets  onCourt  A  B  calib  mode  score  shift  reason\n";

    int okFrames = 0, validFrames = 0, trustedFrames = 0, sumOn = 0, sumDets = 0;
    int maxOn = 0;
    float sumWidthA = 0.f, sumWidthB = 0.f;
    int metricFrames = 0;

    for (int i = start; i < end; ++i) {
        bv::FrameResult r;
        if (!pipe.analyseFrame(i, r)) continue;
        ++okFrames;
        sumDets += r.detections;
        sumOn += r.onCourt;
        maxOn = std::max(maxOn, r.onCourt);
        if (r.calib.valid) ++validFrames;
        if (r.calib.trusted) ++trustedFrames;
        if (r.metricsA.valid && r.metricsB.valid) {
            sumWidthA += r.metricsA.width;
            sumWidthB += r.metricsB.width;
            ++metricFrames;
        }
        f << "  " << i << "  " << r.detections << "  " << r.onCourt << "  "
          << r.teamA << "  " << r.teamB << "  "
          << (r.calib.valid ? "OK" : "--") << "  "
          << (r.calib.mode.empty() ? "-" : r.calib.mode) << "  "
          << r.calib.score << "  " << r.calib.motionShiftPx << "  "
          << r.calib.reason << "\n";
        if ((i - start) % 10 == 0) std::cout << "." << std::flush;
    }
    const int n = std::max(1, okFrames);
    f << "\nSUMMARY\n";
    f << "  frames analysed   : " << okFrames << "\n";
    f << "  calibration valid : " << validFrames << " / " << okFrames
      << "  (" << (100.0 * validFrames / n) << " %)\n";
    f << "  calibration trust : " << trustedFrames << " / " << okFrames
      << "  (" << (100.0 * trustedFrames / n) << " %)   [IoU >= 0.70]\n";
    f << "  mean detections   : " << (double)sumDets / n << "\n";
    f << "  mean on-court     : " << (double)sumOn / n << "\n";
    f << "  max on-court      : " << maxOn << "\n";
    if (metricFrames > 0) {
        f << "  mean width A/B    : " << sumWidthA / metricFrames << " / "
          << sumWidthB / metricFrames << " m  (over " << metricFrames << " frames)\n";
    }
    f.close();
    std::cout << "\nreport -> " << outPath << "\n";
    std::cout << "frames " << okFrames << ", calib valid " << validFrames
              << " (" << (100.0 * validFrames / n) << "%), mean on-court "
              << (double)sumOn / n << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    // Capture caller launch CWD before any openFrameworks ofToDataPath() call mutates process CWD.
    std::error_code cwdEc;
    const std::filesystem::path launchCwd = std::filesystem::current_path(cwdEc);
    const std::vector<std::string> args   = readUtf8Args(argc, argv);
    const std::size_t argCount            = args.size();

    AppOptions opts;
    opts.real = true;   // Default to real pipeline (live video + detection + calibration)
    bool explicitReal = false;
    bool runCard = false;
    bool hasCardVideo = false;
    bool hasCardFrame = false;
    bv::CardCliOptions cardOpt;
    for (std::size_t i = 1; i < argCount; ++i) {
        const std::string& a = args[i];
        if (a == "--shot") {
            opts.shot = true;
            if (!explicitReal) opts.real = false;
        } else if (a == "--camera-footprint") {
            opts.cameraFootprint = true;
        } else if (a == "--shotreal") {
            // Offscreen screenshot on real footage: --shotreal [video] [frame]
            opts.shot = true;
            opts.real = true;
            explicitReal = true;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--shotreal: expected video path or non-negative frame, got '"
                              << args[i + 1] << "'\n";
                    return 2;
                }
                opts.video = resolveCliInputPath(args[++i], launchCwd);
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--shotreal", args[++i], opts.shotFrame)) return 2;
            }
        } else if (a == "--shot-pane") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--shot-pane needs one of: controls, matchup, metrics, tuner\n";
                return 2;
            }
            const std::string pane = args[++i];
            opts.shotUseDeck = true;
            if (pane == "controls")      opts.shotPaneMode = 0;
            else if (pane == "matchup")  opts.shotPaneMode = 1;
            else if (pane == "metrics")  opts.shotPaneMode = 2;
            else if (pane == "tuner")    opts.shotPaneMode = 3;
            else {
                std::cerr << "--shot-pane: unknown pane '" << pane
                          << "' (expected controls|matchup|metrics|tuner)\n";
                return 2;
            }
        } else if (a == "--shot-chalk") {
            opts.shotChalk = true;
        } else if (a == "--shot-guard") {
            opts.shotGuard = true;
        } else if (a == "--shot-hull") {
            opts.shotHull = true;
        } else if (a == "--shot-out") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--shot-out needs an output PNG path\n";
                return 2;
            }
            opts.shotOutPath = resolveCliOutputPath(args[++i], launchCwd);
        } else if (a == "--card") {
            // Headless Tactical Report Card export: --card <video> <frame> [out.png] [--matchup [jA jB]] [--guard] [--demo-chalk] [--demo-whatif]
            runCard = true;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--card: expected video path, got '" << args[i + 1] << "'\n";
                    return 2;
                }
                cardOpt.video = resolveCliInputPath(args[++i], launchCwd);
                hasCardVideo = true;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--card", args[++i], cardOpt.frame)) return 2;
                hasCardFrame = true;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--card: unexpected negative argument '" << args[i + 1] << "'\n";
                    return 2;
                }
                cardOpt.outPath = resolveCliOutputPath(args[++i], launchCwd);
            }
        } else if (a == "--matchup") {
            cardOpt.matchup = true;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--matchup: jersey number must be non-negative, got '"
                              << args[i + 1] << "'\n";
                    return 2;
                }
                cardOpt.jerseyA = args[++i];
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--matchup: jersey number must be non-negative, got '"
                              << args[i + 1] << "'\n";
                    return 2;
                }
                cardOpt.jerseyB = args[++i];
            }
        } else if (a == "--guard") {
            cardOpt.guard = true;
        } else if (a == "--demo-chalk") {
            cardOpt.demoChalk = true;
        } else if (a == "--demo-whatif") {
            cardOpt.demoWhatIf = true;
        } else if (a == "--selftest") {
            opts.selftest = true;
            opts.real     = false;
        } else if (a == "--demo") {
            opts.real = false;   // Legacy synthetic demo UI
        } else if (a == "--real") {
            opts.real = true;
            explicitReal = true;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                opts.video = resolveCliInputPath(args[++i], launchCwd);
            }
        } else if (a == "--pipeline") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--pipeline needs a video path\n";
                return 2;
            }
            const std::string video = resolveCliInputPath(args[++i], launchCwd);
            int start = 0, count = 300;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--pipeline", args[++i], start)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--pipeline", args[++i], count)) return 2;
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            return runPipeline(video, start, count);
        } else if (a == "--analyze") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--analyze needs a video path\n";
                return 2;
            }
            const std::string video = resolveCliInputPath(args[++i], launchCwd);
            int start = 0, count = 0;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--analyze", args[++i], start)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--analyze", args[++i], count)) return 2;
            }
            std::string output;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--analyze: unexpected negative argument '" << args[i + 1] << "'\n";
                    return 2;
                }
                output = resolveCliOutputPath(args[++i], launchCwd);
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            return runAnalyze(video, start, count, false, output);
        } else if (a == "--replaylog") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--replaylog needs a video path and at least one frame index\n";
                return 2;
            }
            const std::string video = resolveCliInputPath(args[++i], launchCwd);
            bv::PipelineConfig cfg;
            if (i + 1 < argCount && args[i + 1] == "--entities") {
                ++i;
                if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                    std::cerr << "--entities needs an offline replay JSON path\n";
                    return 2;
                }
                cfg.wasdalReplayEntities = resolveCliInputPath(args[++i], launchCwd);
            }
            std::vector<int> replayFrames;
            while (i + 1 < argCount) {
                if (isFlagToken(args[i + 1])) {
                    std::cerr << "Unknown option: '" << args[i + 1] << "' (run with --help for usage)\n";
                    return 2;
                }
                int frameIdx = 0;
                if (!parseNonNegativeIntArg("--replaylog", args[++i], frameIdx)) return 2;
                replayFrames.push_back(frameIdx);
            }
            if (replayFrames.empty()) {
                std::cerr << "--replaylog needs a video path and at least one frame index\n";
                return 2;
            }
            bv::Pipeline pipe;
            bv::ReplayTeamCodes teams;
            if (!pipe.init(cfg) || !pipe.openVideo(video, false)) {
                std::cerr << "replaylog: could not load cached results for " << video << "\n";
                return 2;
            }
            const std::string cache = !pipe.cacheDir().empty()
                ? pipe.cacheDir()
                : bv::FrameCache::cacheDirFor(ofToDataPath(cfg.cacheRoot, true), video);
            if (!pipe.loadResults(bv::Pipeline::resultsPathFor(cache), &teams)) {
                std::cerr << "replaylog: could not load cached results for " << video << "\n";
                return 2;
            }
            const auto codeFor = [&](bv::Team tm) -> std::string {
                if (tm == bv::Team::A) return teams.a.empty() ? "A" : teams.a;
                if (tm == bv::Team::B) return teams.b.empty() ? "B" : teams.b;
                return "?";
            };
            for (const int frameIdx : replayFrames) {
                bv::FrameResult raw;
                if (!pipe.resultAt(frameIdx, raw)) continue;
                bv::FrameTracks scene;
                if (!pipe.replayTracksAt(frameIdx, scene)) scene = pipe.replayTracks(raw);
                std::string markers, jerseys, estimates, positions;
                int mapA = 0, mapB = 0;
                for (const bv::Track& player : scene.tracks) {
                    if (player.team == bv::Team::A) ++mapA;
                    if (player.team == bv::Team::B) ++mapB;
                    const std::string label = ofToString(player.id) + ":" + codeFor(player.team);
                    if (!markers.empty()) markers += ",";
                    markers += label;
                    if (!positions.empty()) positions += ";";
                    positions += label + ":" + ofToString(player.selectionId()) + ":" +
                                 ofToString(player.courtM.x, 3) + "," + ofToString(player.courtM.y, 3) +
                                 (player.visible ? ":seen" : ":gap");
                    if (!player.jerseyNumber.empty()) {
                        if (!jerseys.empty()) jerseys += ",";
                        jerseys += label + ":" + player.jerseyNumber;
                    }
                    if (player.replayEstimated) {
                        if (!estimates.empty()) estimates += ",";
                        estimates += label;
                    }
                }
                std::cout << "[notice ] ofApp: wrote headless (1600x900)"
                          << "  frame=" << frameIdx << "  onCourt=" << raw.onCourt
                          << "  A=" << raw.teamA << " B=" << raw.teamB
                          << "  calib=" << raw.calib.reason << "  displayed=" << scene.tracks.size()
                          << "  mapA=" << mapA << "  mapB=" << mapB
                          << "  estimated=" << (estimates.empty() ? "-" : estimates)
                          << "  markers=" << (markers.empty() ? "-" : markers)
                          << "  jerseys=" << (jerseys.empty() ? "-" : jerseys)
                          << "  positions=" << (positions.empty() ? "-" : positions) << "\n";
            }
            return 0;
        } else if (a == "--export-stats") {
            bv::StatsExportCliOptions seOpt;
            if (i + 1 < argCount) {
                const std::string& next = args[i + 1];
                if (next == "--all-cached") {
                    seOpt.allCached = true;
                    ++i;
                } else if (!isFlagToken(next)) {
                    seOpt.target = resolveCliInputPath(args[++i], launchCwd);
                    if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                        seOpt.outPath = resolveCliOutputPath(args[++i], launchCwd);
                    }
                }
            }
            if (!seOpt.allCached && seOpt.target.empty()) {
                std::cerr << "--export-stats needs <video_or_clipId> [out.json] or --all-cached\n";
                return 2;
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            return bv::runStatsExportCli(seOpt);
        } else if (a == "--test") {
            std::string section = "all";
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                section = args[++i];
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            std::vector<bv::ModuleTestLine> lines;
            std::string text;
            const bool ok = bv::runModuleTests(section, lines, text);
            const std::string out = ofToDataPath("module_tests.txt", true);
            std::filesystem::path outFs;
            std::ofstream f;
            if (bv::pathutil::makeFsPath(out, outFs)) f.open(outFs);
            else f.open(out);
            if (f) f << text;
            std::cout << "report -> " << out << "\n";
            return ok ? 0 : 7;
        } else if (a == "--calibpng") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--calibpng needs an image path\n";
                return 2;
            }
            bv::ProbeOptions po;
            po.video    = resolveCliInputPath(args[++i], launchCwd);
            po.calibPng = true;
            if (!rejectTrailingArgs(args, i)) return 2;
            return bv::runProbe(po);
        } else if (a == "--ablate") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--ablate needs a video path\n";
                return 2;
            }
            bv::AblationOptions ao;
            ao.video = resolveCliInputPath(args[++i], launchCwd);
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--ablate", args[++i], ao.start)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--ablate", args[++i], ao.count)) return 2;
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            return bv::runAblation(ao);
        } else if (a == "--probe") {
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << "--probe needs a video path\n";
                return 2;
            }
            bv::ProbeOptions po;
            po.video = resolveCliInputPath(args[++i], launchCwd);
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--probe", args[++i], po.start)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--probe", args[++i], po.count)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg("--probe", args[++i], po.every)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << "--probe: unexpected negative argument '" << args[i + 1] << "'\n";
                    return 2;
                }
                po.prefix = args[++i];
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            return bv::runProbe(po);
        } else if (a == "--calibdbg" || a == "--patch") {
            const bool patchOnly = (a == "--patch");
            if (i + 1 >= argCount || isFlagToken(args[i + 1])) {
                std::cerr << a << " needs a video path\n";
                return 2;
            }
            bv::ProbeOptions po;
            po.video     = resolveCliInputPath(args[++i], launchCwd);
            po.calibDbg  = !patchOnly;
            po.teamPatch = patchOnly;
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (!parseNonNegativeIntArg(a.c_str(), args[++i], po.start)) return 2;
            }
            if (i + 1 < argCount && !isFlagToken(args[i + 1])) {
                if (looksLikeNegativeNumber(args[i + 1])) {
                    std::cerr << a << ": unexpected negative argument '" << args[i + 1] << "'\n";
                    return 2;
                }
                po.prefix = args[++i];
            }
            if (!rejectTrailingArgs(args, i)) return 2;
            return bv::runProbe(po);
        } else if (a == "--help" || a == "-h") {
            std::cout << "MiniProject\n"
                      << "  (no args)                    live window (real pipeline)\n"
                      << "  --real [video]               live window with REAL pipeline\n"
                      << "  --demo                       live window with synthetic data\n"
                      << "  --shot                       offscreen screenshots\n"
                      << "  --shotreal [video] [frame]   offscreen screenshot on cached real footage\n"
                      << "  --card <video> <frame> [out] [--matchup [jA jB]] [--guard] [--demo-chalk] [--demo-whatif]\n"
                      << "                               export 1600x900 PNG tactical report card\n"
                      << "  --selftest                   UI self-tests\n"
                      << "  --test [section]             module self-tests (all|metrics|tracker|detector|calib|replay|tactical|stats|ux|framecache)\n"
                      << "  --export-stats <clip|video> [out.json] | --all-cached\n"
                      << "                               export single-source-of-truth stats_index.json (no GL)\n"
                      << "  --pipeline <video> [s] [n]   real pipeline report, no GL\n"
                      << "  --analyze <video> [s] [n] [output]  Stage 1: analyse + save tracks.json\n"
                      << "  --probe    <video> [s] [n] [every] [prefix]\n"
                      << "                               calibration overlay PNGs + per-track CSV\n"
                      << "  --calibdbg <video> [frame] [prefix]\n"
                      << "                               one-frame calibration debug overlay\n"
                      << "  --calibpng <image>           single-image calibration benchmark\n"
                      << "  --patch    <video> [frame] [prefix]\n"
                      << "                               one-frame team-colour patch montage\n";
            return 0;
        } else {
            if (!a.empty() && a[0] == '-') {
                std::cerr << "Unknown option: '" << a << "' (run with --help for usage)\n";
            } else {
                std::cerr << "Unexpected argument: '" << a << "' (run with --help for usage)\n";
            }
            return 2;
        }
    }

    if (runCard) {
        if (!hasCardVideo && !opts.video.empty()) cardOpt.video = opts.video;
        if (!hasCardFrame && opts.shotFrame >= 0) cardOpt.frame = opts.shotFrame;
        return bv::runTacticalCardCli(cardOpt);
    }

#ifdef _WIN32
    // In non-interactive Windows sandboxes, delay-loaded user32.dll fails DllMain initialization;
    // probe cleanly before GLFW logs errors or leaves an uninitialized window handle.
    bool canLoadWin32Gui = true;
    if (HMODULE hUser32 = ::LoadLibraryExW(L"user32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        ::FreeLibrary(hUser32);
    } else {
        canLoadWin32Gui = false;
    }
    if (!canLoadWin32Gui) {
        if (opts.selftest) {
            return bv::ui::UiSelfTest::runHeadless();
        }
        std::cerr << "OpenGL window unavailable: Win32 user32.dll failed to initialize in headless session\n";
        return 1;
    }
#endif

    ofGLFWWindowSettings settings;
    settings.setSize(1600, 900);
    settings.windowMode = OF_WINDOW;
    settings.numSamples = 4;
    if (opts.shot || opts.selftest) {
        settings.visible   = false;   // Keep window hidden for offscreen/test modes
        settings.decorated = false;
    }

    auto window = ofCreateWindow(settings);
    auto glfwWin = std::dynamic_pointer_cast<ofAppGLFWWindow>(window);
    if (!window || (glfwWin && glfwWin->getGLFWWindow() == nullptr)) {
        if (opts.selftest) {
            return bv::ui::UiSelfTest::runHeadless();
        }
        std::cerr << "OpenGL window creation failed\n";
        return 1;
    }
    ofRunApp(window, std::make_shared<ofApp>(opts));
    return ofRunMainLoop();
}
