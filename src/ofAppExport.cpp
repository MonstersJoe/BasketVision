#include "ofApp.h"

#include "core/PathUtil.h"
#include "ui/Theme.h"
#include "ui/UiSelfTest.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>

using bv::Team;
using bv::ui::Scenario;

namespace {

constexpr float  kShotW    = 1600.f;
constexpr float  kShotH    = 900.f;
// 00:42:13 @ 60 fps -- matches the example timecode in UI_SPEC section 3 top bar
constexpr double kShotTime = 42.0 + 13.0 / 60.0;

std::string dataPath(const std::string& name) {
    return ofToDataPath(name, true);
}

std::string stemOfPath(const std::string& p) {
    const std::size_t slash = p.find_last_of("/\\");
    const std::string name  = (slash == std::string::npos) ? p : p.substr(slash + 1);
    const std::size_t dot   = name.find_last_of('.');
    return (dot == std::string::npos) ? name : name.substr(0, dot);
}

bool ensureShotFbo(ofFbo& fbo, bool logAlloc) {
    if (fbo.isAllocated()) return true;
    ofFbo::Settings s;
    s.width          = static_cast<int>(kShotW);
    s.height         = static_cast<int>(kShotH);
    s.internalformat = GL_RGBA;
    s.numSamples     = 4;
    s.useDepth       = false;
    s.useStencil     = false;
    fbo.allocate(s);
    if (!fbo.isAllocated()) {
        s.numSamples = 0;
        fbo.allocate(s);
    }
    if (!fbo.isAllocated()) {
        ofLogError("ofApp") << "failed to allocate offscreen FBO " << kShotW << "x" << kShotH;
        return false;
    }
    if (logAlloc) {
        ofLogNotice("ofApp") << "fbo allocated " << kShotW << "x" << kShotH
                             << " samples=" << s.numSamples;
    }
    return true;
}

} // namespace

std::string ofApp::nextInteractiveExportPath() const {
    const std::string stem = real_ ? stemOfPath(realPath_) : std::string("demo");
    std::string base = "exports/card_" + stem + "_f" + std::to_string(playhead_);
    if (!whatIf_.empty()) base += "_whatif";
    if (chalkboard_.countAtFrame(real_ ? playhead_ : -1) > 0) base += "_chalk";
    if (paneMode_ == bv::ui::BottomPaneMode::Matchup) base += "_matchup";
    if (showMatchups_) base += "_guard";
    if (!tunerParams_.isDefault()) base += "_tuned";

    auto pathExists = [](const std::string& utf8Path) -> bool {
        std::filesystem::path fsPath;
        if (!bv::pathutil::makeFsPath(utf8Path, fsPath)) return false;
        std::error_code ec;
        return std::filesystem::exists(fsPath, ec) && !ec;
    };

    const std::string first = dataPath(base + ".png");
    if (!pathExists(first)) return first;
    for (int idx = 2; idx <= 999; ++idx) {
        const std::string candidate = dataPath(base + "_" + std::to_string(idx) + ".png");
        if (!pathExists(candidate)) return candidate;
    }
    return dataPath(base + "_999.png");
}

// Offscreen PNG tactical report card export (live 'R' shortcut & ControlDeck SAVE PNG).
// Coordinates: renders full 1600x900 design canvas into `shotFbo_` and writes RGB/RGBA PNG.
bool ofApp::exportTacticalCard(const std::string& customPath) {
    if (!ensureShotFbo(shotFbo_, false)) return false;

    const std::string savedToast = shell_.statusToast;
    shell_.statusToast.clear(); // Keep transient toast out of the exported PNG card
    syncPanelState();

    shotFbo_.begin();
    ofClear(bv::ui::pal().ink);
    drawUi(kShotW, kShotH);
    shotFbo_.end();

    shell_.statusToast = savedToast;

    shotFbo_.readToPixels(shotPixels_);
    std::string outPath;
    if (!customPath.empty()) {
        outPath = (customPath.find(":/") != std::string::npos || customPath.find(":\\") != std::string::npos)
                      ? customPath
                      : dataPath(customPath);
    } else {
        ofDirectory::createDirectory(dataPath("exports"), true, true);
        outPath = nextInteractiveExportPath();
    }
    // Ensure parent directory exists for custom relative paths such as "exports/card_foo.png"
    const std::size_t slash = outPath.find_last_of("/\\");
    if (slash != std::string::npos) {
        ofDirectory::createDirectory(outPath.substr(0, slash), true, true);
    }

    const bool ok = ofSaveImage(shotPixels_, outPath);
    ofLogNotice("ofApp") << (ok ? "exported tactical card -> " : "FAILED to export tactical card -> ")
                         << outPath << " (" << shotPixels_.getWidth() << "x" << shotPixels_.getHeight()
                         << ") frame=" << playhead_
                         << " segments=" << shell_.segments.size()
                         << " matchups=" << matchups_.size()
                         << " strokes=" << chalkboard_.countAtFrame(playhead_)
                         << " whatIf=" << whatIf_.size();
    return ok;
}

void ofApp::renderShotSet() {
    if (shotSaved_) return;
    if (!ensureShotFbo(shotFbo_, true)) {
        shotSaved_ = true;
        ofExit(1);
        return;
    }

    if (opts_.real) {
        if (!real_ || !pipe_) {
            ofLogError("ofApp") << "--shotreal: real pipeline failed to initialize for '" << realPath_ << "'";
            shotSaved_ = true;
            ofExit(1);
            return;
        }
        // Real-footage screenshot (for report Fig.3 / Fig.7): Stage 1 results must already be cached
        renderShotReal("ui_shot_real.png", opts_.shotFrame >= 0 ? opts_.shotFrame : 1098);
        shotSaved_ = true;
        return;
    }

    renderShot("ui_shot_normal.png", Scenario::Normal);
    renderShot("ui_shot_occluded.png", Scenario::Occluded);
    renderShot("ui_shot_invalid.png", Scenario::Invalid);

    shotSaved_ = true;
    ofLogNotice("ofApp") << "shot set written to bin/data/";
    ofExit();
}

// Offscreen screenshot on real footage: reads Stage 1 results without running inference
void ofApp::renderShotReal(const std::string& file, int frame) {
    if (!real_ || !pipe_ || realCount_ <= 0) {
        ofLogError("ofApp") << "renderShotReal: real pipeline is not initialized";
        ofExit(1);
        return;
    }
    playhead_ = std::max(0, std::min(frame, realCount_ - 1));
    shell_.playing = false;
    if (opts_.shotUseDeck) {
        paneMode_ = static_cast<bv::ui::BottomPaneMode>(opts_.shotPaneMode);
    }
    if (opts_.shotGuard) {
        showMatchups_ = true;
    }
    if (opts_.shotHull) {
        showAreaHull_ = true;
    }

    showRealFrame(true);
    if (!haveResult_) {
        ofLogError("ofApp") << "--shotreal: missing Stage 1 analysis for frame " << playhead_
                            << " (run --analyze first or verify tracks.json)";
        ofExit(1);
        return;
    }

    if (opts_.shotChalk) {
        chalkboard_.clearAll();
        int lo = std::max(0, playhead_ - 90);
        int hi = std::min(realCount_ - 1, playhead_ + 90);
        Team segOffense = Team::Unknown;
        if (shell_.activeSegment >= 0 &&
            shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
            const auto& seg = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)];
            lo = seg.startFrame;
            hi = seg.endFrame;
            if (seg.kind != bv::SegmentKind::DeadBall) {
                segOffense = seg.offenseTeam;
            }
        }
        auto findDemoSnap = [&](const glm::vec2& pt, float maxDistM, int excludeSid = -1) -> int {
            if (segOffense != Team::Unknown) {
                int   bestOff  = -1;
                float bestDist = maxDistM;
                for (const bv::Track& tr : frame_.tracks) {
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
            return bv::ui::Chalkboard::findSnapPlayer(frame_, pt, maxDistM, excludeSid);
        };
        const glm::vec2 passStartM{25.4f, 1.5f};
        const glm::vec2 runStartM{20.6f, 4.9f};
        const int runAnchorId  = findDemoSnap(runStartM, 3.0f);
        const int passAnchorId = findDemoSnap(passStartM, 3.0f, runAnchorId);
        auto trackTeamOf = [&](int sid) -> Team {
            if (sid < 0) return Team::Unknown;
            for (const bv::Track& tr : frame_.tracks) {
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
        chalkboard_.addStroke({bv::ui::ChalkTool::PassArrow,  passStartM,     {20.6f, 4.9f},  lo, hi, Team::Unknown, passAnchorId, passEndId});
        chalkboard_.addStroke({bv::ui::ChalkTool::RunArrow,   runStartM,      {25.2f, 6.8f},  lo, hi, Team::Unknown, runAnchorId,  -1});
        chalkboard_.addStroke({bv::ui::ChalkTool::ZoneCircle, {25.2f, 6.8f},  {26.55f, 6.8f}, lo, hi, Team::Unknown, -1,           -1});
        chalkboard_.addStroke({bv::ui::ChalkTool::ScreenBar,  {20.0f, 10.6f}, {21.5f, 8.8f},  lo, hi, Team::Unknown, -1,           -1});
        chalkboard_.setTool(bv::ui::ChalkTool::RunArrow);
    }

    bv::ui::SidePanel::build(panel_, metricsA_, metricsB_, activeIsA_);
    panel_.hoveredRow = -1;
    panel_.lockedRow  = -1;

    if (!shotFbo_.isAllocated()) {
        ofLogError("ofApp") << "renderShotReal: shotFbo_ is not allocated";
        ofExit(1);
        return;
    }
    shotFbo_.begin();
    ofClear(bv::ui::pal().ink);
    drawUi(kShotW, kShotH);
    shotFbo_.end();

    shotFbo_.readToPixels(shotPixels_);
    const std::string out = opts_.shotOutPath.empty() ? dataPath(file) : opts_.shotOutPath;
    bool ok = false;
    if (!opts_.shotOutPath.empty()) {
        std::filesystem::path fsOut;
        if (bv::pathutil::makeFsPath(out, fsOut)) {
            std::error_code ec;
            if (fsOut.has_parent_path()) {
                std::filesystem::create_directories(fsOut.parent_path(), ec);
            }
            ofBuffer pngBuf;
            if (ofSaveImage(shotPixels_, pngBuf, OF_IMAGE_FORMAT_PNG)) {
                std::ofstream ofs(fsOut, std::ios::binary | std::ios::trunc);
                ofs.write(pngBuf.getData(), static_cast<std::streamsize>(pngBuf.size()));
                ok = ofs.good();
            }
        }
    } else {
        ok = ofSaveImage(shotPixels_, out);
    }
    std::string markers, estimates, jerseys;
    for (const bv::Track& player : frame_.tracks) {
        const auto label = ofToString(player.id) + ":" + bv::ui::teamCode(player.team, shell_.teamBranding);
        if (!markers.empty()) markers += ",";
        markers += label;
        if (!player.jerseyNumber.empty()) {
            if (!jerseys.empty()) jerseys += ",";
            jerseys += label + ":" + player.jerseyNumber;
        }
        if (!player.replayEstimated) continue;
        if (!estimates.empty()) estimates += ",";
        estimates += label;
    }
    ofLogNotice("ofApp") << (ok ? "wrote " : "FAILED to write ") << out << " ("
                         << shotPixels_.getWidth() << "x" << shotPixels_.getHeight() << ")"
                         << "  frame=" << playhead_ << "  onCourt=" << result_.onCourt
                         << "  A=" << result_.teamA << " B=" << result_.teamB
                         << "  calib=" << result_.calib.reason << "  displayed=" << frame_.tracks.size()
                         << "  mapA=" << shell_.scoreA << "  mapB=" << shell_.scoreB
                         << "  estimated=" << (estimates.empty() ? "-" : estimates)
                         << "  markers=" << (markers.empty() ? "-" : markers)
                         << "  jerseys=" << (jerseys.empty() ? "-" : jerseys)
                         << "  ball=" << (frame_.ball ? ofToString(frame_.ball->courtM.x, 3) + "," +
                             ofToString(frame_.ball->courtM.y, 3) + (frame_.ball->interpolated ? ",gap" : ",seen") : "-");
    ofExit(ok ? 0 : 1);
}

void ofApp::renderShot(const std::string& file, Scenario sc) {
    scenario_ = sc;

    scene_.resetAccumulators();
    minimap_.clearTrails();

    const double fps = static_cast<double>(scene_.fps());
    const int    n   = static_cast<int>(std::lround(fps * 3.0)) + 1;   // ~3s
    for (int k = 0; k < n - 1; ++k) {
        const double t = kShotTime - (static_cast<double>(n - 1 - k)) / fps;
        const bv::FrameTracks f = scene_.frameAt(t, sc);
        metricsA_ = scene_.teamMetrics(f, Team::A);
        metricsB_ = scene_.teamMetrics(f, Team::B);
        if ((k % 4) == 0 || k == n - 2) minimap_.ingest(f, t);
    }

    timeSec_ = kShotTime;
    frame_   = scene_.frameAt(timeSec_, sc);
    minimap_.ingest(frame_, timeSec_);
    metricsA_ = scene_.teamMetrics(frame_, Team::A);
    metricsB_ = scene_.teamMetrics(frame_, Team::B);

    shell_.timeSec = timeSec_;
    shell_.playing = false;

    bv::ui::SidePanel::build(panel_, metricsA_, metricsB_, activeIsA_);
    panel_.hoveredRow = -1;
    panel_.lockedRow  = -1;
    selectedTrack_    = -1;
    hoveredTrack_     = -1;

    if (sc == Scenario::Normal) {
        selectedTrack_ = 102;               // Team A #3: white selection ring
        panel_.hoveredRow = 2;              // AREA row: 100% bar, highlighted text, expanded markers
        panel_.rows[2].hovered = true;
    } else if (sc == Scenario::Occluded) {
        selectedTrack_ = 201;               // Team B #2
    }

    if (!shotFbo_.isAllocated()) {
        ofLogError("ofApp") << "renderShot: shotFbo_ is not allocated";
        return;
    }
    shotFbo_.begin();
    ofClear(bv::ui::pal().ink);
    drawUi(kShotW, kShotH);
    shotFbo_.end();

    shotFbo_.readToPixels(shotPixels_);
    const std::string out = dataPath(file);
    const bool        ok  = ofSaveImage(shotPixels_, out);
    ofLogNotice("ofApp") << (ok ? "wrote " : "FAILED to write ") << out << " (" << shotPixels_.getWidth() << "x"
                         << shotPixels_.getHeight() << ")";

    // Diagnostics: key frame state (for inclusion in report)
    ofLogNotice("ofApp") << "  state=" << bv::ui::scenarioName(sc) << " A.valid=" << metricsA_.valid
                         << " (n=" << metricsA_.validCount << ") B.valid=" << metricsB_.valid
                         << " (n=" << metricsB_.validCount << ") widthA=" << metricsA_.width
                         << " widthB=" << metricsB_.width;
}

void ofApp::runSelfTest() {
    const auto results = bv::ui::UiSelfTest::run(scene_, minimap_);
    const std::string report =
        bv::ui::UiSelfTest::format(results, ofGetTimestampString("%Y-%m-%d %H:%M:%S"));

    std::ofstream f(dataPath("ui_selftest.txt"));
    if (f) f << report;

    std::cout << "\n" << report << std::endl;

    int passed = 0;
    for (const auto& r : results) {
        if (r.pass) ++passed;
    }
    ofLogNotice("ofApp") << "selftest " << passed << "/" << results.size()
                         << " -> bin/data/ui_selftest.txt";
    ofExit((!results.empty() && passed == static_cast<int>(results.size())) ? 0 : 1);
}
