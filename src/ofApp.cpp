#include "ofApp.h"

#include "ui/DrawUtil.h"
#include "ui/Theme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

using bv::ui::Scenario;
using bv::Team;

namespace {

constexpr float kShotW = 1600.f;
constexpr float kShotH = 900.f;

std::string dataPath(const std::string& name) {
    return ofToDataPath(name, true);
}

std::string fileNameOf(const std::string& p) {
    const std::size_t k = p.find_last_of("/\\");
    return (k == std::string::npos) ? p : p.substr(k + 1);
}

std::string formatClipMenuBadge(const bv::CachedClipEntry& c) {
    const int totalSec = (c.fps > 0.f && c.frameCount > 0)
                             ? static_cast<int>(std::lround(static_cast<double>(c.frameCount) /
                                                            static_cast<double>(c.fps)))
                             : 0;
    const int hrs  = totalSec / 3600;
    const int mins = (totalSec % 3600) / 60;
    const int secs = totalSec % 60;
    char buf[32];
    if (hrs > 0) {
        std::snprintf(buf, sizeof(buf), "%d:%02d:%02d", hrs, mins, secs);
    } else {
        std::snprintf(buf, sizeof(buf), "%02d:%02d", mins, secs);
    }
    const char* tag = (c.isBinary && totalSec >= 180)
                          ? "FULL"
                          : ((c.clipId == "wasdal_seg" || !c.isBinary) ? "DEMO" : "CLIP");
    return std::string(buf) + " " + std::string(bv::ui::kMiddle) + " " + tag;
}

// Counts the roster markers displayed with a team on the tactical board.
int trackedCount(const bv::FrameTracks& f, bv::Team t) {
    int n = 0;
    for (const bv::Track& tr : f.tracks) {
        if (tr.team == t && (tr.replayEstimated || tr.lostSec <= bv::ui::MinimapView::kLostRadiusSec)) ++n;
    }
    return n;
}

std::string chalkToolToString(bv::ui::ChalkTool t) {
    switch (t) {
        case bv::ui::ChalkTool::RunArrow:   return "RunArrow";
        case bv::ui::ChalkTool::PassArrow:  return "PassArrow";
        case bv::ui::ChalkTool::ScreenBar:  return "ScreenBar";
        case bv::ui::ChalkTool::ZoneCircle: return "ZoneCircle";
        case bv::ui::ChalkTool::Off:
        default:                            return {};
    }
}

bool parseChalkTool(const std::string& s, bv::ui::ChalkTool& out) {
    if (s == "RunArrow")   { out = bv::ui::ChalkTool::RunArrow;   return true; }
    if (s == "PassArrow")  { out = bv::ui::ChalkTool::PassArrow;  return true; }
    if (s == "ScreenBar")  { out = bv::ui::ChalkTool::ScreenBar;  return true; }
    if (s == "ZoneCircle") { out = bv::ui::ChalkTool::ZoneCircle; return true; }
    return false;
}

std::string teamToColorCode(bv::Team t) {
    if (t == bv::Team::A) return "A";
    if (t == bv::Team::B) return "B";
    return "UNK";
}

bv::Team parseColorTeam(const std::string& s) {
    if (s == "A") return bv::Team::A;
    if (s == "B") return bv::Team::B;
    return bv::Team::Unknown;
}

std::string formatBookmarkClock(double sec) {
    const int total = std::max(0, static_cast<int>(std::floor(std::isfinite(sec) ? sec : 0.0)));
    const int hrs   = total / 3600;
    const int mins  = (total % 3600) / 60;
    const int secs  = total % 60;
    char buf[32];
    if (hrs > 0) std::snprintf(buf, sizeof(buf), "%d:%02d:%02d", hrs, mins, secs);
    else         std::snprintf(buf, sizeof(buf), "%02d:%02d", mins, secs);
    return std::string(buf);
}

std::string formatActiveSegCode(const bv::ui::ShellState& shell, int playhead) {
    if (shell.activeSegment >= 0 &&
        shell.activeSegment < static_cast<int>(shell.segments.size())) {
        const auto& seg = shell.segments[static_cast<std::size_t>(shell.activeSegment)];
        if (seg.possessionId > 0) {
            return (seg.possessionId < 10 ? "P0" : "P") + std::to_string(seg.possessionId);
        }
        const int no = shell.activeSegment + 1;
        return (no < 10 ? "S0" : "S") + std::to_string(no);
    }
    return "F" + std::to_string(std::max(0, playhead));
}

} // namespace

ofApp::ofApp(const AppOptions& opts) : opts_(opts) {
    showCameraFootprint_ = opts.cameraFootprint;
    mode_ = opts.shot ? Mode::Shot : (opts.selftest ? Mode::SelfTest : Mode::Ui);
    if (opts.shot || opts.selftest) real_ = false;   // Offscreen modes always use synthetic data
}

ofApp::~ofApp() {
    if (mode_ == Mode::Ui) {
        if (annotationsDirty_) saveAnnotationsNow();
        saveUserPrefsNow();
    }
    agentBridge_.shutdown();
    stopPrefetch();
}

void ofApp::setup() {
    ofSetWindowTitle("BasketVision - NBA formation analysis");
    ofSetEscapeQuitsApp(false); // 6-stage Esc ladder & double-Esc exit guard handle OF_KEY_ESC
    ofSetFrameRate(60);
    ofSetVerticalSync(true);
    ofEnableAlphaBlending();
    ofSetCircleResolution(72);
    ofBackground(bv::ui::pal().ink);

    // Font textures require an active GL context -- setup() is the earliest safe point
    bv::ui::fonts().load();

    shell_.initRounds();
    shell_.timeSec = timeSec_;
    shell_.playing = (mode_ == Mode::Ui);   // Auto-play in live UI mode; freeze in offscreen modes

    if (mode_ == Mode::Ui) {
        cacheRootPath_ = dataPath("cache");
        if (opts_.real && opts_.video.empty()) {
            loadAndApplyStartupPrefs();
        }
    }

    real_ = false;
    if (opts_.real && mode_ != Mode::SelfTest) {
        setupReal();
        if (mode_ == Mode::Shot && !real_) {
            ofLogError("ofApp") << "--shotreal failed: could not open real footage '" << realPath_ << "'";
            shotSaved_ = true;
            ofExit(1);
            return;
        }
    }
    if (!real_) {
        // Court specification (true scale in metres) -> synthetic scene & tactical board polylines
        const std::string spec = dataPath("courts/fiba.json");
        if (!scene_.setup(spec)) {
            ofLogError("ofApp") << "synthetic scene setup failed (court spec: " << spec << ")";
        }
        minimap_.setup(scene_.spec(), scene_.attacksPositiveX());
        demoDirty_ = true;
        refreshFrame();
        tactical_ = std::make_unique<bv::TacticalAnalyzer>(scene_.spec());
    }

    if (mode_ == Mode::Shot) {
        ofLogNotice("ofApp") << "SHOT mode: offscreen " << kShotW << "x" << kShotH << " -> bin/data/ui_shot_*.png";
    } else if (mode_ == Mode::SelfTest) {
        ofLogNotice("ofApp") << "SELFTEST mode";
    } else {
        agentBridge_.init();
        publishAgentState(true);
    }
}

void ofApp::refreshFrame() {
    frame_        = scene_.frameAt(timeSec_, scenario_);
    metricsA_     = scene_.teamMetrics(frame_, Team::A);
    metricsB_     = scene_.teamMetrics(frame_, Team::B);
    baseFrame_    = frame_;
    smoothedBase_ = frame_;
    baseMetricsA_ = metricsA_;
    baseMetricsB_ = metricsB_;
    minimap_.ingest(frame_, timeSec_);
    shell_.timeSec        = timeSec_;
    lastDemoTimeSec_      = timeSec_;
    lastDemoScenario_     = scenario_;
    lastPanelDemoTimeSec_ = -1.0;
    demoDirty_            = false;
}

// Real pipeline mode: --real [video]
//
// Stage 1 (analysis) runs on a background thread and can be cached to disk;
// Stage 2 (replay) reads results without running inference -- implementing the
// two-stage separation from ARCHITECTURE sec. 6 in the UI.
void ofApp::setupReal() {
    stopPrefetch();
    resetTrailBackfill();
    clearWhatIf();
    chalkboard_.clearAll();
    minimap_.clearTrails();
    rosterLookup_.clear();
    shell_.rosterNamesA.clear();
    shell_.rosterNamesB.clear();
    bookmarks_.clear();
    shell_.bookmarkFrames.clear();
    annotationsDirty_    = false;
    selectedTrack_       = -1;
    secondaryTrack_      = -1;
    hoveredTrack_        = -1;
    rangeStart_          = -1;
    rangeEnd_            = -1;
    shell_.rangeStartFrame = -1;
    shell_.rangeEndFrame   = -1;
    lastPixelFrame_        = -1;
    lastVideoSourceFrame_  = -1;
    lastAnalysedCount_     = -1;
    segmentsBuiltFor_      = -1;
    lastPanelFrame_        = -1;
    videoOverlayResult_         = {};
    videoOverlayFrame_          = {};
    shell_.clipMenuOpen         = false;
    shell_.hoveredClipMenuIndex = -1;
    shell_.videoZoom            = 1.0f;
    shell_.videoPanNorm         = {0.f, 0.f};
    shell_.videoZoomResetHovered = false;
    if (dragKind_ == DragKind::PanVideo) {
        dragKind_ = DragKind::None;
    }
    videoPanDragging_        = false;
    videoPanButton_          = -1;
    lastVideoEmptyClickTime_ = -10.0;

    realPath_ = opts_.video.empty()
        ? bv::Pipeline::resolveDefaultStartupVideo(dataPath("cache"))
        : opts_.video;
    pipe_.reset(new bv::Pipeline());
    const bv::PipelineConfig config;
    if (!pipe_->init(config)) {
        ofLogError("ofApp") << "pipeline init failed";
        pipe_.reset();
        real_ = false;
        return;
    }
    if (!pipe_->openVideo(realPath_, true)) {
        ofLogError("ofApp") << "openVideo failed: " << realPath_;
        pipe_.reset();
        real_ = false;
        return;
    }
    realCount_ = pipe_->frameCount();
    playhead_  = 0;
    real_      = true;
    realFps_   = std::max(1.f, pipe_->fps());

    // Switch tactical board and analyzer to clip's court specification (NBA/FIBA)
    minimap_.setup(pipe_->spec(), true, config.replayMotion);
    fallbackMetrics_ = std::make_unique<bv::MetricEngine>(pipe_->spec());
    tactical_        = std::make_unique<bv::TacticalAnalyzer>(pipe_->spec());

    // Stage 1 results: load from cache if present, otherwise analyse in background
    const std::string resolvedCache = pipe_->cacheDir();
    const std::string cacheDir = !resolvedCache.empty()
        ? resolvedCache
        : bv::FrameCache::cacheDirFor(dataPath("cache"), realPath_);
    const std::string resPath = bv::Pipeline::resultsPathFor(cacheDir);
    bv::ReplayTeamCodes teams;
    if (pipe_->loadResults(resPath, &teams)) {
        ofLogNotice("ofApp") << "REAL mode: loaded cached analysis " << resPath;
        if (mode_ == Mode::Ui) pipe_->startReplayWarmup();
    } else if (mode_ == Mode::Shot) {
        teams = pipe_->sourceTeamCodes();
        ofLogError("ofApp") << "--shotreal: cached Stage 1 analysis not found: " << resPath;
    } else {
        teams = pipe_->sourceTeamCodes();
        ofLogNotice("ofApp") << "REAL mode: starting background analysis of " << realCount_
                             << " frames -> " << resPath;
        pipe_->startBackground(0, realCount_, resPath);
    }
    minimap_.setAttacksPositiveX(metricFlagForFrame(playhead_));

    const bv::MatchMetadata& mm = pipe_->matchMetadata();
    shell_.fileName     = !mm.title.empty() ? mm.title : fileNameOf(realPath_);
    shell_.fps          = realFps_;
    shell_.durationSec  = static_cast<double>(realCount_) / static_cast<double>(realFps_);
    shell_.viewStartSec = 0.0;
    shell_.viewEndSec   = shell_.durationSec;
    shell_.activeQuarter = -1;
    shell_.skipCutaways = pipe_->isBinaryFullGame();
    shell_.quarters.clear();
    for (const bv::MatchQuarter& q : mm.quarters) {
        bv::ui::TimelineQuarter tq;
        tq.name     = q.name;
        tq.startSec = static_cast<double>(std::max(0, q.startFrame)) / static_cast<double>(realFps_);
        tq.endSec   = static_cast<double>(std::max(q.startFrame, q.endFrame)) / static_cast<double>(realFps_);
        tq.analyzed = (q.startFrame < realCount_);
        shell_.quarters.push_back(std::move(tq));
    }
    shell_.playing      = true;
    shell_.realClip     = true;
    shell_.currentFrame = playhead_;
    shell_.totalFrames  = realCount_;
    shell_.playbackRate = playbackRate_;
    for (int i = 0; i < 12; ++i) {
        auto& r = shell_.rounds[static_cast<std::size_t>(i)];
        r.startSec = shell_.durationSec * (static_cast<double>(i) / 12.0);
        r.endSec   = shell_.durationSec * (static_cast<double>(i + 1) / 12.0);
        r.possession = 'A';
    }
    shell_.roundTotal = 12;

    shell_.setTeams(teams.a, teams.b, mm.teamAColorHex, mm.teamBColorHex);
    {
        const std::string rosterTeamA = !teams.a.empty() ? teams.a : mm.teamA;
        const std::string rosterTeamB = !teams.b.empty() ? teams.b : mm.teamB;
        const std::string cid         = activeClipId();
        const std::string dateHint    = cid + " " + mm.title + " " + realPath_;
        rosterLookup_.load(dataPath("cache"), rosterTeamA, rosterTeamB, dateHint);
        shell_.rosterNamesA = rosterLookup_.buildNameMap(Team::A);
        shell_.rosterNamesB = rosterLookup_.buildNameMap(Team::B);
    }
    rebuildSegments();
    // For full-game binary clips, start directly on the first calibrated live-play segment.
    if (pipe_->isBinaryFullGame() && !shell_.segments.empty()) {
        const bv::TacticalSegment* firstLive = &shell_.segments.front();
        for (const bv::TacticalSegment& seg : shell_.segments) {
            if (seg.kind != bv::SegmentKind::DeadBall) {
                firstLive = &seg;
                break;
            }
        }
        playhead_ = firstLive->startFrame;
        if (shell_.durationSec > 180.0) {
            const double startS = firstLive->startSec;
            shell_.viewStartSec = std::max(0.0, startS - 10.0);
            shell_.viewEndSec   = std::min(shell_.durationSec, shell_.viewStartSec + std::min(shell_.durationSec, 300.0));
        }
        minimap_.setAttacksPositiveX(metricFlagForFrame(playhead_));
        updateActiveSegment();
    }
    if (mode_ == Mode::Ui && hasPendingRestoredPrefs_) {
        const bv::UserPrefs restored = pendingRestoredPrefs_;
        hasPendingRestoredPrefs_     = false;
        shell_.skipCutaways          = restored.skipCutaways;
        shell_.loopEnabled           = restored.loopEnabled;
        const std::string cid        = activeClipId();
        if (!restored.lastClipId.empty() && restored.lastClipId == cid &&
            restored.lastFrame >= 0 && realCount_ > 0) {
            playhead_ = std::clamp(restored.lastFrame, 0, realCount_ - 1);
            minimap_.setAttacksPositiveX(metricFlagForFrame(playhead_));
            updateActiveSegment();
            shell_.ensureTimeVisible(static_cast<double>(playhead_) / static_cast<double>(realFps_));
        }
    }
    if (mode_ == Mode::Ui) {
        loadClipAnnotations();
    }
    shell_.currentFrame = playhead_;
    shell_.timeSec      = static_cast<double>(playhead_) / static_cast<double>(realFps_);
    refreshClipLibrary();
    if (mode_ == Mode::Ui) {
        // Upload the initial video frame synchronously before the first draw() so startup never shows a blank frame.
        showRealFrame(true);
        startPrefetch();
        notifyPrefetch();
    }
    ofLogNotice("ofApp") << "REAL mode: " << realPath_ << " frames=" << realCount_
                         << " fps=" << realFps_ << " segments=" << shell_.segments.size();
}

void ofApp::refreshClipLibrary() {
    clipLibrary_ = bv::Pipeline::discoverCachedClips(dataPath("cache"));
    shell_.clipCount = static_cast<int>(clipLibrary_.size());
    shell_.clipIndex = 0;
    shell_.clipMenu.clear();
    shell_.clipMenu.reserve(clipLibrary_.size());
    const std::string curId = (pipe_ && !pipe_->clipId().empty())
        ? pipe_->clipId()
        : bv::FrameCache::clipIdFromVideo(realPath_);
    for (std::size_t i = 0; i < clipLibrary_.size(); ++i) {
        const bv::CachedClipEntry& c = clipLibrary_[i];
        bv::ui::ClipMenuItem item;
        item.clipId      = c.clipId;
        item.displayName = c.displayName;
        item.badge       = formatClipMenuBadge(c);
        item.isBinary    = c.isBinary;
        shell_.clipMenu.push_back(std::move(item));
        if (c.clipId == curId) {
            shell_.clipIndex = static_cast<int>(i);
        }
    }
}

void ofApp::switchToClip(const std::string& videoPath) {
    if (videoPath.empty()) return;
    if (mode_ == Mode::Ui && annotationsDirty_) {
        saveAnnotationsNow();
    }
    shell_.clipMenuOpen          = false;
    shell_.hoveredClipMenuIndex  = -1;
    shell_.videoZoom             = 1.0f;
    shell_.videoPanNorm          = {0.f, 0.f};
    shell_.videoZoomResetHovered = false;
    opts_.video = videoPath;
    setupReal();
    if (real_) {
        if (lastPixelFrame_ != playhead_) showRealFrame(true);
        const std::string cid = activeClipId();
        saveUserPrefsNow();
        showOsd("CLIP: " + cid, 1.10);
    }
}

void ofApp::cycleClip(int dir) {
    refreshClipLibrary();
    if (clipLibrary_.size() <= 1) {
        showOsd("ONLY 1 CACHED CLIP (USE + IMPORT)", 1.00);
        return;
    }
    const int n = static_cast<int>(clipLibrary_.size());
    const int next = (shell_.clipIndex + (dir >= 0 ? 1 : -1) + n) % n;
    switchToClip(clipLibrary_[static_cast<std::size_t>(next)].videoPath);
}

std::string ofApp::activeClipId() const {
    if (pipe_ && !pipe_->clipId().empty()) return pipe_->clipId();
    return realPath_.empty() ? std::string() : bv::FrameCache::clipIdFromVideo(realPath_);
}

void ofApp::loadAndApplyStartupPrefs() {
    if (mode_ != Mode::Ui) return;
    const std::string cacheRoot = cacheRootPath_.empty() ? dataPath("cache") : cacheRootPath_;
    bv::UserPrefs prefs;
    if (!bv::SessionStore::loadUserPrefs(cacheRoot, prefs)) return;

    hasPendingRestoredPrefs_ = true;
    pendingRestoredPrefs_    = prefs;

    static constexpr std::array<float, 4> kRates = {0.25f, 0.50f, 1.00f, 1.50f};
    float bestRate = 1.0f;
    float bestDiff = 1e9f;
    for (float r : kRates) {
        const float d = std::fabs(prefs.playbackRate - r);
        if (d < bestDiff) { bestDiff = d; bestRate = r; }
    }
    playbackRate_        = bestRate;
    shell_.playbackRate  = playbackRate_;
    showMatchups_        = prefs.showMatchups;
    showAreaHull_        = prefs.showAreaHull;
    panel_.lockedRow     = showAreaHull_ ? bv::ui::SidePanel::kAreaRow : -1;
    showCameraFootprint_ = opts_.cameraFootprint || prefs.showCamFov;
    showOverlay_         = prefs.showOverlay;
    showLabels_          = prefs.showLabels;
    shell_.loopEnabled   = prefs.loopEnabled;
    tunerParams_         = prefs.tuner.sanitized();

    if (!prefs.lastClipId.empty() && bv::SessionStore::isValidClipId(prefs.lastClipId)) {
        if (const auto matched = bv::Pipeline::findCachedClipForSource(cacheRoot, prefs.lastClipId)) {
            opts_.video = matched->videoPath;
        }
    }
}

void ofApp::saveUserPrefsNow() const {
    if (mode_ != Mode::Ui) return;
    const std::string cacheRoot = cacheRootPath_.empty() ? dataPath("cache") : cacheRootPath_;
    if (cacheRoot.empty()) return;

    bv::UserPrefs prefs;
    prefs.schemaVersion = 1;
    if (real_) {
        const std::string cid = activeClipId();
        if (bv::SessionStore::isValidClipId(cid)) {
            prefs.lastClipId = cid;
            prefs.lastFrame  = std::max(0, playhead_);
        }
    }
    prefs.playbackRate  = playbackRate_;
    prefs.showMatchups  = showMatchups_;
    prefs.showAreaHull  = showAreaHull_;
    prefs.showCamFov    = showCameraFootprint_;
    prefs.showOverlay   = showOverlay_;
    prefs.showLabels    = showLabels_;
    prefs.skipCutaways  = shell_.skipCutaways;
    prefs.loopEnabled   = shell_.loopEnabled;
    prefs.tuner         = tunerParams_.sanitized();
    bv::SessionStore::saveUserPrefs(cacheRoot, prefs);
}

void ofApp::syncShellBookmarks() {
    shell_.bookmarkFrames.clear();
    shell_.bookmarkFrames.reserve(bookmarks_.size());
    for (const bv::FrameBookmark& bm : bookmarks_) {
        shell_.bookmarkFrames.push_back(bm.frameIndex);
    }
}

void ofApp::loadClipAnnotations() {
    if (mode_ != Mode::Ui || !real_) return;
    const std::string cid = activeClipId();
    if (!bv::SessionStore::isValidClipId(cid)) return;
    const std::string cacheRoot = cacheRootPath_.empty() ? dataPath("cache") : cacheRootPath_;

    bv::ClipAnnotations ann;
    if (!bv::SessionStore::loadAnnotations(cacheRoot, cid, ann)) return;

    const float maxX = pipe_ ? pipe_->spec().length : scene_.spec().length;
    const float maxY = pipe_ ? pipe_->spec().width  : scene_.spec().width;
    const int   maxF = std::max(0, realCount_ - 1);

    for (const bv::SavedStroke& ss : ann.strokes) {
        bv::ui::ChalkTool tool = bv::ui::ChalkTool::Off;
        if (!parseChalkTool(ss.tool, tool)) continue;
        if (!std::isfinite(ss.startX) || !std::isfinite(ss.startY) ||
            !std::isfinite(ss.endX) || !std::isfinite(ss.endY)) {
            continue;
        }
        bv::ui::ChalkStroke st;
        st.tool       = tool;
        st.startM     = {std::clamp(ss.startX, 0.f, maxX), std::clamp(ss.startY, 0.f, maxY)};
        st.endM       = {std::clamp(ss.endX,   0.f, maxX), std::clamp(ss.endY,   0.f, maxY)};
        int f0        = std::clamp(ss.startFrame, 0, maxF);
        int f1        = std::clamp(ss.endFrame,   0, maxF);
        if (f0 > f1) std::swap(f0, f1);
        st.startFrame    = f0;
        st.endFrame      = f1;
        st.colorTeam     = parseColorTeam(ss.colorTeam);
        st.anchorStartId = (tool == bv::ui::ChalkTool::ZoneCircle || ss.anchorStartId < 0)
                               ? -1 : ss.anchorStartId;
        st.anchorEndId   = (tool == bv::ui::ChalkTool::PassArrow &&
                            ss.anchorEndId >= 0 && ss.anchorEndId != st.anchorStartId)
                               ? ss.anchorEndId : -1;
        chalkboard_.addStroke(st);
    }

    bookmarks_.clear();
    bookmarks_.reserve(ann.bookmarks.size());
    const double fps = static_cast<double>(std::max(1.f, realFps_));
    for (bv::FrameBookmark bm : ann.bookmarks) {
        bm.frameIndex = std::clamp(bm.frameIndex, 0, maxF);
        if (!std::isfinite(bm.timeSec) || bm.timeSec < 0.0) {
            bm.timeSec = static_cast<double>(bm.frameIndex) / fps;
        }
        bookmarks_.push_back(std::move(bm));
    }
    std::sort(bookmarks_.begin(), bookmarks_.end(), [](const bv::FrameBookmark& a, const bv::FrameBookmark& b) {
        return a.frameIndex < b.frameIndex;
    });
    bookmarks_.erase(std::unique(bookmarks_.begin(), bookmarks_.end(),
                                 [](const bv::FrameBookmark& a, const bv::FrameBookmark& b) {
                                     return a.frameIndex == b.frameIndex;
                                 }),
                     bookmarks_.end());
    syncShellBookmarks();
    annotationsDirty_ = false;
}

void ofApp::saveAnnotationsNow() {
    if (mode_ != Mode::Ui || !real_) return;
    const std::string cid = activeClipId();
    if (!bv::SessionStore::isValidClipId(cid)) return;
    const std::string cacheRoot = cacheRootPath_.empty() ? dataPath("cache") : cacheRootPath_;
    if (cacheRoot.empty()) return;

    bv::ClipAnnotations ann;
    ann.schemaVersion = 1;
    ann.clipId        = cid;
    ann.bookmarks     = bookmarks_;
    ann.strokes.reserve(chalkboard_.strokes().size());
    for (const bv::ui::ChalkStroke& st : chalkboard_.strokes()) {
        const std::string toolName = chalkToolToString(st.tool);
        if (toolName.empty()) continue;
        bv::SavedStroke ss;
        ss.tool       = toolName;
        ss.startX     = st.startM.x;
        ss.startY     = st.startM.y;
        ss.endX       = st.endM.x;
        ss.endY       = st.endM.y;
        ss.startFrame    = st.startFrame;
        ss.endFrame      = st.endFrame;
        ss.colorTeam     = teamToColorCode(st.colorTeam);
        ss.anchorStartId = st.anchorStartId;
        ss.anchorEndId   = st.anchorEndId;
        ann.strokes.push_back(std::move(ss));
    }
    if (bv::SessionStore::saveAnnotations(cacheRoot, cid, ann)) {
        annotationsDirty_ = false;
    }
}

void ofApp::toggleBookmarkAtPlayhead() {
    if (mode_ != Mode::Ui) return;
    if (!real_ || realCount_ <= 0) {
        showOsd("BOOKMARKS REQUIRE REAL CLIP", 0.90);
        return;
    }

    int nearIdx  = -1;
    int nearDist = 4;
    for (int i = 0; i < static_cast<int>(bookmarks_.size()); ++i) {
        const int d = std::abs(bookmarks_[static_cast<std::size_t>(i)].frameIndex - playhead_);
        if (d <= 3 && d < nearDist) {
            nearDist = d;
            nearIdx  = i;
        }
    }

    if (nearIdx >= 0) {
        bookmarks_.erase(bookmarks_.begin() + nearIdx);
        syncShellBookmarks();
        annotationsDirty_ = true;
        saveAnnotationsNow();
        showOsd("BOOKMARK REMOVED", 0.90);
        return;
    }

    const double curSec = static_cast<double>(playhead_) / static_cast<double>(std::max(1.f, realFps_));
    bv::FrameBookmark bm;
    bm.frameIndex = playhead_;
    bm.timeSec    = curSec;
    bm.label      = formatActiveSegCode(shell_, playhead_) + " " +
                    std::string(bv::ui::kMiddle) + " " + formatBookmarkClock(curSec);
    bookmarks_.push_back(std::move(bm));
    std::sort(bookmarks_.begin(), bookmarks_.end(), [](const bv::FrameBookmark& a, const bv::FrameBookmark& b) {
        return a.frameIndex < b.frameIndex;
    });
    bookmarks_.erase(std::unique(bookmarks_.begin(), bookmarks_.end(),
                                 [](const bv::FrameBookmark& a, const bv::FrameBookmark& b) {
                                     return a.frameIndex == b.frameIndex;
                                 }),
                     bookmarks_.end());
    syncShellBookmarks();
    annotationsDirty_ = true;
    saveAnnotationsNow();
    showOsd("BOOKMARK ADDED", 0.90);
}

void ofApp::jumpToNextBookmark() {
    if (mode_ != Mode::Ui) return;
    if (!real_ || bookmarks_.empty()) {
        showOsd("NO BOOKMARKS (PRESS B)", 0.90);
        return;
    }
    int nextIdx = 0;
    for (int i = 0; i < static_cast<int>(bookmarks_.size()); ++i) {
        if (bookmarks_[static_cast<std::size_t>(i)].frameIndex > playhead_) {
            nextIdx = i;
            break;
        }
    }
    const bv::FrameBookmark& bm = bookmarks_[static_cast<std::size_t>(nextIdx)];
    clearWhatIf();
    shell_.ensureTimeVisible(static_cast<double>(bm.frameIndex) / static_cast<double>(std::max(1.f, realFps_)));
    seekToFrame(bm.frameIndex, true);
    showOsd("BOOKMARK " + std::to_string(nextIdx + 1) + "/" + std::to_string(bookmarks_.size()) +
            " " + std::string(bv::ui::kMiddle) + " " + formatBookmarkClock(bm.timeSec), 1.00);
}

void ofApp::toggleLoopMode() {
    shell_.loopEnabled = !shell_.loopEnabled;
    if (!shell_.loopEnabled) {
        showOsd("LOOP: OFF", 0.90);
        return;
    }
    const bool hasRange = (rangeStart_ >= 0 && rangeEnd_ >= 0 && rangeStart_ != rangeEnd_);
    if (hasRange) {
        showOsd("LOOP: ON (RANGE)", 0.95);
    } else if (real_ && shell_.activeSegment >= 0 &&
               shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
        showOsd("LOOP: ON (POSSESSION)", 0.95);
    } else {
        showOsd("LOOP: ON", 0.90);
    }
}

void ofApp::openImportModalWithSource(const std::string& src) {
    shell_.clipMenuOpen         = false;
    shell_.hoveredClipMenuIndex = -1;
    shell_.helpOverlayOpen      = false;
    shell_.importModalOpen      = true;
    shell_.importModalError.clear();
    if (!src.empty()) {
        shell_.importSourceInput = src;
    }
    updateImportMatchedClip();
}

void ofApp::updateImportMatchedClip() {
    shell_.importMatchedClipId.clear();
    shell_.importMatchedClipTitle.clear();
    if (shell_.importSourceInput.empty()) return;
    if (const auto matched = bv::Pipeline::findCachedClipForSource(dataPath("cache"), shell_.importSourceInput)) {
        shell_.importMatchedClipId    = matched->clipId;
        shell_.importMatchedClipTitle = matched->displayName;
    }
}

bool ofApp::openMatchedCachedImport() {
    updateImportMatchedClip();
    if (shell_.importMatchedClipId.empty()) return false;
    const auto matched = bv::Pipeline::findCachedClipForSource(dataPath("cache"), shell_.importSourceInput);
    if (!matched) return false;
    shell_.importModalOpen = false;
    shell_.importModalError.clear();
    shell_.importMatchedClipId.clear();
    shell_.importMatchedClipTitle.clear();
    switchToClip(matched->videoPath);
    if (real_) {
        showOsd("OPENED CACHED: " + matched->displayName, 1.25);
    }
    return true;
}

void ofApp::startImportFromModal() {
    shell_.importModalError.clear();
    const float maxMin = (shell_.importScopeIndex == 0) ? 0.f
                       : (shell_.importScopeIndex == 1) ? 18.f : 5.f;
    std::string err;
    if (!importRunner_.start(shell_.importSourceInput, maxMin, dataPath("cache"), err)) {
        shell_.importModalError = err;
        return;
    }
    const bv::ClipJobStatus initSt = importRunner_.status();
    shell_.importModalOpen           = false;
    shell_.importJob.active          = true;
    shell_.importJob.percent         = initSt.percent;
    shell_.importJob.elapsedSec      = initSt.elapsedSec;
    shell_.importJob.etaSec          = initSt.etaSec;
    shell_.importJob.stage           = initSt.stage.empty() ? "START" : initSt.stage;
    shell_.importJob.detail          = initSt.detail;
    shell_.importJob.hasError        = false;
    shell_.importJob.error.clear();
    shell_.importJob.logPath         = initSt.logPath;
    shell_.importLogHovered          = false;
    shell_.importErrorDismissHovered = false;
    showOsd("IMPORT STARTED IN BACKGROUND", 1.20);
}

void ofApp::pollImportJob() {
    if (!importRunner_.isActive()) return;
    const bv::ClipJobStatus st = importRunner_.poll();
    shell_.importJob.active     = st.active;
    shell_.importJob.percent    = st.percent;
    shell_.importJob.elapsedSec = st.elapsedSec;
    shell_.importJob.etaSec     = st.etaSec;
    shell_.importJob.stage      = st.stage;
    shell_.importJob.detail     = st.detail;
    shell_.importJob.hasError   = st.finished && !st.succeeded;
    shell_.importJob.error      = st.error;
    shell_.importJob.logPath    = st.logPath;

    if (st.finished) {
        if (st.succeeded) {
            refreshClipLibrary();
            shell_.savedPngPath.clear();
            shell_.statusToastHovered = false;
            shell_.statusToast        = "IMPORT COMPLETE";
            toastTimer_               = 3.0;
            if (!st.clipId.empty()) {
                switchToClip("data/" + st.clipId + ".mp4");
            } else {
                showOsd("IMPORT COMPLETE", 1.50);
            }
        } else {
            showOsd("IMPORT FAILED", 1.50);
        }
    }
}

bv::AgentDesktopState ofApp::buildAgentDesktopState() const {
    bv::AgentDesktopState st;
    if (real_) {
        st.clipId = (pipe_ && !pipe_->clipId().empty())
            ? pipe_->clipId()
            : bv::FrameCache::clipIdFromVideo(realPath_);
        st.videoPath      = realPath_;
        st.frameIndex     = playhead_;
        st.totalFrames    = realCount_;
        st.fps            = realFps_;
        st.activeSegIndex = shell_.activeSegment;
        if (shell_.activeSegment >= 0 &&
            shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
            const auto& seg = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)];
            if (seg.possessionId > 0) {
                st.activeSegLabel = (seg.possessionId < 10 ? "P0" : "P") + std::to_string(seg.possessionId);
            } else {
                const int no = shell_.activeSegment + 1;
                st.activeSegLabel = (no < 10 ? "S0" : "S") + std::to_string(no);
            }
        }
    } else {
        st.clipId         = "demo";
        st.videoPath.clear();
        st.fps            = scene_.fps();
        st.frameIndex     = static_cast<int>(std::lround(timeSec_ * static_cast<double>(st.fps)));
        st.totalFrames    = static_cast<int>(std::lround(shell_.durationSec * static_cast<double>(st.fps)));
        st.activeSegIndex = shell_.currentRound;
        st.activeSegLabel = "R" + std::to_string(shell_.roundNo);
    }

    st.teamA       = std::string(bv::ui::teamCode(Team::A, shell_.teamBranding));
    st.teamB       = std::string(bv::ui::teamCode(Team::B, shell_.teamBranding));
    st.playing     = shell_.playing;
    st.selectedSid = selectedTrack_;

    if (selectedTrack_ >= 0) {
        for (const bv::Track& tr : frame_.tracks) {
            if (tr.selectionId() == selectedTrack_ && !tr.jerseyNumber.empty()) {
                st.selectedJersey = tr.jerseyNumber;
                break;
            }
        }
        // Fallback decode for jerseySelectionId keys when player is briefly absent on this frame.
        if (st.selectedJersey.empty()) {
            constexpr int kMaxJerseyOffset = 201; // 2 teams * 101 codes ("0".."99", "00")
            const int maxInt = std::numeric_limits<int>::max();
            if (selectedTrack_ >= maxInt - kMaxJerseyOffset) {
                const int code = (maxInt - selectedTrack_) % 101;
                st.selectedJersey = (code == 100) ? "00" : std::to_string(code);
            }
        }
    }
    return st;
}

void ofApp::publishAgentState(bool force) {
    if (mode_ != Mode::Ui) return;
    agentBridge_.publishState(buildAgentDesktopState(), force);
}

bool ofApp::handleAgentCommand(const bv::AgentCommand& cmd, std::string& outMessage) {
    auto isSafeClipId = [](const std::string& id) -> bool {
        if (id.empty() || id.size() > 160u) return false;
        if (id.find("..") != std::string::npos) return false;
        for (const char ch : id) {
            if (ch == '/' || ch == '\\' || static_cast<unsigned char>(ch) < 0x20u) return false;
        }
        return true;
    };

    auto ensureClipLoaded = [&](const std::string& wantClipId) -> bool {
        if (!isSafeClipId(wantClipId)) {
            outMessage = "Invalid clipId";
            return false;
        }
        const std::string curId = (real_ && pipe_ && !pipe_->clipId().empty())
            ? pipe_->clipId()
            : (real_ ? bv::FrameCache::clipIdFromVideo(realPath_) : std::string());
        if (real_ && curId == wantClipId) {
            return true;
        }
        const auto matched = bv::Pipeline::findCachedClipForSource(dataPath("cache"), wantClipId);
        if (!matched) {
            outMessage = "Cached clip not found: " + wantClipId;
            return false;
        }
        switchToClip(matched->videoPath);
        if (!real_) {
            outMessage = "Failed to open clip: " + wantClipId;
            return false;
        }
        return true;
    };

    if (cmd.action == "switch_clip") {
        if (cmd.clipId.empty()) {
            outMessage = "Missing clipId for switch_clip";
            return false;
        }
        if (!ensureClipLoaded(cmd.clipId)) return false;
        const std::string activeId = (pipe_ && !pipe_->clipId().empty())
            ? pipe_->clipId()
            : bv::FrameCache::clipIdFromVideo(realPath_);
        outMessage = "Switched to clip " + activeId;
        return true;
    }

    if (cmd.action == "seek") {
        if (!cmd.clipId.empty() && !ensureClipLoaded(cmd.clipId)) {
            return false;
        }
        if (!cmd.hasFrameIndex || cmd.frameIndex < 0) {
            outMessage = "Missing or negative frameIndex for seek";
            return false;
        }

        shell_.clipMenuOpen         = false;
        shell_.hoveredClipMenuIndex = -1;
        clearWhatIf();

        if (!real_) {
            const float fps = std::max(1.f, scene_.fps());
            timeSec_ = std::clamp(static_cast<double>(cmd.frameIndex) / static_cast<double>(fps),
                                  0.0, std::max(0.0, shell_.durationSec));
            if (cmd.hasPause) shell_.playing = !cmd.pause;
            if (cmd.hasSelectSid) {
                selectedTrack_  = (cmd.selectSid >= 0) ? cmd.selectSid : -1;
                secondaryTrack_ = -1;
            }
            demoDirty_ = true;
            refreshFrame();
            outMessage = "Seeked demo to frame " + std::to_string(cmd.frameIndex);
            return true;
        }

        const int target = std::clamp(cmd.frameIndex, 0, std::max(0, realCount_ - 1));
        if (cmd.hasPause) {
            shell_.playing = !cmd.pause;
        }
        if (cmd.hasSelectSid) {
            selectedTrack_  = (cmd.selectSid >= 0) ? cmd.selectSid : -1;
            secondaryTrack_ = -1;
            if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) {
                panel_.lockedRow = -1;
            }
        }
        shell_.ensureTimeVisible(static_cast<double>(target) / static_cast<double>(std::max(1.f, realFps_)));
        playhead_            = target;
        playAccum_           = 0.0;
        pendingTrailRebuild_ = false;
        showRealFrame(true);
        if (paneMode_ == bv::ui::BottomPaneMode::Matchup) {
            refreshPairwiseSeries(true);
        }
        showOsd("SYNC F " + std::to_string(target), 0.90);
        outMessage = "Seeked to frame " + std::to_string(target);
        return true;
    }

    if (cmd.action == "select_player") {
        if (!cmd.clipId.empty() && !ensureClipLoaded(cmd.clipId)) {
            return false;
        }
        if (!cmd.hasSelectSid) {
            outMessage = "Missing selectSid for select_player";
            return false;
        }
        selectedTrack_  = (cmd.selectSid >= 0) ? cmd.selectSid : -1;
        secondaryTrack_ = -1;
        if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) {
            panel_.lockedRow = -1;
        }
        if (real_) {
            showRealFrame(true);
        }
        if (paneMode_ == bv::ui::BottomPaneMode::Matchup) {
            refreshPairwiseSeries(true);
        }
        if (selectedTrack_ >= 0) {
            showOsd("PLAYER: " + formatPlayerLabel(selectedTrack_, std::to_string(selectedTrack_)), 0.90);
            outMessage = "Selected sid " + std::to_string(selectedTrack_);
        } else {
            showOsd("SELECTION CLEARED", 0.75);
            outMessage = "Cleared player selection";
        }
        return true;
    }

    if (cmd.action == "play_pause") {
        if (cmd.hasPause) {
            shell_.playing = !cmd.pause;
        } else {
            shell_.playing = !shell_.playing;
        }
        if (shell_.playing) {
            clearWhatIf();
        }
        notifyPrefetch();
        showOsd(shell_.playing ? "PLAY" : "PAUSE", 0.70);
        outMessage = shell_.playing ? "Playing" : "Paused";
        return true;
    }

    outMessage = "Unsupported action: " + cmd.action;
    return false;
}

void ofApp::pollAgentBridge() {
    if (mode_ != Mode::Ui) return;
    bv::AgentCommand cmd;
    if (!agentBridge_.pollCommand(cmd)) return;

    std::string msg;
    const bool ok = handleAgentCommand(cmd, msg);
    agentBridge_.writeAck(cmd.commandId, ok, msg);
    publishAgentState(true);
}

void ofApp::stopPrefetch() {
    {
        std::lock_guard<std::mutex> lk(prefetchMutex_);
        prefetchStop_ = true;
    }
    prefetchCv_.notify_all();
    if (prefetchWorker_.joinable()) {
        prefetchWorker_.join();
    }
    {
        std::lock_guard<std::mutex> lk(prefetchMutex_);
        prefetchStop_ = false;
        for (PrefetchSlot& slot : prefetchRing_) {
            slot.frameIndex = -1;
            slot.ready      = false;
        }
    }
}

void ofApp::startPrefetch() {
    stopPrefetch();
    if (!real_ || !pipe_ || realCount_ <= 0) return;
    const int total = realCount_;
    bv::Pipeline* pipePtr = pipe_.get();
    {
        std::lock_guard<std::mutex> lk(prefetchMutex_);
        prefetchStop_      = false;
        prefetchTarget_    = playhead_;
        prefetchPlaying_   = shell_.playing;
        prefetchScrubbing_ = (dragKind_ == DragKind::SeekTimeline || dragKind_ == DragKind::SeekCurve);
    }
    prefetchWorker_ = std::thread([this, total, pipePtr]() {
        ofPixels scratch;
        for (;;) {
            int wantFrame = -1;
            {
                std::unique_lock<std::mutex> lk(prefetchMutex_);
                auto findNext = [&]() -> int {
                    if (prefetchScrubbing_) return -1;
                    const int span = prefetchPlaying_ ? 24 : 6;
                    const int base = std::max(0, std::min(prefetchTarget_, total - 1));
                    int lastCheckedSrc = -1;
                    for (int k = 0; k <= span && k < total; ++k) {
                        const int cand = prefetchPlaying_
                            ? ((base + k) % total)
                            : std::min(total - 1, base + k);
                        const int srcCand = pipePtr->videoSourceFrame(cand);
                        if (srcCand == lastCheckedSrc) {
                            if (!prefetchPlaying_ && cand == total - 1) break;
                            continue;
                        }
                        lastCheckedSrc = srcCand;
                        const auto& slot = prefetchRing_[static_cast<std::size_t>(srcCand) & (kPrefetchSlots - 1u)];
                        if (!slot.ready || slot.frameIndex != srcCand) return srcCand;
                        if (!prefetchPlaying_ && cand == total - 1) break;
                    }
                    return -1;
                };
                prefetchCv_.wait(lk, [&]() {
                    if (prefetchStop_) return true;
                    wantFrame = findNext();
                    return wantFrame >= 0;
                });
                if (prefetchStop_) break;
            }
            if (wantFrame < 0) continue;
            if (!pipePtr->readFramePixels(wantFrame, scratch)) {
                std::unique_lock<std::mutex> lk(prefetchMutex_);
                if (prefetchStop_) break;
                const int failedTarget = prefetchTarget_;
                prefetchCv_.wait(lk, [&]() {
                    return prefetchStop_ || prefetchTarget_ != failedTarget;
                });
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(prefetchMutex_);
                if (prefetchStop_) break;
                const int base = std::max(0, std::min(prefetchTarget_, total - 1));
                const int baseSrc = pipePtr->videoSourceFrame(base);
                const int ahead = (wantFrame >= baseSrc) ? (wantFrame - baseSrc) : (wantFrame + total - baseSrc);
                if (ahead <= 24) {
                    auto& slot = prefetchRing_[static_cast<std::size_t>(wantFrame) & (kPrefetchSlots - 1u)];
                    slot.pixels.swap(scratch);
                    slot.frameIndex = wantFrame;
                    slot.ready      = true;
                }
            }
        }
    });
}

void ofApp::notifyPrefetch() {
    if (!prefetchWorker_.joinable()) return;
    const bool scrubbing = (dragKind_ == DragKind::SeekTimeline || dragKind_ == DragKind::SeekCurve);
    {
        std::lock_guard<std::mutex> lk(prefetchMutex_);
        prefetchTarget_    = playhead_;
        prefetchPlaying_   = shell_.playing;
        prefetchScrubbing_ = scrubbing;
    }
    if (!scrubbing) {
        prefetchCv_.notify_one();
    }
}

bool ofApp::takePrefetchedPixels(int frameIndex, ofPixels& out) {
    bool hit = false;
    {
        std::lock_guard<std::mutex> lk(prefetchMutex_);
        auto& slot = prefetchRing_[static_cast<std::size_t>(frameIndex) & (kPrefetchSlots - 1u)];
        if (slot.ready && slot.frameIndex == frameIndex) {
            out.swap(slot.pixels);
            slot.frameIndex = -1;
            slot.ready      = false;
            hit = true;
        }
    }
    if (hit) notifyPrefetch();
    return hit;
}

void ofApp::rebuildSegments() {
    if (!real_ || !pipe_ || !tactical_ || realCount_ <= 0) return;
    const int analysed = pipe_->analysedCount();
    if (analysed <= 0 || analysed == segmentsBuiltFor_) return;

    std::vector<bv::FrameSummary> summaries;
    pipe_->buildAllFrameSummaries(summaries);
    bv::SegmentBuildOptions opts;
    opts.q3StartFrame = pipe_->matchMetadata().q3StartFrame;
    shell_.segments   = tactical_->buildSegments(summaries, realFps_, opts);
    pipe_->setDirectionSpans(tactical_->directionSpans());
    minimap_.setAttacksPositiveX(metricFlagForFrame(playhead_));
    const bv::BallContinuityStats ballStats = pipe_->resolveOccludedBalls(shell_.segments);
    if (ballStats.filledTotal > 0) {
        ofLogNotice("ofApp") << "Ball continuity resolved +" << ballStats.filledTotal
                             << " frames (carrier=" << ballStats.filledCarrierHold
                             << ", interp=" << ballStats.filledInterpolated
                             << ", live=" << ballStats.rawLiveBallFrames
                             << "->" << ballStats.resolvedLiveBallFrames
                             << "/" << ballStats.liveFrames
                             << ", " << ballStats.elapsedMs << " ms)";
    }
    segmentsBuiltFor_ = analysed;
    updateActiveSegment();
}

void ofApp::updateActiveSegment() {
    shell_.activeSegment = -1;
    for (const bv::TacticalSegment& seg : shell_.segments) {
        if (playhead_ >= seg.startFrame && playhead_ <= seg.endFrame) {
            shell_.activeSegment = seg.index;
            break;
        }
    }
}

void ofApp::clearWhatIf() {
    if (dragKind_ == DragKind::WhatIfPlayer) {
        dragKind_       = DragKind::None;
        whatIfDragging_ = false;
        pressPlayerId_  = -1;
    }
    if (whatIf_.empty()) return;
    whatIf_.clear();
    shell_.whatIfActive = false;
    lastPanelFrame_     = -1;
    demoDirty_          = true;
    if (real_ && haveResult_) applyWhatIfAndMatchups();
}

std::pair<int, int> ofApp::activeStrokeFrameRange() const {
    if (shell_.activeSegment >= 0 && shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
        const auto& seg = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)];
        return {seg.startFrame, seg.endFrame};
    }
    const int lo = std::max(0, playhead_ - 90);
    const int hi = std::min(std::max(0, realCount_ - 1), playhead_ + 90);
    return {lo, hi};
}

std::string ofApp::formatPlayerLabel(int selectionId, const std::string& fallback) const {
    for (const bv::Track& tr : frame_.tracks) {
        if (tr.selectionId() != selectionId) continue;
        const std::string code = bv::ui::teamCode(tr.team, shell_.teamBranding);
        if (!tr.jerseyNumber.empty()) return rosterLookup_.formatBadge(code, tr.jerseyNumber, tr.team);
        if (tr.playerIndex >= 0) return code + " #" + std::to_string(tr.playerIndex);
        return code + " ID " + std::to_string(tr.id);
    }
    return fallback;
}

bool ofApp::metricFlagForFrame(int frameIndex) const {
    bool aPos = pipe_ ? pipe_->teamAAttacksPositiveXAt(frameIndex) : true;
    if (tactical_) {
        aPos = tactical_->teamAAttacksPositiveX(frameIndex, aPos);
    }
    return bv::TacticalAnalyzer::metricEngineFlagForAttackDir(aPos);
}

// Normalizes Stage 2 replay tracks (court metres) for MetricEngine so occluded/bridged
// formation players stay in the convex hull while optional edge-flicker warmup blocks 1-5 frame spikes.
void ofApp::computeStage2Metrics(const bv::FrameTracks& src, bool filterEdgeFlicker,
                                 float distA, float distB,
                                 bv::TeamMetrics& outA, bv::TeamMetrics& outB) {
    if (!fallbackMetrics_) return;
    bv::filterStage2DisplayTracks(src, metricsScratch_, filterEdgeFlicker,
                                  [this](int selId) { return minimap_.isHullEligible(selId); });

    const bool metricFlagA = metricFlagForFrame(src.frameIndex);
    minimap_.setAttacksPositiveX(metricFlagA);

    outA = fallbackMetrics_->team(metricsScratch_, Team::A, metricFlagA);
    outB = fallbackMetrics_->team(metricsScratch_, Team::B, !metricFlagA);
    outA.distanceCovered = distA;
    outB.distanceCovered = distB;
}

void ofApp::applyWhatIfAndMatchups() {
    if (!tactical_) return;
    if (!whatIf_.empty()) {
        frame_ = tactical_->applyOverrides(real_ ? smoothedBase_ : baseFrame_, whatIf_);
        if (fallbackMetrics_) {
            computeStage2Metrics(frame_, false,
                                 baseMetricsA_.distanceCovered, baseMetricsB_.distanceCovered,
                                 metricsA_, metricsB_);
        } else if (!real_) {
            metricsA_ = scene_.teamMetrics(frame_, Team::A);
            metricsB_ = scene_.teamMetrics(frame_, Team::B);
        }
    } else {
        frame_    = real_ ? smoothedBase_ : baseFrame_;
        metricsA_ = baseMetricsA_;
        metricsB_ = baseMetricsB_;
    }

    shell_.whatIfActive = !whatIf_.empty();
    shell_.scoreA = trackedCount(frame_, Team::A);
    shell_.scoreB = trackedCount(frame_, Team::B);

    matchups_.clear();
    if (!real_ || result_.calib.trusted) {
        Team segOffense = Team::Unknown;
        if (shell_.activeSegment >= 0 && shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
            const auto& seg = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)];
            if (seg.kind != bv::SegmentKind::DeadBall) {
                segOffense = seg.offenseTeam;
            }
        }
        const bool temporalHyst = real_ && whatIf_.empty();
        const float openThreshM = tunerParams_.sanitized().openSpacingDistM;
        matchups_ = tactical_->computeMatchups(frame_, segOffense, openThreshM);
        if (segOffense == Team::Unknown && !matchups_.empty()) {
            const Team inferred = matchups_.front().offenseTeam;
            const Team resolved = minimap_.resolveGuardOffense(segOffense, inferred, timeSec_, temporalHyst);
            if (resolved != Team::Unknown && resolved != inferred) {
                matchups_ = tactical_->computeMatchups(frame_, resolved, openThreshM);
            }
        } else {
            minimap_.resolveGuardOffense(segOffense, segOffense, timeSec_, temporalHyst);
        }
        minimap_.stabilizeMatchups(matchups_, frame_, timeSec_, openThreshM, temporalHyst);
    }
    lastPanelFrame_       = -1;
    lastPanelDemoTimeSec_ = -1.0;
}

void ofApp::autoSeedMatchupPair() {
    if (selectedTrack_ >= 0 && secondaryTrack_ >= 0 && selectedTrack_ != secondaryTrack_) return;
    if (matchups_.empty() && tactical_) {
        matchups_ = tactical_->computeMatchups(frame_, Team::Unknown, tunerParams_.sanitized().openSpacingDistM);
    }
    if (selectedTrack_ >= 0) {
        // Pair the already selected player with their matchup partner (or closest opponent).
        for (const bv::MatchupLink& lk : matchups_) {
            if (lk.offenseId == selectedTrack_) { secondaryTrack_ = lk.defenseId; return; }
            if (lk.defenseId == selectedTrack_) { secondaryTrack_ = lk.offenseId; return; }
        }
        const bv::Track* sel = nullptr;
        for (const bv::Track& tr : frame_.tracks) {
            if (tr.selectionId() == selectedTrack_) { sel = &tr; break; }
        }
        if (sel) {
            float bestD = 1e9f;
            int bestId = -1;
            for (const bv::Track& tr : frame_.tracks) {
                if (tr.selectionId() == selectedTrack_ || tr.team == sel->team) continue;
                const float d = glm::distance(sel->courtM, tr.courtM);
                if (d < bestD) { bestD = d; bestId = tr.selectionId(); }
            }
            if (bestId >= 0) { secondaryTrack_ = bestId; return; }
        }
    }
    if (!matchups_.empty()) {
        // Pick the closest active matchup on the current frame (highlights screens / tight on-ball coverage).
        const bv::MatchupLink* closest = &matchups_.front();
        for (const bv::MatchupLink& lk : matchups_) {
            if (lk.distM < closest->distM) closest = &lk;
        }
        selectedTrack_  = closest->offenseId;
        secondaryTrack_ = closest->defenseId;
    }
}

void ofApp::refreshPairwiseSeries(bool force) {
    if (paneMode_ != bv::ui::BottomPaneMode::Matchup || !real_ || !pipe_ || !tactical_) return;
    if (selectedTrack_ < 0 || secondaryTrack_ < 0 || selectedTrack_ == secondaryTrack_) {
        pairwise_ = {};
        cachedPairA_ = cachedPairB_ = -1;
        return;
    }

    int lo = 0;
    int hi = std::max(0, realCount_ - 1);
    if (rangeStart_ >= 0 || rangeEnd_ >= 0) {
        lo = (rangeStart_ >= 0) ? rangeStart_ : 0;
        hi = (rangeEnd_ >= 0) ? rangeEnd_ : std::max(0, realCount_ - 1);
        if (lo > hi) std::swap(lo, hi);
    } else if (shell_.activeSegment >= 0 && shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
        lo = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)].startFrame;
        hi = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)].endFrame;
    } else {
        lo = std::max(0, playhead_ - 300);
        hi = std::min(std::max(0, realCount_ - 1), playhead_ + 300);
    }

    // Keep full-game pairwise queries bounded to <= 3,600 frames around the playhead for instant UI response.
    constexpr int kMaxPairSpan = 3600;
    if (hi - lo > kMaxPairSpan) {
        const int half = kMaxPairSpan / 2;
        lo = std::max(lo, playhead_ - half);
        hi = std::min(std::max(0, realCount_ - 1), lo + kMaxPairSpan);
    }

    const int analysed = pipe_->analysedCount();
    const bool analysisFreshEnough = pipe_->analysing()
        ? (std::abs(analysed - cachedPairAnalysed_) < 30 || analysed < lo)
        : (analysed == cachedPairAnalysed_);
    if (!force &&
        selectedTrack_ == cachedPairA_ &&
        secondaryTrack_ == cachedPairB_ &&
        lo == cachedPairLo_ &&
        hi == cachedPairHi_ &&
        analysisFreshEnough) {
        return;
    }

    Team teamAFound = Team::Unknown;
    Team teamBFound = Team::Unknown;
    std::string jerseyAFound, jerseyBFound;
    auto provider = [&](int fIdx, bv::FrameTracks& out) -> bool {
        bool trusted   = false;
        double timeSec = 0.0;
        int heldFrames = 0;
        if (!pipe_->replayFrameMetaAt(fIdx, trusted, timeSec, heldFrames) || !trusted) return false;
        if (!pipe_->replayTracksAt(fIdx, out)) return false;
        if (teamAFound == Team::Unknown || teamBFound == Team::Unknown) {
            for (const bv::Track& tr : out.tracks) {
                if (teamAFound == Team::Unknown && tr.selectionId() == selectedTrack_) {
                    teamAFound   = tr.team;
                    jerseyAFound = tr.jerseyNumber;
                }
                if (teamBFound == Team::Unknown && tr.selectionId() == secondaryTrack_) {
                    teamBFound   = tr.team;
                    jerseyBFound = tr.jerseyNumber;
                }
            }
        }
        return true;
    };

    pairwise_ = tactical_->buildPairwiseSeries(lo, hi, provider, selectedTrack_, secondaryTrack_,
                                               -1.f, tunerParams_.sanitized().openSpacingDistM);
    if (teamAFound != Team::Unknown) {
        const std::string codeA = bv::ui::teamCode(teamAFound, shell_.teamBranding);
        pairwise_.labelA = jerseyAFound.empty()
                               ? (codeA + " " + pairwise_.labelA)
                               : rosterLookup_.formatBadge(codeA, jerseyAFound, teamAFound);
    } else {
        pairwise_.labelA = formatPlayerLabel(selectedTrack_, pairwise_.labelA);
    }
    if (teamBFound != Team::Unknown) {
        const std::string codeB = bv::ui::teamCode(teamBFound, shell_.teamBranding);
        pairwise_.labelB = jerseyBFound.empty()
                               ? (codeB + " " + pairwise_.labelB)
                               : rosterLookup_.formatBadge(codeB, jerseyBFound, teamBFound);
    } else {
        pairwise_.labelB = formatPlayerLabel(secondaryTrack_, pairwise_.labelB);
    }

    cachedPairA_        = selectedTrack_;
    cachedPairB_        = secondaryTrack_;
    cachedPairLo_       = lo;
    cachedPairHi_       = hi;
    cachedPairAnalysed_ = analysed;
}

void ofApp::stepReal() {
    if (!real_ || realCount_ <= 0) return;

    const double fps = static_cast<double>(realFps_);
    if (shell_.playing) {
        bool hasLoop   = false;
        int  loopStart = 0;
        int  loopEnd   = realCount_ - 1;
        if (shell_.loopEnabled) {
            if (rangeStart_ >= 0 && rangeEnd_ >= 0) {
                const int rLo = std::clamp(std::min(rangeStart_, rangeEnd_), 0, realCount_ - 1);
                const int rHi = std::clamp(std::max(rangeStart_, rangeEnd_), 0, realCount_ - 1);
                if (rHi > rLo) {
                    hasLoop   = true;
                    loopStart = rLo;
                    loopEnd   = rHi;
                }
            } else if (shell_.activeSegment >= 0 &&
                       shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
                const auto& seg = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)];
                const int sLo   = std::clamp(seg.startFrame, 0, realCount_ - 1);
                const int sHi   = std::clamp(seg.endFrame, 0, realCount_ - 1);
                if (sHi > sLo) {
                    hasLoop   = true;
                    loopStart = sLo;
                    loopEnd   = sHi;
                }
            }
        }

        const double dt = std::min(ofGetLastFrameTime(), 0.05);
        playAccum_ += dt * fps * static_cast<double>(playbackRate_);
        int  guard       = 0;
        bool wrappedLoop = false;
        while (playAccum_ >= 1.0 && guard++ < 4) {
            playAccum_ -= 1.0;
            int next = (playhead_ + 1 >= realCount_) ? 0 : (playhead_ + 1);
            if (hasLoop && (playhead_ < loopStart || playhead_ >= loopEnd || next > loopEnd)) {
                next        = loopStart;
                wrappedLoop = true;
            }
            // If background analysis hasn't caught up, pause here ("loading") instead of skipping frames
            if (pipe_->analysing() && !pipe_->hasResultAt(next)) {
                playAccum_ = 0.0;
                break;
            }
            playhead_ = next;
        }
        if (playAccum_ > 1.0) playAccum_ = 0.0;
        if (wrappedLoop) {
            shell_.ensureTimeVisible(static_cast<double>(playhead_) / fps);
            minimap_.clearTrails();
        }

        // Auto-skip dead-ball / cutaway gaps on long clips when SKIP CUT is enabled (unless actively looping)
        if (shell_.skipCutaways && !shell_.segments.empty() && !hasLoop) {
            bool insideSeg = false;
            int nextSegFrame = -1;
            for (const bv::TacticalSegment& seg : shell_.segments) {
                if (playhead_ >= seg.startFrame && playhead_ <= seg.endFrame) {
                    insideSeg = true;
                    break;
                }
                if (nextSegFrame < 0 && seg.startFrame > playhead_) {
                    nextSegFrame = seg.startFrame;
                }
            }
            if (!insideSeg) {
                playhead_ = (nextSegFrame >= 0) ? nextSegFrame : shell_.segments.front().startFrame;
                shell_.ensureTimeVisible(static_cast<double>(playhead_) / fps);
                minimap_.clearTrails();
            }
        }
    }
    if (playhead_ < 0) playhead_ = 0;
    if (playhead_ >= realCount_) playhead_ = realCount_ - 1;

    if (playhead_ != lastPixelFrame_ || pipe_->analysedCount() != lastAnalysedCount_) {
        if (!pipe_->analysing() && pipe_->analysedCount() != segmentsBuiltFor_) {
            rebuildSegments();
        }
        showRealFrame(false);
    }
}

// Seeking, playback, and offscreen screenshots share the same metric replay coordinates and shot boundaries.
void ofApp::showRealFrame(bool rebuildTrail) {
    lastAnalysedCount_ = pipe_->analysedCount();
    const int prevPixelFrame = lastPixelFrame_;
    const int srcFrame = pipe_->videoSourceFrame(playhead_);
    if (playhead_ != lastPixelFrame_ || !videoImg_.isAllocated()) {
        if (srcFrame != lastVideoSourceFrame_ || !videoImg_.isAllocated()) {
            if (takePrefetchedPixels(srcFrame, videoPixels_) || pipe_->readFramePixels(srcFrame, videoPixels_)) {
                if (videoImg_.isAllocated() &&
                    videoImg_.getWidth() == videoPixels_.getWidth() &&
                    videoImg_.getHeight() == videoPixels_.getHeight() &&
                    videoImg_.getPixels().getPixelFormat() == videoPixels_.getPixelFormat()) {
                    videoImg_.getPixels().swap(videoPixels_);
                    videoImg_.update();
                } else {
                    videoImg_.setFromPixels(videoPixels_);
                }
                lastVideoSourceFrame_ = srcFrame;
            } else {
                videoImg_.clear();
                lastVideoSourceFrame_ = -1;
            }
        }
        lastPixelFrame_ = playhead_;
        notifyPrefetch();
    }
    if (srcFrame != playhead_) {
        if (pipe_->resultAt(srcFrame, videoOverlayResult_)) {
            if (!pipe_->replayTracksAt(srcFrame, videoOverlayFrame_)) {
                videoOverlayFrame_ = pipe_->replayTracks(videoOverlayResult_);
            }
        } else {
            videoOverlayResult_ = {};
            videoOverlayFrame_  = {};
        }
    } else {
        videoOverlayResult_ = {};
        videoOverlayFrame_  = {};
    }
    if (playhead_ != prevPixelFrame && !whatIf_.empty()) {
        whatIf_.clear();
        shell_.whatIfActive = false;
    }
    if (rebuildTrail || playhead_ < prevPixelFrame) {
        minimap_.clearTrails();
        resetTrailBackfill();
    }
    if (selectedTrack_ >= 0 && !dragSeek_) {
        const int first = std::max(0, playhead_ - static_cast<int>(bv::ui::MinimapView::kTrailSeconds * realFps_));
        const int start = rebuildTrail ? first : std::max(first, prevPixelFrame + 1);
        const int gapFrames = playhead_ - start;
        const bool deferBackfill = (mode_ == Mode::Ui && gapFrames > kMaxSyncTrailSteps);
        const int syncStart = deferBackfill ? std::max(start, playhead_ - kMaxSyncTrailSteps) : start;
        bv::FrameTracks histReplay;
        for (int i = syncStart; i < playhead_; ++i) {
            bool trusted   = false;
            double histSec = 0.0;
            int heldFrames = 0;
            if (!pipe_->replayFrameMetaAt(i, trusted, histSec, heldFrames) || !trusted ||
                !pipe_->replayTracksAt(i, histReplay)) {
                minimap_.clearTrails();
                continue;
            }
            pipe_->smoothDisplayTracksAt(i, histReplay);
            minimap_.ingest(histReplay, histSec, i - heldFrames);
        }
        if (deferBackfill) {
            trailBackfillCursor_    = start;
            trailBackfillEnd_       = playhead_;
            trailBackfillRemaining_ = gapFrames;
            trailBackfillBuf_.clear();
            trailBackfillBuf_.reserve(static_cast<std::size_t>(gapFrames));
        }
    } else {
        resetTrailBackfill();
    }
    haveResult_ = pipe_->resultAt(playhead_, result_);
    shell_.currentFrame = playhead_;
    shell_.totalFrames  = realCount_;
    if (haveResult_) {
        applyFrameResult(result_);
        if (!result_.calib.trusted) resetTrailBackfill();
    } else {
        timeSec_ = static_cast<double>(playhead_) / realFps_;
        shell_.timeSec = timeSec_;
        shell_.scoreA = shell_.scoreB = 0;
        result_ = {};
        metricsA_ = metricsB_ = {};
        frame_ = {playhead_, timeSec_, {}};
        baseFrame_ = frame_;
        smoothedBase_ = frame_;
        minimap_.clearTrails();
        resetTrailBackfill();
    }
    lastPanelFrame_ = -1;
}

void ofApp::resetTrailBackfill() {
    trailBackfillCursor_    = 0;
    trailBackfillEnd_       = 0;
    trailBackfillRemaining_ = 0;
    trailBackfillBuf_.clear();
}

void ofApp::stepTrailBackfill() {
    if (trailBackfillRemaining_ <= 0) return;
    if (!real_ || !pipe_ || selectedTrack_ < 0 || dragSeek_ || !haveResult_ || !result_.calib.trusted ||
        playhead_ < trailBackfillEnd_) {
        resetTrailBackfill();
        return;
    }
    trailBackfillEnd_ = playhead_;
    const int first = std::max(0, playhead_ - static_cast<int>(bv::ui::MinimapView::kTrailSeconds * realFps_));
    if (trailBackfillCursor_ < first) trailBackfillCursor_ = first;

    int processed = 0;
    while (trailBackfillCursor_ < trailBackfillEnd_ && processed < kMaxSyncTrailSteps) {
        const int i = trailBackfillCursor_++;
        ++processed;
        bool trusted   = false;
        double histSec = 0.0;
        int heldFrames = 0;
        if (!pipe_->replayFrameMetaAt(i, trusted, histSec, heldFrames) || !trusted) {
            trailBackfillBuf_.clear();
            continue;
        }
        TrailBackfillEntry entry;
        if (!pipe_->replayTracksAt(i, entry.tracks)) {
            trailBackfillBuf_.clear();
            continue;
        }
        pipe_->smoothDisplayTracksAt(i, entry.tracks);
        entry.timeSec = histSec;
        entry.segment = i - heldFrames;
        trailBackfillBuf_.push_back(std::move(entry));
    }
    trailBackfillRemaining_ = std::max(0, trailBackfillEnd_ - trailBackfillCursor_);
    if (trailBackfillCursor_ >= playhead_) {
        minimap_.clearTrails();
        for (const TrailBackfillEntry& e : trailBackfillBuf_) {
            if (e.tracks.frameIndex < first) continue;
            minimap_.ingest(e.tracks, e.timeSec, e.segment);
        }
        minimap_.ingest(smoothedBase_, timeSec_, result_.frame.frameIndex - result_.calib.heldFrames);
        minimap_.applyDisplayPositions(smoothedBase_);
        resetTrailBackfill();
    }
}

// Formation counts and hulls use Stage 2 smoothed display markers via MetricEngine (single source of truth).
void ofApp::applyFrameResult(const bv::FrameResult& r) {
    if (&r == &result_) {
        if (!pipe_->replayTracksAt(r.frame.frameIndex, baseFrame_)) {
            baseFrame_ = pipe_->replayTracks(r);
        }
    } else {
        baseFrame_ = pipe_->replayTracks(r);
    }

    smoothedBase_ = baseFrame_;
    if (r.calib.trusted && pipe_) {
        pipe_->smoothDisplayTracksAt(r.frame.frameIndex, smoothedBase_);
    }

    timeSec_       = r.frame.timeSec;
    shell_.timeSec = timeSec_;

    if (r.calib.trusted) {
        minimap_.ingest(smoothedBase_, timeSec_, r.frame.frameIndex - r.calib.heldFrames);
        minimap_.applyDisplayPositions(smoothedBase_);
    } else {
        minimap_.clearTrails();
    }

    if (fallbackMetrics_ && r.calib.trusted) {
        computeStage2Metrics(smoothedBase_, true,
                             r.metricsA.distanceCovered, r.metricsB.distanceCovered,
                             baseMetricsA_, baseMetricsB_);
    } else {
        minimap_.setAttacksPositiveX(metricFlagForFrame(r.frame.frameIndex));
        baseMetricsA_ = r.metricsA;
        baseMetricsB_ = r.metricsB;
    }

    updateActiveSegment();
    applyWhatIfAndMatchups();

    // Segment/round index fallback when real segments are not yet built
    if (shell_.durationSec > 1e-6) {
        const int seg = static_cast<int>(timeSec_ / shell_.durationSec * 12.0);
        shell_.currentRound = std::max(0, std::min(11, seg));
        shell_.roundNo      = shell_.currentRound + 1;
    }

    if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(false);
}

void ofApp::showOsd(const std::string& text, double durationSec) {
    osdText_  = text;
    osdTimer_ = std::max(0.25, durationSec);
}

void ofApp::cyclePlaybackSpeed(int dir) {
    static constexpr std::array<float, 4> kRates = {0.25f, 0.50f, 1.00f, 1.50f};
    int idx = 2;
    for (int i = 0; i < static_cast<int>(kRates.size()); ++i) {
        if (std::fabs(playbackRate_ - kRates[static_cast<std::size_t>(i)]) < 0.04f) {
            idx = i;
            break;
        }
    }
    if (dir == 0) {
        // Click cycle: 1.0x -> 0.5x -> 0.25x -> 1.5x -> 1.0x
        static constexpr std::array<int, 4> kClickNext = {3, 0, 1, 2};
        idx = kClickNext[static_cast<std::size_t>(idx)];
    } else {
        idx = std::clamp(idx + (dir > 0 ? 1 : -1), 0, static_cast<int>(kRates.size()) - 1);
    }
    playbackRate_       = kRates[static_cast<std::size_t>(idx)];
    shell_.playbackRate = playbackRate_;
    const char* lbl = (idx == 0) ? "SPEED 0.25x" : (idx == 1) ? "SPEED 0.5x"
                    : (idx == 2) ? "SPEED 1.0x"  : "SPEED 1.5x";
    showOsd(lbl);
}

bv::ui::RealVideoView ofApp::makeRealVideoView() const {
    const int vidFrame = pipe_ ? pipe_->videoSourceFrame(playhead_) : playhead_;
    const bool useLocked = (vidFrame != playhead_ && videoOverlayResult_.ok);
    const bv::FrameResult& visRes   = useLocked ? videoOverlayResult_ : result_;
    const bv::FrameTracks& visFrame = useLocked ? videoOverlayFrame_ : frame_;

    bv::ui::RealVideoView view;
    view.videoImg       = &videoImg_;
    view.rawFrame       = &visRes.frame;
    view.displayFrame   = &visFrame;
    view.courtModel     = (pipe_ && visRes.calib.trusted) ? pipe_->courtModelAt(vidFrame) : nullptr;
    view.chalkboard     = &chalkboard_;
    view.showOverlay     = showOverlay_;
    view.showLabels      = showLabels_;
    view.showMatchups    = showMatchups_;
    view.matchups        = &matchups_;
    view.whatIfOverrides = whatIf_.empty() ? nullptr : &whatIf_;
    view.tuner           = tunerParams_.sanitized();
    view.hudExpanded     = hudExpanded_;
    view.hudHovered     = hudHovered_;
    view.selectedTrack  = selectedTrack_;
    view.secondaryTrack = secondaryTrack_;
    view.frameIndex     = vidFrame;
    view.chalkTool      = chalkboard_.tool();
    if (mode_ == Mode::Ui) {
        view.videoZoom    = shell_.videoZoom;
        view.videoPanNorm = shell_.videoPanNorm;
    } else {
        view.videoZoom    = 1.0f;
        view.videoPanNorm = {0.f, 0.f};
    }
    view.osdText        = osdText_;
    view.osdAlpha       = (osdTimer_ > 0.0) ? static_cast<float>(std::min(1.0, osdTimer_ / 0.28)) : 0.f;

    view.resultOk     = result_.ok;
    view.calibTrusted = result_.calib.trusted;
    view.calibMode    = result_.calib.mode;
    view.calibReason  = result_.calib.reason;
    view.calibScore   = result_.calib.score;
    view.calibKpRmsPx = result_.calib.kpRmsPx;
    view.calibHeld    = result_.calib.heldFrames;
    view.detections   = result_.detections;
    view.onCourt      = result_.onCourt;

    if (pipe_ && pipe_->analysing()) {
        view.analysing     = true;
        view.progress      = pipe_->progress();
        view.analysedCount = pipe_->analysedCount();
        view.totalFrames   = realCount_;
    }
    return view;
}

void ofApp::drawRealVideo(const bv::ui::Layout& L) {
    bv::ui::drawRealVideoPanel(L, shell_, makeRealVideoView());
}

void ofApp::stepTime(double dt) {
    if (!shell_.playing) return;
    timeSec_ += dt * static_cast<double>(playbackRate_);
    // Loop within rounds: repeat current round when LOOP is active, otherwise advance to next round (demo behavior)
    const auto& r = shell_.rounds[static_cast<std::size_t>(std::max(0, shell_.currentRound))];
    if (timeSec_ > r.endSec) {
        if (shell_.loopEnabled) {
            timeSec_ = r.startSec;
        } else {
            shell_.currentRound = (shell_.currentRound + 1) % static_cast<int>(shell_.rounds.size());
            shell_.roundNo      = shell_.currentRound + 1;
            shell_.possession   = shell_.rounds[static_cast<std::size_t>(shell_.currentRound)].possession;
            timeSec_            = shell_.rounds[static_cast<std::size_t>(shell_.currentRound)].startSec;
        }
        shell_.playing = true;
    }
}

void ofApp::update() {
    if (mode_ != Mode::Ui) return;

    const double frameDt = std::min(ofGetLastFrameTime(), 0.1);
    if (toastTimer_ > 0.0) {
        toastTimer_ -= frameDt;
        if (toastTimer_ <= 0.0) {
            toastTimer_               = 0.0;
            shell_.statusToast.clear();
            shell_.savedPngPath.clear();
            shell_.statusToastHovered = false;
        }
    }
    if (osdTimer_ > 0.0) {
        osdTimer_ -= frameDt;
        if (osdTimer_ <= 0.0) {
            osdTimer_ = 0.0;
            osdText_.clear();
        }
    }
    if (escConfirmTimer_ > 0.0) {
        escConfirmTimer_ = std::max(0.0, escConfirmTimer_ - frameDt);
    }
    pollImportJob();
    pollAgentBridge();

    if (real_) {
        stepReal();
        stepTrailBackfill();
        syncPanelState();
        publishAgentState(false);
        return;
    }

    stepTime(ofGetLastFrameTime());

    // Keep timecode synced with round strip (demo: 42.2s falls within round 3)
    if (shell_.rounds[static_cast<std::size_t>(shell_.currentRound)].startSec > timeSec_) {
        timeSec_ = shell_.rounds[static_cast<std::size_t>(shell_.currentRound)].startSec;
    }
    if (shell_.playing || demoDirty_ ||
        std::abs(timeSec_ - lastDemoTimeSec_) > 1e-9 ||
        scenario_ != lastDemoScenario_) {
        refreshFrame();
    }
    syncPanelState();
    publishAgentState(false);
}

void ofApp::draw() {
    switch (mode_) {
        case Mode::Shot:
            renderShotSet();
            return;
        case Mode::SelfTest:
            runSelfTest();
            return;
        default:
            break;
    }

    const int w = ofGetWidth();
    const int h = ofGetHeight();
    if (w <= 0 || h <= 0) return;

    ofBackground(bv::ui::pal().ink);
    drawUi(static_cast<float>(w), static_cast<float>(h));
}

bv::ui::MinimapScene ofApp::makeMinimapScene() const {
    bv::ui::MinimapScene sc;
    sc.frame            = &frame_;
    sc.teamA            = metricsA_;
    sc.teamB            = metricsB_;
    sc.aValid           = metricsA_.valid;
    sc.bValid           = metricsB_.valid;
    sc.teamBranding     = shell_.teamBranding;
    sc.teamLogos        = &shell_.teamMarkerLogos;
    sc.selectedTrackId  = selectedTrack_;
    sc.secondaryTrackId = secondaryTrack_;
    sc.hoveredTrackId   = hoveredTrack_;
    sc.currentFrame     = real_ ? playhead_ : -1;
    sc.showArea         = showAreaHull_ ||
                          (paneMode_ == bv::ui::BottomPaneMode::Metrics &&
                           panel_.hoveredRow == bv::ui::SidePanel::kAreaRow);
    sc.showMatchups     = showMatchups_;
    sc.cutaway          = real_ && result_.calib.mode == "cutaway";
    sc.drawLabels       = showLabels_;
    sc.realReplay       = real_;
    sc.whatIfActive     = !whatIf_.empty();
    sc.offenseTeam      = Team::Unknown;
    sc.attackHalf       = real_ ? -1 : (scene_.attacksPositiveX() ? 1 : 0);
    if (real_ && shell_.activeSegment >= 0 &&
        shell_.activeSegment < static_cast<int>(shell_.segments.size())) {
        const auto& seg = shell_.segments[static_cast<std::size_t>(shell_.activeSegment)];
        if (seg.kind != bv::SegmentKind::DeadBall) {
            sc.offenseTeam = seg.offenseTeam;
            sc.attackHalf  = sc.cutaway ? -1 : seg.attackHalf;
        }
    } else if (!real_ && !matchups_.empty()) {
        sc.offenseTeam = matchups_.front().offenseTeam;
    }
    sc.matchups         = &matchups_;
    sc.whatIfOverrides  = whatIf_.empty() ? nullptr : &whatIf_;
    sc.chalkboard       = (chalkboard_.countAtFrame(sc.currentFrame) > 0 || chalkboard_.isDrawing())
                              ? &chalkboard_ : nullptr;
    sc.rosterNamesA     = shell_.rosterNamesA.empty() ? nullptr : &shell_.rosterNamesA;
    sc.rosterNamesB     = shell_.rosterNamesB.empty() ? nullptr : &shell_.rosterNamesB;
    sc.tuner            = tunerParams_.sanitized();

    if (real_ && pipe_ && showCameraFootprint_ && result_.calib.trusted) {
        sc.cameraFootprint = pipe_->cameraFootprint(result_.frame.frameIndex);
    } else if (!real_ && mode_ == Mode::Shot && scene_.cameraReady()) {
        const auto& quad = scene_.cameraQuad();
        sc.cameraFootprint.assign(quad.begin(), quad.end());
    }
    return sc;
}

bv::ui::ControlDeckState ofApp::makeControlDeckState() const {
    bv::ui::ControlDeckState st;
    st.mode             = paneMode_;
    st.hoveredAction    = hoveredAction_;
    st.showGuard        = showMatchups_;
    st.showAreaHull     = showAreaHull_;
    st.halfCourt        = !minimap_.isFullCourt();
    st.showCamFov       = showCameraFootprint_;
    st.showVideoOverlay = showOverlay_;
    st.showJerseyTags   = showLabels_;
    st.activeIsA        = activeIsA_;
    st.chalkTool        = chalkboard_.tool();
    st.chalkStrokesHere = chalkboard_.countAtFrame(real_ ? playhead_ : -1);
    st.rangeStartFrame  = rangeStart_;
    st.rangeEndFrame    = rangeEnd_;
    st.whatIfActive     = !whatIf_.empty();
    st.savedToastActive = !shell_.statusToast.empty();
    st.tunerModified    = !tunerParams_.isDefault();
    st.branding         = shell_.teamBranding;

    int   openCount = 0;
    float minGuard  = 1e9f;
    for (const bv::MatchupLink& lk : matchups_) {
        if (lk.openLook) ++openCount;
        if (std::isfinite(lk.distM) && lk.distM < minGuard) minGuard = lk.distM;
    }
    st.openLookCount = openCount;
    st.minGuardDistM = (minGuard < 1e8f) ? minGuard : -1.f;

    if (st.whatIfActive) {
        const auto& rArea = panel_.rows[bv::ui::SidePanel::kAreaRow];
        const auto& rSpc  = panel_.rows[3];
        st.whatIfSummary = "WHAT-IF AREA " + rArea.value + "m" + std::string(bv::ui::kSup2) +
                           (rArea.deltaText.empty() ? "" : (" (" + rArea.deltaText + ")")) +
                           " " + std::string(bv::ui::kMiddle) + " SPC " + rSpc.value + "m" +
                           (rSpc.deltaText.empty() ? "" : (" (" + rSpc.deltaText + ")"));
    }
    return st;
}

void ofApp::drawUi(float w, float h) {
    if (!std::isfinite(w) || !std::isfinite(h) || w <= 0.f || h <= 0.f) return;
    layout_ = bv::ui::computeLayout(w, h);
    const bv::ui::Layout& L = layout_;

    ofFill();
    ofSetColor(bv::ui::pal().ink);
    ofDrawRectangle(0.f, 0.f, w, h);

    bv::ui::drawTopBar(L, shell_);
    if (real_) drawRealVideo(L);
    else      bv::ui::drawVideoPanel(L, shell_, &frame_, true);

    ofFill();
    ofSetColor(bv::ui::pal().panel);
    ofDrawRectangle(L.rightColumn);
    bv::ui::draw::hairlineV(L.rightColumn.x, L.rightColumn.y, L.rightColumn.getBottom(),
                            bv::ui::pal().rule);

    bv::ui::drawRoundHeader(L, shell_, trackedCount(frame_, Team::A), trackedCount(frame_, Team::B));
    minimap_.draw(L, makeMinimapScene());
    if (mode_ == Mode::Shot && !opts_.shotUseDeck) {
        bv::ui::SidePanel::draw(L, panel_, shell_.teamBranding);
    } else {
        const bv::ui::ControlDeckState deck = makeControlDeckState();
        bv::ui::ControlDeck::drawTabBar(L, deck);
        if (paneMode_ == bv::ui::BottomPaneMode::Matchup) {
            bv::ui::MatchupViewData md;
            md.series       = &pairwise_;
            md.currentFrame = playhead_;
            md.whatIfActive = !whatIf_.empty();
            md.customRange  = (rangeStart_ >= 0 || rangeEnd_ >= 0);
            md.playerALabel = pairwise_.labelA.empty() ? formatPlayerLabel(selectedTrack_, "") : pairwise_.labelA;
            md.playerBLabel = pairwise_.labelB.empty() ? formatPlayerLabel(secondaryTrack_, "") : pairwise_.labelB;
            if (!whatIf_.empty() && selectedTrack_ >= 0 && secondaryTrack_ >= 0) {
                const bv::Track* liveA = nullptr;
                const bv::Track* liveB = nullptr;
                const bv::Track* baseA = nullptr;
                const bv::Track* baseB = nullptr;
                for (const bv::Track& tr : frame_.tracks) {
                    if (tr.selectionId() == selectedTrack_) liveA = &tr;
                    else if (tr.selectionId() == secondaryTrack_) liveB = &tr;
                }
                const bv::FrameTracks& refBase = real_ ? smoothedBase_ : baseFrame_;
                for (const bv::Track& tr : refBase.tracks) {
                    if (tr.selectionId() == selectedTrack_) baseA = &tr;
                    else if (tr.selectionId() == secondaryTrack_) baseB = &tr;
                }
                if (liveA && liveB) md.whatIfLiveDistM = glm::distance(liveA->courtM, liveB->courtM);
                if (baseA && baseB) md.whatIfBaseDistM = glm::distance(baseA->courtM, baseB->courtM);
            }
            bv::ui::MatchupPanel::draw(L, md);
        } else if (paneMode_ == bv::ui::BottomPaneMode::Metrics) {
            bv::ui::SidePanel::drawTabbed(L, panel_, shell_.teamBranding);
        } else if (paneMode_ == bv::ui::BottomPaneMode::Tuner) {
            bv::ui::TunerPanelState ts;
            ts.params        = tunerParams_.sanitized();
            ts.hoveredSlider = hoveredTunerSlider_;
            ts.activeSlider  = activeTunerSlider_;
            ts.hoveredButton = hoveredTunerBtn_;
            ts.showGuard     = showMatchups_;
            bv::ui::TunerPanel::draw(L, ts);
        } else {
            bv::ui::ControlDeck::drawControlsBody(L, deck);
        }
    }

    bv::ui::drawTimeline(L, shell_);

    bv::ui::drawClipLibraryMenu(L, shell_);
    bv::ui::drawHelpOverlay(L, shell_);
    bv::ui::drawImportModal(L, shell_);
}

void ofApp::syncPanelState() {
    const bool hasWhatIf = !whatIf_.empty();
    const bool commonUnchanged =
        panel_.hoveredRow == lastPanelHover_ &&
        panel_.lockedRow == lastPanelLock_ &&
        activeIsA_ == lastPanelActiveA_ &&
        hasWhatIf == lastPanelWhatIf_;
    if (commonUnchanged && real_ && (!pipe_ || !pipe_->analysing()) && playhead_ == lastPanelFrame_) {
        return;
    }
    if (commonUnchanged && !real_ && !demoDirty_ && std::abs(timeSec_ - lastPanelDemoTimeSec_) <= 1e-9) {
        return;
    }
    // hover / lock are maintained by mouse input; rebuild remaining fields from TeamMetrics when dirty
    bv::ui::SidePanel::build(panel_, metricsA_, metricsB_, activeIsA_,
                             hasWhatIf ? &baseMetricsA_ : nullptr,
                             hasWhatIf ? &baseMetricsB_ : nullptr);
    lastPanelFrame_       = playhead_;
    lastPanelHover_       = panel_.hoveredRow;
    lastPanelLock_        = panel_.lockedRow;
    lastPanelActiveA_     = activeIsA_;
    lastPanelWhatIf_      = hasWhatIf;
    lastPanelDemoTimeSec_ = timeSec_;
}

void ofApp::windowResized(int w, int h) {
    (void)w;
    (void)h;
    // Layout is recomputed from window dimensions each frame; no caching needed here
}
