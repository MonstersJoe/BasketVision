#pragma once

// ofApp -- UI wiring and application shell (ARCHITECTURE sec. 11: wiring/forwarding only).
//
// Run modes (CLI flags defined in main.cpp):
//   default    Live window + real pipeline (video -> detect -> track -> calib -> metrics)
//   --shot     Hidden window, offscreen 1600x900 render to ofFbo (synthetic data)
//   --shotreal Offscreen render on real footage (requires Stage 1 results in cache)
//   --selftest Run UI self-tests and write bin/data/ui_selftest.txt
//   --demo     Live window + synthetic data (used when no video is provided)
//
// Data flow (real mode):
//   Stage 1 (worker thread): FrameCache -> Detector -> Tracker -> CourtCalibrator
//                            -> CourtModel -> MetricEngine -> tracks.json
//   Stage 2 (this class, read-only): resultAt(frame) -> FrameTracks / TeamMetrics
//                            -> MinimapView / SidePanel / Shell
//   The UI layer performs no metric math or coordinate transforms directly
//   (all go through CourtModel / MetricEngine).

#include "ofMain.h"

#include "analysis/MetricEngine.h"
#include "analysis/TacticalAnalyzer.h"
#include "app/AgentBridge.h"
#include "app/ClipJobRunner.h"
#include "app/Pipeline.h"
#include "app/RosterLookup.h"
#include "app/SessionStore.h"

#include "core/FloorTunerParams.h"
#include "core/Types.h"
#include "ui/Chalkboard.h"
#include "ui/ControlDeck.h"
#include "ui/Layout.h"
#include "ui/MatchupPanel.h"
#include "ui/MinimapView.h"
#include "ui/Shell.h"
#include "ui/SidePanel.h"
#include "ui/SyntheticScene.h"
#include "ui/TunerPanel.h"

#include <array>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct AppOptions {
    bool        shot            = false;
    bool        selftest        = false;
    bool        real            = false;   // --real: run real pipeline (video + detection + calibration + metrics)
    bool        cameraFootprint = false;
    std::string video;                     // Video path for --real / --shotreal
    int         shotFrame       = -1;      // Frame index for --shotreal (< 0 uses default)
    bool        shotUseDeck     = false;   // --shot-pane: render live ControlDeck tab bar and pane in --shotreal
    int         shotPaneMode    = 0;       // 0=Controls, 1=Matchup, 2=Metrics, 3=Tuner
    bool        shotChalk       = false;   // --shot-chalk: populate showcase 4-tool floor chalkboard strokes
    bool        shotGuard       = false;   // --shot-guard: enable 1.50 m guard rings and emerald OPEN halos
    bool        shotHull        = false;   // --shot-hull: enable 2D team spacing convex hull overlay
    std::string shotOutPath;               // --shot-out: optional custom output PNG path for --shotreal
};

class ofApp : public ofBaseApp {
public:
    explicit ofApp(const AppOptions& opts = AppOptions());
    ~ofApp() override;

    void setup() override;
    void update() override;
    void draw() override;

    void keyPressed(int key) override;
    void keyPressed(ofKeyEventArgs& e) override;
    void mouseMoved(int x, int y) override;
    void mouseDragged(int x, int y, int button) override;
    void mousePressed(int x, int y, int button) override;
    void mouseReleased(int x, int y, int button) override;
    void mouseScrolled(int x, int y, float scrollX, float scrollY) override;
    void windowResized(int w, int h) override;
    void dragEvent(ofDragInfo dragInfo) override;

private:
    enum class Mode { Ui, Shot, SelfTest };

    void drawUi(float w, float h);
    bv::ui::MinimapScene     makeMinimapScene() const;
    bv::ui::ControlDeckState makeControlDeckState() const;
    bv::ui::RealVideoView    makeRealVideoView() const;

    void setupReal();
    void stepReal();
    void showRealFrame(bool rebuildTrail);
    void resetTrailBackfill();
    void stepTrailBackfill();
    void applyFrameResult(const bv::FrameResult& r);
    // Resolve MetricEngine::team(frame, Team::A, flag) coordinate-frame flag at 0-based frameIndex (ADR-0012).
    bool metricFlagForFrame(int frameIndex) const;
    void computeStage2Metrics(const bv::FrameTracks& src, bool filterEdgeFlicker,
                              float distA, float distB,
                              bv::TeamMetrics& outA, bv::TeamMetrics& outB);
    void drawRealVideo(const bv::ui::Layout& L);
    void rebuildSegments();
    void updateActiveSegment();
    void applyWhatIfAndMatchups();
    void refreshPairwiseSeries(bool force = false);
    void autoSeedMatchupPair();
    std::string nextInteractiveExportPath() const;
    bool exportTacticalCard(const std::string& customPath);
    void startPrefetch();
    void stopPrefetch();
    void notifyPrefetch();
    bool takePrefetchedPixels(int frameIndex, ofPixels& out);
    void refreshClipLibrary();
    void switchToClip(const std::string& videoPath);
    void cycleClip(int dir);
    void pollImportJob();
    void pollAgentBridge();
    void publishAgentState(bool force = false);
    bool handleAgentCommand(const bv::AgentCommand& cmd, std::string& outMessage);
    bv::AgentDesktopState buildAgentDesktopState() const;
    void openImportModalWithSource(const std::string& src);
    void updateImportMatchedClip();
    bool openMatchedCachedImport();
    void startImportFromModal();
    std::string activeClipId() const;
    void loadAndApplyStartupPrefs();
    void saveUserPrefsNow() const;
    void loadClipAnnotations();
    void saveAnnotationsNow();
    void syncShellBookmarks();
    void toggleBookmarkAtPlayhead();
    void jumpToNextBookmark();
    void toggleLoopMode();
    void resetVideoZoom(bool showOsdMsg);
    void openImportLogFile();
    void applyHoverCursor();

    void refreshFrame();
    void stepTime(double dt);
    void syncPanelState();

    void renderShotSet();
    void renderShot(const std::string& file, bv::ui::Scenario sc);
    void renderShotReal(const std::string& file, int frame);

    void runSelfTest();

    void updateHover(int mx, int my);
    void executeControlAction(bv::ui::ControlAction action);
    void seekTo(float normX);
    void seekToFrame(int frameIndex, bool rebuildTrail);
    void jumpToSegment(int delta);
    void clearWhatIf();
    void showOsd(const std::string& text, double durationSec = 0.90);
    void cyclePlaybackSpeed(int dir = 0);
    std::pair<int, int> activeStrokeFrameRange() const;
    std::string formatPlayerLabel(int selectionId, const std::string& fallback) const;

    AppOptions          opts_;
    Mode                mode_ = Mode::Ui;
    bv::ui::ShellState  shell_{};
    bv::ui::SyntheticScene scene_{};
    bv::ui::MinimapView    minimap_{};
    bv::ui::SidePanelState panel_{};

    bv::FrameTracks    frame_{};
    bv::TeamMetrics    metricsA_{};
    bv::TeamMetrics    metricsB_{};
    bv::ui::Scenario   scenario_ = bv::ui::Scenario::Normal;
    bv::ui::Layout     layout_{};

    ofFbo    shotFbo_{};
    ofPixels shotPixels_{};

    std::unique_ptr<bv::Pipeline>         pipe_;
    std::unique_ptr<bv::MetricEngine>     fallbackMetrics_;
    std::unique_ptr<bv::TacticalAnalyzer> tactical_;
    bv::FrameTracks   metricsScratch_{};
    bv::FrameTracks   baseFrame_{};
    bv::FrameTracks   smoothedBase_{};
    bv::TeamMetrics   baseMetricsA_{};
    bv::TeamMetrics   baseMetricsB_{};
    bv::FrameResult   result_{};
    ofImage           videoImg_{};
    ofPixels          videoPixels_{};
    bool              real_              = false;
    bool              haveResult_        = false;
    int               playhead_             = 0;
    int               lastPixelFrame_       = -1;
    int               lastVideoSourceFrame_ = -1;
    bv::FrameResult   videoOverlayResult_{};
    bv::FrameTracks   videoOverlayFrame_{};
    int               lastAnalysedCount_    = -1;
    int               segmentsBuiltFor_     = -1;
    int               realCount_            = 1;
    float             realFps_              = 30.f;
    double            playAccum_            = 0.0;
    std::string       realPath_;
    std::vector<bv::CachedClipEntry> clipLibrary_{};
    bv::ClipJobRunner                importRunner_{};
    bv::AgentBridge                  agentBridge_{};
    bv::RosterLookup                 rosterLookup_{};
    std::vector<bv::FrameBookmark>   bookmarks_{};
    std::string                      cacheRootPath_{};
    bool                             hasPendingRestoredPrefs_ = false;
    bv::UserPrefs                    pendingRestoredPrefs_{};
    bool                             annotationsDirty_        = false;

    // Async sequential frame prefetch ring (offloads 9.5 GB frames.bin reads from UI thread)
    static constexpr std::size_t kPrefetchSlots = 16;
    struct PrefetchSlot {
        int      frameIndex = -1;
        bool     ready      = false;
        ofPixels pixels{};
    };
    std::array<PrefetchSlot, kPrefetchSlots> prefetchRing_{};
    std::mutex                               prefetchMutex_{};
    std::condition_variable                  prefetchCv_{};
    std::thread                              prefetchWorker_{};
    int                                      prefetchTarget_    = 0;
    bool                                     prefetchPlaying_   = false;
    bool                                     prefetchScrubbing_ = false;
    bool                                     prefetchStop_      = false;

    enum class DragKind { None, SeekTimeline, PanMacro, SeekCurve, WhatIfPlayer, DrawMinimapChalk, DrawVideoChalk, PanVideo, TuneSlider };
    enum class CursorKind { Arrow = 0, Hand = 1, Cross = 2, SizeAll = 3, SizeWE = 4 };

    bv::ui::Chalkboard              chalkboard_{};
    std::vector<bv::MatchupLink>    matchups_{};
    std::vector<bv::WhatIfOverride> whatIf_{};
    bv::PairwiseSeries              pairwise_{};
    bv::ui::BottomPaneMode paneMode_      = bv::ui::BottomPaneMode::Controls;
    bv::ui::ControlAction  hoveredAction_ = bv::ui::ControlAction::None;
    bv::FloorTunerParams   tunerParams_{};
    int                    hoveredTunerSlider_ = -1;
    int                    activeTunerSlider_  = -1;
    bv::ui::TunerButtonId  hoveredTunerBtn_    = bv::ui::TunerButtonId::None;
    bool   showMatchups_        = false;
    bool   showAreaHull_        = false;
    int    secondaryTrack_      = -1;
    int    rangeStart_          = -1;
    int    rangeEnd_            = -1;
    int    cachedPairA_         = -1;
    int    cachedPairB_         = -1;
    int    cachedPairLo_        = -1;
    int    cachedPairHi_        = -1;
    int    cachedPairAnalysed_  = -1;
    double toastTimer_          = 0.0;

    DragKind  dragKind_        = DragKind::None;
    glm::vec2 pressMouse_{0.f, 0.f};
    int       pressPlayerId_   = -1;
    glm::vec2 pressOrigCourtM_{0.f, 0.f};
    bool      whatIfDragging_  = false;

    struct TrailBackfillEntry {
        bv::FrameTracks tracks;
        double          timeSec = 0.0;
        int             segment = 0;
    };
    static constexpr int          kMaxSyncTrailSteps = 16;
    int                           trailBackfillCursor_    = 0;
    int                           trailBackfillEnd_       = 0;
    int                           trailBackfillRemaining_ = 0;
    std::vector<TrailBackfillEntry> trailBackfillBuf_{};

    bool          dragSeek_ = false;
    bool          pendingTrailRebuild_ = false;
    int           lastPanelFrame_ = -1;
    int           lastPanelHover_ = -2;
    int           lastPanelLock_  = -2;
    bool          lastPanelActiveA_ = true;
    bool          lastPanelWhatIf_  = false;
    double        lastDemoTimeSec_      = -1.0;
    double        lastPanelDemoTimeSec_ = -1.0;
    bv::ui::Scenario lastDemoScenario_  = bv::ui::Scenario::Normal;
    bool          demoDirty_            = true;
    ofRectangle   dragStrip_{};
    double        timeSec_      = 42.2;
    int           selectedTrack_ = -1;
    int           hoveredTrack_  = -1;
    bool          activeIsA_     = true;
    bool          showLabels_    = true;
    bool          showOverlay_   = true;
    bool          showCameraFootprint_ = false;
    bool          hudExpanded_   = false;
    bool          hudHovered_    = false;
    glm::vec2     videoDragStartPx_{0.f, 0.f};
    glm::vec2     videoPanStartNorm_{0.f, 0.f};
    bool          videoPanDragging_        = false;
    int           videoPanButton_          = -1;
    double        lastVideoEmptyClickTime_ = -10.0;
    glm::vec2     lastVideoEmptyClickPos_{0.f, 0.f};
    float         playbackRate_  = 1.0f;
    std::string   osdText_{};
    double        osdTimer_        = 0.0;
    double        escConfirmTimer_ = 0.0;
    CursorKind    desiredCursor_   = CursorKind::Arrow;
    CursorKind    appliedCursor_   = CursorKind::Arrow;
    bool          shotSaved_       = false;
};
