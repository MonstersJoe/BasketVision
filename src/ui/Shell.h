#pragma once

// Shell -- Top bar / video panel / round header / timeline (UI_SPEC sec. 3 + sec. 6)
//
// These blocks are not standalone files in the deliverable manifest, but the
// full sec. 3 layout must be visible on screen for verification, so they live here
// while ofApp handles wiring only (ARCHITECTURE sec. 11.2).
//
// All UI copy is English (sec. 9). Timecodes use broadcast format MM:SS:FF (sec. 1.4).

#include "ofMain.h"

#include "Chalkboard.h"
#include "Layout.h"
#include "Theme.h"
#include "analysis/TacticalAnalyzer.h"
#include "core/CourtModel.h"
#include "core/FloorTunerParams.h"
#include "core/Types.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bv {
namespace ui {

struct ShellRound {
    char   possession = 'A';
    double startSec   = 0.0;
    double endSec     = 0.0;
};

struct TimelineQuarter {
    std::string name;      // "Q1", "Q2", "Q3", "Q4", "OT"
    double      startSec = 0.0;
    double      endSec   = 0.0;
    bool        analyzed = true;
};

struct ImportJobUiState {
    bool        active     = false;
    float       percent    = 0.f;  // 0..100
    double      elapsedSec = 0.0;
    double      etaSec     = -1.0; // < 0 when unavailable
    std::string stage;             // "INGEST" / "SCAN" / "DETECT" / "CALIB" / "TRACK" / "DONE"
    std::string detail;
    bool        hasError   = false;
    std::string error;
    std::string logPath;           // UTF-8 path to _import_last.log
};

enum class ImportModalHit {
    None = 0,
    Outside,
    Close,
    ClearSource,
    BrowseFile,
    PasteUrl,
    ScopeFull,
    ScopeQ1,
    ScopePreview,
    OpenCached,
    ViewLog,
    Cancel,
    StartAnalyze,
};

struct ClipMenuItem {
    std::string clipId;
    std::string displayName;
    std::string badge;      // e.g. "18:00 FULL", "01:00 DEMO", "01:00 CLIP"
    bool        isBinary = false;
};

struct ShellState {
    static constexpr int kClipMenuMaxVisible = 10;

    std::string appName     = "BasketVision";
    std::string fileName    = "nba_q3.mp4";
    double      timeSec     = 42.0 + 13.0 / 60.0;   // 00:42:13 @ 60 fps
    double      durationSec = 180.5;                // Total duration across 12 possessions
    float       fps         = 60.f;
    int         roundNo     = 3;           // 1-based
    int         roundTotal  = 12;
    char        possession  = 'A';
    int         scoreA      = 12;
    int         scoreB      = 9;
    bool        playing     = false;

    std::array<ShellRound, 12> rounds{};
    int                        currentRound = 2;   // 0-based

    // Real footage uses calibrated shot/possession segments rather than static 12-way slices.
    bool realClip = false;

    std::vector<TimelineQuarter> quarters;
    int                          activeQuarter   = -1; // -1 = ALL, 0..N-1 = focused quarter
    bool                         skipCutaways    = false;
    std::vector<TacticalSegment> segments;
    int                          activeSegment   = -1;
    double                       viewStartSec    = 0.0; // Timeline zoom viewport start (s)
    double                       viewEndSec      = 0.0; // Timeline zoom viewport end (s); <= viewStartSec means full clip
    int                          rangeStartFrame = -1;  // Custom matchup range start ('[' key)
    int                          rangeEndFrame   = -1;  // Custom matchup range end (']' key)
    bool                         whatIfActive    = false;
    std::string                  statusToast;           // Transient feedback (e.g. "SAVED PNG")
    std::string                  savedPngPath;          // Non-empty when statusToast links to exported PNG folder
    bool                         statusToastHovered = false;
    float                        playbackRate    = 1.0f; // Playback speed multiplier (0.25x..1.5x)
    bool                         loopEnabled     = false; // Loop active possession or custom [ ] range
    bool                         loopButtonHovered = false;
    std::vector<int>             bookmarkFrames;        // Sorted frame indices for amber timeline diamond markers
    int                          currentFrame    = 0;
    int                          totalFrames     = 0;

    // Multi-clip library & background import state (UI-only display state)
    int                       clipIndex            = 0;
    int                       clipCount            = 0;
    bool                      clipPillHovered      = false;
    bool                      clipMenuOpen         = false;
    int                       clipMenuScroll       = 0;  // Top visible clip index when clipMenu.size() > visibleRows
    int                       hoveredClipMenuIndex = -1; // 0..clipMenu.size()-1 = clip, clipMenu.size() = "+ IMPORT"
    std::vector<ClipMenuItem> clipMenu;
    bool                      importButtonHovered       = false;
    bool                      importCancelHovered       = false;
    bool                      importLogHovered          = false;
    bool                      importErrorDismissHovered = false;
    bool                      importModalOpen           = false;
    std::string               importSourceInput;
    int                       importScopeIndex          = 1; // 0 = FULL, 1 = 18 MIN (Q1), 2 = 5 MIN
    std::string               importModalError;
    std::string               importMatchedClipId;
    std::string               importMatchedClipTitle;
    ImportJobUiState          importJob{};

    // Video panel zoom/pan state (1.0x..3.0x; panNorm in [-1, 1] inside letterbox viewport)
    float                     videoZoom             = 1.0f;
    glm::vec2                 videoPanNorm{0.f, 0.f};
    bool                      videoZoomResetHovered = false;

    // Interactive hover & overlay state (UI-only visual feedback)
    int   hoveredTransport    = -1; // 0=prev, 1=play, 2=next, 3=speed
    int   hoveredSegmentLabel = -1;
    int   hoveredQuarterPill  = -2; // -2=none, -1=ALL, 0..N-1=Qi
    bool  skipCutHovered      = false;
    bool  timelineHover       = false;
    float timelineHoverX      = 0.f;
    bool  helpButtonHovered   = false;
    bool  helpOverlayOpen     = false;

    TeamBranding teamBranding{};
    std::array<ofImage, 2> teamLogos{};
    std::array<ofImage, 2> teamMarkerLogos{}; // Pre-filtered compact logos for smooth minimap rendering
    std::unordered_map<std::string, std::string> rosterNamesA; // Jersey -> ASCII short name for Team::A
    std::unordered_map<std::string, std::string> rosterNamesB; // Jersey -> ASCII short name for Team::B

    void   initRounds();
    // Load team logos & branding from team codes and optional auto-clustered jersey hex colors
    // (0u = unset, 0x000001..0xFFFFFF = RGB hex, kExplicitBlackHex = explicit #000000).
    void   setTeams(const std::string& groupA, const std::string& groupB,
                    std::uint32_t colorHexA = 0, std::uint32_t colorHexB = 0);
    double playheadNorm() const;      // 0..1 progress within the current round/segment

    // Two-tier macro-micro timeline helpers (auto-active for long / multi-quarter clips).
    bool   isLongTimeline() const {
        return realClip && (!quarters.empty() || durationSec > 180.0 || segments.size() > 12);
    }
    void   selectQuarter(int qIdx);
    void   zoomAround(double anchorSec, double factor);
    void   ensureTimeVisible(double tSec);
};

struct RealVideoView {
    const ofImage*     videoImg       = nullptr;
    const FrameTracks* rawFrame       = nullptr;
    const FrameTracks* displayFrame   = nullptr;
    const CourtModel*  courtModel     = nullptr;
    const Chalkboard*  chalkboard     = nullptr;
    bool                               showOverlay     = true;
    bool                               showLabels      = true;
    bool                               showMatchups    = false;
    const std::vector<MatchupLink>*    matchups        = nullptr; // Optional court-metre matchup links for floor overlay
    const std::vector<WhatIfOverride>* whatIfOverrides = nullptr; // Optional court-metre What-If ghost displacements
    FloorTunerParams                   tuner{};                   // Live tactical floor & occlusion visual parameters
    bool                               hudExpanded     = false;
    bool               hudHovered     = false;
    int                selectedTrack  = -1;
    int                secondaryTrack = -1;
    int                frameIndex     = 0;
    ChalkTool          chalkTool      = ChalkTool::Off;
    float              videoZoom      = 1.0f;            // Video viewport zoom [1.0, 3.0]
    glm::vec2          videoPanNorm{0.f, 0.f};           // Normalized pan offset in [-1, 1]
    std::string        osdText;       // Transient bottom-center action confirmation pill
    float              osdAlpha       = 0.f;

    bool        resultOk      = false;
    bool        calibTrusted  = false;
    std::string calibMode;
    std::string calibReason;
    float       calibScore    = 0.f;
    float       calibKpRmsPx  = 0.f;
    int         calibHeld     = 0;
    int         detections    = 0;
    int         onCourt       = 0;

    bool  analysing     = false;
    float progress      = 0.f;
    int   analysedCount = 0;
    int   totalFrames   = 0;
};

void drawTopBar(const Layout& L, const ShellState& st);
void drawVideoPanel(const Layout& L, const ShellState& st, const FrameTracks* frame, bool hasFrame);
// Draw the real video frame, player bounding boxes, jersey number pills, calibration badge, and Stage 1 progress bar.
void drawRealVideoPanel(const Layout& L, const ShellState& st, const RealVideoView& view);
void drawRoundHeader(const Layout& L, const ShellState& st, int validA, int validB);
void drawTimeline(const Layout& L, const ShellState& st);
// Draw the modal keyboard shortcut & workflow cheatsheet overlay when st.helpOverlayOpen is true.
void drawHelpOverlay(const Layout& L, const ShellState& st);
// Draw the neutral-carbon Import NBA Video / Link modal when st.importModalOpen is true.
void drawImportModal(const Layout& L, const ShellState& st);
// Draw the top-bar Clip Library dropdown menu when st.clipMenuOpen is true.
void drawClipLibraryMenu(const Layout& L, const ShellState& st);

// Geometry helpers shared between drawing and pointer interaction (screen pixels, top-left origin).
ofRectangle    videoLetterboxRect(const Layout& L);
// Clamp normalized pan offset to [-1, 1] (or {0, 0} when zoom <= 1.0).
glm::vec2      clampVideoPanNorm(float zoom, const glm::vec2& panNorm);
// Zoomed/panned video content rect in screen pixels anchored strictly over videoLetterboxRect(L) with zero exposed border.
ofRectangle    videoContentRect(const Layout& L, float zoom, const glm::vec2& panNorm);
// Zoom video around screenPt (screen px) by factor, clamping videoZoom to [1.0, 3.0] and keeping the video pixel under screenPt stationary.
void           zoomVideoAroundPoint(const Layout& L, ShellState& st, const glm::vec2& screenPt, float factor);
// Compact top-right zoom badge inside videoLetterboxRect(L); empty when st.videoZoom <= 1.01f.
ofRectangle    videoZoomBadgeRect(const Layout& L, const ShellState& st);
ofRectangle    videoHudRect(const Layout& L, bool expanded);
ofRectangle    topBarHelpRect(const Layout& L);
ofRectangle    topBarClipPillRect(const Layout& L, const ShellState& st);
// Visible clip rows inside the Clip Library dropdown (clamped by kClipMenuMaxVisible and window height).
int            clipMenuVisibleRows(const Layout& L, const ShellState& st);
// Adjust st.clipMenuScroll by deltaRows (negative = scroll up, positive = scroll down) and clamp to valid range.
void           scrollClipMenu(ShellState& st, int deltaRows);
// Viewport-aware overload that clamps st.clipMenuScroll using clipMenuVisibleRows(L, st).
void           scrollClipMenu(ShellState& st, const Layout& L, int deltaRows);
// Adjust st.clipMenuScroll so st.clipIndex is visible inside the dropdown window.
void           ensureClipMenuSelectionVisible(ShellState& st, const Layout& L);
ofRectangle    clipMenuRect(const Layout& L, const ShellState& st);
// Returns screen rect for real clip index 0..N-1 (empty if scrolled out of view) or N for pinned "+ IMPORT" footer.
ofRectangle    clipMenuRowRect(const Layout& L, const ShellState& st, int rowIndex);
// Returns -2 when menu closed, -1 when outside menu, -3 inside menu padding/scrollbar, 0..N-1 for clip row, N for "+ IMPORT".
int            hitTestClipMenu(const Layout& L, const ShellState& st, const glm::vec2& pt);
ofRectangle    topBarImportRect(const Layout& L, const ShellState& st);
ofRectangle    topBarImportCancelRect(const Layout& L, const ShellState& st);
// Top-bar clickable "VIEW LOG" button shown when !active && hasError && !logPath.empty(); empty otherwise.
ofRectangle    topBarImportLogRect(const Layout& L, const ShellState& st);
// Top-bar clickable "X" dismiss button shown when !active && hasError; empty otherwise.
ofRectangle    topBarImportDismissRect(const Layout& L, const ShellState& st);
// Screen rect for the top-bar status toast (clickable when st.savedPngPath is non-empty); empty when hidden.
ofRectangle    topBarToastRect(const Layout& L, const ShellState& st);
ofRectangle    helpModalRect(const Layout& L);
ofRectangle    helpCloseRect(const Layout& L);
ofRectangle    importModalRect(const Layout& L);
ImportModalHit hitTestImportModal(const Layout& L, const ShellState& st, const glm::vec2& pt);
ofRectangle    timelineStripRect(const Layout& L);
ofRectangle    timelineActiveStripRect(const Layout& L, const ShellState& st);
ofRectangle    timelineMacroRect(const Layout& L, const ShellState& st);
ofRectangle    timelineQuarterPillRect(const Layout& L, const ShellState& st, int pillIdx); // -1 = ALL, 0..N-1 = Qi
ofRectangle    timelineSkipCutRect(const Layout& L, const ShellState& st);
ofRectangle    timelineTransportRect(const Layout& L, int buttonIndex); // 0=prev, 1=play/pause, 2=next
ofRectangle    timelineTransportRect(const Layout& L, const ShellState& st, int buttonIndex);
ofRectangle    timelineSpeedRect(const Layout& L);
ofRectangle    timelineSpeedRect(const Layout& L, const ShellState& st);
// Screen rect for the compact LOOP toggle inside the timeline transport rail right of the speed button.
ofRectangle    timelineLoopRect(const Layout& L);
ofRectangle    timelineLoopRect(const Layout& L, const ShellState& st);
int            hitTestVideoPlayer(const Layout& L, const RealVideoView& view, const glm::vec2& pt);
int            hitTestTimelineSegmentLabel(const Layout& L, const ShellState& st, const glm::vec2& pt);
double         timelineTimeAtX(const Layout& L, const ShellState& st, float mouseX);
double         timelineMacroTimeAtX(const Layout& L, const ShellState& st, float mouseX);

} // namespace ui
} // namespace bv
