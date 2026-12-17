#pragma once

// MinimapView -- Tactical board (top-down minimap), UI_SPEC sec. 4
//
// By default renders only the court, team markers, numbers, and selection ring.
// Clicking a player shows their trail; selecting AREA draws team convex hulls.
// In diagnostic mode, overlays the camera's visible court footprint.
// Aspect ratio: true court proportions without stretching, fit-by-min-side + centered (sec. 4.3).
// Orientation: fixed (never rotates with attack direction); only the top-left arrow flips.

#include "ofMain.h"

#include "analysis/TacticalAnalyzer.h"
#include "core/CourtSpec.h"
#include "core/FloorTunerParams.h"
#include "core/Types.h"

#include "Chalkboard.h"
#include "Layout.h"
#include "Theme.h"

#include <array>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bv {
namespace ui {

struct MinimapScene {
    const FrameTracks* frame = nullptr;
    TeamMetrics        teamA{};
    TeamMetrics        teamB{};
    bool               aValid = false;
    bool               bValid = false;
    TeamBranding       teamBranding{};
    const std::array<ofImage, 2>* teamLogos = nullptr; // Optional pre-loaded [Team::A, Team::B] badge logos

    std::vector<glm::vec2> cameraFootprint;

    int  selectedTrackId  = -1;
    int  secondaryTrackId = -1;
    int  hoveredTrackId   = -1;
    int  currentFrame     = -1;
    bool showArea         = false;
    bool showMatchups     = false;
    bool cutaway          = false;
    bool drawLabels       = true;
    bool realReplay       = false;
    bool whatIfActive     = false;
    Team offenseTeam      = Team::Unknown;
    int  attackHalf       = -2; // -2 = legacy/synthetic (use attacksPositiveX_), -1 = transition/cutaway (omit arrow), 0 = left [0, L/2), 1 = right [L/2, L]

    const std::vector<MatchupLink>*    matchups        = nullptr;
    const std::vector<WhatIfOverride>* whatIfOverrides = nullptr;
    const Chalkboard*                  chalkboard      = nullptr;
    const std::unordered_map<std::string, std::string>* rosterNamesA = nullptr; // Optional jersey -> ASCII short name
    const std::unordered_map<std::string, std::string>* rosterNamesB = nullptr; // Optional jersey -> ASCII short name
    FloorTunerParams                                    tuner{};
};

class MinimapView {
public:
    // Recomputable geometry for self-tests and hit-testing (independent of draw call order)
    struct Geom {
        ofRectangle block;       // Tactical board rect from sec. 3
        ofRectangle courtArea;   // Usable region below the header row
        ofRectangle courtRect;   // Actual court draw rect (14x15 m scaled proportionally + centered)
        float       fit   = 1.f; // Pixels per metre (px/m)
        float       scale = 1.f; // Design units -> screen pixels
    };

    void setup(const CourtSpec& spec, bool attacksPositiveX, CourtMotionLimits motion = {});
    void setAttacksPositiveX(bool v) { attacksPositiveX_ = v; }
    bool attacksPositiveX() const { return attacksPositiveX_; }

    // Resolves top-right tactical board arrow direction from MinimapScene::attackHalf:
    //   0 -> -1 (left half-court, points toward x = 0)
    //   1 -> +1 (right half-court, points toward x = L)
    //  -1 ->  0 (transition / cutaway / unknown; arrow omitted)
    //  -2 -> +1 / -1 from attacksPositiveX_ (legacy / synthetic default)
    // Note: attacksPositiveX_ remains reserved exclusively for MetricEngine unrotation in drawHull().
    int  resolveAttackDirection(int attackHalf) const;

    // Viewport window. Defaults to full court (see setup); setViewHalf is only used when pressing F to focus.
    void setViewFull();
    void setViewHalf(int half);
    int  viewHalf() const { return half_; }
    bool isFullCourt() const { return fullCourt_; }

    // t is video time in seconds; segment is the start frame of the current calibrated shot.
    // Seeking backward or switching shots clears trail history.
    void ingest(const FrameTracks& f, double t, int segment = 0);
    void clearTrails();

    // Synchronizes ioFrame (court metres, [0, length] x [0, width]) with the stabilized
    // confirmed display markers (including short Death-Grace holds) and debounced,
    // adaptively 1-Euro smoothed ball from the latest ingest() at matching ioFrame.timeSec.
    void applyDisplayPositions(FrameTracks& ioFrame) const;

    // Stabilizes inferred offense team during transition segments (when segmentOffense is Unknown)
    // so GUARD overlay links and OPEN halos do not flip between teams on single-frame jitter.
    Team resolveGuardOffense(Team segmentOffense, Team frameInferredOffense,
                             double t, bool allowTemporalHysteresis);

    // Applies sticky defender pairing and Schmitt-trigger hysteresis to GUARD matchup links
    // (court metres, seconds) so dashed guard lines and yellow OPEN rings do not chatter.
    void stabilizeMatchups(std::vector<MatchupLink>& ioMatchups,
                           const FrameTracks& frame,
                           double t,
                           float openThresholdM,
                           bool allowTemporalHysteresis);

    // Returns true if selectionId is a confirmed display marker (or during initial shot frames).
    bool isHullEligible(int selectionId) const;

    void      draw(const Layout& L, const MinimapScene& sc);
    Geom      computeGeom(const Layout& L) const;
    glm::vec2 courtToScreen(const Geom& g, const glm::vec2& courtM) const;
    // Inverse mapping from screen pixels inside courtRect back to court metres.
    glm::vec2 screenToCourt(const Geom& g, const glm::vec2& screen) const;
    int       hitTest(const Geom& g, const glm::vec2& screen, const FrameTracks& f,
                      const std::vector<WhatIfOverride>* overrides = nullptr) const;

    // Geometry used by the most recent draw() call (available for diagnostics/tests)
    const Geom& lastGeom() const { return last_; }
    const std::vector<ofPolyline>& courtLines() const { return courtLines_; }
    float       viewLenM() const { return viewLen_; }
    float       viewWidM() const { return viewWid_; }

    // Returns true when the latest ingested ball is active (confirmed or held in grace).
    bool        hasDisplayBall() const { return ballState_.confirmed && ballState_.hasLast; }
    // Provenance tier of the currently active display ball.
    BallSource  displayBallSource() const { return ballState_.source; }
    // Track::selectionId() of the anchored carrier during CarrierHold, or -1 otherwise.
    int         displayBallCarrierId() const { return ballState_.carrierSelectionId; }
    // Smoothed or carrier-anchored ball position in court metres ([0, length] x [0, width]).
    glm::vec2   displayBallCourtM() const { return ballState_.lastBall.courtM; }
    // Resolves rendered ball court position in court metres ([0, length] x [0, width]) for sc,
    // including CarrierHold carrier anchoring and What-If overrides. Returns false if hidden.
    bool        resolveBallCourtM(const Geom& g, const MinimapScene& sc, glm::vec2& outCourtM,
                                  BallSource* outSource = nullptr) const;

    static constexpr float kTrailSeconds     = 3.0f;
    static constexpr float kLostRadiusSec    = 2.0f;
    static constexpr float kDotRadius        = 9.0f;
    static constexpr float kLostRadius       = 5.f;
    static constexpr float kSelectRadius     = 13.5f;
    static constexpr float kLabelGap         = 4.f;
    static constexpr float kCarrierHaloPad   = 3.5f; // Outer amber possession halo offset beyond dot radius (px at 1600x900)
    static constexpr float kCarrierPipRadius = 3.8f; // Tucked orange pip radius for CarrierHold (px at 1600x900)
    static constexpr int   kHullWarmupFrames = 6;

private:
    struct TrailPoint {
        double    t = 0.0;
        glm::vec2 m{0.f, 0.f};
    };
    struct Trail {
        Team                    team = Team::Unknown;
        std::deque<TrailPoint>  pts;
    };
    struct FilterConfig {
        float  minCutoffXHz         = 1.8f;   // X-axis baseline low-pass cutoff (Hz)
        float  speedBetaX           = 0.85f;  // X-axis speed-adaptive cutoff slope
        float  derivCutoffXHz       = 1.6f;   // X-axis derivative cutoff (Hz)
        float  maxDispXMps          = 10.5f;  // X-axis max per-step speed cap (m/s)
        float  minCutoffYHz         = 0.85f;  // Y-axis baseline cutoff to damp 2.5-3.5 Hz gait bobbing (Hz)
        float  derivCutoffYHz       = 0.80f;  // Y-axis trend derivative cutoff so sinusoidal stride vy cancels (Hz)
        float  velDeadbandYMps      = 0.55f;  // Y-axis velocity deadband before raising cutoff (m/s)
        float  speedBetaY           = 1.35f;  // Y-axis cutoff slope above deadband for genuine lateral cuts
        float  maxDispYMps          = 8.5f;   // Y-axis max per-step speed cap without fixed per-frame slack (m/s)
        float  handoffRadiusM       = 1.0f;   // Max distance to inherit smoothed state on same-team ID switch (m)

        // Display lifecycle stabilization (anti-flicker, anti-teleport, 5-man seat stickiness)
        double birthConfirmSec       = 0.10;  // Continuous presence required to show a new marker when seat is open (s)
        int    birthMinFrames        = 4;     // Min consecutive frames to confirm a new marker
        int    birthMinVisible       = 2;     // Min visible (non-gap) observations required before birth
        double swapConfirmSec        = 0.16;  // Stronger confirmation required to evict a grace-held incumbent at maxPerTeam (s)
        int    swapMinFrames         = 6;     // Min consecutive frames required to swap a full team's 5th seat
        int    swapMinVisible        = 4;     // Min visible observations required to swap a full team's 5th seat
        double shotInstantWindowSec  = 0.10;  // Initial window after shot cut / seek where visible markers appear immediately (s)
        double deathGraceSec         = 0.22;  // Hold duration for confirmed markers across brief drop-outs / cap swaps (s)
        float  teleportJumpM         = 1.15f; // Minimum raw-input jump distance treated as ID-collision glitch (m)
        int    teleportConfirmFrames = 4;     // Consecutive spatially consistent frames required to accept a large re-anchor
        float  teleportClusterM      = 0.85f; // Spatial clustering radius for pending re-anchor candidate (m)
        int    maxPerTeam            = 5;     // Max simultaneous confirmed markers per team (basketball prior)

        // Ball and GUARD matchup anti-flicker
        int    ballBirthFrames           = 3;     // Consecutive ball frames required before showing after a gap
        double ballDeathGraceSec         = 0.24;  // Hold duration for ball across brief drop-outs (s)
        float  ballGraceCarrierRadiusM   = 1.05f; // Max ball-to-player distance to bind carrier for grace follow (m)
        float  ballGraceCarrierMarginM   = 0.15f; // Min distance advantage over 2nd-nearest player for unique carrier lock (m)
        float  ballTeleportSpeedMps      = 32.0f; // Max instantaneous ball speed before requiring jump confirmation (m/s)
        float  ballTeleportSlackM        = 1.8f;  // Base slack for sudden ball jumps (m)
        int    ballTeleportConfirmFrames = 2;     // Consecutive consistent frames required to accept an unphysical ball jump
        float  ballTeleportClusterM      = 1.6f;  // Spatial clustering radius for pending ball re-anchor (m)
        float  ballMinCutoffHz           = 4.5f;  // Ball adaptive 1-Euro baseline cutoff (Hz)
        float  ballSpeedBeta             = 0.65f; // Ball adaptive 1-Euro speed-to-cutoff slope (Hz per m/s)
        float  ballDerivCutoffHz         = 2.0f;  // Ball adaptive 1-Euro velocity derivative cutoff (Hz)
        float  guardSwitchMarginM        = 0.35f; // Distance margin a new defender must beat previous defender by (m)
        float  openLookHystM         = 0.35f; // Hysteresis band below openThresholdM to clear yellow OPEN halo (m)
        double openLookMinHoldSec    = 0.18;  // Minimum hold duration once yellow OPEN halo lights up (s)
        int    openLookBirthFrames   = 4;     // Consecutive frames above openThresholdM before lighting OPEN halo
        int    offenseFlipFrames     = 10;    // Consecutive frames required to flip inferred transition offense team
    };

    struct DisplayMarker {
        Track                lastTrack{};
        glm::vec2            pos{0.f, 0.f};
        glm::vec2            prevInput{0.f, 0.f};
        glm::vec2            lastRawInput{0.f, 0.f};
        glm::vec2            vel{0.f, 0.f};
        std::array<float, 3> rawHistY{0.f, 0.f, 0.f};
        double               lastSeenT = -1.0;
        double               ageSec    = 0.0;
        double               missingSec = 0.0;
        glm::vec2            pendingJumpPos{0.f, 0.f};
        int                  pendingJumpFrames = 0;
        int                  labelSide = 0;   // +1 right of dot, -1 left of dot, 0 unset
        int                  continuousFrames = 1;
        int                  visibleFrames    = 0;
        bool                 confirmed        = false;
    };

    struct BallFilterState {
        bool       confirmed          = false;
        bool       hasLast            = false;
        int        seenFrames         = 0;
        double     missingSec         = 0.0;
        glm::vec2  pendingJumpPos{0.f, 0.f};
        int        pendingJumpFrames  = 0;
        glm::vec2  smoothPos{0.f, 0.f};
        glm::vec2  prevInput{0.f, 0.f};
        glm::vec2  vel{0.f, 0.f};
        bool       filterInit         = false;
        BallSource source             = BallSource::Measured;
        int        carrierSelectionId = -1;
        int        lastCarrierSid     = -1;
        glm::vec2  lastCarrierOffsetM{0.f, 0.f};
        ReplayBall lastBall{};
    };

    struct MatchupFilterState {
        int    defenseId     = -1;
        bool   openActive    = false;
        int    openUpFrames  = 0;
        double openChangedT  = -1.0;
        double lastSeenT     = -1.0;
    };

    struct PlayerBoardGeom {
        glm::vec2 courtPos{0.f, 0.f};
        glm::vec2 screenPos{0.f, 0.f};
        float     radius    = 0.f;
        float     hitRadius = 0.f;
        bool      lost      = false;
    };

    struct ResolvedBallDisplay {
        bool       visible    = false;
        BallSource source     = BallSource::Measured;
        glm::vec2  courtPos{0.f, 0.f};
        glm::vec2  screenPos{0.f, 0.f};
        glm::vec2  pipScreenPos{0.f, 0.f};
        float      carrierR   = 0.f;
        bool       hasCarrier = false;
    };

    glm::vec2 resolveStabilizedCourtPos(const MinimapScene& sc, int selectionId,
                                        const glm::vec2& fallback) const;
    bool resolvePlayerBoardGeom(const Geom& g, const Track& tr, double frameTimeSec,
                                const std::vector<WhatIfOverride>* overrides,
                                bool useDisplayMarkers, int hoveredTrackId,
                                PlayerBoardGeom& out) const;
    bool resolveBallDisplay(const Geom& g, const MinimapScene& sc, ResolvedBallDisplay& out) const;

    void rebuildStaticCourtCache(const Geom& g) const;
    void drawHeader(const Geom& g, const MinimapScene& sc, const ResolvedBallDisplay& rb) const;
    void drawCourtSurface(const Geom& g) const;
    void drawCourtLines(const Geom& g) const;
    void drawPaint(const Geom& g) const;
    void drawHoops(const Geom& g) const;
    void drawHull(const Geom& g, const TeamMetrics& tm, Team team, bool valid,
                  const TeamBranding& branding) const;
    void drawTrail(const Geom& g, const MinimapScene& sc) const;
    void drawCamera(const Geom& g, const MinimapScene& sc) const;
    void drawMatchups(const Geom& g, const MinimapScene& sc) const;
    void drawSelectedPairLink(const Geom& g, const MinimapScene& sc) const;
    void drawWhatIfGhosts(const Geom& g, const MinimapScene& sc) const;
    void drawCarrierHaloUnder(const Geom& g, const ResolvedBallDisplay& rb) const;
    void drawPlayers(const Geom& g, const MinimapScene& sc, const ResolvedBallDisplay& rb) const;
    void drawBall(const Geom& g, const MinimapScene& sc, const ResolvedBallDisplay& rb) const;
    void drawAttackArrow(const Geom& g, const MinimapScene& sc) const;
    void drawPlayerInspector(const Geom& g, const MinimapScene& sc) const;

    std::vector<glm::vec2> courtToScreenPoly(const Geom& g, const std::vector<glm::vec2>& pts) const;
    glm::vec2              attackFrameToCourt(const glm::vec2& p, bool attacksPositiveX) const;

    CourtSpec               spec_{};
    FilterConfig            filterCfg_{};
    bool                    specLoaded_      = false;
    bool                    attacksPositiveX_ = true;
    int                     half_            = 1;      // Currently displayed half (valid in half-court view)
    bool                    fullCourt_       = true;   // true = draw full court
    float                   viewLen_         = 14.f;   // Displayed court length (along x, m)
    float                   viewWid_         = 15.f;   // Displayed court width (along y, m)
    float                   viewX0_          = 14.f;   // Start x of displayed region in court coordinates (m)
    std::vector<ofPolyline> courtLines_{};             // Metric court polylines from buildCourtLines()
    mutable ofVboMesh       courtBgVbo_{};             // Cached static parquet hardwood + apron + vignette + paint (GL_TRIANGLES)
    mutable ofVboMesh       courtLineVbo_{};           // Cached static quad-ribbon court markings + hashes + hoops (GL_TRIANGLES)
    mutable ofMesh          dynamicLinesMesh_{};       // Reusable scratch mesh for batched trails/matchups/vectors
    mutable ofMesh          dynamicTrisMesh_{};        // Reusable scratch mesh for batched ribbons/chevrons/ball comet
    mutable std::vector<glm::vec2>   aliveScratch_{};
    mutable std::vector<std::size_t> drawOrderScratch_{};
    mutable std::vector<ofRectangle> placedScratch_{};
    mutable ofRectangle     cachedCourtRect_{};
    mutable ofRectangle     cachedCourtArea_{};
    mutable float           cachedFit_       = -1.f;
    mutable float           cachedScale_     = -1.f;
    mutable float           cachedViewX0_    = -1.f;
    mutable float           cachedViewLen_   = -1.f;
    mutable bool            cachedCourtMeshValid_ = false;
    std::unordered_map<int, Trail> trails_{};
    std::deque<TrailPoint>  ballTrail_{};
    mutable std::unordered_map<int, DisplayMarker> displayMarkers_{};
    std::unordered_set<int> presentKeys_{};
    BallFilterState         ballState_{};
    std::unordered_map<int, MatchupFilterState> matchupStates_{};
    Team                    stickyOffenseTeam_    = Team::Unknown;
    Team                    pendingOffenseTeam_   = Team::Unknown;
    int                     pendingOffenseFrames_ = 0;
    double                  lastMatchupTime_      = -1.0;
    CourtMotionLimits       motion_{};
    double                  lastTime_ = -1.0;
    double                  shotElapsedSec_ = 0.0;
    int                     segment_ = -1;
    int                     shotIngestCount_ = 0;
    Geom                    last_{};
};

} // namespace ui
} // namespace bv
