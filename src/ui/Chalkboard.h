#pragma once

// Chalkboard -- Bidirectional court-metre tactical drawing board (ADR-0006).
//
// Coordinates and units:
//   - All strokes are stored in court metres (m) inside [0, length] x [0, width].
//   - Arrowhead wings (0.45 m), screen T-bars (0.90 m), pass dashes (0.55 m),
//     and zone circles (32-vertex polygons) are expanded in court metres so
//     perspective foreshortening is automatically exact when projected onto the
//     broadcast video floor via CourtModel::courtToImage().
//   - Each stroke is scoped to [startFrame, endFrame] (defaulting to the active
//     calibrated shot segment) and automatically hides on cutaway/untrusted frames
//     in the video view while remaining visible on the 2D tactical board.

#include "ofMain.h"

#include "core/CourtModel.h"
#include "core/FloorTunerParams.h"
#include "core/Types.h"
#include "ui/Theme.h"

#include <functional>
#include <vector>

namespace bv {
namespace ui {

enum class ChalkTool {
    Off        = 0,
    RunArrow   = 1, // Solid off-ball cut / drive arrow
    PassArrow  = 2, // Dashed pass arrow
    ScreenBar  = 3, // Solid shaft + perpendicular T-bar screen symbol
    ZoneCircle = 4  // Circular floor highlight zone
};

struct ChalkStroke {
    ChalkTool tool          = ChalkTool::RunArrow;
    glm::vec2 startM{0.f, 0.f};           // Start point in court metres
    glm::vec2 endM{0.f, 0.f};             // End point (or edge point for ZoneCircle) in court metres
    int       startFrame    = 0;          // Inclusive visibility start frame
    int       endFrame      = 0;          // Inclusive visibility end frame
    Team      colorTeam     = Team::Unknown; // Unknown renders in high-contrast tactical warn amber
    int       anchorStartId = -1;         // Optional Track::selectionId() bound to stroke start (< 0 = unanchored)
    int       anchorEndId   = -1;         // Optional Track::selectionId() bound to stroke end for PassArrow (< 0 = unanchored)
};

// Dynamic per-frame resolution of a ChalkStroke (court metres) after applying active player anchors.
struct ResolvedChalkStroke {
    ChalkStroke stroke{};
    bool        startAnchored = false;
    bool        endAnchored   = false;
    bool        arrived       = false;
};

class Chalkboard {
public:
    static constexpr float kSnapRadiusM     = 0.95f;
    static constexpr float kArrivalRadiusM  = 0.85f;
    static constexpr float kArrivalRingRadM = 0.72f;

    using ResolvedChalkStroke = bv::ui::ResolvedChalkStroke;
    using CourtProjector      = std::function<glm::vec2(const glm::vec2& courtM)>;
    using SegmentSink         = std::function<void(const glm::vec2& aScreen, const glm::vec2& bScreen, float widthScale)>;
    using ZonePolySink        = std::function<void(const std::vector<glm::vec2>& clippedPoly)>;

    static bool    strokeActiveAt(const ChalkStroke& s, int frameIndex);
    static ofColor strokeColor(const ChalkStroke& s, const TeamBranding& branding);

    // Resolve optional player anchors against frame (court metres); falls back to stored endpoints when frame is null
    // or an anchored track is unavailable. Sets arrived for anchored RunArrow/ScreenBar within arrivalRadiusM.
    static ResolvedChalkStroke resolveStroke(const ChalkStroke& st, const FrameTracks* frame,
                                             float arrivalRadiusM = kArrivalRadiusM);

    // Return the closest eligible (onCourt || replayEstimated, finite courtM) Track::selectionId() within maxDistM (m)
    // of courtPt (m), excluding excludeSelectionId; returns -1 if none match.
    static int findSnapPlayer(const FrameTracks& frame, const glm::vec2& courtPt,
                              float maxDistM = kSnapRadiusM, int excludeSelectionId = -1);

    // Effective stroke display color; uses pal().calibOk for arrived uncolored RunArrow/ScreenBar strokes.
    static ofColor resolvedStrokeColor(const ResolvedChalkStroke& r, const TeamBranding& branding);

    // GL-free court-metre stroke geometry expander: projects arrows, pass dashes,
    // screen T-bars, and 32-gon zone circles through `project`, clips against `clipRect`,
    // and emits screen-space primitives to `onSegment` / `onZonePoly`.
    static void emitProjectedStroke(const ChalkStroke& st, const ofRectangle& clipRect,
                                    const CourtProjector& project,
                                    const SegmentSink& onSegment,
                                    const ZonePolySink& onZonePoly);

    ChalkTool   tool() const { return tool_; }
    void        setTool(ChalkTool t) { tool_ = t; cancelStroke(); }
    ChalkTool   cycleTool();
    static const char* toolName(ChalkTool t);

    // Interactive stroke lifecycle (coordinates in court metres; optional anchor IDs use Track::selectionId()).
    void beginStroke(const glm::vec2& startM, int startFrame, int endFrame,
                     Team colorTeam = Team::Unknown, int anchorStartId = -1);
    void updateStroke(const glm::vec2& endM, int anchorEndId = -1);
    void endStroke();
    void cancelStroke();
    bool isDrawing() const { return drawing_; }
    int  previewAnchorStartId() const { return drawing_ ? preview_.anchorStartId : -1; }
    int  previewAnchorEndId()   const { return drawing_ ? preview_.anchorEndId   : -1; }

    // Programmatic insertion (for tests and CLI --card showcase mode).
    void addStroke(const ChalkStroke& stroke);

    // Undo the most recent stroke visible at currentFrame (or global back if none match).
    bool undo(int currentFrame);
    // Clear all strokes visible at currentFrame.
    void clearAtFrame(int currentFrame);
    void clearAll();

    int countAtFrame(int frameIndex) const;
    const std::vector<ChalkStroke>& strokes() const { return strokes_; }

    // Render all strokes active at frameIndex onto any 2D surface via a court->screen projector (screen px).
    // Optional frame resolves dynamic player anchors; optional outBounds accumulates rendered screen-space bounds (px).
    void drawProjected(const ofRectangle& clipRect, const CourtProjector& project,
                       float lineWidth, float alpha, int frameIndex,
                       const TeamBranding& branding,
                       const FrameTracks* frame = nullptr,
                       ofRectangle* outBounds = nullptr,
                       const FloorTunerParams* tuner = nullptr) const;

    // Convenience: project court-metre strokes directly onto the calibrated video floor (screen px).
    // Optional frame resolves dynamic player anchors; optional outBounds accumulates rendered screen-space bounds (px).
    void drawOnVideoFloor(const ofRectangle& letterboxRect, float srcWidth, float srcHeight,
                          const CourtModel& model, int frameIndex,
                          const TeamBranding& branding, float scale = 1.f,
                          const FrameTracks* frame = nullptr,
                          ofRectangle* outBounds = nullptr,
                          const FloorTunerParams* tuner = nullptr) const;

private:
    void drawOneStroke(const ChalkStroke& st, const ofRectangle& clipRect,
                       const CourtProjector& project, float lineWidth, float alpha,
                       const TeamBranding& branding,
                       const FrameTracks* frame,
                       ofRectangle* outBounds, bool& hasBounds,
                       const FloorTunerParams& tuner) const;

    ChalkTool                tool_    = ChalkTool::Off;
    bool                     drawing_ = false;
    ChalkStroke              preview_{};
    std::vector<ChalkStroke> strokes_{};
};

} // namespace ui
} // namespace bv
