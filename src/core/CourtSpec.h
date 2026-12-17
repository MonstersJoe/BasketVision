#pragma once

// CourtSpec -- Court dimensions and geometry specification (in metres).
// Parameters are defined in METRICS.md Appendix B; coordinate system in ARCHITECTURE.md §3.2.
//
// Court coordinate system (contract; do not change):
//   Origin = one corner of a baseline
//   X-axis = along the sideline, range [0, length]
//   Y-axis = along the baseline, range [0, width]
//   Units  = metres (float precision is sufficient)
//
// This module handles numerical parameters and geometry only: no calibration,
// no GL calls, and no exceptions. Failures return bool / empty output plus
// ofLogError("CourtSpec").

#include "ofConstants.h"
#include "ofRectangle.h"
#include "ofPolyline.h"

#include <string>
#include <vector>

namespace bv {

struct CourtSpec {
    // 8 required parameters from METRICS.md Appendix B (JSON required)
    float length             = 0.f;   // "length"              full court length (x)
    float width              = 0.f;   // "width"               full court width (y)
    float paintWidth         = 0.f;   // "paintWidth"          paint/key width (along y, centered)
    float paintDepth         = 0.f;   // "paintDepth"          paint/key depth (along x from baseline)
    float threeRadius        = 0.f;   // "threeRadius"         three-point arc radius (centered at rim)
    float cornerThreeDist    = 0.f;   // "cornerThreeDist"     corner three-point line distance from sideline (along y)
    float rimToBaseline      = 0.f;   // "rimToBaseline"       rim center to nearest baseline (along x)
    float centerCircleRadius = 0.f;   // "centerCircleRadius"  center circle radius

    // 9th parameter in Appendix B (optional in JSON, defaults to 1.25 m)
    // Free-throw circle radius is not listed separately: both FIBA and NBA match
    // the center circle radius, so geometry reuses centerCircleRadius.
    float restrictedRadius   = 1.25f; // "restrictedAreaRadius" restricted-area arc radius

    // Optional display name ("name"), annotation only, unused in geometry.
    std::string name;

    float     halfLength() const { return 0.5f * length; }
    float     halfWidth()  const { return 0.5f * width; }
    glm::vec2 center()     const { return {halfLength(), halfWidth()}; }

    // Floor projection of rim center. farEnd == false selects the x near 0 end.
    glm::vec2 hoopCenter(bool farEnd) const;

    // Checks geometric consistency; validationError() returns a human-readable reason on failure.
    bool        isUsable() const { return validationError().empty(); }
    std::string validationError() const;

    // Load from JSON. On failure returns false and leaves *this unchanged.
    bool loadFromJson(const std::string& jsonPath);
};

// Build court polylines in metres from spec (for UI / tactical board; no GL calls).
// Stable order: baselines (left/right) -> sidelines (bottom/top) -> half-court line
//   -> paint boxes (left/right) -> free-throw circles (left/right)
//   -> restricted-area arcs (left/right) -> center circle -> three-point lines (left/right).
// Circles/arcs explicitly repeat the start vertex at the end (not relying on ofPolyline::close()).
// All vertices lie inside [0, length] x [0, width]; invalid specs clear out and log an error.
void buildCourtLines(const CourtSpec& spec, std::vector<ofPolyline>& out);

} // namespace bv
