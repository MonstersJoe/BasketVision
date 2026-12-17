#pragma once

// FloorTunerParams -- Layer 1 POD parameters for live tactical floor & occlusion tuning.
//
// Coordinates and units:
//   - Spatial radii & distance thresholds (*M) are in court metres (m).
//   - Scale factors (*Scale, *Sens) are dimensionless positive multipliers.
//   - legOcclusionAlpha is normalized opacity in [0.0, 1.0].
//   - Pure C++ header with zero OpenCV/OpenGL/ui dependencies so both Layer 2
//     (SessionStore persistence) and Layer 5 (UI/rendering) share one contract.

#include <algorithm>
#include <cmath>

namespace bv {

struct FloorTunerParams {
    // Left column: Chalk, Snap & Floor Visual Scales
    float snapRadiusM         = 0.95f; // [0.30, 2.20] m
    float arrivalRadiusM      = 0.85f; // [0.25, 2.00] m
    float arrivalRingRadiusM  = 0.72f; // [0.30, 1.60] m
    float chalkWidthScale     = 1.00f; // [0.50, 2.00] x
    float haloOpacityScale    = 1.00f; // [0.20, 1.80] x

    // Right column: Guard Zones, Open Halos & Foreground Leg Occlusion
    float guardContestRadiusM = 1.50f; // [0.60, 3.00] m
    float openSpacingDistM    = 3.50f; // [1.80, 6.00] m
    float openCatchOuterM     = 1.10f; // [0.50, 2.20] m
    float legOcclusionAlpha   = 1.00f; // [0.00, 1.00]
    float legOcclusionSens    = 1.00f; // [0.40, 2.20] x

    static constexpr float kMinSnapRadiusM         = 0.30f;
    static constexpr float kMaxSnapRadiusM         = 2.20f;
    static constexpr float kMinArrivalRadiusM      = 0.25f;
    static constexpr float kMaxArrivalRadiusM      = 2.00f;
    static constexpr float kMinArrivalRingRadiusM  = 0.30f;
    static constexpr float kMaxArrivalRingRadiusM  = 1.60f;
    static constexpr float kMinChalkWidthScale     = 0.50f;
    static constexpr float kMaxChalkWidthScale     = 2.00f;
    static constexpr float kMinHaloOpacityScale    = 0.20f;
    static constexpr float kMaxHaloOpacityScale    = 1.80f;
    static constexpr float kMinGuardContestRadiusM = 0.60f;
    static constexpr float kMaxGuardContestRadiusM = 3.00f;
    static constexpr float kMinOpenSpacingDistM    = 1.80f;
    static constexpr float kMaxOpenSpacingDistM    = 6.00f;
    static constexpr float kMinOpenCatchOuterM     = 0.50f;
    static constexpr float kMaxOpenCatchOuterM     = 2.20f;
    static constexpr float kMinLegOcclusionAlpha   = 0.00f;
    static constexpr float kMaxLegOcclusionAlpha   = 1.00f;
    static constexpr float kMinLegOcclusionSens    = 0.40f;
    static constexpr float kMaxLegOcclusionSens    = 2.20f;

    static constexpr float kDefaultOpenInnerRatio  = 0.78f / 1.10f;
    static constexpr float kBaseLegDistSqThresh    = 3600.f;

    static float sanitizeField(float v, float defVal, float lo, float hi) {
        return std::isfinite(v) ? std::clamp(v, lo, hi) : defVal;
    }

    FloorTunerParams sanitized() const {
        const FloorTunerParams d{};
        FloorTunerParams out;
        out.snapRadiusM         = sanitizeField(snapRadiusM,         d.snapRadiusM,         kMinSnapRadiusM,         kMaxSnapRadiusM);
        out.arrivalRadiusM      = sanitizeField(arrivalRadiusM,      d.arrivalRadiusM,      kMinArrivalRadiusM,      kMaxArrivalRadiusM);
        out.arrivalRingRadiusM  = sanitizeField(arrivalRingRadiusM,  d.arrivalRingRadiusM,  kMinArrivalRingRadiusM,  kMaxArrivalRingRadiusM);
        out.chalkWidthScale     = sanitizeField(chalkWidthScale,     d.chalkWidthScale,     kMinChalkWidthScale,     kMaxChalkWidthScale);
        out.haloOpacityScale    = sanitizeField(haloOpacityScale,    d.haloOpacityScale,    kMinHaloOpacityScale,    kMaxHaloOpacityScale);
        out.guardContestRadiusM = sanitizeField(guardContestRadiusM, d.guardContestRadiusM, kMinGuardContestRadiusM, kMaxGuardContestRadiusM);
        out.openSpacingDistM    = sanitizeField(openSpacingDistM,    d.openSpacingDistM,    kMinOpenSpacingDistM,    kMaxOpenSpacingDistM);
        out.openCatchOuterM     = sanitizeField(openCatchOuterM,     d.openCatchOuterM,     kMinOpenCatchOuterM,     kMaxOpenCatchOuterM);
        out.legOcclusionAlpha   = sanitizeField(legOcclusionAlpha,   d.legOcclusionAlpha,   kMinLegOcclusionAlpha,   kMaxLegOcclusionAlpha);
        out.legOcclusionSens    = sanitizeField(legOcclusionSens,    d.legOcclusionSens,    kMinLegOcclusionSens,    kMaxLegOcclusionSens);
        return out;
    }

    bool isDefault(float eps = 1e-3f) const {
        const FloorTunerParams s = sanitized();
        const FloorTunerParams d{};
        return std::fabs(s.snapRadiusM         - d.snapRadiusM)         <= eps &&
               std::fabs(s.arrivalRadiusM      - d.arrivalRadiusM)      <= eps &&
               std::fabs(s.arrivalRingRadiusM  - d.arrivalRingRadiusM)  <= eps &&
               std::fabs(s.chalkWidthScale     - d.chalkWidthScale)     <= eps &&
               std::fabs(s.haloOpacityScale    - d.haloOpacityScale)    <= eps &&
               std::fabs(s.guardContestRadiusM - d.guardContestRadiusM) <= eps &&
               std::fabs(s.openSpacingDistM    - d.openSpacingDistM)    <= eps &&
               std::fabs(s.openCatchOuterM     - d.openCatchOuterM)     <= eps &&
               std::fabs(s.legOcclusionAlpha   - d.legOcclusionAlpha)   <= eps &&
               std::fabs(s.legOcclusionSens    - d.legOcclusionSens)    <= eps;
    }

    float openCatchInnerM() const {
        const float outer = sanitizeField(openCatchOuterM, 1.10f, kMinOpenCatchOuterM, kMaxOpenCatchOuterM);
        return outer * kDefaultOpenInnerRatio;
    }

    float legColorDistSqThresh() const {
        const float s = sanitizeField(legOcclusionSens, 1.00f, kMinLegOcclusionSens, kMaxLegOcclusionSens);
        return kBaseLegDistSqThresh / (s * s);
    }

    float scaleAlpha(float baseAlpha) const {
        const float g = sanitizeField(haloOpacityScale, 1.00f, kMinHaloOpacityScale, kMaxHaloOpacityScale);
        return std::clamp(baseAlpha * g, 0.f, 1.f);
    }
};

} // namespace bv
