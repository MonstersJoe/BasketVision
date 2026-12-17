#pragma once

// CourtModel -- Homography calibration between image pixels and court metres.
// Public signatures are part of the ARCHITECTURE.md §5.1 contract; do not alter.
//
// Conventions:
//   - At least 4 point pairs (T-012: accepts >= 4, solves exact or least-squares)
//   - No GL calls, no exceptions; failures return false + ofLogError("CourtModel")
//   - Inversion failure / degenerate points / inconsistent winding -> reject;
//     never silently return an invalid matrix
//
// reprojectionErrorMeters() computes the leave-one-out (LOO) RMS error:
//   For each control point i:
//     Fit an image->court homography G_i using the remaining N-1 point pairs,
//     project point i's pixel coordinates through G_i back to the court, and
//     measure distance e_i against its annotated court coordinates (in metres);
//   Returns sqrt(mean(e_i^2)) in metres.
//
//   !! Requires N >= 5. Four point pairs consume all 8 degrees of freedom of a
//      homography (2 equations per pair), so an exact H passes through all 4
//      points and LOO residuals are trivially 0 -- mathematically undefined.
//      When N < 5, this method returns -1.f (unknown/unavailable). Callers
//      must treat negative values as "metric unavailable", never as "zero error".
//      See the T-012 handoff report for details.

#include "CourtSpec.h"
#include "Types.h"

#include <string>
#include <vector>

namespace bv {

class CourtModel {
public:
    // ARCHITECTURE.md §5.1 contract (signatures must not change)
    bool loadSpec(const std::string& jsonPath);
    bool setControlPoints(const std::vector<CourtPoint>& pts);
    bool isCalibrated() const;

    glm::vec2 imageToCourt(const glm::vec2& px) const;
    glm::vec2 courtToImage(const glm::vec2& m) const;

    float            reprojectionErrorMeters() const;   // < 0 -> unavailable (see file header)
    const CourtSpec& spec() const;

    void                            buildGeometry();
    const std::vector<ofPolyline>&  lines() const;

    // Extension beyond contract: directly set a 3x3 court->image homography
    // Purpose: camera motion tracking. Pipeline propagates the anchor-frame
    // homography to the current frame via ORB without re-solving DLT each frame.
    // h is row-major, mapping court(m) -> image(px).
    // Internally inverts to image->court; since no control points are provided,
    // reprojectionErrorMeters() is set to -1 (unknown) rather than faking a small error.
    // Returns false on failure (including singular matrices) without altering current state.
    bool setCourtToImage(const double h[9]);

    // Populate court specification and metric line polylines from an already-loaded CourtSpec
    // without re-reading the JSON file from disk. Preserves existing homography calibration.
    bool setSpec(const CourtSpec& spec);

    // Copy homography calibration state from `other` without overwriting `spec_` or `lines_`.
    void copyCalibrationFrom(const CourtModel& other);

private:
    CourtSpec spec_{};
    bool      specLoaded_ = false;

    bool                    calibrated_ = false;
    double                  H_[9]{};      // court(m) -> image(px), row-major
    double                  Hinv_[9]{};   // image(px) -> court(m)
    float                   looRms_ = -1.f;

    std::vector<ofPolyline> lines_;
};

} // namespace bv
