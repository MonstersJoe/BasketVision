#pragma once

// SyntheticScene -- Synthetic data source (independent of detection/tracking/calibration)
//
// Provides simulated analysis output for the UI skeleton:
//   - 10 players moving along circles at constant angular velocity (5 per team),
//     with positions defined solely in court metres
//   - Calls the real MetricEngine every frame to compute TeamMetrics (never fabricated in UI)
//   - Image pixel coordinates are projected via a synthetic homography (court -> image)
//     for the video panel overlay
//   - The camera FOV quad follows UI_SPEC §4.4: the four image corners are
//     back-projected onto the court plane via CourtModel::imageToCourt()
//
// When switching to real data, replace frameAt() with TrackStore::at(i); teamMetrics() stays unchanged.

#include "ofMain.h"

#include "analysis/MetricEngine.h"
#include "core/CourtModel.h"
#include "core/CourtSpec.h"
#include "core/Types.h"

#include <array>
#include <memory>
#include <string>

namespace bv {
namespace ui {

enum class Scenario {
    Normal   = 0,   // Normal operation: all 10 players visible, both teams valid
    Occluded = 1,   // 2 occluded players + 1 lost player
    Invalid  = 2,   // Team A valid count too low (2 < 3); metrics invalid
};

const char* scenarioName(Scenario s);

class SyntheticScene {
public:
    bool setup(const std::string& courtSpecPath);
    bool ready() const { return engine_ != nullptr; }

    const CourtSpec& spec() const { return spec_; }
    bool             attacksPositiveX() const { return attacksPositiveX_; }
    float            fps() const { return fps_; }

    // Reset MetricEngine cross-frame accumulators (distanceCovered)
    void resetAccumulators();

    // Pure function: synthetic frame at timestamp t (includes box / footPx for video overlay)
    FrameTracks frameAt(double t, Scenario sc) const;

    // Forward to MetricEngine (the sole allowed source of metric values for the UI)
    TeamMetrics teamMetrics(const FrameTracks& f, Team t) const;

    // Whether team t attacks toward +x (opposite for Team A and Team B)
    bool attacksPositiveFor(Team t) const {
        return (t == Team::A) ? attacksPositiveX_ : !attacksPositiveX_;
    }

    // Court metres -> image pixels (1920 x 1080). Uses CourtModel::courtToImage();
    // no separate transform is implemented on the UI side (ARCHITECTURE §3.1).
    glm::vec2   courtToImage(const glm::vec2& m) const;
    ofRectangle imageBoxFor(const glm::vec2& footM) const;

    // Camera FOV quad (court metres): back-projection of the four image corners
    const std::array<glm::vec2, 4>& cameraQuad() const { return quad_; }
    bool                            cameraReady() const { return cameraReady_; }
    float                           reprojectionErrorMeters() const { return reproj_; }
    int                             cameraControlPoints() const { return nCtrl_; }

    // Nominal synthetic image resolution (used for video-panel letterboxing)
    static constexpr float kImageW = 1920.f;
    static constexpr float kImageH = 1080.f;

private:
    bool buildCamera();

    CourtSpec                     spec_{};
    std::unique_ptr<MetricEngine> engine_;
    CourtModel                    camera_{};
    bool                          attacksPositiveX_ = true;
    float                         fps_              = 60.f;

    std::array<glm::vec2, 4> quad_{};
    bool                     cameraReady_ = false;
    float                    reproj_      = -1.f;
    int                      nCtrl_       = 0;
};

} // namespace ui
} // namespace bv
