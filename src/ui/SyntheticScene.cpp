#include "SyntheticScene.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bv {
namespace ui {
namespace {

constexpr float kTwoPi = 6.28318530718f;

// Team A: circular orbit around (21.0, 7.5), radius 5.1 m, counterclockwise
// Team B: circular orbit around (22.7, 7.5), radius 3.3 m, clockwise (slightly faster)
// Both teams stay in the right half-court x in [14, 28], which the half-court minimap displays.
constexpr float kACenterX = 21.0f;
constexpr float kBCenterX = 22.7f;
constexpr float kCenterY  = 7.5f;
constexpr float kARadius  = 5.1f;
constexpr float kBRadius  = 3.3f;
constexpr float kOmegaA   = 0.30f;    // rad/s
constexpr float kOmegaB   = -0.45f;   // rad/s
constexpr float kJitter   = 0.35f;    // Fixed per-player radial offset so the convex hull is not a regular pentagon

// Lost-track threshold: UI_SPEC §4.2 "lost > 2s -> radius shrinks to 5px"
constexpr float kLostVisSec = 3.4f;

int trackIdFor(int teamIdx, int i) { return (teamIdx == 0 ? 100 : 200) + i; }

void applyScenario(FrameTracks& f, Scenario sc) {
    auto at = [&f](int teamIdx, int i) -> Track& { return f.tracks[static_cast<std::size_t>(teamIdx * 5 + i)]; };

    if (sc == Scenario::Occluded) {
        // One occluded player per team (hollow warn circle), plus one Team A player lost > 2s (small dot, no label)
        at(0, 1).occluded   = true;
        at(0, 1).confidence = 0.42f;
        at(1, 0).occluded   = true;
        at(1, 0).confidence = 0.38f;

        Track& lost       = at(0, 3);
        lost.visible      = false;
        lost.lostSec      = kLostVisSec;
        lost.confidence   = 0.21f;
    } else if (sc == Scenario::Invalid) {
        // 3 Team A players lost -> only 2 valid players left -> MetricEngine marks valid = false
        for (int i = 0; i < 3; ++i) {
            Track& lost   = at(0, i);
            lost.visible  = false;
            lost.lostSec  = kLostVisSec + 0.8f;
            lost.confidence = 0.18f;
        }
    }
}

} // namespace

const char* scenarioName(Scenario s) {
    switch (s) {
        case Scenario::Normal: return "normal";
        case Scenario::Occluded: return "occluded";
        case Scenario::Invalid: return "invalid";
    }
    return "?";
}

bool SyntheticScene::setup(const std::string& courtSpecPath) {
    if (!camera_.loadSpec(courtSpecPath)) {
        ofLogError("SyntheticScene") << "loadSpec failed: " << courtSpecPath;
        return false;
    }
    spec_   = camera_.spec();
    engine_ = std::make_unique<MetricEngine>(spec_);
    buildCamera();
    ofLogNotice("SyntheticScene") << "synthetic court " << spec_.length << " x " << spec_.width
                                  << " m (half " << spec_.halfLength() << " x " << spec_.width << " m)";
    return true;
}

void SyntheticScene::resetAccumulators() {
    if (engine_) engine_->resetDistance();
}

FrameTracks SyntheticScene::frameAt(double t, Scenario sc) const {
    FrameTracks f;
    f.frameIndex = static_cast<int>(std::llround(t * static_cast<double>(fps_)));
    f.timeSec    = t;
    f.tracks.reserve(10);

    for (int teamIdx = 0; teamIdx < 2; ++teamIdx) {
        const Team  team    = (teamIdx == 0) ? Team::A : Team::B;
        const float centerX = (teamIdx == 0) ? kACenterX : kBCenterX;
        const float radius  = (teamIdx == 0) ? kARadius : kBRadius;
        const float omega   = (teamIdx == 0) ? kOmegaA : kOmegaB;
        const float phase0  = (teamIdx == 0) ? 0.f : 0.37f;

        for (int i = 0; i < 5; ++i) {
            const float phase = phase0 + kTwoPi * static_cast<float>(i) / 5.f;
            const float ang   = phase + omega * static_cast<float>(t);

            glm::vec2 p{centerX + radius * std::cos(ang), kCenterY + radius * std::sin(ang)};
            // Fixed-phase offset keeps the hull non-regular so WIDTH/DEPTH visibly vary with rotation
            p.x += kJitter * std::sin(2.1f * static_cast<float>(i + 1) + (teamIdx ? 1.3f : 0.f));
            p.y += kJitter * std::cos(1.7f * static_cast<float>(i + 1));

            // Clamp inside court bounds to prevent out-of-bounds coordinates
            p.x = ofClamp(p.x, 0.3f, spec_.length - 0.3f);
            p.y = ofClamp(p.y, 0.3f, spec_.width - 0.3f);

            Track tr;
            tr.id          = trackIdFor(teamIdx, i);
            tr.playerIndex = i + 1;
            tr.team        = team;
            tr.courtM      = p;
            tr.onCourt     = true;
            tr.confidence  = 0.96f - 0.03f * static_cast<float>(i);
            tr.visible     = true;
            tr.occluded    = false;
            tr.lostSec     = 0.f;
            tr.footPx      = courtToImage(p);
            tr.box         = imageBoxFor(p);
            f.tracks.push_back(tr);
        }
    }

    applyScenario(f, sc);
    return f;
}

TeamMetrics SyntheticScene::teamMetrics(const FrameTracks& f, Team t) const {
    if (!engine_) return TeamMetrics{};
    return engine_->team(f, t, attacksPositiveFor(t));
}

glm::vec2 SyntheticScene::courtToImage(const glm::vec2& m) const {
    if (!camera_.isCalibrated()) return glm::vec2(0.f, 0.f);
    const glm::vec2 p = camera_.courtToImage(m);
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return glm::vec2(0.f, 0.f);
    return p;
}

ofRectangle SyntheticScene::imageBoxFor(const glm::vec2& footM) const {
    if (!camera_.isCalibrated()) return ofRectangle(0.f, 0.f, 0.f, 0.f);

    const float eps = 0.05f;
    const glm::vec2 p0 = courtToImage(footM);
    const glm::vec2 px = courtToImage(footM + glm::vec2(eps, 0.f));
    const glm::vec2 py = courtToImage(footM + glm::vec2(0.f, eps));

    const float scaleX = glm::length(px - p0) / eps;   // px per metre (lateral)
    const float scaleY = glm::length(py - p0) / eps;   // px per metre (depth)

    const float w = ofClamp(0.55f * scaleX, 14.f, 220.f);   // Shoulder width ~ 0.55 m
    const float h = ofClamp(2.02f * scaleY, 30.f, 230.f);   // Player height ~ 2.02 m
    return ofRectangle(p0.x - w * 0.5f, p0.y - h, w, h);
}

// Synthetic camera: court landing points for the four image corners. This defines
// which court region the frame covers; everything else (e.g. FOV quad) is derived
// by back-projection through CourtModel.
bool SyntheticScene::buildCamera() {
    const std::array<glm::vec2, 4> imgCorners = {
        glm::vec2(0.f, 0.f), glm::vec2(kImageW, 0.f), glm::vec2(kImageW, kImageH), glm::vec2(0.f, kImageH)};
    const std::array<glm::vec2, 4> courtCorners = {glm::vec2(14.6f, 1.6f), glm::vec2(26.6f, 1.6f),
                                                   glm::vec2(27.8f, 12.2f), glm::vec2(13.8f, 12.2f)};

    // 1) Calibrate from 4 image-corner <-> court-point correspondences. The homography
    //    is solved by CourtModel (normalized DLT + least squares); UI never computes
    //    matrix transforms directly (ARCHITECTURE §3.1).
    std::vector<CourtPoint> ctrl;
    ctrl.reserve(6);
    for (int i = 0; i < 4; ++i) {
        CourtPoint cp;
        cp.px = imgCorners[static_cast<std::size_t>(i)];
        cp.m  = courtCorners[static_cast<std::size_t>(i)];
        ctrl.push_back(cp);
    }
    if (!camera_.setControlPoints(ctrl)) {
        ofLogError("SyntheticScene") << "CourtModel::setControlPoints (4 corners) failed";
        return false;
    }

    // 2) Add two interior points via the calibrated model: >= 5 pairs are needed for LOO reprojection error (UI_SPEC §7)
    const glm::vec2 extra[2] = {glm::vec2(16.8f, 12.4f), glm::vec2(26.6f, 8.0f)};
    for (const glm::vec2& m : extra) {
        CourtPoint cp;
        cp.m  = m;
        cp.px = courtToImage(m);
        ctrl.push_back(cp);
    }
    nCtrl_ = static_cast<int>(ctrl.size());
    if (!camera_.setControlPoints(ctrl)) {
        ofLogError("SyntheticScene") << "CourtModel::setControlPoints (" << nCtrl_ << " points) failed";
        return false;
    }
    reproj_ = camera_.reprojectionErrorMeters();

    // 3) Back-project the four image corners onto the court plane -- camera FOV quad per UI_SPEC §4.4
    for (int i = 0; i < 4; ++i) {
        quad_[static_cast<std::size_t>(i)] = camera_.imageToCourt(imgCorners[static_cast<std::size_t>(i)]);
    }

    // 4) Self-check: back-projected corners must match step 1 within tolerance
    float worst = 0.f;
    for (int i = 0; i < 4; ++i) {
        const glm::vec2 got = quad_[static_cast<std::size_t>(i)];
        const glm::vec2 exp = courtCorners[static_cast<std::size_t>(i)];
        worst = std::max(worst, glm::length(got - exp));
    }
    cameraReady_ = (worst < 0.05f);
    ofLogNotice("SyntheticScene") << "camera quad recovered from " << nCtrl_ << " control points, worst corner "
                                  << worst << " m, LOO reproj " << reproj_ << " m";
    if (!cameraReady_) {
        ofLogError("SyntheticScene") << "camera quad self-check failed (worst " << worst << " m)";
    }
    return cameraReady_;
}

} // namespace ui
} // namespace bv
