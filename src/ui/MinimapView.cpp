#include "MinimapView.h"

#include "DrawUtil.h"
#include "Theme.h"
#include "ui/FloorOcclusion.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace bv {
namespace ui {
namespace {

// Design units (pixels at 1600x900); multiplied by geom.scale when drawing
constexpr float kHeaderH   = 34.f;
constexpr float kCourtPad  = 15.f;
constexpr float kLabelFont = 13.f;

constexpr float kCourtLineWidth      = 2.0f;
constexpr float kHullLineWidth       = 1.f;
constexpr float kTrailWidth          = 1.5f;
constexpr float kDotStroke           = 1.5f;
constexpr float kRingStroke          = 1.5f;
constexpr float kBallRadius          = 5.5f;
constexpr float kBallInterpAlpha     = 0.84f;
constexpr float kBallInterpRingAlpha = 0.42f;
constexpr float kBallInterpRingPad   = 3.2f;
constexpr float kBallInterpRingWidth = 1.2f;
constexpr float kCarrierAuraPad      = 5.6f;
constexpr float kCarrierAuraAlpha    = 0.16f;
constexpr float kCarrierHaloWidth    = 1.8f;
constexpr float kCarrierHaloAlpha    = 0.90f;
constexpr float kCarrierPipGap       = 1.2f;
constexpr float kCarrierPipCasingPad = 1.1f;

bool containsMarker(const ofRectangle& court, glm::vec2 p) {
    constexpr float kEdgeEps = 1.0f;
    return p.x >= court.getLeft() - kEdgeEps && p.x <= court.getRight() + kEdgeEps &&
           p.y >= court.getTop() - kEdgeEps && p.y <= court.getBottom() + kEdgeEps;
}

BallSource effectiveBallSource(const ReplayBall& ball) {
    if (ball.source == BallSource::CarrierHold) return BallSource::CarrierHold;
    if (ball.source == BallSource::Interpolated || ball.interpolated) return BallSource::Interpolated;
    return BallSource::Measured;
}

glm::vec2 carrierPipDirection(const ofRectangle& courtRect, const glm::vec2& badgeCenter) {
    const glm::vec2 courtCenter(courtRect.x + courtRect.width * 0.5f,
                                courtRect.y + courtRect.height * 0.5f);
    const glm::vec2 toCenter = courtCenter - badgeCenter;
    const float len = glm::length(toCenter);
    if (len < 1e-3f) return glm::vec2(0.70710678f, -0.70710678f);
    return toCenter / len;
}

float oneEuroAlpha(float dt, float cutoffHz) {
    constexpr float kTwoPi = 6.28318530718f;
    const float tau = 1.f / (kTwoPi * std::max(0.05f, cutoffHz));
    return 1.f / (1.f + tau / std::max(1e-4f, dt));
}

float median3(float a, float b, float c) {
    return std::max(std::min(a, b), std::min(std::max(a, b), c));
}

} // namespace

void MinimapView::setup(const CourtSpec& spec, bool attacksPositiveX, CourtMotionLimits motion) {
    spec_             = spec;
    motion_           = motion;
    clearTrails();
    specLoaded_       = spec.isUsable();
    attacksPositiveX_ = attacksPositiveX;

    courtLines_.clear();
    if (!specLoaded_) {
        ofLogError("MinimapView") << "CourtSpec is not usable -- court will not be drawn";
        return;
    }
    buildCourtLines(spec_, courtLines_);

    // Default to **full court**. Half-court view was explicitly rejected by the user:
    // when the camera pans across sides, players in the other half vanish from the board,
    // making it look like the tactical board only tracks one end. Full 28.65 x 15.24 m inside
    // a 548x416 panel yields ~19 px/m, keeping 8px-radius dots legible while both hoops stay
    // visible without switching viewports.
    viewLen_ = spec_.length;
    viewWid_ = spec_.width;
    viewX0_  = 0.f;
    fullCourt_ = true;
    cachedCourtMeshValid_ = false;

    ofLogNotice("MinimapView") << "court lines: " << courtLines_.size() << " polylines, view "
                               << viewLen_ << " x " << viewWid_ << " m from x=" << viewX0_;
}

void MinimapView::setViewFull() {
    if (!specLoaded_) return;
    viewLen_ = spec_.length;
    viewX0_  = 0.f;
    fullCourt_ = true;
    cachedCourtMeshValid_ = false;
}

// Show only one half-court (0 = x in [0, L/2], 1 = x in [L/2, L]). Used by the "focus active half" shortcut.
void MinimapView::setViewHalf(int half) {
    if (!specLoaded_) return;
    viewLen_ = spec_.halfLength();
    viewX0_  = (half == 0) ? 0.f : spec_.halfLength();
    half_    = (half == 0) ? 0 : 1;
    fullCourt_ = false;
    cachedCourtMeshValid_ = false;
}

MinimapView::Geom MinimapView::computeGeom(const Layout& L) const {
    Geom g;
    g.block = L.minimap;
    g.scale = (g.block.height > 0.f) ? g.block.height / 416.f : 1.f;

    const float headerH = kHeaderH * g.scale;
    g.courtArea = ofRectangle(g.block.x, g.block.y + headerH, g.block.width,
                              std::max(1.f, g.block.height - headerH));

    const float pad = kCourtPad * g.scale;
    const float availW = std::max(1.f, g.courtArea.width - 2.f * pad);
    const float availH = std::max(1.f, g.courtArea.height - 2.f * pad);
    g.fit = std::min(availW / std::max(0.001f, viewLen_), availH / std::max(0.001f, viewWid_));

    const float cw = viewLen_ * g.fit;
    const float ch = viewWid_ * g.fit;
    g.courtRect   = ofRectangle(g.courtArea.x + (g.courtArea.width - cw) * 0.5f,
                                g.courtArea.y + (g.courtArea.height - ch) * 0.5f, cw, ch);
    return g;
}

glm::vec2 MinimapView::courtToScreen(const Geom& g, const glm::vec2& courtM) const {
    return glm::vec2(g.courtRect.x + (courtM.x - viewX0_) * g.fit, g.courtRect.y + courtM.y * g.fit);
}

glm::vec2 MinimapView::screenToCourt(const Geom& g, const glm::vec2& screen) const {
    const float invFit = (g.fit > 1e-6f) ? (1.f / g.fit) : 0.f;
    return glm::vec2(viewX0_ + (screen.x - g.courtRect.x) * invFit,
                     (screen.y - g.courtRect.y) * invFit);
}

std::vector<glm::vec2> MinimapView::courtToScreenPoly(const Geom& g, const std::vector<glm::vec2>& pts) const {
    std::vector<glm::vec2> out;
    out.reserve(pts.size());
    for (const glm::vec2& p : pts) out.push_back(courtToScreen(g, p));
    return out;
}

glm::vec2 MinimapView::attackFrameToCourt(const glm::vec2& p, bool attackedPositiveX) const {
    // MetricEngine outputs in an "attacking toward +x" coordinate frame; drawing back onto the
    // court requires a 180-degree inverse rotation (which is an involution).
    if (attackedPositiveX) return p;
    return glm::vec2(spec_.length - p.x, spec_.width - p.y);
}

int MinimapView::resolveAttackDirection(int attackHalf) const {
    if (attackHalf == 0) return -1;
    if (attackHalf == 1) return 1;
    if (attackHalf == -1) return 0;
    return attacksPositiveX_ ? 1 : -1;
}

void MinimapView::ingest(const FrameTracks& f, double t, int segment) {
    if (lastTime_ >= 0.0 && segment == segment_ && std::abs(t - lastTime_) <= 1e-6) {
        // Idempotent same-frame re-ingest: preserve displayMarkers_, ballState_,
        // matchupStates_, stickyOffenseTeam_, shotIngestCount_, and shotElapsedSec_.
        for (const Track& tr : f.tracks) {
            if ((!tr.visible || !tr.onCourt) && !tr.replayEstimated) continue;
            if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
            const auto it = displayMarkers_.find(tr.selectionId());
            if (it != displayMarkers_.end() && std::abs(it->second.lastSeenT - lastTime_) <= 1e-6) {
                const glm::vec2 heldPos = it->second.pos;
                it->second.lastTrack = tr;
                it->second.lastTrack.courtM = heldPos;
            }
        }
        return;
    }

    if (segment != segment_ || t < lastTime_) clearTrails();
    segment_ = segment;
    const double previousTime = lastTime_;
    lastTime_ = t;
    const double dt = (previousTime >= 0.0) ? (t - previousTime) : 0.0;
    const bool continuous = (dt > 1e-4 && dt <= 0.15);
    if (!continuous) {
        displayMarkers_.clear();
        ballState_ = {};
        ballTrail_.clear();
        matchupStates_.clear();
        stickyOffenseTeam_    = Team::Unknown;
        pendingOffenseTeam_   = Team::Unknown;
        pendingOffenseFrames_ = 0;
        lastMatchupTime_      = -1.0;
        shotIngestCount_      = 1;
        shotElapsedSec_       = 0.0;
    } else {
        ++shotIngestCount_;
        shotElapsedSec_ += dt;
    }

    const double keepFrom = t - kTrailSeconds;
    for (auto it = trails_.begin(); it != trails_.end();) {
        auto& points = it->second.pts;
        while (!points.empty() && points.front().t < keepFrom) points.pop_front();
        if (points.empty()) it = trails_.erase(it);
        else ++it;
    }

    const FilterConfig& fc = filterCfg_;
    auto clampCourt = [&](glm::vec2 p) -> glm::vec2 {
        if (!specLoaded_) return p;
        p.x = std::clamp(p.x, 0.f, spec_.length);
        p.y = std::clamp(p.y, 0.f, spec_.width);
        return p;
    };

    // Track keys present in this frame so we can cleanly hand off smoothed state on ID changes
    // without matching against a still-active teammate.
    presentKeys_.clear();
    presentKeys_.reserve(f.tracks.size());
    for (const Track& tr : f.tracks) {
        if ((!tr.visible || !tr.onCourt) && !tr.replayEstimated) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        presentKeys_.insert(tr.selectionId());
    }

    for (const Track& tr : f.tracks) {
        if ((!tr.visible || !tr.onCourt) && !tr.replayEstimated) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        const glm::vec2 rawPos = clampCourt(tr.courtM);
        const int key = tr.selectionId();
        auto it = displayMarkers_.find(key);
        if (continuous && it == displayMarkers_.end() && tr.team != Team::Unknown) {
            // If an absent same-team marker (including a grace-held incumbent) was right here recently
            // (ID/jersey switch), inherit its smoothed position and confirmed state with zero blink.
            auto best = displayMarkers_.end();
            bool bestConfirmed = false;
            float bestDist = 1e9f;
            for (auto cand = displayMarkers_.begin(); cand != displayMarkers_.end(); ++cand) {
                if (cand->second.lastSeenT >= t || cand->second.lastTrack.team != tr.team) continue;
                if (presentKeys_.count(cand->first)) continue;
                const float missedSec = static_cast<float>(std::max(0.0, t - cand->second.lastSeenT));
                const float maxR = std::min(1.25f, fc.handoffRadiusM + 2.0f * missedSec);
                const float d = glm::distance(cand->second.pos, rawPos);
                if (d >= maxR) continue;
                if (best == displayMarkers_.end() ||
                    (cand->second.confirmed && !bestConfirmed) ||
                    (cand->second.confirmed == bestConfirmed && d < bestDist)) {
                    best = cand;
                    bestConfirmed = cand->second.confirmed;
                    bestDist = d;
                }
            }
            if (best != displayMarkers_.end()) {
                DisplayMarker inherited = best->second;
                displayMarkers_.erase(best);
                it = displayMarkers_.emplace(key, inherited).first;
            }
        }
        glm::vec2 filteredPos = rawPos;
        if (!continuous || it == displayMarkers_.end() || it->second.lastTrack.team != tr.team) {
            DisplayMarker dm;
            dm.lastTrack        = tr;
            dm.lastTrack.courtM = rawPos;
            dm.pos              = rawPos;
            dm.prevInput        = rawPos;
            dm.lastRawInput     = rawPos;
            dm.vel              = {0.f, 0.f};
            dm.rawHistY         = {rawPos.y, rawPos.y, rawPos.y};
            dm.lastSeenT        = t;
            dm.ageSec           = 0.0;
            dm.missingSec       = 0.0;
            dm.pendingJumpFrames = 0;
            dm.continuousFrames = 1;
            dm.visibleFrames    = tr.visible ? 1 : 0;
            dm.confirmed = !continuous;
            if (it != displayMarkers_.end()) dm.labelSide = it->second.labelSide;
            displayMarkers_[key] = dm;
        } else {
            DisplayMarker& dm = it->second;
            const float fdt = static_cast<float>(dt);
            const float stepDt = static_cast<float>(std::max(1e-4, t - dm.lastSeenT));
            const float jumpDist = glm::distance(rawPos, dm.lastRawInput);
            const float jumpLimit = tr.visible
                ? std::max(fc.teleportJumpM, 12.f * stepDt + 0.70f)
                : std::max(fc.teleportJumpM, 4.0f * stepDt + 0.70f);

            if (jumpDist > jumpLimit) {
                if (!dm.confirmed) {
                    // An unconfirmed candidate that teleports across the court must restart warmup.
                    dm.pos              = rawPos;
                    dm.prevInput        = rawPos;
                    dm.lastRawInput     = rawPos;
                    dm.vel              = {0.f, 0.f};
                    dm.rawHistY         = {rawPos.y, rawPos.y, rawPos.y};
                    dm.lastTrack        = tr;
                    dm.lastTrack.courtM = rawPos;
                    dm.lastSeenT        = t;
                    dm.ageSec           = 0.0;
                    dm.missingSec       = 0.0;
                    dm.pendingJumpFrames = 0;
                    dm.continuousFrames = 1;
                    dm.visibleFrames    = tr.visible ? 1 : 0;
                    filteredPos         = dm.pos;
                } else if (!tr.visible) {
                    // Ignore large jumps from occluded/gap bridge estimates so they never snap onto
                    // another player; Death Grace holds the last seen spot briefly and expires cleanly.
                    continue;
                } else {
                    // Reject 1-3 frame visible ID-collision teleports; only re-anchor once new location persists.
                    if (dm.pendingJumpFrames > 0 &&
                        glm::distance(rawPos, dm.pendingJumpPos) <= fc.teleportClusterM) {
                        ++dm.pendingJumpFrames;
                        dm.pendingJumpPos = rawPos;
                    } else {
                        dm.pendingJumpFrames = 1;
                        dm.pendingJumpPos = rawPos;
                    }
                    if (dm.pendingJumpFrames >= fc.teleportConfirmFrames) {
                        dm.pos              = rawPos;
                        dm.prevInput        = rawPos;
                        dm.lastRawInput     = rawPos;
                        dm.vel              = {0.f, 0.f};
                        dm.rawHistY         = {rawPos.y, rawPos.y, rawPos.y};
                        dm.pendingJumpFrames = 0;
                        dm.lastTrack        = tr;
                        dm.lastTrack.courtM = dm.pos;
                    } else {
                        dm.vel *= std::exp(-10.f * fdt);
                        dm.lastTrack.courtM = dm.pos;
                    }
                    dm.lastSeenT = t;
                    dm.missingSec = 0.0;
                    ++dm.continuousFrames;
                    if (tr.visible) ++dm.visibleFrames;
                    dm.ageSec += dt;
                    filteredPos = dm.pos;
                }
            } else {
                dm.pendingJumpFrames = 0;
                dm.lastRawInput = rawPos;
                const float effDt = std::min(stepDt, 0.20f);
                dm.rawHistY[0] = dm.rawHistY[1];
                dm.rawHistY[1] = dm.rawHistY[2];
                dm.rawHistY[2] = rawPos.y;
                const glm::vec2 cleanInput(rawPos.x, median3(dm.rawHistY[0], dm.rawHistY[1], dm.rawHistY[2]));

                const float maxStepX = fc.maxDispXMps * effDt;
                const float maxStepY = fc.maxDispYMps * effDt;
                const float inDx = std::clamp(cleanInput.x - dm.prevInput.x, -maxStepX, maxStepX);
                const float inDy = std::clamp(cleanInput.y - dm.prevInput.y, -maxStepY, maxStepY);
                dm.prevInput += glm::vec2(inDx, inDy);

                const glm::vec2 rawVel(inDx / effDt, inDy / effDt);
                dm.vel.x = glm::mix(dm.vel.x, rawVel.x, oneEuroAlpha(effDt, fc.derivCutoffXHz));
                dm.vel.y = glm::mix(dm.vel.y, rawVel.y, oneEuroAlpha(effDt, fc.derivCutoffYHz));

                const float cutoffX = fc.minCutoffXHz + fc.speedBetaX * std::abs(dm.vel.x);
                const float effVelY = std::max(0.f, std::abs(dm.vel.y) - fc.velDeadbandYMps);
                const float cutoffY = fc.minCutoffYHz + fc.speedBetaY * effVelY;

                const float alphaX = oneEuroAlpha(effDt, cutoffX);
                const float alphaY = oneEuroAlpha(effDt, cutoffY);
                dm.pos.x += std::clamp((dm.prevInput.x - dm.pos.x) * alphaX, -maxStepX, maxStepX);
                dm.pos.y += std::clamp((dm.prevInput.y - dm.pos.y) * alphaY, -maxStepY, maxStepY);
                dm.pos = clampCourt(dm.pos);
                dm.lastTrack = tr;
                dm.lastTrack.courtM = dm.pos;
                dm.lastSeenT = t;
                dm.missingSec = 0.0;
                ++dm.continuousFrames;
                if (tr.visible) ++dm.visibleFrames;
                dm.ageSec += dt;
                filteredPos = dm.pos;
            }
        }

        Trail& trail = trails_[key];
        if (trail.team == tr.team && !trail.pts.empty() && trail.pts.back().t == t) {
            trail.pts.back().m = filteredPos;
            continue;
        }
        if (trail.team != tr.team || (!trail.pts.empty() &&
            (trail.pts.back().t != previousTime || !motion_.allows(trail.pts.back().m, filteredPos, t - previousTime))))
            trail.pts.clear();
        trail.team = tr.team;
        trail.pts.push_back({t, filteredPos});
    }

    // Prune absent unconfirmed candidates immediately; hold confirmed incumbents briefly in Death Grace
    // to absorb 1-10 frame drop-outs and 5-man team-cap oscillations.
    for (auto it = displayMarkers_.begin(); it != displayMarkers_.end();) {
        DisplayMarker& dm = it->second;
        if (dm.lastSeenT >= t) {
            ++it;
            continue;
        }
        if (!continuous || !dm.confirmed) {
            it = displayMarkers_.erase(it);
            continue;
        }
        dm.missingSec += dt;
        if (dm.missingSec > fc.deathGraceSec) {
            it = displayMarkers_.erase(it);
            continue;
        }
        const float fdt = static_cast<float>(dt);
        constexpr float kCoastDamp = 10.0f;
        const float effDt = (1.f - std::exp(-kCoastDamp * fdt)) / kCoastDamp;
        dm.pos += dm.vel * effDt;
        if (specLoaded_) {
            dm.pos.x = std::clamp(dm.pos.x, 0.f, spec_.length);
            dm.pos.y = std::clamp(dm.pos.y, 0.f, spec_.width);
        }
        dm.vel *= std::exp(-kCoastDamp * fdt);
        dm.prevInput = dm.pos;
        dm.lastRawInput = dm.pos;
        dm.rawHistY = {dm.pos.y, dm.pos.y, dm.pos.y};
        dm.lastTrack.courtM = dm.pos;
        dm.lastTrack.visible = false;
        dm.lastTrack.onCourt = false;
        dm.lastTrack.recoveredFoot = false;
        dm.lastTrack.replayEstimated = true;
        dm.lastTrack.lostSec = static_cast<float>(dm.missingSec);

        const auto trailIt = trails_.find(it->first);
        if (trailIt != trails_.end() && trailIt->second.team == dm.lastTrack.team &&
            !trailIt->second.pts.empty() && trailIt->second.pts.back().t == previousTime) {
            trailIt->second.pts.push_back({t, dm.pos});
        }
        ++it;
    }

    // Promote tentative candidates with 5-per-team seat stickiness during continuous playback.
    if (continuous) {
        const int cap = std::max(1, fc.maxPerTeam);
        for (Team team : {Team::A, Team::B}) {
            int activeConfirmed = 0;
            std::vector<int> graceKeys;
            std::vector<int> tentativeKeys;
            for (const auto& kv : displayMarkers_) {
                if (kv.second.lastTrack.team != team) continue;
                if (kv.second.confirmed) {
                    if (kv.second.lastSeenT >= t) ++activeConfirmed;
                    else graceKeys.push_back(kv.first);
                } else if (kv.second.lastSeenT >= t) {
                    tentativeKeys.push_back(kv.first);
                }
            }
            std::sort(graceKeys.begin(), graceKeys.end(), [&](int a, int b) {
                return displayMarkers_[a].missingSec > displayMarkers_[b].missingSec;
            });
            while (activeConfirmed + static_cast<int>(graceKeys.size()) > cap && !graceKeys.empty()) {
                displayMarkers_.erase(graceKeys.front());
                graceKeys.erase(graceKeys.begin());
            }

            std::sort(tentativeKeys.begin(), tentativeKeys.end(), [&](int a, int b) {
                const DisplayMarker& ma = displayMarkers_[a];
                const DisplayMarker& mb = displayMarkers_[b];
                return std::tuple<int, int, int, float>(
                    ma.lastTrack.jerseyNumber.empty() ? 0 : 1,
                    ma.visibleFrames, ma.continuousFrames, ma.lastTrack.confidence) >
                    std::tuple<int, int, int, float>(
                    mb.lastTrack.jerseyNumber.empty() ? 0 : 1,
                    mb.visibleFrames, mb.continuousFrames, mb.lastTrack.confidence);
            });
            for (int candKey : tentativeKeys) {
                auto dmIt = displayMarkers_.find(candKey);
                if (dmIt == displayMarkers_.end()) continue;
                DisplayMarker& dm = dmIt->second;
                const int totalConfirmed = activeConfirmed + static_cast<int>(graceKeys.size());
                if (totalConfirmed < cap) {
                    const bool instantShotFill =
                        (shotElapsedSec_ <= fc.shotInstantWindowSec) && dm.lastTrack.visible;
                    const bool confirmedByWarmup =
                        dm.continuousFrames >= fc.birthMinFrames &&
                        dm.ageSec + 1e-4 >= fc.birthConfirmSec &&
                        dm.visibleFrames >= fc.birthMinVisible;
                    if (instantShotFill || confirmedByWarmup) {
                        dm.confirmed = true;
                        ++activeConfirmed;
                    }
                } else if (!graceKeys.empty()) {
                    if (dm.continuousFrames >= fc.swapMinFrames &&
                        dm.ageSec + 1e-4 >= fc.swapConfirmSec &&
                        dm.visibleFrames >= fc.swapMinVisible) {
                        displayMarkers_.erase(graceKeys.front());
                        graceKeys.erase(graceKeys.begin());
                        dm.confirmed = true;
                        ++activeConfirmed;
                    }
                }
            }
        }
    }

    // Debounce ball marker (suppress 1-2 frame isolated flashes, bridge brief drop-outs,
    // guard single-frame teleports, lock CarrierHold to carrier display marker, and apply
    // adaptive 1-Euro display smoothing).
    if (f.ball && std::isfinite(f.ball->courtM.x) && std::isfinite(f.ball->courtM.y)) {
        const glm::vec2 rawPos = clampCourt(f.ball->courtM);
        const BallSource inSource = effectiveBallSource(*f.ball);
        const int inCarrierSid = (inSource == BallSource::CarrierHold) ? f.ball->carrierSelectionId : -1;

        auto findConfirmedCarrier = [&](int sid) -> const DisplayMarker* {
            if (sid < 0) return nullptr;
            const auto cmIt = displayMarkers_.find(sid);
            if (cmIt == displayMarkers_.end() || !cmIt->second.confirmed) return nullptr;
            if (!std::isfinite(cmIt->second.pos.x) || !std::isfinite(cmIt->second.pos.y)) return nullptr;
            return &cmIt->second;
        };

        const DisplayMarker* matchedCarrier =
            (inSource == BallSource::CarrierHold) ? findConfirmedCarrier(inCarrierSid) : nullptr;

        if (inSource == BallSource::CarrierHold && matchedCarrier != nullptr) {
            // Zero-lag lock directly onto the confirmed carrier display marker so the
            // possession halo never trails behind the smoothed player dot.
            ballState_.confirmed  = true;
            ballState_.seenFrames = fc.ballBirthFrames;

            const glm::vec2 anchorPos = clampCourt(matchedCarrier->pos);
            const glm::vec2 anchorVel = (std::isfinite(matchedCarrier->vel.x) && std::isfinite(matchedCarrier->vel.y))
                                            ? matchedCarrier->vel
                                            : glm::vec2(0.f, 0.f);
            ballState_.pendingJumpFrames           = 0;
            ballState_.smoothPos                   = anchorPos;
            ballState_.prevInput                   = anchorPos;
            ballState_.vel                         = anchorVel;
            ballState_.filterInit                  = true;
            ballState_.missingSec                  = 0.0;
            ballState_.source                      = BallSource::CarrierHold;
            ballState_.carrierSelectionId          = inCarrierSid;
            ballState_.lastCarrierSid              = inCarrierSid;
            ballState_.lastCarrierOffsetM          = {0.f, 0.f};
            ballState_.lastBall                    = *f.ball;
            ballState_.lastBall.courtM             = anchorPos;
            ballState_.lastBall.interpolated       = true;
            ballState_.lastBall.source             = BallSource::CarrierHold;
            ballState_.lastBall.carrierSelectionId = inCarrierSid;
            ballState_.hasLast                     = true;
        } else {
            bool acceptBall = true;
            bool teleportReanchored = false;
            if (continuous && ballState_.confirmed && ballState_.hasLast && dt > 0.0) {
                const float maxStepM = fc.ballTeleportSlackM +
                                       fc.ballTeleportSpeedMps * static_cast<float>(dt + ballState_.missingSec);
                const float jumpM = glm::distance(rawPos, ballState_.lastBall.courtM);
                if (jumpM > maxStepM) {
                    if (ballState_.pendingJumpFrames > 0 &&
                        glm::distance(rawPos, ballState_.pendingJumpPos) <= fc.ballTeleportClusterM) {
                        ++ballState_.pendingJumpFrames;
                    } else {
                        ballState_.pendingJumpFrames = 1;
                    }
                    ballState_.pendingJumpPos = rawPos;
                    if (ballState_.pendingJumpFrames < fc.ballTeleportConfirmFrames) {
                        acceptBall = false;
                        ballState_.missingSec += dt;
                        ballState_.lastBall.interpolated = true;
                        if (ballState_.source == BallSource::Measured) {
                            ballState_.source          = BallSource::Interpolated;
                            ballState_.lastBall.source = BallSource::Interpolated;
                        }
                    } else {
                        ballState_.pendingJumpFrames = 0;
                        teleportReanchored = true;
                    }
                } else {
                    ballState_.pendingJumpFrames = 0;
                }
            } else {
                ballState_.pendingJumpFrames = 0;
            }

            if (acceptBall) {
                if (!continuous || shotElapsedSec_ <= fc.shotInstantWindowSec) {
                    ballState_.confirmed  = true;
                    ballState_.seenFrames = fc.ballBirthFrames;
                } else {
                    ++ballState_.seenFrames;
                    if (ballState_.seenFrames >= fc.ballBirthFrames) ballState_.confirmed = true;
                }

                if (!continuous || !ballState_.filterInit || teleportReanchored || dt <= 1e-4) {
                    ballState_.smoothPos  = rawPos;
                    ballState_.prevInput  = rawPos;
                    ballState_.vel        = {0.f, 0.f};
                    ballState_.filterInit = true;
                } else {
                    const float effDt = std::min(static_cast<float>(dt + ballState_.missingSec), 0.15f);
                    const glm::vec2 rawVel = (rawPos - ballState_.prevInput) / std::max(1e-4f, effDt);
                    ballState_.prevInput = rawPos;
                    ballState_.vel = glm::mix(ballState_.vel, rawVel, oneEuroAlpha(effDt, fc.ballDerivCutoffHz));
                    const float cutoff = fc.ballMinCutoffHz + fc.ballSpeedBeta * glm::length(ballState_.vel);
                    ballState_.smoothPos = clampCourt(glm::mix(ballState_.smoothPos, rawPos, oneEuroAlpha(effDt, cutoff)));
                }

                ballState_.missingSec                  = 0.0;
                ballState_.source                      = inSource;
                ballState_.carrierSelectionId          = (inSource == BallSource::CarrierHold) ? inCarrierSid : -1;
                ballState_.lastBall                    = *f.ball;
                ballState_.lastBall.courtM             = ballState_.smoothPos;
                ballState_.lastBall.source             = inSource;
                ballState_.lastBall.carrierSelectionId = ballState_.carrierSelectionId;
                ballState_.hasLast                     = true;

                // Track unique nearest confirmed player within ballGraceCarrierRadiusM so brief
                // drop-outs follow the carrier instead of freezing in place.
                int       nearestSid  = -1;
                float     nearestDist = std::numeric_limits<float>::max();
                float     secondDist  = std::numeric_limits<float>::max();
                glm::vec2 nearestPos{0.f, 0.f};
                for (const auto& kv : displayMarkers_) {
                    if (!kv.second.confirmed) continue;
                    if (!std::isfinite(kv.second.pos.x) || !std::isfinite(kv.second.pos.y)) continue;
                    const float d = glm::distance(ballState_.smoothPos, kv.second.pos);
                    if (d < nearestDist) {
                        secondDist  = nearestDist;
                        nearestDist = d;
                        nearestSid  = kv.first;
                        nearestPos  = kv.second.pos;
                    } else if (d < secondDist) {
                        secondDist = d;
                    }
                }
                const bool uniqueCarrier =
                    (nearestSid >= 0) &&
                    (nearestDist <= fc.ballGraceCarrierRadiusM) &&
                    (secondDist > fc.ballGraceCarrierRadiusM ||
                     (secondDist - nearestDist) >= fc.ballGraceCarrierMarginM);
                if (uniqueCarrier) {
                    ballState_.lastCarrierSid     = nearestSid;
                    ballState_.lastCarrierOffsetM = ballState_.smoothPos - nearestPos;
                } else {
                    ballState_.lastCarrierSid     = -1;
                    ballState_.lastCarrierOffsetM = {0.f, 0.f};
                }
            }
        }
    } else if (!continuous || !ballState_.confirmed) {
        ballState_ = {};
        ballTrail_.clear();
    } else {
        ballState_.missingSec += dt;
        ballState_.pendingJumpFrames = 0;
        if (ballState_.missingSec > fc.ballDeathGraceSec) {
            ballState_ = {};
            ballTrail_.clear();
        } else {
            bool carrierAlive = false;
            if (ballState_.lastCarrierSid >= 0) {
                const auto cmIt = displayMarkers_.find(ballState_.lastCarrierSid);
                if (cmIt != displayMarkers_.end() && cmIt->second.confirmed &&
                    std::isfinite(cmIt->second.pos.x) && std::isfinite(cmIt->second.pos.y)) {
                    const glm::vec2 heldPos = clampCourt(cmIt->second.pos + ballState_.lastCarrierOffsetM);
                    const glm::vec2 heldVel = (std::isfinite(cmIt->second.vel.x) && std::isfinite(cmIt->second.vel.y))
                                                  ? cmIt->second.vel
                                                  : glm::vec2(0.f, 0.f);
                    ballState_.smoothPos       = heldPos;
                    ballState_.prevInput       = heldPos;
                    ballState_.vel             = heldVel;
                    ballState_.lastBall.courtM = heldPos;
                    carrierAlive               = true;
                }
            }
            ballState_.lastBall.interpolated = true;
            if (ballState_.source == BallSource::CarrierHold && carrierAlive) {
                ballState_.carrierSelectionId          = ballState_.lastCarrierSid;
                ballState_.lastBall.source             = BallSource::CarrierHold;
                ballState_.lastBall.carrierSelectionId = ballState_.lastCarrierSid;
            } else {
                ballState_.source                      = BallSource::Interpolated;
                ballState_.carrierSelectionId          = -1;
                ballState_.lastBall.source             = BallSource::Interpolated;
                ballState_.lastBall.carrierSelectionId = -1;
            }
        }
    }

    if (ballState_.confirmed && ballState_.hasLast && ballState_.source != BallSource::CarrierHold &&
        std::isfinite(ballState_.lastBall.courtM.x) && std::isfinite(ballState_.lastBall.courtM.y)) {
        if (!ballTrail_.empty() &&
            (t < ballTrail_.back().t || (t - ballTrail_.back().t) > 0.16 ||
             glm::distance(ballTrail_.back().m, ballState_.lastBall.courtM) > 6.5f)) {
            ballTrail_.clear();
        }
        if (ballTrail_.empty() || std::abs(ballTrail_.back().t - t) > 1e-6) {
            ballTrail_.push_back({t, ballState_.lastBall.courtM});
        } else {
            ballTrail_.back().m = ballState_.lastBall.courtM;
        }
        const double ballKeep = t - 0.42;
        while (!ballTrail_.empty() && ballTrail_.front().t < ballKeep) {
            ballTrail_.pop_front();
        }
    } else {
        ballTrail_.clear();
    }
}

void MinimapView::clearTrails() {
    trails_.clear();
    ballTrail_.clear();
    displayMarkers_.clear();
    ballState_ = {};
    matchupStates_.clear();
    stickyOffenseTeam_    = Team::Unknown;
    pendingOffenseTeam_   = Team::Unknown;
    pendingOffenseFrames_ = 0;
    lastMatchupTime_      = -1.0;
    lastTime_ = -1.0;
    shotElapsedSec_ = 0.0;
    segment_ = -1;
    shotIngestCount_ = 0;
}

void MinimapView::applyDisplayPositions(FrameTracks& ioFrame) const {
    if (std::abs(ioFrame.timeSec - lastTime_) > 1e-6) return;

    std::vector<Track> stabilized;
    stabilized.reserve(displayMarkers_.size());
    std::unordered_set<int> emittedKeys;
    emittedKeys.reserve(displayMarkers_.size());

    for (Track& tr : ioFrame.tracks) {
        const int key = tr.selectionId();
        if (emittedKeys.count(key)) continue;
        const auto it = displayMarkers_.find(key);
        if (it == displayMarkers_.end() || !it->second.confirmed) continue;
        tr.courtM = it->second.pos;
        if (it->second.pendingJumpFrames > 0) {
            // Keep video overlay clean while holding anchored minimap position across a 1-3 frame ID collision.
            tr.visible         = false;
            tr.onCourt         = false;
            tr.recoveredFoot   = false;
            tr.replayEstimated = true;
        }
        stabilized.push_back(std::move(tr));
        emittedKeys.insert(key);
    }

    // Append confirmed incumbents briefly held in Death Grace in deterministic selectionId order.
    std::vector<int> graceKeys;
    for (const auto& kv : displayMarkers_) {
        if (kv.second.confirmed && !emittedKeys.count(kv.first)) {
            graceKeys.push_back(kv.first);
        }
    }
    std::sort(graceKeys.begin(), graceKeys.end());
    for (int key : graceKeys) {
        const auto it = displayMarkers_.find(key);
        if (it != displayMarkers_.end()) {
            stabilized.push_back(it->second.lastTrack);
        }
    }
    ioFrame.tracks = std::move(stabilized);

    if (ballState_.confirmed && ballState_.hasLast) {
        ioFrame.ball = ballState_.lastBall;
    } else {
        ioFrame.ball.reset();
    }
}

Team MinimapView::resolveGuardOffense(Team segmentOffense, Team frameInferredOffense,
                                      double t, bool allowTemporalHysteresis) {
    (void)t;
    if (segmentOffense != Team::Unknown) {
        stickyOffenseTeam_    = segmentOffense;
        pendingOffenseTeam_   = Team::Unknown;
        pendingOffenseFrames_ = 0;
        return segmentOffense;
    }
    if (!allowTemporalHysteresis || stickyOffenseTeam_ == Team::Unknown) {
        if (frameInferredOffense != Team::Unknown) stickyOffenseTeam_ = frameInferredOffense;
        pendingOffenseTeam_   = Team::Unknown;
        pendingOffenseFrames_ = 0;
        return stickyOffenseTeam_;
    }
    if (frameInferredOffense == Team::Unknown || frameInferredOffense == stickyOffenseTeam_) {
        pendingOffenseTeam_   = Team::Unknown;
        pendingOffenseFrames_ = 0;
        return stickyOffenseTeam_;
    }
    if (frameInferredOffense == pendingOffenseTeam_) {
        ++pendingOffenseFrames_;
    } else {
        pendingOffenseTeam_   = frameInferredOffense;
        pendingOffenseFrames_ = 1;
    }
    if (pendingOffenseFrames_ >= filterCfg_.offenseFlipFrames) {
        stickyOffenseTeam_    = frameInferredOffense;
        pendingOffenseTeam_   = Team::Unknown;
        pendingOffenseFrames_ = 0;
    }
    return stickyOffenseTeam_;
}

void MinimapView::stabilizeMatchups(std::vector<MatchupLink>& ioMatchups,
                                    const FrameTracks& frame,
                                    double t,
                                    float openThresholdM,
                                    bool allowTemporalHysteresis) {
    const double dt = (lastMatchupTime_ >= 0.0) ? (t - lastMatchupTime_) : 0.0;
    auto findDefender = [&](int defId, Team offTeam) -> const Track* {
        for (const Track& tr : frame.tracks) {
            if (tr.selectionId() == defId && tr.team != Team::Unknown && tr.team != offTeam &&
                std::isfinite(tr.courtM.x) && std::isfinite(tr.courtM.y)) {
                return &tr;
            }
        }
        return nullptr;
    };

    if (allowTemporalHysteresis && lastMatchupTime_ >= 0.0 && std::abs(dt) <= 1e-6) {
        // Idempotent same-timestamp re-evaluation: apply sticky defender and OPEN state without resetting.
        for (MatchupLink& lk : ioMatchups) {
            const auto stIt = matchupStates_.find(lk.offenseId);
            if (stIt == matchupStates_.end()) continue;
            const MatchupFilterState& st = stIt->second;
            if (st.defenseId >= 0 && st.defenseId != lk.defenseId) {
                if (const Track* prevDef = findDefender(st.defenseId, lk.offenseTeam)) {
                    const float dPrev = glm::distance(lk.offenseM, prevDef->courtM);
                    if (dPrev <= lk.distM + filterCfg_.guardSwitchMarginM) {
                        lk.defenseId = st.defenseId;
                        lk.defenseM  = prevDef->courtM;
                        lk.distM     = dPrev;
                    }
                }
            }
            lk.openLook = st.openActive;
        }
        return;
    }

    const bool continuous = allowTemporalHysteresis && (dt > 1e-4 && dt <= 0.15);
    lastMatchupTime_ = t;

    const FilterConfig& fc = filterCfg_;
    if (!continuous) {
        matchupStates_.clear();
        for (const MatchupLink& lk : ioMatchups) {
            MatchupFilterState st;
            st.defenseId    = lk.defenseId;
            st.openActive   = lk.openLook;
            st.openUpFrames = lk.openLook ? fc.openLookBirthFrames : 0;
            st.openChangedT = t;
            st.lastSeenT    = t;
            matchupStates_[lk.offenseId] = st;
        }
        return;
    }

    const float openOn  = (openThresholdM > 0.f) ? openThresholdM : 3.5f;
    const float openOff = std::max(0.5f, openOn - fc.openLookHystM);
    const bool instantOpen = (shotElapsedSec_ <= fc.shotInstantWindowSec);

    for (MatchupLink& lk : ioMatchups) {
        MatchupFilterState& st = matchupStates_[lk.offenseId];
        const bool existed = (st.lastSeenT >= 0.0);

        // 1) Sticky defender pairing: hold previous defender unless a new defender is clearly closer.
        if (existed && st.defenseId >= 0 && st.defenseId != lk.defenseId) {
            if (const Track* prevDef = findDefender(st.defenseId, lk.offenseTeam)) {
                const float dPrev = glm::distance(lk.offenseM, prevDef->courtM);
                if (dPrev <= lk.distM + fc.guardSwitchMarginM) {
                    lk.defenseId = st.defenseId;
                    lk.defenseM  = prevDef->courtM;
                    lk.distM     = dPrev;
                }
            }
        }

        // 2) Schmitt-trigger + birth/hold debounce on yellow OPEN LOOK halo.
        if (!existed) {
            if (instantOpen) {
                st.openActive   = (lk.distM >= openOn);
                st.openUpFrames = st.openActive ? fc.openLookBirthFrames : 0;
            } else {
                st.openActive   = false;
                st.openUpFrames = (lk.distM >= openOn) ? 1 : 0;
            }
            st.openChangedT = t;
        } else if (st.openActive) {
            if ((t - st.openChangedT) >= fc.openLookMinHoldSec && lk.distM < openOff) {
                st.openActive   = false;
                st.openUpFrames = 0;
                st.openChangedT = t;
            }
        } else {
            if (lk.distM >= openOn) {
                ++st.openUpFrames;
                if (st.openUpFrames >= fc.openLookBirthFrames) {
                    st.openActive   = true;
                    st.openChangedT = t;
                }
            } else {
                st.openUpFrames = 0;
            }
        }

        lk.openLook  = st.openActive;
        st.defenseId = lk.defenseId;
        st.lastSeenT = t;
    }

    for (auto it = matchupStates_.begin(); it != matchupStates_.end();) {
        if ((t - it->second.lastSeenT) > fc.deathGraceSec) it = matchupStates_.erase(it);
        else ++it;
    }
}

bool MinimapView::isHullEligible(int selectionId) const {
    if (shotIngestCount_ <= kHullWarmupFrames) return true;
    const auto it = displayMarkers_.find(selectionId);
    return it != displayMarkers_.end() && it->second.confirmed;
}

void MinimapView::draw(const Layout& L, const MinimapScene& sc) {
    Geom g = computeGeom(L);
    last_  = g;

    const Palette& p = pal();

    ofFill();
    ofSetColor(p.panel);
    ofDrawRectangle(g.block);
    draw::hairlineH(g.block.x, g.block.getRight(), g.block.y, p.rule);
    draw::hairlineH(g.block.x, g.block.getRight(), g.block.y + 1.f, withAlpha(p.specular, 0.04f));

    ResolvedBallDisplay rb;
    const bool hasBall = (sc.frame != nullptr) && resolveBallDisplay(g, sc, rb);

    drawHeader(g, sc, rb);
    drawAttackArrow(g, sc);

    if (specLoaded_ && sc.frame != nullptr) {
        drawCourtSurface(g); // Cached VBO: apron + walnut parquet + spotlight vignette + paint + center emblem
        drawCourtLines(g);   // Cached VBO: quad-ribbon court markings + NBA lane hashes + glass backboards + rims

        if (sc.showArea) {
            drawHull(g, sc.teamB, Team::B, sc.bValid, sc.teamBranding);
            drawHull(g, sc.teamA, Team::A, sc.aValid, sc.teamBranding);
        } else if (sc.selectedTrackId >= 0) {
            drawTrail(g, sc);
        }
        drawCamera(g, sc);          // Layer 5
        if (sc.showMatchups) {
            drawMatchups(g, sc);
        }
        if (sc.selectedTrackId >= 0 && sc.secondaryTrackId >= 0 &&
            sc.selectedTrackId != sc.secondaryTrackId) {
            drawSelectedPairLink(g, sc);
        }
        if (sc.whatIfOverrides && !sc.whatIfOverrides->empty()) {
            drawWhatIfGhosts(g, sc); // Layer 5c: What-If original position ghosts & delta vectors
        }
        if (sc.chalkboard != nullptr) {
            const Chalkboard::CourtProjector projector = [&](const glm::vec2& m) { return courtToScreen(g, m); };
            sc.chalkboard->drawProjected(g.courtRect, projector, 2.0f * g.scale, 0.90f,
                                         sc.currentFrame, sc.teamBranding, sc.frame, nullptr, &sc.tuner);
        }
    }

    if (sc.frame != nullptr) {
        if (hasBall && rb.source == BallSource::CarrierHold && rb.hasCarrier) {
            drawCarrierHaloUnder(g, rb); // Layer 5d: soft amber aura + outer ring beneath carrier badge
        }
        drawPlayers(g, sc, rb); // Layer 6 + Layer 7 + Layer 8
        if (hasBall) drawBall(g, sc, rb);
    }
    drawPlayerInspector(g, sc); // Bottom inspector strip inside unused lower band (full-court view)
}

void MinimapView::drawHeader(const Geom& g, const MinimapScene& sc, const ResolvedBallDisplay& rb) const {
    const Palette& p     = pal();
    const float    inset = space::kInset * g.scale;
    const float    x     = g.block.x + inset;

    // Section title: 11px SemiBold + 0.08em tracking (sec. 2.2)
    textTracked(fonts().section11, "TACTICAL BOARD", x, g.block.y + 15.f * g.scale,
                type::kSection * kSectionTracking * g.scale, p.muted);

    const auto dimensions = fmtMetersTimesMeters(viewLen_, viewWid_);
    const float secondRow = g.block.y + 30.f * g.scale;
    textLeft(fonts().name12, dimensions, x, secondRow, withAlpha(p.muted, 0.88f));
    if (rb.visible) {
        const bool isCarrier = (rb.source == BallSource::CarrierHold);
        const std::string ballLbl = isCarrier ? "CARRIER EST." : "BALL EST.";
        const ofColor ballCol = isCarrier ? p.warn : p.ball;
        const float bx = x + textWidth(fonts().name12, dimensions) + 10.f * g.scale;
        const float bw = textWidth(fonts().section11, ballLbl) + 14.f * g.scale;
        const float bh = 14.f * g.scale;
        const float by = secondRow - bh + 2.5f * g.scale;
        draw::roundedRect(ofRectangle(bx, by, bw, bh), 2.5f * g.scale,
                          withAlpha(ballCol, 0.12f), withAlpha(ballCol, 0.40f), 1.f);
        draw::disc(bx + 5.5f * g.scale, by + bh * 0.5f, 2.0f * g.scale, ballCol);
        textLeft(fonts().section11, ballLbl, bx + 10.5f * g.scale,
                 baselineForCenter(fonts().section11, ballLbl, by + bh * 0.5f), ballCol);
    }

    std::string detail = fullCourt_ ? "FULL COURT" : "HALF COURT";
    ofColor detailCol = p.muted;
    bool accented = false;
    if (sc.cutaway) {
        detail    = "CUTAWAY";
        detailCol = p.warn;
        accented  = true;
    } else if (sc.showArea) {
        detail    = "AREA HULL";
        detailCol = p.text;
        accented  = true;
    } else if (sc.realReplay && !sc.cameraFootprint.empty()) {
        detail    = "CAM FOV";
        detailCol = p.text;
        accented  = true;
    } else if (sc.showMatchups) {
        detail    = "GUARD";
        detailCol = p.warn;
        accented  = true;
    }
    const float dw = textWidth(fonts().section11, detail) + 10.f * g.scale;
    const float dh = 14.f * g.scale;
    const float dx = g.block.getRight() - inset - dw;
    const float dy = secondRow - dh + 2.5f * g.scale;
    draw::roundedRect(ofRectangle(dx, dy, dw, dh), 2.5f * g.scale,
                      accented ? withAlpha(detailCol, 0.12f) : withAlpha(p.ink, 0.65f),
                      accented ? withAlpha(detailCol, 0.42f) : p.rule, 1.f);
    textCenter(fonts().section11, detail, dx + dw * 0.5f,
               baselineForCenter(fonts().section11, detail, dy + dh * 0.5f), detailCol);
}

void MinimapView::rebuildStaticCourtCache(const Geom& g) const {
    const bool geometryChanged = !cachedCourtMeshValid_ ||
        cachedFit_ != g.fit || cachedScale_ != g.scale ||
        cachedViewX0_ != viewX0_ || cachedViewLen_ != viewLen_ ||
        cachedCourtRect_.x != g.courtRect.x || cachedCourtRect_.y != g.courtRect.y ||
        cachedCourtRect_.width != g.courtRect.width || cachedCourtRect_.height != g.courtRect.height ||
        cachedCourtArea_.x != g.courtArea.x || cachedCourtArea_.y != g.courtArea.y ||
        cachedCourtArea_.width != g.courtArea.width || cachedCourtArea_.height != g.courtArea.height;
    if (!geometryChanged) return;

    const Palette& p = pal();
    courtBgVbo_.clear();
    courtBgVbo_.setMode(OF_PRIMITIVE_TRIANGLES);
    courtBgVbo_.setUsage(GL_STATIC_DRAW);

    courtLineVbo_.clear();
    courtLineVbo_.setMode(OF_PRIMITIVE_TRIANGLES);
    courtLineVbo_.setUsage(GL_STATIC_DRAW);

    const ofRectangle& cr = g.courtRect;
    const float sc = g.scale;

    const float apronPad = std::min(7.f * sc, std::min(cr.x - g.courtArea.x, cr.y - g.courtArea.y));
    if (apronPad > 1.f) {
        const ofRectangle apron(cr.x - apronPad, cr.y - apronPad,
                                cr.width + 2.f * apronPad, cr.height + 2.f * apronPad);
        draw::appendQuad(courtBgVbo_, apron.x, apron.y, apron.width, apron.height, ofFloatColor(p.courtApron));
        const ofFloatColor apRule(p.rule);
        draw::appendQuad(courtBgVbo_, apron.x, apron.y, apron.width, 1.f, apRule);
        draw::appendQuad(courtBgVbo_, apron.x, apron.getBottom() - 1.f, apron.width, 1.f, apRule);
        draw::appendQuad(courtBgVbo_, apron.x, apron.y, 1.f, apron.height, apRule);
        draw::appendQuad(courtBgVbo_, apron.getRight() - 1.f, apron.y, 1.f, apron.height, apRule);
    }

    // 2) Calibrated dark studio walnut hardwood floor with staggered parquet plank grain
    const ofFloatColor floorBase(p.courtFloor);
    const ofFloatColor floorPlank(p.courtPlank);
    const ofFloatColor floorDeep(p.courtPlankAlt);
    draw::appendQuad(courtBgVbo_, cr.x, cr.y, cr.width, cr.height, floorBase);

    constexpr int kRows = 12;
    constexpr int kCols = 10;
    const float rowH = cr.height / static_cast<float>(kRows);
    const float colW = cr.width / static_cast<float>(kCols);
    for (int r = 0; r < kRows; ++r) {
        const float ry = cr.y + static_cast<float>(r) * rowH;
        const float stagger = ((r & 1) != 0) ? (0.5f * colW) : 0.f;
        for (int c = -1; c <= kCols; ++c) {
            const float x0 = std::max(cr.x, cr.x + static_cast<float>(c) * colW + stagger);
            const float x1 = std::min(cr.getRight(), cr.x + static_cast<float>(c + 1) * colW + stagger);
            if (x1 - x0 <= 0.5f) continue;
            const unsigned int h = static_cast<unsigned int>((r + 3) * 73u ^ (c + 7) * 151u);
            const unsigned int tone = h % 5u;
            if (tone == 0u || tone == 2u) {
                draw::appendQuad(courtBgVbo_, x0, ry, x1 - x0, rowH, floorPlank);
            } else if (tone == 3u) {
                draw::appendQuad(courtBgVbo_, x0, ry, x1 - x0, rowH, floorDeep);
            }
        }
        if (r > 0) {
            draw::appendQuad(courtBgVbo_, cr.x, std::round(ry), cr.width, 1.f,
                             ofFloatColor(withAlpha(p.ink, 0.22f)));
        }
    }

    const ofFloatColor vigEdge(withAlpha(p.ink, 0.26f));
    const ofFloatColor vigZero(withAlpha(p.ink, 0.0f));
    const float vigV = cr.height * 0.22f;
    draw::appendGradQuadV(courtBgVbo_, cr.x, cr.y, cr.width, vigV, vigEdge, vigZero);
    draw::appendGradQuadV(courtBgVbo_, cr.x, cr.getBottom() - vigV, cr.width, vigV, vigZero, vigEdge);

    const float cy  = spec_.halfWidth();
    const float pw  = spec_.paintWidth;
    const float pd  = spec_.paintDepth;
    const float y0  = cy - pw * 0.5f;
    const float y1  = cy + pw * 0.5f;
    const float vX0 = viewX0_;
    const float vX1 = viewX0_ + viewLen_;
    const float spans[2][2] = {{0.f, pd}, {spec_.length - pd, spec_.length}};
    const ofFloatColor keyFill(p.courtKey);
    const ofFloatColor keyHi(withAlpha(p.specular, 0.045f));
    for (const auto& sp : spans) {
        const float px0 = std::max(sp[0], vX0);
        const float px1 = std::min(sp[1], vX1);
        if (px1 - px0 <= 1e-3f) continue;
        const glm::vec2 tl = courtToScreen(g, glm::vec2(px0, y0));
        const glm::vec2 br = courtToScreen(g, glm::vec2(px1, y1));
        const float rx0 = std::max(tl.x, cr.getLeft());
        const float ry0 = std::max(tl.y, cr.getTop());
        const float rx1 = std::min(br.x, cr.getRight());
        const float ry1 = std::min(br.y, cr.getBottom());
        if (rx1 <= rx0 || ry1 <= ry0) continue;
        draw::appendQuad(courtBgVbo_, rx0, ry0, rx1 - rx0, ry1 - ry0, keyFill);
        draw::appendQuad(courtBgVbo_, rx0, ry0, rx1 - rx0, 1.f, keyHi);
    }

    const glm::vec2 midM(spec_.halfLength(), cy);
    if (midM.x >= vX0 - spec_.centerCircleRadius && midM.x <= vX1 + spec_.centerCircleRadius) {
        const glm::vec2 midS = courtToScreen(g, midM);
        const float ccR = spec_.centerCircleRadius * g.fit;
        const ofFloatColor ccFill(withAlpha(p.courtKey, 0.42f));
        constexpr int kSegs = 48;
        for (int i = 0; i < kSegs; ++i) {
            const float a0 = (6.28318530718f * static_cast<float>(i)) / static_cast<float>(kSegs);
            const float a1 = (6.28318530718f * static_cast<float>(i + 1)) / static_cast<float>(kSegs);
            const glm::vec2 q0(std::clamp(midS.x + ccR * std::cos(a0), cr.getLeft(), cr.getRight()),
                               std::clamp(midS.y + ccR * std::sin(a0), cr.getTop(), cr.getBottom()));
            const glm::vec2 q1(std::clamp(midS.x + ccR * std::cos(a1), cr.getLeft(), cr.getRight()),
                               std::clamp(midS.y + ccR * std::sin(a1), cr.getTop(), cr.getBottom()));
            const glm::vec2 qC(std::clamp(midS.x, cr.getLeft(), cr.getRight()),
                               std::clamp(midS.y, cr.getTop(), cr.getBottom()));
            courtBgVbo_.addVertex(glm::vec3(qC.x, qC.y, 0.f)); courtBgVbo_.addColor(ccFill);
            courtBgVbo_.addVertex(glm::vec3(q0.x, q0.y, 0.f)); courtBgVbo_.addColor(ccFill);
            courtBgVbo_.addVertex(glm::vec3(q1.x, q1.y, 0.f)); courtBgVbo_.addColor(ccFill);
        }
    }

    const ofFloatColor lineCol(p.courtLine);
    const ofFloatColor lineSoft(withAlpha(p.courtLine, 0.58f));
    const float lineW = std::max(1.25f, 1.55f * sc);

    auto emitCourtSeg = [&](const glm::vec2& mA, const glm::vec2& mB, float w, const ofFloatColor& col) {
        const glm::vec2 sA = courtToScreen(g, mA);
        const glm::vec2 sB = courtToScreen(g, mB);
        glm::vec2 c0, c1;
        if (!draw::clipSegment(sA, sB, cr, c0, c1)) return;
        draw::appendRibbon(courtLineVbo_, c0, c1, w, col);
    };

    for (const ofPolyline& pl : courtLines_) {
        const std::vector<glm::vec3>& vs = pl.getVertices();
        if (vs.size() < 2) continue;
        for (std::size_t i = 0; i + 1 < vs.size(); ++i) {
            emitCourtSeg({vs[i].x, vs[i].y}, {vs[i + 1].x, vs[i + 1].y}, lineW, lineCol);
        }
    }

    const float hashLenM = 0.24f;
    const float hashFrac[4] = {0.36f, 0.52f, 0.68f, 0.84f};
    for (int end = 0; end < 2; ++end) {
        for (float f : hashFrac) {
            const float hx = (end == 0) ? (pd * f) : (spec_.length - pd * f);
            emitCourtSeg({hx, y0 - hashLenM}, {hx, y0}, std::max(1.0f, 1.15f * sc), lineSoft);
            emitCourtSeg({hx, y1}, {hx, y1 + hashLenM}, std::max(1.0f, 1.15f * sc), lineSoft);
        }
        const float coachX = (end == 0) ? std::min(8.5f, spec_.halfLength() * 0.62f)
                                        : std::max(spec_.length - 8.5f, spec_.halfLength() * 1.38f);
        emitCourtSeg({coachX, 0.f}, {coachX, 0.45f}, std::max(1.0f, 1.1f * sc), lineSoft);
        emitCourtSeg({coachX, spec_.width - 0.45f}, {coachX, spec_.width}, std::max(1.0f, 1.1f * sc), lineSoft);
    }

    {
        const float innerR = std::min(0.61f, spec_.centerCircleRadius * 0.34f);
        constexpr int kInnerSegs = 28;
        for (int i = 0; i < kInnerSegs; ++i) {
            const float a0 = (6.28318530718f * static_cast<float>(i)) / static_cast<float>(kInnerSegs);
            const float a1 = (6.28318530718f * static_cast<float>(i + 1)) / static_cast<float>(kInnerSegs);
            emitCourtSeg({midM.x + innerR * std::cos(a0), midM.y + innerR * std::sin(a0)},
                         {midM.x + innerR * std::cos(a1), midM.y + innerR * std::sin(a1)},
                         std::max(1.0f, 1.1f * sc), lineSoft);
        }
    }

    // 8) Glass backboards, stanchion necks, and high-contrast amber rims (cached inside courtLineVbo_)
    const float rimR   = std::max(2.6f * sc, 0.23f * g.fit);
    const float bbHalf = 0.91f * g.fit;
    const glm::vec2 rims[2] = {spec_.hoopCenter(false), spec_.hoopCenter(true)};
    const ofFloatColor bbCol(withAlpha(p.text, 0.56f));
    const ofFloatColor rimCol(withAlpha(p.ball, 0.94f));
    for (int i = 0; i < 2; ++i) {
        const glm::vec2& rimM = rims[i];
        if (rimM.x < vX0 || rimM.x > vX1) continue;
        const glm::vec2 rimS = courtToScreen(g, rimM);
        if (!containsMarker(cr, rimS)) continue;
        const float bbX = courtToScreen(g, glm::vec2(i == 0 ? (rimM.x - 0.38f) : (rimM.x + 0.38f), rimM.y)).x;
        if (bbX >= cr.getLeft() && bbX <= cr.getRight()) {
            draw::appendRibbon(courtLineVbo_, {bbX, rimS.y - bbHalf}, {bbX, rimS.y + bbHalf},
                               std::max(1.5f, 1.8f * sc), bbCol);
            // Tiny stanchion connector from backboard to rim
            const float neckX = (i == 0) ? (rimS.x - rimR) : (rimS.x + rimR);
            draw::appendRibbon(courtLineVbo_, {bbX, rimS.y}, {neckX, rimS.y},
                               std::max(1.0f, 1.2f * sc), bbCol);
        }
        constexpr int kRimSegs = 20;
        const float rimW = std::max(1.3f, 1.6f * sc);
        for (int s = 0; s < kRimSegs; ++s) {
            const float a0 = (6.28318530718f * static_cast<float>(s)) / static_cast<float>(kRimSegs);
            const float a1 = (6.28318530718f * static_cast<float>(s + 1)) / static_cast<float>(kRimSegs);
            draw::appendRibbon(courtLineVbo_,
                               {rimS.x + rimR * std::cos(a0), rimS.y + rimR * std::sin(a0)},
                               {rimS.x + rimR * std::cos(a1), rimS.y + rimR * std::sin(a1)},
                               rimW, rimCol);
        }
    }

    const ofFloatColor perimCol(p.ruleStrong);
    draw::appendQuad(courtLineVbo_, cr.x, cr.y, cr.width, 1.f, perimCol);
    draw::appendQuad(courtLineVbo_, cr.x, cr.getBottom() - 1.f, cr.width, 1.f, perimCol);
    draw::appendQuad(courtLineVbo_, cr.x, cr.y, 1.f, cr.height, perimCol);
    draw::appendQuad(courtLineVbo_, cr.getRight() - 1.f, cr.y, 1.f, cr.height, perimCol);

    cachedCourtRect_      = g.courtRect;
    cachedCourtArea_      = g.courtArea;
    cachedFit_            = g.fit;
    cachedScale_          = g.scale;
    cachedViewX0_         = viewX0_;
    cachedViewLen_        = viewLen_;
    cachedCourtMeshValid_ = true;
}

void MinimapView::drawCourtSurface(const Geom& g) const {
    rebuildStaticCourtCache(g);
    ofFill();
    ofSetColor(255);
    courtBgVbo_.draw();
}

void MinimapView::drawCourtLines(const Geom& g) const {
    rebuildStaticCourtCache(g);
    ofFill();
    ofSetColor(255);
    courtLineVbo_.draw();
}

void MinimapView::drawPaint(const Geom& g) const {
    (void)g; // Merged into cached courtBgVbo_ for single-draw GPU efficiency.
}

void MinimapView::drawHoops(const Geom& g) const {
    (void)g; // Merged into cached courtLineVbo_ for single-draw GPU efficiency.
}

void MinimapView::drawHull(const Geom& g, const TeamMetrics& tm, Team team, bool valid,
                          const TeamBranding& branding) const {
    if (!valid || tm.hull.size() < 3) return;

    const bool attackedPos = (team == Team::A) ? attacksPositiveX_ : !attacksPositiveX_;

    std::vector<glm::vec2> screen;
    screen.reserve(tm.hull.size());
    for (const glm::vec2& p : tm.hull) {
        screen.push_back(courtToScreen(g, attackFrameToCourt(p, attackedPos)));
    }
    screen = draw::clipPolygon(screen, g.courtRect);
    if (screen.size() < 3) return;

    const ofColor c = teamColor(team, branding);
    draw::drawPolygon(screen, withAlpha(c, 0.08f), withAlpha(c, 0.60f), kHullLineWidth * g.scale);
}

void MinimapView::drawTrail(const Geom& g, const MinimapScene& sc) const {
    const auto it = trails_.find(sc.selectedTrackId);
    if (it == trails_.end()) return;
    const Trail& trail = it->second;
    const double now = sc.frame->timeSec;
    if (trail.pts.size() < 2 || trail.pts.back().t != now) return;

    const ofColor color = teamColor(trail.team, sc.teamBranding);
    dynamicTrisMesh_.clear();
    dynamicTrisMesh_.setMode(OF_PRIMITIVE_TRIANGLES);
    for (std::size_t i = 1; i < trail.pts.size(); ++i) {
        const TrailPoint& point = trail.pts[i];
        glm::vec2 a, b;
        if (!draw::clipSegment(courtToScreen(g, trail.pts[i - 1].m), courtToScreen(g, point.m),
                               g.courtRect, a, b)) continue;
        const float fade = ofClamp(1.f - static_cast<float>(now - point.t) / kTrailSeconds, 0.f, 1.f);
        const float w = std::max(0.8f, (0.7f + 1.5f * fade) * kTrailWidth * g.scale);
        draw::appendRibbon(dynamicTrisMesh_, a, b, w, ofFloatColor(withAlpha(color, 0.72f * fade)));
    }
    if (dynamicTrisMesh_.getNumVertices() > 0) {
        ofFill();
        ofSetColor(255);
        dynamicTrisMesh_.draw();
    }
}

void MinimapView::drawCamera(const Geom& g, const MinimapScene& sc) const {
    if (sc.cameraFootprint.size() < 3) return;
    const auto screen = courtToScreenPoly(g, sc.cameraFootprint);

    // sec. 4.4: clip cleanly at panel boundaries. Clip to courtRect rather than the full panel
    // because image corners often project onto the bleachers and would wash out the board in gray.
    const std::vector<glm::vec2> clipped = draw::clipPolygon(screen, g.courtRect);
    if (clipped.size() < 3) return;

    ofFill();
    ofSetColor(withAlpha(pal().text, 0.045f));
    draw::fillPolygon(clipped);

    ofSetColor(withAlpha(pal().text, 0.22f));
    draw::dashedPolygon(clipped, 6.f * g.scale, 4.f * g.scale, g.courtRect, 1.f * g.scale);
}

glm::vec2 MinimapView::resolveStabilizedCourtPos(const MinimapScene& sc, int selectionId,
                                                 const glm::vec2& fallback) const {
    glm::vec2 pos = fallback;
    bool overridden = false;
    if (selectionId >= 0 && sc.whatIfOverrides != nullptr) {
        for (const WhatIfOverride& ov : *sc.whatIfOverrides) {
            if (ov.selectionId == selectionId &&
                std::isfinite(ov.editedM.x) && std::isfinite(ov.editedM.y)) {
                pos = ov.editedM;
                overridden = true;
                break;
            }
        }
    }
    if (!overridden && sc.realReplay && selectionId >= 0 && sc.frame != nullptr) {
        const auto dmIt = displayMarkers_.find(selectionId);
        if (dmIt != displayMarkers_.end() && dmIt->second.confirmed &&
            std::abs(sc.frame->timeSec - lastTime_) <= 1e-6 &&
            std::isfinite(dmIt->second.pos.x) && std::isfinite(dmIt->second.pos.y)) {
            pos = dmIt->second.pos;
        }
    }
    if (specLoaded_ && std::isfinite(pos.x) && std::isfinite(pos.y)) {
        pos.x = std::clamp(pos.x, 0.f, spec_.length);
        pos.y = std::clamp(pos.y, 0.f, spec_.width);
    }
    return pos;
}

void MinimapView::drawMatchups(const Geom& g, const MinimapScene& sc) const {
    if (sc.frame == nullptr && sc.matchups == nullptr) return;
    const Palette& p = pal();
    const FloorTunerParams tp = sc.tuner.sanitized();
    const Chalkboard::CourtProjector mapProj = [&](const glm::vec2& m) { return courtToScreen(g, m); };

    ofPushStyle();

    std::unordered_set<int> drawnDefIds;
    auto drawDefZone = [&](int defId, const glm::vec2& rawPosM, Team defTeam) {
        if (defId >= 0 && !drawnDefIds.insert(defId).second) return;
        const glm::vec2 defPosM = resolveStabilizedCourtPos(sc, defId, rawPosM);
        const std::vector<glm::vec2> poly =
            floor_fx::projectCourtCirclePoly(defPosM, tp.guardContestRadiusM, g.courtRect, mapProj, floor_fx::kFloorZoneSegments);
        if (poly.size() < 3u) return;
        const ofColor defCol = teamColor(defTeam, sc.teamBranding);
        ofFill();
        ofSetColor(withAlpha(defCol, tp.scaleAlpha(0.07f)));
        draw::fillPolygon(poly);
        ofSetColor(withAlpha(defCol, tp.scaleAlpha(0.34f)));
        draw::dashedPolygon(poly, 3.2f * g.scale, 2.6f * g.scale, g.courtRect, 1.0f * g.scale * tp.chalkWidthScale);
    };

    if (sc.offenseTeam != Team::Unknown && sc.frame != nullptr) {
        for (const Track& tr : sc.frame->tracks) {
            if (tr.team == Team::Unknown || tr.team == sc.offenseTeam) continue;
            if (!tr.replayEstimated && (!tr.onCourt || (!tr.visible && tr.lostSec > kLostRadiusSec))) continue;
            if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
            drawDefZone(tr.selectionId(), tr.courtM, tr.team);
        }
    } else if (sc.matchups != nullptr) {
        for (const MatchupLink& lk : *sc.matchups) {
            Team defTeam = Team::Unknown;
            if (lk.offenseTeam == Team::A) defTeam = Team::B;
            else if (lk.offenseTeam == Team::B) defTeam = Team::A;
            else if (sc.frame != nullptr && lk.defenseId >= 0) {
                for (const Track& tr : sc.frame->tracks) {
                    if (tr.selectionId() == lk.defenseId && tr.team != Team::Unknown) {
                        defTeam = tr.team;
                        break;
                    }
                }
            }
            drawDefZone(lk.defenseId, lk.defenseM, defTeam);
        }
    }

    if (sc.matchups == nullptr || sc.matchups->empty()) {
        ofPopStyle();
        return;
    }

    for (const MatchupLink& lk : *sc.matchups) {
        if (!lk.openLook) continue;
        const glm::vec2 offPosM = resolveStabilizedCourtPos(sc, lk.offenseId, lk.offenseM);
        const std::vector<glm::vec2> openPoly =
            floor_fx::projectCourtCirclePoly(offPosM, tp.openCatchOuterM, g.courtRect, mapProj, floor_fx::kFloorZoneSegments);
        if (openPoly.size() >= 3u) {
            draw::drawPolygon(openPoly, withAlpha(p.calibOk, tp.scaleAlpha(0.13f)),
                              withAlpha(p.calibOk, tp.scaleAlpha(0.72f)), 1.3f * g.scale * tp.chalkWidthScale);
        }
    }

    dynamicLinesMesh_.clear();
    dynamicLinesMesh_.setMode(OF_PRIMITIVE_LINES);
    for (const MatchupLink& lk : *sc.matchups) {
        const glm::vec2 offS = courtToScreen(g, resolveStabilizedCourtPos(sc, lk.offenseId, lk.offenseM));
        const glm::vec2 defS = courtToScreen(g, resolveStabilizedCourtPos(sc, lk.defenseId, lk.defenseM));
        if (!containsMarker(g.courtRect, offS) && !containsMarker(g.courtRect, defS)) continue;
        const ofFloatColor lineCol(lk.openLook ? withAlpha(p.warn, 0.78f) : withAlpha(p.muted, 0.56f));
        draw::appendDashedLine(dynamicLinesMesh_, offS, defS, 4.f * g.scale, 3.f * g.scale, g.courtRect, lineCol);
    }
    if (dynamicLinesMesh_.getNumVertices() > 0) {
        ofNoFill();
        ofSetColor(255);
        ofSetLineWidth(1.25f * g.scale);
        dynamicLinesMesh_.draw();
        ofSetLineWidth(1.f);
        ofFill();
    }

    // Pass 2: Open-look studio glow halos + crisp floating distance tags.
    for (const MatchupLink& lk : *sc.matchups) {
        const glm::vec2 offS = courtToScreen(g, resolveStabilizedCourtPos(sc, lk.offenseId, lk.offenseM));
        const glm::vec2 defS = courtToScreen(g, resolveStabilizedCourtPos(sc, lk.defenseId, lk.defenseM));
        if (!containsMarker(g.courtRect, offS) && !containsMarker(g.courtRect, defS)) continue;

        if (lk.openLook && containsMarker(g.courtRect, offS)) {
            draw::disc(offS.x, offS.y, (kDotRadius + 6.2f) * g.scale, withAlpha(p.warn, 0.14f));
            draw::ring(offS.x, offS.y, (kDotRadius + 4.0f) * g.scale, withAlpha(p.warn, 0.94f),
                       1.7f * g.scale);
        }

        const glm::vec2 mid = (offS + defS) * 0.5f;
        if (containsMarker(g.courtRect, mid) && glm::distance(offS, defS) >= 24.f * g.scale) {
            const std::string lbl = fmtMeters(lk.distM) + "m";
            const float w = textWidth(fonts().mono12, lbl);
            const ofRectangle pill(mid.x - w * 0.5f - 3.5f * g.scale, mid.y - 7.f * g.scale,
                                   w + 7.f * g.scale, 14.f * g.scale);
            draw::roundedRect(pill, 2.5f * g.scale, withAlpha(p.ink, 0.88f),
                              lk.openLook ? withAlpha(p.warn, 0.55f) : withAlpha(p.ruleStrong, 0.70f), 1.f);
            textCenter(fonts().mono12, lbl, mid.x,
                       baselineForCenter(fonts().mono12, lbl, mid.y),
                       lk.openLook ? p.warn : p.muted);
        }
    }

    ofPopStyle();
}

void MinimapView::drawSelectedPairLink(const Geom& g, const MinimapScene& sc) const {
    if (sc.frame == nullptr || sc.selectedTrackId < 0 || sc.secondaryTrackId < 0 ||
        sc.selectedTrackId == sc.secondaryTrackId) {
        return;
    }

    if (sc.showMatchups && sc.matchups != nullptr) {
        for (const MatchupLink& lk : *sc.matchups) {
            const bool samePair =
                (lk.offenseId == sc.selectedTrackId && lk.defenseId == sc.secondaryTrackId) ||
                (lk.offenseId == sc.secondaryTrackId && lk.defenseId == sc.selectedTrackId);
            if (samePair) return;
        }
    }

    auto findTrack = [&](int selId) -> const Track* {
        const Track* best = nullptr;
        int bestRank = -1;
        for (const Track& tr : sc.frame->tracks) {
            if (tr.selectionId() != selId) continue;
            if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
            const int rank = (tr.onCourt && tr.visible) ? 2 : ((tr.onCourt || tr.replayEstimated) ? 1 : 0);
            if (rank > bestRank) {
                best = &tr;
                bestRank = rank;
            }
        }
        return best;
    };

    const Track* trA = findTrack(sc.selectedTrackId);
    const Track* trB = findTrack(sc.secondaryTrackId);
    if (trA == nullptr || trB == nullptr) return;

    const glm::vec2 posA = resolveStabilizedCourtPos(sc, sc.selectedTrackId, trA->courtM);
    const glm::vec2 posB = resolveStabilizedCourtPos(sc, sc.secondaryTrackId, trB->courtM);
    if (!std::isfinite(posA.x) || !std::isfinite(posA.y) ||
        !std::isfinite(posB.x) || !std::isfinite(posB.y)) {
        return;
    }

    const glm::vec2 sA = courtToScreen(g, posA);
    const glm::vec2 sB = courtToScreen(g, posB);
    glm::vec2 c0, c1;
    if (!draw::clipSegment(sA, sB, g.courtRect, c0, c1)) return;

    const float distM = glm::distance(posA, posB);
    if (!std::isfinite(distM)) return;

    const Palette& p = pal();
    const FloorTunerParams tp = sc.tuner.sanitized();
    const ofColor lineCol = (distM >= tp.openSpacingDistM)  ? p.calibOk
                          : (distM <= floor_fx::kScreenCloseDistM) ? p.warn
                                                          : p.text;

    ofPushStyle();
    ofSetColor(withAlpha(lineCol, tp.scaleAlpha(0.88f)));
    draw::dashedLine(c0, c1, 5.f * g.scale, 3.5f * g.scale, g.courtRect, 1.5f * g.scale * tp.chalkWidthScale);

    const std::string lbl = fmtMeters(distM) + "m";
    const float w = textWidth(fonts().mono12, lbl);
    const float pillW = w + 8.f * g.scale;
    const float pillH = 14.f * g.scale;
    const float pad = 2.f * g.scale;

    glm::vec2 pillCenter = (c0 + c1) * 0.5f;
    const float segPx = glm::distance(c0, c1);
    if (segPx < 28.f * g.scale) {
        glm::vec2 perp(0.f, -1.f);
        if (segPx > 1e-3f) {
            const glm::vec2 dir = (c1 - c0) / segPx;
            perp = glm::vec2(-dir.y, dir.x);
            if (perp.y > 0.f) perp = -perp;
        }
        const float offset = (kSelectRadius + 8.5f) * g.scale;
        glm::vec2 cand = pillCenter + perp * offset;
        if (cand.y - pillH * 0.5f < g.courtRect.getTop() + pad ||
            cand.y + pillH * 0.5f > g.courtRect.getBottom() - pad) {
            cand = pillCenter - perp * offset;
        }
        pillCenter = cand;
    }

    const float maxX = std::max(g.courtRect.getLeft() + pad, g.courtRect.getRight() - pillW - pad);
    const float maxY = std::max(g.courtRect.getTop() + pad, g.courtRect.getBottom() - pillH - pad);
    const ofRectangle pill(std::clamp(pillCenter.x - pillW * 0.5f, g.courtRect.getLeft() + pad, maxX),
                           std::clamp(pillCenter.y - pillH * 0.5f, g.courtRect.getTop() + pad, maxY),
                           pillW, pillH);
    draw::roundedRect(pill, 2.5f * g.scale, withAlpha(p.ink, 0.90f), withAlpha(lineCol, 0.72f), 1.f);
    textCenter(fonts().mono12, lbl, pill.x + pill.width * 0.5f,
               baselineForCenter(fonts().mono12, lbl, pill.y + pill.height * 0.5f), lineCol);
    ofPopStyle();
}

void MinimapView::drawWhatIfGhosts(const Geom& g, const MinimapScene& sc) const {
    if (!sc.whatIfOverrides) return;
    const Palette& p = pal();
    dynamicLinesMesh_.clear();
    dynamicLinesMesh_.setMode(OF_PRIMITIVE_LINES);

    for (const WhatIfOverride& ov : *sc.whatIfOverrides) {
        const glm::vec2 origS = courtToScreen(g, ov.originalM);
        const glm::vec2 editS = courtToScreen(g, ov.editedM);
        if (containsMarker(g.courtRect, origS)) {
            draw::disc(origS.x, origS.y, kDotRadius * g.scale, withAlpha(p.warn, 0.12f));
            draw::ring(origS.x, origS.y, kDotRadius * g.scale, withAlpha(p.warn, 0.62f), 1.4f * g.scale);
        }
        draw::appendDashedLine(dynamicLinesMesh_, origS, editS, 4.5f * g.scale, 3.f * g.scale,
                               g.courtRect, ofFloatColor(withAlpha(p.warn, 0.92f)));
    }
    if (dynamicLinesMesh_.getNumVertices() > 0) {
        ofNoFill();
        ofSetColor(255);
        ofSetLineWidth(1.65f * g.scale);
        dynamicLinesMesh_.draw();
        ofSetLineWidth(1.f);
        ofFill();
    }

    // Crisp vector arrowhead + displacement distance pill
    for (const WhatIfOverride& ov : *sc.whatIfOverrides) {
        const glm::vec2 origS = courtToScreen(g, ov.originalM);
        const glm::vec2 editS = courtToScreen(g, ov.editedM);
        const glm::vec2 dS = editS - origS;
        const float pxLen = glm::length(dS);
        if (pxLen < 12.f * g.scale) continue;
        const glm::vec2 dir = dS / pxLen;
        const glm::vec2 perp(-dir.y, dir.x);
        const glm::vec2 tip = editS - dir * ((kDotRadius + 2.5f) * g.scale);
        if (containsMarker(g.courtRect, tip)) {
            const float headL = 6.5f * g.scale;
            const float headW = 3.8f * g.scale;
            const glm::vec2 base = tip - dir * headL;
            ofFill();
            ofSetColor(p.warn);
            ofDrawTriangle(tip.x, tip.y,
                           base.x + perp.x * headW, base.y + perp.y * headW,
                           base.x - perp.x * headW, base.y - perp.y * headW);
        }
        const float distM = glm::distance(ov.originalM, ov.editedM);
        const glm::vec2 mid = (origS + editS) * 0.5f;
        if (distM >= 0.3f && pxLen >= 34.f * g.scale && containsMarker(g.courtRect, mid)) {
            const std::string lbl = fmtMeters(distM) + "m";
            const float w = textWidth(fonts().mono12, lbl);
            const ofRectangle pill(mid.x - w * 0.5f - 3.5f * g.scale, mid.y - 7.f * g.scale,
                                   w + 7.f * g.scale, 14.f * g.scale);
            draw::roundedRect(pill, 2.5f * g.scale, withAlpha(p.ink, 0.90f), withAlpha(p.warn, 0.72f), 1.f);
            textCenter(fonts().mono12, lbl, mid.x,
                       baselineForCenter(fonts().mono12, lbl, mid.y), p.warn);
        }
    }
}

bool MinimapView::resolvePlayerBoardGeom(const Geom& g, const Track& tr, double frameTimeSec,
                                         const std::vector<WhatIfOverride>* overrides,
                                         bool useDisplayMarkers, int hoveredTrackId,
                                         PlayerBoardGeom& out) const {
    const bool lost = !tr.replayEstimated && (!tr.visible || tr.lostSec > kLostRadiusSec);
    if (!tr.onCourt && !tr.replayEstimated && !lost) return false;
    if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) return false;

    glm::vec2 courtPos = tr.courtM;
    const bool overridden = overrides != nullptr &&
        std::any_of(overrides->begin(), overrides->end(),
                    [&](const WhatIfOverride& ov) { return ov.selectionId == tr.selectionId(); });
    if (useDisplayMarkers && !overridden) {
        const auto dmIt = displayMarkers_.find(tr.selectionId());
        if (dmIt != displayMarkers_.end() && dmIt->second.confirmed &&
            std::abs(frameTimeSec - lastTime_) <= 1e-6) {
            courtPos = dmIt->second.pos;
        }
    }
    if (!std::isfinite(courtPos.x) || !std::isfinite(courtPos.y)) return false;
    if (specLoaded_) {
        courtPos.x = std::clamp(courtPos.x, 0.f, spec_.length);
        courtPos.y = std::clamp(courtPos.y, 0.f, spec_.width);
    }
    const glm::vec2 c = courtToScreen(g, courtPos);
    if (!containsMarker(g.courtRect, c)) return false;

    float baseR = lost ? kLostRadius : kDotRadius;
    if (!lost && hoveredTrackId >= 0 && tr.selectionId() == hoveredTrackId) baseR += 1.f;

    out.courtPos  = courtPos;
    out.screenPos = c;
    out.radius    = baseR * g.scale;
    out.hitRadius = (lost ? kLostRadius : kDotRadius) * g.scale + 5.f * g.scale;
    out.lost      = lost;
    return true;
}

bool MinimapView::resolveBallDisplay(const Geom& g, const MinimapScene& sc,
                                     ResolvedBallDisplay& out) const {
    out = {};
    if (!sc.frame || !sc.frame->ball) return false;
    const ReplayBall& ball = *sc.frame->ball;
    if (!std::isfinite(ball.courtM.x) || !std::isfinite(ball.courtM.y)) return false;

    out.source   = effectiveBallSource(ball);
    out.courtPos = ball.courtM;

    if (out.source == BallSource::CarrierHold && ball.carrierSelectionId >= 0) {
        const int cid = ball.carrierSelectionId;
        const WhatIfOverride* carrierOv = nullptr;
        if (sc.whatIfOverrides != nullptr) {
            for (const WhatIfOverride& ov : *sc.whatIfOverrides) {
                if (ov.selectionId == cid &&
                    std::isfinite(ov.editedM.x) && std::isfinite(ov.editedM.y)) {
                    carrierOv = &ov;
                    break;
                }
            }
        }

        auto clampOpt = [&](glm::vec2 pos) -> glm::vec2 {
            if (specLoaded_) {
                pos.x = std::clamp(pos.x, 0.f, spec_.length);
                pos.y = std::clamp(pos.y, 0.f, spec_.width);
            }
            return pos;
        };

        for (const Track& tr : sc.frame->tracks) {
            if (tr.selectionId() != cid) continue;
            PlayerBoardGeom pg;
            if (resolvePlayerBoardGeom(g, tr, sc.frame->timeSec, sc.whatIfOverrides,
                                       sc.realReplay, sc.hoveredTrackId, pg)) {
                out.hasCarrier = true;
                out.carrierR   = pg.radius;
                if (carrierOv != nullptr) {
                    out.courtPos  = clampOpt(carrierOv->editedM);
                    out.screenPos = courtToScreen(g, out.courtPos);
                } else {
                    out.courtPos  = pg.courtPos;
                    out.screenPos = pg.screenPos;
                }
                break;
            }
        }

        if (!out.hasCarrier) {
            if (carrierOv != nullptr) {
                out.courtPos = clampOpt(carrierOv->editedM);
            }
            out.screenPos = courtToScreen(g, out.courtPos);
        } else {
            const float pipR = kCarrierPipRadius * g.scale;
            const float pipOffset = out.carrierR + pipR + kCarrierPipGap * g.scale;
            const glm::vec2 dir = carrierPipDirection(g.courtRect, out.screenPos);
            out.pipScreenPos = out.screenPos + dir * pipOffset;
        }
    } else {
        out.screenPos = courtToScreen(g, out.courtPos);
    }

    out.visible = containsMarker(g.courtRect, out.screenPos);
    return out.visible;
}

bool MinimapView::resolveBallCourtM(const Geom& g, const MinimapScene& sc,
                                    glm::vec2& outCourtM, BallSource* outSource) const {
    ResolvedBallDisplay rb;
    if (!resolveBallDisplay(g, sc, rb)) return false;
    outCourtM = rb.courtPos;
    if (outSource != nullptr) *outSource = rb.source;
    return true;
}

void MinimapView::drawCarrierHaloUnder(const Geom& g, const ResolvedBallDisplay& rb) const {
    if (!rb.visible || rb.source != BallSource::CarrierHold || !rb.hasCarrier) return;
    const glm::vec2 c = rb.screenPos;
    const float auraR = rb.carrierR + kCarrierAuraPad * g.scale;
    const float haloR = rb.carrierR + kCarrierHaloPad * g.scale;
    ofPushStyle();
    draw::disc(c.x, c.y, auraR, withAlpha(pal().warn, kCarrierAuraAlpha));
    draw::ring(c.x, c.y, haloR, withAlpha(pal().warn, kCarrierHaloAlpha), kCarrierHaloWidth * g.scale);
    ofPopStyle();
}

void MinimapView::drawPlayers(const Geom& g, const MinimapScene& sc, const ResolvedBallDisplay& rb) const {
    const FrameTracks& f = *sc.frame;
    const Palette& p = pal();

    struct Drawn {
        glm::vec2 c;
        float     r;
        bool      lost;
        Track     tr;
    };
    std::vector<Drawn> drawn;
    drawn.reserve(f.tracks.size());

    // Synthetic demo frames still include regular lost tracks; real-replay bridged markers are deduplicated in the pipeline.
    aliveScratch_.clear();
    for (const Track& tr : f.tracks) {
        if (!tr.onCourt || !tr.visible) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        aliveScratch_.push_back(courtToScreen(g, tr.courtM));
    }

    // Draw order: lost -> occluded/gap -> real visible -> hovered/selected so real visible players stay on top.
    drawOrderScratch_.resize(f.tracks.size());
    for (std::size_t i = 0; i < f.tracks.size(); ++i) drawOrderScratch_[i] = i;
    auto layerRank = [&](const Track& tr) -> int {
        const bool lost = !tr.replayEstimated && (!tr.visible || tr.lostSec > kLostRadiusSec);
        if (lost) return 0;
        const int sid = tr.selectionId();
        if (sid == sc.selectedTrackId || sid == sc.secondaryTrackId || sid == sc.hoveredTrackId) return 3;
        return (tr.visible && tr.onCourt) ? 2 : 1;
    };
    std::stable_sort(drawOrderScratch_.begin(), drawOrderScratch_.end(), [&](std::size_t a, std::size_t b) {
        return layerRank(f.tracks[a]) < layerRank(f.tracks[b]);
    });

    if (sc.realReplay) {
        dynamicTrisMesh_.clear();
        dynamicTrisMesh_.setMode(OF_PRIMITIVE_TRIANGLES);
        for (const std::size_t idx : drawOrderScratch_) {
            const Track& tr = f.tracks[idx];
            PlayerBoardGeom pg;
            if (!resolvePlayerBoardGeom(g, tr, f.timeSec, sc.whatIfOverrides, sc.realReplay, sc.hoveredTrackId, pg) ||
                pg.lost) {
                continue;
            }
            const auto dmIt = displayMarkers_.find(tr.selectionId());
            if (dmIt == displayMarkers_.end() || !dmIt->second.confirmed) continue;
            const glm::vec2 vel = dmIt->second.vel;
            const float spd = glm::length(vel);
            if (!std::isfinite(spd) || spd < 0.75f) continue;
            const glm::vec2 dir = vel / spd;
            const glm::vec2 perp(-dir.y, dir.x);
            const float tipDist = pg.radius + 5.2f * g.scale;
            const float baseDist = pg.radius + 1.4f * g.scale;
            const float halfW = 3.0f * g.scale;
            const glm::vec2 tip = pg.screenPos + dir * tipDist;
            if (!containsMarker(g.courtRect, tip)) continue;
            const glm::vec2 bL = pg.screenPos + dir * baseDist + perp * halfW;
            const glm::vec2 bR = pg.screenPos + dir * baseDist - perp * halfW;
            const ofFloatColor chevCol(withAlpha(teamColor(tr.team, sc.teamBranding), 0.92f));
            dynamicTrisMesh_.addVertex(glm::vec3(tip.x, tip.y, 0.f)); dynamicTrisMesh_.addColor(chevCol);
            dynamicTrisMesh_.addVertex(glm::vec3(bL.x, bL.y, 0.f));   dynamicTrisMesh_.addColor(chevCol);
            dynamicTrisMesh_.addVertex(glm::vec3(bR.x, bR.y, 0.f));   dynamicTrisMesh_.addColor(chevCol);
        }
        if (dynamicTrisMesh_.getNumVertices() > 0) {
            ofFill();
            ofSetColor(255);
            dynamicTrisMesh_.draw();
        }
    }

    for (const std::size_t idx : drawOrderScratch_) {
        const Track& tr = f.tracks[idx];
        PlayerBoardGeom pg;
        if (!resolvePlayerBoardGeom(g, tr, f.timeSec, sc.whatIfOverrides, sc.realReplay, sc.hoveredTrackId, pg)) {
            continue;
        }
        const bool lost = pg.lost;
        const glm::vec2 c = pg.screenPos;

        if (lost) {
            bool shadowed = false;
            for (const glm::vec2& alivePt : aliveScratch_) {
                if (glm::length(alivePt - c) < 14.f * g.scale) { shadowed = true; break; }
            }
            if (shadowed) continue;
        }

        const float r = pg.radius;

        if (lost) {
            // sec. 4.2: lost > 2s -> radius 5px, solid muted dot, no label
            draw::disc(c.x, c.y, r, p.muted);
        } else {
            const ofImage* logo = nullptr;
            if (sc.teamLogos != nullptr) {
                if (tr.team == Team::A && (*sc.teamLogos)[0].isAllocated()) logo = &(*sc.teamLogos)[0];
                else if (tr.team == Team::B && (*sc.teamLogos)[1].isAllocated()) logo = &(*sc.teamLogos)[1];
            }
            if (logo != nullptr) {
                const float strokeW = kDotStroke * g.scale;
                const ofColor tc = teamColor(tr.team, sc.teamBranding);
                draw::disc(c.x + 1.0f * g.scale, c.y + 1.8f * g.scale,
                           r + std::max(1.3f, strokeW * 0.90f), withAlpha(p.ink, 0.45f));
                draw::disc(c.x, c.y, r + std::max(1.2f, strokeW * 0.90f), p.ink);
                draw::disc(c.x, c.y, r, withAlpha(p.panelElevated, 0.98f));
                const float maxDim = std::max(1.f, std::max(logo->getWidth(), logo->getHeight()));
                const float fit = (r * 1.84f) / maxDim;
                const float lw = logo->getWidth() * fit;
                const float lh = logo->getHeight() * fit;
                ofSetColor(ofColor::white);
                logo->draw(c.x - lw * 0.5f, c.y - lh * 0.5f, lw, lh);
                draw::ring(c.x, c.y, r, withAlpha(tc, 0.95f), std::max(1.25f, strokeW * 0.95f));
            } else {
                drawTeamMarker(c, r, kDotStroke * g.scale, tr.team, sc.teamBranding);
            }
        }
        drawn.push_back(Drawn{c, r, lost, tr});
    }

    if (sc.selectedTrackId >= 0 || sc.secondaryTrackId >= 0) {
        for (const Drawn& d : drawn) {
            const int sid = d.tr.selectionId();
            if (sid == sc.selectedTrackId || sid == sc.secondaryTrackId) {
                const ofColor ringCol = (sid == sc.selectedTrackId) ? p.text : p.warn;
                const float selR = kSelectRadius * g.scale;
                draw::disc(d.c.x, d.c.y, selR + 2.5f * g.scale, withAlpha(ringCol, 0.12f));
                draw::ring(d.c.x, d.c.y, selR, ringCol, kRingStroke * g.scale);
            }
        }
    }

    // Place labels in priority order (selected, hovered, draw order) into free space without shifting font size or player dots.
    if (!sc.drawLabels) return;

    struct LabelCand {
        const Drawn* player;
        std::string text;
        int prio;
    };
    std::vector<LabelCand> cands;
    cands.reserve(drawn.size());

    for (const Drawn& d : drawn) {
        if (d.lost || (sc.realReplay && d.tr.jerseyNumber.empty())) continue;
        const std::string text = sc.realReplay ? d.tr.jerseyNumber :
            ((d.tr.playerIndex >= 0) ? std::to_string(d.tr.playerIndex) : std::to_string(d.tr.id));
        const int selection = d.tr.selectionId();
        const int prio = (selection == sc.selectedTrackId || selection == sc.secondaryTrackId)
                             ? 0
                             : (selection == sc.hoveredTrackId ? 1 : 2);
        cands.push_back({&d, text, prio});
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const LabelCand& a, const LabelCand& b) { return a.prio < b.prio; });

    placedScratch_.clear();
    if (rb.visible) {
        if (rb.source == BallSource::CarrierHold && rb.hasCarrier) {
            const float r = (kCarrierPipRadius + kCarrierPipCasingPad + 1.0f) * g.scale;
            if (containsMarker(g.courtRect, rb.pipScreenPos)) {
                placedScratch_.emplace_back(rb.pipScreenPos.x - r, rb.pipScreenPos.y - r, 2.f * r, 2.f * r);
            }
        } else {
            const float r = (kBallRadius + 1.5f) * g.scale;
            placedScratch_.emplace_back(rb.screenPos.x - r, rb.screenPos.y - r, 2.f * r, 2.f * r);
        }
    }
    for (const LabelCand& c : cands) {
        const Drawn& d = *c.player;
        const float w = textWidth(fonts().button13, c.text);
        const float by = baselineForCenter(fonts().button13, c.text, d.c.y);
        const float offset = d.r + kLabelGap * g.scale;
        const bool hot = c.prio < 2;
        const int selKey = d.tr.selectionId();
        const ofColor tc = teamColor(d.tr.team, sc.teamBranding);
        int preferredSide = 1;
        if (sc.realReplay) {
            const auto dmIt = displayMarkers_.find(selKey);
            if (dmIt != displayMarkers_.end() && dmIt->second.labelSide != 0) {
                preferredSide = dmIt->second.labelSide;
            }
        }
        const std::array<int, 2> sideOrder = (preferredSide < 0) ? std::array<int, 2>{-1, 1} : std::array<int, 2>{1, -1};
        bool placedLabel = false;
        auto tryPlaceLabel = [&](float lx, float lby, int rememberSide) -> bool {
            if (lx < g.courtRect.getLeft() || lx + w > g.courtRect.getRight()) return false;
            const ofRectangle box(lx - 2.5f * g.scale, lby - kLabelFont * g.scale,
                                  w + 5.f * g.scale, kLabelFont * g.scale + 3.5f * g.scale);
            if (box.y < g.courtRect.getTop() - 2.f || box.getBottom() > g.courtRect.getBottom() + 2.f) return false;
            if (!hot && std::any_of(drawn.begin(), drawn.end(), [&](const Drawn& other) {
                return &other != &d && rectsOverlap(box,
                    ofRectangle(other.c.x - other.r, other.c.y - other.r, 2.f * other.r, 2.f * other.r));
            })) return false;
            // Keep a gap between adjacent jersey labels so two neighboring numbers do not read as one.
            const ofRectangle clashBox(box.x - 3.f, box.y, box.width + 6.f, box.height);
            if (std::any_of(placedScratch_.begin(), placedScratch_.end(), [&](const ofRectangle& pr) {
                return rectsOverlap(pr, clashBox);
            })) return false;
            placedScratch_.push_back(clashBox);
            if (sc.realReplay && rememberSide != 0) {
                const auto dmIt = displayMarkers_.find(selKey);
                if (dmIt != displayMarkers_.end()) dmIt->second.labelSide = rememberSide;
            }
            draw::roundedRect(box, 2.5f * g.scale,
                              withAlpha(p.ink, hot ? 0.94f : 0.80f),
                              hot ? withAlpha(p.text, 0.82f) : withAlpha(tc, 0.42f), 1.f);
            textLeft(fonts().button13, c.text, lx, lby, p.text);
            return true;
        };
        for (const int side : sideOrder) {
            const float x = (side > 0) ? (d.c.x + offset) : (d.c.x - offset - w);
            if (tryPlaceLabel(x, by, side)) {
                placedLabel = true;
                break;
            }
        }
        if (!placedLabel) {
            // Crowded paint fallback: try centered above or below the badge when both horizontal sides clash.
            const float cx = std::clamp(d.c.x - w * 0.5f, g.courtRect.getLeft() + 2.f,
                                        std::max(g.courtRect.getLeft() + 2.f, g.courtRect.getRight() - w - 2.f));
            const float aboveBy = baselineForCenter(fonts().button13, c.text,
                                                    d.c.y - d.r - (kLabelFont * 0.5f + 2.f) * g.scale);
            const float belowBy = baselineForCenter(fonts().button13, c.text,
                                                    d.c.y + d.r + (kLabelFont * 0.5f + 3.f) * g.scale);
            if (!tryPlaceLabel(cx, aboveBy, 0)) {
                tryPlaceLabel(cx, belowBy, 0);
            }
        }
    }
}

void MinimapView::drawBall(const Geom& g, const MinimapScene& sc, const ResolvedBallDisplay& rb) const {
    if (!rb.visible) return;
    const Palette& p = pal();
    const glm::vec2 center = rb.screenPos;
    const float r = kBallRadius * g.scale;
    ofPushStyle();

    if (sc.realReplay && rb.source != BallSource::CarrierHold && ballTrail_.size() >= 2u && sc.frame != nullptr) {
        const double now = sc.frame->timeSec;
        if (std::abs(ballTrail_.back().t - now) <= 0.08) {
            dynamicTrisMesh_.clear();
            dynamicTrisMesh_.setMode(OF_PRIMITIVE_TRIANGLES);
            for (std::size_t i = 1; i < ballTrail_.size(); ++i) {
                glm::vec2 a, b;
                if (!draw::clipSegment(courtToScreen(g, ballTrail_[i - 1].m),
                                       courtToScreen(g, ballTrail_[i].m), g.courtRect, a, b)) {
                    continue;
                }
                const float fade = ofClamp(1.f - static_cast<float>(now - ballTrail_[i].t) / 0.42f, 0.f, 1.f);
                draw::appendRibbon(dynamicTrisMesh_, a, b, std::max(1.f, (1.2f + 2.4f * fade) * g.scale),
                                   ofFloatColor(withAlpha(p.ball, 0.42f * fade)));
            }
            if (dynamicTrisMesh_.getNumVertices() > 0) {
                ofFill();
                ofSetColor(255);
                dynamicTrisMesh_.draw();
            }
        }
    }

    if (rb.source == BallSource::CarrierHold) {
        const float pipR = kCarrierPipRadius * g.scale;
        if (rb.hasCarrier) {
            const glm::vec2 pipC = rb.pipScreenPos;
            if (containsMarker(g.courtRect, pipC)) {
                draw::disc(pipC.x, pipC.y, pipR + 2.2f * g.scale, withAlpha(p.warn, 0.24f));
                draw::disc(pipC.x, pipC.y, pipR + kCarrierPipCasingPad * g.scale, withAlpha(p.ink, 0.94f));
                draw::disc(pipC.x, pipC.y, pipR, p.ball);
                draw::ring(pipC.x, pipC.y, pipR, withAlpha(p.warn, 0.85f), 0.9f * g.scale);
            }
        } else {
            // Fallback when matched carrier track is absent from the frame.
            draw::disc(center.x, center.y, r + kCarrierAuraPad * g.scale,
                       withAlpha(p.warn, kCarrierAuraAlpha));
            draw::ring(center.x, center.y, r + kCarrierHaloPad * g.scale,
                       withAlpha(p.warn, kCarrierHaloAlpha), kCarrierHaloWidth * g.scale);
            draw::disc(center.x, center.y, pipR + kCarrierPipCasingPad * g.scale, withAlpha(p.ink, 0.90f));
            draw::disc(center.x, center.y, pipR, withAlpha(p.ball, 0.92f));
        }
        ofPopStyle();
        return;
    }

    if (rb.source == BallSource::Interpolated) {
        draw::disc(center.x, center.y, r + 4.0f * g.scale, withAlpha(p.ball, 0.16f));
        draw::ring(center.x, center.y, r + kBallInterpRingPad * g.scale,
                   withAlpha(p.ball, kBallInterpRingAlpha), kBallInterpRingWidth * g.scale);
        draw::disc(center.x, center.y, r + 1.2f * g.scale, withAlpha(p.ink, 0.78f));
        draw::disc(center.x, center.y, r, withAlpha(p.ball, kBallInterpAlpha));
        ofSetColor(withAlpha(p.ink, 0.65f));
        ofSetLineWidth(g.scale);
        ofDrawLine(center.x - 0.73f * r, center.y - 0.57f * r, center.x + 0.73f * r, center.y + 0.57f * r);
        ofDrawLine(center.x + 0.55f * r, center.y - 0.72f * r, center.x - 0.55f * r, center.y + 0.72f * r);
        ofPopStyle();
        return;
    }

    draw::disc(center.x, center.y, r + 4.2f * g.scale, withAlpha(p.ball, 0.22f));
    ofFill();
    ofSetColor(p.ink);
    ofDrawCircle(center.x, center.y, r + 1.5f * g.scale);
    ofSetColor(p.ball);
    ofDrawCircle(center.x, center.y, r);
    draw::disc(center.x - r * 0.24f, center.y - r * 0.24f, r * 0.34f, withAlpha(ofColor::white, 0.24f));
    ofSetColor(p.ink);
    ofSetLineWidth(g.scale);
    ofDrawLine(center.x - 0.73f * r, center.y - 0.57f * r, center.x + 0.73f * r, center.y + 0.57f * r);
    ofDrawLine(center.x + 0.55f * r, center.y - 0.72f * r, center.x - 0.55f * r, center.y + 0.72f * r);
    ofPopStyle();
}

void MinimapView::drawAttackArrow(const Geom& g, const MinimapScene& sc) const {
    const Palette& p      = pal();
    const float    inset  = space::kInset * g.scale;
    const int      dir    = resolveAttackDirection(sc.attackHalf);
    const bool     hasOff = (sc.offenseTeam != Team::Unknown);
    if (dir == 0 && !hasOff) return;
    const ofColor  accent = hasOff ? teamColor(sc.offenseTeam, sc.teamBranding) : p.muted;
    const std::string lbl = hasOff
        ? (std::string(teamCode(sc.offenseTeam, sc.teamBranding)) + " OFF")
        : "ATTACK";
    const float arrowLen = (dir != 0) ? (14.f * g.scale) : 0.f;
    const float txtW     = textWidth(fonts().section11, lbl);
    const float gap      = (dir != 0) ? (6.f * g.scale) : 0.f;
    const float dotPart  = hasOff ? 10.f * g.scale : 0.f;
    const float totalW   = dotPart + txtW + gap + arrowLen;
    const float rx       = g.block.getRight() - inset;
    const float lx       = rx - totalW;
    const float cy       = g.block.y + 11.f * g.scale;

    if (hasOff) {
        draw::disc(lx + 3.f * g.scale, cy, 3.f * g.scale, accent);
    }
    textLeft(fonts().section11, lbl, lx + dotPart, baselineForCenter(fonts().section11, lbl, cy),
             hasOff ? p.text : p.muted);
    if (dir != 0) {
        draw::attackArrow(lx + dotPart + txtW + gap, cy - arrowLen * 0.5f, arrowLen, dir,
                          hasOff ? withAlpha(p.text, 0.85f) : p.muted);
    }
}

void MinimapView::drawPlayerInspector(const Geom& g, const MinimapScene& sc) const {
    const float bottomMargin = g.block.getBottom() - g.courtRect.getBottom();
    if (bottomMargin < 30.f * g.scale) return;

    const Palette& p     = pal();
    const float    inset = space::kInset * g.scale;
    const float    cy    = g.courtRect.getBottom() + bottomMargin * 0.5f + 2.f * g.scale;
    const float    leftX = g.block.x + inset;
    const float    rightX = g.block.getRight() - inset;

    const int inspectId = (sc.hoveredTrackId >= 0) ? sc.hoveredTrackId : sc.selectedTrackId;
    const Track* inspected = nullptr;
    if (inspectId >= 0 && sc.frame != nullptr) {
        for (const Track& tr : sc.frame->tracks) {
            if (tr.selectionId() == inspectId) {
                inspected = &tr;
                break;
            }
        }
    }

    if (inspected != nullptr) {
        auto canonicalizeJersey = [](const std::string& raw) -> std::string {
            std::size_t b = 0u;
            std::size_t e = raw.size();
            while (b < e && static_cast<unsigned char>(raw[b]) <= 0x20u) ++b;
            while (e > b && static_cast<unsigned char>(raw[e - 1u]) <= 0x20u) --e;
            if (b < e && raw[b] == '#') {
                ++b;
                while (b < e && static_cast<unsigned char>(raw[b]) <= 0x20u) ++b;
            }
            if (b >= e) return {};
            std::string s = raw.substr(b, e - b);
            if (s == "00") return "00";
            bool allDigits = true;
            for (char c : s) {
                if (c < '0' || c > '9') { allDigits = false; break; }
            }
            if (allDigits) {
                std::size_t nz = 0u;
                while (nz + 1u < s.size() && s[nz] == '0') ++nz;
                return s.substr(nz);
            }
            std::string out;
            out.reserve(s.size());
            for (char c : s) {
                if (c >= 'a' && c <= 'z') out.push_back(static_cast<char>(c - 'a' + 'A'));
                else if ((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) out.push_back(c);
            }
            return out;
        };
        auto lookupName = [&](Team tm, const std::string& jersey) -> std::string {
            if (jersey.empty()) return {};
            const auto* m = (tm == Team::A) ? sc.rosterNamesA : ((tm == Team::B) ? sc.rosterNamesB : nullptr);
            if (m == nullptr || m->empty()) return {};
            auto it = m->find(jersey);
            if (it != m->end() && !it->second.empty()) return it->second;
            const std::string canon = canonicalizeJersey(jersey);
            if (!canon.empty() && canon != jersey) {
                it = m->find(canon);
                if (it != m->end() && !it->second.empty()) return it->second;
            }
            return {};
        };
        auto fitText = [](const ofTrueTypeFont& f, const std::string& s, float maxW) -> std::string {
            return utf8FitWidth(f, s, maxW);
        };

        const ofRectangle barR(leftX - 4.f * g.scale, cy - 11.f * g.scale,
                               (rightX - leftX) + 8.f * g.scale, 22.f * g.scale);
        draw::roundedRect(barR, 3.f * g.scale, withAlpha(p.ink, 0.72f), p.rule, 1.f);

        const ofColor tc = teamColor(inspected->team, sc.teamBranding);
        float cx = leftX + 2.f * g.scale;
        draw::disc(cx + 3.5f * g.scale, cy, 3.5f * g.scale, tc);
        cx += 12.f * g.scale;

        std::string name = std::string(teamCode(inspected->team, sc.teamBranding));
        std::string rosterShort;
        if (sc.realReplay) {
            name += inspected->jerseyNumber.empty() ? (" ID " + std::to_string(inspected->id))
                                                    : (" #" + inspected->jerseyNumber);
            if (!inspected->jerseyNumber.empty()) {
                rosterShort = lookupName(inspected->team, inspected->jerseyNumber);
            }
        } else {
            name += " #" + std::to_string((inspected->playerIndex >= 0) ? inspected->playerIndex : inspected->id);
        }
        textLeft(fonts().button13, name, cx, baselineForCenter(fonts().button13, name, cy), p.text);
        cx += textWidth(fonts().button13, name) + 8.f * g.scale;

        std::string coords = "(" + fmtMeters(inspected->courtM.x) + ", " +
                             fmtMeters(inspected->courtM.y) + "m)";
        if (inspected->replayEstimated || inspected->positionEstimated || inspected->occluded) {
            coords += "  EST";
        }
        const float coordsW = textWidth(fonts().mono12, coords);

        std::string rightTxt;
        ofColor rightCol = p.muted;
        if (sc.matchups != nullptr) {
            auto labelFor = [&](int sid) -> std::string {
                if (sc.frame == nullptr) return "#" + std::to_string(sid);
                for (const Track& q : sc.frame->tracks) {
                    if (q.selectionId() != sid) continue;
                    std::string s = teamCode(q.team, sc.teamBranding);
                    if (!q.jerseyNumber.empty()) s += " #" + q.jerseyNumber;
                    else if (q.playerIndex >= 0) s += " #" + std::to_string(q.playerIndex);
                    return s;
                }
                return "#" + std::to_string(sid);
            };
            for (const MatchupLink& lk : *sc.matchups) {
                if (lk.offenseId == inspectId) {
                    rightTxt = (lk.openLook ? "OPEN " : "DEF ") + labelFor(lk.defenseId) +
                               " " + fmtMeters(lk.distM) + "m";
                    rightCol = lk.openLook ? p.warn : p.text;
                    break;
                }
                if (lk.defenseId == inspectId) {
                    rightTxt = "GUARDING " + labelFor(lk.offenseId) + " " + fmtMeters(lk.distM) + "m";
                    rightCol = p.text;
                    break;
                }
            }
        }
        const float rightW = rightTxt.empty() ? 0.f : textWidth(fonts().mono12, rightTxt);

        if (!rosterShort.empty()) {
            const float reserveCoords = coordsW + 10.f * g.scale;
            const float reserveRight  = rightTxt.empty() ? 0.f : (rightW + 12.f * g.scale);
            const float budgetWithRight = rightX - cx - reserveCoords - reserveRight;
            const float budgetNoRight   = rightX - cx - reserveCoords;
            const float nameBudget = (!rightTxt.empty() && budgetWithRight >= 48.f * g.scale)
                                         ? budgetWithRight
                                         : budgetNoRight;
            const std::string shownName = fitText(fonts().name12, rosterShort, nameBudget);
            if (!shownName.empty()) {
                textLeft(fonts().name12, shownName, cx, baselineForCenter(fonts().name12, shownName, cy),
                         withAlpha(p.text, 0.90f));
                cx += textWidth(fonts().name12, shownName) + 10.f * g.scale;
            }
        }

        if (cx + coordsW <= rightX + 1.f) {
            textLeft(fonts().mono12, coords, cx, baselineForCenter(fonts().mono12, coords, cy), p.muted);
        }

        const float leftEnd = cx + coordsW + 12.f * g.scale;
        if (!rightTxt.empty() && (rightX - rightW) >= leftEnd) {
            textRight(fonts().mono12, rightTxt, rightX,
                      baselineForCenter(fonts().mono12, rightTxt, cy), rightCol);
        }
        return;
    }

    // Quiet negative space at rest; only surface active What-If notice when displaced.
    if (sc.whatIfActive) {
        const std::string msg = "WHAT-IF ACTIVE  " + std::string(kMiddle) + "  0 to reset";
        textCenter(fonts().mono12, msg, g.block.x + g.block.width * 0.5f,
                   baselineForCenter(fonts().mono12, msg, cy), p.warn);
    }
}

int MinimapView::hitTest(const Geom& g, const glm::vec2& screen, const FrameTracks& f,
                         const std::vector<WhatIfOverride>* overrides) const {
    int   best     = -1;
    float bestDist = 1e9f;
    for (const Track& tr : f.tracks) {
        PlayerBoardGeom pg;
        if (!resolvePlayerBoardGeom(g, tr, f.timeSec, overrides, true, -1, pg)) continue;
        const float dist = glm::length(screen - pg.screenPos);
        if (dist <= pg.hitRadius && dist < bestDist) {
            bestDist = dist;
            best     = tr.selectionId();
        }
    }
    return best;
}

} // namespace ui
} // namespace bv
