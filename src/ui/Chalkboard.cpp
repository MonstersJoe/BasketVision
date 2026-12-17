#include "Chalkboard.h"

#include "DrawUtil.h"
#include "FloorOcclusion.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace bv {
namespace ui {
namespace {

constexpr float kMinStrokeLenM  = 0.25f;
constexpr float kArrowWingLenM  = 0.48f;
constexpr float kArrowWingRad   = 0.49f;  // ~28 degrees
constexpr float kScreenBarHalfM = 0.48f;  // 0.96 m full perpendicular T-bar width
constexpr float kPassDashM      = 0.55f;
constexpr float kPassGapM       = 0.35f;
constexpr float kMinZoneRadM    = 0.45f;
constexpr float kMaxZoneRadM    = 3.50f;
constexpr int   kZoneSegments   = 32;

const Track* findEligibleTrack(const FrameTracks& frame, int selectionId) {
    if (selectionId < 0) return nullptr;
    const Track* fallback = nullptr;
    for (const Track& tr : frame.tracks) {
        if (tr.selectionId() != selectionId) continue;
        if (!tr.onCourt && !tr.replayEstimated) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        if (tr.onCourt && !tr.replayEstimated) return &tr;
        if (fallback == nullptr) fallback = &tr;
    }
    return fallback;
}

void appendCapOctagon(ofMesh& mesh, const glm::vec2& c, float r, const ofFloatColor& col) {
    if (r <= 0.25f) return;
    constexpr int kSides = 8;
    const glm::vec3 ctr(c.x, c.y, 0.f);
    for (int i = 0; i < kSides; ++i) {
        const float a0 = (6.28318530718f * static_cast<float>(i)) / static_cast<float>(kSides);
        const float a1 = (6.28318530718f * static_cast<float>(i + 1)) / static_cast<float>(kSides);
        mesh.addVertex(ctr); mesh.addColor(col);
        mesh.addVertex(glm::vec3(c.x + r * std::cos(a0), c.y + r * std::sin(a0), 0.f)); mesh.addColor(col);
        mesh.addVertex(glm::vec3(c.x + r * std::cos(a1), c.y + r * std::sin(a1), 0.f)); mesh.addColor(col);
    }
}

void appendTaperedRibbon(ofMesh& mesh, const glm::vec2& a, const glm::vec2& b,
                         float widthA, float widthB, const ofFloatColor& col) {
    const float wA = std::max(0.8f, widthA);
    const float wB = std::max(0.8f, widthB);
    const float rA = wA * 0.5f;
    const float rB = wB * 0.5f;
    const glm::vec2 d = b - a;
    const float len = glm::length(d);
    if (len < 0.25f) {
        appendCapOctagon(mesh, a, std::max(rA, rB), col);
        return;
    }
    const glm::vec2 n(-d.y / len, d.x / len);
    const glm::vec3 v0(a.x + n.x * rA, a.y + n.y * rA, 0.f);
    const glm::vec3 v1(b.x + n.x * rB, b.y + n.y * rB, 0.f);
    const glm::vec3 v2(b.x - n.x * rB, b.y - n.y * rB, 0.f);
    const glm::vec3 v3(a.x - n.x * rA, a.y - n.y * rA, 0.f);
    mesh.addVertex(v0); mesh.addColor(col);
    mesh.addVertex(v1); mesh.addColor(col);
    mesh.addVertex(v2); mesh.addColor(col);
    mesh.addVertex(v0); mesh.addColor(col);
    mesh.addVertex(v2); mesh.addColor(col);
    mesh.addVertex(v3); mesh.addColor(col);
    appendCapOctagon(mesh, a, rA, col);
    appendCapOctagon(mesh, b, rB, col);
}

// Build a perspective-projected convex arrowhead triangle in court metres, clipped to clipRect.
std::vector<glm::vec2> projectArrowHeadPoly(const ChalkStroke& st, const ofRectangle& clipRect,
                                            const Chalkboard::CourtProjector& project) {
    if (st.tool != ChalkTool::RunArrow && st.tool != ChalkTool::PassArrow) return {};
    const glm::vec2 diff = st.endM - st.startM;
    const float len = glm::length(diff);
    if (len < 1e-3f) return {};
    const glm::vec2 dir = diff / len;
    const float wing = std::min(kArrowWingLenM * 1.18f, len * 0.45f);
    const float cs = std::cos(kArrowWingRad);
    const float sn = std::sin(kArrowWingRad);
    const glm::vec2 back = -dir;
    const glm::vec2 wL(back.x * cs - back.y * sn, back.x * sn + back.y * cs);
    const glm::vec2 wR(back.x * cs + back.y * sn, -back.x * sn + back.y * cs);

    const glm::vec2 p0 = project(st.endM);
    const glm::vec2 p1 = project(st.endM + wL * wing);
    const glm::vec2 p2 = project(st.endM + wR * wing);
    if (!floor_fx::isSaneScreenPt(p0) || !floor_fx::isSaneScreenPt(p1) || !floor_fx::isSaneScreenPt(p2)) return {};
    return draw::clipPolygon({p0, p1, p2}, clipRect);
}

} // namespace

bool Chalkboard::strokeActiveAt(const ChalkStroke& s, int frameIndex) {
    if (frameIndex < 0) return true;
    return frameIndex >= s.startFrame && frameIndex <= s.endFrame;
}

ofColor Chalkboard::strokeColor(const ChalkStroke& s, const TeamBranding& branding) {
    if (s.colorTeam != Team::Unknown) return teamColor(s.colorTeam, branding);
    switch (s.tool) {
        case ChalkTool::PassArrow:  return pal().calibOk;
        case ChalkTool::ScreenBar:  return pal().text;
        case ChalkTool::ZoneCircle: return pal().warn;
        case ChalkTool::RunArrow:
        default:                    return pal().warn;
    }
}

Chalkboard::ResolvedChalkStroke Chalkboard::resolveStroke(const ChalkStroke& st, const FrameTracks* frame,
                                                            float arrivalRadiusM) {
    ResolvedChalkStroke out;
    out.stroke = st;
    if (frame == nullptr) return out;
    const float arriveR = (std::isfinite(arrivalRadiusM) && arrivalRadiusM >= 0.f)
                              ? arrivalRadiusM
                              : kArrivalRadiusM;

    if (st.anchorStartId >= 0 && st.tool != ChalkTool::ZoneCircle) {
        if (const Track* tr = findEligibleTrack(*frame, st.anchorStartId)) {
            out.stroke.startM = tr->courtM;
            out.startAnchored = true;
            if ((st.tool == ChalkTool::RunArrow || st.tool == ChalkTool::ScreenBar) &&
                std::isfinite(st.endM.x) && std::isfinite(st.endM.y)) {
                out.arrived = (glm::distance(tr->courtM, st.endM) <= arriveR);
            }
        }
    }

    if (st.anchorEndId >= 0 && st.tool == ChalkTool::PassArrow && st.anchorEndId != st.anchorStartId) {
        if (const Track* tr = findEligibleTrack(*frame, st.anchorEndId)) {
            out.stroke.endM = tr->courtM;
            out.endAnchored = true;
        }
    }

    return out;
}

int Chalkboard::findSnapPlayer(const FrameTracks& frame, const glm::vec2& courtPt,
                               float maxDistM, int excludeSelectionId) {
    if (!std::isfinite(courtPt.x) || !std::isfinite(courtPt.y) ||
        !std::isfinite(maxDistM) || maxDistM < 0.f) {
        return -1;
    }
    int   bestId   = -1;
    float bestDist = std::numeric_limits<float>::infinity();
    for (const Track& tr : frame.tracks) {
        if (!tr.onCourt && !tr.replayEstimated) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        const int sid = tr.selectionId();
        if (sid < 0 || sid == excludeSelectionId) continue;
        const float d = glm::distance(tr.courtM, courtPt);
        if (d <= maxDistM && (bestId < 0 || d < bestDist)) {
            bestId   = sid;
            bestDist = d;
        }
    }
    return bestId;
}

ofColor Chalkboard::resolvedStrokeColor(const ResolvedChalkStroke& r, const TeamBranding& branding) {
    if (r.arrived && r.stroke.colorTeam == Team::Unknown) return pal().calibOk;
    return strokeColor(r.stroke, branding);
}

void Chalkboard::emitProjectedStroke(const ChalkStroke& st, const ofRectangle& clipRect,
                                     const CourtProjector& project,
                                     const SegmentSink& onSegment,
                                     const ZonePolySink& onZonePoly) {
    if (!project) return;
    const glm::vec2 diff = st.endM - st.startM;
    const float len = glm::length(diff);
    if (len < 1e-3f) return;

    const glm::vec2 dir = diff / len;
    const glm::vec2 perp(-dir.y, dir.x);

    if (st.tool == ChalkTool::ZoneCircle) {
        if (!onZonePoly) return;
        const float r = std::max(kMinZoneRadM, std::min(kMaxZoneRadM, len));
        const std::vector<glm::vec2> clipped =
            floor_fx::projectCourtCirclePoly(st.startM, r, clipRect, project, kZoneSegments);
        if (clipped.size() >= 3u) onZonePoly(clipped);
        return;
    }

    if (!onSegment) return;
    auto emitSeg = [&](const glm::vec2& aM, const glm::vec2& bM, float widthScale) {
        const glm::vec2 aS = project(aM);
        const glm::vec2 bS = project(bM);
        if (!floor_fx::isSaneScreenPt(aS) || !floor_fx::isSaneScreenPt(bS)) return;
        glm::vec2 c0, c1;
        if (draw::clipSegment(aS, bS, clipRect, c0, c1)) onSegment(c0, c1, widthScale);
    };

    if (st.tool == ChalkTool::PassArrow) {
        floor_fx::emitCourtDashedLine(
            st.startM, st.endM, kPassDashM, kPassGapM, clipRect, project,
            [&](const glm::vec2& c0, const glm::vec2& c1) { onSegment(c0, c1, 1.f); });
    } else {
        constexpr int kSteps = 8;
        for (int i = 0; i < kSteps; ++i) {
            const float f0 = static_cast<float>(i) / static_cast<float>(kSteps);
            const float f1 = static_cast<float>(i + 1) / static_cast<float>(kSteps);
            emitSeg(st.startM + diff * f0, st.startM + diff * f1, 1.f);
        }
    }

    if (st.tool == ChalkTool::RunArrow || st.tool == ChalkTool::PassArrow) {
        const float wing = std::min(kArrowWingLenM, len * 0.45f);
        const float cs = std::cos(kArrowWingRad);
        const float sn = std::sin(kArrowWingRad);
        const glm::vec2 back = -dir;
        const glm::vec2 wL(back.x * cs - back.y * sn, back.x * sn + back.y * cs);
        const glm::vec2 wR(back.x * cs + back.y * sn, -back.x * sn + back.y * cs);
        emitSeg(st.endM, st.endM + wL * wing, 1.f);
        emitSeg(st.endM, st.endM + wR * wing, 1.f);
    } else if (st.tool == ChalkTool::ScreenBar) {
        emitSeg(st.endM - perp * kScreenBarHalfM, st.endM + perp * kScreenBarHalfM, 1.35f);
    }
}

ChalkTool Chalkboard::cycleTool() {
    const int next = (static_cast<int>(tool_) + 1) % 5;
    tool_ = static_cast<ChalkTool>(next);
    cancelStroke();
    return tool_;
}

const char* Chalkboard::toolName(ChalkTool t) {
    switch (t) {
        case ChalkTool::RunArrow:   return "RUN";
        case ChalkTool::PassArrow:  return "PASS";
        case ChalkTool::ScreenBar:  return "SCREEN";
        case ChalkTool::ZoneCircle: return "ZONE";
        case ChalkTool::Off:
        default:                    return "OFF";
    }
}

void Chalkboard::beginStroke(const glm::vec2& startM, int startFrame, int endFrame,
                             Team colorTeam, int anchorStartId) {
    if (tool_ == ChalkTool::Off) return;
    preview_.tool          = tool_;
    preview_.startM        = startM;
    preview_.endM          = startM;
    preview_.startFrame    = std::min(startFrame, endFrame);
    preview_.endFrame      = std::max(startFrame, endFrame);
    preview_.colorTeam     = colorTeam;
    preview_.anchorStartId = (tool_ == ChalkTool::ZoneCircle) ? -1 : anchorStartId;
    preview_.anchorEndId   = -1;
    drawing_               = true;
}

void Chalkboard::updateStroke(const glm::vec2& endM, int anchorEndId) {
    if (!drawing_) return;
    preview_.endM = endM;
    preview_.anchorEndId = (preview_.tool == ChalkTool::PassArrow && anchorEndId != preview_.anchorStartId)
                               ? anchorEndId
                               : -1;
}

void Chalkboard::endStroke() {
    if (!drawing_) return;
    drawing_ = false;
    const bool dualAnchored = (preview_.tool == ChalkTool::PassArrow &&
                               preview_.anchorStartId >= 0 && preview_.anchorEndId >= 0 &&
                               preview_.anchorStartId != preview_.anchorEndId);
    const float len = glm::distance(preview_.startM, preview_.endM);
    if (len >= kMinStrokeLenM || dualAnchored) {
        strokes_.push_back(preview_);
    }
    preview_.anchorStartId = -1;
    preview_.anchorEndId   = -1;
}

void Chalkboard::cancelStroke() {
    drawing_               = false;
    preview_.anchorStartId = -1;
    preview_.anchorEndId   = -1;
}

void Chalkboard::addStroke(const ChalkStroke& stroke) {
    if (stroke.tool == ChalkTool::Off) return;
    ChalkStroke s = stroke;
    s.anchorStartId = (s.tool != ChalkTool::ZoneCircle && s.anchorStartId >= 0) ? s.anchorStartId : -1;
    s.anchorEndId   = (s.tool == ChalkTool::PassArrow && s.anchorEndId >= 0 && s.anchorEndId != s.anchorStartId)
                          ? s.anchorEndId
                          : -1;
    const bool dualAnchored = (s.tool == ChalkTool::PassArrow &&
                               s.anchorStartId >= 0 && s.anchorEndId >= 0 &&
                               s.anchorStartId != s.anchorEndId);
    if (glm::distance(s.startM, s.endM) < kMinStrokeLenM && !dualAnchored) return;
    if (s.startFrame > s.endFrame) std::swap(s.startFrame, s.endFrame);
    strokes_.push_back(s);
}

bool Chalkboard::undo(int currentFrame) {
    if (drawing_) {
        cancelStroke();
        return true;
    }
    for (std::size_t i = strokes_.size(); i > 0; --i) {
        if (strokeActiveAt(strokes_[i - 1], currentFrame)) {
            strokes_.erase(strokes_.begin() + static_cast<std::ptrdiff_t>(i - 1));
            return true;
        }
    }
    if (!strokes_.empty()) {
        strokes_.pop_back();
        return true;
    }
    return false;
}

void Chalkboard::clearAtFrame(int currentFrame) {
    cancelStroke();
    strokes_.erase(std::remove_if(strokes_.begin(), strokes_.end(), [&](const ChalkStroke& s) {
        return strokeActiveAt(s, currentFrame);
    }), strokes_.end());
}

void Chalkboard::clearAll() {
    cancelStroke();
    strokes_.clear();
}

int Chalkboard::countAtFrame(int frameIndex) const {
    int count = 0;
    for (const ChalkStroke& s : strokes_) {
        if (strokeActiveAt(s, frameIndex)) ++count;
    }
    return count;
}

void Chalkboard::drawOneStroke(const ChalkStroke& st, const ofRectangle& clipRect,
                               const CourtProjector& project, float lineWidth, float alpha,
                               const TeamBranding& branding,
                               const FrameTracks* frame,
                               ofRectangle* outBounds, bool& hasBounds,
                               const FloorTunerParams& tuner) const {
    const float               effWidth = std::max(0.75f, lineWidth * tuner.chalkWidthScale);
    const ResolvedChalkStroke resolved = resolveStroke(st, frame, tuner.arrivalRadiusM);
    const ChalkStroke&        rs       = resolved.stroke;
    const ofColor             baseCol  = resolvedStrokeColor(resolved, branding);
    const ofFloatColor        col(withAlpha(baseCol, alpha));
    const ofFloatColor        coreCol(withAlpha(ofColor::white, alpha * 0.30f));
    const ofFloatColor        casing(withAlpha(pal().ink, alpha * 0.70f));
    const float               padW     = std::max(2.4f, effWidth * 0.78f);
    const float               boundPad = std::max(4.f, (effWidth * 1.35f + padW) * 0.5f + 2.f);

    const bool drawTargetRing = resolved.startAnchored &&
                                (rs.tool == ChalkTool::RunArrow || rs.tool == ChalkTool::ScreenBar) &&
                                !resolved.endAnchored;
    if (drawTargetRing) {
        const std::vector<glm::vec2> ringPoly =
            floor_fx::projectCourtCirclePoly(rs.endM, tuner.arrivalRingRadiusM, clipRect, project, kZoneSegments);
        if (ringPoly.size() >= 3u) {
            if (outBounds != nullptr) {
                floor_fx::growFloorBoundsPoly(*outBounds, hasBounds, ringPoly, boundPad);
            }
            thread_local ofMesh ringCasingMesh;
            thread_local ofMesh ringFillMesh;
            ringCasingMesh.clear();
            ringCasingMesh.setMode(OF_PRIMITIVE_TRIANGLES);
            ringFillMesh.clear();
            ringFillMesh.setMode(OF_PRIMITIVE_TRIANGLES);

            const std::size_t rn = ringPoly.size();
            if (resolved.arrived) {
                ofFill();
                ofSetColor(withAlpha(pal().calibOk, tuner.scaleAlpha(alpha * 0.18f)));
                draw::fillPolygon(ringPoly);
                const float ringW   = std::max(1.8f, effWidth * 0.85f);
                const float ringPad = std::max(2.0f, ringW * 0.72f);
                const ofFloatColor ringCol(withAlpha(pal().calibOk, tuner.scaleAlpha(alpha)));
                for (std::size_t i = 0; i < rn; ++i) {
                    const glm::vec2& a = ringPoly[i];
                    const glm::vec2& b = ringPoly[(i + 1u) % rn];
                    appendTaperedRibbon(ringCasingMesh, a, b, ringW + ringPad, ringW + ringPad, casing);
                    appendTaperedRibbon(ringFillMesh, a, b, ringW, ringW, ringCol);
                }
            } else {
                const float ringW   = std::max(1.3f, effWidth * 0.58f);
                const float ringPad = std::max(1.6f, ringW * 0.68f);
                const ofFloatColor ringCasing(withAlpha(pal().ink, tuner.scaleAlpha(alpha * 0.52f)));
                const ofFloatColor ringCol(withAlpha(pal().warn, tuner.scaleAlpha(alpha * 0.72f)));
                for (std::size_t i = 0; i < rn; i += 2u) {
                    const glm::vec2& a = ringPoly[i];
                    const glm::vec2& b = ringPoly[(i + 1u) % rn];
                    appendTaperedRibbon(ringCasingMesh, a, b, ringW + ringPad, ringW + ringPad, ringCasing);
                    appendTaperedRibbon(ringFillMesh, a, b, ringW, ringW, ringCol);
                }
            }
            ofFill();
            ofSetColor(255);
            ringCasingMesh.draw();
            ringFillMesh.draw();
        }
    }

    if (resolved.arrived && glm::distance(rs.startM, rs.endM) < kMinStrokeLenM) {
        return;
    }

    struct SegItem {
        glm::vec2 c0;
        glm::vec2 c1;
        float     widthScale;
    };
    thread_local std::vector<SegItem> segs;
    thread_local std::vector<glm::vec2> zonePoly;
    thread_local ofMesh casingMesh;
    thread_local ofMesh fillMesh;
    segs.clear();
    zonePoly.clear();
    casingMesh.clear();
    casingMesh.setMode(OF_PRIMITIVE_TRIANGLES);
    fillMesh.clear();
    fillMesh.setMode(OF_PRIMITIVE_TRIANGLES);

    emitProjectedStroke(
        rs, clipRect, project,
        [&](const glm::vec2& c0, const glm::vec2& c1, float widthScale) {
            segs.push_back({c0, c1, widthScale});
        },
        [&](const std::vector<glm::vec2>& clipped) {
            zonePoly = clipped;
        });

    if (!zonePoly.empty()) {
        if (outBounds != nullptr) {
            floor_fx::growFloorBoundsPoly(*outBounds, hasBounds, zonePoly, boundPad);
        }
        ofFill();
        ofSetColor(withAlpha(baseCol, tuner.scaleAlpha(alpha * 0.16f)));
        draw::fillPolygon(zonePoly);
        const std::size_t n = zonePoly.size();
        for (std::size_t i = 0; i < n; ++i) {
            const glm::vec2& a = zonePoly[i];
            const glm::vec2& b = zonePoly[(i + 1u) % n];
            appendTaperedRibbon(casingMesh, a, b, effWidth + padW, effWidth + padW, casing);
            appendTaperedRibbon(fillMesh, a, b, effWidth, effWidth, col);
        }
        ofSetColor(255);
        casingMesh.draw();
        fillMesh.draw();
        return;
    }

    if (segs.empty()) return;

    const std::vector<glm::vec2> headPoly = projectArrowHeadPoly(rs, clipRect, project);
    const bool isRun = (rs.tool == ChalkTool::RunArrow);
    const std::size_t shaftCount = (isRun && segs.size() > 2u) ? (segs.size() - 2u) : segs.size();

    for (std::size_t i = 0; i < segs.size(); ++i) {
        const SegItem& s = segs[i];
        if (outBounds != nullptr) {
            floor_fx::growFloorBounds(*outBounds, hasBounds, s.c0, boundPad);
            floor_fx::growFloorBounds(*outBounds, hasBounds, s.c1, boundPad);
        }
        float w0 = effWidth * s.widthScale;
        float w1 = w0;
        if (isRun && i < shaftCount && shaftCount > 1u) {
            const float t0 = static_cast<float>(i) / static_cast<float>(shaftCount);
            const float t1 = static_cast<float>(i + 1u) / static_cast<float>(shaftCount);
            w0 *= (0.72f + 0.36f * t0);
            w1 *= (0.72f + 0.36f * t1);
        }
        appendTaperedRibbon(casingMesh, s.c0, s.c1, w0 + padW, w1 + padW, casing);
        appendTaperedRibbon(fillMesh, s.c0, s.c1, w0, w1, col);
        if (isRun || rs.tool == ChalkTool::ScreenBar) {
            appendTaperedRibbon(fillMesh, s.c0, s.c1, w0 * 0.30f, w1 * 0.30f, coreCol);
        }
    }
    if (headPoly.size() >= 3u) {
        if (outBounds != nullptr) {
            floor_fx::growFloorBoundsPoly(*outBounds, hasBounds, headPoly, boundPad);
        }
        for (std::size_t i = 0; i < headPoly.size(); ++i) {
            appendTaperedRibbon(casingMesh, headPoly[i], headPoly[(i + 1u) % headPoly.size()], padW, padW, casing);
        }
        for (std::size_t i = 1; i + 1 < headPoly.size(); ++i) {
            casingMesh.addVertex(glm::vec3(headPoly[0].x, headPoly[0].y, 0.f)); casingMesh.addColor(casing);
            casingMesh.addVertex(glm::vec3(headPoly[i].x, headPoly[i].y, 0.f)); casingMesh.addColor(casing);
            casingMesh.addVertex(glm::vec3(headPoly[i + 1].x, headPoly[i + 1].y, 0.f)); casingMesh.addColor(casing);

            fillMesh.addVertex(glm::vec3(headPoly[0].x, headPoly[0].y, 0.f)); fillMesh.addColor(col);
            fillMesh.addVertex(glm::vec3(headPoly[i].x, headPoly[i].y, 0.f)); fillMesh.addColor(col);
            fillMesh.addVertex(glm::vec3(headPoly[i + 1].x, headPoly[i + 1].y, 0.f)); fillMesh.addColor(col);
        }
    }

    ofFill();
    ofSetColor(255);
    casingMesh.draw();
    fillMesh.draw();
}

void Chalkboard::drawProjected(const ofRectangle& clipRect, const CourtProjector& project,
                               float lineWidth, float alpha, int frameIndex,
                               const TeamBranding& branding,
                               const FrameTracks* frame,
                               ofRectangle* outBounds,
                               const FloorTunerParams* tuner) const {
    if (!project) return;
    const FloorTunerParams tp = tuner ? tuner->sanitized() : FloorTunerParams{};
    bool hasBounds = (outBounds != nullptr && outBounds->width > 0.f && outBounds->height > 0.f);
    ofPushStyle();
    for (const ChalkStroke& st : strokes_) {
        if (!strokeActiveAt(st, frameIndex)) continue;
        drawOneStroke(st, clipRect, project, lineWidth, alpha, branding, frame, outBounds, hasBounds, tp);
    }
    if (drawing_) {
        drawOneStroke(preview_, clipRect, project, lineWidth, alpha * 0.90f, branding, frame, outBounds, hasBounds, tp);
    }
    ofPopStyle();
}

void Chalkboard::drawOnVideoFloor(const ofRectangle& letterboxRect, float srcWidth, float srcHeight,
                                  const CourtModel& model, int frameIndex,
                                  const TeamBranding& branding, float scale,
                                  const FrameTracks* frame,
                                  ofRectangle* outBounds,
                                  const FloorTunerParams* tuner) const {
    if (!model.isCalibrated() || srcWidth < 2.f || srcHeight < 2.f) return;
    const float sx = letterboxRect.width / srcWidth;
    const float sy = letterboxRect.height / srcHeight;
    auto projector = [&](const glm::vec2& courtM) -> glm::vec2 {
        const glm::vec2 px = model.courtToImage(courtM);
        if (!floor_fx::isSaneScreenPt(px)) return glm::vec2(std::numeric_limits<float>::quiet_NaN());
        return glm::vec2(letterboxRect.x + px.x * sx, letterboxRect.y + px.y * sy);
    };
    drawProjected(letterboxRect, projector, 3.2f * std::max(0.75f, scale), 0.94f,
                  frameIndex, branding, frame, outBounds, tuner);
}

} // namespace ui
} // namespace bv
