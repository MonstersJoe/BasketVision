#pragma once

// DrawUtil -- Pure geometric drawing primitives (header-only)
//
// Why clip manually instead of using GL scissor / viewport:
//   - UI_SPEC §4.4 requires clipping shapes cleanly at logical panel
//     boundaries (court area / panel area), which do not always match FBO
//     boundaries;
//   - Both FBO (--shot) and live-window render paths must produce pixel-identical
//     results;
//   - CPU-side clipping yields known segment endpoints that tests can assert.
//
// All functions assume a downward +y axis and pixel coordinates.

#include "ofMain.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bv {
namespace ui {
namespace draw {

// Line segment clipping (Liang-Barsky). Returns false if completely outside.
inline bool clipSegment(const glm::vec2& a, const glm::vec2& b, const ofRectangle& r, glm::vec2& a2,
                        glm::vec2& b2) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    float       u1 = 0.f, u2 = 1.f;

    const float p[4] = {-dx, dx, -dy, dy};
    const float q[4] = {a.x - r.getLeft(), r.getRight() - a.x, a.y - r.getTop(), r.getBottom() - a.y};

    for (int i = 0; i < 4; ++i) {
        if (std::fabs(p[i]) < 1e-9f) {
            if (q[i] < 0.f) return false;   // Parallel and outside the clip boundary
            continue;
        }
        const float t = q[i] / p[i];
        if (p[i] < 0.f) {
            if (t > u2) return false;
            if (t > u1) u1 = t;
        } else {
            if (t < u1) return false;
            if (t < u2) u2 = t;
        }
    }
    a2 = a + (b - a) * u1;
    b2 = a + (b - a) * u2;
    return true;
}

// Polygon clipping (Sutherland-Hodgman against a convex/axis-aligned rect).
inline std::vector<glm::vec2> clipPolygon(const std::vector<glm::vec2>& poly, const ofRectangle& r) {
    if (poly.size() < 3) return {};
    std::vector<glm::vec2> out = poly;

    struct Edge {
        int   axis;    // 0 = x, 1 = y
        float value;
        bool  keepGreater;
    };
    const Edge edges[4] = {{0, r.getLeft(), true}, {0, r.getRight(), false}, {1, r.getTop(), true},
                           {1, r.getBottom(), false}};

    for (const Edge& e : edges) {
        if (out.empty()) break;
        std::vector<glm::vec2> in = out;
        out.clear();
        out.reserve(in.size() + 4);
        const auto coord = [&e](const glm::vec2& p) { return e.axis == 0 ? p.x : p.y; };
        const auto inside = [&](const glm::vec2& p) {
            return e.keepGreater ? (coord(p) >= e.value - 1e-6f) : (coord(p) <= e.value + 1e-6f);
        };
        for (std::size_t i = 0, n = in.size(); i < n; ++i) {
            const glm::vec2& cur  = in[i];
            const glm::vec2& prev = in[(i + n - 1) % n];
            const bool curIn  = inside(cur);
            const bool prevIn = inside(prev);
            if (curIn != prevIn) {
                const float dPrev = coord(prev) - e.value;
                const float dCur  = coord(cur) - e.value;
                const float denom = dPrev - dCur;
                const float t     = (std::fabs(denom) < 1e-9f) ? 0.f : (dPrev / denom);
                out.push_back(prev + (cur - prev) * ofClamp(t, 0.f, 1.f));
            }
            if (curIn) out.push_back(cur);
        }
    }
    if (out.size() < 3) return {};
    return out;
}

inline void strokePolyline(const std::vector<glm::vec2>& pts, bool closed) {
    if (pts.size() < 2) return;
    ofPolyline pl;
    for (const glm::vec2& p : pts) pl.addVertex(p.x, p.y, 0.f);
    if (closed) pl.close();
    pl.draw();
}

inline void fillPolygon(const std::vector<glm::vec2>& pts) {
    if (pts.size() < 3) return;
    ofBeginShape();
    for (const glm::vec2& p : pts) ofVertex(p.x, p.y);
    ofEndShape(true);
}

// Draw a polygon: fill first, then stroke using the given lineWidth.
inline void drawPolygon(const std::vector<glm::vec2>& pts, const ofColor& fill, const ofColor& stroke,
                        float lineWidth) {
    if (pts.size() < 2) return;
    if (fill.a > 0 && pts.size() >= 3) {
        ofFill();
        ofSetColor(fill);
        fillPolygon(pts);
    }
    if (stroke.a > 0) {
        ofNoFill();
        ofSetLineWidth(lineWidth);
        ofSetColor(stroke);
        strokePolyline(pts, true);
        ofSetLineWidth(1.f);
        ofFill();
    }
}

// Append a clipped dashed line's vertex pairs into an OF_PRIMITIVE_LINES mesh (zero GL calls).
inline void appendDashedLine(ofMesh& linesMesh, const glm::vec2& a, const glm::vec2& b,
                             float dash, float gap, const ofRectangle& clip,
                             const ofFloatColor& col) {
    if (!std::isfinite(dash) || !std::isfinite(gap) || dash <= 0.f || gap < 0.f || dash + gap <= 1e-4f) return;
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y)) return;
    const glm::vec2 d = b - a;
    const float     len = glm::length(d);
    if (!std::isfinite(len) || len < 1e-4f) return;
    const glm::vec2 dir = d / len;
    for (float t = 0.f; t < len; t += dash + gap) {
        const float t1 = std::min(t + dash, len);
        glm::vec2   p1, p2;
        if (!clipSegment(a + dir * t, a + dir * t1, clip, p1, p2)) continue;
        linesMesh.addVertex(glm::vec3(p1.x, p1.y, 0.f));
        linesMesh.addColor(col);
        linesMesh.addVertex(glm::vec3(p2.x, p2.y, 0.f));
        linesMesh.addColor(col);
    }
}

// Append a colored axis-aligned rectangle (2 triangles) into an OF_PRIMITIVE_TRIANGLES mesh.
inline void appendQuad(ofMesh& triMesh, float x, float y, float w, float h, const ofFloatColor& col) {
    if (w <= 0.f || h <= 0.f) return;
    const glm::vec3 v0(x, y, 0.f);
    const glm::vec3 v1(x + w, y, 0.f);
    const glm::vec3 v2(x + w, y + h, 0.f);
    const glm::vec3 v3(x, y + h, 0.f);
    triMesh.addVertex(v0); triMesh.addColor(col);
    triMesh.addVertex(v1); triMesh.addColor(col);
    triMesh.addVertex(v2); triMesh.addColor(col);
    triMesh.addVertex(v0); triMesh.addColor(col);
    triMesh.addVertex(v2); triMesh.addColor(col);
    triMesh.addVertex(v3); triMesh.addColor(col);
}

// Append a vertically gradient-shaded rectangle into an OF_PRIMITIVE_TRIANGLES mesh.
inline void appendGradQuadV(ofMesh& triMesh, float x, float y, float w, float h,
                            const ofFloatColor& topCol, const ofFloatColor& botCol) {
    if (w <= 0.f || h <= 0.f) return;
    const glm::vec3 v0(x, y, 0.f);
    const glm::vec3 v1(x + w, y, 0.f);
    const glm::vec3 v2(x + w, y + h, 0.f);
    const glm::vec3 v3(x, y + h, 0.f);
    triMesh.addVertex(v0); triMesh.addColor(topCol);
    triMesh.addVertex(v1); triMesh.addColor(topCol);
    triMesh.addVertex(v2); triMesh.addColor(botCol);
    triMesh.addVertex(v0); triMesh.addColor(topCol);
    triMesh.addVertex(v2); triMesh.addColor(botCol);
    triMesh.addVertex(v3); triMesh.addColor(botCol);
}

// Append a thick quad ribbon segment into an OF_PRIMITIVE_TRIANGLES mesh (immune to glLineWidth limits).
inline void appendRibbon(ofMesh& triMesh, const glm::vec2& a, const glm::vec2& b,
                         float width, const ofFloatColor& col) {
    const glm::vec2 d = b - a;
    const float len = glm::length(d);
    if (!std::isfinite(len) || len < 1e-4f || width <= 0.f) return;
    const float hw = width * 0.5f;
    const glm::vec2 n(-d.y / len * hw, d.x / len * hw);
    const glm::vec3 v0(a.x + n.x, a.y + n.y, 0.f);
    const glm::vec3 v1(b.x + n.x, b.y + n.y, 0.f);
    const glm::vec3 v2(b.x - n.x, b.y - n.y, 0.f);
    const glm::vec3 v3(a.x - n.x, a.y - n.y, 0.f);
    triMesh.addVertex(v0); triMesh.addColor(col);
    triMesh.addVertex(v1); triMesh.addColor(col);
    triMesh.addVertex(v2); triMesh.addColor(col);
    triMesh.addVertex(v0); triMesh.addColor(col);
    triMesh.addVertex(v2); triMesh.addColor(col);
    triMesh.addVertex(v3); triMesh.addColor(col);
}

// Append a 4-corner tracking reticle's 8 segments into an OF_PRIMITIVE_LINES mesh.
inline void appendCornerReticle(ofMesh& linesMesh, const ofRectangle& r, float armFrac,
                                const ofFloatColor& col) {
    if (r.width < 4.f || r.height < 4.f || col.a <= 0.f) return;
    const float ax = std::clamp(r.width * armFrac, 3.f, std::min(18.f, r.width * 0.45f));
    const float ay = std::clamp(r.height * armFrac, 3.f, std::min(18.f, r.height * 0.45f));
    const float x0 = r.x;
    const float y0 = r.y;
    const float x1 = r.getRight();
    const float y1 = r.getBottom();
    auto addSeg = [&](float px0, float py0, float px1, float py1) {
        linesMesh.addVertex(glm::vec3(px0, py0, 0.f)); linesMesh.addColor(col);
        linesMesh.addVertex(glm::vec3(px1, py1, 0.f)); linesMesh.addColor(col);
    };
    addSeg(x0, y0, x0 + ax, y0);
    addSeg(x0, y0, x0, y0 + ay);
    addSeg(x1, y0, x1 - ax, y0);
    addSeg(x1, y0, x1, y0 + ay);
    addSeg(x0, y1, x0 + ax, y1);
    addSeg(x0, y1, x0, y1 - ay);
    addSeg(x1, y1, x1 - ax, y1);
    addSeg(x1, y1, x1, y1 - ay);
}

// Dashed line with per-dash clipping (batched into a single GL draw call).
inline void dashedLine(const glm::vec2& a, const glm::vec2& b, float dash, float gap, const ofRectangle& clip,
                       float lineWidth) {
    if (!std::isfinite(dash) || !std::isfinite(gap) || dash <= 0.f || gap < 0.f || dash + gap <= 1e-4f) return;
    if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y)) return;
    const glm::vec2 d = b - a;
    const float     len = glm::length(d);
    if (!std::isfinite(len) || len < 1e-4f) return;
    const glm::vec2 dir = d / len;
    thread_local ofMesh scratch;
    scratch.clear();
    scratch.setMode(OF_PRIMITIVE_LINES);
    for (float t = 0.f; t < len; t += dash + gap) {
        const float t1 = std::min(t + dash, len);
        glm::vec2   p1, p2;
        if (!clipSegment(a + dir * t, a + dir * t1, clip, p1, p2)) continue;
        scratch.addVertex(glm::vec3(p1.x, p1.y, 0.f));
        scratch.addVertex(glm::vec3(p2.x, p2.y, 0.f));
    }
    if (scratch.getNumVertices() == 0) return;
    ofNoFill();
    ofSetLineWidth(lineWidth);
    scratch.draw();
    ofSetLineWidth(1.f);
    ofFill();
}

inline void dashedPolygon(const std::vector<glm::vec2>& pts, float dash, float gap, const ofRectangle& clip,
                          float lineWidth) {
    if (pts.size() < 2) return;
    for (std::size_t i = 0; i < pts.size(); ++i) {
        dashedLine(pts[i], pts[(i + 1) % pts.size()], dash, gap, clip, lineWidth);
    }
}

// Filled circle.
inline void disc(float cx, float cy, float r, const ofColor& c) {
    ofFill();
    ofSetColor(c);
    ofDrawCircle(cx, cy, r);
}

// Stroked ring with the specified lineWidth.
inline void ring(float cx, float cy, float r, const ofColor& c, float lineWidth) {
    ofNoFill();
    ofSetLineWidth(lineWidth);
    ofSetColor(c);
    ofDrawCircle(cx, cy, r);
    ofSetLineWidth(1.f);
    ofFill();
}

// Horizontal / vertical 1px hairline aligned to integer pixels to avoid blur.
inline void hairlineH(float x0, float x1, float y, const ofColor& c) {
    ofSetColor(c);
    ofDrawRectangle(std::round(x0), std::round(y), std::round(x1 - x0), 1.f);
}

inline void hairlineV(float x, float y0, float y1, const ofColor& c) {
    ofSetColor(c);
    ofDrawRectangle(std::round(x), std::round(y0), 1.f, std::round(y1 - y0));
}

// Attack direction arrow: length = size; direction >= 0 points toward +x.
inline void attackArrow(float x, float y, float size, int direction, const ofColor& c) {
    const float s  = size;
    const float hd = s * 0.34f;   // Width of the arrowhead triangle
    const float y0 = y + s * 0.5f;
    ofSetColor(c);
    ofSetLineWidth(1.5f);
    ofDrawLine(x, y0, x + s, y0);
    ofSetLineWidth(1.f);
    ofFill();
    const float tipX = (direction >= 0) ? (x + s) : x;
    const float dir  = (direction >= 0) ? 1.f : -1.f;
    ofDrawTriangle(tipX, y0, tipX - dir * hd, y0 - hd * 0.62f, tipX - dir * hd, y0 + hd * 0.62f);
}

// Rounded rectangle pill (used strictly on buttons, tags, and metric bars per UI_SPEC §1.2).
inline void roundedRect(const ofRectangle& r, float radius, const ofColor& fill,
                        const ofColor& stroke = ofColor(0, 0, 0, 0), float strokeW = 1.f) {
    if (r.width <= 0.5f || r.height <= 0.5f) return;
    const float rad = std::max(0.f, std::min({radius, r.width * 0.5f, r.height * 0.5f}));
    if (fill.a > 0) {
        ofFill();
        ofSetColor(fill);
        if (rad > 0.4f) ofDrawRectRounded(r, rad);
        else            ofDrawRectangle(r);
    }
    if (stroke.a > 0 && strokeW > 0.f) {
        ofNoFill();
        ofSetLineWidth(strokeW);
        ofSetColor(stroke);
        if (rad > 0.4f) ofDrawRectRounded(r, rad);
        else            ofDrawRectangle(r);
        ofSetLineWidth(1.f);
        ofFill();
    }
}

// Four crisp L-shaped tracking brackets around a player bounding box (batched into 1 GL draw).
inline void cornerReticle(const ofRectangle& r, float armFrac, const ofColor& c, float lineWidth) {
    if (r.width < 4.f || r.height < 4.f || c.a == 0) return;
    const float ax = std::clamp(r.width * armFrac, 3.f, std::min(18.f, r.width * 0.45f));
    const float ay = std::clamp(r.height * armFrac, 3.f, std::min(18.f, r.height * 0.45f));
    const float x0 = r.x;
    const float y0 = r.y;
    const float x1 = r.getRight();
    const float y1 = r.getBottom();
    thread_local ofMesh scratch;
    scratch.clear();
    scratch.setMode(OF_PRIMITIVE_LINES);
    scratch.addVertex(glm::vec3(x0, y0, 0.f)); scratch.addVertex(glm::vec3(x0 + ax, y0, 0.f));
    scratch.addVertex(glm::vec3(x0, y0, 0.f)); scratch.addVertex(glm::vec3(x0, y0 + ay, 0.f));
    scratch.addVertex(glm::vec3(x1, y0, 0.f)); scratch.addVertex(glm::vec3(x1 - ax, y0, 0.f));
    scratch.addVertex(glm::vec3(x1, y0, 0.f)); scratch.addVertex(glm::vec3(x1, y0 + ay, 0.f));
    scratch.addVertex(glm::vec3(x0, y1, 0.f)); scratch.addVertex(glm::vec3(x0 + ax, y1, 0.f));
    scratch.addVertex(glm::vec3(x0, y1, 0.f)); scratch.addVertex(glm::vec3(x0, y1 - ay, 0.f));
    scratch.addVertex(glm::vec3(x1, y1, 0.f)); scratch.addVertex(glm::vec3(x1 - ax, y1, 0.f));
    scratch.addVertex(glm::vec3(x1, y1, 0.f)); scratch.addVertex(glm::vec3(x1, y1 - ay, 0.f));
    ofNoFill();
    ofSetColor(c);
    ofSetLineWidth(lineWidth);
    scratch.draw();
    ofSetLineWidth(1.f);
    ofFill();
}

// Perspective floor-contact ellipse anchored at foot pixels (rx/ry are semi-axes).
inline void groundEllipse(const glm::vec2& foot, float rx, float ry, const ofColor& fill,
                          const ofColor& stroke, float lineWidth) {
    if (rx <= 0.5f || ry <= 0.5f) return;
    const float w = rx * 2.f;
    const float h = ry * 2.f;
    if (fill.a > 0) {
        ofFill();
        ofSetColor(fill);
        ofDrawEllipse(foot.x, foot.y, w, h);
    }
    if (stroke.a > 0 && lineWidth > 0.f) {
        ofNoFill();
        ofSetLineWidth(lineWidth);
        ofSetColor(stroke);
        ofDrawEllipse(foot.x, foot.y, w, h);
        ofSetLineWidth(1.f);
        ofFill();
    }
}

// Vector mini-icons for ControlDeck tactical tools (centered at cx, cy; half-span s).
inline void iconRunArrow(float cx, float cy, float s, const ofColor& c, float lw) {
    ofSetColor(c);
    ofSetLineWidth(lw);
    ofDrawLine(cx - s, cy, cx + s * 0.55f, cy);
    ofSetLineWidth(1.f);
    ofFill();
    ofDrawTriangle(cx + s, cy, cx + s * 0.30f, cy - s * 0.55f, cx + s * 0.30f, cy + s * 0.55f);
}

inline void iconPassArrow(float cx, float cy, float s, const ofColor& c, float lw) {
    ofSetColor(c);
    ofSetLineWidth(lw);
    ofDrawLine(cx - s, cy, cx - s * 0.35f, cy);
    ofDrawLine(cx - s * 0.05f, cy, cx + s * 0.45f, cy);
    ofSetLineWidth(1.f);
    ofFill();
    ofDrawTriangle(cx + s, cy, cx + s * 0.30f, cy - s * 0.55f, cx + s * 0.30f, cy + s * 0.55f);
}

inline void iconScreenT(float cx, float cy, float s, const ofColor& c, float lw) {
    ofSetColor(c);
    ofSetLineWidth(lw);
    ofDrawLine(cx - s, cy, cx + s * 0.70f, cy);
    ofDrawLine(cx + s * 0.70f, cy - s * 0.68f, cx + s * 0.70f, cy + s * 0.68f);
    ofSetLineWidth(1.f);
}

inline void iconZoneRing(float cx, float cy, float r, const ofColor& c, float lw) {
    ring(cx, cy, r, c, lw);
    disc(cx, cy, std::max(1.f, lw * 0.75f), c);
}

inline void iconChevronRight(float cx, float cy, float s, const ofColor& c, float lw) {
    ofSetColor(c);
    ofSetLineWidth(lw);
    ofDrawLine(cx - s * 0.35f, cy - s * 0.85f, cx + s * 0.40f, cy);
    ofDrawLine(cx + s * 0.40f, cy, cx - s * 0.35f, cy + s * 0.85f);
    ofSetLineWidth(1.f);
}

// Compact export/save tray + upward arrow icon (centered at cx, cy; half-span s).
inline void iconExport(float cx, float cy, float s, const ofColor& c, float lw) {
    ofSetColor(c);
    ofSetLineWidth(lw);
    // Open tray
    ofDrawLine(cx - s * 0.85f, cy + s * 0.20f, cx - s * 0.85f, cy + s * 0.80f);
    ofDrawLine(cx - s * 0.85f, cy + s * 0.80f, cx + s * 0.85f, cy + s * 0.80f);
    ofDrawLine(cx + s * 0.85f, cy + s * 0.80f, cx + s * 0.85f, cy + s * 0.20f);
    // Upward arrow shaft + head
    ofDrawLine(cx, cy + s * 0.30f, cx, cy - s * 0.80f);
    ofDrawLine(cx, cy - s * 0.80f, cx - s * 0.45f, cy - s * 0.30f);
    ofDrawLine(cx, cy - s * 0.80f, cx + s * 0.45f, cy - s * 0.30f);
    ofSetLineWidth(1.f);
}

} // namespace draw
} // namespace ui
} // namespace bv
