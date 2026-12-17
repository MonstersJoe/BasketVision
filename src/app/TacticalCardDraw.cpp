#include "app/TacticalCardDraw.h"

#include "core/PathUtil.h"
#include "ui/ControlDeck.h"
#include "ui/DrawUtil.h"
#include "ui/FloorOcclusion.h"
#include "ui/Layout.h"
#include "ui/MatchupPanel.h"
#include "ui/MinimapView.h"
#include "ui/Shell.h"
#include "ui/SidePanel.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bv {
namespace {

constexpr int   kCardW                 = 1600;
constexpr int   kCardH                 = 900;
constexpr int   kFont                  = cv::FONT_HERSHEY_SIMPLEX;
constexpr float kMaxProjPx             = 1.0e4f;
constexpr float kCardBallRadius        = 5.5f;
constexpr float kCardBallInterpAlpha   = 0.84f;
constexpr float kCardBallInterpRingA   = 0.42f;
constexpr float kCardBallInterpRingPad = 3.2f;
constexpr float kCardCarrierAuraPad    = 5.6f;
constexpr float kCardCarrierAuraAlpha  = 0.16f;
constexpr float kCardCarrierHaloAlpha  = 0.90f;
constexpr float kCardCarrierPipGap     = 1.2f;
constexpr float kCardCarrierPipCasePad = 1.1f;

BallSource effectiveBallSourceCpu(const ReplayBall& ball) {
    if (ball.source == BallSource::CarrierHold) return BallSource::CarrierHold;
    if (ball.source == BallSource::Interpolated || ball.interpolated) return BallSource::Interpolated;
    return BallSource::Measured;
}

glm::vec2 carrierPipDirectionCpu(const ofRectangle& courtRect, const glm::vec2& badgeCenter) {
    const glm::vec2 courtCenter(courtRect.x + courtRect.width * 0.5f,
                                courtRect.y + courtRect.height * 0.5f);
    const glm::vec2 toCenter = courtCenter - badgeCenter;
    const float len = glm::length(toCenter);
    if (len < 1e-3f) return glm::vec2(0.70710678f, -0.70710678f);
    return toCenter / len;
}

bool containsCourtMarkerCpu(const ofRectangle& courtRect, const glm::vec2& p) {
    constexpr float kEdgeEps = 1.0f;
    return p.x >= courtRect.getLeft() - kEdgeEps && p.x <= courtRect.getRight() + kEdgeEps &&
           p.y >= courtRect.getTop() - kEdgeEps && p.y <= courtRect.getBottom() + kEdgeEps;
}

inline cv::Scalar bgr(const ofColor& c) {
    return cv::Scalar(c.b, c.g, c.r);
}

inline cv::Point toPt(const glm::vec2& p) {
    return cv::Point(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
}

inline bool isSanePt(const glm::vec2& p) {
    return std::isfinite(p.x) && std::isfinite(p.y) &&
           std::fabs(p.x) < kMaxProjPx && std::fabs(p.y) < kMaxProjPx;
}

void blendRect(cv::Mat& img, const ofRectangle& r, const ofColor& col, float alpha) {
    const int x0 = std::max(0, static_cast<int>(std::lround(r.x)));
    const int y0 = std::max(0, static_cast<int>(std::lround(r.y)));
    const int x1 = std::min(img.cols, static_cast<int>(std::lround(r.getRight())));
    const int y1 = std::min(img.rows, static_cast<int>(std::lround(r.getBottom())));
    if (x1 <= x0 || y1 <= y0 || alpha <= 1e-4f) return;
    if (alpha >= 0.995f) {
        img(cv::Rect(x0, y0, x1 - x0, y1 - y0)).setTo(bgr(col));
        return;
    }
    const int a256 = std::clamp(static_cast<int>(std::lround(alpha * 256.f)), 0, 256);
    const int inv  = 256 - a256;
    const int cb   = static_cast<int>(col.b) * a256;
    const int cg   = static_cast<int>(col.g) * a256;
    const int cr   = static_cast<int>(col.r) * a256;
    for (int y = y0; y < y1; ++y) {
        unsigned char* row = img.ptr<unsigned char>(y) + x0 * 3;
        for (int x = x0; x < x1; ++x, row += 3) {
            row[0] = static_cast<unsigned char>((cb + static_cast<int>(row[0]) * inv + 128) >> 8);
            row[1] = static_cast<unsigned char>((cg + static_cast<int>(row[1]) * inv + 128) >> 8);
            row[2] = static_cast<unsigned char>((cr + static_cast<int>(row[2]) * inv + 128) >> 8);
        }
    }
}

void drawStudioBoxCpu(cv::Mat& img, const ofRectangle& r, const ofColor& fill, float fillAlpha,
                      const ofColor& border, float borderAlpha = 1.f, bool specularTop = false) {
    blendRect(img, r, fill, fillAlpha);
    if (borderAlpha > 1e-3f) {
        const ofRectangle topE(r.x, r.y, r.width, 1.f);
        const ofRectangle botE(r.x, r.getBottom() - 1.f, r.width, 1.f);
        const ofRectangle lftE(r.x, r.y, 1.f, r.height);
        const ofRectangle rgtE(r.getRight() - 1.f, r.y, 1.f, r.height);
        blendRect(img, topE, border, borderAlpha);
        blendRect(img, botE, border, borderAlpha);
        blendRect(img, lftE, border, borderAlpha);
        blendRect(img, rgtE, border, borderAlpha);
    }
    if (specularTop && r.width > 4.f) {
        blendRect(img, ofRectangle(r.x + 1.f, r.y + 1.f, r.width - 2.f, 1.f), ui::pal().specular, 0.08f);
    }
}

void drawCornerReticleCpu(cv::Mat& img, const ofRectangle& r, float armFrac,
                          const ofColor& col, int lw, float alpha = 1.f) {
    if (r.width < 4.f || r.height < 4.f || alpha <= 1e-3f) return;
    const float ax = std::clamp(r.width * armFrac, 4.f, std::min(18.f, r.width * 0.45f));
    const float ay = std::clamp(r.height * armFrac, 4.f, std::min(18.f, r.height * 0.45f));
    const float x0 = r.x;
    const float y0 = r.y;
    const float x1 = r.getRight();
    const float y1 = r.getBottom();
    const cv::Scalar sc = bgr(col);
    auto drawArms = [&](cv::Mat& dst, int ox, int oy) {
        auto seg = [&](float px0, float py0, float px1, float py1) {
            cv::line(dst,
                     cv::Point(static_cast<int>(std::lround(px0)) - ox, static_cast<int>(std::lround(py0)) - oy),
                     cv::Point(static_cast<int>(std::lround(px1)) - ox, static_cast<int>(std::lround(py1)) - oy),
                     sc, lw, cv::LINE_AA);
        };
        seg(x0, y0, x0 + ax, y0); seg(x0, y0, x0, y0 + ay);
        seg(x1, y0, x1 - ax, y0); seg(x1, y0, x1, y0 + ay);
        seg(x0, y1, x0 + ax, y1); seg(x0, y1, x0, y1 - ay);
        seg(x1, y1, x1 - ax, y1); seg(x1, y1, x1, y1 - ay);
    };
    if (alpha >= 0.99f) {
        drawArms(img, 0, 0);
        return;
    }
    const int pad = lw + 2;
    const int rx0 = std::max(0, static_cast<int>(std::floor(x0)) - pad);
    const int ry0 = std::max(0, static_cast<int>(std::floor(y0)) - pad);
    const int rx1 = std::min(img.cols, static_cast<int>(std::ceil(x1)) + pad);
    const int ry1 = std::min(img.rows, static_cast<int>(std::ceil(y1)) + pad);
    if (rx1 <= rx0 || ry1 <= ry0) return;
    cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
    cv::Mat overlay = img(roi).clone();
    drawArms(overlay, rx0, ry0);
    cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
}

void drawGroundEllipseCpu(cv::Mat& img, const glm::vec2& foot, float rx, float ry,
                          const ofColor& col, float fillAlpha, float strokeAlpha, int lw) {
    if (!isSanePt(foot) || rx <= 1.f || ry <= 1.f) return;
    const int rxi = std::max(2, static_cast<int>(std::lround(rx)));
    const int ryi = std::max(1, static_cast<int>(std::lround(ry)));
    const int pad = lw + 3;
    const int cx  = static_cast<int>(std::lround(foot.x));
    const int cy  = static_cast<int>(std::lround(foot.y));
    const int x0  = std::max(0, cx - rxi - pad);
    const int y0  = std::max(0, cy - ryi - pad);
    const int x1  = std::min(img.cols, cx + rxi + pad + 1);
    const int y1  = std::min(img.rows, cy + ryi + pad + 1);
    if (x1 <= x0 || y1 <= y0) return;
    cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    if (fillAlpha > 1e-3f) {
        cv::Mat ov = img(roi).clone();
        cv::ellipse(ov, cv::Point(cx - x0, cy - y0), cv::Size(rxi, ryi), 0.0, 0.0, 360.0,
                    bgr(col), cv::FILLED, cv::LINE_AA);
        cv::addWeighted(ov, fillAlpha, img(roi), 1.0 - fillAlpha, 0.0, img(roi));
    }
    if (strokeAlpha > 1e-3f) {
        cv::Mat ov = img(roi).clone();
        cv::ellipse(ov, cv::Point(cx - x0, cy - y0), cv::Size(rxi, ryi), 0.0, 0.0, 360.0,
                    bgr(col), lw, cv::LINE_AA);
        cv::addWeighted(ov, strokeAlpha, img(roi), 1.0 - strokeAlpha, 0.0, img(roi));
    }
}

void blendCircleCpu(cv::Mat& img, const glm::vec2& center, float radius,
                    const ofColor& col, int thickness, float alpha) {
    if (!isSanePt(center) || !std::isfinite(radius) || radius <= 0.5f || alpha <= 1e-3f) return;
    const int rInt = std::max(1, static_cast<int>(std::lround(radius)));
    if (alpha >= 0.99f) {
        cv::circle(img, toPt(center), rInt, bgr(col), thickness, cv::LINE_AA);
        return;
    }
    const int extra = (thickness > 0) ? (thickness + 2) : 2;
    const int pad = rInt + extra + 1;
    const int cx = static_cast<int>(std::lround(center.x));
    const int cy = static_cast<int>(std::lround(center.y));
    const int x0 = std::max(0, cx - pad);
    const int y0 = std::max(0, cy - pad);
    const int x1 = std::min(img.cols, cx + pad + 1);
    const int y1 = std::min(img.rows, cy + pad + 1);
    if (x1 <= x0 || y1 <= y0) return;
    const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    cv::Mat overlay = img(roi).clone();
    cv::circle(overlay, cv::Point(cx - x0, cy - y0), rInt, bgr(col), thickness, cv::LINE_AA);
    cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
}

void drawBallSpriteCpu(cv::Mat& img, const glm::vec2& center, float r,
                       const ui::Palette& p, float alpha) {
    if (!isSanePt(center) || !std::isfinite(r) || r <= 0.5f || alpha <= 1e-3f) return;
    const int rInt = std::max(1, static_cast<int>(std::lround(r)));
    auto drawSeamedBall = [&](cv::Mat& dst, int ox, int oy) {
        const cv::Point c(static_cast<int>(std::lround(center.x)) - ox,
                          static_cast<int>(std::lround(center.y)) - oy);
        cv::circle(dst, c, rInt, bgr(p.ball), cv::FILLED, cv::LINE_AA);
        cv::line(dst,
                 cv::Point(static_cast<int>(std::lround(center.x - 0.73f * r)) - ox,
                           static_cast<int>(std::lround(center.y - 0.57f * r)) - oy),
                 cv::Point(static_cast<int>(std::lround(center.x + 0.73f * r)) - ox,
                           static_cast<int>(std::lround(center.y + 0.57f * r)) - oy),
                 bgr(p.ink), 1, cv::LINE_AA);
        cv::line(dst,
                 cv::Point(static_cast<int>(std::lround(center.x + 0.55f * r)) - ox,
                           static_cast<int>(std::lround(center.y - 0.72f * r)) - oy),
                 cv::Point(static_cast<int>(std::lround(center.x - 0.55f * r)) - ox,
                           static_cast<int>(std::lround(center.y + 0.72f * r)) - oy),
                 bgr(p.ink), 1, cv::LINE_AA);
    };
    if (alpha >= 0.99f) {
        drawSeamedBall(img, 0, 0);
        return;
    }
    const int pad = rInt + 3;
    const int cx = static_cast<int>(std::lround(center.x));
    const int cy = static_cast<int>(std::lround(center.y));
    const int x0 = std::max(0, cx - pad);
    const int y0 = std::max(0, cy - pad);
    const int x1 = std::min(img.cols, cx + pad + 1);
    const int y1 = std::min(img.rows, cy + pad + 1);
    if (x1 <= x0 || y1 <= y0) return;
    const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    cv::Mat overlay = img(roi).clone();
    drawSeamedBall(overlay, x0, y0);
    cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
}

void blendPolyFill(cv::Mat& img, const std::vector<glm::vec2>& pts, const ofColor& col, float alpha) {
    if (pts.size() < 3) return;
    int minX = img.cols, minY = img.rows, maxX = 0, maxY = 0;
    std::vector<cv::Point> cvPts;
    cvPts.reserve(pts.size());
    for (const glm::vec2& pt : pts) {
        const cv::Point q = toPt(pt);
        minX = std::min(minX, q.x);
        minY = std::min(minY, q.y);
        maxX = std::max(maxX, q.x);
        maxY = std::max(maxY, q.y);
        cvPts.push_back(q);
    }
    minX = std::max(0, minX);
    minY = std::max(0, minY);
    maxX = std::min(img.cols - 1, maxX);
    maxY = std::min(img.rows - 1, maxY);
    if (maxX <= minX || maxY <= minY) return;
    cv::Rect roi(minX, minY, maxX - minX + 1, maxY - minY + 1);
    cv::Mat overlay = img(roi).clone();
    std::vector<cv::Point> shifted;
    shifted.reserve(cvPts.size());
    for (const cv::Point& q : cvPts) shifted.emplace_back(q.x - minX, q.y - minY);
    cv::fillPoly(overlay, std::vector<std::vector<cv::Point>>{shifted}, bgr(col), cv::LINE_AA);
    cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
}

void drawPreclippedLine(cv::Mat& img, const glm::vec2& c0, const glm::vec2& c1,
                        const ofColor& col, int thickness, float alpha = 1.f) {
    if (alpha >= 0.99f) {
        cv::line(img, toPt(c0), toPt(c1), bgr(col), thickness, cv::LINE_AA);
        return;
    }
    const int pad = thickness + 2;
    const int x0 = std::max(0, static_cast<int>(std::floor(std::min(c0.x, c1.x))) - pad);
    const int y0 = std::max(0, static_cast<int>(std::floor(std::min(c0.y, c1.y))) - pad);
    const int x1 = std::min(img.cols, static_cast<int>(std::ceil(std::max(c0.x, c1.x))) + pad);
    const int y1 = std::min(img.rows, static_cast<int>(std::ceil(std::max(c0.y, c1.y))) + pad);
    if (x1 <= x0 || y1 <= y0) return;
    cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    cv::Mat overlay = img(roi).clone();
    cv::line(overlay,
             cv::Point(static_cast<int>(std::lround(c0.x)) - x0, static_cast<int>(std::lround(c0.y)) - y0),
             cv::Point(static_cast<int>(std::lround(c1.x)) - x0, static_cast<int>(std::lround(c1.y)) - y0),
             bgr(col), thickness, cv::LINE_AA);
    cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
}

void drawClippedLine(cv::Mat& img, const glm::vec2& a, const glm::vec2& b,
                     const ofRectangle& clip, const ofColor& col, int thickness, float alpha = 1.f) {
    if (!isSanePt(a) || !isSanePt(b)) return;
    glm::vec2 c0, c1;
    if (!ui::draw::clipSegment(a, b, clip, c0, c1)) return;
    drawPreclippedLine(img, c0, c1, col, thickness, alpha);
}

void drawDashedLineCpu(cv::Mat& img, const glm::vec2& a, const glm::vec2& b,
                       float dash, float gap, const ofRectangle& clip,
                       const ofColor& col, int thickness, float alpha = 1.f) {
    if (!isSanePt(a) || !isSanePt(b)) return;
    const glm::vec2 d = b - a;
    const float len = glm::length(d);
    if (len < 1e-3f || dash + gap <= 1e-3f) return;

    glm::vec2 vis0, vis1;
    if (!ui::draw::clipSegment(a, b, clip, vis0, vis1)) return;

    const glm::vec2 dir = d / len;
    if (alpha >= 0.99f) {
        for (float t = 0.f; t < len; t += dash + gap) {
            const float t1 = std::min(t + dash, len);
            glm::vec2 c0, c1;
            if (ui::draw::clipSegment(a + dir * t, a + dir * t1, clip, c0, c1)) {
                cv::line(img, toPt(c0), toPt(c1), bgr(col), thickness, cv::LINE_AA);
            }
        }
        return;
    }

    const int pad = thickness + 2;
    const int x0 = std::max(0, static_cast<int>(std::floor(std::min(vis0.x, vis1.x))) - pad);
    const int y0 = std::max(0, static_cast<int>(std::floor(std::min(vis0.y, vis1.y))) - pad);
    const int x1 = std::min(img.cols, static_cast<int>(std::ceil(std::max(vis0.x, vis1.x))) + pad);
    const int y1 = std::min(img.rows, static_cast<int>(std::ceil(std::max(vis0.y, vis1.y))) + pad);
    if (x1 <= x0 || y1 <= y0) return;

    const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    cv::Mat overlay = img(roi).clone();
    const cv::Scalar strokeCol = bgr(col);
    bool drewAny = false;
    for (float t = 0.f; t < len; t += dash + gap) {
        const float t1 = std::min(t + dash, len);
        glm::vec2 c0, c1;
        if (!ui::draw::clipSegment(a + dir * t, a + dir * t1, clip, c0, c1)) continue;
        cv::line(overlay,
                 cv::Point(static_cast<int>(std::lround(c0.x)) - x0, static_cast<int>(std::lround(c0.y)) - y0),
                 cv::Point(static_cast<int>(std::lround(c1.x)) - x0, static_cast<int>(std::lround(c1.y)) - y0),
                 strokeCol, thickness, cv::LINE_AA);
        drewAny = true;
    }
    if (drewAny) {
        cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
    }
}

void putTextLeft(cv::Mat& img, const std::string& s, float x, float baselineY,
                 double scale, const ofColor& col, int thickness = 1) {
    if (s.empty()) return;
    cv::putText(img, s, cv::Point(static_cast<int>(std::lround(x)), static_cast<int>(std::lround(baselineY))),
                kFont, scale, bgr(col), thickness, cv::LINE_AA);
}

void putTextRight(cv::Mat& img, const std::string& s, float rightX, float baselineY,
                  double scale, const ofColor& col, int thickness = 1) {
    if (s.empty()) return;
    int bl = 0;
    const cv::Size sz = cv::getTextSize(s, kFont, scale, thickness, &bl);
    putTextLeft(img, s, rightX - static_cast<float>(sz.width), baselineY, scale, col, thickness);
}

void putTextCenter(cv::Mat& img, const std::string& s, float cx, float cy,
                   double scale, const ofColor& col, int thickness = 1) {
    if (s.empty()) return;
    int bl = 0;
    const cv::Size sz = cv::getTextSize(s, kFont, scale, thickness, &bl);
    putTextLeft(img, s, cx - sz.width * 0.5f, cy + sz.height * 0.5f, scale, col, thickness);
}

// Aligns player dot shapes strictly by Team::A vs Team::B (matching live GL Theme::drawTeamMarker)
// so two NBA franchises with the same registry TeamMarker never render identical marker shapes.
void drawTeamMarkerCpu(cv::Mat& img, const glm::vec2& c, float r, Team team,
                       const ui::TeamBranding& branding) {
    if (!isSanePt(c) || !std::isfinite(r) || r <= 0.f) return;
    const ui::Palette& p = ui::pal();
    const ofColor fill = ui::teamColor(team, branding);
    const int ri = std::max(2, static_cast<int>(std::lround(r)));
    const int haloR = ri + 2;

    // Dark outer separation halo keeps tightly-guarded players distinct.
    cv::circle(img, toPt(c), haloR, bgr(p.ink), cv::FILLED, cv::LINE_AA);
    cv::circle(img, toPt(c), ri, bgr(fill), cv::FILLED, cv::LINE_AA);

    const float ringR = std::max(1.5f, r - 1.1f);
    if (team == Team::A) {
        blendCircleCpu(img, c, ringR, ofColor::white, 1, 0.82f);
        // Subtle center micro-diamond distinguishes Team::A from Team::B even in monochrome/colorblind views.
        const float d = std::max(2.0f, r * 0.30f);
        const std::vector<cv::Point> diamond = {
            toPt({c.x, c.y - d}),
            toPt({c.x + d, c.y}),
            toPt({c.x, c.y + d}),
            toPt({c.x - d, c.y}),
        };
        cv::fillConvexPoly(img, diamond, cv::Scalar(255, 255, 255), cv::LINE_AA);
        return;
    }
    if (team == Team::B) {
        blendCircleCpu(img, c, ringR, p.teamRimB, 1, 0.88f);
        return;
    }
    blendCircleCpu(img, c, ringR, ofColor::white, 1, 0.50f);
}

void alphaBlitBgra(cv::Mat& dstBgr, const cv::Mat& srcBgra, const glm::vec2& center) {
    if (dstBgr.empty() || dstBgr.type() != CV_8UC3) return;
    if (srcBgra.empty() || srcBgra.type() != CV_8UC4) return;
    if (!isSanePt(center)) return;
    const int x0 = static_cast<int>(std::lround(center.x - srcBgra.cols * 0.5f));
    const int y0 = static_cast<int>(std::lround(center.y - srcBgra.rows * 0.5f));
    for (int sy = 0; sy < srcBgra.rows; ++sy) {
        const int dy = y0 + sy;
        if (dy < 0 || dy >= dstBgr.rows) continue;
        const auto* srow = srcBgra.ptr<cv::Vec4b>(sy);
        auto* drow = dstBgr.ptr<cv::Vec3b>(dy);
        for (int sx = 0; sx < srcBgra.cols; ++sx) {
            const int dx = x0 + sx;
            if (dx < 0 || dx >= dstBgr.cols) continue;
            const int a = srow[sx][3];
            if (a == 0) continue;
            if (a == 255) {
                drow[dx][0] = srow[sx][0];
                drow[dx][1] = srow[sx][1];
                drow[dx][2] = srow[sx][2];
            } else {
                const int inv = 255 - a;
                drow[dx][0] = static_cast<unsigned char>((srow[sx][0] * a + drow[dx][0] * inv + 127) / 255);
                drow[dx][1] = static_cast<unsigned char>((srow[sx][1] * a + drow[dx][1] * inv + 127) / 255);
                drow[dx][2] = static_cast<unsigned char>((srow[sx][2] * a + drow[dx][2] * inv + 127) / 255);
            }
        }
    }
}

cv::Mat loadScaledTeamLogoCpu(const ui::TeamBrand* brand, float maxDimPx) {
    if (!brand || !brand->logoPath || !brand->logoPath[0]) return {};
    if (!std::isfinite(maxDimPx) || maxDimPx <= 0.f) return {};
    std::filesystem::path fsPath;
    if (!pathutil::makeFsPath(ofToDataPath(brand->logoPath, true), fsPath)) return {};
    std::ifstream ifs(fsPath, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    constexpr std::streamsize kMaxLogoFileBytes = 16 * 1024 * 1024;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > kMaxLogoFileBytes) return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<unsigned char> buf(static_cast<std::size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    cv::Mat raw = cv::imdecode(buf, cv::IMREAD_UNCHANGED);
    if (raw.empty() || raw.cols <= 0 || raw.rows <= 0) return {};

    // Normalize bit depth to 8-bit before channel conversion so 16-bit PNGs never cause UB.
    cv::Mat u8;
    if (raw.depth() == CV_8U) {
        u8 = raw;
    } else if (raw.depth() == CV_16U) {
        raw.convertTo(u8, CV_8U, 1.0 / 257.0);
    } else {
        return {};
    }

    // Normalize strictly to 4-channel BGRA (CV_8UC4) for alphaBlitBgra.
    cv::Mat bgra;
    if (u8.channels() == 4) {
        bgra = u8;
    } else if (u8.channels() == 3) {
        cv::cvtColor(u8, bgra, cv::COLOR_BGR2BGRA);
    } else if (u8.channels() == 1) {
        cv::cvtColor(u8, bgra, cv::COLOR_GRAY2BGRA);
    } else {
        return {};
    }
    if (bgra.type() != CV_8UC4) return {};

    const float scale = maxDimPx / static_cast<float>(std::max(1, std::max(bgra.cols, bgra.rows)));
    const int nw = std::max(8, static_cast<int>(std::lround(bgra.cols * scale)));
    const int nh = std::max(8, static_cast<int>(std::lround(bgra.rows * scale)));
    cv::Mat scaled;
    cv::resize(bgra, scaled, cv::Size(nw, nh), 0.0, 0.0, cv::INTER_AREA);
    return (scaled.type() == CV_8UC4) ? scaled : cv::Mat();
}

void drawTeamLogoBadgeCpu(cv::Mat& img, const glm::vec2& c, float r, Team team,
                          const ui::TeamBranding& branding,
                          const cv::Mat& logoA, const cv::Mat& logoB) {
    if (!isSanePt(c) || !std::isfinite(r) || r <= 0.f) return;
    const cv::Mat* logo = (team == Team::A) ? &logoA : ((team == Team::B) ? &logoB : nullptr);
    if (logo != nullptr && !logo->empty()) {
        const ui::Palette& p = ui::pal();
        const int ri = static_cast<int>(std::lround(r));
        cv::circle(img, toPt(c), ri + 2, bgr(p.ink), cv::FILLED, cv::LINE_AA);
        cv::circle(img, toPt(c), ri, bgr(p.pillBg), cv::FILLED, cv::LINE_AA);
        alphaBlitBgra(img, *logo, c);
        cv::circle(img, toPt(c), ri, bgr(ui::teamColor(team, branding)), 1, cv::LINE_AA);
        return;
    }
    drawTeamMarkerCpu(img, c, r, team, branding);
}

struct FloorBadgeCpu {
    glm::vec2   pos{0.f, 0.f};
    std::string text;
    ofColor     accent;
};

void drawPreclippedSegmentsCpu(cv::Mat& img,
                               const std::vector<std::pair<glm::vec2, glm::vec2>>& segs,
                               const ofColor& col, int thickness, float alpha,
                               bool withCasing = false) {
    if (segs.empty() || alpha <= 1e-3f) return;
    const int lw = std::max(1, thickness);
    const cv::Scalar strokeCol = bgr(col);
    const cv::Scalar casingCol = bgr(ui::pal().ink);
    auto renderSegs = [&](cv::Mat& dst, int ox, int oy) {
        if (withCasing) {
            for (const auto& s : segs) {
                cv::line(dst,
                         cv::Point(static_cast<int>(std::lround(s.first.x)) - ox,
                                   static_cast<int>(std::lround(s.first.y)) - oy),
                         cv::Point(static_cast<int>(std::lround(s.second.x)) - ox,
                                   static_cast<int>(std::lround(s.second.y)) - oy),
                         casingCol, lw + 2, cv::LINE_AA);
            }
        }
        for (const auto& s : segs) {
            cv::line(dst,
                     cv::Point(static_cast<int>(std::lround(s.first.x)) - ox,
                               static_cast<int>(std::lround(s.first.y)) - oy),
                     cv::Point(static_cast<int>(std::lround(s.second.x)) - ox,
                               static_cast<int>(std::lround(s.second.y)) - oy),
                     strokeCol, lw, cv::LINE_AA);
        }
    };
    if (alpha >= 0.99f) {
        renderSegs(img, 0, 0);
        return;
    }
    float minX = std::numeric_limits<float>::max();
    float minY = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float maxY = std::numeric_limits<float>::lowest();
    for (const auto& s : segs) {
        minX = std::min({minX, s.first.x, s.second.x});
        minY = std::min({minY, s.first.y, s.second.y});
        maxX = std::max({maxX, s.first.x, s.second.x});
        maxY = std::max({maxY, s.first.y, s.second.y});
    }
    const int pad = lw + (withCasing ? 4 : 2);
    const int x0  = std::max(0, static_cast<int>(std::floor(minX)) - pad);
    const int y0  = std::max(0, static_cast<int>(std::floor(minY)) - pad);
    const int x1  = std::min(img.cols, static_cast<int>(std::ceil(maxX)) + pad);
    const int y1  = std::min(img.rows, static_cast<int>(std::ceil(maxY)) + pad);
    if (x1 <= x0 || y1 <= y0) return;
    const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
    cv::Mat overlay = img(roi).clone();
    renderSegs(overlay, x0, y0);
    cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
}

void drawClosedPolyStrokeCpu(cv::Mat& img, const std::vector<glm::vec2>& poly,
                             const ofRectangle& clip, const ofColor& col,
                             int thickness, float alpha, bool withCasing = false) {
    if (poly.size() < 2u || alpha <= 1e-3f) return;
    std::vector<std::pair<glm::vec2, glm::vec2>> segs;
    segs.reserve(poly.size());
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const glm::vec2& a = poly[i];
        const glm::vec2& b = poly[(i + 1u) % poly.size()];
        if (!isSanePt(a) || !isSanePt(b)) continue;
        glm::vec2 c0, c1;
        if (ui::draw::clipSegment(a, b, clip, c0, c1)) {
            segs.emplace_back(c0, c1);
        }
    }
    drawPreclippedSegmentsCpu(img, segs, col, thickness, alpha, withCasing);
}

void drawDashedPolyCpu(cv::Mat& img, const std::vector<glm::vec2>& poly,
                       float dashPx, float gapPx, const ofRectangle& clip,
                       const ofColor& col, int thickness, float alpha) {
    if (poly.size() < 2u || alpha <= 1e-3f || (dashPx + gapPx) <= 1e-3f) return;
    std::vector<std::pair<glm::vec2, glm::vec2>> segs;
    segs.reserve(poly.size() * 2u);
    const float period = dashPx + gapPx;
    float accum = 0.f;
    for (std::size_t i = 0; i < poly.size(); ++i) {
        const glm::vec2& a = poly[i];
        const glm::vec2& b = poly[(i + 1u) % poly.size()];
        if (!isSanePt(a) || !isSanePt(b)) continue;
        const glm::vec2 diff = b - a;
        const float edgeLen = glm::length(diff);
        if (edgeLen < 1e-3f) continue;
        const glm::vec2 dir = diff / edgeLen;
        float pos = 0.f;
        while (pos < edgeLen - 1e-4f) {
            const float phase = std::fmod(accum, period);
            if (phase < dashPx) {
                const float step = std::min(edgeLen - pos, dashPx - phase);
                glm::vec2 c0, c1;
                if (ui::draw::clipSegment(a + dir * pos, a + dir * (pos + step), clip, c0, c1)) {
                    segs.emplace_back(c0, c1);
                }
                pos   += step;
                accum += step;
            } else {
                const float step = std::min(edgeLen - pos, period - phase);
                pos   += step;
                accum += step;
            }
        }
    }
    drawPreclippedSegmentsCpu(img, segs, col, thickness, alpha, false);
}

void drawChalkStrokesCpu(cv::Mat& img, const std::vector<ui::ChalkStroke>& strokes,
                         int frameIndex, const ofRectangle& clip,
                         const ui::Chalkboard::CourtProjector& project,
                         int thickness, float alpha, const ui::TeamBranding& branding,
                         const FrameTracks* frame = nullptr,
                         ofRectangle* outBounds = nullptr,
                         const FloorTunerParams* tuner = nullptr) {
    const FloorTunerParams tp = tuner ? tuner->sanitized() : FloorTunerParams{};
    const int effThickness = std::max(1, static_cast<int>(std::lround(static_cast<float>(thickness) * tp.chalkWidthScale)));
    struct EmittedSeg {
        glm::vec2 c0;
        glm::vec2 c1;
        int       lw;
    };
    std::vector<EmittedSeg> segs;
    segs.reserve(36);
    bool hasBounds = (outBounds != nullptr && outBounds->width > 0.f && outBounds->height > 0.f);
    const float boundPad = static_cast<float>(std::max(1, effThickness) + 4);

    for (const ui::ChalkStroke& st : strokes) {
        if (!ui::Chalkboard::strokeActiveAt(st, frameIndex)) continue;

        const ui::ResolvedChalkStroke resolved = ui::Chalkboard::resolveStroke(st, frame, tp.arrivalRadiusM);
        const ui::ChalkStroke&        rs       = resolved.stroke;
        const ofColor                 col      = ui::Chalkboard::resolvedStrokeColor(resolved, branding);

        const bool drawTargetRing = resolved.startAnchored &&
                                    (rs.tool == ui::ChalkTool::RunArrow || rs.tool == ui::ChalkTool::ScreenBar) &&
                                    !resolved.endAnchored;
        if (drawTargetRing) {
            const std::vector<glm::vec2> ringPoly =
                ui::floor_fx::projectCourtCirclePoly(rs.endM, tp.arrivalRingRadiusM, clip, project, 32);
            if (ringPoly.size() >= 3u) {
                if (outBounds != nullptr) {
                    ui::floor_fx::growFloorBoundsPoly(*outBounds, hasBounds, ringPoly, boundPad);
                }
                if (resolved.arrived) {
                    blendPolyFill(img, ringPoly, ui::pal().calibOk, tp.scaleAlpha(alpha * 0.18f));
                    drawClosedPolyStrokeCpu(img, ringPoly, clip, ui::pal().ink,
                                            std::max(1, effThickness) + 2, tp.scaleAlpha(alpha * 0.70f), false);
                    drawClosedPolyStrokeCpu(img, ringPoly, clip, ui::pal().calibOk,
                                            std::max(1, effThickness), tp.scaleAlpha(alpha), false);
                } else {
                    std::vector<std::pair<glm::vec2, glm::vec2>> ringSegs;
                    ringSegs.reserve(ringPoly.size() / 2u + 1u);
                    for (std::size_t i = 0; i < ringPoly.size(); i += 2u) {
                        glm::vec2 c0, c1;
                        if (ui::draw::clipSegment(ringPoly[i], ringPoly[(i + 1u) % ringPoly.size()], clip, c0, c1)) {
                            ringSegs.emplace_back(c0, c1);
                        }
                    }
                    const int ringLw = std::max(1, effThickness - 1);
                    drawPreclippedSegmentsCpu(img, ringSegs, ui::pal().ink, ringLw + 2, tp.scaleAlpha(alpha * 0.52f), false);
                    drawPreclippedSegmentsCpu(img, ringSegs, ui::pal().warn, ringLw, tp.scaleAlpha(alpha * 0.72f), false);
                }
            }
        }

        const float resolvedLen = glm::distance(rs.startM, rs.endM);
        if (resolved.arrived && resolvedLen < 0.25f) continue;
        if (resolvedLen < 0.05f) continue;

        segs.clear();
        ui::Chalkboard::emitProjectedStroke(
            rs, clip, project,
            [&](const glm::vec2& c0, const glm::vec2& c1, float widthScale) {
                const int lw = std::max(1, static_cast<int>(std::lround(static_cast<float>(effThickness) * widthScale)));
                segs.push_back({c0, c1, lw});
                if (outBounds != nullptr) {
                    ui::floor_fx::growFloorBounds(*outBounds, hasBounds, c0, boundPad);
                    ui::floor_fx::growFloorBounds(*outBounds, hasBounds, c1, boundPad);
                }
            },
            [&](const std::vector<glm::vec2>& clipped) {
                if (outBounds != nullptr) {
                    ui::floor_fx::growFloorBoundsPoly(*outBounds, hasBounds, clipped, boundPad);
                }
                blendPolyFill(img, clipped, col, alpha * 0.16f);
                for (std::size_t k = 0; k < clipped.size(); ++k) {
                    const glm::vec2& a = clipped[k];
                    const glm::vec2& b = clipped[(k + 1) % clipped.size()];
                    if (!isSanePt(a) || !isSanePt(b)) continue;
                    glm::vec2 c0, c1;
                    if (ui::draw::clipSegment(a, b, clip, c0, c1)) {
                        segs.push_back({c0, c1, std::max(1, thickness)});
                    }
                }
            });

        if (segs.empty()) continue;
        const cv::Scalar strokeCol = bgr(col);
        const cv::Scalar casingCol = bgr(ui::pal().ink);

        // Build perspective-projected convex arrowhead triangle in court metres.
        std::vector<glm::vec2> headPoly;
        if (rs.tool == ui::ChalkTool::RunArrow || rs.tool == ui::ChalkTool::PassArrow) {
            const glm::vec2 diff = rs.endM - rs.startM;
            const float len = glm::length(diff);
            if (len >= 1e-3f) {
                const glm::vec2 dir  = diff / len;
                const glm::vec2 back = -dir;
                const float wing = std::min(0.48f * 1.18f, len * 0.45f);
                const float cs   = std::cos(0.49f);
                const float sn   = std::sin(0.49f);
                const glm::vec2 wL(back.x * cs - back.y * sn, back.x * sn + back.y * cs);
                const glm::vec2 wR(back.x * cs + back.y * sn, -back.x * sn + back.y * cs);
                const glm::vec2 p0 = project(rs.endM);
                const glm::vec2 p1 = project(rs.endM + wL * wing);
                const glm::vec2 p2 = project(rs.endM + wR * wing);
                if (isSanePt(p0) && isSanePt(p1) && isSanePt(p2)) {
                    headPoly = ui::draw::clipPolygon({p0, p1, p2}, clip);
                    if (headPoly.size() >= 3u && outBounds != nullptr) {
                        ui::floor_fx::growFloorBoundsPoly(*outBounds, hasBounds, headPoly, boundPad);
                    }
                }
            }
        }

        auto drawStrokeInto = [&](cv::Mat& dst, int ox, int oy) {
            // Pass 1: Dark contrast casing underneath for broadcast legibility on bright hardwood.
            for (const EmittedSeg& s : segs) {
                cv::line(dst,
                         cv::Point(static_cast<int>(std::lround(s.c0.x)) - ox, static_cast<int>(std::lround(s.c0.y)) - oy),
                         cv::Point(static_cast<int>(std::lround(s.c1.x)) - ox, static_cast<int>(std::lround(s.c1.y)) - oy),
                         casingCol, s.lw + 2, cv::LINE_AA);
            }
            std::vector<cv::Point> headPts;
            if (headPoly.size() >= 3) {
                headPts.reserve(headPoly.size());
                for (const glm::vec2& pt : headPoly) {
                    headPts.emplace_back(static_cast<int>(std::lround(pt.x)) - ox,
                                         static_cast<int>(std::lround(pt.y)) - oy);
                }
                cv::polylines(dst, headPts, true, casingCol, 3, cv::LINE_AA);
            }
            // Pass 2: Primary colored stroke + solid perspective-projected arrowhead.
            for (const EmittedSeg& s : segs) {
                cv::line(dst,
                         cv::Point(static_cast<int>(std::lround(s.c0.x)) - ox, static_cast<int>(std::lround(s.c0.y)) - oy),
                         cv::Point(static_cast<int>(std::lround(s.c1.x)) - ox, static_cast<int>(std::lround(s.c1.y)) - oy),
                         strokeCol, s.lw, cv::LINE_AA);
            }
            if (headPts.size() >= 3) {
                cv::fillConvexPoly(dst, headPts, strokeCol, cv::LINE_AA);
            }
        };

        if (alpha >= 0.99f) {
            drawStrokeInto(img, 0, 0);
            continue;
        }

        // Composite all subsegments of the stroke onto one bounding-box ROI before alpha-blending
        // so interior joints / arrowheads never double-blend or clone multiple ROIs.
        float minX = std::numeric_limits<float>::max();
        float minY = std::numeric_limits<float>::max();
        float maxX = std::numeric_limits<float>::lowest();
        float maxY = std::numeric_limits<float>::lowest();
        int maxLw = 1;
        for (const EmittedSeg& s : segs) {
            minX = std::min({minX, s.c0.x, s.c1.x});
            minY = std::min({minY, s.c0.y, s.c1.y});
            maxX = std::max({maxX, s.c0.x, s.c1.x});
            maxY = std::max({maxY, s.c0.y, s.c1.y});
            maxLw = std::max(maxLw, s.lw);
        }
        for (const glm::vec2& pt : headPoly) {
            minX = std::min(minX, pt.x);
            minY = std::min(minY, pt.y);
            maxX = std::max(maxX, pt.x);
            maxY = std::max(maxY, pt.y);
        }
        const int pad = maxLw + 4;
        const int x0 = std::max(0, static_cast<int>(std::floor(minX)) - pad);
        const int y0 = std::max(0, static_cast<int>(std::floor(minY)) - pad);
        const int x1 = std::min(img.cols, static_cast<int>(std::ceil(maxX)) + pad);
        const int y1 = std::min(img.rows, static_cast<int>(std::ceil(maxY)) + pad);
        if (x1 <= x0 || y1 <= y0) continue;

        const cv::Rect roi(x0, y0, x1 - x0, y1 - y0);
        cv::Mat overlay = img(roi).clone();
        drawStrokeInto(overlay, x0, y0);
        cv::addWeighted(overlay, alpha, img(roi), 1.0 - alpha, 0.0, img(roi));
    }
}

std::string asciiFmtMeters(float v) {
    if (!std::isfinite(v) || v < 0.f) return "--";
    char buf[32] = {0};
    std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(v));
    return std::string(buf);
}

std::string asciiFmtArea(float v) {
    if (!std::isfinite(v) || v < 0.f) return "--";
    char buf[32] = {0};
    std::snprintf(buf, sizeof(buf), "%.0f", static_cast<double>(v));
    return std::string(buf);
}

int totalPossessionsCpu(const std::vector<TacticalSegment>& segs) {
    int maxId = 0;
    for (const TacticalSegment& seg : segs) {
        if (seg.possessionId > maxId) maxId = seg.possessionId;
    }
    return maxId;
}

const char* segmentKindTagCpu(SegmentKind kind) {
    switch (kind) {
        case SegmentKind::Transition:   return "TRANS";
        case SegmentKind::FreeThrow:    return "FT";
        case SegmentKind::DeadBall:     return "DEAD";
        case SegmentKind::SecondChance: return "2ND";
        case SegmentKind::Possession:
        default:                        return "";
    }
}

std::string padTwoDigitsCpu(int n) {
    return (n >= 0 && n < 10 ? "0" : "") + std::to_string(n);
}

std::string segmentCodeCpu(const TacticalSegment& seg) {
    if (seg.possessionId > 0) {
        return "P" + padTwoDigitsCpu(seg.possessionId);
    }
    return "S" + padTwoDigitsCpu(seg.index + 1);
}

float textWidthCpu(const std::string& s, double scale, int thickness = 1) {
    if (s.empty()) return 0.f;
    int bl = 0;
    return static_cast<float>(cv::getTextSize(s, kFont, scale, thickness, &bl).width);
}

} // namespace

cv::Mat renderTacticalCardCanvas(const TacticalCardData& d) {
    const ui::Layout  L = ui::computeLayout(static_cast<float>(kCardW), static_cast<float>(kCardH));
    const ui::Palette& p = ui::pal();
    cv::Mat canvas(kCardH, kCardW, CV_8UC3, bgr(p.ink));

    if (!d.spec || !d.rawRes || !d.dispFrame || !d.baseMetricsA || !d.baseMetricsB ||
        !d.metricsA || !d.metricsB || !d.segments || !d.matchups || !d.overrides ||
        !d.pairwise || !d.chalk) {
        return canvas;
    }

    const CourtSpec&                   spec         = *d.spec;
    const FrameResult&                 rawRes       = *d.rawRes;
    const FrameTracks&                 dispFrame    = *d.dispFrame;
    const TeamMetrics&                 baseMetricsA = *d.baseMetricsA;
    const TeamMetrics&                 baseMetricsB = *d.baseMetricsB;
    const TeamMetrics&                 metricsA     = *d.metricsA;
    const TeamMetrics&                 metricsB     = *d.metricsB;
    const std::vector<TacticalSegment>& segments    = *d.segments;
    const std::vector<MatchupLink>&    matchups     = *d.matchups;
    const std::vector<WhatIfOverride>& overrides    = *d.overrides;
    const PairwiseSeries&              pairwise     = *d.pairwise;
    const ui::Chalkboard&              chalk        = *d.chalk;
    const ui::TeamBranding&            branding     = d.branding;
    const int                          frameIdx     = d.frameIdx;
    const int                          totalFrames  = std::max(1, d.totalFrames);
    const float                        fps          = std::max(1.f, d.fps);
    const int                          activeSeg    = d.activeSeg;
    const int                          selA         = d.selA;
    const int                          selB         = d.selB;
    const TacticalSegment* curSeg = (activeSeg >= 0 && static_cast<std::size_t>(activeSeg) < segments.size())
                                        ? &segments[static_cast<std::size_t>(activeSeg)]
                                        : nullptr;
    const Team segOffense = (curSeg != nullptr && curSeg->kind != SegmentKind::DeadBall)
                                ? curSeg->offenseTeam
                                : Team::Unknown;

    int cntA = 0, cntB = 0;
    for (const Track& tr : dispFrame.tracks) {
        if (tr.team == Team::A) ++cntA;
        else if (tr.team == Team::B) ++cntB;
    }

    blendRect(canvas, L.topBar, p.panel, 1.f);
    blendRect(canvas, ofRectangle(L.topBar.x, L.topBar.y, L.topBar.width, 1.f), p.specular, 0.06f);
    const float topCy = L.topBar.y + L.topBar.height * 0.5f;
    blendRect(canvas, ofRectangle(L.contentLeft - 8.f, topCy - 7.f, 3.f, 14.f), p.ball, 1.f);
    putTextLeft(canvas, "BasketVision", L.contentLeft, topCy + 5.f, 0.54, p.text, 1);

    const std::string tagTxt = "TACTICAL CARD";
    const float tagX = L.contentLeft + 124.f;
    const float tagW = textWidthCpu(tagTxt, 0.34, 1) + 14.f;
    drawStudioBoxCpu(canvas, ofRectangle(tagX, topCy - 9.f, tagW, 18.f), p.ink, 1.f, p.ruleStrong, 0.9f);
    putTextCenter(canvas, tagTxt, tagX + tagW * 0.5f, topCy, 0.34, p.muted, 1);

    const float divX = tagX + tagW + 12.f;
    cv::line(canvas, cv::Point(static_cast<int>(divX), static_cast<int>(topCy - 7.f)),
             cv::Point(static_cast<int>(divX), static_cast<int>(topCy + 7.f)), bgr(p.ruleStrong), 1);
    const std::string clipTag = d.clipFileName + "  |  F " + std::to_string(frameIdx) + " / " + std::to_string(totalFrames);
    putTextLeft(canvas, clipTag, divX + 12.f, topCy + 4.f, 0.44, p.muted, 1);

    const double timeSec = rawRes.frame.timeSec;
    const double durSec  = static_cast<double>(totalFrames) / fps;
    const std::string tcPos = ui::fmtTimecode(timeSec, fps);
    const std::string tcDur = " / " + ui::fmtTimecode(durSec, fps);
    const float tcPosW = textWidthCpu(tcPos, 0.45, 1);
    const float tcDurW = textWidthCpu(tcDur, 0.45, 1);
    const float tcPillW = tcPosW + tcDurW + 20.f;
    const ofRectangle tcR(L.valueRightX - tcPillW, topCy - 12.f, tcPillW, 24.f);
    drawStudioBoxCpu(canvas, tcR, p.ink, 1.f, p.rule, 1.f);
    putTextRight(canvas, tcDur, tcR.getRight() - 10.f, topCy + 4.f, 0.45, p.muted, 1);
    putTextRight(canvas, tcPos, tcR.getRight() - 10.f - tcDurW, topCy + 4.f, 0.45, p.text, 1);
    cv::line(canvas, cv::Point(0, static_cast<int>(L.topBar.getBottom()) - 1),
             cv::Point(kCardW, static_cast<int>(L.topBar.getBottom()) - 1), bgr(p.rule), 1);

    blendRect(canvas, L.video, p.videoBg, 1.f);
    const ofRectangle lb = ui::videoLetterboxRect(L);
    if (d.rgbPixels && d.rgbPixels->isAllocated()) {
        const ofPixels& rgbPix = *d.rgbPixels;
        cv::Mat rgbMat(static_cast<int>(rgbPix.getHeight()), static_cast<int>(rgbPix.getWidth()),
                       CV_8UC3, const_cast<unsigned char*>(rgbPix.getData()));
        const cv::Rect lbRect(static_cast<int>(std::lround(lb.x)), static_cast<int>(std::lround(lb.y)),
                              static_cast<int>(std::lround(lb.width)), static_cast<int>(std::lround(lb.height)));
        cv::Mat resizedRgb;
        cv::resize(rgbMat, resizedRgb, cv::Size(lbRect.width, lbRect.height), 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(resizedRgb, canvas(lbRect), cv::COLOR_RGB2BGR);

        const float sx = lb.width / static_cast<float>(rgbPix.getWidth());
        const float sy = lb.height / static_cast<float>(rgbPix.getHeight());

        const bool hasGuardFloor  = (d.frameModel != nullptr && d.showGuard && !matchups.empty());
        const bool hasWhatIfFloor = (d.frameModel != nullptr && !overrides.empty());
        const bool hasDualFloor   = (d.frameModel != nullptr && selA >= 0 && selB >= 0 && selA != selB);
        const bool hasChalkFloor  = (d.frameModel != nullptr && chalk.countAtFrame(frameIdx) > 0);
        const bool wantFloorFx    = hasGuardFloor || hasWhatIfFloor || hasDualFloor || hasChalkFloor;

        cv::Mat cleanVideoBgr;
        ofRectangle floorBounds;
        bool hasFloorBounds = false;
        std::vector<FloorBadgeCpu> floorBadges;
        std::unordered_set<int> playersWithCourtHalo;

        const FloorTunerParams tp = d.tuner.sanitized();
        const int scaledLine2 = std::max(1, static_cast<int>(std::lround(2.f * tp.chalkWidthScale)));
        const int scaledLine1 = std::max(1, static_cast<int>(std::lround(1.f * tp.chalkWidthScale)));

        if (wantFloorFx) {
            cleanVideoBgr = canvas(lbRect).clone();
            auto videoProj = [&](const glm::vec2& m) -> glm::vec2 {
                const glm::vec2 px = d.frameModel->courtToImage(m);
                if (!isSanePt(px)) return glm::vec2(std::numeric_limits<float>::quiet_NaN());
                return glm::vec2(lb.x + px.x * sx, lb.y + px.y * sy);
            };

            if (hasGuardFloor) {
                const Team offTeam = matchups.front().offenseTeam;
                const Team defTeam = (offTeam == Team::A) ? Team::B
                                                          : ((offTeam == Team::B) ? Team::A : Team::Unknown);
                auto drawDefContest = [&](const glm::vec2& defM, Team team) {
                    const std::vector<glm::vec2> poly =
                        ui::floor_fx::projectCourtCirclePoly(defM, tp.guardContestRadiusM, lb, videoProj, ui::floor_fx::kFloorZoneSegments);
                    if (poly.size() < 3u) return;
                    const ofColor defCol = ui::teamColor(team, branding);
                    blendPolyFill(canvas, poly, defCol, tp.scaleAlpha(0.08f));
                    drawDashedPolyCpu(canvas, poly, 6.f, 4.f, lb, defCol, scaledLine1, tp.scaleAlpha(0.44f));
                    ui::floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, poly, 4.f);
                };
                if (defTeam != Team::Unknown) {
                    for (const Track& tr : dispFrame.tracks) {
                        if (tr.team != defTeam || (!tr.onCourt && !tr.replayEstimated)) continue;
                        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                        drawDefContest(tr.courtM, defTeam);
                    }
                } else {
                    std::unordered_set<int> seenDef;
                    for (const MatchupLink& lk : matchups) {
                        if (lk.defenseId >= 0 && !seenDef.insert(lk.defenseId).second) continue;
                        Team tTeam = Team::B;
                        for (const Track& tr : dispFrame.tracks) {
                            if (tr.selectionId() == lk.defenseId && tr.team != Team::Unknown) {
                                tTeam = tr.team;
                                break;
                            }
                        }
                        drawDefContest(lk.defenseM, tTeam);
                    }
                }

                for (const MatchupLink& lk : matchups) {
                    if (!lk.openLook) continue;
                    const std::vector<glm::vec2> outerPoly =
                        ui::floor_fx::projectCourtCirclePoly(lk.offenseM, tp.openCatchOuterM, lb, videoProj, ui::floor_fx::kFloorZoneSegments);
                    if (outerPoly.size() >= 3u) {
                        blendPolyFill(canvas, outerPoly, p.calibOk, tp.scaleAlpha(0.16f));
                        drawClosedPolyStrokeCpu(canvas, outerPoly, lb, p.ink, scaledLine2 + 2, tp.scaleAlpha(0.65f), false);
                        drawClosedPolyStrokeCpu(canvas, outerPoly, lb, p.calibOk, scaledLine2, tp.scaleAlpha(0.90f), false);
                        ui::floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, outerPoly, 5.f);
                        if (lk.offenseId >= 0) playersWithCourtHalo.insert(lk.offenseId);
                    }
                    const std::vector<glm::vec2> innerPoly =
                        ui::floor_fx::projectCourtCirclePoly(lk.offenseM, tp.openCatchInnerM(), lb, videoProj, ui::floor_fx::kFloorZoneSegments);
                    if (innerPoly.size() >= 3u) {
                        drawClosedPolyStrokeCpu(canvas, innerPoly, lb, p.calibOk, scaledLine1, tp.scaleAlpha(0.55f), false);
                        ui::floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, innerPoly, 4.f);
                    }

                    std::vector<std::pair<glm::vec2, glm::vec2>> linkSegs;
                    ui::floor_fx::emitCourtDashedLine(
                        lk.offenseM, lk.defenseM, 0.45f, 0.35f, lb, videoProj,
                        [&](const glm::vec2& c0, const glm::vec2& c1) {
                            linkSegs.emplace_back(c0, c1);
                            ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c0, 4.f);
                            ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c1, 4.f);
                        });
                    drawPreclippedSegmentsCpu(canvas, linkSegs, p.calibOk, scaledLine1, tp.scaleAlpha(0.65f), true);

                    const glm::vec2 offS = videoProj(lk.offenseM);
                    if (isSanePt(offS) && lb.inside(offS.x, offS.y)) {
                        floorBadges.push_back({{offS.x, offS.y + 18.f},
                                               "OPEN " + asciiFmtMeters(lk.distM) + "m", p.calibOk});
                    }
                }
            }

            if (hasWhatIfFloor) {
                for (const WhatIfOverride& ov : overrides) {
                    const std::vector<glm::vec2> origPoly =
                        ui::floor_fx::projectCourtCirclePoly(ov.originalM, ui::floor_fx::kWhatIfGhostM, lb, videoProj, ui::floor_fx::kFloorZoneSegments);
                    if (origPoly.size() >= 3u) {
                        blendPolyFill(canvas, origPoly, p.text, tp.scaleAlpha(0.08f));
                        drawClosedPolyStrokeCpu(canvas, origPoly, lb, p.muted, scaledLine1, tp.scaleAlpha(0.65f), false);
                        ui::floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, origPoly, 4.f);
                    }
                    const std::vector<glm::vec2> editPoly =
                        ui::floor_fx::projectCourtCirclePoly(ov.editedM, ui::floor_fx::kWhatIfTargetM, lb, videoProj, ui::floor_fx::kFloorZoneSegments);
                    if (editPoly.size() >= 3u) {
                        blendPolyFill(canvas, editPoly, p.warn, tp.scaleAlpha(0.16f));
                        drawClosedPolyStrokeCpu(canvas, editPoly, lb, p.ink, scaledLine2 + 2, tp.scaleAlpha(0.60f), false);
                        drawClosedPolyStrokeCpu(canvas, editPoly, lb, p.warn, scaledLine2, tp.scaleAlpha(0.92f), false);
                        ui::floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, editPoly, 5.f);
                    }
                    std::vector<std::pair<glm::vec2, glm::vec2>> vecSegs;
                    ui::floor_fx::emitCourtDashedLine(
                        ov.originalM, ov.editedM, 0.45f, 0.30f, lb, videoProj,
                        [&](const glm::vec2& c0, const glm::vec2& c1) {
                            vecSegs.emplace_back(c0, c1);
                            ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c0, 5.f);
                            ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c1, 5.f);
                        });
                    drawPreclippedSegmentsCpu(canvas, vecSegs, p.warn, scaledLine2, tp.scaleAlpha(0.92f), true);
                }
            }

            if (hasDualFloor) {
                auto findPreferredTrack = [&](int targetSid) -> const Track* {
                    const Track* fallback = nullptr;
                    for (const Track& tr : dispFrame.tracks) {
                        if (tr.selectionId() != targetSid) continue;
                        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                        if (tr.onCourt || tr.replayEstimated) return &tr;
                        if (fallback == nullptr) fallback = &tr;
                    }
                    return fallback;
                };
                const Track* trA = findPreferredTrack(selA);
                const Track* trB = findPreferredTrack(selB);
                if (trA != nullptr && trB != nullptr) {
                    const float distM = glm::distance(trA->courtM, trB->courtM);
                    const ofColor linkCol = (distM >= tp.openSpacingDistM) ? p.calibOk
                                                                           : ((distM <= ui::floor_fx::kScreenCloseDistM) ? p.warn : p.text);
                    const std::pair<int, glm::vec2> footItems[2] = {{selA, trA->courtM}, {selB, trB->courtM}};
                    for (const auto& item : footItems) {
                        const std::vector<glm::vec2> ringPoly =
                            ui::floor_fx::projectCourtCirclePoly(item.second, ui::floor_fx::kFocusFootRingM, lb, videoProj, ui::floor_fx::kFloorZoneSegments);
                        if (ringPoly.size() >= 3u) {
                            blendPolyFill(canvas, ringPoly, linkCol, tp.scaleAlpha(0.14f));
                            drawClosedPolyStrokeCpu(canvas, ringPoly, lb, p.ink, scaledLine2 + 2, tp.scaleAlpha(0.65f), false);
                            drawClosedPolyStrokeCpu(canvas, ringPoly, lb, linkCol, scaledLine2, tp.scaleAlpha(0.90f), false);
                            ui::floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, ringPoly, 5.f);
                            playersWithCourtHalo.insert(item.first);
                        }
                    }

                    std::vector<std::pair<glm::vec2, glm::vec2>> pairSegs;
                    ui::floor_fx::emitCourtDashedLine(
                        trA->courtM, trB->courtM, 0.50f, 0.32f, lb, videoProj,
                        [&](const glm::vec2& c0, const glm::vec2& c1) {
                            pairSegs.emplace_back(c0, c1);
                            ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c0, 5.f);
                            ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c1, 5.f);
                        });
                    drawPreclippedSegmentsCpu(canvas, pairSegs, linkCol, scaledLine2, tp.scaleAlpha(0.92f), true);

                    const glm::vec2 midS = videoProj((trA->courtM + trB->courtM) * 0.5f);
                    if (isSanePt(midS) && lb.inside(midS.x, midS.y)) {
                        floorBadges.push_back({midS, asciiFmtMeters(distM) + "m", linkCol});
                    }
                }
            }

            if (hasChalkFloor) {
                ofRectangle chalkBounds;
                drawChalkStrokesCpu(canvas, chalk.strokes(), frameIdx, lb, videoProj, 3, 0.94f,
                                    branding, &dispFrame, &chalkBounds, &tp);
                if (chalkBounds.width > 0.f && chalkBounds.height > 0.f) {
                    ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds,
                                                  {chalkBounds.getLeft(), chalkBounds.getTop()}, 0.f);
                    ui::floor_fx::growFloorBounds(floorBounds, hasFloorBounds,
                                                  {chalkBounds.getRight(), chalkBounds.getBottom()}, 0.f);
                }
            }

            if (hasFloorBounds && !cleanVideoBgr.empty() && tp.legOcclusionAlpha > 1e-3f) {
                std::vector<ui::floor_fx::ForegroundPatch> patches;
                ui::floor_fx::extractForegroundLegPatches(*d.rgbPixels, dispFrame, &rawRes.frame,
                                                          lb, lb, floorBounds, patches,
                                                          tp.legColorDistSqThresh());
                const float legGain = std::clamp(tp.legOcclusionAlpha, 0.f, 1.f);
                for (const ui::floor_fx::ForegroundPatch& patch : patches) {
                    if (patch.width <= 0 || patch.height <= 0 ||
                        patch.alpha.size() < static_cast<std::size_t>(patch.width) * static_cast<std::size_t>(patch.height)) {
                        continue;
                    }
                    const int px0 = static_cast<int>(std::floor(patch.screenRect.x));
                    const int py0 = static_cast<int>(std::floor(patch.screenRect.y));
                    const int px1 = static_cast<int>(std::ceil(patch.screenRect.getRight()));
                    const int py1 = static_cast<int>(std::ceil(patch.screenRect.getBottom()));
                    const int pw  = px1 - px0;
                    const int ph  = py1 - py0;
                    if (pw <= 0 || ph <= 0) continue;

                    const int cx0 = std::max({0, lbRect.x, px0});
                    const int cy0 = std::max({0, lbRect.y, py0});
                    const int cx1 = std::min({canvas.cols, lbRect.x + lbRect.width, px1});
                    const int cy1 = std::min({canvas.rows, lbRect.y + lbRect.height, py1});
                    if (cx1 <= cx0 || cy1 <= cy0) continue;

                    cv::Mat alphaSrc(patch.height, patch.width, CV_8UC1,
                                     const_cast<unsigned char*>(patch.alpha.data()));
                    cv::Mat alphaResized;
                    if (pw == patch.width && ph == patch.height) {
                        alphaResized = alphaSrc;
                    } else {
                        cv::resize(alphaSrc, alphaResized, cv::Size(pw, ph), 0.0, 0.0, cv::INTER_LINEAR);
                    }

                    for (int y = cy0; y < cy1; ++y) {
                        const unsigned char* aRow   = alphaResized.ptr<unsigned char>(y - py0);
                        const cv::Vec3b*     srcRow = cleanVideoBgr.ptr<cv::Vec3b>(y - lbRect.y);
                        cv::Vec3b*           dstRow = canvas.ptr<cv::Vec3b>(y);
                        for (int x = cx0; x < cx1; ++x) {
                            const int aRaw = aRow[x - px0];
                            if (aRaw == 0) continue;
                            const int a = (legGain >= 0.999f)
                                              ? aRaw
                                              : std::clamp(static_cast<int>(std::lround(static_cast<float>(aRaw) * legGain)), 0, 255);
                            if (a == 0) continue;
                            const cv::Vec3b& cleanPx = srcRow[x - lbRect.x];
                            if (a == 255) {
                                dstRow[x] = cleanPx;
                            } else {
                                const int inv = 255 - a;
                                dstRow[x][0] = static_cast<unsigned char>((cleanPx[0] * a + dstRow[x][0] * inv + 127) / 255);
                                dstRow[x][1] = static_cast<unsigned char>((cleanPx[1] * a + dstRow[x][1] * inv + 127) / 255);
                                dstRow[x][2] = static_cast<unsigned char>((cleanPx[2] * a + dstRow[x][2] * inv + 127) / 255);
                            }
                        }
                    }
                }
            }

            for (const FloorBadgeCpu& b : floorBadges) {
                if (b.text.empty() || !isSanePt(b.pos)) continue;
                const float tw = textWidthCpu(b.text, 0.36, 1);
                const float bw = tw + 12.f;
                const float bh = 16.f;
                const float bx = std::clamp(b.pos.x - bw * 0.5f,
                                            lb.x + 3.f, std::max(lb.x + 3.f, lb.getRight() - bw - 3.f));
                const float by = std::clamp(b.pos.y - bh * 0.5f,
                                            lb.y + 3.f, std::max(lb.y + 3.f, lb.getBottom() - bh - 3.f));
                drawStudioBoxCpu(canvas, ofRectangle(bx, by, bw, bh), p.ink, 0.88f, b.accent, 0.80f);
                putTextCenter(canvas, b.text, bx + bw * 0.5f, by + bh * 0.5f, 0.36, b.accent, 1);
            }
        }

        const bool hasAnyFocus = (selA >= 0 || selB >= 0);
        for (const Track& tr : dispFrame.tracks) {
            if (tr.recoveredFoot) {
                const glm::vec2 foot(lb.x + tr.footPx.x * sx, lb.y + tr.footPx.y * sy);
                if (isSanePt(foot) && lb.inside(foot.x, foot.y)) {
                    drawTeamMarkerCpu(canvas, foot, 5.5f, tr.team, branding);
                    if (!tr.jerseyNumber.empty()) {
                        putTextLeft(canvas, tr.jerseyNumber, foot.x + 8.f, foot.y - 3.f, 0.44, p.text, 1);
                    }
                }
                continue;
            }
            if (!tr.visible) continue;
            const ofRectangle boxR(lb.x + tr.box.x * sx, lb.y + tr.box.y * sy,
                                   tr.box.width * sx, tr.box.height * sy);
            if (!boxR.intersects(lb)) continue;
            const bool isSec = (selB >= 0 && tr.selectionId() == selB);
            const bool isPri = (selA >= 0 && tr.selectionId() == selA);
            const bool focused = isPri || isSec;
            const float opacity = (hasAnyFocus && !focused) ? 0.38f : 0.95f;
            const ofColor col = isSec ? p.warn : ui::teamColor(tr.team, branding);

            if (playersWithCourtHalo.count(tr.selectionId()) == 0u &&
                std::isfinite(tr.footPx.x) && std::isfinite(tr.footPx.y)) {
                const glm::vec2 foot(lb.x + tr.footPx.x * sx, lb.y + tr.footPx.y * sy);
                if (lb.inside(foot.x, foot.y)) {
                    const float rx = std::clamp(boxR.width * 0.28f, 7.f, 26.f);
                    const float ry = rx * 0.36f;
                    drawGroundEllipseCpu(canvas, foot, rx, ry, col,
                                         focused ? 0.22f : (0.10f * opacity),
                                         focused ? 0.90f : (0.58f * opacity),
                                         focused ? 2 : 1);
                }
            }

            if (focused) {
                drawStudioBoxCpu(canvas, boxR, col, 0.04f, col, 0.45f);
                drawCornerReticleCpu(canvas, boxR, 0.24f, col, 2, 0.98f);
            } else {
                const float retAlpha = (tr.occluded || tr.positionEstimated ? 0.62f : 0.90f) * opacity;
                drawCornerReticleCpu(canvas, boxR, 0.22f, col, tr.occluded ? 1 : 2, retAlpha);
            }

            if (!tr.jerseyNumber.empty() && tr.box.y > 18.f) {
                int bl = 0;
                const cv::Size tsz = cv::getTextSize(tr.jerseyNumber, kFont, 0.44, 1, &bl);
                const float pillW = static_cast<float>(tsz.width) + 14.f;
                const float pillH = 18.f;
                const float px = std::clamp(boxR.x + (boxR.width - pillW) * 0.5f,
                                            lb.x + 2.f, std::max(lb.x + 2.f, lb.getRight() - pillW - 2.f));
                const float py = boxR.y - pillH - 4.f;
                if (py >= lb.y && py + pillH <= lb.getBottom()) {
                    const ofRectangle pill(px, py, pillW, pillH);
                    drawStudioBoxCpu(canvas, pill, p.ink, 0.86f * opacity, col, 0.68f * opacity);
                    blendRect(canvas, ofRectangle(px + 1.f, py + 3.f, 2.5f, pillH - 6.f), col, opacity);
                    putTextCenter(canvas, tr.jerseyNumber, px + 4.f + (pillW - 4.f) * 0.5f,
                                  py + pillH * 0.5f, 0.44, p.text, 1);
                }
            }
        }

        // Calibration studio HUD badge (dynamically sized, top specular edge, status halo)
        const std::string c1 = std::string(rawRes.calib.trusted ? "CALIB OK  |  COURT LINES" : "CUTAWAY") +
                               "  |  T=" + std::to_string(rawRes.calib.heldFrames) + "f";
        const std::string c2 = "DET " + std::to_string(rawRes.detections) + "   |   BOARD " +
                               ui::teamCode(Team::A, branding) + " " + std::to_string(cntA) + " / " +
                               ui::teamCode(Team::B, branding) + " " + std::to_string(cntB) +
                               "   (MEAS " + std::to_string(rawRes.onCourt) + ")";
        const float hudW = std::max(textWidthCpu(c1, 0.42, 1) + 26.f, textWidthCpu(c2, 0.38, 1) + 14.f) + 16.f;
        const ofRectangle hudR(lb.x + 10.f, lb.y + 10.f, hudW, 44.f);
        const ofColor cCol = rawRes.calib.trusted ? p.calibOk : p.calibLost;
        drawStudioBoxCpu(canvas, hudR, p.ink, 0.84f, p.ruleStrong, 0.85f, true);
        blendCircleCpu(canvas, {hudR.x + 12.f, hudR.y + 15.f}, 5.0f, cCol, cv::FILLED, 0.24f);
        cv::circle(canvas, toPt({hudR.x + 12.f, hudR.y + 15.f}), 3, bgr(cCol), cv::FILLED, cv::LINE_AA);
        putTextLeft(canvas, c1, hudR.x + 22.f, hudR.y + 19.f, 0.42, cCol, 1);
        putTextLeft(canvas, c2, hudR.x + 12.f, hudR.y + 36.f, 0.38, p.muted, 1);
    }
    cv::rectangle(canvas, toPt({lb.x, lb.y}), toPt({lb.getRight(), lb.getBottom()}), bgr(p.ruleStrong), 1);
    blendRect(canvas, ofRectangle(lb.x + 1.f, lb.y + 1.f, lb.width - 2.f, 1.f), p.specular, 0.06f);

    const float botBandH = L.video.getBottom() - lb.getBottom();
    if (botBandH >= 28.f) {
        int openCnt = 0;
        float minG = 1e9f;
        for (const MatchupLink& lk : matchups) {
            if (lk.openLook) ++openCnt;
            if (std::isfinite(lk.distM) && lk.distM < minG) minG = lk.distM;
        }
        const std::string gStr = (minG < 1e8f) ? (asciiFmtMeters(minG) + "m") : "--";
        std::string cap = "OPEN LOOKS " + std::to_string(openCnt) + "   |   MIN GUARD " + gStr;
        if (!overrides.empty()) cap += "   |   WHAT-IF SIMULATION ACTIVE";
        else if (!chalk.strokes().empty()) cap += "   |   FLOOR CHALKBOARD ACTIVE";
        putTextCenter(canvas, cap, L.video.x + L.video.width * 0.5f,
                      lb.getBottom() + botBandH * 0.5f, 0.38, p.muted, 1);
    }

    blendRect(canvas, L.rightColumn, p.panel, 1.f);
    cv::line(canvas, cv::Point(static_cast<int>(L.rightColumn.x), static_cast<int>(L.rightColumn.y)),
             cv::Point(static_cast<int>(L.rightColumn.x), static_cast<int>(L.rightColumn.getBottom())),
             bgr(p.rule), 1);

    const float logoRadius = ui::MinimapView::kDotRadius;
    const cv::Mat logoA = loadScaledTeamLogoCpu(branding.find(Team::A), logoRadius * 1.88f);
    const cv::Mat logoB = loadScaledTeamLogoCpu(branding.find(Team::B), logoRadius * 1.88f);
    cv::Mat hdrLogoA, hdrLogoB;
    auto scaleHdrLogo = [](const cv::Mat& src, cv::Mat& dst) {
        if (src.empty()) return;
        const float s = 18.f / static_cast<float>(std::max(1, std::max(src.cols, src.rows)));
        const int nw = std::max(8, static_cast<int>(std::lround(src.cols * s)));
        const int nh = std::max(8, static_cast<int>(std::lround(src.rows * s)));
        cv::resize(src, dst, cv::Size(nw, nh), 0.0, 0.0, cv::INTER_AREA);
    };
    scaleHdrLogo(logoA, hdrLogoA);
    scaleHdrLogo(logoB, hdrLogoB);

    blendRect(canvas, L.roundHeader, p.panelElevated, 1.f);
    blendRect(canvas, ofRectangle(L.roundHeader.x, L.roundHeader.y, L.roundHeader.width, 1.f), p.specular, 0.06f);
    cv::line(canvas, cv::Point(static_cast<int>(L.roundHeader.x), static_cast<int>(L.roundHeader.getBottom()) - 1),
             cv::Point(static_cast<int>(L.roundHeader.getRight()), static_cast<int>(L.roundHeader.getBottom()) - 1),
             bgr(p.rule), 1);

    const float rx0 = L.roundHeader.x + L.insetX;
    std::string shotHdr = "CUTAWAY";
    std::string offPillTxt;
    if (curSeg != nullptr) {
        if (curSeg->kind == SegmentKind::DeadBall) {
            shotHdr = "DEAD BALL";
        } else {
            const int totPoss = totalPossessionsCpu(segments);
            const int curNo   = (curSeg->possessionId > 0) ? curSeg->possessionId : (curSeg->index + 1);
            const int totNo   = (totPoss > 0) ? totPoss : static_cast<int>(segments.size());
            shotHdr = "POSS " + padTwoDigitsCpu(curNo) + " / " + padTwoDigitsCpu(totNo);
            if (segOffense != Team::Unknown) {
                const char* tag  = segmentKindTagCpu(curSeg->kind);
                const char* role = (tag[0] != '\0') ? tag : "OFF";
                offPillTxt = std::string(ui::teamCode(segOffense, branding)) + " " + role;
            }
        }
    }
    putTextLeft(canvas, shotHdr, rx0, L.roundHeader.y + 14.f, 0.40, p.text, 1);
    if (!offPillTxt.empty() && segOffense != Team::Unknown) {
        const ofColor offCol = ui::teamColor(segOffense, branding);
        const float px = rx0 + textWidthCpu(shotHdr, 0.40, 1) + 12.f;
        const float pw = textWidthCpu(offPillTxt, 0.34, 1) + 20.f;
        const ofRectangle opR(px, L.roundHeader.y + 3.f, pw, 15.f);
        drawStudioBoxCpu(canvas, opR, offCol, 0.16f, offCol, 0.55f);
        cv::circle(canvas, toPt({opR.x + 7.f, opR.y + opR.height * 0.5f}), 3, bgr(offCol), cv::FILLED, cv::LINE_AA);
        putTextLeft(canvas, offPillTxt, opR.x + 13.f, opR.y + 11.f, 0.34, p.text, 1);
    }

    const float halfCol = (L.roundHeader.width - 2.f * L.insetX) * 0.5f;
    const float rowTop = L.roundHeader.y + 20.f;
    const float rowH   = std::max(18.f, L.roundHeader.getBottom() - rowTop - 3.f);
    const float teamCy = rowTop + rowH * 0.5f;
    cv::line(canvas, cv::Point(static_cast<int>(rx0 + halfCol), static_cast<int>(rowTop + 2.f)),
             cv::Point(static_cast<int>(rx0 + halfCol), static_cast<int>(rowTop + rowH - 2.f)), bgr(p.rule), 1);

    const Team hdrTeams[2] = {Team::A, Team::B};
    const int  hdrCnts[2]  = {cntA, cntB};
    const cv::Mat* hdrLogos[2] = {&hdrLogoA, &hdrLogoB};
    for (int ti = 0; ti < 2; ++ti) {
        const Team tm = hdrTeams[ti];
        const bool isOff = (segOffense == tm);
        const ofColor tc = ui::teamColor(tm, branding);
        const float colL = rx0 + static_cast<float>(ti) * (halfCol + 8.f);
        const float colR = rx0 + static_cast<float>(ti + 1) * halfCol - (ti == 0 ? 8.f : 0.f);
        const ofRectangle cR(colL, rowTop, std::max(1.f, colR - colL), rowH);
        if (isOff) blendRect(canvas, cR, tc, 0.10f);
        blendRect(canvas, ofRectangle(cR.x, cR.y + 2.f, isOff ? 3.f : 2.f, std::max(1.f, cR.height - 4.f)),
                  tc, isOff ? 0.96f : 0.45f);
        if (hdrLogos[ti] != nullptr && !hdrLogos[ti]->empty()) {
            alphaBlitBgra(canvas, *hdrLogos[ti], {cR.x + 15.f, teamCy});
        } else {
            drawTeamMarkerCpu(canvas, {cR.x + 13.f, teamCy}, 6.0f, tm, branding);
        }
        const ui::TeamBrand* br = branding.find(tm);
        const std::string tName = br ? br->label : ui::teamCode(tm, branding);
        putTextLeft(canvas, tName, cR.x + 28.f, teamCy + 4.f, 0.42, isOff ? p.text : p.muted, 1);
        putTextRight(canvas, std::to_string(hdrCnts[ti]) + " / 5", cR.getRight() - 4.f,
                     teamCy + 4.f, 0.40, isOff ? p.text : p.muted, 1);
    }

    ui::MinimapView minimap;
    minimap.setup(spec, true);
    const ui::MinimapView::Geom g = minimap.computeGeom(L);

    struct CardBallDisplay {
        bool       visible    = false;
        BallSource source     = BallSource::Measured;
        bool       hasCarrier = false;
        glm::vec2  screenPos{0.f, 0.f};
        glm::vec2  pipScreenPos{0.f, 0.f};
    };
    CardBallDisplay cardBall;
    if (dispFrame.ball && std::isfinite(dispFrame.ball->courtM.x) && std::isfinite(dispFrame.ball->courtM.y)) {
        cardBall.source = effectiveBallSourceCpu(*dispFrame.ball);
        glm::vec2 ballCourtM = dispFrame.ball->courtM;
        if (cardBall.source == BallSource::CarrierHold && dispFrame.ball->carrierSelectionId >= 0) {
            const int cid = dispFrame.ball->carrierSelectionId;
            const WhatIfOverride* carrierOv = nullptr;
            for (const WhatIfOverride& ov : overrides) {
                if (ov.selectionId == cid && std::isfinite(ov.editedM.x) && std::isfinite(ov.editedM.y)) {
                    carrierOv = &ov;
                    break;
                }
            }
            for (const Track& tr : dispFrame.tracks) {
                if (tr.selectionId() != cid || (!tr.onCourt && !tr.replayEstimated)) continue;
                if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                const glm::vec2 rawM = (carrierOv != nullptr) ? carrierOv->editedM : tr.courtM;
                ballCourtM = glm::vec2(std::clamp(rawM.x, 0.f, spec.length),
                                       std::clamp(rawM.y, 0.f, spec.width));
                cardBall.hasCarrier = true;
                break;
            }
            if (!cardBall.hasCarrier && carrierOv != nullptr) {
                ballCourtM = glm::vec2(std::clamp(carrierOv->editedM.x, 0.f, spec.length),
                                       std::clamp(carrierOv->editedM.y, 0.f, spec.width));
            }
            cardBall.screenPos = minimap.courtToScreen(g, ballCourtM);
            if (cardBall.hasCarrier) {
                const float pipOffset = logoRadius + ui::MinimapView::kCarrierPipRadius + kCardCarrierPipGap;
                cardBall.pipScreenPos =
                    cardBall.screenPos + carrierPipDirectionCpu(g.courtRect, cardBall.screenPos) * pipOffset;
            }
        } else {
            cardBall.screenPos = minimap.courtToScreen(g, ballCourtM);
        }
        cardBall.visible = containsCourtMarkerCpu(g.courtRect, cardBall.screenPos);
    }

    putTextLeft(canvas, "TACTICAL BOARD", g.block.x + L.insetX, g.block.y + 15.f, 0.40, p.muted, 1);
    const int segAttackHalf = (rawRes.calib.trusted && curSeg != nullptr && curSeg->kind != SegmentKind::DeadBall)
                                  ? d.segAttackHalf
                                  : -1;
    if (segOffense != Team::Unknown) {
        const char* tag  = (curSeg != nullptr) ? segmentKindTagCpu(curSeg->kind) : "";
        const char* role = (tag[0] != '\0') ? tag : "OFF";
        const std::string offTxt = std::string(ui::teamCode(segOffense, branding)) + " " + role;
        const float rx = g.block.getRight() - L.insetX;
        const float ay = g.block.y + 11.f;
        if (segAttackHalf == 1) {
            cv::line(canvas, cv::Point(static_cast<int>(rx - 14.f), static_cast<int>(ay)),
                     cv::Point(static_cast<int>(rx - 3.f), static_cast<int>(ay)), bgr(p.text), 1, cv::LINE_AA);
            std::vector<cv::Point> aTri = {toPt({rx, ay}), toPt({rx - 5.f, ay - 3.f}), toPt({rx - 5.f, ay + 3.f})};
            cv::fillConvexPoly(canvas, aTri, bgr(p.text), cv::LINE_AA);
            putTextRight(canvas, offTxt, rx - 20.f, g.block.y + 15.f, 0.38, p.text, 1);
        } else if (segAttackHalf == 0) {
            cv::line(canvas, cv::Point(static_cast<int>(rx - 11.f), static_cast<int>(ay)),
                     cv::Point(static_cast<int>(rx), static_cast<int>(ay)), bgr(p.text), 1, cv::LINE_AA);
            std::vector<cv::Point> aTri = {toPt({rx - 14.f, ay}), toPt({rx - 9.f, ay - 3.f}), toPt({rx - 9.f, ay + 3.f})};
            cv::fillConvexPoly(canvas, aTri, bgr(p.text), cv::LINE_AA);
            putTextRight(canvas, offTxt, rx - 20.f, g.block.y + 15.f, 0.38, p.text, 1);
        } else {
            putTextRight(canvas, offTxt, rx, g.block.y + 15.f, 0.38, p.text, 1);
        }
    }
    putTextLeft(canvas, asciiFmtMeters(spec.length) + " x " + asciiFmtMeters(spec.width) + " m",
                g.block.x + L.insetX, g.block.y + 30.f, 0.38, p.muted, 1);
    if (cardBall.visible) {
        const bool isCarrier = (cardBall.source == BallSource::CarrierHold);
        putTextRight(canvas, isCarrier ? "CARRIER EST." : "BALL EST.",
                     g.block.getRight() - L.insetX, g.block.y + 30.f, 0.38,
                     isCarrier ? p.warn : p.ball, 1);
    }

    const ofRectangle apronR(g.courtRect.x - 6.f, g.courtRect.y - 6.f,
                             g.courtRect.width + 12.f, g.courtRect.height + 12.f);
    drawStudioBoxCpu(canvas, apronR, p.courtApron, 1.f, p.rule, 1.f);
    blendRect(canvas, g.courtRect, p.courtFloor, 1.f);
    constexpr int kCardStrips = 8;
    const float cardStripH = g.courtRect.height / static_cast<float>(kCardStrips);
    for (int i = 0; i < kCardStrips; ++i) {
        const ofColor& plankCol = (i % 3 == 0) ? p.courtPlank : ((i % 3 == 1) ? p.courtFloor : p.courtPlankAlt);
        blendRect(canvas, ofRectangle(g.courtRect.x, g.courtRect.y + static_cast<float>(i) * cardStripH,
                                      g.courtRect.width, cardStripH + 0.5f), plankCol, 1.f);
    }
    const float halfW = spec.width * 0.5f;
    const float halfPW = spec.paintWidth * 0.5f;
    const float pd = spec.paintDepth;
    const float pSpans[2][2] = {{0.f, pd}, {spec.length - pd, spec.length}};
    for (const auto& sp : pSpans) {
        const glm::vec2 tl = minimap.courtToScreen(g, {sp[0], halfW - halfPW});
        const glm::vec2 br = minimap.courtToScreen(g, {sp[1], halfW + halfPW});
        blendRect(canvas, ofRectangle(tl.x, tl.y, br.x - tl.x, br.y - tl.y), p.courtKey, 1.f);
    }
    cv::rectangle(canvas, toPt({g.courtRect.x, g.courtRect.y}),
                  toPt({g.courtRect.getRight(), g.courtRect.getBottom()}), bgr(p.ruleStrong), 1);

    for (const ofPolyline& pl : minimap.courtLines()) {
        const auto& vs = pl.getVertices();
        for (std::size_t k = 0; k + 1 < vs.size(); ++k) {
            drawClippedLine(canvas, minimap.courtToScreen(g, {vs[k].x, vs[k].y}),
                            minimap.courtToScreen(g, {vs[k + 1].x, vs[k + 1].y}),
                            g.courtRect, p.courtLine, 2);
        }
    }

    auto mapProj = [&](const glm::vec2& m) -> glm::vec2 { return minimap.courtToScreen(g, m); };

    const FloorTunerParams mapTp = d.tuner.sanitized();
    if (d.showGuard) {
        const Team mapOffTeam = (segOffense != Team::Unknown)
                                    ? segOffense
                                    : (!matchups.empty() ? matchups.front().offenseTeam : Team::Unknown);
        const Team mapDefTeam = (mapOffTeam == Team::A) ? Team::B
                                                        : ((mapOffTeam == Team::B) ? Team::A : Team::Unknown);
        auto drawMapDefZone = [&](const glm::vec2& defM, Team team) {
            const std::vector<glm::vec2> poly =
                ui::floor_fx::projectCourtCirclePoly(defM, mapTp.guardContestRadiusM, g.courtRect, mapProj, ui::floor_fx::kFloorZoneSegments);
            if (poly.size() < 3u) return;
            const ofColor defCol = ui::teamColor(team, branding);
            blendPolyFill(canvas, poly, defCol, mapTp.scaleAlpha(0.07f));
            drawDashedPolyCpu(canvas, poly, 5.f, 3.5f, g.courtRect, defCol, 1, mapTp.scaleAlpha(0.34f));
        };
        if (mapDefTeam != Team::Unknown) {
            for (const Track& tr : dispFrame.tracks) {
                if (tr.team != mapDefTeam || (!tr.onCourt && !tr.replayEstimated)) continue;
                if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                drawMapDefZone(tr.courtM, mapDefTeam);
            }
        } else {
            std::unordered_set<int> seenDef;
            for (const MatchupLink& lk : matchups) {
                if (lk.defenseId >= 0 && !seenDef.insert(lk.defenseId).second) continue;
                Team tTeam = Team::B;
                for (const Track& tr : dispFrame.tracks) {
                    if (tr.selectionId() == lk.defenseId && tr.team != Team::Unknown) {
                        tTeam = tr.team;
                        break;
                    }
                }
                drawMapDefZone(lk.defenseM, tTeam);
            }
        }

        for (const MatchupLink& lk : matchups) {
            if (lk.openLook) {
                const std::vector<glm::vec2> openPoly =
                    ui::floor_fx::projectCourtCirclePoly(lk.offenseM, mapTp.openCatchOuterM, g.courtRect, mapProj, ui::floor_fx::kFloorZoneSegments);
                if (openPoly.size() >= 3u) {
                    blendPolyFill(canvas, openPoly, p.calibOk, mapTp.scaleAlpha(0.13f));
                    drawClosedPolyStrokeCpu(canvas, openPoly, g.courtRect, p.calibOk, 1, mapTp.scaleAlpha(0.72f), false);
                }
            }
            const glm::vec2 offS = minimap.courtToScreen(g, lk.offenseM);
            const glm::vec2 defS = minimap.courtToScreen(g, lk.defenseM);
            drawDashedLineCpu(canvas, offS, defS, 4.f, 3.f, g.courtRect,
                              lk.openLook ? p.warn : p.muted, 1, lk.openLook ? 0.80f : 0.65f);
            if (lk.openLook) {
                const int openR = static_cast<int>(std::lround(ui::MinimapView::kDotRadius + 4.0f));
                cv::circle(canvas, toPt(offS), openR, bgr(p.warn), 2, cv::LINE_AA);
            }
            const glm::vec2 mid = (offS + defS) * 0.5f;
            if (glm::distance(offS, defS) >= 24.f) {
                const std::string dl = asciiFmtMeters(lk.distM) + "m";
                blendRect(canvas, ofRectangle(mid.x - 16.f, mid.y - 7.f, 32.f, 13.f), p.panel, 0.82f);
                putTextCenter(canvas, dl, mid.x, mid.y, 0.34, lk.openLook ? p.warn : p.muted, 1);
            }
        }
    }

    if (selA >= 0 && selB >= 0 && selA != selB) {
        bool alreadyLinked = false;
        if (d.showGuard) {
            for (const MatchupLink& lk : matchups) {
                if ((lk.offenseId == selA && lk.defenseId == selB) ||
                    (lk.offenseId == selB && lk.defenseId == selA)) {
                    alreadyLinked = true;
                    break;
                }
            }
        }
        if (!alreadyLinked) {
            const Track* trA = nullptr;
            const Track* trB = nullptr;
            for (const Track& tr : dispFrame.tracks) {
                if (!tr.onCourt && !tr.replayEstimated) continue;
                if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                const int sid = tr.selectionId();
                if (sid == selA && trA == nullptr) trA = &tr;
                else if (sid == selB && trB == nullptr) trB = &tr;
            }
            if (trA != nullptr && trB != nullptr) {
                const glm::vec2 pA = minimap.courtToScreen(
                    g, {std::clamp(trA->courtM.x, 0.f, spec.length), std::clamp(trA->courtM.y, 0.f, spec.width)});
                const glm::vec2 pB = minimap.courtToScreen(
                    g, {std::clamp(trB->courtM.x, 0.f, spec.length), std::clamp(trB->courtM.y, 0.f, spec.width)});
                const float distM = glm::distance(trA->courtM, trB->courtM);
                const ofColor lc = (distM >= mapTp.openSpacingDistM) ? p.calibOk
                                                                     : ((distM <= ui::floor_fx::kScreenCloseDistM) ? p.warn : p.text);
                drawDashedLineCpu(canvas, pA, pB, 4.5f, 3.f, g.courtRect, lc,
                                  std::max(1, static_cast<int>(std::lround(2.f * mapTp.chalkWidthScale))),
                                  mapTp.scaleAlpha(0.90f));
                const glm::vec2 mid = (pA + pB) * 0.5f;
                if (containsCourtMarkerCpu(g.courtRect, mid) && glm::distance(pA, pB) >= 20.f) {
                    const std::string dl = asciiFmtMeters(distM) + "m";
                    const float pw = textWidthCpu(dl, 0.36, 1) + 10.f;
                    drawStudioBoxCpu(canvas, ofRectangle(mid.x - pw * 0.5f, mid.y - 7.5f, pw, 15.f),
                                     p.ink, 0.88f, lc, 0.78f);
                    putTextCenter(canvas, dl, mid.x, mid.y, 0.36, lc, 1);
                }
            }
        }
    }

    for (const WhatIfOverride& ov : overrides) {
        const glm::vec2 oS = minimap.courtToScreen(g, ov.originalM);
        const glm::vec2 eS = minimap.courtToScreen(g, ov.editedM);
        cv::circle(canvas, toPt(oS), 8, bgr(p.muted), 1, cv::LINE_AA);
        drawDashedLineCpu(canvas, oS, eS, 4.f, 3.f, g.courtRect, p.warn, 2, 0.90f);
    }

    if (!chalk.strokes().empty()) {
        drawChalkStrokesCpu(canvas, chalk.strokes(), frameIdx, g.courtRect, mapProj, 2, 0.92f, branding, &dispFrame,
                            nullptr, &mapTp);
    }

    // Players, selection rings, jersey labels, basketball (3-tier honest rendering)
    const int ringR = static_cast<int>(std::lround(ui::MinimapView::kSelectRadius));
    if (cardBall.visible && cardBall.source == BallSource::CarrierHold && cardBall.hasCarrier) {
        blendCircleCpu(canvas, cardBall.screenPos, logoRadius + kCardCarrierAuraPad,
                       p.warn, cv::FILLED, kCardCarrierAuraAlpha);
        blendCircleCpu(canvas, cardBall.screenPos, logoRadius + ui::MinimapView::kCarrierHaloPad,
                       p.warn, 2, kCardCarrierHaloAlpha);
    }
    std::vector<std::size_t> drawOrder(dispFrame.tracks.size());
    for (std::size_t i = 0; i < dispFrame.tracks.size(); ++i) drawOrder[i] = i;
    std::stable_sort(drawOrder.begin(), drawOrder.end(), [&](std::size_t a, std::size_t b) {
        const bool visA = dispFrame.tracks[a].visible && dispFrame.tracks[a].onCourt;
        const bool visB = dispFrame.tracks[b].visible && dispFrame.tracks[b].onCourt;
        return visA < visB;
    });
    for (const std::size_t idx : drawOrder) {
        const Track& tr = dispFrame.tracks[idx];
        if (!tr.onCourt && !tr.replayEstimated) continue;
        const glm::vec2 clampedM(std::clamp(tr.courtM.x, 0.f, spec.length),
                                 std::clamp(tr.courtM.y, 0.f, spec.width));
        const glm::vec2 c = minimap.courtToScreen(g, clampedM);
        if (!containsCourtMarkerCpu(g.courtRect, c)) continue;
        drawTeamLogoBadgeCpu(canvas, c, logoRadius, tr.team, branding, logoA, logoB);
        if (tr.selectionId() == selA) cv::circle(canvas, toPt(c), ringR, bgr(p.text), 2, cv::LINE_AA);
        else if (tr.selectionId() == selB) cv::circle(canvas, toPt(c), ringR, bgr(p.warn), 2, cv::LINE_AA);
        if (!tr.jerseyNumber.empty()) {
            const float txtW   = textWidthCpu(tr.jerseyNumber, 0.42, 1);
            const float rightX = c.x + logoRadius + 3.f;
            const float leftX  = c.x - logoRadius - txtW - 4.f;
            bool preferRight = (rightX + txtW <= g.courtRect.getRight() - 2.f);
            float lx = preferRight ? rightX : leftX;
            float ly = c.y + 4.f;
            if (cardBall.visible && cardBall.source == BallSource::CarrierHold && cardBall.hasCarrier) {
                const float pipPad = ui::MinimapView::kCarrierPipRadius + kCardCarrierPipCasePad + 2.f;
                const ofRectangle pipBox(cardBall.pipScreenPos.x - pipPad, cardBall.pipScreenPos.y - pipPad,
                                         2.f * pipPad, 2.f * pipPad);
                const ofRectangle rightBox(rightX - 1.f, c.y - 8.f, txtW + 2.f, 14.f);
                const ofRectangle leftBox(leftX - 1.f, c.y - 8.f, txtW + 2.f, 14.f);
                if (preferRight && ui::rectsOverlap(rightBox, pipBox) &&
                    leftX >= g.courtRect.getLeft() + 2.f && !ui::rectsOverlap(leftBox, pipBox)) {
                    lx = leftX;
                } else if (!preferRight && ui::rectsOverlap(leftBox, pipBox) &&
                           rightX + txtW <= g.courtRect.getRight() - 2.f && !ui::rectsOverlap(rightBox, pipBox)) {
                    lx = rightX;
                }
                const ofRectangle chosenBox(lx - 1.f, c.y - 8.f, txtW + 2.f, 14.f);
                if (ui::rectsOverlap(chosenBox, pipBox)) {
                    lx = std::clamp(c.x - txtW * 0.5f, g.courtRect.getLeft() + 2.f,
                                    std::max(g.courtRect.getLeft() + 2.f, g.courtRect.getRight() - txtW - 2.f));
                    const float aboveY = c.y - logoRadius - ui::MinimapView::kCarrierHaloPad - 3.f;
                    const float belowY = c.y + logoRadius + ui::MinimapView::kCarrierHaloPad + 11.f;
                    ly = (aboveY - 10.f >= g.courtRect.getTop()) ? aboveY : belowY;
                }
            }
            blendRect(canvas, ofRectangle(lx - 2.f, ly - 10.f, txtW + 4.f, 13.f), p.ink, 0.62f);
            putTextLeft(canvas, tr.jerseyNumber, lx, ly, 0.42, p.text, 1);
        }
    }
    if (cardBall.visible) {
        if (cardBall.source == BallSource::CarrierHold) {
            const float pipR = ui::MinimapView::kCarrierPipRadius;
            if (cardBall.hasCarrier) {
                if (containsCourtMarkerCpu(g.courtRect, cardBall.pipScreenPos)) {
                    blendCircleCpu(canvas, cardBall.pipScreenPos, pipR + kCardCarrierPipCasePad,
                                   p.ink, cv::FILLED, 0.94f);
                    blendCircleCpu(canvas, cardBall.pipScreenPos, pipR, p.ball, cv::FILLED, 1.f);
                    blendCircleCpu(canvas, cardBall.pipScreenPos, pipR, p.warn, 1, 0.78f);
                }
            } else {
                blendCircleCpu(canvas, cardBall.screenPos, kCardBallRadius + kCardCarrierAuraPad,
                               p.warn, cv::FILLED, kCardCarrierAuraAlpha);
                blendCircleCpu(canvas, cardBall.screenPos, kCardBallRadius + ui::MinimapView::kCarrierHaloPad,
                               p.warn, 2, kCardCarrierHaloAlpha);
                blendCircleCpu(canvas, cardBall.screenPos, pipR + kCardCarrierPipCasePad,
                               p.ink, cv::FILLED, 0.90f);
                blendCircleCpu(canvas, cardBall.screenPos, pipR, p.ball, cv::FILLED, 0.92f);
            }
        } else if (cardBall.source == BallSource::Interpolated) {
            blendCircleCpu(canvas, cardBall.screenPos, kCardBallRadius + kCardBallInterpRingPad,
                           p.ball, 1, kCardBallInterpRingA);
            blendCircleCpu(canvas, cardBall.screenPos, kCardBallRadius + 1.2f,
                           p.ink, cv::FILLED, 0.72f);
            drawBallSpriteCpu(canvas, cardBall.screenPos, kCardBallRadius, p, kCardBallInterpAlpha);
        } else {
            blendCircleCpu(canvas, cardBall.screenPos, kCardBallRadius + 1.5f, p.ink, cv::FILLED, 1.f);
            drawBallSpriteCpu(canvas, cardBall.screenPos, kCardBallRadius, p, 1.f);
        }
    }

    blendRect(canvas, L.metrics, p.panel, 1.f);
    cv::line(canvas, cv::Point(static_cast<int>(L.metrics.x), static_cast<int>(L.metrics.y)),
             cv::Point(static_cast<int>(L.metrics.getRight()), static_cast<int>(L.metrics.y)), bgr(p.rule), 1);
    blendRect(canvas, ofRectangle(L.metrics.x, L.metrics.y + 1.f, L.metrics.width, 1.f), p.specular, 0.05f);

    const float mx0 = L.metrics.x + L.insetX;
    const float hdrH = ui::ControlDeck::kTabBarH;
    const float hdrCy = L.metrics.y + hdrH * 0.5f;
    const char* paneTitle = d.matchupMode ? "MATCHUP SEPARATION" : "TEAM GEOMETRY & SPACING";
    putTextLeft(canvas, paneTitle, mx0, hdrCy + 4.f, 0.38, p.text, 1);

    const std::string codeA = ui::teamCode(Team::A, branding);
    const std::string codeB = ui::teamCode(Team::B, branding);
    const float wCodeB = textWidthCpu(codeB, 0.36, 1);
    const float wCodeA = textWidthCpu(codeA, 0.36, 1);
    float legR = L.valueRightX;
    putTextRight(canvas, codeB, legR, hdrCy + 4.f, 0.36, d.activeIsA ? p.muted : p.text, 1);
    legR -= wCodeB + 8.f;
    cv::circle(canvas, toPt({legR, hdrCy}), 3, bgr(ui::teamColor(Team::B, branding)), cv::FILLED, cv::LINE_AA);
    legR -= 14.f;
    putTextRight(canvas, codeA, legR, hdrCy + 4.f, 0.36, d.activeIsA ? p.text : p.muted, 1);
    legR -= wCodeA + 8.f;
    cv::circle(canvas, toPt({legR, hdrCy}), 3, bgr(ui::teamColor(Team::A, branding)), cv::FILLED, cv::LINE_AA);

    cv::line(canvas, cv::Point(static_cast<int>(mx0), static_cast<int>(L.metrics.y + hdrH)),
             cv::Point(static_cast<int>(L.valueRightX), static_cast<int>(L.metrics.y + hdrH)),
             bgr(p.rule), 1);

    if (d.matchupMode) {
        const ofRectangle mb  = ui::ControlDeck::bodyRect(L);
        const float       hCy = mb.y + 15.f;
        putTextLeft(canvas, "MATCHUP", mx0, hCy + 4.f, 0.38, p.muted, 1);
        const std::string pairTitle = (pairwise.labelA.empty() ? "P1" : pairwise.labelA) + " vs " +
                                      (pairwise.labelB.empty() ? "P2" : pairwise.labelB);
        putTextLeft(canvas, pairTitle, mx0 + 74.f, hCy + 4.f, 0.44, p.text, 1);
        const std::string stats = "MED " + asciiFmtMeters(pairwise.medianMeasuredM) + "m | MIN " +
                                  asciiFmtMeters(pairwise.minMeasuredM) + "m";
        putTextRight(canvas, stats, L.valueRightX, hCy + 4.f, 0.38, p.text, 1);
        cv::line(canvas, cv::Point(static_cast<int>(mx0), static_cast<int>(mb.y + 30.f)),
                 cv::Point(static_cast<int>(L.valueRightX), static_cast<int>(mb.y + 30.f)), bgr(p.rule), 1);

        const ofRectangle pr = ui::MatchupPanel::plotRect(L);
        blendRect(canvas, pr, p.ink, 0.50f);
        cv::line(canvas, toPt({pr.x, pr.y}), toPt({pr.x, pr.getBottom()}), bgr(p.ruleStrong), 1);
        cv::line(canvas, toPt({pr.x, pr.getBottom()}), toPt({pr.getRight(), pr.getBottom()}), bgr(p.ruleStrong), 1);

        float maxY = 6.0f;
        for (const PairwiseSample& s : pairwise.samples) {
            if (s.valid && std::isfinite(s.distM)) maxY = std::max(maxY, std::ceil(s.distM + 0.5f));
        }
        maxY = std::min(maxY, 18.f);

        auto xF = [&](int f) -> float {
            if (pairwise.endFrame <= pairwise.startFrame) return pr.x;
            return pr.x + pr.width * ofClamp(static_cast<float>(f - pairwise.startFrame) /
                                             static_cast<float>(pairwise.endFrame - pairwise.startFrame), 0.f, 1.f);
        };
        auto yD = [&](float dist) -> float {
            return pr.getBottom() - pr.height * ofClamp(dist / std::max(1.f, maxY), 0.f, 1.f);
        };

        for (float v : {0.f, maxY * 0.5f, maxY}) {
            putTextRight(canvas, asciiFmtArea(v) + "m", pr.x - 5.f, yD(v) + 4.f, 0.34, p.muted, 1);
        }

        const float ys = yD(1.1f), yo = yD(3.5f);
        drawClippedLine(canvas, {pr.x, ys}, {pr.getRight(), ys}, pr, p.warn, 1, 0.35f);
        putTextRight(canvas, "1.1m SCREEN", pr.getRight() - 4.f, ys - 3.f, 0.34, p.warn, 1);
        drawClippedLine(canvas, {pr.x, yo}, {pr.getRight(), yo}, pr, p.calibOk, 1, 0.35f);
        putTextRight(canvas, "3.5m OPEN", pr.getRight() - 4.f, yo - 3.f, 0.34, p.calibOk, 1);

        for (std::size_t k = 1; k < pairwise.samples.size(); ++k) {
            const auto& s0 = pairwise.samples[k - 1];
            const auto& s1 = pairwise.samples[k];
            if (!s0.valid || !s1.valid || s1.frameIndex - s0.frameIndex > 4) continue;
            const glm::vec2 p0(xF(s0.frameIndex), yD(s0.distM));
            const glm::vec2 p1(xF(s1.frameIndex), yD(s1.distM));
            if (!s0.estimated && !s1.estimated) {
                drawClippedLine(canvas, p0, p1, pr, p.text, 2, 0.95f);
            } else {
                drawDashedLineCpu(canvas, p0, p1, 4.f, 3.f, pr, p.muted, 1, 0.90f);
            }
        }

        for (const TacticalEvent& ev : pairwise.events) {
            if (ev.frameIndex < pairwise.startFrame || ev.frameIndex > pairwise.endFrame) continue;
            const std::size_t idx = static_cast<std::size_t>(ev.frameIndex - pairwise.startFrame);
            if (idx >= pairwise.samples.size() || !pairwise.samples[idx].valid) continue;
            const cv::Point pt = toPt({xF(ev.frameIndex), yD(pairwise.samples[idx].distM)});
            ofColor ec = p.warn;
            if (ev.kind == TacticalEventKind::PaintEntry) ec = p.teamA;
            else if (ev.kind == TacticalEventKind::OpenLook) ec = p.calibOk;
            cv::circle(canvas, pt, 5, bgr(p.ink), cv::FILLED, cv::LINE_AA);
            cv::circle(canvas, pt, 4, bgr(ec), cv::FILLED, cv::LINE_AA);
        }

        float curDist = -1.f;
        bool  curEst  = false;
        if (frameIdx >= pairwise.startFrame && frameIdx <= pairwise.endFrame) {
            const float px = xF(frameIdx);
            drawClippedLine(canvas, {px, pr.y}, {px, pr.getBottom()}, pr, p.text, 1, 0.80f);
            const std::size_t idx = static_cast<std::size_t>(frameIdx - pairwise.startFrame);
            if (idx < pairwise.samples.size() && pairwise.samples[idx].valid) {
                curDist = pairwise.samples[idx].distM;
                curEst  = pairwise.samples[idx].estimated;
                cv::circle(canvas, toPt({px, yD(curDist)}), 5, bgr(p.ink), cv::FILLED, cv::LINE_AA);
                cv::circle(canvas, toPt({px, yD(curDist)}), 4, bgr(curEst ? p.muted : p.text), cv::FILLED, cv::LINE_AA);
            }
        }

        const float fTop = mb.getBottom() - 34.f;
        cv::line(canvas, cv::Point(static_cast<int>(mx0), static_cast<int>(fTop)),
                 cv::Point(static_cast<int>(L.valueRightX), static_cast<int>(fTop)), bgr(p.rule), 1);
        const std::string footL = "MEAS " + std::to_string(pairwise.measuredFrames) + "f | EST " +
                                  std::to_string(pairwise.estimatedFrames) + "f | SHOT";
        putTextLeft(canvas, footL, mx0, fTop + 21.f, 0.36, p.muted, 1);
        const std::string footR = (curDist >= 0.f)
                                      ? ("NOW " + asciiFmtMeters(curDist) + "m" + (curEst ? " EST" : ""))
                                      : "--";
        putTextRight(canvas, footR, L.valueRightX, fTop + 21.f, 0.38, curEst ? p.muted : p.text, 1);
    } else {
        ui::SidePanelState sp;
        ui::SidePanel::build(sp, metricsA, metricsB, d.activeIsA,
                             overrides.empty() ? nullptr : &baseMetricsA,
                             overrides.empty() ? nullptr : &baseMetricsB);
        const ofColor colA = ui::teamColor(Team::A, branding);
        const ofColor colB = ui::teamColor(Team::B, branding);
        for (int i = 0; i < ui::SidePanel::kRowCount; ++i) {
            const ui::MetricRow& r  = sp.rows[static_cast<std::size_t>(i)];
            const ofRectangle    rr = ui::SidePanel::tabbedRowRect(L, i);
            const ofRectangle    tr(ui::SidePanel::nameX(L), rr.y + 27.f,
                                    std::max(1.f, ui::SidePanel::valueRightX(L) - ui::SidePanel::nameX(L)), 7.f);
            const float mul = r.rowValid ? 1.f : 0.40f;
            putTextLeft(canvas, r.name, ui::SidePanel::nameX(L), rr.y + 19.f, 0.40, p.muted, 1);

            const std::string unitAscii = (i == 2) ? "m2" : "m";
            const std::string valAscii  = !r.rowValid ? "--" : r.value;
            const float unitX = L.valueRightX - 22.f;
            putTextLeft(canvas, unitAscii, unitX + 4.f, rr.y + 21.f, 0.36, p.muted, 1);
            putTextRight(canvas, valAscii, unitX, rr.y + 21.f, 0.66, r.rowValid ? p.text : p.muted, 2);

            if (r.hasBaseline && !r.deltaText.empty() && r.rowValid) {
                int bl = 0;
                const cv::Size vsz = cv::getTextSize(valAscii, kFont, 0.66, 2, &bl);
                putTextRight(canvas, r.deltaText, unitX - static_cast<float>(vsz.width) - 10.f,
                             rr.y + 21.f, 0.42, p.warn, 1);
            }

            blendRect(canvas, tr, p.track, mul);
            for (float q : {0.25f, 0.50f, 0.75f}) {
                blendRect(canvas, ofRectangle(tr.x + tr.width * q, tr.y + 1.f, 1.f, tr.height - 1.f),
                          p.ruleStrong, 0.40f * mul);
            }
            if (!r.rowValid) continue;
            if (r.validA && r.validB) {
                const float wA = tr.width * r.normA;
                const float wB = tr.width * r.normB;
                const float aAlpha = d.activeIsA ? 0.90f : 0.52f;
                const float bAlpha = d.activeIsA ? 0.52f : 0.90f;
                blendRect(canvas, ofRectangle(tr.x, tr.y, wA, 3.f), colA, aAlpha);
                if (d.activeIsA && wA >= 4.f) {
                    blendRect(canvas, ofRectangle(tr.x + wA - 2.f, tr.y, 2.f, 3.f), p.text, 0.75f);
                }
                blendRect(canvas, ofRectangle(tr.x, tr.y + 4.f, wB, 3.f), colB, bAlpha);
                if (!d.activeIsA && wB >= 4.f) {
                    blendRect(canvas, ofRectangle(tr.x + wB - 2.f, tr.y + 4.f, 2.f, 3.f), p.text, 0.75f);
                }
                blendRect(canvas, ofRectangle(tr.x, tr.y + 3.f, tr.width, 1.f), p.ink, 0.90f);
                if (r.hasBaseline) {
                    blendRect(canvas, ofRectangle(tr.x + tr.width * r.baseNormA, tr.y - 1.f, 2.f, 4.f), p.text, 0.9f);
                    blendRect(canvas, ofRectangle(tr.x + tr.width * r.baseNormB, tr.y + 4.f, 2.f, 4.f), p.text, 0.9f);
                }
            } else {
                const ofColor c    = r.validA ? colA : colB;
                const float   norm = r.validA ? r.normA : r.normB;
                const float   w    = tr.width * norm;
                blendRect(canvas, ofRectangle(tr.x, tr.y, w, tr.height), c, 0.90f);
                if (w >= 4.f) {
                    blendRect(canvas, ofRectangle(tr.x + w - 2.f, tr.y, 2.f, tr.height), p.text, 0.75f);
                }
            }
        }
    }

    blendRect(canvas, L.timeline, p.panel, 1.f);
    cv::line(canvas, cv::Point(0, static_cast<int>(L.timeline.y)),
             cv::Point(kCardW, static_cast<int>(L.timeline.y)), bgr(p.rule), 1);
    blendRect(canvas, ofRectangle(L.timeline.x, L.timeline.y + 1.f, L.timeline.width, 1.f), p.specular, 0.05f);
    const ofRectangle strip = ui::timelineStripRect(L);
    const float tCy = strip.y + strip.height * 0.5f;
    drawStudioBoxCpu(canvas, ofRectangle(L.contentLeft - 4.f, tCy - 12.f, 84.f, 24.f), p.ink, 1.f, p.rule, 1.f);
    for (int k = 0; k < 2; ++k) {
        const float x0 = L.contentLeft + 6.f + static_cast<float>(k) * 8.f;
        std::vector<cv::Point> tri = {toPt({x0 + 7.f, tCy - 5.f}), toPt({x0 + 7.f, tCy + 5.f}), toPt({x0, tCy})};
        cv::fillPoly(canvas, std::vector<std::vector<cv::Point>>{tri}, bgr(p.muted), cv::LINE_AA);
    }
    std::vector<cv::Point> playTri = {toPt({L.contentLeft + 34.f, tCy - 5.f}),
                                      toPt({L.contentLeft + 34.f, tCy + 5.f}),
                                      toPt({L.contentLeft + 44.f, tCy})};
    cv::fillPoly(canvas, std::vector<std::vector<cv::Point>>{playTri}, bgr(p.text), cv::LINE_AA);
    for (int k = 0; k < 2; ++k) {
        const float x0 = L.contentLeft + 56.f + static_cast<float>(k) * 8.f;
        std::vector<cv::Point> tri = {toPt({x0, tCy - 5.f}), toPt({x0, tCy + 5.f}), toPt({x0 + 7.f, tCy})};
        cv::fillPoly(canvas, std::vector<std::vector<cv::Point>>{tri}, bgr(p.muted), cv::LINE_AA);
    }

    blendRect(canvas, strip, p.ink, 1.f);
    double v0 = 0.0;
    double v1 = std::max(1e-3, durSec);
    if (durSec > 180.0) {
        const double win = std::min(durSec, 180.0);
        v0 = std::clamp(timeSec - win * 0.5, 0.0, std::max(0.0, durSec - win));
        v1 = v0 + win;
    }
    const double span = std::max(1e-3, v1 - v0);
    float lastLabelRight = strip.x - 4.f;
    for (const TacticalSegment& seg : segments) {
        if (seg.endSec <= v0 || seg.startSec >= v1) continue;
        const float x0   = strip.x + strip.width * static_cast<float>(std::clamp((seg.startSec - v0) / span, 0.0, 1.0));
        const float x1   = strip.x + strip.width * static_cast<float>(std::clamp((seg.endSec - v0) / span, 0.0, 1.0));
        const float segW = x1 - x0;
        const bool  cur  = (seg.index == activeSeg);

        ofColor sc    = p.ruleStrong;
        float   alpha = cur ? 0.78f : 0.32f;
        if (seg.kind == SegmentKind::DeadBall) {
            sc    = p.rule;
            alpha = cur ? 0.55f : 0.28f;
        } else {
            if (seg.offenseTeam != Team::Unknown) {
                sc = ui::teamColor(seg.offenseTeam, branding);
            }
            if (seg.kind == SegmentKind::FreeThrow) {
                alpha = cur ? 0.55f : 0.20f;
            }
        }
        const ofRectangle segR(x0 + 0.5f, strip.y + 1.f,
                               std::max(1.5f, segW - 1.5f), std::max(1.f, strip.height - 2.f));
        blendRect(canvas, segR, sc, alpha);
        if (cur && segR.width >= 4.f) {
            blendRect(canvas, ofRectangle(segR.x + 1.f, segR.y, segR.width - 2.f, 1.f), p.specular, 0.35f);
            blendRect(canvas, ofRectangle(segR.x + 1.f, segR.getBottom() - 2.f, segR.width - 2.f, 2.f), sc, 0.98f);
        }

        if (segW >= 24.f) {
            std::string sl;
            const float maxLblW = segW - 4.f;
            if (seg.kind == SegmentKind::DeadBall) {
                if (segW >= 34.f && textWidthCpu("DEAD", 0.36) <= maxLblW) {
                    sl = "DEAD";
                }
            } else if (seg.kind == SegmentKind::FreeThrow) {
                const std::string wide = segmentCodeCpu(seg) + " FT";
                if (segW >= 60.f && textWidthCpu(wide, 0.36) <= maxLblW) {
                    sl = wide;
                } else if (textWidthCpu("FT", 0.36) <= maxLblW) {
                    sl = "FT";
                }
            } else if (segW >= 28.f) {
                const std::string baseCode = segmentCodeCpu(seg);
                const std::string contCode =
                    (seg.continuedFromPrev && seg.kind == SegmentKind::Possession) ? (baseCode + "+") : baseCode;
                const char*       tag     = segmentKindTagCpu(seg.kind);
                const std::string teamStr = (seg.offenseTeam != Team::Unknown)
                                                ? std::string(ui::teamCode(seg.offenseTeam, branding))
                                                : std::string();
                sl = (textWidthCpu(contCode, 0.36) <= maxLblW) ? contCode : baseCode;
                if (segW >= 76.f) {
                    if (tag[0] != '\0') {
                        const std::string full =
                            teamStr.empty() ? (baseCode + " " + tag) : (baseCode + " " + teamStr + " " + tag);
                        const std::string mid = baseCode + " " + tag;
                        if (textWidthCpu(full, 0.36) <= maxLblW) sl = full;
                        else if (textWidthCpu(mid, 0.36) <= maxLblW) sl = mid;
                        else if (!teamStr.empty() && textWidthCpu(baseCode + " " + teamStr, 0.36) <= maxLblW) {
                            sl = baseCode + " " + teamStr;
                        }
                    } else if (!teamStr.empty()) {
                        const std::string withTeam = contCode + " " + teamStr;
                        if (textWidthCpu(withTeam, 0.36) <= maxLblW) sl = withTeam;
                    }
                } else if (tag[0] != '\0') {
                    const std::string withTag = baseCode + " " + tag;
                    if (textWidthCpu(withTag, 0.36) <= maxLblW) sl = withTag;
                }
                if (textWidthCpu(sl, 0.36) > maxLblW) {
                    sl.clear();
                }
            }

            if (!sl.empty()) {
                const float lw = textWidthCpu(sl, 0.36);
                const float lx = (x0 + x1) * 0.5f;
                if (lx - lw * 0.5f >= lastLabelRight + 6.f &&
                    lx - lw * 0.5f >= strip.x &&
                    lx + lw * 0.5f <= strip.getRight()) {
                    putTextCenter(canvas, sl, lx, strip.getBottom() + 18.f, 0.36, cur ? p.text : p.muted, 1);
                    lastLabelRight = lx + lw * 0.5f;
                }
            }
        }
    }
    cv::rectangle(canvas, toPt({strip.x, strip.y}), toPt({strip.getRight(), strip.getBottom()}), bgr(p.rule), 1);

    const float phx = strip.x + strip.width * static_cast<float>(std::clamp((timeSec - v0) / span, 0.0, 1.0));
    cv::line(canvas, toPt({phx, strip.y - 4.f}), toPt({phx, strip.getBottom() + 4.f}), bgr(p.text), 2);
    std::vector<cv::Point> phTri = {toPt({phx - 4.f, strip.y - 4.f}), toPt({phx + 4.f, strip.y - 4.f}), toPt({phx, strip.y + 3.f})};
    cv::fillPoly(canvas, std::vector<std::vector<cv::Point>>{phTri}, bgr(p.text), cv::LINE_AA);

    const std::string rightCnt = std::string(ui::teamCode(Team::A, branding)) + " " + std::to_string(cntA) +
                                 "  |  " + ui::teamCode(Team::B, branding) + " " + std::to_string(cntB);
    const float rcW = textWidthCpu(rightCnt, 0.42, 1) + 20.f;
    const ofRectangle rcR(L.valueRightX - rcW, tCy - 12.f, rcW, 24.f);
    drawStudioBoxCpu(canvas, rcR, p.ink, 1.f, p.rule, 1.f);
    putTextCenter(canvas, rightCnt, rcR.x + rcR.width * 0.5f, tCy, 0.42, p.text, 1);

    return canvas;
}

} // namespace bv
