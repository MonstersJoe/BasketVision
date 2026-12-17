#include "MatchupPanel.h"

#include "ControlDeck.h"
#include "DrawUtil.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace bv {
namespace ui {
namespace {

constexpr float kHeaderH     = 30.f;
constexpr float kFooterH     = 34.f;
constexpr float kYAxisMargin = 28.f;
constexpr float kPlotTopPad  = 8.f;
constexpr float kPlotBotPad  = 8.f;

std::string signedMeters(float delta) {
    if (!std::isfinite(delta)) return std::string(kEmDash);
    char buf[32] = {0};
    std::snprintf(buf, sizeof(buf), "%+.1fm", static_cast<double>(delta));
    return std::string(buf);
}

std::string fitLabelWidth(const ofTrueTypeFont& f, const std::string& s, float maxW) {
    return utf8FitWidth(f, s, maxW);
}

struct MatchupCurveCache {
    const PairwiseSeries* seriesPtr    = nullptr;
    int                   playerAId    = -1;
    int                   playerBId    = -1;
    int                   startFrame   = 0;
    int                   endFrame     = 0;
    std::size_t           sampleCount  = 0u;
    int                   measuredCnt  = 0;
    int                   estimatedCnt = 0;
    float                 maxMeasM     = -1.f;
    float                 sx           = 0.f;
    ofRectangle           plotR{};
    float                 maxY         = 6.f;
    ofMesh                areaMesh{};
    ofMesh                solidMesh{};
    ofMesh                dashedMesh{};
    bool                  valid        = false;
};

} // namespace

ofRectangle MatchupPanel::plotRect(const Layout& L) {
    const ofRectangle body = ControlDeck::bodyRect(L);
    const float left   = body.x + L.insetX + kYAxisMargin * L.sx;
    const float right  = L.valueRightX;
    const float top    = body.y + (kHeaderH + kPlotTopPad) * L.sy;
    const float bottom = body.getBottom() - (kFooterH + kPlotBotPad) * L.sy;
    return ofRectangle(left, top, std::max(1.f, right - left), std::max(1.f, bottom - top));
}

int MatchupPanel::frameAtX(const Layout& L, float mouseX, int startFrame, int endFrame) {
    if (endFrame <= startFrame) return startFrame;
    const ofRectangle pr = plotRect(L);
    const float norm = ofClamp((mouseX - pr.x) / std::max(1.f, pr.width), 0.f, 1.f);
    return startFrame + static_cast<int>(std::lround(norm * static_cast<float>(endFrame - startFrame)));
}

void MatchupPanel::draw(const Layout& L, const MatchupViewData& data) {
    const Palette&    p = pal();
    const ofRectangle m = ControlDeck::bodyRect(L);
    const float x0 = m.x + L.insetX;
    const float headerBottom = m.y + kHeaderH * L.sy;
    const float footerTop    = m.getBottom() - kFooterH * L.sy;

    const float hCy = m.y + kHeaderH * 0.5f * L.sy;
    textTracked(fonts().section11, "MATCHUP", x0, baselineForCenter(fonts().section11, "MATCHUP", hCy),
                type::kSection * kSectionTracking * L.sx, p.muted);
    const float titleW = textWidth(fonts().section11, "MATCHUP") +
                         type::kSection * kSectionTracking * 7.f * L.sx;

    const PairwiseSeries* ser = data.series;
    const bool hasPair = (ser != nullptr && ser->playerAId >= 0 && ser->playerBId >= 0);

    if (hasPair) {
        const std::string medStr = fmtMeters(ser->medianMeasuredM);
        const std::string minStr = fmtMeters(ser->minMeasuredM);
        const std::string stats = "MED " + medStr + (medStr == kEmDash ? "" : "m") +
                                  " " + std::string(kMiddle) + " MIN " +
                                  minStr + (minStr == kEmDash ? "" : "m");
        const float statsW = textWidth(fonts().mono12, stats);
        textRight(fonts().mono12, stats, L.valueRightX,
                  baselineForCenter(fonts().mono12, stats, hCy),
                  ser->measuredFrames > 0 ? p.text : p.muted);

        const std::string rawA = !data.playerALabel.empty()
                                     ? data.playerALabel
                                     : (ser->labelA.empty() ? "P1" : ser->labelA);
        const std::string rawB = !data.playerBLabel.empty()
                                     ? data.playerBLabel
                                     : (ser->labelB.empty() ? "P2" : ser->labelB);
        const std::string fullPair = rawA + " vs " + rawB;
        const float pairX  = x0 + titleW + 10.f * L.sx;
        const float availW = std::max(24.f, (L.valueRightX - statsW - 10.f * L.sx) - pairX);

        if (textWidth(fonts().button13, fullPair) <= availW) {
            textLeft(fonts().button13, fullPair, pairX,
                     baselineForCenter(fonts().button13, fullPair, hCy), p.text);
        } else if (textWidth(fonts().name12, fullPair) <= availW) {
            textLeft(fonts().name12, fullPair, pairX,
                     baselineForCenter(fonts().name12, fullPair, hCy), p.text);
        } else {
            const float vsW        = textWidth(fonts().name12, " vs ");
            const float pairBudget = std::max(20.f, availW - vsW);
            const float wA         = textWidth(fonts().name12, rawA);
            const float wB         = textWidth(fonts().name12, rawB);
            float maxA = pairBudget * 0.5f;
            float maxB = pairBudget * 0.5f;
            if (wA <= maxA) {
                maxA = wA;
                maxB = std::max(12.f, pairBudget - maxA);
            } else if (wB <= maxB) {
                maxB = wB;
                maxA = std::max(12.f, pairBudget - maxB);
            }
            const std::string dispA = fitLabelWidth(fonts().name12, rawA, maxA);
            const std::string dispB = fitLabelWidth(fonts().name12, rawB, maxB);
            const std::string shown = fitLabelWidth(fonts().name12, dispA + " vs " + dispB, availW);
            if (!shown.empty()) {
                textLeft(fonts().name12, shown, pairX,
                         baselineForCenter(fonts().name12, shown, hCy), p.text);
            }
        }
    } else {
        const std::string hint = "Select 2 players (Click + Shift-Click)";
        textLeft(fonts().name12, hint, x0 + titleW + 10.f * L.sx,
                 baselineForCenter(fonts().name12, hint, hCy), p.muted);
    }
    draw::hairlineH(x0, L.valueRightX, headerBottom, p.rule);

    const ofRectangle pr = plotRect(L);
    const float sc = std::min(L.sx, L.sy);

    thread_local MatchupCurveCache cache;
    float maxY = 6.0f;
    if (hasPair && !ser->samples.empty()) {
        const bool hit = cache.valid &&
                         cache.seriesPtr == ser &&
                         cache.playerAId == ser->playerAId &&
                         cache.playerBId == ser->playerBId &&
                         cache.startFrame == ser->startFrame &&
                         cache.endFrame == ser->endFrame &&
                         cache.sampleCount == ser->samples.size() &&
                         cache.measuredCnt == ser->measuredFrames &&
                         cache.estimatedCnt == ser->estimatedFrames &&
                         cache.maxMeasM == ser->maxMeasuredM &&
                         cache.sx == L.sx &&
                         cache.plotR.x == pr.x && cache.plotR.y == pr.y &&
                         cache.plotR.width == pr.width && cache.plotR.height == pr.height;
        if (!hit) {
            if (ser->maxMeasuredM > 0.f) maxY = std::max(maxY, std::ceil(ser->maxMeasuredM + 0.5f));
            for (const PairwiseSample& s : ser->samples) {
                if (s.valid && std::isfinite(s.distM)) {
                    maxY = std::max(maxY, std::ceil(s.distM + 0.5f));
                }
            }
            maxY = std::min(maxY, 18.f);

            auto xForF = [&](int fIdx) -> float {
                if (ser->endFrame <= ser->startFrame) return pr.x;
                const float u = static_cast<float>(fIdx - ser->startFrame) /
                                static_cast<float>(ser->endFrame - ser->startFrame);
                return pr.x + ofClamp(u, 0.f, 1.f) * pr.width;
            };
            auto yForD = [&](float dM) -> float {
                const float u = ofClamp(dM / std::max(1.f, maxY), 0.f, 1.f);
                return pr.getBottom() - u * pr.height;
            };

            cache.areaMesh.clear();
            cache.areaMesh.setMode(OF_PRIMITIVE_TRIANGLES);
            cache.solidMesh.clear();
            cache.solidMesh.setMode(OF_PRIMITIVE_LINES);
            cache.dashedMesh.clear();
            cache.dashedMesh.setMode(OF_PRIMITIVE_LINES);

            const auto& samples = ser->samples;
            const float baseY = pr.getBottom();
            const ofFloatColor areaTopCol(withAlpha(p.accentUi, 0.16f));
            const ofFloatColor areaBotCol(withAlpha(p.accentUi, 0.01f));
            const ofFloatColor estCol(withAlpha(p.muted, 0.85f));

            for (std::size_t i = 1; i < samples.size(); ++i) {
                const PairwiseSample& s0 = samples[i - 1];
                const PairwiseSample& s1 = samples[i];
                if (!s0.valid || !s1.valid || s1.frameIndex - s0.frameIndex > 4) continue;
                const glm::vec2 p0(xForF(s0.frameIndex), yForD(s0.distM));
                const glm::vec2 p1(xForF(s1.frameIndex), yForD(s1.distM));
                if (!s0.estimated && !s1.estimated) {
                    cache.areaMesh.addVertex(glm::vec3(p0.x, baseY, 0.f)); cache.areaMesh.addColor(areaBotCol);
                    cache.areaMesh.addVertex(glm::vec3(p0.x, p0.y, 0.f));  cache.areaMesh.addColor(areaTopCol);
                    cache.areaMesh.addVertex(glm::vec3(p1.x, p1.y, 0.f));  cache.areaMesh.addColor(areaTopCol);
                    cache.areaMesh.addVertex(glm::vec3(p0.x, baseY, 0.f)); cache.areaMesh.addColor(areaBotCol);
                    cache.areaMesh.addVertex(glm::vec3(p1.x, p1.y, 0.f));  cache.areaMesh.addColor(areaTopCol);
                    cache.areaMesh.addVertex(glm::vec3(p1.x, baseY, 0.f)); cache.areaMesh.addColor(areaBotCol);

                    cache.solidMesh.addVertex(glm::vec3(p0.x, p0.y, 0.f));
                    cache.solidMesh.addVertex(glm::vec3(p1.x, p1.y, 0.f));
                } else {
                    draw::appendDashedLine(cache.dashedMesh, p0, p1, 4.f * L.sx, 3.f * L.sx, pr, estCol);
                }
            }

            cache.seriesPtr    = ser;
            cache.playerAId    = ser->playerAId;
            cache.playerBId    = ser->playerBId;
            cache.startFrame   = ser->startFrame;
            cache.endFrame     = ser->endFrame;
            cache.sampleCount  = ser->samples.size();
            cache.measuredCnt  = ser->measuredFrames;
            cache.estimatedCnt = ser->estimatedFrames;
            cache.maxMeasM     = ser->maxMeasuredM;
            cache.sx           = L.sx;
            cache.plotR        = pr;
            cache.maxY         = maxY;
            cache.valid        = true;
        } else {
            maxY = cache.maxY;
        }
    }

    auto xForFrame = [&](int fIdx) -> float {
        if (!hasPair || ser->endFrame <= ser->startFrame) return pr.x;
        const float u = static_cast<float>(fIdx - ser->startFrame) /
                        static_cast<float>(ser->endFrame - ser->startFrame);
        return pr.x + ofClamp(u, 0.f, 1.f) * pr.width;
    };
    auto yForDist = [&](float dM) -> float {
        const float u = ofClamp(dM / std::max(1.f, maxY), 0.f, 1.f);
        return pr.getBottom() - u * pr.height;
    };

    draw::roundedRect(pr, 3.f * sc, p.ink, p.rule, 1.f);
    {
        thread_local ofMesh bgBandsMesh;
        bgBandsMesh.clear();
        bgBandsMesh.setMode(OF_PRIMITIVE_TRIANGLES);
        if (data.screenCloseM > 0.f && data.screenCloseM < maxY) {
            const float ys = yForDist(data.screenCloseM);
            draw::appendQuad(bgBandsMesh, pr.x + 1.f, ys, std::max(0.f, pr.width - 2.f),
                             std::max(0.f, pr.getBottom() - ys - 1.f),
                             ofFloatColor(withAlpha(p.warn, 0.065f)));
        }
        if (data.openLookM > 0.f && data.openLookM < maxY) {
            const float yo = yForDist(data.openLookM);
            draw::appendQuad(bgBandsMesh, pr.x + 1.f, pr.y + 1.f, std::max(0.f, pr.width - 2.f),
                             std::max(0.f, yo - pr.y - 1.f),
                             ofFloatColor(withAlpha(p.calibOk, 0.055f)));
        }
        const float yMid = std::round(yForDist(maxY * 0.5f));
        draw::appendQuad(bgBandsMesh, pr.x + 1.f, yMid, std::max(0.f, pr.width - 2.f), 1.f,
                         ofFloatColor(withAlpha(p.rule, 0.55f)));
        for (int q = 1; q <= 3; ++q) {
            const float gx = std::round(pr.x + pr.width * (0.25f * static_cast<float>(q)));
            draw::appendQuad(bgBandsMesh, gx, pr.y + 1.f, 1.f, std::max(0.f, pr.height - 2.f),
                             ofFloatColor(withAlpha(p.rule, 0.35f)));
        }
        ofFill();
        ofSetColor(255);
        bgBandsMesh.draw();
    }
    draw::hairlineV(pr.x, pr.y, pr.getBottom(), p.ruleStrong);
    draw::hairlineH(pr.x, pr.getRight(), pr.getBottom(), p.ruleStrong);

    const float yTicks[3] = {0.f, maxY * 0.5f, maxY};
    for (float v : yTicks) {
        const float yy = yForDist(v);
        const std::string lbl = fmtArea(v) + "m";
        textRight(fonts().mono12, lbl, pr.x - 5.f * L.sx,
                  baselineForCenter(fonts().mono12, lbl, yy), p.muted);
    }

    // Horizontal threshold guides: SCREEN (1.1 m) and OPEN (3.5 m)
    auto drawThresholdTag = [&](float yLine, const std::string& lbl, const ofColor& col) {
        draw::hairlineH(pr.x + 1.f, pr.getRight() - 1.f, yLine, withAlpha(col, 0.40f));
        const float tw = textWidth(fonts().mono12, lbl);
        const float ph = 14.f * L.sy;
        const float pw = tw + 10.f * L.sx;
        const float px = pr.getRight() - pw - 4.f * L.sx;
        const float py = std::clamp(yLine - ph - 2.f * L.sy, pr.y + 2.f, pr.getBottom() - ph - 2.f);
        draw::roundedRect(ofRectangle(px, py, pw, ph), 2.5f * sc,
                          withAlpha(p.ink, 0.88f), withAlpha(col, 0.42f), 1.f);
        textCenter(fonts().mono12, lbl, px + pw * 0.5f,
                   baselineForCenter(fonts().mono12, lbl, py + ph * 0.5f), withAlpha(col, 0.92f));
    };
    if (data.screenCloseM > 0.f && data.screenCloseM < maxY) {
        drawThresholdTag(yForDist(data.screenCloseM), fmtMeters(data.screenCloseM) + "m SCREEN", p.warn);
    }
    if (data.openLookM > 0.f && data.openLookM < maxY) {
        drawThresholdTag(yForDist(data.openLookM), fmtMeters(data.openLookM) + "m OPEN", p.calibOk);
    }

    float curDistM = -1.f;
    bool  curEst   = false;

    if (hasPair && !ser->samples.empty()) {
        const auto& samples = ser->samples;

        if (cache.areaMesh.getNumVertices() > 0) {
            ofFill();
            ofSetColor(255);
            cache.areaMesh.draw();
        }
        if (cache.dashedMesh.getNumVertices() > 0) {
            ofNoFill();
            ofSetColor(255);
            ofSetLineWidth(1.4f * L.sx);
            cache.dashedMesh.draw();
            ofSetLineWidth(1.f);
            ofFill();
        }
        if (cache.solidMesh.getNumVertices() > 0) {
            ofNoFill();
            ofSetColor(p.text);
            ofSetLineWidth(1.85f * L.sx);
            cache.solidMesh.draw();
            ofSetLineWidth(1.f);
            ofFill();
        }

        for (const TacticalEvent& ev : ser->events) {
            if (ev.frameIndex < ser->startFrame || ev.frameIndex > ser->endFrame) continue;
            const std::size_t idx = static_cast<std::size_t>(ev.frameIndex - ser->startFrame);
            if (idx >= samples.size() || !samples[idx].valid) continue;
            const glm::vec2 pt(xForFrame(ev.frameIndex), yForDist(samples[idx].distM));
            ofColor ec = p.warn;
            if (ev.kind == TacticalEventKind::PaintEntry) ec = p.teamA;
            else if (ev.kind == TacticalEventKind::OpenLook) ec = p.calibOk;
            const float rad = 3.6f * sc;
            draw::hairlineV(pt.x, pt.y, pr.getBottom(), withAlpha(ec, 0.25f));
            draw::disc(pt.x, pt.y, rad + 1.2f, p.ink);
            draw::disc(pt.x, pt.y, rad, ec);
            draw::disc(pt.x, pt.y, rad * 0.35f, p.ink);
        }

        if (data.currentFrame >= ser->startFrame && data.currentFrame <= ser->endFrame) {
            const float px = xForFrame(data.currentFrame);
            draw::hairlineV(px, pr.y, pr.getBottom(), withAlpha(p.text, 0.78f));
            const std::size_t idx = static_cast<std::size_t>(data.currentFrame - ser->startFrame);
            if (idx < samples.size() && samples[idx].valid) {
                curDistM = samples[idx].distM;
                curEst   = samples[idx].estimated;
                const float py = yForDist(curDistM);
                const ofColor dotCol = curEst ? p.muted : p.text;
                draw::disc(px, py, 6.2f * sc, withAlpha(dotCol, 0.20f));
                draw::disc(px, py, 4.2f * sc, p.ink);
                draw::disc(px, py, 3.1f * sc, dotCol);
            }
            if (data.whatIfActive && data.whatIfLiveDistM >= 0.f) {
                const float wy = yForDist(data.whatIfLiveDistM);
                draw::disc(px, wy, 6.8f * sc, withAlpha(p.warn, 0.22f));
                draw::disc(px, wy, 4.6f * sc, p.ink);
                draw::disc(px, wy, 3.6f * sc, p.warn);
            }
        }
    } else {
        const std::string emptyMsg = hasPair ? "No overlapping observations in range" : "Click players on board to compare";
        textCenter(fonts().name12, emptyMsg, pr.x + pr.width * 0.5f,
                   baselineForCenter(fonts().name12, emptyMsg, pr.y + pr.height * 0.5f), p.muted);
    }

    draw::hairlineH(x0, L.valueRightX, footerTop, p.rule);
    const float fCy = footerTop + kFooterH * 0.5f * L.sy;

    std::string leftFoot;
    if (hasPair) {
        leftFoot = "MEAS " + std::to_string(ser->measuredFrames) + "f " + std::string(kMiddle) +
                   " EST " + std::to_string(ser->estimatedFrames) + "f " + std::string(kMiddle) +
                   (data.customRange ? " RANGE" : " SHOT");
    } else {
        leftFoot = "Click or drag curve to seek";
    }
    textLeft(fonts().mono12, leftFoot, x0, baselineForCenter(fonts().mono12, leftFoot, fCy), p.muted);

    if (data.whatIfActive && data.whatIfLiveDistM >= 0.f) {
        std::string rightFoot = "WHAT-IF " + fmtMeters(data.whatIfLiveDistM) + "m";
        if (data.whatIfBaseDistM >= 0.f) {
            rightFoot += " (" + signedMeters(data.whatIfLiveDistM - data.whatIfBaseDistM) + ")";
        }
        textRight(fonts().mono12, rightFoot, L.valueRightX,
                  baselineForCenter(fonts().mono12, rightFoot, fCy), p.warn);
    } else if (curDistM >= 0.f) {
        const std::string rightFoot = "NOW " + fmtMeters(curDistM) + "m" + (curEst ? " EST" : "");
        textRight(fonts().mono12, rightFoot, L.valueRightX,
                  baselineForCenter(fonts().mono12, rightFoot, fCy), curEst ? p.muted : p.text);
    } else {
        textRight(fonts().mono12, std::string(kEmDash), L.valueRightX,
                  baselineForCenter(fonts().mono12, std::string(kEmDash), fCy), p.muted);
    }
}

} // namespace ui
} // namespace bv
