#include "Shell.h"

#include "DrawUtil.h"
#include "Theme.h"
#include "ui/FloorOcclusion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <unordered_set>

namespace bv {
namespace ui {
namespace {

// Design units
constexpr float kTransportBtnW = 28.f;
constexpr float kSpeedBtnW     = 42.f;
constexpr float kLoopBtnW      = 46.f;
constexpr float kStripH        = 20.f;
constexpr float kStripTop      = 18.f;
constexpr float kLongMacroTop  = 10.f;
constexpr float kLongMacroH    = 22.f;
constexpr float kLongStripTop  = 46.f;
constexpr float kLongStripH    = 20.f;
constexpr float kStripLeft     = 204.f;   // Leaves room for unified transport rail (|<, play, >|, 1.0x, LOOP)
constexpr float kStripRight    = 196.f;   // Right margin reserved for 6-digit frame counter / score readout at 1280x720

// Dynamically size period pills so 3+ char labels (e.g. OT1, OT2) never clip at 1280x720.
float quarterPillWidth(const Layout& L, const std::string& label, bool isAll) {
    const float base = isAll ? 34.f : (label.size() >= 3u ? 38.f : 30.f);
    const float minTextW = textWidth(fonts().section11, label) + 10.f * L.sx;
    return std::max(base * L.sx, minTextW);
}

std::string formatSpeedLabel(float rate) {
    if (std::fabs(rate - 0.25f) < 0.03f) return "0.25x";
    if (std::fabs(rate - 0.50f) < 0.03f) return "0.5x";
    if (std::fabs(rate - 1.50f) < 0.03f) return "1.5x";
    return "1.0x";
}

int totalPossessions(const std::vector<TacticalSegment>& segs) {
    int maxId = 0;
    for (const TacticalSegment& seg : segs) {
        if (seg.possessionId > maxId) maxId = seg.possessionId;
    }
    return maxId;
}

const char* segmentKindTag(SegmentKind kind) {
    switch (kind) {
        case SegmentKind::Transition:   return "TRANS";
        case SegmentKind::FreeThrow:    return "FT";
        case SegmentKind::DeadBall:     return "DEAD";
        case SegmentKind::SecondChance: return "2ND";
        case SegmentKind::Possession:
        default:                        return "";
    }
}

std::string padTwoDigits(int n) {
    return (n >= 0 && n < 10 ? "0" : "") + std::to_string(n);
}

std::string segmentCode(const TacticalSegment& seg) {
    if (seg.possessionId > 0) {
        return "P" + padTwoDigits(seg.possessionId);
    }
    return "S" + padTwoDigits(seg.index + 1);
}

void drawTransport(const Layout& L, const ShellState& st, float x, float cy) {
    (void)x;
    (void)cy;
    const float    sc = std::min(L.sx, L.sy);
    const Palette& p  = pal();

    const ofRectangle r0 = timelineTransportRect(L, st, 0);
    const ofRectangle sr = timelineSpeedRect(L, st);
    const ofRectangle lr = timelineLoopRect(L, st);
    const ofRectangle rail(r0.x - 1.f, r0.y - 1.f, (lr.getRight() - r0.x) + 2.f, r0.height + 2.f);
    draw::roundedRect(rail, 3.f * sc, p.ink, p.ruleStrong, 1.f);

    for (int idx = 0; idx < 3; ++idx) {
        const ofRectangle r  = timelineTransportRect(L, st, idx);
        const float       cx = r.x + r.width * 0.5f;
        const float       my = r.y + r.height * 0.5f;
        const bool isPlay = (idx == 1);
        const bool hov    = (st.hoveredTransport == idx);
        if (isPlay && st.playing) {
            ofFill();
            ofSetColor(p.surfaceActive);
            ofDrawRectangle(r);
        } else if (hov) {
            ofFill();
            ofSetColor(p.pillHover);
            ofDrawRectangle(r);
        }
        ofFill();
        ofSetColor((isPlay && st.playing) || hov ? p.text : p.muted);
        if (idx == 0) {
            ofDrawRectangle(cx - 5.2f * sc, my - 4.2f * sc, 1.8f * sc, 8.4f * sc);
            ofDrawTriangle(cx - 2.8f * sc, my, cx + 4.4f * sc, my - 4.5f * sc, cx + 4.4f * sc, my + 4.5f * sc);
        } else if (idx == 1) {
            if (st.playing) {
                ofDrawRectangle(cx - 3.8f * sc, my - 4.8f * sc, 2.4f * sc, 9.6f * sc);
                ofDrawRectangle(cx + 1.4f * sc, my - 4.8f * sc, 2.4f * sc, 9.6f * sc);
            } else {
                ofDrawTriangle(cx - 3.2f * sc, my - 4.8f * sc, cx - 3.2f * sc, my + 4.8f * sc, cx + 4.8f * sc, my);
            }
        } else {
            ofDrawTriangle(cx + 2.8f * sc, my, cx - 4.4f * sc, my - 4.5f * sc, cx - 4.4f * sc, my + 4.5f * sc);
            ofDrawRectangle(cx + 3.4f * sc, my - 4.2f * sc, 1.8f * sc, 8.4f * sc);
        }
        draw::hairlineV(r.getRight(), r.y + 3.f * L.sy, r.getBottom() - 3.f * L.sy, p.rule);
    }

    const bool spdMod = (std::fabs(st.playbackRate - 1.0f) > 0.03f);
    const bool spdHov = (st.hoveredTransport == 3);
    if (spdMod) {
        ofFill();
        ofSetColor(p.surfaceActive);
        ofDrawRectangle(sr);
    } else if (spdHov) {
        ofFill();
        ofSetColor(p.pillHover);
        ofDrawRectangle(sr);
    }
    const std::string spdTxt = formatSpeedLabel(st.playbackRate);
    textCenter(fonts().mono12, spdTxt, sr.x + sr.width * 0.5f,
               baselineForCenter(fonts().mono12, spdTxt, sr.y + sr.height * 0.5f),
               spdMod ? p.warn : (spdHov ? p.text : p.muted));
    draw::hairlineV(sr.getRight(), sr.y + 3.f * L.sy, sr.getBottom() - 3.f * L.sy, p.rule);

    const bool lpOn  = st.loopEnabled;
    const bool lpHov = st.loopButtonHovered || (st.hoveredTransport == 4);
    if (lpOn) {
        ofFill();
        ofSetColor(p.surfaceActive);
        ofDrawRectangle(lr);
        draw::hairlineH(lr.x + 2.f * L.sx, lr.getRight() - 2.f * L.sx, lr.getBottom() - 2.f * L.sy, p.warn);
    } else if (lpHov) {
        ofFill();
        ofSetColor(p.pillHover);
        ofDrawRectangle(lr);
    }
    textCenter(fonts().section11, "LOOP", lr.x + lr.width * 0.5f,
               baselineForCenter(fonts().section11, "LOOP", lr.y + lr.height * 0.5f),
               lpOn ? p.warn : (lpHov ? p.text : p.muted));
}

void drawBrandedTeams(const Layout& L, const ShellState& st, int validA, int validB) {
    const Palette&     p           = pal();
    const ofRectangle& header      = L.roundHeader;
    const float        scale       = std::min(L.sx, L.sy);
    const float        leftEdge    = header.x + L.insetX;
    const float        columnWidth = (header.width - 2.f * L.insetX) * 0.5f;
    const float        rowTop      = header.y + 18.f * L.sy;
    const float        rowH        = std::max(18.f * L.sy, header.getBottom() - rowTop - 2.f * L.sy);
    const float        centerY     = rowTop + rowH * 0.5f;
    const float        logoSize    = 20.f * scale;

    Team offTeam = Team::Unknown;
    if (st.realClip && st.activeSegment >= 0 && st.activeSegment < static_cast<int>(st.segments.size())) {
        const TacticalSegment& seg = st.segments[static_cast<std::size_t>(st.activeSegment)];
        if (seg.kind != SegmentKind::DeadBall) {
            offTeam = seg.offenseTeam;
        }
    }

    draw::hairlineV(leftEdge + columnWidth, rowTop + 3.f * L.sy, rowTop + rowH - 3.f * L.sy, p.rule);

    const Team groups[] = {Team::A, Team::B};
    const int  counts[] = {validA, validB};
    for (std::size_t i = 0; i < 2; ++i) {
        const TeamBrand& brand = *st.teamBranding.find(groups[i]);
        const bool isOff = (offTeam == groups[i]);
        const float colL = leftEdge + static_cast<float>(i) * (columnWidth + 10.f * scale);
        const float colR = leftEdge + static_cast<float>(i + 1) * columnWidth - (i == 0 ? 10.f * scale : 0.f);
        const ofRectangle colRect(colL, rowTop, std::max(1.f, colR - colL), rowH);

        if (isOff) {
            draw::roundedRect(ofRectangle(colRect.x, colRect.y + 1.f * L.sy, colRect.width,
                                          std::max(1.f, colRect.height - 2.f * L.sy)),
                              2.5f * scale, withAlpha(teamColor(groups[i], st.teamBranding), 0.10f));
        }
        ofFill();
        ofSetColor(withAlpha(teamColor(groups[i], st.teamBranding), isOff ? 0.96f : 0.44f));
        ofDrawRectangle(colRect.x, colRect.y + 2.5f * L.sy, (isOff ? 3.f : 2.f) * scale,
                        std::max(1.f, colRect.height - 5.f * L.sy));

        const float right = colRect.getRight() - 4.f * scale;
        const std::string count = std::to_string(counts[i]) + " / 5";
        const float countW = textWidth(fonts().mono12, count);
        textRight(fonts().mono12, count, right, baselineForCenter(fonts().mono12, count, centerY),
                  isOff ? p.text : p.muted);

        float labelX = colRect.x + 8.f * scale;
        const ofImage& logo = st.teamLogos[i];
        if (logo.isAllocated() && logo.getWidth() > 0.f && logo.getHeight() > 0.f) {
            const float maxDim = std::max(1.f, std::max(logo.getWidth(), logo.getHeight()));
            const float fit = logoSize / maxDim;
            const float w = logo.getWidth() * fit;
            const float h = logo.getHeight() * fit;
            ofSetColor(ofColor::white);
            logo.draw(labelX + (logoSize - w) * 0.5f, centerY - h * 0.5f, w, h);
            labelX += logoSize + 6.f * scale;
        }
        const float available = (right - countW - 8.f * scale) - labelX;
        const std::string label = textWidth(fonts().button13, brand.label) <= available
                                    ? brand.label : brand.code;
        textLeft(fonts().button13, label, labelX, baselineForCenter(fonts().button13, label, centerY),
                 isOff ? p.text : withAlpha(p.text, 0.78f));
    }
}

void strokeFloorPolygon(const std::vector<glm::vec2>& poly, const ofColor& col, float lineWidth,
                        const ofColor& casingCol = ofColor(0, 0, 0, 0), float casingPad = 0.f) {
    if (poly.size() < 2u || col.a == 0 || lineWidth <= 0.f) return;
    thread_local ofMesh casingMesh;
    thread_local ofMesh strokeMesh;
    casingMesh.clear();
    casingMesh.setMode(OF_PRIMITIVE_TRIANGLES);
    strokeMesh.clear();
    strokeMesh.setMode(OF_PRIMITIVE_TRIANGLES);

    const bool drawCasing = (casingCol.a > 0 && casingPad > 0.f);
    const ofFloatColor fCasing(casingCol);
    const ofFloatColor fStroke(col);
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec2& a = poly[i];
        const glm::vec2& b = poly[(i + 1u) % n];
        if (drawCasing) {
            draw::appendRibbon(casingMesh, a, b, lineWidth + casingPad, fCasing);
        }
        draw::appendRibbon(strokeMesh, a, b, lineWidth, fStroke);
    }
    ofFill();
    ofSetColor(255);
    if (casingMesh.getNumVertices() > 0) casingMesh.draw();
    if (strokeMesh.getNumVertices() > 0) strokeMesh.draw();
}

bool drawFloorDashedLine(const glm::vec2& aM, const glm::vec2& bM,
                         float dashM, float gapM,
                         const ofRectangle& clipRect,
                         const Chalkboard::CourtProjector& project,
                         const ofColor& col, float lineWidth,
                         const ofColor& casingCol, float casingPad,
                         ofRectangle& floorBounds, bool& hasFloorBounds, float boundPad) {
    thread_local ofMesh casingMesh;
    thread_local ofMesh strokeMesh;
    casingMesh.clear();
    casingMesh.setMode(OF_PRIMITIVE_TRIANGLES);
    strokeMesh.clear();
    strokeMesh.setMode(OF_PRIMITIVE_TRIANGLES);

    const bool drawCasing = (casingCol.a > 0 && casingPad > 0.f);
    const ofFloatColor fCasing(casingCol);
    const ofFloatColor fStroke(col);
    bool drewAny = false;
    floor_fx::emitCourtDashedLine(
        aM, bM, dashM, gapM, clipRect, project,
        [&](const glm::vec2& c0, const glm::vec2& c1) {
            drewAny = true;
            floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c0, boundPad);
            floor_fx::growFloorBounds(floorBounds, hasFloorBounds, c1, boundPad);
            if (drawCasing) {
                draw::appendRibbon(casingMesh, c0, c1, lineWidth + casingPad, fCasing);
            }
            draw::appendRibbon(strokeMesh, c0, c1, lineWidth, fStroke);
        });
    if (!drewAny) return false;

    ofFill();
    ofSetColor(255);
    if (casingMesh.getNumVertices() > 0) casingMesh.draw();
    if (strokeMesh.getNumVertices() > 0) strokeMesh.draw();
    return true;
}

void unionFloorBounds(ofRectangle& bounds, bool& hasBounds, const ofRectangle& add) {
    if (add.width <= 0.f || add.height <= 0.f) return;
    if (!hasBounds) {
        bounds    = add;
        hasBounds = true;
        return;
    }
    const float minX = std::min(bounds.getLeft(), add.getLeft());
    const float minY = std::min(bounds.getTop(), add.getTop());
    const float maxX = std::max(bounds.getRight(), add.getRight());
    const float maxY = std::max(bounds.getBottom(), add.getBottom());
    bounds.set(minX, minY, maxX - minX, maxY - minY);
}

const Track* findTrackWithFiniteCourtM(const FrameTracks& frame, int selectionId) {
    if (selectionId < 0) return nullptr;
    const Track* fallback = nullptr;
    for (const Track& tr : frame.tracks) {
        if (tr.selectionId() != selectionId) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        if (tr.onCourt && !tr.replayEstimated) return &tr;
        if (fallback == nullptr) fallback = &tr;
    }
    return fallback;
}

void drawForegroundLegPatches(const ofImage& videoImg,
                              const FrameTracks& displayFrame,
                              const FrameTracks* rawFrame,
                              const ofRectangle& contentR,
                              const ofRectangle& floorClip,
                              const ofRectangle& floorBounds,
                              float legAlpha = 1.f,
                              float colorDistSqThresh = FloorTunerParams::kBaseLegDistSqThresh) {
    const float alphaGain = std::clamp(legAlpha, 0.f, 1.f);
    if (alphaGain <= 1e-3f) return;

    const ofPixels& srcPx = videoImg.getPixels();
    if (!srcPx.isAllocated() || srcPx.getNumChannels() < 3) return;

    thread_local std::vector<floor_fx::ForegroundPatch> patches;
    floor_fx::extractForegroundLegPatches(srcPx, displayFrame, rawFrame, contentR, floorClip, floorBounds,
                                          patches, colorDistSqThresh);
    if (patches.empty()) return;

    struct PatchTexSlot {
        ofTexture tex;
        int       w = 0;
        int       h = 0;
    };
    // Heap-allocated once per thread so GL textures are never freed after context teardown (matches fonts()).
    thread_local auto* texPoolPtr = new std::deque<PatchTexSlot>();
    thread_local ofPixels rgbaScratch;
    std::deque<PatchTexSlot>& texPool = *texPoolPtr;

    while (texPool.size() < patches.size()) {
        texPool.emplace_back();
    }

    const int            srcW         = static_cast<int>(srcPx.getWidth());
    const int            srcH         = static_cast<int>(srcPx.getHeight());
    const int            srcCh        = static_cast<int>(srcPx.getNumChannels());
    const unsigned char* srcData      = srcPx.getData();
    const std::size_t    srcRowStride = static_cast<std::size_t>(srcW) * static_cast<std::size_t>(srcCh);
    if (srcData == nullptr) return;

    ofEnableAlphaBlending();
    ofFill();
    ofSetColor(255);
    for (std::size_t i = 0; i < patches.size(); ++i) {
        const floor_fx::ForegroundPatch& patch = patches[i];
        if (patch.width <= 0 || patch.height <= 0) continue;
        if (patch.srcRoi.x < 0 || patch.srcRoi.y < 0 ||
            patch.srcRoi.x + patch.width > srcW ||
            patch.srcRoi.y + patch.height > srcH) {
            continue;
        }
        const std::size_t expectedPixels =
            static_cast<std::size_t>(patch.width) * static_cast<std::size_t>(patch.height);
        if (patch.alpha.size() != expectedPixels) continue;

        if (!rgbaScratch.isAllocated() ||
            static_cast<int>(rgbaScratch.getWidth()) != patch.width ||
            static_cast<int>(rgbaScratch.getHeight()) != patch.height ||
            rgbaScratch.getPixelFormat() != OF_PIXELS_RGBA) {
            rgbaScratch.allocate(static_cast<std::size_t>(patch.width),
                                 static_cast<std::size_t>(patch.height),
                                 OF_PIXELS_RGBA);
        }

        unsigned char*    dstData      = rgbaScratch.getData();
        const std::size_t dstRowStride = static_cast<std::size_t>(patch.width) * 4u;
        for (int ry = 0; ry < patch.height; ++ry) {
            const unsigned char* sRow = srcData +
                                        static_cast<std::size_t>(patch.srcRoi.y + ry) * srcRowStride +
                                        static_cast<std::size_t>(patch.srcRoi.x) * static_cast<std::size_t>(srcCh);
            const unsigned char* aRow = patch.alpha.data() +
                                        static_cast<std::size_t>(ry) * static_cast<std::size_t>(patch.width);
            unsigned char*       dRow = dstData + static_cast<std::size_t>(ry) * dstRowStride;
            for (int rx = 0; rx < patch.width; ++rx) {
                const unsigned char* sp = sRow + static_cast<std::size_t>(rx) * static_cast<std::size_t>(srcCh);
                unsigned char*       dp = dRow + static_cast<std::size_t>(rx) * 4u;
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
                dp[3] = (alphaGain >= 0.999f)
                            ? aRow[rx]
                            : static_cast<unsigned char>(std::clamp(
                                  static_cast<int>(std::lround(static_cast<float>(aRow[rx]) * alphaGain)), 0, 255));
            }
        }

        PatchTexSlot& slot = texPool[i];
        if (!slot.tex.isAllocated() || slot.w != patch.width || slot.h != patch.height) {
            slot.tex.allocate(rgbaScratch);
            slot.w = patch.width;
            slot.h = patch.height;
        } else {
            slot.tex.loadData(rgbaScratch);
        }
        slot.tex.draw(patch.screenRect);
    }
    ofSetColor(255);
}

} // namespace

void ShellState::initRounds() {
    // 12 possessions of varying lengths totaling ~3 minutes; possession 3 spans 22.0-47.0 s,
    // so 00:42:13 falls cleanly inside possession 3, keeping the top bar timecode and timeline playhead consistent.
    const double lens[12] = {10.5, 11.5, 25.0, 14.0, 12.0, 13.5, 16.0, 11.0, 18.0, 15.0, 13.0, 21.0};
    double       t        = 0.0;
    for (int i = 0; i < 12; ++i) {
        rounds[static_cast<std::size_t>(i)].possession = (i % 2 == 0) ? 'A' : 'B';
        rounds[static_cast<std::size_t>(i)].startSec   = t;
        t += lens[i];
        rounds[static_cast<std::size_t>(i)].endSec = t;
    }
    roundTotal   = 12;
    durationSec  = t;
    currentRound = 2;
    roundNo      = currentRound + 1;
    possession   = rounds[static_cast<std::size_t>(currentRound)].possession;
}

void ShellState::setTeams(const std::string& groupA, const std::string& groupB,
                          std::uint32_t colorHexA, std::uint32_t colorHexB) {
    teamBranding = makeTeamBranding(groupA, groupB, colorHexA, colorHexB);
    const Team groups[] = {Team::A, Team::B};
    for (std::size_t i = 0; i < teamLogos.size(); ++i) {
        teamLogos[i].clear();
        teamMarkerLogos[i].clear();
        if (const TeamBrand* brand = teamBranding.find(groups[i])) {
            const std::string fullPath = ofToDataPath(brand->logoPath, true);
            if (!ofFile::doesFileExist(fullPath)) continue;
            if (teamLogos[i].load(brand->logoPath) && teamLogos[i].isAllocated()) {
                // Pre-downsample once with high-quality filter so 20-24px minimap badges stay crisp without shimmer.
                constexpr float kMarkerTexMax = 40.f;
                const float w = teamLogos[i].getWidth();
                const float h = teamLogos[i].getHeight();
                const float maxDim = std::max(w, h);
                teamMarkerLogos[i] = teamLogos[i];
                if (maxDim > kMarkerTexMax) {
                    const float s = kMarkerTexMax / maxDim;
                    const int nw = std::max(8, static_cast<int>(std::lround(w * s)));
                    const int nh = std::max(8, static_cast<int>(std::lround(h * s)));
                    teamMarkerLogos[i].resize(nw, nh);
                }
            }
        }
    }
}

void ShellState::selectQuarter(int qIdx) {
    if (durationSec <= 1e-3) return;
    if (qIdx < 0 || qIdx >= static_cast<int>(quarters.size())) {
        activeQuarter = -1;
        viewStartSec  = 0.0;
        viewEndSec    = durationSec;
        return;
    }
    const TimelineQuarter& q = quarters[static_cast<std::size_t>(qIdx)];
    activeQuarter = qIdx;
    viewStartSec  = std::clamp(q.startSec, 0.0, durationSec);
    viewEndSec    = std::clamp(q.endSec, viewStartSec + 1.0, durationSec);
}

void ShellState::zoomAround(double anchorSec, double factor) {
    if (durationSec <= 1e-3) return;
    const double v0   = viewStartSec;
    const double v1   = (viewEndSec > v0 + 1e-3) ? viewEndSec : durationSec;
    const double span = std::max(1e-3, v1 - v0);
    const double minSpan = std::min(durationSec, 10.0);
    const double nextSpan = std::clamp(span * factor, minSpan, durationSec);
    const double norm = std::clamp((anchorSec - v0) / span, 0.0, 1.0);
    double n0 = anchorSec - norm * nextSpan;
    double n1 = n0 + nextSpan;
    if (n0 < 0.0) { n1 -= n0; n0 = 0.0; }
    if (n1 > durationSec) { n0 -= (n1 - durationSec); n1 = durationSec; }
    viewStartSec  = std::max(0.0, n0);
    viewEndSec    = std::min(durationSec, n1);
    activeQuarter = -1;
}

void ShellState::ensureTimeVisible(double tSec) {
    if (durationSec <= 1e-3) return;
    const double v0   = viewStartSec;
    const double v1   = (viewEndSec > v0 + 1e-3) ? viewEndSec : durationSec;
    const double span = v1 - v0;
    if (span >= durationSec - 1e-3) return;
    if (tSec >= v0 && tSec <= v1) return;
    const double n0 = std::clamp(tSec - span * 0.25, 0.0, std::max(0.0, durationSec - span));
    viewStartSec = n0;
    viewEndSec   = n0 + span;
}

double ShellState::playheadNorm() const {
    const auto& r = rounds[static_cast<std::size_t>(ofClamp(currentRound, 0, 11))];
    const double span = std::max(1e-6, r.endSec - r.startSec);
    return ofClamp((timeSec - r.startSec) / span, 0.0, 1.0);
}

ofRectangle videoLetterboxRect(const Layout& L) {
    const ofRectangle& v = L.video;
    const float aspect = 16.f / 9.f;
    float w = v.width;
    float h = w / aspect;
    if (h > v.height) {
        h = v.height;
        w = h * aspect;
    }
    return ofRectangle(v.x + (v.width - w) * 0.5f, v.y + (v.height - h) * 0.5f, w, h);
}

glm::vec2 clampVideoPanNorm(float zoom, const glm::vec2& panNorm) {
    const float z = std::isfinite(zoom) ? std::clamp(zoom, 1.0f, 3.0f) : 1.0f;
    if (z <= 1.0001f) return glm::vec2(0.f, 0.f);
    const float px = std::isfinite(panNorm.x) ? std::clamp(panNorm.x, -1.0f, 1.0f) : 0.f;
    const float py = std::isfinite(panNorm.y) ? std::clamp(panNorm.y, -1.0f, 1.0f) : 0.f;
    return glm::vec2(px, py);
}

ofRectangle videoContentRect(const Layout& L, float zoom, const glm::vec2& panNorm) {
    const ofRectangle lb = videoLetterboxRect(L);
    const float z = std::isfinite(zoom) ? std::clamp(zoom, 1.0f, 3.0f) : 1.0f;
    if (z <= 1.0001f) return lb;
    const glm::vec2 pan = clampVideoPanNorm(z, panNorm);
    const float cw = lb.width * z;
    const float ch = lb.height * z;
    const float maxShiftX = 0.5f * (cw - lb.width);
    const float maxShiftY = 0.5f * (ch - lb.height);
    const float cx = std::clamp(lb.x - maxShiftX + pan.x * maxShiftX, lb.getRight() - cw, lb.x);
    const float cy = std::clamp(lb.y - maxShiftY + pan.y * maxShiftY, lb.getBottom() - ch, lb.y);
    return ofRectangle(cx, cy, cw, ch);
}

void zoomVideoAroundPoint(const Layout& L, ShellState& st, const glm::vec2& screenPt, float factor) {
    const ofRectangle lb = videoLetterboxRect(L);
    if (lb.width < 1.f || lb.height < 1.f) return;
    const float curZ = std::isfinite(st.videoZoom) ? std::clamp(st.videoZoom, 1.0f, 3.0f) : 1.0f;
    const float f    = (std::isfinite(factor) && factor > 0.f) ? factor : 1.0f;
    const ofRectangle oldR = videoContentRect(L, curZ, st.videoPanNorm);
    const float u = (screenPt.x - oldR.x) / std::max(1e-6f, oldR.width);
    const float v = (screenPt.y - oldR.y) / std::max(1e-6f, oldR.height);

    const float newZ = std::clamp(curZ * f, 1.0f, 3.0f);
    if (newZ <= 1.001f) {
        st.videoZoom    = 1.0f;
        st.videoPanNorm = glm::vec2(0.f, 0.f);
        return;
    }
    const float newW      = lb.width * newZ;
    const float newH      = lb.height * newZ;
    const float maxShiftX = 0.5f * (newW - lb.width);
    const float maxShiftY = 0.5f * (newH - lb.height);
    const float desiredX  = screenPt.x - u * newW;
    const float desiredY  = screenPt.y - v * newH;
    const float panX      = (maxShiftX > 1e-6f) ? ((desiredX - (lb.x - maxShiftX)) / maxShiftX) : 0.f;
    const float panY      = (maxShiftY > 1e-6f) ? ((desiredY - (lb.y - maxShiftY)) / maxShiftY) : 0.f;
    st.videoZoom    = newZ;
    st.videoPanNorm = clampVideoPanNorm(newZ, glm::vec2(panX, panY));
}

namespace {

ofRectangle videoZoomBadgeRectForZoom(const Layout& L, float zoom) {
    if (!std::isfinite(zoom) || zoom <= 1.01f) return ofRectangle();
    const ofRectangle lb = videoLetterboxRect(L);
    const float z = std::clamp(zoom, 1.0f, 3.0f);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "ZOOM %.1fx  [1x]", static_cast<double>(z));
    const float w = std::max(112.f * L.sx, textWidth(fonts().mono12, buf) + 18.f * L.sx);
    const float h = 24.f * L.sy;
    return ofRectangle(lb.getRight() - w - 10.f * L.sx, lb.y + 10.f * L.sy, w, h);
}

} // namespace

ofRectangle videoZoomBadgeRect(const Layout& L, const ShellState& st) {
    return videoZoomBadgeRectForZoom(L, st.videoZoom);
}

ofRectangle timelineStripRect(const Layout& L) {
    return ofRectangle(L.timeline.x + kStripLeft * L.sx, L.timeline.y + kStripTop * L.sy,
                       std::max(1.f, L.timeline.width - (kStripLeft + kStripRight) * L.sx), kStripH * L.sy);
}

ofRectangle timelineActiveStripRect(const Layout& L, const ShellState& st) {
    if (!st.isLongTimeline()) return timelineStripRect(L);
    return ofRectangle(L.timeline.x + kStripLeft * L.sx, L.timeline.y + kLongStripTop * L.sy,
                       std::max(1.f, L.timeline.width - (kStripLeft + kStripRight) * L.sx), kLongStripH * L.sy);
}

ofRectangle timelineQuarterPillRect(const Layout& L, const ShellState& st, int pillIdx) {
    if (!st.isLongTimeline()) return ofRectangle();
    const float y = L.timeline.y + kLongMacroTop * L.sy;
    const float h = kLongMacroH * L.sy;
    float x = L.timeline.x + L.contentLeft;
    const float allW = quarterPillWidth(L, "ALL", true);
    if (pillIdx == -1) return ofRectangle(x, y, allW, h);
    x += allW + 1.f;
    if (pillIdx < 0 || pillIdx >= static_cast<int>(st.quarters.size())) return ofRectangle();
    for (int i = 0; i < pillIdx; ++i) {
        x += quarterPillWidth(L, st.quarters[static_cast<std::size_t>(i)].name, false) + 1.f;
    }
    const float qW = quarterPillWidth(L, st.quarters[static_cast<std::size_t>(pillIdx)].name, false);
    return ofRectangle(x, y, qW, h);
}

ofRectangle timelineSkipCutRect(const Layout& L, const ShellState& st) {
    if (!st.isLongTimeline()) return ofRectangle();
    const float y = L.timeline.y + kLongMacroTop * L.sy;
    const float h = kLongMacroH * L.sy;
    float x = L.timeline.x + L.contentLeft;
    if (!st.quarters.empty()) {
        const ofRectangle lastQ = timelineQuarterPillRect(L, st, static_cast<int>(st.quarters.size()) - 1);
        x = lastQ.getRight() + 8.f * L.sx;
    }
    return ofRectangle(x, y, 74.f * L.sx, h);
}

ofRectangle timelineMacroRect(const Layout& L, const ShellState& st) {
    if (!st.isLongTimeline()) return ofRectangle();
    const ofRectangle skipR = timelineSkipCutRect(L, st);
    const float x = skipR.getRight() + 10.f * L.sx;
    const float right = L.timeline.x + L.timeline.width - kStripRight * L.sx;
    const float y = L.timeline.y + (kLongMacroTop + 3.f) * L.sy;
    const float h = (kLongMacroH - 6.f) * L.sy;
    return ofRectangle(x, y, std::max(1.f, right - x), std::max(4.f, h));
}

ofRectangle timelineTransportRect(const Layout& L, int buttonIndex) {
    const ofRectangle strip = timelineStripRect(L);
    const float cy = strip.y + strip.height * 0.5f;
    const float baseX = L.timeline.x + L.contentLeft;
    const float w = kTransportBtnW * L.sx;
    const float x = baseX + static_cast<float>(buttonIndex) * (w + 1.f);
    return ofRectangle(x, cy - 12.f * L.sy, w, 24.f * L.sy);
}

ofRectangle timelineTransportRect(const Layout& L, const ShellState& st, int buttonIndex) {
    const ofRectangle strip = timelineActiveStripRect(L, st);
    const float cy = strip.y + strip.height * 0.5f;
    const float baseX = L.timeline.x + L.contentLeft;
    const float w = kTransportBtnW * L.sx;
    const float x = baseX + static_cast<float>(buttonIndex) * (w + 1.f);
    return ofRectangle(x, cy - 12.f * L.sy, w, 24.f * L.sy);
}

ofRectangle timelineSpeedRect(const Layout& L) {
    const ofRectangle strip = timelineStripRect(L);
    const float cy = strip.y + strip.height * 0.5f;
    const float baseX = L.timeline.x + L.contentLeft;
    const float bw = kTransportBtnW * L.sx;
    const float x = baseX + 3.f * (bw + 1.f);
    return ofRectangle(x, cy - 12.f * L.sy, kSpeedBtnW * L.sx, 24.f * L.sy);
}

ofRectangle timelineSpeedRect(const Layout& L, const ShellState& st) {
    const ofRectangle strip = timelineActiveStripRect(L, st);
    const float cy = strip.y + strip.height * 0.5f;
    const float baseX = L.timeline.x + L.contentLeft;
    const float bw = kTransportBtnW * L.sx;
    const float x = baseX + 3.f * (bw + 1.f);
    return ofRectangle(x, cy - 12.f * L.sy, kSpeedBtnW * L.sx, 24.f * L.sy);
}

ofRectangle timelineLoopRect(const Layout& L) {
    const ofRectangle sr = timelineSpeedRect(L);
    return ofRectangle(sr.getRight() + 1.f, sr.y, kLoopBtnW * L.sx, sr.height);
}

ofRectangle timelineLoopRect(const Layout& L, const ShellState& st) {
    const ofRectangle sr = timelineSpeedRect(L, st);
    return ofRectangle(sr.getRight() + 1.f, sr.y, kLoopBtnW * L.sx, sr.height);
}

ofRectangle topBarHelpRect(const Layout& L) {
    const float cy = L.topBar.y + L.topBar.height * 0.5f;
    const float w  = 24.f * L.sx;
    const float h  = 24.f * L.sy;
    return ofRectangle(L.valueRightX - w, cy - h * 0.5f, w, h);
}

namespace {

std::string truncateAscii(const std::string& s, std::size_t maxChars) {
    return utf8TruncateCodepoints(s, maxChars);
}

std::string truncateToWidth(const ofTrueTypeFont& font, const std::string& s, float maxW) {
    return utf8FitWidth(font, s, maxW);
}

std::string canonicalizeJerseyKey(const std::string& raw) {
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
}

std::string lookupRosterName(Team team, const std::string& jersey,
                             const std::unordered_map<std::string, std::string>* mapA,
                             const std::unordered_map<std::string, std::string>* mapB) {
    if (jersey.empty()) return {};
    const auto* m = (team == Team::A) ? mapA : ((team == Team::B) ? mapB : nullptr);
    if (m == nullptr || m->empty()) return {};
    auto it = m->find(jersey);
    if (it != m->end() && !it->second.empty()) return it->second;
    const std::string canon = canonicalizeJerseyKey(jersey);
    if (!canon.empty() && canon != jersey) {
        it = m->find(canon);
        if (it != m->end() && !it->second.empty()) return it->second;
    }
    return {};
}

std::string formatTopBarToastText(const ShellState& st) {
    if (st.statusToast.empty()) return {};
    if (st.savedPngPath.empty()) return truncateAscii(st.statusToast, 48);
    return truncateAscii(st.statusToast, 34) + "  " + std::string(kMiddle) + "  OPEN EXPORTS";
}

float topBarTimecodeLeftX(const Layout& L, const ShellState& st) {
    static const std::string kTimeSep = " / ";
    const std::string pos = fmtTimecode(st.timeSec, st.fps);
    const std::string dur = fmtTimecode(st.durationSec, st.fps);
    const float totalW = textWidth(fonts().mono12, pos) +
                         textWidth(fonts().mono12, kTimeSep) +
                         textWidth(fonts().mono12, dur) + 18.f * L.sx;
    const ofRectangle helpR = topBarHelpRect(L);
    return (helpR.x - 12.f * L.sx) - totalW;
}

std::string formatClipPillText(const ShellState& st) {
    std::string disp = truncateAscii(st.fileName, 30);
    if (st.clipCount > 1) {
        disp += " (" + std::to_string(st.clipIndex + 1) + "/" + std::to_string(st.clipCount) + ")";
    }
    return disp;
}

} // namespace

ofRectangle topBarClipPillRect(const Layout& L, const ShellState& st) {
    if (st.fileName.empty()) return ofRectangle();
    const float cy = L.topBar.y + L.topBar.height * 0.5f;
    float x = L.contentLeft + textWidth(fonts().button13, st.appName) + 24.f * L.sx;
    const std::string disp = formatClipPillText(st);
    const float chevronPad = (st.clipCount > 1) ? (16.f * L.sx) : 0.f;
    const float w = textWidth(fonts().mono12, disp) + 14.f * L.sx + chevronPad;
    const float h = 24.f * L.sy;
    return ofRectangle(x - 6.f * L.sx, cy - h * 0.5f, w, h);
}

int clipMenuVisibleRows(const Layout& L, const ShellState& st) {
    const int n = static_cast<int>(st.clipMenu.size());
    if (n <= 0) return 0;
    const float y             = L.topBar.getBottom() + 4.f * L.sy;
    const float padY          = 6.f * L.sy;
    const float rowH          = std::max(1.f, 30.f * L.sy);
    const float divGap        = 7.f * L.sy;
    const float availForClips = (L.height - 24.f) - y - padY * 2.f - divGap - rowH;
    const int   fitRows       = std::max(1, static_cast<int>(std::floor(availForClips / rowH)));
    const int   maxVis        = std::min(ShellState::kClipMenuMaxVisible, fitRows);
    return std::min(n, maxVis);
}

void scrollClipMenu(ShellState& st, int deltaRows) {
    const int n         = static_cast<int>(st.clipMenu.size());
    const int vis       = std::min(n, ShellState::kClipMenuMaxVisible);
    const int maxScroll = std::max(0, n - vis);
    st.clipMenuScroll   = std::clamp(st.clipMenuScroll + deltaRows, 0, maxScroll);
}

void scrollClipMenu(ShellState& st, const Layout& L, int deltaRows) {
    const int n         = static_cast<int>(st.clipMenu.size());
    const int vis       = clipMenuVisibleRows(L, st);
    const int maxScroll = std::max(0, n - vis);
    st.clipMenuScroll   = std::clamp(st.clipMenuScroll + deltaRows, 0, maxScroll);
}

void ensureClipMenuSelectionVisible(ShellState& st, const Layout& L) {
    const int n         = static_cast<int>(st.clipMenu.size());
    const int vis       = clipMenuVisibleRows(L, st);
    const int maxScroll = std::max(0, n - vis);
    st.clipMenuScroll   = std::clamp(st.clipMenuScroll, 0, maxScroll);
    if (vis <= 0 || st.clipIndex < 0 || st.clipIndex >= n) return;
    if (st.clipIndex < st.clipMenuScroll) {
        st.clipMenuScroll = st.clipIndex;
    } else if (st.clipIndex >= st.clipMenuScroll + vis) {
        st.clipMenuScroll = st.clipIndex - vis + 1;
    }
    st.clipMenuScroll = std::clamp(st.clipMenuScroll, 0, maxScroll);
}

ofRectangle clipMenuRect(const Layout& L, const ShellState& st) {
    if (!st.clipMenuOpen || st.clipMenu.empty()) return ofRectangle();
    const ofRectangle clipR = topBarClipPillRect(L, st);
    float x = (clipR.width > 0.f) ? clipR.x : (L.contentLeft + 110.f * L.sx);
    const float y = L.topBar.getBottom() + 4.f * L.sy;

    const int  n          = static_cast<int>(st.clipMenu.size());
    const int  vis        = clipMenuVisibleRows(L, st);
    const bool scrollable = (n > vis);
    const float sbPad     = scrollable ? 12.f * L.sx : 0.f;

    float maxRowW = 310.f * L.sx;
    for (const ClipMenuItem& item : st.clipMenu) {
        const float lw = textWidth(fonts().name12, truncateAscii(item.displayName, 34));
        const float bw = textWidth(fonts().mono12, item.badge);
        maxRowW = std::max(maxRowW, lw + bw + 44.f * L.sx + sbPad);
    }
    const float maxAllowedW = std::max(220.f * L.sx, L.width - x - 16.f * L.sx);
    const float w = std::min(std::min(440.f * L.sx, maxAllowedW), std::max(260.f * L.sx, maxRowW));
    if (x + w > L.width - 8.f) x = std::max(8.f, L.width - w - 8.f);

    const float padY   = 6.f * L.sy;
    const float rowH   = 30.f * L.sy;
    const float divGap = 7.f * L.sy;
    const float h      = padY * 2.f + static_cast<float>(vis + 1) * rowH + divGap;
    return ofRectangle(x, y, w, h);
}

ofRectangle clipMenuRowRect(const Layout& L, const ShellState& st, int rowIndex) {
    if (!st.clipMenuOpen || st.clipMenu.empty()) return ofRectangle();
    const int n = static_cast<int>(st.clipMenu.size());
    if (rowIndex < 0 || rowIndex > n) return ofRectangle();
    const ofRectangle m   = clipMenuRect(L, st);
    const int         vis = clipMenuVisibleRows(L, st);
    if (vis <= 0) return ofRectangle();
    const int   maxScroll  = std::max(0, n - vis);
    const int   scroll     = std::clamp(st.clipMenuScroll, 0, maxScroll);
    const bool  scrollable = (n > vis);
    const float padX       = 4.f * L.sx;
    const float padY       = 6.f * L.sy;
    const float rowH       = 30.f * L.sy;
    const float divGap     = 7.f * L.sy;

    // Pinned "+ IMPORT VIDEO / URL..." footer row is always visible at slot == vis.
    if (rowIndex == n) {
        const float y = m.y + padY + static_cast<float>(vis) * rowH + divGap;
        return ofRectangle(m.x + padX, y, std::max(1.f, m.width - 2.f * padX), rowH);
    }

    if (rowIndex < scroll || rowIndex >= scroll + vis) return ofRectangle();
    const int   slot  = rowIndex - scroll;
    const float sbPad = scrollable ? 10.f * L.sx : 0.f;
    const float y     = m.y + padY + static_cast<float>(slot) * rowH;
    return ofRectangle(m.x + padX, y, std::max(1.f, m.width - 2.f * padX - sbPad), rowH);
}

int hitTestClipMenu(const Layout& L, const ShellState& st, const glm::vec2& pt) {
    if (!st.clipMenuOpen || st.clipMenu.empty()) return -2;
    const ofRectangle m = clipMenuRect(L, st);
    if (!m.inside(pt.x, pt.y)) return -1;
    const int n         = static_cast<int>(st.clipMenu.size());
    const int vis       = clipMenuVisibleRows(L, st);
    const int maxScroll = std::max(0, n - vis);
    const int scroll    = std::clamp(st.clipMenuScroll, 0, maxScroll);
    for (int slot = 0; slot < vis; ++slot) {
        const int realIdx = scroll + slot;
        if (clipMenuRowRect(L, st, realIdx).inside(pt.x, pt.y)) return realIdx;
    }
    if (clipMenuRowRect(L, st, n).inside(pt.x, pt.y)) return n;
    return -3;
}

ofRectangle topBarImportRect(const Layout& L, const ShellState& st) {
    const float cy = L.topBar.y + L.topBar.height * 0.5f;
    const ofRectangle clipR = topBarClipPillRect(L, st);
    const float x = (clipR.width > 0.f) ? (clipR.getRight() + 10.f * L.sx)
                                        : (L.contentLeft + textWidth(fonts().button13, st.appName) + 24.f * L.sx);
    const float w = 78.f * L.sx;
    const float h = 24.f * L.sy;
    return ofRectangle(x, cy - h * 0.5f, w, h);
}

namespace {

std::string formatClockDuration(double sec) {
    if (!std::isfinite(sec) || sec < 0.0) return "00:00";
    const int total = static_cast<int>(std::floor(std::min(sec, 359999.0)));
    const int hrs   = total / 3600;
    const int mins  = (total % 3600) / 60;
    const int secs  = total % 60;
    char buf[32];
    if (hrs > 0) std::snprintf(buf, sizeof(buf), "%d:%02d:%02d", hrs, mins, secs);
    else         std::snprintf(buf, sizeof(buf), "%02d:%02d", mins, secs);
    return std::string(buf);
}

float topBarImportProgressBarWidth(const Layout& L, const ShellState& st) {
    const ofRectangle impR     = topBarImportRect(L, st);
    const float       x        = impR.getRight() + 14.f * L.sx;
    const float       s        = 20.f * std::min(L.sx, L.sy);
    const float       maxRight = topBarTimecodeLeftX(L, st) - 12.f * L.sx;
    const float       maxBarW  = std::max(0.f, maxRight - x - s - 8.f * L.sx);
    return std::min(260.f * L.sx, maxBarW);
}

struct TopBarImportErrorLayout {
    ofRectangle pillRect;
    ofRectangle logBtn;
    ofRectangle dismissBtn;
    bool        valid = false;
};

TopBarImportErrorLayout computeTopBarImportErrorLayout(const Layout& L, const ShellState& st) {
    TopBarImportErrorLayout out{};
    if (st.importJob.active || !st.importJob.hasError) return out;
    const ofRectangle impR     = topBarImportRect(L, st);
    const float       cy       = L.topBar.y + L.topBar.height * 0.5f;
    const float       h        = 22.f * L.sy;
    const float       x        = impR.getRight() + 12.f * L.sx;
    const float       maxRight = topBarTimecodeLeftX(L, st) - 12.f * L.sx;
    const bool        hasLog   = !st.importJob.logPath.empty();
    const float       gap      = 6.f * L.sx;
    const float       dismissW = 20.f * std::min(L.sx, L.sy);
    const float       logW     = hasLog ? std::max(64.f * L.sx, textWidth(fonts().section11, "VIEW LOG") + 14.f * L.sx) : 0.f;
    const float       btnsW    = (hasLog ? (logW + gap) : 0.f) + dismissW;
    const float       rawPillW = textWidth(fonts().section11, "IMPORT FAILED") + 16.f * L.sx;
    const float       pillW    = std::min(rawPillW, std::max(0.f, maxRight - x - btnsW - gap));
    if (pillW < 24.f * L.sx) return out;

    out.pillRect = ofRectangle(x, cy - h * 0.5f, pillW, h);
    float curX   = out.pillRect.getRight() + gap;
    if (hasLog) {
        out.logBtn = ofRectangle(curX, cy - h * 0.5f, logW, h);
        curX       = out.logBtn.getRight() + gap;
    }
    out.dismissBtn = ofRectangle(curX, cy - h * 0.5f, dismissW, h);
    out.valid      = true;
    return out;
}

} // namespace

ofRectangle topBarImportCancelRect(const Layout& L, const ShellState& st) {
    if (!st.importJob.active) return ofRectangle();
    const ofRectangle impR = topBarImportRect(L, st);
    const float       x    = impR.getRight() + 14.f * L.sx;
    const float       barW = topBarImportProgressBarWidth(L, st);
    if (barW < 24.f * L.sx) return ofRectangle();
    const float cy = L.topBar.y + L.topBar.height * 0.5f;
    const float s  = 20.f * std::min(L.sx, L.sy);
    return ofRectangle(x + barW + 8.f * L.sx, cy - s * 0.5f, s, s);
}

ofRectangle topBarImportLogRect(const Layout& L, const ShellState& st) {
    const TopBarImportErrorLayout el = computeTopBarImportErrorLayout(L, st);
    return el.valid ? el.logBtn : ofRectangle();
}

ofRectangle topBarImportDismissRect(const Layout& L, const ShellState& st) {
    const TopBarImportErrorLayout el = computeTopBarImportErrorLayout(L, st);
    return el.valid ? el.dismissBtn : ofRectangle();
}

ofRectangle topBarToastRect(const Layout& L, const ShellState& st) {
    if (st.importJob.active || st.importJob.hasError || st.statusToast.empty()) {
        return ofRectangle();
    }
    const float cy = L.topBar.y + L.topBar.height * 0.5f;
    const ofRectangle impR = topBarImportRect(L, st);
    const float x = impR.getRight() + 14.f * L.sx;
    const std::string lbl = formatTopBarToastText(st);
    const float padX = st.savedPngPath.empty() ? 2.f * L.sx : 8.f * L.sx;
    const float rawW = textWidth(fonts().section11, lbl) + 2.f * padX;
    const float h = 22.f * L.sy;
    const float maxRight = topBarTimecodeLeftX(L, st) - 12.f * L.sx;
    const float w = std::min(rawW, std::max(0.f, maxRight - x));
    if (w <= 12.f * L.sx) return ofRectangle();
    return ofRectangle(x, cy - h * 0.5f, w, h);
}

ofRectangle importModalRect(const Layout& L) {
    const float maxW = std::max(1.f, L.width - 48.f);
    const float maxH = std::max(1.f, L.height - 48.f);
    const float w = std::max(1.f, std::min(maxW, 640.f * L.sx));
    const float h = std::max(1.f, std::min(maxH, 322.f * L.sy));
    return ofRectangle((L.width - w) * 0.5f, (L.height - h) * 0.5f, w, h);
}

ofRectangle videoHudRect(const Layout& L, bool expanded) {
    const ofRectangle lb = videoLetterboxRect(L);
    return ofRectangle(lb.x + 10.f * L.sx, lb.y + 10.f * L.sy,
                       (expanded ? 330.f : 190.f) * L.sx,
                       (expanded ? 54.f : 24.f) * L.sy);
}

ofRectangle helpModalRect(const Layout& L) {
    const float maxW = std::max(1.f, L.width - 48.f);
    const float maxH = std::max(1.f, L.height - 48.f);
    const float w = std::max(1.f, std::min(maxW, std::max(740.f, 780.f * L.sx)));
    const float h = std::max(1.f, std::min(maxH, std::max(460.f, 484.f * L.sy)));
    return ofRectangle((L.width - w) * 0.5f, (L.height - h) * 0.5f, w, h);
}

ofRectangle helpCloseRect(const Layout& L) {
    const ofRectangle m = helpModalRect(L);
    const float s = 24.f * std::min(L.sx, L.sy);
    return ofRectangle(m.getRight() - s - 14.f * L.sx, m.y + 12.f * L.sy, s, s);
}

int hitTestVideoPlayer(const Layout& L, const RealVideoView& view, const glm::vec2& pt) {
    if (!view.videoImg || !view.videoImg->isAllocated() || !view.displayFrame) return -1;
    const ofRectangle lb = videoLetterboxRect(L);
    if (!lb.inside(pt.x, pt.y)) return -1;
    const ofRectangle contentR = videoContentRect(L, view.videoZoom, view.videoPanNorm);
    const float sx = contentR.width / std::max(1.f, static_cast<float>(view.videoImg->getWidth()));
    const float sy = contentR.height / std::max(1.f, static_cast<float>(view.videoImg->getHeight()));
    int   bestId   = -1;
    float bestDist = 1e9f;
    for (const Track& t : view.displayFrame->tracks) {
        if (!t.visible || t.box.width < 4.f || t.box.height < 4.f) continue;
        const ofRectangle boxR(contentR.x + t.box.x * sx, contentR.y + t.box.y * sy,
                               t.box.width * sx, t.box.height * sy);
        if (!boxR.inside(pt.x, pt.y)) continue;
        const glm::vec2 ctr(boxR.x + boxR.width * 0.5f, boxR.y + boxR.height * 0.5f);
        const float d = glm::distance(ctr, pt);
        if (d < bestDist) {
            bestDist = d;
            bestId   = t.selectionId();
        }
    }
    return bestId;
}

double timelineTimeAtX(const Layout& L, const ShellState& st, float mouseX) {
    const ofRectangle strip = timelineActiveStripRect(L, st);
    const float norm = ofClamp((mouseX - strip.x) / std::max(1.f, strip.width), 0.f, 1.f);
    const double v0 = st.viewStartSec;
    const double v1 = (st.viewEndSec > v0 + 1e-3) ? st.viewEndSec : std::max(1e-3, st.durationSec);
    return v0 + (v1 - v0) * static_cast<double>(norm);
}

double timelineMacroTimeAtX(const Layout& L, const ShellState& st, float mouseX) {
    const ofRectangle macro = timelineMacroRect(L, st);
    const float norm = ofClamp((mouseX - macro.x) / std::max(1.f, macro.width), 0.f, 1.f);
    return std::max(0.0, st.durationSec) * static_cast<double>(norm);
}

int hitTestTimelineSegmentLabel(const Layout& L, const ShellState& st, const glm::vec2& pt) {
    if (!st.realClip || st.segments.empty()) return -1;
    const ofRectangle strip = timelineActiveStripRect(L, st);
    const float labelTop    = strip.getBottom() + 4.f * L.sy;
    const float labelBottom = strip.getBottom() + 30.f * L.sy;
    if (pt.y < labelTop || pt.y > labelBottom) return -1;
    const double v0 = st.viewStartSec;
    const double v1 = (st.viewEndSec > v0 + 1e-3) ? st.viewEndSec : std::max(1e-3, st.durationSec);
    const double span = std::max(1e-6, v1 - v0);
    for (const TacticalSegment& seg : st.segments) {
        if (seg.endSec <= v0 || seg.startSec >= v1) continue;
        const float x0 = strip.x + strip.width * static_cast<float>(ofClamp((seg.startSec - v0) / span, 0.0, 1.0));
        const float x1 = strip.x + strip.width * static_cast<float>(ofClamp((seg.endSec - v0) / span, 0.0, 1.0));
        if (pt.x >= x0 && pt.x <= x1) return seg.index;
    }
    return -1;
}

namespace {

struct ImportModalLayout {
    ofRectangle modal, closeBtn, sourceBox, clearBtn, browseBtn, pasteBtn;
    ofRectangle scopeBtn[3];
    ofRectangle viewLogBtn;
    ofRectangle cancelBtn, openCachedBtn, startBtn;
};

ImportModalLayout computeImportModalLayout(const Layout& L, bool hasCachedMatch, bool showViewLog) {
    ImportModalLayout m{};
    m.modal     = importModalRect(L);
    const float sc   = std::min(L.sx, L.sy);
    const float padX = 24.f * L.sx;
    const float s    = 24.f * sc;
    m.closeBtn  = ofRectangle(m.modal.getRight() - s - 14.f * L.sx, m.modal.y + 12.f * L.sy, s, s);
    const float innerW = m.modal.width - 2.f * padX;
    const float x0     = m.modal.x + padX;
    m.sourceBox = ofRectangle(x0, m.modal.y + 72.f * L.sy, innerW, 34.f * L.sy);

    const float clearW = std::max(48.f * L.sx, textWidth(fonts().section11, "CLEAR") + 12.f * L.sx);
    const float clearH = 22.f * L.sy;
    m.clearBtn = ofRectangle(m.sourceBox.getRight() - clearW - 6.f * L.sx,
                             m.sourceBox.y + (m.sourceBox.height - clearH) * 0.5f,
                             clearW, clearH);

    const float btnGap = 10.f * L.sx;
    const float halfW  = (innerW - btnGap) * 0.5f;
    m.browseBtn = ofRectangle(x0, m.sourceBox.getBottom() + 26.f * L.sy, halfW, 30.f * L.sy);
    m.pasteBtn  = ofRectangle(x0 + halfW + btnGap, m.browseBtn.y, halfW, 30.f * L.sy);

    const float scopeY = m.browseBtn.getBottom() + 30.f * L.sy;
    const float sw     = innerW / 3.f;
    for (int i = 0; i < 3; ++i) {
        m.scopeBtn[i] = ofRectangle(x0 + static_cast<float>(i) * sw, scopeY, sw, 28.f * L.sy);
    }

    if (showViewLog) {
        const float vlW   = std::max(76.f * L.sx, textWidth(fonts().section11, "VIEW LOG") + 16.f * L.sx);
        const float vlH   = 22.f * L.sy;
        const float errCy = m.scopeBtn[0].getBottom() + 22.f * L.sy;
        m.viewLogBtn      = ofRectangle(m.modal.getRight() - padX - vlW, errCy - vlH * 0.5f, vlW, vlH);
    } else {
        m.viewLogBtn = ofRectangle();
    }

    const float footY = m.modal.getBottom() - 44.f * L.sy;
    const float actW  = 136.f * L.sx;
    m.startBtn = ofRectangle(m.modal.getRight() - padX - actW, footY, actW, 30.f * L.sy);
    if (hasCachedMatch) {
        const float cachedW = 128.f * L.sx;
        m.openCachedBtn = ofRectangle(m.startBtn.x - 10.f * L.sx - cachedW, footY, cachedW, 30.f * L.sy);
        m.cancelBtn     = ofRectangle(m.openCachedBtn.x - 10.f * L.sx - 96.f * L.sx, footY, 96.f * L.sx, 30.f * L.sy);
    } else {
        m.openCachedBtn = ofRectangle();
        m.cancelBtn     = ofRectangle(m.startBtn.x - 10.f * L.sx - 96.f * L.sx, footY, 96.f * L.sx, 30.f * L.sy);
    }
    return m;
}

} // namespace

ImportModalHit hitTestImportModal(const Layout& L, const ShellState& st, const glm::vec2& pt) {
    if (!st.importModalOpen) return ImportModalHit::None;
    const bool hasCached   = !st.importMatchedClipId.empty();
    const bool hasSource   = !st.importSourceInput.empty();
    const bool showViewLog = !st.importJob.active && st.importJob.hasError && !st.importJob.logPath.empty();
    const ImportModalLayout ml = computeImportModalLayout(L, hasCached, showViewLog);
    if (!ml.modal.inside(pt.x, pt.y)) return ImportModalHit::Outside;
    if (ml.closeBtn.inside(pt.x, pt.y)) return ImportModalHit::Close;
    if (hasSource && ml.clearBtn.inside(pt.x, pt.y)) return ImportModalHit::ClearSource;
    if (ml.browseBtn.inside(pt.x, pt.y)) return ImportModalHit::BrowseFile;
    if (ml.pasteBtn.inside(pt.x, pt.y)) return ImportModalHit::PasteUrl;
    if (ml.scopeBtn[0].inside(pt.x, pt.y)) return ImportModalHit::ScopeFull;
    if (ml.scopeBtn[1].inside(pt.x, pt.y)) return ImportModalHit::ScopeQ1;
    if (ml.scopeBtn[2].inside(pt.x, pt.y)) return ImportModalHit::ScopePreview;
    if (showViewLog && ml.viewLogBtn.inside(pt.x, pt.y)) return ImportModalHit::ViewLog;
    if (hasCached && ml.openCachedBtn.inside(pt.x, pt.y)) return ImportModalHit::OpenCached;
    if (ml.cancelBtn.inside(pt.x, pt.y)) return ImportModalHit::Cancel;
    if (ml.startBtn.inside(pt.x, pt.y)) return ImportModalHit::StartAnalyze;
    return ImportModalHit::None;
}

void drawTopBar(const Layout& L, const ShellState& st) {
    const Palette& p  = pal();
    const float    cy = L.topBar.y + L.topBar.height * 0.5f;
    const float    sc = std::min(L.sx, L.sy);
    const float    x0 = L.contentLeft;

    ofFill();
    ofSetColor(p.panel);
    ofDrawRectangle(L.topBar);
    draw::hairlineH(L.topBar.x, L.topBar.getRight(), L.topBar.y, withAlpha(p.specular, 0.06f));

    float x = x0;
    const float markH = 14.f * L.sy;
    draw::roundedRect(ofRectangle(x - 8.f * L.sx, cy - markH * 0.5f, 3.f * sc, markH),
                      1.5f * sc, p.ball);
    textLeft(fonts().button13, st.appName, x, baselineForCenter(fonts().button13, st.appName, cy), p.text);
    x += textWidth(fonts().button13, st.appName) + 12.f * L.sx;

    if (!st.fileName.empty()) {
        draw::hairlineV(x, cy - 7.f * L.sy, cy + 7.f * L.sy, p.ruleStrong);
        const ofRectangle clipR = topBarClipPillRect(L, st);
        const bool multi = (st.clipCount > 1);
        const bool active = multi && st.clipMenuOpen;
        const bool hov    = multi && st.clipPillHovered;
        if (multi) {
            const ofColor bg  = active ? p.surfaceActive : (hov ? p.pillHover : p.pillBg);
            const ofColor brd = (active || hov) ? p.ruleStrong : p.rule;
            draw::roundedRect(clipR, 3.f * sc, bg, brd, 1.f);
        } else {
            draw::roundedRect(clipR, 3.f * sc, p.ink, p.rule, 1.f);
        }
        const std::string disp = formatClipPillText(st);
        const ofColor txtCol = multi
            ? ((active || hov) ? p.text : withAlpha(p.text, 0.88f))
            : p.muted;
        textLeft(fonts().mono12, disp, clipR.x + 7.f * L.sx,
                 baselineForCenter(fonts().mono12, disp, cy), txtCol);
        if (multi) {
            const float cx = clipR.getRight() - 9.f * L.sx;
            const float cw = 3.6f * sc;
            const float ch = 2.4f * sc;
            ofFill();
            ofSetColor((active || hov) ? p.text : p.muted);
            if (active) {
                ofDrawTriangle(cx - cw, cy + ch, cx + cw, cy + ch, cx, cy - ch);
            } else {
                ofDrawTriangle(cx - cw, cy - ch, cx + cw, cy - ch, cx, cy + ch);
            }
        }
        x = clipR.getRight() + 10.f * L.sx;
    }

    const ofRectangle impR = topBarImportRect(L, st);
    const bool impAct = st.importModalOpen;
    if (impAct || st.importButtonHovered) {
        draw::roundedRect(impR, 2.f * sc, impAct ? p.surfaceActive : p.pillHover,
                          impAct ? p.ruleStrong : ofColor(0, 0, 0, 0), 1.f);
    }
    textCenter(fonts().section11, "+ IMPORT", impR.x + impR.width * 0.5f,
               baselineForCenter(fonts().section11, "+ IMPORT", cy),
               (impAct || st.importButtonHovered) ? p.text : p.muted);
    x = impR.getRight() + 14.f * L.sx;

    // Compact inline background import status (never obscures video or collides with timecode/help)
    if (st.importJob.active) {
        const float barW = topBarImportProgressBarWidth(L, st);
        if (barW >= 24.f * L.sx) {
            const std::string stageStr = st.importJob.stage.empty() ? "ANALYZING" : st.importJob.stage;
            const std::string pctStr = std::to_string(static_cast<int>(std::lround(ofClamp(st.importJob.percent, 0.f, 100.f)))) + "%";
            std::string rawLbl = stageStr + " " + pctStr;
            if (std::isfinite(st.importJob.elapsedSec) && st.importJob.elapsedSec >= 0.5) {
                rawLbl += " " + std::string(kMiddle) + " " + formatClockDuration(st.importJob.elapsedSec);
            }
            if (std::isfinite(st.importJob.etaSec) && st.importJob.etaSec >= 0.0) {
                rawLbl += " " + std::string(kMiddle) + " ETA " + formatClockDuration(st.importJob.etaSec);
            }
            const std::string lbl = truncateToWidth(fonts().section11, rawLbl, barW);
            if (!lbl.empty()) {
                textLeft(fonts().section11, lbl, x, baselineForCenter(fonts().section11, lbl, cy - 4.f * L.sy), p.text);
            }
            const float barY = cy + 6.f * L.sy;
            ofFill();
            ofSetColor(p.track);
            ofDrawRectangle(x, barY, barW, 2.f * L.sy);
            ofSetColor(p.accentUi);
            ofDrawRectangle(x, barY, barW * ofClamp(st.importJob.percent / 100.f, 0.f, 1.f), 2.f * L.sy);

            const ofRectangle cR = topBarImportCancelRect(L, st);
            if (cR.width > 0.f) {
                draw::roundedRect(cR, 2.f * sc, st.importCancelHovered ? p.pillHover : p.pillBg, p.rule, 1.f);
                textCenter(fonts().section11, "X", cR.x + cR.width * 0.5f,
                           baselineForCenter(fonts().section11, "X", cR.y + cR.height * 0.5f),
                           st.importCancelHovered ? p.danger : p.muted);
            }
        }
    } else if (st.importJob.hasError) {
        const TopBarImportErrorLayout el = computeTopBarImportErrorLayout(L, st);
        if (el.valid) {
            draw::roundedRect(el.pillRect, 2.f * sc, withAlpha(p.danger, 0.14f), withAlpha(p.danger, 0.65f), 1.f);
            const std::string errLbl = truncateToWidth(fonts().section11, "IMPORT FAILED",
                                                       std::max(10.f, el.pillRect.width - 10.f * L.sx));
            if (!errLbl.empty()) {
                textCenter(fonts().section11, errLbl, el.pillRect.x + el.pillRect.width * 0.5f,
                           baselineForCenter(fonts().section11, errLbl, cy), p.danger);
            }
            if (el.logBtn.width > 0.f) {
                draw::roundedRect(el.logBtn, 2.f * sc,
                                  st.importLogHovered ? p.pillHover : p.pillBg,
                                  st.importLogHovered ? p.ruleStrong : p.rule, 1.f);
                textCenter(fonts().section11, "VIEW LOG", el.logBtn.x + el.logBtn.width * 0.5f,
                           baselineForCenter(fonts().section11, "VIEW LOG", cy),
                           st.importLogHovered ? p.text : p.muted);
            }
            draw::roundedRect(el.dismissBtn, 2.f * sc,
                              st.importErrorDismissHovered ? p.pillHover : p.pillBg, p.rule, 1.f);
            textCenter(fonts().section11, "X", el.dismissBtn.x + el.dismissBtn.width * 0.5f,
                       baselineForCenter(fonts().section11, "X", cy),
                       st.importErrorDismissHovered ? p.danger : p.muted);
        }
    } else if (!st.statusToast.empty()) {
        const ofRectangle toastR = topBarToastRect(L, st);
        if (toastR.width > 0.f) {
            const float padX = st.savedPngPath.empty() ? 2.f * L.sx : 8.f * L.sx;
            const std::string rawLbl = formatTopBarToastText(st);
            const std::string lbl = truncateToWidth(fonts().section11, rawLbl,
                                                    std::max(10.f, toastR.width - 2.f * padX));
            if (!lbl.empty()) {
                if (!st.savedPngPath.empty()) {
                    const ofColor bg = st.statusToastHovered ? p.pillHover : p.pillBg;
                    const ofColor br = st.statusToastHovered ? p.calibOk : withAlpha(p.calibOk, 0.45f);
                    draw::roundedRect(toastR, 2.f * sc, bg, br, 1.f);
                    textCenter(fonts().section11, lbl, toastR.x + toastR.width * 0.5f,
                               baselineForCenter(fonts().section11, lbl, cy),
                               st.statusToastHovered ? p.text : p.calibOk);
                } else {
                    textLeft(fonts().section11, lbl, toastR.x,
                             baselineForCenter(fonts().section11, lbl, cy), p.calibOk);
                }
            }
        }
    }

    static const std::string kTimeSep = " / ";
    const std::string pos = fmtTimecode(st.timeSec, st.fps);
    const std::string dur = fmtTimecode(st.durationSec, st.fps);
    const float       posW  = textWidth(fonts().mono12, pos);
    const float       sepW  = textWidth(fonts().mono12, kTimeSep);
    const float       durW  = textWidth(fonts().mono12, dur);
    const ofRectangle helpR = topBarHelpRect(L);
    const float       tcPadX = 9.f * L.sx;
    const float       tcW    = posW + sepW + durW + 2.f * tcPadX;
    const float       tcH    = 24.f * L.sy;
    const ofRectangle tcR((helpR.x - 12.f * L.sx) - tcW, cy - tcH * 0.5f, tcW, tcH);
    draw::roundedRect(tcR, 3.f * sc, p.ink, p.rule, 1.f);
    const float       right = tcR.getRight() - tcPadX;
    const float       by = baselineForCenter(fonts().mono12, pos, cy);

    textRight(fonts().mono12, dur, right, by, p.muted);
    textRight(fonts().mono12, kTimeSep, right - durW, by, withAlpha(p.muted, 0.72f));
    textRight(fonts().mono12, pos, right - durW - sepW, by, p.text);

    const bool hActive = st.helpOverlayOpen;
    const bool hHover  = st.helpButtonHovered;
    draw::roundedRect(helpR, 3.f * sc,
                      hActive ? p.surfaceActive : (hHover ? p.pillHover : p.pillBg),
                      (hActive || hHover) ? p.ruleStrong : p.rule, 1.f);
    textCenter(fonts().button13, "?", helpR.x + helpR.width * 0.5f,
               baselineForCenter(fonts().button13, "?", helpR.y + helpR.height * 0.5f),
               (hActive || hHover) ? p.text : p.muted);

    draw::hairlineH(L.topBar.x, L.topBar.getRight(), L.topBar.getBottom() - 1.f, p.rule);
}

void drawVideoPanel(const Layout& L, const ShellState& st, const FrameTracks* frame, bool hasFrame) {
    (void)st;
    const Palette& p  = pal();
    const ofRectangle lb = videoLetterboxRect(L);

    ofFill();
    ofSetColor(p.ink);
    ofDrawRectangle(lb);

    // Frame contents (synthetic data): player bounding boxes + IDs
    if (hasFrame && frame != nullptr) {
        const float sx = lb.width / 1920.f;
        const float sy = lb.height / 1080.f;
        for (const Track& tr : frame->tracks) {
            if (tr.lostSec > 2.f) continue;   // Lost tracks have no box in the video view
            const ofColor c = teamColor(tr.team);
            // Off-screen players: clip box to the letterbox rect (represents visible frame bounds)
            float bx = lb.x + tr.box.x * sx;
            float by = lb.y + tr.box.y * sy;
            float bw = tr.box.width * sx;
            float bh = tr.box.height * sy;
            const float x1 = std::min(bx + bw, lb.getRight());
            const float y1 = std::min(by + bh, lb.getBottom());
            bx = std::max(bx, lb.x);
            by = std::max(by, lb.y);
            bw = x1 - bx;
            bh = y1 - by;
            if (bw < 6.f || bh < 10.f) continue;   // Completely outside the frame

            ofNoFill();
            ofSetLineWidth(tr.occluded ? 1.f : 1.5f);
            ofSetColor(tr.occluded ? withAlpha(p.warn, 0.9f) : withAlpha(c, 0.9f));
            ofDrawRectangle(bx, by, bw, bh);
            ofSetLineWidth(1.f);
            ofFill();

            // Video overlay label (13px SemiBold, 4px above box)
            if (by - 4.f < lb.y + 12.f) continue;   // Skip when flush with top edge to avoid clipping outside frame
            const std::string label = (tr.playerIndex >= 0) ? std::to_string(tr.playerIndex)
                                                            : std::to_string(tr.id);
            textLeft(fonts().button13, label, bx + 2.f, by - 4.f, withAlpha(p.text, 0.95f));
        }

        // Corner badge: no video decoder in this view, rendering synthetic overlay
        const std::string tag = "1920 " + std::string(kTimes) + " 1080 " + std::string(kMiddle) + " synthetic overlay";
        textRight(fonts().section11, tag, lb.getRight() - 12.f, lb.getBottom() - 10.f,
                  withAlpha(p.muted, 0.75f));
    }

    ofNoFill();
    ofSetLineWidth(1.f);
    ofSetColor(p.rule);
    ofDrawRectangle(lb);
    ofFill();

    // Empty-state English prompt when no frame is loaded (sec. 9: never "Please wait")
    if (!hasFrame) {
        const std::string msg = "DROP A VIDEO, OR PRESS O";
        textCenter(fonts().section11, msg, lb.x + lb.width * 0.5f, lb.y + lb.height * 0.5f, p.muted);
    }
}

void drawRealVideoPanel(const Layout& L, const ShellState& st, const RealVideoView& view) {
    const Palette&     p = pal();
    const ofRectangle& v = L.video;
    ofFill();
    ofSetColor(p.videoBg);
    ofDrawRectangle(v);

    // 16:9 letterbox: video frame is never stretched
    const ofRectangle lb = videoLetterboxRect(L);

    if (view.videoImg && view.videoImg->isAllocated()) {
        const bool        zoomed   = std::isfinite(view.videoZoom) && view.videoZoom > 1.01f;
        const ofRectangle contentR = videoContentRect(L, view.videoZoom, view.videoPanNorm);

        struct ScissorGuard {
            bool      active = false;
            GLboolean prevOn = GL_FALSE;
            GLint     prevBox[4] = {0, 0, 0, 0};

            ScissorGuard(bool enable, const Layout& lay, const ofRectangle& clipR) {
                if (!enable) return;
                active = true;
                prevOn = glIsEnabled(GL_SCISSOR_TEST);
                glGetIntegerv(GL_SCISSOR_BOX, prevBox);
                GLint vp[4] = {0, 0, 0, 0};
                glGetIntegerv(GL_VIEWPORT, vp);
                GLint fb = 0;
                glGetIntegerv(GL_FRAMEBUFFER_BINDING, &fb);
                const float sxVp = (lay.width > 0.f && vp[2] > 0) ? (static_cast<float>(vp[2]) / lay.width) : 1.f;
                const float syVp = (lay.height > 0.f && vp[3] > 0) ? (static_cast<float>(vp[3]) / lay.height) : 1.f;
                const GLint leftPx  = static_cast<GLint>(std::floor(clipR.x * sxVp));
                const GLint rightPx = static_cast<GLint>(std::ceil(clipR.getRight() * sxVp));
                const GLint topPx   = static_cast<GLint>(std::floor(clipR.y * syVp));
                const GLint botPx   = static_cast<GLint>(std::ceil(clipR.getBottom() * syVp));
                const GLint scX     = vp[0] + leftPx;
                const GLint scY     = (fb == 0) ? (vp[1] + (vp[3] - botPx)) : (vp[1] + topPx);
                const GLsizei scW   = static_cast<GLsizei>(std::max<GLint>(0, rightPx - leftPx));
                const GLsizei scH   = static_cast<GLsizei>(std::max<GLint>(0, botPx - topPx));
                glEnable(GL_SCISSOR_TEST);
                glScissor(scX, scY, scW, scH);
            }

            ~ScissorGuard() {
                if (!active) return;
                glScissor(prevBox[0], prevBox[1], prevBox[2], prevBox[3]);
                if (!prevOn) {
                    glDisable(GL_SCISSOR_TEST);
                }
            }
        };

        {
            ScissorGuard scissorGuard(zoomed, L, lb);

            ofSetColor(255);
            view.videoImg->draw(contentR);
            const float imgW = std::max(1.f, static_cast<float>(view.videoImg->getWidth()));
            const float imgH = std::max(1.f, static_cast<float>(view.videoImg->getHeight()));
            const float sx   = contentR.width / imgW;
            const float sy   = contentR.height / imgH;

            const ofRectangle floorClip = lb;
            const bool canProjectFloor =
                view.calibTrusted && view.courtModel != nullptr && view.courtModel->isCalibrated();
            auto videoProj = [&](const glm::vec2& m) -> glm::vec2 {
                const glm::vec2 px = view.courtModel->courtToImage(m);
                if (!floor_fx::isSaneScreenPt(px)) return glm::vec2(std::numeric_limits<float>::quiet_NaN());
                return glm::vec2(contentR.x + px.x * sx, contentR.y + px.y * sy);
            };
            ofRectangle floorBounds;
            bool        hasFloorBounds = false;
            struct FloorBadge {
                glm::vec2   pos;
                std::string text;
                ofColor     accent;
            };
            std::vector<FloorBadge> floorBadges;
            std::unordered_set<int> playersWithCourtHalo;
            const FloorTunerParams  tp = view.tuner.sanitized();

            if (canProjectFloor && view.showOverlay && view.showMatchups &&
                view.matchups != nullptr && !view.matchups->empty()) {
                const Team offTeam = view.matchups->front().offenseTeam;
                const Team defTeam = (offTeam == Team::A) ? Team::B
                                                          : ((offTeam == Team::B) ? Team::A : Team::Unknown);
                const ofColor defCol = teamColor(defTeam, st.teamBranding);

                std::vector<glm::vec2>  defenderPositions;
                std::unordered_set<int> seenDefenders;
                if (defTeam != Team::Unknown && view.displayFrame != nullptr) {
                    for (const Track& tr : view.displayFrame->tracks) {
                        if (tr.team != defTeam) continue;
                        if (!tr.onCourt && !tr.replayEstimated) continue;
                        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
                        const int sid = tr.selectionId();
                        if (sid >= 0 && !seenDefenders.insert(sid).second) continue;
                        defenderPositions.push_back(tr.courtM);
                    }
                }
                if (defenderPositions.empty()) {
                    for (const MatchupLink& lk : *view.matchups) {
                        if (!std::isfinite(lk.defenseM.x) || !std::isfinite(lk.defenseM.y)) continue;
                        if (lk.defenseId >= 0 && !seenDefenders.insert(lk.defenseId).second) continue;
                        defenderPositions.push_back(lk.defenseM);
                    }
                }

                for (const glm::vec2& defM : defenderPositions) {
                    const std::vector<glm::vec2> poly =
                        floor_fx::projectCourtCirclePoly(defM, tp.guardContestRadiusM, floorClip, videoProj, floor_fx::kFloorZoneSegments);
                    if (poly.size() < 3u) continue;
                    ofFill();
                    ofSetColor(withAlpha(defCol, tp.scaleAlpha(0.08f)));
                    draw::fillPolygon(poly);
                    ofSetColor(withAlpha(defCol, tp.scaleAlpha(0.44f)));
                    draw::dashedPolygon(poly, 6.f * L.sx, 4.f * L.sx, floorClip, 1.25f * L.sx * tp.chalkWidthScale);
                    floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, poly, 4.f * L.sx);
                }

                for (const MatchupLink& lk : *view.matchups) {
                    if (!lk.openLook) continue;
                    if (!std::isfinite(lk.offenseM.x) || !std::isfinite(lk.offenseM.y)) continue;
                    const std::vector<glm::vec2> outerPoly =
                        floor_fx::projectCourtCirclePoly(lk.offenseM, tp.openCatchOuterM, floorClip, videoProj, floor_fx::kFloorZoneSegments);
                    const std::vector<glm::vec2> innerPoly =
                        floor_fx::projectCourtCirclePoly(lk.offenseM, tp.openCatchInnerM(), floorClip, videoProj, floor_fx::kFloorZoneSegments);
                    if (outerPoly.size() >= 3u) {
                        ofFill();
                        ofSetColor(withAlpha(p.calibOk, tp.scaleAlpha(0.16f)));
                        draw::fillPolygon(outerPoly);
                        strokeFloorPolygon(outerPoly, withAlpha(p.calibOk, tp.scaleAlpha(0.90f)), 2.0f * L.sx * tp.chalkWidthScale,
                                           withAlpha(p.ink, tp.scaleAlpha(0.72f)), 2.2f * L.sx * tp.chalkWidthScale);
                        floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, outerPoly, 6.f * L.sx);
                        if (lk.offenseId >= 0) {
                            playersWithCourtHalo.insert(lk.offenseId);
                        }
                    }
                    if (innerPoly.size() >= 3u) {
                        strokeFloorPolygon(innerPoly, withAlpha(p.calibOk, tp.scaleAlpha(0.55f)), 1.2f * L.sx * tp.chalkWidthScale);
                        floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, innerPoly, 4.f * L.sx);
                    }
                    if (std::isfinite(lk.defenseM.x) && std::isfinite(lk.defenseM.y)) {
                        drawFloorDashedLine(lk.offenseM, lk.defenseM, 0.45f, 0.35f, floorClip, videoProj,
                                            withAlpha(p.calibOk, tp.scaleAlpha(0.58f)), 1.4f * L.sx * tp.chalkWidthScale,
                                            withAlpha(p.ink, tp.scaleAlpha(0.52f)), 1.8f * L.sx * tp.chalkWidthScale,
                                            floorBounds, hasFloorBounds, 4.f * L.sx);
                    }
                    const glm::vec2 offFoot = videoProj(lk.offenseM);
                    if (floor_fx::isSaneScreenPt(offFoot) && floorClip.inside(offFoot.x, offFoot.y)) {
                        floorBadges.push_back({offFoot + glm::vec2(0.f, 18.f * L.sy),
                                               "OPEN " + fmtMeters(lk.distM) + "m", p.calibOk});
                    }
                }
            }

            if (canProjectFloor && view.whatIfOverrides != nullptr && !view.whatIfOverrides->empty()) {
                for (const WhatIfOverride& ov : *view.whatIfOverrides) {
                    const std::vector<glm::vec2> ghostPoly =
                        floor_fx::projectCourtCirclePoly(ov.originalM, floor_fx::kWhatIfGhostM, floorClip, videoProj, floor_fx::kFloorZoneSegments);
                    if (ghostPoly.size() >= 3u) {
                        ofFill();
                        ofSetColor(withAlpha(p.text, tp.scaleAlpha(0.08f)));
                        draw::fillPolygon(ghostPoly);
                        strokeFloorPolygon(ghostPoly, withAlpha(p.muted, tp.scaleAlpha(0.65f)), 1.4f * L.sx * tp.chalkWidthScale,
                                           withAlpha(p.ink, tp.scaleAlpha(0.50f)), 1.6f * L.sx * tp.chalkWidthScale);
                        floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, ghostPoly, 4.f * L.sx);
                    }
                    const std::vector<glm::vec2> targetPoly =
                        floor_fx::projectCourtCirclePoly(ov.editedM, floor_fx::kWhatIfTargetM, floorClip, videoProj, floor_fx::kFloorZoneSegments);
                    if (targetPoly.size() >= 3u) {
                        ofFill();
                        ofSetColor(withAlpha(p.warn, tp.scaleAlpha(0.16f)));
                        draw::fillPolygon(targetPoly);
                        strokeFloorPolygon(targetPoly, withAlpha(p.warn, tp.scaleAlpha(0.92f)), 2.0f * L.sx * tp.chalkWidthScale,
                                           withAlpha(p.ink, tp.scaleAlpha(0.72f)), 2.2f * L.sx * tp.chalkWidthScale);
                        floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, targetPoly, 6.f * L.sx);
                    }
                    drawFloorDashedLine(ov.originalM, ov.editedM, 0.45f, 0.30f, floorClip, videoProj,
                                        withAlpha(p.warn, tp.scaleAlpha(0.92f)), 2.0f * L.sx * tp.chalkWidthScale,
                                        withAlpha(p.ink, tp.scaleAlpha(0.75f)), 2.2f * L.sx * tp.chalkWidthScale,
                                        floorBounds, hasFloorBounds, 5.f * L.sx);
                }
            }

            if (canProjectFloor && view.displayFrame != nullptr &&
                view.selectedTrack >= 0 && view.secondaryTrack >= 0 &&
                view.selectedTrack != view.secondaryTrack) {
                const Track* trA = findTrackWithFiniteCourtM(*view.displayFrame, view.selectedTrack);
                const Track* trB = findTrackWithFiniteCourtM(*view.displayFrame, view.secondaryTrack);
                if (trA != nullptr && trB != nullptr) {
                    const float distM = glm::distance(trA->courtM, trB->courtM);
                    if (std::isfinite(distM)) {
                        const ofColor linkCol = (distM >= tp.openSpacingDistM) ? p.calibOk
                                                                               : ((distM <= floor_fx::kScreenCloseDistM) ? p.warn : p.text);
                        bool drewPair = false;
                        const std::vector<glm::vec2> ringA =
                            floor_fx::projectCourtCirclePoly(trA->courtM, floor_fx::kFocusFootRingM, floorClip, videoProj, floor_fx::kFloorZoneSegments);
                        if (ringA.size() >= 3u) {
                            drewPair = true;
                            ofFill();
                            ofSetColor(withAlpha(linkCol, tp.scaleAlpha(0.16f)));
                            draw::fillPolygon(ringA);
                            strokeFloorPolygon(ringA, withAlpha(linkCol, tp.scaleAlpha(0.92f)), 1.8f * L.sx * tp.chalkWidthScale,
                                               withAlpha(p.ink, tp.scaleAlpha(0.72f)), 2.0f * L.sx * tp.chalkWidthScale);
                            floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, ringA, 5.f * L.sx);
                            playersWithCourtHalo.insert(view.selectedTrack);
                        }
                        const std::vector<glm::vec2> ringB =
                            floor_fx::projectCourtCirclePoly(trB->courtM, floor_fx::kFocusFootRingM, floorClip, videoProj, floor_fx::kFloorZoneSegments);
                        if (ringB.size() >= 3u) {
                            drewPair = true;
                            ofFill();
                            ofSetColor(withAlpha(linkCol, tp.scaleAlpha(0.16f)));
                            draw::fillPolygon(ringB);
                            strokeFloorPolygon(ringB, withAlpha(linkCol, tp.scaleAlpha(0.92f)), 1.8f * L.sx * tp.chalkWidthScale,
                                               withAlpha(p.ink, tp.scaleAlpha(0.72f)), 2.0f * L.sx * tp.chalkWidthScale);
                            floor_fx::growFloorBoundsPoly(floorBounds, hasFloorBounds, ringB, 5.f * L.sx);
                            playersWithCourtHalo.insert(view.secondaryTrack);
                        }
                        if (drawFloorDashedLine(trA->courtM, trB->courtM, 0.50f, 0.32f, floorClip, videoProj,
                                                withAlpha(linkCol, tp.scaleAlpha(0.95f)), 2.2f * L.sx * tp.chalkWidthScale,
                                                withAlpha(p.ink, tp.scaleAlpha(0.78f)), 2.4f * L.sx * tp.chalkWidthScale,
                                                floorBounds, hasFloorBounds, 6.f * L.sx)) {
                            drewPair = true;
                        }
                        const glm::vec2 midPt = videoProj((trA->courtM + trB->courtM) * 0.5f);
                        if (floor_fx::isSaneScreenPt(midPt) && (drewPair || floorClip.inside(midPt.x, midPt.y))) {
                            floorBadges.push_back({midPt, fmtMeters(distM) + "m", linkCol});
                        }
                    }
                }
            }

            if (canProjectFloor && view.chalkboard != nullptr) {
                ofRectangle chalkBounds;
                view.chalkboard->drawOnVideoFloor(contentR, imgW, imgH,
                                                  *view.courtModel, view.frameIndex, st.teamBranding, L.sx,
                                                  view.displayFrame, &chalkBounds, &tp);
                unionFloorBounds(floorBounds, hasFloorBounds, chalkBounds);
            }

            if (hasFloorBounds && view.displayFrame != nullptr) {
                drawForegroundLegPatches(*view.videoImg, *view.displayFrame, view.rawFrame,
                                         contentR, floorClip, floorBounds,
                                         tp.legOcclusionAlpha, tp.legColorDistSqThresh());
            }

            if (!floorBadges.empty()) {
                const float sc     = std::min(L.sx, L.sy);
                const float padX   = 7.f * L.sx;
                const float bh     = 18.f * L.sy;
                const float margin = 4.f * L.sx;
                for (const FloorBadge& b : floorBadges) {
                    if (b.text.empty() || !floor_fx::isSaneScreenPt(b.pos)) continue;
                    const float tw   = textWidth(fonts().mono12, b.text);
                    const float bw   = tw + 2.f * padX;
                    const float minX = floorClip.x + margin;
                    const float maxX = std::max(minX, floorClip.getRight() - bw - margin);
                    const float minY = floorClip.y + margin;
                    const float maxY = std::max(minY, floorClip.getBottom() - bh - margin);
                    const float bx   = std::clamp(b.pos.x - bw * 0.5f, minX, maxX);
                    const float by   = std::clamp(b.pos.y - bh * 0.5f, minY, maxY);
                    const ofRectangle br(bx, by, bw, bh);
                    draw::roundedRect(br, 3.f * sc, withAlpha(p.ink, 0.88f), withAlpha(b.accent, 0.80f), 1.f);
                    textCenter(fonts().mono12, b.text, br.x + br.width * 0.5f,
                               baselineForCenter(fonts().mono12, b.text, br.y + br.height * 0.5f),
                               b.accent);
                }
            }

        if (view.showOverlay) {
            if (view.rawFrame) {
                // Draw off-court detections (spectators/bench) as ultra-faint corner ticks so the arena stays clean.
                for (const Track& t : view.rawFrame->tracks) {
                    if (t.onCourt || !t.visible) continue;
                    const ofRectangle offR(contentR.x + t.box.x * sx, contentR.y + t.box.y * sy,
                                           t.box.width * sx, t.box.height * sy);
                    if (!offR.intersects(lb)) continue;
                    draw::cornerReticle(offR, 0.18f, withAlpha(p.offCourtBox, 26.f / 255.f), 1.f);
                }
            }

            if (view.displayFrame) {
                const float sc = std::min(L.sx, L.sy);
                // Draw corner-bracket reticles + floor-contact ellipses for visible players; draw foot markers for recovered positions.
                for (const Track& t : view.displayFrame->tracks) {
                    if (t.recoveredFoot) {
                        if (!std::isfinite(t.footPx.x) || !std::isfinite(t.footPx.y)) continue;
                        const glm::vec2 foot(contentR.x + t.footPx.x * sx, contentR.y + t.footPx.y * sy);
                        if (!lb.inside(foot.x, foot.y)) continue;
                        drawTeamMarker(foot, 5.f * L.sx, 1.5f * L.sx, t.team, st.teamBranding);
                        if (view.showLabels && !t.jerseyNumber.empty() && foot.y > lb.y + 14.f * L.sy) {
                            const float tw = textWidth(fonts().button13, t.jerseyNumber);
                            const float lx = std::clamp(foot.x + 8.f * L.sx,
                                                        lb.x + 2.f * L.sx,
                                                        std::max(lb.x + 2.f * L.sx, lb.getRight() - tw - 2.f * L.sx));
                            textLeft(fonts().button13, t.jerseyNumber, lx, foot.y - 4.f * L.sy, p.text);
                        }
                        continue;
                    }
                    if (!t.visible) continue;
                    const ofRectangle boxR(contentR.x + t.box.x * sx, contentR.y + t.box.y * sy,
                                           t.box.width * sx, t.box.height * sy);
                    if (!boxR.intersects(lb)) continue;
                    const ofColor c = teamColor(t.team, st.teamBranding);
                    const bool uncertain = t.occluded || t.positionEstimated;
                    const bool primaryFocused = t.selectionId() == view.selectedTrack;
                    const bool secondaryFocused = view.secondaryTrack >= 0 && t.selectionId() == view.secondaryTrack;
                    const bool focused = primaryFocused || secondaryFocused;
                    const bool hasAnyFocus = (view.selectedTrack >= 0 || view.secondaryTrack >= 0);
                    const float opacity = hasAnyFocus && !focused ? 0.35f : 0.95f;
                    const ofColor accent = secondaryFocused ? p.warn : c;

                    // Perspective ground-contact ring at foot point anchors player visually to floor.
                    if (playersWithCourtHalo.find(t.selectionId()) == playersWithCourtHalo.end() &&
                        std::isfinite(t.footPx.x) && std::isfinite(t.footPx.y)) {
                        const glm::vec2 foot(contentR.x + t.footPx.x * sx, contentR.y + t.footPx.y * sy);
                        if (lb.inside(foot.x, foot.y)) {
                            const float rx = std::clamp(boxR.width * 0.28f, 7.f * L.sx, 28.f * L.sx);
                            const float ry = rx * 0.36f;
                            draw::groundEllipse(foot, rx, ry,
                                                withAlpha(accent, focused ? 0.22f : (0.09f * opacity)),
                                                withAlpha(accent, focused ? 0.90f : (0.52f * opacity)),
                                                focused ? 1.8f : 1.2f);
                        }
                    }

                    if (focused) {
                        ofNoFill();
                        ofSetLineWidth(1.2f);
                        ofSetColor(withAlpha(accent, 0.45f));
                        ofDrawRectangle(boxR);
                        ofFill();
                        draw::cornerReticle(boxR, 0.24f, withAlpha(accent, 0.98f), 2.4f);
                        if (std::isfinite(t.footPx.x) && std::isfinite(t.footPx.y)) {
                            const glm::vec2 foot(contentR.x + t.footPx.x * sx, contentR.y + t.footPx.y * sy);
                            if (lb.inside(foot.x, foot.y)) {
                                drawTeamMarker(foot, 4.5f * L.sx, 1.4f * L.sx, t.team, st.teamBranding);
                            }
                        }
                    } else {
                        const float reticleAlpha = (uncertain || t.replayEstimated ? 0.58f : 0.86f) * opacity;
                        draw::cornerReticle(boxR, 0.22f, withAlpha(accent, reticleAlpha),
                                            uncertain ? 1.3f : 1.8f);
                    }

                    if (view.showLabels && t.box.y > 18.f && !t.jerseyNumber.empty()) {
                        const float tw = textWidth(fonts().button13, t.jerseyNumber);
                        const float pillW = tw + 13.f * L.sx;
                        const float pillH = 18.f * L.sy;
                        const float px = std::clamp(boxR.x + (boxR.width - pillW) * 0.5f,
                                                    lb.x + 2.f * L.sx,
                                                    std::max(lb.x + 2.f * L.sx, lb.getRight() - pillW - 2.f * L.sx));
                        const float py = boxR.y - pillH - 4.f * L.sy;
                        if (py + pillH >= lb.y && py <= lb.getBottom()) {
                            const ofRectangle pillR(px, py, pillW, pillH);
                            draw::roundedRect(pillR, 3.5f * sc, withAlpha(p.ink, 0.86f * opacity),
                                              withAlpha(accent, 0.65f * opacity), 1.f);
                            ofFill();
                            ofSetColor(withAlpha(accent, opacity));
                            ofDrawRectangle(px + 1.f * L.sx, py + 3.f * L.sy, 2.5f * L.sx,
                                            std::max(1.f, pillH - 6.f * L.sy));
                            textCenter(fonts().button13, t.jerseyNumber,
                                       px + 3.5f * L.sx + (pillW - 3.5f * L.sx) * 0.5f,
                                       baselineForCenter(fonts().button13, t.jerseyNumber, py + pillH * 0.5f),
                                       withAlpha(p.text, opacity));
                        }
                    }
                }
            }
            ofSetLineWidth(1.f);
            ofFill();
        }
        } // ScissorGuard restores GL_SCISSOR_TEST & GL_SCISSOR_BOX before unclipped HUD/badge/OSD.

        // Calibration status HUD (quiet flat bar by default; click or press I to expand)
        if (view.resultOk) {
            const float sc       = std::min(L.sx, L.sy);
            const bool good      = view.calibTrusted;
            const bool isCutaway = (view.calibMode == "cutaway");
            const bool expanded  = view.hudExpanded || !good;
            const ofColor c      = good ? p.calibOk : (isCutaway ? p.warn : p.calibLost);

            if (!expanded) {
                const std::string status = "CALIB OK";
                const std::string counts = std::string(teamCode(Team::A, st.teamBranding)) + " " +
                                           std::to_string(st.scoreA) + " " + std::string(kMiddle) + " " +
                                           std::string(teamCode(Team::B, st.teamBranding)) + " " +
                                           std::to_string(st.scoreB);
                const float stW   = textWidth(fonts().section11, status);
                const float cntW  = textWidth(fonts().mono12, counts);
                const float pillW = 20.f * L.sx + stW + 18.f * L.sx + cntW + 12.f * L.sx;
                const float pillH = 24.f * L.sy;
                const ofRectangle hudR(lb.x + 10.f * L.sx, lb.y + 10.f * L.sy, pillW, pillH);
                draw::roundedRect(hudR, 3.f * sc, withAlpha(p.ink, view.hudHovered ? 0.90f : 0.80f),
                                  view.hudHovered ? p.ruleStrong : withAlpha(p.ruleStrong, 0.80f), 1.f);
                draw::hairlineH(hudR.x + 3.f * sc, hudR.getRight() - 3.f * sc, hudR.y + 1.f,
                                withAlpha(p.specular, 0.08f));
                const float cy = hudR.y + hudR.height * 0.5f;
                draw::disc(hudR.x + 10.f * L.sx, cy, 4.6f * sc, withAlpha(c, 0.24f));
                draw::disc(hudR.x + 10.f * L.sx, cy, 2.8f * sc, c);
                textLeft(fonts().section11, status, hudR.x + 18.f * L.sx,
                         baselineForCenter(fonts().section11, status, cy), c);
                draw::hairlineV(hudR.x + 25.f * L.sx + stW, hudR.y + 6.f * L.sy,
                                hudR.getBottom() - 6.f * L.sy, p.ruleStrong);
                textLeft(fonts().mono12, counts, hudR.x + 33.f * L.sx + stW,
                         baselineForCenter(fonts().mono12, counts, cy), p.text);
            } else {
                std::string s = good ? "CALIB OK" : "CALIB LOST";
                if (isCutaway) {
                    s = "CUTAWAY";
                } else if (view.calibMode == "reference") {
                    s += " " + std::string(kMiddle) + " COURT LINES";
                } else {
                    s += "  IoU " + ofToString(view.calibScore, 2);
                    s += "  KP " + ofToString(view.calibKpRmsPx, 1) + "px";
                }
                s += "  T=" + ofToString(view.calibHeld) + "f";

                std::string s2 = "DET " + ofToString(view.detections) +
                                 "  " + std::string(kMiddle) + "  BOARD " + teamCode(Team::A, st.teamBranding) + " " +
                                 ofToString(st.scoreA) +
                                 " / " + teamCode(Team::B, st.teamBranding) + " " +
                                 ofToString(st.scoreB) +
                                 "  (MEAS " + ofToString(view.onCourt) + ")";
                std::string s3 = good || isCutaway
                                     ? std::string()
                                     : ("reason: " + view.calibReason);

                const float w1   = textWidth(fonts().section11, s) + 20.f * L.sx;
                const float w2   = textWidth(fonts().mono12, s2);
                const float w3   = s3.empty() ? 0.f : textWidth(fonts().mono12, s3);
                const float boxW = std::max(w1, std::max(w2, w3)) + 22.f * L.sx;
                const float boxH = (s3.empty() ? 44.f : 60.f) * L.sy;
                const ofRectangle hudR(lb.x + 10.f * L.sx, lb.y + 10.f * L.sy, boxW, boxH);
                draw::roundedRect(hudR, 2.f * sc, withAlpha(p.ink, 0.82f),
                                  view.hudHovered ? p.ruleStrong : p.rule, 1.f);

                const float row1Y = hudR.y + 14.f * L.sy;
                draw::disc(hudR.x + 11.f * L.sx, row1Y, 2.8f * sc, c);
                textLeft(fonts().section11, s, hudR.x + 20.f * L.sx,
                         baselineForCenter(fonts().section11, s, row1Y), c);
                textLeft(fonts().mono12, s2, hudR.x + 11.f * L.sx, hudR.y + 35.f * L.sy,
                         withAlpha(p.muted, 0.95f));
                if (!s3.empty()) {
                    textLeft(fonts().mono12, s3, hudR.x + 11.f * L.sx, hudR.y + 51.f * L.sy, c);
                }
            }
        }

        // Compact top-right video zoom reset badge (unclipped, shown only when zoomed > 1.01x)
        if (zoomed) {
            const ofRectangle zR = videoZoomBadgeRectForZoom(L, view.videoZoom);
            if (zR.width > 0.f) {
                const float sc  = std::min(L.sx, L.sy);
                const bool  hov = st.videoZoomResetHovered;
                draw::roundedRect(zR, 2.f * sc,
                                  hov ? withAlpha(p.pillHover, 0.94f) : withAlpha(p.ink, 0.78f),
                                  hov ? p.ruleStrong : withAlpha(p.rule, 0.85f), 1.f);
                char zBuf[32];
                std::snprintf(zBuf, sizeof(zBuf), "ZOOM %.1fx  [1x]",
                              static_cast<double>(std::clamp(view.videoZoom, 1.0f, 3.0f)));
                textCenter(fonts().mono12, zBuf, zR.x + zR.width * 0.5f,
                           baselineForCenter(fonts().mono12, zBuf, zR.y + zR.height * 0.5f),
                           hov ? p.warn : p.text);
            }
        }

        // Restrained achromatic micro-OSD (navigation & speed confirmation only, zero glow)
        if (!view.osdText.empty() && view.osdAlpha > 0.01f) {
            const float a  = ofClamp(view.osdAlpha, 0.f, 1.f);
            const float tw = textWidth(fonts().mono12, view.osdText);
            const float pw = tw + 18.f * L.sx;
            const float ph = 22.f * L.sy;
            const ofRectangle osdR(lb.x + (lb.width - pw) * 0.5f,
                                   lb.getBottom() - ph - 14.f * L.sy, pw, ph);
            draw::roundedRect(osdR, 2.f, withAlpha(p.ink, 0.80f * a),
                              withAlpha(p.rule, 0.90f * a), 1.f);
            textCenter(fonts().mono12, view.osdText, osdR.x + osdR.width * 0.5f,
                       baselineForCenter(fonts().mono12, view.osdText, osdR.y + osdR.height * 0.5f),
                       withAlpha(p.text, a));
        }
    }

    // Pure video letterbox matte at rest; surface ONLY active modal editing or focused selection
    const float topBandH = lb.y - v.y;
    const float botBandH = v.getBottom() - lb.getBottom();
    if (topBandH >= 32.f * L.sy) {
        const float cy = v.y + topBandH * 0.5f;
        if (view.chalkTool != ChalkTool::Off) {
            const char* tName = (view.chalkTool == ChalkTool::RunArrow)   ? "RUN" :
                                (view.chalkTool == ChalkTool::PassArrow)  ? "PASS" :
                                (view.chalkTool == ChalkTool::ScreenBar)  ? "SCREEN" : "ZONE";
            const std::string msg = view.calibTrusted
                ? (std::string("CHALK  ") + tName + "  " + std::string(kMiddle) +
                   "  Drag on court floor or 2D board")
                : (std::string("CHALK  ") + tName + "  " + std::string(kMiddle) +
                   "  Cutaway frame (seek to calibrated shot to draw on video)");
            textCenter(fonts().name12, msg, v.x + v.width * 0.5f,
                       baselineForCenter(fonts().name12, msg, cy),
                       view.calibTrusted ? p.text : p.warn);
        } else if (st.whatIfActive) {
            const std::string msg = "WHAT-IF ACTIVE  " + std::string(kMiddle) + "  Press 0 to reset";
            textCenter(fonts().mono12, msg, v.x + v.width * 0.5f,
                       baselineForCenter(fonts().mono12, msg, cy), p.warn);
        }
    }
    if (botBandH >= 32.f * L.sy) {
        const float cy = lb.getBottom() + botBandH * 0.5f;
        if (view.displayFrame != nullptr && view.selectedTrack >= 0) {
            auto fmtPlayer = [&](int sid) -> std::string {
                for (const Track& tr : view.displayFrame->tracks) {
                    if (tr.selectionId() != sid) continue;
                    std::string s = teamCode(tr.team, st.teamBranding);
                    if (!tr.jerseyNumber.empty()) {
                        s += " #" + tr.jerseyNumber;
                        const std::string rName = lookupRosterName(tr.team, tr.jerseyNumber,
                                                                   &st.rosterNamesA, &st.rosterNamesB);
                        if (!rName.empty()) s += " " + rName;
                    } else if (tr.playerIndex >= 0) {
                        s += " #" + std::to_string(tr.playerIndex);
                    } else {
                        s += " ID " + std::to_string(tr.id);
                    }
                    return s;
                }
                return "PLAYER";
            };
            std::string fmsg = "FOCUS  " + fmtPlayer(view.selectedTrack);
            if (view.secondaryTrack >= 0) {
                fmsg += "  vs  " + fmtPlayer(view.secondaryTrack);
            }
            const std::string shown = truncateToWidth(fonts().mono12, fmsg, std::max(80.f, v.width - 24.f * L.sx));
            textCenter(fonts().mono12, shown, v.x + v.width * 0.5f,
                       baselineForCenter(fonts().mono12, shown, cy), p.muted);
        } else if (!st.playing && !view.analysing && view.chalkTool == ChalkTool::Off &&
                   !st.whatIfActive && view.selectedTrack < 0 && view.secondaryTrack < 0) {
            const std::string hint = "PAUSED  " + std::string(kMiddle) +
                                     "  Drag player on 2D board for What-If  " + std::string(kMiddle) +
                                     "  Shift+Click 2nd for Matchup";
            const std::string shown = truncateToWidth(fonts().name12, hint, std::max(80.f, v.width - 24.f * L.sx));
            textCenter(fonts().name12, shown, v.x + v.width * 0.5f,
                       baselineForCenter(fonts().name12, shown, cy), withAlpha(p.muted, 0.78f));
        }
    }

    if (view.analysing) {
        const float sc = std::min(L.sx, L.sy);
        const float pr = ofClamp(view.progress, 0.f, 1.f);
        const float bx = lb.x + 12.f * L.sx;
        const float by = lb.getBottom() - 22.f * L.sy;
        const float bw = std::max(1.f, lb.width - 24.f * L.sx);
        const float bh = 5.f * L.sy;
        draw::roundedRect(ofRectangle(bx, by, bw, bh), 2.5f * sc, p.pillBg, withAlpha(p.ruleStrong, 0.40f), 1.f);
        draw::roundedRect(ofRectangle(bx, by, bw * pr, bh), 2.5f * sc, p.accentUi);
        const std::string msg = "ANALYSING " + ofToString(view.analysedCount) + " / " +
                                ofToString(view.totalFrames) + "  " + ofToString(pr * 100.f, 0) + "%";
        textLeft(fonts().mono12, msg, bx, by - 6.f * L.sy, withAlpha(p.text, 0.92f));
    }

    ofNoFill();
    ofSetColor(p.ruleStrong);
    ofDrawRectangle(lb);
    ofFill();
    draw::hairlineH(lb.x + 1.f, lb.getRight() - 1.f, lb.y + 1.f, withAlpha(p.specular, 0.06f));
}

void drawRoundHeader(const Layout& L, const ShellState& st, int validA, int validB) {
    const Palette& p  = pal();
    const ofRectangle& h = L.roundHeader;
    const float x = h.x + L.insetX;

    ofFill();
    ofSetColor(p.panelElevated);
    ofDrawRectangle(h);
    draw::hairlineH(h.x, h.getRight(), h.y, withAlpha(p.specular, 0.06f));
    draw::hairlineH(h.x, h.getRight(), h.getBottom() - 1.f, p.rule);

    // POSS 03 / 12 (real footage displays logical possession or DEAD BALL / CUTAWAY)
    const bool useRealSegs = st.realClip && !st.segments.empty();
    const TacticalSegment* curSeg =
        (useRealSegs && st.activeSegment >= 0 && st.activeSegment < static_cast<int>(st.segments.size()))
            ? &st.segments[static_cast<std::size_t>(st.activeSegment)]
            : nullptr;
    const char* title = useRealSegs
                            ? (curSeg == nullptr
                                   ? "CUTAWAY"
                                   : (curSeg->kind == SegmentKind::DeadBall ? "DEAD BALL" : "POSS"))
                            : (st.realClip ? "SEGMENT" : "POSSESSION");
    textTracked(fonts().section11, title, x, h.y + 13.f * L.sy, type::kSection * kSectionTracking * L.sx,
                p.muted);
    const float titleW = textWidth(fonts().section11, title) +
                         type::kSection * kSectionTracking * static_cast<float>(std::strlen(title)) * L.sx;
    if (useRealSegs) {
        if (curSeg != nullptr && curSeg->kind != SegmentKind::DeadBall) {
            const int totPoss = totalPossessions(st.segments);
            const int curNo   = (curSeg->possessionId > 0) ? curSeg->possessionId : (curSeg->index + 1);
            const int totNo   = (totPoss > 0) ? totPoss : static_cast<int>(st.segments.size());
            const std::string rn = padTwoDigits(curNo) + " / " + padTwoDigits(totNo);
            const float rnX = x + titleW + 10.f * L.sx;
            textLeft(fonts().mono12, rn, rnX, h.y + 13.f * L.sy, p.text);
            if (curSeg->offenseTeam != Team::Unknown) {
                const char* tag  = segmentKindTag(curSeg->kind);
                const char* role = (tag[0] != '\0') ? tag : "OFF";
                const std::string offLbl = std::string(teamCode(curSeg->offenseTeam, st.teamBranding)) + " " + role;
                const ofColor offCol = teamColor(curSeg->offenseTeam, st.teamBranding);
                const float sc = std::min(L.sx, L.sy);
                const float px = rnX + textWidth(fonts().mono12, rn) + 10.f * L.sx;
                const float cy = h.y + 9.5f * L.sy;
                const float pillW = textWidth(fonts().section11, offLbl) + 18.f * sc;
                const float pillH = 14.f * L.sy;
                draw::roundedRect(ofRectangle(px, cy - pillH * 0.5f, pillW, pillH), 2.5f * sc,
                                  withAlpha(offCol, 0.16f), withAlpha(offCol, 0.52f), 1.f);
                draw::disc(px + 6.5f * sc, cy, 2.5f * sc, offCol);
                textLeft(fonts().section11, offLbl, px + 12.f * sc,
                         baselineForCenter(fonts().section11, offLbl, cy), p.text);
            }
        }
    } else {
        const std::string rn = padTwoDigits(st.roundNo) + " / " + padTwoDigits(st.roundTotal);
        textLeft(fonts().mono12, rn, x + titleW + 10.f * L.sx, h.y + 13.f * L.sy, p.text);
    }

    if (st.teamBranding.a && st.teamBranding.b) {
        drawBrandedTeams(L, st, validA, validB);
        return;
    }

    // * A OFFENSE / * B DEFENSE -- roles flip with possession
    const bool aOnOffense = (st.possession == 'A');
    struct TeamLine {
        Team        team;
        const char* letter;
        const char* role;
        float       baselineRel;
        int         validCount;
    };
    const TeamLine lines[2] = {
        {Team::A, "A", st.realClip ? "ON COURT" : (aOnOffense ? "OFFENSE" : "DEFENSE"), 27.f, validA},
        {Team::B, "B", st.realClip ? "ON COURT" : (aOnOffense ? "DEFENSE" : "OFFENSE"), 39.f, validB}};

    for (const TeamLine& tl : lines) {
        const float by = h.y + tl.baselineRel * L.sy;
        draw::disc(x + 3.f * L.sx, by - 4.f * L.sy, 3.5f * L.sx, teamColor(tl.team, st.teamBranding));
        const float lx = x + 12.f * L.sx;
        textLeft(fonts().name12, tl.letter, lx, by, p.text);
        const float roleX = lx + textWidth(fonts().name12, tl.letter) + 8.f * L.sx;
        textLeft(fonts().name12, tl.role, roleX, by, p.muted);

        const std::string cnt = std::to_string(tl.validCount) + " / 5";
        textRight(fonts().mono12, cnt, h.getRight() - L.insetX, by, p.muted);
    }
}

void drawTimeline(const Layout& L, const ShellState& st) {
    const Palette& p = pal();

    ofFill();
    ofSetColor(p.panel);
    ofDrawRectangle(L.timeline);
    draw::hairlineH(L.timeline.x, L.timeline.getRight(), L.timeline.y, p.rule);
    draw::hairlineH(L.timeline.x, L.timeline.getRight(), L.timeline.y + 1.f, withAlpha(p.specular, 0.05f));

    const bool        longMode = st.isLongTimeline();
    const ofRectangle strip    = timelineActiveStripRect(L, st);
    const float       cy       = strip.y + strip.height * 0.5f;
    const float       sc       = std::min(L.sx, L.sy);

    if (longMode) {
        const double totalDur = std::max(1e-3, st.durationSec);
        const double v0       = st.viewStartSec;
        const double v1       = (st.viewEndSec > v0 + 1e-3) ? st.viewEndSec : totalDur;

        if (!st.quarters.empty()) {
            const ofRectangle allR  = timelineQuarterPillRect(L, st, -1);
            const ofRectangle lastR = timelineQuarterPillRect(L, st, static_cast<int>(st.quarters.size()) - 1);
            const ofRectangle rail(allR.x - 1.f, allR.y - 1.f, (lastR.getRight() - allR.x) + 2.f, allR.height + 2.f);
            draw::roundedRect(rail, 2.f * sc, p.ink, p.rule, 1.f);

            for (int qi = -1; qi < static_cast<int>(st.quarters.size()); ++qi) {
                const ofRectangle qr = timelineQuarterPillRect(L, st, qi);
                const bool act = (st.activeQuarter == qi);
                const bool hov = (st.hoveredQuarterPill == qi);
                const bool ena = (qi < 0) || st.quarters[static_cast<std::size_t>(qi)].analyzed;
                if (act) {
                    ofFill(); ofSetColor(p.surfaceActive); ofDrawRectangle(qr);
                } else if (hov && ena) {
                    ofFill(); ofSetColor(p.pillHover); ofDrawRectangle(qr);
                }
                const std::string lbl = (qi < 0) ? "ALL" : st.quarters[static_cast<std::size_t>(qi)].name;
                const ofColor tc = !ena ? withAlpha(p.muted, 0.35f) : ((act || hov) ? p.text : p.muted);
                textCenter(fonts().section11, lbl, qr.x + qr.width * 0.5f,
                           baselineForCenter(fonts().section11, lbl, qr.y + qr.height * 0.5f), tc);
                if (qi + 1 < static_cast<int>(st.quarters.size())) {
                    draw::hairlineV(qr.getRight(), qr.y + 3.f * L.sy, qr.getBottom() - 3.f * L.sy, p.rule);
                }
            }
        }

        const ofRectangle skipR = timelineSkipCutRect(L, st);
        draw::roundedRect(skipR, 2.f * sc,
                          st.skipCutaways ? p.surfaceActive : (st.skipCutHovered ? p.pillHover : p.ink),
                          st.skipCutaways ? p.ruleStrong : p.rule, 1.f);
        textCenter(fonts().section11, "SKIP CUT", skipR.x + skipR.width * 0.5f,
                   baselineForCenter(fonts().section11, "SKIP CUT", skipR.y + skipR.height * 0.5f),
                   st.skipCutaways ? p.text : (st.skipCutHovered ? p.text : p.muted));

        const ofRectangle macro = timelineMacroRect(L, st);
        draw::roundedRect(macro, 2.f * sc, p.ink, p.rule, 1.f);
        for (const TacticalSegment& seg : st.segments) {
            const float x0 = macro.x + macro.width * static_cast<float>(ofClamp(seg.startSec / totalDur, 0.0, 1.0));
            const float x1 = macro.x + macro.width * static_cast<float>(ofClamp(seg.endSec / totalDur, 0.0, 1.0));
            ofColor c = p.ruleStrong;
            float   a = 0.45f;
            if (seg.kind == SegmentKind::DeadBall) {
                c = p.rule;
                a = 0.35f;
            } else {
                if (seg.offenseTeam != Team::Unknown) {
                    c = teamColor(seg.offenseTeam, st.teamBranding);
                }
                if (seg.kind == SegmentKind::FreeThrow) {
                    a = 0.25f;
                }
            }
            ofFill();
            ofSetColor(withAlpha(c, a));
            ofDrawRectangle(x0, macro.y + 2.f, std::max(1.f, x1 - x0), std::max(1.f, macro.height - 4.f));
        }
        const float vx0 = macro.x + macro.width * static_cast<float>(ofClamp(v0 / totalDur, 0.0, 1.0));
        const float vx1 = macro.x + macro.width * static_cast<float>(ofClamp(v1 / totalDur, 0.0, 1.0));
        const ofRectangle vpR(vx0, macro.y, std::max(6.f * L.sx, vx1 - vx0), macro.height);
        draw::roundedRect(vpR, 1.5f * sc, withAlpha(p.text, 0.08f), p.text, 1.2f);
        if (!st.bookmarkFrames.empty() && st.fps > 0.f) {
            ofFill();
            ofSetColor(p.warn);
            for (const int bFrame : st.bookmarkFrames) {
                if (bFrame < 0) continue;
                const double bt = static_cast<double>(bFrame) / static_cast<double>(st.fps);
                if (bt < 0.0 || bt > totalDur) continue;
                const float bx = macro.x + macro.width * static_cast<float>(ofClamp(bt / totalDur, 0.0, 1.0));
                ofDrawRectangle(std::round(bx) - 1.f, macro.y - 1.f, 2.f, 4.f * L.sy);
            }
        }
        const float mpx = macro.x + macro.width * static_cast<float>(ofClamp(st.timeSec / totalDur, 0.0, 1.0));
        ofFill();
        ofSetColor(p.text);
        ofDrawRectangle(std::round(mpx), macro.y - 1.f, 1.5f, macro.height + 2.f);
    }

    drawTransport(L, st, L.timeline.x + L.contentLeft, cy);

    if (st.realClip && !st.segments.empty()) {
        const double v0 = st.viewStartSec;
        const double v1 = (st.viewEndSec > v0 + 1e-3) ? st.viewEndSec : std::max(1e-3, st.durationSec);
        const double span = std::max(1e-6, v1 - v0);

        // Recessed neutral carbon scrubber trough for cutaway gaps
        draw::roundedRect(strip, 2.f * sc, p.ink, p.rule, 1.f);

        float lastLabelRight = strip.x - 4.f * L.sx;
        for (const TacticalSegment& seg : st.segments) {
            if (seg.endSec <= v0 || seg.startSec >= v1) continue;
            const float x0   = strip.x + strip.width * static_cast<float>(ofClamp((seg.startSec - v0) / span, 0.0, 1.0));
            const float x1   = strip.x + strip.width * static_cast<float>(ofClamp((seg.endSec - v0) / span, 0.0, 1.0));
            const float segW = x1 - x0;
            const bool  cur  = (seg.index == st.activeSegment);

            ofColor c     = p.ruleStrong;
            float   alpha = cur ? 0.72f : 0.28f;
            if (seg.kind == SegmentKind::DeadBall) {
                c     = p.rule;
                alpha = cur ? 0.55f : 0.28f;
            } else {
                if (seg.offenseTeam != Team::Unknown) {
                    c = teamColor(seg.offenseTeam, st.teamBranding);
                }
                if (seg.kind == SegmentKind::FreeThrow) {
                    alpha = cur ? 0.55f : 0.20f;
                }
            }

            const ofRectangle segR(x0 + 0.5f, strip.y + 1.f,
                                   std::max(1.5f, segW - 1.5f), std::max(1.f, strip.height - 2.f));
            draw::roundedRect(segR, 1.5f * sc, withAlpha(c, alpha));
            if (cur && segR.width >= 4.f) {
                draw::hairlineH(segR.x + 1.f, segR.getRight() - 1.f, segR.y + 1.f, withAlpha(p.specular, 0.35f));
                draw::hairlineH(segR.x + 1.f, segR.getRight() - 1.f, segR.getBottom() - 1.5f, withAlpha(c, 0.98f));
            }

            if (segW >= 24.f * L.sx) {
                std::string lbl;
                const float maxLblW = segW - 4.f * L.sx;
                if (seg.kind == SegmentKind::DeadBall) {
                    if (segW >= 34.f * L.sx && textWidth(fonts().section11, "DEAD") <= maxLblW) {
                        lbl = "DEAD";
                    }
                } else if (seg.kind == SegmentKind::FreeThrow) {
                    const std::string wide = segmentCode(seg) + " FT";
                    if (segW >= 60.f * L.sx && textWidth(fonts().section11, wide) <= maxLblW) {
                        lbl = wide;
                    } else if (textWidth(fonts().section11, "FT") <= maxLblW) {
                        lbl = "FT";
                    }
                } else if (segW >= 28.f * L.sx) {
                    const std::string baseCode = segmentCode(seg);
                    const std::string contCode =
                        (seg.continuedFromPrev && seg.kind == SegmentKind::Possession) ? (baseCode + "+") : baseCode;
                    const char*       tag     = segmentKindTag(seg.kind);
                    const std::string teamStr = (seg.offenseTeam != Team::Unknown)
                                                    ? std::string(teamCode(seg.offenseTeam, st.teamBranding))
                                                    : std::string();
                    lbl = (textWidth(fonts().section11, contCode) <= maxLblW) ? contCode : baseCode;
                    if (segW >= 76.f * L.sx) {
                        if (tag[0] != '\0') {
                            const std::string full =
                                teamStr.empty() ? (baseCode + " " + tag) : (baseCode + " " + teamStr + " " + tag);
                            const std::string mid = baseCode + " " + tag;
                            if (textWidth(fonts().section11, full) <= maxLblW) lbl = full;
                            else if (textWidth(fonts().section11, mid) <= maxLblW) lbl = mid;
                            else if (!teamStr.empty() && textWidth(fonts().section11, baseCode + " " + teamStr) <= maxLblW) {
                                lbl = baseCode + " " + teamStr;
                            }
                        } else if (!teamStr.empty()) {
                            const std::string withTeam = contCode + " " + teamStr;
                            if (textWidth(fonts().section11, withTeam) <= maxLblW) lbl = withTeam;
                        }
                    } else if (tag[0] != '\0') {
                        const std::string withTag = baseCode + " " + tag;
                        if (textWidth(fonts().section11, withTag) <= maxLblW) lbl = withTag;
                    }
                    if (textWidth(fonts().section11, lbl) > maxLblW) {
                        lbl.clear();
                    }
                }

                if (!lbl.empty()) {
                    const float lw = textWidth(fonts().section11, lbl);
                    const float lx = (x0 + x1) * 0.5f;
                    if (lx - lw * 0.5f >= lastLabelRight + 4.f * L.sx &&
                        lx - lw * 0.5f >= strip.x &&
                        lx + lw * 0.5f <= strip.getRight()) {
                        const bool  segHov = (seg.index == st.hoveredSegmentLabel);
                        const float ly     = strip.getBottom() + 20.f * L.sy;
                        const ofColor tc   = (cur || segHov)
                                                 ? p.text
                                                 : (seg.kind == SegmentKind::DeadBall ? withAlpha(p.muted, 0.72f) : p.muted);
                        textCenter(fonts().section11, lbl, lx, ly, tc);
                        if (segHov) {
                            draw::hairlineH(lx - lw * 0.5f, lx + lw * 0.5f, ly + 4.f * L.sy, p.text);
                        }
                        lastLabelRight = lx + lw * 0.5f;
                    }
                }
            }
        }

        if ((st.rangeStartFrame >= 0 || st.rangeEndFrame >= 0) && st.fps > 0.f) {
            const double r0 = (st.rangeStartFrame >= 0) ? (static_cast<double>(st.rangeStartFrame) / st.fps) : v0;
            const double r1 = (st.rangeEndFrame >= 0) ? (static_cast<double>(st.rangeEndFrame) / st.fps) : v1;
            const double lo = std::min(r0, r1);
            const double hi = std::max(r0, r1);
            if (hi > v0 && lo < v1) {
                const float rx0 = strip.x + strip.width * static_cast<float>(ofClamp((lo - v0) / span, 0.0, 1.0));
                const float rx1 = strip.x + strip.width * static_cast<float>(ofClamp((hi - v0) / span, 0.0, 1.0));
                ofFill();
                ofSetColor(withAlpha(p.warn, 0.16f));
                ofDrawRectangle(rx0, strip.y, std::max(1.f, rx1 - rx0), strip.height);
                ofSetColor(p.warn);
                ofDrawRectangle(std::round(rx0) - 1.f, strip.y - 2.f * L.sy, 2.f, strip.height + 4.f * L.sy);
                ofDrawRectangle(std::round(rx1) - 1.f, strip.y - 2.f * L.sy, 2.f, strip.height + 4.f * L.sy);
            }
        }

        if (!st.bookmarkFrames.empty() && st.fps > 0.f) {
            const float dr = 4.2f * sc;
            const float by = strip.y;
            for (const int bFrame : st.bookmarkFrames) {
                if (bFrame < 0) continue;
                const double bt = static_cast<double>(bFrame) / static_cast<double>(st.fps);
                if (bt < v0 || bt > v1) continue;
                const float bx = strip.x + strip.width * static_cast<float>(ofClamp((bt - v0) / span, 0.0, 1.0));
                const std::vector<glm::vec2> diamond = {
                    {bx, by - dr},
                    {bx + dr, by},
                    {bx, by + dr},
                    {bx - dr, by},
                };
                draw::drawPolygon(diamond, p.warn, p.ink, 1.0f);
            }
        }

        if (st.timelineHover && st.timelineHoverX >= strip.x && st.timelineHoverX <= strip.getRight()) {
            const float hx = st.timelineHoverX;
            draw::hairlineV(hx, strip.y - 2.f * L.sy, strip.getBottom() + 2.f * L.sy, withAlpha(p.text, 0.52f));
            const double ht = timelineTimeAtX(L, st, hx);
            std::string hTip = fmtTimecode(ht, st.fps);
            bool inSeg = false;
            for (const TacticalSegment& seg : st.segments) {
                if (ht >= seg.startSec && ht <= seg.endSec) {
                    if (seg.kind == SegmentKind::DeadBall) {
                        hTip += " " + std::string(kMiddle) + " DEAD";
                    } else {
                        const char* tag  = segmentKindTag(seg.kind);
                        const char* role = (tag[0] != '\0') ? tag : "OFF";
                        hTip += " " + std::string(kMiddle) + " " + segmentCode(seg);
                        if (seg.offenseTeam != Team::Unknown) {
                            hTip += " " + std::string(teamCode(seg.offenseTeam, st.teamBranding)) + " " + role;
                        } else {
                            hTip += " " + std::string(role);
                        }
                    }
                    inSeg = true;
                    break;
                }
            }
            if (!inSeg) hTip += " " + std::string(kMiddle) + " CUTAWAY";
            const float tw = textWidth(fonts().mono12, hTip) + 14.f * L.sx;
            const float th = 18.f * L.sy;
            const float tx = std::clamp(hx - tw * 0.5f, strip.x, std::max(strip.x, strip.getRight() - tw));
            const float ty = std::max(L.timeline.y + 1.f, strip.y - th - 4.f * L.sy);
            draw::roundedRect(ofRectangle(tx, ty, tw, th), 2.f * sc,
                              withAlpha(p.panel, 0.96f), p.ruleStrong, 1.f);
            textCenter(fonts().mono12, hTip, tx + tw * 0.5f,
                       baselineForCenter(fonts().mono12, hTip, ty + th * 0.5f), p.text);
        }

        if (st.timeSec >= v0 && st.timeSec <= v1) {
            const float phx = strip.x + strip.width * static_cast<float>(ofClamp((st.timeSec - v0) / span, 0.0, 1.0));
            ofFill();
            ofSetColor(p.text);
            ofDrawRectangle(std::round(phx) - 1.f, strip.y - 3.f * L.sy, 2.f, strip.height + 6.f * L.sy);
            draw::roundedRect(ofRectangle(phx - 4.f * L.sx, strip.y - 6.f * L.sy, 8.f * L.sx, 5.f * L.sy),
                              2.f * sc, p.text);
        }
    } else {
        const int n = std::max(1, st.roundTotal);
        for (int i = 0; i < n && i < static_cast<int>(st.rounds.size()); ++i) {
            const ShellRound& r = st.rounds[static_cast<std::size_t>(i)];
            const float x0 = strip.x + strip.width * (static_cast<float>(i) / static_cast<float>(n));
            const float x1 = strip.x + strip.width * (static_cast<float>(i + 1) / static_cast<float>(n));
            const bool  cur = (i == st.currentRound);

            const float alpha = cur ? 0.85f : 0.35f;
            const ofColor c = st.realClip ? p.ruleStrong : ((r.possession == 'A') ? p.teamA : p.teamB);
            ofFill();
            ofSetColor(withAlpha(c, alpha));
            ofDrawRectangle(x0, strip.y, std::max(1.f, x1 - x0 - 1.f), strip.height);

            if (i > 0) draw::hairlineV(x0, strip.y, strip.getBottom(), p.rule);
        }

        ofNoFill();
        ofSetLineWidth(1.f);
        ofSetColor(p.rule);
        ofDrawRectangle(strip);
        ofFill();

        if (st.realClip && !st.bookmarkFrames.empty() && st.totalFrames > 1) {
            const float dr = 4.2f * sc;
            const float by = strip.y;
            const float denom = static_cast<float>(st.totalFrames - 1);
            for (const int bFrame : st.bookmarkFrames) {
                if (bFrame < 0 || bFrame >= st.totalFrames) continue;
                const float bx = strip.x + strip.width * ofClamp(static_cast<float>(bFrame) / denom, 0.f, 1.f);
                const std::vector<glm::vec2> diamond = {
                    {bx, by - dr},
                    {bx + dr, by},
                    {bx, by + dr},
                    {bx - dr, by},
                };
                draw::drawPolygon(diamond, p.warn, p.ink, 1.0f);
            }
        }

        const int   nR  = std::max(1, st.roundTotal);
        const float phx = strip.x + strip.width *
                                      ((static_cast<float>(st.currentRound) +
                                        static_cast<float>(st.playheadNorm())) /
                                       static_cast<float>(nR));
        ofFill();
        ofSetColor(p.text);
        ofDrawRectangle(std::round(phx) - 1.f, strip.y - 4.f * L.sy, 2.f, strip.height + 8.f * L.sy);
        ofDrawTriangle(phx - 4.f * L.sx, strip.y - 4.f * L.sy, phx + 4.f * L.sx, strip.y - 4.f * L.sy, phx,
                       strip.y + 3.f * L.sy);

        static const std::array<std::string, 12> kSegLabels = {
            "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11", "S12"};
        static const std::array<std::string, 12> kRndLabels = {
            "R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R11", "R12"};
        const auto& labels = st.realClip ? kSegLabels : kRndLabels;
        for (int i = 0; i < n && i < static_cast<int>(st.rounds.size()); ++i) {
            const float x0 = strip.x + strip.width * (static_cast<float>(i) / static_cast<float>(n));
            const float x1 = strip.x + strip.width * (static_cast<float>(i + 1) / static_cast<float>(n));
            if (x1 - x0 < 30.f * L.sx) continue;
            const bool cur = (i == st.currentRound);
            textCenter(fonts().section11, labels[static_cast<std::size_t>(i)],
                       (x0 + x1) * 0.5f, strip.getBottom() + 20.f * L.sy,
                       cur ? p.text : p.muted);
        }
    }

    if (st.realClip && st.totalFrames > 0) {
        const std::string fCur = "F " + std::to_string(st.currentFrame);
        const std::string fTot = " / " + std::to_string(st.totalFrames);
        const float wCur = textWidth(fonts().mono12, fCur);
        const float wTot = textWidth(fonts().mono12, fTot);
        const float padX = 9.f * L.sx;
        const float pillW = wCur + wTot + 2.f * padX;
        const float pillH = 24.f * L.sy;
        const ofRectangle fR(L.valueRightX - pillW, cy - pillH * 0.5f, pillW, pillH);
        draw::roundedRect(fR, 3.f * sc, p.ink, p.rule, 1.f);
        const float by = baselineForCenter(fonts().mono12, "F 0000", cy);
        textRight(fonts().mono12, fTot, fR.getRight() - padX, by, p.muted);
        textRight(fonts().mono12, fCur, fR.getRight() - padX - wTot, by, p.text);

        const double v0 = st.viewStartSec;
        const double v1 = (st.viewEndSec > v0 + 1e-3) ? st.viewEndSec : st.durationSec;
        const double zoom = (v1 > v0 + 1e-3 && st.durationSec > 1e-3) ? (st.durationSec / (v1 - v0)) : 1.0;
        if (zoom > 1.08) {
            const std::string zLbl = "ZOOM " + ofToString(zoom, 1) + "x";
            textRight(fonts().section11, zLbl, L.valueRightX, strip.getBottom() + 20.f * L.sy, p.warn);
        }
        return;
    }

    const float by = baselineForCenter(fonts().button13, "A 12", cy);
    std::string sA = std::string(teamCode(Team::A, st.teamBranding)) + " " + std::to_string(st.scoreA);
    std::string sM = " " + std::string(kMiddle) + " ";
    std::string sB = std::string(teamCode(Team::B, st.teamBranding)) + " " + std::to_string(st.scoreB);
    const float wA = textWidth(fonts().button13, sA);
    const float wM = textWidth(fonts().button13, sM);
    const float wB = textWidth(fonts().button13, sB);
    float       x  = L.valueRightX - (wA + wM + wB);
    textLeft(fonts().button13, sA, x, by, p.text);
    x += wA;
    textLeft(fonts().button13, sM, x, by, p.muted);
    x += wM;
    textLeft(fonts().button13, sB, x, by, p.text);
}

void drawHelpOverlay(const Layout& L, const ShellState& st) {
    if (!st.helpOverlayOpen) return;
    const Palette& p  = pal();
    const float    sc = std::min(L.sx, L.sy);

    ofFill();
    ofSetColor(withAlpha(p.ink, 0.72f));
    ofDrawRectangle(0.f, 0.f, L.width, L.height);

    const ofRectangle m = helpModalRect(L);
    draw::roundedRect(ofRectangle(m.x - 4.f * sc, m.y - 2.f * sc, m.width + 8.f * sc, m.height + 10.f * sc),
                      8.f * sc, withAlpha(p.ink, 0.48f));
    draw::roundedRect(m, 6.f * sc, p.panelElevated, p.ruleStrong, 1.f);
    draw::hairlineH(m.x + 6.f * sc, m.getRight() - 6.f * sc, m.y + 1.f, withAlpha(p.specular, 0.08f));

    const float hdrY = m.y + 24.f * L.sy;
    const float padX = 24.f * L.sx;
    textLeft(fonts().button13, "KEYBOARD SHORTCUTS & TACTICAL CONTROLS",
             m.x + padX, baselineForCenter(fonts().button13, "KEYBOARD", hdrY), p.text);

    const ofRectangle closeR = helpCloseRect(L);
    draw::roundedRect(closeR, 2.f * sc, p.pillBg, p.rule, 1.f);
    textCenter(fonts().button13, "X", closeR.x + closeR.width * 0.5f,
               baselineForCenter(fonts().button13, "X", closeR.y + closeR.height * 0.5f), p.muted);
    draw::hairlineH(m.x + padX, m.getRight() - padX, m.y + 46.f * L.sy, p.rule);

    struct HelpEntry {
        const char* keys;
        const char* desc;
    };
    const std::string escDesc = "Cancel tool/focus " + std::string(kMiddle) + " 2x Esc to exit";
    const HelpEntry kLeftCol[] = {
        {"Space / K",          "Play / Pause / Freeze"},
        {"Left / Right",       "Playing: +/-2s  |  Paused: +/-1f"},
        {"Shift + Arrows",     "Playing: +/-5s  |  Paused: +/-15f"},
        {"Ctrl + Arrows",      "Paused: +/-1s fine scrub"},
        {"Up / Down",          "Previous / Next calibrated shot"},
        {"J / L",              "Skip -1s / +1s (Shift: +/-5s)"},
        {"- / =",              "Playback speed (0.25x - 1.5x)"},
        {"U",                  "Loop current possession / [ ] range"},
        {"B / Shift+B",        "Toggle / jump frame bookmarks"},
        {"Timeline Scroll",    "Zoom timeline / drag macro bar to pan"},
        {"Ctrl+Scroll / Drag", "Zoom & pan video (Dbl-click/Ctrl+0: 1x)"},
        {"O  /  Ctrl+V",       "Switch clip / Import video or URL"},
    };
    const HelpEntry kRightCol[] = {
        {"G",                  "Toggle Guard links & OPEN halos"},
        {"M  /  1 - 6",        "Matchup Curve / Team Metrics (3: Area)"},
        {"F / V",              "Half-Court zoom / Camera FOV cone"},
        {"H / T / I",          "Video boxes / Jersey tags / HUD info"},
        {"D / Z / X",          "Chalk brush (auto-snap) / Undo / Clear"},
        {"Pause + Drag",       "What-If drag on 2D board (0: reset)"},
        {"[  /  ]  /  \\",     "Set Matchup range In / Out / Full shot"},
        {"S",                  "Companion Stats Panel (:8765)"},
        {"R  /  ? (F1)",       "Export 1600x900 PNG / Toggle help"},
        {"P",                  "Live Tactical Floor Parameter Tuner"},
        {"Drop Video",         "Drag MP4/MKV onto window to analyze"},
        {"Esc",                escDesc.c_str()},
    };

    const float colGap = 24.f * L.sx;
    const float colW   = (m.width - 2.f * padX - colGap) * 0.5f;
    const float col1X  = m.x + padX;
    const float col2X  = col1X + colW + colGap;
    const float topY   = m.y + 62.f * L.sy;
    constexpr std::size_t kLeftRows  = sizeof(kLeftCol) / sizeof(kLeftCol[0]);
    constexpr std::size_t kRightRows = sizeof(kRightCol) / sizeof(kRightCol[0]);
    constexpr std::size_t kRows      = (kLeftRows > kRightRows) ? kLeftRows : kRightRows;
    const float listTop = topY + 22.f * L.sy;
    const float listBot = m.getBottom() - 44.f * L.sy;
    const float rowH    = std::min(32.f * L.sy, std::max(18.f, (listBot - listTop) / static_cast<float>(kRows)));
    const float descOff = std::max(134.f, 144.f * L.sx);
    const float kh      = std::min(22.f, std::max(14.f, rowH - 4.f));

    textTracked(fonts().section11, "PLAYBACK & NAVIGATION", col1X, topY,
                type::kSection * kSectionTracking * L.sx, p.text);
    textTracked(fonts().section11, "TACTICAL ANALYSIS & OVERLAYS", col2X, topY,
                type::kSection * kSectionTracking * L.sx, p.text);

    auto drawColumn = [&](const HelpEntry* items, std::size_t n, float cx) {
        const float maxDescW = std::max(40.f, colW - descOff - 2.f);
        for (std::size_t i = 0; i < n; ++i) {
            const float ry = listTop + (static_cast<float>(i) + 0.5f) * rowH;
            const float kw = std::min(descOff - 8.f, textWidth(fonts().mono12, items[i].keys) + 14.f * L.sx);
            const ofRectangle kR(cx, ry - kh * 0.5f, kw, kh);
            draw::roundedRect(kR, 2.f * sc, p.ink, p.rule, 1.f);
            textCenter(fonts().mono12, items[i].keys, kR.x + kR.width * 0.5f,
                       baselineForCenter(fonts().mono12, items[i].keys, ry), p.text);
            const std::string dTxt = truncateToWidth(fonts().name12, items[i].desc, maxDescW);
            textLeft(fonts().name12, dTxt, cx + descOff,
                     baselineForCenter(fonts().name12, dTxt, ry), p.muted);
        }
    };
    drawColumn(kLeftCol, sizeof(kLeftCol) / sizeof(kLeftCol[0]), col1X);
    drawColumn(kRightCol, sizeof(kRightCol) / sizeof(kRightCol[0]), col2X);

    draw::hairlineV(col1X + colW + colGap * 0.5f, topY - 4.f * L.sy, m.getBottom() - 46.f * L.sy, p.rule);
    draw::hairlineH(m.x + padX, m.getRight() - padX, m.getBottom() - 38.f * L.sy, p.rule);
    const std::string foot = "Click any player in the video or 2D board to focus  " + std::string(kMiddle) +
                             "  Press ? or Esc (or click outside) to close";
    textCenter(fonts().name12, foot, m.x + m.width * 0.5f,
               baselineForCenter(fonts().name12, foot, m.getBottom() - 19.f * L.sy), p.muted);
}

void drawClipLibraryMenu(const Layout& L, const ShellState& st) {
    if (!st.clipMenuOpen || st.clipMenu.empty()) return;
    const Palette&    p  = pal();
    const float       sc = std::min(L.sx, L.sy);
    const ofRectangle m  = clipMenuRect(L, st);

    draw::roundedRect(ofRectangle(m.x - 3.f * sc, m.y - 1.f * sc, m.width + 6.f * sc, m.height + 8.f * sc),
                      6.f * sc, withAlpha(p.ink, 0.45f));
    draw::roundedRect(m, 4.f * sc, p.panelElevated, p.ruleStrong, 1.f);
    draw::hairlineH(m.x + 4.f * sc, m.getRight() - 4.f * sc, m.y + 1.f, withAlpha(p.specular, 0.08f));

    const int  n          = static_cast<int>(st.clipMenu.size());
    const int  vis        = clipMenuVisibleRows(L, st);
    const int  maxScroll  = std::max(0, n - vis);
    const int  scroll     = std::clamp(st.clipMenuScroll, 0, maxScroll);
    const bool scrollable = (n > vis);

    for (int slot = 0; slot < vis; ++slot) {
        const int           i    = scroll + slot;
        const ClipMenuItem& item = st.clipMenu[static_cast<std::size_t>(i)];
        const ofRectangle   rr   = clipMenuRowRect(L, st, i);
        const bool          act  = (i == st.clipIndex);
        const bool          hov  = (i == st.hoveredClipMenuIndex);
        if (act) {
            draw::roundedRect(rr, 2.f * sc, p.surfaceActive);
            ofFill();
            ofSetColor(p.accentUi);
            ofDrawRectangle(rr.x + 1.f, rr.y + 4.f * L.sy, 2.5f * L.sx, std::max(1.f, rr.height - 8.f * L.sy));
        } else if (hov) {
            draw::roundedRect(rr, 2.f * sc, p.pillHover);
        }

        const float cy = rr.y + rr.height * 0.5f;
        const float badgeW = item.badge.empty() ? 0.f : (textWidth(fonts().mono12, item.badge) + 16.f * L.sx);
        const float maxTitleW = std::max(40.f, rr.width - 20.f * L.sx - badgeW);
        const std::string title = truncateToWidth(fonts().name12, truncateAscii(item.displayName, 34), maxTitleW);
        textLeft(fonts().name12, title, rr.x + 10.f * L.sx,
                 baselineForCenter(fonts().name12, title, cy),
                 (act || hov) ? p.text : withAlpha(p.text, 0.85f));
        if (!item.badge.empty()) {
            textRight(fonts().mono12, item.badge, rr.getRight() - 10.f * L.sx,
                      baselineForCenter(fonts().mono12, item.badge, cy),
                      act ? p.text : p.muted);
        }
    }

    if (scrollable && vis > 0) {
        const float padY   = 6.f * L.sy;
        const float rowH   = 30.f * L.sy;
        const float trackW = std::max(3.f, 4.f * L.sx);
        const float trackX = m.getRight() - 5.f * L.sx - trackW;
        const float trackY = m.y + padY + 2.f * L.sy;
        const float trackH = std::max(12.f, static_cast<float>(vis) * rowH - 4.f * L.sy);
        draw::roundedRect(ofRectangle(trackX, trackY, trackW, trackH), trackW * 0.5f, p.track);
        const float thumbH = std::clamp(trackH * (static_cast<float>(vis) / static_cast<float>(n)),
                                        std::min(trackH, 18.f * L.sy), trackH);
        const float frac   = (maxScroll > 0) ? (static_cast<float>(scroll) / static_cast<float>(maxScroll)) : 0.f;
        const float thumbY = trackY + (trackH - thumbH) * frac;
        draw::roundedRect(ofRectangle(trackX, thumbY, trackW, thumbH), trackW * 0.5f, p.ruleStrong);
    }

    const ofRectangle footerR = clipMenuRowRect(L, st, n);
    draw::hairlineH(m.x + 8.f * L.sx, m.getRight() - 8.f * L.sx, footerR.y - 3.5f * L.sy, p.rule);
    const bool footerHov = (st.hoveredClipMenuIndex == n);
    if (footerHov) {
        draw::roundedRect(footerR, 2.f * sc, p.pillHover);
    }
    const float fcy = footerR.y + footerR.height * 0.5f;
    textLeft(fonts().section11, "+ IMPORT VIDEO / URL...", footerR.x + 10.f * L.sx,
             baselineForCenter(fonts().section11, "+ IMPORT VIDEO / URL...", fcy),
             footerHov ? p.text : p.muted);
}

void drawImportModal(const Layout& L, const ShellState& st) {
    if (!st.importModalOpen) return;
    const Palette&          p           = pal();
    const float             sc          = std::min(L.sx, L.sy);
    const bool              hasCached   = !st.importMatchedClipId.empty();
    const bool              showViewLog = !st.importJob.active && st.importJob.hasError && !st.importJob.logPath.empty();
    const ImportModalLayout ml          = computeImportModalLayout(L, hasCached, showViewLog);
    const float             padX        = 24.f * L.sx;

    ofFill();
    ofSetColor(withAlpha(p.ink, 0.72f));
    ofDrawRectangle(0.f, 0.f, L.width, L.height);

    draw::roundedRect(ofRectangle(ml.modal.x - 4.f * sc, ml.modal.y - 2.f * sc,
                                  ml.modal.width + 8.f * sc, ml.modal.height + 10.f * sc),
                      8.f * sc, withAlpha(p.ink, 0.48f));
    draw::roundedRect(ml.modal, 6.f * sc, p.panelElevated, p.ruleStrong, 1.f);
    draw::hairlineH(ml.modal.x + 6.f * sc, ml.modal.getRight() - 6.f * sc, ml.modal.y + 1.f,
                    withAlpha(p.specular, 0.08f));

    const float hdrY = ml.modal.y + 24.f * L.sy;
    textLeft(fonts().button13, "IMPORT NBA VIDEO OR LINK", ml.modal.x + padX,
             baselineForCenter(fonts().button13, "IMPORT", hdrY), p.text);
    draw::roundedRect(ml.closeBtn, 2.f * sc, p.pillBg, p.rule, 1.f);
    textCenter(fonts().button13, "X", ml.closeBtn.x + ml.closeBtn.width * 0.5f,
               baselineForCenter(fonts().button13, "X", ml.closeBtn.y + ml.closeBtn.height * 0.5f), p.muted);
    draw::hairlineH(ml.modal.x + padX, ml.modal.getRight() - padX, ml.modal.y + 46.f * L.sy, p.rule);

    textTracked(fonts().section11, "VIDEO SOURCE (LOCAL MP4/MKV OR YOUTUBE / BILIBILI URL)",
                ml.sourceBox.x, ml.sourceBox.y - 8.f * L.sy,
                type::kSection * kSectionTracking * L.sx, p.muted);
    draw::roundedRect(ml.sourceBox, 2.f * sc, p.ink, p.ruleStrong, 1.f);
    const bool hasSource = !st.importSourceInput.empty();
    const bool caretOn   = (std::fmod(ofGetElapsedTimef(), 1.0f) < 0.55f);
    const float boxCy    = ml.sourceBox.y + ml.sourceBox.height * 0.5f;
    if (!hasSource) {
        if (caretOn) {
            textLeft(fonts().mono12, "|", ml.sourceBox.x + 8.f * L.sx,
                     baselineForCenter(fonts().mono12, "|", boxCy), withAlpha(p.accentUi, 0.85f));
        }
        const float phMaxW = std::max(40.f, ml.sourceBox.width - 24.f * L.sx);
        const std::string ph = truncateToWidth(fonts().mono12,
                                               "Drop an MP4/MKV file onto the window, browse, or paste a URL",
                                               phMaxW);
        textLeft(fonts().mono12, ph, ml.sourceBox.x + 15.f * L.sx,
                 baselineForCenter(fonts().mono12, ph, boxCy), p.muted);
    } else {
        const float textX      = ml.sourceBox.x + 10.f * L.sx;
        const float caretW     = textWidth(fonts().mono12, "|") + 2.f * L.sx;
        const float availTextW = std::max(24.f, (ml.clearBtn.x - 8.f * L.sx) - textX - caretW);
        const std::string shown = utf8TailFitWidth(fonts().mono12, st.importSourceInput, availTextW);
        const float baseY = baselineForCenter(fonts().mono12, shown, boxCy);
        textLeft(fonts().mono12, shown, textX, baseY, p.text);
        if (caretOn) {
            textLeft(fonts().mono12, "|", textX + textWidth(fonts().mono12, shown) + 1.f * L.sx,
                     baseY, p.accentUi);
        }
        draw::roundedRect(ml.clearBtn, 2.f * sc, p.pillBg, p.rule, 1.f);
        textCenter(fonts().section11, "CLEAR",
                   ml.clearBtn.x + ml.clearBtn.width * 0.5f,
                   baselineForCenter(fonts().section11, "CLEAR", ml.clearBtn.y + ml.clearBtn.height * 0.5f),
                   p.muted);
    }

    const std::string editHint = "Type/paste path or URL " + std::string(kMiddle) +
                                 " Backspace to edit " + std::string(kMiddle) + " Enter to start";
    textLeft(fonts().name12,
             truncateToWidth(fonts().name12, editHint, std::max(60.f, ml.sourceBox.width)),
             ml.sourceBox.x, ml.sourceBox.getBottom() + 14.f * L.sy, withAlpha(p.muted, 0.85f));

    draw::roundedRect(ml.browseBtn, 2.f * sc, p.pillBg, p.rule, 1.f);
    textCenter(fonts().section11, "BROWSE LOCAL VIDEO...",
               ml.browseBtn.x + ml.browseBtn.width * 0.5f,
               baselineForCenter(fonts().section11, "BROWSE", ml.browseBtn.y + ml.browseBtn.height * 0.5f), p.text);
    draw::roundedRect(ml.pasteBtn, 2.f * sc, p.pillBg, p.rule, 1.f);
    textCenter(fonts().section11, "PASTE CLIPBOARD URL (CTRL+V)",
               ml.pasteBtn.x + ml.pasteBtn.width * 0.5f,
               baselineForCenter(fonts().section11, "PASTE", ml.pasteBtn.y + ml.pasteBtn.height * 0.5f), p.text);

    textTracked(fonts().section11, "ANALYSIS SCOPE", ml.scopeBtn[0].x, ml.scopeBtn[0].y - 8.f * L.sy,
                type::kSection * kSectionTracking * L.sx, p.muted);
    const ofRectangle scopeRail(ml.scopeBtn[0].x, ml.scopeBtn[0].y,
                                ml.scopeBtn[2].getRight() - ml.scopeBtn[0].x, ml.scopeBtn[0].height);
    draw::roundedRect(scopeRail, 2.f * sc, p.ink, p.rule, 1.f);
    static const char* kScopeLabels[3] = {"FULL VIDEO", "18 MIN (Q1 PILOT)", "5 MIN PREVIEW"};
    for (int i = 0; i < 3; ++i) {
        const bool active = (st.importScopeIndex == i);
        if (active) {
            ofFill(); ofSetColor(p.surfaceActive); ofDrawRectangle(ml.scopeBtn[i]);
        }
        textCenter(fonts().section11, kScopeLabels[i],
                   ml.scopeBtn[i].x + ml.scopeBtn[i].width * 0.5f,
                   baselineForCenter(fonts().section11, kScopeLabels[i],
                                     ml.scopeBtn[i].y + ml.scopeBtn[i].height * 0.5f),
                   active ? p.text : p.muted);
        if (i < 2) {
            draw::hairlineV(ml.scopeBtn[i].getRight(), ml.scopeBtn[i].y + 4.f * L.sy,
                            ml.scopeBtn[i].getBottom() - 4.f * L.sy, p.rule);
        }
    }

    const float errCy     = ml.scopeBtn[0].getBottom() + 22.f * L.sy;
    const float maxStatusW = showViewLog
                                 ? std::max(40.f, (ml.viewLogBtn.x - 10.f * L.sx) - ml.scopeBtn[0].x)
                                 : std::max(40.f, ml.scopeBtn[2].getRight() - ml.scopeBtn[0].x);
    if (!st.importModalError.empty()) {
        const std::string errTxt = truncateToWidth(fonts().section11, st.importModalError, maxStatusW);
        textLeft(fonts().section11, errTxt, ml.scopeBtn[0].x,
                 baselineForCenter(fonts().section11, errTxt, errCy), p.danger);
    } else if (hasCached) {
        const std::string ready = truncateToWidth(
            fonts().section11,
            "CACHED READY: " + truncateAscii(st.importMatchedClipTitle, 38) + " (instant open)",
            maxStatusW);
        textLeft(fonts().section11, ready, ml.scopeBtn[0].x,
                 baselineForCenter(fonts().section11, ready, errCy), p.calibOk);
    } else if (showViewLog) {
        const std::string lastErr = st.importJob.error.empty()
                                        ? std::string("LAST IMPORT FAILED (see log)")
                                        : ("LAST IMPORT FAILED: " + st.importJob.error);
        const std::string shownErr = truncateToWidth(fonts().section11, lastErr, maxStatusW);
        textLeft(fonts().section11, shownErr, ml.scopeBtn[0].x,
                 baselineForCenter(fonts().section11, shownErr, errCy), p.danger);
    }
    if (showViewLog && ml.viewLogBtn.width > 0.f) {
        draw::roundedRect(ml.viewLogBtn, 2.f * sc, p.pillBg, withAlpha(p.danger, 0.65f), 1.f);
        textCenter(fonts().section11, "VIEW LOG",
                   ml.viewLogBtn.x + ml.viewLogBtn.width * 0.5f,
                   baselineForCenter(fonts().section11, "VIEW LOG", ml.viewLogBtn.y + ml.viewLogBtn.height * 0.5f),
                   p.text);
    }

    draw::hairlineH(ml.modal.x + padX, ml.modal.getRight() - padX, ml.cancelBtn.y - 12.f * L.sy, p.rule);
    draw::roundedRect(ml.cancelBtn, 2.f * sc, p.pillBg, p.rule, 1.f);
    textCenter(fonts().section11, "CANCEL", ml.cancelBtn.x + ml.cancelBtn.width * 0.5f,
               baselineForCenter(fonts().section11, "CANCEL", ml.cancelBtn.y + ml.cancelBtn.height * 0.5f), p.muted);

    if (hasCached) {
        draw::roundedRect(ml.openCachedBtn, 2.f * sc, p.surfaceActive, p.calibOk, 1.f);
        textCenter(fonts().section11, "OPEN CACHED",
                   ml.openCachedBtn.x + ml.openCachedBtn.width * 0.5f,
                   baselineForCenter(fonts().section11, "OPEN CACHED",
                                     ml.openCachedBtn.y + ml.openCachedBtn.height * 0.5f),
                   p.text);
    }

    const bool canStart = !st.importSourceInput.empty() && !st.importJob.active;
    draw::roundedRect(ml.startBtn, 2.f * sc, canStart ? p.surfaceActive : p.ink,
                      canStart ? p.ruleStrong : p.rule, 1.f);
    textCenter(fonts().section11, st.importJob.active ? "RUNNING..." : "START ANALYSIS",
               ml.startBtn.x + ml.startBtn.width * 0.5f,
               baselineForCenter(fonts().section11, "START", ml.startBtn.y + ml.startBtn.height * 0.5f),
               canStart ? p.text : withAlpha(p.muted, 0.45f));
}

} // namespace ui
} // namespace bv
