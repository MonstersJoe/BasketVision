// PipelineReplayPasses -- Stage 2 replay synthesis helper passes:
//   - Cloth/jersey RGB sampling with 4,096-slot bounded cache
//   - Derived motion/span cache synchronization
//   - Local rescan & verified foot injection
//   - 5-per-team cap enforcement
//   - Online short-term ID handoff & screen-occlusion Hermite recovery
//   - Final marker deduplication and ordering

#include "app/JsonSaxUtil.h"
#include "app/PipelineInternal.h"
#include "app/ReplayMotion.h"

#include <cstring>
#include <tuple>

namespace bv {
namespace {

struct ClothPatchStats {
    bool  valid = false;
    float lightRatio = 0.f;     // Fraction of valid cloth pixels passing light/white gate
    float darkRatio = 0.f;      // Fraction of valid cloth pixels passing dark-navy gate
    float whiteAreaRatio = 0.f; // Fraction of full ROI area passing bright-white gate
    float darkAreaRatio = 0.f;  // Fraction of full ROI area passing dark-navy gate
    int   medV = 0;             // Median max(R,G,B) over valid cloth pixels
    int   p75V = 0;             // 75th-percentile max(R,G,B) over valid cloth pixels
};

// Sample non-skin, non-wood, non-paint-blue cloth pixels inside `roi` (RGB8 image).
ClothPatchStats sampleClothPatch(const cv::Mat& rgb, const cv::Rect& roi, const PipelineConfig& cfg) {
    ClothPatchStats st;
    const cv::Rect bounds(0, 0, rgb.cols, rgb.rows);
    const cv::Rect clipped = roi & bounds;
    if (clipped.width < 4 || clipped.height < 4) return st;

    const int area = clipped.area();
    std::array<int, 256> hist{};
    int validCount = 0;
    int whiteAreaPixels = 0;
    int darkAreaPixels = 0;
    int lightClothPixels = 0;
    int darkClothPixels = 0;

    const int warmTol = cfg.wasdalWarmTolerance;
    const int whiteMin = cfg.wasdalWhiteMin;
    const int whiteChroma = cfg.wasdalWhiteChroma;
    const int lightMin = cfg.wasdalClothLightMin;
    const int lightMax = cfg.wasdalClothLightMax;
    const int lightChroma = cfg.wasdalClothLightChroma;
    const int darkMax = cfg.wasdalClothDarkMax;
    const int xEnd = clipped.x + clipped.width;
    const int yEnd = clipped.y + clipped.height;

    for (int y = clipped.y; y < yEnd; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = clipped.x; x < xEnd; ++x) {
            const int r = row[x][0];
            const int g = row[x][1];
            const int b = row[x][2];
            const int lo = std::min(r, std::min(g, b));
            const int hi = std::max(r, std::max(g, b));
            if (r <= b + warmTol && lo >= whiteMin && (hi - lo) <= whiteChroma) {
                ++whiteAreaPixels;
            }
            const bool warm = (r > g + 5) && (r > b + 3) && (r > 48);
            const bool paintBlue = (b - r > 38) && (b > 82);
            if (warm || paintBlue) continue;

            ++hist[static_cast<std::size_t>(hi)];
            ++validCount;
            if (lo >= lightMin && hi >= lightMax && (hi - lo) <= lightChroma) {
                ++lightClothPixels;
            }
            if (hi <= darkMax) {
                ++darkClothPixels;
                ++darkAreaPixels;
            }
        }
    }

    if (validCount < 16 || validCount < static_cast<int>(0.08f * static_cast<float>(area))) return st;

    const int midIdx = validCount / 2;
    const int p75Idx = (validCount * 3) / 4;
    int acc = 0;
    bool gotMid = false;
    for (int v = 0; v < 256; ++v) {
        acc += hist[static_cast<std::size_t>(v)];
        if (!gotMid && acc > midIdx) {
            st.medV = v;
            gotMid = true;
        }
        if (acc > p75Idx) {
            st.p75V = v;
            break;
        }
    }

    st.lightRatio     = static_cast<float>(lightClothPixels) / static_cast<float>(validCount);
    st.darkRatio      = static_cast<float>(darkClothPixels) / static_cast<float>(validCount);
    st.whiteAreaRatio = static_cast<float>(whiteAreaPixels) / static_cast<float>(area);
    st.darkAreaRatio  = static_cast<float>(darkAreaPixels) / static_cast<float>(area);
    st.valid = true;
    return st;
}

} // namespace

void Pipeline::Impl::syncDerivedCachesLocked() const {
    if (derivedCacheVersion == resultsVersion) return;
    derivedCacheVersion = resultsVersion;
    smoothedCourtM.assign(results.size(), {});
    smoothedValid.assign(results.size(), 0);
    shotIds.clear();
    shotConfirmedTracks.clear();
    shotIdsBuilt = false;
    trackFlags.clear();
    trackFlagsBuilt = false;
    trackSpans.clear();
    trackSpanOverflow.clear();
    trackSpansBuilt = false;
}

void Pipeline::Impl::ensureShotAndTrackMetaLocked() const {
    syncDerivedCachesLocked();
    if (shotIdsBuilt && trackFlagsBuilt) return;
    const std::size_t n = std::min(results.size(), have.size());
    shotIds.assign(n, -1);
    shotConfirmedTracks.clear();
    trackFlags.assign(n, {});
    int nextShot = 0;
    int prevValidIdx = -1;
    std::unordered_map<int, std::size_t> curShotTrackSlot;
    const int cacheH = cache.height();
    const float bottomLimit = static_cast<float>(cacheH) - 16.f;
    const float maxSidelineY = spec.width + 0.08f;

    auto hasAuthTeam = [&](int fIdx, int tid) {
        if (!replayIdentityValid) return false;
        if (replayEntities.identityAt(fIdx, tid) != nullptr) return true;
        if (replayEntities.teamOverrideAt(fIdx, tid) != Team::Unknown) return true;
        return replayEntities.resolveOrigin(fIdx, tid).has_value();
    };

    for (std::size_t i = 0; i < n; ++i) {
        if (!have[i]) continue;
        const FrameResult& fr = results[i];
        if (!fr.calib.trusted || !fr.calib.valid) {
            prevValidIdx = -1;
            continue;
        }
        int curSid = -1;
        if (prevValidIdx >= 0 && static_cast<std::size_t>(prevValidIdx) + 1u == i &&
            sameReplayShot(results[static_cast<std::size_t>(prevValidIdx)], fr) &&
            fr.frame.timeSec > results[static_cast<std::size_t>(prevValidIdx)].frame.timeSec) {
            curSid = shotIds[static_cast<std::size_t>(prevValidIdx)];
        } else {
            curSid = nextShot++;
            shotConfirmedTracks.emplace_back();
            curShotTrackSlot.clear();
        }
        shotIds[i] = curSid;
        prevValidIdx = static_cast<int>(i);

        auto& flVec = trackFlags[i];
        flVec.resize(fr.frame.tracks.size(), 0u);
        auto& shotList = shotConfirmedTracks[static_cast<std::size_t>(curSid)];
        const int fi = static_cast<int>(i);
        for (std::size_t ti = 0; ti < fr.frame.tracks.size(); ++ti) {
            const Track& q = fr.frame.tracks[ti];
            std::uint8_t fl = 0u;
            bool excluded = replayIdentityValid && replayEntities.isExcludedAt(fi, q.id);
            if (!excluded && q.visible) {
                const bool smallBox = cacheH > 0 && q.box.y + q.box.height < bottomLimit &&
                                      q.box.height < 88.f &&
                                      q.box.height < 1.55f * std::max(1.f, q.box.width);
                const bool outOfSideline = std::isfinite(q.courtM.y) &&
                                           (q.courtM.y < -0.08f || q.courtM.y > maxSidelineY);
                if (smallBox || outOfSideline) {
                    excluded = !hasAuthTeam(fi, q.id);
                }
            }
            if (excluded) fl |= 1u;
            const bool isConf = q.onCourt && q.team != Team::Unknown && insideCourt(spec, q.courtM, 0.f);
            if (isConf) {
                fl |= 2u;
                if (q.visible && !q.occluded && q.id >= 0 && !excluded) {
                    auto [it, inserted] = curShotTrackSlot.emplace(q.id, shotList.size());
                    if (inserted) {
                        shotList.push_back({q.id, {}});
                        shotList.back().obs.reserve(64);
                    }
                    auto& obsVec = shotList[it->second].obs;
                    if (obsVec.empty() || obsVec.back().frameIdx != fi) {
                        obsVec.push_back({fi, static_cast<std::uint32_t>(ti)});
                    }
                }
            }
            if (!q.occluded && q.confidence >= cfg.replayPlayerConf &&
                insideCourt(spec, q.courtM, cfg.courtMarginM) &&
                (insideCourt(spec, q.courtM, 0.f) ||
                 (!q.positionEstimated &&
                  insidePlayableBaselineMargin(spec, q.courtM, cfg.courtMarginM,
                                               cfg.baselinePlayableInsetM)))) {
                fl |= 4u;
            }
            flVec[ti] = fl;
        }
    }
    shotIdsBuilt    = true;
    trackFlagsBuilt = true;
}

void Pipeline::Impl::onBackgroundFrameStoredLocked(int frameIndex) {
    syncDerivedCachesLocked();
    shotIdsBuilt    = false;
    trackFlagsBuilt = false;
    if (frameIndex < 0 || static_cast<std::size_t>(frameIndex) >= results.size()) return;

    if (smoothedCourtM.size() < results.size()) smoothedCourtM.resize(results.size());
    if (smoothedValid.size() < results.size()) smoothedValid.resize(results.size(), 0);

    constexpr int kSmoothInvalidRadius = 16;
    const int sLo = std::max(0, frameIndex - kSmoothInvalidRadius);
    const int sHi = std::min(static_cast<int>(smoothedValid.size()) - 1, frameIndex + kSmoothInvalidRadius);
    for (int k = sLo; k <= sHi; ++k) {
        smoothedValid[static_cast<std::size_t>(k)] = 0;
    }

    if (!replayCacheGen.empty()) {
        constexpr int kReplayInvalidLookback = 90;
        const int rLo = std::max(0, frameIndex - kReplayInvalidLookback);
        for (int k = rLo; k <= frameIndex; ++k) {
            const std::size_t slot = static_cast<std::size_t>(k) & (kReplayCacheSlots - 1u);
            replayCacheGen[slot] = 0;
        }
    }

    if (trackSpansBuilt) {
        constexpr int kDirectSpanLimit = 4096;
        for (const Track& trk : results[static_cast<std::size_t>(frameIndex)].frame.tracks) {
            if (!trk.visible || trk.id < 0) continue;
            TrackSpan* sp = nullptr;
            if (trk.id < kDirectSpanLimit) {
                const std::size_t idx = static_cast<std::size_t>(trk.id);
                if (idx >= trackSpans.size()) trackSpans.resize(idx + 1);
                sp = &trackSpans[idx];
            } else {
                sp = &trackSpanOverflow[trk.id];
            }
            if (frameIndex < sp->first) sp->first = frameIndex;
            if (frameIndex > sp->last) sp->last = frameIndex;
        }
    }
}

void Pipeline::Impl::ensureTrackSpansLocked() const {
    syncDerivedCachesLocked();
    if (trackSpansBuilt) return;
    trackSpansBuilt = true;
    constexpr int kDirectSpanLimit = 4096;
    for (int f = 0; f < static_cast<int>(have.size()); ++f) {
        if (!have[static_cast<std::size_t>(f)]) continue;
        for (const Track& trk : results[static_cast<std::size_t>(f)].frame.tracks) {
            if (!trk.visible || trk.id < 0) continue;
            TrackSpan* sp = nullptr;
            if (trk.id < kDirectSpanLimit) {
                const std::size_t idx = static_cast<std::size_t>(trk.id);
                if (idx >= trackSpans.size()) trackSpans.resize(idx + 1);
                sp = &trackSpans[idx];
            } else {
                sp = &trackSpanOverflow[trk.id];
            }
            if (f < sp->first) sp->first = f;
            if (f > sp->last) sp->last = f;
        }
    }
}

glm::vec2 Pipeline::Impl::cachedReplayCourtMLocked(int frameIndex, std::size_t trackIdx) const {
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    syncDerivedCachesLocked();
    if (frameIndex < 0) return {kNaN, kNaN};
    const std::size_t fi = static_cast<std::size_t>(frameIndex);
    if (fi >= results.size() || fi >= have.size() || !have[fi]) {
        return {kNaN, kNaN};
    }
    const auto& tracks = results[fi].frame.tracks;
    if (trackIdx >= tracks.size()) return {kNaN, kNaN};
    if (fi >= smoothedValid.size() || fi >= smoothedCourtM.size()) {
        return tracks[trackIdx].courtM;
    }
    if (!smoothedValid[fi]) {
        auto& dst = smoothedCourtM[fi];
        dst.resize(tracks.size());
        for (std::size_t k = 0; k < tracks.size(); ++k) {
            dst[k] = replayCourtM(tracks[k], frameIndex, results, have, cfg);
        }
        smoothedValid[fi] = 1;
    }
    if (trackIdx >= smoothedCourtM[fi].size()) return tracks[trackIdx].courtM;
    return smoothedCourtM[fi][trackIdx];
}

glm::vec2 Pipeline::Impl::cachedReplayCourtMForTrackLocked(const Track& q, int frameIndex) const {
    if (frameIndex >= 0 && static_cast<std::size_t>(frameIndex) < results.size() &&
        have[static_cast<std::size_t>(frameIndex)]) {
        const auto& tracks = results[static_cast<std::size_t>(frameIndex)].frame.tracks;
        if (!tracks.empty()) {
            const Track* base = tracks.data();
            const Track* ptr = &q;
            if (ptr >= base && ptr < base + tracks.size()) {
                return cachedReplayCourtMLocked(frameIndex, static_cast<std::size_t>(ptr - base));
            }
        }
    }
    return replayCourtM(q, frameIndex, results, have, cfg);
}

std::optional<glm::vec2> Pipeline::Impl::cachedTrackVelocityMpsLocked(int trackId, int anchorIndex, int direction) const {
    return replayTrackVelocityMpsWith(trackId, anchorIndex, direction, results, have, cfg,
                                      [this](int fIdx, std::size_t tIdx, const Track&) {
                                          return cachedReplayCourtMLocked(fIdx, tIdx);
                                      });
}

const ShirtList* Pipeline::Impl::sampledJerseys(const FrameResult& frame) const {
    const int index = frame.frame.frameIndex;
    if (index < 0 || index >= cache.frameCount()) return nullptr;

    const bool isCanonical =
        static_cast<std::size_t>(index) < have.size() &&
        have[static_cast<std::size_t>(index)] != 0 &&
        (&frame == &results[static_cast<std::size_t>(index)]);
    const std::size_t slot = static_cast<std::size_t>(index) & (kReplayJerseySlots - 1u);
    if (isCanonical && !replayJerseyGen.empty() &&
        replayJerseyGen[slot] == jerseyCacheVersion &&
        replayJerseyFrame[slot] == index) {
        return &replayJerseys[slot];
    }

    const int fw = cache.width();
    const int fh = cache.height();
    if (fw <= 0 || fh <= 0) return nullptr;

    auto& cands = jerseyCandsScratch;
    cands.clear();
    cands.reserve(frame.frame.tracks.size());
    const cv::Rect fullBounds(0, 0, fw, fh);

    for (const Track& q : frame.frame.tracks) {
        if (!q.visible || q.occluded || q.confidence < cfg.replayHandoffMinConf ||
            !insideCourt(spec, q.courtM, cfg.courtMarginM)) continue;
        // Skip heavily overlapped boxes so foreground opponents never contaminate jersey votes.
        const bool overlapped = std::any_of(frame.frame.tracks.begin(), frame.frame.tracks.end(),
                                            [&](const Track& other) {
            return other.visible && other.id != q.id &&
                   insideCourt(spec, other.courtM, cfg.courtMarginM) &&
                   rectIou(q.box, other.box) >= cfg.wasdalJerseyOverlapIou;
        });
        if (overlapped) continue;

        if (!std::isfinite(q.box.x) || !std::isfinite(q.box.y) ||
            !std::isfinite(q.box.width) || !std::isfinite(q.box.height) ||
            q.box.width <= 0.f || q.box.height <= 0.f) {
            continue;
        }
        const float ffw = static_cast<float>(fw);
        const float ffh = static_cast<float>(fh);
        const float fx0 = std::floor(q.box.x + q.box.width * 0.30f);
        const float fy0 = std::floor(q.box.y + q.box.height * 0.18f);
        const float fx1 = std::ceil(q.box.x + q.box.width * 0.70f);
        const float fy1 = std::ceil(q.box.y + q.box.height * 0.45f);
        if (!std::isfinite(fx0) || !std::isfinite(fy0) || !std::isfinite(fx1) || !std::isfinite(fy1)) {
            continue;
        }
        const int tx0 = static_cast<int>(std::clamp(fx0, 0.f, ffw));
        const int ty0 = static_cast<int>(std::clamp(fy0, 0.f, ffh));
        const int tx1 = static_cast<int>(std::clamp(fx1, 0.f, ffw));
        const int ty1 = static_cast<int>(std::clamp(fy1, 0.f, ffh));
        if (tx1 - tx0 < 4 || ty1 - ty0 < 4) continue;

        const float fsx0 = std::floor(q.box.x + 0.28f * q.box.width);
        const float fsx1 = std::ceil(q.box.x + 0.72f * q.box.width);
        const float fsy0 = std::floor(q.box.y + 0.48f * q.box.height);
        const float fsy1 = std::ceil(q.box.y + 0.66f * q.box.height);
        const int sx0 = std::isfinite(fsx0) ? static_cast<int>(std::clamp(fsx0, 0.f, ffw)) : 0;
        const int sx1 = std::isfinite(fsx1) ? static_cast<int>(std::clamp(fsx1, 0.f, ffw)) : 0;
        const int sy0 = std::isfinite(fsy0) ? static_cast<int>(std::clamp(fsy0, 0.f, ffh)) : 0;
        const int sy1 = std::isfinite(fsy1) ? static_cast<int>(std::clamp(fsy1, 0.f, ffh)) : 0;
        const cv::Rect shorts = cv::Rect(sx0, sy0, std::max(0, sx1 - sx0), std::max(0, sy1 - sy0)) & fullBounds;
        cands.push_back({q.id, cv::Rect(tx0, ty0, tx1 - tx0, ty1 - ty0), shorts});
    }

    if (isCanonical && replayJerseys.empty()) {
        replayJerseys.resize(kReplayJerseySlots);
        replayJerseyFrame.assign(kReplayJerseySlots, -1);
        replayJerseyGen.assign(kReplayJerseySlots, 0);
    }
    ShirtList& shirts = isCanonical ? replayJerseys[slot] : nonCanonicalShirtsScratch;
    shirts.clear();
    if (cands.empty()) {
        if (isCanonical) {
            replayJerseyFrame[slot] = index;
            replayJerseyGen[slot]   = jerseyCacheVersion;
            if (!jerseyCacheFile.empty()) jerseyCacheDirty = true;
        }
        return &shirts;
    }

    // Merge vertical row spans of candidate torso+shorts patches so we read only the needed rows from frames.bin.
    auto& bands = jerseyBandsScratch;
    bands.clear();
    bands.reserve(cands.size());
    for (const JerseyCandidatePatch& c : cands) {
        int y0 = c.torso.y;
        int y1 = c.torso.y + c.torso.height;
        if (c.shorts.width >= 4 && c.shorts.height >= 4) {
            y0 = std::min(y0, c.shorts.y);
            y1 = std::max(y1, c.shorts.y + c.shorts.height);
        }
        bands.push_back({y0, y1});
    }
    std::sort(bands.begin(), bands.end(),
              [](const JerseyRowBand& a, const JerseyRowBand& b) { return a.y0 < b.y0; });
    auto& merged = jerseyMergedScratch;
    merged.clear();
    merged.reserve(bands.size());
    constexpr int kMergeGapRows = 24;
    for (const JerseyRowBand& b : bands) {
        if (merged.empty() || b.y0 > merged.back().y1 + kMergeGapRows) {
            merged.push_back(b);
        } else {
            merged.back().y1 = std::max(merged.back().y1, b.y1);
        }
    }

    const Team navy = whiteJerseyTeam == Team::A ? Team::B : Team::A;
    const std::size_t rowBytes = static_cast<std::size_t>(fw) * 3u;
    shirts.reserve(cands.size());

    for (const JerseyRowBand& band : merged) {
        const int bandH = band.y1 - band.y0;
        const std::size_t needBytes = static_cast<std::size_t>(bandH) * rowBytes;
        if (jerseyRowScratch.size() < needBytes) jerseyRowScratch.resize(needBytes);
        if (!cache.readFrameRows(index, band.y0, band.y1, jerseyRowScratch.data())) {
            shirts.clear();
            if (isCanonical) replayJerseyGen[slot] = 0;
            return nullptr;
        }
        const cv::Mat bandRgb(bandH, fw, CV_8UC3, jerseyRowScratch.data());
        for (const JerseyCandidatePatch& c : cands) {
            if (c.torso.y < band.y0 || c.torso.y + c.torso.height > band.y1) continue;
            cv::Rect localTorso = c.torso;
            localTorso.y -= band.y0;
            const ClothPatchStats top = sampleClothPatch(bandRgb, localTorso, cfg);
            if (!top.valid) continue;

            ClothPatchStats shorts;
            if (c.shorts.width >= 4 && c.shorts.height >= 4 &&
                c.shorts.y >= band.y0 && c.shorts.y + c.shorts.height <= band.y1) {
                cv::Rect localShorts = c.shorts;
                localShorts.y -= band.y0;
                shorts = sampleClothPatch(bandRgb, localShorts, cfg);
            }

            const bool isWhite =
                (top.whiteAreaRatio >= cfg.wasdalJerseyCoverage ||
                 (top.lightRatio >= cfg.wasdalClothLightRatio &&
                  top.darkRatio <= cfg.wasdalClothLightMaxDark &&
                  top.medV >= cfg.wasdalClothLightMedV)) &&
                (!shorts.valid ||
                 (shorts.darkRatio <= cfg.wasdalWhiteShortsMaxDark &&
                  shorts.lightRatio >= cfg.wasdalWhiteShortsMinLight));
            const bool isNavy =
                (top.darkAreaRatio >= cfg.wasdalJerseyCoverage ||
                 (top.darkRatio >= cfg.wasdalClothDarkRatio &&
                  top.lightRatio <= cfg.wasdalClothDarkMaxLight &&
                  top.p75V <= cfg.wasdalClothDarkP75V)) &&
                (!shorts.valid || shorts.lightRatio <= cfg.wasdalNavyShortsMaxLight);

            if (isWhite && !isNavy) shirts.emplace_back(c.trackId, whiteJerseyTeam);
            else if (isNavy && !isWhite) shirts.emplace_back(c.trackId, navy);
        }
    }
    if (isCanonical) {
        replayJerseyFrame[slot] = index;
        replayJerseyGen[slot]   = jerseyCacheVersion;
        if (!jerseyCacheFile.empty()) jerseyCacheDirty = true;
    }
    return &shirts;
}

namespace {

#pragma pack(push, 1)
struct JerseySidecarHdr {
    char          magic[8];
    std::uint32_t version;
    std::uint32_t frameCount;
    std::uint64_t cacheKey;
    std::uint32_t entryCount;
    std::uint32_t pairCount;
    std::uint64_t payloadFnv1a;
};
struct JerseySidecarEntry {
    std::int32_t  frameIndex;
    std::uint32_t pairCount;
};
struct JerseySidecarPair {
    std::int32_t trackId;
    std::uint8_t team;
    std::uint8_t pad[3];
};
#pragma pack(pop)
static_assert(sizeof(JerseySidecarHdr) == 40, "JerseySidecarHdr size");
static_assert(sizeof(JerseySidecarEntry) == 8, "JerseySidecarEntry size");
static_assert(sizeof(JerseySidecarPair) == 8, "JerseySidecarPair size");

std::uint64_t computeJerseySidecarKey(const sax::FileFingerprint& trkFp,
                                      const sax::FileFingerprint& vidFp,
                                      const FrameCache& cache, const CourtSpec& spec,
                                      const PipelineConfig& cfg, Team whiteTeam) {
    struct KeyBlob {
        std::uint64_t trkSize, trkMtime;
        std::uint64_t vidSize, vidMtime;
        int w, h, frames;
        float fps, courtL, courtW, courtMargin;
        float handoffMinConf, overlapIou, jerseyCov;
        int warmTol, whiteMin, whiteChroma;
        int lightMin, lightMax, lightChroma, darkMax;
        float lightRatio, lightMaxDark, darkRatio, darkMaxLight;
        int lightMedV, darkP75V;
        float wShortsMaxDark, wShortsMinLight, nShortsMaxLight;
        int whiteTeamInt;
    } kb{};
    kb.trkSize         = trkFp.size;
    kb.trkMtime        = trkFp.mtimeTicks;
    kb.vidSize         = vidFp.size;
    kb.vidMtime        = vidFp.mtimeTicks;
    kb.w               = cache.width();
    kb.h               = cache.height();
    kb.frames          = cache.frameCount();
    kb.fps             = cache.fps();
    kb.courtL          = spec.length;
    kb.courtW          = spec.width;
    kb.courtMargin     = cfg.courtMarginM;
    kb.handoffMinConf  = cfg.replayHandoffMinConf;
    kb.overlapIou      = cfg.wasdalJerseyOverlapIou;
    kb.jerseyCov       = cfg.wasdalJerseyCoverage;
    kb.warmTol         = cfg.wasdalWarmTolerance;
    kb.whiteMin        = cfg.wasdalWhiteMin;
    kb.whiteChroma     = cfg.wasdalWhiteChroma;
    kb.lightMin        = cfg.wasdalClothLightMin;
    kb.lightMax        = cfg.wasdalClothLightMax;
    kb.lightChroma     = cfg.wasdalClothLightChroma;
    kb.darkMax         = cfg.wasdalClothDarkMax;
    kb.lightRatio      = cfg.wasdalClothLightRatio;
    kb.lightMaxDark    = cfg.wasdalClothLightMaxDark;
    kb.darkRatio       = cfg.wasdalClothDarkRatio;
    kb.darkMaxLight    = cfg.wasdalClothDarkMaxLight;
    kb.lightMedV       = cfg.wasdalClothLightMedV;
    kb.darkP75V        = cfg.wasdalClothDarkP75V;
    kb.wShortsMaxDark  = cfg.wasdalWhiteShortsMaxDark;
    kb.wShortsMinLight = cfg.wasdalWhiteShortsMinLight;
    kb.nShortsMaxLight = cfg.wasdalNavyShortsMaxLight;
    kb.whiteTeamInt    = static_cast<int>(whiteTeam);
    return sax::fnv1a64(&kb, sizeof(kb));
}

} // namespace

void Pipeline::Impl::loadJerseySidecarLocked(const std::string& tracksPath) {
    jerseyCacheFile.clear();
    jerseyCacheKey   = 0;
    jerseyCacheDirty = false;
    if (tracksPath.empty() || !cache.isOpen() || cache.frameCount() <= 0 ||
        cache.frameCount() > static_cast<int>(kReplayJerseySlots)) {
        return;
    }
    std::filesystem::path trkFs;
    sax::FileFingerprint trkFp;
    if (!sax::resolveExistingInputFile(tracksPath, trkFs, &trkFp) ||
        !sax::isCacheableSourcePath(trkFs, trkFp.size)) {
        return;
    }
    std::filesystem::path vidFs;
    sax::FileFingerprint vidFp;
    const std::string vidPath =
        cache.cacheDir() + (cache.isH264Mp4() ? "/frames.mp4"
                                              : (cache.isJpegPack() ? "/frames.mjpg" : "/frames.bin"));
    if (!sax::resolveExistingInputFile(vidPath, vidFs, &vidFp)) {
        return;
    }

    jerseyCacheKey  = computeJerseySidecarKey(trkFp, vidFp, cache, spec, cfg, whiteJerseyTeam);
    jerseyCacheFile = trkFs.parent_path() / "jerseys.bvcache";

    sax::MappedReadOnlyFile mf;
    if (!mf.open(jerseyCacheFile) || mf.size() < sizeof(JerseySidecarHdr)) return;

    JerseySidecarHdr hdr{};
    std::memcpy(&hdr, mf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "BVJRSY01", 8) != 0 || hdr.version != 1u ||
        hdr.cacheKey != jerseyCacheKey ||
        static_cast<int>(hdr.frameCount) != cache.frameCount()) {
        return;
    }
    const std::uint64_t entryBytes = static_cast<std::uint64_t>(hdr.entryCount) * sizeof(JerseySidecarEntry);
    const std::uint64_t pairBytes  = static_cast<std::uint64_t>(hdr.pairCount) * sizeof(JerseySidecarPair);
    if (static_cast<std::uint64_t>(mf.size()) != sizeof(JerseySidecarHdr) + entryBytes + pairBytes) {
        return;
    }
    const char* payload = mf.data() + sizeof(JerseySidecarHdr);
    if (sax::fnv1a64(payload, static_cast<std::size_t>(entryBytes + pairBytes)) != hdr.payloadFnv1a) {
        return;
    }

    const auto* entries = reinterpret_cast<const JerseySidecarEntry*>(payload);
    const auto* pairs   = reinterpret_cast<const JerseySidecarPair*>(payload + entryBytes);
    std::uint32_t validateCursor = 0;
    for (std::uint32_t i = 0; i < hdr.entryCount; ++i) {
        JerseySidecarEntry e{};
        std::memcpy(&e, entries + i, sizeof(e));
        if (e.frameIndex < 0 || e.frameIndex >= cache.frameCount() ||
            e.pairCount > hdr.pairCount - validateCursor) {
            return;
        }
        validateCursor += e.pairCount;
    }
    if (validateCursor != hdr.pairCount) return;

    if (replayJerseys.empty()) {
        replayJerseys.resize(kReplayJerseySlots);
        replayJerseyFrame.assign(kReplayJerseySlots, -1);
        replayJerseyGen.assign(kReplayJerseySlots, 0);
    }
    std::uint32_t cursor = 0;
    for (std::uint32_t i = 0; i < hdr.entryCount; ++i) {
        JerseySidecarEntry e{};
        std::memcpy(&e, entries + i, sizeof(e));
        const std::size_t slot = static_cast<std::size_t>(e.frameIndex) & (kReplayJerseySlots - 1u);
        ShirtList& dst = replayJerseys[slot];
        dst.clear();
        dst.reserve(e.pairCount);
        for (std::uint32_t k = 0; k < e.pairCount; ++k) {
            JerseySidecarPair pr{};
            std::memcpy(&pr, pairs + cursor + k, sizeof(pr));
            dst.emplace_back(pr.trackId, static_cast<Team>(pr.team));
        }
        replayJerseyFrame[slot] = e.frameIndex;
        replayJerseyGen[slot]   = jerseyCacheVersion;
        cursor += e.pairCount;
    }
}

void Pipeline::Impl::flushJerseySidecarLocked() const {
    if (!jerseyCacheDirty || jerseyCacheFile.empty() || jerseyCacheKey == 0 ||
        replayJerseys.size() != kReplayJerseySlots || replayJerseyGen.size() != kReplayJerseySlots) {
        return;
    }
    jerseyCacheDirty = false;

    std::vector<JerseySidecarEntry> entries;
    std::vector<JerseySidecarPair>  pairs;
    entries.reserve(1024);
    pairs.reserve(4096);
    for (std::size_t slot = 0; slot < kReplayJerseySlots; ++slot) {
        if (replayJerseyGen[slot] != jerseyCacheVersion) continue;
        const int fi = replayJerseyFrame[slot];
        if (fi < 0 || fi >= cache.frameCount()) continue;
        const ShirtList& list = replayJerseys[slot];
        entries.push_back({fi, static_cast<std::uint32_t>(list.size())});
        for (const auto& kv : list) {
            pairs.push_back({kv.first, static_cast<std::uint8_t>(kv.second), {0, 0, 0}});
        }
    }
    if (entries.empty()) return;

    const std::size_t entryBytes = entries.size() * sizeof(JerseySidecarEntry);
    const std::size_t pairBytes  = pairs.size() * sizeof(JerseySidecarPair);
    std::vector<char> buf(sizeof(JerseySidecarHdr) + entryBytes + pairBytes);
    char* payload = buf.data() + sizeof(JerseySidecarHdr);
    std::memcpy(payload, entries.data(), entryBytes);
    if (pairBytes > 0) std::memcpy(payload + entryBytes, pairs.data(), pairBytes);

    JerseySidecarHdr hdr{};
    std::memcpy(hdr.magic, "BVJRSY01", 8);
    hdr.version      = 1u;
    hdr.frameCount   = static_cast<std::uint32_t>(cache.frameCount());
    hdr.cacheKey     = jerseyCacheKey;
    hdr.entryCount   = static_cast<std::uint32_t>(entries.size());
    hdr.pairCount    = static_cast<std::uint32_t>(pairs.size());
    hdr.payloadFnv1a = sax::fnv1a64(payload, entryBytes + pairBytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    sax::writeFileAtomic(jerseyCacheFile, buf.data(), buf.size());
}

bool Pipeline::Impl::tracksCoexisted(int oldId, int newId, int startFrame, int endFrame) const {
    if (oldId < 0 || newId < 0) return false;
    ensureTrackSpansLocked();
    const auto spanOf = [this](int id) -> TrackSpan {
        if (id >= 0 && static_cast<std::size_t>(id) < trackSpans.size()) return trackSpans[static_cast<std::size_t>(id)];
        const auto it = trackSpanOverflow.find(id);
        return it == trackSpanOverflow.end() ? TrackSpan{} : it->second;
    };
    const TrackSpan sOld = spanOf(oldId);
    const TrackSpan sNew = spanOf(newId);
    if (sOld.last < 0 || sNew.last < 0) return false;
    const int lo = std::max({0, startFrame, sOld.first, sNew.first});
    const int hi = std::min({static_cast<int>(have.size()) - 1, endFrame, sOld.last, sNew.last});
    if (lo > hi) return false;
    for (int k = lo; k <= hi; ++k) {
        if (!have[static_cast<std::size_t>(k)]) continue;
        bool seenOld = false, seenNew = false;
        for (const Track& trk : results[static_cast<std::size_t>(k)].frame.tracks) {
            if (!trk.visible) continue;
            if (trk.id == oldId) seenOld = true;
            if (trk.id == newId) seenNew = true;
            if (seenOld && seenNew) return true;
        }
    }
    return false;
}

void Pipeline::Impl::applyReviewedNumber(int fIdx, int trkId, Track& q) const {
    const ReplayIdentity* identity = replayEntities.identityAt(fIdx, trkId);
    if (identity && identity->team == q.team && !identity->jersey.empty()) {
        q.jerseyNumber = identity->jersey;
    }
}

bool Pipeline::Impl::identifyTrackAt(int lookupFrame, Track& q) const {
    if (!replayIdentityValid) return false;
    if (const auto origin = replayEntities.resolveOrigin(lookupFrame, q.id)) {
        q.team = origin->team;
        q.replayTrackId = origin->track;
        if (origin->name) q.jerseyNumber = origin->name->jersey;
        return true;
    }
    return replayEntities.applyIdentity(lookupFrame, q);
}

void Pipeline::Impl::injectRescannedPlayers(
    int frameIndex, const FrameTracks& replay, std::vector<ReplayEstimate>& estimates) const {
    if (!replayIdentityValid) return;
    const auto* rescanned = replayEntities.rescannedAt(frameIndex);
    const CourtReference* court = courtReferences.find(frameIndex);
    if (!rescanned || !court) return;

    for (const ReplayRescannedPlayer& rp : *rescanned) {
        glm::vec2 cm = court->imageToCourt(rp.footPx);
        if (!insidePlayableBaselineMargin(spec, cm, cfg.courtMarginM, cfg.baselinePlayableInsetM)) continue;
        cm = clampToCourt(spec, cm);
        const auto overlapsAccepted = [&](const Track& existing) {
            if (!existing.visible) return false;
            if (rectIou(rp.box, existing.box) >= cfg.localRescanNmsIou) return true;
            return existing.team == rp.team && glm::distance(cm, existing.courtM) < 0.45f;
        };
        if (std::any_of(replay.tracks.begin(), replay.tracks.end(), overlapsAccepted) ||
            std::any_of(estimates.begin(), estimates.end(), [&](const ReplayEstimate& est) {
                return overlapsAccepted(est.track);
            })) continue;

        Track q;
        q.id = rp.trackId;
        q.team = rp.team;
        q.box = rp.box;
        q.footPx = rp.footPx;
        q.courtM = cm;
        q.confidence = cfg.replayPlayerConf;
        q.visible = true;
        q.onCourt = false;
        q.positionEstimated = false;
        q.replayEstimated = true;
        applyReviewedNumber(frameIndex, q.id, q);
        estimates.push_back({q, true, false, cfg.minTrackSeen, true});
    }
}

void Pipeline::Impl::injectVerifiedFeet(
    int frameIndex, const FrameTracks& replay, std::vector<ReplayEstimate>& estimates) const {
    if (!replayIdentityValid) return;
    const auto* feetList = replayEntities.feetAt(frameIndex);
    const CourtReference* court = courtReferences.find(frameIndex);
    if (!feetList || !court) return;

    for (const ReplayFoot& foot : *feetList) {
        Track q;
        q.id = foot.trackId;
        q.team = foot.team;
        applyReviewedNumber(frameIndex, q.id, q);
        q.footPx = foot.imagePx;
        q.courtM = court->imageToCourt(q.footPx);
        if (!insideCourt(spec, q.courtM, 0.f)) continue;
        const auto samePlayer = [&](const Track& player) {
            return player.id == q.id || player.selectionId() == q.selectionId();
        };
        if (std::any_of(replay.tracks.begin(), replay.tracks.end(), samePlayer) ||
            std::any_of(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) {
                return e.track.visible && samePlayer(e.track);
            })) continue;

        q.visible = false;
        q.positionEstimated = q.replayEstimated = q.recoveredFoot = true;
        estimates.erase(std::remove_if(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) {
            return samePlayer(e.track);
        }), estimates.end());
        estimates.push_back({q, true, true, cfg.minTrackSeen, true});
    }
}

void Pipeline::Impl::enforceTeamCap(int frameIndex, FrameTracks& replay, const FlatIdMap<ReplayEvidence>& ids,
                                    const std::function<void()>& ensureCurrentShirts) const {
    const int cap = std::max(0, cfg.maxPerTeam);
    for (Team team : {Team::A, Team::B}) {
        int count = 0;
        for (const Track& tr : replay.tracks) {
            if (tr.team == team) ++count;
        }
        if (count <= cap) continue;
        if (ensureCurrentShirts) ensureCurrentShirts();

        std::vector<std::size_t> members;
        members.reserve(static_cast<std::size_t>(count));
        for (std::size_t i = 0; i < replay.tracks.size(); ++i) {
            if (replay.tracks[i].team == team) members.push_back(i);
        }

        auto scoreOf = [&](std::size_t idx) {
            const Track& tr = replay.tracks[idx];
            const ReplayEvidence* ev = ids.find(tr.id);
            const int jVotes = ev ? ev->jerseyVotes[static_cast<int>(team)] : 0;
            const bool verifiedId = !tr.jerseyNumber.empty() || tr.recoveredFoot;
            const bool verifiedOverride = replayIdentityValid &&
                (replayEntities.teamOverrideAt(frameIndex, tr.id) == team ||
                 replayEntities.reacquiredAt(frameIndex, tr.id) != nullptr);
            const bool inBounds = insideCourt(spec, tr.courtM, 0.f);
            const float marginX = std::min(tr.courtM.x, spec.length - tr.courtM.x);
            const float marginY = std::min(tr.courtM.y, spec.width - tr.courtM.y);
            const float depth   = std::clamp(std::min(marginX, marginY), -1.f, 1.5f);
            return std::tuple<int, int, int, int, int, float, float>(
                verifiedId ? 1 : 0,
                verifiedOverride ? 1 : 0,
                inBounds ? 1 : 0,
                jVotes > 0 ? 1 : 0,
                (tr.visible && !tr.replayEstimated) ? 1 : 0,
                depth + tr.confidence * 2.0f,
                tr.confidence);
        };
        std::sort(members.begin(), members.end(), [&](std::size_t a, std::size_t b) {
            return scoreOf(a) > scoreOf(b);
        });
        std::vector<std::uint8_t> drop(replay.tracks.size(), 0);
        for (int k = cap; k < static_cast<int>(members.size()); ++k) {
            drop[members[static_cast<std::size_t>(k)]] = 1;
        }
        std::size_t writeIdx = 0;
        for (std::size_t i = 0; i < replay.tracks.size(); ++i) {
            if (drop[i]) continue;
            if (writeIdx != i) replay.tracks[writeIdx] = std::move(replay.tracks[i]);
            ++writeIdx;
        }
        replay.tracks.resize(writeIdx);
    }
}

std::vector<std::pair<int, ReplayOnlineHandoff>> Pipeline::Impl::matchOnlineHandoffs(
    const FrameResult& current, const FlatIdMap<ReplayEvidence>& ids,
    double handoffWindow) const {
    std::vector<std::pair<int, ReplayOnlineHandoff>> onlineHandoffs;
    if (!playerOnlyResults) return onlineHandoffs;

    const int frameIndex = current.frame.frameIndex;
    const double t = current.frame.timeSec;
    const ShirtList* currentShirts = nullptr;
    bool currentShirtsLoaded = false;
    struct HandoffEdge {
        float cost;
        int oldId;
        int newId;
        Team team;
        int rootId;
        std::string jersey;
    };
    std::vector<HandoffEdge> edges;
    ids.forEachSorted([&](int oldId, const ReplayEvidence& oldEv) {
        if (oldId < 0 || !oldEv.before || (oldEv.current && oldEv.current->visible)) return;
        const double dt = t - oldEv.before.time();
        if (!(dt > 0.0 && dt <= handoffWindow)) return;

        Track prior = *oldEv.before.track;
        identifyTrackAt(oldEv.before.index(), prior);
        if (prior.team == Team::Unknown) return;
        const glm::vec2 pOld = cachedReplayCourtMForTrackLocked(*oldEv.before.track, oldEv.before.index());
        const auto vOld = cachedTrackVelocityMpsLocked(oldId, oldEv.before.index(), -1);
        glm::vec2 pPred = pOld + (vOld ? (*vOld * static_cast<float>(dt)) : glm::vec2(0.f));
        if (oldEv.after && oldEv.after.time() > oldEv.before.time() &&
            (oldEv.after.time() - oldEv.before.time()) <= handoffWindow) {
            const glm::vec2 pAfter = cachedReplayCourtMForTrackLocked(*oldEv.after.track, oldEv.after.index());
            const double span = oldEv.after.time() - oldEv.before.time();
            if (cfg.replayMotion.allows(pOld, pAfter, span)) {
                pPred = glm::mix(pOld, pAfter, static_cast<float>(dt / span));
            }
        }
        const float maxPredErr = cfg.replayHandoffRadiusM + cfg.replayHandoffDriftMps * static_cast<float>(dt);

        ids.forEachSorted([&](int newId, const ReplayEvidence& newEv) {
            if (newId < 0 || newId == oldId || !newEv.current || !newEv.current->visible || newEv.current->onCourt) return;
            if (newEv.before ||
                (replayIdentityValid && (replayEntities.reacquiredAt(frameIndex, newId) != nullptr ||
                                         replayEntities.identityAt(frameIndex, newId) != nullptr))) return;
            const Track& cand = *newEv.current;
            if (cand.occluded || cand.confidence < cfg.replayHandoffMinConf ||
                !insideCourt(spec, cand.courtM, cfg.courtMarginM)) return;
            if (!cfg.replayMotion.allows(pOld, cand.courtM, dt)) return;
            const float predErr = glm::distance(pPred, cand.courtM);
            if (predErr > maxPredErr) return;

            // Mutual exclusion check: the two IDs cannot coexist as distinct visible targets within the handoff window.
            const int checkEnd = oldEv.after ? std::min(oldEv.after.index(), frameIndex + 8) : frameIndex;
            if (tracksCoexisted(oldId, newId, oldEv.before.index() - 2, checkEnd)) return;

            float dirPenalty = 0.f;
            if (vOld && glm::length(*vOld) >= 1.2f) {
                const auto vNew = cachedTrackVelocityMpsLocked(newId, frameIndex, +1);
                if (vNew && glm::length(*vNew) >= 1.2f) {
                    const float cosAng = glm::dot(glm::normalize(*vOld), glm::normalize(*vNew));
                    if (cosAng < -0.25f) return;
                    dirPenalty = 0.15f * (1.f - cosAng);
                }
            }

            if (!currentShirtsLoaded) {
                currentShirtsLoaded = true;
                if (whiteJerseyTeam != Team::Unknown) currentShirts = sampledJerseys(current);
            }
            int sameVotes = newEv.jerseyVotes[static_cast<int>(prior.team)];
            const Team otherTeam = prior.team == Team::A ? Team::B : Team::A;
            int oppVotes = newEv.jerseyVotes[static_cast<int>(otherTeam)];
            const Team curShirt = findShirtTeam(currentShirts, newId);
            if (curShirt == prior.team) ++sameVotes;
            else if (curShirt == otherTeam) ++oppVotes;
            if (replayIdentityValid) {
                const Team ov = replayEntities.teamOverrideAt(frameIndex, newId);
                if (ov == prior.team) ++sameVotes;
                else if (ov == otherTeam) ++oppVotes;
            }
            if (sameVotes < 1 || oppVotes > 0) return;

            const int rootId = prior.replayTrackId >= 0 ? prior.replayTrackId : oldId;
            edges.push_back({predErr + dirPenalty, oldId, newId, prior.team, rootId, prior.jerseyNumber});
        });
    });
    if (edges.empty()) return onlineHandoffs;
    std::sort(edges.begin(), edges.end(), [](const HandoffEdge& a, const HandoffEdge& b) {
        return a.cost < b.cost;
    });
    std::vector<int> usedOld;
    usedOld.reserve(edges.size());
    onlineHandoffs.reserve(edges.size());
    for (const HandoffEdge& edge : edges) {
        if (std::find(usedOld.begin(), usedOld.end(), edge.oldId) != usedOld.end()) continue;
        if (findOnlineHandoff(onlineHandoffs, edge.newId) != nullptr) continue;
        usedOld.push_back(edge.oldId);
        onlineHandoffs.emplace_back(edge.newId, ReplayOnlineHandoff{edge.rootId, edge.team, edge.jersey});
    }
    return onlineHandoffs;
}

void Pipeline::Impl::recoverScreenOcclusions(
    double t, double gap, double occGapWindow, double occHandoffWindow,
    const FlatIdMap<ReplayEvidence>& ids, const FlatIdMap<ReplayOccAnchors>& occAnchors,
    const FrameTracks& replay, std::vector<ReplayEstimate>& estimates) const {
    // Check whether a track is immediately adjacent to another visible player at an anchor frame (screen/body-occlusion vanish or reappear).
    const auto isOccludedAt = [&](const ReplayObservation& obs) -> bool {
        if (!obs) return false;
        const Track& self = *obs.track;
        for (const Track& peer : obs.frame->frame.tracks) {
            if (!peer.visible || peer.id == self.id) continue;
            if (!insideCourt(spec, peer.courtM, cfg.courtMarginM)) continue;
            if (rectIou(self.box, peer.box) >= cfg.replayOcclusionIou ||
                glm::distance(self.courtM, peer.courtM) <= cfg.replayOcclusionDistM) {
                return true;
            }
        }
        return false;
    };
    const auto isTrackVisibleNow = [&](int tid) {
        const ReplayEvidence* ev = ids.find(tid);
        return ev && ev->current && ev->current->visible;
    };
    const auto alreadyCovered = [&](int tid, int selId) {
        if (std::any_of(replay.tracks.begin(), replay.tracks.end(), [&](const Track& q) {
            return q.id == tid || (selId >= 0 && q.selectionId() == selId);
        })) return true;
        return std::any_of(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) {
            return (e.track.id == tid || (selId >= 0 && e.track.selectionId() == selId)) &&
                   (e.track.visible || e.bridged);
        });
    };
    const auto teamMeasuredCount = [&](Team team) {
        int n = 0;
        for (const Track& q : replay.tracks) {
            if (q.team == team) ++n;
        }
        return n;
    };
    const auto teamOccupiedCount = [&](Team team) {
        int n = teamMeasuredCount(team);
        for (const ReplayEstimate& e : estimates) {
            if (e.track.team == team && (e.track.visible || e.bridged || e.track.recoveredFoot)) ++n;
        }
        return n;
    };

    // 1) Same-ID screen-occlusion bidirectional bridge (0.30s < span <= 1.00s)
    occAnchors.forEachSorted([&](int tid, const ReplayOccAnchors& oa) {
        if (!oa.before || !oa.after || isTrackVisibleNow(tid)) return;
        if (oa.before.track->team == Team::Unknown || oa.before.track->team != oa.after.track->team) return;
        if (teamMeasuredCount(oa.before.track->team) >= cfg.maxPerTeam) return;
        if (!isOccludedAt(oa.before) && !isOccludedAt(oa.after)) return;
        const double span = oa.after.time() - oa.before.time();
        if (!(span > gap && span <= occGapWindow)) return;

        Track q = *oa.before.track;
        q.jerseyNumber.clear();
        bool identified = identifyTrackAt(oa.before.index(), q);
        if (q.jerseyNumber.empty() &&
            (!replayIdentityValid || !replayEntities.crossesSegmentBoundary(tid, oa.before.index(), oa.after.index()))) {
            Track afterProbe = *oa.after.track;
            afterProbe.jerseyNumber.clear();
            if (identifyTrackAt(oa.after.index(), afterProbe) && afterProbe.team == q.team && !afterProbe.jerseyNumber.empty()) {
                q.jerseyNumber = afterProbe.jerseyNumber;
                q.replayTrackId = afterProbe.replayTrackId;
                identified = true;
            }
        }
        if (alreadyCovered(tid, q.selectionId())) return;

        const glm::vec2 p0 = cachedReplayCourtMForTrackLocked(*oa.before.track, oa.before.index());
        const glm::vec2 p1 = cachedReplayCourtMForTrackLocked(*oa.after.track, oa.after.index());
        if (!cfg.replayMotion.allows(p0, p1, span)) return;

        const float u = static_cast<float>((t - oa.before.time()) / span);
        const auto vIn  = cachedTrackVelocityMpsLocked(tid, oa.before.index(), -1);
        const auto vOut = cachedTrackVelocityMpsLocked(tid, oa.after.index(), +1);
        q.courtM = clampToCourt(spec, replayHermitePos(p0, p1, vIn, vOut, span, u));
        q.courtM = separateFromOccluder(q.courtM, replay.tracks, q.id, cfg.replayMinSeparationM, spec);
        q.visible = false;
        q.onCourt = false;
        q.replayEstimated = true;
        q.lostSec = static_cast<float>(t - oa.before.time());
        estimates.erase(std::remove_if(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) {
            return e.track.id == tid || e.track.selectionId() == q.selectionId();
        }), estimates.end());
        estimates.push_back({q, true, true, cfg.minTrackSeen, identified, true});
    });

    // 2) Cross-ID screen bidirectional reconnect (oldId vanishes in screener cluster, newId reappears on same team within 1.20s without coexisting)
    struct ScreenLinkEdge {
        float cost;
        int oldId;
        int newId;
        glm::vec2 p0;
        glm::vec2 p1;
    };
    std::vector<ScreenLinkEdge> screenEdges;
    occAnchors.forEachSorted([&](int oldId, const ReplayOccAnchors& oldOa) {
        if (!oldOa.before || oldOa.after || isTrackVisibleNow(oldId)) return;
        if (!isOccludedAt(oldOa.before)) return;
        const Team oldTeam = oldOa.before.track->team;
        if (oldTeam == Team::Unknown || teamOccupiedCount(oldTeam) >= cfg.maxPerTeam) return;
        if (replayIdentityValid && replayEntities.hasOpposingRecentIdentity(oldOa.before.index(), oldId, oldTeam)) return;
        Track probe = *oldOa.before.track;
        probe.jerseyNumber.clear();
        identifyTrackAt(oldOa.before.index(), probe);
        if (alreadyCovered(oldId, probe.selectionId())) return;

        const glm::vec2 p0 = cachedReplayCourtMForTrackLocked(*oldOa.before.track, oldOa.before.index());
        const auto vIn = cachedTrackVelocityMpsLocked(oldId, oldOa.before.index(), -1);
        occAnchors.forEachSorted([&](int newId, const ReplayOccAnchors& newOa) {
            if (newId == oldId || newOa.before || !newOa.after || isTrackVisibleNow(newId)) return;
            if (newOa.after.track->team != oldTeam || alreadyCovered(newId, newId)) return;
            const double span = newOa.after.time() - oldOa.before.time();
            if (!(span > gap && span <= occHandoffWindow)) return;
            if (tracksCoexisted(oldId, newId, oldOa.before.index() - 2, newOa.after.index() + 2)) return;
            const glm::vec2 p1 = cachedReplayCourtMForTrackLocked(*newOa.after.track, newOa.after.index());
            if (!cfg.replayMotion.allows(p0, p1, span)) return;
            const glm::vec2 pPred = p0 + (vIn ? (*vIn * static_cast<float>(span)) : glm::vec2(0.f));
            const float err = 0.6f * glm::distance(p0, p1) + 0.4f * glm::distance(pPred, p1);
            screenEdges.push_back({err, oldId, newId, p0, p1});
        });
    });
    if (screenEdges.empty()) return;
    std::sort(screenEdges.begin(), screenEdges.end(), [](const ScreenLinkEdge& a, const ScreenLinkEdge& b) {
        return a.cost < b.cost;
    });
    std::vector<int> usedOld, usedNew;
    usedOld.reserve(screenEdges.size());
    usedNew.reserve(screenEdges.size());
    for (const ScreenLinkEdge& edge : screenEdges) {
        const ReplayOccAnchors* oldOaPtr = occAnchors.find(edge.oldId);
        const ReplayOccAnchors* newOaPtr = occAnchors.find(edge.newId);
        if (!oldOaPtr || !newOaPtr) continue;
        const ReplayOccAnchors& oldOa = *oldOaPtr;
        if (teamOccupiedCount(oldOa.before.track->team) >= cfg.maxPerTeam) continue;
        if (std::find(usedOld.begin(), usedOld.end(), edge.oldId) != usedOld.end()) continue;
        if (std::find(usedNew.begin(), usedNew.end(), edge.newId) != usedNew.end()) continue;
        usedOld.push_back(edge.oldId);
        usedNew.push_back(edge.newId);
        const ReplayOccAnchors& newOa = *newOaPtr;
        const double span = newOa.after.time() - oldOa.before.time();
        const float u = static_cast<float>((t - oldOa.before.time()) / span);
        const auto vIn  = cachedTrackVelocityMpsLocked(edge.oldId, oldOa.before.index(), -1);
        const auto vOut = cachedTrackVelocityMpsLocked(edge.newId, newOa.after.index(), +1);

        Track q = *oldOa.before.track;
        q.courtM = clampToCourt(spec, replayHermitePos(edge.p0, edge.p1, vIn, vOut, span, u));
        q.courtM = separateFromOccluder(q.courtM, replay.tracks, q.id, cfg.replayMinSeparationM, spec);
        q.visible = false;
        q.onCourt = false;
        q.replayEstimated = true;
        q.lostSec = static_cast<float>(t - oldOa.before.time());
        q.jerseyNumber.clear();
        bool identified = identifyTrackAt(oldOa.before.index(), q);
        if (q.jerseyNumber.empty()) {
            Track afterProbe = *newOa.after.track;
            afterProbe.jerseyNumber.clear();
            if (identifyTrackAt(newOa.after.index(), afterProbe) && afterProbe.team == q.team && !afterProbe.jerseyNumber.empty()) {
                q.jerseyNumber = afterProbe.jerseyNumber;
                q.replayTrackId = afterProbe.replayTrackId;
                identified = true;
            }
        }
        if (alreadyCovered(edge.oldId, q.selectionId())) continue;
        estimates.erase(std::remove_if(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) {
            return e.track.id == edge.oldId || e.track.selectionId() == q.selectionId();
        }), estimates.end());
        estimates.push_back({q, true, true, cfg.minTrackSeen, identified, true});
    }
}

void Pipeline::Impl::finalizeReplayMarkers(
    int frameIndex, std::vector<ReplayEstimate>& estimates, FrameTracks& replay,
    const FlatIdMap<ReplayEvidence>& ids, const std::function<void()>& ensureCurrentShirts,
    const std::function<void(Track&&)>& insertMarker) const {
    // Stable history wins a slot before a newly appearing detection. An isolated miss
    // does not force established markers to compete again on instantaneous confidence.
    std::stable_sort(estimates.begin(), estimates.end(), [](const ReplayEstimate& a, const ReplayEstimate& b) {
        if (a.screenBridged != b.screenBridged) return !a.screenBridged;
        const bool aMeasured = a.jerseyObserved && a.track.visible;
        const bool bMeasured = b.jerseyObserved && b.track.visible;
        if (aMeasured != bMeasured) return aMeasured;
        if (a.track.recoveredFoot != b.track.recoveredFoot) return a.track.recoveredFoot;
        if (a.hadConfirmedTeam != b.hadConfirmedTeam) return a.hadConfirmedTeam;
        if (a.hadConfirmedTeam && a.bridged != b.bridged) return a.bridged;
        if (a.support != b.support) return a.support > b.support;
        return a.track.id < b.track.id;
    });
    std::array<bool, 3> observedTeam{};
    for (ReplayEstimate& e : estimates) {
        // If an invisible old ID strongly overlaps a same-team visible box and never coexisted with it
        // recently, the tracker switched IDs on the same player (or left a truncated half-body predecessor
        // box contained inside the new full-height box): merge/suppress to avoid duplicate markers.
        if (!e.track.visible && !e.track.recoveredFoot && e.track.team != Team::Unknown) {
            auto handoffTarget = std::find_if(replay.tracks.begin(), replay.tracks.end(), [&](const Track& displayed) {
                if (!displayed.visible || displayed.team != e.track.team || displayed.id == e.track.id) return false;
                const bool classicHandoff =
                    displayed.jerseyNumber.empty() &&
                    glm::distance(displayed.courtM, e.track.courtM) <= cfg.replayMergeDistM &&
                    rectIou(displayed.box, e.track.box) >= cfg.replayMergeIou;
                const bool truncatedGhost =
                    !e.bridged &&
                    boxContainment(e.track.box, displayed.box) >= cfg.replayMergeContainment;
                if (!classicHandoff && !truncatedGhost) return false;
                return !tracksCoexisted(e.track.id, displayed.id, frameIndex - cfg.replayMergeCoexistFrames, frameIndex);
            });
            if (handoffTarget != replay.tracks.end()) {
                if (handoffTarget->jerseyNumber.empty() && !e.track.jerseyNumber.empty()) {
                    const bool numberTaken = std::any_of(replay.tracks.begin(), replay.tracks.end(), [&](const Track& q) {
                        return q.team == e.track.team && q.jerseyNumber == e.track.jerseyNumber;
                    });
                    if (!numberTaken) handoffTarget->jerseyNumber = e.track.jerseyNumber;
                }
                if (handoffTarget->replayTrackId < 0) {
                    handoffTarget->replayTrackId = e.track.replayTrackId >= 0 ? e.track.replayTrackId : e.track.id;
                }
                continue;
            }
        }
        // A verified player's hold survives nearby boxes until that same identity gets a slot.
        // Bidirectional bridged screen-occlusion points also survive overlapping screener boxes.
        if (!e.track.visible && !e.bridged && !e.track.recoveredFoot && e.track.jerseyNumber.empty() && e.track.replayTrackId < 0 &&
            std::any_of(replay.tracks.begin(), replay.tracks.end(), [&](const Track& displayed) {
                return displayed.visible && (e.track.team == Team::Unknown || displayed.team == e.track.team) &&
                       glm::distance(displayed.courtM, e.track.courtM) <= cfg.courtMarginM &&
                       rectIou(displayed.box, e.track.box) >= cfg.trackIouGate;
            })) continue;
        // An open-ended unbridged invisible hold must never overflow an already-full team
        // or cause enforceTeamCap to evict an active visible or bidirectionally bridged player.
        if (!e.track.visible && !e.bridged && !e.track.recoveredFoot && e.track.team != Team::Unknown &&
            std::count_if(replay.tracks.begin(), replay.tracks.end(),
                          [&](const Track& q) { return q.team == e.track.team; }) >= cfg.maxPerTeam) {
            continue;
        }
        if (e.track.team == Team::Unknown && e.track.visible) {
            if (ensureCurrentShirts) ensureCurrentShirts();
            if (const ReplayEvidence* ev = ids.find(e.track.id)) {
                const int va = ev->jerseyVotes[static_cast<int>(Team::A)];
                const int vb = ev->jerseyVotes[static_cast<int>(Team::B)];
                if (va > 0 && vb == 0) e.track.team = Team::A;
                else if (vb > 0 && va == 0) e.track.team = Team::B;
            }
        }
        if (e.track.team == Team::Unknown) continue;
        const auto team = static_cast<int>(e.track.team);
        if (e.jerseyObserved) observedTeam[team] = true;
        else if ((!e.hadConfirmedTeam || (!e.bridged && observedTeam[team])) &&
            std::count_if(replay.tracks.begin(), replay.tracks.end(),
                          [&](const Track& q) { return q.team == e.track.team; }) >= cfg.maxPerTeam) {
            continue;
        }
        insertMarker(std::move(e.track));
    }
}

} // namespace bv
