// PipelineReplay -- Stage 2 bidirectional replay synthesis entrypoints and
// evidence window orchestrator (`computeReplayTracksLocked`, `replayTracks`,
// `replayTracksAt`, `cameraFootprint`).

#include "app/PipelineInternal.h"
#include "app/ReplayMotion.h"

namespace bv {
namespace {

bool sameFloat(float a, float b) {
    return (std::isnan(a) && std::isnan(b)) || a == b;
}

bool sameReplayInput(const FrameResult& a, const FrameResult& b) {
    if (a.frame.frameIndex != b.frame.frameIndex ||
        a.frame.timeSec != b.frame.timeSec ||
        a.calib.valid != b.calib.valid ||
        a.calib.trusted != b.calib.trusted ||
        a.calib.heldFrames != b.calib.heldFrames ||
        a.frame.tracks.size() != b.frame.tracks.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.frame.tracks.size(); ++i) {
        const Track& x = a.frame.tracks[i];
        const Track& y = b.frame.tracks[i];
        if (x.id != y.id ||
            x.replayTrackId != y.replayTrackId ||
            x.team != y.team ||
            x.visible != y.visible ||
            x.onCourt != y.onCourt ||
            x.occluded != y.occluded ||
            x.positionEstimated != y.positionEstimated ||
            x.replayEstimated != y.replayEstimated ||
            x.recoveredFoot != y.recoveredFoot ||
            !sameFloat(x.confidence, y.confidence) ||
            !sameFloat(x.courtM.x, y.courtM.x) ||
            !sameFloat(x.courtM.y, y.courtM.y) ||
            !sameFloat(x.box.x, y.box.x) ||
            !sameFloat(x.box.y, y.box.y) ||
            !sameFloat(x.box.width, y.box.width) ||
            !sameFloat(x.box.height, y.box.height) ||
            x.jerseyNumber != y.jerseyNumber) {
            return false;
        }
    }
    return true;
}

} // namespace

FrameTracks Pipeline::Impl::computeReplayTracksLocked(const FrameResult& current,
                                                      bool isCanonicalResult,
                                                      int depth) const {
    const Impl& d = *this;
    const int frameIndex = current.frame.frameIndex;
    const double t = current.frame.timeSec;
    FrameTracks replay{frameIndex, t, {}};
    if (!current.calib.trusted || !current.calib.valid) return replay;

    // Fast O(1) path for pre-smoothed full-game binary ClipBundles (tracks.bvbin + entities.bvbin).
    if (d.binaryFullGame) {
        replay.tracks.reserve(current.frame.tracks.size());
        for (const Track& q : current.frame.tracks) {
            if ((q.visible || q.replayEstimated) && q.onCourt && q.team != Team::Unknown &&
                insideCourt(d.spec, q.courtM, d.cfg.courtMarginM)) {
                replay.tracks.push_back(q);
            }
        }
        replay.ball = d.replayBallAtLocked(frameIndex);
        return replay;
    }

    // Cold-start forward seed: when the opening frame of a calibrated shot has zero visible tracks
    // (due to Tracker::nInit >= 2), seed from frameIndex + 1 under the same lock without copying FrameResult.
    const bool hasAnyVisible = std::any_of(current.frame.tracks.begin(), current.frame.tracks.end(),
                                           [](const Track& q) { return q.visible; });
    if (depth == 0 && !hasAnyVisible && frameIndex >= 0 &&
        frameIndex + 1 < static_cast<int>(d.have.size()) &&
        d.have[static_cast<std::size_t>(frameIndex + 1)]) {
        const bool prevSame = frameIndex > 0 &&
                              d.have[static_cast<std::size_t>(frameIndex - 1)] &&
                              sameReplayShot(d.results[static_cast<std::size_t>(frameIndex - 1)], current);
        const FrameResult& nextRef = d.results[static_cast<std::size_t>(frameIndex + 1)];
        if (!prevSame && sameReplayShot(current, nextRef) &&
            std::any_of(nextRef.frame.tracks.begin(), nextRef.frame.tracks.end(),
                        [](const Track& q) { return q.visible; })) {
            FrameTracks seeded = computeReplayTracksLocked(nextRef, true, depth + 1);
            seeded.frameIndex = frameIndex;
            seeded.timeSec = t;
            seeded.ball = d.replayBallAtLocked(frameIndex);
            for (Track& q : seeded.tracks) {
                q.replayEstimated = true;
            }
            return seeded;
        }
    }

    const bool canCache =
        frameIndex >= 0 &&
        frameIndex < static_cast<int>(d.have.size()) &&
        d.have[static_cast<std::size_t>(frameIndex)] != 0 &&
        (isCanonicalResult || sameReplayInput(current, d.results[static_cast<std::size_t>(frameIndex)]));
    if (canCache && !d.replayCache.empty()) {
        const std::size_t slot = static_cast<std::size_t>(frameIndex) & (kReplayCacheSlots - 1u);
        if (d.replayCacheGen[slot] == d.resultsVersion &&
            d.replayCache[slot].frameIndex == frameIndex) {
            FrameTracks cached = d.replayCache[slot];
            cached.ball = d.replayBallAtLocked(frameIndex);
            return cached;
        }
    }
    const FrameResult& srcFrame =
        canCache ? d.results[static_cast<std::size_t>(frameIndex)] : current;

    const auto hasAuthoritativeTeam = [&](int fIdx, int tid) {
        if (!d.replayIdentityValid) return false;
        if (d.replayEntities.identityAt(fIdx, tid) != nullptr) return true;
        if (d.replayEntities.teamOverrideAt(fIdx, tid) != Team::Unknown) return true;
        return d.replayEntities.resolveOrigin(fIdx, tid).has_value();
    };
    const int cacheH = d.cache.height();
    const float bottomLimit = static_cast<float>(cacheH) - 16.f;
    const float maxSidelineY = d.spec.width + 0.08f;
    const auto isExcludedOrSidelineArtifact = [&](int fIdx, const Track& q) -> bool {
        if (d.replayIdentityValid && d.replayEntities.isExcludedAt(fIdx, q.id)) return true;
        if (!q.visible) return false;
        const bool smallBox = cacheH > 0 && q.box.y + q.box.height < bottomLimit &&
                              q.box.height < 88.f &&
                              q.box.height < 1.55f * std::max(1.f, q.box.width);
        const bool outOfSideline = std::isfinite(q.courtM.y) &&
                                   (q.courtM.y < -0.08f || q.courtM.y > maxSidelineY);
        if (!smallBox && !outOfSideline) return false;
        return !hasAuthoritativeTeam(fIdx, q.id);
    };

    FlatIdMap<ReplayEvidence>& ids = d.scratchIds;
    ids.clear();
    std::vector<std::size_t> measuredTrackIndices;
    measuredTrackIndices.reserve(current.frame.tracks.size());
    for (std::size_t ti = 0; ti < current.frame.tracks.size(); ++ti) {
        const Track& q = current.frame.tracks[ti];
        if (isExcludedOrSidelineArtifact(frameIndex, q)) continue;
        ids[q.id].current = &q;
        if (q.visible && q.onCourt && insideCourt(d.spec, q.courtM, d.cfg.courtMarginM)) {
            replay.tracks.push_back(q);
            measuredTrackIndices.push_back(ti);
        }
    }

    replay.ball = d.replayBallAtLocked(frameIndex);
    for (std::size_t mi = 0; mi < replay.tracks.size(); ++mi) {
        Track& q = replay.tracks[mi];
        q.courtM = canCache
            ? d.cachedReplayCourtMLocked(frameIndex, measuredTrackIndices[mi])
            : replayCourtM(q, frameIndex, d.results, d.have, d.cfg);
    }
    const auto reacquiredAt = [&](int track) -> const ReplayReacquisition* {
        return d.replayIdentityValid ? d.replayEntities.reacquiredAt(frameIndex, track) : nullptr;
    };
    const auto identify = [&](Track& q) {
        return d.identifyTrackAt(frameIndex, q);
    };
    const auto insertMarker = [&](Track&& q) {
        const auto same = std::find_if(replay.tracks.begin(), replay.tracks.end(), [&](const Track& displayed) {
            return displayed.selectionId() == q.selectionId();
        });
        if (same != replay.tracks.end()) {
            if (!q.visible) return;
            if (!same->visible) {
                *same = std::move(q);
                return;
            }
            if (rectIou(same->box, q.box) >= d.cfg.replayDuplicateIou &&
                glm::distance(same->courtM, q.courtM) <= d.cfg.courtMarginM) {
                if ((same->onCourt == q.onCourt && q.confidence > same->confidence) || (!same->onCourt && q.onCourt))
                    *same = std::move(q);
                return;
            }
            // The two boxes have distinct positions. Keep the closest direct identity evidence.
            const auto direct = [&](const Track& player) {
                const auto* identity = d.replayEntities.identityAt(frameIndex, player.id);
                return identity && identity->team == player.team && !identity->jersey.empty() &&
                       identity->jersey == player.jerseyNumber;
            };
            Track& conflicting = direct(q) && !direct(*same) ? *same : q;
            conflicting.jerseyNumber.clear();
            conflicting.replayTrackId = -1;
        }
        if (replay.tracks.size() < static_cast<std::size_t>(2 * std::max(0, d.cfg.maxPerTeam)))
            replay.tracks.push_back(std::move(q));
    };
    const auto supportsPlayer = [&](const Track& q, float minimumConfidence) {
        return !q.occluded && q.confidence >= minimumConfidence &&
               insideCourt(d.spec, q.courtM, d.cfg.courtMarginM);
    };
    const auto confirmed = [&](const Track& q) {
        return q.onCourt && q.team != Team::Unknown && insideCourt(d.spec, q.courtM, 0.f);
    };
    constexpr double kTimeEpsilon = 1e-6;
    const double gap = d.cfg.replayGapSec + kTimeEpsilon;
    const double edgeWindow = d.cfg.replayEdgeSec + kTimeEpsilon;
    const double handoffWindow = d.cfg.replayHandoffSec + kTimeEpsilon;
    const double occGapWindow = std::max(gap, d.cfg.replayOcclusionGapSec + kTimeEpsilon);
    const double occHandoffWindow = std::max(occGapWindow, d.cfg.replayOcclusionHandoffSec + kTimeEpsilon);
    const int jerseyStride = std::max(1, static_cast<int>(std::lround(d.cache.fps() * d.cfg.replayJerseySampleSec)));
    const int requiredVotes = std::max(1, d.cfg.confirmFrames);
    struct IdentityNeighbors {
        ReplayObservation before, after;
        const ReplayIdentity* person = nullptr;
    };
    std::vector<std::pair<int, IdentityNeighbors>> identities;
    identities.reserve(16);
    const auto findIdentitySlot = [&](int key) -> IdentityNeighbors* {
        for (auto& kv : identities) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    };
    FlatIdMap<ReplayOccAnchors>& occAnchors = d.scratchOccAnchors;
    occAnchors.clear();
    if (canCache) d.ensureShotAndTrackMetaLocked();
    const bool useFastMeta =
        canCache &&
        d.shotIdsBuilt && d.trackFlagsBuilt &&
        frameIndex >= 0 &&
        static_cast<std::size_t>(frameIndex) < d.shotIds.size() &&
        static_cast<std::size_t>(frameIndex) < d.trackFlags.size();
    const int curShotId = useFastMeta ? d.shotIds[static_cast<std::size_t>(frameIndex)] : -1;

    if (d.whiteJerseyTeam != Team::Unknown) {
        const double backBaseWin = d.playerOnlyResults ? std::max({gap, edgeWindow, handoffWindow}) : gap;
        const double fwdBaseWin  = d.playerOnlyResults ? std::max({gap, edgeWindow}) : gap;
        int minSample = frameIndex;
        for (int i = frameIndex - 1; i >= 0; --i) {
            if (!d.have[static_cast<std::size_t>(i)]) break;
            const FrameResult& other = d.results[static_cast<std::size_t>(i)];
            const double elapsed = t - other.frame.timeSec;
            if (!(elapsed > 0.0 && elapsed <= backBaseWin)) break;
            if (useFastMeta ? (d.shotIds[static_cast<std::size_t>(i)] != curShotId)
                            : !sameReplayShot(current, other)) break;
            minSample = i;
        }
        int maxSample = frameIndex;
        for (int i = frameIndex + 1; i < static_cast<int>(d.have.size()); ++i) {
            if (!d.have[static_cast<std::size_t>(i)]) break;
            const FrameResult& other = d.results[static_cast<std::size_t>(i)];
            const double elapsed = other.frame.timeSec - t;
            if (!(elapsed > 0.0 && elapsed <= fwdBaseWin)) break;
            if (useFastMeta ? (d.shotIds[static_cast<std::size_t>(i)] != curShotId)
                            : !sameReplayShot(current, other)) break;
            maxSample = i;
        }
        const int firstAligned = ((minSample + jerseyStride - 1) / jerseyStride) * jerseyStride;
        for (int i = firstAligned; i <= maxSample; i += jerseyStride) {
            if (i == frameIndex) continue;
            const std::size_t jSlot = static_cast<std::size_t>(i) & (kReplayJerseySlots - 1u);
            if (!d.replayJerseyGen.empty() &&
                d.replayJerseyGen[jSlot] == d.jerseyCacheVersion &&
                d.replayJerseyFrame[jSlot] == i) {
                continue;
            }
            d.sampledJerseys(d.results[static_cast<std::size_t>(i)]);
        }
    }

    const bool useFastOcc =
        useFastMeta && curShotId >= 0 &&
        static_cast<std::size_t>(curShotId) < d.shotConfirmedTracks.size();
    if (useFastOcc) {
        const auto& shotTracks = d.shotConfirmedTracks[static_cast<std::size_t>(curShotId)];
        for (const auto& sct : shotTracks) {
            const auto& obs = sct.obs;
            if (obs.empty()) continue;
            auto it = std::lower_bound(
                obs.begin(), obs.end(), frameIndex,
                [](const Pipeline::Impl::ShotConfirmedTrack::Obs& o, int f) {
                    return o.frameIdx < f;
                });
            if (it != obs.begin()) {
                const auto& prevObs = *(it - 1);
                const FrameResult& other = d.results[static_cast<std::size_t>(prevObs.frameIdx)];
                const double elapsed = t - other.frame.timeSec;
                if (elapsed > 0.0 && elapsed <= occHandoffWindow &&
                    (!d.replayIdentityValid ||
                     !d.replayEntities.crossesConflictingIdentity(sct.trackId, frameIndex, prevObs.frameIdx))) {
                    occAnchors[sct.trackId].before = {&other.frame.tracks[prevObs.trackIdx], &other};
                }
            }
            auto itAfter = it;
            if (itAfter != obs.end() && itAfter->frameIdx == frameIndex) ++itAfter;
            if (itAfter != obs.end()) {
                const auto& nextObs = *itAfter;
                const FrameResult& other = d.results[static_cast<std::size_t>(nextObs.frameIdx)];
                const double elapsed = other.frame.timeSec - t;
                if (elapsed > 0.0 && elapsed <= occHandoffWindow &&
                    (!d.replayIdentityValid ||
                     !d.replayEntities.crossesConflictingIdentity(sct.trackId, frameIndex, nextObs.frameIdx))) {
                    occAnchors[sct.trackId].after = {&other.frame.tracks[nextObs.trackIdx], &other};
                }
            }
        }
    }

    int pastShotFrames = 0;
    for (int step : {-1, 1}) {
        const double baseWindow = d.playerOnlyResults
            ? std::max({gap, edgeWindow, step < 0 ? handoffWindow : gap})
            : gap;
        const double scanWindow = useFastOcc ? baseWindow : std::max(baseWindow, occHandoffWindow);
        for (int i = frameIndex + step; i >= 0 && i < static_cast<int>(d.have.size()); i += step) {
            if (!d.have[static_cast<std::size_t>(i)]) break;
            const FrameResult& other = d.results[static_cast<std::size_t>(i)];
            const double elapsed = (other.frame.timeSec - t) * step;
            // Use the same calibration anchor as shot-continuity evidence; stop searching on missing frames or untrusted calibration.
            if (!(elapsed > 0.0 && elapsed <= scanWindow)) {
                if (useFastOcc && step < 0 && pastShotFrames < d.cfg.minTrackSeen &&
                    elapsed > 0.0 && elapsed <= occHandoffWindow &&
                    d.shotIds[static_cast<std::size_t>(i)] == curShotId) {
                    ++pastShotFrames;
                    continue;
                }
                break;
            }
            if (useFastMeta ? (d.shotIds[static_cast<std::size_t>(i)] != curShotId)
                            : !sameReplayShot(current, other)) break;
            if (step < 0) ++pastShotFrames;
            const bool inBaseWindow = useFastOcc || (elapsed <= baseWindow);
            const ShirtList* shirts = inBaseWindow && d.whiteJerseyTeam != Team::Unknown && i % jerseyStride == 0
                ? d.sampledJerseys(other) : nullptr;
            const std::vector<std::uint8_t>* otherFlags =
                useFastMeta ? &d.trackFlags[static_cast<std::size_t>(i)] : nullptr;
            const auto& otherTracks = other.frame.tracks;
            for (std::size_t ti = 0; ti < otherTracks.size(); ++ti) {
                const Track& q = otherTracks[ti];
                if (!q.visible || q.occluded || q.id < 0) continue;
                const std::uint8_t fl = (otherFlags && ti < otherFlags->size()) ? (*otherFlags)[ti] : 0xFFu;
                const bool isConf = (fl != 0xFFu) ? ((fl & 2u) != 0) : confirmed(q);
                bool needOcc = false;
                if (!useFastOcc && isConf && elapsed <= occHandoffWindow) {
                    const ReplayOccAnchors* existingOa = occAnchors.find(q.id);
                    needOcc = !(existingOa && (step < 0 ? static_cast<bool>(existingOa->before)
                                                        : static_cast<bool>(existingOa->after)));
                }
                bool teamSeen   = false;
                bool playerSeen = false;
                if (inBaseWindow) {
                    teamSeen = elapsed <= (step < 0 ? handoffWindow : gap) && isConf;
                    if (d.playerOnlyResults && elapsed <= edgeWindow) {
                        playerSeen = (fl != 0xFFu)
                            ? ((fl & 4u) != 0)
                            : (supportsPlayer(q, d.cfg.replayPlayerConf) &&
                               (insideCourt(d.spec, q.courtM, 0.f) ||
                                (!q.positionEstimated &&
                                 insidePlayableBaselineMargin(d.spec, q.courtM, d.cfg.courtMarginM,
                                                              d.cfg.baselinePlayableInsetM))));
                    }
                }
                if (!needOcc && !teamSeen && !playerSeen) continue;
                const bool needIdBridge = step < 0
                    ? (d.replayIdentityValid && elapsed <= gap)
                    : (!identities.empty() && elapsed <= gap);
                if (step > 0 && !needOcc && !needIdBridge && !ids.contains(q.id)) continue;

                if ((fl != 0xFFu) ? ((fl & 1u) != 0) : isExcludedOrSidelineArtifact(i, q)) continue;
                if (d.replayIdentityValid &&
                    d.replayEntities.crossesConflictingIdentity(q.id, frameIndex, i)) {
                    continue;
                }
                if (needOcc) {
                    ReplayOccAnchors& oa = occAnchors[q.id];
                    ReplayObservation& occObs = step < 0 ? oa.before : oa.after;
                    if (!occObs) occObs = {&q, &other};
                }
                if (!teamSeen && !playerSeen) continue;
                if (d.replayIdentityValid && elapsed <= gap) {
                    const ReplayIdentity* person = d.replayEntities.identityAt(i, q.id);
                    if (person && person->selectionKey >= 0) {
                        const int key = person->selectionKey;
                        if (step < 0) {
                            IdentityNeighbors* history = findIdentitySlot(key);
                            if (!history) {
                                identities.push_back({key, {{&q, &other}, {}, person}});
                            } else if (!history->before) {
                                *history = {{&q, &other}, {}, person};
                            }
                        } else {
                            IdentityNeighbors* history = findIdentitySlot(key);
                            if (history && !history->after) history->after = {&q, &other};
                        }
                    }
                }
                if (step > 0 && !ids.contains(q.id)) continue;
                ReplayEvidence& e = ids[q.id];
                ReplayObservation& team = step < 0 ? e.before : e.after;
                ReplayObservation& player = step < 0 ? e.playerBefore : e.playerAfter;
                if (teamSeen && elapsed <= gap) ++e.confirmedVotes[static_cast<int>(q.team)];
                if (playerSeen && shirts) {
                    const Team shirt = findShirtTeam(shirts, q.id);
                    if (shirt != Team::Unknown) ++e.jerseyVotes[static_cast<int>(shirt)];
                }
                if (teamSeen && !team) team = {&q, &other};
                if (playerSeen && !player) player = {&q, &other};
                if (step < 0 && playerSeen) ++e.recent;
                if (step > 0 && playerSeen) ++e.futureRecent;
            }
        }
    }
    const bool nearShotStart = (pastShotFrames < d.cfg.minTrackSeen);
    ids.prepareSorted();
    occAnchors.prepareSorted();

    bool currentShirtsApplied = false;
    const auto ensureCurrentShirts = [&]() {
        if (currentShirtsApplied || !d.playerOnlyResults || d.whiteJerseyTeam == Team::Unknown) return;
        currentShirtsApplied = true;
        if (const ShirtList* curShirts = d.sampledJerseys(srcFrame)) {
            for (const auto& kv : *curShirts) {
                if (ReplayEvidence* ev = ids.find(kv.first)) {
                    ++ev->jerseyVotes[static_cast<int>(kv.second)];
                }
            }
        }
    };
    if (d.playerOnlyResults && d.whiteJerseyTeam != Team::Unknown) {
        const std::size_t jSlot = static_cast<std::size_t>(std::max(0, frameIndex)) & (kReplayJerseySlots - 1u);
        bool needCurShirts =
            canCache &&
            !d.replayJerseyGen.empty() &&
            d.replayJerseyGen[jSlot] == d.jerseyCacheVersion &&
            d.replayJerseyFrame[jSlot] == frameIndex;
        if (!needCurShirts) {
            for (const Track& q : current.frame.tracks) {
                if (!q.visible || q.occluded || q.confidence < d.cfg.replayHandoffMinConf ||
                    !insideCourt(d.spec, q.courtM, d.cfg.courtMarginM)) continue;
                if (hasAuthoritativeTeam(frameIndex, q.id)) continue;
                const ReplayEvidence* ev = ids.find(q.id);
                const int a = ev ? ev->jerseyVotes[static_cast<int>(Team::A)] : 0;
                const int b = ev ? ev->jerseyVotes[static_cast<int>(Team::B)] : 0;
                if ((a >= requiredVotes - 1 && b == 0) || (b >= requiredVotes - 1 && a == 0)) {
                    needCurShirts = true;
                    break;
                }
            }
        }
        if (needCurShirts) ensureCurrentShirts();
    }

    auto measured = std::move(replay.tracks);
    replay.tracks.clear();
    for (Track& q : measured) {
        ReplayEvidence& e = ids[q.id];
        ++e.confirmedVotes[static_cast<int>(q.team)];
        if (!identify(q)) {
            q.team = e.displayTeam(q.team, e.observedJersey(requiredVotes), requiredVotes);
        }
        insertMarker(std::move(q));
    }
    d.enforceTeamCap(frameIndex, replay, ids, ensureCurrentShirts);

    // Online short-term ID handoff: carry over prior track ID and team when position, velocity, and jersey match
    const auto onlineHandoffs =
        d.matchOnlineHandoffs(srcFrame, ids, handoffWindow);

    std::vector<ReplayEstimate> estimates;
    estimates.reserve(24);

    // Pass 0 admits visible candidates and local-rescan detections; Pass 1 handles invisible holds so rejected raw boxes never suppress prior estimates.
    for (int pass = 0; pass < 2; ++pass) {
        const bool wantVisible = (pass == 0);
        ids.forEachSorted([&](int entryId, const ReplayEvidence& e) {
            const bool visible = e.current && e.current->visible;
            if (visible != wantVisible) return;
            if (entryId < 0 || (visible && e.current->onCourt)) return;
            const ReplayIdentity* identity = visible && d.replayIdentityValid
                ? d.replayEntities.identityAt(frameIndex, entryId) : nullptr;
            const Team overrideTeam = visible && d.replayIdentityValid
                ? d.replayEntities.teamOverrideAt(frameIndex, entryId) : Team::Unknown;
            const bool reacquired = visible && reacquiredAt(entryId);
            const ReplayOnlineHandoff* onlineMatch = visible ? findOnlineHandoff(onlineHandoffs, entryId) : nullptr;
            const bool onlineMatched = (onlineMatch != nullptr);
            const ReplayObservation prev = e.before ? e.before : e.playerBefore;
            const ReplayObservation next = e.after ? e.after : e.playerAfter;
            if (!e.before) {
                const bool trustedSource = identity || reacquired || onlineMatched || overrideTeam != Team::Unknown;
                const int supportCount = e.recent + (visible ? 1 : 0) + (nearShotStart ? e.futureRecent : 0);
                const int minSupport = (nearShotStart && visible && e.current->confidence >= 0.70f)
                    ? std::min(3, d.cfg.minTrackSeen) : d.cfg.minTrackSeen;
                if (!trustedSource && supportCount < minSupport) return;
                const float minimumConfidence = (reacquired || onlineMatched)
                    ? d.cfg.replayHandoffMinConf
                    : ((identity && !identity->jersey.empty()) || overrideTeam != Team::Unknown
                        ? d.cfg.trackHighScore : d.cfg.replayPlayerConf);
                if (visible && !supportsPlayer(*e.current, minimumConfidence)) return;
                if (!visible && (!prev || !next)) return;
            }
            Track q = visible ? *e.current : *prev.track;
            bool snappedEdge = false;
            if (visible && !q.occluded && !insideCourt(d.spec, q.courtM, 0.f)) {
                ReplayObservation edge = e.playerBefore && insideCourt(d.spec, e.playerBefore.track->courtM, 0.f)
                    ? e.playerBefore
                    : (e.before && insideCourt(d.spec, e.before.track->courtM, 0.f) ? e.before : ReplayObservation{});
                if (e.playerAfter && insideCourt(d.spec, e.playerAfter.track->courtM, 0.f) &&
                    (!edge || e.playerAfter.time() - t < t - edge.time())) {
                    edge = e.playerAfter;
                }
                if (edge && glm::distance(q.courtM, edge.track->courtM) <= d.cfg.courtMarginM) {
                    q.courtM = edge.track->courtM;
                    snappedEdge = true;
                } else if ((!q.positionEstimated || identity || reacquired || onlineMatched || overrideTeam != Team::Unknown) &&
                           insidePlayableBaselineMargin(d.spec, q.courtM, d.cfg.courtMarginM, d.cfg.baselinePlayableInsetM)) {
                    q.courtM = clampToCourt(d.spec, q.courtM);
                    snappedEdge = true;
                } else {
                    return;
                }
            }
            if (visible && !q.occluded && !snappedEdge) {
                const glm::vec2 smoothed = canCache
                    ? d.cachedReplayCourtMLocked(frameIndex, static_cast<std::size_t>(e.current - current.frame.tracks.data()))
                    : replayCourtM(q, frameIndex, d.results, d.have, d.cfg);
                q.courtM = clampToCourt(d.spec, smoothed);
            }
            bool bridged = false;
            if (prev && (!visible || e.before)) {
                const glm::vec2 last = d.cachedReplayCourtMForTrackLocked(*prev.track, prev.index());
                if (!visible || q.occluded) {
                    q.courtM = last;
                    const double dtHold = t - prev.time();
                    if (!visible && dtHold > 0.0 && dtHold <= d.cfg.replayHoldSec + kTimeEpsilon) {
                        if (const auto vel = d.cachedTrackVelocityMpsLocked(prev.track->id, prev.index(), -1)) {
                            // Exponentially damped inertia: smooth coasting instead of freezing dead still.
                            constexpr double kDamp = 6.0;
                            const float effDt = static_cast<float>((1.0 - std::exp(-kDamp * dtHold)) / kDamp);
                            q.courtM = clampToCourt(d.spec, last + (*vel) * effDt);
                        }
                    }
                }
                if (next && (!e.before || !e.after || e.before.track->team == e.after.track->team)) {
                    const double span = next.time() - prev.time();
                    const glm::vec2 following = d.cachedReplayCourtMForTrackLocked(*next.track, next.index());
                    if (span <= gap && d.cfg.replayMotion.allows(last, following, span)) {
                        q.courtM = glm::mix(last, following, static_cast<float>((t - prev.time()) / span));
                        bridged = true;
                    }
                }
                if (!visible && !bridged && (!e.before || t - prev.time() > d.cfg.replayHoldSec + kTimeEpsilon)) return;
            }
            if (const auto* link = reacquired ? reacquiredAt(q.id) : nullptr) {
                const ReplayEvidence* prior = ids.find(link->previousTrack);
                if (prior && prior->before && prior->after) {
                    const ReplayObservation& a = prior->before;
                    const ReplayObservation& b = prior->after;
                    const double span = b.time() - a.time();
                    const auto p = d.cachedReplayCourtMForTrackLocked(*a.track, a.index());
                    const auto end = d.cachedReplayCourtMForTrackLocked(*b.track, b.index());
                    if (span <= gap && d.cfg.replayMotion.allows(p, end, span)) {
                        const auto expected = glm::mix(p, end, static_cast<float>((t - a.time()) / span));
                        q.courtM = 0.5f * (q.courtM + expected);
                    }
                }
            }
            if (!visible) {
                if (e.current) q.box = e.current->box;
                q.lostSec = static_cast<float>(t - prev.time());
            }
            q.visible = visible;
            q.onCourt = false;
            q.replayEstimated = true;
            const Team history = e.before ? e.before.track->team : e.after ? e.after.track->team : Team::Unknown;
            const Team jersey = e.observedJersey(requiredVotes);
            q.team = e.displayTeam(history, jersey, requiredVotes);
            q.jerseyNumber.clear();
            bool identified = identify(q);
            if (!visible && prev && (!identified || q.jerseyNumber.empty() || q.replayTrackId < 0)) {
                if (!identified) {
                    identified = d.identifyTrackAt(prev.index(), q);
                } else {
                    Track prevProbe = q;
                    if (d.identifyTrackAt(prev.index(), prevProbe) && prevProbe.team == q.team) {
                        if (q.jerseyNumber.empty() && !prevProbe.jerseyNumber.empty()) {
                            q.jerseyNumber = prevProbe.jerseyNumber;
                        }
                        if (q.replayTrackId < 0 && prevProbe.replayTrackId >= 0) {
                            q.replayTrackId = prevProbe.replayTrackId;
                        }
                    }
                }
            }
            if (((!visible && bridged) || (visible && !identified && q.team == Team::Unknown)) &&
                next && q.jerseyNumber.empty()) {
                Track nextProbe = *next.track;
                nextProbe.jerseyNumber.clear();
                if ((!d.replayIdentityValid || !d.replayEntities.crossesConflictingIdentity(q.id, frameIndex, next.index())) &&
                    d.identifyTrackAt(next.index(), nextProbe) &&
                    (q.team == Team::Unknown || nextProbe.team == q.team) &&
                    (!nextProbe.jerseyNumber.empty() || nextProbe.team != Team::Unknown)) {
                    q.team = nextProbe.team;
                    if (!nextProbe.jerseyNumber.empty()) {
                        q.jerseyNumber = nextProbe.jerseyNumber;
                        q.replayTrackId = nextProbe.replayTrackId;
                    }
                    identified = true;
                }
            }
            if (!identified && onlineMatched) {
                q.team = onlineMatch->team;
                q.replayTrackId = onlineMatch->previousTrack;
                q.jerseyNumber = onlineMatch->jersey;
                identified = true;
            }
            const bool jerseySeen = jersey != Team::Unknown && jersey == q.team;
            estimates.push_back({q, static_cast<bool>(e.before) || onlineMatched || reacquired,
                                 bridged, e.recent, identified || jerseySeen});
        });

        // Merge offline zoomed-rescan confirmed edge/overlapping players after visible candidates so they also participate in invisible-hold deduplication.
        if (wantVisible) d.injectRescannedPlayers(frameIndex, replay, estimates);
    }

    // Screen-occlusion recovery post-pass (same-ID <= 1.00s Hermite bridge + cross-ID <= 1.20s reconnect)
    d.recoverScreenOcclusions(t, gap, occGapWindow, occHandoffWindow, ids, occAnchors, replay, estimates);

    // A verified shirt can connect two raw tracker IDs through a brief detector gap.
    std::sort(identities.begin(), identities.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& entry : identities) {
        const IdentityNeighbors& history = entry.second;
        if (!history.before || !history.after || history.before.track->id == history.after.track->id) continue;
        const double span = history.after.time() - history.before.time();
        if (!(span > 1e-6 && span <= gap)) continue;
        const auto alreadyVisible = [&](const Track& q) {
            return q.visible && (q.selectionId() == entry.first || q.id == history.before.track->id ||
                                  q.id == history.after.track->id);
        };
        if (std::any_of(replay.tracks.begin(), replay.tracks.end(), alreadyVisible) ||
            std::any_of(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) { return alreadyVisible(e.track); })) continue;

        const glm::vec2 a = d.cachedReplayCourtMForTrackLocked(*history.before.track, history.before.index());
        const glm::vec2 b = d.cachedReplayCourtMForTrackLocked(*history.after.track, history.after.index());
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y)) continue;
        if (!d.cfg.replayMotion.allows(a, b, span)) continue;
        Track q = *history.before.track;
        q.courtM = clampToCourt(d.spec, glm::mix(a, b, static_cast<float>((t - history.before.time()) / span)));
        q.jerseyNumber.clear();
        d.identifyTrackAt(frameIndex, q);
        if (q.team == Team::Unknown) q.team = history.person->team;
        if (q.jerseyNumber.empty()) q.jerseyNumber = history.person->jersey;
        if (q.replayTrackId < 0) {
            Track beforeProbe = *history.before.track;
            if (d.identifyTrackAt(history.before.index(), beforeProbe) &&
                beforeProbe.team == q.team && beforeProbe.replayTrackId >= 0) {
                q.replayTrackId = beforeProbe.replayTrackId;
            }
        }
        q.visible = q.onCourt = false;
        q.replayEstimated = true;
        q.lostSec = static_cast<float>(t - history.before.time());
        estimates.erase(std::remove_if(estimates.begin(), estimates.end(), [&](const ReplayEstimate& e) {
            return e.track.selectionId() == entry.first || e.track.id == history.before.track->id ||
                   e.track.id == history.after.track->id;
        }), estimates.end());
        estimates.push_back({q, true, true, d.cfg.minTrackSeen, true});
    }

    d.injectVerifiedFeet(frameIndex, replay, estimates);
    d.finalizeReplayMarkers(frameIndex, estimates, replay, ids, ensureCurrentShirts, insertMarker);
    d.enforceTeamCap(frameIndex, replay, ids, ensureCurrentShirts);
    if (canCache) {
        if (d.replayCache.empty()) {
            d.replayCache.resize(kReplayCacheSlots);
            d.replayCacheGen.assign(kReplayCacheSlots, 0);
        }
        const std::size_t slot = static_cast<std::size_t>(frameIndex) & (kReplayCacheSlots - 1u);
        d.replayCache[slot]    = replay;
        d.replayCacheGen[slot] = d.resultsVersion;
    }
    return replay;
}

FrameTracks Pipeline::replayTracks(const FrameResult& current) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    return d.computeReplayTracksLocked(current, false, 0);
}

bool Pipeline::replayTracksAt(int frameIndex, FrameTracks& out) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    if (frameIndex < 0 || frameIndex >= static_cast<int>(d.have.size()) ||
        !d.have[static_cast<std::size_t>(frameIndex)]) {
        return false;
    }
    out = d.computeReplayTracksLocked(d.results[static_cast<std::size_t>(frameIndex)], true, 0);
    return true;
}

bool Pipeline::smoothDisplayTracksAt(int frameIndex, FrameTracks& ioTracks) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    const int nHave = static_cast<int>(d.have.size());
    if (frameIndex < 0 || frameIndex >= nHave || !d.have[static_cast<std::size_t>(frameIndex)]) {
        return false;
    }
    const FrameResult& centerRes = d.results[static_cast<std::size_t>(frameIndex)];
    if (!centerRes.calib.valid || !centerRes.calib.trusted || ioTracks.tracks.empty()) {
        return false;
    }
    // Binary ClipBundles are already zero-phase SavGol smoothed offline; clamp to court bounds without extra lag.
    if (d.binaryFullGame) {
        for (Track& tr : ioTracks.tracks) {
            if (std::isfinite(tr.courtM.x) && std::isfinite(tr.courtM.y)) {
                tr.courtM.x = std::clamp(tr.courtM.x, 0.f, d.spec.length);
                tr.courtM.y = std::clamp(tr.courtM.y, 0.f, d.spec.width);
            }
        }
        return true;
    }

    constexpr double kMedHalfSec  = 0.105; // +/- ~6 frames at 60 fps to reject 1-4 frame vertical foot spikes
    constexpr double kCosHalfYSec = 0.235; // +/- ~14 frames at 60 fps (one full running stride) for zero-phase y filtering
    constexpr double kCosHalfXSec = 0.070; // +/- ~4 frames at 60 fps for light x denoising
    constexpr float  kPi          = 3.14159265359f;
    constexpr int    kMaxPerSide  = 20;

    auto ensureCached = [&](int idx) -> const FrameTracks* {
        const std::size_t slot = static_cast<std::size_t>(idx) & (kReplayCacheSlots - 1u);
        if (d.replayCache.empty() || d.replayCacheGen[slot] != d.resultsVersion ||
            d.replayCache[slot].frameIndex != idx) {
            d.computeReplayTracksLocked(d.results[static_cast<std::size_t>(idx)], true, 0);
        }
        if (!d.replayCache.empty() && d.replayCacheGen[slot] == d.resultsVersion &&
            d.replayCache[slot].frameIndex == idx) {
            return &d.replayCache[slot];
        }
        return nullptr;
    };

    std::array<const FrameTracks*, 48> winFrames{};
    std::array<double, 48> winDt{};
    int winCount = 0;

    for (int step : {-1, 1}) {
        int sideCount = 0;
        for (int idx = frameIndex + step;
             idx >= 0 && idx < nHave && sideCount < kMaxPerSide && winCount < 46;
             idx += step) {
            if (!d.have[static_cast<std::size_t>(idx)]) break;
            const FrameResult& other = d.results[static_cast<std::size_t>(idx)];
            if (!sameReplayShot(centerRes, other)) break;
            const double dt = other.frame.timeSec - centerRes.frame.timeSec;
            if (std::abs(dt) > kCosHalfYSec) break;
            if (const FrameTracks* cached = ensureCached(idx)) {
                winFrames[static_cast<std::size_t>(winCount)] = cached;
                winDt[static_cast<std::size_t>(winCount)] = dt;
                ++winCount;
                ++sideCount;
            }
        }
    }
    if (winCount < 2) return true;

    struct DisplaySample {
        double    dt   = 0.0;
        glm::vec2 pos{0.f, 0.f};
        float     medY = 0.f;
    };
    std::array<DisplaySample, 48> samples{};
    std::array<float, 48> ys{};

    for (Track& tr : ioTracks.tracks) {
        if (tr.team == Team::Unknown || !std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        const int selId = tr.selectionId();
        const glm::vec2 origM = tr.courtM;

        int sc = 0;
        samples[static_cast<std::size_t>(sc++)] = {0.0, origM, origM.y};
        for (int w = 0; w < winCount; ++w) {
            const FrameTracks& nf = *winFrames[static_cast<std::size_t>(w)];
            const double dt = winDt[static_cast<std::size_t>(w)];
            for (const Track& peer : nf.tracks) {
                if (peer.selectionId() != selId || peer.team != tr.team) continue;
                if (!std::isfinite(peer.courtM.x) || !std::isfinite(peer.courtM.y)) break;
                if (d.cfg.replayMotion.allows(origM, peer.courtM, std::max(0.05, std::abs(dt)))) {
                    samples[static_cast<std::size_t>(sc++)] = {dt, peer.courtM, peer.courtM.y};
                }
                break;
            }
        }
        if (sc < 3) continue;

        // 1) Symmetric rolling median on y across +/- 0.105 s to remove multi-frame foot/ID-switch plunges.
        for (int a = 0; a < sc; ++a) {
            const double tA = samples[static_cast<std::size_t>(a)].dt;
            int yc = 0;
            for (int b = 0; b < sc; ++b) {
                if (std::abs(samples[static_cast<std::size_t>(b)].dt - tA) <= kMedHalfSec) {
                    ys[static_cast<std::size_t>(yc++)] = samples[static_cast<std::size_t>(b)].pos.y;
                }
            }
            if (yc >= 3) {
                const int mid = yc / 2;
                std::nth_element(ys.begin(), ys.begin() + mid, ys.begin() + yc);
                samples[static_cast<std::size_t>(a)].medY = ys[static_cast<std::size_t>(mid)];
            } else {
                samples[static_cast<std::size_t>(a)].medY = samples[static_cast<std::size_t>(a)].pos.y;
            }
        }

        // 2) Zero-phase raised-cosine weighted average (places spectral null over 2.5-3.5 Hz running stride).
        float sumY = 0.f, sumWY = 0.f;
        float sumX = 0.f, sumWX = 0.f;
        for (int a = 0; a < sc; ++a) {
            const DisplaySample& s = samples[static_cast<std::size_t>(a)];
            const double adt = std::abs(s.dt);
            if (adt <= kCosHalfYSec) {
                const float wY = 0.5f * (1.f + std::cos(kPi * static_cast<float>(adt / (kCosHalfYSec + 0.015))));
                sumY += wY * s.medY;
                sumWY += wY;
            }
            if (adt <= kCosHalfXSec) {
                const float wX = 0.5f * (1.f + std::cos(kPi * static_cast<float>(adt / (kCosHalfXSec + 0.015))));
                sumX += wX * s.pos.x;
                sumWX += wX;
            }
        }
        if (sumWX > 0.f) tr.courtM.x = std::clamp(sumX / sumWX, 0.f, d.spec.length);
        if (sumWY > 0.f) tr.courtM.y = std::clamp(sumY / sumWY, 0.f, d.spec.width);
    }
    return true;
}

std::vector<glm::vec2> Pipeline::cameraFootprint(int frameIndex) const {
    const Impl& d = *impl_;
    return computeCameraFootprint(d.courtReferences, d.spec, d.cache.width(), d.cache.height(),
                                  d.cfg.courtMarginM, frameIndex);
}

} // namespace bv
