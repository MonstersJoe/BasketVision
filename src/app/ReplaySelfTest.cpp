#include "app/ReplaySelfTest.h"
#include "app/PipelineInternal.h"
#include "app/ReplayMotion.h"
#include "app/ResultsIo.h"
#include "ofFileUtils.h"
#include "ofJson.h"
#include "ofUtils.h"

#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace bv {
namespace {
const Track* findId(const FrameTracks& frame, int id) {
    const auto it = std::find_if(frame.tracks.begin(), frame.tracks.end(), [&](const Track& q) { return q.id == id; });
    return it == frame.tracks.end() ? nullptr : &*it;
}

float percentile90(std::vector<float>& values) {
    if (values.empty()) return 0.f;
    const auto at = values.begin() + static_cast<std::size_t>(0.9 * (values.size() - 1));
    std::nth_element(values.begin(), at, values.end());
    return *at;
}

struct TempReplayFile {
    std::string path;
    ~TempReplayFile() { if (ofFile::doesFileExist(path)) ofFile::removeFile(path, false); }
};

ModuleTestLine testConsecutiveMisses(const std::string& video, const Pipeline& basePipe,
                                     LoadedTracksPayload& fixture, bool fixtureOk) {
    constexpr int trackId = 137;
    constexpr std::array<std::array<int, 2>, 3> windows{{{740, 1}, {753, 3}, {775, 6}}};
    const auto makeFailure = [](const std::string& details) {
        return ModuleTestLine{"Replay", "R-13", "1, 3 and 6 consecutive misses keep player positions", details, false};
    };
    if (!fixtureOk) return makeFailure("could not load the local replay test fixture");

    std::vector<char> sliceHave(fixture.have.size(), 0);
    const int hi = std::min(802, static_cast<int>(fixture.have.size()) - 1);
    for (int i = 719; i <= hi; ++i) {
        sliceHave[static_cast<std::size_t>(i)] = fixture.have[static_cast<std::size_t>(i)];
    }

    PipelineConfig config;
    config.wasdalReplayEntities.clear();
    Pipeline pipe;
    const TempReplayFile temp{ofToDataPath("cache/replay-gap-" + ofToString(ofGetSystemTimeMicros()) + ".json", true)};
    if (!saveTracksJson(temp.path, basePipe.width(), basePipe.height(), basePipe.fps(), basePipe.frameCount(),
                        basePipe.spec(), fixture.teams, fixture.playerOnly, fixture.results, sliceHave, false) ||
        !pipe.init(config) || !pipe.openVideo(video, false) || !pipe.loadResults(temp.path))
        return makeFailure("could not load the local replay test fixture");

    std::map<int, FrameTracks> before;
    for (const auto& span : windows) {
        for (int i = span[0]; i < span[0] + span[1]; ++i) {
            FrameResult raw;
            if (!pipe.resultAt(i, raw)) return makeFailure("missing baseline frame " + ofToString(i));
            before.emplace(i, pipe.replayTracks(raw));
        }
    }

    std::vector<std::pair<std::size_t, std::vector<Track>>> savedTracks;
    savedTracks.reserve(before.size());
    for (const auto& entry : before) {
        const std::size_t idx = static_cast<std::size_t>(entry.first);
        if (idx >= fixture.results.size() || !sliceHave[idx]) continue;
        auto& tr = fixture.results[idx].frame.tracks;
        savedTracks.emplace_back(idx, tr);
        tr.erase(std::remove_if(tr.begin(), tr.end(), [&](const Track& row) {
            return row.id == trackId;
        }), tr.end());
    }
    const bool savedMasked = saveTracksJson(temp.path, basePipe.width(), basePipe.height(), basePipe.fps(),
                                            basePipe.frameCount(), basePipe.spec(), fixture.teams,
                                            fixture.playerOnly, fixture.results, sliceHave, false);
    for (auto& entry : savedTracks) {
        fixture.results[entry.first].frame.tracks = std::move(entry.second);
    }
    if (!savedMasked || !pipe.loadResults(temp.path)) return makeFailure("could not load masked observations");

    int retained = 0, peers = 0, identical = 0;
    float error = 0.f;
    for (const auto& entry : before) {
        FrameResult raw;
        if (!pipe.resultAt(entry.first, raw)) return makeFailure("missing masked frame " + ofToString(entry.first));
        const auto recovered = pipe.replayTracks(raw);
        const Track* a = findId(entry.second, trackId);
        const Track* b = findId(recovered, trackId);
        if (a && b && b->replayEstimated && !b->visible && b->team == a->team) {
            ++retained;
            error = std::max(error, glm::distance(a->courtM, b->courtM));
        }
        for (const Track& q : entry.second.tracks) {
            if (!q.onCourt || q.id == trackId) continue;
            ++peers;
            const Track* same = findId(recovered, q.id);
            if (same && same->team == q.team && same->courtM == q.courtM) ++identical;
        }
    }
    return {"Replay", "R-13", "1, 3 and 6 consecutive misses keep player positions",
        ofToString(retained) + "/10 retained, maximum error " + ofToString(error, 3) + " m, peers " +
        ofToString(identical) + "/" + ofToString(peers) + " fixed", retained == 10 && error < 0.35f && peers > 0 && identical == peers};
}

ModuleTestLine testScreenOcclusionBridging(const std::string& video, const Pipeline& basePipe,
                                           LoadedTracksPayload& fixture, bool fixtureOk) {
    constexpr int trackId = 215;   // Paint player tightly next to #218 (0.69 m apart at F1225)
    constexpr int first = 1210, last = 1280;
    constexpr int gapStart = 1226, gapLen = 36; // ~0.60s > standard 0.30s replayGapSec
    if (!fixtureOk) {
        return {"Replay", "R-20", "screen occlusion bridges 0.60s gap without stacking", "fixture unavailable", false};
    }

    std::vector<char> sliceHave(fixture.have.size(), 0);
    const int hi = std::min(last, static_cast<int>(fixture.have.size()) - 1);
    for (int i = first; i <= hi; ++i) {
        sliceHave[static_cast<std::size_t>(i)] = fixture.have[static_cast<std::size_t>(i)];
    }

    std::vector<std::pair<std::size_t, std::vector<Track>>> savedTracks;
    savedTracks.reserve(static_cast<std::size_t>(gapLen));
    for (int i = gapStart; i < gapStart + gapLen && i <= hi; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        if (!sliceHave[idx]) continue;
        auto& tr = fixture.results[idx].frame.tracks;
        savedTracks.emplace_back(idx, tr);
        tr.erase(std::remove_if(tr.begin(), tr.end(), [&](const Track& row) {
            return row.id == trackId;
        }), tr.end());
    }

    PipelineConfig config;
    config.wasdalReplayEntities.clear();
    Pipeline pipe;
    const TempReplayFile temp{ofToDataPath("cache/replay-screen-" + ofToString(ofGetSystemTimeMicros()) + ".json", true)};
    const bool savedSlice = saveTracksJson(temp.path, basePipe.width(), basePipe.height(), basePipe.fps(),
                                           basePipe.frameCount(), basePipe.spec(), fixture.teams,
                                           fixture.playerOnly, fixture.results, sliceHave, false);
    for (auto& entry : savedTracks) {
        fixture.results[entry.first].frame.tracks = std::move(entry.second);
    }
    if (!savedSlice || !pipe.init(config) || !pipe.openVideo(video, false) || !pipe.loadResults(temp.path)) {
        return {"Replay", "R-20", "screen occlusion bridges 0.60s gap without stacking", "could not load fixture", false};
    }

    int retained = 0;
    int fullTeamFrames = 0;
    int maxTeamCount = 0;
    float minPeerDist = 99.f;
    Team targetTeam = Team::Unknown;
    {
        FrameResult anchor;
        if (pipe.resultAt(gapStart - 1, anchor)) {
            const FrameTracks anchorDisplay = pipe.replayTracks(anchor);
            if (const Track* a = findId(anchorDisplay, trackId)) {
                targetTeam = a->team;
            } else if (const Track* rawA = findId(anchor.frame, trackId)) {
                targetTeam = rawA->team;
            }
        }
    }
    for (int i = gapStart; i < gapStart + gapLen; ++i) {
        FrameResult raw;
        if (!pipe.resultAt(i, raw)) continue;
        const auto display = pipe.replayTracks(raw);
        int countA = 0, countB = 0;
        for (const Track& q : display.tracks) {
            if (q.team == Team::A) ++countA;
            else if (q.team == Team::B) ++countB;
        }
        maxTeamCount = std::max({maxTeamCount, countA, countB});
        const Track* p = findId(display, trackId);
        if (p && p->replayEstimated && !p->visible && p->team != Team::Unknown) {
            ++retained;
            for (const Track& peer : display.tracks) {
                if (!peer.visible || peer.id == p->id) continue;
                minPeerDist = std::min(minPeerDist, glm::distance(p->courtM, peer.courtM));
            }
        } else if ((targetTeam == Team::A && countA == config.maxPerTeam) ||
                   (targetTeam == Team::B && countB == config.maxPerTeam)) {
            ++fullTeamFrames;
        }
    }
    return {"Replay", "R-20", "screen occlusion bridges 0.60s gap without stacking",
        ofToString(retained) + "/" + ofToString(gapLen) + " retained (" + ofToString(fullTeamFrames) +
        " capped at 5), min peer dist " + ofToString(minPeerDist, 2) + " m, max team " + ofToString(maxTeamCount),
        retained >= 24 && (retained + fullTeamFrames) == gapLen &&
        minPeerDist >= 0.30f && maxTeamCount <= config.maxPerTeam};
}

ModuleTestLine testAutomaticOcclusion(const std::string& video, const std::string& cachePath) {
    PipelineConfig config;
    auto fixture = ofLoadJson(config.wasdalReplayEntities);
    fixture["identities"] = ofJson::array();
    const TempReplayFile temp{ofToDataPath("cache/replay-auto-" + ofToString(ofGetSystemTimeMicros()) + ".json", true)};
    config.wasdalReplayEntities = temp.path;
    Pipeline pipe;
    ModuleTestLine line{"Replay", "R-17", "automatic gap recovery works without jersey labels", "fixture unavailable", false};
    if (!ofSaveJson(temp.path, fixture) || !pipe.init(config) || !pipe.openVideo(video, false) ||
        !pipe.loadResults(cachePath)) return line;

    constexpr int lastObserved = 1142, firstReturn = 1308;
    constexpr int before = 186, after = 235;
    int recovered = 0;
    bool handedOff = false;
    for (int i = lastObserved + 1; i <= firstReturn; ++i) {
        FrameResult raw;
        if (!pipe.resultAt(i, raw)) break;
        const auto display = pipe.replayTracks(raw);
        const Track* player = findId(display, i < firstReturn ? before : after);
        if (!player || player->selectionId() != before || player->team != Team::B || !player->jerseyNumber.empty()) continue;
        if (i < firstReturn && player->recoveredFoot && !player->visible && !player->onCourt) ++recovered;
        if (i == firstReturn && player->visible && !player->recoveredFoot) handedOff = true;
    }
    constexpr int expected = firstReturn - lastObserved - 1;
    line.detail = ofToString(recovered) + "/" + ofToString(expected) +
        " positions without audited identities, measured return " + (handedOff ? "linked" : "missing");
    line.pass = recovered == expected && handedOff;

    int kitFrames = 0, shortFrames = 0, shortKey = -1;
    for (int i = 330; i <= 385; ++i) {
        FrameResult raw;
        if (!pipe.resultAt(i, raw)) break;
        const auto display = pipe.replayTracks(raw);
        const Track* kit = findId(display, 54);
        if (kit && kit->team == Team::B && kit->jerseyNumber.empty()) ++kitFrames;
        if (i < 375 || i > 382) continue;
        const Track* player = findId(display, i >= 377 && i <= 380 ? 81 : 52);
        if (!player || player->team != Team::B || !player->jerseyNumber.empty()) continue;
        if (i == 375) shortKey = player->selectionId();
        if (player->selectionId() == shortKey) ++shortFrames;
    }
    line.detail += ", 54 keeps DAL " + ofToString(kitFrames) + "/56, 52/81 keeps one key " + ofToString(shortFrames) + "/8";
    FrameResult contact;
    bool defenderTeam = false;
    if (pipe.resultAt(1254, contact)) {
        const auto display = pipe.replayTracks(contact);
        const Track* defender = findId(display, 220);
        defenderTeam = defender && defender->team == Team::B && defender->jerseyNumber.empty();
    }
    line.detail += defenderTeam ? ", 220 keeps DAL at F1254" : ", 220 team unresolved at F1254";
    line.pass = line.pass && kitFrames == 56 && shortFrames == 8 && defenderTeam;
    return line;
}
} // namespace

struct ReplaySelfTestAccess {
    static ModuleTestLine testCachedReplayBounds() {
        Pipeline::Impl impl;
        impl.results.resize(4);
        impl.have = {1, 1, 1, 0};

        Track tr;
        tr.id = 7;
        tr.visible = true;
        tr.onCourt = true;
        tr.team = Team::A;
        tr.courtM = {10.0f, 5.f};

        impl.results[0].ok = true;
        impl.results[0].calib.valid = true;
        impl.results[0].calib.trusted = true;
        impl.results[0].calib.heldFrames = 0;
        impl.results[0].frame.frameIndex = 0;
        impl.results[0].frame.timeSec = 0.0;
        impl.results[0].frame.tracks.push_back(tr);

        Track tr1 = tr;
        tr1.courtM = {10.25f, 5.f};
        impl.results[1].ok = true;
        impl.results[1].calib.valid = true;
        impl.results[1].calib.trusted = true;
        impl.results[1].calib.heldFrames = 1;
        impl.results[1].frame.frameIndex = 1;
        impl.results[1].frame.timeSec = 0.05;
        impl.results[1].frame.tracks.push_back(tr1);

        Track tr2 = tr;
        tr2.courtM = {10.5f, 5.f};
        impl.results[2].ok = true;
        impl.results[2].calib.valid = true;
        impl.results[2].calib.trusted = true;
        impl.results[2].calib.heldFrames = 2;
        impl.results[2].frame.frameIndex = 2;
        impl.results[2].frame.timeSec = 0.10;
        impl.results[2].frame.tracks.push_back(tr2);

        const auto isNaNVec = [](const glm::vec2& v) {
            return std::isnan(v.x) && std::isnan(v.y);
        };

        impl.derivedCacheVersion = impl.resultsVersion;
        const bool emptyCacheOobOk =
            isNaNVec(impl.cachedReplayCourtMLocked(-1, 0)) &&
            isNaNVec(impl.cachedReplayCourtMLocked(4, 0)) &&
            isNaNVec(impl.cachedReplayCourtMLocked(3, 0)) &&
            isNaNVec(impl.cachedReplayCourtMLocked(0, 1)) &&
            impl.cachedReplayCourtMLocked(0, 0) == glm::vec2{10.0f, 5.f};

        impl.derivedCacheVersion = impl.resultsVersion - 1;
        const bool activeCacheOobOk =
            isNaNVec(impl.cachedReplayCourtMLocked(-1, 0)) &&
            isNaNVec(impl.cachedReplayCourtMLocked(4, 0)) &&
            isNaNVec(impl.cachedReplayCourtMLocked(3, 0)) &&
            isNaNVec(impl.cachedReplayCourtMLocked(0, 1)) &&
            std::isfinite(impl.cachedReplayCourtMLocked(0, 0).x) &&
            std::isfinite(impl.cachedReplayCourtMLocked(0, 0).y);

        constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
        const auto validVel = impl.cachedTrackVelocityMpsLocked(7, 0, 1);
        const bool velGuardsOk =
            !impl.cachedTrackVelocityMpsLocked(7, -1, 1).has_value() &&
            !impl.cachedTrackVelocityMpsLocked(7, 4, 1).has_value() &&
            !impl.cachedTrackVelocityMpsLocked(7, 3, 1).has_value() &&
            validVel.has_value() &&
            std::isfinite(validVel->x) &&
            std::isfinite(validVel->y) &&
            !replayTrackVelocityMpsWith(7, 0, 1, impl.results, impl.have, impl.cfg,
                                        [&](int fIdx, std::size_t, const Track& t) {
                                            return fIdx == 0 ? glm::vec2{kNaN, kNaN} : t.courtM;
                                        }).has_value() &&
            !replayTrackVelocityMpsWith(7, 0, 1, impl.results, impl.have, impl.cfg,
                                        [&](int fIdx, std::size_t, const Track& t) {
                                            return (fIdx == 1 || fIdx == 2) ? glm::vec2{kNaN, kNaN} : t.courtM;
                                        }).has_value();

        const bool ok = emptyCacheOobOk && activeCacheOobOk && velGuardsOk;
        return {"Replay", "R-25",
                "cachedReplayCourtMLocked and replay velocity reject out-of-bounds and NaN inputs safely",
                std::string("emptyCacheOob=") + (emptyCacheOobOk ? "ok" : "fail") +
                    ", activeCacheOob=" + (activeCacheOobOk ? "ok" : "fail") +
                    ", velGuards=" + (velGuardsOk ? "ok" : "fail"),
                ok};
    }
};

std::vector<ModuleTestLine> runReplaySelfTest() {
    Pipeline pipe;
    const std::string video = "data/wasdal_seg.mp4";
    const std::string cache = FrameCache::cacheDirFor(ofToDataPath("cache", true), video);
    ReplayTeamCodes codes;
    if (!pipe.init({}) || !pipe.openVideo(video, false) || !pipe.loadResults(Pipeline::resultsPathFor(cache), &codes))
        return {{"Replay", "R-00", "recorded fixture available", cache, false},
                ReplaySelfTestAccess::testCachedReplayBounds()};
    const auto kitMatches = [&](const Track* q, const std::string& code) {
        return q && ((q->team == Team::A && codes.a == code) || (q->team == Team::B && codes.b == code));
    };

    std::vector<ModuleTestLine> lines;
    std::array<FrameResult, 3> raw;
    std::array<FrameTracks, 3> display;
    std::vector<float> observedChanges, displayedChanges;
    int cutaways = 0, cutawayMarkers = 0, cutawayBalls = 0, independent = 0, comparisons = 0;
    int edgePlayers = 0, matchingKits = 0, retainedKits = 0, continuousKit = 0;
    int namedEdgePlayers = 0, ballFrames = 0;
    int namedPlayers = 0, repeatedNames = 0;
    int totalDisplayMarks = 0, lateTotalMarks = 0, lateNamedMarks = 0;
    int defenderFrames = 0, defenderContinuity = 0, defenderHandoffs = 0;
    int defenderKey = -1;
    bool contactTeams = false;
    constexpr int lastBeforeOverlap = 1142, firstSeenAgain = 1308, firstConfirmedAgain = 1313;
    int hiddenDefenderFrames = 0, hiddenDefenderKey = -1;
    bool guardsSeven = false;
    float hiddenDefenderError = -1.f, defenderReturnStep = -1.f;
    glm::vec2 lastEstimatedFoot{};
    int shortHandoffFrames = 0;
    int footprintFrames = 0, footprintMisses = 0, invalidFootprints = 0;
    float shortHandoffStep = 0.f;
    std::optional<glm::vec2> lastShortFoot, saved377Foot;
    float ballStartX = -1.f, ballEndX = -1.f;
    std::string kitFailures, gapFailures, nameFailures;
    for (int i = 0; i < pipe.frameCount(); ++i) {
        FrameResult& current = raw[i % 3];
        if (!pipe.resultAt(i, current)) return {{"Replay", "R-00", "fixture has all frames", ofToString(i), false}};
        FrameTracks& scene = display[i % 3];
        scene = pipe.replayTracks(current);
        const auto footprint = pipe.cameraFootprint(i);
        if (!footprint.empty()) {
            ++footprintFrames;
            if (!current.calib.trusted || footprint.size() < 3 ||
                std::any_of(footprint.begin(), footprint.end(), [&](const glm::vec2& p) {
                    return !(p.x >= 0.f && p.x <= pipe.spec().length && p.y >= 0.f && p.y <= pipe.spec().width);
                })) ++invalidFootprints;
        } else if (current.calib.reason == "floor-reference") {
            ++footprintMisses;
        }
        std::set<int> names;
        const bool inLateShot = (i >= 2715 && i <= 3416);
        for (const Track& player : scene.tracks) {
            ++totalDisplayMarks;
            if (inLateShot) ++lateTotalMarks;
            if (player.jerseyNumber.empty()) continue;
            ++namedPlayers;
            if (inLateShot) ++lateNamedMarks;
            if (player.team == Team::Unknown || !names.insert(player.selectionId()).second) {
                if (repeatedNames < 4) nameFailures += " F" + ofToString(i) + " #" + player.jerseyNumber;
                ++repeatedNames;
            }
        }
        if (current.calib.mode == "cutaway") {
            ++cutaways;
            cutawayMarkers += static_cast<int>(scene.tracks.size());
            cutawayBalls += scene.ball.has_value();
        }
        if (scene.ball && i >= 628 && i <= 860) {
            const glm::vec2 m = scene.ball->courtM;
            if (m.x >= 0.f && m.x <= pipe.spec().length && m.y >= 0.f && m.y <= pipe.spec().width) ++ballFrames;
            if (i == 670) ballStartX = m.x;
            if (i == 856) ballEndX = m.x;
        }
        if (i == 57) {
            const Track* q = findId(scene, 20);
            lines.push_back({"Replay", "R-01", "one missed frame retains WAS track 20",
                "frame 57", q && !q->visible && q->team == Team::A && q->replayEstimated});
        }
        if (i >= 375 && i <= 382) {
            const Track* player = findId(scene, i >= 377 && i <= 380 ? 81 : 52);
            if (kitMatches(player, "DAL") && player->jerseyNumber == "25" && player->visible == (i != 376)) {
                ++shortHandoffFrames;
                if (lastShortFoot) shortHandoffStep = std::max(shortHandoffStep, glm::distance(*lastShortFoot, player->courtM));
                lastShortFoot = player->courtM;
                if (i == 377) saved377Foot = player->courtM;
            }
        }
        if (i >= 1126 && i <= 1315) {
            // Original video shows the same DAL #31 before, during, and after the drive.
            ++defenderFrames;
            const auto defender = std::find_if(scene.tracks.begin(), scene.tracks.end(), [&](const Track& q) {
                return kitMatches(&q, "DAL") && q.jerseyNumber == "31";
            });
            if (defender != scene.tracks.end()) {
                const int key = defender->selectionId();
                if (defenderKey < 0) defenderKey = key;
                if (key == defenderKey) ++defenderContinuity;
                if ((i == 1175 || i == 1272) && defender->replayEstimated && key == defenderKey)
                    ++defenderHandoffs;
                if (i == 1254) {
                    const Track* attacker = findId(scene, 224);
                    contactTeams = defender->id == 220 && defender->visible && kitMatches(attacker, "WAS") &&
                                   attacker->jerseyNumber == "0" && current.teamA == 5 && current.teamB == 3;
                }
            }
        }
        if (i >= lastBeforeOverlap && i <= firstConfirmedAgain) {
            const Track* defender = findId(scene, i >= firstSeenAgain ? 235 : 186);
            if (kitMatches(defender, "DAL") && defender->jerseyNumber == "26") {
                if (i == lastBeforeOverlap && defender->visible) hiddenDefenderKey = defender->selectionId();
                const bool hidden = i > lastBeforeOverlap && i < firstSeenAgain;
                if (defender->selectionId() == hiddenDefenderKey && defender->recoveredFoot == hidden &&
                    defender->visible == !hidden && (!hidden || (defender->replayEstimated && !defender->onCourt)))
                    ++hiddenDefenderFrames;
                if (i == firstSeenAgain - 1) lastEstimatedFoot = defender->courtM;
                if (i == firstSeenAgain) defenderReturnStep = glm::distance(defender->courtM, lastEstimatedFoot);
                if (i == 1254) {
                    const Track* seven = findId(scene, 178);
                    const auto count = [&](Team team) {
                        return std::count_if(scene.tracks.begin(), scene.tracks.end(), [team](const Track& q) {
                            return q.team == team;
                        });
                    };
                    // The original gold shoe contact is marked separately from the interpolation anchors.
                    hiddenDefenderError = glm::distance(defender->courtM, glm::vec2(25.676f, 12.055f));
                    guardsSeven = kitMatches(seven, "WAS") && seven->jerseyNumber == "7" &&
                                  seven->courtM.y - defender->courtM.y > 0.65f && current.onCourt == 8 &&
                                  count(Team::A) == 5 && count(Team::B) == 5;
                }
            }
        }
        if (i == 919 || i == 922 || i == 930 || i == 937) {
            for (int id : {178, 186}) {
                const Track* q = findId(scene, id);
                if (q && q->courtM.x >= 0.f && q->courtM.x <= pipe.spec().length &&
                    q->courtM.y >= 0.f && q->courtM.y <= pipe.spec().width) ++edgePlayers;
                const std::string expected = id == 178 ? "WAS" : "DAL";
                if (kitMatches(q, expected)) ++matchingKits;
                else kitFailures += " F" + ofToString(i) + " #" + ofToString(id);
                if (q && q->jerseyNumber == (id == 178 ? "7" : "26")) ++namedEdgePlayers;

                FrameResult missing = current;
                auto& players = missing.frame.tracks;
                players.erase(std::remove_if(players.begin(), players.end(), [id](const Track& tr) { return tr.id == id; }), players.end());
                const auto rebuilt = pipe.replayTracks(missing);
                const Track* bridged = findId(rebuilt, id);
                const int peerId = id == 178 ? 186 : 178;
                const Track* peer = findId(scene, peerId);
                const Track* kept = findId(rebuilt, peerId);
                if (q && kitMatches(bridged, expected) && !bridged->visible && bridged->replayEstimated &&
                    glm::distance(q->courtM, bridged->courtM) < 0.1f &&
                    bridged->jerseyNumber == q->jerseyNumber && bridged->selectionId() == q->selectionId() &&
                    peer && kept && peer->team == kept->team && peer->courtM == kept->courtM) ++retainedKits;
                else gapFailures += " F" + ofToString(i) + " #" + ofToString(id);
            }
        }
        if (i >= 955 && i <= 958 && kitMatches(findId(scene, 178), "WAS")) ++continuousKit;
        if (i == 921) {
            const Track* a = findId(display[919 % 3], 175);
            const Track* b = findId(display[920 % 3], 175);
            const Track* c = findId(scene, 188);
            lines.push_back({"Replay", "R-12", "WAS 24 keeps its position and selection across a tracker ID handoff",
                "frames 919-921, track 175 -> 188", a && b && c && a->jerseyNumber == "24" &&
                a->selectionId() == b->selectionId() && a->selectionId() == c->selectionId() && b->replayEstimated &&
                glm::distance(b->courtM, (a->courtM + c->courtM) * 0.5f) < 0.1f});
        }
        if (i == 58) {
            const Track* a = findId(display[56 % 3], 20);
            const Track* b = findId(display[57 % 3], 20);
            const Track* c = findId(scene, 20);
            const float error = a && b && c ? glm::distance(b->courtM, (a->courtM + c->courtM) * 0.5f) : -1.f;
            lines.push_back({"Replay", "R-05", "missed location is continuous with both displayed endpoints",
                "frame 57 midpoint residual " + ofToString(error, 6) + " m", error >= 0.f && error < 0.0001f &&
                kitMatches(a, "WAS") && kitMatches(b, "WAS") && kitMatches(c, "WAS")});
        }
        if (i == 57 || i == 721 || i == 919 || i == 3130) {
            // Delete each confirmed player's observation in turn, just for this render.
            for (const Track& removed : scene.tracks) {
                if (!removed.onCourt) continue;
                FrameResult hole = current;
                auto& players = hole.frame.tracks;
                players.erase(std::remove_if(players.begin(), players.end(),
                    [&](const Track& q) { return q.id == removed.id; }), players.end());
                const FrameTracks withHole = pipe.replayTracks(hole);
                for (const Track& q : scene.tracks) {
                    if (!q.onCourt || q.id == removed.id) continue;
                    ++comparisons;
                    const Track* other = findId(withHole, q.id);
                    if (other && other->team == q.team && other->courtM == q.courtM) ++independent;
                }
            }
        }
        if (i < 2) continue;
        const auto& a = raw[(i - 2) % 3];
        const auto& b = raw[(i - 1) % 3];
        if (!sameReplayShot(a, b) || !sameReplayShot(b, current)) continue;
        for (const Track& q : b.frame.tracks) {
            const Track* p = findId(a.frame, q.id);
            const Track* r = findId(current.frame, q.id);
            if (!q.visible || !q.onCourt || !p || !r || !p->visible || !p->onCourt || !r->visible || !r->onCourt ||
                p->team != q.team || r->team != q.team) continue;
            const Track* l = findId(display[(i - 2) % 3], q.id);
            const Track* m = findId(display[(i - 1) % 3], q.id);
            const Track* n = findId(scene, q.id);
            if (!l || !m || !n) continue;
            observedChanges.push_back(glm::distance(q.courtM, (p->courtM + r->courtM) * 0.5f));
            displayedChanges.push_back(glm::distance(m->courtM, (l->courtM + n->courtM) * 0.5f));
        }
    }
    lines.push_back({"Replay", "R-02", "one player's disappearance leaves peers at identical coordinates",
        ofToString(independent) + "/" + ofToString(comparisons) + " unchanged", comparisons > 0 && independent == comparisons});
    const float before = percentile90(observedChanges), after = percentile90(displayedChanges);
    lines.push_back({"Replay", "R-03", "three-frame jitter falls for confirmed player tracks",
        ofToString(observedChanges.size()) + " triplets, P90 " + ofToString(before, 4) + " -> " + ofToString(after, 4) + " m",
        !observedChanges.empty() && after < before});
    lines.push_back({"Replay", "R-04", "unmapped camera shots never receive court coordinates",
        ofToString(cutaways) + " cutaway frames, " + ofToString(cutawayMarkers) + " markers", cutaways > 0 && cutawayMarkers == 0});
    lines.push_back({"Replay", "R-06", "both right-wing players remain inside the displayed court",
        ofToString(edgePlayers) + "/8 markers on frames 919, 922, 930, 937", edgePlayers == 8});
    lines.push_back({"Replay", "R-07", "a missed sideline player keeps the same kit and leaves the other player fixed",
        ofToString(retainedKits) + "/8 single-frame gaps, location within 0.10 m" + gapFailures, retainedKits == 8});
    lines.push_back({"Replay", "R-08", "sideline markers match the jerseys in the source footage",
        ofToString(matchingKits) + "/8 correct: track 178 WAS, track 186 DAL" + kitFailures, matchingKits == 8});
    lines.push_back({"Replay", "R-09", "two isolated conflicting cache labels do not flip the WAS marker",
        ofToString(continuousKit) + "/4 correct for track 178 on frames 955-958", continuousKit == 4});
    lines.push_back({"Replay", "R-10", "real jersey numbers survive a missing observation",
        ofToString(namedEdgePlayers) + "/8 verified WAS 7 and DAL 26 labels", namedEdgePlayers == 8 && retainedKits == 8});
    lines.push_back({"Replay", "R-11", "ball follows the main-view advance and is absent on cutaways",
        ofToString(ballFrames) + "/233 with a position; " + ofToString(cutawayBalls) + " balls on cutaways",
        ballFrames >= 220 && ballStartX >= 0.f && ballEndX - ballStartX >= 4.f && cutawayBalls == 0});
    const std::string resultsPath = Pipeline::resultsPathFor(cache);
    LoadedTracksPayload rawFixture;
    const bool rawFixtureOk = loadTracksJson(resultsPath, pipe.frameCount(), pipe.width(), pipe.height(),
                                             false, rawFixture);
    lines.push_back(testConsecutiveMisses(video, pipe, rawFixture, rawFixtureOk));
    lines.push_back({"Replay", "R-14", "only one marker per verified jersey and team",
        ofToString(namedPlayers) + " named marks, " + ofToString(repeatedNames) + " duplicate or unnamed teams" + nameFailures,
        namedPlayers > 0 && repeatedNames == 0});
    lines.push_back({"Replay", "R-15", "DAL 31 stays on his own team while guarding WAS 0",
        ofToString(defenderContinuity) + "/" + ofToString(defenderFrames) +
        " frames with the same marker; " + ofToString(defenderHandoffs) +
        "/2 tracker gaps covered; frame 1254 opposing markers and measured counts " +
        (contactTeams ? "correct" : "incorrect"),
        defenderFrames == 190 && defenderContinuity == defenderFrames && defenderHandoffs == 2 && contactTeams});
    constexpr int overlapCheckFrames = firstConfirmedAgain - lastBeforeOverlap + 1;
    lines.push_back({"Replay", "R-16", "DAL 26 remains separate from WAS 7 through baseline occlusion",
        ofToString(hiddenDefenderFrames) + "/" + ofToString(overlapCheckFrames) + " positions, " +
        ofToString(defenderReturnStep, 3) + " m at return; F1254 " +
        ofToString(hiddenDefenderError, 3) + " m from the held-out shoe mark, five markers per team " +
        (guardsSeven ? "yes" : "no"),
        hiddenDefenderFrames == overlapCheckFrames && defenderReturnStep >= 0.f && defenderReturnStep < 0.35f &&
        guardsSeven && hiddenDefenderError >= 0.f && hiddenDefenderError < 0.20f});
    lines.push_back(testAutomaticOcclusion(video, Pipeline::resultsPathFor(cache)));
    bool sameAfterSeek = false;
    FrameResult seek;
    if (saved377Foot && pipe.resultAt(377, seek)) {
        const auto replayed = pipe.replayTracks(seek);
        const Track* player = findId(replayed, 81);
        sameAfterSeek = player && player->jerseyNumber == "25" && player->courtM == *saved377Foot;
    }
    lines.push_back({"Replay", "R-18", "DAL 25 survives a short tracker round trip",
        ofToString(shortHandoffFrames) + "/8 frames with the same jersey, maximum step " +
        ofToString(shortHandoffStep, 3) + " m, seek " + (sameAfterSeek ? "consistent" : "changed"),
        shortHandoffFrames == 8 && shortHandoffStep < 0.26f && sameAfterSeek});
    lines.push_back({"Replay", "R-19", "camera footprint stays on the visible court and hides on cutaways",
        ofToString(footprintFrames) + " footprints, " + ofToString(footprintMisses) + " calibrated misses, " +
        ofToString(invalidFootprints) + " invalid",
        footprintFrames > 0 && footprintMisses == 0 && invalidFootprints == 0});
    lines.push_back(testScreenOcclusionBridging(video, pipe, rawFixture, rawFixtureOk));

    // R-21: Guard reported replay frames against truncated ghosts, shadowed-white flips, and cap evictions.
    const auto checkReported = [&](int fi, int expectIdA, int expectIdB, int ghostId,
                                   int minA, int maxA, int expectB, std::string& failures) {
        FrameResult rawFrame;
        if (!pipe.resultAt(fi, rawFrame)) { failures += " F" + ofToString(fi) + "(missing)"; return false; }
        const FrameTracks scene = pipe.replayTracks(rawFrame);
        int cntA = 0, cntB = 0;
        for (const Track& q : scene.tracks) {
            if (q.team == Team::A) ++cntA;
            else if (q.team == Team::B) ++cntB;
        }
        bool ok = cntA >= minA && cntA <= maxA && cntB == expectB;
        if (expectIdA >= 0) ok = ok && kitMatches(findId(scene, expectIdA), "WAS");
        if (expectIdB >= 0) ok = ok && kitMatches(findId(scene, expectIdB), "DAL");
        if (ghostId >= 0)   ok = ok && (findId(scene, ghostId) == nullptr);
        if (!ok) {
            failures += " F" + ofToString(fi) + "(" + ofToString(cntA) + "/" + ofToString(cntB) + ")";
        }
        return ok;
    };
    std::string r21Fail;
    const bool r21Ok =
        checkReported(83,   30,  -1, 22, 4, 4, 4, r21Fail) &&
        checkReported(1027, 192, 199, -1, 5, 5, 5, r21Fail) &&
        checkReported(2783, 504, 520, -1, 4, 5, 5, r21Fail) &&
        checkReported(2783, 523, 524, -1, 4, 5, 5, r21Fail) &&
        checkReported(3112, 559, 556, -1, 4, 5, 5, r21Fail) &&
        checkReported(3294, 576, 574, -1, 5, 5, 5, r21Fail);
    lines.push_back({"Replay", "R-21", "reported replay frames keep correct kits, counts, and no truncated ghost",
        r21Ok ? "F83, F1027, F2783, F3112, F3294 all verified" : ("failed:" + r21Fail), r21Ok});

    // R-22: Guard 3D-reconstructed ball trajectory against diameter_px height explosions and shot-arc teleports.
    float maxBallSpd = 0.f, shot1MaxSpd = 0.f, shot2MaxSpd = 0.f;
    float shot1MinRimDist = 99.f, shot2MinY = 99.f;
    int shot2Frames = 0;
    int prevBallFrame = -1;
    glm::vec2 prevBallPos{};
    const glm::vec2 leftRim(pipe.spec().rimToBaseline, 0.5f * pipe.spec().width);
    const double fps = pipe.fps() > 0.f ? static_cast<double>(pipe.fps()) : 59.94;
    for (int i = 0; i < pipe.frameCount(); ++i) {
        FrameResult rawFrame;
        if (!pipe.resultAt(i, rawFrame)) continue;
        const FrameTracks scene = pipe.replayTracks(rawFrame);
        if (!scene.ball) continue;
        const glm::vec2 p = scene.ball->courtM;
        if (prevBallFrame >= 0 && (i - prevBallFrame) > 0 && (i - prevBallFrame) <= 5) {
            const float spd = glm::distance(p, prevBallPos) /
                              static_cast<float>((i - prevBallFrame) / fps);
            maxBallSpd = std::max(maxBallSpd, spd);
            if (i >= 206 && i <= 278) shot1MaxSpd = std::max(shot1MaxSpd, spd);
            if (i >= 3595 && i <= 3621) shot2MaxSpd = std::max(shot2MaxSpd, spd);
        }
        if (i >= 274 && i <= 278) shot1MinRimDist = std::min(shot1MinRimDist, glm::distance(p, leftRim));
        if (i >= 3595 && i <= 3621) {
            ++shot2Frames;
            shot2MinY = std::min(shot2MinY, p.y);
        }
        prevBallFrame = i;
        prevBallPos = p;
    }
    const bool r22Ok = maxBallSpd <= 22.0f && shot1MaxSpd <= 18.0f && shot1MinRimDist <= 1.2f &&
                       shot2Frames >= 15 && shot2MaxSpd <= 18.0f && shot2MinY >= 3.5f;
    lines.push_back({"Replay", "R-22", "ball trajectory obeys physical speed bounds and smooth shot arcs",
        "maxSpd=" + ofToString(maxBallSpd, 1) + " m/s, shot1 rimDist=" + ofToString(shot1MinRimDist, 2) +
        " m (max " + ofToString(shot1MaxSpd, 1) + "), shot2 n=" + ofToString(shot2Frames) +
        " minY=" + ofToString(shot2MinY, 2) + " m (max " + ofToString(shot2MaxSpd, 1) + ")",
        r22Ok});

    // R-23: Verify automatic jersey recognition coverage jump and visually audited late-shot labels.
    const auto checkJersey = [&](int fi, int tid, const std::string& teamCode, const std::string& num,
                                 std::string& fails) {
        FrameResult rawFrame;
        if (!pipe.resultAt(fi, rawFrame)) { fails += " F" + ofToString(fi) + "(missing)"; return false; }
        const FrameTracks scene = pipe.replayTracks(rawFrame);
        const Track* p = findId(scene, tid);
        const bool ok = kitMatches(p, teamCode) && p->jerseyNumber == num;
        if (!ok) {
            fails += " F" + ofToString(fi) + ":" + ofToString(tid) + "(got=" +
                     (p ? p->jerseyNumber : "none") + ")";
        }
        return ok;
    };
    std::string r23Fail;
    const bool r23Markers =
        checkJersey(2783, 515, "WAS", "24", r23Fail) &&
        checkJersey(2783, 526, "WAS", "0",  r23Fail) &&
        checkJersey(3112, 552, "WAS", "0",  r23Fail) &&
        checkJersey(3112, 554, "WAS", "24", r23Fail) &&
        checkJersey(3112, 564, "DAL", "20", r23Fail) &&
        checkJersey(3112, 567, "DAL", "11", r23Fail) &&
        checkJersey(3294, 554, "WAS", "24", r23Fail) &&
        checkJersey(3294, 567, "DAL", "11", r23Fail) &&
        checkJersey(3294, 570, "WAS", "0",  r23Fail) &&
        checkJersey(3294, 579, "WAS", "22", r23Fail) &&
        checkJersey(3294, 580, "DAL", "20", r23Fail) &&
        checkJersey(3600, 601, "WAS", "22", r23Fail) &&
        checkJersey(3600, 602, "DAL", "21", r23Fail) &&
        checkJersey(3600, 606, "WAS", "0",  r23Fail) &&
        checkJersey(3600, 609, "DAL", "25", r23Fail) &&
        checkJersey(3600, 611, "DAL", "31", r23Fail);
    const float overallCov = totalDisplayMarks > 0
        ? static_cast<float>(namedPlayers) / static_cast<float>(totalDisplayMarks) : 0.f;
    const float lateCov = lateTotalMarks > 0
        ? static_cast<float>(lateNamedMarks) / static_cast<float>(lateTotalMarks) : 0.f;
    const bool r23Ok = overallCov >= 0.69f && lateCov >= 0.45f && r23Markers && repeatedNames == 0;
    lines.push_back({"Replay", "R-23", "automatic jersey recognition raises coverage and labels late-shot players cleanly",
        "overall=" + ofToString(overallCov * 100.f, 1) + "% (" + ofToString(namedPlayers) + "/" +
        ofToString(totalDisplayMarks) + "), S10+S11=" + ofToString(lateCov * 100.f, 1) + "% (" +
        ofToString(lateNamedMarks) + "/" + ofToString(lateTotalMarks) + ")" +
        (r23Fail.empty() ? "" : (", failed:" + r23Fail)),
        r23Ok});

    // R-24: Verify hybrid full-body Re-ID + cross-shot association coverage and referee/open-set safety.
    std::string r24Fail;
    const bool r24Labels =
        checkJersey(57,   20,  "WAS", "7",  r24Fail) &&
        checkJersey(780,  148, "WAS", "13", r24Fail) &&
        checkJersey(860,  170, "WAS", "13", r24Fail) &&
        checkJersey(2783, 504, "WAS", "13", r24Fail) &&
        checkJersey(2783, 520, "DAL", "20", r24Fail) &&
        checkJersey(2783, 524, "DAL", "11", r24Fail) &&
        checkJersey(2783, 525, "DAL", "21", r24Fail) &&
        checkJersey(2783, 527, "DAL", "31", r24Fail) &&
        checkJersey(2783, 529, "WAS", "22", r24Fail) &&
        checkJersey(2800, 532, "DAL", "5",  r24Fail) &&
        checkJersey(3112, 556, "DAL", "31", r24Fail) &&
        checkJersey(3112, 559, "WAS", "13", r24Fail) &&
        checkJersey(3112, 565, "DAL", "21", r24Fail) &&
        checkJersey(3112, 566, "DAL", "25", r24Fail) &&
        checkJersey(3294, 565, "DAL", "21", r24Fail) &&
        checkJersey(3294, 566, "DAL", "25", r24Fail) &&
        checkJersey(3294, 572, "WAS", "13", r24Fail) &&
        checkJersey(3294, 574, "DAL", "31", r24Fail) &&
        checkJersey(3615, 615, "WAS", "33", r24Fail);
    const auto checkNotNumber = [&](int fi, int tid, const std::string& forbidden, std::string& fails) {
        FrameResult rawFrame;
        if (!pipe.resultAt(fi, rawFrame)) { fails += " F" + ofToString(fi) + "(missing)"; return false; }
        const FrameTracks scene = pipe.replayTracks(rawFrame);
        const Track* p = findId(scene, tid);
        const bool bad = p && (forbidden.empty() ? !p->jerseyNumber.empty() : p->jerseyNumber == forbidden);
        if (bad) fails += " F" + ofToString(fi) + ":" + ofToString(tid) + "(bad=#" + p->jerseyNumber + ")";
        return !bad;
    };
    const bool r24Safety =
        checkNotNumber(3220, 575, "",   r24Fail) &&
        checkNotNumber(2783, 523, "20", r24Fail) &&
        checkNotNumber(3294, 576, "20", r24Fail) &&
        checkNotNumber(3050, 560, "22", r24Fail) &&
        checkNotNumber(3150, 568, "22", r24Fail) &&
        checkNotNumber(826,  144, "5",  r24Fail) &&
        checkNotNumber(838,  144, "5",  r24Fail);
    const bool r24Ok = overallCov >= 0.90f && lateCov >= 0.86f && r24Labels && r24Safety && repeatedNames == 0;
    lines.push_back({"Replay", "R-24", "hybrid Re-ID and cross-shot association keep >=90% coverage and zero referee/open-set false labels",
        "overall=" + ofToString(overallCov * 100.f, 1) + "%, S10+S11=" + ofToString(lateCov * 100.f, 1) +
        "%, 19 audited Re-ID marks + 7 safety checks" + (r24Fail.empty() ? " ok" : (", failed:" + r24Fail)),
        r24Ok});
    lines.push_back(ReplaySelfTestAccess::testCachedReplayBounds());
    return lines;
}
}
