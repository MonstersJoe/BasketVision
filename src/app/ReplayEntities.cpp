#include "app/ReplayEntities.h"
#include "app/JsonSaxUtil.h"

#include "core/CourtSpec.h"
#include "core/FrameCache.h"
#include "ofLog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

namespace bv {
namespace {

// Zero-DOM streaming SAX parser for offline replay entity JSON files (wasdal_seg.json).
class ReplayEntitiesSax final : public sax::FastSaxHandler {
public:
    ReplayEntitiesSax(const FrameCache& video, const CourtSpec& court, ReplayEntities& out)
        : video_(video), court_(court), out_(out) {
        const std::size_t n = static_cast<std::size_t>(std::max(0, video.frameCount()));
        out_.balls.resize(n);
        out_.feet.resize(n);
        out_.refinedFeet.resize(n);
        out_.rescanned.resize(n);
    }

    int version = 0;
    int frames = 0;
    int w = 0;
    int h = 0;
    double fps = 0.0;
    bool hasTrackHash = false;
    bool hasBall = false;
    bool hasIdentities = false;
    std::string error;

    bool null() override {
        if (skipDepth_ == 0) rejectUnexpectedToken();
        return true;
    }

    bool boolean(bool val) override {
        if (skipDepth_ > 0) return true;
        if (state_ == State::BallRow && idx_ == 3) {
            ballInterp_ = val;
            ballInterpOk_ = true;
            ++idx_;
            return true;
        }
        if (state_ != State::Root) rejectUnexpectedToken();
        return true;
    }

    bool number_integer(std::int64_t val) override {
        return handleNumber(static_cast<double>(val), val);
    }
    bool number_unsigned(std::uint64_t val) override {
        const std::int64_t ival = val > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
            ? std::numeric_limits<std::int64_t>::max()
            : static_cast<std::int64_t>(val);
        return handleNumber(static_cast<double>(val), ival);
    }
    bool number_float(double val) override {
        return handleNumber(val, sax::safeDoubleToInt64(val));
    }

    bool string_val(std::string_view val) override {
        if (skipDepth_ > 0) return true;
        switch (state_) {
            case State::Root:
                if (rootKey_ == RootKey::TrackHash) { out_.trackHash.assign(val.data(), val.size()); hasTrackHash = true; }
                break;
            case State::IdRow:
                if (idx_ == 3) { rowTeam_ = teamForCode(val); ++idx_; }
                else if (idx_ == 4) { rowJersey_.assign(val.data(), val.size()); ++idx_; }
                else rejectUnexpectedToken();
                break;
            case State::GapRow:
                if (idx_ == 5) { rowTeam_ = teamForCode(val); ++idx_; }
                else rejectUnexpectedToken();
                break;
            case State::HandoffRow:
                if (idx_ == 5) { rowTeam_ = teamForCode(val); ++idx_; }
                else rejectUnexpectedToken();
                break;
            case State::OverrideRow:
                if (idx_ == 3) { rowTeam_ = teamForCode(val); ++idx_; }
                else rejectUnexpectedToken();
                break;
            case State::RescanRow:
                if (idx_ == 4) { rowTeam_ = teamForCode(val); ++idx_; }
                else rejectUnexpectedToken();
                break;
            default:
                rejectUnexpectedToken();
                break;
        }
        return true;
    }

    bool start_object() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        if (state_ == State::Initial) { state_ = State::Root; return true; }
        if (state_ != State::Root) rejectUnexpectedToken();
        skipDepth_ = 1;
        return true;
    }

    bool key(std::string_view val) override {
        if (skipDepth_ > 0) return true;
        rootKey_ = classifyRootKey(val);
        return true;
    }

    bool end_object() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        if (state_ == State::Root) state_ = State::Done;
        return true;
    }

    bool start_array() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        switch (state_) {
            case State::Root:
                switch (rootKey_) {
                    case RootKey::Ball:          hasBall = true; state_ = State::BallArr; return true;
                    case RootKey::Identities:    hasIdentities = true; state_ = State::IdArr; return true;
                    case RootKey::PlayerGaps:    state_ = State::GapArr; return true;
                    case RootKey::Handoffs:      state_ = State::HandoffArr; return true;
                    case RootKey::TeamOverrides: state_ = State::OverrideArr; return true;
                    case RootKey::Excluded:      state_ = State::ExcludedArr; return true;
                    case RootKey::RefinedFeet:   state_ = State::RefinedArr; return true;
                    case RootKey::Rescanned:     state_ = State::RescanArr; return true;
                    default:                     skipDepth_ = 1; return true;
                }
            case State::BallArr:
                idx_ = 0; rowOk_ = true; ballInterp_ = false; ballInterpOk_ = false;
                state_ = State::BallRow; return true;
            case State::IdArr:
                idx_ = 0; rowOk_ = true; rowTeam_ = Team::Unknown; rowJersey_.clear();
                state_ = State::IdRow; return true;
            case State::GapArr:
                idx_ = 0; rowOk_ = true; rowTeam_ = Team::Unknown; gapPts_.clear(); gapPtsOk_ = true; gapHasPtsArr_ = false;
                state_ = State::GapRow; return true;
            case State::GapRow:
                if (idx_ == 6) { gapHasPtsArr_ = true; state_ = State::GapPtsArr; return true; }
                rejectUnexpectedToken(); skipDepth_ = 1; return true;
            case State::GapPtsArr:
                subIdx_ = 0; ptOk_ = true; state_ = State::GapPtRow; return true;
            case State::HandoffArr:
                idx_ = 0; rowOk_ = true; rowTeam_ = Team::Unknown; state_ = State::HandoffRow; return true;
            case State::OverrideArr:
                idx_ = 0; rowOk_ = true; rowTeam_ = Team::Unknown; state_ = State::OverrideRow; return true;
            case State::ExcludedArr:
                idx_ = 0; rowOk_ = true; state_ = State::ExcludedRow; return true;
            case State::RefinedArr:
                idx_ = 0; rowOk_ = true; state_ = State::RefinedRow; return true;
            case State::RescanArr:
                idx_ = 0; rowOk_ = true; rowTeam_ = Team::Unknown; rescanBoxOk_ = false; rescanFootOk_ = false;
                state_ = State::RescanRow; return true;
            case State::RescanRow:
                if (idx_ == 2) { subIdx_ = 0; ptOk_ = true; state_ = State::RescanBoxArr; return true; }
                if (idx_ == 3) { subIdx_ = 0; ptOk_ = true; state_ = State::RescanFootArr; return true; }
                rejectUnexpectedToken(); skipDepth_ = 1; return true;
            default:
                rejectUnexpectedToken();
                skipDepth_ = 1;
                return true;
        }
    }

    bool end_array() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        switch (state_) {
            case State::BallArr:
            case State::IdArr:
            case State::GapArr:
            case State::HandoffArr:
            case State::OverrideArr:
            case State::ExcludedArr:
            case State::RefinedArr:
            case State::RescanArr:
                state_ = State::Root;
                return true;
            case State::BallRow:
                if (rowOk_ && idx_ == 4 && ballInterpOk_) {
                    const int frame = ints_[0];
                    const float x = floats_[1], y = floats_[2];
                    if (frame >= 0 && frame < video_.frameCount() && std::isfinite(x) && std::isfinite(y) &&
                        x >= 0.f && x <= court_.length && y >= 0.f && y <= court_.width) {
                        ReplayBall b;
                        b.courtM             = {x, y};
                        b.interpolated       = ballInterp_;
                        b.source             = b.interpolated ? BallSource::Interpolated : BallSource::Measured;
                        b.carrierSelectionId = -1;
                        out_.balls[static_cast<std::size_t>(frame)] = b;
                    }
                }
                state_ = State::BallArr;
                return true;
            case State::IdRow:
                if (rowOk_ && idx_ == 5) {
                    const int id = ints_[0], first = ints_[1], last = ints_[2];
                    if (id >= 0 && first >= 0 && last >= first && last < video_.frameCount() &&
                        rowTeam_ != Team::Unknown && rowJersey_.size() <= 2 &&
                        std::all_of(rowJersey_.begin(), rowJersey_.end(), [](char c) { return c >= '0' && c <= '9'; })) {
                        const int selKey = jerseySelectionId(rowTeam_, rowJersey_);
                        out_.identities.push(id, {first, last, rowTeam_, rowJersey_, selKey});
                    }
                }
                state_ = State::IdArr;
                return true;
            case State::GapPtRow:
                if (subIdx_ == 2 && ptOk_ && std::isfinite(subFloats_[0]) && std::isfinite(subFloats_[1]) &&
                    subFloats_[0] >= 0.f && subFloats_[0] < video_.width() &&
                    subFloats_[1] >= 0.f && subFloats_[1] < video_.height()) {
                    gapPts_.push_back({subFloats_[0], subFloats_[1]});
                } else {
                    gapPtsOk_ = false;
                }
                state_ = State::GapPtsArr;
                return true;
            case State::GapPtsArr:
                ++idx_;
                state_ = State::GapRow;
                return true;
            case State::GapRow:
                if (rowOk_ && idx_ == 7 && gapHasPtsArr_ && gapPtsOk_ && !gapPts_.empty()) {
                    const int beforeTrack = ints_[0], afterTrack = ints_[1];
                    const int first = ints_[2], last = ints_[3], afterEnd = ints_[4];
                    if (beforeTrack >= 0 && afterTrack >= 0 && first >= 0 && last > first && afterEnd >= last &&
                        afterEnd < video_.frameCount() && rowTeam_ != Team::Unknown &&
                        last - first - 1 == static_cast<int>(gapPts_.size())) {
                        for (int i = first + 1; i < last; ++i) {
                            out_.feet[static_cast<std::size_t>(i)].push_back(
                                {beforeTrack, gapPts_[static_cast<std::size_t>(i - first - 1)], rowTeam_});
                        }
                        out_.reacquisitions.push(afterTrack, {last, afterEnd, beforeTrack, first, rowTeam_});
                        out_.forwardReacquisitions.push(beforeTrack, {first, afterTrack, last, rowTeam_});
                    }
                }
                state_ = State::GapArr;
                return true;
            case State::HandoffRow:
                if (rowOk_ && idx_ == 6) {
                    const int beforeTrack = ints_[0], afterTrack = ints_[1];
                    const int lastBefore = ints_[2], firstAfter = ints_[3], lastAfter = ints_[4];
                    if (beforeTrack >= 0 && afterTrack >= 0 && beforeTrack != afterTrack &&
                        lastBefore >= 0 && firstAfter > lastBefore && lastAfter >= firstAfter &&
                        lastAfter < video_.frameCount() && rowTeam_ != Team::Unknown) {
                        out_.reacquisitions.push(afterTrack, {firstAfter, lastAfter, beforeTrack, lastBefore, rowTeam_});
                        out_.forwardReacquisitions.push(beforeTrack, {lastBefore, afterTrack, firstAfter, rowTeam_});
                    }
                }
                state_ = State::HandoffArr;
                return true;
            case State::OverrideRow:
                if (rowOk_ && idx_ == 4) {
                    const int id = ints_[0], first = ints_[1], last = ints_[2];
                    if (id >= 0 && first >= 0 && last >= first && last < video_.frameCount() && rowTeam_ != Team::Unknown) {
                        out_.teamOverrides.push(id, {first, last, rowTeam_});
                    }
                }
                state_ = State::OverrideArr;
                return true;
            case State::ExcludedRow:
                if (rowOk_ && idx_ == 3) {
                    const int id = ints_[0], first = ints_[1], last = ints_[2];
                    if (id >= 0 && first >= 0 && last >= first && last < video_.frameCount()) {
                        out_.excluded.push(id, {first, last});
                    }
                }
                state_ = State::ExcludedArr;
                return true;
            case State::RefinedRow:
                if (rowOk_ && idx_ == 4) {
                    const int frame = ints_[0], id = ints_[1];
                    const float fx = floats_[2], fy = floats_[3];
                    if (frame >= 0 && frame < video_.frameCount() && id >= 0 &&
                        std::isfinite(fx) && std::isfinite(fy) &&
                        fx >= 0.f && fx < video_.width() && fy >= 0.f && fy < video_.height()) {
                        auto& bucket = out_.refinedFeet[static_cast<std::size_t>(frame)];
                        bool updated = false;
                        for (auto& entry : bucket) {
                            if (entry.first == id) { entry.second = {fx, fy}; updated = true; break; }
                        }
                        if (!updated) bucket.emplace_back(id, glm::vec2{fx, fy});
                    }
                }
                state_ = State::RefinedArr;
                return true;
            case State::RescanBoxArr:
                rescanBoxOk_ = (ptOk_ && subIdx_ == 4);
                ++idx_;
                state_ = State::RescanRow;
                return true;
            case State::RescanFootArr:
                rescanFootOk_ = (ptOk_ && subIdx_ == 2);
                ++idx_;
                state_ = State::RescanRow;
                return true;
            case State::RescanRow:
                if (rowOk_ && idx_ == 5 && rescanBoxOk_ && rescanFootOk_) {
                    const int frame = ints_[0], id = ints_[1];
                    const float bx = rescanBox_[0], by = rescanBox_[1], bw = rescanBox_[2], bh = rescanBox_[3];
                    const float fx = rescanFoot_[0], fy = rescanFoot_[1];
                    if (frame >= 0 && frame < video_.frameCount() && id >= 0 && rowTeam_ != Team::Unknown &&
                        std::isfinite(bx) && std::isfinite(by) && bw >= 4.f && bh >= 4.f &&
                        std::isfinite(fx) && std::isfinite(fy) &&
                        fx >= 0.f && fx < video_.width() && fy >= 0.f && fy < video_.height()) {
                        out_.rescanned[static_cast<std::size_t>(frame)].push_back(
                            {id, ofRectangle(bx, by, bw, bh), {fx, fy}, rowTeam_});
                    }
                }
                state_ = State::RescanArr;
                return true;
            default:
                return true;
        }
    }

    void parse_error(std::size_t pos, const char* msg) override {
        error = std::string(msg ? msg : "parse error") + " at byte " + std::to_string(pos);
    }

private:
    enum class State {
        Initial, Root,
        BallArr, BallRow,
        IdArr, IdRow,
        GapArr, GapRow, GapPtsArr, GapPtRow,
        HandoffArr, HandoffRow,
        OverrideArr, OverrideRow,
        ExcludedArr, ExcludedRow,
        RefinedArr, RefinedRow,
        RescanArr, RescanRow, RescanBoxArr, RescanFootArr,
        Done
    };

    enum class RootKey : std::uint8_t {
        Unknown = 0, Version, Frames, W, H, Fps, TrackHash,
        Ball, Identities, PlayerGaps, Handoffs, TeamOverrides, Excluded, RefinedFeet, Rescanned
    };

    static RootKey classifyRootKey(std::string_view s) {
        if (s == "version") return RootKey::Version;
        if (s == "frames") return RootKey::Frames;
        if (s == "w") return RootKey::W;
        if (s == "h") return RootKey::H;
        if (s == "fps") return RootKey::Fps;
        if (s == "trackHash") return RootKey::TrackHash;
        if (s == "ball") return RootKey::Ball;
        if (s == "identities") return RootKey::Identities;
        if (s == "playerGaps") return RootKey::PlayerGaps;
        if (s == "handoffs") return RootKey::Handoffs;
        if (s == "teamOverrides") return RootKey::TeamOverrides;
        if (s == "excluded") return RootKey::Excluded;
        if (s == "refinedFeet") return RootKey::RefinedFeet;
        if (s == "rescanned") return RootKey::Rescanned;
        return RootKey::Unknown;
    }

    static Team teamForCode(std::string_view code) {
        return code == "WAS" ? Team::A : code == "DAL" ? Team::B : Team::Unknown;
    }

    void rejectUnexpectedToken() {
        switch (state_) {
            case State::GapPtRow:
            case State::RescanBoxArr:
            case State::RescanFootArr:
                ptOk_ = false;
                rowOk_ = false;
                break;
            case State::BallRow:
            case State::IdRow:
            case State::GapRow:
            case State::GapPtsArr:
            case State::HandoffRow:
            case State::OverrideRow:
            case State::ExcludedRow:
            case State::RefinedRow:
            case State::RescanRow:
                rowOk_ = false;
                break;
            default:
                break;
        }
    }

    bool handleNumber(double dval, std::int64_t ival) {
        if (skipDepth_ > 0) return true;
        const int clampedInt = sax::clampToInt(ival);
        switch (state_) {
            case State::Root:
                switch (rootKey_) {
                    case RootKey::Version: version = clampedInt; break;
                    case RootKey::Frames:  frames = clampedInt; break;
                    case RootKey::W:       w = clampedInt; break;
                    case RootKey::H:       h = clampedInt; break;
                    case RootKey::Fps:     fps = dval; break;
                    default: break;
                }
                break;
            case State::BallRow:
            case State::IdRow:
            case State::OverrideRow:
            case State::ExcludedRow:
                if (idx_ < 3) {
                    ints_[static_cast<std::size_t>(idx_)] = clampedInt;
                    floats_[static_cast<std::size_t>(idx_)] = static_cast<float>(dval);
                    ++idx_;
                } else {
                    rejectUnexpectedToken();
                }
                break;
            case State::GapRow:
            case State::HandoffRow:
                if (idx_ < 5) {
                    ints_[static_cast<std::size_t>(idx_)] = clampedInt;
                    floats_[static_cast<std::size_t>(idx_)] = static_cast<float>(dval);
                    ++idx_;
                } else {
                    rejectUnexpectedToken();
                }
                break;
            case State::RefinedRow:
                if (idx_ < 4) {
                    ints_[static_cast<std::size_t>(idx_)] = clampedInt;
                    floats_[static_cast<std::size_t>(idx_)] = static_cast<float>(dval);
                    ++idx_;
                } else {
                    rejectUnexpectedToken();
                }
                break;
            case State::RescanRow:
                if (idx_ < 2) {
                    ints_[static_cast<std::size_t>(idx_)] = clampedInt;
                    floats_[static_cast<std::size_t>(idx_)] = static_cast<float>(dval);
                    ++idx_;
                } else {
                    rejectUnexpectedToken();
                }
                break;
            case State::GapPtRow:
                if (subIdx_ < 2) subFloats_[static_cast<std::size_t>(subIdx_++)] = static_cast<float>(dval);
                else rejectUnexpectedToken();
                break;
            case State::RescanBoxArr:
                if (subIdx_ < 4) rescanBox_[static_cast<std::size_t>(subIdx_++)] = static_cast<float>(dval);
                else rejectUnexpectedToken();
                break;
            case State::RescanFootArr:
                if (subIdx_ < 2) rescanFoot_[static_cast<std::size_t>(subIdx_++)] = static_cast<float>(dval);
                else rejectUnexpectedToken();
                break;
            default:
                rejectUnexpectedToken();
                break;
        }
        return true;
    }

    const FrameCache& video_;
    const CourtSpec& court_;
    ReplayEntities& out_;
    State state_ = State::Initial;
    int skipDepth_ = 0;
    RootKey rootKey_ = RootKey::Unknown;
    int idx_ = 0;
    int subIdx_ = 0;
    std::array<int, 6> ints_{};
    std::array<float, 6> floats_{};
    std::array<float, 2> subFloats_{};
    std::array<float, 4> rescanBox_{};
    std::array<float, 2> rescanFoot_{};
    bool rowOk_ = true;
    bool ballInterp_ = false;
    bool ballInterpOk_ = false;
    bool ptOk_ = true;
    bool gapPtsOk_ = true;
    bool gapHasPtsArr_ = false;
    bool rescanBoxOk_ = false;
    bool rescanFootOk_ = false;
    Team rowTeam_ = Team::Unknown;
    std::string rowJersey_;
    std::vector<glm::vec2> gapPts_;
};

std::uint16_t encodeJerseyDigits(const std::string& s) {
    if (s.size() == 1 && s[0] >= '0' && s[0] <= '9') {
        return static_cast<std::uint16_t>((1u << 8) | static_cast<unsigned>(s[0] - '0'));
    }
    if (s.size() == 2 && s[0] >= '0' && s[0] <= '9' && s[1] >= '0' && s[1] <= '9') {
        const unsigned val = static_cast<unsigned>(s[0] - '0') * 10u + static_cast<unsigned>(s[1] - '0');
        return static_cast<std::uint16_t>((2u << 8) | val);
    }
    return 0;
}

} // namespace

// Return true when another track already claims (team, jersey) at frame.
bool ReplayEntities::hasJerseyAt(int frame, Team team, const std::string& jersey, int exceptTrack) const {
    if (team == Team::Unknown || jersey.empty()) return false;
    if (frameClaimOffsets.size() >= 2u) {
        if (frame < 0 || static_cast<std::size_t>(frame) + 1u >= frameClaimOffsets.size()) return false;
        if (const std::uint16_t code = encodeJerseyDigits(jersey); code != 0) {
            const auto tm = static_cast<std::uint8_t>(team);
            const std::uint32_t beg = frameClaimOffsets[static_cast<std::size_t>(frame)];
            const std::uint32_t end = frameClaimOffsets[static_cast<std::size_t>(frame) + 1u];
            for (std::uint32_t i = beg; i < end; ++i) {
                const FrameJerseyClaim& c = frameClaims[i];
                if (c.trackId != exceptTrack && c.team == tm && c.code == code) return true;
            }
            return false;
        }
    }
    for (std::size_t tid = 0; tid < identities.direct.size(); ++tid) {
        if (static_cast<int>(tid) == exceptTrack) continue;
        for (const ReplayIdentity& item : identities.direct[tid]) {
            if (frame >= item.firstFrame && frame <= item.lastFrame &&
                item.team == team && item.jersey == jersey) {
                return true;
            }
        }
    }
    for (const auto& entry : identities.overflow) {
        if (entry.first == exceptTrack) continue;
        for (const ReplayIdentity& item : entry.second) {
            if (frame >= item.firstFrame && frame <= item.lastFrame &&
                item.team == team && item.jersey == jersey) {
                return true;
            }
        }
    }
    return false;
}

// Return true only when [fromFrame, toFrame] intersects two conflicting team/jersey intervals on track.
bool ReplayEntities::crossesConflictingIdentity(int track, int fromFrame, int toFrame) const {
    const int lo = std::min(fromFrame, toFrame);
    const int hi = std::max(fromFrame, toFrame);
    if (lo >= hi) return false;
    const auto* idList = identities.find(track);
    const auto* ovList = teamOverrides.find(track);
    if ((!idList || idList->size() <= 1) && !ovList) return false;
    if (!idList && ovList->size() <= 1) return false;

    Team seenTeam = Team::Unknown;
    const std::string* seenJersey = nullptr;
    auto observe = [&](Team tm, const std::string* jn) -> bool {
        if (tm != Team::Unknown) {
            if (seenTeam != Team::Unknown && seenTeam != tm) return true;
            seenTeam = tm;
        }
        if (jn && !jn->empty()) {
            if (seenJersey && *seenJersey != *jn) return true;
            seenJersey = jn;
        }
        return false;
    };
    if (idList) {
        for (const ReplayIdentity& item : *idList) {
            if (item.lastFrame < lo || item.firstFrame > hi) continue;
            if (observe(item.team, &item.jersey)) return true;
        }
    }
    if (ovList) {
        for (const ReplayTeamOverride& item : *ovList) {
            if (item.lastFrame < lo || item.firstFrame > hi) continue;
            if (observe(item.team, nullptr)) return true;
        }
    }
    return false;
}

// Return true when [fromFrame, toFrame] crosses out of or into a separate identity/override interval on track.
bool ReplayEntities::crossesSegmentBoundary(int track, int fromFrame, int toFrame) const {
    if (toFrame <= fromFrame) return false;
    if (const auto* idList = identities.find(track)) {
        for (const ReplayIdentity& item : *idList) {
            if ((fromFrame <= item.lastFrame && toFrame > item.lastFrame) ||
                (fromFrame < item.firstFrame && toFrame >= item.firstFrame)) {
                return true;
            }
        }
    }
    if (const auto* ovList = teamOverrides.find(track)) {
        for (const ReplayTeamOverride& item : *ovList) {
            if ((fromFrame <= item.lastFrame && toFrame > item.lastFrame) ||
                (fromFrame < item.firstFrame && toFrame >= item.firstFrame)) {
                return true;
            }
        }
    }
    return false;
}

// Return true when track carried an opposing-team identity or override within lookbackFrames before frame.
bool ReplayEntities::hasOpposingRecentIdentity(int frame, int track, Team team, int lookbackFrames) const {
    if (team == Team::Unknown) return false;
    const int lo = frame - lookbackFrames;
    if (const auto* idList = identities.find(track)) {
        for (const ReplayIdentity& item : *idList) {
            if (item.team != Team::Unknown && item.team != team &&
                item.lastFrame >= lo && item.firstFrame <= frame) {
                return true;
            }
        }
    }
    if (const auto* ovList = teamOverrides.find(track)) {
        for (const ReplayTeamOverride& item : *ovList) {
            if (item.team != Team::Unknown && item.team != team &&
                item.lastFrame >= lo && item.firstFrame <= frame) {
                return true;
            }
        }
    }
    return false;
}

const ReplayForwardLink* ReplayEntities::nextLinkAt(int frame, int track, Team team) const {
    const auto* list = forwardReacquisitions.find(track);
    if (!list) return nullptr;
    const ReplayForwardLink* best = nullptr;
    int bestDelta = std::numeric_limits<int>::max();
    for (const ReplayForwardLink& link : *list) {
        if (link.team != team || link.lastBeforeFrame < frame || link.nextFrame <= frame) continue;
        if (crossesSegmentBoundary(track, frame, link.lastBeforeFrame)) continue;
        const int delta = link.lastBeforeFrame - frame;
        if (delta < bestDelta) {
            bestDelta = delta;
            best = &link;
        }
    }
    return best;
}

// Walk forward along same-team handoffs to inherit a later verified jersey number.
const ReplayIdentity* ReplayEntities::resolveForwardJersey(int frame, int track, Team team) const {
    int curFrame = frame;
    int curTrack = track;
    for (int hops = 0; hops < 32; ++hops) {
        const auto* link = nextLinkAt(curFrame, curTrack, team);
        if (!link || link->nextFrame <= curFrame) break;
        const ReplayIdentity* later = identityAt(link->nextFrame, link->nextTrack);
        if (later && later->team != team) break;
        if (later && !later->jersey.empty()) return later;
        curFrame = link->nextFrame;
        curTrack = link->nextTrack;
    }
    return nullptr;
}

// Links move backward in time for canonical origin, and fall back forward for jersey lookup.
std::optional<ReplayOrigin> ReplayEntities::resolveOrigin(int frame, int track) const {
    const auto* link = reacquiredAt(frame, track);
    if (!link) return std::nullopt;
    const int origFrame = frame;
    const int origTrack = track;
    const Team team = link->team;
    const ReplayIdentity* name = identityAt(frame, track);
    if (name && name->team != team) return std::nullopt;
    if (name && name->jersey.empty()) name = nullptr;
    bool linked = false;
    for (; link && link->team == team; link = reacquiredAt(frame, track)) {
        if (link->previousFrame < 0 || link->previousFrame >= frame) break;
        const ReplayIdentity* earlier = identityAt(link->previousFrame, link->previousTrack);
        if (earlier && (earlier->team != team ||
                       (name && !earlier->jersey.empty() && name->jersey != earlier->jersey))) break;
        if (!name && earlier && !earlier->jersey.empty()) name = earlier;
        frame = link->previousFrame;
        track = link->previousTrack;
        linked = true;
    }
    if (!linked) return std::nullopt;
    if (!name) name = resolveForwardJersey(origFrame, origTrack, team);
    return ReplayOrigin{track, team, name};
}

bool ReplayEntities::applyIdentity(int frame, Track& track) const {
    if (isExcludedAt(frame, track.id)) return false;
    bool matched = false;
    if (const ReplayIdentity* identity = identityAt(frame, track.id)) {
        track.team = identity->team;
        track.jerseyNumber = identity->jersey;
        matched = true;
    } else {
        const Team overrideTeam = teamOverrideAt(frame, track.id);
        if (overrideTeam != Team::Unknown) {
            track.team = overrideTeam;
            matched = true;
        } else if (const auto* idList = identities.find(track.id)) {
            // Bridge brief unreviewed head/tail edges (<= 20 frames) on the same uncontested track.
            const ReplayIdentity* nearest = nullptr;
            int bestDist = 21;
            for (const ReplayIdentity& item : *idList) {
                const int dist = (frame < item.firstFrame) ? (item.firstFrame - frame)
                               : (frame > item.lastFrame)  ? (frame - item.lastFrame)
                                                           : 0;
                if (dist >= bestDist) continue;
                const int anchor = (frame < item.firstFrame) ? item.firstFrame : item.lastFrame;
                if (crossesConflictingIdentity(track.id, frame, anchor)) continue;
                bestDist = dist;
                nearest = &item;
            }
            if (nearest) {
                track.team = nearest->team;
                if (!nearest->jersey.empty() &&
                    !hasJerseyAt(frame, nearest->team, nearest->jersey, track.id)) {
                    track.jerseyNumber = nearest->jersey;
                }
                matched = true;
            }
        }
    }
    if (track.jerseyNumber.empty() && track.team != Team::Unknown) {
        if (const ReplayIdentity* fwd = resolveForwardJersey(frame, track.id, track.team)) {
            if (!fwd->jersey.empty() && !hasJerseyAt(frame, track.team, fwd->jersey, track.id)) {
                track.jerseyNumber = fwd->jersey;
                matched = true;
            }
        }
    }
    return matched;
}

std::string replayTrackHashBytes(const char* data, std::size_t size) {
    std::uint64_t value = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        value ^= static_cast<unsigned char>(data[i]);
        value *= 1099511628211ull;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = kHex[value & 0xFu];
        value >>= 4;
    }
    return out;
}

namespace {

void buildCompressedFrameClaims(ReplayEntities& extras, int nFrames) {
    extras.frameClaimOffsets.assign(static_cast<std::size_t>(nFrames) + 1u, 0u);
    auto countTrackIdentities = [&](const std::vector<ReplayIdentity>& list) {
        for (const ReplayIdentity& item : list) {
            const std::uint16_t code = encodeJerseyDigits(item.jersey);
            if (code == 0 || item.team == Team::Unknown) continue;
            const int lo = std::max(0, item.firstFrame);
            const int hi = std::min(nFrames - 1, item.lastFrame);
            for (int f = lo; f <= hi; ++f) {
                ++extras.frameClaimOffsets[static_cast<std::size_t>(f) + 1u];
            }
        }
    };
    for (const auto& list : extras.identities.direct) countTrackIdentities(list);
    for (const auto& kv : extras.identities.overflow) countTrackIdentities(kv.second);

    for (int f = 0; f < nFrames; ++f) {
        extras.frameClaimOffsets[static_cast<std::size_t>(f) + 1u] +=
            extras.frameClaimOffsets[static_cast<std::size_t>(f)];
    }
    extras.frameClaims.resize(extras.frameClaimOffsets.back());
    std::vector<std::uint32_t> writePos = extras.frameClaimOffsets;
    auto indexTrackIdentities = [&](int tid, const std::vector<ReplayIdentity>& list) {
        for (const ReplayIdentity& item : list) {
            const std::uint16_t code = encodeJerseyDigits(item.jersey);
            if (code == 0 || item.team == Team::Unknown) continue;
            const int lo = std::max(0, item.firstFrame);
            const int hi = std::min(nFrames - 1, item.lastFrame);
            const FrameJerseyClaim claim{tid, static_cast<std::uint8_t>(item.team), code};
            for (int f = lo; f <= hi; ++f) {
                const std::uint32_t pos = writePos[static_cast<std::size_t>(f)]++;
                extras.frameClaims[pos] = claim;
            }
        }
    };
    for (std::size_t tid = 0; tid < extras.identities.direct.size(); ++tid) {
        indexTrackIdentities(static_cast<int>(tid), extras.identities.direct[tid]);
    }
    for (const auto& kv : extras.identities.overflow) {
        indexTrackIdentities(kv.first, kv.second);
    }
}

ReplayEntities loadReplayEntitiesBinaryView(const char* rawData, std::size_t rawSize, const std::string& path,
                                             const FrameCache& video, const CourtSpec& court) {
#pragma pack(push, 1)
    struct BinEntHdr {
        char          magic[8];
        std::uint32_t frameCount;
        std::uint32_t idCount;
        std::uint32_t ballCount;
        std::uint32_t flags;
    };
    struct BinEntId {
        std::int32_t trackId;
        std::int32_t firstFrame;
        std::int32_t lastFrame;
        std::uint8_t team;
        std::uint8_t pad[3];
        char         jersey[8];
    };
    struct BinEntBall {
        std::uint32_t frameIndex;
        float         courtX, courtY;
        float         imageX, imageY;
        float         confidence;
        std::uint8_t  estimated;
        std::uint8_t  pad[3];
    };
#pragma pack(pop)
    static_assert(sizeof(BinEntHdr) == 24, "BinEntHdr size");
    static_assert(sizeof(BinEntId) == 24, "BinEntId size");
    static_assert(sizeof(BinEntBall) == 28, "BinEntBall size");

    ReplayEntities extras;
    if (rawSize < sizeof(BinEntHdr)) return extras;
    BinEntHdr hdr{};
    std::memcpy(&hdr, rawData, sizeof(hdr));
    if (static_cast<int>(hdr.frameCount) != video.frameCount()) {
        ofLogWarning("Replay") << "entities.bvbin frameCount mismatch: " << path;
        return extras;
    }
    const std::size_t idBytes   = static_cast<std::size_t>(hdr.idCount) * sizeof(BinEntId);
    const std::size_t ballBytes = static_cast<std::size_t>(hdr.ballCount) * sizeof(BinEntBall);
    if (rawSize < sizeof(BinEntHdr) + idBytes + ballBytes) {
        ofLogWarning("Replay") << "entities.bvbin truncated: " << path;
        return extras;
    }

    const int nFrames = std::max(0, video.frameCount());
    extras.trackHash = "BVTRK001";
    extras.balls.resize(static_cast<std::size_t>(nFrames));

    const char* cur = rawData + sizeof(BinEntHdr);
    for (std::uint32_t i = 0; i < hdr.idCount; ++i) {
        BinEntId rec{};
        std::memcpy(&rec, cur + static_cast<std::size_t>(i) * sizeof(BinEntId), sizeof(rec));
        if (rec.trackId < 0 || rec.firstFrame > rec.lastFrame) continue;
        const Team tm = (rec.team == 1u) ? Team::A : ((rec.team == 2u) ? Team::B : Team::Unknown);
        if (tm == Team::Unknown) continue;
        std::size_t len = 0;
        while (len < sizeof(rec.jersey) && rec.jersey[len] != '\0') ++len;
        std::string jersey(rec.jersey, len);
        if (jersey.empty()) continue;

        ReplayIdentity item;
        item.firstFrame   = std::max(0, static_cast<int>(rec.firstFrame));
        item.lastFrame    = std::min(nFrames - 1, static_cast<int>(rec.lastFrame));
        if (item.firstFrame > item.lastFrame) continue;
        item.team         = tm;
        item.jersey       = std::move(jersey);
        item.selectionKey = jerseySelectionId(item.team, item.jersey);
        extras.identities.push(rec.trackId, std::move(item));
    }

    cur += idBytes;
    const float maxX = court.length + 1.5f;
    const float maxY = court.width + 1.5f;
    for (std::uint32_t i = 0; i < hdr.ballCount; ++i) {
        BinEntBall rec{};
        std::memcpy(&rec, cur + static_cast<std::size_t>(i) * sizeof(BinEntBall), sizeof(rec));
        const int fi = static_cast<int>(rec.frameIndex);
        if (fi < 0 || fi >= nFrames) continue;
        if (!std::isfinite(rec.courtX) || !std::isfinite(rec.courtY)) continue;
        if (rec.courtX < -1.5f || rec.courtX > maxX || rec.courtY < -1.5f || rec.courtY > maxY) continue;
        ReplayBall b;
        b.courtM             = {std::clamp(rec.courtX, 0.f, court.length), std::clamp(rec.courtY, 0.f, court.width)};
        b.interpolated       = (rec.estimated != 0);
        b.source             = b.interpolated ? BallSource::Interpolated : BallSource::Measured;
        b.carrierSelectionId = -1;
        extras.balls[static_cast<std::size_t>(fi)] = b;
    }

    buildCompressedFrameClaims(extras, nFrames);
    ofLogNotice("Replay") << "offline binary entities: " << path << " (ids=" << hdr.idCount
                          << ", balls=" << hdr.ballCount << ")";
    return extras;
}

#pragma pack(push, 1)
struct EntCacheHdr {
    char          magic[8];
    std::uint32_t version;
    std::uint32_t frameCount;
    std::uint32_t width;
    std::uint32_t height;
    std::uint64_t srcSize;
    std::uint64_t srcMtime;
    float         fps;
    float         courtLength;
    float         courtWidth;
    std::uint32_t trackHashLen;
    std::uint32_t ballCount;
    std::uint32_t idCount;
    std::uint32_t claimOffsetCount;
    std::uint32_t claimCount;
    std::uint32_t footCount;
    std::uint32_t reacqCount;
    std::uint32_t fwdReacqCount;
    std::uint32_t teamOvCount;
    std::uint32_t exclCount;
    std::uint32_t refFootCount;
    std::uint32_t rescanCount;
    std::uint64_t payloadFnv1a;
};
struct EntCacheBall {
    std::int32_t frameIndex;
    float        cx, cy;
    std::int32_t carrierSelectionId;
    std::uint8_t interpolated;
    std::uint8_t source;
    std::uint8_t pad[2];
};
struct EntCacheId {
    std::int32_t trackId;
    std::int32_t firstFrame;
    std::int32_t lastFrame;
    std::int32_t selectionKey;
    std::uint8_t team;
    std::uint8_t jerseyLen;
    char         jersey[14];
};
struct EntCacheClaim {
    std::int32_t  trackId;
    std::uint8_t  team;
    std::uint8_t  pad;
    std::uint16_t code;
};
struct EntCacheFoot {
    std::int32_t frameIndex;
    std::int32_t trackId;
    float        px, py;
    std::uint8_t team;
    std::uint8_t pad[3];
};
struct EntCacheReacq {
    std::int32_t trackId;
    std::int32_t firstFrame;
    std::int32_t lastFrame;
    std::int32_t previousTrack;
    std::int32_t previousFrame;
    std::uint8_t team;
    std::uint8_t pad[3];
};
struct EntCacheFwd {
    std::int32_t trackId;
    std::int32_t lastBeforeFrame;
    std::int32_t nextTrack;
    std::int32_t nextFrame;
    std::uint8_t team;
    std::uint8_t pad[3];
};
struct EntCacheTeamOv {
    std::int32_t trackId;
    std::int32_t firstFrame;
    std::int32_t lastFrame;
    std::uint8_t team;
    std::uint8_t pad[3];
};
struct EntCacheExcl {
    std::int32_t trackId;
    std::int32_t firstFrame;
    std::int32_t lastFrame;
};
struct EntCacheRefFoot {
    std::int32_t frameIndex;
    std::int32_t trackId;
    float        px, py;
};
struct EntCacheRescan {
    std::int32_t frameIndex;
    std::int32_t trackId;
    float        bx, by, bw, bh;
    float        fx, fy;
    std::uint8_t team;
    std::uint8_t pad[3];
};
#pragma pack(pop)

template <typename T>
void appendPod(std::vector<char>& buf, const T& val) {
    const auto* p = reinterpret_cast<const char*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool readPodSpan(const char*& cur, const char* end, std::size_t count, const T*& outPtr) {
    const std::size_t bytes = count * sizeof(T);
    if (static_cast<std::size_t>(end - cur) < bytes) return false;
    outPtr = reinterpret_cast<const T*>(cur);
    cur += bytes;
    return true;
}

bool tryLoadEntitiesCache(const std::filesystem::path& srcPath, const sax::FileFingerprint& fp,
                          const FrameCache& video, const CourtSpec& court, ReplayEntities& out) {
    std::filesystem::path cachePath = srcPath;
    cachePath += ".bvcache";
    sax::MappedReadOnlyFile mf;
    if (!mf.open(cachePath) || mf.size() < sizeof(EntCacheHdr)) return false;

    EntCacheHdr hdr{};
    std::memcpy(&hdr, mf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "BVECAC01", 8) != 0 || hdr.version != 1u) return false;
    if (hdr.srcSize != fp.size || hdr.srcMtime != fp.mtimeTicks) return false;
    if (static_cast<int>(hdr.frameCount) != video.frameCount() ||
        static_cast<int>(hdr.width) != video.width() ||
        static_cast<int>(hdr.height) != video.height() ||
        std::fabs(hdr.fps - video.fps()) > 0.01f ||
        std::fabs(hdr.courtLength - court.length) > 0.001f ||
        std::fabs(hdr.courtWidth - court.width) > 0.001f) {
        return false;
    }
    const char* payload = mf.data() + sizeof(EntCacheHdr);
    const std::size_t payloadLen = mf.size() - sizeof(EntCacheHdr);
    if (sax::fnv1a64(payload, payloadLen) != hdr.payloadFnv1a) return false;

    const char* cur = payload;
    const char* end = payload + payloadLen;
    if (static_cast<std::size_t>(end - cur) < hdr.trackHashLen) return false;

    out = ReplayEntities{};
    out.trackHash.assign(cur, hdr.trackHashLen);
    cur += hdr.trackHashLen;

    const int nFrames = std::max(0, video.frameCount());
    out.balls.resize(static_cast<std::size_t>(nFrames));

    const EntCacheBall* balls = nullptr;
    if (!readPodSpan(cur, end, hdr.ballCount, balls)) return false;
    for (std::uint32_t i = 0; i < hdr.ballCount; ++i) {
        EntCacheBall b{};
        std::memcpy(&b, balls + i, sizeof(b));
        if (b.frameIndex >= 0 && b.frameIndex < nFrames) {
            ReplayBall rb;
            rb.courtM             = {b.cx, b.cy};
            rb.interpolated       = (b.interpolated != 0);
            rb.source             = static_cast<BallSource>(b.source);
            rb.carrierSelectionId = b.carrierSelectionId;
            out.balls[static_cast<std::size_t>(b.frameIndex)] = rb;
        }
    }

    const EntCacheId* ids = nullptr;
    if (!readPodSpan(cur, end, hdr.idCount, ids)) return false;
    for (std::uint32_t i = 0; i < hdr.idCount; ++i) {
        EntCacheId r{};
        std::memcpy(&r, ids + i, sizeof(r));
        ReplayIdentity item;
        item.firstFrame   = r.firstFrame;
        item.lastFrame    = r.lastFrame;
        item.team         = static_cast<Team>(r.team);
        const std::size_t jlen = std::min<std::size_t>(r.jerseyLen, sizeof(r.jersey));
        item.jersey.assign(r.jersey, jlen);
        item.selectionKey = r.selectionKey;
        out.identities.push(r.trackId, std::move(item));
    }

    const std::uint32_t* offsets = nullptr;
    if (!readPodSpan(cur, end, hdr.claimOffsetCount, offsets)) return false;
    if (hdr.claimOffsetCount != 0u &&
        hdr.claimOffsetCount != static_cast<std::uint32_t>(nFrames) + 1u) {
        return false;
    }
    out.frameClaimOffsets.resize(hdr.claimOffsetCount);
    std::uint32_t prevOff = 0u;
    for (std::uint32_t i = 0; i < hdr.claimOffsetCount; ++i) {
        std::uint32_t val = 0u;
        std::memcpy(&val, offsets + i, sizeof(val));
        if (val < prevOff || val > hdr.claimCount) return false;
        out.frameClaimOffsets[i] = val;
        prevOff = val;
    }

    const EntCacheClaim* claims = nullptr;
    if (!readPodSpan(cur, end, hdr.claimCount, claims)) return false;
    out.frameClaims.resize(hdr.claimCount);
    for (std::uint32_t i = 0; i < hdr.claimCount; ++i) {
        EntCacheClaim c{};
        std::memcpy(&c, claims + i, sizeof(c));
        out.frameClaims[i] = FrameJerseyClaim{c.trackId, c.team, c.code};
    }

    const EntCacheFoot* feet = nullptr;
    if (!readPodSpan(cur, end, hdr.footCount, feet)) return false;
    if (hdr.footCount > 0) out.feet.resize(static_cast<std::size_t>(nFrames));
    for (std::uint32_t i = 0; i < hdr.footCount; ++i) {
        EntCacheFoot f{};
        std::memcpy(&f, feet + i, sizeof(f));
        if (f.frameIndex >= 0 && f.frameIndex < nFrames) {
            out.feet[static_cast<std::size_t>(f.frameIndex)].push_back(
                ReplayFoot{f.trackId, {f.px, f.py}, static_cast<Team>(f.team)});
        }
    }

    const EntCacheReacq* reacqs = nullptr;
    if (!readPodSpan(cur, end, hdr.reacqCount, reacqs)) return false;
    for (std::uint32_t i = 0; i < hdr.reacqCount; ++i) {
        EntCacheReacq r{};
        std::memcpy(&r, reacqs + i, sizeof(r));
        out.reacquisitions.push(r.trackId, ReplayReacquisition{
            r.firstFrame, r.lastFrame, r.previousTrack, r.previousFrame, static_cast<Team>(r.team)});
    }

    const EntCacheFwd* fwds = nullptr;
    if (!readPodSpan(cur, end, hdr.fwdReacqCount, fwds)) return false;
    for (std::uint32_t i = 0; i < hdr.fwdReacqCount; ++i) {
        EntCacheFwd r{};
        std::memcpy(&r, fwds + i, sizeof(r));
        out.forwardReacquisitions.push(r.trackId, ReplayForwardLink{
            r.lastBeforeFrame, r.nextTrack, r.nextFrame, static_cast<Team>(r.team)});
    }

    const EntCacheTeamOv* tovs = nullptr;
    if (!readPodSpan(cur, end, hdr.teamOvCount, tovs)) return false;
    for (std::uint32_t i = 0; i < hdr.teamOvCount; ++i) {
        EntCacheTeamOv r{};
        std::memcpy(&r, tovs + i, sizeof(r));
        out.teamOverrides.push(r.trackId, ReplayTeamOverride{
            r.firstFrame, r.lastFrame, static_cast<Team>(r.team)});
    }

    const EntCacheExcl* excls = nullptr;
    if (!readPodSpan(cur, end, hdr.exclCount, excls)) return false;
    for (std::uint32_t i = 0; i < hdr.exclCount; ++i) {
        EntCacheExcl r{};
        std::memcpy(&r, excls + i, sizeof(r));
        out.excluded.push(r.trackId, ReplayExcludedSpan{r.firstFrame, r.lastFrame});
    }

    const EntCacheRefFoot* rfeet = nullptr;
    if (!readPodSpan(cur, end, hdr.refFootCount, rfeet)) return false;
    if (hdr.refFootCount > 0) out.refinedFeet.resize(static_cast<std::size_t>(nFrames));
    for (std::uint32_t i = 0; i < hdr.refFootCount; ++i) {
        EntCacheRefFoot f{};
        std::memcpy(&f, rfeet + i, sizeof(f));
        if (f.frameIndex >= 0 && f.frameIndex < nFrames) {
            out.refinedFeet[static_cast<std::size_t>(f.frameIndex)].emplace_back(
                f.trackId, glm::vec2{f.px, f.py});
        }
    }

    const EntCacheRescan* rescans = nullptr;
    if (!readPodSpan(cur, end, hdr.rescanCount, rescans)) return false;
    if (hdr.rescanCount > 0) out.rescanned.resize(static_cast<std::size_t>(nFrames));
    for (std::uint32_t i = 0; i < hdr.rescanCount; ++i) {
        EntCacheRescan r{};
        std::memcpy(&r, rescans + i, sizeof(r));
        if (r.frameIndex >= 0 && r.frameIndex < nFrames) {
            out.rescanned[static_cast<std::size_t>(r.frameIndex)].push_back(
                ReplayRescannedPlayer{r.trackId, ofRectangle(r.bx, r.by, r.bw, r.bh),
                                      {r.fx, r.fy}, static_cast<Team>(r.team)});
        }
    }

    return cur == end;
}

void trySaveEntitiesCache(const std::filesystem::path& srcPath, const sax::FileFingerprint& fp,
                          const FrameCache& video, const CourtSpec& court, const ReplayEntities& ent) {
    auto checkJerseys = [](const std::vector<ReplayIdentity>& list) {
        for (const auto& item : list) {
            if (item.jersey.size() > 14u) return false;
        }
        return true;
    };
    for (const auto& l : ent.identities.direct) if (!checkJerseys(l)) return;
    for (const auto& kv : ent.identities.overflow) if (!checkJerseys(kv.second)) return;

    std::vector<char> buf;
    buf.reserve(64u * 1024u);
    buf.resize(sizeof(EntCacheHdr), 0);

    EntCacheHdr hdr{};
    std::memcpy(hdr.magic, "BVECAC01", 8);
    hdr.version     = 1u;
    hdr.frameCount  = static_cast<std::uint32_t>(video.frameCount());
    hdr.width       = static_cast<std::uint32_t>(video.width());
    hdr.height      = static_cast<std::uint32_t>(video.height());
    hdr.srcSize     = fp.size;
    hdr.srcMtime    = fp.mtimeTicks;
    hdr.fps         = video.fps();
    hdr.courtLength = court.length;
    hdr.courtWidth  = court.width;
    hdr.trackHashLen = static_cast<std::uint32_t>(ent.trackHash.size());
    buf.insert(buf.end(), ent.trackHash.begin(), ent.trackHash.end());

    for (std::size_t f = 0; f < ent.balls.size(); ++f) {
        if (!ent.balls[f].has_value()) continue;
        const ReplayBall& b = *ent.balls[f];
        EntCacheBall rec{};
        rec.frameIndex         = static_cast<std::int32_t>(f);
        rec.cx                 = b.courtM.x;
        rec.cy                 = b.courtM.y;
        rec.carrierSelectionId = b.carrierSelectionId;
        rec.interpolated       = b.interpolated ? 1u : 0u;
        rec.source             = static_cast<std::uint8_t>(b.source);
        appendPod(buf, rec);
        ++hdr.ballCount;
    }

    auto emitIds = [&](int tid, const std::vector<ReplayIdentity>& list) {
        for (const ReplayIdentity& item : list) {
            EntCacheId rec{};
            rec.trackId      = tid;
            rec.firstFrame   = item.firstFrame;
            rec.lastFrame    = item.lastFrame;
            rec.selectionKey = item.selectionKey;
            rec.team         = static_cast<std::uint8_t>(item.team);
            rec.jerseyLen    = static_cast<std::uint8_t>(item.jersey.size());
            std::memcpy(rec.jersey, item.jersey.data(), item.jersey.size());
            appendPod(buf, rec);
            ++hdr.idCount;
        }
    };
    for (std::size_t tid = 0; tid < ent.identities.direct.size(); ++tid) {
        emitIds(static_cast<int>(tid), ent.identities.direct[tid]);
    }
    for (const auto& kv : ent.identities.overflow) emitIds(kv.first, kv.second);

    hdr.claimOffsetCount = static_cast<std::uint32_t>(ent.frameClaimOffsets.size());
    if (!ent.frameClaimOffsets.empty()) {
        const auto* p = reinterpret_cast<const char*>(ent.frameClaimOffsets.data());
        buf.insert(buf.end(), p, p + ent.frameClaimOffsets.size() * sizeof(std::uint32_t));
    }
    hdr.claimCount = static_cast<std::uint32_t>(ent.frameClaims.size());
    for (const FrameJerseyClaim& c : ent.frameClaims) {
        EntCacheClaim rec{c.trackId, c.team, 0u, c.code};
        appendPod(buf, rec);
    }

    for (std::size_t f = 0; f < ent.feet.size(); ++f) {
        for (const ReplayFoot& ft : ent.feet[f]) {
            EntCacheFoot rec{static_cast<std::int32_t>(f), ft.trackId, ft.imagePx.x, ft.imagePx.y,
                             static_cast<std::uint8_t>(ft.team), {0, 0, 0}};
            appendPod(buf, rec);
            ++hdr.footCount;
        }
    }

    auto emitReacq = [&](int tid, const std::vector<ReplayReacquisition>& list) {
        for (const auto& r : list) {
            EntCacheReacq rec{tid, r.firstFrame, r.lastFrame, r.previousTrack, r.previousFrame,
                              static_cast<std::uint8_t>(r.team), {0, 0, 0}};
            appendPod(buf, rec);
            ++hdr.reacqCount;
        }
    };
    for (std::size_t tid = 0; tid < ent.reacquisitions.direct.size(); ++tid)
        emitReacq(static_cast<int>(tid), ent.reacquisitions.direct[tid]);
    for (const auto& kv : ent.reacquisitions.overflow) emitReacq(kv.first, kv.second);

    auto emitFwd = [&](int tid, const std::vector<ReplayForwardLink>& list) {
        for (const auto& r : list) {
            EntCacheFwd rec{tid, r.lastBeforeFrame, r.nextTrack, r.nextFrame,
                            static_cast<std::uint8_t>(r.team), {0, 0, 0}};
            appendPod(buf, rec);
            ++hdr.fwdReacqCount;
        }
    };
    for (std::size_t tid = 0; tid < ent.forwardReacquisitions.direct.size(); ++tid)
        emitFwd(static_cast<int>(tid), ent.forwardReacquisitions.direct[tid]);
    for (const auto& kv : ent.forwardReacquisitions.overflow) emitFwd(kv.first, kv.second);

    auto emitTeamOv = [&](int tid, const std::vector<ReplayTeamOverride>& list) {
        for (const auto& r : list) {
            EntCacheTeamOv rec{tid, r.firstFrame, r.lastFrame, static_cast<std::uint8_t>(r.team), {0, 0, 0}};
            appendPod(buf, rec);
            ++hdr.teamOvCount;
        }
    };
    for (std::size_t tid = 0; tid < ent.teamOverrides.direct.size(); ++tid)
        emitTeamOv(static_cast<int>(tid), ent.teamOverrides.direct[tid]);
    for (const auto& kv : ent.teamOverrides.overflow) emitTeamOv(kv.first, kv.second);

    auto emitExcl = [&](int tid, const std::vector<ReplayExcludedSpan>& list) {
        for (const auto& r : list) {
            EntCacheExcl rec{tid, r.firstFrame, r.lastFrame};
            appendPod(buf, rec);
            ++hdr.exclCount;
        }
    };
    for (std::size_t tid = 0; tid < ent.excluded.direct.size(); ++tid)
        emitExcl(static_cast<int>(tid), ent.excluded.direct[tid]);
    for (const auto& kv : ent.excluded.overflow) emitExcl(kv.first, kv.second);

    for (std::size_t f = 0; f < ent.refinedFeet.size(); ++f) {
        for (const auto& rf : ent.refinedFeet[f]) {
            EntCacheRefFoot rec{static_cast<std::int32_t>(f), rf.first, rf.second.x, rf.second.y};
            appendPod(buf, rec);
            ++hdr.refFootCount;
        }
    }

    for (std::size_t f = 0; f < ent.rescanned.size(); ++f) {
        for (const ReplayRescannedPlayer& rp : ent.rescanned[f]) {
            EntCacheRescan rec{static_cast<std::int32_t>(f), rp.trackId,
                               rp.box.x, rp.box.y, rp.box.width, rp.box.height,
                               rp.footPx.x, rp.footPx.y, static_cast<std::uint8_t>(rp.team), {0, 0, 0}};
            appendPod(buf, rec);
            ++hdr.rescanCount;
        }
    }

    hdr.payloadFnv1a = sax::fnv1a64(buf.data() + sizeof(EntCacheHdr), buf.size() - sizeof(EntCacheHdr));
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::filesystem::path cachePath = srcPath;
    cachePath += ".bvcache";
    sax::writeFileAtomic(cachePath, buf.data(), buf.size());
}

} // namespace

ReplayEntities loadReplayEntities(const std::string& path, const FrameCache& video, const CourtSpec& court) {
    std::filesystem::path resolved;
    sax::FileFingerprint fp;
    if (!sax::resolveExistingInputFile(path, resolved, &fp) || fp.size == 0) return {};

    const bool cacheable = sax::isCacheableSourcePath(resolved, fp.size);
    if (cacheable) {
        ReplayEntities cached;
        if (tryLoadEntitiesCache(resolved, fp, video, court, cached)) {
            return cached;
        }
    }

    sax::MappedReadOnlyFile mapped;
    if (!mapped.open(resolved)) return {};

    if (mapped.size() >= 8u && std::memcmp(mapped.data(), "BVENT001", 8) == 0) {
        return loadReplayEntitiesBinaryView(mapped.data(), mapped.size(), path, video, court);
    }

    ReplayEntities extras;
    ReplayEntitiesSax sax(video, court, extras);
    if (!sax::parseJson(mapped.view(), sax)) {
        ofLogWarning("Replay") << "ignoring invalid offline replay data: " << sax.error;
        return {};
    }
    if (sax.version != 1 || sax.frames != video.frameCount() || sax.w != video.width() ||
        sax.h != video.height() || std::abs(sax.fps - video.fps()) > 0.01 ||
        !sax.hasTrackHash || !sax.hasBall || !sax.hasIdentities) {
        return {};
    }

    const int nFrames = std::max(0, video.frameCount());
    buildCompressedFrameClaims(extras, nFrames);
    if (cacheable) {
        trySaveEntitiesCache(resolved, fp, video, court, extras);
    }
    ofLogNotice("Replay") << "offline basketball/jerseys: " << path;
    return extras;
}

} // namespace bv
