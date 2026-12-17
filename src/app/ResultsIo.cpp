#include "app/ResultsIo.h"
#include "app/JsonSaxUtil.h"
#include "app/ReplayEntities.h"
#include "core/PathUtil.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace bv {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

float optFloat(float v) { return std::isfinite(v) ? v : 0.f; }

inline bool safeFloat(double v, float& out) {
    if (!std::isfinite(v) || std::abs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

float optDoubleToFloat(double v) {
    float out = 0.f;
    return safeFloat(v, out) ? out : 0.f;
}

std::filesystem::path dataRootPath() {
    try {
        return ofToDataPathFS(std::filesystem::path{}, true);
    } catch (...) {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        return ec ? std::filesystem::path("data") : (cwd / "data");
    }
}

bool resolveResultsOutputPath(const std::string& path, std::filesystem::path& outResolved) {
    outResolved.clear();
    if (path.empty()) return false;
    if (!pathutil::makeFsPath(path, outResolved)) return false;

    std::error_code ec;
    if (!outResolved.is_absolute()) {
        const bool cwdParentExists =
            outResolved.has_parent_path() && std::filesystem::exists(outResolved.parent_path(), ec) && !ec;
        if (!cwdParentExists) {
            outResolved = dataRootPath() / outResolved;
        }
    }
    if (outResolved.has_parent_path()) {
        ec.clear();
        std::filesystem::create_directories(outResolved.parent_path(), ec);
        if (ec) return false;
    }
    return true;
}

bool atomicReplaceFile(const std::filesystem::path& tmpPath, const std::filesystem::path& dstPath) {
#ifdef _WIN32
    const std::wstring tmpW = tmpPath.wstring();
    const std::wstring dstW = dstPath.wstring();
    return ::MoveFileExW(tmpW.c_str(), dstW.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(tmpPath, dstPath, ec);
    return !ec;
#endif
}

std::size_t validUtf8SeqLen(const char* p, const char* end) {
    const auto b0 = static_cast<unsigned char>(*p);
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (end - p >= 2 && (static_cast<unsigned char>(p[1]) & 0xC0u) == 0x80u) return 2;
        return 0;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (end - p < 3) return 0;
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
        if (b0 == 0xE0u && b1 < 0xA0u) return 0;
        if (b0 == 0xEDu && b1 >= 0xA0u) return 0;
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (end - p < 4) return 0;
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        const auto b3 = static_cast<unsigned char>(p[3]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
        if (b0 == 0xF0u && b1 < 0x90u) return 0;
        if (b0 == 0xF4u && b1 >= 0x90u) return 0;
        return 4;
    }
    return 0;
}

class JsonWriter {
public:
    static constexpr std::size_t kFlushChunkBytes = 256u * 1024u;

    JsonWriter(bool pretty, std::ostream& out) : out_(out), pretty_(pretty) {
        buf_.reserve(kFlushChunkBytes + 8192u);
    }

    bool flushIfNeeded() {
        if (buf_.size() < kFlushChunkBytes) return ok_;
        return flush();
    }

    bool flush() {
        if (!ok_) return false;
        if (!buf_.empty()) {
            out_.write(buf_.data(), static_cast<std::streamsize>(buf_.size()));
            buf_.clear();
            if (!out_.good()) ok_ = false;
        }
        return ok_;
    }

    void raw(char c) { buf_.push_back(c); }
    void raw(std::string_view s) { buf_.append(s.data(), s.size()); }

    void nl(int indent) {
        if (!pretty_) return;
        buf_.push_back('\n');
        buf_.append(static_cast<std::size_t>(indent * 2), ' ');
    }

    void sep() {
        if (pretty_) buf_.push_back(' ');
    }

    void intVal(int v) {
        char tmp[24];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        else buf_.push_back('0');
    }

    void boolVal(bool v) {
        raw(v ? std::string_view("true") : std::string_view("false"));
    }

    void floatVal(float v) {
        if (!std::isfinite(v)) { raw("null"); return; }
        if (v == 0.f) v = 0.f;
        char tmp[32];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        else raw("null");
    }

    void doubleVal(double v) {
        if (!std::isfinite(v)) { raw("null"); return; }
        if (v == 0.0) v = 0.0;
        char tmp[40];
        const auto [ptr, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        if (ec == std::errc{}) buf_.append(tmp, static_cast<std::size_t>(ptr - tmp));
        else raw("null");
    }

    void strVal(std::string_view s) {
        buf_.push_back('"');
        const char* p = s.data();
        const char* end = p + s.size();
        while (p != end) {
            const char ch = *p;
            const auto uc = static_cast<unsigned char>(ch);
            if (uc < 0x80u) {
                ++p;
                switch (ch) {
                    case '"':  raw("\\\""); break;
                    case '\\': raw("\\\\"); break;
                    case '\b': raw("\\b"); break;
                    case '\f': raw("\\f"); break;
                    case '\n': raw("\\n"); break;
                    case '\r': raw("\\r"); break;
                    case '\t': raw("\\t"); break;
                    default:
                        if (uc < 0x20u) {
                            static constexpr char kHex[] = "0123456789abcdef";
                            char uesc[6] = {'\\', 'u', '0', '0', kHex[(uc >> 4) & 0xFu], kHex[uc & 0xFu]};
                            buf_.append(uesc, 6);
                        } else {
                            buf_.push_back(ch);
                        }
                        break;
                }
            } else {
                const std::size_t seq = validUtf8SeqLen(p, end);
                if (seq > 0) {
                    buf_.append(p, seq);
                    p += seq;
                } else {
                    // Replace ill-formed byte with UTF-8 U+FFFD so output stays strict RFC 8259 UTF-8.
                    buf_.append("\xEF\xBF\xBD", 3);
                    ++p;
                }
            }
        }
        buf_.push_back('"');
    }

    void keyPrefix(std::string_view k, bool comma, int indent) {
        if (comma) buf_.push_back(',');
        nl(indent);
        strVal(k);
        buf_.push_back(':');
        sep();
    }

private:
    std::ostream& out_;
    std::string buf_;
    bool pretty_ = false;
    bool ok_ = true;
};

void writeMetricsJson(JsonWriter& w, const TeamMetrics& m, int indent) {
    w.raw('{');
    const int in = indent + 1;
    w.keyPrefix("w", false, in);    w.floatVal(m.width);
    w.keyPrefix("d", true, in);     w.floatVal(m.depth);
    w.keyPrefix("a", true, in);     w.floatVal(m.area);
    w.keyPrefix("s", true, in);     w.floatVal(m.spacing);
    w.keyPrefix("c", true, in);     w.floatVal(m.compactness);
    w.keyPrefix("pc", true, in);    w.intVal(m.paintCount);
    w.keyPrefix("tc", true, in);    w.intVal(m.threeCount);
    w.keyPrefix("dist", true, in);  w.floatVal(m.distanceCovered);
    w.keyPrefix("cx", true, in);    w.floatVal(m.centroid.x);
    w.keyPrefix("cy", true, in);    w.floatVal(m.centroid.y);
    w.keyPrefix("n", true, in);     w.intVal(m.validCount);
    w.keyPrefix("ok", true, in);    w.boolVal(m.valid);
    w.keyPrefix("hull", true, in);  w.raw('[');
    for (std::size_t i = 0; i < m.hull.size(); ++i) {
        if (i > 0) w.raw(',');
        w.raw('[');
        w.floatVal(m.hull[i].x);
        w.raw(',');
        w.floatVal(m.hull[i].y);
        w.raw(']');
    }
    w.raw(']');
    w.nl(indent);
    w.raw('}');
}

void writeFrameJson(JsonWriter& w, const FrameResult& r, int indent) {
    w.raw('{');
    const int in = indent + 1;
    w.keyPrefix("i", false, in);     w.intVal(r.frame.frameIndex);
    w.keyPrefix("t", true, in);      w.doubleVal(std::isfinite(r.frame.timeSec) ? r.frame.timeSec : 0.0);
    w.keyPrefix("ok", true, in);     w.boolVal(r.ok);
    w.keyPrefix("nd", true, in);     w.intVal(r.detections);
    w.keyPrefix("on", true, in);     w.intVal(r.onCourt);
    w.keyPrefix("off", true, in);    w.intVal(r.offCourt);
    w.keyPrefix("A", true, in);      w.intVal(r.teamA);
    w.keyPrefix("B", true, in);      w.intVal(r.teamB);
    w.keyPrefix("cal", true, in);
    w.raw('[');
    w.boolVal(r.calib.valid);                             w.raw(',');
    w.boolVal(r.calib.trusted);                           w.raw(',');
    w.floatVal(optFloat(r.calib.score));                  w.raw(',');
    w.floatVal(optFloat(r.calib.visThreshold));           w.raw(',');
    w.floatVal(optFloat(r.calib.kpRmsPx));                w.raw(',');
    w.boolVal(r.calib.lowConfidence);                     w.raw(',');
    w.floatVal(optDoubleToFloat(r.calib.motionShiftPx));  w.raw(',');
    w.intVal(r.calib.heldFrames);
    w.raw(']');
    w.keyPrefix("mode", true, in);   w.strVal(r.calib.mode);
    w.keyPrefix("reason", true, in); w.strVal(r.calib.reason);

    w.keyPrefix("tr", true, in);
    w.raw('[');
    for (std::size_t ti = 0; ti < r.frame.tracks.size(); ++ti) {
        if (ti > 0) w.raw(',');
        const Track& t = r.frame.tracks[ti];
        const int tin = in + 1;
        w.nl(tin);
        w.raw('{');
        const int tk = tin + 1;
        w.keyPrefix("id", false, tk);   w.intVal(t.id);
        w.keyPrefix("team", true, tk);  w.intVal(static_cast<int>(t.team));
        w.keyPrefix("box", true, tk);
        w.raw('['); w.floatVal(t.box.x); w.raw(','); w.floatVal(t.box.y); w.raw(',');
        w.floatVal(t.box.width); w.raw(','); w.floatVal(t.box.height); w.raw(']');
        w.keyPrefix("fp", true, tk);
        w.raw('['); w.floatVal(t.footPx.x); w.raw(','); w.floatVal(t.footPx.y); w.raw(']');
        w.keyPrefix("cm", true, tk);
        if (std::isfinite(t.courtM.x) && std::isfinite(t.courtM.y)) {
            w.raw('['); w.floatVal(t.courtM.x); w.raw(','); w.floatVal(t.courtM.y); w.raw(']');
        } else {
            w.raw("null");
        }
        w.keyPrefix("cf", true, tk);    w.floatVal(t.confidence);
        w.keyPrefix("oc", true, tk);    w.boolVal(t.occluded);
        if (t.positionEstimated) {
            w.keyPrefix("pe", true, tk); w.boolVal(true);
        }
        w.keyPrefix("vi", true, tk);    w.boolVal(t.visible);
        w.keyPrefix("ls", true, tk);    w.floatVal(t.lostSec);
        w.keyPrefix("on", true, tk);    w.boolVal(t.onCourt);
        w.nl(tin);
        w.raw('}');
    }
    if (!r.frame.tracks.empty()) w.nl(in);
    w.raw(']');

    w.keyPrefix("mA", true, in);     writeMetricsJson(w, r.metricsA, in);
    w.keyPrefix("mB", true, in);     writeMetricsJson(w, r.metricsB, in);
    w.nl(indent);
    w.raw('}');
}

// Zero-DOM streaming SAX parser for tracks.json (avoids allocating millions of DOM nodes or string copies).
class TracksSax final : public sax::FastSaxHandler {
public:
    TracksSax(int expectedFrames, std::vector<FrameResult>& outResults, std::vector<char>& outHave)
        : expectedFrames_(expectedFrames), results_(outResults), have_(outHave) {
        trackScratch_.reserve(24);
        hullScratch_.reserve(8);
    }

    bool hasVersion = false;
    int version = 0;
    int width = -1;
    int height = -1;
    int frames = -1;
    bool hasTracksArray = false;
    bool playerOnly = false;
    bool hasTeamA = false;
    bool hasTeamB = false;
    ReplayTeamCodes teams;
    int loaded = 0;
    std::string error;

    bool null() override {
        if (skipDepth_ > 0) return true;
        if (state_ == State::TrackObj && keyId_ == Key::Cm) {
            curTrack_.courtM = {kNaN, kNaN};
            return true;
        }
        rejectNumericArrayToken();
        return true;
    }

    bool boolean(bool val) override {
        if (skipDepth_ > 0) return true;
        switch (state_) {
            case State::Root:
                if (keyId_ == Key::PlayerOnlyDetections) playerOnly = val;
                break;
            case State::FrameObj:
                if (keyId_ == Key::Ok) curFrame_.ok = val;
                break;
            case State::CalArray:
                if (arrIdx_ == 0) tmpCal_.valid = val;
                else if (arrIdx_ == 1) tmpCal_.trusted = val;
                else if (arrIdx_ == 5) tmpCal_.lowConfidence = val;
                else subArrOk_ = false;
                ++arrIdx_;
                break;
            case State::TrackObj:
                switch (keyId_) {
                    case Key::Oc: curTrack_.occluded = val; break;
                    case Key::Pe: curTrack_.positionEstimated = val; break;
                    case Key::Vi: curTrack_.visible = val; break;
                    case Key::On: curTrack_.onCourt = val; break;
                    default: break;
                }
                break;
            case State::MetricsObj:
                if (curMetrics_ && keyId_ == Key::Ok) curMetrics_->valid = val;
                break;
            default:
                rejectNumericArrayToken();
                break;
        }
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
            case State::TeamCodesObj:
                if (keyId_ == Key::A) { teams.a.assign(val.data(), val.size()); hasTeamA = true; }
                else if (keyId_ == Key::B) { teams.b.assign(val.data(), val.size()); hasTeamB = true; }
                break;
            case State::FrameObj:
                if (keyId_ == Key::Mode) curFrame_.calib.mode.assign(val.data(), val.size());
                else if (keyId_ == Key::Reason) curFrame_.calib.reason.assign(val.data(), val.size());
                break;
            default:
                rejectNumericArrayToken();
                break;
        }
        return true;
    }

    bool start_object() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        switch (state_) {
            case State::Initial:
                state_ = State::Root;
                return true;
            case State::Root:
                if (keyId_ == Key::TeamCodes) { state_ = State::TeamCodesObj; return true; }
                skipDepth_ = 1;
                return true;
            case State::TracksArray:
                resetCurFrame();
                trackScratch_.clear();
                state_ = State::FrameObj;
                return true;
            case State::FrameObj:
                if (keyId_ == Key::MA) { curMetrics_ = &curFrame_.metricsA; clearTeamMetrics(*curMetrics_); hullScratch_.clear(); state_ = State::MetricsObj; return true; }
                if (keyId_ == Key::MB) { curMetrics_ = &curFrame_.metricsB; clearTeamMetrics(*curMetrics_); hullScratch_.clear(); state_ = State::MetricsObj; return true; }
                skipDepth_ = 1;
                return true;
            case State::TrArray:
                curTrack_ = Track{};
                curTrack_.id = -1;
                curTrack_.courtM = {kNaN, kNaN};
                curTrack_.visible = true;
                state_ = State::TrackObj;
                return true;
            default:
                rejectNumericArrayToken();
                skipDepth_ = 1;
                return true;
        }
    }

    bool key(std::string_view val) override {
        if (skipDepth_ > 0) return true;
        keyId_ = classifyKey(val);
        return true;
    }

    bool end_object() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        switch (state_) {
            case State::Root:
                state_ = State::Done;
                return true;
            case State::TeamCodesObj:
                state_ = State::Root;
                return true;
            case State::FrameObj: {
                const int idx = curFrame_.frame.frameIndex;
                if (idx >= 0 && idx < expectedFrames_) {
                    const std::size_t u = static_cast<std::size_t>(idx);
                    if (!have_[u]) ++loaded;
                    FrameResult& dst = results_[u];
                    dst.ok         = curFrame_.ok;
                    dst.frame.frameIndex = idx;
                    dst.frame.timeSec    = curFrame_.frame.timeSec;
                    dst.frame.ball.reset();
                    if (!trackScratch_.empty()) {
                        dst.frame.tracks.assign(std::make_move_iterator(trackScratch_.begin()),
                                                std::make_move_iterator(trackScratch_.end()));
                    } else {
                        dst.frame.tracks.clear();
                    }
                    dst.calib      = std::move(curFrame_.calib);
                    dst.detections = curFrame_.detections;
                    dst.onCourt    = curFrame_.onCourt;
                    dst.offCourt   = curFrame_.offCourt;
                    dst.teamA      = curFrame_.teamA;
                    dst.teamB      = curFrame_.teamB;
                    dst.pool       = 0;
                    dst.demoted    = 0;
                    dst.metricsA   = std::move(curFrame_.metricsA);
                    dst.metricsB   = std::move(curFrame_.metricsB);
                    have_[u] = 1;
                }
                state_ = State::TracksArray;
                return true;
            }
            case State::TrackObj:
                trackScratch_.push_back(std::move(curTrack_));
                state_ = State::TrArray;
                return true;
            case State::MetricsObj:
                if (curMetrics_ && !hullScratch_.empty()) {
                    curMetrics_->hull.assign(hullScratch_.begin(), hullScratch_.end());
                }
                curMetrics_ = nullptr;
                state_ = State::FrameObj;
                return true;
            default:
                return true;
        }
    }

    bool start_array() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        switch (state_) {
            case State::Root:
                if (keyId_ == Key::Tracks) { hasTracksArray = true; state_ = State::TracksArray; return true; }
                skipDepth_ = 1;
                return true;
            case State::FrameObj:
                if (keyId_ == Key::Cal) { arrIdx_ = 0; subArrOk_ = true; tmpCal_ = CalibState{}; state_ = State::CalArray; return true; }
                if (keyId_ == Key::Tr) { state_ = State::TrArray; return true; }
                skipDepth_ = 1;
                return true;
            case State::TrackObj:
                if (keyId_ == Key::Box) { arrIdx_ = 0; subArrOk_ = true; boxVals_ = {}; state_ = State::BoxArray; return true; }
                if (keyId_ == Key::Fp) { arrIdx_ = 0; subArrOk_ = true; pairVals_ = {}; state_ = State::FpArray; return true; }
                if (keyId_ == Key::Cm) { arrIdx_ = 0; subArrOk_ = true; pairVals_ = {}; state_ = State::CmArray; return true; }
                skipDepth_ = 1;
                return true;
            case State::MetricsObj:
                if (curMetrics_ && keyId_ == Key::Hull) { state_ = State::HullArray; return true; }
                skipDepth_ = 1;
                return true;
            case State::HullArray:
                arrIdx_ = 0;
                subArrOk_ = true;
                pairVals_ = {};
                state_ = State::HullPtArray;
                return true;
            default:
                rejectNumericArrayToken();
                skipDepth_ = 1;
                return true;
        }
    }

    bool end_array() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        switch (state_) {
            case State::TracksArray:
                state_ = State::Root;
                return true;
            case State::CalArray:
                if (!subArrOk_ || arrIdx_ != 8) {
                    subArrOk_ = false;
                    error = "invalid cal array";
                    ofLogError("ResultsIo") << "Invalid cal array in tracks JSON (count=" << arrIdx_ << ")";
                    return false;
                }
                tmpCal_.mode   = std::move(curFrame_.calib.mode);
                tmpCal_.reason = std::move(curFrame_.calib.reason);
                curFrame_.calib = std::move(tmpCal_);
                state_ = State::FrameObj;
                return true;
            case State::TrArray:
                state_ = State::FrameObj;
                return true;
            case State::BoxArray:
                if (subArrOk_ && arrIdx_ == 4) {
                    curTrack_.box = ofRectangle(boxVals_[0], boxVals_[1], boxVals_[2], boxVals_[3]);
                }
                state_ = State::TrackObj;
                return true;
            case State::FpArray:
                if (subArrOk_ && arrIdx_ == 2) curTrack_.footPx = {pairVals_[0], pairVals_[1]};
                state_ = State::TrackObj;
                return true;
            case State::CmArray:
                if (subArrOk_ && arrIdx_ == 2) curTrack_.courtM = {pairVals_[0], pairVals_[1]};
                else curTrack_.courtM = {kNaN, kNaN};
                state_ = State::TrackObj;
                return true;
            case State::HullArray:
                state_ = State::MetricsObj;
                return true;
            case State::HullPtArray:
                if (curMetrics_ && subArrOk_ && arrIdx_ == 2) {
                    hullScratch_.push_back({pairVals_[0], pairVals_[1]});
                }
                state_ = State::HullArray;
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
        Initial, Root, TeamCodesObj, TracksArray, FrameObj, CalArray,
        TrArray, TrackObj, BoxArray, FpArray, CmArray, MetricsObj, HullArray, HullPtArray, Done
    };

    enum class Key : std::uint8_t {
        Unknown = 0,
        Version, W, H, Frames, PlayerOnlyDetections, TeamCodes, Tracks,
        A, B, I, T, Ok, Nd, On, Off, Cal, Mode, Reason, Tr, MA, MB,
        Id, Team, Box, Fp, Cm, Cf, Oc, Pe, Vi, Ls,
        D, A_Lower, S, C, Pc, Tc, Dist, Cx, Cy, N, Hull
    };

    static Key classifyKey(std::string_view s) {
        switch (s.size()) {
            case 1:
                switch (s[0]) {
                    case 'i': return Key::I;
                    case 't': return Key::T;
                    case 'w': return Key::W;
                    case 'h': return Key::H;
                    case 'd': return Key::D;
                    case 'a': return Key::A_Lower;
                    case 's': return Key::S;
                    case 'c': return Key::C;
                    case 'n': return Key::N;
                    case 'A': return Key::A;
                    case 'B': return Key::B;
                    default: return Key::Unknown;
                }
            case 2:
                if (s[0] == 'i' && s[1] == 'd') return Key::Id;
                if (s[0] == 'f' && s[1] == 'p') return Key::Fp;
                if (s[0] == 'c') {
                    if (s[1] == 'm') return Key::Cm;
                    if (s[1] == 'f') return Key::Cf;
                    if (s[1] == 'x') return Key::Cx;
                    if (s[1] == 'y') return Key::Cy;
                }
                if (s[0] == 'o') {
                    if (s[1] == 'c') return Key::Oc;
                    if (s[1] == 'n') return Key::On;
                    if (s[1] == 'k') return Key::Ok;
                }
                if (s[0] == 'p') {
                    if (s[1] == 'e') return Key::Pe;
                    if (s[1] == 'c') return Key::Pc;
                }
                if (s[0] == 't') {
                    if (s[1] == 'r') return Key::Tr;
                    if (s[1] == 'c') return Key::Tc;
                }
                if (s[0] == 'm') {
                    if (s[1] == 'A') return Key::MA;
                    if (s[1] == 'B') return Key::MB;
                }
                if (s[0] == 'v' && s[1] == 'i') return Key::Vi;
                if (s[0] == 'l' && s[1] == 's') return Key::Ls;
                if (s[0] == 'n' && s[1] == 'd') return Key::Nd;
                return Key::Unknown;
            case 3:
                if (s == "box") return Key::Box;
                if (s == "cal") return Key::Cal;
                if (s == "off") return Key::Off;
                return Key::Unknown;
            case 4:
                if (s == "team") return Key::Team;
                if (s == "mode") return Key::Mode;
                if (s == "dist") return Key::Dist;
                if (s == "hull") return Key::Hull;
                return Key::Unknown;
            case 6:
                if (s == "reason") return Key::Reason;
                if (s == "frames") return Key::Frames;
                if (s == "tracks") return Key::Tracks;
                return Key::Unknown;
            case 7:
                return s == "version" ? Key::Version : Key::Unknown;
            case 9:
                return s == "teamCodes" ? Key::TeamCodes : Key::Unknown;
            case 20:
                return s == "playerOnlyDetections" ? Key::PlayerOnlyDetections : Key::Unknown;
            default:
                return Key::Unknown;
        }
    }

    static void clearTeamMetrics(TeamMetrics& m) {
        m.width           = 0.f;
        m.depth           = 0.f;
        m.area            = 0.f;
        m.spacing         = 0.f;
        m.compactness     = 0.f;
        m.paintCount      = 0;
        m.threeCount      = 0;
        m.distanceCovered = 0.f;
        m.centroid        = {0.f, 0.f};
        m.validCount      = 0;
        m.valid           = false;
        m.hull.clear();
    }

    void resetCurFrame() {
        curFrame_.ok = false;
        curFrame_.frame.frameIndex = -1;
        curFrame_.frame.timeSec = 0.0;
        curFrame_.calib.valid = false;
        curFrame_.calib.trusted = false;
        curFrame_.calib.reason = "init";
        curFrame_.calib.mode.clear();
        curFrame_.calib.score = 0.f;
        curFrame_.calib.kpRmsPx = 0.f;
        curFrame_.calib.visThreshold = 0.f;
        curFrame_.calib.lowConfidence = false;
        curFrame_.calib.motionShiftPx = 0.0;
        curFrame_.calib.heldFrames = 0;
        curFrame_.detections = 0;
        curFrame_.onCourt = 0;
        curFrame_.offCourt = 0;
        curFrame_.teamA = 0;
        curFrame_.teamB = 0;
        clearTeamMetrics(curFrame_.metricsA);
        clearTeamMetrics(curFrame_.metricsB);
    }

    void rejectNumericArrayToken() {
        switch (state_) {
            case State::CalArray:
            case State::BoxArray:
            case State::FpArray:
            case State::CmArray:
            case State::HullPtArray:
                subArrOk_ = false;
                break;
            default:
                break;
        }
    }

    bool assignFloat(double dval, float& dst) {
        if (!safeFloat(dval, dst)) {
            subArrOk_ = false;
            error = "float value out of range";
            ofLogError("ResultsIo") << "Numeric value out of float range in tracks JSON: " << dval;
            return false;
        }
        return true;
    }

    bool handleNumber(double dval, std::int64_t ival) {
        if (skipDepth_ > 0) return true;
        const int clampedInt = sax::clampToInt(ival);
        switch (state_) {
            case State::Root:
                switch (keyId_) {
                    case Key::Version: version = clampedInt; hasVersion = true; break;
                    case Key::W:       width = clampedInt; break;
                    case Key::H:       height = clampedInt; break;
                    case Key::Frames:  frames = clampedInt; break;
                    default: break;
                }
                break;
            case State::FrameObj:
                switch (keyId_) {
                    case Key::I:   curFrame_.frame.frameIndex = clampedInt; break;
                    case Key::T:
                        if (!std::isfinite(dval)) {
                            error = "non-finite frame timestamp";
                            ofLogError("ResultsIo") << "Non-finite frame timestamp in tracks JSON";
                            return false;
                        }
                        curFrame_.frame.timeSec = dval;
                        break;
                    case Key::Nd:  curFrame_.detections = clampedInt; break;
                    case Key::On:  curFrame_.onCourt = clampedInt; break;
                    case Key::Off: curFrame_.offCourt = clampedInt; break;
                    case Key::A:   curFrame_.teamA = clampedInt; break;
                    case Key::B:   curFrame_.teamB = clampedInt; break;
                    default: break;
                }
                break;
            case State::CalArray:
                if (arrIdx_ == 2) { if (!assignFloat(dval, tmpCal_.score)) return false; }
                else if (arrIdx_ == 3) { if (!assignFloat(dval, tmpCal_.visThreshold)) return false; }
                else if (arrIdx_ == 4) { if (!assignFloat(dval, tmpCal_.kpRmsPx)) return false; }
                else if (arrIdx_ == 6) {
                    if (!std::isfinite(dval)) {
                        subArrOk_ = false;
                        error = "non-finite motionShiftPx";
                        ofLogError("ResultsIo") << "Non-finite motionShiftPx in tracks JSON";
                        return false;
                    }
                    tmpCal_.motionShiftPx = dval;
                }
                else if (arrIdx_ == 7) tmpCal_.heldFrames = clampedInt;
                else subArrOk_ = false;
                ++arrIdx_;
                break;
            case State::TrackObj:
                switch (keyId_) {
                    case Key::Id: curTrack_.id = clampedInt; break;
                    case Key::Team: {
                        const int tm = clampedInt;
                        if (tm == static_cast<int>(Team::A) || tm == static_cast<int>(Team::B)) {
                            curTrack_.team = static_cast<Team>(tm);
                        }
                        break;
                    }
                    case Key::Cf: if (!assignFloat(dval, curTrack_.confidence)) return false; break;
                    case Key::Ls: if (!assignFloat(dval, curTrack_.lostSec)) return false; break;
                    default: break;
                }
                break;
            case State::BoxArray:
                if (arrIdx_ < 4) {
                    if (!assignFloat(dval, boxVals_[static_cast<std::size_t>(arrIdx_)])) return false;
                } else {
                    subArrOk_ = false;
                }
                ++arrIdx_;
                break;
            case State::FpArray:
            case State::CmArray:
            case State::HullPtArray:
                if (arrIdx_ < 2) {
                    if (!assignFloat(dval, pairVals_[static_cast<std::size_t>(arrIdx_)])) return false;
                } else {
                    subArrOk_ = false;
                }
                ++arrIdx_;
                break;
            case State::MetricsObj:
                if (!curMetrics_) break;
                switch (keyId_) {
                    case Key::W:       if (!assignFloat(dval, curMetrics_->width)) return false; break;
                    case Key::D:       if (!assignFloat(dval, curMetrics_->depth)) return false; break;
                    case Key::A_Lower: if (!assignFloat(dval, curMetrics_->area)) return false; break;
                    case Key::S:       if (!assignFloat(dval, curMetrics_->spacing)) return false; break;
                    case Key::C:       if (!assignFloat(dval, curMetrics_->compactness)) return false; break;
                    case Key::Pc:      curMetrics_->paintCount = clampedInt; break;
                    case Key::Tc:      curMetrics_->threeCount = clampedInt; break;
                    case Key::Dist:    if (!assignFloat(dval, curMetrics_->distanceCovered)) return false; break;
                    case Key::Cx:      if (!assignFloat(dval, curMetrics_->centroid.x)) return false; break;
                    case Key::Cy:      if (!assignFloat(dval, curMetrics_->centroid.y)) return false; break;
                    case Key::N:       curMetrics_->validCount = clampedInt; break;
                    default: break;
                }
                break;
            default:
                break;
        }
        return true;
    }

    int expectedFrames_ = 0;
    std::vector<FrameResult>& results_;
    std::vector<char>& have_;
    State state_ = State::Initial;
    int skipDepth_ = 0;
    Key keyId_ = Key::Unknown;
    int arrIdx_ = 0;
    bool subArrOk_ = true;
    std::array<float, 4> boxVals_{};
    std::array<float, 2> pairVals_{};
    CalibState tmpCal_{};
    FrameResult curFrame_{};
    Track curTrack_{};
    std::vector<Track> trackScratch_;
    std::vector<glm::vec2> hullScratch_;
    TeamMetrics* curMetrics_ = nullptr;
};

} // namespace

bool saveTracksJson(const std::string& path, int width, int height, float fps, int frameCount,
                    const CourtSpec& spec, const ReplayTeamCodes& teams, bool playerOnlyResults,
                    const std::vector<FrameResult>& results, const std::vector<char>& have,
                    bool pretty) {
    std::filesystem::path dstPath;
    if (!resolveResultsOutputPath(path, dstPath)) {
        ofLogError("Pipeline") << "Failed to save analysis results: " << path;
        return false;
    }

    static std::atomic<std::uint64_t> sTmpSeq{0};
    const std::uint64_t stamp =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::uint64_t seq = sTmpSeq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmpPath = dstPath;
    tmpPath += "." + std::to_string(stamp) + "." + std::to_string(seq) + ".tmp";
    auto cleanupTmp = [&tmpPath]() {
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
    };

    std::ofstream stream(tmpPath, std::ios::binary | std::ios::trunc);
    if (!stream) {
        cleanupTmp();
        ofLogError("Pipeline") << "Failed to save analysis results: " << path;
        return false;
    }

    const std::size_t limit = std::min(have.size(), results.size());
    std::size_t savedCount = 0;

    JsonWriter w(pretty, stream);
    w.raw('{');
    w.keyPrefix("version", false, 1); w.intVal(1);
    w.keyPrefix("w", true, 1);        w.intVal(width);
    w.keyPrefix("h", true, 1);        w.intVal(height);
    w.keyPrefix("fps", true, 1);      w.floatVal(optFloat(fps));
    w.keyPrefix("frames", true, 1);   w.intVal(frameCount);

    w.keyPrefix("spec", true, 1);
    w.raw('{');
    w.keyPrefix("name", false, 2);    w.strVal(spec.name);
    w.keyPrefix("length", true, 2);   w.floatVal(optFloat(spec.length));
    w.keyPrefix("width", true, 2);    w.floatVal(optFloat(spec.width));
    w.nl(1);
    w.raw('}');

    if (!teams.a.empty()) {
        w.keyPrefix("teamCodes", true, 1);
        w.raw('{');
        w.keyPrefix("A", false, 2);   w.strVal(teams.a);
        w.keyPrefix("B", true, 2);    w.strVal(teams.b);
        w.nl(1);
        w.raw('}');
    }
    if (playerOnlyResults) {
        w.keyPrefix("playerOnlyDetections", true, 1);
        w.boolVal(true);
    }

    w.keyPrefix("tracks", true, 1);
    w.raw('[');
    bool firstFrame = true;
    for (std::size_t i = 0; i < limit; ++i) {
        if (!have[i]) continue;
        if (!firstFrame) w.raw(',');
        firstFrame = false;
        ++savedCount;
        w.nl(2);
        writeFrameJson(w, results[i], 2);
        if (!w.flushIfNeeded()) {
            stream.close();
            cleanupTmp();
            ofLogError("Pipeline") << "Failed to write analysis results: " << path;
            return false;
        }
    }
    if (!firstFrame) w.nl(1);
    w.raw(']');
    w.nl(0);
    w.raw('}');
    if (pretty) w.raw('\n');

    if (!w.flush()) {
        stream.close();
        cleanupTmp();
        ofLogError("Pipeline") << "Failed to save analysis results: " << path;
        return false;
    }
    stream.flush();
    stream.close();
    if (stream.fail()) {
        cleanupTmp();
        ofLogError("Pipeline") << "Failed to save analysis results: " << path;
        return false;
    }
    if (!atomicReplaceFile(tmpPath, dstPath)) {
        cleanupTmp();
        ofLogError("Pipeline") << "Failed to atomically replace analysis results: " << path;
        return false;
    }
    {
        std::filesystem::path staleCache = dstPath;
        staleCache += ".bvcache";
        std::error_code rmEc;
        std::filesystem::remove(staleCache, rmEc);
        std::filesystem::path staleReproj = dstPath;
        staleReproj += ".bvreproj";
        rmEc.clear();
        std::filesystem::remove(staleReproj, rmEc);
    }
    ofLogNotice("Pipeline") << "Saved analysis results: " << path << " (" << savedCount << " frames)";
    return true;
}

bool saveTracksJson(const std::string& path, const FrameCache& cache, const CourtSpec& spec,
                    const ReplayTeamCodes& teams, bool playerOnlyResults,
                    const std::vector<FrameResult>& results, const std::vector<char>& have) {
    return saveTracksJson(path, cache.width(), cache.height(), cache.fps(), cache.frameCount(),
                          spec, teams, playerOnlyResults, results, have, false);
}

namespace {

#pragma pack(push, 1)
struct TrkCacheHdr {
    char          magic[8];
    std::uint32_t version;
    std::uint32_t expectedFrames;
    std::uint32_t expectedWidth;
    std::uint32_t expectedHeight;
    std::uint64_t srcSize;
    std::uint64_t srcMtime;
    std::uint32_t loadedFrames;
    std::uint32_t presentCount;
    std::uint32_t totalTracks;
    std::uint32_t totalHullPts;
    std::uint32_t strTableBytes;
    std::uint8_t  playerOnly;
    std::uint8_t  hasTeamCodes;
    std::uint8_t  pad[2];
    char          teamA[16];
    char          teamB[16];
    char          trackHash[24];
    std::uint64_t payloadFnv1a;
};
struct TrkCacheMetrics {
    float         width, depth, area, spacing, compactness;
    std::int32_t  paintCount, threeCount;
    float         distanceCovered;
    float         cx, cy;
    std::int32_t  validCount;
    std::uint32_t hullCount;
    std::uint8_t  valid;
    std::uint8_t  pad[3];
};
struct TrkCacheFrame {
    std::int32_t    frameIndex;
    double          timeSec;
    std::int32_t    detections, onCourt, offCourt, teamA, teamB;
    float           calScore, calKpRmsPx, calVisThr;
    double          calMotionShiftPx;
    std::int32_t    calHeldFrames;
    std::uint8_t    ok;
    std::uint8_t    calFlags; // bit0=valid, bit1=trusted, bit2=lowConfidence
    std::uint16_t   trackCount;
    std::uint32_t   modeOff, modeLen;
    std::uint32_t   reasonOff, reasonLen;
    TrkCacheMetrics mA;
    TrkCacheMetrics mB;
};
struct TrkCacheTrack {
    std::int32_t id;
    float        bx, by, bw, bh;
    float        footX, footY;
    float        courtX, courtY;
    float        confidence;
    float        lostSec;
    std::uint8_t team;
    std::uint8_t flags; // bit0=vis, bit1=onCourt, bit2=occ, bit3=posEst, bit4=repEst, bit5=recFoot
    std::uint8_t pad[2];
};
struct TrkCacheHullPt {
    float x, y;
};
#pragma pack(pop)

static_assert(sizeof(TrkCacheTrack) == 48, "TrkCacheTrack size");

void packMetrics(const TeamMetrics& src, TrkCacheMetrics& dst) {
    dst.width           = src.width;
    dst.depth           = src.depth;
    dst.area            = src.area;
    dst.spacing         = src.spacing;
    dst.compactness     = src.compactness;
    dst.paintCount      = src.paintCount;
    dst.threeCount      = src.threeCount;
    dst.distanceCovered = src.distanceCovered;
    dst.cx              = src.centroid.x;
    dst.cy              = src.centroid.y;
    dst.validCount      = src.validCount;
    dst.hullCount       = static_cast<std::uint32_t>(src.hull.size());
    dst.valid           = src.valid ? 1u : 0u;
    dst.pad[0] = dst.pad[1] = dst.pad[2] = 0;
}

void unpackMetrics(const TrkCacheMetrics& src, const TrkCacheHullPt* hullPts,
                   std::size_t& hullCursor, std::size_t hullTotal, TeamMetrics& dst) {
    dst.width           = src.width;
    dst.depth           = src.depth;
    dst.area            = src.area;
    dst.spacing         = src.spacing;
    dst.compactness     = src.compactness;
    dst.paintCount      = src.paintCount;
    dst.threeCount      = src.threeCount;
    dst.distanceCovered = src.distanceCovered;
    dst.centroid        = {src.cx, src.cy};
    dst.validCount      = src.validCount;
    dst.valid           = (src.valid != 0);
    dst.hull.clear();
    if (src.hullCount > 0 && hullCursor + src.hullCount <= hullTotal) {
        dst.hull.resize(src.hullCount);
        for (std::uint32_t k = 0; k < src.hullCount; ++k) {
            TrkCacheHullPt pt{};
            std::memcpy(&pt, hullPts + hullCursor + k, sizeof(pt));
            dst.hull[k] = {pt.x, pt.y};
        }
        hullCursor += src.hullCount;
    }
}

bool tryLoadTracksCache(const std::filesystem::path& srcPath, const sax::FileFingerprint& fp,
                        int expectedFrames, int expectedWidth, int expectedHeight,
                        bool computeTrackHash, LoadedTracksPayload& out) {
    std::filesystem::path cachePath = srcPath;
    cachePath += ".bvcache";
    sax::MappedReadOnlyFile mf;
    if (!mf.open(cachePath) || mf.size() < sizeof(TrkCacheHdr)) return false;

    TrkCacheHdr hdr{};
    std::memcpy(&hdr, mf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "BVTCAC01", 8) != 0 || hdr.version != 1u) return false;
    if (hdr.srcSize != fp.size || hdr.srcMtime != fp.mtimeTicks) return false;
    if (static_cast<int>(hdr.expectedFrames) != expectedFrames ||
        static_cast<int>(hdr.expectedWidth) != expectedWidth ||
        static_cast<int>(hdr.expectedHeight) != expectedHeight) {
        return false;
    }

    const std::uint64_t framesBytes = static_cast<std::uint64_t>(hdr.presentCount) * sizeof(TrkCacheFrame);
    const std::uint64_t tracksBytes = static_cast<std::uint64_t>(hdr.totalTracks) * sizeof(TrkCacheTrack);
    const std::uint64_t hullsBytes  = static_cast<std::uint64_t>(hdr.totalHullPts) * sizeof(TrkCacheHullPt);
    const std::uint64_t strBytes    = static_cast<std::uint64_t>(hdr.strTableBytes);
    const std::uint64_t totalNeed   = sizeof(TrkCacheHdr) + framesBytes + tracksBytes + hullsBytes + strBytes;
    if (static_cast<std::uint64_t>(mf.size()) != totalNeed) return false;

    const char* payload = mf.data() + sizeof(TrkCacheHdr);
    const std::size_t payloadLen = static_cast<std::size_t>(framesBytes + tracksBytes + hullsBytes + strBytes);
    if (sax::fnv1a64(payload, payloadLen) != hdr.payloadFnv1a) return false;

    const auto* framesPtr = reinterpret_cast<const TrkCacheFrame*>(payload);
    const auto* tracksPtr = reinterpret_cast<const TrkCacheTrack*>(payload + framesBytes);
    const auto* hullsPtr  = reinterpret_cast<const TrkCacheHullPt*>(payload + framesBytes + tracksBytes);
    const char* strTable  = payload + framesBytes + tracksBytes + hullsBytes;

    auto failReset = [&]() -> bool {
        out = LoadedTracksPayload{};
        return false;
    };

    const std::size_t cap = static_cast<std::size_t>(std::max(0, expectedFrames));
    out.results.resize(cap);
    out.have.assign(cap, 0);
    out.playerOnly   = (hdr.playerOnly != 0);
    out.hasTeamCodes = (hdr.hasTeamCodes != 0);
    out.isBinary     = false;
    out.loadedFrames = static_cast<int>(hdr.loadedFrames);

    auto readFixedStr = [](const char* s, std::size_t maxLen) {
        std::size_t n = 0;
        while (n < maxLen && s[n] != '\0') ++n;
        return std::string(s, n);
    };
    if (out.hasTeamCodes) {
        out.teams.a = readFixedStr(hdr.teamA, sizeof(hdr.teamA));
        out.teams.b = readFixedStr(hdr.teamB, sizeof(hdr.teamB));
    }
    if (computeTrackHash) {
        out.trackHash = readFixedStr(hdr.trackHash, sizeof(hdr.trackHash));
        if (out.trackHash.empty()) return failReset();
    }

    std::size_t trackCursor = 0;
    std::size_t hullCursor  = 0;
    for (std::uint32_t i = 0; i < hdr.presentCount; ++i) {
        TrkCacheFrame cf{};
        std::memcpy(&cf, framesPtr + i, sizeof(cf));
        if (cf.frameIndex < 0 || cf.frameIndex >= expectedFrames) return failReset();
        if (static_cast<std::uint64_t>(cf.trackCount) >
            static_cast<std::uint64_t>(hdr.totalTracks) - static_cast<std::uint64_t>(trackCursor)) {
            return failReset();
        }
        if (static_cast<std::uint64_t>(cf.modeOff) + static_cast<std::uint64_t>(cf.modeLen) >
                static_cast<std::uint64_t>(hdr.strTableBytes) ||
            static_cast<std::uint64_t>(cf.reasonOff) + static_cast<std::uint64_t>(cf.reasonLen) >
                static_cast<std::uint64_t>(hdr.strTableBytes)) {
            return failReset();
        }
        if (static_cast<std::uint64_t>(cf.mA.hullCount) + static_cast<std::uint64_t>(cf.mB.hullCount) >
            static_cast<std::uint64_t>(hdr.totalHullPts) - static_cast<std::uint64_t>(hullCursor)) {
            return failReset();
        }
        const std::size_t idx = static_cast<std::size_t>(cf.frameIndex);
        FrameResult& fr = out.results[idx];
        fr.ok                  = (cf.ok != 0);
        fr.frame.frameIndex    = cf.frameIndex;
        fr.frame.timeSec       = cf.timeSec;
        fr.detections          = cf.detections;
        fr.onCourt             = cf.onCourt;
        fr.offCourt            = cf.offCourt;
        fr.teamA               = cf.teamA;
        fr.teamB               = cf.teamB;
        fr.calib.valid         = (cf.calFlags & 1u) != 0;
        fr.calib.trusted       = (cf.calFlags & 2u) != 0;
        fr.calib.lowConfidence = (cf.calFlags & 4u) != 0;
        fr.calib.score         = cf.calScore;
        fr.calib.kpRmsPx       = cf.calKpRmsPx;
        fr.calib.visThreshold  = cf.calVisThr;
        fr.calib.motionShiftPx = cf.calMotionShiftPx;
        fr.calib.heldFrames    = cf.calHeldFrames;
        fr.calib.mode.assign(strTable + cf.modeOff, cf.modeLen);
        fr.calib.reason.assign(strTable + cf.reasonOff, cf.reasonLen);

        fr.frame.tracks.clear();
        fr.frame.tracks.resize(cf.trackCount);
        for (std::uint16_t ti = 0; ti < cf.trackCount; ++ti) {
            TrkCacheTrack ct{};
            std::memcpy(&ct, tracksPtr + trackCursor + ti, sizeof(ct));
            Track& q = fr.frame.tracks[ti];
            q.id                = ct.id;
            q.box               = ofRectangle(ct.bx, ct.by, ct.bw, ct.bh);
            q.footPx            = {ct.footX, ct.footY};
            q.courtM            = {ct.courtX, ct.courtY};
            q.confidence        = ct.confidence;
            q.lostSec           = ct.lostSec;
            q.team              = static_cast<Team>(ct.team);
            q.visible           = (ct.flags & 1u) != 0;
            q.onCourt           = (ct.flags & 2u) != 0;
            q.occluded          = (ct.flags & 4u) != 0;
            q.positionEstimated = (ct.flags & 8u) != 0;
            q.replayEstimated   = (ct.flags & 16u) != 0;
            q.recoveredFoot     = (ct.flags & 32u) != 0;
        }
        trackCursor += cf.trackCount;

        unpackMetrics(cf.mA, hullsPtr, hullCursor, hdr.totalHullPts, fr.metricsA);
        unpackMetrics(cf.mB, hullsPtr, hullCursor, hdr.totalHullPts, fr.metricsB);
        out.have[idx] = 1;
    }
    return true;
}

void trySaveTracksCache(const std::filesystem::path& srcPath, const sax::FileFingerprint& fp,
                        int expectedFrames, int expectedWidth, int expectedHeight,
                        const std::string& fullTrackHash, const LoadedTracksPayload& payload) {
    if (payload.loadedFrames <= 0 || payload.teams.a.size() >= 16u || payload.teams.b.size() >= 16u ||
        fullTrackHash.size() >= 24u) {
        return;
    }

    std::vector<TrkCacheFrame> frames;
    std::vector<TrkCacheTrack> tracks;
    std::vector<TrkCacheHullPt> hulls;
    std::string strTable;
    std::unordered_map<std::string, std::uint32_t> strIntern;
    frames.reserve(static_cast<std::size_t>(payload.loadedFrames));
    tracks.reserve(static_cast<std::size_t>(payload.loadedFrames) * 12u);

    auto intern = [&](const std::string& s, std::uint32_t& off, std::uint32_t& len) {
        len = static_cast<std::uint32_t>(s.size());
        if (s.empty()) { off = 0; return; }
        auto it = strIntern.find(s);
        if (it != strIntern.end()) {
            off = it->second;
            return;
        }
        off = static_cast<std::uint32_t>(strTable.size());
        strTable.append(s);
        strIntern.emplace(s, off);
    };

    const std::size_t limit = std::min(payload.have.size(), payload.results.size());
    for (std::size_t i = 0; i < limit; ++i) {
        if (!payload.have[i]) continue;
        const FrameResult& fr = payload.results[i];
        if (fr.frame.tracks.size() > 65535u) return;

        TrkCacheFrame cf{};
        cf.frameIndex       = fr.frame.frameIndex;
        cf.timeSec          = fr.frame.timeSec;
        cf.detections       = fr.detections;
        cf.onCourt          = fr.onCourt;
        cf.offCourt         = fr.offCourt;
        cf.teamA            = fr.teamA;
        cf.teamB            = fr.teamB;
        cf.calScore         = fr.calib.score;
        cf.calKpRmsPx       = fr.calib.kpRmsPx;
        cf.calVisThr        = fr.calib.visThreshold;
        cf.calMotionShiftPx = fr.calib.motionShiftPx;
        cf.calHeldFrames    = fr.calib.heldFrames;
        cf.ok               = fr.ok ? 1u : 0u;
        cf.calFlags         = (fr.calib.valid ? 1u : 0u) | (fr.calib.trusted ? 2u : 0u) |
                              (fr.calib.lowConfidence ? 4u : 0u);
        cf.trackCount       = static_cast<std::uint16_t>(fr.frame.tracks.size());
        intern(fr.calib.mode, cf.modeOff, cf.modeLen);
        intern(fr.calib.reason, cf.reasonOff, cf.reasonLen);
        packMetrics(fr.metricsA, cf.mA);
        packMetrics(fr.metricsB, cf.mB);
        frames.push_back(cf);

        for (const Track& q : fr.frame.tracks) {
            TrkCacheTrack ct{};
            ct.id         = q.id;
            ct.bx         = q.box.x;
            ct.by         = q.box.y;
            ct.bw         = q.box.width;
            ct.bh         = q.box.height;
            ct.footX      = q.footPx.x;
            ct.footY      = q.footPx.y;
            ct.courtX     = q.courtM.x;
            ct.courtY     = q.courtM.y;
            ct.confidence = q.confidence;
            ct.lostSec    = q.lostSec;
            ct.team       = static_cast<std::uint8_t>(q.team);
            ct.flags      = (q.visible ? 1u : 0u) | (q.onCourt ? 2u : 0u) | (q.occluded ? 4u : 0u) |
                            (q.positionEstimated ? 8u : 0u) | (q.replayEstimated ? 16u : 0u) |
                            (q.recoveredFoot ? 32u : 0u);
            tracks.push_back(ct);
        }
        for (const glm::vec2& p : fr.metricsA.hull) hulls.push_back({p.x, p.y});
        for (const glm::vec2& p : fr.metricsB.hull) hulls.push_back({p.x, p.y});
    }

    const std::size_t framesBytes = frames.size() * sizeof(TrkCacheFrame);
    const std::size_t tracksBytes = tracks.size() * sizeof(TrkCacheTrack);
    const std::size_t hullsBytes  = hulls.size() * sizeof(TrkCacheHullPt);
    const std::size_t strBytes    = strTable.size();
    std::vector<char> buf(sizeof(TrkCacheHdr) + framesBytes + tracksBytes + hullsBytes + strBytes);

    char* dst = buf.data() + sizeof(TrkCacheHdr);
    if (framesBytes > 0) std::memcpy(dst, frames.data(), framesBytes);
    dst += framesBytes;
    if (tracksBytes > 0) std::memcpy(dst, tracks.data(), tracksBytes);
    dst += tracksBytes;
    if (hullsBytes > 0) std::memcpy(dst, hulls.data(), hullsBytes);
    dst += hullsBytes;
    if (strBytes > 0) std::memcpy(dst, strTable.data(), strBytes);

    TrkCacheHdr hdr{};
    std::memcpy(hdr.magic, "BVTCAC01", 8);
    hdr.version        = 1u;
    hdr.expectedFrames = static_cast<std::uint32_t>(expectedFrames);
    hdr.expectedWidth  = static_cast<std::uint32_t>(expectedWidth);
    hdr.expectedHeight = static_cast<std::uint32_t>(expectedHeight);
    hdr.srcSize        = fp.size;
    hdr.srcMtime       = fp.mtimeTicks;
    hdr.loadedFrames   = static_cast<std::uint32_t>(payload.loadedFrames);
    hdr.presentCount   = static_cast<std::uint32_t>(frames.size());
    hdr.totalTracks    = static_cast<std::uint32_t>(tracks.size());
    hdr.totalHullPts   = static_cast<std::uint32_t>(hulls.size());
    hdr.strTableBytes  = static_cast<std::uint32_t>(strBytes);
    hdr.playerOnly     = payload.playerOnly ? 1u : 0u;
    hdr.hasTeamCodes   = payload.hasTeamCodes ? 1u : 0u;
    if (payload.hasTeamCodes) {
        std::memcpy(hdr.teamA, payload.teams.a.data(), payload.teams.a.size());
        std::memcpy(hdr.teamB, payload.teams.b.data(), payload.teams.b.size());
    }
    if (!fullTrackHash.empty()) {
        std::memcpy(hdr.trackHash, fullTrackHash.data(), fullTrackHash.size());
    }
    hdr.payloadFnv1a = sax::fnv1a64(buf.data() + sizeof(TrkCacheHdr),
                                    framesBytes + tracksBytes + hullsBytes + strBytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::filesystem::path cachePath = srcPath;
    cachePath += ".bvcache";
    sax::writeFileAtomic(cachePath, buf.data(), buf.size());
}

bool loadTracksBinaryView(const char* rawData, std::size_t fileSize, const std::string& path,
                          int expectedFrames, int expectedWidth, int expectedHeight,
                          LoadedTracksPayload& out) {
#pragma pack(push, 1)
    struct BinTrkHdr {
        char          magic[8];
        std::uint32_t frameCount;
        std::uint32_t presentFrames;
        std::uint32_t width;
        std::uint32_t height;
        float         fps;
        std::uint8_t  playerOnly;
        std::uint8_t  pad[3];
        char          teamA[8];
        char          teamB[8];
        std::uint32_t totalTracks;
    };
    struct BinFrameHdr {
        std::uint32_t frameIndex;
        float         timeSec;
        std::uint16_t trackCount;
        std::uint16_t detections;
        std::uint8_t  calibFlags; // bit0=valid, bit1=trusted, bit2=cutaway
        std::uint8_t  onCourtCount;
        std::uint16_t heldFrames;
        float         calibScore;
        float         calibKpRmsPx;
        std::uint32_t offCourtCount;
    };
    struct BinTrackRec {
        std::int32_t  id;
        float         bx, by, bw, bh;
        float         footX, footY;
        float         courtX, courtY;
        float         confidence;
        std::uint8_t  team;  // 0=Unknown, 1=A, 2=B
        std::uint8_t  flags; // bit0=visible, bit1=onCourt, bit2=occluded, bit3=positionEstimated, bit4=replayEstimated
        std::uint16_t pad;
    };
#pragma pack(pop)
    static_assert(sizeof(BinTrkHdr) == 52, "BinTrkHdr size");
    static_assert(sizeof(BinFrameHdr) == 28, "BinFrameHdr size");
    static_assert(sizeof(BinTrackRec) == 44, "BinTrackRec size");

    if (fileSize < sizeof(BinTrkHdr)) return false;
    BinTrkHdr hdr{};
    std::memcpy(&hdr, rawData, sizeof(hdr));
    if (static_cast<int>(hdr.frameCount) != expectedFrames ||
        static_cast<int>(hdr.width) != expectedWidth ||
        static_cast<int>(hdr.height) != expectedHeight) {
        ofLogError("Pipeline") << "tracks.bvbin metadata mismatch: " << path;
        return false;
    }

    const std::size_t cap = static_cast<std::size_t>(std::max(0, expectedFrames));
    out.results.assign(cap, FrameResult{});
    out.have.assign(cap, 0);
    out.isBinary   = true;
    out.playerOnly = (hdr.playerOnly != 0);
    out.trackHash  = "BVTRK001";

    auto trimCode = [](const char buf[8]) -> std::string {
        std::size_t len = 0;
        while (len < 8 && buf[len] != '\0') ++len;
        return std::string(buf, len);
    };
    const std::string codeA = trimCode(hdr.teamA);
    const std::string codeB = trimCode(hdr.teamB);
    if (!codeA.empty() && !codeB.empty()) {
        out.teams.a      = codeA;
        out.teams.b      = codeB;
        out.hasTeamCodes = true;
    }

    const char* cur = rawData + sizeof(BinTrkHdr);
    const char* end = rawData + fileSize;
    int loaded = 0;
    for (std::uint32_t fi = 0; fi < hdr.presentFrames; ++fi) {
        if (static_cast<std::size_t>(end - cur) < sizeof(BinFrameHdr)) {
            ofLogError("Pipeline") << "tracks.bvbin truncated frame header at " << fi << ": " << path;
            return false;
        }
        BinFrameHdr fh{};
        std::memcpy(&fh, cur, sizeof(fh));
        cur += sizeof(BinFrameHdr);

        const std::size_t trackBytes = static_cast<std::size_t>(fh.trackCount) * sizeof(BinTrackRec);
        if (static_cast<std::size_t>(end - cur) < trackBytes) {
            ofLogError("Pipeline") << "tracks.bvbin truncated track records at frame " << fh.frameIndex << ": " << path;
            return false;
        }

        if (static_cast<int>(fh.frameIndex) >= 0 && static_cast<int>(fh.frameIndex) < expectedFrames) {
            const std::size_t idx = static_cast<std::size_t>(fh.frameIndex);
            FrameResult& fr       = out.results[idx];
            fr.ok                 = true;
            fr.frame.frameIndex   = static_cast<int>(fh.frameIndex);
            fr.frame.timeSec      = std::isfinite(fh.timeSec) ? static_cast<double>(fh.timeSec) : 0.0;
            fr.detections         = static_cast<int>(fh.detections);
            fr.onCourt            = static_cast<int>(fh.onCourtCount);
            fr.offCourt           = static_cast<int>(fh.offCourtCount);
            fr.calib.valid        = (fh.calibFlags & 1u) != 0;
            fr.calib.trusted      = (fh.calibFlags & 2u) != 0;
            fr.calib.heldFrames   = static_cast<int>(fh.heldFrames);
            fr.calib.score        = std::isfinite(fh.calibScore) ? fh.calibScore : 0.f;
            fr.calib.kpRmsPx      = std::isfinite(fh.calibKpRmsPx) ? fh.calibKpRmsPx : 0.f;
            const bool isCutaway  = (fh.calibFlags & 4u) != 0 || !fr.calib.trusted;
            fr.calib.mode         = isCutaway ? "cutaway" : "reference";
            fr.calib.reason       = isCutaway ? "cutaway" : "floor-reference";

            fr.frame.tracks.clear();
            fr.frame.tracks.resize(fh.trackCount);
            int cntA = 0, cntB = 0;
            for (std::uint16_t ti = 0; ti < fh.trackCount; ++ti) {
                BinTrackRec tr{};
                std::memcpy(&tr, cur + static_cast<std::size_t>(ti) * sizeof(BinTrackRec), sizeof(tr));
                Track& q            = fr.frame.tracks[ti];
                q.id                = tr.id;
                const bool boxOk    = std::isfinite(tr.bx) && std::isfinite(tr.by) &&
                                      std::isfinite(tr.bw) && std::isfinite(tr.bh);
                q.box               = boxOk ? ofRectangle(tr.bx, tr.by, tr.bw, tr.bh) : ofRectangle{};
                q.footPx            = (std::isfinite(tr.footX) && std::isfinite(tr.footY))
                                          ? glm::vec2{tr.footX, tr.footY} : glm::vec2{0.f, 0.f};
                const bool courtOk  = std::isfinite(tr.courtX) && std::isfinite(tr.courtY);
                q.courtM            = courtOk ? glm::vec2{tr.courtX, tr.courtY} : glm::vec2{kNaN, kNaN};
                q.confidence        = std::isfinite(tr.confidence) ? tr.confidence : 0.f;
                q.team              = (tr.team == 1u) ? Team::A : ((tr.team == 2u) ? Team::B : Team::Unknown);
                q.visible           = (tr.flags & 1u) != 0;
                q.onCourt           = courtOk && ((tr.flags & 2u) != 0);
                q.occluded          = (tr.flags & 4u) != 0;
                q.positionEstimated = (tr.flags & 8u) != 0;
                q.replayEstimated   = (tr.flags & 16u) != 0;
                if (q.onCourt) {
                    if (q.team == Team::A) ++cntA;
                    else if (q.team == Team::B) ++cntB;
                }
            }
            fr.teamA = cntA;
            fr.teamB = cntB;
            if (!out.have[idx]) {
                out.have[idx] = 1;
                ++loaded;
            }
        }
        cur += trackBytes;
    }
    out.loadedFrames = loaded;
    return loaded > 0;
}

} // namespace

bool loadTracksJson(const std::string& path, int expectedFrames, int expectedWidth, int expectedHeight,
                    bool computeTrackHash, LoadedTracksPayload& out) {
    out = LoadedTracksPayload{};
    std::filesystem::path resolved;
    sax::FileFingerprint fp;
    if (!sax::resolveExistingInputFile(path, resolved, &fp) || fp.size == 0) return false;

    const bool cacheable = sax::isCacheableSourcePath(resolved, fp.size);
    if (cacheable && tryLoadTracksCache(resolved, fp, expectedFrames, expectedWidth, expectedHeight,
                                        computeTrackHash, out)) {
        return true;
    }

    sax::MappedReadOnlyFile mapped;
    if (!mapped.open(resolved)) return false;

    if (mapped.size() >= 8u && std::memcmp(mapped.data(), "BVTRK001", 8) == 0) {
        return loadTracksBinaryView(mapped.data(), mapped.size(), path, expectedFrames, expectedWidth, expectedHeight, out);
    }

    const std::size_t cap = static_cast<std::size_t>(std::max(0, expectedFrames));
    out.results.resize(cap);
    out.have.assign(cap, 0);
    TracksSax sax(expectedFrames, out.results, out.have);
    if (!sax::parseJson(mapped.view(), sax)) {
        ofLogError("Pipeline") << "Failed to parse results JSON: " << sax.error;
        return false;
    }
    if (!sax.hasVersion || sax.version != 1) {
        ofLogError("Pipeline") << "Results file version mismatch: " << path;
        return false;
    }
    if (sax.frames != expectedFrames || sax.width != expectedWidth || sax.height != expectedHeight) {
        ofLogError("Pipeline") << "Results file does not match frame cache dimensions/count: " << path;
        return false;
    }
    if (!sax.hasTracksArray) return false;

    out.playerOnly   = sax.playerOnly;
    out.hasTeamCodes = sax.hasTeamA && sax.hasTeamB;
    if (out.hasTeamCodes) out.teams = sax.teams;
    out.loadedFrames = sax.loaded;
    std::string fullHash;
    if (computeTrackHash || cacheable) {
        fullHash = replayTrackHashBytes(mapped.data(), mapped.size());
    }
    if (computeTrackHash) {
        out.trackHash = fullHash;
    }
    if (cacheable && out.loadedFrames > 0) {
        trySaveTracksCache(resolved, fp, expectedFrames, expectedWidth, expectedHeight, fullHash, out);
    }
    return true;
}

bool loadTracksAuto(const std::string& path, int expectedFrames, int expectedWidth, int expectedHeight,
                    bool computeTrackHash, LoadedTracksPayload& out) {
    return loadTracksJson(path, expectedFrames, expectedWidth, expectedHeight, computeTrackHash, out);
}

namespace {

#pragma pack(push, 1)
struct ReprojCacheHdr {
    char          magic[8];
    std::uint32_t version;
    std::uint32_t expectedFrames;
    std::uint32_t expectedWidth;
    std::uint32_t expectedHeight;
    std::uint64_t snapshotKey;
    std::uint32_t loadedFrames;
    std::uint32_t presentCount;
    std::uint32_t totalTracks;
    std::uint32_t totalHullPts;
    std::uint32_t spanCount;
    std::uint32_t strTableBytes;
    std::uint8_t  playerOnly;
    std::uint8_t  hasTeamCodes;
    std::uint8_t  replayIdentityValid;
    std::uint8_t  whiteJerseyTeam;
    char          teamA[16];
    char          teamB[16];
    std::uint64_t payloadFnv1a;
};
struct ReprojCacheTrack {
    std::int32_t id;
    std::int32_t replayTrackId;
    float        bx, by, bw, bh;
    float        footX, footY;
    float        courtX, courtY;
    float        confidence;
    float        lostSec;
    std::uint8_t team;
    std::uint8_t flags;
    std::uint8_t jerseyLen;
    char         jersey[13];
};
struct ReprojCacheSpan {
    std::int32_t startFrame;
    std::int32_t endFrame;
    float        confidence;
    std::uint8_t locked;
    std::uint8_t teamAAttacksPositiveX;
    std::uint8_t pad[2];
};
#pragma pack(pop)
static_assert(sizeof(ReprojCacheTrack) == 64, "ReprojCacheTrack size");
static_assert(sizeof(ReprojCacheSpan) == 16, "ReprojCacheSpan size");

} // namespace

bool tryLoadReprojectedCache(const std::string& tracksPath, std::uint64_t snapshotKey,
                             int expectedFrames, int expectedWidth, int expectedHeight,
                             ReprojectedCacheState& out) {
    out = ReprojectedCacheState{};
    if (snapshotKey == 0 || expectedFrames <= 0) return false;
    std::filesystem::path resolved;
    sax::FileFingerprint fp;
    if (!sax::resolveExistingInputFile(tracksPath, resolved, &fp) ||
        !sax::isCacheableSourcePath(resolved, fp.size)) {
        return false;
    }

    std::filesystem::path cachePath = resolved;
    cachePath += ".bvreproj";
    sax::MappedReadOnlyFile mf;
    if (!mf.open(cachePath) || mf.size() < sizeof(ReprojCacheHdr)) return false;

    ReprojCacheHdr hdr{};
    std::memcpy(&hdr, mf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "BVRPRJ01", 8) != 0 || hdr.version != 1u) return false;
    if (hdr.snapshotKey != snapshotKey ||
        static_cast<int>(hdr.expectedFrames) != expectedFrames ||
        static_cast<int>(hdr.expectedWidth) != expectedWidth ||
        static_cast<int>(hdr.expectedHeight) != expectedHeight) {
        return false;
    }

    const std::uint64_t framesBytes = static_cast<std::uint64_t>(hdr.presentCount) * sizeof(TrkCacheFrame);
    const std::uint64_t tracksBytes = static_cast<std::uint64_t>(hdr.totalTracks) * sizeof(ReprojCacheTrack);
    const std::uint64_t hullsBytes  = static_cast<std::uint64_t>(hdr.totalHullPts) * sizeof(TrkCacheHullPt);
    const std::uint64_t spansBytes  = static_cast<std::uint64_t>(hdr.spanCount) * sizeof(ReprojCacheSpan);
    const std::uint64_t strBytes    = static_cast<std::uint64_t>(hdr.strTableBytes);
    const std::uint64_t payloadSize = framesBytes + tracksBytes + hullsBytes + spansBytes + strBytes;
    if (static_cast<std::uint64_t>(mf.size()) != sizeof(ReprojCacheHdr) + payloadSize) return false;

    const char* payload = mf.data() + sizeof(ReprojCacheHdr);
    if (sax::fnv1a64(payload, static_cast<std::size_t>(payloadSize)) != hdr.payloadFnv1a) return false;

    const auto* framesPtr = reinterpret_cast<const TrkCacheFrame*>(payload);
    const auto* tracksPtr = reinterpret_cast<const ReprojCacheTrack*>(payload + framesBytes);
    const auto* hullsPtr  = reinterpret_cast<const TrkCacheHullPt*>(payload + framesBytes + tracksBytes);
    const auto* spansPtr  = reinterpret_cast<const ReprojCacheSpan*>(payload + framesBytes + tracksBytes + hullsBytes);
    const char* strTable  = payload + framesBytes + tracksBytes + hullsBytes + spansBytes;

    auto failReset = [&]() -> bool {
        out = ReprojectedCacheState{};
        return false;
    };

    const std::size_t cap = static_cast<std::size_t>(expectedFrames);
    out.results.resize(cap);
    out.have.assign(cap, 0);
    out.loadedFrames        = static_cast<int>(hdr.loadedFrames);
    out.playerOnly          = (hdr.playerOnly != 0);
    out.hasTeamCodes        = (hdr.hasTeamCodes != 0);
    out.replayIdentityValid = (hdr.replayIdentityValid != 0);
    out.whiteJerseyTeam     = static_cast<Team>(hdr.whiteJerseyTeam);

    auto readFixedStr = [](const char* s, std::size_t maxLen) {
        std::size_t n = 0;
        while (n < maxLen && s[n] != '\0') ++n;
        return std::string(s, n);
    };
    if (out.hasTeamCodes) {
        out.teams.a = readFixedStr(hdr.teamA, sizeof(hdr.teamA));
        out.teams.b = readFixedStr(hdr.teamB, sizeof(hdr.teamB));
    }

    out.directionSpans.resize(hdr.spanCount);
    for (std::uint32_t i = 0; i < hdr.spanCount; ++i) {
        ReprojCacheSpan sp{};
        std::memcpy(&sp, spansPtr + i, sizeof(sp));
        out.directionSpans[i] = DirectionSpan{
            sp.startFrame, sp.endFrame, sp.locked != 0, sp.teamAAttacksPositiveX != 0, sp.confidence};
    }

    std::size_t trackCursor = 0;
    std::size_t hullCursor  = 0;
    for (std::uint32_t i = 0; i < hdr.presentCount; ++i) {
        TrkCacheFrame cf{};
        std::memcpy(&cf, framesPtr + i, sizeof(cf));
        if (cf.frameIndex < 0 || cf.frameIndex >= expectedFrames) return failReset();
        if (static_cast<std::uint64_t>(cf.trackCount) >
            static_cast<std::uint64_t>(hdr.totalTracks) - static_cast<std::uint64_t>(trackCursor)) {
            return failReset();
        }
        if (static_cast<std::uint64_t>(cf.modeOff) + static_cast<std::uint64_t>(cf.modeLen) >
                static_cast<std::uint64_t>(hdr.strTableBytes) ||
            static_cast<std::uint64_t>(cf.reasonOff) + static_cast<std::uint64_t>(cf.reasonLen) >
                static_cast<std::uint64_t>(hdr.strTableBytes)) {
            return failReset();
        }
        if (static_cast<std::uint64_t>(cf.mA.hullCount) + static_cast<std::uint64_t>(cf.mB.hullCount) >
            static_cast<std::uint64_t>(hdr.totalHullPts) - static_cast<std::uint64_t>(hullCursor)) {
            return failReset();
        }

        const std::size_t idx = static_cast<std::size_t>(cf.frameIndex);
        FrameResult& fr       = out.results[idx];
        fr.ok                  = (cf.ok != 0);
        fr.frame.frameIndex    = cf.frameIndex;
        fr.frame.timeSec       = cf.timeSec;
        fr.detections          = cf.detections;
        fr.onCourt             = cf.onCourt;
        fr.offCourt            = cf.offCourt;
        fr.teamA               = cf.teamA;
        fr.teamB               = cf.teamB;
        fr.calib.valid         = (cf.calFlags & 1u) != 0;
        fr.calib.trusted       = (cf.calFlags & 2u) != 0;
        fr.calib.lowConfidence = (cf.calFlags & 4u) != 0;
        fr.calib.score         = cf.calScore;
        fr.calib.kpRmsPx       = cf.calKpRmsPx;
        fr.calib.visThreshold  = cf.calVisThr;
        fr.calib.motionShiftPx = cf.calMotionShiftPx;
        fr.calib.heldFrames    = cf.calHeldFrames;
        fr.calib.mode.assign(strTable + cf.modeOff, cf.modeLen);
        fr.calib.reason.assign(strTable + cf.reasonOff, cf.reasonLen);

        fr.frame.tracks.clear();
        fr.frame.tracks.resize(cf.trackCount);
        for (std::uint16_t ti = 0; ti < cf.trackCount; ++ti) {
            ReprojCacheTrack ct{};
            std::memcpy(&ct, tracksPtr + trackCursor + ti, sizeof(ct));
            Track& q            = fr.frame.tracks[ti];
            q.id                = ct.id;
            q.replayTrackId     = ct.replayTrackId;
            q.box               = ofRectangle(ct.bx, ct.by, ct.bw, ct.bh);
            q.footPx            = {ct.footX, ct.footY};
            q.courtM            = {ct.courtX, ct.courtY};
            q.confidence        = ct.confidence;
            q.lostSec           = ct.lostSec;
            q.team              = static_cast<Team>(ct.team);
            q.visible           = (ct.flags & 1u) != 0;
            q.onCourt           = (ct.flags & 2u) != 0;
            q.occluded          = (ct.flags & 4u) != 0;
            q.positionEstimated = (ct.flags & 8u) != 0;
            q.replayEstimated   = (ct.flags & 16u) != 0;
            q.recoveredFoot     = (ct.flags & 32u) != 0;
            const std::size_t jlen = std::min<std::size_t>(ct.jerseyLen, sizeof(ct.jersey));
            if (jlen > 0) q.jerseyNumber.assign(ct.jersey, jlen);
        }
        trackCursor += cf.trackCount;

        unpackMetrics(cf.mA, hullsPtr, hullCursor, hdr.totalHullPts, fr.metricsA);
        unpackMetrics(cf.mB, hullsPtr, hullCursor, hdr.totalHullPts, fr.metricsB);
        out.have[idx] = 1;
    }
    return true;
}

void trySaveReprojectedCache(const std::string& tracksPath, std::uint64_t snapshotKey,
                             int expectedFrames, int expectedWidth, int expectedHeight,
                             const ReprojectedCacheState& state) {
    if (snapshotKey == 0 || state.loadedFrames <= 0 ||
        state.teams.a.size() >= 16u || state.teams.b.size() >= 16u) {
        return;
    }
    std::filesystem::path resolved;
    sax::FileFingerprint fp;
    if (!sax::resolveExistingInputFile(tracksPath, resolved, &fp) ||
        !sax::isCacheableSourcePath(resolved, fp.size)) {
        return;
    }

    std::vector<TrkCacheFrame>    frames;
    std::vector<ReprojCacheTrack> tracks;
    std::vector<TrkCacheHullPt>   hulls;
    std::vector<ReprojCacheSpan>  spans;
    std::string                   strTable;
    std::unordered_map<std::string, std::uint32_t> strIntern;
    frames.reserve(static_cast<std::size_t>(state.loadedFrames));
    tracks.reserve(static_cast<std::size_t>(state.loadedFrames) * 12u);

    auto intern = [&](const std::string& s, std::uint32_t& off, std::uint32_t& len) {
        len = static_cast<std::uint32_t>(s.size());
        if (s.empty()) { off = 0; return; }
        auto it = strIntern.find(s);
        if (it != strIntern.end()) { off = it->second; return; }
        off = static_cast<std::uint32_t>(strTable.size());
        strTable.append(s);
        strIntern.emplace(s, off);
    };

    const std::size_t limit = std::min(state.have.size(), state.results.size());
    for (std::size_t i = 0; i < limit; ++i) {
        if (!state.have[i]) continue;
        const FrameResult& fr = state.results[i];
        if (fr.frame.tracks.size() > 65535u) return;

        TrkCacheFrame cf{};
        cf.frameIndex       = fr.frame.frameIndex;
        cf.timeSec          = fr.frame.timeSec;
        cf.detections       = fr.detections;
        cf.onCourt          = fr.onCourt;
        cf.offCourt         = fr.offCourt;
        cf.teamA            = fr.teamA;
        cf.teamB            = fr.teamB;
        cf.calScore         = fr.calib.score;
        cf.calKpRmsPx       = fr.calib.kpRmsPx;
        cf.calVisThr        = fr.calib.visThreshold;
        cf.calMotionShiftPx = fr.calib.motionShiftPx;
        cf.calHeldFrames    = fr.calib.heldFrames;
        cf.ok               = fr.ok ? 1u : 0u;
        cf.calFlags         = (fr.calib.valid ? 1u : 0u) | (fr.calib.trusted ? 2u : 0u) |
                              (fr.calib.lowConfidence ? 4u : 0u);
        cf.trackCount       = static_cast<std::uint16_t>(fr.frame.tracks.size());
        intern(fr.calib.mode, cf.modeOff, cf.modeLen);
        intern(fr.calib.reason, cf.reasonOff, cf.reasonLen);
        packMetrics(fr.metricsA, cf.mA);
        packMetrics(fr.metricsB, cf.mB);
        frames.push_back(cf);

        for (const Track& q : fr.frame.tracks) {
            if (q.jerseyNumber.size() > sizeof(ReprojCacheTrack::jersey)) return;
            ReprojCacheTrack ct{};
            ct.id            = q.id;
            ct.replayTrackId = q.replayTrackId;
            ct.bx            = q.box.x;
            ct.by            = q.box.y;
            ct.bw            = q.box.width;
            ct.bh            = q.box.height;
            ct.footX         = q.footPx.x;
            ct.footY         = q.footPx.y;
            ct.courtX        = q.courtM.x;
            ct.courtY        = q.courtM.y;
            ct.confidence    = q.confidence;
            ct.lostSec       = q.lostSec;
            ct.team          = static_cast<std::uint8_t>(q.team);
            ct.flags         = (q.visible ? 1u : 0u) | (q.onCourt ? 2u : 0u) | (q.occluded ? 4u : 0u) |
                               (q.positionEstimated ? 8u : 0u) | (q.replayEstimated ? 16u : 0u) |
                               (q.recoveredFoot ? 32u : 0u);
            ct.jerseyLen     = static_cast<std::uint8_t>(q.jerseyNumber.size());
            if (!q.jerseyNumber.empty()) {
                std::memcpy(ct.jersey, q.jerseyNumber.data(), q.jerseyNumber.size());
            }
            tracks.push_back(ct);
        }
        for (const glm::vec2& p : fr.metricsA.hull) hulls.push_back({p.x, p.y});
        for (const glm::vec2& p : fr.metricsB.hull) hulls.push_back({p.x, p.y});
    }

    spans.reserve(state.directionSpans.size());
    for (const DirectionSpan& ds : state.directionSpans) {
        spans.push_back({ds.startFrame, ds.endFrame, ds.confidence,
                         ds.locked ? 1u : 0u, ds.teamAAttacksPositiveX ? 1u : 0u, {0, 0}});
    }

    const std::size_t framesBytes = frames.size() * sizeof(TrkCacheFrame);
    const std::size_t tracksBytes = tracks.size() * sizeof(ReprojCacheTrack);
    const std::size_t hullsBytes  = hulls.size() * sizeof(TrkCacheHullPt);
    const std::size_t spansBytes  = spans.size() * sizeof(ReprojCacheSpan);
    const std::size_t strBytes    = strTable.size();
    const std::size_t payloadSize = framesBytes + tracksBytes + hullsBytes + spansBytes + strBytes;
    std::vector<char> buf(sizeof(ReprojCacheHdr) + payloadSize);

    char* dst = buf.data() + sizeof(ReprojCacheHdr);
    if (framesBytes > 0) std::memcpy(dst, frames.data(), framesBytes);
    dst += framesBytes;
    if (tracksBytes > 0) std::memcpy(dst, tracks.data(), tracksBytes);
    dst += tracksBytes;
    if (hullsBytes > 0) std::memcpy(dst, hulls.data(), hullsBytes);
    dst += hullsBytes;
    if (spansBytes > 0) std::memcpy(dst, spans.data(), spansBytes);
    dst += spansBytes;
    if (strBytes > 0) std::memcpy(dst, strTable.data(), strBytes);

    ReprojCacheHdr hdr{};
    std::memcpy(hdr.magic, "BVRPRJ01", 8);
    hdr.version             = 1u;
    hdr.expectedFrames      = static_cast<std::uint32_t>(expectedFrames);
    hdr.expectedWidth       = static_cast<std::uint32_t>(expectedWidth);
    hdr.expectedHeight      = static_cast<std::uint32_t>(expectedHeight);
    hdr.snapshotKey         = snapshotKey;
    hdr.loadedFrames        = static_cast<std::uint32_t>(state.loadedFrames);
    hdr.presentCount        = static_cast<std::uint32_t>(frames.size());
    hdr.totalTracks         = static_cast<std::uint32_t>(tracks.size());
    hdr.totalHullPts        = static_cast<std::uint32_t>(hulls.size());
    hdr.spanCount           = static_cast<std::uint32_t>(spans.size());
    hdr.strTableBytes       = static_cast<std::uint32_t>(strBytes);
    hdr.playerOnly          = state.playerOnly ? 1u : 0u;
    hdr.hasTeamCodes        = state.hasTeamCodes ? 1u : 0u;
    hdr.replayIdentityValid = state.replayIdentityValid ? 1u : 0u;
    hdr.whiteJerseyTeam     = static_cast<std::uint8_t>(state.whiteJerseyTeam);
    if (state.hasTeamCodes) {
        std::memcpy(hdr.teamA, state.teams.a.data(), state.teams.a.size());
        std::memcpy(hdr.teamB, state.teams.b.data(), state.teams.b.size());
    }
    hdr.payloadFnv1a = sax::fnv1a64(buf.data() + sizeof(ReprojCacheHdr), payloadSize);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::filesystem::path cachePath = resolved;
    cachePath += ".bvreproj";
    sax::writeFileAtomic(cachePath, buf.data(), buf.size());
}

} // namespace bv
