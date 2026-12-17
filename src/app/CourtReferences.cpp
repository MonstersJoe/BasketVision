#include "app/CourtReferences.h"
#include "app/JsonSaxUtil.h"

#include "ofLog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>

namespace bv {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

bool invert3x3Double(const double m[9], double inv[9]) {
    const double c00 =  (m[4] * m[8] - m[5] * m[7]);
    const double c01 = -(m[3] * m[8] - m[5] * m[6]);
    const double c02 =  (m[3] * m[7] - m[4] * m[6]);
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (!std::isfinite(det) || std::fabs(det) < 1e-12) return false;
    const double invDet = 1.0 / det;
    inv[0] = c00 * invDet;
    inv[1] = -(m[1] * m[8] - m[2] * m[7]) * invDet;
    inv[2] =  (m[1] * m[5] - m[2] * m[4]) * invDet;
    inv[3] = c01 * invDet;
    inv[4] =  (m[0] * m[8] - m[2] * m[6]) * invDet;
    inv[5] = -(m[0] * m[5] - m[2] * m[3]) * invDet;
    inv[6] = c02 * invDet;
    inv[7] = -(m[0] * m[7] - m[1] * m[6]) * invDet;
    inv[8] =  (m[0] * m[4] - m[1] * m[3]) * invDet;
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(inv[i])) return false;
    }
    return true;
}

glm::vec2 projectH(const double h[9], const glm::vec2& p) {
    const double w = h[6] * p.x + h[7] * p.y + h[8];
    if (!std::isfinite(w) || w <= 1e-12) return {kNaN, kNaN};
    const double x = (h[0] * p.x + h[1] * p.y + h[2]) / w;
    const double y = (h[3] * p.x + h[4] * p.y + h[5]) / w;
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    if (!std::isfinite(fx) || !std::isfinite(fy)) return {kNaN, kNaN};
    return {fx, fy};
}

bool insideCourtLocal(const CourtSpec& s, const glm::vec2& m, float margin) {
    if (!std::isfinite(m.x) || !std::isfinite(m.y)) return false;
    return m.x >= -margin && m.x <= s.length + margin &&
           m.y >= -margin && m.y <= s.width + margin;
}

glm::vec2 clampToCourtLocal(const CourtSpec& s, const glm::vec2& m) {
    return {std::clamp(m.x, 0.f, s.length), std::clamp(m.y, 0.f, s.width)};
}

// Zero-DOM streaming SAX parser for wasdal_midcourt.json court reference files.
class CourtRefSax final : public sax::FastSaxHandler {
public:
    struct ProjRow {
        int index = -1;
        float rms = -1.f;
        double h[9]{};
    };

    int version = 0;
    int width = 0;
    int height = 0;
    int frameCount = 0;
    double fps = 0.0;
    double courtLength = 0.0;
    double courtWidth = 0.0;
    bool hasSidelineShots = false;
    std::vector<ProjRow> projections;
    std::vector<std::pair<int, int>> sidelineShots;
    std::string error;

    bool null() override { if (skipDepth_ == 0) rejectRowToken(); return true; }
    bool boolean(bool) override { if (skipDepth_ == 0) rejectRowToken(); return true; }
    bool string_val(std::string_view) override { if (skipDepth_ == 0) rejectRowToken(); return true; }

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

    bool start_object() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        if (state_ == State::Initial) { state_ = State::Root; return true; }
        rejectRowToken();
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
                if (rootKey_ == RootKey::Projections) { projections.reserve(4096); state_ = State::ProjArray; return true; }
                if (rootKey_ == RootKey::SidelineShots) { hasSidelineShots = true; state_ = State::ShotArray; return true; }
                skipDepth_ = 1;
                return true;
            case State::ProjArray:
                arrIdx_ = 0;
                rowOk_ = true;
                curProj_ = ProjRow{};
                state_ = State::ProjRow;
                return true;
            case State::ShotArray:
                arrIdx_ = 0;
                rowOk_ = true;
                shotVals_ = {-1, -1};
                state_ = State::ShotRow;
                return true;
            default:
                rejectRowToken();
                skipDepth_ = 1;
                return true;
        }
    }

    bool end_array() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        switch (state_) {
            case State::ProjArray: state_ = State::Root; return true;
            case State::ShotArray: state_ = State::Root; return true;
            case State::ProjRow:
                if (rowOk_ && arrIdx_ == 11) projections.push_back(curProj_);
                state_ = State::ProjArray;
                return true;
            case State::ShotRow:
                if (rowOk_ && arrIdx_ == 2) sidelineShots.emplace_back(shotVals_[0], shotVals_[1]);
                state_ = State::ShotArray;
                return true;
            default:
                return true;
        }
    }

    void parse_error(std::size_t pos, const char* msg) override {
        error = std::string(msg ? msg : "parse error") + " at byte " + std::to_string(pos);
    }

private:
    enum class State { Initial, Root, ProjArray, ProjRow, ShotArray, ShotRow, Done };
    enum class RootKey : std::uint8_t {
        Unknown = 0, Version, Width, Height, FrameCount, Fps, CourtLength, CourtWidth, Projections, SidelineShots
    };

    static RootKey classifyRootKey(std::string_view s) {
        if (s == "projections") return RootKey::Projections;
        if (s == "sidelineShots") return RootKey::SidelineShots;
        if (s == "version") return RootKey::Version;
        if (s == "width") return RootKey::Width;
        if (s == "height") return RootKey::Height;
        if (s == "frameCount") return RootKey::FrameCount;
        if (s == "fps") return RootKey::Fps;
        if (s == "courtLength") return RootKey::CourtLength;
        if (s == "courtWidth") return RootKey::CourtWidth;
        return RootKey::Unknown;
    }

    void rejectRowToken() {
        if (state_ == State::ProjRow || state_ == State::ShotRow) rowOk_ = false;
    }

    bool handleNumber(double dval, std::int64_t ival) {
        if (skipDepth_ > 0) return true;
        const int clampedInt = sax::clampToInt(ival);
        switch (state_) {
            case State::Root:
                switch (rootKey_) {
                    case RootKey::Version:     version = clampedInt; break;
                    case RootKey::Width:       width = clampedInt; break;
                    case RootKey::Height:      height = clampedInt; break;
                    case RootKey::FrameCount:  frameCount = clampedInt; break;
                    case RootKey::Fps:         fps = dval; break;
                    case RootKey::CourtLength: courtLength = dval; break;
                    case RootKey::CourtWidth:  courtWidth = dval; break;
                    default: break;
                }
                break;
            case State::ProjRow:
                if (arrIdx_ == 0) curProj_.index = clampedInt;
                else if (arrIdx_ == 1) curProj_.rms = static_cast<float>(dval);
                else if (arrIdx_ >= 2 && arrIdx_ < 11) curProj_.h[arrIdx_ - 2] = dval;
                else rowOk_ = false;
                ++arrIdx_;
                break;
            case State::ShotRow:
                if (arrIdx_ < 2) shotVals_[static_cast<std::size_t>(arrIdx_)] = clampedInt;
                else rowOk_ = false;
                ++arrIdx_;
                break;
            default:
                break;
        }
        return true;
    }

    State state_ = State::Initial;
    int skipDepth_ = 0;
    RootKey rootKey_ = RootKey::Unknown;
    int arrIdx_ = 0;
    bool rowOk_ = true;
    ProjRow curProj_{};
    std::array<int, 2> shotVals_{-1, -1};
};

} // namespace

bool CourtReference::setCourtToImage(const double h[9]) {
    for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(h[i])) return false;
    }
    double norm[9];
    std::copy_n(h, 9, norm);
    double wRef = norm[6] * 14.0 + norm[7] * 7.5 + norm[8];
    if (!std::isfinite(wRef) || std::fabs(wRef) <= 1e-12) {
        wRef = norm[8];
    }
    if (std::isfinite(wRef) && wRef < 0.0) {
        for (int i = 0; i < 9; ++i) norm[i] = -norm[i];
    }
    double inv[9]{};
    if (!invert3x3Double(norm, inv)) return false;
    std::copy_n(norm, 9, c2i);
    std::copy_n(inv, 9, i2c);
    calibrated = 1;
    return true;
}

glm::vec2 CourtReference::imageToCourt(const glm::vec2& px) const {
    if (!calibrated) return {kNaN, kNaN};
    return projectH(i2c, px);
}

glm::vec2 CourtReference::courtToImage(const glm::vec2& m) const {
    if (!calibrated) return {kNaN, kNaN};
    return projectH(c2i, m);
}

bool CourtReference::applyTo(CourtModel& dst) const {
    if (!calibrated) return false;
    return dst.setCourtToImage(c2i);
}

CalibState CourtReference::toCalibState() const {
    CalibState st;
    st.valid      = (valid != 0);
    st.trusted    = (trusted != 0);
    st.kpRmsPx    = kpRmsPx;
    st.heldFrames = heldFrames;
    st.mode       = (modeCode == 1) ? "cutaway" : "reference";
    switch (reasonCode) {
        case 1:  st.reason = "floor-reference"; break;
        case 2:  st.reason = "midcourt-reference"; break;
        case 3:  st.reason = "cutaway"; break;
        default: st.reason = st.trusted ? "ok" : "cutaway"; break;
    }
    return st;
}

bool checkCalibH(const double h[9], int fw, int fh, const CourtSpec& spec, std::string& why) {
    const double cx[4] = {0.0, static_cast<double>(spec.length), static_cast<double>(spec.length), 0.0};
    const double cy[4] = {0.0, 0.0, static_cast<double>(spec.width), static_cast<double>(spec.width)};
    float x0 = std::numeric_limits<float>::max();
    float x1 = std::numeric_limits<float>::lowest();
    float y0 = std::numeric_limits<float>::max();
    float y1 = std::numeric_limits<float>::lowest();
    for (int k = 0; k < 4; ++k) {
        const double w = h[6] * cx[k] + h[7] * cy[k] + h[8];
        if (!std::isfinite(w) || std::fabs(w) < 1e-12) { why = "nan"; return false; }
        const float px = static_cast<float>((h[0] * cx[k] + h[1] * cy[k] + h[2]) / w);
        const float py = static_cast<float>((h[3] * cx[k] + h[4] * cy[k] + h[5]) / w);
        if (!std::isfinite(px) || !std::isfinite(py)) { why = "nan"; return false; }
        x0 = std::min(x0, px); x1 = std::max(x1, px);
        y0 = std::min(y0, py); y1 = std::max(y1, py);
    }
    const float ox0 = std::max(0.f, x0), oy0 = std::max(0.f, y0);
    const float ox1 = std::min(static_cast<float>(fw), x1);
    const float oy1 = std::min(static_cast<float>(fh), y1);
    if (ox1 <= ox0 || oy1 <= oy0) { why = "court-offscreen"; return false; }
    const float overlap = (ox1 - ox0) * (oy1 - oy0);
    if (overlap < 0.05f * static_cast<float>(fw) * static_cast<float>(fh)) {
        why = "tiny-overlap"; return false;
    }
    const float w = x1 - x0, hSpan = y1 - y0;
    if (w < 0.15f * fw || hSpan < 0.10f * fh) { why = "degenerate-scale"; return false; }
    if (w > 8.f * fw || hSpan > 8.f * fh) { why = "runaway-scale"; return false; }
    why = "ok";
    return true;
}

bool checkCalib(const cv::Mat& courtToImage, int fw, int fh, const CourtSpec& spec, std::string& why) {
    if (courtToImage.empty() || courtToImage.rows != 3 || courtToImage.cols != 3) {
        why = "no-matrix";
        return false;
    }
    double h[9];
    if (courtToImage.type() == CV_64F && courtToImage.isContinuous()) {
        std::copy_n(courtToImage.ptr<double>(0), 9, h);
    } else {
        cv::Mat H64;
        courtToImage.convertTo(H64, CV_64F);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) h[r * 3 + c] = H64.at<double>(r, c);
        }
    }
    return checkCalibH(h, fw, fh, spec, why);
}

namespace {

#pragma pack(push, 1)
struct CourtRefCacheHdr {
    char          magic[8];
    std::uint32_t version;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t frameCount;
    std::uint64_t srcSize;
    std::uint64_t srcMtime;
    float         fps;
    float         courtLength;
    float         courtWidth;
    std::uint32_t slotCount;
    std::uint32_t calibCount;
    std::uint32_t entryCount;
    std::uint64_t payloadFnv1a;
};
struct CourtRefCacheRec {
    double       c2i[9];
    double       i2c[9];
    float        kpRmsPx;
    std::int32_t heldFrames;
    std::uint8_t valid;
    std::uint8_t trusted;
    std::uint8_t calibrated;
    std::uint8_t modeCode;
    std::uint8_t reasonCode;
    std::uint8_t pad[3];
};
#pragma pack(pop)
static_assert(sizeof(CourtRefCacheHdr) == 72, "CourtRefCacheHdr size");
static_assert(sizeof(CourtRefCacheRec) == 160, "CourtRefCacheRec size");

bool tryLoadCourtRefCache(const std::filesystem::path& srcPath, const sax::FileFingerprint& fp,
                          const FrameCache& cache, const CourtSpec& spec,
                          CourtReferenceTable& out) {
    std::filesystem::path cachePath = srcPath;
    cachePath += ".bvcache";
    sax::MappedReadOnlyFile mf;
    if (!mf.open(cachePath) || mf.size() < sizeof(CourtRefCacheHdr)) return false;

    CourtRefCacheHdr hdr{};
    std::memcpy(&hdr, mf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "BVCCAC01", 8) != 0 || hdr.version != 1u) return false;
    if (hdr.srcSize != fp.size || hdr.srcMtime != fp.mtimeTicks) return false;
    if (static_cast<int>(hdr.width) != cache.width() ||
        static_cast<int>(hdr.height) != cache.height() ||
        static_cast<int>(hdr.frameCount) != cache.frameCount() ||
        std::fabs(hdr.fps - cache.fps()) > 0.001f ||
        std::fabs(hdr.courtLength - spec.length) > 0.001f ||
        std::fabs(hdr.courtWidth - spec.width) > 0.001f) {
        return false;
    }
    const std::uint64_t slotBytes  = static_cast<std::uint64_t>(hdr.slotCount) * sizeof(std::int32_t);
    const std::uint64_t calibBytes = static_cast<std::uint64_t>(hdr.calibCount) * sizeof(CourtRefCacheRec);
    if (hdr.slotCount != static_cast<std::uint32_t>(cache.frameCount()) ||
        static_cast<std::uint64_t>(mf.size()) != sizeof(CourtRefCacheHdr) + slotBytes + calibBytes) {
        return false;
    }
    const char* payload = mf.data() + sizeof(CourtRefCacheHdr);
    const std::size_t payloadLen = static_cast<std::size_t>(slotBytes + calibBytes);
    if (sax::fnv1a64(payload, payloadLen) != hdr.payloadFnv1a) return false;

    const auto* rawSlots = reinterpret_cast<const std::int32_t*>(payload);
    for (std::uint32_t i = 0; i < hdr.slotCount; ++i) {
        std::int32_t s = CourtReferenceTable::kAbsentSlot;
        std::memcpy(&s, rawSlots + i, sizeof(s));
        if (s != CourtReferenceTable::kAbsentSlot && s != CourtReferenceTable::kCutawaySlot &&
            (s < 0 || static_cast<std::uint32_t>(s) >= hdr.calibCount)) {
            return false;
        }
    }

    out.clear();
    out.slotOfFrame.resize(hdr.slotCount);
    if (slotBytes > 0) std::memcpy(out.slotOfFrame.data(), payload, static_cast<std::size_t>(slotBytes));
    out.calibrated.resize(hdr.calibCount);
    const auto* recs = reinterpret_cast<const CourtRefCacheRec*>(payload + slotBytes);
    for (std::uint32_t i = 0; i < hdr.calibCount; ++i) {
        const CourtRefCacheRec& r = recs[i];
        CourtReference& dst = out.calibrated[i];
        std::copy_n(r.c2i, 9, dst.c2i);
        std::copy_n(r.i2c, 9, dst.i2c);
        dst.kpRmsPx    = r.kpRmsPx;
        dst.heldFrames = r.heldFrames;
        dst.valid      = r.valid;
        dst.trusted    = r.trusted;
        dst.calibrated = r.calibrated;
        dst.modeCode   = r.modeCode;
        dst.reasonCode = r.reasonCode;
    }
    out.count = static_cast<std::size_t>(hdr.entryCount);
    return true;
}

void trySaveCourtRefCache(const std::filesystem::path& srcPath, const sax::FileFingerprint& fp,
                          const FrameCache& cache, const CourtSpec& spec,
                          const CourtReferenceTable& refs) {
    if (refs.empty()) return;
    const std::size_t slotBytes  = refs.slotOfFrame.size() * sizeof(std::int32_t);
    const std::size_t calibBytes = refs.calibrated.size() * sizeof(CourtRefCacheRec);
    std::vector<char> buf(sizeof(CourtRefCacheHdr) + slotBytes + calibBytes);

    char* payload = buf.data() + sizeof(CourtRefCacheHdr);
    if (slotBytes > 0) std::memcpy(payload, refs.slotOfFrame.data(), slotBytes);
    auto* recs = reinterpret_cast<CourtRefCacheRec*>(payload + slotBytes);
    for (std::size_t i = 0; i < refs.calibrated.size(); ++i) {
        const CourtReference& src = refs.calibrated[i];
        CourtRefCacheRec& dst = recs[i];
        std::copy_n(src.c2i, 9, dst.c2i);
        std::copy_n(src.i2c, 9, dst.i2c);
        dst.kpRmsPx    = src.kpRmsPx;
        dst.heldFrames = src.heldFrames;
        dst.valid      = src.valid;
        dst.trusted    = src.trusted;
        dst.calibrated = src.calibrated;
        dst.modeCode   = src.modeCode;
        dst.reasonCode = src.reasonCode;
        dst.pad[0] = dst.pad[1] = dst.pad[2] = 0;
    }

    CourtRefCacheHdr hdr{};
    std::memcpy(hdr.magic, "BVCCAC01", 8);
    hdr.version      = 1u;
    hdr.width        = static_cast<std::uint32_t>(cache.width());
    hdr.height       = static_cast<std::uint32_t>(cache.height());
    hdr.frameCount   = static_cast<std::uint32_t>(cache.frameCount());
    hdr.srcSize      = fp.size;
    hdr.srcMtime     = fp.mtimeTicks;
    hdr.fps          = cache.fps();
    hdr.courtLength  = spec.length;
    hdr.courtWidth   = spec.width;
    hdr.slotCount    = static_cast<std::uint32_t>(refs.slotOfFrame.size());
    hdr.calibCount   = static_cast<std::uint32_t>(refs.calibrated.size());
    hdr.entryCount   = static_cast<std::uint32_t>(refs.count);
    hdr.payloadFnv1a = sax::fnv1a64(payload, slotBytes + calibBytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::filesystem::path cachePath = srcPath;
    cachePath += ".bvcache";
    sax::writeFileAtomic(cachePath, buf.data(), buf.size());
}

} // namespace

CourtReferenceTable loadCourtReferences(const std::string& path, const FrameCache& cache,
                                        const CourtSpec& spec) {
    CourtReferenceTable references;
    std::filesystem::path resolved;
    sax::FileFingerprint fp;
    if (!sax::resolveExistingInputFile(path, resolved, &fp) || fp.size == 0) return references;

    const bool cacheable = sax::isCacheableSourcePath(resolved, fp.size);
    if (cacheable && tryLoadCourtRefCache(resolved, fp, cache, spec, references)) {
        return references;
    }

    sax::MappedReadOnlyFile mapped;
    if (!mapped.open(resolved)) return references;
    const char* rawData = mapped.data();
    const std::size_t fileSize = mapped.size();

    if (fileSize >= 24u && std::memcmp(rawData, "BVCAL001", 8) == 0) {
#pragma pack(push, 1)
        struct BinCalHdr {
            char          magic[8];
            std::uint32_t frameCount;
            std::uint32_t entryCount;
            std::uint32_t width;
            std::uint32_t height;
        };
        struct BinCalRec {
            std::uint32_t frameIndex;
            double        c2i[9];
            float         kpRmsPx;
            std::uint8_t  valid;
            std::uint8_t  trusted;
            std::uint8_t  modeCode;
            std::uint8_t  pad;
        };
#pragma pack(pop)
        static_assert(sizeof(BinCalHdr) == 24, "BinCalHdr size");
        static_assert(sizeof(BinCalRec) == 84, "BinCalRec size");

        BinCalHdr hdr{};
        std::memcpy(&hdr, rawData, sizeof(hdr));
        if (static_cast<int>(hdr.frameCount) != cache.frameCount() ||
            static_cast<int>(hdr.width) != cache.width() ||
            static_cast<int>(hdr.height) != cache.height()) {
            ofLogWarning("Pipeline") << "calib.bvbin metadata mismatch: " << path;
            return references;
        }
        const std::uint64_t need =
            sizeof(BinCalHdr) + static_cast<std::uint64_t>(hdr.entryCount) * sizeof(BinCalRec);
        if (fileSize < need) {
            ofLogWarning("Pipeline") << "calib.bvbin truncated: " << path;
            return references;
        }

        references.resize(cache.frameCount(), static_cast<std::size_t>(hdr.entryCount));
        int lastTrusted = -2;
        int shotBegin   = -1;
        std::string why;
        const char* cur = rawData + sizeof(BinCalHdr);
        for (std::uint32_t k = 0; k < hdr.entryCount; ++k) {
            BinCalRec rec{};
            std::memcpy(&rec, cur + static_cast<std::size_t>(k) * sizeof(BinCalRec), sizeof(rec));
            const int fi = static_cast<int>(rec.frameIndex);
            if (fi < 0 || fi >= cache.frameCount()) continue;

            if (rec.valid && rec.trusted && checkCalibH(rec.c2i, cache.width(), cache.height(), spec, why)) {
                CourtReference ref;
                if (ref.setCourtToImage(rec.c2i)) {
                    if (fi != lastTrusted + 1) shotBegin = fi;
                    lastTrusted    = fi;
                    ref.valid      = 1;
                    ref.trusted    = 1;
                    ref.modeCode   = 0;
                    ref.reasonCode = 1;
                    ref.kpRmsPx    = std::isfinite(rec.kpRmsPx) ? rec.kpRmsPx : 0.f;
                    ref.heldFrames = fi - shotBegin;
                    references.set(fi, std::move(ref));
                    continue;
                }
            }
            references.setCutaway(fi);
        }
        for (int i = 0; i < cache.frameCount(); ++i) {
            if (!references.has(i)) references.setCutaway(i);
        }
        references.calibrated.shrink_to_fit();
        return references;
    }

    CourtRefSax sax;
    if (!sax::parseJson(mapped.view(), sax)) {
        ofLogWarning("Pipeline") << "Failed to parse court reference calibration: " << sax.error;
        return references;
    }
    if (sax.version != 1 || sax.width != cache.width() || sax.height != cache.height() ||
        sax.frameCount != cache.frameCount() || std::abs(sax.fps - cache.fps()) > 0.001 ||
        std::abs(sax.courtLength - spec.length) > 0.001 || std::abs(sax.courtWidth - spec.width) > 0.001) {
        return references;
    }

    references.resize(cache.frameCount(), sax.projections.size());
    const std::uint8_t reasonCode = sax.hasSidelineShots ? 1u : 2u;
    int last = -2;
    int begin = -1;
    std::string why;
    for (const auto& row : sax.projections) {
        const int index = row.index;
        const float rms = row.rms;
        if (index < 0 || index >= cache.frameCount() || index <= last || !std::isfinite(rms) || rms < 0.f) continue;
        if (!checkCalibH(row.h, cache.width(), cache.height(), spec, why)) continue;
        CourtReference ref;
        if (!ref.setCourtToImage(row.h)) continue;
        if (index != last + 1) begin = index;
        last = index;
        ref.valid      = 1;
        ref.trusted    = 1;
        ref.modeCode   = 0;
        ref.reasonCode = reasonCode;
        ref.kpRmsPx    = rms;
        ref.heldFrames = index - begin;
        references.set(index, std::move(ref));
    }

    if (sax.hasSidelineShots) {
        std::vector<std::uint8_t> mappedFlags(static_cast<std::size_t>(cache.frameCount()), 0);
        int previousEnd = -1;
        for (const auto& range : sax.sidelineShots) {
            const int first = range.first, lastIdx = range.second;
            if (first <= previousEnd || first > lastIdx || lastIdx >= cache.frameCount()) return {};
            for (int i = first; i <= lastIdx; ++i) {
                if (!references.find(i)) return {};
                mappedFlags[static_cast<std::size_t>(i)] = 1;
            }
            previousEnd = lastIdx;
        }
        if (previousEnd < 0) return {};
        for (int i = 0; i < cache.frameCount(); ++i) {
            if (mappedFlags[static_cast<std::size_t>(i)]) continue;
            references.setCutaway(i);
        }
    }
    if (cacheable && !references.empty()) {
        trySaveCourtRefCache(resolved, fp, cache, spec, references);
    }
    return references;
}

std::vector<glm::vec2> computeCameraFootprint(const CourtReferenceTable& refs, const CourtSpec& spec,
                                              int width, int height, float courtMarginM, int frameIndex) {
    const CourtReference* reference = refs.find(frameIndex);
    if (!reference || !reference->trusted || !reference->valid || !reference->calibrated ||
        width < 2 || height < 2) return {};

    const std::array<glm::vec2, 4> floorCorners{{
        {0.f, 0.f}, {spec.length, 0.f}, {spec.length, spec.width}, {0.f, spec.width}
    }};
    std::array<glm::vec2, 8> bufA{};
    std::array<glm::vec2, 8> bufB{};
    std::size_t count = 4;
    for (std::size_t k = 0; k < 4; ++k) {
        const glm::vec2 p = reference->courtToImage(floorCorners[k]);
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return {};
        bufA[k] = p;
    }

    // Verify projected court quad is strictly convex before clipping against the image rectangle.
    int sign = 0;
    for (std::size_t k = 0; k < 4; ++k) {
        const glm::vec2 e1 = bufA[(k + 1) & 3u] - bufA[k];
        const glm::vec2 e2 = bufA[(k + 2) & 3u] - bufA[(k + 1) & 3u];
        const float cross = e1.x * e2.y - e1.y * e2.x;
        if (std::fabs(cross) <= 1e-6f) continue;
        const int s = cross > 0.f ? 1 : -1;
        if (sign == 0) sign = s;
        else if (sign != s) return {};
    }
    if (sign == 0) return {};

    // Sutherland-Hodgman clip against [0, right] x [0, bottom] using fixed stack arrays (zero heap allocs).
    const float right = static_cast<float>(width - 1);
    const float bottom = static_cast<float>(height - 1);
    auto clipAxis = [](const std::array<glm::vec2, 8>& in, std::size_t inCount,
                       std::array<glm::vec2, 8>& out, int axis, float bound, bool keepGreater) -> std::size_t {
        if (inCount == 0) return 0;
        std::size_t outCount = 0;
        auto coord = [axis](const glm::vec2& p) { return axis == 0 ? p.x : p.y; };
        auto inside = [axis, bound, keepGreater](const glm::vec2& p) {
            const float c = axis == 0 ? p.x : p.y;
            return keepGreater ? (c >= bound) : (c <= bound);
        };
        glm::vec2 prev = in[inCount - 1];
        bool prevIn = inside(prev);
        for (std::size_t i = 0; i < inCount; ++i) {
            const glm::vec2 cur = in[i];
            const bool curIn = inside(cur);
            if (curIn != prevIn) {
                const float dPrev = coord(prev) - bound;
                const float dCur = coord(cur) - bound;
                const float denom = dPrev - dCur;
                const float u = std::fabs(denom) > 1e-9f ? std::clamp(dPrev / denom, 0.f, 1.f) : 0.f;
                if (outCount < out.size()) out[outCount++] = prev + (cur - prev) * u;
            }
            if (curIn && outCount < out.size()) out[outCount++] = cur;
            prev = cur;
            prevIn = curIn;
        }
        return outCount;
    };

    count = clipAxis(bufA, count, bufB, 0, 0.f, true);
    count = clipAxis(bufB, count, bufA, 0, right, false);
    count = clipAxis(bufA, count, bufB, 1, 0.f, true);
    count = clipAxis(bufB, count, bufA, 1, bottom, false);
    if (count < 3) return {};

    double area2 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const glm::vec2& a = bufA[i];
        const glm::vec2& b = bufA[(i + 1) % count];
        area2 += static_cast<double>(a.x) * static_cast<double>(b.y) -
                 static_cast<double>(b.x) * static_cast<double>(a.y);
    }
    if (std::fabs(area2) <= 1e-3) return {};

    std::vector<glm::vec2> footprint;
    footprint.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const glm::vec2 floor = reference->imageToCourt(bufA[i]);
        if (!insideCourtLocal(spec, floor, courtMarginM)) return {};
        footprint.push_back(clampToCourtLocal(spec, floor));
    }
    return footprint;
}

} // namespace bv
