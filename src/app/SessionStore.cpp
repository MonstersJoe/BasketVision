#include "app/SessionStore.h"
#include "app/JsonSaxUtil.h"
#include "core/PathUtil.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace bv {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kMaxUserPrefsBytes   = 256u * 1024u;
constexpr std::size_t kMaxAnnotationsBytes = 4u * 1024u * 1024u;
constexpr std::size_t kMaxBookmarkCount    = 4096u;
constexpr std::size_t kMaxStrokeCount      = 4096u;

std::int64_t nowEpochMs() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

std::uint64_t currentProcessId() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

inline bool isAsciiAlnum(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

inline float safeFiniteFloat(float v) {
    if (!std::isfinite(v)) return 0.f;
    return (v == 0.f) ? 0.f : v;
}

inline double safeFiniteNonNegDouble(double v) {
    if (!std::isfinite(v) || v < 0.0) return 0.0;
    return (v == 0.0) ? 0.0 : v;
}

inline float sanitizePlaybackRate(float r) {
    if (!std::isfinite(r) || r <= 0.f) return 1.0f;
    return std::clamp(r, 0.1f, 8.0f);
}

std::string sanitizeTool(std::string_view t) {
    if (t == "RunArrow" || t == "PassArrow" || t == "ScreenBar" || t == "ZoneCircle") {
        return std::string(t);
    }
    return "RunArrow";
}

std::string sanitizeColorTeam(std::string_view c) {
    if (c == "A" || c == "B" || c == "UNK") return std::string(c);
    return "UNK";
}

inline int sanitizeAnchorId(std::int64_t id) {
    if (id < 0 || id > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        return -1;
    }
    return static_cast<int>(id);
}

void appendJsonString(std::string& out, std::string_view sv) {
    out.push_back('"');
    for (const char ch : sv) {
        const auto uc = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (uc < 0x20u) {
                    char esc[8];
                    std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned int>(uc));
                    out += esc;
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    out.push_back('"');
}

void appendJsonDouble(std::string& out, double v, int precision = 3) {
    if (!std::isfinite(v)) {
        out += "0.0";
        return;
    }
    if (v == 0.0) v = 0.0;
    char buf[64];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v,
                                         std::chars_format::fixed, precision);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
    } else {
        out += "0.0";
    }
}

bool atomicWriteTextFile(const fs::path& dstPath, const std::string& content) {
    std::error_code ec;
    if (fs::is_directory(dstPath, ec) && !ec) {
        return false;
    }
    ec.clear();
    if (dstPath.has_parent_path()) {
        fs::create_directories(dstPath.parent_path(), ec);
        if (ec) return false;
    }

    static std::atomic<std::uint64_t> tmpSeq{0};
    fs::path tmpPath = dstPath;
    tmpPath += "." + std::to_string(currentProcessId()) + "." +
               std::to_string(tmpSeq.fetch_add(1, std::memory_order_relaxed)) + ".tmp";

    auto removeTmp = [&tmpPath]() {
        std::error_code rmEc;
        fs::remove(tmpPath, rmEc);
    };

    {
        std::ofstream os(tmpPath, std::ios::binary | std::ios::trunc);
        if (!os) {
            removeTmp();
            return false;
        }
        if (!content.empty()) {
            os.write(content.data(), static_cast<std::streamsize>(content.size()));
        }
        os.flush();
        if (os.fail()) {
            os.close();
            removeTmp();
            return false;
        }
    }

#ifdef _WIN32
    const std::wstring tmpW = tmpPath.wstring();
    const std::wstring dstW = dstPath.wstring();
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (::MoveFileExW(tmpW.c_str(), dstW.c_str(), MOVEFILE_REPLACE_EXISTING) != 0) {
            return true;
        }
        const DWORD err = ::GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) {
            break;
        }
        ::Sleep(10);
    }
    removeTmp();
    return false;
#else
    ec.clear();
    fs::rename(tmpPath, dstPath, ec);
    if (ec) {
        removeTmp();
        return false;
    }
    return true;
#endif
}

bool readTextFileShared(const fs::path& srcPath, std::string& outBytes, std::size_t maxBytes) {
    outBytes.clear();
#ifdef _WIN32
    HANDLE h = ::CreateFileW(srcPath.wstring().c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    if (!::GetFileSizeEx(h, &sz) || sz.QuadPart <= 0 ||
        static_cast<std::uint64_t>(sz.QuadPart) > maxBytes) {
        ::CloseHandle(h);
        return false;
    }
    const auto want = static_cast<std::size_t>(sz.QuadPart);
    outBytes.resize(want);
    std::size_t totalRead = 0;
    while (totalRead < want) {
        DWORD chunk = 0;
        const DWORD toRead = static_cast<DWORD>(want - totalRead);
        if (!::ReadFile(h, outBytes.data() + totalRead, toRead, &chunk, nullptr)) {
            ::CloseHandle(h);
            outBytes.clear();
            return false;
        }
        if (chunk == 0) break;
        totalRead += static_cast<std::size_t>(chunk);
    }
    ::CloseHandle(h);
    outBytes.resize(totalRead);
    return !outBytes.empty();
#else
    std::error_code ec;
    const auto sz = fs::file_size(srcPath, ec);
    if (ec || sz == 0u || sz > maxBytes) return false;
    std::ifstream is(srcPath, std::ios::binary);
    if (!is) return false;
    outBytes.resize(static_cast<std::size_t>(sz));
    if (!is.read(outBytes.data(), static_cast<std::streamsize>(sz))) {
        outBytes.clear();
        return false;
    }
    return true;
#endif
}

class UserPrefsSax final : public sax::FastSaxHandler {
public:
    UserPrefs prefs;
    bool      sawRootObject = false;
    bool      badSchema     = false;

    bool start_object() override {
        if (stack_.empty()) sawRootObject = true;
        stack_.push_back({true, {}});
        return true;
    }
    bool end_object() override {
        if (stack_.empty()) return false;
        stack_.pop_back();
        return true;
    }
    bool start_array() override {
        stack_.push_back({false, {}});
        return true;
    }
    bool end_array() override {
        if (stack_.empty()) return false;
        stack_.pop_back();
        return true;
    }
    bool key(std::string_view val) override {
        if (!stack_.empty() && stack_.back().isObj) {
            stack_.back().key.assign(val.data(), val.size());
        }
        return true;
    }

    bool string_val(std::string_view val) override {
        if (!atRoot()) return true;
        if (stack_.back().key == "lastClipId") {
            if (val.empty() || SessionStore::isValidClipId(val)) {
                prefs.lastClipId.assign(val.data(), val.size());
            } else {
                prefs.lastClipId.clear();
            }
        }
        return true;
    }

    bool boolean(bool val) override {
        if (!atRoot()) return true;
        const std::string& k = stack_.back().key;
        if (k == "showMatchups")      prefs.showMatchups = val;
        else if (k == "showAreaHull") prefs.showAreaHull = val;
        else if (k == "showCamFov")   prefs.showCamFov   = val;
        else if (k == "showOverlay")  prefs.showOverlay  = val;
        else if (k == "showLabels")   prefs.showLabels   = val;
        else if (k == "skipCutaways") prefs.skipCutaways = val;
        else if (k == "loopEnabled")  prefs.loopEnabled  = val;
        return true;
    }

    bool number_integer(std::int64_t val) override {
        handleNum(static_cast<double>(val), val);
        return true;
    }
    bool number_unsigned(std::uint64_t val) override {
        const std::int64_t iv = (val > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            ? std::numeric_limits<std::int64_t>::max()
            : static_cast<std::int64_t>(val);
        handleNum(static_cast<double>(val), iv);
        return true;
    }
    bool number_float(double val) override {
        if (!std::isfinite(val)) return true;
        handleNum(val, sax::safeDoubleToInt64(std::round(val)));
        return true;
    }

private:
    struct Frame { bool isObj = false; std::string key; };

    bool atRoot() const { return stack_.size() == 1u && stack_.back().isObj; }

    void handleNum(double dval, std::int64_t ival) {
        if (!atRoot()) return;
        const std::string& k = stack_.back().key;
        if (k == "schemaVersion") {
            prefs.schemaVersion = sax::clampToInt(ival);
            if (prefs.schemaVersion != 1) badSchema = true;
        } else if (k == "lastFrame") {
            prefs.lastFrame = std::max(0, sax::clampToInt(ival));
        } else if (k == "playbackRate") {
            prefs.playbackRate = sanitizePlaybackRate(static_cast<float>(dval));
        } else if (std::isfinite(dval)) {
            const float fval = static_cast<float>(dval);
            if      (k == "tunerSnapRadiusM")         prefs.tuner.snapRadiusM         = fval;
            else if (k == "tunerArrivalRadiusM")      prefs.tuner.arrivalRadiusM      = fval;
            else if (k == "tunerArrivalRingRadiusM")  prefs.tuner.arrivalRingRadiusM  = fval;
            else if (k == "tunerChalkWidthScale")     prefs.tuner.chalkWidthScale     = fval;
            else if (k == "tunerHaloOpacityScale")    prefs.tuner.haloOpacityScale    = fval;
            else if (k == "tunerGuardContestRadiusM") prefs.tuner.guardContestRadiusM = fval;
            else if (k == "tunerOpenSpacingDistM")    prefs.tuner.openSpacingDistM    = fval;
            else if (k == "tunerOpenCatchOuterM")     prefs.tuner.openCatchOuterM     = fval;
            else if (k == "tunerLegOcclusionAlpha")   prefs.tuner.legOcclusionAlpha   = fval;
            else if (k == "tunerLegOcclusionSens")    prefs.tuner.legOcclusionSens    = fval;
        }
    }

    std::vector<Frame> stack_;
};

class AnnotationsSax final : public sax::FastSaxHandler {
public:
    ClipAnnotations data;
    bool            sawRootObject = false;
    bool            badSchema     = false;

    bool start_object() override {
        if (stack_.empty()) {
            sawRootObject = true;
        } else if (stack_.size() == 2u && !stack_.back().isObj) {
            if (section_ == Section::Bookmarks) {
                curBookmark_ = FrameBookmark{};
                inItem_      = true;
            } else if (section_ == Section::Strokes) {
                curStroke_ = SavedStroke{};
                inItem_    = true;
            }
        }
        stack_.push_back({true, {}});
        return true;
    }

    bool end_object() override {
        if (stack_.empty()) return false;
        if (inItem_ && stack_.size() == 3u) {
            if (section_ == Section::Bookmarks && data.bookmarks.size() < kMaxBookmarkCount) {
                curBookmark_.frameIndex = std::max(0, curBookmark_.frameIndex);
                curBookmark_.timeSec    = safeFiniteNonNegDouble(curBookmark_.timeSec);
                data.bookmarks.push_back(std::move(curBookmark_));
            } else if (section_ == Section::Strokes && data.strokes.size() < kMaxStrokeCount) {
                curStroke_.tool       = sanitizeTool(curStroke_.tool);
                curStroke_.colorTeam  = sanitizeColorTeam(curStroke_.colorTeam);
                curStroke_.startX     = safeFiniteFloat(curStroke_.startX);
                curStroke_.startY     = safeFiniteFloat(curStroke_.startY);
                curStroke_.endX       = safeFiniteFloat(curStroke_.endX);
                curStroke_.endY       = safeFiniteFloat(curStroke_.endY);
                curStroke_.startFrame = std::max(0, curStroke_.startFrame);
                curStroke_.endFrame   = std::max(0, curStroke_.endFrame);
                if (curStroke_.endFrame < curStroke_.startFrame) {
                    std::swap(curStroke_.startFrame, curStroke_.endFrame);
                }
                curStroke_.anchorStartId = sanitizeAnchorId(curStroke_.anchorStartId);
                curStroke_.anchorEndId   = sanitizeAnchorId(curStroke_.anchorEndId);
                data.strokes.push_back(std::move(curStroke_));
            }
            inItem_ = false;
        }
        stack_.pop_back();
        return true;
    }

    bool start_array() override {
        if (stack_.size() == 1u && stack_.back().isObj) {
            if (stack_.back().key == "bookmarks") section_ = Section::Bookmarks;
            else if (stack_.back().key == "strokes") section_ = Section::Strokes;
            else section_ = Section::None;
        }
        stack_.push_back({false, {}});
        return true;
    }

    bool end_array() override {
        if (stack_.empty()) return false;
        if (stack_.size() == 2u) section_ = Section::None;
        stack_.pop_back();
        return true;
    }

    bool key(std::string_view val) override {
        if (!stack_.empty() && stack_.back().isObj) {
            stack_.back().key.assign(val.data(), val.size());
        }
        return true;
    }

    bool string_val(std::string_view val) override {
        if (stack_.empty() || !stack_.back().isObj) return true;
        const std::string& k = stack_.back().key;
        if (stack_.size() == 1u) {
            if (k == "clipId") data.clipId.assign(val.data(), val.size());
        } else if (inItem_ && stack_.size() == 3u) {
            if (section_ == Section::Bookmarks) {
                if (k == "label") curBookmark_.label.assign(val.data(), val.size());
            } else if (section_ == Section::Strokes) {
                if (k == "tool") curStroke_.tool.assign(val.data(), val.size());
                else if (k == "colorTeam") curStroke_.colorTeam.assign(val.data(), val.size());
            }
        }
        return true;
    }

    bool number_integer(std::int64_t val) override {
        handleNum(static_cast<double>(val), val);
        return true;
    }
    bool number_unsigned(std::uint64_t val) override {
        const std::int64_t iv = (val > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            ? std::numeric_limits<std::int64_t>::max()
            : static_cast<std::int64_t>(val);
        handleNum(static_cast<double>(val), iv);
        return true;
    }
    bool number_float(double val) override {
        if (!std::isfinite(val)) return true;
        handleNum(val, sax::safeDoubleToInt64(std::round(val)));
        return true;
    }

private:
    enum class Section : std::uint8_t { None = 0, Bookmarks = 1, Strokes = 2 };
    struct Frame { bool isObj = false; std::string key; };

    void handleNum(double dval, std::int64_t ival) {
        if (stack_.empty() || !stack_.back().isObj) return;
        const std::string& k = stack_.back().key;
        if (stack_.size() == 1u) {
            if (k == "schemaVersion") {
                data.schemaVersion = sax::clampToInt(ival);
                if (data.schemaVersion != 1) badSchema = true;
            } else if (k == "updatedAtEpochMs") {
                data.updatedAtEpochMs = std::max<std::int64_t>(0, ival);
            }
        } else if (inItem_ && stack_.size() == 3u) {
            if (section_ == Section::Bookmarks) {
                if (k == "frameIndex") curBookmark_.frameIndex = std::max(0, sax::clampToInt(ival));
                else if (k == "timeSec") curBookmark_.timeSec = safeFiniteNonNegDouble(dval);
            } else if (section_ == Section::Strokes) {
                if (k == "startX") curStroke_.startX = safeFiniteFloat(static_cast<float>(dval));
                else if (k == "startY") curStroke_.startY = safeFiniteFloat(static_cast<float>(dval));
                else if (k == "endX") curStroke_.endX = safeFiniteFloat(static_cast<float>(dval));
                else if (k == "endY") curStroke_.endY = safeFiniteFloat(static_cast<float>(dval));
                else if (k == "startFrame") curStroke_.startFrame = std::max(0, sax::clampToInt(ival));
                else if (k == "endFrame") curStroke_.endFrame = std::max(0, sax::clampToInt(ival));
                else if (k == "anchorStartId") curStroke_.anchorStartId = sanitizeAnchorId(ival);
                else if (k == "anchorEndId") curStroke_.anchorEndId = sanitizeAnchorId(ival);
            }
        }
    }

    std::vector<Frame> stack_;
    Section            section_ = Section::None;
    bool               inItem_  = false;
    FrameBookmark      curBookmark_{};
    SavedStroke        curStroke_{};
};

} // namespace

bool SessionStore::isValidClipId(std::string_view clipId) {
    if (clipId.empty() || clipId.size() > 128u) return false;
    if (!isAsciiAlnum(clipId.front())) return false;
    if (clipId.find("..") != std::string_view::npos) return false;
    for (char c : clipId) {
        if (!(isAsciiAlnum(c) || c == '.' || c == '_' || c == '-')) {
            return false;
        }
    }
    return true;
}

std::string SessionStore::serializeUserPrefsJson(const UserPrefs& prefs, std::int64_t updatedAtEpochMs) {
    const std::int64_t ts = (updatedAtEpochMs > 0) ? updatedAtEpochMs : nowEpochMs();
    const std::string safeClipId = isValidClipId(prefs.lastClipId) ? prefs.lastClipId : std::string();
    const int safeFrame = std::max(0, prefs.lastFrame);
    const float safeRate = sanitizePlaybackRate(prefs.playbackRate);
    const FloorTunerParams safeTuner = prefs.tuner.sanitized();

    std::string out;
    out.reserve(768u);
    out += "{\"schemaVersion\":1";
    out += ",\"updatedAtEpochMs\":";
    out += std::to_string(ts);
    out += ",\"lastClipId\":";
    appendJsonString(out, safeClipId);
    out += ",\"lastFrame\":";
    out += std::to_string(safeFrame);
    out += ",\"playbackRate\":";
    appendJsonDouble(out, static_cast<double>(safeRate), 3);
    out += ",\"showMatchups\":";
    out += prefs.showMatchups ? "true" : "false";
    out += ",\"showAreaHull\":";
    out += prefs.showAreaHull ? "true" : "false";
    out += ",\"showCamFov\":";
    out += prefs.showCamFov ? "true" : "false";
    out += ",\"showOverlay\":";
    out += prefs.showOverlay ? "true" : "false";
    out += ",\"showLabels\":";
    out += prefs.showLabels ? "true" : "false";
    out += ",\"skipCutaways\":";
    out += prefs.skipCutaways ? "true" : "false";
    out += ",\"loopEnabled\":";
    out += prefs.loopEnabled ? "true" : "false";
    out += ",\"tunerSnapRadiusM\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.snapRadiusM), 3);
    out += ",\"tunerArrivalRadiusM\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.arrivalRadiusM), 3);
    out += ",\"tunerArrivalRingRadiusM\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.arrivalRingRadiusM), 3);
    out += ",\"tunerChalkWidthScale\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.chalkWidthScale), 3);
    out += ",\"tunerHaloOpacityScale\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.haloOpacityScale), 3);
    out += ",\"tunerGuardContestRadiusM\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.guardContestRadiusM), 3);
    out += ",\"tunerOpenSpacingDistM\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.openSpacingDistM), 3);
    out += ",\"tunerOpenCatchOuterM\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.openCatchOuterM), 3);
    out += ",\"tunerLegOcclusionAlpha\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.legOcclusionAlpha), 3);
    out += ",\"tunerLegOcclusionSens\":";
    appendJsonDouble(out, static_cast<double>(safeTuner.legOcclusionSens), 3);
    out += "}\n";
    return out;
}

bool SessionStore::parseUserPrefsJson(std::string_view rawBytes, UserPrefs& out) {
    if (rawBytes.empty() || rawBytes.size() > kMaxUserPrefsBytes) return false;
    UserPrefsSax handler;
    if (!sax::parseJson(rawBytes, handler) || !handler.sawRootObject || handler.badSchema) {
        return false;
    }
    handler.prefs.tuner = handler.prefs.tuner.sanitized();
    out = std::move(handler.prefs);
    return true;
}

bool SessionStore::loadUserPrefs(const std::string& cacheRoot, UserPrefs& out) {
    if (cacheRoot.empty()) return false;
    fs::path cacheFs;
    if (!pathutil::makeFsPath(cacheRoot, cacheFs)) return false;
    const fs::path prefsFs = cacheFs / "_user_prefs.json";
    std::string raw;
    if (!readTextFileShared(prefsFs, raw, kMaxUserPrefsBytes)) return false;
    return parseUserPrefsJson(raw, out);
}

bool SessionStore::saveUserPrefs(const std::string& cacheRoot, const UserPrefs& prefs) {
    if (cacheRoot.empty()) return false;
    fs::path cacheFs;
    if (!pathutil::makeFsPath(cacheRoot, cacheFs)) return false;
    const fs::path prefsFs = cacheFs / "_user_prefs.json";
    const std::string payload = serializeUserPrefsJson(prefs, nowEpochMs());
    return atomicWriteTextFile(prefsFs, payload);
}

std::string SessionStore::serializeAnnotationsJson(const ClipAnnotations& annotations,
                                                   std::int64_t updatedAtEpochMs) {
    const std::int64_t ts = (updatedAtEpochMs > 0)
        ? updatedAtEpochMs
        : ((annotations.updatedAtEpochMs > 0) ? annotations.updatedAtEpochMs : nowEpochMs());

    std::string out;
    out.reserve(256u + annotations.bookmarks.size() * 64u + annotations.strokes.size() * 176u);
    out += "{\"schemaVersion\":1";
    out += ",\"clipId\":";
    appendJsonString(out, annotations.clipId);
    out += ",\"updatedAtEpochMs\":";
    out += std::to_string(ts);

    out += ",\"bookmarks\":[";
    const std::size_t bmCount = std::min(annotations.bookmarks.size(), kMaxBookmarkCount);
    for (std::size_t i = 0; i < bmCount; ++i) {
        if (i > 0u) out.push_back(',');
        const FrameBookmark& bm = annotations.bookmarks[i];
        out += "{\"frameIndex\":";
        out += std::to_string(std::max(0, bm.frameIndex));
        out += ",\"timeSec\":";
        appendJsonDouble(out, safeFiniteNonNegDouble(bm.timeSec), 3);
        out += ",\"label\":";
        appendJsonString(out, bm.label);
        out.push_back('}');
    }
    out += "]";

    out += ",\"strokes\":[";
    const std::size_t stCount = std::min(annotations.strokes.size(), kMaxStrokeCount);
    for (std::size_t i = 0; i < stCount; ++i) {
        if (i > 0u) out.push_back(',');
        const SavedStroke& s = annotations.strokes[i];
        int sf = std::max(0, s.startFrame);
        int ef = std::max(0, s.endFrame);
        if (ef < sf) std::swap(sf, ef);

        out += "{\"tool\":";
        appendJsonString(out, sanitizeTool(s.tool));
        out += ",\"startX\":";
        appendJsonDouble(out, static_cast<double>(safeFiniteFloat(s.startX)), 3);
        out += ",\"startY\":";
        appendJsonDouble(out, static_cast<double>(safeFiniteFloat(s.startY)), 3);
        out += ",\"endX\":";
        appendJsonDouble(out, static_cast<double>(safeFiniteFloat(s.endX)), 3);
        out += ",\"endY\":";
        appendJsonDouble(out, static_cast<double>(safeFiniteFloat(s.endY)), 3);
        out += ",\"startFrame\":";
        out += std::to_string(sf);
        out += ",\"endFrame\":";
        out += std::to_string(ef);
        out += ",\"colorTeam\":";
        appendJsonString(out, sanitizeColorTeam(s.colorTeam));
        out += ",\"anchorStartId\":";
        out += std::to_string(sanitizeAnchorId(s.anchorStartId));
        out += ",\"anchorEndId\":";
        out += std::to_string(sanitizeAnchorId(s.anchorEndId));
        out.push_back('}');
    }
    out += "]}\n";
    return out;
}

bool SessionStore::parseAnnotationsJson(std::string_view rawBytes, ClipAnnotations& out) {
    if (rawBytes.empty() || rawBytes.size() > kMaxAnnotationsBytes) return false;
    AnnotationsSax handler;
    if (!sax::parseJson(rawBytes, handler) || !handler.sawRootObject || handler.badSchema) {
        return false;
    }
    out = std::move(handler.data);
    return true;
}

bool SessionStore::loadAnnotations(const std::string& cacheRoot,
                                   const std::string& clipId,
                                   ClipAnnotations& out) {
    if (cacheRoot.empty() || !isValidClipId(clipId)) return false;
    fs::path cacheFs;
    if (!pathutil::makeFsPath(cacheRoot, cacheFs)) return false;
    const fs::path annFs = cacheFs / clipId / "annotations.json";
    std::string raw;
    if (!readTextFileShared(annFs, raw, kMaxAnnotationsBytes)) return false;
    ClipAnnotations parsed;
    if (!parseAnnotationsJson(raw, parsed)) return false;
    parsed.clipId = clipId;
    out = std::move(parsed);
    return true;
}

bool SessionStore::saveAnnotations(const std::string& cacheRoot,
                                   const std::string& clipId,
                                   const ClipAnnotations& annotations) {
    if (cacheRoot.empty() || !isValidClipId(clipId)) return false;
    fs::path cacheFs;
    if (!pathutil::makeFsPath(cacheRoot, cacheFs)) return false;
    const fs::path annFs = cacheFs / clipId / "annotations.json";
    ClipAnnotations copy = annotations;
    copy.clipId = clipId;
    const std::string payload = serializeAnnotationsJson(copy, nowEpochMs());
    return atomicWriteTextFile(annFs, payload);
}

} // namespace bv
