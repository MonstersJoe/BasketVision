// FrameCache.cpp
//
// Stage 0: video -> frames.bin (sequential RGB24) + meta.json.
//
// Design notes:
//   * build() decodes in a single pass: VideoDecoder reads frame 0 to EOF,
//     streaming into frames.bin.tmp, then atomically renames and writes meta.json.
//     Mid-run failures never leave a seemingly valid cache (meta is written last,
//     and open() also verifies frames.bin byte size).
//   * open() reads meta.json and checks frames.bin size without decoding.
//     Repeated open() takes tens of microseconds (self-test F-02 requires < 200 ms).
//   * readFrame() seeks directly with ifstream::seekg under a mutex rather than
//     loading the entire file, keeping the method const and thread-safe.
//   * meta.json is parsed with a minimal hand-written scanner (no extra third-party
//     JSON dependency): recognizes the required keys, skips unknown keys, and
//     returns false on malformed input.
//   * No exceptions: all std::filesystem calls use std::error_code overloads.

#include "FrameCache.h"

#include "core/PathUtil.h"
#include "io/Mp4RandomReader.h"
#include "io/VideoDecoder.h"

#include "ofFileUtils.h"
#include "ofImage.h"
#include "ofLog.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace bv {
namespace {

namespace fs = std::filesystem;

#ifdef _WIN32
// Direct positional read via Win32 ReadFile + OVERLAPPED (single syscall, supports >4 GB files, no streambuf flush).
bool readAtOffsetWin32(void*& handle, const std::string& path, DWORD flags, std::uint64_t offset,
                       unsigned char* dst, std::uint64_t bytes) {
    if (bytes == 0) return true;
    if (handle == nullptr) {
        fs::path fsPath;
        if (!pathutil::makeFsPath(path, fsPath)) return false;
        const std::wstring wpath = fsPath.wstring();
        HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, flags, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return false;
        }
        handle = static_cast<void*>(h);
    }
    HANDLE h = static_cast<HANDLE>(handle);
    std::uint64_t remaining = bytes;
    std::uint64_t curOffset = offset;
    unsigned char* curDst = dst;
    while (remaining > 0) {
        const DWORD chunk = remaining > 0x40000000ull ? 0x40000000u : static_cast<DWORD>(remaining);
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(curOffset & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(curOffset >> 32);
        DWORD got = 0;
        if (!::ReadFile(h, curDst, chunk, &got, &ov) || got == 0) {
            ::CloseHandle(h);
            handle = nullptr;
            return false;
        }
        curDst    += got;
        curOffset += got;
        remaining -= got;
    }
    return true;
}
#endif

bool atomicReplaceFile(const fs::path& tmpFs, const fs::path& dstFs, std::string& err) {
#ifdef _WIN32
    const std::wstring tmpW = tmpFs.wstring();
    const std::wstring dstW = dstFs.wstring();
    if (::MoveFileExW(tmpW.c_str(), dstW.c_str(),
                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
        return true;
    }
    err = "MoveFileExW failed (win32 error " + std::to_string(::GetLastError()) + ")";
    return false;
#else
    std::error_code ec;
    fs::rename(tmpFs, dstFs, ec);
    if (!ec) return true;
    err = ec.message();
    return false;
#endif
}

// "E:/x/" -> "E:/x"; keep root paths like "/" or "E:\\" intact.
std::string stripTrailingSep(std::string dir) {
    while (dir.size() > 1) {
        const char c = dir.back();
        if (c != '/' && c != '\\') break;
        // Do not strip drive roots such as "E:\" down to "E:"
        if (dir.size() == 3 && dir[1] == ':') break;
        dir.pop_back();
    }
    return dir;
}

std::string escapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(u));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

// Minimal JSON scanner tailored to flat meta.json objects.
// Supports strings (including \uXXXX and surrogate pairs), numbers, booleans,
// null, and skipping nested objects/arrays. Returns false on invalid tokens.
class JsonScan {
public:
    explicit JsonScan(const std::string& text) : s_(text) {}

    bool eof() const { return i_ >= s_.size(); }

    void skipWs() {
        while (i_ < s_.size()) {
            const char c = s_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++i_;
                continue;
            }
            break;
        }
    }

    bool eat(char c) {
        skipWs();
        if (i_ < s_.size() && s_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }

    bool readString(std::string& out) {
        skipWs();
        out.clear();
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20u) return false;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i_ >= s_.size()) return false;
            const char e = s_[i_++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    unsigned cp = 0;
                    if (!readHex4(cp)) return false;
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) return false;
                    // Surrogate pair: high surrogate D800-DBFF must be followed by low surrogate DC00-DFFF
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (s_.size() - i_ < 2u || s_[i_] != '\\' || s_[i_ + 1] != 'u') return false;
                        i_ += 2;
                        unsigned lo = 0;
                        if (!readHex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    bool readNumber(double& out) {
        skipWs();
        const std::size_t begin = i_;
        const auto fail = [&]() {
            i_ = begin;
            out = 0.0;
            return false;
        };

        if (i_ >= s_.size()) return fail();
        const bool leadingPlus = (s_[i_] == '+');
        const bool leadingNeg  = (s_[i_] == '-');
        if (leadingPlus || leadingNeg) ++i_;
        if (i_ >= s_.size()) return fail();

        // Integer part: must start with a digit (reject leading '.' or double signs like "+-").
        if (s_[i_] == '0') {
            ++i_;
            if (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') return fail();
        } else if (s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        } else {
            return fail();
        }

        // Optional fractional part: '.' followed by at least one digit.
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') return fail();
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }

        // Optional exponent: 'e'/'E' [+/-] digits+
        char expSign = '\0';
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) {
                expSign = s_[i_++];
            }
            if (i_ >= s_.size() || s_[i_] < '0' || s_[i_] > '9') return fail();
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }

        const char* numStart = s_.data() + begin + (leadingPlus ? 1u : 0u);
        const char* numEnd   = s_.data() + i_;
        if (numStart >= numEnd) return fail();

        double val = std::numeric_limits<double>::quiet_NaN();
        const auto [ptr, ec] = std::from_chars(numStart, numEnd, val);
        if (ptr != numEnd) return fail();

        if (ec == std::errc::result_out_of_range) {
            const bool isUnderflow = (std::isfinite(val) && val == 0.0) ||
                                     (std::isnan(val) && expSign == '-');
            if (!isUnderflow) return fail();
            val = leadingNeg ? -0.0 : 0.0;
        } else if (ec != std::errc{} || !std::isfinite(val)) {
            return fail();
        }
        out = val;
        return true;
    }

    bool readInt(int& out) {
        double v = 0.0;
        if (!readNumber(v)) return false;
        if (!std::isfinite(v) || std::trunc(v) != v ||
            v < static_cast<double>(std::numeric_limits<int>::min()) ||
            v > static_cast<double>(std::numeric_limits<int>::max())) {
            return false;
        }
        out = static_cast<int>(v);
        return true;
    }

    // Skip an arbitrary JSON value (used for unknown keys), enforcing nesting depth and structural syntax.
    bool skipValue(int depth = 0) {
        constexpr int kMaxSkipDepth = 64;
        if (depth > kMaxSkipDepth) return false;
        skipWs();
        if (i_ >= s_.size()) return false;
        const char c = s_[i_];
        if (c == '"') {
            std::string tmp;
            return readString(tmp);
        }
        if (c == '{') {
            ++i_;
            if (eat('}')) return true;
            std::string key;
            for (;;) {
                if (!readString(key)) return false;
                if (!eat(':')) return false;
                if (!skipValue(depth + 1)) return false;
                if (eat(',')) continue;
                if (eat('}')) return true;
                return false;
            }
        }
        if (c == '[') {
            ++i_;
            if (eat(']')) return true;
            for (;;) {
                if (!skipValue(depth + 1)) return false;
                if (eat(',')) continue;
                if (eat(']')) return true;
                return false;
            }
        }
        auto matchKeyword = [&](const char* kw, std::size_t len) -> bool {
            if (s_.size() - i_ < len || std::memcmp(s_.data() + i_, kw, len) != 0) return false;
            if (s_.size() - i_ > len) {
                const char next = s_[i_ + len];
                const bool isWordChar = (next >= 'a' && next <= 'z') || (next >= 'A' && next <= 'Z') ||
                                        (next >= '0' && next <= '9') || next == '_';
                if (isWordChar) return false;
            }
            i_ += len;
            return true;
        };
        if (matchKeyword("true", 4) || matchKeyword("false", 5) || matchKeyword("null", 4)) {
            return true;
        }
        double dummy = 0.0;
        return readNumber(dummy);
    }

private:
    bool readHex4(unsigned& out) {
        out = 0;
        for (int k = 0; k < 4; ++k) {
            if (i_ >= s_.size()) return false;
            const char c = s_[i_++];
            unsigned v = 0;
            if (c >= '0' && c <= '9') v = static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v = static_cast<unsigned>(c - 'a') + 10u;
            else if (c >= 'A' && c <= 'F') v = static_cast<unsigned>(c - 'A') + 10u;
            else return false;
            out = (out << 4) | v;
        }
        return true;
    }

    static void appendUtf8(std::string& out, unsigned cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    const std::string& s_;
    std::size_t        i_ = 0;
};

} // namespace

std::string FrameCache::clipIdFromVideo(const std::string& videoPath) {
    if (videoPath.empty()) return std::string();
    fs::path p;
    if (!pathutil::makeFsPath(videoPath, p)) return std::string();
    const std::string stem = pathutil::pathToUtf8(p.stem());
    const std::string id   = stem.empty() ? pathutil::pathToUtf8(p.filename()) : stem;
    if (id.empty() || id == "." || id == "..") return std::string();
    if (id.find('/') != std::string::npos || id.find('\\') != std::string::npos) return std::string();
    return id;
}

std::string FrameCache::cacheDirFor(const std::string& cacheRoot, const std::string& videoPath) {
    const std::string id = clipIdFromVideo(videoPath);
    if (cacheRoot.empty()) return id;
    const std::string trimmedRoot = stripTrailingSep(cacheRoot);
    fs::path rootFs;
    const std::string normRoot = pathutil::makeFsPath(trimmedRoot, rootFs)
                                     ? stripTrailingSep(pathutil::pathToUtf8(rootFs))
                                     : trimmedRoot;
    if (id.empty()) return normRoot;
    if (!normRoot.empty() && (normRoot.back() == '/' || normRoot.back() == '\\')) return normRoot + id;
    return normRoot + "/" + id;
}

FrameCache::FrameCache() = default;

FrameCache::~FrameCache() {
    reset();
}

void FrameCache::reset() {
    {
        std::lock_guard<std::mutex> lk(seqReadMutex_);
        mp4Reader_.reset();
        v3OpenFailed_ = false;
#ifdef _WIN32
        closeV1Mmap();
        if (seqReadHandle_ != nullptr) {
            ::CloseHandle(static_cast<HANDLE>(seqReadHandle_));
            seqReadHandle_ = nullptr;
        }
#else
        if (seqReadStream_.is_open()) seqReadStream_.close();
        seqReadStream_.clear();
#endif
    }
    {
        std::lock_guard<std::mutex> lk(rndReadMutex_);
#ifdef _WIN32
        if (rndReadHandle_ != nullptr) {
            ::CloseHandle(static_cast<HANDLE>(rndReadHandle_));
            rndReadHandle_ = nullptr;
        }
#else
        if (rndReadStream_.is_open()) rndReadStream_.close();
        rndReadStream_.clear();
#endif
    }
    cacheDir_.clear();
    framesFile_.clear();
    src_.clear();
    formatVersion_ = kFormatVersion;
    width_         = 0;
    height_        = 0;
    frames_        = 0;
    fps_           = 0.f;
    frameBytes_    = 0;
    packBytes_     = 0;
    opened_        = false;
    jpegIndex_.clear();
    jpegSourceFrame_.clear();
    jpegReadBuf_.clear();
    jpegLruClock_  = 0;
    for (JpegLruSlot& slot : jpegLru_) {
        slot.offset = std::numeric_limits<std::uint64_t>::max();
        slot.stamp  = 0;
        slot.rgb.clear();
    }
    v3VideoFrames_ = 0;
    v3VideoFps_    = 0.0;
    v3Gop_         = 60;
    v3FpsNum_      = 0;
    v3FpsDen_      = 0;
    v3Vidx_.clear();
    v3SourceFrame_.clear();
}

#ifdef _WIN32
void FrameCache::openV1Mmap() {
    closeV1Mmap();
    if (framesFile_.empty() || frames_ <= 0 || frameBytes_ <= 0) return;
    const std::uint64_t expected =
        static_cast<std::uint64_t>(frames_) * static_cast<std::uint64_t>(frameBytes_);
    if (expected == 0 || expected > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return;
    }
    fs::path p;
    if (!pathutil::makeFsPath(framesFile_, p)) return;
    HANDLE hFile = ::CreateFileW(p.wstring().c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_DELETE,
                                 nullptr, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER sz{};
    if (!::GetFileSizeEx(hFile, &sz) || static_cast<std::uint64_t>(sz.QuadPart) != expected) {
        ::CloseHandle(hFile);
        return;
    }
    HANDLE hMap = ::CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hMap == nullptr) {
        ::CloseHandle(hFile);
        return;
    }
    const void* view = ::MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        ::CloseHandle(hMap);
        ::CloseHandle(hFile);
        return;
    }
    v1MapFile_  = static_cast<void*>(hFile);
    v1MapHandle_= static_cast<void*>(hMap);
    v1MapPtr_   = static_cast<const unsigned char*>(view);
    v1MapBytes_ = expected;
}

void FrameCache::closeV1Mmap() {
    if (v1MapPtr_ != nullptr) {
        ::UnmapViewOfFile(v1MapPtr_);
        v1MapPtr_ = nullptr;
    }
    if (v1MapHandle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(v1MapHandle_));
        v1MapHandle_ = nullptr;
    }
    if (v1MapFile_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(v1MapFile_));
        v1MapFile_ = nullptr;
    }
    v1MapBytes_ = 0;
}
#endif

bool FrameCache::ensureMp4ReaderLocked() const {
    if (mp4Reader_) return true;
    if (v3OpenFailed_ || formatVersion_ != kFormatVersionV3 || framesFile_.empty()) return false;
    auto reader = std::make_unique<Mp4RandomReader>();
    if (!reader->open(framesFile_, width_, height_, v3VideoFrames_, v3VideoFps_,
                      v3Gop_, v3FpsNum_, v3FpsDen_)) {
        v3OpenFailed_ = true;
        ofLogError("FrameCache") << "ensureMp4ReaderLocked(): failed to open v3 MP4 stream " << framesFile_;
        return false;
    }
    mp4Reader_ = std::move(reader);
    return true;
}

void FrameCache::rebuildJpegSourceFrames() {
    jpegSourceFrame_.resize(jpegIndex_.size());
    for (std::size_t i = 0; i < jpegIndex_.size(); ++i) {
        if (i > 0 && jpegIndex_[i].offset == jpegIndex_[i - 1].offset) {
            jpegSourceFrame_[i] = jpegSourceFrame_[i - 1];
        } else {
            jpegSourceFrame_[i] = static_cast<int>(i);
        }
    }
}

int FrameCache::sourceFrameOf(int index) const {
    if (!opened_ || index < 0 || index >= frames_) return index;
    if (formatVersion_ == kFormatVersionV2 &&
        static_cast<std::size_t>(index) < jpegSourceFrame_.size()) {
        return jpegSourceFrame_[static_cast<std::size_t>(index)];
    }
    if (formatVersion_ == kFormatVersionV3 &&
        static_cast<std::size_t>(index) < v3SourceFrame_.size()) {
        return v3SourceFrame_[static_cast<std::size_t>(index)];
    }
    return index;
}

bool FrameCache::readMeta(const std::string& path, Meta& out, std::string& err) const {
    fs::path metaFs;
    std::error_code ec;
    if (!pathutil::makeFsPath(path, metaFs) || !fs::is_regular_file(metaFs, ec) || ec) {
        err = "meta.json cannot be opened";
        return false;
    }
    const std::uintmax_t metaBytes = fs::file_size(metaFs, ec);
    if (ec || metaBytes > 4u * 1024u * 1024u) {
        err = "meta.json exceeds maximum size limit";
        return false;
    }
    std::ifstream in(metaFs, std::ios::binary);
    if (!in) {
        err = "meta.json cannot be opened";
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.size() >= 3u &&
        static_cast<unsigned char>(text[0]) == 0xEFu &&
        static_cast<unsigned char>(text[1]) == 0xBBu &&
        static_cast<unsigned char>(text[2]) == 0xBFu) {
        text.erase(0, 3u);
    }
    if (text.empty()) {
        err = "meta.json is empty";
        return false;
    }

    out = Meta{};
    JsonScan js(text);
    if (!js.eat('{')) {
        err = "meta.json is not a JSON object";
        return false;
    }
    if (!js.eat('}')) {
        for (;;) {
            std::string key;
            if (!js.readString(key)) {
                err = "meta.json: failed to parse key";
                return false;
            }
            if (!js.eat(':')) {
                err = "meta.json: missing ':' after key \"" + key + "\"";
                return false;
            }
            if (key == "version") {
                if (!js.readInt(out.version)) { err = "meta.json: version is not a number"; return false; }
            } else if (key == "mode") {
                if (!js.readString(out.mode)) { err = "meta.json: mode is not a string"; return false; }
            } else if (key == "w") {
                if (!js.readInt(out.w)) { err = "meta.json: w is not a number"; return false; }
            } else if (key == "h") {
                if (!js.readInt(out.h)) { err = "meta.json: h is not a number"; return false; }
            } else if (key == "fps") {
                if (!js.readNumber(out.fps)) { err = "meta.json: fps is not a number"; return false; }
            } else if (key == "frames") {
                if (!js.readInt(out.frames)) { err = "meta.json: frames is not a number"; return false; }
            } else if (key == "videoFrames") {
                if (!js.readInt(out.videoFrames)) { err = "meta.json: videoFrames is not an integer"; return false; }
                out.hasVideoFrames = true;
            } else if (key == "videoFps") {
                if (!js.readNumber(out.videoFps)) { err = "meta.json: videoFps is not a number"; return false; }
                out.hasVideoFps = true;
            } else if (key == "videoFpsNum") {
                if (!js.readInt(out.videoFpsNum)) { err = "meta.json: videoFpsNum is not an integer"; return false; }
                out.hasVideoFpsNum = true;
            } else if (key == "videoFpsDen") {
                if (!js.readInt(out.videoFpsDen)) { err = "meta.json: videoFpsDen is not an integer"; return false; }
                out.hasVideoFpsDen = true;
            } else if (key == "gop") {
                if (!js.readInt(out.gop)) { err = "meta.json: gop is not an integer"; return false; }
                out.hasGop = true;
            } else if (key == "src") {
                if (!js.readString(out.src)) { err = "meta.json: src is not a string"; return false; }
            } else if (!js.skipValue()) {
                err = "meta.json: cannot parse value for key \"" + key + "\"";
                return false;
            }
            if (js.eat(',')) continue;
            if (js.eat('}')) break;
            err = "meta.json: unclosed JSON object";
            return false;
        }
    }
    js.skipWs();
    if (!js.eof()) {
        err = "meta.json: unexpected trailing data after object";
        return false;
    }
    return true;
}

bool FrameCache::writeMeta(const std::string& path, const Meta& m) const {
    if (!std::isfinite(m.fps)) {
        ofLogError("FrameCache") << "writeMeta(): non-finite fps";
        return false;
    }
    const std::string escapedSrc = escapeJson(m.src);
    std::string body;
    body.reserve(128u + escapedSrc.size());
    auto appendInt = [&](int v) -> bool {
        char buf[24];
        const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
        if (ec != std::errc{}) return false;
        body.append(buf, static_cast<std::size_t>(ptr - buf));
        return true;
    };
    char fpsBuf[48];
    const auto [fpsPtr, fpsEc] =
        std::to_chars(fpsBuf, fpsBuf + sizeof(fpsBuf), m.fps, std::chars_format::fixed, 6);
    if (fpsEc != std::errc{}) {
        ofLogError("FrameCache") << "writeMeta(): failed formatting metadata header";
        return false;
    }
    body += "{ \"version\":";
    if (!appendInt(m.version)) return false;
    if (!m.mode.empty()) {
        body += ", \"mode\":\"";
        body += escapeJson(m.mode);
        body += "\"";
    }
    body += ", \"w\":";
    if (!appendInt(m.w)) return false;
    body += ", \"h\":";
    if (!appendInt(m.h)) return false;
    body += ", \"fps\":";
    body.append(fpsBuf, static_cast<std::size_t>(fpsPtr - fpsBuf));
    body += ", \"frames\":";
    if (!appendInt(m.frames)) return false;
    body += ", \"src\":\"";
    body += escapedSrc;
    body += "\" }\n";

    const std::string tmpPath = path + ".tmp";
    fs::path finalFs;
    fs::path tmpFs;
    if (!pathutil::makeFsPath(path, finalFs) || !pathutil::makeFsPath(tmpPath, tmpFs)) {
        ofLogError("FrameCache") << "writeMeta(): invalid metadata path: " << path;
        return false;
    }
    {
        std::ofstream out(tmpFs, std::ios::binary | std::ios::trunc);
        if (!out) {
            ofLogError("FrameCache") << "writeMeta(): cannot open for writing: " << tmpPath;
            return false;
        }
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        out.flush();
        if (!out) {
            ofLogError("FrameCache") << "writeMeta(): write failed: " << tmpPath;
            return false;
        }
    }

    std::string replaceErr;
    if (!atomicReplaceFile(tmpFs, finalFs, replaceErr)) {
        ofLogError("FrameCache") << "writeMeta(): replace failed " << tmpPath << " -> " << path << " : " << replaceErr;
        std::error_code ec;
        fs::remove(tmpFs, ec);
        return false;
    }
    return true;
}

bool FrameCache::open(const std::string& cacheDir) {
    reset();

    if (cacheDir.empty()) {
        ofLogError("FrameCache") << "open(): cacheDir is empty";
        return false;
    }

    const std::string dir = stripTrailingSep(cacheDir);
    fs::path          dirFs;
    std::error_code   ec;
    if (!pathutil::resolveExistingFsPath(dir, dirFs) || !fs::is_directory(dirFs, ec) || ec) {
        ofLogError("FrameCache") << "open(): cache directory does not exist: " << dir;
        return false;
    }

    const fs::path    metaFs   = dirFs / "meta.json";
    const std::string metaFile = pathutil::pathToUtf8(metaFs);
    Meta              m;
    std::string       err;
    if (!readMeta(metaFile, m, err)) {
        ofLogError("FrameCache") << "open(): " << err << " (" << metaFile << ")";
        return false;
    }

    if (m.version != kFormatVersion && m.version != kFormatVersionV2 && m.version != kFormatVersionV3) {
        ofLogError("FrameCache") << "open(): cache format version " << m.version << " unsupported (expected "
                                 << kFormatVersion << ", " << kFormatVersionV2 << ", or " << kFormatVersionV3
                                 << "); please rebuild(): " << dir;
        return false;
    }
    if (m.w <= 0 || m.h <= 0 || m.w > 32768 || m.h > 32768) {
        ofLogError("FrameCache") << "open(): invalid dimensions in meta.json: " << m.w << "x" << m.h;
        return false;
    }
    if (m.frames <= 0) {
        ofLogError("FrameCache") << "open(): invalid frame count in meta.json (" << m.frames << ")";
        return false;
    }
    if (!(m.fps > 0.0) || !(m.fps < 1000.0)) {
        ofLogError("FrameCache") << "open(): invalid fps in meta.json (" << m.fps << ")";
        return false;
    }

    if (m.version == kFormatVersionV2) {
        if (!m.mode.empty() && m.mode != "jpeg_pack") {
            ofLogError("FrameCache") << "open(): unsupported v2 mode \"" << m.mode << "\" in " << dir;
            return false;
        }
        const fs::path    idxFs    = dirFs / "frames.idx";
        const fs::path    mjpgFs   = dirFs / "frames.mjpg";
        const std::string idxFile  = pathutil::pathToUtf8(idxFs);
        const std::string mjpgFile = pathutil::pathToUtf8(mjpgFs);

        ec.clear();
        const std::uintmax_t idxExpect = static_cast<std::uintmax_t>(m.frames) * sizeof(JpegIndexEntry);
        const std::uintmax_t idxGot    = fs::file_size(idxFs, ec);
        if (ec || idxGot != idxExpect) {
            ofLogError("FrameCache") << "open(): frames.idx size mismatch (" << idxGot << " != " << idxExpect
                                     << ") in " << dir;
            return false;
        }
        ec.clear();
        const std::uintmax_t packGot = fs::file_size(mjpgFs, ec);
        if (ec || packGot == 0) {
            ofLogError("FrameCache") << "open(): cannot stat non-empty frames.mjpg " << mjpgFile;
            return false;
        }

        std::vector<JpegIndexEntry> idx(static_cast<std::size_t>(m.frames));
        {
            std::ifstream idxIn(idxFs, std::ios::binary);
            if (!idxIn) {
                ofLogError("FrameCache") << "open(): cannot read frames.idx " << idxFile;
                return false;
            }
            idxIn.read(reinterpret_cast<char*>(idx.data()), static_cast<std::streamsize>(idxExpect));
            if (static_cast<std::uintmax_t>(idxIn.gcount()) != idxExpect) {
                ofLogError("FrameCache") << "open(): short read on frames.idx " << idxFile;
                return false;
            }
        }
        constexpr std::uint32_t kMaxSingleJpegBytes = 32u * 1024u * 1024u;
        for (int i = 0; i < m.frames; ++i) {
            const JpegIndexEntry& e = idx[static_cast<std::size_t>(i)];
            if (e.size == 0 || e.size > kMaxSingleJpegBytes ||
                e.offset > packGot || e.size > packGot - e.offset) {
                ofLogError("FrameCache") << "open(): corrupt frames.idx entry at frame " << i
                                         << " (offset=" << e.offset << " size=" << e.size
                                         << " pack=" << packGot << ")";
                return false;
            }
        }

        cacheDir_      = stripTrailingSep(pathutil::pathToUtf8(dirFs));
        framesFile_    = mjpgFile;
        src_           = m.src;
        formatVersion_ = kFormatVersionV2;
        width_         = m.w;
        height_        = m.h;
        frames_        = m.frames;
        fps_           = static_cast<float>(m.fps);
        frameBytes_    = static_cast<std::int64_t>(m.w) * static_cast<std::int64_t>(m.h) * 3;
        packBytes_     = static_cast<std::uint64_t>(packGot);
        jpegIndex_     = std::move(idx);
        rebuildJpegSourceFrames();
        opened_        = true;
        return true;
    }

    if (m.version == kFormatVersionV3) {
        if (m.mode != "h264_mp4") {
            ofLogError("FrameCache") << "open(): unsupported v3 mode \"" << m.mode
                                     << "\" (expected \"h264_mp4\") in " << dir;
            return false;
        }
        const int videoFrames = m.hasVideoFrames ? m.videoFrames : m.frames;
        if (videoFrames <= 0) {
            ofLogError("FrameCache") << "open(): invalid videoFrames (" << videoFrames << ") in " << dir;
            return false;
        }
        const int gop = m.hasGop ? m.gop : 60;
        if (gop < 1) {
            ofLogError("FrameCache") << "open(): invalid gop (" << gop << ") in " << dir;
            return false;
        }
        const double videoFps = m.hasVideoFps ? m.videoFps : m.fps;
        if (!std::isfinite(videoFps) || !(videoFps > 0.001) || !(videoFps < 1000.0)) {
            ofLogError("FrameCache") << "open(): invalid videoFps (" << videoFps << ") in " << dir;
            return false;
        }
        if ((m.hasVideoFpsNum && m.videoFpsNum <= 0) || (m.hasVideoFpsDen && m.videoFpsDen <= 0)) {
            ofLogError("FrameCache") << "open(): invalid videoFpsNum/Den (" << m.videoFpsNum << "/"
                                     << m.videoFpsDen << ") in " << dir;
            return false;
        }

        const fs::path    mp4Fs    = dirFs / "frames.mp4";
        const fs::path    vidxFs   = dirFs / "frames.vidx";
        const std::string mp4File  = pathutil::pathToUtf8(mp4Fs);
        const std::string vidxFile = pathutil::pathToUtf8(vidxFs);

        ec.clear();
        const bool mp4IsFile = fs::is_regular_file(mp4Fs, ec) && !ec;
        ec.clear();
        const std::uintmax_t mp4Bytes = mp4IsFile ? fs::file_size(mp4Fs, ec) : 0;
        if (!mp4IsFile || ec || mp4Bytes == 0) {
            ofLogError("FrameCache") << "open(): cannot stat non-empty frames.mp4 " << mp4File;
            return false;
        }

        std::vector<std::int32_t> vidx;
        std::vector<int>          v3Src;
        ec.clear();
        const bool hasVidx = fs::exists(vidxFs, ec);
        if (ec) {
            ofLogError("FrameCache") << "open(): cannot check frames.vidx " << vidxFile << " : " << ec.message();
            return false;
        }
        if (hasVidx) {
            ec.clear();
            const std::uintmax_t vidxExpect = static_cast<std::uintmax_t>(m.frames) * sizeof(std::int32_t);
            const std::uintmax_t vidxGot    = fs::file_size(vidxFs, ec);
            if (ec || vidxGot != vidxExpect) {
                ofLogError("FrameCache") << "open(): frames.vidx size mismatch (" << vidxGot << " != "
                                         << vidxExpect << ") in " << dir;
                return false;
            }
            vidx.resize(static_cast<std::size_t>(m.frames));
            std::ifstream vidxIn(vidxFs, std::ios::binary);
            if (!vidxIn) {
                ofLogError("FrameCache") << "open(): cannot read frames.vidx " << vidxFile;
                return false;
            }
            vidxIn.read(reinterpret_cast<char*>(vidx.data()), static_cast<std::streamsize>(vidxExpect));
            if (static_cast<std::uintmax_t>(vidxIn.gcount()) != vidxExpect) {
                ofLogError("FrameCache") << "open(): short read on frames.vidx " << vidxFile;
                return false;
            }

            std::vector<int> firstLogical(static_cast<std::size_t>(videoFrames), -1);
            v3Src.resize(static_cast<std::size_t>(m.frames));
            for (int i = 0; i < m.frames; ++i) {
                const std::int32_t vf = vidx[static_cast<std::size_t>(i)];
                if (vf < 0 || vf >= videoFrames) {
                    ofLogError("FrameCache") << "open(): frames.vidx[" << i << "]=" << vf
                                             << " out of range [0, " << videoFrames << ") in " << dir;
                    return false;
                }
                int& first = firstLogical[static_cast<std::size_t>(vf)];
                if (first < 0) first = i;
                v3Src[static_cast<std::size_t>(i)] = first;
            }
        } else if (videoFrames != m.frames) {
            ofLogError("FrameCache") << "open(): frames.vidx absent but videoFrames (" << videoFrames
                                     << ") != frames (" << m.frames << ") in " << dir;
            return false;
        }

        const int passNum = (m.hasVideoFpsNum && m.hasVideoFpsDen) ? m.videoFpsNum : 0;
        const int passDen = (m.hasVideoFpsNum && m.hasVideoFpsDen) ? m.videoFpsDen : 0;
        if (mp4Bytes < 24u) {
            ofLogError("FrameCache") << "open(): truncated v3 frames.mp4 " << mp4File;
            return false;
        }
        {
            char hdr[12]{};
            std::ifstream probe(mp4Fs, std::ios::binary);
            if (!probe || !probe.read(hdr, sizeof(hdr))) {
                ofLogError("FrameCache") << "open(): cannot read header of v3 frames.mp4 " << mp4File;
                return false;
            }
            const bool validBox = (std::memcmp(hdr + 4, "ftyp", 4) == 0) ||
                                  (std::memcmp(hdr + 4, "moov", 4) == 0) ||
                                  (std::memcmp(hdr + 4, "mdat", 4) == 0) ||
                                  (std::memcmp(hdr + 4, "wide", 4) == 0) ||
                                  (std::memcmp(hdr + 4, "free", 4) == 0);
            if (!validBox) {
                ofLogError("FrameCache") << "open(): invalid ISO-BMFF header in v3 frames.mp4 " << mp4File;
                return false;
            }
        }

        cacheDir_      = stripTrailingSep(pathutil::pathToUtf8(dirFs));
        framesFile_    = mp4File;
        src_           = m.src;
        formatVersion_ = kFormatVersionV3;
        width_         = m.w;
        height_        = m.h;
        frames_        = m.frames;
        fps_           = static_cast<float>(m.fps);
        frameBytes_    = static_cast<std::int64_t>(m.w) * static_cast<std::int64_t>(m.h) * 3;
        packBytes_     = static_cast<std::uint64_t>(mp4Bytes);
        v3VideoFrames_ = videoFrames;
        v3VideoFps_    = videoFps;
        v3Gop_         = gop;
        v3FpsNum_      = passNum;
        v3FpsDen_      = passDen;
        v3Vidx_        = std::move(vidx);
        v3SourceFrame_ = std::move(v3Src);
        mp4Reader_.reset();
        v3OpenFailed_  = false;
        opened_        = true;
        return true;
    }

    const fs::path       framesFs   = dirFs / "frames.bin";
    const std::string    framesFile = pathutil::pathToUtf8(framesFs);
    const std::uintmax_t expect     = static_cast<std::uintmax_t>(m.frames) *
                                  static_cast<std::uintmax_t>(m.w) *
                                  static_cast<std::uintmax_t>(m.h) * 3u;
    ec.clear();
    const std::uintmax_t got = fs::file_size(framesFs, ec);
    if (ec) {
        ofLogError("FrameCache") << "open(): cannot stat frames.bin " << framesFile << " : " << ec.message();
        return false;
    }
    if (got != expect) {
        ofLogError("FrameCache") << "open(): frames.bin size " << got << " != expected " << expect
                                 << " (incomplete cache, please rebuild(): " << dir << ")";
        return false;
    }

    cacheDir_      = stripTrailingSep(pathutil::pathToUtf8(dirFs));
    framesFile_    = framesFile;
    src_           = m.src;
    formatVersion_ = kFormatVersion;
    width_         = m.w;
    height_        = m.h;
    frames_        = m.frames;
    fps_           = static_cast<float>(m.fps);
    frameBytes_    = static_cast<std::int64_t>(m.w) * static_cast<std::int64_t>(m.h) * 3;
    packBytes_     = 0;
    opened_        = true;
#ifdef _WIN32
    openV1Mmap();
#endif
    return true;
}

bool FrameCache::build(const std::string& videoPath, const std::string& cacheDir) {
    reset();

    if (videoPath.empty() || cacheDir.empty()) {
        ofLogError("FrameCache") << "build(): videoPath / cacheDir must not be empty";
        return false;
    }

    const std::string dir = stripTrailingSep(cacheDir);
    fs::path          dirPath;
    fs::path          videoFs;
    if (!pathutil::makeFsPath(dir, dirPath) || !pathutil::makeFsPath(videoPath, videoFs)) {
        ofLogError("FrameCache") << "build(): invalid path encoding";
        return false;
    }
    std::error_code   ec;

    // Reuse valid existing cache (Stage 0 output is single source of truth per ADR-0003;
    // repeated build() should not re-decode). Skip probe if meta is missing so the first
    // build() does not log a spurious "directory not found" error.
    const fs::path metaFile = dirPath / "meta.json";
    const bool hasMeta = fs::is_directory(dirPath, ec) && !ec && fs::is_regular_file(metaFile, ec) && !ec;
    ec.clear();
    if (hasMeta) {
        if (open(cacheDir)) {
            ofLogNotice("FrameCache") << "build(): reusing existing cache " << cacheDir_ << " (" << frames_
                                      << " frames), skipping decode";
            return true;
        }
        ofLogNotice("FrameCache") << "build(): existing cache invalid (see reason above), re-decoding " << dir;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Open and validate the source video BEFORE creating cacheDir so missing or corrupt
    // inputs never leak empty cache/<stem>/ directories.
    VideoDecoder dec;
    if (!dec.open(videoPath)) {
        ofLogError("FrameCache") << "build(): failed to open video " << videoPath;
        return false;
    }

    const double fps = dec.info().fps;
    if (!(fps > 0.001 && fps < 1000.0)) {
        ofLogError("FrameCache") << "build(): invalid container fps (" << fps
                                 << "); refusing to build cache without valid frame timestamps";
        return false;
    }
    const long long reportedFrames = dec.info().reportedFrames;
    const std::uint64_t estRawBytes =
        (reportedFrames > 0 && dec.info().width > 0 && dec.info().height > 0)
            ? static_cast<std::uint64_t>(reportedFrames) *
                  static_cast<std::uint64_t>(dec.info().width) *
                  static_cast<std::uint64_t>(dec.info().height) * 3ull
            : 0ull;
    constexpr std::uint64_t kMaxRawCacheBytes = 16ull * 1024ull * 1024ull * 1024ull;
    if (reportedFrames > 15000 || estRawBytes > kMaxRawCacheBytes) {
        dec.close();
        ofLogNotice("FrameCache") << "build(): large clip (" << reportedFrames
                                  << " frames); switching automatically to disk-safe v2 jpeg_pack";
        return buildJpegPack(videoPath, cacheDir, 0);
    }

    ec.clear();
    const bool dirExistedBefore = fs::exists(dirPath, ec) && !ec;
    ec.clear();
    fs::create_directories(dirPath, ec);
    if (ec) {
        ofLogError("FrameCache") << "build(): create_directories failed for " << dir << " : " << ec.message();
        return false;
    }

    const fs::path framesFinal = dirPath / "frames.bin";
    const fs::path framesTmp   = dirPath / "frames.bin.tmp";

    // Remove stale meta first: if decoding aborts mid-way, callers see "no cache"
    // rather than "old meta + new partial frames". Same for frames.bin.tmp.
    fs::remove(metaFile, ec);
    ec.clear();
    fs::remove(framesTmp, ec);
    ec.clear();

    std::vector<char> ioBuf(256u * 1024u);
    std::ofstream out;
    out.rdbuf()->pubsetbuf(ioBuf.data(), static_cast<std::streamsize>(ioBuf.size()));
    out.open(framesTmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        ofLogError("FrameCache") << "build(): cannot open for writing: " << pathutil::pathToUtf8(framesTmp);
        if (!dirExistedBefore) {
            std::error_code e2;
            if (fs::is_empty(dirPath, e2) && !e2) fs::remove(dirPath, e2);
        }
        return false;
    }

    int  frames   = 0;
    int  w        = 0;
    int  h        = 0;
    bool aborted  = false;
    std::string abortWhy;

    ofPixels frame;
    for (;;) {
        if (!dec.next(frame)) break;

        const int fw = static_cast<int>(frame.getWidth());
        const int fh = static_cast<int>(frame.getHeight());
        if (fw <= 0 || fh <= 0 || frame.getNumChannels() != 3) {
            aborted  = true;
            abortWhy = "decoded frame has invalid dimensions or channel count";
            break;
        }
        if (frames == 0) {
            w = fw;
            h = fh;
        } else if (fw != w || fh != h) {
            aborted  = true;
            abortWhy = "frame dimensions changed mid-stream";
            break;
        }

        const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
        out.write(reinterpret_cast<const char*>(frame.getData()), static_cast<std::streamsize>(bytes));
        if (!out) {
            aborted  = true;
            abortWhy = "failed writing frames.bin (disk full or permission denied)";
            break;
        }
        ++frames;

        if ((frames % 300) == 0) {
            ofLogNotice("FrameCache") << "  ... wrote " << frames << " frames";
        }
    }

    out.flush();
    if (!out && !aborted) {
        aborted  = true;
        abortWhy = "failed flushing frames.bin";
    }
    out.close();

    const auto fail = [&](const std::string& why) {
        ofLogError("FrameCache") << "build(): " << why << " (partial output discarded)";
        std::error_code e2;
        fs::remove(framesTmp, e2);
        e2.clear();
        if (!dirExistedBefore && fs::is_empty(dirPath, e2) && !e2) {
            fs::remove(dirPath, e2);
        }
        return false;
    };

    if (aborted) return fail(abortWhy);
    if (dec.hadError()) return fail("decoder reported an error mid-stream");
    if (frames <= 0) return fail("zero frames decoded");
    if (frames != dec.framesRead()) return fail("written frame count does not match decoded count");

    // Container-reported frame counts are estimates (MSMF infers from bitrate/duration); sequential count is exact.
    if (reportedFrames > 0) {
        const long long diff  = frames > reportedFrames ? frames - reportedFrames : reportedFrames - frames;
        const long long slack = std::max<long long>(2LL, reportedFrames / 1000);
        if (diff > slack) {
            ofLogWarning("FrameCache") << "build(): sequential decode yielded " << frames << " frames, container reported "
                                       << reportedFrames << " (diff " << diff << "); using sequential count";
        }
    }

    std::string replaceErr;
    if (!atomicReplaceFile(framesTmp, framesFinal, replaceErr)) {
        ofLogError("FrameCache") << "build(): replace failed " << pathutil::pathToUtf8(framesTmp) << " -> "
                                 << pathutil::pathToUtf8(framesFinal) << " : " << replaceErr;
        fs::remove(framesTmp, ec);
        return false;
    }

    // Re-verify file size on disk after rename to catch truncated writes.
    ec.clear();
    const std::uintmax_t expect = static_cast<std::uintmax_t>(frames) *
                                  static_cast<std::uintmax_t>(w) * static_cast<std::uintmax_t>(h) * 3u;
    const std::uintmax_t got = fs::file_size(framesFinal, ec);
    if (ec || got != expect) {
        ofLogError("FrameCache") << "build(): frames.bin size " << got << " != expected " << expect;
        fs::remove(framesFinal, ec);
        return false;
    }

    Meta m;
    m.version = kFormatVersion;
    m.w       = w;
    m.h       = h;
    m.fps     = fps;
    m.frames  = frames;
    m.src     = pathutil::pathToUtf8(videoFs.filename());
    if (!writeMeta(pathutil::pathToUtf8(metaFile), m)) {
        std::error_code e2;
        fs::remove(framesFinal, e2);
        return false;
    }

    cacheDir_   = stripTrailingSep(pathutil::pathToUtf8(dirPath));
    framesFile_ = pathutil::pathToUtf8(framesFinal);
    src_        = m.src;
    width_      = w;
    height_     = h;
    frames_     = frames;
    fps_        = static_cast<float>(fps);
    frameBytes_ = static_cast<std::int64_t>(w) * static_cast<std::int64_t>(h) * 3;
    opened_     = true;

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mb  = static_cast<double>(expect) / (1024.0 * 1024.0);
    ofLogNotice("FrameCache") << "build(): " << frames << " frames " << w << "x" << h << " @" << fps << "fps -> "
                              << framesFile_ << "  " << mb << " MB  in " << sec << " s ("
                              << (sec > 0.0 ? frames / sec : 0.0) << " fps)";
    return true;
}

// buildJpegPack (v2 disk-safe indexed JPEG stream)
bool FrameCache::buildJpegPack(const std::string& videoPath, const std::string& cacheDir, int stride) {
    reset();
    if (videoPath.empty() || cacheDir.empty()) {
        ofLogError("FrameCache") << "buildJpegPack(): videoPath / cacheDir must not be empty";
        return false;
    }

    const std::string dir = stripTrailingSep(cacheDir);
    fs::path          dirPath;
    fs::path          videoFs;
    if (!pathutil::makeFsPath(dir, dirPath) || !pathutil::makeFsPath(videoPath, videoFs)) {
        ofLogError("FrameCache") << "buildJpegPack(): invalid path encoding";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Validate video readability before creating cacheDir so missing videos never leak empty directories.
    VideoDecoder dec;
    if (!dec.open(videoPath)) {
        ofLogError("FrameCache") << "buildJpegPack(): failed to open video " << videoPath;
        return false;
    }
    const double fps = dec.info().fps;
    if (!(fps > 0.001 && fps < 1000.0)) {
        ofLogError("FrameCache") << "buildJpegPack(): invalid fps (" << fps << ")";
        return false;
    }
    const int useStride = (stride > 0) ? stride : (fps >= 45.0 ? 2 : 1);

    std::error_code ec;
    const bool dirExistedBefore = fs::exists(dirPath, ec) && !ec;
    ec.clear();
    fs::create_directories(dirPath, ec);
    if (ec) {
        ofLogError("FrameCache") << "buildJpegPack(): create_directories failed for " << dir << " : " << ec.message();
        return false;
    }

    const fs::path metaFile  = dirPath / "meta.json";
    const fs::path mjpgFinal = dirPath / "frames.mjpg";
    const fs::path mjpgTmp   = dirPath / "frames.mjpg.tmp";
    const fs::path idxFinal  = dirPath / "frames.idx";
    const fs::path idxTmp    = dirPath / "frames.idx.tmp";
    fs::remove(metaFile, ec); ec.clear();
    fs::remove(mjpgTmp, ec);  ec.clear();
    fs::remove(idxTmp, ec);   ec.clear();

    std::ofstream packOut(mjpgTmp, std::ios::binary | std::ios::trunc);
    if (!packOut) {
        ofLogError("FrameCache") << "buildJpegPack(): cannot open " << pathutil::pathToUtf8(mjpgTmp);
        if (!dirExistedBefore) {
            std::error_code e2;
            if (fs::is_empty(dirPath, e2) && !e2) fs::remove(dirPath, e2);
        }
        return false;
    }

    std::vector<JpegIndexEntry> idxEntries;
    if (dec.info().reportedFrames > 0) {
        constexpr long long kMaxInitialReserve = 1000000LL;
        idxEntries.reserve(static_cast<std::size_t>(std::min(dec.info().reportedFrames, kMaxInitialReserve)));
    }

    ofBuffer       jpgBuf;
    std::uint64_t  curOffset = 0;
    JpegIndexEntry lastEntry{};
    int            frames  = 0;
    int            w       = 0;
    int            h       = 0;
    bool           aborted = false;
    std::string    abortWhy;
    ofPixels       frame;

    constexpr std::uint64_t kMaxPackBytes = 5500ull * 1024ull * 1024ull;
    for (;;) {
        if (!dec.next(frame)) break;
        const int fw = static_cast<int>(frame.getWidth());
        const int fh = static_cast<int>(frame.getHeight());
        if (fw <= 0 || fh <= 0 || frame.getNumChannels() != 3) {
            aborted = true; abortWhy = "invalid decoded frame"; break;
        }
        if (frames == 0) { w = fw; h = fh; }
        else if (fw != w || fh != h) { aborted = true; abortWhy = "dimensions changed mid-stream"; break; }

        if (frames == 0 || (frames % useStride) == 0) {
            jpgBuf.clear();
            if (!ofSaveImage(frame, jpgBuf, OF_IMAGE_FORMAT_JPEG, OF_IMAGE_QUALITY_HIGH) ||
                jpgBuf.size() == 0) {
                aborted = true; abortWhy = "JPEG encode failed"; break;
            }
            if (curOffset + jpgBuf.size() > kMaxPackBytes) {
                aborted = true; abortWhy = "frames.mjpg exceeded 5.5 GiB safety cap"; break;
            }
            packOut.write(jpgBuf.getData(), static_cast<std::streamsize>(jpgBuf.size()));
            if (!packOut) { aborted = true; abortWhy = "write frames.mjpg failed"; break; }
            lastEntry.offset = curOffset;
            lastEntry.size   = static_cast<std::uint32_t>(jpgBuf.size());
            lastEntry.flags  = 1u;
            curOffset       += static_cast<std::uint64_t>(jpgBuf.size());
        }
        idxEntries.push_back(lastEntry);
        ++frames;
    }

    packOut.flush();
    if (!packOut && !aborted) { aborted = true; abortWhy = "flush frames.mjpg failed"; }
    packOut.close();

    auto cleanupTmp = [&]() {
        std::error_code e2;
        fs::remove(mjpgTmp, e2);
        fs::remove(idxTmp, e2);
        e2.clear();
        if (!dirExistedBefore && fs::is_empty(dirPath, e2) && !e2) {
            fs::remove(dirPath, e2);
        }
    };
    if (aborted || dec.hadError() || frames <= 0) {
        cleanupTmp();
        ofLogError("FrameCache") << "buildJpegPack(): " << (aborted ? abortWhy : "decode failed");
        return false;
    }

    {
        std::ofstream idxOut(idxTmp, std::ios::binary | std::ios::trunc);
        if (!idxOut) {
            cleanupTmp();
            return false;
        }
        idxOut.write(reinterpret_cast<const char*>(idxEntries.data()),
                     static_cast<std::streamsize>(idxEntries.size() * sizeof(JpegIndexEntry)));
        idxOut.flush();
        if (!idxOut) {
            cleanupTmp();
            return false;
        }
    }

    std::string repErr;
    if (!atomicReplaceFile(mjpgTmp, mjpgFinal, repErr) || !atomicReplaceFile(idxTmp, idxFinal, repErr)) {
        cleanupTmp();
        ofLogError("FrameCache") << "buildJpegPack(): atomic replace failed: " << repErr;
        return false;
    }

    Meta m;
    m.version = kFormatVersionV2;
    m.mode    = "jpeg_pack";
    m.w       = w;
    m.h       = h;
    m.fps     = fps;
    m.frames  = frames;
    m.src     = pathutil::pathToUtf8(videoFs.filename());
    if (!writeMeta(pathutil::pathToUtf8(metaFile), m)) {
        return false;
    }

    cacheDir_      = stripTrailingSep(pathutil::pathToUtf8(dirPath));
    framesFile_    = pathutil::pathToUtf8(mjpgFinal);
    src_           = m.src;
    formatVersion_ = kFormatVersionV2;
    width_         = w;
    height_        = h;
    frames_        = frames;
    fps_           = static_cast<float>(fps);
    frameBytes_    = static_cast<std::int64_t>(w) * static_cast<std::int64_t>(h) * 3;
    packBytes_     = curOffset;
    jpegIndex_     = std::move(idxEntries);
    rebuildJpegSourceFrames();
    opened_        = true;

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ofLogNotice("FrameCache") << "buildJpegPack(): " << frames << " frames (stride=" << useStride << ") "
                              << w << "x" << h << " -> " << (static_cast<double>(curOffset) / (1024.0 * 1024.0))
                              << " MB in " << sec << " s";
    return true;
}

// decodeJpegToLruLocked (caller must hold seqReadMutex_)
const unsigned char* FrameCache::decodeJpegToLruLocked(std::uint64_t offset, std::uint32_t size) const {
    for (JpegLruSlot& slot : jpegLru_) {
        if (slot.offset == offset && slot.rgb.size() == static_cast<std::size_t>(frameBytes_)) {
            slot.stamp = ++jpegLruClock_;
            return slot.rgb.data();
        }
    }

    JpegLruSlot* victim = &jpegLru_[0];
    for (JpegLruSlot& slot : jpegLru_) {
        if (slot.offset == std::numeric_limits<std::uint64_t>::max()) {
            victim = &slot;
            break;
        }
        if (slot.stamp < victim->stamp) victim = &slot;
    }

    jpegReadBuf_.resize(static_cast<std::size_t>(size));
#ifdef _WIN32
    if (!readAtOffsetWin32(seqReadHandle_, framesFile_, FILE_FLAG_RANDOM_ACCESS, offset,
                           jpegReadBuf_.data(), static_cast<std::uint64_t>(size))) {
        ofLogError("FrameCache") << "decodeJpegToLruLocked(): Win32 read failed at offset=" << offset
                                 << " size=" << size;
        return nullptr;
    }
#else
    if (!seqReadStream_.is_open()) {
        seqReadStream_.clear();
        seqReadStream_.open(framesFile_, std::ios::binary);
        if (!seqReadStream_) return nullptr;
    }
    seqReadStream_.clear();
    seqReadStream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!seqReadStream_) { seqReadStream_.close(); return nullptr; }
    seqReadStream_.read(reinterpret_cast<char*>(jpegReadBuf_.data()), static_cast<std::streamsize>(size));
    if (static_cast<std::uint32_t>(seqReadStream_.gcount()) != size) {
        seqReadStream_.close();
        return nullptr;
    }
#endif

    ofBuffer encoded(reinterpret_cast<const char*>(jpegReadBuf_.data()), static_cast<std::size_t>(size));
    ofPixels decoded;
    if (!ofLoadImage(decoded, encoded)) {
        ofLogError("FrameCache") << "decodeJpegToLruLocked(): JPEG decode failed at offset=" << offset
                                 << " size=" << size;
        return nullptr;
    }
    if (decoded.getNumChannels() != 3u || decoded.getPixelFormat() != OF_PIXELS_RGB) {
        decoded.setImageType(OF_IMAGE_COLOR);
    }
    if (static_cast<int>(decoded.getWidth()) != width_ ||
        static_cast<int>(decoded.getHeight()) != height_ ||
        decoded.getNumChannels() != 3u ||
        decoded.size() != static_cast<std::size_t>(frameBytes_)) {
        ofLogError("FrameCache") << "decodeJpegToLruLocked(): decoded size mismatch "
                                 << decoded.getWidth() << "x" << decoded.getHeight();
        return nullptr;
    }

    victim->rgb.resize(static_cast<std::size_t>(frameBytes_));
    std::memcpy(victim->rgb.data(), decoded.getData(), static_cast<std::size_t>(frameBytes_));
    victim->offset = offset;
    victim->stamp  = ++jpegLruClock_;
    return victim->rgb.data();
}

bool FrameCache::readFrame(int index, ofPixels& out) const {
    if (!opened_ || frames_ <= 0 || frameBytes_ <= 0) return false;
    if (index < 0 || index >= frames_) {
        // Out-of-bounds is a caller bug, but should neither spam logs nor crash.
        ofLogVerbose("FrameCache") << "readFrame(): index out of range " << index << " (total " << frames_ << " frames)";
        return false;
    }

    if (static_cast<int>(out.getWidth()) != width_ || static_cast<int>(out.getHeight()) != height_ ||
        out.getNumChannels() != 3 || out.getPixelFormat() != OF_PIXELS_RGB) {
        out.allocate(width_, height_, OF_PIXELS_RGB);
    }

#ifdef _WIN32
    if (formatVersion_ == kFormatVersion && v1MapPtr_ != nullptr) {
        const std::uint64_t offset = static_cast<std::uint64_t>(index) * static_cast<std::uint64_t>(frameBytes_);
        const std::uint64_t len    = static_cast<std::uint64_t>(frameBytes_);
        if (offset <= v1MapBytes_ && len <= v1MapBytes_ - offset) {
            std::memcpy(out.getData(), v1MapPtr_ + static_cast<std::size_t>(offset),
                        static_cast<std::size_t>(len));
            return true;
        }
    }
#endif

    // Reuse persistent sequential handle/stream under seqReadMutex_ so full-frame playback does not contend with random row reads.
    std::lock_guard<std::mutex> lk(seqReadMutex_);
    if (formatVersion_ == kFormatVersionV3) {
        if (!ensureMp4ReaderLocked()) return false;
        const int videoIdx = v3Vidx_.empty()
            ? index
            : static_cast<int>(v3Vidx_[static_cast<std::size_t>(index)]);
        return mp4Reader_->readVideoFrame(videoIdx, out);
    }
    if (formatVersion_ == kFormatVersionV2) {
        if (static_cast<std::size_t>(index) >= jpegIndex_.size()) return false;
        const JpegIndexEntry& e = jpegIndex_[static_cast<std::size_t>(index)];
        const unsigned char* rgb = decodeJpegToLruLocked(e.offset, e.size);
        if (!rgb) return false;
        std::memcpy(out.getData(), rgb, static_cast<std::size_t>(frameBytes_));
        return true;
    }
    const std::uint64_t offset = static_cast<std::uint64_t>(index) * static_cast<std::uint64_t>(frameBytes_);
#ifdef _WIN32
    if (!readAtOffsetWin32(seqReadHandle_, framesFile_, FILE_FLAG_SEQUENTIAL_SCAN, offset, out.getData(),
                           static_cast<std::uint64_t>(frameBytes_))) {
        ofLogError("FrameCache") << "readFrame(): failed to read frame " << index
                                 << " from " << framesFile_;
        return false;
    }
    return true;
#else
    if (!seqReadStream_.is_open()) {
        seqReadStream_.clear();
        seqReadStream_.open(framesFile_, std::ios::binary);
        if (!seqReadStream_) {
            ofLogError("FrameCache") << "readFrame(): failed to open " << framesFile_;
            return false;
        }
    }

    seqReadStream_.clear();
    seqReadStream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!seqReadStream_) {
        seqReadStream_.close();
        ofLogError("FrameCache") << "readFrame(): seekg failed at offset=" << offset;
        return false;
    }

    seqReadStream_.read(reinterpret_cast<char*>(out.getData()), static_cast<std::streamsize>(frameBytes_));
    if (seqReadStream_.gcount() != static_cast<std::streamsize>(frameBytes_)) {
        const auto got = seqReadStream_.gcount();
        seqReadStream_.close();
        ofLogError("FrameCache") << "readFrame(): short read on frame " << index << " (gcount=" << got << " / "
                                 << frameBytes_ << ")";
        return false;
    }
    return true;
#endif
}

bool FrameCache::readFrameRows(int index, int y0, int y1, unsigned char* dst) const {
    if (!opened_ || frames_ <= 0 || frameBytes_ <= 0 || dst == nullptr) return false;
    if (index < 0 || index >= frames_ || y0 < 0 || y1 <= y0 || y1 > height_) return false;

    const std::uint64_t rowBytes = static_cast<std::uint64_t>(width_) * 3u;
    const std::uint64_t bytes = static_cast<std::uint64_t>(y1 - y0) * rowBytes;
    if (formatVersion_ == kFormatVersionV3) {
        std::lock_guard<std::mutex> lk(seqReadMutex_);
        if (!ensureMp4ReaderLocked()) return false;
        const int videoIdx = v3Vidx_.empty()
            ? index
            : static_cast<int>(v3Vidx_[static_cast<std::size_t>(index)]);
        return mp4Reader_->readVideoFrameRows(videoIdx, y0, y1, dst);
    }
    if (formatVersion_ == kFormatVersionV2) {
        std::lock_guard<std::mutex> lk(seqReadMutex_);
        if (static_cast<std::size_t>(index) >= jpegIndex_.size()) return false;
        const JpegIndexEntry& e = jpegIndex_[static_cast<std::size_t>(index)];
        const unsigned char* rgb = decodeJpegToLruLocked(e.offset, e.size);
        if (!rgb) return false;
        std::memcpy(dst, rgb + static_cast<std::size_t>(y0) * static_cast<std::size_t>(rowBytes),
                    static_cast<std::size_t>(bytes));
        return true;
    }
    const std::uint64_t offset = static_cast<std::uint64_t>(index) * static_cast<std::uint64_t>(frameBytes_) +
                                 static_cast<std::uint64_t>(y0) * rowBytes;
#ifdef _WIN32
    if (v1MapPtr_ != nullptr && offset <= v1MapBytes_ && bytes <= v1MapBytes_ - offset) {
        std::memcpy(dst, v1MapPtr_ + static_cast<std::size_t>(offset), static_cast<std::size_t>(bytes));
        return true;
    }
#endif

    std::lock_guard<std::mutex> lk(rndReadMutex_);
#ifdef _WIN32
    return readAtOffsetWin32(rndReadHandle_, framesFile_, FILE_FLAG_RANDOM_ACCESS, offset, dst, bytes);
#else
    if (!rndReadStream_.is_open()) {
        rndReadStream_.clear();
        rndReadStream_.open(framesFile_, std::ios::binary);
        if (!rndReadStream_) {
            ofLogError("FrameCache") << "readFrameRows(): failed to open " << framesFile_;
            return false;
        }
    }

    rndReadStream_.clear();
    rndReadStream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!rndReadStream_) {
        rndReadStream_.close();
        return false;
    }

    rndReadStream_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    if (rndReadStream_.gcount() != static_cast<std::streamsize>(bytes)) {
        rndReadStream_.close();
        return false;
    }
    return true;
#endif
}

} // namespace bv
