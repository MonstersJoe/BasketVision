#include "app/JsonSaxUtil.h"

#include "core/PathUtil.h"
#include "ofFileUtils.h"

#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

#ifdef __AVX2__
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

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
namespace sax {
namespace {

inline bool isJsonWs(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

inline int hexDigit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

void appendCodepointUtf8(std::string& out, std::uint32_t cp) {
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

std::filesystem::path dataRootPath() {
    try {
        return ofToDataPathFS(std::filesystem::path{}, true);
    } catch (...) {
        std::error_code ec;
        const auto cwd = std::filesystem::current_path(ec);
        return ec ? std::filesystem::path("data") : (cwd / "data");
    }
}

bool parseHex4(const char*& p, const char* end, std::uint32_t& out) {
    if (end - p < 4) return false;
    std::uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
        const int d = hexDigit(p[i]);
        if (d < 0) return false;
        val = (val << 4) | static_cast<std::uint32_t>(d);
    }
    p += 4;
    out = val;
    return true;
}

class FastJsonParser {
public:
    FastJsonParser(std::string_view input, FastSaxHandler& handler)
        : begin_(input.data()), p_(input.data()), end_(input.data() + input.size()), handler_(handler) {}

    bool parse() {
        // Optional UTF-8 BOM
        if (end_ - p_ >= 3 &&
            static_cast<unsigned char>(p_[0]) == 0xEFu &&
            static_cast<unsigned char>(p_[1]) == 0xBBu &&
            static_cast<unsigned char>(p_[2]) == 0xBFu) {
            p_ += 3;
        }

        Expect expect = Expect::Value;
        while (expect != Expect::Done) {
            skipWs();
            if (p_ == end_) return fail("unexpected end of JSON input");

            switch (expect) {
                case Expect::KeyOrEndObj:
                    if (*p_ == '}') {
                        ++p_;
                        if (!handler_.end_object()) return fail("aborted in end_object");
                        expect = popContainer();
                        break;
                    }
                    [[fallthrough]];
                case Expect::Key: {
                    if (*p_ != '"') return fail("expected object key string");
                    std::string_view k;
                    if (!scanString(k)) return false;
                    if (!handler_.key(k)) return fail("aborted in key");
                    expect = Expect::Colon;
                    break;
                }
                case Expect::Colon:
                    if (*p_ != ':') return fail("expected ':' after key");
                    ++p_;
                    expect = Expect::Value;
                    break;

                case Expect::CommaOrEndObj:
                    if (*p_ == ',') {
                        ++p_;
                        expect = Expect::Key;
                    } else if (*p_ == '}') {
                        ++p_;
                        if (!handler_.end_object()) return fail("aborted in end_object");
                        expect = popContainer();
                    } else {
                        return fail("expected ',' or '}' in object");
                    }
                    break;

                case Expect::CommaOrEndArr:
                    if (*p_ == ',') {
                        ++p_;
                        expect = Expect::Value;
                    } else if (*p_ == ']') {
                        ++p_;
                        if (!handler_.end_array()) return fail("aborted in end_array");
                        expect = popContainer();
                    } else {
                        return fail("expected ',' or ']' in array");
                    }
                    break;

                case Expect::ValOrEndArr:
                    if (*p_ == ']') {
                        ++p_;
                        if (!handler_.end_array()) return fail("aborted in end_array");
                        expect = popContainer();
                        break;
                    }
                    [[fallthrough]];
                case Expect::Value:
                    if (!parseValue(expect)) return false;
                    break;

                case Expect::Done:
                    break;
            }
        }

        skipWs();
        if (p_ != end_) return fail("trailing characters after JSON value");
        return true;
    }

private:
    static constexpr std::size_t kMaxDepth = 64;
    enum class Container : std::uint8_t { Object, Array };
    enum class Expect : std::uint8_t {
        Value, ValOrEndArr, KeyOrEndObj, Key, Colon, CommaOrEndObj, CommaOrEndArr, Done
    };

    void skipWs() {
        while (p_ != end_ && isJsonWs(*p_)) ++p_;
    }

    Expect afterScalar() const {
        if (depth_ == 0) return Expect::Done;
        return stack_[depth_ - 1] == Container::Object ? Expect::CommaOrEndObj : Expect::CommaOrEndArr;
    }

    Expect popContainer() {
        --depth_;
        return afterScalar();
    }

    bool fail(const char* msg) {
        handler_.parse_error(static_cast<std::size_t>(p_ - begin_), msg);
        return false;
    }

    bool parseValue(Expect& expect) {
        const char c = *p_;
        if (c == '{') {
            if (depth_ >= kMaxDepth) return fail("max JSON nesting depth exceeded");
            ++p_;
            stack_[depth_++] = Container::Object;
            if (!handler_.start_object()) return fail("aborted in start_object");
            expect = Expect::KeyOrEndObj;
            return true;
        }
        if (c == '[') {
            if (depth_ >= kMaxDepth) return fail("max JSON nesting depth exceeded");
            ++p_;
            stack_[depth_++] = Container::Array;
            if (!handler_.start_array()) return fail("aborted in start_array");
            expect = Expect::ValOrEndArr;
            return true;
        }
        if (c == '"') {
            std::string_view sv;
            if (!scanString(sv)) return false;
            if (!handler_.string_val(sv)) return fail("aborted in string");
            expect = afterScalar();
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (!scanNumber()) return false;
            expect = afterScalar();
            return true;
        }
        if (c == 't') {
            if (end_ - p_ < 4 || std::memcmp(p_, "true", 4) != 0) return fail("invalid literal");
            p_ += 4;
            if (!handler_.boolean(true)) return fail("aborted in boolean");
            expect = afterScalar();
            return true;
        }
        if (c == 'f') {
            if (end_ - p_ < 5 || std::memcmp(p_, "false", 5) != 0) return fail("invalid literal");
            p_ += 5;
            if (!handler_.boolean(false)) return fail("aborted in boolean");
            expect = afterScalar();
            return true;
        }
        if (c == 'n') {
            if (end_ - p_ < 4 || std::memcmp(p_, "null", 4) != 0) return fail("invalid literal");
            p_ += 4;
            if (!handler_.null()) return fail("aborted in null");
            expect = afterScalar();
            return true;
        }
        return fail("unexpected token");
    }

    bool scanString(std::string_view& out) {
        ++p_; // skip opening '"'
        const char* start = p_;
#ifdef __AVX2__
        const __m256i vQuote = _mm256_set1_epi8('"');
        const __m256i vSlash = _mm256_set1_epi8('\\');
        const __m256i vCtrl  = _mm256_set1_epi8(0x20);
        while (end_ - p_ >= 32) {
            const __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p_));
            const __m256i eqQ   = _mm256_cmpeq_epi8(chunk, vQuote);
            const __m256i eqS   = _mm256_cmpeq_epi8(chunk, vSlash);
            const __m256i bad   = _mm256_cmpgt_epi8(vCtrl, chunk);
            const __m256i stop  = _mm256_or_si256(_mm256_or_si256(eqQ, eqS), bad);
            const unsigned int mask = static_cast<unsigned int>(_mm256_movemask_epi8(stop));
            if (mask == 0u) {
                p_ += 32;
                continue;
            }
            unsigned long idx = 0;
#ifdef _MSC_VER
            _BitScanForward(&idx, mask);
#else
            idx = static_cast<unsigned long>(__builtin_ctz(mask));
#endif
            p_ += idx;
            const auto uc = static_cast<unsigned char>(*p_);
            if (uc == '"') {
                out = std::string_view(start, static_cast<std::size_t>(p_ - start));
                ++p_;
                return true;
            }
            if (uc == '\\') {
                return scanEscapedString(start, out);
            }
            if (uc < 0x20u) return fail("unescaped control character in string");
            if (!pathutil::advanceValidUtf8(p_, end_)) {
                return fail("invalid UTF-8 sequence in string");
            }
        }
#endif
        while (p_ != end_) {
            const auto uc = static_cast<unsigned char>(*p_);
            if (uc == '"') {
                out = std::string_view(start, static_cast<std::size_t>(p_ - start));
                ++p_;
                return true;
            }
            if (uc == '\\') {
                return scanEscapedString(start, out);
            }
            if (uc < 0x20u) return fail("unescaped control character in string");
            if (uc < 0x80u) {
                ++p_;
            } else if (!pathutil::advanceValidUtf8(p_, end_)) {
                return fail("invalid UTF-8 sequence in string");
            }
        }
        return fail("unterminated string");
    }

    bool scanEscapedString(const char* prefixStart, std::string_view& out) {
        scratch_.assign(prefixStart, static_cast<std::size_t>(p_ - prefixStart));
        while (p_ != end_) {
            const auto uc = static_cast<unsigned char>(*p_);
            if (uc == '"') {
                ++p_;
                out = scratch_;
                return true;
            }
            if (uc == '\\') {
                ++p_;
                if (p_ == end_) return fail("unterminated escape sequence");
                const char esc = *p_++;
                switch (esc) {
                    case '"':  scratch_.push_back('"'); break;
                    case '\\': scratch_.push_back('\\'); break;
                    case '/':  scratch_.push_back('/'); break;
                    case 'b':  scratch_.push_back('\b'); break;
                    case 'f':  scratch_.push_back('\f'); break;
                    case 'n':  scratch_.push_back('\n'); break;
                    case 'r':  scratch_.push_back('\r'); break;
                    case 't':  scratch_.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t u1 = 0;
                        if (!parseHex4(p_, end_, u1)) return fail("invalid \\uXXXX escape");
                        if (u1 >= 0xDC00u && u1 <= 0xDFFFu) return fail("unpaired low surrogate");
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            if (end_ - p_ < 6 || p_[0] != '\\' || p_[1] != 'u') {
                                return fail("missing low surrogate after high surrogate");
                            }
                            p_ += 2;
                            std::uint32_t u2 = 0;
                            if (!parseHex4(p_, end_, u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                                return fail("invalid low surrogate");
                            }
                            const std::uint32_t cp = 0x10000u + ((u1 - 0xD800u) << 10) + (u2 - 0xDC00u);
                            appendCodepointUtf8(scratch_, cp);
                        } else {
                            appendCodepointUtf8(scratch_, u1);
                        }
                        break;
                    }
                    default:
                        return fail("invalid escape character");
                }
            } else if (uc < 0x20u) {
                return fail("unescaped control character in string");
            } else if (uc < 0x80u) {
                scratch_.push_back(static_cast<char>(uc));
                ++p_;
            } else {
                const char* seqStart = p_;
                if (!pathutil::advanceValidUtf8(p_, end_)) return fail("invalid UTF-8 sequence in string");
                scratch_.append(seqStart, static_cast<std::size_t>(p_ - seqStart));
            }
        }
        return fail("unterminated string");
    }

    bool scanNumber() {
        const char* start = p_;
        const bool neg = (*p_ == '-');
        if (neg) {
            ++p_;
            if (p_ == end_) return fail("incomplete negative number");
        }
        std::uint64_t uacc = 0;
        int intDigits = 0;
        if (*p_ == '0') {
            ++p_;
            intDigits = 1;
            if (p_ != end_ && *p_ >= '0' && *p_ <= '9') return fail("leading zero in number");
        } else if (*p_ >= '1' && *p_ <= '9') {
            uacc = static_cast<std::uint64_t>(*p_ - '0');
            intDigits = 1;
            ++p_;
            while (p_ != end_ && *p_ >= '0' && *p_ <= '9') {
                if (intDigits < 19) {
                    uacc = uacc * 10u + static_cast<std::uint64_t>(*p_ - '0');
                }
                ++intDigits;
                ++p_;
            }
        } else {
            return fail("invalid number");
        }

        static constexpr std::uint64_t kMaxExactDoubleInt = (1ull << 53) - 1ull;
        static constexpr std::uint64_t kMaxExactDiv10     = kMaxExactDoubleInt / 10ull;
        static constexpr std::uint64_t kMaxExactMod10     = kMaxExactDoubleInt % 10ull;
        static constexpr double kExactPow10[23] = {
            1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
            1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
        };

        bool isFloat   = false;
        bool hasExp    = false;
        bool exactMant = (intDigits <= 16) && (uacc <= kMaxExactDoubleInt);
        std::uint64_t mant = exactMant ? uacc : 0ull;
        int fracDigits = 0;
        if (p_ != end_ && *p_ == '.') {
            isFloat = true;
            ++p_;
            if (p_ == end_ || *p_ < '0' || *p_ > '9') return fail("missing digit after decimal point");
            while (p_ != end_ && *p_ >= '0' && *p_ <= '9') {
                const auto d = static_cast<std::uint64_t>(*p_ - '0');
                if (exactMant) {
                    if (mant < kMaxExactDiv10 || (mant == kMaxExactDiv10 && d <= kMaxExactMod10)) {
                        mant = mant * 10ull + d;
                    } else {
                        exactMant = false;
                    }
                }
                ++fracDigits;
                ++p_;
            }
        }
        const char* expSignPtr = nullptr;
        if (p_ != end_ && (*p_ == 'e' || *p_ == 'E')) {
            isFloat = true;
            hasExp  = true;
            ++p_;
            if (p_ != end_ && (*p_ == '+' || *p_ == '-')) {
                expSignPtr = p_;
                ++p_;
            }
            if (p_ == end_ || *p_ < '0' || *p_ > '9') return fail("missing digit in exponent");
            while (p_ != end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }

        if (!isFloat) {
            if (intDigits <= 19) {
                if (!neg) {
                    return handler_.number_unsigned(uacc) ? true : fail("aborted in number_unsigned");
                }
                constexpr std::uint64_t kMaxNegMag =
                    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ull;
                if (uacc < kMaxNegMag) {
                    return handler_.number_integer(-static_cast<std::int64_t>(uacc))
                               ? true : fail("aborted in number_integer");
                }
                if (uacc == kMaxNegMag) {
                    return handler_.number_integer(std::numeric_limits<std::int64_t>::min())
                               ? true : fail("aborted in number_integer");
                }
            } else if (neg) {
                std::int64_t iv = 0;
                const auto [ptr, ec] = std::from_chars(start, p_, iv);
                if (ec == std::errc{} && ptr == p_) {
                    return handler_.number_integer(iv) ? true : fail("aborted in number_integer");
                }
            } else {
                std::uint64_t uv = 0;
                const auto [ptr, ec] = std::from_chars(start, p_, uv);
                if (ec == std::errc{} && ptr == p_) {
                    return handler_.number_unsigned(uv) ? true : fail("aborted in number_unsigned");
                }
            }
        } else if (!hasExp && exactMant) {
            // Clinger's exact IEEE-754 fast path: integers < 2^53 and 10^0..10^22 are both exact in
            // binary64, so a single round-to-nearest-even division is 0-ULP identical to std::from_chars.
            if (mant == 0ull) {
                return handler_.number_float(neg ? -0.0 : 0.0) ? true : fail("aborted in number_float");
            }
            if (fracDigits <= 22) {
                double dv = static_cast<double>(mant) / kExactPow10[fracDigits];
                if (neg) dv = -dv;
                return handler_.number_float(dv) ? true : fail("aborted in number_float");
            }
        }

        double dv = std::numeric_limits<double>::quiet_NaN();
        const auto [ptr, ec] = std::from_chars(start, p_, dv);
        if (ptr != p_) return fail("malformed float");
        if (ec == std::errc::result_out_of_range) {
            // Underflow to +/-0.0 (or subnormal) is valid in IEEE-754 JSON; overflow is rejected portably
            // even on standard libraries that leave `dv` unmodified on result_out_of_range.
            const bool isUnderflow = (std::isfinite(dv) && std::abs(dv) <= std::numeric_limits<double>::min()) ||
                                     (std::isnan(dv) && expSignPtr != nullptr && *expSignPtr == '-');
            if (!isUnderflow) return fail("number out of range");
            if (!std::isfinite(dv)) dv = neg ? -0.0 : 0.0;
        } else if (ec != std::errc{} || !std::isfinite(dv)) {
            return fail("invalid float");
        }
        if (!std::isfinite(dv)) return fail("non-finite float");
        return handler_.number_float(dv) ? true : fail("aborted in number_float");
    }

    const char* begin_ = nullptr;
    const char* p_     = nullptr;
    const char* end_   = nullptr;
    FastSaxHandler& handler_;
    std::array<Container, kMaxDepth> stack_{};
    std::size_t depth_ = 0;
    std::string scratch_;
};

bool statRegularFile(const std::filesystem::path& cand, FileFingerprint& fp) {
    fp = FileFingerprint{};
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!::GetFileAttributesExW(cand.wstring().c_str(), GetFileExInfoStandard, &fad)) {
        return false;
    }
    if ((fad.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) return false;
    fp.size = (static_cast<std::uint64_t>(fad.nFileSizeHigh) << 32) |
              static_cast<std::uint64_t>(fad.nFileSizeLow);
    fp.mtimeTicks = (static_cast<std::uint64_t>(fad.ftLastWriteTime.dwHighDateTime) << 32) |
                    static_cast<std::uint64_t>(fad.ftLastWriteTime.dwLowDateTime);
    fp.valid = true;
    return true;
#else
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cand, ec) || ec) return false;
    const auto sz = std::filesystem::file_size(cand, ec);
    if (ec) return false;
    const auto wt = std::filesystem::last_write_time(cand, ec);
    if (ec) return false;
    fp.size       = static_cast<std::uint64_t>(sz);
    fp.mtimeTicks = static_cast<std::uint64_t>(wt.time_since_epoch().count());
    fp.valid      = true;
    return true;
#endif
}

} // namespace

bool MappedReadOnlyFile::open(const std::filesystem::path& path) {
    close();
#ifdef _WIN32
    HANDLE hFile = ::CreateFileW(path.wstring().c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_DELETE,
                                 nullptr, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER liSize{};
    if (!::GetFileSizeEx(hFile, &liSize) || liSize.QuadPart <= 0) {
        ::CloseHandle(hFile);
        return false;
    }
    const std::uint64_t byteSize = static_cast<std::uint64_t>(liSize.QuadPart);
    if (byteSize > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        ::CloseHandle(hFile);
        return false;
    }

    HANDLE hMap = ::CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hMap == nullptr) {
        ::CloseHandle(hFile);
        return false;
    }
    const void* view = ::MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        ::CloseHandle(hMap);
        ::CloseHandle(hFile);
        return false;
    }
    fileH_  = static_cast<void*>(hFile);
    mapH_   = static_cast<void*>(hMap);
    data_   = static_cast<const char*>(view);
    size_   = static_cast<std::size_t>(byteSize);
    mapped_ = true;
    return true;
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff sz = in.tellg();
    if (sz <= 0) return false;
    fallback_.resize(static_cast<std::size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(fallback_.data(), sz)) {
        fallback_.clear();
        return false;
    }
    data_   = fallback_.data();
    size_   = fallback_.size();
    mapped_ = false;
    return true;
#endif
}

void MappedReadOnlyFile::close() {
#ifdef _WIN32
    if (mapped_ && data_ != nullptr) {
        ::UnmapViewOfFile(data_);
    }
    if (mapH_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(mapH_));
        mapH_ = nullptr;
    }
    if (fileH_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(fileH_));
        fileH_ = nullptr;
    }
#endif
    data_   = nullptr;
    size_   = 0;
    mapped_ = false;
    fallback_.clear();
}

bool resolveExistingInputFile(const std::string& path, std::filesystem::path& outPath,
                              FileFingerprint* outFp) {
    outPath.clear();
    if (outFp) *outFp = FileFingerprint{};
    if (path.empty()) return false;

    auto resolveExisting = [](const std::filesystem::path& cand, std::filesystem::path& found,
                              FileFingerprint& fp) -> bool {
        if (statRegularFile(cand, fp)) {
            found = cand;
            return true;
        }
        if (!cand.is_absolute()) {
            const std::filesystem::path inData = dataRootPath() / cand;
            if (statRegularFile(inData, fp)) {
                found = inData;
                return true;
            }
        }
        return false;
    };

    std::filesystem::path cand;
    std::filesystem::path resolved;
    FileFingerprint fp;
    bool ok = false;
    if (pathutil::tryMakeFsPath(path, true, cand)) {
        ok = resolveExisting(cand, resolved, fp);
    }
    if (!ok && pathutil::hasNonAscii(path) && pathutil::tryMakeFsPath(path, false, cand)) {
        ok = resolveExisting(cand, resolved, fp);
    }
    if (!ok) return false;
    outPath = std::move(resolved);
    if (outFp) *outFp = fp;
    return true;
}

bool isCacheableSourcePath(const std::filesystem::path& path, std::uint64_t fileSize) {
    constexpr std::uint64_t kMinCacheableBytes = 64ull * 1024ull;
    if (fileSize < kMinCacheableBytes) return false;
    std::string lower = pathutil::pathToUtf8(path);
    for (char& c : lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (lower.find("_selftest") != std::string::npos) return false;
    if (lower.find("replay-gap-") != std::string::npos) return false;
    if (lower.find("replay-screen-") != std::string::npos) return false;
    if (lower.find("replay-auto-") != std::string::npos) return false;
    if (lower.find(".tmp") != std::string::npos) return false;
    return true;
}

std::uint64_t fnv1a64(const void* data, std::size_t len, std::uint64_t seed) {
    const auto* p = static_cast<const unsigned char*>(data);
    std::uint64_t h = seed;
    constexpr std::uint64_t kPrime = 1099511628211ull;
    std::size_t i = 0;
    for (; i + 4u <= len; i += 4u) {
        h ^= static_cast<std::uint64_t>(p[i]);     h *= kPrime;
        h ^= static_cast<std::uint64_t>(p[i + 1]); h *= kPrime;
        h ^= static_cast<std::uint64_t>(p[i + 2]); h *= kPrime;
        h ^= static_cast<std::uint64_t>(p[i + 3]); h *= kPrime;
    }
    for (; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= kPrime;
    }
    return h;
}

bool writeFileAtomic(const std::filesystem::path& dstPath, const void* data, std::size_t len) {
    if (dstPath.empty() || (len > 0 && data == nullptr)) return false;
    static std::atomic<std::uint64_t> sSeq{0};
    const std::uint64_t stamp =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::uint64_t seq = sSeq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const std::uint64_t pid = static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
    const std::uint64_t pid = 0ull;
#endif
    std::filesystem::path tmpPath = dstPath;
    tmpPath += "." + std::to_string(pid) + "." + std::to_string(stamp) + "." + std::to_string(seq) + ".tmp";

    auto cleanup = [&tmpPath]() {
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
    };

#ifdef _WIN32
    HANDLE hFile = ::CreateFileW(tmpPath.wstring().c_str(), GENERIC_WRITE, 0, nullptr,
                                 CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;
    const auto* ptr = static_cast<const unsigned char*>(data);
    std::size_t rem = len;
    while (rem > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(rem, 128u * 1024u * 1024u));
        DWORD written = 0;
        if (!::WriteFile(hFile, ptr, chunk, &written, nullptr) || written != chunk) {
            ::CloseHandle(hFile);
            cleanup();
            return false;
        }
        ptr += chunk;
        rem -= chunk;
    }
    ::CloseHandle(hFile);
    if (::MoveFileExW(tmpPath.wstring().c_str(), dstPath.wstring().c_str(),
                      MOVEFILE_REPLACE_EXISTING) != 0) {
        return true;
    }
    cleanup();
    return false;
#else
    std::ofstream os(tmpPath, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    if (len > 0) {
        os.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
    }
    os.flush();
    os.close();
    if (os.fail()) {
        cleanup();
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmpPath, dstPath, ec);
    if (!ec) return true;
    cleanup();
    return false;
#endif
}

bool openJsonInputFile(const std::string& path, std::ifstream& outStream, std::uint64_t& outSize) {
    outStream = std::ifstream{};
    outSize = 0;
    std::filesystem::path resolved;
    FileFingerprint fp;
    if (!resolveExistingInputFile(path, resolved, &fp) || fp.size == 0) return false;

    outStream.open(resolved, std::ios::binary);
    if (!outStream) return false;
    outSize = fp.size;
    return true;
}

bool readJsonFileBytes(const std::string& path, std::string& outBytes) {
    outBytes.clear();
    std::filesystem::path resolved;
    FileFingerprint fp;
    if (!resolveExistingInputFile(path, resolved, &fp) || fp.size == 0) return false;
    std::ifstream stream(resolved, std::ios::binary);
    if (!stream) return false;
    outBytes.resize(static_cast<std::size_t>(fp.size));
    return static_cast<bool>(stream.read(outBytes.data(), static_cast<std::streamsize>(fp.size)));
}

bool parseJson(std::string_view input, FastSaxHandler& handler) {
    FastJsonParser parser(input, handler);
    return parser.parse();
}

} // namespace sax
} // namespace bv
