#pragma once

// PathUtil -- Non-throwing UTF-8 and Windows ANSI (CP_ACP) filesystem helpers.
//
// Why this exists:
//   - On Windows, std::filesystem::path(std::string) interprets narrow strings
//     using the active ANSI code page (CP_ACP) and throws filesystem_error on
//     unmappable multi-script UTF-8 bytes.
//   - Conversely, unconditionally treating every syntactically valid UTF-8 byte
//     sequence as UTF-8 misresolves existing CP_ACP paths whose 2-byte sequences
//     (e.g. GBK 0xC2..0xDF + 0xA1..0xBF such as 0xC2 0xBC) happen to match the
//     UTF-8 bit pattern.
//   - These helpers validate UTF-8 without exceptions, probe filesystem
//     existence with CP_ACP fallback when needed, and convert resolved wide
//     paths to narrow/8.3 strings for legacy Win32/OpenCV APIs.

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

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
namespace pathutil {

// Advance `p` across one non-ASCII UTF-8 sequence in [p, end). Returns false if ill-formed.
inline bool advanceValidUtf8(const char*& p, const char* end) {
    const auto b0 = static_cast<unsigned char>(*p);
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (end - p < 2 || (static_cast<unsigned char>(p[1]) & 0xC0u) != 0x80u) return false;
        p += 2;
        return true;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (end - p < 3) return false;
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) return false;
        p += 3;
        return true;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (end - p < 4) return false;
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        const auto b3 = static_cast<unsigned char>(p[3]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
        if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) return false;
        p += 4;
        return true;
    }
    return false;
}

inline bool isValidUtf8(std::string_view s) {
    const char* p   = s.data();
    const char* end = p + s.size();
    while (p != end) {
        if (static_cast<unsigned char>(*p) < 0x80u) {
            ++p;
        } else if (!advanceValidUtf8(p, end)) {
            return false;
        }
    }
    return true;
}

inline bool hasNonAscii(std::string_view s) {
    for (const char c : s) {
        if (static_cast<unsigned char>(c) >= 0x80u) return true;
    }
    return false;
}

// Construct `out` from `raw` as UTF-8 (`asUtf8 == true`) or narrow locale (`asUtf8 == false`) without throwing.
inline bool tryMakeFsPath(std::string_view raw, bool asUtf8, std::filesystem::path& out) {
    if (asUtf8) {
        if (!isValidUtf8(raw)) return false;
        out = std::filesystem::path(
            std::u8string_view(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
        return true;
    }
    try {
        out = std::filesystem::path(raw);
        return true;
    } catch (...) {
        return false;
    }
}

// Resolve `raw` against the filesystem: prefer an existing UTF-8 match, then an existing CP_ACP match.
// Returns true iff an existing entry was found on disk; otherwise still populates `out` if decodable.
inline bool resolveExistingFsPath(std::string_view raw, std::filesystem::path& out) {
    std::error_code ec;
    std::filesystem::path utf8Cand;
    const bool okUtf8 = tryMakeFsPath(raw, true, utf8Cand);
    if (okUtf8 && std::filesystem::exists(utf8Cand, ec) && !ec) {
        out = std::move(utf8Cand);
        return true;
    }
    if (hasNonAscii(raw)) {
        std::filesystem::path acpCand;
        if (tryMakeFsPath(raw, false, acpCand)) {
            ec.clear();
            if (std::filesystem::exists(acpCand, ec) && !ec) {
                out = std::move(acpCand);
                return true;
            }
            if (!okUtf8) {
                out = std::move(acpCand);
                return false;
            }
        }
    }
    if (okUtf8) out = std::move(utf8Cand);
    return false;
}

// Convert `raw` to `std::filesystem::path` without throwing, honoring existing CP_ACP entries first when ambiguous.
inline bool makeFsPath(std::string_view raw, std::filesystem::path& out) {
    if (resolveExistingFsPath(raw, out)) return true;
    if (tryMakeFsPath(raw, true, out)) return true;
    return tryMakeFsPath(raw, false, out);
}

// Serialize `p` back to canonical UTF-8 `std::string`.
inline std::string pathToUtf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

// Convert an existing resolved `path` into a narrow string suitable for Windows CP_ACP APIs (e.g. cv::VideoCapture).
inline std::string toNarrowOpenCvPath(const std::filesystem::path& p) {
#ifdef _WIN32
    const std::wstring w = p.wstring();
    if (w.empty()) return std::string();
    auto wideToAcp = [](const std::wstring& ws, std::string& dst) -> bool {
        BOOL unmapped = FALSE;
        const int n = ::WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, ws.data(),
                                            static_cast<int>(ws.size()), nullptr, 0, nullptr, &unmapped);
        if (n <= 0 || unmapped) return false;
        dst.resize(static_cast<std::size_t>(n));
        ::WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, ws.data(), static_cast<int>(ws.size()),
                              dst.data(), n, nullptr, &unmapped);
        return !unmapped;
    };
    std::string narrow;
    if (wideToAcp(w, narrow)) return narrow;

    const DWORD shortLen = ::GetShortPathNameW(w.c_str(), nullptr, 0);
    if (shortLen > 0) {
        std::wstring shortW(static_cast<std::size_t>(shortLen), L'\0');
        const DWORD got = ::GetShortPathNameW(w.c_str(), shortW.data(), shortLen);
        if (got > 0 && got < shortLen) {
            shortW.resize(static_cast<std::size_t>(got));
            if (wideToAcp(shortW, narrow)) return narrow;
        }
    }
#endif
    return pathToUtf8(p);
}

} // namespace pathutil
} // namespace bv
