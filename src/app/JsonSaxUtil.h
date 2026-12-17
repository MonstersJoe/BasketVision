#pragma once

// JsonSaxUtil -- UTF-8 file I/O, numeric clamping, and zero-DOM <charconv>
//                RFC 8259 JSON SAX parser for Stage 1 / Stage 2 caches.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace bv {
namespace sax {

struct FileFingerprint {
    std::uint64_t size       = 0;
    std::uint64_t mtimeTicks = 0;
    bool          valid      = false;
};

// Zero-copy read-only memory-mapped file view (Win32 MapViewOfFile with buffered fallback).
class MappedReadOnlyFile {
public:
    MappedReadOnlyFile() = default;
    ~MappedReadOnlyFile() { close(); }

    MappedReadOnlyFile(const MappedReadOnlyFile&)            = delete;
    MappedReadOnlyFile& operator=(const MappedReadOnlyFile&) = delete;

    bool open(const std::filesystem::path& path);
    void close();

    const char* data() const { return data_; }
    std::size_t size() const { return size_; }
    bool isOpen() const { return data_ != nullptr && size_ > 0; }
    std::string_view view() const { return std::string_view(data_, size_); }

private:
    const char*       data_    = nullptr;
    std::size_t       size_    = 0;
    void*             fileH_   = nullptr;
    void*             mapH_    = nullptr;
    bool              mapped_  = false;
    std::vector<char> fallback_;
};

// Resolve a UTF-8 path directly against CWD first, falling back to ofToDataPath(path, true).
// Optionally fills file size and last-write timestamp ticks via a single metadata stat call.
bool resolveExistingInputFile(const std::string& path, std::filesystem::path& outPath,
                              FileFingerprint* outFp = nullptr);

// Return true if `path` is a non-temporary source file large enough (>= 64 KiB) to benefit
// from a compiled binary sidecar cache (.bvcache).
bool isCacheableSourcePath(const std::filesystem::path& path, std::uint64_t fileSize);

// Compute 64-bit FNV-1a checksum over a byte buffer for sidecar integrity verification.
std::uint64_t fnv1a64(const void* data, std::size_t len,
                      std::uint64_t seed = 14695981039346656037ull);

// Atomically write a contiguous buffer to `dstPath` via temp file + MoveFileExW / rename.
bool writeFileAtomic(const std::filesystem::path& dstPath, const void* data, std::size_t len);

inline std::int64_t safeDoubleToInt64(double v) {
    if (!std::isfinite(v)) return -1;
    constexpr double kMin = -9223372036854775808.0;
    constexpr double kMax = 9223372036854774784.0;
    if (v <= kMin) return std::numeric_limits<std::int64_t>::min();
    if (v >= kMax) return std::numeric_limits<std::int64_t>::max();
    return static_cast<std::int64_t>(v);
}

inline int clampToInt(std::int64_t v) {
    if (v < std::numeric_limits<int>::min()) return std::numeric_limits<int>::min();
    if (v > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
    return static_cast<int>(v);
}

// Resolve a UTF-8 path directly against CWD first, falling back to ofToDataPath(path, true),
// and open a binary input stream positioned at offset 0 along with its byte size.
bool openJsonInputFile(const std::string& path, std::ifstream& outStream, std::uint64_t& outSize);

// Resolve a UTF-8 path directly against CWD first, falling back to ofToDataPath(path, true),
// and read the entire regular file into `outBytes`. Returns false if missing or empty.
bool readJsonFileBytes(const std::string& path, std::string& outBytes);

// Zero-copy streaming SAX callback interface. Unescaped keys and string values reference
// slices of the input buffer directly; escaped strings reference an internal scratch buffer
// valid for the duration of the callback.
class FastSaxHandler {
public:
    virtual ~FastSaxHandler() = default;

    virtual bool null() { return true; }
    virtual bool boolean(bool) { return true; }
    virtual bool number_integer(std::int64_t) { return true; }
    virtual bool number_unsigned(std::uint64_t) { return true; }
    virtual bool number_float(double) { return true; }
    virtual bool string_val(std::string_view) { return true; }
    virtual bool start_object() { return true; }
    virtual bool key(std::string_view) { return true; }
    virtual bool end_object() { return true; }
    virtual bool start_array() { return true; }
    virtual bool end_array() { return true; }
    virtual void parse_error(std::size_t /*pos*/, const char* /*message*/) {}
};

// Parse strict RFC 8259 JSON in a single pass with zero heap allocations on unescaped tokens.
// Rejects trailing tokens, malformed UTF-8/surrogates, non-finite numbers, and depth > 64.
bool parseJson(std::string_view input, FastSaxHandler& handler);

} // namespace sax
} // namespace bv
