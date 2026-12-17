// Mp4RandomReader.cpp
//
// Windows Media Foundation (IMFSourceReader) random-access reader for
// FrameCache v3 closed-GOP zero-B-frame CFR H.264 MP4 streams (ADR-0009).
//
// Key invariants:
//   * Zero external dependencies beyond inbox Windows Media Foundation libs
//     already linked by openFrameworksCommon.props and OpenCV imgproc.
//   * No GL calls; safe on both UI main thread (STA) and prefetch worker (MTA).
//   * No exceptions escape any public method.

#include "Mp4RandomReader.h"

#include "ofLog.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <sstream>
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
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <codecapi.h>
#include <strmif.h>
#include <objidl.h>
#endif

namespace bv {
namespace {

constexpr std::size_t kLruSlots = 32;

#ifdef _WIN32

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() { reset(); }

    ComPtr(const ComPtr&)            = delete;
    ComPtr& operator=(const ComPtr&) = delete;

    ComPtr(ComPtr&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_       = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    void reset() {
        if (ptr_ != nullptr) {
            ptr_->Release();
            ptr_ = nullptr;
        }
    }

    T** put() {
        reset();
        return &ptr_;
    }

    T*       get() const { return ptr_; }
    T*       operator->() const { return ptr_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
};

// Thread-local COM initialization guard supporting both STA (UI main thread) and
// MTA (background prefetch worker threads) without mismatched CoUninitialize().
// Resolves CoInitializeEx/CoUninitialize from combase.dll first so headless
// Windows sessions where delay-loaded ole32.dll/user32.dll cannot initialize
// still initialize COM cleanly for Media Foundation.
class ScopedComInit {
public:
    ScopedComInit() {
        using CoInitFn   = HRESULT(WINAPI*)(LPVOID, DWORD);
        using CoUninitFn = void(WINAPI*)();

        HMODULE hCom = ::GetModuleHandleW(L"combase.dll");
        if (hCom == nullptr) hCom = ::LoadLibraryExW(L"combase.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (hCom == nullptr) hCom = ::GetModuleHandleW(L"ole32.dll");
        if (hCom == nullptr) hCom = ::LoadLibraryExW(L"ole32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (hCom == nullptr) {
            ok_ = false;
            return;
        }
        auto pCoInit   = reinterpret_cast<CoInitFn>(::GetProcAddress(hCom, "CoInitializeEx"));
        auto pCoUninit = reinterpret_cast<CoUninitFn>(::GetProcAddress(hCom, "CoUninitialize"));
        if (pCoInit == nullptr || pCoUninit == nullptr) {
            ok_ = false;
            return;
        }

        const HRESULT hr = pCoInit(nullptr, COINIT_MULTITHREADED);
        if (hr == S_OK || hr == S_FALSE) {
            uninitFn_     = pCoUninit;
            shouldUninit_ = true;
            ok_           = true;
        } else if (hr == RPC_E_CHANGED_MODE) {
            // Already initialized in STA on this thread; keep it untouched.
            shouldUninit_ = false;
            ok_           = true;
        } else {
            shouldUninit_ = false;
            ok_           = false;
        }
    }

    ~ScopedComInit() {
        if (shouldUninit_ && uninitFn_ != nullptr) {
            uninitFn_();
        }
    }

    ScopedComInit(const ScopedComInit&)            = delete;
    ScopedComInit& operator=(const ScopedComInit&) = delete;

    bool ok() const { return ok_; }

private:
    using CoUninitFn          = void(WINAPI*)();
    CoUninitFn uninitFn_      = nullptr;
    bool       shouldUninit_  = false;
    bool       ok_            = false;
};

// Keep COM initialized for the lifetime of every calling thread (main STA untouched,
// worker threads enter MTA once and uninitialize on the same thread at thread exit).
bool ensureThreadComInit() {
    thread_local ScopedComInit tlsCom;
    return tlsCom.ok();
}

std::string formatHr(HRESULT hr) {
    std::ostringstream os;
    os << "0x" << std::hex << std::uppercase << std::setw(8) << std::setfill('0')
       << static_cast<unsigned long>(hr);
    return os.str();
}

bool hasNonAscii(std::string_view s) {
    for (const char c : s) {
        if (static_cast<unsigned char>(c) >= 0x80u) return true;
    }
    return false;
}

bool mbToWide(UINT codePage, DWORD flags, std::string_view src, std::wstring& dst) {
    dst.clear();
    if (src.empty()) return true;
    const int srcLen = static_cast<int>(src.size());
    const int n      = ::MultiByteToWideChar(codePage, flags, src.data(), srcLen, nullptr, 0);
    if (n <= 0) return false;
    dst.resize(static_cast<std::size_t>(n));
    return ::MultiByteToWideChar(codePage, flags, src.data(), srcLen, dst.data(), n) == n;
}

bool resolveExistingRegularFileW(std::string_view raw, std::wstring& outW) {
    outW.clear();
    if (raw.empty()) return false;

    namespace fs = std::filesystem;
    std::error_code ec;

    auto acceptCandidate = [&](const std::wstring& candW) -> bool {
        if (candW.empty()) return false;
        fs::path p(candW);
        ec.clear();
        if (!fs::is_regular_file(p, ec) || ec) return false;
        ec.clear();
        const fs::path absP = fs::absolute(p, ec);
        outW = (!ec && !absP.empty()) ? absP.wstring() : p.wstring();
        return !outW.empty();
    };

    std::wstring wUtf8;
    if (mbToWide(CP_UTF8, MB_ERR_INVALID_CHARS, raw, wUtf8) && acceptCandidate(wUtf8)) {
        return true;
    }
    if (hasNonAscii(raw)) {
        std::wstring wAcp;
        if (mbToWide(CP_ACP, 0, raw, wAcp) && acceptCandidate(wAcp)) {
            return true;
        }
    }
    return false;
}

// Convert top-down NV12 (Y plane followed by interleaved UV plane at `planeH * pitch`)
// into tightly packed top-down RGB24 using zero-copy OpenCV cvtColorTwoPlane.
bool copyNv12PlanesToRgb(const BYTE* scanline0,
                         LONG pitch,
                         int planeH,
                         int cropX,
                         int cropY,
                         int visW,
                         int visH,
                         unsigned char* dstRgb) {
    if (scanline0 == nullptr || dstRgb == nullptr || pitch <= 0 ||
        planeH <= 0 || visW <= 0 || visH <= 0 || cropX < 0 || cropY < 0) {
        return false;
    }
    if ((visW & 1) != 0 || (visH & 1) != 0 || (cropX & 1) != 0 || (cropY & 1) != 0) {
        return false;
    }
    if (pitch < cropX + visW || cropY + visH > planeH) {
        return false;
    }

    try {
        const unsigned char* base = reinterpret_cast<const unsigned char*>(scanline0);
        const std::size_t    step = static_cast<std::size_t>(pitch);
        const unsigned char* yPtr = base + static_cast<std::size_t>(cropY) * step +
                                    static_cast<std::size_t>(cropX);
        const unsigned char* uvPtr = base + static_cast<std::size_t>(planeH + (cropY / 2)) * step +
                                     static_cast<std::size_t>(cropX);
        cv::Mat yPlane(visH, visW, CV_8UC1, const_cast<unsigned char*>(yPtr), step);
        cv::Mat uvPlane(visH / 2, visW / 2, CV_8UC2, const_cast<unsigned char*>(uvPtr), step);
        cv::Mat dstMat(visH, visW, CV_8UC3, dstRgb);
        cv::cvtColorTwoPlane(yPlane, uvPlane, dstMat, cv::COLOR_YUV2RGB_NV12);
        if (dstMat.data != dstRgb) {
            const std::size_t rowBytes = static_cast<std::size_t>(visW) * 3u;
            for (int y = 0; y < visH; ++y) {
                std::memcpy(dstRgb + static_cast<std::size_t>(y) * rowBytes,
                            dstMat.ptr(y), rowBytes);
            }
        }
        return true;
    } catch (const std::exception& e) {
        ofLogError("Mp4RandomReader") << "NV12->RGB conversion failed: " << e.what();
        return false;
    } catch (...) {
        ofLogError("Mp4RandomReader") << "NV12->RGB conversion failed (unknown exception)";
        return false;
    }
}

// Convert BGRA32 (MFVideoFormat_RGB32) scanlines into tightly packed top-down RGB24.
// `scanline0` points to top visible/coded row y=0; negative `pitch` steps backward in memory.
bool copyBgraLinesToRgb(const BYTE* scanline0,
                        LONG pitch,
                        int cropX,
                        int cropY,
                        int visW,
                        int visH,
                        unsigned char* dstRgb) {
    if (scanline0 == nullptr || dstRgb == nullptr || pitch == 0 || visW <= 0 || visH <= 0 ||
        cropX < 0 || cropY < 0) {
        return false;
    }
    const std::ptrdiff_t absPitch = pitch >= 0 ? static_cast<std::ptrdiff_t>(pitch)
                                               : -static_cast<std::ptrdiff_t>(pitch);
    const std::ptrdiff_t minRowBytes = static_cast<std::ptrdiff_t>(cropX + visW) * 4;
    if (absPitch < minRowBytes) return false;

    try {
        if (pitch > 0) {
            const unsigned char* srcPtr =
                reinterpret_cast<const unsigned char*>(scanline0) +
                static_cast<std::ptrdiff_t>(cropY) * pitch +
                static_cast<std::ptrdiff_t>(cropX) * 4;
            cv::Mat srcBgra(visH, visW, CV_8UC4, const_cast<unsigned char*>(srcPtr),
                            static_cast<std::size_t>(pitch));
            cv::Mat dstMat(visH, visW, CV_8UC3, dstRgb);
            cv::cvtColor(srcBgra, dstMat, cv::COLOR_BGRA2RGB);
            if (dstMat.data != dstRgb) {
                const std::size_t rowBytes = static_cast<std::size_t>(visW) * 3u;
                for (int y = 0; y < visH; ++y) {
                    std::memcpy(dstRgb + static_cast<std::size_t>(y) * rowBytes,
                                dstMat.ptr(y), rowBytes);
                }
            }
        } else {
            // Bottom-up orientation: scanline0 is row 0 (top), stepping by negative pitch per row.
            const std::size_t dstRowBytes = static_cast<std::size_t>(visW) * 3u;
            for (int y = 0; y < visH; ++y) {
                const unsigned char* srcRowPtr =
                    reinterpret_cast<const unsigned char*>(scanline0) +
                    static_cast<std::ptrdiff_t>(cropY + y) * pitch +
                    static_cast<std::ptrdiff_t>(cropX) * 4;
                cv::Mat srcRow(1, visW, CV_8UC4, const_cast<unsigned char*>(srcRowPtr));
                unsigned char* dstRowPtr = dstRgb + static_cast<std::size_t>(y) * dstRowBytes;
                cv::Mat dstRow(1, visW, CV_8UC3, dstRowPtr);
                cv::cvtColor(srcRow, dstRow, cv::COLOR_BGRA2RGB);
                if (dstRow.data != dstRowPtr) {
                    std::memcpy(dstRowPtr, dstRow.data, dstRowBytes);
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        ofLogError("Mp4RandomReader") << "BGRA->RGB conversion failed: " << e.what();
        return false;
    } catch (...) {
        ofLogError("Mp4RandomReader") << "BGRA->RGB conversion failed (unknown exception)";
        return false;
    }
}

#endif // _WIN32

struct LruSlot {
    int                        videoIdx = -1;
    std::uint64_t              stamp    = 0;
    std::vector<unsigned char> rgb;
};

} // namespace

struct Mp4RandomReader::Impl {
    bool        opened            = false;
    int         width             = 0;
    int         height            = 0;
    int         frameCount        = 0;
    double      fps               = 0.0;
    int         gop               = 60;
    double      frameDur100ns     = 0.0;
    std::size_t frameBytes        = 0;
    int         nextExpected      = -1;

    std::array<LruSlot, kLruSlots> lru{};
    std::uint64_t                  lruClock = 0;

#ifdef _WIN32
    bool                     mfStarted          = false;
    ComPtr<IMFSourceReader>  reader;
    bool                     outputIsNv12       = false;
    int                      codedW             = 0;
    int                      codedH             = 0;
    int                      cropX              = 0;
    int                      cropY              = 0;
    int                      visW               = 0;
    int                      visH               = 0;
    LONG                     defaultStride      = 0;
    LONGLONG                 baseTimestamp100ns = 0;
#endif

    ~Impl() { close(); }

    void clearLru() {
        lruClock = 0;
        for (LruSlot& slot : lru) {
            slot.videoIdx = -1;
            slot.stamp    = 0;
            slot.rgb.clear();
        }
    }

    const unsigned char* findInLru(int videoIdx) {
        for (LruSlot& slot : lru) {
            if (slot.videoIdx == videoIdx && slot.rgb.size() == frameBytes) {
                slot.stamp = ++lruClock;
                return slot.rgb.data();
            }
        }
        return nullptr;
    }

    LruSlot* pickLruVictim(int videoIdx) {
        LruSlot* victim = &lru[0];
        for (LruSlot& slot : lru) {
            if (slot.videoIdx == videoIdx) return &slot;
            if (slot.videoIdx < 0) {
                victim = &slot;
                break;
            }
            if (slot.stamp < victim->stamp) {
                victim = &slot;
            }
        }
        return victim;
    }

    void close() {
#ifdef _WIN32
        if (reader || mfStarted) {
            ensureThreadComInit();
            reader.reset();
            if (mfStarted) {
                ::MFShutdown();
                mfStarted = false;
            }
        }
        outputIsNv12       = false;
        codedW             = 0;
        codedH             = 0;
        cropX              = 0;
        cropY              = 0;
        visW               = 0;
        visH               = 0;
        defaultStride      = 0;
        baseTimestamp100ns = 0;
#endif
        opened        = false;
        width         = 0;
        height        = 0;
        frameCount    = 0;
        fps           = 0.0;
        gop           = 60;
        frameDur100ns = 0.0;
        frameBytes    = 0;
        nextExpected  = -1;
        clearLru();
    }

#ifdef _WIN32
    int timestampToIndex(LONGLONG ts100ns) const {
        if (!(frameDur100ns > 0.0) || !std::isfinite(frameDur100ns)) return -1;
        const double rel = static_cast<double>(ts100ns) - static_cast<double>(baseTimestamp100ns);
        const double q   = rel / frameDur100ns;
        if (!std::isfinite(q)) return -1;
        constexpr double kClampBound = 1.0e9;
        const double clamped = std::clamp(q, -kClampBound, kClampBound);
        return static_cast<int>(std::llround(clamped));
    }

    bool refreshMediaType() {
        if (!reader) return false;
        ComPtr<IMFMediaType> mt;
        const HRESULT hr = reader->GetCurrentMediaType(
            static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), mt.put());
        if (FAILED(hr) || !mt) {
            ofLogError("Mp4RandomReader") << "GetCurrentMediaType failed: " << formatHr(hr);
            return false;
        }

        GUID subtype = GUID_NULL;
        if (FAILED(mt->GetGUID(MF_MT_SUBTYPE, &subtype))) {
            ofLogError("Mp4RandomReader") << "MF_MT_SUBTYPE missing";
            return false;
        }
        if (subtype == MFVideoFormat_NV12) {
            outputIsNv12 = true;
        } else if (subtype == MFVideoFormat_RGB32) {
            outputIsNv12 = false;
        } else {
            ofLogError("Mp4RandomReader") << "unsupported negotiated media subtype";
            return false;
        }

        UINT32 fw = 0;
        UINT32 fh = 0;
        if (FAILED(::MFGetAttributeSize(mt.get(), MF_MT_FRAME_SIZE, &fw, &fh)) ||
            fw == 0 || fh == 0 || fw > 16384u || fh > 16384u) {
            ofLogError("Mp4RandomReader") << "MF_MT_FRAME_SIZE missing, zero, or out of bounds";
            return false;
        }
        codedW = static_cast<int>(fw);
        codedH = static_cast<int>(fh);

        MFVideoArea area{};
        UINT32      areaSize = 0;
        if (SUCCEEDED(mt->GetBlob(MF_MT_MINIMUM_DISPLAY_APERTURE,
                                  reinterpret_cast<UINT8*>(&area),
                                  sizeof(area), &areaSize)) &&
            areaSize == sizeof(area) && area.Area.cx > 0 && area.Area.cy > 0) {
            cropX = static_cast<int>(area.OffsetX.value);
            cropY = static_cast<int>(area.OffsetY.value);
            visW  = static_cast<int>(area.Area.cx);
            visH  = static_cast<int>(area.Area.cy);
        } else if (SUCCEEDED(mt->GetBlob(MF_MT_GEOMETRIC_APERTURE,
                                         reinterpret_cast<UINT8*>(&area),
                                         sizeof(area), &areaSize)) &&
                   areaSize == sizeof(area) && area.Area.cx > 0 && area.Area.cy > 0) {
            cropX = static_cast<int>(area.OffsetX.value);
            cropY = static_cast<int>(area.OffsetY.value);
            visW  = static_cast<int>(area.Area.cx);
            visH  = static_cast<int>(area.Area.cy);
        } else {
            cropX = 0;
            cropY = 0;
            visW  = codedW;
            visH  = codedH;
        }

        if (cropX < 0 || cropY < 0 || cropX + visW > codedW || cropY + visH > codedH) {
            ofLogError("Mp4RandomReader") << "invalid display aperture (" << cropX << "," << cropY << " "
                                          << visW << "x" << visH << ") within coded " << codedW << "x" << codedH;
            return false;
        }

        // Accept exact visible match, or H.264 macroblock-padded coded frame when aperture was omitted.
        if (visW != width || visH != height) {
            if (cropX == 0 && cropY == 0 &&
                codedW >= width && codedH >= height &&
                (codedW - width) < 16 && (codedH - height) < 16) {
                visW = width;
                visH = height;
            } else {
                ofLogError("Mp4RandomReader") << "stream size mismatch: got visible " << visW << "x" << visH
                                              << " (coded " << codedW << "x" << codedH << "), expected "
                                              << width << "x" << height;
                return false;
            }
        }

        if (outputIsNv12 &&
            ((width & 1) != 0 || (height & 1) != 0 || (cropX & 1) != 0 || (cropY & 1) != 0)) {
            return false;
        }

        UINT32 strideU32 = 0;
        if (SUCCEEDED(mt->GetUINT32(MF_MT_DEFAULT_STRIDE, &strideU32)) && strideU32 != 0) {
            defaultStride = static_cast<LONG>(static_cast<INT32>(strideU32));
        } else {
            LONG computed = 0;
            const DWORD fourcc = outputIsNv12 ? MFVideoFormat_NV12.Data1 : MFVideoFormat_RGB32.Data1;
            if (SUCCEEDED(::MFGetStrideForBitmapInfoHeader(fourcc, fw, &computed)) && computed != 0) {
                defaultStride = computed;
            } else {
                defaultStride = outputIsNv12 ? static_cast<LONG>(codedW) : static_cast<LONG>(codedW) * 4;
            }
        }
        return true;
    }

    bool readNextSample(ComPtr<IMFSample>& outSample, LONGLONG& outTs, bool& outEof) {
        outSample.reset();
        outTs  = 0;
        outEof = false;

        constexpr int kMaxControlReads = 32;
        for (int attempt = 0; attempt < kMaxControlReads; ++attempt) {
            DWORD             streamIdx = 0;
            DWORD             flags     = 0;
            LONGLONG          ts        = 0;
            ComPtr<IMFSample> sample;
            const HRESULT     hr = reader->ReadSample(
                static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                0, &streamIdx, &flags, &ts, sample.put());
            if (FAILED(hr)) {
                ofLogError("Mp4RandomReader") << "ReadSample failed: " << formatHr(hr);
                return false;
            }
            if ((flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) != 0) {
                if (!refreshMediaType()) {
                    return false;
                }
                if (!sample) {
                    continue;
                }
            }
            if ((flags & MF_SOURCE_READERF_STREAMTICK) != 0 && !sample) {
                continue;
            }
            if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0 && !sample) {
                outEof = true;
                return true;
            }
            if (sample) {
                outSample = std::move(sample);
                outTs     = ts;
                outEof    = ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0);
                return true;
            }
            if ((flags & MF_SOURCE_READERF_ERROR) != 0) {
                ofLogError("Mp4RandomReader") << "ReadSample flagged MF_SOURCE_READERF_ERROR";
                return false;
            }
        }
        ofLogError("Mp4RandomReader") << "readNextSample exceeded control-event retry limit";
        return false;
    }

    bool convertSampleToRgb(IMFSample* sample, std::vector<unsigned char>& dstRgb) {
        if (sample == nullptr || width <= 0 || height <= 0 || frameBytes == 0) return false;

        DWORD bufCount = 0;
        if (FAILED(sample->GetBufferCount(&bufCount)) || bufCount == 0) {
            ofLogError("Mp4RandomReader") << "IMFSample has zero buffers";
            return false;
        }

        ComPtr<IMFMediaBuffer> mediaBuf;
        const HRESULT bufHr = (bufCount == 1)
            ? sample->GetBufferByIndex(0, mediaBuf.put())
            : sample->ConvertToContiguousBuffer(mediaBuf.put());
        if (FAILED(bufHr) || !mediaBuf) {
            ofLogError("Mp4RandomReader") << "failed to obtain IMFMediaBuffer: " << formatHr(bufHr);
            return false;
        }

        dstRgb.resize(frameBytes);

        // Helper to resolve exact NV12 Y-plane height (respecting codedH and contiguous buffer length).
        auto resolveNv12PlaneH = [&](LONG pitch, DWORD curLen) -> int {
            int planeH = codedH;
            if (pitch > 0 && curLen > 0) {
                const std::size_t denom = 3u * static_cast<std::size_t>(pitch);
                const std::size_t numer = 2u * static_cast<std::size_t>(curLen);
                if (numer >= denom * static_cast<std::size_t>(codedH) && (numer % denom) == 0u) {
                    const int inferredH = static_cast<int>(numer / denom);
                    if (inferredH >= codedH && (inferredH - codedH) <= 32) {
                        planeH = inferredH;
                    }
                }
            }
            return planeH;
        };

        // Prefer IMF2DBuffer::Lock2D so hardware/alignment padding and negative pitch are exact.
        ComPtr<IMF2DBuffer> buf2d;
        if (SUCCEEDED(mediaBuf->QueryInterface(__uuidof(IMF2DBuffer),
                                               reinterpret_cast<void**>(buf2d.put()))) &&
            buf2d) {
            DWORD curLen = 0;
            mediaBuf->GetCurrentLength(&curLen);
            BYTE* pbScanline0 = nullptr;
            LONG  lPitch      = 0;
            if (SUCCEEDED(buf2d->Lock2D(&pbScanline0, &lPitch))) {
                bool handled = false;
                bool ok = false;
                if (pbScanline0 != nullptr && lPitch != 0) {
                    handled = true;
                    if (outputIsNv12) {
                        const int planeH = resolveNv12PlaneH(lPitch, curLen);
                        ok = copyNv12PlanesToRgb(pbScanline0, lPitch, planeH, cropX, cropY, width, height, dstRgb.data());
                    } else {
                        ok = copyBgraLinesToRgb(pbScanline0, lPitch, cropX, cropY, width, height, dstRgb.data());
                    }
                }
                buf2d->Unlock2D();
                if (handled) return ok;
            }
        }

        // Fallback to linear IMFMediaBuffer::Lock + MF_MT_DEFAULT_STRIDE.
        BYTE* pData    = nullptr;
        DWORD cbMaxLen = 0;
        DWORD cbCurLen = 0;
        const HRESULT lockHr = mediaBuf->Lock(&pData, &cbMaxLen, &cbCurLen);
        if (FAILED(lockHr) || pData == nullptr) {
            ofLogError("Mp4RandomReader") << "IMFMediaBuffer::Lock failed: " << formatHr(lockHr);
            return false;
        }

        bool ok = false;
        if (outputIsNv12) {
            const LONG stride = (defaultStride > 0) ? defaultStride : static_cast<LONG>(codedW);
            const int  planeH = resolveNv12PlaneH(stride, cbCurLen);
            const std::size_t minBufBytes =
                static_cast<std::size_t>(stride) * static_cast<std::size_t>(planeH) * 3u / 2u;
            if (stride >= cropX + width &&
                cropY + height <= planeH &&
                static_cast<std::size_t>(cbCurLen) >= minBufBytes) {
                ok = copyNv12PlanesToRgb(pData, stride, planeH, cropX, cropY, width, height, dstRgb.data());
            } else {
                ofLogError("Mp4RandomReader") << "NV12 linear buffer too small: curLen=" << cbCurLen
                                              << " need=" << minBufBytes << " stride=" << stride;
            }
        } else {
            const LONG           stride       = (defaultStride != 0) ? defaultStride : static_cast<LONG>(codedW) * 4;
            const std::ptrdiff_t absStride    = stride >= 0 ? static_cast<std::ptrdiff_t>(stride)
                                                            : -static_cast<std::ptrdiff_t>(stride);
            const std::size_t    needRowBytes = static_cast<std::size_t>(cropX + width) * 4u;
            const std::size_t    minBufBytes  = static_cast<std::size_t>(absStride) * static_cast<std::size_t>(codedH);
            if (static_cast<std::size_t>(absStride) >= needRowBytes &&
                static_cast<std::size_t>(cbCurLen) >= minBufBytes &&
                cropY + height <= codedH) {
                const BYTE* scanline0 = (stride >= 0)
                    ? pData
                    : (pData + static_cast<std::ptrdiff_t>(codedH - 1) * absStride);
                ok = copyBgraLinesToRgb(scanline0, stride, cropX, cropY, width, height, dstRgb.data());
            } else {
                ofLogError("Mp4RandomReader") << "linear buffer too small: curLen=" << cbCurLen
                                              << " need=" << minBufBytes << " stride=" << stride;
            }
        }
        mediaBuf->Unlock();
        return ok;
    }

    const unsigned char* storeSampleInLru(int videoIdx, IMFSample* sample) {
        LruSlot* slot = pickLruVictim(videoIdx);
        if (!convertSampleToRgb(sample, slot->rgb)) {
            slot->videoIdx = -1;
            slot->stamp    = 0;
            return nullptr;
        }
        slot->videoIdx = videoIdx;
        slot->stamp    = ++lruClock;
        return slot->rgb.data();
    }

    const unsigned char* seekToGopAndRead(int gopStart, int target, bool subtractMargin, bool& outOvershot) {
        outOvershot = false;
        LONGLONG seek100ns = 0LL;
        if (gopStart > 0) {
            const LONGLONG exact = baseTimestamp100ns +
                static_cast<LONGLONG>(std::llround(static_cast<double>(gopStart) * frameDur100ns));
            if (subtractMargin) {
                seek100ns = std::max<LONGLONG>(0LL, exact - 50000LL);
            } else {
                const LONGLONG bias = std::min<LONGLONG>(
                    5000LL, std::max<LONGLONG>(0LL, static_cast<LONGLONG>(frameDur100ns * 0.25)));
                seek100ns = exact + bias;
            }
        }

        PROPVARIANT var{};
        var.vt            = VT_I8;
        var.hVal.QuadPart = seek100ns;
        const HRESULT hr  = reader->SetCurrentPosition(GUID_NULL, var);
        if (FAILED(hr)) {
            ofLogError("Mp4RandomReader") << "SetCurrentPosition(" << seek100ns << ") failed: " << formatHr(hr);
            nextExpected = -1;
            return nullptr;
        }
        nextExpected = -1;

        const int maxReads   = std::max(256, gop * 4 + 32);
        bool      firstFrame = true;
        for (int step = 0; step < maxReads; ++step) {
            ComPtr<IMFSample> sample;
            LONGLONG          ts  = 0;
            bool              eof = false;
            if (!readNextSample(sample, ts, eof)) {
                nextExpected = -1;
                return nullptr;
            }
            if (!sample) {
                ofLogError("Mp4RandomReader") << "seekToGopAndRead(" << gopStart << " -> " << target
                                              << ") hit EOF at step=" << step << " eof=" << eof
                                              << " baseTs=" << baseTimestamp100ns;
                nextExpected = -1;
                return nullptr;
            }
            const int decodedIdx = timestampToIndex(ts);
            nextExpected = eof ? -1 : (decodedIdx + 1);
            if (firstFrame) {
                firstFrame = false;
                if (decodedIdx > target) {
                    outOvershot  = true;
                    nextExpected = -1;
                    return nullptr;
                }
            }
            if (decodedIdx < target) {
                continue;
            }
            if (decodedIdx == target) {
                return storeSampleInLru(target, sample.get());
            }
            ofLogError("Mp4RandomReader") << "seekToGopAndRead(" << gopStart << " -> " << target
                                          << ") skipped target: decodedIdx=" << decodedIdx
                                          << " ts=" << ts << " baseTs=" << baseTimestamp100ns
                                          << " dur100ns=" << frameDur100ns;
            nextExpected = -1;
            return nullptr;
        }
        ofLogError("Mp4RandomReader") << "seekToGopAndRead(" << gopStart << " -> " << target
                                      << ") exceeded read limit";
        nextExpected = -1;
        return nullptr;
    }

    const unsigned char* decodeFrameToLru(int target) {
        if (!opened || !reader || target < 0 || target >= frameCount) return nullptr;

        if (const unsigned char* hit = findInLru(target)) {
            return hit;
        }

        ScopedComInit com;
        if (!com.ok()) {
            ofLogError("Mp4RandomReader") << "CoInitializeEx failed on readVideoFrame(" << target << ")";
            return nullptr;
        }

        // Sequential fast path: advance without seeking when target is within one GOP ahead.
        if (nextExpected >= 0 && target >= nextExpected && (target - nextExpected) <= gop) {
            const int maxReads = std::max(64, gop * 2 + 16);
            bool      needSeek = false;
            for (int step = 0; step < maxReads; ++step) {
                ComPtr<IMFSample> sample;
                LONGLONG          ts  = 0;
                bool              eof = false;
                if (!readNextSample(sample, ts, eof)) {
                    nextExpected = -1;
                    return nullptr;
                }
                if (!sample) {
                    nextExpected = -1;
                    needSeek     = true;
                    break;
                }
                const int decodedIdx = timestampToIndex(ts);
                nextExpected = eof ? -1 : (decodedIdx + 1);
                if (decodedIdx < target) {
                    continue;
                }
                if (decodedIdx == target) {
                    return storeSampleInLru(target, sample.get());
                }
                nextExpected = -1;
                needSeek     = true;
                break;
            }
            if (!needSeek) {
                nextExpected = -1;
                return nullptr;
            }
        }

        // Closed-GOP random seek path: aim directly at IDR gopStart (+small rounding bias)
        // and fall back to -5 ms / prior GOP if a container ever overshoots target.
        const int gopStart = (target / gop) * gop;
        bool      overshot = false;
        const unsigned char* rgb = seekToGopAndRead(gopStart, target, false, overshot);
        if (rgb != nullptr) return rgb;

        if (gopStart > 0) {
            const int retryStart    = overshot ? std::max(0, gopStart - gop) : gopStart;
            bool      retryOvershot = false;
            rgb = seekToGopAndRead(retryStart, target, true, retryOvershot);
            if (rgb != nullptr) return rgb;
            if (retryOvershot && retryStart > 0) {
                bool dummy = false;
                rgb = seekToGopAndRead(std::max(0, retryStart - gop), target, true, dummy);
                if (rgb != nullptr) return rgb;
            }
        }
        ofLogError("Mp4RandomReader") << "failed to decode video frame " << target
                                      << " (gop=" << gop << " total=" << frameCount << ")";
        return nullptr;
    }

    bool open(const std::string& mp4Path,
              int expectedW,
              int expectedH,
              int expectedFrames,
              double expectedFps,
              int gopSize,
              int fpsNum,
              int fpsDen) {
        close();

        if (mp4Path.empty() || expectedW <= 0 || expectedH <= 0 || expectedW > 32768 || expectedH > 32768 ||
            expectedFrames <= 0 || gopSize < 1) {
            ofLogError("Mp4RandomReader") << "open(): invalid arguments (" << expectedW << "x" << expectedH
                                          << " frames=" << expectedFrames << " gop=" << gopSize << ")";
            return false;
        }

        double dur100ns = 0.0;
        double effFps   = expectedFps;
        if (fpsNum > 0 && fpsDen > 0) {
            dur100ns = 1e7 * static_cast<double>(fpsDen) / static_cast<double>(fpsNum);
            effFps   = static_cast<double>(fpsNum) / static_cast<double>(fpsDen);
        } else if (std::isfinite(expectedFps) && expectedFps > 0.001 && expectedFps < 1000.0) {
            dur100ns = 1e7 / expectedFps;
        } else {
            ofLogError("Mp4RandomReader") << "open(): invalid fps (" << expectedFps << ")";
            return false;
        }
        if (!std::isfinite(dur100ns) || dur100ns <= 100.0) {
            ofLogError("Mp4RandomReader") << "open(): non-finite or invalid frame duration";
            return false;
        }

        std::wstring widePath;
        if (!resolveExistingRegularFileW(mp4Path, widePath)) {
            ofLogError("Mp4RandomReader") << "open(): file does not exist: " << mp4Path;
            return false;
        }

        if (!ensureThreadComInit()) {
            ofLogError("Mp4RandomReader") << "open(): CoInitializeEx failed";
            return false;
        }

        HRESULT hr = ::MFStartup(MF_VERSION, MFSTARTUP_LITE);
        if (FAILED(hr)) {
            ofLogError("Mp4RandomReader") << "open(): MFStartup failed: " << formatHr(hr);
            return false;
        }
        mfStarted = true;

        width         = expectedW;
        height        = expectedH;
        frameCount    = expectedFrames;
        fps           = effFps;
        gop           = gopSize;
        frameDur100ns = dur100ns;
        frameBytes    = static_cast<std::size_t>(expectedW) * static_cast<std::size_t>(expectedH) * 3u;

        // Try native NV12 first (avoids MF's single-threaded CColorConvertDMO on skipped GOP frames:
        // ~8x faster sequential decode and ~5x faster closed-GOP seeks); fall back to RGB32 + VP if NV12 fails.
        auto initReaderWithMode = [&](bool useNv12) -> bool {
            reader.reset();
            outputIsNv12       = false;
            codedW             = 0;
            codedH             = 0;
            cropX              = 0;
            cropY              = 0;
            visW               = 0;
            visH               = 0;
            defaultStride      = 0;
            baseTimestamp100ns = 0;
            clearLru();

            ComPtr<IMFAttributes> attrs;
            if (!useNv12) {
                hr = ::MFCreateAttributes(attrs.put(), 2);
                if (FAILED(hr) || !attrs) return false;
                hr = attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
                if (FAILED(hr)) return false;
            }

            hr = ::MFCreateSourceReaderFromURL(widePath.c_str(), attrs.get(), reader.put());
            if (FAILED(hr) || !reader) return false;

            if (FAILED(reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE)) ||
                FAILED(reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), TRUE))) {
                return false;
            }

            ComPtr<IMFMediaType> outType;
            if (FAILED(::MFCreateMediaType(outType.put())) || !outType) return false;
            if (FAILED(outType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video)) ||
                FAILED(outType->SetGUID(MF_MT_SUBTYPE, useNv12 ? MFVideoFormat_NV12 : MFVideoFormat_RGB32))) {
                return false;
            }
            hr = reader->SetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                             nullptr, outType.get());
            if (FAILED(hr)) return false;

            if (!refreshMediaType()) return false;

            // Probe frame 0 immediately to verify decodability, capture stream t0 offset, and warm LRU slot 0.
            ComPtr<IMFSample> firstSample;
            LONGLONG          firstTs  = 0;
            bool              firstEof = false;
            if (!readNextSample(firstSample, firstTs, firstEof) || !firstSample) return false;
            baseTimestamp100ns = firstTs;
            if (storeSampleInLru(0, firstSample.get()) == nullptr) return false;

            nextExpected = firstEof ? -1 : 1;
            return true;
        };

        if (!initReaderWithMode(true)) {
            ofLogVerbose("Mp4RandomReader") << "open(): NV12 path unavailable for " << mp4Path
                                            << ", falling back to RGB32+VP";
            if (!initReaderWithMode(false)) {
                ofLogError("Mp4RandomReader") << "open(): failed to initialize NV12 and RGB32+VP reader for "
                                              << mp4Path << " (last hr=" << formatHr(hr) << ")";
                close();
                return false;
            }
        }

        opened = true;
        return true;
    }
#else
    const unsigned char* decodeFrameToLru(int) { return nullptr; }

    bool open(const std::string&, int, int, int, double, int, int, int) {
        ofLogError("Mp4RandomReader") << "open(): Media Foundation v3 reader is only supported on Windows";
        return false;
    }
#endif
};

Mp4RandomReader::Mp4RandomReader() : impl_(std::make_unique<Impl>()) {}

Mp4RandomReader::~Mp4RandomReader() = default;

bool Mp4RandomReader::open(const std::string& mp4Path,
                           int expectedW,
                           int expectedH,
                           int expectedFrames,
                           double expectedFps,
                           int gopSize,
                           int fpsNum,
                           int fpsDen) {
    return impl_ && impl_->open(mp4Path, expectedW, expectedH, expectedFrames, expectedFps, gopSize, fpsNum, fpsDen);
}

void Mp4RandomReader::close() {
    if (impl_) impl_->close();
}

bool Mp4RandomReader::isOpen() const {
    return impl_ && impl_->opened;
}

bool Mp4RandomReader::readVideoFrame(int videoFrameIndex, ofPixels& outRgb) {
    if (!impl_ || !impl_->opened) return false;
    if (videoFrameIndex < 0 || videoFrameIndex >= impl_->frameCount) return false;
#ifdef _WIN32
    ensureThreadComInit();
#endif

    const unsigned char* rgb = impl_->decodeFrameToLru(videoFrameIndex);
    if (rgb == nullptr) return false;

    if (static_cast<int>(outRgb.getWidth()) != impl_->width ||
        static_cast<int>(outRgb.getHeight()) != impl_->height ||
        outRgb.getNumChannels() != 3 ||
        outRgb.getPixelFormat() != OF_PIXELS_RGB) {
        outRgb.allocate(impl_->width, impl_->height, OF_PIXELS_RGB);
    }
    std::memcpy(outRgb.getData(), rgb, impl_->frameBytes);
    return true;
}

bool Mp4RandomReader::readVideoFrameRows(int videoFrameIndex, int y0, int y1, unsigned char* dst) {
    if (!impl_ || !impl_->opened || dst == nullptr) return false;
    if (videoFrameIndex < 0 || videoFrameIndex >= impl_->frameCount) return false;
    if (y0 < 0 || y1 <= y0 || y1 > impl_->height) return false;
#ifdef _WIN32
    ensureThreadComInit();
#endif

    const unsigned char* rgb = impl_->decodeFrameToLru(videoFrameIndex);
    if (rgb == nullptr) return false;

    const std::size_t rowBytes = static_cast<std::size_t>(impl_->width) * 3u;
    const std::size_t offset   = static_cast<std::size_t>(y0) * rowBytes;
    const std::size_t bytes    = static_cast<std::size_t>(y1 - y0) * rowBytes;
    std::memcpy(dst, rgb + offset, bytes);
    return true;
}

int Mp4RandomReader::width() const {
    return impl_ ? impl_->width : 0;
}

int Mp4RandomReader::height() const {
    return impl_ ? impl_->height : 0;
}

int Mp4RandomReader::frameCount() const {
    return impl_ ? impl_->frameCount : 0;
}

double Mp4RandomReader::fps() const {
    return impl_ ? impl_->fps : 0.0;
}

bool Mp4RandomReader::encodeClosedGopTestClip(const std::string& mp4Path,
                                              int width,
                                              int height,
                                              int frames,
                                              int gopSize,
                                              int fpsNum,
                                              int fpsDen,
                                              std::string* errOut) {
    auto fail = [&](const std::string& msg) -> bool {
        if (errOut != nullptr) *errOut = msg;
        ofLogError("Mp4RandomReader") << "encodeClosedGopTestClip(): " << msg;
        return false;
    };

#ifndef _WIN32
    (void)mp4Path; (void)width; (void)height; (void)frames; (void)gopSize; (void)fpsNum; (void)fpsDen;
    return fail("only supported on Windows");
#else
    if (mp4Path.empty() || width <= 0 || height <= 0 || width > 16384 || height > 16384 ||
        (width % 2) != 0 || (height % 2) != 0 ||
        frames <= 0 || gopSize < 1 || fpsNum <= 0 || fpsDen <= 0) {
        return fail("invalid encoding parameters");
    }

    std::wstring wideOut;
    if (!mbToWide(CP_UTF8, MB_ERR_INVALID_CHARS, mp4Path, wideOut)) {
        if (!mbToWide(CP_ACP, 0, mp4Path, wideOut)) {
            return fail("invalid path encoding");
        }
    }
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path p(wideOut);
        const fs::path absP = fs::absolute(p, ec);
        if (!ec && !absP.empty()) wideOut = absP.wstring();
    }

    ScopedComInit com;
    if (!com.ok()) return fail("COM initialization failed");

    HRESULT hr = ::MFStartup(MF_VERSION, MFSTARTUP_LITE);
    if (FAILED(hr)) return fail("MFStartup failed: " + formatHr(hr));

    struct MfShutdownGuard {
        ~MfShutdownGuard() { ::MFShutdown(); }
    } mfGuard;

    ComPtr<IMFAttributes> attrs;
    hr = ::MFCreateAttributes(attrs.put(), 2);
    if (FAILED(hr) || !attrs) return fail("MFCreateAttributes failed: " + formatHr(hr));
    attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, FALSE);
    attrs->SetUINT32(MF_SINK_WRITER_DISABLE_THROTTLING, TRUE);

    ComPtr<IMFSinkWriter> writer;
    hr = ::MFCreateSinkWriterFromURL(wideOut.c_str(), nullptr, attrs.get(), writer.put());
    if (FAILED(hr) || !writer) return fail("MFCreateSinkWriterFromURL failed: " + formatHr(hr));

    ComPtr<IMFMediaType> outType;
    hr = ::MFCreateMediaType(outType.put());
    if (FAILED(hr) || !outType) return fail("MFCreateMediaType(out) failed: " + formatHr(hr));
    outType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    outType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    outType->SetUINT32(MF_MT_AVG_BITRATE, 4000000u);
    outType->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    outType->SetUINT32(MF_MT_MPEG2_PROFILE, static_cast<UINT32>(eAVEncH264VProfile_Base));
    ::MFSetAttributeSize(outType.get(), MF_MT_FRAME_SIZE, static_cast<UINT32>(width), static_cast<UINT32>(height));
    ::MFSetAttributeRatio(outType.get(), MF_MT_FRAME_RATE, static_cast<UINT32>(fpsNum), static_cast<UINT32>(fpsDen));
    ::MFSetAttributeRatio(outType.get(), MF_MT_PIXEL_ASPECT_RATIO, 1u, 1u);

    DWORD streamIdx = 0;
    hr = writer->AddStream(outType.get(), &streamIdx);
    if (FAILED(hr)) return fail("AddStream(H264) failed: " + formatHr(hr));

    ComPtr<IMFMediaType> inType;
    hr = ::MFCreateMediaType(inType.put());
    if (FAILED(hr) || !inType) return fail("MFCreateMediaType(in) failed: " + formatHr(hr));
    inType->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    inType->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12);
    inType->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    inType->SetUINT32(MF_MT_DEFAULT_STRIDE, static_cast<UINT32>(width));
    ::MFSetAttributeSize(inType.get(), MF_MT_FRAME_SIZE, static_cast<UINT32>(width), static_cast<UINT32>(height));
    ::MFSetAttributeRatio(inType.get(), MF_MT_FRAME_RATE, static_cast<UINT32>(fpsNum), static_cast<UINT32>(fpsDen));
    ::MFSetAttributeRatio(inType.get(), MF_MT_PIXEL_ASPECT_RATIO, 1u, 1u);

    // Pass closed-GOP interval via pEncodingParameters to SetInputMediaType (Baseline profile guarantees bf=0).
    static constexpr GUID kCodGopSize = { STATIC_CODECAPI_AVEncMPVGOPSize };
    ComPtr<IMFAttributes> encParams;
    if (SUCCEEDED(::MFCreateAttributes(encParams.put(), 1)) && encParams) {
        encParams->SetUINT32(kCodGopSize, static_cast<UINT32>(gopSize));
    }

    hr = writer->SetInputMediaType(streamIdx, inType.get(), encParams.get());
    if (FAILED(hr)) return fail("SetInputMediaType(NV12) failed: " + formatHr(hr));

    hr = writer->BeginWriting();
    if (FAILED(hr)) return fail("BeginWriting failed: " + formatHr(hr));

    const double      dur100ns = 1e7 * static_cast<double>(fpsDen) / static_cast<double>(fpsNum);
    const std::size_t yBytes   = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t uvBytes  = yBytes / 2u;
    const std::size_t yuvBytes = yBytes + uvBytes;
    cv::Mat           rgbMat(height, width, CV_8UC3);
    cv::Mat           i420Mat;
    const int         halfW = width / 2;
    const int         halfH = height / 2;

    try {
        for (int f = 0; f < frames; ++f) {
            const unsigned char bgR = static_cast<unsigned char>(40 + (f % 60));
            const unsigned char bgG = static_cast<unsigned char>(50 + ((f * 2) % 60));
            const unsigned char bgB = static_cast<unsigned char>(60 + ((f * 3) % 60));
            const int barX = (f * 5) % std::max(1, halfW - 32);
            const int barY = (f * 3) % std::max(1, halfH - 24);

            for (int y = 0; y < height; ++y) {
                unsigned char* row = rgbMat.ptr<unsigned char>(y);
                if (y < halfH) {
                    for (int x = 0; x < halfW; ++x) {
                        row[x * 3 + 0] = 220; row[x * 3 + 1] = 30; row[x * 3 + 2] = 30;
                    }
                    for (int x = halfW; x < width; ++x) {
                        row[x * 3 + 0] = 30; row[x * 3 + 1] = 220; row[x * 3 + 2] = 30;
                    }
                } else {
                    const int ly = y - halfH;
                    const bool inBarY = (ly >= barY && ly < barY + 24);
                    for (int x = 0; x < halfW; ++x) {
                        row[x * 3 + 0] = 30; row[x * 3 + 1] = 30; row[x * 3 + 2] = 220;
                    }
                    for (int x = halfW; x < width; ++x) {
                        const int lx = x - halfW;
                        if (inBarY && lx >= barX && lx < barX + 32) {
                            row[x * 3 + 0] = 245; row[x * 3 + 1] = 245; row[x * 3 + 2] = 40;
                        } else {
                            row[x * 3 + 0] = bgR; row[x * 3 + 1] = bgG; row[x * 3 + 2] = bgB;
                        }
                    }
                }
            }

            cv::cvtColor(rgbMat, i420Mat, cv::COLOR_RGB2YUV_I420);
            if (!i420Mat.isContinuous()) i420Mat = i420Mat.clone();

            ComPtr<IMFMediaBuffer> buf;
            hr = ::MFCreateMemoryBuffer(static_cast<DWORD>(yuvBytes), buf.put());
            if (FAILED(hr) || !buf) return fail("MFCreateMemoryBuffer failed: " + formatHr(hr));

            BYTE* dst = nullptr;
            hr = buf->Lock(&dst, nullptr, nullptr);
            if (FAILED(hr) || dst == nullptr) return fail("buffer Lock failed: " + formatHr(hr));
            // Pack I420 (Y, U, V) into NV12 (Y, interleaved UV).
            std::memcpy(dst, i420Mat.data, yBytes);
            const unsigned char* uPlane = i420Mat.data + yBytes;
            const unsigned char* vPlane = uPlane + (yBytes / 4u);
            unsigned char*       uvDst  = dst + yBytes;
            const std::size_t    chromaCount = yBytes / 4u;
            for (std::size_t k = 0; k < chromaCount; ++k) {
                uvDst[k * 2u + 0u] = uPlane[k];
                uvDst[k * 2u + 1u] = vPlane[k];
            }
            buf->Unlock();
            buf->SetCurrentLength(static_cast<DWORD>(yuvBytes));

            ComPtr<IMFSample> sample;
            hr = ::MFCreateSample(sample.put());
            if (FAILED(hr) || !sample) return fail("MFCreateSample failed: " + formatHr(hr));
            sample->AddBuffer(buf.get());

            const LONGLONG ts0 = static_cast<LONGLONG>(std::llround(static_cast<double>(f) * dur100ns));
            const LONGLONG ts1 = static_cast<LONGLONG>(std::llround(static_cast<double>(f + 1) * dur100ns));
            sample->SetSampleTime(ts0);
            sample->SetSampleDuration(std::max<LONGLONG>(1LL, ts1 - ts0));

            hr = writer->WriteSample(streamIdx, sample.get());
            if (FAILED(hr)) return fail("WriteSample(" + std::to_string(f) + ") failed: " + formatHr(hr));
        }
    } catch (const std::exception& e) {
        return fail(std::string("exception during encode: ") + e.what());
    } catch (...) {
        return fail("unknown exception during encode");
    }

    hr = writer->Finalize();
    if (FAILED(hr)) return fail("Finalize failed: " + formatHr(hr));
    return true;
#endif
}

} // namespace bv
