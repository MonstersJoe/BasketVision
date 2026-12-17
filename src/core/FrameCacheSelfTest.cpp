// FrameCacheSelfTest.cpp -- Stage 0 self-test (F-01..F-11).
//
// Execution environment: runs in main() after ofInit() and before ofCreateWindow(),
// with NO GL context. Never reference ofTexture / ofFbo / ofDraw* here.
//
// Default mode (`fullVideo == false`) runs a fast, deterministic, low-disk
// (< 50 MB) synthetic cache suite covering open(), build() reuse, readFrame(),
// readFrameRows(), JsonScan edge cases, Unicode UTF-8 paths, and RAII cleanup.
// Full video mode (`fullVideo == true` or `BV_FRAMECACHE_FULL=1`) tests full
// decode of bin/data/nba_20241212_q02_wide01.mp4 with RAII cleanup of both
// cacheA and cacheB on exit.

#include "FrameCacheSelfTest.h"

#include "FrameCache.h"
#include "PathUtil.h"
#include "io/Mp4RandomReader.h"

#include "ofLog.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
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
using Clock   = std::chrono::steady_clock;

// Test clip (60 s 720p clip from DATA.md)
constexpr const char* kVideoName   = "nba_20241212_q02_wide01.mp4";
constexpr int         kExpectW     = 1280;
constexpr int         kExpectH     = 720;
constexpr float       kExpectFps   = 29.97f;
constexpr int         kExpectFrame = 1799;
constexpr int         kFrameSlack  = 2;      // Frame count tolerance: +/- 2
constexpr float       kFpsSlack    = 0.05f;  // FPS tolerance
constexpr double      kFastOpenMs  = 200.0;  // Threshold in ms proving F-02/F-09 did not re-decode

double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string joinPath(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    const char c = a.back();
    if (c == '/' || c == '\\') return a + b;
    return a + "/" + b;
}

bool removeTree(const std::string& dir) {
    fs::path p;
    if (!pathutil::makeFsPath(dir, p)) return false;
    std::error_code ec;
    fs::remove_all(p, ec);
    return !ec;
}

long long fileSize(const std::string& path) {
    fs::path p;
    if (!pathutil::makeFsPath(path, p)) return -1;
    std::error_code ec;
    const std::uintmax_t v = fs::file_size(p, ec);
    return ec ? -1 : static_cast<long long>(v);
}

bool createDirs(const std::string& dir) {
    fs::path p;
    if (!pathutil::makeFsPath(dir, p)) return false;
    std::error_code ec;
    fs::create_directories(p, ec);
    return !ec;
}

bool writeBinaryFile(const std::string& path, const void* data, std::size_t bytes) {
    fs::path p;
    if (!pathutil::makeFsPath(path, p)) return false;
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (bytes > 0) {
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    out.flush();
    return static_cast<bool>(out);
}

bool writeTextFile(const std::string& path, const std::string& text) {
    return writeBinaryFile(path, text.data(), text.size());
}

struct DirCleanupGuard {
    std::vector<std::string> dirs;
    ~DirCleanupGuard() {
        for (const std::string& d : dirs) {
            if (!d.empty()) removeTree(d);
        }
    }
};

struct LogLevelGuard {
    ofLogLevel prev = ofGetLogLevel();
    explicit LogLevelGuard(ofLogLevel tempLevel) {
        ofSetLogLevel("FrameCache", tempLevel);
        ofSetLogLevel("VideoDecoder", tempLevel);
        ofSetLogLevel("Mp4RandomReader", tempLevel);
    }
    ~LogLevelGuard() {
        ofSetLogLevel("FrameCache", prev);
        ofSetLogLevel("VideoDecoder", prev);
        ofSetLogLevel("Mp4RandomReader", prev);
    }
};

bool isFullVideoEnvEnabled() {
#ifdef _WIN32
    wchar_t buf[16]{};
    const DWORD len = ::GetEnvironmentVariableW(L"BV_FRAMECACHE_FULL", buf, 16);
    return len == 1 && buf[0] == L'1';
#else
    const char* v = std::getenv("BV_FRAMECACHE_FULL");
    return v != nullptr && std::string_view(v) == "1";
#endif
}

std::string resolveSyntheticBase(const std::string& dataDir) {
    if (!dataDir.empty()) return joinPath(dataDir, "cache");
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec);
    if (!ec && !tmp.empty()) return pathutil::pathToUtf8(tmp);
    return ".";
}

std::uint64_t fnv1a(const ofPixels& px) {
    const unsigned char* d = px.getData();
    const std::size_t    n = static_cast<std::size_t>(px.getWidth()) * static_cast<std::size_t>(px.getHeight()) *
                          static_cast<std::size_t>(px.getNumChannels());
    std::uint64_t h = 1469598103934665603ull;
    if (d == nullptr) return 0ull;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(d[i]);
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex64(std::uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

struct FrameDiff {
    std::size_t bytes     = 0;   // 0 indicates size mismatch or missing data
    std::size_t differing = 0;
    double      meanAbs   = 0.0;
};

FrameDiff comparePixels(const ofPixels& a, const ofPixels& b) {
    FrameDiff d;
    const std::size_t na = static_cast<std::size_t>(a.getWidth()) * static_cast<std::size_t>(a.getHeight()) *
                           static_cast<std::size_t>(a.getNumChannels());
    const std::size_t nb = static_cast<std::size_t>(b.getWidth()) * static_cast<std::size_t>(b.getHeight()) *
                           static_cast<std::size_t>(b.getNumChannels());
    if (na == 0 || na != nb || a.getData() == nullptr || b.getData() == nullptr) return d;

    const unsigned char* pa  = a.getData();
    const unsigned char* pb  = b.getData();
    unsigned long long   sum = 0ull;
    for (std::size_t i = 0; i < na; ++i) {
        const int dv = static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
        if (dv != 0) ++d.differing;
        sum += static_cast<unsigned long long>(dv < 0 ? -dv : dv);
    }
    d.bytes   = na;
    d.meanAbs = static_cast<double>(sum) / static_cast<double>(na);
    return d;
}

#ifdef _WIN32
std::wstring resolvePythonExeFromPathW() {
    const DWORD need = ::GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (need == 0) return {};
    std::wstring pathEnv(static_cast<std::size_t>(need), L'\0');
    const DWORD got = ::GetEnvironmentVariableW(L"PATH", pathEnv.data(), need);
    if (got == 0) return {};
    pathEnv.resize(static_cast<std::size_t>(got));

    std::size_t pos = 0;
    std::error_code ec;
    while (pos <= pathEnv.size()) {
        const std::size_t sep = pathEnv.find(L';', pos);
        std::wstring dir = (sep == std::wstring::npos)
                               ? pathEnv.substr(pos)
                               : pathEnv.substr(pos, sep - pos);
        while (!dir.empty() && (dir.front() == L'"' || dir.front() == L' ')) dir.erase(dir.begin());
        while (!dir.empty() && (dir.back() == L'"' || dir.back() == L' ')) dir.pop_back();
        if (!dir.empty() && dir != L"." && dir != L".\\" && dir != L"./") {
            const fs::path cand = fs::path(dir) / L"python.exe";
            ec.clear();
            if (fs::is_regular_file(cand, ec) && !ec) {
                return cand.wstring();
            }
        }
        if (sep == std::wstring::npos) break;
        pos = sep + 1;
    }
    return {};
}
#endif

bool generateSyntheticV3Mp4(const std::string& v3Dir,
                            const std::string& mp4Path,
                            int w,
                            int h,
                            int frames,
                            int gop,
                            std::string& detailOut) {
    const std::string scriptPath = joinPath(v3Dir, "_gen_v3_test.py");
    std::ostringstream py;
    py << "import shutil, subprocess, sys\n"
       << "out_mp4 = sys.argv[1]\n"
       << "w, h, n, gop = " << w << ", " << h << ", " << frames << ", " << gop << "\n"
       << "ffmpeg = None\n"
       << "err_imp = ''\n"
       << "try:\n"
       << "    import imageio_ffmpeg\n"
       << "    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()\n"
       << "except Exception as ex:\n"
       << "    err_imp = repr(ex)\n"
       << "    ffmpeg = shutil.which('ffmpeg')\n"
       << "if not ffmpeg:\n"
       << "    sys.stderr.write(f'ffmpeg unavailable: {err_imp}\\n')\n"
       << "    sys.exit(2)\n"
       << "cmd = [\n"
       << "    ffmpeg, '-y', '-loglevel', 'error',\n"
       << "    '-f', 'rawvideo', '-pix_fmt', 'rgb24',\n"
       << "    '-s', f'{w}x{h}', '-framerate', '60000/1001', '-i', 'pipe:0',\n"
       << "    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '24',\n"
       << "    '-profile:v', 'high', '-level:v', '4.1', '-pix_fmt', 'yuv420p',\n"
       << "    '-g', str(gop), '-keyint_min', str(gop), '-sc_threshold', '0', '-bf', '0',\n"
       << "    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',\n"
       << "    '-movflags', '+faststart', '-an', out_mp4\n"
       << "]\n"
       << "proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)\n"
       << "half_w, half_h = w // 2, h // 2\n"
       << "top_row = (bytes((220, 30, 30)) * half_w) + (bytes((30, 220, 30)) * half_w)\n"
       << "top_half = top_row * half_h\n"
       << "blue_left = bytes((30, 30, 220)) * half_w\n"
       << "for f in range(n):\n"
       << "    bg = bytes((40 + (f % 60), 50 + ((f * 2) % 60), 60 + ((f * 3) % 60)))\n"
       << "    bar_x = (f * 5) % (half_w - 32)\n"
       << "    bar_y = (f * 3) % (half_h - 24)\n"
       << "    plain_row = blue_left + (bg * half_w)\n"
       << "    bar_row = blue_left + (bg * bar_x) + (bytes((245, 245, 40)) * 32) + (bg * (half_w - bar_x - 32))\n"
       << "    bot_half = (plain_row * bar_y) + (bar_row * 24) + (plain_row * (half_h - bar_y - 24))\n"
       << "    proc.stdin.write(top_half + bot_half)\n"
       << "proc.stdin.close()\n"
       << "err_bytes = proc.stderr.read()\n"
       << "rc = proc.wait()\n"
       << "if rc != 0:\n"
       << "    sys.stderr.write(err_bytes.decode('utf-8', 'replace'))\n"
       << "sys.exit(rc)\n";

    if (!writeTextFile(scriptPath, py.str())) {
        detailOut = "failed to write temp generator script";
        return false;
    }

#ifdef _WIN32
    // In headless Windows sandboxes where user32.dll cannot initialize, child ffmpeg.exe
    // also fails DLL init (0xC0000142); use the inbox Media Foundation H.264 encoder directly.
    bool canSpawnGuiChild = false;
    if (HMODULE hU32 = ::LoadLibraryExW(L"user32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        canSpawnGuiChild = true;
        ::FreeLibrary(hU32);
    }
    if (!canSpawnGuiChild) {
        std::string mfErr;
        if (Mp4RandomReader::encodeClosedGopTestClip(mp4Path, w, h, frames, gop, 60000, 1001, &mfErr) &&
            fileSize(mp4Path) > 0) {
            std::error_code rmEc;
            fs::path scriptFs;
            if (pathutil::makeFsPath(scriptPath, scriptFs)) fs::remove(scriptFs, rmEc);
            return true;
        }
        detailOut = "mfEncode failed: " + mfErr;
        return false;
    }

    fs::path scriptFs;
    fs::path mp4Fs;
    fs::path logFs;
    const std::string logPath = joinPath(v3Dir, "_gen_v3_test.log");
    if (!pathutil::makeFsPath(scriptPath, scriptFs) ||
        !pathutil::makeFsPath(mp4Path, mp4Fs) ||
        !pathutil::makeFsPath(logPath, logFs)) {
        detailOut = "invalid wide path for generator";
        return false;
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hLog = ::CreateFileW(logFs.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                                &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE hNul = ::CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    const std::wstring pythonExe = resolvePythonExeFromPathW();
    std::wstring cmdLine = L"python -X utf8 \"" + scriptFs.wstring() + L"\" \"" + mp4Fs.wstring() + L"\"";
    std::vector<wchar_t> cmdBuf(cmdLine.begin(), cmdLine.end());
    cmdBuf.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    if (hLog != INVALID_HANDLE_VALUE && hNul != INVALID_HANDLE_VALUE) {
        si.dwFlags    = STARTF_USESTDHANDLES;
        si.hStdInput  = hNul;
        si.hStdOutput = hLog;
        si.hStdError  = hLog;
    }
    PROCESS_INFORMATION pi{};
    const BOOL created = (!pythonExe.empty()) ? ::CreateProcessW(
        pythonExe.c_str(), cmdBuf.data(), nullptr, nullptr,
        (hLog != INVALID_HANDLE_VALUE && hNul != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)
        : FALSE;
    if (hLog != INVALID_HANDLE_VALUE) ::CloseHandle(hLog);
    if (hNul != INVALID_HANDLE_VALUE) ::CloseHandle(hNul);
    if (!created) {
        std::string mfErr;
        if (Mp4RandomReader::encodeClosedGopTestClip(mp4Path, w, h, frames, gop, 60000, 1001, &mfErr) &&
            fileSize(mp4Path) > 0) {
            std::error_code rmEc;
            fs::remove(scriptFs, rmEc);
            fs::remove(logFs, rmEc);
            return true;
        }
        detailOut = "CreateProcessW(python) failed win32=" + std::to_string(::GetLastError()) +
                    " mfFallback=" + mfErr;
        return false;
    }
    const DWORD waitRes = ::WaitForSingleObject(pi.hProcess, 30000);
    DWORD exitCode = 1;
    const BOOL gotExit = (waitRes == WAIT_OBJECT_0) && ::GetExitCodeProcess(pi.hProcess, &exitCode);
    if (waitRes != WAIT_OBJECT_0) {
        ::TerminateProcess(pi.hProcess, 1);
    }
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    std::string logText;
    {
        std::ifstream lin(logFs, std::ios::binary);
        if (lin) {
            logText.assign((std::istreambuf_iterator<char>(lin)), std::istreambuf_iterator<char>());
            for (char& ch : logText) {
                if (ch == '\r' || ch == '\n') ch = ' ';
            }
            if (logText.size() > 512u) logText.resize(512u);
        }
    }
    std::error_code ec;
    fs::remove(scriptFs, ec);
    ec.clear();
    fs::remove(logFs, ec);

    if (!gotExit || exitCode != 0) {
        std::string mfErr;
        if (Mp4RandomReader::encodeClosedGopTestClip(mp4Path, w, h, frames, gop, 60000, 1001, &mfErr) &&
            fileSize(mp4Path) > 0) {
            return true;
        }
        detailOut = "ffmpeg exit=" + std::to_string(exitCode) + " mfFallback=" + mfErr;
        if (!logText.empty()) detailOut += " stderr=" + logText;
        return false;
    }
    return fileSize(mp4Path) > 0;
#else
    detailOut = "v3 self-test generator requires Windows";
    return false;
#endif
}

std::vector<FrameCacheTestResult> runSyntheticSelfTest(const std::string&         dataDir,
                                                       FrameCacheSelfTestSummary& summary) {
    std::vector<FrameCacheTestResult> results;
    const auto add = [&results](const std::string& id, const std::string& title, bool pass,
                                const std::string& detail) {
        FrameCacheTestResult r;
        r.id     = id;
        r.title  = title;
        r.pass   = pass;
        r.detail = detail;
        results.push_back(std::move(r));
    };

    const std::string baseRoot = resolveSyntheticBase(dataDir);
    // Include UTF-8 Greek + CJK characters so Windows Unicode path handling is exercised every run.
    const std::string tempRoot =
        joinPath(baseRoot, "_fc_selftest_\xCE\xB1\xCE\xB2_\xE6\xB5\x8B\xE8\xAF\x95");
    const std::string srcName   = "synthetic_\xCE\xB1.mp4";
    const std::string cacheA    = joinPath(tempRoot, "clip_a");
    const std::string cacheB    = joinPath(tempRoot, "clip_b");
    const std::string metaProbe = joinPath(tempRoot, "meta_probe");

    summary.videoPath = joinPath(tempRoot, srcName);
    summary.cacheDirA = cacheA;
    summary.cacheDirB = cacheB;

    // Destroyed LAST (after all FrameCache instances close their file handles).
    DirCleanupGuard cleanup;
    cleanup.dirs.push_back(tempRoot);
    removeTree(tempRoot);

    constexpr int   kW      = 32;
    constexpr int   kH      = 24;
    constexpr int   kFrames = 16;
    constexpr float kFps    = 30.f;
    const std::size_t frameBytes = static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH) * 3u;
    const std::size_t totalBytes = static_cast<std::size_t>(kFrames) * frameBytes;

    std::vector<unsigned char> syntheticRaw(totalBytes, 0);
    for (int f = 0; f < kFrames; ++f) {
        unsigned char* fp = syntheticRaw.data() + static_cast<std::size_t>(f) * frameBytes;
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * kW + static_cast<std::size_t>(x)) * 3u;
                fp[idx + 0] = static_cast<unsigned char>((f * 37 + x * 5 + y * 3) & 0xFF);
                fp[idx + 1] = static_cast<unsigned char>((f * 53 + x * 7 + y * 11) & 0xFF);
                fp[idx + 2] = static_cast<unsigned char>((f * 71 + x * 13 + y * 17) & 0xFF);
            }
        }
    }

    const bool dirOk = createDirs(cacheA) && createDirs(cacheB) && createDirs(metaProbe);
    const std::string framesA = joinPath(cacheA, "frames.bin");
    const std::string metaA   = joinPath(cacheA, "meta.json");
    const std::string validMetaJson =
        "{ \"version\":1, \"w\":32, \"h\":24, \"fps\":30.000000, \"frames\":16, \"src\":\"" + srcName + "\" }\n";

    const Clock::time_point tSetup0 = Clock::now();
    const bool wroteA = dirOk &&
                        writeBinaryFile(framesA, syntheticRaw.data(), syntheticRaw.size()) &&
                        writeTextFile(metaA, validMetaJson);

    FrameCache fcA;
    const bool openedA = wroteA && fcA.open(cacheA);
    summary.buildMs    = msSince(tSetup0);

    // F-01: synthetic cache open roundtrip
    {
        const int   n   = openedA ? fcA.frameCount() : -1;
        const float fps = openedA ? fcA.fps() : 0.f;
        const int   w   = openedA ? fcA.width() : -1;
        const int   h   = openedA ? fcA.height() : -1;
        summary.frameCount = n;
        summary.fps        = fps;
        summary.width      = w;
        summary.height     = h;
        const bool ok = openedA && n == kFrames && w == kW && h == kH &&
                        std::fabs(fps - kFps) < 1e-3f && fcA.sourceName() == srcName;
        std::ostringstream d;
        d << "open=" << (openedA ? "true" : "false") << " frames=" << n << " " << w << "x" << h
          << " fps=" << fps << " srcMatch=" << (fcA.sourceName() == srcName ? "true" : "false");
        add("F-01", "synthetic cache write + open() matches metadata", ok, d.str());
    }

    // F-02: repeated open() fast path (< 200 ms)
    {
        FrameCache probe;
        Clock::time_point t0 = Clock::now();
        const bool ok1 = probe.open(cacheA);
        const double ms1 = msSince(t0);
        t0 = Clock::now();
        const bool ok2 = probe.open(cacheA);
        const double ms2 = msSince(t0);
        summary.reopenMs = std::max(ms1, ms2);
        const bool ok = ok1 && ok2 && summary.reopenMs < kFastOpenMs;
        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(3);
        d << "open#1=" << ms1 << " ms, open#2=" << ms2 << " ms (limit " << kFastOpenMs << " ms)";
        add("F-02", "repeated open() on same cache succeeds in < 200 ms", ok, d.str());
    }

    // F-03: readFrame & readFrameRows byte-exact + distinct
    ofPixels f0, f7, f15;
    {
        const bool r0  = openedA && fcA.readFrame(0, f0);
        const bool r7  = openedA && fcA.readFrame(7, f7);
        const bool r15 = openedA && fcA.readFrame(15, f15);

        const bool exact0  = r0 && f0.getData() != nullptr &&
                             std::memcmp(f0.getData(), syntheticRaw.data(), frameBytes) == 0;
        const bool exact7  = r7 && f7.getData() != nullptr &&
                             std::memcmp(f7.getData(), syntheticRaw.data() + 7u * frameBytes, frameBytes) == 0;
        const bool exact15 = r15 && f15.getData() != nullptr &&
                             std::memcmp(f15.getData(), syntheticRaw.data() + 15u * frameBytes, frameBytes) == 0;

        const FrameDiff d07   = comparePixels(f0, f7);
        const FrameDiff d015  = comparePixels(f0, f15);
        const FrameDiff d715  = comparePixels(f7, f15);
        const bool distinct   = d07.differing > 0 && d015.differing > 0 && d715.differing > 0;

        constexpr int kRow0 = 4;
        constexpr int kRow1 = 16;
        const std::size_t rowStride = static_cast<std::size_t>(kW) * 3u;
        std::vector<unsigned char> rowBuf(static_cast<std::size_t>(kRow1 - kRow0) * rowStride, 0);
        const bool rowOk = openedA && fcA.readFrameRows(7, kRow0, kRow1, rowBuf.data()) &&
                           std::memcmp(rowBuf.data(),
                                       syntheticRaw.data() + 7u * frameBytes + static_cast<std::size_t>(kRow0) * rowStride,
                                       rowBuf.size()) == 0;

        std::ostringstream d;
        d << "exact(0/7/15)=" << (exact0 && exact7 && exact15 ? "true" : "false")
          << " distinct=" << (distinct ? "true" : "false")
          << " readFrameRows=" << (rowOk ? "true" : "false");
        add("F-03", "readFrame(0/7/15) & readFrameRows match byte-for-byte",
            exact0 && exact7 && exact15 && distinct && rowOk, d.str());
    }

    // F-04: frames.bin size exact & truncation rejected
    {
        const long long actual = fileSize(framesA);
        summary.cacheBytes = actual;
        const bool sizeMatch = actual == static_cast<long long>(totalBytes);

        const std::string truncFrames = joinPath(cacheB, "frames.bin");
        const std::string truncMeta   = joinPath(cacheB, "meta.json");
        bool truncRejected = false;
        {
            LogLevelGuard quiet(OF_LOG_SILENT);
            const bool wroteTrunc = writeBinaryFile(truncFrames, syntheticRaw.data(), totalBytes - 1u) &&
                                    writeTextFile(truncMeta, validMetaJson);
            FrameCache fcTrunc;
            truncRejected = wroteTrunc && !fcTrunc.open(cacheB);
        }
        std::ostringstream d;
        d << "frames.bin=" << actual << " B (expect " << totalBytes << " B), truncatedRejected="
          << (truncRejected ? "true" : "false");
        add("F-04", "frames.bin size exact & truncated cache rejected", sizeMatch && truncRejected, d.str());
    }

    // F-05: out-of-bounds indices & invalid row ranges
    {
        ofPixels scratch;
        unsigned char dummyRow[4]{};
        LogLevelGuard quiet(OF_LOG_SILENT);
        const bool neg    = fcA.readFrame(-1, scratch);
        const bool big    = fcA.readFrame(kFrames, scratch);
        const bool rowEq  = fcA.readFrameRows(0, 5, 5, dummyRow);
        const bool rowOob = fcA.readFrameRows(0, 0, kH + 1, dummyRow);
        const bool rowNul = fcA.readFrameRows(0, 0, 1, nullptr);
        const bool ok     = !neg && !big && !rowEq && !rowOob && !rowNul;
        add("F-05", "out-of-bounds readFrame & readFrameRows return false", ok,
            "neg/big/emptyRow/oobRow/null all returned false");
    }

    // F-06: meta.json JsonScan edge cases & version mismatch
    {
        const std::string probeFrames = joinPath(metaProbe, "frames.bin");
        const std::string probeMeta   = joinPath(metaProbe, "meta.json");
        const bool wroteBin = writeBinaryFile(probeFrames, syntheticRaw.data(), frameBytes);

        LogLevelGuard quiet(OF_LOG_SILENT);
        auto checkMeta = [&](const std::string& jsonText, bool expectOpen) -> bool {
            if (!writeTextFile(probeMeta, jsonText)) return false;
            FrameCache probe;
            return probe.open(metaProbe) == expectOpen;
        };

        const bool bomNestedOk = checkMeta(
            "\xEF\xBB\xBF{\"version\":1,\"w\":32,\"h\":24,\"fps\":30.0,\"frames\":1,"
            "\"extra\":{\"arr\":[1,true,false,null,\"ok\"]},\"src\":\"x.mp4\"}",
            true);
        const bool verMismatchRej = checkMeta(
            "{\"version\":2,\"w\":32,\"h\":24,\"fps\":30.0,\"frames\":1,\"src\":\"x.mp4\"}", false);
        const bool badBraceRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":30.0,\"frames\":1,\"extra\":{],\"src\":\"x.mp4\"}", false);
        const bool badKwInArrRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":30.0,\"frames\":1,\"extra\":[truX],\"src\":\"x.mp4\"}", false);
        const bool badNumRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":1.2.3,\"frames\":1,\"src\":\"x.mp4\"}", false);
        const bool badDotRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":.5,\"frames\":1,\"src\":\"x.mp4\"}", false);
        const bool badTrailDotRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":30.,\"frames\":1,\"src\":\"x.mp4\"}", false);
        const bool badSignRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":+-30.0,\"frames\":1,\"src\":\"x.mp4\"}", false);
        const bool badSurrRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":30.0,\"frames\":1,\"src\":\"a\\uD800.mp4\"}", false);
        const bool badTrailRej = checkMeta(
            "{\"version\":1,\"w\":32,\"h\":24,\"fps\":30.0,\"frames\":1,\"src\":\"x.mp4\"} trailing", false);

        const bool ok = wroteBin && bomNestedOk && verMismatchRej && badBraceRej && badKwInArrRej &&
                        badNumRej && badDotRej && badTrailDotRej && badSignRej && badSurrRej && badTrailRej;
        std::ostringstream d;
        d << "bomNested=" << bomNestedOk << " ver2Rej=" << verMismatchRej
          << " badBraceRej=" << badBraceRej << " badKwArrRej=" << badKwInArrRej
          << " badNum/Dot/Sign/Surr/TrailRej="
          << (badNumRej && badDotRej && badTrailDotRej && badSignRej && badSurrRej && badTrailRej);
        add("F-06", "JsonScan handles BOM/nested values and rejects malformed meta.json", ok, d.str());
    }

    // F-07: second cache open parity & failed build cleanup
    {
        const Clock::time_point t0 = Clock::now();
        const bool wroteB = writeBinaryFile(joinPath(cacheB, "frames.bin"), syntheticRaw.data(), syntheticRaw.size()) &&
                            writeTextFile(joinPath(cacheB, "meta.json"), validMetaJson);
        bool openedB = false;
        bool readB   = false;
        FrameDiff diff7{};
        {
            FrameCache fcB;
            openedB = wroteB && fcB.open(cacheB);
            summary.rebuildMs = msSince(t0);
            ofPixels f7b;
            readB = openedB && fcB.readFrame(7, f7b);
            diff7 = comparePixels(f7, f7b);
        }

        bool missingBuildClean = false;
        {
            LogLevelGuard quiet(OF_LOG_SILENT);
            FrameCache fcFail;
            const std::string badVideo = joinPath(tempRoot, "missing_\xCE\xB1.mp4");
            // Corrupt cacheB meta so build() cannot reuse it, then invoke build() with missing video.
            writeTextFile(joinPath(cacheB, "meta.json"), "{\"version\":2}\n");
            const bool built = fcFail.build(badVideo, cacheB);
            missingBuildClean = !built && fileSize(joinPath(cacheB, "meta.json")) < 0 &&
                                fileSize(joinPath(cacheB, "frames.bin.tmp")) < 0;
        }
        const bool ok = openedB && readB && diff7.bytes == frameBytes && diff7.differing == 0 && missingBuildClean;
        std::ostringstream d;
        d << "parityDiffBytes=" << diff7.differing << "/" << diff7.bytes
          << " missingBuildClean=" << (missingBuildClean ? "true" : "false");
        add("F-07", "second cache frame 7 byte-identical & failed build leaves no stale meta", ok, d.str());
    }

    // F-08: Windows Unicode UTF-8 path support & removeTree
    {
        const std::string joined = FrameCache::cacheDirFor(tempRoot, "dir/" + srcName);
        fs::path joinedFs;
        const bool validPath = pathutil::makeFsPath(joined, joinedFs);
        const bool probeRemoved = removeTree(metaProbe) && fileSize(joinPath(metaProbe, "meta.json")) < 0;
        const bool ok = validPath && !joined.empty() && probeRemoved;
        add("F-08", "Unicode UTF-8 path helpers (makeFsPath/fileSize/removeTree) work cleanly", ok,
            "cacheDirFor=" + joined + " probeRemoved=" + (probeRemoved ? "true" : "false"));
    }

    // F-09: build() reuses valid cache in < 200 ms + cleanup
    {
        FrameCache fcHit;
        const Clock::time_point t0 = Clock::now();
        const bool hitBuilt = fcHit.build(summary.videoPath, cacheA);
        const double hitMs  = msSince(t0);
        const bool cleanedB = removeTree(cacheB);
        const bool ok = hitBuilt && fcHit.frameCount() == kFrames && hitMs < kFastOpenMs && cleanedB;
        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(3);
        d << "buildReuse=" << (hitBuilt ? "true" : "false") << " " << hitMs << " ms (limit " << kFastOpenMs
          << " ms), cacheBRemoved=" << (cleanedB ? "true" : "false");
        add("F-09", "build() reuses valid UTF-8 cache without re-decoding (< 200 ms)", ok, d.str());
    }

    // F-10 & F-11: FrameCache v3 closed-GOP H.264 + frames.vidx
    {
        constexpr int kV3W      = 640;
        constexpr int kV3H      = 360;
        constexpr int kV3Frames = 120;
        constexpr int kV3Gop    = 30;
        const std::string v3Dir     = joinPath(tempRoot, "clip_v3");
        const std::string v3VidxDir = joinPath(tempRoot, "clip_v3_vidx");
        const std::string v3BadDir  = joinPath(tempRoot, "clip_v3_bad");
        const std::string v3Mp4     = joinPath(v3Dir, "frames.mp4");
        const std::string v3Meta    = joinPath(v3Dir, "meta.json");

        std::string genErr;
        const bool v3DirsOk = createDirs(v3Dir) && createDirs(v3VidxDir) && createDirs(v3BadDir);
        const bool genOk = v3DirsOk && generateSyntheticV3Mp4(v3Dir, v3Mp4, kV3W, kV3H, kV3Frames, kV3Gop, genErr);

        const std::string v3MetaJson =
            "{\"version\":3,\"mode\":\"h264_mp4\",\"w\":640,\"h\":360,\"fps\":59.94006,"
            "\"frames\":120,\"videoFrames\":120,\"videoFps\":59.94005994,"
            "\"videoFpsNum\":60000,\"videoFpsDen\":1001,\"gop\":30,\"src\":\"v3_test.mp4\"}\n";

        // Video frame indices whose full RGB24 pixels we retain for byte-exact cross-checks in F-10 and F-11.
        const int kJumps[] = {0, 1, 29, 30, 31, 59, 60, 118, 119, 45, 44, 43, 0, 90};
        const std::set<int> kCaptureSet = {
            0, 1, 29, 30, 31, 43, 44, 45, 59, 60, 90, 110, 118, 119
        };
        std::map<int, ofPixels> seqRef;

        // F-10: v3 sequential decode & closed-GOP random jump MSE == 0
        {
            bool ok = false;
            std::ostringstream d;
            d.setf(std::ios::fixed);
            d.precision(2);
            if (!genOk) {
                d << "failed to generate temp v3 MP4 (" << genErr << ")";
            } else {
                const bool wroteMeta = writeTextFile(v3Meta, v3MetaJson);
                FrameCache fcSeq;
                const Clock::time_point tOpen0 = Clock::now();
                const bool openedSeq = wroteMeta && fcSeq.open(v3Dir);
                const double openMs  = msSince(tOpen0);

                const bool metaOk = openedSeq &&
                                    fcSeq.isH264Mp4() &&
                                    fcSeq.isCompressedPack() &&
                                    !fcSeq.isJpegPack() &&
                                    fcSeq.frameCount() == kV3Frames &&
                                    fcSeq.width() == kV3W &&
                                    fcSeq.height() == kV3H &&
                                    fcSeq.sourceFrameOf(45) == 45;

                bool allSeqRead = metaOk;
                bool orientRgbOk = false;
                std::set<std::uint64_t> uniqueHashes;
                const Clock::time_point tSeq0 = Clock::now();
                ofPixels cur;
                for (int i = 0; i < kV3Frames && allSeqRead; ++i) {
                    if (!fcSeq.readFrame(i, cur)) {
                        allSeqRead = false;
                        break;
                    }
                    uniqueHashes.insert(fnv1a(cur));
                    if (i == 0) {
                        const auto pxAt = [&](int x, int y, int ch) -> int {
                            const std::size_t off =
                                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kV3W) +
                                 static_cast<std::size_t>(x)) * 3u + static_cast<std::size_t>(ch);
                            return static_cast<int>(cur.getData()[off]);
                        };
                        const bool tlRed   = pxAt(40, 40, 0) > 170 && pxAt(40, 40, 1) < 80 && pxAt(40, 40, 2) < 80;
                        const bool trGreen = pxAt(600, 40, 1) > 170 && pxAt(600, 40, 0) < 80 && pxAt(600, 40, 2) < 80;
                        const bool blBlue  = pxAt(40, 320, 2) > 170 && pxAt(40, 320, 0) < 80 && pxAt(40, 320, 1) < 80;
                        orientRgbOk = tlRed && trGreen && blBlue;
                    }
                    if (kCaptureSet.count(i) > 0) {
                        seqRef[i] = cur;
                    }
                }
                const double seqMs  = msSince(tSeq0);
                const double seqFps = (seqMs > 0.0) ? (static_cast<double>(kV3Frames) * 1000.0 / seqMs) : 0.0;
                const bool allDistinct = (static_cast<int>(uniqueHashes.size()) == kV3Frames);

                // Fresh cold-LRU FrameCache for random jumps + MTA cross-thread read check.
                FrameCache fcRnd;
                const bool openedRnd = allSeqRead && fcRnd.open(v3Dir);
                bool allJumpsExact = openedRnd;
                std::size_t maxDiffBytes = 0;
                double totalJumpMs = 0.0;
                double maxJumpMs   = 0.0;
                int    jumpCount   = 0;
                int    firstBadIdx = -1;
                ofPixels got;
                for (const int target : kJumps) {
                    if (!allJumpsExact) break;
                    const Clock::time_point tj0 = Clock::now();
                    const bool rOk = fcRnd.readFrame(target, got);
                    const double jMs = msSince(tj0);
                    totalJumpMs += jMs;
                    maxJumpMs = std::max(maxJumpMs, jMs);
                    ++jumpCount;
                    const FrameDiff diff = rOk ? comparePixels(got, seqRef[target]) : FrameDiff{};
                    if (!rOk || diff.bytes == 0 || diff.differing != 0) {
                        allJumpsExact = false;
                        firstBadIdx   = target;
                        maxDiffBytes  = std::max(maxDiffBytes, diff.differing);
                    }
                }

                // Cross-thread MTA read verification (simulating prefetchWorker_).
                bool workerOk = false;
                if (allJumpsExact) {
                    std::thread worker([&]() {
                        ofPixels p60, p119;
                        const bool ok60  = fcRnd.readFrame(60, p60);
                        const bool ok119 = fcRnd.readFrame(119, p119);
                        const FrameDiff d60  = ok60 ? comparePixels(p60, seqRef[60]) : FrameDiff{};
                        const FrameDiff d119 = ok119 ? comparePixels(p119, seqRef[119]) : FrameDiff{};
                        workerOk = ok60 && ok119 && d60.bytes > 0 && d60.differing == 0 &&
                                   d119.bytes > 0 && d119.differing == 0;
                    });
                    worker.join();
                }

                const double avgJumpMs = (jumpCount > 0) ? (totalJumpMs / static_cast<double>(jumpCount)) : 0.0;
                ok = metaOk && allSeqRead && orientRgbOk && allDistinct && allJumpsExact && workerOk;
                d << "open=" << openMs << " ms, seq=" << seqMs << " ms (" << seqFps << " fps, unique="
                  << uniqueHashes.size() << "/" << kV3Frames << ", rgbOrient=" << (orientRgbOk ? "true" : "false")
                  << "), jumps=" << jumpCount << " avg=" << avgJumpMs << " ms max=" << maxJumpMs
                  << " ms maxDiffBytes=" << maxDiffBytes << " firstBad=" << firstBadIdx
                  << ", mtaWorker=" << (workerOk ? "true" : "false");
            }
            add("F-10", "v3 H.264 closed-GOP seq & random jumps byte-exact (MSE == 0)", ok, d.str());
        }

        // F-11: v3 frames.vidx mapping, sourceFrameOf & readFrameRows
        {
            bool ok = false;
            std::ostringstream d;
            if (!genOk || seqRef.empty()) {
                d << "skipped: F-10 temp v3 MP4 not available";
            } else {
                constexpr int kLogicalFrames = 240;
                fs::path srcMp4Fs, dstMp4Fs, badMp4Fs;
                std::error_code ec;
                const bool copiedMp4 =
                    pathutil::makeFsPath(v3Mp4, srcMp4Fs) &&
                    pathutil::makeFsPath(joinPath(v3VidxDir, "frames.mp4"), dstMp4Fs) &&
                    pathutil::makeFsPath(joinPath(v3BadDir, "frames.mp4"), badMp4Fs) &&
                    fs::copy_file(srcMp4Fs, dstMp4Fs, fs::copy_options::overwrite_existing, ec) && !ec &&
                    fs::copy_file(srcMp4Fs, badMp4Fs, fs::copy_options::overwrite_existing, ec) && !ec;

                // Build monotonic stride-2 (0..119 -> 0..59), 1:1 live (120..169 -> 60..109),
                // and stride-7 cutaway hold (170..239 -> 110..119).
                std::vector<std::int32_t> vidx(static_cast<std::size_t>(kLogicalFrames), 0);
                std::vector<int>          expectSrc(static_cast<std::size_t>(kLogicalFrames), 0);
                for (int i = 0; i < 120; ++i) {
                    vidx[static_cast<std::size_t>(i)]      = i / 2;
                    expectSrc[static_cast<std::size_t>(i)] = (i / 2) * 2;
                }
                for (int i = 120; i < 170; ++i) {
                    vidx[static_cast<std::size_t>(i)]      = 60 + (i - 120);
                    expectSrc[static_cast<std::size_t>(i)] = i;
                }
                for (int i = 170; i < kLogicalFrames; ++i) {
                    const int blk = (i - 170) / 7;
                    vidx[static_cast<std::size_t>(i)]      = 110 + blk;
                    expectSrc[static_cast<std::size_t>(i)] = 170 + blk * 7;
                }

                const std::string vidxMetaJson =
                    "{\"version\":3,\"mode\":\"h264_mp4\",\"w\":640,\"h\":360,\"fps\":59.94006,"
                    "\"frames\":240,\"videoFrames\":120,\"videoFps\":59.94005994,"
                    "\"videoFpsNum\":60000,\"videoFpsDen\":1001,\"gop\":30,\"src\":\"v3_test.mp4\"}\n";
                const bool wroteVidx =
                    copiedMp4 &&
                    writeTextFile(joinPath(v3VidxDir, "meta.json"), vidxMetaJson) &&
                    writeBinaryFile(joinPath(v3VidxDir, "frames.vidx"), vidx.data(),
                                    vidx.size() * sizeof(std::int32_t));

                FrameCache fcVidx;
                const bool openedVidx = wroteVidx && fcVidx.open(v3VidxDir) &&
                                        fcVidx.frameCount() == kLogicalFrames &&
                                        fcVidx.width() == kV3W && fcVidx.height() == kV3H;

                bool srcMapOk = openedVidx;
                for (int i = 0; i < kLogicalFrames && srcMapOk; ++i) {
                    if (fcVidx.sourceFrameOf(i) != expectSrc[static_cast<std::size_t>(i)]) {
                        srcMapOk = false;
                    }
                }

                // Check full frames across stride-2, 1:1, and hold regions against F-10 sequential refs.
                const int kCheckLogical[] = {0, 1, 2, 3, 58, 59, 60, 61, 86, 88, 90, 118, 119, 120, 150, 170, 175, 226, 233, 239};
                bool fullFramesOk = openedVidx;
                ofPixels got;
                for (const int li : kCheckLogical) {
                    if (!fullFramesOk) break;
                    const int vi = vidx[static_cast<std::size_t>(li)];
                    if (!fcVidx.readFrame(li, got)) {
                        fullFramesOk = false;
                        break;
                    }
                    const auto it = seqRef.find(vi);
                    if (it != seqRef.end()) {
                        const FrameDiff diff = comparePixels(got, it->second);
                        if (diff.bytes == 0 || diff.differing != 0) {
                            fullFramesOk = false;
                            break;
                        }
                    }
                    // Verify paired hold/stride frame returns byte-identical pixels to its sourceFrameOf(li).
                    const int srcLi = fcVidx.sourceFrameOf(li);
                    if (srcLi != li) {
                        ofPixels gotSrc;
                        const bool rSrc = fcVidx.readFrame(srcLi, gotSrc);
                        const FrameDiff diffSrc = rSrc ? comparePixels(got, gotSrc) : FrameDiff{};
                        if (!rSrc || diffSrc.bytes == 0 || diffSrc.differing != 0) {
                            fullFramesOk = false;
                            break;
                        }
                    }
                }

                // Check readFrameRows against exact full-frame slices.
                const int kRowFrames[] = {0, 1, 119, 120, 150, 170, 239};
                const int kBands[][2]  = {{0, 1}, {40, 140}, {180, 360}, {0, 360}};
                const std::size_t rowStride = static_cast<std::size_t>(kV3W) * 3u;
                bool rowsOk = openedVidx;
                for (const int li : kRowFrames) {
                    if (!rowsOk) break;
                    const int vi = vidx[static_cast<std::size_t>(li)];
                    const auto it = seqRef.find(vi);
                    if (it == seqRef.end()) continue;
                    const unsigned char* refData = it->second.getData();
                    for (const auto& band : kBands) {
                        const int y0 = band[0];
                        const int y1 = band[1];
                        std::vector<unsigned char> rowBuf(static_cast<std::size_t>(y1 - y0) * rowStride, 0);
                        if (!fcVidx.readFrameRows(li, y0, y1, rowBuf.data()) ||
                            std::memcmp(rowBuf.data(),
                                        refData + static_cast<std::size_t>(y0) * rowStride,
                                        rowBuf.size()) != 0) {
                            rowsOk = false;
                            break;
                        }
                    }
                }

                // Out-of-bounds and corrupt vidx rejection checks.
                bool boundsAndRejectOk = false;
                {
                    LogLevelGuard quiet(OF_LOG_SILENT);
                    ofPixels scratch;
                    unsigned char dummy[4]{};
                    const bool oobOk = !fcVidx.readFrame(-1, scratch) &&
                                       !fcVidx.readFrame(kLogicalFrames, scratch) &&
                                       !fcVidx.readFrameRows(0, 10, 10, dummy) &&
                                       !fcVidx.readFrameRows(0, 0, kV3H + 1, dummy) &&
                                       !fcVidx.readFrameRows(0, 0, 1, nullptr);

                    // 1) Missing frames.vidx when videoFrames != frames -> reject.
                    writeTextFile(joinPath(v3BadDir, "meta.json"), vidxMetaJson);
                    FrameCache probeMissing;
                    const bool rejMissing = !probeMissing.open(v3BadDir);

                    // 2) Truncated frames.vidx -> reject.
                    writeBinaryFile(joinPath(v3BadDir, "frames.vidx"), vidx.data(),
                                    (vidx.size() - 1u) * sizeof(std::int32_t));
                    FrameCache probeTrunc;
                    const bool rejTrunc = !probeTrunc.open(v3BadDir);

                    // 3) Out-of-range video index in frames.vidx -> reject.
                    std::vector<std::int32_t> badVidx = vidx;
                    badVidx[123] = kV3Frames;
                    writeBinaryFile(joinPath(v3BadDir, "frames.vidx"), badVidx.data(),
                                    badVidx.size() * sizeof(std::int32_t));
                    FrameCache probeOor;
                    const bool rejOor = !probeOor.open(v3BadDir);

                    boundsAndRejectOk = oobOk && rejMissing && rejTrunc && rejOor;
                }

                ok = openedVidx && srcMapOk && fullFramesOk && rowsOk && boundsAndRejectOk;
                d << "open=" << (openedVidx ? "true" : "false")
                  << " sourceFrameOf(240)=" << (srcMapOk ? "true" : "false")
                  << " readFrame=" << (fullFramesOk ? "true" : "false")
                  << " readFrameRows=" << (rowsOk ? "true" : "false")
                  << " oobAndBadVidxRej=" << (boundsAndRejectOk ? "true" : "false");
            }
            add("F-11", "v3 frames.vidx sourceFrameOf, readFrame & readFrameRows exact", ok, d.str());
        }
    }

    summary.total  = static_cast<int>(results.size());
    summary.passed = 0;
    for (const FrameCacheTestResult& r : results) {
        if (r.pass) ++summary.passed;
    }
    summary.ran = true;
    return results;
}

std::vector<FrameCacheTestResult> runFullVideoSelfTest(const std::string&         dataDir,
                                                       FrameCacheSelfTestSummary& summary) {
    std::vector<FrameCacheTestResult> results;
    const auto add = [&results](const std::string& id, const std::string& title, bool pass,
                                const std::string& detail) {
        FrameCacheTestResult r;
        r.id     = id;
        r.title  = title;
        r.pass   = pass;
        r.detail = detail;
        results.push_back(std::move(r));
    };

    const std::string video     = joinPath(dataDir, kVideoName);
    const std::string cacheRoot = joinPath(dataDir, "cache");
    const std::string cacheA    = FrameCache::cacheDirFor(cacheRoot, video);
    const std::string cacheB    = cacheA + ".rebuild";
    const std::string probe     = joinPath(cacheRoot, "_version_probe");
    summary.videoPath = video;
    summary.cacheDirA = cacheA;
    summary.cacheDirB = cacheB;

    // Destroyed LAST (after fcA / fcRebuild / fcB / fcHit close all file handles).
    DirCleanupGuard cleanup;
    cleanup.dirs.push_back(cacheA);
    cleanup.dirs.push_back(cacheB);
    cleanup.dirs.push_back(probe);

    ofLogNotice("FrameCacheSelfTest") << "clip " << video;
    ofLogNotice("FrameCacheSelfTest") << "cache " << cacheA;

    // Precondition: verify test clip exists
    if (fileSize(video) < 0) {
        add("F-00", "test video asset exists", false, "missing " + video + "; F-01..F-09 skipped");
        summary.total  = static_cast<int>(results.size());
        summary.passed = 0;
        return results;
    }

    // F-01 build()
    removeTree(cacheA);

    FrameCache fcA;
    Clock::time_point t0 = Clock::now();
    const bool        built = fcA.build(video, cacheA);
    summary.buildMs         = msSince(t0);

    const int   n   = built ? fcA.frameCount() : -1;
    const float fps = built ? fcA.fps() : 0.f;
    const int   w   = built ? fcA.width() : -1;
    const int   h   = built ? fcA.height() : -1;
    summary.frameCount = n;
    summary.fps        = fps;
    summary.width      = w;
    summary.height     = h;

    const bool countOk = (n >= kExpectFrame - kFrameSlack) && (n <= kExpectFrame + kFrameSlack);
    const bool fpsOk   = std::fabs(fps - kExpectFps) <= kFpsSlack;
    const bool sizeOk  = (w == kExpectW) && (h == kExpectH);
    {
        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(3);
        d << "build=" << (built ? "true" : "false") << "  frames=" << n << " (expect " << kExpectFrame << " +/-"
          << kFrameSlack << (countOk ? "  OK" : "  FAIL") << ")  fps=" << fps << " (expect " << kExpectFps
          << (fpsOk ? "  OK" : "  FAIL") << ")  w=" << w << " h=" << h << " (expect " << kExpectW << "x"
          << kExpectH << (sizeOk ? "  OK" : "  FAIL") << ")";
        add("F-01", "build() succeeds and frameCount/fps/width/height match video", built && countOk && fpsOk && sizeOk,
            d.str());
    }

    // F-02 Repeated open()
    double openMs1 = -1.0;
    double openMs2 = -1.0;
    bool   openOk1 = false;
    bool   openOk2 = false;
    {
        FrameCache openProbe;
        t0      = Clock::now();
        openOk1 = openProbe.open(cacheA);
        openMs1 = msSince(t0);

        t0      = Clock::now();
        openOk2 = openProbe.open(cacheA);
        openMs2 = msSince(t0);

        summary.reopenMs = std::max(openMs1, openMs2);
        const bool fast  = summary.reopenMs < kFastOpenMs;

        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(3);
        d << "open#1=" << (openOk1 ? "true" : "false") << " " << openMs1 << " ms; open#2="
          << (openOk2 ? "true" : "false") << " " << openMs2 << " ms; max " << summary.reopenMs << " ms (limit "
          << kFastOpenMs << " ms " << (fast ? "OK" : "FAIL") << ", confirms no re-decode)";
        add("F-02", "repeated open() on same cache succeeds in < 200 ms", openOk1 && openOk2 && fast, d.str());
    }

    // F-03 readFrame(0/900/1798)
    const int lastIdx = (n > 0) ? std::min(1798, n - 1) : 1798;
    ofPixels  f0;
    ofPixels  f900;
    ofPixels  fLast;
    bool      r0    = false;
    bool      r900  = false;
    bool      rLast = false;
    {
        FrameDiff d0900;
        FrameDiff d0Last;
        FrameDiff d900Last;
        if (n > 0) {
            r0       = fcA.readFrame(0, f0);
            r900     = fcA.readFrame(900, f900);
            rLast    = fcA.readFrame(lastIdx, fLast);
            d0900    = comparePixels(f0, f900);
            d0Last   = comparePixels(f0, fLast);
            d900Last = comparePixels(f900, fLast);
        }
        const bool allRead  = r0 && r900 && rLast;
        const bool distinct = d0900.differing > 0 && d0Last.differing > 0 && d900Last.differing > 0;

        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(2);
        d << "read(0)=" << (r0 ? "true" : "false") << "  read(900)=" << (r900 ? "true" : "false") << "  read("
          << lastIdx << ")=" << (rLast ? "true" : "false") << "  |  FNV 0=" << hex64(fnv1a(f0))
          << " 900=" << hex64(fnv1a(f900)) << " " << lastIdx << "=" << hex64(fnv1a(fLast))
          << "  |  diffBytes 0vs900=" << d0900.differing << " 0vs" << lastIdx << "=" << d0Last.differing << " 900vs"
          << lastIdx << "=" << d900Last.differing << " (total " << d0900.bytes << ")  |  meanAbs 0vs900=" << d0900.meanAbs
          << " 0vs" << lastIdx << "=" << d0Last.meanAbs << " 900vs" << lastIdx << "=" << d900Last.meanAbs;
        add("F-03", "readFrame(0/900/last) succeed and all three frames are distinct", allRead && distinct, d.str());
    }

    // F-04 frames.bin size
    {
        const std::string framesBin = joinPath(cacheA, "frames.bin");
        const long long   actual    = fileSize(framesBin);
        const long long   frameByte = (n > 0) ? static_cast<long long>(w) * h * 3 : 0;
        const long long   expected  = frameByte * static_cast<long long>(std::max(0, n));
        const long long   tolerance = frameByte;
        const bool        ok        = (n > 0) && (actual >= 0) && (std::llabs(actual - expected) <= tolerance);
        summary.cacheBytes          = actual;

        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(2);
        d << "frames.bin=" << actual << " B (" << static_cast<double>(actual) / (1024.0 * 1024.0) << " MiB)  expected "
          << expected << " B = " << n << " frames x " << frameByte << " B  diff " << (actual - expected) << " B (tol +/-"
          << tolerance << " B " << (ok ? "OK" : "FAIL") << ")";
        add("F-04", "frames.bin size == frames*w*h*3 (+/-1 frame)", ok, d.str());
    }

    // F-05 Out-of-bounds indices
    {
        ofPixels scratch;
        const bool neg = fcA.readFrame(-1, scratch);
        const bool big = fcA.readFrame(99999, scratch);
        std::ostringstream d;
        d << "readFrame(-1) -> " << (neg ? "true (FAIL, expected false)" : "false (OK)") << "; readFrame(99999) -> "
          << (big ? "true (FAIL)" : "false (OK)") << "; no crash";
        add("F-05", "out-of-bounds indices return false without crashing", (!neg) && (!big), d.str());
    }

    // F-06 build() elapsed time
    {
        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(2);
        if (summary.buildMs > 0.0 && n > 0) {
            const double totalBytes = static_cast<double>(summary.cacheBytes);
            const double mbPerSec   = (summary.buildMs > 0.0) ? totalBytes / (1024.0 * 1024.0) / (summary.buildMs / 1000.0) : 0.0;
            d << "build() took " << summary.buildMs << " ms = " << (summary.buildMs / 1000.0) << " s  over " << n
              << " frames -> " << (summary.buildMs / static_cast<double>(n)) << " ms/frame  " << mbPerSec
              << " MiB/s (decode + write)";
        } else {
            d << "build() produced no frames (took " << summary.buildMs << " ms); throughput unavailable";
        }
        add("F-06", "build() elapsed timing reported", summary.buildMs > 0.0 && n > 0, d.str());
    }

    // F-07 Rebuild second cache and compare frame 900
    {
        removeTree(cacheB);
        bool rebuilt = false;
        {
            FrameCache fcRebuild;
            t0                = Clock::now();
            rebuilt           = fcRebuild.build(video, cacheB);
            summary.rebuildMs = msSince(t0);
        }

        bool      openedB = false;
        bool      readB   = false;
        ofPixels  f900b;
        FrameDiff d{};
        {
            FrameCache fcB;
            openedB = fcB.open(cacheB);
            readB   = openedB && fcB.readFrame(900, f900b);
            d       = comparePixels(f900, f900b);
        }

        const bool sameSize = (d.bytes > 0) && (f900b.getWidth() == f900.getWidth()) &&
                              (f900b.getHeight() == f900.getHeight());
        const bool ok = rebuilt && openedB && readB && sameSize && d.differing == 0;

        std::ostringstream det;
        det.setf(std::ios::fixed);
        det.precision(2);
        det << "second cache build=" << (rebuilt ? "true" : "false") << " (" << summary.rebuildMs << " ms)  open="
            << (openedB ? "true" : "false") << "  read(900)=" << (readB ? "true" : "false")
            << "  FNV A=" << hex64(fnv1a(f900)) << " B=" << hex64(fnv1a(f900b)) << "  differing bytes "
            << d.differing << " / " << d.bytes << " (expect 0)";

        const bool cleaned = removeTree(cacheB);
        det << "  |  second cache removed: " << (cleaned ? "yes" : "no");
        add("F-07", "rebuilt second cache matches F-03 readFrame(900) byte-for-byte", ok && cleaned, det.str());
    }

    // F-08 (extra) Version mismatch must be rejected
    {
        removeTree(probe);
        const bool wrote = createDirs(probe) &&
                           writeTextFile(joinPath(probe, "meta.json"),
                                         "{ \"version\":2, \"w\":1280, \"h\":720, \"fps\":29.97, \"frames\":1, \"src\":\"x.mp4\" }\n");
        bool opened = false;
        {
            FrameCache probeCache;
            opened = probeCache.open(probe);
        }
        removeTree(probe);

        std::ostringstream d;
        d << "open() on meta.json with version=2 returned " << (opened ? "true (FAIL)" : "false (OK)")
          << " so callers rebuild stale caches";
        add("F-08", "(extra) meta.json version mismatch -> open() fails cleanly", wrote && !opened, d.str());
    }

    // F-09 (extra) build() cache hit skips re-decoding
    {
        FrameCache fcHit;
        t0                   = Clock::now();
        const bool hitBuilt  = fcHit.build(video, cacheA);
        const double hitMs   = msSince(t0);
        const bool countSame = hitBuilt && fcHit.frameCount() == n;

        std::ostringstream d;
        d.setf(std::ios::fixed);
        d.precision(3);
        d << "second build() on existing cache: " << (hitBuilt ? "true" : "false") << ", took " << hitMs
          << " ms (limit " << kFastOpenMs << " ms), frameCount=" << fcHit.frameCount() << " (matches F-01: "
          << (countSame ? "OK" : "FAIL") << ")";
        add("F-09", "(extra) build() reuses valid existing cache without re-decoding", hitBuilt && countSame && hitMs < kFastOpenMs,
            d.str());
    }

    summary.total  = static_cast<int>(results.size());
    summary.passed = 0;
    for (const FrameCacheTestResult& r : results) {
        if (r.pass) ++summary.passed;
    }
    summary.ran = true;
    return results;
}

} // namespace

std::vector<FrameCacheTestResult> runFrameCacheSelfTest(const std::string&         dataDir,
                                                        FrameCacheSelfTestSummary& summary) {
    return runFrameCacheSelfTest(dataDir, summary, isFullVideoEnvEnabled());
}

std::vector<FrameCacheTestResult> runFrameCacheSelfTest(const std::string&         dataDir,
                                                        FrameCacheSelfTestSummary& summary,
                                                        bool                       fullVideo) {
    summary = FrameCacheSelfTestSummary{};
    summary.dataDir = dataDir;
    return fullVideo ? runFullVideoSelfTest(dataDir, summary)
                     : runSyntheticSelfTest(dataDir, summary);
}

std::string formatFrameCacheSelfTestReport(const std::vector<FrameCacheTestResult>& results,
                                           const FrameCacheSelfTestSummary&         summary,
                                           const std::string&                       generatedAt) {
    std::ostringstream os;
    os << "BASKETVISION FRAME-CACHE SELF-TEST (Stage 0: video -> frame cache -> sequential read)\n";
    os << "generated : " << generatedAt << "\n";
    os << "video     : " << summary.videoPath << "\n";
    os << "cache A   : " << summary.cacheDirA << "\n";
    os << "cache B   : " << summary.cacheDirB << " (cleaned up on exit)\n";

    os.setf(std::ios::fixed);
    os.precision(3);
    if (summary.frameCount > 0) {
        os << "content   : " << summary.width << "x" << summary.height << "  " << summary.fps << " fps  "
           << summary.frameCount << " frames  frames.bin " << summary.cacheBytes << " B ("
           << (static_cast<double>(summary.cacheBytes) / (1024.0 * 1024.0)) << " MiB)\n";
    }
    os << "timing    : build() " << summary.buildMs << " ms   reopen() " << summary.reopenMs
       << " ms   second build() " << summary.rebuildMs << " ms\n";
    os << "\n";

    for (const FrameCacheTestResult& r : results) {
        os << (r.pass ? "[PASS] " : "[FAIL] ") << r.id << "  " << r.title << "\n";
        os << "       " << r.detail << "\n";
    }

    os << "\n" << summary.passed << "/" << summary.total << " passed\n";
    return os.str();
}

} // namespace bv
