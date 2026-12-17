// OrtRuntime.cpp -- Dynamic ONNX Runtime C API loader and session execution.
//
// Coordinates / tensor contracts:
//   - All tensors passed to runFloat() are contiguous row-major FP32 arrays
//     whose layout (e.g. NCHW) is owned by the calling vision module.
//   - Zero OpenGL calls; safe on background worker threads.
//   - Never throws exceptions; all Win32/DXGI/D3D12/ORT errors convert to bool + log.
//   - ABI ceiling: only invokes OrtApi entry points frozen at ORT_API_VERSION <= 17
//     so both v1.26.0 (CUDA) and v1.24.4 (DirectML) DLLs operate safely through the
//     vendored onnxruntime_c_api.h header.

#include "vision/OrtRuntime.h"

#include "core/PathUtil.h"
#include "ofLog.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#pragma warning(push)
#pragma warning(disable : 4201)
#include <d3d12.h>
#include <dxgi1_4.h>
#pragma warning(pop)
#endif

#include "third_party/onnxruntime/onnxruntime_c_api.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>
#include <utility>

namespace bv {
namespace {

namespace fs = std::filesystem;

enum class ProviderPref { Auto, Cuda, Dml, Cpu, OpenCvOnly };

struct RuntimeEnvPrefs {
    ProviderPref   provider    = ProviderPref::Auto;
    ModelPrecision precision   = ModelPrecision::Auto;
    bool           disableCuda = false;
    bool           disableDml  = false;
    int            dmlDeviceId = -1; // < 0 means auto-select highest dedicated VRAM DX12 hardware GPU
};

#ifdef _WIN32
struct UniqueModule {
    HMODULE handle = nullptr;

    UniqueModule() noexcept = default;
    explicit UniqueModule(HMODULE h) noexcept : handle(h) {}
    ~UniqueModule() noexcept { reset(); }

    UniqueModule(const UniqueModule&) = delete;
    UniqueModule& operator=(const UniqueModule&) = delete;

    UniqueModule(UniqueModule&& other) noexcept : handle(other.release()) {}
    UniqueModule& operator=(UniqueModule&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    void reset(HMODULE h = nullptr) noexcept {
        if (handle) {
            ::FreeLibrary(handle);
        }
        handle = h;
    }

    HMODULE release() noexcept {
        HMODULE h = handle;
        handle = nullptr;
        return h;
    }

    HMODULE get() const noexcept { return handle; }
    explicit operator bool() const noexcept { return handle != nullptr; }
};

std::wstring readEnvW(const wchar_t* name) {
    const DWORD needed = ::GetEnvironmentVariableW(name, nullptr, 0);
    if (needed == 0) return {};
    std::wstring val(static_cast<std::size_t>(needed), L'\0');
    const DWORD got = ::GetEnvironmentVariableW(name, val.data(), needed);
    if (got == 0 || got >= needed) return {};
    val.resize(static_cast<std::size_t>(got));
    return val;
}

std::string wideToUtf8(const std::wstring& ws) {
    if (ws.empty()) return {};
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                                        nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<std::size_t>(n), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                          out.data(), n, nullptr, nullptr);
    return out;
}

void setProcessEnvIfUnsetW(const wchar_t* name, const wchar_t* value) {
    if (!name || !value || !readEnvW(name).empty()) return;
    (void)::_wputenv_s(name, value);
    ::SetEnvironmentVariableW(name, value);
}

bool tryEnsureWritableDir(const fs::path& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    fs::create_directories(dir, ec);
    ec.clear();
    if (!fs::is_directory(dir, ec) || ec) return false;
    const fs::path probe = dir / (L".bv_probe_" + std::to_wstring(::GetCurrentProcessId()));
    HANDLE h = ::CreateFileW(probe.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    ::CloseHandle(h);
    return true;
}

// Configure a persistent 4 GiB CUDA PTX JIT cache and lazy module loading BEFORE nvcuda.dll
// and cuInit(0) load. Windows NVIDIA drivers cap the default ComputeCache at 256 MB, which is
// smaller than onnxruntime_providers_cuda.dll (~299 MB) + cuDNN 9 cubins on newer architectures
// (e.g. Blackwell SM 12.0), causing full PTX JIT re-compilation (~58 s) on every launch.
void configurePersistentCudaJitCache(const fs::path& exeDir) {
    setProcessEnvIfUnsetW(L"CUDA_CACHE_DISABLE", L"0");
    setProcessEnvIfUnsetW(L"CUDA_CACHE_MAXSIZE", L"4294967296");
    setProcessEnvIfUnsetW(L"CUDA_MODULE_LOADING", L"LAZY");
    if (readEnvW(L"CUDA_CACHE_PATH").empty()) {
        fs::path chosen;
        const fs::path appCache = !exeDir.empty() ? (exeDir / L"data" / L"cache" / L"_cuda_jit_cache") : fs::path{};
        const std::wstring localApp = readEnvW(L"LOCALAPPDATA");
        const fs::path userCache = !localApp.empty() ? (fs::path(localApp) / L"BasketVision" / L"ComputeCache") : fs::path{};
        if (tryEnsureWritableDir(appCache)) {
            chosen = appCache;
        } else if (tryEnsureWritableDir(userCache)) {
            chosen = userCache;
        }
        if (!chosen.empty()) {
            setProcessEnvIfUnsetW(L"CUDA_CACHE_PATH", chosen.c_str());
        }
    }
    ofLogNotice("OrtRuntime") << "CUDA JIT env: path='" << wideToUtf8(readEnvW(L"CUDA_CACHE_PATH"))
                              << "' maxsize=" << wideToUtf8(readEnvW(L"CUDA_CACHE_MAXSIZE"))
                              << " disable=" << wideToUtf8(readEnvW(L"CUDA_CACHE_DISABLE"))
                              << " loading=" << wideToUtf8(readEnvW(L"CUDA_MODULE_LOADING"));
}
#endif

std::string toLowerAscii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool isTruthyEnv(const std::string& raw) {
    const std::string v = toLowerAscii(raw);
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

RuntimeEnvPrefs resolveEnvPrefs() {
    RuntimeEnvPrefs p;
#ifdef _WIN32
    if (isTruthyEnv(wideToUtf8(readEnvW(L"BV_DISABLE_ORT")))) {
        p.provider = ProviderPref::OpenCvOnly;
        return p;
    }
    p.disableCuda = isTruthyEnv(wideToUtf8(readEnvW(L"BV_DISABLE_CUDA")));
    p.disableDml  = isTruthyEnv(wideToUtf8(readEnvW(L"BV_DISABLE_DML")));

    const std::string mode = toLowerAscii(wideToUtf8(readEnvW(L"BV_ORT_PROVIDER")));
    if (mode == "opencv" || mode == "cv" || mode == "dnn") p.provider = ProviderPref::OpenCvOnly;
    else if (mode == "cpu")                                p.provider = ProviderPref::Cpu;
    else if (mode == "dml" || mode == "directml")          p.provider = ProviderPref::Dml;
    else if (mode == "cuda" || mode == "gpu")              p.provider = ProviderPref::Cuda;
    else                                                   p.provider = ProviderPref::Auto;

    const std::string prec = toLowerAscii(wideToUtf8(readEnvW(L"BV_ORT_PRECISION")));
    if (prec == "fp32" || prec == "float32" || prec == "32")      p.precision = ModelPrecision::Fp32;
    else if (prec == "fp16" || prec == "float16" || prec == "16") p.precision = ModelPrecision::Fp16;
    else if (prec == "int8" || prec == "i8" || prec == "8")       p.precision = ModelPrecision::Int8;
    else                                                          p.precision = ModelPrecision::Auto;

    const std::string devStr = wideToUtf8(readEnvW(L"BV_DML_DEVICE_ID"));
    if (!devStr.empty()) {
        char* end = nullptr;
        const long v = std::strtol(devStr.c_str(), &end, 10);
        if (end && end != devStr.c_str() && *end == '\0' && v >= 0 && v < 64) {
            p.dmlDeviceId = static_cast<int>(v);
        }
    }
#else
    p.provider = ProviderPref::OpenCvOnly;
#endif
    return p;
}

bool isRegularFileNoThrow(const fs::path& p) {
    std::error_code ec;
    return !p.empty() && fs::is_regular_file(p, ec) && !ec;
}

bool isDirNoThrow(const fs::path& p) {
    std::error_code ec;
    return !p.empty() && fs::is_directory(p, ec) && !ec;
}

void releaseStatusIfAny(const OrtApi* api, OrtStatus* st) noexcept {
    if (api && st) api->ReleaseStatus(st);
}

const char* precisionLabel(ModelPrecision prec) noexcept {
    switch (prec) {
        case ModelPrecision::Fp32: return "FP32";
        case ModelPrecision::Fp16: return "FP16";
        case ModelPrecision::Int8: return "INT8";
        default:                   return "Auto";
    }
}

#ifdef _WIN32
fs::path exeDirectory() {
    std::wstring buf(4096, L'\0');
    const DWORD len = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (len == 0 || len >= buf.size()) return {};
    buf.resize(static_cast<std::size_t>(len));
    std::error_code ec;
    const fs::path p     = fs::path(buf).parent_path();
    const fs::path canon = fs::weakly_canonical(p, ec);
    return ec ? p : canon;
}

fs::path cwdDirectory() {
    std::error_code ec;
    const fs::path p = fs::current_path(ec);
    return ec ? fs::path{} : p;
}

void pushUniqueDir(std::vector<fs::path>& list, const fs::path& cand) {
    if (!isDirNoThrow(cand)) return;
    std::error_code ec;
    const fs::path norm     = fs::weakly_canonical(cand, ec);
    const fs::path& key     = ec ? cand : norm;
    const std::string keyLc = toLowerAscii(pathutil::pathToUtf8(key));
    for (const fs::path& existing : list) {
        std::error_code eqEc;
        if (fs::equivalent(existing, key, eqEc) && !eqEc) return;
        if (!keyLc.empty() && toLowerAscii(pathutil::pathToUtf8(existing)) == keyLc) return;
    }
    list.push_back(key);
}

// Locate application-deployed primary onnxruntime.dll (CUDA/CPU build) while explicitly
// avoiding System32's legacy Windows ML stub.
fs::path locatePrimaryOrtDll() {
    const std::wstring envDll = readEnvW(L"BV_ORT_DLL");
    if (!envDll.empty()) {
        const fs::path p(envDll);
        if (isRegularFileNoThrow(p)) {
            std::error_code ec;
            const fs::path canon = fs::weakly_canonical(p, ec);
            return ec ? p : canon;
        }
    }

    const fs::path exeDir = exeDirectory();
    const fs::path cwd    = cwdDirectory();
    std::vector<fs::path> candidates;
    if (!exeDir.empty()) {
        candidates.push_back(exeDir / L"onnxruntime.dll");
        candidates.push_back(exeDir / L".." / L"dll" / L"x64" / L"onnxruntime.dll");
    }
    if (!cwd.empty()) {
        candidates.push_back(cwd / L"onnxruntime.dll");
        candidates.push_back(cwd / L"bin" / L"onnxruntime.dll");
        candidates.push_back(cwd / L"dll" / L"x64" / L"onnxruntime.dll");
        candidates.push_back(cwd / L".." / L"dll" / L"x64" / L"onnxruntime.dll");
    }
    for (const fs::path& c : candidates) {
        if (isRegularFileNoThrow(c)) {
            std::error_code ec;
            const fs::path canon = fs::weakly_canonical(c, ec);
            return ec ? c : canon;
        }
    }
    return {};
}

// Locate isolated ort_dml/ directory holding DirectML's onnxruntime.dll + DirectML.dll.
fs::path locateDmlOrtDir() {
    std::vector<fs::path> candidates;
    const std::wstring envDir = readEnvW(L"BV_ORT_DML_DIR");
    if (!envDir.empty()) {
        candidates.emplace_back(envDir);
    }
    const fs::path exeDir = exeDirectory();
    const fs::path cwd    = cwdDirectory();
    if (!exeDir.empty()) {
        candidates.push_back(exeDir / L"ort_dml");
        candidates.push_back(exeDir / L".." / L"dll" / L"ort_dml");
    }
    if (!cwd.empty()) {
        candidates.push_back(cwd / L"ort_dml");
        candidates.push_back(cwd / L"bin" / L"ort_dml");
        candidates.push_back(cwd / L"dll" / L"ort_dml");
        candidates.push_back(cwd / L".." / L"dll" / L"ort_dml");
    }
    for (const fs::path& dir : candidates) {
        if (isRegularFileNoThrow(dir / L"onnxruntime.dll") &&
            isRegularFileNoThrow(dir / L"DirectML.dll")) {
            std::error_code ec;
            const fs::path canon = fs::weakly_canonical(dir, ec);
            return ec ? dir : canon;
        }
    }
    return {};
}

bool hasCuda12Runtime(const fs::path& dir) {
    return isRegularFileNoThrow(dir / L"cudart64_12.dll");
}

bool hasCuda12CompatibleCudnn9(const fs::path& dir) {
    return isRegularFileNoThrow(dir / L"cudnn64_9.dll") &&
           isRegularFileNoThrow(dir / L"cudnn_graph64_9.dll") &&
           !isRegularFileNoThrow(dir / L"cudart64_13.dll");
}

void addPythonCudaDirs(const fs::path& pyRoot, std::vector<fs::path>& out) {
    const fs::path sitePkgs = pyRoot / L"Lib" / L"site-packages";
    if (!isDirNoThrow(sitePkgs)) return;

    // Only accept PyTorch's lib dir when it ships CUDA 12 (never mix CUDA 13 builds).
    const fs::path torchLib = sitePkgs / L"torch" / L"lib";
    if (hasCuda12Runtime(torchLib)) pushUniqueDir(out, torchLib);

    const fs::path nvidiaRoot = sitePkgs / L"nvidia";
    if (isDirNoThrow(nvidiaRoot) &&
        !isRegularFileNoThrow(nvidiaRoot / L"cuda_runtime" / L"bin" / L"cudart64_13.dll")) {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(nvidiaRoot, ec)) {
            if (ec) break;
            const fs::path binDir = entry.path() / L"bin";
            if (isDirNoThrow(binDir)) pushUniqueDir(out, binDir);
        }
    }
}

std::vector<fs::path> discoverCudaRuntimeDirs(const fs::path& ortDir, const fs::path& exeDir) {
    std::vector<fs::path> dirs;

    // 1) Explicit BV_CUDA_BIN override (semicolon-separated)
    const std::wstring customBins = readEnvW(L"BV_CUDA_BIN");
    if (!customBins.empty()) {
        std::size_t start = 0;
        while (start <= customBins.size()) {
            const std::size_t sep = customBins.find(L';', start);
            const std::wstring tok = (sep == std::wstring::npos)
                                         ? customBins.substr(start)
                                         : customBins.substr(start, sep - start);
            if (!tok.empty()) pushUniqueDir(dirs, fs::path(tok));
            if (sep == std::wstring::npos) break;
            start = sep + 1;
        }
    }

    // 2) Application / ORT deployment directories
    if (hasCuda12Runtime(ortDir) || hasCuda12CompatibleCudnn9(ortDir)) pushUniqueDir(dirs, ortDir);
    if (hasCuda12Runtime(exeDir) || hasCuda12CompatibleCudnn9(exeDir)) pushUniqueDir(dirs, exeDir);

    // 3) Official CUDA 12.x Toolkit & standalone cuDNN 9 locations
    for (const wchar_t* envName : {L"CUDA_PATH_V12_9", L"CUDA_PATH_V12_8", L"CUDA_PATH"}) {
        const std::wstring root = readEnvW(envName);
        if (root.empty()) continue;
        for (const fs::path& sub : {fs::path(root) / L"bin", fs::path(root) / L"bin" / L"x64"}) {
            if (hasCuda12Runtime(sub)) pushUniqueDir(dirs, sub);
        }
    }
    const std::wstring cudnnRoot = readEnvW(L"CUDNN_PATH");
    if (!cudnnRoot.empty()) {
        const fs::path cr(cudnnRoot);
        for (const fs::path& sub : {cr / L"bin" / L"12.9", cr / L"bin" / L"12.8",
                                    cr / L"bin" / L"x64", cr / L"bin"}) {
            if (hasCuda12CompatibleCudnn9(sub)) pushUniqueDir(dirs, sub);
        }
    }

    // 4) Python environments on PATH or under %LOCALAPPDATA%\Programs\Python
    const std::wstring pathEnv = readEnvW(L"PATH");
    std::size_t pos = 0;
    while (pos <= pathEnv.size()) {
        const std::size_t sep = pathEnv.find(L';', pos);
        const std::wstring tok = (sep == std::wstring::npos)
                                     ? pathEnv.substr(pos)
                                     : pathEnv.substr(pos, sep - pos);
        if (!tok.empty()) {
            const fs::path dir(tok);
            if (isRegularFileNoThrow(dir / L"python.exe")) {
                addPythonCudaDirs(dir, dirs);
            }
        }
        if (sep == std::wstring::npos) break;
        pos = sep + 1;
    }

    const std::wstring localApp = readEnvW(L"LOCALAPPDATA");
    if (!localApp.empty()) {
        const fs::path pyBase = fs::path(localApp) / L"Programs" / L"Python";
        if (isDirNoThrow(pyBase)) {
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(pyBase, ec)) {
                if (ec) break;
                if (entry.is_directory(ec)) addPythonCudaDirs(entry.path(), dirs);
            }
        }
    }
    return dirs;
}

void prependProcessPath(const fs::path& ortDir, const std::vector<fs::path>& extraDirs) {
    std::wstring current = readEnvW(L"PATH");
    std::wstring prefix;
    if (!ortDir.empty()) {
        prefix += ortDir.wstring();
        prefix.push_back(L';');
    }
    for (const fs::path& d : extraDirs) {
        prefix += d.wstring();
        prefix.push_back(L';');
    }
    if (!prefix.empty()) {
        prefix += current;
        ::SetEnvironmentVariableW(L"PATH", prefix.c_str());
    }
}

bool dllExistsOnSearchDirs(const wchar_t* dllName, const fs::path& ortDir,
                           const std::vector<fs::path>& extraDirs) {
    if (isRegularFileNoThrow(ortDir / dllName)) return true;
    for (const fs::path& d : extraDirs) {
        if (isRegularFileNoThrow(d / dllName)) return true;
    }
    wchar_t found[2048]{};
    return ::SearchPathW(nullptr, dllName, nullptr, 2048, found, nullptr) > 0;
}

bool checkCudaHardwareReady(const fs::path& ortDir, const std::vector<fs::path>& cudaDirs,
                            std::string& outReason) {
    if (!isRegularFileNoThrow(ortDir / L"onnxruntime_providers_cuda.dll")) {
        outReason = "onnxruntime_providers_cuda.dll not present";
        return false;
    }
    if (!isRegularFileNoThrow(ortDir / L"onnxruntime_providers_shared.dll")) {
        outReason = "onnxruntime_providers_shared.dll not present";
        return false;
    }

    // Verify all mandatory CUDA 12 + cuDNN 9 split sub-libraries up front. Note that
    // cudnn64_9.dll is a thin shim that calls abort() if cudnn_graph64_9.dll is absent,
    // and Conv nodes fail at runtime if cudnn_ops/cnn/heuristic/engines_*64_9.dll are absent.
    constexpr const wchar_t* kRequiredCudaDlls[] = {
        L"cudart64_12.dll",
        L"cublas64_12.dll",
        L"cublasLt64_12.dll",
        L"cufft64_11.dll",
        L"cudnn64_9.dll",
        L"cudnn_graph64_9.dll",
        L"cudnn_ops64_9.dll",
        L"cudnn_cnn64_9.dll",
        L"cudnn_heuristic64_9.dll",
        L"cudnn_engines_precompiled64_9.dll",
        L"cudnn_engines_runtime_compiled64_9.dll"
    };
    for (const wchar_t* dllName : kRequiredCudaDlls) {
        if (!dllExistsOnSearchDirs(dllName, ortDir, cudaDirs)) {
            outReason = "missing CUDA 12 / cuDNN 9 library (" + wideToUtf8(dllName) + ")";
            return false;
        }
    }

    UniqueModule hNvCuda(::LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!hNvCuda) {
        outReason = "NVIDIA driver (nvcuda.dll) not installed";
        return false;
    }
    using CuInitFn    = int(__stdcall*)(unsigned int);
    using CuVersionFn = int(__stdcall*)(int*);
    using CuCountFn   = int(__stdcall*)(int*);
    using CuDevGetFn  = int(__stdcall*)(int*, int);
    using CuDevAttrFn = int(__stdcall*)(int*, int, int);
    const auto cuInit    = reinterpret_cast<CuInitFn>(::GetProcAddress(hNvCuda.get(), "cuInit"));
    const auto cuDrvVer  = reinterpret_cast<CuVersionFn>(::GetProcAddress(hNvCuda.get(), "cuDriverGetVersion"));
    const auto cuDevCnt  = reinterpret_cast<CuCountFn>(::GetProcAddress(hNvCuda.get(), "cuDeviceGetCount"));
    const auto cuDevGet  = reinterpret_cast<CuDevGetFn>(::GetProcAddress(hNvCuda.get(), "cuDeviceGet"));
    const auto cuDevAttr = reinterpret_cast<CuDevAttrFn>(::GetProcAddress(hNvCuda.get(), "cuDeviceGetAttribute"));
    if (!cuInit || !cuDrvVer || !cuDevCnt) {
        outReason = "nvcuda.dll missing driver entry points";
        return false;
    }

    const int rcInit = cuInit(0);
    if (rcInit != 0) {
        outReason = "cuInit(0) returned " + std::to_string(rcInit) + " (no accessible CUDA device)";
        return false;
    }
    int driverVer = 0;
    const int rcVer = cuDrvVer(&driverVer);
    if (rcVer != 0 || driverVer < 12000) {
        outReason = "CUDA driver version (" + std::to_string(driverVer) + ") < 12.0";
        return false;
    }
    int devCount = 0;
    const int rcCnt = cuDevCnt(&devCount);
    if (rcCnt != 0 || devCount <= 0) {
        outReason = "no CUDA devices reported";
        return false;
    }

    // ORT 1.26.0 CUDA binaries target SM >= 7.0 (Volta/Turing/Ampere/Ada/Hopper/Blackwell).
    // Reject Pascal (SM 6.x, GTX 10xx) and older before loading the CUDA DLL so they route to DirectML.
    std::string smNote;
    if (cuDevGet && cuDevAttr) {
        constexpr int kCuAttrComputeCapabilityMajor = 75;
        constexpr int kCuAttrComputeCapabilityMinor = 76;
        int cuDev = 0;
        int ccMajor = 0;
        int ccMinor = 0;
        if (cuDevGet(&cuDev, 0) == 0 &&
            cuDevAttr(&ccMajor, kCuAttrComputeCapabilityMajor, cuDev) == 0 &&
            cuDevAttr(&ccMinor, kCuAttrComputeCapabilityMinor, cuDev) == 0) {
            if (ccMajor < 7) {
                outReason = "GPU SM " + std::to_string(ccMajor) + "." + std::to_string(ccMinor) +
                            " < 7.0 (unsupported by ORT 1.26 CUDA)";
                return false;
            }
            smNote = ", SM " + std::to_string(ccMajor) + "." + std::to_string(ccMinor);
        }
    }

    outReason = "CUDA driver " + std::to_string(driverVer / 1000) + "." +
                std::to_string((driverVer % 1000) / 10) + " (" +
                std::to_string(devCount) + " GPU" + smNote + ")";
    return true;
}

// Zero-lib DXGI + D3D12 hardware adapter probe (uses __uuidof intrinsics, no dxgi.lib/d3d12.lib).
// Selects the D3D12_0-capable hardware GPU with the largest DedicatedVideoMemory unless overridden.
bool checkDmlHardwareReady(const fs::path& dmlDir, int requestedDeviceId,
                           int& outAdapterIdx, bool& outLowVram, std::string& outReason) {
    outAdapterIdx = 0;
    outLowVram    = false;

    if (dmlDir.empty() ||
        !isRegularFileNoThrow(dmlDir / L"onnxruntime.dll") ||
        !isRegularFileNoThrow(dmlDir / L"DirectML.dll")) {
        outReason = "ort_dml runtime DLLs not staged";
        return false;
    }

    HMODULE hDxgi  = ::LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    HMODULE hD3d12 = ::LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!hDxgi || !hD3d12) {
        if (hD3d12) ::FreeLibrary(hD3d12);
        if (hDxgi)  ::FreeLibrary(hDxgi);
        outReason = "system dxgi.dll / d3d12.dll unavailable";
        return false;
    }

    using CreateDXGIFactory1Fn = HRESULT(WINAPI*)(REFIID, void**);
    using D3D12CreateDeviceFn  = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
    const auto createFactory =
        reinterpret_cast<CreateDXGIFactory1Fn>(::GetProcAddress(hDxgi, "CreateDXGIFactory1"));
    const auto createD3d12 =
        reinterpret_cast<D3D12CreateDeviceFn>(::GetProcAddress(hD3d12, "D3D12CreateDevice"));
    if (!createFactory || !createD3d12) {
        ::FreeLibrary(hD3d12);
        ::FreeLibrary(hDxgi);
        outReason = "DXGI / D3D12 entry points unavailable";
        return false;
    }

    IDXGIFactory1* factory = nullptr;
    if (FAILED(createFactory(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory) {
        ::FreeLibrary(hD3d12);
        ::FreeLibrary(hDxgi);
        outReason = "CreateDXGIFactory1 failed";
        return false;
    }

    int         bestIdx  = -1;
    std::size_t bestVram = 0;
    std::string bestName;

    for (UINT idx = 0; idx < 32; ++idx) {
        IDXGIAdapter1* adapter = nullptr;
        const HRESULT hrEnum = factory->EnumAdapters1(idx, &adapter);
        if (hrEnum == DXGI_ERROR_NOT_FOUND || !adapter) break;
        if (FAILED(hrEnum)) continue;

        DXGI_ADAPTER_DESC1 desc{};
        const bool descOk = SUCCEEDED(adapter->GetDesc1(&desc));
        const bool isSoftware = descOk && ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0);
        const bool matchesReq = (requestedDeviceId < 0 || static_cast<int>(idx) == requestedDeviceId);

        if (descOk && !isSoftware && matchesReq) {
            // Microsoft documented zero-allocation probe: ppDevice == nullptr returns S_FALSE if supported.
            const HRESULT hrProbe =
                createD3d12(adapter, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr);
            if (SUCCEEDED(hrProbe)) {
                const std::size_t vram = static_cast<std::size_t>(desc.DedicatedVideoMemory);
                if (bestIdx < 0 || vram > bestVram) {
                    bestIdx  = static_cast<int>(idx);
                    bestVram = vram;
                    bestName = wideToUtf8(std::wstring(desc.Description));
                }
            }
        }
        adapter->Release();
    }

    factory->Release();
    ::FreeLibrary(hD3d12);
    ::FreeLibrary(hDxgi);

    if (bestIdx < 0) {
        outReason = (requestedDeviceId >= 0)
            ? ("requested DX12 hardware adapter " + std::to_string(requestedDeviceId) + " unavailable")
            : "no DX12 hardware GPU adapter found";
        return false;
    }

    constexpr std::size_t kLowVramThresholdBytes = static_cast<std::size_t>(2) << 30; // 2 GiB
    outAdapterIdx = bestIdx;
    outLowVram    = (bestVram < kLowVramThresholdBytes);
    const std::size_t vramMb = bestVram / (1024u * 1024u);
    outReason = "DX12 adapter #" + std::to_string(bestIdx) + " '" + bestName + "' (" +
                std::to_string(vramMb) + " MB VRAM" +
                (outLowVram ? ", low-VRAM batch cap active" : "") + ")";
    return true;
}
#endif

// Negotiate OrtApi version compatible with both ORT 1.26.0 (CUDA) and 1.24.4 (DirectML).
const OrtApi* resolveOrtApi(const OrtApiBase* base) noexcept {
    if (!base || !base->GetApi) return nullptr;
    constexpr uint32_t kApiCandidates[] = {ORT_API_VERSION, 24u, 22u, 17u};
    for (uint32_t ver : kApiCandidates) {
        if (const OrtApi* api = base->GetApi(ver)) return api;
    }
    return nullptr;
}

using AppendDmlFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);

// Process-wide ORT environment (intentionally retained until process exit so Windows
// DLL_PROCESS_DETACH unload order never deadlocks D3D12/DirectML or nvcuda/cudart).
struct GlobalOrtState {
    std::once_flag   initOnce;
    bool             available      = false;
    bool             cudaReady      = false;
    bool             dmlReady       = false;
    bool             dmlLowVram     = false;
    int              dmlAdapterIdx  = 0;
    ModelPrecision   precisionPref  = ModelPrecision::Auto;
    const OrtApi*    api            = nullptr;
    OrtEnv*          env            = nullptr;
    OrtMemoryInfo*   cpuMemInfo     = nullptr;
    AppendDmlFn      dmlAppendFn    = nullptr;
    std::string      versionStr;
    std::string      statusNote;
#ifdef _WIN32
    HMODULE          ortModule      = nullptr;
    HMODULE          directMlModule = nullptr;
    HMODULE          sharedModule   = nullptr;
#endif

    void ensureInit() {
        std::call_once(initOnce, [this]() { initOnceImpl(); });
    }

private:
#ifdef _WIN32
    bool loadSingleOrtDll(const fs::path& dllPath) {
        // Strictly use LOAD_WITH_ALTERED_SEARCH_PATH (never mixed with LOAD_LIBRARY_SEARCH_*).
        UniqueModule mod(::LoadLibraryExW(dllPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
        if (!mod) {
            ofLogWarning("OrtRuntime") << "LoadLibraryExW failed for '"
                                       << pathutil::pathToUtf8(dllPath) << "' (err="
                                       << ::GetLastError() << "); falling back to OpenCV DNN CPU";
            return false;
        }

        auto failClean = [&]() -> bool {
            if (api && cpuMemInfo) {
                api->ReleaseMemoryInfo(cpuMemInfo);
                cpuMemInfo = nullptr;
            }
            if (api && env) {
                api->ReleaseEnv(env);
                env = nullptr;
            }
            api = nullptr;
            versionStr.clear();
            return false;
        };

        using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)(void);
        const auto getBase = reinterpret_cast<GetApiBaseFn>(::GetProcAddress(mod.get(), "OrtGetApiBase"));
        if (!getBase) {
            ofLogWarning("OrtRuntime") << "OrtGetApiBase missing in '" << pathutil::pathToUtf8(dllPath) << "'";
            return failClean();
        }
        const OrtApiBase* base = getBase();
        if (!base) {
            return failClean();
        }
        versionStr = base->GetVersionString() ? base->GetVersionString() : "unknown";
        api        = resolveOrtApi(base);
        if (!api) {
            ofLogWarning("OrtRuntime") << "onnxruntime.dll version '" << versionStr
                                       << "' has no compatible OrtApi table";
            return failClean();
        }

        if (OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "BasketVision", &env)) {
            ofLogWarning("OrtRuntime") << "CreateEnv failed: " << api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return failClean();
        }
        if (OrtStatus* st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpuMemInfo)) {
            ofLogWarning("OrtRuntime") << "CreateCpuMemoryInfo failed: " << api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return failClean();
        }
        if (ortModule) {
            ::FreeLibrary(ortModule);
        }
        ortModule = mod.release();
        return true;
    }
#endif

    void initOnceImpl() {
        const RuntimeEnvPrefs prefs = resolveEnvPrefs();
        precisionPref = prefs.precision;
        if (prefs.provider == ProviderPref::OpenCvOnly) {
            ofLogNotice("OrtRuntime") << "ONNX Runtime disabled via environment; using OpenCV DNN CPU";
            return;
        }

#ifdef _WIN32
        const fs::path primaryDll = locatePrimaryOrtDll();
        const fs::path dmlDir     = locateDmlOrtDir();
        const fs::path exeDir     = exeDirectory();

        std::string cudaReason = "CUDA skipped";
        std::string dmlReason  = "DirectML skipped";

        // Pre-Load Single-Runtime Selection (never load two onnxruntime.dll copies in one process)
        // Tier 1: CUDA (primary onnxruntime.dll v1.26.0)
        if ((prefs.provider == ProviderPref::Auto || prefs.provider == ProviderPref::Cuda) &&
            !prefs.disableCuda && !primaryDll.empty()) {
            configurePersistentCudaJitCache(exeDir);
            const fs::path primaryDir = primaryDll.parent_path();
            const std::vector<fs::path> cudaDirs = discoverCudaRuntimeDirs(primaryDir, exeDir);
            if (checkCudaHardwareReady(primaryDir, cudaDirs, cudaReason)) {
                prependProcessPath(primaryDir, cudaDirs);
                if (loadSingleOrtDll(primaryDll)) {
                    cudaReady  = true;
                    statusNote = cudaReason;
                    available  = true;
                    ofLogNotice("OrtRuntime") << "initialized ONNX Runtime " << versionStr
                                              << " (CUDAExecutionProvider ready: " << statusNote
                                              << "; precision=" << precisionLabel(precisionPref) << ")";
                    return;
                }
            }
        } else if (primaryDll.empty()) {
            cudaReason = "primary onnxruntime.dll not found";
        } else if (prefs.disableCuda) {
            cudaReason = "disabled via BV_DISABLE_CUDA";
        }

        // Tier 2: DirectML (isolated ort_dml/onnxruntime.dll v1.24.4 + DirectML.dll v1.15.4)
        if ((prefs.provider == ProviderPref::Auto || prefs.provider == ProviderPref::Dml) &&
            !prefs.disableDml) {
            int  adapterIdx = 0;
            bool lowVram    = false;
            if (checkDmlHardwareReady(dmlDir, prefs.dmlDeviceId, adapterIdx, lowVram, dmlReason)) {
                // Pin ort_dml/DirectML.dll (against System32\DirectML.dll hijack) and
                // ort_dml/onnxruntime_providers_shared.dll (against bin\ v1.26.0 hijack) BEFORE loading ORT.
                const fs::path directMlPath = dmlDir / L"DirectML.dll";
                UniqueModule dmlMod(::LoadLibraryExW(directMlPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
                UniqueModule sharedMod;
                const fs::path sharedPath = dmlDir / L"onnxruntime_providers_shared.dll";
                if (isRegularFileNoThrow(sharedPath)) {
                    sharedMod.reset(::LoadLibraryExW(sharedPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
                }
                const fs::path dmlOrtDll = dmlDir / L"onnxruntime.dll";
                if (dmlMod && loadSingleOrtDll(dmlOrtDll)) {
                    directMlModule = dmlMod.release();
                    sharedModule   = sharedMod.release();
                    dmlAppendFn = reinterpret_cast<AppendDmlFn>(
                        ::GetProcAddress(ortModule, "OrtSessionOptionsAppendExecutionProvider_DML"));
                    dmlAdapterIdx = adapterIdx;
                    dmlLowVram    = lowVram;
                    dmlReady      = (dmlAppendFn != nullptr);
                    available     = true;
                    statusNote    = dmlReady ? dmlReason : "OrtSessionOptionsAppendExecutionProvider_DML missing";
                    ofLogNotice("OrtRuntime") << "initialized ONNX Runtime " << versionStr << " ("
                                              << (dmlReady ? "DmlExecutionProvider ready: "
                                                           : "CPUExecutionProvider fallback: ")
                                              << statusNote
                                              << "; precision=" << precisionLabel(precisionPref) << ")";
                    return;
                }
                directMlModule = nullptr;
                sharedModule   = nullptr;
                dmlReason = "failed to load ort_dml DLLs";
            }
        } else if (prefs.disableDml) {
            dmlReason = "disabled via BV_DISABLE_DML";
        }

        // Tier 3: CPUExecutionProvider using whichever single onnxruntime.dll is staged
        const fs::path cpuDll = !primaryDll.empty()
                                    ? primaryDll
                                    : (!dmlDir.empty() ? (dmlDir / L"onnxruntime.dll") : fs::path{});
        if (cpuDll.empty()) {
            ofLogNotice("OrtRuntime") << "no onnxruntime.dll found; falling back to OpenCV DNN CPU";
            return;
        }
        if (!loadSingleOrtDll(cpuDll)) return;

        available = true;
        if (prefs.provider == ProviderPref::Cpu) {
            statusNote = "forced CPUExecutionProvider via environment";
        } else {
            statusNote = "CUDA: " + cudaReason + "; DirectML: " + dmlReason;
        }
        ofLogNotice("OrtRuntime") << "initialized ONNX Runtime " << versionStr
                                  << " (CPUExecutionProvider fallback: " << statusNote
                                  << "; precision=" << precisionLabel(precisionPref) << ")";
#endif
    }
};

GlobalOrtState& globalOrt() {
    static GlobalOrtState* state = new GlobalOrtState();
    state->ensureInit();
    return *state;
}

std::string consumeStatusMsg(const OrtApi* api, OrtStatus* st) {
    if (!st) return {};
    const char* msg = api->GetErrorMessage(st);
    std::string s   = msg ? msg : "unknown ORT error";
    api->ReleaseStatus(st);
    return s;
}

// Only coarse bounding-box detectors are allowed to use INT8 on CPU in Auto precision mode.
// Sub-pixel pose (rtmpose_halpe26) and court homography (court_keypoints) stay FP32 on CPU.
bool isInt8WhitelistedDetector(const fs::path& baseModelPath) {
    const std::string stem = toLowerAscii(pathutil::pathToUtf8(baseModelPath.stem()));
    return stem == "yolov8n" || stem == "e_bard_yolov8n";
}

// Sub-pixel SimCC pose (rtmpose_halpe26) requires FP32 in Auto mode on GPU so batch=1 vs
// batched (4/8/12) cuDNN/DX12 convolutions remain numerically consistent and avoid slow
// FP16 depthwise runtime-compiled kernels on Blackwell SM 12.0.
bool isSubpixelPoseModel(const fs::path& baseModelPath) {
    const std::string stem = toLowerAscii(pathutil::pathToUtf8(baseModelPath.stem()));
    return stem == "rtmpose_halpe26";
}

fs::path makeVariantPath(const fs::path& baseModelPath, const wchar_t* suffix) {
    std::wstring name = baseModelPath.stem().wstring();
    name += suffix;
    name += baseModelPath.extension().wstring();
    return baseModelPath.parent_path() / name;
}

bool isVariantFresh(const fs::path& baseModelPath, const fs::path& variantPath, const char* logTag) {
    if (!isRegularFileNoThrow(variantPath)) return false;
    std::error_code ecBase, ecVar;
    const auto baseTime = fs::last_write_time(baseModelPath, ecBase);
    const auto varTime  = fs::last_write_time(variantPath, ecVar);
    if (!ecBase && !ecVar && varTime < baseTime) {
        ofLogWarning(logTag) << "skipping stale model variant '" << pathutil::pathToUtf8(variantPath)
                             << "' (older than base FP32 model)";
        return false;
    }
    return true;
}

struct ModelCandidate {
    fs::path       path;
    ModelPrecision precision = ModelPrecision::Fp32;
};

std::vector<ModelCandidate> resolvePrecisionCandidates(const fs::path& baseModelPath,
                                                       InferenceBackend targetBackend,
                                                       ModelPrecision pref,
                                                       const char* logTag) {
    std::vector<ModelCandidate> out;
    const bool isGpu = (targetBackend == InferenceBackend::OrtCuda ||
                        targetBackend == InferenceBackend::OrtDml);

    auto tryAdd = [&](const wchar_t* suffix, ModelPrecision prec) {
        const fs::path cand = makeVariantPath(baseModelPath, suffix);
        if (isVariantFresh(baseModelPath, cand, logTag)) {
            out.push_back({cand, prec});
        }
    };

    if (pref == ModelPrecision::Fp32) {
        out.push_back({baseModelPath, ModelPrecision::Fp32});
        return out;
    }

    if (isGpu) {
        if (pref == ModelPrecision::Fp16 ||
            (pref == ModelPrecision::Auto && !isSubpixelPoseModel(baseModelPath))) {
            tryAdd(L".fp16", ModelPrecision::Fp16);
        } else if (pref == ModelPrecision::Int8) {
            tryAdd(L".int8", ModelPrecision::Int8);
        }
        out.push_back({baseModelPath, ModelPrecision::Fp32});
        return out;
    }

    // CPU backend: Auto uses INT8 strictly for whitelisted detectors; CPU never runs
    // software-emulated FP16 (even if BV_ORT_PRECISION=fp16 was requested for GPU).
    if (pref == ModelPrecision::Auto) {
        if (isInt8WhitelistedDetector(baseModelPath)) {
            tryAdd(L".int8", ModelPrecision::Int8);
        }
    } else if (pref == ModelPrecision::Int8) {
        tryAdd(L".int8", ModelPrecision::Int8);
    }
    out.push_back({baseModelPath, ModelPrecision::Fp32});
    return out;
}

} // namespace

struct OrtSessionRunner::Impl {
    mutable std::mutex            mutex_;
    const OrtApi*                 api     = nullptr;
    OrtSession*                   session = nullptr;
    std::atomic<InferenceBackend> backend{InferenceBackend::None};
    std::atomic<ModelPrecision>   precision{ModelPrecision::Fp32};
    std::atomic<bool>             lowVram{false};
    fs::path                      baseModelPath;
    fs::path                      activeModelPath;
    std::vector<std::string>      inNames;
    std::vector<std::string>      outNames;
    std::vector<const char*>      outNamePtrs;
    std::vector<OrtValue*>        activeOutputs;

    ~Impl() { resetLocked(); }

    bool isLoadedLocked() const noexcept {
        return backend.load(std::memory_order_acquire) != InferenceBackend::None &&
               session != nullptr && api != nullptr;
    }

    void releaseOutputsLocked() noexcept {
        if (!api) {
            activeOutputs.clear();
            return;
        }
        for (OrtValue* v : activeOutputs) {
            if (v) api->ReleaseValue(v);
        }
        activeOutputs.clear();
    }

    void resetLocked() noexcept {
        releaseOutputsLocked();
        if (api && session) {
            api->ReleaseSession(session);
        }
        session = nullptr;
        api     = nullptr;
        backend.store(InferenceBackend::None, std::memory_order_release);
        precision.store(ModelPrecision::Fp32, std::memory_order_release);
        lowVram.store(false, std::memory_order_release);
        baseModelPath.clear();
        activeModelPath.clear();
        inNames.clear();
        outNames.clear();
        outNamePtrs.clear();
    }

    bool tryCreateSession(GlobalOrtState& rt, const fs::path& basePath,
                          const fs::path& mdlPath, InferenceBackend targetBackend,
                          ModelPrecision mdlPrec, const char* logTag) {
        OrtSessionOptions* opts = nullptr;
        if (OrtStatus* st = rt.api->CreateSessionOptions(&opts)) {
            ofLogWarning(logTag) << "ORT CreateSessionOptions failed: "
                                 << consumeStatusMsg(rt.api, st);
            return false;
        }
        releaseStatusIfAny(rt.api, rt.api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

        if (targetBackend == InferenceBackend::OrtCuda) {
            releaseStatusIfAny(rt.api, rt.api->SetIntraOpNumThreads(opts, 2));
            OrtCUDAProviderOptionsV2* cudaOpts = nullptr;
            if (OrtStatus* st = rt.api->CreateCUDAProviderOptions(&cudaOpts)) {
                ofLogWarning(logTag) << "ORT CreateCUDAProviderOptions failed ("
                                     << consumeStatusMsg(rt.api, st) << ")";
                rt.api->ReleaseSessionOptions(opts);
                return false;
            }
            const char* keys5[] = {"device_id", "cudnn_conv_algo_search",
                                   "do_copy_in_default_stream", "use_tf32",
                                   "arena_extend_strategy"};
            const char* vals5[] = {"0", "HEURISTIC", "1", "0", "kSameAsRequested"};
            if (OrtStatus* st5 = rt.api->UpdateCUDAProviderOptions(cudaOpts, keys5, vals5, 5)) {
                rt.api->ReleaseStatus(st5);
                const char* keys3[] = {"device_id", "cudnn_conv_algo_search",
                                       "do_copy_in_default_stream"};
                const char* vals3[] = {"0", "HEURISTIC", "1"};
                releaseStatusIfAny(rt.api, rt.api->UpdateCUDAProviderOptions(cudaOpts, keys3, vals3, 3));
            }
            OrtStatus* appendSt = rt.api->SessionOptionsAppendExecutionProvider_CUDA_V2(opts, cudaOpts);
            rt.api->ReleaseCUDAProviderOptions(cudaOpts);
            if (appendSt) {
                ofLogWarning(logTag) << "ORT CUDA EP unavailable ("
                                     << consumeStatusMsg(rt.api, appendSt) << ")";
                rt.api->ReleaseSessionOptions(opts);
                return false;
            }
        } else if (targetBackend == InferenceBackend::OrtDml) {
            if (!rt.dmlAppendFn) {
                rt.api->ReleaseSessionOptions(opts);
                return false;
            }
            // DirectML EP requires sequential execution and disabled memory pattern optimization.
            releaseStatusIfAny(rt.api, rt.api->DisableMemPattern(opts));
            releaseStatusIfAny(rt.api, rt.api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL));
            releaseStatusIfAny(rt.api, rt.api->SetIntraOpNumThreads(opts, 1));
            OrtStatus* appendSt = rt.dmlAppendFn(opts, rt.dmlAdapterIdx);
            if (appendSt) {
                ofLogWarning(logTag) << "ORT DirectML EP unavailable ("
                                     << consumeStatusMsg(rt.api, appendSt) << ")";
                rt.api->ReleaseSessionOptions(opts);
                return false;
            }
        } else {
            const unsigned int hw = std::thread::hardware_concurrency();
            const int intra = std::clamp(static_cast<int>(hw > 0 ? hw / 2 : 4), 2, 8);
            releaseStatusIfAny(rt.api, rt.api->SetIntraOpNumThreads(opts, intra));
            releaseStatusIfAny(rt.api, rt.api->SetInterOpNumThreads(opts, 1));
        }

#ifdef _WIN32
        const std::wstring wpath = mdlPath.wstring();
        OrtStatus* sessSt = rt.api->CreateSession(rt.env, wpath.c_str(), opts, &session);
#else
        const std::string npath = pathutil::pathToUtf8(mdlPath);
        OrtStatus* sessSt = rt.api->CreateSession(rt.env, npath.c_str(), opts, &session);
#endif
        rt.api->ReleaseSessionOptions(opts);
        if (sessSt) {
            const std::string err = consumeStatusMsg(rt.api, sessSt);
            ofLogWarning(logTag) << "ORT session init failed for '" << pathutil::pathToUtf8(mdlPath)
                                 << "' (" << err << ")";
            session = nullptr;
            return false;
        }
        api             = rt.api;
        baseModelPath   = basePath;
        activeModelPath = mdlPath;
        backend.store(targetBackend, std::memory_order_release);
        precision.store(mdlPrec, std::memory_order_release);
        lowVram.store(targetBackend == InferenceBackend::OrtDml && rt.dmlLowVram,
                      std::memory_order_release);
        return true;
    }

    // Execute a 1-sample synthetic forward pass on GPU (CUDA or DirectML) so lazy cuDNN/DX12
    // shader compilation errors, FP16 NaN/Inf overflow, or VRAM shortages fail fast and fall back.
    bool validateDeviceExecution(GlobalOrtState& rt, const char* logTag) {
        if (!api || !session || inNames.size() != 1 || outNamePtrs.empty()) return true;

        OrtTypeInfo* typeInfo = nullptr;
        if (OrtStatus* st = api->SessionGetInputTypeInfo(session, 0, &typeInfo)) {
            api->ReleaseStatus(st);
            return true;
        }
        const OrtTensorTypeAndShapeInfo* tensorInfo = nullptr;
        if (OrtStatus* st = api->CastTypeInfoToTensorInfo(typeInfo, &tensorInfo)) {
            api->ReleaseStatus(st);
            api->ReleaseTypeInfo(typeInfo);
            return true;
        }
        ONNXTensorElementDataType elemType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        if (OrtStatus* st = api->GetTensorElementType(tensorInfo, &elemType)) {
            api->ReleaseStatus(st);
            api->ReleaseTypeInfo(typeInfo);
            return true;
        }
        std::size_t rank = 0;
        if (OrtStatus* st = api->GetDimensionsCount(tensorInfo, &rank)) {
            api->ReleaseStatus(st);
            api->ReleaseTypeInfo(typeInfo);
            return true;
        }
        std::vector<int64_t> dims(rank, 1);
        if (rank > 0) {
            if (OrtStatus* st = api->GetDimensions(tensorInfo, dims.data(), rank)) {
                api->ReleaseStatus(st);
                api->ReleaseTypeInfo(typeInfo);
                return true;
            }
        }
        api->ReleaseTypeInfo(typeInfo);

        if (elemType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || rank == 0) return true;

        std::size_t elemCount = 1;
        for (int64_t& d : dims) {
            if (d <= 0) d = 1; // Dynamic/symbolic axis (e.g. 'batch' = 1)
            if (d > (1LL << 24) || elemCount > (static_cast<std::size_t>(1) << 26) / static_cast<std::size_t>(d)) {
                return true;
            }
            elemCount *= static_cast<std::size_t>(d);
        }

        std::vector<float> zeroInput(elemCount, 0.f);
        OrtValue* inVal = nullptr;
        if (OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
                rt.cpuMemInfo, zeroInput.data(), elemCount * sizeof(float),
                dims.data(), dims.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVal)) {
            ofLogWarning(logTag) << "ORT GPU warmup tensor creation failed ("
                                 << consumeStatusMsg(api, st) << ")";
            return false;
        }

        const char* inNamePtr = inNames[0].c_str();
        std::vector<OrtValue*> warmOutputs(outNamePtrs.size(), nullptr);
        OrtStatus* runSt = api->Run(session, nullptr, &inNamePtr, &inVal, 1,
                                    outNamePtrs.data(), outNamePtrs.size(), warmOutputs.data());
        api->ReleaseValue(inVal);

        bool outputsFinite = true;
        if (!runSt) {
            for (OrtValue* v : warmOutputs) {
                if (!v) continue;
                OrtTensorTypeAndShapeInfo* info = nullptr;
                if (OrtStatus* st = api->GetTensorTypeAndShape(v, &info)) {
                    api->ReleaseStatus(st);
                    continue;
                }
                ONNXTensorElementDataType outType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
                std::size_t outElems = 0;
                OrtStatus* tSt = api->GetTensorElementType(info, &outType);
                OrtStatus* cSt = api->GetTensorShapeElementCount(info, &outElems);
                api->ReleaseTensorTypeAndShapeInfo(info);
                releaseStatusIfAny(api, tSt);
                releaseStatusIfAny(api, cSt);
                if (!tSt && !cSt && outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && outElems > 0) {
                    float* ptr = nullptr;
                    if (OrtStatus* dSt = api->GetTensorMutableData(v, reinterpret_cast<void**>(&ptr))) {
                        api->ReleaseStatus(dSt);
                    } else if (ptr) {
                        const std::size_t step = std::max<std::size_t>(1u, outElems / 4096u);
                        for (std::size_t k = 0; k < outElems; k += step) {
                            if (!std::isfinite(ptr[k])) {
                                outputsFinite = false;
                                break;
                            }
                        }
                        if (outputsFinite && !std::isfinite(ptr[outElems - 1u])) {
                            outputsFinite = false;
                        }
                    }
                }
                if (!outputsFinite) break;
            }
        }

        for (OrtValue* v : warmOutputs) {
            if (v) api->ReleaseValue(v);
        }
        if (runSt) {
            ofLogWarning(logTag) << "ORT GPU validation forward failed for '"
                                 << pathutil::pathToUtf8(activeModelPath) << "' ("
                                 << consumeStatusMsg(api, runSt) << ")";
            return false;
        }
        if (!outputsFinite) {
            ofLogWarning(logTag) << "ORT GPU validation produced non-finite (NaN/Inf) output for '"
                                 << pathutil::pathToUtf8(activeModelPath) << "'; rejecting variant";
            return false;
        }
        return true;
    }

    bool queryIoMetadata(const char* logTag) {
        OrtAllocator* alloc = nullptr;
        if (OrtStatus* st = api->GetAllocatorWithDefaultOptions(&alloc)) {
            ofLogError(logTag) << "ORT GetAllocatorWithDefaultOptions failed: "
                               << consumeStatusMsg(api, st);
            return false;
        }
        std::size_t numIn = 0, numOut = 0;
        if (OrtStatus* st = api->SessionGetInputCount(session, &numIn)) {
            ofLogError(logTag) << "ORT SessionGetInputCount failed: " << consumeStatusMsg(api, st);
            return false;
        }
        if (OrtStatus* st = api->SessionGetOutputCount(session, &numOut)) {
            ofLogError(logTag) << "ORT SessionGetOutputCount failed: " << consumeStatusMsg(api, st);
            return false;
        }
        if (numIn == 0 || numOut == 0) {
            ofLogError(logTag) << "ORT model has invalid I/O counts (in=" << numIn
                               << ", out=" << numOut << ")";
            return false;
        }

        inNames.reserve(numIn);
        for (std::size_t i = 0; i < numIn; ++i) {
            char* namePtr = nullptr;
            if (OrtStatus* st = api->SessionGetInputName(session, i, alloc, &namePtr)) {
                ofLogError(logTag) << "ORT SessionGetInputName failed: "
                                   << consumeStatusMsg(api, st);
                return false;
            }
            inNames.emplace_back(namePtr ? namePtr : "");
            if (namePtr) {
                releaseStatusIfAny(api, api->AllocatorFree(alloc, namePtr));
            }
        }

        outNames.reserve(numOut);
        for (std::size_t i = 0; i < numOut; ++i) {
            char* namePtr = nullptr;
            if (OrtStatus* st = api->SessionGetOutputName(session, i, alloc, &namePtr)) {
                ofLogError(logTag) << "ORT SessionGetOutputName failed: "
                                   << consumeStatusMsg(api, st);
                return false;
            }
            outNames.emplace_back(namePtr ? namePtr : "");
            if (namePtr) {
                releaseStatusIfAny(api, api->AllocatorFree(alloc, namePtr));
            }
        }
        outNamePtrs.reserve(outNames.size());
        for (const std::string& s : outNames) outNamePtrs.push_back(s.c_str());
        return true;
    }

    bool loadWithCandidates(GlobalOrtState& rt, const fs::path& basePath,
                            InferenceBackend targetBackend, ModelPrecision pref,
                            const char* logTag) {
        const auto candidates = resolvePrecisionCandidates(basePath, targetBackend, pref, logTag);
        const bool validateGpu = (targetBackend == InferenceBackend::OrtCuda ||
                                  targetBackend == InferenceBackend::OrtDml);
        for (const ModelCandidate& cand : candidates) {
            resetLocked();
            const auto t0 = std::chrono::steady_clock::now();
            if (!tryCreateSession(rt, basePath, cand.path, targetBackend, cand.precision, logTag)) {
                continue;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (!queryIoMetadata(logTag)) {
                resetLocked();
                continue;
            }
            if (validateGpu && !validateDeviceExecution(rt, logTag)) {
                resetLocked();
                continue;
            }
            const auto t2 = std::chrono::steady_clock::now();
            const double sessMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double valMs  = std::chrono::duration<double, std::milli>(t2 - t1).count();
            ofLogNotice(logTag) << "ORT ready '" << pathutil::pathToUtf8(cand.path.filename())
                                << "' [" << precisionLabel(cand.precision)
                                << "] createSession=" << sessMs << " ms, validate=" << valMs << " ms";
            return true;
        }
        resetLocked();
        return false;
    }
};

OrtSessionRunner::OrtSessionRunner() : impl_(std::make_unique<Impl>()) {}
OrtSessionRunner::~OrtSessionRunner() = default;
OrtSessionRunner::OrtSessionRunner(OrtSessionRunner&&) noexcept = default;
OrtSessionRunner& OrtSessionRunner::operator=(OrtSessionRunner&&) noexcept = default;

void OrtSessionRunner::reset() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->resetLocked();
}

bool OrtSessionRunner::isLoaded() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    return impl_->isLoadedLocked();
}

InferenceBackend OrtSessionRunner::backend() const noexcept {
    if (!impl_) return InferenceBackend::None;
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    return impl_->backend.load(std::memory_order_acquire);
}

const char* OrtSessionRunner::backendName() const noexcept {
    switch (backend()) {
        case InferenceBackend::OrtCuda:   return "ONNXRuntime-CUDA";
        case InferenceBackend::OrtDml:    return "ONNXRuntime-DirectML";
        case InferenceBackend::OrtCpu:    return "ONNXRuntime-CPU";
        case InferenceBackend::OpenCvCpu: return "OpenCV-DNN-CPU";
        default:                          return "None";
    }
}

ModelPrecision OrtSessionRunner::precision() const noexcept {
    return impl_ ? impl_->precision.load(std::memory_order_acquire) : ModelPrecision::Fp32;
}

const char* OrtSessionRunner::precisionName() const noexcept {
    return precisionLabel(precision());
}

bool OrtSessionRunner::isLowVramGpu() const noexcept {
    return impl_ && impl_->lowVram.load(std::memory_order_acquire);
}

void OrtSessionRunner::releaseOutputs() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->releaseOutputsLocked();
}

bool OrtSessionRunner::load(const std::string& onnxPath, const char* logTag) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    impl_->resetLocked();

    const char* tag = (logTag && logTag[0] != '\0') ? logTag : "OrtRuntime";
    if (onnxPath.empty()) return false;

    GlobalOrtState& rt = globalOrt();
    if (!rt.available || !rt.api || !rt.env) return false;

    fs::path basePath;
    if (!pathutil::resolveExistingFsPath(onnxPath, basePath) || !isRegularFileNoThrow(basePath)) {
        return false;
    }

    if (rt.cudaReady) {
        if (impl_->loadWithCandidates(rt, basePath, InferenceBackend::OrtCuda, rt.precisionPref, tag)) {
            return true;
        }
    } else if (rt.dmlReady) {
        if (impl_->loadWithCandidates(rt, basePath, InferenceBackend::OrtDml, rt.precisionPref, tag)) {
            return true;
        }
    }

    // CPU fallback inside the active single ORT runtime (resolvePrecisionCandidates keeps CPU off FP16).
    const ModelPrecision cpuPref =
        (rt.precisionPref == ModelPrecision::Fp16) ? ModelPrecision::Auto : rt.precisionPref;
    return impl_->loadWithCandidates(rt, basePath, InferenceBackend::OrtCpu, cpuPref, tag);
}

bool OrtSessionRunner::runFloat(const float* inputData, std::size_t inputCount,
                                const int64_t* inputDims, std::size_t inputRank,
                                const std::vector<const char*>& requestedOutputs,
                                std::vector<OrtTensorView>& outViews,
                                const char* logTag) {
    outViews.clear();
    if (!impl_) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    if (!impl_->isLoadedLocked()) return false;

    const char* tag = (logTag && logTag[0] != '\0') ? logTag : "OrtRuntime";

    // Deep-copy caller-supplied output names before releaseOutputsLocked()/resetLocked()
    // so pointers referencing impl_->outNames cannot dangle across CPU fallback reload.
    std::vector<std::string> requestedOwned;
    std::vector<const char*> requestedPtrs;
    if (!requestedOutputs.empty()) {
        requestedOwned.reserve(requestedOutputs.size());
        for (const char* name : requestedOutputs) {
            if (!name) {
                ofLogError(tag) << "ORT runFloat(): null output name in requestedOutputs";
                return false;
            }
            requestedOwned.emplace_back(name);
        }
        requestedPtrs.reserve(requestedOwned.size());
        for (const std::string& s : requestedOwned) {
            requestedPtrs.push_back(s.c_str());
        }
    }

    impl_->releaseOutputsLocked();

    if (!inputData || inputCount == 0 || !inputDims || inputRank == 0 || impl_->inNames.empty()) {
        ofLogError(tag) << "ORT runFloat(): invalid input tensor arguments";
        return false;
    }
    if (inputCount > (std::numeric_limits<std::size_t>::max)() / sizeof(float)) {
        ofLogError(tag) << "ORT runFloat(): input byte size overflow";
        return false;
    }
    std::size_t dimProd = 1;
    for (std::size_t i = 0; i < inputRank; ++i) {
        if (inputDims[i] <= 0) {
            ofLogError(tag) << "ORT runFloat(): non-positive input dimension";
            return false;
        }
        const auto d = static_cast<std::size_t>(inputDims[i]);
        if (d > (std::numeric_limits<std::size_t>::max)() / dimProd) {
            ofLogError(tag) << "ORT runFloat(): input dimension product overflow";
            return false;
        }
        dimProd *= d;
    }
    if (dimProd != inputCount) {
        ofLogError(tag) << "ORT runFloat(): inputCount does not match inputDims product";
        return false;
    }

    GlobalOrtState& rt = globalOrt();
    const OrtApi* api  = impl_->api;

    OrtValue* inVal = nullptr;
    if (OrtStatus* st = api->CreateTensorWithDataAsOrtValue(
            rt.cpuMemInfo, const_cast<float*>(inputData), inputCount * sizeof(float),
            inputDims, inputRank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inVal)) {
        ofLogError(tag) << "ORT CreateTensorWithDataAsOrtValue failed: "
                        << consumeStatusMsg(api, st);
        return false;
    }

    const std::size_t numOut =
        requestedPtrs.empty() ? impl_->outNamePtrs.size() : requestedPtrs.size();
    if (numOut == 0) {
        api->ReleaseValue(inVal);
        return false;
    }

    const char* inNamePtr = impl_->inNames[0].c_str();
    const char* const* outNamesPtr =
        requestedPtrs.empty() ? impl_->outNamePtrs.data() : requestedPtrs.data();

    impl_->activeOutputs.assign(numOut, nullptr);
    OrtStatus* runSt = api->Run(impl_->session, nullptr, &inNamePtr, &inVal, 1,
                                outNamesPtr, numOut, impl_->activeOutputs.data());
    const InferenceBackend curBackend = impl_->backend.load(std::memory_order_acquire);
    if (runSt &&
        (curBackend == InferenceBackend::OrtCuda || curBackend == InferenceBackend::OrtDml) &&
        !impl_->baseModelPath.empty()) {
        const std::string gpuErr = consumeStatusMsg(api, runSt);
        runSt = nullptr;
        const fs::path savedBasePath = impl_->baseModelPath;
        ofLogWarning(tag) << "ORT GPU Run failed (" << gpuErr
                          << "); switching session from base model to CPUExecutionProvider";
        // Always re-resolve CPU candidates from baseModelPath so FP16 is never run on CPU.
        const ModelPrecision cpuPref =
            (rt.precisionPref == ModelPrecision::Fp32) ? ModelPrecision::Fp32 : ModelPrecision::Auto;
        if (impl_->loadWithCandidates(rt, savedBasePath, InferenceBackend::OrtCpu, cpuPref, tag) &&
            (requestedPtrs.empty() ? impl_->outNamePtrs.size() == numOut : true)) {
            api         = impl_->api;
            inNamePtr   = impl_->inNames[0].c_str();
            outNamesPtr = requestedPtrs.empty() ? impl_->outNamePtrs.data()
                                                : requestedPtrs.data();
            impl_->activeOutputs.assign(numOut, nullptr);
            runSt = api->Run(impl_->session, nullptr, &inNamePtr, &inVal, 1,
                             outNamesPtr, numOut, impl_->activeOutputs.data());
        } else {
            api->ReleaseValue(inVal);
            impl_->resetLocked();
            return false;
        }
    }
    api->ReleaseValue(inVal);
    if (runSt) {
        ofLogError(tag) << "ORT Run failed: " << consumeStatusMsg(api, runSt);
        impl_->releaseOutputsLocked();
        return false;
    }

    outViews.resize(numOut);
    for (std::size_t i = 0; i < numOut; ++i) {
        OrtValue* val = impl_->activeOutputs[i];
        if (!val) {
            impl_->releaseOutputsLocked();
            outViews.clear();
            return false;
        }
        OrtTensorTypeAndShapeInfo* info = nullptr;
        if (OrtStatus* st = api->GetTensorTypeAndShape(val, &info)) {
            ofLogError(tag) << "ORT GetTensorTypeAndShape failed: " << consumeStatusMsg(api, st);
            impl_->releaseOutputsLocked();
            outViews.clear();
            return false;
        }
        ONNXTensorElementDataType elemType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        OrtStatus* typeSt = api->GetTensorElementType(info, &elemType);
        std::size_t dimCount = 0;
        OrtStatus* cntSt = api->GetDimensionsCount(info, &dimCount);
        OrtStatus* dimSt = nullptr;
        if (!typeSt && !cntSt) {
            outViews[i].shape.resize(dimCount, 0);
            if (dimCount > 0) {
                dimSt = api->GetDimensions(info, outViews[i].shape.data(), dimCount);
            }
        }
        api->ReleaseTensorTypeAndShapeInfo(info);
        if (typeSt || cntSt || dimSt) {
            const std::string err = typeSt ? consumeStatusMsg(api, typeSt)
                                           : (cntSt ? consumeStatusMsg(api, cntSt)
                                                    : consumeStatusMsg(api, dimSt));
            if (typeSt) {
                releaseStatusIfAny(api, cntSt);
                releaseStatusIfAny(api, dimSt);
            } else if (cntSt) {
                releaseStatusIfAny(api, dimSt);
            }
            ofLogError(tag) << "ORT output shape query failed: " << err;
            impl_->releaseOutputsLocked();
            outViews.clear();
            return false;
        }

        if (elemType != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            ofLogError(tag) << "ORT output[" << i << "] is not float32";
            impl_->releaseOutputsLocked();
            outViews.clear();
            return false;
        }
        float* ptr = nullptr;
        if (OrtStatus* st = api->GetTensorMutableData(val, reinterpret_cast<void**>(&ptr))) {
            ofLogError(tag) << "ORT GetTensorMutableData failed: " << consumeStatusMsg(api, st);
            impl_->releaseOutputsLocked();
            outViews.clear();
            return false;
        }
        outViews[i].data = ptr;
    }
    return true;
}

} // namespace bv
