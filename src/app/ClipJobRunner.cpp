#include "app/ClipJobRunner.h"
#include "app/JsonSaxUtil.h"
#include "core/PathUtil.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string_view>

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

std::string trimAscii(std::string s) {
    while (!s.empty() && static_cast<unsigned char>(s.front()) <= 0x20u) s.erase(s.begin());
    while (!s.empty() && static_cast<unsigned char>(s.back()) <= 0x20u) s.pop_back();
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

bool startsWithNoCase(const std::string& s, const char* prefix) {
    std::size_t i = 0;
    while (prefix[i] != '\0') {
        if (i >= s.size()) return false;
        char a = s[i];
        char b = prefix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
        ++i;
    }
    return true;
}

#ifdef _WIN32
std::wstring quoteWinArg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    std::size_t bsCount = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++bsCount;
        } else if (c == L'"') {
            out.append(bsCount * 2 + 1, L'\\');
            out.push_back(L'"');
            bsCount = 0;
        } else {
            if (bsCount > 0) { out.append(bsCount, L'\\'); bsCount = 0; }
            out.push_back(c);
        }
    }
    if (bsCount > 0) out.append(bsCount * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::wstring buildAnalyzeWorkerCommandWide(const std::wstring& scriptPath,
                                           const std::wstring& sourceArg,
                                           float maxMinutes,
                                           const std::wstring& progressPath) {
    wchar_t minBuf[32] = {0};
    std::swprintf(minBuf, sizeof(minBuf) / sizeof(wchar_t), L"%.2f",
                  (std::isfinite(maxMinutes) && maxMinutes > 0.f) ? static_cast<double>(maxMinutes) : 0.0);

    return L"python -W ignore -u " + quoteWinArg(scriptPath) +
           L" --input " + quoteWinArg(sourceArg) +
           L" --max-minutes " + minBuf +
           L" --progress-json " + quoteWinArg(progressPath) +
           L" --export-stats";
}

std::wstring utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                                        static_cast<int>(s.size()), nullptr, 0);
    if (n > 0) {
        std::wstring out(static_cast<std::size_t>(n), L'\0');
        ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(),
                              static_cast<int>(s.size()), out.data(), n);
        return out;
    }
    const int nAcp = ::MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (nAcp <= 0) return {};
    std::wstring out(static_cast<std::size_t>(nAcp), L'\0');
    ::MultiByteToWideChar(CP_ACP, 0, s.data(), static_cast<int>(s.size()), out.data(), nAcp);
    return out;
}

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
#endif

class ProgressSax final : public sax::FastSaxHandler {
public:
    ClipJobStatus st;
    bool          sawObject = false;

    bool boolean(bool val) override {
        if (depth_ == 1) {
            if (key_ == "done") st.finished = val;
            else if (key_ == "ok" || key_ == "succeeded") st.succeeded = val;
        }
        return true;
    }

    bool string_val(std::string_view val) override {
        if (depth_ == 1) {
            if (key_ == "stage") st.stage.assign(val.data(), val.size());
            else if (key_ == "detail") st.detail.assign(val.data(), val.size());
            else if (key_ == "clipId") st.clipId.assign(val.data(), val.size());
            else if (key_ == "error") st.error.assign(val.data(), val.size());
        }
        return true;
    }

    bool number_integer(std::int64_t val) override {
        if (depth_ == 1 && key_ == "percent") st.percent = std::clamp(static_cast<float>(val), 0.f, 100.f);
        return true;
    }
    bool number_unsigned(std::uint64_t val) override {
        if (depth_ == 1 && key_ == "percent") st.percent = std::clamp(static_cast<float>(val), 0.f, 100.f);
        return true;
    }
    bool number_float(double val) override {
        if (depth_ == 1 && key_ == "percent" && std::isfinite(val)) {
            st.percent = std::clamp(static_cast<float>(val), 0.f, 100.f);
        }
        return true;
    }

    bool start_object() override { ++depth_; if (depth_ == 1) sawObject = true; return true; }
    bool end_object() override { --depth_; return true; }
    bool key(std::string_view val) override { if (depth_ == 1) key_.assign(val.data(), val.size()); return true; }

private:
    int         depth_ = 0;
    std::string key_;
};

} // namespace

ClipJobRunner::~ClipJobRunner() {
    cancel();
}

bool ClipJobRunner::validateSourceInput(const std::string& raw, std::string& cleaned, std::string& outError) {
    cleaned = trimAscii(raw);
    outError.clear();
    if (cleaned.empty()) {
        outError = "Source path or URL is empty";
        return false;
    }
    for (char c : cleaned) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc < 0x20u || uc == 0x7Fu) {
            outError = "Source contains invalid control characters";
            return false;
        }
    }
    if (startsWithNoCase(cleaned, "http://") || startsWithNoCase(cleaned, "https://")) {
        if (cleaned.size() < 12) {
            outError = "URL appears incomplete";
            return false;
        }
        for (char c : cleaned) {
            const auto uc = static_cast<unsigned char>(c);
            if (uc <= 0x20u || c == '"' || c == '\'') {
                outError = "URL contains invalid whitespace or quotes";
                return false;
            }
        }
        return true;
    }
    fs::path p;
    std::error_code ec;
    if (!pathutil::resolveExistingFsPath(cleaned, p) || !fs::is_regular_file(p, ec) || ec) {
        outError = "File not found: " + cleaned;
        return false;
    }
    cleaned = pathutil::pathToUtf8(p);
    return true;
}

double ClipJobRunner::computeImportEtaSec(double elapsedSec, float percent) {
    if (!std::isfinite(elapsedSec) || !std::isfinite(percent)) return -1.0;
    if (elapsedSec < 1.0 || percent < 2.0f || percent >= 99.5f) return -1.0;
    const double p   = static_cast<double>(percent);
    const double eta = elapsedSec * (100.0 - p) / p;
    if (!std::isfinite(eta)) return -1.0;
    return std::clamp(eta, 0.0, 86400.0);
}

bool ClipJobRunner::parseProgressJson(const std::string& rawBytes, ClipJobStatus& out) {
    if (rawBytes.empty()) return false;
    ProgressSax sax;
    if (!sax::parseJson(rawBytes, sax) || !sax.sawObject) return false;
    out.percent   = sax.st.percent;
    out.stage     = sax.st.stage;
    out.detail    = sax.st.detail;
    out.clipId    = sax.st.clipId;
    out.error     = sax.st.error;
    out.finished  = sax.st.finished;
    out.succeeded = sax.st.succeeded;
    return true;
}

void ClipJobRunner::closeHandles() {
#ifdef _WIN32
    if (procHandle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(procHandle_));
        procHandle_ = nullptr;
    }
    if (jobHandle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(jobHandle_));
        jobHandle_ = nullptr;
    }
    if (logHandle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(logHandle_));
        logHandle_ = nullptr;
    }
#endif
}

void ClipJobRunner::cancel() {
#ifdef _WIN32
    if (jobHandle_ != nullptr) {
        ::TerminateJobObject(static_cast<HANDLE>(jobHandle_), 1);
    }
    if (procHandle_ != nullptr) {
        if (jobHandle_ == nullptr) {
            ::TerminateProcess(static_cast<HANDLE>(procHandle_), 1);
        }
        ::WaitForSingleObject(static_cast<HANDLE>(procHandle_), 1500);
    }
#endif
    closeHandles();
    if (status_.active) {
        const auto now    = std::chrono::steady_clock::now();
        status_.active    = false;
        status_.finished  = true;
        status_.succeeded = false;
        status_.stage     = "CANCELLED";
        status_.error     = "Cancelled by user";
        status_.elapsedSec = std::max(0.0, std::chrono::duration<double>(now - startedAt_).count());
        status_.etaSec    = -1.0;
        status_.logPath   = logPath_;
    }
}

bool ClipJobRunner::start(const std::string& source, float maxMinutes, const std::string& cacheRoot,
                          std::string& outError) {
    outError.clear();
    if (status_.active) {
        outError = "An import job is already running";
        return false;
    }

    std::string cleaned;
    if (!validateSourceInput(source, cleaned, outError)) {
        return false;
    }

    // Locate projectRoot/tools/analyze_nba.py relative to bin/data.
    fs::path dataFs;
    if (!pathutil::makeFsPath(ofToDataPath("", true), dataFs)) {
        outError = "Cannot resolve data directory";
        return false;
    }
    fs::path normData = dataFs.lexically_normal();
    while (!normData.empty() && !normData.has_filename()) {
        const fs::path p = normData.parent_path();
        if (p == normData) break;
        normData = p;
    }
    std::error_code ec;
    fs::path projectRoot = normData.parent_path().parent_path();
    fs::path scriptFs    = projectRoot / "tools" / "analyze_nba.py";
    if (!fs::is_regular_file(scriptFs, ec) || ec) {
        // Fallback when launched directly from repo root or bin/
        ec.clear();
        const fs::path cwd = fs::current_path(ec);
        scriptFs = cwd / "tools" / "analyze_nba.py";
        if (ec || !fs::is_regular_file(scriptFs, ec) || ec) {
            ec.clear();
            scriptFs = cwd.parent_path() / "tools" / "analyze_nba.py";
            if (!fs::is_regular_file(scriptFs, ec) || ec) {
                outError = "Worker script missing: tools/analyze_nba.py";
                return false;
            }
        }
        projectRoot = scriptFs.parent_path().parent_path();
    }

    fs::path cacheFs;
    if (!pathutil::makeFsPath(cacheRoot, cacheFs)) {
        outError = "Invalid cache directory";
        return false;
    }
    fs::create_directories(cacheFs, ec);

    const fs::path progFs = cacheFs / "_import_progress.json";
    const fs::path logFs  = cacheFs / "_import_last.log";
    progressPath_         = pathutil::pathToUtf8(progFs);
    logPath_              = pathutil::pathToUtf8(logFs);
    fs::remove(progFs, ec);

#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hLog = ::CreateFileW(logFs.wstring().c_str(), GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hLog == INVALID_HANDLE_VALUE) {
        outError = "Cannot open import log file";
        return false;
    }

    const std::wstring pythonExe = resolvePythonExeFromPathW();
    if (pythonExe.empty()) {
        ::CloseHandle(hLog);
        outError = "python.exe not found on PATH";
        ofLogError("ClipJobRunner") << outError;
        return false;
    }

    fs::path cleanedFs;
    pathutil::makeFsPath(cleaned, cleanedFs);
    const std::wstring wSource = (startsWithNoCase(cleaned, "http://") || startsWithNoCase(cleaned, "https://"))
                                     ? utf8ToWide(cleaned)
                                     : cleanedFs.wstring();

    std::wstring cmd = buildAnalyzeWorkerCommandWide(scriptFs.wstring(), wSource, maxMinutes, progFs.wstring());

    HANDLE hNul = ::CreateFileW(L"NUL", GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOW si{};
    si.cb          = sizeof(si);
    si.dwFlags     = STARTF_USESTDHANDLES;
    si.hStdOutput  = hLog;
    si.hStdError   = hLog;
    si.hStdInput   = (hNul != INVALID_HANDLE_VALUE) ? hNul : ::GetStdHandle(STD_INPUT_HANDLE);

    HANDLE hJob = ::CreateJobObjectW(nullptr, nullptr);
    if (hJob != nullptr) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!::SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
            ::CloseHandle(hJob);
            hJob = nullptr;
        }
    }

    PROCESS_INFORMATION pi{};
    std::wstring mutableCmd = cmd;
    const DWORD createFlags = CREATE_NO_WINDOW | (hJob != nullptr ? CREATE_SUSPENDED : 0u);
    const BOOL ok = ::CreateProcessW(pythonExe.c_str(), mutableCmd.data(), nullptr, nullptr, TRUE,
                                     createFlags, nullptr, projectRoot.wstring().c_str(),
                                     &si, &pi);
    ::CloseHandle(hLog);
    if (hNul != INVALID_HANDLE_VALUE) ::CloseHandle(hNul);
    if (!ok) {
        const DWORD errCode = ::GetLastError();
        if (hJob != nullptr) ::CloseHandle(hJob);
        outError = "Failed to launch python worker (Win32 error " + std::to_string(errCode) + ")";
        ofLogError("ClipJobRunner") << outError;
        return false;
    }
    if (hJob != nullptr) {
        if (!::AssignProcessToJobObject(hJob, pi.hProcess)) {
            ::CloseHandle(hJob);
            hJob = nullptr;
        }
        ::ResumeThread(pi.hThread);
    }
    ::CloseHandle(pi.hThread);
    procHandle_ = static_cast<void*>(pi.hProcess);
    jobHandle_  = static_cast<void*>(hJob);
    logHandle_  = nullptr;

    const auto now     = std::chrono::steady_clock::now();
    startedAt_         = now;
    lastPollTime_      = now;
    status_            = ClipJobStatus{};
    status_.active     = true;
    status_.percent    = 1.f;
    status_.elapsedSec = 0.0;
    status_.etaSec     = -1.0;
    status_.stage      = "START";
    status_.detail     = "Launching RTX GPU analysis worker...";
    status_.logPath    = logPath_;
    ofLogNotice("ClipJobRunner") << "Started import job for: " << cleaned;
    return true;
#else
    (void)maxMinutes;
    outError = "Background ClipJobRunner is only implemented on Windows";
    return false;
#endif
}

void ClipJobRunner::readProgressFile() {
    if (progressPath_.empty()) return;
    std::string raw;
    if (!sax::readJsonFileBytes(progressPath_, raw)) return;
    ClipJobStatus parsed;
    if (parseProgressJson(raw, parsed)) {
        status_.percent = parsed.percent;
        if (!parsed.stage.empty()) status_.stage = parsed.stage;
        if (!parsed.detail.empty()) status_.detail = parsed.detail;
        if (!parsed.clipId.empty()) status_.clipId = parsed.clipId;
        if (!parsed.error.empty()) status_.error = parsed.error;
        if (parsed.finished) {
            status_.finished  = true;
            status_.succeeded = parsed.succeeded;
        }
    }
}

// Pure exit finalizer shared by poll() and UX-05 unit tests in ModuleTests.cpp.
void finalizeClipJobExit(ClipJobStatus& st, unsigned long exitCode,
                         const std::string& logPath, double elapsedSec) {
    st.active     = false;
    st.finished   = true;
    st.elapsedSec = (std::isfinite(elapsedSec) && elapsedSec > 0.0) ? elapsedSec : 0.0;
    st.etaSec     = -1.0;
    if (!logPath.empty()) {
        st.logPath = logPath;
    }
    if (exitCode == 0u && st.error.empty()) {
        st.succeeded = true;
        st.percent   = 100.f;
        if (st.stage.empty()) st.stage = "DONE";
    } else {
        st.succeeded = false;
        if (st.error.empty()) {
            st.error = "Worker exited with code " + std::to_string(exitCode) + " (see _import_last.log)";
        }
    }
}

ClipJobStatus ClipJobRunner::poll() {
    if (!status_.active) return status_;
    const auto now = std::chrono::steady_clock::now();
    status_.elapsedSec = std::max(0.0, std::chrono::duration<double>(now - startedAt_).count());
    status_.logPath    = logPath_;
    if (std::chrono::duration<double>(now - lastPollTime_).count() < 0.35) {
        status_.etaSec = computeImportEtaSec(status_.elapsedSec, status_.percent);
        return status_;
    }
    lastPollTime_ = now;
    readProgressFile();
    status_.logPath = logPath_;
    status_.etaSec  = computeImportEtaSec(status_.elapsedSec, status_.percent);

#ifdef _WIN32
    if (procHandle_ != nullptr) {
        const DWORD waitRes = ::WaitForSingleObject(static_cast<HANDLE>(procHandle_), 0);
        if (waitRes == WAIT_OBJECT_0 || waitRes == WAIT_FAILED) {
            DWORD exitCode = 1;
            if (waitRes == WAIT_OBJECT_0) {
                ::GetExitCodeProcess(static_cast<HANDLE>(procHandle_), &exitCode);
            }
            closeHandles();
            readProgressFile();
            const double finalElapsed = std::max(0.0, std::chrono::duration<double>(now - startedAt_).count());
            finalizeClipJobExit(status_, static_cast<unsigned long>(exitCode), logPath_, finalElapsed);
        }
    }
#endif
    return status_;
}

// Pure command-line builder exposed for headless UX-04 unit test in ModuleTests.cpp.
std::string buildClipJobWorkerCommandLineForTest(const std::string& scriptPath,
                                                 const std::string& source,
                                                 float maxMinutes,
                                                 const std::string& progressPath) {
#ifdef _WIN32
    fs::path scriptFs;
    fs::path progFs;
    pathutil::makeFsPath(scriptPath, scriptFs);
    pathutil::makeFsPath(progressPath, progFs);
    std::wstring wSource;
    if (startsWithNoCase(source, "http://") || startsWithNoCase(source, "https://")) {
        wSource = utf8ToWide(source);
    } else {
        fs::path srcFs;
        pathutil::makeFsPath(source, srcFs);
        wSource = srcFs.wstring();
    }
    return wideToUtf8(buildAnalyzeWorkerCommandWide(scriptFs.wstring(), wSource, maxMinutes, progFs.wstring()));
#else
    char minBuf[32] = {0};
    std::snprintf(minBuf, sizeof(minBuf), "%.2f",
                  (std::isfinite(maxMinutes) && maxMinutes > 0.f) ? static_cast<double>(maxMinutes) : 0.0);
    return "python -W ignore -u " + scriptPath +
           " --input " + source +
           " --max-minutes " + std::string(minBuf) +
           " --progress-json " + progressPath +
           " --export-stats";
#endif
}

} // namespace bv
