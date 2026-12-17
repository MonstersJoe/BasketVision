#include "app/AgentBridge.h"
#include "app/JsonSaxUtil.h"
#include "core/PathUtil.h"

#include "ofFileUtils.h"
#include "ofLog.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string_view>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <unistd.h>
#endif

namespace bv {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kMaxCommandFileBytes      = 65536u;
constexpr int         kPollIntervalMs           = 100;   // ~10 Hz command polling
constexpr int         kHeartbeatIntervalMs      = 500;   // 2 Hz desktop_state heartbeat
constexpr int         kPlayingFrameIntervalMs   = 200;   // 5 Hz smooth frame updates during playback
constexpr int         kStaleStartupCmdSec       = 15;    // Ignore pre-existing commands older than 15s
constexpr int         kMaxCmdParseRetries       = 3;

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

void appendJsonFloat(std::string& out, float v) {
    if (!std::isfinite(v)) {
        out += "0.0";
        return;
    }
    char buf[48];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), static_cast<double>(v),
                                         std::chars_format::fixed, 3);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<std::size_t>(ptr - buf));
    } else {
        out += "0.0";
    }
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
            if (bsCount > 0) {
                out.append(bsCount, L'\\');
                bsCount = 0;
            }
            out.push_back(c);
        }
    }
    if (bsCount > 0) out.append(bsCount * 2, L'\\');
    out.push_back(L'"');
    return out;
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

// Resolve python.exe strictly from PATH directories (excluding '.' / empty entries)
// so CreateProcessW cannot be hijacked by a rogue python.exe in bin/ or cwd.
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

bool isSafeHttpUrl(const std::string& url) {
    if (url.size() < 8 || url.size() > 2048) return false;
    auto eqNoCasePrefix = [&](const char* pfx, std::size_t len) {
        if (url.size() < len) return false;
        for (std::size_t i = 0; i < len; ++i) {
            char c = url[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != pfx[i]) return false;
        }
        return true;
    };
    if (!eqNoCasePrefix("http://", 7) && !eqNoCasePrefix("https://", 8)) return false;
    for (unsigned char c : url) {
        if (c <= 0x20u || c == 0x7Fu) return false;
    }
    return true;
}
#endif

class CommandSax final : public sax::FastSaxHandler {
public:
    AgentCommand cmd;
    bool         sawRootObject = false;

    bool start_object() override {
        ++objDepth_;
        if (objDepth_ == 1 && arrDepth_ == 0) sawRootObject = true;
        return true;
    }

    bool end_object() override {
        --objDepth_;
        return true;
    }

    bool start_array() override {
        ++arrDepth_;
        return true;
    }

    bool end_array() override {
        --arrDepth_;
        return true;
    }

    bool key(std::string_view val) override {
        if (atRoot()) key_.assign(val.data(), val.size());
        return true;
    }

    bool string_val(std::string_view val) override {
        if (!atRoot()) return true;
        if (key_ == "commandId")   cmd.commandId.assign(val.data(), val.size());
        else if (key_ == "action") cmd.action.assign(val.data(), val.size());
        else if (key_ == "clipId") cmd.clipId.assign(val.data(), val.size());
        return true;
    }

    bool boolean(bool val) override {
        if (!atRoot()) return true;
        if (key_ == "pause") {
            cmd.pause    = val;
            cmd.hasPause = true;
        }
        return true;
    }

    bool number_integer(std::int64_t val) override {
        handleInt(val);
        return true;
    }

    bool number_unsigned(std::uint64_t val) override {
        const std::int64_t clamped = (val > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            ? std::numeric_limits<std::int64_t>::max()
            : static_cast<std::int64_t>(val);
        handleInt(clamped);
        return true;
    }

    bool number_float(double val) override {
        if (!atRoot() || !std::isfinite(val)) return true;
        handleInt(sax::safeDoubleToInt64(std::round(val)));
        return true;
    }

    bool null() override {
        return true;
    }

private:
    bool atRoot() const { return objDepth_ == 1 && arrDepth_ == 0; }

    void handleInt(std::int64_t val) {
        if (!atRoot()) return;
        const int iv = sax::clampToInt(val);
        if (key_ == "frameIndex") {
            cmd.frameIndex    = iv;
            cmd.hasFrameIndex = true;
        } else if (key_ == "selectSid") {
            cmd.selectSid    = iv;
            cmd.hasSelectSid = true;
        }
    }

    int         objDepth_ = 0;
    int         arrDepth_ = 0;
    std::string key_;
};

} // namespace

AgentBridge::AgentBridge() = default;

AgentBridge::~AgentBridge() {
    shutdown();
}

void AgentBridge::shutdown() {
    stopLaunch_.store(true, std::memory_order_release);
    if (launchThread_.joinable()) {
        launchThread_.join();
    }
    launchInFlight_.store(false, std::memory_order_release);
}

bool AgentBridge::init(const std::string& customBridgeDir) {
    const std::string rawDir = customBridgeDir.empty()
        ? ofToDataPath("cache/_agent_bridge", true)
        : customBridgeDir;

    fs::path dirFs;
    if (!pathutil::makeFsPath(rawDir, dirFs)) {
        ofLogWarning("AgentBridge") << "Invalid bridge directory path: " << rawDir;
        initialized_ = false;
        return false;
    }

    std::error_code ec;
    fs::create_directories(dirFs, ec);
    if (ec) {
        ofLogWarning("AgentBridge") << "Failed to create bridge directory " << rawDir
                                    << ": " << ec.message();
        initialized_ = false;
        return false;
    }

    bridgeDir_            = dirFs;
    statePath_            = bridgeDir_ / "desktop_state.json";
    cmdPath_              = bridgeDir_ / "desktop_command.json";
    ackPath_              = bridgeDir_ / "desktop_ack.json";
    initialized_          = true;
    hasPublished_         = false;
    hasPolled_            = false;
    hasLastCmdStat_       = false;
    parseRetryCount_      = 0;
    lastHandledCommandId_.clear();

    // Ignore stale leftover desktop_command.json from earlier sessions (>15s old) while still
    // honoring fresh commands queued right before startup (or written by tests before init()).
    ec.clear();
    if (fs::is_regular_file(cmdPath_, ec) && !ec) {
        const auto mtime = fs::last_write_time(cmdPath_, ec);
        if (!ec) {
            const auto age = fs::file_time_type::clock::now() - mtime;
            if (age > std::chrono::seconds(kStaleStartupCmdSec)) {
                std::error_code szEc;
                const auto fsz = fs::file_size(cmdPath_, szEc);
                lastCmdWriteTime_ = mtime;
                lastCmdFileSize_  = szEc ? 0u : fsz;
                hasLastCmdStat_   = true;
                std::string raw;
                AgentCommand staleCmd;
                if (readTextFileShared(cmdPath_, raw, kMaxCommandFileBytes) &&
                    parseCommandJson(raw, staleCmd)) {
                    lastHandledCommandId_ = staleCmd.commandId;
                }
            }
        }
    }

    return true;
}

bool AgentBridge::ensureInitialized() {
    if (initialized_) return true;
    return init();
}

std::string AgentBridge::bridgeDir() const {
    return initialized_ ? pathutil::pathToUtf8(bridgeDir_) : std::string();
}

std::string AgentBridge::serializeStateJson(const AgentDesktopState& s, std::uint64_t pid,
                                            std::int64_t updatedAtEpochMs) {
    std::string out;
    out.reserve(512);
    out += "{\"schemaVersion\":1";
    out += ",\"pid\":";
    out += std::to_string(pid);
    out += ",\"updatedAtEpochMs\":";
    out += std::to_string(updatedAtEpochMs);
    out += ",\"clipId\":";
    appendJsonString(out, s.clipId);
    out += ",\"videoPath\":";
    appendJsonString(out, s.videoPath);
    out += ",\"teamA\":";
    appendJsonString(out, s.teamA);
    out += ",\"teamB\":";
    appendJsonString(out, s.teamB);
    out += ",\"frameIndex\":";
    out += std::to_string(s.frameIndex);
    out += ",\"totalFrames\":";
    out += std::to_string(s.totalFrames);
    out += ",\"fps\":";
    appendJsonFloat(out, (std::isfinite(s.fps) && s.fps >= 0.f) ? s.fps : 0.f);
    out += ",\"playing\":";
    out += s.playing ? "true" : "false";
    out += ",\"selectedSid\":";
    out += std::to_string(s.selectedSid);
    out += ",\"selectedJersey\":";
    appendJsonString(out, s.selectedJersey);
    out += ",\"activeSegIndex\":";
    out += std::to_string(s.activeSegIndex);
    out += ",\"activeSegLabel\":";
    appendJsonString(out, s.activeSegLabel);
    out += "}\n";
    return out;
}

std::string AgentBridge::serializeAckJson(const std::string& commandId, bool ok,
                                          const std::string& message, std::int64_t handledAtEpochMs) {
    std::string out;
    out.reserve(256);
    out += "{\"schemaVersion\":1";
    out += ",\"commandId\":";
    appendJsonString(out, commandId);
    out += ",\"ok\":";
    out += ok ? "true" : "false";
    out += ",\"message\":";
    appendJsonString(out, message);
    out += ",\"handledAtEpochMs\":";
    out += std::to_string(handledAtEpochMs);
    out += "}\n";
    return out;
}

bool AgentBridge::parseCommandJson(const std::string& rawBytes, AgentCommand& outCmd) {
    outCmd = AgentCommand{};
    if (rawBytes.empty() || rawBytes.size() > kMaxCommandFileBytes) return false;
    CommandSax sax;
    if (!sax::parseJson(rawBytes, sax) || !sax.sawRootObject) return false;
    if (sax.cmd.commandId.empty() || sax.cmd.action.empty()) return false;
    outCmd = std::move(sax.cmd);
    return true;
}

bool AgentBridge::atomicWriteTextFile(const fs::path& dstPath, const std::string& content) {
    std::error_code ec;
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
    // Bounded retry handles brief Windows sharing violations when the web server polls concurrently.
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (::MoveFileExW(tmpW.c_str(), dstW.c_str(), MOVEFILE_REPLACE_EXISTING) != 0) {
            return true;
        }
        const DWORD err = ::GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) {
            break;
        }
        ::Sleep(1);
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

bool AgentBridge::readTextFileShared(const fs::path& srcPath, std::string& outBytes,
                                     std::size_t maxBytes) {
    outBytes.clear();
#ifdef _WIN32
    // FILE_SHARE_DELETE ensures reading never blocks Python's os.replace() on Windows.
    HANDLE h = ::CreateFileW(srcPath.wstring().c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER fileSz{};
    if (!::GetFileSizeEx(h, &fileSz) || fileSz.QuadPart <= 0 ||
        static_cast<std::uint64_t>(fileSz.QuadPart) > maxBytes) {
        ::CloseHandle(h);
        return false;
    }

    const auto want = static_cast<std::size_t>(fileSz.QuadPart);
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
    if (ec || sz == 0 || sz > maxBytes) return false;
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

bool AgentBridge::publishState(const AgentDesktopState& s, bool force) {
    if (!ensureInitialized()) return false;

    const auto now = std::chrono::steady_clock::now();
    const auto elapsedMs = hasPublished_
        ? std::chrono::duration_cast<std::chrono::milliseconds>(now - lastPublishTime_).count()
        : static_cast<long long>(kHeartbeatIntervalMs);

    const bool discreteChanged = !hasPublished_ ||
        s.clipId         != lastPublished_.clipId ||
        s.videoPath      != lastPublished_.videoPath ||
        s.teamA          != lastPublished_.teamA ||
        s.teamB          != lastPublished_.teamB ||
        s.totalFrames    != lastPublished_.totalFrames ||
        s.playing        != lastPublished_.playing ||
        s.selectedSid    != lastPublished_.selectedSid ||
        s.selectedJersey != lastPublished_.selectedJersey ||
        s.activeSegIndex != lastPublished_.activeSegIndex ||
        s.activeSegLabel != lastPublished_.activeSegLabel;

    const bool frameChanged = !hasPublished_ || (s.frameIndex != lastPublished_.frameIndex);
    const bool largeJump    = hasPublished_ && (std::abs(s.frameIndex - lastPublished_.frameIndex) > 3);
    const bool immediateFrameChange = frameChanged && (!s.playing || largeJump);
    const bool smoothFrameTick      = frameChanged && s.playing && (elapsedMs >= kPlayingFrameIntervalMs);
    const bool heartbeatDue         = (elapsedMs >= kHeartbeatIntervalMs);

    if (!force && !discreteChanged && !immediateFrameChange && !smoothFrameTick && !heartbeatDue) {
        return false;
    }

    const std::string payload = serializeStateJson(s, currentProcessId(), nowEpochMs());
    if (!atomicWriteTextFile(statePath_, payload)) {
        return false;
    }

    hasPublished_    = true;
    lastPublished_   = s;
    lastPublishTime_ = now;
    return true;
}

bool AgentBridge::pollCommand(AgentCommand& outCmd, bool force) {
    outCmd = AgentCommand{};
    if (!ensureInitialized()) return false;

    const auto now = std::chrono::steady_clock::now();
    if (!force && hasPolled_) {
        const auto elapsedMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - lastPollTime_).count();
        if (elapsedMs < kPollIntervalMs) return false;
    }
    hasPolled_    = true;
    lastPollTime_ = now;

    std::error_code ec;
    if (!fs::is_regular_file(cmdPath_, ec) || ec) {
        return false;
    }
    const auto mtime = fs::last_write_time(cmdPath_, ec);
    if (ec) return false;
    const auto fsize = fs::file_size(cmdPath_, ec);
    if (ec || fsize == 0u || fsize > kMaxCommandFileBytes) return false;

    const bool withinCoarseTick =
        hasLastCmdStat_ && (fs::file_time_type::clock::now() - mtime < std::chrono::milliseconds(150));
    if (!force && hasLastCmdStat_ && !withinCoarseTick &&
        mtime == lastCmdWriteTime_ && fsize == lastCmdFileSize_) {
        return false;
    }

    std::string raw;
    if (!readTextFileShared(cmdPath_, raw, kMaxCommandFileBytes)) {
        // Transient sharing/read race: leave mtime unlatched so the next 10 Hz poll retries.
        return false;
    }

    AgentCommand parsed;
    if (!parseCommandJson(raw, parsed)) {
        // Retry briefly in case a writer is replacing the file, then latch to avoid infinite retries.
        ++parseRetryCount_;
        if (parseRetryCount_ >= kMaxCmdParseRetries) {
            lastCmdWriteTime_ = mtime;
            lastCmdFileSize_  = fsize;
            hasLastCmdStat_   = true;
            parseRetryCount_  = 0;
        }
        return false;
    }

    parseRetryCount_  = 0;
    lastCmdWriteTime_ = mtime;
    lastCmdFileSize_  = fsize;
    hasLastCmdStat_   = true;

    if (parsed.commandId == lastHandledCommandId_) {
        return false;
    }
    lastHandledCommandId_ = parsed.commandId;
    outCmd                = std::move(parsed);
    return true;
}

bool AgentBridge::writeAck(const std::string& commandId, bool ok, const std::string& message) {
    if (!ensureInitialized()) return false;
    const std::string payload = serializeAckJson(commandId, ok, message, nowEpochMs());
    return atomicWriteTextFile(ackPath_, payload);
}

bool AgentBridge::isLocalPortOpen(int port, int timeoutMs) {
    if (port < 1 || port > 65535) return false;
#ifdef _WIN32
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;

    bool isOpen = false;
    SOCKET sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock != INVALID_SOCKET) {
        u_long nonBlocking = 1;
        ::ioctlsocket(sock, FIONBIO, &nonBlocking);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = ::htons(static_cast<u_short>(port));
        if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1) {
            const int rc = ::connect(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
            if (rc == 0) {
                isOpen = true;
            } else if (::WSAGetLastError() == WSAEWOULDBLOCK) {
                fd_set wfds;
                fd_set efds;
                FD_ZERO(&wfds);
                FD_ZERO(&efds);
                FD_SET(sock, &wfds);
                FD_SET(sock, &efds);

                timeval tv{};
                const int clampedMs = std::max(10, timeoutMs);
                tv.tv_sec  = clampedMs / 1000;
                tv.tv_usec = (clampedMs % 1000) * 1000;
                const int sel = ::select(0, nullptr, &wfds, &efds, &tv);
                if (sel > 0 && FD_ISSET(sock, &wfds)) {
                    int soErr = 0;
                    int soLen = static_cast<int>(sizeof(soErr));
                    if (::getsockopt(sock, SOL_SOCKET, SO_ERROR,
                                     reinterpret_cast<char*>(&soErr), &soLen) == 0 &&
                        soErr == 0) {
                        isOpen = true;
                    }
                }
            }
        }
        ::closesocket(sock);
    }
    ::WSACleanup();
    return isOpen;
#else
    (void)timeoutMs;
    return false;
#endif
}

bool AgentBridge::spawnCompanionServer(int port, const fs::path& bridgeDirPath,
                                       const fs::path& dataDirPath, std::string& outError) {
    outError.clear();
    if (port < 1024 || port > 65535) {
        outError = "Port out of safe range (1024..65535)";
        return false;
    }

    // Locate repoRoot/tools/stats_web.py relative to pre-resolved bin/data first, then CWD fallback.
    std::error_code ec;
    fs::path projectRoot;
    fs::path scriptFs;
    if (!dataDirPath.empty()) {
        // ofToDataPath("", true) ends with a trailing separator (".../bin/data/"), so strip empty
        // trailing filenames before stepping up two levels ("data" -> "bin" -> repo root).
        fs::path normData = dataDirPath.lexically_normal();
        while (!normData.empty() && !normData.has_filename()) {
            const fs::path p = normData.parent_path();
            if (p == normData) break;
            normData = p;
        }
        const fs::path candRoot   = normData.parent_path().parent_path();
        const fs::path candScript = candRoot / "tools" / "stats_web.py";
        if (fs::is_regular_file(candScript, ec) && !ec) {
            projectRoot = candRoot;
            scriptFs    = candScript;
        }
    }
    if (scriptFs.empty()) {
        ec.clear();
        const fs::path cwd        = fs::current_path(ec);
        const fs::path candScript = cwd / "tools" / "stats_web.py";
        if (!ec && fs::is_regular_file(candScript, ec) && !ec) {
            projectRoot = cwd;
            scriptFs    = candScript;
        } else {
            ec.clear();
            const fs::path parentRoot = cwd.parent_path();
            const fs::path upScript   = parentRoot / "tools" / "stats_web.py";
            if (fs::is_regular_file(upScript, ec) && !ec) {
                projectRoot = parentRoot;
                scriptFs    = upScript;
            }
        }
    }
    if (scriptFs.empty()) {
        outError = "Companion web script missing: tools/stats_web.py";
        return false;
    }

#ifdef _WIN32
    fs::create_directories(bridgeDirPath, ec);
    const fs::path logFs = bridgeDirPath / "companion_web.log";

    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE hLog = ::CreateFileW(logFs.wstring().c_str(), GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE hNul = ::CreateFileW(L"NUL", GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    const std::wstring pythonExe = resolvePythonExeFromPathW();
    if (pythonExe.empty()) {
        if (hLog != INVALID_HANDLE_VALUE) ::CloseHandle(hLog);
        if (hNul != INVALID_HANDLE_VALUE) ::CloseHandle(hNul);
        outError = "python.exe not found on PATH";
        return false;
    }

    // Build argument string strictly from validated integer port + resolved local script path (no shell).
    std::wstring cmd = L"python -W ignore -u " + quoteWinArg(scriptFs.wstring()) +
                       L" --port " + std::to_wstring(port);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    BOOL inheritHandles = FALSE;
    if (hLog != INVALID_HANDLE_VALUE && hNul != INVALID_HANDLE_VALUE) {
        si.dwFlags     = STARTF_USESTDHANDLES;
        si.hStdOutput  = hLog;
        si.hStdError   = hLog;
        si.hStdInput   = hNul;
        inheritHandles = TRUE;
    }

    PROCESS_INFORMATION pi{};
    const DWORD flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP;
    const BOOL ok = ::CreateProcessW(pythonExe.c_str(), cmd.data(), nullptr, nullptr, inheritHandles,
                                     flags, nullptr, projectRoot.wstring().c_str(), &si, &pi);
    if (hLog != INVALID_HANDLE_VALUE) ::CloseHandle(hLog);
    if (hNul != INVALID_HANDLE_VALUE) ::CloseHandle(hNul);

    if (!ok) {
        outError = "CreateProcessW failed (Win32 error " + std::to_string(::GetLastError()) + ")";
        return false;
    }
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);
    return true;
#else
    (void)bridgeDirPath;
    outError = "Companion server auto-spawn is only implemented on Windows";
    return false;
#endif
}

bool AgentBridge::openUrlInBrowser(const std::string& url) {
#ifdef _WIN32
    if (!isSafeHttpUrl(url)) return false;
    const std::wstring wUrl = utf8ToWide(url);
    if (wUrl.empty()) return false;
    // Load shell32.dll dynamically from System32 so headless CLI/test runs never pull SHELL32 into static imports.
    HMODULE mod = ::LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return false;
    using ShellExecuteWFn = HINSTANCE(WINAPI*)(HWND, LPCWSTR, LPCWSTR, LPCWSTR, LPCWSTR, INT);
    auto fn = reinterpret_cast<ShellExecuteWFn>(::GetProcAddress(mod, "ShellExecuteW"));
    bool ok = false;
    if (fn) {
        const HINSTANCE rc = fn(nullptr, L"open", wUrl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        ok = (reinterpret_cast<std::intptr_t>(rc) > 32);
    }
    ::FreeLibrary(mod);
    return ok;
#else
    (void)url;
    return false;
#endif
}

bool AgentBridge::launchCompanionWeb(int port) {
    if (port < 1024 || port > 65535) return false;
    if (!ensureInitialized()) return false;
    if (launchInFlight_.exchange(true, std::memory_order_acq_rel)) {
        return true; // Launch already in progress; do not double-spawn
    }

    if (launchThread_.joinable()) {
        launchThread_.join();
    }
    stopLaunch_.store(false, std::memory_order_release);

    const fs::path dirCopy = bridgeDir_;
    fs::path dataDirCopy;
    pathutil::makeFsPath(ofToDataPath("", true), dataDirCopy);
    launchThread_ = std::thread([this, port, dirCopy, dataDirCopy]() {
        struct FlightReset {
            std::atomic<bool>& flag;
            ~FlightReset() { flag.store(false, std::memory_order_release); }
        } reset{launchInFlight_};

        const std::string url = "http://127.0.0.1:" + std::to_string(port);
        bool ready = isLocalPortOpen(port, 150);
        if (!ready && !stopLaunch_.load(std::memory_order_acquire)) {
            std::string err;
            if (spawnCompanionServer(port, dirCopy, dataDirCopy, err)) {
                ofLogNotice("AgentBridge") << "Spawned companion web server on port " << port;
                for (int i = 0; i < 40 && !stopLaunch_.load(std::memory_order_acquire); ++i) {
                    if (isLocalPortOpen(port, 80)) {
                        ready = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            } else {
                ofLogWarning("AgentBridge") << "Companion web auto-launch failed: " << err;
            }
        }
        if (!stopLaunch_.load(std::memory_order_acquire)) {
            if (!ready) {
                ofLogWarning("AgentBridge") << "Companion web server not listening on " << url
                                            << "; skipping browser open";
            } else if (!openUrlInBrowser(url)) {
                ofLogWarning("AgentBridge") << "Failed to open browser for " << url;
            }
        }
    });
    return true;
}

} // namespace bv
