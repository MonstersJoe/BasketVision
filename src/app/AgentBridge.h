#pragma once

// AgentBridge -- Phase 2 lightweight file-IPC bridge between MiniProject.exe
//                and the local Companion Web Stats Panel (127.0.0.1:8765).
//
// Files under bin/data/cache/_agent_bridge/ (atomic temp-file replace):
//   - desktop_state.json   : MiniProject.exe -> Web (live state + 2 Hz heartbeat)
//   - desktop_command.json : Web -> MiniProject.exe (polled at ~10 Hz, deduped)
//   - desktop_ack.json     : MiniProject.exe -> Web (acknowledgement per commandId)
//
// Layering (ARCHITECTURE.md):
//   Layer 2 (app/). Must NOT include src/ui/ or OpenGL headers.
//   Zero third-party libraries; standard C++ + Win32 APIs guarded by #ifdef _WIN32.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>

namespace bv {

// Snapshot of live desktop playback and selection state exported to desktop_state.json.
// Coordinates & units: frameIndex is 0-based, totalFrames >= 0, fps in frames/sec,
// selectedSid is selectionId (-1 if none), activeSegIndex is 0-based (-1 if none).
struct AgentDesktopState {
    std::string clipId;
    std::string videoPath;
    std::string teamA;
    std::string teamB;
    int         frameIndex     = 0;
    int         totalFrames    = 0;
    float       fps            = 0.f;
    bool        playing        = false;
    int         selectedSid    = -1;
    std::string selectedJersey;
    int         activeSegIndex = -1;
    std::string activeSegLabel;
};

// Parsed command received from desktop_command.json.
// Supported actions: "seek", "select_player", "switch_clip", "play_pause".
// Units: frameIndex is 0-based; selectSid is Track::selectionId() (-1 clears selection).
struct AgentCommand {
    std::string commandId;
    std::string action;
    std::string clipId;
    int         frameIndex    = -1;
    bool        hasFrameIndex = false;
    int         selectSid     = -1;
    bool        hasSelectSid  = false;
    bool        pause         = false;
    bool        hasPause      = false;
};

class AgentBridge {
public:
    static constexpr int kDefaultWebPort = 8765;

    AgentBridge();
    ~AgentBridge();

    AgentBridge(const AgentBridge&)            = delete;
    AgentBridge& operator=(const AgentBridge&) = delete;

    // Initialize bridge directory (defaults to ofToDataPath("cache/_agent_bridge", true))
    // and latch stale pre-existing commands so previous sessions do not auto-execute.
    // Returns true if the bridge directory exists or was created cleanly.
    bool init(const std::string& customBridgeDir = std::string());

    // Stop any background companion web launcher thread cleanly (idempotent).
    void shutdown();

    // Publish desktop state to desktop_state.json atomically on meaningful change
    // (clipId, frameIndex, playing, selectedSid, activeSegIndex) or 2 Hz heartbeat.
    // Set force=true to write immediately regardless of throttle.
    // Returns true if desktop_state.json was written on this call.
    bool publishState(const AgentDesktopState& s, bool force = false);

    // Poll desktop_command.json at ~10 Hz (non-blocking, mtime + commandId deduplicated).
    // Set force=true to bypass the 10 Hz poll interval gate.
    // Returns true iff a new, unexecuted command was parsed into outCmd.
    bool pollCommand(AgentCommand& outCmd, bool force = false);

    // Write desktop_ack.json atomically for the given commandId.
    // Returns true on successful atomic replace.
    bool writeAck(const std::string& commandId, bool ok, const std::string& message);

    // Open http://127.0.0.1:<port> in the default browser without blocking the UI thread.
    // If nothing is listening locally on <port>, spawns `python tools/stats_web.py --port <port>`
    // detached from repo root first and opens the URL once listening.
    // Must only be called in live UI mode (skipped in --shot / --selftest).
    bool launchCompanionWeb(int port = kDefaultWebPort);

    // Return the resolved UTF-8 bridge directory path (empty if uninitialized).
    std::string bridgeDir() const;

    // Pure serialization/parsing helpers (no disk I/O; safe for headless unit tests).
    static std::string serializeStateJson(const AgentDesktopState& s, std::uint64_t pid,
                                          std::int64_t updatedAtEpochMs);
    static std::string serializeAckJson(const std::string& commandId, bool ok,
                                        const std::string& message, std::int64_t handledAtEpochMs);
    static bool parseCommandJson(const std::string& rawBytes, AgentCommand& outCmd);

private:
    bool ensureInitialized();

    static bool atomicWriteTextFile(const std::filesystem::path& dstPath, const std::string& content);
    static bool readTextFileShared(const std::filesystem::path& srcPath, std::string& outBytes,
                                   std::size_t maxBytes);
    static bool isLocalPortOpen(int port, int timeoutMs);
    static bool spawnCompanionServer(int port, const std::filesystem::path& bridgeDirPath,
                                     const std::filesystem::path& dataDirPath,
                                     std::string& outError);
    static bool openUrlInBrowser(const std::string& url);

    bool                  initialized_ = false;
    std::filesystem::path bridgeDir_{};
    std::filesystem::path statePath_{};
    std::filesystem::path cmdPath_{};
    std::filesystem::path ackPath_{};

    // Publish change-detection and heartbeat throttling
    bool                                  hasPublished_ = false;
    AgentDesktopState                     lastPublished_{};
    std::chrono::steady_clock::time_point lastPublishTime_{};

    // Command polling cadence and deduplication
    bool                                  hasPolled_ = false;
    std::chrono::steady_clock::time_point lastPollTime_{};
    bool                                  hasLastCmdStat_ = false;
    std::filesystem::file_time_type       lastCmdWriteTime_{};
    std::uintmax_t                        lastCmdFileSize_ = 0;
    int                                   parseRetryCount_ = 0;
    std::string                           lastHandledCommandId_{};

    // Non-blocking companion web launcher worker
    std::atomic<bool> launchInFlight_{false};
    std::atomic<bool> stopLaunch_{false};
    std::thread       launchThread_{};
};

} // namespace bv
