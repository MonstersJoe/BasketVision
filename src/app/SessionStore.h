#pragma once

// SessionStore -- Layer 2 atomic JSON persistence for user preferences and
//                 per-clip tactical annotations (bookmarks + chalkboard).
//
// Files managed:
//   - <cacheRoot>/_user_prefs.json            (global desktop UI preferences)
//   - <cacheRoot>/<clipId>/annotations.json   (per-clip bookmarks & strokes)
//
// Invariants:
//   - Layer 2 (app/): no src/ui/ or OpenGL dependencies, zero third-party libs.
//   - Writes are atomic via sibling <dst>.<pid>.<seq>.tmp + Win32 MoveFileExW
//     (MOVEFILE_REPLACE_EXISTING) with bounded 5x10ms sharing-violation retry
//     and deterministic .tmp cleanup on failure.
//   - All clipId arguments are strictly validated to block path traversal.
//   - Non-finite floats (NaN/Inf) are sanitized to finite values before JSON
//     emission; corrupt/truncated JSON fails cleanly without throwing.

#include "core/FloorTunerParams.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bv {

// Layer 2 POD mirror of Chalkboard stroke (coordinates in court metres).
struct SavedStroke {
    std::string tool          = "RunArrow"; // "RunArrow" | "PassArrow" | "ScreenBar" | "ZoneCircle"
    float       startX        = 0.f;        // Court metres
    float       startY        = 0.f;        // Court metres
    float       endX          = 0.f;        // Court metres
    float       endY          = 0.f;        // Court metres
    int         startFrame    = 0;          // Inclusive visibility start frame
    int         endFrame      = 0;          // Inclusive visibility end frame
    std::string colorTeam     = "UNK";      // "A" | "B" | "UNK"
    int         anchorStartId = -1;         // Optional Track::selectionId() bound to stroke start (< 0 = unanchored)
    int         anchorEndId   = -1;         // Optional Track::selectionId() bound to stroke end (< 0 = unanchored)
};

// User-created frame bookmark for quick jump & companion web evidence cards.
struct FrameBookmark {
    int         frameIndex = 0;
    double      timeSec    = 0.0;
    std::string label;
};

// Per-clip annotation payload stored at <cacheRoot>/<clipId>/annotations.json.
// JSON schema (schemaVersion = 1):
//   {schemaVersion, clipId, updatedAtEpochMs,
//    bookmarks: [{frameIndex, timeSec, label}],
//    strokes: [{tool, startX, startY, endX, endY, startFrame, endFrame, colorTeam,
//               anchorStartId?, anchorEndId?}]}
// anchorStartId and anchorEndId are optional for legacy v1 files (< 0 = unanchored, default -1).
struct ClipAnnotations {
    std::string                clipId;
    std::vector<FrameBookmark> bookmarks;
    std::vector<SavedStroke>   strokes;
    int                        schemaVersion    = 1;
    std::int64_t               updatedAtEpochMs = 0;
};

// Persistent global UI preferences stored at <cacheRoot>/_user_prefs.json.
struct UserPrefs {
    int         schemaVersion = 1;
    std::string lastClipId;
    int         lastFrame     = 0;
    float       playbackRate  = 1.0f;
    bool        showMatchups  = false;
    bool        showAreaHull  = false;
    bool        showCamFov    = false;
    bool        showOverlay   = true;
    bool        showLabels    = true;
    bool             skipCutaways  = true;
    bool             loopEnabled   = false;
    FloorTunerParams tuner{};
};

class SessionStore {
public:
    // Validate clipId to prevent path traversal (matches tools/stats_engine.py):
    // 1..128 chars, leading [A-Za-z0-9], body [A-Za-z0-9._-], no "..".
    static bool isValidClipId(std::string_view clipId);

    // Load global user preferences from <cacheRoot>/_user_prefs.json.
    // Returns false if missing, unreadable, or corrupt JSON (leaving `out` unchanged).
    static bool loadUserPrefs(const std::string& cacheRoot, UserPrefs& out);

    // Atomically save global user preferences to <cacheRoot>/_user_prefs.json.
    static bool saveUserPrefs(const std::string& cacheRoot, const UserPrefs& prefs);

    // Load per-clip bookmarks and strokes from <cacheRoot>/<clipId>/annotations.json.
    // Rejects invalid/traversal clipId. Leaves `out` unchanged on failure.
    static bool loadAnnotations(const std::string& cacheRoot,
                                const std::string& clipId,
                                ClipAnnotations& out);

    // Atomically save per-clip bookmarks and strokes to <cacheRoot>/<clipId>/annotations.json.
    // Rejects invalid/traversal clipId without creating directories or files.
    static bool saveAnnotations(const std::string& cacheRoot,
                                const std::string& clipId,
                                const ClipAnnotations& annotations);

    // Pure serialization & parsing helpers (exposed for unit tests).
    static std::string serializeUserPrefsJson(const UserPrefs& prefs,
                                              std::int64_t updatedAtEpochMs = 0);
    static bool        parseUserPrefsJson(std::string_view rawBytes, UserPrefs& out);

    static std::string serializeAnnotationsJson(const ClipAnnotations& annotations,
                                                std::int64_t updatedAtEpochMs = 0);
    static bool        parseAnnotationsJson(std::string_view rawBytes, ClipAnnotations& out);
};

} // namespace bv
