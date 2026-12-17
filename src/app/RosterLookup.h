#pragma once

// RosterLookup -- Layer 2 NBA roster and player display-name resolver.
//
// Resolution priority (matches tools/stats_engine.py _RosterResolver):
//   1. Date-matched (+/- 1 day) explicit names in <cacheRoot>/_rosters_cache/*.json
//   2. Custom overrides in <cacheRoot>/rosters_custom.json or
//      <cacheRoot>/../rosters_custom.json
//   3. Non-dated explicit names in <cacheRoot>/_rosters_cache/*.json
//   4. Era-aware built-in NBA roster fallback (pre/post 2025-02-07 deadline)
//
// Invariants:
//   - Layer 2 (app/): no src/ui/ or OpenGL dependencies, zero third-party libs.
//   - All returned names and badges are strictly printable ASCII (0x20..0x7E)
//     with European NBA diacritics transliterated cleanly so bitmap/TTF fonts
//     never render missing-glyph boxes.

#include "core/Types.h"

#include <string>
#include <string_view>
#include <unordered_map>

namespace bv {

class RosterLookup {
public:
    // Load Team A and Team B player names for the given cacheRoot and optional
    // ISO gameDate ("YYYY-MM-DD", or string containing an ISO date).
    // Handles team code aliases (WAS/WSH, PHX/PHO, BKN/BRK, CHA/CHO, GSW/GS,
    // NOP/NO, NYK/NY, SAS/SA, UTA/UTAH). Missing directories or corrupt JSON
    // files are ignored safely.
    // Returns true if at least one player name is available for Team A or B.
    bool load(const std::string& cacheRoot,
              const std::string& teamACode,
              const std::string& teamBCode,
              const std::string& gameDate = "");

    // Reset all loaded team codes and player name tables.
    void clear();

    // Return pure-ASCII sanitized full name for (team, jersey), or "" if unknown.
    // Preserves "00" distinct from "0"; ignores leading '#' and whitespace.
    std::string fullName(Team team, const std::string& jersey) const;

    // Return pure-ASCII compact name for (team, jersey), or "" if unknown.
    // Examples: "Daniel Gafford" -> "D. Gafford",
    //           "Jaren Jackson Jr." -> "J. Jackson Jr.",
    //           "Dereck Lively II" -> "D. Lively II".
    std::string shortName(Team team, const std::string& jersey) const;

    // Format badge string: e.g. "DAL #21 D. Gafford", or "DAL #21" when unknown.
    std::string formatBadge(const std::string& teamCode,
                            const std::string& jersey,
                            Team team) const;

    // Build jersey -> shortName lookup table for passing into Layer 3 UI.
    std::unordered_map<std::string, std::string> buildNameMap(Team team) const;

    // Normalize broadcast/external NBA team code aliases to canonical 3-letter code.
    static std::string normalizeTeamCode(const std::string& rawCode);

    // Canonicalize a jersey string (" #07 " -> "7", "#00" -> "00", "0" -> "0").
    static std::string canonicalizeJersey(const std::string& rawJersey);

    // Transliterate UTF-8 accented Latin characters to printable ASCII and strip
    // control / unsupported non-ASCII bytes.
    static std::string sanitizeAsciiName(std::string_view utf8Name);

    // Format an arbitrary UTF-8 player name into compact pure-ASCII short form.
    static std::string formatShortName(std::string_view fullNameUtf8);

private:
    const std::unordered_map<std::string, std::string>* mapFor(Team team) const;

    std::string                                  teamACode_;
    std::string                                  teamBCode_;
    std::unordered_map<std::string, std::string> namesA_;
    std::unordered_map<std::string, std::string> namesB_;
};

} // namespace bv
