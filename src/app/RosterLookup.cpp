#include "app/RosterLookup.h"
#include "app/JsonSaxUtil.h"
#include "core/PathUtil.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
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

constexpr std::size_t kMaxRosterFileBytes = 2u * 1024u * 1024u;
constexpr const char* kTradeDeadline2025PostStart = "2025-02-07";

inline bool isAsciiAlpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool isAsciiDigit(char c) {
    return c >= '0' && c <= '9';
}

inline char toUpperChar(char c) {
    return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
}

std::string trimAscii(std::string_view sv) {
    std::size_t b = 0;
    std::size_t e = sv.size();
    while (b < e && static_cast<unsigned char>(sv[b]) <= 0x20u) ++b;
    while (e > b && static_cast<unsigned char>(sv[e - 1]) <= 0x20u) --e;
    return std::string(sv.substr(b, e - b));
}

std::string toUpperAscii(std::string_view sv) {
    std::string out(sv.data(), sv.size());
    for (char& c : out) c = toUpperChar(c);
    return out;
}

bool isUnknownTeamCode(const std::string& norm) {
    static constexpr std::array<const char*, 10> kUnknown = {
        "", "HOME", "AWAY", "TEAMA", "TEAMB", "UNK", "UNKNOWN", "TBD", "A", "B"
    };
    for (const char* u : kUnknown) {
        if (norm == u) return true;
    }
    return false;
}

bool decodeUtf8Codepoint(const char*& p, const char* end, std::uint32_t& outCp) {
    const auto b0 = static_cast<unsigned char>(*p);
    if (b0 < 0x80u) {
        outCp = b0;
        ++p;
        return true;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (end - p < 2) { ++p; return false; }
        const auto b1 = static_cast<unsigned char>(p[1]);
        if ((b1 & 0xC0u) != 0x80u) { ++p; return false; }
        outCp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
        p += 2;
        return true;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (end - p < 3) { ++p; return false; }
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) { ++p; return false; }
        if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) { ++p; return false; }
        outCp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
        p += 3;
        return true;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (end - p < 4) { ++p; return false; }
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        const auto b3 = static_cast<unsigned char>(p[3]);
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            ++p;
            return false;
        }
        if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) { ++p; return false; }
        outCp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
        p += 4;
        return true;
    }
    ++p;
    return false;
}

const char* transliterateCodepoint(std::uint32_t cp) {
    // Latin-1 Supplement + Latin Extended-A/B NBA player diacritics and punctuation.
    switch (cp) {
        case 0x00A0u: return " ";
        case 0x00C0u: case 0x00C1u: case 0x00C2u: case 0x00C3u:
        case 0x00C4u: case 0x00C5u: case 0x0100u: case 0x0102u: case 0x0104u: return "A";
        case 0x00E0u: case 0x00E1u: case 0x00E2u: case 0x00E3u:
        case 0x00E4u: case 0x00E5u: case 0x0101u: case 0x0103u: case 0x0105u: return "a";
        case 0x00C6u: return "AE";
        case 0x00E6u: return "ae";
        case 0x00C7u: case 0x0106u: case 0x0108u: case 0x010Au: case 0x010Cu: return "C";
        case 0x00E7u: case 0x0107u: case 0x0109u: case 0x010Bu: case 0x010Du: return "c";
        case 0x00D0u: case 0x010Eu: case 0x0110u: return "D";
        case 0x00F0u: case 0x010Fu: case 0x0111u: return "d";
        case 0x00C8u: case 0x00C9u: case 0x00CAu: case 0x00CBu:
        case 0x0112u: case 0x0114u: case 0x0116u: case 0x0118u: case 0x011Au: return "E";
        case 0x00E8u: case 0x00E9u: case 0x00EAu: case 0x00EBu:
        case 0x0113u: case 0x0115u: case 0x0117u: case 0x0119u: case 0x011Bu: return "e";
        case 0x011Cu: case 0x011Eu: case 0x0120u: case 0x0122u: return "G";
        case 0x011Du: case 0x011Fu: case 0x0121u: case 0x0123u: return "g";
        case 0x0124u: case 0x0126u: return "H";
        case 0x0125u: case 0x0127u: return "h";
        case 0x00CCu: case 0x00CDu: case 0x00CEu: case 0x00CFu:
        case 0x0128u: case 0x012Au: case 0x012Cu: case 0x012Eu: case 0x0130u: return "I";
        case 0x00ECu: case 0x00EDu: case 0x00EEu: case 0x00EFu:
        case 0x0129u: case 0x012Bu: case 0x012Du: case 0x012Fu: case 0x0131u: return "i";
        case 0x0132u: return "IJ";
        case 0x0133u: return "ij";
        case 0x0134u: return "J";
        case 0x0135u: return "j";
        case 0x0136u: return "K";
        case 0x0137u: return "k";
        case 0x0139u: case 0x013Bu: case 0x013Du: case 0x013Fu: case 0x0141u: return "L";
        case 0x013Au: case 0x013Cu: case 0x013Eu: case 0x0140u: case 0x0142u: return "l";
        case 0x00D1u: case 0x0143u: case 0x0145u: case 0x0147u: return "N";
        case 0x00F1u: case 0x0144u: case 0x0146u: case 0x0148u: return "n";
        case 0x00D2u: case 0x00D3u: case 0x00D4u: case 0x00D5u:
        case 0x00D6u: case 0x00D8u: case 0x014Cu: case 0x014Eu: case 0x0150u: return "O";
        case 0x00F2u: case 0x00F3u: case 0x00F4u: case 0x00F5u:
        case 0x00F6u: case 0x00F8u: case 0x014Du: case 0x014Fu: case 0x0151u: return "o";
        case 0x0152u: return "OE";
        case 0x0153u: return "oe";
        case 0x0154u: case 0x0156u: case 0x0158u: return "R";
        case 0x0155u: case 0x0157u: case 0x0159u: return "r";
        case 0x015Au: case 0x015Cu: case 0x015Eu: case 0x0160u: case 0x0218u: return "S";
        case 0x015Bu: case 0x015Du: case 0x015Fu: case 0x0161u: case 0x0219u: return "s";
        case 0x00DFu: return "ss";
        case 0x0162u: case 0x0164u: case 0x0166u: case 0x021Au: return "T";
        case 0x0163u: case 0x0165u: case 0x0167u: case 0x021Bu: return "t";
        case 0x00D9u: case 0x00DAu: case 0x00DBu: case 0x00DCu:
        case 0x0168u: case 0x016Au: case 0x016Cu: case 0x016Eu: case 0x0170u: case 0x0172u: return "U";
        case 0x00F9u: case 0x00FAu: case 0x00FBu: case 0x00FCu:
        case 0x0169u: case 0x016Bu: case 0x016Du: case 0x016Fu: case 0x0171u: case 0x0173u: return "u";
        case 0x0174u: return "W";
        case 0x0175u: return "w";
        case 0x00DDu: case 0x0176u: case 0x0178u: return "Y";
        case 0x00FDu: case 0x00FFu: case 0x0177u: return "y";
        case 0x0179u: case 0x017Bu: case 0x017Du: return "Z";
        case 0x017Au: case 0x017Cu: case 0x017Eu: return "z";
        case 0x2018u: case 0x2019u: case 0x02BCu: return "'";
        case 0x2010u: case 0x2011u: case 0x2013u: case 0x2014u: return "-";
        default: return nullptr;
    }
}

std::string extractIsoDate(std::string_view raw) {
    if (raw.size() < 10u) return {};
    for (std::size_t i = 0; i + 10u <= raw.size(); ++i) {
        if (isAsciiDigit(raw[i]) && isAsciiDigit(raw[i + 1]) && isAsciiDigit(raw[i + 2]) &&
            isAsciiDigit(raw[i + 3]) && raw[i + 4] == '-' && isAsciiDigit(raw[i + 5]) &&
            isAsciiDigit(raw[i + 6]) && raw[i + 7] == '-' && isAsciiDigit(raw[i + 8]) &&
            isAsciiDigit(raw[i + 9])) {
            const int m = (raw[i + 5] - '0') * 10 + (raw[i + 6] - '0');
            const int d = (raw[i + 8] - '0') * 10 + (raw[i + 9] - '0');
            if (m >= 1 && m <= 12 && d >= 1 && d <= 31) {
                return std::string(raw.substr(i, 10u));
            }
        }
    }
    return {};
}

// Howard Hinnant civil-date calendar arithmetic (UTC-free, deterministic).
std::int64_t daysFromCivil(int y, unsigned m, unsigned d) {
    y -= (m <= 2u) ? 1 : 0;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const int mAdj = static_cast<int>(m) + (m > 2u ? -3 : 9);
    const unsigned doy = static_cast<unsigned>((153 * mAdj + 2) / 5) + d - 1u;
    const unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return static_cast<std::int64_t>(era) * 146097 + static_cast<std::int64_t>(doe) - 719468;
}

std::string civilFromDays(std::int64_t z) {
    z += 719468;
    const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    const unsigned mp  = (5u * doy + 2u) / 153u;
    const unsigned d   = doy - (153u * mp + 2u) / 5u + 1u;
    const unsigned m   = static_cast<unsigned>(static_cast<int>(mp) + (mp < 10u ? 3 : -9));
    y += (m <= 2u) ? 1 : 0;
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02u-%02u", y, m, d);
    return std::string(buf);
}

std::string addDaysIsoDate(const std::string& iso, int deltaDays) {
    if (iso.size() != 10u) return {};
    const int y = (iso[0] - '0') * 1000 + (iso[1] - '0') * 100 + (iso[2] - '0') * 10 + (iso[3] - '0');
    const unsigned m = static_cast<unsigned>((iso[5] - '0') * 10 + (iso[6] - '0'));
    const unsigned d = static_cast<unsigned>((iso[8] - '0') * 10 + (iso[9] - '0'));
    if (m < 1u || m > 12u || d < 1u || d > 31u) return {};
    return civilFromDays(daysFromCivil(y, m, d) + static_cast<std::int64_t>(deltaDays));
}

bool readFileSharedBounded(const fs::path& srcPath, std::string& outBytes, std::size_t maxBytes) {
    outBytes.clear();
#ifdef _WIN32
    HANDLE h = ::CreateFileW(srcPath.wstring().c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    if (!::GetFileSizeEx(h, &sz) || sz.QuadPart <= 0 ||
        static_cast<std::uint64_t>(sz.QuadPart) > maxBytes) {
        ::CloseHandle(h);
        return false;
    }
    const auto want = static_cast<std::size_t>(sz.QuadPart);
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
    if (ec || sz == 0u || sz > maxBytes) return false;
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

bool isNameMapKey(std::string_view k) {
    return k == "names" || k == "player_names" || k == "playerNames" || k == "roster_names";
}

bool isPlayerContainerKey(std::string_view k) {
    return k == "players" || k == "roster" || k == "athletes";
}

bool isJerseyFieldKey(std::string_view k) {
    return k == "jersey" || k == "number";
}

bool isPlayerNameFieldKey(std::string_view k) {
    return k == "name" || k == "fullName" || k == "displayName" || k == "playerName";
}

// Parse one _rosters_cache/*.json file.
class RosterFileSax final : public sax::FastSaxHandler {
public:
    std::string                                  teamCode;
    std::string                                  dateStr;
    std::unordered_map<std::string, std::string> names;

    bool start_object() override {
        if (stack_.size() == 1u && stack_.back().isObj &&
            (isNameMapKey(stack_.back().key) || isPlayerContainerKey(stack_.back().key))) {
            inNameMapObj_ = true;
        } else if (stack_.size() == 2u && !stack_.back().isObj && inPlayersArr_) {
            inPlayerItem_ = true;
            curJersey_.clear();
            curName_.clear();
        }
        stack_.push_back({true, {}});
        return true;
    }

    bool end_object() override {
        if (stack_.empty()) return false;
        if (inPlayerItem_ && stack_.size() == 3u) {
            const std::string j = RosterLookup::canonicalizeJersey(curJersey_);
            const std::string n = RosterLookup::sanitizeAsciiName(curName_);
            if (!j.empty() && !n.empty()) names[j] = n;
            inPlayerItem_ = false;
        } else if (inNameMapObj_ && stack_.size() == 2u) {
            inNameMapObj_ = false;
        }
        stack_.pop_back();
        return true;
    }

    bool start_array() override {
        if (stack_.size() == 1u && stack_.back().isObj && isPlayerContainerKey(stack_.back().key)) {
            inPlayersArr_ = true;
        }
        stack_.push_back({false, {}});
        return true;
    }

    bool end_array() override {
        if (stack_.empty()) return false;
        if (inPlayersArr_ && stack_.size() == 2u) inPlayersArr_ = false;
        stack_.pop_back();
        return true;
    }

    bool key(std::string_view val) override {
        if (!stack_.empty() && stack_.back().isObj) {
            stack_.back().key.assign(val.data(), val.size());
        }
        return true;
    }

    bool string_val(std::string_view val) override {
        if (stack_.empty() || !stack_.back().isObj) return true;
        const std::string& k = stack_.back().key;
        if (stack_.size() == 1u) {
            if (k == "team" || k == "teamCode") teamCode.assign(val.data(), val.size());
            else if (k == "date") dateStr.assign(val.data(), val.size());
        } else if (inNameMapObj_ && stack_.size() == 2u) {
            const std::string j = RosterLookup::canonicalizeJersey(k);
            const std::string n = RosterLookup::sanitizeAsciiName(val);
            if (!j.empty() && !n.empty()) names[j] = n;
        } else if (inPlayerItem_ && stack_.size() == 3u) {
            if (isJerseyFieldKey(k)) curJersey_.assign(val.data(), val.size());
            else if (isPlayerNameFieldKey(k) && curName_.empty()) curName_.assign(val.data(), val.size());
        }
        return true;
    }

    bool number_integer(std::int64_t val) override {
        if (inPlayerItem_ && stack_.size() == 3u && val >= 0 && isJerseyFieldKey(stack_.back().key)) {
            curJersey_ = std::to_string(val);
        }
        return true;
    }

    bool number_unsigned(std::uint64_t val) override {
        if (inPlayerItem_ && stack_.size() == 3u && isJerseyFieldKey(stack_.back().key)) {
            curJersey_ = std::to_string(val);
        }
        return true;
    }

private:
    struct Frame { bool isObj = false; std::string key; };
    std::vector<Frame> stack_;
    bool               inNameMapObj_ = false;
    bool               inPlayersArr_ = false;
    bool               inPlayerItem_ = false;
    std::string        curJersey_;
    std::string        curName_;
};

// Parse rosters_custom.json: { "<TEAM>": { "21": "Name" } | { "names": {...} } | { "players": [...] } }
class CustomRostersSax final : public sax::FastSaxHandler {
public:
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> byTeam;

    bool start_object() override {
        if (stack_.size() == 1u && stack_.back().isObj) {
            curTeam_ = RosterLookup::normalizeTeamCode(stack_.back().key);
            directNames_.clear();
            nestedNames_.clear();
            inTeamObj_ = !curTeam_.empty() && !isUnknownTeamCode(curTeam_);
        } else if (inTeamObj_ && stack_.size() == 2u && stack_.back().isObj &&
                   (isNameMapKey(stack_.back().key) || isPlayerContainerKey(stack_.back().key))) {
            inNameMapObj_ = true;
        } else if (inTeamObj_ && inPlayersArr_ && stack_.size() == 3u && !stack_.back().isObj) {
            inPlayerItem_ = true;
            curJersey_.clear();
            curName_.clear();
        }
        stack_.push_back({true, {}});
        return true;
    }

    bool end_object() override {
        if (stack_.empty()) return false;
        if (inPlayerItem_ && stack_.size() == 4u) {
            const std::string j = RosterLookup::canonicalizeJersey(curJersey_);
            const std::string n = RosterLookup::sanitizeAsciiName(curName_);
            if (!j.empty() && !n.empty()) nestedNames_[j] = n;
            inPlayerItem_ = false;
        } else if (inNameMapObj_ && stack_.size() == 3u) {
            inNameMapObj_ = false;
        } else if (inTeamObj_ && stack_.size() == 2u) {
            auto& dst = byTeam[curTeam_];
            const auto& chosen = !nestedNames_.empty() ? nestedNames_ : directNames_;
            for (const auto& kv : chosen) dst[kv.first] = kv.second;
            inTeamObj_ = false;
        }
        stack_.pop_back();
        return true;
    }

    bool start_array() override {
        if (inTeamObj_ && stack_.size() == 2u && stack_.back().isObj &&
            isPlayerContainerKey(stack_.back().key)) {
            inPlayersArr_ = true;
        }
        stack_.push_back({false, {}});
        return true;
    }

    bool end_array() override {
        if (stack_.empty()) return false;
        if (inPlayersArr_ && stack_.size() == 3u) inPlayersArr_ = false;
        stack_.pop_back();
        return true;
    }

    bool key(std::string_view val) override {
        if (!stack_.empty() && stack_.back().isObj) {
            stack_.back().key.assign(val.data(), val.size());
        }
        return true;
    }

    bool string_val(std::string_view val) override {
        if (!inTeamObj_ || stack_.empty() || !stack_.back().isObj) return true;
        const std::string& k = stack_.back().key;
        if (stack_.size() == 2u) {
            const std::string j = RosterLookup::canonicalizeJersey(k);
            const std::string n = RosterLookup::sanitizeAsciiName(val);
            const bool hasDigit = std::any_of(j.begin(), j.end(), isAsciiDigit);
            if (!j.empty() && hasDigit && !n.empty()) directNames_[j] = n;
        } else if (inNameMapObj_ && stack_.size() == 3u) {
            const std::string j = RosterLookup::canonicalizeJersey(k);
            const std::string n = RosterLookup::sanitizeAsciiName(val);
            if (!j.empty() && !n.empty()) nestedNames_[j] = n;
        } else if (inPlayerItem_ && stack_.size() == 4u) {
            if (isJerseyFieldKey(k)) curJersey_.assign(val.data(), val.size());
            else if (isPlayerNameFieldKey(k) && curName_.empty()) curName_.assign(val.data(), val.size());
        }
        return true;
    }

    bool number_integer(std::int64_t val) override {
        if (inPlayerItem_ && stack_.size() == 4u && val >= 0 && isJerseyFieldKey(stack_.back().key)) {
            curJersey_ = std::to_string(val);
        }
        return true;
    }

    bool number_unsigned(std::uint64_t val) override {
        if (inPlayerItem_ && stack_.size() == 4u && isJerseyFieldKey(stack_.back().key)) {
            curJersey_ = std::to_string(val);
        }
        return true;
    }

private:
    struct Frame { bool isObj = false; std::string key; };
    std::vector<Frame>                           stack_;
    bool                                         inTeamObj_    = false;
    bool                                         inNameMapObj_ = false;
    bool                                         inPlayersArr_ = false;
    bool                                         inPlayerItem_ = false;
    std::string                                  curTeam_;
    std::string                                  curJersey_;
    std::string                                  curName_;
    std::unordered_map<std::string, std::string> directNames_;
    std::unordered_map<std::string, std::string> nestedNames_;
};

// Parse filename stem such as "2025-04-18_DAL_v2" or "WSH_roster" -> (date, normalizedTeam).
void inferDateAndTeamFromStem(const std::string& stem, std::string& outDate, std::string& outTeam) {
    outDate.clear();
    outTeam.clear();
    std::size_t pos = 0;
    if (stem.size() >= 11u && stem[10] == '_') {
        const std::string cand = extractIsoDate(std::string_view(stem).substr(0, 10u));
        if (!cand.empty()) {
            outDate = cand;
            pos     = 11u;
        }
    }
    std::size_t end = pos;
    while (end < stem.size() && isAsciiAlpha(stem[end])) ++end;
    const std::size_t len = end - pos;
    if (len >= 2u && len <= 4u && (end == stem.size() || stem[end] == '_' || stem[end] == '-')) {
        outTeam = RosterLookup::normalizeTeamCode(stem.substr(pos, len));
    }
}

struct BuiltinRosterEntry {
    const char* team;
    const char* jersey;
    const char* name;
};

// Era-aware 2024-25 NBA fallback roster (mirrors tools/stats_engine.py _NBA_NAMES_2024_25_PRE).
void applyBuiltinRoster(const std::string& normTeam,
                        const std::string& isoDate,
                        std::unordered_map<std::string, std::string>& dst) {
    if (normTeam.empty() || isUnknownTeamCode(normTeam)) return;

    static constexpr BuiltinRosterEntry kPre[] = {
        {"ATL","1","Jalen Johnson"},{"ATL","5","Dyson Daniels"},{"ATL","10","Zaccharie Risacher"},
        {"ATL","11","Trae Young"},{"ATL","12","De'Andre Hunter"},{"ATL","13","Bogdan Bogdanovic"},
        {"ATL","15","Clint Capela"},{"ATL","17","Onyeka Okongwu"},{"ATL","24","Garrison Mathews"},
        {"CLE","1","Max Strus"},{"CLE","2","Ty Jerome"},{"CLE","3","Caris LeVert"},
        {"CLE","4","Evan Mobley"},{"CLE","10","Darius Garland"},{"CLE","20","Georges Niang"},
        {"CLE","31","Jarrett Allen"},{"CLE","32","Dean Wade"},{"CLE","35","Isaac Okoro"},
        {"CLE","45","Donovan Mitchell"},
        {"DAL","0","Dante Exum"},{"DAL","1","Jaden Hardy"},{"DAL","2","Dereck Lively II"},
        {"DAL","5","Quentin Grimes"},{"DAL","7","Dwight Powell"},{"DAL","8","Olivier-Maxence Prosper"},
        {"DAL","10","Brandon Williams"},{"DAL","11","Kyrie Irving"},{"DAL","13","Naji Marshall"},
        {"DAL","20","Kessler Edwards"},{"DAL","21","Daniel Gafford"},{"DAL","25","P.J. Washington"},
        {"DAL","26","Spencer Dinwiddie"},{"DAL","31","Klay Thompson"},{"DAL","42","Maxi Kleber"},
        {"DAL","77","Luka Doncic"},
        {"DET","00","Ronald Holland II"},{"DET","0","Jalen Duren"},{"DET","2","Cade Cunningham"},
        {"DET","5","Malik Beasley"},{"DET","7","Paul Reed"},{"DET","8","Tim Hardaway Jr."},
        {"DET","9","Ausar Thompson"},{"DET","12","Tobias Harris"},{"DET","19","Simone Fontecchio"},
        {"DET","23","Jaden Ivey"},{"DET","25","Marcus Sasser"},{"DET","28","Isaiah Stewart"},
        {"GSW","00","Jonathan Kuminga"},{"GSW","0","Gary Payton II"},{"GSW","1","Kyle Anderson"},
        {"GSW","2","Brandin Podziemski"},{"GSW","4","Moses Moody"},{"GSW","5","Kevon Looney"},
        {"GSW","7","Buddy Hield"},{"GSW","22","Andrew Wiggins"},{"GSW","23","Draymond Green"},
        {"GSW","30","Stephen Curry"},{"GSW","32","Trayce Jackson-Davis"},{"GSW","71","Dennis Schroder"},
        {"HOU","0","Aaron Holiday"},{"HOU","1","Amen Thompson"},{"HOU","4","Jalen Green"},
        {"HOU","5","Fred VanVleet"},{"HOU","8","Jae'Sean Tate"},{"HOU","9","Dillon Brooks"},
        {"HOU","10","Jabari Smith Jr."},{"HOU","12","Steven Adams"},{"HOU","15","Reed Sheppard"},
        {"HOU","17","Tari Eason"},{"HOU","28","Alperen Sengun"},{"HOU","32","Jeff Green"},
        {"IND","0","Tyrese Haliburton"},{"IND","00","Bennedict Mathurin"},{"IND","1","Obi Toppin"},
        {"IND","2","Andrew Nembhard"},{"IND","3","Thomas Bryant"},{"IND","5","Jarace Walker"},
        {"IND","9","T.J. McConnell"},{"IND","23","Aaron Nesmith"},{"IND","26","Ben Sheppard"},
        {"IND","33","Myles Turner"},{"IND","43","Pascal Siakam"},
        {"LAC","1","James Harden"},{"LAC","2","Kawhi Leonard"},{"LAC","5","Derrick Jones Jr."},
        {"LAC","7","Amir Coffey"},{"LAC","8","Kris Dunn"},{"LAC","14","Terance Mann"},
        {"LAC","24","Norman Powell"},{"LAC","33","Nicolas Batum"},{"LAC","40","Ivica Zubac"},
        {"LAL","1","D'Angelo Russell"},{"LAL","2","Jarred Vanderbilt"},{"LAL","3","Anthony Davis"},
        {"LAL","4","Dalton Knecht"},{"LAL","7","Gabe Vincent"},{"LAL","11","Jaxson Hayes"},
        {"LAL","12","Max Christie"},{"LAL","15","Austin Reaves"},{"LAL","17","Dorian Finney-Smith"},
        {"LAL","23","LeBron James"},{"LAL","28","Rui Hachimura"},
    };

    static constexpr BuiltinRosterEntry kPre2[] = {
        {"MEM","0","Jaylen Wells"},{"MEM","1","Scotty Pippen Jr."},{"MEM","3","Jake LaRavia"},
        {"MEM","5","Vince Williams Jr."},{"MEM","7","Santi Aldama"},{"MEM","10","Luke Kennard"},
        {"MEM","12","Ja Morant"},{"MEM","13","Jaren Jackson Jr."},{"MEM","14","Zach Edey"},
        {"MEM","15","Brandon Clarke"},{"MEM","22","Desmond Bane"},{"MEM","30","Jay Huff"},
        {"MEM","36","Marcus Smart"},{"MEM","45","GG Jackson"},{"MEM","46","John Konchar"},
        {"MIA","2","Terry Rozier"},{"MIA","5","Nikola Jovic"},{"MIA","7","Kel'el Ware"},
        {"MIA","11","Jaime Jaquez Jr."},{"MIA","12","Dru Smith"},{"MIA","13","Bam Adebayo"},
        {"MIA","14","Tyler Herro"},{"MIA","18","Alec Burks"},{"MIA","22","Jimmy Butler"},
        {"MIA","24","Haywood Highsmith"},{"MIA","42","Kevin Love"},{"MIA","55","Duncan Robinson"},
        {"MIL","0","Damian Lillard"},{"MIL","5","Gary Trent Jr."},{"MIL","9","Bobby Portis"},
        {"MIL","11","Brook Lopez"},{"MIL","12","Taurean Prince"},{"MIL","20","AJ Green"},
        {"MIL","22","Khris Middleton"},{"MIL","34","Giannis Antetokounmpo"},{"MIL","44","Andre Jackson Jr."},
        {"MIN","0","Donte DiVincenzo"},{"MIN","3","Jaden McDaniels"},{"MIN","4","Rob Dillingham"},
        {"MIN","5","Anthony Edwards"},{"MIN","9","Nickeil Alexander-Walker"},{"MIN","10","Mike Conley"},
        {"MIN","11","Naz Reid"},{"MIN","22","Joe Ingles"},{"MIN","27","Rudy Gobert"},
        {"MIN","30","Julius Randle"},{"MIN","55","Luka Garza"},
        {"NYK","1","Cameron Payne"},{"NYK","2","Miles McBride"},{"NYK","3","Josh Hart"},
        {"NYK","5","Precious Achiuwa"},{"NYK","8","OG Anunoby"},{"NYK","11","Jalen Brunson"},
        {"NYK","23","Mitchell Robinson"},{"NYK","25","Mikal Bridges"},{"NYK","32","Karl-Anthony Towns"},
        {"OKC","2","Shai Gilgeous-Alexander"},{"OKC","5","Luguentz Dort"},{"OKC","6","Jaylin Williams"},
        {"OKC","7","Chet Holmgren"},{"OKC","8","Jalen Williams"},{"OKC","9","Alex Caruso"},
        {"OKC","11","Isaiah Joe"},{"OKC","21","Aaron Wiggins"},{"OKC","22","Cason Wallace"},
        {"OKC","55","Isaiah Hartenstein"},
        {"PHI","0","Tyrese Maxey"},{"PHI","1","Andre Drummond"},{"PHI","8","Paul George"},
        {"PHI","9","Kelly Oubre Jr."},{"PHI","12","Eric Gordon"},{"PHI","16","Caleb Martin"},
        {"PHI","20","Jared McCain"},{"PHI","21","Joel Embiid"},{"PHI","28","Guerschon Yabusele"},
        {"PHX","00","Royce O'Neale"},{"PHX","0","Ryan Dunn"},{"PHX","1","Devin Booker"},
        {"PHX","2","Nick Richards"},{"PHX","3","Bradley Beal"},{"PHX","4","Oso Ighodaro"},
        {"PHX","8","Grayson Allen"},{"PHX","20","Jusuf Nurkic"},{"PHX","21","Tyus Jones"},
        {"PHX","22","Mason Plumlee"},{"PHX","35","Kevin Durant"},
        {"POR","00","Scoot Henderson"},{"POR","1","Anfernee Simons"},{"POR","2","Deandre Ayton"},
        {"POR","8","Deni Avdija"},{"POR","9","Jerami Grant"},{"POR","17","Shaedon Sharpe"},
        {"POR","23","Donovan Clingan"},{"POR","33","Toumani Camara"},{"POR","35","Robert Williams III"},
        {"SAC","0","Malik Monk"},{"SAC","3","Kevin Huerter"},{"SAC","5","De'Aaron Fox"},
        {"SAC","7","Doug McDermott"},{"SAC","9","Trey Lyles"},{"SAC","10","DeMar DeRozan"},
        {"SAC","11","Domantas Sabonis"},{"SAC","13","Keegan Murray"},{"SAC","17","Isaac Jones"},
        {"SAC","20","Colby Jones"},{"SAC","23","Keon Ellis"},{"SAC","25","Alex Len"},
        {"SAC","99","Jae Crowder"},
        {"SAS","0","Keldon Johnson"},{"SAS","1","Victor Wembanyama"},{"SAS","3","Chris Paul"},
        {"SAS","5","Stephon Castle"},{"SAS","10","Jeremy Sochan"},{"SAS","24","Devin Vassell"},
        {"SAS","30","Julian Champagnie"},{"SAS","40","Harrison Barnes"},
        {"WAS","0","Bilal Coulibaly"},{"WAS","4","Jared Butler"},{"WAS","7","Bub Carrington"},
        {"WAS","9","Justin Champagnie"},{"WAS","13","Jordan Poole"},{"WAS","15","Malcolm Brogdon"},
        {"WAS","17","Jonas Valanciunas"},{"WAS","18","Kyshawn George"},{"WAS","20","Alex Sarr"},
        {"WAS","22","Richaun Holmes"},{"WAS","24","Corey Kispert"},{"WAS","33","Kyle Kuzma"},
    };

    static constexpr BuiltinRosterEntry kPostOverrides[] = {
        {"DAL","00","Max Christie"},{"DAL","3","Anthony Davis"},{"DAL","16","Caleb Martin"},
        {"DAL","5",""},{"DAL","42",""},{"DAL","77",""},
        {"LAL","77","Luka Doncic"},{"LAL","14","Maxi Kleber"},{"LAL","3",""},{"LAL","12",""},
        {"MEM","8","Lamar Stevens"},{"MEM","35","Marvin Bagley III"},{"MEM","3",""},{"MEM","36",""},
        {"GSW","10","Jimmy Butler"},{"GSW","22",""},
        {"MIA","22","Andrew Wiggins"},{"MIA","45","Davion Mitchell"},
        {"SAC","8","Zach LaVine"},{"SAC","17","Jonas Valanciunas"},{"SAC","5",""},{"SAC","3",""},
        {"SAS","4","De'Aaron Fox"},
        {"PHI","5","Quentin Grimes"},{"PHI","16",""},
        {"WAS","22","Khris Middleton"},{"WAS","36","Marcus Smart"},{"WAS","33",""},{"WAS","17",""},
        {"MIL","18","Kyle Kuzma"},{"MIL","22",""},
    };

    for (const BuiltinRosterEntry& e : kPre) {
        if (normTeam == e.team) dst[e.jersey] = e.name;
    }
    for (const BuiltinRosterEntry& e : kPre2) {
        if (normTeam == e.team) dst[e.jersey] = e.name;
    }

    const bool isPreDeadline = (!isoDate.empty() && isoDate < kTradeDeadline2025PostStart);
    if (!isPreDeadline) {
        for (const BuiltinRosterEntry& e : kPostOverrides) {
            if (normTeam != e.team) continue;
            if (e.name[0] == '\0') dst.erase(e.jersey);
            else dst[e.jersey] = e.name;
        }
    }
}

void loadCustomRostersFile(const fs::path& filePath,
                           const std::string& normA,
                           const std::string& normB,
                           std::unordered_map<std::string, std::string>& namesA,
                           std::unordered_map<std::string, std::string>& namesB) {
    std::error_code ec;
    if (!fs::is_regular_file(filePath, ec) || ec) return;
    std::string raw;
    if (!readFileSharedBounded(filePath, raw, kMaxRosterFileBytes)) return;
    CustomRostersSax handler;
    if (!sax::parseJson(raw, handler)) return;
    if (!normA.empty()) {
        const auto it = handler.byTeam.find(normA);
        if (it != handler.byTeam.end()) {
            for (const auto& kv : it->second) namesA[kv.first] = kv.second;
        }
    }
    if (!normB.empty()) {
        const auto it = handler.byTeam.find(normB);
        if (it != handler.byTeam.end()) {
            for (const auto& kv : it->second) namesB[kv.first] = kv.second;
        }
    }
}

bool normalizeSuffixToken(const std::string& tok, std::string& canonicalSuffix) {
    const std::string up = toUpperAscii(tok);
    if (up == "JR" || up == "JR.") { canonicalSuffix = "Jr."; return true; }
    if (up == "SR" || up == "SR.") { canonicalSuffix = "Sr."; return true; }
    if (up == "II")  { canonicalSuffix = "II";  return true; }
    if (up == "III") { canonicalSuffix = "III"; return true; }
    if (up == "IV")  { canonicalSuffix = "IV";  return true; }
    if (up == "V")   { canonicalSuffix = "V";   return true; }
    return false;
}

bool isCompactInitialToken(const std::string& tok) {
    if (tok.empty()) return false;
    // Already abbreviated initials: "D.", "P.J.", "T.J.", "A.J."
    if (tok.size() <= 4u && tok.find('.') != std::string::npos) return true;
    // Two-letter all-caps nicknames/initials: "OG", "AJ", "GG", "PJ", "TJ", "KJ", "RJ", "CJ"
    if (tok.size() == 2u && tok[0] >= 'A' && tok[0] <= 'Z' && tok[1] >= 'A' && tok[1] <= 'Z') {
        return true;
    }
    return false;
}

} // namespace

std::string RosterLookup::normalizeTeamCode(const std::string& rawCode) {
    const std::string up = toUpperAscii(trimAscii(rawCode));
    if (up == "WSH")  return "WAS";
    if (up == "GS")   return "GSW";
    if (up == "NO")   return "NOP";
    if (up == "NY")   return "NYK";
    if (up == "SA")   return "SAS";
    if (up == "PHO")  return "PHX";
    if (up == "BRK")  return "BKN";
    if (up == "CHO")  return "CHA";
    if (up == "UTAH") return "UTA";
    return up;
}

std::string RosterLookup::canonicalizeJersey(const std::string& rawJersey) {
    std::string s = trimAscii(rawJersey);
    if (!s.empty() && s.front() == '#') {
        s = trimAscii(std::string_view(s).substr(1u));
    }
    if (s.empty()) return {};
    if (s == "00") return "00";
    bool allDigits = true;
    for (char c : s) {
        if (!isAsciiDigit(c)) { allDigits = false; break; }
    }
    if (allDigits) {
        std::size_t nz = 0;
        while (nz + 1u < s.size() && s[nz] == '0') ++nz;
        return s.substr(nz);
    }
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (isAsciiAlpha(c) || isAsciiDigit(c)) out.push_back(toUpperChar(c));
    }
    return out;
}

std::string RosterLookup::sanitizeAsciiName(std::string_view utf8Name) {
    std::string raw;
    raw.reserve(utf8Name.size());
    const char* p   = utf8Name.data();
    const char* end = p + utf8Name.size();
    while (p < end) {
        std::uint32_t cp = 0;
        if (!decodeUtf8Codepoint(p, end, cp)) continue;
        if (cp >= 0x20u && cp <= 0x7Eu) {
            raw.push_back(static_cast<char>(cp));
        } else if (cp == 0x09u || cp == 0x0Au || cp == 0x0Du) {
            raw.push_back(' ');
        } else if (cp >= 0x0300u && cp <= 0x036Fu) {
            // Combining diacritical mark (NFD decomposed accent): drop mark, keep base letter.
            continue;
        } else if (const char* mapped = transliterateCodepoint(cp)) {
            raw += mapped;
        }
    }
    std::string collapsed;
    collapsed.reserve(raw.size());
    bool prevSpace = true;
    for (char c : raw) {
        if (c == ' ') {
            if (!prevSpace) {
                collapsed.push_back(' ');
                prevSpace = true;
            }
        } else {
            collapsed.push_back(c);
            prevSpace = false;
        }
    }
    if (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
    return collapsed;
}

std::string RosterLookup::formatShortName(std::string_view fullNameUtf8) {
    const std::string clean = sanitizeAsciiName(fullNameUtf8);
    if (clean.empty()) return {};

    std::vector<std::string> tokens;
    std::size_t i = 0;
    while (i < clean.size()) {
        while (i < clean.size() && clean[i] == ' ') ++i;
        const std::size_t start = i;
        while (i < clean.size() && clean[i] != ' ') ++i;
        if (i > start) tokens.push_back(clean.substr(start, i - start));
    }
    if (tokens.empty()) return {};
    if (tokens.size() == 1u) return tokens.front();

    std::string suffix;
    if (tokens.size() >= 3u) {
        std::string canonSuffix;
        if (normalizeSuffixToken(tokens.back(), canonSuffix)) {
            suffix = canonSuffix;
            tokens.pop_back();
        }
    }

    const std::string& first = tokens.front();
    std::string lead;
    if (isCompactInitialToken(first)) {
        lead = first;
    } else {
        char init = '\0';
        for (char c : first) {
            if (isAsciiAlpha(c) || isAsciiDigit(c)) { init = toUpperChar(c); break; }
        }
        if (init != '\0') {
            lead.push_back(init);
            lead.push_back('.');
        } else {
            lead = first;
        }
    }

    std::string out = lead;
    for (std::size_t k = 1u; k < tokens.size(); ++k) {
        out.push_back(' ');
        out += tokens[k];
    }
    if (!suffix.empty()) {
        out.push_back(' ');
        out += suffix;
    }
    return out;
}

void RosterLookup::clear() {
    teamACode_.clear();
    teamBCode_.clear();
    namesA_.clear();
    namesB_.clear();
}

bool RosterLookup::load(const std::string& cacheRoot,
                        const std::string& teamACode,
                        const std::string& teamBCode,
                        const std::string& gameDate) {
    clear();
    teamACode_ = normalizeTeamCode(teamACode);
    teamBCode_ = normalizeTeamCode(teamBCode);
    const std::string isoDate  = extractIsoDate(gameDate);
    const std::string prevDate = isoDate.empty() ? std::string() : addDaysIsoDate(isoDate, -1);
    const std::string nextDate = isoDate.empty() ? std::string() : addDaysIsoDate(isoDate, +1);

    // 1. Lowest priority: era-aware built-in NBA fallback rosters.
    applyBuiltinRoster(teamACode_, isoDate, namesA_);
    applyBuiltinRoster(teamBCode_, isoDate, namesB_);

    if (cacheRoot.empty()) {
        return !namesA_.empty() || !namesB_.empty();
    }

    fs::path cacheFs;
    if (!pathutil::makeFsPath(cacheRoot, cacheFs)) {
        return !namesA_.empty() || !namesB_.empty();
    }

    struct ParsedCacheFile {
        int                                          priority = 0;
        std::string                                  team;
        std::unordered_map<std::string, std::string> names;
    };
    std::vector<ParsedCacheFile> cacheFiles;

    std::error_code ec;
    const fs::path rostersDir = cacheFs / "_rosters_cache";
    if (fs::is_directory(rostersDir, ec) && !ec) {
        std::vector<fs::path> jsonPaths;
        for (const auto& entry : fs::directory_iterator(rostersDir, ec)) {
            if (ec) break;
            std::error_code fEc;
            if (!entry.is_regular_file(fEc) || fEc) continue;
            const std::string ext = toUpperAscii(pathutil::pathToUtf8(entry.path().extension()));
            if (ext == ".JSON") jsonPaths.push_back(entry.path());
        }
        std::sort(jsonPaths.begin(), jsonPaths.end(), [](const fs::path& a, const fs::path& b) {
            return pathutil::pathToUtf8(a.filename()) < pathutil::pathToUtf8(b.filename());
        });

        for (const fs::path& jp : jsonPaths) {
            std::string raw;
            if (!readFileSharedBounded(jp, raw, kMaxRosterFileBytes)) continue;
            RosterFileSax saxHandler;
            if (!sax::parseJson(raw, saxHandler)) continue;
            if (saxHandler.names.empty()) continue;

            std::string stemDate;
            std::string stemTeam;
            inferDateAndTeamFromStem(pathutil::pathToUtf8(jp.stem()), stemDate, stemTeam);

            std::string fileTeam = normalizeTeamCode(saxHandler.teamCode);
            if (fileTeam.empty()) fileTeam = stemTeam;
            if (fileTeam.empty() || isUnknownTeamCode(fileTeam)) continue;
            if (fileTeam != teamACode_ && fileTeam != teamBCode_) continue;

            std::string fileDate = extractIsoDate(saxHandler.dateStr);
            if (fileDate.empty()) fileDate = stemDate;

            int prio = 0;
            if (!isoDate.empty() && !fileDate.empty()) {
                if (fileDate == isoDate) prio = 2;
                else if (fileDate == prevDate || fileDate == nextDate) prio = 1;
            }
            cacheFiles.push_back({prio, std::move(fileTeam), std::move(saxHandler.names)});
        }
    }

    auto applyCachePriority = [&](int targetPrio) {
        for (const ParsedCacheFile& cf : cacheFiles) {
            if (cf.priority != targetPrio) continue;
            if (cf.team == teamACode_) {
                for (const auto& kv : cf.names) namesA_[kv.first] = kv.second;
            }
            if (cf.team == teamBCode_) {
                for (const auto& kv : cf.names) namesB_[kv.first] = kv.second;
            }
        }
    };

    // 2. Non-dated / other-dated _rosters_cache files.
    applyCachePriority(0);

    // 3. Custom overrides: <cacheRoot>/../rosters_custom.json (data/) then <cacheRoot>/rosters_custom.json.
    fs::path normCache = cacheFs.lexically_normal();
    while (!normCache.empty() && !normCache.has_filename()) {
        const fs::path p = normCache.parent_path();
        if (p == normCache) break;
        normCache = p;
    }
    if (normCache.has_parent_path()) {
        loadCustomRostersFile(normCache.parent_path() / "rosters_custom.json",
                              teamACode_, teamBCode_, namesA_, namesB_);
    }
    loadCustomRostersFile(normCache / "rosters_custom.json",
                          teamACode_, teamBCode_, namesA_, namesB_);

    // 4-5. Date-matched _rosters_cache files (+/-1 day, then exact date).
    applyCachePriority(1);
    applyCachePriority(2);

    return !namesA_.empty() || !namesB_.empty();
}

const std::unordered_map<std::string, std::string>* RosterLookup::mapFor(Team team) const {
    if (team == Team::A) return &namesA_;
    if (team == Team::B) return &namesB_;
    return nullptr;
}

std::string RosterLookup::fullName(Team team, const std::string& jersey) const {
    const auto* m = mapFor(team);
    if (!m) return {};
    const std::string key = canonicalizeJersey(jersey);
    if (key.empty()) return {};
    const auto it = m->find(key);
    return (it == m->end()) ? std::string() : it->second;
}

std::string RosterLookup::shortName(Team team, const std::string& jersey) const {
    const std::string fn = fullName(team, jersey);
    return fn.empty() ? std::string() : formatShortName(fn);
}

std::string RosterLookup::formatBadge(const std::string& teamCode,
                                      const std::string& jersey,
                                      Team team) const {
    const std::string cleanTeam = sanitizeAsciiName(teamCode);
    const std::string cleanJ    = canonicalizeJersey(jersey);

    std::string base;
    if (!cleanTeam.empty() && !cleanJ.empty()) {
        base = cleanTeam + " #" + cleanJ;
    } else if (!cleanJ.empty()) {
        base = "#" + cleanJ;
    } else {
        base = cleanTeam;
    }

    const std::string sn = shortName(team, cleanJ);
    if (sn.empty()) return base;
    return base.empty() ? sn : (base + " " + sn);
}

std::unordered_map<std::string, std::string> RosterLookup::buildNameMap(Team team) const {
    std::unordered_map<std::string, std::string> out;
    const auto* m = mapFor(team);
    if (!m) return out;
    out.reserve(m->size());
    for (const auto& kv : *m) {
        const std::string sn = formatShortName(kv.second);
        if (!sn.empty()) out.emplace(kv.first, sn);
    }
    return out;
}

} // namespace bv
