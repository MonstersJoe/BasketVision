#include "Theme.h"

#include "DrawUtil.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace bv {
namespace ui {
namespace {

// Complete 30-team NBA brand registry (official high-contrast colors on dark hardwood;
// optional PNG logos in bin/data/teams/<code>.png degrade cleanly to crisp color badges when absent).
const std::array<TeamBrand, 30> kNbaTeams{{
    {"ATL", "ATL Hawks",         "teams/atl.png", ofColor::fromHex(0xE03A3E), ofColor::fromHex(0xC1D32F), TeamMarker::Star},
    {"BOS", "BOS Celtics",       "teams/bos.png", ofColor::fromHex(0x008348), ofColor::fromHex(0xBB9753), TeamMarker::Shield},
    {"BKN", "BKN Nets",          "teams/bkn.png", ofColor::fromHex(0xB8C0CC), ofColor::fromHex(0x2B2F36), TeamMarker::Star},
    {"CHA", "CHA Hornets",       "teams/cha.png", ofColor::fromHex(0x00788C), ofColor::fromHex(0x1D1160), TeamMarker::Shield},
    {"CHI", "CHI Bulls",         "teams/chi.png", ofColor::fromHex(0xCE1141), ofColor::fromHex(0x1B1D20), TeamMarker::Star},
    {"CLE", "CLE Cavaliers",     "teams/cle.png", ofColor::fromHex(0x9E2A3B), ofColor::fromHex(0xFDBB30), TeamMarker::Shield},
    {"DAL", "DAL Mavericks",     "teams/dal.png", ofColor::fromHex(0x0064B1), ofColor::fromHex(0xBBC4CA), TeamMarker::Shield},
    {"DEN", "DEN Nuggets",       "teams/den.png", ofColor::fromHex(0xFEC524), ofColor::fromHex(0x0E2240), TeamMarker::Star},
    {"DET", "DET Pistons",       "teams/det.png", ofColor::fromHex(0xC8102E), ofColor::fromHex(0x1D42BA), TeamMarker::Shield},
    {"GSW", "GSW Warriors",      "teams/gsw.png", ofColor::fromHex(0x1D428A), ofColor::fromHex(0xFFC72C), TeamMarker::Star},
    {"HOU", "HOU Rockets",       "teams/hou.png", ofColor::fromHex(0xCE1141), ofColor::fromHex(0xC4CED4), TeamMarker::Shield},
    {"IND", "IND Pacers",        "teams/ind.png", ofColor::fromHex(0xFDBB30), ofColor::fromHex(0x002D62), TeamMarker::Star},
    {"LAC", "LAC Clippers",      "teams/lac.png", ofColor::fromHex(0xC8102E), ofColor::fromHex(0x1D428A), TeamMarker::Shield},
    {"LAL", "LAL Lakers",        "teams/lal.png", ofColor::fromHex(0xFDB927), ofColor::fromHex(0x552583), TeamMarker::Star},
    {"MEM", "MEM Grizzlies",     "teams/mem.png", ofColor::fromHex(0x5D76A9), ofColor::fromHex(0x12173F), TeamMarker::Shield},
    {"MIA", "MIA Heat",          "teams/mia.png", ofColor::fromHex(0xB81D38), ofColor::fromHex(0xF9A01B), TeamMarker::Star},
    {"MIL", "MIL Bucks",         "teams/mil.png", ofColor::fromHex(0x006A4E), ofColor::fromHex(0xEEE1C6), TeamMarker::Shield},
    {"MIN", "MIN Timberwolves",  "teams/min.png", ofColor::fromHex(0x236192), ofColor::fromHex(0x78BE20), TeamMarker::Star},
    {"NOP", "NOP Pelicans",      "teams/nop.png", ofColor::fromHex(0xC8102E), ofColor::fromHex(0xB4975A), TeamMarker::Shield},
    {"NYK", "NYK Knicks",        "teams/nyk.png", ofColor::fromHex(0xF58426), ofColor::fromHex(0x006BB6), TeamMarker::Star},
    {"OKC", "OKC Thunder",       "teams/okc.png", ofColor::fromHex(0x007AC1), ofColor::fromHex(0xEF3B24), TeamMarker::Shield},
    {"ORL", "ORL Magic",         "teams/orl.png", ofColor::fromHex(0x0077C0), ofColor::fromHex(0xC4CED4), TeamMarker::Star},
    {"PHI", "PHI 76ers",         "teams/phi.png", ofColor::fromHex(0x006BB6), ofColor::fromHex(0xED174C), TeamMarker::Shield},
    {"PHX", "PHX Suns",          "teams/phx.png", ofColor::fromHex(0xE56020), ofColor::fromHex(0x5B358C), TeamMarker::Star},
    {"POR", "POR Trail Blazers", "teams/por.png", ofColor::fromHex(0xE03A3E), ofColor::fromHex(0xC4CED4), TeamMarker::Shield},
    {"SAC", "SAC Kings",         "teams/sac.png", ofColor::fromHex(0x724C9F), ofColor::fromHex(0xBAC3C9), TeamMarker::Star},
    {"SAS", "SAS Spurs",         "teams/sas.png", ofColor::fromHex(0xC4CED4), ofColor::fromHex(0x34383F), TeamMarker::Shield},
    {"TOR", "TOR Raptors",       "teams/tor.png", ofColor::fromHex(0xCE1141), ofColor::fromHex(0xA1A1A4), TeamMarker::Star},
    {"UTA", "UTA Jazz",          "teams/uta.png", ofColor::fromHex(0xF9A01B), ofColor::fromHex(0x00471B), TeamMarker::Shield},
    {"WAS", "WAS Wizards",       "teams/was.png", ofColor::fromHex(0xE31837), ofColor::fromHex(0x002B5C), TeamMarker::Star},
}};

const TeamBrand* findNbaBrand(const std::string& rawCode) {
    if (rawCode.empty()) return nullptr;
    std::string upper;
    upper.reserve(rawCode.size());
    for (char c : rawCode) {
        if (c >= 'a' && c <= 'z') upper.push_back(static_cast<char>(c - 'a' + 'A'));
        else upper.push_back(c);
    }
    // Common broadcast abbreviations
    if (upper == "WSH") upper = "WAS";
    else if (upper == "GS") upper = "GSW";
    else if (upper == "NO") upper = "NOP";
    else if (upper == "NY") upper = "NYK";
    else if (upper == "SA") upper = "SAS";
    else if (upper == "UTAH") upper = "UTA";
    else if (upper == "PHO") upper = "PHX";
    else if (upper == "BRK") upper = "BKN";
    else if (upper == "CHO") upper = "CHA";
    for (const TeamBrand& b : kNbaTeams) {
        if (upper == b.code) return &b;
    }
    return nullptr;
}

std::string formatV(const char* fmt, double v) {
    char buf[64] = {0};
    std::snprintf(buf, sizeof(buf), fmt, v);
    return std::string(buf);
}

// Font candidates: spec fonts -> local fallbacks -> system fonts
bool loadFace(ofTrueTypeFont& dst, const std::vector<std::string>& relCandidates, int px) {
    ofTrueTypeFontSettings settings("", px);
    // dpi = 72 -> font size equals pixel em height. Default 96 would render 28 as 37, violating the spec.
    settings.dpi         = 72;
    settings.antialiased = true;
    settings.contours    = false;
    settings.addRanges({ofUnicode::Latin, ofUnicode::Latin1Supplement, ofUnicode::GeneralPunctuation,
                        ofUnicode::SuperAndSubScripts, ofUnicode::GeometricShapes});

    for (const std::string& rel : relCandidates) {
        std::string path = rel;
        if (path.find(":/") == std::string::npos && path.rfind("/", 0) != 0) {
            path = ofToDataPath(rel, true);   // Relative -> bin/data
        }
        if (!ofFile::doesFileExist(path)) continue;

        settings.fontName = path;
        if (dst.load(settings)) {
            ofLogNotice("Theme") << "font " << px << "px <- " << path;
            return true;
        }
        ofLogError("Theme") << "load failed, trying next: " << path;
    }
    return false;
}

// Perceptual color guards for 30-team NBA & custom kits on dark hardwood (#1A1714).
constexpr float kMinFloorContrast    = 2.50f;
constexpr float kLiftTargetContrast  = 2.85f;
constexpr float kMinPairDeltaE       = 32.0f;
constexpr float kStrongPairDeltaE    = 40.0f;
constexpr int   kMinPairRgbDist2     = 6500;
constexpr int   kStrongPairRgbDist2  = 8000;

float srgbChannelToLinear(unsigned char ch) {
    const float v = static_cast<float>(ch) / 255.f;
    return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

float relativeLuminance(const ofColor& c) {
    return 0.2126f * srgbChannelToLinear(c.r) +
           0.7152f * srgbChannelToLinear(c.g) +
           0.0722f * srgbChannelToLinear(c.b);
}

float wcagContrastRatio(const ofColor& a, const ofColor& b) {
    const float la = relativeLuminance(a);
    const float lb = relativeLuminance(b);
    const float hi = std::max(la, lb);
    const float lo = std::min(la, lb);
    return (hi + 0.05f) / (lo + 0.05f);
}

float contrastOnCourtFloor(const ofColor& c) {
    return wcagContrastRatio(c, pal().courtFloor);
}

int rgbDist2(const ofColor& a, const ofColor& b) {
    const int dr = static_cast<int>(a.r) - static_cast<int>(b.r);
    const int dg = static_cast<int>(a.g) - static_cast<int>(b.g);
    const int db = static_cast<int>(a.b) - static_cast<int>(b.b);
    return dr * dr + dg * dg + db * db;
}

float labDeltaE(const ofColor& a, const ofColor& b) {
    auto toLab = [](const ofColor& c, float& L, float& aa, float& bb) {
        const float r = srgbChannelToLinear(c.r);
        const float g = srgbChannelToLinear(c.g);
        const float bl = srgbChannelToLinear(c.b);
        const float x = (0.4124564f * r + 0.3575761f * g + 0.1804375f * bl) / 0.95047f;
        const float y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * bl);
        const float z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * bl) / 1.08883f;
        auto f = [](float u) {
            return (u > 0.008856f) ? std::cbrt(u) : (7.787f * u + 16.f / 116.f);
        };
        const float fx = f(x);
        const float fy = f(y);
        const float fz = f(z);
        L  = 116.f * fy - 16.f;
        aa = 500.f * (fx - fy);
        bb = 200.f * (fy - fz);
    };
    float L1 = 0.f, a1 = 0.f, b1 = 0.f;
    float L2 = 0.f, a2 = 0.f, b2 = 0.f;
    toLab(a, L1, a1, b1);
    toLab(b, L2, a2, b2);
    const float dL = L1 - L2;
    const float da = a1 - a2;
    const float db = b1 - b2;
    return std::sqrt(dL * dL + da * da + db * db);
}

bool colorsWellSeparated(const ofColor& a, const ofColor& b) {
    return labDeltaE(a, b) >= kMinPairDeltaE && rgbDist2(a, b) >= kMinPairRgbDist2;
}

bool colorsStronglySeparated(const ofColor& a, const ofColor& b) {
    return labDeltaE(a, b) >= kStrongPairDeltaE && rgbDist2(a, b) >= kStrongPairRgbDist2;
}

ofColor liftForDarkFloor(const ofColor& c) {
    if (contrastOnCourtFloor(c) >= kMinFloorContrast) return c;

    const unsigned char maxCh = std::max(c.r, std::max(c.g, c.b));
    const float fr = static_cast<float>(c.r);
    const float fg = static_cast<float>(c.g);
    const float fb = static_cast<float>(c.b);
    const float tgtR = 232.f;
    const float tgtG = 236.f;
    const float tgtB = 242.f;

    auto evalLift = [&](float t) -> ofColor {
        float rr = fr, gg = fg, bb = fb;
        if (maxCh >= 24) {
            const float maxScale = 255.f / static_cast<float>(maxCh);
            const float t1 = std::min(1.f, t * 2.f);
            const float s  = 1.f + (maxScale - 1.f) * t1;
            rr = std::min(255.f, fr * s);
            gg = std::min(255.f, fg * s);
            bb = std::min(255.f, fb * s);
            const float t2 = std::max(0.f, t * 2.f - 1.f);
            rr += (tgtR - rr) * t2;
            gg += (tgtG - gg) * t2;
            bb += (tgtB - bb) * t2;
        } else {
            rr = fr + (tgtR - fr) * t;
            gg = fg + (tgtG - fg) * t;
            bb = fb + (tgtB - fb) * t;
        }
        return ofColor(static_cast<unsigned char>(std::clamp(std::lround(rr), 0L, 255L)),
                       static_cast<unsigned char>(std::clamp(std::lround(gg), 0L, 255L)),
                       static_cast<unsigned char>(std::clamp(std::lround(bb), 0L, 255L)));
    };

    float lo = 0.f;
    float hi = 1.f;
    for (int it = 0; it < 16; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (contrastOnCourtFloor(evalLift(mid)) >= kLiftTargetContrast) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return evalLift(hi);
}

ofColor unpackColorHex(std::uint32_t colorHex) {
    return ofColor::fromHex(static_cast<int>(colorHex & 0xFFFFFFu));
}

bool sameRgb(const ofColor& a, const ofColor& b) {
    return a.r == b.r && a.g == b.g && a.b == b.b;
}

} // namespace

Palette makePalette() {
    Palette p;
    p.ink           = ofColor::fromHex(0x0B0D11);
    p.panel         = ofColor::fromHex(0x12151C);
    p.panelElevated = ofColor::fromHex(0x181C26);
    p.rule          = ofColor::fromHex(0x222733);
    p.ruleStrong    = ofColor::fromHex(0x353D4F);
    p.specular      = ofColor::fromHex(0xE6ECF8);
    p.courtApron    = ofColor::fromHex(0x0E1016);
    p.courtLine     = ofColor::fromHex(0x7E776D);
    p.courtFloor    = ofColor::fromHex(0x181512);
    p.courtPlank    = ofColor::fromHex(0x1E1A16);
    p.courtPlankAlt = ofColor::fromHex(0x15120F);
    p.courtKey      = ofColor::fromHex(0x231D18);
    p.track         = ofColor::fromHex(0x1D212B);
    p.text          = ofColor::fromHex(0xF0F3F8);
    p.muted         = ofColor::fromHex(0x8890A0);
    p.teamA         = ofColor::fromHex(0x4C7FE8);
    p.teamB         = ofColor::fromHex(0xF2713D);
    p.ball          = ofColor::fromHex(0xF29D38);
    p.warn          = ofColor::fromHex(0xEAB443);
    p.danger        = ofColor::fromHex(0xE05252);
    p.videoBg       = ofColor::fromHex(0x08090C);
    p.calibOk       = ofColor::fromHex(0x56CC82);
    p.calibLost     = ofColor::fromHex(0xE05858);
    p.offCourtBox   = ofColor::fromHex(0x96A0AA);
    p.pillBg        = ofColor::fromHex(0x171B24);
    p.pillHover     = ofColor::fromHex(0x212734);
    p.surfaceActive = ofColor::fromHex(0x2A3142);
    p.accentUi      = ofColor::fromHex(0xE2E7F0);
    p.teamRimB      = ofColor::fromHex(0xDCE4EC);
    return p;
}

const Palette& pal() {
    static const Palette kPal = makePalette();
    return kPal;
}

TeamBranding makeTeamBranding(const std::string& groupA, const std::string& groupB,
                              std::uint32_t colorHexA, std::uint32_t colorHexB) {
    TeamBranding out;
    const Palette& p = pal();
    const TeamBrand* ba = findNbaBrand(groupA);
    const TeamBrand* bb = findNbaBrand(groupB);
    if (ba && bb && ba != bb) {
        out.a = ba;
        out.b = bb;

        const ofColor defA = liftForDarkFloor(ba->fill);
        const ofColor defB = liftForDarkFloor(bb->fill);
        ofColor chosenA = defA;
        ofColor chosenB = defB;

        if (!colorsWellSeparated(defA, defB)) {
            bool resolved = false;
            if (colorHexA != 0u && colorHexB != 0u) {
                const ofColor hexA = liftForDarkFloor(unpackColorHex(colorHexA));
                const ofColor hexB = liftForDarkFloor(unpackColorHex(colorHexB));
                if (colorsWellSeparated(hexA, hexB)) {
                    chosenA  = hexA;
                    chosenB  = hexB;
                    resolved = true;
                }
            }
            if (!resolved) {
                const ofColor outA = liftForDarkFloor(ba->outline);
                const ofColor outB = liftForDarkFloor(bb->outline);
                struct PairCand {
                    ofColor a;
                    ofColor b;
                    float   bonus;
                };
                const PairCand cands[3] = {
                    {defA, outB, 6.f},   // Prefer keeping Team A primary when well-separated
                    {outA, defB, 2.f},
                    {outA, outB, 0.f},
                };
                float bestScore = -1.f;
                for (const PairCand& cand : cands) {
                    if (!colorsStronglySeparated(cand.a, cand.b)) continue;
                    const float score = labDeltaE(cand.a, cand.b) + cand.bonus;
                    if (score > bestScore) {
                        bestScore = score;
                        chosenA   = cand.a;
                        chosenB   = cand.b;
                        resolved  = true;
                    }
                }
            }
            if (!resolved) {
                // Both brands are achromatic/near-identical (e.g. BKN vs SAS): use guaranteed studio pair.
                chosenA = p.teamA;
                chosenB = p.teamB;
            }
        }

        if (!sameRgb(chosenA, ba->fill)) {
            out.overrideColorA    = chosenA;
            out.hasOverrideColorA = true;
        }
        if (!sameRgb(chosenB, bb->fill)) {
            out.overrideColorB    = chosenB;
            out.hasOverrideColorB = true;
        }
        return out;
    }

    if (!groupA.empty() && groupA != groupB) out.customCodeA = groupA;
    if (!groupB.empty() && groupA != groupB) out.customCodeB = groupB;

    ofColor colA = (colorHexA != 0u) ? liftForDarkFloor(unpackColorHex(colorHexA)) : p.teamA;
    ofColor colB = (colorHexB != 0u) ? liftForDarkFloor(unpackColorHex(colorHexB)) : p.teamB;
    if (!colorsWellSeparated(colA, colB)) {
        if (colorHexA == 0u && colorHexB != 0u) {
            const ofColor altA = (labDeltaE(p.teamB, colB) >= labDeltaE(p.teamA, colB)) ? p.teamB : p.teamA;
            if (colorsWellSeparated(altA, colB)) {
                colA = altA;
            } else {
                colA = p.teamA;
                colB = p.teamB;
            }
        } else {
            const ofColor altB = (labDeltaE(colA, p.teamB) >= labDeltaE(colA, p.teamA)) ? p.teamB : p.teamA;
            if (colorsWellSeparated(colA, altB)) {
                colB = altB;
            } else {
                colA = p.teamA;
                colB = p.teamB;
            }
        }
    }
    if (colorHexA != 0u || !sameRgb(colA, p.teamA)) {
        out.overrideColorA    = colA;
        out.hasOverrideColorA = true;
    }
    if (colorHexB != 0u || !sameRgb(colB, p.teamB)) {
        out.overrideColorB    = colB;
        out.hasOverrideColorB = true;
    }
    return out;
}

const char* teamCode(Team team, const TeamBranding& branding) {
    if (const TeamBrand* brand = branding.find(team)) return brand->code;
    if (team == Team::A) return branding.customCodeA.empty() ? "A" : branding.customCodeA.c_str();
    if (team == Team::B) return branding.customCodeB.empty() ? "B" : branding.customCodeB.c_str();
    return "?";
}

void drawTeamMarker(const glm::vec2& center, float radius, float stroke, Team team,
                    const TeamBranding& branding) {
    const Palette& p = pal();
    const ofColor fill = teamColor(team, branding);
    draw::disc(center.x + radius * 0.10f, center.y + radius * 0.18f, radius + std::max(1.2f, stroke * 0.85f),
               withAlpha(p.ink, 0.44f));
    // Dark outer separation halo keeps tightly-guarded players visually distinct.
    draw::disc(center.x, center.y, radius + std::max(1.1f, stroke * 0.85f), p.ink);
    draw::disc(center.x, center.y, radius, fill);
    draw::disc(center.x, center.y - radius * 0.24f, radius * 0.52f, withAlpha(ofColor::white, 0.10f));

    if (team == Team::A) {
        draw::ring(center.x, center.y, std::max(1.5f, radius - stroke * 0.55f),
                   withAlpha(ofColor::white, 0.88f), std::max(1.f, stroke * 0.80f));
        // Subtle center micro-diamond preserves shape distinction without jagged star spikes.
        const float d = radius * 0.28f;
        ofFill();
        ofSetColor(withAlpha(ofColor::white, 0.94f));
        ofBeginShape();
        ofVertex(center.x, center.y - d);
        ofVertex(center.x + d, center.y);
        ofVertex(center.x, center.y + d);
        ofVertex(center.x - d, center.y);
        ofEndShape(true);
        return;
    }

    if (team == Team::B) {
        draw::ring(center.x, center.y, std::max(1.5f, radius - stroke * 0.55f),
                   withAlpha(p.teamRimB, 0.90f), std::max(1.f, stroke * 0.85f));
        return;
    }

    draw::ring(center.x, center.y, std::max(1.5f, radius - stroke * 0.55f),
               withAlpha(ofColor::white, 0.50f), std::max(1.f, stroke * 0.70f));
}

ofColor withAlpha(const ofColor& c, float a01) {
    const float a = ofClamp(a01, 0.f, 1.f) * 255.f;
    return ofColor(c.r, c.g, c.b, static_cast<unsigned char>(a + 0.5f));
}

Fonts& fonts() {
    // Intentionally heap-allocated with new: ~ofTrueTypeFont touches GL textures,
    // while static objects are destroyed after the GL context tears down. Leaking a few
    // hundred bytes prevents a crash on exit.
    static Fonts* g = new Fonts();
    return *g;
}

namespace {

// Per-font bounded cache for stringWidth / getStringBoundingBox to avoid repeated FreeType layout passes at 60 fps.
struct CachedFontMetrics {
    float width        = 0.f;
    float centerOffset = 0.f;
    bool  hasWidth     = false;
    bool  hasBox       = false;
};

struct FontCacheSlot {
    const ofTrueTypeFont*                                 font = nullptr;
    std::unordered_map<std::string, CachedFontMetrics>    entries;
};

constexpr std::size_t kMaxFontSlots     = 8;
constexpr std::size_t kMaxEntriesPerFont = 512;

std::array<FontCacheSlot, kMaxFontSlots>& fontMetricsSlots() {
    static std::array<FontCacheSlot, kMaxFontSlots> slots{};
    return slots;
}

void clearFontMetricsCache() {
    for (auto& slot : fontMetricsSlots()) {
        slot.font = nullptr;
        slot.entries.clear();
    }
}

CachedFontMetrics* findOrCreateMetrics(const ofTrueTypeFont& f, const std::string& s) {
    auto& slots = fontMetricsSlots();
    FontCacheSlot* target = nullptr;
    for (auto& slot : slots) {
        if (slot.font == &f) {
            target = &slot;
            break;
        }
        if (slot.font == nullptr && target == nullptr) {
            target = &slot;
        }
    }
    if (target == nullptr) return nullptr;
    if (target->font == nullptr) {
        target->font = &f;
        target->entries.reserve(128);
    }
    if (target->entries.size() >= kMaxEntriesPerFont) {
        target->entries.clear();
    }
    return &target->entries[s];
}

const std::string& asciiCharString(char ch) {
    static const std::array<std::string, 128> kChars = []() {
        std::array<std::string, 128> a{};
        for (int i = 0; i < 128; ++i) {
            a[static_cast<std::size_t>(i)].assign(1, static_cast<char>(i));
        }
        return a;
    }();
    return kChars[static_cast<unsigned char>(ch) & 0x7Fu];
}

} // namespace

bool Fonts::load() {
    clearFontMetricsCache();
    loaded = false;

    // 28px metric value / 12px timecode -- monospace
    const std::vector<std::string> mono = {"fonts/JetBrainsMono-Medium.ttf", "fonts/JetBrainsMono-Regular.ttf",
                                           "fonts/Mono-Regular.ttf", "C:/Windows/Fonts/CascadiaMono.ttf",
                                           "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/Consolas.ttf"};
    // 12px metric name / unit -- athletic geometric sans-serif
    const std::vector<std::string> sans = {"fonts/Barlow-Medium.ttf", "fonts/Barlow-Regular.ttf",
                                           "fonts/Sans-Regular.ttf", "C:/Windows/Fonts/bahnschrift.ttf",
                                           "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"};
    // 11px section header / 13px button -- crisp semi-bold
    const std::vector<std::string> semi = {"fonts/Barlow-SemiBold.ttf", "fonts/Sans-SemiBold.ttf",
                                           "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/bahnschrift.ttf",
                                           "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"};

    // Try loading each role independently; failure of one does not block others (draw helpers fall back to bitmap).
    const bool okMono28 = loadFace(metricValue, mono, static_cast<int>(type::kMetricValue));
    const bool okMono12 = loadFace(mono12, mono, static_cast<int>(type::kTimecode));
    const bool okName12 = loadFace(name12, sans, static_cast<int>(type::kMetricName));
    const bool okSec11  = loadFace(section11, semi, static_cast<int>(type::kSection));
    const bool okBtn13  = loadFace(button13, semi, static_cast<int>(type::kButton));

    loaded = okMono28 && okMono12 && okName12 && okSec11 && okBtn13;
    if (!loaded) {
        ofLogError("Theme") << "font fallback active: mono28=" << okMono28 << " mono12=" << okMono12
                            << " name12=" << okName12 << " section11=" << okSec11 << " button13=" << okBtn13
                            << " -- missing faces will render with ofDrawBitmapString";
    }
    return loaded;
}

float textWidth(const ofTrueTypeFont& f, const std::string& s) {
    if (s.empty()) return 0.f;
    if (!f.isLoaded()) return 8.f * static_cast<float>(s.size());
    if (CachedFontMetrics* m = findOrCreateMetrics(f, s)) {
        if (!m->hasWidth) {
            m->width    = f.stringWidth(s);
            m->hasWidth = true;
        }
        return m->width;
    }
    return f.stringWidth(s);
}

namespace {

bool hasNonAscii(const std::string& s) {
    for (unsigned char c : s) {
        if (c > 0x7F) return true;
    }
    return false;
}

void bitmapLeft(const std::string& s, float x, float baseline, const ofColor& c) {
    ofSetColor(c);
    ofDrawBitmapString(s, x, baseline);
}

} // namespace

void textLeft(const ofTrueTypeFont& f, const std::string& s, float x, float baseline, const ofColor& c) {
    if (s.empty()) return;
    if (!f.isLoaded()) { bitmapLeft(s, x, baseline, c); return; }
    ofSetColor(c);
    f.drawString(s, std::round(x), std::round(baseline));
}

void textRight(const ofTrueTypeFont& f, const std::string& s, float rightX, float baseline, const ofColor& c) {
    textLeft(f, s, rightX - textWidth(f, s), baseline, c);
}

void textCenter(const ofTrueTypeFont& f, const std::string& s, float cx, float baseline, const ofColor& c) {
    textLeft(f, s, cx - textWidth(f, s) * 0.5f, baseline, c);
}

void textTracked(const ofTrueTypeFont& f, const std::string& s, float x, float baseline, float trackingPx,
                 const ofColor& c) {
    if (s.empty()) return;
    if (!f.isLoaded() || hasNonAscii(s)) {
        textLeft(f, s, x, baseline, c);
        return;
    }
    ofSetColor(c);
    float pen = x;
    const float ry = std::round(baseline);
    for (char ch : s) {
        const std::string& one = asciiCharString(ch);
        f.drawString(one, std::round(pen), ry);
        pen += textWidth(f, one) + trackingPx;
    }
}

float baselineForCenter(const ofTrueTypeFont& f, const std::string& s, float cy) {
    if (!f.isLoaded()) return cy + 4.f;
    if (CachedFontMetrics* m = findOrCreateMetrics(f, s)) {
        if (!m->hasBox) {
            const ofRectangle bb = f.getStringBoundingBox(s, 0.f, 0.f);
            m->centerOffset = bb.y + bb.height * 0.5f;
            m->hasBox       = true;
        }
        return cy - m->centerOffset;
    }
    const ofRectangle bb = f.getStringBoundingBox(s, 0.f, 0.f);
    return cy - (bb.y + bb.height * 0.5f);
}

void utf8PopBack(std::string& s) {
    if (s.empty()) return;
    std::size_t i = s.size() - 1u;
    while (i > 0u && (static_cast<unsigned char>(s[i]) & 0xC0u) == 0x80u) {
        --i;
    }
    s.erase(i);
}

std::string utf8TruncateCodepoints(const std::string& s, std::size_t maxCodepoints) {
    if (maxCodepoints < 4u) return s;
    std::size_t count = 0u;
    std::size_t cutPos = s.size();
    const std::size_t keep = maxCodepoints - 3u;
    for (std::size_t i = 0u; i < s.size();) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        std::size_t step = 1u;
        if ((ch & 0xE0u) == 0xC0u) step = 2u;
        else if ((ch & 0xF0u) == 0xE0u) step = 3u;
        else if ((ch & 0xF8u) == 0xF0u) step = 4u;
        if (i + step > s.size()) step = s.size() - i;
        if (count == keep) cutPos = i;
        ++count;
        i += step;
    }
    if (count <= maxCodepoints) return s;
    return s.substr(0u, cutPos) + "...";
}

std::string utf8FitWidth(const ofTrueTypeFont& f, const std::string& s, float maxW) {
    if (maxW <= 4.f || s.empty()) return {};
    if (textWidth(f, s) <= maxW) return s;
    const float ellW = textWidth(f, "...");
    if (ellW >= maxW) return {};
    std::string out = s;
    while (!out.empty() && textWidth(f, out) + ellW > maxW) {
        utf8PopBack(out);
    }
    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out.empty() ? std::string() : (out + "...");
}

std::string utf8TailFitWidth(const ofTrueTypeFont& f, const std::string& s, float maxW) {
    if (maxW <= 4.f || s.empty()) return {};
    if (textWidth(f, s) <= maxW) return s;
    const float ellW = textWidth(f, "...");
    if (ellW >= maxW) return {};
    std::size_t pos = 0u;
    while (pos < s.size()) {
        const unsigned char ch = static_cast<unsigned char>(s[pos]);
        std::size_t step = 1u;
        if ((ch & 0xE0u) == 0xC0u) step = 2u;
        else if ((ch & 0xF0u) == 0xE0u) step = 3u;
        else if ((ch & 0xF8u) == 0xF0u) step = 4u;
        pos = std::min(s.size(), pos + step);
        const std::string cand = "..." + s.substr(pos);
        if (textWidth(f, cand) <= maxW) return cand;
    }
    return "...";
}

std::string fmtMeters(float v) {
    if (!std::isfinite(v) || v < 0.f) return std::string(kEmDash);
    return formatV("%.1f", static_cast<double>(v));
}

std::string fmtArea(float v) {
    if (!std::isfinite(v) || v < 0.f) return std::string(kEmDash);
    return formatV("%.0f", static_cast<double>(v));
}

std::string fmtTimecode(double t, float fps) {
    if (!std::isfinite(t) || t < 0.0 || !std::isfinite(fps) || fps <= 0.f) return std::string("--:--:--");
    const long long totalFrames = std::llround(t * static_cast<double>(fps));
    const long long perSecond   = std::max<long long>(1, std::llround(static_cast<double>(fps)));
    const int frames            = static_cast<int>(totalFrames % perSecond);
    const long long totalSec    = totalFrames / perSecond;
    const int sec               = static_cast<int>(totalSec % 60);
    const long long totalMin    = totalSec / 60;
    char buf[32] = {0};
    if (totalSec >= 3600) {
        const int hr  = static_cast<int>(totalMin / 60);
        const int min = static_cast<int>(totalMin % 60);
        std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d:%02d", hr, min, sec, frames);
    } else {
        const int min = static_cast<int>(totalMin % 100);
        std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", min, sec, frames);
    }
    return std::string(buf);
}

std::string fmtMetersTimesMeters(float a, float b) {
    const std::string sa = fmtMeters(a);
    const std::string sb = fmtMeters(b);
    if (sa == kEmDash || sb == kEmDash) return std::string(kEmDash);
    return sa + " " + kTimes + " " + sb + " m";
}

} // namespace ui
} // namespace bv
