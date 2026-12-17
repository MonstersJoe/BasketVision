#pragma once

// Theme -- Visual design tokens (UI_SPEC §2)
//
// All values here are copied directly from UI_SPEC §2. UI code should only
// read from these tokens rather than choosing colors, font sizes, or spacing ad hoc.
//
// Conventions:
//   - Colors always use ofColor::fromHex(#RRGGBB from spec), never raw RGB tuples
//   - Font sizes are pixel heights (oF font size), without DPI scaling
//   - Number formatting always goes through fmt* to keep precision/suffixes consistent
//   - All UI text is English (UI_SPEC §9). Non-ASCII UTF-8 characters use explicit
//     escaped constants so source file encoding never affects glyph indices.

#include "ofMain.h"

#include "core/Types.h"

#include <cstdint>
#include <string>

namespace bv {
namespace ui {

// §2.1 Colors
struct Palette {
    ofColor ink;           // #0B0D11 Deep obsidian studio canvas & recessed rails
    ofColor panel;         // #12151C Primary studio panel surface
    ofColor panelElevated; // #181C26 Elevated module / modal / header surface
    ofColor rule;          // #222733 1px dividers, grid lines, rail hairlines
    ofColor ruleStrong;    // #353D4F Emphasized dividers, hover rims
    ofColor specular;      // #E6ECF8 Subtle top-edge highlight tint (used at low alpha)
    ofColor courtApron;    // #0E1016 Deep arena apron surround outside court lines
    ofColor courtLine;     // #7E776D Warm crisp architectural court lines
    ofColor courtFloor;    // #181512 Calibrated dark studio walnut hardwood base
    ofColor courtPlank;    // #1E1A16 Subtle alternating hardwood plank band
    ofColor courtPlankAlt; // #15120F Deep parquet accent plank tone
    ofColor courtKey;      // #231D18 Rich paint-key lane surface
    ofColor track;         // #1D212B Metric bar slot background
    ofColor text;          // #F0F3F8 Crisp primary studio ink & KPI numerals
    ofColor muted;         // #8890A0 Units, captions, unselected controls
    ofColor teamA;         // #4C7FE8 Team A fallback
    ofColor teamB;         // #F2713D Team B fallback
    ofColor ball;          // #F29D38 Broadcast basketball marker
    ofColor warn;          // #EAB443 Occluded, low confidence, OPEN look, What-If
    ofColor danger;        // #E05252 Error / destructive state
    ofColor videoBg;       // #08090C Pure calibrated video letterbox matte
    ofColor calibOk;       // #56CC82 Trusted calibration & open-look clearance
    ofColor calibLost;     // #E05858 Lost calibration state
    ofColor offCourtBox;   // #96A0AA Faint gray box for off-court detections
    ofColor pillBg;        // #171B24 Quiet neutral resting control fill
    ofColor pillHover;     // #212734 Neutral hover fill
    ofColor surfaceActive; // #2A3142 Elevated active segment fill
    ofColor accentUi;      // #E2E7F0 Achromatic pro-silver active indicator
    ofColor teamRimB;      // #DCE4EC High-contrast Team B token inner rim
};

Palette makePalette();               // Constructed directly from UI_SPEC §2.1 hex values
const Palette& pal();                // Process-wide read-only instance

enum class TeamMarker { Star, Shield };

struct TeamBrand {
    const char* code;
    const char* label;
    const char* logoPath;
    ofColor fill;
    ofColor outline;
    TeamMarker marker;
};

struct TeamBranding {
    const TeamBrand* a = nullptr;
    const TeamBrand* b = nullptr;
    std::string      customCodeA;
    std::string      customCodeB;
    ofColor          overrideColorA;
    ofColor          overrideColorB;
    bool             hasOverrideColorA = false;
    bool             hasOverrideColorB = false;

    // Map the current clip's team groups to verified team branding.
    const TeamBrand* find(Team team) const {
        if (team == Team::A) return a;
        if (team == Team::B) return b;
        return nullptr;
    }
};

// Sentinel representing explicit pure black (#000000) so 0u remains "unset".
inline constexpr std::uint32_t kExplicitBlackHex = 0x01000000u;

// Resolve NBA 30-team branding or custom/auto-clustered jersey colors
// (0u = unset, 0x000001..0xFFFFFF = RGB hex, kExplicitBlackHex = explicit #000000).
TeamBranding makeTeamBranding(const std::string& groupA, const std::string& groupB,
                              std::uint32_t colorHexA = 0, std::uint32_t colorHexB = 0);
const char* teamCode(Team team, const TeamBranding& branding);

inline ofColor teamColor(Team t, const TeamBranding& branding = {}) {
    if (t == Team::A && branding.hasOverrideColorA) return branding.overrideColorA;
    if (t == Team::B && branding.hasOverrideColorB) return branding.overrideColorB;
    if (const TeamBrand* brand = branding.find(t)) return brand->fill;
    const Palette& p = pal();
    switch (t) {
        case Team::A: return p.teamA;
        case Team::B: return p.teamB;
        default:      return p.muted;
    }
}

// Center, radius, and stroke width are in screen pixels.
void drawTeamMarker(const glm::vec2& center, float radius, float stroke, Team team,
                    const TeamBranding& branding);

// Modify alpha only (0..1). Used for all "4% / 10% / 45%" opacity values in UI_SPEC.
ofColor withAlpha(const ofColor& c, float a01);

// §2.2 Font sizes (pixels)
namespace type {
constexpr float kMetricValue = 28.f;   // Metric value       JetBrains Mono Medium
constexpr float kMetricName  = 12.f;   // Metric name        Barlow Medium
constexpr float kMetricUnit  = 12.f;   // Metric unit        Barlow Regular
constexpr float kOverlay     = 13.f;   // Video overlay tag  Barlow SemiBold
constexpr float kTimecode    = 12.f;   // Timecode           JetBrains Mono Regular
constexpr float kButton      = 13.f;   // Button / status    Barlow Medium
constexpr float kSection     = 11.f;   // Section title      Barlow SemiBold +0.08em
} // namespace type

// §2.2 "Section title tracking +0.08em"
constexpr float kSectionTracking = 0.08f;

// Layout constants (UI_SPEC §3 spacing / §5 metrics panel)
namespace space {
constexpr float kInset      = 16.f;   // Inner panel padding
constexpr float kBlockGap   = 12.f;   // Gap between blocks
constexpr float kValueRight = 12.f;   // Distance from value column right edge to panel right edge (= 1588 at 1600w)
} // namespace space

// Glyph constants: all non-ASCII characters use UTF-8 byte escapes
constexpr const char* kEmDash = "\xE2\x80\x94";          // em dash (U+2014)
constexpr const char* kTimes  = "\xC3\x97";              // multiplication sign (U+00D7)
constexpr const char* kMiddle = "\xC2\xB7";              // middle dot (U+00B7)
constexpr const char* kSup2   = "\xC2\xB2";              // superscript two (U+00B2)

// Fonts
//
// UI_SPEC §2.2 specifies JetBrains Mono / Barlow. Since commercial font files
// are not bundled in the repo, probe in fallback order:
//   1) fonts/JetBrainsMono-*.ttf, fonts/Barlow*.ttf      (spec fonts if placed in bin/data/fonts/)
//   2) fonts/Mono-*.ttf / fonts/Sans-*.ttf               (local mono/sans substitutes)
//   3) C:/Windows/Fonts/consola.ttf / segoeui.ttf        (Windows system fonts)
//   4) Fall back to ofDrawBitmapString + ofLogError if all fail
// Role mapping: metricValue/mono12 use mono; section/name/unit/button use sans.
struct Fonts {
    ofTrueTypeFont metricValue;   // 28 mono
    ofTrueTypeFont mono12;        // 12 mono
    ofTrueTypeFont section11;     // 11 sans semi-bold
    ofTrueTypeFont name12;        // 12 sans
    ofTrueTypeFont button13;      // 13 sans semi-bold

    bool loaded = false;

    // Must be called with an active GL context (ofTrueTypeFont allocates textures).
    bool load();
};

Fonts& fonts();   // Process-wide singleton (heap-allocated, never destroyed to avoid freeing GL textures after context teardown)

// Text drawing (baseline coordinates, downward +y)
//
// All helpers include bitmap fallback, so callers do not need to check isLoaded().
float textWidth(const ofTrueTypeFont& f, const std::string& s);

void textLeft(const ofTrueTypeFont& f, const std::string& s, float x, float baseline, const ofColor& c);
void textRight(const ofTrueTypeFont& f, const std::string& s, float rightX, float baseline, const ofColor& c);
void textCenter(const ofTrueTypeFont& f, const std::string& s, float cx, float baseline, const ofColor& c);

// Manual tracking (UI_SPEC §2.2 section headers +0.08em). Falls back to plain draw for non-ASCII text.
void textTracked(const ofTrueTypeFont& f, const std::string& s, float x, float baseline, float trackingPx,
                 const ofColor& c);

// Return the baseline y that vertically centers the ink bounds of s around cy.
float baselineForCenter(const ofTrueTypeFont& f, const std::string& s, float cy);

void        utf8PopBack(std::string& s);
std::string utf8TruncateCodepoints(const std::string& s, std::size_t maxCodepoints);
std::string utf8FitWidth(const ofTrueTypeFont& f, const std::string& s, float maxW);
std::string utf8TailFitWidth(const ofTrueTypeFont& f, const std::string& s, float maxW);

// §2.2 Number formatting (single source of truth)
std::string fmtMeters(float v);                       // "12.4"; invalid -> em dash
std::string fmtArea(float v);                         // "68" (m^2 unit is drawn separately in unit column)
std::string fmtTimecode(double t, float fps);         // "00:42:13" (MM:SS:FF)
std::string fmtMetersTimesMeters(float a, float b);   // "14.0 x 15.0 m"

} // namespace ui
} // namespace bv
