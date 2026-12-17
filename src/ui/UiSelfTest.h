#pragma once

// UiSelfTest -- UI skeleton self-test suite (--selftest)
//
//   U-01 Layout::compute(1600, 900) rectangles match UI_SPEC §3 (+/-2 px)
//   U-02 Scaling to 1280x720 preserves proportions with zero overlap
//   U-03 Metric value right edge stays fixed when 9.9 -> 12.4 (monospaced right-align)
//   U-04 valid=false renders an em dash instead of "0.0"
//   U-05 Minimap player dots map to accurate screen positions (court m -> screen px)
//   U-06 Changing attack direction preserves full-court and selected half-court coords
//   U-07 Short misses retain identical marker pixels and remain clickable; trails/area require opt-in
//
// U-01..U-06 are pure CPU checks (Theme provides deterministic monospaced fallback widths
// when GL font textures are unavailable); U-07 allocates an ofFbo and runs when an active
// OpenGL context is present.

#include <string>
#include <vector>

namespace bv {
namespace ui {

class MinimapView;
class SyntheticScene;

struct TestResult {
    std::string id;
    std::string title;
    bool        pass = false;
    std::string detail;
};

class UiSelfTest {
public:
    static std::vector<TestResult> run(const SyntheticScene& scene, const MinimapView& minimap,
                                       bool hasGlContext = true);
    static std::string             format(const std::vector<TestResult>& results, const std::string& timestamp);
    // Headless fallback when no Win32/OpenGL window station is available: runs U-01..U-06,
    // writes bin/data/ui_selftest.txt, prints the report, and returns 0 on full pass.
    static int                     runHeadless();
};

} // namespace ui
} // namespace bv
