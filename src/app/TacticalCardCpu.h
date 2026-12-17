#pragma once

// TacticalCardCpu -- Headless (zero-GL) 1600x900 PNG Tactical Report Card
//                    renderer for CLI `--card` and automated verification.
//
// Renders the exact Layout::computeLayout(1600, 900) 7-panel layout and
// Theme::makePalette() colors using OpenCV anti-aliased drawing (cv::LINE_AA),
// real FrameCache video pixels, CourtModel::courtToImage() floor-projected
// Chalkboard strokes underneath player boxes, 2D court minimap (WAS stars,
// DAL shields, matchup links, What-If ghosts, Chalkboard), Matchup curve or
// Team Metrics bars, and real TacticalSegment shot timeline.

#include <string>

namespace bv {

struct CardCliOptions {
    std::string video      = "data/wasdal_seg.mp4";
    int         frame      = 1254;
    std::string outPath;            // Empty -> bin/data/exports/card_<stem>_f<frame>.png
    bool        matchup    = false; // Render Matchup Curve instead of 6 Team Metric rows
    bool        guard      = false; // Render nearest-defender dashed links & OPEN halos
    bool        demoChalk  = false; // Add court-metre tactical arrows/screen/zone strokes
    bool        demoWhatIf = false; // Displace one defender to show live What-If delta
    std::string jerseyA;            // Optional jersey filter for player A (e.g. "7")
    std::string jerseyB;            // Optional jersey filter for player B (e.g. "26")
};

// Headless CLI entry point (no GLFW / OpenGL / user32 window). Returns 0 on success.
int runTacticalCardCli(const CardCliOptions& opt);

} // namespace bv
