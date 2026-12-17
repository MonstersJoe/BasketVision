#pragma once

// Probe -- Diagnostic and figure-generation utility (headless, no UI).
//
// Uses (addresses the three open issues in HANDOFF S7):
//   * Draw projected court lines back onto the image for visual inspection
//     of calibration accuracy;
//   * Project each detection box foot point into court metres and export CSV
//     to distinguish audience false positives from projection drift;
//   * --calibdbg runs single-frame calibration and renders H0 (keypoint solve)
//     and refined H in distinct colors to evaluate N-M refinement;
//   * Also generates report figures (Fig. 2 calibration, Fig. 4 foot vs centroid).
//
// Headless execution: creates no window and uses no GL.

#include <string>

namespace bv {

struct ProbeOptions {
    std::string video;                       // Video path (relative to bin/data or absolute)
    int         start = 0;                   // Start frame index
    int         count = 1;                   // Number of frames to analyze (<= 0 means until end)
    int         every = 1;                   // Write an overlay PNG every N frames (0 = disabled)
    bool        csv   = true;                // Write per-detection detail CSV
    std::string outDir;                      // Output directory (relative to bin/data or absolute)
    std::string prefix = "probe";            // Output filename prefix
    bool        calibDbg = false;            // true = single-frame calibration debug (runs only start)
    bool        teamPatch = false;           // true = single-frame team torso montage (runs only start)
    bool        calibPng  = false;           // true = treat video path as a single PNG for calibration
};

// Returns 0 on success; logs reason via ofLogError on failure.
int runProbe(const ProbeOptions& opt);

// Ablation study (report Table 4): runs multiple configs on the same frame range and prints a table.
struct AblationOptions {
    std::string video;
    int         start = 800;
    int         count = 200;
};
int runAblation(const AblationOptions& opt);

} // namespace bv
