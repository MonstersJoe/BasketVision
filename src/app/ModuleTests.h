#pragma once

// ModuleTests -- Unified CLI entry point for all module self-tests.
//
// Each module has its own *SelfTest.h/.cpp, which previously lacked a unified
// entry point. To make Table 2/3 metrics in the report reproducible from a
// single command, this provides a common test runner:
//
//     MiniProject.exe --test            # Run all fast module tests (no GL required)
//     MiniProject.exe --test tracker    # Run a single module section
//     MiniProject.exe --test framecache # Run Stage 0 FrameCache self-test
//
// Pure computation with no GL or window dependencies; the caller (main.cpp)
// decides where to write the report.

#include <string>
#include <vector>

namespace bv {

struct ModuleTestLine {
    std::string module;   // "Tracker" / "MetricEngine" / ...
    std::string id;       // "T-01"
    std::string title;
    std::string detail;
    bool        pass = false;
};

// Runs the given test section; "all" runs all sections.
bool runModuleTests(const std::string& section, std::vector<ModuleTestLine>& out,
                    std::string& reportText);

} // namespace bv
