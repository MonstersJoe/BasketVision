#pragma once

// TacticalSelfTest -- Headless (zero-GL) end-to-end integration tests for
// Phase 3 Hybrid Tactical Analyzer (T-030..T-035) on real wasdal_seg.mp4
// footage plus GL-free UI layout/geometry/SidePanel invariants.

#include "app/ModuleTests.h"

#include <vector>

namespace bv {

std::vector<ModuleTestLine> runTacticalSelfTest();

} // namespace bv
