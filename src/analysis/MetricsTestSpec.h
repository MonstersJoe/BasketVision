#pragma once

// Shared FIBA court parameters for self-test and stress-test.
//
// The official core/CourtSpec.h initializes all 8 numeric fields to 0 (must be
// loaded from courts/*.json), so tests cannot rely on CourtSpec{} defaults and
// must explicitly construct a complete, self-consistent specification.

#include "core/CourtSpec.h"

namespace bv {

inline CourtSpec fibaCourtSpec() {
    CourtSpec s;
    s.length             = 28.0f;
    s.width              = 15.0f;
    s.paintWidth         = 4.9f;
    s.paintDepth         = 5.8f;
    s.threeRadius        = 6.75f;
    s.cornerThreeDist    = 0.9f;
    s.rimToBaseline      = 1.575f;
    s.centerCircleRadius = 1.8f;
    s.restrictedRadius   = 1.25f;
    s.name               = "FIBA (self-test)";
    return s;
}

} // namespace bv
