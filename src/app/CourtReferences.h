#pragma once

// CourtReferences -- Per-frame floor reference homographies & camera FOV polygon.
//
// Coordinates:
//   - Homography `h[9]` maps court metres [0, length] x [0, width] -> image pixels.
//   - computeCameraFootprint() returns visible floor polygon vertices in court metres.

#include "app/Pipeline.h"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace bv {

struct CourtReference {
    double       c2i[9]{};       // court (m) -> image (px), row-major
    double       i2c[9]{};       // image (px) -> court (m), row-major
    float        kpRmsPx    = 0.f;
    int          heldFrames = 0;
    std::uint8_t valid      = 0;
    std::uint8_t trusted    = 0;
    std::uint8_t calibrated = 0;
    std::uint8_t modeCode   = 0; // 0=reference, 1=cutaway
    std::uint8_t reasonCode = 0; // 0=ok, 1=floor-reference, 2=midcourt-reference, 3=cutaway

    bool       setCourtToImage(const double h[9]);
    glm::vec2  imageToCourt(const glm::vec2& px) const;
    glm::vec2  courtToImage(const glm::vec2& m) const;
    bool       applyTo(CourtModel& dst) const;
    CalibState toCalibState() const;
};

struct CourtReferenceTable {
    static constexpr std::int32_t kAbsentSlot  = -1;
    static constexpr std::int32_t kCutawaySlot = -2;

    std::vector<CourtReference> calibrated;  // Dense calibrated entries (cutaways share cutawayRef)
    std::vector<std::int32_t>   slotOfFrame; // Per-frame index into calibrated, kCutawaySlot, or kAbsentSlot
    CourtReference              cutawayRef{};
    std::size_t                 count = 0;

    CourtReferenceTable() {
        cutawayRef.valid      = 0;
        cutawayRef.trusted    = 0;
        cutawayRef.calibrated = 0;
        cutawayRef.modeCode   = 1;
        cutawayRef.reasonCode = 3;
    }

    bool        empty() const { return count == 0; }
    std::size_t size() const { return count; }
    void        clear() { calibrated.clear(); slotOfFrame.clear(); count = 0; }

    void resize(int n, std::size_t reserveCalibrated = 0) {
        const std::size_t sz = n > 0 ? static_cast<std::size_t>(n) : 0;
        calibrated.clear();
        if (reserveCalibrated > 0) calibrated.reserve(reserveCalibrated);
        slotOfFrame.assign(sz, kAbsentSlot);
        count = 0;
    }

    bool has(int idx) const {
        return idx >= 0 && static_cast<std::size_t>(idx) < slotOfFrame.size() &&
               slotOfFrame[static_cast<std::size_t>(idx)] != kAbsentSlot;
    }

    void setCutaway(int idx) {
        if (idx < 0 || static_cast<std::size_t>(idx) >= slotOfFrame.size()) return;
        const std::size_t i = static_cast<std::size_t>(idx);
        if (slotOfFrame[i] == kAbsentSlot) ++count;
        slotOfFrame[i] = kCutawaySlot;
    }

    void set(int idx, CourtReference&& ref) {
        if (idx < 0 || static_cast<std::size_t>(idx) >= slotOfFrame.size()) return;
        const std::size_t i = static_cast<std::size_t>(idx);
        if (!ref.calibrated && !ref.valid && !ref.trusted && ref.modeCode == 1 && ref.reasonCode == 3 &&
            ref.heldFrames == 0 && ref.kpRmsPx == 0.f) {
            setCutaway(idx);
            return;
        }
        const std::int32_t cur = slotOfFrame[i];
        if (cur >= 0) {
            calibrated[static_cast<std::size_t>(cur)] = std::move(ref);
        } else {
            if (cur == kAbsentSlot) ++count;
            slotOfFrame[i] = static_cast<std::int32_t>(calibrated.size());
            calibrated.push_back(std::move(ref));
        }
    }

    const CourtReference* find(int idx) const {
        if (idx < 0 || static_cast<std::size_t>(idx) >= slotOfFrame.size()) return nullptr;
        const std::int32_t slot = slotOfFrame[static_cast<std::size_t>(idx)];
        if (slot >= 0) return &calibrated[static_cast<std::size_t>(slot)];
        if (slot == kCutawaySlot) return &cutawayRef;
        return nullptr;
    }
};

// Homography sanity check directly from a row-major 3x3 court->image double array.
bool checkCalibH(const double h[9], int fw, int fh, const CourtSpec& spec, std::string& why);

// Homography sanity check on a 3x3 cv::Mat (court metres -> source image pixels).
bool checkCalib(const cv::Mat& courtToImage, int fw, int fh, const CourtSpec& spec, std::string& why);

// Load reference floor homographies matching the current clip and court specification.
CourtReferenceTable loadCourtReferences(const std::string& path, const FrameCache& cache,
                                        const CourtSpec& spec);

// Compute the visible court floor polygon (metres) clipped to [0, width-1] x [0, height-1].
std::vector<glm::vec2> computeCameraFootprint(const CourtReferenceTable& refs, const CourtSpec& spec,
                                              int width, int height, float courtMarginM, int frameIndex);

} // namespace bv
