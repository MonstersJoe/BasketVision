#include "CourtSpec.h"

#include "ofFileUtils.h"
#include "ofJson.h"
#include "ofLog.h"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace bv {
namespace {

// Full-circle segment count (128 segments ~= 2.8 deg/segment). Arcs scale proportionally so they never collapse to a chord.
constexpr int   kCircleSegments = 128;
constexpr float kTwoPi          = 6.28318530718f;

// Avoid M_PI since MSVC does not define it by default.
constexpr float kPi = 3.14159265359f;

int arcSegments(float sweepRad) {
    const int n = static_cast<int>(std::ceil(std::fabs(sweepRad) / (kTwoPi / static_cast<float>(kCircleSegments))));
    return std::max(8, n);
}

// Sample an arc including both endpoints a0 and a1 (n+1 points total).
std::vector<glm::vec2> arcPoints(glm::vec2 c, float r, float a0, float a1) {
    const int n = arcSegments(a1 - a0);
    std::vector<glm::vec2> pts;
    pts.reserve(static_cast<std::size_t>(n) + 1);
    for (int i = 0; i <= n; ++i) {
        const float a = a0 + (a1 - a0) * (static_cast<float>(i) / static_cast<float>(n));
        pts.push_back({c.x + r * std::cos(a), c.y + r * std::sin(a)});
    }
    return pts;
}

void push(std::vector<ofPolyline>& out, const std::vector<glm::vec2>& pts) {
    if (pts.size() < 2) return;
    ofPolyline pl;
    for (const auto& p : pts) pl.addVertex(p.x, p.y, 0.f);
    out.push_back(std::move(pl));
}

// Rotate 180 deg around court center: (x, y) -> (L - x, W - y).
// The court is centrally symmetric, so both ends share the same geometry helper to avoid mirrored-formula bugs.
std::vector<glm::vec2> rot180(std::vector<glm::vec2> pts, float L, float W) {
    for (auto& p : pts) p = {L - p.x, W - p.y};
    return pts;
}

} // namespace

glm::vec2 CourtSpec::hoopCenter(bool farEnd) const {
    return {farEnd ? length - rimToBaseline : rimToBaseline, halfWidth()};
}

std::string CourtSpec::validationError() const {
    std::ostringstream os;
    auto pos = [&os](const char* key, float v) {
        if (!(std::isfinite(v) && v > 0.f)) os << key << " must be finite and > 0 (got " << v << "); ";
    };
    pos("length", length);
    pos("width", width);
    pos("paintWidth", paintWidth);
    pos("paintDepth", paintDepth);
    pos("threeRadius", threeRadius);
    pos("cornerThreeDist", cornerThreeDist);
    pos("rimToBaseline", rimToBaseline);
    pos("centerCircleRadius", centerCircleRadius);
    pos("restrictedAreaRadius", restrictedRadius);

    // Cross-field checks are only meaningful when both overall dimensions are finite and positive.
    if (std::isfinite(length) && length > 0.f && std::isfinite(width) && width > 0.f) {
        if (!(paintWidth < width))
            os << "paintWidth (" << paintWidth << ") must be < width (" << width << "); ";
        if (!(paintDepth < halfLength()))
            os << "paintDepth (" << paintDepth << ") must be < length/2 (" << halfLength() << "); ";
        if (!(cornerThreeDist < halfWidth()))
            os << "cornerThreeDist (" << cornerThreeDist << ") must be < width/2 (" << halfWidth() << "); ";
        if (!(rimToBaseline < halfLength()))
            os << "rimToBaseline (" << rimToBaseline << ") must be < length/2 (" << halfLength() << "); ";
        if (!(rimToBaseline < paintDepth))
            os << "rimToBaseline (" << rimToBaseline << ") must be < paintDepth (" << paintDepth << "); ";
        if (!(threeRadius > halfWidth() - cornerThreeDist))
            os << "threeRadius (" << threeRadius << ") must be > width/2 - cornerThreeDist ("
               << (halfWidth() - cornerThreeDist) << "), otherwise the arc cannot meet the corner line; ";
        if (!(rimToBaseline + threeRadius < halfLength()))
            os << "rimToBaseline + threeRadius (" << (rimToBaseline + threeRadius)
               << ") must be < length/2 (" << halfLength() << "); ";
        if (!(centerCircleRadius <= halfWidth()))
            os << "centerCircleRadius (" << centerCircleRadius << ") must be <= width/2 (" << halfWidth() << "); ";
        if (!(restrictedRadius <= 0.5f * paintWidth))
            os << "restrictedAreaRadius (" << restrictedRadius << ") must be <= paintWidth/2 ("
               << (0.5f * paintWidth) << "); ";
        if (!(rimToBaseline + restrictedRadius <= paintDepth))
            os << "rimToBaseline + restrictedAreaRadius (" << (rimToBaseline + restrictedRadius)
               << ") must be <= paintDepth (" << paintDepth << "); ";
    }
    return os.str();
}

bool CourtSpec::loadFromJson(const std::string& jsonPath) {
    ofFile file(jsonPath);
    if (!file.exists()) {
        ofLogError("CourtSpec") << "json not found: " << jsonPath;
        return false;
    }
    const ofBuffer buf = ofBufferFromFile(jsonPath);
    if (buf.size() == 0) {
        ofLogError("CourtSpec") << "json is empty: " << jsonPath;
        return false;
    }
    // Strip optional UTF-8 BOM (common from Windows Notepad) to avoid parse failure.
    std::string text = buf.getText();
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB
        && static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
    // allow_exceptions = false: returns a discarded JSON value on error without throwing.
    const ofJson j = ofJson::parse(text, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        ofLogError("CourtSpec") << "json parse error (not a JSON object): " << jsonPath;
        return false;
    }

    CourtSpec s;   // Parse into a temporary object so failures leave *this untouched.
    bool ok = true;

    auto readNumber = [&](const char* key, float& dst, bool required) -> bool {
        const auto it = j.find(key);
        if (it == j.end()) {
            if (required) {
                ofLogError("CourtSpec") << "missing key \"" << key << "\" in " << jsonPath;
                return false;
            }
            return true;   // Missing optional key -> keep default value
        }
        if (!it->is_number()) {
            ofLogError("CourtSpec") << "key \"" << key << "\" must be a number in " << jsonPath;
            return false;
        }
        dst = it->get<float>();
        return true;
    };

    try {
        ok = readNumber("length", s.length, true) && ok;
        ok = readNumber("width", s.width, true) && ok;
        ok = readNumber("paintWidth", s.paintWidth, true) && ok;
        ok = readNumber("paintDepth", s.paintDepth, true) && ok;
        ok = readNumber("threeRadius", s.threeRadius, true) && ok;
        ok = readNumber("cornerThreeDist", s.cornerThreeDist, true) && ok;
        ok = readNumber("rimToBaseline", s.rimToBaseline, true) && ok;
        ok = readNumber("centerCircleRadius", s.centerCircleRadius, true) && ok;
        ok = readNumber("restrictedAreaRadius", s.restrictedRadius, false) && ok;
    } catch (const std::exception& e) {
        ofLogError("CourtSpec") << "exception while reading " << jsonPath << ": " << e.what();
        return false;
    }

    if (!ok) return false;

    if (const auto it = j.find("name"); it != j.end() && it->is_string()) {
        s.name = it->get<std::string>();
    }

    const std::string err = s.validationError();
    if (!err.empty()) {
        ofLogError("CourtSpec") << "invalid spec in " << jsonPath << ": " << err;
        return false;
    }

    *this = s;
    ofLogNotice("CourtSpec") << "loaded " << (name.empty() ? std::string("(unnamed)") : name) << " from " << jsonPath
                             << " : " << length << " x " << width << " m, paint " << paintWidth << " x " << paintDepth
                             << " m, three " << threeRadius << " m, corner " << cornerThreeDist
                             << " m, rim " << rimToBaseline << " m, circle " << centerCircleRadius << " m";
    return true;
}

void buildCourtLines(const CourtSpec& spec, std::vector<ofPolyline>& out) {
    out.clear();

    const std::string err = spec.validationError();
    if (!err.empty()) {
        ofLogError("CourtSpec") << "buildCourtLines: spec is not usable: " << err;
        return;
    }

    const float L  = spec.length;
    const float W  = spec.width;
    const float cx = spec.halfLength();
    const float cy = spec.halfWidth();

    push(out, {{0.f, 0.f}, {0.f, W}});
    push(out, {{L, 0.f}, {L, W}});
    push(out, {{0.f, 0.f}, {L, 0.f}});
    push(out, {{0.f, W}, {L, W}});

    push(out, {{cx, 0.f}, {cx, W}});

    const float y0 = cy - 0.5f * spec.paintWidth;
    const float y1 = cy + 0.5f * spec.paintWidth;
    std::vector<glm::vec2> paint = {{0.f, y0}, {spec.paintDepth, y0}, {spec.paintDepth, y1}, {0.f, y1}};
    paint.push_back(paint.front());   // Explicit closure
    push(out, paint);
    push(out, rot180(paint, L, W));

    const std::vector<glm::vec2> ft = arcPoints({spec.paintDepth, cy}, spec.centerCircleRadius, 0.f, kTwoPi);
    push(out, ft);
    push(out, rot180(ft, L, W));

    const std::vector<glm::vec2> ra = arcPoints({spec.rimToBaseline, cy}, spec.restrictedRadius, -0.5f * kPi, 0.5f * kPi);
    push(out, ra);
    push(out, rot180(ra, L, W));

    push(out, arcPoints({cx, cy}, spec.centerCircleRadius, 0.f, kTwoPi));

    // Arc center = rim center; intersection with corner line y = cornerThreeDist:
    //   dY = cy - cornerThreeDist (perpendicular distance), dX = sqrt(R^2 - dY^2), x = rim + dX,
    //   half-sweep angle a = atan2(dY, dX), sweeping from -a to +a.
    const float dY = cy - spec.cornerThreeDist;
    const float dX = std::sqrt(std::max(0.f, spec.threeRadius * spec.threeRadius - dY * dY));
    const float xj = spec.rimToBaseline + dX;
    const float a  = std::atan2(dY, dX);
    const glm::vec2 hoop = spec.hoopCenter(false);

    std::vector<glm::vec2> three;
    three.push_back({0.f, spec.cornerThreeDist});   // Start on baseline
    three.push_back({xj, spec.cornerThreeDist});    // Corner line end = arc start
    const int n = arcSegments(2.f * a);
    three.reserve(static_cast<std::size_t>(n) + 3);
    for (int i = 1; i <= n; ++i) {
        const float th = -a + 2.f * a * (static_cast<float>(i) / static_cast<float>(n));
        three.push_back({hoop.x + spec.threeRadius * std::cos(th), hoop.y + spec.threeRadius * std::sin(th)});
    }
    // Last arc point equals (xj, W - cornerThreeDist), the start of the top corner line; do not duplicate
    three.push_back({0.f, W - spec.cornerThreeDist});
    push(out, three);
    push(out, rot180(three, L, W));
}

} // namespace bv
