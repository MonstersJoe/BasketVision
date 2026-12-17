#include "app/JsonSaxUtil.h"
#include "app/PipelineInternal.h"
#include "app/ResultsIo.h"
#include "core/PathUtil.h"

#include "ofFileUtils.h"
#include "ofLog.h"
#include "ofMath.h"
#include "ofUtils.h"

#include <cstdlib>
#include <filesystem>

namespace bv {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::string toLowerAscii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
        else out.push_back(c);
    }
    return out;
}

std::string trimSourceInput(std::string_view sv) {
    while (!sv.empty() && static_cast<unsigned char>(sv.front()) <= 0x20u) sv.remove_prefix(1);
    while (!sv.empty() && static_cast<unsigned char>(sv.back()) <= 0x20u) sv.remove_suffix(1);
    if (sv.size() >= 2 && ((sv.front() == '"' && sv.back() == '"') ||
                           (sv.front() == '\'' && sv.back() == '\''))) {
        sv.remove_prefix(1);
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

std::string baseNameOfPath(std::string_view sv) {
    const std::size_t sep = sv.find_last_of("/\\");
    return (sep == std::string_view::npos) ? std::string(sv) : std::string(sv.substr(sep + 1));
}

std::string stemOfBaseName(std::string_view name) {
    const std::size_t dot = name.find_last_of('.');
    if (dot == std::string_view::npos || dot == 0) return std::string(name);
    return std::string(name.substr(0, dot));
}

bool isHttpUrl(std::string_view sv) {
    const std::string low = toLowerAscii(sv.substr(0, std::min<std::size_t>(sv.size(), 8)));
    return low.rfind("http://", 0) == 0 || low.rfind("https://", 0) == 0;
}

bool isAbsolutePath(std::string_view p) {
    if (p.size() > 1 && p[1] == ':') return true;
    return !p.empty() && (p[0] == '/' || p[0] == '\\');
}

std::string resolveAssetPath(const std::string& p) {
    if (p.empty()) return p;
    return isAbsolutePath(p) ? p : ofToDataPath(p, true);
}

bool regularFileExists(const std::string& p) {
    if (p.empty()) return false;
    std::filesystem::path fsPath;
    std::error_code ec;
    return pathutil::resolveExistingFsPath(p, fsPath) &&
           std::filesystem::is_regular_file(fsPath, ec) && !ec;
}

// Must match bv::ui::kExplicitBlackHex in src/ui/Theme.h (sentinel for explicit #000000 so 0 remains unset).
constexpr std::uint32_t kExplicitBlackHex = 0x01000000u;

std::uint32_t parseColorHexString(std::string_view sv) {
    if (sv.empty()) return 0u;
    if (sv.front() == '#') sv.remove_prefix(1);
    else if (sv.size() >= 2 && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) sv.remove_prefix(2);
    if (sv.size() != 6) return 0u;
    std::uint32_t val = 0u;
    for (char c : sv) {
        std::uint32_t d = 0u;
        if (c >= '0' && c <= '9') d = static_cast<std::uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<std::uint32_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<std::uint32_t>(10 + (c - 'A'));
        else return 0u;
        val = (val << 4) | d;
    }
    // Preserve explicit "#000000" black jerseys with sentinel bit 24 so 0 remains "unset".
    return (val == 0u) ? kExplicitBlackHex : val;
}

std::uint32_t parseColorHexInt(std::int64_t val) {
    if (val == 0) return 0u;
    if (val == static_cast<std::int64_t>(kExplicitBlackHex)) return kExplicitBlackHex;
    if (val < 0 || val > 0xFFFFFFLL) return 0u;
    return static_cast<std::uint32_t>(val);
}

class MatchMetaSax final : public sax::FastSaxHandler {
public:
    MatchMetadata meta;

    bool string_val(std::string_view val) override {
        if (skipDepth_ > 0) return true;
        if (state_ == State::Root) {
            if (key_ == "title") meta.title.assign(val.data(), val.size());
            else if (key_ == "video") meta.video.assign(val.data(), val.size());
            else if (key_ == "teamA") meta.teamA.assign(val.data(), val.size());
            else if (key_ == "teamB") meta.teamB.assign(val.data(), val.size());
            else if (key_ == "teamAColorHex" || key_ == "teamAColor") meta.teamAColorHex = parseColorHexString(val);
            else if (key_ == "teamBColorHex" || key_ == "teamBColor") meta.teamBColorHex = parseColorHexString(val);
            else if (key_ == "courtSpec") meta.courtSpec.assign(val.data(), val.size());
        } else if (state_ == State::QuarterObj && key_ == "name") {
            curQuarter_.name.assign(val.data(), val.size());
        }
        return true;
    }

    bool number_integer(std::int64_t val) override { return handleInt(val); }
    bool number_unsigned(std::uint64_t val) override {
        const std::int64_t iv = val > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                                    ? std::numeric_limits<std::int64_t>::max()
                                    : static_cast<std::int64_t>(val);
        return handleInt(iv);
    }
    bool number_float(double val) override { return handleInt(sax::safeDoubleToInt64(val)); }

    bool start_object() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        switch (state_) {
            case State::Initial: state_ = State::Root; return true;
            case State::QuartersArr:
                curQuarter_ = MatchQuarter{};
                state_ = State::QuarterObj;
                return true;
            case State::ShotsArr:
                curShot_ = MatchShot{};
                state_ = State::ShotObj;
                return true;
            default:
                skipDepth_ = 1;
                return true;
        }
    }

    bool end_object() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        switch (state_) {
            case State::Root: state_ = State::Done; return true;
            case State::QuarterObj:
                if (!curQuarter_.name.empty() && curQuarter_.endFrame >= curQuarter_.startFrame) {
                    meta.quarters.push_back(std::move(curQuarter_));
                }
                state_ = State::QuartersArr;
                return true;
            case State::ShotObj:
                if (curShot_.endFrame >= curShot_.startFrame) {
                    meta.shots.push_back(curShot_);
                }
                state_ = State::ShotsArr;
                return true;
            default:
                return true;
        }
    }

    bool key(std::string_view val) override {
        if (skipDepth_ > 0) return true;
        key_.assign(val.data(), val.size());
        return true;
    }

    bool start_array() override {
        if (skipDepth_ > 0) { ++skipDepth_; return true; }
        if (state_ == State::Root) {
            if (key_ == "quarters") { state_ = State::QuartersArr; return true; }
            if (key_ == "shots")    { state_ = State::ShotsArr; return true; }
            skipDepth_ = 1;
            return true;
        }
        if (state_ == State::ShotsArr) {
            shotPairIdx_ = 0;
            curShot_ = MatchShot{};
            state_ = State::ShotPairArr;
            return true;
        }
        skipDepth_ = 1;
        return true;
    }

    bool end_array() override {
        if (skipDepth_ > 0) { --skipDepth_; return true; }
        switch (state_) {
            case State::QuartersArr: state_ = State::Root; return true;
            case State::ShotsArr:    state_ = State::Root; return true;
            case State::ShotPairArr:
                if (shotPairIdx_ == 2 && curShot_.endFrame >= curShot_.startFrame) {
                    meta.shots.push_back(curShot_);
                }
                state_ = State::ShotsArr;
                return true;
            default:
                return true;
        }
    }

private:
    enum class State { Initial, Root, QuartersArr, QuarterObj, ShotsArr, ShotObj, ShotPairArr, Done };

    bool handleInt(std::int64_t val) {
        if (skipDepth_ > 0) return true;
        const int iv = sax::clampToInt(val);
        switch (state_) {
            case State::Root:
                if (key_ == "schemaVersion") meta.schemaVersion = iv;
                else if (key_ == "q3StartFrame") meta.q3StartFrame = iv;
                else if (key_ == "teamAColorHex" || key_ == "teamAColor") {
                    meta.teamAColorHex = parseColorHexInt(val);
                } else if (key_ == "teamBColorHex" || key_ == "teamBColor") {
                    meta.teamBColorHex = parseColorHexInt(val);
                }
                break;
            case State::QuarterObj:
                if (key_ == "startFrame") curQuarter_.startFrame = iv;
                else if (key_ == "endFrame") curQuarter_.endFrame = iv;
                break;
            case State::ShotObj:
                if (key_ == "startFrame") curShot_.startFrame = iv;
                else if (key_ == "endFrame") curShot_.endFrame = iv;
                break;
            case State::ShotPairArr:
                if (shotPairIdx_ == 0) curShot_.startFrame = iv;
                else if (shotPairIdx_ == 1) curShot_.endFrame = iv;
                ++shotPairIdx_;
                break;
            default:
                break;
        }
        return true;
    }

    State        state_ = State::Initial;
    int          skipDepth_ = 0;
    std::string  key_;
    MatchQuarter curQuarter_{};
    MatchShot    curShot_{};
    int          shotPairIdx_ = 0;
};

bool loadMatchMetadataFile(const std::string& path, MatchMetadata& out) {
    out = MatchMetadata{};
    std::string raw;
    if (!sax::readJsonFileBytes(path, raw)) return false;
    MatchMetaSax sax;
    if (!sax::parseJson(raw, sax)) return false;
    out = std::move(sax.meta);
    return true;
}

class QuickMetaSax final : public sax::FastSaxHandler {
public:
    int         frames = 0;
    double      fps    = 0.0;
    std::string src;
    bool number_integer(std::int64_t val) override { return handleNum(static_cast<double>(val), val); }
    bool number_unsigned(std::uint64_t val) override {
        return handleNum(static_cast<double>(val), static_cast<std::int64_t>(val));
    }
    bool number_float(double val) override { return handleNum(val, sax::safeDoubleToInt64(val)); }
    bool string_val(std::string_view val) override {
        if (depth_ == 1 && key_ == "src") src.assign(val.data(), val.size());
        return true;
    }
    bool start_object() override { ++depth_; return true; }
    bool end_object() override { --depth_; return true; }
    bool key(std::string_view v) override { if (depth_ == 1) key_.assign(v.data(), v.size()); return true; }
private:
    bool handleNum(double d, std::int64_t i) {
        if (depth_ == 1) {
            if (key_ == "frames") frames = sax::clampToInt(i);
            else if (key_ == "fps") fps = d;
        }
        return true;
    }
    int depth_ = 0;
    std::string key_;
};

bool sameCourtSpec(const CourtSpec& a, const CourtSpec& b) {
    return !a.name.empty() && a.name == b.name &&
           std::abs(a.length - b.length) <= 1e-3f &&
           std::abs(a.width - b.width) <= 1e-3f;
}

} // namespace

std::string Pipeline::resolveCourtKeypointModel(const std::string& configuredPath) {
    const std::string raw = configuredPath.empty() ? std::string("models/court_keypoints.onnx") : configuredPath;
    const std::string base = baseNameOfPath(raw);
    if (toLowerAscii(base) != "court_keypoints.onnx") {
        // Explicit non-default override: preserve verbatim.
        return raw;
    }

    const std::string prefix = raw.substr(0, raw.size() - base.size());
    static constexpr const char* kCandidates[3] = {
        "court_keypoints_v3.onnx",
        "court_keypoints_v2.onnx",
        "court_keypoints.onnx",
    };
    for (const char* name : kCandidates) {
        const std::string cand = prefix + name;
        if (regularFileExists(resolveAssetPath(cand))) {
            return cand;
        }
    }
    return raw;
}

std::string Pipeline::resolvedKeypointModel() const {
    return impl_->cfg.keypointOnnx;
}

void Pipeline::setDirectionSpans(const std::vector<DirectionSpan>& spans) {
    std::lock_guard<std::mutex> lk(directionMutex_);
    directionSpans_ = spans;
}

bool Pipeline::teamAAttacksPositiveXAt(int frameIndex) const {
    {
        std::lock_guard<std::mutex> lk(directionMutex_);
        if (const auto locked = TacticalAnalyzer::queryTeamAAttacksPositiveX(directionSpans_, frameIndex)) {
            return *locked;
        }
    }
    const int q3Start = impl_->matchMeta.q3StartFrame;
    return (q3Start <= 0 || frameIndex < q3Start);
}

bool Pipeline::metricEngineFlagForTeamAAt(int frameIndex) const {
    return TacticalAnalyzer::metricEngineFlagForAttackDir(teamAAttacksPositiveXAt(frameIndex));
}

Pipeline::Pipeline() : impl_(new Impl) {
    static std::atomic<std::uint64_t> sNextOwnerId{1};
    impl_->ownerId = sNextOwnerId.fetch_add(1, std::memory_order_relaxed);
}
Pipeline::~Pipeline() {
    stopBackground();
    if (impl_) {
        std::lock_guard<std::mutex> lk(impl_->resMutex);
        impl_->flushJerseySidecarLocked();
    }
}

bool Pipeline::init(const PipelineConfig& cfg) {
    stopBackground();
    Impl& d = *impl_;
    d.cfg = cfg;
    d.cfg.keypointOnnx = resolveCourtKeypointModel(cfg.keypointOnnx);
    {
        std::lock_guard<std::mutex> dlk(directionMutex_);
        directionSpans_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(d.stage1Mutex);
        d.activeCourtJson       = cfg.courtJson;
        d.genericDetectorLoaded = false;
        d.footLocatorChecked    = false;
        d.calibratorLoaded      = false;
        d.basketballModelChecked = false;
        d.basketballDetector.reset();
        d.calib.reset();
        d.orb.release();
    }

    const std::string specPath = resolveAssetPath(cfg.courtJson);
    if (!d.spec.loadFromJson(specPath)) {
        ofLogError("Pipeline") << "Failed to load court spec: " << specPath;
        return false;
    }
    if (!d.spec.isUsable()) {
        ofLogError("Pipeline") << "Invalid court spec: " << d.spec.validationError();
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(d.courtModelMutex);
        d.courtModel = CourtModel();
        d.courtModel.setSpec(d.spec);
        d.courtModelGen.fetch_add(1, std::memory_order_release);
    }

    // Soft-check Stage 1 ONNX assets: warn if absent so cached Stage 2 replay still succeeds
    // without Stage 1 weights, while live Stage 1 execution validates strictly when invoked.
    const std::string personPath = resolveAssetPath(d.cfg.personOnnx);
    if (!regularFileExists(personPath)) {
        ofLogWarning("Pipeline") << "Stage 1 person ONNX model not found (deferred; Stage 2 replay still available): "
                                 << d.cfg.personOnnx;
    }
    const std::string kpPath = resolveAssetPath(d.cfg.keypointOnnx);
    if (!regularFileExists(kpPath)) {
        ofLogWarning("Pipeline") << "Stage 1 keypoint ONNX model not found (deferred; Stage 2 replay still available): "
                                 << d.cfg.keypointOnnx;
    }

    d.metrics.reset(new MetricEngine(d.spec));

    // Tracker parameters: players in wide-angle views are only 40-80 px tall and yolov8n scores
    // typically fall in 0.3-0.5; ByteTrack's default highScore=0.5 would prevent half the players from spawning tracks.
    TrackerConfig tc;
    tc.highScore = cfg.trackHighScore;
    tc.lowScore  = cfg.trackLowScore;
    tc.nInit     = cfg.trackNInit;
    tc.iouGate   = cfg.trackIouGate;
    // Occlusion threshold: the tracker's default 0.30 (30% overlap) occurs constantly in basketball,
    // causing the metric layer to discard everyone in a crowded paint and display "--" for all 6 metrics.
    // Raising it to 0.55 marks only players who are genuinely stacked together.
    tc.occludedIou = cfg.occludedIou;
    if (!d.tracker.setConfig(tc)) {
        ofLogWarning("Pipeline") << "Tracker config rejected; falling back to defaults";
    }
    d.tracker.reset();
    ofLogNotice("Pipeline") << "init ok: spec=" << d.spec.name
                            << " (" << d.spec.length << "x" << d.spec.width << " m)"
                            << " kpModel=" << d.cfg.keypointOnnx;
    return true;
}

bool Pipeline::openVideo(const std::string& videoPath, bool allowBuild) {
    Impl& d = *impl_;
    stopBackground();
    const std::string cacheRootAbs = ofToDataPath(d.cfg.cacheRoot, true);
    const std::string exactCacheDir = FrameCache::cacheDirFor(cacheRootAbs, videoPath);
    d.clipId.clear();
    d.requestedCacheDir       = exactCacheDir;
    d.resolvedFromSourceAlias = false;

    std::string cacheDir = exactCacheDir;
    bool cacheOpened = false;
    {
        std::filesystem::path exactFs;
        std::error_code ec;
        if (pathutil::resolveExistingFsPath(exactCacheDir, exactFs) &&
            std::filesystem::is_regular_file(exactFs / "meta.json", ec) && !ec) {
            cacheOpened = d.cache.open(exactCacheDir);
            if (cacheOpened) {
                d.clipId = FrameCache::clipIdFromVideo(videoPath);
                ofLogNotice("Pipeline") << "Cache hit: " << exactCacheDir
                                        << " (" << d.cache.frameCount() << " frames)";
            }
        }
    }
    if (!cacheOpened) {
        if (const auto aliased = findCachedClipForSource(cacheRootAbs, videoPath)) {
            const std::string aliasDir = FrameCache::cacheDirFor(cacheRootAbs, aliased->videoPath);
            if (d.cache.open(aliasDir)) {
                cacheDir                  = d.cache.cacheDir();
                d.clipId                  = aliased->clipId;
                d.resolvedFromSourceAlias = true;
                cacheOpened               = true;
                ofLogNotice("Pipeline") << "Cache hit via source match: " << videoPath
                                        << " -> " << cacheDir
                                        << " (" << d.cache.frameCount() << " frames)";
            }
        }
    }
    if (!cacheOpened) {
        if (d.cache.open(exactCacheDir)) {
            cacheDir    = d.cache.cacheDir();
            d.clipId    = FrameCache::clipIdFromVideo(videoPath);
            cacheOpened = true;
            ofLogNotice("Pipeline") << "Cache hit: " << cacheDir
                                    << " (" << d.cache.frameCount() << " frames)";
        } else {
            if (!allowBuild) {
                ofLogError("Pipeline") << "No frame cache available and rebuild disallowed: " << exactCacheDir;
                return false;
            }
            std::string buildSource = videoPath;
            if (!regularFileExists(buildSource)) {
                const std::string dataFallback = resolveAssetPath(videoPath);
                if (regularFileExists(dataFallback)) {
                    buildSource = dataFallback;
                }
            }
            ofLogNotice("Pipeline") << "Decoding video into cache: " << buildSource;
            if (!d.cache.build(buildSource, exactCacheDir)) {
                ofLogError("Pipeline") << "Video decode failed: " << buildSource;
                return false;
            }
            cacheDir = d.cache.cacheDir();
            d.clipId = FrameCache::clipIdFromVideo(videoPath);
        }
    }
    if (d.cache.fps() > 0.f) {
        const double nominalDt = 1.0 / static_cast<double>(d.cache.fps());
        if (std::isfinite(nominalDt) && nominalDt > 1e-4) {
            TrackerConfig tc = d.tracker.config();
            tc.nominalDtSec = nominalDt;
            if (!d.tracker.setConfig(tc)) {
                ofLogWarning("Pipeline") << "Failed to update tracker nominalDtSec=" << nominalDt;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(d.resMutex);
        d.flushJerseySidecarLocked();
        d.jerseyCacheFile.clear();
        d.jerseyCacheKey = 0;
        d.results.clear();
        d.have.clear();
        d.resolvedBalls.clear();
        d.playerOnlyResults = false;
        d.binaryFullGame = false;
        d.whiteJerseyTeam = Team::Unknown;
        d.replayIdentityValid = false;
        ++d.jerseyCacheVersion;
        ++d.resultsVersion;
    }
    d.analysed.store(0);
    d.wasDalClip = (d.clipId == "wasdal_seg");
    d.matchMeta = MatchMetadata{};

    if (!d.wasDalClip) {
        const std::string matchPath = cacheDir + "/match.json";
        if (loadMatchMetadataFile(matchPath, d.matchMeta)) {
            ofLogNotice("Pipeline") << "Loaded match manifest: " << matchPath
                                    << " (" << d.matchMeta.teamA << " vs " << d.matchMeta.teamB
                                    << ", quarters=" << d.matchMeta.quarters.size()
                                    << ", shots=" << d.matchMeta.shots.size() << ")";
        }
    }

    // Switch court spec dynamically when a ClipBundle specifies a custom spec (e.g. FIBA vs NBA),
    // and invalidate any cached Stage 1 CourtCalibrator so ensureCalibrator() reloads the active spec.
    std::string desiredSpecRel =
        (!d.wasDalClip && !d.matchMeta.courtSpec.empty()) ? d.matchMeta.courtSpec : d.cfg.courtJson;
    if (!desiredSpecRel.empty()) {
        auto tryLoadSpec = [](const std::string& rel, CourtSpec& outSpec) -> bool {
            const std::string path = resolveAssetPath(rel);
            return outSpec.loadFromJson(path) && outSpec.isUsable();
        };
        CourtSpec loadedSpec;
        if (!tryLoadSpec(desiredSpecRel, loadedSpec)) {
            if (!d.wasDalClip && !d.matchMeta.courtSpec.empty() && desiredSpecRel != d.cfg.courtJson) {
                ofLogWarning("Pipeline") << "Invalid match.json courtSpec '" << d.matchMeta.courtSpec
                                         << "'; falling back to " << d.cfg.courtJson;
                desiredSpecRel = d.cfg.courtJson;
                if (desiredSpecRel.empty() || !tryLoadSpec(desiredSpecRel, loadedSpec)) {
                    desiredSpecRel.clear();
                }
            } else {
                desiredSpecRel.clear();
            }
        }
        if (!desiredSpecRel.empty()) {
            const bool specDiffers = !sameCourtSpec(loadedSpec, d.spec);
            if (specDiffers) {
                d.spec = loadedSpec;
                d.metrics.reset(new MetricEngine(d.spec));
            }
            std::lock_guard<std::mutex> lk(d.stage1Mutex);
            if (specDiffers || desiredSpecRel != d.activeCourtJson) {
                d.activeCourtJson  = desiredSpecRel;
                d.calibratorLoaded = false;
                d.calib.reset();
            }
        }
    }

    if (d.wasDalClip) {
        d.courtReferences = !d.cfg.wasdalCourtReference.empty()
            ? loadCourtReferences(d.cfg.wasdalCourtReference, d.cache, d.spec)
            : CourtReferenceTable{};
        d.replayEntities = !d.courtReferences.empty() && !d.cfg.wasdalReplayEntities.empty()
            ? loadReplayEntities(d.cfg.wasdalReplayEntities, d.cache, d.spec)
            : ReplayEntities{};
    } else {
        const std::string binCalPath = cacheDir + "/calib.bvbin";
        const std::string binEntPath = cacheDir + "/entities.bvbin";
        d.courtReferences = loadCourtReferences(binCalPath, d.cache, d.spec);
        d.replayEntities  = loadReplayEntities(binEntPath, d.cache, d.spec);
    }
    if (!d.courtReferences.empty()) {
        ofLogNotice("Pipeline") << "Court reference calibration covers " << d.courtReferences.size() << " frames";
    }
    {
        std::lock_guard<std::mutex> lk(d.stage1Mutex);
        d.basketballModelChecked = false;
        d.basketballDetector.reset();
    }
    reset();
    {
        std::lock_guard<std::mutex> lk(d.courtModelMutex);
        if (!sameCourtSpec(d.courtModel.spec(), d.spec)) {
            d.courtModel = CourtModel();
            d.courtModel.setSpec(d.spec);
        } else {
            d.courtModel.copyCalibrationFrom(CourtModel{});
        }
        d.refCourtLruClock_ = 0;
        for (auto& slot : d.refCourtLru_) {
            slot.frameIndex = -1;
            slot.stamp      = 0;
            slot.model.copyCalibrationFrom(CourtModel{});
        }
        d.courtModelGen.fetch_add(1, std::memory_order_release);
    }
    return true;
}

void Pipeline::reset() {
    Impl& d = *impl_;
    d.tracker.reset();
    d.calibValid = false;
    d.trusted    = false;
    d.calibReason = "init";
    d.anchorFeatures = {};
    d.anchorFrame = -1;
    d.heldFrames = 0;
    d.motionShift = 0.0;
    d.motionScale = 1.0;
    d.samples.clear();
    d.haveCenters = false;
    d.states.clear();
    d.sinceTeam = 999;
    d.frameNo    = 0;
    d.lastFrame = -999;
    d.lastMotionFrame = -999;
    d.needsCalib = true;
    if (d.metrics) d.metrics->resetDistance();
    {
        std::lock_guard<std::mutex> lk(d.resMutex);
        d.resolvedBalls.clear();
    }
    {
        std::lock_guard<std::mutex> dlk(directionMutex_);
        directionSpans_.clear();
    }
}

bool Pipeline::analyseFrame(int frameIndex, FrameResult& out) {
    Impl& d = *impl_;
    out = FrameResult();
    if (!d.cache.isOpen()) return false;
    if (d.courtReferences.empty() && !d.ensureCalibrator()) return false;
    if (d.wasDalClip) d.ensureBasketballDetector();
    const bool useBasketballDetector = d.wasDalClip && d.basketballDetector;
    if (!useBasketballDetector && !d.ensureGenericDetector()) return false;

    ofPixels& px = d.analyseScratchPixels;
    if (!d.cache.readFrame(frameIndex, px)) return false;

    // Non-consecutive frame index invalidates tracker state; also force immediate recalibration on the
    // next step so seeking does not flash CALIB LOST for up to calibEveryFrames frames.
    if (d.lastFrame >= 0 && frameIndex != d.lastFrame + 1) {
        d.tracker.reset();
        d.anchorFeatures = {};
        d.anchorFrame = -1;
        d.calibValid = false;
        d.calibReason = "seek";
        d.needsCalib = true;
    }
    d.lastFrame = frameIndex;

    // Detection (detect first, calibrate, then exclude clearly off-court boxes before tracking)
    Detector& playerDetector = useBasketballDetector ? *d.basketballDetector : d.detector;
    std::vector<Detection> fullFrameReferees;
    if (useBasketballDetector && d.cfg.localRescan) {
        DetectorConfig refCfg = playerDetector.config();
        refCfg.classId = d.cfg.ebardRefereeClassId;
        refCfg.conf = d.cfg.ebardRefereeConf;
        refCfg.requireBestClass = false;
        playerDetector.detectMulti(px, playerDetector.config(), refCfg, out.dets, fullFrameReferees);
    } else {
        out.dets = playerDetector.detect(px);
    }
    // Camera matching must mask out moving people such as referees; fetch generic person boxes only when needed for floor features.
    std::optional<std::vector<Detection>> cameraOccluders;
    const auto motionOccluders = [&]() -> const std::vector<Detection>& {
        if (!useBasketballDetector) return out.dets;
        if (!cameraOccluders) {
            if (d.ensureGenericDetector()) cameraOccluders = d.detector.detect(px);
            else cameraOccluders.emplace();
        }
        return *cameraOccluders;
    };
    const double t = d.cache.fps() > 0.f
                         ? static_cast<double>(frameIndex) / static_cast<double>(d.cache.fps())
                         : static_cast<double>(frameIndex) / 30.0;

    // Projection (Rule 1 + Rule 3): skip automatic calibration when a floor reference exists
    const CourtReference* reference = d.courtReferences.find(frameIndex);
    const bool hasReference = (reference != nullptr);
    CourtModel projectionSnapshot;
    projectionSnapshot.setSpec(d.spec);
    if (hasReference) {
        if (reference->calibrated) reference->applyTo(projectionSnapshot);
        std::lock_guard<std::mutex> lk(d.courtModelMutex);
        d.courtModel.copyCalibrationFrom(projectionSnapshot);
    } else {
        if (!d.updateCalibrationForFrame(frameIndex, px, motionOccluders)) {
            out = FrameResult();
            return false;
        }
        std::lock_guard<std::mutex> lk(d.courtModelMutex);
        projectionSnapshot = d.courtModel;
    }
    const CourtModel& projection = projectionSnapshot;
    const bool project = hasReference ? (reference->trusted != 0 && reference->calibrated != 0)
                                      : (d.calibValid && d.trusted && projection.isCalibrated());

    if (project && useBasketballDetector && d.cfg.localRescan) {
        d.rescanMissedRegions(playerDetector, px, projection, fullFrameReferees, out.dets);
    }

    // When calibrated, filter out detections whose foot points are clearly off-court before tracking.
    // Otherwise spectators spawn new tracks every second, wasting CPU and degrading tracking quality.
    std::vector<Detection> forTrack;
    if (project && d.cfg.filterBeforeTrack) {
        const float poolMargin = d.cfg.courtMarginM * 2.0f;
        forTrack.reserve(out.dets.size());
        for (const Detection& det : out.dets) {
            const glm::vec2 m = projection.imageToCourt(footPoint(det.box));
            if (insideCourt(d.spec, m, poolMargin)) forTrack.push_back(det);
        }
    } else {
        forTrack = out.dets;
    }

    std::vector<Track> tracks = d.tracker.update(forTrack, t);

    out.frame.frameIndex = frameIndex;
    out.frame.timeSec = t;
    out.detections = static_cast<int>(out.dets.size());

    for (const auto& tr : tracks) {
        Track q = tr;
        q.footPx = footPoint(tr.box);
        q.courtM = glm::vec2(kNaN, kNaN);
        if (project && q.visible) {
            const glm::vec2 m = projection.imageToCourt(q.footPx);
            if (std::isfinite(m.x) && std::isfinite(m.y)) q.courtM = m;
        }
        out.frame.tracks.push_back(q);
    }

    // Pre-estimate shoe positions for visible, unoccluded tracks in the court and buffer zone so new tracks are not rejected by box-bottom jitter.
    std::vector<Track*> edgePlayers;
    if (project) d.ensureFootLocator();
    if (useBasketballDetector && project && d.feet.loaded()) {
        const float margin = d.cfg.courtMarginM;
        for (Track& q : out.frame.tracks) {
            if (q.visible && !q.occluded && insideCourt(d.spec, q.courtM, 2.f * margin)) {
                edgePlayers.push_back(&q);
            }
        }
        d.refineShoePositions(projection, px, edgePlayers, margin);
    }

    // Player identity pool (geometry, appearance, quota, stability gates + foot refinement)
    d.assignTeamIdentities(px, t, project, useBasketballDetector, projection, edgePlayers, out);

    // Opposing offensive directions synchronized with DirectionLock / q3StartFrame (ADR-0012).
    const bool metricFlagA = metricEngineFlagForTeamAAt(frameIndex);
    out.metricsA = d.metrics->team(out.frame, Team::A, metricFlagA);
    out.metricsB = d.metrics->team(out.frame, Team::B, !metricFlagA);

    out.calib.valid          = d.calibValid;
    out.calib.trusted        = d.calibValid && d.trusted;
    out.calib.reason         = d.calibReason;
    out.calib.mode           = d.calibMode;
    out.calib.score          = d.calibScore;
    out.calib.visThreshold   = d.visThr;
    out.calib.kpRmsPx        = d.kpRms;
    out.calib.lowConfidence  = d.lowConf;
    out.calib.motionShiftPx  = d.motionShift;
    out.calib.heldFrames     = d.heldFrames;
    if (hasReference) out.calib = reference->toCalibState();
    out.ok = true;
    return true;
}

bool Pipeline::startBackground(int from, int to, const std::string& resultsPath) {
    Impl& d = *impl_;
    stopBackground();
    const int n = d.cache.frameCount();
    if (n <= 0) {
        ofLogError("Pipeline") << "startBackground: no frame cache";
        return false;
    }
    if (d.courtReferences.empty() && !d.ensureCalibrator()) return false;
    if (d.wasDalClip) d.ensureBasketballDetector();
    if (!(d.wasDalClip && d.basketballDetector) && !d.ensureGenericDetector()) return false;
    from = std::max(0, from);
    to   = (to <= 0 || to > n) ? n : to;
    if (to <= from) {
        ofLogError("Pipeline") << "startBackground: empty range [" << from << "," << to << ")";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(d.resMutex);
        d.results.assign(static_cast<std::size_t>(n), FrameResult());
        d.have.assign(static_cast<std::size_t>(n), 0);
        d.resolvedBalls.clear();
        d.playerOnlyResults = d.wasDalClip && d.basketballDetector;
        d.whiteJerseyTeam = d.playerOnlyResults ? Team::A : Team::Unknown;
        d.replayIdentityValid = false;
        ++d.jerseyCacheVersion;
        ++d.resultsVersion;
    }
    d.runFrom.store(from);
    d.runTo.store(to);
    d.analysed.store(0);
    d.stopFlag.store(false);
    d.busy.store(true);
    reset();

    d.worker = std::thread([this, from, to, resultsPath]() {
        Impl& in = *impl_;
        for (int i = from; i < to; ++i) {
            if (in.stopFlag.load()) break;
            FrameResult r;
            if (analyseFrame(i, r)) {
                std::lock_guard<std::mutex> lk(in.resMutex);
                if (i >= 0 && i < static_cast<int>(in.results.size())) {
                    in.results[static_cast<std::size_t>(i)] = std::move(r);
                    in.have[static_cast<std::size_t>(i)] = 1;
                    in.onBackgroundFrameStoredLocked(i);
                }
            }
            in.analysed.store(i - from + 1);
        }
        if (!in.stopFlag.load() && !resultsPath.empty()) saveResults(resultsPath);
        in.busy.store(false);
    });
    return true;
}

void Pipeline::Impl::stopWarmup() {
    if (warmupWorker.joinable()) {
        warmupStop.store(true);
        warmupWorker.join();
    }
    warmupStop.store(false);
}

void Pipeline::startReplayWarmup() {
    Impl& d = *impl_;
    d.stopWarmup();
    const int total = d.cache.frameCount();
    if (total <= 0 || d.busy.load() || d.binaryFullGame) return;
    d.warmupStop.store(false);
    d.warmupWorker = std::thread([this, total]() {
        Impl& in = *impl_;
        FrameTracks scratch;
        for (int i = 0; i < total; ++i) {
            if (in.warmupStop.load(std::memory_order_relaxed)) break;
            replayTracksAt(i, scratch);
            if ((i & 7) == 7) std::this_thread::yield();
        }
    });
}

void Pipeline::stopBackground() {
    Impl& d = *impl_;
    d.stopWarmup();
    if (d.worker.joinable()) {
        d.stopFlag.store(true);
        d.worker.join();
    }
    d.stopFlag.store(false);
    d.busy.store(false);
}

bool Pipeline::analysing() const { return impl_->busy.load(); }

float Pipeline::progress() const {
    const Impl& d = *impl_;
    const int span = d.runTo.load() - d.runFrom.load();
    if (span <= 0) return 0.f;
    return ofClamp(static_cast<float>(d.analysed.load()) / static_cast<float>(span), 0.f, 1.f);
}

int Pipeline::analysedCount() const { return impl_->analysed.load(); }

bool Pipeline::resultAt(int frameIndex, FrameResult& out) const {
    const Impl& d = *impl_;
    bool needLazyMetrics = false;
    CourtSpec specCopy;
    {
        std::lock_guard<std::mutex> lk(d.resMutex);
        if (frameIndex < 0 || frameIndex >= static_cast<int>(d.have.size())) return false;
        if (!d.have[static_cast<std::size_t>(frameIndex)]) return false;
        out = d.results[static_cast<std::size_t>(frameIndex)];
        if (d.binaryFullGame && out.calib.trusted && !out.metricsA.valid && !out.metricsB.valid) {
            needLazyMetrics = true;
            specCopy        = d.spec;
        }
    }
    if (needLazyMetrics) {
        const float distA = out.metricsA.distanceCovered;
        const float distB = out.metricsB.distanceCovered;
        const bool metricFlagA = metricEngineFlagForTeamAAt(frameIndex);
        MetricEngine eng(specCopy);
        out.metricsA = eng.team(out.frame, Team::A, metricFlagA);
        out.metricsB = eng.team(out.frame, Team::B, !metricFlagA);
        out.metricsA.distanceCovered = distA;
        out.metricsB.distanceCovered = distB;
    }
    return true;
}

bool Pipeline::hasResultAt(int frameIndex) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    if (frameIndex < 0 || frameIndex >= static_cast<int>(d.have.size())) return false;
    return d.have[static_cast<std::size_t>(frameIndex)] != 0;
}

bool Pipeline::replayFrameMetaAt(int frameIndex, bool& outTrusted,
                                 double& outTimeSec, int& outHeldFrames) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    if (frameIndex < 0 || frameIndex >= static_cast<int>(d.have.size()) ||
        !d.have[static_cast<std::size_t>(frameIndex)]) {
        return false;
    }
    const FrameResult& r = d.results[static_cast<std::size_t>(frameIndex)];
    outTrusted    = r.calib.trusted && r.calib.valid;
    outTimeSec    = r.frame.timeSec;
    outHeldFrames = r.calib.heldFrames;
    return true;
}

bool Pipeline::hasResults() const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    for (char c : d.have) if (c) return true;
    return false;
}

bool Pipeline::saveResults(const std::string& path) const {
    const Impl& d = *impl_;
    const ReplayTeamCodes teams = sourceTeamCodes();
    std::lock_guard<std::mutex> lk(d.resMutex);
    return saveTracksJson(path, d.cache, d.spec, teams, d.playerOnlyResults, d.results, d.have);
}

bool Pipeline::loadResults(const std::string& path, ReplayTeamCodes* teams) {
    Impl& d = *impl_;
    stopBackground();
    if (teams) *teams = {};

    std::string effectivePath = path;
    if (d.resolvedFromSourceAlias && d.cache.isOpen() && !d.requestedCacheDir.empty()) {
        const std::string reqJson = d.requestedCacheDir + "/tracks.json";
        const std::string reqBin  = d.requestedCacheDir + "/tracks.bvbin";
        if (path == reqJson || path == reqBin) {
            std::filesystem::path probeFs;
            std::error_code ec;
            if (!pathutil::resolveExistingFsPath(path, probeFs) ||
                !std::filesystem::is_regular_file(probeFs, ec) || ec) {
                effectivePath = resultsPathFor(d.cache.cacheDir());
            }
        }
    }

    const int n = d.cache.frameCount();

    std::uint64_t reprojKey = 0;
    if (d.wasDalClip && !d.courtReferences.empty()) {
        std::filesystem::path trkFs, refFs, entFs;
        sax::FileFingerprint trkFp, refFp, entFp;
        if (sax::resolveExistingInputFile(effectivePath, trkFs, &trkFp) &&
            sax::isCacheableSourcePath(trkFs, trkFp.size)) {
            if (!d.cfg.wasdalCourtReference.empty()) {
                sax::resolveExistingInputFile(d.cfg.wasdalCourtReference, refFs, &refFp);
            }
            if (!d.cfg.wasdalReplayEntities.empty()) {
                sax::resolveExistingInputFile(d.cfg.wasdalReplayEntities, entFs, &entFp);
            }
            struct ReprojKeyBlob {
                std::uint64_t trkSz, trkMt, refSz, refMt, entSz, entMt;
                int w, h, frames, q3Start, hasEnt, wasDal;
                float fps, courtL, courtW, paintW, paintD, threeR, cornerD, rimB, marginM;
                char teamA[16], teamB[16];
            } kb{};
            kb.trkSz   = trkFp.size;
            kb.trkMt   = trkFp.mtimeTicks;
            kb.refSz   = refFp.size;
            kb.refMt   = refFp.mtimeTicks;
            kb.entSz   = entFp.size;
            kb.entMt   = entFp.mtimeTicks;
            kb.w       = d.cache.width();
            kb.h       = d.cache.height();
            kb.frames  = n;
            kb.q3Start = d.matchMeta.q3StartFrame;
            kb.hasEnt  = d.replayEntities.trackHash.empty() ? 0 : 1;
            kb.wasDal  = d.wasDalClip ? 1 : 0;
            kb.fps     = d.cache.fps();
            kb.courtL  = d.spec.length;
            kb.courtW  = d.spec.width;
            kb.paintW  = d.spec.paintWidth;
            kb.paintD  = d.spec.paintDepth;
            kb.threeR  = d.spec.threeRadius;
            kb.cornerD = d.spec.cornerThreeDist;
            kb.rimB    = d.spec.rimToBaseline;
            kb.marginM = d.cfg.courtMarginM;
            std::memcpy(kb.teamA, d.matchMeta.teamA.data(), std::min<std::size_t>(d.matchMeta.teamA.size(), 15u));
            std::memcpy(kb.teamB, d.matchMeta.teamB.data(), std::min<std::size_t>(d.matchMeta.teamB.size(), 15u));
            reprojKey = sax::fnv1a64(&kb, sizeof(kb));

            ReprojectedCacheState snap;
            if (tryLoadReprojectedCache(effectivePath, reprojKey, n, d.cache.width(), d.cache.height(), snap)) {
                {
                    std::lock_guard<std::mutex> cmLk(d.courtModelMutex);
                    if (!sameCourtSpec(d.courtModel.spec(), d.spec)) {
                        d.courtModel = CourtModel();
                        d.courtModel.setSpec(d.spec);
                    } else {
                        d.courtModel.copyCalibrationFrom(CourtModel{});
                    }
                    d.courtModelGen.fetch_add(1, std::memory_order_release);
                }
                ReplayTeamCodes resultTeams;
                if (snap.hasTeamCodes) resultTeams = snap.teams;
                if (resultTeams.a.empty() && !d.matchMeta.teamA.empty()) resultTeams.a = d.matchMeta.teamA;
                if (resultTeams.b.empty() && !d.matchMeta.teamB.empty()) resultTeams.b = d.matchMeta.teamB;
                {
                    std::lock_guard<std::mutex> lk(d.resMutex);
                    d.flushJerseySidecarLocked();
                    d.jerseyCacheFile.clear();
                    d.jerseyCacheKey = 0;
                    d.results = std::move(snap.results);
                    d.have = std::move(snap.have);
                    d.resolvedBalls.clear();
                    d.binaryFullGame = false;
                    d.playerOnlyResults = snap.playerOnly;
                    d.whiteJerseyTeam = snap.whiteJerseyTeam;
                    d.replayIdentityValid = snap.replayIdentityValid;
                    ++d.jerseyCacheVersion;
                    ++d.resultsVersion;
                    if (d.playerOnlyResults && d.whiteJerseyTeam != Team::Unknown) {
                        d.loadJerseySidecarLocked(effectivePath);
                    }
                }
                setDirectionSpans(snap.directionSpans);
                d.runFrom.store(0);
                d.runTo.store(n);
                d.analysed.store(snap.loadedFrames);
                if (snap.loadedFrames > 0 && teams) *teams = resultTeams;
                ofLogNotice("Pipeline") << "Loaded analysis results (reproj mmap): " << effectivePath
                                        << " (" << snap.loadedFrames << "/" << n << " frames)";
                return snap.loadedFrames > 0;
            }
        }
    }

    const bool wantHash = d.wasDalClip && !d.replayEntities.trackHash.empty();
    LoadedTracksPayload payload;
    if (!loadTracksAuto(effectivePath, n, d.cache.width(), d.cache.height(), wantHash, payload)) {
        return false;
    }

    {
        std::lock_guard<std::mutex> cmLk(d.courtModelMutex);
        if (!sameCourtSpec(d.courtModel.spec(), d.spec)) {
            d.courtModel = CourtModel();
            d.courtModel.setSpec(d.spec);
        } else {
            d.courtModel.copyCalibrationFrom(CourtModel{});
        }
        d.courtModelGen.fetch_add(1, std::memory_order_release);
    }
    std::vector<DirectionSpan> inferredSpans;
    ReplayTeamCodes resultTeams;
    {
        std::lock_guard<std::mutex> lk(d.resMutex);
        d.flushJerseySidecarLocked();
        d.jerseyCacheFile.clear();
        d.jerseyCacheKey = 0;
        d.results = std::move(payload.results);
        d.have = std::move(payload.have);
        d.resolvedBalls.clear();
        d.binaryFullGame = payload.isBinary;
        d.playerOnlyResults = payload.isBinary ? payload.playerOnly : (d.wasDalClip && payload.playerOnly);
        d.whiteJerseyTeam = Team::Unknown;
        d.replayIdentityValid = false;
        ++d.jerseyCacheVersion;
        ++d.resultsVersion;

        if (payload.hasTeamCodes) resultTeams = payload.teams;
        if (resultTeams.a.empty() && !d.matchMeta.teamA.empty()) resultTeams.a = d.matchMeta.teamA;
        if (resultTeams.b.empty() && !d.matchMeta.teamB.empty()) resultTeams.b = d.matchMeta.teamB;

        const float clipFps = (d.cache.fps() > 0.f) ? d.cache.fps() : 30.f;
        const double invFps = 1.0 / static_cast<double>(clipFps);
        const int q3Start   = d.matchMeta.q3StartFrame;
        SegmentBuildOptions dirOpts;
        dirOpts.q3StartFrame = q3Start;

        auto inferSpansLocked = [&]() -> std::vector<DirectionSpan> {
            std::vector<FrameSummary> summaries(static_cast<std::size_t>(std::max(0, n)));
            const std::size_t haveSz = d.have.size();
            const std::size_t ballSz = d.replayEntities.balls.size();
            for (int idx = 0; idx < n; ++idx) {
                const std::size_t ui = static_cast<std::size_t>(idx);
                if (ui < haveSz && d.have[ui]) {
                    const FrameResult& fr = d.results[ui];
                    const ReplayBall* ballPtr = (ui < ballSz && d.replayEntities.balls[ui].has_value())
                                                    ? &(*d.replayEntities.balls[ui])
                                                    : nullptr;
                    summaries[ui] = TacticalAnalyzer::summarizeFrame(
                        fr.frame, fr.calib.trusted && fr.calib.valid, d.spec, 1.1f, ballPtr);
                } else {
                    FrameSummary empty;
                    empty.frameIndex   = idx;
                    empty.timeSec      = static_cast<double>(idx) * invFps;
                    empty.calibTrusted = false;
                    summaries[ui]      = empty;
                }
            }
            return TacticalAnalyzer(d.spec).inferDirectionSpans(summaries, clipFps, dirOpts);
        };

        auto metricFlagForFrame = [&](int idx) -> bool {
            const bool aPos = TacticalAnalyzer::queryTeamAAttacksPositiveX(inferredSpans, idx)
                                  .value_or(q3Start <= 0 || idx < q3Start);
            return TacticalAnalyzer::metricEngineFlagForAttackDir(aPos);
        };

        if (payload.isBinary) {
            d.replayIdentityValid = (!d.replayEntities.trackHash.empty() && d.replayEntities.trackHash == "BVTRK001");
            for (int idx = 0; idx < n; ++idx) {
                if (!d.have[static_cast<std::size_t>(idx)]) continue;
                FrameResult& fr = d.results[static_cast<std::size_t>(idx)];
                if (const CourtReference* ref = d.courtReferences.find(idx)) {
                    fr.calib = ref->toCalibState();
                }
                if (d.replayIdentityValid && fr.calib.trusted) {
                    for (Track& player : fr.frame.tracks) {
                        if (player.onCourt && (player.visible || player.replayEstimated)) {
                            d.replayEntities.applyIdentity(idx, player);
                        }
                    }
                }
            }
            inferredSpans = inferSpansLocked();
            MetricEngine metrics(d.spec);
            for (int idx = 0; idx < n; ++idx) {
                if (!d.have[static_cast<std::size_t>(idx)]) continue;
                FrameResult& fr = d.results[static_cast<std::size_t>(idx)];
                // Binary full-game load computes only cross-frame distanceCovered here (zero hull allocs);
                // per-frame convex hulls & spacing are computed on demand by resultAt() / Stage 2 display metrics.
                const bool metricFlagA = metricFlagForFrame(idx);
                fr.metricsA.distanceCovered = metrics.stepDistance(fr.frame, Team::A, metricFlagA);
                fr.metricsB.distanceCovered = metrics.stepDistance(fr.frame, Team::B, !metricFlagA);
            }
        } else {
            if (d.playerOnlyResults && resultTeams.a == "WAS" && resultTeams.b == "DAL") {
                d.whiteJerseyTeam = Team::A;
                if (!d.replayEntities.trackHash.empty()) {
                    d.replayIdentityValid = (d.replayEntities.trackHash == payload.trackHash);
                    if (!d.replayIdentityValid) ofLogWarning("Replay") << "jersey data belongs to a different tracker cache";
                }
            } else if (d.playerOnlyResults && resultTeams.a == "DAL" && resultTeams.b == "WAS") {
                d.whiteJerseyTeam = Team::B;
            }

            int corrected = 0;
            if (!d.courtReferences.empty()) {
                for (int idx = 0; idx < n; ++idx) {
                    if (!d.have[static_cast<std::size_t>(idx)]) continue;
                    const CourtReference* reference = d.courtReferences.find(idx);
                    if (!reference) continue;
                    FrameResult& frame = d.results[static_cast<std::size_t>(idx)];
                    // Legacy caches still store image-space foot points; preserve player identity and raw observations while reprojecting uniformly.
                    frame.calib = reference->toCalibState();
                    for (Track& player : frame.frame.tracks) {
                        if (!frame.calib.trusted) {
                            player.courtM = {kNaN, kNaN};
                            player.onCourt = false;
                            player.team = Team::Unknown;
                        } else if (player.visible) {
                            if (d.replayIdentityValid && !player.onCourt) {
                                if (const glm::vec2* shoe = d.replayEntities.refinedFootAt(idx, player.id)) {
                                    player.footPx = *shoe;
                                    player.positionEstimated = false;
                                }
                            }
                            player.courtM = reference->imageToCourt(player.footPx);
                            const float margin = player.positionEstimated ? 0.f : d.cfg.courtMarginM;
                            if (d.replayIdentityValid && (player.onCourt || insideCourt(d.spec, player.courtM, margin))) {
                                d.replayEntities.applyIdentity(idx, player);
                            }
                        }
                    }
                    limitCourtPositions(frame, d.spec, d.cfg.courtMarginM);
                    ++corrected;
                }
            }
            inferredSpans = inferSpansLocked();
            bool directionChanged = false;
            if (corrected == 0 && !inferredSpans.empty()) {
                for (int idx = 0; idx < n; ++idx) {
                    if (!d.have[static_cast<std::size_t>(idx)]) continue;
                    const bool defaultFlagA =
                        TacticalAnalyzer::metricEngineFlagForAttackDir(q3Start <= 0 || idx < q3Start);
                    if (metricFlagForFrame(idx) != defaultFlagA) {
                        directionChanged = true;
                        break;
                    }
                }
            }
            if (corrected > 0 || directionChanged) {
                MetricEngine metrics(d.spec);
                for (int idx = 0; idx < n; ++idx) {
                    if (!d.have[static_cast<std::size_t>(idx)]) continue;
                    FrameResult& frame = d.results[static_cast<std::size_t>(idx)];
                    const bool metricFlagA = metricFlagForFrame(idx);
                    frame.metricsA = metrics.team(frame.frame, Team::A, metricFlagA);
                    frame.metricsB = metrics.team(frame.frame, Team::B, !metricFlagA);
                }
                if (corrected > 0) {
                    ofLogNotice("Pipeline") << "Reprojected cached replay: " << corrected << " frames";
                } else {
                    ofLogNotice("Pipeline") << "Recomputed cached JSON metrics using inferred DirectionLock spans";
                }
            }
            if (d.playerOnlyResults && d.whiteJerseyTeam != Team::Unknown) {
                d.loadJerseySidecarLocked(effectivePath);
            }
            if (reprojKey != 0 && payload.loadedFrames > 0) {
                ReprojectedCacheState snap;
                snap.results             = d.results;
                snap.have                = d.have;
                snap.directionSpans      = inferredSpans;
                snap.teams               = resultTeams;
                snap.hasTeamCodes        = !resultTeams.a.empty() && !resultTeams.b.empty();
                snap.playerOnly          = d.playerOnlyResults;
                snap.replayIdentityValid = d.replayIdentityValid;
                snap.whiteJerseyTeam     = d.whiteJerseyTeam;
                snap.loadedFrames        = payload.loadedFrames;
                trySaveReprojectedCache(effectivePath, reprojKey, n, d.cache.width(), d.cache.height(), snap);
            }
        }
    }
    setDirectionSpans(inferredSpans);
    const int loaded = payload.loadedFrames;
    d.runFrom.store(0);
    d.runTo.store(n);
    d.analysed.store(loaded);
    if (loaded > 0 && teams) *teams = resultTeams;
    ofLogNotice("Pipeline") << "Loaded analysis results: " << effectivePath << " (" << loaded << "/" << n << " frames)";
    return loaded > 0;
}

std::string Pipeline::cacheDir() const { return impl_->cache.cacheDir(); }
std::string Pipeline::clipId() const { return impl_->clipId; }

std::string Pipeline::resultsPathFor(const std::string& cacheDir) {
    const std::string binPath = cacheDir + "/tracks.bvbin";
    std::filesystem::path binFs;
    std::error_code ec;
    if (pathutil::resolveExistingFsPath(binPath, binFs) && std::filesystem::is_regular_file(binFs, ec) && !ec) {
        return binPath;
    }
    return cacheDir + "/tracks.json";
}

ReplayTeamCodes Pipeline::sourceTeamCodes() const {
    if (!impl_->matchMeta.teamA.empty() && !impl_->matchMeta.teamB.empty()) {
        return {impl_->matchMeta.teamA, impl_->matchMeta.teamB};
    }
    return impl_->wasDalClip ? ReplayTeamCodes{"WAS", "DAL"} : ReplayTeamCodes{};
}

const MatchMetadata& Pipeline::matchMetadata() const { return impl_->matchMeta; }
bool Pipeline::isBinaryFullGame() const { return impl_->binaryFullGame; }

std::vector<CachedClipEntry> Pipeline::discoverCachedClips(const std::string& cacheRoot) {
    std::vector<CachedClipEntry> out;
    std::filesystem::path rootFs;
    std::error_code ec;
    if (!pathutil::resolveExistingFsPath(cacheRoot, rootFs) || !std::filesystem::is_directory(rootFs, ec) || ec) {
        return out;
    }
    for (const auto& entry : std::filesystem::directory_iterator(rootFs, ec)) {
        std::error_code itemEc;
        if (!entry.is_directory(itemEc) || itemEc) continue;
        const std::filesystem::path dir = entry.path();
        const std::string dirName = pathutil::pathToUtf8(dir.filename());
        if (dirName.empty() || dirName.front() == '.') continue;
        if (toLowerAscii(dirName).rfind("_selftest", 0) == 0) continue;

        const std::filesystem::path metaFs = dir / "meta.json";
        itemEc.clear();
        if (!std::filesystem::is_regular_file(metaFs, itemEc)) continue;

        const std::filesystem::path bvbinFs = dir / "tracks.bvbin";
        const std::filesystem::path jsonFs  = dir / "tracks.json";
        itemEc.clear();
        const bool hasBin  = std::filesystem::is_regular_file(bvbinFs, itemEc);
        itemEc.clear();
        const bool hasJson = !hasBin && std::filesystem::is_regular_file(jsonFs, itemEc);
        if (!hasBin && !hasJson) continue;

        std::string metaRaw;
        if (!sax::readJsonFileBytes(pathutil::pathToUtf8(metaFs), metaRaw)) continue;
        QuickMetaSax qm;
        if (!sax::parseJson(metaRaw, qm) || qm.frames <= 0 || qm.fps <= 0.0) continue;

        CachedClipEntry item;
        item.clipId      = dirName;
        item.videoPath   = "data/" + item.clipId + ".mp4";
        item.sourceFile  = baseNameOfPath(qm.src);
        item.displayName = item.clipId;
        item.frameCount  = qm.frames;
        item.fps         = static_cast<float>(qm.fps);
        item.isBinary    = hasBin;

        MatchMetadata mm;
        if (loadMatchMetadataFile(pathutil::pathToUtf8(dir / "match.json"), mm)) {
            if (!mm.title.empty()) item.displayName = mm.title;
            if (!mm.video.empty()) item.sourceFile = baseNameOfPath(mm.video);
            item.teamA = mm.teamA;
            item.teamB = mm.teamB;
        } else if (item.clipId == "wasdal_seg") {
            item.teamA = "WAS";
            item.teamB = "DAL";
        }
        out.push_back(std::move(item));
    }

    std::sort(out.begin(), out.end(), [](const CachedClipEntry& a, const CachedClipEntry& b) {
        if (a.isBinary != b.isBinary) return a.isBinary;
        if (a.isBinary) {
            if (a.frameCount != b.frameCount) return a.frameCount > b.frameCount;
            return a.clipId < b.clipId;
        }
        const bool aDemo = (a.clipId == "wasdal_seg");
        const bool bDemo = (b.clipId == "wasdal_seg");
        if (aDemo != bDemo) return aDemo;
        if (a.frameCount != b.frameCount) return a.frameCount > b.frameCount;
        return a.clipId < b.clipId;
    });
    return out;
}

std::optional<CachedClipEntry> Pipeline::findCachedClipForSource(const std::string& cacheRoot,
                                                                 const std::string& sourcePathOrId) {
    const std::string cleaned = trimSourceInput(sourcePathOrId);
    if (cleaned.empty() || isHttpUrl(cleaned)) return std::nullopt;

    const std::vector<CachedClipEntry> clips = discoverCachedClips(cacheRoot);
    if (clips.empty()) return std::nullopt;

    const std::string inBase = toLowerAscii(baseNameOfPath(cleaned));
    const std::string inStem = toLowerAscii(FrameCache::clipIdFromVideo(cleaned));
    if (inBase.empty() && inStem.empty()) return std::nullopt;

    // Pass 1: exact clipId match (highest priority).
    for (const CachedClipEntry& c : clips) {
        if (toLowerAscii(c.clipId) == inStem) return c;
    }

    // Pass 2: source video filename or stem match (clips are already sorted: binary + largest frameCount first).
    for (const CachedClipEntry& c : clips) {
        if (c.sourceFile.empty()) continue;
        const std::string srcBase = toLowerAscii(baseNameOfPath(c.sourceFile));
        const std::string srcStem = toLowerAscii(stemOfBaseName(srcBase));
        if ((!inBase.empty() && srcBase == inBase) || (!inStem.empty() && srcStem == inStem)) {
            return c;
        }
    }
    return std::nullopt;
}

std::string Pipeline::resolveDefaultStartupVideo(const std::string& cacheRoot) {
    const std::vector<CachedClipEntry> clips = discoverCachedClips(cacheRoot);
    // Prefer the largest analyzed binary full-game ClipBundle (clips are sorted binary + frameCount desc).
    for (const CachedClipEntry& c : clips) {
        if (c.isBinary && !c.videoPath.empty()) return c.videoPath;
    }
    for (const CachedClipEntry& c : clips) {
        if (c.clipId == "wasdal_seg" && !c.videoPath.empty()) return c.videoPath;
    }
    if (!clips.empty() && !clips.front().videoPath.empty()) {
        return clips.front().videoPath;
    }
    return "data/wasdal_seg.mp4";
}

int Pipeline::frameCount() const { return impl_->cache.frameCount(); }
int Pipeline::width() const { return impl_->cache.width(); }
int Pipeline::height() const { return impl_->cache.height(); }
float Pipeline::fps() const { return impl_->cache.fps(); }
int Pipeline::videoSourceFrame(int frameIndex) const { return impl_->cache.sourceFrameOf(frameIndex); }

CourtModel Pipeline::courtModel() const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.courtModelMutex);
    return d.courtModel;
}

const CourtModel* Pipeline::courtModelAt(int frameIndex) const {
    const Impl& d = *impl_;
    if (frameIndex < 0 || frameIndex >= d.cache.frameCount()) return nullptr;

    struct TlsCourtModelSlot {
        std::uint64_t ownerId    = 0;
        std::uint64_t gen        = 0;
        int           frameIndex = -1;
        std::uint64_t stamp      = 0;
        CourtModel    model;
    };
    constexpr std::size_t kTlsSlots = 16;
    thread_local std::array<TlsCourtModelSlot, kTlsSlots> tlsLru{};
    thread_local std::uint64_t                            tlsClock = 0;

    const std::uint64_t curOwner = d.ownerId;
    const std::uint64_t curGen   = d.courtModelGen.load(std::memory_order_acquire);

    if (!d.courtReferences.empty()) {
        const CourtReference* ref = d.courtReferences.find(frameIndex);
        if (!ref || !ref->trusted || !ref->valid || !ref->calibrated) return nullptr;

        for (auto& slot : tlsLru) {
            if (slot.ownerId == curOwner && slot.gen == curGen &&
                slot.frameIndex == frameIndex && slot.model.isCalibrated()) {
                slot.stamp = ++tlsClock;
                return &slot.model;
            }
        }
        auto* victim = &tlsLru[0];
        for (auto& slot : tlsLru) {
            if (slot.ownerId == 0) { victim = &slot; break; }
            if (slot.stamp < victim->stamp) victim = &slot;
        }
        victim->ownerId    = 0;
        victim->gen        = 0;
        victim->frameIndex = -1;
        CourtSpec specCopy;
        {
            std::lock_guard<std::mutex> lk(d.courtModelMutex);
            specCopy = d.spec;
        }
        if (!sameCourtSpec(victim->model.spec(), specCopy)) {
            victim->model.setSpec(specCopy);
        }
        if (!ref->applyTo(victim->model)) return nullptr;
        victim->ownerId    = curOwner;
        victim->gen        = curGen;
        victim->frameIndex = frameIndex;
        victim->stamp      = ++tlsClock;
        return &victim->model;
    }
    if (d.busy.load()) return nullptr;
    std::lock_guard<std::mutex> lk(d.resMutex);
    if (frameIndex < static_cast<int>(d.have.size()) &&
        d.have[static_cast<std::size_t>(frameIndex)]) {
        const auto& cal = d.results[static_cast<std::size_t>(frameIndex)].calib;
        if (!cal.trusted || !cal.valid) return nullptr;
    }
    if (d.lastFrame != frameIndex) return nullptr;
    CourtModel snapshot;
    {
        std::lock_guard<std::mutex> cmLk(d.courtModelMutex);
        if (!d.courtModel.isCalibrated()) return nullptr;
        snapshot = d.courtModel;
    }
    auto* victim = &tlsLru[0];
    for (auto& slot : tlsLru) {
        if (slot.ownerId == curOwner && slot.gen == curGen && slot.frameIndex == frameIndex) {
            victim = &slot;
            break;
        }
        if (slot.ownerId == 0) { victim = &slot; break; }
        if (slot.stamp < victim->stamp) victim = &slot;
    }
    victim->model      = std::move(snapshot);
    victim->ownerId    = curOwner;
    victim->gen        = curGen;
    victim->frameIndex = frameIndex;
    victim->stamp      = ++tlsClock;
    return &victim->model;
}

bool Pipeline::frameSummaryAt(int frameIndex, FrameSummary& out) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    if (frameIndex < 0 || frameIndex >= static_cast<int>(d.have.size())) return false;
    if (!d.have[static_cast<std::size_t>(frameIndex)]) return false;
    const FrameResult& r = d.results[static_cast<std::size_t>(frameIndex)];
    const ReplayBall* ballPtr = nullptr;
    if (frameIndex < static_cast<int>(d.replayEntities.balls.size()) &&
        d.replayEntities.balls[static_cast<std::size_t>(frameIndex)].has_value()) {
        ballPtr = &(*d.replayEntities.balls[static_cast<std::size_t>(frameIndex)]);
    }
    out = TacticalAnalyzer::summarizeFrame(r.frame, r.calib.trusted && r.calib.valid, d.spec, 1.1f, ballPtr);
    return true;
}

void Pipeline::buildAllFrameSummaries(std::vector<FrameSummary>& out) const {
    const Impl& d = *impl_;
    const int n = d.cache.frameCount();
    const double invFps = (d.cache.fps() > 0.f) ? (1.0 / static_cast<double>(d.cache.fps())) : (1.0 / 30.0);
    out.clear();
    if (n <= 0) return;
    out.resize(static_cast<std::size_t>(n));

    std::lock_guard<std::mutex> lk(d.resMutex);
    const std::size_t haveSz = d.have.size();
    const std::size_t ballSz = d.replayEntities.balls.size();
    for (int i = 0; i < n; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        if (ui < haveSz && d.have[ui]) {
            const FrameResult& r = d.results[ui];
            const ReplayBall* ballPtr = (ui < ballSz && d.replayEntities.balls[ui].has_value())
                                            ? &(*d.replayEntities.balls[ui])
                                            : nullptr;
            out[ui] = TacticalAnalyzer::summarizeFrame(r.frame, r.calib.trusted && r.calib.valid, d.spec, 1.1f, ballPtr);
        } else {
            FrameSummary empty;
            empty.frameIndex   = i;
            empty.timeSec      = static_cast<double>(i) * invFps;
            empty.calibTrusted = false;
            out[ui]            = empty;
        }
    }
}

BallContinuityStats Pipeline::resolveOccludedBalls(const std::vector<TacticalSegment>& segments,
                                                   const BallContinuityConfig& cfg) {
    Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    const int n = d.cache.frameCount();
    if (n <= 0) {
        d.resolvedBalls.clear();
        return {};
    }
    const double clipFps = (d.cache.fps() > 0.f) ? static_cast<double>(d.cache.fps()) : 30.0;
    const std::size_t un = static_cast<std::size_t>(n);
    const std::size_t resSz = std::min(d.have.size(), d.results.size());

    std::vector<std::uint8_t> trustedMask(un, 0u);
    for (int i = 0; i < n; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        if (ui < resSz && d.have[ui] != 0) {
            const FrameResult& r = d.results[ui];
            if (r.calib.trusted && r.calib.valid) {
                trustedMask[ui] = 1u;
            }
        }
    }

    // Zero-copy view over both binary (tracks.bvbin) and JSON (tracks.json) replay frames:
    // loadResults() already populates courtM, onCourt, team, and verified jerseyNumber/selectionId().
    const FrameTracksView frameView = [&](int fi) -> const FrameTracks* {
        if (fi < 0) return nullptr;
        const std::size_t u = static_cast<std::size_t>(fi);
        if (u >= resSz || d.have[u] == 0) return nullptr;
        return &d.results[u].frame;
    };

    const BallContinuityStats stats = BallContinuity::resolve(
        n, clipFps, d.spec, d.replayEntities.balls, trustedMask, segments, frameView,
        d.resolvedBalls, cfg);

    // Refresh ball slots in any already-warmed Stage 2 replay cache entries.
    if (!d.replayCache.empty()) {
        for (std::size_t s = 0; s < d.replayCache.size(); ++s) {
            if (d.replayCacheGen[s] == d.resultsVersion && d.replayCache[s].frameIndex >= 0) {
                d.replayCache[s].ball = d.replayBallAtLocked(d.replayCache[s].frameIndex);
            }
        }
    }
    return stats;
}

Pipeline::BallContinuityAudit Pipeline::auditResolvedBalls(
    const std::vector<TacticalSegment>& segments) const {
    const Impl& d = *impl_;
    std::lock_guard<std::mutex> lk(d.resMutex);
    BallContinuityAudit audit;
    const int n = static_cast<int>(d.resolvedBalls.size());
    if (n <= 0) return audit;

    constexpr float kJumpAuditThresholdM = 3.5f;
    std::vector<std::uint8_t> isDead(static_cast<std::size_t>(n), 0u);
    for (const TacticalSegment& seg : segments) {
        if (seg.kind != SegmentKind::DeadBall) continue;
        const int lo = std::max(0, seg.startFrame);
        const int hi = std::min(n - 1, seg.endFrame);
        for (int f = lo; f <= hi; ++f) {
            isDead[static_cast<std::size_t>(f)] = 1u;
        }
    }

    const std::size_t resSz = std::min(d.have.size(), d.results.size());
    const std::size_t rawSz = d.replayEntities.balls.size();
    const auto hasValidRaw = [&](int fi) -> bool {
        if (fi < 0 || static_cast<std::size_t>(fi) >= rawSz) return false;
        const auto& opt = d.replayEntities.balls[static_cast<std::size_t>(fi)];
        return opt.has_value() && std::isfinite(opt->courtM.x) && std::isfinite(opt->courtM.y);
    };
    const auto hasValidRes = [&](int fi) -> bool {
        if (fi < 0 || fi >= n) return false;
        const auto& opt = d.resolvedBalls[static_cast<std::size_t>(fi)];
        return opt.has_value() && std::isfinite(opt->courtM.x) && std::isfinite(opt->courtM.y);
    };

    for (int f = 0; f < n; ++f) {
        const std::size_t uf = static_cast<std::size_t>(f);
        if (!d.resolvedBalls[uf].has_value()) continue;

        if (isDead[uf] != 0u) ++audit.deadBallOverlap;
        const bool trusted = (uf < resSz && d.have[uf] != 0 &&
                              d.results[uf].calib.trusted && d.results[uf].calib.valid);
        if (!trusted) ++audit.untrustedOverlap;
        if (uf < rawSz && d.replayEntities.balls[uf].has_value()) ++audit.rawOverwrite;

        const glm::vec2 cur = d.resolvedBalls[uf]->courtM;
        if (!std::isfinite(cur.x) || !std::isfinite(cur.y)) continue;
        for (int nb : {f - 1, f + 1}) {
            glm::vec2 other{0.f, 0.f};
            if (hasValidRaw(nb)) {
                other = d.replayEntities.balls[static_cast<std::size_t>(nb)]->courtM;
            } else if (hasValidRes(nb)) {
                other = d.resolvedBalls[static_cast<std::size_t>(nb)]->courtM;
            } else {
                continue;
            }
            const float stepM = glm::distance(cur, other);
            if (stepM > audit.maxStepM) audit.maxStepM = stepM;
            if (stepM > kJumpAuditThresholdM) ++audit.jumpsOver35m;
        }
    }
    return audit;
}

const CourtSpec& Pipeline::spec() const { return impl_->spec; }

bool Pipeline::readFramePixels(int frameIndex, ofPixels& out) const {
    return impl_->cache.readFrame(frameIndex, out);
}

} // namespace bv
