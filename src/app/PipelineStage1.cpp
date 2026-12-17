// PipelineStage1 -- Stage 1 offline perception helpers for Pipeline::Impl:
//   - ORB floor-feature extraction and anchor-to-frame camera homography tracking
//   - Zoomed local edge/paint/crowd rescanning and shoe keypoint refinement
//   - Lazy ONNX model initialization (person, basketball, keypoints, feet)
//   - 4-gate player identity pool and k-means team color clustering
//
// Coordinates:
//   - Bounding boxes, ORB keypoints, and shoe locations operate in source image pixels.
//   - Projected court positions operate in court metres [0, length] x [0, width].
//   - Zero OpenGL calls; safe on background worker threads.

#include "app/PipelineInternal.h"

#include "ofFileUtils.h"
#include "ofLog.h"
#include "ofUtils.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace bv {
namespace {

cv::Mat rgbView(const ofPixels& px) {
    return cv::Mat(static_cast<int>(px.getHeight()), static_cast<int>(px.getWidth()),
                   CV_8UC3, const_cast<unsigned char*>(px.getData()));
}

cv::Mat grayOf(const ofPixels& px) {
    cv::Mat g;
    cv::cvtColor(rgbView(px), g, cv::COLOR_RGB2GRAY);
    return g;
}

// Floor features in image space, sharing pixel coordinates with the court->image homography.
FloorFeatures floorFeatures(const ofPixels& pixels, const cv::Mat& courtToImage,
                            const CourtSpec& spec, const std::vector<Detection>& detections,
                            const PipelineConfig& cfg, const cv::Ptr<cv::ORB>& orb) {
    FloorFeatures result;
    const cv::Size size(static_cast<int>(pixels.getWidth()), static_cast<int>(pixels.getHeight()));
    if (courtToImage.empty() || size.empty()) return result;

    const float m = cfg.motionFloorMarginM;
    const std::vector<cv::Point2f> bounds{{-m, -m}, {spec.length + m, -m},
        {spec.length + m, spec.width + m}, {-m, spec.width + m}};
    std::vector<cv::Point2f> image;
    cv::perspectiveTransform(bounds, image, courtToImage);
    std::vector<cv::Point> polygon;
    const int limit = 8 * std::max(size.width, size.height);
    for (const cv::Point2f p : image) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return result;
        polygon.emplace_back(cvRound(std::clamp(p.x, -float(limit), float(limit))),
                             cvRound(std::clamp(p.y, -float(limit), float(limit))));
    }
    if (!cv::isContourConvex(polygon)) return result;

    cv::Mat mask = cv::Mat::zeros(size, CV_8UC1);
    cv::fillConvexPoly(mask, polygon, cv::Scalar(255));
    const int graphicsTop = cvRound(size.height * (1.f - cfg.motionGraphicBand));
    if (graphicsTop >= 0 && graphicsTop < size.height) mask.rowRange(graphicsTop, size.height).setTo(0);
    const cv::Rect canvas(cv::Point(), size);
    constexpr int kOccluderPaddingPx = 4;
    for (const Detection& det : detections) {
        const cv::Point tl(cvFloor(det.box.x) - kOccluderPaddingPx,
                           cvFloor(det.box.y) - kOccluderPaddingPx);
        const cv::Point br(cvCeil(det.box.x + det.box.width) + kOccluderPaddingPx,
                           cvCeil(det.box.y + det.box.height) + kOccluderPaddingPx);
        const cv::Rect box = cv::Rect(tl, br) & canvas;
        if (box.area() > 0) mask(box).setTo(0);
    }
    orb->detectAndCompute(grayOf(pixels), mask, result.points, result.descriptors);
    return result;
}

// Estimate homography from anchor pixels to current frame pixels using distributed court ORB matches.
bool estimateMotionH(const FloorFeatures& anchor, const FloorFeatures& current,
                     int width, int height, const PipelineConfig& cfg,
                     cv::Mat& M, double& shiftPx, double& scale) {
    if (anchor.descriptors.empty() || current.descriptors.empty()) return false;
    cv::BFMatcher bf(cv::NORM_HAMMING, true);
    std::vector<cv::DMatch> m;
    bf.match(anchor.descriptors, current.descriptors, m);
    if (m.size() < 12) return false;
    std::sort(m.begin(), m.end(),
              [](const cv::DMatch& x, const cv::DMatch& y) { return x.distance < y.distance; });
    if (m.size() > 400) m.resize(400);

    std::vector<cv::Point2f> sa, sb;
    sa.reserve(m.size()); sb.reserve(m.size());
    for (const auto& mm : m) {
        sa.push_back(anchor.points[static_cast<std::size_t>(mm.queryIdx)].pt);
        sb.push_back(current.points[static_cast<std::size_t>(mm.trainIdx)].pt);
    }
    cv::Mat mask;
    M = cv::findHomography(sa, sb, cv::RANSAC, 3.0, mask);
    if (M.empty() || mask.empty()) return false;
    constexpr int kMinInliers = 12;
    if (cv::countNonZero(mask) < kMinInliers) return false;
    std::vector<cv::Point2f> inliers;
    for (std::size_t i = 0; i < sa.size(); ++i) {
        if (mask.ptr<unsigned char>()[i]) inliers.push_back(sa[i]);
    }
    const cv::Rect footprint = cv::boundingRect(inliers);
    std::vector<cv::Point2f> hull;
    cv::convexHull(inliers, hull);
    if (footprint.width < cfg.motionMinWidth * width ||
        footprint.height < cfg.motionMinHeight * height ||
        cv::contourArea(hull) < cfg.motionMinArea * width * height) return false;

    std::vector<cv::Point2f> c{{width * 0.5f, height * 0.5f}}, oc;
    cv::perspectiveTransform(c, oc, M);
    shiftPx = std::hypot(static_cast<double>(oc[0].x - c[0].x),
                         static_cast<double>(oc[0].y - c[0].y));

    std::vector<cv::Point2f> e0{{0.f, 0.f}, {static_cast<float>(width), 0.f}}, e1;
    cv::perspectiveTransform(e0, e1, M);
    const double len = std::hypot(static_cast<double>(e1[1].x - e1[0].x),
                                  static_cast<double>(e1[1].y - e1[0].y));
    scale = len / static_cast<double>(width);
    return std::isfinite(shiftPx) && std::isfinite(scale);
}

std::string resolveStage1AssetPath(const std::string& p) {
    if (p.empty()) return p;
    if ((p.size() > 1 && p[1] == ':') || p[0] == '/' || p[0] == '\\') return p;
    return ofToDataPath(p, true);
}

} // namespace

// Run zoomed local rescan on image edges and crowded paint regions, filtering out full-frame referee boxes and crop-truncated artifacts (source image px).
void Pipeline::Impl::rescanMissedRegions(Detector& playerDetector, const ofPixels& px,
                                         const CourtModel& projection,
                                         const std::vector<Detection>& referees,
                                         std::vector<Detection>& dets) const {
    const int fw = static_cast<int>(px.getWidth());
    const int fh = static_cast<int>(px.getHeight());
    const int cw = std::min(fw, std::max(160, cfg.localRescanWidth));
    const int ch = std::min(fh, std::max(160, cfg.localRescanHeight));
    if (fw <= cw || fh <= ch) return;

    int inCourtCount = 0;
    for (const Detection& d : dets) {
        if (insideCourt(spec, projection.imageToCourt(footPoint(d.box)), cfg.courtMarginM)) {
            ++inCourtCount;
        }
    }
    if (inCourtCount >= 2 * cfg.maxPerTeam) return;

    struct CropRoi { int x, y, w, h; };
    std::vector<CropRoi> rois;
    std::vector<float> leftYs, rightYs;
    for (int ix = 0; ix <= 14; ++ix) {
        for (int iy = 0; iy <= 8; ++iy) {
            const glm::vec2 m(spec.length * (ix / 14.f), spec.width * (iy / 8.f));
            const glm::vec2 p = projection.courtToImage(m);
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
            if (p.x >= -30.f && p.x <= static_cast<float>(cw)) leftYs.push_back(p.y);
            if (p.x >= static_cast<float>(fw - cw) && p.x <= static_cast<float>(fw + 30)) rightYs.push_back(p.y);
        }
    }
    auto medianY = [](std::vector<float>& ys) {
        const std::size_t mid = ys.size() / 2;
        std::nth_element(ys.begin(), ys.begin() + static_cast<std::ptrdiff_t>(mid), ys.end());
        return ys[mid];
    };
    auto roiCovered = [&](int x0, int y0) {
        const ofRectangle cand(static_cast<float>(x0), static_cast<float>(y0),
                               static_cast<float>(cw), static_cast<float>(ch));
        return std::any_of(rois.begin(), rois.end(), [&](const CropRoi& r) {
            const ofRectangle existing(static_cast<float>(r.x), static_cast<float>(r.y),
                                       static_cast<float>(r.w), static_cast<float>(r.h));
            return rectIou(cand, existing) >= 0.55f;
        });
    };
    if (leftYs.size() >= 2) {
        const int y0 = std::clamp(static_cast<int>(std::lround(medianY(leftYs) - 75.f - ch * 0.5f)), 0, fh - ch);
        rois.push_back({0, y0, cw, ch});
        const bool hasLow = std::any_of(leftYs.begin(), leftYs.end(), [&](float y) { return y >= fh - 190.f; });
        if (hasLow && !roiCovered(0, fh - ch)) rois.push_back({0, fh - ch, cw, ch});
    }
    if (rightYs.size() >= 2) {
        const int y0 = std::clamp(static_cast<int>(std::lround(medianY(rightYs) - 75.f - ch * 0.5f)), 0, fh - ch);
        rois.push_back({fw - cw, y0, cw, ch});
        const bool hasLow = std::any_of(rightYs.begin(), rightYs.end(), [&](float y) { return y >= fh - 190.f; });
        if (hasLow && !roiCovered(fw - cw, fh - ch)) rois.push_back({fw - cw, fh - ch, cw, ch});
    }
    for (float paintX : {0.5f * spec.paintDepth, spec.length - 0.5f * spec.paintDepth}) {
        const glm::vec2 centerPx = projection.courtToImage({paintX, 0.5f * spec.width});
        if (!std::isfinite(centerPx.x) || !std::isfinite(centerPx.y)) continue;
        if (centerPx.x >= 60.f && centerPx.x <= fw - 60.f && centerPx.y >= 120.f && centerPx.y <= fh - 40.f) {
            const int x0 = std::clamp(static_cast<int>(std::lround(centerPx.x - cw * 0.5f)), 0, fw - cw);
            const int y0 = std::clamp(static_cast<int>(std::lround(centerPx.y - 85.f - ch * 0.5f)), 0, fh - ch);
            if (!roiCovered(x0, y0)) rois.push_back({x0, y0, cw, ch});
        }
    }

    // Add dynamic zoomed crops centered on crowded screen/overlap clusters (even outside the paint)
    // so partially occluded ball-handlers or rollers are recovered at higher resolution.
    int addedCrowdRois = 0;
    const int maxCrowdRois = std::max(0, cfg.localRescanMaxCrowdRois);
    for (std::size_t i = 0; i < dets.size() && addedCrowdRois < maxCrowdRois; ++i) {
        const glm::vec2 mi = projection.imageToCourt(footPoint(dets[i].box));
        if (!insideCourt(spec, mi, cfg.courtMarginM)) continue;
        for (std::size_t j = i + 1; j < dets.size() && addedCrowdRois < maxCrowdRois; ++j) {
            const glm::vec2 mj = projection.imageToCourt(footPoint(dets[j].box));
            if (!insideCourt(spec, mj, cfg.courtMarginM)) continue;
            if (rectIou(dets[i].box, dets[j].box) < cfg.localRescanCrowdIou &&
                glm::distance(mi, mj) > cfg.localRescanCrowdDistM) continue;
            const float cx = 0.5f * ((dets[i].box.x + dets[i].box.width * 0.5f) +
                                     (dets[j].box.x + dets[j].box.width * 0.5f));
            const float cy = 0.5f * ((dets[i].box.y + dets[i].box.height * 0.5f) +
                                     (dets[j].box.y + dets[j].box.height * 0.5f));
            const int x0 = std::clamp(static_cast<int>(std::lround(cx - cw * 0.5f)), 0, fw - cw);
            const int y0 = std::clamp(static_cast<int>(std::lround(cy - ch * 0.5f)), 0, fh - ch);
            if (roiCovered(x0, y0)) continue;
            rois.push_back({x0, y0, cw, ch});
            ++addedCrowdRois;
        }
    }

    DetectorConfig cropCfg = playerDetector.config();
    cropCfg.conf = cfg.localRescanConf;
    cropCfg.nms  = std::max(cropCfg.nms, cfg.localRescanDetNms);
    cropCfg.requireBestClass = true;
    for (const CropRoi& roi : rois) {
        const std::vector<Detection> local =
            playerDetector.detectCrop(px, roi.x, roi.y, roi.w, roi.h, cropCfg);
        for (const Detection& cand : local) {
            // Exclude half-body truncated boxes lying on interior crop edges (e.g., sideline referees cut off below the waist).
            if (roi.x > 0 && cand.box.x < 6.f) continue;
            if (roi.x + roi.w < fw && cand.box.getRight() > roi.w - 6.f) continue;
            if (roi.y > 0 && cand.box.y < 6.f) continue;
            if (roi.y + roi.h < fh && cand.box.getBottom() > roi.h - 10.f) continue;
            if (cand.box.height < 75.f || cand.box.width < 22.f) continue;
            const float aspect = cand.box.height / cand.box.width;
            if (aspect < 1.35f || aspect > 4.6f) continue;

            Detection global = cand;
            global.box.x += static_cast<float>(roi.x);
            global.box.y += static_cast<float>(roi.y);
            const glm::vec2 m = projection.imageToCourt(footPoint(global.box));
            if (!insidePlayableBaselineMargin(spec, m, cfg.courtMarginM, cfg.baselinePlayableInsetM)) continue;

            const bool hitsReferee = std::any_of(referees.begin(), referees.end(), [&](const Detection& ref) {
                return rectIou(global.box, ref.box) >= 0.20f;
            });
            if (hitsReferee) continue;

            const bool duplicate = std::any_of(dets.begin(), dets.end(), [&](const Detection& d) {
                return rectIou(global.box, d.box) >= cfg.localRescanNmsIou;
            });
            if (!duplicate) dets.push_back(global);
        }
    }
}

// Input boxes and shoe observations are in image pixels. Valid observations project to court metres and override box-bottom estimates.
void Pipeline::Impl::refineShoePositions(const CourtModel& projection, const ofPixels& pixels,
                                         const std::vector<Track*>& tracks, float margin) {
    std::vector<ofRectangle> boxes;
    std::vector<Track*> players;
    boxes.reserve(tracks.size());
    players.reserve(tracks.size());
    for (Track* track : tracks) {
        track->positionEstimated = true;
        if (track->box.width < 2.f || track->box.height < 2.f) continue;
        boxes.push_back(track->box);
        players.push_back(track);
    }
    const auto located = feet.locate(pixels, boxes);
    const float width  = static_cast<float>(pixels.getWidth());
    const float height = static_cast<float>(pixels.getHeight());
    for (std::size_t i = 0; i < players.size(); ++i) {
        if (!located[i]) continue;
        const glm::vec2 p = *located[i];
        if (p.x < 0.f || p.x >= width || p.y < 0.f || p.y >= height) continue;
        const glm::vec2 m = projection.imageToCourt(p);
        if (!insideCourt(spec, m, margin)) continue;
        players[i]->footPx = p;
        players[i]->courtM = m;
        players[i]->positionEstimated = false;
    }
}

bool Pipeline::Impl::ensureGenericDetector() {
    std::lock_guard<std::mutex> lk(stage1Mutex);
    if (genericDetectorLoaded) return true;
    DetectorConfig dc;
    dc.conf = cfg.detConf;
    if (!detector.load(resolveStage1AssetPath(cfg.personOnnx), dc)) {
        ofLogError("Pipeline") << "Failed to load person ONNX model: " << cfg.personOnnx;
        return false;
    }
    genericDetectorLoaded = true;
    return true;
}

void Pipeline::Impl::ensureFootLocator() {
    std::lock_guard<std::mutex> lk(stage1Mutex);
    if (footLocatorChecked) return;
    footLocatorChecked = true;
    if (!cfg.footOnnx.empty()) feet.load(resolveStage1AssetPath(cfg.footOnnx));
}

bool Pipeline::Impl::ensureCalibrator() {
    std::lock_guard<std::mutex> lk(stage1Mutex);
    if (calibratorLoaded) return true;
    const std::string& courtJson = activeCourtJson.empty() ? cfg.courtJson : activeCourtJson;
    const std::string  specPath  = resolveStage1AssetPath(courtJson);
    const std::string  kpPath    = resolveStage1AssetPath(cfg.keypointOnnx);
    calib.reset(new CourtCalibrator());
    if (!calib->load(kpPath, specPath)) {
        ofLogError("Pipeline") << "Failed to load keypoint ONNX model: " << cfg.keypointOnnx
                               << " (courtSpec=" << courtJson << ")";
        calib.reset();
        return false;
    }
    orb = cv::ORB::create(1500);
    calibratorLoaded = true;
    return true;
}

void Pipeline::Impl::ensureBasketballDetector() {
    std::lock_guard<std::mutex> lk(stage1Mutex);
    if (basketballModelChecked) return;
    basketballModelChecked = true;
    if (!wasDalClip || basketballDetector || cfg.basketballOnnx.empty()) return;
    const std::string path = resolveStage1AssetPath(cfg.basketballOnnx);
    if (!ofFile::doesFileExist(path)) return;
    DetectorConfig bcfg;
    bcfg.conf = cfg.detConf;
    bcfg.inputSize = 704;
    bcfg.classId = 2;  // E-BARD player class ID per ONNX metadata names
    bcfg.requireBestClass = true;
    auto det = std::make_unique<Detector>();
    if (det->load(path, bcfg)) basketballDetector = std::move(det);
}

void Pipeline::Impl::reclusterTeams() {
    const int n = static_cast<int>(samples.size());
    if (n < 16) return;

    // 4D feature: hue-ring coordinates (a, b) + value v + texture edge.
    // The texture dimension separates striped referee shirts from solid jerseys,
    // since referee colors alone often fall right between the two teams.
    cv::Mat data(n, 4, CV_32F);
    for (int i = 0; i < n; ++i) {
        const ColorFeat& f = samples[static_cast<std::size_t>(i)];
        data.at<float>(i, 0) = f.a;
        data.at<float>(i, 1) = f.b;
        data.at<float>(i, 2) = f.v;
        data.at<float>(i, 3) = f.edge * 2.0f;
    }
    cv::Mat labels, centers;
    cv::kmeans(data, 2, labels,
               cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30, 1e-3),
               5, cv::KMEANS_PP_CENTERS, centers);

    ColorFeat k0, k1;
    k0.a = centers.at<float>(0, 0); k0.b = centers.at<float>(0, 1);
    k0.v = centers.at<float>(0, 2); k0.edge = centers.at<float>(0, 3) * 0.5f;
    k1.a = centers.at<float>(1, 0); k1.b = centers.at<float>(1, 1);
    k1.v = centers.at<float>(1, 2); k1.edge = centers.at<float>(1, 3) * 0.5f;
    k0.ok = k1.ok = true;

    // Require genuine color separation between teams; otherwise clustering would fabricate a split.
    const float sep = std::sqrt(featDist2(k0, k1));
    if (sep < 0.10f) return;

    // In this clip white jerseys belong to WAS and dark jerseys to DAL; keep prior model if values are too close.
    if (wasDalClip) {
        if (std::abs(k0.v - k1.v) < cfg.wasdalJerseyValueGap) return;
        if (k0.v < k1.v) std::swap(k0, k1);
    } else if (haveCenters) {
        if (featDist2(k0, cB) < featDist2(k0, cA)) std::swap(k0, k1);
    } else if (k0.v < k1.v) {
        std::swap(k0, k1);   // First initialization: assign brighter jersey cluster to Team A (dark jerseys vary more in V)
    }
    cA = k0;
    cB = k1;
    haveCenters = true;

    ofLogNotice("Pipeline") << "team model: sep=" << sep
                            << "  A(a=" << k0.a << " b=" << k0.b << " v=" << k0.v
                            << " e=" << k0.edge << ")"
                            << "  B(a=" << k1.a << " b=" << k1.b << " v=" << k1.v
                            << " e=" << k1.edge << ")";
}

void Pipeline::Impl::pushHomography() {
    if (courtToImage.empty() || courtToImage.rows != 3 || courtToImage.cols != 3) return;
    cv::Mat H64;
    courtToImage.convertTo(H64, CV_64F);
    double h[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) h[r * 3 + c] = H64.at<double>(r, c);
    }
    std::lock_guard<std::mutex> lk(courtModelMutex);
    if (!courtModel.setCourtToImage(h)) {
        ofLogWarning("Pipeline") << "CourtModel::setCourtToImage rejected homography";
    }
}

bool Pipeline::Impl::updateCalibrationForFrame(
    int frameIndex, const ofPixels& px,
    const std::function<const std::vector<Detection>&()>& motionOccluders) {
    if (!ensureCalibrator()) return false;
    const int fw = static_cast<int>(px.getWidth());
    const int fh = static_cast<int>(px.getHeight());

    // Track camera motion from the anchor frame via ORB homography M and propagate:
    //      H_court->image(t) = M(t<-anchor) * H_court->image(anchor)
    // Perform a full recalibration every recalibEveryFrames frames to prevent cumulative drift.
    const bool reanchorDue =
        anchorFrame >= 0 && (frameIndex - anchorFrame) >= std::max(30, cfg.recalibEveryFrames);
    if (reanchorDue) {
        calibValid = false;
        calibReason = "reanchor";
        needsCalib = true;
    }

    if (calibValid && anchorFrame >= 0) {
        if ((frameIndex - lastMotionFrame) >= std::max(1, cfg.motionCheckEvery)) {
            lastMotionFrame = frameIndex;
            cv::Mat M;
            double  sh = 0.0, sc = 1.0;
            const FloorFeatures current = floorFeatures(px, courtToImage, spec, motionOccluders(), cfg, orb);
            if (!estimateMotionH(anchorFeatures, current, fw, fh, cfg, M, sh, sc)) {
                calibValid = false;
                calibReason = "motion-fail";
                needsCalib = true;
            } else {
                motionShift = sh;
                motionScale = sc;
                if (cfg.useCameraTracking) {
                    cv::Mat H = M * courtToImageAnchor;
                    std::string why;
                    if (sc <= 0.80 || sc >= 1.25) {
                        calibValid = false;
                        calibReason = "motion";
                        needsCalib = true;
                    } else if (!checkCalib(H, fw, fh, spec, why)) {
                        calibValid = false;
                        calibReason = why;
                        needsCalib = true;
                    } else {
                        courtToImage = H;
                        pushHomography();
                    }
                } else if (sh > cfg.motionShiftPx || std::abs(sc - 1.0) > cfg.motionScaleTol) {
                    calibValid = false;
                    calibReason = "motion";
                    needsCalib = true;
                }
            }
        }
        if (calibValid) ++heldFrames;
    }

    if (!calibValid && (needsCalib || frameIndex % std::max(1, cfg.calibEveryFrames) == 0)) {
        needsCalib = false;
        const CalibResult r = calib->calibrate(px);
        if (r.ok) {
            std::string why;
            if (checkCalib(calib->courtToImage(), fw, fh, spec, why)) {
                calibValid  = true;
                calibReason = "ok";
                heldFrames  = 0;
                motionShift = 0.0;
                motionScale = 1.0;
                lastMotionFrame = frameIndex;
                anchorFrame = frameIndex;
                calibMode = r.mode;
                calibScore = r.score;
                visThr = r.visThreshold;
                kpRms  = r.kpRmsPx;
                lowConf = r.lowConfidence;
                // Quality gate: paint IoU and keypoint RMS are complementary evidence.
                // Arenas with green/patterned floors yield noisy paint masks despite low keypoint RMS.
                trusted = (r.kpRmsPx <= cfg.kpTrustPx) ||
                          (r.mode == "iou" && r.score >= cfg.minIou);
                courtToImageAnchor = calib->courtToImage().clone();
                courtToImage       = courtToImageAnchor.clone();
                anchorFeatures = floorFeatures(px, courtToImageAnchor, spec, motionOccluders(), cfg, orb);
                pushHomography();
            } else {
                calibValid  = false;
                calibReason = why;
                trusted     = false;
            }
        } else {
            calibValid  = false;
            calibReason = r.keypoints > 0 ? ("kp=" + ofToString(r.keypoints)) : "calib-fail";
            trusted     = false;
        }
    }
    return true;
}

void Pipeline::Impl::assignTeamIdentities(
    const ofPixels& px, double t, bool project, bool useBasketballDetector,
    const CourtModel& projection, const std::vector<Track*>& edgePlayers,
    FrameResult& out) {
    // Player identity pool: a track earns Team::A/B only by passing four gates:
    //   1. Geometry gate: foot inside court now and in >= 45% of the last 30 frames (hysteresis)
    //   2. Appearance gate: track-level EMA feature within radius of a team center
    //   3. Quota gate: at most maxPerTeam players per team, keeping highest-credibility tracks
    //   4. Stability gate: excessive label flip rate indicates referee color oscillation
    ++frameNo;

    for (Track& q : out.frame.tracks) {
        TrackState& st = states[q.id];
        st.lastUpdate = frameNo;
        const bool hasProj = std::isfinite(q.courtM.x) && std::isfinite(q.courtM.y);
        const bool in = hasProj && insideCourt(spec, q.courtM, cfg.courtMarginM);
        ++st.seen;
        // Count only frames where the track was actually detected so a single occlusion does not drop insideRatio.
        if (q.visible) st.pushInside(in);
        st.conf += (q.confidence - st.conf) * 0.25f;
        if (q.visible) {
            const ColorFeat f = torsoFeature(px, q.box);
            if (f.ok) st.observe(f);
        }
        q.onCourt = false;
        q.team    = Team::Unknown;
    }

    std::vector<std::pair<Track*, TrackState*>> pool;
    pool.reserve(out.frame.tracks.size());
    for (Track& q : out.frame.tracks) {
        TrackState& st = states[q.id];
        if (!q.visible) continue;
        if (st.seen < cfg.minTrackSeen) continue;
        if (st.insideRatio() < cfg.insideRatioMin) continue;
        const float margin = q.positionEstimated ? 0.f : cfg.courtMarginM;
        if (useBasketballDetector && !insideCourt(spec, q.courtM, margin)) continue;
        if (!st.hasFeat) continue;
        pool.emplace_back(&q, &st);
    }

    out.pool = static_cast<int>(pool.size());

    for (const auto& pr : pool) {
        samples.push_back(pr.second->feat);
        while (static_cast<int>(samples.size()) > std::max(16, cfg.teamWindowSamples)) {
            samples.pop_front();
        }
    }
    ++sinceTeam;
    if (!haveCenters || sinceTeam >= cfg.teamEveryFrames) {
        reclusterTeams();
        sinceTeam = 0;
    }

    struct Cand {
        Track*      q;
        TrackState* st;
        Team        team = Team::Unknown;
        float       cred = 0.f;
    };
    std::vector<Cand> cands;
    cands.reserve(pool.size());
    for (auto& pr : pool) {
        Track& q = *pr.first;
        TrackState& st = *pr.second;
        if (st.demotedUntil > frameNo) continue;
        if (st.flipRate() > cfg.flipRateMax) continue;

        const Team prov = assignTeam(st.feat, st.team);
        if (prov == Team::Unknown) continue;
        const float d2 = featDist2(st.feat, prov == Team::A ? cA : cB);
        if (d2 > cfg.teamRadius2) continue;

        if (prov == st.pendingTeam) {
            ++st.streak;
        } else {
            st.pendingTeam = prov;
            st.streak = 1;
        }
        if (st.streak >= cfg.confirmFrames) st.confirmed = prov;
        if (st.confirmed == Team::Unknown) continue;

        Cand c;
        c.q    = &q;
        c.st   = &st;
        c.team = st.confirmed;
        c.cred = 0.50f * std::exp(-d2 / (2.f * cfg.teamRadius2)) +
                 0.30f * std::min(1.f, static_cast<float>(st.seen) / 120.f) +
                 0.20f * st.conf;
        cands.push_back(c);
    }

    for (Team team : {Team::A, Team::B}) {
        std::vector<Cand*> mine;
        for (Cand& c : cands) if (c.team == team) mine.push_back(&c);
        if (static_cast<int>(mine.size()) <= cfg.maxPerTeam) continue;
        std::sort(mine.begin(), mine.end(),
                  [](const Cand* x, const Cand* y) { return x->cred > y->cred; });
        for (std::size_t i = static_cast<std::size_t>(cfg.maxPerTeam); i < mine.size(); ++i) {
            mine[i]->team = Team::Unknown;
            if (!useBasketballDetector) {
                mine[i]->st->demotedUntil = frameNo + cfg.demoteFrames;
            }
        }
    }

    for (Cand& c : cands) {
        Track& q = *c.q;
        TrackState& st = *c.st;
        if (c.team == Team::Unknown) continue;
        q.onCourt = true;
        q.team    = c.team;
        st.noteLabel(c.team);
    }

    if (project && feet.loaded()) {
        std::vector<Track*> players;
        for (Track& q : out.frame.tracks) {
            if (!q.onCourt || !q.visible || q.occluded) continue;
            if (std::find(edgePlayers.begin(), edgePlayers.end(), &q) != edgePlayers.end()) continue;
            players.push_back(&q);
        }
        refineShoePositions(projection, px, players, cfg.courtMarginM);
    }
    limitCourtPositions(out, spec, cfg.courtMarginM);
    out.demoted = out.pool - out.onCourt;

    for (const Track& q : out.frame.tracks) {
        if (!q.onCourt || !q.visible || q.occluded) continue;
        TrackState& st = states.at(q.id);
        st.lastCourt = q.courtM;
        st.lastCourtSec = t;
    }

    for (Track& q : out.frame.tracks) {
        if (q.visible || q.onCourt) continue;
        const auto it = states.find(q.id);
        if (it == states.end()) continue;
        const TrackState& st = it->second;
        if (st.lastCourtSec < 0.0) continue;
        if (t - st.lastCourtSec > cfg.lostHoldSec) continue;
        q.courtM = st.lastCourt;
        q.team   = Team::Unknown;
        q.onCourt = false;
    }

    if (states.size() > 512) {
        for (auto it = states.begin(); it != states.end();) {
            if (frameNo - it->second.lastUpdate > 300) it = states.erase(it);
            else ++it;
        }
    }
}

Team Pipeline::Impl::assignTeam(const ColorFeat& f, Team prev) const {
    if (!haveCenters || !f.ok) return prev;

    const float dA = featDist2(f, cA);
    const float dB = featDist2(f, cB);
    const float dm = std::min(dA, dB);
    const float dx = std::max(dA, dB);
    // Note: avoid naming variables near/far as those are macros in Windows headers
    const Team  closest = (dA <= dB) ? Team::A : Team::B;
    const Team  farther = (dA <= dB) ? Team::B : Team::A;

    if (dx > 1e-6f && dm / dx < 0.75f) return closest;

    // 2) Ambiguous evidence: hold previous team for anti-flicker, otherwise pick closer center
    if (prev != Team::Unknown) {
        const float dPrev = (prev == Team::A) ? dA : dB;
        const float dOth  = (prev == Team::A) ? dB : dA;
        return (dPrev <= dOth) ? prev : farther;
    }
    return closest;
}

} // namespace bv
