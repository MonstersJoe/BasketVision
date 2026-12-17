#include "app/Probe.h"

#include "app/Pipeline.h"
#include "core/CourtSpec.h"
#include "core/FrameCache.h"
#include "core/PathUtil.h"
#include "vision/ColorFeature.h"
#include "vision/CourtCalibrator.h"

#include "ofFileUtils.h"
#include "ofLog.h"
#include "ofUtils.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <system_error>
#include <vector>

namespace bv {
namespace {

// Overlay colors in BGR (cv::Mat writes BGR to disk)
const cv::Scalar kTeamA(232, 127, 76);     // Blue
const cv::Scalar kTeamB(61, 113, 242);     // Orange
const cv::Scalar kOff(150, 150, 150);      // Gray
const cv::Scalar kCourt(0, 220, 255);      // Yellow: projected court lines
const cv::Scalar kFoot(0, 255, 0);         // Green: foot point
const cv::Scalar kBad(60, 60, 235);        // Red: untrusted calibration
const cv::Scalar kH0(255, 0, 255);         // Magenta: initial keypoint homography H0
const cv::Scalar kKp(0, 255, 0);           // Green: keypoint

bool isAbsolutePathStr(const std::string& p) {
    if (p.size() > 1 && p[1] == ':') return true;
    if (!p.empty() && (p[0] == '/' || p[0] == '\\')) return true;
    std::filesystem::path fsPath;
    return pathutil::makeFsPath(p, fsPath) && fsPath.is_absolute();
}

std::string dataPath(const std::string& rel) {
    if (isAbsolutePathStr(rel)) return rel;
    return ofToDataPath(rel, true);
}

std::string resolveExistingInputPath(const std::string& raw) {
    if (raw.empty()) return raw;
    std::filesystem::path fsPath;
    std::error_code ec;
    if (pathutil::resolveExistingFsPath(raw, fsPath) &&
        std::filesystem::is_regular_file(fsPath, ec) && !ec) {
        return pathutil::pathToUtf8(fsPath);
    }
    if (isAbsolutePathStr(raw)) return raw;
    const std::string inData = ofToDataPath(raw, true);
    ec.clear();
    if (pathutil::resolveExistingFsPath(inData, fsPath) &&
        std::filesystem::is_regular_file(fsPath, ec) && !ec) {
        return pathutil::pathToUtf8(fsPath);
    }
    return raw;
}

void putText(cv::Mat& img, const std::string& s, cv::Point p, const cv::Scalar& c, double scale = 0.55) {
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, c, 1, cv::LINE_AA);
}

bool allFinite3x3(const cv::Mat& m) {
    if (m.empty() || m.rows != 3 || m.cols != 3) return false;
    for (int rr = 0; rr < 3; ++rr) {
        for (int cc = 0; cc < 3; ++cc) {
            const double v = (m.type() == CV_64F) ? m.at<double>(rr, cc)
                                                  : static_cast<double>(m.at<float>(rr, cc));
            if (!std::isfinite(v)) return false;
        }
    }
    return true;
}

bool invertHomography3x3(const cv::Mat& src, cv::Mat& dst) {
    if (!allFinite3x3(src)) return false;
    const double det = cv::invert(src, dst, cv::DECOMP_LU);
    if (det != 0.0 && std::isfinite(det) && allFinite3x3(dst)) return true;
    const double sv = cv::invert(src, dst, cv::DECOMP_SVD);
    return sv > 0.0 && std::isfinite(sv) && allFinite3x3(dst);
}

cv::Mat readImageUtf8(const std::string& path, int flags) {
    std::filesystem::path fsPath;
    if (!pathutil::makeFsPath(path, fsPath)) return {};
    std::ifstream ifs(fsPath, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<unsigned char> buf(static_cast<std::size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    return cv::imdecode(buf, flags);
}

bool writePngUtf8(const std::string& path, const cv::Mat& img) {
    if (img.empty()) return false;
    std::filesystem::path fsPath;
    if (!pathutil::makeFsPath(path, fsPath)) return false;
    std::error_code ec;
    if (fsPath.has_parent_path()) {
        std::filesystem::create_directories(fsPath.parent_path(), ec);
    }
    std::vector<unsigned char> encoded;
    if (!cv::imencode(".png", img, encoded)) return false;
    std::ofstream ofs(fsPath, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
    ofs.flush();
    return static_cast<bool>(ofs);
}

// Project metric court lines back onto the image using an image->court homography.
// Returns the number of line segments actually drawn.
int drawCourtFromImageToCourtH(cv::Mat& img, const cv::Mat& imgToCourt, const CourtSpec& spec,
                               const cv::Scalar& color, int thickness) {
    if (imgToCourt.empty()) return 0;
    cv::Mat courtToImage;
    if (!invertHomography3x3(imgToCourt, courtToImage)) {
        ofLogWarning("Probe") << "drawCourtFromImageToCourtH: singular or non-finite homography";
        return 0;
    }
    cv::Mat H32;
    courtToImage.convertTo(H32, CV_32F);

    std::vector<ofPolyline> lines;
    buildCourtLines(spec, lines);

    const cv::Rect bounds(0, 0, img.cols, img.rows);
    int segments = 0;
    std::vector<cv::Point2f> src, dst;
    for (const ofPolyline& pl : lines) {
        const std::vector<glm::vec3>& vs = pl.getVertices();
        if (vs.size() < 2) continue;
        src.clear();
        for (const glm::vec3& v : vs) src.emplace_back(v.x, v.y);
        cv::perspectiveTransform(src, dst, H32);
        for (std::size_t i = 0; i + 1 < dst.size(); ++i) {
            const cv::Point2f& a = dst[i];
            const cv::Point2f& b = dst[i + 1];
            if (!std::isfinite(a.x) || !std::isfinite(a.y) ||
                !std::isfinite(b.x) || !std::isfinite(b.y)) continue;
            if (std::fabs(a.x) > 1e5f || std::fabs(a.y) > 1e5f) continue;
            if (std::fabs(b.x) > 1e5f || std::fabs(b.y) > 1e5f) continue;
            cv::Point p0(cvRound(a.x), cvRound(a.y));
            cv::Point p1(cvRound(b.x), cvRound(b.y));
            if (!cv::clipLine(bounds, p0, p1)) continue;
            cv::line(img, p0, p1, color, thickness, cv::LINE_AA);
            ++segments;
        }
    }
    return segments;
}

// Draw court lines back onto the image using a court->image homography.
int drawCourtOnImage(cv::Mat& img, const CourtModel& model, const CourtSpec& spec) {
    std::vector<ofPolyline> lines;
    buildCourtLines(spec, lines);

    const cv::Rect bounds(0, 0, img.cols, img.rows);
    int segments = 0;
    for (const ofPolyline& pl : lines) {
        const std::vector<glm::vec3>& vs = pl.getVertices();
        if (vs.size() < 2) continue;
        for (std::size_t i = 0; i + 1 < vs.size(); ++i) {
            const glm::vec2 a = model.courtToImage({vs[i].x, vs[i].y});
            const glm::vec2 b = model.courtToImage({vs[i + 1].x, vs[i + 1].y});
            if (!std::isfinite(a.x) || !std::isfinite(a.y) ||
                !std::isfinite(b.x) || !std::isfinite(b.y)) continue;
            if (std::fabs(a.x) > 1e5f || std::fabs(a.y) > 1e5f) continue;
            if (std::fabs(b.x) > 1e5f || std::fabs(b.y) > 1e5f) continue;

            cv::Point p0(cvRound(a.x), cvRound(a.y));
            cv::Point p1(cvRound(b.x), cvRound(b.y));
            if (!cv::clipLine(bounds, p0, p1)) continue;
            cv::line(img, p0, p1, kCourt, 2, cv::LINE_AA);
            ++segments;
        }
    }
    return segments;
}

// Single-frame calibration debug: draw H0 (keypoint RANSAC) and refined H in two colors.
int runCalibDebug(const ProbeOptions& opt, const std::string& dir) {
    CourtCalibrator calib;
    const std::string kpModel = Pipeline::resolveCourtKeypointModel("models/court_keypoints.onnx");
    if (!calib.load(dataPath(kpModel),
                    ofToDataPath("courts/fiba.json", true))) {
        ofLogError("Probe") << "failed to load court calibrator: " << kpModel;
        return 10;
    }

    FrameCache cache;
    const std::string cacheDir =
        FrameCache::cacheDirFor(ofToDataPath("cache", true), opt.video);
    if (!cache.open(cacheDir)) {
        ofLogError("Probe") << "failed to open frame cache: " << cacheDir;
        return 11;
    }
    const int idx = std::max(0, std::min(opt.start, cache.frameCount() - 1));
    ofPixels px;
    if (!cache.readFrame(idx, px)) {
        ofLogError("Probe") << "failed to read frame: " << idx;
        return 12;
    }

    const CalibResult r = calib.calibrate(px);
    const CalibDebug& d = calib.debug();
    if (!r.ok) {
        ofLogError("Probe") << "calibration failed on frame " << idx;
        return 13;
    }

    CourtSpec spec;
    const std::string specPath = ofToDataPath("courts/fiba.json", true);
    if (!spec.loadFromJson(specPath)) {
        ofLogError("Probe") << "failed to load court spec: " << specPath;
        return 14;
    }

    std::printf("\nCALIB DEBUG  frame=%d\n", idx);
    std::printf("  ok=%d mode=%s score=%.4f\n", r.ok ? 1 : 0, r.mode.c_str(), r.score);
    std::printf("  keypoints (visThr=%.2f) : %d   (at 0.60: %d, raw: %d)\n",
                r.visThreshold, r.keypoints, d.keypointsAt060, d.keypointsRaw);
    std::printf("  ransac inliers          : %d / %d\n", r.inliers, r.keypoints);
    std::printf("  kp RMS px  before/after : %.2f / %.2f\n", d.kpRmsBeforePx, d.kpRmsAfterPx);
    std::printf("  kp mean px before/after : %.2f / %.2f\n", d.kpMeanBeforePx, d.kpMeanAfterPx);
    std::printf("  paint IoU  before/after : %.4f / %.4f   (paintable=%d)\n", d.iouBefore,
                d.iouAfter, d.paintable ? 1 : 0);
    std::printf("  cost       before/after : %.5f / %.5f\n", d.costBefore, d.costAfter);
    std::printf("  timing ms  kp=%.0f det=%.0f seg=%.0f refine=%.0f total=%.0f\n",
                d.keypointMs, d.detectMs, d.segmentMs, d.refineMs, d.totalMs);
    std::printf("  people boxes            : %d (detectorOk=%d)\n", d.peopleBoxes,
                d.detectorOk ? 1 : 0);

    // Print raw 3x3 court->image and image->court matrices for offline ground-truth comparison (report Table 1)
    {
        cv::Mat H;
        r.H.convertTo(H, CV_64F);           // r.H is image->court
        cv::Mat Hi;
        if (!invertHomography3x3(H, Hi)) {
            ofLogWarning("Probe") << "runCalibDebug: singular or non-finite H on frame " << idx;
        } else {
            std::printf("  H_court2image:");
            for (int rr = 0; rr < 3; ++rr) {
                for (int cc = 0; cc < 3; ++cc) {
                    std::printf(" %.10g", Hi.at<double>(rr, cc));
                }
            }
            std::printf("\n");
        }
        std::printf("  H_image2court:");
        for (int rr = 0; rr < 3; ++rr) {
            for (int cc = 0; cc < 3; ++cc) {
                std::printf(" %.10g", H.at<double>(rr, cc));
            }
        }
        std::printf("\n");
    }

    cv::Mat rgb(static_cast<int>(px.getHeight()), static_cast<int>(px.getWidth()), CV_8UC3, px.getData());
    cv::Mat img;
    cv::cvtColor(rgb, img, cv::COLOR_RGB2BGR);

    // Magenta = H0 (unrefined), Yellow = refined H
    const int n0 = drawCourtFromImageToCourtH(img, d.H0, spec, kH0, 1);
    const int n1 = drawCourtFromImageToCourtH(img, r.H, spec, kCourt, 2);

    for (std::size_t i = 0; i < d.imagePts.size(); ++i) {
        const cv::Point2f& p = d.imagePts[i];
        cv::circle(img, cv::Point(cvRound(p.x), cvRound(p.y)), 5, kKp, 2, cv::LINE_AA);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.1f,%.1f", d.courtPts[i].x, d.courtPts[i].y);
        cv::putText(img, buf, cv::Point(cvRound(p.x) + 6, cvRound(p.y) - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    }
    if (d.paintable) {
        cv::rectangle(img, d.roi, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
    }

    char head[256];
    std::snprintf(head, sizeof(head), "f=%d  kp=%d  rms=%.2fpx  IoU %.3f->%.3f  score=%.3f",
                  idx, r.keypoints, d.kpRmsBeforePx, d.iouBefore, d.iouAfter, r.score);
    putText(img, head, cv::Point(12, 26), cv::Scalar(120, 255, 120), 0.6);
    putText(img, "magenta = H0 (keypoint RANSAC)   yellow = refined H", cv::Point(12, 52),
            cv::Scalar(230, 230, 230), 0.5);
    std::printf("  segments H0=%d refined=%d\n", n0, n1);

    char idxBuf[32];
    std::snprintf(idxBuf, sizeof(idxBuf), "%05d", idx);
    const std::string name = ofFilePath::join(dir, opt.prefix + "_calibdbg_" + idxBuf + ".png");
    if (!writePngUtf8(name, img)) {
        ofLogError("Probe") << "failed to write image: " << name;
        return 15;
    }
    std::printf("  overlay -> %s\n", name.c_str());
    return 0;
}

// Team sample montage: crop the torso of each on-court player in this frame and
// group them by team in a single image for quick visual verification of clustering
// (also used as the team-assignment figure in the report).
int runTeamPatch(const ProbeOptions& opt, const std::string& dir) {
    PipelineConfig cfg;
    Pipeline pipe;
    if (!pipe.init(cfg)) return 20;
    if (!pipe.openVideo(opt.video, true)) return 21;

    const int idx = std::max(0, std::min(opt.start, pipe.frameCount() - 1));
    // Warm up on preceding frames: the tracker needs consecutive hits to confirm
    // tracks and calibration attempts every 3 frames, so jumping straight to idx
    // would produce a false "uncalibrated first frame" result.
    const int warmFrom = std::max(0, idx - 12);
    for (int w = warmFrom; w < idx; ++w) {
        FrameResult warm;
        pipe.analyseFrame(w, warm);
    }
    FrameResult r;
    if (!pipe.analyseFrame(idx, r)) return 22;
    ofPixels px;
    if (!pipe.readFramePixels(idx, px)) return 23;

    struct Cell {
        cv::Mat   patch;
        cv::Mat   region;      // Actual sampled region (central torso band) used for color statistics
        Team      team = Team::Unknown;
        int       id   = -1;
        ColorFeat f;
    };
    std::vector<Cell> cells;
    for (const Track& t : r.frame.tracks) {
        if (!t.onCourt) continue;
        const int x0 = std::max(0, static_cast<int>(t.box.x));
        const int y0 = std::max(0, static_cast<int>(t.box.y));
        const int x1 = std::min(static_cast<int>(px.getWidth()), static_cast<int>(t.box.x + t.box.width));
        const int y1 = std::min(static_cast<int>(px.getHeight()), static_cast<int>(t.box.y + t.box.height));
        if (x1 - x0 < 8 || y1 - y0 < 16) continue;
        cv::Mat rgb(static_cast<int>(px.getHeight()), static_cast<int>(px.getWidth()), CV_8UC3, px.getData());
        cv::Mat crop = rgb(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
        cv::cvtColor(crop, crop, cv::COLOR_RGB2BGR);
        cv::resize(crop, crop, cv::Size(96, 96), 0, 0, cv::INTER_AREA);

        // Sampling window matching ColorFeature.h exactly
        const int rx0 = std::max(0, static_cast<int>(t.box.x + t.box.width * 0.30f));
        const int ry0 = std::max(0, static_cast<int>(t.box.y + t.box.height * 0.18f));
        const int rx1 = std::min(static_cast<int>(px.getWidth()), static_cast<int>(t.box.x + t.box.width * 0.70f));
        const int ry1 = std::min(static_cast<int>(px.getHeight()), static_cast<int>(t.box.y + t.box.height * 0.45f));
        cv::Mat region;
        if (rx1 - rx0 >= 4 && ry1 - ry0 >= 4) {
            region = rgb(cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0)).clone();
            cv::cvtColor(region, region, cv::COLOR_RGB2BGR);
            cv::resize(region, region, cv::Size(96, 96), 0, 0, cv::INTER_AREA);
        }
        cells.push_back(Cell{crop, region, t.team, t.id, torsoFeature(px, t.box)});
    }
    std::stable_sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) {
        return static_cast<int>(a.team) < static_cast<int>(b.team);
    });

    const int cols = std::max(1, std::min(8, static_cast<int>(cells.size())));
    const int rows = std::max(1, (static_cast<int>(cells.size()) + cols - 1) / cols);
    const int cw = 110, ch = 126;
    cv::Mat montage(rows * ch * 2 + 8, cols * cw + 8, CV_8UC3, cv::Scalar(18, 23, 30));
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const int c  = static_cast<int>(i) % cols;
        const int rr = static_cast<int>(i) / cols;
        const cv::Rect dst(4 + c * cw, 4 + rr * ch, 96, 96);
        cells[i].patch.copyTo(montage(dst));
        const cv::Rect dst2(4 + c * cw, 4 + (rows + rr) * ch, 96, 96);
        if (!cells[i].region.empty()) cells[i].region.copyTo(montage(dst2));
        const cv::Scalar col = (cells[i].team == Team::A) ? kTeamA
                            : (cells[i].team == Team::B) ? kTeamB : kOff;
        cv::rectangle(montage, dst, col, 2);
        cv::rectangle(montage, dst2, col, 2);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%c #%d",
                      cells[i].team == Team::A ? 'A' : cells[i].team == Team::B ? 'B' : '?',
                      cells[i].id);
        putText(montage, buf, cv::Point(dst.x, dst2.y + 112), col, 0.42);
        std::snprintf(buf, sizeof(buf), "v=%.2f s=%.2f", static_cast<double>(cells[i].f.v),
                      std::hypot(static_cast<double>(cells[i].f.a), static_cast<double>(cells[i].f.b)));
        putText(montage, buf, cv::Point(dst.x, dst2.y + 124), cv::Scalar(180, 190, 200), 0.35);
    }
    putText(montage, "top = bounding box, bottom = sampled torso band", cv::Point(4, montage.rows - 4),
            cv::Scalar(220, 220, 220), 0.4);

    char idxBuf[32];
    std::snprintf(idxBuf, sizeof(idxBuf), "%05d", idx);
    const std::string name = ofFilePath::join(dir, opt.prefix + "_teampatch_" + idxBuf + ".png");
    if (!writePngUtf8(name, montage)) {
        ofLogError("Probe") << "failed to write image: " << name;
        return 24;
    }
    std::printf("TEAM PATCH  frame=%d  on-court=%d  A=%d B=%d\n", idx, r.onCourt, r.teamA, r.teamB);
    std::printf("  calib: valid=%d trusted=%d mode=%s score=%.3f kpRms=%.2f hi=%d shift=%.1f reason=%s\n",
                r.calib.valid ? 1 : 0, r.calib.trusted ? 1 : 0,
                r.calib.mode.empty() ? "-" : r.calib.mode.c_str(),
                static_cast<double>(r.calib.score), static_cast<double>(r.calib.kpRmsPx),
                r.calib.heldFrames, r.calib.motionShiftPx, r.calib.reason.c_str());
    std::printf("  detections=%d  tracks=%d\n", r.detections,
                static_cast<int>(r.frame.tracks.size()));
    for (const Cell& c : cells) {
        std::printf("  #%d  team=%c  a=%+.3f b=%+.3f v=%.3f  ok=%d\n", c.id,
                    c.team == Team::A ? 'A' : c.team == Team::B ? 'B' : '?',
                    static_cast<double>(c.f.a), static_cast<double>(c.f.b),
                    static_cast<double>(c.f.v), c.f.ok ? 1 : 0);
    }
    std::printf("  montage -> %s\n", name.c_str());
    return 0;
}

} // namespace

// Calibrate a single PNG directly (for ground-truth comparison when only annotated
// still frames are available without corresponding video frame indices).
int runCalibPng(const ProbeOptions& opt) {
    const std::string path = resolveExistingInputPath(opt.video);
    cv::Mat bgr = readImageUtf8(path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        ofLogError("Probe") << "failed to read image: " << path;
        return 30;
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    ofPixels px;
    px.allocate(rgb.cols, rgb.rows, OF_PIXELS_RGB);
    std::memcpy(px.getData(), rgb.data, static_cast<std::size_t>(rgb.total() * 3));

    CourtCalibrator calib;
    const std::string kpModel = Pipeline::resolveCourtKeypointModel("models/court_keypoints.onnx");
    if (!calib.load(dataPath(kpModel),
                    ofToDataPath("courts/nba.json", true))) {
        ofLogError("Probe") << "failed to load court calibrator: " << kpModel;
        return 31;
    }
    const CalibResult r = calib.calibrate(px);
    const CalibDebug&  d = calib.debug();

    std::printf("\nCALIB PNG  %s  (%zux%zu)\n", path.c_str(), px.getWidth(), px.getHeight());
    std::printf("  ok=%d mode=%s score=%.4f kpRms=%.2f kp=%d inliers=%d visThr=%.2f\n",
                r.ok ? 1 : 0, r.mode.c_str(), r.score, r.kpRmsPx, r.keypoints, r.inliers,
                r.visThreshold);
    std::printf("  paint IoU before/after: %.4f / %.4f  (paintable=%d)\n", d.iouBefore, d.iouAfter,
                d.paintable ? 1 : 0);
    if (!r.ok) return 32;

    cv::Mat H, Hi;
    r.H.convertTo(H, CV_64F);
    if (!invertHomography3x3(H, Hi)) {
        ofLogWarning("Probe") << "runCalibPng: singular or non-finite homography";
        return 33;
    }
    std::printf("  H_court2image:");
    for (int rr = 0; rr < 3; ++rr)
        for (int cc = 0; cc < 3; ++cc) std::printf(" %.10g", Hi.at<double>(rr, cc));
    std::printf("\n");
    std::printf("  H_image2court:");
    for (int rr = 0; rr < 3; ++rr)
        for (int cc = 0; cc < 3; ++cc) std::printf(" %.10g", H.at<double>(rr, cc));
    std::printf("\n");
    return 0;
}

int runProbe(const ProbeOptions& opt) {
    if (opt.video.empty()) {
        ofLogError("Probe") << "missing video path";
        return 1;
    }

    if (opt.calibPng) return runCalibPng(opt);

    const std::string outDir = dataPath(opt.outDir.empty() ? std::string("eval/probe") : opt.outDir);
    {
        std::filesystem::path dirFs;
        std::error_code ec;
        if (pathutil::makeFsPath(outDir, dirFs)) {
            std::filesystem::create_directories(dirFs, ec);
        } else {
            ofDirectory::createDirectory(outDir, true, true);
        }
    }
    if (opt.calibDbg) return runCalibDebug(opt, outDir);
    if (opt.teamPatch) return runTeamPatch(opt, outDir);

    PipelineConfig cfg;
    Pipeline pipe;
    if (!pipe.init(cfg)) {
        ofLogError("Probe") << "pipeline init failed";
        return 2;
    }
    if (!pipe.openVideo(opt.video, true)) {
        ofLogError("Probe") << "openVideo failed: " << opt.video;
        return 3;
    }

    const int total = pipe.frameCount();
    if (total <= 0) {
        ofLogError("Probe") << "frame count is 0";
        return 4;
    }
    int start = std::max(0, opt.start);
    int end   = (opt.count <= 0) ? total : std::min(total, start + opt.count);
    if (start >= end) {
        ofLogError("Probe") << "empty frame range [" << start << "," << end << ")";
        return 5;
    }

    const std::string& dir = outDir;

    std::ofstream csv, csvDets;
    if (opt.csv) {
        const std::string p = ofFilePath::join(dir, opt.prefix + "_detail.csv");
        std::filesystem::path pFs;
        if (pathutil::makeFsPath(p, pFs)) csv.open(pFs, std::ios::out | std::ios::trunc);
        else csv.open(p, std::ios::out | std::ios::trunc);
        if (csv) {
            csv << "frame,time,det,onCourt,offCourt,A,B,calibValid,calibTrusted,mode,score,shift,"
                   "id,team,onCourtFlag,hadProjection,footX,footY,courtX,courtY,boxX,boxY,boxW,boxH\n";
        } else {
            ofLogError("Probe") << "failed to open CSV: " << p;
        }
        const std::string pd = ofFilePath::join(dir, opt.prefix + "_dets.csv");
        std::filesystem::path pdFs;
        if (pathutil::makeFsPath(pd, pdFs)) csvDets.open(pdFs, std::ios::out | std::ios::trunc);
        else csvDets.open(pd, std::ios::out | std::ios::trunc);
        if (csvDets) csvDets << "frame,score,boxX,boxY,boxW,boxH\n";
        else ofLogError("Probe") << "failed to open CSV: " << pd;
    }

    int    okFrames = 0, trustFrames = 0, sumDets = 0, sumOn = 0, sumOff = 0;
    int    sumA = 0, sumB = 0, sumUnknownOn = 0, sumPool = 0, sumDemoted = 0;
    double sumCourtX = 0.0, sumCourtY = 0.0;
    int    nProj = 0;

    for (int i = start; i < end; ++i) {
        FrameResult r;
        if (!pipe.analyseFrame(i, r)) continue;
        ++okFrames;
        sumDets += r.detections;
        sumOn   += r.onCourt;
        sumOff  += r.offCourt;
        sumA    += r.teamA;
        sumPool += r.pool;
        sumDemoted += r.demoted;
        sumB    += r.teamB;
        if (r.calib.valid) ++trustFrames;

        if (opt.csv && csvDets.is_open()) {
            for (const Detection& d : r.dets) {
                csvDets << r.frame.frameIndex << ',' << d.score << ',' << d.box.x << ',' << d.box.y
                        << ',' << d.box.width << ',' << d.box.height << '\n';
            }
        }

        if (opt.csv && csv.is_open()) {
            for (const Track& t : r.frame.tracks) {
                const bool proj = std::isfinite(t.courtM.x) && std::isfinite(t.courtM.y);
                if (proj) {
                    sumCourtX += t.courtM.x;
                    sumCourtY += t.courtM.y;
                    ++nProj;
                } else {
                    ++sumUnknownOn;
                }
                csv << r.frame.frameIndex << ',' << r.frame.timeSec << ',' << r.detections << ','
                    << r.onCourt << ',' << r.offCourt << ',' << r.teamA << ',' << r.teamB << ','
                    << (r.calib.valid ? 1 : 0) << ',' << (r.calib.trusted ? 1 : 0) << ','
                    << (r.calib.mode.empty() ? "-" : r.calib.mode) << ',' << r.calib.score << ','
                    << r.calib.motionShiftPx << ',' << t.id << ',' << static_cast<int>(t.team) << ','
                    << (t.onCourt ? 1 : 0) << ',' << (proj ? 1 : 0);
                if (proj) csv << ',' << t.footPx.x << ',' << t.footPx.y << ',' << t.courtM.x << ',' << t.courtM.y;
                else      csv << ",,,,";
                csv << ',' << t.box.x << ',' << t.box.y << ',' << t.box.width << ',' << t.box.height << '\n';
            }
        }

        if (opt.every > 0 && ((i - start) % opt.every) == 0) {
            ofPixels px;
            if (!pipe.readFramePixels(i, px)) continue;
            cv::Mat rgb(static_cast<int>(px.getHeight()), static_cast<int>(px.getWidth()), CV_8UC3,
                        px.getData());
            cv::Mat img;
            cv::cvtColor(rgb, img, cv::COLOR_RGB2BGR);

            const CourtModel cm = pipe.courtModel();
            if (r.calib.valid && cm.isCalibrated()) {
                drawCourtOnImage(img, cm, pipe.spec());
            }

            for (const Track& t : r.frame.tracks) {
                const bool proj = std::isfinite(t.courtM.x) && std::isfinite(t.courtM.y);
                cv::Scalar c = kOff;
                if (t.team == Team::A)      c = kTeamA;
                else if (t.team == Team::B) c = kTeamB;
                const int thick = t.onCourt ? 2 : 1;
                cv::rectangle(img,
                              cv::Rect(cvRound(t.box.x), cvRound(t.box.y), cvRound(t.box.width),
                                       cvRound(t.box.height)),
                              c, thick, cv::LINE_AA);
                cv::circle(img, cv::Point(cvRound(t.footPx.x), cvRound(t.footPx.y)), 3, kFoot, -1,
                           cv::LINE_AA);
                if (proj && std::fabs(t.courtM.x) < 200.f && std::fabs(t.courtM.y) < 200.f) {
                    char buf[96];
                    std::snprintf(buf, sizeof(buf), "#%d %c (%.1f,%.1f)m%s", t.id,
                                  t.team == Team::A ? 'A' : (t.team == Team::B ? 'B' : '-'),
                                  static_cast<double>(t.courtM.x), static_cast<double>(t.courtM.y),
                                  t.onCourt ? "" : " out");
                    putText(img, buf, cv::Point(cvRound(t.box.x), cvRound(t.box.y) - 6), c, 0.45);
                } else {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "#%d n/a", t.id);
                    putText(img, buf, cv::Point(cvRound(t.box.x), cvRound(t.box.y) - 6), kOff, 0.45);
                }
            }

            char head[256];
            std::snprintf(head, sizeof(head),
                          "f=%d  det=%d  on=%d  off=%d  A=%d B=%d   calib=%s %s%s score=%.2f",
                          r.frame.frameIndex, r.detections, r.onCourt, r.offCourt, r.teamA, r.teamB,
                          r.calib.valid ? "OK" : "LOST",
                          r.calib.mode.empty() ? "" : r.calib.mode.c_str(),
                          r.calib.trusted ? "" : "(untrusted)", static_cast<double>(r.calib.score));
            putText(img, head, cv::Point(12, 26), r.calib.trusted ? cv::Scalar(120, 255, 120) : kBad, 0.6);
            if (!r.calib.valid || !r.calib.trusted) {
                putText(img, "reason: " + r.calib.reason, cv::Point(12, 52), kBad, 0.55);
            }

            char idxBuf[32];
            std::snprintf(idxBuf, sizeof(idxBuf), "%05d", i);
            const std::string name = ofFilePath::join(dir, opt.prefix + "_" + idxBuf + ".png");
            if (!writePngUtf8(name, img)) {
                ofLogWarning("Probe") << "failed to write overlay PNG: " << name;
            }
        }

        if (((i - start) % 25) == 0) std::printf(".");
        std::fflush(stdout);
    }
    if (opt.csv) csv.close();
    if (opt.csv) csvDets.close();

    const int n = std::max(1, okFrames);
    const double dN = static_cast<double>(n);
    std::printf("\n\nPROBE SUMMARY  (%s, frames [%d,%d))\n", opt.video.c_str(), start, end);
    std::printf("  frames            : %d\n", okFrames);
    std::printf("  calib valid       : %d (%.1f%%)\n", trustFrames, 100.0 * trustFrames / dN);
    std::printf("  mean detections   : %.2f\n", static_cast<double>(sumDets) / dN);
    std::printf("  mean on-court     : %.2f\n", static_cast<double>(sumOn) / dN);
    std::printf("  mean pool/demoted : %.2f / %.2f\n", static_cast<double>(sumPool) / dN,
                static_cast<double>(sumDemoted) / dN);
    std::printf("  mean off-court    : %.2f\n", static_cast<double>(sumOff) / dN);
    std::printf("  mean team A/B     : %.2f / %.2f\n",
                static_cast<double>(sumA) / dN, static_cast<double>(sumB) / dN);
    std::printf("  tracks w/o proj   : %d\n", sumUnknownOn);
    if (nProj > 0) {
        std::printf("  mean projected    : (%.2f, %.2f) m  over %d tracks\n",
                    sumCourtX / nProj, sumCourtY / nProj, nProj);
    }
    std::printf("  output dir        : %s\n", dir.c_str());
    return 0;
}

// Ablation study: run multiple configurations over the same frame range (report Table 4).
int runAblation(const AblationOptions& opt) {
    struct Variant {
        const char*        name;
        PipelineConfig (*make)();
    };

    auto base = []() { return PipelineConfig(); };
    auto noTrack = []() {
        PipelineConfig c;
        c.useCameraTracking = false;   // Recalibrate only on drift instead of tracking camera motion
        return c;
    };
    auto wideMargin = []() {
        PipelineConfig c;
        c.courtMarginM = 1.0f;         // Relax court boundary margin to 1.0 m
        return c;
    };
    auto tightDet = []() {
        PipelineConfig c;
        c.detConf = 0.35f;             // Tighten detection confidence threshold
        return c;
    };
    auto noFilter = []() {
        PipelineConfig c;
        c.filterBeforeTrack = false;   // Legacy order: track first, filter afterwards
        return c;
    };
    auto noTeam = []() {
        PipelineConfig c;
        c.teamWindowSamples = 16;      // Shrink window to minimum -> team color model barely updates
        c.teamEveryFrames   = 100000;
        return c;
    };

    const Variant variants[] = {
        {"full (camera tracking, margin 0.5)", base},
        {"no camera tracking", noTrack},
        {"court margin 1.0 m", wideMargin},
        {"detector conf 0.35", tightDet},
        {"no court filter before tracking", noFilter},
        {"team model frozen", noTeam},
    };

    std::printf("\nABLATION  %s  frames [%d,%d)\n", opt.video.c_str(), opt.start,
                opt.start + opt.count);
    std::printf("%-38s %8s %8s %8s %8s %8s %8s %9s %9s\n", "variant", "valid%", "onCourt", "A", "B",
                "metricA%", "ms/frame", "jit px", "id%");

    for (const Variant& v : variants) {
        Pipeline pipe;
        if (!pipe.init(v.make())) {
            std::printf("  %-36s  init failed\n", v.name);
            continue;
        }
        if (!pipe.openVideo(opt.video, true)) {
            std::printf("  %-36s  openVideo failed\n", v.name);
            continue;
        }
        const int start = std::max(0, opt.start);
        const int end   = std::min(pipe.frameCount(), start + std::max(1, opt.count));
        const glm::vec2 probeC{pipe.spec().length * 0.5f, pipe.spec().width * 0.5f};

        int okFrames = 0, validFrames = 0, sumOn = 0, sumA = 0, sumB = 0, validA = 0;
        std::set<int> ids;
        double jitterSum = 0.0;
        int    jitterN = 0;
        bool   havePrev = false;
        glm::vec2 prev{0.f, 0.f};

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = start; i < end; ++i) {
            FrameResult r;
            if (!pipe.analyseFrame(i, r)) continue;
            ++okFrames;
            if (r.calib.valid) ++validFrames;
            sumOn += r.onCourt;
            sumA  += r.teamA;
            sumB  += r.teamB;
            if (r.metricsA.valid) ++validA;
            for (const Track& tr : r.frame.tracks) ids.insert(tr.id);

            // Top-down view jitter: frame-to-frame image-space displacement of the projected
            // court center. With a mostly static camera, smaller values mean steadier calibration.
            const CourtModel cm = pipe.courtModel();
            if (r.calib.valid && cm.isCalibrated()) {
                const glm::vec2 p = cm.courtToImage(probeC);
                if (std::isfinite(p.x) && std::isfinite(p.y)) {
                    if (havePrev) {
                        jitterSum += std::hypot(static_cast<double>(p.x - prev.x),
                                                static_cast<double>(p.y - prev.y));
                        ++jitterN;
                    }
                    prev = p;
                    havePrev = true;
                }
            } else {
                havePrev = false;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = (okFrames > 0)
                              ? std::chrono::duration<double, std::milli>(t1 - t0).count() / okFrames
                              : 0.0;
        const double n = std::max(1, okFrames);
        std::printf("%-38s %7.1f%% %8.2f %8.2f %8.2f %7.1f%% %8.1f %9.2f %9.1f\n", v.name,
                    100.0 * validFrames / n, sumOn / n, sumA / n, sumB / n, 100.0 * validA / n, ms,
                    jitterN > 0 ? jitterSum / jitterN : 0.0,
                    100.0 * static_cast<double>(ids.size()) / n);
        std::fflush(stdout);
    }
    std::printf("\n");
    return 0;
}

} // namespace bv
