#include "ofApp.h"
#include "core/PathUtil.h"
#include "ui/Theme.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

#ifdef _WIN32
#include <commdlg.h>
#endif

using bv::Team;

namespace {

// Opens a native video file dialog by loading comdlg32.dll dynamically so headless
// CLI/test runs never pull USER32/COMDLG32 into the static import table.
std::string browseVideoFileUtf8() {
#ifdef _WIN32
    HMODULE mod = LoadLibraryExW(L"comdlg32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return {};
    using GetOpenFileNameWFn = BOOL(WINAPI*)(LPOPENFILENAMEW);
    auto fn = reinterpret_cast<GetOpenFileNameWFn>(GetProcAddress(mod, "GetOpenFileNameW"));
    std::string result;
    if (fn) {
        std::vector<wchar_t> buf(4096, L'\0');
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof(ofn);
        ofn.lpstrFilter = L"Video Files (*.mp4;*.mkv;*.mov;*.avi;*.webm)\0*.mp4;*.mkv;*.mov;*.avi;*.webm\0All Files (*.*)\0*.*\0";
        ofn.lpstrFile   = buf.data();
        ofn.nMaxFile    = static_cast<DWORD>(buf.size());
        ofn.lpstrTitle  = L"Select NBA Video File (MP4/MKV/MOV)";
        ofn.Flags       = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if (fn(&ofn) && buf[0] != L'\0') {
            const int need = WideCharToMultiByte(CP_UTF8, 0, buf.data(), -1, nullptr, 0, nullptr, nullptr);
            if (need > 1) {
                result.resize(static_cast<std::size_t>(need - 1));
                WideCharToMultiByte(CP_UTF8, 0, buf.data(), -1, result.data(), need, nullptr, nullptr);
            }
        }
    }
    FreeLibrary(mod);
    return result;
#else
    return {};
#endif
}

std::string fileNameOfLocal(const std::string& p) {
    const std::size_t k = p.find_last_of("/\\");
    return (k == std::string::npos) ? p : p.substr(k + 1u);
}

bool findTrackCourtM(const bv::FrameTracks& frame, int selectionId, float maxX, float maxY, glm::vec2& outCourtM) {
    if (selectionId < 0) return false;
    const bv::Track* best = nullptr;
    for (const bv::Track& tr : frame.tracks) {
        if (tr.selectionId() != selectionId) continue;
        if (!tr.onCourt && !tr.replayEstimated) continue;
        if (!std::isfinite(tr.courtM.x) || !std::isfinite(tr.courtM.y)) continue;
        if (tr.onCourt && !tr.replayEstimated) {
            best = &tr;
            break;
        }
        if (best == nullptr) {
            best = &tr;
        }
    }
    if (best == nullptr) return false;
    outCourtM.x = std::clamp(best->courtM.x, 0.f, maxX);
    outCourtM.y = std::clamp(best->courtM.y, 0.f, maxY);
    return true;
}

int findVideoSnapPlayer(const bv::ui::Layout& L, const bv::ui::RealVideoView& view,
                        const glm::vec2& pt, int excludeSelectionId = -1,
                        float snapRadiusM = bv::ui::Chalkboard::kSnapRadiusM) {
    if (!view.videoImg || !view.videoImg->isAllocated() || !view.displayFrame) return -1;
    const ofRectangle lb = bv::ui::videoLetterboxRect(L);
    if (!lb.inside(pt.x, pt.y)) return -1;

    auto isSnapEligible = [&](int sid) -> bool {
        if (sid < 0 || sid == excludeSelectionId) return false;
        for (const bv::Track& t : view.displayFrame->tracks) {
            if (t.selectionId() == sid && (t.onCourt || t.replayEstimated) &&
                std::isfinite(t.courtM.x) && std::isfinite(t.courtM.y)) {
                return true;
            }
        }
        return false;
    };

    const int snapId = bv::ui::hitTestVideoPlayer(L, view, pt);
    if (isSnapEligible(snapId)) return snapId;

    const ofRectangle vr = bv::ui::videoContentRect(L, view.videoZoom, view.videoPanNorm);
    const float sx = vr.width / std::max(1.f, static_cast<float>(view.videoImg->getWidth()));
    const float sy = vr.height / std::max(1.f, static_cast<float>(view.videoImg->getHeight()));

    if (snapId >= 0) {
        int   altId   = -1;
        float altDist = 1e9f;
        for (const bv::Track& t : view.displayFrame->tracks) {
            if (!t.visible || (!t.onCourt && !t.replayEstimated) || t.box.width < 4.f || t.box.height < 4.f) continue;
            if (!std::isfinite(t.courtM.x) || !std::isfinite(t.courtM.y)) continue;
            const int sid = t.selectionId();
            if (sid < 0 || sid == excludeSelectionId) continue;
            const ofRectangle boxR(vr.x + t.box.x * sx, vr.y + t.box.y * sy,
                                   t.box.width * sx, t.box.height * sy);
            if (!boxR.inside(pt.x, pt.y)) continue;
            const glm::vec2 ctr(boxR.x + boxR.width * 0.5f, boxR.y + boxR.height * 0.5f);
            const float d = glm::distance(ctr, pt);
            if (d < altDist) {
                altDist = d;
                altId   = sid;
            }
        }
        if (altId >= 0) return altId;
    }

    const float snapScale = std::clamp(snapRadiusM, bv::FloorTunerParams::kMinSnapRadiusM,
                                       bv::FloorTunerParams::kMaxSnapRadiusM) / bv::ui::Chalkboard::kSnapRadiusM;
    const float footMaxPx = 24.f * snapScale * L.sx;
    int   bestId   = -1;
    float bestDist = footMaxPx;
    for (const bv::Track& t : view.displayFrame->tracks) {
        if (!t.visible || !t.onCourt) continue;
        if (!std::isfinite(t.footPx.x) || !std::isfinite(t.footPx.y)) continue;
        if (!std::isfinite(t.courtM.x) || !std::isfinite(t.courtM.y)) continue;
        const int sid = t.selectionId();
        if (sid < 0 || sid == excludeSelectionId) continue;
        const glm::vec2 footS(vr.x + t.footPx.x * sx, vr.y + t.footPx.y * sy);
        const float d = glm::distance(footS, pt);
        if (d <= bestDist) {
            bestDist = d;
            bestId   = sid;
        }
    }
    return bestId;
}

std::string sanitizeClipboardSingleLine(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) {
        return c == '\r' || c == '\n' || c < 0x20u;
    }), s.end());
    if (s.size() > 512u) s.resize(512u);
    return s;
}

#ifdef _WIN32
// Dynamically resolve LoadCursorW/SetCursor from already-loaded user32.dll so
// headless CLI/test modes never add static USER32 imports or call GUI cursor APIs.
void applyWin32Cursor(int kindId) {
    HMODULE mod = ::GetModuleHandleW(L"user32.dll");
    if (!mod) return;
    using LoadCursorWFn = HCURSOR(WINAPI*)(HINSTANCE, LPCWSTR);
    using SetCursorFn   = HCURSOR(WINAPI*)(HCURSOR);
    auto loadFn = reinterpret_cast<LoadCursorWFn>(::GetProcAddress(mod, "LoadCursorW"));
    auto setFn  = reinterpret_cast<SetCursorFn>(::GetProcAddress(mod, "SetCursor"));
    if (!loadFn || !setFn) return;
    LPCWSTR idc = IDC_ARROW;
    switch (kindId) {
        case 1:  idc = IDC_HAND;    break;
        case 2:  idc = IDC_CROSS;   break;
        case 3:  idc = IDC_SIZEALL; break;
        case 4:  idc = IDC_SIZEWE;  break;
        default: idc = IDC_ARROW;   break;
    }
    if (HCURSOR hc = loadFn(nullptr, idc)) {
        setFn(hc);
    }
}

// Dynamically load shell32.dll to open a folder in Windows Explorer without pulling
// SHELL32 into static imports during headless CLI/test runs.
bool openFolderInExplorer(const std::string& folderUtf8) {
    if (folderUtf8.empty()) return false;
    std::filesystem::path fsPath;
    if (!bv::pathutil::makeFsPath(folderUtf8, fsPath)) return false;
    HMODULE mod = ::LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return false;
    using ShellExecuteWFn = HINSTANCE(WINAPI*)(HWND, LPCWSTR, LPCWSTR, LPCWSTR, LPCWSTR, INT);
    auto fn = reinterpret_cast<ShellExecuteWFn>(::GetProcAddress(mod, "ShellExecuteW"));
    bool ok = false;
    if (fn) {
        const std::wstring wPath = fsPath.wstring();
        const HINSTANCE rc = fn(nullptr, L"open", wPath.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        ok = (reinterpret_cast<std::intptr_t>(rc) > 32);
    }
    ::FreeLibrary(mod);
    return ok;
}

// Dynamically load shell32.dll to open an existing log file with the default viewer.
bool openFileInShell(const std::string& fileUtf8) {
    if (fileUtf8.empty()) return false;
    std::filesystem::path fsPath;
    if (!bv::pathutil::makeFsPath(fileUtf8, fsPath)) return false;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(fsPath, ec) || ec) return false;
    HMODULE mod = ::LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return false;
    using ShellExecuteWFn = HINSTANCE(WINAPI*)(HWND, LPCWSTR, LPCWSTR, LPCWSTR, LPCWSTR, INT);
    auto fn = reinterpret_cast<ShellExecuteWFn>(::GetProcAddress(mod, "ShellExecuteW"));
    bool ok = false;
    if (fn) {
        const std::wstring wPath = fsPath.wstring();
        const HINSTANCE rc = fn(nullptr, L"open", wPath.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        ok = (reinterpret_cast<std::intptr_t>(rc) > 32);
    }
    ::FreeLibrary(mod);
    return ok;
}
#else
void applyWin32Cursor(int) {}
bool openFolderInExplorer(const std::string&) { return false; }
bool openFileInShell(const std::string&) { return false; }
#endif

float medianOf(std::vector<float> v) {
    if (v.empty()) return 0.f;
    const std::size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(m), v.end());
    return v[m];
}

void applyTrackSelectionClick(int id, bool wantSecond, int& selectedTrack, int& secondaryTrack) {
    if (id < 0) {
        selectedTrack  = -1;
        secondaryTrack = -1;
        return;
    }
    if (wantSecond) {
        if (selectedTrack < 0) selectedTrack = id;
        else if (id == secondaryTrack) secondaryTrack = -1;
        else if (id != selectedTrack) secondaryTrack = id;
    } else if (id == selectedTrack) {
        selectedTrack  = secondaryTrack;
        secondaryTrack = -1;
    } else if (id == secondaryTrack) {
        secondaryTrack = -1;
    } else {
        selectedTrack = id;
    }
}

const char* segmentKindRoleTag(bv::SegmentKind kind) {
    switch (kind) {
        case bv::SegmentKind::Transition:   return "TRANS";
        case bv::SegmentKind::FreeThrow:    return "FT";
        case bv::SegmentKind::DeadBall:     return "DEAD";
        case bv::SegmentKind::SecondChance: return "2ND";
        case bv::SegmentKind::Possession:
        default:                            return "OFF";
    }
}

std::string formatSegmentOsd(const bv::TacticalSegment& seg, int fallbackIndex,
                             const bv::ui::TeamBranding& branding) {
    std::string prefix;
    if (seg.possessionId > 0) {
        prefix = (seg.possessionId < 10 ? "P0" : "P") + std::to_string(seg.possessionId);
    } else {
        const int no = fallbackIndex + 1;
        prefix = (no < 10 ? "S0" : "S") + std::to_string(no);
    }
    if (seg.kind == bv::SegmentKind::DeadBall) {
        return prefix + " " + std::string(bv::ui::kMiddle) + " DEAD";
    }
    const char* role = segmentKindRoleTag(seg.kind);
    if (seg.offenseTeam != bv::Team::Unknown) {
        return prefix + " " + std::string(bv::ui::kMiddle) + " " +
               std::string(bv::ui::teamCode(seg.offenseTeam, branding)) + " " + role;
    }
    if (seg.kind != bv::SegmentKind::Possession) {
        return prefix + " " + std::string(bv::ui::kMiddle) + " " + role;
    }
    return prefix;
}

} // namespace

void ofApp::executeControlAction(bv::ui::ControlAction action) {
    using A = bv::ui::ControlAction;
    using M = bv::ui::BottomPaneMode;

    auto resetChalkDrag = [&]() {
        if (dragKind_ == DragKind::DrawMinimapChalk || dragKind_ == DragKind::DrawVideoChalk) {
            dragKind_ = DragKind::None;
        }
    };

    auto selectTool = [&](bv::ui::ChalkTool t) {
        const bv::ui::ChalkTool next =
            (t != bv::ui::ChalkTool::Off && chalkboard_.tool() == t) ? bv::ui::ChalkTool::Off : t;
        chalkboard_.setTool(next);
        resetChalkDrag();
    };

    switch (action) {
        case A::ModeControls:
            paneMode_ = M::Controls;
            break;
        case A::ModeMatchup:
            paneMode_ = M::Matchup;
            autoSeedMatchupPair();
            refreshPairwiseSeries(true);
            break;
        case A::ModeMetrics:
            paneMode_ = M::Metrics;
            lastPanelFrame_ = -1;
            break;
        case A::ModeTuner:
            paneMode_ = M::Tuner;
            break;
        case A::OpenStatsAgent:
            if (mode_ == Mode::Ui) {
                if (agentBridge_.launchCompanionWeb(bv::AgentBridge::kDefaultWebPort)) {
                    showOsd("OPENING STATS PANEL :8765", 1.25);
                } else {
                    showOsd("STATS PANEL LAUNCH FAILED", 1.25);
                }
            }
            break;
        case A::SavePng: {
            if (mode_ != Mode::Ui) break;
            const std::string absPath = nextInteractiveExportPath();
            if (exportTacticalCard(absPath)) {
                const std::string base = fileNameOfLocal(absPath);
                shell_.statusToast     = "SAVED: " + base;
                shell_.savedPngPath    = absPath;
                toastTimer_            = 6.0;
                showOsd("SAVED: " + base, 1.80);
            } else {
                showOsd("PNG EXPORT FAILED", 1.25);
            }
            break;
        }
        case A::ToggleGuard:
            showMatchups_ = !showMatchups_;
            break;
        case A::ToggleAreaHull:
            showAreaHull_    = !showAreaHull_;
            panel_.lockedRow = showAreaHull_ ? bv::ui::SidePanel::kAreaRow : -1;
            break;
        case A::ToggleHalfCourt:
            if (minimap_.isFullCourt()) {
                if (frame_.tracks.size() >= 3) {
                    std::vector<float> xs;
                    xs.reserve(frame_.tracks.size());
                    for (const bv::Track& t : frame_.tracks) xs.push_back(t.courtM.x);
                    const float half = (real_ && pipe_) ? pipe_->spec().length * 0.5f : scene_.spec().length * 0.5f;
                    minimap_.setViewHalf(medianOf(xs) > half ? 1 : 0);
                } else {
                    minimap_.setViewHalf(1);
                }
            } else {
                minimap_.setViewFull();
            }
            break;
        case A::ToggleCamFov:
            showCameraFootprint_ = !showCameraFootprint_;
            break;
        case A::ToggleVideoOverlay:
            showOverlay_ = !showOverlay_;
            break;
        case A::ToggleJerseyTags:
            showLabels_ = !showLabels_;
            break;
        case A::ToggleActiveTeam:
            activeIsA_      = !activeIsA_;
            lastPanelFrame_ = -1;
            demoDirty_      = true;
            break;
        case A::ToolOff:
            selectTool(bv::ui::ChalkTool::Off);
            break;
        case A::ToolRun:
            selectTool(bv::ui::ChalkTool::RunArrow);
            break;
        case A::ToolPass:
            selectTool(bv::ui::ChalkTool::PassArrow);
            break;
        case A::ToolScreen:
            selectTool(bv::ui::ChalkTool::ScreenBar);
            break;
        case A::ToolZone:
            selectTool(bv::ui::ChalkTool::ZoneCircle);
            break;
        case A::ChalkUndo:
            if (chalkboard_.undo(real_ ? playhead_ : -1)) {
                annotationsDirty_ = true;
                saveAnnotationsNow();
            }
            resetChalkDrag();
            break;
        case A::ChalkClear: {
            const std::size_t before = chalkboard_.strokes().size();
            chalkboard_.clearAtFrame(real_ ? playhead_ : -1);
            if (chalkboard_.strokes().size() != before) {
                annotationsDirty_ = true;
                saveAnnotationsNow();
            }
            resetChalkDrag();
            break;
        }
        case A::SetRangeIn:
            if (real_) {
                rangeStart_            = playhead_;
                shell_.rangeStartFrame = rangeStart_;
                if (paneMode_ == M::Matchup) refreshPairwiseSeries(true);
            }
            break;
        case A::SetRangeOut:
            if (real_) {
                rangeEnd_            = playhead_;
                shell_.rangeEndFrame = rangeEnd_;
                if (paneMode_ == M::Matchup) refreshPairwiseSeries(true);
            }
            break;
        case A::ClearRange:
            rangeStart_ = rangeEnd_ = -1;
            shell_.rangeStartFrame = shell_.rangeEndFrame = -1;
            if (paneMode_ == M::Matchup) refreshPairwiseSeries(true);
            break;
        case A::ResetWhatIf:
            clearWhatIf();
            break;
        case A::None:
        default:
            break;
    }
}

void ofApp::resetVideoZoom(bool showOsdMsg) {
    shell_.videoZoom             = 1.0f;
    shell_.videoPanNorm          = {0.f, 0.f};
    shell_.videoZoomResetHovered = false;
    if (dragKind_ == DragKind::PanVideo) {
        dragKind_        = DragKind::None;
        videoPanDragging_ = false;
        videoPanButton_   = -1;
    }
    if (showOsdMsg) {
        showOsd("VIDEO ZOOM 1.0x", 0.70);
    }
}

void ofApp::openImportLogFile() {
    if (mode_ != Mode::Ui) return;
    if (shell_.importJob.logPath.empty()) {
        showOsd("LOG FILE NOT FOUND", 1.20);
        return;
    }
    std::filesystem::path logFs;
    std::error_code ec;
    if (!bv::pathutil::makeFsPath(shell_.importJob.logPath, logFs) ||
        !std::filesystem::is_regular_file(logFs, ec) || ec) {
        showOsd("LOG FILE NOT FOUND", 1.20);
        return;
    }
    showOsd(openFileInShell(shell_.importJob.logPath) ? "OPENED IMPORT LOG" : "LOG FILE NOT FOUND", 1.20);
}

void ofApp::applyHoverCursor() {
    if (mode_ != Mode::Ui) return;
    if (desiredCursor_ != CursorKind::Arrow || appliedCursor_ != CursorKind::Arrow) {
        applyWin32Cursor(static_cast<int>(desiredCursor_));
        appliedCursor_ = desiredCursor_;
    }
}

void ofApp::updateHover(int mx, int my) {
    if (mode_ != Mode::Ui) return;

    layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
    const bv::ui::Layout& L = layout_;
    const glm::vec2 m(static_cast<float>(mx), static_cast<float>(my));

    // When a modal or dropdown owns input focus, suppress background hover cursors cleanly.
    if (shell_.importModalOpen) {
        hoveredAction_              = bv::ui::ControlAction::None;
        hoveredTunerSlider_         = -1;
        hoveredTunerBtn_            = bv::ui::TunerButtonId::None;
        panel_.hoveredRow           = -1;
        hoveredTrack_               = -1;
        shell_.statusToastHovered        = false;
        shell_.importLogHovered          = false;
        shell_.importErrorDismissHovered = false;
        shell_.videoZoomResetHovered     = false;
        shell_.loopButtonHovered         = false;
        shell_.hoveredTransport          = -1;
        shell_.timelineHover             = false;
        const bv::ui::ImportModalHit ih = bv::ui::hitTestImportModal(L, shell_, m);
        desiredCursor_ = (ih != bv::ui::ImportModalHit::None && ih != bv::ui::ImportModalHit::Outside)
                             ? CursorKind::Hand : CursorKind::Arrow;
        applyHoverCursor();
        return;
    }
    if (shell_.helpOverlayOpen) {
        hoveredAction_            = bv::ui::ControlAction::None;
        hoveredTunerSlider_       = -1;
        hoveredTunerBtn_          = bv::ui::TunerButtonId::None;
        panel_.hoveredRow         = -1;
        hoveredTrack_             = -1;
        shell_.statusToastHovered        = false;
        shell_.importLogHovered          = false;
        shell_.importErrorDismissHovered = false;
        shell_.videoZoomResetHovered     = false;
        shell_.loopButtonHovered         = false;
        shell_.hoveredTransport          = -1;
        shell_.timelineHover             = false;
        shell_.helpButtonHovered         = bv::ui::topBarHelpRect(L).inside(m.x, m.y);
        desiredCursor_ = (shell_.helpButtonHovered || bv::ui::helpCloseRect(L).inside(m.x, m.y))
                             ? CursorKind::Hand : CursorKind::Arrow;
        applyHoverCursor();
        return;
    }
    if (shell_.clipMenuOpen) {
        hoveredAction_              = bv::ui::ControlAction::None;
        hoveredTunerSlider_         = -1;
        hoveredTunerBtn_            = bv::ui::TunerButtonId::None;
        panel_.hoveredRow           = -1;
        hoveredTrack_               = -1;
        shell_.statusToastHovered        = false;
        shell_.importLogHovered          = false;
        shell_.importErrorDismissHovered = false;
        shell_.videoZoomResetHovered     = false;
        shell_.loopButtonHovered         = false;
        shell_.hoveredTransport          = -1;
        shell_.timelineHover             = false;
        shell_.clipPillHovered           = (shell_.clipCount > 1) && bv::ui::topBarClipPillRect(L, shell_).inside(m.x, m.y);
        shell_.hoveredClipMenuIndex = bv::ui::hitTestClipMenu(L, shell_, m);
        desiredCursor_ = (shell_.hoveredClipMenuIndex >= 0 || shell_.clipPillHovered)
                             ? CursorKind::Hand : CursorKind::Arrow;
        applyHoverCursor();
        return;
    }

    hoveredAction_ = bv::ui::ControlDeck::hitTest(L, makeControlDeckState(), m);

    int row = -1;
    hoveredTunerSlider_ = -1;
    hoveredTunerBtn_    = bv::ui::TunerButtonId::None;
    if (paneMode_ == bv::ui::BottomPaneMode::Metrics && hoveredAction_ == bv::ui::ControlAction::None) {
        for (int i = 0; i < bv::ui::SidePanel::kRowCount; ++i) {
            if (bv::ui::SidePanel::tabbedRowRect(L, i).inside(m.x, m.y)) {
                row = i;
                break;
            }
        }
    } else if (paneMode_ == bv::ui::BottomPaneMode::Tuner && hoveredAction_ == bv::ui::ControlAction::None) {
        hoveredTunerBtn_ = bv::ui::TunerPanel::hitTestButton(L, m);
        if (hoveredTunerBtn_ == bv::ui::TunerButtonId::None) {
            hoveredTunerSlider_ = bv::ui::TunerPanel::hitTestSlider(L, m);
        }
    }
    panel_.hoveredRow = row;

    const auto g = minimap_.computeGeom(L);
    hoveredTrack_ = minimap_.hitTest(g, m, frame_, whatIf_.empty() ? nullptr : &whatIf_);

    shell_.helpButtonHovered    = bv::ui::topBarHelpRect(L).inside(m.x, m.y);
    shell_.clipPillHovered      = (shell_.clipCount > 1) && bv::ui::topBarClipPillRect(L, shell_).inside(m.x, m.y);
    shell_.hoveredClipMenuIndex = -1;
    shell_.importButtonHovered  = bv::ui::topBarImportRect(L, shell_).inside(m.x, m.y);
    shell_.importCancelHovered  = shell_.importJob.active && bv::ui::topBarImportCancelRect(L, shell_).inside(m.x, m.y);
    shell_.importLogHovered     = !shell_.importJob.active && shell_.importJob.hasError &&
                                  !shell_.importJob.logPath.empty() &&
                                  bv::ui::topBarImportLogRect(L, shell_).inside(m.x, m.y);
    shell_.importErrorDismissHovered = !shell_.importJob.active && shell_.importJob.hasError &&
                                       bv::ui::topBarImportDismissRect(L, shell_).inside(m.x, m.y);
    shell_.statusToastHovered   = !shell_.savedPngPath.empty() && !shell_.statusToast.empty() &&
                                  !shell_.importJob.active && !shell_.importJob.hasError &&
                                  bv::ui::topBarToastRect(L, shell_).inside(m.x, m.y);
    shell_.videoZoomResetHovered = real_ && pipe_ && videoImg_.isAllocated() && shell_.videoZoom > 1.01f &&
                                   bv::ui::videoZoomBadgeRect(L, shell_).inside(m.x, m.y);
    hudHovered_ = real_ && result_.ok && chalkboard_.tool() == bv::ui::ChalkTool::Off &&
                  bv::ui::videoHudRect(L, hudExpanded_ || !result_.calib.trusted).inside(m.x, m.y);

    int trHov = -1;
    for (int i = 0; i < 3; ++i) {
        if (bv::ui::timelineTransportRect(L, shell_, i).inside(m.x, m.y)) { trHov = i; break; }
    }
    if (trHov < 0 && bv::ui::timelineSpeedRect(L, shell_).inside(m.x, m.y)) trHov = 3;
    shell_.loopButtonHovered = bv::ui::timelineLoopRect(L, shell_).inside(m.x, m.y);
    if (trHov < 0 && shell_.loopButtonHovered) trHov = 4;
    shell_.hoveredTransport    = trHov;
    shell_.hoveredSegmentLabel = bv::ui::hitTestTimelineSegmentLabel(L, shell_, m);

    shell_.hoveredQuarterPill = -2;
    shell_.skipCutHovered     = false;
    bool macroHovered         = false;
    if (shell_.isLongTimeline()) {
        if (!shell_.quarters.empty()) {
            for (int qi = -1; qi < static_cast<int>(shell_.quarters.size()); ++qi) {
                if (bv::ui::timelineQuarterPillRect(L, shell_, qi).inside(m.x, m.y)) {
                    shell_.hoveredQuarterPill = qi;
                    break;
                }
            }
        }
        shell_.skipCutHovered = bv::ui::timelineSkipCutRect(L, shell_).inside(m.x, m.y);
        macroHovered          = bv::ui::timelineMacroRect(L, shell_).inside(m.x, m.y);
    }

    const ofRectangle strip = bv::ui::timelineActiveStripRect(L, shell_);
    shell_.timelineHover    = strip.inside(m.x, m.y);
    shell_.timelineHoverX   = m.x;

    const bool overCourt = g.courtRect.inside(m.x, m.y);
    const bool overVideo = real_ && pipe_ && videoImg_.isAllocated() &&
                           bv::ui::videoLetterboxRect(L).inside(m.x, m.y);
    const bool overMatchupPlot = paneMode_ == bv::ui::BottomPaneMode::Matchup &&
                                 pairwise_.endFrame > pairwise_.startFrame &&
                                 bv::ui::MatchupPanel::plotRect(L).inside(m.x, m.y);

    if (dragKind_ == DragKind::DrawMinimapChalk || dragKind_ == DragKind::DrawVideoChalk) {
        desiredCursor_ = CursorKind::Cross;
    } else if (dragKind_ == DragKind::WhatIfPlayer || dragKind_ == DragKind::PanVideo) {
        desiredCursor_ = CursorKind::SizeAll;
    } else if (dragKind_ == DragKind::SeekTimeline || dragKind_ == DragKind::PanMacro ||
               dragKind_ == DragKind::SeekCurve || dragKind_ == DragKind::TuneSlider) {
        desiredCursor_ = CursorKind::SizeWE;
    } else if (chalkboard_.tool() != bv::ui::ChalkTool::Off &&
               (overCourt || (overVideo && !shell_.videoZoomResetHovered))) {
        desiredCursor_ = CursorKind::Cross;
    } else if (!shell_.playing && real_ && hoveredTrack_ >= 0 && overCourt) {
        desiredCursor_ = CursorKind::SizeAll;
    } else if (shell_.timelineHover || macroHovered || overMatchupPlot || hoveredTunerSlider_ >= 0) {
        desiredCursor_ = CursorKind::SizeWE;
    } else {
        const bool overInteractive =
            hoveredAction_ != bv::ui::ControlAction::None ||
            hoveredTunerBtn_ != bv::ui::TunerButtonId::None ||
            panel_.hoveredRow >= 0 ||
            shell_.helpButtonHovered ||
            shell_.clipPillHovered ||
            shell_.importButtonHovered ||
            shell_.importCancelHovered ||
            shell_.importLogHovered ||
            shell_.importErrorDismissHovered ||
            shell_.statusToastHovered ||
            shell_.videoZoomResetHovered ||
            hudHovered_ ||
            shell_.hoveredTransport >= 0 ||
            shell_.loopButtonHovered ||
            shell_.hoveredSegmentLabel >= 0 ||
            shell_.hoveredQuarterPill >= -1 ||
            shell_.skipCutHovered ||
            (hoveredTrack_ >= 0 && overCourt) ||
            (overVideo && chalkboard_.tool() == bv::ui::ChalkTool::Off &&
             bv::ui::hitTestVideoPlayer(L, makeRealVideoView(), m) >= 0);
        desiredCursor_ = overInteractive ? CursorKind::Hand : CursorKind::Arrow;
    }
    applyHoverCursor();
}

void ofApp::mouseMoved(int x, int y) { updateHover(x, y); }

void ofApp::seekToFrame(int frameIndex, bool rebuildTrail) {
    if (!real_ || realCount_ <= 0) return;
    const int target = std::max(0, std::min(frameIndex, realCount_ - 1));
    if (target == playhead_ && !rebuildTrail) return;
    playhead_  = target;
    playAccum_ = 0.0;
    if (dragKind_ == DragKind::SeekTimeline || dragKind_ == DragKind::SeekCurve) {
        minimap_.clearTrails();
        pendingTrailRebuild_ = (selectedTrack_ >= 0);
        showRealFrame(false);
        return;
    }
    pendingTrailRebuild_ = false;
    showRealFrame(rebuildTrail);
}

void ofApp::jumpToSegment(int delta) {
    if (!real_ || shell_.segments.empty()) return;
    clearWhatIf();
    const int n = static_cast<int>(shell_.segments.size());
    bool hasLive = false;
    for (const bv::TacticalSegment& seg : shell_.segments) {
        if (seg.kind != bv::SegmentKind::DeadBall) {
            hasLive = true;
            break;
        }
    }
    auto eligible = [&](int idx) -> bool {
        return !hasLive || shell_.segments[static_cast<std::size_t>(idx)].kind != bv::SegmentKind::DeadBall;
    };

    int targetIdx = shell_.activeSegment;
    if (targetIdx < 0 || targetIdx >= n) {
        targetIdx = -1;
        if (delta >= 0) {
            for (int i = 0; i < n; ++i) {
                if (shell_.segments[static_cast<std::size_t>(i)].startFrame > playhead_ && eligible(i)) {
                    targetIdx = i;
                    break;
                }
            }
            if (targetIdx < 0) {
                for (int i = 0; i < n; ++i) {
                    if (eligible(i)) { targetIdx = i; break; }
                }
            }
        } else {
            for (int i = n - 1; i >= 0; --i) {
                if (shell_.segments[static_cast<std::size_t>(i)].startFrame < playhead_ && eligible(i)) {
                    targetIdx = i;
                    break;
                }
            }
            if (targetIdx < 0) {
                for (int i = n - 1; i >= 0; --i) {
                    if (eligible(i)) { targetIdx = i; break; }
                }
            }
        }
    } else {
        const int step  = (delta >= 0) ? 1 : -1;
        const int steps = std::max(1, std::abs(delta));
        int cur = targetIdx;
        for (int s = 0; s < steps; ++s) {
            for (int tries = 0; tries < n; ++tries) {
                cur = (cur + step + n) % n;
                if (eligible(cur)) break;
            }
        }
        targetIdx = cur;
    }
    if (targetIdx < 0 || targetIdx >= n) targetIdx = 0;

    const bv::TacticalSegment& dstSeg = shell_.segments[static_cast<std::size_t>(targetIdx)];
    shell_.ensureTimeVisible(dstSeg.startSec);
    seekToFrame(dstSeg.startFrame, true);
    showOsd(formatSegmentOsd(dstSeg, targetIdx, shell_.teamBranding));
}

void ofApp::mouseDragged(int x, int y, int button) {
    const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
    layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
    const bv::ui::Layout& L = layout_;

    if (dragKind_ == DragKind::PanVideo && button == videoPanButton_) {
        if (!videoPanDragging_ && glm::distance(m, pressMouse_) > 4.f) {
            videoPanDragging_ = true;
        }
        if (videoPanDragging_ && shell_.videoZoom > 1.01f) {
            const ofRectangle lb        = bv::ui::videoLetterboxRect(L);
            const float       maxShiftX = 0.5f * lb.width * (shell_.videoZoom - 1.0f);
            const float       maxShiftY = 0.5f * lb.height * (shell_.videoZoom - 1.0f);
            if (maxShiftX > 1e-3f && maxShiftY > 1e-3f) {
                const glm::vec2 deltaNorm((m.x - pressMouse_.x) / maxShiftX,
                                          (m.y - pressMouse_.y) / maxShiftY);
                shell_.videoPanNorm = bv::ui::clampVideoPanNorm(shell_.videoZoom, videoPanStartNorm_ + deltaNorm);
            }
        }
        desiredCursor_ = CursorKind::SizeAll;
        applyHoverCursor();
        return;
    }

    if (button != 0) {
        updateHover(x, y);
        return;
    }

    if (dragKind_ == DragKind::PanMacro && shell_.isLongTimeline()) {
        const double targetT = bv::ui::timelineMacroTimeAtX(L, shell_, m.x);
        const double v0 = shell_.viewStartSec;
        const double v1 = (shell_.viewEndSec > v0 + 1e-3) ? shell_.viewEndSec : shell_.durationSec;
        const double span = std::max(1e-3, v1 - v0);
        const double n0 = std::clamp(targetT - span * 0.5, 0.0, std::max(0.0, shell_.durationSec - span));
        shell_.viewStartSec  = n0;
        shell_.viewEndSec    = n0 + span;
        shell_.activeQuarter = -1;
        desiredCursor_ = CursorKind::SizeWE;
        applyHoverCursor();
        return;
    }

    if (dragKind_ == DragKind::SeekTimeline) {
        const ofRectangle strip = bv::ui::timelineActiveStripRect(L, shell_);
        shell_.timelineHover  = true;
        shell_.timelineHoverX = std::clamp(m.x, strip.x, strip.getRight());
        if (real_ && !shell_.segments.empty()) {
            const double t = bv::ui::timelineTimeAtX(L, shell_, m.x);
            seekToFrame(static_cast<int>(std::lround(t * static_cast<double>(realFps_))), false);
        } else {
            seekTo((m.x - dragStrip_.x) / std::max(1.f, dragStrip_.width));
        }
        desiredCursor_ = CursorKind::SizeWE;
        applyHoverCursor();
        return;
    }
    if (dragKind_ == DragKind::TuneSlider && activeTunerSlider_ >= 0) {
        const bool fine = ofGetKeyPressed(OF_KEY_SHIFT) ||
                          ofGetKeyPressed(OF_KEY_LEFT_SHIFT) ||
                          ofGetKeyPressed(OF_KEY_RIGHT_SHIFT);
        const float nextVal = bv::ui::TunerPanel::valueAtX(L, activeTunerSlider_, m.x, fine);
        bv::ui::TunerPanel::setParam(tunerParams_, activeTunerSlider_, nextVal);
        if (activeTunerSlider_ == static_cast<int>(bv::ui::TunerParamId::OpenThresh)) {
            applyWhatIfAndMatchups();
            cachedPairA_ = -1;
        }
        hoveredTunerSlider_ = activeTunerSlider_;
        desiredCursor_ = CursorKind::SizeWE;
        applyHoverCursor();
        return;
    }
    if (dragKind_ == DragKind::SeekCurve && paneMode_ == bv::ui::BottomPaneMode::Matchup &&
        pairwise_.endFrame > pairwise_.startFrame) {
        const int target = bv::ui::MatchupPanel::frameAtX(L, m.x, pairwise_.startFrame, pairwise_.endFrame);
        seekToFrame(target, false);
        desiredCursor_ = CursorKind::SizeWE;
        applyHoverCursor();
        return;
    }
    if (dragKind_ == DragKind::WhatIfPlayer && pressPlayerId_ >= 0) {
        if (!whatIfDragging_ && glm::distance(m, pressMouse_) > 4.f) {
            whatIfDragging_ = true;
        }
        if (whatIfDragging_) {
            const auto g = minimap_.computeGeom(L);
            glm::vec2 courtM = minimap_.screenToCourt(g, m);
            const float maxX = (real_ && pipe_) ? pipe_->spec().length : scene_.spec().length;
            const float maxY = (real_ && pipe_) ? pipe_->spec().width : scene_.spec().width;
            courtM.x = std::clamp(courtM.x, 0.f, maxX);
            courtM.y = std::clamp(courtM.y, 0.f, maxY);

            bool updated = false;
            for (bv::WhatIfOverride& ov : whatIf_) {
                if (ov.selectionId == pressPlayerId_) {
                    ov.editedM = courtM;
                    updated = true;
                    break;
                }
            }
            if (!updated) {
                whatIf_.push_back({pressPlayerId_, pressOrigCourtM_, courtM});
            }
            // Focus SidePanel active team on the moved player's team so numeric delta is immediately visible
            const bv::FrameTracks& refBase = real_ ? smoothedBase_ : baseFrame_;
            for (const bv::Track& tr : refBase.tracks) {
                if (tr.selectionId() == pressPlayerId_ && tr.team != Team::Unknown) {
                    activeIsA_ = (tr.team == Team::A);
                    break;
                }
            }
            applyWhatIfAndMatchups();
        }
        desiredCursor_ = CursorKind::SizeAll;
        applyHoverCursor();
        return;
    }
    if (dragKind_ == DragKind::DrawMinimapChalk) {
        const auto g = minimap_.computeGeom(L);
        glm::vec2 courtM = minimap_.screenToCourt(g, m);
        const float maxX = (real_ && pipe_) ? pipe_->spec().length : scene_.spec().length;
        const float maxY = (real_ && pipe_) ? pipe_->spec().width : scene_.spec().width;
        courtM.x = std::clamp(courtM.x, 0.f, maxX);
        courtM.y = std::clamp(courtM.y, 0.f, maxY);
        int endSnapId = -1;
        if (chalkboard_.tool() == bv::ui::ChalkTool::PassArrow) {
            const int cand = bv::ui::Chalkboard::findSnapPlayer(
                frame_, courtM, tunerParams_.sanitized().snapRadiusM, chalkboard_.previewAnchorStartId());
            glm::vec2 snappedM{};
            if (cand >= 0 && findTrackCourtM(frame_, cand, maxX, maxY, snappedM)) {
                courtM    = snappedM;
                endSnapId = cand;
            }
        }
        chalkboard_.updateStroke(courtM, endSnapId);
        desiredCursor_ = CursorKind::Cross;
        applyHoverCursor();
        return;
    }
    if (dragKind_ == DragKind::DrawVideoChalk && real_ && pipe_ && videoImg_.isAllocated()) {
        if (const bv::CourtModel* cm = pipe_->courtModelAt(pipe_->videoSourceFrame(playhead_))) {
            const float maxX = pipe_->spec().length;
            const float maxY = pipe_->spec().width;
            bool snapped = false;
            if (chalkboard_.tool() == bv::ui::ChalkTool::PassArrow) {
                const bv::ui::RealVideoView view = makeRealVideoView();
                const int endSnapId = findVideoSnapPlayer(L, view, m, chalkboard_.previewAnchorStartId(),
                                                          tunerParams_.sanitized().snapRadiusM);
                glm::vec2 snappedM{};
                if (endSnapId >= 0 &&
                    (findTrackCourtM(frame_, endSnapId, maxX, maxY, snappedM) ||
                     (view.displayFrame != nullptr && view.displayFrame != &frame_ &&
                      findTrackCourtM(*view.displayFrame, endSnapId, maxX, maxY, snappedM)))) {
                    chalkboard_.updateStroke(snappedM, endSnapId);
                    snapped = true;
                }
            }
            if (!snapped) {
                const ofRectangle vr = bv::ui::videoContentRect(L, shell_.videoZoom, shell_.videoPanNorm);
                const float px = (m.x - vr.x) * (static_cast<float>(videoImg_.getWidth()) / std::max(1.f, vr.width));
                const float py = (m.y - vr.y) * (static_cast<float>(videoImg_.getHeight()) / std::max(1.f, vr.height));
                glm::vec2 courtM = cm->imageToCourt(glm::vec2(px, py));
                if (std::isfinite(courtM.x) && std::isfinite(courtM.y)) {
                    courtM.x = std::clamp(courtM.x, 0.f, maxX);
                    courtM.y = std::clamp(courtM.y, 0.f, maxY);
                    chalkboard_.updateStroke(courtM, -1);
                }
            }
        }
        desiredCursor_ = CursorKind::Cross;
        applyHoverCursor();
        return;
    }
    updateHover(x, y);
}

void ofApp::seekTo(float normX) {
    const float nx = ofClamp(normX, 0.f, 1.f);
    if (real_) {
        const int target = static_cast<int>(std::lround(nx * static_cast<float>(std::max(0, realCount_ - 1))));
        seekToFrame(target, !(dragSeek_ || dragKind_ == DragKind::SeekTimeline));
        return;
    }

    const int   idx = std::clamp(shell_.currentRound, 0, static_cast<int>(shell_.rounds.size()) - 1);
    const auto& r   = shell_.rounds[static_cast<std::size_t>(idx)];
    timeSec_        = r.startSec + (r.endSec - r.startSec) * static_cast<double>(nx);
    demoDirty_      = true;
}

void ofApp::mousePressed(int x, int y, int button) {
    if (mode_ != Mode::Ui) return;
    escConfirmTimer_ = 0.0;

    // Right-click resets a single TunerPanel slider (when hovered in TUNE mode),
    // otherwise cancels/undoes the latest chalkboard stroke when a drawing tool is active.
    if (button == 2) {
        if (dragKind_ == DragKind::None &&
            !shell_.importModalOpen && !shell_.helpOverlayOpen && !shell_.clipMenuOpen &&
            paneMode_ == bv::ui::BottomPaneMode::Tuner) {
            layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
            const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
            const int sIdx = bv::ui::TunerPanel::hitTestSlider(layout_, m);
            if (sIdx >= 0) {
                bv::ui::TunerPanel::resetParam(tunerParams_, sIdx);
                if (sIdx == static_cast<int>(bv::ui::TunerParamId::OpenThresh)) {
                    applyWhatIfAndMatchups();
                    cachedPairA_ = -1;
                }
                saveUserPrefsNow();
                const auto& sp = bv::ui::TunerPanel::specAt(sIdx);
                showOsd(std::string("RESET ") + sp.label + ": " +
                            bv::ui::TunerPanel::formatParamValue(sIdx, sp.defaultVal),
                        0.85);
                return;
            }
        }
        if (chalkboard_.tool() != bv::ui::ChalkTool::Off) {
            if (chalkboard_.undo(real_ ? playhead_ : -1)) {
                annotationsDirty_ = true;
                saveAnnotationsNow();
            }
            if (dragKind_ == DragKind::DrawMinimapChalk || dragKind_ == DragKind::DrawVideoChalk) {
                dragKind_ = DragKind::None;
            }
        }
        return;
    }
    if (button == 1) {
        if (dragKind_ == DragKind::None &&
            !shell_.importModalOpen && !shell_.helpOverlayOpen && !shell_.clipMenuOpen &&
            real_ && pipe_ && videoImg_.isAllocated() && shell_.videoZoom > 1.01f) {
            layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
            const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
            if (bv::ui::videoLetterboxRect(layout_).inside(m.x, m.y)) {
                dragKind_          = DragKind::PanVideo;
                pressMouse_        = m;
                videoPanStartNorm_ = shell_.videoPanNorm;
                videoPanDragging_  = true;
                videoPanButton_    = 1;
                desiredCursor_     = CursorKind::SizeAll;
                applyHoverCursor();
            }
        }
        return;
    }
    if (button != 0) return;

    layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
    const bv::ui::Layout& L   = layout_;
    const glm::vec2       m(static_cast<float>(x), static_cast<float>(y));

    if (shell_.importModalOpen) {
        using H = bv::ui::ImportModalHit;
        switch (bv::ui::hitTestImportModal(L, shell_, m)) {
            case H::Outside:
            case H::Close:
            case H::Cancel:
                shell_.importModalOpen = false;
                break;
            case H::ClearSource:
                shell_.importSourceInput.clear();
                shell_.importModalError.clear();
                updateImportMatchedClip();
                break;
            case H::BrowseFile: {
                const std::string picked = browseVideoFileUtf8();
                if (!picked.empty()) {
                    shell_.importSourceInput = picked;
                    shell_.importModalError.clear();
                    updateImportMatchedClip();
                }
                break;
            }
            case H::PasteUrl: {
                if (ofAppBaseWindow* win = ofGetWindowPtr()) {
                    const std::string clip = sanitizeClipboardSingleLine(win->getClipboardString());
                    if (!clip.empty()) {
                        shell_.importSourceInput = clip;
                        shell_.importModalError.clear();
                        updateImportMatchedClip();
                    } else {
                        shell_.importModalError = "Clipboard is empty";
                    }
                }
                break;
            }
            case H::ScopeFull:    shell_.importScopeIndex = 0; break;
            case H::ScopeQ1:      shell_.importScopeIndex = 1; break;
            case H::ScopePreview: shell_.importScopeIndex = 2; break;
            case H::OpenCached:   openMatchedCachedImport(); break;
            case H::ViewLog:      openImportLogFile(); break;
            case H::StartAnalyze: startImportFromModal(); break;
            case H::None:
            default:
                break;
        }
        return;
    }

    if (shell_.helpOverlayOpen) {
        if (bv::ui::helpCloseRect(L).inside(m.x, m.y) ||
            bv::ui::topBarHelpRect(L).inside(m.x, m.y) ||
            !bv::ui::helpModalRect(L).inside(m.x, m.y)) {
            shell_.helpOverlayOpen = false;
        }
        return;
    }
    if (shell_.clipMenuOpen) {
        if (bv::ui::topBarClipPillRect(L, shell_).inside(m.x, m.y)) {
            shell_.clipMenuOpen         = false;
            shell_.hoveredClipMenuIndex = -1;
            return;
        }
        const int hit = bv::ui::hitTestClipMenu(L, shell_, m);
        if (hit >= 0 && hit < static_cast<int>(clipLibrary_.size())) {
            shell_.clipMenuOpen         = false;
            shell_.hoveredClipMenuIndex = -1;
            if (hit != shell_.clipIndex) {
                switchToClip(clipLibrary_[static_cast<std::size_t>(hit)].videoPath);
            }
            return;
        }
        if (hit == static_cast<int>(clipLibrary_.size())) {
            shell_.clipMenuOpen         = false;
            shell_.hoveredClipMenuIndex = -1;
            openImportModalWithSource("");
            return;
        }
        if (hit == -3) return;
        shell_.clipMenuOpen         = false;
        shell_.hoveredClipMenuIndex = -1;
        return;
    }
    if (bv::ui::topBarHelpRect(L).inside(m.x, m.y)) {
        shell_.helpOverlayOpen = true;
        return;
    }
    if (shell_.importJob.active && bv::ui::topBarImportCancelRect(L, shell_).inside(m.x, m.y)) {
        importRunner_.cancel();
        const bv::ClipJobStatus st = importRunner_.status();
        shell_.importJob.active     = false;
        shell_.importJob.elapsedSec = st.elapsedSec;
        shell_.importJob.etaSec     = -1.0;
        shell_.importJob.logPath    = st.logPath;
        shell_.importJob.hasError   = false;
        shell_.importJob.error.clear();
        showOsd("IMPORT CANCELLED", 1.00);
        return;
    }
    if (!shell_.importJob.active && shell_.importJob.hasError) {
        if (!shell_.importJob.logPath.empty() &&
            bv::ui::topBarImportLogRect(L, shell_).inside(m.x, m.y)) {
            openImportLogFile();
            return;
        }
        if (bv::ui::topBarImportDismissRect(L, shell_).inside(m.x, m.y)) {
            shell_.importJob.hasError        = false;
            shell_.importJob.error.clear();
            shell_.importLogHovered          = false;
            shell_.importErrorDismissHovered = false;
            return;
        }
    }
    if (!shell_.savedPngPath.empty() && !shell_.statusToast.empty() &&
        !shell_.importJob.active && !shell_.importJob.hasError &&
        bv::ui::topBarToastRect(L, shell_).inside(m.x, m.y)) {
        std::string exportsDir = ofToDataPath("exports", true);
        const std::size_t sep = shell_.savedPngPath.find_last_of("/\\");
        if (sep != std::string::npos && sep > 0u) {
            exportsDir = shell_.savedPngPath.substr(0, sep);
        }
        showOsd(openFolderInExplorer(exportsDir) ? "OPENED EXPORTS FOLDER" : "EXPORTS FOLDER UNAVAILABLE", 1.10);
        return;
    }
    if (bv::ui::topBarImportRect(L, shell_).inside(m.x, m.y)) {
        openImportModalWithSource("");
        return;
    }
    if (shell_.clipCount > 1 && bv::ui::topBarClipPillRect(L, shell_).inside(m.x, m.y)) {
        refreshClipLibrary();
        shell_.clipMenuOpen = true;
        bv::ui::ensureClipMenuSelectionVisible(shell_, L);
        shell_.hoveredClipMenuIndex = bv::ui::hitTestClipMenu(L, shell_, m);
        return;
    }

    const bv::ui::ControlAction act = bv::ui::ControlDeck::hitTest(L, makeControlDeckState(), m);
    if (act != bv::ui::ControlAction::None) {
        executeControlAction(act);
        return;
    }
    if (paneMode_ == bv::ui::BottomPaneMode::Matchup) {
        if (bv::ui::MatchupPanel::plotRect(L).inside(m.x, m.y) && pairwise_.endFrame > pairwise_.startFrame) {
            dragKind_ = DragKind::SeekCurve;
            const int target = bv::ui::MatchupPanel::frameAtX(L, m.x, pairwise_.startFrame, pairwise_.endFrame);
            seekToFrame(target, false);
            return;
        }
    } else if (paneMode_ == bv::ui::BottomPaneMode::Metrics) {
        for (int i = 0; i < bv::ui::SidePanel::kRowCount; ++i) {
            if (bv::ui::SidePanel::tabbedRowRect(L, i).inside(m.x, m.y)) {
                panel_.lockedRow = (panel_.lockedRow == i) ? -1 : i;
                showAreaHull_    = (panel_.lockedRow == bv::ui::SidePanel::kAreaRow);
                return;
            }
        }
    } else if (paneMode_ == bv::ui::BottomPaneMode::Tuner) {
        const bv::ui::TunerButtonId btn = bv::ui::TunerPanel::hitTestButton(L, m);
        if (btn == bv::ui::TunerButtonId::ToggleGuard) {
            executeControlAction(bv::ui::ControlAction::ToggleGuard);
            return;
        }
        if (btn == bv::ui::TunerButtonId::CycleLegMask) {
            const float cur = tunerParams_.sanitized().legOcclusionAlpha;
            if (cur > 0.80f) {
                tunerParams_.legOcclusionAlpha = 0.60f;
                showOsd("LEG MASK: 60% X-RAY", 0.85);
            } else if (cur > 0.15f) {
                tunerParams_.legOcclusionAlpha = 0.00f;
                showOsd("LEG MASK: OFF", 0.85);
            } else {
                tunerParams_.legOcclusionAlpha = 1.00f;
                showOsd("LEG MASK: 100% SOLID", 0.85);
            }
            saveUserPrefsNow();
            return;
        }
        if (btn == bv::ui::TunerButtonId::ResetDefaults) {
            tunerParams_ = bv::FloorTunerParams{};
            applyWhatIfAndMatchups();
            cachedPairA_ = -1;
            saveUserPrefsNow();
            showOsd("TUNER RESET TO DEFAULTS", 0.90);
            return;
        }
        const int sIdx = bv::ui::TunerPanel::hitTestSlider(L, m);
        if (sIdx >= 0) {
            const bool fine = ofGetKeyPressed(OF_KEY_SHIFT) ||
                              ofGetKeyPressed(OF_KEY_LEFT_SHIFT) ||
                              ofGetKeyPressed(OF_KEY_RIGHT_SHIFT);
            dragKind_           = DragKind::TuneSlider;
            activeTunerSlider_  = sIdx;
            hoveredTunerSlider_ = sIdx;
            const float nextVal = bv::ui::TunerPanel::valueAtX(L, sIdx, m.x, fine);
            bv::ui::TunerPanel::setParam(tunerParams_, sIdx, nextVal);
            if (sIdx == static_cast<int>(bv::ui::TunerParamId::OpenThresh)) {
                applyWhatIfAndMatchups();
                cachedPairA_ = -1;
            }
            desiredCursor_ = CursorKind::SizeWE;
            applyHoverCursor();
            return;
        }
    }

    const auto g = minimap_.computeGeom(L);
    if (g.courtRect.inside(m.x, m.y)) {
        if (chalkboard_.tool() != bv::ui::ChalkTool::Off) {
            glm::vec2 courtM = minimap_.screenToCourt(g, m);
            const float maxX = (real_ && pipe_) ? pipe_->spec().length : scene_.spec().length;
            const float maxY = (real_ && pipe_) ? pipe_->spec().width : scene_.spec().width;
            courtM.x = std::clamp(courtM.x, 0.f, maxX);
            courtM.y = std::clamp(courtM.y, 0.f, maxY);
            int snapId = -1;
            if (chalkboard_.tool() != bv::ui::ChalkTool::ZoneCircle) {
                int cand = minimap_.hitTest(g, m, frame_, whatIf_.empty() ? nullptr : &whatIf_);
                if (cand < 0) {
                    cand = bv::ui::Chalkboard::findSnapPlayer(frame_, courtM, tunerParams_.sanitized().snapRadiusM);
                }
                glm::vec2 snappedM{};
                if (cand >= 0 && findTrackCourtM(frame_, cand, maxX, maxY, snappedM)) {
                    courtM = snappedM;
                    snapId = cand;
                }
            }
            const auto rng = activeStrokeFrameRange();
            chalkboard_.beginStroke(courtM, rng.first, rng.second, Team::Unknown, snapId);
            if (snapId >= 0) {
                showOsd("SNAP: " + formatPlayerLabel(snapId, "PLAYER"), 0.65);
            }
            dragKind_ = DragKind::DrawMinimapChalk;
            return;
        }

        const int id = minimap_.hitTest(g, m, frame_, whatIf_.empty() ? nullptr : &whatIf_);
        if (id >= 0 && !shell_.playing && real_) {
            // Arm paused What-If drag candidate; small movement (<=4px) resolves as selection click on release.
            dragKind_       = DragKind::WhatIfPlayer;
            pressMouse_     = m;
            pressPlayerId_  = id;
            whatIfDragging_ = false;
            pressOrigCourtM_ = {0.f, 0.f};
            const bv::FrameTracks& refBase = real_ ? smoothedBase_ : baseFrame_;
            for (const bv::Track& tr : refBase.tracks) {
                if (tr.selectionId() == id) { pressOrigCourtM_ = tr.courtM; break; }
            }
            return;
        }

        // Plain selection click (supports Shift+Click or 2nd click in Matchup mode)
        const bool wantSecond = id >= 0 && (ofGetKeyPressed(OF_KEY_SHIFT) ||
                                            (paneMode_ == bv::ui::BottomPaneMode::Matchup &&
                                             selectedTrack_ >= 0 && id != selectedTrack_ && secondaryTrack_ < 0));
        applyTrackSelectionClick(id, wantSecond, selectedTrack_, secondaryTrack_);
        if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) panel_.lockedRow = -1;
        if (real_ && selectedTrack_ >= 0) showRealFrame(true);
        if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(true);
        return;
    }

    if (real_ && pipe_ && videoImg_.isAllocated()) {
        if (shell_.videoZoom > 1.01f && bv::ui::videoZoomBadgeRect(L, shell_).inside(m.x, m.y)) {
            resetVideoZoom(true);
            updateHover(x, y);
            return;
        }
        if (chalkboard_.tool() == bv::ui::ChalkTool::Off && result_.ok &&
            bv::ui::videoHudRect(L, hudExpanded_ || !result_.calib.trusted).inside(m.x, m.y)) {
            lastVideoEmptyClickTime_ = -10.0;
            hudExpanded_ = !hudExpanded_;
            return;
        }
        const ofRectangle lb = bv::ui::videoLetterboxRect(L);
        if (lb.inside(m.x, m.y)) {
            if (chalkboard_.tool() != bv::ui::ChalkTool::Off) {
                if (const bv::CourtModel* cm = pipe_->courtModelAt(pipe_->videoSourceFrame(playhead_))) {
                    const float maxX = pipe_->spec().length;
                    const float maxY = pipe_->spec().width;
                    int snapId = -1;
                    glm::vec2 courtM{};
                    bool haveStart = false;
                    if (chalkboard_.tool() != bv::ui::ChalkTool::ZoneCircle) {
                        const bv::ui::RealVideoView view = makeRealVideoView();
                        const int cand = findVideoSnapPlayer(L, view, m, -1, tunerParams_.sanitized().snapRadiusM);
                        if (cand >= 0 &&
                            (findTrackCourtM(frame_, cand, maxX, maxY, courtM) ||
                             (view.displayFrame != nullptr && view.displayFrame != &frame_ &&
                              findTrackCourtM(*view.displayFrame, cand, maxX, maxY, courtM)))) {
                            snapId    = cand;
                            haveStart = true;
                        }
                    }
                    if (!haveStart) {
                        const ofRectangle vr = bv::ui::videoContentRect(L, shell_.videoZoom, shell_.videoPanNorm);
                        const float px = (m.x - vr.x) * (static_cast<float>(videoImg_.getWidth()) / std::max(1.f, vr.width));
                        const float py = (m.y - vr.y) * (static_cast<float>(videoImg_.getHeight()) / std::max(1.f, vr.height));
                        courtM = cm->imageToCourt(glm::vec2(px, py));
                        if (std::isfinite(courtM.x) && std::isfinite(courtM.y)) {
                            courtM.x  = std::clamp(courtM.x, 0.f, maxX);
                            courtM.y  = std::clamp(courtM.y, 0.f, maxY);
                            haveStart = true;
                        }
                    }
                    if (haveStart) {
                        const auto rng = activeStrokeFrameRange();
                        chalkboard_.beginStroke(courtM, rng.first, rng.second, Team::Unknown, snapId);
                        if (snapId >= 0) {
                            showOsd("SNAP: " + formatPlayerLabel(snapId, "PLAYER"), 0.65);
                        }
                        videoDragStartPx_ = m;
                        dragKind_         = DragKind::DrawVideoChalk;
                        return;
                    }
                } else {
                    showOsd("CUTAWAY: SEEK TO SHOT TO DRAW", 1.10);
                    return;
                }
            } else if (shell_.videoZoom > 1.01f) {
                // Arm zoomed pan; small movement (<= 4px) resolves as player click or empty double-click reset on release.
                dragKind_          = DragKind::PanVideo;
                pressMouse_        = m;
                videoPanStartNorm_ = shell_.videoPanNorm;
                videoPanDragging_  = false;
                videoPanButton_    = 0;
                return;
            } else {
                const int hitId = bv::ui::hitTestVideoPlayer(L, makeRealVideoView(), m);
                if (hitId >= 0) {
                    lastVideoEmptyClickTime_ = -10.0;
                    const bool wantSecond = ofGetKeyPressed(OF_KEY_SHIFT) ||
                                            (paneMode_ == bv::ui::BottomPaneMode::Matchup &&
                                             selectedTrack_ >= 0 && hitId != selectedTrack_ && secondaryTrack_ < 0);
                    applyTrackSelectionClick(hitId, wantSecond, selectedTrack_, secondaryTrack_);
                    if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) panel_.lockedRow = -1;
                    if (selectedTrack_ >= 0) showRealFrame(true);
                    if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(true);
                    return;
                }
                if (selectedTrack_ >= 0 || secondaryTrack_ >= 0) {
                    selectedTrack_  = -1;
                    secondaryTrack_ = -1;
                    if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(true);
                    return;
                }
            }
        }
    }

    if (shell_.isLongTimeline()) {
        if (!shell_.quarters.empty()) {
            for (int qi = -1; qi < static_cast<int>(shell_.quarters.size()); ++qi) {
                if (bv::ui::timelineQuarterPillRect(L, shell_, qi).inside(m.x, m.y)) {
                    if (qi >= 0 && !shell_.quarters[static_cast<std::size_t>(qi)].analyzed) return;
                    shell_.selectQuarter(qi);
                    if (qi >= 0) {
                        const double q0 = shell_.quarters[static_cast<std::size_t>(qi)].startSec;
                        const double q1 = shell_.quarters[static_cast<std::size_t>(qi)].endSec;
                        const bv::TacticalSegment* fallbackSeg = nullptr;
                        const bv::TacticalSegment* liveSeg     = nullptr;
                        for (const bv::TacticalSegment& seg : shell_.segments) {
                            if (seg.startSec >= q0 - 0.5) {
                                if (!fallbackSeg) fallbackSeg = &seg;
                                if (seg.kind != bv::SegmentKind::DeadBall && seg.startSec <= q1 + 0.5) {
                                    liveSeg = &seg;
                                    break;
                                }
                            }
                        }
                        if (liveSeg || fallbackSeg) {
                            seekToFrame((liveSeg ? liveSeg : fallbackSeg)->startFrame, true);
                        }
                    }
                    return;
                }
            }
        }
        if (bv::ui::timelineSkipCutRect(L, shell_).inside(m.x, m.y)) {
            shell_.skipCutaways = !shell_.skipCutaways;
            showOsd(shell_.skipCutaways ? "SKIP CUTAWAYS: ON" : "SKIP CUTAWAYS: OFF", 0.80);
            return;
        }
        if (bv::ui::timelineMacroRect(L, shell_).inside(m.x, m.y)) {
            dragKind_ = DragKind::PanMacro;
            const double targetT = bv::ui::timelineMacroTimeAtX(L, shell_, m.x);
            const double v0 = shell_.viewStartSec;
            const double v1 = (shell_.viewEndSec > v0 + 1e-3) ? shell_.viewEndSec : shell_.durationSec;
            const double span = std::max(1e-3, v1 - v0);
            const double n0 = std::clamp(targetT - span * 0.5, 0.0, std::max(0.0, shell_.durationSec - span));
            shell_.viewStartSec  = n0;
            shell_.viewEndSec    = n0 + span;
            shell_.activeQuarter = -1;
            return;
        }
    }

    if (bv::ui::timelineTransportRect(L, shell_, 0).inside(m.x, m.y)) { jumpToSegment(-1); return; }
    if (bv::ui::timelineTransportRect(L, shell_, 1).inside(m.x, m.y)) {
        shell_.playing = !shell_.playing;
        if (shell_.playing) clearWhatIf();
        return;
    }
    if (bv::ui::timelineTransportRect(L, shell_, 2).inside(m.x, m.y)) { jumpToSegment(+1); return; }
    if (bv::ui::timelineSpeedRect(L, shell_).inside(m.x, m.y)) { cyclePlaybackSpeed(0); return; }
    if (bv::ui::timelineLoopRect(L, shell_).inside(m.x, m.y)) { toggleLoopMode(); return; }

    const int segHit = bv::ui::hitTestTimelineSegmentLabel(L, shell_, m);
    if (segHit >= 0 && segHit < static_cast<int>(shell_.segments.size())) {
        clearWhatIf();
        seekToFrame(shell_.segments[static_cast<std::size_t>(segHit)].startFrame, true);
        return;
    }

    const ofRectangle strip = bv::ui::timelineActiveStripRect(L, shell_);
    if (strip.inside(m.x, m.y)) {
        dragSeek_  = true;
        dragKind_  = DragKind::SeekTimeline;
        dragStrip_ = strip;
        if (real_ && !shell_.segments.empty()) {
            const double t = bv::ui::timelineTimeAtX(L, shell_, m.x);
            seekToFrame(static_cast<int>(std::lround(t * static_cast<double>(realFps_))), false);
        } else {
            seekTo((m.x - strip.x) / std::max(1.f, strip.width));
        }
    }
}

void ofApp::mouseReleased(int x, int y, int button) {
    if (dragKind_ == DragKind::PanVideo && button == videoPanButton_) {
        const bool dragged = videoPanDragging_;
        dragKind_          = DragKind::None;
        videoPanDragging_  = false;
        videoPanButton_    = -1;
        if (button == 0 && !dragged && real_ && pipe_ && videoImg_.isAllocated()) {
            layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
            const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
            const int hitId = bv::ui::hitTestVideoPlayer(layout_, makeRealVideoView(), m);
            if (hitId >= 0) {
                lastVideoEmptyClickTime_ = -10.0;
                const bool wantSecond = ofGetKeyPressed(OF_KEY_SHIFT) ||
                                        (paneMode_ == bv::ui::BottomPaneMode::Matchup &&
                                         selectedTrack_ >= 0 && hitId != selectedTrack_ && secondaryTrack_ < 0);
                applyTrackSelectionClick(hitId, wantSecond, selectedTrack_, secondaryTrack_);
                if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) panel_.lockedRow = -1;
                if (selectedTrack_ >= 0) showRealFrame(true);
                if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(true);
            } else if (bv::ui::videoLetterboxRect(layout_).inside(m.x, m.y)) {
                const double nowSec = static_cast<double>(ofGetElapsedTimeMillis()) * 0.001;
                if ((nowSec - lastVideoEmptyClickTime_) <= 0.35 &&
                    glm::distance(m, lastVideoEmptyClickPos_) <= 6.f) {
                    lastVideoEmptyClickTime_ = -10.0;
                    resetVideoZoom(true);
                } else {
                    lastVideoEmptyClickTime_ = nowSec;
                    lastVideoEmptyClickPos_  = m;
                    if (selectedTrack_ >= 0 || secondaryTrack_ >= 0) {
                        selectedTrack_  = -1;
                        secondaryTrack_ = -1;
                        if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(true);
                    }
                }
            }
        }
        updateHover(x, y);
        return;
    }

    if (button != 0) return;
    const DragKind prevDrag = dragKind_;
    const bool wasDragging = dragSeek_ || prevDrag == DragKind::SeekTimeline || prevDrag == DragKind::SeekCurve;
    dragSeek_ = false;
    dragKind_ = DragKind::None;

    if (prevDrag == DragKind::TuneSlider) {
        activeTunerSlider_ = -1;
        saveUserPrefsNow();
        updateHover(x, y);
        return;
    }

    if (prevDrag == DragKind::DrawMinimapChalk || prevDrag == DragKind::DrawVideoChalk) {
        // Capture the final pointer coordinate on release so quick swipes never lose their tail delta.
        layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
        const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
        if (prevDrag == DragKind::DrawMinimapChalk) {
            const auto g = minimap_.computeGeom(layout_);
            glm::vec2 courtM = minimap_.screenToCourt(g, m);
            const float maxX = (real_ && pipe_) ? pipe_->spec().length : scene_.spec().length;
            const float maxY = (real_ && pipe_) ? pipe_->spec().width : scene_.spec().width;
            courtM.x = std::clamp(courtM.x, 0.f, maxX);
            courtM.y = std::clamp(courtM.y, 0.f, maxY);
            int endSnapId = -1;
            if (chalkboard_.tool() == bv::ui::ChalkTool::PassArrow) {
                const int cand = bv::ui::Chalkboard::findSnapPlayer(
                    frame_, courtM, tunerParams_.sanitized().snapRadiusM, chalkboard_.previewAnchorStartId());
                glm::vec2 snappedM{};
                if (cand >= 0 && findTrackCourtM(frame_, cand, maxX, maxY, snappedM)) {
                    courtM    = snappedM;
                    endSnapId = cand;
                }
            }
            chalkboard_.updateStroke(courtM, endSnapId);
        } else if (real_ && pipe_ && videoImg_.isAllocated()) {
            if (const bv::CourtModel* cm = pipe_->courtModelAt(pipe_->videoSourceFrame(playhead_))) {
                const float maxX = pipe_->spec().length;
                const float maxY = pipe_->spec().width;
                bool snapped = false;
                if (chalkboard_.tool() == bv::ui::ChalkTool::PassArrow) {
                    const bv::ui::RealVideoView view = makeRealVideoView();
                    const int endSnapId = findVideoSnapPlayer(layout_, view, m, chalkboard_.previewAnchorStartId(),
                                                              tunerParams_.sanitized().snapRadiusM);
                    glm::vec2 snappedM{};
                    if (endSnapId >= 0 &&
                        (findTrackCourtM(frame_, endSnapId, maxX, maxY, snappedM) ||
                         (view.displayFrame != nullptr && view.displayFrame != &frame_ &&
                          findTrackCourtM(*view.displayFrame, endSnapId, maxX, maxY, snappedM)))) {
                        chalkboard_.updateStroke(snappedM, endSnapId);
                        snapped = true;
                    }
                }
                if (!snapped) {
                    const ofRectangle vr = bv::ui::videoContentRect(layout_, shell_.videoZoom, shell_.videoPanNorm);
                    const float px = (m.x - vr.x) * (static_cast<float>(videoImg_.getWidth()) / std::max(1.f, vr.width));
                    const float py = (m.y - vr.y) * (static_cast<float>(videoImg_.getHeight()) / std::max(1.f, vr.height));
                    glm::vec2 courtM = cm->imageToCourt(glm::vec2(px, py));
                    if (std::isfinite(courtM.x) && std::isfinite(courtM.y)) {
                        courtM.x = std::clamp(courtM.x, 0.f, maxX);
                        courtM.y = std::clamp(courtM.y, 0.f, maxY);
                        chalkboard_.updateStroke(courtM, -1);
                    }
                }
            }
        }
        const std::size_t beforeCount = chalkboard_.strokes().size();
        chalkboard_.endStroke();
        if (chalkboard_.strokes().size() != beforeCount) {
            annotationsDirty_ = true;
            saveAnnotationsNow();
        } else if (prevDrag == DragKind::DrawVideoChalk &&
                   glm::distance(m, videoDragStartPx_) >= 12.f) {
            showOsd("DRAG ON COURT FLOOR", 0.90);
        }
        updateHover(x, y);
        return;
    }

    if (prevDrag == DragKind::WhatIfPlayer) {
        const bool dragged = whatIfDragging_;
        const int  pid     = pressPlayerId_;
        whatIfDragging_    = false;
        pressPlayerId_     = -1;
        if (!dragged && pid >= 0) {
            const bool wantSecond = ofGetKeyPressed(OF_KEY_SHIFT) ||
                                    (paneMode_ == bv::ui::BottomPaneMode::Matchup &&
                                     selectedTrack_ >= 0 && pid != selectedTrack_ && secondaryTrack_ < 0);
            applyTrackSelectionClick(pid, wantSecond, selectedTrack_, secondaryTrack_);
            if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) panel_.lockedRow = -1;
            if (real_ && selectedTrack_ >= 0) showRealFrame(true);
            if (paneMode_ == bv::ui::BottomPaneMode::Matchup) refreshPairwiseSeries(true);
        }
        updateHover(x, y);
        return;
    }

    if (wasDragging && real_ && pendingTrailRebuild_ && selectedTrack_ >= 0) {
        pendingTrailRebuild_ = false;
        showRealFrame(true);
    } else {
        pendingTrailRebuild_ = false;
    }
    if (wasDragging && real_) {
        notifyPrefetch();
    }
    if (prevDrag != DragKind::None) {
        updateHover(x, y);
    }
}

void ofApp::mouseScrolled(int x, int y, float scrollX, float scrollY) {
    (void)scrollX;
    if (mode_ != Mode::Ui || std::fabs(scrollY) < 1e-4f) return;
    layout_ = bv::ui::computeLayout(static_cast<float>(ofGetWidth()), static_cast<float>(ofGetHeight()));
    if (shell_.clipMenuOpen) {
        const ofRectangle menuR = bv::ui::clipMenuRect(layout_, shell_);
        if (menuR.inside(static_cast<float>(x), static_cast<float>(y))) {
            bv::ui::scrollClipMenu(shell_, layout_, (scrollY > 0.f) ? -1 : +1);
            shell_.hoveredClipMenuIndex = bv::ui::hitTestClipMenu(
                layout_, shell_, glm::vec2(static_cast<float>(x), static_cast<float>(y)));
        }
        return;
    }
    if (shell_.importModalOpen || shell_.helpOverlayOpen) return;

    const bool ctrlHeld = ofGetKeyPressed(OF_KEY_CONTROL) ||
                          ofGetKeyPressed(OF_KEY_LEFT_CONTROL) ||
                          ofGetKeyPressed(OF_KEY_RIGHT_CONTROL);
    if (!ctrlHeld && paneMode_ == bv::ui::BottomPaneMode::Tuner) {
        const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
        const int sIdx = bv::ui::TunerPanel::hitTestSlider(layout_, m);
        if (sIdx >= 0) {
            const bool shiftHeld = ofGetKeyPressed(OF_KEY_SHIFT) ||
                                   ofGetKeyPressed(OF_KEY_LEFT_SHIFT) ||
                                   ofGetKeyPressed(OF_KEY_RIGHT_SHIFT);
            const int stepDelta = (scrollY > 0.f ? +1 : -1) * (shiftHeld ? 5 : 1);
            bv::ui::TunerPanel::nudgeParam(tunerParams_, sIdx, stepDelta);
            if (sIdx == static_cast<int>(bv::ui::TunerParamId::OpenThresh)) {
                applyWhatIfAndMatchups();
                cachedPairA_ = -1;
            }
            saveUserPrefsNow();
            hoveredTunerSlider_ = sIdx;
            return;
        }
    }
    if (ctrlHeld && real_ && pipe_ && videoImg_.isAllocated()) {
        const glm::vec2 m(static_cast<float>(x), static_cast<float>(y));
        if (bv::ui::videoLetterboxRect(layout_).inside(m.x, m.y)) {
            const float factor = (scrollY > 0.f) ? 1.20f : (1.0f / 1.20f);
            bv::ui::zoomVideoAroundPoint(layout_, shell_, m, factor);
            char zBuf[32];
            std::snprintf(zBuf, sizeof(zBuf), "VIDEO ZOOM %.1fx", static_cast<double>(shell_.videoZoom));
            showOsd(zBuf, 0.70);
            updateHover(x, y);
            return;
        }
    }
    if (!real_ || shell_.durationSec <= 5.0) return;
    if (!layout_.timeline.inside(static_cast<float>(x), static_cast<float>(y))) return;

    const double focusT = bv::ui::timelineTimeAtX(layout_, shell_, static_cast<float>(x));
    shell_.zoomAround(focusT, (scrollY > 0.f) ? 0.80 : 1.25);
}

void ofApp::dragEvent(ofDragInfo dragInfo) {
    if (mode_ != Mode::Ui || dragInfo.files.empty()) return;
    const std::string dropped = bv::pathutil::pathToUtf8(dragInfo.files.front());
    if (const auto matched = bv::Pipeline::findCachedClipForSource(ofToDataPath("cache", true), dropped)) {
        shell_.importModalOpen      = false;
        shell_.helpOverlayOpen      = false;
        shell_.clipMenuOpen         = false;
        shell_.hoveredClipMenuIndex = -1;
        switchToClip(matched->videoPath);
        if (real_) {
            showOsd("OPENED CACHED: " + matched->displayName, 1.30);
        }
        return;
    }
    openImportModalWithSource(dropped);
}

void ofApp::keyPressed(ofKeyEventArgs& e) {
    // On Windows/GLFW, top-row Ctrl+0 yields e.key == 0 via Win32 ToUnicode while e.keycode == '0' (KP0 == 320).
    if (e.key == 0 && (e.keycode == '0' || e.keycode == 320) && e.hasModifier(OF_KEY_CONTROL)) {
        keyPressed('0');
        return;
    }
    keyPressed(e.key);
}

void ofApp::keyPressed(int key) {
    if (key == OF_KEY_ESC) {
        if (mode_ != Mode::Ui) {
            ofExit();
            return;
        }
        if (shell_.clipMenuOpen) {
            shell_.clipMenuOpen         = false;
            shell_.hoveredClipMenuIndex = -1;
            escConfirmTimer_            = 0.0;
            return;
        }
        if (shell_.importModalOpen) {
            shell_.importModalOpen = false;
            escConfirmTimer_       = 0.0;
            return;
        }
        if (shell_.helpOverlayOpen) {
            shell_.helpOverlayOpen = false;
            escConfirmTimer_       = 0.0;
            return;
        }
        if (chalkboard_.isDrawing()) {
            chalkboard_.cancelStroke();
            if (dragKind_ == DragKind::DrawMinimapChalk || dragKind_ == DragKind::DrawVideoChalk) {
                dragKind_ = DragKind::None;
            }
            escConfirmTimer_ = 0.0;
            showOsd("STROKE CANCELLED", 0.75);
            return;
        }
        if (chalkboard_.tool() != bv::ui::ChalkTool::Off) {
            chalkboard_.setTool(bv::ui::ChalkTool::Off);
            if (dragKind_ == DragKind::DrawMinimapChalk || dragKind_ == DragKind::DrawVideoChalk) {
                dragKind_ = DragKind::None;
            }
            escConfirmTimer_ = 0.0;
            showOsd("CHALK OFF", 0.85);
            return;
        }
        if (!whatIf_.empty()) {
            clearWhatIf();
            escConfirmTimer_ = 0.0;
            showOsd("WHAT-IF RESET", 0.85);
            return;
        }
        if (selectedTrack_ >= 0 || secondaryTrack_ >= 0) {
            selectedTrack_  = -1;
            secondaryTrack_ = -1;
            if (!showAreaHull_ && panel_.lockedRow == bv::ui::SidePanel::kAreaRow) {
                panel_.lockedRow = -1;
            }
            if (paneMode_ == bv::ui::BottomPaneMode::Matchup) {
                refreshPairwiseSeries(true);
            }
            escConfirmTimer_ = 0.0;
            showOsd("FOCUS CLEARED", 0.85);
            return;
        }
        if (rangeStart_ >= 0 || rangeEnd_ >= 0) {
            rangeStart_            = -1;
            rangeEnd_              = -1;
            shell_.rangeStartFrame = -1;
            shell_.rangeEndFrame   = -1;
            if (paneMode_ == bv::ui::BottomPaneMode::Matchup) {
                refreshPairwiseSeries(true);
            }
            escConfirmTimer_ = 0.0;
            showOsd("RANGE CLEARED", 0.85);
            return;
        }
        if (shell_.videoZoom > 1.01f) {
            resetVideoZoom(true);
            escConfirmTimer_ = 0.0;
            return;
        }
        if (escConfirmTimer_ > 0.0) {
            escConfirmTimer_ = 0.0;
            saveUserPrefsNow();
            if (annotationsDirty_) saveAnnotationsNow();
            ofExit();
            return;
        }
        escConfirmTimer_ = 1.5;
        if (shell_.importJob.active) {
            showOsd(std::string("IMPORT RUNNING ") + bv::ui::kMiddle + " PRESS ESC AGAIN TO QUIT", 1.55);
        } else {
            showOsd("PRESS ESC AGAIN TO EXIT", 1.55);
        }
        return;
    }
    if (mode_ != Mode::Ui) return;
    escConfirmTimer_ = 0.0;

    const bool ctrlHeld = ofGetKeyPressed(OF_KEY_CONTROL) ||
                          ofGetKeyPressed(OF_KEY_LEFT_CONTROL) ||
                          ofGetKeyPressed(OF_KEY_RIGHT_CONTROL);

    // Ctrl+V pastes a video URL or path straight into the Import modal
    if (ctrlHeld && (key == 'v' || key == 'V' || key == 22)) {
        if (ofAppBaseWindow* win = ofGetWindowPtr()) {
            openImportModalWithSource(sanitizeClipboardSingleLine(win->getClipboardString()));
        }
        return;
    }
    if (shell_.importModalOpen) {
        if (key == OF_KEY_RETURN) {
            if (!openMatchedCachedImport()) startImportFromModal();
            return;
        }
        if (ctrlHeld && (key == 'a' || key == 'A' || key == 1 ||
                         key == OF_KEY_BACKSPACE || key == 127)) {
            shell_.importSourceInput.clear();
            shell_.importModalError.clear();
            updateImportMatchedClip();
            return;
        }
        if (key == OF_KEY_BACKSPACE || key == OF_KEY_DEL) {
            if (!shell_.importSourceInput.empty()) {
                bv::ui::utf8PopBack(shell_.importSourceInput);
                shell_.importModalError.clear();
                updateImportMatchedClip();
            }
            return;
        }
        if (!ctrlHeld && key >= 32 && key <= 126) {
            if (shell_.importSourceInput.size() < 512u) {
                shell_.importSourceInput.push_back(static_cast<char>(key));
                shell_.importModalError.clear();
                updateImportMatchedClip();
            }
            return;
        }
        // Swallow all other keys while Import modal is active so global hotkeys never fire
        return;
    }

    if (key == '?' || key == OF_KEY_F1) {
        shell_.helpOverlayOpen = !shell_.helpOverlayOpen;
        return;
    }
    if (shell_.helpOverlayOpen) {
        shell_.helpOverlayOpen = false;
        return;
    }

    const double spf = 1.0 / static_cast<double>(real_ ? realFps_ : scene_.fps());
    const bool shiftHeld = ofGetKeyPressed(OF_KEY_SHIFT) ||
                           ofGetKeyPressed(OF_KEY_LEFT_SHIFT) ||
                           ofGetKeyPressed(OF_KEY_RIGHT_SHIFT);

    auto stepByArrow = [&](int dir) {
        if (real_) {
            int stepFrames = 1;
            std::string osd;
            if (shell_.playing) {
                const float secs = shiftHeld ? 5.0f : 2.0f;
                stepFrames = std::max(1, static_cast<int>(std::lround(realFps_ * secs)));
                osd = (dir < 0 ? "-" : "+") + std::to_string(static_cast<int>(secs)) + "s";
            } else if (ctrlHeld) {
                stepFrames = std::max(1, static_cast<int>(std::lround(realFps_)));
                osd = (dir < 0) ? "-1s" : "+1s";
            } else if (shiftHeld) {
                stepFrames = std::max(1, static_cast<int>(std::lround(realFps_ * 0.25f)));
                osd = (dir < 0 ? "-" : "+") + std::to_string(stepFrames) + "f";
            } else {
                osd = (dir < 0) ? "-1f" : "+1f";
            }
            const int delta = dir * stepFrames;
            seekToFrame(playhead_ + delta, delta < 0 || delta > kMaxSyncTrailSteps);
            showOsd(osd, 0.50);
            return;
        }
        double deltaSec = spf;
        if (shell_.playing) deltaSec = shiftHeld ? 5.0 : 2.0;
        else if (ctrlHeld)  deltaSec = 1.0;
        else if (shiftHeld) deltaSec = 0.25;
        timeSec_   = std::max(0.0, timeSec_ + static_cast<double>(dir) * deltaSec);
        demoDirty_ = true;
    };

    auto jumpRoundOrSegment = [&](int dir) {
        if (real_) {
            jumpToSegment(dir);
            return;
        }
        const int n = static_cast<int>(shell_.rounds.size());
        if (n <= 0) return;
        shell_.currentRound = (shell_.currentRound + dir + n) % n;
        shell_.roundNo      = shell_.currentRound + 1;
        const auto& r       = shell_.rounds[static_cast<std::size_t>(shell_.currentRound)];
        shell_.possession   = r.possession;
        timeSec_            = r.startSec;
        demoDirty_          = true;
    };

    switch (key) {
        case ' ':
            shell_.playing = !shell_.playing;
            if (shell_.playing) clearWhatIf();
            break;
        case 'k':
        case 'K':
            shell_.playing = false;
            break;
        case 'j':
        case 'J': {
            const float secs = shiftHeld ? 5.0f : 1.0f;
            if (real_) seekToFrame(playhead_ - std::max(1, static_cast<int>(std::lround(realFps_ * secs))), true);
            else       { timeSec_ = std::max(0.0, timeSec_ - static_cast<double>(secs)); demoDirty_ = true; }
            showOsd("-" + std::to_string(static_cast<int>(secs)) + "s", 0.50);
            break;
        }
        case 'l':
        case 'L': {
            const float secs = shiftHeld ? 5.0f : 1.0f;
            if (real_) seekToFrame(playhead_ + std::max(1, static_cast<int>(std::lround(realFps_ * secs))), true);
            else       { timeSec_ += static_cast<double>(secs); demoDirty_ = true; }
            showOsd("+" + std::to_string(static_cast<int>(secs)) + "s", 0.50);
            break;
        }
        case '-':
        case '_':
            cyclePlaybackSpeed(-1);
            break;
        case '=':
        case '+':
            cyclePlaybackSpeed(+1);
            break;
        case 'i':
        case 'I':
            hudExpanded_ = !hudExpanded_;
            break;
        case OF_KEY_LEFT:
            stepByArrow(-1);
            break;
        case OF_KEY_RIGHT:
            stepByArrow(+1);
            break;
        case OF_KEY_UP:
            jumpRoundOrSegment(-1);
            break;
        case OF_KEY_DOWN:
            jumpRoundOrSegment(+1);
            break;
        case 'h':
        case 'H':
            executeControlAction(bv::ui::ControlAction::ToggleVideoOverlay);
            break;
        case 'v':
        case 'V':
            executeControlAction(bv::ui::ControlAction::ToggleCamFov);
            break;
        case 'f':
        case 'F':
            executeControlAction(bv::ui::ControlAction::ToggleHalfCourt);
            break;
        case 't':
        case 'T':
            executeControlAction(bv::ui::ControlAction::ToggleJerseyTags);
            break;
        case 'g':
        case 'G':
            executeControlAction(bv::ui::ControlAction::ToggleGuard);
            break;
        case 'm':
        case 'M':
            executeControlAction(paneMode_ == bv::ui::BottomPaneMode::Matchup
                                     ? bv::ui::ControlAction::ModeControls
                                     : bv::ui::ControlAction::ModeMatchup);
            break;
        case 'p':
        case 'P':
            if (paneMode_ == bv::ui::BottomPaneMode::Tuner) {
                executeControlAction(bv::ui::ControlAction::ModeControls);
            } else {
                executeControlAction(bv::ui::ControlAction::ModeTuner);
                showOsd("PARAMETER TUNER", 0.85);
            }
            break;
        case '[':
            executeControlAction(bv::ui::ControlAction::SetRangeIn);
            break;
        case ']':
            executeControlAction(bv::ui::ControlAction::SetRangeOut);
            break;
        case '\\':
            executeControlAction(bv::ui::ControlAction::ClearRange);
            break;
        case 'd':
        case 'D': {
            const bv::ui::ChalkTool t = chalkboard_.cycleTool();
            if (dragKind_ == DragKind::DrawMinimapChalk || dragKind_ == DragKind::DrawVideoChalk) {
                dragKind_ = DragKind::None;
            }
            showOsd(std::string("CHALK: ") + bv::ui::Chalkboard::toolName(t), 0.70);
            break;
        }
        case 'z':
        case 'Z':
            executeControlAction(bv::ui::ControlAction::ChalkUndo);
            break;
        case 'x':
        case 'X':
            executeControlAction(bv::ui::ControlAction::ChalkClear);
            break;
        case '0':
            if (ctrlHeld) {
                if (real_) resetVideoZoom(true);
            } else {
                executeControlAction(bv::ui::ControlAction::ResetWhatIf);
            }
            break;
        case 'o':
        case 'O':
            shell_.clipMenuOpen         = false;
            shell_.hoveredClipMenuIndex = -1;
            cycleClip(shiftHeld ? -1 : +1);
            break;
        case 'r':
        case 'R':
            executeControlAction(bv::ui::ControlAction::SavePng);
            break;
        case 's':
        case 'S':
            if (!ctrlHeld) {
                executeControlAction(bv::ui::ControlAction::OpenStatsAgent);
            }
            break;
        case 'u':
        case 'U':
            if (!ctrlHeld) {
                toggleLoopMode();
            }
            break;
        case 'b':
        case 'B':
            if (!ctrlHeld) {
                if (shiftHeld) jumpToNextBookmark();
                else           toggleBookmarkAtPlayhead();
            }
            break;
        default:
            // 1..6 switch to Metrics tab and highlight the Nth metric row (UI_SPEC sec. 8)
            if (key >= '1' && key <= '6') {
                const int idx = key - '1';
                paneMode_        = bv::ui::BottomPaneMode::Metrics;
                panel_.lockedRow = (panel_.lockedRow == idx) ? -1 : idx;
                showAreaHull_    = (panel_.lockedRow == bv::ui::SidePanel::kAreaRow);
            }
            break;
    }
}

