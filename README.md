# BasketVision

Single-camera basketball court-plane spatial measurement and interactive tactical review workbench built with C++20, openFrameworks 0.12.1, OpenCV 4.11, and ONNX Runtime.

BasketVision projects uncalibrated 5v5 broadcast video onto a physical court plane in metres (`28.65 x 15.24 m`) so coaches and analysts can combine objective formation metrics with interactive floor-projected tactical arrows, two-tone foreground leg occlusion, defender guard zones, pairwise matchup curves, and counterfactual What-If spacing simulations at 60 fps.

![BasketVision live CONTROLS switchboard with floor-projected tactical arrows, foreground leg occlusion, guard rings, and 2D convex hull](assets/screenshots/controls_and_arrows.png)

## Product features and interactive walkthrough

### 1. Tactical floor arrows and bidirectional chalkboard (`CHALK`, key `D`)

All tactical diagrams are stored in physical court metres and expanded in court space before projection onto the broadcast hardwood via `CourtModel::courtToImage()`, so arrowheads, dashed gaps, T-bars, and zone circles maintain exact perspective foreshortening across camera pans and zooms. You can draw directly on either the broadcast video floor or the synchronized 2D walnut court.

| Tool | Visual style | Physical geometry & dynamic behavior |
|---|---|---|
| `-> RUN` (`RunArrow`) | Solid amber-gold arrow (`#F59E0B`), flips to **emerald green** on arrival | `0.45 m` perspective arrowhead wings. Starting within `0.95 m` of a player snaps the arrow origin to that player's track ID (foot-point matched on video to remove height parallax). During playback, the arrow moves dynamically with the player while a `0.72 m` 32-gon destination target ring turns from amber to emerald once the cutter arrives within `0.85 m`. |
| `--> PASS` (`PassArrow`) | Dashed emerald-green arrow | `0.55 m` court-metre dashes. Snaps **both** start and end points to distinct tracked players (preventing self-loops), so the passing lane stretches and rotates live between passer and receiver as play unfolds. |
| `-\| SCREEN` (`ScreenBar`) | Solid crisp-white shaft with perpendicular T-bar | `0.96 m` perpendicular screen bar (`0.48 m` half-width). Snaps to the screener and aligns the screen angle on both the broadcast floor and 2D court. |
| `O ZONE` (`ZoneCircle`) | Amber-gold floor ellipse | Court-fixed 32-vertex circle (`>= 0.45 m` radius) for highlighting paint seals, weak-side help pockets, or corner shooting windows. |

- **Two-tone foreground leg occlusion (`FloorOcclusion`):** Floor-projected arrows, target rings, guard zones, and open-catch halos never float flat over players' bodies. BasketVision samples bright and dark hardwood prototypes around each player's lower body and composites players' shins and sneakers cleanly **above** every floor graphic while keeping jersey tags sharp on the top layer.
- **Interactive `CONTROLS` switchboard:** Alongside the `CHALK` bar (`OFF`, `-> RUN`, `--> PASS`, `-\| SCREEN`, `O ZONE`) and `EDIT` bar (`UNDO`, `CLEAR`, `SET [`, `SET ]`, `FULL SHOT`), the `BOARD` row toggles `GUARD` (defender contest rings), `AREA HULL` (team spacing convex hull polygon on the 2D board), `HALF COURT` (full-court vs. active half-court zoom), and `CAM FOV` (broadcast camera ground-plane frustum), while the `VIDEO` row toggles `BOXES & COURT`, `JERSEY TAGS`, and active team focus.
- **Persistence and undo:** Strokes are scoped to the active calibrated possession segment, auto-hide on cutaway replays, save automatically to `annotations.json`, and support `UNDO`, `CLEAR`, or pressing `Esc` mid-drag to cancel only the active stroke.

![1600x900 tactical card close-up showing RUN cut arrow with target ring, PASS dashed arrow, SCREEN T-bar, ZONE ellipse, and foreground leg occlusion](assets/screenshots/floor_chalkboard.png)

### 2. Live 10-slider tactical floor tuner (`TUNE`, key `P`)

Press `P` (or click the `TUNE` tab) to tune every floor arrow, snapping threshold, guard halo, and leg-occlusion parameter live without occluding the broadcast video or 2D court:

- **Chalk & arrow controls:** `SNAP RADIUS` (`0.30-2.20 m`, default `0.95 m`), `ARRIVE DIST` (`0.25-2.00 m`, `0.85 m`), `TARGET RING` (`0.30-1.60 m`, `0.72 m`), `CHALK WIDTH` (`0.50-2.00x`, `1.00x`), and `HALO OPACITY` (`0.20-1.80x`, `1.00x`).
- **Spacing & occlusion controls:** `GUARD RADIUS` (`0.60-3.00 m`, `1.50 m`), `OPEN THRESH` (`1.80-6.00 m`, `3.50 m`, updates open-look detection live), `OPEN HALO` (`0.50-2.20 m`, `1.10 m`), `LEG OCCLUDE` (`0-100%`, `100%`), and `LEG MASK SENS` (`0.40-2.20x`, `1.00x`).
- **Quick interactions:** Sliders snap gently to factory defaults; hold `Shift+Drag` for continuous fine adjustment, scroll the mouse wheel to step, right-click any slider to reset it individually, or use the bottom `GUARD: ON/OFF`, `LEG: 100%/60%/OFF`, and `RESET ALL` pills. All settings persist automatically to `bin\data\_user_prefs.json`.

![Live 10-slider TUNE panel adjusting floor arrow width, snap/arrival thresholds, guard rings, and foreground leg occlusion in real time](assets/screenshots/live_tuner_panel.png)

### 3. Defender guard zones, emerald open-shooter halos, dual-player links, and `MATCHUP` curves

Quantify perimeter closeouts, screen separation, and open catch-and-shoot windows frame by frame:

- **Perspective `GUARD` rings & `OPEN` halos (`G`):** Projects `1.50 m` dashed blue defender contest rings, nearest-defender floor links, and dual `1.10 m`/`0.78 m` emerald open-catch halos (`OPEN X.Xm` pills) whenever an offensive player has `>= 3.50 m` of separation from the nearest defender, synchronized across both the broadcast floor and 2D board.
- **Dual-player court-meter link (`Click` + `Shift+Click`):** Selecting any two players renders synchronized `0.38 m` foot rings, a `0.35 m`-step perspective dashed floor connector, and a live court-meter distance pill on both views.
- **Interactive `MATCHUP SEPARATION` curve (`M`):** Plots full-possession pairwise separation with solid measured segments, dashed occlusion bridges, and `1.1 m SCREEN` / `3.5 m OPEN` reference lines (`MED`, `MIN`, `NOW`). Click any point along the curve to scrub the video straight to that frame.

![Defender guard zones, emerald OPEN shooter halos, dual-player distance link, and interactive MATCHUP SEPARATION curve](assets/screenshots/matchup_and_open_halos.png)

### 4. Broadcast-linked counterfactual "What-If" simulation and `1600x900` card export

Test defensive rotations or spacing adjustments without mutating saved tracking caches:

- Pause playback (`Space`) and drag any player token on the 2D walnut court. A `0.65 m` dashed origin ring, a leg-occluded **displacement arrow**, and a `0.75 m` gold target ring project directly onto the live broadcast hardwood while `TEAM GEOMETRY & SPACING` updates signed deltas (`WIDTH`, `DEPTH`, `AREA`, `SPACING`, `COMPACT`, `COVERED`) in real time.
- Press `0` to reset all What-If player overrides cleanly, or press `R` (`SAVE PNG`) to export a collision-safe `1600x900` PNG tactical card into `bin\data\exports\`.

![Broadcast-linked What-If displacement arrow, origin/target floor rings, and live signed team spacing deltas](assets/screenshots/whatif_simulation.png)

### 5. Live playback, clip import, full-game possession timeline, and multi-arena courts

- **Instant 60 fps review & `+ IMPORT`:** Switch among cached clips from the top-left clip picker, or click `+ IMPORT` to run offline `CUDA -> DirectML -> CPU` perception on any new `.mp4` broadcast clip and save a random-access FrameCache bundle for instant 60 fps scrubbing.
- **Possession & quarter navigation:** Press `Space` to play or pause, `Left` / `Right` to step frame by frame, click colored possession blocks (`P01..P230`) or quarter filters (`ALL`, `Q1`-`Q4`) to jump directly to a play, enable `SKIP CUT` to jump past non-court replays automatically, and scroll the mouse wheel (`1x`-`3x`) with drag-pan to inspect crowded paint actions.

![Live desktop studio overview with formation metrics bar and clip selector](assets/screenshots/01_studio_workspace.png)

![Full-game 230-possession timeline navigation and dual-player court-meter spacing](assets/screenshots/fullgame_possessions.png)

- **Multi-arena & NBA Cup colored courts:** Court-line homography and 30-team NBA branding work across both classic maple floors and saturated painted NBA Cup courts.

![NBA Cup painted floor calibration and 30-team NBA branding](assets/screenshots/nbacup_colored_court.png)

### Keyboard and mouse shortcuts

| Input | Action |
|---|---|
| `Space` | Play or pause broadcast playback |
| `Left` / `Right` | Step one frame backward or forward |
| `Mouse Wheel` + `Drag` | Zoom (`1x`-`3x`) and pan the broadcast viewport |
| `Click` + `Shift+Click` | Select two players for court-meter distance link and `MATCHUP` curve |
| `D` | Toggle floor chalkboard drawing mode (`RUN`, `PASS`, `SCREEN`, `ZONE`) |
| `G` | Toggle `1.50 m` defender guard zones and `>= 3.50 m` emerald `OPEN` halos |
| `M` | Open the pairwise `MATCHUP SEPARATION` curve tab |
| `P` | Open the 10-slider live `TUNE` panel (`Shift+Drag` fine step, right-click reset) |
| `Drag on 2D court` (paused) | Move a player for live counterfactual What-If spacing simulation |
| `0` | Reset What-If player overrides |
| `R` | Export a `1600x900` PNG tactical card (`bin\data\exports\`) |
| `Esc` | Cancel active drag or overlay step by step (double-`Esc` to exit) |

## Prerequisites

- **OS and CPU:** Windows 10 or 11 x64 with AVX2 support (Release x64 compiles with `/arch:AVX2`), Microsoft Visual C++ 2015-2022 Redistributable (x64), Windows Media Foundation (install the Media Feature Pack on Windows N or KN editions), and an OpenGL driver for GUI modes.
- **C++ toolchain and framework:** Visual Studio 2022 (`v143` toolset, `/std:c++latest`) and [openFrameworks 0.12.1](https://openframeworks.cc/download/) (`of_v0.12.1_vs_64_release`) with bundled `ofxGui` and `ofxOpenCv` (OpenCV 4.11 static libraries).
- **GPU inference (optional):** NVIDIA GPU with CUDA 12.8 and cuDNN 9 for `OrtCuda`, or a DirectX 12 GPU for `OrtDml`. CPU fallbacks (`OrtCpu` and `OpenCvCpu`) require no GPU driver setup.
- **Python (optional):** Python 3.10 or newer with [requirements.txt](requirements.txt) for offline Python perception scripts, model export helpers, and the Python unit test suite.

## Configuration and setup

### 1. Clone into openFrameworks 0.12.1

Place this repository two levels beneath your openFrameworks root (for example `apps\CS4187\MiniProject` or `apps\myApps\MiniProject`) so the relative paths `..\..\..\libs` and `../../../addons` in [MiniProject.vcxproj](MiniProject.vcxproj) resolve without modifying the project file:

```powershell
git clone https://github.com/MonstersJoe/BasketVision.git "<of_v0.12.1_vs_64_release>\apps\CS4187\MiniProject"
cd "<of_v0.12.1_vs_64_release>\apps\CS4187\MiniProject"
```

### 2. Configure ONNX Runtime and GPU providers

Run the bundled setup script to download and SHA-256-verify ONNX Runtime CUDA 12.8 and DirectML x64 DLLs into `bin\` and `bin\ort_dml\`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_ort_gpu.ps1
```

Select or override the inference backend at runtime with environment variables:

| Variable | Values | Behavior |
|---|---|---|
| `BV_ORT_PROVIDER` | `auto` (default), `cuda`, `dml`, `cpu`, `opencv` | `auto` tries `OrtCuda`, then `OrtDml`, then `OrtCpu`, then `OpenCvCpu`. |
| `BV_ORT_PRECISION` | `auto` (default), `fp32`, `fp16`, `int8` | Controls ONNX Runtime precision mode; `auto` keeps pose keypoints at `fp32`. |

### 3. Runtime data and model layout (`bin\data\`)

Large videos, FrameCache bundles, and `.onnx` model weights are excluded from Git (see [.gitignore](.gitignore)). Configure runtime assets under `bin\data\` as follows:

- `bin\data\courts\`, `bin\data\teams\`, `bin\data\replay\`: Automatically copied from `data\` by MSBuild post-build rules during compilation.
- `bin\data\models\`: Place exported `.onnx` perception weights here when running Stage 1 offline video analysis (court keypoint calibrator, detector, RTMPose shoe-sole locator, jersey reader, temporal ball detector, and ball-handler network). Synthetic `--demo` mode, `--selftest`, `--test`, and pre-cached Stage 2 playback do not require `.onnx` weights.
- `bin\data\cache\<clip_id>\`: Stores Stage 0/1 FrameCache and replay artifacts (`.bvbin`, `.bvcache`, `.bvreproj`, and `stats_index.json`).
- `bin\data\_user_prefs.json`: Created automatically to persist live `TUNE` panel (`P` hotkey) tactical floor settings.

### 4. Install Python dependencies (optional)

Install packages listed in [requirements.txt](requirements.txt) if you plan to run offline Python perception tools, export ONNX models, or execute the Python unit test suite:

```powershell
python -m pip install -r requirements.txt
```

## Build, lint, and test

```powershell
# Build Release x64 (pass -Config Debug or -RebuildAll as needed)
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1

# Static 5-layer dependency check and documentation link verification
powershell -ExecutionPolicy Bypass -File .\scripts\check_layering.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\check_docs.ps1

# Headless C++ regression suites (replay, metrics, tracker, tactical; pass -Filter all for every suite)
powershell -ExecutionPolicy Bypass -File .\scripts\test.ps1

# Python unit test suite
python -m unittest discover -s tools -p "test_*.py"
```

## Running `bin\MiniProject.exe`

Run commands with `bin\` as the working directory so openFrameworks resolves `data\`. Headless commands delay-load OpenGL and run without a display.

| Command | Purpose | Requires OpenGL |
|---|---|---|
| `bin\MiniProject.exe --demo` | Launch synthetic scene UI mode with no video or weights required | Yes |
| `bin\MiniProject.exe --real <video>` | Open a broadcast video in replay review mode | Yes |
| `bin\MiniProject.exe --selftest` | Run UI self-tests and write `bin\data\ui_selftest.txt` | Hidden window |
| `bin\MiniProject.exe --shot` | Capture offscreen synthetic UI screenshots | Hidden window |
| `bin\MiniProject.exe --shotreal <video> <frame> [--shot-pane controls\|matchup\|metrics\|tuner] [--shot-chalk] [--shot-guard] [--shot-hull] [--shot-out <out.png>]` | Capture live offscreen UI screenshots with optional active pane, 4-tool floor arrows, guard halos, and convex hull | Hidden window |
| `bin\MiniProject.exe --card <video> <frame> [out.png] [--matchup [jA jB]] [--guard] [--demo-chalk] [--demo-whatif]` | Export a headless 1600x900 PNG tactical card | No |
| `bin\MiniProject.exe --test [replay\|metrics\|tracker\|tactical\|detector\|calib\|framecache\|all]` | Run headless C++ module self-tests | No |
| `bin\MiniProject.exe --analyze <video> [start] [count] [output]` | Run Stage 1 offline analysis and write `tracks.json` | No |
| `bin\MiniProject.exe --replaylog <video> <frame>` | Print frame tracks, jerseys, and court coordinates | No |
| `bin\MiniProject.exe --pipeline <video> [start] [count]` | Run per-frame pipeline diagnostics | No |
| `bin\MiniProject.exe --probe <video> [start] [count] [every] [prefix]` | Export calibration overlay PNG and detection CSV | No |

## Source layout

```text
.
├── AGENTS.md                 # Architecture invariants and contributor guardrails
├── LICENSE                   # MIT License
├── MiniProject.sln           # Visual Studio 2022 solution
├── MiniProject.vcxproj       # MSBuild project (Release/Debug x64, /arch:AVX2)
├── requirements.txt          # Optional Python dependencies for offline tools and tests
├── assets/
│   └── screenshots/          # In-app UI screenshots used in README.md
├── data/
│   ├── calibration/          # Reference court calibration JSON
│   ├── courts/               # NBA and FIBA court geometry specs
│   ├── replay/               # Sample replay metadata
│   └── teams/                # 30 NBA team badge PNGs
├── scripts/
│   ├── build.ps1             # MSBuild wrapper for Release and Debug x64
│   ├── build_model_variants.py
│   ├── check_docs.ps1        # Relative Markdown link verifier
│   ├── check_layering.ps1    # 5-layer DAG and structural lint gate
│   ├── setup_ort_gpu.ps1     # ONNX Runtime CUDA / DirectML DLL installer
│   └── test.ps1              # Headless C++ self-test runner
├── src/
│   ├── io/                   # Layer 0 leaf media decoders (MP4 random reader, VideoDecoder)
│   ├── core/                 # Court geometry, homography (CourtModel), FrameCache, Config
│   ├── analysis/             # Image-free metrics, possession engine, ball continuity
│   ├── vision/               # ONNX Runtime wrapper, detector, RTMPose, tracker, calibrator
│   ├── ui/                   # Studio UI shell, chalkboard, floor occlusion, tuner panel
│   ├── app/                  # Stage orchestration, mmap binary I/O, IPC, stats export, tests
│   └── third_party/          # Bundled C API headers (ONNX Runtime)
├── third_party/
│   └── openhoopvision/       # Court keypoint export helpers
└── tools/
    ├── vision/               # Offline court, ball, and jersey specialist modules
    ├── pipeline/             # Full-game offline perception orchestrator
    ├── stats/                # Offline SQLite telemetry and experimental web tools
    ├── colab_train/          # Model training and ONNX verification scripts
    └── test_*.py             # Python unittest suite
```

See [AGENTS.md](AGENTS.md) for layering rules, module boundaries, and verification gates.

## License and third-party notices

- **Original source code:** Licensed under the MIT License; see [LICENSE](LICENSE).
- **Third-party libraries and headers:** Linked and vendored components retain their upstream licenses, including openFrameworks (MIT), OpenCV (Apache-2.0), and ONNX Runtime C API headers (MIT, [src/third_party/onnxruntime/LICENSE](src/third_party/onnxruntime/LICENSE)).
- **External model weights:** Pretrained `.onnx` weights are not distributed in this repository; any weights downloaded separately remain governed by their respective upstream licenses.
- **Sports media and trademarks:** Team crests under `data/teams/` and NBA broadcast demonstration frames under `assets/screenshots/` remain the property of their respective trademark and copyright holders and are included solely for non-commercial academic research and UI demonstration.
