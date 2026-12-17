# BasketVision

Single-camera basketball court-plane spatial measurement and interactive tactical review workbench built with C++20, openFrameworks 0.12.1, OpenCV 4.11, ONNX Runtime, and Python.

The application separates offline video decoding and neural perception from a deterministic 60 fps desktop review interface and a loopback Companion Web analytics studio (`127.0.0.1:8765`).

![BasketVision live interactive desktop studio](assets/screenshots/01_studio_workspace.png)

## Interactive walkthrough (how to use)

### 1. Live studio playback, clip import, and possession navigation

Open any cached broadcast from the top-left clip selector or click `+ IMPORT` to run offline `CUDA -> DirectML -> CPU` tracking on a new `.mp4` clip. Every tracked player is projected onto the synchronized 8-band walnut 2D court (`28.6 x 15.2 m`) alongside live `WIDTH`, `DEPTH`, `AREA`, `SPACING`, `COMPACT`, and `COVERED` formation bars.

- Press `Space` to play or pause, use `Left` / `Right` to step frame by frame, or change speed (`1.0x`) and `LOOP` in the bottom transport bar.
- Click any colored possession block (`P01..P230`) or quarter filter (`ALL`, `Q1`-`Q4`) to jump directly to a play, toggle `SKIP CUT` to skip non-court broadcast cutaways automatically, and scroll the mouse wheel (`1x`-`3x`) with drag-pan to zoom into crowded paint actions.

![Full-game 230-possession timeline and dual-player spacing](assets/screenshots/fullgame_possessions.png)

### 2. Player-snapped floor chalkboard, foreground leg occlusion, and live `TUNE` panel

Draw animated tactical plays directly on either the calibrated broadcast hardwood or the 2D court without strokes obscuring players' legs or drifting when playback resumes:

- Press `D` (or open `CONTROLS`), pick `RUN`, `PASS`, `SCREEN`, or `ZONE`, and drag directly on the video floor or the 2D board (`UNDO`, `CLEAR`, or press `Esc` mid-drag to cancel only the active stroke).
- Strokes started within `0.95 m` of a player automatically snap to that player's track ID, move with them during playback, and turn the `0.72 m` floor target ring from amber to emerald once the cutter arrives within `0.85 m`.
- Two-tone local floor segmentation (`FloorOcclusion`) composites player shins and sneakers cleanly above projected arrows and halos. Press `P` (or select the `TUNE` tab) to adjust 10 live parameters (`LEG OCCLUDE`, `LEG MASK SENS`, `SNAP RADIUS`, `ARRIVE DIST`, `TARGET RING`, `CHALK WIDTH`, `HALO OPACITY`, `GUARD RADIUS`, `OPEN THRESH`, `OPEN HALO`; hold `Shift+Drag` for fine stepping, right-click any slider to reset, auto-saved to `bin\data\_user_prefs.json`).

![Player-snapped floor chalkboard with foreground leg occlusion](assets/screenshots/floor_chalkboard.png)

### 3. Defender guard zones, open-shooter halos, and matchup separation curves

Inspect defensive contests, open catch-and-shoot windows, and screen navigation across any possession:

- Press `G` (`GUARD`) to toggle `1.50 m` perspective defender contest zones and emerald `OPEN` catch halos (`>= 3.50 m` from the nearest defender) simultaneously on the broadcast floor and 2D court.
- Select any two players with `Click` followed by `Shift+Click` (or press `M` for `MATCHUP`) to render their synchronized court-meter distance link and plot the full-possession `MATCHUP SEPARATION` curve with `1.1 m SCREEN` and `3.5 m OPEN` thresholds. Click any point on the curve to scrub directly to that frame.

![Guard zones, emerald open-shooter halos, and pairwise matchup curve](assets/screenshots/matchup_and_open_halos.png)

### 4. Counterfactual "What-If" simulation and 1600x900 tactical card export

Test alternative defensive rotations or spacing adjustments without modifying saved tracking caches:

- Pause playback (`Space`) and drag any player token on the 2D court. A dashed origin ring, leg-occluded displacement vector, and gold target ring mirror onto the live broadcast floor while `TEAM GEOMETRY & SPACING` updates signed deltas (`SPACING`, `COMPACT`, `AREA`, `WIDTH`, `DEPTH`) in real time.
- Press `0` to reset all What-If overrides cleanly, or press `R` (`SAVE PNG`) to export a collision-safe `1600x900` PNG tactical card into `bin\data\exports\`.

![Broadcast-linked counterfactual What-If spacing simulation](assets/screenshots/whatif_simulation.png)

### 5. Multi-arena colored courts and Companion Web analytics studio

Court calibration and 30-team branding handle both standard hardwood and painted NBA Cup floors. Click `STATS` inside the desktop app (or run `python tools/stats_web.py` and open `http://127.0.0.1:8765`) for cross-game read-only SQLite analytics, including a 4-card KPI strip, half-court SVG spacing view, 40-player sortable leaderboard, and desktop-synced possession jumps.

![Multi-arena NBA Cup colored court calibration and 30-team crests](assets/screenshots/nbacup_colored_court.png)

### Keyboard and mouse shortcuts

| Input | Action |
|---|---|
| `Space` | Play or pause broadcast playback |
| `Left` / `Right` | Step one frame backward or forward |
| `Mouse Wheel` + `Drag` | Zoom (`1x`-`3x`) and pan the broadcast viewport |
| `Click` + `Shift+Click` | Select two players to show court-meter distance link and `MATCHUP` curve |
| `D` | Toggle floor chalkboard drawing mode (`RUN`, `PASS`, `SCREEN`, `ZONE`) |
| `G` | Toggle `1.50 m` defender guard zones and `>= 3.50 m` emerald `OPEN` halos |
| `M` | Open the pairwise `MATCHUP SEPARATION` curve tab |
| `P` | Open the 10-slider live `TUNE` panel (`Shift+Drag` fine step, right-click reset) |
| `Drag on 2D court` (paused) | Move a player for live counterfactual What-If spacing simulation |
| `0` | Reset What-If player overrides |
| `R` | Export a `1600x900` PNG tactical card (`bin\data\exports\`) |
| `Esc` | Cancel active drag/overlay step by step (double-`Esc` to exit) |

## Prerequisites

- **OS and CPU:** Windows 10 or 11 x64 with AVX2 support (Release x64 compiles with `/arch:AVX2`), Microsoft Visual C++ 2015-2022 Redistributable (x64), Windows Media Foundation (install the Media Feature Pack on Windows N or KN editions), and an OpenGL driver for GUI modes.
- **C++ toolchain and framework:** Visual Studio 2022 (`v143` toolset, `/std:c++latest`) and [openFrameworks 0.12.1](https://openframeworks.cc/download/) (`of_v0.12.1_vs_64_release`) with bundled `ofxGui` and `ofxOpenCv` (OpenCV 4.11 static libraries).
- **GPU inference (optional):** NVIDIA GPU with CUDA 12.8 and cuDNN 9 for `OrtCuda`, or a DirectX 12 GPU for `OrtDml`. CPU fallbacks (`OrtCpu` and `OpenCvCpu`) require no GPU driver setup.
- **Python:** Python 3.10 or newer. The Companion Web server ([tools/stats_web.py](tools/stats_web.py)) runs on the Python standard library alone; [requirements.txt](requirements.txt) lists optional packages for offline perception, model export, and the full Python unit test suite.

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

Install packages listed in [requirements.txt](requirements.txt) if you plan to run offline Python perception pipelines, export ONNX models, or execute the full Python unit test suite:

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

## Running the application

### Desktop and headless CLI (`bin\MiniProject.exe`)

Run commands with `bin\` as the working directory so openFrameworks resolves `data\`. Headless commands delay-load OpenGL and run without a display.

| Command | Purpose | Requires OpenGL |
|---|---|---|
| `bin\MiniProject.exe --demo` | Launch synthetic scene UI mode with no video or weights required | Yes |
| `bin\MiniProject.exe --real <video>` | Open a broadcast video in replay review mode | Yes |
| `bin\MiniProject.exe --selftest` | Run UI self-tests and write `bin\data\ui_selftest.txt` | Hidden window |
| `bin\MiniProject.exe --shot` / `--shotreal <video> <frame>` | Capture offscreen UI screenshots | Hidden window |
| `bin\MiniProject.exe --card <video> <frame> [out.png] [--matchup [jA jB]] [--guard] [--demo-chalk] [--demo-whatif]` | Export a headless 1600x900 PNG tactical card | No |
| `bin\MiniProject.exe --test [replay\|metrics\|tracker\|tactical\|detector\|calib\|framecache\|all]` | Run headless C++ module self-tests | No |
| `bin\MiniProject.exe --analyze <video> [start] [count] [output]` | Run Stage 1 offline analysis and write `tracks.json` | No |
| `bin\MiniProject.exe --replaylog <video> <frame>` | Print frame tracks, jerseys, and court coordinates | No |
| `bin\MiniProject.exe --pipeline <video> [start] [count]` | Run per-frame pipeline diagnostics | No |
| `bin\MiniProject.exe --probe <video> [start] [count] [every] [prefix]` | Export calibration overlay PNG and detection CSV | No |

### Companion Web analytics studio

Start the local read-only SQLite web dashboard (listens on `http://127.0.0.1:8765`, stdlib only):

```powershell
python tools/stats_web.py
```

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
    ├── stats/                # Read-only SQLite analytics engine and loopback web studio
    ├── colab_train/          # Model training and ONNX verification scripts
    └── test_*.py             # Python unittest suite
```

See [AGENTS.md](AGENTS.md) for layering rules, module boundaries, and verification gates.

## License and third-party notices

- **Original source code:** Licensed under the MIT License; see [LICENSE](LICENSE).
- **Third-party libraries and headers:** Linked and vendored components retain their upstream licenses, including openFrameworks (MIT), OpenCV (Apache-2.0), and ONNX Runtime C API headers (MIT, [src/third_party/onnxruntime/LICENSE](src/third_party/onnxruntime/LICENSE)).
- **External model weights:** Pretrained `.onnx` weights are not distributed in this repository; any weights downloaded separately remain governed by their respective upstream licenses.
- **Sports media and trademarks:** Team crests under `data/teams/` and NBA broadcast demonstration frames under `assets/screenshots/` remain the property of their respective trademark and copyright holders and are included solely for non-commercial academic research and UI demonstration.
