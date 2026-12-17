# AGENTS

Engineering guardrails and architectural invariants for contributors and coding agents working in BasketVision.

## 1. Five-layer C++ dependency graph

Enforced statically by [scripts/check_layering.ps1](scripts/check_layering.ps1). Never violate layer boundaries:

1. `src/io/`: Leaf media I/O layer. Must not include `core/`, `vision/`, `analysis/`, `app/`, or `ui/`.
2. `src/core/`: Core types, court specs, `CourtModel`, and `FrameCache`. Must not include `vision/`, `analysis/`, `app/`, `ui/`, or ONNX Runtime / GPU headers. OpenCV headers are allowed only in `src/core/CourtModel.cpp`.
3. `src/analysis/`: Pure image-free C++ analysis (`MetricEngine`, `TacticalAnalyzer`, `BallContinuity`). Must not include `ofMain`, OpenCV, OpenGL, ONNX Runtime, GPU headers, `io/`, `vision/`, `app/`, or `ui/`.
4. `src/vision/`: Perception and tracking (`OrtRuntime`, `Detector`, `FootLocator`, `CourtCalibrator`, `Tracker`). May depend on `core/`, openFrameworks, OpenCV, and ONNX Runtime. Must not include `analysis/`, `app/`, `ui/`, or `io/`.
5. `src/ui/`: Desktop rendering and interaction (`Shell`, `MinimapView`, `Chalkboard`, `FloorOcclusion`, `TunerPanel`, `Theme`). May depend on `core/` and `analysis/`. Must not include `vision/`, `io/`, or `app/`.
6. `src/app/` and `src/ofApp.*`: Top-level orchestration wiring all layers, Win32 memory-mapped replay caches, headless CLI commands, and loopback IPC.

## 2. Structural and coding rules

- Put `#pragma once` within the first 5 lines of every `.h` header under `src/` (excluding `src/third_party/`).
- Keep non-comment C++ source code ASCII-only and compile cleanly under MSVC `/W3` with `/utf-8` and `/std:c++latest`.
- Keep business logic out of `src/ofApp.cpp`; it only wires modules and forwards input.
- Compute tactical metrics only in `src/analysis/MetricEngine`, never inside `src/ui/`.
- Keep image pixel coordinates (`px`) strictly separated from court-plane coordinates (`m`). Convert exclusively through `CourtModel::imageToCourt()` and `CourtModel::courtToImage()`.
- Document coordinate frames and units (`px` vs `m`) on public functions.
- Centralize thresholds, court dimensions, and UI palette hex colors in `Config` and `src/ui/Theme.*` (`bv::Palette`).
- Worker threads must never call OpenGL (`ofDraw*`, `ofTexture`, `ofFbo`).
- Keep Stage 2 interactive playback (`ofApp::update()`) free of neural inference and under 5 ms per frame.

## 3. Module map

| Scope | Path |
|---|---|
| Leaf media decoding | `src/io/` |
| Core geometry, calibration model, FrameCache | `src/core/` |
| Image-free tactical metrics and possession engine | `src/analysis/` |
| ONNX Runtime inference, detection, tracking, calibration | `src/vision/` |
| Studio UI, floor graphics, chalkboard, tuner | `src/ui/` |
| App wiring, mmap caches, CLI, stats export, C++ tests | `src/app/`, `src/ofApp.*`, `src/main.cpp` |
| Offline Python pipelines, Companion Web, unit tests | `tools/` |
| Build, lint, GPU setup, and test scripts | `scripts/` |

## 4. Verification gates before finishing a change

Run the relevant checks from the repository root (see [README.md](README.md) for environment setup):

1. `powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1` exits `0` with 0 new warnings under `/W3` (Release and Debug x64 when changing C++).
2. `powershell -ExecutionPolicy Bypass -File .\scripts\check_layering.ps1` exits `0`.
3. `powershell -ExecutionPolicy Bypass -File .\scripts\check_docs.ps1` exits `0`.
4. `powershell -ExecutionPolicy Bypass -File .\scripts\test.ps1` exits `0` for C++ changes.
5. `python -m unittest discover -s tools -p "test_*.py"` exits `0` for Python changes (tests must run cleanly on fresh clones without gitignored `.onnx` weights under `bin/data/models/`).
