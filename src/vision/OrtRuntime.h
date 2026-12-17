#pragma once

// OrtRuntime -- Dynamic ONNX Runtime C API loader and session wrapper.
//
// Design (ADR-0007 / ADR-0008):
//   - Isolates all Win32/DXGI/D3D12 DLL discovery and ONNX Runtime C API symbols
//     inside OrtRuntime.cpp so zero <windows.h>, <d3d12.h>, or onnxruntime_c_api.h
//     symbols leak into vision/ or app/ translation units.
//   - Pre-load single-runtime selection resolves the optimal single onnxruntime.dll
//     before calling LoadLibraryExW (both Release /MD and Debug /MDd share the pure
//     C ABI safely without cross-version DLL conflicts).
//   - Four-tier backend fallback without throwing exceptions:
//       1) OrtCuda  : ONNX Runtime CUDAExecutionProvider (CUDA 12.8 + cuDNN 9, SM >= 7.0)
//       2) OrtDml   : ONNX Runtime DirectML ExecutionProvider (DX12 hardware GPU: AMD/Intel/legacy NVIDIA)
//       3) OrtCpu   : ONNX Runtime CPUExecutionProvider (MLAS AVX2 multi-core)
//       4) OpenCvCpu: Caller falls back to bundled cv::dnn when load() == false
//   - Task-aware side-by-side model precision routing (base FP32 .onnx untouched):
//       - GPU (OrtCuda / OrtDml): prefers <stem>.fp16.onnx -> falls back to <stem>.onnx (FP32)
//       - CPU (OrtCpu): prefers <stem>.int8.onnx strictly for whitelisted box detectors -> FP32;
//         sub-pixel pose & court homography models stay FP32 on CPU.
//   - Controlled via optional environment variables:
//       BV_ORT_PROVIDER  = auto | cuda | dml | cpu | opencv
//       BV_ORT_PRECISION = auto | fp32 | fp16 | int8
//       BV_DISABLE_CUDA  = 1      (skip CUDA EP; allows DirectML/CPU fallback)
//       BV_DISABLE_DML   = 1      (skip DirectML EP; allows CPU fallback)
//       BV_DISABLE_ORT   = 1      (force OpenCV cv::dnn fallback)
//       BV_DML_DEVICE_ID = <idx>  (explicit DXGI hardware adapter index for DirectML)
//       BV_ORT_DLL       = <path> (explicit primary onnxruntime.dll override)
//       BV_ORT_DML_DIR   = <dir>  (explicit ort_dml directory override)
//       BV_CUDA_BIN      = <dirs> (semicolon-separated CUDA/cuDNN bin dirs)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bv {

enum class InferenceBackend {
    None      = 0,
    OrtCuda   = 1,
    OrtDml    = 2,
    OrtCpu    = 3,
    OpenCvCpu = 4
};

enum class ModelPrecision {
    Auto = 0,
    Fp32 = 1,
    Fp16 = 2,
    Int8 = 3
};

// Non-owning view into an output FP32 tensor produced by OrtSessionRunner::runFloat().
// Valid until releaseOutputs(), the next runFloat() call, or ~OrtSessionRunner().
struct OrtTensorView {
    const float*         data = nullptr;
    std::vector<int64_t> shape;
};

class OrtSessionRunner {
public:
    OrtSessionRunner();
    ~OrtSessionRunner();

    OrtSessionRunner(const OrtSessionRunner&) = delete;
    OrtSessionRunner& operator=(const OrtSessionRunner&) = delete;
    OrtSessionRunner(OrtSessionRunner&&) noexcept;
    OrtSessionRunner& operator=(OrtSessionRunner&&) noexcept;

    // Load an ONNX graph from disk (UTF-8 or CP_ACP path). Routes across available
    // hardware backends (CUDA -> DirectML -> CPU) and side-by-side precision variants
    // without throwing; returns false if ORT is disabled/missing or session creation fails.
    bool load(const std::string& onnxPath, const char* logTag);

    void reset() noexcept;

    bool             isLoaded() const noexcept;
    InferenceBackend backend() const noexcept;
    const char*      backendName() const noexcept;
    ModelPrecision   precision() const noexcept;
    const char*      precisionName() const noexcept;

    // Returns true when running on a low-VRAM DirectML adapter (< 2 GiB dedicated VRAM,
    // e.g. integrated GPU or 2 GB legacy card) so callers can cap dynamic batch sizes to avoid TDR.
    bool isLowVramGpu() const noexcept;

    // Execute a single-input FP32 forward pass. `inputData` has `inputCount` floats matching
    // `inputDims[0..inputRank-1]`. When `requestedOutputs` is empty, all model outputs are
    // fetched in graph order. Populates `outViews` with zero-copy pointers into ORT buffers.
    bool runFloat(const float* inputData, std::size_t inputCount,
                  const int64_t* inputDims, std::size_t inputRank,
                  const std::vector<const char*>& requestedOutputs,
                  std::vector<OrtTensorView>& outViews,
                  const char* logTag);

    // Release active OrtValue outputs back to the ORT memory arena immediately after decoding.
    void releaseOutputs() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// RAII scope guard ensuring OrtSessionRunner::releaseOutputs() runs on scope exit.
class OrtOutputGuard {
public:
    explicit OrtOutputGuard(OrtSessionRunner& runner) noexcept : runner_(runner) {}
    ~OrtOutputGuard() noexcept { runner_.releaseOutputs(); }

    OrtOutputGuard(const OrtOutputGuard&) = delete;
    OrtOutputGuard& operator=(const OrtOutputGuard&) = delete;

private:
    OrtSessionRunner& runner_;
};

} // namespace bv
