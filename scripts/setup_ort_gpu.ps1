<#
.SYNOPSIS
    Download and stage official Microsoft ONNX Runtime GPU (CUDA 12.8 / cuDNN 9) and
    DirectML (DX12 hardware GPU: AMD / Intel / legacy NVIDIA) x64 DLLs, plus optional
    side-by-side FP16 / INT8 model variants.
.DESCRIPTION
    1) Populates dll/x64/ and bin/ with onnxruntime.dll, onnxruntime_providers_shared.dll, and
       onnxruntime_providers_cuda.dll from Microsoft.ML.OnnxRuntime.Gpu.Windows (MIT License).
    2) Populates dll/ort_dml/ and bin/ort_dml/ with onnxruntime.dll,
       onnxruntime_providers_shared.dll (Microsoft.ML.OnnxRuntime.DirectML, MIT License) and
       DirectML.dll (Microsoft.AI.DirectML, MIT License).
    3) Verifies SHA-256 checksums via Get-FileHash for the pinned default package versions
       (1.26.0, 1.24.4, 1.15.4) and fails loudly on mismatch.
    4) Optionally invokes scripts/build_model_variants.py when -BuildModels is passed.
    All binary DLLs and generated model variants remain untracked by git (.gitignore).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\setup_ort_gpu.ps1
    powershell -ExecutionPolicy Bypass -File .\scripts\setup_ort_gpu.ps1 -SkipCuda
    powershell -ExecutionPolicy Bypass -File .\scripts\setup_ort_gpu.ps1 -BuildModels
#>
[CmdletBinding()]
param(
    [string]$Version = '1.26.0',
    [string]$DmlVersion = '1.24.4',
    [string]$DirectMlVersion = '1.15.4',
    [hashtable]$ExpectedSha256 = @{},
    [switch]$AllowUnverifiedVersion,
    [switch]$SkipCuda,
    [switch]$SkipDml,
    [switch]$BuildModels,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$projectRoot = Split-Path -Parent $PSScriptRoot
$dllCudaDir  = Join-Path $projectRoot 'dll\x64'
$dllDmlDir   = Join-Path $projectRoot 'dll\ort_dml'
$binDir      = Join-Path $projectRoot 'bin'
$binDmlDir   = Join-Path $binDir 'ort_dml'

Add-Type -AssemblyName System.IO.Compression.FileSystem

# Verified SHA-256 manifest for pinned default NuGet package DLLs (win-x64).
$PinnedSha256Manifest = @{
    'Microsoft.ML.OnnxRuntime.Gpu.Windows/1.26.0/onnxruntime.dll'                  = '214D1E074B59066264F598760CE63BAB24A20769D9AEB445B6DCAFDF24845AD1'
    'Microsoft.ML.OnnxRuntime.Gpu.Windows/1.26.0/onnxruntime_providers_shared.dll' = 'F2760E9F6E82C8E12FB7D8ECCE0290731445E816CDCB6534FF75F3BD72CB4BDD'
    'Microsoft.ML.OnnxRuntime.Gpu.Windows/1.26.0/onnxruntime_providers_cuda.dll'   = '06777E469EF5FDB414FC18B8273A09241A9D8A2EDAB6BCA0600B9F2087236664'
    'Microsoft.ML.OnnxRuntime.DirectML/1.24.4/onnxruntime.dll'                     = 'E7EEDEC6A6F26DC39DC948276A75EF6D2BEE3FFF944D874CEED0BBD3B97BFF40'
    'Microsoft.ML.OnnxRuntime.DirectML/1.24.4/onnxruntime_providers_shared.dll'    = '265C8DAF29637CB259CAC8BE9F08F2CD45F3883F0F0E4949CBFDDD5B4CBEC3B6'
    'Microsoft.AI.DirectML/1.15.4/DirectML.dll'                                    = '9C9E6D822561C6C41B90E6994B3E8857CF1D66DBFB1E0C4C799C7C89B4E92DA1'
}

function Resolve-ExpectedSha256 {
    param(
        [string]$PackageId,
        [string]$PkgVersion,
        [string]$FileName
    )
    $key = "$PackageId/$PkgVersion/$FileName"
    if ($PinnedSha256Manifest.ContainsKey($key)) {
        return $PinnedSha256Manifest[$key]
    }
    if ($ExpectedSha256.ContainsKey($key)) {
        return [string]$ExpectedSha256[$key]
    }
    if ($ExpectedSha256.ContainsKey($FileName)) {
        return [string]$ExpectedSha256[$FileName]
    }
    if ($AllowUnverifiedVersion) {
        return $null
    }
    throw "No SHA-256 checksum registered for $key. Pass -ExpectedSha256 or -AllowUnverifiedVersion when overriding pinned package versions."
}

function Assert-FileSha256 {
    param(
        [string]$FilePath,
        [string]$PackageId,
        [string]$PkgVersion,
        [string]$FileName
    )
    $expected = Resolve-ExpectedSha256 -PackageId $PackageId -PkgVersion $PkgVersion -FileName $FileName
    $actual = (Get-FileHash -Path $FilePath -Algorithm SHA256).Hash.ToUpperInvariant()
    if (-not $expected) {
        Write-Warning "[setup_ort_gpu] Skipping SHA-256 verification for unpinned $PackageId $PkgVersion ($FileName = $actual)"
        return
    }
    $expectedUpper = $expected.Trim().ToUpperInvariant()
    if ($actual -ne $expectedUpper) {
        throw "SHA-256 checksum mismatch for $PackageId $PkgVersion '$FileName' ($FilePath): expected $expectedUpper, got $actual."
    }
}

function Test-FilesReady {
    param([string]$Dir, [string[]]$Names)
    foreach ($n in $Names) {
        $p = Join-Path $Dir $n
        if (-not (Test-Path $p)) { return $false }
        if ((Get-Item $p).Length -le 0) { return $false }
    }
    return $true
}

function Stage-NuGetPackageFiles {
    param(
        [string]$PackageId,
        [string]$PkgVersion,
        [hashtable]$EntryMap,
        [string]$StageDir
    )
    $pkgLower = $PackageId.ToLowerInvariant()
    $url      = "https://api.nuget.org/v3-flatcontainer/$pkgLower/$PkgVersion/$pkgLower.$PkgVersion.nupkg"
    $tmpRoot  = Join-Path ([System.IO.Path]::GetTempPath()) ("bv_nuget_" + [guid]::NewGuid().ToString('N'))
    $zipPath  = Join-Path $tmpRoot "$pkgLower.$PkgVersion.zip"
    $extDir   = Join-Path $tmpRoot 'extracted'
    New-Item -ItemType Directory -Force -Path $tmpRoot, $extDir | Out-Null

    try {
        Write-Host "[setup_ort_gpu] Downloading $PackageId $PkgVersion ..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing
        $archive = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
        try {
            foreach ($outName in $EntryMap.Keys) {
                $entryPath = $EntryMap[$outName]
                $entry = $archive.GetEntry($entryPath)
                if (-not $entry) {
                    throw "Missing entry '$entryPath' inside $PackageId $PkgVersion."
                }
                $tmpOut = Join-Path $extDir $outName
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmpOut, $true)
                if ((Get-Item $tmpOut).Length -le 0) {
                    throw "Extracted zero-byte file '$outName' from $PackageId $PkgVersion."
                }
                Assert-FileSha256 -FilePath $tmpOut -PackageId $PackageId -PkgVersion $PkgVersion -FileName $outName
            }
        } finally {
            $archive.Dispose()
        }

        # Atomic-style copy only after every required file passed extraction, non-zero, and SHA-256 checks.
        New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
        foreach ($outName in $EntryMap.Keys) {
            Copy-Item -Path (Join-Path $extDir $outName) -Destination (Join-Path $StageDir $outName) -Force
        }
    } finally {
        Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
    }
}

# ---- 1) ONNX Runtime GPU (CUDA 12.8 / cuDNN 9) ----
if (-not $SkipCuda) {
    $cudaRequired = @(
        'onnxruntime.dll',
        'onnxruntime_providers_shared.dll',
        'onnxruntime_providers_cuda.dll'
    )
    if (-not (Test-FilesReady -Dir $dllCudaDir -Names $cudaRequired) -or $Force) {
        $cudaMap = @{
            'onnxruntime.dll'                  = 'runtimes/win-x64/native/onnxruntime.dll'
            'onnxruntime_providers_shared.dll' = 'runtimes/win-x64/native/onnxruntime_providers_shared.dll'
            'onnxruntime_providers_cuda.dll'   = 'runtimes/win-x64/native/onnxruntime_providers_cuda.dll'
        }
        Stage-NuGetPackageFiles -PackageId 'Microsoft.ML.OnnxRuntime.Gpu.Windows' -PkgVersion $Version `
                                -EntryMap $cudaMap -StageDir $dllCudaDir
    }
    foreach ($name in $cudaRequired) {
        Assert-FileSha256 -FilePath (Join-Path $dllCudaDir $name) `
                          -PackageId 'Microsoft.ML.OnnxRuntime.Gpu.Windows' -PkgVersion $Version -FileName $name
    }
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    foreach ($name in $cudaRequired) {
        Copy-Item -Path (Join-Path $dllCudaDir $name) -Destination (Join-Path $binDir $name) -Force
    }
    Write-Host "[setup_ort_gpu] Verified & staged ONNX Runtime CUDA $Version into dll/x64/ and bin/." -ForegroundColor Green
}

# ---- 2) ONNX Runtime DirectML (DX12: AMD / Intel / legacy NVIDIA) ----
if (-not $SkipDml) {
    $dmlRequired = @(
        'onnxruntime.dll',
        'onnxruntime_providers_shared.dll',
        'DirectML.dll'
    )
    if (-not (Test-FilesReady -Dir $dllDmlDir -Names $dmlRequired) -or $Force) {
        $tmpStage = Join-Path ([System.IO.Path]::GetTempPath()) ("bv_dml_stage_" + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Force -Path $tmpStage | Out-Null
        try {
            $ortDmlMap = @{
                'onnxruntime.dll'                  = 'runtimes/win-x64/native/onnxruntime.dll'
                'onnxruntime_providers_shared.dll' = 'runtimes/win-x64/native/onnxruntime_providers_shared.dll'
            }
            $aiDmlMap = @{
                'DirectML.dll' = 'bin/x64-win/DirectML.dll'
            }
            Stage-NuGetPackageFiles -PackageId 'Microsoft.ML.OnnxRuntime.DirectML' -PkgVersion $DmlVersion `
                                    -EntryMap $ortDmlMap -StageDir $tmpStage
            Stage-NuGetPackageFiles -PackageId 'Microsoft.AI.DirectML' -PkgVersion $DirectMlVersion `
                                    -EntryMap $aiDmlMap -StageDir $tmpStage

            if (-not (Test-FilesReady -Dir $tmpStage -Names $dmlRequired)) {
                throw "DirectML staging verification failed."
            }
            New-Item -ItemType Directory -Force -Path $dllDmlDir | Out-Null
            foreach ($name in $dmlRequired) {
                Copy-Item -Path (Join-Path $tmpStage $name) -Destination (Join-Path $dllDmlDir $name) -Force
            }
        } finally {
            Remove-Item -Recurse -Force $tmpStage -ErrorAction SilentlyContinue
        }
    }
    foreach ($name in @('onnxruntime.dll', 'onnxruntime_providers_shared.dll')) {
        Assert-FileSha256 -FilePath (Join-Path $dllDmlDir $name) `
                          -PackageId 'Microsoft.ML.OnnxRuntime.DirectML' -PkgVersion $DmlVersion -FileName $name
    }
    Assert-FileSha256 -FilePath (Join-Path $dllDmlDir 'DirectML.dll') `
                      -PackageId 'Microsoft.AI.DirectML' -PkgVersion $DirectMlVersion -FileName 'DirectML.dll'

    New-Item -ItemType Directory -Force -Path $binDmlDir | Out-Null
    foreach ($name in $dmlRequired) {
        Copy-Item -Path (Join-Path $dllDmlDir $name) -Destination (Join-Path $binDmlDir $name) -Force
    }
    Write-Host "[setup_ort_gpu] Verified & staged ONNX Runtime DirectML $DmlVersion + DirectML $DirectMlVersion into dll/ort_dml/ and bin/ort_dml/." -ForegroundColor Green
}

# ---- 3) Optional offline model variant builder (FP16 + task-aware INT8) ----
if ($BuildModels) {
    $pyScript = Join-Path $PSScriptRoot 'build_model_variants.py'
    if (-not (Test-Path $pyScript)) {
        throw "Model variant generator not found: $pyScript"
    }
    Write-Host "[setup_ort_gpu] Building side-by-side FP16 / INT8 model variants ..." -ForegroundColor Cyan
    $pyArgs = @($pyScript)
    if ($Force) { $pyArgs += '--force' }
    & python @pyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "build_model_variants.py failed with exit code $LASTEXITCODE"
    }
}

exit 0
