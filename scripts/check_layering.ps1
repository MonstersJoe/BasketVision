<#
.SYNOPSIS
    Verify strict five-layer unidirectional DAG include discipline (ARCHITECTURE.md §1, ADR-0002).
.DESCRIPTION
    Enforces the 5-layer DAG:
      1) src/io/       : pure leaf layer; MUST NOT include core/, vision/, analysis/, app/, or ui/.
      2) src/core/     : MUST NOT include vision/, analysis/, app/, ui/, or ORT/GPU headers;
                         OpenCV (opencv*) is ONLY allowed in CourtModel.cpp (headers, CourtSpec.*, Types.h remain OpenCV-free).
      3) src/analysis/ : MUST NOT include ofMain, opencv, image/GL headers, ORT/GPU headers, io/, vision/, app/, or ui/.
      4) src/vision/   : MUST NOT include analysis/, app/, ui/, or io/.
      5) src/ui/       : MUST NOT include vision/, io/, or app/.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$violations = New-Object System.Collections.Generic.List[string]

function Test-LayerIncludes {
    param(
        [string]$LayerName,
        [string]$RelDir,
        [string[]]$ForbiddenLayers,
        [string[]]$ForbiddenSubstrings,
        [hashtable]$PerFileAllowedSubstrings = @{}
    )

    $dir = Join-Path $projectRoot $RelDir
    if (-not (Test-Path $dir)) { return }

    Get-ChildItem -Path $dir -Include *.h,*.hpp,*.cpp -Recurse -File | ForEach-Object {
        $file = $_
        $lineNo = 0
        $allowedForFile = @()
        if ($PerFileAllowedSubstrings.ContainsKey($file.Name)) {
            $allowedForFile = $PerFileAllowedSubstrings[$file.Name]
        }

        foreach ($line in Get-Content -Path $file.FullName) {
            $lineNo++
            if ($line -match '^\s*#\s*include\s*[<"]([^>"]+)[>"]') {
                $inc = $Matches[1]

                foreach ($layer in $ForbiddenLayers) {
                    $layerRegex = '(?i)(?:^|[\\/])' + [regex]::Escape($layer) + '[\\/]'
                    if ($inc -match $layerRegex) {
                        $violations.Add("$LayerName/$($file.Name):$lineNo forbidden $LayerName include '$inc' (crosses into '$layer/')")
                    }
                    if ($layer -eq 'app' -and $inc -match '(?i)(?:^|[\\/])ofApp(?:Export|Input)?\.h$') {
                        $violations.Add("$LayerName/$($file.Name):$lineNo forbidden $LayerName include '$inc' (references app header)")
                    }
                }

                foreach ($pat in $ForbiddenSubstrings) {
                    if ($inc.IndexOf($pat, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
                        $isAllowed = $false
                        foreach ($allowPat in $allowedForFile) {
                            if ($inc.IndexOf($allowPat, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
                                $isAllowed = $true
                                break
                            }
                        }
                        if (-not $isAllowed) {
                            $violations.Add("$LayerName/$($file.Name):$lineNo forbidden $LayerName include '$inc' (matches '$pat')")
                        }
                    }
                }
            }
        }
    }
}

# 1) io/ — pure leaf layer below core/
Test-LayerIncludes -LayerName 'io' -RelDir 'src\io' `
    -ForbiddenLayers @('core', 'vision', 'analysis', 'app', 'ui') `
    -ForbiddenSubstrings @()

# 2) core/ — may depend on io/ and oF core types; OpenCV only allowed in CourtModel.cpp
Test-LayerIncludes -LayerName 'core' -RelDir 'src\core' `
    -ForbiddenLayers @('vision', 'analysis', 'app', 'ui') `
    -ForbiddenSubstrings @('opencv', 'onnxruntime', 'cuda', 'd3d12', 'dxgi', 'directml') `
    -PerFileAllowedSubstrings @{ 'CourtModel.cpp' = @('opencv2/') }

# 3) analysis/ — pure C++ + core/Types.h + core/CourtSpec.h (no oF, no OpenCV, no GPU/ORT, no other layers)
Test-LayerIncludes -LayerName 'analysis' -RelDir 'src\analysis' `
    -ForbiddenLayers @('io', 'vision', 'app', 'ui') `
    -ForbiddenSubstrings @(
        'ofMain', 'opencv', 'onnxruntime', 'cuda', 'd3d12', 'dxgi', 'directml',
        'ofImage', 'ofPixels', 'ofTexture', 'ofFbo', 'ofVideo'
    )

# 4) vision/ — may depend on core/, oF, OpenCV, ORT; never analysis/, app/, ui/, io/
Test-LayerIncludes -LayerName 'vision' -RelDir 'src\vision' `
    -ForbiddenLayers @('analysis', 'app', 'ui', 'io') `
    -ForbiddenSubstrings @()

# 5) ui/ — may depend on core/ and analysis/; never vision/, io/, app/
Test-LayerIncludes -LayerName 'ui' -RelDir 'src\ui' `
    -ForbiddenLayers @('vision', 'io', 'app') `
    -ForbiddenSubstrings @()

$srcDir = Join-Path $projectRoot 'src'
$thirdPartyPrefix = (Join-Path $srcDir 'third_party') + [System.IO.Path]::DirectorySeparatorChar
$allSrcFiles = Get-ChildItem -Path $srcDir -Include *.h,*.hpp,*.cpp -Recurse -File | Where-Object {
    -not $_.FullName.StartsWith($thirdPartyPrefix, [System.StringComparison]::OrdinalIgnoreCase)
}

foreach ($file in $allSrcFiles) {
    $rel = $file.FullName.Substring($projectRoot.Length + 1).Replace('\', '/')
    $lines = Get-Content -Path $file.FullName

    if ($file.Extension -ieq '.h') {
        $hasPragmaOnce = $false
        $limit = [Math]::Min(5, $lines.Count)
        for ($i = 0; $i -lt $limit; $i++) {
            if ($lines[$i] -match '^\s*#\s*pragma\s+once\b') {
                $hasPragmaOnce = $true
                break
            }
        }
        if (-not $hasPragmaOnce) {
            $violations.Add("${rel}:1 missing '#pragma once' within first 5 lines")
        }
    }

    $isOrtOwner = ($rel -ieq 'src/vision/OrtRuntime.cpp')
    $isWorkerGlBanned = ($rel -like 'src/vision/*') -or ($rel -ieq 'src/app/PipelineStage1.cpp')
    $isUiNonTheme = ($rel -like 'src/ui/*') -and ($file.Name -notin @('Theme.h', 'Theme.cpp', 'UiSelfTest.cpp'))
    $isSelfTest = ($file.Name -like '*SelfTest*')

    $inBlockComment = $false
    $lineNo = 0
    foreach ($line in $lines) {
        $lineNo++

        if (-not $isOrtOwner -and $line -match '^\s*#\s*include\s*[<"]([^>"]*onnxruntime[^>"]*)[>"]') {
            $violations.Add("${rel}:$lineNo forbidden onnxruntime include '$($Matches[1])' (only allowed in src/vision/OrtRuntime.cpp)")
        }

        $code = $line
        if ($inBlockComment) {
            $endIdx = $code.IndexOf('*/')
            if ($endIdx -ge 0) {
                $code = $code.Substring($endIdx + 2)
                $inBlockComment = $false
            } else {
                $code = ''
            }
        }
        while ($code -match '/\*') {
            $startIdx = $code.IndexOf('/*')
            $endIdx = $code.IndexOf('*/', $startIdx + 2)
            if ($endIdx -ge 0) {
                $code = $code.Substring(0, $startIdx) + ' ' + $code.Substring($endIdx + 2)
            } else {
                $code = $code.Substring(0, $startIdx)
                $inBlockComment = $true
                break
            }
        }
        $slIdx = $code.IndexOf('//')
        if ($slIdx -ge 0) {
            $code = $code.Substring(0, $slIdx)
        }

        if ($isWorkerGlBanned -and $code -match '\b(ofDraw\w*|ofTexture|ofFbo)\b') {
            $violations.Add("${rel}:$lineNo forbidden OpenGL symbol '$($Matches[1])' in worker-thread layer")
        }

        if (-not $isSelfTest -and $code -match '[\u4e00-\u9fff]') {
            $violations.Add("${rel}:$lineNo non-ASCII CJK character found in C++ code")
        }

        if ($isUiNonTheme -and $code -match '\bofColor::fromHex\s*\(') {
            $violations.Add("${rel}:$lineNo forbidden ofColor::fromHex() in src/ui/ (use bv::Palette in src/ui/Theme.h)")
        }
    }
}

if ($violations.Count -gt 0) {
    Write-Host "[FAIL] Layering/lint violations detected:" -ForegroundColor Red
    foreach ($v in $violations) {
        Write-Host "  - $v" -ForegroundColor Red
    }
    exit 1
}

Write-Host "[PASS] Layering & structural lint check clean (5-layer DAG + guards/ORT/GL/ASCII/palette verified)." -ForegroundColor Green
exit 0
