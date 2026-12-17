<#
.SYNOPSIS
    Build BasketVision (MiniProject.vcxproj) via MSBuild.
.EXAMPLE
    .\scripts\build.ps1
    .\scripts\build.ps1 -Config Debug
    .\scripts\build.ps1 -Config Release -RebuildAll
#>
[CmdletBinding()]
param(
    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release',

    [switch]$RebuildAll
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$vcxproj = Join-Path $projectRoot 'MiniProject.vcxproj'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found at $vswhere. Please install Visual Studio 2022 Build Tools."
}
$msbuild = & $vswhere -latest -requires Microsoft.Component.MSBuild -find MSBuild\**\Bin\MSBuild.exe | Select-Object -First 1
if (-not $msbuild) {
    throw "MSBuild.exe not found via vswhere."
}

$argsList = @(
    $vcxproj,
    "/p:Configuration=$Config",
    "/p:Platform=x64",
    "/m",
    "/v:minimal",
    "/nologo"
)
if ($RebuildAll) {
    $argsList += "/t:Rebuild"
} else {
    $argsList += "/p:BuildProjectReferences=false"
}

Write-Host "[build.ps1] Building $Config|x64 ..." -ForegroundColor Cyan
& $msbuild @argsList
exit $LASTEXITCODE
