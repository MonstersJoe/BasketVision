<#
.SYNOPSIS
    Run BasketVision headless CLI module self-tests from bin/.
.EXAMPLE
    .\scripts\test.ps1 -Filter replay
    .\scripts\test.ps1 -Filter metrics -Config Debug
    .\scripts\test.ps1 -Filter core
    .\scripts\test.ps1 -Filter framecache
#>
[CmdletBinding()]
param(
    [ValidateSet('replay', 'metrics', 'tracker', 'tactical', 'detector', 'calib', 'framecache', 'stats', 'ux', 'all', 'core')]
    [string]$Filter = 'core',

    [ValidateSet('Release', 'Debug')]
    [string]$Config = 'Release'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$binDir = Join-Path $projectRoot 'bin'
$exeName = if ($Config -eq 'Debug') { 'MiniProject_debug.exe' } else { 'MiniProject.exe' }
$exePath = Join-Path $binDir $exeName

if (-not (Test-Path $exePath)) {
    throw "Executable not found: $exePath. Run .\scripts\build.ps1 -Config $Config first."
}

$suites = if ($Filter -eq 'core') { @('replay', 'metrics', 'tracker', 'tactical') } else { @($Filter) }

Push-Location $binDir
try {
    foreach ($s in $suites) {
        Write-Host "`n=== [$Config] --test $s ===" -ForegroundColor Cyan
        & $exePath --test $s
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
} finally {
    Pop-Location
}
exit 0
