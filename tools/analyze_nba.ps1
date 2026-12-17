param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$InputSource,

    [double]$MaxMinutes = 0,
    [string]$ClipId = "",
    [string]$Title = "",
    [string]$TeamA = "",
    [string]$TeamB = "",
    [string]$CourtSpec = "courts/nba.json",
    [string]$DetectorModel = "ebard",
    [switch]$Force
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$scriptPath  = Join-Path $PSScriptRoot "analyze_nba.py"

$resolvedInput = $InputSource
if ($InputSource -and -not ($InputSource -match '^[a-zA-Z]+://')) {
    if (Test-Path -LiteralPath $InputSource) {
        $resolvedInput = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InputSource)
    }
}

$pyArgs = @(
    "-W", "ignore", "-u", $scriptPath,
    "--input", $resolvedInput,
    "--max-minutes", ("{0:0.###}" -f $MaxMinutes),
    "--court-spec", $CourtSpec,
    "--detector-model", $DetectorModel
)
if ($ClipId) { $pyArgs += @("--clip-id", $ClipId) }
if ($Title)  { $pyArgs += @("--title", $Title) }
if ($TeamA)  { $pyArgs += @("--team-a", $TeamA) }
if ($TeamB)  { $pyArgs += @("--team-b", $TeamB) }
if ($Force)  { $pyArgs += "--force" }

Push-Location $projectRoot
try {
    & python @pyArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
