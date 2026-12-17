<#
.SYNOPSIS
    Verify active Markdown documentation links and block references to deleted files.
.DESCRIPTION
    Scans active documentation files under MiniProject/ (README.md, AGENTS.md, PROGRESS.md,
    tools/README.md, docs/*.md, docs/specs/*.md, docs/adr/*.md) for:
      1) Broken relative Markdown links [text](target) and images ![alt](target).
      2) Stale references to deleted files or directories (post-cleanup).
    Exits with code 1 and prints file:line diagnostics naming the replacement on any violation.
#>
[CmdletBinding()]
param(
    [string]$Root = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = Split-Path -Parent $PSScriptRoot
}
$projectRoot = (Resolve-Path -LiteralPath $Root).Path
$violations = New-Object System.Collections.Generic.List[string]

$deletedRefs = [ordered]@{
    'SECURITY_AUDIT.md'                 = 'use docs/BUG_RISK_AUDIT.md'
    'ARCHITECTURE_GUIDE.md'             = 'use docs/AGENT_MAP.md or docs/specs/ARCHITECTURE.md'
    'recover_wasdal_players.py'         = 'use src/app/PipelineReplayPasses.cpp'
    'docs/handoff/'                     = 'use docs/EVALUATION.md or docs/REPORT.md'
    'tools/experiments/'                = 'remove deleted tools/experiments/ reference'
    'src/third_party/hungarian/LICENSE' = 'use src/vision/Hungarian.cpp'
    'tools/gate0_drift/'                = 'reference docs/EVALUATION.md or docs/REPORT.md'
    'GATE0_REPORT.md'                   = 'reference docs/EVALUATION.md or docs/REPORT.md'
    'tools/transcode.ps1'               = 'reference ffmpeg or FrameCache v3'
    'tools/annotate/'                   = 'use tools/annotate.html'
}

$files = New-Object System.Collections.Generic.List[System.IO.FileInfo]
foreach ($rel in @('README.md', 'AGENTS.md', 'PROGRESS.md', 'tools\README.md')) {
    $fp = Join-Path $projectRoot $rel
    if (Test-Path -LiteralPath $fp -PathType Leaf) {
        $files.Add((Get-Item -LiteralPath $fp))
    }
}
foreach ($relDir in @('docs', 'docs\specs', 'docs\adr')) {
    $dp = Join-Path $projectRoot $relDir
    if (Test-Path -LiteralPath $dp -PathType Container) {
        Get-ChildItem -LiteralPath $dp -Filter '*.md' -File | Sort-Object Name | ForEach-Object {
            $files.Add($_)
        }
    }
}

$linkRegex = [regex]'\[[^\]]+\]\(([^)\s]+)(?:\s+"[^"]*")?\)'

foreach ($file in $files) {
    $relPath = $file.FullName.Substring($projectRoot.Length + 1).Replace('\', '/')
    $lines = Get-Content -LiteralPath $file.FullName -Encoding UTF8
    $inFence = $false

    for ($i = 0; $i -lt $lines.Count; $i++) {
        $lineNo = $i + 1
        $line = $lines[$i]

        if ($line -match '^\s*```') {
            $inFence = -not $inFence
            continue
        }

        foreach ($entry in $deletedRefs.GetEnumerator()) {
            $pattern = $entry.Key
            $fixHint = $entry.Value
            if ($line.IndexOf($pattern, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
                $violations.Add("${relPath}:${lineNo} stale reference to deleted path '${pattern}' (${fixHint})")
            }
        }

        if ($inFence) { continue }

        foreach ($m in $linkRegex.Matches($line)) {
            $rawTarget = $m.Groups[1].Value.Trim()
            if ([string]::IsNullOrWhiteSpace($rawTarget)) { continue }
            if ($rawTarget -match '^(?i)(https?://|mailto:|#)') { continue }

            $targetPath = ($rawTarget -split '#')[0]
            if ([string]::IsNullOrWhiteSpace($targetPath)) { continue }

            $decodedPath = [System.Uri]::UnescapeDataString($targetPath)
            $resolved = Join-Path $file.DirectoryName $decodedPath
            if (-not (Test-Path -LiteralPath $resolved)) {
                $violations.Add("${relPath}:${lineNo} broken relative link '${rawTarget}' (target not found: ${decodedPath})")
            }
        }
    }
}

if ($violations.Count -gt 0) {
    Write-Host "check_docs: FAIL ($($violations.Count) violation(s) across $($files.Count) files)" -ForegroundColor Red
    foreach ($v in $violations) {
        Write-Host "  $v" -ForegroundColor Red
    }
    exit 1
}

Write-Host "check_docs: PASS ($($files.Count) files scanned, 0 violations)" -ForegroundColor Green
exit 0
