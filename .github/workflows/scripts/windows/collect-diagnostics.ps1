# Collect post-build disk, pagefile, and ccache diagnostics for CI job summary
# Also sets GITHUB_OUTPUT save-cache=true|false to skip redundant cache uploads
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

Write-Host '=== Disk space (post-build) ==='
Show-DiskSpace

Write-Host '=== Pagefile usage (MB) ==='
$pfLines = @()
try {
  $pfs = Get-CimInstance -ClassName Win32_PageFileUsage
  $pfs | Format-Table Name, AllocatedBaseSize, CurrentUsage, PeakUsage -AutoSize
  foreach ($pf in $pfs) {
    $pfLines += "- Pagefile ``$($pf.Name)``: allocated $($pf.AllocatedBaseSize) MB, peak $($pf.PeakUsage) MB"
  }
} catch {
  Write-Host "Could not query pagefile usage: $_"
}

Write-Host '=== Nuitka ccache stats ==='
$ccacheSummary = ''
$saveCache = $true
$restoredKey = $env:CACHE_MATCHED_KEY
$ccacheExe = Get-ChildItem -Path "$env:LOCALAPPDATA\Nuitka" -Filter 'ccache.exe' -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ccacheExe) {
  $ccacheOut = & $ccacheExe.FullName -s 2>&1 | Out-String
  Write-Host $ccacheOut
  $ccacheSummary = $ccacheOut.Trim()

  # Skip uploading a new cache archive when a previous cache was restored and this run had 0 misses
  if (-not [string]::IsNullOrWhiteSpace($restoredKey)) {
    $missesMatch = [regex]::Match($ccacheSummary, '(?m)^\s*Misses:\s+(\d+)\b')
    if ($missesMatch.Success -and [int]$missesMatch.Groups[1].Value -eq 0) {
      $saveCache = $false
      Write-Log 'ccache had 0 misses on a restored cache, skipping redundant cache save' -Color Yellow
    }
  }
} else {
  Write-Host 'ccache.exe not found under LOCALAPPDATA\Nuitka'
}

if ($env:GITHUB_OUTPUT) {
  $saveValue = if ($saveCache) { 'true' } else { 'false' }
  "save-cache=$saveValue" | Out-File -FilePath $env:GITHUB_OUTPUT -Append -Encoding utf8
}

$diagLines = @('', '### Runner Diagnostics', '')
if ($pfLines.Count -gt 0) {
  $diagLines += $pfLines
}
$diagLines += "- Cache save: ``$saveCache``"
if ($ccacheSummary) {
  $diagLines += ''
  $diagLines += '<details><summary>Nuitka ccache stats</summary>'
  $diagLines += ''
  $diagLines += '```text'
  $diagLines += $ccacheSummary
  $diagLines += '```'
  $diagLines += '</details>'
}

if ($env:GITHUB_STEP_SUMMARY) {
  $diagLines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
