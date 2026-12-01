# CI Windows standalone Nuitka build entrypoint (reads workflow INPUT_* env vars)
param(
  [string]$Version = $env:INPUT_VERSION,
  [string]$Jobs = $env:INPUT_JOBS,
  [string]$LowMemory = $env:INPUT_LOW_MEMORY,
  [string]$NoLto = $env:INPUT_NO_LTO,
  [string]$FastZip = $env:INPUT_FAST_ZIP
)
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

$buildParams = @{
  RepoRoot = $repoRoot
  ShowProgress = $true
  CleanBuildDir = $true
  CleanVenvAfterBuild = $true
}

if (-not [string]::IsNullOrWhiteSpace($Version)) {
  $buildParams['Version'] = $Version.Trim()
}
if ($LowMemory -eq 'true') {
  $buildParams['LowMemory'] = $true
}
if ($NoLto -eq 'true') {
  $buildParams['NoLto'] = $true
}
if ($FastZip -eq 'true') {
  $buildParams['FastZip'] = $true
}

if (-not [string]::IsNullOrWhiteSpace($Jobs)) {
  $parsedJobs = 0
  if ([int]::TryParse($Jobs, [ref]$parsedJobs) -and $parsedJobs -gt 0) {
    $buildParams['Jobs'] = $parsedJobs
  }
}

Invoke-WindowsNuitkaBuild @buildParams
