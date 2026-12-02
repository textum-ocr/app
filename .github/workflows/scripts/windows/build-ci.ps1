# CI Windows standalone Nuitka build entrypoint (reads workflow INPUT_* env vars)
param(
  [string]$LowMemory = $env:INPUT_LOW_MEMORY,
  [string]$NoLto = $env:INPUT_NO_LTO,
  [string]$FastZip = $env:INPUT_FAST_ZIP,
  [string]$Jobs = $env:INPUT_JOBS
)
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

# Reset ccache stats before compilation so post-build diagnostics measure only this run
$ccacheExe = Get-ChildItem -Path "$env:LOCALAPPDATA\Nuitka" -Filter 'ccache.exe' -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if ($ccacheExe) {
  & $ccacheExe.FullName -z | Out-Null
  Write-Log 'Reset ccache statistics for this build run'
}

$buildParams = @{
  RepoRoot = $repoRoot
  ShowProgress = $true
  CleanBuildDir = $true
  CleanVenvAfterBuild = $true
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
