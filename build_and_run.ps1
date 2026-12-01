# Local Windows development and Nuitka standalone build entrypoint
param(
  [switch]$Install,
  [switch]$Build,
  [switch]$Run,
  [switch]$Yes,
  [string]$Version = '',
  [string]$Python = '',
  [int]$Jobs = 0,
  [switch]$LowMemory,
  [switch]$NoLto,
  [switch]$ShowProgress,
  [switch]$CleanBuildDir,
  [switch]$CleanVenvAfterBuild,
  [switch]$FastZip
)
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $root 'packaging\windows\common.ps1')

$venvPython = Join-Path $root '.venv-windows\Scripts\python.exe'
$main = Join-Path $root 'textum.py'

if ($Run) {
  if (-not (Test-Path -LiteralPath $main -PathType Leaf)) {
    throw "textum.py not found at $main"
  }
  if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "venv not found. run with -Install first: $venvPython"
  }
  Push-Location $root
  try {
    & $venvPython $main
    exit $LASTEXITCODE
  } finally {
    Pop-Location
  }
}

if ($Install) {
  Install-WindowsVenv -RepoRoot $root -Python $Python
  exit 0
}

if ($Build) {
  $resolvedVersion = if ([string]::IsNullOrWhiteSpace($Version)) {
    Get-TextumDefaultVersion -RepoRoot $root
  } else {
    $Version.Trim()
  }

  Write-Log "Current VERSION: $resolvedVersion" -Color Yellow
  if (-not $Yes) {
    $confirm = Read-Host 'Is this version correct? (y/N)'
    if ($confirm -ne 'y' -and $confirm -ne 'Y') {
      Write-Log 'Please update app/__version__.py, tag the commit, or pass -Version and run again.' -Color Red
      exit 1
    }
  } else {
    Write-Log 'Non-interactive build confirmed (-Yes)' -Color Yellow
  }

  Invoke-WindowsNuitkaBuild `
    -RepoRoot $root `
    -Version $resolvedVersion `
    -Jobs $Jobs `
    -LowMemory:$LowMemory `
    -NoLto:$NoLto `
    -ShowProgress:$ShowProgress `
    -CleanBuildDir:$CleanBuildDir `
    -CleanVenvAfterBuild:$CleanVenvAfterBuild `
    -FastZip:$FastZip
  exit 0
}

Write-Log 'Textum Windows local build script'
Write-Log ''
Write-Log 'usage:'
Write-Log '  .\build_and_run.ps1 -Install    # install Python 3.12 venv and dependencies'
Write-Log '  .\build_and_run.ps1 -Build      # build standalone executable under dist/'
Write-Log '  .\build_and_run.ps1 -Run        # run textum.py in dev env'
