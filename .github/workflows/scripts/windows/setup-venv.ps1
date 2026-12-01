# Create standard Python 3.12 venv and install dependencies via uv on CI
param(
  [string]$PythonExe = $env:PYTHON_EXE
)
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

if ([string]::IsNullOrWhiteSpace($PythonExe)) {
  throw 'PYTHON_EXE is required to create the CI Python 3.12 venv'
}

& $PythonExe --version
Assert-LastExitCode 'Querying setup-python interpreter version'

Install-WindowsVenv -RepoRoot $repoRoot -Python $PythonExe -NoCache
Show-DiskSpace
