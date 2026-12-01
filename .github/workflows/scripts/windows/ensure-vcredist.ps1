# Ensure Microsoft Visual C++ Redistributable (x64) is installed on the runner
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

if (Test-Path -LiteralPath 'C:\Windows\System32\vcruntime140_1.dll' -PathType Leaf) {
  Write-Log 'Microsoft Visual C++ Redistributable (x64) is already installed'
  exit 0
}

$installer = Join-Path $env:TEMP 'vc_redist.x64.exe'
Write-Log 'Downloading Microsoft Visual C++ Redistributable (x64)...'
Invoke-WebRequest -Uri 'https://aka.ms/vs/16/release/vc_redist.x64.exe' -OutFile $installer
try {
  $proc = Start-Process -FilePath $installer -ArgumentList '/install', '/quiet', '/norestart' -Wait -PassThru
  if ($proc.ExitCode -notin @(0, 1638, 3010)) {
    throw "vc_redist.x64.exe failed with exit code $($proc.ExitCode)"
  }
  Write-Log "VC++ Redistributable installed (exit code: $($proc.ExitCode))"
} finally {
  Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue
}
