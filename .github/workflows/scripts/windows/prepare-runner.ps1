# Prepare a GitHub Actions Windows runner for Nuitka builds
param(
  [string]$Workspace = $env:GITHUB_WORKSPACE
)
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

if ([string]::IsNullOrWhiteSpace($Workspace)) {
  $Workspace = $repoRoot
}

$ccacheDir = Join-Path $env:LOCALAPPDATA 'Nuitka\ccache'
New-Item -ItemType Directory -Path $ccacheDir -Force | Out-Null
if ($env:GITHUB_ENV) {
  "CCACHE_DIR=$ccacheDir" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
}
Write-Log "Configured CCACHE_DIR: $ccacheDir"

if (Test-Path -LiteralPath 'D:\') {
  $dTemp = 'D:\temp'
  New-Item -ItemType Directory -Path $dTemp -Force | Out-Null
  if ($env:GITHUB_ENV) {
    "TEMP=$dTemp" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    "TMP=$dTemp" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
  }
  Write-Log "Configured TEMP and TMP on D: ($dTemp)"
}

# Leave existing system-managed D:\pagefile.sys untouched (resizing an active pagefile
# needs a reboot) and create a secondary C:\pagefile.sys for extra live commit headroom.
try {
  $cs = Get-CimInstance -ClassName Win32_ComputerSystem
  if ($cs.AutomaticManagedPagefile) {
    Set-CimInstance -InputObject $cs -Property @{ AutomaticManagedPagefile = $false }
    Write-Log 'Disabled automatic pagefile management'
  }

  $cPageFile = Get-CimInstance -ClassName Win32_PageFileSetting -Filter "Name = 'C:\\pagefile.sys'" -ErrorAction SilentlyContinue
  if (-not $cPageFile) {
    New-CimInstance -ClassName Win32_PageFileSetting -Property @{
      Name = 'C:\pagefile.sys'
      InitialSize = [uint32]8192
      MaximumSize = [uint32]16384
    } | Out-Null
    Write-Log 'Created secondary C:\pagefile.sys (8192-16384 MB)'
  } else {
    Write-Log 'C:\pagefile.sys already configured'
  }

  Get-CimInstance -ClassName Win32_PageFileSetting | Format-Table Name, InitialSize, MaximumSize -AutoSize
  Get-CimInstance -ClassName Win32_PageFileUsage | Format-Table Name, AllocatedBaseSize, CurrentUsage, PeakUsage -AutoSize
} catch {
  Write-Log "Could not configure secondary pagefile (continuing with default virtual memory): $_" -Color Yellow
}

$exclusions = @(
  $Workspace,
  'D:\temp',
  "$env:TEMP",
  "$env:LOCALAPPDATA\Nuitka",
  "$env:USERPROFILE\AppData\Local\Temp"
)
foreach ($dir in $exclusions) {
  if ([string]::IsNullOrWhiteSpace($dir)) {
    continue
  }
  try {
    Add-MpPreference -ExclusionPath $dir -ErrorAction Stop
    Write-Log "Added Defender exclusion: $dir"
  } catch {
    Write-Log "Could not add Defender exclusion for ${dir}: $_" -Color Yellow
  }
}

try {
  Set-MpPreference -DisableRealtimeMonitoring $true -ErrorAction Stop
  Write-Log 'Disabled Defender realtime monitoring for build'
} catch {
  Write-Log "Could not disable Defender realtime monitoring: $_" -Color Yellow
}

Show-DiskSpace
