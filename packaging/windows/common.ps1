# Shared Windows packaging and environment helpers dot-sourced by local and CI scripts

function Write-Log {
  param(
    [string]$Message,
    [string]$Color = 'White'
  )
  $timestamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
  if ($Color -eq 'White') {
    Write-Host "[$timestamp] $Message"
  } else {
    Write-Host "[$timestamp] $Message" -ForegroundColor $Color
  }
}

function Assert-LastExitCode {
  param([string]$StepName)
  if ($LASTEXITCODE -ne 0) {
    throw "$StepName failed with exit code $LASTEXITCODE"
  }
}

function Get-TextumRepoRoot {
  return (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
}

function Read-ConfigLines {
  param([string]$Path)
  if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
    throw "Required packaging config file not found: $Path"
  }
  $items = [System.Collections.Generic.List[string]]::new()
  foreach ($rawLine in (Get-Content -LiteralPath $Path -Encoding utf8)) {
    $line = $rawLine -replace '#.*$', ''
    $line = $line.Trim()
    if (-not [string]::IsNullOrWhiteSpace($line)) {
      $items.Add($line)
    }
  }
  return $items.ToArray()
}

function Get-TextumDefaultVersion {
  param([string]$RepoRoot = (Get-TextumRepoRoot))
  $git = Get-Command git -ErrorAction SilentlyContinue
  if ($git) {
    $exactTag = & $git.Source -C $RepoRoot describe --tags --exact-match HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($exactTag)) {
      $trimmedTag = ($exactTag | Select-Object -First 1).Trim()
      if ($trimmedTag -match '^v?(\d+\.\d+\.\d+(?:\.\d+)?)$') {
        return $Matches[1]
      }
    }
  }

  $versionModule = Join-Path $RepoRoot 'app\__version__.py'
  if (-not (Test-Path -LiteralPath $versionModule -PathType Leaf)) {
    throw "Version module not found: $versionModule"
  }
  $content = Get-Content -LiteralPath $versionModule -Raw -Encoding utf8
  if ($content -match '(?m)^\s*__version__\s*=\s*["'']([^"'']+)["'']') {
    return $Matches[1].Trim()
  }
  throw "__version__ not found in $versionModule"
}

function Get-TextumGitCommitShort {
  param([string]$RepoRoot = (Get-TextumRepoRoot))
  $git = Get-Command git -ErrorAction SilentlyContinue
  if (-not $git) {
    return ''
  }
  $commit = & $git.Source -C $RepoRoot rev-parse --short HEAD 2>$null
  if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($commit)) {
    return ''
  }
  return ($commit | Select-Object -First 1).Trim()
}

function Show-DiskSpace {
  $usedColumn = @{
    Name = 'UsedGB'
    Expression = { [math]::Round($_.Used / 1GB, 2) }
  }
  $freeColumn = @{
    Name = 'FreeGB'
    Expression = { [math]::Round($_.Free / 1GB, 2) }
  }
  Get-PSDrive -PSProvider FileSystem | Format-Table Name, $usedColumn, $freeColumn -AutoSize
}

# Verify an interpreter is Python 3.12.x (--mingw64 on Python 3.13+ is experimental)
function Assert-Python312 {
  param(
    [string]$PythonExecutable,
    [string]$Context = 'Python interpreter'
  )
  $pyVersion = & $PythonExecutable -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
  if ($LASTEXITCODE -ne 0) {
    throw "Failed to query Python version for $Context ($PythonExecutable) (exit code $LASTEXITCODE)"
  }
  $versionText = ($pyVersion | Out-String).Trim()
  if ($versionText -notmatch '^3\.12\.') {
    throw "$Context must be Python 3.12.x for Windows Nuitka --mingw64 builds, found $versionText ($PythonExecutable). Remove .venv-windows and recreate it with Python 3.12."
  }
  Write-Log "Verified ${Context}: Python $versionText"
}

# Verify installed PyTorch/torchvision CUDA 12.8 build and report runtime GPU info
function Test-WindowsCudaSupport {
  param([string]$VenvPython)
  Write-Log 'verifying PyTorch CUDA 12.8 build and checking gpu support...'
  & $VenvPython -c @"
import sys
import torch
import torchvision
print(f'PyTorch version: {torch.__version__}')
print(f'Torchvision version: {torchvision.__version__}')
print(f'Built CUDA version: {torch.version.cuda}')
if not torch.__version__.startswith('2.8.0+cu128') or torch.version.cuda != '12.8':
    print('ERROR: expected torch==2.8.0+cu128 (CUDA 12.8 build)', file=sys.stderr)
    raise SystemExit(1)
if not torchvision.__version__.startswith('0.23.0+cu128'):
    print('ERROR: expected torchvision==0.23.0+cu128 (CUDA 12.8 build)', file=sys.stderr)
    raise SystemExit(1)
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
else:
    print('no gpu detected (CUDA 12.8 wheels are installed)')
"@
  Assert-LastExitCode 'PyTorch CUDA 12.8 build verification'
}

function Assert-UvInstalled {
  $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
  if (-not $uvCmd) {
    throw 'uv is not installed or not on PATH. Please install uv from https://docs.astral.sh/uv/getting-started/installation/ and run again.'
  }
  Write-Log "using uv: $($uvCmd.Source)"
}

function Install-WindowsVenv {
  param(
    [string]$RepoRoot = (Get-TextumRepoRoot),
    [string]$Python = '',
    [switch]$NoCache
  )
  Assert-UvInstalled

  $venvPath = Join-Path $RepoRoot '.venv-windows'
  $venvPython = Join-Path $venvPath 'Scripts\python.exe'
  $requirements = Join-Path $RepoRoot 'requirements.txt'
  $cudaRequirements = Join-Path $RepoRoot 'packaging\windows\requirements-cuda.txt'

  if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) {
    throw "requirements.txt not found at $requirements"
  }
  if (-not (Test-Path -LiteralPath $cudaRequirements -PathType Leaf)) {
    throw "Windows CUDA requirements file not found at $cudaRequirements"
  }

  Push-Location $RepoRoot
  try {
    if (-not (Test-Path -LiteralPath $venvPath)) {
      Write-Log "creating standard Python 3.12 venv at $venvPath"
      # Always use standard python -m venv (not uv venv) for full Nuitka compatibility
      if (-not [string]::IsNullOrWhiteSpace($Python)) {
        Write-Log "using explicit python executable: $Python"
        Assert-Python312 -PythonExecutable $Python -Context 'specified python'
        & $Python -m venv $venvPath
        Assert-LastExitCode 'Creating Python 3.12 venv'
      } else {
        $py = Get-Command py -ErrorAction SilentlyContinue
        if ($py) {
          & $py.Path -3.12 -m venv $venvPath
          Assert-LastExitCode 'Creating Python 3.12 venv via py -3.12'
        } else {
          Assert-Python312 -PythonExecutable 'python' -Context 'system python'
          & python -m venv $venvPath
          Assert-LastExitCode 'Creating Python 3.12 venv'
        }
      }
    } else {
      Write-Log 'venv already exists, validating Python 3.12 version'
    }

    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
      throw "python executable not found in venv: $venvPython"
    }
    Assert-Python312 -PythonExecutable $venvPython -Context '.venv-windows'

    Write-Log 'syncing venv to requirements.txt + Windows PyTorch CUDA 12.8 wheels via uv pip sync...'
    $uvArgs = [System.Collections.Generic.List[string]]::new()
    $uvArgs.Add('pip')
    $uvArgs.Add('sync')
    $uvArgs.Add('--python')
    $uvArgs.Add($venvPython)
    if ($NoCache) {
      $uvArgs.Add('--no-cache')
    }
    $uvArgs.Add('--extra-index-url')
    $uvArgs.Add('https://download.pytorch.org/whl/cu128')
    $uvArgs.Add('--index-strategy')
    $uvArgs.Add('unsafe-best-match')
    $uvArgs.Add($requirements)
    $uvArgs.Add($cudaRequirements)

    $uvArgArray = $uvArgs.ToArray()
    & uv @uvArgArray
    Assert-LastExitCode 'uv pip sync'

    Test-WindowsCudaSupport -VenvPython $venvPython
    Write-Log 'dependencies synced successfully' -Color Green
  } finally {
    Pop-Location
  }
}

function Invoke-WindowsNuitkaBuild {
  param(
    [string]$RepoRoot = (Get-TextumRepoRoot),
    [string]$Version = '',
    [int]$Jobs = 0,
    [switch]$LowMemory,
    [switch]$NoLto,
    [switch]$ShowProgress,
    [switch]$CleanBuildDir,
    [switch]$CleanVenvAfterBuild,
    [switch]$FastZip
  )

  $resolvedVersion = if ([string]::IsNullOrWhiteSpace($Version)) {
    Get-TextumDefaultVersion -RepoRoot $RepoRoot
  } else {
    $Version.Trim()
  }

  $venvPath = Join-Path $RepoRoot '.venv-windows'
  $venvPython = Join-Path $venvPath 'Scripts\python.exe'
  if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "venv not found. install dependencies first: $venvPython"
  }

  $buildStart = Get-Date
  Write-Log "build started at $buildStart (VERSION=$resolvedVersion)"

  Push-Location $RepoRoot
  try {
    Assert-Python312 -PythonExecutable $venvPython -Context '.venv-windows'

    $nuitkaVersionOutput = & $venvPython -m nuitka --version
    Assert-LastExitCode 'Nuitka version check'
    $nuitkaVersion = ($nuitkaVersionOutput | Select-Object -First 1)
    Write-Log "using Nuitka: $nuitkaVersion"

    Test-WindowsCudaSupport -VenvPython $venvPython

    Write-Log 'checking for PIL python files...'
    $sitePackages = Join-Path $venvPath 'Lib\site-packages'
    $pilPath = Join-Path $sitePackages 'PIL'
    if (-not (Test-Path -LiteralPath $pilPath)) {
      throw "PIL path not found at $pilPath"
    }
    Write-Log "Found PIL path at: $pilPath"

    Write-Log 'checking for Pillow distinfo metadata...'
    $pillowMetadata = Get-ChildItem -Path $sitePackages -Name '*pillow*.dist-info' -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pillowMetadata) {
      throw 'Pillow metadata not found in site-packages'
    }
    Write-Log "Found Pillow metadata at: $(Join-Path $sitePackages $pillowMetadata)"

    $commonArgsPath = Join-Path $RepoRoot 'packaging\nuitka-common-args.txt'
    $exclusionsPath = Join-Path $RepoRoot 'packaging\nuitka-exclusions.txt'
    $requiredResourcesPath = Join-Path $RepoRoot 'packaging\required-resources.txt'

    $requiredResources = Read-ConfigLines -Path $requiredResourcesPath
    foreach ($relPath in $requiredResources) {
      $fullResourcePath = Join-Path $RepoRoot $relPath
      if (-not (Test-Path -LiteralPath $fullResourcePath -PathType Leaf)) {
        throw "Required resource missing before build: $relPath"
      }
    }

    $distDir = Join-Path $RepoRoot 'dist'
    New-Item -ItemType Directory -Path $distDir -Force | Out-Null
    $stageDir = Join-Path $distDir ('.build-windows-' + [System.Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $stageDir -Force | Out-Null
    $reportPath = Join-Path $RepoRoot 'nuitka-report.xml'
    $verbosePath = Join-Path $RepoRoot 'nuitka-verbose.txt'

    try {
      $jobCount = if ($Jobs -gt 0) { $Jobs } else { [System.Environment]::ProcessorCount }
      Write-Log "using $jobCount parallel build job(s)"

      $gitCommit = Get-TextumGitCommitShort -RepoRoot $RepoRoot
      $buildInfoPath = Join-Path $stageDir 'build_info.json'
      $buildInfoJson = [ordered]@{
        version = $resolvedVersion
        git_commit = $gitCommit
      } | ConvertTo-Json -Compress
      [System.IO.File]::WriteAllText($buildInfoPath, "$buildInfoJson`n", [System.Text.UTF8Encoding]::new($false))
      Write-Log "stamped build metadata: version=$resolvedVersion git_commit=$(if ($gitCommit) { $gitCommit } else { 'none' })"

      $nuitkaArgs = [System.Collections.Generic.List[string]]::new()
      $platformArgs = @(
        'textum.py',
        '--mingw64',
        "--jobs=$jobCount",
        '--file-description="Textum: handwritten and printed text recognition"',
        '--windows-console-mode=attach',
        '--windows-icon-from-ico=resources/branding/textum-T-icon.png',
        "--file-version=$resolvedVersion",
        "--product-version=$resolvedVersion",
        "--output-dir=$stageDir",
        "--report=$reportPath",
        "--verbose-output=$verbosePath",
        "--include-data-files=$buildInfoPath=./resources/build_info.json"
      )
      foreach ($arg in $platformArgs) {
        $nuitkaArgs.Add($arg)
      }

      foreach ($commonArg in (Read-ConfigLines -Path $commonArgsPath)) {
        $nuitkaArgs.Add($commonArg)
      }

      if ($LowMemory) {
        Write-Log 'enabling Nuitka --low-memory mode' -Color Yellow
        $nuitkaArgs.Add('--low-memory')
      }
      if ($NoLto) {
        Write-Log 'disabling Nuitka LTO (--lto=no)' -Color Yellow
        $nuitkaArgs.Add('--lto=no')
      }
      if ($ShowProgress) {
        Write-Log 'enabling Nuitka progress logging (--show-progress)' -Color Yellow
        $nuitkaArgs.Add('--show-progress')
      }

      $exclusions = Read-ConfigLines -Path $exclusionsPath
      foreach ($moduleName in $exclusions) {
        $nuitkaArgs.Add("--nofollow-import-to=$moduleName")
      }
      Write-Log "loaded $($exclusions.Count) module exclusions from packaging/nuitka-exclusions.txt"

      $nuitkaArgArray = $nuitkaArgs.ToArray()
      & $venvPython -m nuitka @nuitkaArgArray
      Assert-LastExitCode 'Nuitka build'

      if ($CleanBuildDir) {
        $stagedBuildDir = Join-Path $stageDir 'textum.build'
        if (Test-Path -LiteralPath $stagedBuildDir) {
          Write-Log "removing intermediate Nuitka build directory: $stagedBuildDir"
          Remove-Item -LiteralPath $stagedBuildDir -Recurse -Force
        }
      }

      if ($CleanVenvAfterBuild) {
        if (Test-Path -LiteralPath $venvPath) {
          Write-Log "removing build venv before archiving: $venvPath"
          Remove-Item -LiteralPath $venvPath -Recurse -Force
        }
      }

      # verify staged output before creating archive
      $stageDist = Join-Path $stageDir 'textum.dist'
      if (-not (Test-Path -LiteralPath $stageDist -PathType Container)) {
        throw "Expected staged dist folder not found at: $stageDist"
      }

      $builtExe = Join-Path $stageDist 'textum.exe'
      if (-not (Test-Path -LiteralPath $builtExe -PathType Leaf)) {
        throw "Compiled executable not found at: $builtExe"
      }
      Write-Log "Verified executable: $builtExe"

      foreach ($relPath in $requiredResources) {
        $stagedResource = Join-Path $stageDist $relPath
        if (-not (Test-Path -LiteralPath $stagedResource -PathType Leaf)) {
          throw "Required resource missing from staged dist: $stagedResource"
        }
      }
      $stagedBuildInfo = Join-Path $stageDist 'resources\build_info.json'
      if (-not (Test-Path -LiteralPath $stagedBuildInfo -PathType Leaf)) {
        throw "Build metadata missing from staged dist: $stagedBuildInfo"
      }

      $platformName = 'windows'
      $zipPath = Join-Path $distDir "textum-dist-$platformName-$resolvedVersion.zip"
      if (Test-Path -LiteralPath $zipPath) {
        $timestamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $zipPath = Join-Path $distDir "textum-dist-$platformName-$resolvedVersion-$timestamp.zip"
        Write-Log "zip file exists, using timestamped name: $zipPath" -Color Yellow
      }

      $tmpZipPath = Join-Path $stageDir "textum-dist-$platformName-$resolvedVersion.tmp.zip"
      Write-Log "creating zip archive: $zipPath"

      Add-Type -AssemblyName System.IO.Compression.FileSystem
      if ($FastZip) {
        $sevenZip = Get-Command 7z -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1
        if (-not $sevenZip -and (Test-Path -LiteralPath 'C:\Program Files\7-Zip\7z.exe')) {
          $sevenZip = 'C:\Program Files\7-Zip\7z.exe'
        }
        if ($sevenZip) {
          Write-Log "using multi-threaded 7z standard DEFLATE zip (-FastZip): $sevenZip"
          $stageContents = Join-Path $stageDist '*'
          & $sevenZip a -tzip -mm=Deflate -mx=1 -mmt=on -bso1 -bsp0 $tmpZipPath $stageContents
          Assert-LastExitCode '7z zip creation'
        } else {
          Write-Log '7z not found, falling back to .NET fastest zip compression (-FastZip)'
          [System.IO.Compression.ZipFile]::CreateFromDirectory(
            $stageDist,
            $tmpZipPath,
            [System.IO.Compression.CompressionLevel]::Fastest,
            $false
          )
        }
      } else {
        [System.IO.Compression.ZipFile]::CreateFromDirectory($stageDist, $tmpZipPath)
      }

      $archive = [System.IO.Compression.ZipFile]::OpenRead($tmpZipPath)
      try {
        if (-not $archive.GetEntry('textum.exe')) {
          throw "Verification failed: textum.exe not found in created zip archive $tmpZipPath"
        }
      } finally {
        $archive.Dispose()
      }

      $distFolder = Join-Path $distDir 'textum.dist'
      if (Test-Path -LiteralPath $distFolder) {
        Remove-Item -LiteralPath $distFolder -Recurse -Force
      }
      Move-Item -LiteralPath $stageDist -Destination $distFolder
      Move-Item -LiteralPath $tmpZipPath -Destination $zipPath
      Write-Log "zip archive created successfully: $zipPath" -Color Green
    } finally {
      if (Test-Path -LiteralPath $stageDir) {
        Remove-Item -LiteralPath $stageDir -Recurse -Force
      }
    }
  } finally {
    Pop-Location
  }

  $buildEnd = Get-Date
  $elapsed = $buildEnd - $buildStart
  Write-Log "build finished at $buildEnd" -Color Green
  Write-Log ("total build time: {0:hh\:mm\:ss\.fff}" -f $elapsed) -Color Cyan
}
