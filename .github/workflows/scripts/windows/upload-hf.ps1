# Upload the built Windows release archive to Hugging Face (datasets/textum-org/releases/windows/)
param(
  [string]$ZipPath = $env:ZIP_PATH,
  [string]$RepoId = $env:HF_REPO_ID,
  [string]$RunUrl = $env:RUN_URL
)
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
. (Join-Path $repoRoot 'packaging\windows\common.ps1')

Assert-UvInstalled

if ([string]::IsNullOrWhiteSpace($ZipPath)) {
  throw 'ZIP_PATH is required to upload the Windows release archive'
}
if ([string]::IsNullOrWhiteSpace($RepoId)) {
  $RepoId = 'textum-org/releases'
}
if ([string]::IsNullOrWhiteSpace($env:HF_TOKEN)) {
  throw "HF_TOKEN secret is not set. Add a fine-grained Hugging Face write token for datasets/$RepoId as repository secret HF_TOKEN."
}

$uploadScript = Join-Path $repoRoot '.github\workflows\scripts\upload_hf_release.py'
$uvArgs = @(
  'run',
  '--no-project',
  '--with', 'huggingface-hub>=1.0.0',
  '--with', 'hf-xet>=1.0.0',
  'python', $uploadScript,
  '--repo-id', $RepoId,
  '--platform', 'windows',
  '--file', $ZipPath
)
if (-not [string]::IsNullOrWhiteSpace($RunUrl)) {
  $uvArgs += @('--run-url', $RunUrl)
}

& uv @uvArgs
Assert-LastExitCode 'Hugging Face release upload'
