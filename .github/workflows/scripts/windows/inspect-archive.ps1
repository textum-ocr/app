# Inspect built Windows zip archive, export zip-path output, and append job summary
$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
$distDir = Join-Path $repoRoot 'dist'

$zips = @(Get-ChildItem -Path $distDir -Filter 'textum-dist-windows-*.zip' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
if ($zips.Count -eq 0) {
  throw "No Windows distribution zip found under $distDir"
}

$primaryZip = $zips[0]
if ($env:GITHUB_OUTPUT) {
  "zip-path=$($primaryZip.FullName)" | Out-File -FilePath $env:GITHUB_OUTPUT -Append -Encoding utf8
}

$summaryLines = @(
  '## Windows Build Summary',
  '',
  '| Archive | Size | SHA-256 |',
  '| :--- | ---: | :--- |'
)

foreach ($zip in $zips) {
  $sizeGiB = [math]::Round($zip.Length / 1GB, 2)
  $hash = (Get-FileHash -Path $zip.FullName -Algorithm SHA256).Hash
  Write-Host "Archive: $($zip.Name) ($sizeGiB GiB)"
  Write-Host "SHA256:  $hash"
  $summaryLines += "| ``$($zip.Name)`` | $sizeGiB GiB | ``$hash`` |"
}

$summaryLines += ''
$summaryLines += "- Options: ``jobs=$env:INPUT_JOBS``, ``low_memory=$env:INPUT_LOW_MEMORY``, ``no_lto=$env:INPUT_NO_LTO``, ``fast_zip=$env:INPUT_FAST_ZIP``"

if ($env:GITHUB_STEP_SUMMARY) {
  $summaryLines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
