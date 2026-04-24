Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = $root

$labelStudio = Get-Command label-studio -ErrorAction SilentlyContinue
if ($labelStudio) {
  $runner = $labelStudio.Source
  $runnerArgs = @("start", "--data-dir", (Join-Path $root ".label-studio"))
} else {
  $uvx = Get-Command uvx -ErrorAction SilentlyContinue
  if (-not $uvx) {
    $localUvx = Join-Path $env:USERPROFILE ".local\bin\uvx.exe"
    if (Test-Path $localUvx) {
      $uvxPath = $localUvx
    } else {
      throw "Neither label-studio nor uvx was found. Install Label Studio with: pip install label-studio"
    }
  } else {
    $uvxPath = $uvx.Source
  }
  $runner = $uvxPath
  $runnerArgs = @("label-studio", "start", "--data-dir", (Join-Path $root ".label-studio"))
}

Write-Host "Starting Label Studio with local file serving enabled."
Write-Host "Document root: $root"
Write-Host "Import tasks from: label_studio/tasks/board_tasks.json"
Write-Host "Use labeling config: label_studio/board_bbox_config.xml"

& $runner @runnerArgs
