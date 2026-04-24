Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root ".tools"
$installDir = Join-Path $tools "llama.cpp"
New-Item -ItemType Directory -Force -Path $installDir | Out-Null

$release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
$asset = $release.assets |
  Where-Object { $_.name -match "win.*(cuda|cudart).*x64.*\.zip" -or $_.name -match "(cuda|cudart).*win.*x64.*\.zip" } |
  Select-Object -First 1

if (-not $asset) {
  Write-Host "Could not find a Windows CUDA llama.cpp zip asset automatically."
  Write-Host "Download a Windows CUDA release from https://github.com/ggml-org/llama.cpp/releases"
  Write-Host "Extract llama-server.exe into $installDir"
  exit 1
}

$zipPath = Join-Path $tools $asset.name
Write-Host "Downloading $($asset.browser_download_url)"
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath
Expand-Archive -Path $zipPath -DestinationPath $installDir -Force

$server = Get-ChildItem -Path $installDir -Recurse -Filter "llama-server.exe" | Select-Object -First 1
if (-not $server) {
  Write-Host "Download succeeded, but llama-server.exe was not found in $installDir"
  exit 1
}

Copy-Item $server.FullName (Join-Path $installDir "llama-server.exe") -Force
Write-Host "llama-server installed at $(Join-Path $installDir 'llama-server.exe')"
