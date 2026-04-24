Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $root ".tools"
$installDir = Join-Path $tools "llama.cpp"
New-Item -ItemType Directory -Force -Path $installDir | Out-Null

$release = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
$binaryAsset = $release.assets |
  Where-Object { $_.name -match "llama-.*-bin-win-cuda-12.*x64\.zip" } |
  Select-Object -First 1
$runtimeAsset = $release.assets |
  Where-Object { $_.name -match "cudart-llama-bin-win-cuda-12.*x64\.zip" } |
  Select-Object -First 1

if (-not $binaryAsset) {
  Write-Host "Could not find a Windows CUDA llama.cpp binary zip asset automatically."
  Write-Host "Download a Windows CUDA release from https://github.com/ggml-org/llama.cpp/releases"
  Write-Host "Extract llama-server.exe into $installDir"
  exit 1
}

foreach ($asset in @($runtimeAsset, $binaryAsset)) {
  if (-not $asset) {
    continue
  }
  $zipPath = Join-Path $tools $asset.name
  Write-Host "Downloading $($asset.browser_download_url)"
  Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath
  Write-Host "Extracting $($asset.name)"
  Expand-Archive -Path $zipPath -DestinationPath $installDir -Force
}

$server = Get-ChildItem -Path $installDir -Recurse -Filter "llama-server.exe" | Select-Object -First 1
if (-not $server) {
  Write-Host "Download succeeded, but llama-server.exe was not found in $installDir"
  exit 1
}

$targetServer = Join-Path $installDir "llama-server.exe"
if ($server.FullName -ne $targetServer) {
  Copy-Item $server.FullName $targetServer -Force
}
Write-Host "llama-server installed at $(Join-Path $installDir 'llama-server.exe')"
