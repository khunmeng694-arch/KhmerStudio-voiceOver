<#
.SYNOPSIS
  Start KhmerDub Studio locally on Windows:  .\run.ps1  (or .\run.bat), then open http://localhost:8000

.DESCRIPTION
  100% local GPU dubbing pipeline (no LLM API keys or Ollama daemon):
  Demucs -> faster-whisper -> External .SRT Export/Import -> VoxCPM2 -> FFmpeg Remix on CUDA.
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$UvicornArgs
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "[run] Virtualenv missing (.venv\Scripts\python.exe)." -ForegroundColor Red
    Write-Host "      Run .\setup.bat (or .\setup.ps1) first to create .venv and install dependencies." -ForegroundColor Yellow
    exit 1
}

$envFile = Join-Path $PSScriptRoot ".env"
$envExample = Join-Path $PSScriptRoot ".env.example"
if (-not (Test-Path -LiteralPath $envFile) -and (Test-Path -LiteralPath $envExample)) {
    $envText = Get-Content -LiteralPath $envExample -Raw -Encoding UTF8
    $envText = $envText -replace "(?m)^KHMER_FONTS_DIR=.*$", "KHMER_FONTS_DIR="
    [System.IO.File]::WriteAllText($envFile, $envText, [System.Text.UTF8Encoding]::new($false))
}

# Force UTF-8 console & file I/O so Khmer / Chinese characters never fail on Windows codepages.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
# The hf-xet downloader can stall indefinitely on some Windows networks; use plain HTTP downloads.
if (-not $env:HF_HUB_DISABLE_XET) { $env:HF_HUB_DISABLE_XET = "1" }
if (-not $env:HF_HUB_DISABLE_SYMLINKS_WARNING) { $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1" }

# Prepend project-local bin\, .venv\Scripts\, and pip-installed NVIDIA cuBLAS/cuDNN DLL folders to PATH.
$extraPathDirs = New-Object System.Collections.Generic.List[string]
foreach ($dir in @(
    (Join-Path $PSScriptRoot "bin"),
    (Join-Path $PSScriptRoot ".venv\Scripts")
)) {
    if (Test-Path -LiteralPath $dir) {
        $extraPathDirs.Add($dir)
    }
}

$nvidiaBase = Join-Path $PSScriptRoot ".venv\Lib\site-packages\nvidia"
if (Test-Path -LiteralPath $nvidiaBase) {
    Get-ChildItem -LiteralPath $nvidiaBase -Directory -ErrorAction SilentlyContinue | ForEach-Object {
        $binDir = Join-Path $_.FullName "bin"
        if (Test-Path -LiteralPath $binDir) {
            $extraPathDirs.Add($binDir)
        }
    }
}

if ($extraPathDirs.Count -gt 0) {
    $env:PATH = ($extraPathDirs -join ";") + ";" + $env:PATH
}

function Get-DotEnvValue {
    param([string]$Key)
    if (-not (Test-Path -LiteralPath $envFile)) { return "" }
    $value = ""
    foreach ($line in (Get-Content -LiteralPath $envFile -Encoding UTF8)) {
        if ($line -match ("^\s*" + [regex]::Escape($Key) + "\s*=\s*(.*)$")) {
            $val = $Matches[1].Trim()
            if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
                if ($val.Length -ge 2) {
                    $val = $val.Substring(1, $val.Length - 2)
                }
            }
            $value = $val
        }
    }
    return $value
}

$appHost = if ($env:APP_HOST) { $env:APP_HOST } else {
    $v = Get-DotEnvValue "APP_HOST"
    if ($v) { $v } else { "0.0.0.0" }
}
$appPort = if ($env:APP_PORT) { $env:APP_PORT } else {
    $v = Get-DotEnvValue "APP_PORT"
    if ($v) { $v } else { "8000" }
}

Write-Host "[run] Launching KhmerDub Studio at http://localhost:$appPort" -ForegroundColor Cyan
$uvArgs = @("-m", "uvicorn", "backend.main:app", "--host", $appHost, "--port", $appPort)
if ($UvicornArgs -and $UvicornArgs.Count -gt 0) {
    $uvArgs += $UvicornArgs
}
& $venvPython @uvArgs
exit $LASTEXITCODE
