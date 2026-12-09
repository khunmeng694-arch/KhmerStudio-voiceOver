<#
.SYNOPSIS
  Set up KhmerDub Studio (.venv, PyTorch CUDA 12.8 / CPU, requirements, and .env) on Windows.

.EXAMPLE
  .\setup.ps1
  .\setup.ps1 -CpuOnly
  .\setup.ps1 -Python "C:\Users\User\AppData\Local\Programs\Python\Python311\python.exe"
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [switch]$CpuOnly,
    [switch]$RecreateVenv
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Test-SupportedPython {
    param([string]$ExePath, [string[]]$PrefixArgs = @())
    if (-not $ExePath) { return $null }
    try {
        $verOut = & $ExePath @PrefixArgs -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}|{sys.executable}')" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $verOut) { return $null }
        $line = ($verOut | Select-Object -Last 1).Trim()
        $parts = $line.Split("|", 2)
        if ($parts.Count -ne 2) { return $null }
        $ver = $parts[0]
        $resolved = $parts[1]
        if ($ver -in @("3.10", "3.11", "3.12")) {
            return @{ Version = $ver; Path = $resolved }
        }
    } catch {
        return $null
    }
    return $null
}

function Find-SupportedPython {
    param([string]$Preferred)
    if ($Preferred) {
        $found = Test-SupportedPython -ExePath $Preferred
        if ($found) { return $found }
        throw "Specified Python '$Preferred' is not a working Python 3.10 - 3.12 interpreter."
    }

    # 1. Windows Python Launcher (`py`)
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        foreach ($tag in @("-3.12", "-3.11", "-3.10")) {
            $found = Test-SupportedPython -ExePath $pyCmd.Source -PrefixArgs @($tag)
            if ($found) { return $found }
        }
    }

    # 2. Standard per-user and system install paths
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        "C:\Python312\python.exe",
        "C:\Python311\python.exe",
        "C:\Python310\python.exe"
    )
    foreach ($cand in $candidates) {
        if (Test-Path -LiteralPath $cand) {
            $found = Test-SupportedPython -ExePath $cand
            if ($found) { return $found }
        }
    }

    # 3. `python` on PATH
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $found = Test-SupportedPython -ExePath $pythonCmd.Source
        if ($found) { return $found }
    }

    return $null
}

Write-Host "[setup] Detecting Python 3.10 - 3.12..." -ForegroundColor Cyan
$pyInfo = Find-SupportedPython -Preferred $Python
if (-not $pyInfo) {
    Write-Host "[setup] ERROR: Python 3.10, 3.11, or 3.12 is required (torch 2.8 + av<16 + voxcpm)." -ForegroundColor Red
    Write-Host "        Install Python 3.11 with:" -ForegroundColor Yellow
    Write-Host "          winget install --id Python.Python.3.11 -e" -ForegroundColor Yellow
    Write-Host "        Then re-run .\setup.bat (or .\setup.ps1)." -ForegroundColor Yellow
    exit 1
}
Write-Host "[setup] Using Python $($pyInfo.Version): $($pyInfo.Path)" -ForegroundColor Green

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if ($RecreateVenv -and (Test-Path -LiteralPath $venvDir)) {
    Write-Host "[setup] Removing existing .venv..." -ForegroundColor Yellow
    Remove-Item -LiteralPath $venvDir -Recurse -Force
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "[setup] Creating virtual environment at .venv..." -ForegroundColor Cyan
    & $pyInfo.Path -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

Write-Host "[setup] Upgrading pip, setuptools, and wheel..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip/setuptools/wheel." }

$hasNvidiaGpu = $false
if (-not $CpuOnly) {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        & $smi.Source --query-gpu=name --format=csv,noheader *> $null
        if ($LASTEXITCODE -eq 0) { $hasNvidiaGpu = $true }
    }
}

if ($hasNvidiaGpu) {
    Write-Host "[setup] NVIDIA GPU detected -> installing PyTorch 2.8.0 + torchaudio 2.8.0 (CUDA 12.8)..." -ForegroundColor Cyan
    & $venvPython -m pip install "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw "Failed to install CUDA PyTorch wheels." }

    Write-Host "[setup] Installing NVIDIA cuBLAS / cuDNN runtime wheels for faster-whisper (CTranslate2)..." -ForegroundColor Cyan
    & $venvPython -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[setup] WARNING: Could not install nvidia-cublas-cu12 / nvidia-cudnn-cu12. Faster-whisper CUDA will rely on system CUDA/cuDNN if installed." -ForegroundColor Yellow
    }
} else {
    Write-Host "[setup] Installing PyTorch 2.8.0 + torchaudio 2.8.0 (CPU)..." -ForegroundColor Yellow
    & $venvPython -m pip install "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "Failed to install CPU PyTorch wheels." }
}

Write-Host "[setup] Installing Python dependencies from requirements.txt..." -ForegroundColor Cyan
& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Failed to install requirements.txt." }

$envPath = Join-Path $PSScriptRoot ".env"
$envExamplePath = Join-Path $PSScriptRoot ".env.example"
if (-not (Test-Path -LiteralPath $envPath) -and (Test-Path -LiteralPath $envExamplePath)) {
    Write-Host "[setup] Creating .env from .env.example (Windows defaults)..." -ForegroundColor Cyan
    $envText = Get-Content -LiteralPath $envExamplePath -Raw -Encoding UTF8
    # Leave KHMER_FONTS_DIR empty on Windows so libass uses DirectWrite to discover installed Khmer fonts cleanly.
    $envText = $envText -replace "(?m)^KHMER_FONTS_DIR=.*$", "KHMER_FONTS_DIR="
    if (-not $hasNvidiaGpu) {
        $envText = $envText -replace "(?m)^DEMUCS_DEVICE=cuda$", "DEMUCS_DEVICE=auto"
        $envText = $envText -replace "(?m)^WHISPER_DEVICE=cuda$", "WHISPER_DEVICE=auto"
        $envText = $envText -replace "(?m)^WHISPER_COMPUTE_TYPE=float16$", "WHISPER_COMPUTE_TYPE=auto"
        $envText = $envText -replace "(?m)^VOXCPM2_DEVICE=cuda$", "VOXCPM2_DEVICE=auto"
    }
    [System.IO.File]::WriteAllText($envPath, $envText, [System.Text.UTF8Encoding]::new($false))
}

# Environment checks
$ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpegCmd -and -not (Test-Path -LiteralPath (Join-Path $PSScriptRoot "bin\ffmpeg.exe"))) {
    Write-Host "[setup] WARNING: FFmpeg was not found in PATH or .\bin\." -ForegroundColor Yellow
    Write-Host "        Install it with: winget install Gyan.FFmpeg" -ForegroundColor Yellow
} else {
    $ffSrc = if ($ffmpegCmd) { $ffmpegCmd.Source } else { Join-Path $PSScriptRoot "bin\ffmpeg.exe" }
    Write-Host "[setup] FFmpeg found: $ffSrc" -ForegroundColor Green
}

$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollamaCmd) {
    $ollamaFallback = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (-not (Test-Path -LiteralPath $ollamaFallback)) {
        Write-Host "[setup] NOTE: Ollama is not installed (needed only if using local Ollama translation)." -ForegroundColor Yellow
        Write-Host "        Install from https://ollama.com/download (or set GEMINI_API_KEY / OPENAI_API_KEY in .env)." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "[setup] Done! Start KhmerDub Studio with: .\run.bat  (or .\run.ps1)" -ForegroundColor Green
Write-Host "        Then open http://localhost:8000" -ForegroundColor Green
