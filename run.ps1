<#
.SYNOPSIS
  Start KhmerDub Studio locally on Windows:  .\run.ps1  (or .\run.bat), then open http://localhost:8000

.DESCRIPTION
  100% local pipeline (no API keys): Demucs -> faster-whisper -> Ollama -> VoxCPM2 on CUDA.
  If .env points translation at local Ollama (port 11434) and Ollama is not already running,
  this script launches it with settings tuned for 8GB VRAM + 20+ minute videos:
    OLLAMA_NUM_PARALLEL=4      4 concurrent translation batches (matches TRANSLATION_CONCURRENCY=4)
    OLLAMA_FLASH_ATTENTION=1   faster attention + smaller KV cache
    OLLAMA_KEEP_ALIVE=0        never hold VRAM idle (evicted before Stage 4 VoxCPM2)
    OLLAMA_KV_CACHE_TYPE=q8_0  halves KV-cache VRAM for 4 parallel slots (override via env)
  Set $env:SKIP_OLLAMA = "1" to skip the Ollama check entirely.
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

function Normalize-LoopbackUrl {
    param([string]$Url)
    return ($Url -replace "://localhost(?=[:/]|$)", "://127.0.0.1")
}

function Invoke-LocalJsonGet {
    param([string]$Url, [int]$TimeoutMs = 1500)
    $req = [System.Net.HttpWebRequest]::Create((Normalize-LoopbackUrl $Url))
    $req.Method = "GET"
    $req.Proxy = $null
    $req.Timeout = $TimeoutMs
    $req.ReadWriteTimeout = $TimeoutMs
    $req.KeepAlive = $false
    $resp = $null
    $reader = $null
    try {
        $resp = [System.Net.HttpWebResponse]$req.GetResponse()
        if ([int]$resp.StatusCode -lt 200 -or [int]$resp.StatusCode -ge 300) {
            return $null
        }
        $reader = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $body = $reader.ReadToEnd()
        return ($body | ConvertFrom-Json)
    } catch {
        return $null
    } finally {
        if ($reader) { $reader.Dispose() }
        if ($resp) { $resp.Close() }
    }
}

function Test-OllamaUp {
    param([string]$RootUrl)
    $url = $RootUrl.TrimEnd("/") + "/api/version"
    return ($null -ne (Invoke-LocalJsonGet -Url $url -TimeoutMs 1500))
}

function Resolve-OllamaExe {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $fallback = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path -LiteralPath $fallback) { return $fallback }
    return $null
}

$translationProvider = Get-DotEnvValue "TRANSLATION_PROVIDER"
$openaiBaseUrl = Get-DotEnvValue "OPENAI_BASE_URL"
$openaiModel = Get-DotEnvValue "OPENAI_MODEL"
$ollamaRoot = $openaiBaseUrl.TrimEnd("/")
if ($ollamaRoot.EndsWith("/v1")) {
    $ollamaRoot = $ollamaRoot.Substring(0, $ollamaRoot.Length - 3)
}

$ollamaProc = $null
$ollamaExe = Resolve-OllamaExe

try {
    if ($env:SKIP_OLLAMA -ne "1" -and $translationProvider -eq "openai_compatible" -and $openaiBaseUrl -like "*:11434*") {
        if (Test-OllamaUp -RootUrl $ollamaRoot) {
            Write-Host "[run] Ollama already running at $ollamaRoot." -ForegroundColor Green
            Write-Host "      For best speed on 8GB VRAM, ensure Ollama runs with:"
            Write-Host "        OLLAMA_NUM_PARALLEL=4, OLLAMA_FLASH_ATTENTION=1, OLLAMA_KEEP_ALIVE=0"
        } elseif ($ollamaExe) {
            $storageDir = Join-Path $PSScriptRoot "storage"
            New-Item -ItemType Directory -Path $storageDir -Force | Out-Null
            $ollamaOutLog = Join-Path $storageDir "ollama.log"
            $ollamaErrLog = Join-Path $storageDir "ollama.err.log"
            Write-Host "[run] Starting Ollama (NUM_PARALLEL=4, FLASH_ATTENTION=1, KEEP_ALIVE=0) -> storage\ollama.log" -ForegroundColor Cyan

            $hostPort = (Normalize-LoopbackUrl $ollamaRoot) -replace "^[a-zA-Z]+://", ""
            $targetHost = if ($env:OLLAMA_HOST) { $env:OLLAMA_HOST } else { $hostPort }
            $targetPar = if ($env:OLLAMA_NUM_PARALLEL) { $env:OLLAMA_NUM_PARALLEL } else { "4" }
            $targetFa = if ($env:OLLAMA_FLASH_ATTENTION) { $env:OLLAMA_FLASH_ATTENTION } else { "1" }
            $targetKa = if ($env:OLLAMA_KEEP_ALIVE) { $env:OLLAMA_KEEP_ALIVE } else { "0" }
            $targetKv = if ($env:OLLAMA_KV_CACHE_TYPE) { $env:OLLAMA_KV_CACHE_TYPE } else { "q8_0" }

            # Use Start-Process with separate stdout/stderr files so async output never blocks buffer pipes.
            $prevHost = $env:OLLAMA_HOST
            $prevPar = $env:OLLAMA_NUM_PARALLEL
            $prevFa = $env:OLLAMA_FLASH_ATTENTION
            $prevKa = $env:OLLAMA_KEEP_ALIVE
            $prevKv = $env:OLLAMA_KV_CACHE_TYPE
            try {
                $env:OLLAMA_HOST = $targetHost
                $env:OLLAMA_NUM_PARALLEL = $targetPar
                $env:OLLAMA_FLASH_ATTENTION = $targetFa
                $env:OLLAMA_KEEP_ALIVE = $targetKa
                $env:OLLAMA_KV_CACHE_TYPE = $targetKv
                $ollamaProc = Start-Process -FilePath $ollamaExe -ArgumentList "serve" `
                    -WorkingDirectory $PSScriptRoot `
                    -WindowStyle Hidden `
                    -RedirectStandardOutput $ollamaOutLog `
                    -RedirectStandardError $ollamaErrLog `
                    -PassThru
            } finally {
                $env:OLLAMA_HOST = $prevHost
                $env:OLLAMA_NUM_PARALLEL = $prevPar
                $env:OLLAMA_FLASH_ATTENTION = $prevFa
                $env:OLLAMA_KEEP_ALIVE = $prevKa
                $env:OLLAMA_KV_CACHE_TYPE = $prevKv
            }

            for ($i = 0; $i -lt 30; $i++) {
                if (Test-OllamaUp -RootUrl $ollamaRoot) { break }
                Start-Sleep -Milliseconds 500
            }
            if (-not (Test-OllamaUp -RootUrl $ollamaRoot)) {
                Write-Host "[run] WARNING: Ollama did not come up; see storage\ollama.log & storage\ollama.err.log. Stage 3 translation will fail." -ForegroundColor Yellow
            }
        } else {
            Write-Host "[run] WARNING: .env uses local Ollama ($openaiBaseUrl) but 'ollama' is not installed." -ForegroundColor Yellow
            Write-Host "      Install from https://ollama.com/download (or set GEMINI_API_KEY in .env and TRANSLATION_PROVIDER=gemini)." -ForegroundColor Yellow
        }

        if ($openaiModel -and $ollamaExe -and (Test-OllamaUp -RootUrl $ollamaRoot)) {
            $prevHost = $env:OLLAMA_HOST
            try {
                $tagsObj = Invoke-LocalJsonGet -Url ($ollamaRoot.TrimEnd("/") + "/api/tags") -TimeoutMs 3000
                $modelNames = @()
                if ($tagsObj -and $tagsObj.models) {
                    foreach ($m in $tagsObj.models) {
                        if ($m.name) { $modelNames += [string]$m.name }
                    }
                }
                if (($modelNames -notcontains $openaiModel) -and ($modelNames -notcontains ($openaiModel + ":latest"))) {
                    $env:OLLAMA_HOST = (Normalize-LoopbackUrl $ollamaRoot) -replace "^[a-zA-Z]+://", ""
                    Write-Host "[run] Pulling missing Ollama model '$openaiModel'..." -ForegroundColor Cyan
                    & $ollamaExe pull $openaiModel
                    if ($LASTEXITCODE -ne 0) {
                        Write-Host "[run] WARNING: Could not pull Ollama model '$openaiModel'. Run: ollama pull $openaiModel" -ForegroundColor Yellow
                    }
                }
            } catch {
                # Ignore model listing check failures
            } finally {
                $env:OLLAMA_HOST = $prevHost
            }
        }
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
} finally {
    if ($ollamaProc -and -not $ollamaProc.HasExited) {
        try {
            Stop-Process -Id $ollamaProc.Id -Force -ErrorAction SilentlyContinue
        } catch {
            # Ignore cleanup errors
        }
    }
}
