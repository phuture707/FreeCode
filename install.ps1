param(
    [switch]$InstallOllama,
    [switch]$SkipModelPrompt,
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$GlobalDir = Join-Path $env:USERPROFILE ".localcode"
$ConfigPath = Join-Path $GlobalDir "config.json"
$LlamaCudaDir = Join-Path $GlobalDir "llama-cuda"

Write-Host "=== localcode Installer ===" -ForegroundColor Cyan

# 1. Check Python >= 3.10
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Host "Python not found. Installing Python 3.12 via winget..." -ForegroundColor Yellow
    winget install Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $py = Get-Command python -ErrorAction Stop
}
$pyVer = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "[OK] Python $pyVer ($($py.Source))" -ForegroundColor Green

# 2. Install localcode package + dependencies (httpx, rich, psutil)
Write-Host "Installing localcode and Python dependencies..." -ForegroundColor Cyan
Push-Location $RepoRoot
try {
    & python -m pip install --no-build-isolation -e .
    if ($LASTEXITCODE -ne 0) { throw "pip install failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}

# 3. Check GPU / llama-server
$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$cudaBin = Join-Path $LlamaCudaDir "llama-server.exe"
if ($nvidia) {
    $gpuInfo = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1
    Write-Host "[OK] GPU detected: $gpuInfo" -ForegroundColor Green
    if (-not (Test-Path $cudaBin)) {
        Write-Host "Installing CUDA llama-server (b13494) into $LlamaCudaDir..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path $LlamaCudaDir | Out-Null
        $smiText = & nvidia-smi | Out-String
        $cudaTag = if ($smiText -match "CUDA.*13\.[5-9]") { "cuda-13.5" } else { "cuda-12.4" }
        $urls = @(
            "https://github.com/ggml-org/llama.cpp/releases/download/b13494/llama-b13494-bin-win-$cudaTag-x64.zip",
            "https://github.com/ggml-org/llama.cpp/releases/download/b13494/cudart-llama-bin-win-$cudaTag-x64.zip"
        )
        foreach ($u in $urls) {
            $tmpZip = Join-Path $env:TEMP ([System.IO.Path]::GetFileName($u))
            Write-Host "  Downloading $u..."
            Invoke-WebRequest -Uri $u -OutFile $tmpZip
            Expand-Archive -Path $tmpZip -DestinationPath $LlamaCudaDir -Force
            Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
        }
        Write-Host "[OK] CUDA llama-server installed." -ForegroundColor Green
    } else {
        Write-Host "[OK] CUDA llama-server already installed at $cudaBin" -ForegroundColor Green
    }
} else {
    $llamaOnPath = Get-Command llama-server -ErrorAction SilentlyContinue
    if (-not $llamaOnPath) {
        Write-Host "No NVIDIA GPU detected; installing llama.cpp via winget..." -ForegroundColor Yellow
        winget install ggml.llamacpp --accept-package-agreements --accept-source-agreements
    } else {
        Write-Host "[OK] llama-server found at $($llamaOnPath.Source)" -ForegroundColor Green
    }
}

# 4. Optional Ollama check
$ollamaBin = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollamaBin) {
    Write-Host "[OK] Ollama found at $($ollamaBin.Source)" -ForegroundColor Green
} elseif ($InstallOllama) {
    Write-Host "Installing Ollama via winget..." -ForegroundColor Cyan
    winget install Ollama.Ollama --accept-package-agreements --accept-source-agreements
} elseif (-not $SkipModelPrompt) {
    $ans = Read-Host "Ollama is not installed (optional, llama-server is already ready). Install Ollama too? [y/N]"
    if ($ans -match "^[yY]") {
        winget install Ollama.Ollama --accept-package-agreements --accept-source-agreements
    }
}

# 5. Check for .gguf models & initial config
$modelsDir = Join-Path $RepoRoot "models"
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null
$foundGgufs = Get-ChildItem -Path $modelsDir -Filter "*.gguf" -ErrorAction SilentlyContinue
if (-not $foundGgufs -and (Test-Path (Join-Path $env:USERPROFILE ".lmstudio\models"))) {
    $foundGgufs = Get-ChildItem -Path (Join-Path $env:USERPROFILE ".lmstudio\models") -Filter "*.gguf" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 5
}

if ($foundGgufs) {
    Write-Host "[OK] Found local GGUF model(s):" -ForegroundColor Green
    $foundGgufs | ForEach-Object { Write-Host "  - $($_.FullName)" }
} elseif (-not $SkipModelPrompt) {
    Write-Host "`nNo .gguf models found. Pick one to download (or press Enter to skip and pick in the GUI):" -ForegroundColor Yellow
    Write-Host "  [1] Qwen3.8-27B-UD-IQ4_XS.gguf (13.4 GB — Best for 16GB+ VRAM)"
    Write-Host "  [2] Qwen3-14B-Q4_K_M.gguf      (8.4 GB  — Fast for 10-12GB+ VRAM)"
    Write-Host "  [3] Qwen2.5-Coder-7B-Q4_K_M    (4.7 GB  — Lightweight 6-8GB VRAM)"
    $pick = Read-Host "Choice [1/2/3/Skip]"
    $dl = switch ($pick) {
        "1" { @{ Name = "Qwen3.8-27B-UD-IQ4_XS.gguf"; Url = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-IQ4_XS.gguf" } }
        "2" { @{ Name = "Qwen3-14B-Q4_K_M.gguf"; Url = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf" } }
        "3" { @{ Name = "qwen2.5-coder-7b-instruct-q4_k_m.gguf"; Url = "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf" } }
        default { $null }
    }
    if ($dl) {
        $target = Join-Path $modelsDir $dl.Name
        Write-Host "Downloading $($dl.Name)..." -ForegroundColor Cyan
        & curl.exe -L -C - -o $target $dl.Url
        if (Test-Path $target) {
            New-Item -ItemType Directory -Force -Path $GlobalDir | Out-Null
            @{
                backend = "llama_server"
                gguf_path = $target
                ctx_size = 16384
                max_tokens = 8192
            } | ConvertTo-Json -Depth 4 | Set-Content -Path $ConfigPath -Encoding UTF8
            Write-Host "[OK] Saved default model to $ConfigPath" -ForegroundColor Green
        }
    }
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "  CLI: localcode"
Write-Host "  GUI: localcode-gui  (or: localcode --gui)"

if (-not $NoLaunch) {
    $launch = Read-Host "Launch localcode GUI now? [Y/n]"
    if ($launch -eq "" -or $launch -match "^[yY]") {
        Start-Process python -ArgumentList "-m", "localcode.gui" -WorkingDirectory $RepoRoot
    }
}
