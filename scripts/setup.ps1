# PowerShell Setup Script for Market Sentiment Analysis Project

Write-Host "=== Initializing Development Environment ===" -ForegroundColor Cyan

# 1. Check Python
if (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonVersion = python --version
    Write-Host "Found Python: $pythonVersion" -ForegroundColor Green
} else {
    Write-Error "Python is not installed or not in PATH. Please install Python 3.10+."
    Exit 1
}

# 2. Check and Create Virtual Environment
$venvPath = Join-Path $PSScriptRoot "..\" | Join-Path -ChildPath ".venv"
$venvPath = [System.IO.Path]::GetFullPath($venvPath)

if (-not (Test-Path $venvPath)) {
    Write-Host "Creating Virtual Environment at $venvPath..." -ForegroundColor Yellow
    python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to create Virtual Environment."
        Exit 1
    }
    Write-Host "Virtual Environment created successfully." -ForegroundColor Green
} else {
    Write-Host "Virtual Environment already exists at $venvPath." -ForegroundColor Green
}

# 3. Activate Virtual Environment and Install Dependencies
Write-Host "Installing dependencies from requirements.txt..." -ForegroundColor Yellow
$pythonExe = Join-Path $venvPath "Scripts\python.exe"
$requirementsPath = Join-Path $PSScriptRoot "..\" | Join-Path -ChildPath "requirements.txt"
$requirementsPath = [System.IO.Path]::GetFullPath($requirementsPath)

if (Test-Path $requirementsPath) {
    & $pythonExe -m pip install --upgrade pip
    & $pythonExe -m pip install -r $requirementsPath
    if ($LASTEXITCODE -eq 0) {
        Write-Host "All dependencies installed successfully!" -ForegroundColor Green
    } else {
        Write-Error "Failed to install dependencies."
        Exit 1
    }
} else {
    Write-Warning "requirements.txt not found. Skipping python dependency installation."
}

Write-Host "=== Setup Completed Successfully! ===" -ForegroundColor Green
