# PowerShell Linting and Formatting Script for Market Sentiment Analysis Project

Write-Host "=== Running Code Quality Checks ===" -ForegroundColor Cyan

$venvPath = Join-Path $PSScriptRoot "..\" | Join-Path -ChildPath ".venv"
$venvPath = [System.IO.Path]::GetFullPath($venvPath)

$blackPath = Join-Path $venvPath "Scripts\black.exe"
$flake8Path = Join-Path $venvPath "Scripts\flake8.exe"
$mypyPath = Join-Path $venvPath "Scripts\mypy.exe"

$srcPath = Join-Path $PSScriptRoot "..\" | Join-Path -ChildPath "src"
$srcPath = [System.IO.Path]::GetFullPath($srcPath)
$testsPath = Join-Path $PSScriptRoot "..\" | Join-Path -ChildPath "tests"
$testsPath = [System.IO.Path]::GetFullPath($testsPath)

$hasErrors = $false

# 1. Format with Black
if (Test-Path $blackPath) {
    Write-Host "--- Running Black Code Formatter ---" -ForegroundColor Yellow
    & $blackPath --check $srcPath $testsPath
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Code formatting issues found. Run '& $blackPath $srcPath $testsPath' to auto-format."
        $hasErrors = $true
    } else {
        Write-Host "Code formatting is clean (Black)." -ForegroundColor Green
    }
} else {
    Write-Warning "black formatter not found. Run .\scripts\setup.ps1 first."
}

# 2. Lint with Flake8
if (Test-Path $flake8Path) {
    Write-Host "--- Running Flake8 Linter ---" -ForegroundColor Yellow
    & $flake8Path $srcPath $testsPath
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Linter warnings/errors found."
        $hasErrors = $true
    } else {
        Write-Host "No linter errors found (Flake8)." -ForegroundColor Green
    }
} else {
    Write-Warning "flake8 linter not found. Run .\scripts\setup.ps1 first."
}

# 3. Type Check with Mypy
if (Test-Path $mypyPath) {
    Write-Host "--- Running Mypy Static Type Checker ---" -ForegroundColor Yellow
    & $mypyPath $srcPath $testsPath
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Static type checks failed."
        $hasErrors = $true
    } else {
        Write-Host "Type checks passed (Mypy)." -ForegroundColor Green
    }
} else {
    Write-Warning "mypy type checker not found. Run .\scripts\setup.ps1 first."
}

if ($hasErrors) {
    Write-Error "Code quality checks failed. Please address the warnings above."
    Exit 1
} else {
    Write-Host "=== Code Quality Checks Passed! ===" -ForegroundColor Green
}
