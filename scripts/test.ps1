# PowerShell Test Script for Market Sentiment Analysis Project

Write-Host "=== Running Automated Tests ===" -ForegroundColor Cyan

$venvPath = Join-Path $PSScriptRoot "..\" | Join-Path -ChildPath ".venv"
$venvPath = [System.IO.Path]::GetFullPath($venvPath)
$pytestPath = Join-Path $venvPath "Scripts\pytest.exe"

if (Test-Path $pytestPath) {
    Write-Host "Invoking pytest..." -ForegroundColor Yellow
    & $pytestPath tests/
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 0) {
        Write-Host "All tests passed successfully!" -ForegroundColor Green
    } else {
        Write-Host "Some tests failed. Exit code: $exitCode" -ForegroundColor Red
        Exit $exitCode
    }
} else {
    Write-Error "pytest not found in virtual environment. Please run .\scripts\setup.ps1 first."
    Exit 1
}
