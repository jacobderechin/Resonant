[CmdletBinding()]
param([switch]$KeepTorch)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) { throw 'Install the project .venv first. See README.md.' }
    . (Join-Path $PSScriptRoot 'runtime.ps1')
    Assert-ResonantPython -Interpreter $python
    & (Join-Path $PSScriptRoot 'bootstrap-tools.ps1')
    & $ResonantNode scripts/check-registry.mjs
    if ($LASTEXITCODE -ne 0) { throw 'Registry verification failed.' }
    Invoke-ResonantPnpm audit
    Invoke-ResonantPnpm install --frozen-lockfile --ignore-scripts
    & (Join-Path $PSScriptRoot 'prepare-electron.ps1')
    Invoke-ResonantPnpm run build
    $runtimeOptions = @()
    if ($KeepTorch) { $runtimeOptions += '--keep-torch' }
    Write-Host 'Preparing required CLAP and HTDemucs models. Missing files need up to 702 MB of downloads.'
    & $python -I -B scripts/prepare_runtime.py @runtimeOptions
    if ($LASTEXITCODE) { throw 'Resonant model setup failed. See the message above and README.md.' }
    Write-Host 'Desktop ready. Start Resonant with .\start.ps1.'
} finally {
    Pop-Location
}
