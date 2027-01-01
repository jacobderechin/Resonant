[CmdletBinding()]
param([switch]$Verify)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Install the project .venv first. See README.md.' }

Push-Location $projectRoot
try {
    . (Join-Path $PSScriptRoot 'runtime.ps1')
    Assert-ResonantPython -Interpreter $python
    if ($Verify) {
        & (Join-Path $PSScriptRoot 'setup-desktop.ps1') -KeepTorch
    } else {
        Assert-ResonantNode
        Assert-ResonantElectron
        & $ResonantNode scripts/check-registry.mjs
        if ($LASTEXITCODE -ne 0) { throw 'Registry verification failed.' }
        Invoke-ResonantPnpm audit
    }
    & $python -I -B scripts/audit-python.py --locked
    if ($LASTEXITCODE -ne 0) { throw 'Python lock verification failed.' }
    & $python -I -B -m pip --disable-pip-version-check check
    if ($LASTEXITCODE -ne 0) { throw 'Python requirements check failed.' }
    & $python -I -B scripts/audit-python.py
    if ($LASTEXITCODE -ne 0) { throw 'Python advisory or version check failed.' }

    if ($Verify) {
        Invoke-ResonantPnpm run typecheck
        Invoke-ResonantPnpm run lint
        Invoke-ResonantPnpm test
        & $python -I -B -c @'
import os, subprocess, sys, tempfile
from pathlib import Path

with tempfile.TemporaryDirectory(prefix='resonant-verify-') as temp:
    root = Path(temp)
    env = dict(os.environ, SAMPLE_LIBRARY_DATA=str(root / 'catalog'),
               HF_HOME=str(root / 'hf'), TORCH_HOME=str(root / 'torch'),
               HF_HUB_OFFLINE='1', ML_DEVICE='cpu', PYTHONDONTWRITEBYTECODE='1')
    status = subprocess.call([sys.executable, '-B', '-m', 'pytest', '-q',
                              '-p', 'no:cacheprovider', '--tb=short', 'tests'], env=env)
sys.exit(status)
'@
        if ($LASTEXITCODE -ne 0) { throw 'Python tests failed.' }
    }
    Write-Host 'Dependency checks passed.'
} finally {
    Pop-Location
}
