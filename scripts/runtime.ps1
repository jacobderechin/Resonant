$ResonantNodeVersion = '24.24.0'
$ResonantNodeHash = '48d1892809ac34d21aed7b21b3fbf6d6a4273b34a6637215e02f2d8fcefcb38e'
$ResonantPnpmVersion = '11.29.2'
$ResonantPnpmIntegrity = 'OKXuRj6kdIsjJGm0DCRMFUSY9IcpDZK0pLuPUwWqqG8bIZjfyFNMi3zfJCCfCyaHVqTHUFG2KRWAv5UlCwJ1iA=='
$ResonantTools = Join-Path (Split-Path -Parent $PSScriptRoot) '.tools'
$ResonantNode = Join-Path $ResonantTools "node-$ResonantNodeVersion\node.exe"
$ResonantPnpm = Join-Path $ResonantTools "pnpm-$ResonantPnpmVersion\package\bin\pnpm.mjs"
$ResonantElectronVersion = '45.8.3'
$ResonantElectronArchiveHash = 'ecd177071a451c969516cc945187ea1c9dcd5c95804c852081e8d36a994c7600'
$ResonantElectronHash = '46d2eafac2b29fd423d87a4c63f017a90fd1b2e45cca274fd6d8c85af6247ec5'
$ResonantElectron = Join-Path $ResonantTools "electron-$ResonantElectronVersion\electron.exe"

function Assert-ResonantPython {
    param([Parameter(Mandatory)][string]$Interpreter)
    & $Interpreter -I -B -c "import sys; sys.exit(0 if sys.implementation.name == 'cpython' and (3, 12, 16) <= sys.version_info < (3, 13) and sys.maxsize > 2**32 else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw 'Resonant needs 64-bit CPython 3.12.16 or a newer 3.12 patch. See docs/startup.md.'
    }
}

function Assert-ResonantNode {
    if (-not (Test-Path -LiteralPath $ResonantNode -PathType Leaf) -or
        (Get-FileHash -LiteralPath $ResonantNode -Algorithm SHA256).Hash -ne $ResonantNodeHash) {
        throw 'Missing or unverified Node.js. Run .\scripts\setup-desktop.ps1.'
    }
}

function Assert-ResonantElectron {
    if (-not (Test-Path -LiteralPath $ResonantElectron -PathType Leaf) -or
        (Get-FileHash -LiteralPath $ResonantElectron -Algorithm SHA256).Hash -ne $ResonantElectronHash) {
        throw 'Missing or unverified Electron runtime. Run .\scripts\setup-desktop.ps1.'
    }
}

function Invoke-ResonantPnpm {
    Assert-ResonantNode
    $bundle = Join-Path $ResonantTools "pnpm-$ResonantPnpmVersion\package\dist\pnpm.mjs"
    if ((Get-FileHash -LiteralPath $ResonantPnpm -Algorithm SHA256).Hash -ne 'ff3224d46b47fbb24a7e9fe15fededef7e00892d07d4e376b6762d4899906bfd' -or
        (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash -ne '913a739397258da86568a1d62330f0da6147a16ce15480939a63eeda86590de8') {
        throw 'pnpm verification failed. Check .tools and run .\scripts\setup-desktop.ps1.'
    }
    $originalPath = $env:Path
    $originalRegistry = $env:PNPM_CONFIG_REGISTRY
    try {
        $env:Path = "$(Split-Path -Parent $ResonantNode);$originalPath"
        $env:PNPM_CONFIG_REGISTRY = 'https://registry.npmjs.org/'
        & $ResonantNode $ResonantPnpm @args
        if ($LASTEXITCODE -ne 0) { throw "pnpm $($args[0]) failed with exit code $LASTEXITCODE." }
    } finally {
        $env:Path = $originalPath
        $env:PNPM_CONFIG_REGISTRY = $originalRegistry
    }
}
