$ResonantNodeVersion = '24.24.0'
$ResonantNodeHash = '48d1892809ac34d21aed7b21b3fbf6d6a4273b34a6637215e02f2d8fcefcb38e'
$ResonantPnpmVersion = '11.29.1'
$ResonantPnpmIntegrity = 'wTrf2/a6mt25cUyk3JU4gZ1JwW7T8UL/HVCcJZ34JTePaISqbGc7DGfe1dCOfKXgUjk6TWOPcu85gUcpiYNscw=='
$ResonantTools = Join-Path (Split-Path -Parent $PSScriptRoot) '.tools'
$ResonantNode = Join-Path $ResonantTools "node-$ResonantNodeVersion\node.exe"
$ResonantPnpm = Join-Path $ResonantTools "pnpm-$ResonantPnpmVersion\package\bin\pnpm.mjs"
$ResonantElectronVersion = '45.8.1'
$ResonantElectronArchiveHash = '79952d052efe63056a11e868b1261585222a2bad42591d92ee90e7c0e10d1178'
$ResonantElectronHash = '765fd595df6ec4810fb96ac16881b36aed671e27f0fe25e22178557a44d0d099'
$ResonantElectron = Join-Path $ResonantTools "electron-$ResonantElectronVersion\electron.exe"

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
        (Get-FileHash -LiteralPath $bundle -Algorithm SHA256).Hash -ne '215cbcca634e59b0ffe1bcfb8b66f8c33bbcdc78f1ca3d901264a578f9f7cfc2') {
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
