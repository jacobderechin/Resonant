$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'runtime.ps1')
$root = Split-Path -Parent $PSScriptRoot
$manifest = Get-Content -LiteralPath (Join-Path $root 'package.json') -Raw | ConvertFrom-Json
$package = Join-Path $root 'node_modules\electron'
$installed = Get-Content -LiteralPath (Join-Path $package 'package.json') -Raw | ConvertFrom-Json
if ($manifest.devDependencies.electron -cne $ResonantElectronVersion -or $installed.version -cne $ResonantElectronVersion) {
    throw 'Review the desktop archive and binary hashes when changing Electron.'
}
$name = "electron-v$ResonantElectronVersion-win32-x64.zip"
$checksums = Get-Content -LiteralPath (Join-Path $package 'checksums.json') -Raw | ConvertFrom-Json
if ($checksums.$name -ne $ResonantElectronArchiveHash) {
    throw 'Electron package and release archive checksums disagree.'
}
if (-not (Test-Path -LiteralPath $ResonantElectron)) {
    $archive = Join-Path $ResonantTools $name
    if (-not (Test-Path -LiteralPath $archive)) {
        $ProgressPreference = 'SilentlyContinue'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $uri = "https://github.com/electron/electron/releases/download/v$ResonantElectronVersion/$name"
        $partial = Join-Path $ResonantTools "$([Guid]::NewGuid()).partial"
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $partial
        if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $ResonantElectronArchiveHash) {
            throw 'Rejected an unverified Electron download.'
        }
        Move-Item -LiteralPath $partial -Destination $archive
    }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $ResonantElectronArchiveHash) {
        throw 'The cached Electron archive does not match the reviewed release.'
    }
    $staging = Join-Path $ResonantTools "electron-$([Guid]::NewGuid())"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $staging)
    if ((Get-FileHash -LiteralPath (Join-Path $staging 'electron.exe') -Algorithm SHA256).Hash -ne $ResonantElectronHash) {
        throw 'The extracted Electron executable failed verification.'
    }
    $target = Split-Path -Parent $ResonantElectron
    $verifiedRoot = (Resolve-Path -LiteralPath $ResonantTools).ProviderPath
    if ((Split-Path -Parent (Resolve-Path -LiteralPath $staging).ProviderPath) -ne $verifiedRoot -or
        (Split-Path -Parent ([IO.Path]::GetFullPath($target))) -ne $verifiedRoot) {
        throw 'Unexpected runtime paths.'
    }
    if (Test-Path -LiteralPath $target) { throw "Incomplete runtime already exists in $target." }
    [IO.Directory]::Move($staging, $target)
}
Assert-ResonantElectron
Write-Host "Verified Electron $ResonantElectronVersion for Windows x64."
