$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
. (Join-Path $PSScriptRoot 'runtime.ps1')
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
New-Item -ItemType Directory -Path $ResonantTools -Force | Out-Null
if (-not (Test-Path -LiteralPath $ResonantNode)) {
    $candidate = Join-Path $ResonantTools "node-$([Guid]::NewGuid()).exe"
    Invoke-WebRequest -UseBasicParsing -Uri "https://nodejs.org/dist/v$ResonantNodeVersion/win-x64/node.exe" -OutFile $candidate
    if ((Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash -ne $ResonantNodeHash) {
        throw 'The Node.js download failed SHA-256 verification.'
    }
    $signature = Get-AuthenticodeSignature -FilePath $candidate
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch '^CN=OpenJS Foundation,') {
        throw 'The Node.js download does not have a valid OpenJS Foundation signature.'
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $ResonantNode) -Force | Out-Null
    Move-Item -LiteralPath $candidate -Destination $ResonantNode
}
Assert-ResonantNode
if (-not (Test-Path -LiteralPath $ResonantPnpm)) {
    $archive = Join-Path $ResonantTools "pnpm-$ResonantPnpmVersion.tgz"
    Invoke-WebRequest -UseBasicParsing -Uri "https://registry.npmjs.org/pnpm/-/pnpm-$ResonantPnpmVersion.tgz" -OutFile $archive
    $digest = [Security.Cryptography.SHA512]::Create()
    try { $actual = [Convert]::ToBase64String($digest.ComputeHash([IO.File]::ReadAllBytes($archive))) }
    finally { $digest.Dispose() }
    if ($actual -cne $ResonantPnpmIntegrity) { throw 'pnpm download failed SHA-512 verification.' }
    $destination = Join-Path $ResonantTools "pnpm-$ResonantPnpmVersion"
    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    & "$env:SystemRoot\System32\tar.exe" -xzf $archive -C $destination
    if ($LASTEXITCODE -ne 0) { throw 'Could not extract the verified pnpm archive.' }
}
