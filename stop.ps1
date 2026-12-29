[CmdletBinding()]
param([ValidatePattern('^[a-f0-9]{32}$')][string]$ExpectedLaunchToken)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $projectRoot "desktop\processes.ps1")
$dataDir = Join-Path $projectRoot ".data"
$statePath = Join-Path $dataDir "processes.json"
$apiPidPath = Join-Path $dataDir "api.pid"
$frontendPidPath = Join-Path $dataDir "frontend.pid"
$apiIdentityPath = Join-Path $dataDir "api-process.json"
if (-not (Test-Path -LiteralPath $statePath) -and -not (Test-Path -LiteralPath $apiIdentityPath)) {
    Write-Host "No Resonant process state was found."
    exit 0
}

$state = if (Test-Path -LiteralPath $statePath) { Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json } else { @{} }
if ($ExpectedLaunchToken -and $state.launch_token -cne $ExpectedLaunchToken) {
    Write-Host "This desktop no longer owns the running services."
    return
}
$apiIdentity = if (Test-Path -LiteralPath $apiIdentityPath) { Get-Content -Raw -LiteralPath $apiIdentityPath | ConvertFrom-Json } else { $null }
$identities = @($state.api, $state.api_launcher, $state.frontend)
if (-not $ExpectedLaunchToken) {
    $identities = @($state.desktop) + $identities + @($apiIdentity)
}
$identities = $identities | Where-Object { $_ }

$stoppedCount = 0
$stoppedApi = $null
foreach ($identity in $identities) {
    $process = Get-ResonantManagedProcess $identity
    if ($process) {
        Stop-Process -InputObject $process -Force -ErrorAction SilentlyContinue
        if ($identity -eq $state.api) { $stoppedApi = $process.Id }
        $stoppedCount += 1
    }
}

$deadline = [DateTime]::UtcNow.AddSeconds(5)
do {
    $survivors = @($identities | ForEach-Object { Get-ResonantManagedProcess $_ } | Where-Object { $_ })
    if (-not $survivors.Count) {
        break
    }
    Start-Sleep -Milliseconds 200
} while ([DateTime]::UtcNow -lt $deadline)

if ($survivors.Count) {
    throw "Could not stop Resonant process IDs: $(($survivors | ForEach-Object { $_.Id }) -join ', ')"
}

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$cleanup = Join-Path $projectRoot "backend\temporary_audio.py"
if ($stoppedApi -and (Test-Path -LiteralPath $python -PathType Leaf) -and
    (Test-Path -LiteralPath $cleanup -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $dataDir "cache\temporary-audio") -PathType Container)) {
    try {
        & $python -I -B $cleanup $stoppedApi
        if ($LASTEXITCODE -ne 0) { Write-Warning "Temporary audio cleanup will retry at startup." }
    } catch {
        Write-Warning "Temporary audio cleanup will retry at startup."
    }
}

if ($ExpectedLaunchToken) {
    if (-not (Test-Path -LiteralPath $statePath)) { return }
    $current = Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
    if ($current.launch_token -cne $ExpectedLaunchToken) { return }
}
Remove-Item -LiteralPath $statePath,$apiPidPath,$frontendPidPath,$apiIdentityPath -Force -ErrorAction SilentlyContinue
if ($stoppedCount) {
    Write-Host "Stopped verified Resonant processes."
} else {
    Write-Host "No verified Resonant processes were stopped; removed stale process state."
}
